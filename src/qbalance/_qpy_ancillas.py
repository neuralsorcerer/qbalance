# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Preserve the quantum bit and register graph across QPY readers."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import chain, count
from typing import Any

from qiskit import QuantumCircuit
from qiskit.circuit import AncillaQubit, AncillaRegister, QuantumRegister, Qubit

from qbalance._qpy_ancilla_layout import (
    decode_layout,
    encode_layout,
    layout_can_use_qpy_carrier,
    layout_has_ancillas,
    remap_layout,
)

type _Bit = bool | tuple[int, int]
type _Register = tuple[str, bool, int | tuple[int, ...]]

_RECORD_FIELDS = {
    "bits",
    "registers",
    "wires",
    "attached",
    "ancillas",
    "layout",
    "portable",
}
_INVALID = "Invalid QBalance QPY ancilla graph"


def has_ancilla_graph(circuit: QuantumCircuit) -> bool:
    """Whether this circuit scope contains ancilla bits or registers."""
    return (
        bool(circuit.ancillas)
        or any(isinstance(bit, AncillaQubit) for bit in circuit.qubits)
        or any(isinstance(register, AncillaRegister) for register in circuit.qregs)
        or layout_has_ancillas(circuit.layout)
    )


class _GraphBuilder:
    def __init__(self) -> None:
        self.bit_ids: dict[Qubit, int] = {}
        self.register_ids: dict[QuantumRegister, int] = {}
        self.bits: list[bool | list[int]] = []
        self.registers: list[list[Any]] = []

    def bit_id(self, bit: Qubit) -> int:
        if bit in self.bit_ids:
            return self.bit_ids[bit]
        if type(bit) not in (Qubit, AncillaQubit):
            raise ValueError("Unsupported QPY ancilla graph bit type")
        index = self.bit_ids[bit] = len(self.bits)
        self.bits.append(type(bit) is AncillaQubit)
        owner = bit._register
        if owner is not None:
            if bit._index is None or owner[bit._index] != bit:
                raise ValueError("Invalid QPY ancilla graph bit owner")
            self.bits[index] = [self.register_id(owner), bit._index]
        return index

    def register_id(self, register: QuantumRegister) -> int:
        if register in self.register_ids:
            return self.register_ids[register]
        if type(register) not in (QuantumRegister, AncillaRegister):
            raise ValueError("Unsupported QPY ancilla graph register type")
        index = self.register_ids[register] = len(self.registers)
        # Reserve the identifier before visiting bits from an alias.
        entry: list[Any] = [register.name, type(register) is AncillaRegister]
        self.registers.append(entry)
        # The Qiskit constructor arguments distinguish an empty alias from an
        # empty owning register, even though both memberships are empty.
        size, _, members = register.__getnewargs__()
        entry.append(size if members is None else [self.bit_id(bit) for bit in members])
        return index


def _index(value: Any, size: int) -> int:
    if type(value) is not int or not 0 <= value < size:
        raise ValueError(_INVALID)
    return value


def _indices(value: Any, size: int) -> tuple[int, ...]:
    if not isinstance(value, list):
        raise ValueError(_INVALID)
    indices = tuple(_index(item, size) for item in value)
    if len(indices) != len(set(indices)):
        raise ValueError(_INVALID)
    return indices


@dataclass(frozen=True)
class _Graph:
    bits: tuple[_Bit, ...]
    registers: tuple[_Register, ...]
    wires: tuple[int, ...]
    attached: tuple[int, ...]
    ancillas: tuple[int, ...]
    layout: Any
    portable: bool

    @classmethod
    def from_record(cls, record: Any) -> _Graph:
        if (
            not isinstance(record, dict)
            or set(record) != _RECORD_FIELDS
            or not isinstance(record["bits"], list)
            or not isinstance(record["registers"], list)
            or type(record["portable"]) is not bool
        ):
            raise ValueError(_INVALID)

        registers = []
        for entry in record["registers"]:
            if (
                not isinstance(entry, list)
                or len(entry) != 3
                or not isinstance(entry[0], str)
                or type(entry[1]) is not bool
            ):
                raise ValueError(_INVALID)
            name, ancilla, size_or_members = entry
            if type(size_or_members) is int:
                members: int | tuple[int, ...] = _index(size_or_members, 1 << 32)
            else:
                members = _indices(size_or_members, len(record["bits"]))
            registers.append((name, ancilla, members))

        bits: list[_Bit] = []
        seen_owners = set()
        for entry in record["bits"]:
            if type(entry) is bool:
                bits.append(entry)
                continue
            if not isinstance(entry, list) or len(entry) != 2:
                raise ValueError(_INVALID)
            owner = _index(entry[0], len(registers))
            size = registers[owner][2]
            if not isinstance(size, int):
                raise ValueError(_INVALID)
            owned = (owner, _index(entry[1], size))
            if owned in seen_owners:
                raise ValueError(_INVALID)
            seen_owners.add(owned)
            bits.append(owned)

        graph = cls(
            tuple(bits),
            tuple(registers),
            _indices(record["wires"], len(bits)),
            _indices(record["attached"], len(registers)),
            _indices(record["ancillas"], len(record["wires"])),
            record["layout"],
            record["portable"],
        )
        if any(not graph.ancillary(graph.wires[index]) for index in graph.ancillas):
            raise ValueError(_INVALID)
        for _, ancillary, members in graph.registers:
            if (
                ancillary
                and isinstance(members, tuple)
                and any(not graph.ancillary(bit) for bit in members)
            ):
                raise ValueError(_INVALID)
        return graph

    def ancillary(self, bit: int) -> bool:
        entry = self.bits[bit]
        return entry if isinstance(entry, bool) else self.registers[entry[0]][1]

    def native_registers_supported(self) -> bool:
        names = [name for name, _, _ in self.registers]
        return len(set(names)) == len(names) and not any(
            ancillary
            and isinstance(members, tuple)
            and any(isinstance(self.bits[bit], bool) for bit in members)
            for _, ancillary, members in self.registers
        )

    def carrier_names(self, circuit: QuantumCircuit) -> list[str]:
        names = [name for name, _, _ in self.registers]
        if not self.portable:
            return names
        # Native QPY looks up owner registrations by name. Distinct external
        # owners may share a name, including one ancilla and one ordinary
        # register of equal width. Keep attached names before allocating aliases.
        used_names = set(names) | {register.name for register in circuit.cregs}
        unique = set()
        offsets = count()
        for register in dict.fromkeys(chain(self.attached, range(len(names)))):
            original = names[register]
            if original in unique:
                name = f"qbalance_qreg_{next(offsets)}"
                while name in used_names:
                    name = f"qbalance_qreg_{next(offsets)}"
                names[register] = name
                used_names.add(name)
            unique.add(names[register])
        return names

    def materialize(
        self, names: list[str], *, portable: bool
    ) -> tuple[list[Qubit], dict[int, QuantumRegister]]:
        registers: dict[int, QuantumRegister] = {}
        for index, (_, ancillary, members) in enumerate(self.registers):
            if isinstance(members, int):
                kind = (
                    AncillaRegister if ancillary and not portable else QuantumRegister
                )
                registers[index] = kind(members, names[index])
        bits = [
            (
                (AncillaQubit() if entry and not portable else Qubit())
                if isinstance(entry, bool)
                else registers[entry[0]][entry[1]]
            )
            for entry in self.bits
        ]
        for index, (_, ancillary, members) in enumerate(self.registers):
            if isinstance(members, tuple):
                kind = (
                    AncillaRegister if ancillary and not portable else QuantumRegister
                )
                registers[index] = kind(
                    name=names[index], bits=[bits[bit] for bit in members]
                )
        return bits, registers

    def validate_carrier(self, circuit: QuantumCircuit, names: list[str]) -> None:
        if len(self.wires) != circuit.num_qubits or len(self.attached) != len(
            circuit.qregs
        ):
            raise ValueError(_INVALID)
        carrier = dict(zip(self.wires, circuit.qubits, strict=True))
        owned_wires = {}
        for bit_id, bit in carrier.items():
            entry = self.bits[bit_id]
            owner = bit._register
            if isinstance(entry, bool):
                if owner is not None or (
                    isinstance(bit, AncillaQubit) and (self.portable or not entry)
                ):
                    raise ValueError(_INVALID)
            else:
                register, index = entry
                if (
                    owner is None
                    or owner.name != names[register]
                    or len(owner) != self.registers[register][2]
                    or bit._index != index
                    or isinstance(owner, AncillaRegister)
                    != (self.registers[register][1] and not self.portable)
                ):
                    raise ValueError(_INVALID)
                owned_wires[entry] = bit

        for register, attached in zip(circuit.qregs, self.attached, strict=True):
            _, ancillary, members = self.registers[attached]
            if isinstance(members, tuple):
                expected = [carrier.get(bit) for bit in members]
            else:
                if len(register) != members:
                    raise ValueError(_INVALID)
                expected = [
                    owned_wires.get((attached, index)) for index in range(members)
                ]
            if (
                register.name != names[attached]
                or list(register) != expected
                or isinstance(register, AncillaRegister)
                != (ancillary and not self.portable)
            ):
                raise ValueError(_INVALID)


def _copy_for_graph(circuit: QuantumCircuit) -> QuantumCircuit:
    result = circuit.copy_empty_like()
    # Accelerated control-flow caches the Python operation and its block state.
    # An ordinary circuit copy can discard that cache and recreate the blocks
    # without their registered ancillas. The graph remaps only wire identities.
    result._data = circuit._data.copy(copy_instructions=False)
    return result


def _replace_graph(
    circuit: QuantumCircuit,
    graph: _Graph,
    bits: list[Qubit],
    registers: dict[int, QuantumRegister],
    layout: Any,
    *,
    portable: bool,
) -> QuantumCircuit:
    result = _copy_for_graph(circuit)
    wires = [bits[bit] for bit in graph.wires]
    # CircuitData stores instruction operands by position. Replace same-width
    # wires in place on the copy, leaving operations and classical bits alone.
    result._data.replace_bits(
        qubits=wires, qregs=[registers[reg] for reg in graph.attached]
    )
    result._ancillas = [] if portable else [wires[index] for index in graph.ancillas]
    result._layout = layout
    return result


def encode_ancillas(
    circuit: QuantumCircuit, *, native_registers: bool = False
) -> tuple[QuantumCircuit, dict[str, Any] | None]:
    """Return a compatible QPY carrier and a scoped wire and layout graph."""
    has_ancillas = has_ancilla_graph(circuit)
    if not has_ancillas and circuit.layout is None:
        return circuit, None
    builder = _GraphBuilder()
    wires = [builder.bit_id(bit) for bit in circuit.qubits]
    attached = [builder.register_id(register) for register in circuit.qregs]
    layout = encode_layout(circuit.layout, builder.bit_id, builder.register_id)
    record: dict[str, Any] = {
        "bits": builder.bits,
        "registers": builder.registers,
        "wires": wires,
        "attached": attached,
        "ancillas": [circuit.find_bit(bit).index for bit in circuit.ancillas],
        "layout": layout,
        "portable": has_ancillas and not native_registers,
    }
    graph = _Graph.from_record(record)
    if not graph.portable and graph.native_registers_supported():
        if layout_can_use_qpy_carrier(circuit.layout, circuit.qubits):
            return circuit, record
        carrier = _copy_for_graph(circuit)
        carrier._layout = None
        return carrier, record
    if not graph.portable:
        record["portable"] = True
        graph = _Graph.from_record(record)

    bits, registers = graph.materialize(graph.carrier_names(circuit), portable=True)
    carrier_layout = remap_layout(
        circuit.layout,
        lambda bit: bits[builder.bit_ids[bit]],
        lambda reg: registers[builder.register_ids[reg]],
    )
    if not layout_can_use_qpy_carrier(
        carrier_layout, [bits[bit] for bit in graph.wires]
    ):
        carrier_layout = None
    return (
        _replace_graph(circuit, graph, bits, registers, carrier_layout, portable=True),
        record,
    )


def decode_ancillas(circuit: QuantumCircuit, record: Any) -> QuantumCircuit:
    """Restore the ancilla graph described by a validated QPY sidecar."""
    graph = _Graph.from_record(record)
    graph.validate_carrier(circuit, graph.carrier_names(circuit))
    bits, registers = graph.materialize(
        [name for name, _, _ in graph.registers], portable=False
    )
    layout = decode_layout(
        graph.layout,
        lambda index: bits[_index(index, len(bits))],
        lambda index: registers[_index(index, len(registers))],
    )
    return _replace_graph(circuit, graph, bits, registers, layout, portable=False)
