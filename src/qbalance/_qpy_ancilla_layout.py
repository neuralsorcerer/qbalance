# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Preserve a transpilation layout in the QPY ancilla graph."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from copy import copy
from typing import TYPE_CHECKING, Any, TypeVar

if TYPE_CHECKING:
    from qiskit.circuit import QuantumRegister, Qubit
    from qiskit.transpiler import Layout, TranspileLayout

_T = TypeVar("_T")
_INVALID_LAYOUT = "Invalid QBalance QPY ancilla layout"


def layout_has_ancillas(layout: TranspileLayout | None) -> bool:
    """Whether a layout references an ancilla bit or register."""
    if layout is None:
        return False

    from qiskit.circuit import AncillaQubit, AncillaRegister

    def is_ancilla(bit: Qubit | None) -> bool:
        return isinstance(bit, AncillaQubit) or isinstance(
            getattr(bit, "_register", None), AncillaRegister
        )

    for mapping in (layout.initial_layout, layout.final_layout):
        if mapping is None:
            continue
        if any(is_ancilla(bit) for bit in mapping.get_physical_bits().values()) or any(
            is_ancilla(bit) for bit in mapping.get_virtual_bits()
        ):
            return True
        if any(
            isinstance(register, AncillaRegister)
            or any(is_ancilla(bit) for bit in register)
            for register in mapping._regs
        ):
            return True
    return any(is_ancilla(bit) for bit in layout.input_qubit_mapping or ()) or any(
        is_ancilla(bit) for bit in layout._output_qubit_list or ()
    )


def layout_can_use_qpy_carrier(
    layout: TranspileLayout | None, wires: Sequence[Qubit]
) -> bool:
    """Whether native QPY can write and read this remapped layout."""
    if layout is None:
        return True

    # Both writers index the physical maps by every circuit position. They
    # encode the input mapping as another array and resolve final bits by wire.
    positions = set(range(len(wires)))
    initial = layout.initial_layout
    inputs = layout.input_qubit_mapping
    if initial is None:
        if inputs is not None:
            return False
    else:
        physical = initial.get_physical_bits()
        virtual = initial.get_virtual_bits()
        if (
            physical.keys() != positions
            or None in physical.values()
            or len(virtual) != len(physical)
            or virtual != {bit: position for position, bit in physical.items()}
        ):
            return False
        # Native layouts identify virtual owning registers by name alone.
        owners = {bit._register for bit in virtual if bit._register is not None}
        if len(owners) != len({register.name for register in owners}):
            return False
        if inputs is not None and (
            not inputs.keys() <= virtual.keys()
            or set(inputs.values()) != set(range(len(inputs)))
        ):
            return False

    final = layout.final_layout
    if final is not None:
        physical = final.get_physical_bits()
        if physical.keys() != positions or set(physical.values()) != set(wires):
            return False

    count = layout._input_qubit_count
    return count is None or 0 <= count <= len(wires)


def encode_layout(
    layout: TranspileLayout | None,
    bit_id: Callable[[Qubit], int],
    register_id: Callable[[QuantumRegister], int],
) -> dict[str, Any] | None:
    """Save layout order, positions, and references to the scoped ancilla graph."""
    if layout is None:
        return None

    def encode_mapping(mapping: Layout | None) -> dict[str, Any] | None:
        if mapping is None:
            return None
        return {
            "physical": [
                [position, None if bit is None else bit_id(bit)]
                for position, bit in mapping.get_physical_bits().items()
            ],
            "virtual": [
                [bit_id(bit), position]
                for bit, position in mapping.get_virtual_bits().items()
            ],
            # get_registers() returns a set. QPY does not retain this list.
            "registers": [register_id(register) for register in mapping._regs],
        }

    inputs = layout.input_qubit_mapping
    outputs = layout._output_qubit_list
    return {
        "initial": encode_mapping(layout.initial_layout),
        "input": (
            None
            if inputs is None
            else [[bit_id(bit), position] for bit, position in inputs.items()]
        ),
        "final": encode_mapping(layout.final_layout),
        "input_count": layout._input_qubit_count,
        "output": None if outputs is None else [bit_id(bit) for bit in outputs],
    }


def _reference(value: Any, resolve: Callable[[int], _T]) -> _T:
    if type(value) is not int or value < 0:
        raise ValueError(_INVALID_LAYOUT)
    return resolve(value)


def _mapping_rows(rows: Any) -> list[list[Any]]:
    if not isinstance(rows, list) or any(
        not isinstance(row, list) or len(row) != 2 for row in rows
    ):
        raise ValueError(_INVALID_LAYOUT)
    return rows


def _layout_index(value: Any) -> int:
    if type(value) is not int:
        raise ValueError(_INVALID_LAYOUT)
    return value


def decode_layout(
    record: Any,
    bit_for: Callable[[int], Qubit],
    register_for: Callable[[int], QuantumRegister],
) -> TranspileLayout | None:
    """Restore the saved layout using the same objects as the circuit graph."""
    if record is None:
        return None
    if not isinstance(record, dict) or set(record) != {
        "initial",
        "input",
        "final",
        "input_count",
        "output",
    }:
        raise ValueError(_INVALID_LAYOUT)

    from qiskit.transpiler import Layout, TranspileLayout

    def decode_virtual(rows: Any) -> dict[Qubit, int]:
        rows = _mapping_rows(rows)
        mapped = {
            _reference(bit, bit_for): _layout_index(position) for bit, position in rows
        }
        if len(mapped) != len(rows):
            raise ValueError(_INVALID_LAYOUT)
        return mapped

    def decode_mapping(data: Any) -> Layout | None:
        if data is None:
            return None
        if (
            not isinstance(data, dict)
            or set(data) != {"physical", "virtual", "registers"}
            or not isinstance(data["registers"], list)
        ):
            raise ValueError(_INVALID_LAYOUT)
        rows = _mapping_rows(data["physical"])
        physical = {
            _layout_index(position): None if bit is None else _reference(bit, bit_for)
            for position, bit in rows
        }
        if len(physical) != len(rows):
            raise ValueError(_INVALID_LAYOUT)
        layout = Layout()
        layout._p2v.update(physical)
        layout._v2p.update(decode_virtual(data["virtual"]))
        layout._regs = [
            _reference(register, register_for) for register in data["registers"]
        ]
        return layout

    inputs = record["input"]
    outputs = record["output"]
    input_count = record["input_count"]
    if outputs is not None and not isinstance(outputs, list):
        raise ValueError(_INVALID_LAYOUT)
    return TranspileLayout(
        decode_mapping(record["initial"]),
        None if inputs is None else decode_virtual(inputs),
        decode_mapping(record["final"]),
        None if input_count is None else _layout_index(input_count),
        None if outputs is None else [_reference(bit, bit_for) for bit in outputs],
    )


def remap_layout(
    layout: TranspileLayout | None,
    replace_bit: Callable[[Qubit], Qubit],
    replace_register: Callable[[QuantumRegister], QuantumRegister],
) -> TranspileLayout | None:
    """Substitute carrier bits and registers without changing layout positions."""
    if layout is None:
        return None

    def remap_mapping(mapping: Layout | None) -> Layout | None:
        if mapping is None:
            return None
        remapped = copy(mapping)
        remapped._p2v = {
            position: None if bit is None else replace_bit(bit)
            for position, bit in mapping.get_physical_bits().items()
        }
        remapped._v2p = {
            replace_bit(bit): position
            for bit, position in mapping.get_virtual_bits().items()
        }
        remapped._regs = [replace_register(register) for register in mapping._regs]
        return remapped

    remapped = copy(layout)
    remapped.initial_layout = remap_mapping(layout.initial_layout)
    remapped.final_layout = remap_mapping(layout.final_layout)
    if layout.input_qubit_mapping is not None:
        remapped.input_qubit_mapping = {
            replace_bit(bit): position
            for bit, position in layout.input_qubit_mapping.items()
        }
    if layout._output_qubit_list is not None:
        remapped._output_qubit_list = [
            replace_bit(bit) for bit in layout._output_qubit_list
        ]
    return remapped
