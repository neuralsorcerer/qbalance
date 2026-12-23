# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Recover native gate labels and historical conditions in existing QPY files."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import cache
from itertools import product
from struct import Struct
from struct import error as StructError
from typing import Any, BinaryIO
from uuid import uuid4

from qbalance._qpy_rust_custom import (
    _RECORD,
    pauli_time_field,
    sparse_evolution_header_patches,
)
from qbalance._qpy_rust_fingerprint import (
    _ANNOTATION,
    _CIRCUIT,
    _FILE,
    _INSTRUCTION,
    _TYPED_DATA,
    _U32,
    _U64,
    _VARIABLE,
    _Cursor,
    _skip_annotations,
    _skip_registers,
)
from qbalance._qpy_rust_layout import layout_end
from qbalance._qpy_rust_parameters import _COUNT as _VECTOR_COUNT
from qbalance._qpy_rust_parameters import _VECTOR, visit_complex_replay_operands

_CALIBRATIONS = Struct("!H")
_BLOCK_OPERATIONS = {
    b"BoxOp",
    b"ForLoopOp",
    b"IfElseOp",
    b"SwitchCaseOp",
    b"WhileLoopOp",
    b"box",
    b"for_loop",
    b"if_else",
    b"switch_case",
    b"while_loop",
}


@cache
def _gate_templates() -> dict[str, Any]:
    from qiskit.circuit.library import (
        C3SXGate,
        C3XGate,
        C4XGate,
        CCXGate,
        CCZGate,
        CHGate,
        CSdgGate,
        CSGate,
        CSwapGate,
        CSXGate,
        CXGate,
        CYGate,
        CZGate,
    )

    # The Rust reader can label these gates once their native control is closed.
    return {
        gate.__name__: gate()
        for gate in (
            CXGate,
            CYGate,
            CZGate,
            CHGate,
            CSGate,
            CSdgGate,
            CSXGate,
            CCXGate,
            CCZGate,
            C3XGate,
            C3SXGate,
            C4XGate,
            CSwapGate,
        )
    }


@cache
def _legacy_control_parameter_counts() -> dict[type[Any], int]:
    from qiskit.circuit.library import (
        CPhaseGate,
        CRXGate,
        CRYGate,
        CRZGate,
        CU1Gate,
        CU3Gate,
        CUGate,
    )

    return {
        CPhaseGate: 1,
        CRXGate: 1,
        CRYGate: 1,
        CRZGate: 1,
        CU1Gate: 1,
        CU3Gate: 3,
        CUGate: 4,
    }


@cache
def _variable_control_types() -> dict[bytes, type[Any]]:
    from qiskit.circuit.library import MCPhaseGate, MCU1Gate

    return {gate.__name__.encode(): gate for gate in (MCPhaseGate, MCU1Gate)}


@cache
def _legacy_single_qubit_parameter_counts() -> dict[type[Any], int]:
    from qiskit.circuit.library import (
        HGate,
        IGate,
        PhaseGate,
        RGate,
        RXGate,
        RYGate,
        RZGate,
        SdgGate,
        SGate,
        SXdgGate,
        SXGate,
        TdgGate,
        TGate,
        U1Gate,
        U2Gate,
        U3Gate,
        UGate,
        XGate,
        YGate,
        ZGate,
    )

    return {
        HGate: 0,
        IGate: 0,
        XGate: 0,
        YGate: 0,
        ZGate: 0,
        SGate: 0,
        SdgGate: 0,
        SXGate: 0,
        SXdgGate: 0,
        TGate: 0,
        TdgGate: 0,
        PhaseGate: 1,
        RXGate: 1,
        RYGate: 1,
        RZGate: 1,
        U1Gate: 1,
        RGate: 2,
        U2Gate: 2,
        UGate: 3,
        U3Gate: 3,
    }


def _closed_variable_control_state(
    params: int, qubits: int, clbits: int, controls: int
) -> int | None:
    if params == 1 and not clbits and 1 <= controls <= 32 and qubits == controls + 1:
        return (1 << controls) - 1
    return None


def python_variable_control_header(
    file_obj: BinaryIO, custom_operations: dict[str, Any]
) -> tuple[type[Any], int] | None:
    """Identify a native variable-control entry that needs Python reader repair."""
    start = file_obj.tell()
    try:
        header = file_obj.read(_INSTRUCTION.size)
        if len(header) != _INSTRUCTION.size:
            return None
        name_size, _, params, qubits, clbits, _, _, _, controls, state = (
            _INSTRUCTION.unpack(header)
        )
        if (
            params == 0
            and clbits == 0
            and controls >= 3
            and qubits == controls + 1
            and state.bit_length() <= controls
            and name_size == len(b"MCXGate")
            and file_obj.read(name_size) == b"MCXGate"
            and "MCXGate" not in custom_operations
        ):
            from qiskit.circuit.library import MCXGate

            return MCXGate, state
        closed_state = _closed_variable_control_state(params, qubits, clbits, controls)
        if closed_state is None or state >= closed_state:
            return None
        kinds = _variable_control_types()
        if name_size not in {len(name) for name in kinds}:
            return None
        name = file_obj.read(name_size)
        kind = kinds.get(name)
        if kind is None or name.decode() in custom_operations:
            return None
        return kind, state
    finally:
        file_obj.seek(start)


def python_qft_base_header(
    file_obj: BinaryIO, custom_operations: dict[str, Any]
) -> tuple[int, str | None] | None:
    """Read the width and label of a native QFT base with no operands."""
    if "QFTGate" in custom_operations:
        return None
    start = file_obj.tell()
    try:
        header = file_obj.read(_INSTRUCTION.size)
        if len(header) != _INSTRUCTION.size:
            return None
        (
            name_size,
            label_size,
            params,
            qubits,
            clbits,
            extras,
            size,
            value,
            controls,
            state,
        ) = _INSTRUCTION.unpack(header)
        if (
            not qubits
            or any((params, clbits, extras, size, value, controls, state))
            or name_size != len(b"QFTGate")
            or file_obj.read(name_size) != b"QFTGate"
        ):
            return None
        label = file_obj.read(label_size)
        if len(label) != label_size:
            return None
        return qubits, label.decode("utf-8") if label else None
    finally:
        file_obj.seek(start)


def native_control_template(operation: Any) -> Any | None:
    """Return the exact closed gate template for a supported control family."""
    gate = getattr(operation, "base_class", None)
    template = _gate_templates().get(getattr(gate, "__name__", ""))
    if (
        template is not None
        and gate is template.base_class
        and isinstance(operation, gate)
    ):
        return template
    return None


def native_gate_label_key(operation: Any) -> tuple[str, int, int, str] | None:
    """Identify a labeled exact native gate or a four-control MCX carrier."""
    from qiskit.circuit.library import MCXGate

    if not getattr(operation, "label", None):
        return None
    kind = type(operation)
    single_params = _legacy_single_qubit_parameter_counts().get(kind)
    if (
        single_params is not None
        and operation.num_qubits == 1
        and operation.num_clbits == 0
        and len(operation.params) == single_params
    ):
        return kind.__name__, 0, 0, operation.label
    template = native_control_template(operation)
    if template is not None:
        return (
            template.base_class.__name__,
            operation.num_ctrl_qubits,
            operation.ctrl_state,
            operation.label,
        )
    parameter_count = _legacy_control_parameter_counts().get(kind)
    if (
        parameter_count is not None
        and operation.num_qubits == 2
        and operation.num_ctrl_qubits == 1
        and len(operation.params) == parameter_count
    ):
        return kind.__name__, 1, operation.ctrl_state, operation.label
    if kind in _variable_control_types().values() and (
        _closed_variable_control_state(
            len(operation.params),
            operation.num_qubits,
            operation.num_clbits,
            operation.num_ctrl_qubits,
        )
        is not None
    ):
        return (
            kind.__name__,
            operation.num_ctrl_qubits,
            operation.ctrl_state,
            operation.label,
        )
    if (
        isinstance(operation, MCXGate)
        and operation.base_class is MCXGate
        and operation.num_ctrl_qubits == 4
        and operation.num_qubits == 5
    ):
        return "MCXGate", 4, operation.ctrl_state, operation.label
    return None


def labeled_native_control(name: str, state: int, label: str | None) -> Any:
    return _gate_templates()[name].base_class(ctrl_state=state, label=label)


def is_open_control_reader_error(error: TypeError) -> bool:
    """Recognize the stock Rust reader's attempt to label a known singleton."""
    trace = error.__traceback__
    if trace is None:
        return False
    while trace.tb_next is not None:
        trace = trace.tb_next
    frame = trace.tb_frame
    operation = frame.f_locals.get("self")
    singleton = native_control_template(operation)
    return (
        singleton is not None
        and operation is singleton
        and frame.f_code is getattr(type(singleton).__setattr__, "__code__", None)
        and frame.f_locals.get("key") == "label"
    )


@dataclass(frozen=True)
class LegacyCondition:
    target: int | str
    value: int
    width: int


@dataclass(frozen=True)
class _GatePatch:
    name: bytes
    state: int
    carrier: bytes
    carrier_state: int
    controls: int
    name_offset: int
    control_offset: int
    label_offset: int
    label: bytes
    condition: LegacyCondition | None

    @property
    def namespace(self) -> tuple[bytes, int, int]:
        return self.carrier, self.controls, self.carrier_state

    @property
    def tag_width(self) -> int:
        return len(self.label) + (0 if self.condition is None else self.condition.width)


def _legacy_tuple_condition(
    register: bytes, value: int, version: int
) -> LegacyCondition | None:
    if not register or value < 0:
        return None
    if register.startswith(b"\x00"):
        index = register[1:]
        if value > 1:
            return None
        if version == 18:
            if len(index) != _U32.size:
                return None
            target = _U32.unpack(index)[0]
        else:
            if not index.isdigit():
                return None
            target = int(index)
        return LegacyCondition(target, value, len(register))
    if version == 18:
        if not register.startswith(b"\x01"):
            return None
        name = register[1:]
    else:
        name = register
    if not name:
        return None
    return LegacyCondition(name.decode(), value, len(register))


class _Reader:
    """Locate gate headers or parameter expressions in documented QPY frames."""

    def __init__(
        self,
        version: int,
        *,
        single_qubit_only: bool = False,
        visit_expression: Callable[[bytes, int, int], None] | None = None,
        visit_circuit_argument: Callable[[int, int], None] | None = None,
        sparse_lengths_in_bytes: bool | None = None,
    ) -> None:
        self.version = version
        self.single_qubit_only = single_qubit_only
        self.visit_expression = visit_expression
        self.visit_circuit_argument = visit_circuit_argument
        self.sparse_lengths_in_bytes = sparse_lengths_in_bytes
        self.sparse_headers: list[tuple[int, bytes]] = []
        self.recover_gates = visit_expression is None and visit_circuit_argument is None
        self.templates = (
            {}
            if single_qubit_only or not self.recover_gates
            else {name.encode(): op for name, op in _gate_templates().items()}
        )
        self.parameter_counts = (
            {
                gate.__name__.encode(): parameter_count
                for gate, parameter_count in _legacy_control_parameter_counts().items()
            }
            if version == 13 and not single_qubit_only and self.recover_gates
            else {}
        )
        self.single_qubit_counts = (
            {
                gate.__name__.encode(): count
                for gate, count in _legacy_single_qubit_parameter_counts().items()
            }
            if version == 13 and self.recover_gates
            else {}
        )
        self.patches: list[_GatePatch] = []
        self.carrier_labels: dict[tuple[bytes, int, int], set[bytes]] = {}
        self.has_native_condition = False
        self.unsafe_direct_condition = False

    def _nested(
        self,
        cursor: _Cursor,
        offset: int,
        size: int,
        read: Callable[[_Cursor, int], None],
    ) -> None:
        start = offset + cursor.offset
        child = _Cursor(cursor.take(size))
        read(child, start)
        if child.remaining:
            raise ValueError("Unexpected data after QPY record")

    def _value(
        self, cursor: _Cursor, offset: int, *, ordinary_argument: bool = False
    ) -> None:
        start = offset + cursor.offset
        tag, size = cursor.unpack(_TYPED_DATA)
        if tag == b"q":
            if ordinary_argument and self.visit_circuit_argument is not None:
                self.visit_circuit_argument(start, size)
                # Detached children are validated and repaired independently.
                cursor.take(size)
            else:
                self._nested(cursor, offset, size, self.circuit)
        elif tag == b"t":
            start = offset + cursor.offset
            payload = cursor.take(size)
            if size == 9 and payload[:1] in b"tpnums":
                return  # Duration and tuple share the same tag.
            items = _Cursor(payload)
            (count,) = items.unpack(_U64)
            for _ in range(count):
                self._value(items, start)
            if items.remaining:
                raise ValueError("Unexpected data after QPY tuple")
        else:
            self._parameter(cursor, offset, tag, size)

    def _parameter(self, cursor: _Cursor, offset: int, tag: bytes, size: int) -> None:
        start = offset + cursor.offset
        payload = cursor.take(size)
        if tag == b"e" and self.visit_expression is not None:
            self.visit_expression(payload, start, self.version)

    def _instruction(
        self,
        cursor: _Cursor,
        offset: int,
        *,
        custom_names: set[bytes],
        base_gate: bool = False,
    ) -> None:
        start = offset + cursor.offset
        (
            name_size,
            label_size,
            params,
            qubits,
            clbits,
            extras,
            size,
            condition_value,
            controls,
            state,
        ) = cursor.unpack(_INSTRUCTION)
        name_start = offset + cursor.offset
        name = cursor.take(name_size)
        label_start = offset + cursor.offset
        label = cursor.take(label_size)
        condition = extras & 3
        allow_block = name in _BLOCK_OPERATIONS and name not in custom_names
        if extras & ~0x83 or condition == 3 or (condition != 1 and size):
            raise ValueError("Invalid QPY instruction extras")
        if condition == 2:
            self._value(cursor, offset)
            condition_register = b""
        else:
            condition_register = cursor.take(size)
        operands = b"" if base_gate else cursor.take(5 * (qubits + clbits))
        migrated = None
        # A legacy tuple predicate can supply the tag bytes even without a label.
        if (
            self.recover_gates
            and (label or (condition and self.version == 13))
            and name not in custom_names
        ):
            template = self.templates.get(name)
            parameter_count = self.parameter_counts.get(name)
            single_count = self.single_qubit_counts.get(name)
            variable_control = (
                self.version == 13
                and not self.single_qubit_only
                and name in _variable_control_types()
            )
            if (
                label
                and name == b"MCXGate"
                and (params, qubits, clbits, controls)
                == (
                    0,
                    5,
                    0,
                    4,
                )
            ):
                self.carrier_labels.setdefault((name, controls, state), set()).add(
                    label
                )
            if (
                template is not None
                or parameter_count is not None
                or single_count is not None
                or variable_control
            ):
                expected = (
                    (0, template.num_qubits, 0, template.num_ctrl_qubits)
                    if template is not None
                    else (parameter_count, 2, 0, 1)
                )
                closed_state = template.ctrl_state if template is not None else 1
                if single_count is not None:
                    if (params, qubits, clbits, controls, state) != (
                        single_count,
                        1,
                        0,
                        0,
                        0,
                    ):
                        raise ValueError("Unexpected single-qubit QPY gate")
                    carrier, carrier_state = (name if condition else None), state
                elif variable_control:
                    closed_state = _closed_variable_control_state(
                        params, qubits, clbits, controls
                    )
                    if closed_state is None or state > closed_state:
                        raise ValueError("Unsupported variable-control QPY instruction")
                    carrier = name if condition else None
                    carrier_state = closed_state
                elif (
                    params,
                    qubits,
                    clbits,
                    controls,
                ) != expected or state > closed_state:
                    raise ValueError("Unexpected native QPY controlled instruction")
                elif parameter_count is not None:
                    # Mutable parameterized gates can carry a label in any state.
                    carrier, carrier_state = (name if condition else None), state
                elif name == b"C4XGate":
                    # This class has no Rust-native closed descriptor.
                    if b"MCXGate" in custom_names:
                        raise ValueError("QPY custom operation shadows the MCX carrier")
                    carrier, carrier_state = b"MCXGate", state
                elif state < closed_state or condition:
                    carrier, carrier_state = name, closed_state
                else:
                    carrier = None
                if carrier is None:
                    self.carrier_labels.setdefault((name, controls, state), set()).add(
                        label
                    )
                else:
                    if condition:
                        self.has_native_condition = True
                        if (
                            condition == 1
                            and not base_gate
                            and label_size + size <= 0xFFFF
                        ):
                            migrated = _legacy_tuple_condition(
                                condition_register, condition_value, self.version
                            )
                        if migrated is None:
                            self.unsafe_direct_condition = True
                    if not condition or migrated is not None:
                        self.patches.append(
                            _GatePatch(
                                name,
                                state,
                                carrier,
                                carrier_state,
                                controls,
                                name_start,
                                start + _INSTRUCTION.size - _U32.size,
                                label_start,
                                label,
                                migrated,
                            )
                        )
        if (
            condition
            and not allow_block
            and migrated is None
            and not self.single_qubit_only
            and self.recover_gates
        ):
            # Rust reuses absolute operands in the local body of an old c_if.
            if base_gate:
                self.unsafe_direct_condition = True
            else:
                local_operands = b"".join(
                    bit + _U32.pack(index)
                    for bit, count in ((b"q", qubits), (b"c", clbits))
                    for index in range(count)
                )
                if operands != local_operands:
                    self.unsafe_direct_condition = True
        for _ in range(params):
            self._value(cursor, offset, ordinary_argument=not allow_block)
        if extras & 0x80:
            (count,) = cursor.unpack(_U32)
            for _ in range(count):
                _, size = cursor.unpack(_ANNOTATION)
                cursor.take(size)

    def circuit(self, cursor: _Cursor, offset: int) -> None:
        name, phase_tag, phase, _, _, metadata, registers, operations, variables = (
            cursor.unpack(_CIRCUIT)
        )
        cursor.take(name)
        self._parameter(cursor, offset, phase_tag, phase)
        cursor.take(metadata)
        _skip_registers(cursor, self.version, registers)
        for _ in range(variables):
            _, _, name, kind = cursor.unpack(_VARIABLE)
            if kind not in b"bufd":
                raise ValueError("Unsupported QPY variable")
            cursor.take(name + (4 if kind == b"u" else 0))
        if self.version >= 15:
            _skip_annotations(cursor)
        if self.version == 18:
            (count,) = cursor.unpack(_VECTOR_COUNT)
            for _ in range(count):
                name, _, _ = cursor.unpack(_VECTOR)
                cursor.take(name)

        (count,) = cursor.unpack(_U64)
        custom_names: set[bytes] = set()
        bases = []
        for _ in range(count):
            name, kind, _, _, definition, size, _, _, base_size = cursor.unpack(_RECORD)
            custom_names.add(cursor.take(name))
            if definition != bool(size):
                raise ValueError("Invalid QPY custom operation definition")
            if kind in (b"g", b"i", b"c") and size:
                self._nested(cursor, offset, size, self.circuit)
            elif (
                kind == b"p"
                and size
                and (
                    self.visit_expression is not None
                    or self.sparse_lengths_in_bytes is not None
                )
            ):
                start = offset + cursor.offset
                payload = cursor.take(size)
                tag, time_start, time_end = pauli_time_field(payload, self.version)
                if tag == b"e" and self.visit_expression is not None:
                    self.visit_expression(
                        payload[time_start:time_end], start + time_start, self.version
                    )
                if self.version == 17 and self.sparse_lengths_in_bytes is not None:
                    self.sparse_headers.extend(
                        (start + position, blob)
                        for position, blob in sparse_evolution_header_patches(
                            payload, time_start, in_bytes=self.sparse_lengths_in_bytes
                        )
                    )
            elif kind in (b"g", b"i", b"c", b"a", b"p"):
                cursor.take(size)
            else:
                raise ValueError("Unsupported QPY custom operation")
            if base_size:
                bases.append((offset + cursor.offset, cursor.take(base_size)))
        for start, payload in bases:
            base = _Cursor(payload)
            self._instruction(base, start, custom_names=custom_names, base_gate=True)
            if base.remaining:
                raise ValueError("Unexpected data after QPY base operation")

        for _ in range(operations):
            self._instruction(cursor, offset, custom_names=custom_names)
        if self.version < 18 and cursor.unpack(_CALIBRATIONS) != (0,):
            raise ValueError("Unsupported QPY calibration records")
        cursor.offset = layout_end(cursor.data, self.version, cursor.offset)


def _labels_of_width(width: int) -> Iterator[bytes]:
    # QPY counts UTF-8 bytes. ASCII tags have a predictable width.
    for item in product(range(128), repeat=width):
        yield bytes(item)


@dataclass(frozen=True)
class GateLabel:
    gate: str
    state: int
    label: str | None
    condition: LegacyCondition | None


def restore_native_gate(operation: Any, record: GateLabel) -> Any:
    kind = type(operation)
    variable_control = kind in _variable_control_types().values()
    if (
        kind in _legacy_single_qubit_parameter_counts()
        or kind in _legacy_control_parameter_counts()
        or variable_control
    ):
        # Stock QPY has already restored the gate's parameters and UUIDs.
        gate = operation.to_mutable()
        if variable_control:
            gate.ctrl_state = record.state
        gate.label = record.label
        return gate
    return labeled_native_control(record.gate, record.state, record.label)


GateLabels = dict[tuple[str, int, int, str], GateLabel]


def _retag_control_instructions(
    data: bytes, reader: _Reader
) -> tuple[bytes, GateLabels] | None:
    spaces: dict[tuple[bytes, int, int], list[_GatePatch]] = {}
    for patch in reader.patches:
        spaces.setdefault(patch.namespace, []).append(patch)

    patched = bytearray(data)
    restored: GateLabels = {}
    for namespace, patches in spaces.items():
        existing = reader.carrier_labels.get(namespace, set())
        reserved = existing | {patch.label for patch in patches}
        used = set(existing)
        choices: dict[int, Iterator[bytes]] = {}
        tags: dict[tuple[bytes, int, bytes, LegacyCondition | None], bytes] = {}
        for patch in patches:
            key = patch.name, patch.state, patch.label, patch.condition
            if key not in tags:
                tag = patch.label
                if patch.condition is not None or tag in used:
                    width = patch.tag_width
                    if width not in choices:
                        choices[width] = _labels_of_width(width)
                    tag = next(
                        (item for item in choices[width] if item not in reserved), b""
                    )
                    if not tag:
                        return None
                    reserved.add(tag)
                used.add(tag)
                tags[key] = tag
                restored[
                    (
                        patch.carrier.decode(),
                        patch.controls,
                        patch.carrier_state,
                        tag.decode(),
                    )
                ] = GateLabel(
                    patch.name.decode(),
                    patch.state,
                    patch.label.decode() or None,
                    patch.condition,
                )
            tag = tags[key]
            if patch.condition is None:
                _U32.pack_into(patched, patch.control_offset, patch.carrier_state)
            else:
                # Absorb the tuple predicate into the temporary label. Loading
                # the carrier as a plain gate keeps its original ordered qargs.
                header = patch.name_offset - _INSTRUCTION.size
                fields = list(_INSTRUCTION.unpack_from(patched, header))
                fields[1] = patch.tag_width
                fields[5] &= ~3
                fields[6] = fields[7] = 0
                fields[-1] = patch.carrier_state
                _INSTRUCTION.pack_into(patched, header, *fields)
            start = patch.name_offset
            patched[start : start + len(patch.name)] = patch.carrier
            start = patch.label_offset
            patched[start : start + patch.tag_width] = tag
    return bytes(patched), restored


def _read_programs(
    data: bytes,
    *,
    single_qubit_only: bool = False,
    visit_expression: Callable[[bytes, int, int], None] | None = None,
    visit_circuit_argument: Callable[[int, int], None] | None = None,
    sparse_lengths_in_bytes: bool | None = None,
) -> _Reader:
    cursor = _Cursor(data)
    magic, version, _, _, _, count, _, kind = cursor.unpack(_FILE)
    if magic != b"QISKIT" or not 13 <= version <= 18 or kind != b"q" or not count:
        raise ValueError("Unsupported QPY file header")
    reader = _Reader(
        version,
        single_qubit_only=single_qubit_only,
        visit_expression=visit_expression,
        visit_circuit_argument=visit_circuit_argument,
        sparse_lengths_in_bytes=sparse_lengths_in_bytes,
    )
    if version >= 16:
        offsets = [cursor.unpack(_U64)[0] for _ in range(count)]
        if offsets[0] != cursor.offset:
            raise ValueError("Invalid QPY circuit offset")
        for start, end in zip(offsets, [*offsets[1:], len(data)], strict=True):
            if not start < end <= len(data):
                raise ValueError("Invalid QPY circuit offsets")
            circuit = _Cursor(data[start:end])
            reader.circuit(circuit, start)
            if circuit.remaining:
                raise ValueError("Unexpected data after QPY circuit")
    else:
        for _ in range(count):
            reader.circuit(cursor, 0)
        if cursor.remaining:
            raise ValueError("Unexpected data after QPY circuits")
    return reader


def native_qpy_readable_payload(
    data: bytes, *, reverse_complex: bool, sparse_lengths_in_bytes: bool | None = None
) -> tuple[bytes | None, dict[str, bytes]]:
    """Repair native reader hazards without changing archive offsets."""
    ranges: list[tuple[int, int]] = []
    offsets: list[int] = []

    def visit_argument(start: int, size: int) -> None:
        ranges.append((start, size))

    def visit_expression(payload: bytes, start: int, version: int) -> None:
        visit_complex_replay_operands(
            payload, version, lambda offset: offsets.append(start + offset)
        )

    try:
        reader = _read_programs(
            data,
            visit_circuit_argument=visit_argument,
            visit_expression=visit_expression if reverse_complex else None,
            sparse_lengths_in_bytes=sparse_lengths_in_bytes,
        )
    except (OverflowError, RecursionError, StructError, ValueError) as exc:
        if ranges:
            raise ValueError(
                "Cannot safely recover direct QPY circuit arguments"
            ) from exc
        if offsets:
            raise ValueError(
                "Cannot safely repair complex QPY replay operands"
            ) from exc
        return None, {}
    if not ranges and not offsets and not reader.sparse_headers:
        return data, {}

    patched = bytearray(data)
    for offset, blob in reader.sparse_headers:
        patched[offset : offset + len(blob)] = blob
    for offset in offsets:
        patched[offset : offset + 16] = (
            data[offset + 8 : offset + 16] + data[offset : offset + 8]
        )
    if not ranges:
        return bytes(patched), {}

    header = list(_FILE.unpack_from(data))
    header[5] = 1
    prefix = _FILE.pack(*header)
    if reader.version >= 16:
        prefix += _U64.pack(_FILE.size + _U64.size)
    nonce = uuid4().hex.encode("ascii")
    while nonce in data:
        nonce = uuid4().hex.encode("ascii")
    detached: dict[str, bytes] = {}
    for start, size in ranges:
        beginning = start + _TYPED_DATA.size
        end = beginning + size
        key = nonce + str(len(detached)).encode("ascii")
        if len(key) > size:
            raise ValueError("QPY circuit argument is too short for safe recovery")
        marker = key.ljust(size, b".")
        detached[marker.decode("ascii")] = prefix + data[beginning:end]
        patched[start : start + 1] = b"s"
        patched[beginning:end] = marker
    return bytes(patched), detached


def controlled_gate_readable_payload(
    data: bytes, *, historical_conditions: bool = False, single_qubit_only: bool = False
) -> tuple[bytes, GateLabels] | None:
    """Temporarily retag supported gates without changing byte offsets."""
    try:
        reader = _read_programs(data, single_qubit_only=single_qubit_only)
        if historical_conditions and not reader.has_native_condition:
            return None
        if not reader.patches or reader.unsafe_direct_condition:
            recovered = None
        else:
            recovered = _retag_control_instructions(data, reader)
        if recovered is None and historical_conditions:
            from qiskit.qpy.exceptions import QpyError

            raise QpyError("Cannot safely restore a legacy QPY direct condition")
        return recovered
    except (OverflowError, RecursionError, StructError, ValueError):
        return None
