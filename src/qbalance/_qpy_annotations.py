# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Preserve annotated control states and powers beyond QPY's modifier fields."""

from __future__ import annotations

from typing import Any

import numpy as np

from qbalance._qpy_scalar_arguments import (
    decode_scalar_argument,
    encode_scalar_argument,
    integer_scalar_record,
)

_FIELD_BITS = 32
_INVALID = "Invalid QBalance QPY annotated control state"
_LARGE_POWER = 1 << 53
_POWER_CARRIER = "qbalance_exact_annotated_power"
_INVALID_POWER = "Invalid QBalance QPY annotated power"
_PowerRecords = dict[str, int | list[Any]]


def _split_control(width: int, state: int) -> list[Any]:
    from qiskit.circuit import ControlModifier

    # Each successive modifier prepends its controls. Emit the high bits
    # first so the low control bits still refer to the first input wires.
    chunks = []
    while width:
        size = min(width, _FIELD_BITS)
        chunks.append(ControlModifier(size, state & ((1 << size) - 1)))
        state >>= size
        width -= size
    return chunks[::-1]


def encode_annotated_controls(operation: Any) -> tuple[Any, list[list[int]]]:
    from qiskit.circuit import AnnotatedOperation, ControlModifier

    if type(operation) is not AnnotatedOperation:
        return operation, []
    carrier: list[Any] = []
    records = []
    for modifier in operation.modifiers:
        if (
            type(modifier) is ControlModifier
            and modifier.ctrl_state.bit_length() > _FIELD_BITS
        ):
            width = modifier.num_ctrl_qubits
            state = modifier.ctrl_state
            records.append([len(carrier), width, state])
            carrier.extend(_split_control(width, state))
        else:
            carrier.append(modifier)
    if not records:
        return operation, []
    return AnnotatedOperation(operation.base_op, carrier), records


def decode_annotated_controls(operation: Any, records: Any) -> Any:
    from qiskit.circuit import AnnotatedOperation, ControlModifier

    if (
        type(operation) is not AnnotatedOperation
        or not isinstance(records, list)
        or not records
    ):
        raise ValueError(_INVALID)
    carrier = operation.modifiers
    modifiers = []
    cursor = 0
    for record in records:
        if (
            not isinstance(record, list)
            or len(record) != 3
            or any(type(value) is not int for value in record)
        ):
            raise ValueError(_INVALID)
        offset, width, state = record
        if (
            not cursor <= offset < len(carrier)
            or not _FIELD_BITS < state.bit_length() <= width <= operation.num_qubits
            or state < 0
        ):
            raise ValueError(_INVALID)
        chunks = _split_control(width, state)
        end = offset + len(chunks)
        if carrier[offset:end] != chunks:
            raise ValueError(_INVALID)
        modifiers.extend(carrier[cursor:offset])
        modifiers.append(ControlModifier(width, state))
        cursor = end
    modifiers.extend(carrier[cursor:])
    return AnnotatedOperation(operation.base_op, modifiers)


def encode_annotated_powers(
    operation: Any,
) -> tuple[Any, _PowerRecords, _PowerRecords, _PowerRecords]:
    from qiskit import QuantumCircuit
    from qiskit.circuit import AnnotatedOperation, Instruction, PowerModifier

    if type(operation) is not AnnotatedOperation:
        return operation, {}, {}, {}
    records: _PowerRecords = {}
    has_floating_power = False
    needs_opaque = False
    for index, modifier in enumerate(operation.modifiers):
        if type(modifier) is not PowerModifier:
            continue
        power = modifier.power
        if isinstance(power, np.floating) and np.isfinite(power):
            carrier, scalar = encode_scalar_argument(
                power, rust_writer=True, numeric_gate=True
            )
            if scalar is None:
                continue
            records[str(index)] = ["float", carrier.hex(), scalar]
            has_floating_power = True
        elif isinstance(power, (int, np.integer)) and not isinstance(
            power, np.timedelta64
        ):
            value = int(power)
            if isinstance(power, np.integer):
                scalar = integer_scalar_record(power)
                if scalar is None:
                    continue
                records[str(index)] = [hex(value), scalar]
            else:
                records[str(index)] = value
        else:
            continue
        needs_opaque |= _requires_opaque_power(power)
    if not needs_opaque:
        # Even an exactly representable float selects a different power
        # algorithm in Qiskit. Save the source type for the QBalance reader.
        if has_floating_power:
            return operation, {}, {}, records
        return operation, {}, records, {}

    modifiers = [
        PowerModifier(1.0) if str(index) in records else modifier
        for index, modifier in enumerate(operation.modifiers)
    ]
    body = QuantumCircuit(
        operation.num_qubits, operation.num_clbits, name=_POWER_CARRIER
    )
    body.append(
        AnnotatedOperation(operation.base_op, modifiers),
        body.qubits,
        body.clbits,
        copy=False,
    )
    # Do not give a plain QPY reader an executable, rounded power. It sees
    # an opaque instruction; QBalance restores the annotation and its bindings.
    return (
        Instruction(_POWER_CARRIER, body.num_qubits, body.num_clbits, [(body,)]),
        records,
        {},
        {},
    )


def _requires_opaque_power(power: Any) -> bool:
    if isinstance(power, np.floating):
        carrier = float(power)
        return not np.isfinite(carrier) or bool(power != carrier)
    return abs(int(power)) >= _LARGE_POWER


def _decode_power(record: Any) -> int | np.integer | np.floating:
    if type(record) is int:
        return record
    if not isinstance(record, list):
        raise ValueError(_INVALID_POWER)
    try:
        match record:
            case ["float", str() as digits, scalar]:
                carrier = float.fromhex(digits)
                restored = decode_scalar_argument(
                    carrier, scalar, numpy_float_only=True
                )
                if carrier.hex() == digits and np.isfinite(restored):
                    return restored
            case [str() as digits, scalar]:
                value = int(digits, 16)
                restored = decode_scalar_argument(value, scalar)
                if (
                    hex(value) == digits
                    and isinstance(restored, np.integer)
                    and int(restored) == value
                ):
                    return restored
    except (OverflowError, ValueError) as error:
        raise ValueError(_INVALID_POWER) from error
    raise ValueError(_INVALID_POWER)


def decode_annotated_powers(carrier: Any, records: Any, *, opaque: bool = True) -> Any:
    from qiskit import QuantumCircuit
    from qiskit.circuit import AnnotatedOperation, Instruction, PowerModifier

    annotation = carrier
    if opaque:
        if (
            type(carrier) is not Instruction
            or carrier.name != _POWER_CARRIER
            or carrier._definition is not None
            or len(carrier.params) != 1
            or not isinstance(items := carrier.params[0], tuple)
            or len(items) != 1
            or not isinstance(body := items[0], QuantumCircuit)
            or len(body.data) != 1
            or body.num_qubits != carrier.num_qubits
            or body.num_clbits != carrier.num_clbits
        ):
            raise ValueError(_INVALID_POWER)
        entry = body.data[0]
        if entry.qubits != tuple(body.qubits) or entry.clbits != tuple(body.clbits):
            raise ValueError(_INVALID_POWER)
        annotation = entry.operation
    if (
        type(annotation) is not AnnotatedOperation
        or not isinstance(records, dict)
        or not records
    ):
        raise ValueError(_INVALID_POWER)
    modifiers = annotation.modifiers.copy()
    unrestored = set(records)
    needs_opaque = False
    for index, modifier in enumerate(modifiers):
        key = str(index)
        if key not in records:
            continue
        power = _decode_power(records[key])
        carrier_power = float(power) if isinstance(power, np.floating) else int(power)
        if modifier != PowerModifier(1.0 if opaque else carrier_power):
            raise ValueError(_INVALID_POWER)
        needs_opaque |= _requires_opaque_power(power)
        modifiers[index] = PowerModifier(power)
        unrestored.remove(key)
    if unrestored or needs_opaque != opaque:
        raise ValueError(_INVALID_POWER)
    return AnnotatedOperation(annotation.base_op, modifiers)


def annotated_power_scope(
    encoding: dict[str, Any], path: str
) -> tuple[dict[str, Any], str]:
    """Map an unwrapped operation path to its saved circuit scope."""
    if not encoding.get("annotated_powers"):
        return encoding, path

    wire_path = ""
    for component in path.split("."):
        wire_path = f"{wire_path}.{component}" if wire_path else component
        if wire_path in encoding.get("annotated_powers", {}):
            # The original annotation is instruction 0 in the circuit held
            # by the carrier's first parameter, a single-element tuple.
            encoding = encoding.get("children", {}).get(f"{wire_path}.params.0.0", {})
            wire_path = "0"
    return encoding, wire_path
