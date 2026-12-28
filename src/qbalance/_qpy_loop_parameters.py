# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Transport loop indices and vector-backed binders through native QPY."""

from __future__ import annotations

from typing import Any
from uuid import UUID, uuid4

import numpy as np

from qbalance._qpy_scalar_arguments import (
    decode_scalar_argument,
    encode_scalar_argument,
)

_PLACEHOLDER_PREFIX = "_qbalance_loop_"
_INVALID_INDICES = "Invalid QBalance QPY loop indices"
LoopParameterAliases = dict[tuple[str, str], tuple[Any, bool]]


def parameter_vector(name: str, size: int, root: UUID) -> Any:
    from qiskit.circuit import ParameterVector

    try:
        return ParameterVector(name, size, uuid=root)
    except TypeError:
        # Earlier Qiskit gives Python control of the root UUID, with no
        # constructor argument for it. Set it before creating any elements.
        vector = ParameterVector(name)
        vector._root_uuid = root
        vector.resize(size)
        return vector


def vector_element(vector: Any, index: int, identity: UUID) -> Any:
    from qiskit.circuit.parametervector import ParameterVectorElement

    try:
        element = ParameterVectorElement(vector, index)
        if element.uuid == identity:
            return element
    except TypeError:
        pass
    return ParameterVectorElement(vector, index, uuid=identity)


def _replace_indices(operation: Any, values: tuple[Any, ...] | range) -> Any:
    _, binder, body = operation.params
    rewritten = operation.copy()
    rewritten.params = [values, binder, body]
    return rewritten


def _loop_range_carrier(values: range) -> range | tuple[int, ...] | None:
    limit = 1 << 63
    start, stop, step = values.start, values.stop, values.step
    if all(-limit <= field < limit for field in (start, stop, step)):
        return None
    if not values:
        return ()
    last = values[-1]
    if not (-limit <= start < limit and -limit <= last < limit):
        return None
    if start == last:
        return (start,)
    # Narrow the exclusive stop while keeping the same last iteration.
    stop = last + (1 if step > 0 else -1)
    if -limit <= stop < limit and -limit <= step < limit:
        return range(start, stop, step)
    if start + step == last:
        return start, last
    return None


def encode_loop_indices(operation: Any) -> tuple[Any, dict[str, list[Any]]]:
    values = operation.params[0]
    if (
        isinstance(values, range)
        and (wire_range := _loop_range_carrier(values)) is not None
    ):
        return _replace_indices(operation, wire_range), {
            "range": [values.start, values.stop, values.step]
        }
    if not isinstance(values, tuple):
        return operation, {}
    carriers = []
    records: dict[str, list[Any]] = {}
    for index, value in enumerate(values):
        if isinstance(value, np.integer):
            # Both writers need an ordinary integer here. Legacy readers
            # turn a NumPy scalar payload into an unbindable array.
            carrier, record = encode_scalar_argument(value, rust_writer=True)
            if type(carrier) is int and record is not None:
                carriers.append(carrier)
                records[str(index)] = record
                continue
        carriers.append(value)
    if not records:
        return operation, {}
    return _replace_indices(operation, tuple(carriers)), records


def decode_loop_indices(operation: Any, records: Any) -> Any:
    from qiskit.circuit import ForLoopOp

    if type(operation) is not ForLoopOp or not isinstance(records, dict) or not records:
        raise ValueError(_INVALID_INDICES)
    values = operation.params[0]
    if "range" in records:
        fields = records["range"]
        if (
            len(records) != 1
            or not isinstance(fields, list)
            or len(fields) != 3
            or any(type(field) is not int for field in fields)
            or not fields[2]
        ):
            raise ValueError(_INVALID_INDICES)
        restored_range = range(*fields)
        wire_range = _loop_range_carrier(restored_range)
        if (
            wire_range is None
            or type(values) is not type(wire_range)
            or values != wire_range
        ):
            raise ValueError(_INVALID_INDICES)
        return _replace_indices(operation, restored_range)
    if not isinstance(values, tuple):
        raise ValueError(_INVALID_INDICES)
    restored = list(values)
    pending = set(records)
    for index, carrier in enumerate(values):
        key = str(index)
        if key in pending:
            value = decode_scalar_argument(carrier, records[key])
            if type(carrier) is not int or not isinstance(value, np.integer):
                raise ValueError(_INVALID_INDICES)
            restored[index] = value
            pending.remove(key)
    if pending:
        raise ValueError(_INVALID_INDICES)
    return _replace_indices(operation, tuple(restored))


def restore_legacy_loop_indices(operation: Any) -> Any:
    from qiskit.circuit import ForLoopOp

    if type(operation) is not ForLoopOp or not isinstance(
        values := operation.params[0], tuple
    ):
        return operation
    restored = tuple(
        (
            value[()]
            if isinstance(value, np.ndarray)
            and value.ndim == 0
            and np.issubdtype(value.dtype, np.integer)
            else value
        )
        for value in values
    )
    # Python QPY read old NumPy integer scalars as 0-D arrays. They need to
    # be scalars again before a loop pass can bind them to its parameter.
    if any(value is not new for value, new in zip(values, restored, strict=True)):
        return _replace_indices(operation, restored)
    return operation


def _restore_block_names(original: Any, rewritten: Any) -> None:
    from qiskit.circuit import ControlFlowOp

    if original is rewritten or len(original.data) != len(rewritten.data):
        return
    for source, assigned in zip(original.data, rewritten.data, strict=True):
        before, after = source.operation, assigned.operation
        if not isinstance(before, ControlFlowOp) or type(before) is not type(after):
            continue
        old_blocks, new_blocks = before.blocks, after.blocks
        if len(old_blocks) != len(new_blocks):
            continue
        for old, new in zip(old_blocks, new_blocks, strict=True):
            if old is not new:
                if new.name != old.name:
                    new.name = old.name
                _restore_block_names(old, new)


def _replace_binder(operation: Any, replacement: Any) -> Any:
    indexset, binder, body = operation.params
    # Qiskit only substitutes occurrences free in this body. An inner loop
    # binding the same element is a separate scope. Copy explicitly because
    # out-of-place assignment can append an autogenerated suffix to its name.
    assigned = body.copy()
    assigned.assign_parameters({binder: replacement}, inplace=True, strict=False)
    # Qiskit can bind nested control-flow bodies out of place even when the
    # enclosing assignment is in place. Preserve the names of those copies.
    _restore_block_names(body, assigned)
    rewritten = operation.copy()
    rewritten.params = [indexset, replacement, assigned]
    return rewritten


def encode_loop_parameter(operation: Any) -> tuple[Any, dict[str, Any] | None]:
    """Substitute a native-QPY-safe binder and record the original element."""
    from qiskit.circuit import ForLoopOp, Parameter
    from qiskit.circuit.parametervector import ParameterVectorElement

    if type(operation) is not ForLoopOp:
        return operation, None
    _, binder, body = operation.params
    if not isinstance(binder, ParameterVectorElement):
        return operation, None

    # Native QPY writes a vector binder as a standalone Parameter, which
    # leaves the vector element referenced by its body free on load.
    identifiers = {parameter.uuid for parameter in body.parameters}
    names = {parameter.name for parameter in body.parameters}
    while True:
        identity = uuid4()
        name = f"{_PLACEHOLDER_PREFIX}{identity.hex}"
        if identity not in identifiers and name not in names:
            break
    placeholder = Parameter(name, uuid=identity)
    vector = binder.vector
    return _replace_binder(operation, placeholder), {
        "vector": vector.name,
        "size": len(vector),
        "index": binder.index,
        "element_uuid": binder.uuid.hex,
        "placeholder_uuid": identity.hex,
    }


def _read_loop_parameter(
    operation: Any, record: Any
) -> tuple[str, int, int, UUID, Any]:
    from qiskit.circuit import ForLoopOp, Parameter

    if type(operation) is not ForLoopOp or not isinstance(record, dict):
        raise ValueError("Invalid QBalance QPY loop parameter record")
    name = record.get("vector")
    length = record.get("size")
    index = record.get("index")
    if (
        not isinstance(name, str)
        or type(length) is not int
        or length < 0
        or type(index) is not int
        or index < 0
    ):
        raise ValueError("Invalid QBalance QPY parameter vector")
    try:
        element_uuid = UUID(hex=record["element_uuid"])
        placeholder_uuid = UUID(hex=record["placeholder_uuid"])
        if index > element_uuid.int:
            raise ValueError("Loop parameter index exceeds its UUID")
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise ValueError("Invalid QBalance QPY loop parameter UUID") from error

    binder = operation.params[1]
    if (
        type(binder) is not Parameter
        or binder.uuid != placeholder_uuid
        or binder.name != f"{_PLACEHOLDER_PREFIX}{placeholder_uuid.hex}"
    ):
        raise ValueError("QBalance QPY loop record does not match its instruction")

    return name, length, index, element_uuid, binder


def loop_parameter_alias(operation: Any, record: Any) -> tuple[tuple[str, str], Any]:
    """Identify a saved loop placeholder and the original symbol it binds."""
    from qiskit.circuit import Parameter

    name, _, index, element_uuid, binder = _read_loop_parameter(operation, record)
    return (binder.uuid.hex, binder.name), Parameter(
        f"{name}[{index}]", uuid=element_uuid
    )


def restore_loop_parameter(operation: Any, record: Any) -> Any:
    """Reverse a saved substitution once the loop body has been decoded."""
    name, length, index, element_uuid, _ = _read_loop_parameter(operation, record)
    root_uuid = UUID(int=element_uuid.int - index)
    vector = parameter_vector(name, length, root_uuid)
    return _replace_binder(operation, vector_element(vector, index, element_uuid))
