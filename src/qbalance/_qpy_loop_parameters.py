# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Transport vector-backed loop binders through native QPY."""

from __future__ import annotations

from typing import Any
from uuid import UUID, uuid4

_PLACEHOLDER_PREFIX = "_qbalance_loop_"


def _replace_binder(operation: Any, replacement: Any) -> Any:
    indexset, binder, body = operation.params
    # Qiskit only substitutes occurrences free in this body. An inner loop
    # binding the same element is a separate scope.
    body = body.assign_parameters({binder: replacement}, strict=False)
    rewritten = operation.copy()
    rewritten.params = [indexset, replacement, body]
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


def restore_loop_parameter(operation: Any, record: Any) -> Any:
    """Reverse a saved substitution once the loop body has been decoded."""
    from qiskit.circuit import ForLoopOp, Parameter, ParameterVector
    from qiskit.circuit.parametervector import ParameterVectorElement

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
        root_uuid = UUID(int=element_uuid.int - index)
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise ValueError("Invalid QBalance QPY loop parameter UUID") from error

    binder = operation.params[1]
    if (
        type(binder) is not Parameter
        or binder.uuid != placeholder_uuid
        or binder.name != f"{_PLACEHOLDER_PREFIX}{placeholder_uuid.hex}"
    ):
        raise ValueError("QBalance QPY loop record does not match its instruction")

    try:
        vector = ParameterVector(name, length, uuid=root_uuid)
    except TypeError:
        # Earlier Qiskit gives Python control of the root UUID, with no
        # constructor argument for it. Set it before creating any elements.
        vector = ParameterVector(name)
        vector._root_uuid = root_uuid
        vector.resize(length)
        element = ParameterVectorElement(vector, index, uuid=element_uuid)
    else:
        element = ParameterVectorElement(vector, index)
    return _replace_binder(operation, element)
