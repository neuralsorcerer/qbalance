# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Transport vector elements that native QPY cannot reconstruct reliably."""

from __future__ import annotations

from collections.abc import Callable
from copy import copy
from functools import partial
from typing import Any
from uuid import UUID

from qbalance._qpy_loop_parameters import parameter_vector, vector_element

_INVALID = "Invalid QBalance QPY vector parameter record"


def is_retained_vector_parameter(parameter: Any) -> bool:
    from qiskit.circuit.parametervector import ParameterVectorElement

    return isinstance(parameter, ParameterVectorElement) and parameter.index >= len(
        parameter.vector
    )


def _replace_parameters(value: Any, mapping: dict[Any, Any]) -> Any:
    from qiskit.circuit import Parameter, ParameterExpression

    if not isinstance(value, ParameterExpression):
        return value
    if isinstance(value, Parameter):
        return mapping.get(value, value)
    used = {
        parameter: mapping[parameter]
        for parameter in value.parameters
        if parameter in mapping
    }
    return value.subs(used) if used else value


def _remap_tuple(
    value: tuple[Any, ...], remap: Callable[[Any], Any]
) -> tuple[Any, ...]:
    rewritten = tuple(remap(item) for item in value)
    return (
        value
        if all(old is new for old, new in zip(value, rewritten, strict=True))
        else rewritten
    )


def remap_operation(operation: Any, remap: Callable[[Any], Any]) -> Any:
    from qiskit.circuit import (
        AnnotatedOperation,
        ControlFlowOp,
        ControlledGate,
        Instruction,
    )

    # Block parameters and annotated bases have their own traversal. Loop
    # binders are lexical declarations, and use a separate representation.
    if not isinstance(operation, Instruction) or isinstance(
        operation, (AnnotatedOperation, ControlFlowOp)
    ):
        return operation

    params = operation.params
    rewritten = [remap(param) for param in params]
    if all(old is new for old, new in zip(params, rewritten, strict=True)):
        return operation
    operation = copy(operation)
    if isinstance(operation, ControlledGate):
        # A shallow copy still shares the object that owns controlled params.
        operation.base_gate = copy(operation.base_gate)
    operation.params = rewritten
    return operation


def vector_parameter_encoder(
    loop_binders: frozenset[Any],
) -> tuple[Callable[[Any], Any], dict[str, list[Any]]]:
    from qiskit.circuit import Parameter, ParameterExpression
    from qiskit.circuit.parametervector import ParameterVectorElement

    mapping: dict[Any, Any] = {}
    records: dict[str, list[Any]] = {}

    def remap(value: Any, *, honor_scope: bool = True) -> Any:
        if isinstance(value, tuple):
            # Qiskit stores tuples as literal arguments. A loop binding does
            # not rewrite vector elements stored inside them.
            return _remap_tuple(value, partial(remap, honor_scope=False))
        if not isinstance(value, ParameterExpression):
            return value
        for parameter in value.parameters:
            if (
                not isinstance(parameter, ParameterVectorElement)
                or parameter in mapping
                or (honor_scope and parameter in loop_binders)
            ):
                continue
            vector = parameter.vector
            if parameter.index >= len(vector):
                mapping[parameter] = Parameter(parameter.name, uuid=parameter.uuid)
                records[parameter.uuid.hex] = [
                    vector.name,
                    len(vector),
                    parameter.index,
                ]
        applicable = mapping
        if honor_scope and loop_binders:
            applicable = {
                parameter: replacement
                for parameter, replacement in mapping.items()
                if parameter not in loop_binders
            }
        return _replace_parameters(value, applicable)

    return remap, records


def vector_parameter_decoder(
    records: Any, parameters: Any
) -> tuple[Callable[[Any], Any], set[str]]:
    from qiskit.circuit import Parameter, ParameterExpression
    from qiskit.circuit.parametervector import ParameterVectorElement

    if not isinstance(records, dict):
        raise ValueError(_INVALID)
    pending = set(records)
    mapping = {}
    vectors = {
        (
            parameter.vector.name,
            len(parameter.vector),
            parameter.uuid.int - parameter.index,
        ): parameter.vector
        for parameter in parameters
        if isinstance(parameter, ParameterVectorElement)
    }

    def remap(value: Any) -> Any:
        if isinstance(value, tuple):
            return _remap_tuple(value, remap)
        if not isinstance(value, ParameterExpression):
            return value
        for parameter in value.parameters:
            key = parameter.uuid.hex
            if key not in pending:
                continue
            record = records[key]
            if (
                type(parameter) is not Parameter
                or not isinstance(record, list)
                or len(record) != 3
                or not isinstance(record[0], str)
                or type(record[1]) is not int
                or type(record[2]) is not int
                or not 0 <= record[1] <= record[2] <= parameter.uuid.int
            ):
                raise ValueError(_INVALID)
            name, size, index = record
            root = parameter.uuid.int - index
            vector_key = (name, size, root)
            vector = vectors.get(vector_key)
            if vector is None:
                vector = vectors[vector_key] = parameter_vector(
                    name, size, UUID(int=root)
                )
            replacement = vector_element(vector, index, parameter.uuid)
            if replacement.name != parameter.name:
                raise ValueError(_INVALID)
            mapping[parameter] = replacement
            pending.remove(key)
        return _replace_parameters(value, mapping)

    return remap, pending
