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

from qbalance._qpy_loop_parameters import (
    LoopParameterAliases,
    parameter_vector,
    vector_element,
)

_INVALID = "Invalid QBalance QPY vector parameter record"


def is_retained_vector_parameter(parameter: Any) -> bool:
    from qiskit.circuit.parametervector import ParameterVectorElement

    return isinstance(parameter, ParameterVectorElement) and parameter.index >= len(
        parameter.vector
    )


def conflicting_vector_roots(circuit: Any) -> tuple[set[int], set[int]]:
    """Separate conflicting roots by whether any element has multiple descriptors."""
    from qiskit.circuit import ControlFlowOp, ParameterExpression
    from qiskit.circuit.parametervector import ParameterVectorElement

    descriptors: dict[int, tuple[str, int]] = {}
    element_descriptors: dict[UUID, tuple[str, int]] = {}
    conflicts: set[int] = set()
    ambiguous: set[int] = set()

    def visit(value: Any) -> None:
        if isinstance(value, (tuple, list)):
            for item in value:
                visit(item)
        elif isinstance(value, ParameterExpression):
            for parameter in value.parameters:
                if not isinstance(parameter, ParameterVectorElement):
                    continue
                descriptor = (parameter.vector.name, len(parameter.vector))
                root = parameter.uuid.int - parameter.index
                if (
                    element_descriptors.setdefault(parameter.uuid, descriptor)
                    != descriptor
                ):
                    ambiguous.add(root)
                if parameter.index >= descriptor[1]:
                    # Retained elements already get their own standalone record.
                    continue
                if descriptors.setdefault(root, descriptor) != descriptor:
                    conflicts.add(root)

    visit(circuit.global_phase)
    for entry in circuit.data:
        operation = entry.operation
        # Block bodies and circuit-valued arguments have separate vector tables.
        if not isinstance(operation, ControlFlowOp):
            visit(getattr(operation, "params", ()))
    return conflicts - ambiguous, ambiguous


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


def _remap_literal_sequence(
    value: tuple[Any, ...] | list[Any], path: str, remap: Callable[[Any, str], Any]
) -> tuple[Any, ...] | list[Any]:
    rewritten = tuple(
        remap(item, f"{path}.{index}") for index, item in enumerate(value)
    )
    if all(old is new for old, new in zip(value, rewritten, strict=True)):
        return value
    return list(rewritten) if isinstance(value, list) else rewritten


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
    split_roots: set[int],
    scoped_roots: set[int],
) -> tuple[
    Callable[[Any, str], Any], dict[str, list[Any]], dict[str, dict[str, list[Any]]]
]:
    from qiskit.circuit import Parameter, ParameterExpression
    from qiskit.circuit.parametervector import ParameterVectorElement

    mapping: dict[Any, Any] = {}
    records: dict[str, list[Any]] = {}
    uses: dict[str, dict[str, list[Any]]] = {}
    lexical_binders = {parameter: parameter for parameter in loop_binders}

    def remap(value: Any, path: str, *, honor_scope: bool = True) -> Any:
        if isinstance(value, (tuple, list)):
            # Loop binding does not rewrite vector elements inside literal sequences.
            return _remap_literal_sequence(
                value, path, partial(remap, honor_scope=False)
            )
        if not isinstance(value, ParameterExpression):
            return value
        local = {}
        for parameter in value.parameters:
            if not isinstance(parameter, ParameterVectorElement):
                continue
            vector = parameter.vector
            if honor_scope and parameter in lexical_binders:
                binder = lexical_binders[parameter]
                descriptor = [vector.name, len(vector), parameter.index]
                if isinstance(binder, ParameterVectorElement) and descriptor != [
                    binder.vector.name,
                    len(binder.vector),
                    binder.index,
                ]:
                    # Let the enclosing loop assign its temporary binder on
                    # the wire. Save any different descriptor at this use.
                    uses.setdefault(path, {})[parameter.uuid.hex] = descriptor
                continue
            if parameter in mapping:
                continue
            root = parameter.uuid.int - parameter.index
            if root in scoped_roots:
                # Equal elements can have different vector lengths in separate
                # arguments. Keep one wire identity and record each descriptor.
                local[parameter] = Parameter(parameter.name, uuid=parameter.uuid)
                uses.setdefault(path, {})[parameter.uuid.hex] = [
                    vector.name,
                    len(vector),
                    parameter.index,
                ]
            elif parameter.index >= len(vector) or root in split_roots:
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
        if local:
            applicable = {**applicable, **local}
        return _replace_parameters(value, applicable)

    return remap, records, uses


def vector_parameter_decoder(
    records: Any, uses: Any, parameters: Any, loop_aliases: LoopParameterAliases
) -> tuple[Callable[[Any, str], Any], set[str], set[str]]:
    from qiskit.circuit import Parameter, ParameterExpression
    from qiskit.circuit.parametervector import ParameterVectorElement

    if not isinstance(records, dict) or not isinstance(uses, dict):
        raise ValueError(_INVALID)
    pending = set(records)
    pending_uses = set(uses)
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

    def restore(parameter: Any, record: Any) -> Any:
        if (
            type(parameter) is not Parameter
            or not isinstance(record, list)
            or len(record) != 3
            or not isinstance(record[0], str)
            or type(record[1]) is not int
            or type(record[2]) is not int
            or record[1] < 0
            or not 0 <= record[2] <= parameter.uuid.int
        ):
            raise ValueError(_INVALID)
        name, size, index = record
        root = parameter.uuid.int - index
        vector_key = (name, size, root)
        vector = vectors.get(vector_key)
        if vector is None:
            vector = vectors[vector_key] = parameter_vector(name, size, UUID(int=root))
        replacement = (
            vector[index]
            if index < size
            else vector_element(vector, index, parameter.uuid)
        )
        if replacement.name != parameter.name:
            raise ValueError(_INVALID)
        return replacement

    def remap(value: Any, path: str) -> Any:
        if isinstance(value, tuple):
            return _remap_literal_sequence(value, path, remap)
        if not isinstance(value, ParameterExpression):
            return value
        local_records = uses.get(path, {})
        if not isinstance(local_records, dict) or (path in uses and not local_records):
            raise ValueError(_INVALID)
        local = {}
        for parameter in value.parameters:
            key = parameter.uuid.hex
            alias = loop_aliases.get((key, parameter.name)) if local_records else None
            if alias is not None and alias[0].uuid.hex in local_records:
                original, restore_binding = alias
                restored = restore(original, local_records[original.uuid.hex])
                local[parameter] = restored if restore_binding else parameter
            elif key in local_records:
                if key in records:
                    raise ValueError(_INVALID)
                original = parameter
                if isinstance(parameter, ParameterVectorElement):
                    original = Parameter(parameter.name, uuid=parameter.uuid)
                local[parameter] = restore(original, local_records[key])
            elif key in pending:
                mapping[parameter] = restore(parameter, records[key])
                pending.remove(key)
        if local_records:
            if len(local) != len(local_records):
                raise ValueError(_INVALID)
            pending_uses.remove(path)
            return _replace_parameters(value, {**mapping, **local})
        return _replace_parameters(value, mapping)

    return remap, pending, pending_uses
