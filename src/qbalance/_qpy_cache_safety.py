# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Check for circuit information QPY cannot preserve in the compile cache."""

from __future__ import annotations

from functools import cache
from typing import Any

import numpy as np

from qbalance._qpy import _has_unsafe_complex_replay, _uses_rust_qpy
from qbalance._qpy_library_instructions import (
    library_instruction_types,
    needs_library_transport,
)
from qbalance.utils import _circuit_schedule


@cache
def _qpy_operation_classes() -> tuple[tuple[Any, ...], type[Any], Any]:
    from qiskit import circuit
    from qiskit.circuit import controlflow, library
    from qiskit.quantum_info import Clifford

    return (circuit, controlflow, library), Clifford, getattr(library, "MCMTGate", None)


def _preserves_operation_class(operation: Any) -> bool:
    cls = type(operation)
    if cls.__module__ is not None and not cls.__module__.startswith("qiskit."):
        from qbalance._named_instructions import native_base_of_named_instruction

        return native_base_of_named_instruction(operation) is not None
    namespaces, clifford, mcmt_gate = _qpy_operation_classes()
    base = getattr(operation, "base_class", cls)
    if not isinstance(base, type):
        return False
    if base is mcmt_gate:
        # QPY reloads this native class as a plain ControlledGate.
        return False
    if base is not clifford and not any(
        getattr(namespace, base.__name__, None) is base for namespace in namespaces
    ):
        return False
    if cls is base:
        return True

    # Native gates and instructions use Qiskit-created singleton subclasses.
    # An arbitrary subclass can also advertise a native base_class, but QPY
    # would erase its identity, which the transpiler or target can distinguish.
    singleton = getattr(base, "_singleton_default_instance", None)
    if singleton is not None and cls is type(singleton):
        return True
    static = getattr(base, "_singleton_static_lookup", {})
    return any(cls is type(instance) for instance in static.values())


def cache_safe_circuit(circuit: Any, *, for_storage: bool = False) -> bool:
    """Whether the cache can safely transport this circuit's operation graph."""
    try:
        from qiskit import QuantumCircuit, qpy
    except ImportError:
        # QPY handles missing dependencies and lightweight test doubles.
        return True
    if not isinstance(circuit, QuantumCircuit):
        return True

    from qiskit.circuit import (
        AnnotatedOperation,
        ControlFlowOp,
        ControlledGate,
        Delay,
        ForLoopOp,
        Gate,
        Instruction,
        Parameter,
        ParameterExpression,
    )
    from qiskit.circuit.parametervector import ParameterVectorElement

    from qbalance._qpy_ancillas import has_ancilla_graph

    rust_writer = _uses_rust_qpy(qpy)
    visiting: set[int] = set()

    def unsafe_python_expression(value: Any) -> bool:
        if not isinstance(value, ParameterExpression) or isinstance(value, Parameter):
            return False
        if qpy.QPY_VERSION <= 15:
            from qbalance._qpy_legacy_replay import normalize_legacy_replay

            try:
                value = normalize_legacy_replay(value)
            except Exception:
                # An expression the legacy writer cannot repair must not
                # produce a cache entry that cannot be read back.
                return True
            if not isinstance(value, ParameterExpression) or isinstance(
                value, Parameter
            ):
                return False
        replay = value._qpy_replay
        parameters = set(value.parameters)
        if not replay:
            # The Python writer handles a lone symbol specially. An empty
            # replay otherwise loses declared symbols or cannot be loaded.
            return len(parameters) != 1 or not value.is_symbol()
        replay_parameters: set[Any] = set()
        for entry in replay:
            lhs = getattr(entry, "lhs", None)
            rhs = getattr(entry, "rhs", None)
            for operand in (lhs, rhs):
                if isinstance(operand, ParameterExpression):
                    replay_parameters.update(operand.parameters)
            if unsafe_python_expression(lhs) or unsafe_python_expression(rhs):
                return True
            if getattr(entry, "binds", None) is not None:
                # Supported substitutions were already rewritten above.
                return True
        # Simplification and gradients can change the replay's symbol set.
        return replay_parameters != parameters

    unsafe_expression = (
        _has_unsafe_complex_replay if rust_writer else unsafe_python_expression
    )

    def visit_argument(value: Any, rewritten: bool, repairs_annotations: bool) -> bool:
        if isinstance(value, QuantumCircuit):
            return visit_circuit(value, rewritten, repairs_annotations)
        if isinstance(value, np.ndarray):
            return type(value) is np.ndarray
        if isinstance(value, (tuple, list)):
            return type(value) in (tuple, list) and all(
                visit_argument(item, rewritten, repairs_annotations) for item in value
            )
        return not unsafe_expression(value)

    def visit_circuit(value: Any, rewritten: bool, repairs_annotations: bool) -> bool:
        identity = id(value)
        if type(value) is not QuantumCircuit or identity in visiting:
            return False
        # Before v18, a NUL prefix marks a single clbit. Such a register name
        # can collide with a clbit reference when QPY encodes a condition.
        if qpy.QPY_VERSION < 18 and any(
            register.name.startswith("\x00") for register in value.cregs
        ):
            return False
        if unsafe_expression(value.global_phase):
            return False
        if not rust_writer and value.parameters:
            # The circuit can still track symbols that were discarded when
            # a simplified expression was exposed as a plain Parameter.
            visible = set(getattr(value.global_phase, "parameters", ()))
            for entry in value.data:
                for argument in getattr(entry.operation, "params", ()):
                    visible.update(getattr(argument, "parameters", ()))
            if not set(value.parameters).issubset(visible):
                return False
        # Definitions outside the QBalance writer's traversal cannot rely
        # on its sidecar for wire, layout, or schedule details.
        if not rewritten and (
            has_ancilla_graph(value)
            or value.layout is not None
            or _circuit_schedule(value) is not None
        ):
            return False
        visiting.add(identity)
        try:
            return all(
                visit_operation(entry.operation, rewritten, repairs_annotations)
                for entry in value.data
            )
        finally:
            visiting.remove(identity)

    def visit_operation(
        operation: Any, rewritten: bool, repairs_annotations: bool
    ) -> bool:
        identity = id(operation)
        kind = type(operation)
        if identity in visiting or not _preserves_operation_class(operation):
            return False
        visiting.add(identity)
        try:
            if (
                for_storage
                and kind is library_instruction_types().get("PiecewiseChebyshevGate")
                and callable(operation.f_x)
            ):
                return False
            if not isinstance(operation, ControlFlowOp) and not all(
                visit_argument(parameter, rewritten, repairs_annotations)
                for parameter in getattr(operation, "params", ())
            ):
                return False
            if isinstance(operation, Delay):
                # The QBalance writer restores these fields only on delays it
                # reaches, not ones buried in a wrapper's base or definition.
                return rewritten or (
                    operation.unit in {"dt", "expr"}
                    and operation.label is None
                    and not isinstance(operation.duration, ParameterExpression)
                )
            if isinstance(operation, ControlFlowOp):
                if (
                    rust_writer
                    and isinstance(operation, ForLoopOp)
                    and isinstance(operation.params[1], ParameterVectorElement)
                ):
                    # The artifact writer restores this binder, but the raw
                    # fingerprint still encodes it as a standalone Parameter.
                    return False
                return all(
                    visit_circuit(block, rewritten, repairs_annotations)
                    for block in operation.blocks
                )
            if isinstance(operation, AnnotatedOperation):
                base = operation.base_op
                if rust_writer and isinstance(base, ControlFlowOp):
                    # A direct annotated block is not in the enclosing
                    # circuit's block table. Native QPY panics when writing it.
                    return False
                if (
                    for_storage
                    and rust_writer
                    and (
                        not repairs_annotations or isinstance(base, AnnotatedOperation)
                    )
                    and any(
                        isinstance(parameter, ParameterExpression)
                        and parameter.parameters
                        for parameter in getattr(base, "params", ())
                    )
                ):
                    # The base operation still holds its parameters on load,
                    # but they disappear from the enclosing circuit's bindings.
                    return False
                return visit_operation(
                    base,
                    rewritten=(
                        rewritten
                        and kind is AnnotatedOperation
                        and not isinstance(base, ControlFlowOp)
                    ),
                    repairs_annotations=(
                        repairs_annotations
                        and type(base) in (Gate, Instruction, ControlledGate)
                    ),
                )

            if isinstance(operation, ControlledGate):
                base = operation.base_gate
                if rust_writer and isinstance(base, ControlFlowOp):
                    return False
                rewritten = rewritten and kind is ControlledGate
                repairs_annotations = repairs_annotations and kind is ControlledGate
                if base is not None and not visit_operation(
                    base,
                    rewritten=rewritten and not isinstance(base, ControlFlowOp),
                    repairs_annotations=(
                        repairs_annotations
                        and type(base) in (Gate, Instruction, ControlledGate)
                    ),
                ):
                    return False
            if kind in (Gate, Instruction, ControlledGate) or needs_library_transport(
                operation
            ):
                # QPY archives these definitions. Do not expand the lazy
                # definitions of standard gates which QPY stores by name.
                definition = operation._definition
                if definition is not None:
                    return visit_circuit(definition, rewritten, repairs_annotations)
            return True
        finally:
            visiting.remove(identity)

    try:
        return visit_circuit(circuit, rewritten=True, repairs_annotations=True)
    except (AttributeError, TypeError, ValueError, RecursionError):
        # A graph that cannot be inspected safely must not turn the cache into
        # a failure mode for the compiler itself.
        return False
