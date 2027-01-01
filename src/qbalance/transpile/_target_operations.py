# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Callable, Iterable, Mapping
from functools import cache
from itertools import count
from typing import Any

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import (
    AnnotatedOperation,
    Barrier,
    ControlFlowOp,
    ControlledGate,
    EquivalenceLibrary,
    Gate,
    Instruction,
    Parameter,
    ParameterExpression,
)
from qiskit.circuit.controlflow import CONTROL_FLOW_OP_NAMES
from qiskit.circuit.exceptions import CircuitError
from qiskit.circuit.library import (
    CXGate,
    DiagonalGate,
    HamiltonianGate,
    Isometry,
    LinearFunction,
    PermutationGate,
    SXGate,
    UCRXGate,
    UCRYGate,
    UCRZGate,
    UnitaryGate,
    XGate,
)
from qiskit.circuit.library.standard_gates import get_standard_gate_name_mapping
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Operator
from qiskit.transpiler import TransformationPass
from qiskit.transpiler.exceptions import TranspilerError

from qbalance._named_instructions import (
    native_base_of_named_instruction,
    native_instruction_name,
)
from qbalance.utils import _replace_control_flow_blocks

_BUILTIN_DIRECTIVES = CONTROL_FLOW_OP_NAMES | {
    "barrier",
    "break_loop",
    "continue_loop",
    "diagonal",
    "initialize",
    "kraus",
    "multiplexer",
    "pauli",
    "snapshot",
    "store",
    "superop",
    "u0",
    "unitary",
}


def _unsupported_target_gate_error(
    name: str, qubits: tuple[int, ...]
) -> TranspilerError:
    error = TranspilerError(
        f"Unable to translate the circuit: it uses unsupported {name!r} on {qubits}."
    )
    if name == "u":
        error._qbalance_rejected_u = True
    return error


@cache
def _standard_operations() -> dict[str, Any]:
    return dict(get_standard_gate_name_mapping())


@cache
def _standard_operation_classes() -> frozenset[type]:
    return frozenset(
        operation.base_class for operation in _standard_operations().values()
    )


def _is_controlled_unitary(operation: Any) -> bool:
    return (
        type(operation) is ControlledGate
        and getattr(operation.base_gate, "base_class", None) is UnitaryGate
    )


def _is_fixed_array_gate(operation: Any) -> bool:
    return getattr(operation, "base_class", None) in (
        Isometry,
        LinearFunction,
        PermutationGate,
        UnitaryGate,
    ) or _is_controlled_unitary(operation)


def target_operation_matches(operation: Any, registered: Any) -> bool:
    """Check the identity of an operation independently of its target name."""
    if isinstance(registered, type):
        return isinstance(operation, registered)
    registered_class = native_base_of_named_instruction(registered) or getattr(
        registered, "base_class", type(registered)
    )
    operation_class = native_base_of_named_instruction(operation) or getattr(
        operation, "base_class", type(operation)
    )
    if operation_class is not registered_class:
        return False
    if registered_class in (Isometry, UnitaryGate):
        if registered_class is Isometry and (
            operation.num_ancillas_zero != registered.num_ancillas_zero
            or operation.num_ancillas_dirty != registered.num_ancillas_dirty
        ):
            return False
        return (
            operation.num_qubits == registered.num_qubits
            and len(operation.params) == len(registered.params) == 1
            and _same_parameter(operation.params[0], registered.params[0])
        )
    if registered_class in (LinearFunction, PermutationGate):
        # LinearFunction can keep the source circuit as non-semantic metadata.
        return (
            operation.num_qubits == registered.num_qubits
            and bool(operation.params)
            and len(operation.params) == len(registered.params)
            and _same_parameter(operation.params[0], registered.params[0])
            and (
                operation._definition is registered._definition
                or bool(operation.definition == registered.definition)
            )
        )
    if registered_class is HamiltonianGate:
        if (
            operation.num_qubits != registered.num_qubits
            or len(operation.params) != 2
            or len(registered.params) != 2
        ):
            return False
        matrix, time = operation.params
        expected_matrix, expected_time = registered.params
        flexible_time = isinstance(expected_time, ParameterExpression) and bool(
            expected_time.parameters
        )
        return _same_parameter(matrix, expected_matrix) and (
            flexible_time or _same_parameter(time, expected_time)
        )
    if registered_class in (DiagonalGate, UCRXGate, UCRYGate, UCRZGate):
        if (
            operation.num_qubits != registered.num_qubits
            or getattr(operation, "rot_axes", None)
            != getattr(registered, "rot_axes", None)
            or len(operation.params) != len(registered.params)
            or not all(
                _same_parameter(actual, expected)
                for actual, expected in zip(
                    operation.params, registered.params, strict=True
                )
            )
        ):
            return False
        if operation._definition is registered._definition:
            return True
        # Uniform rotations wrap their elementary decomposition in a
        # circuit-named instruction. Compare the bodies through those names.
        return bool(
            operation.definition.decompose(reps=2)
            == registered.definition.decompose(reps=2)
        )
    if isinstance(registered, ControlledGate) and (
        not isinstance(operation, ControlledGate)
        or operation.num_qubits != registered.num_qubits
        or operation.num_ctrl_qubits != registered.num_ctrl_qubits
        or operation.ctrl_state != registered.ctrl_state
    ):
        return False
    if registered_class in _standard_operation_classes():
        return True
    if isinstance(registered, ControlledGate):
        if (
            registered_class is ControlledGate
            and (
                type(operation) is not ControlledGate
                or type(registered) is not ControlledGate
            )
        ) or not target_operation_matches(operation.base_gate, registered.base_gate):
            return False
        # Open controls generate a public definition containing a closed copy
        # of this operation. Compare the stored implementations directly.
        expected = registered._definition
        actual = operation._definition
    elif isinstance(registered, Gate) or registered_class is Instruction:
        expected = registered.definition
        actual = operation.definition
    else:
        return True
    if expected is actual:
        return True
    if expected is None or actual is None:
        return False
    if len(registered.params) != len(operation.params):
        return False
    bindings = {
        template: value
        for template, value in zip(registered.params, operation.params, strict=True)
        if isinstance(template, Parameter) and template != value
    }
    if bindings:
        expected = expected.assign_parameters(bindings, strict=False)
    if actual == expected:
        return True
    if not _is_controlled_unitary(registered):
        return False
    # Older synthesis embeds independently named operations in this definition.
    # Compare the stored implementations, including any authored overrides.
    try:
        return bool(np.array_equal(Operator(actual).data, Operator(expected).data))
    except QiskitError:
        return False


def _supports_typed_alias(operation: Any) -> bool:
    """Whether an array-valued instruction can carry an alias as its native type."""
    return (
        isinstance(operation, (Gate, Isometry))
        and operation.base_class is type(operation)
        and (type(operation) is HamiltonianGate or _is_fixed_array_gate(operation))
        # Qiskit appends a control-state suffix to the name of open controls.
        and (
            not isinstance(operation, ControlledGate)
            or operation.ctrl_state.bit_count() == operation.num_ctrl_qubits
        )
    )


def target_alias_name_is_safe(name: str, operation: Any) -> bool:
    """Check whether a durable alias can use this name and parameter list."""
    native = native_instruction_name(operation)
    if (
        not isinstance(operation, (Gate, Isometry)) and native is None
    ) or name in _BUILTIN_DIRECTIVES:
        return False
    standard = _standard_operations().get(name)
    if standard is not None and not target_operation_matches(operation, standard):
        return False
    if native is not None or _supports_typed_alias(operation):
        return True
    try:
        Gate(name, operation.num_qubits, operation.params)
    except CircuitError:
        return False
    return True


def make_target_alias_gate(name: str, operation: Gate | Isometry) -> Gate | Isometry:
    """Carry the target's physical name with the original gate's semantics."""
    if not target_alias_name_is_safe(name, operation):
        raise TranspilerError(f"Unable to translate {operation.name!r} under {name!r}.")
    if _supports_typed_alias(operation):
        return operation.copy(name)
    alias = Gate(name, operation.num_qubits, operation.params, label=operation.label)
    definition = QuantumCircuit(operation.num_qubits, name="unnamed")
    if (
        isinstance(operation, CXGate)
        and operation.base_class is CXGate
        and operation.ctrl_state == 0
        and operation.label is not None
    ):
        # Some QPY readers restore open CX from an immutable singleton.
        # Carry the label on the alias instead of the definition's gate.
        operation = operation.to_mutable()
        operation.label = None
    definition.append(operation, definition.qubits)
    alias.definition = definition
    return alias


def sx_alias_names(target: Any) -> list[str]:
    """Find registrations that can safely carry an intrinsic SX pulse."""
    from qbalance.transpile.noise_aware_layout import (
        _gate_registration_supported,
        _registered_gate_names,
    )

    sx = SXGate()
    return [
        name
        for name in _registered_gate_names(target).get("sx", ())
        if name != sx.name
        and target_alias_name_is_safe(name, sx)
        and _gate_registration_supported(target, name, sx, None)
    ]


def add_sx_equivalences(library: EquivalenceLibrary, aliases: Iterable[str]) -> None:
    """Teach a local library the exact X-from-SX rule and target spellings."""
    x_from_sx = QuantumCircuit(1)
    x_from_sx.sx(0)
    x_from_sx.sx(0)
    library.add_equivalence(XGate(), x_from_sx)
    sx = SXGate()
    for name in aliases:
        physical_sx = QuantumCircuit(1)
        physical_sx.append(make_target_alias_gate(name, sx), [0])
        library.add_equivalence(sx, physical_sx)


def _same_parameter(left: Any, right: Any) -> bool:
    if left is right:
        return True
    if isinstance(left, ParameterExpression) or isinstance(right, ParameterExpression):
        return (
            isinstance(left, ParameterExpression)
            and isinstance(right, ParameterExpression)
            and left.parameters == right.parameters
            and bool(left == right)
        )
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        return (
            isinstance(left, np.ndarray)
            and isinstance(right, np.ndarray)
            and left.dtype == right.dtype
            and not left.dtype.hasobject
            and bool(np.array_equal(left, right))
        )
    return bool(left == right)


def target_alias_source(operation: Any, name: str, registered: Any) -> Gate | None:
    """Recognize a named carrier whose full definition is a supported source gate."""
    if (
        type(operation) is not Gate
        or not isinstance(registered, Gate)
        or operation.name != name
        or registered.name == name
        or operation.num_qubits != registered.num_qubits
    ):
        return None
    definition = operation._definition
    if (
        type(definition) is not QuantumCircuit
        or definition.num_qubits != operation.num_qubits
        or definition.num_clbits
        or definition.num_vars
        or definition.num_stretches
        or definition.layout is not None
        or not isinstance(definition.global_phase, (int, float))
        or definition.global_phase != 0.0
        or len(definition.data) != 1
    ):
        return None
    entry = definition.data[0]
    source = entry.operation
    if (
        entry.qubits != tuple(definition.qubits)
        or entry.clbits
        or not isinstance(source, Gate)
        or len(operation.params) != len(source.params)
        or not all(
            _same_parameter(claimed, used)
            for claimed, used in zip(operation.params, source.params, strict=True)
        )
        or not target_alias_name_is_safe(name, source)
        or not target_operation_matches(source, registered)
    ):
        return None
    return source


def target_registration_matches(operation: Any, name: str, registered: Any) -> bool:
    """Check a registration's identity, including an exact materialized alias."""
    return target_operation_matches(operation, registered) or (
        target_alias_source(operation, name, registered) is not None
    )


def target_name_conflicts(
    target: Any, operation: Any, qubits: tuple[int, ...] | None = None
) -> bool:
    """Whether the intrinsic name conflicts with a canonical registration."""
    name = operation.name
    get_operation = getattr(target, "operation_from_name", None)
    supports = getattr(target, "instruction_supported", None)
    if callable(get_operation) and callable(supports):
        names = getattr(target, "operation_names", ())
        names = names() if callable(names) else names
        if name in (names or ()):
            from qbalance.transpile.noise_aware_layout import (
                _gate_registration_supported,
            )

            return not _gate_registration_supported(target, name, operation, qubits)
    registered = _standard_operations().get(name)
    return registered is not None and not target_registration_matches(
        operation, name, registered
    )


def _operation_names(operations: Iterable[Any]) -> set[str]:
    """Collect names that a generated gate or controlled version must avoid."""
    names: set[str] = set()
    definitions: dict[int, QuantumCircuit] = {}
    pending = list(operations)
    while pending:
        operation = pending.pop()
        names.add(operation.name)
        if isinstance(operation, AnnotatedOperation):
            pending.append(operation.base_op)
        if isinstance(operation, ControlledGate) and operation.base_gate is not None:
            pending.append(operation.base_gate)
        blocks = tuple(getattr(operation, "blocks", None) or ())
        definition = getattr(operation, "_definition", None)
        if definition is not None:
            blocks = (*blocks, definition)
        for block in blocks:
            if id(block) not in definitions:
                definitions[id(block)] = block
                pending.extend(entry.operation for entry in block.data)
    return names


class ExpandConflictingDefinitions(TransformationPass):
    """Expand colliding custom operations before Qiskit looks up gate names."""

    def __init__(
        self,
        target: Any = None,
        *,
        defer_gate_aliases: bool = False,
        physical: bool = False,
        reserved_operations: Mapping[str, Any] | None = None,
        reserved_names: Iterable[str] = (),
    ):
        super().__init__()
        self._target = target
        self._physical = physical
        self._reserved_names = set(reserved_names)
        registrations = (
            {name: target.operation_from_name(name) for name in target.operation_names}
            if target is not None
            else {}
        )
        self._operations = {
            **_standard_operations(),
            **(reserved_operations or {}),
            **registrations,
        }
        self._aliases: dict[str, list[str]] = {}
        if defer_gate_aliases:
            for name, operation in registrations.items():
                native = native_instruction_name(operation)
                if isinstance(operation, (Gate, Isometry)) or native is not None:
                    intrinsic = native or operation.name
                    if name != intrinsic:
                        self._aliases.setdefault(intrinsic, []).append(name)

    def _has_alias(self, operation: Any, qubits: tuple[int, ...] | None) -> bool:
        from qbalance.transpile.noise_aware_layout import _gate_registration_supported

        native = native_instruction_name(operation)
        return (isinstance(operation, (Gate, Isometry)) or native is not None) and any(
            target_alias_name_is_safe(name, operation)
            and _gate_registration_supported(self._target, name, operation, qubits)
            for name in self._aliases.get(native or operation.name, ())
        )

    def _conflicts(self, operation: Any, *, annotated: bool) -> bool:
        if isinstance(operation, Barrier):
            return False
        name = operation.name
        registered = self._operations.get(name)
        if annotated and isinstance(operation, Gate):
            # Annotated synthesis uses the standard op's semantics even if
            # the backend assigns this name to a different custom gate.
            registered = _standard_operations().get(name, registered)
        return registered is not None and not target_registration_matches(
            operation, name, registered
        )

    def _annotated_base(self, operation: Any, new_name: Callable[[], str]) -> Any:
        if isinstance(operation, AnnotatedOperation):
            base = self._annotated_base(operation.base_op, new_name)
            if base is operation.base_op:
                return operation
            return AnnotatedOperation(base, operation.modifiers.copy())

        if not isinstance(operation, Gate):
            return operation
        conflict = self._conflicts(operation, annotated=True)
        if isinstance(operation, ControlledGate) and operation.base_gate is not None:
            conflict = conflict or self._conflicts(operation.base_gate, annotated=True)
        if not conflict and type(operation) is not Gate:
            return operation

        definition = operation.definition
        if definition is None:
            if conflict:
                raise TranspilerError(
                    f"Unable to translate {operation.name!r}: its annotated base "
                    "conflicts with a known operation and has no definition."
                )
            return operation
        dag = circuit_to_dag(definition)
        changed = self._expand(dag, None, new_name, annotated=True)
        if not changed and not conflict:
            return operation
        if isinstance(operation, ControlledGate):
            # With further controls Qiskit derives the name from base_gate,
            # so carry the full definition, including any open controls.
            result = Gate(
                new_name(),
                operation.num_qubits,
                operation.params,
                label=operation.label,
            )
            result.definition = dag_to_circuit(dag)
            return result
        result = operation.copy(name=new_name() if conflict else operation.name)
        if changed:
            result.definition = dag_to_circuit(dag)
        return result

    def _expand(
        self,
        dag: Any,
        physical: tuple[int, ...] | None,
        new_name: Callable[[], str],
        *,
        annotated: bool = False,
    ) -> bool:
        changed = False
        for node in dag.op_nodes():
            operation = node.op
            qubits = (
                tuple(physical[dag.find_bit(bit).index] for bit in node.qargs)
                if physical is not None
                else None
            )
            if self._conflicts(operation, annotated=annotated):
                if not annotated and self._has_alias(operation, qubits):
                    continue
                definition = operation.definition
                if definition is None:
                    raise TranspilerError(
                        f"Unable to translate {operation.name!r}: it conflicts with a known "
                        "operation and has no definition to expand."
                    )
                replacement = circuit_to_dag(definition)
                self._expand(replacement, qubits, new_name, annotated=annotated)
                dag.substitute_node_with_dag(node, replacement)
                changed = True
            elif isinstance(operation, ControlFlowOp):
                blocks = []
                for block in operation.blocks:
                    child = circuit_to_dag(block)
                    blocks.append(
                        dag_to_circuit(child)
                        if self._expand(child, qubits, new_name, annotated=annotated)
                        else block
                    )
                if any(
                    old is not new
                    for old, new in zip(operation.blocks, blocks, strict=True)
                ):
                    dag.substitute_node(
                        node,
                        _replace_control_flow_blocks(operation, blocks),
                        inplace=True,
                    )
                    changed = True
            elif isinstance(operation, AnnotatedOperation) or (
                annotated and type(operation) is Gate
            ):
                replacement = self._annotated_base(operation, new_name)
                if replacement is not operation:
                    dag.substitute_node(node, replacement, inplace=True)
                    changed = True
        return changed

    def run(self, dag: Any) -> Any:
        physical = tuple(range(dag.num_qubits())) if self._physical else None
        sequence = count()
        prefix = ""

        def new_name() -> str:
            nonlocal prefix
            if not prefix:
                from qiskit.circuit.equivalence_library import SessionEquivalenceLibrary

                names = (
                    set(self._operations) | self._reserved_names | _BUILTIN_DIRECTIVES
                )
                names.update(_operation_names(node.op for node in dag.op_nodes()))
                names.update(key.name for key in SessionEquivalenceLibrary.keys())
                prefix = "qbalance_annotated_"
                # Qiskit derives names by adding c-prefixes, an open-control
                # suffix, or an inverse suffix. Reserve the whole marker.
                while any(prefix in name for name in names):
                    prefix += "_"
            return f"{prefix}{next(sequence)}"

        self._expand(dag, physical, new_name)
        return dag
