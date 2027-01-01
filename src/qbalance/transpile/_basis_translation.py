# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Callable, Iterator
from copy import copy
from functools import cache, wraps
from inspect import getattr_static
from typing import Any

from qiskit import QuantumCircuit
from qiskit.circuit import ControlFlowOp, EquivalenceLibrary, ForLoopOp, Gate, Parameter
from qiskit.circuit.equivalence_library import SessionEquivalenceLibrary
from qiskit.circuit.library import (
    HamiltonianGate,
    SwapGate,
    UGate,
    UnitaryGate,
)
from qiskit.converters import circuit_to_dag
from qiskit.dagcircuit import DAGCircuit
from qiskit.passmanager import BaseController
from qiskit.transpiler import Target
from qiskit.transpiler.exceptions import TranspilerError
from qiskit.transpiler.passes import BasisTranslator, GatesInBasis
from qiskit.transpiler.preset_passmanagers import generate_translation_passmanager

from qbalance.transpile._synthesis_switch import _basis_with_switch_labels
from qbalance.transpile._target_aliases import CheckTargetAliasBasis
from qbalance.transpile._target_operations import (
    _is_fixed_array_gate,
    _unsupported_target_gate_error,
    add_sx_equivalences,
    sx_alias_names,
    target_alias_name_is_safe,
)
from qbalance.transpile._target_rx import (
    _bounded_parameters_are_supported,
    _has_bounded_native_u,
    _NormalizeUPhases,
    _rewrite_pulses,
)
from qbalance.transpile.noise_aware_layout import (
    _gate_registration_supported,
    _registered_gate_names,
    _target_gate_alias,
)
from qbalance.utils import finite_float_or_none

_PHYSICAL_BLOCK_BASIS = "qbalance_physical_block_basis"


def preserve_timed_global_basis(task: BasisTranslator) -> None:
    """Keep timed global gates global in the legacy translator's indices."""
    non_global = getattr(task, "_non_global_operations", None)
    if type(task) is not BasisTranslator or not non_global:
        return
    target = task._target
    if not isinstance(target, Target) or getattr_static(
        target, "get_non_global_operation_names"
    ) is not getattr_static(Target, "get_non_global_operation_names"):
        return
    global_names = {
        name
        for name in non_global
        if getattr(target[name].get(None), "duration", None) is not None
    }
    if not global_names:
        return
    # Old Qiskit classified a registration with both local and global rows as
    # local only. Correct its translation indices without changing the Target.
    task._non_global_operations = [
        name for name in non_global if name not in global_names
    ]
    by_qargs = task._qargs_with_non_global_operation
    for qargs, names in list(by_qargs.items()):
        names.difference_update(global_names)
        if not names:
            del by_qargs[qargs]


def _missing_equivalence(error: TranspilerError) -> bool:
    return bool(
        error.args
        and isinstance(error.args[0], str)
        and error.args[0].startswith(
            "Unable to translate the operations in the circuit:"
        )
    )


@cache
def _basis_translator_uses_block_local_wires() -> bool:
    target = Target(num_qubits=2)
    target.add_instruction(
        UGate(Parameter("theta"), Parameter("phi"), Parameter("lambda")),
        {(1,): None},
        angle_bounds=[(0, 0.25), None, None],
    )
    target.add_instruction(ForLoopOp, name="for_loop")
    circuit = QuantumCircuit(2)
    with circuit.for_loop(range(2)):
        circuit.u(0.2, 0.0, 0.0, 1)
    try:
        BasisTranslator(EquivalenceLibrary(), None, target=target).run(
            circuit_to_dag(circuit)
        )
    except TranspilerError as error:
        return _missing_equivalence(error)
    return False


def _operation_wires(
    dag: DAGCircuit, physical: tuple[int, ...]
) -> Iterator[tuple[Any, tuple[int, ...], tuple[int, ...]]]:
    for node in dag.op_nodes():
        operation = node.op
        local = tuple(dag.find_bit(bit).index for bit in node.qargs)
        qubits = tuple(physical[index] for index in local)
        yield operation, local, qubits
        if isinstance(operation, ControlFlowOp):
            for block in operation.blocks:
                yield from _operation_wires(circuit_to_dag(block), qubits)


def _bounded_u_angles_on_misindexed_wire(
    dag: DAGCircuit, target: Target, physical: tuple[int, ...]
) -> tuple[float, float, float] | None:
    for operation, local, qubits in _operation_wires(dag, physical):
        if (
            local == qubits
            or not isinstance(operation, UGate)
            or operation.base_class is not UGate
            or operation.name != "u"
            or operation.is_parameterized()
            or target.instruction_supported("u", qargs=local)
        ):
            continue
        theta, phi, lam = (finite_float_or_none(param) for param in operation.params)
        if theta is None or phi is None or lam is None:
            continue
        angles = (theta, phi, lam)
        if target.supported_angle_bound("u", angles) and _gate_registration_supported(
            target, "u", operation, qubits
        ):
            return angles
    return None


def _has_unavailable_gate(dag: DAGCircuit, target: Target) -> bool:
    names = _registered_gate_names(target)
    physical = tuple(range(dag.num_qubits()))
    for operation, _, qubits in _operation_wires(dag, physical):
        if not isinstance(operation, Gate) or target.instruction_supported(
            operation.name, qargs=qubits
        ):
            continue
        aliases = [
            name
            for name in names.get(operation.name, [])
            if target_alias_name_is_safe(name, operation)
        ]
        # Subsequent target naming can still legalize an exact physical alias.
        if _target_gate_alias(target, operation, qubits, aliases) is None:
            return True
    return False


def _has_remapped_native_gate(dag: DAGCircuit, target: Target) -> bool:
    """Detect a native block gate whose local indices would pick the wrong wires."""
    return any(
        local != physical
        and isinstance(operation, Gate)
        and _gate_registration_supported(target, operation.name, operation, physical)
        and not _gate_registration_supported(target, operation.name, operation, local)
        for operation, local, physical in _operation_wires(
            dag, tuple(range(dag.num_qubits()))
        )
    )


def _compact_physical_fragment(
    translated: DAGCircuit, target: Target, qubits: tuple[int, ...]
) -> DAGCircuit | None:
    local = {wire: index for index, wire in enumerate(qubits)}
    compact = QuantumCircuit(len(qubits), global_phase=translated.global_phase)
    for node in translated.topological_op_nodes():
        gate = node.op
        wires = tuple(translated.find_bit(bit).index for bit in node.qargs)
        if (
            not isinstance(gate, Gate)
            or node.cargs
            or any(wire not in local for wire in wires)
            or not _gate_registration_supported(target, gate.name, gate, wires)
        ):
            return None
        compact.append(gate, [local[wire] for wire in wires])
    return circuit_to_dag(compact)


def _recover_physical_basis(
    dag: DAGCircuit,
    target: Target,
    run: Callable[[DAGCircuit], DAGCircuit],
    *,
    normalize: Callable[[DAGCircuit], DAGCircuit] | None = None,
) -> DAGCircuit | None:
    """Keep native leaves and translate the others on their physical operands."""
    physical = tuple(range(dag.num_qubits()))
    check = CheckTargetAliasBasis(target)
    if check._in_basis(dag, physical):
        return dag

    def translate_gate(operation: Any, qubits: tuple[int, ...], _: bool) -> Any | None:
        if not isinstance(operation, Gate) or _gate_registration_supported(
            target, operation.name, operation, qubits
        ):
            return None
        # The stock pass reads wire indices from a flat DAG correctly. Use
        # the original Target and equivalence library, without remapping it.
        isolated = QuantumCircuit(len(physical))
        isolated.append(operation, qubits)
        try:
            translated = run(circuit_to_dag(isolated))
            if normalize is not None:
                translated = normalize(translated)
        except TranspilerError:
            return None

        return _compact_physical_fragment(translated, target, qubits)

    candidate = copy(dag)
    if _rewrite_pulses(candidate, physical, translate_gate) and check._in_basis(
        candidate, physical
    ):
        return candidate
    return None


def _recover_bounded_u_basis(
    dag: DAGCircuit, target: Target, run: Callable[[DAGCircuit], DAGCircuit]
) -> DAGCircuit | None:
    physical = tuple(range(dag.num_qubits()))
    if not dag.control_flow_op_nodes():
        return None
    native_angles = _bounded_u_angles_on_misindexed_wire(dag, target, physical)
    if native_angles is None:
        return None

    normalize = _NormalizeUPhases(target, bounded=True)
    candidate = _recover_physical_basis(dag, target, run, normalize=normalize.run)
    if candidate is dag or (
        candidate is not None
        and _bounded_parameters_are_supported(
            (operation for operation, _, _ in _operation_wires(candidate, physical)),
            target,
            native_angles,
        )
    ):
        return candidate
    return None


def _preserve_bounded_u_basis(
    run: Callable[[DAGCircuit], DAGCircuit], target: Target
) -> Callable[[DAGCircuit], DAGCircuit]:
    @wraps(run)
    def translate(dag: DAGCircuit) -> DAGCircuit:
        try:
            translated = run(dag)
        except TranspilerError as error:
            if _missing_equivalence(error):
                recovered = _recover_bounded_u_basis(dag, target, run)
                if recovered is not None:
                    return recovered
            raise

        # Later passes may still legalize numerical parameters on supported wires.
        if (
            translated is not dag
            and dag.control_flow_op_nodes()
            and _has_unavailable_gate(translated, target)
        ):
            recovered = _recover_bounded_u_basis(dag, target, run)
            if recovered is not None:
                return recovered
        return translated

    return translate


def _basis_with_sx_alias_recovery(
    task: BasisTranslator, run: Callable[[DAGCircuit], DAGCircuit]
) -> Callable[[DAGCircuit], DAGCircuit]:
    if task._equiv_lib is not SessionEquivalenceLibrary or task._min_qubits > 1:
        return run

    library = None

    @wraps(run)
    def translate(dag: DAGCircuit) -> DAGCircuit:
        nonlocal library
        try:
            return run(dag)
        except TranspilerError as error:
            if not _missing_equivalence(error):
                raise
            if library is None:
                aliases = sx_alias_names(task._target)
                if not aliases:
                    raise
                library = EquivalenceLibrary(base=SessionEquivalenceLibrary)
                add_sx_equivalences(library, aliases)
            # Only this compiler's translator sees the extra equivalents.
            task._equiv_lib = library
            try:
                return run(dag)
            except TranspilerError:
                raise error from None
            finally:
                task._equiv_lib = SessionEquivalenceLibrary

    return translate


def _basis_with_sparse_block_recovery(
    task: BasisTranslator, run: Callable[[DAGCircuit], DAGCircuit]
) -> Callable[[DAGCircuit], DAGCircuit]:
    target = task._target
    if (
        not isinstance(target, Target)
        or task._equiv_lib is not SessionEquivalenceLibrary
        or task._min_qubits > 2
        or not target.get_non_global_operation_names()
    ):
        return run

    def recover(dag: DAGCircuit) -> DAGCircuit | None:
        recovered = _recover_physical_basis(dag, target, run)
        if recovered is not None:
            task.property_set[_PHYSICAL_BLOCK_BASIS] = True
        return recovered

    @wraps(run)
    def translate(dag: DAGCircuit) -> DAGCircuit:
        if not dag.control_flow_op_nodes():
            return run(dag)
        try:
            translated = run(dag)
        except TranspilerError as error:
            if _missing_equivalence(error):
                recovered = recover(dag)
                if recovered is not None:
                    return recovered
                if task.property_set[_PHYSICAL_BLOCK_BASIS]:
                    error._qbalance_rejected_sparse_block = True
            raise
        if _has_unavailable_gate(translated, target):
            recovered = recover(dag)
            if recovered is not None:
                return recovered
        elif not task.property_set[_PHYSICAL_BLOCK_BASIS] and _has_remapped_native_gate(
            translated, target
        ):
            task.property_set[_PHYSICAL_BLOCK_BASIS] = True
        return translated

    return translate


def _basis_with_nested_swap_repair(
    task: BasisTranslator, run: Callable[[DAGCircuit], DAGCircuit]
) -> Callable[[DAGCircuit], DAGCircuit]:
    target = task._target
    if (
        not isinstance(target, Target)
        or task._equiv_lib is not SessionEquivalenceLibrary
        or task._min_qubits > 2
    ):
        return run
    if "swap" in target.operation_names:
        registered = target.operation_from_name("swap")
        if registered is SwapGate or (
            isinstance(registered, SwapGate) and registered.base_class is SwapGate
        ):
            return run

    @wraps(run)
    def translate(dag: DAGCircuit) -> DAGCircuit:
        translated = run(dag)
        if not translated.control_flow_op_nodes() or not translated.count_ops(
            recurse=True
        ).get("swap"):
            return translated

        physical = tuple(range(translated.num_qubits()))
        flat_translator = None
        alias_names = None

        def lower_swap(
            operation: Any, qubits: tuple[int, ...], in_block: bool
        ) -> DAGCircuit | None:
            nonlocal flat_translator, alias_names
            if (
                not in_block
                or not isinstance(operation, SwapGate)
                or operation.base_class is not SwapGate
                or operation.name != "swap"
                or _gate_registration_supported(target, "swap", operation, qubits)
            ):
                return None
            if alias_names is None:
                alias_names = [
                    name
                    for name in _registered_gate_names(target).get("swap", ())
                    if target_alias_name_is_safe(name, operation)
                ]
            if _target_gate_alias(target, operation, qubits, alias_names) is not None:
                return None

            # The older recursive translator can discard changes to one arm
            # when a later arm stays unchanged. Translate the affected SWAP
            # on its actual physical operands, including direction checks.
            if flat_translator is None:
                flat_translator = generate_translation_passmanager(
                    target=target,
                    basis_gates=list(target.operation_names),
                    coupling_map=target.build_coupling_map(),
                )
            isolated = QuantumCircuit(len(physical))
            isolated.append(operation, qubits)
            try:
                native = flat_translator.run(isolated)
            except TranspilerError:
                return None
            if native.parameters:
                return None
            return _compact_physical_fragment(circuit_to_dag(native), target, qubits)

        candidate = copy(translated)
        if _rewrite_pulses(candidate, physical, lower_swap):
            return candidate
        return translated

    return translate


def _check_matrix_gate_basis(task: GatesInBasis) -> Callable[[DAGCircuit], Any]:
    run: Callable[[DAGCircuit], Any] = task.run
    target = task._target
    if target is None:
        return run
    # Qiskit handles the standard unitary opcode directly, but falls back
    # to scalar parameter comparison when that matrix gate is renamed.
    matrix_names = {
        name
        for name in target.operation_names
        if isinstance(operation := target.operation_from_name(name), HamiltonianGate)
        or (
            _is_fixed_array_gate(operation)
            and (name != "unitary" or not isinstance(operation, UnitaryGate))
        )
    }
    if not matrix_names:
        return run
    basis = CheckTargetAliasBasis(target)

    @wraps(run)
    def check(dag: DAGCircuit) -> Any:
        if matrix_names.isdisjoint(dag.count_ops(recurse=True)):
            return run(dag)
        # The stock parameter checker compares array parameters as scalars.
        # Check the actual operation and its physical wires instead.
        task.property_set["all_gates_in_basis"] = basis._in_basis(
            dag, tuple(range(dag.num_qubits()))
        )
        return None

    return check


def preserve_matrix_gate_basis(preset: Any) -> None:
    """Keep matrix-valued gates out of Qiskit's scalar basis check."""
    if (stage := preset.optimization) is None:
        return
    tasks = [stage.to_flow_controller()]
    while tasks:
        task = tasks.pop()
        if type(task) is GatesInBasis and "run" not in vars(task):
            task.run = _check_matrix_gate_basis(task)
        elif isinstance(task, BaseController):
            tasks.extend(getattr(task, "tasks", ()))


class _CheckedHamiltonian(Gate):
    def __init__(self, name: str, original: HamiltonianGate):
        super().__init__(name, original.num_qubits, [])
        self.original = original


def _wrap_angles_with_hamiltonian(
    task: Any, names: set[str]
) -> Callable[[DAGCircuit], DAGCircuit]:
    run: Callable[[DAGCircuit], DAGCircuit] = task.run
    target = task.target

    marker_name = "qbalance_checked_hamiltonian"
    while marker_name in target.operation_names:
        marker_name += "_"

    def fragment(operation: Gate) -> DAGCircuit:
        circuit = QuantumCircuit(operation.num_qubits)
        circuit.append(operation, circuit.qubits)
        return circuit_to_dag(circuit)

    def protect(operation: Any, qubits: tuple[int, ...], _: bool) -> DAGCircuit | None:
        if operation.name not in names or not isinstance(operation, HamiltonianGate):
            return None
        if not _gate_registration_supported(target, operation.name, operation, qubits):
            raise _unsupported_target_gate_error(operation.name, qubits)
        return fragment(_CheckedHamiltonian(marker_name, operation))

    def restore(operation: Any, _qubits: tuple[int, ...], _: bool) -> DAGCircuit | None:
        if type(operation) is _CheckedHamiltonian:
            return fragment(operation.original)
        return None

    @wraps(run)
    def wrap(dag: DAGCircuit) -> DAGCircuit:
        if names.isdisjoint(dag.count_ops(recurse=True)):
            return run(dag)
        # The stock pass only accepts scalars. Validate the evolution time and
        # leave these gates in place while it wraps the other operations.
        prepared = copy(dag)
        physical = tuple(range(dag.num_qubits()))
        if not _rewrite_pulses(prepared, physical, protect):
            return run(dag)
        wrapped = run(prepared)
        _rewrite_pulses(wrapped, physical, restore)
        return wrapped

    return wrap


def preserve_bounded_hamiltonian_wraps(preset: Any, target: Any) -> None:
    """Validate bounded matrix-valued gates before stock angle wrapping."""
    has_bounds = getattr(target, "gate_has_angle_bounds", None)
    if not callable(has_bounds):
        return
    names = {
        name
        for name in target.operation_names
        if has_bounds(name)
        and isinstance(target.operation_from_name(name), HamiltonianGate)
    }
    if not names:
        return
    from qiskit.transpiler.passes import WrapAngles

    tasks = [preset.to_flow_controller()]
    while tasks:
        task = tasks.pop()
        if isinstance(task, BaseController):
            tasks.extend(getattr(task, "tasks", ()))
        elif type(task) is WrapAngles and "run" not in vars(task):
            task.run = _wrap_angles_with_hamiltonian(task, names)


def preserve_sparse_bounded_u_basis(preset: Any) -> None:
    """Keep exact physical blocks when stock BasisTranslator uses local wires."""
    tasks = [
        stage.to_flow_controller()
        for name in ("translation", "optimization")
        if (stage := getattr(preset, name, None)) is not None
    ]
    while tasks:
        task = tasks.pop()
        if (
            type(task) is BasisTranslator
            and "run" not in vars(task)
            and _has_bounded_native_u(task._target)
            and _basis_translator_uses_block_local_wires()
        ):
            preserve_timed_global_basis(task)
            run = _preserve_bounded_u_basis(
                _basis_with_sx_alias_recovery(
                    task, _basis_with_switch_labels(task.run)
                ),
                task._target,
            )
            task.run = _basis_with_nested_swap_repair(
                task, _basis_with_sparse_block_recovery(task, run)
            )
        elif isinstance(task, BaseController):
            tasks.extend(getattr(task, "tasks", ()))
