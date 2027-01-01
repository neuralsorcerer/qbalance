# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import sys
from collections import Counter, deque
from contextlib import suppress
from copy import copy
from dataclasses import dataclass, field
from decimal import Decimal
from fractions import Fraction
from itertools import count, groupby, product, repeat
from math import nextafter, prod
from numbers import Integral, Real
from types import SimpleNamespace
from typing import (
    Any,
    Callable,
    Dict,
    Hashable,
    Iterable,
    List,
    Mapping,
    Optional,
    Self,
    Sequence,
    Tuple,
)

import numpy as np

from qbalance.errors import OptionalDependencyError, QBalanceError, error_message
from qbalance.logging import get_logger
from qbalance.utils import (
    SCHEDULING_DIRECTIVES,
    _circuit_schedule,
    _contains_measurement,
    _is_inactive_control_flow,
    _readout_blocks,
    _replace_control_flow_blocks,
    bit_index,
    executable_instruction_parts,
    finite_float_or_none,
    instruction_parts,
    is_terminal_measurement,
    restore_circuit_schedule,
    validate_flag,
    validate_integral,
)

log = get_logger(__name__)


def _prepare_cut_search_gates(circuit: Any) -> tuple[Any, dict[int, Any]]:
    """Supply matrices or keep two-qubit gates intact during the search."""
    from qiskit import QuantumCircuit
    from qiskit.circuit import Gate, Instruction
    from qiskit.circuit.exceptions import CircuitError
    from qiskit.circuit.library import UnitaryGate
    from qiskit.exceptions import QiskitError
    from qiskit.quantum_info import Operator

    if not isinstance(circuit, QuantumCircuit):
        return circuit, {}
    normalized = circuit
    originals = {}
    for index, entry in enumerate(circuit.data):
        gate = entry.operation
        if not isinstance(gate, Gate) or gate.num_qubits != 2:
            continue

        replacement = None
        if not gate.is_parameterized():
            try:
                gate.to_matrix()
            except CircuitError:
                if gate.definition is not None:
                    # A definition can expose the matrix or delegate to an
                    # opaque hardware instruction. Keep the latter intact.
                    with suppress(QiskitError):
                        replacement = UnitaryGate(
                            Operator(gate).data, label=gate.label or gate.name
                        )
            else:
                continue

        # The add-on searches around ordinary two-qubit instructions with
        # no decomposition, keeping their endpoints together at the gate.
        if replacement is None:
            replacement = Instruction(gate.name, 2, 0, [])
        if normalized is circuit:
            normalized = circuit.copy()
        normalized.data[index] = entry.replace(operation=replacement)
        originals[index] = gate
    return normalized, originals


def _restore_cut_search_gates(circuit: Any, originals: Mapping[int, Any]) -> Any:
    """Put back uncut gates modeled differently during the search."""
    if not originals:
        return circuit

    from qiskit_addon_cutting.instructions import CutWire
    from qiskit_addon_cutting.qpd import TwoQubitQPDGate

    restored = circuit.copy_empty_like()
    source_index = 0
    for entry in circuit.data:
        # The add-on replaces gate cuts in place and inserts wire cuts.
        if not isinstance(entry.operation, CutWire):
            original = originals.get(source_index)
            if original is not None and not isinstance(
                entry.operation, TwoQubitQPDGate
            ):
                entry = entry.replace(operation=original)
            source_index += 1
        restored.append(entry, copy=False)
    return restored


def _validate_cut_search_limits(
    max_backjumps: int | None, max_gamma: float
) -> int | None:
    """Validate the search limits and normalize the backjump count."""
    if max_backjumps is not None:
        max_backjumps = validate_integral(
            "max_backjumps", max_backjumps, non_negative=True
        )
    if (
        not isinstance(max_gamma, (Real, Decimal))
        or isinstance(max_gamma, (bool, np.bool_, np.timedelta64))
        or (isinstance(max_gamma, Decimal) and max_gamma.is_nan())
        or not (max_gamma >= 1)
    ):
        raise ValueError("max_gamma must be a real number at least 1")
    return max_backjumps


def find_cuts_best_effort(
    circuit: Any,
    max_subcircuit_qubits: int,
    max_backjumps: int | None = 10_000,
    max_gamma: float = 1e6,
) -> Tuple[Any, Dict[str, Any]]:
    """Find gate and wire cuts that fit ``circuit`` into narrower subcircuits.

    This runs ``qiskit_addon_cutting.find_cuts`` with the given optimization
    parameters and subcircuit width. Defined, bound two-qubit gates can
    supply a matrix through their Qiskit definitions. Existing cut markers
    stay in place and contribute to the reported overhead. Barriers that
    span multiple partitions are split along the cut boundaries.

    Args:
        circuit: Circuit to cut; it must carry no classical bits.
        max_subcircuit_qubits: Widest subcircuit allowed.
        max_backjumps (default: 10000): Non-negative search budget of the cut
            finder, or ``None`` for no backjump limit.
        max_gamma (default: 1000000.0): Search cutoff in gamma, the square
            root of sampling overhead. It must be at least 1. Positive infinity
            removes the cutoff. The add-on may return a greedy cut with a higher
            cost when the search stops.

    Returns:
        ``(cut_circuit, metadata)``: the circuit with its cut instructions,
        and the finder's metadata (``cuts``, ``sampling_overhead``, ...).

    Raises:
        ValueError: If the subcircuit width or search limits are invalid, or
            the circuit contains classical registers or bits.
        OptionalDependencyError: If qiskit-addon-cutting is not installed.
        QBalanceError: If the installed qiskit-addon-cutting does not
            expose the automated cut finder.
    """
    subcircuit_qubits = validate_integral(
        "max_subcircuit_qubits", max_subcircuit_qubits, positive=True
    )
    max_backjumps = _validate_cut_search_limits(max_backjumps, max_gamma)
    try:
        import qiskit_addon_cutting
    except Exception as e:
        raise OptionalDependencyError(
            "qiskit-addon-cutting is required (install qbalance[cutting])"
        ) from e

    # The automated cut finder lives at the package root.  Keep the legacy
    # submodule path as a fallback, but never report a missing symbol as a
    # missing package: that message sent users to reinstall a dependency they
    # already had.
    try:
        DeviceConstraints = qiskit_addon_cutting.DeviceConstraints
        OptimizationParameters = qiskit_addon_cutting.OptimizationParameters
        find_cuts = qiskit_addon_cutting.find_cuts
    except AttributeError:
        try:
            from qiskit_addon_cutting.cutting import (  # type: ignore[import-not-found,no-redef]
                DeviceConstraints,
                OptimizationParameters,
                find_cuts,
            )
        except Exception as e:
            raise QBalanceError(
                "Installed qiskit-addon-cutting does not expose the automated cut "
                f"finder (find_cuts/OptimizationParameters/DeviceConstraints): {e}"
            ) from e

    if isinstance(max_gamma, Decimal):
        # The add-on compares its floating-point costs to the cutoff. Keep
        # that comparison in binary64 without admitting costs above the limit.
        cutoff = float(max_gamma)
        if Decimal.from_float(cutoff) > max_gamma:
            cutoff = nextafter(cutoff, -np.inf)
        max_gamma = cutoff

    # The add-on randomizes ties between equal-cost cuts. Choose a fixed
    # seed so identical circuits produce reusable subexperiment artifacts.
    optimization = OptimizationParameters(
        seed=0, max_backjumps=max_backjumps, max_gamma=max_gamma
    )
    try:
        constraints = DeviceConstraints(qubits_per_subcircuit=subcircuit_qubits)
    except TypeError:
        # Older releases spelled the same constraint differently.
        constraints = DeviceConstraints(max_subcircuit_width=subcircuit_qubits)

    from qiskit import QuantumCircuit
    from qiskit.transpiler import PassManager

    def search(working: Any) -> tuple[Any, dict[str, Any]]:
        normalized, originals = _prepare_cut_search_gates(working)
        cut_circuit, meta = find_cuts(
            normalized,
            optimization=optimization,
            constraints=constraints,
        )
        return _restore_cut_search_gates(cut_circuit, originals), dict(meta)

    if isinstance(circuit, QuantumCircuit):
        if circuit.num_clbits or circuit.cregs:
            raise ValueError(
                "Cut planning requires a circuit with no classical registers or bits."
            )
        circuit, _ = _prepare_explicit_cuts(circuit)
        circuit = _prune_unreachable_cut_instructions(circuit)
        circuit = PassManager(_cutting_name_pass()).run(circuit)
        circuit = _split_cut_finder_loops(circuit, subcircuit_qubits)
        planned, metadata = _plan_cuts(circuit, subcircuit_qubits, search)
        separated = _split_partition_barriers(planned)
        if separated is not planned:
            metadata["cuts"] = [
                (kind, index) for index, kind in _cut_marker_types(separated).items()
            ]
        return separated, metadata
    return search(circuit)


# Exact quasi-probability expansion enumerates every term of every cut; past
# this many subexperiments compiling and running them is impractical, and the
# sampling overhead is prohibitive anyway (4 CNOT cuts already cost 9**4).
MAX_SUBEXPERIMENTS = 1024
_BYTE_PARITY = np.array([byte.bit_count() & 1 for byte in range(256)], dtype=np.uint8)


class _ExactCutWeight(float):
    """Keep a rounded public coefficient and its exact value for reconstruction."""

    exact: Fraction

    def __new__(cls, rounded: float, exact: Fraction | None = None) -> Self:
        coefficient = super().__new__(cls, rounded)
        coefficient.exact = Fraction(rounded) if exact is None else exact
        return coefficient


def _coefficient_fraction(coefficient: float) -> Fraction:
    if isinstance(coefficient, _ExactCutWeight):
        return coefficient.exact
    if isinstance(coefficient, Integral):
        return Fraction(int(coefficient))
    if isinstance(coefficient, np.floating):
        return Fraction(*coefficient.as_integer_ratio())
    return Fraction(coefficient)


def _public_cut_weight(value: Fraction) -> float:
    rounded = float(value)
    return rounded if value == rounded else _ExactCutWeight(rounded, value)


@dataclass
class CuttingExperiment:
    """Subexperiments that together reconstruct a cut circuit's Z-parity.

    Args:
        subexperiments: Subexperiment circuits per partition label.
        coefficients: Quasi-probability coefficients, one per sample.
        subobservables: Observable per partition label.
        measured_qubits: Distinct qubits feeding the final measurement
            outputs. The parity observable is ``Z`` on each qubit occurring
            in an odd number of output slots. When there are active qubits,
            idle measured qubits contribute ``+1`` analytically. A
            measurement-only circuit keeps its measured qubits in the
            subexperiments.
        metadata: JSON-safe description of the cut (``cut_count``,
            ``cut_types``, ``sampling_overhead``, ``num_subcircuits``,
            ``subcircuit_widths``, ``num_subexperiments``).
    """

    subexperiments: Dict[Hashable, List[Any]]
    coefficients: List[Tuple[float, Any]]
    subobservables: Dict[Hashable, Any]
    measured_qubits: List[int]
    metadata: Dict[str, Any] = field(default_factory=dict)


def _uses_classical_data(operation: Any, clbits: tuple[Any, ...]) -> bool:
    """Detect classical dependencies even if a control block only uses variables."""
    return (
        bool(clbits)
        or getattr(operation, "condition", None) is not None
        or getattr(operation, "name", "") == "switch_case"
        or any(
            _uses_classical_data(inst, cargs)
            for block in getattr(operation, "blocks", None) or ()
            for inst, _, cargs in map(instruction_parts, block.data)
        )
    )


def _prune_unreachable_cut_instructions(circuit: Any) -> Any:
    """Keep dead operations out of name resolution, including in static loops."""
    from qiskit.circuit import ForLoopOp

    live = []
    changed = False
    for operation, qubits, clbits in executable_instruction_parts(
        circuit.data, include_loop_jump=True, resolve_literals=True
    ):
        if isinstance(operation, ForLoopOp):
            (body,) = operation.blocks
            reachable = _prune_unreachable_cut_instructions(body)
            if reachable is not body:
                operation = _replace_control_flow_blocks(operation, [reachable])
                changed = True
        live.append((operation, qubits, clbits))
    if not changed and len(live) == len(circuit.data):
        return circuit
    filtered = circuit.copy_empty_like()
    for operation, qubits, clbits in live:
        filtered.append(operation, qubits, clbits, copy=False)
    return filtered


def _cutting_name_pass() -> Any:
    """Keep defined gates from being mistaken for cutting or scheduling directives."""
    from qiskit.circuit import (
        Barrier,
        BreakLoopOp,
        ContinueLoopOp,
        ForLoopOp,
        IfElseOp,
        Store,
        SwitchCaseOp,
        WhileLoopOp,
    )
    from qiskit.circuit.library import SXdgGate
    from qiskit_addon_cutting.instructions import CutWire, Move
    from qiskit_addon_cutting.qpd import SingleQubitQPDGate, TwoQubitQPDGate
    from qiskit_addon_cutting.qpd.instructions import QPDMeasure

    from qbalance.transpile._target_operations import ExpandConflictingDefinitions

    class CuttingOperationNames(ExpandConflictingDefinitions):
        def _conflicts(self, operation: Any, *, annotated: bool) -> bool:
            # The add-on recognizes this measurement marker case-insensitively.
            if operation.name.lower() == "qpd_measure":
                return not isinstance(operation, QPDMeasure)
            return super()._conflicts(operation, annotated=annotated)

    return CuttingOperationNames(
        reserved_operations={
            "barrier": Barrier,
            "break_loop": BreakLoopOp,
            "continue_loop": ContinueLoopOp,
            "csxdg": SXdgGate().control(),
            "cut_wire": CutWire,
            "for_loop": ForLoopOp,
            "if_else": IfElseOp,
            "move": Move,
            "qpd_1q": SingleQubitQPDGate,
            "qpd_2q": TwoQubitQPDGate,
            "store": Store,
            "switch_case": SwitchCaseOp,
            "while_loop": WhileLoopOp,
        },
    )


def _cut_quantum_instruction(operation: Any, clbits: tuple[Any, ...]) -> Any | None:
    """Project an instruction into the quantum part of the cut problem."""
    from qiskit import QuantumCircuit
    from qiskit.circuit import BreakLoopOp, ContinueLoopOp, ForLoopOp, Store

    if (
        operation.name in SCHEDULING_DIRECTIVES
        or isinstance(operation, Store)
        or _is_inactive_control_flow(operation)
    ):
        return None
    if isinstance(operation, ForLoopOp):
        (body,) = operation.blocks
        if body.num_clbits or body.num_vars or body.num_stretches:
            # Preserve the loop and its binder. Terminality is checked on the
            # original circuit, including reads and writes in this body.
            quantum = QuantumCircuit(
                name=body.name, global_phase=body.global_phase, metadata=body.metadata
            )
            quantum.add_bits(body.qubits)
            quantum.add_register(*body.qregs)
            for child, qubits, clbits in executable_instruction_parts(
                body.data, include_loop_jump=True, resolve_literals=True
            ):
                if isinstance(child, (BreakLoopOp, ContinueLoopOp)) and clbits:
                    # A jump carries the loop's resource list without
                    # reading it. Drop the discarded classical operands.
                    child = child.to_mutable()
                    child.num_clbits = 0
                else:
                    child = _cut_quantum_instruction(child, clbits)
                if child is not None:
                    quantum.append(child, qubits, copy=False)
            return operation.replace_blocks([quantum])
    if _uses_classical_data(operation, clbits):
        raise ValueError(
            f"Circuit cutting does not support {operation.name!r}, which uses classical data."
        )
    return operation


def _has_readout_or_store(circuit: Any) -> bool:
    """Check whether an authored instruction body handles classical readout."""
    from qiskit.circuit import Measure, Store

    return any(isinstance(entry.operation, (Measure, Store)) for entry in circuit.data)


def _unitary_part(circuit: Any) -> Tuple[Any, List[int]]:
    """Return the circuit without readouts, plus the qubit feeding each final slot.

    qiskit-addon-cutting rejects circuits with classical bits and gates on
    more than two qubits, so measurements are split off (they define the
    observable instead). Scheduling directives, inactive control flow and
    independent classical stores are dropped, and wider gates are unrolled.
    """
    from qiskit import QuantumCircuit
    from qiskit.circuit import (
        BreakLoopOp,
        ContinueLoopOp,
        Measure,
        Store,
    )
    from qiskit.transpiler import PassManager, Target
    from qiskit.transpiler.passes import Unroll3qOrMore

    circuit, _ = _expose_defined_operations(circuit, _has_readout_or_store)
    circuit = _prune_unreachable_cut_instructions(circuit)
    active = []
    changed = False
    for entry in circuit.data:
        operation = entry.operation
        if isinstance(operation, Store) and operation.name != "store":
            # Qiskit's DAG can reorder renamed stores across the measurements
            # they overwrite. Restore the name before checking terminality.
            store = operation.to_mutable()
            store.name = "store"
            entry = entry.replace(operation=store)
            changed = True
        active.append(entry)
    if changed:
        circuit = circuit.copy_empty_like()
        for entry in active:
            circuit.append(entry, copy=False)
    resolve_names = _cutting_name_pass()
    circuit = PassManager(resolve_names).run(circuit)
    data = [instruction_parts(entry) for entry in circuit.data]
    unitary = QuantumCircuit(
        circuit.num_qubits,
        name=getattr(circuit, "name", None),
        global_phase=getattr(circuit, "global_phase", 0.0),
    )
    readouts: dict[Any, int] = {}
    for index, (inst, qargs, cargs) in enumerate(data):
        if isinstance(inst, Measure):
            if not is_terminal_measurement(data, index, within_readout_group=True):
                raise ValueError("Circuit cutting supports only terminal measurements.")
            readouts[cargs[0]] = bit_index(circuit, qargs[0])
            continue
        operation = _cut_quantum_instruction(inst, cargs)
        if operation is not None:
            unitary.append(operation, [bit_index(circuit, qubit) for qubit in qargs])
    # Loop jumps carry their enclosing loop's wires. Older Qiskit tries to
    # unroll wide jumps as if they were gates with definitions.
    retained = Target()
    retained.add_instruction(BreakLoopOp, name="break_loop")
    retained.add_instruction(ContinueLoopOp, name="continue_loop")
    unroll = Unroll3qOrMore(target=retained)
    return PassManager([unroll, resolve_names]).run(unitary), list(readouts.values())


def _split_static_cut_loop(
    loop: Any,
    indices: list[int],
    width_limit: int,
    *,
    ignore_scheduling: bool = True,
) -> list[tuple[Any, list[int]]] | None:
    """Separate a static loop when each independent quantum component fits."""
    from qiskit.circuit import (
        Barrier,
        BreakLoopOp,
        ContinueLoopOp,
        Delay,
        ForLoopOp,
        Gate,
        Reset,
    )
    from qiskit.converters import circuit_to_dag, dag_to_circuit

    indexset, parameter, body = loop.params
    if not indexset:
        return []
    if body.num_clbits or body.num_vars or body.num_stretches:
        return None

    topology = body.copy_empty_like()
    jump = None
    for operation, qubits, _ in executable_instruction_parts(
        body.data, include_loop_jump=True, resolve_literals=True
    ):
        if isinstance(operation, (BreakLoopOp, ContinueLoopOp)):
            # A jump is shared by all components but does not connect them.
            jump = operation
            break
        if isinstance(operation, (Barrier, Delay)):
            if not ignore_scheduling:
                return None
            continue
        if isinstance(operation, (Gate, Reset)):
            if not qubits and not ignore_scheduling:
                return None
            topology.append(operation, qubits, copy=False)
            continue
        if not isinstance(operation, ForLoopOp):
            return None
        inner_wires = [bit_index(body, qubit) for qubit in qubits]
        inner = _split_static_cut_loop(
            operation, inner_wires, width_limit, ignore_scheduling=ignore_scheduling
        )
        if inner is None:
            return None
        for loop_part, wires in inner:
            topology.append(loop_part, wires, copy=False)

    graph = circuit_to_dag(topology)
    components = [
        part
        for part in graph.separable_circuits(remove_idle_qubits=True)
        if part.num_qubits()
    ]
    if any(component.num_qubits() > width_limit for component in components):
        return None
    if not components and not ignore_scheduling and body.global_phase:
        return None

    split = []
    for index, component in enumerate(components):
        block = dag_to_circuit(component, copy_operations=False)
        if index == 0:
            block.global_phase = body.global_phase
        if jump is not None:
            confined = jump.to_mutable()
            confined.num_qubits = block.num_qubits
            block.append(confined, block.qubits, copy=False)
        wires = [indices[bit_index(body, qubit)] for qubit in block.qubits]
        binder = parameter if parameter in block.parameters else None
        split.append((ForLoopOp(indexset, binder, block, label=loop.label), wires))
    return split


def _split_cut_finder_loops(circuit: Any, width_limit: int) -> Any:
    """Expose static loop components without moving any scheduling directives."""
    from qiskit.circuit import ForLoopOp

    replacements = {}
    for index, entry in enumerate(circuit.data):
        if (
            not isinstance(entry.operation, ForLoopOp)
            or len(entry.qubits) <= width_limit
        ):
            continue
        wires = [bit_index(circuit, qubit) for qubit in entry.qubits]
        split = _split_static_cut_loop(
            entry.operation, wires, width_limit, ignore_scheduling=False
        )
        if split is not None:
            replacements[index] = split
    if not replacements:
        return circuit

    separated = circuit.copy_empty_like()
    for index, entry in enumerate(circuit.data):
        if index not in replacements:
            separated.append(entry, copy=False)
            continue
        for operation, wires in replacements[index]:
            separated.append(operation, wires, copy=False)
    return separated


def _cut_operations(
    circuit: Any, wires: Sequence[int], width_limit: int, name_normalizer: Any
) -> Iterable[tuple[Any, list[int]]]:
    """Expose quantum operations from instructions too wide to keep intact."""
    from qiskit.circuit import ForLoopOp, Gate
    from qiskit_addon_cutting.qpd import TwoQubitQPDGate

    for inst, qargs, _ in map(instruction_parts, circuit.data):
        if not qargs or inst.name in SCHEDULING_DIRECTIVES:
            continue
        indices = [wires[bit_index(circuit, qubit)] for qubit in qargs]
        # Keep gates cuttable and preserve existing markers until the add-on
        # can assign matching IDs to their partitioned halves.
        if len(indices) > width_limit and not isinstance(inst, (Gate, TwoQubitQPDGate)):
            if isinstance(inst, ForLoopOp):
                split = _split_static_cut_loop(inst, indices, width_limit)
                if split is not None:
                    yield from split
                    continue
            definition = inst.definition
            if definition is not None:
                if definition.num_clbits or definition.num_vars:
                    raise ValueError(
                        f"Circuit cutting does not support {inst.name!r}, "
                        "which uses classical data."
                    )
                definition = name_normalizer.run(definition)
                yield from _cut_operations(
                    definition, indices, width_limit, name_normalizer
                )
                continue
        yield inst, indices


def _restrict_to_active_qubits(unitary: Any, width_limit: int) -> Tuple[Any, List[int]]:
    """Return ``unitary`` over only the qubits some gate acts on, and those qubits.

    qiskit-addon-cutting labels a qubit no gate touches ``None`` when it
    partitions a circuit and then fails looking that partition up, so idle
    qubits have to be removed before the cut problem is built.  The compact
    circuit's qubit ``i`` is the ``i``-th entry of the returned list.
    Ignore zero-qubit operations and scheduling directives exposed when
    wider instructions were unrolled.
    """
    from qiskit import QuantumCircuit
    from qiskit.transpiler import PassManager

    names = PassManager(_cutting_name_pass())
    data = list(_cut_operations(unitary, range(unitary.num_qubits), width_limit, names))
    active = sorted({index for _, indices in data for index in indices})
    position = {qubit: index for index, qubit in enumerate(active)}
    compact = QuantumCircuit(
        len(active),
        name=getattr(unitary, "name", None),
        global_phase=getattr(unitary, "global_phase", 0.0),
    )
    for inst, indices in data:
        compact.append(inst, [position[index] for index in indices])
    return compact, active


def _canonical_subexperiment(subexperiment: Any, name: str) -> Any:
    """Return ``subexperiment`` under fixed circuit and quantum-register names.

    qiskit-addon-cutting names the circuits and quantum registers it builds
    from Qiskit's global counters (``circuit-48`` with register ``q2`` in one
    run, ``circuit-68`` with ``q0`` in the next).  QPY records both names, so
    an identical subexperiment never matched its compile-cache entry: every
    rerun recompiled all of them and, with the compile time in the objective,
    re-ranked cut candidates on fresh timings.  Renaming makes identical
    subexperiments identical circuits.  The classical registers, which the
    reconstruction reads results by, are kept as they are.
    """
    from qiskit import QuantumCircuit, QuantumRegister

    cregs = list(subexperiment.cregs)
    if sum(register.size for register in cregs) != subexperiment.num_clbits:
        # Classical bits outside any register: keep the circuit as built.
        return subexperiment
    canonical = QuantumCircuit(
        QuantumRegister(subexperiment.num_qubits, "q"), *cregs, name=name
    )
    canonical.compose(
        subexperiment,
        qubits=list(range(subexperiment.num_qubits)),
        clbits=list(range(subexperiment.num_clbits)),
        inplace=True,
    )
    canonical.metadata = dict(subexperiment.metadata or {})
    return canonical


def _prepare_cut_markers(circuit: Any) -> Any:
    """Refresh cut definitions and normalize their maps before partitioning."""
    from qiskit import QuantumCircuit
    from qiskit.transpiler import PassManager
    from qiskit_addon_cutting.qpd import QPDBasis, TwoQubitQPDGate
    from qiskit_addon_cutting.qpd.instructions import QPDMeasure

    if not circuit.get_instructions("qpd_2q"):
        return circuit

    names = _cutting_name_pass()
    resolve_names = PassManager(names)

    def renamed_readout(operation: Any) -> bool:
        return isinstance(operation, QPDMeasure) and operation.name != "qpd_measure"

    def resolve_operations(operations: Sequence[Any]) -> Sequence[Any]:
        if not any(
            renamed_readout(operation) or names._conflicts(operation, annotated=False)
            for operation in operations
        ):
            return operations
        # The add-on expands these maps after the enclosing circuit's
        # name-resolution pass. Resolve them before its name-based rewrites.
        local = QuantumCircuit(1)
        for operation in operations:
            if renamed_readout(operation):
                operation = operation.copy("qpd_measure")
            local.append(operation, [0], copy=False)
        return tuple(entry.operation for entry in resolve_names.run(local).data)

    prepared = circuit.copy_empty_like()
    for entry in circuit.data:
        gate = entry.operation
        if not isinstance(gate, TwoQubitQPDGate):
            prepared.append(entry, copy=False)
            continue
        basis = gate.basis
        maps, coefficients = basis.maps, basis.coeffs
        changed = False
        if gate.basis_id is not None:
            # Generation sets the map ID for every term. Give a fixed
            # marker one unweighted map so generation cannot change it.
            maps, coefficients = [maps[gate.basis_id]], [1.0]
            changed = True
        elif any(coeff == 0 for coeff in coefficients):
            active = [
                (operations, coeff)
                for operations, coeff in zip(maps, coefficients, strict=True)
                if coeff != 0
            ]
            maps, coefficients = zip(*active)
            changed = True
        resolved_maps = []
        for term in maps:
            resolved = tuple(resolve_operations(ops) for ops in term)
            changed |= any(after is not before for before, after in zip(term, resolved))
            resolved_maps.append(resolved)
        if changed or isinstance(coefficients, np.ndarray):
            # The add-on compares coefficient sequences when matching each cut's
            # two halves. When NumPy infers a fixed-width integer array, use
            # floating carriers so the add-on's sum cannot overflow in that dtype.
            # Keep the exact terms for overhead and reconstruction.
            # Rebuilding with Decimal would round the normalized weights in the
            # caller's decimal context. Fractions keep that arithmetic exact.
            carriers = [
                (
                    Fraction(coefficient)
                    if isinstance(coefficient, Decimal)
                    else coefficient
                )
                for coefficient in coefficients
            ]
            if np.asarray(carriers).dtype.kind in "iu":
                carriers = [
                    _public_cut_weight(Fraction(int(coefficient)))
                    for coefficient in carriers
                ]
            basis = QPDBasis(resolved_maps, carriers)
        # partition_problem assigns the cut ID to both halves through the
        # definition. Rebuild it so no already-expanded label survives.
        compact = TwoQubitQPDGate(basis, label=gate.label)
        prepared.append(compact, entry.qubits)
    return prepared


def _expand_cut_wires(circuit: Any) -> Any:
    """Turn each wire cut into a move on distinct segments of its qubit."""
    from qiskit_addon_cutting import cut_wires

    cut_bits = [entry.qubits[0] for entry in circuit.get_instructions("cut_wire")]
    if not cut_bits:
        return circuit
    counts = Counter(cut_bits)
    if sum(1 for _ in groupby(cut_bits)) == len(counts):
        return cut_wires(circuit)

    # The add-on counts consecutive runs of cuts on each qubit. Interleaved
    # cuts can overwrite an earlier run's count and alias two wire segments.
    from qiskit import QuantumCircuit
    from qiskit.circuit import Qubit
    from qiskit_addon_cutting.instructions import Move
    from qiskit_addon_cutting.qpd import TwoQubitQPDGate

    wired = QuantumCircuit(name=circuit.name, global_phase=circuit.global_phase)
    segments = {
        qubit: deque([Qubit() for _ in range(counts[qubit])] + [qubit])
        for qubit in circuit.qubits
    }
    # The original bit is the last segment, where expand_observables puts Z.
    wired.add_bits([bit for wire in segments.values() for bit in wire])
    wired.add_register(*circuit.qregs)
    for entry in circuit.data:
        if entry.operation.name == "cut_wire":
            wire = segments[entry.qubits[0]]
            start = wire.popleft()
            wired.append(TwoQubitQPDGate.from_instruction(Move()), [start, wire[0]])
        else:
            wired.append(
                entry.replace(qubits=tuple(segments[bit][0] for bit in entry.qubits))
            )
    return wired


def _cut_marker_types(circuit: Any) -> dict[int, str]:
    """Find the cut markers in program order and identify their type."""
    from qiskit_addon_cutting.instructions import CutWire
    from qiskit_addon_cutting.qpd import TwoQubitQPDGate

    types = {}
    for index, entry in enumerate(circuit.data):
        if isinstance(entry.operation, CutWire):
            types[index] = "Wire Cut"
        elif isinstance(entry.operation, TwoQubitQPDGate):
            types[index] = "Gate Cut"
    return types


def _has_explicit_cuts(circuit: Any) -> bool:
    """Recognize marked cuts without loading the add-on for ordinary circuits."""
    # A real marker can only be present once its add-on has been imported.
    if "qiskit_addon_cutting" not in sys.modules or not hasattr(circuit, "data"):
        return False
    try:
        return bool(_cut_marker_types(circuit))
    except ImportError:
        return False


def _prepare_explicit_cuts(circuit: Any) -> tuple[Any, bool]:
    """Expose typed cut markers and give them the names the add-on expects."""
    exposed, marked = _expose_defined_operations(circuit, _has_explicit_cuts)
    if not marked:
        return exposed, marked
    normalized = exposed
    for index, kind in _cut_marker_types(exposed).items():
        entry = exposed.data[index]
        operation = entry.operation
        name = "cut_wire" if kind == "Wire Cut" else "qpd_2q"
        if operation.name != name:
            if normalized is exposed:
                normalized = exposed.copy()
            normalized.data[index] = entry.replace(operation=operation.copy(name))
    return normalized, marked


def _expose_defined_operations(
    circuit: Any, contains: Callable[[Any], bool], *, within_blocks: bool = False
) -> tuple[Any, bool]:
    """Expand stored definitions that contain a matching operation."""
    from qiskit import QuantumCircuit
    from qiskit.circuit import ControlFlowOp

    if not isinstance(circuit, QuantumCircuit):
        return circuit, contains(circuit)

    examined: dict[int, tuple[Any, bool]] = {}

    def expand(block: Any) -> tuple[Any, bool]:
        previous = examined.get(id(block))
        if previous is not None:
            return previous
        matches = contains(block)
        examined[id(block)] = (block, matches)
        definitions = {}
        controls = {}
        for index, entry in enumerate(block.data):
            operation = entry.operation
            if within_blocks and isinstance(operation, ControlFlowOp):
                reachable, _ = _readout_blocks(operation, resolve_constants=True)
                blocks = operation.blocks
                children = []
                for child in blocks:
                    expanded, has_match = (
                        expand(child)
                        if any(child is live for live in reachable)
                        else (child, False)
                    )
                    matches |= has_match
                    children.append(expanded)
                if any(
                    new is not old for new, old in zip(children, blocks, strict=True)
                ):
                    controls[index] = _replace_control_flow_blocks(operation, children)
                continue
            # Inspect authored definitions without synthesizing lazy gates.
            definition = getattr(operation, "_definition", None)
            if definition is not None:
                expanded, has_match = expand(definition)
                if has_match:
                    definitions[index] = expanded

        result = (block, matches)
        if definitions or controls:
            exposed = block.copy_empty_like()
            for index, entry in enumerate(block.data):
                if index in definitions:
                    exposed.compose(
                        definitions[index],
                        qubits=entry.qubits,
                        clbits=entry.clbits,
                        inplace=True,
                    )
                else:
                    if index in controls:
                        entry = entry.replace(operation=controls[index])
                    exposed.append(entry, copy=False)
            result = (exposed, True)
        examined[id(block)] = result
        return result

    return expand(circuit)


def _cut_components(topology: Any) -> list[Any]:
    """Find the connected components after excluding cut edges and barriers."""
    from qiskit.circuit import Barrier
    from qiskit.converters import circuit_to_dag
    from qiskit_addon_cutting.qpd import TwoQubitQPDGate

    graph = circuit_to_dag(topology)
    for instruction_type in (TwoQubitQPDGate, Barrier):
        for node in graph.op_nodes(instruction_type):
            graph.remove_op_node(node)
    return list(graph.separable_circuits(remove_idle_qubits=True))


def _has_oversized_component(topology: Any, width_limit: int) -> bool:
    return any(
        component.num_qubits() > width_limit for component in _cut_components(topology)
    )


def _split_partition_barriers(circuit: Any) -> Any:
    """Keep each barrier's fences without coupling the resulting partitions."""
    from qiskit.circuit import Barrier

    if not any(len(entry.qubits) > 1 for entry in circuit.get_instructions("barrier")):
        return circuit

    # The add-on infers partitions before splitting barriers. Find the
    # partition of each operand at this instruction's wire segment instead.
    topology = _expand_cut_wires(circuit)
    partition_of = {
        qubit: label
        for label, component in enumerate(_cut_components(topology))
        for qubit in component.qubits
    }
    planned = circuit.copy_empty_like()
    changed = False
    for entry, expanded in zip(circuit.data, topology.data, strict=True):
        if isinstance(entry.operation, Barrier) and len(entry.qubits) > 1:
            groups: dict[Any, list[Any]] = {}
            for original, segment in zip(entry.qubits, expanded.qubits, strict=True):
                groups.setdefault(partition_of.get(segment, segment), []).append(
                    original
                )
            if len(groups) > 1:
                changed = True
                for qubits in groups.values():
                    planned.append(
                        Barrier(len(qubits), label=entry.operation.label), qubits
                    )
                continue
        planned.append(entry, copy=False)
    return planned if changed else circuit


def _search_around_markers(
    topology: Any,
    markers: Mapping[int, str],
    fitting_wires: set[Any],
    search: Callable[[Any], tuple[Any, dict[str, Any]]],
) -> tuple[Any, dict[int, str], dict[str, Any]]:
    """Search outside fitting components and preserve existing cut boundaries."""
    from qiskit.circuit import Barrier

    preserved: dict[int, str | None] = dict(
        zip(_cut_marker_types(topology), markers.values(), strict=True)
    )
    preserved.update(
        (index, None)
        for index, entry in enumerate(topology.data)
        if index not in preserved
        and len(entry.qubits) > 1
        and not isinstance(entry.operation, Barrier)
        and fitting_wires.issuperset(entry.qubits)
    )

    retained = {}
    working = topology
    if preserved:
        working = topology.copy_empty_like()
        labels = {
            entry.operation.label
            for entry in topology.data
            if isinstance(entry.operation, Barrier)
        }
        for index, entry in enumerate(topology.data):
            if index not in preserved:
                working.append(entry, copy=False)
                continue
            # The add-on ignores barriers in its connectivity search and
            # preserves them in the output. Keep operand segments and the
            # instruction's position relative to neighboring gates.
            label = f"qbalance-cut-{index}"
            while label in labels:
                label += "_"
            retained[label] = (entry.operation, preserved[index])
            working.append(Barrier(len(entry.qubits), label=label), entry.qubits)

    cut_circuit, metadata = search(working)
    kinds = _cut_marker_types(cut_circuit)
    if retained:
        restored = cut_circuit.copy_empty_like()
        for index, entry in enumerate(cut_circuit.data):
            operation = entry.operation
            if isinstance(operation, Barrier) and operation.label in retained:
                original, kind = retained.pop(operation.label)
                if kind is not None:
                    kinds[index] = kind
                entry = entry.replace(operation=original)
            restored.append(entry, copy=False)
        if retained:
            raise QBalanceError("The cut finder omitted a retained instruction.")
        cut_circuit = restored
    return cut_circuit, kinds, metadata


def _restore_original_wires(
    circuit: Any, topology: Any, planned: Any, markers: Mapping[int, str]
) -> Any:
    """Return a plan on the original wires, including original wire markers."""
    wire_cuts = {
        topology.data[expanded].qubits: circuit.data[original]
        for (original, kind), expanded in zip(
            markers.items(), _cut_marker_types(topology), strict=True
        )
        if kind == "Wire Cut"
    }
    if not wire_cuts:
        return planned

    original_bits = {
        segment: entry.qubits[0]
        for segments, entry in wire_cuts.items()
        for segment in segments
    }
    restored = circuit.copy_empty_like()
    for entry in planned.data:
        existing = wire_cuts.get(entry.qubits)
        if existing is not None:
            restored.append(existing, copy=False)
        else:
            wires = tuple(original_bits.get(bit, bit) for bit in entry.qubits)
            restored.append(entry.replace(qubits=wires), copy=False)
    return restored


def _sampling_overhead(bases: Iterable[Any]) -> float:
    """Round the combined sampling overhead once from the signed coefficients."""
    try:
        gamma = prod(
            (
                sum(
                    (abs(_coefficient_fraction(coeff)) for coeff in basis.coeffs),
                    Fraction(),
                )
                for basis in bases
            ),
            start=Fraction(1),
        )
        return float(gamma * gamma)
    except (OverflowError, ValueError) as exc:
        raise ValueError(
            "Cut sampling overhead exceeds the finite floating-point range."
        ) from exc


def _plan_cuts(
    circuit: Any,
    width_limit: int,
    search: Callable[[Any], tuple[Any, dict[str, Any]]],
) -> tuple[Any, dict[str, Any]]:
    """Plan on wire segments and report the cost of all cuts."""
    from qiskit_addon_cutting.qpd import TwoQubitQPDGate

    markers = _cut_marker_types(circuit)
    topology = _expand_cut_wires(circuit)
    components = _cut_components(topology)
    if any(component.num_qubits() > width_limit for component in components):
        fitting_wires = {
            wire
            for component in components
            if component.num_qubits() <= width_limit
            for wire in component.qubits
        }
        planned, kinds, metadata = _search_around_markers(
            topology, markers, fitting_wires, search
        )
        result = _restore_original_wires(circuit, topology, planned, markers)
        topology = _expand_cut_wires(planned)
    else:
        result, kinds, metadata = circuit, markers, {"minimum_reached": True}
    metadata["cuts"] = [(kinds[index], index) for index in sorted(kinds)]
    metadata["sampling_overhead"] = _sampling_overhead(
        entry.operation.basis
        for entry in topology.data
        if isinstance(entry.operation, TwoQubitQPDGate)
        and entry.operation.basis_id is None
    )
    return result, metadata


def _generate_exact_subexperiments(problem: Any, terms: int) -> tuple[Any, Any]:
    """Enumerate nonzero terms and recover their signed basis coefficients."""
    from qiskit_addon_cutting import generate_cutting_experiments
    from qiskit_addon_cutting.qpd import (
        QPDBasis,
        SingleQubitQPDGate,
        WeightType,
        generate_qpd_weights,
    )

    weights = [
        [_coefficient_fraction(coeff) for coeff in basis.coeffs]
        for basis in problem.bases
    ]
    # The add-on filters probabilities in NumPy and multiplies the authored
    # coefficients in their inferred dtype. Object probabilities and products
    # of narrow floats need the uniform carriers below.
    subexperiments = None
    if all(
        np.asarray(basis.probabilities).dtype.kind == "f"
        and not any(
            isinstance(coeff, (np.float16, np.float32)) for coeff in basis.coeffs
        )
        for basis in problem.bases
    ):
        try:
            with np.errstate(over="raise", under="raise", invalid="raise"):
                samples = generate_qpd_weights(problem.bases, num_samples=np.inf)
                if len(samples) == terms:
                    subexperiments, _ = generate_cutting_experiments(
                        circuits=problem.subcircuits,
                        observables=problem.subobservables,
                        num_samples=np.inf,
                    )
        except FloatingPointError:
            # A product can leave the floating-point range partway through
            # even when its final exact value fits. Retry with uniform carriers.
            pass
    if subexperiments is not None:
        # Match the add-on's ordering, using the original signed weights
        # instead of rounding them through normalized probabilities.
        ordered_maps = sorted(samples, key=lambda ids: samples[ids][0], reverse=True)
        coefficients = [
            (
                _public_cut_weight(
                    prod(
                        (basis[idx] for basis, idx in zip(weights, ids, strict=True)),
                        start=Fraction(1),
                    )
                ),
                WeightType.EXACT,
            )
            for ids in ordered_maps
        ]
        return subexperiments, coefficients

    # The add-on enumerates equally weighted maps in Cartesian product order.
    # Give all nonzero maps equal carrier probabilities, then restore their
    # signed coefficients in that same order.
    uniform_circuits = {}
    for label, circuit in problem.subcircuits.items():
        uniform = circuit.copy_empty_like()
        for entry in circuit.data:
            gate = entry.operation
            if not isinstance(gate, SingleQubitQPDGate):
                uniform.append(entry, copy=False)
                continue
            maps = [
                operations
                for operations, coeff in zip(gate.basis.maps, gate.basis.coeffs)
                if coeff != 0
            ]
            uniform.append(
                SingleQubitQPDGate(
                    QPDBasis(maps, [1.0] * len(maps)),
                    qubit_id=gate.qubit_id,
                    label=gate.label,
                ),
                entry.qubits,
            )
        uniform_circuits[label] = uniform

    subexperiments, carrier_coefficients = generate_cutting_experiments(
        circuits=uniform_circuits,
        observables=problem.subobservables,
        num_samples=np.inf,
    )
    if len(carrier_coefficients) != terms:
        raise QBalanceError("The cutting add-on did not enumerate all nonzero terms.")
    nonzero_weights = [[coeff for coeff in basis if coeff] for basis in weights]
    coefficients = [
        (_public_cut_weight(prod(row, start=Fraction(1))), WeightType.EXACT)
        for row in product(*nonzero_weights)
    ]
    return subexperiments, coefficients


def prepare_cutting_experiment(
    circuit: Any,
    max_subcircuit_qubits: int,
    max_backjumps: int | None = 10_000,
    max_gamma: float = 1e6,
    max_subexperiments: int = MAX_SUBEXPERIMENTS,
) -> Optional[CuttingExperiment]:
    """Cut ``circuit`` into subcircuits of at most ``max_subcircuit_qubits`` qubits.

    The observable is the Z-parity of the final measured output slots, and
    every quasi-probability term is enumerated exactly
    (``num_samples=inf``), which keeps the experiment deterministic.

    Args:
        circuit: Circuit to cut. If it exceeds the width limit or contains
            explicit cut markers, every measurement must be terminal.
        max_subcircuit_qubits: Width limit for each subcircuit.
        max_backjumps (default: 10000): Non-negative cut-finder search budget,
            or ``None`` for no backjump limit.
        max_gamma (default: 1e6): Cut-finder cutoff in gamma, the square root
            of sampling overhead. It must be at least 1. Positive infinity
            removes the cutoff. A greedy fallback may exceed it.
        max_subexperiments (default: MAX_SUBEXPERIMENTS): Positive integer
            limit on the number of subexperiments.

    Returns:
        The cutting experiment, or ``None`` when an unmarked circuit fits the
        width limit or has neither quantum operations nor measurements. A wider
        circuit whose connected parts each fit splits without additional cuts.
        If a connected part is too wide, the finder searches for additional
        cuts with the existing boundaries in place.
        Measurements of an otherwise idle circuit are grouped into
        subcircuits that fit the width limit.

    Raises:
        OptionalDependencyError: If the circuit exceeds the width limit and
            qiskit-addon-cutting is not installed.
        ValueError: If a width, search, or subexperiment limit is invalid, a
            circuit to be cut has non-terminal measurements or classically
            controlled operations, or no cut fits the width or subexperiment limit.
    """
    width_limit = validate_integral(
        "max_subcircuit_qubits", max_subcircuit_qubits, positive=True
    )
    max_subexperiments = validate_integral(
        "max_subexperiments", max_subexperiments, positive=True
    )
    max_backjumps = _validate_cut_search_limits(max_backjumps, max_gamma)
    circuit, marked = _prepare_explicit_cuts(circuit)
    if circuit.num_qubits <= width_limit and not marked:
        return None

    try:
        import qiskit_addon_cutting as addon
        from qiskit import QuantumCircuit
        from qiskit.quantum_info import PauliList
    except Exception as e:
        raise OptionalDependencyError(
            "qiskit-addon-cutting is required (install qbalance[cutting])"
        ) from e

    unitary, measured = _unitary_part(circuit)
    compact, active = _restrict_to_active_qubits(unitary, width_limit)
    measured_set = set(measured)
    partitions: Optional[List[int]] = None
    if not active:
        if not measured_set:
            return None
        active = sorted(measured_set)
        compact = QuantumCircuit(len(active), name=unitary.name)
        # Automatic labeling drops idle wires. Keep the measured ones so
        # even a readout-only circuit can run on a narrower device.
        partitions = [index // width_limit for index in range(len(active))]
    cut_markers = _cut_marker_types(compact)
    wired = _expand_cut_wires(compact)
    if partitions is None and _has_oversized_component(wired, width_limit):
        planned, _ = find_cuts_best_effort(
            compact, width_limit, max_backjumps=max_backjumps, max_gamma=max_gamma
        )
        cut_markers = _cut_marker_types(planned)
        wired = _expand_cut_wires(planned)

    width = compact.num_qubits
    # Pauli labels are little-endian: the rightmost character is qubit 0.
    multiplicity = Counter(measured)
    observed = {index for index, qubit in enumerate(active) if multiplicity[qubit] % 2}
    label = "".join(
        "Z" if width - 1 - position in observed else "I" for position in range(width)
    )
    wired = _prepare_cut_markers(wired)
    observables = addon.expand_observables(PauliList([label]), compact, wired)
    problem = addon.partition_problem(
        circuit=wired, partition_labels=partitions, observables=observables
    )
    labels = sorted(problem.subcircuits, key=str)
    widths = [int(problem.subcircuits[lab].num_qubits) for lab in labels]
    if any(width > width_limit for width in widths):
        raise ValueError(
            f"Cut partition width {max(widths)} exceeds the limit of {width_limit} qubits."
        )

    expected = prod(len(basis.maps) for basis in problem.bases) * len(
        problem.subcircuits
    )
    if expected > max_subexperiments:
        raise ValueError(
            f"Cutting into {max_subcircuit_qubits}-qubit subcircuits needs "
            f"{expected} subexperiments, more than the limit of {max_subexperiments}."
        )

    overhead = _sampling_overhead(problem.bases)
    nonzero_terms = prod(
        sum(1 for coeff in basis.coeffs if coeff != 0) for basis in problem.bases
    )
    subexperiments, coefficients = _generate_exact_subexperiments(
        problem, nonzero_terms
    )
    metadata: Dict[str, Any] = {
        "cut_count": len(cut_markers),
        "cut_types": [cut_markers[index] for index in sorted(cut_markers)],
        "sampling_overhead": overhead,
        "num_subcircuits": len(labels),
        "subcircuit_widths": widths,
        "num_subexperiments": int(sum(len(v) for v in subexperiments.values())),
    }
    base_name = str(getattr(circuit, "name", None) or "circuit")
    return CuttingExperiment(
        subexperiments={
            lab: [
                _canonical_subexperiment(sub, f"{base_name}_cut_{lab}")
                for sub in subexperiments[lab]
            ]
            for lab in labels
        },
        coefficients=list(coefficients),
        subobservables=dict(problem.subobservables),
        measured_qubits=sorted(measured_set),
        metadata=metadata,
    )


def combine_subexperiment_metrics(
    metrics: Sequence[Mapping[str, Any]], experiment: CuttingExperiment
) -> Dict[str, Any]:
    """Describe a cut candidate by its compiled subexperiments.

    Every subexperiment is an independent circuit on the device, so per-shot
    quality is that of the worst one. Structural metrics use their maxima,
    and ``estimated_error`` is the largest finite estimate or ``None``.
    ``compile_time_s`` is the total, and the cut's description is merged in,
    including ``sampling_overhead`` for the shot cost at equal precision.

    Args:
        metrics: Compile metrics of every subexperiment.
        experiment: The experiment the subexperiments belong to.

    Returns:
        Candidate metrics for the cut strategy.

    Raises:
        ValueError: If ``metrics`` is empty.
    """
    if not metrics:
        raise ValueError("a cutting experiment needs at least one subexperiment")
    errors = [
        error
        for m in metrics
        if (error := finite_float_or_none(m.get("estimated_error"))) is not None
    ]
    combined: Dict[str, Any] = {
        "compile_time_s": float(
            sum(float(m.get("compile_time_s", 0.0)) for m in metrics)
        ),
        "depth": max(int(m["depth"]) for m in metrics),
        "size": max(int(m["size"]) for m in metrics),
        "width": max(int(m["width"]) for m in metrics),
        "two_qubit_ops": max(int(m["two_qubit_ops"]) for m in metrics),
        "estimated_error": max(errors) if errors else None,
        "dd_applied": all(bool(m.get("dd_applied")) for m in metrics),
        "measurement_flip_map": {},
        "measurement_flip_maps": [{}],
        "twirl_instances": 1,
    }
    labels = {m.get("dd_sequence_applied") for m in metrics}
    if combined["dd_applied"] and len(labels) == 1 and None not in labels:
        combined["dd_sequence_applied"] = labels.pop()
    profiles = [m.get("pass_profile") for m in metrics]
    mappings = [p for p in profiles if isinstance(p, Mapping)]
    if len(mappings) == len(profiles):
        combined["pass_profile"] = {
            "total_time_s": float(
                sum(float(p.get("total_time_s", 0.0)) for p in mappings)
            ),
            "passes": [entry for p in mappings for entry in p.get("passes", [])],
        }
    combined.update(experiment.metadata)
    combined["num_subexperiments"] = len(metrics)
    return combined


def _ordered_sampler_circuit(circuit: Any) -> Any:
    """Give each named register a contiguous range of sampler memory slots."""
    registered_bits = [bit for register in circuit.cregs for bit in register]
    if registered_bits == circuit.clbits:
        return circuit
    registered = set(registered_bits)
    if len(registered) != len(registered_bits):
        raise ValueError("Cutting requires disjoint classical registers.")

    from qiskit import ClassicalRegister, QuantumCircuit

    ordered = QuantumCircuit(name=circuit.name, metadata=dict(circuit.metadata))
    ordered.add_bits(circuit.qubits)
    ordered.add_register(*circuit.qregs, *circuit.cregs)
    loose = [bit for bit in circuit.clbits if bit not in registered]
    if loose:
        # BackendSamplerV2 sizes its memory from the registered slots only.
        names = {register.name for register in (*circuit.qregs, *circuit.cregs)}
        name = "cutting_memory"
        while name in names:
            name += "_"
        ordered.add_register(ClassicalRegister(bits=loose, name=name))
    ordered.compose(circuit, qubits=circuit.qubits, clbits=circuit.clbits, inplace=True)
    # Only the classical memory-slot order changed. The physical layout and
    # timing still describe the same instructions in the same order.
    ordered._layout = circuit.layout
    restore_circuit_schedule(ordered, _circuit_schedule(circuit))
    return ordered


def _has_free_cut_parameters(circuit: Any, bound: frozenset[Any]) -> bool:
    """Find free parameters even when Qiskit counts nested loop binders."""
    from qiskit.circuit import BoxOp, ForLoopOp, IfElseOp, SwitchCaseOp, WhileLoopOp

    if set(circuit.parameters) <= bound:
        return False
    remaining = circuit.copy_empty_like()
    for entry in circuit.data:
        operation = entry.operation
        if isinstance(operation, ForLoopOp):
            _, binder, body = operation.params
            body_bound = bound if binder is None else bound | {binder}
            if not _has_free_cut_parameters(body, body_bound):
                continue
        elif type(operation) in (IfElseOp, WhileLoopOp, SwitchCaseOp, BoxOp) and all(
            not _has_free_cut_parameters(block, bound) for block in operation.blocks
        ):
            continue
        remaining.append(entry, copy=False)
    return not set(remaining.parameters) <= bound


def _cut_sampler_input(circuit: Any, shots: int) -> Any:
    """Account for older Qiskit counting a static loop binder as a free parameter."""
    if not circuit.num_parameters or _has_free_cut_parameters(circuit, frozenset()):
        return circuit

    from qiskit.primitives.containers.sampler_pub import SamplerPub

    # All parameters belong to their loop bodies. Submit the original circuit
    # without assigning values to its Qiskit-managed loop variables.
    return SamplerPub(circuit, shots=shots, validate=False)


def _cut_readout_circuit(circuit: Any) -> Any:
    """Expose authored readouts for validation without changing the submitted circuit."""
    exposed, _ = _expose_defined_operations(
        circuit, _has_readout_or_store, within_blocks=True
    )
    return exposed


def _reconstruction_readouts(circuit: Any) -> dict[str, tuple[tuple[bool, bool], ...]]:
    """Identify reconstruction measurements and classical QPD flags."""
    from qbalance._readout_provenance import _MEASURED, _ONE, _ZERO, _output_bit_state

    registers = [
        register
        for register in circuit.cregs
        if register.name in {"observable_measurements", "qpd_measurements"}
    ]
    if not registers:
        return {}
    origins = _output_bit_state(circuit)
    readouts = {}
    for register in registers:
        slots = []
        for bit in register:
            possible = origins.get(bit, 0)
            measured = bool(possible & _MEASURED)
            if measured and possible & (_ZERO | _ONE):
                raise ValueError(
                    "A reconstruction readout must reach its final measurement "
                    "slot on every path."
                )
            classical_one = register.name == "qpd_measurements" and bool(
                possible & _ONE
            )
            slots.append((measured, classical_one))
        readouts[register.name] = tuple(slots)
    return readouts


def _validate_compiled_subexperiments(
    experiment: CuttingExperiment, compiled: Mapping[Hashable, Sequence[Any]]
) -> None:
    """Check partition sizes and required readout slots before submitting jobs."""
    if compiled.keys() != experiment.subexperiments.keys():
        raise ValueError("Compiled cutting partitions do not match the experiment.")
    for label, originals in experiment.subexperiments.items():
        outputs = compiled[label]
        if len(outputs) != len(originals):
            raise ValueError(
                f"Compiled cutting partition {label!r} has the wrong number of "
                "subexperiments."
            )
        for index, (original, output) in enumerate(
            zip(originals, outputs, strict=True)
        ):
            if _reconstruction_readouts(
                _cut_readout_circuit(original)
            ) != _reconstruction_readouts(_cut_readout_circuit(output)):
                raise ValueError(
                    f"Compiled cut subexperiment {index} in partition {label!r} "
                    "changed a reconstruction readout register or measurement slot."
                )


def _validate_sampler_outcomes(outcomes: Iterable[str], width: int) -> None:
    """Reject corrupted outcomes before the sampler extracts register bits."""
    for key in outcomes:
        try:
            outcome = int(key, 16)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid cut readout value {key!r}.") from exc
        if outcome < 0 or outcome.bit_length() > width:
            raise ValueError(
                f"Cut readout value {key!r} does not fit {width} classical bits."
            )


def _sampler_readout(result: Any, circuits: Sequence[Any], shots: int) -> Any:
    """Recover joint shot outcomes when a backend returns a histogram only."""
    from qiskit.result.models import ExperimentResultData

    from qbalance.execution.runner import _count_outcomes

    if not getattr(result, "success", True):
        status = getattr(result, "status", None) or "no status reported"
        raise ValueError(f"Backend failed the cutting job: {status}.")

    results = list(result.results)
    if len(results) != len(circuits):
        raise ValueError("Backend returned the wrong number of cut subexperiments.")
    recovered = False
    for index, (entry, circuit) in enumerate(zip(results, circuits)):
        if not getattr(entry, "success", True):
            status = getattr(entry, "status", None) or "no status reported"
            raise ValueError(f"Backend failed cut subexperiment {index}: {status}.")
        if entry.shots != shots:
            raise ValueError(
                "Backend returned the wrong shot count for circuit cutting."
            )
        memory = getattr(entry.data, "memory", None)
        if isinstance(memory, (str, bytes, bytearray)):
            raise ValueError(
                "Backend returned invalid shot memory for circuit cutting."
            )
        if memory is not None and len(memory):
            if len(memory) != shots:
                raise ValueError(
                    "Backend returned incomplete shot memory for circuit cutting."
                )
            _validate_sampler_outcomes(memory, circuit.num_clbits)
            continue
        raw_counts = getattr(entry.data, "counts", None)
        if raw_counts is not None and not isinstance(raw_counts, Mapping):
            raise ValueError(
                "Backend returned invalid joint counts for circuit cutting."
            )
        if not raw_counts:
            readout = _cut_readout_circuit(circuit)
            if _contains_measurement(readout.data):
                raise ValueError(
                    "Backend returned neither shot memory nor counts for a measured "
                    "cut subexperiment."
                )
            qpd = _reconstruction_readouts(readout).get("qpd_measurements", ())
            if any(classical_one for _, classical_one in qpd):
                raise ValueError(
                    "Backend returned neither shot memory nor counts for a cut "
                    "subexperiment with a potentially nonzero classical QPD flag."
                )
            continue
        counts = _count_outcomes(raw_counts, circuit.num_clbits)
        if sum(counts.values()) != shots:
            raise ValueError(
                "Backend returned invalid joint counts for circuit cutting."
            )
        # The reconstruction averages joint outcomes within each partition, so
        # expanding counts preserves the estimate without knowing shot order.
        memory = []
        for outcome, frequency in counts.items():
            memory.extend(repeat(hex(outcome), frequency))
        replacement = copy(entry)
        replacement.data = ExperimentResultData.from_dict(
            {**entry.data.to_dict(), "memory": memory}
        )
        results[index] = replacement
        recovered = True
    if not recovered:
        return result
    readout = copy(result)
    readout.results = results
    return readout


def _reconstruct_z_parity(
    experiment: CuttingExperiment, results: Mapping[Hashable, Any]
) -> float | None:
    """Aggregate joint shot parity for one Z observable per partition."""
    from qiskit.quantum_info import PauliList

    if results.keys() != experiment.subobservables.keys():
        return None

    coefficients = experiment.coefficients
    numerators = [1] * len(coefficients)
    denominators = [1] * len(coefficients)
    for label, observables in experiment.subobservables.items():
        if not isinstance(observables, PauliList) or len(observables) != 1:
            return None
        observable = observables[0]
        partition_results = results[label]
        if (
            observable.phase != 0
            or np.any(observable.x)
            or len(partition_results) != len(coefficients)
        ):
            return None

        num_measured = int(np.count_nonzero(observable.z))
        for index, result in enumerate(partition_results):
            data = result.data
            obs = getattr(data, "observable_measurements", None)
            qpd = getattr(data, "qpd_measurements", None)
            if obs is None or qpd is None or obs.num_bits != max(1, num_measured):
                return None

            # XOR across packed bytes before looking up their parity. An
            # identity observable receives a dummy readout that must be ignored.
            parity = np.bitwise_xor.reduce(qpd.array, axis=-1)
            if num_measured:
                parity ^= np.bitwise_xor.reduce(obs.array, axis=-1)
            odd_shots = int(np.count_nonzero(_BYTE_PARITY[parity]))
            numerators[index] *= qpd.num_shots - 2 * odd_shots
            denominators[index] *= qpd.num_shots

    # A cut can amplify rounding in the product of partition means by a
    # large coefficient. Keep the shot ratios exact until the final sum.
    terms = zip(coefficients, numerators, denominators, strict=True)
    return float(
        sum(
            (
                _coefficient_fraction(coefficient) * Fraction(numerator, denominator)
                for (coefficient, _), numerator, denominator in terms
            ),
            Fraction(),
        )
    )


def run_cutting_experiment(
    experiment: CuttingExperiment,
    compiled: Mapping[Hashable, Sequence[Any]],
    backend: Any,
    shots: int,
    seed: Optional[int] = None,
) -> float:
    """Run compiled subexperiments and reconstruct the circuit's Z-parity.

    Args:
        experiment: The cutting experiment.
        compiled: Compiled subexperiments per partition label, in the order of
            ``experiment.subexperiments``, with disjoint classical registers.
        backend: Backend to run on. For runnable legacy backends, the sampler
            uses ``configuration().max_experiments`` when available.
        shots: Shots per subexperiment.
        seed (default: None): Non-negative base simulator seed. If omitted, use
            a non-negative seed configured on the backend when available. Each
            backend job uses a separate deterministic seed when the backend
            supports seeding and a base seed was supplied or configured.

    Returns:
        The reconstructed Z-parity over the final measured classical slots.

    Raises:
        ValueError: If the original circuit measured nothing, compiled
            partitions or reconstruction readouts do not match the experiment,
            compiled registers overlap, shots or seed are invalid, an execution
            failed, or a subexperiment with measurements or a potentially
            nonzero classical QPD flag has no complete and valid readout.
    """
    if not experiment.measured_qubits:
        raise ValueError(
            "Circuit has no measurements, so a cut execution has nothing to "
            "reconstruct."
        )
    shots = validate_integral("shots", shots, positive=True)
    base_seed = (
        None if seed is None else validate_integral("seed", seed, non_negative=True)
    )
    _validate_compiled_subexperiments(experiment, compiled)
    from qiskit.primitives import BackendSamplerV2
    from qiskit.providers import BackendV2, Options
    from qiskit_addon_cutting import reconstruct_expectation_values

    from qbalance.backends.aer import _ignore_ibm_max_circuits_warning
    from qbalance.execution.runner import (
        _backend_job_result,
        _ensure_backend,
        _offset_simulator_seed,
        _prepare_aer_circuits,
        _prepare_run_kwargs,
        _submit_backend_job,
    )

    runnable = _ensure_backend(backend)
    prepared = {
        label: [
            _ordered_sampler_circuit(circuit)
            for circuit in _prepare_aer_circuits(runnable, compiled[label])
        ]
        for label in experiment.subexperiments
    }
    options = {"default_shots": shots}
    original_run = runnable.run
    optional_kwargs = {"seed_simulator": base_seed, "memory": True}
    supported_kwargs = _prepare_run_kwargs(original_run, optional_kwargs)
    unsupported_kwargs = optional_kwargs.keys() - supported_kwargs.keys()
    if base_seed is None and "seed_simulator" in supported_kwargs:
        backend_options = getattr(runnable, "options", None)
        configured_seed = (
            backend_options.get("seed_simulator")
            if isinstance(backend_options, Mapping)
            else getattr(backend_options, "seed_simulator", None)
        )
        if configured_seed is not None:
            # Some providers use a negative seed to request random seeding.
            with suppress(ValueError):
                base_seed = validate_integral(
                    "seed_simulator", configured_seed, non_negative=True
                )
    backend_jobs = count()

    class SamplerBackend(BackendV2):
        """Adapt the sampler's run options and readout around the live backend."""

        @property
        def target(self) -> Any:
            return getattr(runnable, "target", None)

        @property
        def max_circuits(self) -> Any:
            try:
                with _ignore_ibm_max_circuits_warning(__name__):
                    return runnable.max_circuits
            except AttributeError:
                configuration = getattr(runnable, "configuration", None)
                if callable(configuration):
                    return getattr(configuration(), "max_experiments", None)
                return None

        @classmethod
        def _default_options(cls) -> Any:
            return Options()

        def run(self, circuits: Sequence[Any], **kwargs: Any) -> Any:
            # BackendSamplerV2 always requests memory and a simulator seed.
            for key in unsupported_kwargs:
                kwargs.pop(key, None)
            if base_seed is not None and "seed_simulator" in supported_kwargs:
                # Assign a new seed to each actual submission, including batches
                # split by the sampler to honor the backend's circuit limit.
                kwargs["seed_simulator"] = _offset_simulator_seed(
                    base_seed, next(backend_jobs)
                )
            job = _submit_backend_job(original_run, circuits, kwargs)
            return SimpleNamespace(
                result=lambda: _sampler_readout(
                    _backend_job_result(job, original_run, circuits, kwargs),
                    circuits,
                    shots,
                )
            )

    sampler_backend = SamplerBackend()
    results = {}
    for lab, circuits in prepared.items():
        sampler = BackendSamplerV2(backend=sampler_backend, options=options)
        results[lab] = sampler.run(
            [_cut_sampler_input(circuit, shots) for circuit in circuits]
        ).result()
    parity = _reconstruct_z_parity(experiment, results)
    if parity is not None:
        return parity
    values = reconstruct_expectation_values(
        results, experiment.coefficients, experiment.subobservables
    )
    return float(values[0])


def evaluate_cutting_experiment(
    experiment: CuttingExperiment,
    backend: Any,
    compile_subexperiment: Callable[[Any], Tuple[Sequence[Any], Mapping[str, Any]]],
    *,
    execute: bool,
    shots: int,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Compile every subexperiment of a cut and optionally run the cut.

    Args:
        experiment: The cutting experiment.
        backend: Backend to run on.
        compile_subexperiment: Compiles one subexperiment circuit into
            ``(instances, metrics)``.  A cut strategy cannot twirl, so its
            first instance is the one that runs.
        execute: Whether to run the subexperiments and reconstruct.
        shots: Shots per subexperiment.
        seed (default: None): Simulator seed, as for ``run_cutting_experiment``.

    Returns:
        The metrics of ``combine_subexperiment_metrics``, plus
        ``cut_parity_expval`` and ``cut_shots_total`` after a run or
        ``exec_error`` when the run failed. Compilation or metric aggregation
        failures return ``compile_error`` together with the cut's description.

    Raises:
        ValueError: If ``execute`` is not a boolean.
    """
    execute = validate_flag("execute", execute)
    compiled: Dict[Hashable, List[Any]] = {}
    sub_metrics: List[Mapping[str, Any]] = []
    try:
        for label, circuits in experiment.subexperiments.items():
            compiled[label] = []
            for sub in circuits:
                sub_instances, sub_m = compile_subexperiment(sub)
                compiled[label].append(sub_instances[0])
                sub_metrics.append(sub_m)
        m = combine_subexperiment_metrics(sub_metrics, experiment)
    except Exception as e:
        return {"compile_error": error_message(e), **experiment.metadata}

    if execute:
        try:
            m["cut_parity_expval"] = run_cutting_experiment(
                experiment, compiled, backend, shots=shots, seed=seed
            )
            m["cut_shots_total"] = int(shots) * int(m["num_subexperiments"])
        except Exception as e:
            m["exec_error"] = error_message(e)
    return m
