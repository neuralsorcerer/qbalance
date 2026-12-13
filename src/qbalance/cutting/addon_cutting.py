# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from collections import Counter, deque
from copy import copy
from dataclasses import dataclass, field
from itertools import groupby, repeat
from math import prod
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
    bit_index,
    instruction_parts,
    is_terminal_measurement,
    measured_clbits,
    restore_circuit_schedule,
    validate_integral,
)

log = get_logger(__name__)


def _with_cuttable_gate_matrices(circuit: Any) -> Any:
    """Supply matrices for defined two-qubit gates the finder cannot read."""
    from qiskit import QuantumCircuit
    from qiskit.circuit import Gate
    from qiskit.circuit.exceptions import CircuitError
    from qiskit.circuit.library import UnitaryGate
    from qiskit.quantum_info import Operator

    if not isinstance(circuit, QuantumCircuit):
        return circuit
    normalized = circuit
    for index, entry in enumerate(circuit.data):
        gate = entry.operation
        if (
            not isinstance(gate, Gate)
            or gate.num_qubits != 2
            or gate.is_parameterized()
        ):
            continue
        try:
            gate.to_matrix()
        except CircuitError:
            if gate.definition is None:
                continue
            # Qiskit can construct this matrix from the gate definition, but
            # the cut finder only calls the gate's own to_matrix method.
            matrix = UnitaryGate(Operator(gate).data, label=gate.label or gate.name)
            if normalized is circuit:
                normalized = circuit.copy()
            normalized.data[index] = entry.replace(operation=matrix)
    return normalized


def find_cuts_best_effort(
    circuit: Any,
    max_subcircuit_qubits: int,
    max_backjumps: int = 10_000,
    max_gamma: float = 1e6,
) -> Tuple[Any, Dict[str, Any]]:
    """Find gate and wire cuts that fit ``circuit`` into narrower subcircuits.

    This runs ``qiskit_addon_cutting.find_cuts`` with the given optimization
    parameters and subcircuit width. Defined, bound two-qubit gates can
    supply a matrix through their Qiskit definitions.

    Args:
        circuit: Circuit to cut; it must carry no classical bits.
        max_subcircuit_qubits: Widest subcircuit allowed.
        max_backjumps (default: 10000): Search budget of the cut finder.
        max_gamma (default: 1000000.0): Search cutoff in gamma, the square
            root of sampling overhead. The add-on may return a greedy cut
            with a higher cost when the search stops.

    Returns:
        ``(cut_circuit, metadata)``: the circuit with its cut instructions,
        and the finder's metadata (``cuts``, ``sampling_overhead``, ...).

    Raises:
        ValueError: If the subcircuit width is not a positive integer.
        OptionalDependencyError: If qiskit-addon-cutting is not installed.
        QBalanceError: If the installed qiskit-addon-cutting does not
            expose the automated cut finder.
    """
    subcircuit_qubits = validate_integral(
        "max_subcircuit_qubits", max_subcircuit_qubits, positive=True
    )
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

    if isinstance(circuit, QuantumCircuit):
        circuit = PassManager(_cutting_name_pass()).run(circuit)
    cut_circuit, meta = find_cuts(
        _with_cuttable_gate_matrices(circuit),
        optimization=optimization,
        constraints=constraints,
    )
    return cut_circuit, dict(meta)


# Exact quasi-probability expansion enumerates every term of every cut; past
# this many subexperiments compiling and running them is impractical, and the
# sampling overhead is prohibitive anyway (4 CNOT cuts already cost 9**4).
MAX_SUBEXPERIMENTS = 1024
_BYTE_PARITY = np.array([byte.bit_count() & 1 for byte in range(256)], dtype=np.uint8)


@dataclass
class CuttingExperiment:
    """Subexperiments that together reconstruct a cut circuit's Z-parity.

    Args:
        subexperiments: Subexperiment circuits per partition label.
        coefficients: Quasi-probability coefficients, one per sample.
        subobservables: Observable per partition label.
        measured_qubits: Qubits the original circuit measured; the parity
            observable is ``Z`` on each of them. When there are active qubits,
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


def _cutting_name_pass() -> Any:
    """Keep defined gates from being mistaken for cutting or scheduling directives."""
    from qiskit.circuit import (
        Barrier,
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


def _unitary_part(circuit: Any) -> Tuple[Any, List[int]]:
    """Return ``circuit`` without its terminal measurements, plus the measured qubits.

    qiskit-addon-cutting rejects circuits with classical bits and gates on
    more than two qubits, so measurements are split off (they define the
    observable instead). Scheduling directives, inactive control flow and
    independent classical stores are dropped, and wider gates are unrolled.
    """
    from qiskit import QuantumCircuit
    from qiskit.circuit import ControlFlowOp
    from qiskit.transpiler import PassManager
    from qiskit.transpiler.passes import Unroll3qOrMore

    active = [
        entry
        for entry in circuit.data
        if not (
            isinstance(entry.operation, ControlFlowOp)
            and _is_inactive_control_flow(entry.operation)
        )
    ]
    if len(active) != len(circuit.data):
        # Dead blocks can contain opaque instructions. Drop them before
        # trying to resolve any collisions in their definitions.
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
    measured: List[int] = []
    for index, (inst, qargs, cargs) in enumerate(data):
        name = getattr(inst, "name", "")
        if name == "measure":
            if not is_terminal_measurement(data, index):
                raise ValueError("Circuit cutting supports only terminal measurements.")
            measured.append(bit_index(circuit, qargs[0]))
            continue
        if (
            name in SCHEDULING_DIRECTIVES
            or name == "store"
            or _is_inactive_control_flow(inst)
        ):
            continue
        if _uses_classical_data(inst, cargs):
            raise ValueError(
                f"Circuit cutting does not support {name!r}, which uses classical data."
            )
        unitary.append(inst, [bit_index(circuit, qubit) for qubit in qargs])
    return PassManager([Unroll3qOrMore(), resolve_names]).run(unitary), measured


def _cut_operations(
    circuit: Any, wires: Sequence[int], width_limit: int, name_normalizer: Any
) -> Iterable[tuple[Any, list[int]]]:
    """Expose quantum operations from instructions too wide to keep intact."""
    from qiskit.circuit import Gate

    for inst, qargs, _ in map(instruction_parts, circuit.data):
        if not qargs or inst.name in SCHEDULING_DIRECTIVES:
            continue
        indices = [wires[bit_index(circuit, qubit)] for qubit in qargs]
        # The finder can cut a Gate directly. Non-gate instructions such as
        # Initialize can expose resets and gates through their definitions.
        if len(indices) > width_limit and not isinstance(inst, Gate):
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


def _drop_zero_weight_cut_terms(circuit: Any) -> None:
    """Remove empty QPD terms before the add-on forms their Cartesian product."""
    from qiskit_addon_cutting.qpd import QPDBasis, TwoQubitQPDGate

    for index, entry in enumerate(circuit.data):
        gate = entry.operation
        if not isinstance(gate, TwoQubitQPDGate) or gate.basis_id is not None:
            continue
        basis = gate.basis
        active = [
            (operations, coeff)
            for operations, coeff in zip(basis.maps, basis.coeffs)
            if coeff != 0.0
        ]
        if len(active) == len(basis.maps):
            continue
        maps, coeffs = zip(*active)
        compact = TwoQubitQPDGate(QPDBasis(maps, coeffs), label=gate.label)
        circuit.data[index] = entry.replace(operation=compact)


def _expand_cut_wires(circuit: Any) -> Any:
    """Turn each wire cut into a move on distinct segments of its qubit."""
    from qiskit_addon_cutting import cut_wires

    cut_bits = [entry.qubits[0] for entry in circuit.get_instructions("cut_wire")]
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


def prepare_cutting_experiment(
    circuit: Any,
    max_subcircuit_qubits: int,
    max_backjumps: int = 10_000,
    max_gamma: float = 1e6,
    max_subexperiments: int = MAX_SUBEXPERIMENTS,
) -> Optional[CuttingExperiment]:
    """Cut ``circuit`` into subcircuits of at most ``max_subcircuit_qubits`` qubits.

    The observable is the Z-parity of the measured qubits -- the quantity ZNE
    extrapolates -- and every quasi-probability term is enumerated exactly
    (``num_samples=inf``), which keeps the experiment deterministic.

    Args:
        circuit: Circuit to cut. If it exceeds the width limit, every
            measurement must be terminal.
        max_subcircuit_qubits: Width limit for each subcircuit.
        max_backjumps (default: 10000): Cut-finder search budget.
        max_gamma (default: 1e6): Cut-finder cutoff in gamma, the square root
            of sampling overhead. A greedy fallback may exceed it.
        max_subexperiments (default: MAX_SUBEXPERIMENTS): Positive integer
            limit on the number of subexperiments.

    Returns:
        The cutting experiment, or ``None`` when the circuit fits the width
        limit or has neither quantum operations nor measurements. A wider
        circuit whose connected parts each fit splits without cuts.
        Measurements of an otherwise idle circuit are grouped into
        subcircuits that fit the width limit.

    Raises:
        OptionalDependencyError: If the circuit exceeds the width limit and
            qiskit-addon-cutting is not installed.
        ValueError: If the width or subexperiment limit is invalid, a circuit
            to be cut has non-terminal measurements or classically controlled
            operations, or no cut fits the width or subexperiment limit.
    """
    width_limit = validate_integral(
        "max_subcircuit_qubits", max_subcircuit_qubits, positive=True
    )
    if circuit.num_qubits <= width_limit:
        return None
    max_subexperiments = validate_integral(
        "max_subexperiments", max_subexperiments, positive=True
    )

    try:
        import qiskit_addon_cutting as addon
        from qiskit import QuantumCircuit
        from qiskit.converters import circuit_to_dag
        from qiskit.quantum_info import PauliList
        from qiskit_addon_cutting.instructions import CutWire
        from qiskit_addon_cutting.qpd import TwoQubitQPDGate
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
    cut_circuit = compact
    if partitions is None:
        components = circuit_to_dag(compact).separable_circuits(remove_idle_qubits=True)
        if any(component.num_qubits() > width_limit for component in components):
            cut_circuit, _ = find_cuts_best_effort(
                compact, width_limit, max_backjumps=max_backjumps, max_gamma=max_gamma
            )
    # Count both existing and automatically inserted cut markers.
    cut_types = []
    for entry in cut_circuit.data:
        if isinstance(entry.operation, CutWire):
            cut_types.append("Wire Cut")
        elif isinstance(entry.operation, TwoQubitQPDGate):
            cut_types.append("Gate Cut")

    width = compact.num_qubits
    # Pauli labels are little-endian: the rightmost character is qubit 0.
    observed = {index for index, qubit in enumerate(active) if qubit in measured_set}
    label = "".join(
        "Z" if width - 1 - position in observed else "I" for position in range(width)
    )
    wired = _expand_cut_wires(cut_circuit)
    _drop_zero_weight_cut_terms(wired)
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

    terms = 1
    for basis in problem.bases:
        terms *= len(basis.maps)
    expected = terms * len(problem.subcircuits)
    if expected > max_subexperiments:
        raise ValueError(
            f"Cutting into {max_subcircuit_qubits}-qubit subcircuits needs "
            f"{expected} subexperiments, more than the limit of {max_subexperiments}."
        )

    subexperiments, coefficients = addon.generate_cutting_experiments(
        circuits=problem.subcircuits,
        observables=problem.subobservables,
        num_samples=np.inf,
    )
    gamma = prod((float(basis.kappa) for basis in problem.bases), start=1.0)
    metadata: Dict[str, Any] = {
        "cut_count": len(cut_types),
        "cut_types": cut_types,
        "sampling_overhead": gamma * gamma,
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
    quality is that of the worst one: structural metrics and
    ``estimated_error`` are the maxima.  ``compile_time_s`` is the total, and
    the cut's own description -- notably ``sampling_overhead``, the factor by
    which shots must grow for the same precision -- is merged in.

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
        float(m["estimated_error"])
        for m in metrics
        if isinstance(m.get("estimated_error"), (int, float))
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


def _reconstruction_readouts(circuit: Any) -> dict[str, tuple[bool, ...]]:
    """Identify which slots of each reconstruction register receive a measurement."""
    registers = [
        register
        for register in circuit.cregs
        if register.name in {"observable_measurements", "qpd_measurements"}
    ]
    if not registers:
        return {}
    measured = set(measured_clbits(circuit) or ())
    return {
        register.name: tuple(bit_index(circuit, bit) in measured for bit in register)
        for register in registers
    }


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
            if _reconstruction_readouts(original) != _reconstruction_readouts(output):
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
            if _contains_measurement(circuit.data):
                raise ValueError(
                    "Backend returned neither shot memory nor counts for a measured "
                    "cut subexperiment."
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
        for outcome, count in counts.items():
            memory.extend(repeat(hex(outcome), count))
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
    term_expectations = np.ones(len(coefficients), dtype=float)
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
            term_expectations[index] *= (qpd.num_shots - 2 * odd_shots) / qpd.num_shots

    terms = zip(coefficients, term_expectations, strict=True)
    return float(sum(coefficient * term for (coefficient, _), term in terms))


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
        backend: Backend to run on.
        shots: Shots per subexperiment.
        seed (default: None): Non-negative base simulator seed. Each partition
            runs on a separate random stream, with seeds wrapping modulo
            ``2**63``, when the backend supports seeding.

    Returns:
        The reconstructed ``<Z x ... x Z>`` over the measured qubits.

    Raises:
        ValueError: If the original circuit measured nothing, compiled
            partitions or reconstruction readouts do not match the experiment,
            compiled registers overlap, an execution failed, or a measured
            subexperiment has no complete and valid readout.
    """
    if not experiment.measured_qubits:
        raise ValueError(
            "Circuit has no measurements, so a cut execution has nothing to "
            "reconstruct."
        )
    _validate_compiled_subexperiments(experiment, compiled)
    from qiskit.primitives import BackendSamplerV2
    from qiskit.providers import BackendV2, Options
    from qiskit_addon_cutting import reconstruct_expectation_values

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
    shots = validate_integral("shots", shots, positive=True)
    options = {"default_shots": shots}
    base_seed = (
        None if seed is None else validate_integral("seed", seed, non_negative=True)
    )
    original_run = runnable.run
    optional_kwargs = {"seed_simulator": base_seed, "memory": True}
    supported_kwargs = _prepare_run_kwargs(original_run, optional_kwargs)
    unsupported_kwargs = optional_kwargs.keys() - supported_kwargs.keys()

    class SamplerBackend(BackendV2):
        """Adapt the sampler's run options and readout around the live backend."""

        @property
        def target(self) -> Any:
            return runnable.target

        @property
        def max_circuits(self) -> Any:
            return runnable.max_circuits

        @classmethod
        def _default_options(cls) -> Any:
            return Options()

        def run(self, circuits: Sequence[Any], **kwargs: Any) -> Any:
            # BackendSamplerV2 always requests memory and a simulator seed.
            for key in unsupported_kwargs:
                kwargs.pop(key, None)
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
    for index, (lab, circuits) in enumerate(prepared.items()):
        if base_seed is not None and "seed_simulator" in supported_kwargs:
            # Reconstruction multiplies partition estimates. Restarting the
            # same random stream for identical circuits biases that product.
            options["seed_simulator"] = _offset_simulator_seed(base_seed, index)
        sampler = BackendSamplerV2(backend=sampler_backend, options=options)
        results[lab] = sampler.run(circuits).result()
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
        ``exec_error`` when the run failed.  When a subexperiment cannot be
        compiled, ``compile_error`` together with the cut's description.
    """
    compiled: Dict[Hashable, List[Any]] = {}
    sub_metrics: List[Mapping[str, Any]] = []
    try:
        for label, circuits in experiment.subexperiments.items():
            compiled[label] = []
            for sub in circuits:
                sub_instances, sub_m = compile_subexperiment(sub)
                compiled[label].append(sub_instances[0])
                sub_metrics.append(sub_m)
    except Exception as e:
        return {"compile_error": error_message(e), **experiment.metadata}

    m = combine_subexperiment_metrics(sub_metrics, experiment)
    if execute:
        try:
            m["cut_parity_expval"] = run_cutting_experiment(
                experiment, compiled, backend, shots=shots, seed=seed
            )
            m["cut_shots_total"] = int(shots) * int(m["num_subexperiments"])
        except Exception as e:
            m["exec_error"] = error_message(e)
    return m
