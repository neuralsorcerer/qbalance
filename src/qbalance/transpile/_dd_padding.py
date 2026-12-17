# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Callable, Sequence
from functools import wraps
from math import ceil, isclose, isfinite, ulp
from typing import Any

from qiskit.circuit import (
    ClassicalRegister,
    Delay,
    Gate,
    Measure,
    ParameterExpression,
    Reset,
)
from qiskit.dagcircuit import DAGCircuit
from qiskit.passmanager import BaseController
from qiskit.transpiler import AnalysisPass, InstructionDurations
from qiskit.transpiler.exceptions import TranspilerError
from qiskit.transpiler.passes import (
    ALAPScheduleAnalysis,
    ASAPScheduleAnalysis,
    PadDelay,
    PadDynamicalDecoupling,
)

from qbalance.transpile._target_aliases import _uses_legacy_open_cx_registration

SCHEDULING_DURATIONS = "qbalance_scheduling_durations"


def _recorded_scheduler_run(
    task: Any, scheduler: type[ALAPScheduleAnalysis] | type[ASAPScheduleAnalysis]
) -> Callable[[DAGCircuit], Any]:
    run = task.run
    # Provider subclasses can inherit both methods or supply their own
    # scheduler or duration lookup. Only the inherited pair proves which
    # table the successful schedule used.
    uses_standard_timing = (
        getattr(run, "__func__", None) is scheduler.run
        and getattr(task._get_node_duration, "__func__", None)
        is scheduler._get_node_duration
    )

    @wraps(run)
    def record(dag: DAGCircuit) -> Any:
        result = run(dag)
        task.property_set[SCHEDULING_DURATIONS] = (
            task.durations if uses_standard_timing else None
        )
        return result

    return record


def record_preset_scheduling_durations(manager: Any) -> None:
    """Record the duration table from the preset scheduler that executes."""
    tasks = []
    for name in ("pre_scheduling", "scheduling", "post_scheduling"):
        stage = getattr(manager, name, None)
        controller = getattr(stage, "to_flow_controller", None)
        if callable(controller):
            tasks.append(controller())
    while tasks:
        task = tasks.pop()
        if isinstance(task, BaseController):
            tasks.extend(getattr(task, "tasks", ()))
        elif isinstance(
            task, (ALAPScheduleAnalysis, ASAPScheduleAnalysis)
        ) and not getattr(task, "_qbalance_records_durations", False):
            scheduler = (
                ALAPScheduleAnalysis
                if isinstance(task, ALAPScheduleAnalysis)
                else ASAPScheduleAnalysis
            )
            task.run = _recorded_scheduler_run(task, scheduler)
            task._qbalance_records_durations = True


def suppression_durations(
    selected: InstructionDurations, default: InstructionDurations
) -> InstructionDurations:
    """Use preset timings first, with Target timings for newly inserted gates."""
    if (
        type(selected) is not InstructionDurations
        or type(default) is not InstructionDurations
    ):
        # Stored rows cannot reproduce a provider's custom duration lookup.
        return selected
    merged = InstructionDurations(dt=selected.dt)
    # A global entry from the selected table must also take precedence over
    # more specific entries supplied only by the fallback table.
    selected_names = selected.duration_by_name
    selected_qubits = selected.duration_by_name_qubits
    for fallback, destination in (
        (default.duration_by_name, merged.duration_by_name),
        (default.duration_by_name_qubits, merged.duration_by_name_qubits),
        (
            default.duration_by_name_qubits_params,
            merged.duration_by_name_qubits_params,
        ),
    ):
        for key, (duration, unit) in fallback.items():
            name = key if isinstance(key, str) else key[0]
            if name in selected_names or (
                not isinstance(key, str) and key[:2] in selected_qubits
            ):
                continue
            if unit == "dt" and default.dt is not None and default.dt != selected.dt:
                duration, unit = duration * default.dt, "s"
            destination[key] = duration, unit
    merged.update(selected)
    return merged


def pad_with_durations(padding: Any, durations: InstructionDurations) -> None:
    """Keep Target padding eligibility while using the scheduler's durations."""

    def get_duration(node: Any, dag: DAGCircuit) -> Any:
        qubits = [dag.find_bit(bit).index for bit in node.qargs]
        return durations.get(node.op, qubits, unit=padding.property_set["time_unit"])

    padding.get_duration = get_duration


def _alignment(operation: Any, pulse: int, acquisition: int) -> int | None:
    if isinstance(operation, (Measure, Reset)):
        return acquisition
    if isinstance(operation, Gate):
        return pulse
    return None


def _align_seconds(
    start: int | float, alignment: int | None, dt: float | None, tolerance: float
) -> int | float:
    if alignment is None or dt is None or not isfinite(dt) or dt <= 0:
        return start
    spacing = alignment * dt
    position = start / spacing
    nearest = round(position) * spacing
    if abs(start - nearest) <= max(tolerance, 4 * ulp(start)):
        return start
    return ceil(position) * spacing


def _operation_duration(
    operation: Any, qubits: list[int], durations: Any, unit: str = "dt"
) -> int | float:
    duration = durations.get(operation, qubits, unit=unit)
    if isinstance(duration, ParameterExpression):
        duration = duration.numeric()
    return int(duration) if unit == "dt" else float(duration)


def _earliest_start(
    operation: Any,
    qubits: Sequence[Any],
    clbits: Sequence[Any],
    available: dict[Any, int | float],
    clbit_write_latency: int,
) -> int | float:
    latency = clbit_write_latency if isinstance(operation, Measure) else 0
    return max(
        max((available.get(bit, 0) for bit in qubits), default=0),
        max((available.get(bit, 0) - latency for bit in clbits), default=0),
    )


def schedule_requires_repair(
    circuit: Any,
    target: Any,
    starts: Sequence[int | float],
    clbit_write_latency: int,
    *,
    durations: InstructionDurations | None = None,
) -> bool:
    """Check a preset schedule against known physical timing constraints."""
    pulse = getattr(target, "pulse_alignment", 1)
    acquisition = getattr(target, "acquire_alignment", 1)
    unit = getattr(circuit, "_unit", None)
    if unit not in {"dt", "s"}:
        return False

    in_ticks = unit == "dt"
    dt = getattr(target, "dt", None)
    # ALAP obtains absolute starts by subtracting from the schedule length.
    # Allow roundoff at that scale when the scheduler uses floating-point seconds.
    tolerance: int | float = 0
    if not in_ticks:
        span = max(max(starts, default=0), getattr(circuit, "_duration", None) or 0)
        tolerance = 4 * ulp(span)
    if durations is None:
        durations = target.durations()
    available: dict[Any, int | float] = {}
    for entry, start in zip(circuit.data, starts, strict=True):
        if not entry.qubits and not entry.clbits:
            continue
        operation = entry.operation
        alignment = _alignment(operation, pulse, acquisition)
        if in_ticks and start % (alignment or 1):
            return True
        if not in_ticks and _align_seconds(start, alignment, dt, tolerance) != start:
            return True
        earliest = _earliest_start(
            operation, entry.qubits, entry.clbits, available, clbit_write_latency
        )
        if earliest - start > tolerance:
            return True
        qubits = tuple(circuit.find_bit(bit).index for bit in entry.qubits)
        timed_operation = (
            "cx"
            if _uses_legacy_open_cx_registration(target, operation, qubits)
            else operation
        )
        try:
            end = start + _operation_duration(
                timed_operation, list(qubits), durations, unit
            )
        except TranspilerError:
            # A backend scheduling plugin may know durations absent from its Target.
            continue
        for bit in entry.qubits + entry.clbits:
            available[bit] = end
    return False


class RepairScheduledOverlaps(AnalysisPass):
    """Align start times and propagate shifts through dependent operations."""

    def __init__(
        self, target: Any, durations: InstructionDurations | None = None
    ) -> None:
        super().__init__()
        self._durations = target.durations() if durations is None else durations
        self._pulse_alignment = target.pulse_alignment
        self._acquire_alignment = target.acquire_alignment
        self._dt = getattr(target, "dt", None)

    def run(self, dag: Any) -> None:
        unit = self.property_set["time_unit"]
        if unit not in {"dt", "s"} or (unit == "s" and self._dt is None):
            return

        starts = self.property_set["node_start_time"]
        tolerance = 4 * ulp(max(starts.values(), default=0)) if unit == "s" else 0
        clbit_latency = self.property_set.get("clbit_write_latency", 0)
        available: dict[Any, int | float] = {}
        for node in dag.topological_op_nodes():
            operation = node.op
            earliest = _earliest_start(
                operation, node.qargs, node.cargs, available, clbit_latency
            )
            start = max(starts[node], earliest)
            alignment = _alignment(
                operation, self._pulse_alignment, self._acquire_alignment
            )
            if unit == "dt":
                start += -start % (alignment or 1)
            else:
                start = _align_seconds(start, alignment, self._dt, tolerance)
            starts[node] = start

            qubits = [dag.find_bit(bit).index for bit in node.qargs]
            end = start + _operation_duration(operation, qubits, self._durations, unit)
            for bit in node.qargs + node.cargs:
                available[bit] = end


class CheckDDDeviceClock(AnalysisPass):
    """Check that changing a seconds-based schedule to device ticks is safe."""

    def __init__(self, durations: InstructionDurations) -> None:
        super().__init__()
        self._durations = durations

    def run(self, dag: DAGCircuit) -> None:
        dt = self._durations.dt
        for node in dag.op_nodes():
            qubits = [dag.find_bit(bit).index for bit in node.qargs]
            seconds = _operation_duration(node.op, qubits, self._durations, "s")
            ticks = seconds / dt
            if (
                not isfinite(ticks)
                or ticks < 0
                or not isclose(seconds, round(ticks) * dt, rel_tol=0, abs_tol=1e-15)
            ):
                raise TranspilerError(
                    f"DD cannot time {node.op.name!r} in whole device ticks."
                )
        self.property_set[SCHEDULING_DURATIONS] = self._durations


class PadAlignedDynamicalDecoupling(PadDynamicalDecoupling):
    """Use plain delay where Qiskit cannot align the DD pulse sequence."""

    def _pad(
        self,
        dag: Any,
        qubit: Any,
        t_start: int,
        t_end: int,
        next_node: Any,
        prev_node: Any,
    ) -> None:
        if t_start % self._alignment or t_end % self._alignment:
            self._apply_scheduled_op(
                dag, t_start, Delay(t_end - t_start, dag._unit), qubit
            )
            return
        super()._pad(dag, qubit, t_start, t_end, next_node, prev_node)


def _padding_preserving_clbits(
    run: Callable[[DAGCircuit], DAGCircuit],
) -> Callable[[DAGCircuit], DAGCircuit]:
    @wraps(run)
    def pad(dag: DAGCircuit) -> DAGCircuit:
        registers = tuple(dag.cregs.values())
        reconstructed = list(dict.fromkeys(bit for reg in registers for bit in reg))
        if reconstructed == dag.clbits:
            return run(dag)

        name = "qbalance_padding"
        while name in dag.cregs or name in dag.qregs:
            name += "_"
        ordered = ClassicalRegister(name=name, bits=dag.clbits)
        # Stock padding rebuilds wires in register order. Add an alias first
        # so it reproduces every classical bit in its original memory slot.
        dag.remove_cregs(*registers)
        dag.add_creg(ordered)
        for register in registers:
            dag.add_creg(register)
        try:
            padded = run(dag)
        finally:
            dag.remove_cregs(ordered)
        if padded is not dag:
            padded.remove_cregs(ordered)
        return padded

    return pad


def preserve_padding_clbits(stage: Any) -> None:
    """Keep classical memory order across the generated stock padding passes."""
    controller = getattr(stage, "to_flow_controller", None)
    if not callable(controller):
        return
    tasks = [controller()]
    while tasks:
        task = tasks.pop()
        if isinstance(task, BaseController):
            tasks.extend(getattr(task, "tasks", ()))
        elif type(task) in (
            PadDelay,
            PadDynamicalDecoupling,
            PadAlignedDynamicalDecoupling,
        ) and ("run" not in vars(task)):
            task.run = _padding_preserving_clbits(task.run)
