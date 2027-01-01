# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Callable, Collection, Sequence
from functools import wraps
from math import ceil, isclose, isfinite, ulp
from typing import Any

from qiskit.circuit import (
    Barrier,
    ClassicalRegister,
    Delay,
    Gate,
    Measure,
    ParameterExpression,
    Reset,
)
from qiskit.dagcircuit import DAGCircuit, DAGInNode
from qiskit.passmanager import BaseController
from qiskit.transpiler import AnalysisPass, InstructionDurations, Target
from qiskit.transpiler.exceptions import TranspilerError
from qiskit.transpiler.passes import (
    ALAPScheduleAnalysis,
    ASAPScheduleAnalysis,
    PadDelay,
    PadDynamicalDecoupling,
    TimeUnitConversion,
)

from qbalance.transpile._target_aliases import (
    SelectTimedNativeGates,
    TargetGateNames,
    _uses_legacy_open_cx_registration,
)

SCHEDULING_DURATIONS = "qbalance_scheduling_durations"


def target_overrides_durations(target: Any) -> bool:
    """Return whether the target supplies its own effective duration table."""
    return (
        isinstance(target, Target)
        and getattr(target.durations, "__func__", None) is not Target.durations
    )


def has_conflicting_delay_registration(target: Any) -> bool:
    """Check whether the delay name denotes an operation other than idling."""
    if not isinstance(target, Target) or "delay" not in target.operation_names:
        return False
    operation = target.operation_from_name("delay")
    return not (
        isinstance(operation, Delay)
        or (isinstance(operation, type) and issubclass(operation, Delay))
    )


def prepare_global_target_durations(target: Any) -> InstructionDurations | None:
    """Populate stock Qiskit's duration cache for globally timed instructions."""
    if not isinstance(target, Target) or target_overrides_durations(target):
        return None
    cached = target._instruction_durations
    if cached is not None:
        return cached if cached.duration_by_name else None
    qargs = target.qargs
    if qargs is not None and None not in qargs:
        return None
    registrations = [(name, target[name]) for name in target.operation_names]
    if not any(
        getattr(properties.get(None), "duration", None) is not None
        for _, properties in registrations
    ):
        return None
    # Target.durations() calls list(None) for timed global registrations.
    # InstructionDurations accepts None directly and retains local precedence.
    # Use Target's own cache so its public mutators still invalidate the table.
    durations = InstructionDurations(
        [
            (name, wires, props.duration, "s")
            for name, properties in registrations
            for wires, props in properties.items()
            if props is not None and props.duration is not None
        ],
        dt=target.dt,
    )
    target._instruction_durations = durations
    return durations


def _recorded_scheduler_run(
    task: Any,
    scheduler: type[ALAPScheduleAnalysis] | type[ASAPScheduleAnalysis],
    calibration: TargetGateNames | None,
    dt: float | None,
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
    if uses_standard_timing:
        task.durations = with_target_tick_clock(task.durations, dt)
        for prerequisite in task.requires:
            if type(prerequisite) is TimeUnitConversion:
                _prepare_time_unit_conversion(prerequisite, dt)
        schedule_typed_operations(task)
        run = task.run
    if (
        uses_standard_timing
        and calibration is not None
        and calibration._target is not None
    ):
        # A prerequisite runs only for the scheduler whose branch executes.
        task.requires.insert(
            0,
            SelectTimedNativeGates(
                calibration._target, calibration._aliases, task.durations
            ),
        )

    @wraps(run)
    def record(dag: DAGCircuit) -> Any:
        durations = task.durations if uses_standard_timing else None
        if isinstance(durations, InstructionDurations):
            # Older stock schedulers reject even fully bound expressions.
            task.durations = BoundScheduleDurations(durations)
            try:
                result = run(dag)
            finally:
                task.durations = durations
        else:
            result = run(dag)
        task.property_set[SCHEDULING_DURATIONS] = durations
        return result

    return record


def record_preset_scheduling_durations(
    manager: Any, *, dt: float | None = None
) -> None:
    """Record the active preset schedule timings for validation and padding."""
    tasks = []
    schedulers = []
    calibration = None
    for name in ("pre_scheduling", "scheduling", "post_scheduling"):
        stage = getattr(manager, name, None)
        controller = getattr(stage, "to_flow_controller", None)
        if callable(controller):
            tasks.append(controller())
    while tasks:
        task = tasks.pop()
        if isinstance(task, BaseController):
            tasks.extend(getattr(task, "tasks", ()))
        elif type(task) is TimeUnitConversion:
            _prepare_time_unit_conversion(task, dt)
        elif type(task) is TargetGateNames and task._calibrate:
            calibration = task
        elif type(task) is PadDynamicalDecoupling and "_pre_runhook" not in vars(task):
            _pad_preset_dd_pulses(task)
        elif isinstance(
            task, (ALAPScheduleAnalysis, ASAPScheduleAnalysis)
        ) and not getattr(task, "_qbalance_records_durations", False):
            schedulers.append(task)
    for task in schedulers:
        scheduler = (
            ALAPScheduleAnalysis
            if isinstance(task, ALAPScheduleAnalysis)
            else ASAPScheduleAnalysis
        )
        task.run = _recorded_scheduler_run(task, scheduler, calibration, dt)
        task._qbalance_records_durations = True


class _SuppressionDurations(InstructionDurations):
    """Preserve provider timing lookups when adding target-backed durations."""

    def __init__(
        self, selected: InstructionDurations, target: InstructionDurations
    ) -> None:
        super().__init__(dt=selected.dt)
        self._selected = selected
        self._target = target

    def get(
        self, inst: Any, qubits: Any, unit: str = "dt", parameters: Any = None
    ) -> Any:
        options = {} if parameters is None else {"parameters": parameters}
        try:
            return self._selected.get(inst, qubits, unit=unit, **options)
        except TranspilerError:
            # A delay carries its own duration, and an explicit scheduler
            # row must not be replaced after an unsuccessful conversion.
            if isinstance(inst, Delay):
                raise
            name = getattr(inst, "name", inst)
            wires = (qubits,) if isinstance(qubits, int) else tuple(qubits)
            if (
                name in self._selected.duration_by_name
                or (name, wires) in self._selected.duration_by_name_qubits
                or (
                    parameters is not None
                    and (name, wires, tuple(parameters))
                    in self._selected.duration_by_name_qubits_params
                )
            ):
                raise
        if unit == "dt" and self._target.dt != self.dt:
            try:
                seconds = self._target.get(inst, qubits, unit="s", **options)
            except TranspilerError:
                if self._target.dt is not None:
                    raise
                return self._target.get(inst, qubits, unit=unit, **options)
            return self._convert_unit(seconds, "s", unit)
        return self._target.get(inst, qubits, unit=unit, **options)


class BoundScheduleDurations(InstructionDurations):
    """Resolve bound expressions returned by the effective duration table."""

    def __init__(
        self, durations: InstructionDurations, *, dt: float | None = None
    ) -> None:
        super().__init__(durations, dt=durations.dt if dt is None else dt)
        self._source = durations

    def get(
        self, inst: Any, qubits: Any, unit: str = "dt", parameters: Any = None
    ) -> Any:
        options = {} if parameters is None else {"parameters": parameters}
        try:
            duration = self._source.get(inst, qubits, unit=unit, **options)
        except TranspilerError:
            if (
                self._source.dt is not None
                or self.dt is None
                or unit not in {"s", "dt"}
            ):
                raise
            source_unit = "s" if unit == "dt" else "dt"
            duration = self._source.get(inst, qubits, unit=source_unit, **options)
            duration = self._convert_unit(duration, source_unit, unit)
        if isinstance(duration, ParameterExpression) and not duration.parameters:
            return duration.numeric()
        return duration


def with_target_tick_clock(durations: Any, dt: float | None) -> Any:
    """Supply the hardware clock when the effective table uses device ticks."""
    if (
        dt is not None
        and isfinite(dt)
        and dt > 0
        and isinstance(durations, InstructionDurations)
        and durations.dt is None
        and "dt" in _duration_units(durations)
    ):
        return BoundScheduleDurations(durations, dt=dt)
    return durations


def _parameter_duration_units(durations: InstructionDurations) -> set[str]:
    return {unit for _, unit in durations.duration_by_name_qubits_params.values()}


def _duration_units(durations: InstructionDurations) -> set[str]:
    units: set[str] = durations.units_used()
    return units | _parameter_duration_units(durations)


def _prepare_time_unit_conversion(task: Any, dt: float | None = None) -> None:
    task.inst_durations = with_target_tick_clock(task.inst_durations, dt)
    if (
        task.inst_durations.dt is not None
        or not _parameter_duration_units(task.inst_durations)
        or getattr(task, "_qbalance_includes_parameter_units", False)
    ):
        return
    unify: Callable[[set[str]], str] = task._unified

    def unify_duration_units(units: set[str]) -> str:
        # Stock TimeUnitConversion copies the input table and then inspects
        # its units_used(), which omits parameter-specific rows.
        return unify(units | _parameter_duration_units(task.inst_durations))

    task._unified = unify_duration_units
    task._qbalance_includes_parameter_units = True


def suppression_durations(
    selected: InstructionDurations, default: InstructionDurations
) -> InstructionDurations:
    """Use preset timings first, with fallback timings for inserted gates."""
    merged = (
        InstructionDurations(dt=selected.dt)
        if type(selected) is type(default) is InstructionDurations
        else _SuppressionDurations(selected, default)
    )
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
        return _calibrated_duration(
            node.op,
            qubits,
            durations,
            padding.property_set["time_unit"],
            lookup=_scheduler_duration_key(node.op),
        )

    padding.get_duration = get_duration


def dd_pulse_duration(
    durations: InstructionDurations, pulse: Gate, wire: int, unit: str
) -> Any:
    """Look up an inserted pulse using the scheduler's calibration precedence."""
    if not isinstance(durations, InstructionDurations):
        return durations.get(pulse.name, wire, unit=unit)
    return _calibrated_duration(pulse, wire, durations, unit, lookup=pulse.name)


def dd_pulse_calibration_wires(
    durations: InstructionDurations, names: Collection[str]
) -> set[int]:
    """Find wires with local timing rows for any pulse in the sequence."""
    return {
        key[1][0]
        for rows in (
            durations.duration_by_name_qubits,
            durations.duration_by_name_qubits_params,
        )
        for key in rows
        if key[0] in names and len(key[1]) == 1
    }


def dd_pulse_durations(
    durations: InstructionDurations,
    pulses: Sequence[Gate],
    qubits: Sequence[int] | None,
) -> InstructionDurations:
    """Snapshot the pulse lengths stock DD reads from its copied duration table."""
    if not isinstance(durations, InstructionDurations):
        return durations
    # The stock padder copies stored rows, which can differ from get() for a
    # provider table or contain bound expressions. Keep the original table for
    # scheduling existing operations.
    gates = {gate.name: gate for gate in pulses}
    if qubits is None:
        # An unknown legacy width can still use global timing on unlisted wires.
        wires: Sequence[int | None] = [
            None,
            *sorted(dd_pulse_calibration_wires(durations, gates)),
        ]
    else:
        wires = qubits
    rows = [
        (
            name,
            None if wire is None else (wire,),
            dd_pulse_duration(durations, gate, -1 if wire is None else wire, "dt"),
            "dt",
        )
        for wire in wires
        for name, gate in gates.items()
    ]
    return InstructionDurations(rows, dt=durations.dt)


def _pad_preset_dd_pulses(padding: Any) -> None:
    """Use the active scheduler's pulse calibrations in stock preset DD."""
    prepare = padding._pre_runhook

    @wraps(prepare)
    def pre_runhook(dag: DAGCircuit) -> None:
        selected = padding.property_set[SCHEDULING_DURATIONS]
        if selected is None or padding.property_set["time_unit"] != "dt":
            prepare(dag)
            return

        fallback = padding._durations
        durations = (
            suppression_durations(selected, fallback)
            if fallback is not None and selected is not fallback
            else selected
        )
        pulses = padding._dd_sequence
        lengths_by_qubit = {}
        rows: list[tuple[str, tuple[int], Any, str]] = []
        for wire, qubit in enumerate(dag.qubits):
            if (padding._qubits and wire not in padding._qubits) or (
                padding.target is not None
                and not all(
                    padding.target.instruction_supported(gate.name, qargs=(wire,))
                    for gate in pulses
                )
            ):
                continue
            lengths = [
                dd_pulse_duration(durations, gate, wire, "dt") for gate in pulses
            ]
            lengths_by_qubit[qubit] = lengths
            rows.extend(
                (gate.name, (wire,), length, "dt")
                for gate, length in zip(pulses, lengths, strict=True)
            )

        # Stock DD copies the table and looks up each pulse by name alone.
        # Install the exact per-position lengths afterwards so distinct angles
        # of the same gate can retain their individual calibrations.
        padding._durations = InstructionDurations(rows, dt=durations.dt)
        try:
            prepare(dag)
        finally:
            padding._durations = fallback
        padding._dd_sequence_lengths.update(lengths_by_qubit)
        if lengths_by_qubit:
            last_lengths = next(reversed(lengths_by_qubit.values()))
            for gate, length in zip(pulses, last_lengths, strict=True):
                gate.duration = length

    padding._pre_runhook = pre_runhook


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


def _numeric_duration(duration: Any) -> Any:
    return duration.numeric() if isinstance(duration, ParameterExpression) else duration


def _calibrated_duration(
    operation: Any,
    qubits: int | list[int],
    durations: InstructionDurations,
    unit: str,
    *,
    lookup: Any = None,
) -> Any:
    if isinstance(operation, Barrier):
        return 0
    lookup = operation if lookup is None else lookup
    name = getattr(lookup, "name", lookup)
    wires = (qubits,) if isinstance(qubits, int) else tuple(qubits)
    rows = durations.duration_by_name_qubits_params
    row = None
    parameters = ()
    if rows:
        parameters = tuple(
            (
                parameter.numeric()
                if isinstance(parameter, ParameterExpression)
                and not parameter.parameters
                else parameter
            )
            for parameter in getattr(operation, "params", ())
        )
        try:
            row = rows.get((name, wires, parameters))
        except TypeError:
            # Some gates carry arrays which cannot key a calibrated row.
            pass
    if name == "barrier":
        # Qiskit's lookup returns zero for this name before inspecting any row.
        if row is None:
            row = durations.duration_by_name_qubits.get(
                (name, wires), durations.duration_by_name.get(name)
            )
        if row is None:
            raise TranspilerError(
                f"Duration of {name} on qubits {qubits} is not found."
            )
        value, from_unit = row
        duration = durations._convert_unit(value, from_unit, unit)
    elif row is not None:
        duration = durations.get(lookup, qubits, unit=unit, parameters=parameters)
    else:
        duration = durations.get(lookup, qubits, unit=unit)
    if isinstance(duration, ParameterExpression) and duration.parameters:
        raise TranspilerError(
            f"Parameterized duration ({duration}) of {name} on qubits {qubits} is not bounded."
        )
    return _numeric_duration(duration)


def schedule_typed_operations(scheduler: Any) -> None:
    """Use operation types and the unit selected by time conversion."""
    original_duration = getattr(scheduler, "_get_node_duration", None)
    if not callable(original_duration):
        return
    for prerequisite in scheduler.requires:
        if type(prerequisite) is TimeUnitConversion:
            _prepare_time_unit_conversion(prerequisite)

    def get_duration(node: Any, dag: DAGCircuit) -> Any:
        operation = node.op
        unit = scheduler.property_set["time_unit"]
        # TimeUnitConversion can select ticks even without a tick-to-seconds
        # factor. Stock scheduling would ask for seconds in that case.
        ticks_without_clock = unit == "dt" and scheduler.durations.dt is None
        if not isinstance(operation, Delay) and (
            ticks_without_clock
            or isinstance(operation, Barrier)
            or node.name in {"barrier", "delay"}
            or scheduler.durations.duration_by_name_qubits_params
        ):
            qubits = [dag.find_bit(bit).index for bit in node.qargs]
            duration = _calibrated_duration(
                operation,
                qubits,
                scheduler.durations,
                unit,
                lookup=_scheduler_duration_key(operation),
            )
            if duration is None:
                raise TranspilerError(
                    f"Duration of {node.name} on qubits {qubits} is not found."
                )
            return duration
        return original_duration(node, dag)

    scheduler._get_node_duration = get_duration
    from qbalance._named_instructions import native_base_of_named_instruction

    run = scheduler.run
    stock_run = getattr(run, "__func__", None)
    if stock_run not in (ASAPScheduleAnalysis.run, ALAPScheduleAnalysis.run):
        return
    if "Measure" in getattr(getattr(stock_run, "__code__", None), "co_names", ()):
        # Stock Python schedulers already recognize Measure subclasses.
        return

    @wraps(run)
    def schedule(dag: DAGCircuit) -> Any:
        if any(
            native_base_of_named_instruction(node.op) is Measure
            for node in dag.op_nodes()
        ):
            _schedule_named_readout(
                scheduler, dag, reverse=stock_run is ALAPScheduleAnalysis.run
            )
            return None
        return run(dag)

    scheduler.run = schedule


def _operation_duration(
    operation: Any,
    qubits: list[int],
    durations: Any,
    unit: str = "dt",
    *,
    lookup: Any = None,
) -> int | float:
    duration = _calibrated_duration(operation, qubits, durations, unit, lookup=lookup)
    return int(duration) if unit == "dt" else float(duration)


def _scheduler_duration_key(operation: Any) -> Any:
    # Ordinary gates use the emitted name. Directives need their type to
    # distinguish them from calibrated gates with the same name.
    if isinstance(operation, (Barrier, Delay)) or operation.name == "barrier":
        return operation
    return operation.name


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


def _schedule_named_readout(scheduler: Any, dag: DAGCircuit, *, reverse: bool) -> None:
    """Schedule unpacked measurements with the same classical dependencies as native readout."""
    if scheduler.property_set["time_unit"] == "stretch":
        raise TranspilerError(
            "Scheduling cannot run on circuits with stretch durations."
        )
    latency = scheduler.property_set.get("clbit_write_latency", 0)
    nodes = list(dag.topological_op_nodes())
    available: dict[Any, int | float] = {}
    starts: dict[Any, int | float] = {}
    for node in reversed(nodes) if reverse else nodes:
        start = _earliest_start(
            node.op, node.qargs, node.cargs, available, 0 if reverse else latency
        )
        end = start + scheduler._get_node_duration(node, dag)
        for qubit in node.qargs:
            available[qubit] = end
        if isinstance(node.op, Measure):
            for clbit in node.cargs:
                available[clbit] = end - (latency if reverse else 0)
        starts[node] = end if reverse else start
    if reverse:
        duration = max(available.values(), default=0)
        starts = {node: duration - end for node, end in starts.items()}
    scheduler.property_set["node_start_time"] = starts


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
    recorded_durations = durations is not None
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
        timed_operation = operation
        if _uses_legacy_open_cx_registration(target, operation, qubits):
            timed_operation = "cx"
        elif recorded_durations:
            timed_operation = _scheduler_duration_key(operation)
        try:
            end = start + _operation_duration(
                operation, list(qubits), durations, unit, lookup=timed_operation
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
            end = start + _operation_duration(
                operation,
                qubits,
                self._durations,
                unit,
                lookup=_scheduler_duration_key(operation),
            )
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
    """Pad the aligned interior of an idle window with a complete DD sequence."""

    def _pad(
        self,
        dag: Any,
        qubit: Any,
        t_start: int,
        t_end: int,
        next_node: Any,
        prev_node: Any,
    ) -> None:
        aligned_start = t_start + (-t_start % self._alignment)
        aligned_end = t_end - (t_end % self._alignment)
        if (aligned_start, aligned_end) == (t_start, t_end):
            super()._pad(dag, qubit, t_start, t_end, next_node, prev_node)
            return

        lengths = self._dd_sequence_lengths.get(qubit)
        reset_window = self._skip_reset_qubits and (
            isinstance(prev_node, DAGInNode) or isinstance(prev_node.op, Reset)
        )
        if not lengths or reset_window or aligned_end - aligned_start <= sum(lengths):
            self._apply_scheduled_op(
                dag, t_start, Delay(t_end - t_start, dag._unit), qubit
            )
            return

        if aligned_start > t_start:
            self._apply_scheduled_op(
                dag, t_start, Delay(aligned_start - t_start, dag._unit), qubit
            )
        super()._pad(dag, qubit, aligned_start, aligned_end, next_node, prev_node)
        if aligned_end < t_end:
            self._apply_scheduled_op(
                dag, aligned_end, Delay(t_end - aligned_end, dag._unit), qubit
            )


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


def _pad_scheduled_durations(
    padding: Any, global_durations: InstructionDurations | None
) -> None:
    """Pad stock schedules with the known scheduler timings and global rows."""
    original_duration = padding.get_duration

    def get_duration(node: Any, dag: DAGCircuit) -> Any:
        operation = node.op
        if isinstance(operation, Barrier):
            return 0
        if isinstance(operation, Delay):
            return original_duration(node, dag)
        scheduled = padding.property_set[SCHEDULING_DURATIONS]
        if node.name in {"barrier", "delay"}:
            durations = scheduled
            if durations is None:
                durations = (
                    padding.durations
                    if padding.target is None
                    else padding.target.durations()
                )
            indices = [dag.find_bit(bit).index for bit in node.qargs]
            return _calibrated_duration(
                operation,
                indices,
                durations,
                padding.property_set["time_unit"],
                lookup=_scheduler_duration_key(operation),
            )
        use_scheduler = scheduled is not None
        use_global = (
            global_durations is not None
            and node.name in global_durations.duration_by_name
        )
        if not (use_scheduler or use_global):
            return original_duration(node, dag)
        qubits = tuple(dag.find_bit(bit).index for bit in node.qargs)
        if (
            not use_scheduler
            and getattr(padding.target[node.name].get(qubits), "duration", None)
            is not None
        ):
            return original_duration(node, dag)
        # Stock analysis uses the emitted name and the selected schedule unit.
        table = global_durations if scheduled is None else scheduled
        assert table is not None
        return _calibrated_duration(
            operation,
            list(qubits),
            table,
            padding.property_set["time_unit"],
            lookup=node.name,
        )

    padding.get_duration = get_duration


def prepare_stock_padding(stage: Any) -> None:
    """Keep classical memory order and selected timings in stock padding."""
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
            if has_conflicting_delay_registration(task.target):
                # Stock padding checks the name alone. Keep the schedule's
                # idle gaps without emitting a different operation on them.
                task._pad = lambda *args, **kwargs: None
            if "get_duration" not in vars(task):
                durations = prepare_global_target_durations(task.target)
                _pad_scheduled_durations(task, durations)
