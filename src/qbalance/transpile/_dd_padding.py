# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Callable, Sequence
from functools import wraps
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
from qiskit.transpiler import AnalysisPass
from qiskit.transpiler.exceptions import TranspilerError
from qiskit.transpiler.passes import PadDelay, PadDynamicalDecoupling

from qbalance.transpile._target_aliases import _uses_legacy_open_cx_registration


def _alignment(operation: Any, pulse: int, acquisition: int) -> int:
    if isinstance(operation, (Measure, Reset)):
        return acquisition
    if isinstance(operation, Gate):
        return pulse
    return 1


def _duration_in_ticks(operation: Any, qubits: list[int], durations: Any) -> int:
    duration = durations.get(operation, qubits)
    if isinstance(duration, ParameterExpression):
        duration = duration.numeric()
    return int(duration)


def _earliest_start(
    operation: Any,
    qubits: Sequence[Any],
    clbits: Sequence[Any],
    available: dict[Any, int],
    clbit_write_latency: int,
) -> int:
    latency = clbit_write_latency if isinstance(operation, Measure) else 0
    return max(
        max((available.get(bit, 0) for bit in qubits), default=0),
        max((available.get(bit, 0) - latency for bit in clbits), default=0),
    )


def schedule_requires_repair(
    circuit: Any, target: Any, starts: Sequence[int], clbit_write_latency: int
) -> bool:
    """Check a preset schedule against known physical timing constraints."""
    pulse = getattr(target, "pulse_alignment", 1)
    acquisition = getattr(target, "acquire_alignment", 1)
    if getattr(circuit, "_unit", None) != "dt":
        return False

    durations = target.durations()
    available: dict[Any, int] = {}
    for entry, start in zip(circuit.data, starts, strict=True):
        if not entry.qubits and not entry.clbits:
            continue
        operation = entry.operation
        if start % _alignment(operation, pulse, acquisition) or start < _earliest_start(
            operation, entry.qubits, entry.clbits, available, clbit_write_latency
        ):
            return True
        qubits = tuple(circuit.find_bit(bit).index for bit in entry.qubits)
        timed_operation = (
            "cx"
            if _uses_legacy_open_cx_registration(target, operation, qubits)
            else operation
        )
        try:
            end = start + _duration_in_ticks(timed_operation, list(qubits), durations)
        except TranspilerError:
            # A backend scheduling plugin may know durations absent from its Target.
            continue
        for bit in entry.qubits + entry.clbits:
            available[bit] = end
    return False


class RepairScheduledOverlaps(AnalysisPass):
    """Propagate shifted start times to successors that now overlap."""

    def __init__(self, target: Any) -> None:
        super().__init__()
        self._durations = target.durations()
        self._pulse_alignment = target.pulse_alignment
        self._acquire_alignment = target.acquire_alignment

    def run(self, dag: Any) -> None:
        if self.property_set["time_unit"] != "dt":
            return

        starts = self.property_set["node_start_time"]
        clbit_latency = self.property_set.get("clbit_write_latency", 0)
        available: dict[Any, int] = {}
        for node in dag.topological_op_nodes():
            operation = node.op
            earliest = _earliest_start(
                operation, node.qargs, node.cargs, available, clbit_latency
            )
            start = starts[node]
            if start < earliest:
                alignment = _alignment(
                    operation, self._pulse_alignment, self._acquire_alignment
                )
                start = earliest + (-earliest % alignment)
                starts[node] = start

            qubits = [dag.find_bit(bit).index for bit in node.qargs]
            end = start + _duration_in_ticks(operation, qubits, self._durations)
            for bit in node.qargs + node.cargs:
                available[bit] = end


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
