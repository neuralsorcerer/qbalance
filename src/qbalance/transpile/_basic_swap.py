# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Callable
from functools import cache, wraps
from typing import Any

from qiskit import QuantumCircuit
from qiskit.converters import circuit_to_dag
from qiskit.dagcircuit import DAGCircuit
from qiskit.passmanager import BaseController
from qiskit.transpiler.passes import BasicSwap


@cache
def _serial_layers_copy_global_phase() -> bool:
    circuit = QuantumCircuit(1, global_phase=1.0)
    circuit.x(0)
    layer = next(iter(circuit_to_dag(circuit).serial_layers()))
    return bool(layer["graph"].global_phase)


def _preserve_input_phase(
    run: Callable[[DAGCircuit], DAGCircuit],
) -> Callable[[DAGCircuit], DAGCircuit]:
    @wraps(run)
    def route(dag: DAGCircuit) -> DAGCircuit:
        phase = dag.global_phase
        routed = run(dag)
        # BasicSwap inserts phase-free swaps. Older serial layers each carry
        # a copy of the input phase, which composition accidentally adds.
        routed.global_phase = phase
        return routed

    return route


def preserve_basic_swap_phase(routing: Any) -> None:
    """Repair stock BasicSwap tasks in this generated routing stage only."""
    tasks = [routing.to_flow_controller()]
    while tasks:
        task = tasks.pop()
        if (
            type(task) is BasicSwap
            and not task.fake_run
            and "run" not in vars(task)
            and _serial_layers_copy_global_phase()
        ):
            task.run = _preserve_input_phase(task.run)
        elif isinstance(task, BaseController):
            tasks.extend(getattr(task, "tasks", ()))
