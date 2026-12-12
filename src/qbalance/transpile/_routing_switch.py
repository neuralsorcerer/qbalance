# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Callable
from copy import copy
from functools import cache, partial, wraps
from typing import Any

from qiskit import QuantumCircuit
from qiskit.circuit import SwitchCaseOp
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.dagcircuit import DAGCircuit, DAGOpNode
from qiskit.passmanager import BaseController
from qiskit.transpiler import CouplingMap
from qiskit.transpiler.exceptions import TranspilerError
from qiskit.transpiler.passes import FilterOpNodes, SabreSwap
from qiskit.transpiler.passes.utils.control_flow import trivial_recurse
from qiskit.transpiler.preset_passmanagers.common import generate_routing_passmanager

from qbalance.utils import _replace_control_flow_blocks


@cache
def _sabre_drops_switch_labels() -> bool:
    circuit = QuantumCircuit(3, 1)
    circuit.cx(0, 2)
    body = QuantumCircuit(1, 1)
    body.x(0)
    switch = SwitchCaseOp(circuit.clbits[0], [(0, body)], label="switch")
    circuit.append(switch, [2], [0])
    try:
        routed = SabreSwap(CouplingMap.from_line(3), seed=0, trials=1).run(
            circuit_to_dag(circuit)
        )
    except (TypeError, TranspilerError):
        return False
    return any(node.op.label != switch.label for node in routed.op_nodes(SwitchCaseOp))


def _prepare_sabre_switches(
    dag: DAGCircuit,
    *,
    callbacks: list[tuple[SwitchCaseOp, Callable[..., Any]]] | None = None,
) -> bool:
    changed = False
    for node in dag.control_flow_op_nodes():
        operation = node.op
        if not type(operation).__module__.startswith(
            "qiskit.circuit.controlflow."
        ) or "replace_blocks" in vars(operation):
            continue
        original_blocks = operation.blocks
        blocks = []
        for block in original_blocks:
            child = circuit_to_dag(block)
            blocks.append(
                dag_to_circuit(child, copy_operations=False)
                if _prepare_sabre_switches(child, callbacks=callbacks)
                else block
            )
        preserve = type(operation) is SwitchCaseOp and operation.label is not None
        if not preserve and all(
            old is new for old, new in zip(original_blocks, blocks, strict=True)
        ):
            continue
        replacement = _replace_control_flow_blocks(operation, blocks)
        if preserve:
            # The stock pass calls replace_blocks on the exact source node.
            # Only this copy carries the callback returning the labeled switch.
            callback = partial(_replace_control_flow_blocks, operation)
            replacement.replace_blocks = callback
            if callbacks is not None:
                callbacks.append((replacement, callback))
        dag.substitute_node(node, replacement)
        changed = True
    return changed


def _sabre_with_switch_labels(
    run: Callable[[DAGCircuit], DAGCircuit],
) -> Callable[[DAGCircuit], DAGCircuit]:
    @wraps(run)
    def route(dag: DAGCircuit) -> DAGCircuit:
        if not dag.control_flow_op_nodes():
            return run(dag)
        prepared = copy(dag)
        return run(prepared if _prepare_sabre_switches(prepared) else dag)

    return route


def _filter_with_switch_labels(
    task: FilterOpNodes, leaf: Callable[[FilterOpNodes, DAGCircuit], DAGCircuit]
) -> Callable[[DAGCircuit], DAGCircuit]:
    @wraps(task.run)
    def filter_dag(dag: DAGCircuit) -> DAGCircuit:
        pending: dict[DAGOpNode, tuple[SwitchCaseOp, list[QuantumCircuit]]] = {}
        for node in dag.control_flow_op_nodes():
            operation = node.op
            blocks = [
                dag_to_circuit(filter_dag(circuit_to_dag(block)), copy_operations=False)
                for block in operation.blocks
            ]
            replacement = operation.replace_blocks(blocks)
            updated = dag.substitute_node(node, replacement)
            if type(operation) is SwitchCaseOp and operation.label != replacement.label:
                pending[updated] = (operation, blocks)

        # The stock predicate sees the same labels as before. In particular,
        # a user switch can have the label reserved for routing's barriers.
        filtered = leaf(task, dag)
        if pending:
            for node in filtered.control_flow_op_nodes():
                if (original := pending.get(node)) is not None:
                    filtered.substitute_node(
                        node, _replace_control_flow_blocks(*original)
                    )
        return filtered

    return filter_dag


def preserve_routing_switch_labels(routing: Any) -> None:
    """Keep switch labels across stock Sabre and the generated routing cleanup."""
    stock_run = FilterOpNodes.run
    leaf = getattr(stock_run, "__wrapped__", None)
    if leaf is not None and (
        getattr(stock_run, "__code__", None) is not trivial_recurse(leaf).__code__
    ):
        leaf = None

    # Only the preset generator's predicate is known to inspect the node's
    # own label. A provider's filter can inspect the rebuilt child circuits.
    builtin_codes = generate_routing_passmanager.__code__.co_consts
    tasks = [routing.to_flow_controller()]
    while tasks:
        task = tasks.pop()
        if type(task) is FilterOpNodes and leaf is not None and "run" not in vars(task):
            predicate_code = getattr(task.predicate, "__code__", None)
            if (
                predicate_code is not None
                and predicate_code.co_name == "filter_fn"
                and any(predicate_code is code for code in builtin_codes)
            ):
                task.run = _filter_with_switch_labels(task, leaf)
        elif (
            type(task) is SabreSwap
            and "run" not in vars(task)
            and not getattr(task, "fake_run", False)
            and getattr(task.run, "__func__", None) is SabreSwap.run
            and _sabre_drops_switch_labels()
        ):
            task.run = _sabre_with_switch_labels(task.run)
        elif isinstance(task, BaseController):
            tasks.extend(getattr(task, "tasks", ()))
