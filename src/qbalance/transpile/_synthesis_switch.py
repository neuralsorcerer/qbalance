# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Callable
from copy import copy
from functools import cache, wraps
from typing import Any, Literal

from qiskit import QuantumCircuit
from qiskit.circuit import EquivalenceLibrary, SwitchCaseOp
from qiskit.circuit.library import CXGate, SwapGate, XGate
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.dagcircuit import DAGCircuit
from qiskit.passmanager import BaseController
from qiskit.transpiler import PassManager, StagedPassManager, Target
from qiskit.transpiler.exceptions import TranspilerError
from qiskit.transpiler.passes import BasisTranslator, HighLevelSynthesis

from qbalance.transpile._routing_switch import _prepare_sabre_switches
from qbalance.utils import _replace_control_flow_blocks


@cache
def _drops_switch_labels(pass_kind: Literal["basis", "hls"]) -> bool:
    target = Target(num_qubits=2)
    target.add_instruction(CXGate(), {(0, 1): None, (1, 0): None})
    target.add_instruction(XGate(), {(0,): None, (1,): None})
    target.add_instruction(SwitchCaseOp, name="switch_case")
    circuit = QuantumCircuit(2, 1)
    circuit.swap(0, 1)
    body = QuantumCircuit(1, 1)
    body.x(0)
    switch = SwitchCaseOp(circuit.clbits[0], [(0, body)], label="switch")
    circuit.append(switch, [1], [0])
    try:
        if pass_kind == "hls":
            task = HighLevelSynthesis(target=target, use_qubit_indices=True)
        else:
            library = EquivalenceLibrary()
            swap = SwapGate()
            library.add_equivalence(swap, swap.definition)
            task = BasisTranslator(library, None, target=target)
        synthesized = task.run(circuit_to_dag(circuit))
    except (TypeError, TranspilerError):
        return False
    return any(
        node.op.label != switch.label for node in synthesized.op_nodes(SwitchCaseOp)
    )


def _restore_hls_switch_labels(dag: DAGCircuit) -> bool:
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
            # Older HLS keeps the source label in packed data. Copying
            # Python operations here would discard that label.
            child = circuit_to_dag(block, copy_operations=False)
            blocks.append(
                dag_to_circuit(child, copy_operations=False)
                if _restore_hls_switch_labels(child)
                else block
            )
        label = node.label
        restore_label = (
            type(operation) is SwitchCaseOp
            and label is not None
            and operation.label is None
        )
        if restore_label or any(
            old is not new for old, new in zip(original_blocks, blocks, strict=True)
        ):
            replacement = _replace_control_flow_blocks(operation, blocks)
            if restore_label:
                replacement.label = label
            dag.substitute_node(node, replacement)
            changed = True
    return changed


def _hls_with_switch_labels(
    run: Callable[[DAGCircuit], DAGCircuit],
) -> Callable[[DAGCircuit], DAGCircuit]:
    @wraps(run)
    def synthesize(dag: DAGCircuit) -> DAGCircuit:
        result = run(dag)
        if result is not dag:
            _restore_hls_switch_labels(result)
        return result

    return synthesize


def _basis_with_switch_labels(
    run: Callable[[DAGCircuit], DAGCircuit],
) -> Callable[[DAGCircuit], DAGCircuit]:
    if not _drops_switch_labels("basis"):
        return run

    @wraps(run)
    def translate(dag: DAGCircuit) -> DAGCircuit:
        if not dag.control_flow_op_nodes():
            return run(dag)
        prepared = copy(dag)
        callbacks: list[tuple[SwitchCaseOp, Callable[..., Any]]] = []
        if not _prepare_sabre_switches(prepared, callbacks=callbacks):
            return run(dag)
        try:
            result = run(prepared)
            return dag if result is prepared else result
        finally:
            # A translated DAG can retain the same Python operations from
            # unchanged blocks. Delete only this run's temporary callbacks.
            for operation, callback in callbacks:
                if vars(operation).get("replace_blocks") is callback:
                    del operation.replace_blocks

    return translate


def preserve_synthesis_switch_labels(manager: PassManager) -> None:
    """Preserve switch labels and physical operands in stock translation."""
    from qbalance.transpile._basis_translation import (
        _basis_with_nested_swap_repair,
        _basis_with_sparse_block_recovery,
        _basis_with_sx_alias_recovery,
        preserve_timed_global_basis,
    )

    stages = (
        (manager.translation, manager.optimization)
        if isinstance(manager, StagedPassManager)
        else (manager,)
    )
    tasks = [stage.to_flow_controller() for stage in stages if stage is not None]
    while tasks:
        task = tasks.pop()
        if isinstance(task, BaseController):
            tasks.extend(getattr(task, "tasks", ()))
        elif type(task) is HighLevelSynthesis and "run" not in vars(task):
            if (
                getattr(task.run, "__func__", None) is HighLevelSynthesis.run
                and task.data.use_physical_indices
                and _drops_switch_labels("hls")
            ):
                task.run = _hls_with_switch_labels(task.run)
        elif type(task) is BasisTranslator and "run" not in vars(task):
            run = task.run
            if getattr(run, "__func__", None) is BasisTranslator.run:
                preserve_timed_global_basis(task)
                wrapped = _basis_with_nested_swap_repair(
                    task,
                    _basis_with_sparse_block_recovery(
                        task,
                        _basis_with_sx_alias_recovery(
                            task, _basis_with_switch_labels(run)
                        ),
                    ),
                )
                if wrapped is not run:
                    task.run = wrapped
