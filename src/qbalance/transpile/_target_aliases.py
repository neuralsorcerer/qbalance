# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from typing import Any

from qiskit.circuit import ControlFlowOp, Gate
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.transpiler import TransformationPass

from qbalance.transpile.noise_aware_layout import _target_gate_alias


class _TargetNamedGate(Gate):
    """A gate carrying its target name while Qiskit looks up its calibration."""

    def __init__(self, name: str, original: Any) -> None:
        super().__init__(
            name, original.num_qubits, original.params, label=original.label
        )
        self.original = original


class TargetGateNames(TransformationPass):
    """Apply or restore gate aliases in a circuit laid out on physical wires."""

    def __init__(self, target: Any = None, aliases: dict[str, list[str]] | None = None):
        super().__init__()
        self._target = target
        self._aliases = aliases or {}

    def _named_gate(self, operation: Gate, qubits: tuple[int, ...]) -> Any:
        if self._target is None:
            if isinstance(operation, _TargetNamedGate):
                return operation.original
        else:
            name = _target_gate_alias(
                self._target, operation, qubits, self._aliases.get(operation.name, [])
            )
            if name is not None:
                return _TargetNamedGate(name, operation)
        return operation

    def _rewrite(self, dag: Any, physical: tuple[int, ...]) -> bool:
        changed = False
        for node in dag.op_nodes():
            operation = node.op
            qubits = tuple(physical[dag.find_bit(bit).index] for bit in node.qargs)
            if isinstance(operation, Gate):
                replacement = self._named_gate(operation, qubits)
            elif isinstance(operation, ControlFlowOp):
                blocks = []
                for block in operation.blocks:
                    child = circuit_to_dag(block)
                    blocks.append(
                        dag_to_circuit(child) if self._rewrite(child, qubits) else block
                    )
                replacement = (
                    operation.replace_blocks(blocks)
                    if any(
                        old is not new
                        for old, new in zip(operation.blocks, blocks, strict=True)
                    )
                    else operation
                )
            else:
                continue
            if replacement is not operation:
                # Earlier Qiskit releases include the operation in schedule keys.
                starts = self.property_set["node_start_time"]
                start = (
                    starts.pop(node) if starts is not None and node in starts else None
                )
                renamed = dag.substitute_node(node, replacement, inplace=True)
                if start is not None:
                    starts[renamed] = start
                changed = True
        return changed

    def run(self, dag: Any) -> Any:
        self._rewrite(dag, tuple(range(dag.num_qubits())))
        return dag
