# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from typing import Any

from qiskit.circuit.library import SwapGate
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.dagcircuit import DAGCircuit
from qiskit.transpiler import Target, TransformationPass

from qbalance.transpile._target_operations import target_alias_name_is_safe
from qbalance.transpile.noise_aware_layout import (
    _gate_registration_supported,
    _registered_gate_names,
    _target_gate_alias,
)
from qbalance.utils import _replace_control_flow_blocks


class _OrientNativeSwaps(TransformationPass):
    """Put native SWAP operands in the target's registered order."""

    def __init__(self, target: Target, aliases: list[str]):
        super().__init__()
        self._target = target
        self._aliases = aliases

    def _orient(self, dag: DAGCircuit, physical: tuple[int, ...]) -> bool:
        changed = False
        for node in dag.named_nodes("swap"):
            if not node.is_standard_gate():
                continue
            operation = node.op
            qubits = tuple(physical[dag.find_bit(bit).index] for bit in node.qargs)
            if _gate_registration_supported(self._target, "swap", operation, qubits):
                continue
            reverse = qubits[::-1]
            # Preserve native dispatch when its reverse order is registered.
            # Otherwise an exact forward alias already has the right order.
            if not _gate_registration_supported(
                self._target, "swap", operation, reverse
            ):
                if (
                    _target_gate_alias(self._target, operation, qubits, self._aliases)
                    is not None
                    or _target_gate_alias(
                        self._target, operation, reverse, self._aliases
                    )
                    is None
                ):
                    continue

            # SWAP is symmetric. Reorder the same instruction so its label,
            # duration registration, and phase are retained.
            replacement = DAGCircuit()
            replacement.add_qubits(node.qargs)
            replacement.apply_operation_back(operation, node.qargs[::-1])
            dag.substitute_node_with_dag(node, replacement)
            changed = True

        for node in dag.control_flow_op_nodes():
            operation = node.op
            if not type(operation).__module__.startswith(
                "qiskit.circuit.controlflow."
            ) or "replace_blocks" in vars(operation):
                continue
            qubits = tuple(physical[dag.find_bit(bit).index] for bit in node.qargs)
            original_blocks = operation.blocks
            blocks = []
            for block in original_blocks:
                child = circuit_to_dag(block, copy_operations=False)
                blocks.append(
                    dag_to_circuit(child, copy_operations=False)
                    if self._orient(child, qubits)
                    else block
                )
            if any(
                old is not new for old, new in zip(original_blocks, blocks, strict=True)
            ):
                dag.substitute_node(
                    node, _replace_control_flow_blocks(operation, blocks)
                )
                changed = True
        return changed

    def run(self, dag: DAGCircuit) -> DAGCircuit:
        if dag.count_ops(recurse=True).get("swap"):
            self._orient(dag, tuple(range(dag.num_qubits())))
        return dag


def native_swap_orientation_pass(
    target: Any, names: list[str] | None = None
) -> _OrientNativeSwaps | None:
    """Build the placed pass for asymmetric native SWAP registrations."""
    if not isinstance(target, Target):
        return None
    if names is None:
        names = _registered_gate_names(target).get("swap", [])
    swap = SwapGate()
    registrations = {
        name: target[name]
        for name in names
        if target_alias_name_is_safe(name, swap)
        and _gate_registration_supported(target, name, swap, None)
    }
    if "swap" in registrations and None in registrations["swap"]:
        return None
    if not any(
        None not in instructions
        and any(qubits[::-1] not in instructions for qubits in instructions)
        for instructions in registrations.values()
    ):
        return None
    return _OrientNativeSwaps(
        target, [name for name in registrations if name != "swap"]
    )
