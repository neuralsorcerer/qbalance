# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Mapping
from typing import Any

from qiskit.circuit.library import (
    CPhaseGate,
    CSdgGate,
    CSGate,
    CZGate,
    RXXGate,
    RYYGate,
    RZZGate,
    SwapGate,
    XXMinusYYGate,
    iSwapGate,
)
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.dagcircuit import DAGCircuit
from qiskit.transpiler import Target, TransformationPass

from qbalance.transpile._target_operations import target_alias_name_is_safe
from qbalance.transpile.noise_aware_layout import _gate_registration_supported
from qbalance.utils import _replace_control_flow_blocks

_SYMMETRIC_GATES = {
    "cp": CPhaseGate,
    "cs": CSGate,
    "csdg": CSdgGate,
    "cz": CZGate,
    "iswap": iSwapGate,
    "rxx": RXXGate,
    "ryy": RYYGate,
    "rzz": RZZGate,
    "swap": SwapGate,
    # Exchanging operands leaves the |00> and |11> states unchanged.
    "xx_minus_yy": XXMinusYYGate,
}


def is_symmetric_target_registration(name: str, operation: Any) -> bool:
    """Whether a registration can implement either logical operand order."""
    gate_class = _SYMMETRIC_GATES.get(getattr(operation, "name", ""))
    return (
        gate_class is not None
        and getattr(operation, "base_class", None) is gate_class
        and getattr(operation, "ctrl_state", 1) == 1
        and target_alias_name_is_safe(name, operation)
    )


class _OrientNativeSymmetricGates(TransformationPass):
    """Put symmetric native two-qubit gates in their registered order."""

    def __init__(self, target: Target, aliases: dict[str, list[str]]):
        super().__init__()
        self._target = target
        self._aliases = aliases
        self._names = tuple(aliases) + tuple(
            alias for registrations in aliases.values() for alias in registrations
        )

    def _orient(self, dag: DAGCircuit, physical: tuple[int, ...]) -> bool:
        changed = False
        for node in dag.named_nodes(*self._names):
            operation = node.op
            name = operation.name
            if name in self._aliases and (
                not node.is_standard_gate()
                or operation.base_class is not _SYMMETRIC_GATES[name]
                or getattr(operation, "ctrl_state", 1) != 1
            ):
                continue
            qubits = tuple(physical[dag.find_bit(bit).index] for bit in node.qargs)
            if _gate_registration_supported(self._target, name, operation, qubits):
                continue
            reverse = qubits[::-1]
            native_reverse = _gate_registration_supported(
                self._target, name, operation, reverse
            )
            # A retained alias must stay on its own registration. The support
            # check verifies its complete definition against the symmetric gate.
            names = self._aliases.get(name, ())
            # Keep the existing native SWAP preference for routed circuits.
            # For other gates, retain an already supported forward alias.
            if not (name == "swap" and native_reverse) and any(
                _gate_registration_supported(self._target, alias, operation, qubits)
                for alias in names
            ):
                continue
            if not native_reverse and not any(
                _gate_registration_supported(self._target, alias, operation, reverse)
                for alias in names
            ):
                continue

            # Reorder the same operation to retain its label and phase.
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
        names = dag.count_ops(recurse=True)
        if any(name in names for name in self._names):
            self._orient(dag, tuple(range(dag.num_qubits())))
        return dag


def native_symmetric_orientation_pass(
    target: Any, names: Mapping[str, list[str]]
) -> _OrientNativeSymmetricGates | None:
    """Build a placed pass for one-direction registrations of symmetric gates."""
    if not isinstance(target, Target):
        return None
    aliases = {}
    for intrinsic in _SYMMETRIC_GATES:
        registrations = {}
        for name in names.get(intrinsic, ()):
            operation = target.operation_from_name(name)
            if is_symmetric_target_registration(name, operation):
                registrations[name] = target[name]
        if any(
            None not in instructions
            and any(qubits[::-1] not in instructions for qubits in instructions)
            for instructions in registrations.values()
        ):
            aliases[intrinsic] = [name for name in registrations if name != intrinsic]
    return _OrientNativeSymmetricGates(target, aliases) if aliases else None
