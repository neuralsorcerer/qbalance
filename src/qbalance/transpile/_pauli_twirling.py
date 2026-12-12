# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Expose the matrices of retained target aliases to Qiskit's Pauli twirler."""

from typing import Any

from qiskit import QuantumCircuit
from qiskit.circuit import ControlFlowOp, Gate
from qiskit.circuit.library import CXGate, CZGate, ECRGate, iSwapGate
from qiskit.transpiler import Target

from qbalance.errors import QBalanceError
from qbalance.transpile._target_operations import target_alias_source
from qbalance.transpile.noise_aware_layout import _gate_registration_supported

_DEFAULT_GATES = {
    gate.name: gate for gate in (CXGate(), ECRGate(), CZGate(), iSwapGate())
}


class _TwirlAlias(Gate):
    """Supply a matrix to the twirler without replacing the circuit's gate."""

    def __init__(self, name: str, gate: Gate):
        super().__init__(name, 2, [])
        self._matrix = gate.to_matrix()

    def to_matrix(self) -> Any:
        return self._matrix


def _default_gate(operation: Any) -> Any:
    gate = _DEFAULT_GATES.get(getattr(operation, "name", None))
    if gate is None or type(operation) not in (type(gate), gate.base_class):
        return None
    if getattr(operation, "ctrl_state", None) != getattr(gate, "ctrl_state", None):
        return None
    return gate


def twirling_gates_for_aliases(circuit: Any, target: Any) -> list[str | Gate] | None:
    """Extend Qiskit's defaults with exact aliases on their physical wires."""
    if not isinstance(circuit, QuantumCircuit) or not isinstance(target, Target):
        return None

    registrations = {}
    for name in target.operation_names:
        registered = target.operation_from_name(name)
        if _default_gate(registered) is not None and name != registered.name:
            registrations[name] = registered
    if not registrations:
        return None

    aliases: dict[str, Gate] = {}
    incompatible: set[str] = set()
    pending = [(circuit, tuple(range(circuit.num_qubits)))]
    while pending:
        block, physical = pending.pop()
        for entry in block.data:
            operation = entry.operation
            name = operation.name
            control_flow = isinstance(operation, ControlFlowOp)
            if not control_flow and name not in registrations:
                continue
            qubits = tuple(physical[block.find_bit(bit).index] for bit in entry.qubits)
            if control_flow:
                pending.extend((child, qubits) for child in reversed(operation.blocks))
            registered = registrations.get(name)
            if registered is None:
                continue
            source = target_alias_source(operation, name, registered)
            gate = _default_gate(source)
            if gate is None or not _gate_registration_supported(
                target, name, source, qubits
            ):
                incompatible.add(name)
            else:
                aliases[name] = gate

    conflicts = aliases.keys() & incompatible
    if conflicts:
        # Qiskit matches custom twirling matrices by name. The wrong matrix
        # would change the unitary at an incompatible occurrence.
        raise QBalanceError(
            f"Pauli twirling found conflicting uses of aliases {sorted(conflicts)}"
        )
    if not aliases:
        return None
    return [
        *_DEFAULT_GATES,
        *(_TwirlAlias(name, gate) for name, gate in aliases.items()),
    ]
