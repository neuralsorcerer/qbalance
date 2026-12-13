# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from types import SimpleNamespace

import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import ForLoopOp, Parameter
from qiskit.circuit.library import (
    CXGate,
    CZGate,
    ECRGate,
    IGate,
    UGate,
    XGate,
    YGate,
    ZGate,
    iSwapGate,
)
from qiskit.quantum_info import Operator
from qiskit.transpiler import Target

from qbalance.errors import QBalanceError
from qbalance.strategies import StrategySpec
from qbalance.transpile._target_operations import make_target_alias_gate
from qbalance.transpile.pipeline import compile_ensemble
from qbalance.transpile.suppression import apply_pauli_twirling

_PHYSICAL_PAIR = (2, 1)
_ALIAS = "native_entangler"


def _target(gate, *, conflicting_name=True):
    target = Target(num_qubits=3)
    for pauli in (IGate(), XGate(), YGate(), ZGate()):
        target.add_instruction(pauli, {(qubit,): None for qubit in _PHYSICAL_PAIR})
    if conflicting_name:
        conflicting = CXGate() if isinstance(gate, CZGate) else CZGate()
        target.add_instruction(conflicting, {_PHYSICAL_PAIR: None}, name=gate.name)
    target.add_instruction(gate, {_PHYSICAL_PAIR: None}, name=_ALIAS)
    return target


def _compile(circuit, target, seed=7):
    return compile_ensemble(
        circuit,
        SimpleNamespace(target=target),
        StrategySpec(
            optimization_level=0,
            layout_method="trivial",
            pauli_twirling=True,
            num_twirls=8,
            seed_suppression=seed,
        ),
    )


def _signature(circuit):
    return tuple(
        (
            entry.operation.name,
            tuple(circuit.find_bit(bit).index for bit in entry.qubits),
        )
        for entry in circuit.data
    )


@pytest.mark.parametrize("gate_type", [CXGate, CZGate, ECRGate, iSwapGate])
@pytest.mark.parametrize("conflicting_name", [False, True])
def test_pauli_twirling_retains_the_alias_and_exact_gate_unitary(
    gate_type, conflicting_name
):
    gate = gate_type(label="native pulse")
    target = _target(gate, conflicting_name=conflicting_name)
    circuit = QuantumCircuit(3, global_phase=0.125)
    circuit.append(gate, _PHYSICAL_PAIR)

    instances, metrics = _compile(circuit, target)

    assert len(instances) == metrics["twirl_instances"] == 8
    assert len({_signature(instance) for instance in instances}) > 1
    for instance in instances:
        assert instance.layout.final_index_layout() == [0, 1, 2]
        (pulse,) = [entry for entry in instance.data if entry.operation.name == _ALIAS]
        assert pulse.operation.label == "native pulse"
        assert (
            tuple(instance.find_bit(bit).index for bit in pulse.qubits)
            == _PHYSICAL_PAIR
        )
        for name, physical in _signature(instance):
            assert target.instruction_supported(operation_name=name, qargs=physical)
        assert Operator(instance).data == pytest.approx(
            Operator(circuit).data, abs=1e-14
        )


def test_pauli_twirling_a_retained_alias_respects_loop_scope_and_seed():
    target = _target(CXGate())
    target.add_instruction(ForLoopOp, name="for_loop")
    body = QuantumCircuit(2)
    body.cx(0, 1)
    circuit = QuantumCircuit(3)
    circuit.for_loop(range(3), None, body, _PHYSICAL_PAIR, [])

    instances, _ = _compile(circuit, target)
    repeated, _ = _compile(circuit, target)

    def blocks(programs):
        for program in programs:
            (loop,) = program.data
            assert (
                tuple(program.find_bit(bit).index for bit in loop.qubits)
                == _PHYSICAL_PAIR
            )
            assert list(loop.operation.params[0]) == [0, 1, 2]
            yield loop.operation.blocks[0]

    first = list(blocks(instances))
    assert len({_signature(block) for block in first}) > 1
    assert [_signature(block) for block in first] == [
        _signature(block) for block in blocks(repeated)
    ]
    for block in first:
        assert (_ALIAS, (0, 1)) in _signature(block)
        assert Operator(block).data == pytest.approx(Operator(body).data, abs=1e-14)


def test_pauli_twirling_rejects_the_same_alias_with_a_different_unitary_in_a_block():
    target = _target(CXGate())
    target.add_instruction(ForLoopOp, name="for_loop")
    circuit = QuantumCircuit(3)
    circuit.append(make_target_alias_gate(_ALIAS, CXGate()), _PHYSICAL_PAIR)
    body = QuantumCircuit(2)
    body.append(make_target_alias_gate(_ALIAS, CZGate()), [0, 1])
    circuit.for_loop(range(3), None, body, _PHYSICAL_PAIR, [])

    with pytest.raises(QBalanceError, match="conflicting uses.*native_entangler"):
        apply_pauli_twirling(circuit, num_twirls=8, seed=7, target=target)


@pytest.mark.parametrize("full_pauli_support", [True, False])
def test_pauli_twirling_translates_loop_paulis_on_their_physical_wires(
    full_pauli_support,
):
    target = Target(num_qubits=3)
    target.add_instruction(XGate(), {(0,): None})
    one_qubit_wires = _PHYSICAL_PAIR if full_pauli_support else _PHYSICAL_PAIR[:1]
    target.add_instruction(
        UGate(Parameter("theta"), Parameter("phi"), Parameter("lam")),
        {(wire,): None for wire in one_qubit_wires},
    )
    target.add_instruction(CXGate(ctrl_state=0), {_PHYSICAL_PAIR: None}, name="cx")
    target.add_instruction(CXGate(), {_PHYSICAL_PAIR: None}, name=_ALIAS)
    target.add_instruction(ForLoopOp, name="for_loop")
    body = QuantumCircuit(2, global_phase=0.17)
    body.u(0.14, 0.25, 0.3, 0)
    body.cx(0, 1)
    circuit = QuantumCircuit(3)
    circuit.x(0)
    circuit.for_loop(range(3), None, body, _PHYSICAL_PAIR, [])

    if not full_pauli_support:
        with pytest.raises(QBalanceError, match="Pauli twirl"):
            _compile(circuit, target, seed=0)
        return

    instances, _ = _compile(circuit, target, seed=0)

    for instance in instances:
        assert instance.layout.final_index_layout() == [0, 1, 2]
        assert _signature(instance) == (("x", (0,)), ("for_loop", _PHYSICAL_PAIR))
        restored = instance.data[1].operation.blocks[0]
        assert (_ALIAS, (0, 1)) in _signature(restored)
        assert len(restored.data) > len(body.data)
        assert Operator(restored).data == pytest.approx(Operator(body).data, abs=1e-14)
        for name, local in _signature(restored):
            assert target.instruction_supported(
                operation_name=name, qargs=tuple(_PHYSICAL_PAIR[q] for q in local)
            )
