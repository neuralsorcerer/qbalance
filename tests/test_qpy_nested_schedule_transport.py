# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import pytest
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import (
    CASE_DEFAULT,
    AnnotatedOperation,
    BoxOp,
    Delay,
    Gate,
    Instruction,
    Measure,
    PowerModifier,
    SwitchCaseOp,
)
from qiskit.circuit.library import HGate, XGate
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.transpiler import InstructionProperties, PassManager, Target
from qiskit.transpiler.passes import ALAPScheduleAnalysis, PadDelay, SetIOLatency

from qbalance import load_qpy_circuits, save_dataset
from qbalance.cache import fingerprint_circuit, get_entry, load_compiled, save_compiled
from qbalance.utils import _circuit_schedule, _remember_circuit_schedule


def _embed(child, placement):
    parent = QuantumCircuit(1, 1, name="enclosing_program")
    if placement == "branch":
        parent.if_else((parent.clbits[0], True), child, None, [0], [])
    else:
        if placement == "definition":
            operation = Instruction("opaque", 1, 0, [])
            operation.definition = child
        elif placement in ("power", "nested_power"):
            gate = Gate("timed_gate", 1, [])
            gate.definition = child
            power = (1 << 53) + 1
            operation = AnnotatedOperation(gate, PowerModifier(power))
            if placement == "nested_power":
                operation = AnnotatedOperation(operation, PowerModifier(-power))
        else:
            argument = child if placement == "argument" else (child,)
            operation = Instruction("opaque", 1, 0, [argument])
        parent.append(operation, [0], copy=False)
    return parent


def _embedded(parent, placement):
    operation = parent.data[0].operation
    if placement == "branch":
        return operation.blocks[0]
    if placement == "definition":
        return operation.definition
    if placement in ("power", "nested_power"):
        if placement == "nested_power":
            operation = operation.base_op
        return operation.base_op.definition
    (argument,) = operation.params
    return argument if placement == "argument" else argument[0]


@pytest.mark.parametrize(
    "placement", ["branch", "definition", "argument", "tuple", "power", "nested_power"]
)
def test_qpy_preserves_a_nested_compiler_schedule(tmp_path, placement):
    logical = QuantumCircuit(1, name="timed_body")
    logical.h(0)
    logical.x(0)
    child = transpile(
        logical,
        GenericBackendV2(1, basis_gates=["h", "x"], seed=2),
        optimization_level=0,
        scheduling_method="asap",
    )
    source = _embed(child, placement)
    expected = _circuit_schedule(_embedded(source, placement))
    assert expected is not None

    delayed = child.copy()
    delayed._op_start_times = [start + 10 for start in child.op_start_times]
    delayed._duration = child._duration + 10
    alternate = _embed(delayed, placement)
    assert fingerprint_circuit(source) != fingerprint_circuit(alternate)

    dataset = save_dataset(tmp_path / "dataset", [source])
    (restored,) = load_qpy_circuits(dataset.root / dataset.records[0].artifact)
    assert getattr(restored, "op_start_times", None) is None
    restored_child = _embedded(restored, placement)
    assert _circuit_schedule(restored_child) == expected
    assert _circuit_schedule(_embedded(source, placement)) == expected
    assert restored_child.name == child.name
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)


@pytest.mark.parametrize("width", [1, 72])
def test_qpy_preserves_names_across_nested_switch_blocks(tmp_path, width):
    value = 1 << (width - 1)
    default = QuantumCircuit(1)
    default.x(0)

    def program(case_name, nested_name):
        body = QuantumCircuit(1, name=nested_name)
        body.h(0)
        first = QuantumCircuit(1, name=case_name)
        first.append(BoxOp(body), [0])
        circuit = QuantumCircuit(1, width, name="switch_program")
        operation = SwitchCaseOp(
            circuit.cregs[0], [(value, first), (CASE_DEFAULT, default)]
        )
        circuit.append(operation, [0], [])
        return circuit

    source = program("circuit-317", "inside-box")
    dataset = save_dataset(tmp_path / "dataset", [source])
    (restored,) = dataset.load_circuits()
    cases = restored.data[0].operation.cases()
    assert cases[value].name == "circuit-317"
    assert cases[value].data[0].operation.blocks[0].name == "inside-box"
    assert cases[CASE_DEFAULT].name == default.name
    expected = fingerprint_circuit(source)
    assert fingerprint_circuit(restored) == expected
    assert fingerprint_circuit(program("circuit-318", "inside-box")) != expected
    assert fingerprint_circuit(program("circuit-317", "other-box")) != expected


def test_qpy_omits_a_stale_nested_schedule(tmp_path):
    child = QuantumCircuit(1, name="edited_body")
    child.x(0)
    child._op_start_times = [0]
    child._duration = 10
    child._unit = "dt"
    _remember_circuit_schedule(child)
    child.data[0] = child.data[0].replace(operation=HGate())
    source = _embed(child, "argument")
    assert _circuit_schedule(_embedded(source, "argument")) is None

    dataset = save_dataset(tmp_path / "dataset", [source])
    (restored,) = load_qpy_circuits(dataset.root / dataset.records[0].artifact)
    assert getattr(_embedded(restored, "argument"), "op_start_times", None) is None


@pytest.mark.parametrize("storage", ["dataset", "cache", "nested"])
def test_schedule_transport_preserves_classical_io_latency(tmp_path, storage):
    circuit = QuantumCircuit(2, 1)
    circuit.x(0)
    circuit.measure(0, 0)
    circuit.measure(1, 0)
    target = Target(num_qubits=2, dt=1e-9)
    properties = {(q,): InstructionProperties(duration=16e-9) for q in range(2)}
    target.add_instruction(XGate(), properties)
    target.add_instruction(Measure(), properties)
    target.add_instruction(Delay(1), {(0,): None, (1,): None})

    def schedule(conditional_latency):
        return PassManager(
            [
                SetIOLatency(
                    clbit_write_latency=8, conditional_latency=conditional_latency
                ),
                ALAPScheduleAnalysis(target=target),
                PadDelay(target=target),
            ]
        ).run(circuit)

    scheduled = schedule(5)
    if storage == "cache":
        entry = get_entry("classical-io-timing", tmp_path)
        save_compiled(entry, scheduled, {})
        restored, _ = load_compiled(entry)
    elif storage == "dataset":
        dataset = save_dataset(tmp_path / "dataset", [scheduled])
        (restored,) = dataset.load_circuits()
    else:
        source = _embed(scheduled, "argument")
        alternate = schedule(9)
        assert alternate.op_start_times == scheduled.op_start_times
        assert fingerprint_circuit(source) != fingerprint_circuit(
            _embed(alternate, "argument")
        )
        dataset = save_dataset(tmp_path / "dataset", [source])
        (parent,) = load_qpy_circuits(dataset.root / dataset.records[0].artifact)
        restored = _embedded(parent, "argument")

    assert restored.op_start_times == scheduled.op_start_times
    assert restored._clbit_write_latency == 8
    assert restored._conditional_latency == 5
