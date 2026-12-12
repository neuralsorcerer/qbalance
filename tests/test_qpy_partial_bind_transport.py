# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the root directory of this source tree.

import pytest
from qiskit import QuantumCircuit, qpy
from qiskit.circuit import Parameter, ParameterVector

from qbalance import load_dataset, load_qpy_circuits, save_dataset


def test_dataset_round_trips_partial_binding_in_nested_angles_and_phase(tmp_path):
    offset = Parameter("offset")
    left, right = ParameterVector("angles", 2)
    circuit = QuantumCircuit(1, name="partial")
    circuit.rx(left - offset * (right + 0.5), 0)
    circuit.ry((right + offset) / (left + offset * 0.125), 0)
    circuit.global_phase = offset / (left + right + 0.25)
    partial = circuit.assign_parameters({offset: 0.25})
    values = {left: 0.8, right: 0.5}
    expected_angles = [0.55, 0.75 / 0.83125]
    expected_phase = 0.25 / 1.55

    saved = save_dataset(tmp_path / "dataset", [partial])
    (dataset_circuit,) = load_dataset(saved.root).load_circuits()
    artifact = saved.root / saved.records[0].artifact
    (standalone,) = load_qpy_circuits(artifact)
    with artifact.open("rb") as stream:
        (native_reader,) = qpy.load(stream)

    for program in (partial, dataset_circuit, standalone, native_reader):
        assert list(program.parameters) == [left, right]
        assert all(type(parameter) is type(left) for parameter in program.parameters)
        bound = program.assign_parameters(values)
        assert [entry.operation.params[0] for entry in bound.data] == pytest.approx(
            expected_angles
        )
        assert bound.global_phase == pytest.approx(expected_phase)


def test_standalone_qpy_preserves_repeated_numeric_binds_including_zero(tmp_path):
    scale = Parameter("scale")
    offset = Parameter("offset")
    left, right = ParameterVector("angles", 2)
    expression = left * (scale + 1.0) - (right + offset)
    angle = expression.bind({scale: 0.0}).bind({offset: -0.25})
    circuit = QuantumCircuit(1, name="two_binds")
    circuit.rx(angle, 0)

    saved = save_dataset(tmp_path / "dataset", [circuit])
    (restored,) = load_qpy_circuits(saved.root / saved.records[0].artifact)

    assert list(restored.parameters) == [left, right]
    assert all(type(parameter) is type(left) for parameter in restored.parameters)
    bound = restored.assign_parameters({left: 0.8, right: 0.5})
    assert bound.data[0].operation.params == pytest.approx([0.55])


def test_native_qpy_reads_fully_bound_rotation_as_a_scalar(tmp_path):
    angle = Parameter("angle")
    circuit = QuantumCircuit(1, name="fully_bound")
    circuit.rx((angle + 0.125).bind({angle: 0.25}), 0)

    saved = save_dataset(tmp_path / "dataset", [circuit])
    with (saved.root / saved.records[0].artifact).open("rb") as stream:
        (restored,) = qpy.load(stream)

    assert not restored.parameters
    assert restored.data[0].operation.params == pytest.approx([0.375])
