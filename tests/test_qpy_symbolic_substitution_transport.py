# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the root directory of this source tree.

from math import pi

import pytest
from qiskit import QuantumCircuit, qpy
from qiskit.circuit import Parameter, ParameterVector

from qbalance import load_dataset, load_qpy_circuits, save_dataset


def _assert_rotation_round_trip(tmp_path, circuit, values, expected):
    saved = save_dataset(tmp_path / "dataset", [circuit])
    path = saved.root / saved.records[0].artifact
    (dataset_circuit,) = load_dataset(saved.root).load_circuits()
    (standalone,) = load_qpy_circuits(path)
    with path.open("rb") as stream:
        (native_reader,) = qpy.load(stream)

    expected_parameters = {parameter: type(parameter) for parameter in values}
    for program in (circuit, dataset_circuit, standalone, native_reader):
        assert {parameter: type(parameter) for parameter in program.parameters} == (
            expected_parameters
        )
        bound = program.assign_parameters(values)
        actual = [entry.operation.params[0] for entry in bound.data]
        assert actual == pytest.approx(expected)


def test_qpy_preserves_symbolic_substitution_in_nested_division(tmp_path):
    numerator, term, replacement = ParameterVector("angles", 3)
    old = Parameter("old")
    nested = (term + old).subs({old: replacement + 0.125})
    circuit = QuantumCircuit(1, name="nested_substitution")
    circuit.rx(numerator / nested, 0)
    circuit.ry(numerator.__rtruediv__(nested), 0)

    _assert_rotation_round_trip(
        tmp_path,
        circuit,
        {numerator: 0.8, term: 0.5, replacement: 0.25},
        [0.8 / 0.875, 0.875 / 0.8],
    )


def test_qpy_preserves_successive_same_name_parameter_replacements(tmp_path):
    earlier, intermediate, final = (Parameter("angle") for _ in range(3))
    left, right = ParameterVector("angles", 2)
    original = left - earlier + 0.125 * right
    angle = original.subs({earlier: intermediate}).subs({intermediate: final + 0.25})
    circuit = QuantumCircuit(1, name="same_name_substitution")
    circuit.rx(angle, 0)

    _assert_rotation_round_trip(
        tmp_path, circuit, {left: 0.8, right: 0.5, final: 0.3}, [0.3125]
    )


def test_qpy_preserves_symbolic_substitution_with_an_ignored_key(tmp_path):
    left, right = ParameterVector("angles", 2)
    old = Parameter("old")
    unused, discarded = Parameter("unused"), Parameter("discarded")
    angle = (left - old).subs(
        {old: right + 0.25, unused: discarded + 0.125},
        allow_unknown_parameters=True,
    )
    circuit = QuantumCircuit(1, name="ignored_substitution")
    circuit.rx(angle, 0)

    _assert_rotation_round_trip(tmp_path, circuit, {left: 0.8, right: 0.5}, [0.05])


def test_qpy_preserves_symbolic_substitution_after_a_gradient(tmp_path):
    origin = Parameter("origin")
    (final_angle,) = ParameterVector("angles", 1)
    derivative = (origin * origin).gradient(origin)
    angle = derivative.subs({origin: final_angle})
    circuit = QuantumCircuit(1, name="substituted_gradient")
    circuit.rx(angle, 0)

    _assert_rotation_round_trip(tmp_path, circuit, {final_angle: 0.375}, [0.75])


@pytest.mark.parametrize("keeps_derivative_parameter", [False, True])
def test_qpy_preserves_gradients_when_parameters_disappear(
    tmp_path, keeps_derivative_parameter
):
    x = Parameter("x")
    y, z = ParameterVector("angles", 2)
    if keeps_derivative_parameter:
        angle = (x * x + z).gradient(x)
        inactive = z
        values = {x: 0.375}
        expected = 0.75
    else:
        angle = (x * y + x * z).gradient(x)
        inactive = x
        values = {y: 0.25, z: 0.375}
        expected = 0.625
    circuit = QuantumCircuit(1, name="gradient_rotation")
    circuit.ry(angle, 0)

    # Some Qiskit versions still expose the inactive symbol for binding.
    if inactive in circuit.parameters:
        values[inactive] = 0.125
    _assert_rotation_round_trip(tmp_path, circuit, values, [expected])


def test_qpy_keeps_substituted_angle_evaluation_order(tmp_path):
    angles = ParameterVector("angles", 2)
    temporary = Parameter("temporary")
    weight = 0.25 * angles[1]
    circuit = QuantumCircuit(1, name="substitution_grouping")
    circuit.rx((temporary + pi).subs({temporary: -(angles[0] + weight)}), 0)
    circuit.ry((temporary - pi).subs({temporary: -(angles[0] + weight)}), 0)
    circuit.rz((-(temporary + weight) + pi).subs({temporary: angles[0]}), 0)

    saved = save_dataset(tmp_path / "dataset", [circuit])
    with (saved.root / saved.records[0].artifact).open("rb") as stream:
        (restored,) = qpy.load(stream)

    for values in ([0.7, 0.4], [1e16, -4e16]):
        expected = circuit.assign_parameters({angles: values})
        assert restored.assign_parameters({angles: values}).data == expected.data
