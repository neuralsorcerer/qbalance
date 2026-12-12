# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import warnings
from copy import deepcopy

import pytest
from qiskit import QuantumCircuit, qpy
from qiskit.circuit import ParameterVector
from qiskit.circuit.parametervector import ParameterVectorElement

from qbalance import load_qpy_circuits, save_dataset


def test_qpy_restores_unused_vector_elements_and_resize_identity(tmp_path):
    vector = ParameterVector("angles", 5)
    definition = QuantumCircuit(1, name="rotation")
    definition.ry(vector[2] * 0.25, 0)
    source = QuantumCircuit(1, name="sparse")
    source.rx(vector[1], 0)
    source.append(definition.to_gate(), [0])
    source.global_phase = vector[3] * 0.5

    dataset = save_dataset(tmp_path / "dataset", [source])
    artifact = dataset.root / dataset.records[0].artifact
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        (standalone,) = load_qpy_circuits(artifact)
        (from_dataset,) = dataset.load_circuits()

    used = {vector[1]: 0.5, vector[2]: 0.75, vector[3]: 1.0}
    for restored in (standalone, from_dataset):
        assert set(restored.parameters) == set(used)
        nested = restored.data[1].operation.definition
        assert set(nested.parameters) == {vector[2]}
        assert all(
            type(element) is ParameterVectorElement
            and list(element.vector) == list(vector)
            for element in (*restored.parameters, *nested.parameters)
        )
        bound = restored.assign_parameters(used)
        assert bound.global_phase == pytest.approx(0.5)
        assert bound.data[0].operation.params == [0.5]
        assert bound.data[1].operation.definition.data[0].operation.params == [0.1875]

    standalone_vector = standalone.data[0].operation.params[0].vector
    standalone_vector.resize(6)
    vector.resize(6)
    assert list(standalone_vector) == list(vector)


def test_qpy_distinguishes_vectors_with_the_same_name(tmp_path):
    first = ParameterVector("shared", 1)
    second = ParameterVector("shared", 3)
    source = QuantumCircuit(1, name="independent")
    # The element names are different even though both vectors are named shared.
    source.rx(first[0], 0)
    source.rz(second[1], 0)

    dataset = save_dataset(tmp_path / "dataset", [source])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        (restored,) = dataset.load_circuits()

    first_element = restored.data[0].operation.params[0]
    second_element = restored.data[1].operation.params[0]
    assert type(first_element) is type(second_element) is ParameterVectorElement
    assert list(first_element.vector) == list(first)
    assert list(second_element.vector) == list(second)
    assert first_element.vector[0] != second_element.vector[0]
    assert restored.assign_parameters({first[0]: 0.2, second[1]: -0.3}).data == (
        source.assign_parameters({first[0]: 0.2, second[1]: -0.3}).data
    )


@pytest.mark.skipif(
    hasattr(qpy.common, "QPY_RUST_READ_MIN_VERSION"),
    reason="exercises the Python QPY reader's per-record vector sizes",
)
def test_legacy_qpy_preserves_resized_copies_with_the_same_root(tmp_path):
    short = ParameterVector("shared", 2)
    long = deepcopy(short)
    long.resize(4)
    assert short[0] == long[0]
    source = QuantumCircuit(1, name="resized")
    source.rx(short[0], 0)
    source.ry(long[3], 0)

    dataset = save_dataset(tmp_path / "dataset", [source])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        (restored,) = dataset.load_circuits()

    restored_short = restored.data[0].operation.params[0].vector
    restored_long = restored.data[1].operation.params[0].vector
    assert list(restored_short) == list(short)
    assert list(restored_long) == list(long)
