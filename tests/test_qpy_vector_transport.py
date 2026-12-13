# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import warnings
from copy import deepcopy

import pytest
from qiskit import QuantumCircuit, qpy
from qiskit.circuit import Delay, Instruction, ParameterVector
from qiskit.circuit.parametervector import ParameterVectorElement

from qbalance import load_qpy_circuits, save_dataset
from qbalance.cache import fingerprint_circuit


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


@pytest.mark.skipif(qpy.QPY_VERSION < 17, reason="requires QPY v17")
def test_qpy_reads_sparse_historical_inline_vectors(tmp_path):
    first, second = ParameterVector("angles", 3), ParameterVector("angles", 3)
    body = QuantumCircuit(1, name="inline_definition")
    body.ry(second[1], 0)
    source = QuantumCircuit(1, name="inline_vectors")
    source.rx(first[0], 0)
    source.append(body.to_gate(), [0])
    path = tmp_path / "inline-v17.qpy"
    with path.open("wb") as stream:
        qpy.dump(source, stream, version=17)

    (restored,) = load_qpy_circuits(path)
    rotation = restored.data[0].operation.params[0]
    definition = restored.data[1].operation.definition
    nested_rotation = definition.data[0].operation.params[0]
    assert list(rotation.vector) == list(first)
    assert list(nested_rotation.vector) == list(second)
    assert set(restored.parameters) == {first[0], second[1]}


def test_qpy_preserves_vector_elements_retained_after_resize(tmp_path):
    vector = ParameterVector("angles", 6)
    active, retained, other_retained = vector[0], vector[4], vector[5]
    vector.resize(2)
    source = QuantumCircuit(1, 1, name="retained")
    source.rx(retained, 0)
    source.rz(2 * other_retained + active, 0)
    source.global_phase = retained / 2
    delay = Delay(retained, "ns")
    delay.label = "hold"
    with source.if_test((source.clbits[0], True)):
        source.append(delay, [0])
    branch = source.data[2].operation.blocks[0]
    branch.data[0] = branch.data[0].replace(operation=delay)

    fingerprint = fingerprint_circuit(source)
    assert fingerprint == fingerprint_circuit(source)
    saved = save_dataset(tmp_path / "dataset", [source])
    (restored,) = saved.load_circuits()
    assert set(restored.parameters) == {active, retained, other_retained}
    assert len(vector) == 2

    branch = restored.data[2].operation.blocks[0]
    inner_delay = branch.data[0].operation
    all_parameters = (*restored.parameters, inner_delay.duration)
    assert all(
        type(element) is ParameterVectorElement and list(element.vector) == list(vector)
        for element in all_parameters
    )
    assert inner_delay.label == "hold"
    bound = restored.assign_parameters({active: 1, retained: 2, other_retained: 3})
    assert bound.data[0].operation.params == [2]
    assert bound.data[1].operation.params == [7]
    assert bound.global_phase == 1
    assert bound.data[2].operation.blocks[0].data[0].operation.duration == 2

    restored_retained = restored.data[0].operation.params[0]
    restored_retained.vector.resize(6)
    assert restored_retained.vector[4] == retained
    assert restored_retained.vector[5] == other_retained


def test_qpy_preserves_retained_element_with_free_and_bound_uses(tmp_path):
    vector = ParameterVector("turns", 4)
    element = vector[3]
    vector.resize(1)
    source = QuantumCircuit(1, name="loop_and_free")
    source.rx(element, 0)
    with source.for_loop(range(2), element):
        source.ry(element, 0)
        source.append(Instruction("literal", 1, 0, [(element,)]), [0])

    saved = save_dataset(tmp_path / "dataset", [source])
    (restored,) = saved.load_circuits()
    loop = restored.data[1].operation

    assert set(restored.parameters) == {element}
    assert restored.data[0].operation.params[0] == element
    assert loop.params[1] == element
    assert loop.blocks[0].data[0].operation.params[0] == element
    assert loop.blocks[0].data[1].operation.params == [(element,)]


def test_qpy_preserves_retained_vector_in_nested_tuple_parameter(tmp_path):
    vector = ParameterVector("angles", 4)
    element = vector[3]
    vector.resize(1)
    circuit = QuantumCircuit(1, name="tuple_argument")
    instruction = Instruction("tuple_parameter", 1, 0, [(element, (2 * element, 3))])
    circuit.append(instruction, [0])

    saved = save_dataset(tmp_path / "dataset", [circuit])
    (restored,) = saved.load_circuits()
    ((direct, (expression, count)),) = restored.data[0].operation.params

    assert type(direct) is ParameterVectorElement
    assert direct == element
    assert list(direct.vector) == list(vector)
    assert count == 3
    assert expression.parameters == {element}
    assert float(expression.bind({element: 0.25})) == pytest.approx(0.5)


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
