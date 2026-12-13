# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import pytest
from qiskit import QuantumCircuit, qpy
from qiskit.circuit import Instruction, Parameter, ParameterVector

from qbalance import _qpy as transport
from qbalance import load_qpy_circuits, save_dataset
from qbalance._qpy import _uses_rust_qpy
from qbalance._qpy_cache_safety import cache_safe_circuit
from qbalance.cache import fingerprint_circuit


@pytest.mark.parametrize(
    "operator", ["sub", "truediv", "pow", "rsub", "rtruediv", "rpow"]
)
def test_standalone_qpy_preserves_noncommutative_parameters(tmp_path, operator):
    left = Parameter("left")
    vector = ParameterVector("angles", 2)
    right = vector[1] - 0.25 * vector[0] + 0.5
    angle = getattr(left, f"__{operator}__")(right)
    circuit = QuantumCircuit(1, name="rotation")
    circuit.rx(angle, 0)
    bindings = {left: 0.8, vector[0]: 0.7, vector[1]: 1.2}
    expected = circuit.assign_parameters(bindings).data[0].operation.params[0]

    saved = save_dataset(tmp_path / "dataset", [circuit])
    path = saved.root / saved.records[0].artifact
    (qbalance_loaded,) = load_qpy_circuits(path)
    with path.open("rb") as stream:
        (qiskit_loaded,) = qpy.load(stream)

    for restored in (qbalance_loaded, qiskit_loaded):
        assert set(restored.parameters) == set(bindings)
        actual = restored.assign_parameters(bindings).data[0].operation.params[0]
        assert actual == pytest.approx(expected)


def test_standalone_qpy_preserves_custom_definition_and_global_phase(tmp_path):
    a = Parameter("a")
    b = Parameter("b")
    definition = QuantumCircuit(1, name="nested")
    definition.rx(a - 0.25 * b, 0)
    circuit = QuantumCircuit(1, name="preserved")
    circuit.global_phase = a / (b + 0.25)
    circuit.append(definition.to_gate(), [0])
    bindings = {a: 0.8, b: 0.5}
    expected = circuit.assign_parameters(bindings)

    saved = save_dataset(tmp_path / "dataset", [circuit])
    path = saved.root / saved.records[0].artifact
    (restored,) = load_qpy_circuits(path)
    with path.open("rb") as stream:
        (raw,) = qpy.load(stream)

    for loaded in (restored, raw):
        assert set(loaded.parameters) == set(bindings)
        bound = loaded.assign_parameters(bindings)
        assert bound.global_phase == pytest.approx(expected.global_phase)
        operation = bound.data[0].operation.definition.data[0].operation
        assert operation.params == pytest.approx([0.675])


@pytest.mark.parametrize("version", [14, 15, 16])
def test_load_qpy_preserves_legacy_complex_expression_in_nested_instruction(
    tmp_path, version
):
    if version > qpy.QPY_VERSION:
        pytest.skip(f"QPY v{version} is unavailable in this Qiskit release")
    left, right = ParameterVector("terms", 2)
    expression = left + (2 + 3j) * right
    definition = QuantumCircuit(1, name="legacy_complex_values")
    definition.append(Instruction("complex_argument", 1, 0, [expression]), [0])
    circuit = QuantumCircuit(1, name="legacy_complex_instruction")
    circuit.append(definition.to_instruction(), [0])
    artifact = tmp_path / "legacy_complex.qpy"
    with artifact.open("wb") as stream:
        qpy.dump(circuit, stream, version=version)

    (restored,) = load_qpy_circuits(artifact)
    assert set(restored.parameters) == {left, right}
    bound = restored.assign_parameters({left: 0.5, right: 0.25})
    body = bound.data[0].operation.definition
    assert body.data[0].operation.params == pytest.approx([1 + 0.75j])


@pytest.mark.skipif(qpy.QPY_VERSION > 15, reason="requires legacy expression rewriting")
def test_legacy_qpy_preserves_partially_bound_complex_instruction_argument(tmp_path):
    base, remaining = Parameter("base"), Parameter("remaining")
    expression = (base + remaining).bind({base: 2 + 3j})
    circuit = QuantumCircuit(1, name="partial_complex_binding")
    circuit.append(Instruction("complex_argument", 1, 0, [expression]), [0])

    saved = save_dataset(tmp_path / "dataset", [circuit])
    path = saved.root / saved.records[0].artifact
    (restored,) = load_qpy_circuits(path)
    with path.open("rb") as stream:
        (native,) = qpy.load(stream)
    for loaded in (restored, native):
        assert set(loaded.parameters) == {remaining}
        bound = loaded.assign_parameters({remaining: 0.25})
        assert bound.data[0].operation.params == pytest.approx([2.25 + 3j])


@pytest.mark.skipif(not _uses_rust_qpy(qpy), reason="requires the Rust QPY writer")
@pytest.mark.parametrize("version", [13, 17, 18])
def test_native_qpy_recovers_complex_replay_across_circuit_frames(tmp_path, version):
    if version > qpy.QPY_VERSION:
        pytest.skip(f"QPY v{version} is unavailable in this Qiskit release")
    angle, phase = ParameterVector("angles", 2)
    bound = Parameter("bound")
    source = QuantumCircuit(2, 1, name="source", metadata={"label": "2+3j"})
    source.global_phase = phase / 4
    source.append(Instruction("values", 1, 0, [2 + 3j, angle * (2 + 3j)]), [0])
    with source.if_test((source.clbits[0], False)):
        source.append(Instruction("nested", 1, 0, [((3 - 2j) * angle,)]), [1])
    definition = QuantumCircuit(1, name="definition")
    expression = (bound + angle).bind({bound: 5 + 6j})
    definition.append(Instruction("partial", 1, 0, [expression]), [0])
    second = QuantumCircuit(1, name="second")
    second.append(definition.to_instruction(), [0])

    path = tmp_path / "native.qpy"
    with path.open("wb") as stream:
        qpy.dump([source, second], stream, version=version)
    payload = path.read_bytes()
    restored, restored_second = load_qpy_circuits(path)

    assert path.read_bytes() == payload
    assert restored.metadata == source.metadata
    assert set(restored.parameters) == {angle, phase}
    assert restored.global_phase.bind({phase: 0.5}).numeric() == pytest.approx(0.125)
    scalar, value = restored.data[0].operation.params
    assert scalar == 2 + 3j
    assert value.bind({angle: 0.25}).numeric() == pytest.approx(0.5 + 0.75j)
    branch = restored.data[1].operation.blocks[0]
    ((item,),) = branch.data[0].operation.params
    assert item.bind({angle: 0.25}).numeric() == pytest.approx(0.75 - 0.5j)
    assert set(restored_second.parameters) == {angle}
    instruction = restored_second.data[0].operation.definition.data[0].operation
    assert instruction.params[0].bind({angle: 0.25}).numeric() == pytest.approx(
        5.25 + 6j
    )


@pytest.mark.skipif(not _uses_rust_qpy(qpy), reason="requires the Rust QPY writer")
def test_unrecognized_native_frame_rejects_only_affected_replay(tmp_path, monkeypatch):
    if transport._legacy_qpy_loader(
        qpy, qpy.QPY_VERSION
    ) is not qpy.load or not transport._rust_reader_reverses_complex_replay(
        qpy.dump, qpy.load, qpy.QPY_VERSION
    ):
        pytest.skip("the installed QBalance reader decodes complex replay directly")

    path = tmp_path / "unrecognized.qpy"
    angle = Parameter("angle")
    monkeypatch.setattr(
        transport, "native_qpy_readable_payload", lambda data, **kwargs: (None, {})
    )
    for coefficient in (2, 2 + 3j):
        circuit = QuantumCircuit(1)
        circuit.append(Instruction("value", 1, 0, [2 + 3j, angle * coefficient]), [0])
        with path.open("wb") as stream:
            qpy.dump(circuit, stream)
        if isinstance(coefficient, complex):
            with pytest.raises(ValueError, match="Cannot safely repair complex QPY"):
                load_qpy_circuits(path)
        else:
            (restored,) = load_qpy_circuits(path)
            assert restored == circuit


@pytest.mark.skipif(not _uses_rust_qpy(qpy), reason="requires the Rust QPY writer")
def test_cache_bypasses_complex_rust_expression_arguments():
    angle = Parameter("angle")
    expression = angle + (2 + 3j)
    direct = QuantumCircuit(1)
    direct.append(Instruction("argument", 1, 0, [expression]), [0])
    nested = QuantumCircuit(1)
    definition = QuantumCircuit(1)
    definition.append(Instruction("tuple_argument", 1, 0, [(expression,)]), [0])
    nested.append(definition.to_instruction(), [0])
    safe = QuantumCircuit(1)
    safe.append(Instruction("arguments", 1, 0, [angle + 2, 2 + 3j]), [0])

    for circuit in (direct, nested):
        assert not cache_safe_circuit(circuit)
        assert not cache_safe_circuit(circuit, for_storage=True)
    assert cache_safe_circuit(safe)
    assert cache_safe_circuit(safe, for_storage=True)


@pytest.mark.skipif(not _uses_rust_qpy(qpy), reason="requires the Rust QPY writer")
@pytest.mark.parametrize("container", ["definition", "circuit_tuple"])
def test_dataset_rejects_unsafe_native_qpy_without_publishing(tmp_path, container):
    angle = Parameter("angle")
    safe = QuantumCircuit(1, name="safe")
    safe.append(Instruction("scalar_argument", 1, 0, [2 + 3j]), [0])
    definition = QuantumCircuit(1, name="nested_complex_expression")
    definition.append(Instruction("tuple_argument", 1, 0, [(angle * (2 + 3j),)]), [0])
    unsafe = QuantumCircuit(1, name="unsafe")
    instruction = (
        definition.to_instruction()
        if container == "definition"
        else Instruction("circuit_argument", 1, 0, [(definition,)])
    )
    unsafe.append(instruction, [0])
    destination = tmp_path / "dataset"

    assert fingerprint_circuit(unsafe) == fingerprint_circuit(unsafe)
    assert not cache_safe_circuit(unsafe, for_storage=True)
    with pytest.raises(
        ValueError, match="Cannot export a complex parameter expression"
    ):
        save_dataset(destination, [safe, unsafe])
    assert not destination.exists()

    saved = save_dataset(destination, [safe])
    with pytest.raises(
        ValueError, match="Cannot export a complex parameter expression"
    ):
        save_dataset(destination, [unsafe], overwrite=True)
    (restored,) = saved.load_circuits()
    assert restored.data[0].operation.params == [2 + 3j]
