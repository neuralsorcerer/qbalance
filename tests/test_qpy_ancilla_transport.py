# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the root directory of this source tree.

from copy import deepcopy

import pytest
from qiskit import QuantumCircuit, qpy, transpile
from qiskit.circuit import (
    AncillaQubit,
    AncillaRegister,
    ClassicalRegister,
    ForLoopOp,
    IfElseOp,
    Instruction,
    QuantumRegister,
    Qubit,
)
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.transpiler import CouplingMap, Layout, TranspileLayout

from qbalance import load_dataset, load_qpy_circuits, save_dataset
from qbalance.cache import (
    fingerprint_circuit,
    get_entry,
    load_compiled_ensemble,
    save_compiled,
)


def _bit_details(bit):
    owner = bit._register
    owner_details = None if owner is None else (type(owner), owner.name, len(owner))
    return type(bit), owner_details, bit._index


def _wire_details(circuit):
    def qubit_index(bit):
        return circuit.find_bit(bit).index

    return (
        [_bit_details(bit) for bit in circuit.qubits],
        [
            (type(register), register.name, [qubit_index(bit) for bit in register])
            for register in circuit.qregs
        ],
        [qubit_index(bit) for bit in circuit.ancillas],
        [
            (
                entry.operation.name,
                [qubit_index(bit) for bit in entry.qubits],
                [circuit.find_bit(bit).index for bit in entry.clbits],
            )
            for entry in circuit.data
        ],
    )


def test_ancilla_dataset_preserves_owners_aliases_and_user_metadata(tmp_path):
    ordinary = QuantumRegister(2, "shared")
    external = AncillaRegister(2, "shared")
    attached = AncillaRegister(2, "work")
    empty = AncillaRegister(0, "empty")
    loose_ancilla, loose_qubit = AncillaQubit(), Qubit()
    metadata = {
        "_qbalance_qpy_delays": {
            "format": "qbalance.delay.v1",
            "ancillas": {"user": "annotation"},
        },
        "owner": "example",
    }
    source = QuantumCircuit(ordinary, attached, empty, name="mixed", metadata=metadata)
    source.add_bits([external[1], loose_ancilla, loose_qubit])
    source.add_register(
        QuantumRegister(bits=[ordinary[0], external[1], loose_ancilla], name="mixed")
    )
    source.add_register(
        AncillaRegister(bits=[external[1], attached[0], loose_ancilla], name="alias")
    )
    source.cx(external[1], ordinary[0])
    source.cx(attached[0], loose_ancilla)
    source.x(loose_qubit)
    original_bits = list(source.qubits)
    expected = _wire_details(source)
    expected_metadata = deepcopy(metadata)

    saved = save_dataset(tmp_path / "dataset", [source])
    (dataset_circuit,) = load_dataset(saved.root).load_circuits()
    artifact = saved.root / saved.records[0].artifact
    (standalone,) = load_qpy_circuits(artifact)
    with artifact.open("rb") as handle:
        (portable,) = qpy.load(handle)

    assert portable.num_qubits == source.num_qubits
    assert _wire_details(portable)[3] == expected[3]

    for restored in (dataset_circuit, standalone):
        assert _wire_details(restored) == expected
        assert restored.metadata == expected_metadata
        assert restored.qubits[0] == ordinary[0]
        assert restored.qubits[4] == external[1]
        assert restored.qubits[4]._register not in restored.qregs
        assert restored.qregs[-1][0] == restored.qubits[4]
        assert restored.qregs[-1][2] == restored.qubits[5]
    assert source.qubits == original_bits
    assert _wire_details(source) == expected
    assert source.metadata == expected_metadata


def test_ancilla_standalone_preserves_nested_control_flow_and_definition(tmp_path):
    leaf = QuantumCircuit(
        QuantumRegister(1, "leaf_data"), AncillaRegister(1, "leaf_work")
    )
    leaf.cx(0, 1)
    branch = QuantumCircuit(
        QuantumRegister(1, "branch_data"),
        AncillaRegister(1, "branch_work"),
        ClassicalRegister(1, "branch_flag"),
    )
    branch.append(ForLoopOp(range(2), None, leaf), [1, 0], [])
    definition = QuantumCircuit(
        QuantumRegister(1, "definition_data"),
        AncillaRegister(1, "definition_work"),
        ClassicalRegister(1, "flag"),
    )
    definition.append(IfElseOp((definition.clbits[0], True), branch), [0, 1], [0])
    wrapped = Instruction("wrapped", 2, 1, [])
    wrapped.definition = definition
    source = QuantumCircuit(2, 1, name="nested")
    source.append(wrapped, [0, 1], [0], copy=False)
    original_definition = source.data[0].operation.definition
    original_branch = original_definition.data[0].operation.blocks[0]
    original_leaf = original_branch.data[0].operation.blocks[0]
    expected = [
        _wire_details(circuit)
        for circuit in (source, original_definition, original_branch, original_leaf)
    ]

    saved = save_dataset(tmp_path / "dataset", [source])
    (restored,) = load_qpy_circuits(saved.root / saved.records[0].artifact)
    restored_definition = restored.data[0].operation.definition
    restored_if = restored_definition.data[0].operation
    restored_branch = restored_if.blocks[0]
    restored_loop = restored_branch.data[0].operation
    restored_leaf = restored_loop.blocks[0]

    assert [
        _wire_details(circuit)
        for circuit in (restored, restored_definition, restored_branch, restored_leaf)
    ] == expected
    assert restored_if.condition == (restored_definition.clbits[0], True)
    assert tuple(restored_loop.params[0]) == (0, 1)


@pytest.mark.parametrize("register_type", [QuantumRegister, AncillaRegister])
def test_standalone_qpy_restores_sparse_layout_and_layout_only_registers(
    tmp_path, register_type
):
    source = QuantumCircuit(1, name="sparse")
    source.x(0)
    wire = source.qubits[0]
    empty_owner = register_type(0, "layout_owner")
    empty_alias = register_type(bits=[], name="layout_alias")
    initial = Layout({3: wire, 7: None})
    initial.add_register(empty_alias)
    initial.add_register(empty_owner)
    final = Layout({0: wire})
    final.add_register(empty_owner)
    final.add_register(empty_alias)
    source._layout = TranspileLayout(initial, {wire: 0}, final, 1, source.qubits)

    saved = save_dataset(tmp_path / "dataset", [source])
    path = saved.root / saved.records[0].artifact
    (restored,) = load_qpy_circuits(path)
    with path.open("rb") as stream:
        (carrier,) = qpy.load(stream)

    assert carrier.layout is None
    assert _wire_details(restored) == _wire_details(carrier) == _wire_details(source)
    layout = restored.layout
    assert layout.initial_layout.get_physical_bits() == {3: restored.qubits[0], 7: None}
    assert layout.initial_layout.get_virtual_bits() == {restored.qubits[0]: 3}
    assert layout.final_layout.get_physical_bits() == {0: restored.qubits[0]}
    assert layout.input_qubit_mapping == {restored.qubits[0]: 0}
    assert layout._output_qubit_list == restored.qubits
    restored_alias, restored_owner = layout.initial_layout._regs
    assert type(restored_alias) is type(restored_owner) is register_type
    assert restored_alias.__getnewargs__() == empty_alias.__getnewargs__()
    assert restored_owner.__getnewargs__() == empty_owner.__getnewargs__()
    assert layout.final_layout._regs[0] is restored_owner
    assert layout.final_layout._regs[1] is restored_alias


def test_qpy_preserves_output_wire_order_of_ordinary_layout(tmp_path):
    def program(reverse_outputs):
        circuit = QuantumCircuit(2, name="tracked_output")
        circuit.cx(0, 1)
        first, second = circuit.qubits
        initial = Layout({0: first, 1: second})
        initial.add_register(circuit.qregs[0])
        final = Layout({0: second, 1: first})
        output_wires = [second, first] if reverse_outputs else [first, second]
        circuit._layout = TranspileLayout(
            initial, {first: 0, second: 1}, final, 2, output_wires
        )
        return circuit

    source = program(True)
    alternate = program(False)
    assert source.layout.final_index_layout() == [0, 1]
    assert alternate.layout.final_index_layout() == [1, 0]
    assert fingerprint_circuit(source) != fingerprint_circuit(alternate)

    dataset = save_dataset(tmp_path / "dataset", [source])
    (restored,) = dataset.load_circuits()
    assert restored.layout.final_index_layout() == [0, 1]
    assert restored.layout._output_qubit_list == restored.qubits[::-1]
    assert restored.layout.initial_layout.get_registers() == set(restored.qregs)
    assert restored.layout.initial_layout._regs == restored.qregs
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)


def test_qpy_preserves_same_named_ordinary_layout_registers(tmp_path):
    physical = QuantumRegister(2, "register")
    virtual = QuantumRegister(3, "register")
    source = QuantumCircuit(physical, name="mapped")
    source.add_bits([Qubit()])
    source.cx(1, 0)
    initial = Layout({0: virtual[2], 1: virtual[1], 2: virtual[0]})
    initial.add_register(virtual)
    inputs = {virtual[2]: 0, virtual[1]: 1, virtual[0]: 2}
    source._layout = TranspileLayout(initial, inputs, None, 3, source.qubits)

    saved = save_dataset(tmp_path / "dataset", [source])
    (restored,) = saved.load_circuits()
    assert restored.qregs == [physical]
    assert restored.layout.initial_layout.get_registers() == {virtual}
    assert restored.layout.initial_layout.get_physical_bits() == {
        0: virtual[2],
        1: virtual[1],
        2: virtual[0],
    }
    assert restored.layout.input_qubit_mapping == inputs
    assert restored.data[0].qubits == (restored.qubits[1], restored.qubits[0])


def _layout_details(circuit):
    layout = circuit.layout

    def physical_bits(mapping):
        return {
            physical: _bit_details(bit)
            for physical, bit in mapping.get_physical_bits().items()
        }

    return (
        physical_bits(layout.initial_layout),
        physical_bits(layout.final_layout),
        {index: _bit_details(bit) for bit, index in layout.input_qubit_mapping.items()},
        layout.initial_index_layout(filter_ancillas=False),
        layout.final_index_layout(filter_ancillas=False),
        [circuit.find_bit(bit).index for bit in layout._output_qubit_list],
    )


@pytest.mark.parametrize("storage", ["dataset", "cache"])
def test_scheduled_qpy_preserves_virtual_ancillas_and_physical_wiring(
    tmp_path, storage
):
    logical = QuantumCircuit(
        QuantumRegister(2, "input"),
        AncillaRegister(1, "workspace"),
        ClassicalRegister(1, "readout"),
        name="mapped",
    )
    logical.cx(0, 1)
    logical.measure(0, 0)
    backend = GenericBackendV2(4, coupling_map=CouplingMap.from_line(4), seed=1)
    source = transpile(
        logical,
        backend,
        initial_layout=[3, 0, 1],
        optimization_level=0,
        scheduling_method="alap",
        seed_transpiler=12,
    )
    assert source.layout.final_layout is not None
    expected_layout = _layout_details(source)
    expected_wires = _wire_details(source)
    expected_start_times = list(source.op_start_times)
    assert any(
        isinstance(bit, AncillaQubit)
        for bit in source.layout.initial_layout.get_virtual_bits()
    )

    if storage == "dataset":
        saved = save_dataset(tmp_path / "dataset", [source])
        (restored,) = load_dataset(saved.root).load_circuits()
    else:
        entry = get_entry("mapped", tmp_path / "cache")
        save_compiled(entry, [source], {"depth": source.depth()})
        (restored,), metrics = load_compiled_ensemble(entry)
        assert metrics == {"depth": source.depth()}

    assert _wire_details(restored) == expected_wires
    assert _layout_details(restored) == expected_layout
    assert restored.op_start_times == expected_start_times
    assert (restored._duration, restored._unit) == (source._duration, source._unit)
    assert _layout_details(source) == expected_layout
