import json
import sys
from math import prod

import numpy as np
import pytest

from qbalance.execution.ensemble import instance_flip_maps, run_ensemble, split_shots
from qbalance.mitigation.zne import (
    fold_global,
    parity_expectation_value,
    zne_extrapolate_counts,
    zne_sampling_overhead,
)


@pytest.mark.parametrize("addon_available", [True, False])
def test_narrow_dynamic_circuit_runs_uncut_in_matrix(
    tmp_path, monkeypatch, addon_available
):
    pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    from qbalance import StrategySpec
    from qbalance.benchmarking.matrix import run_matrix
    from qbalance.dataset import save_dataset

    if addon_available:
        pytest.importorskip("qiskit_addon_cutting")
    else:
        monkeypatch.setitem(sys.modules, "qiskit_addon_cutting", None)
    circuit = QuantumCircuit(1, 2, name="narrow_dynamic")
    circuit.x(0)
    circuit.measure(0, 0)
    circuit.reset(0)
    circuit.measure(0, 1)

    source = tmp_path / "dataset"
    save_dataset(source, [circuit])
    result = run_matrix(
        source,
        ["aer:simulator"],
        [StrategySpec(cutting=True, max_subcircuit_qubits=1)],
        tmp_path / "matrix.json",
        execute=True,
        shots=8,
    )
    metrics = json.loads(result.read_text(encoding="utf-8"))["results"][0]["metrics"]
    assert "cutting_error" not in metrics
    assert metrics["cut_count"] == 0
    assert metrics["counts"] == {"01": 8}


def test_cut_partitions_use_independent_reproducible_samples():
    pytest.importorskip("qiskit_addon_cutting")
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    from qbalance.cutting import prepare_cutting_experiment, run_cutting_experiment

    circuit = QuantumCircuit(2, 2)
    circuit.h([0, 1])
    circuit.measure([0, 1], [0, 1])
    experiment = prepare_cutting_experiment(circuit, max_subcircuit_qubits=1)
    simulator = aer.AerSimulator()

    def sample(seed):
        return run_cutting_experiment(
            experiment, experiment.subexperiments, simulator, shots=1, seed=seed
        )

    # Independent |+> qubits have zero parity on average. Restarting the same
    # simulator seed in both partitions produces identical bits for every seed.
    assert {sample(seed) for seed in range(20)} == {-1.0, 1.0}
    assert sample(0) == sample(0)
    boundary_seed = (1 << 63) - 1
    assert sample(boundary_seed) == sample(boundary_seed)


def test_cutting_backend_without_a_simulator_seed():
    pytest.importorskip("qiskit_addon_cutting")
    from qiskit import QuantumCircuit
    from qiskit.providers.basic_provider import BasicSimulator

    from qbalance.cutting import prepare_cutting_experiment, run_cutting_experiment

    class UnseededBackend(BasicSimulator):
        def run(self, circuits, *, shots, memory):
            return super().run(circuits, shots=shots, memory=memory)

    circuit = QuantumCircuit(2, 2)
    circuit.x([0, 1])
    circuit.measure([0, 1], [0, 1])
    experiment = prepare_cutting_experiment(circuit, max_subcircuit_qubits=1)
    backend = UnseededBackend()
    assert (
        run_cutting_experiment(
            experiment, experiment.subexperiments, backend, shots=4, seed=1
        )
        == 1.0
    )
    assert "run" not in vars(backend)


def test_mthree_preserves_a_classically_stored_bit():
    pytest.importorskip("mthree")
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(1, 2)
    circuit.store(circuit.clbits[1], True)
    circuit.x(0)
    circuit.measure(0, 0)
    result = run_ensemble(
        aer.AerSimulator(), [circuit], {}, shots=8, seed=0, mthree=True
    )
    assert result.counts == {"11": 8}
    assert result.mthree_error is None
    assert result.mthree_probs == {"11": 1.0}


@pytest.mark.parametrize("nested", [False, True])
def test_static_indexed_store_keeps_independent_readouts_mitigatable(nested):
    pytest.importorskip("mthree")
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit.classical import expr

    circuit = QuantumCircuit(1, 2)
    circuit.x(0)
    circuit.measure(0, 0)
    if nested:
        with circuit.for_loop(range(1)):
            circuit.store(expr.index(circuit.cregs[0], 1), True)
    else:
        circuit.store(expr.index(circuit.cregs[0], 1), True)
    original = circuit.copy()

    result = run_ensemble(
        aer.AerSimulator(),
        [circuit],
        {},
        shots=8,
        seed=0,
        mthree=True,
        zne_factors=() if nested else (1, 3),
    )
    assert result.counts == {"11": 8}
    assert result.parity_clbits == (0,)
    assert result.mthree_error is None
    assert result.mthree_probs == {"11": 1.0}
    if not nested:
        assert result.zne_error is None
        assert result.zne_probs == {"11": 1.0}
    assert circuit == original


def test_static_indexed_store_overwrites_only_the_addressed_measurement():
    from qiskit import QuantumCircuit
    from qiskit.circuit.classical import expr

    from qbalance.utils import measured_output_clbits, measurement_mitigation_layout

    circuit = QuantumCircuit(2, 2)
    circuit.measure([0, 1], [0, 1])
    circuit.store(expr.index(circuit.cregs[0], 1), True)
    assert measured_output_clbits(circuit) == (0,)
    with pytest.raises(ValueError, match=r"classical bits \[1\]"):
        measurement_mitigation_layout(circuit)
    with pytest.raises(ValueError, match="all measurements are terminal"):
        fold_global(circuit, 3)


@pytest.mark.parametrize(
    "expression, expected", [("literal", "111"), ("nested", "011")]
)
def test_static_indexed_store_reads_only_the_addressed_bit(expression, expected):
    pytest.importorskip("mthree")
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit.classical import expr, types

    circuit = QuantumCircuit(1, 3)
    circuit.x(0)
    circuit.measure(0, 0)
    circuit.store(circuit.clbits[1], True)
    value = expr.index(circuit.cregs[0], 1)
    if expression == "nested":
        value = expr.equal(expr.cast(expr.logic_not(value), types.Uint(2)), 1)
    circuit.store(circuit.clbits[2], value)

    result = run_ensemble(
        aer.AerSimulator(),
        [circuit],
        {},
        shots=8,
        seed=0,
        mthree=True,
        zne_factors=(1, 3),
    )
    assert result.counts == {expected: 8}
    assert result.parity_clbits == (0,)
    assert result.mthree_error is None
    assert result.mthree_probs == {expected: 1.0}
    assert result.zne_error is None
    assert result.zne_probs == {expected: 1.0}


def test_static_indexed_readout_feedforward_is_still_detected():
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit.classical import expr

    circuit = QuantumCircuit(1, 2)
    circuit.x(0)
    circuit.measure(0, 0)
    circuit.store(circuit.clbits[1], expr.index(circuit.cregs[0], 0))
    result = run_ensemble(
        aer.AerSimulator(),
        [circuit],
        {},
        shots=8,
        seed=0,
        mthree=True,
        zne_factors=(1, 3),
    )
    assert result.counts == {"11": 8}
    assert result.mthree_probs is None
    assert "measurement feedback" in result.mthree_error
    assert result.zne_probs is None
    assert "all measurements are terminal" in result.zne_error


def test_mthree_calibrates_the_active_generic_simulator_readout_model():
    pytest.importorskip("mthree")
    pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.providers.fake_provider import GenericBackendV2
    from qiskit_aer.noise import NoiseModel, ReadoutError

    backend = GenericBackendV2(2, seed=0)
    circuit = QuantumCircuit(2, 1)
    circuit.measure(0, 0)
    # GenericBackendV2 lazily installs its default model on first execution.
    backend.run(circuit, shots=1, seed_simulator=0).result()
    noise_model = NoiseModel()
    noise_model.add_readout_error(ReadoutError([[0.65, 0.35], [0.35, 0.65]]), [0])
    backend.set_options(noise_model=noise_model)

    result = run_ensemble(backend, [circuit], {}, shots=30_000, seed=2, mthree=True)
    assert result.counts["0"] / 30_000 == pytest.approx(0.65, abs=0.03)
    assert result.mthree_error is None
    assert result.mthree_probs["0"] > 0.97
    assert backend.options.noise_model is noise_model


@pytest.mark.parametrize("backend_kind", ["generic", "aer"])
def test_mthree_calibrates_on_a_native_basis_without_x(backend_kind):
    pytest.importorskip("mthree")
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit, transpile
    from qiskit.providers.fake_provider import GenericBackendV2
    from qiskit_aer.noise import NoiseModel, ReadoutError

    generic = GenericBackendV2(3, basis_gates=["rz", "sx", "cx"], seed=0)
    backend = (
        generic if backend_kind == "generic" else aer.AerSimulator.from_backend(generic)
    )
    circuit = QuantumCircuit(3, 1)
    circuit.x(2)
    circuit.measure(2, 0)
    compiled = transpile(circuit, backend=backend, optimization_level=0)
    assert "x" not in compiled.count_ops()
    backend.run(compiled, shots=1, seed_simulator=0).result()
    noise_model = NoiseModel()
    noise_model.add_readout_error(ReadoutError([[0.7, 0.3], [0.3, 0.7]]), [2])
    backend.set_options(noise_model=noise_model)

    result = run_ensemble(backend, [compiled], {}, shots=30_000, seed=2, mthree=True)
    assert result.counts["1"] / 30_000 == pytest.approx(0.7, abs=0.03)
    assert result.mthree_error is None
    assert result.mthree_probs["1"] > 0.97
    assert backend.options.noise_model is noise_model


def test_mthree_rejects_mixed_physical_readout_maps():
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    first = QuantumCircuit(2, 1)
    first.x(0)
    first.measure(0, 0)
    second = QuantumCircuit(2, 1)
    second.x(1)
    second.measure(1, 0)

    result = run_ensemble(
        aer.AerSimulator(),
        [first, second],
        {"measurement_flip_maps": [{}, {}]},
        shots=8,
        seed=0,
        mthree=True,
    )
    assert result.counts == {"1": 8}
    assert result.mthree_probs is None
    assert "same readout layout" in result.mthree_error


def test_workload_parity_ignores_stored_nonmeasurement_bits(tmp_path):
    pytest.importorskip("mthree")
    pytest.importorskip("qiskit_aer")
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

    from qbalance import StrategySpec, Workload
    from qbalance.dataset import save_dataset

    qubits = QuantumRegister(1, "q")
    measured = ClassicalRegister(1, "m")
    stored = ClassicalRegister(1, "s")
    circuit = QuantumCircuit(qubits, measured, stored, name="stored_output")
    circuit.store(stored[0], True)
    circuit.x(0)
    circuit.measure(0, measured[0])
    dataset = save_dataset(tmp_path / "dataset", [circuit])

    result = (
        Workload.from_dataset(dataset)
        .set_target("aer:simulator")
        .adjust(
            strategies=[StrategySpec(mthree=True, zne=True)],
            execute=True,
            shots=16,
            cache_root=tmp_path / "cache",
        )
    )
    metrics = result.evaluation_history["stored_output"][0].metrics
    for key in ("raw_parity_expval", "mitigated_parity_expval", "zne_parity_expval"):
        assert metrics[key] == -1.0


def test_measured_output_slots_follow_control_flow_bit_mapping():
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(2, 3)
    circuit.store(circuit.clbits[0], True)
    circuit.x(0)
    with circuit.if_test((circuit.clbits[0], 1)):
        circuit.measure(0, circuit.clbits[2])
    circuit.measure(1, circuit.clbits[1])
    result = run_ensemble(aer.AerSimulator(), [circuit], {}, shots=8, seed=0)
    assert result.counts == {"101": 8}
    assert result.parity_clbits == (1, 2)
    assert parity_expectation_value(result.counts, clbits=result.parity_clbits) == -1.0


@pytest.mark.parametrize("overwriter", ["for", "if-else", "switch"])
def test_measured_output_slots_exclude_definite_control_flow_stores(overwriter):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(2, 3)
    circuit.measure(0, 0)
    circuit.measure(1, 2)
    if overwriter == "for":
        with circuit.for_loop(range(1)):
            circuit.store(circuit.clbits[0], True)
    elif overwriter == "if-else":
        with circuit.if_test((circuit.clbits[1], 0)) as otherwise:
            circuit.store(circuit.clbits[0], True)
        with otherwise:
            circuit.store(circuit.clbits[0], False)
    else:
        with circuit.switch(circuit.clbits[1]) as case:
            with case(0):
                circuit.store(circuit.clbits[0], True)
            with case(1):
                circuit.store(circuit.clbits[0], True)

    result = run_ensemble(aer.AerSimulator(), [circuit], {}, shots=8, seed=0)
    assert result.counts == {"001": 8}
    assert result.parity_clbits == (2,)
    assert parity_expectation_value(result.counts, clbits=result.parity_clbits) == 1.0


def test_zero_trip_loop_cannot_measure_or_overwrite_readout_slots():
    from qiskit import QuantumCircuit

    from qbalance.execution import run_counts
    from qbalance.utils import measured_output_clbits, measurement_mitigation_layout

    circuit = QuantumCircuit(2, 3)
    circuit.measure(0, 0)
    with circuit.for_loop(range(0)):
        circuit.measure(1, 2)
        circuit.store(circuit.clbits[0], True)

    assert measured_output_clbits(circuit) == (0,)
    assert measurement_mitigation_layout(circuit) == ([0], [0])

    unmeasured = QuantumCircuit(1, 1)
    with unmeasured.for_loop(range(0)):
        unmeasured.measure(0, 0)
    with pytest.raises(ValueError, match="has no measurements"):
        run_counts(object(), unmeasured, shots=4)


@pytest.mark.parametrize("jump", ["break_loop", "continue_loop"])
def test_loop_jump_excludes_unreachable_measurement_from_parity_and_m3(jump):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    from qbalance.utils import measurement_mitigation_layout

    circuit = QuantumCircuit(1, 2)
    circuit.store(circuit.clbits[1], True)
    with circuit.for_loop(range(2)):
        getattr(circuit, jump)()
        circuit.measure(0, 1)
    circuit.measure(0, 0)

    result = run_ensemble(aer.AerSimulator(), [circuit], {}, shots=8, seed=0)

    assert result.counts == {"10": 8}
    assert result.parity_clbits == (0,)
    assert parity_expectation_value(result.counts, clbits=result.parity_clbits) == 1.0
    assert measurement_mitigation_layout(circuit) == ([0], [0])


@pytest.mark.parametrize("jump", ["break_loop", "continue_loop"])
def test_loop_jump_keeps_reachable_measurement_before_an_unreachable_store(jump):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(1, 2)
    circuit.x(0)
    with circuit.for_loop(range(2)):
        circuit.measure(0, 0)
        getattr(circuit, jump)()
        circuit.store(circuit.clbits[0], False)

    result = run_ensemble(aer.AerSimulator(), [circuit], {}, shots=8, seed=0)

    assert result.counts == {"01": 8}
    assert result.parity_clbits == (0,)
    assert parity_expectation_value(result.counts, clbits=result.parity_clbits) == -1.0


@pytest.mark.parametrize("jump", ["break_loop", "continue_loop"])
def test_loop_store_before_jump_removes_an_overwritten_readout(jump):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(2, 2)
    circuit.measure(0, 0)
    with circuit.for_loop(range(2)):
        circuit.barrier(0)
        circuit.store(circuit.clbits[0], True)
        getattr(circuit, jump)()
    circuit.measure(1, 1)

    result = run_ensemble(aer.AerSimulator(), [circuit], {}, shots=8, seed=0)

    assert result.counts == {"01": 8}
    assert result.parity_clbits == (1,)
    assert parity_expectation_value(result.counts, clbits=result.parity_clbits) == 1.0


@pytest.mark.parametrize("store_before_break", [False, True])
def test_parity_tracks_the_readout_on_each_loop_exit_path(store_before_break):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(2, 3)
    overwritten, condition, measured = circuit.clbits
    circuit.measure(0, overwritten)
    with circuit.for_loop(range(2)):
        circuit.barrier(0)
        with circuit.if_test((condition, 0)):
            if store_before_break:
                circuit.store(overwritten, True)
            circuit.break_loop()
        circuit.store(overwritten, True)
    circuit.measure(1, measured)

    result = run_ensemble(aer.AerSimulator(), [circuit], {}, shots=8, seed=0)

    assert result.counts == ({"001": 8} if store_before_break else {"000": 8})
    assert result.parity_clbits == ((2,) if store_before_break else (0, 2))
    assert parity_expectation_value(result.counts, clbits=result.parity_clbits) == 1.0


def test_exhaustive_loop_jumps_skip_a_measurement_after_the_branches():
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    from qbalance.utils import measurement_mitigation_layout

    circuit = QuantumCircuit(1, 2)
    circuit.store(circuit.clbits[1], True)
    with circuit.for_loop(range(2)):
        with circuit.if_test((circuit.clbits[1], 0)) as otherwise:
            circuit.break_loop()
        with otherwise:
            circuit.continue_loop()
        circuit.measure(0, 1)
    circuit.measure(0, 0)

    result = run_ensemble(aer.AerSimulator(), [circuit], {}, shots=8, seed=0)

    assert result.counts == {"10": 8}
    assert result.parity_clbits == (0,)
    assert parity_expectation_value(result.counts, clbits=result.parity_clbits) == 1.0
    assert measurement_mitigation_layout(circuit) == ([0], [0])


@pytest.mark.parametrize("jump", ["break_loop", "continue_loop"])
@pytest.mark.parametrize("store", ["feedback", "overwrite"])
def test_mthree_ignores_unreachable_store_after_loop_jump(jump, store):
    from qiskit import QuantumCircuit

    from qbalance.utils import measurement_mitigation_layout

    circuit = QuantumCircuit(1, 2)
    measured, extra = circuit.clbits
    circuit.measure(0, measured)
    with circuit.for_loop(range(2)):
        getattr(circuit, jump)()
        if store == "feedback":
            circuit.store(extra, measured)
        else:
            circuit.store(measured, False)

    assert measurement_mitigation_layout(circuit) == ([0], [0])


@pytest.mark.parametrize("store", ["feedback", "overwrite"])
def test_mthree_ignores_store_after_exhaustive_loop_jumps(store):
    from qiskit import QuantumCircuit

    from qbalance.utils import measurement_mitigation_layout

    circuit = QuantumCircuit(1, 3)
    measured, condition, extra = circuit.clbits
    circuit.measure(0, measured)
    with circuit.for_loop(range(2)):
        with circuit.if_test((condition, 0)) as otherwise:
            circuit.break_loop()
        with otherwise:
            circuit.continue_loop()
        if store == "feedback":
            circuit.store(extra, measured)
        else:
            circuit.store(measured, False)

    assert measurement_mitigation_layout(circuit) == ([0], [0])


def test_mthree_allows_read_after_a_definite_loop_store_and_fresh_measurement():
    pytest.importorskip("mthree")
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(1, 2)
    measured, extra = circuit.clbits
    circuit.x(0)
    circuit.measure(0, measured)
    with circuit.for_loop(range(2)):
        circuit.barrier(0)
        circuit.store(measured, False)
        circuit.store(extra, measured)
        circuit.break_loop()
    circuit.measure(0, measured)

    result = run_ensemble(
        aer.AerSimulator(), [circuit], {}, shots=8, seed=0, mthree=True
    )

    assert result.counts == {"01": 8}
    assert result.mthree_error is None
    assert result.mthree_probs == {"01": 1.0}


@pytest.mark.parametrize("iterations", [0, 1])
def test_loop_after_measurement_only_blocks_mitigation_if_reachable(iterations):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    from qbalance.transpile.suppression import apply_measurement_twirling

    circuit = QuantumCircuit(1, 1)
    circuit.x(0)
    circuit.measure(0, 0)
    with circuit.for_loop(range(iterations)):
        circuit.x(0)
    twirled, flips = apply_measurement_twirling(circuit, seed=0)

    result = run_ensemble(
        aer.AerSimulator(),
        [twirled],
        {"measurement_flip_map": flips},
        shots=8,
        seed=0,
        zne_factors=(1, 3),
    )
    assert result.counts == {"1": 8}
    if iterations == 0:
        assert flips == {0: 1}
        assert result.zne_error is None
        assert result.zne_probs == {"1": 1.0}
    else:
        assert flips == {}
        assert result.zne_probs is None
        assert "all measurements are terminal" in result.zne_error


def test_optional_control_flow_store_preserves_possible_readout():
    from qiskit import QuantumCircuit

    from qbalance.utils import measured_output_clbits

    circuit = QuantumCircuit(2, 3)
    circuit.measure(0, 0)
    circuit.measure(1, 2)
    with circuit.if_test((circuit.clbits[1], 0)):
        circuit.store(circuit.clbits[0], True)
    assert measured_output_clbits(circuit) == (0, 2)


def test_parity_ignores_a_measurement_slot_overwritten_in_every_shot():
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(1, 1)
    circuit.measure(0, 0)
    circuit.store(circuit.clbits[0], True)
    result = run_ensemble(aer.AerSimulator(), [circuit], {}, shots=8, seed=0)
    assert result.counts == {"1": 8}
    assert result.parity_clbits == ()
    assert parity_expectation_value(result.counts, clbits=result.parity_clbits) == 1.0


@pytest.mark.parametrize("reader", ["condition", "nested-condition", "store"])
def test_mthree_rejects_measurement_feedback_but_keeps_counts(reader):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(2, 3)
    circuit.x(0)
    circuit.measure(0, 0)
    if reader == "condition":
        with circuit.if_test((circuit.clbits[0], 1)):
            circuit.x(1)
        circuit.measure(1, 1)
    elif reader == "nested-condition":
        with circuit.if_test((circuit.clbits[2], 0)):
            with circuit.if_test((circuit.clbits[0], 1)):
                circuit.x(1)
        circuit.measure(1, 1)
    else:
        circuit.store(circuit.clbits[1], circuit.clbits[0])

    result = run_ensemble(
        aer.AerSimulator(), [circuit], {}, shots=8, seed=0, mthree=True
    )
    assert result.counts == {"011": 8}
    assert result.mthree_probs is None
    assert "measurement feedback" in result.mthree_error


def test_mthree_allows_condition_using_a_bit_that_was_unconditionally_replaced():
    pytest.importorskip("mthree")
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(2, 2)
    circuit.x(0)
    circuit.measure(0, 0)
    circuit.store(circuit.clbits[0], False)
    with circuit.if_test((circuit.clbits[0], 1)):
        circuit.x(1)
    circuit.measure([0, 1], [0, 1])

    result = run_ensemble(
        aer.AerSimulator(), [circuit], {}, shots=8, seed=0, mthree=True
    )
    assert result.counts == {"01": 8}
    assert result.mthree_error is None
    assert result.mthree_probs == {"01": 1.0}


def test_mthree_rejects_a_lossy_projection():
    from qbalance.mitigation.mthree import _KeyLayout

    counts = {"00": 1, "11": 1}
    with pytest.raises(ValueError, match="outside the measurement map vary"):
        _KeyLayout(counts, clbits=[0]).project(counts)


@pytest.mark.parametrize("conditional", [False, True])
def test_mthree_rejects_overwritten_readouts_until_a_fresh_measurement(conditional):
    from qiskit import QuantumCircuit

    from qbalance.utils import measured_qubits_by_clbit

    circuit = QuantumCircuit(1, 2)
    circuit.measure(0, 1)
    if conditional:
        with circuit.if_test((circuit.clbits[0], 0)):
            circuit.store(circuit.clbits[1], True)
    else:
        circuit.store(circuit.clbits[1], True)
    with pytest.raises(ValueError, match="overwrite the last measurement"):
        measured_qubits_by_clbit(circuit)
    circuit.measure(0, 1)
    assert measured_qubits_by_clbit(circuit) == [0]


def test_high_degree_zne_overhead_matches_interpolation_weights():
    factors = list(range(1, 24, 2))
    # In a square fit the analytic Lagrange interpolation weights at zero
    # give a reference independent of the least-squares implementation.
    weights = [
        prod(-x / (point - x) for x in factors if x != point) for point in factors
    ]
    expected = len(factors) * sum(w**2 for w in weights)
    assert zne_sampling_overhead(factors, degree=11) == pytest.approx(
        expected, rel=1e-10
    )
    assert zne_extrapolate_counts(factors, [{"00": 10}] * len(factors), degree=11) == {
        "00": 1.0
    }


def test_zne_overhead_counts_unfolded_run_even_when_it_is_outside_fit(monkeypatch):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(1, 1)
    circuit.h(0)
    circuit.measure(0, 0)
    backend = aer.AerSimulator()
    backend_run = backend.run
    shot_budgets = []

    def record_run(run_input, **options):
        shot_budgets.append(options["shots"])
        return backend_run(run_input, **options)

    monkeypatch.setattr(backend, "run", record_run)
    factors = (3, 5)
    result = run_ensemble(backend, [circuit], {}, shots=64, seed=0, zne_factors=factors)
    assert result.zne_error is None
    assert result.zne_realized_factors == [3.0, 5.0]
    assert shot_budgets == [64, 64, 64]
    # Interpolation at zero gives weights 5/2 and -3/2 for scales 3 and 5.
    assert zne_sampling_overhead(factors) == pytest.approx(
        len(shot_budgets) * ((5 / 2) ** 2 + (-3 / 2) ** 2)
    )


def test_zne_clips_intercept_with_finite_weights_whose_sum_overflows():
    factors = 1 + 2 * np.spacing(1.0) * np.arange(22)
    # Interpolation weights at zero alternate sign for increasing positive
    # factors. Matching them with +/-1 parities gives a huge intercept.
    counts = [{str(index % 2): 1} for index in range(len(factors))]
    assert zne_extrapolate_counts(factors, counts, degree=21) == {"0": 1.0}


@pytest.mark.parametrize("with_missing_class", [False, True])
def test_zne_pools_same_scale_shots_for_distribution_shape(with_missing_class):
    if with_missing_class:
        factors = [1, 3, 3, 5]
        counts = [{"00": 10}, {"01": 7}, {"10": 3}, {"00": 10}]
        expected = {"00": 0.5, "01": 0.35, "10": 0.15}
    else:
        factors = [3, 1, 1, 5]
        counts = [{"00": 10}, {"00": 9}, {"11": 3}, {"11": 10}]
        expected = {"00": 0.75, "11": 0.25}

    assert zne_extrapolate_counts(factors, counts) == pytest.approx(expected)
    counts[1], counts[2] = counts[2], counts[1]
    assert zne_extrapolate_counts(factors, counts) == pytest.approx(expected)


def test_zne_fits_only_selected_classical_outputs():
    counts = [{"0 0": 4, "1 0": 6}, {"0 0": 9, "1 0": 1}]
    assert parity_expectation_value(counts[0]) == pytest.approx(-0.2)
    assert parity_expectation_value(counts[0], clbits=(0,)) == 1.0
    assert zne_extrapolate_counts([1, 3], counts, clbits=(0,)) == pytest.approx(
        {"0 0": 0.4, "1 0": 0.6}
    )


def test_zne_fold_reuses_the_same_classical_variable_declaration():
    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(1, 2, global_phase=0.3)
    circuit.reset(0)
    circuit.x(0)
    flag = circuit.add_var("flag", True)
    circuit.store(circuit.clbits[1], flag)
    circuit.measure(0, 0)

    folded = fold_global(circuit, 3)
    assert list(folded.iter_vars()) == [flag]
    assert folded.global_phase == pytest.approx(0.3)
    assert [entry.operation.name for entry in folded.data] == [
        "reset",
        "x",
        "x",
        "x",
        "store",
        "store",
        "measure",
    ]


def test_zne_keeps_leading_native_initialization_outside_the_fold():
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    from qbalance import StrategySpec
    from qbalance.transpile.pipeline import compile_ensemble

    circuit = QuantumCircuit(2, 2)
    circuit.x(0)
    circuit.initialize("1", [1])
    circuit.x(1)
    circuit.measure([0, 1], [0, 1])
    backend = aer.AerSimulator()
    instances, metrics = compile_ensemble(
        circuit, backend, StrategySpec(optimization_level=0, zne=True)
    )
    assert instances[0].count_ops()["initialize"] == 1

    folded = fold_global(instances[0], 3)
    assert folded.data[0].operation.name == "initialize"
    assert folded.count_ops() == {"initialize": 1, "x": 6, "measure": 2}

    result = run_ensemble(
        backend, instances, metrics, shots=8, seed=0, zne_factors=(1, 3)
    )
    assert result.counts == {"01": 8}
    assert result.zne_error is None
    assert result.zne_probs == {"01": 1.0}


@pytest.mark.parametrize("preparation", ["reset", "initialize"])
def test_zne_preserves_noisy_delays_before_leading_preparation(preparation):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit_aer.noise import NoiseModel, pauli_error

    from qbalance.execution import run_counts
    from qbalance.mitigation.zne import fold_global_for_backend

    circuit = QuantumCircuit(2, 1)
    circuit.delay(7, 1)
    circuit.delay(10, 0)
    if preparation == "reset":
        circuit.reset(0)
    else:
        circuit.initialize("0", [0])
    circuit.x(0)
    circuit.measure(0, 0)

    folded = fold_global(circuit, 3)
    assert [entry.operation.name for entry in folded.data[:2]] == ["delay", preparation]
    delay_wires = [
        folded.find_bit(entry.qubits[0]).index
        for entry in folded.data
        if entry.operation.name == "delay"
    ]
    assert delay_wires == [0, 1, 1, 1]

    noise = NoiseModel()
    noise.add_quantum_error(pauli_error([("X", 1.0)]), "delay", [0])
    backend = aer.AerSimulator(noise_model=noise)
    folded = fold_global_for_backend(circuit, backend, 3)
    assert run_counts(backend, circuit, shots=8, seed_simulator=0) == {"1": 8}
    assert run_counts(backend, folded, shots=8, seed_simulator=0) == {"1": 8}


def test_zne_refuses_initialization_that_resets_an_already_used_wire():
    from qiskit import QuantumCircuit
    from qiskit.circuit.exceptions import CircuitError

    circuit = QuantumCircuit(2, 2)
    circuit.h(0)
    circuit.initialize("10", [0, 1])
    circuit.measure([0, 1], [0, 1])

    with pytest.raises(
        CircuitError, match="Global folding cannot invert an Initialize"
    ):
        fold_global(circuit, 3)


def test_zne_reverses_parameterized_static_loop_iterations():
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter
    from qiskit.quantum_info import Operator
    from qiskit.transpiler import PassManager
    from qiskit.transpiler.passes import UnrollForLoops

    circuit = QuantumCircuit(1, 1, global_phase=0.2)
    index = Parameter("index")
    with circuit.for_loop(range(1, 4), index):
        circuit.rx(index * 0.23, 0)
        circuit.rz(0.3, 0)

    folded = fold_global(circuit, 3)
    assert [list(entry.operation.params[0]) for entry in folded.data] == [
        [1, 2, 3],
        [3, 2, 1],
        [1, 2, 3],
    ]
    unroll = PassManager(UnrollForLoops())
    np.testing.assert_allclose(
        Operator(unroll.run(folded)).data,
        Operator(unroll.run(circuit)).data,
        atol=1e-12,
    )

    circuit.measure(0, 0)
    result = run_ensemble(
        aer.AerSimulator(), [circuit], {}, shots=32, seed=0, zne_factors=(1, 3)
    )
    assert result.zne_error is None
    assert result.zne_realized_factors == [1.0, 3.0]
    assert sum(result.zne_probs.values()) == pytest.approx(1.0)


@pytest.mark.parametrize("seed", [(1 << 63) - 1, 1 << 90])
def test_zne_and_twirl_seeds_survive_signed_backend_limit(seed):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(1, 1)
    circuit.h(0)
    circuit.measure(0, 0)
    result = run_ensemble(
        aer.AerSimulator(),
        [circuit, circuit],
        {"measurement_flip_maps": [{}, {}]},
        shots=32,
        seed=seed,
        zne_factors=(1, 3, 5),
    )
    assert sum(result.counts.values()) == 32
    assert result.zne_error is None
    assert result.zne_realized_factors == [1.0, 3.0, 5.0]


@pytest.mark.parametrize(
    "reference_padding, expected_padding",
    [({}, {}), ({"11 1": 0, "10 0": 0}, {"11 1": 0.0})],
    ids=["absent-keys", "zero-count-keys"],
)
def test_zne_missing_parity_uses_observed_outcomes_and_preserves_fixed_bits(
    reference_padding, expected_padding
):
    # The right register is unwritten and always zero. Odd outcomes were
    # observed at factors 3 and 5, so the fallback should use factor 3.
    factors = [5, 1, 3]
    counts = [
        {"00 0": 5, "10 0": 5},
        {"00 0": 10, **reference_padding},
        {"10 0": 6, "01 0": 4, "00 1": 0},
    ]
    result = zne_extrapolate_counts(factors, counts)
    # Parities (1, -1, 0) at factors (1, 3, 5) give an intercept of 3/4.
    # The odd class gets 1/8 of the mass, split 60/40 as measured at factor 3.
    assert result == pytest.approx(
        {"00 0": 7 / 8, "10 0": 3 / 40, "01 0": 1 / 20, **expected_padding}
    )


@pytest.mark.parametrize("count", [20, 30])
def test_zne_rejects_an_unrepresentable_overhead_without_a_warning(count):
    factors = [10**12 + 2 * i + 1 for i in range(count)]
    with pytest.raises(ValueError, match="numerical range"):
        zne_sampling_overhead(factors, degree=count - 1)


@pytest.mark.parametrize(
    "factors, degree, reason",
    [
        ((1.0, 3.0, float("nan")), 1, "scale must be"),
        ((1.0, 2.0, 3.0), 2, "distinct"),
        ((1.0, 3.0, 5.0), True, "degree must be"),
    ],
    ids=["invalid-late-factor", "duplicate-realized-scales", "invalid-degree"],
)
def test_invalid_zne_plan_runs_only_the_unfolded_circuit(
    monkeypatch, factors, degree, reason
):
    from qiskit import QuantumCircuit
    from qiskit.providers.basic_provider import BasicSimulator

    circuit = QuantumCircuit(1, 1)
    circuit.x(0)
    circuit.measure(0, 0)
    simulator = BasicSimulator()
    original_run = simulator.run
    submissions = []

    def track_run(circuit, **kwargs):
        submissions.append(circuit.count_ops()["x"])
        return original_run(circuit, **kwargs)

    monkeypatch.setattr(simulator, "run", track_run)
    outcome = run_ensemble(
        simulator,
        [circuit],
        {},
        shots=8,
        seed=1,
        zne_factors=factors,
        zne_degree=degree,
    )

    assert submissions == [1]
    assert outcome.counts == {"1": 8}
    assert outcome.zne_realized_factors is None
    assert outcome.zne_probs is None
    assert reason in outcome.zne_error


def test_zne_accepts_a_numpy_sequence_of_factors():
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(1, 1)
    circuit.x(0)
    circuit.measure(0, 0)
    outcome = run_ensemble(
        aer.AerSimulator(),
        [circuit],
        {},
        shots=8,
        seed=1,
        zne_factors=np.array([1.0, 3.0]),
    )

    assert outcome.zne_realized_factors == [1.0, 3.0]
    assert outcome.zne_probs == {"1": 1.0}
    assert outcome.zne_error is None


def test_zne_rebases_inverse_gates_on_basic_simulator(caplog):
    from qiskit import QuantumCircuit
    from qiskit.providers.basic_provider import BasicSimulator

    circuit = QuantumCircuit(2, 2)
    circuit.x(0)
    circuit.csx(0, 1)
    circuit.csx(0, 1)
    circuit.measure(range(2), range(2))
    outcome = run_ensemble(
        BasicSimulator(), [circuit], {}, shots=8, seed=1, zne_factors=(1.0, 3.0)
    )

    assert outcome.counts == {"11": 8}
    assert outcome.zne_error is None
    assert outcome.zne_probs == {"11": 1.0}
    assert "Could not rebase" not in caplog.text


@pytest.mark.parametrize("invalid", [True, 1.5])
def test_ensemble_rejects_nonintegral_shot_splits(invalid):
    with pytest.raises(ValueError, match="shots must be a positive integer"):
        split_shots(invalid, 1)
    with pytest.raises(ValueError, match="instances must be a positive integer"):
        split_shots(2, invalid)
    assert split_shots(np.int64(3), np.int64(2)) == [2, 1]


def test_single_instance_refuses_inconsistent_recorded_flip_maps():
    with pytest.raises(ValueError, match="expected 1 measurement flip maps"):
        instance_flip_maps({"measurement_flip_maps": [{}, {0: 1}]}, 1)


def test_run_counts_only_sends_seed_options_the_backend_supports():
    from qiskit import QuantumCircuit
    from qiskit.providers.basic_provider import BasicSimulator

    from qbalance.execution import run_counts

    circuit = QuantumCircuit(1, 1)
    circuit.x(0)
    circuit.measure(0, 0)
    # BasicSimulator.run takes **kwargs but warns on unsupported options.
    assert run_counts(
        BasicSimulator(), circuit, shots=4, seed_simulator=2, seed_transpiler=3
    ) == {"1": 4}
