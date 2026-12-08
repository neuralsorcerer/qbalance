# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import json
import sys
from importlib.metadata import entry_points
from math import pi
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.circuit.library import RXGate, RZGate, SXGate, UnitaryGate, XGate
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.transpiler import CouplingMap, InstructionDurations, Target
from qiskit.transpiler.preset_passmanagers.builtin_plugins import (
    BasisTranslatorPassManager,
    UnitarySynthesisPassManager,
)
from stevedore import ExtensionManager

from qbalance.benchmarking import matrix
from qbalance.dataset import DATASET_INDEX, CircuitDataset, save_dataset
from qbalance.errors import QBalanceError
from qbalance.execution.ensemble import EnsembleRun
from qbalance.objectives import Objective
from qbalance.strategies import Strategy, StrategySpec
from qbalance.workflow import workload


def test_empty_workload_does_not_warn_about_the_default_objective(tmp_path, caplog):
    dataset = save_dataset(tmp_path / "empty", [])
    with caplog.at_level("WARNING", logger=workload.__name__):
        balanced = (
            workload.Workload.from_dataset(dataset)
            .set_target("fake:generic:2")
            .adjust()
        )

    assert balanced.selections == {}
    assert "Objective term" not in caplog.text


@pytest.mark.parametrize("which_file", ["index", "circuit"])
def test_outputs_cannot_replace_an_input_dataset_file(tmp_path, which_file):
    dataset = save_dataset(tmp_path / "dataset", [QuantumCircuit(1, name="q")])
    filename = DATASET_INDEX if which_file == "index" else dataset.records[0].artifact
    destination = dataset.root / filename
    original = destination.read_bytes()

    with pytest.raises(ValueError, match="source dataset"):
        matrix.run_matrix(
            dataset.root, ["fake:generic:2"], [StrategySpec()], destination
        )
    balanced = workload.BalancedWorkload(dataset, "fake:generic:2", {})
    with pytest.raises(ValueError, match="source dataset"):
        balanced.to_download(destination, overwrite=True)
    assert destination.read_bytes() == original


def test_empty_exception_message_is_reported_as_a_failed_trial(tmp_path, monkeypatch):
    dataset = save_dataset(tmp_path / "dataset", [QuantumCircuit(1, name="q")])

    def fail(*args, **kwargs):
        raise TimeoutError()

    monkeypatch.setattr(workload, "_compile_cached", fail)
    monkeypatch.setattr(matrix, "compile_ensemble", fail)
    with pytest.raises(QBalanceError, match="compile_failed.*TimeoutError"):
        workload.Workload.from_dataset(dataset).set_target("fake:generic:2").adjust(
            strategies=[StrategySpec()]
        )
    path = matrix.run_matrix(
        dataset.root, ["fake:generic:2"], [StrategySpec()], tmp_path / "matrix.json"
    )
    metrics = json.loads(path.read_text(encoding="utf-8"))["results"][0]["metrics"]
    assert metrics == {"compile_error": "TimeoutError"}


def test_matrix_resolves_every_backend_before_starting_trials(tmp_path, monkeypatch):
    dataset = save_dataset(tmp_path / "dataset", [QuantumCircuit(1, name="q")])
    trials = []

    def record_trial(*args, **options):
        trials.append(args)
        return {}

    monkeypatch.setattr(matrix, "_evaluate_trial", record_trial)

    with pytest.raises(QBalanceError, match="Unknown backend kind"):
        matrix.run_matrix(
            dataset.root,
            ["fake:generic:2", "unknown-backend"],
            [StrategySpec()],
            tmp_path / "matrix.json",
            execute=True,
        )

    assert not trials
    assert not (tmp_path / "matrix.json").exists()


@pytest.mark.parametrize(
    "shape, expected",
    [
        ("list", [0, 2, 0]),
        ("strategies", [0, 2, 0]),
        ("results", [0, 2]),
        ("selections", [0, 2]),
    ],
)
def test_matrix_cli_preserves_repeats_only_in_explicit_lists(tmp_path, shape, expected):
    from typer.testing import CliRunner

    from qbalance.cli import app

    circuit = QuantumCircuit(2, name="q")
    circuit.h(0)
    circuit.cx(0, 1)
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    specs = [{"optimization_level": level} for level in (0, 2, 0)]
    payloads = {
        "list": specs,
        "strategies": {"strategies": specs},
        "results": {"results": [{"strategy": spec} for spec in specs]},
        "selections": {
            "selections": {f"q{i}": {"spec": spec} for i, spec in enumerate(specs)}
        },
    }
    strategy_path = tmp_path / "strategies.json"
    strategy_path.write_text(json.dumps(payloads[shape]), encoding="utf-8")
    out = tmp_path / "matrix.json"
    result = CliRunner().invoke(
        app,
        [
            "matrix",
            str(dataset.root),
            "-b",
            "fake:generic:2",
            "--strategies",
            str(strategy_path),
            "-o",
            str(out),
        ],
    )

    assert result.exit_code == 0, result.output or str(result.exception)
    rows = json.loads(out.read_bytes())["results"]
    assert [row["strategy"]["optimization_level"] for row in rows] == expected
    assert all("compile_error" not in row["metrics"] for row in rows)


def test_matrix_checks_the_output_parent_before_starting_trials(tmp_path, monkeypatch):
    dataset = save_dataset(tmp_path / "dataset", [QuantumCircuit(1, name="q")])
    occupied = tmp_path / "file.txt"
    occupied.write_text("keep this", encoding="utf-8")

    def unexpected_trial(*args, **options):
        pytest.fail("a trial started before validating the output directory")

    monkeypatch.setattr(matrix, "_evaluate_trial", unexpected_trial)
    with pytest.raises(OSError):
        matrix.run_matrix(
            dataset.root,
            ["fake:generic:2"],
            [StrategySpec()],
            occupied / "matrix.json",
            execute=True,
        )
    assert occupied.read_text(encoding="utf-8") == "keep this"


def test_matrix_reports_comparable_measured_parity_for_every_path(tmp_path):
    pytest.importorskip("qiskit_aer")
    pytest.importorskip("qiskit_addon_cutting")
    pytest.importorskip("mthree")
    circuit = QuantumCircuit(2, 3, name="measured")
    circuit.x([0, 1])
    circuit.store(circuit.clbits[2], True)
    circuit.measure([0, 1], [0, 1])
    dataset = save_dataset(tmp_path / "dataset", [circuit])

    path = matrix.run_matrix(
        dataset.root,
        ["aer:simulator"],
        [
            StrategySpec(mthree=True, zne=True),
            StrategySpec(cutting=True, max_subcircuit_qubits=1),
        ],
        tmp_path / "matrix.json",
        execute=True,
        shots=16,
        seed=2,
    )

    uncut, cut = [
        row["metrics"]
        for row in json.loads(path.read_text(encoding="utf-8"))["results"]
    ]
    assert uncut["counts"] == {"111": 16}
    assert uncut["parity_clbits"] == [0, 1]
    assert uncut["raw_parity_expval"] == 1.0
    assert uncut["mitigated_parity_expval"] == 1.0
    assert uncut["zne_parity_expval"] == 1.0
    assert cut["cut_parity_expval"] == 1.0


def test_matrix_splits_a_measurement_only_circuit_that_exceeds_device_width(
    tmp_path, monkeypatch
):
    pytest.importorskip("qiskit_addon_cutting")
    from qiskit.providers.basic_provider import BasicSimulator

    # Use a noiseless backend restricted to two qubits for deterministic parity.
    backend = BasicSimulator(
        target=Target.from_configuration(["measure"], num_qubits=2)
    )
    monkeypatch.setattr(matrix, "resolve_backend", lambda spec: backend)
    circuit = QuantumCircuit(5, 4, name="readout")
    circuit.measure([0, 2, 4], [3, 0, 2])
    dataset = save_dataset(tmp_path / "dataset", [circuit])

    path = matrix.run_matrix(
        dataset.root,
        ["basic"],
        [StrategySpec(cutting=True, max_subcircuit_qubits=2)],
        tmp_path / "matrix.json",
        execute=True,
        shots=8,
    )

    metrics = json.loads(path.read_bytes())["results"][0]["metrics"]
    assert metrics["cut_count"] == 0
    assert metrics["subcircuit_widths"] == [2, 1]
    assert metrics["sampling_overhead"] == 1.0
    assert metrics["cut_shots_total"] == 16
    assert metrics["cut_parity_expval"] == 1.0


@pytest.mark.parametrize(
    "counts, error_key", [({}, "exec_error"), ({"1": 4}, "mthree_error")]
)
def test_matrix_preserves_counts_and_attributes_invalid_parity(
    counts, error_key, monkeypatch
):
    monkeypatch.setattr(matrix, "compile_ensemble", lambda *a, **kw: ([object()], {}))
    result = EnsembleRun(counts=counts, mthree_probs={})
    monkeypatch.setattr(matrix, "run_ensemble", lambda *a, **kw: result)

    metrics = matrix._evaluate_trial(
        QuantumCircuit(1),
        object(),
        StrategySpec(mthree=True),
        zne_factors=(),
        execute=True,
        shots=4,
        seed=0,
        profile=False,
    )

    assert metrics["counts"] == counts
    assert "positive total weight" in metrics[error_key]
    assert "mitigated_parity_expval" not in metrics


def test_archive_published_during_export_is_preserved(tmp_path, monkeypatch):
    destination = tmp_path / "work.zip"
    balanced = workload.BalancedWorkload(
        CircuitDataset(tmp_path, []), "fake:generic:2", {}
    )
    save = balanced.save

    def publish_while_staging(content):
        save(content)
        destination.write_bytes(b"other writer")

    monkeypatch.setattr(balanced, "save", publish_while_staging)
    with pytest.raises(FileExistsError):
        balanced.to_download(destination)
    assert destination.read_bytes() == b"other writer"


def test_rankings_mark_one_selection_for_partial_or_duplicate_legacy_history(tmp_path):
    strategy = Strategy(StrategySpec(), {"depth": 4})
    balanced = workload.BalancedWorkload(
        CircuitDataset(tmp_path, []),
        "fake:generic:2",
        {"a": strategy, "b": strategy},
        evaluation_history={"a": [strategy, strategy]},
    )

    ranks = balanced.candidate_rankings()
    assert [row["selected"] for row in ranks["a"]] == [True, False]
    assert [row["original_index"] for row in ranks["a"]] == [0, 1]
    assert len(ranks["b"]) == 1
    assert ranks["b"][0]["selected"] and ranks["b"][0]["original_index"] is None


def test_extreme_finite_objectives_keep_diagnostics_serializable(tmp_path):
    balanced = workload.BalancedWorkload(
        CircuitDataset(tmp_path, []),
        "fake:generic:2",
        {"q": Strategy(StrategySpec(), {"estimated_error": 1e308, "depth": 1e308})},
        baseline_metrics={"q": {"estimated_error": -1e308, "depth": 1e-308}},
        objective=Objective({"estimated_error": 1}),
    )

    diagnostics = balanced.selection_diagnostics()["q"]
    json.dumps(diagnostics, allow_nan=False)
    assert diagnostics["objective_delta"] is None
    assert diagnostics["objective_improved"] is False
    assert diagnostics["metric_deltas"]["estimated_error"]["delta"] is None
    assert diagnostics["metric_deltas"]["estimated_error"]["relative_delta"] == 2
    assert diagnostics["metric_deltas"]["depth"]["relative_delta"] is None
    assert workload._bandit_target(1e308, -1e308) == 2
    assert workload._bandit_target(1e308, 1e-308) is None


def test_objective_terms_cancel_before_scoring_or_comparing_candidates(tmp_path):
    objective = Objective({"first": 1.0, "second": 1.0, "third": -1.0})
    large = 1e308
    selected = {"first": large, "second": large, "third": large}
    baseline = {"first": large, "second": large, "third": large / 2}
    balanced = workload.BalancedWorkload(
        CircuitDataset(tmp_path, []),
        "fake:generic:2",
        {"q": Strategy(StrategySpec(), selected)},
        baseline_metrics={"q": baseline},
        objective=objective,
    )

    assert objective.score(selected) == large
    assert balanced.candidate_rankings()["q"][0]["selection_score"] == large
    diagnostics = balanced.selection_diagnostics()["q"]
    assert diagnostics["objective_delta"] == -large / 2
    assert diagnostics["objective_improved"] is True


def test_width_and_timing_constraints_invalidate_cached_transpilation():
    def fingerprint(width, pulse_alignment):
        target = Target(num_qubits=width, pulse_alignment=pulse_alignment)
        target.add_instruction(XGate())
        return workload._calibration_fingerprint(SimpleNamespace(target=target))

    assert len({fingerprint(3, 1), fingerprint(3, 16), fingerprint(5, 1)}) == 3


def test_changed_legacy_basis_does_not_reuse_the_old_compilation(tmp_path, monkeypatch):
    circuit = QuantumCircuit(1, name="q")
    circuit.x(0)
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    legacy_config = SimpleNamespace(basis_gates=["x"])
    backend = SimpleNamespace(name="legacy", configuration=lambda: legacy_config)
    monkeypatch.setattr(workload, "resolve_backend", lambda _: backend)
    work = workload.Workload.from_dataset(dataset).set_target("legacy")
    spec = StrategySpec(optimization_level=1, routing_method="sabre")

    def depth(cache):
        result = work.adjust(
            strategies=[spec], objective={"depth": 1}, cache_root=tmp_path / cache
        )
        return result.selections["q"].metrics["depth"]

    assert depth("shared") == 1
    legacy_config.basis_gates = ["sx", "rz"]
    fresh_depth = depth("fresh")
    assert fresh_depth > 1
    assert depth("shared") == fresh_depth


def test_failed_legacy_basis_lookup_does_not_match_an_unconstrained_cache(
    tmp_path, monkeypatch
):
    circuit = QuantumCircuit(1, name="q")
    circuit.x(0)
    state = SimpleNamespace(basis=None, fail_once=False)

    def configuration():
        if state.fail_once:
            state.fail_once = False
            raise TimeoutError("temporarily unavailable")
        return SimpleNamespace(basis_gates=state.basis)

    backend = SimpleNamespace(name="legacy", configuration=configuration)
    monkeypatch.setattr(workload, "resolve_backend", lambda _: backend)
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    work = workload.Workload.from_dataset(dataset).set_target("legacy")
    spec = StrategySpec(optimization_level=1, routing_method="sabre")

    def depth(cache):
        result = work.adjust(
            strategies=[spec], objective={"depth": 1}, cache_root=tmp_path / cache
        )
        return result.selections["q"].metrics["depth"]

    assert depth("shared") == 1
    state.basis = ["sx", "rz"]
    state.fail_once = True
    rerun = depth("shared")
    assert rerun == depth("fresh") > 1


def test_changed_legacy_timing_invalidates_cached_dd_padding(tmp_path, monkeypatch):
    circuit = QuantumCircuit(1, 1, name="q")
    circuit.x(0)
    circuit.delay(100, 0, "dt")
    circuit.measure(0, 0)
    backend = SimpleNamespace(
        name="legacy",
        configuration=lambda: SimpleNamespace(basis_gates=["x", "delay", "measure"]),
    )
    monkeypatch.setattr(workload, "resolve_backend", lambda _: backend)
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    work = workload.Workload.from_dataset(dataset).set_target("legacy")
    spec = StrategySpec(dynamical_decoupling=True, dd_sequence="XX")

    def padded(x_ticks, cache):
        backend.instruction_durations = InstructionDurations(
            [("x", [0], x_ticks, "dt"), ("measure", [0], 10, "dt")], dt=1e-9
        )
        result = work.adjust(
            strategies=[spec], objective={"depth": 1}, cache_root=tmp_path / cache
        )
        return result.selections["q"].metrics["dd_applied"]

    assert padded(5, "shared") is True
    assert padded(80, "fresh") is False
    assert padded(80, "shared") is False


@pytest.mark.parametrize("change", ["legacy-readout", "routing-map"])
def test_changed_backend_inputs_invalidate_cached_metrics(
    tmp_path, monkeypatch, change
):
    if change == "legacy-readout":
        circuit = QuantumCircuit(1, 1, name="q")
        circuit.measure(0, 0)
        readout = SimpleNamespace(name="readout_error", value=0.125)
        properties = SimpleNamespace(last_update_date="unchanged", qubits=[[readout]])
        backend = SimpleNamespace(
            name="legacy",
            configuration=lambda: SimpleNamespace(basis_gates=["measure"]),
            properties=lambda: properties,
        )
        spec = StrategySpec(optimization_level=1, routing_method="sabre")
    else:
        circuit = QuantumCircuit(2, 2, name="q")
        circuit.cx(0, 1)
        circuit.measure([0, 1], [0, 1])
        target = GenericBackendV2(4, seed=1).target
        for qubit in range(4):
            target["measure"][(qubit,)].error = 0.1 if qubit < 2 else 0.25
        backend = SimpleNamespace(
            name="routed", target=target, coupling_map=CouplingMap([(0, 1), (1, 0)])
        )
        spec = StrategySpec(
            layout_method="qbalance_noise_aware", routing_method="sabre"
        )
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    monkeypatch.setattr(workload, "resolve_backend", lambda _: backend)
    work = workload.Workload.from_dataset(dataset).set_target("backend")

    def estimated_error(cache):
        result = work.adjust(
            strategies=[spec],
            objective={"estimated_error": 1},
            cache_root=tmp_path / cache,
        )
        return result.selections["q"].metrics["estimated_error"]

    before = estimated_error("shared")
    if change == "legacy-readout":
        readout.value = 0.5
    else:
        backend.coupling_map = CouplingMap([(2, 3), (3, 2)])
    after = estimated_error("fresh")
    assert after > before
    assert estimated_error("shared") == after


@pytest.mark.skipif(
    not hasattr(Target, "has_angle_bounds"), reason="Target lacks angle-bound support"
)
def test_angle_bounded_target_skips_unrestricted_compile_cache(tmp_path, monkeypatch):
    def rz_target(bounds=None):
        target = Target(num_qubits=1)
        target.add_instruction(RZGate(Parameter("theta")), angle_bounds=bounds)
        return target

    backend = SimpleNamespace(name="angles", target=rz_target())
    monkeypatch.setattr(workload, "resolve_backend", lambda _: backend)
    spec = StrategySpec(optimization_level=1, routing_method="sabre")

    def adjust(angle, dataset_name):
        circuit = QuantumCircuit(1, name="q")
        circuit.rz(angle, 0)
        dataset = save_dataset(tmp_path / dataset_name, [circuit], overwrite=True)
        return (
            workload.Workload.from_dataset(dataset)
            .set_target("angles")
            .adjust(strategies=[spec], objective={"depth": 1}, cache_root=tmp_path)
        )

    assert adjust(-pi / 2, "negative").selections["q"].metrics["depth"] == 1
    backend.target = rz_target([(0, 2 * pi)])
    with pytest.raises(QBalanceError, match="compile_failed"):
        adjust(-pi / 2, "negative")
    assert adjust(pi / 2, "positive").selections["q"].metrics["depth"] == 1


def test_target_gate_parameter_change_invalidates_cached_compilation(
    tmp_path, monkeypatch
):
    def target_with_rx(angle):
        target = Target(num_qubits=1)
        target.add_instruction(RXGate(angle))
        target.add_instruction(RZGate(Parameter("rz")))
        target.add_instruction(SXGate())
        return target

    circuit = QuantumCircuit(1, name="q")
    # Both targets can compile this rotation on every supported Qiskit release.
    circuit.rx(pi / 2, 0)
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    backend = SimpleNamespace(name="rx", target=target_with_rx(Parameter("rx")))
    monkeypatch.setattr(workload, "resolve_backend", lambda _: backend)
    work = workload.Workload.from_dataset(dataset).set_target("rx")
    spec = StrategySpec(optimization_level=2)
    compile_circuit = workload.compile_ensemble
    compiled = []

    def record_compile(circuit, **options):
        compiled.append(options["spec"])
        return compile_circuit(circuit, **options)

    monkeypatch.setattr(workload, "compile_ensemble", record_compile)

    def depth(root):
        balanced = work.adjust(
            strategies=[spec], objective={"depth": 1}, cache_root=tmp_path / root
        )
        return balanced.selections["q"].metrics["depth"]

    assert depth("shared") == 1
    assert compiled.count(spec) == 1
    backend.target = target_with_rx(Parameter("rx"))
    assert depth("shared") == 1
    assert compiled.count(spec) == 1

    backend.target = target_with_rx(pi / 2)
    # The cached path must consult the new target and match fresh compilation.
    updated_depth = depth("shared")
    assert compiled.count(spec) == 2
    assert updated_depth == depth("fresh")


def test_target_fingerprint_includes_matrix_parameters():
    def fingerprint(matrix):
        target = Target(num_qubits=1)
        target.add_instruction(UnitaryGate(matrix))
        return workload._calibration_fingerprint(SimpleNamespace(target=target))

    identity = fingerprint(np.eye(2))
    assert identity != "unknown"
    assert identity == fingerprint(np.eye(2))
    assert identity != fingerprint(np.array([[0, 1], [1, 0]]))


@pytest.mark.parametrize(
    "stage, before, after",
    [("scheduling", "asap", "alap"), ("translation", "translator", "synthesis")],
)
def test_backend_stage_plugin_changes_invalidate_workload_cache(
    tmp_path, monkeypatch, stage, before, after
):
    circuit = QuantumCircuit(2, 2, name="q")
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.measure([0, 1], [0, 1])
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    backend = GenericBackendV2(2, seed=0)
    monkeypatch.setattr(workload, "resolve_backend", lambda _: backend)
    work = workload.Workload.from_dataset(dataset).set_target("backend")
    spec = StrategySpec(optimization_level=1, routing_method="sabre")
    plugin = before
    monkeypatch.setattr(
        backend, f"get_{stage}_stage_plugin", lambda: plugin, raising=False
    )

    def adjust(root):
        result = work.adjust(
            strategies=[spec], cache_root=tmp_path / root, profile=True
        )
        return result.selections["q"].metrics["pass_profile"]

    original = adjust("shared")
    assert adjust("shared") == original

    plugin = after
    updated = adjust("shared")
    fresh = adjust("fresh")
    assert [p["name"] for p in updated["passes"]] != [
        p["name"] for p in original["passes"]
    ]
    assert [p["name"] for p in updated["passes"]] == [
        p["name"] for p in fresh["passes"]
    ]
    assert adjust("shared") == updated


def test_transpiler_plugin_upgrade_invalidates_workload_cache(tmp_path, monkeypatch):
    group = "qiskit.transpiler.translation"
    name = "qbalance-audit-translator"
    module_name = "qbalance_audit_translator"
    circuit = QuantumCircuit(2, 2, name="q")
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.measure([0, 1], [0, 1])
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    backend = GenericBackendV2(2, seed=0)
    monkeypatch.setattr(backend, "get_translation_stage_plugin", lambda: name, False)
    monkeypatch.setattr(workload, "resolve_backend", lambda _: backend)
    work = workload.Workload.from_dataset(dataset).set_target("backend")
    spec = StrategySpec(optimization_level=1, routing_method="sabre")

    def install(version):
        site = tmp_path / version
        dist_info = site / f"qbalance_audit_translator-{version}.dist-info"
        dist_info.mkdir(parents=True)
        (dist_info / "METADATA").write_text(
            f"Name: {name}\nVersion: {version}\n", encoding="utf-8"
        )
        (dist_info / "entry_points.txt").write_text(
            f"[{group}]\n{name} = {module_name}:Translator\n",
            encoding="utf-8",
        )
        return site

    def adjust(site, translator, root):
        with monkeypatch.context() as scoped:
            module = ModuleType(module_name)
            module.Translator = translator
            scoped.setitem(sys.modules, module_name, module)
            scoped.syspath_prepend(str(site))
            scoped.setitem(
                ExtensionManager.ENTRY_POINT_CACHE,
                group,
                list(entry_points(group=group)),
            )
            result = work.adjust(
                strategies=[spec], cache_root=tmp_path / root, profile=True
            )
        return result.selections["q"].metrics["pass_profile"]

    old_plugin = install("1.0"), BasisTranslatorPassManager
    new_plugin = install("2.0"), UnitarySynthesisPassManager
    original = adjust(*old_plugin, "shared")
    assert adjust(*old_plugin, "shared") == original
    first_upgrade = adjust(*new_plugin, "shared")
    fresh_upgrade = adjust(*new_plugin, "fresh")
    original_passes = [p["name"] for p in original["passes"]]
    upgrade_passes = [p["name"] for p in fresh_upgrade["passes"]]
    assert upgrade_passes != original_passes
    assert [p["name"] for p in first_upgrade["passes"]] == upgrade_passes
    assert adjust(*new_plugin, "shared") == first_upgrade


def test_workload_passes_the_same_schedule_to_execution_on_cache_hits(
    tmp_path, monkeypatch
):
    circuit = QuantumCircuit(2, 2, name="q")
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.measure([0, 1], [0, 1])
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    backend = GenericBackendV2(2, seed=0)
    monkeypatch.setattr(backend, "get_scheduling_stage_plugin", lambda: "alap", False)
    monkeypatch.setattr(workload, "resolve_backend", lambda _: backend)
    work = workload.Workload.from_dataset(dataset).set_target("backend")
    schedules = []

    def record_run(backend, instances, metrics, *, shots, **options):
        schedules.append(instances[0].op_start_times)
        return EnsembleRun(counts={"00": shots})

    monkeypatch.setattr(workload, "run_ensemble", record_run)
    spec = StrategySpec(optimization_level=1, routing_method="sabre")
    options = {"strategies": [spec], "execute": True, "cache_root": tmp_path / "shared"}
    work.adjust(**options)

    def unexpected_compile(*args, **kwargs):
        pytest.fail("expected the compiled circuit to come from the cache")

    monkeypatch.setattr(workload, "compile_ensemble", unexpected_compile)
    work.adjust(**options)
    assert len(schedules) == 2
    assert schedules[0] == schedules[1]


@pytest.mark.parametrize(
    "seed_options, compile_count",
    [
        ({"seed_transpiler": None}, 2),
        ({"measurement_twirling": True, "seed_suppression": None}, 2),
        ({"pauli_twirling": True, "seed_suppression": None}, 2),
        ({"measurement_twirling": True, "seed_suppression": 0}, 1),
        ({"seed_suppression": None}, 1),
    ],
)
def test_compile_cache_respects_active_random_seeds(
    tmp_path, monkeypatch, seed_options, compile_count
):
    circuit = QuantumCircuit(2, 2, name="q")
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.measure([0, 1], [0, 1])
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    work = workload.Workload.from_dataset(dataset).set_target("fake:generic:2")
    candidate = StrategySpec(optimization_level=2, **seed_options)
    compile_circuit = workload.compile_ensemble
    compiled = []

    def record_compile(circuit, *, spec, **kwargs):
        compiled.append(spec)
        return compile_circuit(circuit, spec=spec, **kwargs)

    monkeypatch.setattr(workload, "compile_ensemble", record_compile)
    for _ in range(2):
        work.adjust(
            strategies=[candidate], objective={"depth": 1}, cache_root=tmp_path / "work"
        )

    assert compiled.count(candidate) == compile_count
    assert len(compiled) == compile_count + 1  # The seeded baseline reused its entry.


def test_circuit_without_a_fingerprint_skips_the_cache(tmp_path, monkeypatch):
    circuit = QuantumCircuit(1)
    circuit.x(0)

    def no_fingerprint(circuit):
        raise ValueError("unserializable circuit")

    def unexpected_entry(*args, **kwargs):
        pytest.fail("a circuit without a fingerprint cannot identify a cache entry")

    monkeypatch.setattr(workload, "fingerprint_circuit", no_fingerprint)
    monkeypatch.setattr(workload, "get_entry", unexpected_entry)
    monkeypatch.setattr(workload, "compile_ensemble", lambda qc, **kwargs: ([qc], {}))
    instances, _ = workload._compile_cached(
        circuit, object(), StrategySpec(), False, tmp_path
    )
    assert instances == [circuit]


def test_unavailable_cache_root_does_not_prevent_workload_adjustment(
    tmp_path, monkeypatch
):
    circuit = QuantumCircuit(1, name="q")
    circuit.x(0)
    dataset = save_dataset(tmp_path / "dataset", [circuit])

    def unavailable(_app):
        raise PermissionError("cache location is unavailable")

    monkeypatch.setattr("qbalance.cache.default_cache_dir", unavailable)
    adjusted = (
        workload.Workload.from_dataset(dataset)
        .set_target("fake:generic:2")
        .adjust(
            strategies=[StrategySpec(optimization_level=1, routing_method="sabre")],
            objective={"depth": 1},
        )
    )
    assert adjusted.selections["q"].metrics["depth"] == 1


def test_failed_calibration_lookup_bypasses_the_compile_cache(tmp_path, monkeypatch):
    dataset = save_dataset(tmp_path / "dataset", [QuantumCircuit(1, name="q")])

    def unavailable():
        raise TimeoutError()

    backend = SimpleNamespace(name="backend", properties=unavailable)
    monkeypatch.setattr(workload, "resolve_backend", lambda name: backend)
    calls = []

    def compile_circuit(circuit, **options):
        calls.append(circuit)
        return [circuit], {"depth": len(calls)}

    monkeypatch.setattr(workload, "compile_ensemble", compile_circuit)
    work = workload.Workload.from_dataset(dataset).set_target("backend")
    for expected in (1, 2):
        result = work.adjust(
            strategies=[StrategySpec(optimization_level=1, routing_method="sabre")],
            objective={"depth": 1},
            cache_root=tmp_path / "cache",
        )
        assert result.selections["q"].metrics["depth"] == expected
    assert not (tmp_path / "cache").exists()


def test_complex_metric_and_score_are_incomparable(tmp_path):
    metrics = {"depth": np.complex128(8 + 1j), "objective_score": np.complex128(3 + 2j)}
    balanced = workload.BalancedWorkload(
        CircuitDataset(tmp_path, []),
        "backend",
        {"q": Strategy(StrategySpec(), metrics)},
        objective=Objective({"depth": 1.0}),
    )
    assert (
        balanced.selection_diagnostics()["q"]["metric_deltas"]["depth"]["selected"]
        is None
    )
    assert balanced.candidate_rankings()["q"][0]["selection_score"] is None
    assert workload._bandit_target(metrics["objective_score"], 1.0) is None
