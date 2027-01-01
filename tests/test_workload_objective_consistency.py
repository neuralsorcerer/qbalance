# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import json
import math
from decimal import Decimal, FloatOperation, localcontext
from enum import IntEnum
from fractions import Fraction
from pathlib import Path
from sys import float_info
from types import SimpleNamespace

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator

from qbalance import _decimal_values
from qbalance.dataset import CircuitDataset, CircuitRecord, save_dataset
from qbalance.diagnostics import distribution
from qbalance.execution.ensemble import EnsembleRun
from qbalance.objectives import Objective
from qbalance.strategies import Strategy, StrategySpec
from qbalance.workflow import workload


@pytest.fixture
def measured_workload(tmp_path):
    circuit = QuantumCircuit(1, 1, name="trial")
    circuit.x(0)
    circuit.measure(0, 0)
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    return workload.Workload.from_dataset(dataset).set_target("fake:generic:2")


@pytest.mark.parametrize("term_name", ["depth", "depth_penalty"])
@pytest.mark.parametrize("baseline_depth,candidate_depth", [(3, 5), (5, 3)])
def test_adjust_compares_custom_objective_terms_in_the_regression_guard(
    measured_workload, monkeypatch, caplog, term_name, baseline_depth, candidate_depth
):
    class TargetDepthObjective(Objective):
        def _terms(self, metrics):
            if "depth" in metrics:
                yield term_name, float((metrics["depth"] - 8) ** 2)

    baseline = StrategySpec(optimization_level=1, routing_method="sabre")
    candidate = StrategySpec(optimization_level=0)

    def compile_for_score(circuit, backend, spec, **options):
        depth = baseline_depth if spec == baseline else candidate_depth
        return [circuit], {"depth": depth}

    monkeypatch.setattr(workload, "_compile_cached", compile_for_score)
    result = measured_workload.adjust(
        objective=TargetDepthObjective({"depth": 1.0}),
        strategies=[candidate],
        allow_regression=False,
    )

    improves = candidate_depth > baseline_depth
    assert result.selections["trial"].spec == (candidate if improves else baseline)
    diagnostics = result.selection_diagnostics()["trial"]
    assert diagnostics["comparable_objective_terms"] == [term_name]
    assert diagnostics["objective_delta"] == (-16.0 if improves else 0.0)
    assert diagnostics["objective_improved"] is True
    assert "no finite contribution" not in caplog.text


@pytest.mark.parametrize("baseline_depth,candidate_depth", [(3, 5), (5, 3)])
def test_regression_guard_compares_terms_reported_by_a_custom_scorer(
    measured_workload, monkeypatch, caplog, baseline_depth, candidate_depth
):
    class TargetDepthObjective(Objective):
        def _score_and_terms(self, metrics):
            distance = float((metrics["depth"] - 8) ** 2)
            return distance, {"target_distance": distance}

    baseline = StrategySpec(optimization_level=1, routing_method="sabre")
    candidate = StrategySpec(optimization_level=0)

    def compile_for_score(circuit, backend, spec, **options):
        depth = baseline_depth if spec == baseline else candidate_depth
        return [circuit], {"depth": depth}

    monkeypatch.setattr(workload, "_compile_cached", compile_for_score)
    result = measured_workload.adjust(
        objective=TargetDepthObjective({"depth": 1.0}),
        strategies=[candidate],
        allow_regression=False,
    )

    improves = candidate_depth > baseline_depth
    assert result.selections["trial"].spec == (candidate if improves else baseline)
    diagnostics = result.selection_diagnostics()["trial"]
    assert diagnostics["comparable_objective_terms"] == ["target_distance"]
    assert diagnostics["objective_delta"] == (-16.0 if improves else 0.0)
    assert "no finite contribution" not in caplog.text


@pytest.mark.parametrize("allow_regression", [False, True])
@pytest.mark.parametrize("two_qubit_ops", [1, 2**56])
def test_adjust_combines_custom_contributions_with_the_same_term_name(
    measured_workload, monkeypatch, allow_regression, two_qubit_ops
):
    class CostObjective(Objective):
        def _terms(self, metrics):
            yield "operation_cost", float(metrics["depth"])
            yield "operation_cost", float(metrics["two_qubit_ops"])
            if "candidate_bonus" in metrics:
                yield "candidate_bonus", metrics["candidate_bonus"]

    baseline = StrategySpec(optimization_level=1, routing_method="sabre")
    candidate = StrategySpec(optimization_level=0)

    def compile_for_score(circuit, backend, spec, **options):
        metrics = {"depth": 2, "two_qubit_ops": two_qubit_ops}
        if spec == candidate:
            metrics.update(depth=5, candidate_bonus=-10.0)
        return [circuit], metrics

    monkeypatch.setattr(workload, "_compile_cached", compile_for_score)
    result = measured_workload.adjust(
        objective=CostObjective({}),
        strategies=[candidate],
        allow_regression=allow_regression,
    )

    diagnostics = result.selection_diagnostics()["trial"]
    expected_spec = candidate if allow_regression else baseline
    assert result.selections["trial"].spec == expected_spec
    assert diagnostics["objective_terms"]["baseline"] == {
        "operation_cost": float(two_qubit_ops + 2)
    }
    assert diagnostics["objective_delta"] == (3.0 if allow_regression else 0.0)
    trial = result.candidate_rankings()["trial"][0]
    assert trial["objective_score"] == float(two_qubit_ops - 5)
    assert trial["objective_terms"] == {
        "operation_cost": float(two_qubit_ops + 5),
        "candidate_bonus": -10.0,
    }


def test_adjust_ranks_exact_custom_integer_contributions(
    measured_workload, tmp_path, monkeypatch
):
    class IntegerCostObjective(Objective):
        def _terms(self, metrics):
            yield "cost", metrics["cost"]
            yield "credit", -(2**53)

    first = StrategySpec(optimization_level=0)
    second = StrategySpec(optimization_level=2)

    def compile_for_score(circuit, backend, spec, **options):
        cost = 2**53 + 1 if spec == first else 2**53
        return [circuit], {"depth": 2, "cost": cost}

    monkeypatch.setattr(workload, "_compile_cached", compile_for_score)
    objective = IntegerCostObjective({})
    result = measured_workload.adjust(objective=objective, strategies=[first, second])

    assert result.selections["trial"].spec == second
    assert objective.score({"cost": 2**53 + 1}) == 1.0
    rankings = result.candidate_rankings()
    assert [row["objective_score"] for row in rankings["trial"]] == [0.0, 1.0]
    assert [row["original_index"] for row in rankings["trial"]] == [1, 0]

    output = tmp_path / "integer-objective"
    result.save(output)
    restored = workload.load_balanced_workload(output)
    assert restored.selections["trial"].spec == second
    assert restored.candidate_rankings() == rankings


@pytest.mark.parametrize(
    ("search", "explicit_score"),
    [("grid", False), ("bandit", False), ("grid", True)],
    ids=["grid", "bandit", "explicit-score"],
)
def test_adjust_refines_custom_objective_ties_before_rounding(
    tmp_path, monkeypatch, search, explicit_score
):
    class ExactCost(Objective):
        def _terms(self, metrics):
            yield "compile_cost", 2**56 + metrics["depth"]

    class ExplicitCost(ExactCost):
        def score(self, metrics):
            return float(2**56)

    circuit = QuantumCircuit(1, 1, name="trial")
    circuit.x(0)
    circuit.x(0)
    circuit.measure(0, 0)
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    source = workload.Workload.from_dataset(dataset).set_target("fake:generic:2")
    deeper = StrategySpec(optimization_level=0)
    shallower = StrategySpec(optimization_level=3)
    objective = ExplicitCost({}) if explicit_score else ExactCost({})
    observations = {}
    observe = workload.BanditSearcher.observe

    def record_observation(searcher, spec, target):
        observations[spec] = target
        return observe(searcher, spec, target)

    monkeypatch.setattr(workload.BanditSearcher, "observe", record_observation)
    result = source.adjust(
        objective=objective,
        strategies=[deeper, shallower],
        search=search,
        cache_root=tmp_path / "cache",
    )
    trials = result.evaluation_history["trial"]
    assert {trial.spec: trial.metrics["depth"] for trial in trials} == {
        deeper: 3,
        shallower: 1,
    }
    winner = deeper if explicit_score else shallower
    assert result.selections["trial"].spec == winner
    rankings = result.candidate_rankings()
    assert [row["objective_score"] for row in rankings["trial"]] == [float(2**56)] * 2
    assert rankings["trial"][0]["spec"] == winner.model_dump()
    assert rankings["trial"][0]["selected"]
    if search == "bandit":
        assert observations == {deeper: 2 / (2**56 + 1), shallower: 0.0}

    output = tmp_path / "results"
    result.save(output)
    assert workload.load_balanced_workload(output).candidate_rankings() == rankings


def test_adjust_preserves_nonfinite_rejections_from_custom_objective(tmp_path):
    class DepthBudget(Objective):
        def score(self, metrics):
            depth = metrics["depth"]
            return math.inf if depth > 1 else 100.0 + depth

    circuit = QuantumCircuit(1, 1, name="trial")
    circuit.x(0)
    circuit.x(0)
    circuit.measure(0, 0)
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    source = workload.Workload.from_dataset(dataset).set_target("fake:generic:2")
    rejected = StrategySpec(optimization_level=0)
    feasible = StrategySpec(optimization_level=3)
    options = {"objective": DepthBudget({"depth": 1}), "cache_root": tmp_path / "cache"}
    result = source.adjust(strategies=[rejected, feasible], **options)

    assert result.selections["trial"].spec == feasible
    rejected_metrics = result.evaluation_history["trial"][0].metrics
    assert rejected_metrics["strategy_failed"] is True
    assert rejected_metrics["objective_score"] == math.inf
    rows = result.candidate_rankings()["trial"]
    assert [(row["original_index"], row["selection_score"]) for row in rows] == [
        (1, 101.0),
        (0, None),
    ]

    output = tmp_path / "results"
    result.save(output)
    restored = workload.load_balanced_workload(output)
    assert restored.candidate_rankings()["trial"] == rows
    assert restored.evaluation_history["trial"][0].metrics["strategy_failed"] is True
    with pytest.raises(workload.QBalanceError, match="no finite objective score"):
        source.adjust(strategies=[rejected], **options)


def test_custom_objective_reports_replay_after_export(tmp_path, monkeypatch):
    class TargetDepthObjective(Objective):
        def _terms(self, metrics):
            if "depth" in metrics:
                yield "depth_penalty", float((metrics["depth"] - 4) ** 2)

    circuit = QuantumCircuit(1, 1, name="trial")
    circuit.x(0)
    circuit.x(0)
    circuit.measure(0, 0)
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    source = workload.Workload.from_dataset(dataset).set_target("fake:generic:2")
    selected = StrategySpec(optimization_level=0)
    result = source.adjust(
        objective=TargetDepthObjective({"depth": 1.0}),
        strategies=[StrategySpec(optimization_level=2), selected],
        allow_regression=False,
        cache_root=tmp_path / "cache",
    )

    diagnostics = result.selection_diagnostics()
    rankings = result.candidate_rankings()
    summary = result.summary()
    assert result.selections["trial"].spec == selected
    assert diagnostics["trial"]["objective_delta"] == -8.0
    assert rankings["trial"][0]["objective_terms"] == {"depth_penalty": 1.0}

    copy_artifact = workload.shutil.copy2

    def copy_after_editing_metrics(source, destination):
        result.selections["trial"].metrics["depth"] = 40
        return copy_artifact(source, destination)

    output = tmp_path / "custom"
    with monkeypatch.context() as patch:
        patch.setattr(workload.shutil, "copy2", copy_after_editing_metrics)
        result.save(output)

    restored = workload.load_balanced_workload(output)
    restored.selection_diagnostics()["trial"]["objective_terms"]["selected"].clear()
    restored.candidate_rankings()["trial"][0]["objective_terms"].clear()
    assert restored.selection_diagnostics() == diagnostics
    assert restored.candidate_rankings() == rankings
    assert restored.summary() == summary

    reexport = tmp_path / "reexport"
    restored.save(reexport)
    replayed = workload.load_balanced_workload(reexport)
    assert replayed.selection_diagnostics() == diagnostics
    assert replayed.candidate_rankings() == rankings
    assert (reexport / "summary.txt").read_text(encoding="utf-8") == summary + "\n"

    replayed.selections["trial"].metrics["depth"] = 7
    fallback = replayed.selection_diagnostics()["trial"]
    assert fallback["objective_terms"]["selected"] == {"depth": 7.0}
    assert fallback["selected_objective_score"] == 7.0


@pytest.mark.parametrize("has_contribution", [True, False])
def test_adjust_distinguishes_out_of_range_custom_group_totals_from_missing_terms(
    measured_workload, tmp_path, has_contribution
):
    class CancelingObjective(Objective):
        def _terms(self, metrics):
            if has_contribution and "depth" in metrics:
                yield "cost", 1e308
                yield "cost", 1e308
                yield "rebate", -1e308
                yield "rebate", -1e308

    objective = CancelingObjective({"depth": 1.0})
    candidate = StrategySpec(optimization_level=0)
    assert objective.score({"depth": 2}) == 0.0

    def adjust():
        return measured_workload.adjust(
            objective=objective,
            strategies=[candidate],
            cache_root=tmp_path / "cache",
            allow_regression=False,
        )

    if not has_contribution:
        with pytest.raises(workload.QBalanceError, match="no finite objective score"):
            adjust()
        return

    result = adjust()

    assert result.selections["trial"].spec == candidate
    row = result.candidate_rankings()["trial"][0]
    assert row["selection_score"] == row["objective_score"] == 0.0
    assert row["objective_terms"] == {}
    diagnostics = result.selection_diagnostics()["trial"]
    assert diagnostics["selected_objective_score"] == 0.0
    assert diagnostics["comparable_objective_terms"] == ["cost", "rebate"]
    assert diagnostics["objective_delta"] == 0.0

    output = tmp_path / "results"
    result.save(output)
    restored = workload.load_balanced_workload(output)
    assert restored.selection_diagnostics()["trial"] == diagnostics
    assert restored.candidate_rankings()["trial"][0] == row


@pytest.mark.parametrize("allow_regression", [True, False])
def test_guard_compares_exact_custom_totals_outside_the_display_range(
    tmp_path, allow_regression
):
    class CostObjective(Objective):
        def _terms(self, metrics):
            yield "cost", 1e308
            yield "cost", 1e308
            yield "cost", float(metrics["depth"])
            yield "rebate", -1e308
            yield "rebate", -1e308

    circuit = QuantumCircuit(1, 1, name="trial")
    circuit.x(0)
    circuit.x(0)
    circuit.measure(0, 0)
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    source = workload.Workload.from_dataset(dataset).set_target("fake:generic:2")
    candidate = StrategySpec(optimization_level=0)
    result = source.adjust(
        objective=CostObjective({"depth": 1.0}),
        strategies=[candidate],
        allow_regression=allow_regression,
        cache_root=tmp_path / "cache",
    )

    selection = result.selections["trial"]
    assert (selection.spec == candidate) == allow_regression
    assert (
        selection.metrics.get("selected_by_regression_guard", False) != allow_regression
    )
    diagnostics = result.selection_diagnostics()["trial"]
    assert diagnostics["objective_terms"] == {"baseline": {}, "selected": {}}
    assert diagnostics["comparable_objective_terms"] == ["cost", "rebate"]
    assert diagnostics["objective_delta"] == (2.0 if allow_regression else 0.0)
    assert diagnostics["objective_improved"] is not allow_regression


def test_saved_custom_mean_uses_original_contributions_and_verifies_reports(tmp_path):
    class IntegerCostObjective(Objective):
        def _terms(self, metrics):
            cost = metrics.get("cost")
            if isinstance(cost, np.integer):
                yield "cost", int(cost)

    names = ("first", "second")
    dataset = save_dataset(
        tmp_path / "dataset", [QuantumCircuit(1, name=name) for name in names]
    )
    spec = StrategySpec()
    result = workload.BalancedWorkload(
        dataset,
        "fake:generic:2",
        {
            name: Strategy(spec, {"depth": 2, "cost": np.int64(cost)})
            for name, cost in zip(names, (2**54 + 2, -(2**54)))
        },
        baseline_metrics={name: {"depth": 2, "cost": np.int64(0)} for name in names},
        objective=IntegerCostObjective({"depth": 1.0}),
    )
    diagnostics = result.selection_diagnostics()
    assert sum(row["objective_delta"] for row in diagnostics.values()) == 0.0

    output = tmp_path / "custom"
    result.save(output)
    restored = workload.load_balanced_workload(output)
    assert restored.selection_diagnostics() == diagnostics
    assert "objective deltas: mean=1 improved=1/2 unchanged=0/2" in restored.summary()

    path = output / "results.json"
    payload = json.loads(path.read_bytes())
    payload["selections"]["first"]["metrics"]["depth"] = 3
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="objective replay digest"):
        workload.load_balanced_workload(output)
    payload["selections"]["first"]["metrics"]["depth"] = 2

    row = payload["candidate_rankings"]["first"][0]
    assert row["original_index"] is None
    row["original_index"] = float("nan")
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="objective replay data"):
        workload.load_balanced_workload(output)
    row["original_index"] = None

    payload["candidate_rankings"]["first"][0]["objective_terms"]["cost"] = 0.0
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="objective replay digest"):
        workload.load_balanced_workload(output)

    del payload["objective_replay"]
    path.write_text(json.dumps(payload), encoding="utf-8")
    legacy = workload.load_balanced_workload(output)
    assert legacy.selection_diagnostics()["first"]["objective_terms"]["selected"] == {
        "depth": 2.0
    }
    assert legacy.candidate_rankings()["first"][0]["objective_terms"] == {"depth": 2.0}


def test_custom_objective_replay_detects_edits_below_saved_precision(
    measured_workload, tmp_path
):
    original = 0.5
    edited = np.nextafter(np.longdouble(original), np.longdouble(1))
    if float(edited) != original:
        pytest.skip("longdouble has the same precision as float")

    class CustomObjective(Objective):
        def _terms(self, metrics):
            yield "custom", metrics["estimated_error"] * 2.0

    result = workload.BalancedWorkload(
        measured_workload.dataset,
        "fake:generic:2",
        {"trial": Strategy(StrategySpec(), {"estimated_error": original})},
        baseline_metrics={"trial": {"estimated_error": original}},
        objective=CustomObjective({"estimated_error": 1.0}),
    )
    output = tmp_path / "objective"
    result.save(output)
    restored = workload.load_balanced_workload(output)
    archived = restored.selection_diagnostics()["trial"]
    assert archived["objective_terms"]["selected"] == {"custom": 1.0}

    restored.selections["trial"].metrics["estimated_error"] = edited
    diagnostics = restored.selection_diagnostics()["trial"]
    delta = float(edited - original)
    assert diagnostics["objective_terms"]["selected"] == {"estimated_error": original}
    assert diagnostics["objective_delta"] == delta
    assert diagnostics["metric_deltas"]["estimated_error"]["delta"] == delta
    assert diagnostics["objective_improved"] is False
    row = restored.candidate_rankings()["trial"][0]
    assert row["objective_terms"] == {"estimated_error": original}

    reexport = tmp_path / "edited"
    restored.save(reexport)
    payload = json.loads((reexport / "results.json").read_bytes())
    assert "objective_replay" not in payload
    assert payload["selection_diagnostics"]["trial"]["objective_delta"] == 0.0


def test_adjust_preserves_the_backend_used_when_retargeted_during_selection(
    measured_workload, tmp_path
):
    original = measured_workload.backend_spec
    replacement = "fake:generic:3"

    def candidates():
        measured_workload.backend_spec = replacement
        yield StrategySpec(optimization_level=0)

    result = measured_workload.adjust(
        objective={"depth": 1},
        strategies=candidates(),
        cache_root=tmp_path / "cache",
    )

    assert measured_workload.backend_spec == replacement
    assert result.backend_spec == original
    output = tmp_path / "balanced"
    result.save(output)
    assert workload.load_balanced_workload(output).backend_spec == original


def test_adjust_keys_cache_after_an_explicit_strategy_iterator(tmp_path, monkeypatch):
    from qiskit.providers.fake_provider import GenericBackendV2

    circuit = QuantumCircuit(1, name="probe")
    circuit.x(0)
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    backend = GenericBackendV2(1, basis_gates=["x"], seed=0)
    monkeypatch.setattr(workload, "resolve_backend", lambda _: backend)
    work = workload.Workload.from_dataset(dataset).set_target("refreshable")
    spec = StrategySpec(optimization_level=1, routing_method="sabre")
    calibration = backend.target["x"][(0,)]
    calibration.error = 0.125
    compile_ensemble = workload.compile_ensemble
    compiled = []

    def record_compile(*args, **kwargs):
        compiled.append(kwargs["spec"])
        return compile_ensemble(*args, **kwargs)

    monkeypatch.setattr(workload, "compile_ensemble", record_compile)

    def estimated_error(strategies):
        result = work.adjust(
            strategies=strategies,
            objective={"estimated_error": 1},
            cache_root=tmp_path / "cache",
        )
        return result.selections["probe"].metrics["estimated_error"]

    def refreshed_strategies():
        calibration.error = 0.5
        yield spec

    assert estimated_error([spec]) == pytest.approx(0.125)
    assert estimated_error([spec]) == pytest.approx(0.125)
    assert compiled == [spec]
    assert estimated_error(refreshed_strategies()) == pytest.approx(0.5)
    assert compiled == [spec, spec]


def test_compile_cache_fingerprint_keeps_legacy_qubit_calibration_units():
    def fingerprint(unit):
        first_qubit = [SimpleNamespace(name="T1", value=30, unit=unit)]
        calibration = SimpleNamespace(qubits=[first_qubit])
        backend = SimpleNamespace(properties=lambda: calibration)
        return workload._calibration_fingerprint(backend)

    assert fingerprint("us") not in ("unknown", "none")
    assert fingerprint("us") != fingerprint("ms")


def test_compile_cache_fingerprint_distinguishes_isometry_ancilla_requirements():
    from qiskit.circuit.library import Isometry
    from qiskit.transpiler import InstructionProperties, Target

    def fingerprint(clean, dirty):
        target = Target(num_qubits=2)
        target.add_instruction(
            Isometry([0, 1], clean, dirty),
            {(1, 0): InstructionProperties(error=0.23)},
        )
        return workload._calibration_fingerprint(SimpleNamespace(target=target))

    clean = fingerprint(1, 0)
    dirty = fingerprint(0, 1)
    assert clean not in ("unknown", "none")
    assert dirty not in ("unknown", "none")
    assert clean == fingerprint(1, 0)
    assert clean != dirty


@pytest.mark.parametrize("runtime", ["baseline", "mitigation"])
def test_adjust_refreshes_compile_cache_identity_after_execution(
    measured_workload, monkeypatch, tmp_path, runtime
):
    from qiskit.providers.fake_provider import GenericBackendV2

    backend = GenericBackendV2(1, basis_gates=["x"], seed=0)
    backend.target["measure"][(0,)].error = 0.0
    calibration = backend.target["x"][(0,)]
    candidate = StrategySpec(optimization_level=0)
    mitigated = StrategySpec(optimization_level=0, mthree=True)
    monkeypatch.setattr(workload, "resolve_backend", lambda _: backend)

    def run_ensemble(backend, instances, metrics, *, shots, mthree, **options):
        calibration.error = 0.5
        probs = {"1": 1.0} if mthree else None
        return EnsembleRun({"1": shots}, mthree_probs=probs)

    fingerprint = workload._calibration_fingerprint
    fingerprints = []

    def record_fingerprint(provider):
        fingerprints.append(calibration.error)
        return fingerprint(provider)

    monkeypatch.setattr(workload, "run_ensemble", run_ensemble)
    monkeypatch.setattr(workload, "_calibration_fingerprint", record_fingerprint)

    def estimated_error(cache, refresh):
        calibration.error = 0.125
        fingerprints.clear()
        result = measured_workload.adjust(
            objective={"estimated_error": 1},
            strategies=(
                [mitigated, candidate]
                if refresh and runtime == "mitigation"
                else [candidate]
            ),
            execute=refresh and runtime == "baseline",
            cache_root=tmp_path / cache,
        )
        trial = next(
            item
            for item in result.evaluation_history["trial"]
            if item.spec == candidate
        )
        return trial.metrics["estimated_error"]

    assert estimated_error("shared", refresh=False) == pytest.approx(0.125)
    assert fingerprints == [0.125]
    assert estimated_error("shared", refresh=True) == pytest.approx(0.5)
    assert fingerprints == [0.125, 0.5]

    # A cold evaluation must publish under the refreshed calibration as well.
    assert estimated_error("fresh", refresh=True) == pytest.approx(0.5)
    assert estimated_error("fresh", refresh=False) == pytest.approx(0.125)
    assert fingerprints == [0.125]


def test_adjust_resolves_relative_dataset_before_strategy_iteration(
    tmp_path, monkeypatch
):
    authored = QuantumCircuit(1, name="trial")
    authored.x(0)
    original = tmp_path / "original"
    alternate = tmp_path / "alternate"
    source = save_dataset(original / "dataset", [authored])
    save_dataset(alternate / "dataset", [QuantumCircuit(1, name="trial")])
    monkeypatch.chdir(original)
    dataset = CircuitDataset(
        Path("dataset"), [CircuitRecord("trial", source.records[0].artifact, "qpy")]
    )

    def candidates():
        monkeypatch.chdir(alternate)
        yield StrategySpec(optimization_level=0)

    adjusted = (
        workload.Workload.from_dataset(dataset)
        .set_target("fake:generic:2")
        .adjust(
            objective={"depth": 1},
            strategies=candidates(),
            cache_root=tmp_path / "cache",
        )
    )

    assert adjusted.selections["trial"].metrics["depth"] == authored.depth()
    assert adjusted.dataset.root == source.root
    assert dataset.root == Path("dataset")
    output = tmp_path / "balanced"
    adjusted.save(output)
    assert workload.load_balanced_workload(output).dataset.load_circuits() == [authored]


@pytest.mark.parametrize("artifact_format", ["qpy", "qasm"])
def test_save_anchors_dataset_before_custom_scoring(
    tmp_path, monkeypatch, artifact_format
):
    original = tmp_path / "original"
    alternate = tmp_path / "alternate"
    original.mkdir()
    alternate.mkdir()
    if artifact_format == "qpy":
        authored = QuantumCircuit(1, name="trial")
        authored.x(0)
        other = QuantumCircuit(1, name="trial")
        other.z(0)
        source = save_dataset(original / "dataset", [authored])
        save_dataset(alternate / "dataset", [other])
        dataset = CircuitDataset(
            Path("dataset"), [CircuitRecord("trial", source.records[0].artifact, "qpy")]
        )
    else:
        source_dir = tmp_path / "dataset"
        source_dir.mkdir()
        (source_dir / "trial.qasm").write_text(
            'OPENQASM 2.0; include "qelib1.inc"; include "rotation.inc"; '
            "qreg q[1]; rotate q[0];",
            encoding="utf-8",
        )
        (original / "rotation.inc").write_text(
            "gate rotate a { x a; }", encoding="utf-8"
        )
        (alternate / "rotation.inc").write_text(
            "gate rotate a { z a; }", encoding="utf-8"
        )
        dataset = CircuitDataset(
            source_dir, [CircuitRecord("trial", "trial.qasm", "qasm")]
        )

    class MovingObjective(Objective):
        def _terms(self, metrics):
            monkeypatch.chdir(alternate)
            yield from super()._terms(metrics)

    monkeypatch.chdir(original)
    [expected] = dataset.load_circuits()
    balanced = workload.BalancedWorkload(
        dataset,
        "fake:generic:2",
        {"trial": Strategy(StrategySpec(), {"depth": 1})},
        baseline_metrics={"trial": {"depth": 1}},
        objective=MovingObjective({"depth": 1}),
    )
    output = tmp_path / "balanced"
    balanced.save(output)

    assert Path.cwd() == alternate
    [restored] = workload.load_balanced_workload(output).dataset.load_circuits()
    assert Operator(restored).equiv(Operator(expected))


def test_adjust_preserves_the_callers_qasm_include_directory(tmp_path, monkeypatch):
    original = tmp_path / "original"
    alternate = tmp_path / "alternate"
    source = tmp_path / "dataset"
    for folder in (original, alternate, source):
        folder.mkdir()
    filename = "rotation.inc"
    include = original / filename
    include.write_text("gate rotate a { x a; }", encoding="utf-8")
    (alternate / filename).write_text("gate rotate a { }", encoding="utf-8")
    (source / filename).write_text("gate rotate a { z a; }", encoding="utf-8")
    (source / "trial.qasm").write_text(
        'OPENQASM 2.0; include "qelib1.inc"; include "rotation.inc"; '
        "qreg q[1]; rotate q[0];",
        encoding="utf-8",
    )
    dataset = CircuitDataset(source, [CircuitRecord("trial", "trial.qasm", "qasm")])
    monkeypatch.chdir(original)
    authored = dataset.load_circuits()

    def candidates():
        monkeypatch.chdir(alternate)
        yield StrategySpec(optimization_level=0)

    adjusted = (
        workload.Workload.from_dataset(dataset)
        .set_target("fake:generic:2")
        .adjust(
            objective={"depth": 1},
            strategies=candidates(),
            cache_root=tmp_path / "cache",
        )
    )
    assert adjusted.selections["trial"].metrics["depth"] == 1
    assert adjusted.dataset.load_circuits() == authored
    with pytest.raises(ValueError, match="belongs to the source dataset"):
        adjusted.to_download(include, overwrite=True)

    output = tmp_path / "balanced"
    adjusted.save(output)
    replay = workload.load_balanced_workload(output).dataset
    assert replay.records[0].format == "qpy"
    (restored,) = replay.load_circuits()
    assert restored.data[0].operation.definition.count_ops() == {"x": 1}


@pytest.mark.parametrize(
    ("metric", "baseline", "candidate", "weight", "relative_change"),
    [
        ("depth", 2**53, 2**53 + 1, 1.0, 2.0**-53),
        ("estimated_error", 0.25, 0.5, math.ulp(0.0), 1.0),
        (
            "estimated_error",
            Decimal("0.5"),
            Decimal("0.5000000000000000001"),
            1.0,
            2e-19,
        ),
    ],
    ids=["large-depth", "subnormal-score", "decimal-measurement"],
)
def test_bandit_observes_relative_change_before_rounding_objective_scores(
    measured_workload, monkeypatch, metric, baseline, candidate, weight, relative_change
):
    monkeypatch.setattr(workload, "resolve_backend", lambda _: SimpleNamespace())
    candidate_spec = StrategySpec(optimization_level=0)

    def compile_candidate(circuit, backend, spec, **options):
        value = candidate if spec == candidate_spec else baseline
        return [circuit], {metric: value}

    observations = []

    def observe(searcher, spec, score):
        observations.append((spec, score))

    monkeypatch.setattr(workload, "_compile_cached", compile_candidate)
    monkeypatch.setattr(workload.BanditSearcher, "observe", observe)

    result = measured_workload.adjust(
        objective={metric: weight}, search="bandit", strategies=[candidate_spec]
    )

    assert result.baseline_metrics["trial"]["objective_score"] == (
        result.selections["trial"].metrics["objective_score"]
    )
    assert observations == [(candidate_spec, relative_change)]


@pytest.mark.parametrize("allow_regression", [False, True])
def test_selected_flip_maps_are_independent_from_evaluation_evidence(
    measured_workload, tmp_path, allow_regression
):
    candidate = StrategySpec(
        optimization_level=0, measurement_twirling=True, num_twirls=4
    )
    result = measured_workload.adjust(
        objective={"depth": 1},
        strategies=[candidate],
        allow_regression=allow_regression,
        cache_root=tmp_path / "cache",
    )
    selected = result.selections["trial"]
    if allow_regression:
        assert selected.spec == candidate
        evidence = result.evaluation_history["trial"][0].metrics
    else:
        assert selected.metrics["selected_by_regression_guard"] is True
        evidence = result.baseline_metrics["trial"]

    flip_map = evidence["measurement_flip_maps"][0]
    expected = dict(flip_map)
    selected.metrics["measurement_flip_maps"][0][0] = 1 - flip_map.get(0, 0)

    assert flip_map == expected


@pytest.mark.parametrize("archive", [False, True], ids=["directory", "zip"])
def test_export_rejects_an_empty_backend_spec_without_replacing_output(
    measured_workload, tmp_path, archive
):
    balanced = workload.BalancedWorkload(
        measured_workload.dataset,
        "fake:generic:2",
        {"trial": Strategy(StrategySpec(), {"depth": 2})},
    )
    destination = tmp_path / ("output.zip" if archive else "output")
    publish = balanced.to_download if archive else balanced.save
    publish(destination)
    results = destination if archive else destination / "results.json"
    before = results.read_bytes()

    balanced.backend_spec = ""
    with pytest.raises(ValueError, match="non-empty backend_spec"):
        publish(destination, overwrite=True)

    assert results.read_bytes() == before


@pytest.mark.parametrize("baseline_fails", [False, True])
def test_failed_baseline_is_incomparable_in_objective_reports(
    measured_workload, tmp_path, monkeypatch, baseline_fails
):
    monkeypatch.setattr(
        workload, "resolve_backend", lambda spec: SimpleNamespace(name="backend")
    )

    def compile_circuit(circuit, backend, spec, **options):
        return [spec], {"depth": 2 if spec.optimization_level == 1 else 4}

    def run_circuit(backend, instances, metrics, **options):
        if baseline_fails and instances[0].optimization_level == 1:
            raise TimeoutError("backend timed out")
        return EnsembleRun({"1": 20})

    monkeypatch.setattr(workload, "_compile_cached", compile_circuit)
    monkeypatch.setattr(workload, "run_ensemble", run_circuit)
    candidate = StrategySpec(optimization_level=3)
    result = measured_workload.adjust(
        objective={"depth": 1.0},
        strategies=[candidate],
        execute=True,
        allow_regression=False,
    )
    diagnostics = result.selection_diagnostics()["trial"]
    if baseline_fails:
        assert result.selections["trial"].spec == candidate
        assert result.baseline_metrics["trial"]["strategy_failed"] is True
        assert diagnostics["baseline_objective_score"] is None
        assert diagnostics["selected_objective_score"] == 4.0
        assert diagnostics["objective_delta"] is None
        assert diagnostics["objective_improved"] is None
        assert diagnostics["comparable_objective_terms"] == []
        assert diagnostics["objective_terms"]["baseline"] == {"depth": 2.0}
        assert diagnostics["metric_deltas"]["depth"]["delta"] == 2.0
        assert "objective deltas:" not in result.summary()
    else:
        assert result.selections["trial"].spec.optimization_level == 1
        assert diagnostics["baseline_objective_score"] == 2.0
        assert diagnostics["objective_delta"] == 0.0
        assert diagnostics["objective_improved"] is True
        assert "unchanged=1/1" in result.summary()

    output = tmp_path / "results"
    result.save(output)
    assert workload.load_balanced_workload(output).selection_diagnostics() == {
        "trial": diagnostics
    }


def test_generated_score_is_excluded_from_objective_terms(
    measured_workload, tmp_path, caplog
):
    weights = {"depth": 1.0, "objective_score": 1.0}
    with caplog.at_level("WARNING", logger=workload.__name__):
        result = measured_workload.adjust(
            objective=weights,
            strategies=[StrategySpec(optimization_level=0)],
            cache_root=tmp_path / "cache",
        )

    assert "'objective_score'" in caplog.text
    assert "'depth'" not in caplog.text
    metrics = result.selections["trial"].metrics
    assert metrics["objective_score"] == metrics["depth"]
    rank = result.candidate_rankings()["trial"][0]
    assert rank["objective_score"] == rank["selection_score"] == metrics["depth"]
    assert rank["objective_terms"] == {"depth": metrics["depth"]}
    diagnostics = result.selection_diagnostics()["trial"]
    assert diagnostics["objective_terms"]["selected"] == rank["objective_terms"]
    assert diagnostics["comparable_objective_terms"] == ["depth"]

    output = tmp_path / "results"
    result.save(output)
    reloaded = workload.load_balanced_workload(output)
    assert reloaded.objective.weights == weights
    assert reloaded.candidate_rankings() == result.candidate_rankings()
    assert reloaded.selection_diagnostics() == result.selection_diagnostics()


@pytest.mark.parametrize("weight", [np.array(2.0), Decimal("2.0")])
def test_workload_saves_an_objective_with_float_coercible_weights(
    measured_workload, tmp_path, weight
):
    result = measured_workload.adjust(
        objective={"depth": weight},
        strategies=[StrategySpec(optimization_level=0)],
        cache_root=tmp_path / "cache",
    )

    output = tmp_path / "results"
    result.save(output)
    restored = workload.load_balanced_workload(output)
    assert restored.objective.weights == {"depth": 2.0}
    assert restored.selection_diagnostics() == result.selection_diagnostics()
    assert restored.candidate_rankings() == result.candidate_rankings()


@pytest.mark.parametrize(
    "weight",
    [Decimal("NaN"), Decimal("1e400"), Fraction(10**400)],
    ids=["decimal-nan", "decimal-overflow", "fraction-overflow"],
)
def test_workload_saves_an_objective_with_unusable_numeric_weights(
    measured_workload, tmp_path, weight
):
    objective = Objective({"depth": 2.0, "estimated_error": weight, "note": "skipped"})
    result = measured_workload.adjust(
        objective=objective,
        strategies=[StrategySpec(optimization_level=0)],
        cache_root=tmp_path / "cache",
    )
    assert result.objective.weights["estimated_error"] is weight

    output = tmp_path / "results"
    result.save(output)
    restored = workload.load_balanced_workload(output)
    assert restored.objective.weights == {
        "depth": 2.0,
        "estimated_error": None,
        "note": "skipped",
    }
    assert restored.selection_diagnostics() == result.selection_diagnostics()
    assert restored.candidate_rankings() == result.candidate_rankings()


def test_ranking_matches_evaluated_selection_before_and_after_save(
    measured_workload, tmp_path
):
    spec = StrategySpec()
    selected = Strategy(
        spec,
        {"depth": 2, "profile": (1, float("nan")), "flip_map": {0: 1}},
    )
    evaluated = Strategy(
        spec,
        {"depth": 2, "profile": [1, float("nan")], "flip_map": {"0": 1}},
    )
    result = workload.BalancedWorkload(
        measured_workload.dataset,
        "fake:generic:2",
        {"trial": selected},
        objective=Objective({"depth": 1}),
        evaluation_history={"trial": [evaluated]},
    )

    rows = result.candidate_rankings()["trial"]
    assert len(rows) == 1
    assert rows[0]["selected"] is True
    assert rows[0]["original_index"] == 0

    output = tmp_path / "results"
    result.save(output)
    assert workload.load_balanced_workload(output).candidate_rankings()["trial"] == rows


def test_ranking_matches_equivalent_measurement_flip_maps(measured_workload, tmp_path):
    spec = StrategySpec(measurement_twirling=True)
    selected = Strategy(
        spec,
        {
            "depth": 2,
            "measurement_flip_map": {0: 1},
            "measurement_flip_maps": [{0: 1}],
        },
    )
    equivalent = Strategy(
        spec,
        {
            "depth": 2,
            "measurement_flip_map": {"00": 3},
            "measurement_flip_maps": ({"00": "5"},),
        },
    )
    unflipped = Strategy(
        spec, {"depth": 2, "measurement_flip_map": {}, "measurement_flip_maps": [{}]}
    )
    result = workload.BalancedWorkload(
        measured_workload.dataset,
        "fake:generic:2",
        {"trial": selected},
        objective=Objective({"depth": 1}),
        evaluation_history={"trial": [unflipped, equivalent]},
    )

    rows = result.candidate_rankings()["trial"]
    assert [row["original_index"] for row in rows] == [1, 0]
    assert [row["selected"] for row in rows] == [True, False]

    output = tmp_path / "results"
    result.save(output)
    restored = workload.load_balanced_workload(output)
    assert restored.candidate_rankings()["trial"] == rows


def test_ranking_matches_selection_with_distinct_json_metric_types(
    measured_workload, tmp_path
):
    class QualityObjective(Objective):
        def _terms(self, metrics):
            yield "quality_cost", float(type(metrics["quality"]) is bool)

    spec = StrategySpec()
    other = Strategy(spec, {"quality": True})
    selected = Strategy(spec, {"quality": 1})
    result = workload.BalancedWorkload(
        measured_workload.dataset,
        "fake:generic:2",
        {"trial": selected},
        baseline_metrics={"trial": other.metrics},
        objective=QualityObjective({"quality": 1}),
        evaluation_history={"trial": [other, selected]},
    )

    rows = result.candidate_rankings()["trial"]
    assert [(row["original_index"], row["selected"]) for row in rows] == [
        (1, True),
        (0, False),
    ]

    output = tmp_path / "results"
    result.save(output)
    replay = workload.load_balanced_workload(output)
    assert replay.candidate_rankings()["trial"] == rows


def test_ranking_matches_equivalent_in_memory_metrics(measured_workload):
    spec = StrategySpec()
    result = workload.BalancedWorkload(
        measured_workload.dataset,
        "fake:generic:2",
        {"trial": Strategy(spec, {"depth": 0.5})},
        objective=Objective({"depth": 1}),
        evaluation_history={"trial": [Strategy(spec, {"depth": Decimal("0.5")})]},
    )

    with localcontext() as context:
        context.clear_flags()
        context.traps[FloatOperation] = True
        [row] = result.candidate_rankings()["trial"]
        assert not context.flags[FloatOperation]
    assert row["selected"] is True
    assert row["original_index"] == 0


@pytest.mark.parametrize("stored", [False, True, np.bool_(False), np.array(False)])
def test_ranking_ignores_boolean_stored_objective_scores(measured_workload, stored):
    low = Strategy(StrategySpec(optimization_level=0), {"depth": 2})
    high = Strategy(
        StrategySpec(optimization_level=3), {"depth": 3, "objective_score": stored}
    )
    result = workload.BalancedWorkload(
        measured_workload.dataset,
        "fake:generic:2",
        {"trial": low},
        objective=Objective({"depth": 1}),
        evaluation_history={"trial": [high, low]},
    )

    rows = result.candidate_rankings()["trial"]
    assert [row["selection_score"] for row in rows] == [2.0, 3.0]
    assert [row["selected"] for row in rows] == [True, False]


def test_unrepresentable_distribution_areas_do_not_prevent_workload_save(
    measured_workload, tmp_path
):
    result = workload.BalancedWorkload(
        measured_workload.dataset,
        "fake:generic:2",
        {"trial": Strategy(StrategySpec(), {"depth": float_info.max})},
        baseline_metrics={"trial": {"depth": -float_info.max}},
    )

    distances = result.covars()["depth"]
    assert math.isnan(distances["emd"])
    assert math.isnan(distances["cvm"])
    assert distances["ks"] == 1.0

    output = tmp_path / "results"
    result.save(output)
    assert "dist[depth]: EMD=nan  CVM=nan  KS=1" in (output / "summary.txt").read_text(
        encoding="utf-8"
    )
    assert workload.load_balanced_workload(output).summary() == result.summary()


@pytest.mark.parametrize(
    ("selected_parities", "expected"),
    [([-1], "mean=n/a improved=1/1"), ([-1, 1], "mean=0 improved=1/2")],
)
def test_summary_counts_comparable_out_of_range_deltas(
    tmp_path, selected_parities, expected
):
    names = [f"trial{index}" for index in range(len(selected_parities))]
    dataset = save_dataset(
        tmp_path / "dataset", [QuantumCircuit(1, name=name) for name in names]
    )
    result = workload.BalancedWorkload(
        dataset,
        "fake:generic:2",
        {
            name: Strategy(StrategySpec(), {"raw_parity_expval": selected})
            for name, selected in zip(names, selected_parities)
        },
        baseline_metrics={
            name: {"raw_parity_expval": -selected}
            for name, selected in zip(names, selected_parities)
        },
        objective=Objective({"raw_parity_expval": 1e308}),
    )
    assert all(
        item["objective_delta"] is None
        for item in result.selection_diagnostics().values()
    )
    assert f"objective deltas: {expected} unchanged=0/{len(names)}" in result.summary()


def test_summary_averages_objective_deltas_before_rounding(tmp_path):
    dataset = save_dataset(
        tmp_path / "dataset",
        [QuantumCircuit(1, name=name) for name in ("increased", "decreased")],
    )
    spec = StrategySpec()
    result = workload.BalancedWorkload(
        dataset,
        "fake:generic:2",
        {
            "increased": Strategy(spec, {"depth": 2, "compile_time_s": 1}),
            "decreased": Strategy(spec, {"depth": 1, "compile_time_s": 0}),
        },
        baseline_metrics={
            "increased": {"depth": 1, "compile_time_s": 0},
            "decreased": {"depth": 2, "compile_time_s": 0},
        },
        objective=Objective({"depth": 1.0, "compile_time_s": 1e-16}),
    )

    diagnostics = result.selection_diagnostics()
    assert diagnostics["increased"]["objective_delta"] == 1.0
    assert diagnostics["decreased"]["objective_delta"] == -1.0
    expected = "objective deltas: mean=5e-17 improved=1/2 unchanged=0/2"
    assert expected in result.summary()

    output = tmp_path / "balanced"
    result.save(output)
    assert expected in (output / "summary.txt").read_text(encoding="utf-8")
    assert expected in workload.load_balanced_workload(output).summary()


@pytest.mark.parametrize("pure_decimal", [False, True])
def test_summary_formats_a_precise_mean_without_stringifying_the_ratio(
    measured_workload, monkeypatch, pure_decimal
):
    if pure_decimal:
        from _pydecimal import Decimal as PythonDecimal

        monkeypatch.setattr(_decimal_values, "Decimal", PythonDecimal)
        monkeypatch.setattr(distribution, "Decimal", PythonDecimal)

    time = _decimal_values._parse_finite_decimal("1.0005" + "0" * 4500 + "1")
    result = workload.BalancedWorkload(
        measured_workload.dataset,
        "fake:generic:2",
        {"trial": Strategy(StrategySpec(), {"compile_time_s": time})},
        baseline_metrics={"trial": {"compile_time_s": 1.0}},
    )

    assert "compile_time_s: 1 -> 1.001" in result.summary()


def test_summary_keeps_comparison_when_delta_underflows(measured_workload):
    base = 1.0
    result = workload.BalancedWorkload(
        measured_workload.dataset,
        "fake:generic:2",
        {
            "trial": Strategy(
                StrategySpec(), {"compile_time_s": math.nextafter(base, math.inf)}
            )
        },
        baseline_metrics={"trial": {"compile_time_s": base}},
        objective=Objective({"compile_time_s": math.ulp(0.0)}),
    )
    diagnostics = result.selection_diagnostics()["trial"]
    assert diagnostics["objective_delta"] is None
    assert diagnostics["objective_improved"] is False
    assert "objective deltas: mean=n/a improved=0/1 unchanged=0/1" in result.summary()


@pytest.mark.parametrize("allow_regression", [False, True])
@pytest.mark.parametrize(
    "key, baseline, candidate, weight",
    [
        (
            "compile_time_s",
            0.010000000000000005,
            math.nextafter(0.010000000000000005, math.inf),
            0.1,
        ),
        ("depth", 2**53, 2**53 + 1, 1.0),
        ("estimated_error", Decimal("0.5"), Decimal("0.5000000000000000001"), 1.0),
        ("estimated_error", Fraction(1, 2), Fraction(1, 2) + Fraction(1, 2**60), 1.0),
    ],
    ids=[
        "adjacent-floats",
        "large-integers",
        "decimals",
        "fractions",
    ],
)
def test_rounding_shared_weighted_terms_does_not_hide_a_regression(
    measured_workload, monkeypatch, allow_regression, key, baseline, candidate, weight
):
    objective = Objective({key: weight})
    assert objective.score({key: baseline}) == objective.score({key: candidate})

    baseline_spec = StrategySpec(optimization_level=1, routing_method="sabre")
    candidate_spec = StrategySpec(optimization_level=3)

    def evaluate(circuit, backend, spec, *, objective, execute, **options):
        value = baseline if spec == baseline_spec else candidate
        return workload._score_candidate(
            {key: value}, spec, objective=objective, execute=execute
        )

    monkeypatch.setattr(workload, "_evaluate_candidate", evaluate)
    result = measured_workload.adjust(
        objective=objective,
        strategies=[candidate_spec],
        allow_regression=allow_regression,
    )
    diagnostics = result.selection_diagnostics()["trial"]
    if allow_regression:
        assert result.selections["trial"].spec == candidate_spec
        assert diagnostics["objective_improved"] is False
        assert diagnostics["objective_delta"] == weight * float(candidate - baseline)
    else:
        assert result.selections["trial"].spec == baseline_spec
        assert (
            result.selections["trial"].metrics["selected_by_regression_guard"] is True
        )


@pytest.mark.parametrize("pareto", [False, True])
@pytest.mark.parametrize(
    "fast_time, slow_time, weight",
    [
        (0.010000000000000005, math.nextafter(0.010000000000000005, math.inf), 0.1),
        (Decimal("0.5"), Decimal("0.5000000000000000001"), 1.0),
    ],
    ids=["adjacent-floats", "decimals"],
)
def test_candidate_selection_resolves_equal_rounded_scores(
    measured_workload, monkeypatch, pareto, fast_time, slow_time, weight
):
    objective = Objective({"compile_time_s": weight})
    assert objective.score({"compile_time_s": fast_time}) == objective.score(
        {"compile_time_s": slow_time}
    )
    slow = StrategySpec(optimization_level=0)
    fast = StrategySpec(optimization_level=3)

    def evaluate(circuit, backend, spec, *, objective, execute, **options):
        compile_time = fast_time if spec == fast else slow_time
        return workload._score_candidate(
            {"compile_time_s": compile_time}, spec, objective=objective, execute=execute
        )

    monkeypatch.setattr(workload, "_evaluate_candidate", evaluate)
    result = measured_workload.adjust(
        objective=objective,
        strategies=[slow, fast],
        pareto=pareto,
    )

    assert result.selections["trial"].spec == fast
    ranked_fast, ranked_slow = result.candidate_rankings()["trial"]
    assert ranked_fast["selection_score"] == ranked_slow["selection_score"]
    assert ranked_fast["selected"] is True
    assert ranked_fast["original_index"] == 1


@pytest.mark.parametrize("weight_sign", [-1, 1])
def test_adjust_distinguishes_missing_zero_from_an_underflowed_term(
    measured_workload, monkeypatch, tmp_path, weight_sign
):
    def run_ensemble(*args, **kwargs):
        return EnsembleRun({"0": 1, "1": 1}, mthree_probs={"0": 0.5, "1": 0.5})

    monkeypatch.setattr(workload, "run_ensemble", run_ensemble)
    plain = StrategySpec(optimization_level=0)
    mitigated = StrategySpec(optimization_level=0, mthree=True)
    worse, better = (plain, mitigated) if weight_sign < 0 else (mitigated, plain)
    result = measured_workload.adjust(
        objective={"mitigated_top_prob": weight_sign * math.ulp(0.0)},
        strategies=[worse, better],
        cache_root=tmp_path / "cache",
    )

    assert result.selections["trial"].spec == better
    rows = result.candidate_rankings()["trial"]
    assert [row["original_index"] for row in rows] == [1, 0]
    assert [row["selection_score"] for row in rows] == [0.0, 0.0]
    assert [row["selected"] for row in rows] == [True, False]

    output = tmp_path / "balanced"
    result.save(output)
    assert workload.load_balanced_workload(output).candidate_rankings()["trial"] == rows


def test_workload_export_preserves_the_objective_for_scaled_large_depth(
    measured_workload, monkeypatch, tmp_path
):
    count = 10**325
    depths = {0: 3 * count, 1: 2 * count, 3: count}

    def compile_circuit(circuit, backend, spec, **options):
        return [circuit], {"depth": depths[spec.optimization_level]}

    monkeypatch.setattr(workload, "_compile_cached", compile_circuit)
    slow = StrategySpec(optimization_level=0)
    fast = StrategySpec(optimization_level=3)
    result = measured_workload.adjust(
        objective={"depth": 1e-100},
        strategies=[slow, fast],
        allow_regression=False,
    )

    assert result.selections["trial"].spec == fast
    ranking = result.candidate_rankings()["trial"]
    assert [row["original_index"] for row in ranking] == [1, 0]
    assert [row["selection_score"] for row in ranking] == pytest.approx([1e225, 3e225])
    diagnostics = result.selection_diagnostics()["trial"]
    assert diagnostics["comparable_objective_terms"] == ["depth"]
    assert diagnostics["objective_delta"] == pytest.approx(-1e225)
    assert diagnostics["objective_improved"] is True

    output = tmp_path / "balanced"
    result.save(output)
    reloaded = workload.load_balanced_workload(output)
    assert reloaded.selections["trial"].metrics["depth"] == count
    assert reloaded.candidate_rankings()["trial"] == ranking
    assert reloaded.selection_diagnostics()["trial"] == diagnostics


def test_rounded_ties_keep_large_integral_metrics_before_export(
    measured_workload, monkeypatch, tmp_path
):
    class Depth(IntEnum):
        FAST = 10**325
        BASELINE = FAST + 1
        SLOW = FAST + 2

    depths = {0: Depth.SLOW, 1: Depth.BASELINE, 3: Depth.FAST}

    def compile_circuit(circuit, backend, spec, **options):
        return [circuit], {"depth": depths[spec.optimization_level]}

    monkeypatch.setattr(workload, "_compile_cached", compile_circuit)
    slow = StrategySpec(optimization_level=0)
    fast = StrategySpec(optimization_level=3)
    result = measured_workload.adjust(
        objective={"depth": 1e-100},
        strategies=[slow, fast],
        allow_regression=False,
    )

    assert result.selections["trial"].spec == fast
    ranking = result.candidate_rankings()["trial"]
    assert [row["original_index"] for row in ranking] == [1, 0]
    assert ranking[0]["selection_score"] == ranking[1]["selection_score"]
    diagnostics = result.selection_diagnostics()["trial"]
    assert diagnostics["objective_delta"] == -1e-100
    assert diagnostics["objective_improved"] is True

    output = tmp_path / "balanced"
    result.save(output)
    reloaded = workload.load_balanced_workload(output)
    assert reloaded.candidate_rankings()["trial"] == ranking
    assert reloaded.selection_diagnostics()["trial"] == diagnostics


def test_historical_score_ties_keep_their_recorded_order():
    first = StrategySpec(optimization_level=0)
    second = StrategySpec(optimization_level=3)
    chosen, _ = workload._choose(
        [
            (first, {"depth": 10, "objective_score": 2.0}),
            (second, {"depth": 2, "objective_score": 2.0}),
        ],
        pareto=False,
        objective=Objective({"depth": 1.0}),
    )
    assert chosen == first


def test_selection_and_reports_agree_with_the_rounded_exact_objective(
    measured_workload, monkeypatch
):
    from fractions import Fraction

    objective = Objective({"first": 0.3, "second": -0.13, "third": 0.3})
    worse = StrategySpec(optimization_level=0)
    better = StrategySpec(optimization_level=3)
    first_metrics = {"first": 0.3, "second": 13.456, "third": 7.123}
    second_metrics = {
        key: math.nextafter(value, 0.0) for key, value in first_metrics.items()
    }

    def evaluate(circuit, backend, spec, *, objective, execute, **options):
        metrics = second_metrics if spec == better else first_metrics
        return workload._score_candidate(
            dict(metrics), spec, objective=objective, execute=execute
        )

    monkeypatch.setattr(workload, "_evaluate_candidate", evaluate)
    result = measured_workload.adjust(objective=objective, strategies=[worse, better])
    exact = float(
        sum(
            Fraction(weight) * Fraction(second_metrics[key])
            for key, weight in objective.weights.items()
        )
    )

    assert result.selections["trial"].spec == better
    selected = result.candidate_rankings()["trial"][0]
    assert selected["selected"] is True
    assert selected["objective_score"] == selected["selection_score"] == exact
    assert result.selection_diagnostics()["trial"]["selected_objective_score"] == exact


def test_stored_failure_flag_cannot_hide_an_execution_error(
    measured_workload, tmp_path
):
    objective = Objective({"depth": 1})
    failed = Strategy(
        StrategySpec(optimization_level=0),
        {"depth": 1, "exec_error": "job failed", "strategy_failed": False},
    )
    valid = Strategy(StrategySpec(optimization_level=3), {"depth": 2})
    chosen, _ = workload._choose(
        [(failed.spec, failed.metrics), (valid.spec, valid.metrics)], False, objective
    )
    assert chosen == valid.spec

    # The same stage error stays visible when reading a historical results file.
    result = workload.BalancedWorkload(
        measured_workload.dataset,
        "fake:generic:2",
        {"trial": valid},
        objective=objective,
        evaluation_history={"trial": [failed, valid]},
    )
    output = tmp_path / "results"
    result.save(output)
    rows = workload.load_balanced_workload(output).candidate_rankings()["trial"]
    assert rows[0]["selected"] is True
    assert rows[1]["selection_score"] is None


def test_candidate_rankings_match_selection_order_for_rounded_ties(
    measured_workload, tmp_path
):
    objective = Objective({"depth": 1.0, "compile_time_s": 0.1})
    fast = 0.01
    middle = math.nextafter(fast, math.inf)
    slow = math.nextafter(middle, math.inf)
    candidates = [
        (StrategySpec(optimization_level=index), {"depth": 1, "compile_time_s": time})
        for index, time in enumerate((slow, middle, fast))
    ]
    assert len({objective.score(metrics) for _, metrics in candidates}) == 1
    ordered = workload._rank_candidates(candidates, False, objective)
    result = workload.BalancedWorkload(
        measured_workload.dataset,
        "fake:generic:2",
        {"trial": Strategy(*ordered[0])},
        objective=objective,
        evaluation_history={
            "trial": [Strategy(*candidate) for candidate in candidates]
        },
    )
    rows = result.candidate_rankings()["trial"]
    assert [row["original_index"] for row in rows] == [2, 1, 0]
    assert [row["selected"] for row in rows] == [True, False, False]

    output = tmp_path / "results"
    result.save(output)
    assert workload.load_balanced_workload(output).candidate_rankings()["trial"] == rows


def test_workload_reports_keep_distinct_large_integer_metrics(measured_workload):
    base = 2**53
    result = workload.BalancedWorkload(
        measured_workload.dataset,
        "fake:generic:2",
        {"trial": Strategy(StrategySpec(), {"depth": float(base)})},
        baseline_metrics={"trial": {"depth": np.int64(base + 1)}},
    )

    assert result.covars()["depth"] == {"emd": 1.0, "cvm": 1.0, "ks": 1.0}
    assert "dist[depth]: EMD=1  CVM=1  KS=1" in result.summary()
    depth = result.selection_diagnostics()["trial"]["metric_deltas"]["depth"]
    assert depth == {
        "baseline": base + 1,
        "selected": float(base),
        "delta": -1.0,
        "relative_delta": -1 / (base + 1),
    }


def test_workload_reports_counts_beyond_binary64_without_rescoring(tmp_path):
    dataset = save_dataset(
        tmp_path / "dataset",
        [QuantumCircuit(1, name=name) for name in ("large", "small")],
    )
    count = 10**324
    spec = StrategySpec()
    result = workload.BalancedWorkload(
        dataset,
        "fake:generic:2",
        {
            "large": Strategy(spec, {"depth": count + 1, "estimated_error": 0.25}),
            "small": Strategy(spec, {"depth": 4}),
        },
        baseline_metrics={
            "large": {"depth": count, "estimated_error": 0.5},
            "small": {"depth": 2},
        },
        objective=Objective({"depth": 1, "estimated_error": 1}),
    )

    large = result.selection_diagnostics()["large"]
    assert large["metric_deltas"]["depth"] == {
        "baseline": count,
        "selected": count + 1,
        "delta": 1.0,
        "relative_delta": None,
    }
    assert large["comparable_objective_terms"] == ["estimated_error"]
    assert large["objective_delta"] == -0.25
    assert "    depth: 5e+323 -> 5e+323" in result.summary()

    output = tmp_path / "balanced"
    result.save(output)
    restored = workload.load_balanced_workload(output)
    assert restored.selection_diagnostics() == result.selection_diagnostics()
    assert restored.summary() == result.summary()


@pytest.mark.parametrize("scalar_type", [Decimal, Fraction, np.longdouble])
def test_workload_distribution_reports_keep_exact_metric_values(
    measured_workload, scalar_type
):
    if scalar_type is np.longdouble:
        if np.finfo(np.longdouble).nmant == np.finfo(float).nmant:
            pytest.skip("longdouble has the same precision as float")
        upper = np.nextafter(np.longdouble("0.5"), np.longdouble("1.0"))
        gap = float(upper - np.longdouble("0.5"))
    else:
        upper = scalar_type("0.5000000000000000001")
        gap = 1e-19
    boxed = np.empty((), dtype=object)
    boxed[()] = upper
    result = workload.BalancedWorkload(
        measured_workload.dataset,
        "fake:generic:2",
        {
            "trial": Strategy(
                StrategySpec(), {"depth": Decimal(2**53 + 1), "estimated_error": boxed}
            )
        },
        baseline_metrics={"trial": {"depth": float(2**53), "estimated_error": 0.5}},
    )

    assert result.covars()["estimated_error"] == {"emd": gap, "cvm": gap, "ks": 1.0}
    assert result.covars()["depth"] == {"emd": 1.0, "cvm": 1.0, "ks": 1.0}
    deltas = result.selection_diagnostics()["trial"]["metric_deltas"]
    assert deltas["estimated_error"]["delta"] == gap
    assert deltas["depth"]["delta"] == 1.0
    assert "dist[depth]: EMD=1  CVM=1  KS=1" in result.summary()


def test_distribution_reports_skip_unsupported_samples_without_losing_the_rest(
    measured_workload,
):
    nested = np.empty((), dtype=object)
    nested[()] = np.array([2])
    candidate = StrategySpec()
    result = workload.BalancedWorkload(
        measured_workload.dataset,
        "fake:generic:2",
        {
            "trial": Strategy(candidate, {"depth": 3}),
            "invalid": Strategy(candidate, {"depth": nested}),
        },
        baseline_metrics={
            "trial": {"depth": 2},
            "invalid": {"depth": Decimal("1e-400")},
        },
    )

    assert result.covars()["depth"] == {"emd": 1.0, "cvm": 1.0, "ks": 1.0}
    assert "dist[depth]: EMD=1  CVM=1  KS=1" in result.summary()


def test_saved_reports_match_the_persisted_metric_precision(
    measured_workload, tmp_path
):
    if np.finfo(np.longdouble).nmant == np.finfo(float).nmant:
        pytest.skip("longdouble has the same precision as float")
    lower = np.longdouble("0.5")
    upper = np.nextafter(lower, np.longdouble("1.0"))
    selected = Strategy(StrategySpec(), {"depth": upper})
    alternative = Strategy(StrategySpec(optimization_level=0), {"depth": lower})
    result = workload.BalancedWorkload(
        measured_workload.dataset,
        "fake:generic:2",
        {"trial": selected},
        baseline_metrics={"trial": {"depth": lower}},
        evaluation_history={"trial": [selected, alternative]},
    )

    assert result.covars()["depth"]["ks"] == 1.0
    assert result.selection_diagnostics()["trial"]["objective_delta"] > 0
    assert not result.candidate_rankings()["trial"][0]["selected"]
    export = tmp_path / "exact-workload"
    result.save(export)
    restored = workload.load_balanced_workload(export)
    payload = json.loads((export / "results.json").read_bytes())
    assert payload["selection_diagnostics"] == restored.selection_diagnostics()
    assert payload["candidate_rankings"] == json.loads(
        json.dumps(restored.candidate_rankings())
    )
    assert payload["candidate_rankings"]["trial"][0]["selected"]
    assert (export / "summary.txt").read_text(
        encoding="utf-8"
    ) == restored.summary() + "\n"
    assert restored.covars()["depth"] == {"emd": 0.0, "cvm": 0.0, "ks": 0.0}


def test_workload_reports_treat_masked_scalar_metrics_as_missing(
    measured_workload, tmp_path
):
    result = workload.BalancedWorkload(
        measured_workload.dataset,
        "fake:generic:2",
        {
            "trial": Strategy(
                StrategySpec(),
                {"depth": np.ma.array(7, mask=True), "generic_scalar": np.array(2)},
            )
        },
        baseline_metrics={"trial": {"depth": 10}},
    )

    report = result.selection_diagnostics()["trial"]
    assert report["selected_objective_score"] is None
    assert report["metric_deltas"]["depth"] == {
        "baseline": 10.0,
        "selected": None,
        "delta": None,
        "relative_delta": None,
    }
    assert "dist[depth]: n/a (no comparable samples)" in result.summary()
    output = tmp_path / "results"
    result.save(output)
    reloaded = workload.load_balanced_workload(output)
    metrics = reloaded.selections["trial"].metrics
    assert metrics == {"depth": None, "generic_scalar": 2}
    assert reloaded.selection_diagnostics()["trial"] == report


def test_adjust_warns_for_terms_unused_by_feasible_candidates(
    measured_workload, monkeypatch, caplog
):
    monkeypatch.setattr(
        workload, "resolve_backend", lambda spec: SimpleNamespace(name="backend")
    )

    def evaluate(circuit, backend, spec, *, objective, execute, **options):
        metrics = {"depth": 2}
        if spec.optimization_level == 1:
            metrics["baseline_only"] = 3
        elif spec.optimization_level == 3:
            metrics.update(failed_only=2, exec_error="backend timed out")
        else:
            metrics["unavailable"] = None
        return workload._score_candidate(
            metrics, spec, objective=objective, execute=execute
        )

    monkeypatch.setattr(workload, "_evaluate_candidate", evaluate)
    with caplog.at_level("WARNING", logger=workload.__name__):
        result = measured_workload.adjust(
            objective={
                "depth": 1.0,
                "baseline_only": 1.0,
                "failed_only": 1.0,
                "unavailable": 1.0,
            },
            strategies=[StrategySpec(optimization_level=i) for i in (0, 3)],
            execute=True,
        )

    assert result.selections["trial"].spec.optimization_level == 0
    assert "'baseline_only'" in caplog.text
    assert "'failed_only'" in caplog.text
    assert "'unavailable'" in caplog.text
    assert "'depth'" not in caplog.text


def test_zero_weight_metric_cannot_make_invalid_candidate_feasible(
    measured_workload, monkeypatch, caplog
):
    invalid = StrategySpec(optimization_level=0)
    valid = StrategySpec(optimization_level=3)

    def evaluate(circuit, backend, spec, *, objective, execute, **options):
        return workload._score_candidate(
            {"depth": None if spec == invalid else 2, "compile_time_s": 0.01},
            spec,
            objective=objective,
            execute=execute,
        )

    monkeypatch.setattr(workload, "_evaluate_candidate", evaluate)
    weights = {"depth": 1.0, "compile_time_s": 0.0, "not_measured": -0.0}
    with caplog.at_level("WARNING", logger=workload.__name__):
        result = measured_workload.adjust(
            objective=weights, strategies=[invalid, valid]
        )

    assert result.objective.weights == weights
    assert result.selections["trial"].spec == valid
    best, worst = result.candidate_rankings()["trial"]
    assert best["objective_terms"] == {"depth": 2.0}
    assert worst["selection_score"] is None
    assert "'not_measured'" not in caplog.text


def test_zero_weight_terms_do_not_make_two_objectives_comparable(
    measured_workload, monkeypatch
):
    candidate = StrategySpec(optimization_level=3)

    def evaluate(circuit, backend, spec, *, objective, execute, **options):
        metric = "candidate_only" if spec == candidate else "baseline_only"
        return workload._score_candidate(
            {metric: 2, "compile_time_s": 0.01},
            spec,
            objective=objective,
            execute=execute,
        )

    monkeypatch.setattr(workload, "_evaluate_candidate", evaluate)
    result = measured_workload.adjust(
        objective={"candidate_only": 1.0, "baseline_only": 1.0, "compile_time_s": 0.0},
        strategies=[candidate],
        allow_regression=False,
    )

    diagnostics = result.selection_diagnostics()["trial"]
    assert diagnostics["baseline_objective_score"] == 2.0
    assert diagnostics["selected_objective_score"] == 2.0
    assert diagnostics["comparable_objective_terms"] == []
    assert diagnostics["objective_delta"] is None
    assert diagnostics["objective_improved"] is None


@pytest.mark.parametrize("allow_regression", [False, True])
def test_regression_is_detected_when_shared_subtotals_overflow(
    measured_workload, monkeypatch, allow_regression
):
    weights = {
        "depth": 1e308,
        "two_qubit_ops": 1e308,
        "baseline_adjustment": -1e308,
        "candidate_adjustment": -1e308,
    }
    baseline = {"depth": 1, "two_qubit_ops": 1, "baseline_adjustment": 1}
    candidate = {"depth": 1.2, "two_qubit_ops": 1, "candidate_adjustment": 1.4}
    baseline_spec = StrategySpec(optimization_level=1, routing_method="sabre")
    candidate_spec = StrategySpec(optimization_level=3)

    def evaluate(circuit, backend, spec, *, objective, execute, **options):
        return workload._score_candidate(
            dict(baseline if spec == baseline_spec else candidate),
            spec,
            objective=objective,
            execute=execute,
        )

    monkeypatch.setattr(workload, "_evaluate_candidate", evaluate)
    result = measured_workload.adjust(
        objective=weights,
        strategies=[candidate_spec],
        allow_regression=allow_regression,
    )
    diagnostics = result.selection_diagnostics()["trial"]
    if allow_regression:
        assert result.selections["trial"].spec == candidate_spec
        assert diagnostics["objective_improved"] is False
        assert diagnostics["objective_delta"] == pytest.approx(2e307)
    else:
        assert result.selections["trial"].spec == baseline_spec
        assert diagnostics["objective_improved"] is True
        assert diagnostics["objective_delta"] == 0.0


def test_guard_metadata_does_not_change_selected_objective(
    measured_workload, monkeypatch, caplog
):
    baseline_spec = StrategySpec(optimization_level=1, routing_method="sabre")
    candidate_spec = StrategySpec(optimization_level=3)

    def evaluate(circuit, backend, spec, *, objective, execute, **options):
        return workload._score_candidate(
            {"depth": 2 if spec == baseline_spec else 4},
            spec,
            objective=objective,
            execute=execute,
        )

    monkeypatch.setattr(workload, "_evaluate_candidate", evaluate)
    with caplog.at_level("WARNING", logger=workload.__name__):
        result = measured_workload.adjust(
            objective={
                "depth": 1,
                "selected_by_regression_guard": 1,
                "rejected_candidate_objective_score": 1,
            },
            strategies=[candidate_spec],
            allow_regression=False,
        )

    selection = result.selections["trial"]
    assert selection.spec == baseline_spec
    assert selection.metrics["selected_by_regression_guard"] is True
    assert selection.metrics["rejected_candidate_objective_score"] == 4.0
    assert "'selected_by_regression_guard'" in caplog.text
    assert "'rejected_candidate_objective_score'" in caplog.text
    diagnostics = result.selection_diagnostics()["trial"]
    assert diagnostics["selected_objective_score"] == 2.0
    assert diagnostics["objective_terms"]["selected"] == {"depth": 2.0}
    selected_row = next(
        row for row in result.candidate_rankings()["trial"] if row["selected"]
    )
    assert selected_row["objective_score"] == selected_row["selection_score"] == 2.0
