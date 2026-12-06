# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from types import SimpleNamespace

import pytest
from qiskit import QuantumCircuit

from qbalance.dataset import save_dataset
from qbalance.execution.ensemble import EnsembleRun
from qbalance.strategies import StrategySpec
from qbalance.workflow import workload


@pytest.fixture
def measured_workload(tmp_path):
    circuit = QuantumCircuit(1, 1, name="trial")
    circuit.x(0)
    circuit.measure(0, 0)
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    return workload.Workload.from_dataset(dataset).set_target("fake:generic:2")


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
