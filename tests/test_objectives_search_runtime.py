# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from itertools import permutations

import numpy as np
import pytest

from qbalance import _decimal_values, objectives
from qbalance.benchmarking.matrix import run_matrix
from qbalance.metrics.circuit_metrics import extract_circuit_metrics
from qbalance.mitigation import runtime_options
from qbalance.objectives import Objective, default_objective, load_objective
from qbalance.search.bandit import BanditSearcher, _featurize
from qbalance.search.candidates import default_candidate_strategies
from qbalance.search.pareto import pareto_front
from qbalance.strategies import StrategySpec, coerce_strategy_specs
from qbalance.utils import validate_integral
from tests.system_stubs import _Circ


def test_coerce_strategy_specs_revalidates_existing_instances():
    cutting = StrategySpec(cutting=True, max_subcircuit_qubits=2)
    mixed = cutting.model_copy(update={"mthree": True})

    with pytest.raises(ValueError, match="(?s)Invalid strategy entry 0.*mthree"):
        coerce_strategy_specs([mixed])


def test_coerce_strategy_specs_normalizes_copied_fields_before_deduplicating():
    copied = StrategySpec().model_copy(update={"zne": True, "zne_factors": [1.0, 3.0]})
    expected = StrategySpec(zne=True, zne_factors=(1.0, 3.0))

    assert coerce_strategy_specs([copied, expected]) == [expected]
    assert coerce_strategy_specs([copied, expected], deduplicate=False) == [
        expected,
        expected,
    ]


@pytest.mark.parametrize("action", ["observe", "propose"])
def test_bandit_rejects_unchecked_invalid_strategy_instances(action):
    valid = StrategySpec(measurement_twirling=True, num_twirls=4)
    invalid = valid.model_copy(update={"num_twirls": 0})
    searcher = BanditSearcher()
    rng = np.random.default_rng(7)
    before = rng.bit_generator.state

    with pytest.raises(ValueError, match="num_twirls"):
        if action == "observe":
            searcher.observe(invalid, 1.0)
        else:
            searcher.propose([valid, invalid], rng)

    assert searcher._X == [] and searcher._y == []
    assert rng.bit_generator.state == before


def test_bandit_proposes_the_original_candidate_from_a_valid_list():
    candidates = [StrategySpec(seed_transpiler=1), StrategySpec(seed_transpiler=2)]
    searcher = BanditSearcher()
    searcher.observe(candidates[1], 1.0)

    assert searcher.propose(candidates, np.random.default_rng(7)) is candidates[0]


def test_bandit_proposes_from_a_numpy_candidate_pool():
    candidates = np.asarray(
        [StrategySpec(optimization_level=0), StrategySpec(optimization_level=3)],
        dtype=object,
    )
    searcher = BanditSearcher()
    searcher.observe(candidates[1], 1.0)
    expected = searcher.propose(candidates.tolist(), np.random.default_rng(7))

    assert searcher.propose(candidates, np.random.default_rng(7)) is expected


def test_bandit_rejects_an_empty_numpy_candidate_pool_without_drawing():
    searcher = BanditSearcher()
    rng = np.random.default_rng(7)
    before = rng.bit_generator.state

    with pytest.raises(
        ValueError, match="candidates must contain at least one strategy"
    ):
        searcher.propose(np.empty(0, dtype=object), rng)

    assert rng.bit_generator.state == before


@pytest.mark.parametrize("backends", [None, 3])
def test_run_matrix_rejects_non_iterable_backend_specs(tmp_path, backends):
    with pytest.raises(ValueError, match="backend_specs must be a sequence"):
        run_matrix(tmp_path, backends, [StrategySpec()], tmp_path / "matrix.json")


def test_metrics_objective_search_and_runtime_options():

    m = extract_circuit_metrics(_Circ())
    assert m["two_qubit_ops"] == 1.0

    from qiskit import QuantumCircuit

    qc = QuantumCircuit(2, 2)
    qc.t(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    qiskit_metrics = extract_circuit_metrics(qc)
    assert qiskit_metrics["two_qubit_ops"] == 1.0
    assert qiskit_metrics["measures"] == 2.0
    assert qiskit_metrics["t_count"] == 1.0

    obj = Objective({"depth": 2.0, "x": 1.0})
    assert obj.score({"depth": 3, "x": "bad"}) == 6.0
    assert default_objective().weights["estimated_error"] == 10.0

    s0 = StrategySpec()
    s1 = StrategySpec(optimization_level=3, pauli_twirling=True, num_twirls=8)
    assert _featurize(s0).shape[0] == _featurize(s1).shape[0]
    b = BanditSearcher()
    mean, precision = b._posterior()
    assert mean.shape[0] == precision.shape[0] == precision.shape[1]
    b.observe(s0, 2.0)
    b.observe(s1, 1.0)
    pick = b.propose([s0, s1], rng=np.random.default_rng(0))
    assert pick in [s0, s1]

    cands = default_candidate_strategies(max_candidates=5)
    assert len(cands) == 5
    front = pareto_front(
        [("a", {"x": 2.0}), ("b", {"x": 1.0}), ("c", {"x": 3.0})], keys=["x"]
    )
    assert front == [1]

    opts = runtime_options.build_runtime_estimator_options(
        resilience_level=2,
        enable_gate_twirling=True,
        enable_measurement_mitigation=False,
        enable_zne=True,
        layer_noise_model={"l": 1},
    )
    assert opts["resilience_level"] == 2
    assert opts["twirling"]["enable_gates"] is True


def test_load_objective_accepts_supported_json_shapes(tmp_path):

    direct = tmp_path / "direct.json"
    direct.write_text('{"depth": 0.5, "two_qubit_ops": "2.0"}', encoding="utf-8")
    loaded_direct = load_objective(direct)
    assert loaded_direct.weights == {"depth": 0.5, "two_qubit_ops": 2.0}
    assert loaded_direct.score({"depth": 4, "two_qubit_ops": 3}) == 8.0

    wrapped = tmp_path / "wrapped.json"
    wrapped.write_text('{"weights": {"estimated_error": 10}}', encoding="utf-8")
    loaded_wrapped = load_objective(wrapped)
    assert loaded_wrapped.weights == {"estimated_error": 10.0}
    assert loaded_wrapped.score({"estimated_error": 0.25}) == 2.5

    saved_results = tmp_path / "saved_results.json"
    saved_results.write_text(
        '{"objective": {"compile_time_s": 0.25}, "selections": {}}',
        encoding="utf-8",
    )
    loaded_saved = load_objective(saved_results)
    assert loaded_saved.weights == {"compile_time_s": 0.25}


def test_load_direct_objective_with_metric_names_also_used_by_wrappers(tmp_path):
    path = tmp_path / "objective.json"
    path.write_text('{"weights": 2, "objective": 3, "depth": 4}', encoding="utf-8")

    objective = load_objective(path)
    assert objective.weights == {"weights": 2.0, "objective": 3.0, "depth": 4.0}
    assert objective.score({"weights": 4, "objective": 2, "depth": 1}) == 18.0


@pytest.mark.parametrize(
    ("payload", "duplicate"),
    [
        ('{"depth": 1, "depth": -1}', "depth"),
        ('{"weights": {"depth": 1, "depth": -1}}', "depth"),
        ('{"objective": {"depth": 1}, "objective": {"depth": -1}}', "objective"),
    ],
)
def test_load_objective_rejects_duplicate_weight_fields(tmp_path, payload, duplicate):
    path = tmp_path / "objective.json"
    path.write_text(payload, encoding="utf-8")
    with pytest.raises(
        ValueError, match=f"Duplicate objective JSON field '{duplicate}'"
    ):
        load_objective(path)


def test_load_saved_objective_ignores_unrelated_metadata(tmp_path):
    path = tmp_path / "results.json"
    path.write_text(
        '{"objective": {"depth": 1}, "metadata": {"label": "one", "label": "two"}}',
        encoding="utf-8",
    )
    assert load_objective(path).weights == {"depth": 1.0}


def test_replay_high_precision_objective_on_pure_python_decimal(tmp_path, monkeypatch):
    from _pydecimal import Decimal

    monkeypatch.setattr(_decimal_values, "Decimal", Decimal)
    monkeypatch.setattr(objectives, "Decimal", Decimal)
    path = tmp_path / "results.json"
    fraction = "0" * 4500
    path.write_text(
        '{"objective":{"depth":2.'
        + fraction
        + '},"selections":{"circuit":{"metrics":{"depth":1.0005'
        + fraction
        + "1}}}}",
        encoding="utf-8",
    )
    assert load_objective(path).weights == {"depth": 2.0}

    path.write_text(f'{{"depth":0.{fraction}1}}', encoding="utf-8")
    with pytest.raises(ValueError, match="too small to represent"):
        load_objective(path)


def test_load_objective_rejects_malformed_files(tmp_path):

    cases = {
        "list.json": "[]",
        "bad_weights.json": '{"weights": []}',
        "empty.json": "{}",
        "nested_empty.json": '{"weights": {}}',
        "non_numeric.json": '{"depth": "not numeric"}',
        "null_weight.json": '{"depth": null}',
        "bool_weight.json": '{"depth": true}',
        "non_finite.json": '{"depth": NaN}',
        "bad_objective.json": '{"objective": []}',
        "blank_key.json": '{"": 1.0}',
    }
    for filename, payload in cases.items():
        path = tmp_path / filename
        path.write_text(payload, encoding="utf-8")
        with pytest.raises(ValueError):
            load_objective(path)


def test_load_objective_reports_unreadable_path(tmp_path):

    with pytest.raises(ValueError, match="Could not read objective JSON"):
        load_objective(tmp_path / "missing.json")


@pytest.mark.parametrize("weight", ["1e-400", '"1e-400"'])
def test_load_objective_rejects_nonzero_weight_that_underflows(tmp_path, weight):
    path = tmp_path / "objective.json"
    path.write_text(f'{{"depth": {weight}}}', encoding="utf-8")
    with pytest.raises(ValueError, match="too small to represent"):
        load_objective(path)


def test_adjust_cli_loads_custom_objective(monkeypatch, tmp_path):

    from qbalance import cli

    objective_path = tmp_path / "objective.json"
    objective_path.write_text('{"depth": 3.0}', encoding="utf-8")
    captured = {}

    class FakeBalancedWorkload:
        def save(self, out, overwrite=False, *, _check_destination=None):
            captured["save"] = (out, overwrite)

        def summary(self):
            return "summary"

    class FakeTargetedWorkload:
        def adjust(self, **kwargs):
            captured["adjust"] = kwargs
            return FakeBalancedWorkload()

    class FakeWorkload:
        @classmethod
        def from_path(cls, dataset_dir):
            captured["dataset_dir"] = dataset_dir
            return cls()

        def set_target(self, backend):
            captured["backend"] = backend
            return FakeTargetedWorkload()

    monkeypatch.setattr(cli, "Workload", FakeWorkload)

    cli.adjust_cmd(
        tmp_path / "dataset",
        backend="fake:generic:5",
        out=tmp_path / "out",
        objective_json=objective_path,
        overwrite=False,
    )

    assert captured["adjust"]["objective"].weights == {"depth": 3.0}
    assert captured["save"] == (tmp_path / "out", False)
    # A direct call leaves Typer's option objects as defaults: no budget, and
    # no warmup, so adjust() keeps its own default.
    assert captured["adjust"]["max_evaluations"] is None
    assert "warmup" not in captured["adjust"]

    from typer.testing import CliRunner

    result = CliRunner().invoke(
        cli.app,
        [
            "adjust",
            str(tmp_path / "dataset"),
            "-b",
            "fake:generic:5",
            "-o",
            str(tmp_path / "out2"),
            "--search",
            "bandit",
            "--max-evaluations",
            "6",
            "--warmup",
            "2",
        ],
    )
    assert result.exit_code == 0, result.output
    assert captured["adjust"]["max_evaluations"] == 6
    assert captured["adjust"]["search"] == "bandit"
    assert captured["adjust"]["warmup"] == 2


def test_bandit_searcher_validates_hyperparameters():

    for bad_alpha in (0.0, -1.0, float("inf"), float("nan")):
        try:
            BanditSearcher(alpha=bad_alpha)
        except ValueError:
            pass
        else:
            raise AssertionError("Expected ValueError for invalid alpha")

    for bad_sigma2 in (0.0, -1.0, float("inf"), float("nan")):
        try:
            BanditSearcher(sigma2=bad_sigma2)
        except ValueError:
            pass
        else:
            raise AssertionError("Expected ValueError for invalid sigma2")


def test_bandit_searcher_observe_rejects_non_finite_scores():

    b = BanditSearcher()
    s = StrategySpec()
    for bad_score in (float("nan"), float("inf"), float("-inf")):
        try:
            b.observe(s, bad_score)
        except ValueError:
            pass
        else:
            raise AssertionError("Expected ValueError for non-finite score")


def test_bandit_searcher_propose_requires_nonempty_candidates():

    b = BanditSearcher()
    try:
        b.propose([], rng=np.random.default_rng(0))
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for empty candidate list")


def test_pareto_front_handles_non_finite_metrics_robustly():

    front = pareto_front(
        [
            ("good", {"x": 1.0, "y": 1.0}),
            ("nan", {"x": float("nan"), "y": 0.5}),
            ("inf", {"x": float("inf"), "y": 0.0}),
            ("bad_type", {"x": "oops", "y": 0.0}),
        ],
        keys=["x", "y"],
    )
    assert front == [0, 2, 3]


def test_pareto_front_empty_items():

    assert pareto_front([], keys=["x"]) == []


def test_pareto_front_empty_keys_returns_all_items():

    items = [("a", {"x": 2.0}), ("b", {"x": 1.0}), ("c", None)]
    assert pareto_front(items, keys=[]) == [0, 1, 2]


def test_pareto_front_single_objective_returns_all_minima():

    front = pareto_front(
        [("a", {"x": 2.0}), ("b", {"x": 1.0}), ("c", {"x": 1.0})],
        keys=["x"],
    )
    assert front == [1, 2]


def test_pareto_front_preserves_duplicate_nondominated_items():

    front = pareto_front(
        [
            ("a", {"x": 1.0, "y": 1.0}),
            ("b", {"x": 1.0, "y": 1.0}),
            ("c", {"x": 2.0, "y": 2.0}),
        ],
        keys=["x", "y"],
    )
    assert front == [0, 1]


def test_pareto_front_matches_naive_reference_on_randomized_inputs():

    rng = np.random.default_rng(7)

    def normalize(metrics, key):

        if metrics is None:
            return float("inf")
        try:
            value = float(metrics.get(key, float("inf")))
        except (AttributeError, TypeError, ValueError):
            return float("inf")
        return value if np.isfinite(value) else float("inf")

    def naive(items, keys):

        vectors = [
            tuple(normalize(metrics, key) for key in keys) for _, metrics in items
        ]
        out = []
        for i, mi in enumerate(vectors):
            dominated = False
            for j, mj in enumerate(vectors):
                if i == j:
                    continue
                if all(vj <= vi for vi, vj in zip(mi, mj)) and any(
                    vj < vi for vi, vj in zip(mi, mj)
                ):
                    dominated = True
                    break
            if not dominated:
                out.append(i)
        return out

    keys = ["x", "y", "z"]
    for _ in range(100):
        n = int(rng.integers(1, 40))
        items = []
        for i in range(n):
            draw = rng.random()
            if draw < 0.10:
                metrics = None
            elif draw < 0.15:
                metrics = "not-a-mapping"
            else:
                metrics = {}
                for key in keys:
                    value_draw = rng.random()
                    if value_draw < 0.10:
                        metrics[key] = float("inf")
                    elif value_draw < 0.20:
                        metrics[key] = float("nan")
                    elif value_draw < 0.25:
                        metrics[key] = "oops"
                    else:
                        metrics[key] = float(rng.integers(0, 8))
            items.append((str(i), metrics))

        assert pareto_front(items, keys) == naive(items, keys)


def test_pareto_front_non_mapping_metrics_are_treated_as_invalid():

    front = pareto_front(
        [("good", {"x": 1.0, "y": 1.0}), ("bad", None), ("also_bad", 3.14)],
        keys=["x", "y"],
    )
    assert front == [0]


def test_default_candidate_strategies_rejects_non_integer_max_candidates():

    with pytest.raises(ValueError, match="max_candidates must be an integer"):
        default_candidate_strategies(max_candidates=3.5)

    with pytest.raises(ValueError, match="max_candidates must be an integer"):
        default_candidate_strategies(max_candidates=True)


def test_default_candidate_strategies_rejects_non_integer_seed():

    with pytest.raises(ValueError, match="seed must be an integer"):
        default_candidate_strategies(seed=1.2)

    with pytest.raises(ValueError, match="seed must be an integer"):
        default_candidate_strategies(seed=False)


@pytest.mark.parametrize("unit", ["ns", "D"])
def test_integral_options_reject_numpy_timedeltas(unit):
    with pytest.raises(ValueError, match="seed must be a non-negative integer"):
        validate_integral("seed", np.timedelta64(2, unit), non_negative=True)


def test_default_candidate_strategies_accepts_numpy_integer_options():
    assert default_candidate_strategies(np.uint64(5), np.int64(-7)) == (
        default_candidate_strategies(5, -7)
    )


def test_default_candidate_strategies_non_positive_limit_returns_empty():

    assert default_candidate_strategies(max_candidates=0) == []
    assert default_candidate_strategies(max_candidates=-3) == []


def test_default_candidate_strategies_single_limit_returns_first_strategy():

    assert default_candidate_strategies(max_candidates=1) == [
        StrategySpec(optimization_level=0)
    ]


def test_default_candidate_strategies_seeded_order_is_reproducible():

    assert default_candidate_strategies(
        max_candidates=8, seed=7
    ) == default_candidate_strategies(max_candidates=8, seed=7)


def test_default_candidate_strategies_seed_changes_non_baseline_order():

    a = default_candidate_strategies(max_candidates=8, seed=1)
    b = default_candidate_strategies(max_candidates=8, seed=2)
    assert a[0] == b[0] == StrategySpec(optimization_level=0)
    assert a[1:] != b[1:]


def test_objective_score_ignores_non_finite_and_invalid_values():

    obj = Objective(
        {"depth": 2.0, "two_qubit_ops": float("nan"), "estimated_error": 3.0}
    )
    score = obj.score(
        {
            "depth": 4,
            "two_qubit_ops": 1,
            "estimated_error": float("inf"),
            "compile_time_s": "bad",
        }
    )
    assert score == 8.0


def test_objective_precomputes_only_finite_numeric_weights():

    obj = Objective({"depth": 2.0, "bad": "oops", "nan": float("nan")})
    assert obj.score({"depth": 3, "bad": 10, "nan": 10}) == 6.0


def test_objective_copies_input_weights_at_init():

    weights = {"depth": 2.0}
    obj = Objective(weights)
    weights["depth"] = 10.0
    assert obj.score({"depth": 3}) == 6.0


@pytest.mark.parametrize("boxed", [False, True])
def test_objective_skips_invalid_array_weights_after_pickle_round_trip(boxed):
    import pickle

    array = np.array([2.0])
    weight = array
    if boxed:
        weight = np.empty((), dtype=object)
        weight[()] = array
    objective = Objective({"depth": 1.0, "two_qubit_ops": weight})
    metrics = {"depth": 4, "two_qubit_ops": 7}
    assert objective.score(metrics) == 4.0

    array.resize((), refcheck=False)
    restored = pickle.loads(pickle.dumps(objective))

    assert np.isnan(objective.weights["two_qubit_ops"])
    assert np.isnan(restored.weights["two_qubit_ops"])
    assert restored.score(metrics) == objective.score(metrics) == 4.0


def test_objective_ignores_overflowing_weight_values():

    huge = 10**400
    obj = Objective({"depth": 2.0, "huge": huge})
    assert obj.score({"depth": 3, "huge": 1.0}) == 6.0


def test_objective_ignores_overflowing_metric_values():

    huge = 10**400
    obj = Objective({"depth": 2.0, "huge_metric": 1.0})
    assert obj.score({"depth": 3, "huge_metric": huge}) == 6.0


def test_objective_scales_integer_count_before_checking_for_overflow():
    objective = Objective({"depth": 2.0**-100})

    assert objective.score({"depth": 2**1100}) == 2.0**1000


@pytest.mark.parametrize("make_integer", [int, np.int64, np.asarray])
def test_objective_keeps_integer_detail_until_after_cancellation(make_integer):
    objective = Objective({"depth": 1.0, "reference_depth": -1.0})
    reference = 2**53

    assert (
        objective.score(
            {"depth": make_integer(reference + 1), "reference_depth": reference}
        )
        == 1.0
    )


def test_objective_skips_non_finite_product_terms():

    obj = Objective({"huge": 1e308, "small": 2.0})
    score = obj.score({"huge": 1e308, "small": 3.0})
    assert score == 6.0


def test_objective_rounds_only_the_sum_of_products():
    from fractions import Fraction
    from math import nextafter

    weights = {"first": 0.3, "second": -0.13, "third": 0.3}
    candidate = {"first": 0.3, "second": 13.456, "third": 7.123}
    improved = {key: nextafter(value, 0.0) for key, value in candidate.items()}
    objective = Objective(weights)

    scores = [
        float(sum(Fraction(weights[key]) * Fraction(metric[key]) for key in weights))
        for metric in (candidate, improved)
    ]
    assert scores[0] > scores[1]
    assert [objective.score(candidate), objective.score(improved)] == scores


def test_objective_adds_subnormal_products_before_rounding():
    tiny = float(np.finfo(float).smallest_subnormal)
    weights = dict.fromkeys(("first", "second", "third"), 0.25)
    objective = Objective(weights)

    assert objective.score(dict.fromkeys(weights, tiny)) == tiny


def test_featurize_encodes_each_layout_method_in_its_own_slot():
    """Layout choices must land in distinct, exact feature slots.

    The bandit learns a linear model over these features, so a mis-encoded
    layout flag does not fail loudly -- it just teaches the model the wrong
    thing.  Pin the exact one-hot positions for the two layouts that get
    their own slot.
    """
    sabre = _featurize(StrategySpec(layout_method="sabre"))
    trivial = _featurize(StrategySpec(layout_method="trivial"))
    noise_aware = _featurize(StrategySpec(layout_method="qbalance_noise_aware"))

    assert (sabre[3], sabre[4]) == (1.0, 0.0)
    assert (trivial[3], trivial[4]) == (0.0, 0.0)
    assert (noise_aware[3], noise_aware[4]) == (0.0, 1.0)

    # The routing slot must not move when only the layout changes.
    assert sabre[2] == 0.0
    assert _featurize(StrategySpec(routing_method="sabre"))[2] == 1.0


def test_bandit_posterior_matches_the_closed_form():
    """The surrogate is a Bayesian ridge, and its shape alone proves nothing.

    Precision is ``alpha*I + X^T X / sigma2`` and the mean solves
    ``precision @ mean == X^T y / sigma2``.  Dropping the noise term, or
    returning covariance where precision is expected, keeps every dimension
    correct while changing what the bandit believes.
    """
    alpha, sigma2 = 2.0, 0.5
    searcher = BanditSearcher(alpha=alpha, sigma2=sigma2)

    # With no data the posterior is exactly the prior.
    mean, precision = searcher._posterior()
    dim = _featurize(StrategySpec()).shape[0]
    assert np.allclose(mean, np.zeros(dim))
    assert np.allclose(precision, alpha * np.eye(dim))

    specs = [
        StrategySpec(optimization_level=1),
        StrategySpec(optimization_level=3, routing_method="sabre"),
        StrategySpec(optimization_level=2, pauli_twirling=True, num_twirls=4),
    ]
    scores = [3.0, 1.0, 2.0]
    for spec, score in zip(specs, scores):
        searcher.observe(spec, score)

    mean, precision = searcher._posterior()

    X = np.vstack([_featurize(s) for s in specs])
    y = np.asarray(scores)
    expected_precision = alpha * np.eye(dim) + X.T @ X / sigma2
    assert np.allclose(precision, expected_precision)
    # State the mean as the equation it solves, not as a second inversion.
    assert np.allclose(precision @ mean, X.T @ y / sigma2)


def test_bandit_sampling_uses_the_posterior_covariance():
    """propose draws with covariance precision^-1, via a Cholesky solve.

    For ``precision = L @ L.T``, ``solve(L.T, z)`` has covariance
    ``L^-T L^-1 == precision^-1``.  Sampling with ``L``, or solving against
    ``L`` rather than its transpose, still yields a plausible-looking draw --
    from the wrong distribution.  Both mistakes are invisible to a test that
    only checks shapes.
    """
    # Observations spanning many features, so the precision carries real
    # off-diagonal structure: on coordinates no observation touches the block
    # is exactly alpha*I, whose Cholesky factor is diagonal, and there
    # solve(L, z) and solve(L.T, z) agree.
    searcher = BanditSearcher(alpha=1.5, sigma2=2.0)
    for spec, score in (
        (StrategySpec(optimization_level=1, routing_method="sabre"), 1.0),
        (StrategySpec(optimization_level=3, zne=True, mthree=True), 4.0),
        (
            StrategySpec(
                optimization_level=2,
                layout_method="sabre",
                dynamical_decoupling=True,
            ),
            2.0,
        ),
        (
            StrategySpec(
                optimization_level=0,
                pauli_twirling=True,
                num_twirls=4,
                measurement_twirling=True,
            ),
            3.0,
        ),
    ):
        searcher.observe(spec, score)

    mean, precision = searcher._posterior()
    chol = np.linalg.cholesky(precision)
    transform = np.linalg.solve(chol.T, np.eye(precision.shape[0]))
    assert np.allclose(transform @ transform.T, np.linalg.inv(precision))

    z = np.random.default_rng(0).standard_normal(precision.shape[0])
    drawn = mean + np.linalg.solve(chol.T, z)
    wrong_draws = (mean + chol @ z, mean + np.linalg.solve(chol, z))

    # These two specs differ in exactly one feature, so the choice between
    # them is the sign of that single coordinate of the sampled weights.
    pool = [StrategySpec(), StrategySpec(layout_method="sabre")]
    features = np.vstack([_featurize(c) for c in pool])
    assert np.count_nonzero(features[1] - features[0]) == 1

    expected = pool[int(np.argmin(features @ drawn))]

    # Guard: the assertion below proves nothing unless each wrong transform
    # would really choose the other candidate.
    for wrong in wrong_draws:
        assert pool[int(np.argmin(features @ wrong))] is not expected

    class _FixedRng:
        def standard_normal(self, size):

            assert size == z.shape[0]
            return z.copy()

    assert searcher.propose(pool, rng=_FixedRng()) is expected


def test_bandit_proposal_is_deterministic_for_a_given_seed():
    """Reproducibility is a documented property of the search."""
    specs = [
        StrategySpec(optimization_level=level, seed_transpiler=level)
        for level in range(4)
    ]

    def run():

        searcher = BanditSearcher()
        for spec, score in zip(specs, (4.0, 1.0, 3.0, 2.0)):
            searcher.observe(spec, score)
        return searcher.propose(specs, rng=np.random.default_rng(7))

    assert run() == run()


@pytest.mark.parametrize("noise_variance", [1.0, 1e-24])
def test_bandit_preserves_a_finite_observation_residual(noise_variance):
    from fractions import Fraction

    high = StrategySpec(optimization_level=1)
    low = StrategySpec(optimization_level=0)

    class MeanDraw:
        def standard_normal(self, size):
            return np.zeros(size)

    scores = [1e308, 1.0, -1e308]
    # Three observations of (1, 1) have mean weights sum(y) / (sigma2 + 6).
    mean = sum(map(Fraction, scores)) / (Fraction(noise_variance) + 6)
    assert mean > 0
    for order in permutations(scores):
        searcher = BanditSearcher(sigma2=noise_variance)
        for score in order:
            searcher.observe(high, score)
        with np.errstate(all="raise"):
            assert searcher.propose([high, low], rng=MeanDraw()) is low
        if noise_variance == 1.0:
            actual, _ = searcher._posterior()
            np.testing.assert_allclose(actual[:2], float(mean), rtol=1e-14, atol=0)


def test_bandit_ranks_adjacent_large_integer_twirls():
    smaller = StrategySpec(pauli_twirling=True, num_twirls=2**53)
    larger = StrategySpec(pauli_twirling=True, num_twirls=2**53 + 1)

    class PositiveTwirlWeight:
        def standard_normal(self, size):
            draw = np.zeros(size)
            draw[6] = 1
            return draw

    proposal = BanditSearcher().propose([larger, smaller], rng=PositiveTwirlWeight())
    assert proposal is smaller


@pytest.mark.parametrize(
    ("count", "larger_score"),
    [(2**53 - 2, 0.0), (2**53, 0.0), (10**330, -1.0)],
    ids=["rank-tolerance", "rounded", "overflow"],
)
@pytest.mark.parametrize("draw_slope", [-1, 0, 1])
def test_bandit_learns_from_adjacent_large_integer_twirl_counts(
    count, larger_score, draw_slope
):
    smaller = StrategySpec(pauli_twirling=True, num_twirls=count)
    larger = StrategySpec(pauli_twirling=True, num_twirls=count + 1)
    searcher = BanditSearcher(sigma2=1e-48)
    searcher.observe(smaller, 1.0 if draw_slope == 0 else 0.0)
    searcher.observe(larger, larger_score if draw_slope == 0 else 0.0)

    class FixedDraw:
        def standard_normal(self, size):
            draw = np.zeros(size)
            draw[6] = draw_slope
            return draw

    # The common features cancel. The negative score difference fits a
    # negative slope, and with zero scores the sampled slope decides.
    expected = smaller if draw_slope > 0 else larger
    with np.errstate(all="raise"):
        for candidates in ((smaller, larger), (larger, smaller)):
            assert searcher.propose(candidates, rng=FixedDraw()) is expected


def test_bandit_preserves_a_weakly_observed_twirl_direction():
    from fractions import Fraction

    count = 10**8
    smaller = StrategySpec(pauli_twirling=True, num_twirls=count)
    larger = StrategySpec(pauli_twirling=True, num_twirls=count + 1)
    noise = 1e-24
    searcher = BanditSearcher(sigma2=noise)
    searcher.observe(smaller, 1.0)
    searcher.observe(larger, 0.0)

    # With the same intercept, optimization level, and twirl flag on both
    # rows, their three weights contribute a combined intercept of variance 3.
    # Compute the slope mean and variance from that two-dimensional system.
    prior = Fraction(noise)
    intercept_precision = 2 + prior / 3
    cross = 2 * count + 1
    slope_precision = count**2 + (count + 1) ** 2 + prior
    determinant = intercept_precision * slope_precision - cross**2
    slope = (intercept_precision * count - cross) / determinant
    variance = prior * intercept_precision / determinant
    size = len(_featurize(smaller))

    class MeanDraw:
        def standard_normal(self, size):
            return np.zeros(size)

    with np.errstate(all="raise"):
        assert searcher.propose([smaller, larger], rng=MeanDraw()) is larger
    mean = searcher._draw_weights(np.zeros(size))
    assert mean[6] == pytest.approx(float(slope), rel=1e-7)

    centered = BanditSearcher(sigma2=noise)
    centered.observe(smaller, 0.0)
    centered.observe(larger, 0.0)
    perturbations = np.array(
        [centered._draw_weights(vector)[6] for vector in np.eye(size)]
    )
    assert perturbations @ perturbations == pytest.approx(
        float(variance), rel=1e-7, abs=0
    )


@pytest.mark.parametrize(
    ("alpha", "variance", "high_score"),
    [
        (1.0, 1e-14, 1e30),
        (1.0, 1e-34, 1e308),
        (1e60, 1e-58, 1e308),
        # Exact rescaling can cancel the factor of three in only some weights.
        (1.0, 1e-34, 3.0 * 2.0**1022),
    ],
    ids=["rounded-mean", "subnormal-rhs", "subnormal-weight", "mixed-denominators"],
)
def test_bandit_preserves_unobserved_draw_with_balanced_columns(
    alpha, variance, high_score
):
    centered = BanditSearcher(alpha=alpha, sigma2=variance)
    measured = BanditSearcher(alpha=alpha, sigma2=variance)
    for count, score in [(10**8, high_score), (10**8 + 1, 0.0)]:
        spec = StrategySpec(
            optimization_level=0,
            routing_method="sabre",
            layout_method="sabre",
            pauli_twirling=True,
            num_twirls=count,
        )
        centered.observe(spec, 0.0)
        measured.observe(spec, score)

    routing = StrategySpec(optimization_level=0, routing_method="sabre")
    layout = StrategySpec(optimization_level=0, layout_method="sabre")

    class FixedDraw:
        def __init__(self, sign):
            self.sign = sign

        def standard_normal(self, size):
            return self.sign * np.random.default_rng(0).standard_normal(size)

    # The nearby twirl counts need the balanced solve, while the routing and
    # layout flags always occur together. Their posterior means are equal
    # and both models have the same covariance for this contrast.
    choices = []
    with np.errstate(all="raise"):
        for sign in (-1, 1):
            expected = centered.propose([routing, layout], rng=FixedDraw(sign))
            choices.append(expected)
            assert measured.propose([routing, layout], rng=FixedDraw(sign)) is expected
            assert measured.propose([layout, routing], rng=FixedDraw(sign)) is expected
    assert set(choices) == {routing, layout}


@pytest.mark.parametrize(
    ("observed", "worse", "better", "seed"),
    [
        (
            StrategySpec(optimization_level=0),
            StrategySpec(optimization_level=3),
            StrategySpec(optimization_level=0),
            1,
        ),
        (
            StrategySpec(optimization_level=3),
            StrategySpec(optimization_level=3, layout_method="sabre"),
            StrategySpec(optimization_level=3),
            0,
        ),
    ],
)
def test_bandit_common_feature_scores_do_not_hide_candidate_differences(
    observed, worse, better, seed
):
    # The observation changes only the means of weights on shared features.
    # The seeded draw prefers the second candidate regardless of that offset.
    for score in (0.0, 1e20):
        searcher = BanditSearcher()
        searcher.observe(observed, score)
        proposal = searcher.propose([worse, better], rng=np.random.default_rng(seed))
        assert proposal == better


def test_bandit_keeps_first_candidate_when_all_features_match():
    candidates = [StrategySpec(seed_transpiler=seed) for seed in (7, 3)]
    searcher = BanditSearcher()
    assert searcher.propose(candidates, rng=np.random.default_rng(0)) == candidates[0]


@pytest.mark.parametrize("seed", [0, 1])
def test_bandit_preserves_unobserved_draw_with_a_maximum_shared_intercept(seed):
    limits = np.finfo(float)
    low = StrategySpec(optimization_level=0)
    high = StrategySpec(optimization_level=1)
    searcher = BanditSearcher(alpha=limits.max, sigma2=limits.smallest_subnormal)
    searcher.observe(low, limits.max)

    # The observation updates only the intercept, which is common to both
    # candidates. The untouched slope still follows its prior distribution.
    z = np.random.default_rng(seed).standard_normal(len(_featurize(low)))
    slope = z[1] / np.sqrt(limits.max)
    assert slope != 0
    expected = high if slope < 0 else low
    with np.errstate(all="raise"):
        for candidates in ((low, high), (high, low)):
            rng = np.random.default_rng(seed)
            assert searcher.propose(candidates, rng=rng) is expected


@pytest.mark.parametrize("routing_penalty", [-1, 1])
def test_bandit_keeps_equal_means_in_the_exact_svd_draw(routing_penalty):
    searcher = BanditSearcher(sigma2=1e-22)
    for index, (level, sabre) in enumerate(
        [(2, None), (0, "sabre"), (3, "sabre"), (2, "sabre"), (3, None)],
        start=1,
    ):
        observed = StrategySpec(
            optimization_level=level, routing_method=sabre, layout_method=sabre
        )
        searcher.observe(observed, 1e308 / index)

    routing = StrategySpec(optimization_level=0, routing_method="sabre")
    layout = StrategySpec(optimization_level=0, layout_method="sabre")

    class FixedDraw:
        def standard_normal(self, size):
            return routing_penalty * (_featurize(routing) - _featurize(layout))

    # The training sees the routing and layout flags together. Their means
    # are equal, so the draw alone determines their relative rank.
    expected = layout if routing_penalty > 0 else routing
    with np.errstate(all="raise"):
        for candidates in ((routing, layout), (layout, routing)):
            assert searcher.propose(candidates, rng=FixedDraw()) is expected


@pytest.mark.parametrize("reverse_observations", [False, True])
def test_bandit_draw_preserves_untested_feature_contrasts(reverse_observations):
    plain = StrategySpec(optimization_level=0)
    trained = StrategySpec(
        optimization_level=2, routing_method="sabre", layout_method="sabre"
    )
    optimized = StrategySpec(optimization_level=1)
    routed = StrategySpec(
        optimization_level=0, routing_method="sabre", layout_method="sabre"
    )
    searcher = BanditSearcher(sigma2=1e-22)
    observations = [(plain, 5e307), (trained, 1e308)]
    for spec, score in reversed(observations) if reverse_observations else observations:
        searcher.observe(spec, score)

    contrast = _featurize(optimized) - _featurize(routed)

    class FixedDraw:
        def __init__(self, sign):
            self.sign = sign

        def standard_normal(self, size):
            return self.sign * contrast

    # Level is twice the routing flag during training, and routing and layout
    # always agree. Their contrast is unobserved and depends only on the draw.
    with np.errstate(all="raise"):
        for candidates in ((optimized, routed), (routed, optimized)):
            assert searcher.propose(candidates, rng=FixedDraw(1)) is routed
            assert searcher.propose(candidates, rng=FixedDraw(-1)) is optimized
            assert searcher.propose(candidates, rng=FixedDraw(0)) is candidates[0]


def test_bandit_proposal_ranks_close_candidates_independently_of_pool_order():
    high = StrategySpec(optimization_level=3)
    plain = StrategySpec(optimization_level=0)
    sabre = StrategySpec(optimization_level=0, routing_method="sabre")
    searcher = BanditSearcher()
    searcher.observe(high, 1e20)

    # The posterior draw prefers low optimization and gives SABRE a small bonus.
    for pool in permutations((high, plain, sabre)):
        assert searcher.propose(pool, rng=np.random.default_rng(2)) is sabre


@pytest.mark.parametrize("routing_sign", [-1, 0, 1])
@pytest.mark.parametrize("reverse", [False, True])
def test_bandit_proposal_orders_sampled_scores_with_extreme_cancellation(
    routing_sign, reverse
):
    plain = StrategySpec(optimization_level=0)
    sabre = StrategySpec(
        optimization_level=1, routing_method="sabre", layout_method="sabre"
    )
    high = StrategySpec(optimization_level=3)

    class FixedRng:
        def standard_normal(self, size):
            draw = np.zeros(size)
            draw[1:4] = (
                1e308,
                routing_sign * float(np.finfo(float).smallest_subnormal),
                -1e308,
            )
            return draw

    # The two largest terms cancel in SABRE's score. A subnormal third term
    # decides the winner, while a zero leaves the strategies exactly tied.
    pair = (sabre, plain) if reverse else (plain, sabre)
    expected = {-1: sabre, 0: pair[0], 1: plain}[routing_sign]
    with np.errstate(all="raise"):
        actual = BanditSearcher().propose([high, *pair], rng=FixedRng())
    assert actual is expected


@pytest.mark.parametrize("underflow", ["raise", "warn"])
def test_bandit_proposes_with_strict_numpy_underflow_settings(underflow):
    candidates = [StrategySpec(optimization_level=level) for level in (0, 3)]
    searcher = BanditSearcher(sigma2=None)
    searcher.observe(candidates[0], 1e308)
    searcher.observe(candidates[1], 1e-120)

    with np.errstate(under="ignore"):
        expected = searcher.propose(candidates, rng=np.random.default_rng(0))
    with np.errstate(under=underflow):
        assert searcher.propose(candidates, rng=np.random.default_rng(0)) == expected
        assert np.geterr()["under"] == underflow


@pytest.mark.parametrize("variance", [1e-16, np.finfo(float).smallest_subnormal])
def test_bandit_proposes_with_tiny_positive_noise_variance(variance):
    low = StrategySpec(optimization_level=0)
    high = StrategySpec(optimization_level=3)
    searcher = BanditSearcher(sigma2=variance)
    searcher.observe(high, 42.0)
    size = len(_featurize(high))

    class FixedRng:
        def __init__(self, intercept, slope):
            self.draw = np.zeros(size)
            self.draw[:2] = [intercept, slope]

        def standard_normal(self, dimension):
            assert dimension == size
            return self.draw.copy()

    # The posterior mean approaches 42 * (1, 3) / 10 when the variance
    # vanishes. Its positive slope prefers the lower optimization level.
    assert searcher.propose([high, low], rng=FixedRng(0, 0)) == low

    # A draw perpendicular to (1, 3) is not informed by the observation.
    # The prior must still allow it to outweigh the positive mean slope.
    assert searcher.propose([low, high], rng=FixedRng(60, -20)) == high


@pytest.mark.parametrize("seed", [None, 0, 4])
def test_bandit_retains_observed_noise_with_subnormal_prior_and_variance(seed):
    smallest = float(np.finfo(float).smallest_subnormal)
    low = StrategySpec(optimization_level=0)
    high = StrategySpec(optimization_level=1)
    searcher = BanditSearcher(alpha=smallest, sigma2=smallest)
    searcher.observe(low, 0.0)
    searcher.observe(high, 0.0)
    dimension = len(_featurize(low))

    class FixedDraw:
        def standard_normal(self, size):
            draw = np.zeros(size)
            draw[1] = -0.1
            return draw

    rng = FixedDraw() if seed is None else np.random.default_rng(seed)
    draw = rng.standard_normal(dimension)
    sampler = FixedDraw() if seed is None else np.random.default_rng(seed)
    # On the observed block, the prior term in sigma² * precision rounds to
    # zero. Divide the sampled components by the positive singular roots to
    # obtain their relative magnitudes before multiplying by sqrt(sigma²).
    design = np.array([[1.0, 0.0], [1.0, 1.0]])
    eigenvalues, basis = np.linalg.eigh(design.T @ design)
    slope = (basis @ ((basis.T @ draw[:2]) / np.sqrt(eigenvalues)))[1]
    expected = high if slope < 0.0 else low
    with np.errstate(all="raise"):
        assert searcher.propose([low, high], rng=sampler) is expected


def test_bandit_proposes_with_subnormal_prior_precision():
    twirl = StrategySpec(optimization_level=2, pauli_twirling=True, num_twirls=100)
    plain = StrategySpec(optimization_level=0)
    searcher = BanditSearcher(alpha=1e-308, sigma2=1e308)
    searcher.observe(twirl, 1.0)

    class MeanDraw:
        def standard_normal(self, size):
            return np.zeros(size)

    # The posterior mean points along the observed feature vector. The
    # plain strategy has a smaller dot product, so it must win the draw.
    assert searcher.propose([twirl, plain], rng=MeanDraw()) == plain


def test_objective_is_immutable_and_owns_its_weights():
    """The docs promise an immutable objective; nothing checked it.

    Immutability matters because one Objective is shared across every
    candidate in a run: a rebind, or a caller mutating the dict it passed in,
    would silently rescore work already done.
    """
    import dataclasses

    weights = {"depth": 1.0}
    objective = Objective(weights)

    with pytest.raises(dataclasses.FrozenInstanceError):
        objective.weights = {"depth": 2.0}

    # The objective copies the mapping, so the caller cannot reach inside it.
    weights["depth"] = 99.0
    assert objective.weights == {"depth": 1.0}
    assert objective.score({"depth": 1.0}) == 1.0


def test_strategy_spec_is_immutable():
    """A spec is a cache key and a report identity, so it must not change."""
    import pydantic

    spec = StrategySpec(optimization_level=1)

    with pytest.raises(pydantic.ValidationError):
        spec.optimization_level = 3

    assert spec.optimization_level == 1


def test_default_objective_charges_the_sampling_overhead():
    """Cutting multiplies the shots needed; uncut circuits report 1.0."""
    objective = default_objective()

    assert objective.weights["sampling_overhead"] == 1.0
    uncut = {"depth": 10, "two_qubit_ops": 4, "sampling_overhead": 1.0}
    modest_cut = {"depth": 8, "two_qubit_ops": 3, "sampling_overhead": 9.0}
    deep_cut = {"depth": 2, "two_qubit_ops": 0, "sampling_overhead": 9.0}
    # A modest depth saving does not pay for a 9x shot cost ...
    assert objective.score(modest_cut) > objective.score(uncut)
    # ... while a large one still can.
    assert objective.score(deep_cut) < objective.score(uncut)


def test_featurize_distinguishes_measurement_twirl_ensemble_sizes():
    """num_twirls sets the flip-pattern count for measurement twirling too."""
    from qbalance.search.bandit import _featurize

    one = _featurize(StrategySpec(measurement_twirling=True, num_twirls=1))
    eight = _featurize(StrategySpec(measurement_twirling=True, num_twirls=8))

    assert not (one == eight).all()
    # Without any twirling the count is irrelevant and must not leak in.
    assert (_featurize(StrategySpec(num_twirls=8)) == _featurize(StrategySpec())).all()


def test_bandit_noise_variance_can_track_the_observed_scores():
    """``sigma2=None`` sizes the noise to the data instead of assuming 1.0."""
    searcher = BanditSearcher(sigma2=None)
    assert searcher._noise_variance() == 1.0  # nothing observed yet

    scores = [0.10, -0.05, 0.02, -0.20]
    for level, score in enumerate(scores):
        searcher.observe(StrategySpec(optimization_level=level), score)

    assert searcher._noise_variance() == pytest.approx(np.var(scores, ddof=1))
    assert BanditSearcher(sigma2=2.0)._noise_variance() == 2.0

    # Identical scores still leave a strictly positive variance.
    flat = BanditSearcher(sigma2=None)
    for level in range(3):
        flat.observe(StrategySpec(optimization_level=level), 0.5)
    assert flat._noise_variance() > 0.0


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_bandit_noise_variance_preserves_nearby_large_scores(sign):
    searcher = BanditSearcher(sigma2=None)
    spec = StrategySpec()
    searcher.observe(spec, sign * (2**53 - 1))
    searcher.observe(spec, sign * 2**53)

    assert searcher._noise_variance() == pytest.approx(0.5)


def test_default_twirl_candidates_average_over_several_instances():
    """A single measurement-twirl instance is one fixed flip pattern.

    That relabels which outcomes suffer the larger readout error instead of
    symmetrizing it, so no default candidate may twirl with one instance.
    """
    pool = default_candidate_strategies(max_candidates=1000)
    twirled = [
        spec for spec in pool if spec.measurement_twirling or spec.pauli_twirling
    ]
    assert {(spec.mthree, spec.zne) for spec in twirled} >= {
        (False, False),
        (True, False),
        (False, True),
    }
    assert all(spec.num_twirls > 1 for spec in twirled)


def test_default_cutting_candidate_places_subexperiments_on_good_qubits():
    """Regression: the cut candidate compiled onto qubits 0.. regardless of error.

    At optimization level 1 Qiskit keeps a small circuit on its trivial layout
    whenever that fits the coupling map.  On an IBM Torino snapshot, whose
    qubit 0 has a 17% readout error, every subexperiment of a cut 6-qubit
    chain landed there: estimated error 0.36 and a reconstructed parity of
    0.33 (ideal 1.0).  With the noise-aware layout it is 0.08 and 0.80.
    """
    fake = pytest.importorskip("qiskit_ibm_runtime.fake_provider")
    pytest.importorskip("qiskit_addon_cutting")
    from qiskit import QuantumCircuit

    from qbalance.cutting.addon_cutting import (
        combine_subexperiment_metrics,
        prepare_cutting_experiment,
    )
    from qbalance.transpile.pipeline import NOISE_AWARE_LAYOUT, compile_ensemble

    (cut,) = [s for s in default_candidate_strategies(max_candidates=100) if s.cutting]
    assert cut.layout_method == NOISE_AWARE_LAYOUT

    backend = fake.FakeTorino()
    chain = QuantumCircuit(6, 6)
    chain.ry(0.7, 0)
    for qubit in range(5):
        chain.cx(qubit, qubit + 1)
    chain.measure(range(6), range(6))
    experiment = prepare_cutting_experiment(chain, 3)

    def estimated_error(spec):
        metrics = [
            compile_ensemble(sub, backend, spec)[1]
            for subs in experiment.subexperiments.values()
            for sub in subs
        ]
        return combine_subexperiment_metrics(metrics, experiment)["estimated_error"]

    trivial = StrategySpec(optimization_level=1, cutting=True, max_subcircuit_qubits=3)
    placed = cut.model_copy(update={"max_subcircuit_qubits": 3})
    assert estimated_error(placed) < 0.5 * estimated_error(trivial)
