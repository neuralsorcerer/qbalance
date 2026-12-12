# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import pickle
from decimal import Decimal, FloatOperation, localcontext
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.classical import expr

from qbalance.diagnostics.distribution import cvm_1d, emd_1d, ks_1d, weighted_cdf
from qbalance.metrics import extract_circuit_metrics
from qbalance.objectives import Objective
from qbalance.search.bandit import BanditSearcher
from qbalance.search.pareto import pareto_front
from qbalance.strategies import StrategySpec
from qbalance.transpile.noise_aware_layout import (
    _logical_interactions,
    estimate_circuit_error,
)


@pytest.mark.parametrize("branches", ["if_else", "nested_if", "switch", "default"])
def test_exhaustive_break_branches_only_execute_one_loop_iteration(branches):
    circuit = QuantumCircuit(2, 2)
    with circuit.for_loop(range(3)):
        circuit.cx(0, 1)
        if branches in ("if_else", "nested_if"):
            with circuit.if_test((circuit.clbits[0], 0)) as otherwise:
                if branches == "nested_if":
                    with circuit.if_test((circuit.clbits[1], 0)):
                        circuit.break_loop()
                circuit.break_loop()
            with otherwise:
                circuit.break_loop()
        else:
            with circuit.switch(circuit.clbits[0]) as case:
                with case(0):
                    circuit.break_loop()
                with case(1 if branches == "switch" else case.DEFAULT):
                    circuit.break_loop()
        circuit.cx(1, 0)

    single = QuantumCircuit(2, 2)
    single.cx(0, 1)
    backend = SimpleNamespace(target=None)

    assert extract_circuit_metrics(circuit) == extract_circuit_metrics(single)
    assert estimate_circuit_error(backend, circuit) == estimate_circuit_error(
        backend, single
    )
    assert _logical_interactions(circuit, 2)[1] == {(0, 1): 1.0}


def test_unreachable_continue_does_not_prevent_a_guaranteed_break():
    circuit = QuantumCircuit(2, 1)
    with circuit.for_loop(range(3)):
        circuit.cx(0, 1)
        with circuit.if_test((circuit.clbits[0], 0)):
            circuit.break_loop()
            circuit.continue_loop()
        circuit.break_loop()

    assert extract_circuit_metrics(circuit)["two_qubit_ops"] == 1


@pytest.mark.parametrize("barrier", [False, True])
def test_loop_depth_synchronizes_only_reachable_wires(barrier):
    circuit = QuantumCircuit(2, 1)
    for _ in range(3):
        circuit.x(0)
    with circuit.for_loop(range(3)):
        if barrier:
            circuit.barrier(0, 1)
        with circuit.if_test((circuit.clbits[0], 0)) as otherwise:
            circuit.break_loop()
        with otherwise:
            circuit.break_loop()
        circuit.cx(0, 1)
    circuit.x(1)

    assert extract_circuit_metrics(circuit)["depth"] == (4 if barrier else 3)


@pytest.mark.parametrize("operand", ["destination", "source"])
def test_indexed_classical_stores_only_synchronize_the_bits_they_use(operand):
    circuit = QuantumCircuit(2, 3)
    for _ in range(3):
        circuit.x(0)
    circuit.measure(0, 0)
    direct = circuit.copy()

    if operand == "destination":
        circuit.store(expr.index(circuit.cregs[0], 1), False)
        direct.store(direct.clbits[1], False)
    else:
        circuit.store(circuit.clbits[1], expr.index(circuit.cregs[0], 2))
        direct.store(direct.clbits[1], direct.clbits[2])
    circuit.measure(1, 1)
    direct.measure(1, 1)

    assert extract_circuit_metrics(circuit) == extract_circuit_metrics(direct)
    assert extract_circuit_metrics(circuit)["depth"] == 4


def test_finite_distances_can_span_more_than_float_max():
    limit = float(np.finfo(float).max)
    sample = [-limit, limit]
    assert emd_1d(sample, [limit]) == limit
    assert cvm_1d(sample, [limit]) == limit / 2.0
    with pytest.raises(ValueError, match="not finite"):
        emd_1d([-limit], [limit])


def test_representable_distance_when_rounded_cdf_overflows():
    limit = float(np.finfo(float).max)
    # The left and right masses are exactly equal. Rounding the already
    # normalized left masses can inflate their sum above 0.5.
    assert emd_1d([-limit, -limit, -limit, limit], [limit], [1, 6, 23, 30]) == limit


def test_emd_adds_subnormal_interval_contributions_before_rounding():
    step = float(np.finfo(float).smallest_subnormal)
    # The CDF difference is 1/4 on each of four intervals. Each contribution
    # rounds to zero alone, but their total is a representable float.
    assert (
        emd_1d([0, step, 2 * step, 3 * step], [step, 2 * step, 3 * step, 4 * step])
        == step
    )


def test_cvm_adds_subnormal_interval_contributions_before_rounding():
    step = float(np.finfo(float).smallest_subnormal)
    grid = [index * step for index in range(5)]
    # Zero-weight coordinates split the interval without changing the CDF
    # difference of 1/2. The sum of four squared-height areas is one step.
    assert cvm_1d(grid, grid, [1, 0, 0, 0, 1], [0, 0, 0, 0, 1]) == step


def test_wide_intervals_keep_small_cvm_contributions():
    # Two distributions differ by 1e-200 across an interval of width 1e308.
    distance = cvm_1d([0.0, 1e308], [1e308], w1=[1e-200, 1.0])
    assert distance == pytest.approx(1e-92, rel=1e-12, abs=0.0)


def test_zero_weight_tail_cannot_change_or_reverse_the_cdf():
    _, cdf = weighted_cdf(range(10), [1.0] * 9 + [0.0])
    assert np.all(np.diff(cdf) >= 0.0)
    assert cdf[-2] == cdf[-1] == 1.0


@pytest.mark.parametrize(
    "sample", [np.array([1 + 2j]), (v for v in [np.complex128(2j)]), [10**400]]
)
def test_non_real_or_unrepresentable_samples_raise_value_error(sample):
    with pytest.raises(ValueError, match="finite real numbers"):
        weighted_cdf(sample)


def test_advertised_objective_weights_agree_with_scoring():
    objective = Objective({"depth": 2.0})
    with pytest.raises(TypeError):
        objective.weights["depth"] = 9.0
    restored = pickle.loads(pickle.dumps(objective))
    assert restored.weights == objective.weights
    assert restored.score({"depth": 3.0}) == objective.score({"depth": 3.0}) == 6.0


@pytest.mark.parametrize("weight, expected", [(2.0, 6.0), (float("nan"), 0.0)])
def test_objective_snapshots_scalar_array_weights(weight, expected):
    source = np.array(weight)
    objective = Objective({"depth": source})
    source[...] = 7

    assert isinstance(objective.weights["depth"], float)
    assert objective.score({"depth": 3}) == expected
    restored = pickle.loads(pickle.dumps(objective))
    assert restored.score({"depth": 3}) == expected


def test_pareto_treats_unrepresentable_numeric_metrics_as_missing():
    items = [("huge", {"depth": 10**400}), ("small", {"depth": 1})]
    assert pareto_front(items, ["depth"]) == [1]


@pytest.mark.parametrize("keys", [("count",), ("count", "error")])
def test_pareto_distinguishes_adjacent_large_integer_metrics(keys):
    base = 2**53
    items = [
        ("higher", {"count": base + 1, "error": 0.1}),
        ("numpy higher", {"count": np.int64(base + 1), "error": 0.1}),
        ("numpy scalar array higher", {"count": np.array(base + 1), "error": 0.1}),
        ("lower", {"count": base, "error": 0.1}),
        ("lower float", {"count": float(base), "error": 0.1}),
    ]
    assert pareto_front(items, keys) == [3, 4]


@pytest.mark.parametrize(
    "metric", [Decimal("0.5000000000000000001"), Fraction(1, 2) + Fraction(1, 2**60)]
)
def test_pareto_distinguishes_precise_rational_metrics(metric):
    items = [("higher", {"error": metric}), ("lower", {"error": 0.5})]
    assert pareto_front(items, ["error"]) == [1]


@pytest.mark.parametrize("keys", [("error",), ("error", "depth")])
def test_pareto_distinguishes_decimals_below_float_range(keys):
    tiny_negative = Decimal("-1e-1000000000")
    items = [
        ("tiny positive", {"error": Decimal("1e-400"), "depth": 1}),
        ("zero", {"error": 0.0, "depth": 1}),
        ("tiny negative", {"error": tiny_negative, "depth": 1}),
        ("array", {"error": np.array(tiny_negative), "depth": 1}),
        ("fraction", {"error": Fraction(1, 3), "depth": 1}),
        ("missing", {"depth": 1}),
    ]

    with localcontext() as context:
        context.traps[FloatOperation] = True
        assert pareto_front(items, keys) == [2, 3]
        assert not context.flags[FloatOperation]


def test_pareto_distinguishes_extended_numpy_float_metrics():
    if np.finfo(np.longdouble).nmant == np.finfo(float).nmant:
        pytest.skip("longdouble has the same precision as float")
    greater = np.nextafter(np.longdouble("0.5"), np.longdouble("1"))
    items = [
        ("higher", {"error": greater, "depth": 1}),
        ("array", {"error": np.array(greater), "depth": 1}),
        ("lower", {"error": 0.5, "depth": 1}),
    ]
    assert pareto_front(items, ["error", "depth"]) == [2]


def test_every_valid_strategy_has_serializable_fold_factors():
    with pytest.raises(ValueError, match="finite"):
        StrategySpec(zne=False, zne_factors=(float("nan"),))
    with pytest.raises(ValueError, match="boolean"):
        StrategySpec(num_twirls=np.bool_(True))


def test_bandit_posterior_with_finite_extreme_observations():
    # Each observation uses just the constant feature. With fixed or constant
    # adaptive noise the intercept is (2 / (sigma2 + 2)) * observation.
    large = 1e308
    constant = StrategySpec(optimization_level=0)
    for variance, expected_noise in [(1.0, 1.0), (None, 1e-6)]:
        model = BanditSearcher(sigma2=variance)
        model.observe(constant, large)
        model.observe(constant, large)
        mean, _ = model._posterior()
        assert mean[0] == pytest.approx(large * (2.0 / (expected_noise + 2.0)))
    # A sample variance beyond the float range still supplies finite
    # precision and mean, without overflow while computing the variance.
    model = BanditSearcher(sigma2=None)
    model.observe(constant, -large)
    model.observe(StrategySpec(optimization_level=1), large)
    mean, precision = model._posterior()
    assert mean[0] == 0.0
    assert mean[1] == pytest.approx(5e-309, rel=1e-12, abs=0.0)
    assert np.all(np.isfinite(precision))


@pytest.mark.parametrize(
    "distance, expected", [(emd_1d, 1.0), (ks_1d, 1e-16), (cvm_1d, 1e-16)]
)
def test_tiny_probability_in_either_tail_contributes_to_distance(distance, expected):
    for endpoint in (-1e16, 1e16):
        observed = distance([0, endpoint], [0], w1=[1.0, 1e-16])
        assert observed == pytest.approx(expected, rel=1e-12, abs=0.0)


@pytest.mark.parametrize("complex_value", [np.complex64(2 + 1j), np.complex128(2 + 1j)])
def test_complex_metrics_and_weights_cannot_silently_contribute(complex_value):
    obj = Objective({"depth": 1.0, "invalid_weight": complex_value})
    assert obj.score({"depth": complex_value, "invalid_weight": 3}) == 0.0
    assert pareto_front(
        [(0, {"depth": complex_value}), (1, {"depth": 3})], ["depth"]
    ) == [1]
    with pytest.raises(ValueError, match="score must be finite"):
        BanditSearcher().observe(StrategySpec(), complex_value)
    with pytest.raises(ValueError, match="alpha"):
        BanditSearcher(alpha=complex_value)


@pytest.mark.parametrize(
    "temporal",
    [np.timedelta64(1, "ns"), np.array(np.datetime64(1, "ns"))],
)
def test_temporal_scalars_cannot_be_used_as_real_objective_metrics(temporal):
    assert Objective({"depth": 1.0}).score({"depth": temporal}) == 0.0
    assert Objective({"depth": temporal}).score({"depth": 2}) == 0.0
    assert pareto_front([(0, {"depth": temporal}), (1, {"depth": 3})], ["depth"]) == [1]


def test_masked_scalar_cannot_be_used_as_measured_objective_data():
    masked = np.ma.array(7, mask=True)
    objective = Objective({"depth": masked})

    assert Objective({"depth": 1}).score({"depth": masked}) == 0.0
    assert pareto_front([(0, {"depth": masked}), (1, {"depth": 10})], ["depth"]) == [1]

    masked.mask = False
    assert objective.score({"depth": 2}) == 0.0
    restored = pickle.loads(pickle.dumps(objective))
    assert restored.score({"depth": 2}) == 0.0


@pytest.mark.parametrize(
    "metric, expected", [(ks_1d, 2.5e-17), (emd_1d, 0.5), (cvm_1d, 1.25e-17)]
)
def test_interior_weight_changes_nearly_identical_cdfs(metric, expected):
    # A small additional mass at the midpoint changes both halves of the CDF,
    # even though both distributions round to probability 0.5 on each side.
    result = metric(
        iter([0.0, 2e16]),
        iter([0.0, 1e16, 2e16]),
        iter([1.0, 1.0]),
        iter([1.0, 1e-16, 1.0]),
    )
    assert result == pytest.approx(expected, rel=1e-12, abs=0.0)


def test_representable_distance_when_normalized_weight_underflows():
    result = emd_1d([-1e300, 0.0], [0.0], w1=[1e-200, 1e200])
    assert result == pytest.approx(1e-100, rel=1e-12, abs=0.0)
