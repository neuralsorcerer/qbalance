from fractions import Fraction
from math import comb, prod

import pytest

from qbalance.mitigation import zne_extrapolate_counts, zne_sampling_overhead


def test_overdetermined_zne_fits_nonpolynomial_data_and_matches_exact_overhead():
    degree = 40
    factors = list(range(3, 87, 2))
    # Finite differences annihilate any polynomial below degree 41 on
    # equally spaced nodes. This residual is orthogonal to the fitted space.
    residual = [(-1) ** i * comb(degree + 1, i) for i in range(len(factors))]
    baseline = max(map(abs, residual))
    counts = [{"0": 3 * baseline - r, "1": baseline + r} for r in residual]

    assert zne_extrapolate_counts(factors, counts, degree=degree) == {
        "0": 0.75,
        "1": 0.25,
    }

    # Start from the full interpolation weights and remove their component
    # along the single direction excluded by the least-squares degree.
    lagrange = [
        prod(Fraction(x, x - node) for x in factors if x != node) for node in factors
    ]
    component = sum(w * r for w, r in zip(lagrange, residual)) / sum(
        r**2 for r in residual
    )
    fit_weights = [w - component * r for w, r in zip(lagrange, residual)]
    expected = (len(factors) + 1) * sum(w**2 for w in fit_weights)
    assert zne_sampling_overhead(factors, degree=degree) == float(expected)


def test_overdetermined_zne_retains_small_scales_in_a_wide_range():
    factors = [1, 3, 5, 10**18 + 1]
    base = 2**62
    counts = [{"0": 3 * base - factor, "1": base + factor} for factor in factors]

    assert zne_extrapolate_counts(factors, counts, degree=2) == {"0": 0.75, "1": 0.25}


def test_overdetermined_zne_weights_every_observation_at_repeated_scales():
    factors = [1, 1, 3, 3, 5, 7]
    counts = [{"0": 20 - odd, "1": odd} for odd in (9, 9, 11, 12, 14, 12)]

    # The rational normal equations give observation weights
    # (129, 129, -37, -37, -66, 42) / 160.
    assert zne_extrapolate_counts(factors, counts, degree=2) == {
        "0": 2149 / 3200,
        "1": 1051 / 3200,
    }
    # Both factor-one observations reuse the unfolded run. Each other
    # observation carries its own shot noise, even at the same scale.
    assert zne_sampling_overhead(factors, degree=2) == 37711 / 2560


@pytest.mark.parametrize(
    ("last_factor", "odd_mass"),
    [
        (4.5, Fraction(470169551, 1150758400)),
        (4.25, Fraction(1090351265119, 2658323646725)),
    ],
    ids=["one-extra-scale", "two-extra-scales"],
)
def test_near_interpolation_zne_matches_exact_fit_at_irregular_repeated_scales(
    last_factor, odd_mass
):
    factors = [4.5, 1.0, 2.5, 10.5, 1.0, 8.5, last_factor]
    counts = [{"0": 100 - odd, "1": odd} for odd in (39, 30, 34, 52, 43, 45, 28)]

    # The expected masses come from solving the rational normal equations.
    assert zne_extrapolate_counts(factors, counts, degree=3) == {
        "0": float(1 - odd_mass),
        "1": float(odd_mass),
    }

    # Folding realizes (5, 1, 3, 11, 1, 9, 5). Its two unfolded samples
    # share shot noise, while each repeated factor-five run is independent.
    assert zne_sampling_overhead(factors, degree=3) == 189956073 / 8620096


def test_general_zne_matches_exact_fit_at_irregular_repeated_scales():
    factors = [4.5, 1, 2.5, 10.5, 1, 8.5, 4.25, 13.75, 17.25]
    counts = [
        {"0": 100 - odd, "1": odd} for odd in (39, 30, 34, 52, 43, 45, 28, 57, 63)
    ]
    counts[4] = {"0": 114, "1": 86}

    # The rational normal equations weight observations equally, including
    # the repeated factor-one observation with twice the shot count.
    odd_mass = Fraction(788445845933913361, 2016413099170788200)
    assert zne_extrapolate_counts(factors, counts, degree=3) == {
        "0": float(1 - odd_mass),
        "1": float(odd_mass),
    }
    assert zne_sampling_overhead(factors, degree=3) == 607417878487217 / 37615363131072


def test_general_zne_preserves_exact_fit_across_extreme_scale_range():
    factors = [1, 1, 3, 5, 7, 9, 2**900 + 1, 2**950 + 1, 2**1000 + 1]
    counts = [{"0": 64 - odd, "1": odd} for odd in (16, 17, 12, 22, 12, 17, 16, 16, 16)]

    # The finite-difference residual across scales 1, 3, 5, 7 and 9 is
    # orthogonal to every cubic. Even the largest factors keep the fit
    # and the overhead finite.
    assert zne_extrapolate_counts(factors, counts, degree=3) == {"0": 0.75, "1": 0.25}
    assert zne_sampling_overhead(factors, degree=3) == 16 / 9


@pytest.mark.parametrize(
    ("power", "units", "expected_overhead"),
    [
        (70, 1, 3.049284194513224e122),
        (70, 2**120 + 1, 3.049284194513224e122),
        (200, 1, None),
    ],
    ids=["finite-overhead", "rescaled-factors", "overhead-overflow"],
)
def test_general_zne_preserves_clustered_fit_at_a_large_offset(
    power, units, expected_overhead
):
    center = 2**power + 1
    factors = [center + offset for offset in (-8, -4, -2, 0, 2, 4, 8, -8, 8)]
    shots = 4 * (center - 1)
    residuals = [-1, 1, -4, 6, -4, 1, -1, 1, 1]
    odd_counts = [
        shots // 4 + factor + (shots // 64) * residual
        for factor, residual in zip(factors, residuals)
    ]
    counts = [{"0": shots - odd, "1": odd} for odd in odd_counts]
    scales = [factor * units for factor in factors]

    # Unequal repeats cancel at each endpoint. The interior finite difference
    # is orthogonal to every cubic, so the extrapolated affine signal is 1/4.
    assert zne_extrapolate_counts(scales, counts, degree=3) == {"0": 0.75, "1": 0.25}
    # The overhead reference comes from solving the centered normal equations.
    if expected_overhead is None:
        with pytest.raises(ValueError, match="numerical range"):
            zne_sampling_overhead(scales, degree=3)
    else:
        assert zne_sampling_overhead(scales, degree=3) == expected_overhead


def test_general_zne_fits_adjacent_float_scales_near_one():
    factors = [1.0 + i * 2.0**-52 for i in range(7)]
    shots = 2**56
    residuals = [1, -4, 6, -4, 1, 0, 0]
    odd_counts = [
        shots // 4 + 2**52 + i + residual * (shots // 64)
        for i, residual in enumerate(residuals)
    ]
    counts = [{"0": shots - odd, "1": odd} for odd in odd_counts]

    assert zne_extrapolate_counts(factors, counts, degree=3) == {"0": 0.75, "1": 0.25}


def test_default_zne_fit_preserves_a_small_probability_after_cancellation():
    total = 2**60
    odd_counts = [total // 4 + 1, total // 8, 3 * total // 4]
    counts = [{"0": total - odd, "1": odd} for odd in odd_counts]

    # The terms of order one cancel under the weights (13/12, 1/3, -5/12).
    expected_odd = float(Fraction(13, 12 * total))
    assert zne_extrapolate_counts([1, 3, 5], counts) == {
        "0": 1.0,
        "1": expected_odd,
    }
