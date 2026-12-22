# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from collections import UserList, deque
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

from qbalance.diagnostics import distribution
from qbalance.diagnostics.distribution import cvm_1d, emd_1d, ks_1d


def test_metrics_zero_for_identical():

    x = [0, 1, 2, 3, 4]
    assert emd_1d(x, x) == 0.0
    assert ks_1d(x, x) == 0.0
    assert cvm_1d(x, x) == 0.0


@pytest.mark.parametrize(
    "temporal",
    [
        np.array(["2026-12-06"], dtype="datetime64[D]"),
        np.array([1], dtype="timedelta64[D]"),
        np.array([np.timedelta64(1, "ns")], dtype=object),
    ],
)
def test_temporal_samples_and_weights_require_explicit_numeric_conversion(temporal):
    with pytest.raises(ValueError, match="Input samples"):
        distribution.weighted_cdf(temporal)
    with pytest.raises(ValueError, match="Weights"):
        distribution.weighted_cdf([0], temporal)


@pytest.mark.parametrize(
    "data",
    [
        np.ma.array([0, 100], mask=[False, True]),
        [0, np.ma.masked],
        np.array([0, np.ma.masked], dtype=object),
    ],
)
def test_distribution_rejects_masked_samples_and_weights(data):
    with pytest.raises(ValueError, match="Input samples"):
        distribution.weighted_cdf(data)
    with pytest.raises(ValueError, match="Weights"):
        distribution.weighted_cdf([0, 100], data)


def test_masked_iterable_is_rejected_and_unmasked_array_is_usable():
    with pytest.raises(ValueError, match="Input samples"):
        emd_1d(iter([0, np.ma.masked]), [0])
    unmasked = np.ma.array([0, 100], mask=[False, False])
    assert emd_1d(unmasked, [0]) == 50.0


@pytest.mark.parametrize("container", [deque, UserList])
def test_non_numpy_sequences_reject_masks_before_dtype_inference(container):
    with pytest.raises(ValueError, match="Input samples"):
        distribution.weighted_cdf(container([1.0, np.ma.masked]))


def test_array_provider_shape_is_preserved_before_validation():
    class MatrixWithLabels:
        def __array__(self, dtype=None, copy=None):
            return np.asarray([[1, 2], [3, 4]], dtype=dtype)

        def __iter__(self):
            return iter([0, 1])

    with pytest.raises(ValueError, match="one-dimensional"):
        distribution.weighted_cdf(MatrixWithLabels())


@pytest.mark.parametrize(
    "entry",
    [
        np.timedelta64(1, "ns"),
        np.datetime64("2026-01-01", "D"),
        np.complex128(2 + 3j),
        np.ma.masked,
        Decimal("1e-400"),
        Fraction(1, 10**400),
    ],
    ids=[
        "duration",
        "date",
        "complex",
        "mask",
        "decimal-underflow",
        "fraction-underflow",
    ],
)
def test_object_scalar_arrays_cannot_hide_invalid_inputs(entry):
    boxed = np.empty((), dtype=object)
    boxed[()] = entry
    values = np.fromiter([0.5, boxed], dtype=object)

    with pytest.raises(ValueError, match="Input samples"):
        distribution.weighted_cdf(values)
    with pytest.raises(ValueError, match="Weights"):
        emd_1d([0, 1], [0], w1=values)


@pytest.mark.parametrize("dtype", ["datetime64[D]", "timedelta64[ns]"])
def test_native_temporal_scalar_arrays_are_rejected_before_numeric_conversion(dtype):
    values = [0.5, np.array(1, dtype=dtype)]

    with pytest.raises(ValueError, match="Input samples"):
        distribution.weighted_cdf(values)
    with pytest.raises(ValueError, match="Weights"):
        distribution.weighted_cdf([0, 1], values)


@pytest.mark.parametrize("storage", ["float32", "object", "mixed"])
def test_signaling_nan_is_rejected_without_cast_warnings(storage):
    values = np.array([0x7F800001, 0x3F800000], dtype=np.uint32).view(np.float32)
    if storage == "object":
        values = np.fromiter([values[0], 1.0], dtype=object)
    elif storage == "mixed":
        values = [values[0], 1.0]

    with np.errstate(invalid="warn"):
        with pytest.raises(ValueError, match="Input samples"):
            distribution.weighted_cdf(values)
        with pytest.raises(ValueError, match="Weights"):
            emd_1d([0, 1], [0], w1=values)
        assert np.geterr()["invalid"] == "warn"


@pytest.mark.parametrize("dtype", [np.longdouble, object])
def test_wider_nonzero_inputs_cannot_silently_become_zero(dtype):
    too_small = np.finfo(np.longdouble).smallest_subnormal
    if too_small >= np.finfo(float).smallest_subnormal:
        pytest.skip("longdouble has the same minimum nonzero value as float")
    tiny_values = np.array([too_small, 2 * too_small], dtype=dtype)
    with pytest.raises(ValueError, match="Input samples"):
        distribution.weighted_cdf(tiny_values)
    with pytest.raises(ValueError, match="Weights"):
        distribution.weighted_cdf([0, 1], tiny_values)
    with pytest.raises(ValueError, match="Weights"):
        emd_1d([0, 1e308], [1e308], tiny_values)


@pytest.mark.parametrize("tiny", ["1e-400", b"-1e-400"])
def test_nonzero_numeric_text_cannot_silently_become_zero(tiny):
    with pytest.raises(ValueError, match="Input samples"):
        distribution.weighted_cdf([tiny])
    with pytest.raises(ValueError, match="Weights"):
        distribution.weighted_cdf([0], [tiny])
    _, cdf = distribution.weighted_cdf([0, 1], ["0e-400", "1"])
    assert cdf.tolist() == [0.0, 1.0]


def test_distances_keep_long_decimal_coefficients_on_the_pure_backend(monkeypatch):
    from _pydecimal import Decimal

    from qbalance import _decimal_values

    monkeypatch.setattr(distribution, "Decimal", Decimal)
    monkeypatch.setattr(_decimal_values, "Decimal", Decimal)
    scale = 10**4501
    above_one = Decimal((0, (1,) + (0,) * 4500 + (1,), -4501))

    support, cdf = distribution.weighted_cdf([1, above_one])
    assert support.tolist() == [1, Fraction(scale + 1, scale)]
    assert cdf.tolist() == [0.5, 1.0]
    assert ks_1d([above_one], [1]) == 1.0

    _, cdf = distribution.weighted_cdf([0, 1], [above_one, 2])
    assert cdf.tolist() == [float(Fraction(scale + 1, 3 * scale + 1)), 1.0]

    _, cdf = distribution.weighted_cdf([0, 1], ["0e" + "0" * 4500, "1"])
    assert cdf.tolist() == [0.0, 1.0]


def test_nonzero_numpy_string_dtype_values_cannot_silently_become_zero():
    string_dtype = getattr(getattr(np, "dtypes", None), "StringDType", None)
    if string_dtype is None:
        pytest.skip("requires NumPy StringDType")
    values = np.array(["1e-400", "1.0"], dtype=string_dtype())

    with pytest.raises(ValueError, match="Input samples"):
        distribution.weighted_cdf(values)
    with pytest.raises(ValueError, match="Weights"):
        distribution.weighted_cdf([0, 1], values)


@pytest.mark.parametrize("text", ["0.1", b"0.1"])
def test_numeric_text_does_not_change_a_native_float_before_conversion(text):
    lower, upper = 0.1, float(np.float32(0.1))
    samples = [np.float32(0.1), text]

    support, cdf = distribution.weighted_cdf(iter(samples))
    assert support.tolist() == [lower, upper]
    assert cdf.tolist() == [0.5, 1.0]
    assert emd_1d(samples, [text]) == (upper - lower) / 2
    assert ks_1d(samples, [text]) == 0.5

    exact = Fraction(upper) / (Fraction(upper) + Fraction(lower))
    _, weighted = distribution.weighted_cdf([0, 1], samples)
    assert weighted.tolist() == [float(exact), 1.0]


def test_numeric_text_preserves_an_extended_numpy_coordinate():
    if np.finfo(np.longdouble).nmant == np.finfo(float).nmant:
        pytest.skip("longdouble has the same precision as float")
    lower = np.longdouble("0.5")
    upper = np.nextafter(lower, np.longdouble("1"))

    assert emd_1d([upper, "0.5"], ["0.5"]) == float(upper - lower) / 2


@pytest.mark.parametrize(
    ("baseline", "entry", "width"),
    [
        (float(2**53), 2**53 + 1, 1.0),
        (0.5, Decimal("0.5000000000000000001"), 1e-19),
    ],
    ids=["integer", "decimal"],
)
def test_boxed_exact_coordinates_and_weights_survive_conversion(baseline, entry, width):
    boxed = np.array(entry)
    samples = [baseline, boxed]
    support, cdf = distribution.weighted_cdf(samples)

    assert support.tolist() == [baseline, Fraction(entry)]
    assert cdf.tolist() == [0.5, 1.0]
    assert emd_1d(iter(samples), [baseline]) == width / 2

    # Equal raw weights give exactly one half. The two exact values differ.
    reference = Fraction(baseline) / (Fraction(baseline) + Fraction(entry))
    assert ks_1d([0, 1], [0, 1], samples, [baseline, baseline]) == float(
        Fraction(1, 2) - reference
    )


def test_large_integer_support_keeps_distinct_adjacent_coordinates():
    base = 2**53
    samples = np.array([base + 1, base], dtype=np.int64)
    support, cdf = distribution.weighted_cdf(samples, [3, 1])
    assert support.tolist() == [base, base + 1]
    assert cdf.tolist() == [0.25, 1.0]
    assert emd_1d([base + 1], [base]) == 1.0


def test_large_integer_weights_are_normalized_before_rounding():
    base = 2**53
    weights = np.array([base - 5, base + 3], dtype=np.uint64)
    _, cdf = distribution.weighted_cdf([0, 1], weights)
    assert cdf.tolist() == [(base - 5) / (2 * base - 2), 1.0]


def test_extended_numpy_coordinates_remain_distinct_after_validation():
    if np.finfo(np.longdouble).nmant == np.finfo(float).nmant:
        pytest.skip("longdouble has the same precision as float")
    lower = np.longdouble("0.5")
    upper = np.nextafter(lower, np.longdouble("1"))
    width = float(upper - lower)
    support, cdf = distribution.weighted_cdf(np.array([lower, upper]))
    assert support[0] == lower and support[1] == upper
    assert cdf.tolist() == [0.5, 1.0]
    assert emd_1d([lower], [upper]) == width
    assert cvm_1d([lower], [upper]) == width
    assert ks_1d([lower], [upper]) == 1.0


@pytest.mark.parametrize("dtype", [np.longdouble, object])
def test_distances_keep_differences_from_extended_numpy_weights(dtype):
    if np.finfo(np.longdouble).nmant == np.finfo(float).nmant:
        pytest.skip("longdouble has the same precision as float")
    lower = np.longdouble("0.5")
    upper = np.nextafter(lower, np.longdouble("1"))
    exact_lower = Fraction(*lower.as_integer_ratio())
    exact_upper = Fraction(*upper.as_integer_ratio())
    difference = Fraction(1, 2) - exact_lower / (exact_lower + exact_upper)
    baseline = [lower, lower]
    weighted = np.array([lower, upper], dtype=dtype)
    sample = [0, 1]
    assert emd_1d(sample, sample, baseline, weighted) == float(difference)
    assert cvm_1d(sample, sample, baseline, weighted) == float(difference**2)
    assert ks_1d(sample, sample, baseline, weighted) == float(difference)


def test_distances_keep_differences_from_large_adjacent_integer_weights():
    base = 2**53
    denominator = 2 * (2 * base + 1)
    first, second = [base, base + 1], [base, base]
    assert emd_1d([0, 1], [0, 1], first, second) == 1 / denominator
    assert ks_1d([0, 1], [0, 1], first, second) == 1 / denominator
    assert cvm_1d([0, 1], [0, 1], first, second) == 1 / denominator**2


@pytest.mark.parametrize(
    ("lower", "upper"),
    [
        (Decimal("0.5"), Decimal("0.5000000000000000001")),
        (Fraction(1, 3), Fraction(1, 3) + Fraction(1, 10**19)),
    ],
)
def test_diagnostics_keep_distinct_rational_coordinates(lower, upper):
    support, cdf = distribution.weighted_cdf([upper, lower])
    width = float(Fraction(upper) - Fraction(lower))

    assert support.tolist() == [lower, upper]
    assert cdf.tolist() == [0.5, 1.0]
    assert emd_1d([lower], [upper]) == width
    assert cvm_1d([lower], [upper]) == width
    assert ks_1d([lower], [upper]) == 1.0


@pytest.mark.parametrize("number_type", [Decimal, Fraction])
def test_distances_keep_small_differences_in_rational_weights(number_type):
    lower = number_type("0.5")
    upper = number_type("0.5000000000000000001")
    sample = [0, 1]
    baseline, weighted = [lower, lower], [lower, upper]
    difference = Fraction(1, 2) - Fraction(lower) / (Fraction(lower) + Fraction(upper))

    assert emd_1d(sample, sample, baseline, weighted) == float(difference)
    assert cvm_1d(sample, sample, baseline, weighted) == float(difference**2)
    assert ks_1d(sample, sample, baseline, weighted) == float(difference)


def test_rational_coordinates_and_weights_can_have_coprime_denominators():
    assert emd_1d([Fraction(1, 3)], [Fraction(1, 5)]) == 2 / 15

    _, cdf = distribution.weighted_cdf([0, 1], [Fraction(1, 3), Fraction(1, 5)])
    assert cdf.tolist() == [5 / 8, 1.0]


@pytest.mark.parametrize("underflow", ["raise", "warn"])
def test_normalization_handles_expected_underflow_with_strict_numpy(underflow):
    with np.errstate(under=underflow):
        _, cdf = distribution.weighted_cdf([0, 1], [1e-200, 1e200])
        distance = emd_1d([-1e300, 0], [0], [1e-200, 1e200])
        ks = ks_1d([0, 1, 2], [0, 1, 2], [3e-308, 1, 1], [4e-308, 1, 1])

    assert cdf.tolist() == [0.0, 1.0]
    assert distance == pytest.approx(1e-100, rel=1e-12, abs=0.0)
    assert ks == pytest.approx(5e-309, rel=1e-12, abs=0.0)


def test_weighted_cdf_aggregates_duplicate_weights_before_rounding_tiny_mass():
    weights = [2e-16, 2e-16, 1e308]
    exact_weights = list(map(Fraction, weights))
    expected = float(sum(exact_weights[:2]) / sum(exact_weights))

    with np.errstate(under="raise"):
        support, cdf = distribution.weighted_cdf([0.0, 0.0, 1.0], weights)

    assert support.tolist() == [0.0, 1.0]
    assert expected > 0.0
    assert cdf.tolist() == [expected, 1.0]


def test_weighted_cdf_keeps_tiny_weights_that_change_a_rounded_prefix():
    weights = [1.0, 2.0**-54, 2.0**-54]
    expected = float(Fraction(2**53, 2**53 + 1))

    support, cdf = distribution.weighted_cdf([0, 1, 2], weights)

    assert support.tolist() == [0, 1, 2]
    assert cdf.tolist() == [expected, 1.0, 1.0]


@pytest.mark.parametrize(
    ("samples", "weights", "expected"),
    [
        ([0, 1], [1.0, 5.0], [1 / 6, 1.0]),
        ([0, 0, 1, 2], [1.0, 1.0, 1.0, 2.0], [2 / 5, 3 / 5, 1.0]),
        ([0, 1, 2], [0.25, 0.25 + 2.0**-54, 0.5 - 2.0**-54], [0.25, 0.5, 1.0]),
        ([1, 0, 2], [0.6, 0.9, 7.0], [0.10588235294117647, 0.17647058823529413, 1.0]),
        ([0, 1], [float(2**53), 1.0], [2**53 / (2**53 + 1), 1.0]),
    ],
    ids=[
        "ordinary-counts",
        "duplicate-coordinates",
        "round-to-even",
        "reordered-binary-weights",
        "total-above-exact-float-integers",
    ],
)
def test_weighted_cdf_rounds_exact_prefix_ratios_once(samples, weights, expected):
    support, cdf = distribution.weighted_cdf(samples, weights)
    reverse_support, reverse_cdf = distribution.weighted_cdf(
        samples[::-1], weights[::-1]
    )

    assert support.tolist() == reverse_support.tolist() == sorted(set(samples))
    assert cdf.tolist() == reverse_cdf.tolist() == expected


def test_weighted_cdf_accumulates_many_small_weights_without_rounding_the_prefix():
    tail = 3e-16
    size = 1000
    denominator = 1 + size * Fraction(tail)
    expected = [float((1 + i * Fraction(tail)) / denominator) for i in range(size + 1)]

    _, cdf = distribution.weighted_cdf(range(size + 1), [1.0] + [tail] * size)

    assert cdf.tolist() == expected


@pytest.mark.parametrize(("distance", "power"), [(emd_1d, 1), (cvm_1d, 2)])
def test_distances_accumulate_small_masses_before_subtracting_cdfs(distance, power):
    size = 10_000
    upper = 10**15
    step = Fraction(1, 2**14)
    mass = Fraction(1e-16)
    tail_a = Fraction(1.1)
    tail_b = Fraction(1.1 + 4e-8)
    prefix = 1 + size * mass
    total_a, total_b = prefix + tail_a, prefix + tail_b
    # The first intervals differ by the position of the unit mass. The
    # longest interval has an almost equal CDF and a much greater width.
    expected = sum(
        ((1 + i * mass) / total_a - ((i + 1) * mass) / total_b) ** power
        for i in range(size)
    )
    expected *= step
    expected += (upper - size * step) * (prefix / total_a - prefix / total_b) ** power
    samples = [i * float(step) for i in range(size + 1)]
    samples.append(float(upper))
    small_weights = [float(mass)] * size
    weights_a = [1.0, *small_weights, float(tail_a)]
    weights_b = [*small_weights, 1.0, float(tail_b)]

    assert distance(samples, samples, weights_a, weights_b) == pytest.approx(
        float(expected), rel=2e-8
    )


@pytest.mark.parametrize(("distance", "power"), [(ks_1d, 1), (emd_1d, 1), (cvm_1d, 2)])
def test_weighted_distances_preserve_the_order_of_nearby_cdf_gaps(distance, power):
    samples = [0, 1, 1]
    unit = 2.0**-56
    expected = []
    measured = []
    for offset in (40, 95):
        first = [0.31, 0.69, offset * unit]
        second = [0.3099999, 0.6900001, (offset + 3) * unit]
        difference = Fraction(first[0]) / sum(map(Fraction, first)) - Fraction(
            second[0]
        ) / sum(map(Fraction, second))
        expected.append(float(difference**power))
        with np.errstate(all="raise"):
            measured.append(distance(samples, samples, first, second))

    assert expected[0] > expected[1]
    assert measured == expected


@pytest.mark.parametrize(("distance", "power"), [(ks_1d, 1), (emd_1d, 1), (cvm_1d, 2)])
def test_unweighted_distances_preserve_the_order_of_nearby_cdf_gaps(distance, power):
    expected = []
    measured = []
    for first_zero, first_total, second_zero, second_total in (
        (12726, 27283, 10834, 23621),
        (5399, 27281, 5191, 27304),
    ):
        gap = Fraction(first_zero, first_total) - Fraction(second_zero, second_total)
        expected.append(float(gap**power))
        first = np.repeat([0.0, 1.0], [first_zero, first_total - first_zero])
        second = np.repeat([0.0, 1.0], [second_zero, second_total - second_zero])
        with np.errstate(all="raise"):
            measured.append(distance(first, second))

    assert expected[0] > expected[1]
    assert measured[0] > measured[1]
    assert measured == pytest.approx(expected, rel=2e-16, abs=0.0)


@pytest.mark.parametrize("shared_sample", [None, "before", "inside"])
@pytest.mark.parametrize(
    ("distance", "power", "samples"),
    [
        (emd_1d, 1, ((2.583485294133233, 25, 39), (4.9682409502562175, 8, 24))),
        (cvm_1d, 2, ((1.7305115292480187, 14, 37), (0.672117711840703, 17, 28))),
    ],
)
def test_unweighted_distance_rounds_a_constant_gap_once(
    shared_sample, distance, power, samples
):
    expected = []
    actual = []
    for width, lower_count, total in samples:
        first = np.repeat([0.0, width], [lower_count, total - lower_count])
        second = np.full(total, width)
        if shared_sample is not None:
            common = np.full(total, width / 2 if shared_sample == "inside" else -1.0)
            first = np.concatenate((common, first))
            second = np.concatenate((common, second))
        gap = Fraction(lower_count, first.size)
        expected.append(float(Fraction(width) * gap**power))
        with np.errstate(all="raise"):
            actual.append(distance(first, second))

    assert expected[0] < expected[1]
    assert actual == expected


@pytest.mark.parametrize(
    ("distance", "power", "samples"),
    [
        (
            emd_1d,
            1,
            (
                (np.nextafter(1.0, 0.0),) * 2 + (1.0,),
                (0.0, np.nextafter(1.0, 0.0), 2.0),
            ),
        ),
        (
            cvm_1d,
            2,
            (
                (1.0, np.nextafter(1.0, np.inf), 5.0),
                (0.0, np.nextafter(3.0, np.inf), np.nextafter(4.0, 0.0)),
            ),
        ),
    ],
)
def test_unweighted_distance_preserves_order_across_different_cdf_heights(
    distance, power, samples
):
    expected = []
    actual = []
    for sample in samples:
        coordinates = [Fraction(float(value)) for value in (0.0, *sample)]
        area = sum(
            (upper - lower) * Fraction(3 - index, 3) ** power
            for index, (lower, upper) in enumerate(zip(coordinates, coordinates[1:]))
        )
        expected.append(float(area))
        with np.errstate(all="raise"):
            actual.append(distance([0.0, 0.0, 0.0], sample))
            assert actual[-1] == distance([0.0, 0.0, 0.0], sample, [1, 1, 1])

    assert expected[0] < expected[1]
    assert actual == expected


@pytest.mark.parametrize(("distance", "power"), [(emd_1d, 1), (cvm_1d, 2)])
def test_unweighted_integral_allows_integer_area_above_int64(distance, power):
    start, end = -(2**61), 2**61
    sample = [start + 512, end, end + 512]
    exact_area = sum(
        (upper - lower) * Fraction(3 - index, 3) ** power
        for index, (lower, upper) in enumerate(
            zip((start, *sample[:-1]), sample, strict=True)
        )
    )

    with np.errstate(all="raise"):
        assert distance([float(start)] * 3, list(map(float, sample))) == float(
            exact_area
        )


@pytest.mark.parametrize(("distance", "power"), [(emd_1d, 1), (cvm_1d, 2)])
def test_unweighted_integral_handles_signed_coordinates_across_binary_exponents(
    distance, power
):
    largest = float(np.finfo(float).max)
    smallest = float(np.finfo(float).smallest_subnormal)
    first = [-largest, -0.5, smallest, 1.0, largest]
    second = [-largest, -0.125, 0.75, float(np.nextafter(1.0, 2.0)), largest]
    grid = sorted(set(first) | set(second))
    exact_area = Fraction()
    for lower, upper in zip(grid, grid[1:]):
        count1 = sum(x <= lower for x in first)
        count2 = sum(x <= lower for x in second)
        gap = Fraction(abs(count1 - count2), len(first))
        exact_area += (Fraction(upper) - Fraction(lower)) * gap**power

    with np.errstate(all="raise"):
        assert distance(first, second) == float(exact_area)


@pytest.mark.parametrize(("n1", "n2"), [(509, 521), (55_221, 56_327)])
def test_unweighted_cvm_integral_allows_gaps_above_exponent_bin_capacity(n1, n2):
    first = np.repeat([-0.5, 0.0], [n1 - 1, 1])
    second = np.repeat([1.0, 1.75], [1, n2 - 1])
    exact_area = Fraction(1, 2) * Fraction(n1 - 1, n1) ** 2 + 1
    exact_area += Fraction(3, 4) * Fraction(n2 - 1, n2) ** 2

    with np.errstate(all="raise"):
        assert cvm_1d(first, second) == float(exact_area)


@pytest.mark.parametrize(("distance", "expected"), [(emd_1d, 1.0), (cvm_1d, 0.5)])
def test_unweighted_distance_excludes_the_zero_gap_between_equal_height_intervals(
    distance, expected
):
    assert distance([0.0, 2.0], [1.0, 3.0]) == expected


def test_weighted_distances_align_subnormal_intervals_between_extreme_endpoints():
    maximum = float(np.finfo(float).max)
    step = 16 * float(np.finfo(float).smallest_subnormal)
    first = [-maximum, -step, -0.0, -0.0, maximum]
    second = [-maximum, 0.0, step, maximum]
    weights_a = [2, 1, 1, 1, 2]
    weights_b = [2, 1, 2, 2]
    # Outside the two subnormal intervals the distributions have equal mass.
    gaps = (Fraction(1, 7), Fraction(2, 7))

    with np.errstate(all="raise"):
        assert ks_1d(first, second, weights_a, weights_b) == float(max(gaps))
        assert emd_1d(first, second, weights_a, weights_b) == float(
            Fraction(step) * sum(gaps)
        )
        assert cvm_1d(first, second, weights_a, weights_b) == float(
            Fraction(step) * sum(gap**2 for gap in gaps)
        )


def test_weighted_cdf_divides_exact_prefixes_even_when_the_total_exceeds_float_range():
    maximum = np.finfo(float).max
    with np.errstate(all="raise"):
        _, cdf = distribution.weighted_cdf([0, 1, 2], [maximum, maximum, maximum / 2])

    assert cdf.tolist() == [0.4, 0.8, 1.0]


@pytest.mark.parametrize(("dtype", "extra"), [(float, 0), (np.uint64, 1)])
def test_weighted_cdf_groups_weights_beyond_uint64_capacity(dtype, extra):
    samples = [0, 1, 0, 0, 2, 3]
    weights = np.asarray([2**63 + extra, 2**62, 2**63, 1, 2**61, 0], dtype=dtype)
    first = 2**64 + 1 + extra
    total = first + 2**62 + 2**61

    with np.errstate(all="raise"):
        support, cdf = distribution.weighted_cdf(samples, weights)

    assert support.tolist() == [0, 1, 2, 3]
    assert cdf.tolist() == [first / total, (first + 2**62) / total, 1.0, 1.0]


@pytest.mark.parametrize("extra", [0, 1])
def test_weighted_cdf_rounds_the_ratio_of_large_duplicate_masses(extra):
    weights = [
        float(weight) for weight in (2**62, 2**62 - 1024, 2**63, 512, 512, extra)
    ]
    expected = (2**63 - 512) / (2**64 + extra)

    _, cdf = distribution.weighted_cdf([0, 0, 1, 1, 0, 1], weights)

    assert cdf.tolist() == [expected, 1.0]


@pytest.mark.parametrize("tail", [1.0, 1.0 - 2.0**-53])
def test_weighted_cdf_rounds_on_either_side_of_the_smallest_positive_midpoint(tail):
    tiny = float(np.finfo(float).smallest_subnormal)
    total = Fraction(tiny) + 1 + Fraction(tail)
    expected = float(Fraction(tiny) / total)

    with np.errstate(all="raise"):
        _, cdf = distribution.weighted_cdf([0, 1, 1], [tiny, 1.0, tail])

    assert cdf.tolist() == [expected, 1.0]


@pytest.mark.parametrize(
    ("distance", "expected"), [(emd_1d, 0.5), (cvm_1d, 0.25), (ks_1d, 0.5)]
)
def test_mixed_samples_preserve_integer_coordinates_before_float_coercion(
    distance, expected
):
    base = 2**53
    sample = (value for value in [float(base), base + 1])
    assert distance(sample, np.array([base + 1], dtype=np.uint64)) == expected


@pytest.mark.parametrize("distance", [emd_1d, cvm_1d, ks_1d])
def test_unweighted_distance_is_zero_for_replicated_samples(distance):
    sample = [0.0, 1e300, 2e300]
    assert distance(sample, sample * 13) == 0.0
    assert distance(sample, [0.0, 1e300, 3e300] * 13) > 0.0


def test_unweighted_distances_preserve_nearly_equal_empirical_probabilities():
    first = np.repeat([0.0, 1.0], [8192, 8193])
    second = np.repeat([0.0, 1.0], [8191, 8192])
    difference = abs(Fraction(8192, 16385) - Fraction(8191, 16383))

    assert emd_1d(first, second) == float(difference)
    assert ks_1d(first, second) == float(difference)
    assert cvm_1d(first, second) == float(difference**2)


def test_equal_unweighted_samples_keep_the_fast_zero_distance(monkeypatch):
    def unexpected_fallback(*args):
        pytest.fail("equal unweighted samples should have an exact zero distance")

    monkeypatch.setattr(distribution, "_exact_distance", unexpected_fallback)
    samples = np.arange(100, dtype=float)

    assert emd_1d(samples, samples[::-1]) == 0.0
    assert emd_1d(samples, np.tile(samples[::-1], 2)) == 0.0


@pytest.mark.parametrize("weight", [1.0, 0.0, -1.0])
def test_uniform_weights_give_the_exact_unweighted_cdf(weight):
    samples = [0, 1, 2] * 6
    unweighted = distribution.weighted_cdf(samples)
    weighted = distribution.weighted_cdf(samples, [weight] * len(samples))
    np.testing.assert_array_equal(weighted[0], unweighted[0])
    np.testing.assert_array_equal(weighted[1], unweighted[1])


@pytest.mark.parametrize("input_name", ["Input samples", "Weights"])
def test_values_outside_float_range_raise_value_error_without_warning(input_name):
    too_large = np.finfo(np.longdouble).max
    if too_large <= np.finfo(float).max:
        pytest.skip("longdouble has the same range as float on this platform")
    value = np.array([too_large], dtype=np.longdouble)
    samples = value if input_name == "Input samples" else [0.0]
    weights = value if input_name == "Weights" else None

    with pytest.raises(ValueError, match=rf"{input_name} must contain only finite"):
        distribution.weighted_cdf(samples, weights)


def test_ks_bounds():

    x1 = [0, 0, 0, 0]
    x2 = [1, 1, 1, 1]
    k = ks_1d(x1, x2)
    assert 0.0 <= k <= 1.0


def test_emd_positive():

    x1 = [0, 0, 0, 0]
    x2 = [2, 2, 2, 2]
    assert emd_1d(x1, x2) > 0


def test_weighted_metrics_expected_values():

    x1 = [0.0, 1.0]
    x2 = [1.0, 2.0]
    w1 = [0.75, 0.25]
    w2 = [0.25, 0.75]

    assert ks_1d(x1, x2, w1, w2) == pytest.approx(0.75)
    assert emd_1d(x1, x2, w1, w2) == pytest.approx(1.5)
    assert cvm_1d(x1, x2, w1, w2) == pytest.approx(1.125)


def test_invalid_inputs_raise_value_error():

    with pytest.raises(ValueError, match="non-empty"):
        ks_1d([], [1])

    with pytest.raises(ValueError, match="same length"):
        emd_1d([0, 1], [0, 1], w1=[1])

    with pytest.raises(ValueError, match="finite"):
        cvm_1d([0.0, float("nan")], [1.0, 2.0])

    with pytest.raises(ValueError, match="finite"):
        emd_1d([0.0, 1.0], [1.0, 2.0], w1=[0.5, float("inf")])


def test_non_1d_inputs_raise_value_error():

    with pytest.raises(ValueError, match="one-dimensional"):
        ks_1d([[0, 1], [2, 3]], [0, 1, 2, 3])

    with pytest.raises(ValueError, match="one-dimensional"):
        emd_1d([0, 1], [0, 1], w1=[[0.5, 0.5]])


def test_generator_input_is_supported_via_materialization():

    x = (float(i) for i in [0, 2, 4])
    values = distribution._as_1d_float_array(x, name="Input samples")
    np.testing.assert_allclose(values, np.array([0.0, 2.0, 4.0]))


def test_weights_fallback_to_uniform_when_clipped_total_is_zero():

    values, weights = distribution._to_np([1.0, 3.0], w=[-2.0, 0.0])
    np.testing.assert_allclose(values, np.array([1.0, 3.0]))
    np.testing.assert_allclose(weights, np.array([0.5, 0.5]))


def test_weight_normalization_avoids_overflow_and_preserves_ratios():

    _, weights = distribution._to_np([0.0, 1.0], w=[1e308, 5e307])
    np.testing.assert_allclose(weights, np.array([2.0 / 3.0, 1.0 / 3.0]))


def test_weighted_cdf_with_huge_weights_remains_well_formed():

    xs, cdf = distribution.weighted_cdf([0.0, 1.0], [1e308, 5e307])
    np.testing.assert_allclose(xs, np.array([0.0, 1.0]))
    np.testing.assert_allclose(cdf, np.array([2.0 / 3.0, 1.0]))


def test_weighted_cdf_sorts_and_accumulates_weights():

    xs, cdf = distribution.weighted_cdf([3.0, 1.0, 2.0], [0.2, 0.3, 0.5])
    np.testing.assert_allclose(xs, np.array([1.0, 2.0, 3.0]))
    np.testing.assert_allclose(cdf, np.array([0.3, 0.8, 1.0]))


def test_weighted_cdf_collapses_duplicate_support_points():

    xs, cdf = distribution.weighted_cdf([1.0, 1.0, 2.0], [0.2, 0.3, 0.5])
    np.testing.assert_allclose(xs, np.array([1.0, 2.0]))
    np.testing.assert_allclose(cdf, np.array([0.5, 1.0]))


def test_to_np_mixed_sign_weights_clip_and_renormalize_positive_mass():

    values, weights = distribution._to_np([0.0, 1.0, 2.0], w=[-3.0, 2.0, 6.0])
    np.testing.assert_allclose(values, np.array([0.0, 1.0, 2.0]))
    np.testing.assert_allclose(weights, np.array([0.0, 0.25, 0.75]))


def test_weighted_cdf_all_duplicate_support_collapses_to_single_point():

    xs, cdf = distribution.weighted_cdf([5.0, 5.0, 5.0], [0.2, 0.3, 0.5])
    np.testing.assert_allclose(xs, np.array([5.0]))
    np.testing.assert_allclose(cdf, np.array([1.0]))


def test_cdf_on_grid_zero_before_support():

    grid = np.array([-1.0, 1.5, 3.0])
    xs = np.array([1.0, 2.0])
    cdf = np.array([0.4, 1.0])
    out = distribution._cdf_on_grid(grid, xs, cdf)
    np.testing.assert_allclose(out, np.array([0.0, 0.4, 1.0]))


def test_single_point_grid_integration_paths_return_zero():

    x = [1.0]
    assert emd_1d(x, x) == 0.0
    assert cvm_1d(x, x) == 0.0
    assert (
        distribution._integrate_piecewise_constant(np.array([1.0]), np.array([0.0]))
        == 0.0
    )


def test_integrate_piecewise_constant_rejects_invalid_inputs():

    with pytest.raises(ValueError, match="same shape"):
        distribution._integrate_piecewise_constant(
            np.array([1.0, 2.0]), np.array([0.0])
        )

    with pytest.raises(ValueError, match="monotonically"):
        distribution._integrate_piecewise_constant(
            np.array([1.0, 2.0]), np.array([1.0, 0.0])
        )


def test_integrate_piecewise_constant_singleton_grid_rejects_non_finite_values():

    with pytest.raises(ValueError, match="finite real numbers"):
        distribution._integrate_piecewise_constant(
            np.array([float("nan")]), np.array([float("inf")])
        )


def test_integrate_piecewise_constant_rejects_non_finite_inputs():

    with pytest.raises(ValueError, match="finite real numbers"):
        distribution._integrate_piecewise_constant(
            np.array([1.0, float("nan")]), np.array([0.0, 1.0])
        )

    with pytest.raises(ValueError, match="finite real numbers"):
        distribution._integrate_piecewise_constant(
            np.array([1.0, 2.0]), np.array([0.0, float("inf")])
        )


def test_integrate_piecewise_constant_rejects_non_finite_integral_result():

    with pytest.raises(ValueError, match="not finite"):
        distribution._integrate_piecewise_constant(
            np.array([1e308, 1e308]), np.array([0.0, 2.0])
        )


def test_integrate_piecewise_constant_handles_large_cancelling_terms_without_warning():

    area = distribution._integrate_piecewise_constant(
        np.array([1e308, -1e308, 0.0]), np.array([0.0, 2.0, 4.0])
    )
    assert area == 0.0


def test_aligned_cdfs_returns_expected_shapes_and_values():

    grid, cdf1, cdf2 = distribution._aligned_cdfs([0.0, 1.0], [1.0, 2.0])
    np.testing.assert_allclose(grid, np.array([0.0, 1.0, 2.0]))
    np.testing.assert_allclose(cdf1, np.array([0.5, 1.0, 1.0]))
    np.testing.assert_allclose(cdf2, np.array([0.0, 0.5, 1.0]))


def test_aligned_cdfs_with_matching_support_values():

    grid, cdf1, cdf2 = distribution._aligned_cdfs(
        [0.0, 1.0, 2.0], [2.0, 0.0, 1.0], [0.2, 0.3, 0.5], [0.5, 0.2, 0.3]
    )
    np.testing.assert_allclose(grid, np.array([0.0, 1.0, 2.0]))
    np.testing.assert_allclose(cdf1, np.array([0.2, 0.5, 1.0]))
    np.testing.assert_allclose(cdf2, np.array([0.2, 0.5, 1.0]))


def test_aligned_cdfs_with_strictly_separated_supports_in_order():

    grid, cdf1, cdf2 = distribution._aligned_cdfs([0.0, 1.0], [2.0, 3.0])
    np.testing.assert_allclose(grid, np.array([0.0, 1.0, 2.0, 3.0]))
    np.testing.assert_allclose(cdf1, np.array([0.5, 1.0, 1.0, 1.0]))
    np.testing.assert_allclose(cdf2, np.array([0.0, 0.0, 0.5, 1.0]))


def test_aligned_cdfs_with_strictly_separated_supports_reverse_order():

    grid, cdf1, cdf2 = distribution._aligned_cdfs([3.0, 4.0], [0.0, 1.0])
    np.testing.assert_allclose(grid, np.array([0.0, 1.0, 3.0, 4.0]))
    np.testing.assert_allclose(cdf1, np.array([0.0, 0.0, 0.5, 1.0]))
    np.testing.assert_allclose(cdf2, np.array([0.5, 1.0, 1.0, 1.0]))


def test_aligned_cdfs_with_touching_support_boundary():

    grid, cdf1, cdf2 = distribution._aligned_cdfs([0.0, 1.0], [1.0, 2.0])
    np.testing.assert_allclose(grid, np.array([0.0, 1.0, 2.0]))
    np.testing.assert_allclose(cdf1, np.array([0.5, 1.0, 1.0]))
    np.testing.assert_allclose(cdf2, np.array([0.0, 0.5, 1.0]))


def test_aligned_cdfs_with_touching_support_boundary_reverse_order():

    grid, cdf1, cdf2 = distribution._aligned_cdfs([1.0, 2.0], [0.0, 1.0])
    np.testing.assert_allclose(grid, np.array([0.0, 1.0, 2.0]))
    np.testing.assert_allclose(cdf1, np.array([0.0, 0.5, 1.0]))
    np.testing.assert_allclose(cdf2, np.array([0.5, 1.0, 1.0]))


def test_aligned_cdfs_grid_matches_union_for_random_inputs():

    rng = np.random.default_rng(1234)
    for _ in range(200):
        x1 = rng.integers(-5, 6, size=20).astype(float)
        x2 = rng.integers(-5, 6, size=20).astype(float)
        grid, _, _ = distribution._aligned_cdfs(x1, x2)

        xs1, _ = distribution.weighted_cdf(x1)
        xs2, _ = distribution.weighted_cdf(x2)
        np.testing.assert_array_equal(grid, np.union1d(xs1, xs2))


def test_weighted_cdf_ends_exactly_at_one_under_roundoff():

    xs, cdf = distribution.weighted_cdf([0.0, 1.0, 2.0], [0.1, 0.2, 0.7])
    np.testing.assert_allclose(xs, np.array([0.0, 1.0, 2.0]))
    assert cdf[-1] == 1.0


def test_aligned_cdfs_end_exactly_at_one():

    grid, cdf1, cdf2 = distribution._aligned_cdfs(
        [0.0, 1.0, 2.0], [0.0, 1.0, 2.0], [0.1, 0.2, 0.7], [0.3, 0.3, 0.4]
    )
    np.testing.assert_allclose(grid, np.array([0.0, 1.0, 2.0]))
    assert cdf1[-1] == 1.0
    assert cdf2[-1] == 1.0


def test_as_1d_float_array_rejects_non_numeric_content():

    with pytest.raises(ValueError, match="finite real numbers"):
        distribution._as_1d_float_array(["invalid"], name="Input samples")


def test_as_1d_float_array_rejects_non_numeric_generator_content():

    with pytest.raises(ValueError, match="finite real numbers"):
        distribution._as_1d_float_array(
            (value for value in ["invalid"]), name="Input samples"
        )


def test_distance_metrics_stay_exact_at_extreme_magnitudes():
    """The overflow-avoiding integration must not cost accuracy.

    ``_integrate_piecewise_constant`` rescales both factors and recombines
    them with ``frexp``/``ldexp`` so huge supports cannot overflow the
    element-wise products.  Check the metrics that ride on it against values
    worked out by hand rather than only checking they stay finite.

    With ``x1 = [0, B]`` and ``x2 = [B/2, B]`` the CDFs on the grid
    ``[0, B/2, B]`` are ``[0.5, 0.5, 1]`` and ``[0, 0.5, 1]``, so the only
    non-zero difference is 0.5 over the first interval of width ``B/2``.
    """
    big = np.finfo(float).max / 8
    x1 = [0.0, big]
    x2 = [big / 2, big]

    assert emd_1d(x1, x2) == pytest.approx(0.5 * (big / 2), rel=1e-12, abs=0.0)
    assert cvm_1d(x1, x2) == pytest.approx(0.25 * (big / 2), rel=1e-12, abs=0.0)
    assert ks_1d(x1, x2) == pytest.approx(0.5, rel=1e-12, abs=0.0)


def test_distance_metrics_stay_exact_at_subnormal_magnitudes():
    """The same rescaling must not flush tiny supports to zero."""
    x1 = [1e-300, 2e-300]
    x2 = [3e-300, 4e-300]

    # On the grid [1, 2, 3, 4] * 1e-300 the CDFs are [.5, 1, 1, 1] and
    # [0, 0, .5, 1], so |F1 - F2| is [.5, 1, .5] across three equal intervals
    # of width 1e-300.  An absolute tolerance would pass on any value at this
    # magnitude, so compare relatively.
    assert emd_1d(x1, x2) == pytest.approx(2e-300, rel=1e-12, abs=0.0)
    assert cvm_1d(x1, x2) == pytest.approx(1.5e-300, rel=1e-12, abs=0.0)
    assert ks_1d(x1, x2) == pytest.approx(1.0, rel=1e-12, abs=0.0)


def test_emd_raises_when_cdf_rounding_hides_overflow():
    maximum = float(np.finfo(float).max)
    weights = [1.0, 1.0 - 2.0**-52, 2.0**-54]
    area = 2 * Fraction(maximum) / sum(map(Fraction, weights))

    with pytest.raises(OverflowError):
        float(area)
    with np.errstate(all="raise"), pytest.raises(ValueError, match="not finite"):
        emd_1d([-maximum, maximum, maximum], [maximum], weights)


@pytest.mark.parametrize(
    ("distance", "weight", "other_weight", "width", "power"),
    [
        (emd_1d, 1.0, 1.0 - 2.0**-53, 1, 1),
        (cvm_1d, 0.23570226039551584, 0.7642977396044841, 9, 2),
    ],
)
def test_subnormal_distance_rounds_after_exact_integration(
    distance, weight, other_weight, width, power
):
    tiny = float(np.finfo(float).smallest_subnormal)
    endpoint = width * tiny
    weights = [weight, other_weight]
    cdf = Fraction(weight) / sum(map(Fraction, weights))
    expected = float(Fraction(endpoint) * cdf**power)

    assert expected == tiny
    with np.errstate(all="raise"):
        assert distance([0.0, endpoint], [endpoint], weights) == expected


def test_integrate_piecewise_constant_allows_a_flat_grid_segment():
    """ "Non-decreasing" admits repeated grid points, which contribute nothing.

    Only a decreasing grid is an error.  Rejecting a zero-width interval too
    would turn a legitimate duplicate support point into a hard failure, and
    the existing test only covers the decreasing case.
    """
    values = np.array([1.0, 2.0, 3.0])
    grid = np.array([0.0, 1.0, 1.0])

    # 1.0 over [0, 1], then 2.0 over a zero-width interval.
    assert distribution._integrate_piecewise_constant(values, grid) == pytest.approx(
        1.0, rel=1e-12, abs=0.0
    )

    # A wholly flat grid encloses no area at all.
    assert (
        distribution._integrate_piecewise_constant(
            np.array([1.0, 2.0]), np.array([5.0, 5.0])
        )
        == 0.0
    )


def test_distances_do_not_modify_the_callers_weights():
    """Regression: negative weights were clamped in the caller's own array.

    ``np.asarray`` returns a float64 array unchanged, so the in-place clamp
    rewrote the weights the caller passed in.
    """
    w1 = np.array([1.0, -2.0, 3.0])
    w2 = np.array([-1.0, 2.0, 0.5])
    before = (w1.copy(), w2.copy())

    for distance in (ks_1d, emd_1d, cvm_1d):
        distance([1.0, 2.0, 3.0], [1.5, 2.5, 3.5], w1=w1, w2=w2)

    np.testing.assert_array_equal(w1, before[0])
    np.testing.assert_array_equal(w2, before[1])
