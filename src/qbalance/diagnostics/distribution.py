# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from collections.abc import Iterable
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from itertools import accumulate
from math import frexp, lcm
from numbers import Integral, Number
from typing import SupportsFloat, Tuple

import numpy as np

from qbalance._decimal_values import _decimal_ratio, _parse_finite_decimal
from qbalance.utils import _has_numpy_mask

_FLOAT_DTYPE = np.dtype(float)
_FLOAT_SIGNIFICAND_BITS = int(np.finfo(float).nmant) + 1
_LOW_SIGNIFICAND_BITS = (_FLOAT_SIGNIFICAND_BITS + 1) // 2


def _normalized_cumsum(weights: np.ndarray) -> np.ndarray:
    """Return the cumulative sum of normalized weights, ending at exactly 1.

    Normalize by the accumulated total so trailing zero-weight points keep
    the same probability even when cumulative addition rounds above or below 1.
    """
    if weights.dtype.kind == "O":
        integers = weights.tolist()
        total = sum(integers)
        return np.fromiter(
            (subtotal / total for subtotal in accumulate(integers)),
            dtype=float,
            count=len(integers),
        )
    cdf = np.cumsum(weights, dtype=float)
    if cdf.size:
        # A tail probability smaller than the float range rounds to zero.
        with np.errstate(under="ignore"):
            cdf /= cdf[-1]
    return cdf


def _exact_binary_weights(weights: np.ndarray) -> np.ndarray:
    """Express nonnegative binary64 weights with a common integer scale."""
    _, max_exponent = frexp(float(np.max(weights)))
    uint_bits = np.iinfo(np.uint64).bits
    with np.errstate(under="ignore"):
        units = np.ldexp(weights, uint_bits - max_exponent)
    if np.array_equal(units, np.floor(units)) and np.array_equal(
        units == 0, weights == 0
    ):
        # Reduce the scale if there are enough exact float bits to hold
        # every sum. Otherwise box each uint64 before grouping or adding it.
        sum_bits = _FLOAT_SIGNIFICAND_BITS - (weights.size - 1).bit_length()
        scaled = np.ldexp(units, sum_bits - uint_bits)
        if np.array_equal(scaled, np.floor(scaled)):
            return scaled
        return units.astype(np.uint64).astype(object)

    # Decompose each binary weight exactly. Python integers let the common
    # scale cover weights with widely separated exponents.
    mantissas, exponents = np.frexp(weights)
    significands = np.ldexp(mantissas, _FLOAT_SIGNIFICAND_BITS).astype(np.int64)
    shifts = np.maximum(exponents - np.min(exponents[weights > 0]), 0)
    return np.asarray(
        [
            significand << shift
            for significand, shift in zip(significands.tolist(), shifts.tolist())
        ],
        dtype=object,
    )


def _is_nonzero_number(value: object) -> bool:
    """Check a value that already converted to a floating-point zero."""
    if isinstance(value, bytes):
        value = value.decode("ascii")
    if isinstance(value, str):
        value = _parse_finite_decimal(value)
    if isinstance(value, Decimal):
        return not value.is_zero()
    return isinstance(value, Number) and value != 0


def _real_scalar(value: object) -> object:
    """Unwrap a scalar array without letting NumPy turn temporal values into numbers."""
    if isinstance(value, np.ndarray):
        if value.ndim != 0 or value.dtype.kind in "Mm" or _has_numpy_mask(value):
            raise ValueError("expected real numeric scalars without masks")
        value = value[()]
    if isinstance(
        value, (np.ndarray, np.datetime64, np.timedelta64)
    ) or np.iscomplexobj(value):
        raise ValueError("expected real numeric scalars without masks")
    return value


def _as_1d_float_array(
    x: Iterable[SupportsFloat], *, name: str, preserve_precision: bool = False
) -> np.ndarray:
    """Return ``x`` as a one-dimensional numeric array.

    Args:
        x: Numeric samples: an array-like or any iterable, generators included.
        name: What ``x`` is, for the error messages.
        preserve_precision: Keep exact values when narrowing would change them.

    Returns:
        A 1-D float array, or exact samples when requested and required.

    Raises:
        ValueError: If a value is not a real number or ``x`` is not 1-D.
    """
    try:
        if _has_numpy_mask(x):
            raise ValueError("masked values must be removed before computing distances")
        scalar_array = None
        if (
            not isinstance(x, (np.ndarray, str, bytes, memoryview))
            and isinstance(x, Iterable)
            and not any(
                hasattr(x, protocol)
                for protocol in ("__array__", "__array_interface__", "__array_struct__")
            )
        ):
            if not isinstance(x, (list, tuple)):
                x = list(x)
            if any(isinstance(value, (str, bytes, np.ndarray)) for value in x):
                # Preserve each scalar through validation. Common dtype
                # inference can strip masks or turn native floats into text.
                scalar_array = np.fromiter(x, dtype=object, count=len(x))
        # A signaling NaN may raise during either NumPy's common dtype
        # inference or the explicit conversion to binary64.
        with np.errstate(over="raise", under="ignore", invalid="raise"):
            raw = np.asarray(x) if scalar_array is None else scalar_array
            if raw.dtype.kind in "Mm" or np.iscomplexobj(raw):
                raise ValueError("expected real numeric values without masks")
            if raw.dtype.kind == "O":
                raw = np.fromiter(
                    map(_real_scalar, raw.flat), dtype=object, count=raw.size
                ).reshape(raw.shape)
            values = np.asarray(raw, dtype=float)
        # Finite, nonzero values from a wider numeric type can become zero
        # silently on conversion. Treat this like overflow instead of moving
        # a support point or changing the weight of an observation.
        if raw.dtype.kind == "f" and raw.dtype.itemsize > values.dtype.itemsize:
            underflowed = bool(np.any((raw != 0) & (values == 0)))
        elif raw.dtype.kind in "OUST":
            underflowed = any(
                converted == 0 and _is_nonzero_number(value)
                for value, converted in zip(raw.flat, values.flat)
            )
        else:
            underflowed = False
        if underflowed:
            raise ValueError("a nonzero value is too small to represent as a float")
    except (
        TypeError,
        ValueError,
        OverflowError,
        FloatingPointError,
        InvalidOperation,
    ) as exc:
        raise ValueError(
            f"{name} must contain only finite real numbers in the supported float range."
        ) from exc

    if values.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional iterable of real numbers.")
    if not preserve_precision:
        return values
    check_original = raw.dtype.kind == "O" or (
        (raw.dtype.kind in "iu" or not isinstance(x, np.ndarray))
        and np.any(np.abs(values) >= 2**53)
    )
    wider = raw.dtype.kind == "f" and raw.dtype.itemsize > _FLOAT_DTYPE.itemsize
    if not (check_original or wider) or not np.all(np.isfinite(values)):
        return values
    if check_original:
        # NumPy's common dtype can already have rounded part of a mixed
        # input. Preserve comparable exact values from the original sequence.
        original = raw if raw.dtype.kind == "O" else np.asarray(x, dtype=object)
        exact = [
            _exact_value(value, float(narrowed))
            for value, narrowed in zip(original, values)
        ]
        if any(value != float(narrowed) for value, narrowed in zip(exact, values)):
            if raw.dtype.kind in "iu":
                return raw
            return np.asarray(exact, dtype=object)
    if wider and np.any(raw != values):
        return raw
    return values


def _exact_value(value: object, narrowed: float) -> int | float | Fraction:
    """Preserve exact rational coordinates and weights when available."""
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, np.floating):
        if value.dtype.itemsize > _FLOAT_DTYPE.itemsize:
            return Fraction(*value.as_integer_ratio())
        return float(value)
    if isinstance(value, Fraction):
        return value
    if isinstance(value, Decimal):
        return Fraction(*_decimal_ratio(value))
    return narrowed


def _sample_array(x: Iterable[SupportsFloat]) -> np.ndarray:
    """Validate a nonempty array of finite samples."""
    values = _as_1d_float_array(x, name="Input samples", preserve_precision=True)
    if values.size == 0:
        raise ValueError("Input samples must be non-empty.")
    if values.dtype.kind != "O" and not np.all(np.isfinite(values)):
        raise ValueError("Input samples must be finite real numbers.")
    return values


def _to_np(
    x: Iterable[SupportsFloat],
    w: Iterable[SupportsFloat] | None = None,
    *,
    preserve_weight_precision: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return validated samples and their weights, usually normalized.

    Negative weights count as 0.  Without weights, or when none is
    positive, every sample weighs the same.

    Args:
        x: Samples.
        w (default: None): One weight per sample.
        preserve_weight_precision: Return validated weights before floating-point
            normalization so they can be aggregated exactly.

    Returns:
        Numeric ``(values, weights)`` arrays of equal length.

    Raises:
        ValueError: If ``x`` is empty, not 1-D, or not finite, or ``w`` is
            not finite or differs from ``x`` in length.
    """
    values = _sample_array(x)

    if w is None:
        weights = np.full(values.shape, 1.0 / values.size, dtype=float)
        return values, weights

    weights = _as_1d_float_array(
        w, name="Weights", preserve_precision=preserve_weight_precision
    )
    if weights.shape != values.shape:
        raise ValueError("Weights must have the same length as samples.")
    if weights.dtype != _FLOAT_DTYPE:
        return values, weights
    if not np.all(np.isfinite(weights)):
        raise ValueError("Weights must be finite real numbers.")

    # Clamp negative entries into a new array: ``np.asarray`` returns a float
    # input unchanged, so clamping in place would rewrite the caller's weights.
    weights = np.maximum(weights, 0.0)
    max_weight = float(np.max(weights))
    if max_weight <= 0.0:
        weights = np.full(values.shape, 1.0 / values.size, dtype=float)
        return values, weights
    if preserve_weight_precision:
        return values, weights

    # Scale by the maximum first so summation cannot overflow for very large
    # finite weights and tiny values are preserved proportionally.
    with np.errstate(under="ignore"):
        scaled = weights / max_weight
        total_scaled = float(np.sum(scaled, dtype=float))
        if total_scaled <= 0.0:
            weights = np.full(values.shape, 1.0 / values.size, dtype=float)
        else:
            weights = scaled / total_scaled
    return values, weights


def weighted_cdf(
    x: Iterable[SupportsFloat], w: Iterable[SupportsFloat] | None = None
) -> Tuple[np.ndarray, np.ndarray]:
    """Return the weighted empirical CDF of ``x``.

    Negative weights count as 0. If no weights are positive or weights are
    absent, every sample weighs the same. Cumulative weights are summed exactly and
    each probability is rounded to a float after division by the exact total.

    Args:
        x: Samples; non-empty, one-dimensional and finite.
        w (default: None): One finite weight per sample.

    Returns:
        ``(support, cdf)``: the sorted distinct sample values, and the CDF at
        each of them (the last entry is exactly 1).

    Raises:
        ValueError: If the samples or weights are invalid.
    """
    xs, weights = _weighted_support(x, w)
    return xs, _normalized_cumsum(weights)


def _weighted_support(
    x: Iterable[SupportsFloat],
    w: Iterable[SupportsFloat] | None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return the ordered distinct sample values and the exact mass at each one."""
    if w is None:
        # Sum exact counts before normalizing so replicating a sample cannot
        # change its CDF through repeated additions of rounded probabilities.
        values, counts = np.unique(_sample_array(x), return_counts=True)
        return values, counts

    values, weights = _to_np(x, w, preserve_weight_precision=True)
    if weights.dtype != _FLOAT_DTYPE:
        weights = np.asarray(_integer_weights(len(values), weights), dtype=object)
    if np.all(weights == weights[0]):
        # Explicit uniform weights and the all-nonpositive fallback define
        # the same empirical CDF as an unweighted sample.
        values, counts = np.unique(values, return_counts=True)
        return values, counts
    if weights.dtype == _FLOAT_DTYPE:
        weights = _exact_binary_weights(weights)
    order = np.argsort(values)
    xs_sorted = values[order]
    ws_sorted = weights[order]

    # Fast path: if support has fewer than two points there can be no
    # duplicates to aggregate.
    if xs_sorted.size < 2:
        return xs_sorted, ws_sorted

    # Locate the start index of every run of identical sorted support values.
    # Reusing these boundaries avoids an extra uniqueness pass over data that is
    # already sorted and aggregates duplicate points in O(n).
    run_start = np.empty(xs_sorted.size, dtype=bool)
    run_start[0] = True
    run_start[1:] = xs_sorted[1:] != xs_sorted[:-1]
    first_idx = np.flatnonzero(run_start)
    if first_idx.size == xs_sorted.size:
        return xs_sorted, ws_sorted

    # Aggregate repeated support points so downstream CDF evaluation does not
    # perform redundant binary-search work.
    unique_xs = xs_sorted[first_idx]
    summed_weights = np.add.reduceat(ws_sorted, first_idx)
    return unique_xs, summed_weights


def _cdf_on_grid(grid: np.ndarray, xs: np.ndarray, cdf: np.ndarray) -> np.ndarray:
    """Evaluate the step CDF ``(xs, cdf)`` at every point of ``grid``.

    The CDF is right-continuous and 0 before its first support point.
    """
    if grid is xs:
        return cdf
    idx = np.searchsorted(xs, grid, side="right") - 1
    out = np.zeros(grid.size, dtype=cdf.dtype)
    valid = idx >= 0
    out[valid] = cdf[idx[valid]]
    return out


def _support_grid(xs1: np.ndarray, xs2: np.ndarray) -> np.ndarray:
    """Return the union of two sorted, nonempty supports."""
    # Equal supports need no merge. Disjoint supports may touch at a single
    # point, which belongs on the grid only once.
    if xs1.shape == xs2.shape and np.array_equal(xs1, xs2):
        return xs1
    if xs1[-1] <= xs2[0]:
        return np.concatenate((xs1, xs2[1:] if xs1[-1] == xs2[0] else xs2))
    if xs2[-1] <= xs1[0]:
        return np.concatenate((xs2, xs1[1:] if xs2[-1] == xs1[0] else xs1))
    return np.union1d(xs1, xs2)


def _aligned_cdfs(
    x1: Iterable[SupportsFloat],
    x2: Iterable[SupportsFloat],
    w1: Iterable[SupportsFloat] | None = None,
    w2: Iterable[SupportsFloat] | None = None,
    *,
    center_upper_tail: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return two weighted empirical CDFs evaluated on a common grid.

    The grid is the union of both supports, on which both CDFs are exact
    step functions. For distances, ``center_upper_tail`` subtracts one from
    both CDFs wherever both exceed one half. Evaluating those entries as
    negative survival probabilities preserves their difference even when
    both ordinary CDFs round to one.

    Raises:
        ValueError: If either sample or its weights are invalid.
    """
    xs1, mass1 = _weighted_support(x1, w1)
    xs2, mass2 = _weighted_support(x2, w2)
    grid = _support_grid(xs1, xs2)
    if grid is xs1:
        xs2 = xs1
    cdf1 = _cdf_on_grid(grid, xs1, _normalized_cumsum(mass1))
    cdf2 = _cdf_on_grid(grid, xs2, _normalized_cumsum(mass2))
    if center_upper_tail:
        upper = (cdf1 > 0.5) & (cdf2 > 0.5)
        upper_grid = grid[upper]
        for cdf, xs, mass in ((cdf1, xs1, mass1), (cdf2, xs2, mass2)):
            # P(X > x_i) excludes the mass at x_i. The upper grid starts
            # within both supports, so the usual right-continuous lookup fits.
            survival = np.append(_normalized_cumsum(mass[::-1])[-2::-1], 0.0)
            cdf[upper] = -_cdf_on_grid(upper_grid, xs, survival)
    return grid, cdf1, cdf2


def _integer_scale(values: Iterable[int | float | Fraction]) -> tuple[list[int], int]:
    """Express numbers as integers with a common denominator."""
    ratios = [
        (int(value), 1) if isinstance(value, Integral) else value.as_integer_ratio()
        for value in values
    ]
    scale = lcm(*(denominator for _, denominator in ratios))
    return [numerator * (scale // divisor) for numerator, divisor in ratios], scale


def _integer_weights(size: int, weights: np.ndarray | None) -> list[int]:
    """Return nonnegative weights with a common integer scale."""
    if weights is None or np.max(weights) <= 0.0:
        return [1] * size
    exact, _ = _integer_scale(np.maximum(weights, 0))
    return exact


def _integer_masses(
    x: np.ndarray, w: np.ndarray | None
) -> dict[int | float | Fraction, int]:
    """Sum the sample weights at each exact coordinate."""
    support, weights = _weighted_support(x, w)
    result: dict[int | float | Fraction, int] = {}
    for point, weight in zip(support.tolist(), weights.tolist()):
        if isinstance(point, np.floating):
            point = Fraction(*point.as_integer_ratio())
        result[point] = int(weight)
    return result


def _binary_area_by_exponent(
    units: np.ndarray, shifts: np.ndarray, heights: np.ndarray, power: int
) -> int | None:
    """Accumulate the integral on a binary grid in bounded integer arrays."""
    if int(np.max(heights)) ** power >= 2**63:
        return None

    # Summation by parts moves the difference from the coordinates to the
    # interval heights. Every coordinate is used once at its own exponent.
    values = heights**2 if power == 2 else heights
    change = np.empty_like(units)
    change[0] = -values[0]
    change[-1] = values[-1]
    change[1:-1] = values[:-1] - values[1:]

    # Split the signed significand into two pieces. Bound the absolute sum
    # even if all coordinates share one exponent, so neither product nor
    # addition can overflow int64 inside a bin.
    split = 1 << _LOW_SIGNIFICAND_BITS
    if int(np.max(np.abs(change))) * units.size * split >= 2**63:
        return None
    lower = np.zeros(int(np.max(shifts)) + 1, dtype=np.int64)
    upper = np.zeros_like(lower)
    np.add.at(lower, shifts, change * (units & (split - 1)))
    np.add.at(upper, shifts, change * (units >> _LOW_SIGNIFICAND_BITS))
    lower_totals: list[int] = lower.tolist()
    upper_totals: list[int] = upper.tolist()
    return sum(
        (low + split * high) << shift
        for shift, (low, high) in enumerate(
            zip(lower_totals, upper_totals, strict=True)
        )
    )


def _binary_area_ratio(
    grid: np.ndarray, heights: np.ndarray, denominator: int, *, squared: bool
) -> tuple[int, int]:
    """Integrate exact binary64 interval widths against integer CDF gaps."""
    power = 2 if squared else 1
    denominator **= power
    if np.all(np.abs(grid) < 2**62) and np.array_equal(grid, np.trunc(grid)):
        # Integral coordinates in this range have differences that fit int64.
        widths, coord_scale = np.diff(grid.astype(np.int64)), 1
    else:
        mantissas, exponents = np.frexp(grid)
        units = np.ldexp(mantissas, _FLOAT_SIGNIFICAND_BITS).astype(np.int64)
        floor = int(np.min(exponents, initial=_FLOAT_SIGNIFICAND_BITS))
        shifts = exponents - floor
        coord_scale = 1 << (_FLOAT_SIGNIFICAND_BITS - floor)
        if heights.dtype == np.dtype(np.int64) and heights.size:
            area = _binary_area_by_exponent(units, shifts, heights, power)
            if area is not None:
                return area, coord_scale * denominator
        # Box coordinates when the exact products exceed the bin capacity.
        widths = np.diff(units.astype(object) << shifts.astype(object))

    if widths.dtype == heights.dtype == np.dtype(np.int64):
        # Bound the nonnegative dot product by the largest term times the
        # interval count. The bound also protects squaring the heights.
        max_width = max(1, int(np.max(widths, initial=0)))
        max_height = int(np.max(heights, initial=0))
        if max_width * max(1, widths.size) * max_height**power < 2**63:
            terms = heights**2 if squared else heights
            return int(np.dot(widths, terms)), denominator

    terms = heights.astype(object, copy=False) ** power if squared else heights
    if widths.dtype.kind != "O" and terms.dtype.kind != "O":
        widths = widths.astype(object)
    return int(np.dot(widths, terms)), coord_scale * denominator


def _binary_distance_ratio(
    x1: np.ndarray,
    x2: np.ndarray,
    w1: np.ndarray | None,
    w2: np.ndarray | None,
    metric: str,
) -> tuple[int, int]:
    """Compute the exact distance ratio on binary64 coordinates."""
    xs1, mass1 = _weighted_support(x1, w1)
    xs2, mass2 = _weighted_support(x2, w2)
    # The non-object masses are integer counts or sums within the binary64
    # significand. Box them before multiplying by the opposite total.
    a, b = (
        (
            mass
            if mass.dtype.kind == "O"
            else mass.astype(np.int64, copy=False).astype(object)
        )
        for mass in (mass1, mass2)
    )
    total_a, total_b = int(np.sum(a)), int(np.sum(b))
    denominator = total_a * total_b
    grid = _support_grid(xs1, xs2)
    delta = np.zeros(grid.size, dtype=object)
    delta[np.searchsorted(grid, xs1)] = a * total_b
    delta[np.searchsorted(grid, xs2)] -= b * total_a
    np.cumsum(delta, out=delta)
    if metric == "ks":
        return int(np.max(np.abs(delta))), denominator

    return _binary_area_ratio(
        grid, np.abs(delta[:-1]), denominator, squared=metric == "cvm"
    )


def _rational_distance_ratio(
    x1: np.ndarray,
    x2: np.ndarray,
    w1: np.ndarray | None,
    w2: np.ndarray | None,
    metric: str,
) -> tuple[int, int]:
    """Compute the exact distance ratio for arbitrary rational coordinates."""
    a, b = _integer_masses(x1, w1), _integer_masses(x2, w2)
    total_a, total_b = sum(a.values()), sum(b.values())
    denominator = total_a * total_b
    grid = sorted(a.keys() | b.keys())
    coords, coord_scale = _integer_scale(grid) if metric != "ks" else ([], 1)
    cumulative = 0
    result = 0
    for i, point in enumerate(grid[:-1]):
        cumulative += a.get(point, 0) * total_b - b.get(point, 0) * total_a
        if metric == "ks":
            result = max(result, abs(cumulative))
        else:
            height = cumulative**2 if metric == "cvm" else abs(cumulative)
            result += (coords[i + 1] - coords[i]) * height

    if metric != "ks":
        denominator = coord_scale * (denominator**2 if metric == "cvm" else denominator)
    return result, denominator


def _distance_as_float(numerator: int, denominator: int) -> float:
    """Round an exact distance using the public overflow error."""
    try:
        return numerator / denominator
    except OverflowError as exc:
        raise ValueError(
            "Integrated area is not finite; check value/grid scales."
        ) from exc


def _exact_distance(
    x1: np.ndarray,
    x2: np.ndarray,
    w1: np.ndarray | None,
    w2: np.ndarray | None,
    metric: str,
) -> float:
    """Round once from exact CDF differences and intervals."""
    distance_ratio = (
        _binary_distance_ratio
        if x1.dtype == x2.dtype == _FLOAT_DTYPE
        else _rational_distance_ratio
    )
    result, denominator = distance_ratio(x1, x2, w1, w2, metric)
    return _distance_as_float(result, denominator)


def _distance(
    x1: Iterable[SupportsFloat],
    x2: Iterable[SupportsFloat],
    w1: Iterable[SupportsFloat] | None,
    w2: Iterable[SupportsFloat] | None,
    metric: str,
) -> float:
    # Keep the original weights for cases where the two CDFs nearly cancel,
    # including generator inputs that cannot be iterated a second time.
    a = _as_1d_float_array(x1, name="Input samples", preserve_precision=True)
    b = _as_1d_float_array(x2, name="Input samples", preserve_precision=True)
    wa = (
        None
        if w1 is None
        else _as_1d_float_array(w1, name="Weights", preserve_precision=True)
    )
    wb = (
        None
        if w2 is None
        else _as_1d_float_array(w2, name="Weights", preserve_precision=True)
    )
    # Compare weighted CDFs before rounding either probability. Even exact
    # cumulative weights can give reversed gaps after separate divisions.
    denominator = lcm(a.size, b.size)
    if (
        wa is not None
        or wb is not None
        or a.dtype != _FLOAT_DTYPE
        or b.dtype != _FLOAT_DTYPE
        or denominator > 2**53
    ):
        return _exact_distance(a, b, wa, wb, metric)

    xs1, counts1 = _weighted_support(a, None)
    xs2, counts2 = _weighted_support(b, None)
    grid = _support_grid(xs1, xs2)
    if grid is xs1:
        xs2 = xs1
    prefix1 = _cdf_on_grid(grid, xs1, np.cumsum(counts1, dtype=np.int64))
    prefix2 = _cdf_on_grid(grid, xs2, np.cumsum(counts2, dtype=np.int64))
    # Both cumulative counts fit on the common denominator. Subtract their
    # integer numerators first so only the actual difference is rounded.
    numerator = np.abs(
        prefix1 * (denominator // a.size) - prefix2 * (denominator // b.size)
    )
    if metric == "ks":
        return int(np.max(numerator)) / denominator
    active_intervals = np.count_nonzero(numerator)
    if active_intervals == 0:
        return 0.0
    first = int(np.argmax(numerator != 0))
    end = first + active_intervals
    height = int(numerator[first])
    if np.all(numerator[first:end] == height):
        # Equal mass added to both distributions can subdivide a constant
        # gap. Integrate the entire contiguous span as one exact product.
        gap = Fraction(height, denominator)
        width = Fraction(float(grid[end])) - Fraction(float(grid[first]))
        area = width * (gap**2 if metric == "cvm" else gap)
        return _distance_as_float(area.numerator, area.denominator)

    area_numerator, area_denominator = _binary_area_ratio(
        grid, numerator[:-1], denominator, squared=metric == "cvm"
    )
    return _distance_as_float(area_numerator, area_denominator)


def ks_1d(
    x1: Iterable[SupportsFloat],
    x2: Iterable[SupportsFloat],
    w1: Iterable[SupportsFloat] | None = None,
    w2: Iterable[SupportsFloat] | None = None,
) -> float:
    """Return the Kolmogorov-Smirnov statistic between two weighted samples.

    That is ``sup_t |F1(t) - F2(t)|`` for the weighted empirical CDFs of
    :func:`weighted_cdf`.

    Args:
        x1: First sample.
        x2: Second sample.
        w1 (default: None): Weights of ``x1``.
        w2 (default: None): Weights of ``x2``.

    Returns:
        The statistic, in ``[0, 1]``.

    Raises:
        ValueError: If a sample or its weights are invalid (see
            :func:`weighted_cdf`).
    """
    return _distance(x1, x2, w1, w2, "ks")


def _integrate_piecewise_constant(
    values: np.ndarray, grid: np.ndarray, *, squared: bool = False
) -> float:
    """Integrate the step heights (or their squares) over consecutive grid intervals.

    Args:
        values: Function value on each grid interval (the last is unused).
        grid: Non-decreasing interval boundaries, the same length as
            ``values``.
        squared: Integrate the squared heights for the Cramér-von Mises distance.

    Returns:
        The integral; 0 for fewer than two grid points.

    Raises:
        ValueError: If the shapes differ, an entry is not finite, the grid
            decreases, or the integral is not finite.
    """
    if values.shape != grid.shape:
        raise ValueError("values and grid must have the same shape.")
    if not (np.all(np.isfinite(values)) and np.all(np.isfinite(grid))):
        raise ValueError("values and grid must contain only finite real numbers.")
    if grid.size < 2:
        return 0.0

    if np.any(grid[1:] < grid[:-1]):
        raise ValueError("grid must be monotonically non-decreasing.")

    heights = values[:-1]
    # Multiply by the interval width before squaring the CDF difference:
    # a tiny probability squared alone can underflow on a very wide interval.
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        widths = np.diff(grid)
        terms = widths * heights
        if squared:
            terms *= heights
        area = float(np.sum(terms, dtype=float))
    if np.isfinite(area) and not np.any(
        (np.abs(terms) < np.finfo(float).tiny) & (widths > 0.0) & (heights != 0.0)
    ):
        return area

    # Opposite-sign finite endpoints can have an unrepresentable difference,
    # even when the area is finite. Subnormal interval contributions also need
    # to be added before rounding because together they can be representable.
    total = Fraction()
    for lower, upper, height in zip(grid[:-1], grid[1:], heights):
        width = Fraction(float(upper)) - Fraction(float(lower))
        value = Fraction(float(height))
        total += width * (value * value if squared else value)
    return _distance_as_float(total.numerator, total.denominator)


def cvm_1d(
    x1: Iterable[SupportsFloat],
    x2: Iterable[SupportsFloat],
    w1: Iterable[SupportsFloat] | None = None,
    w2: Iterable[SupportsFloat] | None = None,
) -> float:
    """Return the Cramér-von Mises distance between two weighted samples.

    That is ``integral (F1(t) - F2(t))**2 dt`` for the weighted empirical
    CDFs of :func:`weighted_cdf`, integrated over ``t``, so it carries the
    units of the samples.

    Args:
        x1: First sample.
        x2: Second sample.
        w1 (default: None): Weights of ``x1``.
        w2 (default: None): Weights of ``x2``.

    Returns:
        The distance, ``>= 0``.

    Raises:
        ValueError: If a sample or its weights are invalid, or the integral
            is not finite.
    """
    return _distance(x1, x2, w1, w2, "cvm")


def emd_1d(
    x1: Iterable[SupportsFloat],
    x2: Iterable[SupportsFloat],
    w1: Iterable[SupportsFloat] | None = None,
    w2: Iterable[SupportsFloat] | None = None,
) -> float:
    """Return the earth mover's (Wasserstein-1) distance between two samples.

    That is ``integral |F1(t) - F2(t)| dt`` for the weighted empirical CDFs
    of :func:`weighted_cdf`.

    Args:
        x1: First sample.
        x2: Second sample.
        w1 (default: None): Weights of ``x1``.
        w2 (default: None): Weights of ``x2``.

    Returns:
        The distance, ``>= 0``, in the units of the samples.

    Raises:
        ValueError: If a sample or its weights are invalid, or the integral
            is not finite.
    """
    return _distance(x1, x2, w1, w2, "emd")
