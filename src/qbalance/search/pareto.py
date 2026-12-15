# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from collections.abc import Mapping, Sequence
from decimal import Decimal
from fractions import Fraction
from numbers import Integral
from typing import List, Tuple

import numpy as np

from qbalance.utils import _has_numpy_mask, finite_float_or_none

_MetricValue = int | float | Fraction | Decimal


def _metric_value(metrics: Mapping[str, object] | None, key: str) -> _MetricValue:
    """Return a comparable metric value, or ``inf`` when it is unusable.

    A missing, non-numeric or non-finite value, and a ``None`` mapping,
    count as ``inf``: the worst possible value when minimizing.
    """
    if not isinstance(metrics, Mapping):
        return float("inf")
    supplied = metrics.get(key)
    raw = supplied
    if isinstance(raw, np.ndarray):
        if raw.ndim != 0 or raw.dtype.kind in "Mm" or _has_numpy_mask(raw):
            return float("inf")
        raw = raw[()]
    # These real scalars can be finite outside the range of a float. Compare
    # them directly so large or nearby values still define strict dominance.
    if isinstance(raw, Integral) and not isinstance(raw, np.timedelta64):
        return int(raw)
    if isinstance(raw, Fraction):
        return raw
    if isinstance(raw, Decimal):
        return raw if raw.is_finite() else float("inf")
    if isinstance(raw, np.floating):
        if not np.isfinite(raw):
            return float("inf")
        value = float(raw)
        return Fraction(*raw.as_integer_ratio()) if raw != value else value
    converted = finite_float_or_none(supplied)
    return float("inf") if converted is None else converted


def _metric_column(
    items: Sequence[Tuple[object, Mapping[str, object] | None]], key: str
) -> list[_MetricValue]:
    """Compare Decimals exactly without setting the Decimal FloatOperation flag."""
    values = [_metric_value(metrics, key) for _, metrics in items]
    if any(isinstance(value, Decimal) for value in values):
        return [
            Decimal.from_float(value) if isinstance(value, float) else value
            for value in values
        ]
    return values


def pareto_front(
    items: Sequence[Tuple[object, Mapping[str, object] | None]], keys: Sequence[str]
) -> List[int]:
    """Return the indices of the non-dominated items, in input order.

    Every key is minimized.  Item ``a`` dominates item ``b`` when ``a`` is
    no worse on every key and strictly better on at least one.  A missing,
    non-numeric or non-finite value (or a ``None`` metrics mapping) counts
    as ``inf``.  Items with identical metric vectors are kept or dropped
    together, and with no keys every item is on the front.

    Args:
        items: ``(label, metrics)`` pairs; only the metrics are read.
        keys: Metric names to minimize.

    Returns:
        The indices of the Pareto front.
    """
    n = len(items)
    if n == 0:
        return []

    key_tuple = tuple(keys)
    if len(key_tuple) == 0:
        # With no optimization objectives, all candidates are equivalent and
        # therefore nondominated.
        return list(range(n))

    # Single-objective fast path: Pareto front equals all items that achieve
    # the minimum value on that key.
    if len(key_tuple) == 1:
        values = _metric_column(items, key_tuple[0])
        best = min(values)
        return [idx for idx, value in enumerate(values) if value == best]

    # Precompute normalized metric values once to avoid repeated float casts
    # and dictionary lookups inside the quadratic dominance loop.
    metric_vectors = list(zip(*(_metric_column(items, key) for key in key_tuple)))

    # Group duplicate vectors so we compare unique objective tuples only.
    # ``dict.fromkeys`` preserves first-seen order and avoids redundant
    # membership checks in Python loops.
    unique_vectors = list(dict.fromkeys(metric_vectors))

    # Maintain an incremental front over unique vectors.
    # This avoids comparing every pair when the nondominated set is small.
    nondominated_vectors: list[tuple[_MetricValue, ...]] = []
    for candidate in unique_vectors:
        dominated = False
        survivors: list[tuple[_MetricValue, ...]] = []
        for incumbent in nondominated_vectors:
            # incumbent dominates candidate if incumbent <= candidate on all
            # keys and < on at least one.
            incumbent_le_all = True
            incumbent_lt_any = False
            # candidate dominates incumbent if candidate <= incumbent on all
            # keys and < on at least one.
            candidate_le_all = True
            candidate_lt_any = False
            for cv, iv in zip(candidate, incumbent):
                if iv > cv:
                    incumbent_le_all = False
                elif iv < cv:
                    incumbent_lt_any = True

                if cv > iv:
                    candidate_le_all = False
                elif cv < iv:
                    candidate_lt_any = True

                if not incumbent_le_all and not candidate_le_all:
                    # Neither can dominate the other anymore.
                    break

            if incumbent_le_all and incumbent_lt_any:
                dominated = True
                break

            if not (candidate_le_all and candidate_lt_any):
                survivors.append(incumbent)

        if not dominated:
            survivors.append(candidate)
            nondominated_vectors = survivors

    nondominated_set = set(nondominated_vectors)
    front: List[int] = []
    for idx, vector in enumerate(metric_vectors):
        if vector in nondominated_set:
            front.append(idx)
    return front
