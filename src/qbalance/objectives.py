# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import math
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from numbers import Integral
from pathlib import Path
from types import MappingProxyType
from typing import Any, Collection, Iterable, Iterator, Mapping, Tuple

import numpy as np

from qbalance._decimal_values import _parse_finite_decimal
from qbalance.utils import _has_numpy_mask, finite_float_or_none


def _objective_metric_value(value: Any) -> int | float | None:
    """Preserve exact counts before their weights are applied."""
    scalar = value
    if isinstance(value, np.ndarray) and value.ndim == 0 and not _has_numpy_mask(value):
        scalar = value[()]
    if isinstance(scalar, Integral) and not isinstance(scalar, np.timedelta64):
        return int(scalar)
    return finite_float_or_none(value)


def _sum_finite_terms(terms: Collection[float]) -> float:
    """Add finite terms without allowing intermediate overflow to erase cancellation."""
    try:
        return math.fsum(terms)
    except OverflowError:
        total = sum((Fraction(term) for term in terms), Fraction())
        return _rounded_score(total)


def _rounded_score(total: Fraction) -> float:
    try:
        return float(total)
    except OverflowError:
        return math.inf if total > 0 else -math.inf


def _custom_term_totals(
    terms: Iterable[tuple[str, float]],
) -> tuple[dict[str, Fraction], bool]:
    """Sum exact named contributions and report whether every term was usable."""
    totals: dict[str, Fraction] = {}
    all_finite = True
    for key, term in terms:
        # Custom contributions are numbers, even though base metrics may
        # contain numeric text. Preserve the scorer's legacy rejection of text.
        value = (
            None
            if isinstance(term, (str, bytes, bytearray))
            else _objective_metric_value(term)
        )
        if value is None:
            all_finite = False
        else:
            totals[key] = totals.get(key, Fraction()) + Fraction(value)
    return totals, all_finite


@dataclass(frozen=True, eq=False, repr=False)
class _ObjectiveWeights(Mapping[str, float]):
    """A read-only snapshot that can be copied and serialized on its own."""

    _values: Mapping[str, float]

    def __post_init__(self) -> None:
        object.__setattr__(self, "_values", MappingProxyType(dict(self._values)))

    def __getitem__(self, key: str) -> float:
        return self._values[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def __repr__(self) -> str:
        return repr(self._values)

    def copy(self) -> dict[str, float]:
        return dict(self._values)

    def __reduce__(self) -> tuple[type[_ObjectiveWeights], tuple[dict[str, float]]]:
        return type(self), (self.copy(),)


@dataclass(frozen=True)
class Objective:
    """Multi-objective scoring with weights. Lower is better."""

    weights: Mapping[str, float]
    _valid_weights: Tuple[Tuple[str, float], ...] = field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        """Copy ``weights`` and keep the usable ones for scoring.

        Zero and non-finite weights are kept in ``weights`` but do not
        contribute to scoring or comparison. Usable non-native scalars are
        stored as their float value so later mutation cannot change the
        advertised weights or the score reconstructed from them. Unusable
        arrays are stored as NaN for the same reason.
        """
        copied_weights = dict(self.weights)
        valid_weights: list[tuple[str, float]] = []
        for key, weight in copied_weights.items():
            if (
                isinstance(weight, np.ndarray)
                and weight.ndim == 0
                and not _has_numpy_mask(weight)
            ):
                # Scalar arrays can be mutated even when the outer mapping
                # is frozen. Keep temporal scalars invalid as numeric weights.
                weight = weight[()] if weight.dtype.kind in "Mm" else weight.item()
                copied_weights[key] = weight
            if _has_numpy_mask(weight):
                copied_weights[key] = math.nan
                continue
            weight_f = finite_float_or_none(weight)
            if weight_f is None:
                if isinstance(weight, np.ndarray):
                    copied_weights[key] = math.nan
                continue
            if type(weight) not in (bool, int, float, str):
                copied_weights[key] = weight_f
            if weight_f != 0.0:
                valid_weights.append((key, weight_f))
        # Serialize the immutable weights separately so copying an Objective
        # also preserves fields and state supplied by subclasses.
        object.__setattr__(self, "weights", _ObjectiveWeights(copied_weights))
        object.__setattr__(self, "_valid_weights", tuple(valid_weights))

    def score(self, metrics: Mapping[str, Any]) -> float:
        """Return the weighted sum of ``metrics`` (lower is better).

        The score is ``sum(weight * metrics[key])`` over the finite weights.
        A metric that is missing, non-numeric or non-finite contributes
        nothing, as does a term that overflows. Integer metrics keep their
        precision through multiplication, and other metrics use finite floats.
        The score adds the exact products and rounds the total once.

        Args:
            metrics: Metric values keyed by name.

        Returns:
            The score; 0 when no term applies.
        """
        return self._score_and_terms(metrics)[0]

    def _score_and_terms(
        self, metrics: Mapping[str, Any]
    ) -> tuple[float, dict[str, float]]:
        """Return the aggregate score and float terms for reporting."""
        score, terms, _ = self._score_details(metrics)
        return score, terms

    def _score_details(
        self, metrics: Mapping[str, Any]
    ) -> tuple[float, dict[str, float], Collection[str]]:
        """Return the score, reportable terms, and names of all contributions."""
        if type(self)._terms is not Objective._terms:
            measured = list(self._terms(metrics))
            totals, all_finite = _custom_term_totals(measured)
            score = (
                _rounded_score(sum(totals.values(), Fraction()))
                if all_finite
                else _sum_finite_terms([term for _, term in measured])
            )
            reported = {
                key: rounded
                for key, total in totals.items()
                if math.isfinite(rounded := _rounded_score(total))
            }
            return score, reported, totals.keys()

        total = Fraction()
        terms: dict[str, float] = {}
        for key, product, term in self._term_products(metrics):
            total += product
            terms[key] = term
        return _rounded_score(total), terms, terms.keys()

    def _terms(self, metrics: Mapping[str, Any]) -> Iterator[tuple[str, float]]:
        """Yield the finite weighted terms contributed by these metrics."""
        for key, _, term in self._term_products(metrics):
            yield key, term

    def _term_products(
        self, metrics: Mapping[str, Any]
    ) -> Iterator[tuple[str, Fraction, float]]:
        """Yield each usable product and its finite floating-point value."""
        for key, weight in self._valid_weights:
            value = _objective_metric_value(metrics.get(key))
            if value is None:
                continue
            product = Fraction(weight) * Fraction(value)
            # Use the original operands for zero to keep its sign in reports.
            term = _rounded_score(product) if value else weight * float(value)
            if math.isfinite(term):
                yield key, product, term


def load_objective(path: Path | str) -> Objective:
    """Load objective weights from a JSON file.

    Accepted shapes are a direct mapping of metric names to weights, for
    example ``{"depth": 1.0, "two_qubit_ops": 2.0}``, an object containing a
    ``"weights"`` mapping, or a saved-results-style object containing an
    ``"objective"`` mapping.  The loader is intentionally stricter than
    :class:`Objective`: every loaded metric name must be a non-empty string and
    occur only once, and every loaded weight must be numeric, finite, and not
    a boolean.

    Args:
        path: JSON file containing objective weights.

    Returns:
        Objective initialized with validated weights.

    Raises:
        ValueError: If the file cannot be read, is not strict JSON, does not
            contain a supported JSON object shape, or contains invalid weights.
    """
    import json

    source = Path(path)
    duplicates: list[tuple[dict[str, Any], str]] = []

    def read_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        mapping = dict(pairs)
        if len(mapping) != len(pairs):
            seen: set[str] = set()
            for key, _ in pairs:
                if key in seen:
                    duplicates.append((mapping, key))
                seen.add(key)
        return mapping

    try:
        payload = json.loads(
            source.read_bytes(),
            parse_float=_parse_finite_decimal,
            parse_constant=lambda constant: _raise_invalid_json_constant(constant),
            object_pairs_hook=read_object,
        )
    except (ValueError, InvalidOperation) as exc:
        raise ValueError(f"Invalid objective JSON in {source}: {exc}") from exc
    except OSError as exc:
        raise ValueError(f"Could not read objective JSON from {source}: {exc}") from exc

    weights = _objective_weights_from_payload(payload)
    for mapping, name in duplicates:
        if mapping is weights or (
            mapping is payload and name in ("weights", "objective")
        ):
            raise ValueError(f"Duplicate objective JSON field {name!r} in {source}")
    return Objective(_normalize_objective_weights(weights))


def _raise_invalid_json_constant(constant: str) -> None:
    """Reject non-standard JSON numeric constants such as NaN and Infinity."""
    raise ValueError(f"Invalid objective JSON constant: {constant}")


def _objective_weights_from_payload(payload: Any) -> Mapping[str, Any]:
    """Extract objective weights from a supported decoded JSON payload."""
    if not isinstance(payload, Mapping):
        raise ValueError("Objective JSON must be an object")

    # The shape distinguishes wrapper fields from metrics named "weights" or
    # "objective" in a direct mapping.
    for key in ("weights", "objective"):
        nested = payload.get(key)
        if isinstance(nested, Mapping):
            return nested
    return payload


def _normalize_objective_weights(weights: Mapping[str, Any]) -> dict[str, float]:
    """Validate and coerce loaded objective weights to finite floats."""
    if not weights:
        raise ValueError("Objective JSON must contain at least one weight")

    normalized: dict[str, float] = {}
    for key, value in weights.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError("Objective metric names must be non-empty strings")
        if isinstance(value, bool):
            raise ValueError(f"Objective weight for {key!r} must not be a boolean")
        value_f = finite_float_or_none(value)
        if value_f is None:
            raise ValueError(f"Objective weight for {key!r} must be numeric and finite")
        if value_f == 0.0:
            message = f"Objective weight for {key!r} is too small to represent"
            try:
                exact = (
                    value
                    if isinstance(value, Decimal)
                    else _parse_finite_decimal(str(value))
                )
            except (ValueError, InvalidOperation) as exc:
                raise ValueError(message) from exc
            if not exact.is_zero():
                raise ValueError(message)
        normalized[key] = value_f

    return normalized


def default_objective() -> Objective:
    """Return the objective ``adjust`` uses by default.

    ``depth + 2 * two_qubit_ops + 10 * estimated_error
    + 0.1 * compile_time_s + sampling_overhead``.

    ``sampling_overhead`` is the factor by which a strategy multiplies the
    shots needed for a given precision: 1 for a circuit that runs once (a
    constant that never changes their ranking), the extrapolation's shot
    multiplier for ZNE (4.375 for the default linear fit at factors 1, 3, 5),
    and the quasi-probability overhead -- 9 per CNOT cut -- for circuit
    cutting.  Without it a cut candidate is judged only by its smaller
    subexperiments and wins on every wide circuit, and a ZNE candidate scores
    exactly like the same compile without ZNE, whatever their shot cost.
    """
    return Objective(
        weights={
            "depth": 1.0,
            "two_qubit_ops": 2.0,
            "estimated_error": 10.0,
            "compile_time_s": 0.1,
            "sampling_overhead": 1.0,
        }
    )
