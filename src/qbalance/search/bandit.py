# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

from qbalance.strategies import StrategySpec, _validate_strategy_spec
from qbalance.utils import finite_float_or_none


def _feature_values(spec: StrategySpec) -> tuple[int, ...]:
    """Return the surrogate's feature vector of ``spec``.

    A constant, the optimization level, indicators for SABRE routing, SABRE
    layout, the noise-aware layout, Pauli twirling, dynamical decoupling,
    measurement twirling, M3, ZNE and cutting, and ``num_twirls`` when the
    strategy twirls (0 otherwise).
    """
    if not isinstance(spec, StrategySpec):
        raise ValueError("spec must be a StrategySpec")
    spec = _validate_strategy_spec(spec)
    return (
        1,
        spec.optimization_level,
        int(spec.routing_method == "sabre"),
        int(spec.layout_method == "sabre"),
        int(spec.layout_method == "qbalance_noise_aware"),
        int(spec.pauli_twirling),
        spec.num_twirls if spec.pauli_twirling or spec.measurement_twirling else 0,
        int(spec.dynamical_decoupling),
        int(spec.measurement_twirling),
        int(spec.mthree),
        int(spec.zne),
        int(spec.cutting),
    )


def _featurize(spec: StrategySpec) -> np.ndarray:
    """Return the float feature vector used by the posterior solver."""
    return np.asarray(_feature_values(spec), dtype=float)


# Observation-noise variance assumed before two scores have been observed.
_PRIOR_NOISE_VARIANCE = 1.0
_MIN_NOISE_VARIANCE = 1e-6
# Switch away from operations that may lose half the float significand.
_RELATIVE_ROUNDING_TOLERANCE = math.sqrt(np.finfo(float).eps)


def _scaled_sqrt(value: Fraction) -> Fraction:
    """Round the significand of a square root independently of its scale."""
    exponent = (value.numerator.bit_length() - value.denominator.bit_length()) // 2
    scale = Fraction(2) ** exponent
    return Fraction(math.sqrt(float(value / scale**2))) * scale


def _cancelled_observation_rhs(
    X: np.ndarray, y: np.ndarray, normalized: np.ndarray, scale: float
) -> tuple[np.ndarray, float] | None:
    """Recover a scaled X.T @ y when opposing observations nearly cancel."""
    if not (np.any(y < 0) and np.any(y > 0)):
        return None

    columns = X.T / np.maximum(np.max(X, axis=0), 1.0)[:, None]
    rhs = columns @ normalized
    magnitudes = columns @ np.abs(normalized)
    if not np.any(
        (magnitudes > 0) & (np.abs(rhs) <= magnitudes * _RELATIVE_ROUNDING_TOLERANCE)
    ):
        return None

    # Integer-valued features and binary64 scores admit exact dot products.
    # Normalize the residual after summation so a large observation cannot
    # round it to zero before the solve.
    scores = [Fraction(value) for value in y.tolist()]
    exact_rhs = [
        sum(
            (int(feature) * score for feature, score in zip(column, scores)), Fraction()
        )
        for column in X.T
    ]
    try:
        scale = float(max(map(abs, exact_rhs))) or 1.0
    except OverflowError:
        pass  # The original observation scale still applies to a large RHS.
    divisor = Fraction(scale)
    return np.asarray([float(term / divisor) for term in exact_rhs]), scale


@dataclass
class BanditSearcher:
    """Thompson-sampling search over candidate strategies.

    A Bayesian linear regression of a candidate's score on its features
    (see :func:`_feature_values`), with prior ``w ~ N(0, I / alpha)`` and
    observation noise of variance ``sigma2``; each proposal samples ``w``
    from the posterior and picks the candidate it scores lowest.

    Args:
        alpha: Prior precision of the feature weights.
        sigma2: Observation-noise variance.  ``None`` matches it to the sample
            variance of the scores observed so far, which keeps exploration
            calibrated whatever their scale; a fixed value is only right for
            scores on a known scale.
    """

    alpha: float = 1.0
    sigma2: Optional[float] = 1.0

    def __post_init__(self) -> None:
        """Validate the hyperparameters and start with no observations.

        Raises:
            ValueError: If ``alpha`` is not finite and positive, or ``sigma2``
                is neither ``None`` nor finite and positive.
        """
        alpha = finite_float_or_none(self.alpha)
        if alpha is None or alpha <= 0.0:
            raise ValueError("alpha must be a finite positive value")
        self.alpha = alpha
        if self.sigma2 is not None:
            sigma2 = finite_float_or_none(self.sigma2)
            if sigma2 is None or sigma2 <= 0.0:
                raise ValueError("sigma2 must be a finite positive value or None")
            self.sigma2 = sigma2

        self._feature_dim = len(_featurize(StrategySpec()))
        self._X: List[tuple[int, ...]] = []
        self._y: List[float] = []

    def observe(self, spec: StrategySpec, score: float) -> None:
        """Record the score of an evaluated strategy (lower is better).

        Args:
            spec: The evaluated strategy.
            score: Its score.

        Raises:
            ValueError: If ``spec`` is invalid or ``score`` is not finite.
        """
        score_value = finite_float_or_none(score)
        if score_value is None:
            raise ValueError("score must be finite")

        self._X.append(_feature_values(spec))
        self._y.append(score_value)

    def _posterior(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return the posterior mean and precision matrix of the weights.

        The precision is ``alpha * I + X.T @ X / sigma2`` and the mean solves
        ``precision @ mean = X.T @ y / sigma2``; with no observations they are
        the prior's, zero and ``alpha * I``.
        """
        if not self._X:
            mean = np.zeros(self._feature_dim)
            precision = np.eye(self._feature_dim) * self.alpha
            return mean, precision

        X = np.asarray(self._X, dtype=float)
        y = np.asarray(self._y)
        inverse_std = self._inverse_noise_std()
        weighted_X = X * inverse_std
        precision = self.alpha * np.eye(X.shape[1]) + weighted_X.T @ weighted_X

        # Normalize the observations for the solve. Even a finite posterior
        # mean can have an unrepresentable unscaled X.T @ y.
        score_scale = float(np.max(np.abs(y))) or 1.0
        normalized = y / score_scale
        recovered = _cancelled_observation_rhs(X, y, normalized, score_scale)
        if recovered is None:
            rhs = X.T @ normalized
        else:
            rhs, score_scale = recovered
        if inverse_std > 1.0:
            # Factor the noise precision out of both sides of the solve.
            mean = np.linalg.solve(precision / inverse_std / inverse_std, rhs)
            mean *= score_scale
        else:
            mean = np.linalg.solve(precision, rhs)
            mean *= (score_scale * inverse_std) * inverse_std
        return mean, precision

    def _inverse_noise_std(self) -> float:
        """Compute reciprocal noise dispersion without squaring large scores."""
        if self.sigma2 is not None:
            return 1.0 / math.sqrt(self.sigma2)
        if len(self._y) < 2:
            return 1.0 / math.sqrt(_PRIOR_NOISE_VARIANCE)
        scores = np.asarray(self._y)
        if np.all(scores >= 0) or np.all(scores <= 0):
            # Nearby large scores can lose their dispersion when normalized
            # around zero. Shifting same-sign scores preserves it without overflow.
            scores = scores - scores[0]
        scale = float(np.max(np.abs(scores))) or 1.0
        relative_std = float(np.std(scores / scale, ddof=1))
        max_precision_sqrt = 1.0 / math.sqrt(_MIN_NOISE_VARIANCE)
        if relative_std == 0.0:
            return max_precision_sqrt
        return min((1.0 / relative_std) / scale, max_precision_sqrt)

    def _noise_variance(self) -> float:
        """Return the observation-noise variance the posterior assumes."""
        if self.sigma2 is not None:
            return float(self.sigma2)
        std = 1.0 / self._inverse_noise_std()
        return std * std

    def _combine_posterior_draw(
        self,
        mean: np.ndarray,
        deviation: np.ndarray,
        *,
        scale: float = 1.0,
        draw_scale: float = 1.0,
    ) -> np.ndarray:
        """Keep small stochastic terms available for exact candidate ranking."""
        ratio = draw_scale / scale
        scaled = deviation if ratio == 1.0 else deviation * ratio
        subnormal = ratio < 1.0 and np.any(
            (deviation != 0.0) & (np.abs(scaled) < np.finfo(float).tiny)
        )
        if not subnormal and not np.any(
            np.abs(scaled) < np.abs(mean) * _RELATIVE_ROUNDING_TOLERANCE
        ):
            return mean + scaled
        exact_ratio = Fraction(draw_scale) / Fraction(scale)
        return self._combine_exact_posterior_draw(
            (Fraction(float(value)) for value in mean),
            (Fraction(float(value)) * exact_ratio for value in deviation),
        )

    def _combine_exact_posterior_draw(
        self, mean: Iterable[Fraction], deviation: Iterable[Fraction]
    ) -> np.ndarray:
        """Keep the mean in the observed row space when adding small deviations."""
        # Under the isotropic prior, unobserved contrasts have zero mean. A
        # rounded solve can leak more into them than the draw contributes.
        center = np.asarray(list(mean), dtype=object)
        projected = np.zeros(center.shape, dtype=object)
        basis: list[tuple[np.ndarray, Fraction]] = []
        for row in dict.fromkeys(self._X):
            direction = np.asarray(list(map(Fraction, row)), dtype=object)
            for axis, squared_length in basis:
                direction -= axis * ((direction @ axis) / squared_length)
            squared_length = direction @ direction
            if not squared_length:
                continue
            basis.append((direction, squared_length))
            if len(basis) == center.size:
                projected = center
                break
            projected += direction * ((direction @ center) / squared_length)

        return projected + np.asarray(list(deviation), dtype=object)

    def _draw_exact_features(self, z: np.ndarray) -> np.ndarray:
        """Preserve the exact geometry of widely separated feature scales."""
        features = np.asarray(self._X, dtype=object)
        variance = (
            Fraction(self.sigma2)
            if self.sigma2 is not None
            else Fraction(self._inverse_noise_std()) ** -2
        )
        regularization = Fraction(self.alpha) * variance
        gram = features.T @ features
        gram += np.eye(self._feature_dim, dtype=object) * regularization
        rhs = features.T @ np.asarray(list(map(Fraction, self._y)), dtype=object)

        # Factor the regularized Gram matrix as L D L.T, storing L below
        # the diagonal. The prior makes every exact pivot strictly positive.
        for index in range(self._feature_dim):
            later = slice(index + 1, None)
            pivot = gram[index, index]
            column = gram[later, index]
            multipliers = column / pivot
            gram[later, later] -= np.outer(multipliers, column)
            gram[later, index] = multipliers
            # Forward solve the mean, then add independent draws in the
            # diagonal coordinates. Both use the same final L.T solve.
            rhs[later] -= multipliers * rhs[index]
            rhs[index] /= pivot
            if z[index]:
                rhs[index] += Fraction(float(z[index])) * _scaled_sqrt(variance / pivot)

        for index in reversed(range(self._feature_dim)):
            rhs[index] -= gram[index + 1 :, index] @ rhs[index + 1 :]
        return rhs

    def _draw_weights(self, z: np.ndarray) -> np.ndarray:
        """Draw posterior weights, scaled when necessary to rank candidates."""
        if not self._X:
            return z  # A positive common scale of the prior cannot affect the rank.
        # Even a balanced design can lose a unit contrast below NumPy's
        # rank tolerance. Bound its scaled spectral norm by the design size
        # before relying on the floating-point rank test.
        design_size = max(len(self._X), self._feature_dim)
        if max(map(max, self._X)) * design_size**2 >= 2**52:
            return self._draw_exact_features(z)

        # A solve can silently overflow on subnormal precision coefficients,
        # even when the matrix is well-conditioned relative to its scale.
        if self.alpha >= np.finfo(float).tiny:
            try:
                with np.errstate(over="raise", invalid="raise"):
                    mean, precision = self._posterior()
                    largest_diagonal = float(np.max(np.diag(precision)))
                    if largest_diagonal * _RELATIVE_ROUNDING_TOLERANCE < self.alpha:
                        # If precision = L L.T, solve(L.T, z) has covariance
                        # precision^-1 without explicitly inverting the matrix.
                        chol = np.linalg.cholesky(precision)
                        deviation = np.linalg.solve(chol.T, z)
                        if np.all(np.isfinite(mean)) and np.all(np.isfinite(deviation)):
                            return self._combine_posterior_draw(mean, deviation)
            except (FloatingPointError, np.linalg.LinAlgError):
                pass

        # In the right-singular basis the likelihood only contributes to
        # observed directions. The other directions retain the original prior
        # even when it is too small to survive addition to a dense precision.
        X = np.asarray(self._X, dtype=float)
        left, singular_values, right = np.linalg.svd(
            X, full_matrices=X.shape[0] < X.shape[1]
        )
        resolution = np.finfo(float).eps * max(X.shape) * singular_values[0]
        rank = int(np.count_nonzero(singular_values > resolution))
        observed = singular_values[:rank]
        prior_root = math.sqrt(self.alpha)
        inverse_std = self._inverse_noise_std()
        regularization = prior_root / inverse_std
        posterior_root = np.hypot(observed, regularization)

        y = np.asarray(self._y)
        score_scale = float(np.max(np.abs(y))) or 1.0
        normalized = y / score_scale
        recovered = _cancelled_observation_rhs(X, y, normalized, score_scale)
        if recovered is not None:
            score_scale = recovered[1]
        prior_std = 1.0 / prior_root
        # Scale for the magnitude of this draw instead of dividing by the
        # prior deviation even when the draw fits without it. Otherwise small
        # observed deviations may underflow before candidate scores are ranked.
        safe_draw = float(np.finfo(float).max) / (2 * math.sqrt(z.size))
        noise_scale = (float(np.max(np.abs(z))) / safe_draw) * max(1.0, prior_std)
        scale = max(score_scale, noise_scale)

        if rank < min(X.shape) and 0 < regularization < math.inf:
            columns = np.maximum(np.max(X, axis=0), 1.0)
            scaled_X = X / columns
            if np.linalg.matrix_rank(scaled_X) > rank:
                # Large feature scales can hide an observed direction in the
                # raw SVD. Factor the ridge system with balanced columns and
                # scale the prior consistently with the design.
                try:
                    with np.errstate(over="raise", invalid="raise", divide="raise"):
                        ridge = np.diag(regularization / columns)
                        q, r = np.linalg.qr(np.vstack((scaled_X, ridge)))
                        if recovered is None:
                            projected = q[: len(X)].T @ normalized
                        else:
                            projected = np.linalg.solve(r.T, recovered[0] / columns)
                        # Solve the stochastic RHS before bringing it to the
                        # score's scale, where it could otherwise underflow.
                        draw_scale = min(scale, max(1.0, noise_scale))
                        targets = np.column_stack(
                            (
                                projected * (score_scale / scale),
                                z / draw_scale / inverse_std,
                            )
                        )
                        weights = np.linalg.solve(r, targets) / columns[:, None]
                        if np.all(np.isfinite(weights)):
                            return self._combine_posterior_draw(
                                weights[:, 0],
                                weights[:, 1],
                                scale=scale,
                                draw_scale=draw_scale,
                            )
                except (FloatingPointError, np.linalg.LinAlgError):
                    pass

        if not math.isfinite(regularization):
            return right.T @ ((right @ (z / scale)) * prior_std)

        # With r² = alpha * sigma², the posterior mean multiplier is
        # s / (s² + r²), and the standard deviation is sigma / sqrt(s² + r²).
        mantissas, exponents = np.frexp(posterior_root)
        noise_mantissa, noise_exponent = math.frexp(inverse_std)
        deviation_mantissas = 1.0 / (mantissas * noise_mantissa)
        deviation_exponents = -exponents - noise_exponent
        deviation = np.ldexp(deviation_mantissas, deviation_exponents)
        if recovered is None:
            projected = left[:, :rank].T @ normalized
            mean = projected * (observed / posterior_root) / posterior_root
        else:
            mean = (right[:rank] @ recovered[0]) / posterior_root / posterior_root

        if float(np.min(deviation)) <= float(np.finfo(float).tiny) * scale:
            # At incompatible scales a large mean, including a shared
            # intercept, can erase a stochastic term that changes the ranking.
            # Combine the SVD components as exact dyadic values before scoring.
            basis = np.asarray(
                [[Fraction(value) for value in row] for row in right.tolist()],
                dtype=object,
            )
            components = basis @ np.asarray(
                list(map(Fraction, z.tolist())), dtype=object
            )
            deviations = [
                Fraction(mantissa) * Fraction(2) ** exponent
                for mantissa, exponent in zip(
                    deviation_mantissas.tolist(), deviation_exponents.tolist()
                )
            ]
            components[:rank] *= deviations
            components[rank:] *= Fraction(prior_std)
            score_multiplier = Fraction(score_scale)
            observed_mean = np.asarray(
                [Fraction(value) * score_multiplier for value in mean.tolist()],
                dtype=object,
            )
            return self._combine_exact_posterior_draw(
                basis[:rank].T @ observed_mean, basis.T @ components
            )

        rotated = right @ (z / scale)
        draw = rotated * prior_std
        draw[:rank] = rotated[:rank] * deviation
        mean_weights = right[:rank].T @ (mean * (score_scale / scale))
        return self._combine_posterior_draw(mean_weights, right.T @ draw)

    def propose(
        self, candidates: Sequence[StrategySpec], rng: np.random.Generator
    ) -> StrategySpec:
        """Return the candidate a posterior sample of the weights scores lowest.

        Args:
            candidates: Strategies to choose from.
            rng: Generator the weights are sampled with.

        Returns:
            One of ``candidates``; ties go to the first.

        Raises:
            ValueError: If ``candidates`` is empty or contains an invalid strategy.
        """
        if len(candidates) == 0:
            raise ValueError("candidates must contain at least one strategy")

        features = np.asarray(
            [_feature_values(candidate) for candidate in candidates], dtype=object
        )
        z = rng.standard_normal(self._feature_dim)
        # Normalizing inputs to the posterior solver can produce subnormals.
        with np.errstate(under="ignore"):
            w = self._draw_weights(z)

        # Identical feature columns contribute the same amount to every score.
        varying = np.any(features != features[0], axis=0)
        if not np.any(varying):
            return candidates[0]

        # Exact rescaling can give sampled weights different rational
        # denominators. Use their least common multiple to rank integer
        # feature vectors without rounding or overflow.
        ratios = [weight.as_integer_ratio() for weight in w[varying]]
        scale = math.lcm(*(denominator for _, denominator in ratios))
        weights = [
            numerator * (scale // denominator) for numerator, denominator in ratios
        ]
        scores = [
            sum(int(feature) * weight for feature, weight in zip(row, weights))
            for row in features[:, varying]
        ]
        best_idx = min(range(len(scores)), key=scores.__getitem__)
        return candidates[best_idx]
