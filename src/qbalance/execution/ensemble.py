# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Executing a twirled ensemble of compiled instances."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from qbalance.errors import error_message
from qbalance.execution.runner import _offset_simulator_seed, run_counts
from qbalance.mitigation.mthree import mitigate_twirled_counts
from qbalance.mitigation.zne import (
    fold_global_for_backend,
    realized_fold_factor,
    zne_extrapolate_counts,
)
from qbalance.transpile.suppression import (
    apply_measurement_untwirl_counts,
    normalize_measurement_flip_map,
)
from qbalance.utils import (
    measured_output_clbits,
    measurement_mitigation_layout,
    validate_integral,
)


def split_shots(shots: int, instances: int) -> List[int]:
    """Split ``shots`` across ``instances`` as evenly as possible.

    The first ``shots % instances`` instances receive one extra shot, so the
    shares always sum to ``shots``.  When there are more instances than shots
    the surplus instances get zero shots and are simply not run.

    Args:
        shots: Total shot budget, ``>= 1``.
        instances: Number of ensemble instances, ``>= 1``.

    Returns:
        One shot count per instance.

    Raises:
        ValueError: If either argument is not positive.
    """
    shots = validate_integral("shots", shots, positive=True)
    instances = validate_integral("instances", instances, positive=True)
    base, extra = divmod(shots, instances)
    return [base + (1 if index < extra else 0) for index in range(instances)]


def instance_flip_maps(
    metrics: Mapping[str, Any], instances: int
) -> List[Dict[int, int]]:
    """Return the measurement-twirl flip map of every ensemble instance.

    Args:
        metrics: Compile metrics carrying ``measurement_flip_maps`` (one map per
            instance) or, for single-instance results, ``measurement_flip_map``.
        instances: Number of compiled instances.

    Returns:
        One normalized flip map per instance.

    Raises:
        ValueError: If the recorded flip maps do not match the instance count.
    """
    maps = metrics.get("measurement_flip_maps")
    if isinstance(maps, list) and len(maps) == instances:
        return [normalize_measurement_flip_map(flip_map) for flip_map in maps]
    if instances == 1 and maps is None:
        return [normalize_measurement_flip_map(metrics.get("measurement_flip_map"))]
    raise ValueError(
        f"expected {instances} measurement flip maps, found "
        f"{len(maps) if isinstance(maps, list) else 'none'}"
    )


def merge_counts(distributions: Iterable[Mapping[str, Any]]) -> Dict[str, Any]:
    """Sum counts (or weights) key by key across instances."""
    merged: Dict[str, Any] = {}
    for distribution in distributions:
        for key, value in distribution.items():
            merged[key] = merged.get(key, 0) + value
    return merged


@dataclass
class EnsembleRun:
    """Outcome of running one compiled ensemble, with optional mitigation.

    Attributes:
        counts: Untwirled counts of every instance, merged.
        mthree_probs: M3-mitigated quasi-probabilities, when M3 was requested
            and succeeded.
        mthree_error: Why M3 failed, when it was requested and did.
        zne_realized_factors: Noise scale factors the folded circuits actually
            ran at, recorded once every folded run succeeded.
        zne_probs: Zero-noise extrapolated probabilities, when ZNE was
            requested and succeeded.
        zne_error: Why ZNE failed, when it was requested and did.
        parity_clbits: Classical memory slots carrying measurement results,
            when this is recoverable from the circuit.
    """

    counts: Dict[str, Any]
    mthree_probs: Optional[Dict[str, float]] = None
    mthree_error: Optional[str] = None
    zne_realized_factors: Optional[List[float]] = None
    zne_probs: Optional[Dict[str, float]] = None
    zne_error: Optional[str] = None
    parity_clbits: Optional[tuple[int, ...]] = None


def run_ensemble(
    backend: Any,
    instances: Sequence[Any],
    metrics: Mapping[str, Any],
    *,
    shots: int,
    seed: int,
    mthree: bool = False,
    zne_factors: Sequence[float] = (),
    zne_degree: int = 1,
) -> EnsembleRun:
    """Run a compiled ensemble and apply the requested mitigation.

    A twirl only suppresses noise averaged over its instances, so the shot
    budget is split across all of them (see ``split_shots``), instance ``i``
    runs with ``seed_simulator=seed + i``, and each instance's counts are
    untwirled with its own flip map before they are merged.

    M3 corrects each instance's counts as measured and untwirls afterwards,
    because its calibration describes the physical readout channel.  ZNE folds
    every instance at each factor and reruns it with the same share. Each
    folded run uses a fresh seed, including repeated folds. Specifically, the
    ``j``-th folded sample (starting at 1) runs instance ``i`` with seed
    ``seed + j * len(instances) + i``. Simulator seeds wrap modulo ``2**63``.
    A factor that realizes 1 reuses the unfolded runs. The fit uses the
    realized factors. The factors and degree are checked before any folded
    circuit runs, so an invalid ZNE configuration keeps the raw counts.

    Args:
        backend: Backend to run on.
        instances: Compiled ensemble instances.
        metrics: Their compile metrics, carrying the measurement flip maps.
        shots: Total shot budget, split across the instances.
        seed: Non-negative base simulator seed.
        mthree (default: False): Whether to apply M3 readout mitigation.
        zne_factors (default: ()): ZNE noise scale factors; empty skips ZNE.
        zne_degree (default: 1): Polynomial degree of the ZNE fit.

    Returns:
        The merged counts plus each requested mitigation's estimate or error.

    Raises:
        Exception: Whatever the unmitigated runs raise.  A mitigation failure
            is recorded in the result instead, so it keeps the counts.
    """
    seed = validate_integral("seed", seed, non_negative=True)
    flip_maps = instance_flip_maps(metrics, len(instances))
    runs = [
        (index, instance, flip_map, share)
        for index, (instance, flip_map, share) in enumerate(
            zip(instances, flip_maps, split_shots(shots, len(instances)))
        )
        if share > 0
    ]
    raw_counts = [
        run_counts(
            backend,
            instance,
            shots=share,
            seed_simulator=_offset_simulator_seed(seed, index),
        )
        for index, instance, _, share in runs
    ]
    counts = merge_counts(
        apply_measurement_untwirl_counts(raw, flip_map)
        for raw, (_, _, flip_map, _) in zip(raw_counts, runs)
    )
    result = EnsembleRun(
        counts=counts, parity_clbits=measured_output_clbits(instances[0])
    )
    if mthree:
        try:
            measured_qubits, clbits = measurement_mitigation_layout(instances[0])
            for _, instance, _, _ in runs[1:]:
                if measurement_mitigation_layout(instance) != (measured_qubits, clbits):
                    raise ValueError(
                        "M3 requires the same readout layout on every instance."
                    )
            # Untwirling first would hand M3 bits whose 0->1 and 1->0 error
            # rates are swapped wherever a twirl flip was applied.
            result.mthree_probs = mitigate_twirled_counts(
                backend,
                raw_counts,
                [flip_map for _, _, flip_map, _ in runs],
                measured_qubits=measured_qubits,
                seed=_offset_simulator_seed(seed, 0),
                clbits=clbits,
            )
        except Exception as e:
            result.mthree_error = error_message(e)
    if len(zne_factors):
        try:
            degree = validate_integral("degree", zne_degree, non_negative=True)
            requested = tuple(zne_factors)
            realized = [float(realized_fold_factor(factor)) for factor in requested]
            if len(realized) <= degree:
                raise ValueError("not enough points for requested polynomial degree")
            if len(set(realized)) <= degree:
                raise ValueError("not enough distinct realized factors for the degree")
            counts_per_factor = []
            seed_offset = 0
            for factor, realized_factor in zip(requested, realized):
                if realized_factor == 1:
                    # Unfolded: the very runs (circuits, shares and seeds)
                    # already made above.
                    counts_per_factor.append(counts)
                    continue
                # Reusing seeds correlates samples across factors, even if the
                # circuits have different folds. Reserve a fresh block each time.
                seed_offset += len(instances)
                folded_counts = []
                for index, instance, flip_map, share in runs:
                    folded = fold_global_for_backend(instance, backend, factor)
                    folded_raw = run_counts(
                        backend,
                        folded,
                        shots=share,
                        seed_simulator=_offset_simulator_seed(
                            seed, seed_offset + index
                        ),
                    )
                    folded_counts.append(
                        apply_measurement_untwirl_counts(folded_raw, flip_map)
                    )
                counts_per_factor.append(merge_counts(folded_counts))
            result.zne_realized_factors = realized
            fit_kwargs: dict[str, Any] = {"degree": degree}
            if result.parity_clbits is not None:
                fit_kwargs["clbits"] = result.parity_clbits
            result.zne_probs = zne_extrapolate_counts(
                realized, counts_per_factor, **fit_kwargs
            )
        except Exception as e:
            result.zne_error = error_message(e)
    return result
