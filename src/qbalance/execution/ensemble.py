# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Executing a twirled ensemble of compiled instances."""

from __future__ import annotations

from dataclasses import dataclass
from math import gcd
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from qbalance._readout_provenance import measurement_parity_slots
from qbalance.errors import error_message
from qbalance.execution.runner import (
    _canonical_counts,
    _offset_simulator_seed,
    run_counts,
)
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
    validate_flag,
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


def _ensemble_readout_layout(
    instances: Iterable[Any],
) -> tuple[Optional[tuple[int, ...]], Any, set[int]]:
    """Validate layouts, select the count-key format, and collect ambiguous slots."""
    from qiskit import QuantumCircuit

    first_slots = None
    known_layout = None
    reference = None
    conflicting_slots: set[int] = set()
    for index, instance in enumerate(instances):
        if not isinstance(instance, QuantumCircuit):
            if index == 0:
                first_slots = measured_output_clbits(instance)
            continue
        slots, conflicts = measurement_parity_slots(instance)
        conflicting_slots.update(conflicts)
        if index == 0:
            first_slots = slots
        layout = (instance.num_clbits, slots)
        if known_layout is not None and layout != known_layout:
            raise ValueError(
                "Sampled ensemble instances must use the same classical "
                "measurement slots and memory width."
            )
        if reference is None:
            reference = instance
        known_layout = layout
    return first_slots, reference, conflicting_slots


def _normalize_readout_format(
    counts: Dict[str, int], instance: Any, reference: Any
) -> Dict[str, int]:
    """Render real members' compatible count keys in the ensemble format."""
    from qiskit import QuantumCircuit

    if reference is not None and isinstance(instance, QuantumCircuit):
        if instance.clbits != reference.clbits or instance.cregs != reference.cregs:
            return _canonical_counts(counts, reference)
    return counts


def _observed_shot_proportions(
    distributions: Iterable[Mapping[str, int]],
) -> tuple[int, ...]:
    """Describe the relative shot counts exactly, independent of overall scale."""
    shots = tuple(sum(counts.values()) for counts in distributions)
    divisor = max(1, gcd(*shots))
    return tuple(share // divisor for share in shots)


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
        parity_clbits: Selected classical memory slots. A value of ``None``
            uses all bits in the count keys when ``parity_error`` is absent.
        parity_error: Why measurement parity cannot be recovered from the counts.
    """

    counts: Dict[str, Any]
    mthree_probs: Optional[Dict[str, float]] = None
    mthree_error: Optional[str] = None
    zne_realized_factors: Optional[List[int]] = None
    zne_probs: Optional[Dict[str, float]] = None
    zne_error: Optional[str] = None
    parity_clbits: Optional[tuple[int, ...]] = None
    parity_error: Optional[str] = None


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
    budget is split across all of them (see ``split_shots``). Simulator stream
    indices start at zero and each instance's counts are untwirled with its own
    flip map before they are merged. Real circuit members share the count-key
    format of the first such sampled member.

    M3 corrects each instance's counts as measured and untwirls afterwards,
    because its calibration describes the physical readout channel.  ZNE folds
    every instance at each factor and reruns it with the same share. Each
    folded run uses a fresh stream, including repeated folds. Specifically, the
    ``j``-th folded sample (starting at 1) runs instance ``i`` at stream index
    ``j * len(instances) + i``. An odd stride separates the derived seeds modulo
    ``2**63`` while preserving the caller's base seed at stream index zero.
    M3 calibration jobs use negative stream indices.
    A factor that realizes 1 reuses the unfolded runs. The fit uses the
    realized factors. The factors and degree are checked before any folded
    circuit runs, so an invalid ZNE configuration keeps the raw counts.
    Partial histograms are accepted when the proportions of observed shots
    across ensemble members agree for every fitted factor. If a stored value
    can obscure a measurement result in the counts, the run preserves those
    counts and records why parity and its extrapolation are unavailable.

    Args:
        backend: Backend to run on.
        instances: Compiled ensemble instances with the same classical
            measurement slots and memory width whenever known.
        metrics: Their compile metrics, carrying the measurement flip maps.
        shots: Total shot budget, split across the instances.
        seed: Non-negative base simulator seed.
        mthree (default: False): Whether to apply M3 readout mitigation.
        zne_factors (default: ()): ZNE noise scale factors; empty skips ZNE.
        zne_degree (default: 1): Polynomial degree of the ZNE fit.

    Returns:
        The merged counts plus each requested mitigation's estimate or error.

    Raises:
        ValueError: If ``mthree`` is not a boolean or sampled instances have
            incompatible classical layouts.
        Exception: Whatever the unmitigated runs raise.  A mitigation failure
            is recorded in the result instead, so it keeps the counts.
    """
    mthree = validate_flag("mthree", mthree)
    seed = validate_integral("seed", seed, non_negative=True)
    flip_maps = instance_flip_maps(metrics, len(instances))
    runs = [
        (index, instance, flip_map, share)
        for index, (instance, flip_map, share) in enumerate(
            zip(instances, flip_maps, split_shots(shots, len(instances)))
        )
        if share > 0
    ]
    parity_clbits, readout_reference, conflicting_slots = _ensemble_readout_layout(
        run[1] for run in runs
    )
    raw_counts = [
        run_counts(
            backend,
            instance,
            shots=share,
            seed_simulator=_offset_simulator_seed(seed, index),
        )
        for index, instance, _, share in runs
    ]
    raw_counts = [
        _normalize_readout_format(raw, instance, readout_reference)
        for raw, (_, instance, _, _) in zip(raw_counts, runs)
    ]
    counts = merge_counts(
        apply_measurement_untwirl_counts(raw, flip_map)
        for raw, (_, _, flip_map, _) in zip(raw_counts, runs)
    )
    result = EnsembleRun(counts=counts, parity_clbits=parity_clbits)
    if conflicting_slots:
        result.parity_clbits = None
        result.parity_error = (
            "Measurement parity is unavailable because classical slots "
            f"{sorted(conflicting_slots)} can contain either a measurement "
            "result or a nonmeasurement value."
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
                seed=_offset_simulator_seed(seed, -1),
                clbits=clbits,
            )
        except Exception as e:
            result.mthree_error = error_message(e)
    try:
        if zne_factors is None or isinstance(
            zne_factors, (str, bytes, bytearray, Mapping)
        ):
            raise ValueError("zne_factors must be a sequence of noise scale factors")
        if len(zne_factors):
            if result.parity_error is not None:
                raise ValueError(
                    f"ZNE cannot extrapolate parity. {result.parity_error}"
                )
            degree = validate_integral("degree", zne_degree, non_negative=True)
            requested = tuple(zne_factors)
            realized = [realized_fold_factor(factor) for factor in requested]
            if len(realized) <= degree:
                raise ValueError("not enough points for requested polynomial degree")
            if len(set(realized)) <= degree:
                raise ValueError("not enough distinct realized factors for the degree")
            counts_per_factor = []
            reference_proportions = None
            seed_offset = 0
            for factor, realized_factor in zip(requested, realized):
                if realized_factor == 1:
                    # Unfolded: the very runs (circuits, shares and seeds)
                    # already made above.
                    proportions = _observed_shot_proportions(raw_counts)
                    factor_counts = counts
                else:
                    # Give every folded sample its own simulator seed block.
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
                        normalized = _normalize_readout_format(
                            folded_raw, folded, readout_reference
                        )
                        folded_counts.append(
                            apply_measurement_untwirl_counts(normalized, flip_map)
                        )
                    proportions = _observed_shot_proportions(folded_counts)
                    factor_counts = merge_counts(folded_counts)
                if (
                    reference_proportions is not None
                    and proportions != reference_proportions
                ):
                    raise ValueError(
                        "ZNE requires the same observed shot proportions across "
                        "fitted factors."
                    )
                reference_proportions = proportions
                counts_per_factor.append(factor_counts)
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
