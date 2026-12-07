# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from fractions import Fraction
from math import fsum, isfinite
from typing import Any, Dict, Mapping, Sequence

import numpy as np

from qbalance.logging import get_logger
from qbalance.utils import (
    SCHEDULING_DIRECTIVES,
    _is_operation,
    _is_zero_trip_loop,
    executed_operation_count,
    instruction_parts,
    is_terminal_measurement,
    shares_bit,
    validate_integral,
)

log = get_logger(__name__)

# Scheduling directives: they neither change the state nor read a classical bit,
# so they never disqualify a trailing measurement block.
_SUFFIX_TRANSPARENT_OPS = SCHEDULING_DIRECTIVES


_NON_TERMINAL_MEASUREMENT_ERROR = (
    "Global folding supports circuits with measurements only when all "
    "measurements are terminal."
)


_InstructionParts = tuple[Any, tuple[Any, ...], tuple[Any, ...]]


def _split_terminal_suffix(
    circuit: Any,
) -> tuple[list[_InstructionParts], Any, list[_InstructionParts]]:
    """Return the leading state preparation, invertible part, and terminal instructions.

    Every measurement must be terminal (see
    :func:`~qbalance.utils.is_terminal_measurement`).
    The split is decided per qubit rather than at the first measurement in
    ``circuit.data``: instruction order is only a topological order, so a qubit
    that finishes early is routinely measured before gates on other qubits are
    listed.  Cutting at the first measurement would replay those later gates
    once instead of folding them, silently leaving part of the circuit's noise
    unscaled.  A terminal measurement commutes with everything listed after it
    (nothing later shares its qubit or clbit), so moving all of them behind the
    folded unitary preserves the computation.  Directives listed after a
    qubit's terminal measurement stay behind it as well. Classical stores
    run once alongside the measurements, in their original relative order.

    Leading resets and native ``Initialize`` instructions prepare a state
    before any gate touches their qubits. They run once ahead of the folded
    unitary, preserving their relative order. Delays before those preparations
    on the same wire run once in the preamble too, so their idle noise still
    precedes the preparation that resets that wire.
    """
    copy_empty_like = getattr(circuit, "copy_empty_like", None)
    if not callable(copy_empty_like):
        return [], circuit, []

    from qiskit.circuit.exceptions import CircuitError
    from qiskit.circuit.library import Initialize

    data = [instruction_parts(entry) for entry in list(getattr(circuit, "data", []))]
    unitary = copy_empty_like()
    leading_indices: set[int] = set()
    unitary_indices: list[int] = []
    pending_delays: dict[Any, list[int]] = {}
    terminal: list[_InstructionParts] = []
    measured_qubits: list[Any] = []
    touched_qubits: list[Any] = []
    for index, (inst, qargs, cargs) in enumerate(data):
        name = getattr(inst, "name", "")
        if _is_zero_trip_loop(inst):
            continue
        if name == "store":
            terminal.append((inst, qargs, cargs))
            continue
        is_initialize = isinstance(inst, Initialize)
        if name == "reset" or is_initialize:
            if not shares_bit(qargs, touched_qubits):
                leading_indices.add(index)
                for qubit in qargs:
                    leading_indices.update(pending_delays.pop(qubit, []))
                continue
            if is_initialize:
                raise CircuitError(
                    "Global folding cannot invert an Initialize after a gate "
                    "on any of its qubits."
                )
        if name not in _SUFFIX_TRANSPARENT_OPS:
            touched_qubits.extend(qargs)
        if name == "measure":
            if not is_terminal_measurement(data, index):
                raise ValueError(_NON_TERMINAL_MEASUREMENT_ERROR)
            terminal.append((inst, qargs, cargs))
            measured_qubits.extend(qargs)
            continue
        if (
            name in _SUFFIX_TRANSPARENT_OPS
            and qargs
            and all(shares_bit((qubit,), measured_qubits) for qubit in qargs)
        ):
            terminal.append((inst, qargs, cargs))
            continue
        unitary_indices.append(index)
        if name == "delay" and qargs:
            pending_delays.setdefault(qargs[0], []).append(index)

    for index in unitary_indices:
        if index not in leading_indices:
            unitary.append(*data[index])
    leading = [data[index] for index in sorted(leading_indices)]
    return leading, unitary, terminal


def _validated_scale(scale: Any) -> float:
    """Return ``scale`` as a float after checking it is a finite value >= 1."""
    if isinstance(scale, (bool, np.bool_)):
        raise ValueError("scale must be a finite real value >= 1.0")
    try:
        scale_f = float(scale)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("scale must be a finite real value >= 1.0") from exc
    if not np.isfinite(scale_f) or scale_f < 1.0:
        raise ValueError("scale must be a finite real value >= 1.0")
    return scale_f


def realized_fold_factor(scale: float) -> int:
    """Return the noise-scale factor :func:`fold_global` actually applies.

    Global folding builds ``U (U^dagger U)^r`` and therefore only realizes odd
    integer factors: a requested ``scale`` is rounded up to the next odd
    integer (``2.0 -> 3``, ``3.0 -> 3``, ``4.0 -> 5``) and ``1.0`` stays ``1``.
    Extrapolation must use these realized factors -- fitting against the
    requested values would place, for example, the ``2.0`` and ``3.0`` samples
    at different noise levels even though both ran at ``3``.

    Args:
        scale: Requested noise scale factor, ``>= 1.0``.

    Returns:
        The odd integer folding factor.

    Raises:
        ValueError: If ``scale`` is not a finite real value ``>= 1.0``.
    """
    scale_f = _validated_scale(scale)
    if scale_f == 1.0:
        return 1
    k = int(np.ceil(scale_f))
    if k % 2 == 0:
        k += 1
    return k


def _intercept_weights(factors: np.ndarray, degree: int) -> np.ndarray:
    """Weights mapping measured values to the fitted polynomial at zero."""
    if degree == 0:
        return np.full(len(factors), 1 / len(factors))
    low = float(factors.min())
    span = float(factors.max()) - low
    # Raw powers of even modest noise factors can differ by many orders of
    # magnitude. Use a Chebyshev basis on [-1, 1] for the same polynomial fit.
    scaled = 2 * ((factors - low) / span) - 1
    design = np.polynomial.chebyshev.chebvander(scaled, degree)
    try:
        with np.errstate(over="raise", invalid="raise"):
            at_zero = np.polynomial.chebyshev.chebvander(
                [-1 - 2 * (low / span)], degree
            )[0]
    except FloatingPointError as exc:
        raise ValueError("noise factors exceed the numerical range of the fit") from exc
    weights, _, rank, _ = np.linalg.lstsq(design.T, at_zero, rcond=None)
    if rank < degree + 1 or not np.all(np.isfinite(weights)):
        raise ValueError(
            "noise factors are too ill-conditioned for the requested degree"
        )
    return weights


def zne_sampling_overhead(factors: Sequence[float], degree: int = 1) -> float:
    """Return the factor by which ZNE multiplies the shots a precision needs.

    Every folded factor runs on the full shot budget, and the extrapolated
    value is a fixed linear combination ``sum(w_i * y_i)`` of the measured
    points (the intercept of the least-squares polynomial fit). For independent
    points of equal variance, its variance is ``sum(w_i**2)`` times that of one
    point. Matching the precision of a
    single unmitigated run therefore takes ``n * sum(w_i**2)`` times the shots
    for ``n`` runs: 4.375 for the default linear fit at factors
    ``(1, 3, 5)``, and about 15.7 for a quadratic one.  The fit uses the
    factors folding actually realizes (see :func:`realized_fold_factor`).

    Every factor that realizes 1 reuses the one unfolded run, as
    :func:`~qbalance.execution.ensemble.run_ensemble` executes it: those
    points are a single measurement, which counts once among the runs and
    carries the sum of their weights. The unfolded circuit also runs when
    omitted from the fit. It uses a shot budget and has zero fit weight.

    Args:
        factors: Requested noise scale factors, each ``>= 1.0``.
        degree (default: 1): Degree of the extrapolation polynomial.

    Returns:
        The shot multiplier, ``>= 1.0``.

    Raises:
        ValueError: If a factor is invalid or the realized factors are too few
            for ``degree``.
    """
    realized = np.asarray([realized_fold_factor(f) for f in factors], dtype=float)
    degree = validate_integral("degree", degree, non_negative=True)
    if np.unique(realized).size < degree + 1:
        raise ValueError("not enough distinct realized factors for the degree")
    intercept_weights = _intercept_weights(realized, degree)
    unfolded = realized == 1.0
    runs = 1 + int(np.count_nonzero(~unfolded))
    try:
        with np.errstate(over="raise", invalid="raise"):
            variance = np.sum(intercept_weights[unfolded]) ** 2 + np.sum(
                intercept_weights[~unfolded] ** 2
            )
            return float(runs * variance)
    except FloatingPointError as exc:
        raise ValueError("ZNE sampling overhead exceeds the numerical range") from exc


def _inverse_fold_segment(circuit: Any) -> Any:
    """Invert a folding segment, preserving reversible static loops."""
    copy_empty_like = getattr(circuit, "copy_empty_like", None)
    if not callable(copy_empty_like):
        return circuit.inverse()

    from qiskit.circuit import ForLoopOp

    data = [instruction_parts(entry) for entry in circuit.data]
    if not any(isinstance(operation, ForLoopOp) for operation, _, _ in data):
        return circuit.inverse()

    inverse = copy_empty_like()
    inverse.global_phase = -circuit.global_phase
    for operation, qubits, clbits in reversed(data):
        if isinstance(operation, ForLoopOp):
            indices, parameter, body = operation.params
            if not indices:
                continue
            # Iterations can apply different unitaries through a loop
            # parameter. U† reverses both the iterations and each body.
            inverse_operation = ForLoopOp(
                indices[::-1],
                parameter,
                _inverse_fold_segment(body),
                label=operation.label,
            )
        else:
            inverse_operation = operation.inverse()
        inverse.append(inverse_operation, qubits, clbits)
    return inverse


def _is_foldable_instruction(operation: Any, qubits: tuple[Any, ...]) -> bool:
    """Whether repeating an instruction can scale gate or idle noise."""
    return bool(qubits) and (
        _is_operation(operation)
        or (operation.name == "delay" and operation.duration != 0)
    )


def fold_global(circuit: Any, scale: float) -> Any:
    """Globally fold ``circuit`` to scale its noise by an odd integer factor.

    Args:
        circuit: QuantumCircuit to fold. Every measurement must be terminal.
            Resets and native initializations must precede gates on their
            qubits. Delays before a leading preparation run once. Reversible
            static loops are inverted without unrolling them.
        scale: Requested noise scale factor, ``>= 1.0``; it is rounded up to the
            odd factor reported by :func:`realized_fold_factor`.

    Returns:
        ``circuit`` itself when the realized factor is 1, otherwise the folded
        circuit ``U (U^dagger U)^r`` between state preparation and the
        terminal measurements and classical stores.

    Raises:
        ValueError: If ``scale`` is invalid, a measurement is not terminal,
            or a factor above 1 has no quantum operation or idle time to fold.
        CircuitError: If the part to fold cannot be inverted (a reset after
            other operations on its qubit, say).
    """
    k = realized_fold_factor(scale)
    if k == 1:
        return circuit

    leading_preparation, base, terminal_suffix = _split_terminal_suffix(circuit)
    copy_empty_like = getattr(base, "copy_empty_like", None)
    if callable(copy_empty_like) and not executed_operation_count(
        base, _is_foldable_instruction
    ):
        raise ValueError("Global folding found no foldable quantum operations.")
    inv = _inverse_fold_segment(base)
    if callable(copy_empty_like):
        # Build on one set of classical declarations. Composing circuit
        # copies would try to declare the same standalone variable again.
        # The copy has U's global phase; each U† U pair adds zero phase.
        out = copy_empty_like()
        for inst, qargs, cargs in leading_preparation:
            out.append(inst, qargs, cargs)
        for index in range(k):
            segment = inv if index % 2 else base
            for entry in segment.data:
                out.append(*instruction_parts(entry))
    else:
        out = base.copy()
        for _ in range((k - 1) // 2):
            out = out.compose(inv).compose(base)

    for inst, qargs, cargs in terminal_suffix:
        out.append(inst, qargs, cargs)

    out.name = f"{getattr(circuit,'name','circuit')}_fold{k}"
    return out


def _rebase_to_backend(circuit: Any, backend: Any) -> Any:
    """Re-express an already-compiled circuit in the backend's native basis.

    Global folding appends ``U.inverse()``, which introduces adjoint gates that
    are not part of the backend basis (an ``sx`` basis gains ``sxdg``), so a
    folded circuit is rejected at execution even though the circuit it folded
    was fully compiled.  Re-running the preset pass manager at optimization
    level 0 with the identity layout restores a runnable basis while leaving the
    folding, the qubit layout, and the measurement clbit mapping intact -- all
    of which the ZNE extrapolation depends on to compare counts across factors.

    A circuit narrower than the backend was not laid out on it -- an
    unconstrained simulator such as ``AerSimulator()`` keeps a circuit's own
    width -- and the preset pass manager would widen it to the whole backend
    with ancillas.  Its gates are translated in place instead, which keeps
    every qubit and classical bit, and so the count keys, where they are.

    Returns the circuit unchanged when the backend cannot be described to the
    preset pass manager, or when the translation fails.
    """
    try:
        from qiskit.providers import BackendV2
        from qiskit.transpiler.preset_passmanagers import (
            generate_preset_pass_manager,
            generate_translation_passmanager,
            generate_unroll_3q,
        )
    except Exception:  # pragma: no cover - qiskit always provides these
        return circuit

    if not isinstance(backend, BackendV2):
        return circuit

    num_qubits = getattr(circuit, "num_qubits", None)
    if not isinstance(num_qubits, int):
        return circuit

    try:
        if num_qubits == getattr(backend, "num_qubits", None):
            pass_manager = generate_preset_pass_manager(
                optimization_level=0,
                backend=backend,
                initial_layout=list(range(num_qubits)),
            )
        else:
            target = backend.target
            if target is None:
                return circuit
            # Targets without a fixed width need an explicit basis for
            # high-level synthesis, even when they list their native gates.
            basis = sorted(target.operation_names)
            pass_manager = generate_unroll_3q(target=target, basis_gates=basis)
            pass_manager += generate_translation_passmanager(
                target=target, basis_gates=basis
            )
        return pass_manager.run(circuit)
    except Exception as e:
        log.warning("Could not rebase folded circuit to the backend basis: %s", e)
        return circuit


def fold_global_for_backend(circuit: Any, backend: Any, scale: float) -> Any:
    """Fold a compiled circuit and return it runnable on ``backend``.

    Args:
        circuit: Compiled QuantumCircuit to fold.
        backend: Backend the folded circuit will be executed on.
        scale: Noise scale factor, ``>= 1.0``.

    Returns:
        The folded circuit, expressed in the backend's native basis.

    Raises:
        ValueError: If ``scale`` is invalid or cannot be realized by folding.
    """
    folded = fold_global(circuit, scale)
    if folded is circuit:
        return circuit
    rebased = _rebase_to_backend(folded, backend)
    # Re-basing runs a fresh preset pass manager, which stamps the identity
    # layout it was given onto the result.  The folded circuit still acts on
    # the same physical qubits with the same net routing permutation --
    # (U^dagger U)^r is the identity, permutation included -- so the compiled
    # circuit's own TranspileLayout remains the accurate description.
    if hasattr(circuit, "_layout") and rebased is not circuit:
        rebased._layout = circuit._layout
    return rebased


def _bit_positions(bitstr: str) -> list[int]:
    """Return positions of binary digits in a Qiskit count key."""
    return [idx for idx, char in enumerate(bitstr) if char in {"0", "1"}]


def _parity(bitstr: str, clbits: Sequence[int] | None = None) -> int:
    """Return even/odd parity for binary digits in a Qiskit count key."""
    if clbits is None:
        return bitstr.count("1") % 2
    positions = _bit_positions(bitstr)
    if any(clbit >= len(positions) for clbit in clbits):
        raise ValueError("clbits do not fit the count keys")
    return sum(bitstr[positions[-1 - clbit]] == "1" for clbit in clbits) % 2


def _validated_clbits(clbits: Sequence[int] | None) -> tuple[int, ...] | None:
    """Validate the optional parity selection once per distribution calculation."""
    if clbits is None:
        return None
    selected = tuple(
        validate_integral("clbit", bit, non_negative=True) for bit in clbits
    )
    if len(selected) != len(set(selected)):
        raise ValueError("clbits must identify distinct classical bits")
    return selected


def _counts_to_expval_z(
    counts: Mapping[str, int],
    *,
    validate: bool = False,
    clbits: Sequence[int] | None = None,
) -> float:
    """Return the Z-parity expectation of ``counts``.

    Args:
        counts: Counts keyed by Qiskit bitstrings.
        validate (default: False): Check that ``counts`` is non-empty, its
            values are non-negative integers with a positive total, and its
            keys hold binary digits (and register-separating spaces) only.
            Unvalidated, an empty mapping gives 0.
        clbits: Validated right-indexed classical bits to include, or all bits.

    Raises:
        ValueError: If ``validate`` is set and a check fails.
    """
    if validate and not counts:
        raise ValueError("counts entries must be non-empty mappings")

    shots = 0
    s = 0
    for bitstr, c in counts.items():
        if validate:
            if isinstance(c, bool) or not isinstance(c, (int, np.integer)):
                raise ValueError("counts values must be non-negative integers")
            if c < 0:
                raise ValueError("counts values must be non-negative integers")
        if validate:
            if not isinstance(bitstr, str) or not bitstr:
                raise ValueError("counts keys must be non-empty bitstrings")
            if not _bit_positions(bitstr):
                raise ValueError("counts keys must contain at least one binary digit")
            if any(char not in {"0", "1", " "} for char in bitstr):
                raise ValueError(
                    "counts keys must contain only binary digits and spaces"
                )

        parity = _parity(bitstr, clbits)
        count = int(c)
        shots += count
        s += count if parity == 0 else -count

    if validate:
        if shots <= 0:
            raise ValueError("each counts entry must contain at least one shot")
    else:
        shots = shots or 1
    return s / shots


def parity_expectation_value(
    distribution: Mapping[str, float], *, clbits: Sequence[int] | None = None
) -> float:
    """Return the Z-parity expectation of a counts or probability mapping.

    The value is ``<Z x ... x Z>`` over every measured bit: the weight of
    even-parity bitstrings minus that of odd-parity ones, normalized by the
    total weight.  It is the observable ZNE extrapolates, so it is also what
    uncut, mitigated and cut executions report for comparison.

    Args:
        distribution: Counts or (quasi-)probabilities keyed by Qiskit bitstrings.
        clbits: Classical bit indices to include, with bit 0 on the right.
            The default includes every bit in the keys.

    Returns:
        The parity expectation in ``[-1, 1]`` for a probability distribution.

    Raises:
        ValueError: If a weight is non-finite, the mapping carries no positive
            total weight, or a selected bit does not fit the keys.
    """
    clbits = _validated_clbits(clbits)
    weights = []
    signed_weights = []
    for bitstr, weight in distribution.items():
        value = float(weight)
        if not isfinite(value):
            raise ValueError("distribution weights must be finite")
        weights.append(value)
        signed_weights.append(value if _parity(bitstr, clbits) == 0 else -value)

    total: float | Fraction
    signed: float | Fraction
    try:
        total = fsum(weights)
        signed = fsum(signed_weights)
    except OverflowError:
        # The normalized ratio can be finite even when either sum overflows.
        total = sum(map(Fraction, weights), Fraction())
        signed = sum(map(Fraction, signed_weights), Fraction())
    if not total > 0.0:
        raise ValueError("distribution must carry a positive total weight")
    return float(signed / total)


def _pooled_scale_counts(samples: Sequence[Dict[str, int]]) -> Mapping[str, int]:
    """Combine the shots measured at one realized scale."""
    if len(samples) == 1:
        return samples[0]
    pooled: dict[str, int] = {}
    for counts in samples:
        for outcome, count in counts.items():
            pooled[outcome] = pooled.get(outcome, 0) + int(count)
    return pooled


def zne_extrapolate_counts(
    factors: Sequence[float],
    counts_per_factor: Sequence[Dict[str, int]],
    degree: int = 1,
    *,
    clbits: Sequence[int] | None = None,
) -> Dict[str, float]:
    """Extrapolate counts measured at several noise scales to zero noise.

    The Z-parity expectation of each counts mapping is fitted with a
    least-squares polynomial of ``degree`` in the noise factor and
    evaluated at 0.  The returned distribution is the one measured at the
    factor closest to 1 with its even- and odd-parity mass rescaled (each
    class keeping its shape) so its parity equals that value, clipped to
    ``[-1, 1]``. Repeated runs at the reference factor are pooled to estimate
    each class's shape. For a parity class with no observed reference shots,
    its shape comes from the pooled shots at the lowest factor that observed it.

    Args:
        factors: Noise scale factors, each ``>= 1``; pass the realized ones
            (see :func:`realized_fold_factor`).
        counts_per_factor: Counts measured at each factor.
        degree (default: 1): Degree of the fitted polynomial.
        clbits: Classical bit indices to include in the parity fit, with
            bit 0 on the right. The default includes every bit in the keys.

    Returns:
        Probabilities summing to 1, keyed by bitstring.

    Raises:
        ValueError: If ``degree`` is not a non-negative integer, the lengths
            differ, there are fewer than ``degree + 1`` (distinct) factors,
            a factor is not finite or is below 1, or a counts mapping fails
            the checks of :func:`_counts_to_expval_z`.
    """
    degree = validate_integral("degree", degree, non_negative=True)
    clbits = _validated_clbits(clbits)

    if len(factors) != len(counts_per_factor):
        raise ValueError("factors and counts_per_factor must have same length")
    if len(factors) < degree + 1:
        raise ValueError("not enough points for requested polynomial degree")

    xs = np.asarray(factors, dtype=float)
    if xs.ndim != 1:
        raise ValueError("factors must be a one-dimensional sequence")
    if not np.all(np.isfinite(xs)):
        raise ValueError("factors must be finite real numbers")
    if np.any(xs < 1.0):
        raise ValueError("factors must be >= 1.0")
    if degree > 0 and np.unique(xs).size < degree + 1:
        raise ValueError("factors must contain at least degree + 1 distinct values")

    ys = np.asarray(
        [
            _counts_to_expval_z(c, validate=True, clbits=clbits)
            for c in counts_per_factor
        ],
        dtype=float,
    )

    y0 = float(ys[0])
    if np.any(ys != y0):
        weights = _intercept_weights(xs, degree)
        terms = [float(weight) * float(value) for weight, value in zip(weights, ys)]
        try:
            y0 = fsum(terms)
        except OverflowError:
            # The terms can be finite even when their sum overflows. Clip
            # before converting the exact sum to the float used for parity.
            total = sum(map(Fraction, terms), Fraction())
            y0 = float(max(Fraction(-1), min(Fraction(1), total)))

    # Build a pseudo distribution from the least-noisy (factor closest to 1) counts,
    # then gently adjust parity mass to match y0.
    samples_by_scale: dict[float, list[Dict[str, int]]] = {}
    for factor, counts in zip(xs, counts_per_factor):
        samples_by_scale.setdefault(float(factor), []).append(counts)
    ordered_scales = sorted(samples_by_scale)
    base = _pooled_scale_counts(samples_by_scale[ordered_scales[0]])
    probs = dict.fromkeys(base, 0.0)
    target_even = max(0.0, min(1.0, (1.0 + y0) / 2.0))
    for parity, target in enumerate((target_even, 1.0 - target_even)):
        if target == 0:
            continue
        weights = {
            k: int(v) for k, v in base.items() if v > 0 and _parity(k, clbits) == parity
        }
        if not weights:
            # A synthetic outcome can change a fixed register bit. Recover this
            # class from the least noisy scale that actually sampled it.
            for factor in ordered_scales[1:]:
                weights = {
                    k: int(v)
                    for k, v in _pooled_scale_counts(samples_by_scale[factor]).items()
                    if v > 0 and _parity(k, clbits) == parity
                }
                if weights:
                    break
        mass = sum(weights.values())
        for key, count in weights.items():
            probs[key] = target * (count / mass)

    # renormalize against roundoff and degenerate polynomial outputs.
    s = sum(probs.values()) or 1.0
    probs = {k: float(v / s) for k, v in probs.items()}

    return probs
