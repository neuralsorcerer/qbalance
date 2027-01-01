# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from collections import Counter
from decimal import Decimal
from fractions import Fraction
from math import ceil, gcd, lcm, pi, prod
from numbers import Integral
from sys import maxsize
from typing import Any, Dict, Mapping, Sequence

import numpy as np
from qiskit.circuit.library import (
    HamiltonianGate,
    LinearFunction,
    PauliGate,
    PermutationGate,
    RVGate,
    StatePreparation,
    UnitaryGate,
)

from qbalance._decimal_values import _decimal_ratio, _parse_finite_decimal
from qbalance.errors import QBalanceError
from qbalance.execution.runner import (
    _complete_readout_counts,
    _register_separators,
    _with_separators,
)
from qbalance.utils import (
    _classical_store_operation,
    _is_identity_store,
    _is_inactive_control_flow,
    _is_operation,
    _is_scheduling_directive,
    _replace_control_flow_blocks,
    _schedule_instruction_duration,
    _statically_reachable_blocks,
    bit_index,
    executed_operation_count,
    finite_float_or_none,
    instruction_parts,
    is_terminal_measurement,
    shares_bit,
    validate_integral,
)

_NON_TERMINAL_MEASUREMENT_ERROR = (
    "Global folding supports circuits with measurements only when all "
    "measurements are terminal."
)

# These native inverse methods can regenerate a definition from gate parameters.
_REGENERATED_INVERSE_DEFINITIONS = (
    HamiltonianGate,
    LinearFunction,
    PauliGate,
    PermutationGate,
    RVGate,
    StatePreparation,
    UnitaryGate,
)


_FitScale = float | Fraction


def _replace_fold_blocks(operation: Any, blocks: Sequence[Any]) -> Any:
    """Keep control-flow names and labels when folding rebuilds a block."""
    from qiskit.circuit.controlflow import ControlFlowOp

    replacement = _replace_control_flow_blocks(operation, blocks)
    if isinstance(operation, ControlFlowOp):
        replacement.name = operation.name
        replacement.label = operation.label
    return replacement


def _drop_inactive_control_flow(circuit: Any) -> Any:
    """Remove instructions with no executable block before computing an inverse."""
    entries = []
    changed = False
    for entry in circuit.data:
        operation, _, _ = instruction_parts(entry)
        if _is_inactive_control_flow(operation):
            changed = True
            continue
        blocks = getattr(operation, "blocks", None)
        if blocks:
            live = [_drop_inactive_control_flow(block) for block in blocks]
            if any(new is not old for new, old in zip(live, blocks, strict=True)):
                entry = entry.replace(operation=_replace_fold_blocks(operation, live))
                changed = True
        entries.append(entry)
    if not changed:
        return circuit
    active = circuit.copy_empty_like()
    for entry in entries:
        active._append(entry)
    return active


def _split_terminal_suffix(
    circuit: Any,
) -> tuple[list[Any], Any, list[Any]]:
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

    from qiskit.circuit import Delay, Measure, Reset
    from qiskit.circuit.exceptions import CircuitError
    from qiskit.circuit.library import Initialize

    entries = list(_drop_inactive_control_flow(circuit).data)
    data = list(map(instruction_parts, entries))
    unitary = copy_empty_like()
    leading_indices: set[int] = set()
    unitary_indices: list[int] = []
    pending_delays: dict[Any, list[int]] = {}
    terminal = []
    measured_qubits: list[Any] = []
    touched_qubits: list[Any] = []
    for index, (inst, qargs, _) in enumerate(data):
        if _classical_store_operation(inst) is not None:
            terminal.append(entries[index])
            continue
        is_initialize = isinstance(inst, Initialize)
        if isinstance(inst, Reset) or is_initialize:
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
        directive = _is_scheduling_directive(inst)
        if not directive:
            touched_qubits.extend(qargs)
        if isinstance(inst, Measure):
            if not is_terminal_measurement(data, index):
                raise ValueError(_NON_TERMINAL_MEASUREMENT_ERROR)
            terminal.append(entries[index])
            measured_qubits.extend(qargs)
            continue
        if (
            directive
            and qargs
            and all(shares_bit((qubit,), measured_qubits) for qubit in qargs)
        ):
            terminal.append(entries[index])
            continue
        unitary_indices.append(index)
        if isinstance(inst, Delay) and qargs:
            pending_delays.setdefault(qargs[0], []).append(index)

    for index in unitary_indices:
        if index not in leading_indices:
            unitary._append(entries[index])
    leading = [entries[index] for index in sorted(leading_indices)]
    return leading, unitary, terminal


def _finite_scale_or_none(scale: Any) -> _FitScale | None:
    """Convert an unmasked real scale, preserving the precision used for folding."""
    if (
        isinstance(scale, np.ndarray)
        and scale.ndim == 0
        and scale.dtype.kind in "biufOSTU"
        and not np.ma.is_masked(scale)
    ):
        scale = scale.item()
    if isinstance(scale, (bool, np.bool_)):
        return None
    value = finite_float_or_none(scale)
    if value is None:
        return None
    if isinstance(scale, Integral):
        return int(scale)
    if value >= 1 and isinstance(scale, (str, bytes, bytearray)):
        # The float conversion checks the range. Use the original digits for
        # comparisons at the folding boundary and for distinguishing fit scales.
        text = scale if isinstance(scale, str) else scale.decode("ascii")
        return Fraction(*_decimal_ratio(_parse_finite_decimal(text)))
    if isinstance(scale, Decimal):
        # Keep comparisons and rounding exact for admitted scales without
        # materializing the denominator of a tiny, already invalid factor.
        return Fraction(*_decimal_ratio(scale)) if value >= 1 else value
    if isinstance(scale, Fraction):
        return scale
    if isinstance(scale, np.longdouble):
        return Fraction(*scale.as_integer_ratio())
    return value


def _validated_scale(scale: Any) -> _FitScale:
    """Validate a finite real scale >= 1 before narrowing its precision."""
    scale_f = _finite_scale_or_none(scale)
    if scale_f is None or scale_f < 1:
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
    k = ceil(_validated_scale(scale))
    if k % 2 == 0:
        k += 1
    return k


def _near_interpolation_weights(
    repeats: Mapping[_FitScale, int], extra_scales: int
) -> dict[_FitScale, Fraction]:
    """Per-observation weights with at most two scales beyond interpolation."""
    nodes = {factor: Fraction(factor) for factor in repeats}
    barycentric = {
        factor: 1
        / prod(
            (node - other for other in nodes.values() if other != node),
            start=Fraction(1),
        )
        for factor, node in nodes.items()
    }
    product_at_zero = prod((-node for node in nodes.values()), start=Fraction(1))

    correction = dict.fromkeys(nodes, Fraction())
    if extra_scales:
        # Subtract the projection onto the nullspace of the intercept
        # constraints to minimize the sum of squared observation weights.
        # This nullspace consists of the barycentric vector times a constant
        # (one extra scale) or a linear polynomial (two extra scales).
        # After factoring out that vector and the common product at zero,
        # the projection is a fit to 1/node with this multiplicity metric.
        metric = {
            factor: value**2 / repeats[factor] for factor, value in barycentric.items()
        }
        total = sum(metric.values(), Fraction())
        inverse_moment = sum(
            (weight / nodes[factor] for factor, weight in metric.items()), Fraction()
        )
        mean_inverse = inverse_moment / total
        correction = dict.fromkeys(nodes, mean_inverse)
        if extra_scales == 2:
            mean_node = (
                sum(
                    (weight * nodes[factor] for factor, weight in metric.items()),
                    Fraction(),
                )
                / total
            )
            second_moment = sum(
                (weight * nodes[factor] ** 2 for factor, weight in metric.items()),
                Fraction(),
            )
            # The product of each node and its reciprocal is exactly one.
            covariance = total - mean_node * inverse_moment
            variance = second_moment - total * mean_node**2
            slope = covariance / variance
            correction = {
                factor: mean_inverse + slope * (node - mean_node)
                for factor, node in nodes.items()
            }

    return {
        factor: product_at_zero
        * barycentric[factor]
        * (correction[factor] - 1 / node)
        / repeats[factor]
        for factor, node in nodes.items()
    }


def _orthogonal_values(
    points: Sequence[int], measure: Sequence[int], degree: int
) -> tuple[list[int], list[int], int]:
    """Return the last two polynomial value vectors and the previous squared norm.

    The measure covers the sampled points. A trailing evaluation point joins
    the recurrence without contributing to its inner products.
    """
    coordinate_measure = [point * mass for point, mass in zip(points, measure)]
    previous = [0] * len(points)
    values = [1] * len(points)
    previous_norm = 1

    for _ in range(degree):
        squares = [value**2 for value in values]
        norm = sum(mass * square for mass, square in zip(measure, squares))
        center = Fraction(
            sum(mass * square for mass, square in zip(coordinate_measure, squares)),
            norm,
        )
        projection = Fraction(
            sum(
                mass * value * prior
                for mass, value, prior in zip(coordinate_measure, values, previous)
            ),
            previous_norm,
        )
        # Multiplying by x only requires removing its projections onto the
        # current and previous polynomials. Clear their denominators and
        # remove the vector's common factor to keep its integers small.
        denominator = lcm(center.denominator, projection.denominator)
        current_coefficient = center.numerator * (denominator // center.denominator)
        previous_coefficient = projection.numerator * (
            denominator // projection.denominator
        )
        next_values = [
            (point * denominator - current_coefficient) * value
            - previous_coefficient * prior
            for point, value, prior in zip(points, values, previous)
        ]
        common_factor = gcd(*next_values)
        previous, values = values, [value // common_factor for value in next_values]
        previous_norm = norm
    return previous, values, previous_norm


def _centered_intercept_weights(
    points: Sequence[int], origin: int, counts: Sequence[int], degree: int
) -> list[Fraction]:
    """Evaluate the least-squares kernel at physical zero on a centered grid."""
    previous, values, previous_norm = _orthogonal_values(
        [*points, -origin], counts, degree
    )
    norm = sum(count * value**2 for count, value in zip(counts, values))
    cross = sum(
        point * count * value * prior
        for point, count, value, prior in zip(points, counts, values, previous)
    )

    # In the Christoffel–Darboux formula the final recurrence's center
    # cancels. The last two polynomials evaluated at zero suffice.
    at_zero = values[-1]
    previous_at_zero = previous[-1]
    return [
        Fraction(
            (point + origin) * previous_norm * value * at_zero
            + cross * (value * previous_at_zero - prior * at_zero),
            (point + origin) * previous_norm * norm,
        )
        for point, value, prior in zip(points, values, previous)
    ]


def _intercept_weights(factors: Sequence[_FitScale], degree: int) -> list[Fraction]:
    """Weights mapping measured values to the fitted polynomial at zero."""
    if degree == 0:
        return [Fraction(1, len(factors))] * len(factors)

    repeats = Counter(factors)
    extra_scales = len(repeats) - degree - 1
    if extra_scales <= 2:
        weights_by_scale = _near_interpolation_weights(repeats, extra_scales)
        return [weights_by_scale[factor] for factor in factors]

    exact_scales = [Fraction(factor) for factor in repeats]
    scale_denominator = lcm(*(scale.denominator for scale in exact_scales))
    scales = [
        scale.numerator * (scale_denominator // scale.denominator)
        for scale in exact_scales
    ]
    # A common change of units leaves the intercept at zero unchanged.
    common_scale = gcd(*scales)
    if common_scale > 1:
        scales = [scale // common_scale for scale in scales]
    origin = min(scales)
    points = [scale - origin for scale in scales]
    counts = list(repeats.values())

    if origin.bit_length() > 2 * max(points).bit_length():
        # When the offset dominates the span, keep it in the single
        # evaluation at zero so the weighted inner products stay small.
        weights = _centered_intercept_weights(points, origin, counts, degree)
    else:
        # For any f of degree at most d, (f(x) - f(0)) / x has degree below d.
        # Orthogonality under m_i * x_i makes the normalized values reproduce
        # f(0) while lying in the fitted polynomial space.
        measure = [scale * count for scale, count in zip(scales, counts)]
        _, values, _ = _orthogonal_values(points, measure, degree)
        normalizer = sum(count * value for count, value in zip(counts, values))
        weights = [Fraction(value, normalizer) for value in values]

    weights_by_scale = dict(zip(repeats, weights))
    return [weights_by_scale[factor] for factor in factors]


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
            for ``degree``, or if the shot multiplier exceeds floating-point range.
    """
    realized = [realized_fold_factor(f) for f in factors]
    degree = validate_integral("degree", degree, non_negative=True)
    if len(set(realized)) < degree + 1:
        raise ValueError("not enough distinct realized factors for the degree")
    intercept_weights = _intercept_weights(realized, degree)
    unfolded_weight = sum(
        w for factor, w in zip(realized, intercept_weights) if factor == 1
    )
    folded_weights = [
        w for factor, w in zip(realized, intercept_weights) if factor != 1
    ]
    try:
        variance = unfolded_weight**2 + sum(w**2 for w in folded_weights)
        return float((1 + len(folded_weights)) * variance)
    except OverflowError as exc:
        raise ValueError("ZNE sampling overhead exceeds the numerical range") from exc


def _inverse_fold_operation(operation: Any) -> Any:
    """Invert a gate and keep its stored implementation when Qiskit regenerates it."""
    from qiskit.circuit import Gate

    kind = type(operation)
    if kind is LinearFunction and LinearFunction.inverse is Gate.inverse:
        # Older Qiskit uses Gate.inverse, which rejects the array parameters.
        from qiskit.synthesis.linear import calc_inverse_matrix

        inverse = LinearFunction(calc_inverse_matrix(operation.linear))
    else:
        inverse = operation.inverse()
    if kind in _REGENERATED_INVERSE_DEFINITIONS and operation._definition is not None:
        inverse.definition = _inverse_fold_segment(operation._definition)
    return inverse


def _inverse_target_alias(operation: Any, qubits: tuple[int, ...], target: Any) -> Any:
    """Invert a target alias while keeping a compatible physical registration."""
    name = operation.name
    if name not in target.operation_names:
        return None

    from qiskit.circuit import Gate

    from qbalance.transpile._target_operations import (
        _is_fixed_array_gate,
        make_target_alias_gate,
        target_alias_name_is_safe,
        target_alias_source,
    )
    from qbalance.transpile.noise_aware_layout import _gate_registration_supported

    registered = target.operation_from_name(name)
    fixed_array = _is_fixed_array_gate(registered)
    source = (
        operation if fixed_array else target_alias_source(operation, name, registered)
    )
    if source is None or not _gate_registration_supported(target, name, source, qubits):
        return None
    inverse = _inverse_fold_operation(source)
    if not isinstance(inverse, Gate):
        return inverse
    label = operation.label if operation.label is not None else source.label
    if label is not None:
        inverse = inverse.to_mutable()
        inverse.label = label
    # Prefer the same physical pulse when it can implement U†. A canonical
    # gate with the same matrix can have different timing or bound noise.
    if fixed_array:
        if _gate_registration_supported(target, name, inverse, qubits):
            return operation
        if _gate_registration_supported(target, inverse.name, inverse, qubits):
            return inverse
        for candidate in sorted(target.operation_names - {name, inverse.name}):
            if _is_fixed_array_gate(target.operation_from_name(candidate)) and (
                _gate_registration_supported(target, candidate, inverse, qubits)
            ):
                renamed = inverse.copy(candidate)
                if renamed.name == candidate:
                    return renamed
        return inverse
    if target_alias_name_is_safe(name, inverse) and _gate_registration_supported(
        target, name, inverse, qubits
    ):
        return make_target_alias_gate(name, inverse)
    return inverse


def _inverse_fold_segment(
    circuit: Any, target: Any = None, physical: tuple[int, ...] | None = None
) -> Any:
    """Invert a folding segment, preserving statically determined control flow."""
    copy_empty_like = getattr(circuit, "copy_empty_like", None)
    if not callable(copy_empty_like):
        return circuit.inverse()

    from qiskit.circuit import BoxOp, ForLoopOp, Gate, IfElseOp, SwitchCaseOp

    data = [instruction_parts(entry) for entry in circuit.data]
    control_flow = (BoxOp, ForLoopOp, IfElseOp, SwitchCaseOp)
    named_inverses: dict[int, Any] = {}
    if target is not None:
        from qbalance.transpile._target_operations import _is_fixed_array_gate

        if physical is None:
            physical = tuple(range(circuit.num_qubits))
        for index, (operation, qubits, _) in enumerate(data):
            if type(operation) is not Gate and not _is_fixed_array_gate(operation):
                continue
            physical_qubits = tuple(physical[bit_index(circuit, bit)] for bit in qubits)
            inverse_operation = _inverse_target_alias(
                operation, physical_qubits, target
            )
            if inverse_operation is not None:
                named_inverses[index] = inverse_operation
    # Copy the existing scope when Qiskit's inverse would discard captures,
    # declarations, or metadata from the block.
    if not (
        getattr(circuit, "metadata", None)
        or getattr(circuit, "num_vars", 0)
        or getattr(circuit, "num_stretches", 0)
        or named_inverses
        or any(
            isinstance(operation, control_flow)
            or type(operation) in _REGENERATED_INVERSE_DEFINITIONS
            or (isinstance(operation, Gate) and operation.label is not None)
            or _is_identity_store(operation)
            for operation, _, _ in data
        )
    ):
        return circuit.inverse()

    inverse = copy_empty_like()
    inverse.global_phase = -circuit.global_phase
    for index in range(len(data) - 1, -1, -1):
        operation, qubits, clbits = data[index]
        if isinstance(operation, control_flow):
            body_physical = (
                tuple(physical[bit_index(circuit, bit)] for bit in qubits)
                if physical is not None
                else None
            )
            if isinstance(operation, ForLoopOp):
                indices, parameter, body = operation.params
                if not indices:
                    continue
                # Iterations can apply different unitaries through a loop
                # parameter. U† reverses both the iterations and each body.
                inverse_operation = ForLoopOp(
                    indices[::-1],
                    parameter,
                    _inverse_fold_segment(body, target, body_physical),
                    label=operation.label,
                )
                inverse_operation.name = operation.name
            elif isinstance(operation, BoxOp):
                reversed_body = _inverse_fold_segment(
                    operation.body, target, body_physical
                )
                inverse_operation = _replace_fold_blocks(operation, (reversed_body,))
            else:
                reachable, known = _statically_reachable_blocks(operation)
                if not known or len(reachable) != 1:
                    inverse_operation = operation.inverse()
                else:
                    active = reachable[0]
                    reversed_body = _inverse_fold_segment(active, target, body_physical)
                    inverse_operation = _replace_fold_blocks(
                        operation,
                        [
                            reversed_body if block is active else block
                            for block in operation.blocks
                        ],
                    )
        elif _is_identity_store(operation):
            inverse_operation = operation
        elif index in named_inverses:
            inverse_operation = named_inverses[index]
        else:
            inverse_operation = _inverse_fold_operation(operation)
            if (
                isinstance(operation, Gate)
                and operation.label is not None
                and isinstance(inverse_operation, Gate)
                and inverse_operation.name == operation.name
                and inverse_operation.label is None
            ):
                # Standard gates can drop the label on inversion. The same
                # native gate still needs its explicitly labelled noise channel.
                inverse_operation = inverse_operation.to_mutable()
                inverse_operation.label = operation.label
        inverse.append(inverse_operation, qubits, clbits)
    return inverse


def _is_foldable_instruction(operation: Any, qubits: tuple[Any, ...]) -> bool:
    """Whether repeating an instruction can scale gate or idle noise."""
    from qiskit.circuit import Delay

    if not qubits:
        return False
    if isinstance(operation, Delay):
        duration, _ = _schedule_instruction_duration(operation, round_delay_ticks=False)
        return bool(duration != 0)
    return _is_operation(operation)


def fold_global(circuit: Any, scale: float) -> Any:
    """Globally fold ``circuit`` to scale its noise by an odd integer factor.

    Args:
        circuit: QuantumCircuit to fold. Every measurement must be terminal.
            Resets and native initializations must precede gates on their
            qubits. Delays before a leading preparation run once. Reversible
            boxes, static loops, and statically selected branches are inverted
            within their original control-flow structure.
        scale: Requested noise scale factor, ``>= 1.0``; it is rounded up to the
            odd factor reported by :func:`realized_fold_factor`.

    Returns:
        ``circuit`` itself when the realized factor is 1, otherwise the folded
        circuit ``U (U^dagger U)^r`` between state preparation and the
        terminal measurements and classical stores. Inverse gates that keep
        the original gate name also retain its explicit noise label.

    Raises:
        ValueError: If ``scale`` is invalid, a measurement is not terminal,
            a factor above 1 has no quantum operation or idle time to fold,
            or the output instruction count exceeds Python's sequence limit.
        CircuitError: If the part to fold cannot be inverted (a reset after
            other operations on its qubit, say).
    """
    return _fold_global(circuit, scale)


def _fold_global(circuit: Any, scale: float, *, target: Any = None) -> Any:
    k = realized_fold_factor(scale)
    if k == 1:
        return circuit

    leading_preparation, base, terminal_suffix = _split_terminal_suffix(circuit)
    copy_empty_like = getattr(base, "copy_empty_like", None)
    if callable(copy_empty_like) and not executed_operation_count(
        base, _is_foldable_instruction
    ):
        raise ValueError("Global folding found no foldable quantum operations.")
    inv = _inverse_fold_segment(base, target)
    if callable(copy_empty_like):
        pairs = (k - 1) // 2
        output_size = (
            (pairs + 1) * len(base.data)
            + pairs * len(inv.data)
            + len(leading_preparation)
            + len(terminal_suffix)
        )
        if output_size > maxsize:
            raise ValueError("Folded circuit instruction count exceeds Python's limit.")
        # Build on one set of classical declarations. Composing circuit
        # copies would try to declare the same standalone variable again.
        # The copy has U's global phase; each U† U pair adds zero phase.
        out = copy_empty_like()
        # Entries and their wires already belong to the copied circuit's
        # scope. Keep their packed operation types, including custom gates
        # whose Python names coincide with Qiskit instructions.
        for entry in leading_preparation:
            out._append(entry)
        for index in range(k):
            segment = inv if index % 2 else base
            for entry in segment.data:
                out._append(entry)
    else:
        out = base.copy()
        for _ in range((k - 1) // 2):
            out = out.compose(inv).compose(base)

    for entry in terminal_suffix:
        out._append(entry)

    out.name = f"{getattr(circuit, 'name', 'circuit')}_fold{k}"
    return out


def _rebase_rx_rotations(circuit: Any, target: Any, names: list[str]) -> Any:
    """Keep exact RX registrations and replace unsupported π inverses."""
    from qiskit.circuit.library import RXGate

    from qbalance.transpile.suppression import _native_pulse

    def rewrite(block: Any, physical: tuple[int, ...]) -> Any:
        instructions = []
        phase = 0.0
        changed = False
        for entry in block.data:
            operation, qargs, _ = instruction_parts(entry)
            qubits = tuple(physical[bit_index(block, bit)] for bit in qargs)
            if isinstance(operation, RXGate):
                native = _native_pulse(target, operation, qubits, names)
                if native is None and operation.params[0] in (pi, -pi):
                    reversed_rotation = operation.inverse()
                    reversed_rotation.label = operation.label
                    native = _native_pulse(target, reversed_rotation, qubits, names)
                    # RX(π) and RX(-π) differ by a phase of π. One native
                    # rotation preserves the folded segment's operation count.
                    if native is not None:
                        phase += pi
                if native is not None and native is not operation:
                    entry = entry.replace(operation=native)
                    changed = True
            blocks = getattr(operation, "blocks", None)
            if blocks:
                children = [rewrite(child, qubits) for child in blocks]
                if any(
                    new is not old for new, old in zip(children, blocks, strict=True)
                ):
                    entry = entry.replace(
                        operation=_replace_fold_blocks(operation, children)
                    )
                    changed = True
            instructions.append(entry)
        if not changed:
            return block
        rebased = block.copy_empty_like()
        rebased.global_phase += phase
        for entry in instructions:
            rebased.append(entry)
        return rebased

    return rewrite(circuit, tuple(range(circuit.num_qubits)))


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

    A concrete target also verifies each folded gate's physical wires and
    parameters. Returns the circuit unchanged when no concrete target is known.
    """
    try:
        from qiskit.providers import BackendV2
        from qiskit.transpiler import PassManager, Target
        from qiskit.transpiler.preset_passmanagers import (
            generate_preset_pass_manager,
            generate_translation_passmanager,
            generate_unroll_3q,
        )
    except Exception:  # pragma: no cover - qiskit always provides these
        return circuit

    target = getattr(backend, "target", None)
    num_qubits = getattr(circuit, "num_qubits", None)
    if (
        not isinstance(target, Target)
        or not target.operation_names
        or not isinstance(num_qubits, int)
    ):
        return circuit

    from qbalance.transpile._dd_padding import prepare_global_target_durations
    from qbalance.transpile._synthesis_switch import preserve_synthesis_switch_labels
    from qbalance.transpile.noise_aware_layout import _registered_gate_names
    from qbalance.transpile.suppression import (
        _first_unsupported_gate,
        _target_alias_passes,
    )

    aliases = _registered_gate_names(target)
    rx_names = aliases.get("rx", [])
    has_rx_alias = any(name != "rx" for name in rx_names)
    unsupported = _first_unsupported_gate(circuit, target, aliases)
    if rx_names and (unsupported is not None or has_rx_alias):
        circuit = _rebase_rx_rotations(circuit, target, rx_names)
        unsupported = _first_unsupported_gate(circuit, target, aliases)
    if unsupported is None:
        return circuit

    try:
        rename, restore = _target_alias_passes(target)
        if rename:
            # If naming alone makes every gate executable, avoid redundant
            # synthesis. Older Qiskit versions lose the parent wire mapping
            # when translating already-native gates inside control flow.
            named = PassManager([*rename, *restore]).run(circuit)
            if _first_unsupported_gate(named, target, aliases) is None:
                return named
        if isinstance(backend, BackendV2) and num_qubits == backend.num_qubits:
            prepare_global_target_durations(target)
            pass_manager = generate_preset_pass_manager(
                optimization_level=0,
                backend=backend,
                initial_layout=list(range(num_qubits)),
            )
            if rename:
                before_translation = PassManager(rename)
                if pass_manager.pre_translation is not None:
                    before_translation += pass_manager.pre_translation
                pass_manager.pre_translation = before_translation
                after_scheduling = pass_manager.post_scheduling or PassManager()
                after_scheduling.append(restore)
                pass_manager.post_scheduling = after_scheduling
        else:
            # Targets without a fixed width need an explicit basis for
            # high-level synthesis, even when they list their native gates.
            basis = sorted(target.operation_names)
            pass_manager = PassManager(rename)
            pass_manager += generate_unroll_3q(target=target, basis_gates=basis)
            pass_manager += generate_translation_passmanager(
                target=target, basis_gates=basis
            )
            if restore:
                pass_manager.append(restore)
        preserve_synthesis_switch_labels(pass_manager)
        rebased = pass_manager.run(circuit)
    except Exception as exc:
        name, qubits = unsupported
        raise QBalanceError(
            f"Could not rebase folded circuit using unsupported {name!r} on {qubits}: {exc}"
        ) from exc
    if has_rx_alias:
        rebased = _rebase_rx_rotations(rebased, target, rx_names)
    unsupported = _first_unsupported_gate(rebased, target, aliases)
    if unsupported is not None:
        name, qubits = unsupported
        raise QBalanceError(f"Folded circuit uses unsupported {name!r} on {qubits}")
    return rebased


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
        QBalanceError: If the folded circuit cannot run on the backend target.
    """
    from qiskit.transpiler import Target

    target = getattr(backend, "target", None)
    folded = _fold_global(
        circuit, scale, target=target if isinstance(target, Target) else None
    )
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


def _validated_bitstring_width(bitstr: str, width: int | None) -> int:
    if not isinstance(bitstr, str) or not bitstr:
        raise ValueError("counts keys must be non-empty bitstrings")
    if not any(char in {"0", "1"} for char in bitstr):
        raise ValueError("counts keys must contain at least one binary digit")
    if any(char not in {"0", "1", " "} for char in bitstr):
        raise ValueError("counts keys must contain only binary digits and spaces")
    key_width = len(bitstr) - bitstr.count(" ")
    if width is not None and key_width != width:
        raise ValueError("counts keys must all have the same memory width")
    return key_width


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


def _parity_counts(
    counts: Mapping[str, int],
    *,
    validate: bool,
    clbits: Sequence[int] | None,
    width: int | None = None,
) -> tuple[int, int, int | None]:
    """Count even and odd shots and retain the validated memory width."""
    if validate and (not isinstance(counts, Mapping) or not counts):
        raise ValueError("counts entries must be non-empty mappings")

    totals = [0, 0]
    for bitstr, c in counts.items():
        if validate:
            try:
                count = validate_integral("counts value", c, non_negative=True)
            except ValueError as exc:
                raise ValueError("counts values must be non-negative integers") from exc
            width = _validated_bitstring_width(bitstr, width)
        else:
            count = int(c)

        totals[_parity(bitstr, clbits)] += count

    even, odd = totals
    if validate and even + odd <= 0:
        raise ValueError("each counts entry must contain at least one shot")
    return even, odd, width


def _counts_to_expval_z(
    counts: Mapping[str, int],
    *,
    validate: bool = False,
    clbits: Sequence[int] | None = None,
) -> float:
    """Return the Z-parity expectation, with optional count and key validation."""
    even, odd, _ = _parity_counts(counts, validate=validate, clbits=clbits)
    return (even - odd) / ((even + odd) or 1)


def _parity_weight(weight: Any) -> int | float | Fraction | None:
    """Read a finite weight without narrowing supported high-precision scalars."""
    if (
        isinstance(weight, np.ndarray)
        and weight.ndim == 0
        and not np.ma.is_masked(weight)
    ):
        scalar = weight[()]
        if isinstance(scalar, (Integral, Decimal, Fraction, np.longdouble)):
            weight = scalar
    if isinstance(weight, Integral) and not isinstance(weight, np.timedelta64):
        return int(weight)
    if isinstance(weight, Fraction):
        return weight
    if isinstance(weight, np.longdouble):
        return Fraction(*weight.as_integer_ratio()) if np.isfinite(weight) else None
    value = finite_float_or_none(weight)
    # Going through float first keeps the existing representable magnitude
    # range for Decimal and avoids materializing enormous decimal exponents.
    if isinstance(weight, Decimal):
        if value:
            return Fraction(*_decimal_ratio(weight))
        if value == 0.0 and not weight.is_zero():
            raise ValueError("A nonzero Decimal weight is too small to represent")
    return value


def parity_expectation_value(
    distribution: Mapping[str, float], *, clbits: Sequence[int] | None = None
) -> float:
    """Return the Z-parity expectation of a counts or probability mapping.

    The value is ``<Z x ... x Z>`` over every measured bit: the weight of
    even-parity bitstrings minus that of odd-parity ones, normalized by the
    total weight.  It is the observable ZNE extrapolates, so it is also what
    uncut, mitigated and cut executions report for comparison.

    Weights are combined exactly before rounding the expectation. Decimal
    weights keep their supplied precision within the supported floating-point
    magnitude range.

    Args:
        distribution: Counts or (quasi-)probabilities keyed by Qiskit bitstrings.
        clbits: Classical bit indices to include, with bit 0 on the right.
            The default includes every bit in the keys.

    Returns:
        The parity expectation in ``[-1, 1]`` for a probability distribution.

    Raises:
        ValueError: If the mapping carries no positive total weight, a key is
            malformed, keys have different widths, or a selected bit does not
            fit the keys. Also raised for a non-mapping input, a non-finite
            weight, a nonzero Decimal weight that rounds to zero, or an
            expectation outside floating-point range.
    """
    clbits = _validated_clbits(clbits)
    if not isinstance(distribution, Mapping):
        raise ValueError("distribution must be a mapping of bitstrings to weights")
    distribution = _complete_readout_counts(distribution)
    masses: tuple[dict[int, int], dict[int, int]] = ({}, {})
    width = None
    for bitstr, weight in distribution.items():
        value = _parity_weight(weight)
        if value is None:
            raise ValueError("distribution weights must be finite real numbers")
        width = _validated_bitstring_width(bitstr, width)
        group = masses[_parity(bitstr, clbits)]
        numerator, denominator = value.as_integer_ratio()
        group[denominator] = group.get(denominator, 0) + numerator

    # The common denominator cancels from the expectation. Comparing the
    # integer masses also avoids rounding each parity class before division.
    scale = lcm(*masses[0], *masses[1])
    even, odd = (
        sum(mass * (scale // denominator) for denominator, mass in group.items())
        for group in masses
    )
    total = even + odd
    if total <= 0:
        raise ValueError("distribution must carry a positive total weight")
    try:
        return (even - odd) / total
    except OverflowError as exc:
        raise ValueError("parity expectation exceeds floating-point range") from exc


def _pooled_scale_counts(samples: Sequence[Mapping[str, int]]) -> Mapping[str, int]:
    """Combine the shots at one scale by their classical memory bits."""
    pooled: dict[str, int] = {}
    for counts in samples:
        for outcome, count in counts.items():
            bits = outcome.replace(" ", "")
            pooled[bits] = pooled.get(bits, 0) + int(count)
    return pooled


def _extrapolated_parity_masses(
    factors: Sequence[_FitScale],
    counts_per_factor: Sequence[Mapping[str, int]],
    degree: int,
    clbits: Sequence[int] | None,
) -> tuple[Fraction, Fraction]:
    odd_rates = []
    width = None
    for counts in counts_per_factor:
        even, odd, width = _parity_counts(
            counts, validate=True, clbits=clbits, width=width
        )
        odd_rates.append(Fraction(odd, even + odd))

    # Fitting a class frequency is equivalent to fitting its parity. Keeping
    # the counts exact until both masses are computed preserves rare outcomes
    # even when the parity rounds to +1 or -1.
    if all(rate == odd_rates[0] for rate in odd_rates):
        odd_mass = odd_rates[0]
    else:
        weights = _intercept_weights(factors, degree)
        odd_mass = sum(
            (weight * rate for weight, rate in zip(weights, odd_rates)), Fraction()
        )
    odd_mass = max(Fraction(0), min(Fraction(1), odd_mass))
    return 1 - odd_mass, odd_mass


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
        Probabilities rounded from the fitted unit-mass distribution, using
        the first count format at the factor closest to 1.

    Raises:
        ValueError: If ``degree`` is not a non-negative integer, the lengths
            differ, there are fewer than ``degree + 1`` (distinct) factors,
            a factor is not finite or is below 1, or a counts mapping has an
            invalid bitstring or count or contains no shots. Outcomes across
            all factors must have the same classical memory width.
    """
    degree = validate_integral("degree", degree, non_negative=True)
    clbits = _validated_clbits(clbits)

    if isinstance(factors, np.ndarray) and factors.ndim != 1:
        raise ValueError("factors must be a one-dimensional sequence")
    if len(factors) != len(counts_per_factor):
        raise ValueError("factors and counts_per_factor must have same length")
    if len(factors) < degree + 1:
        raise ValueError("not enough points for requested polynomial degree")

    scales: list[_FitScale] = []
    for requested_factor in factors:
        scale = _finite_scale_or_none(requested_factor)
        if scale is None:
            raise ValueError("factors must be finite real numbers")
        if scale < 1:
            raise ValueError("factors must be >= 1.0")
        scales.append(scale)
    if degree > 0 and len(set(scales)) < degree + 1:
        raise ValueError("factors must contain at least degree + 1 distinct values")

    readouts = [_complete_readout_counts(counts) for counts in counts_per_factor]
    parity_masses = _extrapolated_parity_masses(scales, readouts, degree, clbits)

    # Build a pseudo distribution from the least-noisy (factor closest to 1) counts,
    # then adjust its parity masses to their fitted values.
    samples_by_scale: dict[_FitScale, list[Mapping[str, int]]] = {}
    for factor, counts in zip(scales, readouts):
        samples_by_scale.setdefault(factor, []).append(counts)
    ordered_scales = sorted(samples_by_scale)
    base_samples = samples_by_scale[ordered_scales[0]]
    template = _register_separators(base_samples[0])
    base = _pooled_scale_counts(base_samples)
    probs = dict.fromkeys(base, 0.0)
    for parity, target in enumerate(parity_masses):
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
            probs[key] = float(target * Fraction(count, mass))

    # The fitted masses and within-class shares already normalize exactly.
    # Renormalizing the rounded probabilities would round each outcome twice.
    return {_with_separators(key, template): value for key, value in probs.items()}
