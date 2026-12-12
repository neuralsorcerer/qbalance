# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Callable, Iterable, Iterator, Mapping
from inspect import unwrap
from math import atan2, copysign, cos, isfinite, pi, remainder, sin, tau, ulp
from typing import Any

from qiskit import QuantumCircuit
from qiskit.circuit import ControlFlowOp, Gate
from qiskit.circuit.library import RXGate, UGate, XGate
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.dagcircuit import DAGCircuit
from qiskit.synthesis import OneQubitEulerDecomposer
from qiskit.transpiler import PassManager, Target, TransformationPass
from qiskit.transpiler.exceptions import TranspilerError

from qbalance.transpile._target_operations import (
    _unsupported_target_gate_error,
    make_target_alias_gate,
    target_alias_name_is_safe,
)
from qbalance.transpile.noise_aware_layout import (
    _gate_registration_supported,
    _registered_gate_names,
    _target_gate_alias,
)
from qbalance.transpile.suppression import _fixed_rx_x_pulses, _native_pulse
from qbalance.utils import _replace_control_flow_blocks, finite_float_or_none

_SYNTHESIZED_CANONICAL_RX = "qbalance_synthesized_canonical_rx"
_X_RX_ANGLES = (pi, -pi, pi / 2, -pi / 2)


def _is_finite_fixed_rx(operation: Any) -> bool:
    return (
        isinstance(operation, RXGate)
        and operation.base_class is RXGate
        and not operation.is_parameterized()
        and len(operation.params) == 1
        and finite_float_or_none(operation.params[0]) is not None
    )


def _canonical_fixed_rx_angle(target: Any) -> float | None:
    if not isinstance(target, Target) or "rx" not in target.operation_names:
        return None
    registered = target.operation_from_name("rx")
    if not _is_finite_fixed_rx(registered):
        return None
    return finite_float_or_none(registered.params[0])


def has_canonical_rx_for_x(target: Any) -> bool:
    """Whether the canonical registration has a fixed angle that can realize X."""
    return _canonical_fixed_rx_angle(target) in _X_RX_ANGLES


def has_canonical_u_for_rx(target: Any) -> bool:
    """Whether a fixed canonical RX target also registers a native U gate."""
    if _canonical_fixed_rx_angle(target) is None or "u" not in target.operation_names:
        return False
    registered = target.operation_from_name("u")
    return isinstance(registered, UGate) and registered.base_class is UGate


def _canonical_u_parameters(target: Any) -> tuple[float | None, ...]:
    if not isinstance(target, Target) or "u" not in target.operation_names:
        return ()
    registered = target.operation_from_name("u")
    if not isinstance(registered, UGate) or registered.base_class is not UGate:
        return ()
    return tuple(finite_float_or_none(param) for param in registered.params)


def has_fixed_nonnegative_u_phases(target: Any) -> bool:
    """Whether a native canonical U registers a fixed nonnegative phase."""
    return any(
        phase is not None and 0 <= phase <= tau
        for phase in _canonical_u_parameters(target)[1:]
    )


def contains_native_constrained_u(circuit: Any, target: Any) -> bool:
    """Whether a source U is accepted by a fixed or angle-bounded registration."""
    if not isinstance(circuit, QuantumCircuit):
        return False
    fixed = any(param is not None for param in _canonical_u_parameters(target))
    bounded_only = not fixed and _has_bounded_native_u(target)
    if not fixed and not bounded_only:
        return False

    blocks = [circuit]
    while blocks:
        for entry in blocks.pop().data:
            operation = entry.operation
            if isinstance(operation, ControlFlowOp):
                blocks.extend(operation.blocks)
            elif isinstance(operation, UGate) and operation.base_class is UGate:
                if bounded_only:
                    if operation.is_parameterized():
                        continue
                    angles = tuple(
                        finite_float_or_none(param) for param in operation.params
                    )
                    if any(
                        angle is None for angle in angles
                    ) or not target.supported_angle_bound("u", angles):
                        continue
                # The final target check verifies the selected physical wire.
                if _gate_registration_supported(target, "u", operation, None):
                    return True
    return False


def contains_native_fixed_rx(circuit: Any, target: Any) -> bool:
    """Whether the source already uses the target's canonical fixed RX pulse."""
    if (
        not isinstance(circuit, QuantumCircuit)
        or _canonical_fixed_rx_angle(target) is None
    ):
        return False

    blocks = [circuit]
    while blocks:
        for entry in blocks.pop().data:
            operation = entry.operation
            if isinstance(operation, ControlFlowOp):
                blocks.extend(operation.blocks)
            elif _is_finite_fixed_rx(operation) and _gate_registration_supported(
                target, "rx", operation, None
            ):
                # Placement is not yet known. Any exact canonical support
                # gives the later layout and translator a viable pulse.
                return True
    return False


def _rewrite_pulses(
    dag: Any,
    physical: tuple[int, ...],
    replacement: Callable[[Any, tuple[int, ...], bool], Any | None],
    *,
    in_block: bool = False,
) -> bool:
    changed = False
    for node in dag.op_nodes():
        operation = node.op
        qargs = tuple(physical[dag.find_bit(bit).index] for bit in node.qargs)
        if isinstance(operation, ControlFlowOp):
            blocks = []
            for block in operation.blocks:
                child = circuit_to_dag(block)
                blocks.append(
                    dag_to_circuit(child)
                    if _rewrite_pulses(child, qargs, replacement, in_block=True)
                    else block
                )
            if any(
                old is not new
                for old, new in zip(operation.blocks, blocks, strict=True)
            ):
                dag.substitute_node(
                    node, _replace_control_flow_blocks(operation, blocks), inplace=True
                )
                changed = True
        else:
            implementation = replacement(operation, qargs, in_block)
            if implementation is not None:
                dag.substitute_node_with_dag(node, implementation)
                changed = True
    return changed


class SynthesizeXUsingTargetRX(TransformationPass):
    """Prepare exact RX pulses for logical X on placed circuits."""

    def __init__(
        self,
        target: Any,
        x_names: list[str],
        rx_names: list[str],
        *,
        allow_canonical: bool = False,
    ):
        super().__init__()
        self._target = target
        self._x_names = x_names
        fixed_angle = _canonical_fixed_rx_angle(target) if allow_canonical else None
        self._fixed_positive_full = fixed_angle == pi
        self._rx_names = [
            name for name in rx_names if name != "rx" or fixed_angle in _X_RX_ANGLES
        ]
        self._has_canonical_rx = "rx" in rx_names
        self._canonical = RXGate(pi)

    def _replacement(
        self,
        operation: Any,
        qargs: tuple[int, ...],
        in_block: bool,
        *,
        allow_flat_full: bool = False,
    ) -> Any | None:
        if not isinstance(operation, XGate) or operation.base_class is not XGate:
            return None
        if _native_pulse(self._target, operation, qargs, self._x_names) is not None:
            return None
        if (
            self._has_canonical_rx
            and not (self._fixed_positive_full and (in_block or allow_flat_full))
            and _gate_registration_supported(self._target, "rx", self._canonical, qargs)
        ):
            # Qiskit's normal translator already has an exact canonical RX(π).
            return None
        implementation = _fixed_rx_x_pulses(
            self._target, operation, qargs, self._rx_names
        )
        if implementation is None:
            return None
        pulses, phase = implementation
        if any(pulse.name == "rx" for pulse in pulses):
            self.property_set[_SYNTHESIZED_CANONICAL_RX] = True
        sequence = QuantumCircuit(1, global_phase=phase)
        for pulse in pulses:
            sequence.append(pulse, [0])
        return circuit_to_dag(sequence)

    def run(self, dag: Any) -> Any:
        physical = tuple(range(dag.num_qubits()))
        self.property_set[_SYNTHESIZED_CANONICAL_RX] = False
        _rewrite_pulses(dag, physical, self._replacement)
        if self._fixed_positive_full and self.property_set[_SYNTHESIZED_CANONICAL_RX]:
            # Complete the remaining flat X gates so a native nested pulse
            # does not need to go through Qiskit's local-wire translator.
            _rewrite_pulses(
                dag,
                physical,
                lambda operation, qargs, in_block: self._replacement(
                    operation, qargs, in_block, allow_flat_full=True
                ),
            )
        return dag


class RepairUnsupportedFullRX(TransformationPass):
    """Replace unsupported RX(±π) with exact fixed canonical RX pulses."""

    def __init__(self, target: Any, rx_names: list[str]):
        super().__init__()
        self._target = target
        self._rx_names = rx_names

    def _replacement(
        self, operation: Any, qargs: tuple[int, ...], _: bool
    ) -> Any | None:
        if not _is_finite_fixed_rx(operation):
            return None
        angle = operation.params[0]
        if (
            angle not in (pi, -pi)
            or _native_pulse(self._target, operation, qargs, self._rx_names) is not None
        ):
            return None
        implementation = _fixed_rx_x_pulses(self._target, operation, qargs, ["rx"])
        if implementation is None:
            return None
        pulses, phase_for_x = implementation
        # The original RX already includes a signed π/2 phase relative to X.
        sequence = QuantumCircuit(1, global_phase=phase_for_x - float(angle) / 2)
        for pulse in pulses:
            sequence.append(pulse, [0])
        return circuit_to_dag(sequence)

    def run(self, dag: Any) -> Any:
        _rewrite_pulses(dag, tuple(range(dag.num_qubits())), self._replacement)
        return dag


def _trig_rx_angle(cosine: float, sine: float) -> tuple[float, float]:
    sign = copysign(1.0, cosine)
    return 2 * atan2(sign * sine, sign * cosine), pi if sign < 0 else 0.0


def _rx_angle_forms(reduction: tuple[float, float]) -> tuple[tuple[float, float], ...]:
    angle, phase = reduction
    if abs(angle) == pi:
        # The two principal endpoints differ by one full turn.
        return reduction, (-angle, pi - phase)
    return (reduction,)


def _reduced_rx_angles(
    theta: float, *, retry_trig: bool
) -> Iterator[tuple[float, float]]:
    """Yield principal RX angles and their full-turn phases in priority order."""
    cycle = remainder(theta, 2 * tau)
    angle = remainder(cycle, tau)
    sign = -1.0 if abs(cycle) > pi else 1.0
    cosine, sine = cos(theta / 2), sin(theta / 2)
    cosine_error = abs(cosine - sign * cos(angle / 2))
    sine_error = abs(sine - sign * sin(angle / 2))
    # Binary64 2π preserves nominal calibration angles for ordinary turns
    # but its error accumulates with their number. Once the discrepancy
    # exceeds a few rounding units, use libm's half-angle reduction instead.
    nominal_matches = max(cosine_error, sine_error) <= 4 * ulp(1.0)
    preferred = _rx_angle_forms(
        (angle, pi if sign < 0 else 0.0)
        if nominal_matches
        else _trig_rx_angle(cosine, sine)
    )
    yield from preferred
    if retry_trig and nominal_matches:
        # A target bound can distinguish angles that agree within roundoff.
        for refined in _rx_angle_forms(_trig_rx_angle(cosine, sine)):
            if refined not in preferred:
                yield refined


def _rx_u_candidates(
    operation: RXGate, *, retry_trig: bool
) -> Iterator[tuple[UGate, float]]:
    theta = operation.params[0]
    label = operation.label
    # Try every signed representation first. Both U phase coordinates are
    # independently 2π-periodic, so the nonnegative spelling keeps the phase.
    for negative_phase in (-pi / 2, 3 * pi / 2):
        yield UGate(theta, negative_phase, pi / 2, label=label), 0.0
        yield UGate(-theta, pi / 2, negative_phase, label=label), 0.0
        angle = float(theta)
        if abs(angle) > pi:
            for reduced, phase in _reduced_rx_angles(angle, retry_trig=retry_trig):
                yield UGate(reduced, negative_phase, pi / 2, label=label), phase
                yield UGate(-reduced, pi / 2, negative_phase, label=label), phase


class SynthesizeUnsupportedRX(TransformationPass):
    """Repair rotations left by a name-based optimizer before scheduling."""

    def __init__(
        self, target: Any, rx_names: list[str], *, u_names: list[str] | None = None
    ):
        super().__init__()
        self._target = target
        self._rx_names = [
            name for name in rx_names if target_alias_name_is_safe(name, RXGate(0))
        ]
        self._u_names = [
            name
            for name in u_names or ()
            if target_alias_name_is_safe(name, UGate(0, 0, 0))
        ]
        self._decompose = (
            OneQubitEulerDecomposer("ZSX", use_dag=True) if u_names is None else None
        )
        gate_has_bounds = getattr(target, "gate_has_angle_bounds", None)
        self._retry_trig_u = bool(
            u_names is not None
            and callable(gate_has_bounds)
            and gate_has_bounds("u")
            and getattr(target.operation_from_name("u").params[0], "parameters", ())
        )

    def _replacement(
        self, operation: Any, qargs: tuple[int, ...], _: bool
    ) -> Any | None:
        if not isinstance(operation, RXGate) or operation.is_parameterized():
            return None
        if any(
            _gate_registration_supported(self._target, name, operation, qargs)
            for name in self._rx_names
        ):
            return None
        if self._decompose is None:
            if not _is_finite_fixed_rx(operation):
                return None
            for gate, phase in _rx_u_candidates(
                operation, retry_trig=self._retry_trig_u
            ):
                if not _gate_registration_supported(self._target, "u", gate, qargs):
                    continue
                name = _target_gate_alias(
                    self._target, gate, qargs, self._u_names, calibrate=True
                )
                sequence = QuantumCircuit(1, global_phase=phase)
                sequence.append(
                    make_target_alias_gate(name, gate) if name else gate, [0]
                )
                return circuit_to_dag(sequence)
            return None
        replacement = self._decompose(operation, simplify=False)
        return (
            replacement
            if all(
                _gate_registration_supported(self._target, node.op.name, node.op, qargs)
                for node in replacement.op_nodes()
            )
            else None
        )

    def run(self, dag: Any) -> Any:
        _rewrite_pulses(dag, tuple(range(dag.num_qubits())), self._replacement)
        return dag


def _has_bounded_native_u(target: Any) -> bool:
    has_bounds = getattr(target, "gate_has_angle_bounds", None)
    if (
        not isinstance(target, Target)
        or not callable(has_bounds)
        or not has_bounds("u")
    ):
        return False
    registered = target.operation_from_name("u")
    return isinstance(registered, UGate) and registered.base_class is UGate


def _bounded_parameters_are_supported(
    operations: Iterable[Any], target: Target, native_angles: tuple[float, float, float]
) -> bool:
    for operation in operations:
        if not isinstance(operation, Gate) or not target.gate_has_angle_bounds(
            operation.name
        ):
            continue
        canonical_u = (
            isinstance(operation, UGate)
            and operation.base_class is UGate
            and operation.name == "u"
        )
        angles = []
        for index, param in enumerate(operation.params):
            if getattr(param, "parameters", ()):
                if canonical_u:
                    angles.append(native_angles[index])
                continue
            angle = finite_float_or_none(param)
            if angle is None:
                return False
            angles.append(angle)
        # Legacy validation can accept NaN or skip every bound when any slot
        # is symbolic. Known-valid stand-ins check only the concrete U slots.
        if canonical_u and not target.supported_angle_bound("u", angles):
            return False
    return True


def _legacy_wrap_failed_on_u(wrapping_pass: Any, dag: Any) -> bool:
    """Attribute a nameless wrapping failure only when the missing gate is clear."""
    target = wrapping_pass.target
    if not isinstance(dag, DAGCircuit) or not _has_bounded_native_u(target):
        return False

    # The failed DAG may already contain prior successful wraps. Inspect
    # violations without assuming an order or invoking callbacks.
    violations = set()
    for node in dag.op_nodes(include_directives=False):
        operation = node.op
        name = operation.name
        if not target.gate_has_angle_bounds(name) or operation.is_parameterized():
            continue
        try:
            angles = [float(param) for param in operation.params]
            if not all(isfinite(angle) for angle in angles):
                return False
            if target.supported_angle_bound(name, angles):
                continue
        except (TypeError, ValueError, OverflowError, TranspilerError):
            return False
        if name == "u" and (
            not isinstance(operation, UGate) or operation.base_class is not UGate
        ):
            return False
        violations.add(name)
    if "u" not in violations:
        return False
    if violations == {"u"}:
        return True

    # Python callbacks appear in Qiskit's registry serialization state. A
    # registry with opaque callbacks cannot establish which lookup failed.
    try:
        registered = wrapping_pass.registry.__getstate__()
    except (AttributeError, TypeError, TranspilerError):
        return False
    return isinstance(registered, Mapping) and violations.difference(registered) == {
        "u"
    }


def _missing_u_angle_wrapper(error: KeyError, target: Any) -> bool:
    """Find the stock Qiskit error, excluding errors raised by caller wrappers."""
    if error.args not in (
        ("Name 'u' not in WrapAngleRegistry",),
        ("Name: {} not in registry",),
    ) or not _has_bounded_native_u(target):
        return False
    from qiskit.transpiler.passes import WrapAngles

    traceback = error.__traceback__
    if traceback is None:
        return False
    while traceback.tb_next is not None:
        traceback = traceback.tb_next
    frame = traceback.tb_frame.f_locals
    wrapping_pass = frame.get("self")
    stock_code = getattr(unwrap(WrapAngles.run), "__code__", None)
    if (
        not isinstance(wrapping_pass, WrapAngles)
        or traceback.tb_frame.f_code is not stock_code
    ):
        return False
    if error.args == ("Name 'u' not in WrapAngleRegistry",):
        return True
    return _legacy_wrap_failed_on_u(wrapping_pass, frame.get("dag"))


def _u_phase_options(phase: float, *, exact: bool) -> tuple[float, ...]:
    if -tau <= phase < 0:
        lifted = phase + tau
        # A rounded lift must not make an adjacent angle match a fixed slot.
        if not exact or lifted - tau == phase:
            return (phase, lifted)
    return (phase,)


class _NormalizeUPhases(TransformationPass):
    """Lift finite signed U phases for bounded or fixed target parameters."""

    def __init__(
        self,
        target: Any,
        *,
        bounded: bool = False,
        nested_only: bool = False,
        calibrated_aliases: tuple[str, ...] = (),
    ):
        super().__init__()
        self._target = target
        self._bounded = bounded
        self._nested_only = nested_only
        self._calibrated_aliases = list(calibrated_aliases)
        _, registered_phi, registered_lam = target.operation_from_name("u").params
        self._exact_phi = not bounded or not getattr(registered_phi, "parameters", ())
        self._exact_lam = not bounded or not getattr(registered_lam, "parameters", ())

    def _replacement(
        self, operation: Any, qargs: tuple[int, ...], in_block: bool
    ) -> Any | None:
        if (
            not isinstance(operation, UGate)
            or operation.base_class is not UGate
            or operation.is_parameterized()
            or (self._nested_only and (not in_block or operation.name != "u"))
        ):
            return None
        theta, phi, lam = (finite_float_or_none(param) for param in operation.params)
        if theta is None or phi is None or lam is None:
            return None
        supported = (
            self._target.supported_angle_bound("u", (theta, phi, lam))
            if self._bounded
            else _gate_registration_supported(self._target, "u", operation, qargs)
        )
        if supported:
            return None
        # The stock optimizer emits principal phases. A single turn preserves
        # each phase independently without reducing arbitrary large angles.
        phis = _u_phase_options(phi, exact=self._exact_phi)
        lambdas = _u_phase_options(lam, exact=self._exact_lam)
        for wrapped_phi in phis:
            for wrapped_lam in lambdas:
                gate = UGate(theta, wrapped_phi, wrapped_lam, label=operation.label)
                if _gate_registration_supported(self._target, "u", gate, qargs):
                    alias = _target_gate_alias(
                        self._target,
                        gate,
                        qargs,
                        self._calibrated_aliases,
                        calibrate=True,
                    )
                    sequence = QuantumCircuit(1)
                    sequence.append(
                        make_target_alias_gate(alias, gate) if alias else gate, [0]
                    )
                    return circuit_to_dag(sequence)
        if not self._bounded or self._nested_only:
            return None
        raise _unsupported_target_gate_error("u", qargs)

    def _rewrite_nested(
        self, dag: DAGCircuit, *, on_qubits: tuple[int, ...] | None = None
    ) -> bool:
        operations: list[Any] = []
        witness = None

        def collect(operation: Any, qargs: tuple[int, ...], in_block: bool) -> Any:
            nonlocal witness
            replacement = self._replacement(operation, qargs, in_block)
            if replacement is None:
                operations.append(operation)
                return None
            (node,) = replacement.op_nodes()
            gate = node.op
            operations.append(gate)
            if on_qubits is None or qargs == on_qubits:
                theta, phi, lam = gate.params
                witness = (theta, phi, lam), qargs
            return replacement

        _rewrite_pulses(dag, tuple(range(dag.num_qubits())), collect)
        if witness is None:
            return False
        angles, qubits = witness
        if not _bounded_parameters_are_supported(operations, self._target, angles):
            raise _unsupported_target_gate_error("u", qubits)
        return True

    def run(self, dag: Any) -> Any:
        if self._nested_only:
            self._rewrite_nested(dag)
        else:
            _rewrite_pulses(dag, tuple(range(dag.num_qubits())), self._replacement)
        return dag


def has_repairable_nested_u(circuit: Any, target: Any, qubits: tuple[int, ...]) -> bool:
    """Check that an already placed block can lift a rejected native U phase."""
    if not isinstance(circuit, QuantumCircuit) or not _has_bounded_native_u(target):
        return False
    if not any(isinstance(entry.operation, ControlFlowOp) for entry in circuit.data):
        return False
    normalizer = _NormalizeUPhases(target, bounded=True, nested_only=True)
    try:
        return normalizer._rewrite_nested(circuit_to_dag(circuit), on_qubits=qubits)
    except TranspilerError:
        return False


class _MaterializeCalibratedU(TransformationPass):
    """Keep a calibrated U's dispatch name after optimizing bounded phases."""

    def __init__(self, target: Any, names: list[str]):
        super().__init__()
        self._target = target
        self._names = names

    def _replacement(
        self, operation: Any, qargs: tuple[int, ...], _: bool
    ) -> Any | None:
        if (
            not isinstance(operation, UGate)
            or operation.base_class is not UGate
            or operation.is_parameterized()
            or any(finite_float_or_none(param) is None for param in operation.params)
            or not _gate_registration_supported(self._target, "u", operation, qargs)
        ):
            return None
        name = _target_gate_alias(
            self._target, operation, qargs, self._names, calibrate=True
        )
        if name is None:
            return None
        sequence = QuantumCircuit(1)
        sequence.append(make_target_alias_gate(name, operation), [0])
        return circuit_to_dag(sequence)

    def run(self, dag: Any) -> Any:
        _rewrite_pulses(dag, tuple(range(dag.num_qubits())), self._replacement)
        return dag


def _prepare_bounded_u_wraps(preset: Any, target: Any) -> bool:
    """Attach prerequisites to the preset's translation and optimization wrappers."""
    from qiskit.transpiler.passes import WrapAngles

    tasks = [preset.to_flow_controller()]
    visited = set()
    prepared = False
    while tasks:
        task = tasks.pop()
        if id(task) in visited:
            continue
        visited.add(id(task))
        if isinstance(task, WrapAngles) and _has_bounded_native_u(task.target):
            task.requires = [
                *task.requires,
                _NormalizeUPhases(task.target, bounded=True),
            ]
            prepared = True
        tasks.extend(getattr(task, "tasks", ()))
    if prepared:
        names = [
            name
            for name in _registered_gate_names(target).get("u", [])
            if target_alias_name_is_safe(name, UGate(0, 0, 0))
        ]
        if any(name != "u" for name in names):
            before_scheduling = PassManager(_MaterializeCalibratedU(target, names))
            if preset.pre_scheduling is not None:
                before_scheduling += preset.pre_scheduling
            preset.pre_scheduling = before_scheduling
    return prepared
