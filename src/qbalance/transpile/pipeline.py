# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import time
from collections.abc import Iterator
from copy import copy
from importlib import import_module
from itertools import chain
from typing import Any, Dict, List, Literal, Tuple, cast

from qbalance.errors import OptionalDependencyError, QBalanceError
from qbalance.logging import get_logger
from qbalance.mitigation.zne import zne_sampling_overhead
from qbalance.strategies import StrategySpec, _validate_strategy_spec
from qbalance.transpile.noise_aware_layout import (
    _registered_gate_names,
    _sparse_ordered_layouts,
    estimate_circuit_error,
    noise_aware_initial_layout,
    sparse_alias_initial_layout,
    target_without_broken_couplers,
)
from qbalance.transpile.profiling import ProfileReport, make_callback
from qbalance.transpile.suppression import (
    _backend_instruction_durations,
    _first_unsupported_gate,
    _restore_layout,
    _target_alias_passes,
    apply_measurement_twirling,
    apply_pauli_twirling,
    build_dd_pass_manager,
    build_timing_pass_manager,
    build_twirl_translator,
    dd_sequence_label,
    resolve_dd_sequence,
    run_dd_pass_manager,
    translate_twirled_instances,
)
from qbalance.utils import (
    _remember_circuit_schedule,
    backend_display_name,
    operation_depth,
    operation_size,
    two_qubit_operation_count,
)

log = get_logger(__name__)

# qbalance-specific layout name.  Qiskit does not know this method; it is
# realized by handing the computed layout to the preset pass manager as an
# ``initial_layout`` instead.
NOISE_AWARE_LAYOUT = "qbalance_noise_aware"


def _count_two_qubit_ops(circuit: Any) -> int:
    """Count the two-qubit gate operations one shot of ``circuit`` executes.

    Barriers can span exactly two qubits; counting them as two-qubit gates
    would inflate the objective for otherwise identical circuits.  A
    control-flow instruction counts the two-qubit operations its blocks run
    (see :func:`~qbalance.utils.two_qubit_operation_count`).
    """
    return two_qubit_operation_count(circuit)


def _backend_basis_gates(
    backend: Any, target: Any, *, strict: bool = False
) -> list[str] | None:
    """Return backend basis gates, propagating lookup failures in strict mode."""
    if target is not None:
        raw_names = getattr(target, "operation_names", None)
        if callable(raw_names):
            raw_names = raw_names()
        names = sorted(str(name) for name in (raw_names or ()) if str(name).strip())
        return names or None

    configuration = getattr(backend, "configuration", None)
    if callable(configuration):
        try:
            raw_basis = getattr(configuration(), "basis_gates", None)
        except Exception:
            if strict:
                raise
            raw_basis = None
        if raw_basis:
            names = sorted(str(name) for name in raw_basis if str(name).strip())
            return names or None
    return None


def _append_stage(pass_manager: Any, stage: Any) -> Any:
    """Append a generated Qiskit stage pass manager with stub compatibility."""
    try:
        pass_manager += stage
        return pass_manager
    except TypeError:
        append = getattr(pass_manager, "append", None)
        if callable(append):
            append(stage)
            return pass_manager
        raise


def _preset_layout_method(spec: StrategySpec) -> str | None:
    """Return the Qiskit preset layout method requested by a strategy.

    ``qbalance_noise_aware`` is not a Qiskit layout plugin, so it maps to "no
    preset layout method"; the noise-aware layout reaches the preset pass
    manager through ``initial_layout``.
    """
    if spec.layout_method in (None, NOISE_AWARE_LAYOUT):
        return None
    return spec.layout_method


def _aer_compile_backend(backend: Any) -> Any:
    """Reuse stock Aer's generated Target for one compilation."""
    if type(backend).__module__ != "qiskit_aer.backends.aer_simulator":
        return backend

    from qiskit_aer import AerSimulator

    if (
        type(backend) is not AerSimulator
        or getattr(backend, "_from_backend", None) is not False
    ):
        return backend

    # Aer's calibrated backend path returns its stored Target. Use that path
    # on a local copy so Qiskit's preset can read the same simulator settings
    # and Target without rebuilding its calibration model for each gate name.
    target = backend.target
    snapshot = copy(backend)
    snapshot._target = target
    snapshot._from_backend = True
    return snapshot if snapshot.target is target else backend


def _preset_target(backend: Any) -> dict[str, Any] | None:
    """Return the backend or target keyword accepted by the preset pass manager.

    Lightweight stubs and pre-BackendV2 objects do not carry the transpiler
    ``Target`` the preset generator needs; those fall back to the
    translation-only stage pipeline below.
    """
    try:
        from qiskit.providers import BackendV2
        from qiskit.transpiler import Target
    except Exception:  # pragma: no cover - qiskit always provides these
        return None

    if isinstance(backend, BackendV2):
        return {"backend": backend}
    target = getattr(backend, "target", None)
    return {"target": target} if isinstance(target, Target) else None


def _generate_stage_pm(backend: Any, spec: StrategySpec, initial_layout: Any = None):
    """Build a translation-only pass manager for backends without a Target.

    This fallback cannot honor ``optimization_level`` or perform routing, so it
    is used only when the backend lacks a target for the preset pass manager.

    Args:
        backend: Backend to translate for; its basis gates are the
            operations of its ``target``, or else the ``basis_gates`` of
            its ``configuration()``.
        spec: Strategy; only ``translation_method`` applies (default
            ``"translator"``).
        initial_layout (default: None): Layout applied before translation,
            when the backend has a ``target``.

    Returns:
        A pass manager that applies the layout (when given), unrolls gates on
        three or more qubits, and translates to the backend's basis.

    Raises:
        OptionalDependencyError: If qiskit's stage generators are unavailable.
    """
    try:
        from qiskit.transpiler import PassManager
        from qiskit.transpiler.passes import (
            ApplyLayout,
            EnlargeWithAncilla,
            FullAncillaAllocation,
            SetLayout,
        )
        from qiskit.transpiler.preset_passmanagers import (
            generate_translation_passmanager,
            generate_unroll_3q,
        )
    except Exception as e:  # pragma: no cover
        raise OptionalDependencyError(
            "qiskit preset pass-manager stage generators are required (qiskit>=1.0)"
        ) from e

    target = getattr(backend, "target", None)
    basis_gates = _backend_basis_gates(backend, target)
    translation_method = spec.translation_method or "translator"

    from qbalance.transpile._target_operations import ExpandConflictingDefinitions

    pm = PassManager()
    registrations = (
        target if callable(getattr(target, "operation_from_name", None)) else None
    )
    pm.append(
        ExpandConflictingDefinitions(registrations, reserved_names=basis_gates or ())
    )
    if initial_layout is not None and target is not None:
        pm.append(SetLayout(initial_layout))
        pm.append(FullAncillaAllocation(target))
        pm.append(EnlargeWithAncilla())
        pm.append(ApplyLayout())

    pm = _append_stage(pm, generate_unroll_3q(target=target, basis_gates=basis_gates))
    pm = _append_stage(
        pm,
        generate_translation_passmanager(
            target=target,
            basis_gates=basis_gates,
            method=translation_method,
        ),
    )
    return pm


def _generate_pm(
    backend: Any,
    spec: StrategySpec,
    initial_layout: Any = None,
    *,
    scheduling_method: str | None = None,
    preserve_native_pulses: bool = False,
    canonical_rx_mode: Literal["early", "late"] | None = None,
    allow_rx_to_u: bool = False,
    repair_u_phases: bool = False,
    repair_nested_u_phases: bool = False,
):
    """Build the compilation pass manager for one strategy.

    Qiskit's preset pass manager is what actually honors ``optimization_level``,
    ``layout_method``, ``routing_method``, ``translation_method`` and
    ``seed_transpiler``, and what maps the circuit onto the backend coupling
    map.  Backends that cannot be described to it (BackendV1-style objects and
    test stubs) fall back to the translation-only stage pipeline.

    Args:
        backend: Backend to compile for.
        spec: Strategy/backend specification controlling compilation behavior.
        initial_layout (default: None): Explicit initial layout, used for the
            ``qbalance_noise_aware`` layout method.
        scheduling_method (default: None): Explicit scheduler used when
            target timing constraints require a schedule.
        preserve_native_pulses (default: False): Preserve already-native fixed
            pulses by using the level-zero gate stages with the selected layout,
            routing, translation, and scheduler.
        canonical_rx_mode (default: None): Lower logical X before translation
            or repair unsupported RX(±π) after optimization.
        allow_rx_to_u (default: False): Repair remaining bound RX gates with
            an exact native U on the same physical wire.
        repair_u_phases (default: False): Lift signed U phases to an exact
            fixed target registration after gate optimization.
        repair_nested_u_phases (default: False): Lift bounded signed U phases
            inside control-flow blocks before scheduling.

    Returns:
        Pass manager that compiles a circuit for ``backend`` under ``spec``.

    Raises:
        OptionalDependencyError: If qiskit's pass-manager builders are unavailable.
        TranspilerError: Raised when the strategy names an unknown layout,
            routing, or translation method.
    """
    preset_target = _preset_target(backend)
    if preset_target is not None:
        try:
            from qiskit.transpiler import PassManager
            from qiskit.transpiler.preset_passmanagers import (
                generate_preset_pass_manager,
            )
        except Exception as e:  # pragma: no cover
            raise OptionalDependencyError(
                "qiskit preset pass managers are required (qiskit>=1.0)"
            ) from e

        from qbalance.transpile._dd_padding import (
            prepare_global_target_durations,
            prepare_stock_padding,
        )

        target = preset_target.get("target")
        if target is None:
            target = getattr(backend, "target", None)
        prepare_global_target_durations(target)
        if initial_layout is not None and spec.layout_method == NOISE_AWARE_LAYOUT:
            usable_target = target_without_broken_couplers(backend)
            if usable_target is not None:
                # Supplying a coupling map beside the original Target does
                # not constrain routing, which uses the Target's own edges.
                target = preset_target["target"] = usable_target
                prepare_global_target_durations(target)

        preset_options = dict(
            preset_target,
            layout_method=_preset_layout_method(spec),
            routing_method=spec.routing_method,
            translation_method=spec.translation_method,
            scheduling_method=scheduling_method,
            seed_transpiler=spec.seed_transpiler,
            initial_layout=initial_layout,
        )
        preset = generate_preset_pass_manager(
            optimization_level=spec.optimization_level, **preset_options
        )
        prepare_stock_padding(preset.scheduling)
        routing = getattr(preset, "routing", None)
        if routing is not None:
            from qbalance.transpile._basic_swap import preserve_basic_swap_phase
            from qbalance.transpile._routing_switch import (
                preserve_routing_switch_labels,
            )

            preserve_basic_swap_phase(routing)
            preserve_routing_switch_labels(routing)
        if preserve_native_pulses:
            # Both init and optimization can combine exact calibrated pulses
            # into unsupported angles, or cancel them with the wrong phase.
            level_zero = generate_preset_pass_manager(
                optimization_level=0, **preset_options
            )
            preset.init = level_zero.init
            preset.optimization = level_zero.optimization
        from qbalance.transpile._target_operations import (
            ExpandConflictingDefinitions,
            target_alias_name_is_safe,
        )
        from qbalance.transpile._target_rx import (
            _SYNTHESIZED_CANONICAL_RX,
            RepairUnsupportedFullRX,
            SynthesizeUnsupportedRX,
            SynthesizeXUsingTargetRX,
            _has_bounded_native_u,
            _NormalizeUPhases,
            has_canonical_rx_for_x,
            has_canonical_u_for_rx,
            has_fixed_nonnegative_u_phases,
        )

        checked_init = PassManager(
            ExpandConflictingDefinitions(target, defer_gate_aliases=True)
        )
        if preset.pre_init is not None:
            checked_init += preset.pre_init
        preset.pre_init = checked_init
        _add_rx_synthesis(preset, target)
        aliases, restore = _target_alias_passes(target)
        registrations = _registered_gate_names(target)
        rx_names = registrations.get("rx", [])
        canonical_rx = canonical_rx_mode is not None and has_canonical_rx_for_x(target)
        if canonical_rx and canonical_rx_mode == "late":
            before_scheduling = preset.pre_scheduling or PassManager()
            before_scheduling.append(RepairUnsupportedFullRX(target, rx_names))
            preset.pre_scheduling = before_scheduling
        if allow_rx_to_u and has_canonical_u_for_rx(target):
            # Preserve ZSX and fixed half-turn repairs before trying U.
            before_scheduling = preset.pre_scheduling or PassManager()
            before_scheduling.append(
                SynthesizeUnsupportedRX(
                    target, rx_names, u_names=registrations.get("u", [])
                )
            )
            preset.pre_scheduling = before_scheduling
        if repair_u_phases and has_fixed_nonnegative_u_phases(target):
            before_scheduling = preset.pre_scheduling or PassManager()
            before_scheduling.append(_NormalizeUPhases(target))
            preset.pre_scheduling = before_scheduling
        if (
            repair_nested_u_phases
            and target is not None
            and _has_bounded_native_u(target)
        ):
            registered_u = target.operation_from_name("u")
            before_scheduling = preset.pre_scheduling or PassManager()
            before_scheduling.append(
                _NormalizeUPhases(
                    target,
                    bounded=True,
                    nested_only=True,
                    calibrated_aliases=tuple(
                        name
                        for name in registrations.get("u", [])
                        if target_alias_name_is_safe(name, registered_u)
                    ),
                )
            )
            preset.pre_scheduling = before_scheduling
        canonical_x = canonical_rx and canonical_rx_mode == "early"
        synthesize_x = canonical_x or any(name != "rx" for name in rx_names)
        if aliases or synthesize_x:
            before_translation = PassManager()
            if aliases:
                before_translation.append(
                    ExpandConflictingDefinitions(
                        target, defer_gate_aliases=True, physical=True
                    )
                )
            if synthesize_x:
                before_translation.append(
                    SynthesizeXUsingTargetRX(
                        target,
                        registrations.get("x", []),
                        rx_names,
                        allow_canonical=canonical_x,
                    )
                )
            if aliases:
                before_translation.append(aliases)
            if preset.pre_translation is not None:
                before_translation += preset.pre_translation
            preset.pre_translation = before_translation
        if aliases:
            if preset.translation is not None:
                after_translation = preset.post_translation or PassManager()
                after_translation.append(aliases)
                preset.post_translation = after_translation
            timed, _ = _target_alias_passes(target, calibrate=True)
            before_scheduling = preset.pre_scheduling or PassManager()
            before_scheduling.append(timed)
            preset.pre_scheduling = before_scheduling
            after_scheduling = preset.post_scheduling or PassManager()
            after_scheduling.append(restore)
            preset.post_scheduling = after_scheduling
        if aliases or preserve_native_pulses or canonical_x:
            from qiskit.passmanager import ConditionalController

            from qbalance.transpile._target_aliases import (
                _ALREADY_IN_ALIAS_BASIS,
                _HAS_REQUIRED_ALIAS,
                CheckTargetAliasBasis,
            )

            if preset.optimization is not None:
                # Protect exact pulses that name-based synthesis could
                # combine into unsupported angles or turn into opaque gates.
                preset.optimization = PassManager(
                    ConditionalController(
                        preset.optimization.to_flow_controller(),
                        condition=lambda properties: (
                            not (
                                properties[_HAS_REQUIRED_ALIAS]
                                or properties[_SYNTHESIZED_CANONICAL_RX]
                            )
                        ),
                    )
                )
            if preset.translation is not None:
                # Some Qiskit releases test non-global support inside a block
                # against local wire numbers even after the circuit is placed.
                before_translation = preset.pre_translation or PassManager()
                before_translation.append(
                    CheckTargetAliasBasis(
                        target,
                        require_alias=not preserve_native_pulses,
                        protected_pulses_property=_SYNTHESIZED_CANONICAL_RX,
                    )
                )
                preset.pre_translation = before_translation
                preset.translation = PassManager(
                    ConditionalController(
                        preset.translation.to_flow_controller(),
                        condition=lambda properties: (
                            not properties[_ALREADY_IN_ALIAS_BASIS]
                        ),
                    )
                )
        from qbalance.transpile._target_symmetric import native_gate_orientation_pass

        if (
            orientation := native_gate_orientation_pass(target, registrations)
        ) is not None:
            before_translation = PassManager(orientation)
            if preset.pre_translation is not None:
                before_translation += preset.pre_translation
            preset.pre_translation = before_translation
        if _has_bounded_native_u(target):
            from qbalance.transpile._basis_translation import (
                preserve_sparse_bounded_u_basis,
            )

            preserve_sparse_bounded_u_basis(preset)
        from qbalance.transpile._basis_translation import (
            preserve_bounded_hamiltonian_wraps,
            preserve_matrix_gate_basis,
        )

        preserve_matrix_gate_basis(preset)
        preserve_bounded_hamiltonian_wraps(preset, target)
        from qbalance.transpile._synthesis_switch import (
            preserve_synthesis_switch_labels,
        )

        preserve_synthesis_switch_labels(preset)
        return preset

    log.warning(
        "Backend %s exposes no transpiler Target; falling back to translation-only "
        "compilation, which ignores optimization_level, layout, and routing.",
        backend_display_name(backend),
    )
    return _generate_stage_pm(backend, spec, initial_layout=initial_layout)


def _add_rx_synthesis(preset: Any, target: Any) -> None:
    """Use an exact local SX/RZ repair when a target restricts native RX angles."""
    names = getattr(target, "operation_names", ())
    if not {"rx", "rz", "sx"} <= set(names):
        return
    rx = target.operation_from_name("rx")
    has_bounds = getattr(target, "gate_has_angle_bounds", lambda name: False)
    if rx.is_parameterized() and not has_bounds("rx"):
        return

    from qiskit.transpiler import PassManager

    from qbalance.transpile._target_rx import SynthesizeUnsupportedRX

    rx_names = _registered_gate_names(target).get("rx", ["rx"])
    synthesis = PassManager(SynthesizeUnsupportedRX(target, rx_names))
    if preset.pre_scheduling is not None:
        synthesis += preset.pre_scheduling
    preset.pre_scheduling = synthesis


def _run_compilation(
    circuit: Any,
    backend: Any,
    spec: StrategySpec,
    initial_layout: Any,
    profile_report: ProfileReport,
    run_options: dict[str, Any],
    *,
    allow_canonical_rx: bool = False,
    allow_rx_to_u: bool = False,
    repair_u_phases: bool = False,
    repair_nested_u_phases: bool = False,
    preserve_native_u: bool = False,
) -> tuple[Any, int]:
    """Run the preset, enabling its scheduler if Qiskit requires one."""
    target = getattr(backend, "target", None)
    preset_options: dict[str, Any] = {"initial_layout": initial_layout}
    if allow_rx_to_u:
        preset_options["allow_rx_to_u"] = True
    if repair_u_phases:
        preset_options["repair_u_phases"] = True
    if repair_nested_u_phases:
        preset_options["repair_nested_u_phases"] = True
    if preserve_native_u:
        preset_options["preserve_native_pulses"] = True
    if spec.optimization_level and callable(
        getattr(target, "operation_from_name", None)
    ):
        from qbalance.transpile._target_rx import contains_native_fixed_rx

        if contains_native_fixed_rx(circuit, target):
            preset_options["preserve_native_pulses"] = True

    def compile_preset(options: dict[str, Any]) -> tuple[Any, Any]:
        from qiskit.transpiler.exceptions import TranspilerError

        from qbalance.transpile._dd_padding import record_preset_scheduling_durations

        def run(manager: Any) -> Any:
            dt = getattr(target, "dt", None)
            clock = {} if dt is None else {"dt": dt}
            record_preset_scheduling_durations(manager, **clock)
            return manager.run(circuit, **run_options)

        pm = _generate_pm(backend, spec, **options)
        try:
            compiled = run(pm)
        except KeyError as exc:
            from qbalance.transpile._target_rx import (
                _missing_u_angle_wrapper,
                _prepare_bounded_u_wraps,
            )

            if not _missing_u_angle_wrapper(exc, target):
                raise
            pm = _generate_pm(backend, spec, **options)
            if not _prepare_bounded_u_wraps(pm, target):
                raise
            profile_report.passes.clear()
            compiled = run(pm)
        except TranspilerError as exc:
            if (
                not spec.optimization_level
                or options.get("preserve_native_pulses")
                or not getattr(exc, "_qbalance_rejected_sparse_block", False)
            ):
                raise
            # Optimization on older Qiskit can synthesize a block against its
            # local wire numbers even after physical basis translation succeeded.
            profile_report.passes.clear()
            return compile_preset({**options, "preserve_native_pulses": True})
        return compiled, pm

    def run_preset(mode: Literal["early", "late"] | None = None) -> tuple[Any, int]:
        options = dict(preset_options)
        if mode is not None:
            options["canonical_rx_mode"] = mode
        try:
            compiled, pm = compile_preset(options)
        except Exception as exc:
            message = str(exc)
            if (
                "is not scheduled" not in message
                or "ConstrainedReschedule" not in message
            ):
                raise
            from qiskit.transpiler.exceptions import TranspilerError

            if not isinstance(exc, TranspilerError):
                raise
            # The default scheduling stage can request rescheduling for a
            # delay even though Qiskit never assigned instruction times.
            profile_report.passes.clear()
            compiled, pm = compile_preset({**options, "scheduling_method": "alap"})
        if callable(getattr(target, "instruction_supported", None)):
            unsupported = _first_unsupported_gate(
                compiled,
                target,
                _registered_gate_names(target),
            )
            if unsupported is not None:
                from qbalance.transpile._target_operations import (
                    _unsupported_target_gate_error,
                )

                name, qubits = unsupported
                error = _unsupported_target_gate_error(name, qubits)
                if name == "u":
                    from qbalance.transpile._target_rx import has_repairable_nested_u

                    if has_repairable_nested_u(compiled, target, qubits):
                        cast(Any, error)._qbalance_rejected_nested_u = True
                raise error
        properties = getattr(pm, "property_set", None)
        latency = 0
        if properties is not None:
            from qbalance.transpile._dd_padding import SCHEDULING_DURATIONS

            latency = properties.get("clbit_write_latency", 0)
            durations = properties.get(SCHEDULING_DURATIONS)
            if durations is not None:
                compiled._qbalance_preset_durations = durations
        return compiled, int(latency or 0)

    if not allow_canonical_rx:
        return run_preset()
    try:
        return run_preset("late")
    except Exception as exc:
        if not _rejected_initial_layout(exc, include_invalid_layout=False):
            raise
        # Translation can fail before reaching the late repair, notably
        # when Qiskit tests sparse support against block-local wire numbers.
        profile_report.passes.clear()
        try:
            return run_preset("early")
        except Exception as retry_error:
            _carry_u_rejections(exc, retry_error)
            raise exc from None


def _carry_u_rejections(error: Exception, retry_error: Exception) -> None:
    """Remember target U rejections while retaining the original diagnostic."""
    for flag in ("_qbalance_rejected_u", "_qbalance_rejected_nested_u"):
        if getattr(retry_error, flag, False):
            setattr(error, flag, True)


def _stock_disconnected_layout(error: Exception) -> bool:
    """Recognize the stock router rejecting a layout across components."""
    from qiskit.transpiler.exceptions import TranspilerError

    missing_component = isinstance(error, TypeError) and error.args == (
        "list indices must be integers or slices, not NoneType",
    )
    different_components = isinstance(
        error, TranspilerError
    ) and error.message.startswith(
        "The circuit has an invalid layout as two qubits need to interact in disconnected "
        "components of the coupling map."
    )
    if not (missing_component or different_components):
        return False
    traceback = error.__traceback__
    if traceback is None:
        return False
    while traceback.tb_next is not None:
        traceback = traceback.tb_next
    frame = traceback.tb_frame
    return (
        frame.f_globals.get("__name__")
        == "qiskit.transpiler.passes.layout.disjoint_utils"
        and frame.f_code.co_name == "require_layout_isolated_to_component"
    )


def _stock_missing_synthesis_calibration(error: Exception) -> bool:
    """Recognize Qiskit's synthesis failure on a sparse physical placement."""
    from qiskit.exceptions import QiskitError

    if type(error) is not QiskitError or error.args != (
        "Target has no gates available on qubits to synthesize over.",
    ):
        return False
    traceback = error.__traceback__
    if traceback is None:
        return False
    while traceback.tb_next is not None:
        traceback = traceback.tb_next
    frame = traceback.tb_frame
    return bool(
        frame.f_globals.get("__name__")
        == "qiskit.transpiler.passes.synthesis.unitary_synthesis"
        and frame.f_code.co_name == "run"
    )


def _rejected_initial_layout(
    error: Exception, *, include_invalid_layout: bool = True
) -> bool:
    """Identify target translation or routing errors a different layout may avoid."""
    if include_invalid_layout and _stock_disconnected_layout(error):
        return True
    if _stock_missing_synthesis_calibration(error):
        return True
    message = str(error).lower()
    if not any(
        fragment in message
        for fragment in ("unable to translate", "unable to synthesize")
    ) and not (include_invalid_layout and "invalid layout" in message):
        return False
    from qiskit.transpiler.exceptions import TranspilerError

    return isinstance(error, TranspilerError)


def _has_sparse_matrix_registrations(backend: Any) -> bool:
    from qiskit.transpiler import Target

    from qbalance.transpile._target_operations import _is_fixed_array_gate

    target = getattr(backend, "target", None)
    return isinstance(target, Target) and any(
        None not in target[name]
        and _is_fixed_array_gate(target.operation_from_name(name))
        for name in target.operation_names
    )


def _retry_layouts(
    backend: Any,
    circuit: Any,
    spec: StrategySpec,
    initial_layout: Any,
    *,
    allow_canonical_rx: bool = False,
) -> Iterator[tuple[StrategySpec, Any, str | None]]:
    """Try existing sparse placements before requiring fixed-angle RX pulses."""
    attempted = [initial_layout]
    for realize_fixed_x in (
        (False, True) if initial_layout is None and not allow_canonical_rx else (True,)
    ):
        try:
            layout = sparse_alias_initial_layout(
                backend,
                circuit,
                realize_fixed_x=realize_fixed_x,
                allow_canonical_rx=allow_canonical_rx,
            )
        except Exception:
            continue
        if layout is not None and layout not in attempted:
            attempted.append(layout)
            yield spec, layout, "sparse_alias" if initial_layout is not None else None
    if (
        initial_layout is not None
        and not allow_canonical_rx
        and not _has_sparse_matrix_registrations(backend)
    ):
        # Let SABRE try a different placement using its usual routing policy.
        yield spec.model_copy(update={"layout_method": "sabre"}), None, "sabre"


def _compile_with_layout_retries(
    circuit: Any,
    backend: Any,
    spec: StrategySpec,
    initial_layout: Any,
    profile_report: ProfileReport,
    run_options: dict[str, Any],
    *,
    allow_canonical_rx: bool = False,
    allow_rx_to_u: bool = False,
    repair_u_phases: bool = False,
    repair_nested_u_phases: bool = False,
    preserve_native_u: bool = False,
) -> tuple[Any, int, str | None]:
    """Compile on the chosen placement, then try eligible automatic placements."""

    def attempt(strategy: StrategySpec, layout: Any) -> tuple[Any, int]:
        return _run_compilation(
            circuit,
            backend,
            strategy,
            layout,
            profile_report,
            run_options,
            allow_canonical_rx=allow_canonical_rx,
            allow_rx_to_u=allow_rx_to_u,
            repair_u_phases=repair_u_phases,
            repair_nested_u_phases=repair_nested_u_phases,
            preserve_native_u=preserve_native_u,
        )

    try:
        compiled, latency = attempt(spec, initial_layout)
        return compiled, latency, None
    except Exception as exc:
        if not _rejected_initial_layout(exc) or spec.layout_method not in (
            None,
            NOISE_AWARE_LAYOUT,
        ):
            raise
        for retry_spec, retry_layout, fallback in _retry_layouts(
            backend,
            circuit,
            spec,
            initial_layout,
            allow_canonical_rx=allow_canonical_rx,
        ):
            profile_report.passes.clear()
            try:
                compiled, latency = attempt(retry_spec, retry_layout)
            except Exception as retry_error:
                _carry_u_rejections(exc, retry_error)
                continue
            return compiled, latency, fallback
        raise exc from None


def _compile_with_gate_retries(
    circuit: Any,
    backend: Any,
    spec: StrategySpec,
    initial_layout: Any,
    profile_report: ProfileReport,
    run_options: dict[str, Any],
    *,
    retry_layouts: bool = True,
) -> tuple[Any, int, str | None]:
    """Try native pulse repairs while keeping established compilation choices first."""
    target = getattr(backend, "target", None)

    def attempt(**options: Any) -> tuple[Any, int, str | None]:
        args = (circuit, backend, spec, initial_layout, profile_report, run_options)
        if retry_layouts:
            return _compile_with_layout_retries(*args, **options)
        compiled, latency = _run_compilation(*args, **options)
        return compiled, latency, None

    try:
        return attempt()
    except Exception as exc:
        if not _rejected_initial_layout(
            exc, include_invalid_layout=False
        ) or not callable(getattr(target, "operation_from_name", None)):
            raise
        from qbalance.transpile._target_rx import (
            contains_native_constrained_u,
            has_canonical_rx_for_x,
            has_canonical_u_for_rx,
            has_fixed_nonnegative_u_phases,
        )

        allow_canonical_rx = has_canonical_rx_for_x(target)
        allow_rx_to_u = has_canonical_u_for_rx(target)
        can_repair_u_phases = has_fixed_nonnegative_u_phases(target)
        retries = []
        if allow_canonical_rx:
            retries.append((False, False, False))
        if allow_rx_to_u:
            retries.append((True, False, False))
        if can_repair_u_phases:
            retries.append((allow_rx_to_u, True, False))
        if spec.optimization_level:
            retries.append((allow_rx_to_u, can_repair_u_phases, True))
        # U legalization comes after existing decompositions and layout retries.
        for use_rx_to_u, repair_u_phases, preserve_native_u in retries:
            if preserve_native_u and (
                not getattr(exc, "_qbalance_rejected_u", False)
                or not contains_native_constrained_u(circuit, target)
            ):
                continue
            profile_report.passes.clear()
            try:
                return attempt(
                    allow_canonical_rx=allow_canonical_rx,
                    allow_rx_to_u=use_rx_to_u,
                    repair_u_phases=repair_u_phases,
                    preserve_native_u=preserve_native_u,
                )
            except Exception as retry_error:
                _carry_u_rejections(exc, retry_error)
        if not getattr(exc, "_qbalance_rejected_nested_u", False):
            raise exc from None
        profile_report.passes.clear()
        try:
            return attempt(
                allow_canonical_rx=allow_canonical_rx,
                allow_rx_to_u=allow_rx_to_u,
                repair_u_phases=can_repair_u_phases,
                repair_nested_u_phases=True,
            )
        except Exception:
            raise exc from None


def _retry_ordered_layouts(
    circuit: Any,
    backend: Any,
    spec: StrategySpec,
    initial_layout: Any,
    profile_report: ProfileReport,
    run_options: dict[str, Any],
    error: Exception,
) -> tuple[Any, int, str | None] | None:
    from qiskit.transpiler.exceptions import TranspilerError

    no_routing = (
        spec.routing_method == "none"
        and isinstance(error, TranspilerError)
        and error.message.startswith(
            "No routing method selected, but circuit is not routed to device. "
            "CheckMap Error: "
        )
    )
    if spec.layout_method not in (None, NOISE_AWARE_LAYOUT) or not (
        no_routing or _rejected_initial_layout(error)
    ):
        return None

    def native_layouts() -> Iterator[Any]:
        layout = sparse_alias_initial_layout(
            backend,
            circuit,
            realize_fixed_x=True,
            allow_canonical_rx=True,
            include_sparse_native=True,
        )
        if layout is not None:
            yield layout
        # Try the existing pair-based placements first. They can still work
        # when translation decomposes a gate with more than two operands.
        for include_wide_gates in (False, True):
            for allow_reversed_operands in (False, True):
                yield from _sparse_ordered_layouts(
                    backend,
                    circuit,
                    allow_canonical_rx=True,
                    include_sparse_native=True,
                    allow_reversed_operands=allow_reversed_operands,
                    include_wide_gates=include_wide_gates,
                )

    def attempts() -> Iterator[tuple[StrategySpec, Any, str | None]]:
        attempted = [initial_layout]
        layouts = chain(
            _sparse_ordered_layouts(
                backend, circuit, allow_canonical_rx=True, include_sparse_native=False
            ),
            native_layouts(),
        )
        fallback = "sparse_alias" if initial_layout is not None else None
        for layout in layouts:
            if layout not in attempted:
                attempted.append(layout)
                yield spec, layout, fallback
        if (
            initial_layout is not None and _has_sparse_matrix_registrations(backend)
        ) or (
            initial_layout is None
            and spec.optimization_level == 0
            and (no_routing or _stock_disconnected_layout(error))
        ):
            # Give verified sparse placements a chance before heuristic routing.
            yield spec.model_copy(update={"layout_method": "sabre"}), None, "sabre"

    try:
        for retry_spec, layout, fallback in attempts():
            profile_report.passes.clear()
            try:
                compiled, latency, _ = _compile_with_gate_retries(
                    circuit,
                    backend,
                    retry_spec,
                    layout,
                    profile_report,
                    run_options,
                    retry_layouts=False,
                )
            except Exception:
                continue
            return compiled, latency, fallback
    except Exception:
        # A placement hint must not replace the original compiler error.
        return None
    return None


def _translate_measurement_flips(circuit: Any, backend: Any, **run_options: Any) -> Any:
    """Synthesize inserted X gates when the physical qubits require another basis."""
    target = getattr(backend, "target", None)
    if callable(getattr(target, "instruction_supported", None)):
        return translate_twirled_instances(
            [circuit], target, transform="measurement twirl", **run_options
        )[0]

    basis = _backend_basis_gates(backend, target)
    if not basis or "x" in basis:
        return circuit

    translator = build_twirl_translator(basis, target)
    return _restore_layout(translator.run(circuit, **run_options), circuit)


def _needs_timing_rebuild(
    circuit: Any, target: Any, clbit_write_latency: int, durations: Any = None
) -> bool:
    """Check that scheduled operations remain aligned and nonoverlapping."""
    starts = getattr(circuit, "op_start_times", None)
    if starts is None or len(starts) != len(circuit.data):
        return True
    from qbalance.transpile._dd_padding import schedule_requires_repair

    return schedule_requires_repair(
        circuit, target, starts, clbit_write_latency, durations=durations
    )


def _with_io_latency(pass_manager: Any, circuit: Any, clbit_write_latency: int) -> Any:
    """Carry the preset scheduler's I/O latency into a replacement schedule."""
    conditional_latency = getattr(circuit, "_conditional_latency", None)
    if (
        conditional_latency is None
        and getattr(circuit, "_clbit_write_latency", None) is None
        and not clbit_write_latency
    ):
        return pass_manager

    from qiskit.transpiler import PassManager
    from qiskit.transpiler.passes import SetIOLatency

    return (
        PassManager(
            SetIOLatency(
                clbit_write_latency=clbit_write_latency,
                conditional_latency=conditional_latency or 0,
            )
        )
        + pass_manager
    )


def _instance_seed(seed: Any, index: int) -> Any:
    """Return the suppression seed for ensemble instance ``index``.

    Instance 0 keeps the strategy's own seed; later instances get distinct,
    reproducible seeds so each draws its own random flip pattern.
    """
    return None if seed is None else int(seed) + index


def _circuit_metrics(backend: Any, circuit: Any) -> Dict[str, Any]:
    """Structural and estimated-error metrics of one compiled circuit."""
    metrics: Dict[str, Any] = {
        # Idle delays (dynamical decoupling pads every idle window with them)
        # are schedule, not operations: counting them would make a scheduled
        # circuit look deeper than the identical unscheduled one.
        "depth": operation_depth(circuit),
        "size": operation_size(circuit),
        "width": int(circuit.num_qubits),
        "two_qubit_ops": int(_count_two_qubit_ops(circuit)),
    }
    try:
        metrics["estimated_error"] = float(
            estimate_circuit_error(backend, circuit, use_emitted_names=True)
        )
    except Exception:
        metrics["estimated_error"] = None
    return metrics


def _twirl_instance_count(spec: StrategySpec) -> int:
    """Number of randomized instances a strategy compiles into."""
    if spec.pauli_twirling or spec.measurement_twirling:
        return spec.num_twirls
    return 1


def compile_ensemble(
    circuit: Any,
    backend: Any,
    spec: StrategySpec,
    profile: bool = False,
) -> Tuple[List[Any], Dict[str, Any]]:
    """Compile ``circuit`` once and expand it into its twirled instances.

    The circuit is transpiled a single time.  Pauli twirling is then applied
    to the compiled, target-native circuit -- as Qiskit recommends for
    :func:`~qiskit.circuit.pauli_twirl_2q_gates`, whose ``target`` keeps the
    inserted Paulis native.  Twirling *before* transpilation, as earlier
    releases did, lets optimization re-synthesize the twirled two-qubit blocks
    and erase the twirl.  Measurement twirling and then dynamical decoupling
    are applied to every instance, each instance drawing its own flip pattern;
    DD comes last because it schedules the circuit it pads.

    A twirl only suppresses noise on average over its random instances, so all
    of them are returned; executing a single one gains nothing.  Without
    twirling the ensemble has one instance.

    Args:
        circuit: QuantumCircuit to compile.
        backend: Backend (or backend-like handle) to compile for.
        spec: Strategy controlling compilation and suppression.
        profile (default: False): Record pass-level transpiler profiling.

    Returns:
        ``(instances, metrics)``.  ``metrics`` describes the whole ensemble:
        structural metrics and ``estimated_error`` are the maxima over the
        instances, ``measurement_flip_maps`` holds one flip map per instance
        (``measurement_flip_map`` repeats the first), and ``twirl_instances``
        is the ensemble size. ``layout_fallback`` records a successful
        ``sparse_alias`` or ``sabre`` retry of a rejected automatic placement.
        ``dd_applied`` indicates that DD inserted pulses in every instance.

    Raises:
        OptionalDependencyError: If qiskit is unavailable.
        ValueError: If the strategy contains invalid values.
    """
    spec = _validate_strategy_spec(spec)
    try:
        import_module("qiskit.converters")
    except Exception as e:  # pragma: no cover
        raise OptionalDependencyError("qiskit required") from e

    from qbalance._named_instructions import preserve_native_instruction_names

    circuit = preserve_native_instruction_names(circuit)
    t0 = time.perf_counter()
    backend = _aer_compile_backend(backend)
    profile_report = ProfileReport()
    initial_layout = None
    if spec.layout_method == NOISE_AWARE_LAYOUT:
        try:
            initial_layout = noise_aware_initial_layout(backend, circuit)
        except Exception as e:
            log.warning(
                "Noise-aware layout failed (continuing with the default layout): %s",
                e,
            )
    cb = make_callback(profile_report) if profile else None
    run_options = {} if cb is None else {"callback": cb}
    target = getattr(backend, "target", None)
    try:
        compiled, clbit_write_latency, layout_fallback = _compile_with_gate_retries(
            circuit, backend, spec, initial_layout, profile_report, run_options
        )
    except Exception as exc:
        recovered = _retry_ordered_layouts(
            circuit, backend, spec, initial_layout, profile_report, run_options, exc
        )
        if recovered is None:
            raise
        compiled, clbit_write_latency, layout_fallback = recovered

    preserve_schedule = getattr(compiled, "op_start_times", None) is not None
    preset_durations = getattr(compiled, "_qbalance_preset_durations", None)
    scheduling_options = {}
    if preserve_schedule and target is not None and preset_durations is not None:
        default_durations = target.durations()
        if preset_durations is not default_durations:
            from qbalance.transpile._dd_padding import suppression_durations

            scheduling_options["durations"] = suppression_durations(
                preset_durations, default_durations
            )
    count = _twirl_instance_count(spec)
    instances: List[Any] = [compiled]
    if spec.pauli_twirling:
        try:
            twirled = apply_pauli_twirling(
                compiled,
                num_twirls=count,
                seed=spec.seed_suppression,
                target=target,
                **run_options,
            )
            if target is None:
                # Without a Target the inserted Paulis are not synthesized to
                # the backend basis; re-translate so every instance still runs.
                retranslate = _generate_stage_pm(backend, spec)
                twirled = [
                    retranslate.run(instance, **run_options) for instance in twirled
                ]
            instances = [_restore_layout(instance, compiled) for instance in twirled]
        except Exception as e:
            # Continuing untwirled would report -- and let selection pick -- a
            # pauli_twirling strategy that twirled nothing.  Like any other
            # strategy the backend cannot compile, it is infeasible instead.
            raise QBalanceError(f"Pauli twirling failed for this backend: {e}") from e
    if spec.measurement_twirling and len(instances) < count:
        # Measurement twirling alone still needs one instance per flip pattern.
        instances = instances + [compiled] * (count - len(instances))

    dd_pm = None
    timing_pm = None
    dd_sequence: List[Any] = []
    dd_durations = scheduling_options.get("durations")
    if spec.dynamical_decoupling:
        try:
            dd_options = dict(scheduling_options)
            if target is None:
                dd_options["num_qubits"] = getattr(compiled, "num_qubits", None)
                dd_durations = _backend_instruction_durations(backend)
                if dd_durations is not None:
                    dd_options["durations"] = dd_durations
            dd_sequence = resolve_dd_sequence(backend, spec.dd_sequence, **dd_options)
            dd_pm = _with_io_latency(
                build_dd_pass_manager(backend, spec.dd_sequence, **dd_options),
                compiled,
                clbit_write_latency,
            )
        except Exception as e:
            log.warning("DD insertion failed (continuing without DD): %s", e)

    finished: List[Any] = []
    flip_maps: List[Dict[int, int]] = []
    dd_flags: List[bool] = []
    for index, instance in enumerate(instances):
        out = instance
        schedule_durations = preset_durations
        flip_map: Dict[int, int] = {}
        if spec.measurement_twirling:
            try:
                out, flip_map = apply_measurement_twirling(
                    out, seed=_instance_seed(spec.seed_suppression, index)
                )
            except Exception as e:
                log.warning("Measurement twirling failed (continuing): %s", e)
            if flip_map:
                out = _translate_measurement_flips(out, backend, **run_options)

        # DD schedules the circuit and pads its idle windows, so it runs last:
        # a gate inserted afterwards (a measurement-twirl X) would shift the
        # measurement it precedes past the schedule the padding was built for.
        dd_applied = False
        if dd_pm is not None:
            profile_start = len(profile_report.passes)
            try:
                padded, dd_applied = run_dd_pass_manager(
                    dd_pm, out, dd_sequence, **run_options
                )
                out = _restore_layout(padded, instance)
                schedule_durations = dd_durations
                if (properties := getattr(dd_pm, "property_set", None)) is not None:
                    from qbalance.transpile._dd_padding import SCHEDULING_DURATIONS

                    schedule_durations = properties.get(
                        SCHEDULING_DURATIONS, schedule_durations
                    )
            except Exception as e:
                del profile_report.passes[profile_start:]
                dd_applied = False
                log.warning("DD insertion failed (continuing without DD): %s", e)

        if (
            preserve_schedule
            and target is not None
            and _needs_timing_rebuild(
                out, target, clbit_write_latency, schedule_durations
            )
        ):
            if timing_pm is None:
                timing_pm = _with_io_latency(
                    build_timing_pass_manager(target, **scheduling_options),
                    compiled,
                    clbit_write_latency,
                )
            out = _restore_layout(timing_pm.run(out, **run_options), out)
            schedule_durations = scheduling_options.get("durations")

        _remember_circuit_schedule(out, target=target, durations=schedule_durations)
        finished.append(out)
        flip_maps.append(flip_map)
        dd_flags.append(dd_applied)

    compile_time_s = time.perf_counter() - t0
    per_instance = [_circuit_metrics(backend, out) for out in finished]
    errors = [
        m["estimated_error"] for m in per_instance if m["estimated_error"] is not None
    ]
    metrics: Dict[str, Any] = {
        "compile_time_s": compile_time_s,
        "depth": max(m["depth"] for m in per_instance),
        "size": max(m["size"] for m in per_instance),
        "width": max(m["width"] for m in per_instance),
        "two_qubit_ops": max(m["two_qubit_ops"] for m in per_instance),
        "estimated_error": max(errors) if errors else None,
        "dd_applied": bool(dd_flags) and all(dd_flags),
        "measurement_flip_map": flip_maps[0],
        "measurement_flip_maps": flip_maps,
        "twirl_instances": len(finished),
        # The shots a given precision costs relative to running the circuit
        # once: 1 unless ZNE must also run it at every noise factor and
        # extrapolate (cutting overrides this with its quasi-probability cost).
        "sampling_overhead": (
            zne_sampling_overhead(spec.zne_factors, spec.zne_degree)
            if spec.zne
            else 1.0
        ),
    }
    if metrics["dd_applied"]:
        metrics["dd_sequence_applied"] = dd_sequence_label(dd_sequence)
    if layout_fallback:
        metrics["layout_fallback"] = layout_fallback
    if profile:
        metrics["pass_profile"] = profile_report.to_json()
    return finished, metrics


def compile_one(
    circuit: Any,
    backend: Any,
    spec: StrategySpec,
    profile: bool = False,
) -> Tuple[Any, Dict[str, Any]]:
    """Compile ``circuit`` and return its first instance with ensemble metrics.

    Equivalent to :func:`compile_ensemble` for strategies without twirling.
    With twirling the metrics describe the whole ensemble; run every instance
    from :func:`compile_ensemble` to obtain the twirled result.

    Args:
        circuit: QuantumCircuit instance to compile.
        backend: Backend object (or backend-like handle) to compile for.
        spec: Strategy specification controlling compilation behavior.
        profile (default: False): Whether pass-level transpiler profiling is enabled.

    Returns:
        ``(compiled_circuit, metrics)``.

    Raises:
        OptionalDependencyError: If qiskit is unavailable.
    """
    instances, metrics = compile_ensemble(circuit, backend, spec, profile=profile)
    return instances[0], metrics
