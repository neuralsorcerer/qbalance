# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from collections.abc import Mapping
from importlib import import_module
from math import isclose, isfinite, pi
from typing import Any, Callable, Dict, List, Optional, Tuple, TypeVar

import numpy as np

from qbalance.errors import OptionalDependencyError, QBalanceError
from qbalance.logging import get_logger
from qbalance.transpile.noise_aware_layout import (
    _gate_registration_supported,
    _physical_qubit_count,
    _registered_gate_names,
    _target_gate_alias,
)
from qbalance.utils import (
    QISKIT_MAX_SEED,
    _is_measurement,
    _replace_control_flow_blocks,
    bit_index,
    finite_float_or_none,
    instruction_parts,
    is_terminal_measurement,
    validate_integral,
)

log = get_logger(__name__)

# Untwirling relabels keys only, so it applies to shot counts and to
# (quasi-)probabilities alike.
_CountT = TypeVar("_CountT", int, float)


def normalize_measurement_flip_map(flip_map: Any) -> Dict[int, int]:
    """Return a sanitized clbit-index to XOR-flip map.

    Measurement twirling records flips as integer clbit indices, but the
    metadata can be serialized through JSON (which stringifies keys) or built by
    user code. Keep non-negative integer indices with odd integer or true
    Boolean flips. Normalize each retained flip to ``1`` for XOR correction.
    """
    if not isinstance(flip_map, Mapping):
        return {}

    normalized: Dict[int, int] = {}
    for raw_cb, raw_flip in flip_map.items():
        try:
            cb = validate_integral(
                "classical bit index",
                int(raw_cb) if isinstance(raw_cb, str) else raw_cb,
                non_negative=True,
            )
            flip = (
                int(raw_flip)
                if isinstance(raw_flip, (str, bool, np.bool_))
                else validate_integral("flip", raw_flip)
            )
        except (TypeError, ValueError, OverflowError):
            continue
        if flip % 2:
            normalized[cb] = 1
    return normalized


def restore_measurement_flip_maps(metrics: Mapping[str, Any]) -> Dict[str, Any]:
    """Copy saved metrics, restoring integer bit indices in JSON flip maps."""
    restored = dict(metrics)
    if "measurement_flip_map" in restored:
        restored["measurement_flip_map"] = normalize_measurement_flip_map(
            restored["measurement_flip_map"]
        )
    if "measurement_flip_maps" in restored:
        maps = restored["measurement_flip_maps"]
        restored["measurement_flip_maps"] = [
            normalize_measurement_flip_map(flip_map)
            for flip_map in (maps if isinstance(maps, list) else [])
        ]
    return restored


def _clear_schedule(circuit: Any) -> None:
    """Remove the cached start times and duration after editing a circuit."""
    if hasattr(circuit, "_op_start_times"):
        circuit._op_start_times = None
    if hasattr(circuit, "_duration"):
        circuit._duration = None


def _restore_layout(result: Any, source: Any) -> Any:
    """Restore the virtual-to-physical mapping after a wire-preserving transform."""
    if getattr(result, "_layout", None) is None:
        layout = getattr(source, "_layout", None)
        if layout is not None:
            result._layout = layout
    return result


def _first_unsupported_gate(
    circuit: Any,
    target: Any,
    aliases: Mapping[str, list[str]],
) -> tuple[str, tuple[int, ...]] | None:
    """Find the first operation missing its emitted physical registration."""
    from qiskit.circuit import Gate
    from qiskit.circuit.library import Isometry

    from qbalance._named_instructions import native_instruction_name
    from qbalance.transpile._target_aliases import _uses_legacy_open_cx_registration
    from qbalance.transpile._target_operations import target_alias_name_is_safe

    registered = getattr(target, "operation_names", ())
    registered = registered() if callable(registered) else registered

    def supported(operation: Any, qubits: tuple[int, ...]) -> bool:
        if _gate_registration_supported(target, operation.name, operation, qubits):
            return True
        # Keep typed open CX for legacy targets registering it as 'cx'
        # when they provide no alias that can safely carry its semantics.
        return (
            operation.name not in (registered or ())
            and _uses_legacy_open_cx_registration(target, operation, qubits)
            and not any(
                target_alias_name_is_safe(name, operation)
                and _gate_registration_supported(target, name, operation, qubits)
                for name in aliases.get(operation.name, ())
            )
        )

    def find(
        block: Any, physical: tuple[int, ...]
    ) -> tuple[str, tuple[int, ...]] | None:
        for entry in block.data:
            operation, qargs, _ = instruction_parts(entry)
            qubits = tuple(physical[bit_index(block, bit)] for bit in qargs)
            native = native_instruction_name(operation)
            if (
                qubits
                and (
                    isinstance(operation, (Gate, Isometry))
                    or operation.name in aliases
                    or (native is not None and operation.name != native)
                )
                and not getattr(operation, "_directive", False)
                and not supported(operation, qubits)
            ):
                return operation.name, qubits
            for child in getattr(operation, "blocks", None) or ():
                unsupported = find(child, qubits)
                if unsupported is not None:
                    return unsupported
        return None

    return find(circuit, tuple(range(circuit.num_qubits)))


def _native_pulse(
    target: Any, operation: Any, qubits: tuple[int, ...], names: list[str]
) -> Any | None:
    """Return an exact pulse under a supported physical registration name."""
    from qbalance.transpile._target_operations import (
        make_target_alias_gate,
        target_alias_name_is_safe,
    )

    if operation.name in names and _gate_registration_supported(
        target, operation.name, operation, qubits
    ):
        return operation
    candidates = [name for name in names if target_alias_name_is_safe(name, operation)]
    alias = _target_gate_alias(target, operation, qubits, candidates, calibrate=True)
    return make_target_alias_gate(alias, operation) if alias is not None else None


def _fixed_rx_x_pulses(
    target: Any, operation: Any, qubits: tuple[int, ...], names: list[str]
) -> tuple[tuple[Any, ...], float] | None:
    """Choose exact RX pulses and their phase correction for one logical X."""
    from qiskit.circuit.library import RXGate

    for angle, count, phase in (
        (pi, 1, pi / 2),
        (-pi, 1, -pi / 2),
        (pi / 2, 2, pi / 2),
        (-pi / 2, 2, -pi / 2),
    ):
        pulse = _native_pulse(target, RXGate(angle), qubits, names)
        if pulse is None:
            continue
        final = pulse
        if operation.label is not None:
            # Leave a logical label on one pulse so label-bound noise is
            # not applied twice when two physical half rotations are needed.
            final = pulse.to_mutable()
            final.label = operation.label
        return (pulse,) * (count - 1) + (final,), phase
    return None


def _realize_target_x(
    circuit: Any, target: Any, aliases: Mapping[str, list[str]]
) -> Any:
    """Realize X gates with a named X pulse or exact fixed-angle RX pulses."""
    x_names = aliases.get("x", [])
    rx_names = aliases.get("rx", [])
    if not x_names and not rx_names:
        return circuit

    from qiskit.circuit.library import XGate

    def rewrite(block: Any, physical: tuple[int, ...]) -> Any:
        instructions: list[Any] = []
        phase = 0.0
        changed = False
        for entry in block.data:
            operation, qargs, _ = instruction_parts(entry)
            qubits = tuple(physical[bit_index(block, bit)] for bit in qargs)
            if isinstance(operation, XGate) and operation.base_class is XGate:
                pulse = _native_pulse(target, operation, qubits, x_names)
                if pulse is None and rx_names:
                    replacement = _fixed_rx_x_pulses(
                        target, operation, qubits, rx_names
                    )
                    if replacement is not None:
                        rotations, phase_offset = replacement
                        instructions.extend(
                            entry.replace(operation=rx) for rx in rotations
                        )
                        phase += phase_offset
                        changed = True
                        continue
                elif pulse is not None and pulse is not operation:
                    entry = entry.replace(operation=pulse)
                    changed = True
            blocks = getattr(operation, "blocks", None)
            if blocks:
                children = [rewrite(child, qubits) for child in blocks]
                if any(
                    new is not old for new, old in zip(children, blocks, strict=True)
                ):
                    entry = entry.replace(
                        operation=_replace_control_flow_blocks(operation, children)
                    )
                    changed = True
            instructions.append(entry)
        if not changed:
            return block
        rewritten = block.copy_empty_like()
        rewritten.global_phase += phase
        for entry in instructions:
            rewritten.append(entry)
        if getattr(rewritten, "_layout", None) is None:
            rewritten._layout = getattr(block, "_layout", None)
        _clear_schedule(rewritten)
        return rewritten

    return rewrite(circuit, tuple(range(circuit.num_qubits)))


def _target_alias_passes(
    target: Any, *, calibrate: bool = False, scheduler_durations: Any = None
) -> tuple[list[Any], list[Any]]:
    """Let Qiskit's name-based passes see already native, aliased gates."""
    aliases = {
        native: names
        for native, names in _registered_gate_names(target).items()
        if any(name != native for name in names)
    }
    if not aliases:
        return [], []

    from qbalance.transpile._target_aliases import (
        SelectTimedNativeGates,
        TargetGateNames,
    )

    rename: list[Any] = [
        TargetGateNames(
            target, aliases, calibrate=calibrate or scheduler_durations is not None
        )
    ]
    if scheduler_durations is not None:
        # A gate alias advertised in the raw Target may be missing from
        # the selected table used by scheduling and padding.
        rename.append(SelectTimedNativeGates(target, aliases, scheduler_durations))
    return rename, [TargetGateNames()]


def build_twirl_translator(basis: list[str], target: Any = None) -> Any:
    """Build a target translator with exact equivalences for sparse Pauli bases."""
    from qiskit import QuantumCircuit
    from qiskit.circuit import EquivalenceLibrary
    from qiskit.circuit.equivalence_library import SessionEquivalenceLibrary
    from qiskit.circuit.library import IGate, XGate, YGate, ZGate
    from qiskit.transpiler import PassManager
    from qiskit.transpiler.passes import BasisTranslator

    from qbalance.transpile._basis_translation import preserve_timed_global_basis
    from qbalance.transpile._target_operations import (
        add_sx_equivalences,
        sx_alias_names,
    )

    # Qiskit's one-qubit synthesizer can leave inserted Paulis untouched
    # when the target's basis is not universal, even when these exact
    # decompositions are available.
    library = EquivalenceLibrary(base=SessionEquivalenceLibrary)
    identity = QuantumCircuit(1)
    identity.x(0)
    identity.x(0)
    library.add_equivalence(IGate(), identity)
    x = QuantumCircuit(1)
    x.h(0)
    x.z(0)
    x.h(0)
    library.add_equivalence(XGate(), x)
    add_sx_equivalences(library, sx_alias_names(target))
    z = QuantumCircuit(1)
    z.h(0)
    z.x(0)
    z.h(0)
    library.add_equivalence(ZGate(), z)
    y = QuantumCircuit(1, global_phase=pi / 2)
    y.z(0)
    y.x(0)
    library.add_equivalence(YGate(), y)
    aliases, restore = _target_alias_passes(target)
    translator = BasisTranslator(library, basis, target=target)
    preserve_timed_global_basis(translator)
    return PassManager([*aliases, translator, *restore])


def _translate_nested_paulis(
    circuit: Any,
    target: Any,
    aliases: Mapping[str, list[str]],
    translator: Any,
    **run_options: Any,
) -> Any | None:
    """Translate Pauli leaves separately when Qiskit misreads block wire indices."""
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import IGate, XGate, YGate, ZGate

    width = getattr(target, "num_qubits", None)
    if not isinstance(width, int) or width < circuit.num_qubits:
        return None
    if not any(getattr(entry.operation, "blocks", ()) for entry in circuit.data):
        return None

    pauli_types = {
        kind for base in (IGate, XGate, YGate, ZGate) for kind in (base, type(base()))
    }
    replacements: dict[tuple[Any, Any, int], tuple[list[Any], Any] | None] = {}

    def synthesize(operation: Any, wire: int) -> tuple[list[Any], Any] | None:
        key = (operation.base_class, operation.label, wire)
        if key in replacements:
            return replacements[key]
        physical = QuantumCircuit(width)
        physical.append(operation, [wire])
        replacement = None
        if _first_unsupported_gate(physical, target, aliases) is not None:
            translated = _realize_target_x(
                translator.run(physical, **run_options), target, aliases
            )
            if _first_unsupported_gate(translated, target, aliases) is None and all(
                entry.qubits == (translated.qubits[wire],) and not entry.clbits
                for entry in translated.data
            ):
                replacement = (
                    [entry.operation for entry in translated.data],
                    translated.global_phase,
                )
        replacements[key] = replacement
        return replacement

    def rewrite(block: Any, physical: tuple[int, ...]) -> Any:
        instructions: list[Any] = []
        phase = 0.0
        changed = False
        for entry in block.data:
            operation, qargs, _ = instruction_parts(entry)
            qubits = tuple(physical[bit_index(block, bit)] for bit in qargs)
            blocks = getattr(operation, "blocks", ())
            if blocks:
                children = tuple(rewrite(child, qubits) for child in blocks)
                if any(
                    new is not old for new, old in zip(children, blocks, strict=True)
                ):
                    entry = entry.replace(
                        operation=_replace_control_flow_blocks(operation, children)
                    )
                    changed = True
            elif type(operation) in pauli_types and len(qubits) == 1:
                replacement = synthesize(operation, qubits[0])
                if replacement is not None:
                    gates, offset = replacement
                    instructions.extend(entry.replace(operation=gate) for gate in gates)
                    phase += offset
                    changed = True
                    continue
            instructions.append(entry)

        if not changed:
            return block
        rewritten = block.copy_empty_like()
        rewritten.global_phase += phase
        for entry in instructions:
            rewritten.append(entry, copy=False)
        rewritten._layout = getattr(block, "_layout", None)
        _clear_schedule(rewritten)
        return rewritten

    try:
        recovered = rewrite(circuit, tuple(range(circuit.num_qubits)))
        if (
            recovered is not circuit
            and _first_unsupported_gate(recovered, target, aliases) is None
        ):
            return recovered
    except Exception:
        # Let the caller report the original whole-circuit translation failure.
        pass
    return None


def translate_twirled_instances(
    instances: list[Any],
    target: Any,
    *,
    transform: str,
    callback: Callable[..., None] | None = None,
) -> list[Any]:
    """Synthesize and verify off-target gates in the given physical circuits."""
    if not callable(getattr(target, "instruction_supported", None)):
        return instances

    aliases = _registered_gate_names(target)
    run_options = {} if callback is None else {"callback": callback}
    translator = None
    for index, instance in enumerate(instances):
        if _first_unsupported_gate(instance, target, aliases) is None:
            continue
        rewritten = _realize_target_x(instance, target, aliases)
        if rewritten is not instance:
            instance = rewritten
            if _first_unsupported_gate(instance, target, aliases) is None:
                instances[index] = instance
                continue
        if translator is None:
            translator = build_twirl_translator(sorted(target.operation_names), target)
        try:
            translated = translator.run(instance, **run_options)
        except Exception as exc:
            recovered = (
                _translate_nested_paulis(
                    instance, target, aliases, translator, **run_options
                )
                if transform == "Pauli twirl"
                else None
            )
            if recovered is None:
                raise QBalanceError(f"Could not translate {transform}: {exc}") from exc
            translated = recovered
        unsupported = _first_unsupported_gate(translated, target, aliases)
        if unsupported is not None and unsupported[0] == "x":
            # Basis translation can introduce X gates of its own.
            rewritten = _realize_target_x(translated, target, aliases)
            if rewritten is not translated:
                translated = rewritten
                unsupported = _first_unsupported_gate(translated, target, aliases)
        if unsupported is not None:
            recovered = (
                _translate_nested_paulis(
                    instance, target, aliases, translator, **run_options
                )
                if transform == "Pauli twirl"
                else None
            )
            if recovered is None:
                name, qubits = unsupported
                raise QBalanceError(
                    f"{transform} uses unsupported {name!r} on {qubits}"
                )
            translated = recovered
        instances[index] = _restore_layout(translated, instance)
    return instances


def apply_pauli_twirling(
    circuit: Any,
    num_twirls: int = 1,
    seed: Optional[int] = None,
    target: Any = None,
    *,
    callback: Callable[..., None] | None = None,
) -> List[Any]:
    """Return ``num_twirls`` Pauli-twirled copies of ``circuit``.

    Qiskit's ``pauli_twirl_2q_gates`` conjugates its supported gates
    (CX, CZ, ECR and iSWAP) with random Pauli pairs that preserve the
    circuit's unitary. A validated target alias of one of these gates keeps
    its registration name while receiving the same kind of twirl.

    Args:
        circuit: Circuit to twirl.
        num_twirls (default: 1): Positive number of randomized copies.
        seed (default: None): Unsigned 64-bit integer seed of the Pauli draws.
        target (default: None): Target whose native gates the inserted
            Paulis are synthesized into.
        callback (default: None): Pass manager callback for any basis translation.

    Returns:
        The twirled circuits, as a list even for one copy.

    Raises:
        ValueError: If the number of twirls or the seed is invalid.
        QBalanceError: If the twirl cannot be represented by the target gates.
        OptionalDependencyError: If qiskit is not installed.
    """
    num_twirls = validate_integral("num_twirls", num_twirls, positive=True)
    if seed is not None:
        seed = validate_integral("seed", seed, non_negative=True)
        if seed > QISKIT_MAX_SEED:
            raise ValueError(f"seed must be at most {QISKIT_MAX_SEED}")

    try:
        from qiskit.circuit import pauli_twirl_2q_gates
    except Exception as e:  # pragma: no cover
        raise OptionalDependencyError("qiskit is required for pauli twirling") from e

    options: dict[str, Any] = {
        "seed": seed,
        "num_twirls": num_twirls,
        "target": target,
    }
    if callable(getattr(target, "operation_from_name", None)):
        from qbalance.transpile._pauli_twirling import twirling_gates_for_aliases

        gates = twirling_gates_for_aliases(circuit, target)
        if gates is not None:
            options["twirling_gate"] = gates
    if getattr(pauli_twirl_2q_gates, "__module__", None) == "qiskit.circuit.twirling":
        from qbalance.transpile._pauli_twirling import twirl_preserving_switch_labels

        out = twirl_preserving_switch_labels(pauli_twirl_2q_gates, circuit, **options)
    else:
        out = pauli_twirl_2q_gates(circuit, **options)
    instances = out if isinstance(out, list) else [out]
    instances = translate_twirled_instances(
        instances, target, transform="Pauli twirl", callback=callback
    )
    starts = getattr(circuit, "op_start_times", None)
    scheduled = starts is not None and len(starts) == len(circuit.data)
    for index, instance in enumerate(instances):
        if (
            scheduled
            and len(instance.data) == len(circuit.data)
            and instance.global_phase == circuit.global_phase
            and instance.data == circuit.data
        ):
            # A no-op twirl must preserve the provider's original timing.
            instances[index] = circuit.copy()
            continue
        _restore_layout(instance, circuit)
        _clear_schedule(instance)
    return instances


def _dd_sequence(name: str) -> List[Any]:
    """Return the gates of the DD sequence ``name`` (case-insensitive).

    ``XY4`` is X Y X Y, ``XX`` is X X, and ``YY`` is Y Y; any other name
    gives ``XY4`` (``StrategySpec`` rejects unknown names before this).

    Raises:
        OptionalDependencyError: If qiskit is not installed.
    """
    try:
        from qiskit.circuit.library import XGate, YGate
    except Exception as e:  # pragma: no cover
        raise OptionalDependencyError(
            "qiskit is required for dynamical decoupling"
        ) from e

    name = name.upper()
    if name == "XY4":
        return [XGate(), YGate(), XGate(), YGate()]
    if name == "XX":
        return [XGate(), XGate()]
    if name == "YY":
        return [YGate(), YGate()]
    # default
    return [XGate(), YGate(), XGate(), YGate()]


def _operation_names(target: Any) -> set[str]:
    """Return normalized operation names exposed by a transpiler target."""
    if target is None:
        return set()

    raw_names = getattr(target, "operation_names", ())
    if callable(raw_names):
        raw_names = raw_names()

    names: set[str] = set()
    for raw_name in raw_names or ():
        name = str(raw_name).strip().lower()
        if name:
            names.add(name)
    return names


def _backend_basis_gates(backend: Any) -> set[str]:
    """Return normalized basis-gate names from BackendV1-style objects."""
    configuration = getattr(backend, "configuration", None)
    if not callable(configuration):
        return set()

    try:
        raw_basis = getattr(configuration(), "basis_gates", ())
    except Exception:
        return set()

    names: set[str] = set()
    for raw_name in raw_basis or ():
        name = str(raw_name).strip().lower()
        if name:
            names.add(name)
    return names


def _gate_name(gate: Any) -> str:
    """Return a normalized gate name for Qiskit gates and lightweight stubs."""
    name = getattr(gate, "name", None)
    if name is None:
        name = gate.__class__.__name__
        if name.endswith("Gate"):
            name = name[:-4]
    return str(name).strip().lower()


def _aligned_pulse_duration(length: Any, dt: float, alignment: int) -> bool:
    """Whether Qiskit can pad with this duration without rounding or misalignment."""
    seconds = finite_float_or_none(length)
    if seconds is None:
        return False
    ticks = seconds / dt
    if not isfinite(ticks):
        return False
    samples = round(ticks)
    # Qiskit warns when converting a pulse duration changes it by more than
    # one femtosecond. Its padding pass also assumes pulse lengths align.
    return (
        samples > 0
        and samples % alignment == 0
        and isclose(seconds, samples * dt, rel_tol=0.0, abs_tol=1e-15)
    )


def _target_dd_qubits(
    target: Any, pulses: List[Any], durations: Any = None
) -> list[int] | None:
    """Find physical qubits with delay support and timing for every DD pulse."""
    supports = getattr(target, "instruction_supported", None)
    num_qubits = getattr(target, "num_qubits", None)
    get_durations = getattr(target, "durations", None)
    if not callable(supports) or num_qubits is None or not callable(get_durations):
        return None

    from qiskit.transpiler.exceptions import TranspilerError

    from qbalance.transpile._dd_padding import (
        dd_pulse_duration,
        has_conflicting_delay_registration,
        prepare_global_target_durations,
    )

    if has_conflicting_delay_registration(target):
        return []
    if durations is None:
        prepare_global_target_durations(target)
        durations = get_durations()
    unit = "dt" if durations.dt is None else "s"
    tick = 1.0 if durations.dt is None else durations.dt
    alignment = getattr(target, "pulse_alignment", 1)
    if not isfinite(tick) or tick <= 0 or alignment <= 0:
        return []

    timed_pulses = {_gate_name(gate): gate for gate in pulses}.values()
    eligible = []
    for q in range(num_qubits):
        if not supports(operation_name="delay", qargs=(q,)):
            continue
        # Qiskit's padder inserts the sequence's original gate objects and
        # looks up durations by their emitted names. The exact registration
        # must match on this wire for both the pulse and its timing to be valid.
        if not all(
            _gate_registration_supported(target, _gate_name(gate), gate, (q,))
            for gate in pulses
        ):
            continue
        try:
            lengths = [
                dd_pulse_duration(durations, gate, q, unit) for gate in timed_pulses
            ]
        except TranspilerError:
            continue
        if all(_aligned_pulse_duration(length, tick, alignment) for length in lengths):
            eligible.append(q)
    return eligible


def _legacy_dd_qubits(
    durations: Any, pulses: List[Any], num_qubits: int | None
) -> list[int] | None:
    """Find the wires with usable DD timings when there is no Target."""
    if durations is None:
        return None

    from qiskit.transpiler import InstructionDurations
    from qiskit.transpiler.exceptions import TranspilerError

    from qbalance.transpile._dd_padding import (
        dd_pulse_calibration_wires,
        dd_pulse_duration,
    )

    if not isinstance(durations, InstructionDurations):
        return None
    unit = "dt" if durations.dt is None else "s"
    tick = 1.0 if durations.dt is None else durations.dt
    if not isfinite(tick) or tick <= 0:
        return []

    timed_pulses = {_gate_name(gate): gate for gate in pulses}

    def timed(wire: int) -> bool:
        try:
            return all(
                _aligned_pulse_duration(
                    dd_pulse_duration(durations, gate, wire, unit), tick, 1
                )
                for gate in timed_pulses.values()
            )
        except TranspilerError:
            return False

    if num_qubits is not None:
        return [wire for wire in range(num_qubits) if timed(wire)]

    local_wires = dd_pulse_calibration_wires(durations, timed_pulses)
    # The lookup of a nonphysical wire only succeeds for a global row.
    if timed(-1) and all(map(timed, local_wires)):
        return None
    return [wire for wire in sorted(local_wires) if timed(wire)]


def _compatible_dd_sequence(
    dd_seq: List[Any],
    supported_ops: set[str],
    target: Any = None,
    durations: Any = None,
    *,
    num_qubits: int | None = None,
) -> List[Any]:
    """Return a DD sequence that can be represented by the target basis."""
    instruction_supported = getattr(target, "instruction_supported", None)
    if target is not None:
        num_qubits = getattr(target, "num_qubits", None)

    def supported(gates: List[Any]) -> bool:
        names = {_gate_name(gate) for gate in gates}
        if supported_ops and not names <= supported_ops:
            return False
        timed_qubits = (
            _legacy_dd_qubits(durations, gates, num_qubits)
            if target is None
            else _target_dd_qubits(target, gates, durations)
        )
        if timed_qubits is not None:
            return bool(timed_qubits)
        if not callable(instruction_supported) or num_qubits is None:
            return True
        return any(
            all(
                _gate_registration_supported(target, _gate_name(gate), gate, (q,))
                for gate in gates
            )
            for q in range(num_qubits)
        )

    if supported(dd_seq):
        return dd_seq

    # Padding needs the full sequence timed on one qubit. Some targets expose
    # X without Y, or support and calibrate them on disjoint sets of qubits.
    for fallback_name in ("XX", "YY"):
        fallback = _dd_sequence(fallback_name)
        if supported(fallback):
            return fallback

    return dd_seq


def _backend_instruction_durations(backend: Any) -> Any:
    """Return instruction durations from BackendV1-style objects when available."""
    durations = getattr(backend, "instruction_durations", None)
    if callable(durations):
        try:
            return durations()
        except TypeError:
            return durations
    return durations


# Canonical names of the sequences _dd_sequence builds, keyed by gate names.
_DD_SEQUENCE_LABELS = {
    ("x", "y", "x", "y"): "XY4",
    ("x", "x"): "XX",
    ("y", "y"): "YY",
}


def _dd_clock_durations(target: Any, durations: Any) -> tuple[Any, bool]:
    """Select DD timings and indicate whether the hardware clock was added."""
    get_durations = getattr(target, "durations", None)
    if not callable(get_durations):
        return durations, False
    from qiskit.transpiler import InstructionDurations

    from qbalance.transpile._dd_padding import (
        prepare_global_target_durations,
        target_overrides_durations,
        with_target_tick_clock,
    )

    if durations is None:
        prepare_global_target_durations(target)
        selected = get_durations()
    else:
        selected = durations

    dt = getattr(target, "dt", None)
    clocked = with_target_tick_clock(selected, dt)
    if clocked is not selected:
        return clocked, True
    if (
        type(selected) is InstructionDurations
        and selected.dt is None
        and dt is not None
        and isfinite(dt)
        and dt > 0
    ):
        return InstructionDurations(selected, dt=dt), True
    if isinstance(selected, InstructionDurations) and (
        type(selected) is not InstructionDurations or target_overrides_durations(target)
    ):
        return selected, False
    return durations, False


def resolve_dd_sequence(
    backend: Any,
    sequence: str = "XY4",
    *,
    durations: Any = None,
    num_qubits: int | None = None,
) -> List[Any]:
    """Return the DD gates ``build_dd_pass_manager`` pads idle time with.

    The requested sequence is replaced by a fully supported echo when the
    backend cannot schedule all of its gates on any one qubit.
    """
    dd_seq = _dd_sequence(sequence)
    target = getattr(backend, "target", None)
    if target is None:
        if durations is None:
            durations = _backend_instruction_durations(backend)
        if durations is not None and num_qubits is None:
            num_qubits = _physical_qubit_count(backend, target)
        return _compatible_dd_sequence(
            dd_seq,
            _backend_basis_gates(backend),
            durations=durations,
            num_qubits=num_qubits,
        )
    durations, _ = _dd_clock_durations(target, durations)
    return _compatible_dd_sequence(dd_seq, _operation_names(target), target, durations)


def dd_sequence_label(gates: List[Any]) -> str:
    """Return the conventional name ("XY4", "XX", ...) of a DD gate sequence."""
    names = tuple(_gate_name(gate) for gate in gates)
    return _DD_SEQUENCE_LABELS.get(names, "".join(name.upper() for name in names))


def _make_pass(factory: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Instantiate a Qiskit pass, falling back for older positional APIs."""
    try:
        return factory(**kwargs)
    except TypeError:
        return factory(*args)


def _append_timing_alignment(
    pass_manager: Any, target: Any, durations: Any = None
) -> None:
    """Align each scheduled operation using the grid for its instruction type."""
    pulse_alignment = getattr(target, "pulse_alignment", 1)
    acquire_alignment = getattr(target, "acquire_alignment", 1)
    seconds_on_device_clock = (
        durations is not None
        and durations.dt is None
        and getattr(target, "dt", None) is not None
    )
    if pulse_alignment == acquire_alignment == 1 and not seconds_on_device_clock:
        return

    from qbalance.transpile._dd_padding import RepairScheduledOverlaps

    # Qiskit's rescheduler can move gates onto the acquisition grid before
    # the dependency repair sees their original, valid pulse start times.
    pass_manager.append(RepairScheduledOverlaps(target, durations))


def build_timing_pass_manager(target: Any, *, durations: Any = None) -> Any:
    """Rebuild a physical circuit's schedule after twirling changes it."""
    from qiskit.transpiler import InstructionDurations, PassManager
    from qiskit.transpiler.passes import ALAPScheduleAnalysis, PadDelay

    from qbalance.transpile._dd_padding import (
        BoundScheduleDurations,
        pad_with_durations,
        prepare_global_target_durations,
        prepare_stock_padding,
        schedule_typed_operations,
        target_overrides_durations,
        with_target_tick_clock,
    )

    prepare_global_target_durations(target)
    if durations is None:
        overrides_timing = target_overrides_durations(target)
        if overrides_timing or getattr(target, "dt", None) is not None:
            target_durations = target.durations()
            if overrides_timing or target_durations.dt is None:
                # PadDelay otherwise reads Target properties directly, which
                # need not match the effective table used by the scheduler.
                durations = target_durations
    durations = with_target_tick_clock(durations, getattr(target, "dt", None))
    if isinstance(durations, InstructionDurations) and not isinstance(
        durations, BoundScheduleDurations
    ):
        durations = BoundScheduleDurations(durations)

    scheduler = ALAPScheduleAnalysis(
        durations=durations, target=target if durations is None else None
    )
    schedule_typed_operations(scheduler)
    aliases, restore = _target_alias_passes(
        target, scheduler_durations=scheduler.durations
    )
    pad = PadDelay(target=target)
    if durations is not None:
        pad_with_durations(pad, durations)
    manager = PassManager([*aliases, scheduler])
    _append_timing_alignment(manager, target, durations)
    manager.append([pad, *restore])
    prepare_stock_padding(manager)
    return manager


def build_dd_pass_manager(
    backend: Any,
    sequence: str = "XY4",
    *,
    durations: Any = None,
    num_qubits: int | None = None,
) -> Any:
    """Build the pass manager that pads a compiled circuit's idle time with DD.

    It unrolls unsupported gates on three or more qubits, translates to the
    backend's basis when one is known, schedules as late as possible, aligns
    the schedule to target timing constraints, and pads eligible idle windows
    with the sequence :func:`resolve_dd_sequence` picks for the backend.

    Args:
        backend: Backend whose target (or, for older backends, instruction
            durations and basis gates) the scheduling uses.
        sequence (default: 'XY4'): Requested DD sequence: ``XY4``, ``XX``
            or ``YY``.
        num_qubits: Width of the physical circuit when there is no Target.

    Returns:
        The pass manager.

    Raises:
        OptionalDependencyError: If qiskit is not installed.
    """
    try:
        from qiskit.circuit.equivalence_library import SessionEquivalenceLibrary
        from qiskit.transpiler import PassManager
        from qiskit.transpiler.passes import (
            ALAPScheduleAnalysis,
            BasisTranslator,
            PadDynamicalDecoupling,
            Unroll3qOrMore,
        )
    except Exception as e:  # pragma: no cover
        raise OptionalDependencyError(
            "qiskit is required for dynamical decoupling"
        ) from e

    # Qiskit recommends scheduling first, then padding idle intervals with the
    # requested DD sequence.  Modern Qiskit scheduler/padding passes accept a
    # Target (or InstructionDurations), not a Backend object.  Passing the
    # Backend positionally makes the scheduler treat it as an iterable duration
    # table and fails for BackendV2 implementations such as GenericBackendV2.
    target = getattr(backend, "target", None)
    durations, check_tick_conversion = _dd_clock_durations(target, durations)
    if target is None:
        # Older backends may only expose a basis-gate list.  Keep translator
        # behavior when a basis is available; otherwise skip translation rather
        # than constructing a guaranteed-invalid empty-basis translator.
        basis = sorted(_backend_basis_gates(backend))
        if durations is None:
            durations = _backend_instruction_durations(backend)
        if durations is not None and num_qubits is None:
            num_qubits = _physical_qubit_count(backend, target)
        dd_seq = _compatible_dd_sequence(
            _dd_sequence(sequence),
            set(basis),
            durations=durations,
            num_qubits=num_qubits,
        )
        qubits = _legacy_dd_qubits(durations, dd_seq, num_qubits)
        if qubits == []:
            raise QBalanceError("No backend qubit can schedule the DD sequence")
        schedule_durations = pulse_durations = durations
        use_effective_durations = qubits is not None or bool(
            getattr(durations, "duration_by_name_qubits_params", None)
        )
        if use_effective_durations:
            from qbalance.transpile._dd_padding import (
                BoundScheduleDurations,
                dd_pulse_durations,
                pad_with_durations,
            )

            schedule_durations = BoundScheduleDurations(durations)
            pulse_durations = dd_pulse_durations(durations, dd_seq, qubits)
        schedule_pass = _make_pass(
            ALAPScheduleAnalysis, schedule_durations, durations=schedule_durations
        )
        padding_options = {} if qubits is None else {"qubits": qubits}
        dd_pass = _make_pass(
            PadDynamicalDecoupling,
            pulse_durations,
            dd_seq,
            durations=pulse_durations,
            dd_sequence=dd_seq,
            **padding_options,
        )
        if use_effective_durations:
            pad_with_durations(dd_pass, schedule_durations)
    else:
        dd_seq = resolve_dd_sequence(backend, sequence, durations=durations)
        basis = sorted(_operation_names(target))
        qubits = _target_dd_qubits(target, dd_seq, durations)
        if qubits == []:
            raise QBalanceError("No target qubit can schedule the DD sequence")
        padding_options = {} if qubits is None else {"qubits": qubits}
        pad = PadDynamicalDecoupling
        if getattr(target, "pulse_alignment", 1) > 1:
            from qbalance.transpile._dd_padding import PadAlignedDynamicalDecoupling

            pad = PadAlignedDynamicalDecoupling
        if durations is None:
            schedule_pass = _make_pass(ALAPScheduleAnalysis, target, target=target)
            dd_pass = _make_pass(
                pad,
                target,
                dd_seq,
                target=target,
                dd_sequence=dd_seq,
                **padding_options,
            )
        else:
            from qiskit.transpiler import InstructionDurations

            from qbalance.transpile._dd_padding import (
                BoundScheduleDurations,
                dd_pulse_durations,
                pad_with_durations,
            )

            schedule_durations = (
                BoundScheduleDurations(durations)
                if isinstance(durations, InstructionDurations)
                else durations
            )
            schedule_pass = ALAPScheduleAnalysis(durations=schedule_durations)
            dd_pass = pad(
                durations=(
                    durations
                    if qubits is None
                    else dd_pulse_durations(durations, dd_seq, qubits)
                ),
                dd_sequence=dd_seq,
                pulse_alignment=target.pulse_alignment,
                **padding_options,
            )
            dd_pass.target = target
            pad_with_durations(dd_pass, schedule_durations)

    from qbalance.transpile._dd_padding import schedule_typed_operations

    schedule_typed_operations(schedule_pass)
    aliases, restore = _target_alias_passes(target)
    pm = PassManager()
    if aliases:
        pm.append(aliases)
    pm.append(Unroll3qOrMore(target=target, basis_gates=basis or None))
    if basis:
        translator = BasisTranslator(SessionEquivalenceLibrary, basis, target=target)
        if target is not None:
            from qbalance.transpile._basis_translation import (
                preserve_timed_global_basis,
            )

            preserve_timed_global_basis(translator)
        pm.append(translator)
    if aliases:
        timed, _ = _target_alias_passes(
            target, scheduler_durations=schedule_pass.durations
        )
        pm.append(timed)
    if check_tick_conversion:
        from qbalance.transpile._dd_padding import CheckDDDeviceClock

        pm.append(CheckDDDeviceClock(durations))
    pm.append(schedule_pass)
    if target is not None:
        _append_timing_alignment(pm, target, durations)
    pm.append(dd_pass)
    if restore:
        pm.append(restore)
    if callable(getattr(pm, "to_flow_controller", None)):
        from qbalance.transpile._dd_padding import prepare_stock_padding

        prepare_stock_padding(pm)
    return pm


def run_dd_pass_manager(
    pass_manager: Any,
    circuit: Any,
    sequence: List[Any],
    *,
    callback: Callable[..., None] | None = None,
) -> Tuple[Any, bool]:
    """Schedule and pad one circuit, and report whether DD added any pulses."""
    pulse_names = {_gate_name(gate) for gate in sequence}
    before: int | None = None
    applied = False

    def observe_padding(**kwargs: Any) -> None:
        nonlocal before, applied
        if callback is not None:
            callback(**kwargs)
        pass_name = type(kwargs.get("pass_")).__name__
        if pass_name not in {
            "ALAPScheduleAnalysis",
            "PadDynamicalDecoupling",
            "PadAlignedDynamicalDecoupling",
        }:
            return

        # Compare around the padding pass, after any basis translation that
        # may have introduced gates with the same names as the DD pulses.
        operations = kwargs["dag"].count_ops()
        pulses = sum(operations.get(name, 0) for name in pulse_names)
        if pass_name == "ALAPScheduleAnalysis":
            before = pulses
        elif before is not None:
            applied = pulses > before

    result = pass_manager.run(circuit, callback=observe_padding)
    return result, applied


def apply_measurement_twirling(
    circuit: Any, seed: Optional[int] = None
) -> Tuple[Any, Dict[int, int]]:
    """Flip each terminal measurement of ``circuit`` at random.

    With probability 1/2 an ``X`` is inserted just before a terminal
    measurement and its classical bit recorded in the flip map, so
    :func:`apply_measurement_untwirl_counts` can undo the flip in the
    counts.  A measurement is terminal when no later instruction other than
    a barrier or delay acts on its qubit or classical bit; other
    measurements are left alone.  An object without ``copy_empty_like`` is
    returned as an untwirled copy with an empty flip map.

    Args:
        circuit: Circuit to twirl.
        seed (default: None): Seed of the flips.

    Returns:
        ``(twirled_circuit, flip_map)``, the map holding ``{clbit: 1}`` for
        every flipped classical bit.

    Raises:
        OptionalDependencyError: If qiskit is not installed.
    """
    try:
        import_module("qiskit")
    except Exception as e:  # pragma: no cover
        raise OptionalDependencyError(
            "qiskit is required for measurement twirling"
        ) from e

    flip_map: Dict[int, int] = {}
    copy_empty_like = getattr(circuit, "copy_empty_like", None)
    if not callable(copy_empty_like):
        # Appending an X after the measurement would not flip the result.
        return circuit.copy(), flip_map

    from qbalance._named_instructions import preserve_native_instruction_names

    # Measurement twirling is only semantics-preserving for the terminal
    # measurement block when correction is represented as a final count-key
    # permutation. Mid-circuit measurements may feed classical control flow or
    # define the post-measurement quantum state, so this lightweight transform
    # intentionally leaves them unchanged.
    source = preserve_native_instruction_names(circuit)
    rng = np.random.default_rng(seed)
    data = [instruction_parts(entry) for entry in source.data]
    flipped = set()
    for index, (inst, qargs, cargs) in enumerate(data):
        should_twirl = (
            _is_measurement(inst)
            and len(qargs) == 1
            and len(cargs) == 1
            and is_terminal_measurement(data, index)
        )
        if should_twirl and rng.integers(0, 2) == 1:
            flip_map[bit_index(circuit, cargs[0])] = 1
            flipped.add(index)

    if not flipped:
        if source is not circuit:
            from qbalance.utils import _circuit_schedule, restore_circuit_schedule

            restore_circuit_schedule(source, _circuit_schedule(circuit))
            return _restore_layout(source, circuit), flip_map
        # Appending the same instructions to an empty copy clears its duration.
        qc = circuit.copy()
        for index, (inst, _, _) in enumerate(data):
            if _is_measurement(inst) and inst.name != "measure":
                # Qiskit's copy can repack a renamed native measurement.
                entry = qc.data[index]
                if entry.operation.name != inst.name:
                    qc.data[index] = entry.replace(operation=inst.copy())
        return qc, flip_map

    qc = source.copy_empty_like()
    for index, (inst, qargs, cargs) in enumerate(data):
        if index in flipped:
            qc.x(qargs[0])
        qc.append(inst, qargs, cargs)
    _clear_schedule(qc)
    return _restore_layout(qc, circuit), flip_map


def apply_measurement_untwirl_counts(
    counts: Dict[str, _CountT], flip_map: Dict[int, int]
) -> Dict[str, _CountT]:
    """Undo measurement-twirl flips on a counts or probability mapping.

    Keys are relabelled: classical bit ``c`` is the ``c``-th binary digit
    from the right, register separators are skipped and kept, and
    outcomes that become equal are summed.  Flips of classical bits the
    keys do not have are ignored.

    Args:
        counts: Counts or probabilities keyed by Qiskit bitstrings.
        flip_map: Flip map as recorded by :func:`apply_measurement_twirling`
            (sanitized with :func:`normalize_measurement_flip_map`).

    Returns:
        The untwirled mapping; ``counts`` itself when nothing is flipped.
    """
    if not flip_map:
        return counts

    normalized_flip_map = normalize_measurement_flip_map(flip_map)
    if not normalized_flip_map:
        return counts

    out: Dict[str, _CountT] = {}
    for bitstr, n in counts.items():
        b = list(bitstr)
        # Qiskit renders multiple classical registers with spaces in count keys,
        # while classical-bit indices are over the flattened register.  Count only
        # actual binary digits when mapping flat little-endian clbit indices back
        # to display positions so separators are preserved and never flipped.
        bit_positions = [idx for idx, char in enumerate(b) if char in {"0", "1"}]
        for cb, flip in normalized_flip_map.items():
            if flip:
                bit_pos_idx = len(bit_positions) - 1 - cb
                if 0 <= bit_pos_idx < len(bit_positions):
                    pos = bit_positions[bit_pos_idx]
                    b[pos] = "1" if b[pos] == "0" else "0"
        corrected = "".join(b)
        out[corrected] = out.get(corrected, 0) + n
    return out
