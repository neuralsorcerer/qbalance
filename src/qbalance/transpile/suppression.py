# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from collections.abc import Mapping
from importlib import import_module
from math import isclose, isfinite, lcm, pi
from typing import Any, Callable, Dict, List, Optional, Tuple, TypeVar

import numpy as np

from qbalance.errors import OptionalDependencyError, QBalanceError
from qbalance.logging import get_logger
from qbalance.transpile.noise_aware_layout import (
    _gate_registration_supported,
    _registered_gate_names,
)
from qbalance.utils import (
    QISKIT_MAX_SEED,
    bit_index,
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


def _gate_supported(
    operation: Any,
    qubits: tuple[int, ...],
    target: Any,
    aliases: Mapping[str, list[str]],
) -> bool:
    return any(
        _gate_registration_supported(target, name, operation, qubits)
        for name in aliases.get(operation.name, [operation.name])
    )


def _first_unsupported_gate(
    circuit: Any, target: Any, aliases: Mapping[str, list[str]]
) -> tuple[str, tuple[int, ...]] | None:
    """Find the first off-target gate, mapping nested block wires physically."""
    from qiskit.circuit import Gate

    def find(
        block: Any, physical: tuple[int, ...]
    ) -> tuple[str, tuple[int, ...]] | None:
        for entry in block.data:
            operation, qargs, _ = instruction_parts(entry)
            qubits = tuple(physical[bit_index(block, bit)] for bit in qargs)
            if (
                qubits
                and isinstance(operation, Gate)
                and not _gate_supported(operation, qubits, target, aliases)
            ):
                return operation.name, qubits
            for child in getattr(operation, "blocks", None) or ():
                unsupported = find(child, qubits)
                if unsupported is not None:
                    return unsupported
        return None

    return find(circuit, tuple(range(circuit.num_qubits)))


def _realize_fixed_x(
    circuit: Any, target: Any, aliases: Mapping[str, list[str]]
) -> Any:
    """Realize off-target X gates with native RX rotations."""
    if "rx" not in aliases:
        return circuit

    from qiskit.circuit.library import RXGate, XGate

    half = RXGate(pi / 2)
    full = RXGate(pi)
    # The basis translator already handles full-angle rotations registered as rx.
    canonical_rx = {"rx": [name for name in aliases["rx"] if name == "rx"]}

    def rewrite(block: Any, physical: tuple[int, ...]) -> Any:
        instructions: list[Any] = []
        phase = 0.0
        changed = False
        for entry in block.data:
            operation, qargs, _ = instruction_parts(entry)
            qubits = tuple(physical[bit_index(block, bit)] for bit in qargs)
            if (
                isinstance(operation, XGate)
                and not _gate_supported(operation, qubits, target, aliases)
                and not _gate_supported(full, qubits, target, canonical_rx)
            ):
                rotations: tuple[Any, ...]
                if _gate_supported(full, qubits, target, aliases):
                    rotations = (full,)
                elif _gate_supported(half, qubits, target, aliases):
                    rotations = (half, half)
                else:
                    rotations = ()
                if rotations:
                    # RX(π) and RX(π/2) squared are both -iX.
                    instructions.extend(entry.replace(operation=rx) for rx in rotations)
                    phase += pi / 2
                    changed = True
                    continue
            blocks = getattr(operation, "blocks", None)
            if blocks:
                children = [rewrite(child, qubits) for child in blocks]
                if any(
                    new is not old for new, old in zip(children, blocks, strict=True)
                ):
                    entry = entry.replace(operation=operation.replace_blocks(children))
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


def _target_alias_passes(target: Any) -> tuple[list[Any], list[Any]]:
    """Let Qiskit's name-based passes see already native, aliased gates."""
    aliases = {
        native: names
        for native, names in _registered_gate_names(target).items()
        if any(name != native for name in names)
    }
    if not aliases:
        return [], []

    from qbalance.transpile._target_aliases import TargetGateNames

    return [TargetGateNames(target, aliases)], [TargetGateNames()]


def build_twirl_translator(basis: list[str], target: Any = None) -> Any:
    """Build a target translator with exact equivalences for sparse Pauli bases."""
    from qiskit import QuantumCircuit
    from qiskit.circuit import EquivalenceLibrary
    from qiskit.circuit.equivalence_library import SessionEquivalenceLibrary
    from qiskit.circuit.library import IGate, XGate, YGate, ZGate
    from qiskit.transpiler import PassManager
    from qiskit.transpiler.passes import BasisTranslator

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
    x_from_sx = QuantumCircuit(1)
    x_from_sx.sx(0)
    x_from_sx.sx(0)
    library.add_equivalence(XGate(), x_from_sx)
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
    return PassManager(
        [*aliases, BasisTranslator(library, basis, target=target), *restore]
    )


def translate_twirled_instances(
    instances: list[Any], target: Any, *, transform: str
) -> list[Any]:
    """Synthesize and verify off-target gates in the given physical circuits."""
    if not callable(getattr(target, "instruction_supported", None)):
        return instances

    aliases = _registered_gate_names(target)
    translator = None
    for index, instance in enumerate(instances):
        if _first_unsupported_gate(instance, target, aliases) is None:
            continue
        rewritten = _realize_fixed_x(instance, target, aliases)
        if rewritten is not instance:
            instance = rewritten
            if _first_unsupported_gate(instance, target, aliases) is None:
                instances[index] = instance
                continue
        if translator is None:
            translator = build_twirl_translator(sorted(target.operation_names), target)
        try:
            translated = translator.run(instance)
        except Exception as exc:
            raise QBalanceError(f"Could not translate {transform}: {exc}") from exc
        unsupported = _first_unsupported_gate(translated, target, aliases)
        if unsupported is not None:
            name, qubits = unsupported
            raise QBalanceError(f"{transform} uses unsupported {name!r} on {qubits}")
        if getattr(translated, "_layout", None) is None:
            translated._layout = getattr(instance, "_layout", None)
        instances[index] = translated
    return instances


def apply_pauli_twirling(
    circuit: Any, num_twirls: int = 1, seed: Optional[int] = None, target: Any = None
) -> List[Any]:
    """Return ``num_twirls`` Pauli-twirled copies of ``circuit``.

    Qiskit's ``pauli_twirl_2q_gates`` conjugates its supported gates
    (CX, CZ, ECR and iSWAP) with random Pauli pairs that preserve the
    circuit's unitary.

    Args:
        circuit: Circuit to twirl.
        num_twirls (default: 1): Positive number of randomized copies.
        seed (default: None): Unsigned 64-bit integer seed of the Pauli draws.
        target (default: None): Target whose native gates the inserted
            Paulis are synthesized into.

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

    out = pauli_twirl_2q_gates(circuit, seed=seed, num_twirls=num_twirls, target=target)
    instances = out if isinstance(out, list) else [out]
    instances = translate_twirled_instances(instances, target, transform="Pauli twirl")
    for instance in instances:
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


def _aligned_pulse_duration(length: float, dt: float, alignment: int) -> bool:
    """Whether Qiskit can pad with this duration without rounding or misalignment."""
    ticks = length / dt
    if not isfinite(ticks):
        return False
    samples = round(ticks)
    # Qiskit warns when converting a pulse duration changes it by more than
    # one femtosecond. Its padding pass also assumes pulse lengths align.
    return (
        samples > 0
        and samples % alignment == 0
        and isclose(length, samples * dt, rel_tol=0.0, abs_tol=1e-15)
    )


def _target_dd_qubits(target: Any, pulse_names: set[str]) -> list[int] | None:
    """Find physical qubits with delay support and timing for every DD pulse."""
    supports = getattr(target, "instruction_supported", None)
    num_qubits = getattr(target, "num_qubits", None)
    get_durations = getattr(target, "durations", None)
    if not callable(supports) or num_qubits is None or not callable(get_durations):
        return None

    from qiskit.transpiler.exceptions import TranspilerError

    durations = get_durations()
    dt = durations.dt
    alignment = getattr(target, "pulse_alignment", 1)
    if dt is None or not isfinite(dt) or dt <= 0 or alignment <= 0:
        return []

    eligible = []
    for q in range(num_qubits):
        if not all(
            supports(operation_name=name, qargs=(q,))
            for name in pulse_names | {"delay"}
        ):
            continue
        try:
            lengths = [durations.get(name, q, unit="s") for name in pulse_names]
        except TranspilerError:
            continue
        if all(_aligned_pulse_duration(length, dt, alignment) for length in lengths):
            eligible.append(q)
    return eligible


def _compatible_dd_sequence(
    dd_seq: List[Any], supported_ops: set[str], target: Any = None
) -> List[Any]:
    """Return a DD sequence that can be represented by the target basis."""
    if not supported_ops:
        return dd_seq

    instruction_supported = getattr(target, "instruction_supported", None)
    num_qubits = getattr(target, "num_qubits", None)

    def supported(gates: List[Any]) -> bool:
        names = {_gate_name(gate) for gate in gates}
        if not names <= supported_ops:
            return False
        timed_qubits = _target_dd_qubits(target, names)
        if timed_qubits is not None:
            return bool(timed_qubits)
        if not callable(instruction_supported) or num_qubits is None:
            return True
        return any(
            all(
                instruction_supported(operation_name=name, qargs=(q,)) for name in names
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


def resolve_dd_sequence(backend: Any, sequence: str = "XY4") -> List[Any]:
    """Return the DD gates ``build_dd_pass_manager`` pads idle time with.

    The requested sequence is replaced by a fully supported echo when the
    backend cannot schedule all of its gates on any one qubit.
    """
    dd_seq = _dd_sequence(sequence)
    target = getattr(backend, "target", None)
    if target is None:
        return _compatible_dd_sequence(dd_seq, _backend_basis_gates(backend))
    return _compatible_dd_sequence(dd_seq, _operation_names(target), target)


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


def _append_timing_alignment(pass_manager: Any, target: Any) -> None:
    """Align scheduled operations, checking acquisition times separately."""
    pulse_alignment = getattr(target, "pulse_alignment", 1)
    acquire_alignment = getattr(target, "acquire_alignment", 1)
    if pulse_alignment == acquire_alignment == 1:
        return

    from qiskit.passmanager import ConditionalController
    from qiskit.transpiler.passes import ConstrainedReschedule

    from qbalance.transpile._dd_padding import RepairScheduledOverlaps

    pass_manager.append(ConstrainedReschedule(target=target))
    if pulse_alignment != acquire_alignment:

        def misaligned_acquisition(properties: Any) -> bool:
            return any(
                node.name in {"measure", "reset"} and start % acquire_alignment
                for node, start in properties["node_start_time"].items()
            )

        # Some Qiskit versions use pulse alignment for acquisition operations.
        # Use a grid satisfying both constraints only when acquisition stays off-grid.
        common_alignment = lcm(pulse_alignment, acquire_alignment)
        strict = ConstrainedReschedule(
            acquire_alignment=common_alignment,
            pulse_alignment=common_alignment,
            target=target,
        )
        strict.acquire_align = strict.pulse_align = common_alignment
        pass_manager.append(
            ConditionalController(strict, condition=misaligned_acquisition)
        )

    pass_manager.append(RepairScheduledOverlaps(target))


def build_timing_pass_manager(target: Any) -> Any:
    """Rebuild a physical circuit's schedule after twirling changes it."""
    from qiskit.transpiler import PassManager
    from qiskit.transpiler.passes import ALAPScheduleAnalysis, PadDelay

    aliases, restore = _target_alias_passes(target)
    manager = PassManager([*aliases, ALAPScheduleAnalysis(target=target)])
    _append_timing_alignment(manager, target)
    manager.append([PadDelay(target=target), *restore])
    return manager


def build_dd_pass_manager(backend: Any, sequence: str = "XY4") -> Any:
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

    dd_seq = resolve_dd_sequence(backend, sequence)

    # Qiskit recommends scheduling first, then padding idle intervals with the
    # requested DD sequence.  Modern Qiskit scheduler/padding passes accept a
    # Target (or InstructionDurations), not a Backend object.  Passing the
    # Backend positionally makes the scheduler treat it as an iterable duration
    # table and fails for BackendV2 implementations such as GenericBackendV2.
    target = getattr(backend, "target", None)
    if target is None:
        # Older backends may only expose a basis-gate list.  Keep translator
        # behavior when a basis is available; otherwise skip translation rather
        # than constructing a guaranteed-invalid empty-basis translator.
        basis = sorted(_backend_basis_gates(backend))
        durations = _backend_instruction_durations(backend)
        schedule_pass = _make_pass(ALAPScheduleAnalysis, durations, durations=durations)
        dd_pass = _make_pass(
            PadDynamicalDecoupling,
            durations,
            dd_seq,
            durations=durations,
            dd_sequence=dd_seq,
        )
    else:
        basis = sorted(_operation_names(target))
        schedule_pass = _make_pass(ALAPScheduleAnalysis, target, target=target)
        qubits = _target_dd_qubits(target, {_gate_name(gate) for gate in dd_seq})
        if qubits == []:
            raise QBalanceError("No target qubit can schedule the DD sequence")
        padding_options = {} if qubits is None else {"qubits": qubits}
        pad = PadDynamicalDecoupling
        if getattr(target, "pulse_alignment", 1) > 1:
            from qbalance.transpile._dd_padding import PadAlignedDynamicalDecoupling

            pad = PadAlignedDynamicalDecoupling
        dd_pass = _make_pass(
            pad,
            target,
            dd_seq,
            target=target,
            dd_sequence=dd_seq,
            **padding_options,
        )

    aliases, restore = _target_alias_passes(target)
    pm = PassManager()
    if aliases:
        pm.append(aliases)
    pm.append(Unroll3qOrMore(target=target, basis_gates=basis or None))
    if basis:
        pm.append(BasisTranslator(SessionEquivalenceLibrary, basis, target=target))
    pm.append(schedule_pass)
    if target is not None:
        _append_timing_alignment(pm, target)
    pm.append(dd_pass)
    if restore:
        pm.append(restore)
    return pm


def run_dd_pass_manager(
    pass_manager: Any, circuit: Any, sequence: List[Any]
) -> Tuple[Any, bool]:
    """Schedule and pad one circuit, and report whether DD added any pulses."""
    pulse_names = {_gate_name(gate) for gate in sequence}
    before: int | None = None
    applied = False

    def observe_padding(**kwargs: Any) -> None:
        nonlocal before, applied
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

    # Measurement twirling is only semantics-preserving for the terminal
    # measurement block when correction is represented as a final count-key
    # permutation. Mid-circuit measurements may feed classical control flow or
    # define the post-measurement quantum state, so this lightweight transform
    # intentionally leaves them unchanged.
    rng = np.random.default_rng(seed)
    data = [instruction_parts(entry) for entry in circuit.data]
    flipped = set()
    for index, (inst, qargs, cargs) in enumerate(data):
        should_twirl = (
            getattr(inst, "name", "") == "measure"
            and len(qargs) == 1
            and len(cargs) == 1
            and is_terminal_measurement(data, index)
        )
        if should_twirl and rng.integers(0, 2) == 1:
            flip_map[bit_index(circuit, cargs[0])] = 1
            flipped.add(index)

    if not flipped:
        # Appending the same instructions to an empty copy clears its duration.
        return circuit.copy(), flip_map

    qc = copy_empty_like()
    for index, (inst, qargs, cargs) in enumerate(data):
        if index in flipped:
            qc.x(qargs[0])
        qc.append(inst, qargs, cargs)
    _clear_schedule(qc)
    return qc, flip_map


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
