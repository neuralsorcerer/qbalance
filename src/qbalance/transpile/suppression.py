# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from collections.abc import Mapping
from importlib import import_module
from typing import Any, Callable, Dict, List, Optional, Tuple, TypeVar

import numpy as np

from qbalance.errors import OptionalDependencyError
from qbalance.logging import get_logger
from qbalance.utils import (
    bit_index,
    instruction_parts,
    is_terminal_measurement,
)

log = get_logger(__name__)

# Untwirling relabels keys only, so it applies to shot counts and to
# (quasi-)probabilities alike.
_CountT = TypeVar("_CountT", int, float)


def normalize_measurement_flip_map(flip_map: Any) -> Dict[int, int]:
    """Return a sanitized clbit-index to XOR-flip map.

    Measurement twirling records flips as integer clbit indices, but the
    metadata can be serialized through JSON (which stringifies keys) or built by
    user code.  Keep only non-negative integer indices with odd/truthy flip
    values and normalize every retained flip to ``1`` because correction is an
    XOR operation.
    """
    if not isinstance(flip_map, Mapping):
        return {}

    normalized: Dict[int, int] = {}
    for raw_cb, raw_flip in flip_map.items():
        try:
            cb = int(raw_cb)
            flip = int(raw_flip)
        except (TypeError, ValueError, OverflowError):
            continue
        if cb >= 0 and flip % 2:
            normalized[cb] = 1
    return normalized


def apply_pauli_twirling(
    circuit: Any, num_twirls: int = 1, seed: Optional[int] = None, target: Any = None
) -> List[Any]:
    """Return ``num_twirls`` Pauli-twirled copies of ``circuit``.

    Qiskit's ``pauli_twirl_2q_gates`` conjugates its supported gates
    (CX, CZ, ECR and iSWAP) with random Pauli pairs that preserve the
    circuit's unitary.

    Args:
        circuit: Circuit to twirl.
        num_twirls (default: 1): Number of randomized copies.
        seed (default: None): Seed of the Pauli draws.
        target (default: None): Target whose native gates the inserted
            Paulis are synthesized into.

    Returns:
        The twirled circuits, as a list even for one copy.

    Raises:
        OptionalDependencyError: If qiskit is not installed.
    """
    try:
        from qiskit.circuit import pauli_twirl_2q_gates
    except Exception as e:  # pragma: no cover
        raise OptionalDependencyError("qiskit is required for pauli twirling") from e

    out = pauli_twirl_2q_gates(circuit, seed=seed, num_twirls=num_twirls, target=target)
    if isinstance(out, list):
        return out
    return [out]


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

    # Padding needs the full sequence on one qubit. Some targets expose X
    # without Y, or support them on disjoint sets of qubits.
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
    backend cannot run all of its gates on any one qubit.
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


def build_dd_pass_manager(backend: Any, sequence: str = "XY4") -> Any:
    """Build the pass manager that pads a compiled circuit's idle time with DD.

    It unrolls gates on three or more qubits, translates to the backend's
    basis when one is known, schedules as late as possible, and fills every
    idle window with the sequence :func:`resolve_dd_sequence` picks for the
    backend.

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
        dd_pass = _make_pass(
            PadDynamicalDecoupling, target, dd_seq, target=target, dd_sequence=dd_seq
        )

    pm = PassManager()
    pm.append(Unroll3qOrMore())
    if basis:
        pm.append(BasisTranslator(SessionEquivalenceLibrary, basis))
    pm.append(schedule_pass)
    pm.append(dd_pass)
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
        if pass_name not in {"ALAPScheduleAnalysis", "PadDynamicalDecoupling"}:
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

    rng = np.random.default_rng(seed)
    flip_map: Dict[int, int] = {}

    # Measurement twirling is only semantics-preserving for the terminal
    # measurement block when correction is represented as a final count-key
    # permutation. Mid-circuit measurements may feed classical control flow or
    # define the post-measurement quantum state, so this lightweight transform
    # intentionally leaves them unchanged.
    copy_empty_like = getattr(circuit, "copy_empty_like", None)
    if callable(copy_empty_like):
        qc = copy_empty_like()
        data = [instruction_parts(entry) for entry in circuit.data]
        for index, (inst, qargs, cargs) in enumerate(data):
            should_twirl = (
                getattr(inst, "name", "") == "measure"
                and len(qargs) == 1
                and len(cargs) == 1
                and is_terminal_measurement(data, index)
            )
            if should_twirl:
                cb = bit_index(circuit, cargs[0])
                flip = int(rng.integers(0, 2))
                if flip == 1:
                    qc.x(qargs[0])
                    flip_map[cb] = flip_map.get(cb, 0) ^ 1
            qc.append(inst, qargs, cargs)
        return qc, flip_map

    # Without copy_empty_like there is no way to place an X *before* a
    # measurement: ``x()`` appends after it, where it cannot affect the
    # recorded bit, and recording a flip for it would make untwirling corrupt
    # every count.  Leave such circuit objects untwirled -- an empty flip map
    # is the only correction consistent with an unchanged circuit.
    return circuit.copy(), flip_map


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
