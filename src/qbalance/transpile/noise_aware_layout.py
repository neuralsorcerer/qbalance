# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import operator
from collections import Counter
from functools import lru_cache
from itertools import combinations, islice
from math import expm1, inf, log1p, pi
from typing import (
    Any,
    Callable,
    Collection,
    Dict,
    Iterable,
    Iterator,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
    TypeVar,
)

import numpy as np

from qbalance._named_instructions import native_instruction_name
from qbalance.logging import get_logger
from qbalance.utils import (
    _is_operation,
    bit_index,
    control_flow_cost,
    executable_instruction_parts,
    instruction_parts,
)

log = get_logger(__name__)


def _backend_target(backend: Any) -> Any:
    """Return the BackendV2 transpiler target when one is exposed."""
    return getattr(backend, "target", None)


def _physical_qubit_count(
    backend: Any, target: Any, *, strict: bool = False
) -> int | None:
    """Read the placement width, propagating configuration errors in strict mode."""
    from qiskit.providers import BackendV2

    # The inherited BackendV2 property reads target.num_qubits. Use the
    # available Target directly in that case, as some providers rebuild it.
    if (
        isinstance(backend, BackendV2)
        and type(backend).num_qubits is BackendV2.num_qubits
    ):
        width = getattr(target, "num_qubits", None)
    else:
        width = getattr(backend, "num_qubits", None)
        if width is None:
            width = getattr(target, "num_qubits", None)
    if width is None:
        try:
            configuration = getattr(backend, "configuration", None)
            if callable(configuration):
                width = getattr(configuration(), "num_qubits", None)
        except Exception:
            if strict:
                raise
    return operator.index(width) if width is not None else None


def _target_instruction_error(
    target: Any, name: str, qubits: tuple[int, ...]
) -> Optional[float]:
    """Read an instruction error rate from a BackendV2 target, best effort."""
    if target is None:
        return None
    try:
        properties_map = target[name]
        props = properties_map.get(qubits, properties_map.get(None))
        if props is None:
            return None
        return _coerce_error_rate(getattr(props, "error", None))
    except Exception:
        return None


def _target_qubit_property(target: Any, q: int, attr: str) -> Optional[float]:
    """Read a per-qubit property (e.g. t1/t2) from a BackendV2 target."""
    if target is None:
        return None
    try:
        qubit_properties = getattr(target, "qubit_properties", None)
        if qubit_properties is None:
            return None
        return _coerce_finite_float(getattr(qubit_properties[q], attr, None))
    except Exception:
        return None


def _safe_get_qubit_readout_error(
    backend: Any, q: int, *, aliases: list[str] | None = None
) -> Optional[float]:
    """Return qubit ``q``'s calibrated readout error, clipped to [0, 1], or ``None``.

    Use the canonical calibration or, when requested, the selected alias's
    calibration before consulting legacy readout properties.
    """
    target = _backend_target(backend)
    error = _target_instruction_error(target, "measure", (q,))
    if error is not None or aliases:
        from qiskit.circuit import Measure
        from qiskit.transpiler import Target

        measurement = Measure()
        if error is not None and (
            not isinstance(target, Target)
            or _gate_registration_supported(target, "measure", measurement, (q,))
        ):
            return error
        if (
            aliases
            and (registration := _target_gate_alias(target, measurement, (q,), aliases))
            is not None
        ):
            error = _target_instruction_error(target, registration, (q,))
            if error is not None:
                return error
    return _legacy_qubit_readout_error(backend, q)


def _legacy_qubit_readout_error(backend: Any, q: int) -> Optional[float]:
    """Read a qubit's readout error without consulting Target registrations."""
    try:
        props = backend.properties()
        if props is None:
            return None
        # Qiskit properties: readout_error in qubit properties
        qprops = props.qubits[q]
        for item in qprops:
            if getattr(item, "name", None) == "readout_error":
                return _coerce_error_rate(item.value)
    except Exception:
        return None
    return None


def _safe_get_coherence_time(backend: Any, q: int, name: str) -> Optional[float]:
    """Return a target coherence time or convert a legacy calibration to seconds."""
    value = _target_qubit_property(_backend_target(backend), q, name.lower())
    if value is not None:
        return value

    try:
        props = backend.properties()
        if props is None:
            return None
        for item in props.qubits[q]:
            if getattr(item, "name", None) != name:
                continue
            value = _coerce_finite_float(item.value)
            unit = (getattr(item, "unit", None) or "").strip().replace("μ", "µ")
            if value is None or not unit:
                # Some legacy providers already report seconds without a unit.
                return value
            if len(unit) > 2 or not unit.endswith("s"):
                return None
            from qiskit.utils.units import apply_prefix

            return _coerce_finite_float(apply_prefix(value, unit))
    except Exception:
        return None
    return None


def _safe_get_t1(backend: Any, q: int) -> Optional[float]:
    """Return qubit ``q``'s calibrated T1, or ``None`` when unavailable."""
    return _safe_get_coherence_time(backend, q, "T1")


def _safe_get_t2(backend: Any, q: int) -> Optional[float]:
    """Return qubit ``q``'s calibrated T2, or ``None`` when unavailable."""
    return _safe_get_coherence_time(backend, q, "T2")


def _registered_gate_names(target: Any) -> dict[str, list[str]]:
    """Group registrations by gate name, with specific parameters first."""
    operation_names = getattr(target, "operation_names", ())
    operation_from_name = getattr(target, "operation_from_name", None)
    if not callable(operation_from_name) or not callable(
        getattr(target, "instruction_supported", None)
    ):
        return {}

    registrations: dict[str, list[tuple[int, bool, str]]] = {}
    for target_name in (
        operation_names() if callable(operation_names) else operation_names
    ):
        try:
            operation = operation_from_name(target_name)
        except Exception:
            continue
        name = native_instruction_name(operation) or getattr(operation, "name", None)
        if isinstance(name, str):
            generality = sum(
                bool(getattr(parameter, "parameters", ()))
                for parameter in getattr(operation, "params", ())
            )
            registrations.setdefault(name, []).append(
                (generality, target_name != name, target_name)
            )
    return {
        name: [target_name for _, _, target_name in sorted(alternatives)]
        for name, alternatives in registrations.items()
    }


def _gate_registration_supported(
    target: Any, name: str, instruction: Any, qubits: tuple[int, ...] | None
) -> bool:
    # Some Qiskit versions check parameters separately from physical support.
    supports = target.instruction_supported
    if not supports(operation_name=name, qargs=qubits):
        return False
    # An empty parameter list can be interpreted as skipping parameter checks.
    get_operation = getattr(target, "operation_from_name", None)
    if callable(get_operation):
        from qbalance.transpile._target_operations import (
            _is_fixed_array_gate,
            target_registration_matches,
        )

        registered = get_operation(name)
        if not target_registration_matches(instruction, name, registered):
            return False
        parameters = getattr(registered, "params", None)
        if isinstance(parameters, (list, tuple)):
            if len(parameters) != len(instruction.params):
                return False
            if parameters and isinstance(parameters[0], np.ndarray):
                from qiskit.circuit.library import HamiltonianGate

                # Qiskit's scalar parameter lookup rejects ndarray parameters.
                # The identity check above compares these gates' actual parameters.
                if _is_fixed_array_gate(registered):
                    return True
                if getattr(registered, "base_class", None) is HamiltonianGate:
                    has_bounds = getattr(target, "gate_has_angle_bounds", None)
                    if not callable(has_bounds) or not has_bounds(name):
                        return True
                    from qiskit.circuit import ParameterExpression

                    time = instruction.params[1]
                    if isinstance(time, ParameterExpression) and time.parameters:
                        return True
                    # Only the scalar evolution time can have an angle bound.
                    return all(
                        target.supported_angle_bound(name, [limit, float(time)])
                        for limit in (-inf, inf)
                    )
    return bool(
        not instruction.params
        or supports(operation_name=name, qargs=qubits, parameters=instruction.params)
    )


def _target_gate_alias(
    target: Any,
    instruction: Any,
    qubits: tuple[int, ...],
    names: list[str],
    *,
    calibrate: bool = False,
) -> str | None:
    """Use an alias needed for support or prefer its calibration for scheduling."""
    native = instruction.name
    if not names or names == [native]:
        return None
    supported = [
        name
        for name in names
        if _gate_registration_supported(target, name, instruction, qubits)
    ]
    if not supported:
        return None

    # Target durations are indexed by registration name and physical qubits.
    # The registrations are sorted by specificity, with the canonical name
    # first among otherwise equivalent registrations.
    preferred = native if native in supported else supported[0]
    if calibrate:
        for name in supported:
            properties = target[name]
            if any(
                getattr(properties.get(qargs), "duration", None) is not None
                for qargs in (qubits, None)
            ):
                preferred = name
                break
    return preferred if preferred != native else None


def _uses_canonical_u_registration(
    target: Any, instruction: Any, qubits: tuple[int, ...]
) -> bool:
    """Check whether a literal U dispatches the canonical target registration."""
    if getattr(instruction, "name", "") != "u" or not callable(
        getattr(target, "instruction_supported", None)
    ):
        return False
    from qiskit.circuit.library import UGate

    return (
        isinstance(instruction, UGate)
        and instruction.base_class is UGate
        and _gate_registration_supported(target, "u", instruction, qubits)
    )


def _matched_target_gate_error(
    target: Any,
    instruction: Any,
    qubits: tuple[int, ...],
    names: list[str] | None,
    *,
    use_emitted_names: bool,
) -> Optional[float]:
    """Resolve calibration by operation, parameters and ordered physical qubits."""
    native = getattr(instruction, "name", "")
    if (
        use_emitted_names
        and callable(getattr(target, "instruction_supported", None))
        and _gate_registration_supported(target, native, instruction, qubits)
    ):
        return _target_instruction_error(target, native, qubits)
    if names and _uses_canonical_u_registration(target, instruction, qubits):
        return _target_instruction_error(target, native, qubits)
    if (
        names
        and native in ("cx", "cx_o0", "swap")
        and callable(getattr(target, "instruction_supported", None))
    ):
        from qiskit.circuit.library import CXGate, SwapGate

        if (
            isinstance(instruction, (CXGate, SwapGate))
            and instruction.base_class in (CXGate, SwapGate)
            and _gate_registration_supported(target, native, instruction, qubits)
        ):
            return _target_instruction_error(target, native, qubits)
    if not names:
        if not callable(getattr(target, "operation_from_name", None)) or not callable(
            getattr(target, "instruction_supported", None)
        ):
            return _target_instruction_error(target, native, qubits)
        names = [native]
    elif native not in names:
        names = [native, *names]
        registered_names = target.operation_names
        if callable(registered_names):
            registered_names = registered_names()
        if native in registered_names:
            from qbalance.transpile._target_operations import target_alias_source

            if (
                target_alias_source(
                    instruction, native, target.operation_from_name(native)
                )
                is not None
            ):
                # The emitted gate dispatches this registration even when
                # another spelling has a calibration and this one does not.
                names = [native]
    for name in names:
        if _gate_registration_supported(target, name, instruction, qubits):
            error = _target_instruction_error(target, name, qubits)
            if error is not None:
                return error
    return None


def _legacy_gate_error(
    backend: Any, gate: str, qubits: tuple[int, ...]
) -> Optional[float]:
    """Read an instruction error from legacy backend properties, best effort."""
    try:
        props = backend.properties()
        if props is None:
            return None
        return _coerce_error_rate(props.gate_error(gate, list(qubits)))
    except Exception:
        return None


def _coerce_finite_float(value: Any) -> Optional[float]:
    """Return a finite float, or None when the value is not usable."""
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not np.isfinite(number):
        return None
    return number


def _coerce_error_rate(value: Any) -> Optional[float]:
    """Return a finite probability-like error rate clipped to [0, 1]."""
    try:
        rate = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not np.isfinite(rate):
        return None
    return float(np.clip(rate, 0.0, 1.0))


def estimate_circuit_error(
    backend: Any, circuit: Any, *, use_emitted_names: bool | None = None
) -> float:
    """Return the probability that at least one instruction of ``circuit`` fails.

    That is ``1 - prod(1 - e_i)`` over the instructions one shot executes,
    with ``e_i`` the backend's calibrated error for the instruction on its
    qubits.  An instruction without calibration data counts as 1e-3 (one
    qubit or three or more), 1e-2 (two qubits), or 2e-2 (a measurement).
    A control-flow instruction is priced by the
    instructions its blocks run on the instruction's qubits. Static loops may
    stop on a guaranteed break. Literal conditions select a branch, and
    dynamic branches use their costliest possible path. A reachable
    ``while_loop`` or ``box`` body is priced once. Barriers and other
    directives are not billed, and idle decoherence is not modelled.

    Args:
        backend: Backend whose calibration data prices the instructions.
        circuit: Circuit compiled for ``backend``.
        use_emitted_names: Prefer the registration emitted by the compiler.
            The default enables this for circuits that carry a transpile layout.

    Returns:
        The estimate, in ``[0, 1]``; 1.0 when the circuit cannot be read.
    """
    try:
        target = _backend_target(backend)
        if use_emitted_names is None:
            use_emitted_names = getattr(circuit, "layout", None) is not None
        log_survival = _log_survival(
            backend,
            target,
            circuit,
            lambda qubit: bit_index(circuit, qubit),
            _registered_gate_names(target),
            use_emitted_names=use_emitted_names,
        )
    except Exception:
        return 1.0
    if np.isnan(log_survival) or log_survival > 0.0:
        return 1.0
    return max(0.0, -expm1(log_survival))


def _repeated_log_survival(log_survival: float, times: int) -> float:
    """Log survival of a block run ``times`` times."""
    return log_survival * times if times else 0.0


def _worst_log_survival(log_survivals: Iterable[float]) -> float:
    """Log survival of the riskiest of several branches."""
    return min(log_survivals)


def _log_survival(
    backend: Any,
    target: Any,
    circuit: Any,
    physical: Callable[[Any], int],
    registered_names: dict[str, list[str]],
    *,
    use_emitted_names: bool,
) -> float:
    """Log probability that no instruction fails (``sum(log1p(-e_i))``).

    ``physical`` maps a qubit of ``circuit`` to the backend qubit it runs on;
    a control-flow block's qubits are its instruction's, in order.
    """
    from qiskit.circuit import Measure, Operation

    total_log_survival = 0.0
    for inst, qargs, _ in executable_instruction_parts(
        circuit.data, resolve_literals=True
    ):
        if not _is_operation(inst):
            continue
        name = getattr(inst, "name", "")
        outer = tuple(physical(qubit) for qubit in qargs)

        def block_survival(block: Any, outer: tuple[int, ...] = outer) -> float:
            return _log_survival(
                backend,
                target,
                block,
                lambda block_bit: outer[bit_index(block, block_bit)],
                registered_names,
                use_emitted_names=use_emitted_names,
            )

        nested = control_flow_cost(
            inst,
            block_survival,
            repeat=_repeated_log_survival,
            worst=_worst_log_survival,
        )
        if nested is not None:
            total_log_survival += nested
        elif (
            name == "measure"
            and len(qargs) == 1
            and (isinstance(inst, Measure) or not isinstance(inst, Operation))
        ):
            e = _safe_get_qubit_readout_error(backend, outer[0])
            if e is None:
                e = 0.02
            total_log_survival += _instruction_log_survival(e)
        elif qargs:
            e = _matched_target_gate_error(
                target,
                inst,
                outer,
                registered_names.get(name),
                use_emitted_names=use_emitted_names,
            )
            if e is None:
                e = _legacy_gate_error(backend, name, outer)
            if len(qargs) == 1 and isinstance(inst, Measure):
                if e is None:
                    e = _legacy_qubit_readout_error(backend, outer[0])
                fallback = 0.02
            else:
                fallback = 0.01 if len(qargs) == 2 else 0.001
            total_log_survival += _instruction_log_survival(
                fallback if e is None else e
            )
    return total_log_survival


def _instruction_log_survival(error: float) -> float:
    """Log survival of one instruction, including a certain failure."""
    return float("-inf") if error == 1.0 else log1p(-error)


# Weight of each median-normalized coherence time in the physical-qubit score.
# A qubit at twice the median T1 gains 0.001, the order of a 0.1% readout
# error difference, so coherence separates qubits of similar readout quality
# without overriding a real readout advantage.
_COHERENCE_WEIGHT = 1e-3


def _fill_missing_with_median(
    values: list[Optional[float]], *, fallback: float
) -> np.ndarray:
    """Replace missing entries with the median of the reported ones."""
    reported = [v for v in values if v is not None]
    neutral = float(np.median(reported)) if reported else fallback
    return np.asarray([neutral if v is None else v for v in values], dtype=float)


def _relative_to_median(values: list[Optional[float]]) -> np.ndarray:
    """Return values divided by their median; missing or unusable ones map to 1."""
    reported = [v for v in values if v is not None and v > 0.0]
    if not reported:
        return np.ones(len(values), dtype=float)
    median = float(np.median(reported))
    return np.asarray(
        [v / median if v is not None and v > 0.0 else 1.0 for v in values],
        dtype=float,
    )


# A qubit pair that is not coupled is bridged by routing: one SWAP -- three
# two-qubit gates -- per extra hop, per interaction.
_SWAP_GATE_COUNT = 3.0
# Compare up to this many reachable placements grown from promising starts.
_MAX_REACHABLE_LAYOUTS = 24
_MAX_ORDERED_LAYOUT_STATES = 100_000
_DEFAULT_EDGE_ERROR = 0.01
# IBM calibration snapshots report an out-of-service coupler with error 1.0.
_BROKEN_EDGE_ERROR = 1.0


def _coupling_adjacency(backend: Any, num_physical: int) -> Optional[List[Set[int]]]:
    """Undirected adjacency of the backend's coupling map, or None if unconstrained."""
    cmap = getattr(backend, "coupling_map", None)
    if cmap is None:
        build = getattr(_backend_target(backend), "build_coupling_map", None)
        if callable(build):
            try:
                cmap = build()
            except Exception:
                cmap = None
    if cmap is None:
        return None
    get_edges = getattr(cmap, "get_edges", None)
    try:
        edges = list(get_edges() if callable(get_edges) else cmap)
    except Exception:
        return None
    adjacency: List[Set[int]] = [set() for _ in range(num_physical)]
    for edge in edges:
        a, b = (int(q) for q in edge)
        if a != b and 0 <= a < num_physical and 0 <= b < num_physical:
            adjacency[a].add(b)
            adjacency[b].add(a)
    return adjacency if any(adjacency) else None


def _hop_distances(adjacency: List[Set[int]]) -> np.ndarray:
    """All-pairs hop distance on the coupling graph (inf when disconnected).

    The result is cached per graph and returned read-only.
    """
    return _cached_hop_distances(tuple(tuple(sorted(edges)) for edges in adjacency))


@lru_cache(maxsize=16)
def _cached_hop_distances(adjacency: tuple[tuple[int, ...], ...]) -> np.ndarray:
    """Share read-only distances across concurrent compiles of one graph."""
    dist = _compute_hop_distances(adjacency)
    dist.setflags(write=False)
    return dist


def _compute_hop_distances(adjacency: Sequence[Iterable[int]]) -> np.ndarray:
    """Breadth-first all-pairs hop distance (inf when disconnected)."""
    size = len(adjacency)
    dist = np.full((size, size), np.inf)
    for source in range(size):
        dist[source, source] = 0.0
        frontier = [source]
        hops = 0.0
        while frontier:
            hops += 1.0
            following = []
            for node in frontier:
                for neighbor in adjacency[node]:
                    if dist[source, neighbor] == np.inf:
                        dist[source, neighbor] = hops
                        following.append(neighbor)
            frontier = following
    return dist


def _edge_calibrations(
    backend: Any, adjacency: List[Set[int]]
) -> tuple[dict[tuple[int, int], float], set[tuple[int, int]]]:
    """Find the best errors and edges with both broken and uncalibrated pulses."""
    target = _backend_target(backend)
    registrations = []
    if target is not None:
        for name in getattr(target, "operation_names", ()):
            try:
                operation = target.operation_from_name(name)
                if getattr(operation, "num_qubits", None) == 2:
                    registrations.append(target[name])
            except Exception:
                continue
    errors: dict[tuple[int, int], float] = {}
    mixed_edges: set[tuple[int, int]] = set()
    for a, neighbors in enumerate(adjacency):
        for b in neighbors:
            if b < a:
                continue
            known = []
            uncalibrated = False
            for properties in registrations:
                for pair in ((a, b), (b, a)):
                    if pair not in properties and None not in properties:
                        continue
                    pulse = properties.get(pair, properties.get(None))
                    error = _coerce_error_rate(getattr(pulse, "error", None))
                    if error is None:
                        uncalibrated = True
                    else:
                        known.append(error)
            if known:
                best = min(known)
                if best >= _BROKEN_EDGE_ERROR and uncalibrated:
                    # Another registered pulse can use the edge even though
                    # every available error calibration marks a failure.
                    mixed_edges.add((a, b))
                else:
                    errors[(a, b)] = best
    return errors, mixed_edges


def _usable_adjacency(
    adjacency: List[Set[int]], edge_errors: Dict[Tuple[int, int], float]
) -> List[Set[int]]:
    """Return ``adjacency`` without the couplers calibrated as broken.

    A broken coupler cannot carry an interaction, so it must not count as a
    connection either: otherwise two qubits across it look adjacent, and a
    pair two hops apart through it looks one SWAP away.  When every coupler is
    broken there is nothing better to plan with, and ``adjacency`` is kept.
    """
    usable = [set(neighbors) for neighbors in adjacency]
    for (a, b), error in edge_errors.items():
        if error >= _BROKEN_EDGE_ERROR:
            usable[a].discard(b)
            usable[b].discard(a)
    return usable if any(usable) else adjacency


def target_without_broken_couplers(backend: Any) -> Any:
    """Prune broken couplers and keep uncalibrated pulses available."""
    from qiskit.transpiler import Target

    target = _backend_target(backend)
    if type(target) is not Target or target.num_qubits is None:
        return None
    # Target exposes bound checks but no public way to read and copy the bounds.
    if getattr(target, "has_angle_bounds", lambda: False)():
        return None
    adjacency = _coupling_adjacency(backend, target.num_qubits)
    if adjacency is None:
        return None
    errors, mixed_edges = _edge_calibrations(backend, adjacency)
    usable = _usable_adjacency(adjacency, errors)
    removed = {
        (a, b)
        for a, (original, remaining) in enumerate(zip(adjacency, usable, strict=True))
        for b in original - remaining
    }
    if not removed and not mixed_edges:
        return None

    filtered = Target(
        description=target.description,
        num_qubits=target.num_qubits,
        dt=target.dt,
        granularity=target.granularity,
        min_length=target.min_length,
        pulse_alignment=target.pulse_alignment,
        acquire_alignment=target.acquire_alignment,
        qubit_properties=target.qubit_properties,
        concurrent_measurements=target.concurrent_measurements,
    )
    for name in target.operation_names:
        operation = target.operation_from_name(name)
        if isinstance(operation, type):
            filtered.add_instruction(operation, name=name)
            continue
        properties = dict(target[name])
        if operation.num_qubits == 2:
            properties = {
                qubits: data
                for qubits, data in properties.items()
                if qubits not in removed
                and not (
                    qubits is not None
                    and tuple(sorted(qubits)) in mixed_edges
                    and _coerce_error_rate(getattr(data, "error", None))
                    == _BROKEN_EDGE_ERROR
                )
            }
            if not properties:
                continue
        filtered.add_instruction(operation, properties, name=name)
    return filtered


_WeightKey = TypeVar("_WeightKey")


def _repeated_weights(
    weights: dict[_WeightKey, float], times: int
) -> dict[_WeightKey, float]:
    """Pair weights of a block run ``times`` times."""
    return {pair: weight * times for pair, weight in weights.items() if times}


def _heaviest_weights(
    branches: Iterable[dict[_WeightKey, float]],
) -> dict[_WeightKey, float]:
    """Per pair, the heaviest of several branches' weights.

    Whichever branch runs, its interactions must be accommodated, so every
    pair any branch uses keeps the largest weight a branch gives it.
    """
    combined: dict[_WeightKey, float] = {}
    for weights in branches:
        for pair, weight in weights.items():
            combined[pair] = max(combined.get(pair, 0.0), weight)
    return combined


def _pair_weights(
    circuit: Any, logical: Callable[[Any], int]
) -> Dict[Tuple[int, int], float]:
    """Interaction count per pair of logical qubits (``a < b``) in ``circuit``.

    ``logical`` maps a qubit of ``circuit`` to its logical index; a
    control-flow block's qubits are its instruction's, in order.
    """
    weights: Dict[Tuple[int, int], float] = {}
    for inst, qargs, _ in executable_instruction_parts(
        circuit.data, resolve_literals=True
    ):
        if not _is_operation(inst):
            continue
        outer = [logical(qubit) for qubit in qargs]

        def block_weights(
            block: Any, outer: List[int] = outer
        ) -> Dict[Tuple[int, int], float]:
            return _pair_weights(
                block, lambda block_bit: outer[bit_index(block, block_bit)]
            )

        nested = control_flow_cost(
            inst,
            block_weights,
            repeat=_repeated_weights,
            worst=_heaviest_weights,
        )
        if nested is not None:
            for pair, weight in nested.items():
                weights[pair] = weights.get(pair, 0.0) + weight
            continue
        if len(qargs) < 2:
            continue
        qubits = sorted(set(outer))
        for position, a in enumerate(qubits):
            for b in qubits[position + 1 :]:
                weights[(a, b)] = weights.get((a, b), 0.0) + 1.0
    return weights


def _logical_interactions(
    circuit: Any, n: int
) -> Tuple[np.ndarray, Dict[Tuple[int, int], float]]:
    """Interaction degree per logical qubit and weight per interacting pair.

    The layout is chosen for the circuit as written, before transpilation
    decomposes its gates, so a gate on three or more qubits (a Toffoli, say)
    is still whole here.  It decomposes into two-qubit gates among its qubits,
    so every pair of its qubits interacts; counting only literal two-qubit
    gates made such circuits look interaction-free and scattered them.

    A control-flow instruction contributes the interactions of the gates its
    blocks run, as the compile metrics count them (see
    :func:`~qbalance.utils.control_flow_cost`): a loop's body once per
    iteration, and for branches every pair any of them uses, at its heaviest.
    Counting the instruction as one gate on all its qubits made a loop of ten
    two-qubit gates weigh like one and tied qubits its body never couples.
    A qubit's degree is the total weight of its pairs.
    """
    weights = _pair_weights(circuit, lambda qubit: bit_index(circuit, qubit))
    deg = np.zeros(n, dtype=float)
    for (a, b), weight in weights.items():
        deg[a] += weight
        deg[b] += weight
    return deg, weights


def _logical_operations(
    circuit: Any, logical: Callable[[Any], int], names: Collection[str]
) -> Iterator[tuple[Any, tuple[int, ...]]]:
    """Find named operations with their ordered operands in the parent circuit."""
    # Qiskit still translates the body of a static loop that never executes.
    for entry in circuit.data:
        instruction, qargs, _ = instruction_parts(entry)
        matches = getattr(instruction, "name", "") in names
        blocks = getattr(instruction, "blocks", None)
        if not matches and not blocks:
            continue
        outer = tuple(logical(qubit) for qubit in qargs)
        if matches:
            yield instruction, outer
        if blocks:
            for block in blocks:

                def block_logical(
                    qubit: Any, block: Any = block, outer: tuple[int, ...] = outer
                ) -> int:
                    return outer[bit_index(block, qubit)]

                yield from _logical_operations(block, block_logical, names)


def _local_operations(
    circuit: Any, logical: Callable[[Any], int], names: Collection[str]
) -> Iterator[tuple[Any, int]]:
    for operation, qubits in _logical_operations(circuit, logical, names):
        for qubit in qubits:
            yield operation, qubit


def _qubit_eligibility(
    target: Any,
    circuit: Any,
    num_physical: int,
    *,
    aliases: dict[int, np.ndarray] | None = None,
) -> dict[int, np.ndarray]:
    """Restrict physical wires for measurements, native resets, and aliases."""
    supports = getattr(target, "instruction_supported", None)
    if not callable(supports):
        return aliases or {}
    from qiskit.circuit import Measure, Operation, Reset

    from qbalance.transpile._target_operations import target_alias_name_is_safe

    native_operations = {"measure": Measure, "reset": Reset}
    registrations = _registered_gate_names(target)
    masks = {}
    instruction_types = dict(native_operations)
    for name, operation_type in native_operations.items():
        instruction = operation_type()
        supported = np.zeros(num_physical, dtype=bool)
        for registration in registrations.get(name, [name]):
            if registration != name and not target_alias_name_is_safe(
                registration, instruction
            ):
                continue
            available = np.asarray(
                [
                    _gate_registration_supported(
                        target, registration, instruction, (q,)
                    )
                    for q in range(num_physical)
                ],
                dtype=bool,
            )
            if registration != name and not available.all():
                masks[registration] = available
                instruction_types[registration] = operation_type
            supported |= available
        # A wholly absent reset may be translated by a backend plugin.
        if not supported.all() and (name == "measure" or supported.any()):
            masks[name] = supported
    if not masks:
        return aliases or {}

    eligible: dict[int, np.ndarray] = {}
    for operation, qubit in _local_operations(
        circuit, lambda bit: bit_index(circuit, bit), masks
    ):
        if isinstance(operation, Operation) and not isinstance(
            operation, instruction_types[operation.name]
        ):
            continue
        previous = eligible.get(qubit)
        allowed = masks[operation.name]
        eligible[qubit] = allowed if previous is None else previous & allowed
    for qubit, allowed in (aliases or {}).items():
        previous = eligible.get(qubit)
        eligible[qubit] = allowed if previous is None else previous & allowed
    return eligible


def _fixed_x_eligibility(
    target: Any,
    operation: Any,
    size: int,
    registrations: dict[str, list[str]],
    *,
    canonical_for_x: bool,
    sx_aliases: list[str],
) -> np.ndarray:
    """Find wires where the fixed-pulse retry can realize a standard X."""
    from qiskit.circuit.library import RXGate, SXGate

    from qbalance.transpile.suppression import _fixed_rx_x_pulses, _native_pulse

    x_names = registrations.get("x", [])
    rx_names = registrations.get("rx", [])
    pulse_names = (
        rx_names if canonical_for_x else [name for name in rx_names if name != "rx"]
    )
    full = RXGate(pi)
    sx = SXGate()
    return np.asarray(
        [
            _native_pulse(target, operation, (wire,), x_names) is not None
            or (
                "rx" in rx_names
                and _gate_registration_supported(target, "rx", full, (wire,))
            )
            or _fixed_rx_x_pulses(target, operation, (wire,), pulse_names) is not None
            or any(
                _gate_registration_supported(target, name, sx, (wire,))
                for name in sx_aliases
            )
            for wire in range(size)
        ],
        dtype=bool,
    )


def _local_alias_eligibility(
    target: Any,
    circuit: Any,
    size: int,
    *,
    named_only: bool,
    realize_fixed_x: bool = False,
    allow_canonical_rx: bool = False,
    include_sparse_native: bool = False,
) -> dict[int, np.ndarray]:
    """Find suitable wires for local aliases and verified named pulses."""
    registrations = _registered_gate_names(target)
    if not registrations:
        return {}

    from qbalance.transpile._target_operations import (
        sx_alias_names,
        target_alias_source,
    )

    aliases = {
        native: names
        for native, names in registrations.items()
        if any(name != native for name in names)
    }
    named = {
        name
        for intrinsic, names in aliases.items()
        for name in names
        if name != intrinsic
    }
    intrinsic = {} if named_only else aliases
    if include_sparse_native:
        intrinsic = registrations
    canonical_for_x = False
    if realize_fixed_x and allow_canonical_rx and "rx" in registrations.get("rx", []):
        from qbalance.transpile._target_rx import (
            _is_finite_fixed_rx,
            has_canonical_rx_for_x,
        )

        if _is_finite_fixed_rx(target.operation_from_name("rx")):
            # An already-native RX may itself need relocation on a fixed target.
            intrinsic = {**intrinsic, "rx": registrations["rx"]}
            canonical_for_x = has_canonical_rx_for_x(target)
    candidates = named | intrinsic.keys()
    sx_aliases = sx_alias_names(target) if include_sparse_native else []
    fixed_x = realize_fixed_x and (
        "rx" in aliases or canonical_for_x or bool(sx_aliases)
    )
    if fixed_x:
        candidates.add("x")
    if not candidates:
        return {}

    from qiskit.circuit.library import XGate

    eligible: dict[int, np.ndarray] = {}
    x_mask = None
    for operation, logical in _local_operations(
        circuit, lambda bit: bit_index(circuit, bit), candidates
    ):
        if operation.num_qubits != 1:
            continue
        name = operation.name
        names: Sequence[str] = intrinsic.get(name, [])
        if name in named:
            native = target.operation_from_name(name)
            if target_alias_source(operation, name, native) is not None:
                names = (name,)
        if fixed_x and isinstance(operation, XGate) and operation.base_class is XGate:
            if x_mask is None:
                x_mask = _fixed_x_eligibility(
                    target,
                    operation,
                    size,
                    registrations,
                    canonical_for_x=canonical_for_x,
                    sx_aliases=sx_aliases,
                )
            allowed = x_mask
        elif names:
            allowed = np.asarray(
                [
                    any(
                        _gate_registration_supported(
                            target, name, operation, (physical,)
                        )
                        for name in names
                    )
                    for physical in range(size)
                ],
                dtype=bool,
            )
        else:
            continue
        if not allowed.any() or allowed.all():
            continue
        previous = eligible.get(logical)
        eligible[logical] = allowed if previous is None else previous & allowed
    return eligible


def sparse_alias_initial_layout(
    backend: Any,
    circuit: Any,
    *,
    realize_fixed_x: bool = False,
    allow_canonical_rx: bool = False,
    include_sparse_native: bool = False,
) -> Any:
    """Find distinct physical wires for local gates, measurements, and resets."""
    target = _backend_target(backend)
    size = getattr(target, "num_qubits", None)
    if size is None or circuit.num_qubits > size:
        return None
    aliases = _local_alias_eligibility(
        target,
        circuit,
        size,
        named_only=False,
        realize_fixed_x=realize_fixed_x,
        allow_canonical_rx=allow_canonical_rx,
        include_sparse_native=include_sparse_native,
    )
    eligible = _qubit_eligibility(target, circuit, size, aliases=aliases)
    if not eligible:
        return None
    return _sparse_layout(backend, circuit, size, eligible)


def _sparse_layout(
    backend: Any, circuit: Any, size: int, eligible: dict[int, np.ndarray]
) -> Any:
    from qiskit.transpiler import Layout

    degree, interactions = _logical_interactions(circuit, circuit.num_qubits)
    adjacency = _coupling_adjacency(backend, size) if interactions else None
    if adjacency is not None:
        edge_errors, _ = _edge_calibrations(backend, adjacency)
        placement = _connected_placement(
            circuit.num_qubits,
            degree,
            interactions,
            node_error=np.zeros(size),
            adjacency=adjacency,
            edge_errors=edge_errors,
            eligible=eligible,
            direction_penalty=lambda placement: 0.0,
        )
        if placement is None:
            return None
        return Layout(dict(zip(circuit.qubits, placement, strict=True)))

    matched = _match_restricted_qubits(eligible, np.ones(size, dtype=bool))
    if matched is None:
        return None
    layout = {
        circuit.qubits[logical]: physical for physical, logical in matched.items()
    }
    free = iter(physical for physical in range(size) if physical not in matched)
    for qubit in circuit.qubits:
        if qubit not in layout:
            layout[qubit] = next(free)
    return Layout(layout)


_OrderedGateRegistration = tuple[str, bool]


def _ordered_gate_requirements(
    target: Any,
    circuit: Any,
    *,
    include_sparse_native: bool,
    allow_reversed_operands: bool = False,
    include_wide_gates: bool = False,
) -> tuple[
    dict[tuple[int, ...], set[frozenset[_OrderedGateRegistration]]],
    dict[tuple[int, ...], set[_OrderedGateRegistration]],
]:
    """Match multi-qubit operations to their eligible ordered registrations."""
    from qiskit.circuit import Gate
    from qiskit.circuit.library import CXGate

    from qbalance.transpile._target_operations import (
        target_alias_name_is_safe,
        target_alias_source,
    )
    from qbalance.transpile._target_symmetric import (
        is_symmetric_target_registration,
        reverse_xx_plus_yy,
    )

    registrations = _registered_gate_names(target)
    aliases = {
        intrinsic: names
        for intrinsic, names in registrations.items()
        if any(name != intrinsic for name in names)
    }
    intrinsic = registrations if include_sparse_native else aliases
    if not intrinsic:
        return {}, {}
    named = {
        name
        for gate_name, names in aliases.items()
        for name in names
        if name != gate_name and None not in target[name]
    }
    required: dict[tuple[int, ...], set[frozenset[_OrderedGateRegistration]]] = {}
    for operation, qargs in _logical_operations(
        circuit, lambda bit: bit_index(circuit, bit), intrinsic.keys() | named
    ):
        if (
            len(qargs) < 2
            or (len(qargs) > 2 and not include_wide_gates)
            or not isinstance(operation, Gate)
        ):
            continue
        native = operation.name
        if (
            native in named
            and target_alias_source(
                operation, native, target.operation_from_name(native)
            )
            is not None
        ):
            candidates = frozenset({(native, False)})
        else:
            canonical = {native}
            if operation.base_class is CXGate:
                # Older Qiskit targets may register open CX as 'cx'.
                canonical.add("cx")
            operations = [(operation, False)]
            if allow_reversed_operands:
                reversed_gate = reverse_xx_plus_yy(operation)
                if reversed_gate is not None:
                    operations.append((reversed_gate, True))
            candidates = frozenset(
                (name, reverse)
                for gate, reverse in operations
                for name in intrinsic.get(native, ())
                if (name in canonical or target_alias_name_is_safe(name, gate))
                and _gate_registration_supported(target, name, gate, None)
            )
            if (
                not candidates
                or (
                    not include_sparse_native
                    and all(name in canonical for name, _ in candidates)
                )
                or any(None in target[name] for name, _ in candidates)
            ):
                continue
        required.setdefault(qargs, set()).add(candidates)

    if include_wide_gates and all(len(qargs) == 2 for qargs in required):
        return {}, {}

    available: dict[tuple[int, ...], set[_OrderedGateRegistration]] = {}
    options = {
        item for groups in required.values() for group in groups for item in group
    }
    added_reverse = False
    for name, reverse in options:
        properties = target[name]
        symmetric = allow_reversed_operands and is_symmetric_target_registration(
            name, target.operation_from_name(name)
        )
        for qargs in properties:
            available.setdefault(qargs[::-1] if reverse else qargs, set()).add(
                (name, reverse)
            )
            added_reverse |= reverse
            if symmetric and qargs[::-1] not in properties:
                available.setdefault(qargs[::-1], set()).add((name, reverse))
                added_reverse = True
    if allow_reversed_operands and not added_reverse:
        # The exact ordered search already tried this same placement graph.
        return {}, {}
    return required, available


def _sparse_ordered_layouts(
    backend: Any,
    circuit: Any,
    *,
    allow_canonical_rx: bool,
    include_sparse_native: bool,
    allow_reversed_operands: bool = False,
    include_wide_gates: bool = False,
) -> Iterator[Any]:
    """Match calibrated physical tuples in supported operand orders."""
    target = _backend_target(backend)
    size = getattr(target, "num_qubits", None)
    if size is None or circuit.num_qubits > size:
        return
    required, available = _ordered_gate_requirements(
        target,
        circuit,
        include_sparse_native=include_sparse_native,
        allow_reversed_operands=allow_reversed_operands,
        include_wide_gates=include_wide_gates,
    )
    if not required:
        return

    from qiskit.transpiler import Layout
    from rustworkx import PyDiGraph, digraph_vf2_mapping

    aliases = _local_alias_eligibility(
        target,
        circuit,
        size,
        named_only=False,
        realize_fixed_x=True,
        allow_canonical_rx=allow_canonical_rx,
        include_sparse_native=include_sparse_native,
    )
    eligible = _qubit_eligibility(target, circuit, size, aliases=aliases)

    def add_operands(graph: PyDiGraph, operands: list[int], registrations: Any) -> None:
        if len(operands) == 2:
            first, second = operands
            graph.add_edge(first, second, registrations)
        else:
            # Match the whole registration together through position-labelled
            # edges. Pairwise edges could combine tuples that never coexist.
            group = graph.add_node(registrations)
            for position, operand in enumerate(operands):
                graph.add_edge(group, operand, position)

    logical = PyDiGraph(multigraph=False)
    indices = {
        qubit: logical.add_node(qubit)
        for qubit in sorted({qubit for qargs in required for qubit in qargs})
    }
    for qargs, options in required.items():
        add_operands(logical, [indices[qubit] for qubit in qargs], tuple(options))
    physical = PyDiGraph(multigraph=False)
    physical.add_nodes_from(range(size))
    for qargs, registered in sorted(available.items()):
        add_operands(physical, list(qargs), registered)

    def edge_supports(left: Any, right: Any) -> bool:
        if isinstance(left, int) or isinstance(right, int):
            return bool(left == right)
        options, registered = (
            (left, right) if isinstance(left, tuple) else (right, left)
        )
        return all(not registered.isdisjoint(names) for names in options)

    unrestricted = np.ones(size, dtype=bool)

    def node_supports(candidate: Any, required: Any) -> bool:
        if isinstance(required, int):
            return isinstance(candidate, int) and bool(
                eligible.get(required, unrestricted)[candidate]
            )
        return isinstance(candidate, set) and all(
            not candidate.isdisjoint(names) for names in required
        )

    matches = digraph_vf2_mapping(
        physical,
        logical,
        node_matcher=node_supports,
        edge_matcher=edge_supports,
        subgraph=True,
        induced=False,
        id_order=False,
        call_limit=_MAX_ORDERED_LAYOUT_STATES,
    )
    wires = np.arange(size)
    for match in islice(matches, _MAX_REACHABLE_LAYOUTS):
        placed = {
            logical[node]: wire
            for wire, node in match.items()
            if isinstance(logical[node], int)
        }
        if len(placed) == circuit.num_qubits:
            yield Layout({circuit.qubits[q]: wire for q, wire in placed.items()})
            continue
        masks = {**eligible, **{q: wires == wire for q, wire in placed.items()}}
        layout = _sparse_layout(backend, circuit, size, masks)
        if layout is not None:
            yield layout


def _match_restricted_qubits(
    eligible: dict[int, np.ndarray], available: np.ndarray
) -> dict[int, int] | None:
    # Match the restricted logical wires first. Reassign previous choices
    # when two gates compete for the same native physical wire.
    matched: dict[int, int] = {}

    def place(logical: int, seen: set[int]) -> bool:
        for physical in map(int, np.flatnonzero(eligible[logical] & available)):
            if physical in seen:
                continue
            seen.add(physical)
            if physical not in matched or place(matched[physical], seen):
                matched[physical] = logical
                return True
        return False

    return matched if all(place(logical, set()) for logical in eligible) else None


def _placement_reservations(
    order: list[int], eligible: dict[int, np.ndarray]
) -> list[list[tuple[np.ndarray, int]]]:
    """Reserve enough distinct physical qubits for subsequent placements."""
    groups = {q: mask.tobytes() for q, mask in eligible.items()}
    masks = {groups[q]: mask for q, mask in eligible.items()}
    pending = Counter(groups.values())
    reservations: list[list[tuple[np.ndarray, int]]] = []
    for q in order:
        group = groups.get(q)
        if group is None and reservations:
            reservations.append(reservations[-1])
            continue
        if group is not None:
            pending[group] -= 1
            if pending[group] == 0:
                del pending[group]

        # There are at most three restricted groups: readout, reset, or both.
        # In every combination, the union must fit all of its logical qubits.
        reservations.append(
            [
                (
                    np.logical_or.reduce([masks[key] for key in chosen]),
                    sum(pending[key] for key in chosen),
                )
                for size in range(1, len(pending) + 1)
                for chosen in combinations(pending, size)
            ]
        )
    return reservations


def _available_placements(
    available: np.ndarray,
    allowed: np.ndarray | None,
    reservations: list[tuple[np.ndarray, int]],
) -> np.ndarray:
    """Find eligible choices while preserving later qubits' reservations."""
    choices = available if allowed is None else available & allowed
    for reserved, needed in reservations:
        capacity = np.count_nonzero(available & reserved)
        if capacity < needed:
            return np.zeros_like(available)
        if capacity == needed:
            choices = choices & ~reserved
    return choices


def _placement_options(
    order: list[int], eligible: dict[int, np.ndarray]
) -> Callable[[np.ndarray, int], np.ndarray]:
    """Keep room for remaining wires without enumerating many alias masks."""
    if len({mask.tobytes() for mask in eligible.values()}) <= 3:
        reservations = _placement_reservations(order, eligible)
        return lambda available, index: _available_placements(
            available, eligible.get(order[index]), reservations[index]
        )

    def options(available: np.ndarray, index: int) -> np.ndarray:
        remaining = {q: eligible[q] for q in order[index + 1 :] if q in eligible}
        allowed = eligible.get(order[index])
        choices = available.copy() if allowed is None else available & allowed
        for physical in np.flatnonzero(choices):
            free = available.copy()
            free[physical] = False
            choices[physical] = _match_restricted_qubits(remaining, free) is not None
        return choices

    return options


def _placement_order(
    n: int,
    deg: np.ndarray,
    weights: Dict[Tuple[int, int], float],
    eligible: dict[int, np.ndarray],
) -> List[int]:
    """Busiest logical qubit first, then always the one most tied to those placed."""
    partners: List[Dict[int, float]] = [dict() for _ in range(n)]
    for (a, b), weight in weights.items():
        partners[a][b] = weight
        partners[b][a] = weight
    order: List[int] = []
    remaining = set(range(n))
    while remaining:
        placed = set(order)
        chosen = max(
            remaining,
            key=lambda q: (
                sum(w for k, w in partners[q].items() if k in placed),
                deg[q],
                q in eligible,
                -q,
            ),
        )
        order.append(chosen)
        remaining.discard(chosen)
    return order


def _native_direction_penalty(
    target: Any, circuit: Any, adjacency: List[Set[int]]
) -> Callable[[dict[int, int]], float]:
    """Price asymmetric calibrations for native, parameter-free two-qubit gates."""

    def native_weights(
        block: Any, logical: Callable[[Any], int]
    ) -> dict[tuple[str, int, int], float]:
        weights: dict[tuple[str, int, int], float] = {}
        for operation, qubits, _ in executable_instruction_parts(
            block.data, resolve_literals=True
        ):
            if not _is_operation(operation):
                continue
            outer = tuple(logical(qubit) for qubit in qubits)

            def block_weights(
                child: Any, outer: tuple[int, ...] = outer
            ) -> dict[tuple[str, int, int], float]:
                return native_weights(child, lambda bit: outer[bit_index(child, bit)])

            nested = control_flow_cost(
                operation,
                block_weights,
                repeat=_repeated_weights,
                worst=_heaviest_weights,
            )
            if nested is not None:
                for pair, weight in nested.items():
                    weights[pair] = weights.get(pair, 0.0) + weight
            elif len(outer) == 2 and not getattr(operation, "params", ()):
                pair = (getattr(operation, "name", ""), outer[0], outer[1])
                weights[pair] = weights.get(pair, 0.0) + 1.0
        return weights

    gates = native_weights(circuit, lambda bit: bit_index(circuit, bit))

    def penalty(placement: dict[int, int]) -> float:
        cost = 0.0
        for (name, a, b), count in gates.items():
            physical_a, physical_b = placement[a], placement[b]
            if physical_b not in adjacency[physical_a]:
                continue
            forward = _target_instruction_error(target, name, (physical_a, physical_b))
            reverse = _target_instruction_error(target, name, (physical_b, physical_a))
            # If one direction lacks calibration, routing or basis translation
            # may still realize it. Keep the undirected placement cost then.
            if forward is not None and reverse is not None:
                cost += count * max(0.0, forward - reverse)
        return cost

    return penalty


def _connected_placement(
    n: int,
    deg: np.ndarray,
    weights: Dict[Tuple[int, int], float],
    node_error: np.ndarray,
    adjacency: List[Set[int]],
    edge_errors: Dict[Tuple[int, int], float],
    eligible: dict[int, np.ndarray],
    direction_penalty: Callable[[dict[int, int]], float],
) -> Optional[List[int]]:
    """Greedy placement that grows along the coupling graph.

    Logical qubits are placed in :func:`_placement_order`.  Each goes to the
    free physical qubit that needs the fewest routing hops to the partners
    already placed -- adjacent to them whenever a free neighbour exists --
    and, among those, the one with the lowest cost in error units: its
    readout error plus, per interaction, the pair's calibrated gate error, or
    for an uncoupled pair ``h`` hops apart, one typical gate error, three
    (a SWAP) per extra hop, and the readout error routing adds by moving one
    of the pair onto a qubit of the path.  Routing relocates a qubit, so
    skipping a poor neighbour to reach a better qubit beyond it saves
    nothing: the qubit is read out wherever the SWAPs leave it.  The
    placement is grown from several start qubits and the one with the lowest
    total cost wins. Skip placements that cannot connect every logical
    interaction when collecting the candidates.

    Args:
        n: Number of logical qubits.
        deg: Interaction degree per logical qubit.
        weights: Interaction count per logical qubit pair.
        node_error: Per-physical-qubit error score (readout, coherence-adjusted).
        adjacency: Usable coupling graph (see :func:`_usable_adjacency`).
        edge_errors: Lowest calibrated two-qubit gate error per coupled pair.
        eligible: Per-logical-qubit mask of physical qubits when restricted.
        direction_penalty: Extra error for calibrated native gate orientations.

    Returns:
        The physical qubit for every logical qubit, or ``None`` when no start
        yields a complete placement.
    """
    if n == 0:
        return []
    size = len(adjacency)
    dist = _hop_distances(adjacency)
    usable_errors = [
        error for (a, b), error in edge_errors.items() if b in adjacency[a]
    ]
    typical = float(np.median(usable_errors)) if usable_errors else _DEFAULT_EDGE_ERROR

    def relocation(p: int, q: int, hops: float) -> float:
        # Routing brings one of the pair next to the other along a shortest
        # path, and that qubit is then read out where it ends up.
        best: Optional[float] = None
        for mover, fixed in ((p, q), (q, p)):
            for m in adjacency[fixed]:
                if dist[mover, m] == hops - 1.0:
                    delta = float(node_error[m]) - float(node_error[mover])
                    if best is None or delta < best:
                        best = delta
        return max(0.0, best) if best is not None else 0.0

    def pair_cost(p: int, q: int) -> float:
        hops = float(dist[p, q])
        if hops == 1.0:
            return edge_errors.get((min(p, q), max(p, q)), typical)
        return (
            typical + (hops - 1.0) * _SWAP_GATE_COUNT * typical + relocation(p, q, hops)
        )

    # Unreachable pairs keep infinite cost and cannot be candidates.
    extra_hops = dist - 1.0

    partners: List[List[Tuple[int, float]]] = [[] for _ in range(n)]
    for (a, b), weight in weights.items():
        partners[a].append((b, weight))
        partners[b].append((a, weight))
    order = _placement_order(n, deg, weights, eligible)
    placement_options = _placement_options(order, eligible)

    def local_score(p: int) -> float:
        incident = sorted(
            edge_errors.get((min(p, q), max(p, q)), typical) for q in adjacency[p]
        )
        return float(node_error[p]) + (incident[0] if incident else float("inf"))

    starts = sorted(range(size), key=lambda p: (local_score(p), p))
    best: Optional[Tuple[float, List[int]]] = None
    reachable_layouts = 0
    first_choices = placement_options(np.ones(size, dtype=bool), 0)
    for start in starts:
        if not first_choices[start]:
            continue
        placement = {order[0]: start}
        is_free = np.ones(size, dtype=bool)
        is_free[start] = False
        total = float(node_error[start])
        for index, logical in enumerate(order[1:], start=1):
            placed_partners = [
                (placement[k], w) for k, w in partners[logical] if k in placement
            ]
            free = np.flatnonzero(placement_options(is_free, index))
            if free.size == 0:
                break
            # Routing hops decide first, so the error cost -- the expensive
            # part -- is only needed for the qubits tied at the fewest hops.
            if placed_partners:
                hops = extra_hops[
                    np.ix_(free, [other for other, _ in placed_partners])
                ] @ (np.asarray([w for _, w in placed_partners], dtype=float))
            else:
                hops = np.zeros(free.size)
            fewest_hops = hops.min()
            if not np.isfinite(fewest_hops):
                break
            candidate = -1
            candidate_cost: Optional[float] = None
            for physical in free[hops == fewest_hops]:
                physical = int(physical)
                cost = float(node_error[physical]) + sum(
                    w * pair_cost(physical, other) for other, w in placed_partners
                )
                if candidate_cost is None or cost < candidate_cost:
                    candidate_cost, candidate = cost, physical
            assert candidate_cost is not None  # some free qubit has the fewest hops
            placement[logical] = candidate
            is_free[candidate] = False
            total += candidate_cost
        if len(placement) != n:
            continue
        total += direction_penalty(placement)
        if best is None or total < best[0]:
            best = (total, [placement[q] for q in range(n)])
        reachable_layouts += 1
        if reachable_layouts == _MAX_REACHABLE_LAYOUTS:
            break
    return None if best is None else best[1]


def _uncoupled_placement(
    deg: np.ndarray, qualities: np.ndarray, eligible: dict[int, np.ndarray]
) -> Optional[List[int]]:
    """Assign the best available qubit, giving restricted logical qubits priority."""
    logical_order = sorted(
        range(len(deg)), key=lambda q: (q not in eligible, -deg[q], q)
    )
    physical_order = np.argsort(-qualities, kind="stable")
    placement_options = _placement_options(logical_order, eligible)
    available = np.ones(len(qualities), dtype=bool)
    placement = [0] * len(deg)
    for index, logical in enumerate(logical_order):
        mask = placement_options(available, index)
        choices = physical_order[mask[physical_order]]
        if not choices.size:
            return None
        physical = int(choices[0])
        placement[logical] = physical
        available[physical] = False
    return placement


def noise_aware_initial_layout(backend: Any, circuit: Any) -> Optional[Any]:
    """Choose an initial layout from calibration data and the coupling map.

    Physical qubits are scored by readout error, with T1/T2 (relative to the
    backend median) as a tie-breaker.  When the backend has a coupling map,
    logical qubits are placed greedily along it -- busiest first, each next to
    the partners it interacts with whenever a free neighbour exists -- over
    the couplers that are not calibrated as broken, choosing among equally
    connected qubits by readout error, calibrated two-qubit gate error on the
    coupled pairs used, and the routing an uncoupled pair would need (see
    :func:`_connected_placement`).  Ignoring connectivity scattered
    interacting qubits across sparse devices and let routing multiply the
    circuit (depth 594 vs 72 on a heavy-hex snapshot), and ignoring gate
    errors let it land on broken couplers.  Without a coupling map the
    best-scoring qubits are assigned to the busiest logical qubits. A
    measured logical qubit requires a physical qubit that supports readout.
    When native reset is available on only part of a target, reset operations
    are placed on that part. Verified one-qubit aliases use wires that support
    their specific target registration.

    Args:
        backend: Backend (or backend-like handle) providing calibration data.
        circuit: QuantumCircuit to lay out.

    Returns:
        A :class:`~qiskit.transpiler.Layout`, or ``None`` when one cannot be
        built (unknown sizes, a circuit wider than the backend, or no
        reachable placement on the usable coupling graph).

    Raises:
        None.
    """
    try:
        from qiskit.transpiler import Layout
    except Exception:  # pragma: no cover
        return None

    n = getattr(circuit, "num_qubits", None)
    if n is None:
        return None

    # logical activity: interaction graph degree (directives are not gates)
    deg, weights = _logical_interactions(circuit, n)

    target = _backend_target(backend)
    phys_n = _physical_qubit_count(backend, target)
    if phys_n is None or phys_n < n:
        return None

    readout_aliases = _registered_gate_names(target).get("measure", [])
    if readout_aliases:
        from qiskit.circuit import Measure

        from qbalance.transpile._target_operations import target_alias_name_is_safe

        measurement = Measure()
        readout_aliases = [
            name
            for name in readout_aliases
            if name == "measure" or target_alias_name_is_safe(name, measurement)
        ]
    readout = [
        _safe_get_qubit_readout_error(backend, q, aliases=readout_aliases)
        for q in range(phys_n)
    ]
    t1s = [_safe_get_t1(backend, q) for q in range(phys_n)]
    t2s = [_safe_get_t2(backend, q) for q in range(phys_n)]

    # Compare coherence times relative to the backend's median. Missing
    # values contribute the median so their effect on placement is neutral.
    ro = _fill_missing_with_median(readout, fallback=0.02)
    t1 = _relative_to_median(t1s)
    t2 = _relative_to_median(t2s)
    # quality higher is better: readout fidelity first, coherence a tie-breaker
    qualities = (1.0 - ro) + _COHERENCE_WEIGHT * (t1 + t2)

    eligible = _qubit_eligibility(
        target,
        circuit,
        phys_n,
        aliases=_local_alias_eligibility(target, circuit, phys_n, named_only=True),
    )
    adjacency = _coupling_adjacency(backend, phys_n) if weights else None
    if adjacency is not None:
        edge_errors, _ = _edge_calibrations(backend, adjacency)
        usable = _usable_adjacency(adjacency, edge_errors)
        physical_for_logical = _connected_placement(
            n,
            deg,
            weights,
            node_error=1.0 - qualities,
            adjacency=usable,
            edge_errors=edge_errors,
            eligible=eligible,
            direction_penalty=_native_direction_penalty(
                _backend_target(backend), circuit, usable
            ),
        )
    else:
        physical_for_logical = _uncoupled_placement(deg, qualities, eligible)
    if physical_for_logical is None:
        return None

    layout = Layout()
    for lq, pq in enumerate(physical_for_logical):
        layout[circuit.qubits[lq]] = int(pq)
    return layout
