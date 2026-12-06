# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import io
import json
import threading
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from qbalance.errors import OptionalDependencyError
from qbalance.transpile.suppression import restore_measurement_flip_maps
from qbalance.utils import (
    atomic_write_bytes,
    default_cache_dir,
    stable_hash_bytes,
    strict_json_value,
)

# Only publication is serialized. Circuit serialization can run concurrently.
_CACHE_WRITE_LOCK = threading.Lock()


@dataclass
class CacheEntry:
    """Filesystem location for a cached compilation artifact.

    Args:
        key: Stable cache key.
        dir: Directory that stores cache artifacts for the key.
    """

    key: str
    dir: Path


def fingerprint_circuit(circuit: Any) -> str:
    """Return the SHA-256 hex digest of ``circuit``'s QPY serialization.

    Raises:
        OptionalDependencyError: If qiskit is not installed.
    """
    try:
        from qiskit import qpy
    except Exception as e:  # pragma: no cover
        raise OptionalDependencyError(
            "qiskit is required for circuit fingerprinting"
        ) from e

    buf = io.BytesIO()
    qpy.dump(circuit, buf)
    return stable_hash_bytes(buf.getvalue())


def cache_dir(root: Optional[Path] = None) -> Path:
    """Return the compile-cache directory: ``ROOT/cache``.

    Args:
        root (default: None): Cache root; the platform's user cache
            directory for qbalance when ``None``.
    """
    return (root or default_cache_dir("qbalance")) / "cache"


def get_entry(key: str, root: Optional[Path] = None) -> CacheEntry:
    """Return the cache entry for ``key``, stored at ``cache_dir(root)/key[:2]/key``.

    Nothing is created on disk. A key or shard that would escape the cache
    hierarchy raises ``ValueError``.
    """
    if (
        not isinstance(key, str)
        or key in ("", ".")
        or key.startswith("..")
        or any(char in key for char in "/\\:\0")
    ):
        raise ValueError(
            "cache key and its two-character prefix must be plain path components"
        )
    d = cache_dir(root) / key[:2] / key
    return CacheEntry(key=key, dir=d)


def _circuit_schedule(circuit: Any) -> dict[str, Any] | None:
    """Collect schedule fields omitted from QPY by Qiskit 2."""
    starts = getattr(circuit, "op_start_times", None)
    if starts is None:
        return None
    return {
        "start_times": list(starts),
        "duration": circuit._duration,
        "unit": circuit._unit,
    }


def _is_schedule_time(value: Any) -> bool:
    if type(value) not in (int, float):
        return False
    return value >= 0 and (isinstance(value, int) or isfinite(value))


def _restore_schedules(circuits: list[Any], schedules: Any) -> None:
    """Restore per-instruction timing from the compile-cache metadata."""
    if not isinstance(schedules, list) or len(schedules) != len(circuits):
        raise ValueError("Invalid cache schedules: circuit count mismatch")
    for circuit, schedule in zip(circuits, schedules):
        if schedule is None:
            continue
        if not isinstance(schedule, dict):
            raise ValueError("Invalid cache schedule")
        starts = schedule.get("start_times")
        duration = schedule.get("duration")
        unit = schedule.get("unit")
        if (
            not isinstance(starts, list)
            or len(starts) != len(circuit.data)
            or not all(_is_schedule_time(start) for start in starts)
            or (duration is not None and not _is_schedule_time(duration))
            or not isinstance(unit, str)
        ):
            raise ValueError("Invalid cache schedule")
        circuit._op_start_times = starts
        circuit._duration = duration
        circuit._unit = unit


def load_compiled_ensemble(entry: CacheEntry) -> Optional[Tuple[List[Any], Dict]]:
    """Load every cached circuit of an entry, with its metadata.

    Args:
        entry: CacheEntry describing where cached circuit artifacts are stored.

    Returns:
        ``(circuits, meta)``, or ``None`` when the entry is incomplete.

    Raises:
        OptionalDependencyError: If qiskit is unavailable.
        ValueError: If the entry holds no circuit or its metadata is invalid.
    """
    meta = entry.dir / "meta.json"
    qpy_path = entry.dir / "compiled.qpy"
    if not (meta.exists() and qpy_path.exists()):
        return None
    try:
        from qiskit import qpy
    except Exception as e:  # pragma: no cover
        raise OptionalDependencyError("qiskit is required for cache load") from e
    # Writers publish metadata first. Read the circuit first so that even a
    # legacy entry (a plain metrics object without a digest) is consistent
    # during its first update to the new format.
    try:
        payload = qpy_path.read_bytes()
        stored = json.loads(meta.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None

    schedules = None
    if isinstance(stored, list):
        if len(stored) not in (2, 3) or not isinstance(stored[1], dict):
            raise ValueError(f"Invalid cache metadata in {meta}")
        digest, stored, *schedule_section = stored
        if digest != stable_hash_bytes(payload):
            return None
        if schedule_section:
            schedules = schedule_section[0]
            if schedules is None:
                raise ValueError(f"Invalid cache schedules in {meta}")
    elif not isinstance(stored, dict):
        raise ValueError(f"Invalid cache metadata in {meta}")
    m = restore_measurement_flip_maps(stored)
    circuits = list(qpy.load(io.BytesIO(payload)))
    if not circuits:
        raise ValueError(f"Cache entry {entry.dir} holds no circuit")
    if schedules is not None:
        _restore_schedules(circuits, schedules)
    return circuits, m


def load_compiled(entry: CacheEntry) -> Optional[Tuple[Any, Dict]]:
    """Load the first cached circuit of an entry, with its metadata.

    Args:
        entry: CacheEntry describing where cached circuit artifacts are stored.

    Returns:
        ``(circuit, meta)``, or ``None`` when the entry is incomplete.

    Raises:
        OptionalDependencyError: If qiskit is unavailable.
    """
    hit = load_compiled_ensemble(entry)
    if hit is None:
        return None
    circuits, m = hit
    return circuits[0], m


def save_compiled(entry: CacheEntry, circuit: Any, meta: Dict) -> None:
    """Persist a compiled circuit, or a list of them, with its metadata.

    Both files are serialized before publication. The metadata records circuit
    schedules and the digest of the circuit bytes, so a reader that observes
    an interrupted or overlapping update treats the entry as a miss.

    Args:
        entry: Where to store the circuits.
        circuit: Compiled QuantumCircuit, or a list of them (a twirl ensemble).
        meta: JSON-serializable compile metrics.

    Raises:
        OptionalDependencyError: If qiskit is not installed.
        OSError: If the entry cannot be written.
        ValueError: If the ensemble is empty or metadata is not a dictionary.
        Exception: Whatever QPY raises for a circuit it cannot serialize;
            nothing is written then.
    """
    circuits = circuit if isinstance(circuit, (list, tuple)) else (circuit,)
    if not circuits:
        raise ValueError("Cache entries must contain one or more circuits")
    if not isinstance(meta, dict):
        raise ValueError("Cache metadata must be a dictionary")
    try:
        from qiskit import qpy
    except Exception as e:  # pragma: no cover
        raise OptionalDependencyError("qiskit is required for cache save") from e

    buffer = io.BytesIO()
    qpy.dump(circuit, buffer)
    payload = buffer.getvalue()
    stored = [stable_hash_bytes(payload), strict_json_value(meta)]
    schedules = [_circuit_schedule(instance) for instance in circuits]
    if any(schedule is not None for schedule in schedules):
        stored.append(strict_json_value(schedules))
    metadata = json.dumps(stored, indent=2, sort_keys=True, allow_nan=False)

    with _CACHE_WRITE_LOCK:
        atomic_write_bytes(entry.dir / "meta.json", metadata.encode("utf-8"))
        atomic_write_bytes(entry.dir / "compiled.qpy", payload)
