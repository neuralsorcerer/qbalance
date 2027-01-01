# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import stat
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from tempfile import mkdtemp
from typing import Any, Dict, List, Optional, Sequence, Tuple

from qbalance._qpy import dump_qpy, fingerprint_qpy_bytes, load_qpy
from qbalance.errors import OptionalDependencyError
from qbalance.transpile.suppression import (
    normalize_measurement_flip_map,
    restore_measurement_flip_maps,
)
from qbalance.utils import (
    _circuit_schedule,
    _directory_write_lock,
    _grant_directory_owner_access,
    _replace_with_retry,
    _unique_json_object,
    atomic_write_bytes,
    default_cache_dir,
    restore_circuit_schedule,
    stable_hash_bytes,
    strict_json_value,
)


@dataclass
class CacheEntry:
    """Filesystem location for a cached compilation artifact.

    Args:
        key: Stable cache key.
        dir: Directory that stores cache artifacts for the key. A relative path
            is anchored to the working directory at construction.
    """

    key: str
    dir: Path

    def __post_init__(self) -> None:
        self.dir = self.dir.absolute()


def fingerprint_circuit(circuit: Any) -> str:
    """Return the SHA-256 hex digest of normalized QPY fingerprint data.

    Raises:
        OptionalDependencyError: If qiskit is not installed.
    """
    try:
        from qiskit import qpy
    except Exception as e:  # pragma: no cover
        raise OptionalDependencyError(
            "qiskit is required for circuit fingerprinting"
        ) from e

    return stable_hash_bytes(fingerprint_qpy_bytes(qpy, circuit))


def cache_dir(root: Optional[Path] = None) -> Path:
    """Return the absolute path of the compile-cache directory ``ROOT/cache``.

    Args:
        root (default: None): Cache root; the platform's user cache
            directory for qbalance when ``None``.
    """
    return ((root or default_cache_dir("qbalance")) / "cache").absolute()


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


def _restore_schedules(circuits: list[Any], schedules: Any) -> None:
    """Restore per-instruction timing from the compile-cache metadata."""
    if not isinstance(schedules, list) or len(schedules) != len(circuits):
        raise ValueError("Invalid cache schedules: circuit count mismatch")
    for circuit, schedule in zip(circuits, schedules):
        try:
            restore_circuit_schedule(circuit, schedule)
        except ValueError as exc:
            raise ValueError("Invalid cache schedule") from exc


def _validate_flip_map(flip_map: Any, circuit: Any) -> None:
    """Validate stored bit corrections before the runtime normalizes them."""
    message = "Invalid cache measurement flip map"
    if not isinstance(flip_map, dict):
        raise ValueError(message)
    width = getattr(circuit, "num_clbits", None)
    corrections: dict[int, int] = {}
    for raw_index, flip in flip_map.items():
        if type(raw_index) not in (int, str) or type(flip) not in (int, bool, str):
            raise ValueError(message)
        try:
            index = int(raw_index)
            correction = int(flip) % 2
        except ValueError as exc:
            raise ValueError(message) from exc
        if index < 0 or (isinstance(width, int) and index >= width):
            raise ValueError(message)
        if corrections.setdefault(index, correction) != correction:
            raise ValueError(f"{message}: conflicting values for bit {index}")


def _validate_flip_maps(metrics: dict[str, Any], circuits: Sequence[Any]) -> None:
    first = metrics.get("measurement_flip_map")
    if "measurement_flip_map" in metrics:
        _validate_flip_map(first, circuits[0])
    if "measurement_flip_maps" in metrics:
        maps = metrics["measurement_flip_maps"]
        if not isinstance(maps, list) or len(maps) != len(circuits):
            raise ValueError(
                "Invalid cache measurement flip maps: expected one map per circuit"
            )
        for flip_map, circuit in zip(maps, circuits, strict=True):
            _validate_flip_map(flip_map, circuit)
        if first is not None and normalize_measurement_flip_map(
            first
        ) != normalize_measurement_flip_map(maps[0]):
            raise ValueError(
                "Invalid cache measurement flip maps: the first map disagrees with "
                "measurement_flip_map"
            )


def _decode_cache_metadata(payload: str | bytes) -> Any:
    return json.loads(
        payload,
        object_pairs_hook=lambda pairs: _unique_json_object(
            pairs, description="cache metadata"
        ),
    )


def _cache_metadata_digest(fields: list[Any]) -> str:
    """Identify the decoded metadata independently of JSON formatting."""
    canonical = json.dumps(
        fields, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return stable_hash_bytes(canonical.encode("utf-8"))


def load_compiled_ensemble(entry: CacheEntry) -> Optional[Tuple[List[Any], Dict]]:
    """Load every cached circuit of an entry, with its metadata.

    Args:
        entry: CacheEntry describing where cached circuit artifacts are stored.

    Returns:
        ``(circuits, meta)``, or ``None`` when the entry is incomplete or a
        recorded digest does not match. Digest hex digits may use either case. JSON
        metadata can include a UTF-8, UTF-16, or UTF-32 byte-order mark.
        Both files are read from the same resolved cache directory.

    Raises:
        OptionalDependencyError: If qiskit is unavailable.
        ValueError: If the entry holds no circuit or its metadata is invalid.
    """
    try:
        if not entry.dir.is_dir():
            return None
        directory = entry.dir.resolve(strict=True)
    except (FileNotFoundError, NotADirectoryError):
        return None
    meta = directory / "meta.json"
    qpy_path = directory / "compiled.qpy"
    if not (meta.exists() and qpy_path.exists()):
        return None
    try:
        from qiskit import qpy
    except Exception as e:  # pragma: no cover
        raise OptionalDependencyError("qiskit is required for cache load") from e
    # Writers publish metadata before circuit bytes when the payload changes.
    # Read the circuit first so even a legacy entry without a digest stays
    # consistent during its first update to the new format.
    try:
        payload = qpy_path.read_bytes()
        stored = _decode_cache_metadata(meta.read_bytes())
    except FileNotFoundError:
        return None

    schedules = None
    if isinstance(stored, list):
        if len(stored) not in (2, 3) or not isinstance(stored[1], dict):
            raise ValueError(f"Invalid cache metadata in {meta}")
        digests, stored, *schedule_section = stored
        if not isinstance(digests, str):
            return None
        digest, separator, metadata_digest = digests.lower().partition(":")
        if digest != stable_hash_bytes(payload):
            return None
        if separator and metadata_digest != _cache_metadata_digest(
            [digest, stored, *schedule_section]
        ):
            return None
        if schedule_section:
            schedules = schedule_section[0]
            if schedules is None:
                raise ValueError(f"Invalid cache schedules in {meta}")
    elif not isinstance(stored, dict):
        raise ValueError(f"Invalid cache metadata in {meta}")
    circuits = load_qpy(qpy, io.BytesIO(payload))
    if not circuits:
        raise ValueError(f"Cache entry {entry.dir} holds no circuit")
    _validate_flip_maps(stored, circuits)
    m = restore_measurement_flip_maps(stored)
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


def _retain_cache_file(source: Path, backup: Path) -> bool:
    """Save the old file and report whether its original name was moved."""
    current = source.lstat()
    regular = stat.S_ISREG(current.st_mode)
    if not stat.S_ISLNK(current.st_mode):
        try:
            os.link(source, backup)
            return False
        except OSError:
            if regular and current.st_nlink > 1:
                # A copy would lose the existing hardlink during rollback.
                _replace_with_retry(source, backup)
                return True
    try:
        shutil.copy2(source, backup, follow_symlinks=False)
    except PermissionError:
        if not regular:
            raise
        # An unreadable file may still be renamed on a shared filesystem.
        _replace_with_retry(source, backup)
        return True
    return False


def _publish_compiled(
    directory: Path, payload: bytes, metadata: bytes, *, digest: str
) -> None:
    """Publish under the writer lock and retain the previous entry on failure."""
    meta_path = directory / "meta.json"
    qpy_path = directory / "compiled.qpy"
    same_payload = False
    linked_payload = False
    with suppress(OSError):
        current = qpy_path.lstat()
        linked_payload = stat.S_ISLNK(current.st_mode)
        if linked_payload:
            current = qpy_path.stat()
        linked_payload = linked_payload or current.st_nlink > 1
        if stat.S_ISREG(current.st_mode) and current.st_size == len(payload):
            with qpy_path.open("rb") as handle:
                same_payload = (
                    hashlib.file_digest(handle, "sha256").hexdigest() == digest
                )
    if same_payload and not linked_payload:
        # Readers would accept the new digest immediately. Make the metadata
        # write the only commit so a later QPY write cannot fail and roll it back.
        atomic_write_bytes(meta_path, metadata)
        return

    if same_payload:
        # Own the linked payload before making the new metadata readable.
        first_path, first_data = qpy_path, payload
        commit_path, commit_data = meta_path, metadata
    else:
        first_path, first_data = meta_path, metadata
        commit_path, commit_data = qpy_path, payload

    recovery = None
    backup = None
    restore_first = False
    preserve_backup = False
    try:
        if os.path.lexists(first_path):
            recovery = Path(mkdtemp(prefix=".qbalance-cache-", dir=directory))
            _grant_directory_owner_access(recovery)
            backup = recovery / first_path.name
            restore_first = _retain_cache_file(first_path, backup)
        try:
            atomic_write_bytes(first_path, first_data)
            restore_first = True
            atomic_write_bytes(commit_path, commit_data)
        except BaseException as error:
            if not restore_first:
                raise
            try:
                if backup is None:
                    first_path.unlink(missing_ok=True)
                else:
                    _replace_with_retry(backup, first_path)
            except OSError as restore_error:
                file_description = "QPY payload" if same_payload else "metadata"
                detail = f"Restoring cache {file_description} failed ({restore_error})."
                if backup is not None:
                    preserve_backup = True
                    detail += (
                        f" The previous cache {file_description} remains at {backup}."
                    )
                error.add_note(detail)
            raise
    finally:
        if recovery is not None and not preserve_backup:
            with suppress(OSError):
                shutil.rmtree(recovery, ignore_errors=True)


def save_compiled(entry: CacheEntry, circuit: Any, meta: Dict) -> None:
    """Persist a compiled circuit, or a list of them, with its metadata.

    Both files are serialized before publication and published in one resolved
    cache directory. Digests cover the circuit bytes, metrics, and schedules.
    A reader that observes mismatched files during an update treats the entry
    as a miss. On failure, the previous files are restored when possible.
    Identical owned QPY bytes are reused. Identical linked bytes are replaced
    before metadata commits.

    Args:
        entry: Where to store the circuits.
        circuit: Compiled QuantumCircuit, or a list of them (a twirl ensemble).
        meta: JSON-serializable compile metrics.

    Raises:
        OptionalDependencyError: If qiskit is not installed.
        OSError: If the entry cannot be written.
        ValueError: If the ensemble is empty or metadata is not a dictionary.
            Invalid measurement flip maps or duplicate keys in encoded JSON also
            raise this error.
        Exception: Whatever QPY raises for a circuit it cannot serialize;
            nothing is written then.
    """
    if isinstance(circuit, (list, tuple)):
        # Keep validation, QPY data, and timing tied to the same ensemble.
        circuit = tuple(circuit)
    circuits = circuit if isinstance(circuit, tuple) else (circuit,)
    if not circuits:
        raise ValueError("Cache entries must contain one or more circuits")
    if not isinstance(meta, dict):
        raise ValueError("Cache metadata must be a dictionary")
    metadata_values = strict_json_value(meta)
    _validate_flip_maps(metadata_values, circuits)
    metadata_values = restore_measurement_flip_maps(metadata_values)
    try:
        from qiskit import qpy
    except Exception as e:  # pragma: no cover
        raise OptionalDependencyError("qiskit is required for cache save") from e

    # Capture timing before QPY encoding can run circuit metadata callbacks.
    schedules = [_circuit_schedule(instance) for instance in circuits]
    buffer = io.BytesIO()
    dump_qpy(qpy, circuit, buffer)
    payload = buffer.getvalue()
    digest = stable_hash_bytes(payload)
    stored: list[Any] = [digest, metadata_values]
    if any(schedule is not None for schedule in schedules):
        stored.append(schedules)
    # Sort the encoded object keys so mixed Python key types can be stored.
    # The decoder rejects aliases that collapse to the same JSON key.
    normalized = _decode_cache_metadata(json.dumps(stored, allow_nan=False))
    normalized[0] = f"{digest}:{_cache_metadata_digest(normalized)}"
    metadata = json.dumps(normalized, indent=2, sort_keys=True, allow_nan=False)

    # Serialize publication only. QPY and metadata encoding can run concurrently.
    entry.dir.mkdir(parents=True, exist_ok=True)
    directory = entry.dir.resolve(strict=True)
    with _directory_write_lock(directory):
        _publish_compiled(directory, payload, metadata.encode("utf-8"), digest=digest)
