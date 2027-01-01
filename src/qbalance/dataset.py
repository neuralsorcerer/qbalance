# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from contextlib import suppress
from copy import copy, deepcopy
from dataclasses import asdict, dataclass, field, replace
from decimal import Decimal
from fractions import Fraction
from io import BufferedRandom, BytesIO
from numbers import Rational
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import (
    Any,
    Dict,
    Iterable,
    Iterator,
    List,
    Optional,
    Sequence,
    SupportsFloat,
    Tuple,
    cast,
)
from unicodedata import normalize

import numpy as np

from qbalance._decimal_values import _decimal_ratio
from qbalance._qpy import dump_qpy, load_qpy
from qbalance.errors import OptionalDependencyError
from qbalance.logging import get_logger
from qbalance.utils import (
    _circuit_schedule,
    _grant_directory_owner_access,
    _published_output_path,
    _unique_json_object,
    dump_json,
    linked_path_targets,
    load_json,
    replacing_directory,
    restore_circuit_schedule,
    stable_hash_bytes,
    stable_hash_str,
    validate_flag,
)

log = get_logger(__name__)

_SCHEDULED_INDEX_VERSION = 2
# Qiskit's QASM 2 parser accepts both quote styles. Line comments run through
# LF, including any bare CRs.
_QASM_INCLUDE = re.compile(
    rb"""//[^\n]*|"[^"\r\n]*"|'[^'\r\n]*'|\binclude\b(?:\s|//[^\n]*)*"""
    rb"""(?:"([^"\r\n]*)"|'([^'\r\n]*)')"""
)


def _qasm_include_names(payload: bytes) -> Iterator[bytes]:
    """Yield file-backed QASM includes, omitting Qiskit's built-in library."""
    for match in _QASM_INCLUDE.finditer(payload):
        name = match[1] if match[1] is not None else match[2]
        if name is not None and name != b"qelib1.inc":
            yield name


def _has_custom_qasm_includes(payload: bytes) -> bool:
    """Find include statements that depend on files outside the QASM program."""
    return next(_qasm_include_names(payload), None) is not None


def _qasm_include_path(
    path: Path, *, include_cwd: Path | None = None
) -> tuple[Path, ...]:
    from qiskit import qasm2

    # Qiskit expands a leading tilde in include paths. Keep this parent literal.
    legacy = qasm2.LEGACY_INCLUDE_PATH
    if include_cwd is not None:
        legacy = tuple(include_cwd / directory for directory in legacy)
    return (*legacy, path.absolute().parent)


def _load_qasm_snapshot(
    payload: bytes, path: Path, *, include_cwd: Path | None = None
) -> Any:
    """Parse bytes using the same include search as Qiskit's file loader."""
    from qiskit import qasm2

    options = {
        "include_path": _qasm_include_path(path, include_cwd=include_cwd),
        "custom_instructions": qasm2.LEGACY_CUSTOM_INSTRUCTIONS,
        "custom_classical": qasm2.LEGACY_CUSTOM_CLASSICAL,
    }
    try:
        program = payload.decode("utf-8")
    except UnicodeDecodeError:
        # The file parser accepts arbitrary bytes inside comments. Keep the
        # checked bytes and the source file's include search order.
        with TemporaryDirectory(prefix="qbalance-qasm-") as temporary:
            directory = Path(temporary)
            _grant_directory_owner_access(directory)
            snapshot = directory / "snapshot.qasm"
            snapshot.write_bytes(payload)
            snapshot.chmod(0o600)
            return qasm2.load(snapshot, include_input_directory=None, **options)
    return qasm2.loads(program, **options)


def _directory_identity(path: Path, index_name: str) -> tuple[int, ...] | None:
    """Identify a directory generation even when the directory inode is reused."""
    try:
        directory = path.stat()
        index = (path / index_name).stat()
    except OSError:
        return None
    return (
        directory.st_dev,
        directory.st_ino,
        index.st_dev,
        index.st_ino,
        index.st_size,
        index.st_mtime_ns,
        # POSIX records changes even when an in-place sync preserves mtime.
        index.st_ctime_ns if os.name == "posix" else 0,
    )


def _verify_directory_identity(
    path: Path, index_name: str, expected: tuple[int, ...] | None, label: str
) -> None:
    """Reject a read that may straddle the publication of a replacement."""
    if expected is None or _directory_identity(path, index_name) != expected:
        raise ValueError(f"{label} directory {path} changed. Reload it and try again.")


@dataclass
class CircuitRecord:
    """A single circuit artifact and metadata entry.

    Args:
        name: Logical circuit name.
        artifact: Relative artifact filename under the dataset root.
        format: Serialization format, currently ``"qpy"`` or ``"qasm"``.
        metadata: Free-form JSON-serializable metadata for this record.
        schedule: Optional timing information recorded separately from QPY.
        artifact_sha256: Optional digest of the artifact bytes. Scheduled QPY
            circuits can record it alongside their timing instead.

    Returns:
        A populated dataclass instance.

    Raises:
        TypeError: Raised by dataclass construction when required fields are missing.

    Examples:
        >>> record = CircuitRecord(name="bell", artifact="bell.qpy", format="qpy")
        >>> record.artifact
        'bell.qpy'
    """

    name: str
    artifact: str
    format: str  # "qpy" | "qasm"
    metadata: Dict[str, Any] = field(default_factory=dict)
    schedule: dict[str, Any] | None = field(default=None, repr=False)
    artifact_sha256: str | None = field(default=None, repr=False)

    def _schedule_digest(self) -> Any:
        return (self.schedule or {}).get("qpy_sha256") if self.format == "qpy" else None

    def _has_artifact_digest(self) -> bool:
        return self.artifact_sha256 is not None or self._schedule_digest() is not None

    def _verify_artifact_digest(self, digest: str) -> None:
        schedule_digest = self._schedule_digest()
        if schedule_digest is not None and (
            not isinstance(schedule_digest, str) or digest != schedule_digest.lower()
        ):
            raise ValueError("QPY file does not match its schedule")
        if self.artifact_sha256 is not None and digest != self.artifact_sha256.lower():
            raise ValueError(
                f"{self.format.upper()} file does not match its dataset digest"
            )


def _index_payload(records: Iterable[CircuitRecord]) -> dict[str, Any]:
    """Build the index for the supplied records, including saved schedules."""
    entries = []
    version = 1
    for record in records:
        entry = asdict(record)
        if record.schedule is None:
            entry.pop("schedule")
        else:
            version = _SCHEDULED_INDEX_VERSION
        if record.artifact_sha256 is None:
            entry.pop("artifact_sha256")
        entries.append(entry)
    return {"version": version, "records": entries}


def _index_digest(index: dict[str, Any]) -> str:
    """Hash the index contents independently of JSON formatting and encoding."""
    canonical = json.dumps(
        index, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return stable_hash_str(canonical)


@dataclass(frozen=True)
class _EvaluatedArtifact:
    """Input bytes and any include definitions observed during adjustment."""

    sha256: str
    include_circuit: Any = None


@dataclass
class CircuitDataset:
    """Dataset of serialized circuits with metadata.

    Args:
        root: Root directory containing circuit artifacts and dataset index.
        records: Ordered record entries describing each artifact.

    Returns:
        A dataset object that can be iterated, split, and deserialized.

    Raises:
        TypeError: Raised by dataclass construction when required fields are missing.

    Examples:
        >>> ds = CircuitDataset(Path("."), [CircuitRecord("c0", "c0.qpy", "qpy")])
        >>> len(ds)
        1
    """

    root: Path
    records: List[CircuitRecord]
    _root_identity: tuple[int, ...] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _evaluated_artifacts: dict[str, _EvaluatedArtifact] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _qasm_include_cwd: Path | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __len__(self) -> int:
        """Return the number of records."""
        return len(self.records)

    def names(self) -> List[str]:
        """Return the record names, in dataset order."""
        return [r.name for r in self.records]

    def iter_records(self) -> Iterable[CircuitRecord]:
        """Yield the records in dataset order."""
        yield from self.records

    def _verify_root(self, root: Path | None = None) -> None:
        if self._root_identity is not None:
            _verify_directory_identity(
                self.root if root is None else root,
                DATASET_INDEX,
                self._root_identity,
                "Dataset",
            )

    def _artifact_root(self, root: Path) -> Path:
        """Pin unindexed reads to one directory even when an alias moves."""
        if self._root_identity is None:
            with suppress(OSError, RuntimeError):
                return root.resolve(strict=True)
        return root

    def _view(self, records: list[CircuitRecord]) -> "CircuitDataset":
        view = CircuitDataset(self.root, records)
        view._root_identity = self._root_identity
        view._qasm_include_cwd = self._qasm_include_cwd
        return view

    def _load_for_evaluation(self) -> tuple[list[Any], dict[str, _EvaluatedArtifact]]:
        """Capture evaluated inputs that are not fully fixed by the index."""
        artifacts: dict[str, _EvaluatedArtifact] = {}
        if all(
            rec.format == "qpy" and rec._has_artifact_digest() for rec in self.records
        ):
            return self.load_circuits(), artifacts
        # One adjustment owns its snapshots even when a dataset is shared.
        view = copy(self)
        view._evaluated_artifacts = artifacts
        return view.load_circuits(), artifacts

    def load_circuits(self) -> List[Any]:
        """Deserialize every record's circuit, in dataset order.

        A QPY artifact holding several circuits contributes its first one.
        Timing information in the index is restored after deserialization.
        Artifact references and timing, the relative root, and QASM include
        lookup are captured before loading the first circuit.

        Returns:
            One circuit per record.

        Raises:
            OptionalDependencyError: If qiskit is not installed.
            ValueError: If a record has an unknown format, or its artifact is
                missing, unreadable, or empty.  The message names the record.
                Also raised when the loaded dataset's directory or index changes.
        """
        root = Path(self.root).absolute()
        records = [
            replace(record, schedule=deepcopy(record.schedule))
            for record in tuple(self.records)
        ]
        include_cwd = self._qasm_include_cwd
        implicit_include_cwd = include_cwd is None
        if implicit_include_cwd and any(record.format == "qasm" for record in records):
            with suppress(OSError):
                include_cwd = Path.cwd()
        self._verify_root(root)
        artifact_root = self._artifact_root(root)
        try:
            # ``from`` imports the submodule: ``qiskit.qpy`` is only an
            # attribute once something has imported it, which qiskit 2.0
            # itself does not do.
            from qiskit import QuantumCircuit, qpy
        except Exception as e:  # pragma: no cover
            raise OptionalDependencyError("qiskit is required to load circuits") from e

        circuits: List[Any] = []
        for index, rec in enumerate(records):
            path = artifact_root / rec.artifact
            if rec.format not in ("qpy", "qasm"):
                raise ValueError(f"Unknown circuit format: {rec.format}")

            # A truncated or corrupt artifact (an interrupted copy, a partially
            # extracted bundle) otherwise surfaces as a bare struct error with
            # no clue which file is at fault, while every other failure this
            # loader can hit names the offending record.
            try:
                payload = None
                digest = None
                has_digest = rec._has_artifact_digest()
                capture = self._evaluated_artifacts is not None and (
                    rec.format == "qasm" or not has_digest
                )
                if has_digest or capture:
                    # Check and deserialize one snapshot, even if an open
                    # artifact is rewritten between verification and parsing.
                    payload = path.read_bytes()
                    digest = stable_hash_bytes(payload)
                    rec._verify_artifact_digest(digest)
                if rec.format == "qpy":
                    if payload is None:
                        with path.open("rb") as f:
                            loaded = load_qpy(qpy, f)
                    else:
                        loaded = load_qpy(qpy, BytesIO(payload))
                else:
                    use_file_loader = payload is None and implicit_include_cwd
                    if use_file_loader and include_cwd is not None:
                        use_file_loader = False
                        with suppress(OSError):
                            use_file_loader = include_cwd == Path.cwd()
                    if use_file_loader:
                        loaded = [QuantumCircuit.from_qasm_file(str(path))]
                    else:
                        loaded = [
                            _load_qasm_snapshot(
                                path.read_bytes() if payload is None else payload,
                                path,
                                include_cwd=include_cwd,
                            )
                        ]
                if loaded and rec.schedule is not None:
                    restore_circuit_schedule(loaded[0], rec.schedule)
            except Exception as e:
                self._verify_root(root)
                raise ValueError(
                    f"Record at index {index} ({rec.name!r}) has an unreadable "
                    f"{rec.format} artifact {rec.artifact!r}: {e}"
                ) from e
            if not loaded:
                raise ValueError(
                    f"Empty QPY file: record at index {index} ({rec.name!r}) has "
                    f"no circuit in {rec.artifact!r}"
                )
            if capture:
                assert self._evaluated_artifacts is not None
                assert digest is not None and payload is not None
                # Include files are not covered by the program's digest.
                includes = (
                    loaded[0].copy()
                    if rec.format == "qasm" and _has_custom_qasm_includes(payload)
                    else None
                )
                self._evaluated_artifacts[rec.name] = _EvaluatedArtifact(
                    digest, includes
                )
            circuits.append(loaded[0])
        self._verify_root(root)
        return circuits

    def split(
        self, seed: int = 0, frac_train: SupportsFloat = 0.8
    ) -> Tuple["CircuitDataset", "CircuitDataset"]:
        """Split the records at random into a train and a test dataset.

        The records are shuffled with ``numpy.random.default_rng(seed)`` and the
        first ``round(frac_train * len(self))`` of them (Python's ``round``,
        halves to even) form the train half.  ``frac_train`` of 0 or 1 puts
        every record, unshuffled, in one half.  Both halves share this
        dataset's root. Decimal, rational, and extended-precision NumPy
        fractions retain their precision when the cutoff is computed.

        Args:
            seed (default: 0): Seed of the shuffle.
            frac_train (default: 0.8): Fraction of records for the train half.

        Returns:
            ``(train, test)``.

        Raises:
            ValueError: If ``frac_train`` is not a finite, non-boolean number
                in ``[0, 1]``.
        """
        frac = _split_fraction(frac_train)
        n_records = len(self.records)
        zero, one = (Decimal(0), Decimal(1)) if isinstance(frac, Decimal) else (0, 1)
        # Fast paths avoid allocation and RNG work for deterministic outputs.
        if n_records == 0 or frac == zero:
            return self._view([]), self._view(list(self.records))
        if frac == one:
            return self._view(list(self.records)), self._view([])

        rng = np.random.default_rng(seed)
        idx = np.arange(n_records)
        rng.shuffle(idx)
        if isinstance(frac, Decimal):
            # Below this bound the product is less than half a record.
            # Avoid building a huge power of ten for tiny decimal fractions.
            cut = (
                0
                if frac.adjusted() < -len(str(2 * n_records))
                else round(Fraction(*_decimal_ratio(frac)) * n_records)
            )
        else:
            cut = round(frac * n_records)
        cut = min(max(cut, 0), n_records)
        train = [self.records[i] for i in idx[:cut]]
        test = [self.records[i] for i in idx[cut:]]
        return self._view(train), self._view(test)


def _split_fraction(value: SupportsFloat) -> float | Decimal | Fraction:
    """Validate the split fraction without rounding an exact input."""
    invalid = "frac_train must be a finite numeric non-boolean scalar in the inclusive range [0, 1]."
    if isinstance(
        value,
        (
            bool,
            np.bool_,
            complex,
            np.complexfloating,
            np.datetime64,
            np.timedelta64,
            str,
            bytes,
            bytearray,
        ),
    ) or not np.isscalar(value):
        raise ValueError(invalid)

    try:
        if isinstance(value, Decimal):
            fraction: float | Decimal | Fraction = value
            finite = value.is_finite()
        elif isinstance(value, Rational):
            fraction = Fraction(int(value.numerator), int(value.denominator))
            finite = True
        elif isinstance(value, np.floating) and (
            np.finfo(value.dtype).nmant > np.finfo(float).nmant
            or np.finfo(value.dtype).minexp < np.finfo(float).minexp
        ):
            fraction = Fraction(*value.as_integer_ratio())
            finite = True
        else:
            fraction = float(value)
            finite = math.isfinite(fraction)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(invalid) from exc
    if not finite:
        raise ValueError(invalid)
    # Pure Python Decimal comparisons to integers convert the coefficient.
    zero, one = (Decimal(0), Decimal(1)) if isinstance(fraction, Decimal) else (0, 1)
    if fraction < zero or fraction > one:
        raise ValueError("frac_train must be in the inclusive range [0, 1].")
    return fraction


DATASET_INDEX = "qbalance_dataset.json"
_SAFE_ARTIFACT_STEM = re.compile(r"[^A-Za-z0-9._-]+")

# Circuit names are arbitrary user data, but artifact stems become real
# filenames.  Common filesystems cap a single path component at 255 bytes, and
# the stem still has to fit a ``.qpy`` extension plus a de-duplicating ``_N``
# suffix, so keep it comfortably short on every platform.
_MAX_ARTIFACT_STEM = 120
_STEM_DIGEST_LENGTH = 8

# Device names Windows reserves in every directory, with or without an
# extension: writing "con.qpy" there opens the console instead of a file.
_WINDOWS_RESERVED_STEMS = frozenset(
    {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
    | {f"{prefix}{digit}" for prefix in ("COM", "LPT") for digit in "123456789¹²³"}
)
_WINDOWS_RESERVED_CHARACTERS = frozenset('<>:"/\\|?*')


def _sanitize_artifact_stem(value: str, *, fallback: str) -> str:
    """Return a filesystem-safe artifact stem derived from ``value``.

    Args:
        value: Source value used to derive a stem.
        fallback: Fallback stem when the source is empty after sanitization.

    Returns:
        Sanitized stem safe for use as a single filename component.  The stem
        is ASCII-only and length-bounded; an over-long name is truncated and
        given a short digest of the original so distinct names sharing a prefix
        stay distinguishable.  A stem Windows reserves as a device name
        (``CON``, ``COM1``, ...) is prefixed with ``_``.
    """
    # Normalize separators and common traversal patterns before replacing unsupported chars.
    stem = value.replace("/", "_").replace("\\", "_")
    stem = _SAFE_ARTIFACT_STEM.sub("_", stem).strip("._-")
    stem = stem or fallback

    if len(stem) > _MAX_ARTIFACT_STEM:
        # A legacy filesystem name can contain surrogate-escaped bytes.
        digest = stable_hash_bytes(value.encode("utf-8", "surrogatepass"))[
            :_STEM_DIGEST_LENGTH
        ]
        keep = _MAX_ARTIFACT_STEM - _STEM_DIGEST_LENGTH - 1
        stem = f"{stem[:keep].rstrip('._-')}-{digest}"
    # Windows matches reserved names on the part before the first dot, so
    # prefix rather than suffix to move the whole stem off the device name.
    if stem.split(".", 1)[0].upper() in _WINDOWS_RESERVED_STEMS:
        stem = f"_{stem}"
    return stem


def _is_safe_artifact_path(artifact: str) -> bool:
    """Validate that an artifact path is a safe single relative filename."""
    if "/" in artifact or "\\" in artifact or "\x00" in artifact:
        return False

    artifact_path = Path(artifact)
    if artifact_path.is_absolute():
        return False

    parts = artifact_path.parts
    if len(parts) != 1:
        return False

    component = parts[0]
    return component not in {"", ".", ".."}


def _artifact_name_key(artifact: str) -> str:
    """Compare filenames across case-insensitive and normalizing filesystems."""
    return normalize("NFC", artifact.casefold())


def _build_unique_artifact(
    base_name: str, used_artifacts: set[str], *, extension: str = "qpy"
) -> str:
    """Return an artifact filename unique across case and Unicode normalization.

    macOS and Windows filesystems are case-insensitive by default, so
    ``Bell.qpy`` and ``bell.qpy`` are one file there: the second circuit would
    overwrite the first while both records still pointed at it.  Uniqueness is
    therefore decided on the normalized, case-folded name.

    Args:
        base_name: Sanitized artifact stem.
        used_artifacts: Normalized, case-folded artifact names already assigned.
        extension: Artifact format suffix without a leading dot.

    Returns:
        The stem and extension, adding the smallest free suffix ``_N`` when
        needed. The original case is preserved.
    """
    suffix = 0
    while True:
        stem = base_name if suffix == 0 else f"{base_name}_{suffix}"
        artifact = f"{stem}.{extension}"
        if _artifact_name_key(artifact) not in used_artifacts:
            return artifact
        suffix += 1


def _is_portable_artifact_name(artifact: str) -> bool:
    """Whether a basename can be stored in a ZIP and extracted on Windows."""
    device = artifact.partition(".")[0].rstrip(" ").upper()
    return (
        device not in _WINDOWS_RESERVED_STEMS
        and not artifact.endswith((" ", "."))
        and not any(
            char in _WINDOWS_RESERVED_CHARACTERS
            or ord(char) < 32
            or "\ud800" <= char <= "\udfff"
            for char in artifact
        )
    )


def _unique_export_records(records: Sequence[CircuitRecord]) -> list[CircuitRecord]:
    """Give copied records distinct, portable artifact filenames."""
    copied_records = []
    used = {_artifact_name_key(DATASET_INDEX)}
    reserved = used | {_artifact_name_key(record.artifact) for record in records}
    for record in records:
        artifact = record.artifact
        if _artifact_name_key(artifact) in used or not _is_portable_artifact_name(
            artifact
        ):
            stem = _sanitize_artifact_stem(
                Path(artifact.rstrip(" .")).stem, fallback="circuit"
            )
            artifact = _build_unique_artifact(stem, reserved, extension=record.format)
            record = replace(record, artifact=artifact)
            reserved.add(_artifact_name_key(artifact))
        copied_records.append(record)
        used.add(_artifact_name_key(artifact))
    return copied_records


def _build_unique_name(base_name: str, used_names: set[str]) -> str:
    """Return a unique dataset record name while preserving the first name."""
    suffix = 0
    while True:
        name = base_name if suffix == 0 else f"{base_name}_{suffix}"
        if name not in used_names:
            return name
        suffix += 1


def _validate_metadata_json_keys(value: Any, *, index: int, path: str) -> None:
    """Reject metadata mappings that JSON would silently rewrite."""
    if isinstance(value, dict):
        for key, nested in value.items():
            if not isinstance(key, str):
                raise ValueError(
                    f"metadata entry at index {index} has a non-string key at {path}."
                )
            _validate_metadata_json_keys(nested, index=index, path=f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for nested_index, nested in enumerate(value):
            _validate_metadata_json_keys(
                nested, index=index, path=f"{path}[{nested_index}]"
            )


def _normalize_metadata_entry(index: int, metadata: Any) -> Dict[str, Any]:
    """Validate and deep-copy a save_dataset metadata entry."""
    if metadata is None:
        return {}
    if not isinstance(metadata, dict):
        raise ValueError(f"metadata entry at index {index} must be a dict or None.")

    try:
        _validate_metadata_json_keys(metadata, index=index, path="metadata")
    except RecursionError as exc:
        raise ValueError(
            f"metadata entry at index {index} must be JSON-serializable."
        ) from exc
    try:
        normalized = json.loads(
            json.dumps(metadata, allow_nan=False, sort_keys=True),
            object_pairs_hook=_unique_json_object,
        )
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError(
            f"metadata entry at index {index} must be JSON-serializable. {exc}"
        ) from exc

    if not isinstance(normalized, dict):  # Defensive: root was checked above.
        raise ValueError(f"metadata entry at index {index} must be a dict or None.")
    return cast(Dict[str, Any], normalized)


def save_dataset(
    dataset_dir: Path,
    circuits: Sequence[Any],
    metadata: Optional[Sequence[Dict[str, Any]]] = None,
    overwrite: bool = False,
) -> CircuitDataset:
    """Save circuits as a dataset directory and return the dataset.

    Each circuit is written to its own QPY file, and the index
    ``qbalance_dataset.json`` records its name, file and metadata.  A
    circuit's name becomes its record name (``circuit_<i>`` when it has
    none), with ``_1``, ``_2``, ... appended to repeats; file names are
    sanitized, length-bounded and unique ignoring case.  The dataset is
    assembled in a temporary directory and moved into place at the end, so
    a failure leaves no partial dataset and, with ``overwrite=True``, keeps
    the existing one.

    Args:
        dataset_dir: Directory to create.
        circuits: The circuits to save.
        metadata (default: None): One JSON-serializable dict (or ``None``)
            per circuit, stored with its record.
        overwrite (default: False): Whether to replace an existing
            ``dataset_dir``.

    Returns:
        The saved dataset with an absolute root path. If the requested path
        redirects after publication, the root is the path used for publication.

    Raises:
        FileExistsError: If ``dataset_dir`` exists and ``overwrite`` is
            false.
        ValueError: If ``overwrite`` is not a boolean, ``metadata`` does not
            match ``circuits`` in length, or an entry is neither a dict nor
            ``None``, has a non-string key, or is not JSON-serializable.
            Replacing the working directory or an ancestor raises this error.
        TypeError: If an entry in ``circuits`` is not a single circuit.
        OSError: If the output cannot be written or its parent path changes to
            a different directory during staging.
        OptionalDependencyError: If qiskit is not installed.
    """
    return _save_dataset(dataset_dir, circuits, metadata, overwrite=overwrite)


def _save_dataset(
    dataset_dir: Path,
    circuits: Sequence[Any],
    metadata: Optional[Sequence[Dict[str, Any]]] = None,
    *,
    overwrite: bool,
    require_directory: bool = False,
) -> CircuitDataset:
    overwrite = validate_flag("overwrite", overwrite)
    dataset_dir = Path(dataset_dir).absolute()
    # is_symlink() catches a dangling link, which exists() reports as absent.
    if (dataset_dir.exists() or dataset_dir.is_symlink()) and not overwrite:
        raise FileExistsError(f"{dataset_dir} exists (use overwrite=True)")

    try:
        from qiskit import qpy
    except Exception as e:  # pragma: no cover
        raise OptionalDependencyError("qiskit is required to save circuits") from e

    # Capture membership and copy record metadata before any QPY write can
    # call back into code that uses or changes the caller's collections.
    circuits = tuple(circuits)
    md: List[Any] = list(metadata) if metadata is not None else [None] * len(circuits)
    if len(md) != len(circuits):
        raise ValueError("metadata must have the same length as circuits.")
    record_metadata = [_normalize_metadata_entry(i, m) for i, m in enumerate(md)]

    # Assembled beside dataset_dir and swapped in at the end, so a failure
    # leaves no partial dataset and keeps an existing one intact.
    with replacing_directory(
        dataset_dir, overwrite=overwrite, require_directory=require_directory
    ) as tmp_dir:
        records: List[CircuitRecord] = []
        used_names: set[str] = set()
        used_artifacts: set[str] = set()

        for i, (qc, metadata_entry) in enumerate(
            zip(circuits, record_metadata, strict=True)
        ):
            raw_name = getattr(qc, "name", None)
            base_name = f"circuit_{i}" if raw_name is None else str(raw_name)
            if not base_name:
                base_name = f"circuit_{i}"
            name = _build_unique_name(base_name, used_names)
            used_names.add(name)

            safe_stem = _sanitize_artifact_stem(name, fallback=f"circuit_{i}")
            artifact = _build_unique_artifact(safe_stem, used_artifacts)
            used_artifacts.add(_artifact_name_key(artifact))
            out = tmp_dir / artifact
            schedule = _circuit_schedule(qc)
            with out.open("w+b") as f:
                # A record represents exactly one circuit. Let QPY reject an
                # accidental nested collection instead of writing an ensemble.
                dump_qpy(qpy, [qc], f)
                f.seek(0)
                digest = hashlib.file_digest(
                    cast(BufferedRandom, f), "sha256"
                ).hexdigest()
            if schedule is not None:
                schedule["qpy_sha256"] = digest
            records.append(
                CircuitRecord(
                    name=name,
                    artifact=artifact,
                    format="qpy",
                    metadata=metadata_entry,
                    schedule=schedule,
                    artifact_sha256=digest if schedule is None else None,
                )
            )

        dump_json(tmp_dir / DATASET_INDEX, _index_payload(records))
        identity = _directory_identity(tmp_dir, DATASET_INDEX)

    published_root = _published_output_path(
        dataset_dir, tmp_dir.parent / dataset_dir.name
    )
    dataset = CircuitDataset(published_root, records)
    dataset._root_identity = identity
    return dataset


def load_dataset(dataset_dir: Path) -> CircuitDataset:
    """Load the dataset saved in ``dataset_dir``.

    The index is validated in full before anything is deserialized: every
    record needs a unique non-empty ``name``, a unique ``artifact`` that is
    a plain file name present in the directory, a ``format`` of ``"qpy"``
    or ``"qasm"``, and ``metadata`` and ``schedule`` that are objects or
    ``null`` if supplied. Versions 1 and 2 are supported. An index without
    a version is read as version 1.

    Args:
        dataset_dir: Directory holding ``qbalance_dataset.json``.

    Returns:
        The dataset with an absolute root path. Circuits load on demand with
        :meth:`CircuitDataset.load_circuits`.

    Raises:
        OSError: If the index cannot be read (``FileNotFoundError`` when
            ``dataset_dir`` holds none).
        ValueError: If the index is not valid JSON or violates the rules
            above, or if the directory was replaced during the read.
    """
    return _load_dataset(dataset_dir)


def _load_dataset(
    dataset_dir: Path, *, expected_index_digest: str | None = None
) -> CircuitDataset:
    dataset_dir = Path(dataset_dir).absolute()
    identity = _directory_identity(dataset_dir, DATASET_INDEX)
    idx = load_json(dataset_dir / DATASET_INDEX)
    if not isinstance(idx, dict):
        raise ValueError("Dataset index must be a JSON object.")
    if (
        expected_index_digest is not None
        and _index_digest(idx) != expected_index_digest.lower()
    ):
        raise ValueError("Dataset index does not match the balanced workload results.")

    version = idx.get("version", 1)
    if type(version) is not int or version not in (1, _SCHEDULED_INDEX_VERSION):
        raise ValueError(f"Dataset index has an unsupported version: {version!r}.")

    records_data = idx.get("records")
    if not isinstance(records_data, list):
        raise ValueError("Dataset index must contain a 'records' list.")

    records: List[CircuitRecord] = []
    required_fields = {"name", "artifact", "format"}
    allowed_formats = {"qpy", "qasm"}
    seen_names: set[str] = set()
    seen_artifacts: set[str] = set()
    for i, raw_record in enumerate(records_data):
        if not isinstance(raw_record, dict):
            raise ValueError(f"Record at index {i} must be a JSON object.")

        missing = required_fields - raw_record.keys()
        if missing:
            missing_fields = ", ".join(sorted(missing))
            raise ValueError(
                f"Record at index {i} is missing required fields: {missing_fields}."
            )

        name = raw_record["name"]
        artifact = raw_record["artifact"]
        fmt = raw_record["format"]
        if not isinstance(name, str) or not name:
            raise ValueError(f"Record at index {i} has invalid name.")
        if not isinstance(artifact, str) or not artifact:
            raise ValueError(f"Record at index {i} has invalid artifact path.")
        if not _is_safe_artifact_path(artifact):
            raise ValueError(f"Record at index {i} has unsafe artifact path.")
        if not isinstance(fmt, str) or fmt not in allowed_formats:
            raise ValueError(f"Record at index {i} has unsupported format: {fmt!r}.")

        if name in seen_names:
            raise ValueError(
                f"Record at index {i} has duplicate circuit name: {name!r}."
            )
        seen_names.add(name)

        if artifact in seen_artifacts:
            raise ValueError(
                f"Record at index {i} has duplicate artifact path: {artifact!r}."
            )
        seen_artifacts.add(artifact)

        metadata = raw_record.get("metadata", {})
        if metadata is None:
            metadata = {}
        if not isinstance(metadata, dict):
            raise ValueError(f"Record at index {i} has non-object metadata.")

        schedule = (
            raw_record.get("schedule") if version == _SCHEDULED_INDEX_VERSION else None
        )
        if schedule is not None and not isinstance(schedule, dict):
            raise ValueError(f"Record at index {i} has non-object schedule.")

        digest = raw_record.get("artifact_sha256")
        if digest is not None:
            if (
                not isinstance(digest, str)
                or re.fullmatch("[0-9a-fA-F]{64}", digest) is None
            ):
                raise ValueError(
                    f"Record at index {i} has an invalid artifact SHA-256 digest."
                )
            digest = digest.lower()

        artifact_path = dataset_dir / artifact
        if not artifact_path.exists():
            _verify_directory_identity(dataset_dir, DATASET_INDEX, identity, "Dataset")
            raise ValueError(
                f"Record at index {i} points to missing artifact: {artifact!r}."
            )
        if not artifact_path.is_file():
            _verify_directory_identity(dataset_dir, DATASET_INDEX, identity, "Dataset")
            raise ValueError(
                f"Record at index {i} points to non-file artifact: {artifact!r}."
            )

        records.append(
            CircuitRecord(
                name=name,
                artifact=artifact,
                format=fmt,
                metadata=metadata,
                schedule=schedule,
                artifact_sha256=digest,
            )
        )

    _verify_directory_identity(dataset_dir, DATASET_INDEX, identity, "Dataset")
    dataset = CircuitDataset(dataset_dir, records)
    dataset._root_identity = identity
    return dataset


def _qasm_dependencies(
    path: Path, *, include_cwd: Path | None = None
) -> Iterator[tuple[Path, list[Path]]]:
    """Yield the selected includes and search paths that publication could change."""
    pending = [path.absolute()]
    seen = set(pending)
    include_path = None
    while pending:
        current = pending.pop()
        try:
            if not current.is_file():
                continue
            payload = current.read_bytes()
        except OSError:
            continue
        for name in _qasm_include_names(payload):
            if include_path is None:
                # Nested includes still use the initial program's search path.
                include_path = _qasm_include_path(path, include_cwd=include_cwd)
            earlier: list[Path] = []
            for directory in include_path:
                candidate = directory.expanduser() / os.fsdecode(name)
                if candidate.is_file():
                    yield candidate, earlier
                    if candidate not in seen:
                        seen.add(candidate)
                        pending.append(candidate)
                    break
                earlier.append(candidate)
            else:
                # A previously loaded include can disappear during staging.
                # Publishing at any of its search paths would rebind it.
                yield current, earlier


def _dataset_files(dataset: CircuitDataset) -> Iterable[tuple[Path, list[Path]]]:
    """Yield source paths and any locations where a QASM include could be shadowed."""
    root = dataset.root
    index = root / DATASET_INDEX
    if dataset._root_identity is not None or index.exists() or index.is_symlink():
        yield index, []
    artifacts = {record.artifact: record.format for record in dataset.records}

    # A split retains the same root as its sibling. An export must also
    # preserve the records omitted from this view. Manually assembled datasets
    # can have no index, or a stale one, and can still export their own records.
    try:
        payload = load_json(index)
    except (OSError, ValueError):
        payload = None
    records = payload.get("records") if isinstance(payload, dict) else None
    if isinstance(records, list):
        for row in records:
            artifact = row.get("artifact") if isinstance(row, dict) else None
            if (
                isinstance(artifact, str)
                and _is_safe_artifact_path(artifact)
                and artifact not in artifacts
            ):
                artifacts[artifact] = row.get("format")

    for artifact, fmt in artifacts.items():
        source = root / artifact
        yield source, []
        if fmt == "qasm":
            yield from _qasm_dependencies(source, include_cwd=dataset._qasm_include_cwd)


def _publication_path_key(path: Path) -> Path:
    """Compare Windows drive and UNC paths across kernel and ordinary spellings."""
    drive = path.drive
    if not drive.startswith("\\\\?\\"):
        return path
    device = drive[4:]
    if device[:4].casefold() == "unc\\":
        drive = "\\\\" + device[4:]
    elif len(device) == 2 and device[1] == ":":
        drive = device
    else:
        return path
    return path.with_segments(drive + path.root, *path.parts[1:])


def _reaches_published_file(
    paths: Iterable[Path], replacement: Path, files: set[Path], directories: set[Path]
) -> bool:
    """Resolve dataset access paths using the prospective published files."""

    def resolve(path: Path, followed: set[Path]) -> Path | None:
        current = Path(path.anchor)
        for part in path.parts[1:]:
            # A prefix in the replacement must be an actual published directory.
            # Outside it, preserve the filesystem's ordinary include lookup.
            key = _publication_path_key(current)
            if key not in directories and (
                key.is_relative_to(replacement) or not current.is_dir()
            ):
                return None
            if part == "..":
                current = current.parent
                continue
            current /= part
            key = _publication_path_key(current)
            if key.is_relative_to(replacement):
                continue
            try:
                target = current.readlink()
            except OSError:
                continue
            if key in followed:
                return None
            resolved = resolve(current.parent / target, followed | {key})
            if resolved is None:
                return None
            current = resolved
        return current

    for path in paths:
        with suppress(OSError, RuntimeError):
            resolved = resolve(path.absolute(), set())
            if resolved is not None and _publication_path_key(resolved) in files:
                return True
    return False


def check_dataset_output_file(dataset: CircuitDataset, path: Path) -> None:
    """Reject a directory or an output that replaces or shadows a dataset file."""
    if path.is_dir():
        raise IsADirectoryError(f"Output path {path} is a directory")
    exists = path.exists()
    replacement = None
    files: set[Path] = set()
    directories: set[Path] = set()
    # File identity also handles alternate spellings on case-insensitive
    # filesystems and links. An in-memory dataset need not have an index.
    for source, earlier in _dataset_files(dataset):
        source_is_file = source.is_file()
        if exists and source_is_file and source.samefile(path):
            raise ValueError(
                f"Cannot overwrite {path}: it belongs to the source dataset."
            )
        if not earlier and source_is_file:
            continue
        if replacement is None:
            replacement = _publication_path_key(path.parent.resolve() / path.name)
            files = {replacement}
            directories = set(replacement.parents)
        if not source_is_file and _reaches_published_file(
            (source,), replacement, files, directories
        ):
            raise ValueError(
                f"Cannot write {path}: it would change a file of the source dataset."
            )
        if _reaches_published_file(earlier, replacement, files, directories):
            raise ValueError(
                f"Cannot write {path}: it would shadow a QASM include used "
                "by the source dataset."
            )


def check_dataset_output_directory(
    dataset: CircuitDataset, path: Path, *, published_files: Iterable[Path] = ()
) -> None:
    """Protect source files and include precedence for the published relative paths."""
    files = tuple(published_files)
    exists = path.is_dir()
    if not exists and not files:
        return
    published_root = _publication_path_key(path.parent.resolve() / path.name)
    published = {published_root / file for file in files}
    directories = {parent for file in published for parent in file.parents}
    root = Path(dataset.root).absolute()
    resolved_root = root.resolve()
    source_directories = {root, resolved_root, *root.parents, *resolved_root.parents}
    inspected: set[Path] = set()
    for source, earlier in _dataset_files(dataset):
        source_is_file = source.is_file()
        if (
            published
            and not source_is_file
            and _reaches_published_file(
                (source,), published_root, published, directories
            )
        ):
            raise ValueError(
                f"Cannot write {path}: it would change a file of the source dataset."
            )
        if published and _reaches_published_file(
            earlier, published_root, published, directories
        ):
            raise ValueError(
                f"Cannot write {path}: it would shadow a QASM include used "
                "by the source dataset."
            )
        if exists and source_is_file:
            source = source.absolute()
            source_directories.update(source.resolve().parents)
            source_directories.update(source.parents)
            # A link or ancestor may pass through the output directory even
            # when the final destination is elsewhere.
            for target in linked_path_targets(source, inspected):
                source_directories.update(target.parents)
                if target.is_dir():
                    source_directories.add(target)

    if exists:
        destination = path.resolve()
        if destination in source_directories or any(
            parent.is_dir() and destination.samefile(parent)
            for parent in source_directories
        ):
            raise ValueError(
                f"Cannot overwrite {path}: it contains the source dataset or one of its files."
            )


def load_data(name: str) -> CircuitDataset:
    """Load a built-in dataset, materializing it on first use.

    Args:
        name: Built-in dataset name; ``"tiny"`` is the only one.

    Returns:
        The dataset.

    Raises:
        KeyError: If ``name`` is not a built-in dataset.
    """
    from qbalance.builtin_data import get_builtin_dataset_dir

    return load_dataset(get_builtin_dataset_dir(name))
