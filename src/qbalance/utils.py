# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import errno
import hashlib
import json
import math
import os
import secrets
import shutil
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Sized
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import dataclass, field
from fractions import Fraction
from numbers import Integral
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    Iterator,
    Optional,
    Tuple,
    TypeVar,
    cast,
)
from unicodedata import normalize

import numpy as np
from platformdirs import user_cache_dir
from qiskit.circuit import (
    Barrier,
    BreakLoopOp,
    ContinueLoopOp,
    Delay,
    Duration,
    ForLoopOp,
    Measure,
    Operation,
    Store,
)
from qiskit.circuit.classical import expr
from qiskit.circuit.controlflow import (
    BoxOp,
    ControlFlowOp,
    IfElseOp,
    SwitchCaseOp,
    WhileLoopOp,
)

# Concurrent replacements of the same destination can deny one another access
# on Windows.  A fixed set of locks avoids an unbounded path-to-lock registry;
# unrelated paths only serialize in the uncommon event of a hash collision.
_ATOMIC_WRITE_LOCKS = tuple(threading.Lock() for _ in range(64))


def _atomic_write_lock(path: Path) -> threading.Lock:
    normalized_path = os.path.normcase(path.parent.resolve() / path.name)
    return _ATOMIC_WRITE_LOCKS[hash(normalized_path) % len(_ATOMIC_WRITE_LOCKS)]


_DIRECTORY_LOCK_NAME = ".qbalance-write.lock"
_HARD_LINK_UNAVAILABLE = (
    errno.EPERM,
    errno.ENOSYS,
    errno.ENOTSUP,
    errno.EOPNOTSUPP,
    errno.EXDEV,
)


def _directory_lock_marker(directory: Path, file: os.stat_result) -> bytes:
    parent = directory.stat()
    return (
        f"qbalance publication lock {parent.st_dev:x}:{parent.st_ino:x}/"
        f"{file.st_dev:x}:{file.st_ino:x}\n"
    ).encode("ascii")


def _lock_still_named(path: Path, fd: int) -> bool:
    try:
        return os.path.samestat(path.lstat(), os.fstat(fd))
    except FileNotFoundError:
        return False


def _initialize_directory_lock(directory: Path, fd: int) -> None:
    file = os.fstat(fd)
    os.fchmod(fd, stat.S_IMODE(file.st_mode) | stat.S_IRUSR | stat.S_IWUSR)
    os.write(fd, _directory_lock_marker(directory, file))


def _try_posix_rename_noreplace(source: Path, destination: Path) -> bool:
    """Rename without overwriting an existing entry if the filesystem supports it."""
    return _try_posix_rename(source, destination, exchange=False)


def _try_posix_rename_exchange(source: Path, destination: Path) -> bool:
    """Exchange two entries atomically if the filesystem supports it."""
    return _try_posix_rename(source, destination, exchange=True)


def _try_posix_rename(source: Path, destination: Path, *, exchange: bool) -> bool:
    if sys.platform not in {"linux", "darwin"}:
        return False

    from ctypes import CDLL, c_char_p, c_int, c_uint, get_errno

    libc = CDLL(None, use_errno=True)
    source_name, destination_name = os.fsencode(source), os.fsencode(destination)
    if b"\x00" in source_name or b"\x00" in destination_name:
        raise ValueError("embedded null byte")
    if sys.platform == "linux":
        rename = getattr(libc, "renameat2", None)
        if rename is None:
            return False
        rename.argtypes = (c_int, c_char_p, c_int, c_char_p, c_uint)
        at_fdcwd = -100
        rename_noreplace, rename_exchange = 1, 2
        flags = rename_exchange if exchange else rename_noreplace
        result = rename(at_fdcwd, source_name, at_fdcwd, destination_name, flags)
    else:
        rename = getattr(libc, "renamex_np", None)
        if rename is None:
            return False
        rename.argtypes = (c_char_p, c_char_p, c_uint)
        rename_excl, rename_swap = 0x00000004, 0x00000002
        flags = rename_swap if exchange else rename_excl
        result = rename(source_name, destination_name, flags)
    if result == 0:
        return True
    error = get_errno()
    if error == errno.EINVAL or error in _HARD_LINK_UNAVAILABLE:
        return False
    raise OSError(error, os.strerror(error), destination)


def _open_posix_lock_without_hard_links(path: Path, flags: int, mode: int) -> int:
    create_flags = flags | os.O_RDWR | os.O_CREAT | os.O_EXCL
    owner_rw = stat.S_IRUSR | stat.S_IWUSR
    if mode & owner_rw == owner_rw:
        return os.open(path, create_flags, 0o666)

    # Apply the owner's permissions when the name first appears. A child can
    # change its umask without affecting other threads in the publishing process.
    creator = subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            "-c",
            """\
import os
import stat
import sys

try:
    mode = int(sys.argv[3])
    fd = os.open(sys.argv[1], int(sys.argv[2]), mode)
    file = os.fstat(fd)
    if stat.S_IMODE(file.st_mode) != mode:
        os.fchmod(fd, mode)
    print(file.st_dev, file.st_ino)
    os.close(fd)
except OSError as error:
    sys.exit(error.errno or 1)
""",
            os.fspath(path),
            str(create_flags),
            str(mode | owner_rw),
        ],
        umask=0,
        capture_output=True,
        check=False,
    )
    if creator.returncode:
        error = creator.returncode if creator.returncode > 0 else errno.EIO
        raise OSError(error, os.strerror(error), path)

    try:
        fd = os.open(path, flags | os.O_RDWR)
    except FileNotFoundError as error:
        raise FileExistsError(
            errno.EEXIST, "Lock was removed during creation", path
        ) from error
    try:
        file = os.fstat(fd)
        identity = f"{file.st_dev} {file.st_ino}\n".encode("ascii")
        if creator.stdout != identity:
            raise FileExistsError(
                errno.EEXIST, "Lock was replaced during creation", path
            )
    except BaseException:
        os.close(fd)
        raise
    return fd


def _create_posix_directory_lock(path: Path, flags: int) -> Tuple[int, bool]:
    """Publish an openable inode and report whether it still needs its marker."""
    fd, temporary = _create_temporary_file(path.parent, _TEMPORARY_PREFIX, ".lock")
    try:
        try:
            mode = stat.S_IMODE(os.fstat(fd).st_mode)
            _initialize_directory_lock(path.parent, fd)
            try:
                os.link(temporary, path)
            except OSError as error:
                if error.errno not in _HARD_LINK_UNAVAILABLE:
                    raise
                published = _try_posix_rename_noreplace(temporary, path)
            else:
                published = True
        finally:
            temporary.unlink(missing_ok=True)
    except BaseException:
        os.close(fd)
        raise

    if published:
        return fd, False
    os.close(fd)
    return _open_posix_lock_without_hard_links(path, flags, mode), True


@contextmanager
def _posix_directory_write_lock(
    directory: Path, *, name: str = _DIRECTORY_LOCK_NAME
) -> Iterator[None]:
    from fcntl import LOCK_EX, LOCK_UN, flock

    # Opening the directory itself requires list permission. A lock file in
    # that directory only needs the write/search permissions publication uses.
    path = directory / name
    flags = os.O_NONBLOCK | os.O_NOFOLLOW
    while True:
        created = False
        needs_marker = False
        try:
            try:
                fd = os.open(path, flags | os.O_RDWR)
            except PermissionError:
                fd = os.open(path, flags | os.O_RDONLY)
        except FileNotFoundError:
            try:
                fd, needs_marker = _create_posix_directory_lock(path, flags)
                created = True
            except FileExistsError:
                continue
        try:
            file = os.fstat(fd)
            if not stat.S_ISREG(file.st_mode):
                raise FileExistsError(errno.EEXIST, "Lock is not a regular file", path)
            flock(fd, LOCK_EX)
            try:
                # A previous owner may have retired the inode while we waited.
                if not _lock_still_named(path, fd):
                    continue
                removable = created
                if not removable:
                    marker = _directory_lock_marker(directory, file)
                    removable = os.read(fd, len(marker) + 1) == marker
                try:
                    if needs_marker:
                        _initialize_directory_lock(directory, fd)
                    yield
                finally:
                    if removable:
                        with suppress(OSError):
                            if _lock_still_named(path, fd):
                                path.unlink()
                return
            finally:
                # A forked child may still hold an inherited copy of the fd.
                flock(fd, LOCK_UN)
        finally:
            os.close(fd)


@contextmanager
def _legacy_posix_directory_lock(directory: Path) -> Iterator[None]:
    """Also coordinate with older qbalance writers when directory flock is available."""
    from fcntl import LOCK_EX, LOCK_UN, flock

    try:
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    except OSError:
        yield
        return
    locked = False
    try:
        try:
            flock(fd, LOCK_EX)
            locked = True
        except OSError:
            # The current publication lock is already held. Directory flock
            # is only for compatibility with a previous implementation.
            pass
        yield
    finally:
        if locked:
            with suppress(OSError):
                flock(fd, LOCK_UN)
        with suppress(OSError):
            os.close(fd)


@contextmanager
def _directory_write_lock(
    directory: Path, *, name: str | None = None
) -> Iterator[None]:
    """Serialize publication, or acquire an independent named lock."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateMutexW.argtypes = wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR
        kernel.CreateMutexW.restype = wintypes.HANDLE
        kernel.WaitForSingleObject.argtypes = wintypes.HANDLE, wintypes.DWORD
        kernel.WaitForSingleObject.restype = wintypes.DWORD
        kernel.ReleaseMutex.argtypes = (wintypes.HANDLE,)
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        path = os.path.normcase(str(directory.resolve()))
        lock_key = path if name is None else f"{path}\0{name}"
        mutex_name = (
            f"Global\\qbalance-write-{stable_hash_bytes(os.fsencode(lock_key))}"
        )
        mutex = kernel.CreateMutexW(None, False, mutex_name)
        if not mutex:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            result = kernel.WaitForSingleObject(mutex, 0xFFFFFFFF)  # INFINITE
            if result not in (0, 0x80):  # WAIT_OBJECT_0, WAIT_ABANDONED
                raise ctypes.WinError(ctypes.get_last_error())
            try:
                yield
            finally:
                kernel.ReleaseMutex(mutex)
        finally:
            kernel.CloseHandle(mutex)
    else:
        legacy_lock = (
            _legacy_posix_directory_lock(directory) if name is None else nullcontext()
        )
        with (
            _posix_directory_write_lock(directory, name=name or _DIRECTORY_LOCK_NAME),
            legacy_lock,
        ):
            yield


def linked_path_targets(path: Path, inspected: set[Path]) -> Iterable[Path]:
    """Yield the immediate targets of links along an absolute access path."""
    for part in (path, *path.parents):
        if part in inspected:
            continue
        inspected.add(part)
        if part.is_symlink():
            target = part.parent.resolve() / part.readlink()
            yield target
            yield from linked_path_targets(target, inspected)


def _published_output_path(requested: Path, destination: Path) -> Path:
    """Keep the requested spelling when it still reaches the published output."""
    with suppress(OSError):
        if requested.samefile(destination):
            return requested
    return destination


def _resolve_output_directory(directory: Path) -> Path:
    """Resolve the existing prefix without normalizing a missing suffix."""
    ancestor = directory.absolute()
    missing: list[str] = []
    while True:
        try:
            # Some realpath implementations collapse an invalid component
            # before '..'. Validate the operating system's traversal first.
            ancestor.stat()
        except FileNotFoundError:
            parent = ancestor.parent
            if parent == ancestor:
                raise
            missing.append(ancestor.name)
            ancestor = parent
        else:
            return ancestor.resolve(strict=True).joinpath(*reversed(missing))


# Temporary entries are staged under random names beside their destination and
# renamed into place.  tempfile.mkstemp and mkdtemp would pick the names too,
# but they create owner-only entries (0600 and 0700) meant to stay private; the
# rename keeps that mode, so every dataset, workload, report and cache entry
# came out unreadable to anyone else whatever the user's umask.  Creating them
# with the ordinary 0o666 and 0o777 lets the kernel apply the umask, exactly as
# a plain open() or mkdir() of the destination would.
# Keep staging names independent of the destination's basename, which may
# already use the filesystem's full component length.
_TEMPORARY_PREFIX = ".qbalance-"
_TEMPORARY_NAME_ATTEMPTS = 100
_TEMPORARY_FILE_FLAGS = (
    os.O_WRONLY
    | os.O_CREAT
    | os.O_EXCL
    # Without O_BINARY, Windows writes through the descriptor in text mode.
    | getattr(os, "O_BINARY", 0)
    | getattr(os, "O_NOFOLLOW", 0)
)


def _temporary_sibling(directory: Path, prefix: str, suffix: str) -> Path:
    """Return a random absolute path in ``directory``.

    Absolute like tempfile's, so a caller changing the working directory while
    it writes the staged entry still commits the right one.
    """
    name = f"{prefix}{secrets.token_hex(8)}{suffix}"
    return directory.absolute() / name


def _create_temporary_file(
    directory: Path, prefix: str, suffix: str
) -> Tuple[int, Path]:
    """Create a new file in ``directory`` with umask-governed permissions.

    Returns:
        The open, write-only descriptor and the file's path.

    Raises:
        FileExistsError: If no unused name was found.
        OSError: If the file cannot be created.
    """
    for _ in range(_TEMPORARY_NAME_ATTEMPTS):
        candidate = _temporary_sibling(directory, prefix, suffix)
        try:
            return os.open(candidate, _TEMPORARY_FILE_FLAGS, 0o666), candidate
        except FileExistsError:
            continue
    raise FileExistsError(
        errno.EEXIST, "No unused temporary file name found", str(directory)
    )


def _create_temporary_directory(directory: Path, prefix: str) -> Path:
    """Create a new directory in ``directory`` with umask-governed permissions.

    Raises:
        FileExistsError: If no unused name was found.
        OSError: If the directory cannot be created.
    """
    for _ in range(_TEMPORARY_NAME_ATTEMPTS):
        candidate = _temporary_sibling(directory, prefix, "")
        try:
            os.mkdir(candidate, 0o777)
        except FileExistsError:
            continue
        return candidate
    raise FileExistsError(
        errno.EEXIST, "No unused temporary directory name found", str(directory)
    )


def backend_display_name(backend: Any) -> str:
    """Return a readable name for a backend.

    ``BackendV2`` exposes ``name`` as a string attribute, while BackendV1-style
    objects expose it as a method.  A bare ``getattr`` therefore yields a bound
    method -- complete with a memory address -- for precisely the backends that
    most often need naming in a diagnostic.

    Args:
        backend: Backend object (or backend-like handle) to name.

    Returns:
        The backend's name, falling back to its class name.

    Raises:
        None.
    """
    name = getattr(backend, "name", None)
    if callable(name):
        name = name()
    return str(name or backend.__class__.__name__)


def _has_numpy_mask(value: object) -> bool:
    """Check whether a NumPy mask excludes any values."""
    return isinstance(value, np.ma.MaskedArray) and bool(np.ma.is_masked(value))


def finite_float_or_none(value: Any) -> Optional[float]:
    """Convert a real scalar to a finite float, returning None for unusable values."""
    if isinstance(value, np.ndarray):
        if value.ndim != 0 or value.dtype.kind in "Mm" or _has_numpy_mask(value):
            return None
        value = value[()]
        if _has_numpy_mask(value):
            return None
    if isinstance(
        value, (np.ndarray, complex, np.complexfloating, np.datetime64, np.timedelta64)
    ):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if math.isfinite(result) else None


# Qiskit routing and Pauli twirling take unsigned 64-bit seeds.
QISKIT_MAX_SEED = (1 << 64) - 1


def validate_integral(
    name: str,
    value: Any,
    *,
    positive: bool = False,
    non_negative: bool = False,
) -> int:
    """Validate an integer-like option and return it as a builtin ``int``.

    Args:
        name: User-facing option name used in error messages.
        value: Candidate value to validate.
        positive: Require the value to be greater than zero.
        non_negative: Require the value to be zero or greater.

    Returns:
        The validated value as a builtin ``int``.

    Raises:
        ValueError: If the value is a boolean, a timedelta, non-integral, or out of bounds.
    """
    if positive and non_negative:
        raise ValueError("positive and non_negative are mutually exclusive")
    # NumPy registers timedelta64 as Integral despite its unit-dependent conversion.
    if isinstance(value, (bool, np.timedelta64)) or not isinstance(value, Integral):
        if positive:
            raise ValueError(f"{name} must be a positive integer")
        if non_negative:
            raise ValueError(f"{name} must be a non-negative integer")
        raise ValueError(f"{name} must be an integer")

    value_int = int(value)
    if positive and value_int <= 0:
        raise ValueError(f"{name} must be a positive integer")
    if non_negative and value_int < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value_int


def validate_flag(name: str, value: Any) -> bool:
    """Validate a boolean option and return it as a builtin ``bool``.

    Truthiness is not enough: ``execute="no"`` would otherwise run every
    circuit.  NumPy booleans are accepted.

    Args:
        name: User-facing option name used in error messages.
        value: Candidate value to validate.

    Returns:
        The value as a builtin ``bool``.

    Raises:
        ValueError: If the value is not a boolean.
    """
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a boolean")
    return bool(value)


def stable_hash_bytes(data: bytes) -> str:
    """Return the SHA-256 hex digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


def stable_hash_str(s: str) -> str:
    """Return the SHA-256 hex digest of ``s`` encoded as UTF-8.

    Unlike ``hash(s)``, it is the same in every process.
    """
    return stable_hash_bytes(s.encode("utf-8"))


def _replace_with_retry(source: Path, destination: Path) -> None:
    """Replace a path despite brief sharing violations on Windows."""
    for attempt in range(8):
        try:
            os.replace(source, destination)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(min(0.001 * (2**attempt), 0.05))


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` so readers never observe a partial file.

    The payload goes to a temporary file in the destination directory and is
    then renamed into place, which is atomic on every supported platform.  A run
    interrupted mid-write therefore leaves either the previous file or none at
    all, never a truncated one for the next run to choke on.  The file gets the
    permissions the umask gives any newly created file.

    Args:
        path: Destination file path.
        data: Bytes to write.

    Returns:
        None. This method updates state or performs side effects only.

    Raises:
        OSError: If the temporary file cannot be written or renamed.
    """
    path = Path(path).absolute()
    with _atomic_write_lock(path):
        path.parent.mkdir(parents=True, exist_ok=True)
        handle, tmp_path = _create_temporary_file(
            path.parent, prefix=_TEMPORARY_PREFIX, suffix=".tmp"
        )
        try:
            with os.fdopen(handle, "wb") as stream:
                stream.write(data)
            _replace_with_retry(tmp_path, path)
        except BaseException:
            with suppress(OSError):
                tmp_path.unlink(missing_ok=True)
            raise


def _grant_directory_owner_access(path: Path) -> int | None:
    """Allow work in a POSIX staging directory and return its prior mode."""
    if os.name != "posix":
        return None
    file = path.lstat()
    mode = stat.S_IMODE(file.st_mode)
    allowed = mode | stat.S_IRWXU
    if stat.S_ISDIR(file.st_mode) and mode != allowed:
        path.chmod(allowed, follow_symlinks=False)
        return mode
    return None


def _discard_replaced_directory(path: Path) -> None:
    modes: dict[Path, int] = {}

    def grant_access(directory: Path) -> None:
        with suppress(OSError):
            previous = _grant_directory_owner_access(directory)
            if previous is not None:
                modes[directory] = previous

    if os.name == "posix" and not path.is_symlink():
        grant_access(path)
        for directory, children, _ in path.walk():
            for child in children:
                grant_access(directory / child)
    try:
        shutil.rmtree(path, ignore_errors=True)
    finally:
        # Restore surviving children before their parents can lose search access.
        for directory, mode in reversed(modes.items()):
            with suppress(OSError):
                directory.chmod(mode, follow_symlinks=False)


@contextmanager
def _directory_replacement_lock(target: Path) -> Iterator[None]:
    """Keep the old-to-new directory swap indivisible to other writers."""
    if os.name != "posix":
        with _directory_write_lock(target.parent):
            yield
        return
    # The sentinel lives in the stable parent. Use a target-specific name so
    # an ordinary dataset path can also be named like the report lock.
    basename = normalize("NFC", target.name).casefold()
    prefix = ".qbalance-swap-"
    if basename.startswith(prefix):
        prefix = ".qbalance-directory-"
    name = f"{prefix}{stable_hash_bytes(os.fsencode(basename))}.lock"
    with (
        _posix_directory_write_lock(target.parent, name=name),
        _legacy_posix_directory_lock(target.parent),
    ):
        yield


def _contains_working_directory(directory: os.stat_result) -> bool:
    """Check directory identity against the process's current path and ancestors."""
    try:
        current = Path.cwd()
    except FileNotFoundError:
        # An already unlinked working directory has no named ancestor to check.
        return False
    return any(
        os.path.samestat(directory, ancestor.stat())
        for ancestor in (current, *current.parents)
    )


@contextmanager
def replacing_directory(
    target: Path,
    *,
    overwrite: bool = True,
    require_directory: bool = False,
    check_destination: Callable[[Path], None] | None = None,
) -> Iterator[Path]:
    """Yield an empty staging directory that replaces ``target`` on success.

    The staging directory is a sibling of ``target``, so both directories
    are on the same filesystem. When the ``with`` block raises, ``target`` is
    left as it was and the staging directory is removed. On a filesystem
    that supports atomic exchange, a directory overwrite keeps ``target``
    continuously visible. Other overwrites move the old entry aside and put
    it back if publication fails. With ``overwrite=False``, a target created
    while staging is preserved. If the requested parent points to a different
    directory when publication begins, staging is discarded. The new directory
    keeps its creation mode.
    If restoring the previous output fails, the error identifies the
    recovery path beside ``target``.

    Args:
        target: Directory to create or replace.
        overwrite: Whether the commit may replace an existing destination.
        require_directory: Whether an existing destination must be a directory.
        check_destination: Optional validation run under the publication lock
            before the destination changes.

    Yields:
        The staging directory to write the new contents into.

    Raises:
        OSError: If the staging directory cannot be created or swapped in.
        ValueError: If ``overwrite`` is not a boolean or the replacement would
            remove the working directory or an ancestor.
    """
    overwrite = validate_flag("overwrite", overwrite)
    target = Path(target).absolute()
    requested_parent = target.parent
    requested_parent.mkdir(parents=True, exist_ok=True)
    parent = requested_parent.resolve(strict=True)
    parent_stat = parent.stat()
    target = parent / target.name
    staging = _create_temporary_directory(parent, prefix=_TEMPORARY_PREFIX)
    committed = False
    try:
        final_mode = _grant_directory_owner_access(staging)
        yield staging
        if final_mode is not None:
            staging.chmod(final_mode, follow_symlinks=False)
        staged_entry = staging.lstat()
        retired = None
        with _directory_replacement_lock(target), _atomic_write_lock(target):
            if check_destination is not None:
                check_destination(target)
            current_parent = None
            with suppress(FileNotFoundError, NotADirectoryError):
                current_parent = requested_parent.stat()
            if current_parent is None or not os.path.samestat(
                parent_stat, current_parent
            ):
                raise OSError(
                    errno.EBUSY,
                    "Output parent changed during staging",
                    requested_parent,
                )
            try:
                if os.path.lexists(target):
                    if not overwrite:
                        raise FileExistsError(f"{target} exists (use overwrite=True)")
                    previous = target.lstat()
                    is_directory = stat.S_ISDIR(previous.st_mode)
                    if is_directory and _contains_working_directory(previous):
                        raise ValueError(
                            f"Cannot replace {target} because it contains the "
                            "current working directory."
                        )
                    if is_directory and _try_posix_rename_exchange(staging, target):
                        retired = staging
                        committed = True
                    else:
                        backup = Path(f"{staging}.backup")
                        _replace_with_retry(target, backup)
                        retired = backup
                    # Check the entry that was moved, since the destination
                    # can change between an earlier check and publication.
                    if require_directory and not retired.is_dir():
                        raise NotADirectoryError(
                            f"Cannot overwrite {target}: it exists and is not a directory."
                        )
                if not committed:
                    if overwrite or not _try_posix_rename_noreplace(staging, target):
                        _replace_with_retry(staging, target)
                    committed = True
            except BaseException as exc:
                if retired is not None and (committed or not os.path.lexists(target)):
                    try:
                        if committed:
                            if not os.path.samestat(staged_entry, target.lstat()):
                                raise OSError(
                                    errno.EBUSY,
                                    "Published directory was replaced",
                                    target,
                                )
                            if not _try_posix_rename_exchange(staging, target):
                                raise OSError(
                                    errno.ENOTSUP, "Atomic exchange unavailable", target
                                )
                            committed = False
                        else:
                            _replace_with_retry(retired, target)
                    except OSError as restore_error:
                        recovery = (
                            f"The previous output remains at {retired}. "
                            f"Restoring it to {target} failed ({restore_error})."
                        )
                        if isinstance(exc, OSError):
                            raise OSError(f"{exc}. {recovery}") from exc
                        exc.add_note(recovery)
                if (
                    not overwrite
                    and isinstance(exc, OSError)
                    and exc.errno in (errno.EEXIST, errno.ENOTEMPTY)
                ):
                    raise FileExistsError(
                        f"{target} exists (use overwrite=True)"
                    ) from exc
                raise
        # The new contents are in place: failing to delete the old ones must
        # not report the completed replacement as a failure.
        if retired is not None:
            if retired.is_dir() and not retired.is_symlink():
                _discard_replaced_directory(retired)
            else:
                with suppress(OSError):
                    retired.unlink()
    finally:
        if not committed:
            _discard_replaced_directory(staging)


def strict_json_value(value: Any) -> Any:
    """Prepare ``value`` for strict JSON, including NumPy numeric scalars.

    ``json.dumps`` writes NaN and infinity as the bare tokens ``NaN`` and
    ``Infinity``, which are not JSON: strict parsers (JavaScript's
    ``JSON.parse``, most other languages) reject the whole file, and ``jq``
    silently turns ``Infinity`` into ``1.8e308``.  ``null`` is what
    JavaScript's ``JSON.stringify`` writes for them. NumPy numeric and boolean
    scalars and scalar arrays become their native Python equivalents. Masked
    scalars become null. Dictionaries, lists and tuples are converted
    recursively (tuples become lists, as in JSON). Dictionary keys are kept.
    """
    if isinstance(value, np.ndarray) and value.ndim == 0:
        if _has_numpy_mask(value):
            return None
        if value.dtype.kind not in "Mm":
            return strict_json_value(value.item())
    if isinstance(value, (float, np.floating)):
        return finite_float_or_none(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer) and not isinstance(value, np.timedelta64):
        return int(value)
    if isinstance(value, dict):
        return {key: strict_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [strict_json_value(item) for item in value]
    return value


def dump_json(path: Path, obj: Dict[str, Any]) -> None:
    """Write ``obj`` to ``path`` as indented JSON with sorted keys, atomically.

    Raises:
        TypeError: If ``obj`` is not JSON-serializable.
        OSError: If the file cannot be written.
    """
    payload = json.dumps(
        strict_json_value(obj), indent=2, sort_keys=True, allow_nan=False
    )
    atomic_write_bytes(path, payload.encode("utf-8"))


def _unique_json_object(
    pairs: list[tuple[str, Any]], *, description: str = "JSON object"
) -> dict[str, Any]:
    """Reject ambiguous objects before decoding collapses their keys."""
    fields: dict[str, Any] = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError(f"Duplicate key {key!r} in {description}")
        fields[key] = value
    return fields


def _decode_json(
    data: bytes,
    *,
    parse_float: Callable[[str], Any] | None = None,
    parse_int: Callable[[str], Any] | None = None,
) -> Any:
    """Decode JSON bytes using the shared duplicate-key check."""
    return json.loads(
        data,
        object_pairs_hook=_unique_json_object,
        parse_float=parse_float,
        parse_int=parse_int,
    )


def load_json(
    path: Path, *, parse_float: Callable[[str], Any] | None = None
) -> Dict[str, Any]:
    """Read and decode a UTF-8, UTF-16, or UTF-32 JSON file at ``path``.

    ``parse_float`` can preserve decimal tokens for exact validation.

    Raises:
        OSError: If the file cannot be read.
        ValueError: If it cannot be decoded as Unicode JSON or repeats an object key.
    """
    return cast(
        Dict[str, Any], _decode_json(path.read_bytes(), parse_float=parse_float)
    )


def _schedule_inputs(circuit: Any) -> tuple[Any, ...]:
    """Capture the instruction order and operands used for timing."""
    inputs = []
    for operation, qubits, clbits in map(instruction_parts, circuit.data):
        control: Any = None
        if isinstance(operation, (IfElseOp, WhileLoopOp)):
            control = operation.condition
        elif isinstance(operation, SwitchCaseOp):
            labels = tuple(cases for cases, _ in operation.cases_specifier())
            control = operation.target, labels
        elif isinstance(operation, ForLoopOp):
            indices, binder, _ = operation.params
            indexset = indices if isinstance(indices, range) else tuple(indices)
            control = indexset, binder
        elif (store := _classical_store_operation(operation)) is not None:
            control = store.lvalue, store.rvalue
        inputs.append(
            (
                getattr(operation, "base_class", type(operation)),
                operation.name,
                qubits,
                clbits,
                control,
                (
                    (operation.duration, operation.unit)
                    if isinstance(operation, (Delay, BoxOp))
                    else None
                ),
                (
                    tuple(_schedule_inputs(block) for block in operation.blocks)
                    if isinstance(operation, ControlFlowOp)
                    else ()
                ),
            )
        )
    return tuple(inputs)


_ScheduleParameterSlots = tuple[tuple[int, int], ...]


def _target_schedule_parameter_slots(
    circuit: Any, target: Any, durations: Any = None
) -> _ScheduleParameterSlots:
    """Find parameters whose values can change a scheduled gate's timing."""
    from qbalance.transpile._target_operations import target_alias_source
    from qbalance.transpile.noise_aware_layout import _registered_gate_names

    has_bounds = getattr(target, "gate_has_angle_bounds", lambda name: False)
    by_name: dict[str, set[int]] = {}
    aliases: dict[str, tuple[Any, set[int]]] = {}
    for gate_name, registrations in _registered_gate_names(target).items():
        for name in registrations:
            native = target.operation_from_name(name)
            bounded = has_bounds(name)
            positions = {
                index
                for index, param in enumerate(getattr(native, "params", ()))
                if bounded or not getattr(param, "parameters", ())
            }
            by_name.setdefault(gate_name, set()).update(positions)
            if name != gate_name and positions:
                aliases[name] = (native, positions)

    timed_positions: dict[tuple[str, tuple[int, ...]], set[int]] = {}
    for name, qubits, parameters in getattr(
        durations, "duration_by_name_qubits_params", {}
    ):
        timed_positions.setdefault((name, qubits), set()).update(range(len(parameters)))

    def parameter_positions(entry: Any) -> set[int]:
        operation = entry.operation
        positions = by_name.get(operation.name, set())
        alias = aliases.get(operation.name)
        if alias is not None:
            native, alias_positions = alias
            if target_alias_source(operation, operation.name, native) is not None:
                # The carrier dispatches under this registration's name.
                positions = alias_positions
        if timed_positions:
            wires = tuple(bit_index(circuit, bit) for bit in entry.qubits)
            positions = positions | timed_positions.get((operation.name, wires), set())
        return positions

    return tuple(
        (instruction, parameter)
        for instruction, entry in enumerate(circuit.data)
        for parameter in sorted(parameter_positions(entry))
        if parameter < len(getattr(entry.operation, "params", ()))
    )


def _schedule_parameter_inputs(
    circuit: Any, slots: _ScheduleParameterSlots
) -> tuple[Any, ...]:
    values: list[Any] = []
    for instruction, parameter in slots:
        params = getattr(circuit.data[instruction].operation, "params", ())
        current = params[parameter : parameter + 1]
        values.append(
            tuple(
                (
                    (value.dtype.str, value.shape, value.tobytes())
                    if isinstance(value, np.ndarray)
                    else value
                )
                for value in current
            )
        )
    return tuple(values)


def _remember_circuit_schedule(
    circuit: Any,
    *,
    target: Any = None,
    durations: Any = None,
    slots: _ScheduleParameterSlots = (),
) -> None:
    """Associate a fresh or restored schedule with the timed instructions."""
    if getattr(circuit, "op_start_times", None) is not None:
        get_durations = getattr(target, "durations", None)
        if durations is None and callable(get_durations):
            # A provider may supply the scheduler's table independently.
            with suppress(Exception):
                durations = get_durations()
        if target is not None or durations is not None:
            slots = _target_schedule_parameter_slots(circuit, target, durations)
        circuit._qbalance_schedule_inputs = (
            _schedule_inputs(circuit),
            slots,
            _schedule_parameter_inputs(circuit, slots),
        )


_SCHEDULE_LATENCY_FIELDS = ("clbit_write_latency", "conditional_latency")


def _circuit_schedule(circuit: Any) -> dict[str, Any] | None:
    """Collect QPY-omitted timing if it still describes the circuit."""
    starts = getattr(circuit, "op_start_times", None)
    # Qiskit can retain the old start times after instructions are added or removed.
    if starts is None or len(starts) != len(circuit.data):
        return None
    original = getattr(circuit, "_qbalance_schedule_inputs", None)
    slots: _ScheduleParameterSlots = ()
    if original is not None:
        inputs, slots, params = original
        if inputs != _schedule_inputs(circuit) or params != _schedule_parameter_inputs(
            circuit, slots
        ):
            return None
    starts = [strict_json_value(start) for start in starts]
    duration = strict_json_value(circuit._duration)
    unit = circuit._unit
    latencies = {
        name: strict_json_value(latency)
        for name in _SCHEDULE_LATENCY_FIELDS
        if (latency := getattr(circuit, f"_{name}", None)) is not None
    }
    if (
        not all(_is_schedule_time(start) for start in starts)
        or (duration is not None and not _is_schedule_time(duration))
        or not isinstance(unit, str)
        or not all(_is_schedule_time(value) for value in latencies.values())
        or _schedule_timing_conflicts(
            circuit,
            starts,
            duration,
            unit,
            clbit_write_latency=latencies.get("clbit_write_latency", 0),
        )
    ):
        return None
    schedule = {"start_times": starts, "duration": duration, "unit": unit, **latencies}
    if slots:
        schedule["parameter_slots"] = [list(slot) for slot in slots]
    return schedule


def _is_schedule_time(value: Any) -> bool:
    if type(value) not in (int, float):
        return False
    return value >= 0 and (isinstance(value, int) or math.isfinite(value))


_SECONDS_EXPONENT = {"s": 0, "ms": -3, "us": -6, "ns": -9, "ps": -12}
_SCHEDULE_REL_TOLERANCE = 4 * sys.float_info.epsilon


def _time_after(first: int | float | Fraction, second: int | float) -> bool:
    if first <= second:
        return False
    if not isinstance(first, float) and second.is_integer():
        return True
    try:
        return not math.isclose(first, second, rel_tol=_SCHEDULE_REL_TOLERANCE)
    except OverflowError:
        # An exact time outside the float range cannot differ by float roundoff.
        return True


def _schedule_instruction_end(
    start: int | float, length: int | float, exponent: int
) -> int | float | Fraction:
    scale = int(10 ** abs(exponent))
    if start.is_integer():
        exact_start = int(start)
        if length.is_integer():
            whole_length = int(length)
            if exponent < 0:
                return exact_start + Fraction(whole_length, scale)
            return exact_start + whole_length * scale
        exact_scale = Fraction(1, scale) if exponent < 0 else scale
        # Apply roundoff tolerance to the duration itself. The timestamp can be
        # large enough to otherwise hide the entire duration.
        exact_length = Fraction(length) * exact_scale
        return exact_start + exact_length * (1 - Fraction(_SCHEDULE_REL_TOLERANCE))

    with suppress(OverflowError):
        end = start + length * (1 / scale if exponent < 0 else scale)
        if math.isfinite(end):
            return end
    # An accepted integer timestamp or the sum of finite values may exceed
    # binary64's range. Keep the terms exact for the consistency check.
    exact_scale = Fraction(1, scale) if exponent < 0 else scale
    return Fraction(start) + Fraction(length) * exact_scale


def _schedule_instruction_duration(
    operation: Delay | BoxOp, *, round_delay_ticks: bool = True
) -> tuple[Any, str]:
    """Resolve a declared duration when its value is known without a backend."""
    length = operation.duration
    if isinstance(length, expr.Value) and isinstance(length.value, Duration):
        return length.value.value(), length.value.unit()
    if (
        not isinstance(length, expr.Expr)
        or next(expr.iter_identifiers(length), None) is not None
    ):
        return length, operation.unit

    from qiskit.transpiler.exceptions import TranspilerError

    try:
        from qiskit.transpiler.passes.scheduling.time_unit_conversion import (
            _EvalDurationImpl,
        )
    except ImportError:
        return length, operation.unit

    evaluator = _EvalDurationImpl()
    with suppress(
        ArithmeticError, NotImplementedError, TranspilerError, TypeError, ValueError
    ):
        value = length.accept(evaluator)
        if evaluator.in_cycles():
            if round_delay_ticks and isinstance(operation, Delay):
                # Match Qiskit's delay rounding without its conversion warning.
                value = round(value / 1.0)
            return value, "dt"
        return value, "s"
    return length, operation.unit


def _schedule_timing_conflicts(
    circuit: Any,
    starts: list[Any],
    duration: int | float | None,
    unit: str,
    *,
    clbit_write_latency: int | float,
) -> bool:
    """Find impossible starts and conflicts with declared durations."""
    explicit_intervals: dict[Any, tuple[int | float, int | float | Fraction]] = {}
    last_starts: dict[Any, int | float] = {}
    for entry, start in zip(circuit.data, starts, strict=True):
        operation, qubits, clbits = instruction_parts(entry)
        if duration is not None and _time_after(start, duration):
            return True
        wires = qubits
        if isinstance(operation, Measure) and clbit_write_latency == 0:
            # These measurements occupy their destination bits from the start.
            wires += clbits
        for bit in wires:
            if _time_after(last_starts.get(bit, 0), start):
                return True
            if (interval := explicit_intervals.get(bit)) is not None:
                begin, end = interval
                # A positive duration needs time to advance even when the
                # computed end rounds to its start.
                if start <= begin or _time_after(end, start):
                    return True
        if isinstance(operation, (Delay, BoxOp)):
            length, duration_unit = _schedule_instruction_duration(operation)
            length = strict_json_value(length)
            if _is_schedule_time(length) and length > 0:
                exponent: int | None
                if duration_unit == unit:
                    exponent = 0
                elif duration_unit in _SECONDS_EXPONENT and unit in _SECONDS_EXPONENT:
                    exponent = (
                        _SECONDS_EXPONENT[duration_unit] - _SECONDS_EXPONENT[unit]
                    )
                else:
                    # Without a backend, device ticks cannot be converted to seconds.
                    exponent = None
                if exponent is not None:
                    end = _schedule_instruction_end(start, length, exponent)
                    if duration is not None and (
                        duration <= start or _time_after(end, duration)
                    ):
                        return True
                    for bit in qubits:
                        explicit_intervals[bit] = start, end
        for bit in wires:
            last_starts[bit] = max(start, last_starts.get(bit, 0))
    return False


def _load_schedule_parameter_slots(circuit: Any, items: Any) -> _ScheduleParameterSlots:
    if not isinstance(items, list):
        raise ValueError("Invalid circuit schedule parameter slots")
    slots: list[tuple[int, int]] = []
    for item in items:
        if not isinstance(item, list) or len(item) != 2:
            raise ValueError("Invalid circuit schedule parameter slot")
        instruction, parameter = item
        if (
            type(instruction) is not int
            or not 0 <= instruction < len(circuit.data)
            or type(parameter) is not int
            or not 0
            <= parameter
            < len(getattr(circuit.data[instruction].operation, "params", ()))
        ):
            raise ValueError("Invalid circuit schedule parameter slot")
        slots.append((instruction, parameter))
    if len(slots) != len(set(slots)):
        raise ValueError("Duplicate circuit schedule parameter slots")
    return tuple(slots)


def restore_circuit_schedule(circuit: Any, schedule: Any) -> None:
    """Restore per-instruction timing stored alongside a QPY artifact."""
    if schedule is None:
        return
    if not isinstance(schedule, dict):
        raise ValueError("Invalid circuit schedule")
    starts = schedule.get("start_times")
    duration = schedule.get("duration")
    unit = schedule.get("unit")
    latencies = {
        name: schedule[name] for name in _SCHEDULE_LATENCY_FIELDS if name in schedule
    }
    if (
        not isinstance(starts, list)
        or len(starts) != len(circuit.data)
        or not all(_is_schedule_time(start) for start in starts)
        or (duration is not None and not _is_schedule_time(duration))
        or not isinstance(unit, str)
        or not all(_is_schedule_time(value) for value in latencies.values())
        or _schedule_timing_conflicts(
            circuit,
            starts,
            duration,
            unit,
            clbit_write_latency=latencies.get("clbit_write_latency", 0),
        )
    ):
        raise ValueError("Invalid circuit schedule")
    slots = _load_schedule_parameter_slots(circuit, schedule.get("parameter_slots", []))
    circuit._op_start_times = starts.copy()
    circuit._duration = duration
    circuit._unit = unit
    for name, latency in latencies.items():
        setattr(circuit, f"_{name}", latency)
    _remember_circuit_schedule(circuit, slots=slots)


def instruction_parts(entry: Any) -> tuple[Any, tuple[Any, ...], tuple[Any, ...]]:
    """Return instruction, qubits, and clbits for Qiskit and tuple-style entries.

    Args:
        entry: Circuit instruction entry from Qiskit or a lightweight tuple-style stub.

    Returns:
        Tuple containing the operation object, qubit tuple, and clbit tuple.

    Raises:
        ValueError: If the entry cannot be interpreted as a circuit instruction.
    """
    if hasattr(entry, "operation"):
        return entry.operation, tuple(entry.qubits), tuple(entry.clbits)

    try:
        inst, qargs, cargs = entry
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "instruction entry must provide operation, qubits, and clbits"
        ) from exc
    return inst, tuple(qargs), tuple(cargs)


def _replace_control_flow_blocks(operation: Any, blocks: Iterable[Any]) -> Any:
    """Rebuild control flow, preserving labels omitted by stock SwitchCaseOp."""
    replacement = operation.replace_blocks(blocks)
    if (
        getattr(operation, "name", None) == "switch_case"
        and (label := getattr(operation, "label", None)) is not None
    ):
        from qiskit.circuit import SwitchCaseOp

        if type(operation) is SwitchCaseOp and replacement.label != label:
            replacement.label = label
    return replacement


def shares_bit(bits: Any, other: Any) -> bool:
    """Return True when two qubit/clbit collections have a bit in common.

    Uses linear identity/equality comparison rather than set intersection:
    bit objects are not guaranteed to be hashable (lightweight stubs commonly
    are not), and instruction bit tuples are short enough that the scan is free.

    Args:
        bits: First collection of qubit or clbit objects.
        other: Second collection of qubit or clbit objects.

    Returns:
        True when at least one bit appears in both collections.

    Raises:
        None.
    """
    for bit in bits:
        for candidate in other:
            if bit is candidate or bit == candidate:
                return True
    return False


# Instructions that neither change the quantum state nor read a classical bit.
SCHEDULING_DIRECTIVES = frozenset({"barrier", "delay"})


def _is_scheduling_directive(operation: Any) -> bool:
    """Identify scheduling instructions even when a custom gate shares a name."""
    return isinstance(operation, (Barrier, Delay)) or (
        getattr(operation, "name", "") in SCHEDULING_DIRECTIVES
        and not isinstance(operation, Operation)
    )


def _is_measurement(operation: Any) -> bool:
    """Recognize native measurements and lightweight circuit stand-ins."""
    return isinstance(operation, Measure) or (
        not isinstance(operation, Operation)
        and getattr(operation, "name", "") == "measure"
    )


_CONTROL_FLOW_TYPES = {
    BoxOp: "box",
    ForLoopOp: "for_loop",
    IfElseOp: "if_else",
    SwitchCaseOp: "switch_case",
    WhileLoopOp: "while_loop",
}
_CONTROL_FLOW_NAMES = frozenset(_CONTROL_FLOW_TYPES.values())
_CONDITIONAL_FLOW_NAMES = frozenset({"if_else", "while_loop", "switch_case"})


def _control_flow_kind(operation: Any) -> str | None:
    """Identify native control flow even when the instruction name changes."""
    if isinstance(operation, ControlFlowOp):
        return next(
            (
                name
                for cls, name in _CONTROL_FLOW_TYPES.items()
                if isinstance(operation, cls)
            ),
            None,
        )
    name = getattr(operation, "name", None)
    if (
        isinstance(name, str)
        and name in _CONTROL_FLOW_NAMES
        and not isinstance(operation, Operation)
    ):
        return name
    return None


def _is_zero_trip_loop(operation: Any) -> bool:
    """Whether a static loop has an empty iteration set."""
    return (
        _control_flow_kind(operation) == "for_loop"
        and bool(getattr(operation, "blocks", ()))
        and not operation.params[0]
    )


def _is_inactive_control_flow(operation: Any) -> bool:
    """Whether a control-flow instruction provably executes no block."""
    kind = _control_flow_kind(operation)
    if kind in _CONDITIONAL_FLOW_NAMES:
        blocks, known = _statically_reachable_blocks(operation)
        return known and not blocks
    return kind == "for_loop" and _is_zero_trip_loop(operation)


def _classical_store_operation(operation: Any) -> Any | None:
    """Find the Store executed directly or through an Aer instruction wrapper."""
    if isinstance(operation, Store):
        return operation
    if getattr(operation, "name", "") != "aer_store":
        return None

    try:
        from qiskit_aer.library.control_flow_instructions import AerStore
    except ImportError:
        return None
    if isinstance(operation, AerStore) and isinstance(operation.store, Store):
        return operation.store
    return None


def _classical_operands(operation: Any, *, include_write_target: bool) -> Iterator[Any]:
    """Yield classical expressions read by an instruction and optionally written by it."""
    condition = getattr(operation, "condition", None)
    if condition is not None:
        yield (
            condition[0]
            if isinstance(condition, tuple)
            else _lower_literal_clbit_indices(condition)
        )
    elif (
        getattr(operation, "blocks", ())
        and _control_flow_kind(operation) == "switch_case"
    ):
        yield _lower_literal_clbit_indices(operation.target)
    elif (store := _classical_store_operation(operation)) is not None:
        from qiskit.circuit.classical import expr

        if include_write_target:
            yield _lower_literal_clbit_indices(store.lvalue)
        elif isinstance(store.lvalue, expr.Index):
            yield _lower_literal_clbit_indices(store.lvalue.index)
        yield _lower_literal_clbit_indices(store.rvalue)


def _classical_resources(operation: Any) -> tuple[list[Any], list[Any]]:
    """Classical bits and standalone variables referenced outside instruction cargs."""
    operands = list(_classical_operands(operation, include_write_target=True))

    clbits: list[Any] = []
    variables: list[Any] = []
    if operands:
        from qiskit.circuit import ClassicalRegister
        from qiskit.circuit.classical import expr

        for operand in operands:
            for node in expr.iter_vars(expr.lift(operand)):
                if node.standalone:
                    variables.append(node.var)
                elif isinstance(node.var, ClassicalRegister):
                    clbits.extend(node.var)
                else:
                    clbits.append(node.var)
    return clbits, variables


def is_terminal_measurement(
    data: list[tuple[Any, tuple[Any, ...], tuple[Any, ...]]],
    index: int,
    *,
    within_readout_group: bool = False,
) -> bool:
    """Return True when nothing after ``data[index]`` can observe that measurement.

    A measurement is terminal only if no later instruction acts on the measured
    qubit or reads or overwrites its result. Scheduling directives, identity
    stores, and unreachable control-flow arms preserve that result.

    Args:
        data: Instruction parts ``(operation, qubits, clbits)`` in circuit order.
        index: Position of the measurement in ``data``.
        within_readout_group: Allow later measurements of the same qubit or
            into the same bit. The caller must account for those readouts.

    Returns:
        True when the measurement is terminal.

    Raises:
        None.
    """
    _, qargs, cargs = data[index]
    return not _uses_measured_wires(
        data[index + 1 :], qargs, cargs, within_readout_group=within_readout_group
    )


def _uses_measured_wires(
    data: Iterable[tuple[Any, tuple[Any, ...], tuple[Any, ...]]],
    measured_qubits: tuple[Any, ...],
    readout_bits: tuple[Any, ...],
    *,
    within_readout_group: bool = False,
) -> bool:
    """Check what a later instruction can do to the measurement or its wires."""
    for operation, qubits, clbits in executable_instruction_parts(
        data, resolve_literals=True
    ):
        if (
            _is_scheduling_directive(operation)
            or _is_identity_store(operation)
            or (within_readout_group and _is_measurement(operation))
        ):
            continue
        if isinstance(operation, (ForLoopOp, IfElseOp, SwitchCaseOp)):
            if isinstance(operation, ForLoopOp):
                blocks, known = operation.blocks, True
            else:
                blocks, known = _statically_reachable_blocks(operation)
            if known:
                if not blocks:
                    continue
                block = blocks[0]
                measured_inside = tuple(
                    inner
                    for inner, outer in zip(block.qubits, qubits, strict=True)
                    if shares_bit((outer,), measured_qubits)
                )
                readout_inside = tuple(
                    inner
                    for inner, outer in zip(block.clbits, clbits, strict=True)
                    if shares_bit((outer,), readout_bits)
                )
                if (measured_inside or readout_inside) and _uses_measured_wires(
                    block.data,
                    measured_inside,
                    readout_inside,
                    within_readout_group=within_readout_group,
                ):
                    return True
                continue
        if shares_bit(measured_qubits, qubits) or shares_bit(readout_bits, clbits):
            return True
        implicit_clbits, _ = _classical_resources(operation)
        if shares_bit(readout_bits, implicit_clbits):
            return True
    return False


def _is_operation(operation: Any) -> bool:
    """Whether ``operation`` adds to depth and size (it is not a directive)."""
    if getattr(operation, "_directive", False):
        return False
    return not _is_scheduling_directive(operation)


def _counts_as_operation(instruction: Any) -> bool:
    """Whether ``instruction`` adds to depth and size (it is not a directive)."""
    return _is_operation(getattr(instruction, "operation", None))


_T = TypeVar("_T")
_LOOP_JUMPS = frozenset({"break_loop", "continue_loop"})


def _loop_jump_kind(operation: Any) -> str | None:
    """Identify loop exits by type, with names for lightweight stand-ins."""
    if isinstance(operation, BreakLoopOp):
        return "break_loop"
    if isinstance(operation, ContinueLoopOp):
        return "continue_loop"
    if not isinstance(operation, Operation):
        name = getattr(operation, "name", None)
        if isinstance(name, str) and name in _LOOP_JUMPS:
            return name
    return None


def _statically_reachable_blocks(operation: Any) -> tuple[tuple[Any, ...], bool]:
    """Return reachable blocks and whether the branch outcome is known."""
    blocks, condition = _readout_blocks(operation, resolve_constants=True)
    return blocks, condition is not None


def executable_instruction_parts(
    data: Iterable[Any],
    *,
    include_loop_jump: bool = False,
    resolve_literals: bool = False,
) -> Iterator[tuple[Any, tuple[Any, ...], tuple[Any, ...]]]:
    """Yield a block's instructions until every path jumps out of the block.

    Include the jump when copying the executable instructions or tracking where
    control flows next. Branch instructions are yielded before testing whether
    every arm jumps. Metrics can resolve literal conditions before pricing.
    """
    for entry in data:
        parts = instruction_parts(entry)
        operation = parts[0]
        if _loop_jump_kind(operation) is not None:
            if include_loop_jump:
                yield parts
            break
        if resolve_literals:
            if _is_inactive_control_flow(operation):
                continue
        elif _is_zero_trip_loop(operation):
            continue
        yield parts
        if _exits_current_block(operation, resolve_literals=resolve_literals):
            break


def _exits_current_block(operation: Any, *, resolve_literals: bool = False) -> bool:
    """Whether all paths through an instruction jump out of its block."""
    if _loop_jump_kind(operation) is not None:
        return True
    if _control_flow_kind(operation) not in {"box", "if_else", "switch_case"}:
        # A nested loop consumes its own break and continue instructions.
        return False
    blocks, known = (
        _statically_reachable_blocks(operation)
        if resolve_literals
        else (_reachable_measurement_blocks(operation), False)
    )
    return (
        bool(blocks)
        and (known or _measurement_blocks_cover_paths(operation, blocks))
        and all(
            any(
                _exits_current_block(
                    instruction_parts(entry)[0], resolve_literals=resolve_literals
                )
                for entry in block.data
            )
            for block in blocks
        )
    )


def _indexset_length(indices: Sized) -> int:
    """Count loop indices even when a range exceeds the platform length limit."""
    if isinstance(indices, range) and indices:
        step = abs(indices.step)
        span = abs(indices.stop - indices.start)
        return (span + step - 1) // step
    return len(indices)


def _loop_iterations(operation: Any) -> int:
    """Shorten a for loop when its first iteration is guaranteed to break."""
    iterations = _indexset_length(operation.params[0])
    if iterations > 1:
        data = getattr(operation.blocks[0], "data", None) or ()
        for instruction, _, _ in executable_instruction_parts(
            data, include_loop_jump=True, resolve_literals=True
        ):
            if _may_continue_loop(instruction):
                break
            if _exits_current_block(instruction, resolve_literals=True):
                return 1
    return iterations


def _may_continue_loop(operation: Any) -> bool:
    """Whether an instruction may continue the loop that contains it."""
    jump = _loop_jump_kind(operation)
    if jump is not None:
        return jump == "continue_loop"
    if _control_flow_kind(operation) in {"for_loop", "while_loop"}:
        return False
    blocks, _ = _statically_reachable_blocks(operation)
    return any(
        _may_continue_loop(instruction)
        for block in blocks
        for instruction, _, _ in executable_instruction_parts(
            block.data, include_loop_jump=True, resolve_literals=True
        )
    )


def control_flow_cost(
    operation: Any,
    block_cost: Callable[[Any], _T],
    *,
    repeat: Callable[[_T, int], _T],
    worst: Callable[[Iterable[_T]], _T],
) -> Optional[_T]:
    """Return what one execution of a control-flow ``operation`` costs.

    A control-flow instruction stands for the instructions its blocks run, so
    metrics price it by them: a ``for_loop`` runs its body once per index
    unless every path through its first iteration breaks, an
    ``if_else`` or ``switch_case`` its costliest reachable branch, and a
    ``while_loop`` or ``box`` its body once when it can run. A known constant
    condition or switch selector selects a branch at compile time.

    Args:
        operation: The instruction's operation.
        block_cost: Prices one block (a circuit).
        repeat: Combines one body's cost over a number of iterations.
        worst: Picks the costliest of several branches.

    Returns:
        The cost, or ``None`` when ``operation`` has no blocks.
    """
    blocks = getattr(operation, "blocks", None)
    if not blocks:
        return None
    if _control_flow_kind(operation) == "for_loop":
        return repeat(block_cost(blocks[0]), _loop_iterations(operation))
    reachable, _ = _statically_reachable_blocks(operation)
    if not reachable:
        return repeat(block_cost(blocks[0]), 0)
    return worst(block_cost(block) for block in reachable)


def _repeated_count(count: int, times: int) -> int:
    """A count over ``times`` iterations."""
    return count * times


def _largest_count(counts: Iterable[int]) -> int:
    """The largest of several branch counts."""
    return max(counts)


def _needs_executed_metrics(circuit: Any, *, track_store_bits: bool = False) -> bool:
    """Whether blocks, jumps, or precise store dependencies need a custom walk."""
    return any(
        getattr(operation, "blocks", None)
        or _loop_jump_kind(operation) is not None
        or (track_store_bits and _classical_store_operation(operation) is not None)
        for operation, _, _ in map(
            instruction_parts, getattr(circuit, "data", None) or ()
        )
    )


def executed_operation_count(
    circuit: Any,
    counts: Callable[[Any, tuple[Any, ...]], bool],
    *,
    active_definitions: frozenset[int] | None = None,
) -> int:
    """Count the operations one shot of ``circuit`` executes that ``counts``.

    ``counts(operation, qubits)`` decides for an ordinary instruction; a
    control-flow instruction is not counted itself but contributes the count
    of its blocks (see :func:`control_flow_cost`). An empty ``active_definitions``
    enables walking authored readout definitions and tracks their ancestry.
    """
    total = 0
    for operation, qargs, cargs in executable_instruction_parts(
        getattr(circuit, "data", None) or (), resolve_literals=True
    ):
        nested = control_flow_cost(
            operation,
            lambda block: executed_operation_count(
                block, counts, active_definitions=active_definitions
            ),
            repeat=_repeated_count,
            worst=_largest_count,
        )
        if nested is not None:
            total += nested
        elif counts(operation, qargs):
            total += 1
        elif active_definitions is not None:
            definition = _authored_readout_definition(
                operation, cargs, active_definitions
            )
            if definition is not None:
                total += executed_operation_count(
                    definition,
                    counts,
                    active_definitions=active_definitions | {id(definition)},
                )
    return total


def two_qubit_operation_count(circuit: Any) -> int:
    """Count the two-qubit operations one shot of ``circuit`` executes.

    Directives spanning two qubits (a barrier) are not operations, and a
    control-flow instruction on two qubits is no two-qubit gate: it counts
    the two-qubit operations of its blocks instead.
    """
    return executed_operation_count(
        circuit,
        lambda operation, qargs: len(qargs) == 2 and _is_operation(operation),
    )


_DepthWire = tuple[str, Any]
_WireDepths = dict[_DepthWire, int]
# Each output wire lists its input dependencies and their additional layers.
_DepthTransfer = dict[_DepthWire, _WireDepths]


def _append_depth_transfer(previous: _DepthTransfer, step: _DepthTransfer) -> None:
    """Append a dependency transfer after the existing layers in place."""
    updated: _DepthTransfer = {}
    for wire, dependencies in step.items():
        paths: _WireDepths = {}
        for source, offset in dependencies.items():
            for parent, depth in previous.get(source, {source: 0}).items():
                paths[parent] = max(paths.get(parent, 0), depth + offset)
        updated[wire] = paths
    previous.update(updated)


def _block_depth_transfer(
    block: Any, circuit: Any, qargs: tuple[Any, ...], cargs: tuple[Any, ...]
) -> _DepthTransfer:
    """Map a block's depth dependencies onto its caller's wires."""
    ports: dict[_DepthWire, _DepthWire] = {
        ("q", i): ("q", bit_index(circuit, bit)) for i, bit in enumerate(qargs)
    }
    ports.update(
        {("c", i): ("c", bit_index(circuit, bit)) for i, bit in enumerate(cargs)}
    )
    # A block can be reused by multiple instructions. Its local variables
    # are allocated anew each time, while captured variables share a wire.
    ports.update(
        {
            ("var", variable.var): ("var", object())
            for variable in getattr(block, "iter_declared_vars", lambda: ())()
        }
    )
    body: _DepthTransfer = {}
    for step in _depth_steps(block):
        _append_depth_transfer(body, step)
    return {
        ports.get(wire, wire): {
            ports.get(source, source): depth for source, depth in paths.items()
        }
        for wire, paths in body.items()
    }


def _loop_depth_transfer(
    operation: Any, circuit: Any, qargs: tuple[Any, ...], cargs: tuple[Any, ...]
) -> _DepthTransfer:
    """Repeat the loop's depth dependencies by squaring the body transfer."""
    body = operation.blocks[0]
    power = _block_depth_transfer(body, circuit, qargs, cargs)
    captured = {var.var for var in getattr(body, "iter_captured_vars", lambda: ())()}
    entry: _DepthWire = ("entry", None)
    for paths in power.values():
        for source in tuple(paths):
            if source[0] == "var" and source[1] not in captured:
                # Each iteration allocates fresh local variables. Their input
                # layers start at zero while captured variables carry depth.
                paths[entry] = max(paths.get(entry, 0), paths.pop(source))
    repeated: _DepthTransfer = {}
    times = _loop_iterations(operation)
    while times:
        if times & 1:
            _append_depth_transfer(repeated, power)
        times >>= 1
        if times:
            doubled = power.copy()
            _append_depth_transfer(doubled, power)
            power = doubled
    return repeated


def _merge_branch_depths(branches: Iterable[_WireDepths]) -> _WireDepths:
    """Collect the wires reached by any branch and their maximum depth."""
    levels: _WireDepths = {}
    for branch in branches:
        for wire, level in branch.items():
            levels[wire] = max(levels.get(wire, 0), level)
    return levels


def _depth_steps(circuit: Any) -> Iterator[_DepthTransfer]:
    """Yield each instruction's layer dependencies in circuit order."""
    for operation, qargs, cargs in executable_instruction_parts(
        getattr(circuit, "data", None) or (), resolve_literals=True
    ):
        blocks = getattr(operation, "blocks", ())
        kind = _control_flow_kind(operation) if blocks else None
        if kind == "for_loop":
            yield _loop_depth_transfer(operation, circuit, qargs, cargs)
            continue
        implicit_clbits, variables = _classical_resources(operation)
        if not blocks:
            weight = 1 if _is_operation(operation) else 0
        else:
            reachable, known = _statically_reachable_blocks(operation)
            if known and kind in {"if_else", "switch_case"}:
                if reachable:
                    yield _block_depth_transfer(reachable[0], circuit, qargs, cargs)
                continue
            block_levels = _merge_branch_depths(
                _executed_depth(block) for block in reachable
            )
            weight = max(block_levels.values(), default=0)
            # Boxes synchronize their whole interface, even on idle ports.
            # Other block signatures can include wires that only occur after a jump.
            if kind != "box":
                qargs = tuple(
                    bit for i, bit in enumerate(qargs) if ("q", i) in block_levels
                )
                cargs = tuple(
                    bit for i, bit in enumerate(cargs) if ("c", i) in block_levels
                )
            variables.extend(
                var.var
                for var in getattr(operation, "iter_captured_vars", lambda: ())()
                if kind == "box" or ("var", var.var) in block_levels
            )
        wires = [("q", bit_index(circuit, bit)) for bit in qargs]
        wires.extend(
            ("c", bit_index(circuit, bit)) for bit in (*cargs, *implicit_clbits)
        )
        wires.extend(("var", variable) for variable in variables)
        paths = dict.fromkeys(wires, weight)
        yield dict.fromkeys(wires, paths)


def _executed_depth(circuit: Any) -> _WireDepths:
    """Track layers and reachable wires of a circuit and its control-flow blocks."""
    levels: _WireDepths = {}
    for step in _depth_steps(circuit):
        levels.update(
            {
                wire: max(
                    levels.get(source, 0) + depth for source, depth in paths.items()
                )
                for wire, paths in step.items()
            }
        )
    return levels


def operation_depth(circuit: Any) -> int:
    """Return the depth of ``circuit`` counting operations, not directives.

    Qiskit's default depth already skips barriers but counts ``delay``.  A
    scheduled circuit (dynamical decoupling pads every idle window with
    delays) would then be several layers deeper than the same circuit left
    unscheduled, although it runs for exactly as long.  Directives still
    synchronize the wires they touch, as Qiskit's own barrier handling does.

    Qiskit also counts a control-flow instruction as one layer. Here its
    depth depends on the layers its blocks run (see :func:`control_flow_cost`).
    Static loops and statically selected branches preserve the dependencies
    between layers across block boundaries.
    """
    # Qiskit's depth also treats a store with a literal register index as
    # using the whole register. Track the addressed bit instead.
    if _needs_executed_metrics(circuit, track_store_bits=True):
        return max(_executed_depth(circuit).values(), default=0)
    return int(circuit.depth(filter_function=_counts_as_operation))


def operation_size(circuit: Any) -> int:
    """Return the number of operations one shot of ``circuit`` executes.

    Directives are excluded, and a control-flow instruction counts the
    operations its blocks run (see :func:`control_flow_cost`).
    """
    if _needs_executed_metrics(circuit):
        return executed_operation_count(
            circuit, lambda operation, qargs: _is_operation(operation)
        )
    return int(circuit.size(filter_function=_counts_as_operation))


def bit_index(circuit: Any, bit: Any) -> int:
    """Return a stable bit index for Qiskit bit objects and lightweight stubs.

    Args:
        circuit: Circuit that owns ``bit`` when available.
        bit: Qubit or clbit object whose index should be resolved.

    Returns:
        Zero-based bit index.

    Raises:
        AttributeError: Raised when no supported index representation is present.
        ValueError: Raised when the resolved index is negative.
    """
    finder = getattr(circuit, "find_bit", None)
    if callable(finder):
        # Only lookup/conversion failures fall through to the attribute probes
        # below; a successfully resolved but negative index is an error and must
        # not be masked by the fallback path.
        try:
            index: int | None = int(finder(bit).index)
        except Exception:
            index = None
        if index is not None:
            if index < 0:
                raise ValueError("bit index must be non-negative")
            return index

    for attr in ("index", "_index"):
        raw_index = getattr(bit, attr, None)
        if raw_index is None:
            continue
        index_int = int(raw_index)
        if index_int < 0:
            raise ValueError("bit index must be non-negative")
        return index_int

    raise AttributeError("Unable to determine bit index")


def measured_qubits_by_clbit(circuit: Any) -> list[int]:
    """Return the qubit measured into each clbit, ordered by clbit index.

    Measurement mitigation needs the qubit that feeds every classical bit of
    the observed bitstrings.  Compiled circuits are usually wider than the
    number of measured bits, so ``range(num_qubits)`` mismatches the counts
    keys on any backend wider than the logical circuit.  Falls back to
    ``range(num_qubits)`` when no per-clbit mapping can be recovered.

    Args:
        circuit: Compiled circuit whose measurements to inspect.

    Returns:
        Physical qubit index per measured classical bit.

    Raises:
        ValueError: If a control-flow block or instruction definition
            measures, or a classical store can overwrite a final measurement.
    """
    _reject_nested_measurements(circuit)
    mapping = _measurement_map(circuit)
    if not mapping:
        return list(range(int(getattr(circuit, "num_qubits", 0) or 0)))
    return [qubit for _, qubit in sorted(mapping.items())]


def measured_clbits(circuit: Any) -> Optional[list[int]]:
    """Return the classical bits measurements write, in increasing order.

    The ``i``-th entry is the classical bit :func:`measured_qubits_by_clbit`'s
    ``i``-th qubit feeds.  A circuit can carry classical bits no measurement
    writes (``QuantumCircuit(3, 3)`` measuring two qubits), which measurement
    mitigation skips.

    Returns:
        The measured classical bit indices, or ``None`` when no per-bit
        mapping can be recovered (matching the fallback of
        :func:`measured_qubits_by_clbit`).

    Raises:
        ValueError: If a control-flow block or instruction definition
            measures, or a classical store can overwrite a final measurement.
    """
    _reject_nested_measurements(circuit)
    mapping = _measurement_map(circuit)
    return sorted(mapping) if mapping else None


def measured_output_clbits(circuit: Any) -> Optional[tuple[int, ...]]:
    """Identify measurement outputs when they are a subset of the count slots.

    Map measurements inside control-flow blocks and authored definitions through
    each enclosing instruction. Keep slots that can carry a measurement on at
    least one path, including paths that exit or continue a loop early.
    Return ``None`` when all slots are measured or no output map is available.
    Return an empty tuple if assignments replaced all measurement outputs.
    """
    from qiskit import QuantumCircuit

    from qbalance._readout_provenance import measurement_parity_slots

    if not hasattr(circuit, "clbits") or not hasattr(circuit, "data"):
        return None
    paths, measured = _measurement_paths(
        circuit.data, set(), active_definitions=frozenset()
    )
    outputs = paths.get("fallthrough", set())
    if not measured or len(outputs) == len(circuit.clbits):
        return None
    slots = {bit_index(circuit, bit) for bit in outputs}
    if isinstance(circuit, QuantumCircuit):
        # Branch values can establish that writes preserve a readout. Add
        # those slots to the conservative path analysis used by this helper.
        proven_slots, _ = measurement_parity_slots(circuit)
        if proven_slots is None:
            return None
        slots.update(proven_slots)
    return None if len(slots) == len(circuit.clbits) else tuple(sorted(slots))


def _static_indexed_clbit(target: Any) -> Any | None:
    """Resolve a literal classical-register index to the one bit it addresses."""
    from qiskit.circuit import ClassicalRegister
    from qiskit.circuit.classical import expr

    if (
        isinstance(target, expr.Index)
        and isinstance(target.index, expr.Value)
        and isinstance(target.target, expr.Var)
        and isinstance(target.target.var, ClassicalRegister)
        and 0 <= target.index.value < len(target.target.var)
    ):
        return target.target.var[target.index.value]
    return None


def _lower_literal_clbit_indices(expression: Any) -> Any:
    """Replace each fixed register index with an equivalent direct bit reference."""
    from qiskit.circuit.classical import expr

    if isinstance(expression, expr.Index):
        bit = _static_indexed_clbit(expression)
        if bit is not None:
            return expr.lift(bit)
        index = expression.index
        lowered = _lower_literal_clbit_indices(index)
        if lowered is not index:
            return expr.Index(expression.target, lowered, expression.type)
    elif isinstance(expression, (expr.Cast, expr.Unary)):
        operand = expression.operand
        lowered = _lower_literal_clbit_indices(operand)
        if lowered is not operand:
            if isinstance(expression, expr.Cast):
                return expr.Cast(lowered, expression.type, implicit=expression.implicit)
            return expr.Unary(expression.op, lowered, expression.type)
    elif isinstance(expression, expr.Binary):
        left, right = expression.left, expression.right
        left_lowered = _lower_literal_clbit_indices(left)
        right_lowered = _lower_literal_clbit_indices(right)
        if left_lowered is not left or right_lowered is not right:
            return expr.Binary(
                expression.op, left_lowered, right_lowered, expression.type
            )
    return expression


def _neutral_store_operand(source: expr.Binary) -> expr.Expr | None:
    """Remove a same-width Boolean or bitwise neutral literal."""
    from qiskit.circuit.classical import types

    operand, literal = source.left, source.right
    if isinstance(operand, expr.Value):
        operand, literal = literal, operand
    if (
        not isinstance(literal, expr.Value)
        or operand.type != source.type
        or literal.type != source.type
        or not isinstance(literal.value, Integral)
    ):
        return None

    op = source.op
    constant = int(literal.value)
    if isinstance(source.type, types.Bool):
        if op in (expr.Binary.Op.LOGIC_AND, expr.Binary.Op.BIT_AND):
            return operand if constant == 1 else None
        if op in (
            expr.Binary.Op.LOGIC_OR,
            expr.Binary.Op.BIT_OR,
            expr.Binary.Op.BIT_XOR,
        ):
            return operand if constant == 0 else None
    if isinstance(source.type, types.Uint):
        if op == expr.Binary.Op.BIT_AND:
            if (
                constant >= 0
                and constant.bit_count() == constant.bit_length() == source.type.width
            ):
                return operand
        elif op in (expr.Binary.Op.BIT_OR, expr.Binary.Op.BIT_XOR) and constant == 0:
            return operand
    return None


def _is_identity_store(operation: Any) -> bool:
    """Recognize self-copies of classical memory with a fixed destination."""
    store = _classical_store_operation(operation)
    if store is None:
        return False

    destination = _lower_literal_clbit_indices(store.lvalue)
    if not isinstance(destination, expr.Var) or destination.standalone:
        return False
    source = _lower_literal_clbit_indices(store.rvalue)
    # Applying the same Boolean negation or fixed-width complement twice
    # preserves every bit. A width change or cast in between need not.
    while True:
        if (
            isinstance(source, expr.Unary)
            and isinstance(source.operand, expr.Unary)
            and source.op == source.operand.op
            and source.op in (expr.Unary.Op.LOGIC_NOT, expr.Unary.Op.BIT_NOT)
            and source.type == source.operand.type == source.operand.operand.type
        ):
            source = source.operand.operand
        elif isinstance(source, expr.Binary):
            operand = _neutral_store_operand(source)
            if operand is None:
                return False
            source = operand
        else:
            return bool(destination == source)


def _reachable_measurement_blocks(operation: Any) -> tuple[Any, ...]:
    """Return blocks that may execute, excluding zero-trip static loops."""
    if _is_zero_trip_loop(operation):
        return ()
    return tuple(getattr(operation, "blocks", None) or ())


def _constant_classical_value(expression: Any) -> int | None:
    """Evaluate supported expressions whose result is independent of runtime values."""
    # The provenance evaluator can also resolve runtime reads given their state.
    from qbalance._readout_provenance import _known_value

    return _known_value(expression, {})


def _readout_blocks(
    operation: Any, *, resolve_constants: bool = False
) -> tuple[tuple[Any, ...], bool | None]:
    """Select reachable blocks and report a known condition or switch selection."""
    blocks = _reachable_measurement_blocks(operation)
    if not blocks:
        return blocks, None
    kind = (
        _control_flow_kind(operation)
        if resolve_constants
        else getattr(operation, "name", None)
    )
    if resolve_constants and kind == "switch_case":
        from qiskit.circuit.controlflow import CASE_DEFAULT

        selector = _constant_classical_value(getattr(operation, "target", None))
        if selector is None:
            return blocks, None
        default: tuple[Any, ...] = ()
        for labels, block in operation.cases_specifier():
            if selector in labels:
                return (block,), True
            if CASE_DEFAULT in labels:
                default = (block,)
        return default, True

    condition = getattr(operation, "condition", None)
    if condition is None:
        return blocks, None

    from qiskit.circuit.classical import expr, types

    if not isinstance(condition, expr.Expr) or not isinstance(
        condition.type, types.Bool
    ):
        return blocks, None
    if isinstance(condition, expr.Value):
        value = bool(condition.value)
    elif (
        resolve_constants
        and (constant := _constant_classical_value(condition)) is not None
    ):
        value = bool(constant)
    else:
        return blocks, None
    if kind == "if_else":
        return (blocks[:1] if value else blocks[1:]), value
    if kind == "while_loop":
        return (blocks if value else ()), value
    return blocks, None


@dataclass
class _MeasurementAccesses:
    """Possible reads of live measurements and possible classical writes."""

    feedback: set[Any] = field(default_factory=set)
    stores: set[Any] = field(default_factory=set)


def _authored_readout_definition(
    operation: Any, cargs: tuple[Any, ...], active_definitions: frozenset[int]
) -> Any:
    """Find an authored classical scope without synthesizing a definition."""
    if not cargs or isinstance(operation, ControlFlowOp):
        return None
    definition = getattr(operation, "_definition", None)
    if (
        getattr(definition, "num_clbits", None) != len(cargs)
        or id(definition) in active_definitions
    ):
        return None
    return definition


def _measurement_paths(
    data: Iterable[Any],
    incoming: set[Any],
    accesses: _MeasurementAccesses | None = None,
    *,
    active_definitions: frozenset[int] | None = None,
) -> tuple[dict[str, set[Any]], bool]:
    """Find which readouts can survive on each reachable block exit."""
    from qiskit.circuit.classical import expr

    outputs = incoming.copy()
    exits: dict[str, set[Any]] = {}
    measured = False
    for operation, _, cargs in executable_instruction_parts(
        data, include_loop_jump=True
    ):
        if (jump := _loop_jump_kind(operation)) is not None:
            exits.setdefault(jump, set()).update(outputs)
            return exits, measured
        store = _classical_store_operation(operation)
        if store is not None and _is_identity_store(store):
            continue
        blocks, literal_condition = _readout_blocks(operation, resolve_constants=True)
        block_definitions = active_definitions
        if active_definitions is not None:
            definition = _authored_readout_definition(
                operation, cargs, active_definitions
            )
            if definition is not None:
                # Analyze authored provider instructions without merging their
                # local variable scope into the calling circuit.
                blocks, literal_condition = (definition,), True
                block_definitions = active_definitions | {id(definition)}
        if accesses is not None and outputs and literal_condition is None:
            accesses.feedback.update(outputs.intersection(_read_clbits(operation)))
        if _is_measurement(operation):
            measured = True
            outputs.update(cargs)
        elif store is not None:
            stored = set(_stored_clbits(store))
            if accesses is not None:
                accesses.stores.update(stored)
            target = store.lvalue
            if (
                isinstance(target, expr.Var)
                or _static_indexed_clbit(target) is not None
            ):
                outputs.difference_update(stored)

        if blocks:
            kind = _control_flow_kind(operation)
            paths, block_measured = _measurement_block_paths(
                operation,
                blocks,
                cargs,
                outputs,
                accesses,
                literal_condition,
                active_definitions=block_definitions,
            )
            measured = measured or block_measured
            if kind == "while_loop" and literal_condition is True:
                breaking = paths.get("break_loop")
                if breaking is None:
                    return exits, measured
                loopback = paths.get("fallthrough", set()) | paths.get(
                    "continue_loop", set()
                )
                if loopback.difference(outputs, breaking):
                    # A measurement from a previous iteration can survive a
                    # later break. Further iterations cannot add more slots
                    # because the body's readout effects are bit-local.
                    later, _ = _measurement_block_paths(
                        operation,
                        blocks,
                        cargs,
                        loopback,
                        None,
                        literal_condition,
                        active_definitions=block_definitions,
                    )
                    breaking.update(later["break_loop"])
                outputs = breaking
                continue
            if kind in {"for_loop", "while_loop"}:
                # Another iteration can retain a slot, generate it by
                # measuring, or remove it by storing. Any slot that can
                # survive a later exit is already present on a first exit
                # or at the start of the next iteration.
                outputs = set().union(*paths.values())
                continue
            following = paths.pop("fallthrough", None)
            for jump, readouts in paths.items():
                exits.setdefault(jump, set()).update(readouts)
            if following is None:
                return exits, measured
            outputs = following
    exits["fallthrough"] = outputs
    return exits, measured


def _measurement_block_paths(
    operation: Any,
    blocks: tuple[Any, ...],
    cargs: tuple[Any, ...],
    incoming: set[Any],
    accesses: _MeasurementAccesses | None,
    literal_condition: bool | None = None,
    *,
    active_definitions: frozenset[int] | None = None,
) -> tuple[dict[str, set[Any]], bool]:
    """Map the paths of each child block back to its parent's slots."""
    paths: dict[str, set[Any]] = {}
    if literal_condition is None and not _measurement_blocks_cover_paths(
        operation, blocks
    ):
        paths["fallthrough"] = incoming.copy()
    outside = incoming.difference(cargs)
    measured = False
    for block in blocks:
        parent_bits = dict(zip(block.clbits, cargs))
        block_inputs = {bit for bit, outer in parent_bits.items() if outer in incoming}
        block_accesses = _MeasurementAccesses() if accesses is not None else None
        block_paths, block_measured = _measurement_paths(
            block.data,
            block_inputs,
            block_accesses,
            active_definitions=active_definitions,
        )
        measured = measured or block_measured
        for exit_kind, readouts in block_paths.items():
            mapped = paths.setdefault(exit_kind, set())
            mapped.update(outside)
            mapped.update(parent_bits[bit] for bit in readouts)
        if accesses is not None and block_accesses is not None:
            accesses.feedback.update(
                parent_bits[bit] for bit in block_accesses.feedback
            )
            accesses.stores.update(parent_bits[bit] for bit in block_accesses.stores)
    return paths, measured


def _measurement_blocks_cover_paths(operation: Any, blocks: tuple[Any, ...]) -> bool:
    """Whether at least one block is entered on every path."""
    kind = _control_flow_kind(operation)
    if kind in {"box", "for_loop"}:
        return True
    if kind == "if_else":
        return len(blocks) == 2
    if kind != "switch_case":
        return False

    from qiskit.circuit import ClassicalRegister, Clbit
    from qiskit.circuit.classical import types
    from qiskit.circuit.controlflow import CASE_DEFAULT

    labels = [label for cases, _ in operation.cases_specifier() for label in cases]
    if CASE_DEFAULT in labels:
        return True
    target = operation.target
    if isinstance(target, Clbit) or isinstance(
        getattr(target, "type", None), types.Bool
    ):
        width = 1
    elif isinstance(target, ClassicalRegister):
        width = len(target)
    else:
        width = target.type.width
    return len(labels).bit_length() == width + 1 and len(labels) == 1 << width


def measurement_mitigation_layout(
    circuit: Any,
) -> tuple[list[int], Optional[list[int]]]:
    """Return an M3 readout map after checking that errors cannot feed forward."""
    _reject_nested_measurements(circuit)
    mapping = _measurement_map(circuit, reject_feedback=True)
    if not mapping:
        return list(range(int(getattr(circuit, "num_qubits", 0) or 0))), None
    clbits = sorted(mapping)
    return [mapping[clbit] for clbit in clbits], clbits


def _contains_measurement(data: Any, *, include_definitions: bool = False) -> bool:
    """Find reachable measurements, optionally inside authored definitions."""
    active_definitions: frozenset[int] | None = (
        frozenset() if include_definitions else None
    )
    _, measured = _measurement_paths(data, set(), active_definitions=active_definitions)
    return measured


def _reject_nested_measurements(circuit: Any) -> None:
    """Require direct measurements for a physical readout map."""
    try:
        for entry in list(getattr(circuit, "data", None) or []):
            operation, _, clbits = instruction_parts(entry)
            if (
                (clbits or getattr(operation, "blocks", None))
                and not _is_measurement(operation)
                and _contains_measurement((entry,), include_definitions=True)
            ):
                break
        else:
            return
    except ValueError:
        # Not a readable circuit: there is no measurement map to protect.
        return
    raise ValueError(
        "Measurement mitigation needs every measurement at the top level of "
        "the circuit. A measurement inside a control-flow block or an "
        "instruction definition can change the physical readout map."
    )


def _measurement_map(circuit: Any, *, reject_feedback: bool = False) -> Dict[int, int]:
    """Map outputs to their last measurement, detecting classical overwrites."""
    mapping: Dict[int, int] = {}
    overwritten: set[int] = set()
    live_readouts: set[Any] = set()
    feedback: set[int] = set()
    try:
        for entry in list(getattr(circuit, "data", None) or []):
            inst, qargs, cargs = instruction_parts(entry)
            if _is_measurement(inst) and len(qargs) == len(cargs) == 1:
                output = bit_index(circuit, cargs[0])
                mapping[output] = bit_index(circuit, qargs[0])
                overwritten.discard(output)
                if reject_feedback:
                    live_readouts.add(cargs[0])
            elif mapping:
                accesses = _MeasurementAccesses()
                paths, _ = _measurement_paths(
                    (entry,), live_readouts, accesses, active_definitions=frozenset()
                )
                feedback = {bit_index(circuit, bit) for bit in accesses.feedback}
                if feedback:
                    break
                stored = {bit_index(circuit, bit) for bit in accesses.stores}
                overwritten.update(stored.intersection(mapping))
                live_readouts = paths.get("fallthrough", set())
    except Exception:
        if reject_feedback:
            raise
        return {}
    if feedback:
        raise ValueError(
            f"M3 cannot mitigate measurement feedback: classical bits "
            f"{sorted(feedback)} feed a later condition or store."
        )
    if overwritten:
        raise ValueError(
            "A classical store can overwrite the last measurement of classical "
            f"bits {sorted(overwritten)}; their outputs cannot be readout-mitigated."
        )
    return mapping


def _read_clbits(operation: Any) -> Iterator[Any]:
    """Classical reads from an instruction's own condition or store."""
    from qiskit.circuit.classical import expr
    from qiskit.circuit.controlflow import node_resources

    for operand in _classical_operands(operation, include_write_target=False):
        yield from node_resources(expr.lift(operand)).clbits


def _stored_clbits(operation: Any) -> Iterator[Any]:
    """Classical bits a store may write."""
    from qiskit.circuit.classical import expr
    from qiskit.circuit.controlflow import node_resources

    target = operation.lvalue
    indexed_bit = _static_indexed_clbit(target)
    if indexed_bit is not None:
        yield indexed_bit
    else:
        # An unknown index may write any bit of the destination register.
        # The index expression itself is read, so it is not a destination.
        destination = target.target if isinstance(target, expr.Index) else target
        yield from node_resources(destination).clbits


def default_cache_dir(app: str = "qbalance") -> Path:
    """Return the platform's user cache directory for ``app``.

    The path always ends in ``app``: platforms whose cache directory ends
    in another component (``.../app/Cache`` on Windows) get ``app``
    appended.  Nothing is created on disk.
    """
    cache_path = Path(user_cache_dir(app))
    if cache_path.name != app:
        cache_path = cache_path / app
    return cache_path
