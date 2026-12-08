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
import sys
import threading
import time
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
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

import numpy as np
from platformdirs import user_cache_dir

# Concurrent replacements of the same destination can deny one another access
# on Windows.  A fixed set of locks avoids an unbounded path-to-lock registry;
# unrelated paths only serialize in the uncommon event of a hash collision.
_ATOMIC_WRITE_LOCKS = tuple(threading.Lock() for _ in range(64))


def _atomic_write_lock(path: Path) -> threading.Lock:
    normalized_path = os.path.normcase(path.parent.resolve() / path.name)
    return _ATOMIC_WRITE_LOCKS[hash(normalized_path) % len(_ATOMIC_WRITE_LOCKS)]


@contextmanager
def _directory_write_lock(directory: Path) -> Iterator[None]:
    """Serialize publication of related files in an existing directory."""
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
        name = f"Global\\qbalance-write-{stable_hash_bytes(os.fsencode(path))}"
        mutex = kernel.CreateMutexW(None, False, name)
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
        from fcntl import LOCK_EX, flock

        # Lock the directory itself so there is no lockfile to leave behind.
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            flock(fd, LOCK_EX)
            yield
        finally:
            os.close(fd)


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
        value = value.item()
        if _has_numpy_mask(value):
            return None
    if isinstance(value, (complex, np.complexfloating, np.datetime64, np.timedelta64)):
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
        ValueError: If the value is bool, non-integral, or violates bounds.
    """
    if positive and non_negative:
        raise ValueError("positive and non_negative are mutually exclusive")
    if isinstance(value, bool) or not isinstance(value, Integral):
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


@contextmanager
def replacing_directory(
    target: Path, *, overwrite: bool = True, require_directory: bool = False
) -> Iterator[Path]:
    """Yield an empty staging directory that replaces ``target`` on success.

    The staging directory is a sibling of ``target``, so the final rename
    stays on one filesystem.  When the ``with`` block raises, ``target`` is
    left exactly as it was and the staging directory is removed.  Otherwise
    whatever is at ``target`` is moved aside, the staging directory renamed
    into its place, and the old entry deleted; should that rename fail, the
    old entry is put back. With ``overwrite=False``, a target created while
    staging is preserved. The new directory gets the permissions the umask
    gives any newly created directory. If restoring the previous output also
    fails, the error identifies the recovery path beside ``target``.

    Args:
        target: Directory to create or replace.
        overwrite: Whether the commit may replace an existing destination.
        require_directory: Whether an existing destination must be a directory.

    Yields:
        The staging directory to write the new contents into.

    Raises:
        OSError: If the staging directory cannot be created or swapped in.
        ValueError: If ``overwrite`` is not a boolean.
    """
    overwrite = validate_flag("overwrite", overwrite)
    target = Path(target).absolute()
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = _create_temporary_directory(target.parent, prefix=_TEMPORARY_PREFIX)
    committed = False
    try:
        yield staging
        backup = Path(f"{staging}.backup")
        backed_up = False
        with _atomic_write_lock(target):
            try:
                if os.path.lexists(target):
                    if not overwrite:
                        raise FileExistsError(f"{target} exists (use overwrite=True)")
                    _replace_with_retry(target, backup)
                    backed_up = True
                    # Check the entry that was moved, since the destination
                    # can change between an earlier check and the rename.
                    if require_directory and not backup.is_dir():
                        raise NotADirectoryError(
                            f"Cannot overwrite {target}: it exists and is not a directory."
                        )
                _replace_with_retry(staging, target)
                committed = True
            except BaseException as exc:
                if backed_up and not os.path.lexists(target):
                    try:
                        _replace_with_retry(backup, target)
                    except OSError as restore_error:
                        recovery = (
                            f"The previous output remains at {backup}. "
                            f"Restoring it to {target} failed ({restore_error})."
                        )
                        if isinstance(exc, OSError):
                            raise OSError(f"{exc}. {recovery}") from exc
                        exc.add_note(recovery)
                if (
                    not overwrite
                    and isinstance(exc, OSError)
                    and exc.errno == errno.ENOTEMPTY
                ):
                    raise FileExistsError(
                        f"{target} exists (use overwrite=True)"
                    ) from exc
                raise
        # The new contents are in place: failing to delete the old ones must
        # not report the completed replacement as a failure.
        if backed_up:
            if backup.is_dir() and not backup.is_symlink():
                shutil.rmtree(backup, ignore_errors=True)
            else:
                with suppress(OSError):
                    backup.unlink()
    finally:
        if not committed:
            shutil.rmtree(staging, ignore_errors=True)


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


def load_json(path: Path) -> Dict[str, Any]:
    """Read and decode a UTF-8, UTF-16, or UTF-32 JSON file at ``path``.

    Raises:
        OSError: If the file cannot be read.
        ValueError: If it cannot be decoded as Unicode JSON.
    """
    data = json.loads(path.read_bytes())
    return cast(Dict[str, Any], data)


def _circuit_schedule(circuit: Any) -> dict[str, Any] | None:
    """Collect schedule fields omitted from QPY by Qiskit 2."""
    starts = getattr(circuit, "op_start_times", None)
    # Qiskit can retain the old start times after instructions are added or removed.
    if starts is None or len(starts) != len(circuit.data):
        return None
    return {
        "start_times": [strict_json_value(start) for start in starts],
        "duration": strict_json_value(circuit._duration),
        "unit": circuit._unit,
    }


def _is_schedule_time(value: Any) -> bool:
    if type(value) not in (int, float):
        return False
    return value >= 0 and (isinstance(value, int) or math.isfinite(value))


def restore_circuit_schedule(circuit: Any, schedule: Any) -> None:
    """Restore per-instruction timing stored alongside a QPY artifact."""
    if schedule is None:
        return
    if not isinstance(schedule, dict):
        raise ValueError("Invalid circuit schedule")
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
        raise ValueError("Invalid circuit schedule")
    circuit._op_start_times = starts.copy()
    circuit._duration = duration
    circuit._unit = unit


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


def _is_zero_trip_loop(operation: Any) -> bool:
    """Whether a static loop has an empty iteration set."""
    return getattr(operation, "name", "") == "for_loop" and not operation.params[0]


def _classical_operands(operation: Any, *, include_write_target: bool) -> Iterator[Any]:
    """Yield classical expressions read by an instruction and optionally written by it."""
    name = getattr(operation, "name", "")
    condition = getattr(operation, "condition", None)
    if condition is not None:
        yield (
            condition[0]
            if isinstance(condition, tuple)
            else _lower_literal_clbit_indices(condition)
        )
    elif name == "switch_case":
        yield _lower_literal_clbit_indices(operation.target)
    elif name == "store":
        from qiskit.circuit.classical import expr

        if include_write_target:
            yield _lower_literal_clbit_indices(operation.lvalue)
        elif isinstance(operation.lvalue, expr.Index):
            yield _lower_literal_clbit_indices(operation.lvalue.index)
        yield _lower_literal_clbit_indices(operation.rvalue)


def _classical_resources(operation: Any) -> tuple[list[Any], list[Any]]:
    """Classical bits and standalone variables referenced outside instruction cargs."""
    operands = list(_classical_operands(operation, include_write_target=True))

    clbits: list[Any] = []
    variables = [v.var for v in getattr(operation, "iter_captured_vars", lambda: ())()]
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
    data: list[tuple[Any, tuple[Any, ...], tuple[Any, ...]]], index: int
) -> bool:
    """Return True when nothing after ``data[index]`` can observe that measurement.

    A measurement is terminal only if no later instruction acts on the measured
    qubit or touches the classical bit it wrote. Scheduling directives and
    zero-trip loops cannot observe it.

    Args:
        data: Instruction parts ``(operation, qubits, clbits)`` in circuit order.
        index: Position of the measurement in ``data``.

    Returns:
        True when the measurement is terminal.

    Raises:
        None.
    """
    _, qargs, cargs = data[index]
    for later_inst, later_qargs, later_cargs in data[index + 1 :]:
        later_name = getattr(later_inst, "name", "")
        if later_name in SCHEDULING_DIRECTIVES or _is_zero_trip_loop(later_inst):
            continue
        if shares_bit(qargs, later_qargs) or shares_bit(cargs, later_cargs):
            return False
        implicit_clbits, _ = _classical_resources(later_inst)
        if shares_bit(cargs, implicit_clbits):
            return False
    return True


def _is_operation(operation: Any) -> bool:
    """Whether ``operation`` adds to depth and size (it is not a directive)."""
    if getattr(operation, "_directive", False):
        return False
    return getattr(operation, "name", "") not in SCHEDULING_DIRECTIVES


def _counts_as_operation(instruction: Any) -> bool:
    """Whether ``instruction`` adds to depth and size (it is not a directive)."""
    return _is_operation(getattr(instruction, "operation", None))


_T = TypeVar("_T")
_LOOP_JUMPS = frozenset({"break_loop", "continue_loop"})


def executable_instruction_parts(
    data: Iterable[Any],
    *,
    include_loop_jump: bool = False,
) -> Iterator[tuple[Any, tuple[Any, ...], tuple[Any, ...]]]:
    """Yield a block's instructions until every path jumps out of the block.

    Include the jump when copying the executable instructions or tracking where
    control flows next. Branch instructions are yielded before testing whether
    every arm jumps.
    """
    for entry in data:
        parts = instruction_parts(entry)
        operation = parts[0]
        name = getattr(operation, "name", "")
        if name in _LOOP_JUMPS:
            if include_loop_jump:
                yield parts
            break
        if _is_zero_trip_loop(operation):
            continue
        yield parts
        if _exits_current_block(operation):
            break


def _exits_current_block(operation: Any) -> bool:
    """Whether all paths through an instruction jump out of its block."""
    name = getattr(operation, "name", "")
    if name in _LOOP_JUMPS:
        return True
    if name not in {"box", "if_else", "switch_case"}:
        # A nested loop consumes its own break and continue instructions.
        return False
    blocks = _reachable_measurement_blocks(operation)
    return (
        bool(blocks)
        and _measurement_blocks_cover_paths(operation, blocks)
        and all(
            any(
                _exits_current_block(instruction_parts(entry)[0])
                for entry in block.data
            )
            for block in blocks
        )
    )


def _loop_iterations(operation: Any) -> int:
    """Shorten a for loop when its first iteration is guaranteed to break."""
    iterations = len(operation.params[0])
    if iterations > 1:
        for entry in getattr(operation.blocks[0], "data", None) or ():
            instruction = instruction_parts(entry)[0]
            if getattr(instruction, "name", "") == "break_loop":
                return 1
            if _may_continue_loop(instruction):
                return iterations
    return iterations


def _may_continue_loop(operation: Any) -> bool:
    """Whether an instruction may continue the loop that contains it."""
    name = getattr(operation, "name", "")
    if name == "continue_loop":
        return True
    if name in {"for_loop", "while_loop"}:
        return False
    return any(
        _may_continue_loop(instruction_parts(entry)[0])
        for block in getattr(operation, "blocks", None) or ()
        for entry in block.data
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
    unless a direct break is reached on its first iteration, an
    ``if_else`` or ``switch_case`` its costliest branch (an ``if`` without
    ``else`` may run nothing, so its body is the worst case), and a
    ``while_loop`` or ``box`` its body once -- a while loop's iteration count
    is only known at run time, so it is priced by its first pass.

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
    if getattr(operation, "name", "") == "for_loop":
        return repeat(block_cost(blocks[0]), _loop_iterations(operation))
    return worst(block_cost(block) for block in blocks)


def _repeated_count(count: int, times: int) -> int:
    """A count over ``times`` iterations."""
    return count * times


def _largest_count(counts: Iterable[int]) -> int:
    """The largest of several branch counts."""
    return max(counts)


def _needs_executed_metrics(circuit: Any, *, track_store_bits: bool = False) -> bool:
    """Whether blocks, jumps, or precise store dependencies need a custom walk."""
    special_names = _LOOP_JUMPS | {"store"} if track_store_bits else _LOOP_JUMPS
    return any(
        getattr(operation, "blocks", None)
        or getattr(operation, "name", "") in special_names
        for operation, _, _ in map(
            instruction_parts, getattr(circuit, "data", None) or ()
        )
    )


def executed_operation_count(
    circuit: Any, counts: Callable[[Any, tuple[Any, ...]], bool]
) -> int:
    """Count the operations one shot of ``circuit`` executes that ``counts``.

    ``counts(operation, qubits)`` decides for an ordinary instruction; a
    control-flow instruction is not counted itself but contributes the count
    of its blocks (see :func:`control_flow_cost`).
    """
    total = 0
    for operation, qargs, _ in executable_instruction_parts(
        getattr(circuit, "data", None) or ()
    ):
        nested = control_flow_cost(
            operation,
            lambda block: executed_operation_count(block, counts),
            repeat=_repeated_count,
            worst=_largest_count,
        )
        if nested is not None:
            total += nested
        elif counts(operation, qargs):
            total += 1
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


def _executed_depth(circuit: Any) -> int:
    """Depth of ``circuit`` with every control-flow block priced in layers."""
    levels: Dict[Tuple[str, Any], int] = {}
    for operation, qargs, cargs in executable_instruction_parts(
        getattr(circuit, "data", None) or ()
    ):
        weight = control_flow_cost(
            operation,
            _executed_depth,
            repeat=_repeated_count,
            worst=_largest_count,
        )
        if weight is None:
            weight = 1 if _is_operation(operation) else 0
        implicit_clbits, variables = _classical_resources(operation)
        wires = [("q", bit_index(circuit, bit)) for bit in qargs]
        wires.extend(
            ("c", bit_index(circuit, bit)) for bit in (*cargs, *implicit_clbits)
        )
        wires.extend(("var", variable) for variable in variables)
        level = max((levels.get(wire, 0) for wire in wires), default=0) + weight
        for wire in wires:
            levels[wire] = level
    return max(levels.values(), default=0)


def operation_depth(circuit: Any) -> int:
    """Return the depth of ``circuit`` counting operations, not directives.

    Qiskit's default depth already skips barriers but counts ``delay``.  A
    scheduled circuit (dynamical decoupling pads every idle window with
    delays) would then be several layers deeper than the same circuit left
    unscheduled, although it runs for exactly as long.  Directives still
    synchronize the wires they touch, as Qiskit's own barrier handling does.

    Qiskit also counts a control-flow instruction as one layer, whatever its
    blocks run; here it takes the layers its blocks run instead (see
    :func:`control_flow_cost`), so a loop of ten gates is no shallower than
    the ten gates.
    """
    # Qiskit's depth also treats a store with a literal register index as
    # using the whole register. Track the addressed bit instead.
    if _needs_executed_metrics(circuit, track_store_bits=True):
        return _executed_depth(circuit)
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
        ValueError: If a control-flow block measures or a classical store can
            overwrite a final measurement.
    """
    _reject_conditional_measurements(circuit)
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
        ValueError: If a control-flow block measures or a classical store can
            overwrite a final measurement.
    """
    _reject_conditional_measurements(circuit)
    mapping = _measurement_map(circuit)
    return sorted(mapping) if mapping else None


def measured_output_clbits(circuit: Any) -> Optional[tuple[int, ...]]:
    """Identify measurement outputs when they are a subset of the count slots.

    Map measurements inside control-flow blocks through each enclosing
    instruction. Keep slots that can carry a measurement on at least one
    path, including paths that exit or continue a loop early.
    Return ``None`` when all slots are measured or no output map is available.
    Return an empty tuple if assignments replaced all measurement outputs.
    """
    if not hasattr(circuit, "clbits") or not hasattr(circuit, "data"):
        return None
    paths, measured = _measurement_paths(circuit.data, set())
    outputs = paths.get("fallthrough", set())
    if not measured or len(outputs) == len(circuit.clbits):
        return None
    return tuple(sorted(bit_index(circuit, bit) for bit in outputs))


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


def _reachable_measurement_blocks(operation: Any) -> tuple[Any, ...]:
    """Return blocks that may execute, excluding zero-trip static loops."""
    if _is_zero_trip_loop(operation):
        return ()
    return tuple(getattr(operation, "blocks", None) or ())


@dataclass
class _MeasurementAccesses:
    """Possible reads of live measurements and possible classical writes."""

    feedback: set[Any] = field(default_factory=set)
    stores: set[Any] = field(default_factory=set)


def _measurement_paths(
    data: Iterable[Any],
    incoming: set[Any],
    accesses: _MeasurementAccesses | None = None,
) -> tuple[dict[str, set[Any]], bool]:
    """Find which readouts can survive on each reachable block exit."""
    from qiskit.circuit.classical import expr

    outputs = incoming.copy()
    exits: dict[str, set[Any]] = {}
    measured = False
    for operation, _, cargs in executable_instruction_parts(
        data, include_loop_jump=True
    ):
        name = getattr(operation, "name", "")
        if name in _LOOP_JUMPS:
            exits.setdefault(name, set()).update(outputs)
            return exits, measured
        if accesses is not None and outputs:
            accesses.feedback.update(outputs.intersection(_read_clbits(operation)))
        if name == "measure":
            measured = True
            outputs.update(cargs)
        elif name == "store":
            stored = set(_stored_clbits(operation))
            if accesses is not None:
                accesses.stores.update(stored)
            target = operation.lvalue
            if (
                isinstance(target, expr.Var)
                or _static_indexed_clbit(target) is not None
            ):
                outputs.difference_update(stored)

        blocks = _reachable_measurement_blocks(operation)
        if blocks:
            paths, block_measured = _measurement_block_paths(
                operation, blocks, cargs, outputs, accesses
            )
            measured = measured or block_measured
            if name in {"for_loop", "while_loop"}:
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
) -> tuple[dict[str, set[Any]], bool]:
    """Map the paths of each child block back to its parent's slots."""
    paths: dict[str, set[Any]] = {}
    if not _measurement_blocks_cover_paths(operation, blocks):
        paths["fallthrough"] = incoming.copy()
    outside = incoming.difference(cargs)
    measured = False
    for block in blocks:
        parent_bits = dict(zip(block.clbits, cargs))
        block_inputs = {bit for bit, outer in parent_bits.items() if outer in incoming}
        block_accesses = _MeasurementAccesses() if accesses is not None else None
        block_paths, block_measured = _measurement_paths(
            block.data, block_inputs, block_accesses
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
    name = operation.name
    if name in {"box", "for_loop"}:
        return True
    if name == "if_else":
        return len(blocks) == 2
    if name != "switch_case":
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
    _reject_conditional_measurements(circuit)
    mapping = _measurement_map(circuit, reject_feedback=True)
    if not mapping:
        return list(range(int(getattr(circuit, "num_qubits", 0) or 0))), None
    clbits = sorted(mapping)
    return [mapping[clbit] for clbit in clbits], clbits


def _contains_measurement(data: Any) -> bool:
    """Find measurements in executable instructions, including nested blocks."""
    _, measured = _measurement_paths(data, set())
    return measured


def _reject_conditional_measurements(circuit: Any) -> None:
    """Refuse a circuit whose control-flow blocks measure.

    The per-bit map only sees top-level measurements.  A measurement inside a
    control-flow block (``if_else``, ``switch``, a loop, ``box``) acts on the
    block's own bits, may run on only some shots or several times per shot,
    and on the shots an ``if_else`` branch skips leaves its classical bit
    holding whatever it held -- no readout of any one qubit.  Mitigating with
    the top-level map projected such a bit out and restored it as ``0``: a
    circuit whose counts were ``00`` and ``11`` came back as ``00`` and
    ``01``.  Readout mitigation must not be attempted on such a circuit.

    Raises:
        ValueError: If a control-flow block of ``circuit`` measures.
    """
    try:
        conditional = any(
            _contains_measurement(getattr(block, "data", None) or ())
            for entry in list(getattr(circuit, "data", None) or [])
            for block in _reachable_measurement_blocks(instruction_parts(entry)[0])
        )
    except ValueError:
        # Not a readable circuit: there is no measurement map to protect.
        return
    if conditional:
        raise ValueError(
            "Measurement mitigation needs every measurement at the top level of "
            "the circuit: a measurement inside a control-flow block may run on "
            "only some shots, or several times, so its classical bit cannot be "
            "attributed to the readout of one qubit."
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
            name = getattr(inst, "name", "")
            if name == "measure" and len(qargs) == len(cargs) == 1:
                output = bit_index(circuit, cargs[0])
                mapping[output] = bit_index(circuit, qargs[0])
                overwritten.discard(output)
                if reject_feedback:
                    live_readouts.add(cargs[0])
            elif mapping:
                accesses = _MeasurementAccesses()
                paths, _ = _measurement_paths((entry,), live_readouts, accesses)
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
