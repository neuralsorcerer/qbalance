# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import os
import shutil
from contextlib import suppress
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from math import isfinite, lcm
from numbers import Rational
from pathlib import Path
from stat import S_ISDIR, S_ISREG
from tempfile import TemporaryDirectory
from typing import Any, Dict, Iterator, List, Mapping, cast

import numpy as np
from pydantic import TypeAdapter, ValidationError

from qbalance._decimal_values import (
    _decimal_integer,
    _decimal_ratio,
    _format_mean,
    _parse_finite_decimal,
)
from qbalance.strategies import StrategySpec
from qbalance.utils import (
    _decode_json,
    _directory_write_lock,
    _has_numpy_mask,
    _published_output_path,
    _replace_with_retry,
    _resolve_output_directory,
    _try_posix_rename_exchange,
    atomic_write_bytes,
    finite_float_or_none,
)


def _read_matrix_decimal(token: str) -> Decimal | float:
    """Preserve decimal metric tokens within the supported float range."""
    narrowed = float(token)
    return (
        _parse_finite_decimal(token)
        if narrowed != 0.0 and isfinite(narrowed)
        else narrowed
    )


def _read_matrix_integer(token: str) -> int:
    """Read an exact count even when its digits exceed int's conversion limit."""
    try:
        return int(token)
    except ValueError:
        # The JSON decoder has already validated the token's integer syntax.
        return _decimal_integer(token)


def load_matrix(path: Path, *, preserve_decimal: bool = False) -> Dict[str, Any]:
    """Read a matrix results file.

    Args:
        path: JSON file written by ``run_matrix``.
        preserve_decimal: Keep the precision of decimal tokens within the
            supported floating-point range.

    Returns:
        The decoded top-level object.  Use :func:`matrix_results` to
        validate its rows.

    Raises:
        ValueError: If the file cannot be read, is not JSON, or is not a
            JSON object.
    """
    data, _ = _load_matrix_snapshot(path, preserve_decimal=preserve_decimal)
    return data


def _load_matrix_snapshot(
    path: Path, *, preserve_decimal: bool = True
) -> tuple[Dict[str, Any], os.stat_result]:
    """Read the matrix and identify the file whose bytes were read."""
    source = Path(path)
    try:
        with source.open("rb") as stream:
            payload = stream.read()
            source_stat = os.fstat(stream.fileno())
        data = _decode_json(
            payload,
            parse_float=_read_matrix_decimal if preserve_decimal else None,
            parse_int=_read_matrix_integer,
        )
    except (ValueError, InvalidOperation) as exc:
        raise ValueError(f"Invalid matrix JSON in {source}: {exc}") from exc
    except OSError as exc:
        raise ValueError(f"Could not read matrix JSON from {source}: {exc}") from exc

    if not isinstance(data, Mapping):
        raise ValueError(f"Matrix JSON in {source} must be an object.")
    return cast(Dict[str, Any], dict(data)), source_stat


def check_report_output(
    matrix_json: Path, destination: Path, *, source_stat: os.stat_result | None = None
) -> None:
    """Reject a report destination that is a directory or the input matrix."""
    try:
        destination_stat = destination.stat()
    except FileNotFoundError:
        # The matrix may have moved after it was read. Its original access
        # path must still be reserved, including a now-dangling symlink.
        is_matrix = os.path.normcase(os.path.realpath(destination)) == os.path.normcase(
            os.path.realpath(matrix_json)
        )
    else:
        if S_ISDIR(destination_stat.st_mode):
            raise IsADirectoryError(f"Report output {destination} is a directory")
        is_matrix = source_stat is not None and os.path.samestat(
            destination_stat, source_stat
        )
        if not is_matrix:
            with suppress(FileNotFoundError):
                is_matrix = os.path.samestat(destination_stat, matrix_json.stat())
    if is_matrix:
        raise ValueError(
            f"Report output {destination} would overwrite the input matrix"
        )


def write_report(
    matrix_json: Path,
    destination: Path,
    content: str,
    *,
    source_stat: os.stat_result | None = None,
) -> Path:
    """Publish a complete report and preserve the matrix it was rendered from."""
    matrix_json = Path(matrix_json).absolute()
    requested = Path(destination)
    directory = _resolve_output_directory(requested.parent)
    # Filesystem names and legacy JSON labels can contain lone surrogates.
    # Show them as literal escapes while preserving valid Unicode in the report.
    payload = content.encode("utf-8", errors="backslashreplace")
    directory.mkdir(parents=True, exist_ok=True)
    directory = _resolve_output_directory(directory)
    destination = directory / requested.name
    with _directory_write_lock(directory):
        check_report_output(matrix_json, destination, source_stat=source_stat)
        atomic_write_bytes(destination, payload)
    return _published_output_path(requested, destination)


def _backup_report(source: Path, backup: Path, *, preserve_links: bool) -> None:
    """Preserve a report for rollback while keeping it available to readers."""
    if not source.is_symlink():
        try:
            os.link(source, backup)
            return
        except OSError:
            if preserve_links:
                raise
    shutil.copy2(source, backup, follow_symlinks=False)


def _publish_report_pair(staging: Path, markdown: Path, html: Path) -> None:
    """Restore the Markdown file if the HTML publication fails."""
    # The staging directory is removed on exit, so keep this recovery copy
    # beside it in case the filesystem also refuses to restore the old file.
    backup = staging.with_name(f"{staging.name}.backup")
    staged_markdown = staging / markdown.name
    previous = None
    with suppress(FileNotFoundError):
        previous = markdown.lstat()
    preserve_links = (
        previous is not None and S_ISREG(previous.st_mode) and previous.st_nlink > 1
    )
    exchanged = False
    restore_markdown = False
    preserve_backup = False
    try:
        if previous is not None:
            try:
                _backup_report(markdown, backup, preserve_links=preserve_links)
            except OSError as error:
                if not preserve_links and not isinstance(error, PermissionError):
                    raise
                # Exchanging with the staged report keeps the original inode
                # available for rollback even when it cannot be linked or read.
                _replace_with_retry(staged_markdown, backup)
                exchanged = _try_posix_rename_exchange(backup, markdown)
                if not exchanged:
                    if not preserve_links:
                        raise
                    _replace_with_retry(backup, staged_markdown)
                    _replace_with_retry(markdown, backup)
                restore_markdown = True
        if not exchanged:
            _replace_with_retry(staged_markdown, markdown)
            restore_markdown = True
        _replace_with_retry(staging / html.name, html)
    except BaseException as error:
        if restore_markdown:
            try:
                if previous is not None:
                    _replace_with_retry(backup, markdown)
                else:
                    markdown.unlink(missing_ok=True)
            except OSError as restore_error:
                detail = f"Restoring {markdown} failed ({restore_error})."
                if previous is not None:
                    preserve_backup = True
                    detail += f" The previous Markdown report remains at {backup}."
                error.add_note(detail)
        raise
    finally:
        if not preserve_backup:
            with suppress(OSError):
                backup.unlink(missing_ok=True)


def write_report_pair(
    matrix_json: Path,
    out_dir: Path,
    markdown: str,
    html: str,
    *,
    source_stat: os.stat_result | None = None,
) -> list[Path]:
    """Stage both reports, then publish them together with rollback on failure."""
    matrix_json = Path(matrix_json).absolute()
    requested = Path(out_dir)
    out_dir = _resolve_output_directory(requested)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_dir = _resolve_output_directory(out_dir)
    markdown_path = out_dir / "report.md"
    html_path = out_dir / "report.html"
    reports = ((markdown_path, markdown), (html_path, html))
    with TemporaryDirectory(prefix=".qbalance-report-", dir=out_dir) as temporary:
        staging = Path(temporary)
        if os.name == "posix":
            # A restrictive umask must not take write access from staging.
            # The final report files still use that umask when they are created.
            staging.chmod(0o700)
        for destination, content in reports:
            write_report(matrix_json, staging / destination.name, content)
        with _directory_write_lock(out_dir):
            # A destination could have changed while the files were staged.
            for destination, _ in reports:
                check_report_output(matrix_json, destination, source_stat=source_stat)
            _publish_report_pair(staging, markdown_path, html_path)
    return [
        _published_output_path(requested / destination.name, destination)
        for destination, _ in reports
    ]


_BOOLEAN_OPTION: TypeAdapter[bool] = TypeAdapter(bool)
_INTEGER_OPTION: TypeAdapter[int] = TypeAdapter(int)


def _strategy_flag(value: Any) -> bool:
    """Interpret supported legacy Boolean spellings the way StrategySpec does."""
    if isinstance(value, str):
        with suppress(ValidationError):
            return cast(bool, _BOOLEAN_OPTION.validate_python(value))
    return bool(value)


def matrix_results(data: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Validate and return the result rows of a matrix payload.

    Report rendering reads ``backend``, ``strategy`` and ``metrics`` off every
    row.  Matrix files are user-supplied (hand-edited, or written by an older
    release), so validate the shape here and fail with a precise message rather
    than letting a ``KeyError`` escape from the middle of rendering.

    Args:
        data: Decoded matrix payload.

    Returns:
        The validated result rows.

    Raises:
        ValueError: If the payload has no usable ``results`` list, or a row is
            missing or misformats ``backend``, ``strategy``, or ``metrics``.
    """
    results = data.get("results")
    if not isinstance(results, list):
        raise ValueError("Matrix JSON must contain a 'results' list.")

    rows: List[Dict[str, Any]] = []
    for index, row in enumerate(results):
        if not isinstance(row, Mapping):
            raise ValueError(f"Matrix result at index {index} must be an object.")
        backend = row.get("backend")
        if not isinstance(backend, str) or not backend:
            raise ValueError(
                f"Matrix result at index {index} has an invalid 'backend'."
            )
        strategy = row.get("strategy")
        if not isinstance(strategy, Mapping):
            raise ValueError(
                f"Matrix result at index {index} must contain a 'strategy' object."
            )
        factors = strategy.get("zne_factors")
        if (
            _strategy_flag(strategy.get("zne"))
            and factors is not None
            and not isinstance(factors, (list, tuple))
        ):
            raise ValueError(
                f"Matrix result at index {index} has invalid 'zne_factors'. "
                "Expected an array or null."
            )
        metrics = row.get("metrics", {})
        if metrics is None:
            metrics = {}
        if not isinstance(metrics, Mapping):
            raise ValueError(
                f"Matrix result at index {index} has a non-object 'metrics'."
            )
        rows.append(
            {
                "backend": backend,
                "strategy": dict(strategy),
                "metrics": dict(metrics),
            }
        )
    return rows


# StrategySpec's own default, so default-factor strategies stay unlabelled.
_DEFAULT_ZNE_FACTORS = tuple(StrategySpec.model_fields["zne_factors"].default)


def _format_zne_factors(factors: tuple[Any, ...]) -> str:
    """Normalize ZNE labels without merging factors that realize different folds."""
    from qbalance.mitigation.zne import realized_fold_factor

    labels = []
    try:
        for factor in factors:
            narrowed = float(factor)
            label = str(narrowed).removesuffix(".0")
            # StrategySpec stores floats. Keep the original precision for
            # imported rows only when the rounded value changes the fold.
            if (
                not isinstance(factor, float)
                and isfinite(narrowed)
                and narrowed >= 1.0
                and realized_fold_factor(factor) != realized_fold_factor(narrowed)
            ):
                exact = (
                    _parse_finite_decimal(factor) if isinstance(factor, str) else factor
                )
                if isinstance(exact, Decimal):
                    label = format(exact, "f")
                    if "." in label:
                        label = label.rstrip("0").rstrip(".")
                else:
                    label = str(exact)
            labels.append(label)
    except (TypeError, ValueError, OverflowError, InvalidOperation):
        return str(factors)
    return "|".join(labels)


_DEFAULT_ZNE_FACTOR_LABEL = _format_zne_factors(_DEFAULT_ZNE_FACTORS)


def strategy_key(spec: Dict[str, Any]) -> str:
    """Return the report row label for one strategy.

    Report rows are grouped by this key, so two strategies that compile or
    execute differently must never produce the same one.  Knobs that do not
    change behavior under the rest of the spec (for example ``zne_degree`` when
    ``zne`` is off) are deliberately left out so labels stay readable; those
    strategies really do describe the same experiment.

    Args:
        spec: A serialized strategy (``StrategySpec.model_dump()``).

    Returns:
        A comma-separated label such as
        ``"opt2,route=sabre,twirl4,mthree"``.
    """

    def integer_option(key: str, default: Any = None) -> Any:
        value = spec.get(key, default)
        if isinstance(value, Decimal):
            # Matrix JSON keeps decimal tokens exact. Equivalent integer
            # spellings must share a report row. Compare Decimals to avoid
            # pure Python Decimal's bounded integer string conversion.
            if value.is_finite() and isfinite(float(value)):
                integral = value.to_integral_value()
                if value == integral:
                    return int(integral)
            return str(value)
        if isinstance(value, float) and value.is_integer():
            return int(value)
        if isinstance(value, str):
            with suppress(ValidationError):
                return _INTEGER_OPTION.validate_python(value)
        return value

    parts = []
    default_level = StrategySpec.model_fields["optimization_level"].default
    parts.append(f"opt{integer_option('optimization_level', default_level)}")
    lm = spec.get("layout_method")
    rm = spec.get("routing_method")
    tm = spec.get("translation_method")
    if lm:
        parts.append(f"layout={lm}")
    if rm:
        parts.append(f"route={rm}")
    # An empty translation name bypasses the backend-selected plugin.
    if tm is not None:
        parts.append(f"xlate={tm}")
    seed_transpiler = integer_option("seed_transpiler", 0)
    if seed_transpiler != 0:
        parts.append(f"seedt={seed_transpiler}")
    pauli_twirling = _strategy_flag(spec.get("pauli_twirling"))
    measurement_twirling = _strategy_flag(spec.get("measurement_twirling"))
    if pauli_twirling:
        parts.append(f"twirl{integer_option('num_twirls', 1)}")
    if _strategy_flag(spec.get("dynamical_decoupling")):
        sequence = spec.get("dd_sequence", "XY4")
        with suppress(ValueError):
            sequence = StrategySpec._normalize_dd_sequence(sequence)
        parts.append(f"dd={sequence}")
    if measurement_twirling:
        # num_twirls sets the number of flip patterns too; with Pauli twirling
        # on, the twirl label above already carries it.
        num_twirls = integer_option("num_twirls", 1)
        if not pauli_twirling and num_twirls != 1:
            parts.append(f"meas_twirl{num_twirls}")
        else:
            parts.append("meas_twirl")
    if pauli_twirling or measurement_twirling:
        seed_suppression = integer_option("seed_suppression", 0)
        if seed_suppression != 0:
            parts.append(f"seeds={seed_suppression}")
    if _strategy_flag(spec.get("mthree")):
        parts.append("mthree")
    if _strategy_flag(spec.get("zne")):
        parts.append("zne")
        zne_degree = integer_option("zne_degree", 1)
        if zne_degree != 1:
            parts.append(f"zdeg={zne_degree}")
        zne_factors = tuple(spec.get("zne_factors", _DEFAULT_ZNE_FACTORS) or ())
        factor_label = _format_zne_factors(zne_factors)
        if factor_label != _DEFAULT_ZNE_FACTOR_LABEL:
            parts.append(f"zf={factor_label}")
    if _strategy_flag(spec.get("cutting")):
        parts.append(f"cut{integer_option('max_subcircuit_qubits')}")
    resilience_level = integer_option("resilience_level")
    if resilience_level is not None:
        parts.append(f"res={resilience_level}")
    # A method name may itself contain the separator for the next field.
    return ",".join(part.replace("\\", "\\\\").replace(",", "\\,") for part in parts)


def _metric_scalar(value: Any) -> Any:
    """Read the value in an unmasked zero-dimensional array."""
    if isinstance(value, np.ndarray) and value.ndim == 0 and not _has_numpy_mask(value):
        return value[()]
    return value


def sort_value(value: Any) -> float:
    """Return a total-order sort key: non-finite/missing values sort last.

    ``aggregate`` emits NaN for metrics with no finite samples; NaN compares
    False against everything, which makes ``list.sort`` ordering depend on
    input order. Mapping NaN (and any unparsable value) to +inf keeps report
    tables deterministic.
    """
    if isinstance(_metric_scalar(value), (bool, np.bool_)):
        return float("inf")
    number = finite_float_or_none(value)
    return number if number is not None else float("inf")


# Metrics a matrix trial records when one of its stages fails.  A failed
# execution or mitigation keeps its compile metrics, so without counting these
# a report row looks exactly like one whose every trial succeeded.
FAILURE_KEYS = (
    "compile_error",
    "cutting_error",
    "exec_error",
    "mthree_error",
    "zne_error",
)


def failed_trials(rows: List[Dict[str, Any]]) -> int:
    """Return how many of ``rows`` record a failed stage (see ``FAILURE_KEYS``)."""
    failed = 0
    for row in rows:
        metrics = row.get("metrics")
        # Older matrix writers stored str(exception), which may be empty.
        if isinstance(metrics, Mapping) and any(
            metrics.get(key) is not None for key in FAILURE_KEYS
        ):
            failed += 1
    return failed


def aggregate(rows: List[Dict[str, Any]]) -> Dict[str, float]:
    """Return the mean depth, two-qubit ops, estimated error and compile time.

    These are the means of ``depth``, ``two_qubit_ops``, ``estimated_error``
    and ``compile_time_s``, each over the rows with a finite numeric metric.
    Boolean flags are skipped. A field with no samples has mean NaN, and a
    mean outside the float range is returned as signed infinity.

    Args:
        rows: Matrix result rows, each with a ``metrics`` mapping. Numeric
            text can also be supplied as ASCII bytes.

    Returns:
        The four means, keyed by metric name.
    """
    return _display_means(_metric_means(rows))


def _metric_ratio(raw: Any) -> tuple[int, int] | None:
    """Keep the precision of supported numeric metrics."""
    scalar = _metric_scalar(raw)
    if isinstance(scalar, (bool, np.bool_)):
        return None
    if isinstance(scalar, (bytes, bytearray)):
        try:
            scalar = scalar.decode("ascii")
        except UnicodeDecodeError:
            return None
        raw = scalar
    if isinstance(scalar, Rational) and not isinstance(scalar, np.timedelta64):
        return int(scalar.numerator), int(scalar.denominator)
    if isinstance(scalar, np.floating):
        if not np.isfinite(scalar):
            return None
        return cast(tuple[int, int], scalar.as_integer_ratio())
    if isinstance(scalar, Decimal):
        if not scalar.is_finite():
            return None
        # Native Decimal metrics can contribute even if an individual value
        # would overflow or underflow in binary64.
        return (0, 1) if scalar.is_zero() else _decimal_ratio(scalar)
    if isinstance(scalar, str):
        with suppress(ValueError):
            return int(scalar), 1
        # A valid decimal count can exceed int()'s string conversion limit.
        text = scalar.strip()
        digits = text[1:] if text.startswith(("+", "-")) else text
        if digits.isdecimal():
            return _decimal_integer(text), 1

    number = finite_float_or_none(raw)
    if number is None:
        return None
    if isinstance(scalar, str) and number != 0.0:
        # Checking the magnitude first avoids expanding arbitrary decimal
        # exponents for text outside the supported floating-point range.
        with suppress(InvalidOperation):
            return _decimal_ratio(_parse_finite_decimal(scalar))
    return number.as_integer_ratio()


def _metric_means(rows: List[Dict[str, Any]]) -> Dict[str, Fraction | None]:
    """Mean finite metrics exactly before converting them for display."""
    keys = ("depth", "two_qubit_ops", "estimated_error", "compile_time_s")
    terms: Dict[str, Dict[int, int]] = {key: {} for key in keys}
    counts = dict.fromkeys(keys, 0)

    for row in rows:
        metrics = row.get("metrics", {})
        if not isinstance(metrics, Mapping):
            continue
        for key in keys:
            ratio = _metric_ratio(metrics.get(key))
            if ratio is None:
                continue
            numerator, denominator = ratio
            grouped = terms[key]
            grouped[denominator] = grouped.get(denominator, 0) + numerator
            counts[key] += 1

    means: Dict[str, Fraction | None] = dict.fromkeys(keys)
    for key, grouped in terms.items():
        if grouped:
            scale = lcm(*grouped)
            total = sum(
                value * (scale // denominator) for denominator, value in grouped.items()
            )
            means[key] = Fraction(total, scale * counts[key])
    return means


def _display_means(means: Mapping[str, Fraction | None]) -> Dict[str, float]:
    displayed = {}
    for key, value in means.items():
        if value is None:
            displayed[key] = float("nan")
            continue
        try:
            displayed[key] = float(value)
        except OverflowError:
            displayed[key] = float("inf") if value > 0 else float("-inf")
    return displayed


def _report_tables(
    results: List[Dict[str, Any]],
) -> Iterator[tuple[str, list[tuple[str, Dict[str, str], str]]]]:
    """Group validated trials and order strategy rows by their exact means."""
    grouped: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for row in results:
        label = strategy_key(row["strategy"])
        grouped.setdefault(row["backend"], {}).setdefault(label, []).append(row)

    for backend, strategies in grouped.items():
        items = [
            (label, _metric_means(rows), f"{failed_trials(rows)}/{len(rows)}")
            for label, rows in strategies.items()
        ]
        items.sort(
            key=lambda item: tuple(
                value if value is not None else float("inf")
                for value in (item[1]["depth"], item[1]["two_qubit_ops"])
            )
        )
        yield backend, [
            (
                label,
                {key: _format_mean(value) for key, value in means.items()},
                failures,
            )
            for label, means, failures in items
        ]
