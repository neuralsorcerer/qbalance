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
from math import floor, isfinite, lcm, log10
from numbers import Rational
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, Iterator, List, Mapping, cast

import numpy as np

from qbalance.strategies import StrategySpec
from qbalance.utils import (
    _directory_write_lock,
    _has_numpy_mask,
    _replace_with_retry,
    _try_posix_rename_exchange,
    atomic_write_bytes,
    finite_float_or_none,
    load_json,
)


def _decimal_integer(text: str) -> int:
    """Read a signed decimal integer in chunks below the string digit limit."""
    digits = text[1:] if text.startswith(("+", "-")) else text
    value = 0
    for start in range(0, len(digits), 18):
        chunk = digits[start : start + 18]
        value = value * 10 ** len(chunk) + int(chunk)
    return -value if text.startswith("-") else value


def _parse_finite_decimal(text: str) -> Decimal:
    """Preserve a validated finite decimal on both Decimal implementations."""
    try:
        return Decimal(text)
    except ValueError:
        # The pure Python parser converts the coefficient to an integer.
        # The tuple constructor accepts the same digits without that step.
        mantissa, _, exponent = text.strip().lower().replace("_", "").partition("e")
        sign = int(mantissa.startswith("-"))
        whole, _, fraction = mantissa.lstrip("+-").partition(".")
        digits = tuple(map(int, whole + fraction))
        return Decimal((sign, digits, _decimal_integer(exponent) - len(fraction)))


def _read_matrix_decimal(token: str) -> Decimal | float:
    """Preserve decimal metric tokens within the supported float range."""
    narrowed = float(token)
    return (
        _parse_finite_decimal(token)
        if narrowed != 0.0 and isfinite(narrowed)
        else narrowed
    )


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
    source = Path(path)
    try:
        data = load_json(
            source, parse_float=_read_matrix_decimal if preserve_decimal else None
        )
    except (ValueError, InvalidOperation) as exc:
        raise ValueError(f"Invalid matrix JSON in {source}: {exc}") from exc
    except OSError as exc:
        raise ValueError(f"Could not read matrix JSON from {source}: {exc}") from exc

    if not isinstance(data, Mapping):
        raise ValueError(f"Matrix JSON in {source} must be an object.")
    return cast(Dict[str, Any], dict(data))


def check_report_output(matrix_json: Path, destination: Path) -> None:
    """Reject a report destination that is a directory or the input matrix."""
    if destination.is_dir():
        raise IsADirectoryError(f"Report output {destination} is a directory")
    try:
        is_matrix = destination.samefile(matrix_json)
    except FileNotFoundError:
        return
    if is_matrix:
        raise ValueError(
            f"Report output {destination} would overwrite the input matrix"
        )


def write_report(matrix_json: Path, destination: Path, content: str) -> Path:
    """Publish a complete report and preserve the matrix it was rendered from."""
    # Filesystem names and legacy JSON labels can contain lone surrogates.
    # Show them as literal escapes while preserving valid Unicode in the report.
    payload = content.encode("utf-8", errors="backslashreplace")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with _directory_write_lock(destination.parent):
        check_report_output(matrix_json, destination)
        atomic_write_bytes(destination, payload)
    return destination


def _backup_report(source: Path, backup: Path) -> None:
    """Preserve a report for rollback while keeping it available to readers."""
    if not source.is_symlink():
        try:
            os.link(source, backup)
            return
        except OSError:
            # Some filesystems do not support hard links.
            pass
    shutil.copy2(source, backup, follow_symlinks=False)


def _publish_report_pair(staging: Path, markdown: Path, html: Path) -> None:
    """Restore the Markdown file if the HTML publication fails."""
    # The staging directory is removed on exit, so keep this recovery copy
    # beside it in case the filesystem also refuses to restore the old file.
    backup = staging.with_name(f"{staging.name}.backup")
    had_markdown = os.path.lexists(markdown)
    markdown_published = False
    preserve_backup = False
    try:
        if had_markdown:
            try:
                _backup_report(markdown, backup)
            except PermissionError:
                # An exchange can retain an unreadable original for rollback
                # on a filesystem without hard links. Keep it outside staging.
                _replace_with_retry(staging / markdown.name, backup)
                if not _try_posix_rename_exchange(backup, markdown):
                    raise
                markdown_published = True
        if not markdown_published:
            _replace_with_retry(staging / markdown.name, markdown)
            markdown_published = True
        _replace_with_retry(staging / html.name, html)
    except BaseException as error:
        if markdown_published:
            try:
                if had_markdown:
                    _replace_with_retry(backup, markdown)
                else:
                    markdown.unlink(missing_ok=True)
            except OSError as restore_error:
                detail = f"Restoring {markdown} failed ({restore_error})."
                if had_markdown:
                    preserve_backup = True
                    detail += f" The previous Markdown report remains at {backup}."
                error.add_note(detail)
        raise
    finally:
        if not preserve_backup:
            with suppress(OSError):
                backup.unlink(missing_ok=True)


def write_report_pair(
    matrix_json: Path, out_dir: Path, markdown: str, html: str
) -> list[Path]:
    """Stage both reports, then publish them together with rollback on failure."""
    markdown_path = out_dir / "report.md"
    html_path = out_dir / "report.html"
    reports = ((markdown_path, markdown), (html_path, html))
    out_dir.mkdir(parents=True, exist_ok=True)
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
                check_report_output(matrix_json, destination)
            _publish_report_pair(staging, markdown_path, html_path)
    return [markdown_path, html_path]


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
            strategy.get("zne")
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


def _format_zne_factors(factors: Any) -> str:
    """Render ZNE noise factors compactly for a report row label."""
    try:
        # The label is also the grouping key. Six-digit formatting can merge
        # factors on opposite sides of an odd-integer folding threshold.
        return "|".join(str(float(factor)).removesuffix(".0") for factor in factors)
    except (TypeError, ValueError, OverflowError):
        return str(factors)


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
    parts = []
    parts.append(f"opt{spec.get('optimization_level')}")
    lm = spec.get("layout_method")
    rm = spec.get("routing_method")
    tm = spec.get("translation_method")
    if lm:
        parts.append(f"layout={lm}")
    if rm:
        parts.append(f"route={rm}")
    if tm:
        parts.append(f"xlate={tm}")
    seed_transpiler = spec.get("seed_transpiler", 0)
    if seed_transpiler != 0:
        parts.append(f"seedt={seed_transpiler}")
    if spec.get("pauli_twirling"):
        parts.append(f"twirl{spec.get('num_twirls',1)}")
    if spec.get("dynamical_decoupling"):
        parts.append(f"dd={spec.get('dd_sequence','XY4')}")
    if spec.get("measurement_twirling"):
        # num_twirls sets the number of flip patterns too; with Pauli twirling
        # on, the twirl label above already carries it.
        num_twirls = spec.get("num_twirls", 1)
        if not spec.get("pauli_twirling") and num_twirls != 1:
            parts.append(f"meas_twirl{num_twirls}")
        else:
            parts.append("meas_twirl")
    if spec.get("pauli_twirling") or spec.get("measurement_twirling"):
        seed_suppression = spec.get("seed_suppression", 0)
        if seed_suppression != 0:
            parts.append(f"seeds={seed_suppression}")
    if spec.get("mthree"):
        parts.append("mthree")
    if spec.get("zne"):
        parts.append("zne")
        zne_degree = spec.get("zne_degree", 1)
        if zne_degree != 1:
            parts.append(f"zdeg={zne_degree}")
        # Normalize once: the comparison and the label must agree, or a null
        # factor list compares as "not the default" and then renders through
        # _format_zne_factors' fallback as the literal string "None".
        zne_factors = tuple(spec.get("zne_factors", _DEFAULT_ZNE_FACTORS) or ())
        if zne_factors != _DEFAULT_ZNE_FACTORS:
            parts.append(f"zf={_format_zne_factors(zne_factors)}")
    if spec.get("cutting"):
        parts.append(f"cut{spec.get('max_subcircuit_qubits')}")
    resilience_level = spec.get("resilience_level")
    if resilience_level is not None:
        parts.append(f"res={resilience_level}")
    # A method name may itself contain the separator for the next field.
    return ",".join(part.replace("\\", "\\\\").replace(",", "\\,") for part in parts)


def sort_value(value: Any) -> float:
    """Return a total-order sort key: non-finite/missing values sort last.

    ``aggregate`` emits NaN for metrics with no finite samples; NaN compares
    False against everything, which makes ``list.sort`` ordering depend on
    input order. Mapping NaN (and any unparsable value) to +inf keeps report
    tables deterministic.
    """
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
    and ``compile_time_s``, each over the rows whose metric is present and
    finite, and NaN when no row has one. A mean outside the float range
    is returned as signed infinity.

    Args:
        rows: Matrix result rows, each with a ``metrics`` mapping.

    Returns:
        The four means, keyed by metric name.
    """
    return _display_means(_metric_means(rows))


def _decimal_ratio(value: Decimal) -> tuple[int, int]:
    """Convert a finite decimal without depending on the integer string limit."""
    try:
        return value.as_integer_ratio()
    except ValueError:
        # Python's Decimal implementation converts its entire coefficient
        # from text at once. Build that same integer in bounded chunks.
        sign, digits, exponent = value.as_tuple()
        assert isinstance(exponent, int)
        numerator = _decimal_integer("".join(map(str, digits)))
        if sign:
            numerator = -numerator
        if exponent >= 0:
            return numerator * 10**exponent, 1
        return Fraction(numerator, 10**-exponent).as_integer_ratio()


def _metric_ratio(raw: Any) -> tuple[int, int] | None:
    """Keep the precision of supported numeric metrics."""
    scalar = raw
    if isinstance(raw, np.ndarray) and raw.ndim == 0 and not _has_numpy_mask(raw):
        scalar = raw[()]
    if isinstance(scalar, Rational) and not isinstance(scalar, np.timedelta64):
        return int(scalar.numerator), int(scalar.denominator)
    if isinstance(scalar, np.floating):
        if not np.isfinite(scalar):
            return None
        return cast(tuple[int, int], scalar.as_integer_ratio())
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
    if isinstance(scalar, (str, Decimal)) and number != 0.0:
        # Checking the magnitude first avoids expanding arbitrary decimal
        # exponents for text outside the supported floating-point range.
        with suppress(InvalidOperation):
            decimal_value = (
                _parse_finite_decimal(scalar) if isinstance(scalar, str) else scalar
            )
            return _decimal_ratio(decimal_value)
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


def _format_mean(value: Fraction | None) -> str:
    if value is None:
        return "nan"
    if not value:
        return "0"
    try:
        return f"{value:.4g}"
    except ValueError:
        # Fraction formatting converts the numerator and denominator to text,
        # so Python's integer-string digit limit can reject a short result.
        # Find the decimal exponent by scaling the exact ratio into [1, 10).
        numerator, denominator = abs(value.numerator), value.denominator
        exponent = floor((numerator.bit_length() - denominator.bit_length()) * log10(2))
        if exponent < 0:
            numerator *= 10**-exponent
        else:
            denominator *= 10**exponent
        while numerator < denominator:
            numerator *= 10
            exponent -= 1
        while numerator >= 10 * denominator:
            denominator *= 10
            exponent += 1

        coefficient = round(Fraction(1000 * numerator, denominator))
        if coefficient == 10_000:
            coefficient = 1000
            exponent += 1
        digits = tuple(map(int, str(coefficient).rstrip("0")))
        rounded = Decimal((int(value < 0), digits, exponent + 1 - len(digits)))
        if -4 <= exponent < 4:
            return f"{rounded:f}"
        significand, _ = f"{rounded:e}".split("e")
        return f"{significand}e{exponent:+03d}"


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
