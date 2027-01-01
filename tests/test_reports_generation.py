# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import decimal
import errno
import json
import math
import multiprocessing
import os
import re
import stat
import sys
import types
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from qbalance import _decimal_values
from qbalance.reports import common as report_common
from qbalance.reports import html as report_html
from qbalance.reports import markdown as report_md
from tests.process_helpers import WORKER_RELEASE_TIMEOUT, WORKER_TIMEOUT, join_worker


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX publication locking")
def test_lock_fallback_is_openable_during_initialization(tmp_path, monkeypatch):
    from qbalance import utils

    lock_path = tmp_path / utils._DIRECTORY_LOCK_NAME
    open_fallback = utils._open_posix_lock_without_hard_links
    peer_entered = False

    def reject_links(*args, **kwargs):
        raise OSError(errno.ENOTSUP, "Hard links are unavailable")

    def open_with_peer(path, flags, mode):
        nonlocal peer_entered
        fd = open_fallback(path, flags, mode)
        try:
            # A peer can open the published inode before the owner writes its marker.
            assert stat.S_IMODE(lock_path.stat().st_mode) & 0o600 == 0o600
            with utils._directory_write_lock(tmp_path):
                peer_entered = True
        except BaseException:
            os.close(fd)
            raise
        return fd

    monkeypatch.setattr(utils.os, "link", reject_links)
    monkeypatch.setattr(utils, "_try_posix_rename_noreplace", lambda *args: False)
    monkeypatch.setattr(utils, "_open_posix_lock_without_hard_links", open_with_peer)

    old_umask = os.umask(0o600)
    try:
        artifact = tmp_path / "report.md"
        with utils._directory_write_lock(tmp_path):
            utils.atomic_write_bytes(artifact, b"Report")
    finally:
        os.umask(old_umask)

    assert peer_entered
    assert stat.S_IMODE(artifact.stat().st_mode) == 0o066
    assert set(tmp_path.iterdir()) == {artifact}


@pytest.mark.skipif(
    sys.platform not in {"darwin", "linux"}, reason="requires exclusive POSIX rename"
)
@pytest.mark.parametrize("collision", [False, True])
def test_lock_publishes_initialized_inode_without_hard_links(
    tmp_path, monkeypatch, collision
):
    from qbalance import utils

    probe = tmp_path / "rename-source"
    probe.touch()
    renamed = tmp_path / "rename-destination"
    if not utils._try_posix_rename_noreplace(probe, renamed):
        pytest.skip("The filesystem does not support exclusive rename")
    renamed.unlink()

    lock_path = tmp_path / utils._DIRECTORY_LOCK_NAME
    create_temporary_file = utils._create_temporary_file

    def inherit_restrictive_acl(directory, prefix, suffix):
        fd, temporary = create_temporary_file(directory, prefix, suffix)
        os.fchmod(fd, 0)
        return fd, temporary

    def reject_links(source, destination):
        if collision:
            with destination.open("xb") as existing:
                existing.write(b"unrelated file")
        raise OSError(errno.ENOTSUP, "Hard links are unavailable")

    def open_before_setting_permissions(*args, **kwargs):
        pytest.fail("The prepared lock inode should be published atomically")

    monkeypatch.setattr(utils, "_create_temporary_file", inherit_restrictive_acl)
    monkeypatch.setattr(utils.os, "link", reject_links)
    monkeypatch.setattr(utils.subprocess, "run", open_before_setting_permissions)

    with utils._directory_write_lock(tmp_path):
        assert stat.S_IMODE(lock_path.stat().st_mode) & 0o600 == 0o600
        marker = lock_path.read_bytes()
        if collision:
            assert marker == b"unrelated file"
        else:
            assert marker == utils._directory_lock_marker(tmp_path, lock_path.stat())

    assert set(tmp_path.iterdir()) == ({lock_path} if collision else set())


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX publication locking")
def test_lock_fallback_holds_flock_while_writing_marker(tmp_path, monkeypatch):
    from fcntl import LOCK_EX, LOCK_NB, flock

    from qbalance import utils

    lock_path = tmp_path / utils._DIRECTORY_LOCK_NAME
    initialize = utils._initialize_directory_lock

    def reject_links(*args, **kwargs):
        raise OSError(errno.ENOTSUP, "Hard links are unavailable")

    def fail_published_marker(directory, fd):
        if lock_path.exists() and os.path.samestat(lock_path.lstat(), os.fstat(fd)):
            with lock_path.open("rb") as peer:
                with pytest.raises(BlockingIOError):
                    flock(peer.fileno(), LOCK_EX | LOCK_NB)
            raise OSError(errno.ENOSPC, "Cannot write lock marker")
        initialize(directory, fd)

    monkeypatch.setattr(utils.os, "link", reject_links)
    monkeypatch.setattr(utils, "_try_posix_rename_noreplace", lambda *args: False)
    monkeypatch.setattr(utils, "_initialize_directory_lock", fail_published_marker)

    with pytest.raises(OSError, match="Cannot write lock marker"):
        with utils._directory_write_lock(tmp_path):
            pytest.fail("Publication entered despite failing to write the lock marker")

    assert not list(tmp_path.iterdir())


def test_reports_generation(tmp_path, monkeypatch):

    matrix = {
        "results": [
            {
                "backend": "b1",
                "strategy": {"optimization_level": 1},
                "metrics": {
                    "depth": 1,
                    "two_qubit_ops": 2,
                    "estimated_error": 0.1,
                    "compile_time_s": 0.2,
                },
            }
        ]
    }
    mpath = tmp_path / "m.json"
    mpath.write_text(json.dumps(matrix), encoding="utf-8")
    data = report_common.load_matrix(mpath)
    assert report_common.strategy_key(data["results"][0]["strategy"]).startswith("opt")
    assert report_common.aggregate(data["results"])["depth"] == 1.0

    md = report_md.render_markdown(mpath, tmp_path)
    assert md.exists()

    jinja2 = types.ModuleType("jinja2")

    class Tpl:
        def __init__(self, text, autoescape=False):

            self.text = text
            # render_html must ask for autoescaping; the real Template
            # defaults to off, which would emit the matrix file as markup.
            assert autoescape is True

        def render(self, **kwargs):

            return "html:" + kwargs["matrix_name"]

    jinja2.Template = Tpl
    monkeypatch.setitem(sys.modules, "jinja2", jinja2)
    html = report_html.render_html(mpath, tmp_path)
    assert html.read_text(encoding="utf-8").startswith("html:")


def test_aggregate_skips_non_finite_values():
    rows = [
        {
            "metrics": {
                "depth": 10,
                "two_qubit_ops": "4",
                "estimated_error": 0.2,
                "compile_time_s": 1.0,
            }
        },
        {
            "metrics": {
                "depth": float("nan"),
                "two_qubit_ops": float("inf"),
                "estimated_error": "-inf",
                "compile_time_s": "not-a-number",
            }
        },
    ]

    aggregated = report_common.aggregate(rows)

    assert aggregated["depth"] == 10.0
    assert aggregated["two_qubit_ops"] == 4.0
    assert aggregated["estimated_error"] == 0.2
    assert aggregated["compile_time_s"] == 1.0


def test_aggregate_rounds_large_integer_mean_after_averaging():
    first, second = 1_000_499_999_999_999_829, 1_000_500_000_000_000_300
    rows = [{"metrics": {"depth": depth}} for depth in (first, second)]

    result = report_common.aggregate(rows)["depth"]

    assert result == (first + second) / 2
    assert f"{result:.4g}" == "1.001e+18"


def test_aggregate_preserves_integer_precision_of_scalar_arrays():
    first, second = 2**53 + 1, 2**53 + 2
    rows = [
        {"metrics": {"depth": np.array(first, dtype=np.int64)}},
        {"metrics": {"depth": second}},
    ]

    assert report_common.aggregate(rows)["depth"] == float(second)


def test_aggregate_keeps_rational_metrics_exact_through_cancellation():
    rows = [
        {"metrics": {"estimated_error": value}}
        for value in (Fraction(1, 3), Fraction(2, 3), -1)
    ]

    assert report_common.aggregate(rows)["estimated_error"] == 0.0


@pytest.mark.skipif(
    np.finfo(np.longdouble).nmant <= np.finfo(float).nmant,
    reason="longdouble has no extra precision",
)
def test_aggregate_keeps_extended_float_precision_until_after_averaging():
    first, second = 2**53 + 1, 2**53 + 2
    rows = [
        {"metrics": {"depth": np.longdouble(first)}},
        {"metrics": {"depth": second}},
    ]

    assert report_common.aggregate(rows)["depth"] == float(second)


def test_aggregate_combines_decimal_text_and_binary_float_values():
    rows = [
        {"metrics": {"estimated_error": "0.1"}},
        {"metrics": {"estimated_error": 0.25}},
    ]

    assert report_common.aggregate(rows)["estimated_error"] == 0.175


@pytest.mark.parametrize("encoding", [bytes, bytearray])
def test_aggregate_preserves_exact_byte_encoded_metrics(encoding):
    boxed = np.empty((), dtype=object)
    boxed[()] = encoding(b"-9007199254740992")
    rows = [
        {
            "metrics": {
                "depth": encoding(b"9007199254740993"),
                "estimated_error": encoding(b"0.1"),
            }
        },
        {"metrics": {"depth": boxed, "estimated_error": 0.25}},
        {
            "metrics": {
                "depth": encoding(b"\xff"),
                "estimated_error": encoding(b"not numeric"),
            }
        },
    ]

    means = report_common.aggregate(rows)
    assert means["depth"] == 0.5
    assert means["estimated_error"] == 0.175


def test_aggregate_preserves_large_integer_counts_until_float_conversion():
    rows = [{"metrics": {"depth": 10**324}}, {"metrics": {"depth": 1}}]

    assert report_common.aggregate(rows)["depth"] == math.inf


@pytest.mark.parametrize(
    "kind",
    [
        "fraction",
        "decimal",
        pytest.param(
            "longdouble",
            marks=pytest.mark.skipif(
                np.finfo(np.longdouble).maxexp <= np.finfo(float).maxexp,
                reason="longdouble has no larger exponent range",
            ),
        ),
    ],
)
def test_aggregate_includes_finite_metrics_outside_the_float_range(kind):
    if kind == "fraction":
        large = Fraction(10**400, 3)
    elif kind == "decimal":
        large = decimal.Decimal("1e400")
    else:
        large = np.longdouble("1e400")
    rows = [{"metrics": {"depth": value}} for value in (large, -large, 3)]

    assert report_common.aggregate(rows)["depth"] == 1.0
    assert report_common.aggregate(rows[:1])["depth"] == math.inf


def test_aggregate_rounds_after_summing_tiny_decimal_metrics():
    rows = [
        {"metrics": {"estimated_error": decimal.Decimal("2e-324")}},
        {"metrics": {"estimated_error": np.array(decimal.Decimal("4e-324"))}},
        {"metrics": {"estimated_error": decimal.Decimal("sNaN")}},
    ]
    assert report_common.aggregate(rows)["estimated_error"] == math.ulp(0.0)


@pytest.fixture(params=[report_md.render_markdown, report_html.render_html])
def render_report(request):
    if request.param is report_html.render_html:
        pytest.importorskip("jinja2")
    return request.param


@pytest.fixture
def linked_report_directory(tmp_path):
    active = tmp_path / "active"
    redirected = tmp_path / "redirected"
    active.mkdir()
    redirected.mkdir()
    alias = tmp_path / "reports"
    try:
        alias.symlink_to(active, target_is_directory=True)
    except OSError:
        pytest.skip("directory symlinks are unavailable")
    return alias, active, redirected


@pytest.mark.parametrize("relative", [False, True], ids=["absolute", "relative"])
def test_report_returns_the_written_file_if_output_alias_moves(
    tmp_path, monkeypatch, render_report, linked_report_directory, relative
):
    alias, active, redirected = linked_report_directory
    matrix = _matrix_with(tmp_path, "original backend", {})
    filename = (
        "report.html" if render_report is report_html.render_html else "report.md"
    )
    previous = redirected / filename
    previous.write_text("previous report", encoding="utf-8")
    atomic_write = report_common.atomic_write_bytes

    def write_and_redirect(path, payload):
        atomic_write(path, payload)
        alias.unlink()
        alias.symlink_to(redirected, target_is_directory=True)

    monkeypatch.setattr(report_common, "atomic_write_bytes", write_and_redirect)
    monkeypatch.chdir(tmp_path)

    published = render_report(matrix, Path(alias.name) if relative else alias)

    assert published.samefile(active / filename)
    assert "original backend" in published.read_text(encoding="utf-8")
    assert previous.read_text(encoding="utf-8") == "previous report"


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX path traversal")
def test_report_keeps_invalid_traversal_in_the_requested_directory(
    tmp_path, render_report
):
    matrix = _matrix_with(tmp_path, "original backend", {})
    regular = tmp_path / "file"
    regular.touch()
    unused = tmp_path / "unused"

    with pytest.raises(NotADirectoryError):
        render_report(matrix, regular / ".." / unused.name)

    assert not unused.exists()


def test_report_does_not_create_the_target_of_a_dangling_output_link(
    tmp_path, render_report
):
    matrix = _matrix_with(tmp_path, "original backend", {})
    target = tmp_path / "missing"
    alias = tmp_path / "reports"
    try:
        alias.symlink_to(target, target_is_directory=True)
    except OSError:
        pytest.skip("directory symlinks are unavailable")

    with pytest.raises(FileExistsError):
        render_report(matrix, alias)

    assert alias.is_symlink()
    assert not target.exists()


@pytest.mark.parametrize("change_directory", [False, True])
def test_relative_report_outputs_follow_the_entry_directory(
    tmp_path, monkeypatch, render_report, change_directory
):
    launch = tmp_path / "launch"
    other = tmp_path / "other"
    launch.mkdir()
    other.mkdir()
    matrix = _matrix_with(launch, "original backend", {})
    module = report_html if render_report is report_html.render_html else report_md
    filename = "report.html" if module is report_html else "report.md"
    requested = Path("reports") / filename
    unrelated = other / requested
    unrelated.parent.mkdir()
    unrelated.write_text("previous report", encoding="utf-8")
    load_matrix = module._load_matrix_snapshot

    def load_and_move(path, **kwargs):
        data = load_matrix(path, **kwargs)
        if change_directory:
            monkeypatch.chdir(other)
        return data

    monkeypatch.setattr(module, "_load_matrix_snapshot", load_and_move)
    monkeypatch.chdir(launch)

    published = render_report(Path(matrix.name), requested.parent)

    assert published == (launch / requested if change_directory else requested)
    assert "original backend" in published.read_text(encoding="utf-8")
    assert unrelated.read_text(encoding="utf-8") == "previous report"


def test_report_command_keeps_both_formats_at_the_entry_destination(
    tmp_path, monkeypatch
):
    pytest.importorskip("jinja2")
    from qbalance import cli

    launch = tmp_path / "launch"
    other = tmp_path / "other"
    launch.mkdir()
    other.mkdir()
    matrix = _matrix_with(launch, "original backend", {})
    load_matrix = cli._load_matrix_snapshot

    def load_and_move(path, **kwargs):
        data = load_matrix(path, **kwargs)
        monkeypatch.chdir(other)
        return data

    monkeypatch.setattr(cli, "_load_matrix_snapshot", load_and_move)
    monkeypatch.chdir(launch)

    cli.report_cmd(Path(matrix.name), Path("reports"), html=True)

    for name in ("report.md", "report.html"):
        assert "original backend" in (launch / "reports" / name).read_text(
            encoding="utf-8"
        )
    assert not (other / "reports").exists()


def test_report_command_keeps_its_destination_after_output_alias_moves(
    tmp_path, monkeypatch, linked_report_directory
):
    pytest.importorskip("jinja2")
    from qbalance import cli

    alias, active, redirected = linked_report_directory
    matrix = _matrix_with(tmp_path, "original backend", {})
    load_matrix = cli._load_matrix_snapshot

    def load_and_redirect(path, **kwargs):
        snapshot = load_matrix(path, **kwargs)
        alias.unlink()
        alias.symlink_to(redirected, target_is_directory=True)
        return snapshot

    monkeypatch.setattr(cli, "_load_matrix_snapshot", load_and_redirect)

    cli.report_cmd(matrix, alias, html=True)

    for name in ("report.md", "report.html"):
        assert "original backend" in (active / name).read_text(encoding="utf-8")
    assert not list(redirected.iterdir())


@pytest.mark.parametrize(
    ("output_name", "pair"),
    [("report.md", False), ("report.html", False), ("report.html", True)],
    ids=["markdown", "html", "pair"],
)
def test_report_preserves_a_loaded_matrix_moved_to_its_destination(
    tmp_path, monkeypatch, output_name, pair
):
    from qbalance import cli

    if output_name == "report.html":
        pytest.importorskip("jinja2")
    if pair:
        module = cli
    else:
        module = report_html if output_name == "report.html" else report_md
    matrix = _matrix_with(tmp_path, "original backend", {})
    original = matrix.read_bytes()
    replacement = b'{"results": []}'
    out = tmp_path / "reports"
    out.mkdir()
    destination = out / output_name
    if pair:
        (out / "report.md").write_bytes(b"previous Markdown")
    load_matrix = module._load_matrix_snapshot

    def load_and_move(path, **kwargs):
        result = load_matrix(path, **kwargs)
        matrix.replace(destination)
        matrix.write_bytes(replacement)
        return result

    monkeypatch.setattr(module, "_load_matrix_snapshot", load_and_move)

    with pytest.raises(ValueError, match="overwrite the input matrix"):
        if pair:
            cli.report_cmd(matrix, out, html=True)
        elif output_name == "report.html":
            report_html.render_html(matrix, out)
        else:
            report_md.render_markdown(matrix, out)

    assert destination.read_bytes() == original
    assert matrix.read_bytes() == replacement
    if pair:
        assert (out / "report.md").read_bytes() == b"previous Markdown"


@pytest.mark.parametrize("linked_input", [False, True], ids=["direct", "symlink"])
def test_report_cannot_publish_to_the_moved_input_path(
    tmp_path, monkeypatch, render_report, linked_input
):
    module = report_html if render_report is report_html.render_html else report_md
    filename = "report.html" if module is report_html else "report.md"
    destination = tmp_path / filename
    original = b'{"results": []}'
    destination.write_bytes(original)
    matrix = destination
    if linked_input:
        matrix = tmp_path / "matrix.json"
        try:
            matrix.symlink_to(destination.name)
        except OSError:
            pytest.skip("creating symbolic links is unavailable")
    relocated = tmp_path / "relocated.json"
    load_matrix = module._load_matrix_snapshot

    def load_and_move(path):
        snapshot = load_matrix(path)
        destination.replace(relocated)
        return snapshot

    monkeypatch.setattr(module, "_load_matrix_snapshot", load_and_move)

    with pytest.raises(ValueError, match="overwrite the input matrix"):
        render_report(matrix, tmp_path)

    assert relocated.read_bytes() == original
    assert not destination.exists()
    assert matrix.is_symlink() == linked_input


def test_report_pair_keeps_its_destination_when_staging_changes_directory(
    tmp_path, monkeypatch
):
    launch = tmp_path / "launch"
    other = tmp_path / "other"
    launch.mkdir()
    other.mkdir()
    matrix = _matrix_with(launch, "original backend", {})
    write_report = report_common.write_report

    def stage_and_move(source, destination, content):
        staged = write_report(source, destination, content)
        monkeypatch.chdir(other)
        return staged

    monkeypatch.setattr(report_common, "write_report", stage_and_move)
    monkeypatch.chdir(launch)

    published = report_common.write_report_pair(
        Path(matrix.name), Path("reports"), "markdown", "html"
    )

    assert published == [
        launch / "reports" / name for name in ("report.md", "report.html")
    ]
    assert [path.read_text(encoding="utf-8") for path in published] == [
        "markdown",
        "html",
    ]
    assert not (other / "reports").exists()


def test_report_pair_keeps_its_destination_if_output_alias_moves_during_staging(
    tmp_path, monkeypatch, linked_report_directory
):
    alias, active, redirected = linked_report_directory
    matrix = _matrix_with(tmp_path, "original backend", {})
    write_report = report_common.write_report

    def stage_and_redirect(source, destination, content):
        staged = write_report(source, destination, content)
        if destination.name == "report.md":
            alias.unlink()
            alias.symlink_to(redirected, target_is_directory=True)
        return staged

    monkeypatch.setattr(report_common, "write_report", stage_and_redirect)

    published = report_common.write_report_pair(matrix, alias, "markdown", "html")

    assert [path.read_text(encoding="utf-8") for path in published] == [
        "markdown",
        "html",
    ]
    assert {path.name for path in active.iterdir()} == {"report.md", "report.html"}
    assert not list(redirected.iterdir())


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ([(2**53 + 1, 0)], [(2**53, 1)]),
        ([(str(2**53 + 1), 0)], [(str(2**53), 1)]),
        ([("9007199254740993.0", 0)], [("9007199254740992.0", 1)]),
        ([("9.007199254740993e15", 0)], [("9.007199254740992e15", 1)]),
        ([("1.0000000000000000001", 0)], [("1.0", 1)]),
        ([(8, 2**53 + 1)], [(8, 2**53)]),
        ([(1.0, 0), (math.nextafter(1.0, math.inf), 0)], [(1.0, 1)]),
        ([(2**53 + 1, 11), (2**53 + 5, 11)], [(2**53 + 3, 10)] * 3),
    ],
    ids=[
        "large-depth",
        "large-depth-text",
        "decimal-integer-text",
        "scientific-text",
        "exact-decimal-text",
        "large-two-qubit-count",
        "float-mean",
        "exact-depth-tie",
    ],
)
def test_reports_order_strategy_rows_by_exact_means(
    tmp_path, render_report, first, second
):
    rows = [
        {
            "backend": "backend",
            "strategy": {"optimization_level": level},
            "metrics": {"depth": depth, "two_qubit_ops": two_qubit_ops},
        }
        for level, trials in ((3, first), (1, second))
        for depth, two_qubit_ops in trials
    ]
    matrix = tmp_path / "matrix.json"
    matrix.write_text(json.dumps({"results": rows}), encoding="utf-8")

    report = render_report(matrix, tmp_path / "report").read_text(encoding="utf-8")

    assert report.index("opt1") < report.index("opt3")


def test_reports_preserve_precision_of_decimal_json_numbers(tmp_path, render_report):
    matrix = tmp_path / "matrix.json"
    matrix.write_text(
        '{"results": ['
        '{"backend":"sim","strategy":{"optimization_level":3},'
        '"metrics":{"depth":9007199254740993.0,"two_qubit_ops":0}},'
        '{"backend":"sim","strategy":{"optimization_level":1},'
        '"metrics":{"depth":9007199254740992.0,"two_qubit_ops":1}}]}',
        encoding="utf-8",
    )

    report = render_report(matrix, tmp_path / "report").read_text(encoding="utf-8")

    assert report.index("opt1") < report.index("opt3")
    assert isinstance(
        report_common.load_matrix(matrix)["results"][0]["metrics"]["depth"], float
    )


@pytest.mark.parametrize("pure_decimal", [False, True])
def test_reports_group_equivalent_numeric_strategy_spellings(
    tmp_path, render_report, pure_decimal, monkeypatch
):
    import _pydecimal

    backend = _pydecimal if pure_decimal else decimal
    monkeypatch.setattr(_decimal_values, "Decimal", backend.Decimal)
    monkeypatch.setattr(report_common, "Decimal", backend.Decimal)
    integers = {
        "optimization_level": 0,
        "seed_transpiler": 7,
        "num_twirls": 8,
        "seed_suppression": 2,
        "zne_degree": 1,
        "resilience_level": 2,
    }
    rows = []
    for depth, fraction in ((2, ""), (4, "." + "0" * 4500)):
        fields = ",".join(
            f'"{name}":{value}{fraction}' for name, value in integers.items()
        )
        rows.append(
            '{"backend":"sim","strategy":{"measurement_twirling":true,"zne":true,'
            f'"zne_factors":[1.0,3.0,5.0],{fields}}},'
            f'"metrics":{{"depth":{depth}}}}}'
        )
    matrix = tmp_path / "matrix.json"
    matrix.write_text('{"results":[' + ",".join(rows) + "]}", encoding="utf-8")

    with backend.localcontext() as context:
        context.clear_flags()
        context.traps[backend.FloatOperation] = True
        report = render_report(matrix, tmp_path / "report").read_text(encoding="utf-8")
        assert not context.flags[backend.FloatOperation]

    assert report.count("opt0,seedt=7,meas_twirl8,seeds=2,zne,res=2") == 1
    assert "0/2" in report


def test_reports_group_legacy_strategy_option_aliases(tmp_path, render_report):
    from qbalance.strategies import StrategySpec

    native = {
        "optimization_level": 1,
        "pauli_twirling": False,
        "dynamical_decoupling": True,
        "dd_sequence": "YY",
        "seed_transpiler": 0,
        "num_twirls": 1,
    }
    legacy = {
        "optimization_level": "1.0",
        "pauli_twirling": "false",
        "dynamical_decoupling": "yes",
        "dd_sequence": " yy ",
        "seed_transpiler": "0",
        "num_twirls": "1.0",
        "zne": "off",
        "measurement_twirling": "0",
        "mthree": "no",
        "cutting": "false",
    }
    assert StrategySpec.model_validate(native) == StrategySpec.model_validate(legacy)
    matrix = tmp_path / "matrix.json"
    rows = [
        {"backend": "sim", "strategy": spec, "metrics": {"depth": depth}}
        for spec, depth in ((native, 2), (legacy, 4))
    ]
    matrix.write_text(json.dumps({"results": rows}), encoding="utf-8")

    report = render_report(matrix, tmp_path / "report").read_text(encoding="utf-8")

    assert report.count("opt1,dd=YY") == 1
    assert "0/2" in report
    assert "twirl" not in report


def test_reports_group_omitted_defaults_and_text_zne_factors(tmp_path, render_report):
    from qbalance.strategies import StrategySpec

    canonical = StrategySpec(zne=True)
    strategies = [
        canonical.model_dump(),
        {"zne": True},
        {"zne": "yes", "zne_factors": ["1.0", "3", "5.00"]},
    ]
    assert all(StrategySpec.model_validate(spec) == canonical for spec in strategies)
    matrix = tmp_path / "matrix.json"
    rows = [
        {"backend": "sim", "strategy": spec, "metrics": {"depth": depth}}
        for spec, depth in zip(strategies, (2, 4, 6))
    ]
    matrix.write_text(json.dumps({"results": rows}), encoding="utf-8")

    report = render_report(matrix, tmp_path / "report").read_text(encoding="utf-8")

    assert report.count("opt1,zne") == 1
    assert "0/3" in report
    assert "zf=" not in report


@pytest.mark.parametrize("as_text", [False, True], ids=["numbers", "strings"])
def test_reports_group_zne_factors_without_crossing_a_fold_boundary(
    tmp_path, render_report, as_text
):
    from qbalance.mitigation.zne import realized_fold_factor
    from qbalance.strategies import StrategySpec

    below = "2.99999999999999999999"
    above = "3.00000000000000000001"
    assert StrategySpec(zne=True, zne_factors=(1, below, 5)) == StrategySpec(zne=True)
    assert realized_fold_factor(above) == 5

    rows = []
    for factor, depth in (("3", 2), (below, 4), (above, 8)):
        token = json.dumps(factor) if as_text else factor
        rows.append(
            f'{{"backend":"sim","strategy":{{"zne":true,"zne_factors":[1,{token},5]}},'
            f'"metrics":{{"depth":{depth}}}}}'
        )
    matrix = tmp_path / "matrix.json"
    matrix.write_text('{"results":[' + ",".join(rows) + "]}", encoding="utf-8")

    report = render_report(matrix, tmp_path / "report").read_text(encoding="utf-8")

    first = report.index("opt1,zne")
    second = report.index("opt1,zne,zf=")
    assert "0/2" in report[first:second]
    assert "0/1" in report[second:]
    assert report.count("zf=") == 1
    assert above in report[second:]


@pytest.mark.parametrize("pure_decimal", [False, True])
def test_reports_round_high_precision_decimal_without_stringifying_ratio(
    tmp_path, render_report, pure_decimal, monkeypatch
):
    if pure_decimal:
        from _pydecimal import Decimal

        monkeypatch.setattr(_decimal_values, "Decimal", Decimal)
        monkeypatch.setattr(report_common, "Decimal", Decimal)
    matrix = tmp_path / "matrix.json"
    depth = "1.0005" + "0" * 4500 + "1"
    matrix.write_text(
        '{"results": [{"backend": "sim", "strategy": {"optimization_level": 1},'
        f'"metrics": {{"depth": {depth}}}'
        "}]}",
        encoding="utf-8",
    )

    report = render_report(matrix, tmp_path / "report").read_text(encoding="utf-8")

    assert "1.001" in report


@pytest.mark.parametrize("pure_decimal", [False, True])
def test_reports_keep_long_integer_text_counts(
    tmp_path, render_report, pure_decimal, monkeypatch
):
    if pure_decimal:
        from _pydecimal import Decimal

        monkeypatch.setattr(_decimal_values, "Decimal", Decimal)
        monkeypatch.setattr(report_common, "Decimal", Decimal)
    rows = [
        {
            "backend": "sim",
            "strategy": {"optimization_level": level},
            "metrics": {"depth": depth},
        }
        for level, depth in ((3, "1" + "0" * 4499 + "1"), (1, "+1" + "0" * 4500))
    ]
    matrix = tmp_path / "matrix.json"
    matrix.write_text(json.dumps({"results": rows}), encoding="utf-8")

    report = render_report(matrix, tmp_path / "report").read_text(encoding="utf-8")

    assert report.index("opt1") < report.index("opt3")
    assert "1e+4500" in report


@pytest.mark.parametrize("pure_decimal", [False, True])
def test_reports_preserve_long_json_integer_counts(
    tmp_path, render_report, pure_decimal, monkeypatch
):
    if pure_decimal:
        from _pydecimal import Decimal

        monkeypatch.setattr(_decimal_values, "Decimal", Decimal)
        monkeypatch.setattr(report_common, "Decimal", Decimal)
    counts = ("1" + "0" * 4499 + "1", "1" + "0" * 4500)
    matrix = tmp_path / "matrix.json"
    out_dir = tmp_path / "report"

    def render(*, quoted: bool) -> str:
        rows = []
        for level, count in zip((3, 1), counts, strict=True):
            token = json.dumps(count) if quoted else count
            rows.append(
                f'{{"backend":"sim","strategy":{{"optimization_level":{level}}},'
                f'"metrics":{{"depth":{token}}}}}'
            )
        matrix.write_text('{"results":[' + ",".join(rows) + "]}", encoding="utf-8")
        return render_report(matrix, out_dir).read_text(encoding="utf-8")

    previous_limit = sys.get_int_max_str_digits()
    try:
        sys.set_int_max_str_digits(4300)
        numeric_report = render(quoted=False)
        assert numeric_report == render(quoted=True)
    finally:
        sys.set_int_max_str_digits(previous_limit)

    assert numeric_report.index("opt1") < numeric_report.index("opt3")
    assert "1e+4500" in numeric_report


def test_reports_keep_tie_order_and_sort_missing_means_last(tmp_path, render_report):
    rows = [
        {
            "backend": "backend",
            "strategy": {"optimization_level": level},
            "metrics": metrics,
        }
        for level, metrics in (
            (0, {}),
            (3, {"depth": 4, "two_qubit_ops": 7}),
            (2, {"two_qubit_ops": 1}),
            (1, {"depth": 4, "two_qubit_ops": 7}),
        )
    ]
    matrix = tmp_path / "matrix.json"
    matrix.write_text(json.dumps({"results": rows}), encoding="utf-8")

    report = render_report(matrix, tmp_path / "report").read_text(encoding="utf-8")

    assert (
        report.index("opt3")
        < report.index("opt1")
        < report.index("opt2")
        < report.index("opt0")
    )


def test_reports_ignore_boolean_metrics_when_ranking_strategies(
    tmp_path, render_report
):
    rows = [
        {
            "backend": "backend",
            "strategy": {"optimization_level": level},
            "metrics": {"depth": depth},
        }
        for level, depth in ((0, False), (1, 4), (1, True))
    ]
    matrix = tmp_path / "matrix.json"
    matrix.write_text(json.dumps({"results": rows}), encoding="utf-8")

    report = render_report(matrix, tmp_path / "report").read_text(encoding="utf-8")

    assert report.index("opt1") < report.index("opt0")
    assert "`opt1` | 4 |" in report or "<code>opt1</code></td>\n<td>4</td>" in report


def test_reports_render_finite_counts_outside_float_range(tmp_path, render_report):
    rows = [
        {
            "backend": "backend",
            "strategy": {"optimization_level": level},
            "metrics": metrics,
        }
        for level, metrics in (
            (3, {"depth": 10**325}),
            (0, {}),
            (1, {"depth": str(2 * 10**324)}),
        )
    ]
    matrix = tmp_path / "matrix.json"
    matrix.write_text(json.dumps({"results": rows}), encoding="utf-8")

    report = render_report(matrix, tmp_path / "report").read_text(encoding="utf-8")

    assert report.index("opt1") < report.index("opt3") < report.index("opt0")
    assert "2e+324" in report
    assert "1e+325" in report


@pytest.mark.parametrize(
    "bad_metric",
    [
        np.complex128(2j),
        np.timedelta64(7, "ns"),
        np.array([2.0]),
        True,
        np.bool_(False),
        np.array(False),
        np.array(True, dtype=object),
    ],
)
def test_report_numeric_helpers_ignore_nonnumeric_values(bad_metric):
    rows = [{"metrics": {"depth": bad_metric}}, {"metrics": {"depth": np.array(4)}}]

    assert report_common.sort_value(bad_metric) == float("inf")
    assert report_common.aggregate(rows)["depth"] == 4.0


def test_strategy_key_separates_behaviourally_distinct_strategies():
    """Regression: report rows are grouped by this key.

    ``zne_factors``/``zne_degree``, transpiler seeds, translation methods and
    resilience levels used to be absent from the key, so distinct runs were
    merged into a single averaged row.
    """
    from qbalance.strategies import StrategySpec

    specs = [
        StrategySpec(optimization_level=2, zne=True, zne_factors=(1.0, 2.0, 3.0)),
        StrategySpec(
            optimization_level=2, zne=True, zne_factors=(1.0, 3.0, 5.0), zne_degree=2
        ),
        StrategySpec(optimization_level=2, seed_transpiler=0),
        StrategySpec(optimization_level=2, seed_transpiler=99),
        StrategySpec(optimization_level=2, translation_method="translator"),
        StrategySpec(optimization_level=2, translation_method="synthesis"),
        StrategySpec(optimization_level=2, resilience_level=0),
        StrategySpec(optimization_level=2, resilience_level=2),
        StrategySpec(optimization_level=2, measurement_twirling=True),
        StrategySpec(
            optimization_level=2, measurement_twirling=True, seed_suppression=5
        ),
        # num_twirls is the number of flip patterns for measurement twirling.
        StrategySpec(optimization_level=2, measurement_twirling=True, num_twirls=8),
        StrategySpec(
            optimization_level=2,
            measurement_twirling=True,
            pauli_twirling=True,
            num_twirls=8,
        ),
    ]

    keys = [report_common.strategy_key(spec.model_dump()) for spec in specs]
    assert len(set(keys)) == len(specs)


def test_reports_separate_explicit_default_translation_from_backend_plugin(
    tmp_path, monkeypatch, render_report
):
    from qiskit import QuantumCircuit
    from qiskit.providers.fake_provider import GenericBackendV2

    from qbalance.benchmarking import matrix
    from qbalance.dataset import save_dataset
    from qbalance.strategies import StrategySpec

    class SynthesisBackend(GenericBackendV2):
        def get_translation_stage_plugin(self):
            return "synthesis"

    circuit = QuantumCircuit(2, name="trial")
    circuit.h(0)
    circuit.cx(0, 1)
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    backend = SynthesisBackend(2, seed=0)
    monkeypatch.setattr(matrix, "resolve_backend", lambda _: backend)
    results = matrix.run_matrix(
        dataset.root,
        ["provider"],
        [StrategySpec(), StrategySpec(translation_method="")],
        tmp_path / "matrix.json",
        profile=True,
    )

    rows = json.loads(results.read_bytes())["results"]
    passes = [
        [entry["name"] for entry in row["metrics"]["pass_profile"]["passes"]]
        for row in rows
    ]
    assert passes[0] != passes[1]
    report = render_report(results, tmp_path / "report").read_text(encoding="utf-8")
    assert "opt1,xlate=" in report
    assert report.count("0/1") == 2


def test_strategy_key_keeps_the_default_strategy_labels_stable():
    from qbalance.strategies import StrategySpec

    assert (
        report_common.strategy_key(
            StrategySpec(optimization_level=1, routing_method="sabre").model_dump()
        )
        == "opt1,route=sabre"
    )
    assert (
        report_common.strategy_key(
            StrategySpec(
                optimization_level=2,
                routing_method="sabre",
                pauli_twirling=True,
                num_twirls=8,
            ).model_dump()
        )
        == "opt2,route=sabre,twirl8"
    )
    assert (
        report_common.strategy_key(
            StrategySpec(
                optimization_level=1, cutting=True, max_subcircuit_qubits=4
            ).model_dump()
        )
        == "opt1,cut4"
    )
    # Legacy matrix files carry only a subset of the fields.
    assert report_common.strategy_key({"optimization_level": 1}) == "opt1"


def test_report_rendering_rejects_malformed_matrix_files(tmp_path):
    """Regression: rendering leaked raw KeyError/TypeError from mid-render.

    Matrix files are user-supplied, so every other qbalance loader validates
    them and raises a precise ValueError; report rendering did not.
    """
    import pytest

    cases = [
        ({}, "results"),
        ({"results": "nope"}, "results"),
        ([], "object"),
        ({"results": ["notadict"]}, "index 0"),
        ({"results": [{"strategy": {}, "metrics": {}}]}, "backend"),
        ({"results": [{"backend": "b", "metrics": {}}]}, "strategy"),
        ({"results": [{"backend": "b", "strategy": "s", "metrics": {}}]}, "strategy"),
        ({"results": [{"backend": "b", "strategy": {}, "metrics": "m"}]}, "metrics"),
    ]
    for index, (payload, needle) in enumerate(cases):
        path = tmp_path / f"m{index}.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError) as excinfo:
            report_md.render_markdown(path, tmp_path / "out")
        assert needle in str(excinfo.value)

    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid matrix JSON in"):
        report_md.render_markdown(broken, tmp_path / "out")
    with pytest.raises(ValueError, match="Could not read matrix JSON from"):
        report_md.render_markdown(tmp_path / "absent.json", tmp_path / "out")
    # The matrix is read before the output directory is created, so a bad
    # one leaves no empty report directory behind.
    assert not (tmp_path / "out").exists()


def test_report_rejects_duplicate_metric_keys(tmp_path, render_report):
    matrix = tmp_path / "matrix.json"
    original = '{"results":[{"backend":"backend","strategy":{},"metrics":{"depth":3}}]}'
    matrix.write_text(original, encoding="utf-8")
    out = tmp_path / "out"
    report = render_report(matrix, out)
    previous = report.read_bytes()
    matrix.write_text(
        original.replace('"depth":3', '"depth":8,"depth":3'), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="Invalid matrix JSON.*Duplicate key 'depth'"):
        render_report(matrix, out)

    assert report.read_bytes() == previous


def test_html_report_leaves_no_directory_for_a_bad_matrix(tmp_path):
    pytest.importorskip("jinja2")
    with pytest.raises(ValueError, match="Could not read matrix JSON from"):
        report_html.render_html(tmp_path / "absent.json", tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_report_rendering_accepts_rows_without_metrics(tmp_path):
    payload = {
        "results": [
            {"backend": "b", "strategy": {"optimization_level": 1}},
            {"backend": "b", "strategy": {"optimization_level": 2}, "metrics": None},
        ]
    }
    path = tmp_path / "m.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    out = report_md.render_markdown(path, tmp_path / "out")

    assert out.exists()
    assert "opt1" in out.read_text(encoding="utf-8")


@pytest.mark.parametrize("encoding", ["utf-8-sig", "utf-16", "utf-32"])
def test_markdown_reads_bom_tagged_matrix_json(tmp_path, encoding):
    path = tmp_path / "matrix.json"
    path.write_text(
        json.dumps(
            {"results": [{"backend": "simulátor", "strategy": {}}]}, ensure_ascii=False
        ),
        encoding=encoding,
    )

    report = report_md.render_markdown(path, tmp_path / "out")

    assert "## Backend: `simulátor`" in report.read_text(encoding="utf-8")


@pytest.mark.parametrize("factors", [5, "135", {"1": 1, "3": 1, "5": 1}])
@pytest.mark.parametrize(
    "renderer", [report_md.render_markdown, report_html.render_html]
)
def test_reports_reject_non_array_zne_factors(factors, renderer, tmp_path):
    if renderer is report_html.render_html:
        pytest.importorskip("jinja2")
    path = _matrix_with(
        tmp_path, "b", {"zne": True, "zne_factors": factors, "optimization_level": 1}
    )
    destination = tmp_path / "out"
    with pytest.raises(ValueError, match="index 0.*zne_factors.*array"):
        renderer(path, destination)
    assert not destination.exists()


def test_strategy_key_labels_zne_factors_only_when_they_differ():
    """Default ZNE factors must not leave a suffix on the key.

    ``strategy_key`` is the identity report rows are grouped by, so a suffix
    that appears for every ZNE strategy stops distinguishing the ones that
    actually scale noise differently -- and a missing suffix silently merges
    them.  Cover the default, an override, and the legacy shapes where the
    field is absent or null.
    """
    from qbalance.strategies import StrategySpec

    default = report_common.strategy_key(
        StrategySpec(optimization_level=1, zne=True).model_dump()
    )
    assert default == "opt1,zne"

    custom = report_common.strategy_key(
        StrategySpec(
            optimization_level=1, zne=True, zne_factors=(1.0, 2.0, 3.0)
        ).model_dump()
    )
    assert custom.startswith("opt1,zne,zf=")
    assert custom != default

    # A legacy file may omit the field entirely, which means the defaults.
    assert report_common.strategy_key({"optimization_level": 1, "zne": True}) == default

    # An explicit null or empty list is not the default factor set, so it gets
    # a label -- but the same label, and never the repr of the value itself.
    # _format_zne_factors falls back to str() on anything it cannot iterate,
    # which used to render a null factor list as the literal "zf=None".
    empty_labels = {
        report_common.strategy_key(
            {"optimization_level": 1, "zne": True, "zne_factors": value}
        )
        for value in (None, [], ())
    }
    assert empty_labels == {"opt1,zne,zf="}


def _matrix_with(tmp_path, backend, strategy):
    """Write a one-row matrix file and return its path."""
    path = tmp_path / "matrix.json"
    path.write_text(
        json.dumps(
            {
                "results": [
                    {
                        "backend": backend,
                        "strategy": strategy,
                        "metrics": {
                            "depth": 3,
                            "two_qubit_ops": 1,
                            "estimated_error": 0.01,
                            "compile_time_s": 0.1,
                        },
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    return path


def test_html_report_escapes_markup_from_the_matrix_file(tmp_path):
    """A matrix file is data, not markup.

    Backend names and the spec fields strategy keys are built from are
    free-form strings, and a report is often generated from someone else's
    matrix file -- a CI artifact, a shared benchmark.  Interpolating them raw
    puts live markup into a document the reader opens in a browser.
    """
    # Needs the real template engine; the stub-based test above pins that
    # render_html asks for autoescaping, which is what CI can check without
    # the report extra installed.
    pytest.importorskip("jinja2")

    matrix = _matrix_with(
        tmp_path,
        "<img src=x onerror=alert(1)>",
        {"optimization_level": 1, "layout_method": "<script>alert('x')</script>"},
    )

    out = report_html.render_html(matrix, tmp_path / "out")
    rendered = out.read_text(encoding="utf-8")

    assert "<script>alert" not in rendered
    assert "<img src=x onerror" not in rendered
    # The text is still shown, just inert.
    assert "&lt;script&gt;" in rendered
    assert "&lt;img src=x onerror=alert(1)&gt;" in rendered


def test_markdown_report_keeps_a_pipe_inside_one_cell(tmp_path):
    """An unescaped pipe would split the row and misalign the table."""
    matrix = _matrix_with(
        tmp_path, "bk", {"optimization_level": 1, "layout_method": "a|b"}
    )

    out = report_md.render_markdown(matrix, tmp_path / "out")
    rows = [
        line
        for line in out.read_text(encoding="utf-8").splitlines()
        if line.startswith("| `")
    ]

    assert len(rows) == 1
    # Split on unescaped pipes only, the way a table parser does.
    cells = re.split(r"(?<!\\)\|", rows[0].strip())
    assert [c for c in cells if c.strip()] == [
        " `opt1,layout=a\\|b` ",
        " 3 ",
        " 1 ",
        " 0.01 ",
        " 0.1 ",
        " 0/1 ",
    ]


def test_markdown_report_preserves_an_all_space_label(tmp_path):
    matrix = _matrix_with(tmp_path, "  ", {"optimization_level": 1})

    out = report_md.render_markdown(matrix, tmp_path / "out")

    assert "## Backend: `  `" in out.read_text(encoding="utf-8").splitlines()


def test_reports_count_failed_trials(tmp_path):
    """Regression: a failed trial looked exactly like a successful one.

    A failed execution or mitigation keeps its compile metrics, so the report
    showed normal means for strategies whose runs had all failed, and a failed
    cut showed only ``nan`` with no hint why.
    """
    metrics = {"depth": 3, "two_qubit_ops": 1, "estimated_error": 0.01}
    results = [
        {"backend": "bk", "strategy": {"optimization_level": 1}, "metrics": m}
        for m in (
            dict(metrics),
            dict(metrics, exec_error="backend offline"),
            dict(metrics, zne_error="cannot fold"),
            dict(metrics, mthree_error=""),  # older versions could write empty messages
            dict(metrics, exec_error=None),
        )
    ]
    results.append(
        {
            "backend": "bk",
            "strategy": {
                "optimization_level": 1,
                "cutting": True,
                "max_subcircuit_qubits": 2,
            },
            "metrics": {"cutting_error": "mid-circuit measurement"},
        }
    )
    path = tmp_path / "matrix.json"
    path.write_text(json.dumps({"results": results}), encoding="utf-8")

    assert report_common.failed_trials(results[:-1]) == 3
    rows = [
        line
        for line in report_md.render_markdown(path, tmp_path / "md")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.startswith("| `")
    ]
    failed = {row.split("|")[1].strip(): row.split("|")[-2].strip() for row in rows}
    assert failed == {"`opt1`": "3/5", "`opt1,cut2`": "1/1"}

    pytest.importorskip("jinja2")
    rendered = report_html.render_html(path, tmp_path / "html").read_text(
        encoding="utf-8"
    )
    assert "<th>failed trials</th>" in rendered
    assert "<td>3/5</td>" in rendered and "<td>1/1</td>" in rendered


def test_markdown_preserves_backslashes_in_strategy_labels(tmp_path):
    path = _matrix_with(
        tmp_path,
        "backend",
        {"optimization_level": 1, "layout_method": r"vendor\fast,wide|v2"},
    )

    markdown = report_md.render_markdown(path, tmp_path / "md").read_text(
        encoding="utf-8"
    )

    assert r"`opt1,layout=vendor\\fast\,wide\|v2`" in markdown


@pytest.mark.parametrize("previous_markdown", ["absent", "regular", "copy"])
def test_report_pair_rolls_back_when_html_publication_fails(
    tmp_path, monkeypatch, previous_markdown
):
    matrix = tmp_path / "matrix.json"
    matrix.write_text('{"results": []}', encoding="utf-8")
    markdown = tmp_path / "report.md"
    html = tmp_path / "report.html"
    if previous_markdown != "absent":
        markdown.write_text("old Markdown", encoding="utf-8")
    html.write_text("old HTML", encoding="utf-8")
    previous = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    original_replace = report_common._replace_with_retry

    def fail_html_replace(source, destination):
        if destination == html:
            raise OSError(errno.EIO, "cannot replace HTML report")
        if destination == markdown and source.name == markdown.name:
            if previous_markdown == "absent":
                assert not markdown.exists()
            else:
                assert markdown.read_text(encoding="utf-8") == "old Markdown"
        original_replace(source, destination)

    monkeypatch.setattr(report_common, "_replace_with_retry", fail_html_replace)
    if previous_markdown == "copy":

        def reject_hardlink(source, destination):
            raise OSError(errno.EOPNOTSUPP, "hard links are unavailable")

        monkeypatch.setattr(report_common.os, "link", reject_hardlink)

    with pytest.raises(OSError, match="cannot replace HTML report"):
        report_common.write_report_pair(matrix, tmp_path, "new Markdown", "new HTML")

    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == previous


def test_report_pair_rollback_restores_symlink(tmp_path, monkeypatch):
    matrix = tmp_path / "matrix.json"
    matrix.write_text('{"results": []}', encoding="utf-8")
    original = tmp_path / "previous.md"
    original.write_text("old Markdown", encoding="utf-8")
    markdown = tmp_path / "report.md"
    try:
        markdown.symlink_to(original.name)
    except OSError:
        pytest.skip("creating symbolic links is unavailable")
    html = tmp_path / "report.html"
    original_replace = report_common._replace_with_retry

    def fail_html_replace(source, destination):
        if destination == html:
            raise OSError(errno.EIO, "cannot replace HTML report")
        original_replace(source, destination)

    monkeypatch.setattr(report_common, "_replace_with_retry", fail_html_replace)

    with pytest.raises(OSError, match="cannot replace HTML report"):
        report_common.write_report_pair(matrix, tmp_path, "new Markdown", "new HTML")

    assert markdown.readlink().name == original.name
    assert markdown.read_text(encoding="utf-8") == "old Markdown"
    assert not html.exists()


@pytest.mark.parametrize(
    ("exchange", "failure"),
    [(False, "HTML"), (True, "HTML"), (False, "Markdown"), (False, None)],
    ids=["rename-rollback", "exchange-rollback", "markdown-rollback", "success"],
)
def test_report_pair_replaces_hardlinked_markdown_without_creating_hardlinks(
    tmp_path, monkeypatch, exchange, failure
):
    matrix = tmp_path / "matrix.json"
    matrix.write_text('{"results": []}', encoding="utf-8")
    markdown = tmp_path / "report.md"
    previous_markdown = b"old Markdown"
    markdown.write_bytes(previous_markdown)
    linked = tmp_path / "linked.md"
    try:
        linked.hardlink_to(markdown)
    except OSError:
        pytest.skip("creating hard links is unavailable")
    html = tmp_path / "report.html"
    previous_html = b"old HTML"
    html.write_bytes(previous_html)
    replace = report_common._replace_with_retry
    if exchange:
        probe = tmp_path / "probe"
        other = tmp_path / "other"
        probe.touch()
        other.touch()
        if not report_common._try_posix_rename_exchange(probe, other):
            pytest.skip("atomic exchange is unavailable")
        probe.unlink()
        other.unlink()
    else:
        monkeypatch.setattr(
            report_common, "_try_posix_rename_exchange", lambda *args: False
        )

    def reject_hardlink(*args, **kwargs):
        raise OSError(errno.EOPNOTSUPP, "creating new hard links is unavailable")

    def publish(source, destination):
        if (
            failure == "Markdown"
            and destination == markdown
            and source.parent != tmp_path
        ):
            assert not markdown.exists()
            raise OSError(errno.EIO, "Markdown publication failed")
        if failure == "HTML" and destination == html:
            assert markdown.read_bytes() == b"new Markdown"
            raise OSError(errno.EIO, "HTML publication failed")
        replace(source, destination)

    monkeypatch.setattr(report_common.os, "link", reject_hardlink)
    monkeypatch.setattr(report_common, "_replace_with_retry", publish)

    if failure is None:
        report_common.write_report_pair(matrix, tmp_path, "new Markdown", "new HTML")
        assert not markdown.samefile(linked)
        assert markdown.read_bytes() == b"new Markdown"
        assert html.read_bytes() == b"new HTML"
    else:
        with pytest.raises(OSError, match=f"{failure} publication failed"):
            report_common.write_report_pair(
                matrix, tmp_path, "new Markdown", "new HTML"
            )
        assert markdown.samefile(linked)
        assert markdown.read_bytes() == previous_markdown
        assert html.read_bytes() == previous_html
    assert linked.read_bytes() == previous_markdown
    assert set(tmp_path.iterdir()) == {matrix, markdown, linked, html}


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX report permissions")
@pytest.mark.parametrize("outcome", ["success", "rollback", "unsupported"])
def test_report_pair_replaces_unreadable_markdown_without_hard_links(
    tmp_path, monkeypatch, outcome
):
    from qbalance import utils

    probe = tmp_path / "swap-source"
    other = tmp_path / "swap-destination"
    probe.touch()
    other.touch()
    if outcome == "unsupported":
        monkeypatch.setattr(
            report_common, "_try_posix_rename_exchange", lambda *args: False
        )
    elif not utils._try_posix_rename_exchange(probe, other):
        pytest.skip("The filesystem does not support atomic exchange")
    probe.unlink()
    other.unlink()

    matrix = tmp_path / "matrix.json"
    matrix.write_text('{"results": []}', encoding="utf-8")
    markdown = tmp_path / "report.md"
    html = tmp_path / "report.html"
    markdown.write_bytes(b"old Markdown")
    html.write_bytes(b"old HTML")
    markdown.chmod(0)
    previous = markdown.stat()
    replace = report_common._replace_with_retry

    def reject_links(*args, **kwargs):
        raise OSError(errno.ENOTSUP, "Hard links are unavailable")

    def reject_copy(*args, **kwargs):
        raise PermissionError(errno.EACCES, "The old Markdown cannot be read")

    def publish(source, destination):
        if outcome == "rollback" and destination == html:
            assert markdown.read_bytes() == b"new Markdown"
            raise OSError(errno.EIO, "HTML publication failed")
        replace(source, destination)

    monkeypatch.setattr(report_common.os, "link", reject_links)
    monkeypatch.setattr(report_common.shutil, "copy2", reject_copy)
    monkeypatch.setattr(report_common, "_replace_with_retry", publish)

    if outcome == "success":
        report_common.write_report_pair(matrix, tmp_path, "new Markdown", "new HTML")
        assert markdown.read_bytes() == b"new Markdown"
        assert html.read_bytes() == b"new HTML"
    else:
        message = (
            "HTML publication failed"
            if outcome == "rollback"
            else "The old Markdown cannot be read"
        )
        with pytest.raises(OSError, match=message):
            report_common.write_report_pair(
                matrix, tmp_path, "new Markdown", "new HTML"
            )
        assert os.path.samestat(markdown.stat(), previous)
        assert stat.S_IMODE(markdown.stat().st_mode) == 0
        markdown.chmod(0o600)
        assert markdown.read_bytes() == b"old Markdown"
        assert html.read_bytes() == b"old HTML"
    assert set(tmp_path.iterdir()) == {matrix, markdown, html}


def test_report_pair_keeps_a_recovery_copy_if_rollback_fails(tmp_path, monkeypatch):
    matrix = tmp_path / "matrix.json"
    matrix.write_text('{"results": []}', encoding="utf-8")
    markdown = tmp_path / "report.md"
    markdown.write_text("old Markdown", encoding="utf-8")
    html = tmp_path / "report.html"
    original_replace = report_common._replace_with_retry

    def fail_publication_and_rollback(source, destination):
        if destination == html:
            raise OSError(errno.EIO, "cannot replace HTML report")
        if source.suffix == ".backup":
            raise OSError(errno.EACCES, "cannot restore Markdown report")
        original_replace(source, destination)

    monkeypatch.setattr(
        report_common, "_replace_with_retry", fail_publication_and_rollback
    )

    with pytest.raises(OSError, match="cannot replace HTML report") as error:
        report_common.write_report_pair(matrix, tmp_path, "new Markdown", "new HTML")

    (backup,) = tmp_path.glob(".qbalance-report-*.backup")
    assert backup.read_text(encoding="utf-8") == "old Markdown"
    assert str(backup) in error.value.__notes__[0]


def _publish_report_pair(matrix, out_dir, value, staged, finish):
    original_replace = report_common._replace_with_retry
    original_write = report_common.write_report

    def wait_before_html(source, destination):
        if destination == out_dir / "report.html":
            staged.set()
            if not finish.wait(timeout=WORKER_RELEASE_TIMEOUT):
                raise TimeoutError("test did not release the report publication")
        original_replace(source, destination)

    def signal_both_staged(source, destination, content):
        result = original_write(source, destination, content)
        if destination.name == "report.html":
            staged.set()
        return result

    if finish is not None:
        report_common._replace_with_retry = wait_before_html
    else:
        report_common.write_report = signal_both_staged
    report_common.write_report_pair(matrix, out_dir, value, value)


def test_concurrent_processes_publish_consistent_report_pairs(tmp_path):
    matrix = tmp_path / "matrix.json"
    matrix.write_text('{"results": []}', encoding="utf-8")
    out_dir = tmp_path / "out"
    context = multiprocessing.get_context("spawn")
    first_markdown_published = context.Event()
    second_pair_staged = context.Event()
    finish_first = context.Event()
    first = context.Process(
        target=_publish_report_pair,
        args=(matrix, out_dir, "first", first_markdown_published, finish_first),
    )
    second = context.Process(
        target=_publish_report_pair,
        args=(matrix, out_dir, "second", second_pair_staged, None),
    )
    first.start()
    try:
        assert first_markdown_published.wait(timeout=WORKER_TIMEOUT)
        second.start()
        assert second_pair_staged.wait(timeout=WORKER_TIMEOUT)
        second.join(timeout=1)
        assert second.is_alive(), "the second pair published while the first was open"
        finish_first.set()
        for process in (first, second):
            join_worker(process)
    finally:
        finish_first.set()
        for process in (first, second):
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)

    assert (out_dir / "report.md").read_text(encoding="utf-8") == "second"
    assert (out_dir / "report.html").read_text(encoding="utf-8") == "second"
