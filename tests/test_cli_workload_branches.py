# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import builtins
import errno
import json
import os
import runpy
import stat
import sys
import types
from subprocess import run

import numpy as np
import pytest

from qbalance import cli
from qbalance.errors import QBalanceError
from qbalance.execution import ensemble
from qbalance.mitigation import zne
from qbalance.objectives import default_objective
from qbalance.strategies import Strategy, StrategySpec
from qbalance.transpile import noise_aware_layout as nal
from qbalance.transpile import pipeline, suppression
from qbalance.workflow import workload as wl
from tests.system_stubs import _I, _PM, _Q, _Circ, as_ensemble


def test_remaining_branch_coverage(monkeypatch, tmp_path):

    # zne parity-adjust branch (covers scaling + renormalization)
    probs = zne.zne_extrapolate_counts(
        [1.0, 3.0],
        [{"00": 4, "11": 2, "01": 2}, {"00": 5, "11": 1, "01": 2}],
        degree=1,
    )
    assert pytest.approx(sum(probs.values())) == 1.0

    # noise-aware fallback branches
    class BadBackend:
        def properties(self):

            raise RuntimeError("no props")

    bad = BadBackend()
    assert nal._safe_get_qubit_readout_error(bad, 0) is None
    assert nal._safe_get_t1(bad, 0) is None
    assert nal._safe_get_t2(bad, 0) is None
    assert nal._legacy_gate_error(bad, "cx", (0, 1)) is None
    assert nal.estimate_circuit_error(bad, object()) == 1.0

    assert (
        nal.noise_aware_initial_layout(types.SimpleNamespace(), types.SimpleNamespace())
        is None
    )

    small_backend = types.SimpleNamespace(
        properties=lambda: types.SimpleNamespace(qubits=[[]]),
        num_qubits=1,
        qubits=[0],
    )
    assert nal.noise_aware_initial_layout(small_backend, _Circ()) is None

    # suppression branches
    lib = types.ModuleType("qiskit.circuit.library")
    lib.XGate = type("XGate", (), {})
    lib.YGate = type("YGate", (), {})
    monkeypatch.setitem(sys.modules, "qiskit.circuit.library", lib)
    assert len(suppression._dd_sequence("YY")) == 2
    assert len(suppression._dd_sequence("other")) == 4

    class BNoTarget:
        target = None

        @staticmethod
        def configuration():

            return types.SimpleNamespace(basis_gates=["x", "cx"])

    transpiler = types.ModuleType("qiskit.transpiler")

    class PM3:
        def __init__(self):

            self.steps = []

        def append(self, x):

            self.steps.append(x)

        def run(self, out, callback=None):

            _ = callback
            return out

    transpiler.PassManager = PM3
    monkeypatch.setitem(sys.modules, "qiskit.transpiler", transpiler)
    eqlib = types.ModuleType("qiskit.circuit.equivalence_library")
    eqlib.SessionEquivalenceLibrary = object()
    monkeypatch.setitem(sys.modules, "qiskit.circuit.equivalence_library", eqlib)
    passes = types.ModuleType("qiskit.transpiler.passes")
    for name in [
        "ALAPScheduleAnalysis",
        "ApplyLayout",
        "BasisTranslator",
        "EnlargeWithAncilla",
        "FullAncillaAllocation",
        "PadDynamicalDecoupling",
        "SetLayout",
        "Unroll3qOrMore",
    ]:
        setattr(passes, name, type(name, (), {"__init__": lambda self, *a, **k: None}))
    monkeypatch.setitem(sys.modules, "qiskit.transpiler.passes", passes)
    monkeypatch.setitem(
        sys.modules,
        "qbalance.transpile._dd_padding",
        types.SimpleNamespace(
            SCHEDULING_DURATIONS="qbalance_scheduling_durations",
            preserve_padding_clbits=lambda pm: None,
            record_preset_scheduling_durations=lambda pm: None,
            schedule_typed_operations=lambda scheduler: None,
        ),
    )
    assert suppression.build_dd_pass_manager(BNoTarget())

    qiskit = types.ModuleType("qiskit")
    qiskit.QuantumCircuit = object
    monkeypatch.setitem(sys.modules, "qiskit", qiskit)
    orig_default_rng = np.random.default_rng
    monkeypatch.setattr(
        np.random,
        "default_rng",
        lambda seed=None: types.SimpleNamespace(integers=lambda a, b: 1),
    )

    class _CircWithCargs(_Circ):
        def __init__(self):

            super().__init__()
            self.data = [(_I("measure"), [_Q(0)], [types.SimpleNamespace(index=0)])]

        def x(self, qb):

            _ = qb

        def copy(self):

            return _CircWithCargs()

    tw, fmap = suppression.apply_measurement_twirling(_CircWithCargs(), seed=1)
    assert isinstance(tw, _CircWithCargs)
    # Without copy_empty_like an X can only be appended after the measurement,
    # where it cannot flip the recorded bit, so no flip may be recorded.
    assert fmap == {}
    counts = suppression.apply_measurement_untwirl_counts({"0": 3}, {})
    assert counts == {"0": 3}
    monkeypatch.setattr(np.random, "default_rng", orig_default_rng)

    # pipeline branches: noise-aware pass-manager override, DD and measurement failures, error estimate failure
    ppm = types.ModuleType("qiskit.transpiler.preset_passmanagers")
    ppm.generate_translation_passmanager = lambda **kwargs: _PM(_Circ())
    ppm.generate_unroll_3q = lambda **kwargs: _PM(_Circ())
    monkeypatch.setitem(sys.modules, "qiskit.transpiler.preset_passmanagers", ppm)
    monkeypatch.setitem(
        sys.modules,
        "qbalance.transpile._target_operations",
        types.SimpleNamespace(
            ExpandConflictingDefinitions=lambda *args, **kwargs: object()
        ),
    )
    conv = types.ModuleType("qiskit.converters")
    conv.circuit_to_dag = lambda c: c
    monkeypatch.setitem(sys.modules, "qiskit.converters", conv)
    monkeypatch.setattr(
        pipeline, "noise_aware_initial_layout", lambda backend, tw: {0: 0}
    )
    monkeypatch.setattr(
        pipeline,
        "build_dd_pass_manager",
        lambda backend, seq: (_ for _ in ()).throw(RuntimeError("dd")),
    )
    monkeypatch.setattr(
        pipeline,
        "apply_measurement_twirling",
        lambda out, seed: (_ for _ in ()).throw(RuntimeError("mt")),
    )
    monkeypatch.setattr(
        pipeline,
        "estimate_circuit_error",
        lambda backend, out: (_ for _ in ()).throw(RuntimeError("ee")),
    )
    _, met = pipeline.compile_one(
        _Circ(),
        types.SimpleNamespace(
            target=types.SimpleNamespace(operation_names=["x", "cx"])
        ),
        StrategySpec(
            layout_method="qbalance_noise_aware",
            dynamical_decoupling=True,
            measurement_twirling=True,
        ),
        profile=False,
    )
    assert met["estimated_error"] is None

    # A missing QPY writer must leave the previous compile output intact.
    rec = types.SimpleNamespace(name="c0", artifact="c0.qpy", format="qpy")
    ds = types.SimpleNamespace(
        root=tmp_path, records=[rec], load_circuits=lambda: [_Circ()]
    )
    monkeypatch.setattr(cli, "load_dataset", lambda p: ds)
    original_from_path = cli.Workload.from_path
    monkeypatch.setattr(
        cli.Workload,
        "from_path",
        classmethod(lambda cls, p: types.SimpleNamespace(set_target=lambda b: None)),
    )
    backends = types.ModuleType("qbalance.backends")
    backends.resolve_backend = lambda b: object()
    monkeypatch.setitem(sys.modules, "qbalance.backends", backends)
    tp = types.ModuleType("qbalance.transpile.pipeline")
    tp.compile_ensemble = lambda qc, backend, spec, profile=False: ([qc], {"depth": 1})
    monkeypatch.setitem(sys.modules, "qbalance.transpile.pipeline", tp)

    out = tmp_path / "compiled_existing"
    out.mkdir()
    previous_meta = out / "meta.json"
    previous_meta.write_text("{}", encoding="utf-8")

    orig_import = builtins.__import__

    def _fake_import(name, *args, **kwargs):

        if name == "qiskit":
            raise ImportError("forced")
        return orig_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _fake_import)
    with pytest.raises(QBalanceError, match="Qiskit QPY is required"):
        cli.compile_cmd(
            tmp_path,
            "b",
            out,
            optimization_level=1,
            routing_method="sabre",
            layout_method=None,
            pauli_twirling=False,
            num_twirls=1,
            dynamical_decoupling=False,
            measurement_twirling=False,
            overwrite=True,
        )
    assert list(out.iterdir()) == [previous_meta]
    assert previous_meta.read_text(encoding="utf-8") == "{}"

    monkeypatch.setattr(builtins, "__import__", orig_import)
    monkeypatch.setattr(cli.Workload, "from_path", original_from_path)
    import typer

    monkeypatch.setattr(
        typer.main.Typer,
        "__call__",
        lambda self, *a, **k: (_ for _ in ()).throw(SystemExit(0)),
    )
    sys.modules.pop("qbalance.cli", None)
    with pytest.raises(SystemExit):
        runpy.run_module("qbalance.cli", run_name="__main__")

    # workload branches: from_path, save overwrite removal, tmp cleanup in to_download,
    # bandit-propose completion, cutting failure continue, mthree/zne error capture
    record = wl.CircuitRecord(name="c0", artifact="c0.qpy", format="qpy")
    dsroot = tmp_path / "wlds"
    dsroot.mkdir()
    (dsroot / "qbalance_dataset.json").write_text("{}", encoding="utf-8")
    (dsroot / "c0.qpy").write_bytes(b"x")
    ds_real = wl.CircuitDataset(dsroot, [record])
    monkeypatch.setattr(wl, "load_dataset", lambda p: ds_real)
    assert wl.Workload.from_path(dsroot).dataset.root == dsroot

    bw = wl.BalancedWorkload(
        dataset=ds_real,
        backend_spec="b",
        selections={
            "c0": Strategy(
                spec=StrategySpec(), metrics={"depth": 1, "two_qubit_ops": 1}
            )
        },
        baseline_metrics={"c0": {"depth": 1, "two_qubit_ops": 1}},
        objective=default_objective(),
    )
    out_dir = tmp_path / "save_dir"
    out_dir.mkdir()
    (out_dir / "old.txt").write_text("x", encoding="utf-8")
    bw.save(out_dir, overwrite=True)

    tmp_bundle_dir = tmp_path / "bundle_dir"
    tmp_bundle_dir.mkdir()
    zpath = bw.to_download(tmp_path / "bundle.zip", overwrite=True)
    assert zpath.exists()

    monkeypatch.setattr(ds_real, "load_circuits", lambda: [_Circ()])
    monkeypatch.setattr(
        wl,
        "resolve_backend",
        lambda b: types.SimpleNamespace(name=lambda: "bk", num_qubits=2),
    )
    monkeypatch.setattr(
        wl,
        "default_candidate_strategies",
        lambda max_candidates, seed: [
            StrategySpec(cutting=True, max_subcircuit_qubits=1),
            StrategySpec(mthree=True, zne=True),
        ],
    )

    class Bnd:
        def __init__(self, **kwargs):

            _ = kwargs

        def observe(self, *a, **k):

            return None

        def propose(self, candidates, rng):

            _ = rng
            return candidates[0]

    monkeypatch.setattr(wl, "BanditSearcher", Bnd)
    monkeypatch.setattr(
        wl,
        "compile_ensemble",
        as_ensemble(lambda *a, **k: (_Circ(), {"measurement_flip_map": {}})),
    )
    monkeypatch.setattr(wl, "load_compiled_ensemble", lambda entry: None)
    monkeypatch.setattr(wl, "save_compiled", lambda entry, compiled, m: None)
    monkeypatch.setattr(
        wl,
        "prepare_cutting_experiment",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("cut")),
    )
    monkeypatch.setattr(ensemble, "run_counts", lambda *a, **k: {"00": 4, "11": 4})
    monkeypatch.setattr(
        ensemble, "apply_measurement_untwirl_counts", lambda counts, flip_map: counts
    )
    monkeypatch.setattr(
        ensemble,
        "mitigate_twirled_counts",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("m3")),
    )
    monkeypatch.setattr(
        ensemble, "fold_global_for_backend", lambda compiled, backend, f: compiled
    )
    monkeypatch.setattr(
        ensemble,
        "zne_extrapolate_counts",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("zne")),
    )

    with pytest.raises(RuntimeError, match="No feasible candidate"):
        (
            wl.Workload.from_dataset(ds_real)
            .set_target("fake:generic:2")
            .adjust(search="bandit", execute=True, max_candidates=2)
        )


def test_workload_adjust_raises_on_dataset_circuit_record_mismatch(
    monkeypatch, tmp_path
):
    record = wl.CircuitRecord(name="c0", artifact="c0.qpy", format="qpy")
    dsroot = tmp_path / "wlds_mismatch"
    dsroot.mkdir()
    (dsroot / "qbalance_dataset.json").write_text("{}", encoding="utf-8")
    (dsroot / "c0.qpy").write_bytes(b"x")
    ds = wl.CircuitDataset(dsroot, [record])

    monkeypatch.setattr(ds, "load_circuits", lambda: [])
    monkeypatch.setattr(
        wl,
        "resolve_backend",
        lambda b: types.SimpleNamespace(name=lambda: "bk", num_qubits=2),
    )

    with pytest.raises(RuntimeError, match="does not match"):
        wl.Workload.from_dataset(ds).set_target("fake:generic:2").adjust()


def test_overwrite_refuses_to_delete_a_non_directory(tmp_path):
    """Regression: --overwrite onto a file raised a raw errno traceback."""
    import pytest

    from qbalance.dataset import CircuitDataset
    from qbalance.workflow.workload import BalancedWorkload

    target = tmp_path / "notes.txt"
    target.write_text("user data", encoding="utf-8")

    workload = BalancedWorkload(
        dataset=CircuitDataset(tmp_path, []), backend_spec="b", selections={}
    )
    with pytest.raises(NotADirectoryError) as excinfo:
        workload.save(target, overwrite=True)
    # The guard must fire before rmtree, with an explanation rather than an errno.
    assert "is not a directory" in str(excinfo.value)
    assert "Cannot overwrite" in str(excinfo.value)
    assert target.read_text(encoding="utf-8") == "user data"

    with pytest.raises(FileExistsError):
        workload.save(target, overwrite=False)
    assert target.read_text(encoding="utf-8") == "user data"


def test_compile_cmd_overwrite_refuses_to_delete_a_non_directory(tmp_path):
    import pytest
    import typer

    from qbalance.builtin_data import _make_tiny
    from qbalance.dataset import save_dataset

    dataset_dir = tmp_path / "ds"
    save_dataset(dataset_dir, _make_tiny()[:1], overwrite=True)
    target = tmp_path / "notes.txt"
    target.write_text("user data", encoding="utf-8")

    def run(out, overwrite):
        cli.compile_cmd(
            dataset_dir,
            backend="fake:generic:5",
            out=out,
            optimization_level=1,
            routing_method="sabre",
            layout_method=None,
            pauli_twirling=False,
            num_twirls=1,
            dynamical_decoupling=False,
            measurement_twirling=False,
            overwrite=overwrite,
        )

    with pytest.raises(typer.BadParameter) as excinfo:
        run(target, overwrite=True)
    assert "not a directory" in str(excinfo.value)
    assert target.read_text(encoding="utf-8") == "user data"

    # Directories still overwrite normally.
    out_dir = tmp_path / "compiled"
    run(out_dir, overwrite=False)
    run(out_dir, overwrite=True)
    assert (out_dir / "meta.json").exists()


def test_cli_help_keeps_the_extra_name_in_install_hints():
    """Rich markup must not eat the extra out of an install hint.

    Typer renders option help as Rich markup, where ``[aer]`` and ``[report]``
    parse as style tags and are deleted.  That silently turns "install
    qbalance[aer]" into "install qbalance" -- removing the one piece of
    information the hint exists to carry, and leaving an unbalanced paren.
    """
    from typer.testing import CliRunner

    from qbalance.cli import app

    runner = CliRunner()

    def rendered(*args):

        result = runner.invoke(app, list(args), env={"COLUMNS": "200"})
        assert result.exit_code == 0
        # Strip the box drawing and collapse the wrapping Rich applies.
        return " ".join(result.output.replace("│", " ").split())

    assert "qbalance[aer]" in rendered("adjust", "--help")
    assert "qbalance[report]" in rendered("report", "--help")


@pytest.mark.parametrize(
    "name",
    [
        "run[cache]",
        pytest.param(
            "run:sparkles:",
            marks=pytest.mark.skipif(
                sys.platform == "win32", reason="Windows disallows colons in file names"
            ),
        ),
    ],
)
def test_cli_echoes_the_output_path_verbatim(tmp_path, name):
    """The reported path must be the path the command wrote."""
    from typer.testing import CliRunner

    from qbalance.cli import app

    out = tmp_path / name / "ds"
    result = CliRunner().invoke(
        app, ["dataset", "examples", "-o", str(out)], env={"COLUMNS": "220"}
    )

    assert result.exit_code == 0, result.output
    assert out.is_dir()
    assert name in " ".join(result.output.split())


def test_cli_lists_entry_point_names_verbatim(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    package = tmp_path / "qbalance_plugin_display_test-0.1.dist-info"
    package.mkdir()
    (package / "entry_points.txt").write_text(
        "[qbalance.reports]\n"
        "vendor[blue] = example_plugin:render\n"
        "vendor[/red] = example_plugin:render\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    result = CliRunner().invoke(cli.app, ["plugins", "list"], env={"COLUMNS": "180"})

    assert result.exit_code == 0, result.exception
    assert "vendor[blue]" in result.output
    assert "vendor[/red]" in result.output


def test_compile_overwrite_refuses_to_delete_the_source_dataset(tmp_path):
    """Regression: ``compile DATA --out DATA --overwrite`` deleted the dataset.

    The circuits were already loaded, so the compile then succeeded -- after
    removing the directory it had been compiled from.
    """
    from qiskit import QuantumCircuit
    from typer.testing import CliRunner

    from qbalance.cli import app
    from qbalance.dataset import save_dataset

    qc = QuantumCircuit(1, 1, name="c0")
    qc.h(0)
    qc.measure(0, 0)
    dataset_dir = tmp_path / "project" / "ds"
    save_dataset(dataset_dir, [qc])

    for out in (dataset_dir, dataset_dir.parent):
        result = CliRunner().invoke(
            app,
            [
                "compile",
                str(dataset_dir),
                "-b",
                "fake:generic:2",
                "-o",
                str(out),
                "--overwrite",
            ],
            env={"COLUMNS": "220"},
        )
        assert result.exit_code != 0
        assert (dataset_dir / "qbalance_dataset.json").is_file()


@pytest.mark.parametrize("overwrite", [False, True])
@pytest.mark.parametrize("backend_change", [None, "cwd", "source"])
def test_compile_preserves_qasm_includes_that_its_output_would_shadow(
    tmp_path, monkeypatch, overwrite, backend_change
):
    from qiskit import QuantumCircuit
    from typer.testing import CliRunner

    from qbalance import backends
    from qbalance.dataset import DATASET_INDEX, load_dataset, save_dataset

    monkeypatch.chdir(tmp_path)
    source = tmp_path / "source"
    includes = source / "generated"
    includes.mkdir(parents=True)
    (includes / "meta.json").write_text("gate custom a { x a; }", encoding="ascii")
    (source / "input.qasm").write_text(
        'OPENQASM 2.0; include "qelib1.inc"; include "generated/meta.json"; '
        "qreg q[1]; custom q[0];",
        encoding="ascii",
    )
    (source / DATASET_INDEX).write_text(
        json.dumps(
            {"records": [{"name": "input", "artifact": "input.qasm", "format": "qasm"}]}
        ),
        encoding="ascii",
    )
    original = load_dataset(source).load_circuits()
    requested_source = source
    alternate_source = tmp_path / "replacement"
    if backend_change == "source":
        requested_source = tmp_path / "linked-source"
        try:
            requested_source.symlink_to(source, target_is_directory=True)
        except (NotImplementedError, OSError):
            pytest.skip("directory symlinks are not available")
        save_dataset(alternate_source, [QuantumCircuit(1)])
    destination = tmp_path / "generated"
    arguments = [
        "compile",
        str(requested_source),
        "-b",
        "fake:generic:2",
        "-o",
        "generated",
    ]
    if overwrite:
        destination.mkdir()
        (destination / "prior.txt").write_text("previous output", encoding="ascii")
        arguments.append("--overwrite")
    if backend_change is not None:
        alternate = tmp_path / "backend-working-directory"
        alternate.mkdir()
        resolve_backend = backends.resolve_backend

        def resolve_after_change(spec):
            if backend_change == "cwd":
                monkeypatch.chdir(alternate)
            else:
                requested_source.unlink()
                requested_source.symlink_to(alternate_source, target_is_directory=True)
            return resolve_backend(spec)

        monkeypatch.setattr(backends, "resolve_backend", resolve_after_change)

    result = CliRunner().invoke(cli.app, arguments, env={"COLUMNS": "220"})

    assert result.exit_code == 2, result.exception
    assert "shadow a QASM include" in _plain(result.output), result.output
    if overwrite:
        assert list(destination.iterdir()) == [destination / "prior.txt"]
    else:
        assert not destination.exists()
    monkeypatch.chdir(tmp_path)
    assert load_dataset(source).load_circuits() == original


def test_compile_overwrite_preserves_source_artifact_linked_during_compilation(
    tmp_path, monkeypatch
):
    from qiskit import QuantumCircuit
    from typer.testing import CliRunner

    from qbalance.dataset import save_dataset

    circuit = QuantumCircuit(1, name="input")
    circuit.x(0)
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    source = dataset.root / dataset.records[0].artifact
    out = tmp_path / "existing"
    out.mkdir()
    linked = out / source.name
    probe = tmp_path / "probe"
    try:
        probe.symlink_to(source)
    except (NotImplementedError, OSError):
        pytest.skip("file symlinks are unavailable")
    probe.unlink()

    def compile_after_relinking_input(circuit, **kwargs):
        source.rename(linked)
        source.symlink_to(linked)
        return [circuit], {}

    monkeypatch.setattr(pipeline, "compile_ensemble", compile_after_relinking_input)
    response = CliRunner().invoke(
        cli.app,
        [
            "compile",
            str(dataset.root),
            "-b",
            "fake:generic:2",
            "-o",
            str(out),
            "--overwrite",
        ],
    )

    assert response.exit_code == 2, response.exception
    assert "source dataset" in _plain(response.output), response.output
    assert source.is_symlink() and source.samefile(linked)
    assert dataset.load_circuits() == [circuit]
    assert list(out.iterdir()) == [linked]


@pytest.mark.parametrize("command", ["adjust", "compile"])
def test_cli_overwrite_preserves_symlinked_source_artifact(
    tmp_path, monkeypatch, command
):
    from typer.testing import CliRunner

    from qbalance.builtin_data import _make_tiny
    from qbalance.dataset import CircuitDataset, save_dataset

    dataset = save_dataset(tmp_path / "dataset", _make_tiny()[:1])
    out = dataset.root / "out"
    out.mkdir()
    artifact = dataset.root / dataset.records[0].artifact
    source = out / "source.qpy"
    artifact.rename(source)
    original = source.read_bytes()
    try:
        artifact.symlink_to(source)
    except (NotImplementedError, OSError):
        pytest.skip("symlinks are not available here")

    def unexpected_load(self):
        pytest.fail("output conflict should be detected before loading circuits")

    monkeypatch.setattr(CircuitDataset, "load_circuits", unexpected_load)
    result = CliRunner().invoke(
        cli.app,
        [
            command,
            str(dataset.root),
            "-b",
            "fake:generic:5",
            "-o",
            str(out),
            "--overwrite",
        ],
        env={"COLUMNS": "220"},
    )

    assert result.exit_code == 2, result.output
    assert "contains the source dataset" in _plain(result.output)
    assert artifact.read_bytes() == original
    assert set(out.iterdir()) == {source}


@pytest.mark.parametrize(
    "matrix_name, error, message",
    [
        ("report.html", ValueError, "would overwrite the input matrix"),
        ("matrix.json", IsADirectoryError, "is a directory"),
    ],
)
def test_cli_report_checks_both_destinations_before_writing(
    tmp_path, matrix_name, error, message
):
    from typer.testing import CliRunner

    matrix = tmp_path / matrix_name
    matrix.write_text('{"results": []}', encoding="utf-8")
    if matrix_name == "matrix.json":
        (tmp_path / "report.html").mkdir()
    markdown = tmp_path / "report.md"
    markdown.write_text("existing report", encoding="utf-8")

    result = CliRunner().invoke(
        cli.app, ["report", str(matrix), "-o", str(tmp_path), "--html"]
    )

    assert result.exit_code == 1, result.output
    assert isinstance(result.exception, error)
    assert message in str(result.exception)
    assert matrix.read_text(encoding="utf-8") == '{"results": []}'
    assert markdown.read_text(encoding="utf-8") == "existing report"


@pytest.mark.parametrize("existing_reports", [False, True])
def test_cli_report_keeps_outputs_if_html_cannot_render(
    tmp_path, monkeypatch, existing_reports
):
    from typer.testing import CliRunner

    from qbalance.errors import OptionalDependencyError

    matrix = tmp_path / "matrix.json"
    matrix.write_text('{"results": []}', encoding="utf-8")
    out = tmp_path / "reports"
    previous = {"report.md": "previous Markdown", "report.html": "previous HTML"}
    if existing_reports:
        out.mkdir()
        for name, contents in previous.items():
            (out / name).write_text(contents, encoding="utf-8")
    monkeypatch.setitem(sys.modules, "jinja2", None)
    args = ["report", str(matrix), "--out", str(out)]

    result = CliRunner().invoke(cli.app, [*args, "--html"])

    assert result.exit_code == 1
    assert isinstance(result.exception, OptionalDependencyError)
    assert "install qbalance[report]" in str(result.exception)
    if existing_reports:
        for name, contents in previous.items():
            assert (out / name).read_text(encoding="utf-8") == contents
    else:
        assert not out.exists()

    markdown_only = CliRunner().invoke(cli.app, args)
    assert markdown_only.exit_code == 0, markdown_only.output
    assert (
        (out / "report.md").read_text(encoding="utf-8").startswith("# qbalance report")
    )


@pytest.mark.parametrize("existing_reports", [False, True])
def test_cli_report_keeps_outputs_if_html_cannot_be_written(
    tmp_path, monkeypatch, existing_reports
):
    from typer.testing import CliRunner

    from qbalance.reports import common

    pytest.importorskip("jinja2")
    matrix = tmp_path / "matrix.json"
    matrix.write_text('{"results": []}', encoding="utf-8")
    if existing_reports:
        (tmp_path / "report.md").write_text("previous Markdown", encoding="utf-8")
        (tmp_path / "report.html").write_text("previous HTML", encoding="utf-8")
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    atomic_write_bytes = common.atomic_write_bytes

    def enforce_size_limit(path, payload):
        if payload.startswith(b"<!doctype html>"):
            raise OSError(errno.EFBIG, "File too large")
        atomic_write_bytes(path, payload)

    monkeypatch.setattr(common, "atomic_write_bytes", enforce_size_limit)
    result = CliRunner().invoke(
        cli.app, ["report", str(matrix), "-o", str(tmp_path), "--html"]
    )

    assert isinstance(result.exception, OSError)
    assert result.exception.errno == errno.EFBIG
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before


def test_cli_reports_share_one_matrix_snapshot(tmp_path, monkeypatch):
    import json

    from typer.testing import CliRunner

    from qbalance.utils import atomic_write_bytes

    pytest.importorskip("jinja2")
    matrix = tmp_path / "run-matrix.json"
    out = tmp_path / "reports"

    def matrix_bytes(backend):
        return (
            json.dumps(
                {
                    "results": [
                        {
                            "backend": backend,
                            "strategy": {"optimization_level": level},
                            "metrics": {"depth": depth, "two_qubit_ops": two_qubit_ops},
                        }
                        for level, depth, two_qubit_ops in (
                            (3, "deeper", 0),
                            (1, "shallower", 1),
                        )
                    ]
                }
            )
            .replace('"deeper"', "9007199254740993.0")
            .replace('"shallower"', "9007199254740992.0")
            .encode("utf-8")
        )

    matrix.write_bytes(matrix_bytes("first-backend"))
    load_matrix = cli._load_matrix_snapshot
    reads = []

    def read_then_replace(path, *args, **kwargs):
        snapshot = load_matrix(path, *args, **kwargs)
        if path == matrix:
            reads.append(path)
            if len(reads) == 1:
                atomic_write_bytes(matrix, matrix_bytes("second-backend"))
        return snapshot

    monkeypatch.setattr(cli, "_load_matrix_snapshot", read_then_replace)
    result = CliRunner().invoke(
        cli.app, ["report", str(matrix), "-o", str(out), "--html"]
    )

    assert result.exit_code == 0, result.output
    for filename in ("report.md", "report.html"):
        contents = (out / filename).read_text(encoding="utf-8")
        assert "first-backend" in contents
        assert "second-backend" not in contents
        assert matrix.name in contents
        assert contents.index("opt1") < contents.index("opt3")
    assert reads == [matrix]


@pytest.mark.parametrize("html", [False, True])
@pytest.mark.parametrize(
    "raw_filename",
    [
        False,
        pytest.param(
            True,
            marks=pytest.mark.skipif(
                sys.platform == "win32", reason="requires a POSIX byte filename"
            ),
        ),
    ],
)
def test_cli_report_escapes_unencodable_labels(tmp_path, html, raw_filename):
    import json

    from typer.testing import CliRunner

    if html:
        pytest.importorskip("jinja2")
    if raw_filename:
        matrix = tmp_path / "matrix-\udcff.json"
        backend = "backend-é"
        label = r"matrix-\udcff.json"
    else:
        matrix = tmp_path / "matrix.json"
        backend = "backend-é-\ud800"
        label = r"backend-é-\ud800"
    data = json.dumps({"results": [{"backend": backend, "strategy": {}}]})
    try:
        matrix.write_text(data, encoding="utf-8")
    except OSError as exc:
        if raw_filename and exc.errno in {errno.EILSEQ, errno.EINVAL}:
            pytest.skip("filesystem does not support this byte filename")
        raise
    out = tmp_path / "reports"
    args = ["report", str(matrix), "-o", str(out)]
    if html:
        args.append("--html")

    result = CliRunner().invoke(cli.app, args)

    assert result.exit_code == 0, result.exception
    paths = [out / "report.md", out / "report.html"] if html else [out / "report.md"]
    for path in paths:
        contents = path.read_text(encoding="utf-8")
        assert label in contents
        assert "backend-é" in contents


def test_compile_preserves_every_instance_schedule(tmp_path, monkeypatch):
    from qiskit import QuantumCircuit
    from typer.testing import CliRunner

    from qbalance import load_qpy_circuits, save_dataset
    from qbalance.transpile import pipeline
    from qbalance.utils import _circuit_schedule

    circuit = QuantumCircuit(3, 3, name="scheduled")
    circuit.x(0)
    circuit.cx(0, 1)
    circuit.barrier()
    circuit.measure(range(3), range(3))
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    out = tmp_path / "compiled_out"
    compile_ensemble = pipeline.compile_ensemble
    schedules = []

    def record_schedules(*args, **kwargs):
        instances, metrics = compile_ensemble(*args, **kwargs)
        schedules.extend(_circuit_schedule(instance) for instance in instances)
        return instances, metrics

    monkeypatch.setattr(pipeline, "compile_ensemble", record_schedules)
    result = CliRunner().invoke(
        cli.app,
        [
            "compile",
            str(dataset.root),
            "-b",
            "fake:generic:3",
            "-o",
            str(out),
            "--dd",
            "--meas-twirl",
            "--num-twirls",
            "2",
        ],
    )

    assert result.exit_code == 0, result.output or str(result.exception)
    assert len(schedules) == 2 and all(schedule is not None for schedule in schedules)
    loaded = load_qpy_circuits(out / "compiled" / "scheduled.qpy")
    assert [_circuit_schedule(instance) for instance in loaded] == schedules


@pytest.mark.parametrize(
    "stems",
    [("bell", "bell"), ("b" * 250, "b" * 250), ("Café", "Cafe\u0301")],
    ids=["short-stem", "long-stem", "unicode-normalization"],
)
def test_compile_keeps_one_output_per_record_when_stems_collide(tmp_path, stems):
    """QPY and QASM inputs with the same stem each get their own output file."""
    import json
    from unicodedata import normalize

    from qiskit import QuantumCircuit, qpy
    from typer.testing import CliRunner

    from qbalance.cli import app

    dataset_dir = tmp_path / "ds"
    dataset_dir.mkdir()
    first = QuantumCircuit(1, 1)
    first.x(0)
    first.measure(0, 0)
    qpy_name, qasm_name = f"{stems[0]}.qpy", f"{stems[1]}.qasm"
    try:
        with (dataset_dir / qpy_name).open("wb") as handle:
            qpy.dump(first, handle)
        (dataset_dir / qasm_name).write_text(
            'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[1];\ncreg c[1];\n'
            "measure q[0] -> c[0];\n",
            encoding="utf-8",
        )
    except OSError as exc:
        if len(stems[0]) > 200 and (
            exc.errno == errno.ENAMETOOLONG or getattr(exc, "winerror", None) == 206
        ):
            pytest.skip("filesystem does not support the long source filenames")
        raise
    (dataset_dir / "qbalance_dataset.json").write_text(
        json.dumps(
            {
                "version": 1,
                "records": [
                    {"name": "a", "artifact": qpy_name, "format": "qpy"},
                    {"name": "b", "artifact": qasm_name, "format": "qasm"},
                ],
            }
        ),
        encoding="utf-8",
    )

    out = tmp_path / "compiled_out"
    result = CliRunner().invoke(
        app,
        ["compile", str(dataset_dir), "-b", "fake:generic:2", "-o", str(out)],
        env={"COLUMNS": "220"},
    )

    assert result.exit_code == 0, result.output or str(result.exception)
    # meta.json says which file holds which record: the names alone cannot.
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    artifacts = meta["artifacts"]
    assert set(artifacts) == {"a", "b"}
    assert len({normalize("NFC", name.casefold()) for name in artifacts.values()}) == 2
    assert {p.relative_to(out).as_posix() for p in (out / "compiled").iterdir()} == set(
        artifacts.values()
    )
    if stems[0] == "bell":
        assert artifacts == {"a": "compiled/bell.qpy", "b": "compiled/bell_1.qpy"}
    with (out / artifacts["a"]).open("rb") as handle:
        assert qpy.load(handle)[0].count_ops().get("x", 0) == 1
    with (out / artifacts["b"]).open("rb") as handle:
        assert qpy.load(handle)[0].count_ops().get("x", 0) == 0


@pytest.mark.skipif(os.name != "posix", reason="fixture requires POSIX filenames")
@pytest.mark.parametrize(
    ("raw_name", "portable_name"),
    [(b"legacy-\xff.qpy", "legacy.qpy"), (b"readout?.qpy", "readout.qpy")],
)
def test_compile_uses_portable_names_for_legacy_artifacts(
    tmp_path, raw_name, portable_name
):
    from zipfile import ZipFile

    from qiskit import QuantumCircuit, qpy
    from typer.testing import CliRunner

    from qbalance.dataset import DATASET_INDEX, save_dataset

    circuit = QuantumCircuit(1, name="input")
    circuit.x(0)
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    source = dataset.root / dataset.records[0].artifact
    legacy = dataset.root / os.fsdecode(raw_name)
    try:
        source.rename(legacy)
    except OSError as exc:
        if exc.errno in {errno.EILSEQ, errno.EINVAL}:
            pytest.skip("filesystem does not support the legacy filename")
        raise
    index = dataset.root / DATASET_INDEX
    payload = json.loads(index.read_bytes())
    payload["records"][0]["artifact"] = legacy.name
    index.write_text(json.dumps(payload), encoding="utf-8")
    out = tmp_path / "compiled"

    result = CliRunner().invoke(
        cli.app,
        ["compile", str(dataset.root), "-b", "fake:generic:2", "-o", str(out)],
    )

    assert result.exit_code == 0, result.exception
    metadata = json.loads((out / "meta.json").read_bytes())
    artifact = metadata["artifacts"]["input"]
    assert artifact == f"compiled/{portable_name}"
    with ZipFile(tmp_path / "compiled.zip", "w") as archive:
        archive.write(out / artifact, artifact)
    with (
        ZipFile(tmp_path / "compiled.zip") as archive,
        archive.open(artifact) as stream,
    ):
        (restored,) = qpy.load(stream)
    assert restored.count_ops().get("x", 0) == 1


@pytest.mark.parametrize("stem", ["b" * 250, "😀" * 125], ids=["ascii", "utf16"])
def test_compiled_artifact_shortens_overlong_windows_crt_filename(
    tmp_path, monkeypatch, stem
):
    monkeypatch.setattr(cli, "sys", types.SimpleNamespace(platform="win32"))
    path_type = type(tmp_path)
    real_open = path_type.open
    attempted = []

    def windows_open(path, *args, **kwargs):
        if path.parent == tmp_path:
            attempted.append(path.name)
            if len(path.name.encode("utf-16-le")) > 2 * 255:
                raise OSError(errno.EINVAL, "Invalid argument", str(path))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(path_type, "open", windows_open)
    used_outputs = {f"{stem}.qpy".casefold()}

    name, handle = cli._open_compiled_artifact(tmp_path, stem, used_outputs)
    handle.close()

    assert attempted == [f"{stem}_1.qpy", name]
    assert (tmp_path / name).is_file()
    assert used_outputs == {f"{stem}.qpy".casefold(), name.casefold()}


def test_compiled_artifact_propagates_windows_crt_invalid_short_filename(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(cli, "sys", types.SimpleNamespace(platform="win32"))
    path_type = type(tmp_path)
    real_open = path_type.open
    attempted = []

    def windows_open(path, *args, **kwargs):
        if path.parent == tmp_path:
            attempted.append(path.name)
            raise OSError(errno.EINVAL, "Invalid argument", str(path))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(path_type, "open", windows_open)

    with pytest.raises(OSError) as error:
        cli._open_compiled_artifact(tmp_path, "bell", set())

    assert error.value.errno == errno.EINVAL
    assert attempted == ["bell.qpy"]


def test_a_failed_compile_keeps_the_previous_output(tmp_path, monkeypatch):
    """Regression: compile --overwrite deleted --out before compiling.

    A circuit that then failed to compile left a half-written directory where
    the previous, complete output had been.
    """
    from qiskit import QuantumCircuit
    from typer.testing import CliRunner

    from qbalance.cli import app
    from qbalance.dataset import save_dataset

    circuit = QuantumCircuit(1, 1, name="c0")
    circuit.x(0)
    circuit.measure(0, 0)
    dataset_dir = tmp_path / "ds"
    save_dataset(dataset_dir, [circuit])
    out = tmp_path / "compiled_out"
    args = ["compile", str(dataset_dir), "-b", "fake:generic:2", "-o", str(out)]

    first = CliRunner().invoke(app, args, env={"COLUMNS": "220"})
    assert first.exit_code == 0, first.output
    before = {
        str(path.relative_to(out)): path.read_bytes()
        for path in sorted(out.rglob("*"))
        if path.is_file()
    }

    def _cannot_compile(*a, **k):
        raise RuntimeError("cannot compile")

    monkeypatch.setattr(pipeline, "compile_ensemble", _cannot_compile)
    second = CliRunner().invoke(app, [*args, "--overwrite"], env={"COLUMNS": "220"})

    assert second.exit_code != 0
    assert {
        str(path.relative_to(out)): path.read_bytes()
        for path in sorted(out.rglob("*"))
        if path.is_file()
    } == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["compiled_out", "ds"]


@pytest.mark.skipif(
    os.name != "posix" or os.geteuid() == 0,
    reason="requires non-root POSIX permissions",
)
def test_compile_with_restrictive_umask_preserves_modes_and_previous_output(tmp_path):
    from qiskit import QuantumCircuit, qpy

    from qbalance.dataset import save_dataset

    circuit = QuantumCircuit(1, name="small")
    circuit.x(0)
    too_wide = QuantumCircuit(3, name="too_wide")
    too_wide.cx(0, 2)
    dataset = save_dataset(tmp_path / "input", [circuit])
    invalid = save_dataset(tmp_path / "invalid", [circuit, too_wide])
    output = tmp_path / "output"
    output.mkdir()
    previous = output / "previous.txt"
    previous.write_bytes(b"previous complete output")

    def compile_dataset(path):
        return run(
            [
                sys.executable,
                "-W",
                "error",
                "-m",
                "qbalance",
                "compile",
                str(path),
                "--backend",
                "fake:generic:2",
                "--out",
                str(output),
                "--overwrite",
            ],
            umask=0o777,
            capture_output=True,
            text=True,
        )

    result = compile_dataset(invalid.root)
    assert result.returncode == 1, result.stderr
    assert "Circuit 'too_wide' could not be compiled" in result.stderr
    assert previous.read_bytes() == b"previous complete output"
    assert not list(tmp_path.glob(".qbalance-*"))

    result = compile_dataset(dataset.root)
    assert result.returncode == 0, result.stderr
    for directory in (output, output / "compiled"):
        assert stat.S_IMODE(directory.stat().st_mode) == 0
        directory.chmod(stat.S_IRWXU)
    assert not previous.exists()

    metadata = output / "meta.json"
    assert stat.S_IMODE(metadata.stat().st_mode) == 0
    metadata.chmod(stat.S_IRUSR)
    artifact = output / json.loads(metadata.read_text())["artifacts"]["small"]
    assert stat.S_IMODE(artifact.stat().st_mode) == 0
    artifact.chmod(stat.S_IRUSR)
    with artifact.open("rb") as stream:
        (restored,) = qpy.load(stream)
    assert restored.count_ops() == {"x": 1}
    assert not list(tmp_path.glob(".qbalance-*"))


@pytest.mark.parametrize("command", ["dataset", "compile", "adjust"])
@pytest.mark.parametrize("late_file", [False, True])
def test_cli_directory_publication_preserves_a_late_file(
    tmp_path, monkeypatch, command, late_file
):
    from typer.testing import CliRunner

    from qbalance import utils
    from qbalance.builtin_data import _make_tiny
    from qbalance.dataset import save_dataset

    dataset = save_dataset(tmp_path / "dataset", _make_tiny()[:1])
    out = tmp_path / "output"
    create_staging = utils._create_temporary_directory

    def create_with_competing_output(parent, **kwargs):
        staging = create_staging(parent, **kwargs)
        if late_file and parent == out.parent:
            assert not out.exists()
            out.write_bytes(b"competing output")
        return staging

    monkeypatch.setattr(
        utils, "_create_temporary_directory", create_with_competing_output
    )
    if command == "dataset":
        args = ["dataset", "examples"]
    else:
        args = [command, str(dataset.root), "-b", "fake:generic:5"]
        if command == "adjust":
            args.extend(
                ["--max-candidates", "1", "--cache-root", str(tmp_path / "cache")]
            )
    result = CliRunner().invoke(cli.app, [*args, "-o", str(out), "--overwrite"])

    if late_file:
        assert isinstance(result.exception, NotADirectoryError)
        assert "not a directory" in str(result.exception)
        assert out.read_bytes() == b"competing output"
    else:
        assert result.exit_code == 0, result.exception
        assert out.is_dir()


def test_compile_reports_the_published_directory_after_the_output_link_moves(
    tmp_path, monkeypatch
):
    from qiskit import QuantumCircuit
    from typer.testing import CliRunner

    import qbalance.utils as utils_module
    from qbalance.dataset import save_dataset

    original = tmp_path / "original"
    redirected = tmp_path / "redirected"
    original.mkdir()
    redirected.mkdir()
    alias = tmp_path / "alias"
    try:
        alias.symlink_to(original, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("directory symlinks are unavailable")
    dataset = save_dataset(tmp_path / "input", [QuantumCircuit(1, name="trial")])
    published = original.resolve() / "out"
    replace_with_retry = utils_module._replace_with_retry

    def replace_and_redirect(source, destination):
        replace_with_retry(source, destination)
        if destination == published:
            alias.unlink()
            alias.symlink_to(redirected, target_is_directory=True)

    monkeypatch.setattr(utils_module, "_replace_with_retry", replace_and_redirect)
    result = CliRunner().invoke(
        cli.app,
        [
            "compile",
            str(dataset.root),
            "--backend",
            "fake:generic:2",
            "--out",
            str(alias / "out"),
            "--overwrite",
        ],
        env={"COLUMNS": "250"},
    )

    assert result.exit_code == 0, result.output
    assert str(published) in result.output
    assert (published / "compiled" / "trial.qpy").is_file()
    assert not (redirected / "out").exists()


def test_compile_checks_the_output_before_loading_the_dataset(tmp_path):
    """--out is validated before any work, like adjust and dataset."""
    from typer.testing import CliRunner

    from qbalance.cli import app

    taken = tmp_path / "taken"
    taken.write_text("not a directory", encoding="utf-8")
    result = CliRunner().invoke(
        app,
        [
            "compile",
            str(tmp_path / "missing"),
            "-b",
            "fake:generic:2",
            "-o",
            str(taken),
        ],
        env={"COLUMNS": "220"},
    )

    # The output problem is reported, not the missing dataset.
    assert result.exit_code == 2
    assert "exists" in result.output
    assert taken.read_text(encoding="utf-8") == "not a directory"


@pytest.mark.parametrize("command", ["compile", "adjust"])
def test_cli_anchors_relative_output_and_cache_before_backend_resolution(
    tmp_path, monkeypatch, command
):
    from qiskit import QuantumCircuit
    from typer.testing import CliRunner

    from qbalance import backends
    from qbalance.dataset import save_dataset

    caller = tmp_path / "caller"
    provider = tmp_path / "provider"
    circuit = QuantumCircuit(1, 1, name="caller")
    circuit.x(0)
    circuit.measure(0, 0)
    save_dataset(caller / "dataset", [circuit])
    previous_output = provider / "output" / "previous"
    previous_output.parent.mkdir(parents=True)
    previous_output.write_text("provider results", encoding="utf-8")
    original_resolve = backends.resolve_backend
    monkeypatch.chdir(caller)

    def resolve_backend(spec):
        backend = original_resolve(spec)
        monkeypatch.chdir(provider)
        return backend

    monkeypatch.setattr(
        backends if command == "compile" else wl, "resolve_backend", resolve_backend
    )
    args = [command, "dataset", "-b", "fake:generic:2", "-o", "output", "--overwrite"]
    if command == "adjust":
        args.extend(["--max-candidates", "1", "--cache-root", "caller-cache"])
    result = CliRunner().invoke(cli.app, args)

    assert result.exit_code == 0, result.exception
    assert previous_output.read_text(encoding="utf-8") == "provider results"
    artifact = "meta.json" if command == "compile" else "results.json"
    assert (caller / "output" / artifact).is_file()
    if command == "adjust":
        assert (caller / "caller-cache" / "cache").is_dir()
        assert not (provider / "caller-cache").exists()


def test_compile_writes_every_twirl_instance(tmp_path):
    """The compiled QPY holds the whole ensemble, in flip-map order."""
    import json

    from qiskit import QuantumCircuit, qpy
    from typer.testing import CliRunner

    from qbalance.cli import app
    from qbalance.dataset import save_dataset

    qc = QuantumCircuit(2, 2, name="bell")
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    save_dataset(tmp_path / "ds", [qc])

    out = tmp_path / "compiled"
    result = CliRunner().invoke(
        app,
        [
            "compile",
            str(tmp_path / "ds"),
            "-b",
            "fake:generic:3",
            "-o",
            str(out),
            "--pauli-twirling",
            "--num-twirls",
            "3",
            "--meas-twirl",
        ],
        env={"COLUMNS": "220"},
    )

    assert result.exit_code == 0, result.output
    with (out / "compiled" / "bell.qpy").open("rb") as handle:
        instances = qpy.load(handle)
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert len(instances) == 3
    assert meta["circuits"]["bell"]["twirl_instances"] == 3
    assert len(meta["circuits"]["bell"]["measurement_flip_maps"]) == 3


@pytest.mark.parametrize("symbolic", [False, True])
def test_compile_exports_physical_delay(tmp_path, monkeypatch, symbolic):
    from qiskit import QuantumCircuit, qpy
    from qiskit.circuit import Delay, Duration, Parameter
    from qiskit.circuit.classical import expr
    from qiskit.providers.basic_provider import BasicSimulator
    from qiskit.transpiler import PassManager, Target
    from qiskit.transpiler.passes import TimeUnitConversion
    from typer.testing import CliRunner

    from qbalance.dataset import save_dataset

    target = Target.from_configuration(["x", "measure", "delay"], num_qubits=1)
    backend = BasicSimulator(target=target)
    monkeypatch.setattr("qbalance.backends.resolve_backend", lambda _: backend)
    circuit = QuantumCircuit(1, 1, name="timed")
    circuit.x(0)
    duration = 3.125e-8
    parameter = Parameter("latency")
    if symbolic:
        circuit.delay(parameter, 0, "ns")
    else:
        # Use an already portable source artifact to exercise the compiled writer.
        circuit.delay(expr.lift(Duration.s(duration)), 0)
    circuit.measure(0, 0)
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    out = tmp_path / "output"

    result = CliRunner().invoke(
        cli.app,
        ["compile", str(dataset.root), "-b", "test:seconds", "-o", str(out)],
    )

    assert result.exit_code == 0, result.output
    artifact = out / "compiled" / "timed.qpy"
    if symbolic:
        from qbalance import load_qpy_circuits

        (compiled,) = load_qpy_circuits(artifact)
        assert set(compiled.parameters) == {parameter}
        compiled = compiled.assign_parameters({parameter: 31.25})
    else:
        with artifact.open("rb") as handle:
            (compiled,) = qpy.load(handle)
        (delay,) = [
            entry.operation
            for entry in compiled.data
            if isinstance(entry.operation, Delay)
        ]
        assert delay.unit == "expr"
    normalized = PassManager(TimeUnitConversion(target=target)).run(compiled)
    (delay,) = [
        entry.operation
        for entry in normalized.data
        if isinstance(entry.operation, Delay)
    ]
    assert delay.unit == "s"
    assert delay.duration == pytest.approx(duration, rel=1e-12, abs=0.0)


def test_cli_reports_user_errors_without_a_traceback(tmp_path, monkeypatch, capsys):
    """Regression: every bad input printed a full traceback.

    A missing dataset, an existing output directory, an unknown backend or an
    invalid option are expected input errors; burying their one-line message
    in a traceback made them read like crashes.  Genuine bugs keep theirs.
    """
    import sys

    from qbalance import cli

    def invoke(*argv):
        monkeypatch.setattr(sys, "argv", ["qbalance", *argv])
        with pytest.raises(SystemExit) as exit_info:
            cli.main()
        captured = capsys.readouterr()
        return exit_info.value.code, types.SimpleNamespace(
            err=_plain(captured.err), out=_plain(captured.out), raw_err=captured.err
        )

    code, captured = invoke(
        "adjust",
        str(tmp_path / "nowhere"),
        "-b",
        "fake:generic:5",
        "-o",
        str(tmp_path / "o"),
    )
    assert code == 1
    assert "Error:" in captured.err and "nowhere" in captured.err
    assert "Traceback" not in captured.err + captured.out

    # The file name arrives whole: the error line is never hard-wrapped.
    # (Windows quotes the path with doubled backslashes, so match the name.)
    assert "qbalance_dataset.json" in captured.err

    from qbalance.builtin_data import _make_tiny
    from qbalance.dataset import save_dataset

    save_dataset(tmp_path / "ds", _make_tiny()[:1])
    code, captured = invoke(
        "adjust",
        str(tmp_path / "ds"),
        "-b",
        "nosuch:backend",
        "-o",
        str(tmp_path / "o"),
    )
    assert code == 1 and "Unknown backend kind 'nosuch'" in captured.err

    code, captured = invoke(
        "compile",
        str(tmp_path / "ds"),
        "-b",
        "fake:generic:5",
        "-o",
        str(tmp_path / "o"),
        "--optimization-level",
        "4",
    )
    assert code == 1
    assert len(captured.raw_err.splitlines()) == 1
    assert "Error:" in captured.err and "optimization_level" in captured.err

    code, captured = invoke("plugins", "list")
    assert code == 0

    def boom(*args, **kwargs):
        raise KeyError("internal bug")

    monkeypatch.setattr(cli.Workload, "from_path", boom)
    monkeypatch.setattr(
        sys, "argv", ["qbalance", "adjust", str(tmp_path), "-b", "b", "-o", "o"]
    )
    with pytest.raises(KeyError, match="internal bug"):
        cli.main()


@pytest.mark.parametrize("command", ["adjust", "compile"])
def test_cli_overwrite_handles_source_symlink_loop(
    tmp_path, monkeypatch, capsys, command
):
    dataset = tmp_path / "dataset-loop"
    try:
        dataset.symlink_to(dataset.name, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not available here")
    out = tmp_path / "previous-output"
    out.mkdir()
    (out / "preserved").touch()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "qbalance",
            command,
            str(dataset),
            "-b",
            "fake:generic:5",
            "-o",
            str(out),
            "--overwrite",
        ],
    )

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 1
    error = capsys.readouterr().err
    assert len(error.splitlines()) == 1
    assert "Error:" in error and "dataset-loop" in error
    assert (out / "preserved").is_file()


def _plain(output: str) -> str:
    """Rich output as plain words: no colors, panel borders or line wrapping.

    CI forces colored output, and the usage-error panel wraps its message,
    so a phrase can span ANSI codes, borders and a line break.
    """
    import re

    text = re.sub(r"\x1b\[[0-9;]*m", "", output)
    text = re.sub(r"[\u2500-\u257f]", " ", text)
    return " ".join(text.split())


def test_compile_reports_an_uncompilable_circuit_without_a_traceback(
    tmp_path, monkeypatch, capsys
):
    """Regression: Qiskit's TranspilerError escaped compile as a traceback.

    A circuit wider than the device, or an unknown layout or routing method,
    is bad input -- adjust and matrix record it per candidate -- yet compile
    crashed with a full traceback.  It is now one line naming the circuit.
    """
    import sys

    from qbalance import cli
    from qbalance.builtin_data import _make_tiny
    from qbalance.dataset import save_dataset

    dataset_dir = tmp_path / "ds"
    save_dataset(dataset_dir, _make_tiny())  # qft4 needs 4 qubits

    def invoke(*extra):
        argv = ["qbalance", "compile", str(dataset_dir), "-o", str(tmp_path / "o")]
        monkeypatch.setattr(sys, "argv", [*argv, *extra])
        with pytest.raises(SystemExit) as exit_info:
            cli.main()
        captured = capsys.readouterr()
        return exit_info.value.code, _plain(captured.err + captured.out)

    code, output = invoke("-b", "fake:generic:2")
    assert code == 1
    assert "Traceback" not in output
    assert (
        "Error: Circuit 'ghz3' could not be compiled for fake:generic:2: "
        "Number of qubits greater than device." in output
    )

    code, output = invoke("-b", "fake:generic:5", "--routing-method", "bogus:sparkles:")
    assert code == 1
    assert "Traceback" not in output
    assert "Invalid plugin name bogus:sparkles: for stage routing" in output
    assert not (tmp_path / "o").exists()


def test_cli_checks_the_output_directory_before_running(tmp_path, monkeypatch):
    """Regression: adjust found an unusable --out only when saving.

    The whole search ran first, then save() refused the existing directory
    (or the one holding the dataset) and the results were lost.
    """
    from typer.testing import CliRunner

    from qbalance import cli
    from qbalance.builtin_data import _make_tiny
    from qbalance.dataset import save_dataset

    save_dataset(tmp_path / "ds", _make_tiny()[:1])
    (tmp_path / "taken").mkdir()
    ran: list = []
    monkeypatch.setattr(
        cli.Workload, "from_path", classmethod(lambda cls, d: ran.append(d))
    )

    for out, extra, message in (
        (tmp_path / "taken", [], "use --overwrite"),
        (tmp_path / "ds", ["--overwrite"], "contains the source dataset"),
        (tmp_path, ["--overwrite"], "contains the source dataset"),
    ):
        result = CliRunner().invoke(
            cli.app,
            [
                "adjust",
                str(tmp_path / "ds"),
                "-b",
                "fake:generic:5",
                "-o",
                str(out),
                *extra,
            ],
            env={"COLUMNS": "220"},
        )
        assert result.exit_code == 2, result.output
        assert message in _plain(result.output)

    result = CliRunner().invoke(
        cli.app,
        ["dataset", "examples", "-o", str(tmp_path / "taken")],
        env={"COLUMNS": "220"},
    )
    assert result.exit_code == 2 and "use --overwrite" in _plain(result.output)
    assert ran == []  # nothing was computed


@pytest.mark.parametrize("dangling_link", [False, True])
def test_adjust_rejects_output_below_a_non_directory(tmp_path, dangling_link):
    from typer.testing import CliRunner

    from qbalance.builtin_data import _make_tiny
    from qbalance.dataset import save_dataset

    dataset = save_dataset(tmp_path / "dataset", _make_tiny()[:1])
    blocked = tmp_path / "blocked-parent"
    if dangling_link:
        try:
            blocked.symlink_to("missing", target_is_directory=True)
        except (OSError, NotImplementedError):
            pytest.skip("symlinks are not available here")
    else:
        blocked.write_text("preserve", encoding="utf-8")
    cache_root = tmp_path / "cache"
    result = CliRunner().invoke(
        cli.app,
        [
            "adjust",
            str(dataset.root),
            "-b",
            "fake:generic:5",
            "-o",
            str(blocked / "intermediate" / "output"),
            "--max-candidates",
            "1",
            "--cache-root",
            str(cache_root),
        ],
        env={"COLUMNS": "220"},
    )

    assert result.exit_code == 2, result.exception
    assert "blocked-parent is not a directory" in _plain(result.output)
    assert not cache_root.exists()


@pytest.mark.parametrize("use_default_cache", [False, True])
def test_adjust_rejects_compile_cache_inside_output_before_work(
    tmp_path, monkeypatch, use_default_cache
):
    from typer.testing import CliRunner

    from qbalance import cache

    out = tmp_path / "balanced"
    cache_root = out / "compile-cache"
    args = ["adjust", str(tmp_path / "dataset"), "-b", "fake:generic:5", "-o", str(out)]
    if use_default_cache:
        monkeypatch.setattr(cache, "default_cache_dir", lambda _: cache_root)
        out.mkdir()
        (out / "prior-results.json").write_text("{}", encoding="utf-8")
        args.append("--overwrite")
    else:
        args.extend(["--cache-root", str(cache_root)])

    def unexpected_load(*args, **kwargs):
        pytest.fail(
            "cache and output conflict should be detected before dataset loading"
        )

    monkeypatch.setattr(cli.Workload, "from_path", unexpected_load)
    result = CliRunner().invoke(cli.app, args, env={"COLUMNS": "220"})

    assert result.exit_code == 2, result.output
    assert "The compile cache would be inside --out" in _plain(result.output)
    if use_default_cache:
        assert (out / "prior-results.json").read_text(encoding="utf-8") == "{}"
    else:
        assert not out.exists()
    assert not cache_root.exists()


@pytest.mark.parametrize("route", ["direct", "indirect", "aliased-parent"])
def test_adjust_refuses_output_that_would_remove_cache_path(
    tmp_path, monkeypatch, route
):
    from typer.testing import CliRunner

    out = tmp_path / "output-parent" / "balanced"
    out.mkdir(parents=True)
    prior = out / "prior-results.json"
    prior.write_text("{}", encoding="utf-8")
    external = tmp_path / "external-cache"
    external.mkdir()
    link = out / "cache-link"
    try:
        link.symlink_to(external, target_is_directory=True)
        if route == "indirect":
            cache_root = tmp_path / "cache-access"
            cache_root.symlink_to(link, target_is_directory=True)
        elif route == "aliased-parent":
            alias = tmp_path / "parent-alias"
            alias.symlink_to(out.parent, target_is_directory=True)
            cache_root = alias / out.name / link.name
        else:
            cache_root = link
    except (NotImplementedError, OSError):
        pytest.skip("symlinks are not available here")

    def unexpected_load(*args, **kwargs):
        pytest.fail(
            "cache and output conflict should be detected before dataset loading"
        )

    monkeypatch.setattr(cli.Workload, "from_path", unexpected_load)
    result = CliRunner().invoke(
        cli.app,
        [
            "adjust",
            str(tmp_path / "dataset"),
            "-b",
            "fake:generic:5",
            "-o",
            str(out),
            "--cache-root",
            str(cache_root),
            "--overwrite",
        ],
        env={"COLUMNS": "220"},
    )

    assert result.exit_code == 2, result.output
    assert "Choose a --cache-root outside the output directory" in _plain(result.output)
    assert cache_root.samefile(external)
    assert prior.read_text(encoding="utf-8") == "{}"


@pytest.mark.parametrize("redirected", ["output-parent", "compile-cache", "staging"])
def test_adjust_preserves_compile_cache_after_directory_links_move(
    tmp_path, monkeypatch, redirected
):
    from qiskit import QuantumCircuit
    from typer.testing import CliRunner

    from qbalance import utils
    from qbalance.dataset import save_dataset

    source = QuantumCircuit(1, name="trial")
    source.x(0)
    dataset = save_dataset(tmp_path / "dataset", [source])
    output = tmp_path / "at-risk" / "balanced"
    cache_root = output / "compile-cache"
    cache_dir = cache_root / "cache"
    cache_dir.mkdir(parents=True)
    previous = cache_dir / "previous"
    previous.write_bytes(b"previous cache data")
    original_dir = tmp_path / "original"
    original_dir.mkdir()
    alias = tmp_path / "alias"
    new_target = output.parent if redirected == "output-parent" else cache_root
    try:
        alias.symlink_to(original_dir, target_is_directory=True)
    except (NotImplementedError, OSError):
        pytest.skip("directory symlinks are not available")

    def redirect_link():
        alias.unlink()
        alias.symlink_to(new_target, target_is_directory=True)

    if redirected == "staging":
        create_staging = utils._create_temporary_directory

        def create_and_redirect(parent, **kwargs):
            stage = create_staging(parent, **kwargs)
            if parent == output.parent:
                redirect_link()
            return stage

        monkeypatch.setattr(utils, "_create_temporary_directory", create_and_redirect)
    else:
        resolve_backend = wl.resolve_backend

        def resolve_and_redirect(spec):
            redirect_link()
            return resolve_backend(spec)

        monkeypatch.setattr(wl, "resolve_backend", resolve_and_redirect)

    requested_output = alias / output.name if redirected == "output-parent" else output
    requested_cache = cache_root if redirected == "output-parent" else alias
    response = CliRunner().invoke(
        cli.app,
        [
            "adjust",
            str(dataset.root),
            "-b",
            "fake:generic:2",
            "-o",
            str(requested_output),
            "--cache-root",
            str(requested_cache),
            "--max-candidates",
            "1",
            "--overwrite",
        ],
        env={"COLUMNS": "220"},
    )

    assert previous.read_bytes() == b"previous cache data"
    assert not (output / "results.json").exists()
    assert response.exit_code == 2, response.exception
    assert "Choose a --cache-root outside the output directory" in _plain(
        response.output
    )
    assert list(output.parent.iterdir()) == [output]


@pytest.mark.parametrize("error", [OSError, RuntimeError])
def test_adjust_proceeds_when_default_cache_lookup_fails(tmp_path, monkeypatch, error):
    from typer.testing import CliRunner

    from qbalance import cache
    from qbalance.builtin_data import _make_tiny
    from qbalance.dataset import save_dataset

    def inaccessible_cache(_):
        raise error("cache unavailable")

    monkeypatch.setattr(cache, "default_cache_dir", inaccessible_cache)
    dataset = save_dataset(tmp_path / "dataset", _make_tiny()[:1])
    out = tmp_path / "balanced"
    result = CliRunner().invoke(
        cli.app,
        [
            "adjust",
            str(dataset.root),
            "-b",
            "fake:generic:5",
            "-o",
            str(out),
            "--max-candidates",
            "1",
        ],
    )

    assert result.exit_code == 0, result.output
    assert (out / "results.json").is_file()


@pytest.mark.parametrize("encoding", ["utf-8-sig", "utf-16", "utf-32"])
def test_adjust_reads_strategy_and_objective_json_with_bom(tmp_path, encoding):
    from typer.testing import CliRunner

    from qbalance import load_balanced_workload
    from qbalance.builtin_data import _make_tiny
    from qbalance.dataset import save_dataset

    dataset = save_dataset(tmp_path / "dataset", _make_tiny()[:1])
    strategy = tmp_path / "strategy.json"
    strategy.write_bytes('{"optimization_level": 3}'.encode(encoding))
    objective = tmp_path / "objective.json"
    objective.write_bytes('{"depth": 2.5}'.encode(encoding))
    out = tmp_path / "balanced"
    result = CliRunner().invoke(
        cli.app,
        [
            "adjust",
            str(dataset.root),
            "-b",
            "fake:generic:5",
            "-o",
            str(out),
            "--cache-root",
            str(tmp_path / "cache"),
            "--strategies",
            str(strategy),
            "--objective",
            str(objective),
        ],
    )

    assert result.exit_code == 0, result.exception
    workload = load_balanced_workload(out)
    assert workload.objective.weights == {"depth": 2.5}
    assert workload.selections["bell"].spec.optimization_level == 3


def test_cli_help_describes_every_command_and_option():
    """Regression: --help printed boilerplate docstrings.

    The command help was the generated docstring -- "Adjust cmd used by the
    qbalance workflow", an "Args:" list of ``typer.Option(...)`` reprs and
    "Returns: Computed value produced by this routine" -- and several options
    had no help at all.
    """
    import typer.main
    from typer.testing import CliRunner

    from qbalance.cli import app

    runner = CliRunner()
    # Recent Typer releases no longer build on click's classes, so the
    # command tree is inspected by attribute rather than by type.
    commands = typer.main.get_command(app).commands
    assert set(commands) == {
        "dataset",
        "adjust",
        "matrix",
        "report",
        "plugins",
        "compile",
    }
    for name, command in commands.items():
        output = runner.invoke(app, [name, "--help"], env={"COLUMNS": "200"}).output
        for boilerplate in ("used by the qbalance workflow", "typer.Option", "Args:"):
            assert boilerplate not in output, (name, boilerplate)
        for param in command.params:
            if getattr(param, "param_type_name", "") == "option":
                assert param.help, (name, param.name)
