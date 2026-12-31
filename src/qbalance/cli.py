# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import errno
import json
import sys
from copy import copy
from os.path import realpath
from pathlib import Path
from typing import Any, BinaryIO, Dict, Iterable, List, Optional

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table
from rich.text import Text

from qbalance.benchmarking.matrix import run_matrix
from qbalance.builtin_data import _make_tiny
from qbalance.cache import cache_dir
from qbalance.dataset import (
    CircuitDataset,
    _artifact_name_key,
    _build_unique_artifact,
    _is_portable_artifact_name,
    _sanitize_artifact_stem,
    _save_dataset,
    check_dataset_output_directory,
    load_dataset,
)
from qbalance.errors import QBalanceError
from qbalance.objectives import load_objective
from qbalance.plugins import list_plugins
from qbalance.reports.common import (
    _load_matrix_snapshot,
    check_report_output,
    matrix_results,
    write_report_pair,
)
from qbalance.reports.html import _render_html_content
from qbalance.reports.markdown import _render_markdown_content, render_markdown
from qbalance.strategies import StrategySpec, _load_strategy_specs, load_strategy_specs
from qbalance.utils import (
    _grant_directory_owner_access,
    _published_output_path,
    _resolve_output_directory,
    linked_path_targets,
    replacing_directory,
    strict_json_value,
)
from qbalance.workflow.workload import Workload


def _path_option_or_none(value: Any) -> Optional[Path]:
    """Return a path option, ignoring Typer defaults in direct calls."""
    return Path(value) if isinstance(value, (str, Path)) else None


def _int_option_or_none(value: Any) -> Optional[int]:
    """Return an integer option value, ignoring Typer defaults in direct calls."""
    return value if isinstance(value, int) and not isinstance(value, bool) else None


# Help text is Rich markup (hence the escaped brackets in install hints).
# Typer's default markup mode has changed between releases, so pin it.
app = typer.Typer(
    add_completion=False,
    help="qbalance: balance quantum compilation, suppression, and mitigation "
    "strategy choices over a dataset of circuits.",
    rich_markup_mode="rich",
)
# Keep literal paths and diagnostic values suitable for copying.
console = Console(emoji=False)
err_console = Console(stderr=True, emoji=False)

# Errors that describe bad input or an unusable environment: a missing or
# existing path, an unknown backend, an invalid option or strategy, a
# candidate set with nothing feasible.  ``main`` reports them in one line; any
# other exception is a bug and keeps its traceback.
_USER_ERRORS = (QBalanceError, ValueError, OSError)


def _check_output_dir(
    out: Path, overwrite: bool, source: Optional[Path] = None
) -> bool:
    """Reject an unusable output directory and return whether it exists.

    ``adjust`` would otherwise run the whole search and only then find, while
    saving, that ``out`` already exists or would delete its own dataset.

    Raises:
        BadParameter: If ``out`` exists without ``--overwrite``, is not a
            directory, has a non-directory ancestor, or contains ``source``.
    """
    out = Path(out)
    # is_symlink() catches a dangling link, which exists() reports as absent.
    if not (out.exists() or out.is_symlink()):
        for parent in out.parents:
            if parent.is_dir():
                break
            if parent.exists() or parent.is_symlink():
                raise typer.BadParameter(
                    f"Output parent {parent} is not a directory",
                    param_hint="--out",
                )
        return False
    if not overwrite:
        raise typer.BadParameter(f"{out} exists (use --overwrite)")
    if not out.is_dir():
        raise typer.BadParameter(f"{out} exists and is not a directory")
    if source is not None:
        # Let the dataset loader report unusable input paths. Path.resolve()
        # raises RuntimeError for a symlink loop on Python 3.12.
        source_root = Path(realpath(source))
        out_resolved = Path(realpath(out))
        if source_root == out_resolved or out_resolved in source_root.parents:
            raise typer.BadParameter(
                f"{out} contains the source dataset; choose a different --out"
            )
    return True


def _check_dataset_overwrite(
    dataset: CircuitDataset, out: Path, *, published_files: Iterable[Path] = ()
) -> None:
    """Report a dataset-file conflict as an invalid CLI output path."""
    try:
        check_dataset_output_directory(dataset, out, published_files=published_files)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--out") from exc


def _cache_path_overlaps_output(
    cache_paths: list[Path], out: Path, *, replaces_existing: bool
) -> bool:
    """Check where the cache lives and which directories its access uses."""
    if any(path.is_relative_to(out) for path in cache_paths):
        return True
    if not replaces_existing:
        return False
    # Compare each existing ancestor's identity. Resolving a link's full
    # target can skip an intermediate directory, and Windows readlink results
    # may use an extended path prefix that differs from the --out spelling.
    ancestors = {ancestor for path in cache_paths for ancestor in (path, *path.parents)}
    for ancestor in ancestors:
        try:
            if ancestor.samefile(out):
                return True
        except OSError:
            # Some cache directories do not exist yet or are inaccessible.
            continue
    return False


def _open_compiled_artifact(
    directory: Path, stem: str, used_outputs: set[str]
) -> tuple[str, BinaryIO]:
    """Create a portable, unique artifact, shortening the stem when needed."""
    if not _is_portable_artifact_name(f"{stem}.qpy"):
        stem = _sanitize_artifact_stem(stem, fallback="circuit")
    while True:
        name = _build_unique_artifact(stem, used_outputs)
        try:
            handle = (directory / name).open("xb")
        except FileExistsError:
            used_outputs.add(_artifact_name_key(name))
            continue
        except OSError as exc:
            winerror = getattr(exc, "winerror", None)
            # The Windows CRT can report EINVAL instead of the Win32 length
            # error. Only retry invalid-name errors for an oversized component.
            windows_long_component = (
                sys.platform == "win32"
                and (exc.errno == errno.EINVAL or winerror == 123)
                and len(name.encode("utf-16-le", "surrogatepass")) > 2 * 255
            )
            if (
                exc.errno != errno.ENAMETOOLONG
                and winerror != 206
                and not windows_long_component
            ):
                raise
            shortened = _sanitize_artifact_stem(stem, fallback="circuit")
            if shortened == stem:
                raise
            stem = shortened
            continue
        used_outputs.add(_artifact_name_key(name))
        return name, handle


def main() -> None:
    """Console entry point: run the CLI, reporting user errors without a traceback.

    Raises:
        SystemExit: With status 1 after reporting a user error, or with the
            status the command itself exits with.
    """
    try:
        app()
    except _USER_ERRORS as e:
        # soft_wrap keeps paths in the message intact instead of breaking
        # them; highlight=False leaves the message itself uncoloured.
        message = " ".join(line.strip() for line in str(e).splitlines())
        err_console.print(
            f"[red]Error:[/red] {escape(message)}", soft_wrap=True, highlight=False
        )
        raise SystemExit(1) from None


@app.command("dataset")
def dataset_cmd(
    kind: str = typer.Argument(
        ...,
        help="Dataset action; only 'examples' (the built-in bell, ghz3 and qft4 "
        "circuits) is supported",
    ),
    out: Path = typer.Option(..., "--out", "-o", help="Output dataset directory"),
    overwrite: bool = typer.Option(
        False, "--overwrite", help="Replace an existing output directory"
    ),
):
    """Write the built-in example circuits as a dataset."""
    if kind != "examples":
        raise typer.BadParameter("Only 'examples' is supported right now")
    _check_output_dir(out, overwrite)
    circuits = _make_tiny()
    ds = _save_dataset(out, circuits, overwrite=overwrite, require_directory=True)
    console.print(
        f"[green]Wrote dataset[/green] {escape(str(ds.root))} "
        f"with {len(ds)} circuits"
    )


@app.command("adjust")
def adjust_cmd(
    dataset_dir: Path = typer.Argument(..., help="Dataset directory"),
    backend: str = typer.Option(
        ..., "--backend", "-b", help="Backend spec, e.g. fake:generic:5"
    ),
    out: Path = typer.Option(
        ..., "--out", "-o", help="Output directory for the balanced workload"
    ),
    search: str = typer.Option("grid", "--search", help="Search mode: grid or bandit"),
    pareto: bool = typer.Option(
        False,
        "--pareto",
        help="Select from the Pareto front before the objective tie-break",
    ),
    max_candidates: int = typer.Option(
        24,
        "--max-candidates",
        help="Number of generated candidates when --strategies is not given",
    ),
    max_evaluations: Optional[int] = typer.Option(
        None,
        "--max-evaluations",
        help="Evaluate at most this many candidates per circuit (default: all)",
    ),
    warmup: Optional[int] = typer.Option(
        None,
        "--warmup",
        help="Randomly ordered candidates bandit search evaluates before its "
        "surrogate proposes (default: 6)",
    ),
    strategies_json: Optional[Path] = typer.Option(
        None,
        "--strategies",
        help="Strategy JSON file, the complete candidate set: one strategy, a "
        "list, a strategies object, or a saved results or matrix file",
    ),
    objective_json: Optional[Path] = typer.Option(
        None,
        "--objective",
        help="Objective-weight JSON file: a metric-to-weight mapping, "
        '{"weights": ...}, or a saved results file',
    ),
    execute: bool = typer.Option(
        False,
        "--execute",
        help="Execute circuits (needs runnable backend or qbalance\\[aer])",
    ),
    shots: int = typer.Option(1024, "--shots", help="Execution shots per circuit"),
    profile: bool = typer.Option(
        False, "--profile", help="Record pass-level transpiler profiles"
    ),
    cache_root: Optional[Path] = typer.Option(
        None,
        "--cache-root",
        help="Compiled-circuit cache directory outside --out "
        "(defaults to the platform cache)",
    ),
    seed: int = typer.Option(
        0,
        "--seed",
        help="Seed for the candidate shuffle, bandit search, and execution",
    ),
    no_regression: bool = typer.Option(
        False,
        "--no-regression",
        help="Never select a candidate that scores worse than the baseline: fall "
        "back to the best one that does not, else to the baseline strategy",
    ),
    overwrite: bool = typer.Option(
        False, "--overwrite", help="Replace an existing output directory"
    ),
):
    """Select one strategy per circuit of a dataset for a target backend.

    Every circuit is compiled with a baseline strategy and with each
    candidate, scored with the objective, and the best feasible candidate is
    kept.  The copied dataset, results.json, and summary.txt are written to
    --out.
    """
    out = Path(out).absolute()
    replaces_existing = _check_output_dir(out, overwrite, source=dataset_dir)
    cache_root = _path_option_or_none(cache_root)
    if cache_root is not None:
        cache_root = cache_root.absolute()
    cache_paths: list[Path] = []

    def check_cache(destination: Path) -> None:
        # Keep both the original and current cache locations. A backend or
        # another process can redirect either path during adjustment or staging.
        try:
            compile_cache = cache_dir(cache_root).absolute()
            cache_paths.extend((compile_cache, Path(realpath(compile_cache))))
            cache_paths.extend(linked_path_targets(compile_cache, set()))
        except (OSError, RuntimeError):
            # The workload can compile when the platform cache is unavailable.
            pass
        if _cache_path_overlaps_output(
            cache_paths,
            Path(realpath(destination)),
            replaces_existing=destination.is_dir(),
        ):
            raise typer.BadParameter(
                "The compile cache would be inside --out or reached through a link "
                "inside it. Choose a --cache-root outside the output directory.",
                param_hint="--cache-root",
            )

    check_cache(out)
    strategy_path = _path_option_or_none(strategies_json)
    objective_path = _path_option_or_none(objective_json)
    # Forward --warmup only when given, so adjust() keeps owning the default.
    warmup_value = _int_option_or_none(warmup)
    search_options: Dict[str, Any] = (
        {} if warmup_value is None else {"warmup": warmup_value}
    )
    workload = Workload.from_path(dataset_dir)
    if replaces_existing:
        _check_dataset_overwrite(workload.dataset, out)
    bw = workload.set_target(backend).adjust(
        objective=load_objective(objective_path) if objective_path else None,
        search=search,
        pareto=pareto,
        max_candidates=max_candidates,
        strategies=load_strategy_specs(strategy_path) if strategy_path else None,
        execute=execute,
        shots=shots,
        profile=profile,
        cache_root=cache_root,
        seed=seed,
        allow_regression=not no_regression,
        max_evaluations=_int_option_or_none(max_evaluations),
        **search_options,
    )
    bw.save(out, overwrite=overwrite, _check_destination=check_cache)
    console.print("[green]Done[/green]")
    console.print(bw.summary(), markup=False)


@app.command("matrix")
def matrix_cmd(
    dataset_dir: Path = typer.Argument(..., help="Dataset directory"),
    backend: List[str] = typer.Option(
        ..., "--backend", "-b", help="Backend spec; repeat for several backends"
    ),
    out: Path = typer.Option(..., "--out", "-o", help="Output matrix JSON path"),
    strategies_json: Optional[Path] = typer.Option(
        None,
        "--strategies",
        help="Strategy JSON file (default: five built-in strategies)",
    ),
    execute: bool = typer.Option(
        False,
        "--execute",
        help="Execute circuits and record counts and mitigation results "
        "(needs runnable backend or qbalance\\[aer])",
    ),
    shots: int = typer.Option(1024, "--shots", help="Execution shots per circuit"),
    profile: bool = typer.Option(
        False, "--profile", help="Record pass-level transpiler profiles"
    ),
    seed: int = typer.Option(
        0, "--seed", help="Base seed for reproducible simulator streams"
    ),
):
    """Evaluate every circuit under a fixed strategy list on each backend.

    Writes one result row per backend, circuit, and strategy to the matrix
    JSON, which 'qbalance report' renders.
    """
    strategy_path = _path_option_or_none(strategies_json)
    strategies = (
        _load_strategy_specs(strategy_path, keep_explicit_repeats=True)
        if strategy_path
        else [
            StrategySpec(optimization_level=1, routing_method="sabre"),
            StrategySpec(
                optimization_level=2,
                routing_method="sabre",
                layout_method="qbalance_noise_aware",
            ),
            StrategySpec(
                optimization_level=2,
                routing_method="sabre",
                pauli_twirling=True,
                num_twirls=8,
            ),
            StrategySpec(
                optimization_level=2,
                routing_method="sabre",
                dynamical_decoupling=True,
                dd_sequence="XY4",
            ),
            # Several flip patterns: one fixed pattern does not average readout
            # error, it only relabels which outcomes suffer the larger error.
            StrategySpec(
                optimization_level=2,
                routing_method="sabre",
                measurement_twirling=True,
                num_twirls=8,
            ),
        ]
    )
    p = run_matrix(
        dataset_dir,
        backend_specs=backend,
        strategies=strategies,
        out_json=out,
        execute=execute,
        shots=shots,
        seed=seed,
        profile=profile,
    )
    console.print(f"[green]Wrote[/green] {escape(str(p))}")


@app.command("report")
def report_cmd(
    matrix_json: Path = typer.Argument(
        ..., help="Matrix JSON file written by 'qbalance matrix'"
    ),
    out: Path = typer.Option(
        ..., "--out", "-o", readable=False, help="Report output directory"
    ),
    html: bool = typer.Option(
        False, "--html", help="Also emit HTML (requires qbalance\\[report])"
    ),
):
    """Render a matrix JSON file as report.md (and report.html with --html)."""
    matrix_json = Path(matrix_json).absolute()
    requested = Path(out)
    out = _resolve_output_directory(requested)
    check_report_output(matrix_json, out / "report.md")
    if html:
        check_report_output(matrix_json, out / "report.html")
        # Both reports describe the same matrix even if another process
        # replaces it while we render. Prepare both before publishing either.
        data, source_stat = _load_matrix_snapshot(matrix_json)
        results = matrix_results(data)
        matrix_name = matrix_json.name
        paths = write_report_pair(
            matrix_json,
            out,
            _render_markdown_content(results, matrix_name),
            _render_html_content(results, matrix_name),
            source_stat=source_stat,
        )
    else:
        paths = [render_markdown(matrix_json, out)]
    for path in paths:
        path = _published_output_path(requested / path.name, path)
        console.print(f"[green]Wrote[/green] {escape(str(path))}")


@app.command("plugins")
def plugins_cmd(
    sub: str = typer.Argument(..., help="Plugins action; only 'list' is supported"),
):
    """List the registered qbalance entry-point plugins."""
    if sub != "list":
        raise typer.BadParameter("Only 'list' supported")
    plugins = list_plugins()
    table = Table(title="qbalance plugins")
    table.add_column("Group")
    table.add_column("Entries")
    for group, entries in plugins.items():
        table.add_row(group, Text(", ".join(entries) if entries else "-"))
    console.print(table)


@app.command("compile")
def compile_cmd(
    dataset_dir: Path = typer.Argument(..., help="Dataset directory"),
    backend: str = typer.Option(..., "--backend", "-b", help="Backend spec"),
    out: Path = typer.Option(..., "--out", "-o", help="Output directory"),
    optimization_level: int = typer.Option(
        1, "--optimization-level", help="Qiskit optimization level, 0-3"
    ),
    routing_method: Optional[str] = typer.Option(
        "sabre", "--routing-method", help="Routing method"
    ),
    layout_method: Optional[str] = typer.Option(
        None,
        "--layout-method",
        help="Layout method, e.g. sabre or qbalance_noise_aware (default: "
        "Qiskit's choice)",
    ),
    pauli_twirling: bool = typer.Option(
        False, "--pauli-twirling", help="Twirl the compiled two-qubit gates"
    ),
    num_twirls: int = typer.Option(1, "--num-twirls", help="Number of twirl instances"),
    dynamical_decoupling: bool = typer.Option(
        False, "--dd", help="Pad idle windows with dynamical decoupling"
    ),
    measurement_twirling: bool = typer.Option(
        False, "--meas-twirl", help="Twirl the terminal measurements"
    ),
    overwrite: bool = typer.Option(
        False, "--overwrite", help="Replace a previous output directory"
    ),
):
    """Compile every circuit of a dataset with one strategy given as flags.

    Writes each circuit's compiled instances (every twirl instance) under
    --out/compiled and their compile metrics to --out/meta.json.
    """
    spec = StrategySpec(
        optimization_level=optimization_level,
        routing_method=routing_method,
        layout_method=layout_method,
        pauli_twirling=pauli_twirling,
        num_twirls=num_twirls,
        dynamical_decoupling=dynamical_decoupling,
        measurement_twirling=measurement_twirling,
    )
    from qiskit.exceptions import QiskitError

    from qbalance._qpy import dump_qpy
    from qbalance.backends import resolve_backend
    from qbalance.transpile.pipeline import compile_ensemble

    # --overwrite replaces a previous output directory only: never a file,
    # and never a directory holding the dataset being compiled.
    out = Path(out).absolute()
    replaces_existing = _check_output_dir(out, overwrite, source=dataset_dir)
    try:
        from qiskit import qpy
    except ImportError as exc:
        raise QBalanceError(
            "Qiskit QPY is required to write compiled circuits"
        ) from exc
    ds = load_dataset(dataset_dir)
    if any(record.format == "qasm" for record in ds.records):
        # The publication check must protect the includes used to load the
        # circuits, even if the backend plugin changes the current directory.
        ds._qasm_include_cwd = Path.cwd()
    if replaces_existing:
        _check_dataset_overwrite(ds, out)
    source_root = Path(realpath(ds.root))
    circuits = ds.load_circuits()
    b = resolve_backend(backend)
    meta: Dict[str, Any] = {
        "backend": backend,
        "strategy": spec.model_dump(),
        "circuits": {},
        # Record name -> compiled file, which the stem de-duplication below
        # makes impossible to infer from the names alone.
        "artifacts": {},
    }
    # Artifacts can share a stem across formats, case, or Unicode spellings.
    used_outputs: set[str] = set()

    def check_publication(destination: Path) -> None:
        artifacts = [Path(name) for name in meta["artifacts"].values()]
        published_files = [Path("meta.json"), *artifacts]
        _check_dataset_overwrite(ds, destination, published_files=published_files)
        if source_root != ds.root:
            # A backend can move the source alias after its circuits are loaded.
            evaluated = copy(ds)
            evaluated.root = source_root
            _check_dataset_overwrite(
                evaluated, destination, published_files=published_files
            )

    # Written beside --out and swapped in at the end, so a circuit that fails
    # to compile leaves a previous output intact rather than deleted.
    with replacing_directory(
        out,
        overwrite=overwrite,
        require_directory=True,
        check_destination=check_publication,
    ) as staging:
        compiled_dir = staging / "compiled"
        compiled_dir.mkdir()
        compiled_dir_mode = _grant_directory_owner_access(compiled_dir)
        for qc, rec in zip(circuits, ds.records):
            # A twirled strategy only suppresses noise averaged over its random
            # instances, so every instance is written (in one QPY file, in the
            # order of the per-instance measurement_flip_maps).
            try:
                instances, m = compile_ensemble(qc, backend=b, spec=spec, profile=False)
            except QiskitError as e:
                # Qiskit rejecting the input -- a circuit wider than the device,
                # an unknown layout or routing method -- is a user error, as
                # adjust and matrix treat it; name the circuit it concerns.
                reason = getattr(e, "message", None) or str(e)
                raise QBalanceError(
                    f"Circuit {rec.name!r} could not be compiled for {backend}: "
                    f"{reason}"
                ) from e
            meta["circuits"][rec.name] = m
            output_name, handle = _open_compiled_artifact(
                compiled_dir, Path(rec.artifact).stem, used_outputs
            )
            with handle:
                dump_qpy(qpy, instances, handle, preserve_top_level_schedule=True)
            meta["artifacts"][rec.name] = f"compiled/{output_name}"
        (staging / "meta.json").write_text(
            json.dumps(strict_json_value(meta), indent=2, allow_nan=False),
            encoding="utf-8",
        )
        if compiled_dir_mode is not None:
            compiled_dir.chmod(compiled_dir_mode, follow_symlinks=False)
    published = _published_output_path(out, staging.parent / out.name)
    console.print(f"[green]Wrote[/green] {escape(str(published))}")


if __name__ == "__main__":
    main()
