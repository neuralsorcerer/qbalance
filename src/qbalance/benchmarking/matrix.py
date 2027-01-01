# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import json
import os
from contextlib import ExitStack, contextmanager, nullcontext, suppress
from copy import copy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Sequence

from qbalance.backends import resolve_backend
from qbalance.cutting.addon_cutting import (
    CuttingExperiment,
    evaluate_cutting_experiment,
    prepare_cutting_experiment,
)
from qbalance.dataset import (
    DATASET_INDEX,
    _directory_identity,
    _verify_directory_identity,
    check_dataset_output_file,
    load_dataset,
)
from qbalance.errors import error_message
from qbalance.execution.ensemble import run_ensemble
from qbalance.logging import get_logger
from qbalance.mitigation.zne import parity_expectation_value
from qbalance.strategies import StrategySpec, coerce_strategy_specs
from qbalance.transpile.pipeline import compile_ensemble
from qbalance.utils import (
    _directory_replacement_lock,
    _published_output_path,
    _resolve_output_directory,
    atomic_write_bytes,
    strict_json_value,
    validate_flag,
    validate_integral,
)

log = get_logger(__name__)


@dataclass
class TrialResult:
    """One row of a matrix run: a circuit on a backend under a strategy."""

    circuit: str
    backend: str
    strategy: Dict[str, Any]
    metrics: Dict[str, Any]


def run_matrix(
    dataset_dir: Path,
    backend_specs: Iterable[str],
    strategies: Iterable[StrategySpec | Mapping[str, Any]],
    out_json: Path,
    execute: bool = False,
    shots: int = 1024,
    seed: int = 0,
    profile: bool = False,
) -> Path:
    """Evaluate every backend, circuit and strategy combination into a JSON file.

    Each combination is compiled, a cutting strategy through its
    subexperiments, and with ``execute=True`` run and mitigated as its
    strategy asks.  A failing stage is recorded in that row
    (``compile_error``, ``cutting_error``, ``exec_error``, ``mthree_error``,
    ``zne_error``) instead of aborting the run.

    Args:
        dataset_dir: Directory containing the dataset index and circuit artifacts.
        backend_specs: Backend spec strings to evaluate on.
        strategies: Strategies to evaluate: ``StrategySpec`` objects or
            mappings of their fields, each evaluated even if repeated.
        out_json: Destination path for matrix JSON output; written atomically.
        execute (default: False): Whether to run compiled circuits and collect counts.
        shots (default: 1024): Shots per execution, split across an ensemble's
            instances.
        seed (default: 0): Base seed for reproducible simulator streams.
        profile (default: False): Whether pass-level transpiler profiling is enabled.

    Returns:
        The path to the published matrix. Return ``out_json`` when it still
        identifies the file, or the absolute path used for publication.

    Raises:
        ValueError: If ``shots`` is not a positive integer, ``seed`` not a
            non-negative integer, ``execute`` or ``profile`` not a boolean,
            ``backend_specs`` or ``strategies`` empty or a single item, a
            strategy invalid, ``out_json`` a directory or a file belonging to
            the source dataset, or the dataset invalid. Also raised if the
            dataset changes during loading or before publishing inside it.
        OSError: If the dataset cannot be read or the output path cannot be used.
        QBalanceError: If a backend spec cannot be resolved.
    """
    shots = validate_integral("shots", shots, positive=True)
    seed = validate_integral("seed", seed, non_negative=True)
    execute = validate_flag("execute", execute)
    profile = validate_flag("profile", profile)
    # Iterators and providers can change the working directory. Keep paths
    # and QASM's caller-directory include lookup anchored at entry.
    caller_dir = Path.cwd()
    dataset_path = Path(dataset_dir).absolute()
    source_root = None
    with suppress(OSError, RuntimeError):
        source_root = dataset_path.resolve(strict=True)
    source_identity = (
        _directory_identity(source_root, DATASET_INDEX)
        if source_root is not None
        else None
    )
    out_json = Path(out_json)
    output_path = out_json.absolute()
    if isinstance(backend_specs, (str, bytes)):
        raise ValueError("backend_specs must be a sequence of backend specs")
    try:
        backend_iterator = iter(backend_specs)
    except TypeError as exc:
        raise ValueError("backend_specs must be a sequence of backend specs") from exc
    backend_specs = list(backend_iterator)
    if not backend_specs:
        raise ValueError("backend_specs must contain at least one backend spec")
    if not all(isinstance(spec, str) for spec in backend_specs):
        # Rows and metadata record the spec strings, which name the backends.
        raise ValueError("backend_specs must be backend spec strings")
    # Kept in order and with repeats: every requested strategy gets its rows.
    strategies = coerce_strategy_specs(strategies, deduplicate=False)
    if output_path.is_dir():
        # Checked up front: the file is written only after every trial ran.
        raise ValueError(
            f"out_json {out_json} is a directory; pass the matrix JSON file path"
        )

    ds = load_dataset(source_root if source_root is not None else dataset_path)
    if source_root is None:
        source_root = Path(os.path.realpath(dataset_path))
    if source_identity is None:
        source_identity = ds._root_identity
    if source_identity is not None:
        _verify_directory_identity(
            source_root, DATASET_INDEX, source_identity, "Dataset"
        )
    if any(record.format == "qasm" for record in ds.records):
        ds._qasm_include_cwd = caller_dir
    sources = [ds]
    if source_root != dataset_path:
        # Protect the current alias as well as the directory being evaluated.
        requested = copy(ds)
        requested.root = dataset_path
        sources.append(requested)
    initial_output_parent = _resolve_output_directory(output_path.parent)
    for source in sources:
        check_dataset_output_file(source, initial_output_parent / output_path.name)
    initially_in_source = _inside_source(initial_output_parent, source_root)
    circuits = ds.load_circuits()
    n_records = len(ds.records)
    n_circuits = len(circuits)
    if n_circuits != n_records:
        raise ValueError(
            "Dataset records/circuits length mismatch: "
            f"{n_records} records but {n_circuits} loaded circuits."
        )

    # Resolve the entire matrix before compiling or submitting any trial.
    # A bad spec late in the list can otherwise waste earlier hardware runs.
    backend_entries = [(spec, resolve_backend(spec)) for spec in backend_specs]
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Strategy serialization is pure; compute once and reuse in inner loops.
    strategy_entries = tuple(
        (
            spec,
            spec.model_dump(),
            (
                tuple(getattr(spec, "zne_factors", ()))
                if getattr(spec, "zne", False)
                else ()
            ),
        )
        for spec in strategies
    )

    results: List[TrialResult] = []
    for bspec, backend in backend_entries:
        for qc, rec in zip(circuits, ds.records):
            for spec, serialized_spec, zne_factors in strategy_entries:
                m = _evaluate_trial(
                    qc,
                    backend,
                    spec,
                    zne_factors=zne_factors,
                    execute=execute,
                    shots=shots,
                    seed=seed,
                    profile=profile,
                )
                results.append(
                    TrialResult(
                        circuit=rec.name,
                        backend=bspec,
                        strategy=serialized_spec,
                        metrics=m,
                    )
                )

    payload = {
        "version": 1,
        "metadata": {
            "dataset_dir": str(Path(dataset_dir)),
            "backends": list(backend_specs),
            "execute": bool(execute),
            "shots": int(shots),
            "seed": int(seed),
            "profile": bool(profile),
        },
        "results": [asdict(r) for r in results],
    }
    # Read back by `qbalance report`, and written at the end of a run that
    # may have taken hours; a truncated file fails the next step outright.
    # Non-finite numbers are written as null, keeping the file strict JSON.
    output = json.dumps(strict_json_value(payload), indent=2, allow_nan=False).encode(
        "utf-8"
    )
    output_parent = _resolve_output_directory(output_path.parent)
    in_source = initially_in_source or _inside_source(output_parent, source_root)
    if not in_source:
        # A replacement may redirect the dataset path to the output directory.
        current_root = Path(os.path.realpath(dataset_path))
        in_source = current_root != source_root and _inside_source(
            output_parent, current_root
        )
    # Use the resolved parent for both validation and the atomic write.
    destination = output_parent / output_path.name
    publication = _matrix_source_write_lock(source_root) if in_source else nullcontext()
    with publication:
        # The source may have acquired an artifact at the output path during
        # the run. Hold its publication lock when writing into that directory.
        for source in sources:
            check_dataset_output_file(source, destination)
        if in_source and source_identity is not None:
            _verify_directory_identity(
                dataset_path, DATASET_INDEX, source_identity, "Dataset"
            )
        atomic_write_bytes(destination, output)
    return _published_output_path(out_json, destination)


def _inside_source(parent: Path, source: Path) -> bool:
    if parent.is_relative_to(source):
        return True
    # The filesystem can expose one directory under several spellings.
    for ancestor in (parent, *parent.parents):
        with suppress(FileNotFoundError):
            if ancestor.samefile(source):
                return True
    return False


@contextmanager
def _matrix_source_write_lock(source: Path) -> Iterator[None]:
    """Coordinate with dataset replacements while allowing a read-only parent."""
    with ExitStack() as stack:
        try:
            stack.enter_context(_directory_replacement_lock(source))
        except PermissionError:
            if os.name != "posix":
                raise
            # Dataset replacement writers also acquire this flock. It only
            # needs a readable parent, which need not permit lockfile creation.
            from fcntl import LOCK_EX, LOCK_UN, flock

            fd = os.open(source.parent, os.O_RDONLY | os.O_DIRECTORY)
            stack.callback(os.close, fd)
            flock(fd, LOCK_EX)
            try:
                yield
            finally:
                with suppress(OSError):
                    flock(fd, LOCK_UN)
        else:
            yield


def _evaluate_trial(
    qc: Any,
    backend: Any,
    spec: StrategySpec,
    *,
    zne_factors: Sequence[float],
    execute: bool,
    shots: int,
    seed: int,
    profile: bool,
) -> Dict[str, Any]:
    """Compile (and optionally execute) one circuit under one strategy."""
    max_subcircuit_qubits = getattr(spec, "max_subcircuit_qubits", None)
    if getattr(spec, "cutting", False) and max_subcircuit_qubits:
        try:
            experiment = prepare_cutting_experiment(qc, max_subcircuit_qubits)
        except Exception as e:
            return {"cutting_error": error_message(e)}
        if experiment is not None:
            return _evaluate_cut_trial(
                experiment,
                backend,
                spec,
                execute=execute,
                shots=shots,
                seed=seed,
                profile=profile,
            )

    try:
        instances, m = compile_ensemble(qc, backend=backend, spec=spec, profile=profile)
    except Exception as e:
        # One strategy the backend cannot compile (a circuit wider than the
        # device, say) must not abort the whole matrix.
        return {"compile_error": error_message(e)}
    if getattr(spec, "cutting", False):
        # The circuit already fits the subcircuit width, so it runs uncut.
        m["cut_count"] = 0
    if not execute:
        return m
    try:
        run = run_ensemble(
            backend,
            instances,
            m,
            shots=shots,
            seed=seed,
            mthree=getattr(spec, "mthree", False),
            zne_factors=zne_factors,
            zne_degree=getattr(spec, "zne_degree", 1),
        )
    except Exception as e:
        m["exec_error"] = error_message(e)
        return m
    m["counts"] = run.counts
    m["shots"] = int(sum(run.counts.values()))
    if run.parity_error is not None:
        m["parity_error"] = run.parity_error
        m["raw_parity_expval"] = None
    else:
        if run.parity_clbits is not None:
            m["parity_clbits"] = list(run.parity_clbits)
        try:
            m["raw_parity_expval"] = parity_expectation_value(
                run.counts, clbits=run.parity_clbits
            )
        except (TypeError, ValueError, OverflowError) as e:
            m["exec_error"] = error_message(e)
            return m

    # A failed mitigation keeps the unmitigated counts and is reported as
    # mthree_error or zne_error, not as a failed execution.
    if run.zne_realized_factors is not None:
        m["zne_realized_factors"] = run.zne_realized_factors
    mitigations = (
        ("mthree", "mitigated", run.mthree_probs, run.mthree_error),
        ("zne", "zne", run.zne_probs, run.zne_error),
    )
    for method, prefix, probabilities, error in mitigations:
        error_key = f"{method}_error"
        if error is not None:
            m[error_key] = error
        elif probabilities is not None:
            try:
                parity = (
                    parity_expectation_value(probabilities, clbits=run.parity_clbits)
                    if run.parity_error is None
                    else None
                )
            except (TypeError, ValueError, OverflowError) as e:
                m[error_key] = error_message(e)
            else:
                m[f"{method}_probs"] = probabilities
                m[f"{prefix}_parity_expval"] = parity
    return m


def _evaluate_cut_trial(
    experiment: CuttingExperiment,
    backend: Any,
    spec: StrategySpec,
    *,
    execute: bool,
    shots: int,
    seed: int,
    profile: bool,
) -> Dict[str, Any]:
    """Compile every subexperiment of a cut circuit and optionally run them."""
    return evaluate_cutting_experiment(
        experiment,
        backend,
        lambda sub: compile_ensemble(sub, backend=backend, spec=spec, profile=profile),
        execute=execute,
        shots=shots,
        seed=seed,
    )
