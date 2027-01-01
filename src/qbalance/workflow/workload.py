# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import shutil
import stat
import tempfile
import zipfile
from contextlib import suppress
from dataclasses import dataclass, field, replace
from decimal import localcontext
from fractions import Fraction
from importlib.metadata import Distribution, entry_points
from itertools import groupby
from numbers import Integral, Number
from operator import itemgetter
from pathlib import Path
from statistics import mean
from sys import float_info
from typing import (
    Any,
    Callable,
    Collection,
    Dict,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    TypeVar,
    cast,
)
from unicodedata import normalize
from uuid import NAMESPACE_OID, uuid5

import numpy as np

from qbalance._decimal_values import _format_mean
from qbalance._qpy import dump_qpy
from qbalance._qpy_cache_safety import _preserves_operation_class, cache_safe_circuit
from qbalance.backends import resolve_backend
from qbalance.cache import (
    fingerprint_circuit,
    get_entry,
    load_compiled_ensemble,
    save_compiled,
)
from qbalance.cutting.addon_cutting import (
    CuttingExperiment,
    evaluate_cutting_experiment,
    prepare_cutting_experiment,
)
from qbalance.dataset import (
    DATASET_INDEX,
    CircuitDataset,
)
from qbalance.dataset import CircuitRecord as DatasetCircuitRecord
from qbalance.dataset import (
    _build_unique_artifact,
    _directory_identity,
    _EvaluatedArtifact,
    _has_custom_qasm_includes,
    _index_digest,
    _index_payload,
    _load_dataset,
    _load_qasm_snapshot,
    _sanitize_artifact_stem,
    _unique_export_records,
    _verify_directory_identity,
    check_dataset_output_directory,
    check_dataset_output_file,
    load_dataset,
)
from qbalance.diagnostics.distribution import (
    _exact_value,
    _is_nonzero_number,
    cvm_1d,
    emd_1d,
    ks_1d,
)
from qbalance.errors import QBalanceError, error_message
from qbalance.execution.ensemble import instance_flip_maps, run_ensemble
from qbalance.logging import get_logger
from qbalance.mitigation.zne import parity_expectation_value
from qbalance.objectives import Objective, _custom_term_totals, default_objective
from qbalance.search import BanditSearcher, default_candidate_strategies, pareto_front
from qbalance.strategies import Strategy, StrategySpec, coerce_strategy_specs
from qbalance.transpile.noise_aware_layout import _physical_qubit_count
from qbalance.transpile.pipeline import (
    _backend_basis_gates,
    _twirl_instance_count,
    compile_ensemble,
)
from qbalance.transpile.suppression import (
    _backend_instruction_durations,
    restore_measurement_flip_maps,
)
from qbalance.utils import (
    _HARD_LINK_UNAVAILABLE,
    _grant_directory_owner_access,
    _has_numpy_mask,
    _is_measurement,
    _published_output_path,
    _resolve_output_directory,
    _try_posix_rename_noreplace,
    _unique_json_object,
    backend_display_name,
    dump_json,
    finite_float_or_none,
    load_json,
    replacing_directory,
    stable_hash_bytes,
    stable_hash_str,
    strict_json_value,
    validate_flag,
    validate_integral,
)

log = get_logger(__name__)

CircuitRecord = DatasetCircuitRecord


@dataclass(frozen=True)
class _ObjectiveReplay:
    objective: Objective
    inputs_digest: str
    diagnostics: Dict[str, Dict[str, Any]]
    rankings: Dict[str, List[Dict[str, Any]]]
    mean_delta: float | None


@dataclass
class BalancedWorkload:
    """The strategy selected for every circuit of a workload, with its evidence.

    Returned by :meth:`Workload.adjust` and by :func:`load_balanced_workload`.

    Args:
        dataset: The circuits.
        backend_spec: The backend spec they were adjusted for.
        selections: Circuit name to the selected strategy and its metrics.
        baseline_metrics: Circuit name to the baseline strategy's metrics.
        objective: The objective the selection minimized.
        evaluation_history: Circuit name to every evaluated candidate, in
            evaluation order.
    """

    dataset: CircuitDataset
    backend_spec: str
    selections: Dict[str, Strategy]  # circuit_name -> Strategy
    baseline_metrics: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    objective: Objective = field(default_factory=default_objective)
    evaluation_history: Dict[str, List[Strategy]] = field(default_factory=dict)
    _evaluated_artifacts: dict[str, _EvaluatedArtifact] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _evaluated_records: dict[str, DatasetCircuitRecord] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _objective_replay: _ObjectiveReplay | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def summary(self) -> str:
        """Return a plain-text comparison of the baseline and the selection.

        It lists the backend, the number of circuits, the candidate evaluations,
        the mean ``depth``, ``two_qubit_ops``, ``estimated_error`` and
        ``compile_time_s`` of baseline and selection (over finite values; NaN
        when there are none), the EMD, CvM and KS distances between their
        ``depth`` and ``two_qubit_ops`` distributions, and the mean objective
        delta with how many circuits strictly improved or stayed unchanged.
        """
        keys = ["depth", "two_qubit_ops", "estimated_error", "compile_time_s"]
        lines = []
        lines.append("qbalance summary")
        lines.append(f"  backend: {self.backend_spec}")
        lines.append(f"  circuits: {len(self.selections)}")
        if self.evaluation_history:
            counts = [len(v) for v in self.evaluation_history.values()]
            if counts:
                lines.append(
                    "  candidate evaluations: "
                    f"total={sum(counts)} mean_per_circuit={float(np.mean(counts)):.4g}"
                )

        def format_mean(ms: List[Dict[str, Any]], key: str) -> str:
            """Average exact metrics before rounding for display."""
            values = [
                Fraction(value)
                for m in ms
                if (value := _finite_comparison_value(m.get(key))) is not None
            ]
            return _format_mean(mean(values) if values else None)

        sel_ms = [s.metrics for s in self.selections.values()]
        base_ms = [self.baseline_metrics.get(n, {}) for n in self.selections.keys()]

        lines.append("  mean metrics (baseline -> balanced):")
        for k in keys:
            lines.append(
                f"    {k}: {format_mean(base_ms, k)} -> {format_mean(sel_ms, k)}"
            )

        # Distribution diagnostics inspired by balance's EMD/CVMD/KS additions
        for k in ["depth", "two_qubit_ops"]:
            x1 = _finite_samples(base_ms, k)
            x2 = _finite_samples(sel_ms, k)
            if not x1 or not x2:
                # A workload with no selections (an empty dataset, or an empty
                # split) has nothing to compare; the distance helpers reject
                # empty samples, and reporting must not fail on an empty run.
                lines.append(f"  dist[{k}]: n/a (no comparable samples)")
                continue
            distances = _distribution_distances(x1, x2)
            lines.append(
                f"  dist[{k}]: EMD={distances['emd']:.4g}  "
                f"CVM={distances['cvm']:.4g}  KS={distances['ks']:.4g}"
            )

        diagnostics = self.selection_diagnostics()
        comparable = [
            item
            for item in diagnostics.values()
            if item["objective_improved"] is not None
        ]
        if comparable:
            replay = self._current_objective_replay()
            average = (
                replay.mean_delta
                if replay is not None
                else self._mean_objective_delta(diagnostics)
            )
            mean_text = f"{average:.4g}" if average is not None else "n/a"
            # A comparable null delta is an out-of-range change with a known
            # direction. Keep it in the counts alongside ordinary deltas.
            improved = sum(
                item["objective_improved"] is True and item["objective_delta"] != 0.0
                for item in comparable
            )
            unchanged = sum(item["objective_delta"] == 0.0 for item in comparable)
            lines.append(
                "  objective deltas: "
                f"mean={mean_text} "
                f"improved={improved}/{len(comparable)} "
                f"unchanged={unchanged}/{len(comparable)}"
            )
        return "\n".join(lines)

    def _mean_objective_delta(
        self, diagnostics: Mapping[str, Mapping[str, Any]]
    ) -> float | None:
        """Accumulate original contributions before rounding the mean change."""
        deltas = [
            _shared_term_delta(
                self.objective,
                self.baseline_metrics[name],
                self.selections[name].metrics,
                item["comparable_objective_terms"],
            )
            for name, item in diagnostics.items()
            if item["objective_improved"] is not None
        ]
        return (
            _reportable_delta(sum(deltas, Fraction()) / len(deltas)) if deltas else None
        )

    def selection_diagnostics(self) -> Dict[str, Dict[str, Any]]:
        """Return per-circuit baseline-vs-selected diagnostic deltas.

        The adjustment workflow optimizes a weighted objective, but downstream
        reviews often need to know *why* a strategy was selected and whether it
        actually improves on the baseline for each circuit.  This method
        computes deterministic, JSON-serializable diagnostics without requiring
        recompilation: baseline score, selected score, absolute and relative
        deltas for common compile metrics, and candidate evaluation counts.
        Negative deltas indicate improvements for minimized metrics.

        ``objective_delta`` is computed over ``comparable_objective_terms``,
        the objective terms both the baseline and the selection contribute, so a
        metric only one side can have never masquerades as an improvement or
        a regression.
        """
        replay = self._current_objective_replay()
        if replay is not None:
            return copy.deepcopy(replay.diagnostics)
        diagnostics: Dict[str, Dict[str, Any]] = {}

        for name, selected in self.selections.items():
            baseline = self.baseline_metrics.get(name, {})
            selected_metrics = selected.metrics or {}
            baseline_score, baseline_terms, baseline_names = (
                _diagnostic_objective_score(self.objective, baseline)
            )
            selected_score, selected_terms, selected_names = (
                _diagnostic_objective_score(self.objective, selected_metrics)
            )
            baseline_feasible = not _is_infeasible_metrics(baseline)
            selected_feasible = not _is_infeasible_metrics(selected_metrics)
            if not baseline_feasible:
                baseline_score = None
            if not selected_feasible:
                selected_score = None

            # Compare only the objective terms both sides contribute -- the rule the
            # regression guard applies.  A term only one side has (a
            # mitigation metric, the cut sampling overhead of a legacy result)
            # says nothing about improvement.
            comparable_terms = [
                key
                for key in baseline_names
                if baseline_feasible
                and selected_feasible
                and key in selected_names
                and key not in _OBJECTIVE_METADATA_KEYS
            ]
            shared_delta = (
                _shared_term_delta(
                    self.objective, baseline, selected_metrics, comparable_terms
                )
                if baseline_score is not None
                and selected_score is not None
                and comparable_terms
                else None
            )
            diagnostics[name] = {
                "baseline_objective_score": baseline_score,
                "selected_objective_score": selected_score,
                "objective_delta": _reportable_delta(shared_delta),
                "comparable_objective_terms": comparable_terms,
                "objective_improved": (
                    shared_delta <= 0 if shared_delta is not None else None
                ),
                "objective_terms": {
                    "baseline": baseline_terms,
                    "selected": selected_terms,
                },
                "evaluated_candidates": len(self.evaluation_history.get(name, [])),
                "metric_deltas": _selection_metric_deltas(baseline, selected_metrics),
            }

        return diagnostics

    def candidate_rankings(self) -> Dict[str, List[Dict[str, Any]]]:
        """Return objective-ranked candidate evaluations for every circuit.

        The raw ``evaluation_history`` preserves execution order, which is useful
        for reproducing grid or bandit searches but awkward for audit reports.
        This helper derives a stable, JSON-serializable leaderboard per circuit
        from the already-collected metrics. Entries use the objective order
        from selection. Remaining ties prefer the selection and then retain
        the original evaluation order.
        """

        replay = self._current_objective_replay()
        if replay is not None:
            return copy.deepcopy(replay.rankings)

        rankings: Dict[str, List[Dict[str, Any]]] = {}
        for name in dict.fromkeys((*self.evaluation_history, *self.selections)):
            strategies = self.evaluation_history.get(name, [])
            selected = self.selections.get(name)
            selected_metrics = (
                _ranking_metrics(selected.metrics) if selected is not None else {}
            )
            entries: List[Tuple[float, Mapping[str, Any], Dict[str, Any]]] = []
            matched = False
            for original_index, strategy in enumerate(strategies):
                is_selected = (
                    not matched
                    and selected is not None
                    and strategy.spec == selected.spec
                    and _ranking_metrics_match(strategy.metrics, selected_metrics)
                )
                entries.append(
                    _candidate_ranking_entry(
                        strategy,
                        self.objective,
                        original_index=original_index,
                        selected=is_selected,
                    )
                )
                matched = matched or is_selected

            # The guard may select a baseline outside the candidate pool, and
            # older saved workloads can omit the circuit's history entirely.
            if selected is not None and not matched:
                entries.append(
                    _candidate_ranking_entry(
                        selected,
                        self.objective,
                        original_index=None,
                        selected=True,
                    )
                )

            entries.sort(key=lambda entry: not entry[2]["selected"])
            rows = _order_by_objective(entries, self.objective)
            for rank, row in enumerate(rows, start=1):
                row["rank"] = rank
            rankings[name] = rows

        return rankings

    def covars(self) -> Dict[str, Dict[str, float]]:
        """Return distances between the baseline and selected metric distributions.

        For ``depth``, ``two_qubit_ops`` and ``estimated_error``: the EMD, CvM
        and KS distances (see :mod:`qbalance.diagnostics`) between the
        baseline's and the selection's finite values. Unavailable or
        unrepresentable distances are NaN.

        Returns:
            ``{metric: {"emd": ..., "cvm": ..., "ks": ...}}``.
        """
        out: Dict[str, Dict[str, float]] = {}
        sel_ms = [s.metrics for s in self.selections.values()]
        base_ms = [self.baseline_metrics.get(n, {}) for n in self.selections.keys()]
        for k in ["depth", "two_qubit_ops", "estimated_error"]:
            x1 = _finite_samples(base_ms, k)
            x2 = _finite_samples(sel_ms, k)
            out[k] = _distribution_distances(x1, x2)
        return out

    def save(
        self,
        out_dir: Path,
        overwrite: bool = False,
        *,
        _check_destination: Callable[[Path], None] | None = None,
    ) -> None:
        """Save the workload to ``out_dir``.

        It writes ``dataset/`` (this workload's records, with an index for
        exactly them), ``results.json`` (selections, baseline metrics,
        diagnostics, rankings and the evaluation history), and ``summary.txt``.
        :func:`load_balanced_workload` reads it back.

        Args:
            out_dir: Directory to write.
            overwrite (default: False): Whether to replace an existing directory.
            _check_destination: Additional internal validation of the resolved
                destination under its publication lock.

        Raises:
            FileExistsError: If ``out_dir`` exists and ``overwrite`` is false.
            NotADirectoryError: If ``out_dir`` exists but is not a directory.
            ValueError: If ``overwrite`` is not a boolean or publishing would
                replace a source file or shadow a QASM include. Also raised
                when a copied artifact does not match its recorded digest, an evaluated
                record's format or schedule has changed, QASM includes cannot
                be resolved, the dataset has invalid or duplicate names, the
                backend spec is invalid, or results have missing or unknown
                circuit names.
        """
        overwrite = validate_flag("overwrite", overwrite)
        out_dir = Path(out_dir)
        # is_symlink() catches a dangling link, which exists() reports as absent.
        if out_dir.exists() or out_dir.is_symlink():
            if not overwrite:
                raise FileExistsError(f"{out_dir} exists (use overwrite=True)")
            if not out_dir.is_dir():
                # overwrite=True means "replace this workload directory", never
                # "delete whatever file happens to sit at this path".
                raise NotADirectoryError(
                    f"Cannot overwrite {out_dir}: it exists and is not a directory."
                )
            check_dataset_output_directory(self.dataset, out_dir)

        publication_sources = _dataset_publication_sources(self.dataset)

        # Written beside out_dir and swapped in at the end, so a save that
        # fails midway leaves an existing one intact rather than deleted.
        def check_destination(target: Path) -> None:
            if not overwrite and os.path.lexists(target):
                raise FileExistsError(f"{target} exists (use overwrite=True)")
            for source in publication_sources():
                check_dataset_output_directory(
                    source, target, published_files=published_files
                )
            if _check_destination is not None:
                _check_destination(target)

        with replacing_directory(
            out_dir,
            overwrite=overwrite,
            require_directory=True,
            check_destination=check_destination,
        ) as staging:
            published_files = self._write_to(staging)

    def _result_inputs(self) -> dict[str, Any]:
        """Return the source data for scoring and reporting."""
        # Objective has already converted usable numeric weights to native
        # values. Record the remaining non-native numbers as skipped in JSON.
        weights = {
            key: (
                None
                if isinstance(value, Number) and not isinstance(value, (int, float))
                else value
            )
            for key, value in self.objective.weights.items()
        }
        return {
            "backend_spec": _require_backend_spec(self.backend_spec),
            "objective": weights,
            "selections": {
                name: {"spec": s.spec.model_dump(), "metrics": s.metrics}
                for name, s in self.selections.items()
            },
            "baseline_metrics": self.baseline_metrics,
            "evaluation_history": {
                name: [
                    {"spec": strategy.spec.model_dump(), "metrics": strategy.metrics}
                    for strategy in strategies
                ]
                for name, strategies in self.evaluation_history.items()
            },
        }

    def _current_objective_replay(self) -> _ObjectiveReplay | None:
        """Use archived diagnostics only while their scoring inputs still match."""
        replay = self._objective_replay
        if replay is not None and replay.objective is self.objective:
            # Loaded inputs are already portable. Export coercion would hide
            # later edits such as an extended float that narrows to the old value.
            with suppress(TypeError, ValueError):
                if _payload_digest(self._result_inputs()) == replay.inputs_digest:
                    return replay
        return None

    def _objective_replay_for_export(
        self, saved: BalancedWorkload
    ) -> _ObjectiveReplay | None:
        """Freeze custom objective reports before copying dataset artifacts."""
        replay = self._current_objective_replay()
        if replay is not None:
            diagnostics = replay.diagnostics
            rankings = replay.rankings
            mean_delta = replay.mean_delta
        elif type(self.objective) is not Objective:
            original = self.selection_diagnostics()
            mean_delta = self._mean_objective_delta(original)
            diagnostics = _export_json_snapshot(original)
            for name, row in diagnostics.items():
                row["metric_deltas"] = _selection_metric_deltas(
                    saved.baseline_metrics.get(name, {}), saved.selections[name].metrics
                )
            rankings = copy.deepcopy(self.candidate_rankings())
        else:
            return None
        return _ObjectiveReplay(
            saved.objective,
            _payload_digest(saved._result_inputs()),
            diagnostics,
            rankings,
            mean_delta,
        )

    def _write_to(self, out_dir: Path) -> tuple[Path, ...]:
        """Write the workload and return its relative file paths."""
        dataset = copy.copy(self.dataset)
        # Custom scoring can change the directory before the files are copied.
        dataset.root = Path(dataset.root).absolute()
        if dataset._qasm_include_cwd is None:
            with suppress(OSError):
                dataset._qasm_include_cwd = Path.cwd()
        dataset._verify_root()
        artifact_root = dataset._artifact_root(dataset.root)
        dataset.records = copy.deepcopy(dataset.records)
        # Freeze the results before copying files. This also replaces non-finite
        # metrics with null and rejects collisions when JSON stringifies keys.
        payload = _export_json_snapshot(self._result_inputs())
        _validate_workload_circuit_names(
            _unique_workload_names(dataset.records),
            payload["selections"],
            payload["baseline_metrics"],
            payload["evaluation_history"],
        )
        # Every report uses the same values a reload sees, including any
        # extended floats narrowed by JSON serialization.
        saved = copy.copy(self)
        saved.dataset = dataset
        saved.backend_spec = payload["backend_spec"]
        saved.objective = Objective(payload["objective"])
        saved.baseline_metrics = {
            name: restore_measurement_flip_maps(metrics)
            for name, metrics in payload["baseline_metrics"].items()
        }
        saved.selections = {
            name: _strategy_from_result_entry(entry, f"selection for {name!r}")
            for name, entry in payload["selections"].items()
        }
        saved.evaluation_history = _load_evaluation_history(payload)

        saved._objective_replay = self._objective_replay_for_export(saved)

        # Copy this workload's artifacts, plus selection metadata
        dataset_out = out_dir / "dataset"
        dataset_out.mkdir(parents=True, exist_ok=True)
        dataset_mode = _grant_directory_owner_access(dataset_out)
        copied_records = _unique_export_records(dataset.records)
        reserved_artifacts = {
            normalize("NFC", record.artifact.casefold()) for record in copied_records
        }
        for index, (original, copied) in enumerate(
            zip(dataset.records, copied_records, strict=True)
        ):
            evaluated_record = self._evaluated_records.get(original.name)
            if evaluated_record is not None:
                if copied.format != evaluated_record.format:
                    raise ValueError(
                        f"Record {copied.name!r}: artifact format changed after evaluation"
                    )
                if copied.schedule != evaluated_record.schedule:
                    raise ValueError(
                        f"Record {copied.name!r}: schedule changed after evaluation"
                    )
            source = artifact_root / original.artifact
            destination = dataset_out / copied.artifact
            try:
                shutil.copy2(source, destination)
            except OSError:
                dataset._verify_root()
                raise
            if copied.format in ("qpy", "qasm"):
                # Verify the actual copy in case the source changed after the
                # index was loaded or while the artifact was being copied.
                copied_mode = _grant_staged_file_read(destination)
                try:
                    with destination.open("rb") as handle:
                        qasm_payload = (
                            handle.read() if copied.format == "qasm" else None
                        )
                        digest = (
                            stable_hash_bytes(qasm_payload)
                            if qasm_payload is not None
                            else hashlib.file_digest(handle, "sha256").hexdigest()
                        )
                finally:
                    if copied_mode is not None:
                        destination.chmod(copied_mode, follow_symlinks=False)
                try:
                    copied._verify_artifact_digest(digest)
                    if evaluated_record is not None:
                        evaluated_record._verify_artifact_digest(digest)
                    evaluated = self._evaluated_artifacts.get(original.name)
                    if evaluated is not None and digest != evaluated.sha256:
                        raise ValueError(
                            f"{copied.format.upper()} file changed after evaluation"
                        )
                    if qasm_payload is not None and _has_custom_qasm_includes(
                        qasm_payload
                    ):
                        copied_records[index] = _export_qasm_with_includes(
                            copied,
                            source,
                            destination,
                            qasm_payload,
                            reserved_artifacts,
                            (
                                evaluated.include_circuit
                                if evaluated is not None
                                else None
                            ),
                            include_cwd=dataset._qasm_include_cwd,
                        )
                    elif not copied._has_artifact_digest():
                        copied_records[index] = replace(copied, artifact_sha256=digest)
                except ValueError as exc:
                    dataset._verify_root()
                    raise ValueError(f"Record {copied.name!r}: {exc}") from exc
        dataset._verify_root()
        # Write an index for exactly these records.  Copying the source index
        # instead breaks every workload built on a split(): that index still
        # lists the other half's records, whose artifacts are not copied, so
        # load_balanced_workload rejects its own output.
        # Hash the decoded index. JSON can merge or reorder Unicode keys
        # when it decodes surrogate pairs, even within record metadata.
        dataset_index = _export_json_snapshot(_index_payload(copied_records))
        dump_json(dataset_out / DATASET_INDEX, dataset_index)
        payload["dataset_index_sha256"] = _index_digest(dataset_index)
        payload["selection_diagnostics"] = saved.selection_diagnostics()
        payload["candidate_rankings"] = strict_json_value(saved.candidate_rankings())
        if saved._objective_replay is not None:
            payload = _export_json_snapshot(payload)
            marker: dict[str, Any] = {
                "version": 1,
                "mean_delta": saved._objective_replay.mean_delta,
            }
            marker["sha256"] = _objective_replay_digest(payload, marker)
            payload["objective_replay"] = marker
        (out_dir / "results.json").write_bytes(
            json.dumps(payload, indent=2, allow_nan=False).encode("utf-8")
        )
        (out_dir / "summary.txt").write_text(saved.summary() + "\n", encoding="utf-8")
        if dataset_mode is not None:
            dataset_out.chmod(dataset_mode, follow_symlinks=False)
        return (
            Path("results.json"),
            Path("summary.txt"),
            Path("dataset", DATASET_INDEX),
            *(Path("dataset", record.artifact) for record in copied_records),
        )

    def to_download(self, zip_path: Path, overwrite: bool = False) -> Path:
        """Save the workload (see :meth:`save`) into a zip archive.

        Args:
            zip_path: Archive to write.
            overwrite (default: False): Whether to replace an existing archive.

        Returns:
            The requested path if it still identifies the published archive.
            Otherwise, the absolute destination.

        Raises:
            FileExistsError: If ``zip_path`` exists and ``overwrite`` is false.
            IsADirectoryError: If ``zip_path`` is a directory and ``overwrite`` is true.
            ValueError: If ``overwrite`` is not a boolean, publication would
                replace a source file or shadow a QASM include, or the workload
                cannot be saved.
        """
        overwrite = validate_flag("overwrite", overwrite)
        requested = Path(zip_path)
        zip_path = requested.absolute()
        # Stage and publish in the same directory if a caller-facing link moves.
        zip_path = _resolve_output_directory(zip_path.parent) / zip_path.name

        def check_destination(*sources: CircuitDataset) -> None:
            if not overwrite and (zip_path.exists() or zip_path.is_symlink()):
                raise FileExistsError(f"{zip_path} exists (use overwrite=True)")
            for source in sources:
                check_dataset_output_file(source, zip_path)

        check_destination(self.dataset)
        publication_sources = _dataset_publication_sources(self.dataset)
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        zip_path = _resolve_output_directory(zip_path.parent) / zip_path.name
        # Stage beside the archive under a short name so long destinations fit.
        tmp = Path(tempfile.mkdtemp(prefix=".qbalance-", dir=zip_path.parent))
        try:
            _grant_directory_owner_access(tmp)
            content = tmp / "workload"
            self.save(content)
            archive = tmp / "archive.zip"
            with zipfile.ZipFile(
                archive,
                "w",
                compression=zipfile.ZIP_DEFLATED,
                strict_timestamps=False,
            ) as z:
                for path in sorted(_staged_archive_files(content)):
                    _write_archive_member(z, path, content)
            # Moved into place only once complete, so a failed export leaves
            # an existing archive intact rather than truncated.
            check_destination(*publication_sources())
            if overwrite:
                archive.replace(zip_path)
            elif os.name == "nt":
                # Windows rename already refuses an existing destination.
                archive.rename(zip_path)
            else:
                # POSIX rename replaces an archive another writer published
                # during staging. Keep the no-overwrite guarantee on either path.
                try:
                    os.link(archive, zip_path)
                except OSError as error:
                    if error.errno not in _HARD_LINK_UNAVAILABLE or not (
                        _try_posix_rename_noreplace(archive, zip_path)
                    ):
                        raise
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        return _published_output_path(requested, zip_path)


def _dataset_publication_sources(
    dataset: CircuitDataset,
) -> Callable[[], Iterator[CircuitDataset]]:
    """Keep the entry artifact references available to the publication checks."""
    source = copy.copy(dataset)
    source.root = Path(dataset.root).absolute()
    if source._qasm_include_cwd is None:
        with suppress(OSError):
            source._qasm_include_cwd = Path.cwd()
    roots = tuple(dict.fromkeys((source.root, source.root.resolve())))
    entry_records = [copy.copy(record) for record in tuple(source.records)]

    def sources() -> Iterator[CircuitDataset]:
        current_records = [copy.copy(record) for record in tuple(dataset.records)]
        current = {(record.artifact, record.format) for record in current_records}
        old_records = [
            record
            for record in entry_records
            if (record.artifact, record.format) not in current
        ]
        for root in roots:
            rooted = copy.copy(source)
            rooted.root = root
            rooted.records = current_records
            yield rooted
            if old_records:
                previous = copy.copy(rooted)
                previous.records = old_records
                yield previous

    return sources


def _export_qasm_with_includes(
    record: DatasetCircuitRecord,
    source: Path,
    staged: Path,
    payload: bytes,
    reserved_artifacts: set[str],
    circuit: Any = None,
    *,
    include_cwd: Path | None = None,
) -> DatasetCircuitRecord:
    """Serialize a QASM circuit with its included definitions resolved."""
    from qiskit import qpy
    from qiskit.qasm2 import QASM2ParseError

    if circuit is None:
        try:
            circuit = _load_qasm_snapshot(payload, source, include_cwd=include_cwd)
        except QASM2ParseError as exc:
            raise ValueError(f"Could not resolve QASM includes: {exc}") from exc
    stem = _sanitize_artifact_stem(staged.stem, fallback="circuit")
    artifact = _build_unique_artifact(stem, reserved_artifacts)
    reserved_artifacts.add(artifact.casefold())
    destination = staged.with_name(artifact)
    with destination.open("x+b") as handle:
        dump_qpy(qpy, circuit, handle)
        handle.seek(0)
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    shutil.copystat(staged, destination)
    staged.unlink()

    schedule = record.schedule
    if schedule is not None:
        schedule = {**schedule, "qpy_sha256": digest}
    return replace(
        record,
        artifact=artifact,
        format="qpy",
        schedule=schedule,
        artifact_sha256=digest if schedule is None else None,
    )


def _grant_staged_file_read(path: Path) -> int | None:
    """Allow a read of a private staged file and return its previous mode."""
    if os.name != "posix":
        return None
    info = path.lstat()
    mode = stat.S_IMODE(info.st_mode)
    if stat.S_ISREG(info.st_mode) and not mode & stat.S_IRUSR:
        path.chmod(mode | stat.S_IRUSR, follow_symlinks=False)
        return mode
    return None


def _staged_archive_files(root: Path) -> Iterator[Path]:
    """List files while allowing traversal of unpublished archive directories."""
    _grant_directory_owner_access(root)
    for directory, directories, files in os.walk(root):
        current = Path(directory)
        for name in directories:
            _grant_directory_owner_access(current / name)
        for name in files:
            path = current / name
            if path.is_file():
                yield path


def _write_archive_member(archive: zipfile.ZipFile, path: Path, root: Path) -> None:
    """Copy a staged file into ZIP without changing the recorded permissions."""
    relative = path.relative_to(root)
    member = zipfile.ZipInfo.from_file(path, relative, strict_timestamps=False)
    if _grant_staged_file_read(path) is None:
        archive.write(path, relative)
        return
    member.compress_type = archive.compression
    with path.open("rb") as source, archive.open(member, "w") as output:
        shutil.copyfileobj(source, output)


def _candidate_ranking_entry(
    strategy: Strategy,
    objective: Objective,
    *,
    original_index: Optional[int],
    selected: bool,
) -> Tuple[float, Mapping[str, Any], Dict[str, Any]]:
    """Build a ranking entry and its JSON-serializable row."""
    metrics = strategy.metrics or {}
    score, terms, _ = _diagnostic_objective_score(objective, metrics)
    sort_score = _objective_score(strategy.metrics, objective)
    row = {
        "original_index": original_index,
        "spec": strategy.spec.model_dump(),
        "objective_score": score,
        "selection_score": sort_score if math.isfinite(sort_score) else None,
        "objective_terms": terms,
        "selected": selected,
    }
    return sort_score, metrics, row


def _ranking_metrics(metrics: Mapping[str, Any]) -> Dict[str, Any]:
    """Return the metrics in their saved form for matching a selection.

    A candidate the guard selects is stored with that metadata, but its
    evaluation-history entry is not. JSON also equates tuples with lists and
    replaces non-finite values with null. Loaded flip maps use canonical
    classical-bit indices and XOR values.
    """
    normalized = strict_json_value(
        {k: v for k, v in metrics.items() if k not in _GUARD_METADATA_KEYS}
    )
    try:
        normalized = json.loads(json.dumps(normalized, allow_nan=False))
    except (TypeError, ValueError):
        pass
    return restore_measurement_flip_maps(normalized)


def _ranking_metrics_match(
    metrics: Mapping[str, Any], selected: Dict[str, Any]
) -> bool:
    """Keep distinct JSON scalar types and support in-memory-only metrics."""
    normalized = _ranking_metrics(metrics)
    try:
        return _payload_digest(normalized) == _payload_digest(selected)
    except (TypeError, ValueError):
        # In-memory objective metrics have additional types such as Decimal.
        with localcontext():
            return normalized == selected


def _require_json_object(value: Any, field: str) -> Mapping[str, Any]:
    """Return *value* as a mapping or raise a precise loader error."""
    if not isinstance(value, Mapping):
        raise ValueError(f"Balanced workload {field} must be a JSON object.")
    return value


def _require_backend_spec(value: Any) -> str:
    """Validate the backend identity required by a workload artifact."""
    if not isinstance(value, str) or not value:
        raise ValueError(
            "Balanced workload results must include a non-empty backend_spec."
        )
    return value


def _format_name_set(names: Iterable[str]) -> str:
    """Format circuit-name sets deterministically for error messages."""
    return ", ".join(sorted(names))


def _export_json_snapshot(value: dict[str, Any]) -> dict[str, Any]:
    """Return the exact JSON object a reader will see, rejecting key collisions."""
    return cast(
        dict[str, Any],
        json.loads(
            json.dumps(strict_json_value(value), allow_nan=False),
            object_pairs_hook=_unique_json_object,
        ),
    )


def _payload_digest(payload: dict[str, Any]) -> str:
    """Identify the JSON data independently of formatting and key order."""
    return stable_hash_str(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    )


def _objective_replay_digest(
    payload: Mapping[str, Any], marker: Mapping[str, Any]
) -> str:
    """Bind saved custom reports to the exact workload inputs they describe."""
    fields = (
        "backend_spec",
        "dataset_index_sha256",
        "objective",
        "selections",
        "baseline_metrics",
        "evaluation_history",
        "selection_diagnostics",
        "candidate_rankings",
    )
    data = {key: payload.get(key) for key in fields}
    data["objective_replay"] = dict(marker)
    return _payload_digest(data)


def _unique_workload_names(records: Iterable[DatasetCircuitRecord]) -> set[str]:
    """Ensure every input circuit can have its own result keyed by record name."""
    names: set[str] = set()
    for index, record in enumerate(records):
        name = record.name
        if not isinstance(name, str) or not name:
            raise ValueError(f"Record at index {index} has invalid name.")
        if name in names:
            raise ValueError(
                f"Record at index {index} has duplicate circuit name: {name!r}."
            )
        names.add(name)
    # Result object keys and index values share the JSON decoder's spelling.
    # Validating names as keys also detects collisions introduced by decoding.
    return set(_export_json_snapshot(dict.fromkeys(names)))


def _validate_workload_circuit_names(
    dataset_names: set[str],
    selections: Mapping[str, Any],
    baseline_metrics: Mapping[str, Any],
    evaluation_history: Mapping[str, Any],
) -> None:
    """Require complete selections and dataset references that can be reloaded."""
    selection_names = set(selections)
    if unknown := selection_names - dataset_names:
        raise ValueError(
            "Balanced workload selections reference circuits not present in dataset: "
            + _format_name_set(unknown)
        )
    if missing := dataset_names - selection_names:
        raise ValueError(
            "Balanced workload selections are missing dataset circuits: "
            + _format_name_set(missing)
        )
    for label, records in (
        ("baseline metrics reference", baseline_metrics),
        ("evaluation history references", evaluation_history),
    ):
        if unknown := set(records) - dataset_names:
            raise ValueError(
                f"Balanced workload {label} circuits not present in dataset: "
                + _format_name_set(unknown)
            )


def _evaluated_record_snapshot(
    dataset: CircuitDataset,
) -> dict[str, DatasetCircuitRecord]:
    """Keep the evaluated record's artifact identity and timing separate from edits."""
    return {
        record.name: replace(
            record, metadata={}, schedule=copy.deepcopy(record.schedule)
        )
        for record in dataset.records
    }


def _strategy_from_result_entry(entry: Any, field: str) -> Strategy:
    """Parse a saved Strategy payload containing spec and optional metrics."""
    entry_obj = _require_json_object(entry, field)
    spec_payload = entry_obj.get("spec")
    if not isinstance(spec_payload, Mapping):
        raise ValueError(f"{field.capitalize()} must include a spec object.")

    metrics_payload = entry_obj.get("metrics", {})
    if metrics_payload is None:
        metrics_payload = {}
    metrics = restore_measurement_flip_maps(
        _require_json_object(metrics_payload, f"{field} metrics")
    )

    try:
        spec = StrategySpec(**dict(spec_payload))
    except Exception as exc:
        raise ValueError(f"{field.capitalize()} has an invalid spec: {exc}") from exc
    return Strategy(spec=spec, metrics=metrics)


def _load_evaluation_history(payload: Mapping[str, Any]) -> Dict[str, List[Strategy]]:
    """Load optional saved candidate evaluations, preserving legacy compatibility."""
    history_payload = payload.get("evaluation_history", {})
    if history_payload is None:
        history_payload = {}
    history_payload = _require_json_object(history_payload, "evaluation_history")

    evaluation_history: Dict[str, List[Strategy]] = {}
    for name, entries in history_payload.items():
        if not isinstance(name, str) or not name:
            raise ValueError(
                "Balanced workload evaluation history names must be non-empty strings."
            )
        if not isinstance(entries, list):
            raise ValueError(
                f"Balanced workload evaluation history for {name!r} must be a list."
            )
        evaluation_history[name] = [
            _strategy_from_result_entry(
                entry, f"evaluation history entry {idx} for {name!r}"
            )
            for idx, entry in enumerate(entries)
        ]

    return evaluation_history


def _load_objective_replay(
    payload: Mapping[str, Any], workload: BalancedWorkload
) -> _ObjectiveReplay:
    """Restore the reports of a custom scorer without loading its code."""
    marker = _require_json_object(payload["objective_replay"], "objective_replay")
    version = marker.get("version")
    if type(version) is not int or version != 1:
        raise ValueError("Unsupported balanced workload objective replay version.")
    if set(marker) != {"version", "mean_delta", "sha256"}:
        raise ValueError("Invalid balanced workload objective replay metadata.")
    mean_delta = marker["mean_delta"]
    if mean_delta is not None and (
        type(mean_delta) not in (int, float) or finite_float_or_none(mean_delta) is None
    ):
        raise ValueError("Invalid balanced workload objective replay mean delta.")
    try:
        digest = _objective_replay_digest(
            payload, {"version": version, "mean_delta": mean_delta}
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid balanced workload objective replay data.") from exc
    if marker["sha256"] != digest:
        raise ValueError("Balanced workload objective replay digest does not match.")

    raw_diagnostics = _require_json_object(
        payload.get("selection_diagnostics"), "selection_diagnostics"
    )
    raw_rankings = _require_json_object(
        payload.get("candidate_rankings"), "candidate_rankings"
    )
    if raw_diagnostics.keys() != workload.selections.keys() or raw_rankings.keys() != (
        workload.evaluation_history.keys() | workload.selections.keys()
    ):
        raise ValueError(
            "Balanced workload objective replay circuit names do not match."
        )
    diagnostics = {
        name: dict(_require_json_object(entry, f"diagnostics for {name!r}"))
        for name, entry in raw_diagnostics.items()
    }
    for entry in diagnostics.values():
        improved = entry.get("objective_improved")
        delta = entry.get("objective_delta")
        if (
            not {"objective_improved", "objective_delta"} <= entry.keys()
            or (improved is not None and type(improved) is not bool)
            or (
                delta is not None
                and (
                    type(delta) not in (int, float)
                    or finite_float_or_none(delta) is None
                )
            )
        ):
            raise ValueError("Invalid balanced workload objective replay diagnostics.")

    rankings: Dict[str, List[Dict[str, Any]]] = {}
    for name, entries in raw_rankings.items():
        if not isinstance(entries, list):
            raise ValueError(f"Balanced workload rankings for {name!r} must be a list.")
        rows = []
        for entry in entries:
            label = f"ranking entry for {name!r}"
            row = dict(_require_json_object(entry, label))
            row["spec"] = _strategy_from_result_entry(row, label).spec.model_dump()
            rows.append(row)
        rankings[name] = rows

    return _ObjectiveReplay(
        workload.objective,
        _payload_digest(workload._result_inputs()),
        diagnostics,
        rankings,
        mean_delta,
    )


def load_balanced_workload(out_dir: Path | str) -> BalancedWorkload:
    """Load a workload previously written by :meth:`BalancedWorkload.save`.

    Args:
        out_dir: Directory containing ``results.json`` and the copied ``dataset``
            subdirectory produced by :meth:`BalancedWorkload.save`.

    Returns:
        Reconstructed :class:`BalancedWorkload` with dataset, selections,
        baseline metrics, objective weights, and optional evaluation history.

    Raises:
        ValueError: If required artifacts are missing or malformed, or the
            workload directory was replaced during the read.
    """
    out_dir = Path(out_dir).absolute()
    results_path = out_dir / "results.json"
    dataset_dir = out_dir / "dataset"
    identity = _directory_identity(out_dir, results_path.name)
    try:
        data = load_json(results_path)
    except OSError as exc:
        raise ValueError(
            f"Could not read balanced workload results from {results_path}"
        ) from exc
    except ValueError as exc:
        raise ValueError(
            f"Invalid balanced workload JSON in {results_path}: {exc}"
        ) from exc

    payload = _require_json_object(data, "results")

    backend_spec = _require_backend_spec(payload.get("backend_spec"))

    objective_payload = payload.get("objective", {})
    if objective_payload is None:
        objective_payload = {}
    objective = Objective(dict(_require_json_object(objective_payload, "objective")))

    index_digest = payload.get("dataset_index_sha256")
    if "dataset_index_sha256" in payload and not isinstance(index_digest, str):
        raise ValueError("Balanced workload dataset index digest must be a string.")
    try:
        dataset = _load_dataset(dataset_dir, expected_index_digest=index_digest)
    except (OSError, ValueError) as exc:
        _verify_directory_identity(
            out_dir, results_path.name, identity, "Balanced workload"
        )
        if isinstance(exc, OSError):
            raise ValueError(
                f"Could not read balanced workload dataset from {dataset_dir}: {exc}"
            ) from exc
        raise
    _verify_directory_identity(
        out_dir, results_path.name, identity, "Balanced workload"
    )
    dataset_names = set(dataset.names())

    raw_selections = _require_json_object(payload.get("selections"), "selections")
    selections: Dict[str, Strategy] = {}
    for name, entry in raw_selections.items():
        if not isinstance(name, str) or not name:
            raise ValueError(
                "Balanced workload selection names must be non-empty strings."
            )
        selections[name] = _strategy_from_result_entry(entry, f"selection for {name!r}")

    baseline_payload = payload.get("baseline_metrics", {})
    if baseline_payload is None:
        baseline_payload = {}
    baseline_payload = _require_json_object(baseline_payload, "baseline_metrics")
    baseline_metrics: Dict[str, Dict[str, Any]] = {}
    for name, metrics in baseline_payload.items():
        if not isinstance(name, str):
            raise ValueError("Balanced workload baseline metric names must be strings.")
        baseline_metrics[name] = restore_measurement_flip_maps(
            _require_json_object(metrics, f"baseline metrics for {name!r}")
        )

    evaluation_history = _load_evaluation_history(payload)
    _validate_workload_circuit_names(
        dataset_names, selections, baseline_metrics, evaluation_history
    )

    workload = BalancedWorkload(
        dataset=dataset,
        backend_spec=backend_spec,
        selections=selections,
        baseline_metrics=baseline_metrics,
        objective=objective,
        evaluation_history=evaluation_history,
    )
    workload._evaluated_records = _evaluated_record_snapshot(dataset)
    if "objective_replay" in payload:
        workload._objective_replay = _load_objective_replay(payload, workload)
    return workload


@dataclass
class Workload:
    """A dataset of circuits to adjust, and the backend to adjust them for.

    Args:
        dataset: The circuits.
        backend_spec: Target backend spec; set it with :meth:`set_target`.
    """

    dataset: CircuitDataset
    backend_spec: Optional[str] = None

    @classmethod
    def from_dataset(cls, dataset: CircuitDataset) -> "Workload":
        """Return a workload over ``dataset``, without a target backend."""
        return cls(dataset=dataset)

    @classmethod
    def from_path(cls, dataset_dir: Path) -> "Workload":
        """Return a workload over the dataset saved in ``dataset_dir``.

        Raises:
            OSError: If the dataset index cannot be read.
            ValueError: If the dataset index is invalid (see
                :func:`~qbalance.dataset.load_dataset`).
        """
        return cls(dataset=load_dataset(dataset_dir))

    def set_target(self, backend_spec: str) -> "Workload":
        """Return a new workload over the same dataset, targeting ``backend_spec``.

        The spec is resolved when :meth:`adjust` runs (see
        :func:`~qbalance.backends.resolve_backend`).
        """
        return Workload(dataset=self.dataset, backend_spec=backend_spec)

    def adjust(
        self,
        objective: Optional[Objective | Mapping[str, float]] = None,
        search: str = "grid",
        pareto: bool = False,
        max_candidates: int = 24,
        warmup: int = 6,
        execute: bool = False,
        shots: int = 1024,
        profile: bool = False,
        cache_root: Optional[Path] = None,
        seed: int = 0,
        strategies: Optional[Iterable[StrategySpec | Mapping[str, Any]]] = None,
        allow_regression: bool = True,
        max_evaluations: Optional[int] = None,
    ) -> BalancedWorkload:
        """Select one strategy per circuit for the target backend.

        Every circuit is compiled with the baseline strategy,
        ``StrategySpec(optimization_level=1, routing_method="sabre")``, and with
        each candidate, scored with the objective (lower is better), and the
        best feasible candidate is selected; among equal scores, the one that
        comes first in the candidate order.  A candidate whose cutting,
        compilation, execution or requested mitigation fails, or whose
        objective score is non-finite, stays in the evaluation history but
        cannot be selected.

        Args:
            objective (default: None): Objective to minimize;
                :func:`~qbalance.objectives.default_objective` when ``None``.
            search (default: 'grid'): ``"grid"`` evaluates candidates in order;
                ``"bandit"`` evaluates ``warmup`` random ones, then those a
                Thompson-sampling surrogate proposes.
            pareto (default: False): Select from the Pareto front over
                ``depth``, ``two_qubit_ops``, ``estimated_error`` and
                ``sampling_overhead``, ordered by objective score.
            max_candidates (default: 24): Size of the generated candidate pool
                when ``strategies`` is not given.
            warmup (default: 6): Random evaluations bandit search makes before
                its surrogate proposes.
            execute (default: False): Whether to run compiled circuits and
                record execution metrics.  Strategies with M3 or ZNE run
                regardless.
            shots (default: 1024): Shots per execution, split across an
                ensemble's instances.
            profile (default: False): Whether to record pass-level transpiler
                profiles.
            cache_root (default: None): Compile-cache directory; the platform
                cache when ``None``.
            seed (default: 0): Seeds the candidate shuffle, the bandit, and the
                simulator streams for an ensemble and its mitigation runs.
            strategies (default: None): Explicit candidate strategies. When
                provided, max_candidates is ignored and the supplied order is
                used for grid search.
            allow_regression (default: True): When False, keep the baseline strategy
                when the selected feasible candidate scores worse than the baseline
                on the objective terms both report for that circuit.
            max_evaluations (default: None): Evaluate at most this many candidates
                per circuit.  Grid search takes them in candidate order; bandit
                search spends ``warmup`` of them at random and the rest on the
                candidates its surrogate proposes.  ``None`` evaluates every
                candidate, in which case the search mode only changes the order.

        Returns:
            The selections, with the baseline metrics and the evaluation
            history of every circuit.

        Raises:
            ValueError: If the workload has no target, or an argument is
                invalid (``search`` not ``"grid"``/``"bandit"``, a count that is
                not a positive integer, a negative seed or warmup, a
                non-boolean ``allow_regression``, or no candidates), or the
                dataset has invalid or duplicate circuit names.
            QBalanceError: If the backend spec cannot be resolved, or no
                candidate of some circuit is feasible.
        """
        backend_spec = self.backend_spec
        if not backend_spec:
            raise ValueError(
                "Workload has no target backend; call set_target(...) first"
            )
        if not isinstance(search, str) or search not in {"grid", "bandit"}:
            raise ValueError("search must be 'grid' or 'bandit'")
        shots = validate_integral("shots", shots, positive=True)
        # The seed feeds numpy.random.default_rng, which rejects negative seeds.
        seed = validate_integral("seed", seed, non_negative=True)
        warmup = validate_integral("warmup", warmup, non_negative=True)
        if strategies is None:
            max_candidates = validate_integral(
                "max_candidates", max_candidates, positive=True
            )

        allow_regression = validate_flag("allow_regression", allow_regression)
        pareto = validate_flag("pareto", pareto)
        execute = validate_flag("execute", execute)
        profile = validate_flag("profile", profile)
        if max_evaluations is not None:
            max_evaluations = validate_integral(
                "max_evaluations", max_evaluations, positive=True
            )

        if objective is None:
            obj = default_objective()
        elif isinstance(objective, Objective):
            obj = objective
        elif isinstance(objective, Mapping):
            obj = Objective(objective)
        else:
            raise ValueError(
                "objective must be an Objective, a metric-to-weight mapping, or None"
            )
        # Keep this evaluation's source location and ordered records stable,
        # including the artifact digests and schedule sidecars.
        dataset_root = Path(self.dataset.root).absolute()
        dataset = copy.copy(self.dataset)
        dataset.root = dataset._artifact_root(dataset_root)
        dataset.records = copy.deepcopy(self.dataset.records)
        _unique_workload_names(dataset.records)
        # QASM's legacy include path also searches the caller's directory.
        # Resolve that part before a backend or strategy iterator can move it.
        if dataset._qasm_include_cwd is None and any(
            record.format == "qasm" for record in dataset.records
        ):
            dataset._qasm_include_cwd = Path.cwd()

        cache_root = Path(cache_root).absolute() if cache_root is not None else None
        backend = resolve_backend(backend_spec)
        rng = np.random.default_rng(seed)

        candidates = (
            coerce_strategy_specs(strategies)
            if strategies is not None
            else default_candidate_strategies(max_candidates=max_candidates, seed=seed)
        )
        if not candidates:
            raise ValueError("at least one candidate strategy is required")
        candidate_position = {spec: index for index, spec in enumerate(candidates)}
        budget = (
            len(candidates)
            if max_evaluations is None
            else min(max_evaluations, len(candidates))
        )
        # The surrogate learns from scores relative to each circuit's baseline
        # (see _bandit_target), whose scale it cannot know in advance.
        bandit = BanditSearcher(sigma2=None)

        selections: Dict[str, Strategy] = {}
        baseline_metrics: Dict[str, Dict[str, Any]] = {}
        evaluation_history: Dict[str, List[Strategy]] = {}

        circuits, evaluated_artifacts = dataset._load_for_evaluation()
        if len(circuits) != len(dataset.records):
            raise RuntimeError(
                "Dataset load_circuits() returned a circuit count that does not match "
                "the number of dataset records"
            )
        evaluated_records = _evaluated_record_snapshot(dataset)

        # Candidate iteration and dataset loading can run caller code. Take
        # the first compiler snapshot only when a trial needs compilation.
        compile_inputs: tuple[str, str | None] | None = None

        def evaluate(circuit: Any, spec: StrategySpec) -> Dict[str, Any]:
            nonlocal compile_inputs
            if compile_inputs is None:
                compile_inputs = (
                    _calibration_fingerprint(backend),
                    _transpiler_plugin_fingerprint(),
                )
            calibration, plugins = compile_inputs
            backend_key = (
                None
                if calibration == "unknown" or plugins is None
                else f"{backend_spec}|cal={calibration}|plugins={plugins}"
            )
            metrics = _evaluate_candidate(
                circuit,
                backend,
                spec,
                objective=obj,
                execute=execute,
                shots=shots,
                seed=seed,
                profile=profile,
                cache_root=cache_root,
                backend_key=backend_key,
            )
            # A provider submission or custom scorer can change calibration
            # and compiler settings before the next trial.
            if execute or spec.mthree or spec.zne or type(obj) is not Objective:
                compile_inputs = None
            return metrics

        # Run the baseline through the same pipeline so the regression guard
        # and diagnostics can compare executed metrics when requested.
        baseline_spec = StrategySpec(optimization_level=1, routing_method="sabre")
        for qc, rec in zip(circuits, dataset.records):
            baseline_metrics[rec.name] = evaluate(qc, baseline_spec)

        for qc, rec in zip(circuits, dataset.records):
            evals: List[Tuple[StrategySpec, Dict[str, Any]]] = []

            def _evaluate_and_record(
                spec: StrategySpec,
                *,
                circuit: Any = qc,
                record_evals: List[Any] = evals,
                baseline: Mapping[str, Any] = baseline_metrics[rec.name],
            ) -> Dict[str, Any]:
                if spec == baseline_spec:
                    # Evaluated already, with the same inputs and seeds;
                    # re-running it would only repeat its executions.
                    metrics = copy.deepcopy(dict(baseline))
                else:
                    metrics = evaluate(circuit, spec)
                record_evals.append((spec, metrics))
                return metrics

            if search == "grid":
                for spec in candidates[:budget]:
                    _evaluate_and_record(spec)
            else:
                baseline_score = _bandit_score(baseline_metrics[rec.name], obj)

                def _observe(
                    spec: StrategySpec,
                    metrics: Dict[str, Any],
                    reference_score: float | Fraction = baseline_score,
                ) -> None:
                    target = _bandit_target(
                        _bandit_score(metrics, obj), reference_score
                    )
                    if target is not None:
                        bandit.observe(spec, target)

                # Warmup evaluates a random subset first; warmup=0 intentionally
                # starts from the bandit's prior.  The remaining budget goes to
                # candidates proposed one at a time, observing each result
                # before the next proposal so the posterior stays current.
                remaining = list(candidates)
                rng.shuffle(remaining)
                warmup_specs = remaining[: min(warmup, budget)]
                remaining = remaining[len(warmup_specs) :]
                for spec in warmup_specs:
                    _observe(spec, _evaluate_and_record(spec))
                evaluated = len(warmup_specs)
                while remaining and evaluated < budget:
                    proposed = bandit.propose(list(remaining), rng=rng)
                    remaining.remove(proposed)
                    _observe(proposed, _evaluate_and_record(proposed))
                    evaluated += 1

            # Pareto selection if requested (otherwise min score)
            evaluation_history[rec.name] = [
                Strategy(spec=spec, metrics=dict(metrics)) for spec, metrics in evals
            ]
            try:
                # Equal scores go to the earlier candidate, not to whichever
                # the search happened to evaluate first: with every candidate
                # evaluated, grid and bandit search then select alike.
                ranked = _rank_candidates(
                    sorted(evals, key=lambda item: candidate_position[item[0]]),
                    pareto=pareto,
                    objective=obj,
                )
            except RuntimeError as exc:
                raise QBalanceError(f"Circuit {rec.name!r}: {exc}") from exc
            chosen_spec, chosen_m = ranked[0]
            if not allow_regression:
                chosen_spec, chosen_m = _guard_against_regression(
                    baseline_spec,
                    baseline_metrics[rec.name],
                    chosen_spec,
                    chosen_m,
                    objective=obj,
                    alternatives=ranked[1:],
                )
            # Keep later edits to a selection from changing its evidence.
            selections[rec.name] = Strategy(
                spec=chosen_spec, metrics=copy.deepcopy(chosen_m)
            )

        if evaluation_history:
            _warn_about_unused_objective_terms(
                obj,
                (s.metrics for history in evaluation_history.values() for s in history),
            )

        # Retain the requested spelling while it reaches the evaluated path.
        if (
            dataset.root != dataset_root
            and dataset._artifact_root(dataset_root) == dataset.root
        ):
            dataset.root = dataset_root
        balanced = BalancedWorkload(
            dataset=dataset,
            backend_spec=backend_spec,
            selections=selections,
            baseline_metrics=baseline_metrics,
            objective=obj,
            evaluation_history=evaluation_history,
        )
        balanced._evaluated_artifacts = evaluated_artifacts
        balanced._evaluated_records = evaluated_records
        return balanced


def _warn_about_unused_objective_terms(
    objective: Objective, evaluated: Iterable[Mapping[str, Any]]
) -> None:
    """Log the objective terms with no finite contribution to candidate ranking."""
    if (
        type(objective)._terms is not Objective._terms
        or type(objective)._score_and_terms is not Objective._score_and_terms
    ):
        # A custom scorer can report terms whose names differ from its weights.
        return
    reported: set[str] = set()
    for metrics in evaluated:
        if math.isfinite(_objective_score(metrics, objective)):
            reported.update(_objective_metric_term_names(objective, metrics))
    unused = [key for key, _ in objective._valid_weights if key not in reported]
    if unused:
        log.warning(
            "Objective term(s) %s have no finite contribution from any feasible "
            "candidate. Check the metric names and whether the evaluated strategies "
            "produce these metrics.",
            ", ".join(repr(key) for key in unused),
        )


def _exact_custom_objective_score(
    objective: Objective, metrics: Mapping[str, Any], reported: float
) -> Fraction | None:
    """Recover exact custom contributions when their sum determines the score."""
    scorer = type(objective)
    if (
        scorer._terms is Objective._terms
        or scorer.score is not Objective.score
        or scorer._score_and_terms is not Objective._score_and_terms
        or scorer._score_details is not Objective._score_details
    ):
        return None
    measured = {
        key: value
        for key, value in metrics.items()
        if key not in _OBJECTIVE_METADATA_KEYS
    }
    totals, all_finite = _custom_term_totals(objective._terms(measured))
    if not all_finite:
        return None
    exact = sum(totals.values(), Fraction())
    return exact if finite_float_or_none(exact) == reported else None


def _bandit_score(metrics: Mapping[str, Any], objective: Objective) -> float | Fraction:
    """Keep the measured score exact for computing a relative observation."""
    reported = _objective_score(metrics, objective)
    if not math.isfinite(reported):
        return reported
    if type(objective) is not Objective:
        custom_score = _exact_custom_objective_score(objective, metrics, reported)
        return reported if custom_score is None else custom_score
    contributions = {
        key: product
        for key, product, _ in objective._term_products(metrics)
        if key not in _OBJECTIVE_METADATA_KEYS
    }
    measured = sum(contributions.values(), Fraction())
    # Explicit historical scores may disagree with the measurements.
    if finite_float_or_none(measured) != reported:
        return reported
    # Use the precision available to candidate tie-breaking when the exact
    # measurements still round to the recorded score.
    refined = _shared_term_delta(
        objective, dict.fromkeys(contributions, 0.0), metrics, contributions
    )
    return refined if finite_float_or_none(refined) == reported else measured


def _bandit_target(score: Any, baseline_score: float | Fraction) -> Optional[float]:
    """Return the bandit's observation: a score relative to the circuit's baseline.

    One surrogate is shared by every circuit, and raw objective scores scale
    with circuit size: pooling them lets a large circuit's scores masquerade
    as the effect of whichever strategies happened to be tried on it.  The
    relative change from the circuit's own baseline removes that offset and
    the scale, so strategy effects learned on one circuit carry over to the
    next.  Candidates or baselines without a finite score are not observed.
    """
    score_f = finite_float_or_none(score)
    reference = finite_float_or_none(baseline_score)
    if score_f is None or reference is None:
        return None
    value = score if isinstance(score, Fraction) else Fraction(score_f)
    baseline = (
        baseline_score if isinstance(baseline_score, Fraction) else Fraction(reference)
    )
    return (
        score_f
        if baseline == 0
        else finite_float_or_none((value - baseline) / abs(baseline))
    )


def _relative_delta(value: float, baseline: float) -> Optional[float]:
    """Return a change relative to the baseline magnitude when representable."""
    if baseline == 0.0:
        return None
    scale = abs(baseline)
    relative = (value - baseline) / scale
    if not math.isfinite(relative):
        # Opposite signs can overflow the subtraction even for a small ratio.
        relative = value / scale - baseline / scale
    return relative if math.isfinite(relative) else None


# Metadata the regression guard adds to the metrics it selects.
_GUARD_METADATA_KEYS = (
    "selected_by_regression_guard",
    "rejected_candidate_spec",
    "rejected_candidate_objective_score",
)
_OBJECTIVE_METADATA_KEYS = frozenset(("objective_score", *_GUARD_METADATA_KEYS))


def _guard_against_regression(
    baseline_spec: StrategySpec,
    baseline_metrics: Mapping[str, Any],
    chosen_spec: StrategySpec,
    chosen_metrics: Dict[str, Any],
    objective: Objective,
    alternatives: Sequence[Tuple[StrategySpec, Dict[str, Any]]] = (),
) -> Tuple[StrategySpec, Dict[str, Any]]:
    """Return the best candidate that does not regress, else the baseline.

    The normal optimizer is intentionally free to explore user-supplied
    candidates, but production workflows often need a safety rail: never ship a
    balanced selection whose objective is worse than the known baseline.  Scores
    are computed with the same finite-safe helper used by selection so malformed
    candidate metrics cannot bypass the guard.

    The baseline runs no mitigation, so a candidate can carry objective terms
    (``mitigated_top_prob``, ``zne_top_prob``, ``cut_parity_expval``, ...) the
    baseline cannot have.  Comparing the full sums would bill those extra
    terms as a regression (positive weights) or as an improvement (negative
    weights) whatever the circuits' shared metrics say.  The comparison
    therefore uses only the objective terms both sides contribute; with none in
    common the pair is incomparable and the candidate is kept.

    Because the chosen candidate can win on a term the comparison leaves out,
    it can regress while a lower-ranked candidate beats the baseline.  The
    ``alternatives`` -- the rest of the selection pool, best first -- are
    therefore tried in order, and the baseline is used only when every one of
    them regresses too.  A selection made here carries guard metadata naming
    the rejected top candidate.
    """
    baseline_score = _objective_score(baseline_metrics, objective)
    baseline_terms = _objective_metric_term_names(objective, baseline_metrics)

    def regresses(metrics: Mapping[str, Any]) -> bool:
        if not math.isfinite(baseline_score):
            return False
        if not math.isfinite(_objective_score(metrics, objective)):
            return True
        shared = baseline_terms & _objective_metric_term_names(objective, metrics)
        return _shared_term_delta(objective, baseline_metrics, metrics, shared) > 0

    if not regresses(chosen_metrics):
        return chosen_spec, chosen_metrics
    chosen_score = _objective_score(chosen_metrics, objective)
    guard_metadata = {
        "selected_by_regression_guard": True,
        "rejected_candidate_spec": chosen_spec.model_dump(),
        "rejected_candidate_objective_score": (
            chosen_score if math.isfinite(chosen_score) else None
        ),
    }
    for spec, metrics in alternatives:
        if not regresses(metrics):
            kept = dict(metrics)
            kept.update(guard_metadata)
            return spec, kept
    guarded_metrics = dict(baseline_metrics)
    guarded_metrics["objective_score"] = baseline_score
    guarded_metrics.update(guard_metadata)
    return baseline_spec, guarded_metrics


def _shared_term_delta(
    objective: Objective,
    baseline: Mapping[str, Any],
    selected: Mapping[str, Any],
    shared: Iterable[str],
) -> Fraction:
    """Return the second score minus the first over their common terms.

    A weighted term can round two distinct measurements to the same float.
    Subtract before multiplying, and round only the final reported delta.
    """
    if type(objective)._score_and_terms is not Objective._score_and_terms:
        # Explicitly reported contributions are already weighted. Compare
        # those values instead of recomputing the base objective's terms.
        _, baseline, _ = _diagnostic_objective_score(objective, baseline)
        _, selected, _ = _diagnostic_objective_score(objective, selected)
        weights = dict.fromkeys(baseline, 1.0)
    elif type(objective)._terms is not Objective._terms:
        # Compare the custom contributions before rounding their shared totals.
        shared_names = set(shared)

        def exact_terms(metrics: Mapping[str, Any]) -> dict[str, Fraction]:
            measured = {
                key: value
                for key, value in metrics.items()
                if key not in _OBJECTIVE_METADATA_KEYS
            }
            totals, _ = _custom_term_totals(
                (key, term)
                for key, term in objective._terms(measured)
                if key in shared_names
            )
            return totals

        first_terms = exact_terms(baseline)
        second_terms = exact_terms(selected)
        return sum(
            (second_terms[key] - first_terms[key] for key in shared_names),
            Fraction(),
        )

    else:
        weights = dict(objective._valid_weights)
    total = Fraction()
    for key in shared:
        first = _finite_comparison_value(baseline.get(key))
        second = _finite_comparison_value(selected.get(key))
        if first is not None and second is not None and first != second:
            total += Fraction(weights[key]) * (Fraction(second) - Fraction(first))
    return total


def _reportable_delta(delta: Fraction | None) -> float | None:
    """Round a change to float, without reporting nonzero underflow as a tie."""
    rounded = finite_float_or_none(delta)
    return None if rounded == 0.0 and delta else rounded


def _evaluate_candidate(
    circuit: Any,
    backend: Any,
    spec: StrategySpec,
    *,
    objective: Objective,
    execute: bool,
    shots: int,
    seed: int,
    profile: bool,
    cache_root: Optional[Path],
    backend_key: Optional[str] = "",
) -> Dict[str, Any]:
    """Compile and optionally execute one candidate strategy for one circuit.

    Returns the candidate's metrics.  Cutting, compilation, execution and
    mitigation failures are captured inside the metrics, so the candidate
    stays in the audit history but is marked infeasible.

    A twirled strategy compiles into several instances; execution splits the
    shot budget across all of them and untwirls each with its own flip map,
    because a twirl only suppresses noise averaged over its instances.
    """
    if spec.cutting and spec.max_subcircuit_qubits:
        try:
            experiment = prepare_cutting_experiment(circuit, spec.max_subcircuit_qubits)
        except Exception as e:
            # Recorded, not dropped: a silently skipped candidate is what let a
            # broken cutting integration look like "cutting simply was not
            # selected".
            log.warning(
                "Candidate is infeasible: circuit cutting failed for "
                "max_subcircuit_qubits=%s: %s",
                spec.max_subcircuit_qubits,
                e,
            )
            return _score_candidate(
                {"cutting_error": error_message(e)},
                spec,
                objective=objective,
                execute=execute,
            )
        if experiment is not None:
            return _evaluate_cut_experiment(
                experiment,
                backend,
                spec,
                objective=objective,
                execute=execute,
                shots=shots,
                seed=seed,
                profile=profile,
                cache_root=cache_root,
                backend_key=backend_key,
            )

    try:
        instances, m = _compile_cached(
            circuit,
            backend,
            spec,
            profile=profile,
            cache_root=cache_root,
            backend_key=backend_key,
        )
    except Exception as e:
        # A strategy the backend cannot compile (a circuit wider than the
        # device, an unknown layout method) is an infeasible candidate, not a
        # reason to abandon every other circuit and candidate of the run.
        log.warning("Candidate could not be compiled for this backend: %s", e)
        return _score_candidate(
            {"compile_error": error_message(e)},
            spec,
            objective=objective,
            execute=execute,
        )
    if spec.cutting:
        # The circuit already fits the subcircuit width, so it runs uncut.
        m["cut_count"] = 0

    # optional execution for mitigation or if execute=True
    if execute or spec.mthree or spec.zne:
        try:
            run = run_ensemble(
                backend,
                instances,
                m,
                shots=shots,
                seed=seed,
                mthree=spec.mthree,
                zne_factors=spec.zne_factors if spec.zne else (),
                zne_degree=spec.zne_degree,
            )
            m["raw_counts_entropy"] = _entropy_from_counts(run.counts)
            m["raw_top_prob"] = _top_prob(run.counts)
            if run.parity_error is not None:
                m["parity_error"] = run.parity_error
                m["raw_parity_expval"] = None
            else:
                m["raw_parity_expval"] = parity_expectation_value(
                    run.counts, clbits=run.parity_clbits
                )
        except Exception as e:
            m["exec_error"] = error_message(e)
        else:
            if run.mthree_error is not None:
                m["mthree_error"] = run.mthree_error
            elif run.mthree_probs is not None:
                _summarize_mitigated(
                    m,
                    run.mthree_probs,
                    "mitigated",
                    "mthree_error",
                    run.parity_clbits,
                    parity_available=run.parity_error is None,
                )
            if run.zne_realized_factors is not None:
                m["zne_realized_factors"] = run.zne_realized_factors
            if run.zne_error is not None:
                m["zne_error"] = run.zne_error
            elif run.zne_probs is not None:
                _summarize_mitigated(
                    m,
                    run.zne_probs,
                    "zne",
                    "zne_error",
                    run.parity_clbits,
                    parity_available=run.parity_error is None,
                )

    return _score_candidate(m, spec, objective=objective, execute=execute)


def _evaluate_cut_experiment(
    experiment: CuttingExperiment,
    backend: Any,
    spec: StrategySpec,
    *,
    objective: Objective,
    execute: bool,
    shots: int,
    seed: int,
    profile: bool,
    cache_root: Optional[Path],
    backend_key: Optional[str] = "",
) -> Dict[str, Any]:
    """Compile (and optionally run) every subexperiment of a cut candidate.

    A subexperiment the backend cannot compile makes the candidate infeasible
    (``compile_error``) rather than aborting the run.
    """

    def compile_subexperiment(sub: Any) -> Tuple[List[Any], Dict[str, Any]]:
        return _compile_cached(
            sub,
            backend,
            spec,
            profile=profile,
            cache_root=cache_root,
            backend_key=backend_key,
        )

    m = evaluate_cutting_experiment(
        experiment,
        backend,
        compile_subexperiment,
        execute=execute,
        shots=shots,
        seed=seed,
    )
    if "compile_error" in m:
        log.warning(
            "Candidate is infeasible: the cut subexperiments for "
            "max_subcircuit_qubits=%s could not be compiled: %s",
            spec.max_subcircuit_qubits,
            m["compile_error"],
        )
    return _score_candidate(m, spec, objective=objective, execute=execute)


def _summarize_mitigated(
    m: Dict[str, Any],
    probs: Mapping[str, float],
    prefix: str,
    error_key: str,
    clbits: Optional[tuple[int, ...]],
    *,
    parity_available: bool,
) -> None:
    """Record the top probability and any usable parity of a mitigated distribution."""
    try:
        m[f"{prefix}_top_prob"] = float(max(probs.values()) if probs else 0.0)
        m[f"{prefix}_parity_expval"] = (
            parity_expectation_value(probs, clbits=clbits) if parity_available else None
        )
    except Exception as e:
        m[error_key] = error_message(e)


def _score_candidate(
    m: Dict[str, Any], spec: StrategySpec, *, objective: Objective, execute: bool
) -> Dict[str, Any]:
    """Attach the objective score, or mark the candidate infeasible."""
    # Hard execution/mitigation failures make it infeasible for selection
    # rather than letting good compile-only metrics hide a failed runtime path.
    failure_reason = _strategy_failure_reason(m, spec, execute=execute)
    if failure_reason is not None:
        m["strategy_failed"] = True
        m["strategy_failure_reason"] = failure_reason
        m["objective_score"] = float("inf")
    else:
        measured = (
            {
                key: value
                for key, value in m.items()
                if key not in _OBJECTIVE_METADATA_KEYS
            }
            if _OBJECTIVE_METADATA_KEYS.intersection(m)
            else m
        )
        if m.get("parity_error") is not None and math.isinf(
            _derived_objective_score(measured, objective)
        ):
            m["objective_score"] = None
        else:
            score = objective.score(measured)
            m["objective_score"] = score
            if finite_float_or_none(score) is None:
                # Keep a new rejection distinct from a missing historical score.
                m["strategy_failed"] = True
                m["strategy_failure_reason"] = "no finite objective score"
    return m


def _strategy_failure_reason(
    metrics: Mapping[str, Any], spec: StrategySpec, *, execute: bool
) -> Optional[str]:
    """Return why a candidate is infeasible for selection, if applicable.

    Compilation metrics alone can look attractive even when the requested
    runtime or mitigation stage failed.  Treat those candidates as evaluated
    but infeasible so audit history remains complete while selection and the
    bandit surrogate learn only from successful end-to-end strategies.
    """
    if metrics.get("cutting_error"):
        return "cutting_failed"
    if metrics.get("compile_error"):
        return "compile_failed"
    execution_requested = execute or spec.mthree or spec.zne
    if execution_requested and metrics.get("exec_error"):
        return "execution_failed"
    if spec.mthree and metrics.get("mthree_error"):
        return "mthree_failed"
    if spec.zne and metrics.get("zne_error"):
        return "zne_failed"
    return None


def _finite_comparison_value(value: Any) -> int | float | Fraction | None:
    """Keep exact integer counts and other metrics within the finite float range."""
    converted = finite_float_or_none(value)
    if isinstance(value, np.ndarray) and value.ndim == 0 and not _has_numpy_mask(value):
        value = value[()]
    if converted is None:
        # Static loop counts can be finite integers outside the float range.
        if isinstance(value, Integral) and not isinstance(value, np.timedelta64):
            return int(value)
        return None
    if converted == 0.0:
        return converted
    exact = _exact_value(value, converted)
    return converted if exact == converted else exact


def _report_metric_deltas(
    value: int | float | Fraction | None, baseline: int | float | Fraction | None
) -> tuple[float | None, float | None]:
    """Return absolute and relative changes before narrowing precise metrics."""
    if value is None or baseline is None:
        return None, None
    if not (isinstance(value, float) and isinstance(baseline, float)):
        difference = Fraction(value) - Fraction(baseline)
        relative = difference / abs(Fraction(baseline)) if baseline else None
        return _reportable_delta(difference), _reportable_delta(relative)
    return finite_float_or_none(value - baseline), _relative_delta(value, baseline)


def _selection_metric_deltas(
    baseline: Mapping[str, Any], selected: Mapping[str, Any]
) -> Dict[str, Dict[str, int | float | None]]:
    """Compare the common compile metrics reported for a selection."""
    deltas: Dict[str, Dict[str, int | float | None]] = {}
    for key in ("depth", "two_qubit_ops", "estimated_error", "compile_time_s"):
        base_value = _finite_comparison_value(baseline.get(key))
        selected_value = _finite_comparison_value(selected.get(key))
        delta, relative_delta = _report_metric_deltas(selected_value, base_value)
        deltas[key] = {
            "baseline": (
                float(base_value) if isinstance(base_value, Fraction) else base_value
            ),
            "selected": (
                float(selected_value)
                if isinstance(selected_value, Fraction)
                else selected_value
            ),
            "delta": delta,
            "relative_delta": relative_delta,
        }
    return deltas


def _finite_samples(
    metrics: Iterable[Mapping[str, Any]], key: str
) -> List[int | float | Fraction]:
    """Preserve finite metric values within the distribution diagnostics' range.

    A missing or malformed value is left out rather than counted as ``0.0``:
    an invented zero is a data point of its own, and it drags distribution
    distances toward whichever side is missing the metric.
    """
    samples: List[int | float | Fraction] = []
    for m in metrics:
        raw = m.get(key)
        value = finite_float_or_none(raw)
        if value is None:
            continue
        if isinstance(raw, np.ndarray):
            raw = raw[()]
        if value == 0.0 and _is_nonzero_number(raw):
            continue
        exact = _exact_value(raw, value)
        samples.append(value if exact == value else exact)
    return samples


def _distribution_distances(
    first: List[int | float | Fraction], second: List[int | float | Fraction]
) -> Dict[str, float]:
    """Report each representable distance between validated finite samples."""
    distances = dict.fromkeys(("emd", "cvm", "ks"), float("nan"))
    if first and second:
        for name, measure in (("emd", emd_1d), ("cvm", cvm_1d), ("ks", ks_1d)):
            try:
                distances[name] = measure(first, second)
            except ValueError:
                # An area can exceed the float range even for finite endpoints.
                # Keep the other distances available in the report.
                pass
    return distances


def _objective_metric_term_names(
    objective: Objective, metrics: Mapping[str, Any]
) -> set[str]:
    """Return measured term names, excluding workflow-generated metadata."""
    if (
        type(objective)._terms is Objective._terms
        and type(objective)._score_and_terms is Objective._score_and_terms
    ):
        names: Iterable[str] = (key for key, _ in objective._terms(metrics))
    else:
        names = _diagnostic_objective_score(objective, metrics)[2]
    return set(names) - _OBJECTIVE_METADATA_KEYS


def _diagnostic_objective_score(
    objective: Objective, metrics: Mapping[str, Any]
) -> Tuple[Optional[float], Dict[str, float], Collection[str]]:
    """Compute a JSON-safe objective score and contributing terms.

    Unlike :meth:`Objective.score`, this helper returns ``None`` when no
    finite objective term contributes.  That distinction matters for review
    diagnostics: missing or malformed metrics should be reported as
    incomparable rather than as an accidental score of zero.
    Contribution names are retained even if a group has no finite display value.
    """
    measured = {
        key: value
        for key, value in metrics.items()
        if key not in _OBJECTIVE_METADATA_KEYS
    }
    if type(objective)._score_and_terms is Objective._score_and_terms:
        total, terms, names = objective._score_details(measured)
    else:
        total, terms = objective._score_and_terms(measured)
        names = terms.keys()
    if not names or not math.isfinite(total):
        return None, terms, names
    return total, terms, names


def _derived_objective_score(metrics: Mapping[str, Any], objective: Objective) -> float:
    """Compute a finite-safe score from metrics and objective weights."""
    derived, _, names = _diagnostic_objective_score(objective, metrics)
    if derived is not None:
        return derived
    if not names and not any(
        key not in _OBJECTIVE_METADATA_KEYS and key in metrics
        for key, _ in objective._valid_weights
    ):
        return float("nan")
    return float("inf")


_STAGE_ERROR_METRICS = (
    "cutting_error",
    "compile_error",
    "exec_error",
    "mthree_error",
    "zne_error",
)


def _is_infeasible_metrics(metrics: Mapping[str, Any] | None) -> bool:
    """Recognize failed candidates, including results saved before the flag."""
    if not isinstance(metrics, Mapping):
        return True
    # Older results stored str(exc) in stage errors, including empty messages.
    return bool(metrics.get("strategy_failed")) or any(
        isinstance(metrics.get(key), str) for key in _STAGE_ERROR_METRICS
    )


def _objective_score(metrics: Mapping[str, Any] | None, objective: Objective) -> float:
    """Return the same finite-safe selection score used by workload choice."""
    if _is_infeasible_metrics(metrics):
        return float("inf")
    assert isinstance(metrics, Mapping)

    stored = metrics.get("objective_score")
    score = finite_float_or_none(stored)
    if (
        isinstance(stored, np.ndarray)
        and stored.ndim == 0
        and stored.dtype.kind in "bO"
    ):
        stored = stored.item()
    # A legacy boolean is not a recorded score. Fall back to the weighted
    # metrics instead of letting false rank as zero.
    if isinstance(stored, (bool, np.bool_)):
        score = None
    derived = _derived_objective_score(metrics, objective)
    if score is not None:
        return float("inf") if math.isinf(derived) else score

    # Fallback: compute objective only if at least one objective-relevant
    # metric contributes a finite weighted term. This prevents malformed
    # metrics (e.g., {"depth": "bad"}) from receiving an accidental 0.0
    # score and being preferred over valid candidates.
    return derived if np.isfinite(derived) else float("inf")


# Bump when compilation output, cache keys, or artifact transport changes.
_COMPILE_CACHE_VERSION = 136


def _target_operation_key(operation: Any) -> tuple[Any, ...]:
    """Identify the operation, its parameter constraints, and any custom definition."""
    from qiskit.circuit import (
        ControlledGate,
        Gate,
        Instruction,
        Parameter,
        ParameterExpression,
        QuantumCircuit,
    )
    from qiskit.circuit.library import (
        DiagonalGate,
        HamiltonianGate,
        Isometry,
        PauliEvolutionGate,
        PermutationGate,
        UCRXGate,
        UCRYGate,
        UCRZGate,
        UnitaryGate,
    )

    from qbalance.transpile._target_operations import _standard_operation_classes

    if isinstance(operation, type):
        return operation.__module__, operation.__qualname__
    if not _preserves_operation_class(operation):
        raise TypeError("Unsupported target operation class")

    base_class = getattr(operation, "base_class", type(operation))
    params: list[Any] = []
    for param in operation.params:
        if isinstance(param, ParameterExpression) and not isinstance(param, Parameter):
            # Target formals can receive new UUIDs each time the backend is
            # resolved. QPY keeps the expression's exact arithmetic where
            # repr can round constants or show only the object address.
            symbols = {
                symbol: Parameter(symbol.name, uuid=uuid5(NAMESPACE_OID, symbol.name))
                for symbol in param.parameters
            }
            probe = QuantumCircuit(1, name="qbalance_target_parameter")
            probe.append(Instruction("parameter", 1, 0, [param.subs(symbols)]), [0])
            params.append(("parameter_expression", fingerprint_circuit(probe)))
        elif isinstance(param, np.ndarray) and not param.dtype.hasobject:
            params.append(
                (param.dtype.str, param.shape, stable_hash_bytes(param.tobytes()))
            )
        elif isinstance(
            param, (ParameterExpression, int, float, complex, str, np.number)
        ):
            params.append(repr(param))
        else:
            raise TypeError("Unsupported target operation parameter")

    key: tuple[Any, ...] = (
        base_class.__module__,
        base_class.__qualname__,
        operation.name,
        operation.num_qubits,
        operation.num_clbits,
        tuple(params),
    )
    if isinstance(operation, ControlledGate):
        # A renamed closed control can share the spelling of an open control.
        key = (*key, operation.num_ctrl_qubits, operation.ctrl_state)
    if base_class is Isometry:
        # Equal matrices on the same number of wires can require different
        # initial states on the extra wires.
        return (*key, operation.num_ancillas_zero, operation.num_ancillas_dirty)
    if base_class is PauliEvolutionGate:
        # Only the evolution time is in params. QPY also captures the
        # Hamiltonian, its synthesis settings, and any assigned definition.
        probe = QuantumCircuit(operation.num_qubits, name="qbalance_target_evolution")
        probe.append(operation, probe.qubits)
        if probe.parameters:
            probe.assign_parameters(
                {
                    symbol: Parameter(
                        symbol.name, uuid=uuid5(NAMESPACE_OID, symbol.name)
                    )
                    for symbol in probe.parameters
                },
                inplace=True,
            )
        if not cache_safe_circuit(probe):
            raise TypeError("Unsupported target Pauli evolution")
        return (*key, fingerprint_circuit(probe))
    if base_class in (DiagonalGate, UCRXGate, UCRYGate, UCRZGate):
        # Native registration matching compares the actual gate bodies.
        # Flatten the same anonymous wrappers as the compiler so a fresh
        # instance of the same target keeps its cache key.
        definition = operation.copy().definition.decompose(reps=2)
        if not cache_safe_circuit(definition):
            raise TypeError("Unsupported target operation definition")
        return (
            *key,
            getattr(operation, "rot_axes", None),
            fingerprint_circuit(definition.copy(name="qbalance_target_definition")),
        )
    # Target matching uses the definitions of native nonstandard gates too.
    uses_definition = (
        isinstance(operation, Gate)
        and base_class not in (HamiltonianGate, UnitaryGate)
        and base_class not in _standard_operation_classes()
    )
    if (
        base_class in (Gate, Instruction, ControlledGate, PermutationGate)
        or uses_definition
    ):
        if isinstance(operation, ControlledGate):
            base_gate = operation.base_gate
            key = (
                *key,
                _target_operation_key(base_gate) if base_gate is not None else None,
            )
        definition = (
            operation._definition
            if isinstance(operation, ControlledGate) or base_class is PermutationGate
            else operation.copy().definition
        )
        if definition is not None:
            if not cache_safe_circuit(definition):
                raise TypeError("Unsupported target operation definition")
            if base_class not in (Gate, Instruction, ControlledGate):
                definition = definition.copy(name="qbalance_target_definition")
            return (*key, fingerprint_circuit(definition))
    return key


def _instruction_duration_key(durations: Any) -> tuple[Any, ...]:
    """Identify a built-in Qiskit timing table, including parameter overrides."""
    from qiskit.transpiler import InstructionDurations

    # Qiskit calls get() during scheduling. A custom implementation can
    # return different durations even when all the stored mappings agree.
    if type(durations) is not InstructionDurations:
        raise TypeError("Unsupported instruction duration table")
    return (
        durations.dt,
        durations.duration_by_name,
        durations.duration_by_name_qubits,
        durations.duration_by_name_qubits_params,
    )


def _calibration_fingerprint(backend: Any) -> str:
    """Return a stable digest of reported compilation constraints and calibration.

    The noise-aware layout and ``estimated_error`` are derived from the
    backend's error rates and coherence times, which on hardware change with
    every calibration while the backend's name and spec stay the same.  Keying
    the compile cache on this digest stops yesterday's layouts and error
    estimates from being served as today's. Include backend-selected transpiler
    stages, routing and duration overrides, and legacy calibration data used
    independently of the transpiler target.
    Returns ``"none"`` when the backend exposes no relevant data and
    ``"unknown"`` when the constraints cannot be fingerprinted reliably.
    """
    items: List[Any] = []
    try:
        from qiskit.providers import BackendV2
        from qiskit.transpiler import Target

        from qbalance.transpile._dd_padding import prepare_global_target_durations

        target = getattr(backend, "target", None)
        # Use the same effective stock table as compilation. A backend
        # duration property can also delegate to the target's lookup.
        prepare_global_target_durations(target)
        if isinstance(backend, BackendV2):
            for stage in ("translation", "scheduling"):
                get_plugin = getattr(backend, f"get_{stage}_stage_plugin", None)
                if get_plugin is not None:
                    plugin_name = get_plugin()
                    if plugin_name is not None and not isinstance(plugin_name, str):
                        return "unknown"
                    items.append((f"{stage}_plugin", plugin_name))
            # The base property reads target.durations(). An override also
            # reaches preset plugins independently through PassManagerConfig.
            if (
                type(backend).instruction_durations
                is not BackendV2.instruction_durations
            ):
                items.append(
                    (
                        "backend_instruction_durations",
                        _instruction_duration_key(backend.instruction_durations),
                    )
                )
        coupling_map = getattr(backend, "coupling_map", None)
        if coupling_map is not None:
            get_edges = getattr(coupling_map, "get_edges", None)
            edges = get_edges() if callable(get_edges) else coupling_map
            # Equal-length routes can be resolved by edge insertion order.
            items.append(("coupling_map", tuple(tuple(edge) for edge in edges)))
        width = _physical_qubit_count(backend, target, strict=True)
        if width is not None:
            items.append(("physical_qubit_count", width))
        if target is not None:
            has_angle_bounds = getattr(target, "has_angle_bounds", None)
            if callable(has_angle_bounds) and has_angle_bounds():
                # Qiskit can test an angle against a bound but does not expose
                # the bounds for building a complete cache key.
                return "unknown"
            if isinstance(target, Target):
                # Custom support and routing can change independently of
                # the registrations used for the calibration digest.
                native_support = Target.instruction_supported.__get__(target)
                native_coupling = Target.build_coupling_map.__get__(target)
                if (
                    target.instruction_supported != native_support
                    or target.build_coupling_map != native_coupling
                ):
                    return "unknown"
                # Schedulers consult the effective table, which may be
                # overridden or updated independently of the registrations.
                items.append(
                    (
                        "target_instruction_durations",
                        _instruction_duration_key(target.durations()),
                    )
                )
            for attr in (
                "num_qubits",
                "dt",
                "granularity",
                "min_length",
                "pulse_alignment",
                "acquire_alignment",
                "concurrent_measurements",
            ):
                items.append((attr, getattr(target, attr, None)))
            registrations = {str(name): target[name] for name in target.operation_names}
            # BasicSwap can also derive its own graph from target registrations,
            # independently of any coupling map on the backend.
            target_edges = tuple(
                dict.fromkeys(
                    qargs
                    for properties in registrations.values()
                    for qargs in properties
                    if qargs is not None and len(qargs) == 2
                )
            )
            if target_edges:
                items.append(("target_coupling_order", target_edges))
            for name, properties in sorted(registrations.items()):
                items.append(
                    (name, _target_operation_key(target.operation_from_name(name)))
                )
                for qargs, props in sorted(
                    properties.items(), key=lambda item: repr(item[0])
                ):
                    items.append(
                        (
                            name,
                            qargs,
                            getattr(props, "error", None),
                            getattr(props, "duration", None),
                        )
                    )
            for qubit_props in getattr(target, "qubit_properties", None) or ():
                items.append(
                    tuple(
                        getattr(qubit_props, attr, None)
                        for attr in ("t1", "t2", "frequency")
                    )
                )
        else:
            basis_gates = _backend_basis_gates(backend, target, strict=True)
            if basis_gates is not None:
                items.append(("basis_gates", basis_gates))
            durations = _backend_instruction_durations(backend)
            if durations is not None:
                items.append(
                    (
                        "legacy_instruction_durations",
                        _instruction_duration_key(durations),
                    )
                )
        properties = getattr(backend, "properties", None)
        if callable(properties):
            calibration = properties()
            if calibration is not None:
                items.append(
                    ("updated", str(getattr(calibration, "last_update_date", "")))
                )
                serialize = getattr(calibration, "to_dict", None)
                if callable(serialize):
                    items.append(("legacy_calibration", serialize()))
                else:
                    if callable(getattr(calibration, "gate_error", None)):
                        # A lookup without a serializable table can change
                        # independently of the reported calibration date.
                        return "unknown"
                    qubits = getattr(calibration, "qubits", None)
                    if qubits is not None:
                        items.append(
                            (
                                "legacy_qubits",
                                [
                                    [
                                        (
                                            prop.name,
                                            prop.value,
                                            getattr(prop, "unit", None),
                                        )
                                        for prop in qubit
                                    ]
                                    for qubit in qubits
                                ],
                            )
                        )
    except Exception:
        # A failed lookup is different from a backend with no calibration
        # data. The caller cannot identify the calibration for this run.
        return "unknown"
    return stable_hash_str(repr(items)) if items else "none"


def _transpiler_plugin_fingerprint() -> str | None:
    """Identify Qiskit compiler plugins, settings, and equivalence rules."""
    equivalences = _standard_equivalences_fingerprint()
    if equivalences is None:
        return None
    plugins: list[tuple[str, str, str, str, str]] = []
    providers: dict[Distribution, tuple[str, str]] = {}
    try:
        from qiskit.transpiler.preset_passmanagers.builtin_plugins import (
            _get_trial_count,
        )

        # The built-in presets use five trials at lower optimization levels and
        # twenty at higher ones. User settings can raise them, changing seeded
        # layout and routing results even with the same compiler version.
        sabre_trials = (_get_trial_count(5), _get_trial_count(20))
        for entry in entry_points():
            if not entry.group.startswith("qiskit.transpiler.") and entry.group not in (
                "qiskit.synthesis",
                "qiskit.unitary_synthesis",
            ):
                continue
            dist = entry.dist
            if dist is None:
                return None
            if dist not in providers:
                fields = dist.metadata
                name, version = fields.get("Name"), fields.get("Version")
                if not name or not version:
                    return None
                providers[dist] = (name, version)
            plugins.append((entry.group, entry.name, entry.value, *providers[dist]))
    except (ImportError, OSError, TypeError, ValueError):
        return None
    # Keep discovery order for plugins registered under the same name.
    return stable_hash_str(
        repr(
            (equivalences, sabre_trials, sorted(plugins, key=lambda plugin: plugin[:2]))
        )
    )


_last_equivalence_fingerprint: tuple[Any, tuple[Any, ...], str] | None = None


def _standard_equivalences_fingerprint() -> str | None:
    """Identify the translation rules when the session matches the standard library."""
    global _last_equivalence_fingerprint
    try:
        from qiskit.circuit import Parameter
        from qiskit.circuit.equivalence_library import (
            SessionEquivalenceLibrary,
            StandardEquivalenceLibrary,
        )

        session = SessionEquivalenceLibrary.graph
        standard = StandardEquivalenceLibrary.graph
        nodes = session.nodes()
        edges = session.weighted_edge_list()
        if not (nodes == standard.nodes() and edges == standard.weighted_edge_list()):
            return None

        # Applications can change the two libraries together. Qiskit assigns
        # a new rule index on each registration. Rules without dependencies
        # have no graph edge carrying that index, so bypass the cache for them.
        edge_order = tuple(
            (source, destination, edge.index, edge.num_gates)
            for source, destination, edge in edges
        )
        if len({entry[2] for entry in edge_order}) != sum(
            len(node.equivs) for node in nodes
        ):
            return None
        revision = (
            tuple((node.key.name, node.key.num_qubits) for node in nodes),
            edge_order,
        )
        cached = _last_equivalence_fingerprint
        if (
            cached is not None
            and cached[0] is SessionEquivalenceLibrary
            and cached[1] == revision
        ):
            return cached[2]

        circuits = []
        bindings = []
        for node in nodes:
            rules = []
            for equivalence in node.equivs:
                circuit = equivalence.circuit.copy(name="equivalence")
                if not cache_safe_circuit(circuit):
                    return None
                # Packaged rule parameters get fresh UUIDs in every process.
                circuit.assign_parameters(
                    {
                        parameter: Parameter(
                            f"qbalance_equivalence_{position}",
                            uuid=uuid5(NAMESPACE_OID, str(position)),
                        )
                        for position, parameter in enumerate(circuit.parameters)
                    },
                    inplace=True,
                )
                circuits.append(circuit)
                rules.append(tuple(param.name for param in equivalence.params))
            bindings.append(tuple(rules))
        fingerprint = stable_hash_str(
            repr((revision, bindings, fingerprint_circuit(circuits)))
        )
        _last_equivalence_fingerprint = (
            SessionEquivalenceLibrary,
            revision,
            fingerprint,
        )
        return fingerprint
    except Exception:
        return None


def _qiskit_version() -> str:
    """Return the installed qiskit version, or ``"unknown"`` when unavailable."""
    try:
        import qiskit

        return str(getattr(qiskit, "__version__", "unknown"))
    except Exception:  # pragma: no cover - qiskit is a hard dependency
        return "unknown"


def _compile_cached(
    circuit: Any,
    backend: Any,
    spec: StrategySpec,
    profile: bool,
    cache_root: Optional[Path],
    backend_key: Optional[str] = "",
) -> Tuple[List[Any], Dict[str, Any]]:
    """Compile ``circuit`` into its instance ensemble, reusing the compile cache.

    The cache key covers the circuit (its QPY fingerprint), the backend,
    the strategy, profiling, the qiskit version and the cache format
    version. Unseeded compiles and circuits that QPY cannot faithfully
    represent bypass the cache. An unreadable entry is ignored and recompiled,
    and a failed save only logs a warning: the cache never fails a run.

    Args:
        circuit: Circuit to compile.
        backend: Backend to compile for.
        spec: Strategy to compile with.
        profile: Whether pass-level transpiler profiling is enabled.
        cache_root: Compile-cache directory; the platform cache when ``None``.
        backend_key (default: ""): Backend spec string that resolved to
            ``backend`` (``adjust`` appends calibration and compiler plugin
            fingerprints). Pass ``None`` to bypass the cache when these
            inputs cannot be fingerprinted.
            Backend display names are not unique -- every
            ``fake:generic:N:SEED`` shares one name while carrying different
            calibration data, and a device keeps its name across
            recalibrations -- so the key keeps calibration-derived metrics
            from leaking across backends and calibrations.

    Returns:
        ``(instances, metrics)`` as returned by :func:`compile_ensemble`.

    Raises:
        Exception: Whatever :func:`compile_ensemble` raises on a cache miss.
    """
    seeded = spec.seed_transpiler is not None and (
        spec.seed_suppression is not None
        or not (spec.pauli_twirling or spec.measurement_twirling)
    )
    try:
        fpr = (
            fingerprint_circuit(circuit)
            if backend_key is not None and seeded and cache_safe_circuit(circuit)
            else None
        )
    except Exception:
        # A drawing can hide gate definitions and round angle parameters.
        fpr = None
    if fpr is None:
        # Both circuit and backend must be identifiable for safe cache reuse.
        return compile_ensemble(circuit, backend=backend, spec=spec, profile=profile)
    backend_name = backend_display_name(backend)
    backend_id = f"{backend_key}|{backend_name}"
    # The toolchain is part of the key: a different qiskit transpiles the same
    # inputs differently, and a qbalance compile-pipeline change alters what
    # compile_ensemble returns.  Without it a stale entry keeps being served --
    # silently -- as if it had been produced by the running code.
    toolchain = f"cache=v{_COMPILE_CACHE_VERSION}|qiskit={_qiskit_version()}"
    key = f"{toolchain}:{backend_id}:{fpr}:{spec.model_dump_json()}:profile={profile}"
    key_hash = stable_hash_str(key)
    try:
        entry = get_entry(key_hash, root=cache_root)
    except (OSError, RuntimeError) as e:
        # Cache root discovery can fail even when compilation can proceed.
        log.warning("Could not locate the compile cache: %s", e)
        return compile_ensemble(circuit, backend=backend, spec=spec, profile=profile)
    try:
        hit = load_compiled_ensemble(entry)
        if hit is not None:
            instances, metrics = hit
            expected = _twirl_instance_count(spec)
            recorded = metrics.get("twirl_instances", 1)
            if (
                type(recorded) is not int
                or recorded != expected
                or len(instances) != expected
            ):
                raise ValueError("circuit count does not match the requested ensemble")
            if "measurement_flip_maps" not in metrics and (
                expected > 1
                or spec.measurement_twirling
                and "measurement_flip_map" not in metrics
            ):
                # Execution otherwise assumes an unflipped single instance
                # or rejects a multi-instance ensemble after loading it.
                raise ValueError(
                    "missing measurement flip maps for the requested ensemble"
                )
            for instance, flips in zip(
                instances, instance_flip_maps(metrics, expected), strict=True
            ):
                if not flips:
                    continue
                if not spec.measurement_twirling:
                    raise ValueError(
                        "unexpected flips with measurement twirling disabled"
                    )
                measured_slots = {
                    instance.find_bit(bit).index
                    for entry in instance.data
                    if _is_measurement(entry.operation)
                    for bit in entry.clbits
                }
                if not measured_slots.issuperset(flips):
                    raise ValueError(
                        "measurement flip map refers to an unmeasured slot"
                    )
    except Exception as e:
        # An entry left corrupt by an interrupted run (or written by an
        # incompatible qiskit) must not abort this one; recompiling is always
        # correct, and the next save overwrites the bad entry.
        log.warning("Ignoring unreadable compile-cache entry %s: %s", entry.dir, e)
        hit = None
    if hit is not None:
        cached_instances, cached_m = hit
        return cached_instances, cached_m

    instances, m = compile_ensemble(
        circuit, backend=backend, spec=spec, profile=profile
    )
    try:
        if all(
            cache_safe_circuit(instance, for_storage=True) for instance in instances
        ):
            save_compiled(entry, instances, m)
    except Exception as e:
        # The cache only saves work.  A read-only cache root, a full disk, or a
        # circuit QPY cannot serialize must not fail the adjustment run.
        log.warning("Could not write compile-cache entry %s: %s", entry.dir, e)
    return instances, m


def _choose(
    evals: List[Tuple[StrategySpec, Dict[str, Any]]],
    pareto: bool,
    objective: Objective,
) -> Tuple[StrategySpec, Dict[str, Any]]:
    """Return the selected candidate: the first of :func:`_rank_candidates`.

    Args:
        evals: Evaluated ``(spec, metrics)`` pairs, in evaluation order.
        pareto: Restrict the choice to the Pareto front.
        objective: Objective whose score orders the candidates.

    Returns:
        The best feasible ``(spec, metrics)``.

    Raises:
        RuntimeError: If no candidate was evaluated, or none is feasible.
    """
    return _rank_candidates(evals, pareto=pareto, objective=objective)[0]


def _rank_candidates(
    evals: List[Tuple[StrategySpec, Dict[str, Any]]],
    pareto: bool,
    objective: Objective,
) -> List[Tuple[StrategySpec, Dict[str, Any]]]:
    """Return the selection pool, best objective score first.

    The pool is every feasible candidate, or the Pareto front of them with
    ``pareto=True``. Rounded ties supported by the measured objective terms
    are resolved before rounding. Remaining ties keep the order of ``evals``.

    Raises:
        RuntimeError: If no candidate was evaluated, or none is feasible.
    """
    if not evals:
        raise QBalanceError("No candidate strategies were successfully evaluated")

    scored = [
        (spec, metrics, _objective_score(metrics, objective)) for spec, metrics in evals
    ]
    feasible_evals = [trial for trial in scored if math.isfinite(trial[2])]
    if not feasible_evals:
        raise QBalanceError(
            "No feasible candidate strategies were successfully evaluated"
            + _describe_failures(evals, objective)
        )

    # sampling_overhead is an axis too: without it a cut candidate's shallower
    # subexperiments dominate -- and drop from the front -- every uncut
    # candidate, leaving the objective no uncut option to prefer even when its
    # overhead makes the cut the worse choice.  Uncut candidates report 1.0.
    pareto_keys = ("depth", "two_qubit_ops", "estimated_error", "sampling_overhead")

    pool = feasible_evals
    if pareto:
        # Pareto on key metrics, then tie-break by objective_score.
        # Failed or otherwise incomparable candidates are filtered before
        # Pareto construction so invalid low metric values cannot dominate
        # feasible work.
        front_idx = pareto_front(
            [(spec, metrics) for spec, metrics, _ in feasible_evals], keys=pareto_keys
        )
        pool = [feasible_evals[i] for i in front_idx]

    return _order_by_objective(
        ((score, metrics, (spec, metrics)) for spec, metrics, score in pool), objective
    )


_RankedItem = TypeVar("_RankedItem")


def _order_by_objective(
    entries: Iterable[Tuple[float, Mapping[str, Any], _RankedItem]],
    objective: Objective,
) -> List[_RankedItem]:
    """Order entries by their score, refining supported ties before rounding."""
    ranked: List[_RankedItem] = []
    score_key = itemgetter(0)
    for score, group in groupby(sorted(entries, key=score_key), key=score_key):
        tied = list(group)
        exact: list[Fraction | None] = []
        if math.isfinite(score) and len(tied) > 1:
            if type(objective) is Objective:
                diagnostics = [
                    _diagnostic_objective_score(objective, metrics)
                    for _, metrics, _ in tied
                ]
                if all(
                    measured_score == score or (score == 0.0 and not measured)
                    for measured_score, _, measured in diagnostics
                ):
                    # Missing terms contribute zero to selection even when the
                    # diagnostic score is null because nothing was measured.
                    exact = [
                        _shared_term_delta(
                            objective, dict.fromkeys(measured, 0.0), metrics, measured
                        )
                        for (_, metrics, _), (_, _, measured) in zip(tied, diagnostics)
                    ]
            else:
                exact = [
                    _exact_custom_objective_score(objective, metrics, score)
                    for _, metrics, _ in tied
                ]
        # Refine only ties supported by the measured terms of every candidate.
        if exact and None not in exact:
            tied = [
                candidate
                for _, candidate in sorted(
                    zip(exact, tied, strict=True), key=itemgetter(0)
                )
            ]
        ranked.extend(item for _, _, item in tied)
    return ranked


def _describe_failures(
    evals: List[Tuple[StrategySpec, Dict[str, Any]]], objective: Objective
) -> str:
    """Summarize why evaluated candidates were infeasible, for error messages.

    Without it, a run where every candidate failed the same way -- executing a
    circuit that has no measurements, say -- reports only that nothing was
    feasible, leaving the user to guess at the cause.
    """
    parity_terms = {
        key
        for key, _ in objective._valid_weights
        if key in {"raw_parity_expval", "mitigated_parity_expval", "zne_parity_expval"}
    }
    reasons: Dict[str, str] = {}
    for _, metrics in evals:
        if not isinstance(metrics, Mapping):
            continue
        reason = str(
            metrics.get("strategy_failure_reason") or "no finite objective score"
        )
        detail = next(
            (str(metrics[key]) for key in _STAGE_ERROR_METRICS if metrics.get(key)),
            "",
        )
        if not detail and any(
            key in metrics and metrics[key] is None for key in parity_terms
        ):
            detail = str(metrics.get("parity_error") or "")
        reasons[reason] = reasons.get(reason) or detail
    if not reasons:
        return ""
    parts = [
        f"{reason} ({detail})" if detail else reason
        for reason, detail in sorted(reasons.items())
    ]
    return ": " + "; ".join(parts)


def _entropy_from_counts(counts: Dict[str, int]) -> float:
    """Return the Shannon entropy, in bits, of the outcome frequencies in ``counts``."""
    observed = [count for count in counts.values() if count > 0]
    if len(observed) < 2:
        return 0.0

    shots = sum(observed)
    exact_sum = False
    terms = []
    for count in observed:
        if 2 * count > shots:
            # Use the other outcomes' count directly so this contribution
            # survives when the dominant probability rounds to one.
            remaining = shots - count
            relative_tail = remaining / count
            correction = (
                math.log1p(relative_tail) / relative_tail if relative_tail else 1.0
            )
            terms.append((remaining, correction * math.log2(math.e)))
        else:
            probability = count / shots
            if probability < float_info.min:
                exact_sum = True
                # Move the ratio into normal range before taking its logarithm.
                shift = shots.bit_length() - count.bit_length()
                log_factor = shift - math.log2((count << shift) / shots)
            else:
                log_factor = -math.log2(probability)
            terms.append((count, log_factor))

    if exact_sum:
        # Round only after adding terms that may be below the float range alone.
        return float(
            sum((count * Fraction(factor) for count, factor in terms), Fraction())
            / shots
        )
    return math.fsum((count / shots) * factor for count, factor in terms)


def _top_prob(counts: Dict[str, int]) -> float:
    """Return the frequency of the most common outcome in ``counts`` (0 when empty)."""
    shots = sum(counts.values()) or 1
    return float(max(counts.values()) / shots) if counts else 0.0
