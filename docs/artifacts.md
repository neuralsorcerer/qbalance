# Artifacts and reports

## Dataset layout

A qbalance dataset directory contains an index and circuit artifacts:

```text
<dataset_root>/
  qbalance_dataset.json
  <circuit>.qpy
  <other-circuit>.qpy
```

Each index record contains:

- `name`: circuit identifier,
- `artifact`: relative artifact path,
- `format`: `"qpy"` (what `save_dataset` writes) or `"qasm"`,
- `metadata`: optional JSON metadata,
- `artifact_sha256`: optional SHA-256 digest for an unscheduled QPY artifact.

When a QPY circuit is scheduled, its version 2 index record stores `schedule` with the instruction start times, circuit duration, time unit, and `qpy_sha256`. `CircuitDataset.load_circuits()` verifies the exact QPY bytes it deserializes against the recorded digest. Workload saves verify the copied QPY bytes before publication and retain the digest in the copied index. Older indexes without either digest still load.

Create datasets programmatically with `qbalance.save_dataset(...)` and load them with `qbalance.load_dataset(...)` or `qbalance.load_data("tiny")`.

Dataset, workload, and CLI compilation outputs are assembled in sibling directories before publication. On filesystems that support atomic exchange, overwriting an existing directory keeps the destination visible throughout publication. With the portable backup and rename path, the destination can briefly be absent during an overwrite.

Dataset objects returned by `load_dataset()` or `save_dataset()` and their splits track the directory and index they came from. Circuit reads and workload exports raise an error when they detect that the source has been replaced. Reload the dataset after replacement. `load_balanced_workload()` also checks for replacement while reading the results and dataset index.

## QPY circuit artifacts

`qbalance.load_qpy_circuits(path)` loads every circuit in a standalone QPY file, including compiled ensembles. It restores the original delay units, labels, and bindable durations recorded by QBalance. It also rebuilds parameter bindings that the Rust QPY reader omits for annotated operations. The dataset loader restores schedule timing from the dataset index when available.

When saving with the legacy Python QPY writer, QBalance preserves operand order in compound subtraction, division, and exponentiation. Those expressions can also be read and bound by plain Qiskit QPY readers.

For Python QPY v14 and v15, QBalance writes symbolic substitutions and partial numeric bindings as ordinary expression records. It saves fully bound values as scalars. Plain Qiskit QPY readers can bind the remaining parameters using their original identities. If rewriting fails, QBalance keeps the original replay only when the current reader recovers the same expression and parameters. Otherwise it reports a serialization error.

For Rust QPY v17 and v18, QBalance saves vector-backed loop indices as temporary standalone parameters. When loading through the Rust QPY reader, `qbalance.load_qpy_circuits()` and the dataset loader restore the original vector element and its loop scope. Plain Qiskit loads and older Python readers retain the temporary loop parameter.

When saving with the Rust QPY writer, QBalance records labels in the circuit metadata for CX, CY, CZ, CH, CS, CSdg, CSX, CSwap, CCX, CCZ, C3X, and C3SX when at least one control is open. It records C4X labels for every control state. QBalance loaders restore the gate type, label, and control state, including inside control-flow blocks and custom definitions. Plain Qiskit readers use the original control states and leave the recorded labels in metadata. QBalance can also recover native labels on these gates in supported QPY v13 through v18 artifacts.

In historical QPY v13 artifacts, QBalance restores legacy `c_if` conditions as `IfElseOp` instructions for these controlled gates, CRX, CRY, CRZ, CPhase, CU, CU1, CU3, MCPhase, MCU1, and standard one-qubit unitary gates such as X, H, RZ, and U. The gate inside the branch retains its original parameters, control state, qubit order, and any label. The condition uses the original classical bit or register and comparison value. QBalance also restores the saved control masks of MCPhase, MCU1, and MCX when loading QPY v13 through v17 with the Python reader.

QBalance records the types, ownership, and positions of ancilla wires and registers, including those used by a transpilation layout. `qbalance.load_qpy_circuits()` and the dataset loader restore this information. When a QPY writer cannot represent the ancillas directly, a plain Qiskit reader sees ordinary quantum wires in the same positions. Older files may lack the information needed to restore the original ancillas.

These restorations also apply inside annotated base instructions and user-defined controlled gates. Open-controlled gates retain their control state. Delays used directly as an annotation base may appear as temporary instructions to plain QPY readers. The QBalance loader restores them as delays. A control-flow operation used directly as the base of a wrapper raises an error when saving with Rust QPY. Control flow inside a wrapped instruction's definition is supported.

Plain Qiskit QPY readers see concrete non-tick delays as native duration expressions. Use the qbalance reader for unbound delays, or bind their parameters before exporting for use with plain Qiskit. Older artifacts whose writer discarded units need to be regenerated from the original circuits to recover those units.

## Balanced workload output

`BalancedWorkload.save(out_dir, overwrite=False)` writes:

```text
<out_dir>/
  dataset/
    qbalance_dataset.json
    <copied artifacts>
  results.json
  summary.txt
```

The copied `dataset/` holds exactly the workload's own records: its index is written from them rather than copied from the source, so a workload adjusted on one half of a `split()` saves and reloads cleanly.

Exports disambiguate copied filenames that differ only in case or Unicode normalization. They also assign safe names to files with Windows-incompatible characters, trailing periods or spaces, or reserved device names. The copied index records the resulting names.

`results.json` includes:

- `backend_spec`,
- `objective`: objective weights,
- `selections`: selected strategy specs and metrics per circuit. When `allow_regression=False` rejects the top candidate (falling back to the best non-regressing candidate, or to the baseline when every candidate regresses), the selected metrics include guard metadata such as `selected_by_regression_guard`, `rejected_candidate_spec`, and `rejected_candidate_objective_score`;
- `baseline_metrics`: baseline strategy metrics per circuit (compile metrics, plus execution metrics when `execute=True`),
- `selection_diagnostics`: derived per-circuit baseline-vs-selected diagnostics,
- `candidate_rankings`: derived per-circuit objective-ranked candidate leaderboards,
- `evaluation_history`: every evaluated candidate strategy and metrics per circuit, in evaluation order.

A minimal shape is:

```json
{
  "backend_spec": "fake:generic:5",
  "objective": {"depth": 1.0},
  "selections": {
    "bell": {"spec": {"optimization_level": 1}, "metrics": {"depth": 3}}
  },
  "baseline_metrics": {"bell": {"depth": 4}},
  "selection_diagnostics": {
    "bell": {
      "baseline_objective_score": 4.0,
      "selected_objective_score": 3.0,
      "objective_delta": -1.0,
      "comparable_objective_terms": ["depth"],
      "objective_improved": true,
      "objective_terms": {
        "baseline": {"depth": 4.0},
        "selected": {"depth": 3.0}
      },
      "evaluated_candidates": 2,
      "metric_deltas": {
        "depth": {
          "baseline": 4.0,
          "selected": 3.0,
          "delta": -1.0,
          "relative_delta": -0.25
        }
      }
    }
  },
  "candidate_rankings": {
    "bell": [
      {
        "original_index": 1,
        "spec": {"optimization_level": 1},
        "objective_score": 3.0,
        "selection_score": 3.0,
        "objective_terms": {"depth": 3.0},
        "selected": true,
        "rank": 1
      },
      {
        "original_index": 0,
        "spec": {"optimization_level": 0},
        "objective_score": 5.0,
        "selection_score": 5.0,
        "objective_terms": {"depth": 5.0},
        "selected": false,
        "rank": 2
      }
    ]
  },
  "evaluation_history": {
    "bell": [
      {"spec": {"optimization_level": 0}, "metrics": {"depth": 5}},
      {"spec": {"optimization_level": 1}, "metrics": {"depth": 3}}
    ]
  }
}
```

`BalancedWorkload.to_download(zip_path, overwrite=False)` creates a ZIP bundle containing the same saved workload layout. The export protects the source dataset index and circuit artifacts even when `overwrite=True`. File modification times outside the ZIP range are stored at the nearest supported date.

Both write their output under a temporary name beside the destination and move it into place only once it is complete, so a failed save or export leaves an existing one intact; `save_dataset` and `qbalance compile` do the same.

`results.json`, the matrix JSON, and the `meta.json` of `qbalance compile` are strict JSON that any parser accepts: a non-finite number is written as `null`, never as a bare `NaN` or `Infinity`. The one such value a run normally produces is the `objective_score` of an infeasible candidate, which is $+\infty$ in memory; its `strategy_failed` flag still marks it, so a reloaded workload ranks and diagnoses exactly as the one that was saved.


Selection diagnostics are JSON-safe and finite-aware:

- `baseline_objective_score` and `selected_objective_score` show the sum of finite weighted terms for each feasible result. A failed result or one without finite terms has a `null` score. `objective_delta` uses only the terms both feasible results report and is `null` when they cannot be compared.
- `objective_improved` is `true` when the selection is no worse than the baseline (`objective_delta <= 0`, so a tie counts, as it does for the regression guard), `false` when it is worse, and `null` when the baseline and selected scores cannot be compared.
- `objective_terms` records each finite weighted objective contribution used in the score.
- `metric_deltas` contains `baseline`, `selected`, `delta`, and `relative_delta` values for common compile metrics; invalid or non-finite inputs become `null`.

Candidate rankings are derived from `evaluation_history` and are also JSON-safe:

- entries use the same objective ordering as final strategy selection, including the exact weighted tie-break for supported rounded scores. Remaining ties place the selected candidate first and follow `original_index`.
- `objective_score` is the diagnostic score recomputed from finite weighted objective terms;
- `selection_score` mirrors selection semantics, including a valid stored `metrics["objective_score"]` when available, and becomes `null` for incomparable candidates;
- `objective_terms` records the finite weighted terms used for the diagnostic score;
- `selected` marks the row matching the saved selected strategy and metrics; it ranks first unless the regression guard or `pareto=True` chose it (the Pareto front ignores objective terms outside its four metrics, so a candidate off the front can score better);
- when `allow_regression=False` chooses the baseline and that baseline was not in `evaluation_history`, `candidate_rankings` includes one synthetic selected baseline row with `original_index: null` so consumers can still identify the final selection exactly once.

Reload a saved workload directory with `qbalance.load_balanced_workload(out_dir)`. The loader expects the directory layout above (not the ZIP file itself), reconstructs the `BalancedWorkload`, and validates that selections, baseline metrics, and evaluation-history entries refer only to circuits in the copied dataset. `selection_diagnostics` and `candidate_rankings` are derived metadata and are recomputed by `BalancedWorkload.selection_diagnostics()` and `BalancedWorkload.candidate_rankings()` after loading, so older artifacts that omit them still load. Older artifacts that omit `evaluation_history` or set it to `null` also still load, with an empty history mapping. Extract a ZIP bundle first if you need to reload a download archive.

```python
from qbalance import load_balanced_workload

balanced = load_balanced_workload("./balanced")
print(balanced.summary())
```

## Matrix JSON

`run_matrix(...)` and `qbalance matrix` write:

```json
{
  "version": 1,
  "metadata": {
    "dataset_dir": "./circuits",
    "backends": ["fake:generic:5"],
    "execute": false,
    "shots": 1024,
    "seed": 0,
    "profile": false
  },
  "results": [
    {
      "circuit": "bell",
      "backend": "fake:generic:5",
      "strategy": {"optimization_level": 1},
      "metrics": {"depth": 3}
    }
  ]
}
```

The top-level `metadata` records the dataset path, backend specs, execution and profiling flags, shot count, and seed. `results` contains one row per backend, circuit, and strategy combination.

With `execute=True`, uncut rows include `counts`, `shots`, and `raw_parity_expval`. M3 can add `mthree_probs` and `mitigated_parity_expval`. ZNE can add `zne_probs`, `zne_realized_factors`, and `zne_parity_expval`. These parity values use `parity_clbits` when present, a list of classical bit indices counted from the right of an outcome. An empty list means no measurement outputs remain. Cut rows include the reconstructed `cut_parity_expval` and `cut_shots_total`.

Rows record failures as `compile_error`, `cutting_error`, `exec_error`, `mthree_error`, or `zne_error`. An error during mitigation preserves the raw counts.

## Reports

Markdown reports are always available:

```bash
python -m qbalance report ./matrix.json --out ./report
```

HTML reports require report extras:

```bash
pip install "qbalance[report]"
python -m qbalance report ./matrix.json --out ./report --html
```

The report layer groups matrix rows per backend and per strategy label and shows, for each, the means of depth, two-qubit operation count, estimated error, and compile time over its trials, sorted by mean depth and then mean two-qubit count. Each row also shows `failed trials` (`k/n`): how many of its trials recorded `compile_error`, `cutting_error`, `exec_error`, `mthree_error`, or `zne_error`. A failed execution or mitigation keeps its compile metrics, so this column is what distinguishes it from a successful row.
