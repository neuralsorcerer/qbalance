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
- `artifact_sha256`, an optional SHA-256 digest for a QPY or QASM artifact.

When a QPY circuit is scheduled, its version 2 index record stores `schedule` with the instruction start times, circuit duration, time unit, and `qpy_sha256`. `CircuitDataset.load_circuits()` verifies the exact artifact bytes it deserializes against any recorded digest. Workload saves verify the copied bytes before publication and retain the digest in the copied index. Older indexes without either digest still load.

Schedule validation checks delays and boxes with known durations for overlaps and overruns. With zero or default classical-write latency, measurements into the same classical bit must start in circuit order. Validation uses Qiskit's device-tick rounding for delay expressions and can leave stretch-dependent durations unresolved. A captured schedule is invalidated by edits to box durations, loop indices, branch conditions, switch selectors or case labels, and classical store operands. Editing gate parameters also invalidates a schedule when the selected duration table has parameter-specific calibrations for that operation and wire.

The dataset loader supports index versions 1 and 2. An index without a version is read as version 1.

JSON objects in saved artifacts must have unique keys. Dataset SHA-256 digests accept uppercase and lowercase hexadecimal digits.

QASM programs with custom `include` references need those files on Qiskit's include path when reloading. Dependency tracking covers both single-quoted and double-quoted paths. Dataset loading, workload adjustment and export, matrix evaluation, and CLI compilation use the original working directory for the caller-directory part of that search. CLI compilation, matrix export, and workload export protect the evaluated dataset's includes if its directory link moves. Publication also guards dangling dataset and QASM include links whose targets would be created by the export. Each digest covers the artifact it identifies.

Create datasets programmatically with `qbalance.save_dataset(...)` and load them with `qbalance.load_dataset(...)` or `qbalance.load_data("tiny")`.
Dataset saving captures the sequence of circuits and copies the supplied record metadata before serializing the first circuit. `CircuitDataset.load_circuits()` uses the records and root taken at the start of the read.

Dataset, workload, and CLI compilation outputs are assembled in sibling directories before publication. If the requested parent path points to a different directory before publication, the operation fails and removes its staged output. On filesystems that support atomic exchange, overwriting an existing directory keeps the destination visible throughout publication. With the portable backup and rename path, the destination can briefly be absent during an overwrite.

Dataset objects returned by `load_dataset()` or `save_dataset()` and their splits track the directory and index they came from. Circuit reads and workload exports raise an error when they detect that the source has been replaced. Reload the dataset after replacement. `load_balanced_workload()` also checks for replacement while reading the results and dataset index.

## QPY circuit artifacts

QPY export rejects circuit metadata whose keys collide when encoded as JSON. This also applies to metadata on nested circuit definitions and control-flow blocks.

`qbalance.load_qpy_circuits(path)` loads every circuit in a standalone QPY file, including compiled ensembles. It restores the original delay units, labels, and bindable durations recorded by QBalance. It also rebuilds parameter bindings that the Rust QPY reader omits for annotated operations. QBalance preserves valid schedules on nested circuits in QPY metadata, including control-flow bodies, custom definitions, and circuit-valued arguments. Standalone files from `qbalance compile` also retain the schedule of each compiled instance. The dataset loader restores top-level schedule timing from the dataset index when available. Dataset, cache, and QPY schedules also retain classical write and conditional latencies when the scheduler records them.

When saving with the legacy Python QPY writer, QBalance preserves operand order in compound subtraction, division, and exponentiation. Those expressions can also be read and bound by plain Qiskit QPY readers.

For Python QPY v14 and v15, QBalance writes symbolic substitutions and partial numeric bindings as ordinary expression records. It also rewrites legacy gradient records that still refer to parameters removed by differentiation. Fully bound values are saved as scalars. Python QPY readers can bind the remaining parameters using their original identities. If rewriting fails, QBalance keeps the original replay only when the current reader recovers the same expression and parameters. Otherwise it reports a serialization error.

QBalance loads QPY v14 through v16 with the Python reader to preserve the real and imaginary components of complex constants in parameter expressions. For QPY v13, v17, and v18, QBalance repairs complex operands in recognized replay records before loading them with an affected Rust reader. If QBalance cannot inspect the entire file, it raises a repair error when an affected operand appears during the scan or in the native reader's result. Exports to native QPY v17 and v18 reject affected expressions to keep the resulting artifacts readable by plain Qiskit. The workload compilation cache bypasses circuits with those expressions. Plain complex instruction arguments use a separate representation.

For Rust QPY v17 and v18, QBalance saves vector-backed loop indices as temporary standalone parameters. When loading through the Rust QPY reader, `qbalance.load_qpy_circuits()` and the dataset loader restore the original vector element and its loop scope, including vector sizes attached to individual uses of the binder. Plain Qiskit loads and older Python readers retain the temporary loop parameter.

NumPy integer loop indices that fit the signed 64-bit range are stored as ordinary QPY integers. QBalance restores their NumPy scalar types and repairs legacy Python QPY indices stored as zero-dimensional integer arrays.

When a loop's `range` fields exceed signed 64-bit limits, QBalance can use an equivalent range within those limits or a tuple with up to two signed 64-bit indices. Plain Qiskit reads the same iteration sequence. QBalance restores the original `start`, `stop`, and `step`.

For QPY v18, QBalance preserves elements from resized parameter vectors that share a root identity, including different sizes attached to separate uses of the same element. Plain Qiskit readers see standalone parameters with the original UUIDs. One parameter continues to bind every visible use of the same element. QBalance restores the vector size at each use.

When saving with the Rust QPY writer, QBalance records labels in the circuit metadata for CX, CY, CZ, CH, CS, CSdg, CSX, CSwap, CCX, CCZ, C3X, and C3SX when at least one control is open. It records C4X labels for every control state. QBalance loaders restore the gate type, label, and control state, including inside control-flow blocks and custom definitions. Plain Qiskit readers use the original control states and leave the recorded labels in metadata. QBalance can also recover native labels on these gates in supported QPY v13 through v18 artifacts.

In historical QPY v13 artifacts, QBalance restores legacy `c_if` conditions as `IfElseOp` instructions for these controlled gates, CRX, CRY, CRZ, CPhase, CU, CU1, CU3, MCPhase, MCU1, and standard one-qubit unitary gates such as X, H, RZ, and U. The gate inside the branch retains its original parameters, control state, qubit order, and any label. The condition uses the original classical bit or register and comparison value. QBalance also restores the saved control masks of MCPhase, MCU1, and MCX when loading QPY v13 through v17 with the Python reader.

For QPY versions before 18, QBalance uses typed expressions for affected classical register references when the register has an empty name or a name that starts with a NUL character. This covers conditions, switch selectors, and registers used directly or in tuples as instruction arguments. Plain Qiskit reads the typed expressions, and QBalance restores the original register references. QBalance records UTF-8 byte lengths for non-ASCII register names in classical expressions written through Python QPY. Historical files with ambiguous references or incorrect name lengths may need to be regenerated from the source circuits.

QBalance writes `IfElseOp` and `WhileLoopOp` register comparisons above the signed 64-bit limit as Boolean comparisons of the register bits. A comparison above the register's range evaluates to false in the exported expression. QBalance loaders restore the original register and integer comparison tuple, including from older files using typed equality expressions.

For switch labels above the signed 64-bit limit, QBalance stores equivalent native control flow. Register targets use Boolean comparisons of the register bits. Computed targets use a selector that maps the original comparisons to small case numbers. The QBalance loader restores the original target, case groups, and labels.

QBalance records the types, ownership, and positions of ancilla wires and registers, including those used by a transpilation layout. `qbalance.load_qpy_circuits()` and the dataset loader restore this information. When a QPY writer cannot represent the ancillas directly, a plain Qiskit reader sees ordinary quantum wires in the same positions. Older files may lack the information needed to restore the original ancillas.

Transpilation layouts also retain their register memberships and output-wire order on circuits without ancillas. When native QPY cannot represent a layout, as with sparse physical positions, QBalance stores it separately and restores it on load.

These restorations also apply inside annotated base instructions and user-defined controlled gates. Open-controlled gates retain their control state. Delays used directly as an annotation base may appear as temporary instructions to plain QPY readers. The QBalance loader restores them as delays. When Qiskit retains a physical delay’s integer magnitude beyond QPY’s signed 64-bit range, the export records the exact magnitude in metadata. A control-flow operation used directly as the base of a wrapper raises an error when saving with Rust QPY. Control flow inside a wrapped instruction's definition is supported.

QBalance preserves the names, metadata, and parameter bindings of circuits used as instruction arguments. It also preserves authored names of control-flow bodies and custom definitions that the Rust reader otherwise replaces. Native QPY exports wrap direct circuit arguments in temporary tuples when the Rust reader would interpret the argument list as control-flow blocks. QBalance unwraps those tuples on load. It also recovers direct arguments from supported stock QPY files that trigger the same reader failure. Metadata or names omitted by the original writer cannot be recovered.

QBalance preserves explicit empty instruction labels, including inside nested circuits and annotations. It also preserves authored names on native instructions, including measurements, resets, delays, and control-flow operations. Plain Qiskit readers use the native names for these operations.

Measurements and resets reconstructed by QBalance keep their authored names through circuit copies and DAG conversions. Dataset replay also restores their labels, wire mappings, and any saved circuit schedule.

QBalance preserves exact integer and Boolean arguments of ordinary custom gates and instructions, along with standard NumPy numeric scalar types. It restores integers that native QPY would convert to floating point. For generic instructions, integers outside the signed 64-bit range appear as hexadecimal strings to plain Qiskit readers. QBalance loaders recover the exact integers, including inside tuples and annotations. NumPy `longlong` and `ulonglong` values use a one-element integer array that plain Qiskit can read exactly. QBalance restores the corresponding scalar type. Finite extended-precision NumPy floats use an exact binary significand and exponent stored as text in custom instruction arguments. The loader restores them exactly on hosts that can represent the saved value.

List arguments on ordinary custom gates and instructions appear as tuples to plain Qiskit readers. QBalance loaders restore the original list and tuple nesting, including nested circuits and scalar arguments.

For ordinary custom `Gate` parameters, QBalance stores out-of-range integers and extended-precision real values in metadata so stock readers can keep using a numeric binary64 parameter. QBalance restores the exact authored parameter, including signed zero and infinity.

When writing Rust QPY, QBalance wraps direct one-element NumPy numeric array arguments and integer alias carriers in tuples. Direct `int64` and `uint64` arguments that would round in binary64 also use this carrier. The tuples preserve the array shape, dtype, and value for plain Qiskit. Direct Python integers within the signed 64-bit range that would round in binary64 appear in single-element tuples in generic instructions. QBalance loaders unwrap these carriers on replay. The text representation for `longdouble` and `clongdouble` preserves finite components, signed zeros, and signed infinities.

Extended NumPy NaNs retain their sign, payload, and quiet or signaling form on binary64, x87, and binary128 formats. Replay requires the destination format to fit the payload.

Circuit fingerprints ignore unused x87 storage padding in extended-precision real and complex NumPy array arguments.

QBalance stores the register widths of arithmetic adders and multipliers and the piecewise parameters of linear amplitude function gates. It also preserves Boolean gate flags, exact XOR masks, comparator thresholds and directions, weighted sums, and quadratic form coefficients. A `LinearFunction` constructed from a circuit retains both its captured matrix and its original circuit. QBalance restores the base gate, control state, target count, and label of multi-controlled multi-target gates. Rotation vector gates retain their Euler decomposition basis, and Mølmer–Sørensen gates retain scalar and matrix interaction angles. When reading stock QPY v17 on Qiskit 2.4, QBalance also restores Pauli product measurements and bindable Pauli product rotations.

QBalance preserves assigned decompositions for matrix-only `LinearFunction`, `DiagonalGate`, and `PermutationGate`. Plain Qiskit reads the saved decomposition in an ordinary instruction. QBalance restores the gate type and parameters.

Exported multi-controlled multi-target gates include a decomposition that plain Qiskit can execute, including when a bound base gate uses a QBalance carrier. QBalance restores the original base gate and keeps the outer definition lazy when it was lazy before export.

For QPY versions 14 through 16, QBalance stores sparse observable Pauli evolution operators as exact arrays with their synthesis settings. Use the QBalance loader to reconstruct those gates. For QPY v17, QBalance translates the sparse observable lengths recorded by the writer into the format the local Qiskit reader expects.

Lie–Trotter evolution retains the setting that allows reordering Hamiltonian terms. Where Qiskit supports the operator in native QPY, plain Qiskit readers also restore this setting.

QBalance preserves the `MatrixExponential` strategy on Pauli evolution gates. Where Qiskit lacks direct `SparseObservable` matrix conversion, the QBalance loader keeps the original observable and converts it only when synthesizing the gate. Plain Qiskit readers also restore the strategy when the gate can use native QPY.

For native QPY representations of Pauli evolution gates, QBalance saves integer times as exactly equivalent floating-point values and restores the integers on load. Export reports an error if the conversion would change the time.

Pauli evolution gates retain their assigned decompositions. Plain Qiskit readers see an instruction implementing the saved decomposition. QBalance also restores the evolution gate and its synthesis settings.

QBalance saves QDrift evolution with its synthesis settings and current random generator state. It preserves any already-synthesized definition and shared random sequences across circuits in the same QPY file. Use the QBalance loader to reconstruct these gates.

Bit-flip and phase oracle gates retain their Boolean expression and variable order. QBalance reconstructs the oracle without synthesizing it during export.

Linear, polynomial, and piecewise Pauli rotation gates retain their rotation basis, coefficients, and breakpoints. Exact reciprocal gates retain their scaling factor and signed-input setting.

Up-to-diagonal multi-controlled gates retain their matrix and their control and ancilla counts. Piecewise Chebyshev gates with constant inputs retain their approximation coefficients. Gates constructed from Python callables can be fingerprinted from their computed coefficients. QPY export requires a constant input for these gates.

QBalance preserves labels on initialization, forward state preparation, quantum Fourier transform, diagonal, and uniformly controlled Pauli rotation gates. Their default forms can use native QPY records.

Renamed standard gates and supported library instructions use their native names in the QPY instruction stream. QBalance restores the authored names, including names on open controlled gates, native `LinearFunction` gates, and native `RVGate` gates.

QBalance restores authored base-gate names and labels when a native controlled gate's QPY record omits them. Exports made with the Rust QPY writer also record outer labels on generic controlled gates for QBalance loaders to restore.

Annotated controls with masks wider than 32 bits are stored as equivalent consecutive controls. QBalance loaders restore the original modifier list.

QBalance preserves explicitly stored `QFTGate` definitions, including their delays and metadata, in standalone and annotated gates. Legacy QPY exports keep annotated `QFTGate` operations executable in plain Qiskit. QBalance restores the base gate's width and label, including from native QFT base records in historical Python QPY files.

Stored definitions on `Initialize`, `StatePreparation`, and `RVGate` also retain their authored delays and metadata.

QBalance preserves assigned definitions for `HamiltonianGate`, `PauliGate`, `UnitaryGate`, and the uniformly controlled `UCRXGate`, `UCRYGate`, and `UCRZGate`. Plain Qiskit readers see the saved definitions in ordinary instructions. QBalance also restores the gate types and their constructor parameters.

QBalance includes an executable decomposition for inverse `StatePreparation` and fully bound `RVGate` operations that need a custom carrier, including inside annotations. When the source definition was lazy, it remains lazy on QBalance reload.

For integer-mask `Initialize` and `StatePreparation`, QBalance preserves the exact constructor mask and the live parameter used for synthesis. Masks outside the unsigned 32-bit range and edited mask parameters use a carrier with the source operation's decomposition so plain Qiskit readers can replay it.

QBalance restores annotated Python integer powers as integers. For annotated NumPy integer powers and finite NumPy floating-point powers, it preserves the exact value and scalar type. Plain Qiskit readers load native powers as floats. Integer powers with magnitude at least `2**53` and floating-point powers that would change when converted to binary64 use opaque instructions. The QBalance loader restores the exact exponent and parameter bindings for these instructions.

Plain Qiskit QPY readers see concrete non-tick delays as native duration expressions. Use the qbalance reader for unbound delays, or bind their parameters before exporting for use with plain Qiskit. Older artifacts whose writer discarded units need to be regenerated from the original circuits to recover those units.

QBalance restores exact integer magnitudes and NumPy `float64` values on physical delays, including within annotations. Integer delays expressed in device ticks must fit the signed 64-bit QPY range.

The Python QPY writer represents negative tick literals as subtraction in delay and box duration expressions, store values, typed `if` and `while` conditions, and switch selectors. Plain Qiskit can read the subtraction, and QBalance restores the original signed literals.

When exporting with the Rust QPY writer, QBalance saves large signed integer box durations as native duration expressions. The QBalance loader restores the original integer tick value and `dt` unit. Box durations in integer device ticks must fit the signed 64-bit range.

When a box in physical time units carries an integer, QBalance records it if the QPY writer needs a floating-point value. Plain Qiskit reads the binary64 magnitude in the same unit, and the QBalance loader restores the exact integer. Some Qiskit versions convert physical times to floats when constructing a box.

QBalance exports positive fractional box durations in device ticks as native duration expressions. Plain Qiskit readers retain the timing as an expression. QBalance restores the original floating-point value and unit. For NumPy durations with a finite binary64 carrier, it also restores the scalar type and precision, including extended-precision values and physical time units. Stock QPY v17 and v18 readers can truncate bare fractional tick durations to integers. Recovering the fractions from those files requires the source circuits.

With the Rust QPY writer, QBalance also uses duration expressions for finite whole and signed floating-point box durations in device ticks. This preserves their type, signed zero, and values beyond the native reader’s signed integer range. Rust exports require a finite numeric tick carrier.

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

Exports disambiguate copied filenames that differ only in case or Unicode normalization. They also assign safe names to files with undecodable bytes, Windows-incompatible characters, trailing periods or spaces, or reserved device names. The copied index records the resulting names and adds a digest for any legacy artifact that lacked one.

If a QASM circuit uses custom `include` files, the export stores it as a self-contained QPY artifact. After `Workload.adjust`, this QPY uses the definitions resolved during evaluation. The export also checks that the QASM source and legacy artifacts still match the bytes read during evaluation. Standalone QASM files and those that use only `qelib1.inc` retain their original format.

`results.json` includes:

- `backend_spec`,
- `dataset_index_sha256`, a digest of the copied index contents used to detect a dataset mixed with results from a different export,
- `objective`: objective weights,
- `selections`: selected strategy specs and metrics per circuit. When `allow_regression=False` rejects the top candidate (falling back to the best non-regressing candidate, or to the baseline when every candidate regresses), the selected metrics include guard metadata such as `selected_by_regression_guard`, `rejected_candidate_spec`, and `rejected_candidate_objective_score`;
- `baseline_metrics`: baseline strategy metrics per circuit (compile metrics, plus execution metrics when `execute=True`),
- `selection_diagnostics`: derived per-circuit baseline-vs-selected diagnostics,
- `candidate_rankings`: derived per-circuit objective-ranked candidate leaderboards,
- `evaluation_history`: every evaluated candidate strategy and metrics per circuit, in evaluation order.

Exports made with a custom Python objective include `objective_replay` metadata. Its digest ties the saved selection diagnostics, rankings, and summary mean objective delta to the scoring inputs and dataset index. Reload and re-export preserve those values while the scoring inputs match. An in-memory metric edit invalidates replay even when exporting the value as JSON would round it to the original number. Reload constructs the standard weighted objective from the stored weights for subsequent scoring. Standard exports and older artifacts without replay metadata recompute their reports from the loaded data.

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

- entries use the same objective ordering as final strategy selection, including the exact weighted tie-break for supported rounded scores. Selection matching treats equivalent measurement flip maps consistently before and after reload. Remaining ties place the selected candidate first and follow `original_index`.
- `objective_score` is the diagnostic score recomputed from finite weighted objective terms;
- `selection_score` mirrors selection semantics, including a valid stored `metrics["objective_score"]` when available, and becomes `null` for incomparable candidates;
- `objective_terms` records the finite weighted terms used for the diagnostic score;
- `selected` marks the row matching the saved selected strategy and metrics; it ranks first unless the regression guard or `pareto=True` chose it (the Pareto front ignores objective terms outside its four metrics, so a candidate off the front can score better);
- when `allow_regression=False` chooses the baseline and that baseline was not in `evaluation_history`, `candidate_rankings` includes one synthetic selected baseline row with `original_index: null` so consumers can still identify the final selection exactly once.

Reload a saved workload directory with `qbalance.load_balanced_workload(out_dir)`. The loader reconstructs the `BalancedWorkload` and validates that selections, baseline metrics, and evaluation-history entries refer only to circuits in the copied dataset. When a dataset index digest is present, the loader verifies the index contents independently of JSON formatting or encoding. Older exports without this digest still load. `selection_diagnostics` and `candidate_rankings` are derived metadata and are recomputed by `BalancedWorkload.selection_diagnostics()` and `BalancedWorkload.candidate_rankings()` after loading, so older artifacts that omit them still load. Older artifacts that omit `evaluation_history` or set it to `null` also still load, with an empty history mapping. Extract a ZIP bundle first if you need to reload a download archive.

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

Report rendering anchors relative matrix and destination paths to the working directory at entry. A returned relative path is used when it still identifies the published report. Publication protects both the matrix file that was read and the file currently at the input path.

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

Reports preserve integer counts exactly before averaging and sorting, including counts written as integer strings in imported matrix JSON. Decimal numbers and strings within the supported floating-point range retain their decimal precision during these calculations.

ZNE strategy labels use the same floating-point spelling for equivalent noise factors when rounding preserves their folds. Imported noise factors retain the precision needed to distinguish requests that produce different folds.
