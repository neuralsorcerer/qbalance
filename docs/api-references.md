# API reference

This page documents every public name in qbalance, module by module: what it does, its parameters and validation rules, the formulas it computes, and an example with the output it prints.

## Reading the examples

Run the examples in order in a single Python session, starting in an empty working directory. Later examples reuse objects and files created earlier. They need the optional extras (`pip install "qbalance[all]"`). The reference outputs use Qiskit 2.6.2, qiskit-aer 0.18.4, mthree 3.0.0, qiskit-addon-cutting 0.10.0, and qiskit-ibm-runtime 0.52.1. Other versions can produce different compilation and simulation results. `...` in an output stands for text that changes from run to run, such as wall-clock timings.

The session starts with two helpers:

```pycon
>>> import json
>>> from pathlib import Path
>>> from pprint import pprint
>>> from qiskit import QuantumCircuit
>>> def ghz(n, name=None):
...     """An n-qubit GHZ circuit that measures every qubit."""
...     qc = QuantumCircuit(n, n, name=name or f"ghz{n}")
...     qc.h(0)
...     for q in range(n - 1):
...         qc.cx(q, q + 1)
...     qc.measure(range(n), range(n))
...     return qc
>>> def write_json(path, payload):
...     Path(path).write_text(json.dumps(payload), encoding="utf-8")
```

## Package root (`qbalance`)

The package root re-exports the workflow, dataset, strategy, and objective APIs:

| Names | Section |
| --- | --- |
| `CircuitDataset`, `load_dataset`, `load_qpy_circuits`, `save_dataset`, `load_data` | [Datasets](#datasets-qbalancedataset) |
| `StrategySpec`, `Strategy`, `load_strategy_specs`, `coerce_strategy_specs` | [Strategies](#strategies-qbalancestrategies) |
| `Objective`, `default_objective`, `load_objective` | [Objectives](#objectives-qbalanceobjectives) |
| `Workload`, `BalancedWorkload`, `load_balanced_workload` | [Workflow](#workflow-qbalanceworkflow) |

### `__version__`

`qbalance.__version__: str`

The installed distribution's version, read from its metadata; the in-tree `qbalance/_version.py` is used only when qbalance runs from a source checkout that is not installed.

```pycon
>>> import qbalance
>>> qbalance.__version__
'0.2.2'
>>> qbalance.__all__
['__version__', 'CircuitDataset', 'load_dataset', 'load_qpy_circuits', 'save_dataset', 'load_data', 'Objective', 'default_objective', 'load_objective', 'Workload', 'BalancedWorkload', 'load_balanced_workload', 'Strategy', 'StrategySpec', 'coerce_strategy_specs', 'load_strategy_specs']
```

## Datasets (`qbalance.dataset`)

A dataset is a directory holding one serialized circuit per record and an index, `qbalance_dataset.json` (see [artifacts](artifacts.md#dataset-layout)).

### `DATASET_INDEX`

`qbalance.dataset.DATASET_INDEX: str`

The index file name.

```pycon
>>> from qbalance.dataset import DATASET_INDEX
>>> DATASET_INDEX
'qbalance_dataset.json'
```

### `save_dataset`

`qbalance.save_dataset(dataset_dir, circuits, metadata=None, overwrite=False) -> CircuitDataset`

Serializes `circuits` to QPY and writes the index. Record names come from each circuit's `name` (`circuit_<i>` when it has none), and a repeated name gets a `_1`, `_2`, ... suffix. Artifact file names derive from the record names: characters outside `A-Z a-z 0-9 . _ -` become `_`, a stem longer than 120 characters is shortened and suffixed with a digest of the full name, Windows device names (`CON`, `NUL`, `COM1`, ...) get a `_` prefix, and names differing only in case get distinct files, so every record keeps its own artifact on case-insensitive filesystems. `metadata`, when given, holds one entry per circuit: `None`, or a JSON-serializable mapping with string keys (stored as a JSON round-trip copy). The dataset is written to a temporary sibling directory and then moved into place (see `replacing_directory` under [utilities](#utilities-qbalanceutils)), so an interrupted save never leaves a partial dataset, and a failed overwrite keeps the existing one.

Raises `FileExistsError` when `dataset_dir` exists (a dangling symbolic link included) and `overwrite` is false, and `ValueError` for metadata of the wrong length or shape.

```pycon
>>> from qbalance import save_dataset
>>> ds = save_dataset(
...     "circuits",
...     [ghz(2, "bell"), ghz(3), ghz(3)],
...     metadata=[{"family": "ghz"}, None, None],
... )
>>> ds.names()
['bell', 'ghz3', 'ghz3_1']
>>> [record.artifact for record in ds.records]
['bell.qpy', 'ghz3.qpy', 'ghz3_1.qpy']
>>> sorted(path.name for path in Path("circuits").iterdir())
['bell.qpy', 'ghz3.qpy', 'ghz3_1.qpy', 'qbalance_dataset.json']
>>> save_dataset("circuits", [ghz(2)])
Traceback (most recent call last):
    ...
FileExistsError: circuits exists (use overwrite=True)
```

### `CircuitRecord`

`qbalance.dataset.CircuitRecord(name, artifact, format, metadata={})`

One index entry holds the circuit's name, its artifact file name relative to the dataset root, the artifact format (`"qpy"` or `"qasm"`), and free-form JSON metadata. Newly saved unscheduled QPY records also carry `artifact_sha256`. Scheduled records keep their digest in `schedule.qpy_sha256`.

```pycon
>>> ds.records[0]
CircuitRecord(name='bell', artifact='bell.qpy', format='qpy', metadata={'family': 'ghz'})
```

### `CircuitDataset`

`qbalance.CircuitDataset(root, records)`

A dataset root directory and its ordered records.

- `len(ds)`: the number of records.
- `names() -> list[str]`: the record names, in order.
- `iter_records()`: iterates over the records.
- `load_circuits() -> list[QuantumCircuit]`: deserializes every artifact (the first circuit of each QPY file). Raises `ValueError`, naming the record or file, for an unknown format or an unreadable, truncated, or empty artifact. For datasets returned by `load_dataset()` or `save_dataset()`, reload the dataset if this method detects that its source directory or index was replaced.
- `split(seed=0, frac_train=0.8) -> (train, test)`: shuffles the records with `numpy.random.default_rng(seed)` and puts the first $\operatorname{round}(f\,n)$ of them in `train` and the rest in `test`, for `frac_train` $f$ and $n$ records (Python's `round`, which rounds halves to even). `frac_train` must be a finite, non-boolean number in $[0, 1]$; `0` and `1` put every record, unshuffled, in one half. Decimal, rational, and extended-precision NumPy inputs retain their precision during validation and cutoff calculation. Python floats and NumPy floats up to binary64 use binary64 multiplication. Both halves share the dataset root.

```pycon
>>> len(ds)
3
>>> [record.name for record in ds.iter_records()]
['bell', 'ghz3', 'ghz3_1']
>>> [circuit.num_qubits for circuit in ds.load_circuits()]
[2, 3, 3]
>>> train, test = ds.split(seed=0, frac_train=0.67)
>>> train.names(), test.names()
(['ghz3_1', 'bell'], ['ghz3'])
>>> ds.split(frac_train=1.5)
Traceback (most recent call last):
    ...
ValueError: frac_train must be in the inclusive range [0, 1].
```

### `load_dataset`

`qbalance.load_dataset(dataset_dir) -> CircuitDataset`

Reads and validates the index: it must be a JSON object with a `records` list, and every record needs a non-empty `name`, an `artifact` that is a single relative file name (no directory part, no `..`), a `format` of `"qpy"` or `"qasm"`, and optional object `metadata`. Names and artifacts must be unique, and every artifact file must exist. A violation raises `ValueError` naming the record.

```pycon
>>> from qbalance import load_dataset
>>> load_dataset("circuits").names()
['bell', 'ghz3', 'ghz3_1']
```

### `load_qpy_circuits`

`qbalance.load_qpy_circuits(path: Path | str) -> list[QuantumCircuit]`

Loads every circuit in a standalone QPY artifact in file order. It restores saved ancilla wires and registers, transpilation layouts with ancillas, delay units, labels, and symbolic durations. When using the Rust QPY reader, it also restores labels on supported controlled gates, vector-backed loop indices, and the parameter bindings of annotated operations. Use `CircuitDataset.load_circuits()` when a dataset index supplies separate scheduling information. [QPY circuit artifacts](artifacts.md#qpy-circuit-artifacts)

### `load_data`

`qbalance.load_data(name) -> CircuitDataset`

Loads a built-in dataset. `"tiny"` holds `bell` (2 qubits), `ghz3` (3 qubits), and `qft4` (a 4-qubit QFT using reversed input qubit order). It is written to the platform's user data directory on first use and rebuilt when its index is invalid or a referenced file is missing. An unknown name raises `KeyError`.

```pycon
>>> from qbalance import load_data
>>> tiny = load_data("tiny")
>>> tiny.names()
['bell', 'ghz3', 'qft4']
>>> [circuit.num_qubits for circuit in tiny.load_circuits()]
[2, 3, 4]
>>> load_data("huge")
Traceback (most recent call last):
    ...
KeyError: 'Unknown built-in dataset: huge'
```

### `get_builtin_dataset_dir`

`qbalance.builtin_data.get_builtin_dataset_dir(name) -> Path`

The directory `load_data` reads, `<user data dir>/datasets/<name>`, written on first use. The name is checked before it reaches the filesystem, so it cannot point outside the data directory.

```pycon
>>> from qbalance.builtin_data import get_builtin_dataset_dir
>>> tiny_dir = get_builtin_dataset_dir("tiny")
>>> tiny_dir.name, (tiny_dir / DATASET_INDEX).is_file()
('tiny', True)
```

## Strategies (`qbalance.strategies`)

### `StrategySpec`

`qbalance.StrategySpec(**fields)`

An immutable, hashable pydantic model of one strategy: its compilation, suppression, mitigation, cutting, and runtime knobs. The fields, their defaults, and what each does are listed in [strategy configuration](strategies.md#fields). Specs with equal field values are equal and hash alike, which caching and de-duplication rely on.

Validation (a violation raises pydantic's `ValidationError`, a subclass of `ValueError`):

- `optimization_level` is one of 0, 1, 2, 3.
- Integer fields reject booleans: `optimization_level`, `num_twirls`, `zne_degree`, `max_subcircuit_qubits`, `resilience_level`, `seed_transpiler`, `seed_suppression`.
- `num_twirls` is at least 1. Seeds are non-negative integers or `None`. A transpiler seed and any suppression seed used for Pauli twirling must fit an unsigned 64-bit integer.
- `dd_sequence` is `"XY4"`, `"XX"`, or `"YY"`, case-insensitive and stored upper-case.
- `zne_degree` $\ge 0$. Every factor must be finite. With `zne=True`, `zne_factors` is non-empty, sorted, includes `1.0`, and has every factor $\ge 1$; `zne_degree` is at least 1, below `len(zne_factors)`, and below the number of distinct *realized* fold factors (folding rounds a factor up to an odd integer, so `(1, 2, 3)` realizes only 1 and 3; see [`realized_fold_factor`](#realized_fold_factor)).
- `max_subcircuit_qubits` is `None` or $\ge 1$. `cutting=True` requires it and excludes `pauli_twirling`, `measurement_twirling`, `mthree`, and `zne`: a cut circuit yields a reconstructed expectation value, not the count distribution those act on.
- `resilience_level` is `None`, 0, 1, or 2.
- Unknown fields are rejected, so a misspelled key fails instead of silently producing a default strategy.

```pycon
>>> from qbalance import StrategySpec
>>> spec = StrategySpec(
...     optimization_level=2,
...     layout_method="qbalance_noise_aware",
...     routing_method="sabre",
...     dynamical_decoupling=True,
...     dd_sequence="xx",
... )
>>> pprint(spec.model_dump(), sort_dicts=False)
{'optimization_level': 2,
 'layout_method': 'qbalance_noise_aware',
 'routing_method': 'sabre',
 'translation_method': None,
 'seed_transpiler': 0,
 'pauli_twirling': False,
 'num_twirls': 1,
 'dynamical_decoupling': True,
 'dd_sequence': 'XX',
 'measurement_twirling': False,
 'seed_suppression': 0,
 'mthree': False,
 'zne': False,
 'zne_factors': (1.0, 3.0, 5.0),
 'zne_degree': 1,
 'cutting': False,
 'max_subcircuit_qubits': None,
 'resilience_level': None}
>>> StrategySpec() == StrategySpec(optimization_level=1)
True
>>> len({StrategySpec(), StrategySpec(optimization_level=1), spec})
2
>>> def rejection(**fields):
...     try:
...         StrategySpec(**fields)
...     except ValueError as exc:
...         return exc.errors()[0]["msg"]
>>> rejection(optimization_level=4)
'Input should be less than or equal to 3'
>>> rejection(num_twirls=True)
'Value error, num_twirls must be an integer, not a boolean'
>>> rejection(dd_sequence="XY8")
'Value error, dd_sequence must be one of XX, XY4, YY'
>>> rejection(zne=True, zne_factors=(1.0, 2.0, 3.0), zne_degree=2)
'Value error, zne_degree must be less than the number of distinct fold factors zne_factors realize ([1, 3]): folding rounds each factor up to an odd integer'
>>> rejection(cutting=True)
'Value error, max_subcircuit_qubits must be set when cutting=True'
>>> rejection(cutting=True, max_subcircuit_qubits=4, mthree=True)
'Value error, cutting=True cannot be combined with mthree'
>>> rejection(optimisation_level=2)
'Extra inputs are not permitted'
```

### `Strategy`

`qbalance.Strategy(spec, metrics={}, artifact_dir=None)`

A `StrategySpec` paired with the metrics measured for it. `BalancedWorkload` stores its selections and evaluation history as `Strategy` objects.

```pycon
>>> from qbalance import Strategy
>>> chosen = Strategy(spec=StrategySpec(), metrics={"depth": 4})
>>> chosen.spec.optimization_level, chosen.metrics, chosen.artifact_dir
(1, {'depth': 4}, None)
```

### `load_strategy_specs`

`qbalance.load_strategy_specs(path) -> list[StrategySpec]`

Loads strategies from a JSON file holding a single strategy object, a list of them, `{"strategies": [...]}`, a saved workload's `results.json` (`{"selections": {name: {"spec": ...}}}`), or a matrix file (`{"results": [{"strategy": ...}]}`). Every entry is validated as a `StrategySpec`, and duplicates are dropped, keeping the first. Malformed JSON, an unreadable file, an unsupported shape, a non-object entry, or an invalid strategy raises `ValueError`.

```pycon
>>> from qbalance import load_strategy_specs
>>> write_json("strategies.json", {"strategies": [
...     {"optimization_level": 1, "routing_method": "sabre"},
...     {"optimization_level": 1, "routing_method": "sabre"},
...     {"optimization_level": 2, "measurement_twirling": True, "num_twirls": 8},
... ]})
>>> specs = load_strategy_specs("strategies.json")
>>> [(s.optimization_level, s.routing_method, s.measurement_twirling) for s in specs]
[(1, 'sabre', False), (2, None, True)]
```

### `coerce_strategy_specs`

`qbalance.coerce_strategy_specs(strategies, *, deduplicate=True) -> list[StrategySpec]`

The in-memory counterpart: validates an iterable of `StrategySpec` objects and mappings and, with `deduplicate`, drops repeats, keeping the first. A single strategy (a `StrategySpec` or mapping, which are iterable themselves), a string, bytes, or non-iterable input, an empty iterable, or an invalid entry raises `ValueError`.

```pycon
>>> from qbalance import coerce_strategy_specs
>>> unique = coerce_strategy_specs([{"optimization_level": 3}, StrategySpec(optimization_level=3)])
>>> len(unique), unique[0].optimization_level
(1, 3)
>>> coerce_strategy_specs("opt3")
Traceback (most recent call last):
    ...
ValueError: strategies must be an iterable of StrategySpec or mapping objects
>>> coerce_strategy_specs([])
Traceback (most recent call last):
    ...
ValueError: strategies must contain at least one strategy
>>> coerce_strategy_specs(StrategySpec())
Traceback (most recent call last):
    ...
ValueError: strategies must be an iterable of strategies, not a single strategy; wrap it in a list
>>> len(coerce_strategy_specs([StrategySpec(), StrategySpec()], deduplicate=False))
2
>>> try:
...     coerce_strategy_specs([{"optimization_level": 7}])
... except ValueError as exc:
...     print(str(exc).splitlines()[0])
Invalid strategy entry 0: 1 validation error for StrategySpec
```

## Objectives (`qbalance.objectives`)

### `Objective`

`qbalance.Objective(weights)`

A weighted objective to minimize. For metrics $m$ and weights $w$ it scores

$$
S(m) = \sum_{k} w_k \, m_k ,
$$

summing terms with finite float weights and finite float products. It preserves integer metrics through multiplication, so a weight can scale an integer outside the float range into a usable term. Other metric values must convert to finite floats. It adds the exact products before rounding the score to a float. A metric set with no usable term scores `0.0`. Lower is better, so a metric to maximize (such as `mitigated_top_prob`) takes a negative weight. `weights` is a read-only copy of the supplied mapping, including entries that scoring skips.

```pycon
>>> from qbalance import Objective
>>> objective = Objective({"depth": 1.0, "two_qubit_ops": 2.0, "note": "skipped"})
>>> objective.score({"depth": 10, "two_qubit_ops": 3, "estimated_error": 0.2})
16.0
>>> objective.score({"depth": float("nan"), "two_qubit_ops": "7"})
14.0
>>> dict(objective.weights)
{'depth': 1.0, 'two_qubit_ops': 2.0, 'note': 'skipped'}
```

### `default_objective`

`qbalance.default_objective() -> Objective`

The objective `Workload.adjust` uses when none is given:

$$
S = \mathrm{depth} + 2\,\mathrm{two\_qubit\_ops} + 10\,\mathrm{estimated\_error} + 0.1\,\mathrm{compile\_time\_s} + \mathrm{sampling\_overhead} .
$$

`sampling_overhead` is the factor by which a strategy multiplies the shots a given precision needs: 1 for a circuit run once, $n \sum_i c_i^2$ for ZNE (4.375 for the default linear fit at factors 1, 3, 5; see [`zne_sampling_overhead`](#zne_sampling_overhead)), and the quasi-probability overhead of a cut circuit (9 per cut CNOT, multiplied over the cuts). `compile_time_s` is wall-clock time, so among candidates that compile to identical depth, two-qubit count, error, and overhead, which one wins can change from run to run; use an objective without `compile_time_s` when selections must repeat exactly.

```pycon
>>> from qbalance import default_objective
>>> dict(default_objective().weights)
{'depth': 1.0, 'two_qubit_ops': 2.0, 'estimated_error': 10.0, 'compile_time_s': 0.1, 'sampling_overhead': 1.0}
```

### `load_objective`

`qbalance.load_objective(path) -> Objective`

Loads weights from a JSON file holding a direct mapping (`{"depth": 1.0}`), `{"weights": {...}}`, or a saved `results.json` (its `objective` mapping). It is stricter than `Objective`: the mapping must be non-empty, names non-empty strings, and weights finite numbers that are not booleans, with `NaN` and `Infinity` literals rejected. A violation raises `ValueError`.

```pycon
>>> from qbalance import load_objective
>>> write_json("objective.json", {"weights": {"depth": 1, "estimated_error": 20}})
>>> dict(load_objective("objective.json").weights)
{'depth': 1.0, 'estimated_error': 20.0}
>>> write_json("bad_objective.json", {"depth": True})
>>> load_objective("bad_objective.json")
Traceback (most recent call last):
    ...
ValueError: Objective weight for 'depth' must not be a boolean
```

## Workflow (`qbalance.workflow`)

### `Workload`

`qbalance.Workload(dataset, backend_spec=None)`

The fluent entry point:

- `Workload.from_dataset(dataset)` and `Workload.from_path(dataset_dir)` build a workload without a target.
- `set_target(backend_spec) -> Workload` returns a new workload targeting a backend spec (see [backends](#backends-qbalancebackends)).
- `adjust(...) -> BalancedWorkload` selects one strategy per circuit.

`adjust` compiles every circuit with the baseline strategy, `StrategySpec(optimization_level=1, routing_method="sabre")`, and with each candidate. It selects the best feasible result by objective score. If recorded scores tie after rounding and agree with the reported measurements, the built-in objective resolves the tie using the exact weighted sums. Any remaining tie goes to the earliest candidate in `strategies` or the generated pool. Grid and bandit search select alike when they evaluate every candidate. A candidate equal to the baseline strategy reuses the baseline's evaluation with the same inputs and seeds.

| Parameter | Default | Description |
| --- | --- | --- |
| `objective` | `None` | An `Objective` or a metric-to-weight mapping; `None` uses `default_objective()`. |
| `search` | `"grid"` | `"grid"` evaluates candidates in order; `"bandit"` evaluates `warmup` randomly ordered candidates, then those a Thompson-sampling surrogate proposes (see [`BanditSearcher`](#banditsearcher)). The mode changes the selection only when `max_evaluations` is below the number of candidates. |
| `pareto` | `False` | Select from the Pareto front over `depth`, `two_qubit_ops`, `estimated_error`, and `sampling_overhead` (see [`pareto_front`](#pareto_front)), ordered by objective score. |
| `max_candidates` | `24` | Size of the generated candidate pool when `strategies` is not given (see [`default_candidate_strategies`](#default_candidate_strategies)). |
| `warmup` | `6` | Randomly ordered candidates bandit search evaluates before its surrogate proposes; `0` starts from the prior. A `max_evaluations` budget at or below `warmup` is spent entirely at random. |
| `execute` | `False` | Execute every compiled circuit and record execution metrics. Strategies with `mthree=True` or `zne=True` execute regardless. |
| `shots` | `1024` | Shots per execution, a positive integer. |
| `profile` | `False` | Record pass-level transpiler profiles (`pass_profile`). |
| `cache_root` | `None` | Compile-cache directory (`str` or `Path`); `None` uses the platform cache (see [compile cache](#compile-cache-qbalancecache)). |
| `seed` | `0` | Non-negative integer seeding the candidate shuffle, the bandit, and the simulator streams for execution and mitigation. |
| `strategies` | `None` | Explicit candidates, any iterable of `StrategySpec` objects or mappings (validated and de-duplicated); `max_candidates` is then ignored, and grid search keeps their order. |
| `allow_regression` | `True` | With `False`, never select a candidate that scores worse than the baseline (see below). |
| `max_evaluations` | `None` | Evaluate at most this many candidates per circuit; `None` evaluates all of them. |

Validation: the workload needs a target; `search` must be `"grid"` or `"bandit"`; `shots`, `max_candidates` (when used), and `max_evaluations` (when given) must be positive integers, `seed` and `warmup` non-negative integers, and `pareto`, `execute`, `profile`, and `allow_regression` booleans (NumPy booleans included; truthy values such as `"no"` are rejected); integer arguments reject booleans, and `objective` must be an `Objective`, a mapping, or `None`. A violation raises `ValueError`.

Every evaluated candidate gets `objective_score` $= S(m)$. A candidate whose reported objective metrics are all invalid (`None`, non-numeric, or non-finite) ranks last. Missing metrics contribute zero. `adjust` warns about weighted terms with no finite contribution from any feasible evaluated candidate. This includes terms only the baseline reports and the reserved runtime fields `objective_score`, `selected_by_regression_guard`, `rejected_candidate_spec`, and `rejected_candidate_objective_score`. A candidate whose cutting, compilation, execution, or requested mitigation fails stays in the history with its stage error (`cutting_error`, `compile_error`, `exec_error`, `mthree_error`, `zne_error`), `strategy_failed: true`, a `strategy_failure_reason` (`cutting_failed`, `compile_failed`, `execution_failed`, `mthree_failed`, `zne_failed`), and an infinite `objective_score`. When no candidate of a circuit is feasible, `adjust` raises `QBalanceError` listing the failures. With execution, the metrics include `raw_counts_entropy` (the Shannon entropy $-\sum_b p_b \log_2 p_b$ of the outcome frequencies $p_b$, in bits), `raw_top_prob` ($\max_b p_b$), and `raw_parity_expval` (see [`parity_expectation_value`](#parity_expectation_value)). M3 adds `mitigated_top_prob` and `mitigated_parity_expval`. ZNE adds `zne_top_prob`, `zne_parity_expval`, and `zne_realized_factors`. If a dynamic circuit has unavailable measurement parity, `parity_error` explains the null parity metric. Entropy and top probability still describe the observed counts. An objective weighted only on unavailable parity has no finite score. An executed cut adds `cut_parity_expval` and `cut_shots_total` (shots times `num_subexperiments`).

Bandit search observes each score relative to its circuit's baseline score $S_0$, as $(S - S_0)/|S_0|$ (or $S - S_0$ when $S_0 = 0$): one surrogate serves every circuit, and raw scores grow with circuit size. Candidates or baselines without a finite score are not observed.

For the built-in objective, the observation uses exact measured terms when their total rounds to the recorded score.

The regression guard (`allow_regression=False`) compares a candidate with the baseline on the objective terms with contributions on both sides; the baseline runs no mitigation, so terms such as `mitigated_top_prob` or `cut_parity_expval` count neither for nor against a candidate. A candidate regresses when the weighted sum of its shared metric changes is positive, or when it has no finite score at all. Comparing changes directly preserves differences that would round away in the individual scores. A baseline without a finite score, or with no term in common, never triggers the guard, and a zero weighted change passes the guard. When the top candidate regresses, the next candidate of the selection pool (the Pareto front with `pareto=True`) that does not regress is selected, and the baseline strategy, with its metrics, only when all of them regress. Such a selection carries `selected_by_regression_guard: true`, `rejected_candidate_spec`, and `rejected_candidate_objective_score`.

Custom objectives can have a finite score or shared delta even when individual named group totals exceed the float display range. The workflow sums exact group contributions before rounding a score and compares exact shared differences in the regression guard. The float-valued `objective_terms` maps omit groups outside that range.

```pycon
>>> from qbalance import Workload
>>> fixed = Objective({"depth": 1.0, "two_qubit_ops": 2.0, "estimated_error": 10.0, "sampling_overhead": 1.0})
>>> workload = Workload.from_dataset(tiny).set_target("fake:generic:5")
>>> workload.backend_spec
'fake:generic:5'
>>> candidates = [
...     StrategySpec(optimization_level=0),
...     StrategySpec(optimization_level=3),
...     StrategySpec(optimization_level=1, layout_method="qbalance_noise_aware", routing_method="sabre"),
... ]
>>> balanced = workload.adjust(objective=fixed, strategies=candidates, cache_root="cache")
>>> {name: selection.spec.optimization_level for name, selection in balanced.selections.items()}
{'bell': 3, 'ghz3': 3, 'qft4': 3}
>>> pprint({
...     name: {key: round(selection.metrics[key], 4) for key in ("depth", "two_qubit_ops", "estimated_error", "objective_score")}
...     for name, selection in balanced.selections.items()
... })
{'bell': {'depth': 5,
          'estimated_error': 0.0032,
          'objective_score': 8.0319,
          'two_qubit_ops': 1},
 'ghz3': {'depth': 6,
          'estimated_error': 0.008,
          'objective_score': 11.0803,
          'two_qubit_ops': 2},
 'qft4': {'depth': 23,
          'estimated_error': 0.0269,
          'objective_score': 48.2691,
          'two_qubit_ops': 12}}
>>> Workload.from_path("circuits").adjust()
Traceback (most recent call last):
    ...
ValueError: Workload has no target backend; call set_target(...) first
```

Bandit search with a budget evaluates exactly `max_evaluations` candidates per circuit:

```pycon
>>> searched = workload.adjust(objective=fixed, search="bandit", max_evaluations=8, warmup=3, seed=5, cache_root="cache")
>>> {name: len(history) for name, history in searched.evaluation_history.items()}
{'bell': 8, 'ghz3': 8, 'qft4': 8}
```

Execution adds counts-derived metrics; here with a measurement twirl over four instances and M3:

```pycon
>>> executed = workload.adjust(
...     objective=Objective({"raw_top_prob": -1.0}),
...     strategies=[
...         StrategySpec(optimization_level=1, routing_method="sabre"),
...         StrategySpec(optimization_level=1, routing_method="sabre", measurement_twirling=True, num_twirls=4, mthree=True),
...     ],
...     execute=True,
...     shots=2000,
...     seed=11,
...     cache_root="cache",
... )
>>> twirled = executed.evaluation_history["ghz3"][1].metrics
>>> twirled["twirl_instances"], len(twirled["measurement_flip_maps"])
(4, 4)
>>> {key: round(twirled[key], 4) for key in ("raw_top_prob", "raw_parity_expval", "mitigated_top_prob", "mitigated_parity_expval")}
{'raw_top_prob': 0.4965, 'raw_parity_expval': 0.018, 'mitigated_top_prob': 0.4989, 'mitigated_parity_expval': 0.0143}
```

The regression guard at work: dynamical decoupling pads idle windows with X pulses, which adds depth, so the only candidate here scores worse than the baseline, and the baseline strategy is kept:

```pycon
>>> guarded = workload.adjust(
...     objective=fixed,
...     strategies=[StrategySpec(optimization_level=1, routing_method="sabre", dynamical_decoupling=True, dd_sequence="XX")],
...     allow_regression=False,
...     cache_root="cache",
... )
>>> kept = guarded.selections["ghz3"]
>>> kept.spec == StrategySpec(optimization_level=1, routing_method="sabre")
True
>>> kept.metrics["selected_by_regression_guard"], kept.metrics["rejected_candidate_spec"]["dynamical_decoupling"]
(True, True)
>>> round(kept.metrics["rejected_candidate_objective_score"], 4), round(kept.metrics["objective_score"], 4)
(13.1419, 11.138)
```

### `BalancedWorkload`

`qbalance.BalancedWorkload(dataset, backend_spec, selections, baseline_metrics={}, objective=default_objective(), evaluation_history={})`

The result of `adjust`. Attributes:

- `dataset`: the `CircuitDataset`.
- `backend_spec`: the target spec.
- `selections`: circuit name to the selected `Strategy`.
- `baseline_metrics`: circuit name to the baseline's metrics, produced by the same pipeline as the candidates (with execution, they include the execution metrics).
- `objective`: the `Objective` used.
- `evaluation_history`: circuit name to every evaluated candidate `Strategy`, in evaluation order (empty for artifacts saved before the history existed).

Methods:

- `summary() -> str`: the baseline against the selection: the backend, the number of circuits, the total and mean candidate evaluations, the means of `depth`, `two_qubit_ops`, `estimated_error`, and `compile_time_s` over their finite values (`nan` when there are none), the EMD, CvM, and KS distances between the baseline and selected distributions of `depth` and `two_qubit_ops` (see [diagnostics](#diagnostics-qbalancediagnostics)), and, when any circuit's delta is comparable, the mean objective delta with the number of circuits that strictly improved and that stayed unchanged.
- `selection_diagnostics() -> dict`: per circuit, `baseline_objective_score` and `selected_objective_score` (sums of the finite weighted terms for feasible results, otherwise `None`), `comparable_objective_terms` (the terms both feasible results report), `objective_delta` (the selected minus the baseline sum over the comparable terms; `None` when there is none), `objective_improved` (`objective_delta <= 0`, so a tie counts as no worse, as for the guard; `None` when not comparable), `objective_terms` (each side's weighted terms), `evaluated_candidates`, and `metric_deltas` for `depth`, `two_qubit_ops`, `estimated_error`, and `compile_time_s`, each with `baseline`, `selected`, `delta` (selected minus baseline), and `relative_delta` (delta over the baseline's absolute value; `None` when the baseline is 0). Missing or non-finite values become `None`.
- `candidate_rankings() -> dict`: per circuit, the evaluated candidates in objective order, including the exact weighted tie-break used by selection. Remaining ties place the selected candidate first and then follow evaluation order. Each row holds `rank`, `original_index`, the serialized `spec`, `objective_score` (recomputed from the finite weighted terms), `selection_score` (the stored `objective_score` when valid; `None` for an infeasible or incomparable candidate, which sorts last), `objective_terms`, and `selected`. Each circuit has exactly one selected row. A selection absent from the recorded history appears as an extra row with `original_index: None`, including for older artifacts without evaluation history and baselines chosen by the regression guard. The selection ranks first unless the regression guard or `pareto=True` chose it: the Pareto front is formed on `depth`, `two_qubit_ops`, `estimated_error`, and `sampling_overhead` alone, so a candidate off the front can still score better on the full objective.
- `covars() -> dict`: the EMD, CvM, and KS distances between the baseline and selected distributions of `depth`, `two_qubit_ops`, and `estimated_error`. The comparisons in `covars()` and `summary()` preserve exact metric values within the diagnostics' supported float range. A distance is `nan` when a side has no usable values.
- `save(out_dir, overwrite=False)`: writes `dataset/` (the workload's own records, with an index for exactly them), `results.json`, and `summary.txt` (see [artifacts](artifacts.md#balanced-workload-output)). The writer captures records and results before copying the circuit files. The saved summary uses the metric values stored in `results.json`, which can round extended NumPy floats to binary64. Dataset circuit names must be nonempty and remain unique after JSON decoding for adjustment and export. Every dataset circuit needs a selection, and all circuit references must belong to that dataset. Saves verify recorded digests and schedules for adjusted or reloaded circuits. An existing `out_dir` needs `overwrite=True`; a path that is a file, or a directory containing the workload's own dataset, is refused. The files are written to a sibling directory that then replaces `out_dir`, so a save that fails midway leaves an existing one intact.
- `to_download(zip_path, overwrite=False) -> Path` anchors a relative destination to the working directory at entry and publishes the completed archive there. It returns the requested path if it still identifies the archive, or the absolute publication path. With `overwrite=False`, an existing destination causes `FileExistsError` even if it appeared while the archive was being written.

```pycon
>>> print(balanced.summary())
qbalance summary
  backend: fake:generic:5
  circuits: 3
  candidate evaluations: total=9 mean_per_circuit=3
  mean metrics (baseline -> balanced):
    depth: 12.33 -> 11.33
    two_qubit_ops: 5 -> 5
    estimated_error: 0.0224 -> 0.01271
    compile_time_s: ... -> ...
  dist[depth]: EMD=1  CVM=0.3333  KS=0.3333
  dist[two_qubit_ops]: EMD=0  CVM=0  KS=0
  objective deltas: mean=-1.097 improved=3/3 unchanged=0/3
>>> diagnostics = balanced.selection_diagnostics()["qft4"]
>>> {key: round(diagnostics[key], 4) for key in ("baseline_objective_score", "selected_objective_score", "objective_delta")}
{'baseline_objective_score': 51.4488, 'selected_objective_score': 48.2691, 'objective_delta': -3.1797}
>>> diagnostics["objective_improved"], diagnostics["comparable_objective_terms"], diagnostics["evaluated_candidates"]
(True, ['depth', 'two_qubit_ops', 'estimated_error', 'sampling_overhead'], 3)
>>> diagnostics["metric_deltas"]["depth"]
{'baseline': 26.0, 'selected': 23.0, 'delta': -3.0, 'relative_delta': -0.11538461538461539}
>>> [(row["rank"], row["original_index"], round(row["selection_score"], 4), row["selected"]) for row in balanced.candidate_rankings()["qft4"]]
[(1, 1, 48.2691, True), (2, 2, 51.3773, False), (3, 0, 51.4488, False)]
>>> {metric: {name: round(value, 4) for name, value in distances.items()} for metric, distances in balanced.covars().items()}
{'depth': {'emd': 1.0, 'cvm': 0.3333, 'ks': 0.3333}, 'two_qubit_ops': {'emd': 0.0, 'cvm': 0.0, 'ks': 0.0}, 'estimated_error': {'emd': 0.0097, 'cvm': 0.0033, 'ks': 0.6667}}
>>> balanced.save("balanced")
>>> sorted(path.name for path in Path("balanced").iterdir())
['dataset', 'results.json', 'summary.txt']
>>> balanced.to_download("balanced.zip").name
'balanced.zip'
```

### `load_balanced_workload`

`qbalance.load_balanced_workload(out_dir) -> BalancedWorkload`

The loader anchors relative paths to the working directory at entry and reads the results and dataset index from that location.

Reloads a directory written by `BalancedWorkload.save` (extract a ZIP bundle first) without recompiling. It checks that `results.json` is a JSON object with a non-empty string `backend_spec`; that `objective`, `selections`, `baseline_metrics`, and `evaluation_history` have the expected shapes; that every selection and history entry holds a valid strategy `spec` and an optional `metrics` object; that the selections name exactly the bundled dataset's circuits; and that baseline and history names refer to them. The loader validates and restores the saved diagnostics and rankings of a custom objective when replay metadata is present. Other artifacts recompute `selection_diagnostics` and `candidate_rankings` from their loaded data. A missing or `null` `evaluation_history` loads as empty. A problem raises `ValueError`.

```pycon
>>> from qbalance import load_balanced_workload
>>> reloaded = load_balanced_workload("balanced")
>>> reloaded.backend_spec, reloaded.dataset.names()
('fake:generic:5', ['bell', 'ghz3', 'qft4'])
>>> reloaded.selections["qft4"].spec == balanced.selections["qft4"].spec
True
>>> reloaded.selection_diagnostics() == balanced.selection_diagnostics()
True
```

## Benchmarking (`qbalance.benchmarking`)

### `run_matrix`

`qbalance.benchmarking.run_matrix(dataset_dir, backend_specs, strategies, out_json, execute=False, shots=1024, seed=0, profile=False) -> Path`

Evaluates every backend, circuit, and strategy combination and writes the [matrix JSON](artifacts.md#matrix-json). It returns `out_json` when the supplied path still identifies the published file. If the supplied path now resolves elsewhere, it returns the absolute path used for publication. `shots` must be a positive integer and `seed` a non-negative integer. Boolean values are invalid for these fields. `backend_specs` and `strategies` must be non-empty iterables. A repeated strategy keeps its rows. `execute` and `profile` must be booleans. The destination must be a file path distinct from the source dataset index and circuit artifacts. The workflow resolves every backend and prepares the output directory before starting trials.

Every combination is compiled, including the subexperiments of a cutting strategy. With `execute=True`, uncut rows include `counts`, `shots`, and `raw_parity_expval`. M3 can add `mthree_probs` and `mitigated_parity_expval`. ZNE can add `zne_probs`, `zne_realized_factors`, and `zne_parity_expval`. The `parity_clbits` list identifies the measurement slots when only some count bits contribute. If a measured slot can instead hold a nonzero classical write on another reachable path, the row retains its counts and shots and reports a null `raw_parity_expval` with a `parity_error` diagnostic. Executed cuts report `cut_parity_expval` and `cut_shots_total`. A failed stage records its error in the row. The JSON file is published atomically.

```pycon
>>> from qbalance.benchmarking import run_matrix
>>> matrix_path = run_matrix(
...     "circuits",
...     ["fake:generic:5"],
...     [
...         StrategySpec(optimization_level=1, routing_method="sabre"),
...         StrategySpec(optimization_level=1, routing_method="sabre", measurement_twirling=True, num_twirls=4, mthree=True),
...     ],
...     "matrix.json",
...     execute=True,
...     shots=2000,
...     seed=7,
... )
>>> matrix = json.loads(Path(matrix_path).read_text())
>>> matrix["version"], matrix["metadata"]
(1, {'dataset_dir': 'circuits', 'backends': ['fake:generic:5'], 'execute': True, 'shots': 2000, 'seed': 7, 'profile': False})
>>> len(matrix["results"])
6
>>> row = matrix["results"][3]
>>> row["circuit"], row["backend"], row["strategy"]["mthree"]
('ghz3', 'fake:generic:5', True)
>>> row["metrics"]["shots"], sorted(row["metrics"]["counts"].items(), key=lambda item: -item[1])[:2]
(2000, [('111', 985), ('000', 973)])
>>> {key: round(value, 4) for key, value in sorted(row["metrics"]["mthree_probs"].items()) if value > 0.01}
{'000': 0.4904, '111': 0.4958}
```

### `TrialResult`

`qbalance.benchmarking.matrix.TrialResult(circuit, backend, strategy, metrics)`

One matrix row before serialization: the circuit name, the backend spec, the strategy as a dict, and its metrics.

```pycon
>>> from dataclasses import asdict
>>> from qbalance.benchmarking.matrix import TrialResult
>>> asdict(TrialResult(circuit="bell", backend="fake:generic:5", strategy={"optimization_level": 1}, metrics={"depth": 3}))
{'circuit': 'bell', 'backend': 'fake:generic:5', 'strategy': {'optimization_level': 1}, 'metrics': {'depth': 3}}
```

## Search (`qbalance.search`)

### `default_candidate_strategies`

`qbalance.search.default_candidate_strategies(max_candidates=24, seed=0) -> list[StrategySpec]`

The generated candidate pool, 23 distinct strategies:

- optimization levels 0 to 3, each with default routing, with SABRE routing, with SABRE layout and routing, and with the noise-aware layout and SABRE routing (16);
- at level 2 with SABRE routing: Pauli twirling (8 instances), dynamical decoupling (`XY4`), measurement twirling (8 instances), and Pauli twirling combined with dynamical decoupling and measurement twirling (8 instances);
- M3 with measurement twirling and ZNE with measurement twirling, both at level 2 with SABRE routing and 8 instances;
- a cutting candidate: level 1, noise-aware layout, SABRE routing, 4-qubit subcircuits (at level 1 Qiskit would otherwise keep each small subexperiment on qubits 0, 1, ..., whatever their error rates).

The first candidate, `StrategySpec(optimization_level=0)`, stays first; the rest are shuffled with `random.Random(seed)`, and the first `max_candidates` are returned (all 23 for the default 24; `[]` for `max_candidates <= 0`). A non-integer or boolean argument raises `ValueError`.

```pycon
>>> from qbalance.search import default_candidate_strategies
>>> pool = default_candidate_strategies()
>>> len(pool), pool[0] == StrategySpec(optimization_level=0)
(23, True)
>>> sum(s.cutting for s in pool), sum(s.mthree for s in pool), sum(s.zne for s in pool)
(1, 1, 1)
>>> len(default_candidate_strategies(max_candidates=5))
5
>>> set(default_candidate_strategies(seed=1)) == set(pool), default_candidate_strategies(seed=1) == pool
(True, False)
```

### `pareto_front`

`qbalance.search.pareto_front(items, keys) -> list[int]`

Numeric text, including ASCII byte strings, retains its decimal precision when comparing metrics, including values outside the binary64 range.

The indices, in input order, of the non-dominated `(label, metrics)` items, every key minimized. Item $a$ dominates item $b$ when $a_k \le b_k$ for every key $k$ and $a_k < b_k$ for at least one. A missing, non-numeric, or non-finite value (or a `None` metrics mapping) counts as $+\infty$. Items with identical metric vectors are kept or dropped together, and with no keys every item is on the front.

```pycon
>>> from qbalance.search import pareto_front
>>> evaluations = [
...     ("a", {"depth": 10, "two_qubit_ops": 4}),
...     ("b", {"depth": 8, "two_qubit_ops": 6}),
...     ("c", {"depth": 12, "two_qubit_ops": 6}),
...     ("d", {"depth": 8, "two_qubit_ops": 6}),
...     ("e", {"depth": float("nan"), "two_qubit_ops": 1}),
... ]
>>> pareto_front(evaluations, keys=("depth", "two_qubit_ops"))
[0, 1, 3, 4]
>>> pareto_front(evaluations, keys=("depth",))
[1, 3]
```

### `BanditSearcher`

`qbalance.search.BanditSearcher(alpha=1.0, sigma2=1.0)`

The Thompson-sampling surrogate behind `search="bandit"`: a Bayesian linear regression of a candidate's score on its features $\phi(s)$, which are a constant, the optimization level, indicators for SABRE routing, SABRE layout, the noise-aware layout, Pauli twirling, dynamical decoupling, measurement twirling, M3, ZNE, and cutting, and `num_twirls` when the strategy twirls. With the prior $w \sim \mathcal{N}(0, \alpha^{-1} I)$ and observations $y \sim \mathcal{N}(X w, \sigma^2 I)$, for the feature matrix $X$ and scores $y$ observed so far, the posterior is

$$
w \mid X, y \sim \mathcal{N}\!\left(\mu, \Lambda^{-1}\right), \qquad \Lambda = \alpha I + \frac{X^\top X}{\sigma^2}, \qquad \mu = \Lambda^{-1} \frac{X^\top y}{\sigma^2} .
$$

- `observe(spec, score)` records a finite score (lower is better); a non-finite score raises `ValueError`.
- `propose(candidates, rng)` draws $\tilde w \sim \mathcal{N}(\mu, \Lambda^{-1})$ with the NumPy generator `rng` and returns the candidate minimizing $\phi(s)^\top \tilde w$. It compares the sampled scores before rounding, and exact ties go to the first candidate. When the draw uses exact arithmetic to preserve small deviations, its fitted mean stays in the span of the observed features.

`alpha` must be finite and positive. `sigma2` is the noise variance $\sigma^2$: a fixed positive value, or `None` for the sample variance of the observed scores (floored at $10^{-6}$, and 1 until two scores are observed). `adjust` uses `sigma2=None`.

```pycon
>>> import numpy as np
>>> from qbalance.search import BanditSearcher
>>> searcher = BanditSearcher(sigma2=None)
>>> searcher.observe(StrategySpec(optimization_level=0), 0.40)
>>> searcher.observe(StrategySpec(optimization_level=3), -0.20)
>>> searcher.observe(StrategySpec(optimization_level=1), 0.10)
>>> searcher.propose([StrategySpec(optimization_level=level) for level in (0, 2, 3)], rng=np.random.default_rng(0)).optimization_level
3
>>> BanditSearcher(alpha=0.0)
Traceback (most recent call last):
    ...
ValueError: alpha must be a finite positive value
```

## Transpilation (`qbalance.transpile`)

### `compile_ensemble`

`qbalance.transpile.compile_ensemble(circuit, backend, spec, profile=False) -> (instances, metrics)`

Compiles `circuit` once with Qiskit's preset pass manager, which honors `optimization_level`, `layout_method`, `routing_method`, `translation_method`, and `seed_transpiler` (the noise-aware layout is passed as `initial_layout`), and expands the result into its twirl instances: Pauli twirling of the compiled, target-native circuit into `num_twirls` instances; then, per instance, a fresh measurement-twirl pattern (instance $i$ seeded with `seed_suppression` $+\,i$) and, last, dynamical decoupling, so the padding is scheduled around every inserted gate. An idle window can hold a decoupling sequence in its aligned interior, with delays on any off-grid edges. The compiler checks preset schedules for pulse and acquisition alignment and for overlapping operations on quantum or classical wires. Classical timing checks use the scheduler's write latency. Timing rebuilds postpone dependent operations when alignment shifts a preceding pulse. Without twirling there is one instance. A backend without a transpiler `Target` falls back to translation-only compilation, which ignores the optimization level, layout, and routing. The compiler logs a failed noise-aware layout, measurement-twirl insertion, or DD pass and continues. It falls back to the default layout and reports successful DD insertion in `dd_applied`. A failed Pauli twirl or failure to translate an inserted measurement flip raises `QBalanceError`. Both `adjust` and `run_matrix` record the strategy as a compile failure.

The measurement flip uses the target’s X registration on the physical wire, including its alias when one is required. When a target provides no native X on the measured qubit, exactly equivalent native gates can realize the flip. Examples include two SX gates, one native RX($\pi$), or two native RX($\pi/2$) rotations with the corresponding global phase correction. Fixed-angle RX pulses supplied by a target alias retain its registered name and calibrated timing. Exact gate identities preserve the ideal circuit operation. Randomized compiling tailors noise across the ensemble. [Wallman and Emerson](https://arxiv.org/abs/1512.01098)

When the noise-aware search finds a usable placement on a standard Qiskit target without angle bounds, routing excludes couplers calibrated at error 1.0. Angle-bounded targets and fallback compilation use the backend's original target.

On Qiskit releases that copy the circuit phase into each routing layer, QBalance restores the phase that BasicSwap received before routing. Later synthesis can still add the phase required by its gate decompositions.

If the default placement fails for a circuit with sparse native one-qubit aliases, measurements, or resets, the compiler can retry with a placement based on physical support and the circuit's interactions. A logical X can use one supported RX($\pm\pi$) or two supported RX($\pm\pi/2$) pulses with the same sign on its physical wire. If the existing compilation attempts fail, the compiler can retry using these pulses from the canonical `rx` registration, including a new placement when the layout is automatic. The retry can repair a remaining unsupported RX($\pm\pi$) after gate optimization and before scheduling, so other gates can still be optimized. The compiler tries a native X first and applies the phase correction for the selected sign. An explicit label goes on the final pulse. On targets with fixed-angle RX and native SX and RZ, it synthesizes unsupported bound RX rotations from supported gates on the same physical qubit before scheduling. A further retry can replace an unsupported finite bound RX with an exactly equivalent native U on that wire, using the original label and checking support for all three U angles. If the first parameterization is unsupported, it tries the equivalent U with all three angles negated. When those forms are unavailable, the retry can reduce an RX angle outside $[-\pi,\pi]$ to that range and apply the global phase correction for the removed turns. For a bounded U with a variable first angle, the retry can also try a reduction computed from the original rotation's sine and cosine when the preferred tuple falls outside the bounds. If the signed phase angles are unsupported, the retry can replace the phase angle $-\pi/2$ with its equivalent $3\pi/2$. The compiled U carries the registration name used for its schedule.

The compiler matches a controlled gate's control state to its target registration. For a custom `ControlledGate`, it also compares the base gate and closed definition. If a gate's usual name lacks support on its physical wires, the compiler keeps an equivalent alias supported on those wires. When scheduling uses a calibrated alias, the compiled gate carries that registered name and its original implementation. X, RX, and U retain these representations through QPY and backend-aware folding. Timing validation uses the emitted registration. A target alias that would dispatch a different built-in gate is ineligible. When no suitable alias is available, the compiler expands the original implementation into the target basis or reports a translation failure. For annotated controls on custom gates, synthesis uses the gate definition when its name conflicts with a known operation. The phase of that definition contributes to the controlled branch.

For an input circuit that uses a supported canonical fixed-angle RX pulse, the compiler uses Qiskit’s level-0 initialization and gate-optimization stages to preserve the pulse sequence, phase, and labels. The requested preset supplies layout, routing, translation, and scheduling. Circuits that require a retained alias or use canonical logical X synthesis before translation skip the preset optimization stage to preserve those pulses. Layout and scheduling still run. The compiler skips basis translation only when the laid-out operations already have exact physical support. Executing such a circuit requires a backend that recognizes the registered name. When using a standalone simulator with its own basis, transpile the circuit for that simulator first.

When compilation retries an automatic placement, it can use a calibrated XX+YY gate whose operands are reversed and whose phase angle has the opposite sign. This includes native and aliased registrations.

Qiskit’s preset can produce a U gate whose phase angles fall outside the target’s bounds. If the preset reports a missing U angle-wrap handler, QBalance can retry the same preset with a phase repair before angle wrapping. For older Qiskit errors that omit the gate name, QBalance retries when the failed pass identifies U as the only out-of-bounds gate type without a handler. If the existing compilation routes fail for a fixed U calibration, a retry can lift signed U phase angles by a full turn before scheduling. Some releases also skip angle wrapping inside control-flow blocks. When that leaves a bounded U gate unsupported, a final retry can lift its concrete phases on the assigned physical wire before scheduling. Shifts to fixed phase angles must round-trip exactly, and the resulting parameters must match the physical registration.

When optimization makes a sequence of supported U gates with fixed calibration parameters or explicit angle bounds fail to compile, QBalance can retry with Qiskit’s level-0 initialization and gate-optimization stages after the other retries fail. The requested preset still supplies layout, routing, translation, and scheduling. The output must pass the same exact checks against the physical target.

Some Qiskit releases use a control-flow block’s local wire numbers when translating a bounded U gate on a sparse target. QBalance can keep instructions that already have exact support and retry translation of the remaining gates using their assigned physical wires. The repaired circuit retains its control-flow structure and must satisfy the same exact target checks before compilation continues.

QBalance preserves user-provided switch labels when it rebuilds control-flow blocks, including during the preset’s legacy Sabre routing, basis translation, and routing barrier cleanup.

When a preset runs Qiskit's ASAP or ALAP scheduler, QBalance uses that scheduler's duration table for existing operations when padding idle time or validating and rebuilding the schedule. New pulses use the target's durations when the scheduler table has no entry. The target still determines operation support and alignment constraints. A target that registers a different operation under `delay` keeps its idle gaps unpadded. A custom gate named `barrier` uses its calibrated duration.

When the target registers native `swap` in only one operand order on a pair of physical wires, QBalance uses that order before basis translation.
When a SWAP or CX requires a target alias, QBalance emits the registered name with the supported operand order so the backend can use its calibration.
If automatic placement fails for a sparse two-qubit alias, QBalance can retry with a layout that maps the operands to a registered physical pair in the required order.
After the existing placement and synthesis retries are exhausted, automatic placement can also use the registered wires of sparse native gates, including ordered registrations with three or more operands.

Dynamical decoupling uses a pulse only when its emitted name matches the target operation and the pulse has usable timing on that physical wire. If the requested sequence is unavailable, the compiler can use a supported echo. If no compatible sequence exists, it reports `dd_applied=False`.

The metrics describe the whole ensemble:

- `depth`, `size`, `width`, `two_qubit_ops`, `estimated_error`: the maxima over the instances. `depth` and `size` count operations only (see [utilities](#utilities-qbalanceutils)); `two_qubit_ops` counts instructions on exactly two qubits other than `barrier` and `delay`; `estimated_error` is [`estimate_circuit_error`](#estimate_circuit_error). Each counts what one shot executes: a control-flow instruction contributes what its blocks run, a `for_loop`'s body once per index unless its first iteration must break, the costliest reachable branch of an `if_else` or `switch_case`, and a `while_loop`'s or `box`'s body once when it can run. Before computing the metrics, QBalance resolves statically determined conditions and switch selectors, including constant expressions and Boolean operations with a decisive operand. A box synchronizes every wire in its interface, including idle wires.
- `compile_time_s` measures elapsed seconds for layout selection, pass manager construction, transpilation, and the requested suppression passes across all instances.
- `layout_fallback` reports a successful placement retry. `"sparse_alias"` uses physical support for sparse operations to retry a rejected noise-aware placement. `"sabre"` uses SABRE to retry a rejected noise-aware placement or a default level-zero placement that failed during routing.
- `twirl_instances`; `measurement_flip_maps`, one classical-bit flip map per instance, and `measurement_flip_map`, the first of them.
- `dd_applied` (every instance received at least one DD pulse) and, when true, `dd_sequence_applied`.
- `sampling_overhead` gives [`zne_sampling_overhead`](#zne_sampling_overhead) for the strategy's factors and degree when ZNE is enabled. The compile-time default is 1.0. M3 calibration shots and the additional variance of readout correction are outside this estimate. [Scalable mitigation of measurement errors on quantum computers](https://arxiv.org/abs/2108.12518)
- `pass_profile`, with `profile=True` (see [profiling](#profilereport-passprofile-make_callback)).

```pycon
>>> from qbalance.backends import resolve_backend
>>> from qbalance.transpile import compile_ensemble
>>> backend = resolve_backend("fake:generic:5")
>>> instances, metrics = compile_ensemble(
...     ghz(3),
...     backend,
...     StrategySpec(optimization_level=2, routing_method="sabre", pauli_twirling=True, measurement_twirling=True, num_twirls=4),
... )
>>> len(instances), metrics["twirl_instances"]
(4, 4)
>>> metrics["measurement_flip_maps"]
[{0: 1, 1: 1, 2: 1}, {1: 1, 2: 1}, {0: 1}, {0: 1}]
>>> {key: metrics[key] for key in ("depth", "size", "width", "two_qubit_ops", "dd_applied", "sampling_overhead")}
{'depth': 10, 'size': 17, 'width': 5, 'two_qubit_ops': 2, 'dd_applied': False, 'sampling_overhead': 1.0}
>>> round(metrics["estimated_error"], 6)
0.011867
>>> _, zne_metrics = compile_ensemble(ghz(3), backend, StrategySpec(zne=True))
>>> round(zne_metrics["sampling_overhead"], 6)
4.375
```

### `compile_one`

`qbalance.transpile.compile_one(circuit, backend, spec, profile=False) -> (compiled, metrics)`

`compile_ensemble` returning only the first instance. The metrics still describe the whole ensemble; execute every instance from `compile_ensemble` to obtain a twirled result.

```pycon
>>> from qbalance.transpile import compile_one
>>> compiled, one_metrics = compile_one(ghz(3), backend, StrategySpec(optimization_level=1, routing_method="sabre", dynamical_decoupling=True, dd_sequence="XY4"))
>>> one_metrics["dd_applied"], one_metrics["dd_sequence_applied"]
(True, 'XX')
>>> compiled.count_ops()["measure"]
3
```

### `NOISE_AWARE_LAYOUT`

`qbalance.transpile.pipeline.NOISE_AWARE_LAYOUT: str`

The `layout_method` value that selects qbalance's noise-aware layout.

```pycon
>>> from qbalance.transpile.pipeline import NOISE_AWARE_LAYOUT
>>> NOISE_AWARE_LAYOUT
'qbalance_noise_aware'
```

### `estimate_circuit_error`

`qbalance.transpile.estimate_circuit_error(backend, circuit, *, use_emitted_names=None) -> float`

The probability that at least one instruction fails, treating failures as independent:

$$
\varepsilon = 1 - \prod_i \left(1 - e_i\right),
$$

over the circuit's operations $i$, with $e_i$ the backend's calibrated error for that operation on those qubits, clipped to $[0, 1]$. Measurements use the `measure` error or a legacy `readout_error` property. Other gates use the calibration for their ordered qubit tuple and matching target instruction, with legacy calibration as a fallback. Compilation and circuits carrying a transpile layout use the emitted target registration's calibration. Set `use_emitted_names=True` to use this behavior when estimating a physical circuit without a layout. The default for layout-free inputs can use an equivalent fixed-angle alias when computing an estimate. A control-flow instruction contributes the cost of the instructions in its blocks. A `for_loop` counts its reachable iterations. An `if_else` or `switch_case` uses the riskiest branch, and a `while_loop` or `box` counts its body once. The defaults for uncalibrated operations are $10^{-2}$ for two-qubit gates, $2 \times 10^{-2}$ for measurements, and $10^{-3}$ for other gates. On plain Aer this gives a gate-count proxy. Barriers, delays, and simulator directives contribute zero. The estimate omits idle decoherence, so the benefit of dynamical decoupling shows in executed metrics. An unreadable circuit gives 1.0.

```pycon
>>> import math
>>> from qbalance.transpile import estimate_circuit_error
>>> bell_compiled, _ = compile_one(ghz(2, "bell"), backend, StrategySpec(optimization_level=1, routing_method="sabre"))
>>> [(inst.operation.name, [bell_compiled.find_bit(q).index for q in inst.qubits]) for inst in bell_compiled.data]
[('rz', [0]), ('sx', [0]), ('rz', [0]), ('cx', [0, 1]), ('measure', [0]), ('measure', [1])]
>>> errors = [backend.target[inst.operation.name][tuple(bell_compiled.find_bit(q).index for q in inst.qubits)].error for inst in bell_compiled.data]
>>> [round(error, 6) for error in errors]
[0.0, 9.2e-05, 0.0, 0.004317, 0.003559, 0.000584]
>>> round(1 - math.prod(1 - error for error in errors), 6), round(estimate_circuit_error(backend, bell_compiled), 6)
(0.008531, 0.008531)
```

### `noise_aware_initial_layout`

`qbalance.transpile.noise_aware_initial_layout(backend, circuit) -> Layout | None`

The layout behind `layout_method="qbalance_noise_aware"`.

- Physical qubit $p$ gets the error score $r_p - 10^{-3}\left(T_{1,p}/\tilde T_1 + T_{2,p}/\tilde T_2\right)$: its readout error $r_p$, with coherence relative to the backend medians $\tilde T_1$ and $\tilde T_2$ as a tie-breaker (a missing value counts as the median). Legacy coherence times with stated units are converted to seconds before comparison with target calibrations.
- The search reserves physical readout slots for measured logical qubits. On targets with partial native reset support, it also reserves reset-capable qubits for logical qubits that need them. These constraints apply inside control flow too.
- Two logical qubits interact when a gate acts on both. A gate on three or more qubits makes every pair of its qubits interact. `for_loop` contributes the interactions in its reachable iterations. For an `if_else` or `switch_case`, each pair gets its highest weight across the branches.
- With a coupling map, the search excludes couplers with calibrated error 1.0. It places the busiest logical qubit first, then the one most connected to those already placed. It prefers free physical qubits with the fewest routing hops to the placed partners, breaking ties by readout and routing error. A directly coupled pair costs its calibrated two-qubit error. When both orientations of a parameter-free gate are calibrated, the final score also accounts for its direction. A pair $h$ hops apart costs one median two-qubit gate error, three more per extra hop, and any readout error added by routing. The search examines starts in rank order and keeps the cheapest of up to 24 reachable placements. Qiskit chooses its default layout when the search finds no reachable placement.
- Without a coupling map, the best-scoring qubits go to the busiest logical qubits.

Returns `None` when the sizes are unknown, the circuit is wider than the backend, or the search finds no reachable placement.

```pycon
>>> from qbalance.transpile import noise_aware_initial_layout
>>> torino = resolve_backend("fake:ibm:torino")
>>> chain = ghz(8, "chain8")
>>> layout = noise_aware_initial_layout(torino, chain)
>>> physical = [layout[qubit] for qubit in chain.qubits]
>>> physical
[48, 36, 29, 28, 27, 17, 8, 7]
>>> all(torino.coupling_map.distance(a, b) == 1 for a, b in zip(physical, physical[1:]))
True
>>> _, placed = compile_one(chain, torino, StrategySpec(optimization_level=1, layout_method=NOISE_AWARE_LAYOUT, routing_method="sabre"))
>>> placed["two_qubit_ops"], round(placed["estimated_error"], 4)
(7, 0.1702)
```

### `apply_pauli_twirling`

`qbalance.transpile.apply_pauli_twirling(circuit, num_twirls=1, seed=None, target=None) -> list[QuantumCircuit]`

Wraps Qiskit's `pauli_twirl_2q_gates` and returns `num_twirls` circuits. It applies random Pauli gates around CX, CZ, ECR, and iSWAP while preserving the circuit's unitary. With `target`, validated aliases of these operations also receive twirls and retain their registered names. The compiler checks physical qubits inside control-flow blocks, translates off-target gates where possible, and raises `QBalanceError` if a twirl cannot be represented on the target or a selected alias name is used for incompatible operations.

```pycon
>>> from qiskit.quantum_info import Operator
>>> from qbalance.transpile import apply_pauli_twirling
>>> bell_unitary = QuantumCircuit(2)
>>> _ = bell_unitary.h(0)
>>> _ = bell_unitary.cx(0, 1)
>>> twirls = apply_pauli_twirling(bell_unitary, num_twirls=3, seed=1)
>>> len(twirls), all(Operator(t).equiv(Operator(bell_unitary)) for t in twirls)
(3, True)
```

### `apply_measurement_twirling`

`qbalance.transpile.suppression.apply_measurement_twirling(circuit, seed=None) -> (circuit, flip_map)`

Flips each terminal measurement at random: with probability 1/2, an `X` is inserted just before it and its classical bit is recorded in the flip map. A measurement is terminal when no later executed instruction other than `barrier` or `delay` acts on its qubit or classical bit. Zero-iteration loops and instructions after a guaranteed loop exit have no effect on terminal measurement eligibility. Renamed native measurements retain their authored names in both flipped and unflipped copies.

```pycon
>>> from qbalance.transpile.suppression import apply_measurement_twirling
>>> twirled_ghz, flip_map = apply_measurement_twirling(ghz(3), seed=3)
>>> flip_map, twirled_ghz.count_ops().get("x", 0)
({0: 1}, 1)
```

### `apply_measurement_untwirl_counts`

`qbalance.transpile.suppression.apply_measurement_untwirl_counts(counts, flip_map) -> dict`

Undoes the flips on a counts or probability mapping by relabelling its keys: classical bit $c$ is the $c$-th binary digit from the right, register separators are skipped and kept, and outcomes that become equal are summed.

```pycon
>>> from qbalance.transpile.suppression import apply_measurement_untwirl_counts
>>> apply_measurement_untwirl_counts({"101": 7, "000": 3}, {0: 1, 2: 1})
{'000': 7, '101': 3}
>>> apply_measurement_untwirl_counts({"1 01": 5}, {2: 1})
{'0 01': 5}
```

### `normalize_measurement_flip_map`

`qbalance.transpile.suppression.normalize_measurement_flip_map(flip_map) -> dict[int, int]`

Sanitizes a flip map read back from JSON or built by hand: keeps the non-negative integer classical-bit keys (digit strings included) whose flip value is odd, each normalized to 1. Anything that is not a mapping gives `{}`.

```pycon
>>> from qbalance.transpile.suppression import normalize_measurement_flip_map
>>> normalize_measurement_flip_map({"0": 1, "1": 0, "2": 3, "-1": 1, "x": 1})
{0: 1, 2: 1}
```

### `resolve_dd_sequence` and `dd_sequence_label`

`qbalance.transpile.suppression.resolve_dd_sequence(backend, sequence="XY4") -> list[Gate]`, `qbalance.transpile.suppression.dd_sequence_label(gates) -> str`

`resolve_dd_sequence` returns the DD gates for an idle window. `XY4` is X Y X Y, `XX` is X X, and `YY` is Y Y. For a target with timing data, a qubit needs delay support and a usable duration for each pulse in the sequence. Pulse lengths must be whole device ticks and satisfy the target's pulse alignment. If the request has no eligible qubit, the resolver tries `XX` then `YY`, keeping the request when neither is supported. `dd_sequence_label` names a gate sequence.

```pycon
>>> from qbalance.transpile.suppression import dd_sequence_label, resolve_dd_sequence
>>> gates = resolve_dd_sequence(backend, "XY4")
>>> [gate.name for gate in gates], dd_sequence_label(gates)
(['x', 'x'], 'XX')
```

### `build_dd_pass_manager`

`qbalance.transpile.build_dd_pass_manager(backend, sequence="XY4") -> PassManager`

A pass manager that unrolls unsupported gates on three or more qubits, translates to the backend basis, and schedules instructions as late as possible (`ALAPScheduleAnalysis`). It aligns the schedule to the target's pulse and acquisition constraints when needed before padding idle windows (`PadDynamicalDecoupling`).

When a target supplies its own instruction duration table, scheduling and padding both use that table, including its device clock when the target has no separate `dt`. A tick-only duration table works for scheduling and decoupling without a factor for converting ticks to seconds. When timing mixes device ticks and physical units, an available target clock fills in a missing conversion factor for tick calibrations. Preset scheduling and dynamical decoupling use the numeric values of fully bound duration expressions. When a selected gate registration has no usable timing, such as a duration with an unbound parameter, scheduling chooses the timed native gate or a compatible timed alias from that table. This applies to native names and aliases alike.

Global instruction timings work with stock Qiskit targets and provider targets that inherit the stock duration lookup. Bound gates use exact parameter-specific timing rows when available, and the units in those rows contribute to schedule unit selection. The workload cache fingerprints the same effective timing table that compilation uses.

```pycon
>>> from qbalance.transpile import build_dd_pass_manager
>>> dd_manager = build_dd_pass_manager(backend, "XX")
>>> [type(task).__name__ for task in dd_manager.to_flow_controller().tasks]
['Unroll3qOrMore', 'BasisTranslator', 'ALAPScheduleAnalysis', 'PadDynamicalDecoupling']
```

### `ProfileReport`, `PassProfile`, `make_callback`

`qbalance.transpile.profiling.ProfileReport(passes=[])`, `qbalance.transpile.profiling.PassProfile(name, time_s, index)`, `qbalance.transpile.profiling.make_callback(report)`

`ProfileReport` collects one `PassProfile` per pass run; `total_time_s()` sums their times, and `to_json()` serializes them. `make_callback(report)` returns a callback for `PassManager.run(callback=...)` that appends an entry for each pass Qiskit reports. `compile_ensemble(profile=True)` stores `report.to_json()` as `pass_profile`. The report includes basis translation, scheduling, and decoupling passes after the preset manager, with consecutive indices across instances.

```pycon
>>> from qbalance.transpile.profiling import PassProfile, ProfileReport, make_callback
>>> report = ProfileReport()
>>> callback = make_callback(report)
>>> callback(pass_=object(), time=0.25, count=0)
>>> callback(pass_=None, time=0.5, count=1)
>>> report.passes
[PassProfile(name='object', time_s=0.25, index=0), PassProfile(name='UnknownPass', time_s=0.5, index=1)]
>>> report.total_time_s(), report.to_json()["passes"][1]
(0.75, {'name': 'UnknownPass', 'time_s': 0.5, 'index': 1})
>>> _, profiled = compile_one(ghz(3), backend, StrategySpec(), profile=True)
>>> sorted(profiled["pass_profile"]), len(profiled["pass_profile"]["passes"]) > 0
(['passes', 'total_time_s'], True)
```

## Metrics (`qbalance.metrics`)

### `extract_circuit_metrics`

`qbalance.metrics.extract_circuit_metrics(circuit) -> dict[str, int | float]`

Structural metrics of any circuit, with the definitions of the compile metrics: `depth` and `size` over operations (directives excluded), `width` (qubits), `two_qubit_ops` (instructions on exactly two qubits other than `barrier` and `delay`), `measures`, and `t_count` (`t` and `tdg` gates). The counts are of what one shot executes, control-flow blocks included as for the compile metrics. `measures` also includes reachable measurements in authored instruction definitions. Counts use floats when exactly representable and integers otherwise.

Metrics and readout analysis resolve unsigned bitwise conditions when the result is known. For example, AND with zero and OR with a mask that sets every bit determine the result even when the register value varies.

```pycon
>>> from qbalance.metrics import extract_circuit_metrics
>>> circuit = ghz(3)
>>> _ = circuit.t(0)
>>> extract_circuit_metrics(circuit)
{'depth': 4.0, 'size': 7.0, 'width': 3.0, 'two_qubit_ops': 2.0, 'measures': 3.0, 't_count': 1.0}
```

## Execution (`qbalance.execution`)

### `run_counts`

`qbalance.execution.run_counts(backend, circuit, shots=1024, seed_simulator=None, seed_transpiler=None) -> dict[str, int]`

Runs a compiled circuit and returns its counts. A backend without `run` is wrapped in `AerSimulator.from_backend`. The `fake:generic` backend uses Qiskit's noise-free `BasicSimulator` when Aer is absent. Seeds are passed only to `run` methods that accept them. `shots` must be a positive integer and the seeds integers or `None`. Boolean values are rejected. Circuits need at least one measurement, which can be inside control flow or an authored provider instruction definition. The histogram must contain at least one observed shot and fit within the requested and reported shot limits when available. Partial histograms are allowed. Numeric outcomes are formatted using the circuit's classical memory width. Count keys are flat if classical registers do not partition the memory slots in order. Stock Aer receives verified target aliases in a submission copy, including inside control-flow blocks. The copy uses Aer’s native names for renamed measurement, reset, and store instructions. A quantum error configured under a reset's label or alias is applied after the reset. A quantum error under a measurement's label or alias is applied before measurement. If distinct quantum errors match both the native measurement and its label or alias on one wire, the runner reports the conflict before submission. The runner submits an intrinsic gate when supported and can substitute an equivalent unitary for a fixed gate when the selected method supports unitary instructions. For array-valued pulses, it checks the target registration and physical wire order before substitution. It also checks Aer’s memory limit before constructing a new dense matrix. The copy preserves explicit labels and uses the alias name for an unlabeled gate when noise is configured under that name. For open-controlled gates, the runner applies the configured gate noise after the complete operation when the selected method and basis can represent it. For Aer through 0.18.4, the runner prepares an execution copy when needed to remove unread standalone `Bool` declarations, convert literal classical-register indices to direct bit references in stores and conditions, or supply a quantum wire for classical-only `if` instructions, switches, and while loops. The runner translates unsigned-integer casts to Boolean in stores and control flow into explicit nonzero comparisons, and executes Boolean expression switches as equivalent conditional branches. On those Aer versions, standalone classical-variable reads and remapped classical operands in live control-flow blocks raise an error before submission. For a result containing auxiliary experiments, the runner uses the accessor's named `experiment` argument when available to request the selected circuit.

QBalance replaces provably constant `if` and `while` conditions with Boolean literals in the Aer submission copy. When a switch selector is provably constant, the submission includes only the selected case, if one matches. It evaluates computed unsigned-integer switch selectors in mutually exclusive branches. A group of labels sharing a branch uses a balanced Boolean expression. Register-backed comparisons, switch selectors, and register stores can use literal left and right shifts. QBalance translates supported expressions into Boolean operations for Aer, preserving the declared width, truncation, and zero fill. Shifted register stores read the original source bits even when the source and destination share wires. On affected Aer versions, repeated loop indices receive distinct jump labels in the submission copy. QBalance retains the authored parameter values, iteration order, and the scope of each `break` or `continue`.

QBalance lowers wide `AND`, `OR`, and `XOR` register stores into per-bit operations. When a result bit combines live values, it reads the original inputs by ordering writes before changes to their source bits. This covers separate registers, in-place stores, and overlapping layouts with acyclic write dependencies. When a Boolean expression is cast to an unsigned integer, including a Boolean computed from other inputs, the projection preserves its low bit and fills the higher bits with zeros in wide comparisons, switch selectors, and register stores. Computed literal stores with complements or casts wider than 64 bits also use per-bit writes.

Aer submission supports fixed indices into computed unsigned expressions with masks, complements, shifts, and casts. Dynamic reads from registers and computed unsigned expressions are supported when every possible selector address fits the operand width. Fixed and correlated selector bits let reads and writes address registers whose length is not a power of two.

QBalance retries the known wire-truncation load failure for control-flow circuits on `AerSimulator` and legacy `QasmSimulator` once with `enable_truncation=False`. On that retry, QBalance can omit an unused suffix of physical wires from the submitted circuit. Retained wires keep their original indices for gate-specific noise. This recovery also covers local fake backends backed by `AerSimulator` and cutting batches using either simulator. Aer can log the initial load failure.

```pycon
>>> from qbalance.execution import run_counts
>>> counts = run_counts(backend, compiled, shots=1000, seed_simulator=3)
>>> sorted(counts.items(), key=lambda item: -item[1])[:3]
[('111', 498), ('000', 489), ('001', 4)]
>>> run_counts(backend, QuantumCircuit(1, name="idle"))
Traceback (most recent call last):
    ...
ValueError: Circuit 'idle' has no measurements, so executing it yields no counts.
```

### `split_shots`, `instance_flip_maps`, `merge_counts`

`qbalance.execution.ensemble.split_shots(shots, instances) -> list[int]`, `qbalance.execution.ensemble.instance_flip_maps(metrics, instances) -> list[dict]`, `qbalance.execution.ensemble.merge_counts(distributions) -> dict`

Bookkeeping for a twirled ensemble. `split_shots` divides `shots` as evenly as possible, the first `shots % instances` instances taking one extra shot (instances beyond the shot count get 0 and are not run). `instance_flip_maps` returns every instance's normalized flip map from `measurement_flip_maps` (or `measurement_flip_map` for a single instance), raising `ValueError` when the count does not match. `merge_counts` sums counts, or weights, key by key.

```pycon
>>> from qbalance.execution.ensemble import instance_flip_maps, merge_counts, split_shots
>>> split_shots(10, 4), split_shots(2, 3)
([3, 3, 2, 2], [1, 1, 0])
>>> instance_flip_maps({"measurement_flip_maps": [{"0": 1}, {}]}, 2)
[{0: 1}, {}]
>>> merge_counts([{"00": 3, "11": 1}, {"11": 2}])
{'00': 3, '11': 3}
```

### `run_ensemble` and `EnsembleRun`

`qbalance.execution.ensemble.run_ensemble(backend, instances, metrics, *, shots, seed, mthree=False, zne_factors=(), zne_degree=1) -> EnsembleRun`

Readout analysis follows the surviving register bits through literal right shifts, including when a shifted value is compared or used as a switch selector. A store with a literal left shift writes zero in its vacated low positions. The analysis also respects truncation before a later cast widens the value. A fixed-width unsigned complement in a store flips the known bits of the projected value, including padding within that width. A selector with one effective bit keeps its two outcomes distinct in the switch's default arm, including after a shift or a cast. The analysis also uses known AND, OR, and XOR masks to refine equality tests and switch cases. For stores, it tracks each result bit separately, so a mask can establish a known value even when other source bits vary. The analysis follows these bits through nested shifts, complements, and casts, preserving truncation and zero padding at each width. Stores to the same bit or register preserve its readout when they use AND with an all-ones mask, or OR or XOR with zero. Boolean stores likewise preserve the readout with AND true, OR false, or bitwise XOR false.

An unsigned cast of a Boolean supplies known zeros above its low bit. If a dynamic indexed store is provably in range, readout analysis updates only the slots it can address. A mask can establish that bound even for an index with a wide declared type.

The `mthree` argument must be Boolean. The runner records an invalid `zne_factors` collection as `zne_error` and returns the raw counts without submitting any folded runs.

Runs a compiled ensemble the way `Workload.adjust` and `run_matrix` do. `split_shots` divides the budget across instances. Instance $i$ uses simulator stream index $i$. The first stream uses the base seed reduced modulo $2^{63}$. A large odd stride separates subsequent stream seeds because Aer can increment a job seed for each shot. Each instance's counts are untwirled with its own flip map before merging. Register formatting in the merged counts and mitigated probabilities follows the first sampled Qiskit circuit. With `mthree=True`, `mitigate_twirled_counts` receives the raw counts and a dedicated calibration seed. M3 requires a common physical readout map across the sampled instances. It reports an error for reachable measurements inside control flow or instruction definitions. It also checks for classical conditions or stores that depend on a noisy readout, including those inside instruction definitions. ZNE validates the factors and the requested polynomial degree before any folded run. Every factor that realizes 1 reuses the unfolded counts. Each other factor runs a folded ensemble with the same shot shares and its own seed range, even when two requested factors realize the same fold. The $j$-th folded ensemble, starting at 1, runs instance $i$ at stream index $j \cdot n + i$ for $n$ instances. `zne_extrapolate_counts` fits the realized factors over the classical slots that hold measurement results when the circuit exposes them. A conditional readout can contribute safely when its slot is zero on paths where no measurement supplies the value. Bit and register comparisons, Boolean casts of registers, and explicit switch cases can establish that zero within the selected branch. This includes comparisons and switch selectors on fixed-width unsigned complements. An exact self-copy of a classical bit, a register, or a fixed register index preserves its readout. A branch can also establish that a store writes the value already held by the measured bit, preserving its readout on that path. When resolving possible indexed store destinations, repeated references to the same selector bit share its value. The analysis keeps early while-loop iterations separate so a final write can supersede an earlier readout. When a slot also admits a nonzero classical assignment on a reachable path, `EnsembleRun.parity_error` marks parity unavailable and any requested ZNE stops before folding. If partial readouts change the observed shot proportions across instances between fitted factors, ZNE reports an error. An error in the unmitigated runs is raised. Mitigation failures are recorded with the unmitigated counts.

`EnsembleRun` holds `counts` (merged, untwirled). It also holds `mthree_probs` or `mthree_error`, and `zne_probs` or `zne_error`, each `None` when not requested. `zne_realized_factors` is recorded once every folded run has succeeded.

```pycon
>>> from qbalance.execution.ensemble import run_ensemble
>>> members, members_metrics = compile_ensemble(ghz(3), backend, StrategySpec(measurement_twirling=True, num_twirls=4, zne=True))
>>> ensemble_run = run_ensemble(backend, members, members_metrics, shots=1000, seed=7, mthree=True, zne_factors=(1.0, 3.0, 5.0))
>>> counts = ensemble_run.counts
>>> sum(counts.values()), sorted(key for key, count in counts.items() if count > 400)
(1000, ['000', '111'])
>>> mthree_probs, zne_probs = ensemble_run.mthree_probs, ensemble_run.zne_probs
>>> round(sum(mthree_probs.values()), 8), round(sum(zne_probs.values()), 8)
(1.0, 1.0)
>>> ensemble_run.zne_realized_factors, sorted(key for key, value in zne_probs.items() if value > 0.4)
([1, 3, 5], ['000', '111'])
>>> ensemble_run.mthree_error, ensemble_run.zne_error
(None, None)
>>> run_ensemble(backend, members, members_metrics, shots=1000, seed=7, zne_factors=(1.0, 3.0), zne_degree=2).zne_error
'not enough points for requested polynomial degree'
```

## Mitigation (`qbalance.mitigation`)

### `apply_mthree_mitigation`

`qbalance.mitigation.apply_mthree_mitigation(backend, raw_counts, measured_qubits, shots=None, calibration_shots=10000, clbits=None) -> dict[str, float]`

QBalance validates the measurement map and projected count keys before submitting calibration. For ensembles, this check covers every sampled instance.

M3 readout mitigation of one counts mapping: calibrates the readout of `measured_qubits` on the backend with `calibration_shots` shots, corrects the counts, and returns the nearest probability distribution. `measured_qubits` lists the physical qubit feeding each measured classical bit, ordered by classical bit, and `clbits` the classical bit each of them writes; `measured_qubits_by_clbit` and `measured_clbits` (see [utilities](#utilities-qbalanceutils)) derive both from a compiled circuit. When a physical qubit feeds several classical bits, M3 calibrates it once and applies its calibration at each readout position. M3 projects count keys onto the measured bits for correction, then restores register separators and the observed values of the other bits. If a Qiskit `Counts` object has incomplete register coverage, M3 recovers all memory slots from its raw outcomes and uses full-width flat bitstrings. Each bit outside the measurement map must have a fixed value across outcomes with positive counts. Either 0 or 1 is valid. With `clbits=None`, every bit of the keys must be measured. Pass counts exactly as measured, before any untwirling. `shots` is accepted for call-site symmetry and unused. mthree needs `backend.configuration()`, which `GenericBackendV2` (`fake:generic`) lacks, so for those backends the calibration runs on `AerSimulator.from_backend(backend)`, the noisy simulator `GenericBackendV2` itself executes on; every other backend is calibrated on itself. Requires the `mitigation` extra.

```pycon
>>> from qbalance.mitigation import apply_mthree_mitigation
>>> from qbalance.utils import measured_clbits, measured_qubits_by_clbit
>>> raw = run_counts(backend, compiled, shots=4000, seed_simulator=5)
>>> mitigated = apply_mthree_mitigation(backend, raw, measured_qubits_by_clbit(compiled), clbits=measured_clbits(compiled))
>>> round(sum(mitigated.values()), 6), max(mitigated, key=mitigated.get) in ("000", "111")
(1.0, True)
>>> mitigated["000"] + mitigated["111"] > (raw["000"] + raw["111"]) / 4000
True
```

### `mitigate_twirled_counts`

`qbalance.mitigation.mitigate_twirled_counts(backend, raw_counts, flip_maps, measured_qubits, calibration_shots=10000, seed=None, clbits=None) -> dict[str, float]`

M3 for a measurement-twirled ensemble: calibrates once, corrects each instance's raw counts (the calibration describes the physical readout, which only matches counts as measured), untwirls each with its own flip map, combines the instances weighted by their shots, and projects the result onto the nearest probability distribution. Equivalent outcomes are merged across register formats, and the first sampled instance determines the displayed format. On a local simulator, the first calibration job uses `seed` and later jobs use separately derived seeds. `GenericBackendV2` calibrates on a private `AerSimulator` with its active noise settings. Aer and `fake:ibm` snapshots calibrate on the original simulator. Hardware backends run their own calibration jobs. Simulator calibration prepares its states on the original physical qubits using the target's actual X operation or an equivalent sequence in its gate basis. `raw_counts` and `flip_maps` must have the same length and hold at least one shot.

```pycon
>>> from qbalance.mitigation import mitigate_twirled_counts
>>> ensemble, ensemble_metrics = compile_ensemble(ghz(3), backend, StrategySpec(measurement_twirling=True, num_twirls=4))
>>> ensemble_flips = ensemble_metrics["measurement_flip_maps"]
>>> ensemble_raw = [run_counts(backend, member, shots=1000, seed_simulator=seed) for member, seed in zip(ensemble, (20, 4187, 16763, 83579))]
>>> probs = mitigate_twirled_counts(backend, ensemble_raw, ensemble_flips, measured_qubits_by_clbit(ensemble[0]), seed=0, clbits=measured_clbits(ensemble[0]))
>>> sorted(key for key, value in probs.items() if value > 0.4)
['000', '111']
```

### `realized_fold_factor`

`qbalance.mitigation.realized_fold_factor(scale) -> int`

Global folding realizes only odd integer noise factors, so a requested factor $\lambda \ge 1$ runs at

$$
k(\lambda) = \begin{cases} 1 & \text{if } \lambda = 1, \\ \lceil \lambda \rceil & \text{if } \lceil \lambda \rceil \text{ is odd}, \\ \lceil \lambda \rceil + 1 & \text{otherwise}. \end{cases}
$$

Extrapolate against these realized factors, as the workflow does. Decimal text within the supported floating-point range retains its precision for fold validation and extrapolation. A non-finite, boolean, or sub-1 factor raises `ValueError`.

```pycon
>>> from qbalance.mitigation import realized_fold_factor
>>> [realized_fold_factor(factor) for factor in (1.0, 1.2, 2.0, 3.0, 4.0, 5.5)]
[1, 3, 3, 3, 5, 7]
>>> realized_fold_factor(0.5)
Traceback (most recent call last):
    ...
ValueError: scale must be a finite real value >= 1.0
```

### `zne_sampling_overhead`

`qbalance.mitigation.zne_sampling_overhead(factors, degree=1) -> float`

The estimated shot multiplier for ZNE, assuming independent executions with equal variance per shot. For the realized factors $\lambda_1, \dots, \lambda_n$ and the Vandermonde matrix $V_{ij} = \lambda_i^{\,j}$ ($j = 0, \dots, d$ for degree $d$), the least-squares intercept is the linear combination $\hat y_0 = \sum_i c_i y_i$ of the measured values, with $c$ the first row of the pseudo-inverse $V^{+}$. Each execution runs on the full shot budget. Matching the variance of a single unmitigated run takes

$$
\gamma_{\mathrm{ZNE}} = n \sum_{i=1}^{n} c_i^2
$$

times the shots: $4.375$ for the default linear fit at factors $(1, 3, 5)$, where $c = (\tfrac{13}{12}, \tfrac{1}{3}, -\tfrac{5}{12})$; $15.65625$ for a quadratic fit at the same factors; and $7.125$ for a linear fit at $(1, 2, 3)$, which realizes $(1, 3, 3)$. Factors that realize 1 all reuse one unfolded execution. Its coefficient is the sum of their fit weights, so $(1, 1, 3)$ and $(1, 3)$ each cost $5$. The execution workflow also measures the unfolded circuit when it is absent from the fit. This adds one full run to the budget with zero fit weight. For example, $(3, 5)$ costs $25.5$. An invalid factor or degree, fewer than $d + 1$ distinct realized factors, or a multiplier outside floating-point range raises `ValueError`. Compile metrics record the value as `sampling_overhead`.

```pycon
>>> from qbalance.mitigation import zne_sampling_overhead
>>> [round(zne_sampling_overhead(factors, degree), 6) for factors, degree in [((1, 3, 5), 1), ((1, 3, 5), 2), ((1, 2, 3), 1)]]
[4.375, 15.65625, 7.125]
>>> zne_sampling_overhead((1.0, 2.0, 3.0), degree=2)
Traceback (most recent call last):
    ...
ValueError: not enough distinct realized factors for the degree
```

### `fold_global`

`qbalance.mitigation.fold_global(circuit, scale) -> QuantumCircuit`

Folding evaluates constant delay expressions before device tick rounding. A delay that evaluates to zero contributes no idle time.

Global unitary folding. With $U$ the circuit between state preparation and terminal measurement and $k$ the [realized factor](#realized_fold_factor), it builds

$$
U \left(U^\dagger U\right)^{(k-1)/2}
$$

and re-appends the terminal measurements and independent classical stores in their original relative order. It returns `circuit` itself when $k = 1$. The split is made per qubit, so gates listed after another qubit's measurement are folded too. Every measurement must be terminal, or folding raises `ValueError`. A leading `reset` or native `Initialize` runs once before the fold. Delays preceding that preparation on the same wires also run once. Preparation after a gate on the same wire can raise `CircuitError` because it cannot be inverted. Folding reverses the iteration order and inverts the body of reversible static `for` loops. It inverts a reversible branch selected by a constant `if` or `switch`, preserving the conditional structure. For a reversible box, it inverts the body and keeps the box duration, unit, and label. When constructing inverses for Hamiltonian, linear, Pauli, permutation, rotation-vector, state-preparation, or unitary gates with stored definitions, folding reverses the stored body and preserves its delays, metadata, and phase contribution. The selection can use fixed-width unsigned arithmetic, shifts, and complements when their operands are known. A factor above 1 requires a foldable quantum operation or a positive delay. The fold leaves state preparation and readout noise unscaled. Adjoint gates such as `sxdg` may lie outside a backend's basis. Use `fold_global_for_backend` to fold compiled circuits. [Digital Zero Noise Extrapolation](https://arxiv.org/abs/2005.10921)

```pycon
>>> from qbalance.mitigation import fold_global
>>> folded = fold_global(ghz(3), 3)
>>> folded.name, dict(folded.count_ops())
('ghz3_fold3', {'cx': 6, 'h': 3, 'measure': 3})
>>> original = ghz(3)
>>> fold_global(original, 1.0) is original
True
```

### `fold_global_for_backend`

`qbalance.mitigation.fold_global_for_backend(circuit, backend, scale) -> QuantumCircuit`

The inverse-gate translation uses global target registrations and honors any applicable wire-specific registrations.

Folds a compiled circuit and translates it back into the backend's native basis as needed (a level-0 preset pass manager with the identity layout), keeping the physical qubits, the measurement mapping, and the compiled circuit's `TranspileLayout`. A circuit narrower than the backend (an unconstrained simulator such as `AerSimulator()` keeps a circuit's own width) has its gates translated in place instead, so it is not widened onto the whole backend and no qubit or classical bit moves. Folding reuses a named target pulse when that registration supports the inverse on the same physical wires. Explicit noise labels carry over to the inverse. When a fixed native RX($\pi$) supplies its inverse, a global phase correction preserves the unitary without adding pulses. With a concrete backend target, a translation that fails or leaves an unsupported gate raises `QBalanceError`. Backends without usable target information receive the folded circuit directly.

```pycon
>>> from qbalance.mitigation import fold_global_for_backend
>>> folded_compiled = fold_global_for_backend(compiled, backend, 3.0)
>>> set(folded_compiled.count_ops()) <= set(backend.target.operation_names)
True
>>> folded_compiled.layout.final_index_layout() == compiled.layout.final_index_layout()
True
```

### `parity_expectation_value`

`qbalance.mitigation.zne.parity_expectation_value(distribution, *, clbits=None) -> float`

The $Z$-parity expectation over the selected bits of a counts or (quasi-)probability mapping,

$$
\langle Z^{\otimes m} \rangle = \frac{\sum_b (-1)^{|b|}\, p_b}{\sum_b p_b},
$$

Here $|b|$ counts ones in outcome $b$ at the indices in `clbits`. Index 0 is the rightmost bit. Register-separating spaces are ignored. Qiskit `Counts` with incomplete register coverage are read from their full-width raw outcomes. The default uses every bit in the keys. The workflow selects measurement output slots when it computes parity. Malformed bitstrings, mixed memory widths, non-finite weights, or a nonpositive total weight raise `ValueError`. A nonzero Decimal weight that would narrow to zero also raises `ValueError`.

```pycon
>>> from qbalance.mitigation.zne import parity_expectation_value
>>> parity_expectation_value({"000": 480, "111": 470, "001": 50})
-0.04
```

### `zne_extrapolate_counts`

`qbalance.mitigation.zne_extrapolate_counts(factors, counts_per_factor, degree=1, *, clbits=None) -> dict[str, float]`

Extrapolates the parity to zero noise. Use `clbits` to select right-indexed classical slots for the parity fit. The returned probability keys still cover every bit. For each factor $\lambda_i$ it computes $y_i = \langle Z^{\otimes m}\rangle$ from the counts, fits a degree-$d$ polynomial $p$ by least squares, and takes $\hat y_0 = p(0)$. It uses the pooled counts at the factor closest to 1 as the reference distribution, with its even- and odd-parity outcomes rescaled to the masses

$$
P_{\mathrm{even}} = \min\!\left(1, \max\!\left(0, \frac{1 + \hat y_0}{2}\right)\right), \qquad P_{\mathrm{odd}} = 1 - P_{\mathrm{even}},
$$

keeping the shape within each class so the result's parity is $\hat y_0$ clipped to $[-1, 1]$. When a class has zero shots in the reference, it uses the pooled relative counts at the lowest factor that observed that class. Repeated runs at one factor contribute separate observations to the parity fit and are pooled by shot count when forming the distributions. Equivalent outcomes from different register formats share one probability bin, displayed in the first reference sample's format. Pass the realized factors. `factors` must be finite and at least 1, match the number of count mappings, and contain at least $d + 1$ distinct values. Counts must be non-negative integers over binary keys. Outcomes at every factor must have the same classical memory width.

The implementation uses exact rational arithmetic to fit parity-class frequencies and clip the fitted masses before converting them to floats. This preserves small probabilities even when large contributions cancel. When there are exactly $d + 1$ distinct factors, the fit interpolates the mean of the observations at each factor.

```pycon
>>> from qbalance.mitigation import zne_extrapolate_counts
>>> extrapolated = zne_extrapolate_counts(
...     [1, 3, 5],
...     [{"00": 850, "11": 50, "01": 100}, {"00": 700, "11": 100, "01": 200}, {"00": 600, "11": 100, "01": 300}],
... )
>>> {key: round(value, 4) for key, value in extrapolated.items()}
{'00': 0.8972, '11': 0.0528, '01': 0.05}
>>> round(parity_expectation_value(extrapolated), 4)
0.9
```

### `build_runtime_estimator_options`

`qbalance.mitigation.runtime_options.build_runtime_estimator_options(resilience_level=1, enable_gate_twirling=None, enable_measurement_mitigation=None, enable_zne=None, layer_noise_model=None) -> dict`

Builds an IBM Runtime `EstimatorV2` options mapping, omitting options left as `None`. It is a standalone helper: qbalance's own compile and execute path does not call it, and `StrategySpec.resilience_level` is carried into artifacts as metadata only.

```pycon
>>> from qbalance.mitigation.runtime_options import build_runtime_estimator_options
>>> build_runtime_estimator_options(resilience_level=2, enable_gate_twirling=True, enable_zne=True)
{'resilience_level': 2, 'twirling': {'enable_gates': True}, 'resilience': {'zne_mitigation': True}}
```

## Circuit cutting (`qbalance.cutting`)

Requires the `cutting` extra (`qiskit-addon-cutting`).

### `prepare_cutting_experiment`

`qbalance.cutting.prepare_cutting_experiment(circuit, max_subcircuit_qubits, max_backjumps=10000, max_gamma=1e6, max_subexperiments=1024) -> CuttingExperiment | None`

Cutting removes independent stores from static `for` loops while keeping their quantum operations. Terminality checks inspect the loop body, so a barrier that spans a measured qubit can follow its terminal measurement.

Both cutting helpers validate the search limits before planning cuts. `max_backjumps` must be a non-negative integer or `None` for an unlimited backjump budget. `max_gamma` must be a real number at least 1, and positive infinity removes the gamma cutoff.

The width limit must be a positive integer. When a circuit without explicit cut markers fits the limit, the helper returns `None`. For wider or explicitly marked circuits, the observable is the Z-parity of the final measured classical slots. The helper unrolls instructions on three or more qubits and excludes `barrier`, `delay`, independent classical stores, provably inactive control flow, and zero-qubit operations such as global phases from the cut problem. Oversized composite instructions such as two-qubit initialization are expanded through their definitions when the cut finder needs smaller operations. The cut problem also excludes barriers and delays exposed by decomposition. A defined operation that shares a reserved name is expanded before the cut finder sees it, so a name such as `delay` cannot hide a quantum gate. For circuits with active qubits, removed idle qubits contribute $+1$ analytically. If the circuit only measures idle qubits, it groups the measured wires into subcircuits of bounded width. A circuit with neither active qubits nor measurements returns `None`. When the connected parts fit after applying any explicit cut markers, those parts are used as the partitions. Otherwise, `find_cuts` searches for additional cuts with the existing boundaries in place. QBalance uses `num_samples=inf` and retains every nonzero quasi-probability term, including weights below the add-on’s probability cutoff. Each subexperiment uses a deterministic name `<circuit>_cut_<label>` and quantum register `q` so runs can reuse its compilation. For circuits requiring cutting, non-terminal measurements, reachable classically controlled operations, or more than `max_subexperiments` subexperiments raise `ValueError`.

The planner exposes explicit cut markers in stored composite instruction definitions, even when the original circuit fits the width limit. It splits oversized static `for_loop` instructions, including nested loops, into smaller loops when each group of connected quantum gates fits the width limit. Each resulting loop keeps the original iteration values and parameter bindings. Static loops retain their break and continue operations when the planner removes independent classical stores. Measurements in stored definitions are checked in the enclosing circuit's order. For a group of terminal readouts, the observable uses the last measurement into each classical output slot. A qubit that supplies an even number of those slots contributes identity. An explicit two-qubit QPD marker with a `basis_id` runs just that map with coefficient 1 and adds no sampling overhead. A cut with sampling overhead outside the finite floating-point range raises `ValueError` before experiment generation.

### `CuttingExperiment`

`qbalance.cutting.CuttingExperiment(subexperiments, coefficients, subobservables, measured_qubits, metadata={})`

The subexperiment circuits per partition label, the quasi-probability coefficients, the observable per label, the measured qubits, and `metadata`: `cut_count`, `cut_types`, `sampling_overhead` (the cut's quasi-probability overhead $\prod_c \gamma_c^2$, 9 per cut CNOT), `num_subcircuits`, `subcircuit_widths`, and `num_subexperiments`. The overhead uses exact coefficient magnitudes and rounds the final product once. `qbalance.cutting.addon_cutting.MAX_SUBEXPERIMENTS` is the default limit, 1024.

```pycon
>>> from qbalance.cutting import prepare_cutting_experiment
>>> from qbalance.cutting.addon_cutting import MAX_SUBEXPERIMENTS
>>> experiment = prepare_cutting_experiment(ghz(6), max_subcircuit_qubits=4)
>>> experiment.metadata
{'cut_count': 1, 'cut_types': ['Gate Cut'], 'sampling_overhead': 9.0, 'num_subcircuits': 2, 'subcircuit_widths': [4, 2], 'num_subexperiments': 12}
>>> {label: len(circuits) for label, circuits in experiment.subexperiments.items()}, experiment.measured_qubits
({0: 6, 1: 6}, [0, 1, 2, 3, 4, 5])
>>> prepare_cutting_experiment(ghz(3), max_subcircuit_qubits=4) is None, MAX_SUBEXPERIMENTS
(True, 1024)
```

### `combine_subexperiment_metrics`

`qbalance.cutting.combine_subexperiment_metrics(metrics, experiment) -> dict`

Candidate metrics for a cut strategy. Every subexperiment runs as a circuit of its own, so `depth`, `size`, `width`, and `two_qubit_ops` are the maxima over their compile metrics. `estimated_error` is the largest finite estimate, or `None` when no estimate is available. `compile_time_s` is the total, `dd_applied` holds when every subexperiment was padded, and the experiment's metadata is merged in. An empty `metrics` raises `ValueError`.

```pycon
>>> from qbalance.cutting import combine_subexperiment_metrics
>>> compiled_subexperiments, sub_metrics = {}, []
>>> for label, circuits in experiment.subexperiments.items():
...     compiled_subexperiments[label] = []
...     for sub in circuits:
...         sub_compiled, sub_m = compile_one(sub, backend, StrategySpec(optimization_level=1, routing_method="sabre"))
...         compiled_subexperiments[label].append(sub_compiled)
...         sub_metrics.append(sub_m)
>>> cut_metrics = combine_subexperiment_metrics(sub_metrics, experiment)
>>> {key: cut_metrics[key] for key in ("depth", "width", "two_qubit_ops", "cut_count", "sampling_overhead", "num_subexperiments")}
{'depth': 9, 'width': 5, 'two_qubit_ops': 3, 'cut_count': 1, 'sampling_overhead': 9.0, 'num_subexperiments': 12}
```

### `run_cutting_experiment`

`qbalance.cutting.run_cutting_experiment(experiment, compiled, backend, shots, seed=None) -> float`

Runnable legacy backends can participate without a transpiler target. When a backend lacks `max_circuits`, the runner uses `configuration().max_experiments` if available to limit each batch.

Validation checks the final values in the reconstruction registers. Conditional measurements into ancillary registers are allowed. A measured reconstruction slot must receive a measurement on every path.

Runs the compiled subexperiments (per label, in the experiment's order) through `BackendSamplerV2` with `shots` shots each and reconstructs the original circuit's $\langle Z^{\otimes m}\rangle$. It keeps products of signed basis coefficients and shot-parity ratios exact until rounding the final estimate. When the backend accepts `seed_simulator`, QBalance derives a separate seed for each submitted batch from the explicit `seed` or, when omitted, a non-negative seed configured on the backend. This includes batches created when a partition exceeds the backend's circuit limit. Seeds stay in the non-negative signed 64-bit range. A circuit that measured nothing raises `ValueError`. Before submitting any jobs, the runner checks that the compiled partitions and subexperiment counts match and that the reconstruction registers retain their measurement slots. Cutting batches on stock `AerSimulator` use the same verified gate-alias lowering as `run_counts`, preserving labels used by the noise model. Failed backend results and outcomes wider than the subexperiment's classical memory raise before reconstruction. A GHZ state on an even number of qubits has parity exactly $+1$. The noisy backend here gives:

```pycon
>>> from qbalance.cutting import run_cutting_experiment
>>> round(run_cutting_experiment(experiment, compiled_subexperiments, backend, shots=4000, seed=1), 4)
0.9474
```

### `evaluate_cutting_experiment`

`qbalance.cutting.evaluate_cutting_experiment(experiment, backend, compile_subexperiment, *, execute, shots, seed=None) -> dict`

How `Workload.adjust` and `run_matrix` evaluate a cut candidate. The function validates that `execute` is Boolean before compiling any subexperiments. `compile_subexperiment(circuit)` returns `(instances, metrics)` for one subexperiment. A cut strategy cannot twirl, so the first instance is the one that runs. The result is `combine_subexperiment_metrics` of the compiled subexperiments. With `execute=True` it adds `cut_parity_expval` from `run_cutting_experiment` and `cut_shots_total` ($\text{shots}\times$`num_subexperiments`), or `exec_error` when the run fails. Compilation or metric aggregation failures yield `compile_error` together with the cut's metadata.

```pycon
>>> from qbalance.cutting import evaluate_cutting_experiment
>>> sabre = StrategySpec(optimization_level=1, routing_method="sabre")
>>> cut_run = evaluate_cutting_experiment(experiment, backend, lambda sub: compile_ensemble(sub, backend, sabre), execute=True, shots=4000, seed=1)
>>> round(cut_run["cut_parity_expval"], 4), cut_run["cut_shots_total"], cut_run["depth"]
(0.9474, 48000, 9)
>>> def too_wide(circuit):
...     raise ValueError("subcircuit is wider than the device")
>>> evaluate_cutting_experiment(experiment, backend, too_wide, execute=True, shots=4000)
{'compile_error': 'subcircuit is wider than the device', 'cut_count': 1, 'cut_types': ['Gate Cut'], 'sampling_overhead': 9.0, 'num_subcircuits': 2, 'subcircuit_widths': [4, 2], 'num_subexperiments': 12}
```

### `find_cuts_best_effort`

`qbalance.cutting.find_cuts_best_effort(circuit, max_subcircuit_qubits, max_backjumps=10000, max_gamma=1e6) -> (cut_circuit, metadata)`

Uses `qiskit_addon_cutting.find_cuts` to search for additional cuts with the requested optimization parameters and subcircuit width. The circuit must carry no classical bits. Independent static loop gates can form separate partitions when the loop bodies contain no scheduling directives. Existing gate and wire cuts define the boundaries for any additional cuts. Barriers that cross these boundaries are split into per-partition barriers. The returned circuit uses the original wires and the metadata counts all cuts and their combined sampling overhead. `max_gamma` limits the optimizer search for additional cuts. Its greedy fallback can exceed that cutoff.

The finder searches only components that exceed the width limit. Independent components that already fit can retain static loops, unbound gates, and opaque hardware instructions. Inside a larger component, the finder keeps both operands of an undecomposable two-qubit gate together at that gate and searches for cuts around it. A defined gate's matrix can inform the search even when the plan ultimately retains the original operation.

```pycon
>>> from qbalance.cutting import find_cuts_best_effort
>>> unitary_chain = QuantumCircuit(4)
>>> _ = unitary_chain.h(0)
>>> for q in range(3):
...     _ = unitary_chain.cx(q, q + 1)
>>> _, cut_meta = find_cuts_best_effort(unitary_chain, max_subcircuit_qubits=2)
>>> cut_meta["cuts"], float(cut_meta["sampling_overhead"])
([('Gate Cut', 2)], 9.0)
```

## Diagnostics (`qbalance.diagnostics`)

Distances between two one-dimensional samples with optional weights. Negative weights are clipped to 0 and the rest normalized to sum to 1 (uniform when none are given or all are 0), and each sample defines the weighted empirical CDF

$$
F(t) = \sum_{i \,:\, x_i \le t} \tilde w_i, \qquad \tilde w_i = \frac{\max(w_i, 0)}{\sum_j \max(w_j, 0)} .
$$

Samples must be non-empty, one-dimensional, and finite. Weights must be finite and match the sample length. A violation raises `ValueError`. Integer coordinates and weights retain their precision when float64 would erase a distinction. Numeric text is read as binary64. Mixed sequences preserve native numeric values, including scalars wrapped in zero-dimensional NumPy arrays. `BalancedWorkload.summary()` and `covars()` apply these to the baseline and selected metric values.

- `weighted_cdf(x, w=None) -> (support, cdf)`: the sorted distinct values and $F$ at each of them (the last is exactly 1). It accumulates weights exactly and rounds each cumulative probability once.
- `ks_1d(x1, x2, w1=None, w2=None) -> float`: the Kolmogorov-Smirnov statistic $\sup_t |F_1(t) - F_2(t)|$.
- `cvm_1d(x1, x2, w1=None, w2=None) -> float`: the Cramér-von Mises distance $\int_{-\infty}^{\infty} \left(F_1(t) - F_2(t)\right)^2 dt$, integrated over $t$, so it carries the metric's units.
- `emd_1d(x1, x2, w1=None, w2=None) -> float`: the earth mover's (Wasserstein-1) distance $\int_{-\infty}^{\infty} |F_1(t) - F_2(t)|\, dt$.

```pycon
>>> from qbalance.diagnostics import cvm_1d, emd_1d, ks_1d, weighted_cdf
>>> weighted_cdf([3, 1, 3, 2])
(array([1., 2., 3.]), array([0.25, 0.5 , 1.  ]))
>>> [round(distance([1, 2, 3], [2, 3, 4]), 6) for distance in (ks_1d, emd_1d, cvm_1d)]
[0.333333, 1.0, 0.333333]
>>> emd_1d([0, 10], [0, 10], w1=[1, 0], w2=[0, 1])
10.0
>>> ks_1d([], [1])
Traceback (most recent call last):
    ...
ValueError: Input samples must be non-empty.
```

## Backends (`qbalance.backends`)

### `resolve_backend`

`qbalance.backends.resolve_backend(spec_or_obj) -> BackendLike`

Resolves a backend spec through the `qbalance.backends` entry points: the part before the first `:` selects the plugin, which receives the whole spec. Anything that is not a string is returned unchanged. An empty spec or an unknown kind raises `QBalanceError` listing the available kinds. `qbalance.backends.resolver.BackendLike` is the type alias (`Any`) of what a plugin returns. The built-in specs:

- `fake:generic:<n>` or `fake:generic:<n>:<seed>`: a `GenericBackendV2` with $n \ge 2$ qubits whose calibration data is drawn from `seed` (0 by default), so a spec always yields the same backend.
- `fake:ibm:<name>`: an IBM device snapshot from `qiskit_ibm_runtime.fake_provider` (`sherbrooke` resolves to `FakeSherbrooke`); needs the `runtime` extra.
- `aer:simulator` resolves an ideal `AerSimulator`. `aer:from_backend:<spec>` converts the resolved backend, for example `aer:from_backend:fake:ibm:kyiv`. When the nested spec resolves to a stock `AerSimulator`, the wrapper uses its effective noise model, target, and runtime options. For a device target, the simulator uses the canonical readout calibration when available and falls back to named measurement calibrations when they agree on a wire's probabilities. Both forms require the `aer` extra.

Whitespace around the parts is ignored. A malformed spec raises `QBalanceError`, and a missing optional package `OptionalDependencyError`.

```pycon
>>> from qbalance.backends import resolve_backend
>>> generic = resolve_backend("fake:generic:5:3")
>>> type(generic).__name__, generic.num_qubits
('GenericBackendV2', 5)
>>> resolve_backend("fake : ibm : sherbrooke").name
'fake_sherbrooke'
>>> type(resolve_backend("aer:from_backend:fake:generic:5")).__name__
'AerSimulator'
>>> resolve_backend(generic) is generic
True
>>> resolve_backend("mock:5")
Traceback (most recent call last):
    ...
qbalance.errors.QBalanceError: Unknown backend kind 'mock'. Available: ['aer', 'fake']
```

### `fake.resolve` and `aer.resolve`

`qbalance.backends.fake.resolve(spec)`, `qbalance.backends.aer.resolve(spec)`

The built-in plugin functions registered as the `fake` and `aer` entry points; each parses the full spec as described above.

```pycon
>>> from qbalance.backends import aer, fake
>>> fake.resolve("fake:generic:3").num_qubits
3
>>> type(aer.resolve("aer:simulator")).__name__
'AerSimulator'
>>> fake.resolve("fake:generic:1")
Traceback (most recent call last):
    ...
qbalance.errors.QBalanceError: fake:generic requires at least 2 qubits
```

### `list_plugins`

`qbalance.plugins.list_plugins() -> dict[str, list[str]]`

The names registered in the `qbalance.backends`, `qbalance.objectives`, and `qbalance.reports` entry-point groups, sorted. Registering a `qbalance.backends` entry point (a function taking the spec string and returning a backend) makes its kind resolvable wherever a backend spec is accepted. The other two groups are only listed: nothing resolves them yet.

```pycon
>>> from qbalance.plugins import list_plugins
>>> list_plugins()
{'qbalance.backends': ['aer', 'fake'], 'qbalance.objectives': ['default'], 'qbalance.reports': ['html', 'markdown']}
```

## Reports (`qbalance.reports`)

### `render_markdown` and `render_html`

`qbalance.reports.render_markdown(matrix_json, out_dir) -> Path`, `qbalance.reports.render_html(matrix_json, out_dir) -> Path`

Render `report.md` or `report.html` into `out_dir` (created when missing) from a matrix JSON file. Rows are grouped per backend and per strategy label (`strategy_key`). Each row shows the means over its trials of `depth`, `two_qubit_ops`, `estimated_error`, and `compile_time_s` over finite values, plus `failed trials` as `k/n`. The tables sort by unrounded mean depth, then by unrounded mean two-qubit count. Missing means show as `nan` and sort last within their sort key. Strategies tied on both means keep their input order. Large JSON integer metrics keep their precision whether stored as numbers or quoted counts. The HTML report escapes every value and needs the `report` extra (`jinja2`). An unreadable or malformed matrix raises `ValueError`.

```pycon
>>> from qbalance.reports import render_html, render_markdown
>>> write_json("tiny_matrix.json", {"version": 1, "results": [
...     {"circuit": "bell", "backend": "fake:generic:5", "strategy": {"optimization_level": 1},
...      "metrics": {"depth": 4, "two_qubit_ops": 1, "estimated_error": 0.02, "compile_time_s": 0.01}},
...     {"circuit": "ghz3", "backend": "fake:generic:5", "strategy": {"optimization_level": 1},
...      "metrics": {"depth": 6, "two_qubit_ops": 2, "estimated_error": 0.04, "compile_time_s": 0.03}},
...     {"circuit": "bell", "backend": "fake:generic:5", "strategy": {"optimization_level": 3, "mthree": True},
...      "metrics": {"depth": 3, "two_qubit_ops": 1, "estimated_error": 0.01, "compile_time_s": 0.05, "mthree_error": "calibration failed"}},
... ]})
>>> print(render_markdown("tiny_matrix.json", "report").read_text(), end="")
# qbalance report
<BLANKLINE>
Matrix: `tiny_matrix.json`
<BLANKLINE>
## Backend: `fake:generic:5`
<BLANKLINE>
| Strategy | mean depth | mean 2q ops | mean est error | mean compile time (s) | failed trials |
|---|---:|---:|---:|---:|---:|
| `opt3,mthree` | 3 | 1 | 0.01 | 0.05 | 1/1 |
| `opt1` | 5 | 1.5 | 0.03 | 0.02 | 0/2 |
>>> render_html("tiny_matrix.json", "report").name
'report.html'
```

### `qbalance.reports.common`

- `load_matrix(path, *, preserve_decimal=False) -> dict` reads a matrix JSON object and raises `ValueError` for invalid input. Reports use `preserve_decimal=True` to retain the precision of decimal tokens within the supported floating-point range.
- `matrix_results(data) -> list[dict]`: checks that every result row has a non-empty string `backend`, a `strategy` object, and an object (or missing or `null`) `metrics`, and returns the normalized rows.
- `strategy_key(spec) -> str`: the row label. It names every knob that changes behavior (`opt<level>`, `layout=`, `route=`, `xlate=`, a non-zero transpiler seed `seedt=`, `twirl<n>`, `dd=<sequence>`, `meas_twirl` or `meas_twirl<n>`, a non-zero suppression seed `seeds=`, `mthree`, `zne` with a non-default degree `zdeg=` and factors `zf=`, `cut<n>`, `res=`), so strategies that run differently never share a label.
- `aggregate(rows) -> dict`: the per-metric means shown in the tables.
- `failed_trials(rows) -> int`: how many rows record one of `FAILURE_KEYS`.
- `sort_value(value) -> float`: a sort key that maps missing, non-numeric, and non-finite values to $+\infty$.

```pycon
>>> from qbalance.reports.common import FAILURE_KEYS, aggregate, failed_trials, load_matrix, matrix_results, sort_value, strategy_key
>>> rows = matrix_results(load_matrix("tiny_matrix.json"))
>>> [strategy_key(row["strategy"]) for row in rows]
['opt1', 'opt1', 'opt3,mthree']
>>> strategy_key({"optimization_level": 2, "routing_method": "sabre", "measurement_twirling": True, "num_twirls": 8, "zne": True, "zne_factors": [1, 3, 7]})
'opt2,route=sabre,meas_twirl8,zne,zf=1|3|7'
>>> aggregate(rows[:2])
{'depth': 5.0, 'two_qubit_ops': 1.5, 'estimated_error': 0.03, 'compile_time_s': 0.02}
>>> failed_trials(rows), FAILURE_KEYS
(1, ('compile_error', 'cutting_error', 'exec_error', 'mthree_error', 'zne_error'))
>>> sort_value(float("nan")), sort_value("3.5")
(inf, 3.5)
```

## Compile cache (`qbalance.cache`)

`Workload.adjust` caches compiled ensembles on disk. The cache key includes the cache format and Qiskit versions, installed transpiler and synthesis plugin registrations and versions, translation equivalence rules, effective SABRE trial counts, backend spec and name, available physical qubits, ordered coupling edges and calibration data, target instruction signatures and definitions, timing constraints and instruction duration overrides from the backend or target, backend-selected translation and scheduling plugins, legacy basis gates, the circuit's QPY fingerprint, the strategy JSON, and the profile flag. After an evaluation that can submit backend jobs or invoke a custom objective, the next compilation refreshes both the calibration and compiler fingerprints. The workflow compiles directly for angle-bounded targets, session equivalence rules that differ from the standard library, unset seeds for compilation or enabled twirling, and failures to identify the inputs or locate the cache. It also bypasses caching for circuit details that QPY cannot represent faithfully, including custom Python circuit and operation types, subclasses of literal sequences and arrays, affected legacy parameter expressions, and Rust QPY loop indices backed by a parameter-vector element. The check includes circuits nested in instruction arguments and runs again before storing a compiled ensemble. It recompiles unreadable entries and logs a failed cache write while keeping the compiled result.

- `CacheEntry(key, dir)` records an absolute directory for the entry when it is created.
- `cache_dir(root=None) -> Path` returns the absolute path for `<root>/cache`. The root defaults to the platform cache directory (`qbalance.utils.default_cache_dir()`).
- `get_entry(key, root=None) -> CacheEntry`: the entry at `<cache_dir>/<key[:2]>/<key>`.
- `fingerprint_circuit(circuit) -> str` returns the SHA-256 hex digest of normalized QPY data. With the Python writer, custom-operation registry identifiers are assigned deterministically. For QPY v16 through v18, the fingerprint normalizes the custom-operation, extra layout-register, and supported parameter-expression symbol tables. With v18 it also orders the parameter-vector table and updates its index references. The fingerprint preserves parameter UUIDs, expression operation order, ancilla ownership and membership, physical layout mappings, and the order of attached registers.
- `save_compiled(entry, circuit, meta)` serializes the circuits and metadata before writing either file. It writes each file atomically in the same resolved directory and records a digest of the QPY bytes in `meta.json`. If writing `compiled.qpy` fails, it restores the previous metadata when possible.
- `load_compiled_ensemble(entry) -> (circuits, meta) | None` reads each cached circuit and its metadata from the same resolved directory. It validates stored measurement flip maps and restores their keys to integers. Cached schedules restore each circuit's instruction start times, duration, and time unit. Malformed measurement flip maps or classical slots outside the cached circuit's width raise an error so the workflow recompiles. Workload adjustment also recompiles entries with flips on unmeasured slots or flips recorded for a strategy with measurement twirling disabled. A missing file or mismatched QPY digest is a cache miss, which can happen after an interrupted write or during concurrent writes. Older entries without schedules or a digest also load.
- `load_compiled(entry) -> (circuit, meta) | None`: the first circuit only.

```pycon
>>> from qbalance.cache import CacheEntry, cache_dir, fingerprint_circuit, get_entry, load_compiled, load_compiled_ensemble, save_compiled
>>> entry = get_entry("ab" * 32, root=Path("my-cache"))
>>> isinstance(entry, CacheEntry), entry.dir.relative_to(cache_dir(Path("my-cache"))).as_posix()
(True, 'ab/abababababababababababababababababababababababababababababababab')
>>> load_compiled(entry) is None
True
>>> save_compiled(entry, [ghz(2), ghz(3)], {"measurement_flip_maps": [{"0": 1}, {}]})
>>> circuits, meta = load_compiled_ensemble(entry)
>>> [c.num_qubits for c in circuits], meta
([2, 3], {'measurement_flip_maps': [{0: 1}, {}]})
>>> load_compiled(entry)[0].num_qubits
2
>>> fingerprint_circuit(ghz(2)) == fingerprint_circuit(ghz(2)), len(fingerprint_circuit(ghz(2)))
(True, 64)
```

## Utilities (`qbalance.utils`)

- `measured_qubits_by_clbit(circuit) -> list[int]`: the qubit last measured into each measured classical bit, ordered by classical bit (`range(num_qubits)` when no measurement can be read). A reachable measurement inside a control-flow block or an authored instruction definition raises `ValueError` because it can change the physical readout map.
- `measured_clbits(circuit) -> list[int] | None`: those classical bits, increasing (`None` when no measurement can be read); raises `ValueError` like `measured_qubits_by_clbit`.
- `operation_depth(circuit) -> int` and `operation_size(circuit) -> int`: depth and size counting operations only. `barrier`, `delay`, and other directives add nothing, although they still synchronize the wires they span, so the idle delays dynamical decoupling inserts are not billed as depth. Where Qiskit counts a control-flow instruction as one operation, these count what its blocks run (see `control_flow_cost`), so a loop of ten gates is no shallower or smaller than the ten gates; a circuit without control flow gets Qiskit's own `depth` and `size`.
- `control_flow_cost(operation, block_cost, *, repeat, worst)`: what one execution of a control-flow instruction costs, from `block_cost` of each block: `repeat(body, n)` for a `for_loop` over `n` indices, `worst` of the branches for an `if_else` or `switch_case` (an `if` without `else` is its body), and the body once for a `while_loop` or `box`; `None` for an instruction without blocks.
- `executed_operation_count(circuit, counts) -> int` and `two_qubit_operation_count(circuit) -> int`: the operations one shot executes for which `counts(operation, qubits)` holds, a control-flow instruction contributing its blocks' count instead of itself; the second counts two-qubit operations other than directives.
- `is_terminal_measurement(data, index, *, within_readout_group=False) -> bool` checks for later use of the measured qubit or its classical bit. With `within_readout_group=True`, later measurements can target the same qubit or classical bit. `data` holds `(operation, qubits, clbits)` triples. `SCHEDULING_DIRECTIVES` is `frozenset({"barrier", "delay"})`.
- `instruction_parts(entry) -> (operation, qubits, clbits)`, `shares_bit(bits, other) -> bool`, and `bit_index(circuit, bit) -> int`: accessors that also accept tuple-style instructions and bit objects without `find_bit`.
- `validate_integral(name, value, *, positive=False, non_negative=False) -> int`: validates an integer option, rejecting booleans, and returns it as an `int`; `validate_flag(name, value) -> bool` accepts only booleans (NumPy's included) and returns a `bool`.
- `backend_display_name(backend) -> str`: a backend's name, whether `name` is an attribute or a method, falling back to its class name.
- `stable_hash_bytes(data) -> str` and `stable_hash_str(s) -> str`: SHA-256 hex digests, stable across processes (unlike `hash()`).
- `atomic_write_bytes(path, data)` writes to a temporary file beside the destination, then renames it into place. The file gets the permissions the umask gives any new file.
- `dump_json(path, obj)` writes sorted, indented JSON atomically. It converts NumPy numeric and boolean scalars to native Python values and writes non-finite float values as `null`.
- `load_json(path)` reads UTF-8, UTF-16, and UTF-32 JSON, including files with a byte-order mark.
- `replacing_directory(target, *, overwrite=True)` yields an empty staging directory beside `target`. With `overwrite=False`, an existing destination causes `FileExistsError`, including when it appears during staging. When the block completes, an existing directory and the staging directory exchange places on filesystems that support atomic exchange. The destination stays visible throughout the swap. Other replacements move the old entry aside and restore it if publication fails. If the staging block raises, the staging directory is removed and the destination is left untouched. The new directory keeps the permissions it received at creation. `save_dataset`, `BalancedWorkload.save`, and `qbalance compile` write through it.
- `default_cache_dir(app="qbalance") -> Path`: the platform user cache directory for `app`.

```pycon
>>> from qbalance import utils
>>> partial = QuantumCircuit(3, 3)
>>> _ = partial.h(0)
>>> _ = partial.measure(2, 0)
>>> _ = partial.measure(0, 2)
>>> utils.measured_qubits_by_clbit(partial), utils.measured_clbits(partial)
([2, 0], [0, 2])
>>> padded = QuantumCircuit(2)
>>> _ = padded.x(0)
>>> _ = padded.delay(100, 1)
>>> _ = padded.barrier()
>>> _ = padded.x(1)
>>> padded.depth(), utils.operation_depth(padded), padded.size(), utils.operation_size(padded)
(2, 2, 3, 2)
>>> parts = [utils.instruction_parts(inst) for inst in ghz(2).data]
>>> [utils.is_terminal_measurement(parts, i) for i, (op, _, _) in enumerate(parts) if op.name == "measure"]
[True, True]
>>> utils.SCHEDULING_DIRECTIVES == {"barrier", "delay"}, utils.shares_bit(parts[1][1], parts[2][1])
(True, True)
>>> utils.validate_integral("shots", 5, positive=True), utils.validate_integral("seed", 0, non_negative=True)
(5, 0)
>>> utils.validate_integral("shots", True, positive=True)
Traceback (most recent call last):
    ...
ValueError: shots must be a positive integer
>>> utils.validate_flag("execute", "no")
Traceback (most recent call last):
    ...
ValueError: execute must be a boolean
>>> utils.backend_display_name(backend), utils.stable_hash_str("qbalance")[:16]
('generic_backend_5q', '4d17798e357ac5e8')
>>> utils.dump_json(Path("out/data.json"), {"b": 1, "a": [1, 2]})
>>> print(Path("out/data.json").read_text())
{
  "a": [
    1,
    2
  ],
  "b": 1
}
>>> utils.load_json(Path("out/data.json"))
{'a': [1, 2], 'b': 1}
>>> with utils.replacing_directory(Path("out/run")) as staging:
...     _ = (staging / "result.txt").write_text("done")
>>> try:
...     with utils.replacing_directory(Path("out/run")) as staging:
...         _ = (staging / "partial.txt").write_text("half")
...         raise RuntimeError("interrupted")
... except RuntimeError:
...     pass
>>> sorted(p.name for p in Path("out/run").iterdir()), sorted(p.name for p in Path("out").iterdir())
(['result.txt'], ['data.json', 'run'])
>>> utils.default_cache_dir().name
'qbalance'
```

## Logging (`qbalance.logging`)

`qbalance.logging.get_logger(name="qbalance") -> logging.Logger` returns a standard logger. The first call installs one stream handler on the `qbalance` package logger (format `time | level | name | message`), but only when neither that logger nor the root logger has a handler. Records always propagate, and the handler prints only those emitted while the root logger has no handler, so an application that configures logging keeps full control whether it does so before or after importing qbalance, and no record is printed twice. The package logger's level is left unset, so it follows the root logger's (`WARNING` by default). `LOGGER_NAME` is `"qbalance"`.

```pycon
>>> from qbalance.logging import LOGGER_NAME, get_logger
>>> LOGGER_NAME, get_logger("qbalance.transpile").name
('qbalance', 'qbalance.transpile')
```

## Errors (`qbalance.errors`)

`QBalanceError`, a `RuntimeError`, is raised for failures qbalance detects itself: an unknown or malformed backend spec, a circuit with no feasible candidate, a cut finder the installed addon lacks. `OptionalDependencyError`, a `QBalanceError`, names the extra to install when an optional package is missing.

```pycon
>>> from qbalance.errors import OptionalDependencyError, QBalanceError
>>> issubclass(QBalanceError, RuntimeError), issubclass(OptionalDependencyError, QBalanceError)
(True, True)
```

## Command line (`qbalance.cli`)

`qbalance.cli.main()` is the console entry point behind `qbalance` and `python -m qbalance`; the commands are documented in the [CLI guide](cli.md). It runs the Typer application and reports a `QBalanceError`, `ValueError`, or `OSError` as one `Error: ...` line on standard error with exit status 1. Invalid command-line values exit with status 2 through Typer, and any other exception keeps its traceback.

```pycon
>>> import os, subprocess, sys
>>> finished = subprocess.run(
...     [sys.executable, "-m", "qbalance", "adjust", "no-such-dir", "--backend", "fake:generic:5", "--out", "out-dir"],
...     capture_output=True, text=True, env={**os.environ, "NO_COLOR": "1", "TERM": "dumb"},
... )
>>> finished.returncode, finished.stderr.strip()
(1, "Error: [Errno 2] No such file or directory: 'no-such-dir/qbalance_dataset.json'")
```
