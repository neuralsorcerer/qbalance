from __future__ import annotations

import errno
import json
import multiprocessing
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from threading import Barrier
from unicodedata import normalize
from zipfile import ZipFile

import numpy as np
import pytest
from qiskit import QuantumCircuit, qpy, transpile
from qiskit.providers.fake_provider import GenericBackendV2

from qbalance.cache import (
    get_entry,
    load_compiled,
    load_compiled_ensemble,
    save_compiled,
)
from qbalance.dataset import CircuitDataset, load_dataset, save_dataset
from qbalance.reports.common import strategy_key


@pytest.fixture
def long_destination(tmp_path):
    def create(suffix):
        path = tmp_path / f"{'x' * (252 - len(suffix))}{suffix}"
        # Exercise staging only where the filesystem accepts the destination.
        try:
            if suffix:
                path.touch()
            else:
                path.mkdir()
        except OSError as exc:
            if (
                exc.errno != errno.ENAMETOOLONG
                and getattr(exc, "winerror", None) != 206
            ):
                raise
            pytest.skip("filesystem does not support the long destination name")
        return path

    return create


def test_save_dataset_replaces_a_directory_with_a_long_name(long_destination):
    destination = long_destination("")
    (destination / "old").touch()
    save_dataset(destination, [QuantumCircuit(1, name="new")], overwrite=True)

    assert load_dataset(destination).load_circuits()[0].name == "new"
    assert not (destination / "old").exists()
    assert list(destination.parent.iterdir()) == [destination]


def test_run_matrix_publishes_a_file_with_a_long_name(tmp_path, long_destination):
    from qbalance.benchmarking import run_matrix
    from qbalance.strategies import StrategySpec

    destination = long_destination(".json")
    dataset = save_dataset(tmp_path / "dataset", [QuantumCircuit(1, name="sample")])
    assert (
        run_matrix(dataset.root, ["fake:generic:2"], [StrategySpec()], destination)
        == destination
    )

    (result,) = json.loads(destination.read_text(encoding="utf-8"))["results"]
    assert result["circuit"] == "sample"
    assert set(tmp_path.iterdir()) == {destination, dataset.root}


def test_workload_publishes_an_archive_with_a_long_name(tmp_path, long_destination):
    from qbalance.workflow.workload import BalancedWorkload

    destination = long_destination(".zip")
    balanced = BalancedWorkload(CircuitDataset(tmp_path, []), "fake:generic:2", {})
    assert balanced.to_download(destination, overwrite=True) == destination

    with ZipFile(destination) as archive:
        assert archive.testzip() is None
        assert set(archive.namelist()) == {
            "dataset/qbalance_dataset.json",
            "results.json",
            "summary.txt",
        }
    assert list(tmp_path.iterdir()) == [destination]


@pytest.mark.parametrize(
    ("year", "zip_date"), [(1975, (1980, 1, 1)), (2110, (2107, 12, 31))]
)
def test_workload_zip_accepts_artifact_timestamps_outside_zip_range(
    tmp_path, year, zip_date
):
    from qbalance.strategies import Strategy, StrategySpec
    from qbalance.workflow.workload import BalancedWorkload, load_balanced_workload

    circuit = QuantumCircuit(1, name="sample")
    circuit.x(0)
    source = save_dataset(tmp_path / "dataset", [circuit])
    artifact = source.root / source.records[0].artifact
    timestamp = datetime(year, 7, 1, tzinfo=timezone.utc).timestamp()
    try:
        os.utime(artifact, (timestamp, timestamp))
    except (OSError, OverflowError):
        pytest.skip("source filesystem does not support the fixture timestamp")
    mtime = artifact.stat().st_mtime
    if datetime.fromtimestamp(mtime, timezone.utc).year != year:
        pytest.skip("source filesystem changed the fixture timestamp")

    balanced = BalancedWorkload(
        source, "fake:generic:2", {"sample": Strategy(StrategySpec(), {"depth": 1})}
    )
    extracted = tmp_path / "extracted"
    with ZipFile(balanced.to_download(tmp_path / "workload.zip")) as archive:
        assert archive.getinfo(f"dataset/{artifact.name}").date_time[:3] == zip_date
        archive.extractall(extracted)

    assert load_balanced_workload(extracted).dataset.load_circuits() == [circuit]
    assert artifact.stat().st_mtime == mtime


@pytest.mark.parametrize(
    "stems",
    [("Bell", "bell", "bell_1"), ("Café", "Cafe\u0301", "Cafe")],
    ids=["case", "unicode-normalization"],
)
def test_workload_zip_disambiguates_legacy_artifact_names(tmp_path, stems):
    from qbalance.dataset import DATASET_INDEX
    from qbalance.strategies import Strategy, StrategySpec
    from qbalance.workflow.workload import BalancedWorkload, load_balanced_workload

    circuits = [QuantumCircuit(1, name=stem) for stem in stems]
    circuits[0].x(0)
    circuits[1].h(0)
    circuits[2].z(0)
    source = save_dataset(tmp_path / "dataset", circuits)
    index_path = source.root / DATASET_INDEX
    index = json.loads(index_path.read_bytes())
    desired = [f"{stem}.qpy" for stem in stems]

    # Assemble a legacy dataset on a filesystem that can store the aliases.
    payloads = [
        (source.root / record.artifact).read_bytes() for record in source.records
    ]
    for record in source.records:
        (source.root / record.artifact).unlink()
    for filename, payload, row in zip(desired, payloads, index["records"], strict=True):
        file = source.root / filename
        if file.exists():
            pytest.skip("source filesystem already treats the filenames as aliases")
        file.write_bytes(payload)
        row["artifact"] = filename
    index_path.write_text(json.dumps(index), encoding="utf-8")
    source = load_dataset(source.root)
    balanced = BalancedWorkload(
        source,
        "fake:generic:2",
        {name: Strategy(StrategySpec(), {"depth": 1}) for name in source.names()},
    )

    extracted = tmp_path / "extracted"
    with ZipFile(balanced.to_download(tmp_path / "workload.zip")) as archive:
        names = [name for name in archive.namelist() if name.endswith(".qpy")]
        portable_names = {normalize("NFC", name).casefold() for name in names}
        assert len(portable_names) == len(circuits)
        archive.extractall(extracted)
    copied = load_balanced_workload(extracted).dataset
    assert copied.load_circuits() == circuits
    assert copied.records[0].artifact == desired[0]
    assert copied.records[2].artifact == desired[2]
    assert [record.artifact for record in source.records] == desired


@pytest.mark.skipif(os.name == "nt", reason="fixture requires POSIX artifact filenames")
def test_workload_zip_normalizes_filenames_that_windows_cannot_extract(tmp_path):
    from qbalance.dataset import CircuitRecord
    from qbalance.strategies import Strategy, StrategySpec
    from qbalance.workflow.workload import BalancedWorkload, load_balanced_workload

    names = (
        "readout.qpy",
        "readout.qpy.",
        "readout?.qpy",
        "readout_.qpy",
        "NUL.qpy",
        "COM¹.qpy",
        "untouched-µ.qpy",
    )
    root = tmp_path / "source"
    root.mkdir()
    records, circuits = [], []
    for index, filename in enumerate(names):
        circuit = QuantumCircuit(1, name=f"c{index}")
        circuit.rz(index, 0)
        with (root / filename).open("wb") as handle:
            qpy.dump(circuit, handle)
        records.append(CircuitRecord(circuit.name, filename, "qpy"))
        circuits.append(circuit)
    dataset = CircuitDataset(root, records)
    workload = BalancedWorkload(
        dataset,
        "fake:generic:2",
        {name: Strategy(StrategySpec(), {"depth": 1}) for name in dataset.names()},
    )

    extracted = tmp_path / "extracted"
    with ZipFile(workload.to_download(tmp_path / "workload.zip")) as archive:
        archive.extractall(extracted)
    copied = load_balanced_workload(extracted).dataset

    assert [record.artifact for record in copied.records] == [
        "readout.qpy",
        "readout_1.qpy",
        "readout_2.qpy",
        "readout_.qpy",
        "_NUL.qpy",
        "COM.qpy",
        "untouched-µ.qpy",
    ]
    assert copied.load_circuits() == circuits
    assert dataset.load_circuits() == circuits


@pytest.mark.parametrize("kind", ["dataset", "workload", "archive", "directory"])
def test_artifact_overwrite_requires_a_boolean(tmp_path, kind):
    from qbalance.utils import replacing_directory
    from qbalance.workflow.workload import BalancedWorkload

    source = save_dataset(tmp_path / "source", [])
    balanced = BalancedWorkload(source, "fake:generic:2", {})
    destination = tmp_path / "existing"
    if kind == "archive":
        original = destination
    else:
        destination.mkdir()
        original = destination / "original"
    original.write_bytes(b"keep this output")

    with pytest.raises(ValueError, match="overwrite must be a boolean"):
        if kind == "dataset":
            save_dataset(destination, [QuantumCircuit(1)], overwrite="false")
        elif kind == "workload":
            balanced.save(destination, overwrite="false")
        elif kind == "archive":
            balanced.to_download(destination, overwrite="false")
        else:
            with replacing_directory(destination, overwrite="false"):
                pass

    assert original.read_bytes() == b"keep this output"


def test_failed_cache_update_keeps_previous_circuit_and_metadata(tmp_path):
    entry = get_entry("a" * 64, tmp_path)
    save_compiled(entry, QuantumCircuit(1, name="old"), {"source": "old"})

    with pytest.raises(TypeError):
        save_compiled(entry, QuantumCircuit(2, name="new"), {"source": object()})

    circuit, meta = load_compiled(entry)
    assert circuit.name == meta["source"] == "old"


def _numeric_metrics():
    return {
        "depth": np.int64(3),
        "estimated_error": np.float32(0.125),
        "available": np.bool_(True),
        "samples": (np.float32(float("nan")), np.float32(float("inf"))),
    }


def _reject_json_constant(token):
    pytest.fail(f"unexpected non-JSON number {token}")


def test_dump_json_writes_strict_json_for_diagnostic_values(tmp_path):
    from qbalance.utils import dump_json

    path = tmp_path / "summary.json"
    dump_json(path, {"values": [float("nan"), float("inf"), np.float32(0.125)]})

    raw = path.read_text(encoding="utf-8")
    assert json.loads(raw, parse_constant=_reject_json_constant) == {
        "values": [None, None, 0.125]
    }


def test_compiled_cache_persists_numpy_metrics_as_strict_json(tmp_path):
    entry = get_entry("d" * 64, tmp_path)
    save_compiled(entry, QuantumCircuit(1, name="circuit"), _numeric_metrics())

    raw = (entry.dir / "meta.json").read_text(encoding="utf-8")
    _, metadata = json.loads(raw, parse_constant=_reject_json_constant)
    assert metadata == load_compiled(entry)[1]
    assert metadata == {
        "depth": 3,
        "estimated_error": 0.125,
        "available": True,
        "samples": [None, None],
    }
    assert metadata["available"] is True


def test_compiled_cache_preserves_circuit_schedules(tmp_path):
    circuit = QuantumCircuit(2, 2)
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.measure([0, 1], [0, 1])
    scheduled = transpile(
        circuit, GenericBackendV2(2, seed=0), scheduling_method="alap"
    )
    entry = get_entry("scheduled", tmp_path)
    metrics = {"twirl_instances": 2}
    save_compiled(entry, [scheduled, circuit], metrics)

    (restored, unscheduled), restored_metrics = load_compiled_ensemble(entry)

    assert restored_metrics == metrics
    assert restored.data == scheduled.data
    assert restored.op_start_times == scheduled.op_start_times
    assert restored._duration == scheduled._duration
    assert restored._unit == scheduled._unit
    assert getattr(unscheduled, "op_start_times", None) is None


def test_compiled_cache_rejects_schedule_for_a_different_instruction_count(tmp_path):
    circuit = QuantumCircuit(2)
    circuit.x(0)
    scheduled = transpile(
        circuit, GenericBackendV2(2, seed=0), scheduling_method="alap"
    )
    entry = get_entry("invalid-schedule", tmp_path)
    save_compiled(entry, scheduled, {})
    meta_path = entry.dir / "meta.json"
    stored = json.loads(meta_path.read_bytes())
    stored[2][0]["start_times"].pop()
    meta_path.write_text(json.dumps(stored), encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid cache schedule"):
        load_compiled(entry)


@pytest.mark.parametrize(
    "damaged_maps", [[], [None], [{}], [{"0": "invalid"}], [{"wrong": 1}], [{"5": 1}]]
)
def test_workload_recompiles_when_cached_measurement_flip_maps_are_damaged(
    tmp_path, damaged_maps
):
    from qbalance.strategies import StrategySpec
    from qbalance.workflow.workload import Workload

    circuit = QuantumCircuit(1, 1, name="measured")
    circuit.x(0)
    circuit.measure(0, 0)
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    workload = Workload.from_dataset(dataset).set_target("fake:generic:2")
    spec = StrategySpec(measurement_twirling=True, seed_suppression=0)
    cache_root = tmp_path / "cache"
    cold = workload.adjust(strategies=[spec], cache_root=cache_root)
    original = cold.selections["measured"].metrics["measurement_flip_maps"]
    assert original == [{0: 1}]

    (twirled_metadata,) = [
        path
        for path in cache_root.rglob("meta.json")
        if json.loads(path.read_bytes())[1]["measurement_flip_map"]
    ]
    stored = json.loads(twirled_metadata.read_bytes())
    stored[1]["measurement_flip_maps"] = damaged_maps
    twirled_metadata.write_text(json.dumps(stored), encoding="utf-8")

    warm = workload.adjust(strategies=[spec], cache_root=cache_root)

    assert warm.selections["measured"].metrics["measurement_flip_maps"] == original
    assert json.loads(twirled_metadata.read_bytes())[1]["measurement_flip_maps"] == [
        {"0": 1}
    ]


@pytest.mark.parametrize(
    "damaged", [{"measurement_flip_maps": [None]}, {"measurement_flip_maps": [{}]}]
)
def test_cache_does_not_replace_a_valid_entry_with_damaged_flip_maps(tmp_path, damaged):
    original = QuantumCircuit(1, 1, name="original")
    original.measure(0, 0)
    entry = get_entry("flip-map", tmp_path)
    # The two fields can use different JSON spellings of the same correction.
    save_compiled(
        entry,
        original,
        {"measurement_flip_map": {0: 3}, "measurement_flip_maps": [{"0": True}]},
    )

    with pytest.raises(ValueError, match="cache measurement flip map"):
        save_compiled(entry, original, {"measurement_flip_map": {0: 1}, **damaged})

    restored, metrics = load_compiled(entry)
    assert restored == original
    assert metrics["measurement_flip_map"] == {0: 1}
    assert metrics["measurement_flip_maps"] == [{0: 1}]


def test_cache_rejects_null_legacy_flip_map(tmp_path):
    circuit = QuantumCircuit(1, 1)
    circuit.measure(0, 0)
    entry = get_entry("legacy-flip-map", tmp_path)
    save_compiled(entry, circuit, {"measurement_flip_map": {0: 1}})
    assert load_compiled(entry)[1]["measurement_flip_map"] == {0: 1}

    meta_path = entry.dir / "meta.json"
    meta_path.write_text('{"measurement_flip_map": null}', encoding="utf-8")

    with pytest.raises(ValueError, match="cache measurement flip map"):
        load_compiled(entry)


def _scheduled_bell():
    circuit = QuantumCircuit(2, 2, name="bell")
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.measure([0, 1], [0, 1])
    return transpile(circuit, GenericBackendV2(2, seed=0), scheduling_method="alap")


@pytest.fixture(params=["append", "delete"])
def edited_scheduled_bell(request):
    scheduled = _scheduled_bell()
    edited = scheduled.copy()
    if request.param == "append":
        edited.x(0)
    else:
        del edited.data[-1]
    return scheduled, edited


def test_saved_dataset_omits_stale_schedule(tmp_path, edited_scheduled_bell):
    scheduled, edited = edited_scheduled_bell
    source = save_dataset(tmp_path / "dataset", [scheduled, edited])

    kept, restored = load_dataset(source.root).load_circuits()

    assert kept.op_start_times == scheduled.op_start_times
    assert restored.data == edited.data
    assert getattr(restored, "op_start_times", None) is None


def test_compiled_cache_omits_stale_schedule(tmp_path, edited_scheduled_bell):
    scheduled, edited = edited_scheduled_bell
    entry = get_entry("edited-schedule", tmp_path)
    save_compiled(entry, [scheduled, edited], {})

    (kept, restored), _ = load_compiled_ensemble(entry)

    assert kept.op_start_times == scheduled.op_start_times
    assert restored.data == edited.data
    assert getattr(restored, "op_start_times", None) is None


@pytest.mark.parametrize("saved_workload", [False, True])
def test_saved_dataset_preserves_circuit_schedule(tmp_path, saved_workload):
    from qbalance.dataset import DATASET_INDEX
    from qbalance.strategies import Strategy, StrategySpec
    from qbalance.workflow.workload import BalancedWorkload, load_balanced_workload

    scheduled = _scheduled_bell()
    unscheduled = QuantumCircuit(1, name="plain")
    source = save_dataset(tmp_path / "dataset", [scheduled, unscheduled])
    assert source.load_circuits()[0].op_start_times == scheduled.op_start_times
    dataset = load_dataset(source.root)
    if saved_workload:
        bell_split = next(
            view for view in dataset.split(frac_train=0.5) if "bell" in view.names()
        )
        strategy = Strategy(StrategySpec(), {"depth": 1})
        workload = BalancedWorkload(bell_split, "fake:generic:2", {"bell": strategy})
        output = tmp_path / "workload"
        workload.save(output)
        dataset = load_balanced_workload(output).dataset
    else:
        index = json.loads((source.root / DATASET_INDEX).read_bytes())
        assert index["version"] == 2
        assert "schedule" not in index["records"][1]
        assert getattr(dataset.load_circuits()[1], "op_start_times", None) is None

    restored = dataset.load_circuits()[0]
    assert restored.data == scheduled.data
    assert restored.op_start_times == scheduled.op_start_times
    assert restored._duration == scheduled._duration
    assert restored._unit == scheduled._unit


def test_saved_dataset_rejects_a_schedule_with_the_wrong_instruction_count(tmp_path):
    from qbalance.dataset import DATASET_INDEX

    circuit = _scheduled_bell()
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    path = dataset.root / DATASET_INDEX
    index = json.loads(path.read_bytes())
    index["records"][0]["schedule"] = {
        "start_times": circuit.op_start_times[:-1],
        "duration": circuit._duration,
        "unit": circuit._unit,
    }
    path.write_text(json.dumps(index), encoding="utf-8")

    with pytest.raises(ValueError, match="bell.*Invalid circuit schedule"):
        load_dataset(dataset.root).load_circuits()


def _different_scheduled_circuits():
    from qiskit.circuit import Delay, Parameter
    from qiskit.circuit.library import SXGate, XGate
    from qiskit.transpiler import InstructionProperties, Target

    target = Target(num_qubits=1, dt=1e-9)
    target.add_instruction(XGate(), {(0,): InstructionProperties(duration=16e-9)})
    target.add_instruction(SXGate(), {(0,): InstructionProperties(duration=48e-9)})
    target.add_instruction(Delay(Parameter("delay")), {(0,): None})

    def schedule(gate):
        circuit = QuantumCircuit(1, name="example")
        circuit.append(gate, [0])
        return transpile(
            circuit, target=target, scheduling_method="alap", optimization_level=0
        )

    return schedule(XGate()), schedule(SXGate())


def test_saved_dataset_rejects_a_schedule_for_replaced_qpy(tmp_path):
    original, replacement = _different_scheduled_circuits()
    assert len(original.data) == len(replacement.data)
    assert original._duration != replacement._duration
    dataset = save_dataset(tmp_path / "dataset", [original])
    with (dataset.root / dataset.records[0].artifact).open("wb") as stream:
        qpy.dump(replacement, stream)

    with pytest.raises(
        ValueError, match="example.*QPY file does not match its schedule"
    ):
        load_dataset(dataset.root).load_circuits()


def test_scheduled_dataset_deserializes_the_same_qpy_bytes_it_checks(
    tmp_path, monkeypatch
):
    original, replacement = _different_scheduled_circuits()
    dataset = save_dataset(tmp_path / "dataset", [original])
    artifact = dataset.root / dataset.records[0].artifact
    load_qpy = qpy.load

    def replace_before_deserializing(stream):
        with artifact.open("wb") as output:
            qpy.dump(replacement, output)
        return load_qpy(stream)

    monkeypatch.setattr(qpy, "load", replace_before_deserializing)
    restored = load_dataset(dataset.root).load_circuits()[0]

    assert restored.data == original.data
    assert restored._duration == original._duration
    with pytest.raises(ValueError, match="QPY file does not match its schedule"):
        load_dataset(dataset.root).load_circuits()


@pytest.mark.parametrize("archive", [False, True], ids=["directory", "zip"])
def test_workload_overwrite_preserves_output_when_copied_schedule_no_longer_matches(
    tmp_path, monkeypatch, archive
):
    from qbalance.strategies import Strategy, StrategySpec
    from qbalance.workflow import workload

    original, replacement = _different_scheduled_circuits()
    dataset = save_dataset(tmp_path / "dataset", [original])
    balanced = workload.BalancedWorkload(
        dataset, "fake:generic:2", {"example": Strategy(StrategySpec(), {"depth": 1})}
    )
    output = tmp_path / ("output.zip" if archive else "output")
    publish = balanced.to_download if archive else balanced.save
    publish(output)
    old_zip = output.read_bytes() if archive else None

    source = dataset.root / dataset.records[0].artifact
    copy2 = workload.shutil.copy2

    def rewrite_before_copy(src, dst):
        if src == source:
            with source.open("wb") as stream:
                qpy.dump(replacement, stream)
        return copy2(src, dst)

    monkeypatch.setattr(workload.shutil, "copy2", rewrite_before_copy)
    with pytest.raises(
        ValueError, match="example.*QPY file does not match its schedule"
    ):
        publish(output, overwrite=True)

    if archive:
        assert output.read_bytes() == old_zip
    else:
        saved = workload.load_balanced_workload(output).dataset.load_circuits()[0]
        assert saved.data == original.data
        assert saved._duration == original._duration
    assert set(tmp_path.iterdir()) == {dataset.root, output}


def test_saved_dataset_loads_a_schedule_without_a_qpy_digest(tmp_path):
    from qbalance.dataset import DATASET_INDEX

    circuit = _scheduled_bell()
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    path = dataset.root / DATASET_INDEX
    index = json.loads(path.read_bytes())
    index["records"][0]["schedule"].pop("qpy_sha256")
    path.write_text(json.dumps(index), encoding="utf-8")

    restored = load_dataset(dataset.root).load_circuits()[0]
    assert restored.op_start_times == circuit.op_start_times
    assert restored._duration == circuit._duration


def test_legacy_dataset_still_ignores_unknown_record_fields(tmp_path):
    from qbalance.dataset import DATASET_INDEX

    dataset = save_dataset(tmp_path / "dataset", [QuantumCircuit(1, name="plain")])
    path = dataset.root / DATASET_INDEX
    index = json.loads(path.read_bytes())
    assert index["version"] == 1
    index["records"][0]["schedule"] = "unrelated field in a legacy index"
    path.write_text(json.dumps(index), encoding="utf-8")

    restored = load_dataset(dataset.root)
    assert restored.names() == ["plain"]
    assert getattr(restored.load_circuits()[0], "op_start_times", None) is None


@pytest.mark.parametrize("invalid_field", ["circuits", "metadata"])
def test_invalid_cache_update_keeps_previous_entry(tmp_path, invalid_field):
    entry = get_entry("b" * 64, tmp_path)
    save_compiled(entry, QuantumCircuit(1, name="original"), {"depth": 1})
    circuits = [] if invalid_field == "circuits" else QuantumCircuit(2)
    metadata = [] if invalid_field == "metadata" else {"depth": 2}

    with pytest.raises(ValueError, match=invalid_field):
        save_compiled(entry, circuits, metadata)

    circuit, metrics = load_compiled(entry)
    assert circuit.name == "original"
    assert metrics == {"depth": 1}


def test_first_dataset_writer_wins_without_overwrite(tmp_path, monkeypatch):
    destination = tmp_path / "dataset"
    dumped = Barrier(2, timeout=15)
    original_dump = qpy.dump

    def simultaneous_dump(circuit, stream):
        original_dump(circuit, stream)
        dumped.wait()

    monkeypatch.setattr(qpy, "dump", simultaneous_dump)

    def save(name):
        try:
            save_dataset(destination, [QuantumCircuit(1, name=name)])
        except FileExistsError:
            return None
        return name

    with ThreadPoolExecutor(max_workers=2) as pool:
        saved = list(pool.map(save, ["first", "second"]))
    (winner,) = [name for name in saved if name is not None]
    assert load_dataset(destination).names() == [winner]


@pytest.mark.parametrize("group_type, count", [(list, 0), (tuple, 2)])
def test_nested_circuits_cannot_replace_a_dataset(tmp_path, group_type, count):
    destination = tmp_path / "dataset"
    original = QuantumCircuit(1, name="original")
    save_dataset(destination, [original])
    nested = group_type(QuantumCircuit(1, name=f"new_{i}") for i in range(count))

    with pytest.raises(TypeError):
        save_dataset(destination, [nested], overwrite=True)

    assert load_dataset(destination).load_circuits() == [original]
    assert list(tmp_path.iterdir()) == [destination]


def test_dataset_rejects_complex_fraction_and_cyclic_metadata(tmp_path):
    with pytest.raises(ValueError, match="frac_train"):
        CircuitDataset(tmp_path, []).split(frac_train=np.complex128(0.5 + 1j))

    metadata = {}
    metadata["self"] = metadata
    with pytest.raises(
        ValueError, match="metadata entry at index 0.*JSON-serializable"
    ):
        save_dataset(tmp_path / "dataset", [QuantumCircuit(1)], [metadata])
    assert not (tmp_path / "dataset").exists()


def test_report_key_preserves_zne_fold_thresholds_and_field_boundaries():
    def zne_label(middle_factor):
        return strategy_key(
            {
                "optimization_level": 1,
                "zne": True,
                "zne_factors": [1.0, middle_factor, 7.0],
            }
        )

    assert zne_label(2.9999999) != zne_label(3.0000001)
    assert strategy_key({"layout_method": "a,route=b"}) != strategy_key(
        {"layout_method": "a", "routing_method": "b"}
    )


@pytest.mark.parametrize(
    "key", ["", ".", "..suffix", "nested/path", r"nested\path", "C:entry"]
)
def test_cache_keys_stay_under_the_cache_root(tmp_path, key):
    with pytest.raises(ValueError, match="cache key"):
        get_entry(key, tmp_path)


def test_cached_files_can_share_a_directory_and_detect_mismatched_versions(tmp_path):
    from qbalance.cache import CacheEntry

    unrelated = tmp_path / "notes.txt"
    unrelated.write_text("keep", encoding="utf-8")
    entry = CacheEntry("keyA", tmp_path)
    save_compiled(entry, QuantumCircuit(1, name="old"), {"name": "old"})
    old_bytes = (tmp_path / "compiled.qpy").read_bytes()
    save_compiled(entry, QuantumCircuit(2, name="new"), {"name": "new"})
    assert unrelated.read_text(encoding="utf-8") == "keep"

    (tmp_path / "compiled.qpy").write_bytes(old_bytes)
    assert load_compiled(entry) is None

    # Legacy on-disk entries stored a metrics object directly in meta.json.
    (tmp_path / "meta.json").write_text('{"name": "old"}', encoding="utf-8")
    circuit, metrics = load_compiled(entry)
    assert circuit.name == metrics["name"] == "old"


def test_cache_read_during_first_update_of_legacy_metadata(tmp_path, monkeypatch):
    from pathlib import Path

    from qbalance import cache

    entry = get_entry("keyA", tmp_path)
    entry.dir.mkdir(parents=True)
    metadata = entry.dir / "meta.json"
    metadata.write_text('{"source": "legacy"}', encoding="utf-8")
    with (entry.dir / "compiled.qpy").open("wb") as stream:
        qpy.dump(QuantumCircuit(1, name="legacy"), stream)

    original_read = Path.read_text
    original_write = cache.atomic_write_bytes
    between_writes = []

    def observe_publication(path, payload):
        original_write(path, payload)
        if not between_writes:
            between_writes.append(load_compiled(entry))

    def finish_update_after_reading_metadata(path, *args, **kwargs):
        data = original_read(path, *args, **kwargs)
        if path == metadata:
            monkeypatch.setattr(Path, "read_text", original_read)
            save_compiled(entry, QuantumCircuit(2, name="new"), {"source": "new"})
        return data

    monkeypatch.setattr(cache, "atomic_write_bytes", observe_publication)
    monkeypatch.setattr(Path, "read_text", finish_update_after_reading_metadata)
    circuit, metrics = load_compiled(entry)
    assert circuit.name == metrics["source"] == "legacy"
    assert between_writes == [None]
    circuit, metrics = load_compiled(entry)
    assert circuit.name == metrics["source"] == "new"


def _save_cache_instance(entry, value, ready, finish):
    from qbalance import cache

    original_write = cache.atomic_write_bytes
    original_schedule = cache._circuit_schedule

    def wait_after_metadata(path, payload):
        original_write(path, payload)
        if path.name == "meta.json":
            ready.set()
            if not finish.wait(timeout=20):
                raise TimeoutError("test did not release the cache publication")

    def signal_serialization(circuit):
        schedule = original_schedule(circuit)
        ready.set()
        return schedule

    if finish is not None:
        cache.atomic_write_bytes = wait_after_metadata
    else:
        cache._circuit_schedule = signal_serialization
    cache.save_compiled(entry, QuantumCircuit(1, name=value), {"source": value})


def test_concurrent_processes_publish_consistent_cache_entries(tmp_path):
    entry = get_entry("parallel", tmp_path)
    context = multiprocessing.get_context("spawn")
    first_metadata_published = context.Event()
    second_serialized = context.Event()
    finish_first = context.Event()
    first = context.Process(
        target=_save_cache_instance,
        args=(entry, "first", first_metadata_published, finish_first),
    )
    second = context.Process(
        target=_save_cache_instance,
        args=(entry, "second", second_serialized, None),
    )
    first.start()
    try:
        assert first_metadata_published.wait(timeout=15)
        second.start()
        assert second_serialized.wait(timeout=15)
        second.join(timeout=1)
        assert second.is_alive(), "the second entry published while the first was open"
        finish_first.set()
        for process in (first, second):
            process.join(timeout=15)
            assert process.exitcode == 0
    finally:
        finish_first.set()
        for process in (first, second):
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)

    circuit, metrics = load_compiled(entry)
    assert circuit.name == metrics["source"] == "second"


@pytest.mark.parametrize("name", ["report.md", "report.html"])
def test_report_preserves_its_input_matrix(tmp_path, name):
    from qbalance.reports import render_html, render_markdown

    original = '{"results": []}'
    path = tmp_path / name
    path.write_text(original, encoding="utf-8")
    if name.endswith(".html"):
        pytest.importorskip("jinja2")
    render = render_html if name.endswith(".html") else render_markdown
    with pytest.raises(ValueError, match="overwrite the input matrix"):
        render(path, tmp_path)
    assert path.read_text(encoding="utf-8") == original


def test_markdown_renders_multiline_labels_as_literal_text(tmp_path):
    from qbalance.reports import render_markdown

    path = tmp_path / "matrix.json"
    path.write_text(
        json.dumps(
            {
                "results": [
                    {
                        "backend": "line one\n# two",
                        "strategy": {"layout_method": "tick`\ncell|end"},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    lines = render_markdown(path, tmp_path).read_text(encoding="utf-8").splitlines()
    assert "## Backend: `line one # two`" in lines
    (row,) = [line for line in lines if line.startswith("| `")]
    assert "`` optNone,layout=tick` cell\\|end ``" in row


def test_aggregate_preserves_finite_mean_when_the_sum_overflows():
    from qbalance.reports.common import aggregate

    values = [{"metrics": {"depth": 1e308}} for _ in range(2)]
    assert aggregate(values)["depth"] == 1e308


def test_split_archive_cannot_overwrite_a_circuit_in_the_other_split(tmp_path):
    from qbalance.workflow.workload import BalancedWorkload

    dataset = save_dataset(
        tmp_path / "dataset", [QuantumCircuit(1, name=name) for name in ("a", "b")]
    )
    train, test = dataset.split(frac_train=0.5)
    destination = test.root / test.records[0].artifact
    before = destination.read_bytes()
    with pytest.raises(ValueError, match="source dataset"):
        BalancedWorkload(train, "fake:generic:2", {}).to_download(
            destination, overwrite=True
        )
    assert destination.read_bytes() == before


def test_save_uses_filesystem_parent_after_directory_symlink(tmp_path):
    from qbalance.utils import atomic_write_bytes

    nested = tmp_path / "nested"
    real = nested / "target"
    real.mkdir(parents=True)
    link = tmp_path / "link"
    try:
        link.symlink_to(real, target_is_directory=True)
    except (NotImplementedError, OSError):
        pytest.skip("directory symlinks unavailable")

    parent = link / ".."
    # Use the actual filesystem behavior, since Windows may normalize ".."
    # before following a directory symlink.
    (parent / "probe").touch()
    expected_parent = nested if (nested / "probe").exists() else tmp_path
    saved = save_dataset(parent / "dataset", [QuantumCircuit(1, name="sample")])
    assert load_dataset(saved.root).names() == ["sample"]
    assert (expected_parent / "dataset").is_dir()

    atomic_write_bytes(parent / "data" / "value", b"saved")
    assert (expected_parent / "data" / "value").read_bytes() == b"saved"


@pytest.mark.parametrize("intermediate_link", [False, True])
def test_workload_save_preserves_linked_artifacts_outside_the_active_split(
    tmp_path, intermediate_link
):
    from qbalance.strategies import Strategy, StrategySpec
    from qbalance.workflow.workload import BalancedWorkload

    dataset = save_dataset(
        tmp_path / "dataset", [QuantumCircuit(1, name=name) for name in ("a", "b")]
    )
    train, test = dataset.split(frac_train=0.5)
    destination = tmp_path / "existing-output"
    destination.mkdir()
    source_artifact = dataset.root / test.records[0].artifact
    linked_artifact = destination / source_artifact.name
    original = source_artifact.read_bytes()
    source_artifact.unlink()
    try:
        if intermediate_link:
            stored_artifact = tmp_path / "stored.qpy"
            stored_artifact.write_bytes(original)
            linked_artifact.symlink_to(stored_artifact)
        else:
            linked_artifact.write_bytes(original)
        source_artifact.symlink_to(linked_artifact)
    except (NotImplementedError, OSError):
        pytest.skip("file symlinks unavailable")

    selections = {
        name: Strategy(StrategySpec(), {"depth": 0}) for name in train.names()
    }
    balanced = BalancedWorkload(train, "fake:generic:2", selections)
    with pytest.raises(ValueError, match="source dataset"):
        balanced.save(destination, overwrite=True)

    assert linked_artifact.read_bytes() == source_artifact.read_bytes() == original


def test_workload_save_preserves_links_in_the_source_directory_path(tmp_path):
    from qbalance.strategies import Strategy, StrategySpec
    from qbalance.workflow.workload import BalancedWorkload

    source = save_dataset(tmp_path / "dataset", [QuantumCircuit(1, name="circuit")])
    destination = tmp_path / "output"
    destination.mkdir()
    bridge = destination / "source"
    dataset_alias = tmp_path / "alias"
    try:
        bridge.symlink_to(source.root, target_is_directory=True)
        dataset_alias.symlink_to(bridge, target_is_directory=True)
    except (NotImplementedError, OSError):
        pytest.skip("directory symlinks unavailable")

    dataset = load_dataset(dataset_alias)
    balanced = BalancedWorkload(
        dataset, "fake:generic:2", {"circuit": Strategy(StrategySpec(), {"depth": 0})}
    )
    with pytest.raises(ValueError, match="source dataset"):
        balanced.save(destination, overwrite=True)

    assert load_dataset(dataset_alias).load_circuits()[0].name == "circuit"


def test_workload_zip_rejects_a_source_dataset_directory_link(tmp_path):
    from qbalance.workflow.workload import BalancedWorkload

    source = save_dataset(tmp_path / "dataset", [])
    destination = tmp_path / "output.zip"
    try:
        destination.symlink_to(source.root, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("directory symlinks unavailable")

    dataset = load_dataset(destination)
    balanced = BalancedWorkload(dataset, "fake:generic:2", {})
    with pytest.raises(IsADirectoryError, match="directory"):
        balanced.to_download(destination, overwrite=True)

    assert destination.is_symlink()
    assert load_dataset(destination).names() == []


def test_balanced_workload_round_trip_restores_measurement_flip_indices(tmp_path):
    from qbalance.strategies import StrategySpec
    from qbalance.workflow.workload import Workload, load_balanced_workload

    circuit = QuantumCircuit(2, 2, name="bell")
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.measure([0, 1], [0, 1])
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    workload = Workload.from_dataset(dataset).set_target("fake:generic:2")
    balanced = workload.adjust(
        strategies=[StrategySpec(measurement_twirling=True, num_twirls=4)],
        cache_root=tmp_path / "cache",
    )
    destination = tmp_path / "output"
    balanced.save(destination)
    reloaded = load_balanced_workload(destination)

    original = balanced.selections["bell"].metrics
    restored = reloaded.selections["bell"].metrics
    assert original["measurement_flip_map"]
    assert restored["measurement_flip_map"] == original["measurement_flip_map"]
    assert restored["measurement_flip_maps"] == original["measurement_flip_maps"]
    assert reloaded.evaluation_history == balanced.evaluation_history


def test_load_balanced_workload_names_an_unreadable_dataset(tmp_path):
    from qbalance.dataset import DATASET_INDEX
    from qbalance.workflow.workload import BalancedWorkload, load_balanced_workload

    dataset = save_dataset(tmp_path / "dataset", [])
    destination = tmp_path / "output"
    BalancedWorkload(dataset, "fake:generic:2", {}).save(destination)
    (destination / "dataset" / DATASET_INDEX).unlink()

    with pytest.raises(ValueError, match="Could not read balanced workload dataset"):
        load_balanced_workload(destination)


def test_balanced_workload_persists_numpy_metrics_as_strict_json(tmp_path):
    from qbalance.strategies import Strategy, StrategySpec
    from qbalance.workflow.workload import BalancedWorkload, load_balanced_workload

    dataset = save_dataset(tmp_path / "dataset", [QuantumCircuit(1, name="circuit")])
    strategy = Strategy(StrategySpec(), _numeric_metrics())
    workload = BalancedWorkload(dataset, "fake:generic:2", {"circuit": strategy})
    destination = tmp_path / "output"
    workload.save(destination)

    raw = (destination / "results.json").read_text(encoding="utf-8")
    results = json.loads(raw, parse_constant=_reject_json_constant)
    restored = load_balanced_workload(destination).selections["circuit"].metrics
    assert results["selections"]["circuit"]["metrics"] == restored
    assert restored == {
        "depth": 3,
        "estimated_error": 0.125,
        "available": True,
        "samples": [None, None],
    }
    assert restored["available"] is True


@pytest.mark.parametrize("encoding", ["utf-8-sig", "utf-16", "utf-32"])
def test_balanced_workload_loads_bom_tagged_json_files(tmp_path, encoding):
    from qbalance.dataset import DATASET_INDEX
    from qbalance.strategies import Strategy, StrategySpec
    from qbalance.workflow.workload import BalancedWorkload, load_balanced_workload

    dataset = save_dataset(tmp_path / "dataset", [QuantumCircuit(1, name="čircuit")])
    strategy = Strategy(StrategySpec(), {"depth": 1})
    workload = BalancedWorkload(dataset, "fake:generic:2", {"čircuit": strategy})
    destination = tmp_path / "output"
    workload.save(destination)

    for path in (destination / "results.json", destination / "dataset" / DATASET_INDEX):
        contents = json.dumps(
            json.loads(path.read_text(encoding="utf-8")), ensure_ascii=False
        )
        path.write_text(contents, encoding=encoding)

    restored = load_balanced_workload(destination)
    assert restored.selections == workload.selections
    assert restored.dataset.load_circuits()[0].name == "čircuit"


def test_builtin_dataset_keeps_the_first_successful_publication(tmp_path, monkeypatch):
    from qbalance import builtin_data

    monkeypatch.setattr(builtin_data, "user_data_dir", lambda _: str(tmp_path))

    def save_after_another_writer(root, circuits, *, overwrite):
        save_dataset(root, circuits, [{"first_writer": True} for _ in circuits])
        return save_dataset(root, circuits, overwrite=overwrite)

    monkeypatch.setattr(builtin_data, "save_dataset", save_after_another_writer)
    dataset = load_dataset(builtin_data.get_builtin_dataset_dir("tiny"))

    assert dataset.names() == ["bell", "ghz3", "qft4"]
    assert all(record.metadata == {"first_writer": True} for record in dataset.records)


def test_builtin_dataset_repairs_incomplete_materialization(tmp_path, monkeypatch):
    from qbalance import builtin_data

    monkeypatch.setattr(builtin_data, "user_data_dir", lambda _: str(tmp_path))
    incomplete = tmp_path / "datasets" / "tiny"
    incomplete.mkdir(parents=True)
    (incomplete / "interrupted.qpy").write_bytes(b"incomplete")

    assert builtin_data.get_builtin_dataset_dir("tiny") == incomplete
    assert load_dataset(incomplete).names() == ["bell", "ghz3", "qft4"]
    assert not (incomplete / "interrupted.qpy").exists()


@pytest.mark.parametrize("missing_record", [0, 2])
def test_builtin_dataset_repairs_an_index_that_references_a_missing_artifact(
    tmp_path, monkeypatch, missing_record
):
    from qbalance import builtin_data, load_data

    monkeypatch.setattr(builtin_data, "user_data_dir", lambda _: str(tmp_path))
    dataset = load_data("tiny")
    expected_circuits = dataset.load_circuits()
    artifact = dataset.root / dataset.records[missing_record].artifact
    artifact.unlink()

    recovered = load_data("tiny")

    assert recovered.root == dataset.root
    assert recovered.load_circuits() == expected_circuits
