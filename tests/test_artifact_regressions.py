from __future__ import annotations

import errno
import json
import multiprocessing
import os
import stat
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from threading import Barrier
from unicodedata import normalize
from zipfile import ZipFile

import numpy as np
import pytest
from qiskit import QuantumCircuit, qpy, transpile
from qiskit.providers.fake_provider import GenericBackendV2

from qbalance._qpy import _uses_rust_qpy
from qbalance.cache import (
    get_entry,
    load_compiled,
    load_compiled_ensemble,
    save_compiled,
)
from qbalance.dataset import CircuitDataset, load_dataset, save_dataset
from qbalance.reports.common import strategy_key
from tests.process_helpers import WORKER_RELEASE_TIMEOUT, WORKER_TIMEOUT, join_worker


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


@pytest.mark.skipif(os.name != "posix", reason="fixture requires POSIX filenames")
@pytest.mark.parametrize("stem_length", [8, 140])
def test_workload_zip_renames_undecodable_legacy_filenames(tmp_path, stem_length):
    from qbalance.dataset import CircuitRecord
    from qbalance.strategies import Strategy, StrategySpec
    from qbalance.workflow.workload import BalancedWorkload, load_balanced_workload

    circuit = QuantumCircuit(1, name="single")
    artifact = os.fsdecode(b"r" * stem_length + b"\xff.qpy")
    try:
        handle = (tmp_path / artifact).open("wb")
    except (OSError, UnicodeEncodeError):
        pytest.skip("source filesystem does not support the legacy filename")
    with handle:
        qpy.dump(circuit, handle)
    source = CircuitDataset(tmp_path, [CircuitRecord("single", artifact, "qpy")])
    balanced = BalancedWorkload(
        source, "fake:generic:2", {"single": Strategy(StrategySpec(), {})}
    )

    extracted = tmp_path / "extracted"
    with ZipFile(balanced.to_download(tmp_path / "workload.zip")) as archive:
        assert archive.testzip() is None
        archive.extractall(extracted)
    copied = load_balanced_workload(extracted).dataset
    assert copied.records[0].artifact.isascii()
    assert copied.load_circuits() == source.load_circuits() == [circuit]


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


@pytest.fixture
def linked_cache_directories(tmp_path):
    from qbalance.cache import CacheEntry

    original = CacheEntry("key", tmp_path / "original")
    redirected = CacheEntry("key", tmp_path / "redirected")
    for entry, width in ((original, 1), (redirected, 3)):
        name = entry.dir.name
        save_compiled(entry, QuantumCircuit(width, name=name), {"source": name})
    alias = CacheEntry("key", tmp_path / "alias")
    try:
        alias.dir.symlink_to(original.dir, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("directory symlinks are unavailable")
    return original, redirected, alias


@pytest.mark.parametrize("write_fails", [False, True], ids=["commit", "rollback"])
def test_cache_update_keeps_both_files_together_if_directory_link_moves(
    linked_cache_directories, monkeypatch, write_fails
):
    from qbalance import cache

    original, redirected, alias = linked_cache_directories
    replacement = QuantumCircuit(2, name="replacement")
    write = cache.atomic_write_bytes

    def write_and_redirect(path, payload):
        if path.name == "compiled.qpy" and write_fails:
            raise OSError(errno.ENOSPC, "QPY write failed")
        write(path, payload)
        if path.name == "meta.json":
            alias.dir.unlink()
            alias.dir.symlink_to(redirected.dir, target_is_directory=True)

    monkeypatch.setattr(cache, "atomic_write_bytes", write_and_redirect)
    if write_fails:
        with pytest.raises(OSError, match="QPY write failed"):
            save_compiled(alias, replacement, {"source": "replacement"})
        assert load_compiled(original) == (
            QuantumCircuit(1, name="original"),
            {"source": "original"},
        )
    else:
        save_compiled(alias, replacement, {"source": "replacement"})
        assert load_compiled(original) == (replacement, {"source": "replacement"})
    assert load_compiled(redirected) == (
        QuantumCircuit(3, name="redirected"),
        {"source": "redirected"},
    )
    assert list(original.dir.glob(".qbalance-cache-*")) == []


@pytest.mark.parametrize("legacy", [False, True], ids=["digest", "legacy"])
def test_cache_read_uses_one_directory_if_its_symlink_moves(
    linked_cache_directories, monkeypatch, legacy
):
    original, redirected, alias = linked_cache_directories
    if legacy:
        for entry in (original, redirected):
            (entry.dir / "meta.json").write_text(
                json.dumps({"source": entry.dir.name}), encoding="utf-8"
            )

    read_bytes = Path.read_bytes

    def read_and_redirect(path):
        payload = read_bytes(path)
        if path.name == "compiled.qpy":
            alias.dir.unlink()
            alias.dir.symlink_to(redirected.dir, target_is_directory=True)
        return payload

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_bytes", read_and_redirect)
        assert load_compiled(alias) == (
            QuantumCircuit(1, name="original"),
            {"source": "original"},
        )
    assert load_compiled(alias) == (
        QuantumCircuit(3, name="redirected"),
        {"source": "redirected"},
    )


@pytest.mark.parametrize("previous", ["missing", "different-circuit"])
def test_cache_circuit_write_failure_rolls_back_metadata(
    tmp_path, monkeypatch, previous
):
    from qbalance import cache

    entry = get_entry("cache-publication", tmp_path)
    original = QuantumCircuit(1, name="original")
    original.x(0)
    if previous != "missing":
        save_compiled(entry, original, {"source": "original"})
    replacement = QuantumCircuit(2)
    original_write = cache.atomic_write_bytes

    def fail_qpy_write(path, payload):
        if path.name == "compiled.qpy":
            raise OSError(errno.ENOSPC, "compiled circuit write failed")
        original_write(path, payload)

    monkeypatch.setattr(cache, "atomic_write_bytes", fail_qpy_write)
    with pytest.raises(OSError, match="compiled circuit write failed"):
        save_compiled(entry, replacement, {"source": "replacement"})

    if previous == "missing":
        assert load_compiled(entry) is None
        assert list(entry.dir.iterdir()) == []
    else:
        restored, metadata = load_compiled(entry)
        assert restored == original
        assert metadata == {"source": "original"}
        assert {path.name for path in entry.dir.iterdir()} == {
            "compiled.qpy",
            "meta.json",
        }


@pytest.mark.parametrize("publication_fails", [False, True])
def test_cache_same_payload_metadata_update_is_atomic(
    tmp_path, monkeypatch, publication_fails
):
    from qbalance import cache

    entry = get_entry("cache-metadata-update", tmp_path)
    circuit = QuantumCircuit(1, name="cached")
    circuit.x(0)
    original = {"source": "original"}
    replacement = {"source": "replacement"}
    save_compiled(entry, circuit, original)
    qpy_path = entry.dir / "compiled.qpy"
    previous = qpy_path.stat()
    write = cache.atomic_write_bytes
    observed = []

    def observe_publication(path, payload):
        observed.append((path.name, load_compiled(entry)))
        if publication_fails and path.name == "meta.json":
            raise OSError(errno.ENOSPC, "cache metadata write failed")
        write(path, payload)

    monkeypatch.setattr(cache, "atomic_write_bytes", observe_publication)
    if publication_fails:
        with pytest.raises(OSError, match="cache metadata write failed"):
            save_compiled(entry, circuit.copy(), replacement)
    else:
        save_compiled(entry, circuit.copy(), replacement)

    assert observed == [("meta.json", (circuit, original))]
    assert os.path.samestat(previous, qpy_path.stat())
    assert load_compiled(entry) == (
        circuit,
        original if publication_fails else replacement,
    )


@pytest.mark.parametrize(
    ("kind", "link_backup_fails"),
    [
        pytest.param("symlink", False, id="symlink"),
        pytest.param("hardlink", False, id="hardlink"),
        pytest.param("hardlink", True, id="hardlink-backup-unavailable"),
    ],
)
@pytest.mark.parametrize("fail_at", [None, "compiled.qpy", "meta.json"])
def test_cache_replaces_matching_linked_payload_atomically(
    tmp_path, monkeypatch, kind, link_backup_fails, fail_at
):
    from qbalance import cache

    entry = get_entry("cache-linked-payload", tmp_path)
    circuit = QuantumCircuit(1, name="cached")
    circuit.x(0)
    original = {"source": "original"}
    replacement = {"source": "replacement"}
    save_compiled(entry, circuit, original)
    qpy_path = entry.dir / "compiled.qpy"
    external = qpy_path.rename(tmp_path / "external.qpy")
    relative_target = Path(os.path.relpath(external, qpy_path.parent))
    try:
        if kind == "symlink":
            qpy_path.symlink_to(relative_target)
        else:
            qpy_path.hardlink_to(external)
    except OSError:
        pytest.skip(f"file {kind}s are unavailable")

    link, write = cache.os.link, cache.atomic_write_bytes
    observed = []

    def backup_link(source, destination):
        if link_backup_fails and source == qpy_path:
            raise PermissionError(errno.EPERM, "cannot create backup link")
        return link(source, destination)

    def observe_publication(path, payload):
        observed.append(load_compiled(entry))
        if path.name == fail_at:
            raise OSError(errno.ENOSPC, "cache publication failed")
        write(path, payload)

    monkeypatch.setattr(cache.os, "link", backup_link)
    monkeypatch.setattr(cache, "atomic_write_bytes", observe_publication)
    if fail_at is None:
        save_compiled(entry, circuit.copy(), replacement)
        external.write_bytes(b"changed externally")
        assert load_compiled(entry) == (circuit, replacement)
    else:
        with pytest.raises(OSError, match="cache publication failed"):
            save_compiled(entry, circuit.copy(), replacement)
        assert load_compiled(entry) == (circuit, original)
        if kind == "symlink":
            assert qpy_path.readlink() == relative_target
        else:
            assert qpy_path.samefile(external)

    expected_reads = [None if link_backup_fails else (circuit, original)]
    if fail_at != "compiled.qpy":
        expected_reads.append((circuit, original))
    assert observed == expected_reads
    assert {path.name for path in entry.dir.iterdir()} == {"compiled.qpy", "meta.json"}


@pytest.mark.parametrize("rollback_fails", [False, True])
def test_cache_metadata_recovery_without_hard_links(
    tmp_path, monkeypatch, rollback_fails
):
    from qbalance import cache

    entry = get_entry("cache-recovery", tmp_path)
    old = QuantumCircuit(1, name="original")
    save_compiled(entry, old, {"source": "original"})
    meta_path = entry.dir / "meta.json"
    old_metadata = meta_path.read_bytes()
    original_write = cache.atomic_write_bytes
    original_link = cache.os.link

    def cannot_link_metadata(source, destination):
        if source == meta_path:
            raise OSError(errno.EOPNOTSUPP, "hard links are unavailable")
        original_link(source, destination)

    def fail_qpy_write(path, payload):
        if path.name == "compiled.qpy":
            raise OSError(errno.ENOSPC, "compiled circuit write failed")
        original_write(path, payload)

    def fail_restore(source, destination):
        raise PermissionError(errno.EACCES, "cannot restore previous cache metadata")

    monkeypatch.setattr(cache.os, "link", cannot_link_metadata)
    monkeypatch.setattr(cache, "atomic_write_bytes", fail_qpy_write)
    if rollback_fails:
        monkeypatch.setattr(cache, "_replace_with_retry", fail_restore)

    with pytest.raises(OSError, match="compiled circuit write failed") as error:
        save_compiled(entry, QuantumCircuit(2), {"source": "replacement"})

    if rollback_fails:
        (recovery,) = entry.dir.glob(".qbalance-cache-*/meta.json")
        assert recovery.read_bytes() == old_metadata
        assert str(recovery) in error.value.__notes__[0]
    else:
        assert meta_path.read_bytes() == old_metadata
        assert load_compiled(entry) == (old, {"source": "original"})
        assert list(entry.dir.glob(".qbalance-cache-*")) == []


@pytest.mark.parametrize("fail_at", [None, "meta.json", "compiled.qpy"])
def test_cache_recovers_unreadable_metadata_without_hard_links(
    tmp_path, monkeypatch, fail_at
):
    from qbalance import cache

    entry = get_entry("unreadable-cache", tmp_path)
    original = QuantumCircuit(1, name="original")
    replacement = QuantumCircuit(1, name="replacement")
    save_compiled(entry, original, {"source": "original"})
    metadata = entry.dir / "meta.json"
    if os.name == "posix":
        metadata.chmod(0)
    previous = metadata.stat()
    link, copy, write = cache.os.link, cache.shutil.copy2, cache.atomic_write_bytes

    def reject_metadata_link(source, destination):
        if source == metadata:
            raise OSError(errno.EOPNOTSUPP, "hard links are unavailable")
        return link(source, destination)

    def reject_metadata_copy(source, destination, **kwargs):
        if source == metadata:
            raise PermissionError(errno.EACCES, "cache metadata is unreadable")
        return copy(source, destination, **kwargs)

    def write_with_failure(path, payload):
        if path.name == fail_at:
            raise OSError(errno.ENOSPC, "cache publication failed")
        write(path, payload)

    monkeypatch.setattr(cache.os, "link", reject_metadata_link)
    monkeypatch.setattr(cache.shutil, "copy2", reject_metadata_copy)
    monkeypatch.setattr(cache, "atomic_write_bytes", write_with_failure)
    if fail_at is None:
        save_compiled(entry, replacement, {"source": "replacement"})
        assert load_compiled(entry) == (replacement, {"source": "replacement"})
    else:
        with pytest.raises(OSError, match="cache publication failed"):
            save_compiled(entry, replacement, {"source": "replacement"})
        assert os.path.samestat(metadata.stat(), previous)
        assert stat.S_IMODE(metadata.stat().st_mode) == stat.S_IMODE(previous.st_mode)
        if os.name == "posix":
            metadata.chmod(stat.S_IRUSR)
        assert load_compiled(entry) == (original, {"source": "original"})

    assert {path.name for path in entry.dir.iterdir()} == {"compiled.qpy", "meta.json"}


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
    stored[0] = stored[0].partition(":")[0]
    stored[2][0]["start_times"].pop()
    meta_path.write_text(json.dumps(stored), encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid cache schedule"):
        load_compiled(entry)


@pytest.mark.parametrize("storage", ["cache", "dataset"])
@pytest.mark.parametrize(
    ("starts", "duration"),
    [
        pytest.param([0, 9, 15], 20, id="overlapping-delay"),
        pytest.param([0, 15, 10], 20, id="reordered-gates"),
        pytest.param([0, 10, 21], 20, id="past-the-end"),
        pytest.param([0, 10, 10**400], 20.0, id="oversized-start"),
    ],
)
def test_artifact_rejects_inconsistent_schedule(tmp_path, storage, starts, duration):
    circuit = QuantumCircuit(1)
    circuit.delay(10, 0)
    circuit.x(0)
    circuit.h(0)
    circuit._op_start_times = [0, 10, 15]
    circuit._duration = 20
    circuit._unit = "dt"

    if storage == "cache":
        entry = get_entry("invalid-schedule", tmp_path)
        save_compiled(entry, circuit, {})
        metadata = entry.dir / "meta.json"
        payload = json.loads(metadata.read_bytes())
        payload[0] = payload[0].partition(":")[0]
        schedule = payload[2][0]
    else:
        dataset = save_dataset(tmp_path / "dataset", [circuit])
        metadata = dataset.root / "qbalance_dataset.json"
        payload = json.loads(metadata.read_bytes())
        schedule = payload["records"][0]["schedule"]
    schedule.update(start_times=starts, duration=duration)
    metadata.write_text(json.dumps(payload), encoding="utf-8")

    if storage == "cache":
        with pytest.raises(ValueError, match="Invalid cache schedule"):
            load_compiled(entry)
    else:
        with pytest.raises(ValueError, match="Invalid circuit schedule"):
            load_dataset(dataset.root).load_circuits()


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


def test_cache_round_trips_mixed_measurement_flip_index_spellings(tmp_path):
    circuit = QuantumCircuit(2, 2)
    circuit.measure([0, 1], [0, 1])
    entry = get_entry("mixed-flip-map", tmp_path)

    save_compiled(
        entry,
        circuit,
        {
            "measurement_flip_map": {0: True, "1": 3},
            "measurement_flip_maps": [{"00": 5, 1: True}],
        },
    )

    _, metadata = load_compiled(entry)
    assert metadata["measurement_flip_map"] == {0: 1, 1: 1}
    assert metadata["measurement_flip_maps"] == [{0: 1, 1: 1}]


def test_cache_rejects_conflicting_spellings_for_the_same_measurement_flip(tmp_path):
    circuit = QuantumCircuit(1, 1)
    circuit.measure(0, 0)
    entry = get_entry("ambiguous-flip-map", tmp_path)
    save_compiled(entry, circuit, {"measurement_flip_map": {0: 1}})
    metadata = entry.dir / "meta.json"
    payload = json.loads(metadata.read_bytes())
    payload[0] = payload[0].partition(":")[0]
    payload[1]["measurement_flip_map"]["00"] = 0
    metadata.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="conflicting values for bit 0"):
        load_compiled(entry)


def test_cache_rejects_repeated_json_measurement_flip_keys(tmp_path):
    circuit = QuantumCircuit(1, 1)
    circuit.measure(0, 0)
    entry = get_entry("duplicate-key", tmp_path)
    save_compiled(entry, circuit, {"measurement_flip_map": {0: 1}})
    metadata = entry.dir / "meta.json"
    digest, _ = json.loads(metadata.read_bytes())
    conflicting = '{"measurement_flip_map": {"0": 1, "0": 0}}'
    metadata.write_text(f"[{json.dumps(digest)}, {conflicting}]", encoding="utf-8")

    with pytest.raises(ValueError, match="Duplicate key '0' in cache metadata"):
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


@pytest.fixture(params=["dataset", "cache"])
def circuit_round_trip(tmp_path, request):
    def round_trip(circuit):
        if request.param == "dataset":
            source = save_dataset(tmp_path / "dataset", [circuit], overwrite=True)
            return load_dataset(source.root).load_circuits()[0]
        entry = get_entry("schedule-round-trip", tmp_path)
        save_compiled(entry, circuit, {})
        return load_compiled(entry)[0]

    return round_trip


@pytest.mark.parametrize("magnitude, unit", [(0.125, "ns"), (6000, "ps"), (0.25, "s")])
def test_artifact_round_trip_preserves_physical_delay_and_metadata(
    circuit_round_trip, magnitude, unit
):
    from qiskit.circuit import Delay

    circuit = QuantumCircuit(1, name="timed")
    delay = Delay(magnitude, unit)
    delay.label = "clock label"
    circuit.append(delay, [0])
    circuit.x(0)
    metadata_key = "_qbalance_qpy_delays"
    circuit.metadata = {
        metadata_key: {"format": "qbalance.delay.v1", "instructions": {}},
        "owner": "fixture",
    }
    circuit._op_start_times = [0, magnitude]
    circuit._duration = magnitude
    circuit._unit = unit

    restored = circuit_round_trip(circuit)

    assert restored.data == circuit.data
    assert restored.data[0].operation.label == "clock label"
    assert restored.metadata == circuit.metadata
    assert restored.op_start_times == circuit.op_start_times
    assert circuit.data[0].operation.unit == unit
    assert circuit.data[0].operation.duration == magnitude
    assert circuit.data[0].operation.label == "clock label"
    assert circuit.metadata[metadata_key]["instructions"] == {}


def test_artifact_round_trip_preserves_a_switch_label_with_a_physical_delay(
    circuit_round_trip,
):
    from qiskit.circuit import ClassicalRegister, Delay, SwitchCaseOp
    from qiskit.circuit.controlflow import CASE_DEFAULT

    circuit = QuantumCircuit(2, 1, global_phase=0.37, metadata={"source": "timing"})
    selector = ClassicalRegister(2, "selector")
    circuit.add_register(selector)
    selected = QuantumCircuit(1, 2, global_phase=0.13, metadata={"arm": "selected"})
    wait = Delay(3.25, "ns")
    wait.label = "physical wait"
    selected.append(wait, [0])
    otherwise = QuantumCircuit(1, 2, global_phase=0.19, metadata={"arm": "default"})
    otherwise.z(0)
    circuit.append(
        SwitchCaseOp(
            selector,
            [((0, 2), selected), (CASE_DEFAULT, otherwise)],
            label="timing_switch",
        ),
        [1],
        selector[:],
    )

    restored = circuit_round_trip(circuit)

    (entry,) = restored.data
    assert isinstance(entry.operation, SwitchCaseOp)
    assert entry.operation.label == "timing_switch"
    assert entry.operation.target == restored.cregs[1]
    assert entry.qubits == (restored.qubits[1],)
    assert entry.clbits == tuple(restored.cregs[1])
    (values, body), (remaining, default) = entry.operation.cases_specifier()
    assert values == (0, 2)
    assert remaining == (CASE_DEFAULT,)
    assert body == selected
    assert body.metadata == selected.metadata
    assert body.data[0].operation.duration == 3.25
    assert body.data[0].operation.unit == "ns"
    assert body.data[0].operation.label == "physical wait"
    assert default == otherwise
    assert default.metadata == otherwise.metadata
    assert restored.global_phase == circuit.global_phase
    assert restored.metadata == circuit.metadata
    assert circuit.data[0].operation.label == "timing_switch"


def test_artifact_round_trip_preserves_native_open_cx_labels(circuit_round_trip):
    from qiskit.circuit import SwitchCaseOp
    from qiskit.circuit.controlflow import CASE_DEFAULT
    from qiskit.circuit.library import CXGate
    from qiskit.quantum_info import Operator

    from qbalance.cache import fingerprint_circuit

    caller_metadata = {
        "scope": "caller",
        "_qbalance_qpy_delays": {"format": "qbalance.delay.v1", "instructions": {}},
    }
    source = QuantumCircuit(3, 2, global_phase=0.37, metadata={**caller_metadata})
    source.append(CXGate(ctrl_state=0, label="root_open"), [2, 0])
    selected = QuantumCircuit(2, 2, global_phase=0.13, metadata={"scope": "branch"})
    selected.append(CXGate(ctrl_state=0, label="branch_open"), [1, 0])
    selected.append(CXGate(label="branch_closed"), [0, 1])
    selected.append(CXGate(ctrl_state=0), [1, 0])
    otherwise = QuantumCircuit(2, 2, global_phase=0.25)
    otherwise.z(0)
    source.append(
        SwitchCaseOp(
            source.cregs[0],
            [((0, 2), selected), (CASE_DEFAULT, otherwise)],
            label="selection",
        ),
        [0, 2],
        [0, 1],
    )

    restored = circuit_round_trip(source)

    different_label = source.copy_empty_like()
    different_label.append(CXGate(ctrl_state=0, label="different_open"), [2, 0])
    different_label.append(source.data[1])
    assert fingerprint_circuit(source) != fingerprint_circuit(different_label)
    assert restored.global_phase == source.global_phase
    assert restored.metadata == source.metadata == caller_metadata
    root, switch = restored.data
    assert root.qubits == (restored.qubits[2], restored.qubits[0])
    assert isinstance(root.operation, CXGate)
    assert root.operation.base_class is CXGate
    assert (root.operation.ctrl_state, root.operation.label) == (0, "root_open")
    assert Operator(root.operation).data == pytest.approx(
        Operator(source.data[0].operation).data, abs=1e-14
    )
    assert isinstance(switch.operation, SwitchCaseOp)
    assert switch.operation.label == "selection"
    assert switch.operation.target == restored.cregs[0]
    assert switch.qubits == (restored.qubits[0], restored.qubits[2])
    assert switch.clbits == tuple(restored.clbits)
    (group, body), (fallback, default) = switch.operation.cases_specifier()
    assert (group, fallback) == ((0, 2), (CASE_DEFAULT,))
    assert default == otherwise
    assert body.global_phase == selected.global_phase
    assert body.metadata == selected.metadata
    expected = [
        (0, "branch_open", (1, 0)),
        (1, "branch_closed", (0, 1)),
        (0, None, (1, 0)),
    ]
    actual = []
    for entry in body.data:
        assert isinstance(entry.operation, CXGate)
        assert entry.operation.base_class is CXGate
        qargs = tuple(body.find_bit(bit).index for bit in entry.qubits)
        actual.append((entry.operation.ctrl_state, entry.operation.label, qargs))
    assert actual == expected
    assert Operator(body).data == pytest.approx(Operator(selected).data, abs=1e-14)
    assert source.data[0].operation.label == "root_open"
    assert selected.data[0].operation.label == "branch_open"


@pytest.mark.parametrize(
    "version",
    [qpy.QPY_COMPATIBILITY_VERSION, qpy.QPY_VERSION],
    ids=["compatibility-version", "native-version"],
)
def test_load_qpy_circuits_reads_stock_open_cx_labels(tmp_path, version):
    from qiskit.circuit import SwitchCaseOp
    from qiskit.circuit.library import CXGate
    from qiskit.quantum_info import Operator

    from qbalance import load_qpy_circuits

    source = QuantumCircuit(3, 1, global_phase=0.37, metadata={"label": "L"})
    body = QuantumCircuit(2, 1, global_phase=0.13)
    body.append(CXGate(ctrl_state=0, label="L"), [1, 0])
    body.append(CXGate(label="L"), [0, 1])
    source.append(SwitchCaseOp(source.clbits[0], [(0, body)], label="L"), [0, 2], [0])
    path = tmp_path / "stock.qpy"
    with path.open("wb") as handle:
        qpy.dump(source, handle, version=version)

    (restored,) = load_qpy_circuits(path)

    (switch,) = restored.data
    assert restored.global_phase == source.global_phase
    assert restored.metadata == {"label": "L"}
    assert switch.qubits == (restored.qubits[0], restored.qubits[2])
    assert switch.clbits == tuple(restored.clbits)
    assert switch.operation.label == "L"
    assert switch.operation.target == restored.clbits[0]
    ((values, block),) = switch.operation.cases_specifier()
    assert values == (0,)
    assert block.global_phase == body.global_phase
    opened, closed = block.data
    assert opened.qubits == (block.qubits[1], block.qubits[0])
    assert closed.qubits == tuple(block.qubits)
    for entry, state in [(opened, 0), (closed, 1)]:
        assert isinstance(entry.operation, CXGate)
        assert entry.operation.base_class is CXGate
        assert (entry.operation.ctrl_state, entry.operation.label) == (state, "L")
    assert Operator(block).data == pytest.approx(Operator(body).data, abs=1e-14)


@pytest.fixture
def native_open_control_program():
    from qiskit.circuit import SwitchCaseOp
    from qiskit.circuit.library import (
        C3SXGate,
        C3XGate,
        C4XGate,
        CCXGate,
        CCZGate,
        CHGate,
        CSdgGate,
        CSGate,
        CSwapGate,
        CSXGate,
        CYGate,
        CZGate,
        MCXGate,
        XGate,
    )

    source = QuantumCircuit(6, 1, global_phase=0.37, metadata={"label": "L"})
    body = QuantumCircuit(5, 1, global_phase=0.13)
    for gate in (
        CYGate,
        CZGate,
        CHGate,
        CSGate,
        CSdgGate,
        CSXGate,
        CCXGate,
        C3XGate,
        CSwapGate,
        CCZGate,
        C3SXGate,
    ):
        closed = gate()
        partial = closed.ctrl_state >> 1
        qargs = list(reversed(range(closed.num_qubits)))
        body.append(gate(ctrl_state=partial, label="L"), qargs)
    body.append(CCXGate(ctrl_state=2, label="L"), [2, 0, 1])
    body.append(C3XGate(ctrl_state=5, label="L"), [1, 3, 0, 2])
    for state in (7, 13, 15):
        body.append(C4XGate(ctrl_state=state, label="L"), [1, 4, 3, 0, 2])
    if _uses_rust_qpy(qpy):
        body.append(MCXGate(4, ctrl_state=15, label="L"), [1, 4, 3, 0, 2])
    body.append(CCXGate(label="L"), [1, 2, 0])
    body.append(XGate(label="L"), [3])
    wrapped = QuantumCircuit(3, name="wrapped_control", global_phase=0.19)
    wrapped.append(CSwapGate(ctrl_state=0, label="L"), [2, 0, 1])
    body.append(wrapped.to_gate(label="L"), [2, 3, 1])
    source.append(
        SwitchCaseOp(source.clbits[0], [(0, body)], label="L"), [4, 1, 3, 0, 5], [0]
    )
    return source


def _assert_native_open_controls_restored(restored, source):
    from qiskit.quantum_info import Operator

    (switch,) = restored.data
    assert restored.metadata == source.metadata
    assert restored.global_phase == source.global_phase
    assert switch.operation.label == "L"
    assert switch.operation.target == restored.clbits[0]
    assert switch.clbits == tuple(restored.clbits)
    assert switch.qubits == tuple(restored.qubits[index] for index in (4, 1, 3, 0, 5))
    ((cases, actual),) = switch.operation.cases_specifier()
    assert cases == (0,)
    (expected,) = source.data[0].operation.blocks
    assert actual.global_phase == expected.global_phase
    for entry, original in zip(actual.data, expected.data, strict=True):
        assert entry.operation.base_class is original.operation.base_class
        assert entry.operation.name == original.operation.name
        assert entry.operation.label == original.operation.label
        assert getattr(entry.operation, "ctrl_state", None) == getattr(
            original.operation, "ctrl_state", None
        )
        assert tuple(actual.find_bit(bit).index for bit in entry.qubits) == tuple(
            expected.find_bit(bit).index for bit in original.qubits
        )
    wrapped = actual.data[-1].operation.definition
    (entry,) = wrapped.data
    original = expected.data[-1].operation.definition.data[0].operation
    assert entry.operation.base_class is original.base_class
    assert (entry.operation.ctrl_state, entry.operation.label) == (0, "L")
    assert entry.qubits == (wrapped.qubits[2], wrapped.qubits[0], wrapped.qubits[1])
    assert Operator(actual).data == pytest.approx(Operator(expected).data, abs=1e-14)


def test_artifact_round_trip_preserves_other_native_open_control_labels(
    circuit_round_trip, native_open_control_program
):
    restored = circuit_round_trip(native_open_control_program)
    _assert_native_open_controls_restored(restored, native_open_control_program)


@pytest.fixture
def native_mcx_program():
    from warnings import catch_warnings, filterwarnings

    from qiskit.circuit.library import MCXGate

    circuit = QuantumCircuit(6, global_phase=0.17)
    with catch_warnings():
        filterwarnings(
            "ignore",
            message=r"The method .*MCXGate\.get_num_ancilla_qubits.* is pending deprecation",
            category=PendingDeprecationWarning,
            module=r"qiskit\.circuit\.library\.standard_gates\.x",
        )
        for controls, state, label, wires in (
            (3, 0, "open", (4, 1, 5, 2)),
            (4, 6, None, (1, 0, 3, 4, 2)),
            (5, 31, "closed", (5, 1, 0, 3, 2, 4)),
        ):
            circuit.append(MCXGate(controls, ctrl_state=state, label=label), wires)
    return circuit


def _assert_native_mcx_restored(restored, circuit):
    from qiskit.circuit.library import MCXGate
    from qiskit.quantum_info import Operator

    for actual, original in zip(restored.data, circuit.data, strict=True):
        assert type(actual.operation) is MCXGate
        assert actual.operation.ctrl_state == original.operation.ctrl_state
        assert actual.operation.num_ctrl_qubits == original.operation.num_ctrl_qubits
        assert actual.operation.label == original.operation.label
        assert actual.qubits == original.qubits
    assert Operator(restored).data == pytest.approx(Operator(circuit).data, abs=1e-14)


def test_artifact_round_trip_preserves_native_mcx_control_masks(
    circuit_round_trip, native_mcx_program
):
    restored = circuit_round_trip(native_mcx_program)
    _assert_native_mcx_restored(restored, native_mcx_program)


def test_load_qpy_preserves_native_mcx_control_masks_from_stock_writer(
    tmp_path, native_mcx_program
):
    from qbalance import load_qpy_circuits

    path = tmp_path / "stock-mcx.qpy"
    with path.open("wb") as handle:
        qpy.dump(native_mcx_program, handle, version=qpy.QPY_COMPATIBILITY_VERSION)

    (restored,) = load_qpy_circuits(path)
    _assert_native_mcx_restored(restored, native_mcx_program)


@pytest.mark.parametrize(
    "version",
    [qpy.QPY_COMPATIBILITY_VERSION, qpy.QPY_VERSION],
    ids=["compatibility-version", "native-version"],
)
def test_load_qpy_circuits_reads_other_stock_open_control_labels(
    tmp_path, version, native_open_control_program
):
    from qbalance import load_qpy_circuits

    path = tmp_path / "stock-controls.qpy"
    with path.open("wb") as handle:
        qpy.dump(native_open_control_program, handle, version=version)

    (restored,) = load_qpy_circuits(path)

    _assert_native_open_controls_restored(restored, native_open_control_program)


def test_load_qpy_preserves_native_labels_on_historical_c_if_gates():
    from qiskit.circuit import IfElseOp
    from qiskit.circuit.library import CXGate
    from qiskit.quantum_info import Operator

    from qbalance import load_qpy_circuits

    # Stock Qiskit 1.4.5 qpy.dump(..., version=13), generated with QuantumRegister
    # (3, "wire"), ClassicalRegister(1, "spare"), ClassicalRegister(2, "flags"),
    # name "direct_conditions", phase .37 and metadata {"label": "L"}.
    # Append open CX[L] on (2,0), open CX[L] on (2,0).c_if(flags[1], False),
    # open CX[L] on (1,2).c_if(flags, 2), and closed CX[L] on (2,1).
    # Then append open CX[M] on (1,2) inside if_test((flags[0], True), label="L").
    path = Path(__file__).with_name("fixtures") / "legacy_direct_c_if_v13.qpy"
    (restored,) = load_qpy_circuits(path)

    assert restored.name == "direct_conditions"
    assert restored.global_phase == 0.37
    assert restored.metadata == {"label": "L"}
    flags = restored.cregs[1]
    assert flags.name == "flags"
    opened, on_bit, on_register, closed, explicit = restored.data
    assert on_bit.clbits == on_register.clbits == ()
    assert explicit.clbits == (flags[0],)
    for entry, state, wires in [(opened, 0, (2, 0)), (closed, 1, (2, 1))]:
        assert entry.operation.base_class is CXGate
        assert (entry.operation.ctrl_state, entry.operation.label) == (state, "L")
        assert entry.qubits == tuple(restored.qubits[index] for index in wires)

    expected = Operator(CXGate(ctrl_state=0)).data
    for entry, condition, wires, wrapper_label, gate_label in (
        (on_bit, (flags[1], False), (2, 0), None, "L"),
        (on_register, (flags, 2), (1, 2), None, "L"),
        (explicit, (flags[0], True), (1, 2), "L", "M"),
    ):
        option = entry.operation
        assert isinstance(option, IfElseOp)
        assert option.condition == condition
        assert option.label == wrapper_label
        assert entry.qubits == tuple(restored.qubits[index] for index in wires)
        (body,) = option.blocks
        if wrapper_label is None:
            assert body.num_clbits == 0
        (pulse,) = body.data
        assert pulse.operation.base_class is CXGate
        assert (pulse.operation.ctrl_state, pulse.operation.label) == (0, gate_label)
        assert pulse.qubits == tuple(body.qubits)
        assert Operator(body).data == pytest.approx(expected, abs=1e-14)
    if _uses_rust_qpy(qpy):
        from qbalance.cache import fingerprint_circuit

        (repeated_load,) = load_qpy_circuits(path)
        assert fingerprint_circuit(repeated_load) == fingerprint_circuit(restored)


def test_load_qpy_keeps_operand_order_on_unlabeled_historical_c_if_gates():
    from qiskit.circuit import IfElseOp
    from qiskit.circuit.library import C4XGate, CCXGate, CXGate
    from qiskit.quantum_info import Operator

    from qbalance import load_qpy_circuits

    # Stock Qiskit 1.4.5, qpy.dump(..., version=13), with QuantumRegister(5, "wire"),
    # ClassicalRegister(1, "spare"), ClassicalRegister(2, "flags"), global phase
    # .29 and metadata {"archive": "unlabeled"}. The five records below are
    # unlabeled CX/CCX/C4X appended on the listed operands with direct .c_if
    # conditions, followed by unconditional CX[ordinary] on (0,1).
    path = Path(__file__).with_name("fixtures") / "legacy_unlabeled_c_if_v13.qpy"
    (restored,) = load_qpy_circuits(path)

    assert restored.name == "unlabeled_direct_conditions"
    assert restored.global_phase == 0.29
    assert restored.metadata == {"archive": "unlabeled"}
    flags = restored.cregs[1]
    assert flags.name == "flags"
    *conditioned, ordinary = restored.data
    expected = [
        ((flags[1], False), (1, 0), CXGate, 0),
        ((flags, 2), (2, 0), CXGate, 1),
        ((flags[0], True), (2, 0, 1), CCXGate, 1),
        ((flags, 1), (1, 2, 0), CCXGate, 2),
        ((flags, 3), (4, 1, 3, 0, 2), C4XGate, 11),
    ]
    for entry, (condition, wires, gate, state) in zip(
        conditioned, expected, strict=True
    ):
        option = entry.operation
        assert isinstance(option, IfElseOp)
        assert option.condition == condition
        assert option.label is None
        assert entry.qubits == tuple(restored.qubits[index] for index in wires)
        assert entry.clbits == ()
        (body,) = option.blocks
        assert body.num_clbits == 0
        (pulse,) = body.data
        assert pulse.operation.base_class is gate
        assert pulse.operation.ctrl_state == state
        assert pulse.operation.label is None
        assert pulse.qubits == tuple(body.qubits)
        assert Operator(body).data == pytest.approx(
            Operator(gate(ctrl_state=state)).data, abs=1e-14
        )
    assert ordinary.operation.base_class is CXGate
    assert ordinary.operation.ctrl_state == 1
    assert ordinary.operation.label == "ordinary"
    assert ordinary.qubits == (restored.qubits[0], restored.qubits[1])


def test_load_qpy_restores_parameterized_historical_c_if_gates():
    from uuid import UUID

    from qiskit.circuit import IfElseOp
    from qiskit.circuit.library import (
        CPhaseGate,
        CRXGate,
        CRYGate,
        CRZGate,
        CU1Gate,
        CU3Gate,
        CUGate,
    )
    from qiskit.quantum_info import Operator

    from qbalance import load_qpy_circuits

    # Stock Qiskit 1.4.5, qpy.dump(..., version=13), with QuantumRegister(4, "wire"),
    # ClassicalRegister(1, "spare"), ClassicalRegister(2, "flags"), global phase
    # .31 and metadata {"archive": "parameterized"}. The gates below were appended
    # with direct .c_if conditions. CRX uses legacy_angle * .25 + .125, followed by
    # the other conditions and then an unconditional RZ(legacy_angle) on wire 1.
    path = Path(__file__).with_name("fixtures") / "legacy_parameterized_c_if_v13.qpy"
    (restored,) = load_qpy_circuits(path)

    assert restored.name == "parameterized_direct_conditions"
    assert restored.global_phase == 0.31
    assert restored.metadata == {"archive": "parameterized"}
    (angle,) = restored.parameters
    assert angle.name == "legacy_angle"
    assert angle.uuid == UUID("f8a2ccdb-2f2f-4d47-b788-07cd91cfde95")
    symbolic = restored.data[0].operation.blocks[0].data[0].operation.params[0]
    assert symbolic.parameters == {angle}
    assert restored.data[-1].operation.params == [angle]

    bound = restored.assign_parameters({angle: 0.8})
    assert not bound.parameters
    flags = bound.cregs[1]
    assert flags.name == "flags"
    *conditioned, ordinary = bound.data
    expected = [
        ((flags[1], False), (3, 0), CRXGate(0.325, ctrl_state=0, label="rotation")),
        ((flags, 2), (2, 1), CRYGate(0.41)),
        ((flags, 1), (1, 3), CRZGate(-0.27, ctrl_state=0)),
        ((flags[0], True), (0, 2), CPhaseGate(0.23, label="phase")),
        (
            (flags, 3),
            (3, 1),
            CUGate(0.31, -0.4, 0.52, 0.17, ctrl_state=0, label="general"),
        ),
        ((flags[0], False), (2, 3), CU1Gate(0.62, ctrl_state=0, label="u1")),
        ((flags, 0), (3, 2), CU3Gate(0.35, -0.21, 0.72)),
    ]
    for entry, (condition, wires, gate) in zip(conditioned, expected, strict=True):
        option = entry.operation
        assert isinstance(option, IfElseOp)
        assert option.condition == condition
        assert option.label is None
        assert entry.qubits == tuple(bound.qubits[index] for index in wires)
        assert entry.clbits == ()
        (body,) = option.blocks
        assert body.num_clbits == 0
        (pulse,) = body.data
        assert pulse.operation.base_class is gate.base_class
        assert pulse.operation.ctrl_state == gate.ctrl_state
        assert pulse.operation.label == gate.label
        assert pulse.operation.params == pytest.approx(gate.params)
        assert pulse.qubits == tuple(body.qubits)
        assert Operator(body).data == pytest.approx(Operator(gate).data, abs=1e-14)
    assert ordinary.operation.name == "rz"
    assert ordinary.operation.label == "ordinary"
    assert ordinary.operation.params == [0.8]
    assert ordinary.qubits == (bound.qubits[1],)


def test_load_qpy_restores_variable_control_masks_on_historical_c_if_gates(tmp_path):
    from uuid import UUID

    from qiskit.circuit import IfElseOp
    from qiskit.circuit.library import MCPhaseGate, MCU1Gate
    from qiskit.quantum_info import Operator

    from qbalance import load_qpy_circuits

    # Stock Qiskit 1.4.5, qpy.dump(..., version=13), with QuantumRegister(5, "wire"),
    # ClassicalRegister(1, "spare"), ClassicalRegister(2, "flags"), global phase
    # .27 and metadata {"archive": "multi-phase"}. The first five operations
    # used direct .c_if conditions. The first MCPhase angle was legacy_phase *
    # .25 + .125. Repeat that MCPhase and the partial-mask MCU1 unconditionally,
    # then append RZ(legacy_phase, label="ordinary") on wire 1.
    path = (
        Path(__file__).with_name("fixtures") / "legacy_variable_controls_c_if_v13.qpy"
    )
    (historical,) = load_qpy_circuits(path)
    saved = save_dataset(tmp_path / "dataset", [historical])
    (resaved,) = load_dataset(saved.root).load_circuits()

    for restored in (historical, resaved):
        assert restored.name == "variable_control_conditions"
        assert restored.global_phase == 0.27
        assert restored.metadata == {"archive": "multi-phase"}
        (angle,) = restored.parameters
        assert angle.name == "legacy_phase"
        assert angle.uuid == UUID("73b781e6-fa57-4cf4-98a1-cb01cf3116f7")
        symbolic = restored.data[0].operation.blocks[0].data[0].operation.params[0]
        assert symbolic.parameters == {angle}
        assert restored.data[-3].operation.params[0].parameters == {angle}
        assert restored.data[-1].operation.params == [angle]

        bound = restored.assign_parameters({angle: 0.8})
        assert not bound.parameters
        flags = bound.cregs[1]
        assert flags.name == "flags"
        *controlled, rotation = bound.data
        phase = MCPhaseGate(0.325, 2, ctrl_state=1, label="P")
        unit = MCU1Gate(0.23, 3, ctrl_state=5, label="P")
        expected = [
            ((flags[1], False), (4, 0, 2), phase),
            ((flags, 2), (2, 0, 4, 1), MCPhaseGate(0.41, 3, ctrl_state=0)),
            ((flags, 1), (0, 3, 1), MCU1Gate(-0.27, 2, ctrl_state=0)),
            ((flags[0], True), (4, 2, 1, 3), unit),
            ((flags, 3), (3, 4, 2), MCPhaseGate(0.58, 2, label="P")),
            (None, (4, 0, 2), phase),
            (None, (4, 2, 1, 3), unit),
        ]
        for entry, (condition, wires, gate) in zip(controlled, expected, strict=True):
            assert entry.qubits == tuple(bound.qubits[index] for index in wires)
            assert entry.clbits == ()
            actual = entry.operation
            if condition is not None:
                assert isinstance(actual, IfElseOp)
                assert actual.condition == condition
                assert actual.label is None
                (body,) = actual.blocks
                assert body.num_clbits == 0
                assert body.global_phase == 0
                (pulse,) = body.data
                assert pulse.qubits == tuple(body.qubits)
                actual = pulse.operation
            assert actual.base_class is gate.base_class
            assert actual.num_ctrl_qubits == gate.num_ctrl_qubits
            assert actual.ctrl_state == gate.ctrl_state
            assert actual.label == gate.label
            assert actual.params == pytest.approx(gate.params)
            assert Operator(actual).data == pytest.approx(
                Operator(gate).data, abs=1e-14
            )
        assert rotation.operation.name == "rz"
        assert rotation.operation.label == "ordinary"
        assert rotation.operation.params == [0.8]
        assert rotation.qubits == (bound.qubits[1],)


def test_load_qpy_migrates_historical_single_qubit_c_if_gates(tmp_path):
    from uuid import UUID

    from qiskit.circuit import IfElseOp
    from qiskit.circuit.library import HGate, MCPhaseGate, RGate, RZGate, UGate, XGate
    from qiskit.quantum_info import Operator

    from qbalance import load_qpy_circuits

    # Stock Qiskit 1.4.5, qpy.dump(..., version=13), with QuantumRegister(5, "wire"),
    # ClassicalRegister(1, "spare"), ClassicalRegister(2, "flags"), global phase
    # .33 and metadata {"archive": "single-qubit"}. The six gates below used
    # direct .c_if. RZ uses legacy_angle * .25 + .125 and U uses legacy_angle
    # * .5 + .25 for lambda. The final RX(legacy_angle) is unconditional.
    path = Path(__file__).with_name("fixtures") / "legacy_single_qubit_c_if_v13.qpy"
    (historical,) = load_qpy_circuits(path)
    saved = save_dataset(tmp_path / "dataset", [historical])
    (resaved,) = load_dataset(saved.root).load_circuits()

    for restored in (historical, resaved):
        assert restored.name == "single_qubit_direct_conditions"
        assert restored.global_phase == 0.33
        assert restored.metadata == {"archive": "single-qubit"}
        (angle,) = restored.parameters
        assert angle.name == "legacy_angle"
        assert angle.uuid == UUID("d024ac94-149b-4938-be73-8173511ed940")
        for index, parameter in ((2, 0), (3, 2)):
            (body,) = restored.data[index].operation.blocks
            assert body.data[0].operation.params[parameter].parameters == {angle}
        assert restored.data[-1].operation.params == [angle]

        bound = restored.assign_parameters({angle: 0.8})
        assert not bound.parameters
        flags = bound.cregs[1]
        assert flags.name == "flags"
        *conditioned, rotation = bound.data
        expected = [
            ((flags[1], False), (3,), XGate(label="L")),
            ((flags, 2), (2,), HGate()),
            ((flags, 1), (4,), RZGate(0.325, label="L")),
            ((flags[0], True), (1,), UGate(0.41, -0.23, 0.65)),
            ((flags[0], False), (2,), RGate(0.31, -0.45, label="L")),
            ((flags, 3), (3, 0, 2), MCPhaseGate(0.27, 2, ctrl_state=1, label="P")),
        ]
        for entry, (condition, wires, gate) in zip(conditioned, expected, strict=True):
            option = entry.operation
            assert isinstance(option, IfElseOp)
            assert option.condition == condition
            assert option.label is None
            assert entry.qubits == tuple(bound.qubits[index] for index in wires)
            assert entry.clbits == ()
            (body,) = option.blocks
            assert body.num_clbits == 0
            (pulse,) = body.data
            assert pulse.operation.base_class is gate.base_class
            assert getattr(pulse.operation, "ctrl_state", None) == getattr(
                gate, "ctrl_state", None
            )
            assert pulse.operation.label == gate.label
            assert pulse.operation.params == pytest.approx(gate.params)
            assert pulse.qubits == tuple(body.qubits)
            assert Operator(body).data == pytest.approx(Operator(gate).data, abs=1e-14)
        assert rotation.operation.name == "rx"
        assert rotation.operation.label == "ordinary"
        assert rotation.operation.params == [0.8]
        assert rotation.qubits == (bound.qubits[4],)


@pytest.mark.parametrize(
    ("magnitude", "unit"),
    [(40_500, "ps"), (40.5, "ns"), (0.0405, "us"), (0.0000405, "ms"), (4.05e-8, "s")],
)
def test_plain_qpy_schedules_equivalent_physical_delays_exactly(magnitude, unit):
    from io import BytesIO

    from qiskit.circuit import Delay, Parameter
    from qiskit.circuit.library import XGate
    from qiskit.transpiler import InstructionProperties, Target

    from qbalance._qpy import dump_qpy

    target = Target(num_qubits=1, dt=0.5e-9)
    target.add_instruction(Delay(Parameter("duration")), {(0,): None})
    target.add_instruction(
        XGate(), {(0,): InstructionProperties(duration=4 * target.dt)}
    )
    circuit = QuantumCircuit(1)
    circuit.delay(magnitude, 0, unit)
    circuit.x(0)
    payload = BytesIO()
    dump_qpy(qpy, circuit, payload)
    payload.seek(0)

    raw = qpy.load(payload)[0]
    scheduled = transpile(
        raw, target=target, optimization_level=0, scheduling_method="asap"
    )

    assert scheduled.op_start_times == [0, 81]
    assert scheduled.data[0].operation == Delay(81, "dt")


@pytest.mark.parametrize("unit", ["dt", "ns"])
def test_artifact_round_trip_keeps_symbolic_delay_bindable(circuit_round_trip, unit):
    from qiskit.circuit import Delay, Parameter

    from qbalance.cache import fingerprint_circuit

    duration = Parameter("duration")
    circuit = QuantumCircuit(1)
    delay = Delay(2 * duration + 1, unit)
    delay.label = "symbolic delay"
    circuit.append(delay, [0])

    fingerprint = fingerprint_circuit(circuit)
    assert fingerprint == fingerprint_circuit(circuit)
    different_unit = circuit.copy()
    different_unit.data[0] = different_unit.data[0].replace(
        operation=Delay(2 * duration + 1, "dt" if unit == "ns" else "ns")
    )
    assert fingerprint != fingerprint_circuit(different_unit)
    restored = circuit_round_trip(circuit)
    bound = restored.assign_parameters({duration: 3})

    assert restored.data[0].operation.label == "symbolic delay"
    assert bound.data[0].operation.duration == 7
    assert bound.data[0].operation.unit == unit


def test_artifact_round_trip_preserves_delays_in_blocks_and_definitions(
    circuit_round_trip,
):
    from qiskit.circuit import Delay, Gate

    custom = QuantumCircuit(1, name="pause")
    custom.metadata = {"nested": "instruction"}
    custom.delay(0.25, 0, "ns")
    inner = QuantumCircuit(1)
    inner.metadata = {"nested": "branch"}
    inner.delay(0.125, 0, "us")
    circuit = QuantumCircuit(1, 1)
    circuit.if_else((circuit.clbits[0], 0), inner, None, [0], [])
    circuit.append(custom.to_instruction(), [0])
    custom_gate = Gate("custom_delay_definition", 1, [])
    custom_gate.definition = custom.copy()
    circuit.append(custom_gate, [0])

    restored = circuit_round_trip(circuit)

    branch = restored.data[0].operation.blocks[0]
    definition = restored.data[1].operation.definition
    assert branch.metadata == inner.metadata
    assert branch.data[0].operation == Delay(0.125, "us")
    assert definition.data[0].operation == Delay(0.25, "ns")
    assert restored.data[2].operation.definition.data[0].operation == Delay(0.25, "ns")


def test_cache_transport_accepts_native_and_plain_composite_circuits():
    from qiskit.circuit import AnnotatedOperation, InverseModifier
    from qiskit.circuit.library import XGate

    from qbalance._qpy_cache_safety import cache_safe_circuit

    sub = QuantumCircuit(1, name="pause")
    sub.delay(0.125, 0, "ns")
    circuit = QuantumCircuit(2, 2)
    circuit.append(sub.to_instruction(), [0])
    circuit.append(AnnotatedOperation(XGate(), [InverseModifier()]), [1])
    circuit.cx(0, 1)
    with circuit.if_test((circuit.clbits[0], True)):
        circuit.x(0)
    circuit.measure([0, 1], [0, 1])

    assert cache_safe_circuit(circuit)
    assert cache_safe_circuit(object())


def test_cache_transport_checks_ancilla_register_ownership():
    from qiskit.circuit import AncillaQubit, AncillaRegister, QuantumRegister

    from qbalance._qpy import dump_qpy, load_qpy
    from qbalance._qpy_cache_safety import cache_safe_circuit
    from qbalance.cache import fingerprint_circuit

    register = AncillaRegister(2, "q")
    attached = QuantumCircuit(register, name="registered")
    ordinary = QuantumCircuit(QuantumRegister(2, "q"), name="registered")
    external = QuantumCircuit()
    external.add_bits([register[0]])

    assert cache_safe_circuit(ordinary)
    assert cache_safe_circuit(ordinary, for_storage=True)
    assert fingerprint_circuit(attached) != fingerprint_circuit(ordinary)
    empty = QuantumCircuit(AncillaRegister(0, "empty"), name="q")
    ordinary_empty = QuantumCircuit(QuantumRegister(0, "empty"), name="q")
    alias_empty = QuantumCircuit(AncillaRegister(bits=[], name="empty"), name="q")
    assert (
        len(
            {
                fingerprint_circuit(value)
                for value in (empty, ordinary_empty, alias_empty)
            }
        )
        == 3
    )
    for circuit in (attached, external):
        assert cache_safe_circuit(circuit)
        assert cache_safe_circuit(circuit, for_storage=True)
        buffer = BytesIO()
        dump_qpy(qpy, circuit, buffer)
        buffer.seek(0)
        (restored,) = load_qpy(qpy, buffer)
        assert restored.num_ancillas == circuit.num_ancillas
        assert type(restored.qubits[0]) is AncillaQubit
        assert tuple(map(type, restored.qregs)) == tuple(map(type, circuit.qregs))

    alias = AncillaRegister(bits=[AncillaQubit()], name="alias")
    ordinary_alias = QuantumRegister(bits=[register[0]], name="alias")
    assert cache_safe_circuit(QuantumCircuit(alias), for_storage=True)
    assert cache_safe_circuit(QuantumCircuit(ordinary_alias), for_storage=True)


def test_cache_distinguishes_ancilla_membership_from_register_membership():
    from qiskit.circuit import AncillaRegister, QuantumRegister

    from qbalance.cache import fingerprint_circuit

    owner = AncillaRegister(2, "work")
    alias = QuantumRegister(bits=list(owner), name="alias")
    explicit = QuantumCircuit(name="mixed")
    explicit.add_bits(list(owner))
    explicit.add_register(alias, owner)
    via_registers = QuantumCircuit(alias, owner, name="mixed")

    assert explicit.qubits == via_registers.qubits
    assert explicit.qregs == via_registers.qregs
    assert explicit.ancillas != via_registers.ancillas
    assert fingerprint_circuit(explicit) != fingerprint_circuit(via_registers)


@pytest.mark.parametrize(
    ("container", "control_state"),
    [
        ("annotation", None),
        ("controlled_definition", 0),
        ("controlled_definition", 1),
        ("controlled_base", 0),
        ("controlled_base", 1),
    ],
)
def test_cache_transport_preserves_ancillas_in_wrapped_definitions(
    container, control_state
):
    from qiskit.circuit import (
        AncillaQubit,
        AncillaRegister,
        AnnotatedOperation,
        ControlledGate,
        Gate,
        Instruction,
        InverseModifier,
        QuantumRegister,
    )
    from qiskit.circuit.library import XGate

    from qbalance._qpy import dump_qpy, load_qpy
    from qbalance._qpy_cache_safety import cache_safe_circuit
    from qbalance.cache import fingerprint_circuit

    def program(register):
        width = 2 if container == "controlled_definition" else 1
        body = QuantumCircuit(register(width, "work"), name="body")
        body.x(0)
        if container == "annotation":
            wrapped = Instruction("wrapped", 1, 0, [])
            wrapped.definition = body
            operation = AnnotatedOperation(wrapped, InverseModifier())
        else:
            if container == "controlled_base":
                base = Gate("base", 1, [])
                base.definition = body
                definition = QuantumCircuit(2, name="closed")
                definition.cx(0, 1)
            else:
                base = XGate()
                definition = body
            operation = ControlledGate(
                "wrapped",
                2,
                [],
                num_ctrl_qubits=1,
                ctrl_state=control_state,
                base_gate=base,
                definition=definition,
            )
        circuit = QuantumCircuit(operation.num_qubits, name="program")
        circuit.append(operation, circuit.qubits)
        return circuit

    circuit = program(AncillaRegister)
    assert cache_safe_circuit(circuit)
    assert cache_safe_circuit(circuit, for_storage=True)
    fingerprint = fingerprint_circuit(circuit)
    assert fingerprint == fingerprint_circuit(circuit)
    assert fingerprint != fingerprint_circuit(program(QuantumRegister))

    buffer = BytesIO()
    dump_qpy(qpy, circuit, buffer)
    buffer.seek(0)
    (loaded,) = load_qpy(qpy, buffer)
    operation = loaded.data[0].operation
    if container == "annotation":
        assert operation.modifiers == [InverseModifier()]
        body = operation.base_op.definition
    else:
        assert operation.ctrl_state == control_state
        body = (
            operation.base_gate.definition
            if container == "controlled_base"
            else operation._definition
        )
    assert type(body.qregs[0]) is AncillaRegister
    assert type(body.qubits[0]) is AncillaQubit
    assert body.ancillas == body.qubits


def test_cache_does_not_reuse_ordinary_qubit_compilation_for_a_loose_ancilla(
    tmp_path, monkeypatch
):
    from qiskit.circuit import AncillaQubit, Qubit

    from qbalance.strategies import StrategySpec
    from qbalance.workflow import workload

    ordinary = QuantumCircuit(name="loose")
    ordinary.add_bits([Qubit()])
    ancillary = QuantumCircuit(name="loose")
    ancillary.add_bits([AncillaQubit()])
    calls = []

    def compile_ensemble(circuit, **kwargs):
        calls.append(circuit.num_ancillas)
        return [circuit], {"ancillas": circuit.num_ancillas}

    monkeypatch.setattr(workload, "compile_ensemble", compile_ensemble)
    backend = GenericBackendV2(2, seed=0)
    spec = StrategySpec()

    def compile_count(circuit):
        (restored,), metrics = workload._compile_cached(
            circuit, backend, spec, False, tmp_path
        )
        assert type(restored.qubits[0]) is type(circuit.qubits[0])
        return metrics["ancillas"]

    assert compile_count(ordinary) == 0
    assert compile_count(ancillary) == 1
    assert compile_count(ordinary) == 0
    assert compile_count(ancillary) == 1
    assert calls == [0, 1]


@pytest.mark.parametrize("vector_index", [False, True])
def test_compile_cache_preserves_a_loop_index_parameter(
    tmp_path, monkeypatch, vector_index
):
    from qiskit.circuit import Parameter, ParameterVector

    from qbalance.strategies import StrategySpec
    from qbalance.workflow import workload

    index = ParameterVector("index", 1)[0] if vector_index else Parameter("index")
    circuit = QuantumCircuit(1, name="loop")
    with circuit.for_loop(range(3), index):
        circuit.rx(index, 0)

    calls = []

    def compile_ensemble(circuit, **kwargs):
        calls.append(circuit)
        return [circuit], {}

    monkeypatch.setattr(workload, "compile_ensemble", compile_ensemble)
    backend = GenericBackendV2(2, seed=0)
    spec = StrategySpec()

    for _ in range(2):
        (compiled,), _ = workload._compile_cached(
            circuit, backend, spec, False, tmp_path
        )
        assert compiled.parameters == circuit.parameters
        assert compiled.data[0].operation.params[1] == index
        assert isinstance(compiled.data[0].operation.params[1], type(index))

    assert len(calls) == (2 if vector_index and _uses_rust_qpy(qpy) else 1)


def test_cache_transport_checks_unrestored_annotation_bindings_only_for_storage():
    from qiskit.circuit import AnnotatedOperation, InverseModifier, Parameter
    from qiskit.circuit.library import RXGate

    from qbalance._qpy_cache_safety import cache_safe_circuit

    theta = Parameter("theta")
    annotation = AnnotatedOperation(RXGate(theta), InverseModifier())
    circuit = QuantumCircuit(1)
    circuit.append(annotation, [0])
    assert cache_safe_circuit(circuit)
    assert cache_safe_circuit(circuit, for_storage=True)

    nested = QuantumCircuit(1)
    nested.append(AnnotatedOperation(annotation, InverseModifier()), [0])
    assert cache_safe_circuit(nested)
    assert cache_safe_circuit(nested, for_storage=True) is not _uses_rust_qpy(qpy)


def test_cache_transport_checks_direct_annotated_control_flow():
    from qiskit.circuit import AnnotatedOperation, ForLoopOp, InverseModifier

    from qbalance._qpy import dump_qpy, load_qpy
    from qbalance._qpy_cache_safety import cache_safe_circuit

    body = QuantumCircuit(1)
    body.x(0)
    operation = AnnotatedOperation(ForLoopOp(range(3), None, body), InverseModifier())
    circuit = QuantumCircuit(1)
    circuit.append(operation, [0])

    supports_base = not _uses_rust_qpy(qpy)
    assert cache_safe_circuit(circuit) is supports_base
    assert cache_safe_circuit(circuit, for_storage=True) is supports_base
    buffer = BytesIO()
    if supports_base:
        dump_qpy(qpy, circuit, buffer)
        buffer.seek(0)
        (loaded,) = load_qpy(qpy, buffer)
        assert type(loaded.data[0].operation.base_op) is ForLoopOp
    else:
        with pytest.raises(ValueError, match="control.flow"):
            dump_qpy(qpy, circuit, buffer)


@pytest.mark.parametrize(
    "placement", ["gate", "phase", "delay", "evolution", "definition"]
)
def test_cache_transport_checks_legacy_parameter_expression_locations(placement):
    from qiskit.circuit import Parameter, ParameterVector
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import SparsePauliOp

    from qbalance._qpy import dump_qpy, load_qpy
    from qbalance._qpy_cache_safety import cache_safe_circuit

    a = Parameter("a")
    b = ParameterVector("b", 1)[0]
    expression = a - 0.25 * b
    circuit = QuantumCircuit(1)
    if placement == "gate":
        circuit.rx(expression, 0)
    elif placement == "phase":
        circuit.global_phase = expression
    elif placement == "delay":
        circuit.delay(expression, 0, "ns")
    elif placement == "evolution":
        circuit.append(PauliEvolutionGate(SparsePauliOp("X"), time=expression), [0])
    else:
        definition = QuantumCircuit(1, name="wrapped")
        definition.rx(expression, 0)
        circuit.append(definition.to_gate(), [0])

    buffer = BytesIO()
    dump_qpy(qpy, circuit, buffer)
    buffer.seek(0)
    (loaded,) = load_qpy(qpy, buffer)
    if placement == "phase":
        restored = loaded.global_phase
    elif placement == "definition":
        restored = loaded.data[0].operation.definition.data[0].operation.params[0]
    else:
        restored = loaded.data[0].operation.params[0]
    values = {a: 0.8, b: 0.5}
    assert float(restored.bind(values)) == pytest.approx(float(expression.bind(values)))
    assert cache_safe_circuit(circuit)
    assert cache_safe_circuit(circuit, for_storage=True)


@pytest.mark.parametrize(
    "operator", ["sub", "truediv", "pow", "rsub", "rtruediv", "rpow"]
)
def test_cache_transport_checks_legacy_noncommutative_rhs(operator):
    from qiskit.circuit import Parameter, ParameterVector

    from qbalance._qpy import dump_qpy
    from qbalance._qpy_cache_safety import cache_safe_circuit

    a = Parameter("a")
    b = ParameterVector("b", 1)[0]
    expression = getattr(a, f"__{operator}__")(0.25 * b)
    circuit = QuantumCircuit(1)
    circuit.rx(expression, 0)
    buffer = BytesIO()
    dump_qpy(qpy, circuit, buffer)
    buffer.seek(0)
    (loaded,) = qpy.load(buffer)
    values = {a: 0.8, b: 0.5}
    expected = circuit.assign_parameters(values).data[0].operation.params[0]
    observed = loaded.assign_parameters(values).data[0].operation.params[0]

    assert observed == pytest.approx(expected)
    assert cache_safe_circuit(circuit)


def test_cache_transport_keeps_unaffected_parameter_expression_replays():
    from qiskit.circuit import Parameter, ParameterVector

    from qbalance._qpy_cache_safety import cache_safe_circuit

    a = Parameter("a")
    b = ParameterVector("b", 1)[0]
    circuit = QuantumCircuit(1)
    for expression in (a - b, a + 0.25 * b, 0.25 * a - b, 1 - 0.25 * b):
        circuit.rx(expression, 0)

    assert cache_safe_circuit(circuit)
    assert cache_safe_circuit(circuit, for_storage=True)


@pytest.mark.parametrize(
    "operation", ["cancel", "cancel_with_symbol", "gradient", "partial_bind"]
)
def test_cache_transport_preserves_declared_expression_parameters(operation):
    from qiskit.circuit import Parameter, ParameterVector

    from qbalance._qpy import dump_qpy, load_qpy
    from qbalance._qpy_cache_safety import cache_safe_circuit

    p = Parameter("p")
    q = ParameterVector("q", 1)[0]
    if operation == "cancel":
        expression = p - p
    elif operation == "cancel_with_symbol":
        expression = p * 0 + q
    elif operation == "gradient":
        expression = (p * p + q).gradient(p)
    else:
        expression = (p + q).bind({p: 0.5})
    circuit = QuantumCircuit(1)
    circuit.rx(expression, 0)
    buffer = BytesIO()
    try:
        dump_qpy(qpy, circuit, buffer)
        buffer.seek(0)
        (loaded,) = load_qpy(qpy, buffer)
    except (IndexError, KeyError, AttributeError):
        preserved = False
    else:
        preserved = loaded.parameters == circuit.parameters

    assert cache_safe_circuit(circuit) is preserved
    assert cache_safe_circuit(circuit, for_storage=True) is preserved
    if operation == "partial_bind":
        assert preserved
        values = {q: 0.4}
        original = circuit.assign_parameters(values).data[0].operation.params[0]
        restored = loaded.assign_parameters(values).data[0].operation.params[0]
        assert restored == pytest.approx(original)


@pytest.mark.parametrize(
    "placement", ["direct", "block", "definition", "base-op", "base-gate"]
)
def test_cache_transport_rejects_lost_custom_operation_class(placement):
    from qiskit.circuit import AnnotatedOperation, ControlledGate, Gate, InverseModifier

    from qbalance._qpy_cache_safety import cache_safe_circuit

    class CustomGate(Gate):
        def __init__(self):
            super().__init__("custom", 1, [])
            self.definition = QuantumCircuit(1)
            self.definition.h(0)

    custom = CustomGate()
    circuit = QuantumCircuit(2, 2)
    if placement == "direct":
        circuit.append(custom, [0])
    elif placement == "block":
        with circuit.if_test((circuit.clbits[0], True)):
            circuit.append(custom, [0])
    elif placement == "definition":
        sub = QuantumCircuit(1, name="container")
        sub.append(custom, [0])
        circuit.append(sub.to_gate(), [0])
    elif placement == "base-op":
        circuit.append(AnnotatedOperation(custom, [InverseModifier()]), [0])
    else:
        controlled = ControlledGate(
            "container", 2, [], num_ctrl_qubits=1, base_gate=custom
        )
        circuit.append(controlled, [0, 1])

    assert not cache_safe_circuit(circuit)


def test_cache_transport_rejects_circuit_subclasses_and_mcmt_gate():
    from qiskit.circuit import Instruction
    from qiskit.circuit.library import MCMTGate, XGate

    from qbalance._qpy_cache_safety import cache_safe_circuit

    class CustomCircuit(QuantumCircuit):
        pass

    custom = CustomCircuit(1)
    custom.x(0)
    assert not cache_safe_circuit(custom)

    wrapper = Instruction("wrapped", 1, 0, [])
    wrapper.definition = custom
    parent = QuantumCircuit(1)
    parent.append(wrapper, [0])
    assert not cache_safe_circuit(parent)

    mcmt = MCMTGate(XGate(), 2, 3)
    parent = QuantumCircuit(mcmt.num_qubits)
    parent.append(mcmt, list(range(mcmt.num_qubits)))
    assert not cache_safe_circuit(parent)


@pytest.mark.parametrize(
    "kind", ["ticks", "physical", "symbolic", "labeled", "expression"]
)
def test_cache_transport_preserves_delays_behind_annotations(kind):
    from qiskit.circuit import (
        AnnotatedOperation,
        Delay,
        Duration,
        Instruction,
        InverseModifier,
        Parameter,
    )
    from qiskit.circuit.classical import expr

    from qbalance._qpy import dump_qpy, load_qpy
    from qbalance._qpy_cache_safety import cache_safe_circuit

    delay = Delay(5)
    if kind == "physical":
        delay = Delay(0.125, "ns")
    elif kind == "symbolic":
        delay = Delay(Parameter("duration"))
    elif kind == "labeled":
        delay.label = "keep this label"
    elif kind == "expression":
        delay = Delay(expr.lift(Duration.ns(12.5)))
    visible = QuantumCircuit(1, name="visible")
    visible.append(delay, [0])
    assert cache_safe_circuit(visible)

    raw = QuantumCircuit(1)
    raw.append(AnnotatedOperation(delay, [InverseModifier()]), [0])
    nested = QuantumCircuit(1)
    wrapper = Instruction("visible", 1, 0, list(visible.parameters))
    wrapper.definition = visible
    nested.append(AnnotatedOperation(wrapper, [InverseModifier()]), [0])

    for circuit in (raw, nested):
        assert cache_safe_circuit(circuit)
        assert cache_safe_circuit(circuit, for_storage=True)
        buffer = BytesIO()
        dump_qpy(qpy, circuit, buffer)
        buffer.seek(0)
        (loaded,) = load_qpy(qpy, buffer)
        assert loaded.parameters == circuit.parameters
        base = loaded.data[0].operation.base_op
        restored = base if circuit is raw else base.definition.data[0].operation
        assert type(restored) is Delay
        assert (restored.duration, restored.unit, restored.label) == (
            delay.duration,
            delay.unit,
            delay.label,
        )


def test_cache_transport_preserves_stretches_in_wrapped_delay_expressions():
    from qiskit.circuit import AnnotatedOperation, Delay, Duration, InverseModifier
    from qiskit.circuit.classical import expr

    from qbalance._qpy import dump_qpy, load_qpy
    from qbalance._qpy_cache_safety import cache_safe_circuit

    circuit = QuantumCircuit(1)
    stretch = circuit.add_stretch("interval")
    duration = expr.add(expr.add(stretch, Duration.ns(2)), stretch)
    circuit.append(AnnotatedOperation(Delay(duration), InverseModifier()), [0])

    assert cache_safe_circuit(circuit)
    assert cache_safe_circuit(circuit, for_storage=True)
    buffer = BytesIO()
    dump_qpy(qpy, circuit, buffer)
    buffer.seek(0)
    (loaded,) = load_qpy(qpy, buffer)

    (declared,) = loaded.iter_declared_stretches()
    restored = loaded.data[0].operation.base_op
    assert type(restored) is Delay
    assert restored.duration == duration
    assert tuple(expr.iter_identifiers(restored.duration)) == (declared, declared)
    assert declared == stretch


@pytest.mark.parametrize("control_state", [0, 1])
def test_cache_transport_preserves_delays_in_controlled_definitions(control_state):
    from qiskit.circuit import ControlledGate
    from qiskit.circuit.library import XGate

    from qbalance._qpy import dump_qpy, load_qpy
    from qbalance._qpy_cache_safety import cache_safe_circuit

    body = QuantumCircuit(2)
    body.delay(0.125, 1, "us")
    controlled = ControlledGate(
        "controlled-pause",
        2,
        [],
        num_ctrl_qubits=1,
        ctrl_state=control_state,
        definition=body,
        base_gate=XGate(),
    )
    circuit = QuantumCircuit(2)
    circuit.append(controlled, [0, 1])
    assert cache_safe_circuit(circuit)
    assert cache_safe_circuit(circuit, for_storage=True)
    buffer = BytesIO()
    dump_qpy(qpy, circuit, buffer)
    buffer.seek(0)
    (loaded,) = load_qpy(qpy, buffer)
    operation = loaded.data[0].operation
    assert operation.ctrl_state == control_state
    restored = operation._definition.data[0].operation
    assert (restored.duration, restored.unit) == (0.125, "us")


def _scheduled_delay_circuit():
    from qiskit.circuit import Parameter

    circuit = QuantumCircuit(2)
    circuit.delay(231, 0)
    circuit.x(0)
    circuit.rz(Parameter("angle"), 0)
    return transpile(
        circuit,
        GenericBackendV2(2, seed=0),
        optimization_level=0,
        scheduling_method="asap",
    )


@pytest.mark.parametrize("change", ["overlap", "past-the-end"])
def test_export_omits_provably_stale_external_delay_timing(circuit_round_trip, change):
    from qiskit.circuit import Delay

    external = _scheduled_delay_circuit()
    index = 0 if change == "overlap" else len(external.data) - 1
    delay = external.data[index]
    assert isinstance(delay.operation, Delay)
    external.data[index] = delay.replace(
        operation=Delay(delay.operation.duration + 2, delay.operation.unit)
    )

    restored = circuit_round_trip(external)

    assert restored.data == external.data
    assert getattr(restored, "op_start_times", None) is None


@pytest.mark.parametrize(
    ("gate_start", "expected_starts"),
    [pytest.param(124, None, id="overlap"), pytest.param(125, [0, 125], id="valid")],
)
def test_artifact_validates_timing_with_a_literal_duration(
    circuit_round_trip, gate_start, expected_starts
):
    from qiskit.circuit import Delay, Duration
    from qiskit.circuit.classical import expr

    circuit = QuantumCircuit(1)
    circuit.append(Delay(expr.lift(Duration.us(0.125))), [0])
    circuit.x(0)
    circuit._op_start_times = [0, gate_start]
    circuit._duration = 150
    circuit._unit = "ns"

    restored = circuit_round_trip(circuit)

    assert restored.data == circuit.data
    assert getattr(restored, "op_start_times", None) == expected_starts


@pytest.mark.parametrize(
    ("kind", "unit", "gate_start"),
    [
        pytest.param("si", "ns", 10, id="mixed-si-units"),
        pytest.param("ticks", "dt", 15, id="scaled-ticks"),
        pytest.param("rounded", "dt", 2, id="fractional-ticks"),
    ],
)
@pytest.mark.parametrize("overlaps", [True, False], ids=["overlap", "valid"])
def test_artifact_validates_timing_with_a_fixed_duration_expression(
    circuit_round_trip, kind, unit, gate_start, overlaps
):
    from qiskit.circuit import Delay, Duration
    from qiskit.circuit.classical import expr

    if kind == "si":
        duration = expr.add(Duration.ns(3), Duration.us(0.007))
    elif kind == "ticks":
        duration = expr.div(expr.mul(Duration.dt(10), 3.0), 2.0)
    else:
        duration = expr.mul(Duration.dt(3), 0.5)
    circuit = QuantumCircuit(1)
    circuit.append(Delay(duration), [0])
    circuit.x(0)
    starts = [0, gate_start - int(overlaps)]
    circuit._op_start_times = starts
    circuit._duration = 20
    circuit._unit = unit

    restored = circuit_round_trip(circuit)

    assert restored.data == circuit.data
    assert getattr(restored, "op_start_times", None) == (None if overlaps else starts)


@pytest.mark.parametrize("kind", ["stretch", "mixed-tick-and-si"])
def test_artifact_preserves_timing_when_a_duration_expression_is_unresolved(
    circuit_round_trip, kind
):
    from qiskit.circuit import Delay, Duration
    from qiskit.circuit.classical import expr

    circuit = QuantumCircuit(1)
    first_term = circuit.add_stretch("length") if kind == "stretch" else Duration.dt(10)
    circuit.append(Delay(expr.add(first_term, Duration.ns(10))), [0])
    circuit.x(0)
    circuit._op_start_times = [0, 1]
    circuit._duration = 20
    circuit._unit = "ns"

    restored = circuit_round_trip(circuit)

    assert restored.data == circuit.data
    assert restored.op_start_times == circuit.op_start_times


@pytest.mark.parametrize("expression", [False, True], ids=["literal", "expression"])
@pytest.mark.parametrize(
    ("gate_start", "gate_wire", "total", "valid"),
    [
        pytest.param(9, 0, 20, False, id="overlap"),
        pytest.param(10, 0, 20, True, id="valid"),
        pytest.param(9, 1, 9, False, id="past-the-end"),
        pytest.param(9, 1, 20, True, id="independent-wire"),
    ],
)
def test_artifact_validates_timed_boxes(
    circuit_round_trip, expression, gate_start, gate_wire, total, valid
):
    from qiskit.circuit import Duration
    from qiskit.circuit.classical import expr
    from qiskit.circuit.controlflow import BoxOp

    body = QuantumCircuit(1)
    body.h(0)
    if expression:
        box = BoxOp(
            body, duration=expr.add(Duration.ns(3), Duration.ns(7)), unit="expr"
        )
    else:
        box = BoxOp(body, duration=0.01, unit="us")
    circuit = QuantumCircuit(2)
    circuit.append(box, [0])
    circuit.x(gate_wire)
    starts = [0, gate_start]
    circuit._op_start_times = starts
    circuit._duration = total
    circuit._unit = "ns"

    restored = circuit_round_trip(circuit)

    assert restored.data == circuit.data
    assert getattr(restored, "op_start_times", None) == (starts if valid else None)


def test_artifact_drops_schedule_after_a_timed_box_duration_edit(circuit_round_trip):
    from qiskit.circuit.controlflow import BoxOp

    body = QuantumCircuit(1)
    body.h(0)
    circuit = QuantumCircuit(1)
    circuit.append(BoxOp(body, duration=10, unit="dt"), [0])
    circuit.x(0)
    circuit._op_start_times = [0, 10]
    circuit._duration = 20
    circuit._unit = "dt"
    restored = circuit_round_trip(circuit)
    assert restored.op_start_times == [0, 10]
    entry = restored.data[0]
    restored.data[0] = entry.replace(
        operation=BoxOp(entry.operation.body, duration=8, unit="dt")
    )

    replayed = circuit_round_trip(restored)

    assert replayed.data == restored.data
    assert getattr(replayed, "op_start_times", None) is None


@pytest.mark.parametrize(
    ("start", "length", "unit", "short_gap", "valid_gap"),
    [
        pytest.param(2**53, 1000, "ps", 0, 1, id="exact-si-conversion"),
        pytest.param(2**53, 0.125, "ns", 0, 1, id="sub-unit-delay"),
        pytest.param(2**53, 1.25, "ns", 1, 2, id="partial-overlap"),
        pytest.param(float(2**53), 2.125, "ns", 2, 4, id="integer-valued-float"),
        pytest.param(10**400, 0.125, "ns", 0, 1, id="beyond-float-range"),
        pytest.param(0, 0.001, "us", 0, 1, id="si-roundoff"),
    ],
)
@pytest.mark.parametrize("overlaps", [True, False], ids=["overlap", "valid"])
def test_artifact_validates_delays_at_integer_offsets(
    circuit_round_trip, start, length, unit, short_gap, valid_gap, overlaps
):
    circuit = QuantumCircuit(1)
    circuit.delay(length, 0, unit)
    circuit.x(0)
    starts = [start, start + (short_gap if overlaps else valid_gap)]
    circuit._op_start_times = starts
    circuit._duration = start + valid_gap
    circuit._unit = "ns"

    restored = circuit_round_trip(circuit)

    assert restored.data == circuit.data
    assert getattr(restored, "op_start_times", None) == (None if overlaps else starts)


def test_export_keeps_external_timing_when_delay_units_cannot_be_related():
    from qiskit.circuit import Delay

    from qbalance.utils import _circuit_schedule

    external = _scheduled_delay_circuit()
    assert external._unit == "dt"
    external.data[0] = external.data[0].replace(operation=Delay(10_000, "ns"))

    assert _circuit_schedule(external)["start_times"] == external.op_start_times


def test_export_keeps_external_float_timing_with_roundoff():
    from qbalance.utils import _circuit_schedule

    external = QuantumCircuit(1)
    external.delay(0.1, 0, "s")
    external.x(0)
    external._op_start_times = [0.2, 0.3]
    external._duration = 0.4
    external._unit = "s"

    assert _circuit_schedule(external)["start_times"] == external.op_start_times


@pytest.mark.parametrize(
    ("length", "gate_gap", "total_gap", "valid"),
    [
        pytest.param(1, 0.0, 1.0, False, id="same-start"),
        pytest.param(1, None, 0.0, False, id="same-end"),
        pytest.param(1, 2e-12, 1.0, True, id="later-gate"),
        pytest.param(0, 0.0, 0.0, True, id="zero-duration"),
    ],
)
def test_artifact_requires_time_to_advance_during_a_positive_delay(
    circuit_round_trip, length, gate_gap, total_gap, valid
):
    circuit = QuantumCircuit(1)
    circuit.delay(length, 0, "ps")
    start = 1800.125
    starts = [start]
    if gate_gap is not None:
        circuit.x(0)
        starts.append(start + gate_gap)
    circuit._op_start_times = starts
    circuit._duration = start + total_gap
    circuit._unit = "s"

    restored = circuit_round_trip(circuit)

    assert restored.data == circuit.data
    assert getattr(restored, "op_start_times", None) == (starts if valid else None)


@pytest.mark.parametrize(
    ("second_clbit", "starts", "write_latency", "valid"),
    [
        pytest.param(0, [10, 0], None, False, id="reversed-writes"),
        pytest.param(0, [0, 10], None, True, id="ordered-writes"),
        pytest.param(1, [10, 0], None, True, id="independent-writes"),
        pytest.param(0, [10, 2], 16, True, id="delayed-writes"),
    ],
)
def test_artifact_validates_measurement_write_order(
    circuit_round_trip, second_clbit, starts, write_latency, valid
):
    circuit = QuantumCircuit(2, 2)
    circuit.measure(0, 0)
    circuit.measure(1, second_clbit)
    circuit._op_start_times = starts
    circuit._duration = 20
    circuit._unit = "dt"
    if write_latency is not None:
        circuit._clbit_write_latency = write_latency

    restored = circuit_round_trip(circuit)

    assert restored.data == circuit.data
    assert getattr(restored, "op_start_times", None) == (starts if valid else None)
    if write_latency is not None:
        assert restored._clbit_write_latency == write_latency


@pytest.mark.parametrize("kind", ["condition", "selector"])
@pytest.mark.parametrize("edit_read_bit", [False, True], ids=["label", "read-bit"])
def test_artifact_tracks_classical_controls_used_by_a_schedule(
    circuit_round_trip, kind, edit_read_bit
):
    from qiskit.circuit import IfElseOp, SwitchCaseOp

    def controlled_operation(clbit, body, label=None):
        if kind == "condition":
            return IfElseOp((clbit, 1), body, label=label)
        return SwitchCaseOp(clbit, [(1, body)], label=label)

    circuit = QuantumCircuit(3, 2)
    circuit.measure(0, 0)
    circuit.measure(1, 1)
    body = QuantumCircuit(1, 2)
    body.x(0)
    circuit.append(controlled_operation(circuit.clbits[0], body), [2], circuit.clbits)
    starts = [0, 20, 10]
    circuit._op_start_times = starts
    circuit._duration = 40
    circuit._unit = "dt"
    restored = circuit_round_trip(circuit)
    assert restored.op_start_times == starts

    entry = restored.data[-1]
    replacement = controlled_operation(
        restored.clbits[int(edit_read_bit)], entry.operation.blocks[0], label="edited"
    )
    restored.data[-1] = entry.replace(operation=replacement)

    replayed = circuit_round_trip(restored)

    assert replayed.data == restored.data
    assert getattr(replayed, "op_start_times", None) == (
        None if edit_read_bit else starts
    )


@pytest.mark.parametrize("kind", ["loop-indices", "switch-label", "store-operand"])
@pytest.mark.parametrize("edit", [False, True], ids=["metadata-only", "timing-input"])
def test_artifact_tracks_control_flow_and_store_schedule_inputs(
    circuit_round_trip, kind, edit
):
    from qiskit.circuit import ForLoopOp, Store, SwitchCaseOp
    from qiskit.circuit.classical import expr

    def instruction(circuit, changed):
        if kind == "store-operand":
            return Store(
                expr.lift(circuit.clbits[0]), expr.lift(circuit.clbits[changed])
            )
        if kind == "loop-indices":
            body = QuantumCircuit(1, name="body")
            body.delay(4, 0)
            return ForLoopOp(range(3 if changed else 1), None, body)
        body = QuantumCircuit(1, 1, name="body")
        body.x(0)
        return SwitchCaseOp(circuit.clbits[0], [(int(changed), body)])

    circuit = QuantumCircuit(2, 2)
    operation = instruction(circuit, False)
    circuit.append(
        operation,
        circuit.qubits[: operation.num_qubits],
        circuit.clbits[: operation.num_clbits],
    )
    circuit.h(1)
    starts = [0, 2]
    circuit._op_start_times = starts
    circuit._duration = 8
    circuit._unit = "dt"
    restored = circuit_round_trip(circuit)
    assert restored.op_start_times == starts

    if edit:
        entry = restored.data[0]
        restored.data[0] = entry.replace(operation=instruction(restored, True))
    else:
        restored.metadata["description"] = "edited"

    replayed = circuit_round_trip(restored)

    assert replayed.data == restored.data
    assert replayed.metadata == restored.metadata
    assert getattr(replayed, "op_start_times", None) == (None if edit else starts)


def test_export_rejects_explicit_delay_overlap_in_compatible_si_units():
    from qbalance.utils import _circuit_schedule

    external = QuantumCircuit(1)
    external.delay(10, 0, "ns")
    external.x(0)
    external._op_start_times = [0.0, 0.005]
    external._duration = 1.0
    external._unit = "us"

    assert _circuit_schedule(external) is None


def test_export_drops_schedule_when_a_restored_delay_changes(circuit_round_trip):
    from qiskit.circuit import Delay

    original = circuit_round_trip(_scheduled_delay_circuit())
    edited = original.copy()
    delay = edited.data[0]
    assert delay.operation.name == "delay"
    assert edited.data[1].operation.name == "x"
    assert edited.op_start_times[1] == delay.operation.duration
    edited.data[0] = delay.replace(
        operation=Delay(delay.operation.duration + 2, delay.operation.unit)
    )

    restored = circuit_round_trip(edited)

    assert restored.data == edited.data
    assert getattr(restored, "op_start_times", None) is None
    assert circuit_round_trip(original).op_start_times == original.op_start_times

    rescheduled = transpile(
        edited,
        GenericBackendV2(2, seed=0),
        optimization_level=0,
        scheduling_method="asap",
    )
    assert rescheduled.op_start_times[1] == delay.operation.duration + 2
    assert circuit_round_trip(rescheduled).op_start_times == rescheduled.op_start_times


def test_export_drops_schedule_when_restored_operands_change(circuit_round_trip):
    restored = circuit_round_trip(_scheduled_delay_circuit())
    # The old schedule still pads the second qubit for the entire circuit.
    restored.data[1] = restored.data[1].replace(qubits=(restored.qubits[1],))

    exported = circuit_round_trip(restored)

    assert exported.data == restored.data
    assert getattr(exported, "op_start_times", None) is None


def test_export_keeps_timing_after_name_metadata_and_parameter_binding(
    circuit_round_trip,
):
    original = circuit_round_trip(_scheduled_delay_circuit())
    edited = original.assign_parameters([0.5])
    edited.name = "bound"
    edited.metadata = {"note": "bound angle"}

    restored = circuit_round_trip(edited)

    assert restored.data == edited.data
    assert restored.name == edited.name
    assert restored.metadata == edited.metadata
    assert restored.op_start_times == original.op_start_times


@pytest.mark.parametrize("reload_before_edit", [False, True])
def test_export_drops_timing_after_changing_a_native_gate_parameter(
    circuit_round_trip, reload_before_edit
):
    from math import pi

    from qiskit.circuit import Delay, Measure, Parameter
    from qiskit.circuit.library import RXGate
    from qiskit.transpiler import InstructionProperties, Target

    from qbalance.strategies import StrategySpec
    from qbalance.transpile import compile_one
    from tests.test_transpile_backend_regressions import _AlapScheduledBackend

    target = Target(num_qubits=1, dt=1e-9, pulse_alignment=16, acquire_alignment=32)
    pulse = InstructionProperties(duration=16e-9)
    long_pulse = InstructionProperties(duration=48e-9)
    target.add_instruction(RXGate(pi / 2), {(0,): pulse}, name="rx_half")
    target.add_instruction(RXGate(pi), {(0,): long_pulse}, name="rx_full")
    target.add_instruction(Delay(Parameter("duration")), {(0,): None})
    target.add_instruction(Measure(), {(0,): pulse})
    circuit = QuantumCircuit(1, 1)
    circuit.rx(pi / 2, 0)
    circuit.measure(0, 0)
    compiled, _ = compile_one(
        circuit,
        _AlapScheduledBackend(target),
        StrategySpec(optimization_level=0, layout_method="trivial"),
    )
    assert compiled.op_start_times == [0, 16, 32]
    edited = circuit_round_trip(compiled) if reload_before_edit else compiled.copy()
    edited.data[0] = edited.data[0].replace(operation=RXGate(pi))

    restored = circuit_round_trip(edited)

    assert restored.data == edited.data
    assert getattr(restored, "op_start_times", None) is None


def test_export_drops_restored_timing_after_changing_a_named_alias_parameter(
    circuit_round_trip,
):
    from math import pi

    from qiskit.circuit import Measure
    from qiskit.circuit.library import RXGate
    from qiskit.transpiler import InstructionProperties, Target

    from qbalance.transpile._target_operations import make_target_alias_gate
    from qbalance.transpile.suppression import build_timing_pass_manager
    from qbalance.utils import _remember_circuit_schedule

    target = Target(num_qubits=1, dt=1e-9)
    native = RXGate(pi / 2, label="readout")
    target.add_instruction(
        native, {(0,): InstructionProperties(duration=16e-9)}, name="rx_half"
    )
    target.add_instruction(Measure(), {(0,): InstructionProperties(duration=32e-9)})
    circuit = QuantumCircuit(1, 1)
    circuit.append(make_target_alias_gate("rx_half", native), [0])
    circuit.measure(0, 0)
    scheduled = build_timing_pass_manager(target).run(circuit)
    _remember_circuit_schedule(scheduled, target=target)

    restored = circuit_round_trip(scheduled)
    assert restored.op_start_times == [0, 16]
    assert restored.data[0].operation.name == "rx_half"
    assert restored.data[0].operation.label == native.label
    edited = restored.copy()
    edited.data[0] = edited.data[0].replace(
        operation=make_target_alias_gate("rx_half", RXGate(pi, label=native.label))
    )

    exported = circuit_round_trip(edited)

    assert exported.data == edited.data
    assert getattr(exported, "op_start_times", None) is None
    assert circuit_round_trip(restored).op_start_times == restored.op_start_times


@pytest.mark.parametrize("edited_wire", [0, 1], ids=["calibrated-wire", "other-wire"])
def test_artifact_schedule_tracks_provider_parameter_rows(
    circuit_round_trip, edited_wire, monkeypatch
):
    from qiskit.circuit import Delay, Measure, Parameter
    from qiskit.circuit.library import RXGate
    from qiskit.transpiler import InstructionDurations, InstructionProperties, Target

    from qbalance.strategies import StrategySpec
    from qbalance.transpile import compile_one
    from tests.test_transpile_backend_regressions import (
        _AlapScheduledBackend,
        _install_backend_duration_scheduler,
    )

    durations = InstructionDurations(
        [
            ("rx", (0,), 4, "dt"),
            ("rx", (1,), 4, "dt"),
            ("rx", (0,), 8, (0.5,), "dt"),
            ("measure", (0,), 32, "dt"),
            ("measure", (1,), 32, "dt"),
        ],
        dt=1e-9,
    )

    class ProviderBackend(_AlapScheduledBackend):
        @property
        def instruction_durations(self):
            return durations

    target = Target(num_qubits=2, dt=1e-9)
    target.add_instruction(
        RXGate(Parameter("angle")),
        {(wire,): InstructionProperties(duration=4e-9) for wire in range(2)},
    )
    target.add_instruction(Delay(Parameter("duration")), {(0,): None, (1,): None})
    target.add_instruction(
        Measure(), {(wire,): InstructionProperties(duration=32e-9) for wire in range(2)}
    )
    circuit = QuantumCircuit(2, 2)
    circuit.rx(1.0, 0)
    circuit.rx(1.0, 1)
    circuit.measure([0, 1], [0, 1])
    _install_backend_duration_scheduler(monkeypatch, use_override=True)
    compiled, _ = compile_one(
        circuit,
        ProviderBackend(target),
        StrategySpec(optimization_level=0, layout_method="trivial"),
    )
    restored = circuit_round_trip(compiled)
    starts = compiled.op_start_times
    assert starts is not None and restored.op_start_times == starts
    edited = restored.copy()
    for index, entry in enumerate(edited.data):
        if isinstance(entry.operation, RXGate) and entry.qubits == (
            edited.qubits[edited_wire],
        ):
            edited.data[index] = entry.replace(operation=RXGate(0.5))
            break
    else:
        pytest.fail("expected an RX gate on the edited wire")

    exported = circuit_round_trip(edited)

    assert exported.data == edited.data
    assert getattr(exported, "op_start_times", None) == (
        None if edited_wire == 0 else starts
    )


def test_loaded_dataset_validates_parameter_sensitive_schedule_slots(tmp_path):
    source = save_dataset(tmp_path / "dataset", [_scheduled_delay_circuit()])
    index = source.root / "qbalance_dataset.json"
    payload = json.loads(index.read_bytes())
    payload["records"][0]["schedule"]["parameter_slots"] = [[100, 0]]
    index.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid circuit schedule parameter slot"):
        load_dataset(source.root).load_circuits()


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


def test_unscheduled_artifact_checks_the_same_snapshot_it_deserializes(
    tmp_path, monkeypatch
):
    original = QuantumCircuit(1, name="example")
    original.x(0)
    replacement = QuantumCircuit(1, name="example")
    replacement.h(0)
    dataset = save_dataset(tmp_path / "dataset", [original])
    artifact = dataset.root / dataset.records[0].artifact
    original_load = qpy.load

    def rewrite_before_deserializing(stream):
        with artifact.open("wb") as output:
            qpy.dump(replacement, output)
        return original_load(stream)

    monkeypatch.setattr(qpy, "load", rewrite_before_deserializing)

    assert load_dataset(dataset.root).load_circuits() == [original]
    with pytest.raises(
        ValueError, match="example.*QPY file does not match its dataset digest"
    ):
        load_dataset(dataset.root).load_circuits()


@pytest.mark.parametrize("archive", [False, True], ids=["directory", "zip"])
def test_workload_preserves_output_when_unscheduled_source_artifact_changes(
    tmp_path, archive
):
    from qbalance.strategies import Strategy, StrategySpec
    from qbalance.workflow.workload import BalancedWorkload, load_balanced_workload

    original = QuantumCircuit(2, name="example")
    original.x(0)
    replacement = QuantumCircuit(2, name="example")
    replacement.cx(0, 1)
    dataset = save_dataset(tmp_path / "dataset", [original])
    balanced = BalancedWorkload(
        dataset,
        "fake:generic:2",
        {"example": Strategy(StrategySpec(), {"two_qubit_ops": 0})},
    )
    output = tmp_path / ("output.zip" if archive else "output")
    publish = balanced.to_download if archive else balanced.save
    publish(output)
    old_zip = output.read_bytes() if archive else None
    with (dataset.root / dataset.records[0].artifact).open("wb") as stream:
        qpy.dump(replacement, stream)

    with pytest.raises(
        ValueError, match="example.*QPY file does not match its dataset digest"
    ):
        publish(output, overwrite=True)

    if archive:
        assert output.read_bytes() == old_zip
    else:
        assert load_balanced_workload(output).dataset.load_circuits() == [original]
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


def test_legacy_unscheduled_qpy_without_artifact_digest_remains_loadable(tmp_path):
    circuit = QuantumCircuit(1, name="legacy")
    circuit.h(0)
    root = tmp_path / "dataset"
    root.mkdir()
    (root / "qbalance_dataset.json").write_text(
        '{"version":1,"records":[{"name":"legacy","artifact":"legacy.qpy","format":"qpy"}]}',
        encoding="utf-8",
    )
    with (root / "legacy.qpy").open("wb") as stream:
        qpy.dump(circuit, stream)

    assert load_dataset(root).load_circuits() == [circuit]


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


@pytest.mark.parametrize("version", [3, "2", True])
def test_dataset_rejects_index_versions_that_could_discard_schedule(tmp_path, version):
    from qbalance.dataset import DATASET_INDEX

    dataset = save_dataset(tmp_path / "dataset", [_scheduled_bell()])
    index_path = dataset.root / DATASET_INDEX
    index = json.loads(index_path.read_bytes())
    assert index["version"] == 2
    assert index["records"][0]["schedule"]["qpy_sha256"]
    index["version"] = version
    index_path.write_text(json.dumps(index), encoding="utf-8")

    with pytest.raises(ValueError, match="Dataset index has an unsupported version"):
        load_dataset(dataset.root)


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


def test_cache_round_trips_mixed_json_metadata_keys(tmp_path):
    entry = get_entry("mixed-json-keys", tmp_path)
    circuit = QuantumCircuit(1, 1, name="mixed")
    circuit.measure(0, 0)
    metadata = {
        "annotations": {2: "physical wire", "summary": "connected", None: "unknown"},
        "measurement_flip_map": {0: 1},
    }

    save_compiled(entry, circuit, metadata)

    loaded, restored = load_compiled(entry)
    assert loaded == circuit
    assert restored == {
        "annotations": {
            "2": "physical wire",
            "summary": "connected",
            "null": "unknown",
        },
        "measurement_flip_map": {0: 1},
    }


@pytest.mark.parametrize(
    "annotations",
    [
        {"\ud83d\ude00": "surrogate pair", "\U0001f600": "scalar"},
        {1: "numeric key", "1": "string key"},
        {None: "null key", "null": "string key"},
    ],
    ids=["unicode", "integer", "null"],
)
def test_cache_preserves_previous_entry_when_metadata_keys_alias_in_json(
    tmp_path, annotations
):
    entry = get_entry("distinct-json-keys", tmp_path)
    original = QuantumCircuit(1, name="original")
    save_compiled(entry, original, {"depth": 1})

    with pytest.raises(ValueError, match="Duplicate key.*cache metadata"):
        save_compiled(
            entry, QuantumCircuit(2, name="replacement"), {"annotations": annotations}
        )

    circuit, metrics = load_compiled(entry)
    assert circuit == original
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


@pytest.mark.parametrize("direct", [False, True], ids=["factory", "direct"])
def test_relative_cache_entry_retains_its_directory(tmp_path, monkeypatch, direct):
    from qbalance.cache import CacheEntry, cache_dir

    def make_entry():
        root = Path("relative-cache")
        if direct:
            return CacheEntry("shared-key", root)
        return get_entry("shared-key", root)

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(tmp_path)
    entry = make_entry()
    original = QuantumCircuit(1, name="original")
    other = QuantumCircuit(3, name="independent")
    replacement = QuantumCircuit(2, name="replacement")
    save_compiled(entry, original, {"source": "original"})

    monkeypatch.chdir(elsewhere)
    independent = make_entry()
    save_compiled(independent, other, {"source": "independent"})

    assert load_compiled(entry) == (original, {"source": "original"})
    save_compiled(entry, replacement, {"source": "replacement"})
    assert load_compiled(entry) == (replacement, {"source": "replacement"})
    assert load_compiled(independent) == (other, {"source": "independent"})
    assert entry.dir.is_absolute()
    assert cache_dir(Path("relative-cache")).is_absolute()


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


def test_cache_accepts_uppercase_hex_digest(tmp_path):
    entry = get_entry("uppercase-digest", tmp_path)
    circuit = QuantumCircuit(1, name="cached")
    circuit.x(0)
    metrics = {"depth": 1}
    save_compiled(entry, circuit, metrics)
    meta_path = entry.dir / "meta.json"
    metadata = json.loads(meta_path.read_bytes())
    digest = metadata[0]
    metadata[0] = digest.upper()
    meta_path.write_text(json.dumps(metadata), encoding="utf-8")

    assert load_compiled(entry) == (circuit, metrics)


@pytest.mark.parametrize("changed", ["metrics", "schedule"])
def test_cache_rejects_changed_sidecar_with_intact_qpy(tmp_path, changed):
    entry = get_entry("changed-sidecar", tmp_path)
    circuit = QuantumCircuit(1, name="sample")
    circuit.delay(10, 0)
    circuit.x(0)
    circuit._op_start_times = [0, 10]
    circuit._duration = 20
    circuit._unit = "dt"
    save_compiled(entry, circuit, {"depth": 1})
    metadata = entry.dir / "meta.json"
    payload = json.loads(metadata.read_bytes())
    if changed == "metrics":
        payload[1]["depth"] = 2
    else:
        payload[2][0]["duration"] = 24
    metadata.write_text(json.dumps(payload), encoding="utf-8")

    assert load_compiled(entry) is None


@pytest.mark.parametrize("encoding", ["utf-8-sig", "utf-16", "utf-32"])
@pytest.mark.parametrize("stored_format", ["both-digests", "circuit-digest", "legacy"])
def test_cache_loads_bom_tagged_metadata(tmp_path, encoding, stored_format):
    entry = get_entry("encoded-metadata", tmp_path)
    circuit = QuantumCircuit(1, name="sample")
    circuit.delay(10, 0)
    circuit.x(0)
    circuit._op_start_times = [0, 10]
    circuit._duration = 20
    circuit._unit = "dt"
    metrics = {"description": "échantillon"}
    save_compiled(entry, circuit, metrics)

    path = entry.dir / "meta.json"
    stored = json.loads(path.read_bytes())
    if stored_format == "circuit-digest":
        stored[0] = stored[0].partition(":")[0]
    payload = stored[1] if stored_format == "legacy" else stored
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding=encoding)

    restored, restored_metrics = load_compiled(entry)

    assert restored == circuit
    assert restored_metrics == metrics
    assert getattr(restored, "op_start_times", None) == (
        None if stored_format == "legacy" else circuit.op_start_times
    )


def test_cache_read_during_first_update_of_legacy_metadata(tmp_path, monkeypatch):
    from pathlib import Path

    from qbalance import cache

    entry = get_entry("keyA", tmp_path)
    entry.dir.mkdir(parents=True)
    metadata = entry.dir / "meta.json"
    metadata.write_text('{"source": "legacy"}', encoding="utf-8")
    with (entry.dir / "compiled.qpy").open("wb") as stream:
        qpy.dump(QuantumCircuit(1, name="legacy"), stream)

    original_read = Path.read_bytes
    original_write = cache.atomic_write_bytes
    between_writes = []

    def observe_publication(path, payload):
        original_write(path, payload)
        if not between_writes:
            between_writes.append(load_compiled(entry))

    def finish_update_after_reading_metadata(path, *args, **kwargs):
        data = original_read(path, *args, **kwargs)
        if path == metadata:
            monkeypatch.setattr(Path, "read_bytes", original_read)
            save_compiled(entry, QuantumCircuit(2, name="new"), {"source": "new"})
        return data

    monkeypatch.setattr(cache, "atomic_write_bytes", observe_publication)
    monkeypatch.setattr(Path, "read_bytes", finish_update_after_reading_metadata)
    circuit, metrics = load_compiled(entry)
    assert circuit.name == metrics["source"] == "legacy"
    assert between_writes == [None]
    circuit, metrics = load_compiled(entry)
    assert circuit.name == metrics["source"] == "new"


def _save_cache_instance(entry, value, ready, finish):
    from qbalance import cache

    original_write = cache.atomic_write_bytes
    original_dump = cache.dump_qpy

    def wait_after_metadata(path, payload):
        original_write(path, payload)
        if path.name == "meta.json":
            ready.set()
            if not finish.wait(timeout=WORKER_RELEASE_TIMEOUT):
                raise TimeoutError("test did not release the cache publication")

    def signal_serialization(qpy, circuit, handle):
        original_dump(qpy, circuit, handle)
        ready.set()

    if finish is not None:
        cache.atomic_write_bytes = wait_after_metadata
    else:
        cache.dump_qpy = signal_serialization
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
        assert first_metadata_published.wait(timeout=WORKER_TIMEOUT)
        second.start()
        assert second_serialized.wait(timeout=WORKER_TIMEOUT)
        second.join(timeout=1)
        assert second.is_alive(), "the second entry published while the first was open"
        finish_first.set()
        for process in (first, second):
            join_worker(process)
    finally:
        finish_first.set()
        for process in (first, second):
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)

    circuit, metrics = load_compiled(entry)
    assert circuit.name == metrics["source"] == "second"


def _repair_builtin_dataset(data_dir, checked, repairing, finish):
    from qbalance import builtin_data, load_data

    original_check = builtin_data._is_materialized
    original_save = builtin_data.save_dataset
    builtin_data.user_data_dir = lambda app: str(data_dir)

    def signal_checked(root, name):
        materialized = original_check(root, name)
        if checked is not None:
            checked.set()
        return materialized

    def signal_repair(root, circuits, overwrite=False):
        if overwrite:
            repairing.set()
            if finish is not None and not finish.wait(timeout=WORKER_RELEASE_TIMEOUT):
                raise TimeoutError("test did not release the built-in dataset repair")
        return original_save(root, circuits, overwrite=overwrite)

    builtin_data._is_materialized = signal_checked
    builtin_data.save_dataset = signal_repair
    assert [circuit.name for circuit in load_data("tiny").load_circuits()] == [
        "bell",
        "ghz3",
        "qft4",
    ]


def test_concurrent_processes_repair_a_builtin_dataset_once(tmp_path):
    root = tmp_path / "datasets" / "tiny"
    root.mkdir(parents=True)
    (root / "qbalance_dataset.json").write_text('{"records": []}', encoding="utf-8")
    context = multiprocessing.get_context("spawn")
    first_repairing, second_checked = context.Event(), context.Event()
    second_repairing, finish_first = context.Event(), context.Event()
    first = context.Process(
        target=_repair_builtin_dataset,
        args=(tmp_path, None, first_repairing, finish_first),
    )
    second = context.Process(
        target=_repair_builtin_dataset,
        args=(tmp_path, second_checked, second_repairing, None),
    )
    first.start()
    try:
        assert first_repairing.wait(timeout=WORKER_TIMEOUT)
        second.start()
        assert second_checked.wait(timeout=WORKER_TIMEOUT)
        assert not second_repairing.wait(timeout=1)
        finish_first.set()
        for process in (first, second):
            join_worker(process)
    finally:
        finish_first.set()
        for process in (first, second):
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)

    assert not second_repairing.is_set()
    assert list(root.parent.iterdir()) == [root]


def _replace_dataset_and_pause_after_backup(destination, backed_up, proceed):
    from qbalance import utils

    original_replace = utils._replace_with_retry

    def pause_after_backup(source, target):
        original_replace(source, target)
        if source == destination:
            backed_up.set()
            if not proceed.wait(timeout=WORKER_RELEASE_TIMEOUT):
                raise TimeoutError("test did not release the dataset publication")

    utils._try_posix_rename_exchange = lambda source, target: False
    utils._replace_with_retry = pause_after_backup
    save_dataset(destination, [QuantumCircuit(1, name="replacement")], overwrite=True)


def _try_to_save_dataset_without_overwriting(destination, staged):
    from qbalance import dataset

    original_write = dataset.dump_json

    def finish_staging(path, data):
        original_write(path, data)
        staged.set()

    dataset.dump_json = finish_staging
    try:
        save_dataset(destination, [QuantumCircuit(1, name="no-overwrite")])
    except FileExistsError:
        return
    raise AssertionError("a save without overwrite replaced an existing dataset")


@pytest.mark.parametrize("parent_mode", ["readable", "linked", "write-search"])
def test_concurrent_dataset_create_cannot_bypass_an_existing_output(
    tmp_path, parent_mode
):
    parent = tmp_path / "parent"
    parent.mkdir()
    destination = parent / "dataset"
    other_destination = destination
    if parent_mode == "linked":
        link = tmp_path / "linked-parent"
        try:
            link.symlink_to(parent, target_is_directory=True)
        except OSError:
            pytest.skip("creating directory symlinks is unavailable")
        other_destination = link / destination.name
        try:
            other_destination = Path(os.path.relpath(other_destination))
        except ValueError:
            # Relative paths cannot span drives on Windows.
            pass
    if parent_mode == "write-search" and os.name != "posix":
        pytest.skip("requires POSIX directory permissions")
    save_dataset(destination, [QuantumCircuit(1, name="original")])
    context = multiprocessing.get_context("spawn")
    backed_up = context.Event()
    first_can_publish = context.Event()
    second_staged = context.Event()
    first = context.Process(
        target=_replace_dataset_and_pause_after_backup,
        args=(destination, backed_up, first_can_publish),
    )
    second = context.Process(
        target=_try_to_save_dataset_without_overwriting,
        args=(other_destination, second_staged),
    )
    if parent_mode == "write-search":
        parent.chmod(0o300)
    first.start()
    try:
        assert backed_up.wait(timeout=WORKER_TIMEOUT)
        second.start()
        assert second_staged.wait(timeout=WORKER_TIMEOUT)
        second.join(timeout=1)
        assert second.is_alive(), "the second writer bypassed the first publication"
        first_can_publish.set()
        for process in (first, second):
            join_worker(process)
    finally:
        first_can_publish.set()
        for process in (first, second):
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
        if parent_mode == "write-search":
            parent.chmod(0o700)

    assert load_dataset(destination).names() == ["replacement"]
    assert list(parent.iterdir()) == [destination]


@pytest.mark.parametrize("destination_uses_report_lock_name", [False, True])
def test_dataset_swap_keeps_the_report_lock_name_available(
    tmp_path, destination_uses_report_lock_name
):
    from qbalance.utils import _DIRECTORY_LOCK_NAME

    report_lock_name = tmp_path / _DIRECTORY_LOCK_NAME
    if destination_uses_report_lock_name:
        destination = report_lock_name
    else:
        report_lock_name.mkdir()
        destination = tmp_path / "dataset"

    save_dataset(destination, [QuantumCircuit(1, name="old")])
    save_dataset(destination, [QuantumCircuit(1, name="replacement")], overwrite=True)

    assert load_dataset(destination).names() == ["replacement"]
    assert report_lock_name.is_dir()


@pytest.fixture
def native_directory_exchange(tmp_path):
    from qbalance.utils import _try_posix_rename_exchange

    first = tmp_path / "probe-first"
    second = tmp_path / "probe-second"
    first.mkdir()
    second.mkdir()
    (first / "one").touch()
    (second / "two").touch()
    if not _try_posix_rename_exchange(first, second):
        pytest.skip("atomic directory exchange is unavailable on this filesystem")
    assert (first / "two").is_file()
    assert (second / "one").is_file()
    (first / "two").unlink()
    (second / "one").unlink()
    first.rmdir()
    second.rmdir()
    return _try_posix_rename_exchange


def test_dataset_overwrite_exchanges_complete_directories(
    tmp_path, monkeypatch, native_directory_exchange
):
    from qbalance import utils

    destination = tmp_path / "dataset"
    previous = QuantumCircuit(1, name="previous")
    previous.x(0)
    replacement = QuantumCircuit(1, name="replacement")
    replacement.h(0)
    save_dataset(destination, [previous])
    destination.chmod(0o500)
    parked = []

    def read_circuit(path, expected):
        dataset = load_dataset(path)
        assert dataset.names() == [expected.name]
        assert dataset.load_circuits() == [expected]

    def observe_exchange(staging, target):
        assert target == destination
        read_circuit(target, previous)
        read_circuit(staging, replacement)
        assert native_directory_exchange(staging, target)
        read_circuit(target, replacement)
        read_circuit(staging, previous)
        parked.append(staging)
        return True

    monkeypatch.setattr(utils, "_try_posix_rename_exchange", observe_exchange)
    result = save_dataset(destination, [replacement], overwrite=True)

    assert result.names() == [replacement.name]
    read_circuit(destination, replacement)
    (old_generation,) = parked
    assert not old_generation.exists()
    assert list(tmp_path.iterdir()) == [destination]


@pytest.mark.parametrize("rollback_fails", [False, True])
def test_directory_exchange_preserves_a_file_inserted_at_commit(
    tmp_path, monkeypatch, native_directory_exchange, rollback_fails
):
    from qbalance import utils

    target = tmp_path / "directory"
    target.mkdir()
    (target / "old").write_text("original", encoding="utf-8")
    moved_by_external_writer = tmp_path / "externally-moved"
    exchanges = []

    def publish_external_file_before_exchange(staging, destination):
        exchanges.append((staging, destination))
        if len(exchanges) == 1:
            target.rename(moved_by_external_writer)
            target.write_text("external file", encoding="utf-8")
        elif rollback_fails:
            raise OSError(errno.EIO, "exchange rollback failed")
        return native_directory_exchange(staging, destination)

    monkeypatch.setattr(
        utils, "_try_posix_rename_exchange", publish_external_file_before_exchange
    )
    expected_error = OSError if rollback_fails else NotADirectoryError
    with pytest.raises(expected_error) as error:
        with utils.replacing_directory(target, require_directory=True) as staging:
            (staging / "new").write_text("new data", encoding="utf-8")

    assert (moved_by_external_writer / "old").read_text(encoding="utf-8") == "original"
    assert len(exchanges) == 2
    if rollback_fails:
        assert staging.read_text(encoding="utf-8") == "external file"
        details = [str(error.value), *getattr(error.value, "__notes__", ())]
        assert any(str(staging) in line for line in details)
        assert any("exchange rollback failed" in line for line in details)
    else:
        assert target.read_text(encoding="utf-8") == "external file"
        assert not staging.exists()


@pytest.mark.skipif(os.name != "posix", reason="exercises the POSIX exclusive rename")
def test_no_overwrite_dataset_preserves_an_empty_directory_created_at_commit(
    tmp_path, monkeypatch
):
    from qbalance import utils

    probe = tmp_path / "probe"
    probe.mkdir()
    renamed_probe = tmp_path / "renamed-probe"
    if not utils._try_posix_rename_noreplace(probe, renamed_probe):
        pytest.skip("exclusive rename is unavailable on this filesystem")
    renamed_probe.rmdir()
    destination = tmp_path / "dataset"
    real_rename = utils._try_posix_rename_noreplace
    real_replace = utils._replace_with_retry

    def create_external_directory_then_publish(publish):
        def stage(source, target):
            if target == destination:
                target.mkdir(exist_ok=True)
            return publish(source, target)

        return stage

    monkeypatch.setattr(
        utils,
        "_try_posix_rename_noreplace",
        create_external_directory_then_publish(real_rename),
    )
    monkeypatch.setattr(
        utils,
        "_replace_with_retry",
        create_external_directory_then_publish(real_replace),
    )

    with pytest.raises(FileExistsError, match="exists"):
        save_dataset(destination, [QuantumCircuit(1, name="candidate")])

    assert list(destination.iterdir()) == []
    assert list(tmp_path.iterdir()) == [destination]


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX directory permissions")
@pytest.mark.parametrize("writer", ["report", "report-cli", "cache"])
def test_artifact_publication_needs_write_and_search_but_not_list_access(
    tmp_path, writer
):
    from qbalance.cache import CacheEntry
    from qbalance.reports.common import write_report_pair

    matrix = tmp_path / "matrix.json"
    matrix.write_text('{"results": []}', encoding="utf-8")
    output = tmp_path / "output"
    output.mkdir()
    output.chmod(0o300)
    try:
        if os.access(output, os.R_OK):
            pytest.skip("this process is allowed to read a write-and-search directory")
        if writer == "report":
            write_report_pair(matrix, output, "Markdown report", "HTML report")
        elif writer == "report-cli":
            from typer.testing import CliRunner

            from qbalance import cli

            result = CliRunner().invoke(
                cli.app, ["report", str(matrix), "-o", str(output)]
            )
            assert result.exit_code == 0, result.output
        else:
            save_compiled(CacheEntry("example", output), QuantumCircuit(1), {})
    finally:
        output.chmod(0o700)

    expected = {
        "report": {"report.md", "report.html"},
        "report-cli": {"report.md"},
        "cache": {"meta.json", "compiled.qpy"},
    }[writer]
    assert {path.name for path in output.iterdir()} == expected


def _hold_publication_lock(directory, locked, release, mask=None, attempting=None):
    from qbalance.utils import _directory_write_lock

    if mask is not None:
        os.umask(mask)
    if attempting is not None:
        attempting.set()
    with _directory_write_lock(directory):
        locked.set()
        if not release.wait(timeout=WORKER_RELEASE_TIMEOUT):
            raise TimeoutError("publication lock was not released")


def _hold_legacy_publication_lock(directory, locked, release):
    from fcntl import LOCK_EX, flock

    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        flock(fd, LOCK_EX)
        locked.set()
        if not release.wait(timeout=WORKER_RELEASE_TIMEOUT):
            raise TimeoutError("legacy publication lock was not released")
    finally:
        os.close(fd)


@pytest.mark.skipif(os.name != "posix", reason="requires the POSIX publication lock")
@pytest.mark.parametrize("first_lock", ["legacy", "restrictive-umask"])
def test_active_publication_lock_still_blocks_a_second_writer(tmp_path, first_lock):
    context = multiprocessing.get_context("spawn")
    first_locked = context.Event()
    first_release = context.Event()
    second_attempt = context.Event()
    second_locked = context.Event()
    second_release = context.Event()
    second_release.set()
    if first_lock == "legacy":
        first = context.Process(
            target=_hold_legacy_publication_lock,
            args=(tmp_path, first_locked, first_release),
        )
    else:
        first = context.Process(
            target=_hold_publication_lock,
            args=(tmp_path, first_locked, first_release, 0o600),
        )
    second = context.Process(
        target=_hold_publication_lock,
        args=(tmp_path, second_locked, second_release, None, second_attempt),
    )
    first.start()
    try:
        assert first_locked.wait(timeout=WORKER_TIMEOUT)
        second.start()
        assert second_attempt.wait(timeout=WORKER_TIMEOUT)
        second.join(timeout=1)
        assert second.is_alive()
        assert not second_locked.is_set()
        first_release.set()
        for process in (first, second):
            join_worker(process)
        assert second_locked.is_set()
    finally:
        first_release.set()
        for process in (first, second):
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX permission modes")
def test_paired_report_stages_under_a_restrictive_umask(tmp_path):
    import stat

    from qbalance.reports.common import write_report_pair

    matrix = tmp_path / "matrix.json"
    matrix.write_text('{"results": []}', encoding="utf-8")
    old_umask = os.umask(0o600)
    try:
        reports = write_report_pair(matrix, tmp_path, "Markdown report", "HTML report")
    finally:
        os.umask(old_umask)

    assert {path.name for path in tmp_path.iterdir()} == {
        "matrix.json",
        "report.md",
        "report.html",
    }
    assert all(stat.S_IMODE(path.stat().st_mode) == 0o066 for path in reports)


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX permission modes")
def test_dataset_stages_and_overwrites_under_a_restrictive_umask(tmp_path):
    import stat

    output = tmp_path / "dataset"
    old_umask = os.umask(0o600)
    try:
        save_dataset(output, [QuantumCircuit(1, name="original")])
        new = save_dataset(
            output, [QuantumCircuit(1, name="replacement")], overwrite=True
        )
    finally:
        os.umask(old_umask)

    assert new.names() == ["replacement"]
    assert stat.S_IMODE(output.stat().st_mode) == 0o177
    assert list(tmp_path.iterdir()) == [output]
    output.chmod(0o700)
    assert all(stat.S_IMODE(path.stat().st_mode) == 0o066 for path in output.iterdir())


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX permission modes")
def test_dataset_cleans_restricted_staging_when_publication_fails(
    tmp_path, monkeypatch
):
    from qbalance import utils

    output = tmp_path / "dataset"
    original_replace = utils._replace_with_retry

    def fail_final_rename(source, destination):
        if destination == output:
            raise OSError(errno.EIO, "dataset rename failed")
        original_replace(source, destination)

    monkeypatch.setattr(utils, "_replace_with_retry", fail_final_rename)
    old_umask = os.umask(0o600)
    try:
        with pytest.raises(OSError, match="dataset rename failed"):
            save_dataset(output, [QuantumCircuit(1)], overwrite=True)
    finally:
        os.umask(old_umask)

    assert list(tmp_path.iterdir()) == []


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX permission modes")
def test_failed_staging_cleanup_restores_surviving_child_modes(tmp_path, monkeypatch):
    import stat

    from qbalance import utils

    observed = []

    def leave_staging(path, *, ignore_errors):
        assert ignore_errors
        observed.append(stat.S_IMODE((path / "child").stat().st_mode))

    monkeypatch.setattr(utils.shutil, "rmtree", leave_staging)
    with pytest.raises(ValueError, match="abandon staging"):
        with utils.replacing_directory(tmp_path / "dataset") as staging:
            child = staging / "child"
            child.mkdir()
            child.chmod(0o000)
            raise ValueError("abandon staging")

    try:
        assert observed == [0o700]
        assert stat.S_IMODE(child.stat().st_mode) == 0o000
    finally:
        child.chmod(0o700)


@pytest.mark.skipif(os.name != "posix", reason="requires the POSIX publication lock")
def test_next_writer_retires_lock_left_by_a_terminated_process(tmp_path):
    from qbalance.reports.common import write_report_pair
    from qbalance.utils import _DIRECTORY_LOCK_NAME

    matrix = tmp_path / "matrix.json"
    matrix.write_text('{"results": []}', encoding="utf-8")
    context = multiprocessing.get_context("spawn")
    locked = context.Event()
    release = context.Event()
    worker = context.Process(
        target=_hold_publication_lock, args=(tmp_path, locked, release)
    )
    worker.start()
    try:
        assert locked.wait(timeout=WORKER_TIMEOUT)
    finally:
        if worker.is_alive():
            worker.terminate()
        worker.join(timeout=5)
    lock = tmp_path / _DIRECTORY_LOCK_NAME
    assert lock.is_file()

    write_report_pair(matrix, tmp_path, "Markdown report", "HTML report")

    assert not lock.exists()
    assert (tmp_path / "report.md").read_text(encoding="utf-8") == "Markdown report"


@pytest.mark.skipif(os.name != "posix", reason="requires the POSIX publication lock")
@pytest.mark.parametrize("contents", [b"", b"unrelated file"])
def test_report_publication_leaves_unrelated_lock_names_intact(tmp_path, contents):
    from qbalance.reports.common import write_report_pair
    from qbalance.utils import _DIRECTORY_LOCK_NAME

    matrix = tmp_path / "matrix.json"
    matrix.write_text('{"results": []}', encoding="utf-8")
    other_file = tmp_path / _DIRECTORY_LOCK_NAME
    other_file.write_bytes(contents)

    write_report_pair(matrix, tmp_path, "Markdown report", "HTML report")

    assert other_file.read_bytes() == contents
    assert (tmp_path / "report.md").exists()


@pytest.mark.skipif(os.name != "posix", reason="requires the POSIX publication lock")
def test_a_copied_publication_marker_does_not_make_an_unrelated_file_removable(
    tmp_path,
):
    from qbalance.reports.common import write_report_pair
    from qbalance.utils import _DIRECTORY_LOCK_NAME, _directory_write_lock

    matrix = tmp_path / "matrix.json"
    matrix.write_text('{"results": []}', encoding="utf-8")
    original = tmp_path / "original"
    original.mkdir()
    with _directory_write_lock(original):
        contents = (original / _DIRECTORY_LOCK_NAME).read_bytes()
    other_file = tmp_path / _DIRECTORY_LOCK_NAME
    other_file.write_bytes(contents)

    write_report_pair(matrix, tmp_path, "Markdown report", "HTML report")

    assert other_file.read_bytes() == contents
    assert (tmp_path / "report.md").exists()


@pytest.mark.skipif(os.name != "posix", reason="requires the POSIX publication lock")
def test_report_publication_does_not_follow_a_symlink_at_the_lock_path(tmp_path):
    from qbalance.reports.common import write_report_pair
    from qbalance.utils import _DIRECTORY_LOCK_NAME

    matrix = tmp_path / "matrix.json"
    matrix.write_text('{"results": []}', encoding="utf-8")
    other_file = tmp_path / "existing"
    other_file.write_bytes(b"unrelated file")
    link = tmp_path / _DIRECTORY_LOCK_NAME
    link.symlink_to(other_file)

    with pytest.raises(OSError) as error:
        write_report_pair(matrix, tmp_path, "Markdown report", "HTML report")

    assert error.value.errno == errno.ELOOP
    assert link.is_symlink()
    assert other_file.read_bytes() == b"unrelated file"
    assert not (tmp_path / "report.md").exists()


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
    assert "`` opt1,layout=tick` cell\\|end ``" in row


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


def test_workload_rejects_duplicate_keys_in_bound_dataset_index(tmp_path):
    from qbalance.dataset import DATASET_INDEX
    from qbalance.strategies import Strategy, StrategySpec
    from qbalance.workflow.workload import BalancedWorkload, load_balanced_workload

    circuit = QuantumCircuit(1, name="input")
    dataset = save_dataset(tmp_path / "source", [circuit])
    balanced = BalancedWorkload(
        dataset, "fake:generic:2", {"input": Strategy(StrategySpec(), {})}
    )
    output = tmp_path / "output"
    balanced.save(output)
    index = output / "dataset" / DATASET_INDEX
    original = index.read_text(encoding="utf-8")
    ambiguous = original.replace(
        '"artifact": "input.qpy"', '"artifact": "other.qpy", "artifact": "input.qpy"'
    )
    assert ambiguous != original
    assert json.loads(ambiguous) == json.loads(original)
    index.write_text(ambiguous, encoding="utf-8")

    with pytest.raises(ValueError, match="Duplicate key 'artifact'"):
        load_balanced_workload(output)


@pytest.mark.parametrize("scheduled", [False, True])
def test_workload_accepts_uppercase_hex_digests(tmp_path, scheduled):
    from qbalance.strategies import Strategy, StrategySpec
    from qbalance.workflow.workload import BalancedWorkload, load_balanced_workload

    circuit = _scheduled_bell() if scheduled else QuantumCircuit(1, name="plain")
    dataset = save_dataset(tmp_path / "source", [circuit])
    record = dataset.records[0]
    if scheduled:
        assert record.schedule is not None
        record.schedule["qpy_sha256"] = record.schedule["qpy_sha256"].upper()
    else:
        assert record.artifact_sha256 is not None
        record.artifact_sha256 = record.artifact_sha256.upper()
    balanced = BalancedWorkload(
        dataset, "fake:generic:2", {record.name: Strategy(StrategySpec(), {})}
    )
    output = tmp_path / "output"
    balanced.save(output)
    results = output / "results.json"
    payload = json.loads(results.read_bytes())
    payload["dataset_index_sha256"] = payload["dataset_index_sha256"].upper()
    results.write_text(json.dumps(payload), encoding="utf-8")

    (reloaded,) = load_balanced_workload(output).dataset.load_circuits()
    assert reloaded == circuit
    assert getattr(reloaded, "op_start_times", None) == getattr(
        circuit, "op_start_times", None
    )


@pytest.mark.parametrize("archive", [False, True], ids=["directory", "zip"])
@pytest.mark.parametrize("file_format", ["qpy", "qasm"])
def test_balanced_workload_rejects_swapped_same_name_dataset(
    tmp_path, archive, file_format
):
    from qbalance.dataset import DATASET_INDEX, CircuitRecord
    from qbalance.strategies import Strategy, StrategySpec
    from qbalance.workflow.workload import BalancedWorkload, load_balanced_workload

    outputs = []
    for gate in ("x", "h"):
        circuit = QuantumCircuit(1, name="same")
        getattr(circuit, gate)(0)
        source = tmp_path / gate
        source.mkdir()
        artifact = f"same.{file_format}"
        if file_format == "qpy":
            with (source / artifact).open("wb") as stream:
                qpy.dump(circuit, stream)
        else:
            (source / artifact).write_text(
                'OPENQASM 2.0; // include "missing.inc";\n'
                f'include "qelib1.inc"; qreg q[1]; {gate} q[0];',
                encoding="ascii",
            )
        # Legacy inputs can have the same circuit record with no content hash.
        dataset = CircuitDataset(source, [CircuitRecord("same", artifact, file_format)])
        balanced = BalancedWorkload(
            dataset, "fake:generic:2", {"same": Strategy(StrategySpec(), {})}
        )
        output = tmp_path / f"exported-{gate}"
        if archive:
            with ZipFile(balanced.to_download(output.with_suffix(".zip"))) as bundle:
                bundle.extractall(output)
        else:
            balanced.save(output)
        copied = load_balanced_workload(output).dataset
        assert copied.load_circuits() == [circuit]
        assert copied.records[0].artifact_sha256 is not None
        assert copied.records[0].format == file_format
        outputs.append(output)

    original, replacement = outputs
    (original / "dataset").rename(tmp_path / "original-dataset")
    (replacement / "dataset").rename(original / "dataset")
    index_path = original / "dataset" / DATASET_INDEX
    assert index_path.is_file() and load_dataset(index_path.parent).names() == ["same"]

    with pytest.raises(ValueError, match="Dataset index does not match"):
        load_balanced_workload(original)


@pytest.mark.parametrize("comment", [b"", b"// legacy note: \xff\n"])
def test_digest_bound_qasm_preserves_local_includes(tmp_path, comment):
    from qbalance.dataset import CircuitRecord
    from qbalance.utils import stable_hash_bytes

    program = 'OPENQASM 2.0; include "local.inc"; qreg q[1]; local q[0];'
    payload = comment + program.encode("ascii")
    artifact = tmp_path / "circuit.qasm"
    artifact.write_bytes(payload)
    dataset = CircuitDataset(
        tmp_path,
        [
            CircuitRecord(
                "circuit",
                artifact.name,
                "qasm",
                artifact_sha256=stable_hash_bytes(payload),
            )
        ],
    )
    (tmp_path / "local.inc").write_text("gate local q {}", encoding="ascii")
    (circuit,) = dataset.load_circuits()
    assert circuit.data[0].operation.name == "local"

    artifact.write_bytes(payload + b"\n")
    with pytest.raises(ValueError, match="QASM file does not match its dataset digest"):
        dataset.load_circuits()


@pytest.mark.parametrize(
    "comment",
    [b"legacy note: \xff", b'continued after CR\rinclude "missing.inc";'],
    ids=["non-utf8-byte", "bare-cr"],
)
def test_workload_preserves_qasm_with_legacy_comment_bytes(tmp_path, comment):
    from qbalance.dataset import CircuitRecord
    from qbalance.strategies import StrategySpec
    from qbalance.workflow.workload import Workload, load_balanced_workload

    source = tmp_path / "source"
    source.mkdir()
    program = (
        b"OPENQASM 2.0; // " + comment + b'\ninclude "qelib1.inc"; qreg q[1]; x q[0];'
    )
    artifact = source / "circuit.qasm"
    artifact.write_bytes(program)
    dataset = CircuitDataset(source, [CircuitRecord("circuit", artifact.name, "qasm")])
    expected = dataset.load_circuits()

    balanced = (
        Workload.from_dataset(dataset)
        .set_target("fake:generic:2")
        .adjust(strategies=[StrategySpec()], cache_root=tmp_path / "cache")
    )
    output = tmp_path / "output"
    balanced.save(output)
    artifact.unlink()
    copied = load_balanced_workload(output).dataset

    assert (copied.root / artifact.name).read_bytes() == program
    assert copied.load_circuits() == expected


@pytest.mark.parametrize("archive", [False, True], ids=["directory", "zip"])
@pytest.mark.parametrize("quote", ['"', "'"], ids=["double-quoted", "single-quoted"])
def test_workload_exports_qasm_with_nested_includes(tmp_path, archive, quote):
    from qbalance.dataset import CircuitRecord
    from qbalance.strategies import Strategy, StrategySpec
    from qbalance.workflow.workload import BalancedWorkload, load_balanced_workload

    source = tmp_path / "source"
    source.mkdir()
    (source / "circuit.qasm").write_text(
        'OPENQASM 2.0; include "qelib1.inc"; include // local definitions\n'
        f"{quote}outer.inc{quote}; qreg q[1]; custom q[0];",
        encoding="ascii",
    )
    outer = source / "outer.inc"
    outer.write_text(
        'include "inner.inc"; gate custom q { primitive q; }', encoding="ascii"
    )
    (source / "inner.inc").write_text("gate primitive q { x q; }", encoding="ascii")
    with (source / "circuit.qpy").open("wb") as handle:
        qpy.dump(QuantumCircuit(1, name="other"), handle)
    dataset = CircuitDataset(
        source,
        [
            CircuitRecord(
                "custom",
                "circuit.qasm",
                "qasm",
                schedule={"start_times": [0], "duration": 16, "unit": "dt"},
            ),
            CircuitRecord("other", "circuit.qpy", "qpy"),
        ],
    )
    expected = dataset.load_circuits()
    balanced = BalancedWorkload(
        dataset,
        "fake:generic:2",
        {name: Strategy(StrategySpec(), {}) for name in dataset.names()},
    )
    output = tmp_path / ("output.zip" if archive else "output")
    publish = balanced.to_download if archive else balanced.save
    publish(output)
    outer.unlink()
    (source / "inner.inc").unlink()

    with pytest.raises(
        ValueError, match="Record 'custom': Could not resolve QASM includes"
    ):
        publish(output, overwrite=True)
    if archive:
        extracted = tmp_path / "extracted"
        with ZipFile(output) as bundle:
            bundle.extractall(extracted)
    else:
        extracted = output
    restored = load_balanced_workload(extracted).dataset
    assert [record.artifact for record in restored.records] == [
        "circuit_1.qpy",
        "circuit.qpy",
    ]
    assert [record.format for record in restored.records] == ["qpy", "qpy"]
    assert not (restored.root / "circuit.qasm").exists()
    circuits = restored.load_circuits()
    assert circuits[0].data[0].operation.name == "custom"
    assert circuits[0].decompose(reps=2) == expected[0].decompose(reps=2)
    assert circuits[1] == expected[1]
    assert circuits[0].op_start_times == [0]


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
