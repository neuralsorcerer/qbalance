# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import types
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path, PureWindowsPath

import numpy as np
import pytest

from qbalance.dataset import (
    DATASET_INDEX,
    CircuitDataset,
    CircuitRecord,
    _build_unique_artifact,
    _build_unique_name,
    _is_safe_artifact_path,
    _normalize_metadata_entry,
    _sanitize_artifact_stem,
    check_dataset_output_directory,
    check_dataset_output_file,
    load_data,
    load_dataset,
    save_dataset,
)
from qbalance.errors import OptionalDependencyError


class _DummyCircuit:
    def __init__(self, name: str) -> None:

        self.name = name


class _DummyQuantumCircuit:
    @staticmethod
    def from_qasm_file(path: str) -> str:

        return f"loaded:{Path(path).name}"


def _install_fake_qiskit(
    monkeypatch: pytest.MonkeyPatch,
    *,
    qpy_load_result: list[object] | None = None,
) -> None:

    qiskit = types.ModuleType("qiskit")
    qpy = types.SimpleNamespace()

    def dump(circuits: list[_DummyCircuit], handle: io.BufferedWriter) -> None:

        (circuit,) = circuits
        payload = json.dumps({"name": circuit.name}).encode("utf-8")
        handle.write(payload)

    def load(handle: io.BufferedReader) -> list[object]:

        _ = handle.read()
        return ["loaded_qpy"] if qpy_load_result is None else qpy_load_result

    qpy.dump = dump
    qpy.load = load
    qiskit.qpy = qpy
    qiskit.QuantumCircuit = _DummyQuantumCircuit
    monkeypatch.setitem(sys.modules, "qiskit", qiskit)


def test_build_unique_artifact_skips_existing_suffixes():

    used = {"dup.qpy", "dup_1.qpy"}
    assert _build_unique_artifact("dup", used) == "dup_2.qpy"


def test_build_unique_name_skips_existing_suffixes():

    used = {"dup", "dup_1"}
    assert _build_unique_name("dup", used) == "dup_2"


def test_normalize_metadata_entry_deep_copies_json_representation():

    metadata = {"outer": {"inner": [1, {"value": "original"}]}, "tuple": ("x",)}
    normalized = _normalize_metadata_entry(0, metadata)

    metadata["outer"]["inner"][1]["value"] = "mutated"

    assert normalized == {
        "outer": {"inner": [1, {"value": "original"}]},
        "tuple": ["x"],
    }


@pytest.mark.parametrize(
    ("metadata", "message"),
    [
        (None, None),
        ({"ok": [1, True, None, {"nested": "value"}]}, None),
        (["not", "a", "dict"], "dict or None"),
        ({1: "integer key"}, "non-string key"),
        ({"nested": {2: "integer key"}}, "non-string key"),
        ({"bad": {"set"}}, "JSON-serializable"),
        ({"bad": float("nan")}, "JSON-serializable"),
        ({"bad": float("inf")}, "JSON-serializable"),
    ],
)
def test_normalize_metadata_entry_validation(metadata, message):

    if message is None:
        assert isinstance(_normalize_metadata_entry(0, metadata), dict)
    else:
        with pytest.raises(ValueError, match=message):
            _normalize_metadata_entry(0, metadata)


def test_save_dataset_rejects_misaligned_metadata(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):

    _install_fake_qiskit(monkeypatch)

    with pytest.raises(ValueError, match="same length"):
        save_dataset(tmp_path / "dataset", [_DummyCircuit("a")], metadata=[])


def test_save_dataset_keeps_circuit_membership_and_metadata_during_serialization(
    tmp_path, monkeypatch
):
    from qiskit import QuantumCircuit

    import qbalance.dataset as dataset_module

    first = QuantumCircuit(1, name="first")
    second = QuantumCircuit(1, name="second")
    second.x(0)
    circuits = [first, second]
    metadata = [{"labels": ["first"]}, {"labels": ["second"]}]
    dump_qpy = dataset_module.dump_qpy

    def dump_and_change_inputs(qpy, entries, handle):
        dump_qpy(qpy, entries, handle)
        if entries[0] is first:
            circuits.pop()
            metadata[1]["labels"].append("changed")

    monkeypatch.setattr(dataset_module, "dump_qpy", dump_and_change_inputs)

    saved = save_dataset(tmp_path / "dataset", circuits, metadata)

    assert circuits == [first]
    assert metadata[1]["labels"] == ["second", "changed"]
    assert saved.names() == ["first", "second"]
    reloaded = load_dataset(saved.root)
    assert [record.metadata for record in reloaded.records] == [
        {"labels": ["first"]},
        {"labels": ["second"]},
    ]
    assert reloaded.load_circuits() == [first, second]


def test_save_dataset_rejects_existing_directory_without_overwrite(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):

    _install_fake_qiskit(monkeypatch)
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()

    with pytest.raises(FileExistsError, match="overwrite=True"):
        save_dataset(dataset_dir, [_DummyCircuit("a")])


def test_save_dataset_overwrite_removes_stale_artifacts(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):

    _install_fake_qiskit(monkeypatch)
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    stale = dataset_dir / "stale.qpy"
    stale.write_bytes(b"old")

    dataset = save_dataset(dataset_dir, [_DummyCircuit("fresh")], overwrite=True)

    assert dataset.records[0].artifact == "fresh.qpy"
    assert not stale.exists()


def test_save_dataset_overwrite_replaces_file_target(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):

    _install_fake_qiskit(monkeypatch)
    dataset_dir = tmp_path / "dataset"
    dataset_dir.write_text("old", encoding="utf-8")

    dataset = save_dataset(dataset_dir, [_DummyCircuit("fresh")], overwrite=True)

    assert dataset_dir.is_dir()
    assert dataset.records[0].artifact == "fresh.qpy"


@pytest.mark.parametrize("relative", [True, False], ids=["cwd", "ancestor"])
def test_save_dataset_preserves_active_working_directory(
    tmp_path, monkeypatch, relative
):
    from qiskit import QuantumCircuit

    root = tmp_path / "dataset"
    save_dataset(root, [QuantumCircuit(1, name="before")])
    working = root if relative else root / "nested"
    working.mkdir(exist_ok=True)

    with monkeypatch.context() as patch:
        patch.chdir(working)
        with pytest.raises(ValueError, match="contains the current working directory"):
            save_dataset(
                Path(".") if relative else root,
                [QuantumCircuit(1, name="after")],
                overwrite=True,
            )
        assert Path.cwd().samefile(working)

    assert load_dataset(root).names() == ["before"]


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX symlink replacement")
def test_save_dataset_can_replace_symlink_to_working_directory(tmp_path, monkeypatch):
    from qiskit import QuantumCircuit

    root = tmp_path / "dataset"
    save_dataset(root, [QuantumCircuit(1, name="before")])
    link = tmp_path / "link"
    link.symlink_to(root, target_is_directory=True)

    with monkeypatch.context() as patch:
        patch.chdir(root)
        save_dataset(link, [QuantumCircuit(1, name="after")], overwrite=True)
        assert Path.cwd().samefile(root)

    assert load_dataset(root).names() == ["before"]
    assert load_dataset(link).names() == ["after"]


@pytest.mark.parametrize("dump_fails", [False, True], ids=["commit", "write-error"])
def test_save_dataset_cleans_staging_if_output_parent_link_moves(
    tmp_path, monkeypatch, dump_fails
):
    from qiskit import QuantumCircuit

    import qbalance.dataset as dataset_module

    original = tmp_path / "original"
    redirected = tmp_path / "redirected"
    original.mkdir()
    redirected.mkdir()
    alias = tmp_path / "alias"
    try:
        alias.symlink_to(original, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("directory symlinks are unavailable")
    save_dataset(original / "out", [QuantumCircuit(1, name="original")])
    save_dataset(redirected / "out", [QuantumCircuit(1, name="redirected")])
    dump_qpy = dataset_module.dump_qpy

    def move_output_alias(*args, **kwargs):
        dump_qpy(*args, **kwargs)
        alias.unlink()
        alias.symlink_to(redirected, target_is_directory=True)
        if dump_fails:
            raise RuntimeError("serialization stopped")

    monkeypatch.setattr(dataset_module, "dump_qpy", move_output_alias)
    with pytest.raises(RuntimeError if dump_fails else OSError) as raised:
        save_dataset(alias / "out", [QuantumCircuit(1, name="new")], overwrite=True)

    assert load_dataset(original / "out").names() == ["original"]
    assert load_dataset(redirected / "out").names() == ["redirected"]
    assert [path.name for path in original.iterdir() if path.is_dir()] == ["out"]
    assert [path.name for path in redirected.iterdir() if path.is_dir()] == ["out"]
    assert ("serialization stopped" if dump_fails else "Output parent changed") in str(
        raised.value
    )


def test_save_dataset_returns_published_root_when_parent_link_moves_after_rename(
    tmp_path, monkeypatch
):
    from qiskit import QuantumCircuit

    import qbalance.utils as utils_module

    original = tmp_path / "original"
    redirected = tmp_path / "redirected"
    original.mkdir()
    redirected.mkdir()
    alias = tmp_path / "alias"
    try:
        alias.symlink_to(original, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("directory symlinks are unavailable")
    save_dataset(redirected / "out", [QuantumCircuit(1, name="other")])
    published = original.resolve() / "out"
    replace_with_retry = utils_module._replace_with_retry

    def replace_and_redirect(source, destination):
        replace_with_retry(source, destination)
        if destination == published:
            alias.unlink()
            alias.symlink_to(redirected, target_is_directory=True)

    monkeypatch.setattr(utils_module, "_replace_with_retry", replace_and_redirect)
    circuit = QuantumCircuit(1, name="published")
    circuit.x(0)
    result = save_dataset(alias / "out", [circuit], overwrite=True)

    assert result.root == published
    assert result.load_circuits() == [circuit]
    assert load_dataset(alias / "out").names() == ["other"]


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX directory removal")
def test_save_dataset_can_replace_unrelated_absolute_path_from_removed_cwd(
    tmp_path, monkeypatch
):
    from qiskit import QuantumCircuit

    root = tmp_path / "dataset"
    save_dataset(root, [QuantumCircuit(1, name="before")])
    working = tmp_path / "working"
    working.mkdir()

    with monkeypatch.context() as patch:
        patch.chdir(working)
        working.rmdir()
        save_dataset(root, [QuantumCircuit(1, name="after")], overwrite=True)

    assert load_dataset(root).names() == ["after"]


def test_save_dataset_preserves_existing_dataset_when_new_write_fails(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):

    _install_fake_qiskit(monkeypatch)
    dataset_dir = tmp_path / "dataset"
    original = save_dataset(dataset_dir, [_DummyCircuit("old")])
    old_artifact = dataset_dir / original.records[0].artifact
    old_payload = old_artifact.read_bytes()

    import qiskit

    def failing_dump(circuit, handle):
        _ = (circuit, handle)
        raise RuntimeError("dump failed")

    qiskit.qpy.dump = failing_dump

    with pytest.raises(RuntimeError, match="dump failed"):
        save_dataset(dataset_dir, [_DummyCircuit("new")], overwrite=True)

    assert old_artifact.read_bytes() == old_payload
    assert load_dataset(dataset_dir).records[0].name == "old"


@pytest.mark.parametrize("transient_restore_failure", [False, True])
def test_save_dataset_restores_existing_dataset_when_commit_fails(
    tmp_path, monkeypatch: pytest.MonkeyPatch, transient_restore_failure
):

    _install_fake_qiskit(monkeypatch)
    dataset_dir = tmp_path / "dataset"
    original = save_dataset(dataset_dir, [_DummyCircuit("old")])
    old_artifact = dataset_dir / original.records[0].artifact
    old_payload = old_artifact.read_bytes()

    import qbalance.utils as utils_mod

    real_replace = utils_mod.os.replace
    failed_restore = False

    def failing_commit(src, dst):
        nonlocal failed_restore
        if str(dst) == str(dataset_dir):
            if not str(src).endswith(".backup"):
                raise OSError("commit failed")
            if transient_restore_failure and not failed_restore:
                failed_restore = True
                raise PermissionError("backup temporarily unavailable")
        return real_replace(src, dst)

    monkeypatch.setattr(utils_mod.os, "replace", failing_commit)
    monkeypatch.setattr(utils_mod, "_try_posix_rename_exchange", lambda *_: False)

    with pytest.raises(OSError, match="commit failed"):
        save_dataset(dataset_dir, [_DummyCircuit("new")], overwrite=True)

    # The backup was taken and then restored, so the previous dataset is back
    # exactly as it was, with nothing left beside it.
    assert old_artifact.read_bytes() == old_payload
    assert load_dataset(dataset_dir).records[0].name == "old"
    assert [entry.name for entry in tmp_path.iterdir()] == ["dataset"]
    assert failed_restore is transient_restore_failure


@pytest.mark.parametrize("view", ["saved", "loaded", "split", "reused-root-inode"])
def test_dataset_view_rejects_a_replaced_root(tmp_path, monkeypatch, view):
    from qiskit import QuantumCircuit

    root = tmp_path / "dataset"
    original = QuantumCircuit(1, name="same")
    original.x(0)
    updated = QuantumCircuit(1, name="same")
    updated.h(0)
    previous = save_dataset(root, [original], [{"revision": "old"}])
    root_stat = root.stat()
    if view in ("loaded", "reused-root-inode"):
        previous = load_dataset(root)
    elif view == "split":
        previous, _ = load_dataset(root).split(frac_train=1.0)
    save_dataset(root, [updated], [{"revision": "new"}], overwrite=True)

    with monkeypatch.context() as patch:
        if view == "reused-root-inode":
            stat = Path.stat

            def reused_directory_stat(path, **options):
                return root_stat if path == root else stat(path, **options)

            patch.setattr(Path, "stat", reused_directory_stat)
        with pytest.raises(ValueError, match="Dataset directory.*changed"):
            previous.load_circuits()

    fresh = load_dataset(root)
    assert fresh.records[0].metadata == {"revision": "new"}
    assert fresh.load_circuits()[0] == updated


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX change timestamps")
def test_dataset_view_rejects_in_place_index_update_with_preserved_mtime(tmp_path):
    from qiskit import QuantumCircuit, qpy

    root = tmp_path / "dataset"
    circuit = QuantumCircuit(1, name="sample")
    circuit.x(0)
    save_dataset(root, [circuit], [{"revision": "old"}])
    index = root / DATASET_INDEX
    payload = json.loads(index.read_bytes())
    record = payload["records"][0]
    record.pop("artifact_sha256")
    index.write_text(json.dumps(payload), encoding="utf-8")
    previous = load_dataset(root)
    original_stat = index.stat()

    updated = QuantumCircuit(1, name="sample")
    updated.h(0)
    with (root / record["artifact"]).open("wb") as handle:
        qpy.dump(updated, handle)
    record["metadata"]["revision"] = "new"
    index.write_text(json.dumps(payload), encoding="utf-8")
    os.utime(index, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
    current_stat = index.stat()
    assert os.path.samestat(original_stat, current_stat)
    assert current_stat.st_size == original_stat.st_size
    assert current_stat.st_mtime_ns == original_stat.st_mtime_ns
    if current_stat.st_ctime_ns == original_stat.st_ctime_ns:
        pytest.skip("filesystem change timestamp did not advance")

    with pytest.raises(ValueError, match="Dataset directory.*changed"):
        previous.load_circuits()

    fresh = load_dataset(root)
    assert fresh.records[0].metadata == {"revision": "new"}
    assert fresh.load_circuits() == [updated]


def test_dataset_load_detects_replacement_between_circuits(tmp_path, monkeypatch):
    from qiskit import QuantumCircuit

    from qbalance import dataset as dataset_module

    names = ("first", "second")
    original = [QuantumCircuit(1, name=name) for name in names]
    updated = [QuantumCircuit(1, name=name) for name in names]
    for circuit in original:
        circuit.x(0)
    for circuit in updated:
        circuit.h(0)
    root = tmp_path / "dataset"
    previous = save_dataset(root, original)
    load_qpy = dataset_module.load_qpy

    def load_one_then_replace(qpy, handle):
        circuits = load_qpy(qpy, handle)
        if circuits[0].name == "first":
            save_dataset(root, updated, overwrite=True)
        return circuits

    with monkeypatch.context() as patch:
        patch.setattr(dataset_module, "load_qpy", load_one_then_replace)
        with pytest.raises(ValueError, match="Dataset directory.*changed"):
            previous.load_circuits()

    assert load_dataset(root).load_circuits() == updated


def test_save_dataset_disambiguates_colliding_names(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):

    _install_fake_qiskit(monkeypatch)

    dataset = save_dataset(
        tmp_path / "dataset",
        [_DummyCircuit("dup"), _DummyCircuit("dup_1"), _DummyCircuit("dup")],
        metadata=[{"i": 1}, {"i": 2}, {"i": 3}],
    )

    assert dataset.names() == ["dup", "dup_1", "dup_2"]
    assert [record.artifact for record in dataset.records] == [
        "dup.qpy",
        "dup_1.qpy",
        "dup_2.qpy",
    ]
    assert load_dataset(tmp_path / "dataset").names() == ["dup", "dup_1", "dup_2"]


@pytest.mark.parametrize(
    ("metadata", "message"),
    [
        (["not", "a", "dict"], "dict or None"),
        ({1: "integer key"}, "non-string key"),
        ({"bad": {"set"}}, "JSON-serializable"),
        ({"bad": float("nan")}, "JSON-serializable"),
    ],
)
def test_save_dataset_rejects_invalid_metadata_entry(
    tmp_path, monkeypatch: pytest.MonkeyPatch, metadata, message
):

    _install_fake_qiskit(monkeypatch)

    with pytest.raises(ValueError, match=message):
        save_dataset(
            tmp_path / "dataset",
            [_DummyCircuit("a")],
            metadata=[metadata],
        )


def test_save_dataset_copies_metadata_entries(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):

    _install_fake_qiskit(monkeypatch)

    metadata = {"i": 1, "nested": {"value": "original"}}
    dataset = save_dataset(tmp_path / "dataset", [_DummyCircuit("a")], [metadata])
    metadata["i"] = 2
    metadata["nested"]["value"] = "mutated"

    expected = {"i": 1, "nested": {"value": "original"}}
    assert dataset.records[0].metadata == expected
    assert load_dataset(tmp_path / "dataset").records[0].metadata == expected


def test_save_dataset_keeps_previous_output_when_metadata_keys_alias_in_json(tmp_path):
    from qiskit import QuantumCircuit

    root = tmp_path / "dataset"
    circuit = QuantumCircuit(1, name="sample")
    previous = {"tag": "original"}
    save_dataset(root, [circuit], [previous])
    metadata = {"nested": {"\ud83d\ude00": "surrogate pair", "\U0001f600": "scalar"}}

    with pytest.raises(ValueError, match="metadata entry at index 0.*Duplicate key"):
        save_dataset(root, [circuit], [metadata], overwrite=True)

    assert load_dataset(root).records[0].metadata == previous


@pytest.mark.parametrize("nested", [False, True], ids=["circuit", "definition"])
@pytest.mark.parametrize(
    "keys", [(1, "1"), ("\ud83d\ude00", "\U0001f600")], ids=["number", "unicode"]
)
def test_save_dataset_refuses_duplicate_qpy_metadata_keys(tmp_path, nested, keys):
    from qiskit import QuantumCircuit

    root = tmp_path / "dataset"
    circuit = QuantumCircuit(1, name="sample")
    circuit.x(0)
    previous = save_dataset(root, [circuit])
    metadata = {"wire_info": {keys[0]: "first", keys[1]: "second"}}
    if nested:
        body = QuantumCircuit(1, name="body")
        body.x(0)
        gate = body.to_gate()
        gate.definition.metadata = metadata
        circuit.append(gate, [0])
    else:
        circuit.metadata = metadata

    with pytest.raises(ValueError, match="Duplicate key.*QPY circuit metadata"):
        save_dataset(root, [circuit], overwrite=True)

    (restored,) = previous.load_circuits()
    assert restored.count_ops() == {"x": 1}
    assert restored.metadata == {}


def test_save_dataset_uses_fallback_name_and_empty_metadata(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):

    _install_fake_qiskit(monkeypatch)

    unnamed = types.SimpleNamespace(name="")
    dataset = save_dataset(tmp_path / "dataset", [unnamed], metadata=[None])

    assert dataset.records[0].name == "circuit_0"
    assert dataset.records[0].metadata == {}


def test_save_dataset_sanitizes_artifact_name_components(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):

    _install_fake_qiskit(monkeypatch)

    dataset = save_dataset(
        tmp_path / "dataset",
        [
            _DummyCircuit("../unsafe/name"),
            _DummyCircuit(".."),
            _DummyCircuit("name with spaces"),
        ],
    )

    assert [record.artifact for record in dataset.records] == [
        "unsafe_name.qpy",
        "circuit_1.qpy",
        "name_with_spaces.qpy",
    ]


def test_save_dataset_coerces_non_string_circuit_name(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):

    _install_fake_qiskit(monkeypatch)

    circuit = types.SimpleNamespace(name=123)
    dataset = save_dataset(tmp_path / "dataset", [circuit])

    assert dataset.records[0].name == "123"
    assert dataset.records[0].artifact == "123.qpy"


def test_save_dataset_preserves_zero_like_names(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):

    _install_fake_qiskit(monkeypatch)

    circuit = types.SimpleNamespace(name=0)
    dataset = save_dataset(tmp_path / "dataset", [circuit])

    assert dataset.records[0].name == "0"
    assert dataset.records[0].artifact == "0.qpy"


def test_save_dataset_raises_optional_dependency_error_when_qiskit_missing(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):

    monkeypatch.setitem(sys.modules, "qiskit", types.ModuleType("qiskit"))
    # An earlier import leaves the real submodule behind, where
    # ``from qiskit import qpy`` would still find it.
    monkeypatch.delitem(sys.modules, "qiskit.qpy", raising=False)

    with pytest.raises(OptionalDependencyError, match="qiskit"):
        save_dataset(tmp_path / "dataset", [_DummyCircuit("a")], overwrite=True)


def test_load_dataset_round_trip_index(tmp_path):

    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    (dataset_dir / "c0.qpy").write_bytes(b"payload")
    (dataset_dir / DATASET_INDEX).write_text(
        json.dumps(
            {
                "version": 1,
                "records": [
                    {
                        "name": "c0",
                        "artifact": "c0.qpy",
                        "format": "qpy",
                        "metadata": {"split": "train"},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    dataset = load_dataset(dataset_dir)

    assert dataset.root == dataset_dir
    assert dataset.names() == ["c0"]
    assert dataset.records[0].metadata == {"split": "train"}


def test_load_dataset_rejects_duplicate_names(tmp_path):

    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    (dataset_dir / "a.qpy").write_bytes(b"a")
    (dataset_dir / "b.qpy").write_bytes(b"b")
    (dataset_dir / DATASET_INDEX).write_text(
        json.dumps(
            {
                "version": 1,
                "records": [
                    {"name": "dup", "artifact": "a.qpy", "format": "qpy"},
                    {"name": "dup", "artifact": "b.qpy", "format": "qpy"},
                ],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="duplicate circuit name"):
        load_dataset(dataset_dir)


def test_load_dataset_rejects_duplicate_artifacts(tmp_path):

    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    (dataset_dir / "a.qpy").write_bytes(b"a")
    (dataset_dir / DATASET_INDEX).write_text(
        json.dumps(
            {
                "version": 1,
                "records": [
                    {"name": "c0", "artifact": "a.qpy", "format": "qpy"},
                    {"name": "c1", "artifact": "a.qpy", "format": "qpy"},
                ],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="duplicate artifact path"):
        load_dataset(dataset_dir)


def test_load_dataset_rejects_missing_artifact_file(tmp_path):

    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    (dataset_dir / DATASET_INDEX).write_text(
        json.dumps(
            {
                "version": 1,
                "records": [{"name": "c0", "artifact": "missing.qpy", "format": "qpy"}],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="missing artifact"):
        load_dataset(dataset_dir)


def test_load_dataset_rejects_non_file_artifact_path(tmp_path):

    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    (dataset_dir / "folder.qpy").mkdir()
    (dataset_dir / DATASET_INDEX).write_text(
        json.dumps(
            {
                "version": 1,
                "records": [{"name": "c0", "artifact": "folder.qpy", "format": "qpy"}],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="non-file artifact"):
        load_dataset(dataset_dir)


def test_load_data_delegates_to_builtin_loader(
    monkeypatch: pytest.MonkeyPatch, tmp_path
):

    monkeypatch.setattr(
        "qbalance.builtin_data.get_builtin_dataset_dir", lambda name: tmp_path
    )
    monkeypatch.setattr(
        "qbalance.dataset.load_dataset", lambda path: CircuitDataset(path, [])
    )

    out = load_data("demo")

    assert isinstance(out, CircuitDataset)
    assert out.root == tmp_path


def test_load_dataset_rejects_missing_records_list(tmp_path):

    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    (dataset_dir / DATASET_INDEX).write_text(
        json.dumps({"version": 1}), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="records"):
        load_dataset(dataset_dir)


def test_load_dataset_rejects_non_object_index(tmp_path):

    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    (dataset_dir / DATASET_INDEX).write_text(json.dumps(["invalid"]), encoding="utf-8")

    with pytest.raises(ValueError, match="JSON object"):
        load_dataset(dataset_dir)


def test_load_dataset_rejects_non_mapping_record_entries(tmp_path):

    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    (dataset_dir / DATASET_INDEX).write_text(
        json.dumps({"version": 1, "records": ["invalid"]}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="index 0"):
        load_dataset(dataset_dir)


def test_load_dataset_rejects_record_with_missing_required_fields(tmp_path):

    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    (dataset_dir / DATASET_INDEX).write_text(
        json.dumps({"version": 1, "records": [{"name": "c0", "format": "qpy"}]}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="missing required fields"):
        load_dataset(dataset_dir)


def test_load_dataset_rejects_non_object_metadata(tmp_path):

    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    (dataset_dir / "c0.qpy").write_bytes(b"payload")
    (dataset_dir / DATASET_INDEX).write_text(
        json.dumps(
            {
                "version": 1,
                "records": [
                    {
                        "name": "c0",
                        "artifact": "c0.qpy",
                        "format": "qpy",
                        "metadata": ["not", "a", "dict"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="metadata"):
        load_dataset(dataset_dir)


@pytest.mark.parametrize(
    ("record", "message"),
    [
        ({"name": "", "artifact": "c0.qpy", "format": "qpy"}, "invalid name"),
        (
            {"name": "c0", "artifact": "", "format": "qpy"},
            "invalid artifact",
        ),
        (
            {"name": "c0", "artifact": "../c0.qpy", "format": "qpy"},
            "unsafe artifact",
        ),
        (
            {"name": "c0", "artifact": "/tmp/c0.qpy", "format": "qpy"},
            "unsafe artifact",
        ),
        (
            {"name": "c0", "artifact": "..\\c0.qpy", "format": "qpy"},
            "unsafe artifact",
        ),
        (
            {"name": "c0", "artifact": "nested/c0.qpy", "format": "qpy"},
            "unsafe artifact",
        ),
        (
            {"name": "c0", "artifact": "./c0.qpy", "format": "qpy"},
            "unsafe artifact",
        ),
        (
            {"name": "c0", "artifact": "c0.qpy\u0000", "format": "qpy"},
            "unsafe artifact",
        ),
        (
            {"name": "c0", "artifact": "c0.qpy", "format": "bin"},
            "unsupported format",
        ),
    ],
)
def test_load_dataset_rejects_invalid_required_field_values(tmp_path, record, message):

    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    (dataset_dir / DATASET_INDEX).write_text(
        json.dumps({"version": 1, "records": [record]}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=message):
        load_dataset(dataset_dir)


def test_dataset_iter_len_names_and_split():

    records = [
        CircuitRecord(name="a", artifact="a.qpy", format="qpy"),
        CircuitRecord(name="b", artifact="b.qpy", format="qpy"),
    ]
    dataset = CircuitDataset(Path("."), records)

    assert len(dataset) == 2
    assert dataset.names() == ["a", "b"]
    assert list(dataset.iter_records()) == records

    train, test = dataset.split(seed=3, frac_train=0.5)
    assert len(train) == 1
    assert len(test) == 1


@pytest.mark.parametrize("frac_train", [-0.1, 1.1, float("inf"), float("nan")])
def test_dataset_split_rejects_out_of_range_or_nonfinite_fraction(frac_train: float):

    dataset = CircuitDataset(Path("."), [CircuitRecord("a", "a.qpy", "qpy")])

    with pytest.raises(ValueError, match="frac_train"):
        dataset.split(frac_train=frac_train)


def test_dataset_split_handles_empty_dataset_without_rng_work():

    dataset = CircuitDataset(Path("."), [])

    train, test = dataset.split(seed=7, frac_train=0.5)

    assert train.records == []
    assert test.records == []


@pytest.mark.parametrize(
    "zero, one",
    [(0.0, 1.0), (Decimal("0"), Decimal("1")), (Fraction(0), Fraction(1))],
    ids=["float", "decimal", "fraction"],
)
def test_dataset_split_supports_fraction_boundaries(zero, one):

    records = [CircuitRecord(str(i), f"{i}.qpy", "qpy") for i in range(3)]
    dataset = CircuitDataset(Path("."), records)

    train, test = dataset.split(seed=11, frac_train=zero)
    assert train.records == []
    assert test.records == records

    train, test = dataset.split(seed=11, frac_train=one)
    assert train.records == records
    assert test.records == []


@pytest.mark.parametrize("frac_train", [[0.5], True, False, "0.5", b"0.5"])
def test_dataset_split_rejects_nonscalar_or_boolean_fraction(frac_train):

    dataset = CircuitDataset(Path("."), [CircuitRecord("a", "a.qpy", "qpy")])

    with pytest.raises(ValueError, match="frac_train"):
        dataset.split(frac_train=frac_train)


def test_dataset_split_accepts_numpy_float_scalar():

    records = [CircuitRecord("a", "a.qpy", "qpy"), CircuitRecord("b", "b.qpy", "qpy")]
    dataset = CircuitDataset(Path("."), records)

    train, test = dataset.split(seed=0, frac_train=np.float64(0.5))

    assert len(train) == 1
    assert len(test) == 1


_requires_wide_longdouble = pytest.mark.skipif(
    np.finfo(np.longdouble).nmant == np.finfo(float).nmant,
    reason="longdouble has the same precision as float",
)


@pytest.mark.parametrize(
    "frac_train",
    [
        pytest.param(Decimal("0.25000000000000000001"), id="decimal-above-quarter"),
        pytest.param(
            Decimal("0.74999999999999999999"), id="decimal-below-three-quarters"
        ),
        pytest.param(Fraction(2**80 + 1, 2**82), id="fraction-above-quarter"),
        pytest.param(
            np.nextafter(np.longdouble("0.25"), np.longdouble("0.5")),
            marks=_requires_wide_longdouble,
            id="longdouble-above-quarter",
        ),
    ],
)
def test_dataset_split_preserves_precision_at_half_record_boundaries(frac_train):
    records = [CircuitRecord(str(i), f"{i}.qpy", "qpy") for i in range(2)]
    dataset = CircuitDataset(Path("."), records)

    with localcontext(prec=5):
        train, test = dataset.split(frac_train=frac_train)

    assert len(train) == len(test) == 1
    assert set(train.names() + test.names()) == set(dataset.names())


@pytest.mark.parametrize(
    "digits",
    [(2, 5) + (0,) * 4500 + (1,), (7, 4) + (9,) * 4501],
    ids=["above-quarter", "below-three-quarters"],
)
def test_dataset_split_preserves_long_pure_decimal_fraction(digits, monkeypatch):
    from _pydecimal import Decimal as PureDecimal

    import qbalance.dataset as dataset_module

    monkeypatch.setattr(dataset_module, "Decimal", PureDecimal)
    fraction = PureDecimal((0, digits, -len(digits)))
    records = [CircuitRecord(str(i), f"{i}.qpy", "qpy") for i in range(2)]
    dataset = CircuitDataset(Path("."), records)

    train, test = dataset.split(frac_train=fraction)

    assert len(train) == len(test) == 1
    assert set(train.names() + test.names()) == set(dataset.names())


@pytest.mark.parametrize(
    "frac_train",
    [
        pytest.param(Decimal("1.00000000000000000001"), id="decimal-above-one"),
        pytest.param(Decimal("-1e-400"), id="decimal-below-zero"),
        pytest.param(Fraction(2**80 + 1, 2**80), id="fraction-above-one"),
        pytest.param(
            np.nextafter(np.longdouble("1"), np.longdouble("2")),
            marks=_requires_wide_longdouble,
            id="longdouble-above-one",
        ),
        pytest.param(np.datetime64(1, "ns"), id="datetime"),
        pytest.param(np.timedelta64(1, "ns"), id="timedelta"),
    ],
)
def test_dataset_split_rejects_invalid_fractions_that_round_into_range(frac_train):
    dataset = CircuitDataset(Path("."), [CircuitRecord("a", "a.qpy", "qpy")])

    with pytest.raises(ValueError, match="frac_train"):
        dataset.split(frac_train=frac_train)


@pytest.mark.parametrize(
    ("frac_train", "expected_train"),
    [
        (Decimal("1e-400"), 0),
        (Decimal("0.99999999999999999999"), 4),
        (Fraction(2**80 - 1, 2**80), 4),
    ],
)
def test_dataset_split_shuffles_interior_fractions_near_endpoints(
    frac_train, expected_train
):
    records = [CircuitRecord(str(i), f"{i}.qpy", "qpy") for i in range(4)]
    dataset = CircuitDataset(Path("."), records)
    order = np.random.default_rng(0).permutation(len(records))

    train, test = dataset.split(seed=0, frac_train=frac_train)

    assert len(train) == expected_train
    assert train.records + test.records == [records[index] for index in order]


@pytest.mark.parametrize(
    "frac_train", [0.15, np.float64(0.15)], ids=["float", "float64"]
)
def test_dataset_split_keeps_binary64_multiplication(frac_train):
    records = [CircuitRecord(str(i), f"{i}.qpy", "qpy") for i in range(10)]
    dataset = CircuitDataset(Path("."), records)

    train, test = dataset.split(frac_train=frac_train)

    assert len(train) == 2
    assert len(test) == 8


def test_dataset_split_uses_rounding_for_small_datasets():

    one = CircuitDataset(Path("."), [CircuitRecord("a", "a.qpy", "qpy")])
    train, test = one.split(seed=0, frac_train=0.8)
    assert len(train) == 1
    assert len(test) == 0

    two = CircuitDataset(
        Path("."),
        [
            CircuitRecord("a", "a.qpy", "qpy"),
            CircuitRecord("b", "b.qpy", "qpy"),
        ],
    )
    train, test = two.split(seed=0, frac_train=0.8)
    assert len(train) == 2
    assert len(test) == 0


def test_dataset_split_rejects_overflowing_fraction_value():

    dataset = CircuitDataset(Path("."), [CircuitRecord("a", "a.qpy", "qpy")])

    with pytest.raises(ValueError, match="frac_train"):
        dataset.split(frac_train=10**400)


def test_dataset_output_guards_preserve_nested_qasm_include_from_another_split(
    tmp_path,
):
    root = tmp_path / "source"
    root.mkdir()
    out = tmp_path / "output"
    out.mkdir()
    include = out / "rotation.inc"
    include.write_text("gate rotation a { x a; }", encoding="ascii")
    (root / "gates.inc").write_text(
        'include "../output/rotation.inc"; gate custom a { rotation a; }',
        encoding="ascii",
    )
    (root / "sample.qasm").write_text(
        'OPENQASM 2.0; include "qelib1.inc"; include "gates.inc"; '
        "qreg q[1]; custom q[0];",
        encoding="ascii",
    )
    (root / DATASET_INDEX).write_text(
        json.dumps(
            {
                "records": [
                    {"name": "sample", "artifact": "sample.qasm", "format": "qasm"}
                ]
            }
        ),
        encoding="ascii",
    )
    dataset = load_dataset(root)
    assert dataset.load_circuits()[0].data[0].operation.name == "custom"
    view, _ = dataset.split(frac_train=0)

    with pytest.raises(ValueError, match="source dataset"):
        check_dataset_output_file(view, include)
    with pytest.raises(ValueError, match="source dataset"):
        check_dataset_output_directory(view, out)


@pytest.mark.parametrize("alias", [False, True])
@pytest.mark.parametrize("quote", ['"', "'"], ids=["double-quoted", "single-quoted"])
def test_run_matrix_rejects_output_that_would_shadow_a_qasm_include(
    tmp_path, monkeypatch, alias, quote
):
    from qbalance.benchmarking import run_matrix
    from qbalance.strategies import StrategySpec

    root = tmp_path / "source"
    root.mkdir()
    monkeypatch.chdir(tmp_path)
    output = Path("definitions.json")
    if alias:
        parent = tmp_path / "linked-output"
        try:
            parent.symlink_to(tmp_path, target_is_directory=True)
        except OSError:
            pytest.skip("creating directory symlinks is unavailable")
        output = parent / output
    (root / "sample.qasm").write_text(
        'OPENQASM 2.0; include "qelib1.inc"; include "gates.inc"; '
        "qreg q[1]; custom q[0];",
        encoding="ascii",
    )
    (root / "gates.inc").write_text(
        f"include {quote}definitions.json{quote};", encoding="ascii"
    )
    definitions = "gate custom a { x a; }"
    (root / "definitions.json").write_text(definitions, encoding="ascii")
    (root / DATASET_INDEX).write_text(
        json.dumps(
            {
                "records": [
                    {"name": "sample", "artifact": "sample.qasm", "format": "qasm"}
                ]
            }
        ),
        encoding="ascii",
    )
    original = load_dataset(root).load_circuits()
    backend_specs = ["fake:generic:2"]
    strategies = [StrategySpec()]

    with pytest.raises(ValueError, match="source dataset"):
        run_matrix(root, backend_specs, strategies, output)

    assert not output.exists()
    unrelated = tmp_path / "unrelated" / output.name
    unrelated.parent.mkdir()
    unrelated.write_text("old contents", encoding="ascii")
    assert run_matrix(root, backend_specs, strategies, unrelated) == unrelated
    (result,) = json.loads(unrelated.read_bytes())["results"]
    assert result["circuit"] == "sample"
    assert (root / "definitions.json").read_text(encoding="ascii") == definitions
    assert load_dataset(root).load_circuits() == original


def test_run_matrix_protects_qasm_includes_after_directory_links_move(
    tmp_path, monkeypatch
):
    from qbalance.benchmarking import matrix
    from qbalance.strategies import StrategySpec

    monkeypatch.chdir(tmp_path)
    root = tmp_path / "source"
    unrelated = tmp_path / "output"
    replacement = tmp_path / "replacement"
    for directory in (root, unrelated, replacement):
        directory.mkdir()
    program = 'OPENQASM 2.0; include "qelib1.inc"; qreg q[1]; x q[0];'
    (root / "sample.qasm").write_text(
        'OPENQASM 2.0; include "qelib1.inc"; include "definitions.json"; '
        "qreg q[1]; custom q[0];",
        encoding="ascii",
    )
    (replacement / "sample.qasm").write_text(program, encoding="ascii")
    (root / "definitions.json").write_text("gate custom a { x a; }", encoding="ascii")
    index = {
        "records": [{"name": "sample", "artifact": "sample.qasm", "format": "qasm"}]
    }
    for directory in (root, replacement):
        (directory / DATASET_INDEX).write_text(json.dumps(index), encoding="ascii")
    source = tmp_path / "linked-source"
    output = tmp_path / "linked-output"
    try:
        source.symlink_to(root, target_is_directory=True)
        output.symlink_to(unrelated, target_is_directory=True)
    except (NotImplementedError, OSError):
        pytest.skip("directory symlinks are not available")
    original = load_dataset(source).load_circuits()
    resolve_backend = matrix.resolve_backend

    def resolve_after_alias_changes(spec):
        source.unlink()
        source.symlink_to(replacement, target_is_directory=True)
        output.unlink()
        output.symlink_to(tmp_path, target_is_directory=True)
        return resolve_backend(spec)

    monkeypatch.setattr(matrix, "resolve_backend", resolve_after_alias_changes)
    with pytest.raises(ValueError, match="shadow a QASM include"):
        matrix.run_matrix(
            source, ["fake:generic:2"], [StrategySpec()], output / "definitions.json"
        )

    assert not (tmp_path / "definitions.json").exists()
    assert load_dataset(root).load_circuits() == original


@pytest.mark.parametrize(
    "output_kind",
    ["matrix", "workload-directory", "workload-archive"],
)
def test_publication_does_not_resolve_an_include_that_became_missing(
    tmp_path, monkeypatch, output_kind
):
    from qbalance.benchmarking import matrix
    from qbalance.strategies import Strategy, StrategySpec
    from qbalance.workflow import BalancedWorkload

    monkeypatch.chdir(tmp_path)
    root = tmp_path / "source"
    root.mkdir()
    (root / "trial.qasm").write_text(
        'OPENQASM 2.0; include "qelib1.inc"; include "outer.inc"; '
        "qreg q[1]; custom q[0];",
        encoding="ascii",
    )
    (root / "outer.inc").write_text('include "definitions.inc";', encoding="ascii")
    definition = root / "definitions.inc"
    contents = b"gate custom q { x q; }"
    definition.write_bytes(contents)
    (root / DATASET_INDEX).write_text(
        '{"records":[{"name":"trial","artifact":"trial.qasm","format":"qasm"}]}',
        encoding="ascii",
    )
    dataset = load_dataset(root)
    assert dataset.load_circuits()[0].count_ops() == {"custom": 1}

    output = tmp_path / f"{output_kind}.out"
    prior = tmp_path / "moved.inc"
    target = output / "results.json" if output_kind == "workload-directory" else output

    def move_definition():
        definition.rename(prior)
        try:
            definition.symlink_to(target)
        except (NotImplementedError, OSError):
            pytest.skip("file symlinks are unavailable")

    if output_kind == "matrix":
        resolve_backend = matrix.resolve_backend

        def resolve_then_move(spec):
            move_definition()
            return resolve_backend(spec)

        monkeypatch.setattr(matrix, "resolve_backend", resolve_then_move)
        with pytest.raises(ValueError, match="shadow a QASM include"):
            matrix.run_matrix(root, ["fake:generic:2"], [StrategySpec()], output)
    else:
        workload = BalancedWorkload(
            dataset, "fake:generic:2", {"trial": Strategy(StrategySpec(), {})}
        )
        original_write = workload._write_to

        def write_then_move(path):
            published = original_write(path)
            move_definition()
            return published

        monkeypatch.setattr(workload, "_write_to", write_then_move)
        publish = (
            workload.save
            if output_kind == "workload-directory"
            else workload.to_download
        )
        with pytest.raises(ValueError, match="shadow a QASM include"):
            publish(output)

    assert not output.exists()
    assert definition.is_symlink() and not definition.exists()
    assert prior.read_bytes() == contents


@pytest.mark.parametrize(
    ("ordinary_root", "extended_root"),
    [
        ("C:/workspace", "//?/C:/workspace"),
        ("//server/share/workspace", "//?/UNC/server/share/workspace"),
    ],
    ids=["drive", "unc"],
)
@pytest.mark.parametrize("extended_link", [True, False], ids=["link", "destination"])
def test_prospective_publication_matches_windows_path_prefixes(
    monkeypatch, ordinary_root, extended_root, extended_link
):
    import qbalance.dataset as module

    class WindowsPath(PureWindowsPath):
        def absolute(self):
            return self

        def exists(self):
            return self.is_dir()

        def is_dir(self):
            return self in source.parents or self in extended_source.parents

        def is_file(self):
            return False

        def readlink(self):
            if self == source:
                return link_target
            raise FileNotFoundError(self)

        def resolve(self):
            return self

    source = WindowsPath(ordinary_root, "source", "circuit.qpy")
    extended_source = WindowsPath(extended_root, "source", "circuit.qpy")
    link_root, output_root = (
        (extended_root, ordinary_root)
        if extended_link
        else (ordinary_root, extended_root)
    )
    link_target = WindowsPath(link_root, "output", "results.json")
    published = WindowsPath(output_root, "output", "results.json")
    monkeypatch.setattr(module, "Path", WindowsPath)
    monkeypatch.setattr(module, "_dataset_files", lambda dataset: [(source, [])])

    with pytest.raises(ValueError, match="source dataset"):
        check_dataset_output_file(CircuitDataset(source.parent, []), published)


@pytest.mark.parametrize(
    ("include", "archive", "overwrite", "conflict"),
    [
        pytest.param("workload.zip", True, False, True, id="fresh-archive"),
        pytest.param("workload/results.json", False, False, True, id="fresh-directory"),
        pytest.param(
            "workload/results.json", False, True, True, id="replace-directory"
        ),
        pytest.param(
            "alias/results.json", False, True, True, id="replace-linked-directory"
        ),
        pytest.param(
            "workload/alias/results.json", False, True, False, id="remove-old-link"
        ),
        pytest.param(
            "workload/dataset/../results.json", False, True, True, id="staged-parent"
        ),
        pytest.param("workload/unused.inc", False, True, False, id="unrelated-member"),
    ],
)
def test_workload_exports_preserve_qasm_include_precedence(
    tmp_path, monkeypatch, include, archive, overwrite, conflict
):
    from qbalance.strategies import StrategySpec
    from qbalance.workflow import Workload

    root = tmp_path / "source"
    root.mkdir()
    monkeypatch.chdir(tmp_path)
    (root / "sample.qasm").write_text(
        f'OPENQASM 2.0; include "qelib1.inc"; include "{include}"; '
        "qreg q[1]; custom q[0];",
        encoding="ascii",
    )
    definition = root / include
    definition.parent.mkdir(parents=True, exist_ok=True)
    definition.write_text("gate custom a { x a; }", encoding="ascii")
    (root / DATASET_INDEX).write_text(
        '{"records":[{"name":"sample","artifact":"sample.qasm","format":"qasm"}]}',
        encoding="ascii",
    )
    dataset = load_dataset(root)
    original = dataset.load_circuits()
    balanced = (
        Workload.from_dataset(dataset)
        .set_target("fake:generic:2")
        .adjust(strategies=[StrategySpec()], cache_root=tmp_path / "cache")
    )
    destination = tmp_path / ("workload.zip" if archive else "workload")
    linked = include.startswith("alias/")
    previous = destination
    if linked:
        previous = tmp_path / "previous-workload"
        previous.mkdir()
        try:
            destination.symlink_to(previous.name, target_is_directory=True)
            (tmp_path / "alias").symlink_to(destination.name, target_is_directory=True)
        except OSError:
            pytest.skip("creating directory symlinks is unavailable")
    if overwrite:
        previous.mkdir(exist_ok=True)
        (previous / "previous").write_text("keep until commit", encoding="ascii")
    removes_link = include.startswith("workload/alias/")
    if removes_link:
        try:
            (destination / "alias").symlink_to(".", target_is_directory=True)
        except OSError:
            pytest.skip("creating directory symlinks is unavailable")
    publish = balanced.to_download if archive else balanced.save

    if conflict:
        with pytest.raises(ValueError, match="shadow a QASM include"):
            publish(destination, overwrite=overwrite)
        if overwrite:
            assert {item.name for item in destination.iterdir()} == {"previous"}
            assert destination.is_symlink() == linked
        else:
            assert not destination.exists()
    else:
        publish(destination, overwrite=overwrite)
        assert (destination / "results.json").is_file()
        assert not (destination / "previous").exists()
        if removes_link:
            assert not (destination / "alias").is_symlink()

    assert dataset.load_circuits() == original


def test_workload_save_protects_original_qasm_includes_if_source_link_moves(
    tmp_path, monkeypatch
):
    from qbalance.strategies import Strategy, StrategySpec
    from qbalance.workflow import BalancedWorkload

    source = tmp_path / "source"
    replacement = tmp_path / "replacement"
    for root, program in (
        (source, 'include "balanced/results.json"; qreg q[1]; custom q[0];'),
        (replacement, "qreg q[1]; x q[0];"),
    ):
        root.mkdir()
        (root / DATASET_INDEX).write_text(
            '{"records":[{"name":"sample","artifact":"sample.qasm","format":"qasm"}]}',
            encoding="ascii",
        )
        (root / "sample.qasm").write_text(
            f'OPENQASM 2.0; include "qelib1.inc"; {program}', encoding="ascii"
        )
    include = source / "balanced/results.json"
    include.parent.mkdir()
    include.write_text("gate custom a { x a; }", encoding="ascii")
    alias = tmp_path / "source-alias"
    try:
        alias.symlink_to(source, target_is_directory=True)
    except OSError:
        pytest.skip("directory symlinks are unavailable")

    monkeypatch.chdir(tmp_path)
    dataset = load_dataset(alias)
    original = dataset.load_circuits()
    balanced = BalancedWorkload(
        dataset, "fake:generic:2", {"sample": Strategy(StrategySpec(), {})}
    )
    write_to = balanced._write_to

    def write_to_then_redirect(path):
        published = write_to(path)
        alias.unlink()
        alias.symlink_to(replacement, target_is_directory=True)
        return published

    monkeypatch.setattr(balanced, "_write_to", write_to_then_redirect)
    destination = tmp_path / "balanced"
    with pytest.raises(ValueError, match="shadow a QASM include"):
        balanced.save(destination)

    assert not destination.exists()
    assert load_dataset(source).load_circuits() == original


@pytest.mark.parametrize("change", ["artifact", "records"])
def test_workload_save_protects_qasm_includes_if_source_record_changes(
    tmp_path, monkeypatch, change
):
    from qbalance.strategies import Strategy, StrategySpec
    from qbalance.workflow import BalancedWorkload

    source = tmp_path / "source"
    include = source / "balanced/results.json"
    include.parent.mkdir(parents=True)
    include.write_text("gate custom a { x a; }", encoding="ascii")
    (source / "sample.qasm").write_text(
        'OPENQASM 2.0; include "qelib1.inc"; include "balanced/results.json"; '
        "qreg q[1]; custom q[0];",
        encoding="ascii",
    )
    (source / "other.qasm").write_text("OPENQASM 2.0; qreg q[1];", encoding="ascii")
    monkeypatch.chdir(tmp_path)
    preserved = CircuitDataset(source, [CircuitRecord("sample", "sample.qasm", "qasm")])
    original = preserved.load_circuits()
    record = CircuitRecord(
        "sample", "sample.qasm" if change == "artifact" else "other.qasm", "qasm"
    )
    dataset = CircuitDataset(source, [record])
    balanced = BalancedWorkload(
        dataset, "fake:generic:2", {"sample": Strategy(StrategySpec(), {})}
    )
    write_to = balanced._write_to

    def write_to_then_update_record(path):
        published = write_to(path)
        if change == "artifact":
            record.artifact = "other.qasm"
        else:
            dataset.records = [CircuitRecord("sample", "sample.qasm", "qasm")]
        return published

    monkeypatch.setattr(balanced, "_write_to", write_to_then_update_record)
    destination = tmp_path / "balanced"
    with pytest.raises(ValueError, match="shadow a QASM include"):
        balanced.save(destination)

    assert not destination.exists()
    assert dataset.records[0].artifact == (
        "other.qasm" if change == "artifact" else "sample.qasm"
    )
    assert preserved.load_circuits() == original


def test_workload_publication_protects_original_qasm_include_cwd(tmp_path, monkeypatch):
    from qbalance.strategies import Strategy, StrategySpec
    from qbalance.workflow import BalancedWorkload

    source = tmp_path / "source"
    caller = tmp_path / "caller"
    other_cwd = tmp_path / "other-cwd"
    for directory in (source, caller, other_cwd):
        directory.mkdir()
    include = source / "balanced/results.json"
    include.parent.mkdir()
    include.write_text("gate custom a { x a; }", encoding="ascii")
    (source / "sample.qasm").write_text(
        'OPENQASM 2.0; include "qelib1.inc"; include "balanced/results.json"; '
        "qreg q[1]; custom q[0];",
        encoding="ascii",
    )
    (source / DATASET_INDEX).write_text(
        '{"records":[{"name":"sample","artifact":"sample.qasm","format":"qasm"}]}',
        encoding="ascii",
    )

    monkeypatch.chdir(caller)
    dataset = load_dataset(source)
    original = dataset.load_circuits()
    balanced = BalancedWorkload(
        dataset, "fake:generic:2", {"sample": Strategy(StrategySpec(), {})}
    )
    write_to = balanced._write_to

    def write_to_then_chdir(path):
        published = write_to(path)
        monkeypatch.chdir(other_cwd)
        return published

    monkeypatch.setattr(balanced, "_write_to", write_to_then_chdir)
    destination = caller / "balanced"
    with pytest.raises(ValueError, match="shadow a QASM include"):
        balanced.save(destination)

    assert not destination.exists()
    monkeypatch.chdir(caller)
    assert dataset.load_circuits() == original


def test_load_circuits_loads_qpy_and_qasm(tmp_path, monkeypatch: pytest.MonkeyPatch):

    _install_fake_qiskit(monkeypatch)
    qpy_path = tmp_path / "a.qpy"
    qasm_path = tmp_path / "b.qasm"
    qpy_path.write_bytes(b"payload")
    qasm_path.write_text("OPENQASM 2.0;", encoding="utf-8")

    dataset = CircuitDataset(
        tmp_path,
        [
            CircuitRecord(name="a", artifact="a.qpy", format="qpy"),
            CircuitRecord(name="b", artifact="b.qasm", format="qasm"),
        ],
    )

    loaded = dataset.load_circuits()

    assert loaded == ["loaded_qpy", "loaded:b.qasm"]


def test_relative_dataset_handles_replay_from_the_original_working_directory(
    tmp_path, monkeypatch
):
    from qiskit import QuantumCircuit

    other = tmp_path / "elsewhere"
    other.mkdir()
    distractor = QuantumCircuit(1, name="different")
    distractor.h(0)
    save_dataset(other / "dataset", [distractor])
    monkeypatch.chdir(tmp_path)
    relative = Path("dataset")
    original = QuantumCircuit(1, name="original")
    original.x(0)
    saved = save_dataset(relative, [original])
    loaded = load_dataset(relative)

    monkeypatch.chdir(other)

    assert load_dataset(relative).load_circuits() == [distractor]
    for dataset in (saved, loaded):
        assert dataset.load_circuits() == [original]
        assert dataset.root.is_absolute()
        train, _ = dataset.split(frac_train=1)
        assert train.load_circuits() == [original]


@pytest.mark.parametrize(
    "change",
    ["working-directory", "directory-symlink", "record-list", "artifact", "schedule"],
)
def test_direct_dataset_load_keeps_its_entry_inputs(tmp_path, monkeypatch, change):
    from qiskit import QuantumCircuit

    import qbalance.dataset as dataset_module

    first = QuantumCircuit(1, name="first")
    second = QuantumCircuit(1, name="second")
    second.x(0)
    distractor = QuantumCircuit(1, name="second")
    distractor.z(0)
    other = tmp_path / "other"
    saved = save_dataset(tmp_path / "dataset", [first, second, distractor])
    save_dataset(other / "dataset", [first, distractor])
    root = Path("dataset")
    alias = tmp_path / "alias"
    if change == "directory-symlink":
        try:
            alias.symlink_to(tmp_path / "dataset", target_is_directory=True)
        except (NotImplementedError, OSError):
            pytest.skip("directory symlinks are unavailable")
        root = Path("alias")
    dataset = CircuitDataset(
        root,
        [CircuitRecord(name, f"{name}.qpy", "qpy") for name in ("first", "second")],
    )
    schedule = {"start_times": [2], "duration": 20, "unit": "dt"}
    if change == "schedule":
        dataset.records[1].schedule = schedule
    load_qpy = dataset_module.load_qpy

    def load_and_change_inputs(qpy, handle):
        result = load_qpy(qpy, handle)
        if result[0].name == "first":
            if change == "working-directory":
                monkeypatch.chdir(other)
            elif change == "directory-symlink":
                alias.unlink()
                alias.symlink_to(other / "dataset", target_is_directory=True)
            elif change == "artifact":
                dataset.records[1].artifact = saved.records[2].artifact
            elif change == "schedule":
                schedule["start_times"][0] = 7
            else:
                dataset.records.pop()
        return result

    monkeypatch.setattr(dataset_module, "load_qpy", load_and_change_inputs)
    monkeypatch.chdir(tmp_path)

    loaded = dataset.load_circuits()
    assert loaded == [first, second]
    if change == "schedule":
        assert loaded[1].op_start_times == [2]
    assert dataset.root == root


@pytest.mark.parametrize("digest_bound", [False, True], ids=["legacy", "digest-bound"])
def test_direct_dataset_load_keeps_the_entry_qasm_include_search(
    tmp_path, monkeypatch, digest_bound
):
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Operator

    import qbalance.dataset as dataset_module

    first = QuantumCircuit(1, name="first")
    root = tmp_path / "dataset"
    dataset = save_dataset(root, [first])
    qasm = (
        b'OPENQASM 2.0; include "qelib1.inc"; include "custom.inc"; '
        b"qreg q[1]; custom q[0];"
    )
    (root / "second.qasm").write_bytes(qasm)
    dataset = CircuitDataset(
        root,
        [
            *dataset.records,
            CircuitRecord(
                "second",
                "second.qasm",
                "qasm",
                artifact_sha256=(
                    hashlib.sha256(qasm).hexdigest() if digest_bound else None
                ),
            ),
        ],
    )
    other = tmp_path / "other"
    other.mkdir()
    (tmp_path / "custom.inc").write_text("gate custom a { x a; }", encoding="ascii")
    (other / "custom.inc").write_text("gate custom a { z a; }", encoding="ascii")
    load_qpy = dataset_module.load_qpy

    def load_and_change_directory(qpy, handle):
        result = load_qpy(qpy, handle)
        monkeypatch.chdir(other)
        return result

    monkeypatch.setattr(dataset_module, "load_qpy", load_and_change_directory)
    monkeypatch.chdir(tmp_path)

    loaded_first, loaded_second = dataset.load_circuits()

    expected = QuantumCircuit(1)
    expected.x(0)
    assert loaded_first == first
    assert Operator(loaded_second).equiv(Operator(expected))


def test_load_circuits_rejects_unknown_format(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):

    _install_fake_qiskit(monkeypatch)
    dataset = CircuitDataset(
        tmp_path,
        [CircuitRecord(name="a", artifact="a.bin", format="bin")],
    )

    with pytest.raises(ValueError, match="Unknown circuit format"):
        dataset.load_circuits()


def test_load_circuits_rejects_empty_qpy_payload(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):

    _install_fake_qiskit(monkeypatch, qpy_load_result=[])
    (tmp_path / "a.qpy").write_bytes(b"payload")

    dataset = CircuitDataset(
        tmp_path,
        [CircuitRecord(name="a", artifact="a.qpy", format="qpy")],
    )

    # Like every other failure of this loader, the message names the record.
    with pytest.raises(ValueError, match=r"Empty QPY file: record at index 0 \('a'\)"):
        dataset.load_circuits()


def test_load_circuits_raises_optional_dependency_error_when_qiskit_missing(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):

    monkeypatch.setitem(sys.modules, "qiskit", types.ModuleType("qiskit"))
    dataset = CircuitDataset(tmp_path, [])

    with pytest.raises(OptionalDependencyError, match="qiskit"):
        dataset.load_circuits()


def test_save_dataset_bounds_long_circuit_names(tmp_path):
    """Regression: circuit names become filenames and must fit the filesystem.

    A 300-character circuit name produced a 304-character artifact filename,
    which most filesystems reject with ENAMETOOLONG, so saving crashed with a
    raw OSError instead of writing the dataset.
    """
    from qiskit import QuantumCircuit

    circuits = []
    for name in ("x" * 300, "y" * 300, "a" * 200 + "ONE", "a" * 200 + "TWO", "short"):
        qc = QuantumCircuit(1, 1, name=name)
        qc.h(0)
        qc.measure(0, 0)
        circuits.append(qc)

    ds = save_dataset(tmp_path / "ds", circuits, overwrite=True)

    artifacts = [record.artifact for record in ds.records]
    assert len(set(artifacts)) == len(circuits)
    for artifact in artifacts:
        assert len(artifact.encode("utf-8")) <= 255
        assert (tmp_path / "ds" / artifact).is_file()
    # Long names sharing a prefix must not collapse onto one truncated stem.
    assert artifacts[2] != artifacts[3]
    # Short names keep their readable stem.
    assert artifacts[4] == "short.qpy"

    reloaded = load_dataset(tmp_path / "ds")
    assert reloaded.names() == ds.names()
    assert len(reloaded.load_circuits()) == len(circuits)


def test_load_circuits_names_the_record_behind_an_unreadable_artifact(tmp_path):
    """A corrupt artifact should say which record it belongs to.

    Every other failure this loader can hit -- missing artifact, unsafe path,
    unsupported format -- names the offending record, but a truncated or
    corrupt QPY file surfaced a bare struct error with no clue which file was
    at fault. Interrupted copies and partially extracted bundles make that a
    realistic way to meet a dataset.
    """
    from qiskit import QuantumCircuit

    circuits = []
    for name in ("first", "second", "third"):
        qc = QuantumCircuit(1, 1, name=name)
        qc.h(0)
        qc.measure(0, 0)
        circuits.append(qc)
    save_dataset(tmp_path / "ds", circuits, overwrite=True)

    artifact = tmp_path / "ds" / "second.qpy"
    healthy = artifact.read_bytes()

    for payload in (b"", healthy[:20], b"NOTQPY" + b"\x00" * 64):
        artifact.write_bytes(payload)
        with pytest.raises(ValueError) as excinfo:
            load_dataset(tmp_path / "ds").load_circuits()
        message = str(excinfo.value)
        assert "index 1" in message
        assert "'second'" in message
        assert "second.qpy" in message

    artifact.write_bytes(healthy)
    assert len(load_dataset(tmp_path / "ds").load_circuits()) == 3


@pytest.mark.parametrize("with_digest", [False, True])
def test_qasm_load_uses_literal_dataset_path(tmp_path, monkeypatch, with_digest):
    from qiskit.circuit.library import XGate
    from qiskit.quantum_info import Operator

    root = tmp_path / "~"
    root.mkdir()
    expanded = tmp_path / "expanded"
    expanded.mkdir()
    monkeypatch.chdir(tmp_path)
    original_expanduser = Path.expanduser

    def isolated_expanduser(path):
        if path.parts[:1] == ("~",):
            return expanded.joinpath(*path.parts[1:])
        return original_expanduser(path)

    monkeypatch.setattr(Path, "expanduser", isolated_expanduser)

    program = (
        b'OPENQASM 2.0;\ninclude "qelib1.inc";\ninclude "preparation.inc";\n'
        b"qreg q[1];\nprepare q[0];\n"
    )
    (root / "circuit.qasm").write_bytes(program)
    (root / "preparation.inc").write_text("gate prepare a { x a; }", encoding="utf-8")
    (expanded / "circuit.qasm").write_bytes(program.replace(b"prepare q[0]", b"z q[0]"))
    (expanded / "preparation.inc").write_text(
        "gate prepare a { z a; }", encoding="utf-8"
    )
    record = {"name": "test", "artifact": "circuit.qasm", "format": "qasm"}
    if with_digest:
        record["artifact_sha256"] = hashlib.sha256(program).hexdigest()
    (root / DATASET_INDEX).write_text(
        json.dumps({"records": [record]}), encoding="utf-8"
    )

    (circuit,) = load_dataset(Path("~")).load_circuits()

    assert Operator(circuit) == Operator(XGate())


def test_load_circuits_still_rejects_an_unknown_format(tmp_path):
    from qiskit import QuantumCircuit

    qc = QuantumCircuit(1, 1, name="only")
    qc.h(0)
    qc.measure(0, 0)
    dataset = save_dataset(tmp_path / "ds", [qc], overwrite=True)
    dataset.records[0].format = "exe"

    with pytest.raises(ValueError, match="Unknown circuit format"):
        dataset.load_circuits()


def test_save_dataset_cleans_up_when_a_first_write_fails(tmp_path, monkeypatch):
    """Mutation testing found the no-previous-dataset failure branch unexercised.

    The rollback path distinguishes "a backup was taken" from "there was
    nothing to back up"; only the former was covered.
    """
    import qiskit
    from qiskit import QuantumCircuit

    qc = QuantumCircuit(1, 1, name="only")
    qc.h(0)
    qc.measure(0, 0)

    target = tmp_path / "fresh"
    assert not target.exists()

    def exploding_dump(circuit, stream, *args, **kwargs):
        raise RuntimeError("write failed")

    monkeypatch.setattr(qiskit.qpy, "dump", exploding_dump)
    with pytest.raises(RuntimeError, match="write failed"):
        save_dataset(target, [qc], overwrite=True)

    # Nothing was created, and no temporary directory was left behind.
    assert not target.exists()
    assert [p.name for p in tmp_path.iterdir()] == []


def test_save_dataset_reports_a_commit_failure_when_there_was_no_previous_dataset(
    tmp_path, monkeypatch
):
    """The rollback branch must not try to restore a backup it never took.

    When no dataset existed, a failing commit has nothing to roll back; the
    original error has to reach the caller rather than a FileNotFoundError from
    restoring a non-existent backup.
    """
    from qiskit import QuantumCircuit

    import qbalance.utils as utils_mod

    qc = QuantumCircuit(1, 1, name="only")
    qc.h(0)
    qc.measure(0, 0)

    target = tmp_path / "fresh"
    assert not target.exists()

    real_replace = utils_mod.os.replace

    def failing_replace(src, dst):
        # Fail only the commit itself. A restore would come from the .backup
        # path, and must not be attempted here because nothing was backed up:
        # letting it through would surface a FileNotFoundError instead of the
        # real error.
        if str(dst) == str(target) and not str(src).endswith(".backup"):
            raise OSError("commit failed")
        return real_replace(src, dst)

    monkeypatch.setattr(utils_mod.os, "replace", failing_replace)
    with pytest.raises(OSError, match="commit failed"):
        save_dataset(target, [qc], overwrite=True)

    assert not target.exists()
    assert [p.name for p in tmp_path.iterdir()] == []


def test_save_dataset_treats_a_dangling_link_as_an_existing_path(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    """A dangling link reports exists() == False, yet a save would replace it."""
    _install_fake_qiskit(monkeypatch)
    link = tmp_path / "dataset"
    try:
        link.symlink_to(tmp_path / "missing", target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not available here")

    with pytest.raises(FileExistsError):
        save_dataset(link, [_DummyCircuit("a")])
    assert link.is_symlink()


def test_save_dataset_overwrite_removes_its_backup_directory(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    """A successful overwrite must not leave its rollback copy behind.

    ``save_dataset`` moves the previous dataset aside before committing the
    new one so a failed write can be rolled back.  When the commit succeeds
    that copy is garbage, and leaving it behind silently doubles the on-disk
    size of every overwritten dataset.
    """
    _install_fake_qiskit(monkeypatch)
    dataset_dir = tmp_path / "dataset"

    save_dataset(dataset_dir, [_DummyCircuit("old")])
    save_dataset(dataset_dir, [_DummyCircuit("new")], overwrite=True)

    leftovers = sorted(p.name for p in tmp_path.iterdir() if p.name != "dataset")
    assert leftovers == []


def test_save_dataset_creates_missing_parent_directories(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    """Callers pass a nested output path that need not exist yet.

    The staging directory is created beside the destination, so the whole
    parent chain has to exist before the temporary directory can be made.
    """
    _install_fake_qiskit(monkeypatch)
    dataset_dir = tmp_path / "deep" / "nested" / "dataset"

    dataset = save_dataset(dataset_dir, [_DummyCircuit("only")])

    assert dataset_dir.is_dir()
    assert dataset.records[0].artifact == "only.qpy"
    assert (dataset_dir / "only.qpy").is_file()


@pytest.mark.parametrize(
    "artifact",
    [
        "",  # no name at all
        "/abs/c0.qpy",  # absolute
        "\\abs\\c0.qpy",
        "nested/c0.qpy",  # more than one component
        "..",  # traversal
        ".",
        "../c0.qpy",
        "c0.qpy\x00",  # embedded NUL
    ],
)
def test_is_safe_artifact_path_rejects_anything_but_a_plain_filename(artifact):
    """The guard has to stand on its own, not on its caller's checks.

    ``load_dataset`` validates the record before calling this, so exercising
    the helper directly is what pins its standalone contract -- notably the
    component-count check, which the caller's own screening never reaches.

    The separator rejection runs first, so the later ``is_absolute()`` check
    is unreachable on POSIX (an absolute path must contain "/") and stays
    dead defence in depth; the absolute cases below are therefore rejected by
    the separator rule, not by that branch.
    """
    assert _is_safe_artifact_path(artifact) is False


@pytest.mark.parametrize("artifact", ["c0.qpy", "circuit_1.qpy", "a.b-c_d.qpy"])
def test_is_safe_artifact_path_accepts_a_plain_filename(artifact):
    assert _is_safe_artifact_path(artifact) is True


def test_save_dataset_cleanup_does_not_mask_the_original_failure(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    """Discarding the staging directory must not replace the real error.

    The cleanup runs in a finally while the failure that caused it is already
    propagating.  If removing the staging tree raises in turn, the caller is
    told about the cleanup instead of about what actually went wrong.
    """
    _install_fake_qiskit(monkeypatch)

    def _explode(circuit, handle):

        raise ValueError("qpy dump failed")

    monkeypatch.setattr(sys.modules["qiskit"].qpy, "dump", _explode)

    def _rmtree(path, ignore_errors=False):

        if ignore_errors:
            return
        raise OSError("rmtree refused")

    monkeypatch.setattr("qbalance.utils.shutil.rmtree", _rmtree)

    with pytest.raises(ValueError, match="qpy dump failed"):
        save_dataset(tmp_path / "dataset", [_DummyCircuit("a")])


def test_dataset_round_trip_preserves_circuits_through_real_qpy(tmp_path):
    """What comes back must be what went in.

    Most dataset tests stub qiskit's qpy with a JSON shim to exercise the
    surrounding bookkeeping, which leaves the real serialization -- the whole
    point of the format -- unchecked.  Save and reload through the genuine
    encoder and compare structure, parameters and exact float payloads.
    """
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter

    mixed = QuantumCircuit(3, 3, name="mixed")
    mixed.h(0)
    mixed.cx(0, 1)
    angle = 0.12345678901234567
    mixed.rz(angle, 2)
    mixed.barrier()
    mixed.measure([0, 1, 2], [0, 1, 2])

    no_clbits = QuantumCircuit(2, name="no_clbits")
    no_clbits.sx(0)
    no_clbits.cz(0, 1)

    parametric = QuantumCircuit(1, name="parametric")
    parametric.rx(Parameter("theta"), 0)

    circuits = [mixed, no_clbits, parametric]
    metadata = [{"index": i, "nested": {"ok": True}} for i in range(len(circuits))]

    save_dataset(tmp_path / "ds", circuits, metadata=metadata)
    dataset = load_dataset(tmp_path / "ds")
    loaded = dataset.load_circuits()

    assert [r.metadata for r in dataset.records] == metadata
    assert len(loaded) == len(circuits)
    for original, restored in zip(circuits, loaded):
        assert restored.name == original.name
        assert (restored.num_qubits, restored.num_clbits) == (
            original.num_qubits,
            original.num_clbits,
        )
        assert [i.operation.name for i in restored.data] == [
            i.operation.name for i in original.data
        ]
        assert sorted(map(str, restored.parameters)) == sorted(
            map(str, original.parameters)
        )

    # Rotation angles must survive bit-exactly, not merely close.
    restored_angle = next(
        i.operation.params[0] for i in loaded[0].data if i.operation.name == "rz"
    )
    assert restored_angle == angle


def test_save_dataset_survives_a_failure_removing_its_backup(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    """A committed save must not fail because the backup could not be removed.

    This cleanup runs only after the commit succeeded, so the new dataset is
    already in place.  Letting the removal raise turns a completed save into a
    reported failure and sends the caller looking for a problem that is not
    there; a leftover backup directory is the lesser evil.
    """
    _install_fake_qiskit(monkeypatch)
    dataset_dir = tmp_path / "dataset"
    save_dataset(dataset_dir, [_DummyCircuit("old")])

    import qbalance.utils as utils_mod

    def _rmtree(path, ignore_errors=False):

        if ignore_errors:
            return
        raise OSError("rmtree refused")

    monkeypatch.setattr(utils_mod.shutil, "rmtree", _rmtree)

    result = save_dataset(dataset_dir, [_DummyCircuit("new")], overwrite=True)

    assert result.records[0].name == "new"
    assert load_dataset(dataset_dir).records[0].name == "new"


def test_artifact_names_are_unique_on_case_insensitive_filesystems(tmp_path):
    """Regression: "Bell" and "bell" were saved as Bell.qpy and bell.qpy.

    macOS and Windows filesystems treat those as one file, so the second
    circuit overwrote the first while both records still pointed at it.
    """
    from qiskit import QuantumCircuit

    upper = QuantumCircuit(1, 1, name="Bell")
    upper.x(0)
    upper.measure(0, 0)
    lower = QuantumCircuit(1, 1, name="bell")
    lower.measure(0, 0)

    dataset = save_dataset(tmp_path / "ds", [upper, lower])

    artifacts = [record.artifact for record in dataset.records]
    assert len({artifact.casefold() for artifact in artifacts}) == 2
    loaded = load_dataset(tmp_path / "ds").load_circuits()
    assert [circuit.count_ops().get("x", 0) for circuit in loaded] == [1, 0]
    assert _build_unique_artifact("dup", {"dup.qpy"}) == "dup_1.qpy"
    assert _build_unique_artifact("DUP", {"dup.qpy"}) == "DUP_1.qpy"


@pytest.mark.parametrize("name", ["con", "NUL", "com1", "Lpt9", "aux.backup"])
def test_artifact_stems_avoid_windows_device_names(name):
    """Windows opens a device, not a file, for "con.qpy" and friends."""
    stem = _sanitize_artifact_stem(name, fallback="circuit_0")

    assert stem.split(".", 1)[0].upper() not in {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
    assert _sanitize_artifact_stem("console", fallback="c") == "console"


def test_load_circuits_names_the_record_when_the_loader_raises_valueerror(
    tmp_path, monkeypatch
):
    """A ValueError from the deserializer still gets the record context."""
    from qiskit import QuantumCircuit, qpy

    qc = QuantumCircuit(1, 1, name="only")
    qc.measure(0, 0)
    save_dataset(tmp_path / "ds", [qc])

    def _broken(handle):

        raise ValueError("bad header")

    monkeypatch.setattr(qpy, "load", _broken)
    with pytest.raises(ValueError, match=r"index 0 \('only'\).*bad header"):
        load_dataset(tmp_path / "ds").load_circuits()
