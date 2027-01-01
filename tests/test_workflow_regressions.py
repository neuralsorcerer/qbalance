# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import errno
import json
import os
import stat
import subprocess
import sys
from copy import copy
from dataclasses import replace
from importlib.metadata import entry_points
from math import nextafter, pi
from operator import add, sub
from textwrap import dedent
from types import ModuleType, SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, qpy, transpile
from qiskit.circuit import Measure, Parameter
from qiskit.circuit.library import (
    CXGate,
    DiagonalGate,
    QFTGate,
    RXGate,
    RZGate,
    SXGate,
    UCRXGate,
    UnitaryGate,
    XGate,
    ZGate,
)
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.transpiler import CouplingMap, InstructionDurations, Target
from qiskit.transpiler.preset_passmanagers import builtin_plugins
from qiskit.transpiler.preset_passmanagers.builtin_plugins import (
    AlapSchedulingPassManager,
    BasisTranslatorPassManager,
    UnitarySynthesisPassManager,
)
from stevedore import ExtensionManager

from qbalance.benchmarking import matrix
from qbalance.cache import CacheEntry, load_compiled_ensemble, save_compiled
from qbalance.dataset import DATASET_INDEX, CircuitDataset, CircuitRecord, save_dataset
from qbalance.errors import QBalanceError
from qbalance.execution.ensemble import EnsembleRun
from qbalance.objectives import Objective
from qbalance.reports.common import failed_trials
from qbalance.strategies import Strategy, StrategySpec
from qbalance.workflow import workload


def test_empty_workload_does_not_warn_about_the_default_objective(tmp_path, caplog):
    dataset = save_dataset(tmp_path / "empty", [])
    with caplog.at_level("WARNING", logger=workload.__name__):
        balanced = (
            workload.Workload.from_dataset(dataset)
            .set_target("fake:generic:2")
            .adjust()
        )

    assert balanced.selections == {}
    assert "Objective term" not in caplog.text


def test_adjust_accepts_sequence_protocol_for_explicit_strategies(tmp_path):
    candidate = StrategySpec(optimization_level=0)

    class StrategySequence:
        def __getitem__(self, index):
            return (candidate,)[index]

    circuit = QuantumCircuit(1, name="probe")
    circuit.x(0)
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    work = workload.Workload.from_dataset(dataset).set_target("fake:generic:2")
    result = work.adjust(
        strategies=StrategySequence(), objective={"depth": 1}, cache_root=tmp_path
    )
    assert result.selections["probe"].spec == candidate


def test_adjust_reports_an_invalid_unhashable_search_mode(tmp_path):
    dataset = save_dataset(tmp_path / "dataset", [])
    work = workload.Workload.from_dataset(dataset).set_target("fake:generic:2")
    with pytest.raises(ValueError, match="search must be"):
        work.adjust(search=["grid"])


@pytest.mark.parametrize("num_twirls", [1, 2])
def test_workload_does_not_score_when_cached_twirls_are_incomplete(
    tmp_path, num_twirls
):
    pytest.importorskip("qiskit_aer")
    circuit = QuantumCircuit(1, 1, name="measured")
    circuit.x(0)
    circuit.measure(0, 0)
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    work = workload.Workload.from_dataset(dataset).set_target("aer:simulator")
    candidate = StrategySpec(measurement_twirling=True, num_twirls=num_twirls)
    cache_root = tmp_path / "cache"

    def run():
        return (
            work.adjust(
                strategies=[candidate],
                objective={"raw_parity_expval": 1},
                execute=True,
                shots=16,
                cache_root=cache_root,
            )
            .selections["measured"]
            .metrics
        )

    cold = run()
    assert cold["raw_parity_expval"] == -1.0
    (metadata,) = [
        path
        for path in cache_root.rglob("meta.json")
        if json.loads(path.read_bytes())[1]["measurement_flip_map"]
    ]
    if num_twirls == 1:
        stored = json.loads(metadata.read_bytes())
        stored[1].pop("measurement_flip_maps")
        stored[1].pop("measurement_flip_map")
        metadata.write_text(json.dumps(stored), encoding="utf-8")
    else:
        # A valid single-instance cache artifact can still be incomplete for
        # a strategy that requested two.
        entry = CacheEntry(metadata.parent.name, metadata.parent)
        hit = load_compiled_ensemble(entry)
        assert hit is not None
        instances, metrics = hit
        metrics["twirl_instances"] = 1
        metrics["measurement_flip_maps"] = metrics["measurement_flip_maps"][:1]
        save_compiled(entry, instances[:1], metrics)

    warm = run()
    assert warm["raw_parity_expval"] == cold["raw_parity_expval"]
    assert warm["twirl_instances"] == num_twirls
    assert warm["measurement_flip_maps"] == cold["measurement_flip_maps"]


@pytest.mark.parametrize("damage", ["disabled", "idle-slot", "missing-flips"])
def test_workload_rejects_cached_flips_that_do_not_match_the_requested_trial(
    tmp_path, damage
):
    pytest.importorskip("qiskit_aer")
    twirling = damage != "disabled"
    circuit = QuantumCircuit(1, 2, name="measured")
    circuit.x(0)
    circuit.measure(0, 0)
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    work = workload.Workload.from_dataset(dataset).set_target("aer:simulator")
    spec = StrategySpec(
        optimization_level=1, routing_method="sabre", measurement_twirling=twirling
    )
    cache_root = tmp_path / "cache"

    def run():
        balanced = work.adjust(
            strategies=[spec],
            objective={"raw_parity_expval": 1},
            execute=True,
            shots=8,
            cache_root=cache_root,
        )
        return balanced.selections["measured"].metrics

    cold = run()
    assert cold["raw_parity_expval"] == -1.0
    (metadata,) = [
        path
        for path in cache_root.rglob("meta.json")
        if bool(json.loads(path.read_bytes())[1]["measurement_flip_map"]) is twirling
    ]
    if damage == "missing-flips":
        # A valid JSON edit changes only the sidecar and leaves its digest intact.
        stored = json.loads(metadata.read_bytes())
        wrong = {}
        stored[1]["measurement_flip_map"] = wrong
        stored[1]["measurement_flip_maps"] = [wrong]
        metadata.write_text(json.dumps(stored), encoding="utf-8")
    else:
        # Write a valid cache artifact whose flips are incompatible with this trial.
        entry = CacheEntry(metadata.parent.name, metadata.parent)
        hit = load_compiled_ensemble(entry)
        assert hit is not None
        instances, metrics = hit
        wrong = {"1" if twirling else "0": 1}
        metrics["measurement_flip_map"] = wrong
        metrics["measurement_flip_maps"] = [wrong]
        save_compiled(entry, instances, metrics)

    warm = run()

    assert warm["raw_parity_expval"] == cold["raw_parity_expval"]
    assert warm["measurement_flip_maps"] == cold["measurement_flip_maps"]
    assert json.loads(metadata.read_bytes())[1]["measurement_flip_map"] != wrong


def test_workload_export_rejects_colliding_json_flip_map_keys(tmp_path):
    circuit = QuantumCircuit(1, 1, name="q")
    circuit.measure(0, 0)
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    selected = Strategy(StrategySpec(), {"measurement_flip_map": {0: 1}})
    balanced = workload.BalancedWorkload(dataset, "fake:generic:2", {"q": selected})
    output = tmp_path / "balanced"
    balanced.save(output)

    selected.metrics["measurement_flip_map"]["0"] = 0
    with pytest.raises(ValueError, match="Duplicate key '0'"):
        balanced.save(output, overwrite=True)
    restored = workload.load_balanced_workload(output)
    assert restored.selections["q"].metrics["measurement_flip_map"] == {0: 1}


@pytest.mark.parametrize(
    ("other_key", "duplicate"),
    [("\U0001f600", True), ("\ue000", False)],
    ids=["duplicate-key", "key-order"],
)
def test_workload_export_normalizes_index_metadata(tmp_path, other_key, duplicate):
    dataset = save_dataset(tmp_path / "dataset", [QuantumCircuit(1, name="q")])
    selection = Strategy(StrategySpec(), {"depth": 1})
    balanced = workload.BalancedWorkload(dataset, "fake:generic:2", {"q": selection})
    output = tmp_path / "balanced"
    balanced.save(output)
    previous_results = (output / "results.json").read_bytes()

    dataset.records[0].metadata["labels"] = {
        "\ud83d\ude00": "surrogates",
        other_key: "second key",
    }
    if duplicate:
        with pytest.raises(ValueError, match="Duplicate key"):
            balanced.save(output, overwrite=True)
        assert (output / "results.json").read_bytes() == previous_results
        assert workload.load_balanced_workload(output).dataset.records[0].metadata == {}
    else:
        balanced.save(output, overwrite=True)
        restored = workload.load_balanced_workload(output)
        assert restored.dataset.records[0].metadata == {
            "labels": {"\U0001f600": "surrogates", other_key: "second key"}
        }


def test_workload_export_normalizes_circuit_names(tmp_path):
    circuit = QuantumCircuit(1, name="input")
    circuit.x(0)
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    name = "\ud83d\ude00"
    dataset.records[0].name = name
    work = workload.Workload.from_dataset(dataset).set_target("fake:generic:2")
    balanced = work.adjust(
        strategies=[StrategySpec(optimization_level=0)],
        objective={"depth": 1},
        cache_root=tmp_path / "cache",
    )
    assert balanced.selections[name].metrics["depth"] == 1

    output = tmp_path / "balanced"
    balanced.save(output)
    replay = workload.load_balanced_workload(output)

    decoded_name = "\U0001f600"
    assert replay.dataset.names() == [decoded_name]
    assert replay.dataset.load_circuits() == [circuit]
    assert replay.selections[decoded_name] == balanced.selections[name]
    assert replay.baseline_metrics[decoded_name] == balanced.baseline_metrics[name]
    assert replay.evaluation_history[decoded_name] == balanced.evaluation_history[name]


def test_workload_rejects_dataset_names_that_collide_in_json(tmp_path, monkeypatch):
    dataset = save_dataset(
        tmp_path / "dataset",
        [QuantumCircuit(1, name="first"), QuantumCircuit(1, name="second")],
    )
    dataset.records[0].name = "\ud83d\ude00"
    dataset.records[1].name = "\U0001f600"
    work = workload.Workload.from_dataset(dataset).set_target("fake:generic:2")

    def unexpected_backend(_spec):
        pytest.fail("Ambiguous circuit names should fail before backend resolution.")

    monkeypatch.setattr(workload, "resolve_backend", unexpected_backend)
    with pytest.raises(ValueError, match="Duplicate key"):
        work.adjust(strategies=[StrategySpec()])


@pytest.mark.parametrize(
    ("field", "bad_results", "message"),
    [
        ("selections", {}, "missing dataset circuits: q"),
        (
            "selections",
            {"outside": Strategy(StrategySpec(), {"depth": 1})},
            "selections reference circuits not present in dataset: outside",
        ),
        (
            "baseline_metrics",
            {"outside": {"depth": 1}},
            "baseline metrics reference circuits not present in dataset: outside",
        ),
        (
            "evaluation_history",
            {"outside": []},
            "evaluation history references circuits not present in dataset: outside",
        ),
    ],
)
def test_workload_export_preserves_previous_results_with_invalid_circuit_references(
    tmp_path, field, bad_results, message
):
    dataset = save_dataset(tmp_path / "dataset", [QuantumCircuit(1, name="q")])
    selection = Strategy(StrategySpec(), {"depth": 1})
    balanced = workload.BalancedWorkload(dataset, "fake:generic:2", {"q": selection})
    output = tmp_path / "balanced"
    balanced.save(output)
    previous_results = (output / "results.json").read_bytes()

    setattr(balanced, field, bad_results)
    with pytest.raises(ValueError, match=message):
        balanced.save(output, overwrite=True)

    assert (output / "results.json").read_bytes() == previous_results
    assert workload.load_balanced_workload(output).selections == {"q": selection}


@pytest.mark.parametrize(
    ("invalid_name", "message"),
    [("first", "duplicate circuit name"), ("", "invalid name")],
)
def test_workload_rejects_invalid_dataset_names(
    tmp_path, monkeypatch, invalid_name, message
):
    first = QuantumCircuit(1, name="first")
    first.x(0)
    second = QuantumCircuit(1, name="second")
    second.h(0)
    dataset = save_dataset(tmp_path / "dataset", [first, second])
    selection = Strategy(StrategySpec(), {"depth": 1})
    balanced = workload.BalancedWorkload(
        dataset,
        "fake:generic:2",
        {"first": selection, "second": selection},
    )
    destination = tmp_path / "balanced"
    balanced.save(destination)

    dataset.records[1].name = invalid_name
    balanced.selections[invalid_name] = balanced.selections.pop("second")
    work = workload.Workload.from_dataset(dataset).set_target("fake:generic:2")

    def unexpected_backend(_spec):
        pytest.fail("A malformed dataset should fail before backend resolution.")

    monkeypatch.setattr(workload, "resolve_backend", unexpected_backend)
    with pytest.raises(ValueError, match=message):
        work.adjust(strategies=[StrategySpec()])
    with pytest.raises(ValueError, match=message):
        balanced.save(destination, overwrite=True)

    restored = workload.load_balanced_workload(destination)
    assert restored.dataset.names() == ["first", "second"]
    assert restored.dataset.load_circuits() == [first, second]


@pytest.mark.parametrize("which_file", ["index", "circuit"])
def test_outputs_cannot_replace_an_input_dataset_file(tmp_path, which_file):
    dataset = save_dataset(tmp_path / "dataset", [QuantumCircuit(1, name="q")])
    filename = DATASET_INDEX if which_file == "index" else dataset.records[0].artifact
    destination = dataset.root / filename
    original = destination.read_bytes()

    with pytest.raises(ValueError, match="source dataset"):
        matrix.run_matrix(
            dataset.root, ["fake:generic:2"], [StrategySpec()], destination
        )
    balanced = workload.BalancedWorkload(dataset, "fake:generic:2", {})
    with pytest.raises(ValueError, match="source dataset"):
        balanced.to_download(destination, overwrite=True)
    assert destination.read_bytes() == original


def test_loading_a_balanced_workload_detects_replacement_between_reads(
    tmp_path, monkeypatch
):
    older = QuantumCircuit(1, name="same")
    older.x(0)
    newer = QuantumCircuit(1, name="same")
    newer.h(0)
    first = workload.BalancedWorkload(
        save_dataset(tmp_path / "older", [older]),
        "fake:generic:2",
        {"same": Strategy(StrategySpec(optimization_level=1), {})},
    )
    second = workload.BalancedWorkload(
        save_dataset(tmp_path / "newer", [newer]),
        "fake:generic:2",
        {"same": Strategy(StrategySpec(optimization_level=2), {})},
    )
    output = tmp_path / "balanced"
    first.save(output)
    load_json = workload.load_json

    def load_results_then_replace(path):
        payload = load_json(path)
        if path == output / "results.json":
            second.save(output, overwrite=True)
        return payload

    with monkeypatch.context() as patch:
        patch.setattr(workload, "load_json", load_results_then_replace)
        with pytest.raises(ValueError, match="Balanced workload directory.*changed"):
            workload.load_balanced_workload(output)

    result = workload.load_balanced_workload(output)
    assert result.selections["same"].spec.optimization_level == 2
    assert result.dataset.load_circuits()[0] == newer


def test_loading_a_relative_workload_keeps_its_original_source(tmp_path, monkeypatch):
    launched = tmp_path / "launch"
    elsewhere = tmp_path / "elsewhere"
    for base, name, depth in ((launched, "initial", 1), (elsewhere, "alternate", 2)):
        circuit = QuantumCircuit(1, name=name)
        circuit.x(0)
        dataset = save_dataset(base / "source", [circuit])
        balanced = workload.BalancedWorkload(
            dataset,
            "fake:generic:2",
            {name: Strategy(StrategySpec(), {"depth": depth})},
        )
        balanced.save(base / "bundle")
    read_results = workload.load_json

    def read_results_then_change_directory(path):
        payload = read_results(path)
        monkeypatch.chdir(elsewhere)
        return payload

    monkeypatch.chdir(launched)
    monkeypatch.setattr(workload, "load_json", read_results_then_change_directory)

    restored = workload.load_balanced_workload("bundle")

    assert restored.dataset.root.samefile(launched / "bundle" / "dataset")
    assert restored.dataset.load_circuits()[0].name == "initial"
    assert restored.selections["initial"].metrics["depth"] == 1


@pytest.mark.parametrize("artifact_format", ["qpy", "qasm"])
def test_adjusted_workload_rejects_changed_legacy_artifact(tmp_path, artifact_format):
    source = tmp_path / "source"
    source.mkdir()
    artifact = source / f"circuit.{artifact_format}"

    def write_artifact(circuit):
        if artifact_format == "qpy":
            with artifact.open("wb") as handle:
                qpy.dump(circuit, handle)
        else:
            from qiskit import qasm2

            artifact.write_text(qasm2.dumps(circuit), encoding="ascii")

    original = QuantumCircuit(1, name="circuit")
    original.x(0)
    changed = QuantumCircuit(1, name="circuit")
    changed.id(0)
    write_artifact(original)
    dataset = CircuitDataset(
        source, [CircuitRecord("circuit", artifact.name, artifact_format)]
    )
    balanced = (
        workload.Workload.from_dataset(dataset)
        .set_target("fake:generic:2")
        .adjust(
            strategies=[StrategySpec(optimization_level=0)],
            objective={"depth": 1},
            cache_root=tmp_path / "cache",
        )
    )
    output = tmp_path / "balanced"
    balanced.save(output)

    write_artifact(changed)
    with pytest.raises(ValueError, match="file changed after evaluation"):
        balanced.save(output, overwrite=True)

    restored = workload.load_balanced_workload(output)
    assert restored.dataset.load_circuits()[0].data[0].operation.name == "x"


def test_adjusted_workload_exports_the_evaluated_qasm_include(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    artifact = source / "circuit.qasm"
    artifact.write_text(
        'OPENQASM 2.0; include "qelib1.inc"; include "local.inc";'
        "qreg q[1]; custom q[0];",
        encoding="ascii",
    )
    include = source / "local.inc"
    include.write_text("gate custom q { x q; }", encoding="ascii")
    dataset = CircuitDataset(source, [CircuitRecord("circuit", artifact.name, "qasm")])
    balanced = (
        workload.Workload.from_dataset(dataset)
        .set_target("fake:generic:2")
        .adjust(
            strategies=[StrategySpec(optimization_level=0)],
            objective={"depth": 1},
            cache_root=tmp_path / "cache",
        )
    )

    include.write_text("gate custom q { id q; }", encoding="ascii")
    output = tmp_path / "balanced"
    balanced.save(output)
    restored = workload.load_balanced_workload(output)
    assert restored.dataset.records[0].format == "qpy"
    assert (
        restored.dataset.load_circuits()[0]
        .data[0]
        .operation.definition.data[0]
        .operation.name
        == "x"
    )


def test_workload_keeps_the_original_records_when_source_view_is_edited(tmp_path):
    original = QuantumCircuit(1, name="same")
    original.x(0)
    updated = QuantumCircuit(1, name="same")
    updated.h(0)
    source = save_dataset(tmp_path / "source", [original])
    alternate = save_dataset(tmp_path / "alternate", [updated])
    source.records[0].metadata["details"] = {"label": "evaluated"}
    balanced = (
        workload.Workload.from_dataset(source)
        .set_target("fake:generic:2")
        .adjust(
            strategies=[StrategySpec(optimization_level=0)],
            objective={"depth": 1},
            cache_root=tmp_path / "cache",
        )
    )

    replacement = source.root / "different.qpy"
    replacement.write_bytes(
        (alternate.root / alternate.records[0].artifact).read_bytes()
    )
    source.records[0].metadata["details"]["label"] = "edited"
    source.records[0] = replace(alternate.records[0], artifact=replacement.name)

    output = tmp_path / "balanced"
    balanced.save(output)
    restored = workload.load_balanced_workload(output)
    assert restored.dataset.load_circuits() == [original]
    assert restored.dataset.records[0].metadata["details"] == {"label": "evaluated"}


@pytest.mark.parametrize("reloaded", [False, True], ids=["adjusted", "reloaded"])
@pytest.mark.parametrize("edit", ["artifact", "schedule"])
def test_workload_save_rejects_an_edited_evaluated_record(tmp_path, reloaded, edit):
    original = QuantumCircuit(1, name="same")
    original.x(0)
    if edit == "schedule":
        original._op_start_times = [0]
        original._duration = 8
        original._unit = "dt"
    dataset = save_dataset(tmp_path / "source", [original])
    balanced = (
        workload.Workload.from_dataset(dataset)
        .set_target("fake:generic:2")
        .adjust(
            strategies=[StrategySpec(optimization_level=0)],
            objective={"depth": 1},
            cache_root=tmp_path / "cache",
        )
    )
    if reloaded:
        snapshot = tmp_path / "snapshot"
        balanced.save(snapshot)
        balanced = workload.load_balanced_workload(snapshot)
    balanced.dataset.records[0].metadata["note"] = "added after adjustment"
    output = tmp_path / "balanced"
    balanced.save(output)

    if edit == "artifact":
        updated = QuantumCircuit(1, name="same")
        updated.h(0)
        updated.z(0)
        alternate = save_dataset(tmp_path / "alternate", [updated])
        replacement = balanced.dataset.root / "different.qpy"
        replacement.write_bytes(
            (alternate.root / alternate.records[0].artifact).read_bytes()
        )
        balanced.dataset.records[0] = replace(
            alternate.records[0], artifact=replacement.name
        )
        message = "QPY file does not match its dataset digest"
    else:
        balanced.dataset.records[0].schedule["duration"] = 12
        message = "schedule changed after evaluation"

    with pytest.raises(ValueError, match=message):
        balanced.save(output, overwrite=True)

    restored = workload.load_balanced_workload(output)
    assert restored.selections["same"].metrics["depth"] == 1
    assert restored.dataset.load_circuits() == [original]
    assert restored.dataset.records[0].schedule == dataset.records[0].schedule
    assert restored.dataset.records[0].metadata["note"] == "added after adjustment"


@pytest.mark.parametrize("edit", ["schedule", "selections"])
def test_workload_save_uses_one_snapshot_during_copy(tmp_path, monkeypatch, edit):
    circuit = QuantumCircuit(1, name="timed")
    circuit.x(0)
    circuit._op_start_times = [0]
    circuit._duration = 8
    circuit._unit = "dt"
    dataset = save_dataset(tmp_path / "source", [circuit])
    balanced = (
        workload.Workload.from_dataset(dataset)
        .set_target("fake:generic:2")
        .adjust(
            strategies=[StrategySpec(optimization_level=0)],
            objective={"depth": 1},
            cache_root=tmp_path / "cache",
        )
    )
    destination = tmp_path / "balanced"
    balanced.save(destination)
    expected_results = (destination / "results.json").read_bytes()
    expected_summary = (destination / "summary.txt").read_bytes()

    copy2 = workload.shutil.copy2

    def copy_then_edit(source, target):
        copied = copy2(source, target)
        if edit == "schedule":
            balanced.dataset.records[0].schedule["duration"] = 12
        else:
            balanced.selections.clear()
        return copied

    monkeypatch.setattr(workload.shutil, "copy2", copy_then_edit)
    balanced.save(destination, overwrite=True)

    replay = workload.load_balanced_workload(destination)
    assert replay.dataset.records[0].schedule["duration"] == 8
    assert replay.selections["timed"].metrics["depth"] == 1
    assert (destination / "results.json").read_bytes() == expected_results
    assert (destination / "summary.txt").read_bytes() == expected_summary


@pytest.mark.parametrize("archive", [False, True], ids=["directory", "archive"])
@pytest.mark.parametrize(
    "redirect_source", [False, True], ids=["stable-source", "redirected-source"]
)
def test_workload_publication_protects_a_late_dataset_file(
    tmp_path, monkeypatch, archive, redirect_source
):
    circuit = QuantumCircuit(1, name="q")
    circuit.x(0)
    dataset = save_dataset(tmp_path / "source", [circuit])
    workload_dataset = dataset
    if redirect_source:
        replacement = save_dataset(tmp_path / "replacement", [circuit])
        alias = tmp_path / "source-alias"
        try:
            alias.symlink_to(dataset.root, target_is_directory=True)
        except OSError:
            pytest.skip("directory symlinks are unavailable")
        workload_dataset = workload.load_dataset(alias)
    balanced = workload.BalancedWorkload(
        workload_dataset, "fake:generic:2", {"q": Strategy(StrategySpec(), {})}
    )
    artifact = dataset.root / dataset.records[0].artifact
    output = tmp_path / ("balanced.zip" if archive else "balanced")
    if not archive:
        output.mkdir()
    moved = output if archive else output / artifact.name

    def move_artifact():
        artifact.rename(moved)
        try:
            artifact.symlink_to(moved)
        except OSError:
            pytest.skip("file symlinks are not available")
        if redirect_source:
            alias.unlink()
            alias.symlink_to(replacement.root, target_is_directory=True)

    if archive:
        original_write = workload._write_archive_member

        def write_then_move(bundle, path, root):
            original_write(bundle, path, root)
            if path.name == "results.json":
                move_artifact()

        monkeypatch.setattr(workload, "_write_archive_member", write_then_move)
    else:
        original_write_to = balanced._write_to

        def write_to_then_move(path):
            published = original_write_to(path)
            move_artifact()
            return published

        monkeypatch.setattr(balanced, "_write_to", write_to_then_move)

    publish = balanced.to_download if archive else balanced.save
    with pytest.raises(ValueError, match="source dataset"):
        publish(output, overwrite=True)
    assert dataset.load_circuits()[0] == circuit


@pytest.mark.parametrize(
    ("archive", "prior_output"),
    [(False, False), (False, True), (True, False)],
    ids=["new-directory", "existing-directory", "archive"],
)
def test_workload_publication_does_not_fill_a_dangling_dataset_link(
    tmp_path, monkeypatch, archive, prior_output
):
    circuit = QuantumCircuit(1, name="input")
    circuit.x(0)
    dataset = save_dataset(tmp_path / "source", [circuit])
    artifact = dataset.root / dataset.records[0].artifact
    original = artifact.read_bytes()
    balanced = workload.BalancedWorkload(
        dataset, "fake:generic:2", {"input": Strategy(StrategySpec(), {})}
    )
    output = tmp_path / ("balanced.zip" if archive else "balanced")
    if prior_output:
        output.mkdir()
        (output / "previous").write_bytes(b"previous output")
    target = output if archive else output / "results.json"
    moved = tmp_path / "moved.qpy"

    def make_dangling_source_link():
        artifact.rename(moved)
        try:
            artifact.symlink_to(target)
        except OSError:
            pytest.skip("file symlinks are not available")

    if archive:
        original_write = workload._write_archive_member

        def write_then_move(bundle, path, root):
            original_write(bundle, path, root)
            if path.name == "summary.txt":
                make_dangling_source_link()

        monkeypatch.setattr(workload, "_write_archive_member", write_then_move)
    else:
        original_write_to = balanced._write_to

        def write_to_then_move(path):
            published = original_write_to(path)
            make_dangling_source_link()
            return published

        monkeypatch.setattr(balanced, "_write_to", write_to_then_move)

    publish = balanced.to_download if archive else balanced.save
    with pytest.raises(ValueError, match="source dataset"):
        publish(output, overwrite=prior_output)

    assert artifact.is_symlink() and not artifact.exists()
    assert moved.read_bytes() == original
    if prior_output:
        assert list(output.iterdir()) == [output / "previous"]
        assert (output / "previous").read_bytes() == b"previous output"
    else:
        assert not output.exists()


@pytest.mark.parametrize("overwrite", [False, True])
def test_workload_archive_keeps_its_destination_if_output_alias_moves(
    tmp_path, monkeypatch, overwrite
):
    active = tmp_path / "active"
    redirected = tmp_path / "redirected"
    active.mkdir()
    redirected.mkdir()
    alias = tmp_path / "downloads"
    try:
        alias.symlink_to(active, target_is_directory=True)
    except OSError:
        pytest.skip("directory symlinks are unavailable")

    archive = active / "balanced.zip"
    if overwrite:
        archive.write_bytes(b"previous archive")
    other_archive = redirected / archive.name
    other_archive.write_bytes(b"unrelated archive")
    circuit = QuantumCircuit(1, name="q")
    circuit.x(0)
    dataset = save_dataset(tmp_path / "source", [circuit])
    balanced = workload.BalancedWorkload(
        dataset, "fake:generic:2", {"q": Strategy(StrategySpec(), {})}
    )
    save = balanced.save

    def save_and_redirect(destination, **kwargs):
        save(destination, **kwargs)
        alias.unlink()
        alias.symlink_to(redirected, target_is_directory=True)

    monkeypatch.setattr(balanced, "save", save_and_redirect)

    published = balanced.to_download(alias / archive.name, overwrite=overwrite)

    assert published.samefile(archive)
    with ZipFile(published) as bundle:
        assert bundle.testzip() is None
        assert "results.json" in bundle.namelist()
    assert set(active.iterdir()) == {archive}
    assert other_archive.read_bytes() == b"unrelated archive"


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX path traversal")
def test_workload_archive_keeps_invalid_traversal_in_the_requested_directory(tmp_path):
    dataset = save_dataset(tmp_path / "source", [])
    balanced = workload.BalancedWorkload(dataset, "fake:generic:2", {})
    regular = tmp_path / "file"
    regular.touch()
    unused = tmp_path / "unused"

    with pytest.raises(NotADirectoryError):
        balanced.to_download(regular / ".." / unused.name / "balanced.zip")

    assert not unused.exists()


def test_workload_export_preserves_previous_output_during_dataset_replacement(
    tmp_path, monkeypatch
):
    names = ("first", "second")
    original = [QuantumCircuit(1, name=name) for name in names]
    replacement = [QuantumCircuit(1, name=name) for name in names]
    for circuit in original:
        circuit.x(0)
    for circuit in replacement:
        circuit.h(0)
    source = save_dataset(tmp_path / "source", original)
    balanced = workload.BalancedWorkload(
        source,
        "fake:generic:2",
        {name: Strategy(StrategySpec(), {}) for name in names},
    )
    destination = tmp_path / "balanced"
    balanced.save(destination)
    previous = workload.shutil.copy2

    def replace_after_first_copy(src, dst):
        copied = previous(src, dst)
        if src == source.root / source.records[0].artifact:
            save_dataset(source.root, replacement, overwrite=True)
        return copied

    monkeypatch.setattr(workload.shutil, "copy2", replace_after_first_copy)
    with pytest.raises(ValueError, match="Dataset directory.*changed"):
        balanced.save(destination, overwrite=True)

    assert (
        workload.load_balanced_workload(destination).dataset.load_circuits() == original
    )
    assert not list(tmp_path.glob(".qbalance-*"))


@pytest.mark.parametrize("archive", [False, True], ids=["directory", "archive"])
def test_workload_export_keeps_one_unindexed_source_directory(
    tmp_path, monkeypatch, archive
):
    names = ("first", "second")
    original = [QuantumCircuit(1, name=name) for name in names]
    alternate = [QuantumCircuit(1, name=name) for name in names]
    for circuit in original:
        circuit.x(0)
    for circuit in alternate:
        circuit.h(0)
    source = save_dataset(tmp_path / "source", original)
    replacement = save_dataset(tmp_path / "replacement", alternate)
    alias = tmp_path / "alias"
    try:
        alias.symlink_to(source.root, target_is_directory=True)
    except (NotImplementedError, OSError):
        pytest.skip("directory symlinks are unavailable")

    dataset = CircuitDataset(
        alias,
        [
            CircuitRecord(record.name, record.artifact, "qpy")
            for record in source.records
        ],
    )
    balanced = workload.BalancedWorkload(
        dataset,
        "fake:generic:2",
        {name: Strategy(StrategySpec(), {}) for name in names},
    )
    copy2 = workload.shutil.copy2

    def copy_then_retarget(src, dest):
        copied = copy2(src, dest)
        if src.name == source.records[0].artifact:
            alias.unlink()
            alias.symlink_to(replacement.root, target_is_directory=True)
        return copied

    monkeypatch.setattr(workload.shutil, "copy2", copy_then_retarget)
    destination = tmp_path / "balanced"
    if archive:
        with ZipFile(balanced.to_download(destination.with_suffix(".zip"))) as bundle:
            bundle.extractall(destination)
    else:
        balanced.save(destination)

    assert alias.samefile(replacement.root)
    assert balanced.dataset.root == alias
    assert (
        workload.load_balanced_workload(destination).dataset.load_circuits() == original
    )


@pytest.mark.parametrize("redirect_from", ["strategy-iterator", "backend-factory"])
def test_workload_exports_evaluated_source_after_unindexed_alias_moves(
    tmp_path, monkeypatch, redirect_from
):
    circuit = QuantumCircuit(1, name="trial")
    circuit.x(0)
    source = save_dataset(tmp_path / "source", [circuit])
    replacement = save_dataset(
        tmp_path / "replacement", [QuantumCircuit(1, name="trial")]
    )
    alias = tmp_path / "alias"
    try:
        alias.symlink_to(source.root, target_is_directory=True)
    except (NotImplementedError, OSError):
        pytest.skip("directory symlinks are unavailable")
    dataset = CircuitDataset(
        alias, [CircuitRecord("trial", source.records[0].artifact, "qpy")]
    )

    def redirect_source():
        alias.unlink()
        alias.symlink_to(replacement.root, target_is_directory=True)

    def candidates():
        if redirect_from == "strategy-iterator":
            redirect_source()
        yield StrategySpec()

    if redirect_from == "backend-factory":
        resolve_backend = workload.resolve_backend

        def resolve_after_redirect(spec):
            redirect_source()
            return resolve_backend(spec)

        monkeypatch.setattr(workload, "resolve_backend", resolve_after_redirect)

    balanced = (
        workload.Workload.from_dataset(dataset)
        .set_target("fake:generic:2")
        .adjust(
            objective={"depth": 1},
            strategies=candidates(),
            cache_root=tmp_path / "cache",
        )
    )

    assert alias.samefile(replacement.root)
    assert dataset.root == alias
    assert balanced.dataset.root.samefile(source.root)
    assert balanced.selections["trial"].metrics["depth"] == circuit.depth()
    with pytest.raises(ValueError, match="source dataset"):
        balanced.save(source.root, overwrite=True)
    destination = tmp_path / "balanced"
    balanced.save(destination)
    assert workload.load_balanced_workload(destination).dataset.load_circuits() == [
        circuit
    ]


def test_empty_exception_message_is_reported_as_a_failed_trial(tmp_path, monkeypatch):
    dataset = save_dataset(tmp_path / "dataset", [QuantumCircuit(1, name="q")])

    def fail(*args, **kwargs):
        raise TimeoutError()

    monkeypatch.setattr(workload, "_compile_cached", fail)
    monkeypatch.setattr(matrix, "compile_ensemble", fail)
    with pytest.raises(QBalanceError, match="compile_failed.*TimeoutError"):
        workload.Workload.from_dataset(dataset).set_target("fake:generic:2").adjust(
            strategies=[StrategySpec()]
        )
    path = matrix.run_matrix(
        dataset.root, ["fake:generic:2"], [StrategySpec()], tmp_path / "matrix.json"
    )
    metrics = json.loads(path.read_text(encoding="utf-8"))["results"][0]["metrics"]
    assert metrics == {"compile_error": "TimeoutError"}


def test_matrix_resolves_every_backend_before_starting_trials(tmp_path, monkeypatch):
    dataset = save_dataset(tmp_path / "dataset", [QuantumCircuit(1, name="q")])
    trials = []

    def record_trial(*args, **options):
        trials.append(args)
        return {}

    monkeypatch.setattr(matrix, "_evaluate_trial", record_trial)

    with pytest.raises(QBalanceError, match="Unknown backend kind"):
        matrix.run_matrix(
            dataset.root,
            ["fake:generic:2", "unknown-backend"],
            [StrategySpec()],
            tmp_path / "matrix.json",
            execute=True,
        )

    assert not trials
    assert not (tmp_path / "matrix.json").exists()


@pytest.mark.parametrize(
    "shape, expected",
    [
        ("list", [0, 2, 0]),
        ("strategies", [0, 2, 0]),
        ("results", [0, 2]),
        ("selections", [0, 2]),
    ],
)
def test_matrix_cli_preserves_repeats_only_in_explicit_lists(tmp_path, shape, expected):
    from typer.testing import CliRunner

    from qbalance.cli import app

    circuit = QuantumCircuit(2, name="q")
    circuit.h(0)
    circuit.cx(0, 1)
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    specs = [{"optimization_level": level} for level in (0, 2, 0)]
    payloads = {
        "list": specs,
        "strategies": {"strategies": specs},
        "results": {"results": [{"strategy": spec} for spec in specs]},
        "selections": {
            "selections": {f"q{i}": {"spec": spec} for i, spec in enumerate(specs)}
        },
    }
    strategy_path = tmp_path / "strategies.json"
    strategy_path.write_text(json.dumps(payloads[shape]), encoding="utf-8")
    out = tmp_path / "matrix.json"
    result = CliRunner().invoke(
        app,
        [
            "matrix",
            str(dataset.root),
            "-b",
            "fake:generic:2",
            "--strategies",
            str(strategy_path),
            "-o",
            str(out),
        ],
    )

    assert result.exit_code == 0, result.output or str(result.exception)
    rows = json.loads(out.read_bytes())["results"]
    assert [row["strategy"]["optimization_level"] for row in rows] == expected
    assert all("compile_error" not in row["metrics"] for row in rows)


@pytest.mark.parametrize("through_symlink", [False, True])
def test_matrix_final_publication_protects_a_new_dataset_artifact(
    tmp_path, monkeypatch, through_symlink
):
    original = QuantumCircuit(1, name="first")
    original.x(0)
    second = QuantumCircuit(1, name="second")
    second.h(0)
    root = tmp_path / "dataset"
    save_dataset(root, [original])
    source = root
    if through_symlink:
        source = tmp_path / "alias"
        try:
            source.symlink_to(root, target_is_directory=True)
        except (NotImplementedError, OSError):
            pytest.skip("directory symlinks are not available")
    output = source / "second.qpy"
    evaluate = matrix._evaluate_trial

    def replace_dataset_after_trial(*args, **kwargs):
        metrics = evaluate(*args, **kwargs)
        save_dataset(root, [original, second], overwrite=True)
        return metrics

    monkeypatch.setattr(matrix, "_evaluate_trial", replace_dataset_after_trial)
    with pytest.raises(ValueError, match="belongs to the source dataset"):
        matrix.run_matrix(source, ["fake:generic:2"], [StrategySpec()], output)

    updated = workload.Workload.from_path(root).dataset
    assert updated.load_circuits() == [original, second]


@pytest.mark.parametrize("inside_source", [False, True])
def test_matrix_preserves_the_dataset_snapshot_at_publication(
    tmp_path, monkeypatch, inside_source
):
    original = QuantumCircuit(1, name="old")
    new = QuantumCircuit(1, name="new")
    root = tmp_path / "dataset"
    save_dataset(root, [original])
    output = (root if inside_source else tmp_path) / "matrix.json"
    evaluate = matrix._evaluate_trial

    def replace_dataset_after_trial(*args, **kwargs):
        metrics = evaluate(*args, **kwargs)
        save_dataset(root, [new], overwrite=True)
        return metrics

    monkeypatch.setattr(matrix, "_evaluate_trial", replace_dataset_after_trial)
    if inside_source:
        with pytest.raises(ValueError, match="Dataset directory.*changed"):
            matrix.run_matrix(root, ["fake:generic:2"], [StrategySpec()], output)
        assert not output.exists()
    else:
        assert (
            matrix.run_matrix(root, ["fake:generic:2"], [StrategySpec()], output)
            == output
        )
        assert json.loads(output.read_bytes())["results"][0]["circuit"] == "old"
    assert workload.Workload.from_path(root).dataset.load_circuits() == [new]


@pytest.mark.parametrize("output_in_replacement", [False, True])
def test_matrix_checks_source_boundaries_when_the_dataset_symlink_moves(
    tmp_path, monkeypatch, output_in_replacement
):
    original = save_dataset(tmp_path / "original", [QuantumCircuit(1, name="old")])
    replacement = save_dataset(
        tmp_path / "replacement", [QuantumCircuit(1, name="new")]
    )
    source = tmp_path / "source"
    try:
        source.symlink_to(original.root, target_is_directory=True)
    except (NotImplementedError, OSError):
        pytest.skip("directory symlinks are not available")

    output = (replacement if output_in_replacement else original).root / "matrix.json"
    output.write_bytes(b"original output")
    resolve_backend = matrix.resolve_backend

    def retarget_source(spec):
        backend = resolve_backend(spec)
        source.unlink()
        source.symlink_to(replacement.root, target_is_directory=True)
        return backend

    monkeypatch.setattr(matrix, "resolve_backend", retarget_source)

    with pytest.raises(ValueError, match="Dataset directory.*changed"):
        matrix.run_matrix(source, ["fake:generic:2"], [StrategySpec()], output)

    assert output.read_bytes() == b"original output"


@pytest.mark.parametrize("alias", ["symlink", "hardlink"])
def test_matrix_final_publication_protects_late_artifact_aliases(
    tmp_path, monkeypatch, alias
):
    circuit = QuantumCircuit(1, name="q")
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    artifact = dataset.root / dataset.records[0].artifact
    original = artifact.read_bytes()
    output = tmp_path / "matrix.json"
    evaluate = matrix._evaluate_trial

    def link_after_trial(*args, **kwargs):
        metrics = evaluate(*args, **kwargs)
        try:
            if alias == "symlink":
                output.symlink_to(artifact)
            else:
                os.link(artifact, output)
        except (NotImplementedError, OSError):
            pytest.skip(f"{alias} creation is not available")
        return metrics

    monkeypatch.setattr(matrix, "_evaluate_trial", link_after_trial)
    with pytest.raises(ValueError, match="belongs to the source dataset"):
        matrix.run_matrix(dataset.root, ["fake:generic:2"], [StrategySpec()], output)

    assert output.samefile(artifact)
    assert artifact.read_bytes() == original


def test_matrix_publishes_to_the_validated_output_directory(tmp_path, monkeypatch):
    dataset = save_dataset(tmp_path / "dataset", [QuantumCircuit(1, name="q")])
    artifact = dataset.root / dataset.records[0].artifact
    original = artifact.read_bytes()
    destination = tmp_path / "results"
    destination.mkdir()
    alias = tmp_path / "output"
    try:
        alias.symlink_to(destination, target_is_directory=True)
    except (NotImplementedError, OSError):
        pytest.skip("directory symlinks are not available")

    write = matrix.atomic_write_bytes

    def move_alias_before_writing(path, payload):
        alias.unlink()
        alias.symlink_to(dataset.root, target_is_directory=True)
        write(path, payload)

    monkeypatch.setattr(matrix, "atomic_write_bytes", move_alias_before_writing)

    matrix.run_matrix(
        dataset.root, ["fake:generic:2"], [StrategySpec()], alias / artifact.name
    )

    assert artifact.read_bytes() == original
    published = json.loads((destination / artifact.name).read_bytes())
    assert published["results"][0]["circuit"] == "q"


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX directory permissions")
def test_matrix_publishes_inside_dataset_under_readonly_parent(tmp_path):
    parent = tmp_path / "shared"
    circuit = QuantumCircuit(1, name="q")
    dataset = save_dataset(parent / "dataset", [circuit])
    artifact = dataset.root / dataset.records[0].artifact
    original = artifact.read_bytes()
    output = dataset.root / "matrix.json"
    previous_mode = stat.S_IMODE(parent.stat().st_mode)
    parent.chmod(0o500)
    try:
        assert (
            matrix.run_matrix(
                dataset.root, ["fake:generic:2"], [StrategySpec()], output
            )
            == output
        )
    finally:
        parent.chmod(previous_mode)

    assert json.loads(output.read_bytes())["results"][0]["circuit"] == "q"
    assert artifact.read_bytes() == original


def test_matrix_checks_the_output_parent_before_starting_trials(tmp_path, monkeypatch):
    dataset = save_dataset(tmp_path / "dataset", [QuantumCircuit(1, name="q")])
    occupied = tmp_path / "file.txt"
    occupied.write_text("keep this", encoding="utf-8")

    def unexpected_trial(*args, **options):
        pytest.fail("a trial started before validating the output directory")

    monkeypatch.setattr(matrix, "_evaluate_trial", unexpected_trial)
    with pytest.raises(OSError):
        matrix.run_matrix(
            dataset.root,
            ["fake:generic:2"],
            [StrategySpec()],
            occupied / "matrix.json",
            execute=True,
        )
    assert occupied.read_text(encoding="utf-8") == "keep this"


def test_matrix_reports_comparable_measured_parity_for_every_path(tmp_path):
    pytest.importorskip("qiskit_aer")
    pytest.importorskip("qiskit_addon_cutting")
    pytest.importorskip("mthree")
    circuit = QuantumCircuit(2, 3, name="measured")
    circuit.x([0, 1])
    circuit.store(circuit.clbits[2], True)
    circuit.measure([0, 1], [0, 1])
    dataset = save_dataset(tmp_path / "dataset", [circuit])

    path = matrix.run_matrix(
        dataset.root,
        ["aer:simulator"],
        [
            StrategySpec(mthree=True, zne=True),
            StrategySpec(cutting=True, max_subcircuit_qubits=1),
        ],
        tmp_path / "matrix.json",
        execute=True,
        shots=16,
        seed=2,
    )

    uncut, cut = [
        row["metrics"]
        for row in json.loads(path.read_text(encoding="utf-8"))["results"]
    ]
    assert uncut["counts"] == {"111": 16}
    assert uncut["parity_clbits"] == [0, 1]
    assert uncut["raw_parity_expval"] == 1.0
    assert uncut["mitigated_parity_expval"] == 1.0
    assert uncut["zne_parity_expval"] == 1.0
    assert cut["cut_parity_expval"] == 1.0


def test_public_workflows_preserve_readout_when_parity_provenance_is_erased(
    tmp_path, monkeypatch
):
    pytest.importorskip("qiskit_aer")
    circuit = QuantumCircuit(2, 3, name="erased_selector")
    selector, mixed, measured = circuit.clbits
    circuit.h(0)
    circuit.measure(0, selector)
    circuit.x(1)
    # Both branches leave a 1 in `mixed`, but only one is a measurement.
    with circuit.if_test((selector, False)) as otherwise:
        circuit.store(mixed, True)
    with otherwise:
        circuit.measure(1, mixed)
    circuit.store(selector, False)
    circuit.measure(1, measured)

    dataset = save_dataset(tmp_path / "dataset", [circuit])
    spec = StrategySpec(optimization_level=0)
    backend = "aer:simulator"
    path = matrix.run_matrix(
        dataset.root,
        [backend],
        [spec],
        tmp_path / "matrix.json",
        execute=True,
        shots=64,
        seed=7,
    )
    rows = json.loads(path.read_bytes())["results"]
    matrix_metrics = rows[0]["metrics"]
    assert matrix_metrics["counts"] == {"110": 64}
    assert matrix_metrics["shots"] == 64
    assert "parity_clbits" not in matrix_metrics
    assert matrix_metrics["raw_parity_expval"] is None
    diagnostic = matrix_metrics["parity_error"]
    assert diagnostic
    assert "exec_error" not in matrix_metrics
    assert failed_trials(rows) == 0

    source = workload.Workload.from_dataset(dataset).set_target(backend)
    options = dict(
        strategies=[spec], execute=True, shots=64, seed=7, cache_root=tmp_path / "cache"
    )
    balanced = source.adjust(objective={"depth": 1}, **options)
    balanced.save(tmp_path / "balanced")
    artifact = json.loads((tmp_path / "balanced" / "results.json").read_bytes())
    for metrics in (
        artifact["baseline_metrics"][circuit.name],
        artifact["selections"][circuit.name]["metrics"],
        artifact["evaluation_history"][circuit.name][0]["metrics"],
    ):
        assert metrics["depth"] > 0
        assert metrics["raw_top_prob"] == 1.0
        assert metrics["raw_counts_entropy"] == 0.0
        assert metrics["raw_parity_expval"] is None
        assert metrics["parity_error"] == diagnostic
        assert "strategy_failed" not in metrics
        assert "exec_error" not in metrics

    rank_candidates = workload._rank_candidates

    def check_parity_scores(evaluations, *, pareto, objective):
        assert all(metrics["objective_score"] is None for _, metrics in evaluations)
        return rank_candidates(evaluations, pareto=pareto, objective=objective)

    monkeypatch.setattr(workload, "_rank_candidates", check_parity_scores)
    with pytest.raises(QBalanceError, match="no finite objective score") as exc:
        source.adjust(objective={"raw_parity_expval": 1}, **options)
    assert diagnostic in str(exc.value)


@pytest.mark.parametrize("branch", ["tuple", "expression", "switch", "switch-default"])
def test_public_workflows_use_parity_when_skipped_readout_is_zero(tmp_path, branch):
    pytest.importorskip("qiskit_aer")
    from qiskit.circuit.classical import expr

    circuit = QuantumCircuit(2, 2, name="zero_on_unmeasured_path")
    selector, output = circuit.clbits
    circuit.h(0)
    circuit.measure(0, selector)
    circuit.x(1)
    # The store reads an unknown bit, but this branch only runs for value 0.
    if branch in ("switch", "switch-default"):
        with circuit.switch(selector) as case:
            with case(1):
                circuit.measure(1, output)
            with case(case.DEFAULT if branch == "switch-default" else 0):
                circuit.store(output, selector)
    else:
        condition = (
            expr.equal(selector, False) if branch == "expression" else (selector, False)
        )
        with circuit.if_test(condition) as otherwise:
            circuit.store(output, selector)
        with otherwise:
            circuit.measure(1, output)
    circuit.store(selector, False)

    dataset = save_dataset(tmp_path / "dataset", [circuit])
    spec = StrategySpec(optimization_level=0)
    backend = "aer:simulator"
    path = matrix.run_matrix(
        dataset.root,
        [backend],
        [spec],
        tmp_path / "matrix.json",
        execute=True,
        shots=64,
        seed=7,
    )
    metrics = json.loads(path.read_bytes())["results"][0]["metrics"]
    counts = metrics["counts"]
    assert set(counts) == {"00", "10"}
    assert sum(counts.values()) == metrics["shots"] == 64
    expected_parity = (counts["00"] - counts["10"]) / 64
    assert metrics["raw_parity_expval"] == expected_parity
    assert metrics["parity_clbits"] == [1]
    assert "parity_error" not in metrics

    balanced = (
        workload.Workload.from_dataset(dataset)
        .set_target(backend)
        .adjust(
            strategies=[spec],
            objective={"raw_parity_expval": 1},
            execute=True,
            shots=64,
            seed=7,
            cache_root=tmp_path / "cache",
        )
    )
    selected = balanced.selections[circuit.name]
    assert selected.spec == spec
    assert selected.metrics["raw_parity_expval"] == expected_parity
    assert selected.metrics["objective_score"] == expected_parity
    assert "parity_error" not in selected.metrics


def test_workload_scores_equivalent_constant_conditions_the_same(tmp_path):
    pytest.importorskip("qiskit_aer")
    from qiskit.circuit.classical import expr

    conditions = {
        "literal_false": expr.lift(False),
        "expression_false": expr.logic_not(expr.lift(True)),
    }
    circuits = []
    for name, condition in conditions.items():
        circuit = QuantumCircuit(2, 2, name=name)
        with circuit.if_test(condition) as otherwise:
            for _ in range(5):
                circuit.cx(0, 1)
        with otherwise:
            circuit.x(1)
        circuit.measure([0, 1], [0, 1])
        circuits.append(circuit)
    dataset = save_dataset(tmp_path / "dataset", circuits)
    strategies = [StrategySpec(optimization_level=level) for level in (0, 3)]
    balanced = (
        workload.Workload.from_dataset(dataset)
        .set_target("aer:simulator")
        .adjust(
            objective={"two_qubit_ops": 1},
            strategies=strategies,
            cache_root=tmp_path / "cache",
            execute=True,
            shots=8,
        )
    )

    for name in conditions:
        assert [trial.spec for trial in balanced.evaluation_history[name]] == strategies
        for trial in balanced.evaluation_history[name]:
            assert trial.metrics["raw_parity_expval"] == -1.0
            assert trial.metrics["two_qubit_ops"] == 0
            assert trial.metrics["objective_score"] == 0.0
            assert trial.metrics["depth"] == 2
            assert trial.metrics["size"] == 3
        assert balanced.selections[name].spec == strategies[0]


def test_matrix_splits_a_measurement_only_circuit_that_exceeds_device_width(
    tmp_path, monkeypatch
):
    pytest.importorskip("qiskit_addon_cutting")
    from qiskit.providers.basic_provider import BasicSimulator

    # Use a noiseless backend restricted to two qubits for deterministic parity.
    backend = BasicSimulator(
        target=Target.from_configuration(["measure"], num_qubits=2)
    )
    monkeypatch.setattr(matrix, "resolve_backend", lambda spec: backend)
    circuit = QuantumCircuit(5, 4, name="readout")
    circuit.measure([0, 2, 4], [3, 0, 2])
    dataset = save_dataset(tmp_path / "dataset", [circuit])

    path = matrix.run_matrix(
        dataset.root,
        ["basic"],
        [StrategySpec(cutting=True, max_subcircuit_qubits=2)],
        tmp_path / "matrix.json",
        execute=True,
        shots=8,
    )

    metrics = json.loads(path.read_bytes())["results"][0]["metrics"]
    assert metrics["cut_count"] == 0
    assert metrics["subcircuit_widths"] == [2, 1]
    assert metrics["sampling_overhead"] == 1.0
    assert metrics["cut_shots_total"] == 16
    assert metrics["cut_parity_expval"] == 1.0


@pytest.mark.parametrize(
    "counts, error_key", [({}, "exec_error"), ({"1": 4}, "mthree_error")]
)
def test_matrix_preserves_counts_and_attributes_invalid_parity(
    counts, error_key, monkeypatch
):
    monkeypatch.setattr(matrix, "compile_ensemble", lambda *a, **kw: ([object()], {}))
    result = EnsembleRun(counts=counts, mthree_probs={})
    monkeypatch.setattr(matrix, "run_ensemble", lambda *a, **kw: result)

    metrics = matrix._evaluate_trial(
        QuantumCircuit(1),
        object(),
        StrategySpec(mthree=True),
        zne_factors=(),
        execute=True,
        shots=4,
        seed=0,
        profile=False,
    )

    assert metrics["counts"] == counts
    assert "positive total weight" in metrics[error_key]
    assert "mitigated_parity_expval" not in metrics


def test_matrix_reports_missing_counts_from_one_twirled_instance(tmp_path, monkeypatch):
    from qiskit.providers.basic_provider import BasicSimulator

    from qbalance.execution.runner import _offset_simulator_seed

    class MissingReadoutBackend(BasicSimulator):
        def run(self, run_input, **options):
            if options.get("seed_simulator") == _offset_simulator_seed(0, 1):
                result = SimpleNamespace(get_counts=lambda experiment: {})
                return SimpleNamespace(result=lambda: result)
            return super().run(run_input, **options)

    backend = MissingReadoutBackend()
    monkeypatch.setattr(matrix, "resolve_backend", lambda _: backend)
    circuit = QuantumCircuit(1, 1, name="readout")
    circuit.measure(0, 0)
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    result_path = matrix.run_matrix(
        dataset.root,
        ["regression-backend"],
        [StrategySpec(measurement_twirling=True, num_twirls=2)],
        tmp_path / "matrix.json",
        execute=True,
        shots=8,
    )

    metrics = json.loads(result_path.read_bytes())["results"][0]["metrics"]
    assert metrics["twirl_instances"] == 2
    assert "at least one observed shot" in metrics["exec_error"]
    assert "raw_parity_expval" not in metrics


def test_archive_published_during_export_is_preserved(tmp_path, monkeypatch):
    destination = tmp_path / "work.zip"
    balanced = workload.BalancedWorkload(
        CircuitDataset(tmp_path, []), "fake:generic:2", {}
    )
    save = balanced.save

    def publish_while_staging(content):
        save(content)
        destination.write_bytes(b"other writer")

    monkeypatch.setattr(balanced, "save", publish_while_staging)
    with pytest.raises(FileExistsError):
        balanced.to_download(destination)
    assert destination.read_bytes() == b"other writer"


@pytest.mark.parametrize("overwrite", [False, True])
@pytest.mark.parametrize("change_directory", [False, True], ids=["stable", "moved"])
def test_relative_archive_stays_at_its_original_destination(
    tmp_path, monkeypatch, overwrite, change_directory
):
    launched = tmp_path / "launch"
    elsewhere = tmp_path / "elsewhere"
    launched.mkdir()
    elsewhere.mkdir()
    destination = launched / "workload.zip"
    unrelated = elsewhere / destination.name
    unrelated.write_bytes(b"unrelated file")
    if overwrite:
        destination.write_bytes(b"previous archive")

    balanced = workload.BalancedWorkload(
        CircuitDataset(tmp_path, []), "fake:generic:2", {}
    )
    save = balanced.save

    def save_then_change_directory(content):
        save(content)
        if change_directory:
            monkeypatch.chdir(elsewhere)

    monkeypatch.setattr(balanced, "save", save_then_change_directory)
    monkeypatch.chdir(launched)

    requested = destination.relative_to(launched)
    published = balanced.to_download(requested, overwrite=overwrite)

    assert unrelated.read_bytes() == b"unrelated file"
    assert published.is_absolute() == change_directory
    if not change_directory:
        assert published == requested
    assert published.samefile(destination)
    with ZipFile(published) as archive:
        assert "results.json" in archive.namelist()
    assert list(launched.iterdir()) == [destination]


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX no-replace publication")
@pytest.mark.parametrize("racing_writer", [False, True])
def test_archive_uses_no_replace_rename_when_links_are_unavailable(
    tmp_path, monkeypatch, racing_writer
):
    probe = tmp_path / "rename-source"
    probe.touch()
    if not workload._try_posix_rename_noreplace(probe, tmp_path / "rename-destination"):
        pytest.skip("the filesystem has no no-replace rename")

    destination = tmp_path / "workload.zip"
    balanced = workload.BalancedWorkload(
        CircuitDataset(tmp_path, []), "fake:generic:2", {}
    )
    link = os.link

    def reject_archive_link(source, target):
        if target != destination:
            return link(source, target)
        if racing_writer:
            target.write_bytes(b"other writer")
        raise OSError(errno.EOPNOTSUPP, "hard links are unavailable")

    monkeypatch.setattr(workload.os, "link", reject_archive_link)
    if racing_writer:
        with pytest.raises(FileExistsError):
            balanced.to_download(destination)
        assert destination.read_bytes() == b"other writer"
    else:
        assert balanced.to_download(destination) == destination
        with ZipFile(destination) as archive:
            assert "results.json" in archive.namelist()
    assert not list(tmp_path.glob(".qbalance-*"))


def test_archive_accepts_the_files_from_an_overridden_save(tmp_path, monkeypatch):
    balanced = workload.BalancedWorkload(
        CircuitDataset(tmp_path, []), "fake:generic:2", {}
    )

    def custom_save(content):
        nested = content / "custom"
        nested.mkdir(parents=True)
        (nested / "payload.txt").write_bytes(b"custom payload")
        if os.name == "posix":
            nested.chmod(0)

    monkeypatch.setattr(balanced, "save", custom_save)
    with ZipFile(balanced.to_download(tmp_path / "custom.zip")) as archive:
        assert archive.namelist() == ["custom/payload.txt"]
        assert archive.read("custom/payload.txt") == b"custom payload"


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX filesystem modes")
@pytest.mark.parametrize("mask", [0o600, 0o777])
def test_balanced_workload_can_save_with_owner_access_masked(tmp_path, mask):
    dataset = save_dataset(tmp_path / "source", [QuantumCircuit(1, name="single")])
    source_artifact = dataset.root / dataset.records[0].artifact
    balanced = workload.BalancedWorkload(
        dataset, "fake:generic:2", {"single": Strategy(StrategySpec(), {})}
    )
    output = tmp_path / "workload"
    old_mask = os.umask(mask)
    try:
        balanced.save(output)
        balanced.save(output, overwrite=True)
    finally:
        os.umask(old_mask)

    expected_directory_mode = 0o777 & ~mask
    expected_file_mode = 0o666 & ~mask
    assert stat.S_IMODE(output.stat().st_mode) == expected_directory_mode
    output.chmod(expected_directory_mode | stat.S_IRWXU)
    exported_dataset = output / "dataset"
    assert stat.S_IMODE(exported_dataset.stat().st_mode) == expected_directory_mode
    exported_dataset.chmod(expected_directory_mode | stat.S_IRWXU)
    for path in (
        output / "results.json",
        output / "summary.txt",
        exported_dataset / DATASET_INDEX,
    ):
        assert stat.S_IMODE(path.stat().st_mode) == expected_file_mode
        path.chmod(expected_file_mode | stat.S_IRUSR)
    copied_artifact = exported_dataset / source_artifact.name
    assert stat.S_IMODE(copied_artifact.stat().st_mode) == stat.S_IMODE(
        source_artifact.stat().st_mode
    )
    assert (
        workload.load_balanced_workload(output).dataset.load_circuits()[0].name
        == "single"
    )
    assert not list(tmp_path.glob(".qbalance-*"))


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX filesystem modes")
@pytest.mark.parametrize("mask", [0o600, 0o777])
def test_balanced_workload_archive_preserves_modes_with_owner_access_masked(
    tmp_path, mask
):
    dataset = save_dataset(tmp_path / "source", [QuantumCircuit(1, name="single")])
    source_artifact = dataset.root / dataset.records[0].artifact
    balanced = workload.BalancedWorkload(
        dataset, "fake:generic:2", {"single": Strategy(StrategySpec(), {})}
    )
    archive_path = tmp_path / "workload.zip"
    old_mask = os.umask(mask)
    try:
        balanced.to_download(archive_path)
        balanced.to_download(archive_path, overwrite=True)
    finally:
        os.umask(old_mask)

    expected_file_mode = 0o666 & ~mask
    assert stat.S_IMODE(archive_path.stat().st_mode) == expected_file_mode
    archive_path.chmod(expected_file_mode | stat.S_IRUSR)
    with ZipFile(archive_path) as archive:
        assert archive.testzip() is None
        for name in ("results.json", "summary.txt", f"dataset/{DATASET_INDEX}"):
            assert (
                stat.S_IMODE(archive.getinfo(name).external_attr >> 16)
                == expected_file_mode
            )
        artifact = archive.getinfo(f"dataset/{source_artifact.name}")
        assert stat.S_IMODE(artifact.external_attr >> 16) == stat.S_IMODE(
            source_artifact.stat().st_mode
        )
        assert archive.read(artifact) == source_artifact.read_bytes()
    assert not list(tmp_path.glob(".qbalance-*"))


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX filesystem modes")
def test_balanced_workload_can_verify_a_copy_with_owner_read_masked(
    tmp_path, monkeypatch
):
    circuit = QuantumCircuit(1, name="scheduled")
    circuit.x(0)
    circuit._op_start_times = [0]
    circuit._duration = 1
    circuit._unit = "dt"
    dataset = save_dataset(tmp_path / "source", [circuit])
    assert "qpy_sha256" in dataset.records[0].schedule
    balanced = workload.BalancedWorkload(
        dataset, "fake:generic:2", {"scheduled": Strategy(StrategySpec(), {})}
    )
    copy = workload.shutil.copy2

    def copy_with_read_allowed_for_group_only(source, destination):
        result = copy(source, destination)
        destination.chmod(stat.S_IRGRP)
        return result

    monkeypatch.setattr(workload.shutil, "copy2", copy_with_read_allowed_for_group_only)
    output = tmp_path / "balanced"
    balanced.save(output)

    artifact = dataset.records[0].artifact
    copied = output / "dataset" / artifact
    assert stat.S_IMODE(copied.stat().st_mode) == stat.S_IRGRP
    copied.chmod(stat.S_IRGRP | stat.S_IRUSR)
    assert copied.read_bytes() == (dataset.root / artifact).read_bytes()


def test_balanced_workload_exports_preserve_physical_delay(tmp_path):
    from qiskit.circuit import Delay

    circuit = QuantumCircuit(1, 1, name="timed")
    circuit.x(0)
    duration = 100 * GenericBackendV2(2, seed=0).target.dt
    circuit.delay(duration, 0, "s")
    circuit.measure(0, 0)
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    artifact = dataset.records[0].artifact
    source_bytes = (dataset.root / artifact).read_bytes()
    balanced = (
        workload.Workload.from_dataset(dataset)
        .set_target("fake:generic:2")
        .adjust(
            strategies=[StrategySpec()],
            objective={"depth": 1},
            cache_root=tmp_path / "cache",
        )
    )

    saved = tmp_path / "balanced"
    balanced.save(saved)
    archive = balanced.to_download(tmp_path / "balanced.zip")
    extracted = tmp_path / "extracted"
    with ZipFile(archive) as bundle:
        bundle.extractall(extracted)

    for root in (saved, extracted):
        restored = workload.load_balanced_workload(root).dataset
        assert (restored.root / artifact).read_bytes() == source_bytes
        (loaded,) = restored.load_circuits()
        (delay,) = [
            entry.operation
            for entry in loaded.data
            if isinstance(entry.operation, Delay)
        ]
        assert delay.unit == "s"
        assert delay.duration == duration


def test_rankings_mark_one_selection_for_partial_or_duplicate_legacy_history(tmp_path):
    strategy = Strategy(StrategySpec(), {"depth": 4})
    balanced = workload.BalancedWorkload(
        CircuitDataset(tmp_path, []),
        "fake:generic:2",
        {"a": strategy, "b": strategy},
        evaluation_history={"a": [strategy, strategy]},
    )

    ranks = balanced.candidate_rankings()
    assert [row["selected"] for row in ranks["a"]] == [True, False]
    assert [row["original_index"] for row in ranks["a"]] == [0, 1]
    assert len(ranks["b"]) == 1
    assert ranks["b"][0]["selected"] and ranks["b"][0]["original_index"] is None


def test_extreme_finite_objectives_keep_diagnostics_serializable(tmp_path):
    balanced = workload.BalancedWorkload(
        CircuitDataset(tmp_path, []),
        "fake:generic:2",
        {"q": Strategy(StrategySpec(), {"estimated_error": 1e308, "depth": 1e308})},
        baseline_metrics={"q": {"estimated_error": -1e308, "depth": 1e-308}},
        objective=Objective({"estimated_error": 1}),
    )

    diagnostics = balanced.selection_diagnostics()["q"]
    json.dumps(diagnostics, allow_nan=False)
    assert diagnostics["objective_delta"] is None
    assert diagnostics["objective_improved"] is False
    assert diagnostics["metric_deltas"]["estimated_error"]["delta"] is None
    assert diagnostics["metric_deltas"]["estimated_error"]["relative_delta"] == 2
    assert diagnostics["metric_deltas"]["depth"]["relative_delta"] is None
    assert workload._bandit_target(1e308, -1e308) == 2
    assert workload._bandit_target(1e308, 1e-308) is None


def test_objective_terms_cancel_before_scoring_or_comparing_candidates(tmp_path):
    objective = Objective({"first": 1.0, "second": 1.0, "third": -1.0})
    large = 1e308
    selected = {"first": large, "second": large, "third": large}
    baseline = {"first": large, "second": large, "third": large / 2}
    balanced = workload.BalancedWorkload(
        CircuitDataset(tmp_path, []),
        "fake:generic:2",
        {"q": Strategy(StrategySpec(), selected)},
        baseline_metrics={"q": baseline},
        objective=objective,
    )

    assert objective.score(selected) == large
    assert balanced.candidate_rankings()["q"][0]["selection_score"] == large
    diagnostics = balanced.selection_diagnostics()["q"]
    assert diagnostics["objective_delta"] == -large / 2
    assert diagnostics["objective_improved"] is True


def test_width_and_timing_constraints_invalidate_cached_transpilation():
    def fingerprint(width, pulse_alignment):
        target = Target(num_qubits=width, pulse_alignment=pulse_alignment)
        target.add_instruction(XGate())
        return workload._calibration_fingerprint(SimpleNamespace(target=target))

    assert len({fingerprint(3, 1), fingerprint(3, 16), fingerprint(5, 1)}) == 3


def test_workload_rechecks_custom_target_instruction_support(tmp_path, monkeypatch):
    class DynamicTarget(Target):
        permit_x = True

        def instruction_supported(self, *args, **kwargs):
            name = kwargs.get("operation_name", args[0] if args else None)
            if name == "x" and not self.permit_x:
                return False
            return super().instruction_supported(*args, **kwargs)

    target = DynamicTarget(num_qubits=1)
    target.add_instruction(XGate(), {(0,): None})
    backend = SimpleNamespace(name="dynamic-hardware", target=target)
    monkeypatch.setattr(workload, "resolve_backend", lambda _: backend)
    circuit = QuantumCircuit(1, name="x")
    circuit.x(0)
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    work = workload.Workload.from_dataset(dataset).set_target("dynamic-hardware")
    baseline = StrategySpec(optimization_level=1, routing_method="sabre")

    def adjust(cache):
        return work.adjust(
            strategies=[baseline], objective={"depth": 1}, cache_root=tmp_path / cache
        )

    assert adjust("shared").selections["x"].metrics["depth"] == 1
    target.permit_x = False

    with pytest.raises(QBalanceError, match="unsupported 'x'"):
        adjust("fresh")
    with pytest.raises(QBalanceError, match="unsupported 'x'"):
        adjust("shared")


def test_changed_legacy_basis_does_not_reuse_the_old_compilation(tmp_path, monkeypatch):
    circuit = QuantumCircuit(1, name="q")
    circuit.x(0)
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    legacy_config = SimpleNamespace(basis_gates=["x"])
    backend = SimpleNamespace(name="legacy", configuration=lambda: legacy_config)
    monkeypatch.setattr(workload, "resolve_backend", lambda _: backend)
    work = workload.Workload.from_dataset(dataset).set_target("legacy")
    spec = StrategySpec(optimization_level=1, routing_method="sabre")

    def depth(cache):
        result = work.adjust(
            strategies=[spec], objective={"depth": 1}, cache_root=tmp_path / cache
        )
        return result.selections["q"].metrics["depth"]

    assert depth("shared") == 1
    legacy_config.basis_gates = ["sx", "rz"]
    fresh_depth = depth("fresh")
    assert fresh_depth > 1
    assert depth("shared") == fresh_depth


def test_failed_legacy_basis_lookup_does_not_match_an_unconstrained_cache(
    tmp_path, monkeypatch
):
    circuit = QuantumCircuit(1, name="q")
    circuit.x(0)
    state = SimpleNamespace(basis=None, fail_once=False)

    def configuration():
        if state.fail_once:
            state.fail_once = False
            raise TimeoutError("temporarily unavailable")
        return SimpleNamespace(basis_gates=state.basis)

    backend = SimpleNamespace(name="legacy", configuration=configuration)
    monkeypatch.setattr(workload, "resolve_backend", lambda _: backend)
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    work = workload.Workload.from_dataset(dataset).set_target("legacy")
    spec = StrategySpec(optimization_level=1, routing_method="sabre")

    def depth(cache):
        result = work.adjust(
            strategies=[spec], objective={"depth": 1}, cache_root=tmp_path / cache
        )
        return result.selections["q"].metrics["depth"]

    assert depth("shared") == 1
    state.basis = ["sx", "rz"]
    state.fail_once = True
    rerun = depth("shared")
    assert rerun == depth("fresh") > 1


def test_changed_legacy_timing_invalidates_cached_dd_padding(tmp_path, monkeypatch):
    circuit = QuantumCircuit(1, 1, name="q")
    circuit.x(0)
    circuit.delay(100, 0, "dt")
    circuit.measure(0, 0)
    backend = SimpleNamespace(
        name="legacy",
        configuration=lambda: SimpleNamespace(basis_gates=["x", "delay", "measure"]),
    )
    monkeypatch.setattr(workload, "resolve_backend", lambda _: backend)
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    work = workload.Workload.from_dataset(dataset).set_target("legacy")
    spec = StrategySpec(dynamical_decoupling=True, dd_sequence="XX")

    def padded(x_ticks, cache):
        backend.instruction_durations = InstructionDurations(
            [("x", [0], x_ticks, "dt"), ("measure", [0], 10, "dt")], dt=1e-9
        )
        result = work.adjust(
            strategies=[spec], objective={"depth": 1}, cache_root=tmp_path / cache
        )
        return result.selections["q"].metrics["dd_applied"]

    assert padded(5, "shared") is True
    assert padded(80, "fresh") is False
    assert padded(80, "shared") is False


@pytest.mark.parametrize("change", ["legacy-readout", "routing-map"])
def test_changed_backend_inputs_invalidate_cached_metrics(
    tmp_path, monkeypatch, change
):
    if change == "legacy-readout":
        circuit = QuantumCircuit(1, 1, name="q")
        circuit.measure(0, 0)
        readout = SimpleNamespace(name="readout_error", value=0.125)
        properties = SimpleNamespace(last_update_date="unchanged", qubits=[[readout]])
        backend = SimpleNamespace(
            name="legacy",
            configuration=lambda: SimpleNamespace(basis_gates=["measure"]),
            properties=lambda: properties,
        )
        spec = StrategySpec(optimization_level=1, routing_method="sabre")
    else:
        circuit = QuantumCircuit(2, 2, name="q")
        circuit.cx(0, 1)
        circuit.measure([0, 1], [0, 1])
        target = GenericBackendV2(4, seed=1).target
        for qubit in range(4):
            target["measure"][(qubit,)].error = 0.1 if qubit < 2 else 0.25
        backend = SimpleNamespace(
            name="routed", target=target, coupling_map=CouplingMap([(0, 1), (1, 0)])
        )
        spec = StrategySpec(
            layout_method="qbalance_noise_aware", routing_method="sabre"
        )
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    monkeypatch.setattr(workload, "resolve_backend", lambda _: backend)
    work = workload.Workload.from_dataset(dataset).set_target("backend")

    def estimated_error(cache):
        result = work.adjust(
            strategies=[spec],
            objective={"estimated_error": 1},
            cache_root=tmp_path / cache,
        )
        return result.selections["q"].metrics["estimated_error"]

    before = estimated_error("shared")
    if change == "legacy-readout":
        readout.value = 0.5
    else:
        backend.coupling_map = CouplingMap([(2, 3), (3, 2)])
    after = estimated_error("fresh")
    assert after > before
    assert estimated_error("shared") == after


@pytest.mark.parametrize(
    "width_source", ["attribute", "configuration", "interrupted_configuration"]
)
def test_backend_available_width_invalidates_cached_layouts(
    tmp_path, monkeypatch, width_source
):
    circuit = QuantumCircuit(1, 1, name="measured")
    circuit.x(0)
    circuit.measure(0, 0)
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    target = Target(num_qubits=None)
    target.add_instruction(XGate())
    target.add_instruction(Measure())
    interrupted = width_source == "interrupted_configuration"
    available = SimpleNamespace(num_qubits=None if interrupted else 1)
    fail_next = False
    readout_errors = (0.4, 0.01)

    class Calibration:
        qubits = [
            [SimpleNamespace(name="readout_error", value=rate)]
            for rate in readout_errors
        ]

        def gate_error(self, name, qubits):
            return 0.0

        def to_dict(self):
            return {"readout_errors": readout_errors}

    backend = SimpleNamespace(name="backend", target=target, properties=Calibration)

    def configuration():
        nonlocal fail_next
        if fail_next:
            fail_next = False
            raise OSError("Configuration is temporarily unavailable")
        return available

    if width_source == "attribute":
        backend.num_qubits = available.num_qubits
    else:
        backend.configuration = configuration
    monkeypatch.setattr(workload, "resolve_backend", lambda _: backend)
    work = workload.Workload.from_dataset(dataset).set_target("backend")
    candidate = StrategySpec(optimization_level=0, layout_method="qbalance_noise_aware")

    def adjust(cache):
        return (
            work.adjust(
                strategies=[candidate],
                objective={"estimated_error": 1},
                cache_root=tmp_path / cache,
            )
            .selections["measured"]
            .metrics
        )

    first = adjust("shared")
    assert first["estimated_error"] == pytest.approx(0.4)
    assert adjust("shared") == first

    available.num_qubits = 2
    if width_source == "attribute":
        backend.num_qubits = available.num_qubits
    fresh = adjust("fresh")
    assert fresh["estimated_error"] == pytest.approx(0.01)
    fail_next = interrupted
    updated = adjust("shared")
    assert updated["estimated_error"] == fresh["estimated_error"]
    if interrupted:
        updated = adjust("shared")
    assert adjust("shared") == updated


@pytest.mark.parametrize("target_only", [False, True])
def test_coupling_order_invalidates_cached_routes(tmp_path, monkeypatch, target_only):
    circuit = QuantumCircuit(4, name="routed")
    circuit.cx(0, 3)
    circuit.cx(1, 3)
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    work = workload.Workload.from_dataset(dataset).set_target("backend")
    candidate = StrategySpec(
        optimization_level=0, layout_method="trivial", routing_method="basic"
    )
    diamond = [(0, 1), (1, 3), (0, 2), (2, 3), (1, 0), (3, 1), (2, 0), (3, 2)]

    def resolve(_spec):
        backend = GenericBackendV2(
            4, ["x", "cx"], coupling_map=CouplingMap(diamond), seed=0, noise_info=False
        )
        if target_only:
            return SimpleNamespace(name="backend", target=backend.target)
        return backend

    monkeypatch.setattr(workload, "resolve_backend", resolve)

    def adjust(cache):
        return (
            work.adjust(
                strategies=[candidate],
                objective={"depth": 1},
                cache_root=tmp_path / cache,
            )
            .selections["routed"]
            .metrics
        )

    first = adjust("shared")
    assert adjust("shared") == first

    diamond.reverse()
    fresh = adjust("fresh")
    assert fresh["two_qubit_ops"] != first["two_qubit_ops"]
    updated = adjust("shared")
    assert updated["two_qubit_ops"] == fresh["two_qubit_ops"]
    assert updated["depth"] == fresh["depth"]
    assert adjust("shared") == updated

    diamond.reverse()
    assert adjust("shared") == first


def test_workload_rechecks_coupling_graphs_from_custom_targets(tmp_path, monkeypatch):
    from qiskit.circuit.library import CXGate

    diamond = [(0, 1), (1, 3), (0, 2), (2, 3), (1, 0), (3, 1), (2, 0), (3, 2)]

    class RoutingTarget(Target):
        reverse_edges = False

        def build_coupling_map(self, two_q_gate=None, filter_idle_qubits=False):
            if two_q_gate not in (None, "cx"):
                return super().build_coupling_map(two_q_gate, filter_idle_qubits)
            return CouplingMap(diamond[::-1] if self.reverse_edges else diamond)

    target = RoutingTarget(num_qubits=4)
    target.add_instruction(XGate(), dict.fromkeys((i,) for i in range(4)))
    target.add_instruction(CXGate(), dict.fromkeys(diamond))
    backend = SimpleNamespace(name="routing-device", target=target)
    monkeypatch.setattr(workload, "resolve_backend", lambda _: backend)
    circuit = QuantumCircuit(4, name="routed")
    circuit.cx(0, 3)
    circuit.cx(1, 3)
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    work = workload.Workload.from_dataset(dataset).set_target("routing-device")
    candidate = StrategySpec(
        optimization_level=0, layout_method="trivial", routing_method="basic"
    )

    def two_qubit_ops(cache):
        result = work.adjust(
            strategies=[candidate],
            objective={"depth": 1},
            cache_root=tmp_path / cache,
        )
        return result.selections["routed"].metrics["two_qubit_ops"]

    first = two_qubit_ops("shared")
    target.reverse_edges = True

    fresh = two_qubit_ops("fresh")
    assert fresh != first
    assert two_qubit_ops("shared") == fresh


@pytest.mark.skipif(
    not hasattr(Target, "has_angle_bounds"), reason="Target lacks angle-bound support"
)
def test_angle_bounded_target_skips_unrestricted_compile_cache(tmp_path, monkeypatch):
    def rz_target(bounds=None):
        target = Target(num_qubits=1)
        target.add_instruction(RZGate(Parameter("theta")), angle_bounds=bounds)
        return target

    backend = SimpleNamespace(name="angles", target=rz_target())
    monkeypatch.setattr(workload, "resolve_backend", lambda _: backend)
    spec = StrategySpec(optimization_level=1, routing_method="sabre")

    def adjust(angle, dataset_name):
        circuit = QuantumCircuit(1, name="q")
        circuit.rz(angle, 0)
        dataset = save_dataset(tmp_path / dataset_name, [circuit], overwrite=True)
        return (
            workload.Workload.from_dataset(dataset)
            .set_target("angles")
            .adjust(strategies=[spec], objective={"depth": 1}, cache_root=tmp_path)
        )

    assert adjust(-pi / 2, "negative").selections["q"].metrics["depth"] == 1
    backend.target = rz_target([(0, 2 * pi)])
    with pytest.raises(QBalanceError, match="compile_failed"):
        adjust(-pi / 2, "negative")
    assert adjust(pi / 2, "positive").selections["q"].metrics["depth"] == 1


def test_target_gate_parameter_change_invalidates_cached_compilation(
    tmp_path, monkeypatch
):
    def target_with_rx(angle):
        target = Target(num_qubits=1)
        target.add_instruction(RXGate(angle))
        target.add_instruction(RZGate(Parameter("rz")))
        target.add_instruction(SXGate())
        return target

    circuit = QuantumCircuit(1, name="q")
    # Both targets can compile this rotation on every supported Qiskit release.
    circuit.rx(pi / 2, 0)
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    backend = SimpleNamespace(name="rx", target=target_with_rx(Parameter("rx")))
    monkeypatch.setattr(workload, "resolve_backend", lambda _: backend)
    work = workload.Workload.from_dataset(dataset).set_target("rx")
    spec = StrategySpec(optimization_level=2)
    compile_circuit = workload.compile_ensemble
    compiled = []

    def record_compile(circuit, **options):
        compiled.append(options["spec"])
        return compile_circuit(circuit, **options)

    monkeypatch.setattr(workload, "compile_ensemble", record_compile)

    def depth(root):
        balanced = work.adjust(
            strategies=[spec], objective={"depth": 1}, cache_root=tmp_path / root
        )
        return balanced.selections["q"].metrics["depth"]

    assert depth("shared") == 1
    assert compiled.count(spec) == 1
    backend.target = target_with_rx(Parameter("rx"))
    assert depth("shared") == 1
    assert compiled.count(spec) == 1

    backend.target = target_with_rx(pi / 2)
    # The cached path must consult the new target and match fresh compilation.
    updated_depth = depth("shared")
    assert compiled.count(spec) == 2
    assert updated_depth == depth("fresh")


def test_target_fingerprint_includes_matrix_parameters():
    def fingerprint(matrix):
        target = Target(num_qubits=1)
        target.add_instruction(UnitaryGate(matrix))
        return workload._calibration_fingerprint(SimpleNamespace(target=target))

    identity = fingerprint(np.eye(2))
    assert identity != "unknown"
    assert identity == fingerprint(np.eye(2))
    assert identity != fingerprint(np.array([[0, 1], [1, 0]]))


def test_target_fingerprint_includes_custom_controlled_gate_base():
    from qiskit.circuit import ControlledGate
    from qiskit.circuit.library import ZGate

    definition = QuantumCircuit(2, name="hardware_calibration")
    definition.cx(0, 1)

    def fingerprint(base):
        target = Target(num_qubits=2)
        target.add_instruction(
            ControlledGate(
                "calibrated",
                2,
                [],
                num_ctrl_qubits=1,
                definition=definition,
                base_gate=base,
            )
        )
        return workload._calibration_fingerprint(SimpleNamespace(target=target))

    calibrated = fingerprint(XGate())
    assert calibrated != "unknown"
    assert calibrated == fingerprint(XGate())
    assert calibrated != fingerprint(ZGate())


def test_workload_cache_tracks_the_control_state_of_native_target_gates(
    tmp_path, monkeypatch
):
    from qiskit.transpiler import InstructionProperties

    def backend_for_control_state(state):
        named_gate = CXGate(ctrl_state=state).to_mutable()
        if state:
            named_gate.name = "cx_o0"
        target = Target(num_qubits=2)
        target.add_instruction(named_gate, {(0, 1): InstructionProperties(error=0.25)})
        target.add_instruction(CXGate(), {(0, 1): InstructionProperties(error=0.125)})
        target.add_instruction(
            XGate(), {(q,): InstructionProperties(error=0.03125) for q in range(2)}
        )
        return SimpleNamespace(name="calibrated", target=target)

    circuit = QuantumCircuit(2, name="probe")
    circuit.append(CXGate(ctrl_state=0), [0, 1])
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    backend = backend_for_control_state(0)
    monkeypatch.setattr(workload, "resolve_backend", lambda _: backend)
    work = workload.Workload.from_dataset(dataset).set_target("calibrated")
    spec = StrategySpec(optimization_level=1, routing_method="sabre")

    def estimated_error(cache):
        balanced = work.adjust(
            strategies=[spec],
            objective={"estimated_error": 1},
            cache_root=tmp_path / cache,
        )
        return balanced.selections["probe"].metrics["estimated_error"]

    assert estimated_error("shared") == pytest.approx(0.25)
    assert estimated_error("shared") == pytest.approx(0.25)
    backend = backend_for_control_state(1)
    fresh = estimated_error("fresh")
    assert fresh == pytest.approx(1 - (1 - 0.125) * (1 - 0.03125) ** 2)
    assert estimated_error("shared") == pytest.approx(fresh)


def test_workload_cache_tracks_generic_target_gate_definitions(tmp_path, monkeypatch):
    from qiskit.circuit import Gate
    from qiskit.transpiler import InstructionProperties

    def calibrated_gate(body):
        definition = QuantumCircuit(1, name="calibration")
        getattr(definition, body)(0)
        gate = Gate("calibrated", 1, [])
        gate.definition = definition
        return gate

    def target_backend(body):
        backend = GenericBackendV2(1, basis_gates=["x"], seed=0)
        backend.target["x"][(0,)].error = 0.001
        backend.target.add_instruction(
            calibrated_gate(body), {(0,): InstructionProperties(error=0.25)}
        )
        return backend

    circuit = QuantumCircuit(1, name="source")
    circuit.append(calibrated_gate("x"), [0])
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    backend = target_backend("x")
    monkeypatch.setattr(workload, "resolve_backend", lambda _: backend)
    spec = StrategySpec(optimization_level=1, routing_method="sabre")
    work = workload.Workload.from_dataset(dataset).set_target("calibrated-backend")
    compile_ensemble = workload.compile_ensemble
    compiled_operations = []

    def record_compile(*args, **kwargs):
        result = compile_ensemble(*args, **kwargs)
        compiled_operations.append(
            [entry.operation.name for entry in result[0][0].data]
        )
        return result

    monkeypatch.setattr(workload, "compile_ensemble", record_compile)

    def estimated_error():
        adjusted = work.adjust(
            strategies=[spec],
            objective={"estimated_error": 1},
            cache_root=tmp_path / "cache",
        )
        return adjusted.selections["source"].metrics["estimated_error"]

    assert estimated_error() == pytest.approx(0.25)
    assert estimated_error() == pytest.approx(0.25)
    assert compiled_operations == [["calibrated"]]

    backend = target_backend("z")
    assert estimated_error() == pytest.approx(0.001)
    assert estimated_error() == pytest.approx(0.001)
    assert compiled_operations == [["calibrated"], ["x"]]


@pytest.mark.parametrize(
    ("gate_type", "params"),
    [
        pytest.param(DiagonalGate, [1, 1, -1, -1], id="diagonal"),
        pytest.param(UCRXGate, [0.2, 0.43], id="ucrx"),
        pytest.param(QFTGate, 2, id="qft"),
    ],
)
def test_workload_cache_tracks_native_target_gate_definitions(
    tmp_path, monkeypatch, gate_type, params
):
    from qiskit.transpiler import InstructionProperties

    def build_target(replaced_definition=False):
        target = Target(num_qubits=2)
        gate = gate_type(params)
        if replaced_definition:
            definition = QuantumCircuit(2, name="calibration")
            definition.x(1)
            gate.definition = definition
        target.add_instruction(gate, {(0, 1): InstructionProperties(error=0.23)})
        for operation in (
            RXGate(Parameter("rx")),
            RZGate(Parameter("rz")),
            SXGate(),
            XGate(),
            ZGate(),
        ):
            target.add_instruction(
                operation, {(q,): InstructionProperties(error=0.04) for q in range(2)}
            )
        target.add_instruction(
            CXGate(),
            {edge: InstructionProperties(error=0.21) for edge in [(0, 1), (1, 0)]},
        )
        return target

    circuit = QuantumCircuit(2, name="probe")
    circuit.append(gate_type(params), [0, 1])
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    spec = StrategySpec(optimization_level=0, layout_method="trivial")
    backend = SimpleNamespace(name="native", target=build_target())
    monkeypatch.setattr(workload, "resolve_backend", lambda _: backend)
    work = workload.Workload.from_dataset(dataset).set_target("native")
    compile_ensemble = workload.compile_ensemble
    compiled = []

    def record_compile(*args, **kwargs):
        compiled.append(kwargs["spec"])
        return compile_ensemble(*args, **kwargs)

    monkeypatch.setattr(workload, "compile_ensemble", record_compile)

    def estimated_error(cache):
        result = work.adjust(
            strategies=[spec],
            objective={"estimated_error": 1},
            cache_root=tmp_path / cache,
        )
        return result.selections["probe"].metrics["estimated_error"]

    assert estimated_error("shared") == pytest.approx(0.23)
    backend.target = build_target()
    assert estimated_error("shared") == pytest.approx(0.23)
    assert compiled.count(spec) == 1

    backend.target = build_target(replaced_definition=True)
    fresh = estimated_error("fresh")
    assert fresh != pytest.approx(0.23)
    assert estimated_error("shared") == pytest.approx(fresh)
    assert compiled.count(spec) == 3


def test_workload_fingerprinting_preserves_lazy_target_definitions():
    target = Target(num_qubits=2)
    target.add_instruction(QFTGate(2), {(0, 1): None})
    backend = SimpleNamespace(target=target)
    registered = target.operation_from_name("qft")
    assert registered._definition is None

    assert workload._calibration_fingerprint(backend) not in {"unknown", "none"}
    assert registered._definition is None
    assert target.operation_from_name("qft")._definition is None


def test_workload_cache_tracks_a_native_permutation_definition(tmp_path, monkeypatch):
    from qiskit.circuit.library import PermutationGate, SwapGate
    from qiskit.transpiler import InstructionProperties

    def permutation_pulse(append_z=False):
        operation = PermutationGate([1, 0]).copy("permutation_pulse")
        definition = QuantumCircuit(2)
        definition.swap(0, 1)
        if append_z:
            definition.z(0)
        operation.definition = definition
        return operation

    def build_target(append_z=False):
        target = Target(num_qubits=2)
        target.add_instruction(
            permutation_pulse(append_z), {(0, 1): InstructionProperties(error=0.23)}
        )
        target.add_instruction(SwapGate(), {(0, 1): InstructionProperties(error=0.15)})
        return target

    circuit = QuantumCircuit(2, name="probe")
    circuit.append(permutation_pulse(), [0, 1])
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    backend = SimpleNamespace(name="native", target=build_target())
    monkeypatch.setattr(workload, "resolve_backend", lambda _: backend)
    work = workload.Workload.from_dataset(dataset).set_target("native")
    spec = StrategySpec(optimization_level=0, layout_method="trivial")

    def estimated_error(cache):
        adjusted = work.adjust(
            strategies=[spec],
            objective={"estimated_error": 1},
            cache_root=tmp_path / cache,
        )
        return adjusted.selections["probe"].metrics["estimated_error"]

    assert estimated_error("shared") == pytest.approx(0.23)
    first_key = workload._calibration_fingerprint(backend)
    assert first_key not in {"unknown", "none"}
    backend.target = build_target()
    assert workload._calibration_fingerprint(backend) == first_key
    backend.target = build_target(append_z=True)
    assert estimated_error("fresh") == pytest.approx(0.15)
    assert estimated_error("shared") == pytest.approx(0.15)


def test_workload_cache_tracks_the_target_pauli_evolution_operator(
    tmp_path, monkeypatch
):
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import SparsePauliOp
    from qiskit.transpiler import InstructionProperties

    def evolution(axis):
        return PauliEvolutionGate(SparsePauliOp(axis), time=0.2)

    native_axis = "Z"

    def resolve(_):
        target = Target(num_qubits=1)
        target.add_instruction(
            evolution(native_axis), {(0,): InstructionProperties(error=0.25)}
        )
        target.add_instruction(
            RZGate(Parameter("angle")), {(0,): InstructionProperties(error=0.125)}
        )
        return SimpleNamespace(name="calibrated-hardware", target=target)

    circuit = QuantumCircuit(1, name="evolution")
    circuit.append(evolution("Z"), [0])
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    work = workload.Workload.from_dataset(dataset).set_target("calibrated-hardware")
    monkeypatch.setattr(workload, "resolve_backend", resolve)
    compile_ensemble = workload.compile_ensemble
    compiled = []

    def record_compile(circuit, **options):
        instances, metrics = compile_ensemble(circuit, **options)
        compiled.append(instances[0].data[0].operation.name)
        return instances, metrics

    monkeypatch.setattr(workload, "compile_ensemble", record_compile)
    baseline = StrategySpec(optimization_level=1, routing_method="sabre")

    def estimated_error(cache):
        result = work.adjust(
            strategies=[baseline],
            objective={"estimated_error": 1},
            cache_root=tmp_path / cache,
        )
        return result.selections["evolution"].metrics["estimated_error"]

    assert estimated_error("shared") == pytest.approx(0.25)
    assert estimated_error("shared") == pytest.approx(0.25)
    assert compiled == ["PauliEvolution"]

    native_axis = "X"
    fresh = estimated_error("fresh")
    assert fresh == pytest.approx(0.125)
    assert estimated_error("shared") == fresh
    assert estimated_error("shared") == fresh
    assert compiled == ["PauliEvolution", "rz", "rz"]


class _TargetDispatchBackend(GenericBackendV2):
    def __init__(self, target):
        from qiskit.providers.basic_provider import BasicSimulator

        super().__init__(target.num_qubits, basis_gates=["x"], seed=0)
        self._target = target
        self.simulator = BasicSimulator()
        self.executions = []

    def run(self, run_input, *, shots, seed_simulator=None):
        # Interpret the exact operation name using the backend's target.
        physical = run_input.copy_empty_like()
        for entry in run_input.data:
            name = entry.operation.name
            qargs = tuple(run_input.find_bit(bit).index for bit in entry.qubits)
            assert self.target.instruction_supported(operation_name=name, qargs=qargs)
            registered = self.target.operation_from_name(name)
            physical.append(registered, entry.qubits, entry.clbits)
        job = self.simulator.run(physical, shots=shots, seed_simulator=seed_simulator)
        self.executions.append((run_input, job.result().get_counts()))
        return job


def test_workload_cache_preserves_required_native_alias(tmp_path, monkeypatch):
    from qiskit import qpy
    from qiskit.circuit import Measure
    from qiskit.circuit.library import ZGate
    from qiskit.quantum_info import Operator
    from qiskit.transpiler import InstructionProperties

    target = Target(num_qubits=1)
    target.add_instruction(ZGate(), {(0,): InstructionProperties(error=0.5)}, name="x")
    target.add_instruction(
        XGate(), {(0,): InstructionProperties(error=0.125)}, name="drive_x"
    )
    target.add_instruction(Measure(), {(0,): InstructionProperties(error=0.0)})

    circuit = QuantumCircuit(1, 1, name="pulse")
    circuit.x(0)
    circuit.measure(0, 0)
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    backend = _TargetDispatchBackend(target)
    monkeypatch.setattr(workload, "resolve_backend", lambda _: backend)
    compile_ensemble = workload.compile_ensemble
    compiled = []

    def record_compile(*args, **kwargs):
        result = compile_ensemble(*args, **kwargs)
        compiled.append(result[0][0])
        return result

    monkeypatch.setattr(workload, "compile_ensemble", record_compile)
    work = workload.Workload.from_dataset(dataset).set_target("alias-backend")
    spec = StrategySpec(optimization_level=1, routing_method="sabre")
    cache_root = tmp_path / "cache"
    for _ in range(2):
        result = work.adjust(
            strategies=[spec],
            objective={"estimated_error": 1},
            cache_root=cache_root,
            execute=True,
            shots=8,
        )
        metrics = result.selections["pulse"].metrics
        assert metrics["estimated_error"] == pytest.approx(0.125)
        assert metrics["raw_parity_expval"] == -1.0

    assert len(compiled) == 1
    expected_names = ["drive_x", "measure"]
    assert [
        [entry.operation.name for entry in submitted.data]
        for submitted, _ in backend.executions
    ] == [expected_names, expected_names]
    (artifact,) = cache_root.rglob("compiled.qpy")
    with artifact.open("rb") as handle:
        (raw,) = qpy.load(handle)
    for restored in (compiled[0], raw):
        assert [entry.operation.name for entry in restored.data] == expected_names
        np.testing.assert_allclose(
            Operator(restored.data[0].operation).data, XGate().to_matrix(), atol=1e-12
        )


def test_workload_cache_preserves_pauli_twirls_of_required_alias(tmp_path, monkeypatch):
    from qiskit import qpy
    from qiskit.circuit import Measure
    from qiskit.circuit.library import CXGate, CZGate, IGate, YGate, ZGate
    from qiskit.quantum_info import Operator
    from qiskit.transpiler import InstructionProperties

    target = Target(num_qubits=2)
    for operation in (IGate(), XGate(), YGate(), ZGate(), Measure()):
        target.add_instruction(
            operation, {(qubit,): InstructionProperties(error=0.0) for qubit in (0, 1)}
        )
    target.add_instruction(
        CZGate(), {(0, 1): InstructionProperties(error=0.5)}, name="cx"
    )
    target.add_instruction(
        CXGate(), {(0, 1): InstructionProperties(error=0.125)}, name="drive_cx"
    )
    backend = _TargetDispatchBackend(target)
    circuit = QuantumCircuit(2, 2, name="pair")
    circuit.x(0)
    circuit.cx(0, 1)
    expected = Operator(circuit)
    circuit.measure([0, 1], [0, 1])
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    monkeypatch.setattr(workload, "resolve_backend", lambda _: backend)

    compiler = workload.compile_ensemble
    compiled_sizes = []

    def record_compile(*args, **kwargs):
        result = compiler(*args, **kwargs)
        compiled_sizes.append(len(result[0]))
        return result

    monkeypatch.setattr(workload, "compile_ensemble", record_compile)
    count = 8
    spec = StrategySpec(
        optimization_level=1,
        routing_method="sabre",
        pauli_twirling=True,
        num_twirls=count,
        seed_suppression=7,
    )
    cache_root = tmp_path / "cache"
    work = workload.Workload.from_dataset(dataset).set_target("alias-backend")
    for _ in range(2):
        result = work.adjust(
            strategies=[spec],
            objective={"estimated_error": 1},
            cache_root=cache_root,
            execute=True,
            shots=2 * count,
        )
        metrics = result.selections["pair"].metrics
        assert metrics["twirl_instances"] == count
        assert metrics["estimated_error"] == pytest.approx(0.125)

    assert compiled_sizes == [1, count]
    expected_counts = [{"11": 2 * count}, *[{"11": 2}] * count]
    assert [counts for _, counts in backend.executions] == expected_counts * 2
    submissions = [submitted for submitted, _ in backend.executions]
    cold = submissions[1 : count + 1]
    warm = submissions[count + 2 :]

    payloads = []
    for artifact in cache_root.rglob("compiled.qpy"):
        with artifact.open("rb") as handle:
            payloads.append(qpy.load(handle))
    assert sorted(map(len, payloads)) == [1, count]
    (raw,) = (payload for payload in payloads if len(payload) == count)

    def signature(program):
        unitary = QuantumCircuit(2, global_phase=program.global_phase)
        gates = []
        for entry in program.data:
            qubits = tuple(program.find_bit(bit).index for bit in entry.qubits)
            gates.append((entry.operation.name, qubits))
            if entry.operation.name != "measure":
                unitary.append(entry.operation, qubits)
        assert Operator(unitary).equiv(expected)
        assert [name for name, qubits in gates if len(qubits) == 2] == ["drive_cx"]
        return tuple(gates)

    signatures = list(map(signature, cold))
    assert len(set(signatures)) > 1
    assert signatures == list(map(signature, warm)) == list(map(signature, raw))


@pytest.mark.parametrize(
    "stage, before, after",
    [("scheduling", "asap", "alap"), ("translation", "translator", "synthesis")],
)
def test_backend_stage_plugin_changes_invalidate_workload_cache(
    tmp_path, monkeypatch, stage, before, after
):
    circuit = QuantumCircuit(2, 2, name="q")
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.measure([0, 1], [0, 1])
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    backend = GenericBackendV2(2, seed=0)
    monkeypatch.setattr(workload, "resolve_backend", lambda _: backend)
    work = workload.Workload.from_dataset(dataset).set_target("backend")
    spec = StrategySpec(optimization_level=1, routing_method="sabre")
    plugin = before
    monkeypatch.setattr(
        backend, f"get_{stage}_stage_plugin", lambda: plugin, raising=False
    )

    def adjust(root):
        result = work.adjust(
            strategies=[spec], cache_root=tmp_path / root, profile=True
        )
        return result.selections["q"].metrics["pass_profile"]

    original = adjust("shared")
    assert adjust("shared") == original

    plugin = after
    updated = adjust("shared")
    fresh = adjust("fresh")
    assert [p["name"] for p in updated["passes"]] != [
        p["name"] for p in original["passes"]
    ]
    assert [p["name"] for p in updated["passes"]] == [
        p["name"] for p in fresh["passes"]
    ]
    assert adjust("shared") == updated


def test_target_measurement_groups_invalidate_cached_schedules(tmp_path, monkeypatch):
    circuit = QuantumCircuit(2, 2, name="measured")
    circuit.x(0)
    circuit.x(0)
    circuit.x(1)
    circuit.measure([0, 1], [0, 1])
    source = save_dataset(tmp_path / "dataset", [circuit])
    backend = GenericBackendV2(2, seed=0)
    backend.target.concurrent_measurements = [[0, 1]]
    monkeypatch.setattr(backend, "get_scheduling_stage_plugin", lambda: "alap", False)
    monkeypatch.setattr(workload, "resolve_backend", lambda _: backend)
    builtin_schedule = AlapSchedulingPassManager.pass_manager

    def schedule_measurement_groups(plugin, config, optimization_level=None):
        # A backend scheduler can consult the target's measurement groups.
        config = copy(config)
        groups = config.target.concurrent_measurements
        config.scheduling_method = (
            "alap" if any(len(group) > 1 for group in groups) else "asap"
        )
        return builtin_schedule(plugin, config, optimization_level)

    monkeypatch.setattr(
        AlapSchedulingPassManager, "pass_manager", schedule_measurement_groups
    )
    schedules = []

    def record_run(backend, instances, metrics, *, shots, **options):
        schedules.append(instances[0].op_start_times)
        return EnsembleRun(counts={"00": shots})

    monkeypatch.setattr(workload, "run_ensemble", record_run)
    work = workload.Workload.from_dataset(source).set_target("backend")
    candidate = StrategySpec(optimization_level=0)

    def adjust(cache):
        work.adjust(
            strategies=[candidate],
            objective={"depth": 1},
            execute=True,
            cache_root=tmp_path / cache,
        )
        return schedules[-1]

    before = adjust("shared")
    assert adjust("shared") == before
    backend.target.concurrent_measurements = [[0], [1]]
    after = adjust("fresh")
    assert after != before
    assert adjust("shared") == after


@pytest.mark.parametrize("inherited_target", [False, True], ids=["stock", "inherited"])
def test_workload_cache_reuses_globally_timed_targets(
    tmp_path, monkeypatch, inherited_target
):
    from qiskit.circuit import Delay
    from qiskit.transpiler import InstructionProperties

    class InheritedTarget(Target):
        pass

    class TimingBackend(GenericBackendV2):
        def get_scheduling_stage_plugin(self):
            return "alap"

    x_ticks = 8

    def resolve(_spec):
        backend = TimingBackend(1, basis_gates=["x"], seed=0)
        target_type = InheritedTarget if inherited_target else Target
        target = target_type(num_qubits=1, dt=1e-9)
        target.add_instruction(
            XGate(), {None: InstructionProperties(duration=x_ticks * 1e-9)}
        )
        target.add_instruction(Measure(), {None: InstructionProperties(duration=16e-9)})
        target.add_instruction(Delay(Parameter("duration")))
        backend._target = target
        return backend

    monkeypatch.setattr(workload, "resolve_backend", resolve)
    circuit = QuantumCircuit(1, 1, name="measured")
    circuit.x(0)
    circuit.measure(0, 0)
    source = save_dataset(tmp_path / "dataset", [circuit])
    work = workload.Workload.from_dataset(source).set_target("global-timing")
    spec = StrategySpec(optimization_level=1, routing_method="sabre")
    compile_ensemble = workload.compile_ensemble
    compilations = []
    schedules = []

    def record_compile(circuit, **options):
        compilations.append(options["spec"])
        return compile_ensemble(circuit, **options)

    def record_run(backend, instances, metrics, *, shots, **options):
        schedules.append(instances[0].op_start_times)
        return EnsembleRun(counts={"1": shots})

    monkeypatch.setattr(workload, "compile_ensemble", record_compile)
    monkeypatch.setattr(workload, "run_ensemble", record_run)

    def adjust():
        work.adjust(
            strategies=[spec],
            objective={"depth": 1},
            execute=True,
            cache_root=tmp_path / "cache",
        )
        return schedules[-1]

    assert adjust() == [0, 8]
    assert adjust() == [0, 8]
    assert compilations == [spec]

    x_ticks = 12
    assert adjust() == [0, 12]
    assert adjust() == [0, 12]
    assert compilations == [spec, spec]


def test_backend_duration_override_invalidates_cached_schedules(tmp_path, monkeypatch):
    from qiskit.circuit import Delay
    from qiskit.transpiler import InstructionProperties

    circuit = QuantumCircuit(1, 1, name="measured")
    circuit.x(0)
    circuit.measure(0, 0)
    source = save_dataset(tmp_path / "dataset", [circuit])
    x_duration = 4

    class TimingBackend(GenericBackendV2):
        def get_scheduling_stage_plugin(self):
            return "alap"

        @property
        def instruction_durations(self):
            return InstructionDurations(
                [("x", (0,), x_duration, "dt"), ("measure", (0,), 8, "dt")], dt=1e-9
            )

    backend = TimingBackend(1, ["x"], seed=0)
    target = Target(num_qubits=1, dt=1e-9)
    target.add_instruction(XGate(), {(0,): InstructionProperties(duration=4e-9)})
    target.add_instruction(Measure(), {(0,): InstructionProperties(duration=8e-9)})
    target.add_instruction(Delay(Parameter("t")), {(0,): None})
    backend._target = target
    monkeypatch.setattr(workload, "resolve_backend", lambda _: backend)
    builtin_schedule = AlapSchedulingPassManager.pass_manager

    def schedule_from_backend(plugin, config, optimization_level=None):
        # This scheduling plugin uses the backend timing table in its config.
        config = copy(config)
        config.target = None
        return builtin_schedule(plugin, config, optimization_level)

    monkeypatch.setattr(
        AlapSchedulingPassManager, "pass_manager", schedule_from_backend
    )
    schedules = []

    def record_run(backend, instances, metrics, *, shots, **options):
        schedules.append(instances[0].op_start_times)
        return EnsembleRun(counts={"1": shots})

    monkeypatch.setattr(workload, "run_ensemble", record_run)
    candidate = StrategySpec(optimization_level=1, routing_method="sabre")
    work = workload.Workload.from_dataset(source).set_target("backend")

    def adjust(cache):
        work.adjust(
            strategies=[candidate],
            objective={"depth": 1},
            execute=True,
            cache_root=tmp_path / cache,
        )
        return schedules[-1]

    assert adjust("shared") == [0, 4]
    assert adjust("shared") == [0, 4]

    x_duration = 12
    assert adjust("fresh") == [0, 12]
    assert adjust("shared") == [0, 12]
    assert adjust("shared") == [0, 12]


@pytest.mark.parametrize("duration_source", ["updated", "replaced", "computed"])
def test_target_duration_table_invalidates_cached_schedules(
    tmp_path, monkeypatch, duration_source
):
    from qiskit.circuit import Delay
    from qiskit.transpiler import InstructionProperties

    circuit = QuantumCircuit(1, 1, name="measured")
    circuit.x(0)
    circuit.measure(0, 0)
    source = save_dataset(tmp_path / "dataset", [circuit])
    x_duration = 4

    class ComputedDurations(InstructionDurations):
        def get(self, inst, qubits, unit="dt", parameters=None):
            if getattr(inst, "name", inst) == "x":
                return self._convert_unit(x_duration, "dt", unit)
            return super().get(inst, qubits, unit=unit, parameters=parameters)

    class TimingTarget(Target):
        def durations(self):
            table_type = (
                ComputedDurations
                if duration_source == "computed"
                else InstructionDurations
            )
            ticks = 4 if duration_source == "computed" else x_duration
            return table_type(
                [("x", (0,), ticks, "dt"), ("measure", (0,), 8, "dt")], dt=1e-9
            )

    backend = GenericBackendV2(1, ["x"], seed=0)
    target_type = Target if duration_source == "updated" else TimingTarget
    target = target_type(num_qubits=1, dt=1e-9)
    target.add_instruction(XGate(), {(0,): InstructionProperties(duration=4e-9)})
    target.add_instruction(Measure(), {(0,): InstructionProperties(duration=8e-9)})
    target.add_instruction(Delay(Parameter("t")), {(0,): None})
    backend._target = target
    monkeypatch.setattr(backend, "get_scheduling_stage_plugin", lambda: "alap", False)
    monkeypatch.setattr(workload, "resolve_backend", lambda _: backend)
    compile_ensemble = workload.compile_ensemble
    compilations = []
    schedules = []

    def record_compile(circuit, **options):
        compilations.append(options["spec"])
        return compile_ensemble(circuit, **options)

    def record_run(backend, instances, metrics, *, shots, **options):
        compiled = instances[0]
        schedules.append(
            [
                (inst.operation.name, start)
                for inst, start in zip(
                    compiled.data, compiled.op_start_times, strict=True
                )
            ]
        )
        return EnsembleRun(counts={"1": shots})

    monkeypatch.setattr(workload, "compile_ensemble", record_compile)
    monkeypatch.setattr(workload, "run_ensemble", record_run)
    candidate = StrategySpec(optimization_level=1, routing_method="sabre")
    work = workload.Workload.from_dataset(source).set_target("backend")

    def adjust(cache):
        work.adjust(
            strategies=[candidate],
            objective={"depth": 1},
            execute=True,
            cache_root=tmp_path / cache,
        )
        return schedules[-1]

    before = adjust("shared")
    assert adjust("shared") == before

    x_duration = 12
    if duration_source == "updated":
        target.durations().update([("x", (0,), x_duration, "dt")])
    after = adjust("fresh")
    assert after != before
    assert adjust("shared") == after
    assert adjust("shared") == after
    expected_compilations = 5 if duration_source == "computed" else 3
    assert compilations == [candidate] * expected_compilations


def test_workload_caches_exact_target_parameter_expressions(tmp_path, monkeypatch):
    circuit = QuantumCircuit(1, 1, name="measured")
    circuit.rx(0.3, 0)
    circuit.measure(0, 0)
    source = save_dataset(tmp_path / "dataset", [circuit])
    coefficient = 2.0

    def resolve(_spec):
        target = Target(num_qubits=1)
        target.add_instruction(RXGate(coefficient * Parameter("theta")), {(0,): None})
        target.add_instruction(Measure(), {(0,): None})
        return SimpleNamespace(name="backend", target=target)

    monkeypatch.setattr(workload, "resolve_backend", resolve)
    compile_ensemble = workload.compile_ensemble
    compiled = []

    def record_compile(*args, **kwargs):
        result = compile_ensemble(*args, **kwargs)
        compiled.append(result)
        return result

    monkeypatch.setattr(workload, "compile_ensemble", record_compile)
    candidate = StrategySpec(optimization_level=1, routing_method="sabre")
    work = workload.Workload.from_dataset(source).set_target("backend")

    def adjust():
        return (
            work.adjust(
                strategies=[candidate],
                objective={"depth": 1},
                cache_root=tmp_path / "cache",
            )
            .selections["measured"]
            .metrics
        )

    original = adjust()
    assert adjust() == original
    assert len(compiled) == 1

    coefficient = nextafter(coefficient, float("inf"))
    changed = adjust()
    assert adjust() == changed
    assert len(compiled) == 2


def test_sabre_trial_count_invalidates_workload_cache(tmp_path, monkeypatch):
    circuit = QuantumCircuit(7, name="routed")
    interactions = [
        (0, 2),
        (4, 6),
        (0, 4),
        (3, 4),
        (3, 6),
        (3, 4),
        (1, 2),
        (1, 3),
        (3, 4),
        (5, 6),
        (2, 5),
        (2, 3),
        (1, 4),
        (1, 4),
        (3, 4),
        (1, 5),
        (2, 3),
        (2, 5),
        (2, 5),
        (0, 1),
    ]
    for first, second in interactions:
        circuit.cx(first, second)
    source = save_dataset(tmp_path / "dataset", [circuit])
    backend = GenericBackendV2(7, coupling_map=CouplingMap.from_line(7), seed=0)
    monkeypatch.setattr(workload, "resolve_backend", lambda _: backend)
    monkeypatch.delitem(builtin_plugins.CONFIG, "sabre_all_threads", raising=False)
    monkeypatch.delenv("QISKIT_SABRE_ALL_THREADS", raising=False)
    monkeypatch.setattr(builtin_plugins, "default_num_processes", lambda: 16)
    compile_ensemble = workload.compile_ensemble
    compile_count = 0

    def record_compile(*args, **kwargs):
        nonlocal compile_count
        compile_count += 1
        return compile_ensemble(*args, **kwargs)

    monkeypatch.setattr(workload, "compile_ensemble", record_compile)
    work = workload.Workload.from_dataset(source).set_target("backend")
    candidate = StrategySpec(optimization_level=1, routing_method="sabre")

    def adjust(cache):
        return (
            work.adjust(
                strategies=[candidate],
                objective={"depth": 1},
                cache_root=tmp_path / cache,
            )
            .selections["routed"]
            .metrics
        )

    before = adjust("shared")
    assert adjust("shared") == before
    assert compile_count == 1

    monkeypatch.setenv("QISKIT_SABRE_ALL_THREADS", "1")
    fresh = adjust("fresh")
    changed = adjust("shared")
    assert (changed["depth"], changed["two_qubit_ops"]) == (
        fresh["depth"],
        fresh["two_qubit_ops"],
    )
    assert compile_count == 3
    assert adjust("shared") == changed
    monkeypatch.delenv("QISKIT_SABRE_ALL_THREADS")
    assert adjust("shared") == before
    assert compile_count == 3


def test_transpiler_plugin_upgrade_invalidates_workload_cache(tmp_path, monkeypatch):
    group = "qiskit.transpiler.translation"
    name = "qbalance-audit-translator"
    module_name = "qbalance_audit_translator"
    circuit = QuantumCircuit(2, 2, name="q")
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.measure([0, 1], [0, 1])
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    backend = GenericBackendV2(2, seed=0)
    monkeypatch.setattr(backend, "get_translation_stage_plugin", lambda: name, False)
    monkeypatch.setattr(workload, "resolve_backend", lambda _: backend)
    work = workload.Workload.from_dataset(dataset).set_target("backend")
    spec = StrategySpec(optimization_level=1, routing_method="sabre")

    def install(version):
        site = tmp_path / version
        dist_info = site / f"qbalance_audit_translator-{version}.dist-info"
        dist_info.mkdir(parents=True)
        (dist_info / "METADATA").write_text(
            f"Name: {name}\nVersion: {version}\n", encoding="utf-8"
        )
        (dist_info / "entry_points.txt").write_text(
            f"[{group}]\n{name} = {module_name}:Translator\n",
            encoding="utf-8",
        )
        return site

    def adjust(site, translator, root):
        with monkeypatch.context() as scoped:
            module = ModuleType(module_name)
            module.Translator = translator
            scoped.setitem(sys.modules, module_name, module)
            scoped.syspath_prepend(str(site))
            scoped.setitem(
                ExtensionManager.ENTRY_POINT_CACHE,
                group,
                list(entry_points(group=group)),
            )
            result = work.adjust(
                strategies=[spec], cache_root=tmp_path / root, profile=True
            )
        return result.selections["q"].metrics["pass_profile"]

    old_plugin = install("1.0"), BasisTranslatorPassManager
    new_plugin = install("2.0"), UnitarySynthesisPassManager
    original = adjust(*old_plugin, "shared")
    assert adjust(*old_plugin, "shared") == original
    first_upgrade = adjust(*new_plugin, "shared")
    fresh_upgrade = adjust(*new_plugin, "fresh")
    original_passes = [p["name"] for p in original["passes"]]
    upgrade_passes = [p["name"] for p in fresh_upgrade["passes"]]
    assert upgrade_passes != original_passes
    assert [p["name"] for p in first_upgrade["passes"]] == upgrade_passes
    assert adjust(*new_plugin, "shared") == first_upgrade


@pytest.mark.parametrize("change_standard", [False, True])
def test_workload_cache_respects_equivalence_changes(tmp_path, change_standard):
    # Qiskit's global library is shared and adding/removing rules can alter
    # its graph order. Run the public API in an isolated session.
    script = dedent("""
        import sys
        from pathlib import Path

        from qiskit import QuantumCircuit
        from qiskit.circuit import Gate, SessionEquivalenceLibrary
        from qiskit.circuit.equivalence_library import StandardEquivalenceLibrary

        from qbalance.dataset import save_dataset
        from qbalance.strategies import StrategySpec
        from qbalance.workflow.workload import Workload

        root = Path(sys.argv[1])
        gate = Gate("qbalance_session_cache_probe", 1, [])
        circuit = QuantumCircuit(1, 1, name="probe")
        circuit.append(gate, [0])
        circuit.measure(0, 0)
        source = save_dataset(root / "dataset", [circuit])
        work = Workload.from_dataset(source).set_target("fake:generic:2")
        spec = StrategySpec(optimization_level=0)

        libraries = [SessionEquivalenceLibrary]
        if sys.argv[2] == "True":
            libraries.append(StandardEquivalenceLibrary)

        def depth(cache_root):
            result = work.adjust(
                strategies=[spec], objective={"depth": 1}, cache_root=cache_root
            )
            return result.selections["probe"].metrics["depth"]

        one = QuantumCircuit(1)
        one.x(0)
        for library in libraries:
            library.set_entry(gate, [one])
        assert depth(root / "shared") == 2

        two = QuantumCircuit(1)
        two.sx(0)
        two.sx(0)
        for library in libraries:
            library.set_entry(gate, [two])
        assert depth(root / "fresh") == 3
        assert depth(root / "shared") == 3
        """)
    result = subprocess.run(
        [
            sys.executable,
            "-W",
            "error",
            "-c",
            script,
            str(tmp_path),
            str(change_standard),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("callback", ["execution", "scoring"])
def test_workload_refreshes_compiler_inputs_after_trial_callbacks(tmp_path, callback):
    # Keep the changed session equivalence local to this workload process.
    script = dedent("""
        import sys
        from pathlib import Path

        from qiskit import QuantumCircuit
        from qiskit.circuit import SessionEquivalenceLibrary
        from qiskit.circuit.library import XGate
        from qiskit.providers.fake_provider import GenericBackendV2

        from qbalance.dataset import save_dataset
        from qbalance.execution.ensemble import EnsembleRun
        from qbalance.objectives import Objective
        from qbalance.strategies import StrategySpec
        from qbalance.workflow import workload

        root, callback = Path(sys.argv[1]), sys.argv[2]
        circuit = QuantumCircuit(1, 1, name="probe")
        circuit.x(0)
        circuit.measure(0, 0)
        dataset = save_dataset(root / "dataset", [circuit])
        backend = GenericBackendV2(1, basis_gates=["sx", "rz"], seed=1)
        workload.resolve_backend = lambda _: backend
        work = workload.Workload.from_dataset(dataset).set_target("refreshable")
        spec = StrategySpec(optimization_level=0)

        replacement = QuantumCircuit(1)
        replacement.rz(0.7, 0)
        replacement.sx(0)
        replacement.sx(0)
        replacement.rz(0.7, 0)

        def refresh_equivalences():
            SessionEquivalenceLibrary.set_entry(XGate(), [replacement])

        def run_ensemble(*args, shots, **kwargs):
            refresh_equivalences()
            return EnsembleRun({"1": shots})

        class RefreshingObjective(Objective):
            def score(self, metrics):
                refresh_equivalences()
                return super().score(metrics)

        workload.run_ensemble = run_ensemble

        def depth(directory, refresh=False):
            objective = {"depth": 1}
            if refresh and callback == "scoring":
                objective = RefreshingObjective(objective)
            result = work.adjust(
                strategies=[spec],
                objective=objective,
                execute=refresh and callback == "execution",
                cache_root=root / directory,
            )
            return result.evaluation_history["probe"][0].metrics["depth"]

        before = depth("shared")
        updated = depth("shared", refresh=True)
        fresh = depth("fresh")
        assert before != fresh, (before, fresh)
        assert updated == fresh, (updated, fresh)
        """)
    result = subprocess.run(
        [sys.executable, "-W", "error", "-c", script, str(tmp_path), callback],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_workload_passes_the_same_schedule_to_execution_on_cache_hits(
    tmp_path, monkeypatch
):
    circuit = QuantumCircuit(2, 2, name="q")
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.measure([0, 1], [0, 1])
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    backend = GenericBackendV2(2, seed=0)
    monkeypatch.setattr(backend, "get_scheduling_stage_plugin", lambda: "alap", False)
    monkeypatch.setattr(workload, "resolve_backend", lambda _: backend)
    work = workload.Workload.from_dataset(dataset).set_target("backend")
    schedules = []

    def record_run(backend, instances, metrics, *, shots, **options):
        schedules.append(instances[0].op_start_times)
        return EnsembleRun(counts={"00": shots})

    monkeypatch.setattr(workload, "run_ensemble", record_run)
    spec = StrategySpec(optimization_level=1, routing_method="sabre")
    options = {"strategies": [spec], "execute": True, "cache_root": tmp_path / "shared"}
    work.adjust(**options)

    def unexpected_compile(*args, **kwargs):
        pytest.fail("expected the compiled circuit to come from the cache")

    monkeypatch.setattr(workload, "compile_ensemble", unexpected_compile)
    work.adjust(**options)
    assert len(schedules) == 2
    assert schedules[0] == schedules[1]


@pytest.mark.parametrize(
    "seed_options, compile_count",
    [
        ({"seed_transpiler": None}, 2),
        ({"measurement_twirling": True, "seed_suppression": None}, 2),
        ({"pauli_twirling": True, "seed_suppression": None}, 2),
        ({"measurement_twirling": True, "seed_suppression": 0}, 1),
        ({"seed_suppression": None}, 1),
    ],
)
def test_compile_cache_respects_active_random_seeds(
    tmp_path, monkeypatch, seed_options, compile_count
):
    circuit = QuantumCircuit(2, 2, name="q")
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.measure([0, 1], [0, 1])
    dataset = save_dataset(tmp_path / "dataset", [circuit])
    work = workload.Workload.from_dataset(dataset).set_target("fake:generic:2")
    candidate = StrategySpec(optimization_level=2, **seed_options)
    compile_circuit = workload.compile_ensemble
    compiled = []

    def record_compile(circuit, *, spec, **kwargs):
        compiled.append(spec)
        return compile_circuit(circuit, spec=spec, **kwargs)

    monkeypatch.setattr(workload, "compile_ensemble", record_compile)
    for _ in range(2):
        work.adjust(
            strategies=[candidate], objective={"depth": 1}, cache_root=tmp_path / "work"
        )

    assert compiled.count(candidate) == compile_count
    assert len(compiled) == compile_count + 1  # The seeded baseline reused its entry.


def test_circuit_without_a_fingerprint_skips_the_cache(tmp_path, monkeypatch):
    circuit = QuantumCircuit(1)
    circuit.x(0)

    def no_fingerprint(circuit):
        raise ValueError("unserializable circuit")

    def unexpected_entry(*args, **kwargs):
        pytest.fail("a circuit without a fingerprint cannot identify a cache entry")

    monkeypatch.setattr(workload, "fingerprint_circuit", no_fingerprint)
    monkeypatch.setattr(workload, "get_entry", unexpected_entry)
    monkeypatch.setattr(workload, "compile_ensemble", lambda qc, **kwargs: ([qc], {}))
    instances, _ = workload._compile_cached(
        circuit, object(), StrategySpec(), False, tmp_path
    )
    assert instances == [circuit]


def test_workload_caches_custom_gates_without_conflating_definitions_or_parameters(
    tmp_path, monkeypatch
):
    def with_custom_gates(parameter, rotation):
        circuit = QuantumCircuit(1, 1, name="same_name")
        for name, operation in zip(
            ("custom_rotation", "custom_y", "custom_z"), (rotation, "ry", "rz")
        ):
            definition = QuantumCircuit(1, name=name)
            getattr(definition, operation)(parameter, 0)
            circuit.append(definition.to_gate(), [0])
        circuit.measure(0, 0)
        return circuit

    compile_ensemble = workload.compile_ensemble
    load_ensemble = workload.load_compiled_ensemble
    compiled = []
    restored = []

    def record_compile(*args, **kwargs):
        result = compile_ensemble(*args, **kwargs)
        compiled.append(result[0][0])
        return result

    def record_load(*args, **kwargs):
        result = load_ensemble(*args, **kwargs)
        if result is not None:
            restored.append(result[0][0])
        return result

    monkeypatch.setattr(workload, "compile_ensemble", record_compile)
    monkeypatch.setattr(workload, "load_compiled_ensemble", record_load)
    source = tmp_path / "dataset"
    strategy = StrategySpec(optimization_level=1, routing_method="sabre")

    def adjust():
        return (
            workload.Workload.from_path(source)
            .set_target("fake:generic:2")
            .adjust(
                strategies=[strategy],
                objective={"depth": 1},
                cache_root=tmp_path / "cache",
            )
        )

    theta = Parameter("theta")
    save_dataset(source, [with_custom_gates(theta, "rx")])
    first = adjust()
    warm = [adjust() for _ in range(8)]
    assert len(compiled) == 1
    assert len(restored) == 8
    assert all(result.selections == first.selections for result in warm)
    for cached in restored:
        assert set(cached.parameters) == {theta}
        assert not cached.assign_parameters({theta: 0.55}).parameters

    save_dataset(source, [with_custom_gates(theta, "ry")], overwrite=True)
    adjust()
    assert len(compiled) == 2
    assert len(restored) == 8

    distinct_theta = Parameter("theta")
    save_dataset(source, [with_custom_gates(distinct_theta, "ry")], overwrite=True)
    adjust()
    assert len(compiled) == 3
    assert len(restored) == 8
    assert set(compiled[-1].parameters) == {distinct_theta}


@pytest.mark.parametrize("combine", [add, sub])
def test_workload_caches_annotated_vector_bases_and_preserves_vector_identity(
    tmp_path, monkeypatch, combine
):
    from qiskit.circuit import (
        AnnotatedOperation,
        InverseModifier,
        ParameterVector,
        ParameterVectorElement,
    )
    from qiskit.circuit.library import RYGate

    axis = ParameterVector("axis", 2)
    phase = ParameterVector("phase", 2)
    amplitude = ParameterVector("amplitude", 1)
    definition = QuantumCircuit(1, name="custom_x")
    definition.rx(axis[0], 0)
    definition.rz(axis[1], 0)

    def vector_expression(first, second):
        return combine(first, 0.25 * second if combine is add else second)

    def annotated_circuit(expression):
        circuit = QuantumCircuit(1, 1, name="annotated_vectors")
        for gate in (definition.to_gate(), RYGate(expression), RZGate(amplitude[0])):
            circuit.append(AnnotatedOperation(gate, InverseModifier()), [0])
        circuit.measure(0, 0)
        return circuit

    compile_ensemble = workload.compile_ensemble
    load_ensemble = workload.load_compiled_ensemble
    compiled = []
    restored = []

    def record_compile(*args, **kwargs):
        result = compile_ensemble(*args, **kwargs)
        compiled.append(result[0][0])
        return result

    def record_load(*args, **kwargs):
        result = load_ensemble(*args, **kwargs)
        if result is not None:
            restored.append(result[0][0])
        return result

    monkeypatch.setattr(workload, "compile_ensemble", record_compile)
    monkeypatch.setattr(workload, "load_compiled_ensemble", record_load)
    source = tmp_path / "dataset"
    strategy = StrategySpec(optimization_level=1, routing_method="sabre")

    def adjust():
        return (
            workload.Workload.from_path(source)
            .set_target("fake:generic:2")
            .adjust(
                strategies=[strategy],
                objective={"depth": 1},
                cache_root=tmp_path / "cache",
            )
        )

    circuit = annotated_circuit(vector_expression(phase[0], phase[1]))
    save_dataset(source, [circuit])
    cold = adjust()
    warm = [adjust() for _ in range(8)]
    assert len(compiled) == 1
    assert len(restored) == 8
    assert all(result.selections == cold.selections for result in warm)

    bindings = {axis: [0.2, 0.3], phase: [0.7, 0.4], amplitude: [0.1]}
    expected = compiled[0].assign_parameters(bindings)
    for cached in restored:
        assert cached.parameters == circuit.parameters
        for element, original in zip(
            cached.parameters, circuit.parameters, strict=True
        ):
            assert isinstance(element, ParameterVectorElement)
            assert element.index == original.index
            assert element.vector[0].uuid == original.vector[0].uuid
        assert cached.assign_parameters(bindings).data == expected.data

    distinct_phase = ParameterVector("phase", 2)
    alternatives = (
        vector_expression(phase[1], phase[0]),
        phase[0] + 0.5 * phase[1],
        vector_expression(distinct_phase[0], distinct_phase[1]),
    )
    for calls, expression in enumerate(alternatives, start=2):
        changed = annotated_circuit(expression)
        save_dataset(source, [changed], overwrite=True)
        adjust()
        assert len(compiled) == calls
        assert len(restored) == 8
        assert compiled[-1].parameters == changed.parameters


def test_workload_caches_compiled_inputs_and_distinguishes_layouts(
    tmp_path, monkeypatch
):
    logical = QuantumCircuit(
        QuantumRegister(1, "left"),
        QuantumRegister(2, "right"),
        ClassicalRegister(1, "c"),
        name="laid_out",
    )
    logical.x(0)
    logical.measure(0, 0)
    backend = GenericBackendV2(4, seed=0)
    layouts = ([2, 0, 1], [2, 1, 0])
    first, second = [
        transpile(
            logical,
            backend,
            initial_layout=layout,
            optimization_level=1,
            seed_transpiler=0,
        )
        for layout in layouts
    ]
    assert first.data == second.data
    assert first.layout.initial_index_layout(filter_ancillas=True) == layouts[0]
    assert second.layout.initial_index_layout(filter_ancillas=True) == layouts[1]
    assert first.layout.initial_layout.get_registers() - set(first.qregs)

    compile_ensemble = workload.compile_ensemble
    compiled_layouts = []

    def record_compile(circuit, **kwargs):
        compiled_layouts.append(
            circuit.layout.initial_index_layout(filter_ancillas=True)
        )
        return compile_ensemble(circuit, **kwargs)

    monkeypatch.setattr(workload, "compile_ensemble", record_compile)
    source = tmp_path / "dataset"
    strategy = StrategySpec(optimization_level=1, routing_method="sabre")

    def adjust():
        return (
            workload.Workload.from_path(source)
            .set_target("fake:generic:4")
            .adjust(
                strategies=[strategy],
                objective={"depth": 1},
                cache_root=tmp_path / "cache",
            )
        )

    for index, circuit in enumerate((first, second), start=1):
        save_dataset(source, [circuit], overwrite=True)
        cold = adjust()
        warm = [adjust() for _ in range(8)]
        assert compiled_layouts == list(layouts[:index])
        assert all(result.selections == cold.selections for result in warm)


@pytest.fixture(
    params=[
        "python-subclass",
        "annotated-python-subclass",
        "circuit-argument",
        "nested-circuit-argument",
        "tuple-argument-subclass",
        "array-argument-subclass",
    ]
)
def unsafe_cache_circuit(request):
    from qiskit.circuit import AnnotatedOperation, Gate, Instruction, InverseModifier

    class CustomGate(Gate):
        def __init__(self):
            super().__init__("custom_x", 1, [])
            self.definition = QuantumCircuit(1, name="custom_body")
            self.definition.x(0)

    class CustomCircuit(QuantumCircuit):
        pass

    class CustomTuple(tuple):
        pass

    class CustomArray(np.ndarray):
        pass

    circuit = QuantumCircuit(1)
    if request.param == "python-subclass":
        operation = CustomGate()
    elif request.param == "annotated-python-subclass":
        operation = AnnotatedOperation(CustomGate(), InverseModifier())
    elif request.param == "circuit-argument":
        body = CustomCircuit(1, name="custom_argument")
        body.x(0)
        operation = Instruction("wrapper", 1, 0, [body])
    elif request.param == "nested-circuit-argument":
        body = QuantumCircuit(1, name="custom_argument")
        body.append(CustomGate(), [0])
        operation = Instruction("wrapper", 1, 0, [[(body,)]])
    elif request.param == "tuple-argument-subclass":
        operation = Instruction("wrapper", 1, 0, [CustomTuple((1, 2))])
    else:
        operation = Instruction("wrapper", 1, 0, [np.array([1, 2]).view(CustomArray)])
    circuit.append(operation, [0])
    return circuit


def test_unsafe_cache_input_skips_fingerprint_and_lookup(
    tmp_path, monkeypatch, unsafe_cache_circuit
):
    def unexpected_lookup(*args, **kwargs):
        pytest.fail("a lossy QPY circuit must bypass the compile cache")

    monkeypatch.setattr(workload, "fingerprint_circuit", unexpected_lookup)
    monkeypatch.setattr(workload, "load_compiled_ensemble", unexpected_lookup)
    monkeypatch.setattr(
        workload,
        "compile_ensemble",
        lambda circuit, **kwargs: ([circuit], {"depth": 1}),
    )

    instances, metrics = workload._compile_cached(
        unsafe_cache_circuit, object(), StrategySpec(), False, tmp_path
    )

    assert instances[0] is unsafe_cache_circuit
    assert metrics["depth"] == 1


def test_unsafe_compiled_instance_skips_storing_the_ensemble(
    tmp_path, monkeypatch, unsafe_cache_circuit
):
    circuit = QuantumCircuit(1)
    circuit.x(0)

    def unexpected_store(*args, **kwargs):
        pytest.fail("an ensemble with a lossy QPY instance must not be cached")

    monkeypatch.setattr(workload, "save_compiled", unexpected_store)
    monkeypatch.setattr(
        workload,
        "compile_ensemble",
        lambda qc, **kwargs: ([qc, unsafe_cache_circuit], {"twirl_instances": 2}),
    )

    instances, metrics = workload._compile_cached(
        circuit, object(), StrategySpec(), False, tmp_path
    )

    assert instances[1] is unsafe_cache_circuit
    assert metrics["twirl_instances"] == 2


def test_compile_cache_reuses_an_ordinary_nested_circuit_argument(
    tmp_path, monkeypatch
):
    from qiskit.circuit import Instruction

    body = QuantumCircuit(1, name="argument")
    body.h(0)
    circuit = QuantumCircuit(1, name="parent")
    circuit.append(Instruction("wrapper", 1, 0, [[("literal", body)]]), [0])
    calls = []

    def compile_ensemble(circuit, **kwargs):
        calls.append(circuit)
        return [circuit], {"depth": 1}

    monkeypatch.setattr(workload, "compile_ensemble", compile_ensemble)
    backend, spec = object(), StrategySpec()
    cold, cold_metrics = workload._compile_cached(
        circuit, backend, spec, False, tmp_path
    )
    warm, warm_metrics = workload._compile_cached(
        circuit, backend, spec, False, tmp_path
    )

    assert calls == [circuit]
    assert cold_metrics == warm_metrics == {"depth": 1}
    assert warm == cold
    (argument,) = warm[0].data[0].operation.params
    [(label, restored)] = argument
    assert type(argument) is list
    assert label == "literal"
    assert type(restored) is QuantumCircuit and restored == body


def test_compile_cache_preserves_noncommutative_expression_binding(
    tmp_path, monkeypatch
):
    first = Parameter("first")
    second = Parameter("second")
    circuit = QuantumCircuit(1, name="compound_subtraction")
    circuit.ry(first - 0.25 * second, 0)
    compile_ensemble = workload.compile_ensemble
    calls = []

    def record_compile(circuit, **kwargs):
        calls.append(circuit)
        return compile_ensemble(circuit, **kwargs)

    monkeypatch.setattr(workload, "compile_ensemble", record_compile)
    backend = GenericBackendV2(1, basis_gates=["ry"], seed=0)
    bindings = {first: 0.7, second: 0.4}
    for _ in range(2):
        instances, _ = workload._compile_cached(
            circuit, backend, StrategySpec(), False, tmp_path
        )
        bound = instances[0].assign_parameters(bindings)
        assert bound.data[0].operation.params == pytest.approx([0.6])
    assert len(calls) == 1


def test_workload_cache_preserves_partially_bound_rotations(tmp_path, monkeypatch):
    from qiskit import qpy
    from qiskit.quantum_info import Operator

    theta = Parameter("theta")
    offset = Parameter("offset")
    circuit = QuantumCircuit(2, name="mixed_controlled_u")
    # The RZ exercises dataset transport. Basis translation of the CU
    # introduces numeric substitutions in the compiled global phase.
    circuit.cu(0.5, 0.25, 0.75, theta, 0, 1)
    circuit.barrier()
    circuit.rz((theta * offset + 0.125).bind({offset: 0.25}), 1)
    source = save_dataset(tmp_path / "dataset", [circuit]).root
    cache_root = tmp_path / "cache"
    strategy = StrategySpec(optimization_level=1, routing_method="sabre")
    compile_ensemble = workload.compile_ensemble
    compiled = []

    def record_compile(*args, **kwargs):
        result = compile_ensemble(*args, **kwargs)
        compiled.append(result[0][0])
        return result

    monkeypatch.setattr(workload, "compile_ensemble", record_compile)
    for _ in range(2):
        workload.Workload.from_path(source).set_target("fake:generic:2").adjust(
            strategies=[strategy],
            objective={"depth": 1},
            cache_root=cache_root,
        )

    assert len(compiled) == 1
    cold = compiled[0]
    (artifact,) = cache_root.rglob("compiled.qpy")
    with artifact.open("rb") as handle:
        (raw,) = qpy.load(handle)
    (active,) = raw.parameters
    assert active.name == theta.name
    assert active.uuid == theta.uuid
    for value in (0.3, 0.8):
        bindings = {theta: value}
        expected = Operator.from_circuit(circuit.assign_parameters(bindings))
        cold_bound = Operator.from_circuit(cold.assign_parameters(bindings))
        raw_bound = Operator.from_circuit(raw.assign_parameters(bindings))
        np.testing.assert_allclose(cold_bound.data, expected.data, atol=1e-12)
        np.testing.assert_allclose(raw_bound.data, expected.data, atol=1e-12)


def test_workload_cache_reuses_rotations_after_symbolic_substitution(
    tmp_path, monkeypatch
):
    from qiskit import qpy
    from qiskit.quantum_info import Operator

    def rotation(theta, temporary_names=("temporary_a", "temporary_b"), offset=0.75):
        first, second = map(Parameter, temporary_names)
        inner = (0.5 * second + offset).subs({second: theta + 0.25})
        angle = (first - 0.125).subs({first: inner})
        circuit = QuantumCircuit(2, name="symbolic_rotation")
        circuit.r(angle, 0.25, 0)
        return circuit

    source = tmp_path / "dataset"
    cache_root = tmp_path / "cache"
    strategy = StrategySpec(optimization_level=1, routing_method="sabre")
    compile_ensemble = workload.compile_ensemble
    compiled = []

    def record_compile(*args, **kwargs):
        result = compile_ensemble(*args, **kwargs)
        compiled.append(result[0][0])
        return result

    def adjust():
        workload.Workload.from_path(source).set_target("fake:generic:2").adjust(
            strategies=[strategy],
            objective={"depth": 1},
            cache_root=cache_root,
        )

    monkeypatch.setattr(workload, "compile_ensemble", record_compile)
    theta = Parameter("theta")
    circuit = rotation(theta)
    save_dataset(source, [circuit])
    adjust()
    adjust()
    save_dataset(source, [rotation(theta, ("other_a", "other_b"))], overwrite=True)
    adjust()
    assert len(compiled) == 1

    (artifact,) = cache_root.rglob("compiled.qpy")
    with artifact.open("rb") as handle:
        (raw,) = qpy.load(handle)
    (active,) = raw.parameters
    assert active.uuid == theta.uuid
    for value in (0.3, 0.8):
        bindings = {theta: value}
        original = Operator.from_circuit(circuit.assign_parameters(bindings))
        cached = Operator.from_circuit(raw.assign_parameters(bindings))
        np.testing.assert_allclose(cached.data, original.data, atol=1e-12)

    for count, changed in enumerate(
        (rotation(theta, offset=0.5), rotation(Parameter("theta"))), start=2
    ):
        save_dataset(source, [changed], overwrite=True)
        adjust()
        assert len(compiled) == count


@pytest.mark.parametrize("parameter_shared", [False, True])
def test_compile_cache_reuses_bindable_annotated_outputs(
    tmp_path, monkeypatch, parameter_shared
):
    from qiskit.circuit import AnnotatedOperation, InverseModifier
    from qiskit.circuit.library import RYGate

    circuit = QuantumCircuit(1, name="plain")
    circuit.x(0)
    theta = Parameter("theta")
    output = QuantumCircuit(1, name="annotated_output")
    output.append(AnnotatedOperation(RYGate(theta), InverseModifier()), [0])
    if parameter_shared:
        output.rz(theta, 0)
    calls = []

    def record_compile(circuit, **kwargs):
        calls.append(circuit)
        return [output], {"depth": len(output.data)}

    monkeypatch.setattr(workload, "compile_ensemble", record_compile)
    backend = GenericBackendV2(1, basis_gates=["x", "ry", "rz"], seed=0)
    for _ in range(2):
        instances, _ = workload._compile_cached(
            circuit, backend, StrategySpec(), False, tmp_path
        )
        assert set(instances[0].parameters) == {theta}
        bound = instances[0].assign_parameters({theta: 0.7})
        assert bound.data[0].operation.base_op.params == [0.7]
        if parameter_shared:
            assert bound.data[1].operation.params == [0.7]
        assert not bound.parameters
    assert len(calls) == 1


def test_workload_cache_distinguishes_physical_delays_in_open_control_definitions(
    tmp_path, monkeypatch
):
    from qiskit import qpy
    from qiskit.circuit import ControlledGate
    from qiskit.transpiler import PassManager
    from qiskit.transpiler.passes import TimeUnitConversion

    def circuit_with_delay(unit):
        definition = QuantumCircuit(2, name="stored")
        definition.cx(0, 1)
        definition.delay(0.125, 1, unit)
        gate = ControlledGate(
            "controlled_x",
            2,
            [],
            num_ctrl_qubits=1,
            definition=definition,
            ctrl_state=0,
            base_gate=XGate(),
        )
        circuit = QuantumCircuit(2, name="controlled_delay")
        circuit.append(gate, [0, 1])
        return circuit

    compiled = []
    hits = []
    load_ensemble = workload.load_compiled_ensemble

    def record_compile(circuit, **kwargs):
        compiled.append(circuit)
        return [circuit], {"depth": 1}

    def record_load(entry):
        result = load_ensemble(entry)
        if result is not None:
            hits.append((entry.dir / "compiled.qpy", result[0][0]))
        return result

    monkeypatch.setattr(workload, "compile_ensemble", record_compile)
    monkeypatch.setattr(workload, "load_compiled_ensemble", record_load)
    source = tmp_path / "dataset"
    strategy = StrategySpec(optimization_level=1, routing_method="sabre")
    durations = InstructionDurations([("cx", [0, 1], 1)], dt=1.25e-10)

    for unit, ticks, compile_count, hit_count in (
        ("ns", 1, 1, 1),
        ("us", 1000, 2, 2),
        ("ns", 1, 2, 4),
    ):
        save_dataset(source, [circuit_with_delay(unit)], overwrite=True)
        for _ in range(2):
            workload.Workload.from_path(source).set_target("fake:generic:2").adjust(
                strategies=[strategy],
                objective={"depth": 1},
                cache_root=tmp_path / "cache",
            )
        assert len(compiled) == compile_count
        assert len(hits) == hit_count

        path, cached = hits[-1]
        gate = cached.data[0].operation
        assert type(gate) is ControlledGate
        assert (gate.name, gate.ctrl_state) == ("controlled_x_o0", 0)
        delay = gate._definition.data[1].operation
        assert (delay.duration, delay.unit) == (0.125, unit)

        with path.open("rb") as handle:
            (raw,) = qpy.load(handle)
        raw_gate = raw.data[0].operation
        assert (raw_gate.name, raw_gate.ctrl_state) == (gate.name, 0)
        normalized = PassManager(TimeUnitConversion(durations)).run(
            raw_gate._definition
        )
        raw_delay = normalized.data[1].operation
        assert (raw_delay.duration, raw_delay.unit) == (ticks, "dt")


def test_unavailable_cache_root_does_not_prevent_workload_adjustment(
    tmp_path, monkeypatch
):
    circuit = QuantumCircuit(1, name="q")
    circuit.x(0)
    dataset = save_dataset(tmp_path / "dataset", [circuit])

    def unavailable(_app):
        raise PermissionError("cache location is unavailable")

    monkeypatch.setattr("qbalance.cache.default_cache_dir", unavailable)
    adjusted = (
        workload.Workload.from_dataset(dataset)
        .set_target("fake:generic:2")
        .adjust(
            strategies=[StrategySpec(optimization_level=1, routing_method="sabre")],
            objective={"depth": 1},
        )
    )
    assert adjusted.selections["q"].metrics["depth"] == 1


def test_failed_calibration_lookup_bypasses_the_compile_cache(tmp_path, monkeypatch):
    dataset = save_dataset(tmp_path / "dataset", [QuantumCircuit(1, name="q")])

    def unavailable():
        raise TimeoutError()

    backend = SimpleNamespace(name="backend", properties=unavailable)
    monkeypatch.setattr(workload, "resolve_backend", lambda name: backend)
    calls = []

    def compile_circuit(circuit, **options):
        calls.append(circuit)
        return [circuit], {"depth": len(calls)}

    monkeypatch.setattr(workload, "compile_ensemble", compile_circuit)
    work = workload.Workload.from_dataset(dataset).set_target("backend")
    for expected in (1, 2):
        result = work.adjust(
            strategies=[StrategySpec(optimization_level=1, routing_method="sabre")],
            objective={"depth": 1},
            cache_root=tmp_path / "cache",
        )
        assert result.selections["q"].metrics["depth"] == expected
    assert not (tmp_path / "cache").exists()


def test_complex_metric_and_score_are_incomparable(tmp_path):
    metrics = {"depth": np.complex128(8 + 1j), "objective_score": np.complex128(3 + 2j)}
    balanced = workload.BalancedWorkload(
        CircuitDataset(tmp_path, []),
        "backend",
        {"q": Strategy(StrategySpec(), metrics)},
        objective=Objective({"depth": 1.0}),
    )
    assert (
        balanced.selection_diagnostics()["q"]["metric_deltas"]["depth"]["selected"]
        is None
    )
    assert balanced.candidate_rankings()["q"][0]["selection_score"] is None
    assert workload._bandit_target(metrics["objective_score"], 1.0) is None
