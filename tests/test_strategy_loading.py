# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import json
import math

import pytest

from qbalance import _decimal_values, strategies
from qbalance.strategies import StrategySpec, coerce_strategy_specs, load_strategy_specs


def test_load_strategy_specs_accepts_wrapped_list_validates_and_dedupes(tmp_path):
    path = tmp_path / "strategies.json"
    path.write_text(
        json.dumps(
            {
                "strategies": [
                    {"optimization_level": 0},
                    {"optimization_level": 0},
                    {"optimization_level": 2, "zne": True, "zne_factors": [1.0, 2.0]},
                ]
            }
        ),
        encoding="utf-8",
    )

    specs = load_strategy_specs(path)

    assert [s.optimization_level for s in specs] == [0, 2]
    assert specs[1].zne_factors == (1.0, 2.0)

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"strategies": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="at least one"):
        load_strategy_specs(bad)


def test_load_strategy_specs_accepts_saved_results_shapes(tmp_path):
    selections = tmp_path / "results.json"
    selections.write_text(
        json.dumps(
            {
                "selections": {
                    "bell": {"spec": {"optimization_level": 3}},
                    "ghz": {"spec": {"optimization_level": 1}},
                }
            }
        ),
        encoding="utf-8",
    )
    assert [s.optimization_level for s in load_strategy_specs(selections)] == [3, 1]

    matrix = tmp_path / "matrix.json"
    matrix.write_text(
        json.dumps(
            {
                "results": [
                    {"strategy": {"optimization_level": 2}},
                    {"strategy": {"optimization_level": 2}},
                ]
            }
        ),
        encoding="utf-8",
    )
    assert [s.optimization_level for s in load_strategy_specs(matrix)] == [2]


@pytest.mark.parametrize("token", ["9007199254740993.0", "9.007199254740993e15"])
def test_load_strategy_specs_preserves_integer_option_precision(tmp_path, token):
    path = tmp_path / "strategy.json"
    path.write_text(f'{{"seed_transpiler": {token}}}', encoding="utf-8")

    (spec,) = load_strategy_specs(path)

    assert spec.seed_transpiler == 9007199254740993


def test_replay_high_precision_matrix_on_pure_python_decimal(tmp_path, monkeypatch):
    from _pydecimal import Decimal

    monkeypatch.setattr(_decimal_values, "Decimal", Decimal)
    monkeypatch.setattr(strategies, "Decimal", Decimal)
    path = tmp_path / "matrix.json"
    fraction = "0" * 4500
    path.write_text(
        '{"results":[{"strategy":{"seed_transpiler":9007199254740993.'
        + fraction
        + '},"metrics":{"depth":1.0005'
        + fraction
        + "1}}]}",
        encoding="utf-8",
    )

    (spec,) = load_strategy_specs(path)
    assert spec.seed_transpiler == 9007199254740993

    path.write_text(f'{{"seed_transpiler":1.{fraction}1}}', encoding="utf-8")
    with pytest.raises(ValueError, match="seed_transpiler must be an integer"):
        load_strategy_specs(path)


@pytest.mark.parametrize("token", ["1.0000000000000000001", '"1.0000000000000000001"'])
def test_load_strategy_specs_rejects_a_decimal_that_changes_the_zne_fold(
    tmp_path, token
):
    path = tmp_path / "strategy.json"
    path.write_text(
        f'{{"zne": true, "zne_factors": [1, {token}, 5]}}',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="would change its fold"):
        load_strategy_specs(path)


@pytest.mark.parametrize("token", ["0.99999999999999999999999", "1e-1000"])
def test_load_strategy_specs_rejects_numbers_that_round_to_boolean(tmp_path, token):
    path = tmp_path / "strategy.json"
    path.write_text(f'{{"mthree": {token}}}', encoding="utf-8")

    with pytest.raises(ValueError, match="mthree must be a boolean or exact 0 or 1"):
        load_strategy_specs(path)


def test_load_strategy_specs_accepts_exact_boolean_numbers(tmp_path):
    path = tmp_path / "strategy.json"
    path.write_text('{"mthree": 1.0, "zne": 0.0}', encoding="utf-8")

    assert load_strategy_specs(path) == [StrategySpec(mthree=True, zne=False)]


def test_load_strategy_specs_validates_precise_boolean_numbers_on_pure_decimal(
    tmp_path, monkeypatch
):
    from _pydecimal import Decimal

    monkeypatch.setattr(_decimal_values, "Decimal", Decimal)
    monkeypatch.setattr(strategies, "Decimal", Decimal)
    path = tmp_path / "strategy.json"
    zeros = "0" * 4500
    path.write_text(f'{{"mthree":1.{zeros},"zne":0.{zeros}}}', encoding="utf-8")
    assert load_strategy_specs(path) == [StrategySpec(mthree=True)]

    path.write_text(f'{{"mthree":1.{zeros}1}}', encoding="utf-8")
    with pytest.raises(ValueError, match="mthree must be a boolean or exact 0 or 1"):
        load_strategy_specs(path)


@pytest.mark.parametrize("kind", ["matrix", "workload"])
def test_load_strategy_specs_preserves_folds_from_saved_binary64_values(tmp_path, kind):
    spec = StrategySpec(zne=True, zne_factors=(1.0, 3.0, 3.0000000000000004e20))
    entry = spec.model_dump()
    if kind == "matrix":
        payload = {"results": [{"strategy": entry}]}
    else:
        payload = {"selections": {"bell": {"spec": entry}}}
    path = tmp_path / "saved.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    assert load_strategy_specs(path) == [spec]


def test_load_strategy_specs_rejects_bad_json_shapes(tmp_path):
    not_json = tmp_path / "not_json.json"
    not_json.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid strategy JSON"):
        load_strategy_specs(not_json)

    missing = tmp_path / "missing.json"
    with pytest.raises(ValueError, match="Could not read"):
        load_strategy_specs(missing)

    bad_container = tmp_path / "bad_container.json"
    bad_container.write_text(
        json.dumps({"strategies": {"optimization_level": 1}}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="strategies.*list"):
        load_strategy_specs(bad_container)

    bad_entry = tmp_path / "bad_entry.json"
    bad_entry.write_text(json.dumps([1]), encoding="utf-8")
    with pytest.raises(ValueError, match="entry 0"):
        load_strategy_specs(bad_entry)


def test_coerce_strategy_specs_accepts_specs_dicts_and_generators():
    specs = coerce_strategy_specs(
        iter([StrategySpec(optimization_level=1), {"optimization_level": 3}])
    )

    assert [s.optimization_level for s in specs] == [1, 3]

    with pytest.raises(ValueError, match="at least one"):
        coerce_strategy_specs([])
    with pytest.raises(ValueError, match="iterable"):
        coerce_strategy_specs("not-a-strategy")  # type: ignore[arg-type]


def test_strategy_spec_rejects_bool_and_non_finite_edge_cases():
    with pytest.raises(ValueError, match="optimization_level"):
        StrategySpec(optimization_level=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="resilience_level"):
        StrategySpec(resilience_level=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="finite"):
        StrategySpec(zne=True, zne_factors=(1.0, math.nan, 2.0))
    with pytest.raises(ValueError, match="max_subcircuit_qubits"):
        StrategySpec(max_subcircuit_qubits=False)  # type: ignore[arg-type]
