# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import json
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pydantic
import pytest

from qbalance.strategies import StrategySpec, coerce_strategy_specs


@pytest.mark.parametrize("bad", [0, -1, False])
def test_strategy_spec_rejects_invalid_num_twirls(bad):
    with pytest.raises(ValueError, match="num_twirls"):
        StrategySpec(num_twirls=bad)


@pytest.mark.parametrize(
    "field",
    [
        "optimization_level",
        "num_twirls",
        "zne_degree",
        "max_subcircuit_qubits",
        "resilience_level",
        "seed_transpiler",
        "seed_suppression",
    ],
)
@pytest.mark.parametrize(
    "bad", [np.array(True), np.array(np.bool_(True), dtype=object)]
)
def test_strategy_integer_fields_reject_boolean_scalar_arrays(field, bad):
    with pytest.raises(ValueError, match=f"{field} must be an integer, not a boolean"):
        StrategySpec(**{field: bad})


@pytest.mark.parametrize(
    "field", ["optimization_level", "seed_transpiler", "zne_factors"]
)
@pytest.mark.parametrize(
    "bad",
    [
        np.timedelta64(3, "ns"),
        np.datetime64(3, "ns"),
        np.array(np.timedelta64(3, "ns")),
        np.array(np.datetime64(3, "ns"), dtype=object),
        np.complex128(3 + 1j),
        np.array(np.complex128(3 + 1j), dtype=object),
        np.ma.array(3, mask=True),
        np.array([2**53 + 1], dtype=np.int64),
        np.array([[3.0]]),
        np.array([True]),
    ],
)
def test_strategy_numeric_fields_reject_invalid_numpy_scalars(field, bad):
    value = (1.0, bad, 5.0) if field == "zne_factors" else bad

    with pytest.raises(ValueError, match="must be a real numeric scalar"):
        StrategySpec(**{field: value})


def test_strategy_numeric_field_validation_applies_to_unchecked_copies():
    valid = StrategySpec(
        seed_transpiler=np.ma.array(np.uint64(2**64 - 1), mask=False),
        zne=True,
        zne_factors=("1", np.array(3, dtype=object), np.float64(5)),
    )
    assert valid.model_dump()["seed_transpiler"] == 2**64 - 1
    assert valid.model_dump()["zne_factors"] == (1.0, 3.0, 5.0)
    assert coerce_strategy_specs([valid]) == [valid]

    invalid = valid.model_copy(
        update={"zne_factors": (1.0, np.timedelta64(3, "ns"), 5.0)}
    )
    with pytest.raises(ValueError, match="must be a real numeric scalar"):
        coerce_strategy_specs([invalid])


@pytest.mark.parametrize("value", [Decimal("sNaN"), 1 - Fraction(1, 2**55)])
def test_strategy_boolean_options_validate_exact_scalars(value):
    with pytest.raises(ValueError, match="pauli_twirling must be a boolean"):
        StrategySpec(pauli_twirling=np.array(value, dtype=object))

    spec = StrategySpec(pauli_twirling=Fraction(1), measurement_twirling="no")
    assert spec.pauli_twirling is True
    assert spec.measurement_twirling is False


@pytest.mark.parametrize(
    "factor",
    [1 + Fraction(1, 2**55), Decimal("1.0000000000000000001"), 2**53 + 3],
)
def test_enabled_zne_rejects_a_factor_whose_float_changes_the_fold(factor):
    with pytest.raises(ValueError, match="storing the ZNE factor as a float.*change"):
        StrategySpec(zne=True, zne_factors=(1, factor))


def test_enabled_zne_rejects_a_factor_rounded_up_to_the_lower_bound():
    with pytest.raises(ValueError, match=">= 1.0"):
        StrategySpec(zne=True, zne_factors=(1 - Fraction(1, 2**55), 1, 5))


def test_enabled_zne_keeps_the_float_schema_for_preserved_folds():
    strategy = StrategySpec(zne=True, zne_factors=(1, Fraction(10, 3), 7))

    assert strategy.zne_factors == (1.0, 10 / 3, 7.0)
    assert json.loads(strategy.model_dump_json())["zne_factors"] == [1.0, 10 / 3, 7.0]


@pytest.mark.parametrize("field", ["seed_transpiler", "seed_suppression"])
@pytest.mark.parametrize("wrap", [np.int64, np.uint64, np.array])
def test_strategy_seeds_preserve_large_numpy_integers(field, wrap):
    seed = 2**53 + 1

    assert getattr(StrategySpec(**{field: wrap(seed)}), field) == seed


@pytest.mark.parametrize("make_exact", [Decimal, Fraction])
@pytest.mark.parametrize("boxed", [False, True])
def test_strategy_seed_preserves_exact_integral_values(make_exact, boxed):
    seed = 2**53 + 1
    value = make_exact(seed)
    if boxed:
        value = np.array(value, dtype=object)

    strategies = coerce_strategy_specs(
        [{"seed_transpiler": value}, {"seed_transpiler": seed - 1}]
    )

    assert [strategy.seed_transpiler for strategy in strategies] == [seed, seed - 1]


@pytest.mark.parametrize("make_exact", [Decimal, Fraction])
@pytest.mark.parametrize("boxed", [False, True])
def test_strategy_seed_rejects_exact_fractional_values(make_exact, boxed):
    value = make_exact("9007199254740992.1")
    if boxed:
        value = np.array(value, dtype=object)

    with pytest.raises(ValueError, match="seed_transpiler"):
        StrategySpec(seed_transpiler=value)


@pytest.mark.parametrize("wrap", [np.uint64, np.array])
def test_transpiler_seed_accepts_numpy_unsigned_64_bit_limit(wrap):
    seed = 2**64 - 1

    assert StrategySpec(seed_transpiler=wrap(seed)).seed_transpiler == seed


@pytest.mark.parametrize(
    ("field", "seed"),
    [("seed_transpiler", 2**63 + 2**11), ("seed_suppression", 2**80)],
)
@pytest.mark.parametrize("boxed", [False, True])
def test_strategy_preserves_large_integral_python_float_seeds(field, seed, boxed):
    value = float(seed)
    if boxed:
        value = np.array(value, dtype=object)

    (strategy,) = coerce_strategy_specs([{field: value, "measurement_twirling": True}])

    assert type(getattr(strategy, field)) is int
    assert getattr(strategy, field) == seed


def test_transpiler_float_seed_still_checks_the_unsigned_limit():
    with pytest.raises(ValueError, match="seed_transpiler must be at most"):
        StrategySpec(seed_transpiler=float(2**64))


@pytest.mark.parametrize("boxed", [False, True])
def test_strategy_integer_fields_use_the_original_numpy_float_precision(boxed):
    if np.finfo(np.longdouble).nmant <= np.finfo(float).nmant:
        pytest.skip("longdouble has the same precision as float")

    def wrap(value):
        return np.array(value) if boxed else value

    seed = np.longdouble(2**53 + 1)
    assert StrategySpec(seed_transpiler=wrap(seed)).seed_transpiler == int(seed)

    fractional_level = np.nextafter(np.longdouble(1), np.longdouble(2))
    with pytest.raises(ValueError, match="optimization_level must be an integer"):
        StrategySpec(optimization_level=wrap(fractional_level))


@pytest.mark.parametrize(
    ("kwargs", "pattern"),
    [
        ({"zne": True, "zne_factors": ()}, "non-empty"),
        ({"zne": True, "zne_factors": (1.0, 0.5, 2.0)}, ">= 1.0"),
        ({"zne": True, "zne_factors": (1.0, 3.0, 2.0)}, "sorted"),
        ({"zne": True, "zne_factors": (2.0, 3.0, 4.0)}, "include 1.0"),
        ({"zne": True, "zne_degree": 0}, "zne_degree must be >= 1"),
        (
            {"zne": True, "zne_factors": (1.0, 2.0), "zne_degree": 2},
            r"less than len\(zne_factors\)",
        ),
    ],
)
def test_strategy_spec_zne_validations_when_enabled(kwargs, pattern):
    with pytest.raises(ValueError, match=pattern):
        StrategySpec(**kwargs)


@pytest.mark.parametrize("bad", [-1])
def test_strategy_spec_rejects_invalid_zne_degree_globally(bad):
    with pytest.raises(ValueError, match="zne_degree"):
        StrategySpec(zne_degree=bad)


def test_strategy_spec_requires_cutting_qubit_budget_when_enabled():
    with pytest.raises(ValueError, match="max_subcircuit_qubits"):
        StrategySpec(cutting=True)


@pytest.mark.parametrize("bad", [0, -1, False])
def test_strategy_spec_rejects_invalid_cutting_qubit_budget(bad):
    with pytest.raises(ValueError, match="max_subcircuit_qubits"):
        StrategySpec(cutting=True, max_subcircuit_qubits=bad)


@pytest.mark.parametrize("bad", [-1, 3, 5])
def test_strategy_spec_resilience_level_bounds(bad):
    with pytest.raises(ValueError, match="resilience_level"):
        StrategySpec(resilience_level=bad)


def test_strategy_spec_accepts_valid_combination():
    spec = StrategySpec(
        zne=True,
        zne_factors=(1.0, 2.0, 3.0),
        zne_degree=1,
        max_subcircuit_qubits=5,
        resilience_level=2,
    )
    assert spec.zne is True
    assert spec.max_subcircuit_qubits == 5

    cut = StrategySpec(
        cutting=True,
        max_subcircuit_qubits=5,
        dynamical_decoupling=True,
        optimization_level=3,
    )
    assert cut.cutting is True


def test_strategy_spec_allows_default_zne_fields_when_disabled():
    spec = StrategySpec(zne=False, zne_degree=0)
    assert spec.zne is False
    assert spec.zne_degree == 0


def test_strategy_spec_rejects_unknown_fields():
    """Regression: a misspelled key silently produced a default strategy.

    qbalance exists to compare configurations, so dropping an unknown key would
    make several visibly different entries collapse into one identical spec and
    a report claiming they performed the same.
    """
    for kwargs in (
        {"optimisation_level": 0},
        {"routing": "sabre"},
        {"dd": True},
        {"bogus": 1},
    ):
        with pytest.raises(pydantic.ValidationError):
            StrategySpec(**kwargs)

    specs = [
        {"optimisation_level": 0},
        {"optimization_level": 1},
    ]
    with pytest.raises(ValueError):
        coerce_strategy_specs(specs)


def test_strategy_spec_accepts_and_round_trips_every_field():
    full = {
        "optimization_level": 2,
        "layout_method": "sabre",
        "routing_method": "sabre",
        "translation_method": "translator",
        "seed_transpiler": 1,
        "pauli_twirling": True,
        "num_twirls": 4,
        "dynamical_decoupling": True,
        "dd_sequence": "XY4",
        "measurement_twirling": True,
        "seed_suppression": 2,
        "mthree": True,
        "zne": True,
        "zne_factors": (1.0, 3.0, 5.0),
        "zne_degree": 2,
        # cutting cannot combine with twirling or mitigation; the cutting
        # combinations are covered by test_cutting_rejects_unsupported_knobs.
        "cutting": False,
        "max_subcircuit_qubits": 3,
        "resilience_level": 1,
    }
    spec = StrategySpec(**full)

    assert StrategySpec(**spec.model_dump()) == spec
    assert StrategySpec(**json.loads(spec.model_dump_json())) == spec


def test_dd_sequence_is_validated_and_normalized():
    """An unknown sequence used to compile as XY4 while reported as itself."""
    assert StrategySpec(dd_sequence=" xx ").dd_sequence == "XX"
    assert StrategySpec(dd_sequence="yy") == StrategySpec(dd_sequence="YY")
    assert StrategySpec().dd_sequence == "XY4"

    for bad in ("XY8", "", None, 4):
        with pytest.raises(ValueError, match="dd_sequence must be"):
            StrategySpec(dd_sequence=bad)


@pytest.mark.parametrize(
    "knob", ["pauli_twirling", "measurement_twirling", "mthree", "zne"]
)
def test_cutting_rejects_unsupported_knobs(knob):
    """A cut circuit yields an expectation value, not one count distribution.

    Twirl flips, M3 and ZNE folding all act on a single count distribution,
    so combining them with cutting used to be accepted and then silently do
    nothing.
    """
    with pytest.raises(
        ValueError, match=f"cutting=True cannot be combined with {knob}"
    ):
        StrategySpec(cutting=True, max_subcircuit_qubits=4, **{knob: True})

    assert StrategySpec(
        cutting=True, max_subcircuit_qubits=4, dynamical_decoupling=True
    )


@pytest.mark.parametrize("field", ["seed_transpiler", "seed_suppression"])
def test_seeds_must_be_non_negative(field):
    """Negative seeds reach numpy/Qiskit RNGs that reject them mid-compile."""
    with pytest.raises(ValueError, match=f"{field} must be a non-negative integer"):
        StrategySpec(**{field: -1})

    assert getattr(StrategySpec(**{field: 0}), field) == 0
    assert getattr(StrategySpec(**{field: None}), field) is None


@pytest.mark.parametrize(
    "field, knobs",
    [("seed_transpiler", {}), ("seed_suppression", {"pauli_twirling": True})],
)
def test_seeds_used_by_qiskit_fit_an_unsigned_64_bit_integer(field, knobs):
    assert getattr(StrategySpec(**knobs, **{field: 2**64 - 1}), field) == 2**64 - 1
    with pytest.raises(ValueError, match=f"{field} must be at most"):
        StrategySpec(**knobs, **{field: 2**64})


def test_measurement_only_twirling_keeps_large_numpy_seeds():
    spec = StrategySpec(measurement_twirling=True, seed_suppression=2**80)
    assert spec.seed_suppression == 2**80


def test_zne_degree_must_fit_the_realized_fold_factors():
    """(1, 2, 3) folds at (1, 3, 3): two noise levels cannot fit a quadratic."""
    with pytest.raises(ValueError, match="distinct fold factors"):
        StrategySpec(zne=True, zne_factors=(1.0, 2.0, 3.0), zne_degree=2)

    assert StrategySpec(zne=True, zne_factors=(1.0, 3.0, 5.0), zne_degree=2)
    # The default realizes three distinct levels.
    assert StrategySpec().zne_factors == (1.0, 3.0, 5.0)
    assert StrategySpec(zne=True, zne_degree=2).zne_degree == 2
