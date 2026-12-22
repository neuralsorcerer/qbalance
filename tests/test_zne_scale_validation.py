from decimal import Decimal
from fractions import Fraction
from sys import maxsize

import numpy as np
import pytest

from qbalance.mitigation.zne import (
    fold_global,
    realized_fold_factor,
    zne_extrapolate_counts,
    zne_sampling_overhead,
)

_COUNTS = [{"0": 6, "1": 4}, {"0": 5, "1": 5}]


@pytest.mark.parametrize(
    "scale",
    [
        True,
        np.array(True, dtype=object),
        3 + 1j,
        np.complex128(3 + 1j),
        np.array(np.complex128(3 + 1j), dtype=object),
        np.datetime64("2026-03-12"),
        np.timedelta64(3, "ns"),
        np.array(np.timedelta64(3, "ns")),
        np.ma.array(3.0, mask=True),
    ],
    ids=[
        "boolean",
        "boxed-boolean",
        "complex",
        "numpy-complex",
        "boxed-complex",
        "datetime",
        "timedelta",
        "boxed-timedelta",
        "masked",
    ],
)
def test_zne_scale_apis_reject_nonreal_values(scale):
    with pytest.raises(ValueError, match="finite real value"):
        realized_fold_factor(scale)
    with pytest.raises(ValueError, match="finite real value"):
        zne_sampling_overhead([scale, 5])
    with pytest.raises(ValueError, match="factors must be finite real numbers"):
        zne_extrapolate_counts([scale, 5], _COUNTS)


def test_zne_scale_apis_preserve_real_scalars_and_numpy_vectors():
    for scale in ("3", np.float64(3), np.array(3, dtype=object)):
        assert realized_fold_factor(scale) == 3

    factors = np.array([1.0, 3.0])
    assert zne_sampling_overhead(factors) == pytest.approx(5.0)
    assert zne_extrapolate_counts(factors, _COUNTS) == pytest.approx(
        {"0": 0.65, "1": 0.35}
    )


def test_zne_rejects_masked_scale_vector():
    factors = np.ma.array([1.0, 3.0], mask=[False, True])

    with pytest.raises(ValueError, match="finite real value"):
        zne_sampling_overhead(factors)
    with pytest.raises(ValueError, match="factors must be finite real numbers"):
        zne_extrapolate_counts(factors, _COUNTS)


def test_zne_uses_distinct_integer_scales_above_float_precision():
    first, second = 2**53 + 3, 2**53 + 5
    total = 2**60
    fractions = [3 * 2**55 + scale for scale in (first, second)]
    counts = [{"0": total - odd, "1": odd} for odd in fractions]

    assert realized_fold_factor(np.int64(first)) == first
    assert realized_fold_factor(first + 1) == second
    assert zne_extrapolate_counts([first, second], counts) == {
        "0": 29 / 32,
        "1": 3 / 32,
    }
    assert zne_sampling_overhead([first, second]) == 3 * (first**2 + second**2) / 4


@pytest.mark.parametrize(
    ("above", "below"),
    [
        (1 + Fraction(1, 2**54), 1 - Fraction(1, 2**54)),
        (Decimal("1.000000000000000001"), Decimal("0.999999999999999999")),
        ("1.000000000000000001", "0.999999999999999999"),
        (b"1.000000000000000001", b"0.999999999999999999"),
        (np.array("1.000000000000000001"), np.array("0.999999999999999999")),
        (
            np.nextafter(np.longdouble(1), np.longdouble(2)),
            np.nextafter(np.longdouble(1), np.longdouble(0)),
        ),
        (
            np.array(np.nextafter(np.longdouble(1), np.longdouble(2))),
            np.array(np.nextafter(np.longdouble(1), np.longdouble(0))),
        ),
    ],
)
def test_zne_validates_the_exact_side_of_the_folding_boundary(above, below):
    assert realized_fold_factor(above) == 3
    with pytest.raises(ValueError, match="finite real value >= 1.0"):
        realized_fold_factor(below)
    with pytest.raises(ValueError, match="factors must be >= 1.0"):
        zne_extrapolate_counts([below, 5], _COUNTS)


def test_zne_preserves_fractional_scale_distinctions_when_fitting():
    denominator = 2**55
    total = 4 * denominator
    scales = [1 + Fraction(offset, denominator) for offset in (1, 2)]
    odd_counts = [2 * denominator + offset for offset in (1, 2)]
    counts = [{"0": total - odd, "1": odd} for odd in odd_counts]

    assert zne_extrapolate_counts(scales, counts) == {"0": 0.75, "1": 0.25}


def test_zne_preserves_decimal_text_scale_distinctions_when_fitting():
    total = 4 * 10**18
    scales = ["1.000000000000000001", "1.000000000000000002"]
    odd_counts = [2 * 10**18 + offset for offset in (1, 2)]
    counts = [{"0": total - odd, "1": odd} for odd in odd_counts]

    assert zne_extrapolate_counts(scales, counts) == {"0": 0.75, "1": 0.25}


@pytest.mark.parametrize(("gates", "scale"), [(1, maxsize + 2), (2, maxsize // 2 + 2)])
def test_global_fold_rejects_an_unrepresentable_instruction_count(
    monkeypatch, gates, scale
):
    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(1, 1)
    for _ in range(gates):
        circuit.x(0)
    circuit.measure(0, 0)

    original_append = QuantumCircuit.append
    calls = 0

    def bound_append(self, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls > 2 * len(circuit.data):
            pytest.fail("attempted to materialize an unrepresentably large fold")
        return original_append(self, *args, **kwargs)

    monkeypatch.setattr(QuantumCircuit, "append", bound_append)
    assert realized_fold_factor(scale) >= scale
    with pytest.raises(ValueError, match="Folded circuit instruction count"):
        fold_global(circuit, scale)
