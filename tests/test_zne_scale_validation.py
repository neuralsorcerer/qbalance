import numpy as np
import pytest

from qbalance.mitigation.zne import (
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
