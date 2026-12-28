# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Preserve exact scalar payloads of ordinary custom QPY instructions."""

from __future__ import annotations

from math import isnan
from typing import Any

import numpy as np

from qbalance._qpy_wide_switch import (
    ambiguous_legacy_register_name,
    decode_legacy_register_reference,
)

_INVALID = "Invalid QBalance QPY instruction scalar"
_LONGDOUBLE_PRECISION = "QPY cannot represent a longdouble exactly on this platform"
_SIGNED_LIMIT = 1 << 63
_NUMPY_LONG_LONG_TYPES = {"longlong": np.longlong, "ulonglong": np.ulonglong}
_NUMPY_SCALARS = {
    np.bool_,
    np.int8,
    np.int16,
    np.int32,
    np.int64,
    np.uint8,
    np.uint16,
    np.uint32,
    np.uint64,
    np.float16,
    np.float32,
    np.float64,
    np.complex64,
    np.complex128,
}


def _encode_finite_longdouble(value: np.longdouble) -> str:
    numerator, denominator = value.as_integer_ratio()
    if not numerator:
        return "-0x0p0" if np.signbit(value) else "0x0p0"
    # Remove trailing binary zeros so each exact value has one representation.
    magnitude = abs(numerator)
    zeros = (magnitude & -magnitude).bit_length() - 1
    exponent = zeros - (denominator.bit_length() - 1)
    return f"{numerator >> zeros:#x}p{exponent}"


def _decode_finite_longdouble(payload: str) -> np.longdouble:
    try:
        hexadecimal, decimal = payload.split("p")
        significand = int(hexadecimal, 16)
        exponent = int(decimal)
    except ValueError as error:
        raise ValueError(_INVALID) from error

    limits = np.finfo(np.longdouble)
    width = abs(significand).bit_length()
    if width:
        if (
            width > limits.nmant + 1
            or exponent < limits.minexp - limits.nmant
            or exponent + width > limits.maxexp
        ):
            raise ValueError(_LONGDOUBLE_PRECISION)
        result = np.longdouble(np.ldexp(np.longdouble(str(significand)), exponent))
    else:
        result = np.longdouble("-0" if payload.startswith("-") else "0")
    if not np.isfinite(result) or _encode_finite_longdouble(result) != payload:
        raise ValueError(_LONGDOUBLE_PRECISION)
    return result


def encode_scalar_argument(
    value: Any,
    *,
    rust_writer: bool,
    wide_integers: bool = False,
    legacy_registers: bool = False,
) -> tuple[Any, list[Any] | None]:
    if type(value) is bool:
        return value, ["bool", value]
    if type(value) is int:
        if wide_integers and not -_SIGNED_LIMIT <= value < _SIGNED_LIMIT:
            # QPY integers have a signed 64-bit field. Hexadecimal strings
            # keep the exact value regardless of its size or Python's decimal limit.
            return hex(value), ["wide_int"]
        if rust_writer:
            return value, ["int", str(value)]
    if wide_integers and type(value) in _NUMPY_LONG_LONG_TYPES.values():
        # The native writer may coerce a scalar or zero-dimensional array to
        # double. A one-element typed array keeps all bits for stock readers.
        # The dtype string alone cannot distinguish longlong from int64.
        name = "longlong" if value.dtype.kind == "i" else "ulonglong"
        return np.asarray([value], dtype=value.dtype), ["numpy_integer_alias", name]
    if (
        wide_integers
        and type(value) is np.longdouble
        and type(value) is not np.float64
        and np.isfinite(value)
    ):
        # Native longdouble bytes can include ABI-specific padding.
        return _encode_finite_longdouble(value), ["numpy_longdouble"]
    if type(value) in _NUMPY_SCALARS:
        # Some readers return NumPy scalars as zero-dimensional arrays,
        # others convert them to Python doubles. Keep the scalar bytes.
        if rust_writer:
            carrier = value.item()
            if type(carrier) is int and not -_SIGNED_LIMIT <= carrier < _SIGNED_LIMIT:
                # A tuple preserves typed arrays but has only signed integers.
                carrier = np.asarray(value)
        else:
            carrier = bool(value) if isinstance(value, np.bool_) else value
        return carrier, ["numpy", value.dtype.str, value.tobytes().hex()]
    if legacy_registers:
        from qiskit.circuit import ClassicalRegister
        from qiskit.circuit.classical import expr

        if isinstance(value, ClassicalRegister) and ambiguous_legacy_register_name(
            value.name
        ):
            return expr.lift(value), ["register"]
    return value, None


def _same_float(left: float, right: float) -> bool:
    return left == right or (isnan(left) and isnan(right))


def _matches_carrier(value: Any, restored: Any) -> bool:
    if isinstance(value, np.ndarray):
        if value.ndim != 0:
            return False
        value = value[()]
    if isinstance(value, np.generic):
        return (
            isinstance(restored, np.generic)
            and value.dtype == restored.dtype
            and value.tobytes() == restored.tobytes()
        )
    if type(value) in (bool, int):
        return bool(value == restored)
    if type(value) is float:
        return _same_float(value, float(restored))
    if type(value) is complex:
        expected = complex(restored)
        return _same_float(value.real, expected.real) and _same_float(
            value.imag, expected.imag
        )
    return False


def decode_scalar_argument(
    value: Any, record: Any, *, numpy_float_only: bool = False
) -> Any:
    if (
        not isinstance(record, list)
        or not record
        or (numpy_float_only and record[0] != "numpy")
    ):
        raise ValueError(_INVALID)
    if record == ["numpy_longdouble"] and type(value) is str:
        return _decode_finite_longdouble(value)
    result: Any
    try:
        match record:
            case ["bool", bool() as result]:
                pass
            case ["int", str() as digits]:
                result = int(digits)
                if str(result) != digits:
                    raise ValueError(_INVALID)
            case ["wide_int"] if type(value) is str:
                result = int(value, 16)
                if hex(result) != value or -_SIGNED_LIMIT <= result < _SIGNED_LIMIT:
                    raise ValueError(_INVALID)
                return result
            case ["numpy", str() as dtype_name, str() as encoded]:
                dtype = np.dtype(dtype_name)
                if (
                    dtype.type not in _NUMPY_SCALARS
                    or (numpy_float_only and dtype.kind != "f")
                    or len(encoded) != dtype.itemsize * 2
                ):
                    raise ValueError(_INVALID)
                result = np.frombuffer(bytes.fromhex(encoded), dtype=dtype)[0]
            case ["numpy_integer_alias", str() as name]:
                constructor = _NUMPY_LONG_LONG_TYPES.get(name)
                if constructor is None or not isinstance(value, np.ndarray):
                    raise ValueError(_INVALID)
                dtype = np.dtype(constructor)
                if (
                    value.shape != (1,)
                    or value.dtype.kind != dtype.kind
                    or value.dtype.itemsize != dtype.itemsize
                ):
                    raise ValueError(_INVALID)
                return constructor(value[0])
            case ["register"]:
                return decode_legacy_register_reference(value)
            case _:
                raise ValueError(_INVALID)
        if not _matches_carrier(value, result):
            raise ValueError(_INVALID)
    except (OverflowError, TypeError, ValueError) as error:
        raise ValueError(_INVALID) from error
    return result
