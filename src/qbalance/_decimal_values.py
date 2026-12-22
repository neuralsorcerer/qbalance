# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Exact finite Decimal conversions on both standard-library implementations."""

from decimal import Decimal
from fractions import Fraction
from math import floor, log10


def _decimal_integer(text: str) -> int:
    """Read a signed decimal integer in chunks below the string digit limit."""
    digits = text[1:] if text.startswith(("+", "-")) else text
    value = 0
    for start in range(0, len(digits), 18):
        chunk = digits[start : start + 18]
        value = value * 10 ** len(chunk) + int(chunk)
    return -value if text.startswith("-") else value


def _parse_finite_decimal(text: str) -> Decimal:
    """Preserve a validated finite decimal on both Decimal implementations."""
    try:
        return Decimal(text)
    except ValueError:
        # The pure Python parser converts the coefficient to an integer.
        # The tuple constructor accepts the same digits without that step.
        mantissa, _, exponent = text.strip().lower().replace("_", "").partition("e")
        sign = int(mantissa.startswith("-"))
        whole, _, fraction = mantissa.lstrip("+-").partition(".")
        digits = tuple(map(int, whole + fraction))
        return Decimal((sign, digits, _decimal_integer(exponent) - len(fraction)))


def _decimal_ratio(value: Decimal) -> tuple[int, int]:
    """Convert a finite decimal without depending on the integer string limit."""
    try:
        return value.as_integer_ratio()
    except ValueError:
        # Python's Decimal implementation converts its entire coefficient
        # from text at once. Build that same integer in bounded chunks.
        sign, digits, exponent = value.as_tuple()
        if not isinstance(exponent, int):
            raise
        numerator = _decimal_integer("".join(map(str, digits)))
        if sign:
            numerator = -numerator
        if exponent >= 0:
            return numerator * 10**exponent, 1
        return Fraction(numerator, 10**-exponent).as_integer_ratio()


def _format_mean(value: Fraction | None) -> str:
    """Render an exact mean to four significant digits."""
    if value is None:
        return "nan"
    if not value:
        return "0"
    try:
        return f"{value:.4g}"
    except ValueError:
        # Fraction formatting converts the numerator and denominator to text,
        # so Python's integer-string digit limit can reject a short result.
        # Find the decimal exponent by scaling the exact ratio into [1, 10).
        numerator, denominator = abs(value.numerator), value.denominator
        exponent = floor((numerator.bit_length() - denominator.bit_length()) * log10(2))
        if exponent < 0:
            numerator *= 10**-exponent
        else:
            denominator *= 10**exponent
        while numerator < denominator:
            numerator *= 10
            exponent -= 1
        while numerator >= 10 * denominator:
            denominator *= 10
            exponent += 1

        coefficient = round(Fraction(1000 * numerator, denominator))
        if coefficient == 10_000:
            coefficient = 1000
            exponent += 1
        digits = tuple(map(int, str(coefficient).rstrip("0")))
        rounded = Decimal((int(value < 0), digits, exponent + 1 - len(digits)))
        if -4 <= exponent < 4:
            return f"{rounded:f}"
        significand, _ = f"{rounded:e}".split("e")
        return f"{significand}e{exponent:+03d}"
