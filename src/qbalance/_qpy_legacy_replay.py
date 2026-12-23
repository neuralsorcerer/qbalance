# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Normalize legacy QPY replays that cannot retain their original symbols."""

from __future__ import annotations

import operator
from dataclasses import dataclass
from functools import reduce
from math import isfinite
from typing import Any

from qiskit.circuit import Parameter, ParameterExpression
from qiskit.exceptions import QiskitError

_BINARY = {
    0: operator.add,
    1: operator.sub,
    2: operator.mul,
    3: operator.truediv,
    4: operator.pow,
    18: lambda left, right: operator.sub(right, left),
    19: lambda left, right: operator.truediv(right, left),
    20: lambda left, right: operator.pow(right, left),
}
_UNARY = {
    5: "sin",
    6: "cos",
    7: "tan",
    8: "arcsin",
    9: "arccos",
    10: "exp",
    11: "log",
    12: "sign",
    14: "conjugate",
    16: "abs",
    17: "arctan",
}
_SYMBOLIC_UNARY = {
    "sin": "sin",
    "cos": "cos",
    "tan": "tan",
    "asin": "arcsin",
    "acos": "arccos",
    "atan": "arctan",
    "exp": "exp",
    "log": "log",
    "Abs": "abs",
    "sign": "sign",
    "conjugate": "conjugate",
}
_UNSAFE = "Cannot preserve a legacy QPY parameter expression replay"


@dataclass(frozen=True)
class _Operation:
    opcode: int
    operands: tuple[_Operand, ...]
    expression: ParameterExpression


type _Operand = Parameter | int | float | complex | _Operation


def _needs_rebuilt_replay(expression: ParameterExpression) -> bool:
    # Legacy SymEngine gradients keep their pre-derivative replay even when
    # the final expression's parameter table no longer has those symbols.
    parameters = (
        set(expression.parameters)
        if type(expression._symbol_expr).__module__.startswith("symengine")
        else None
    )
    has_gradient = False
    has_missing_parameter = False
    pending = [expression]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if isinstance(current, Parameter) or id(current) in seen:
            continue
        seen.add(id(current))
        for entry in current._qpy_replay:
            if getattr(entry, "binds", None) is not None:
                return True
            if parameters is not None and int(entry.op) == 13:
                has_gradient = True
            for operand in (entry.lhs, entry.rhs):
                if isinstance(operand, ParameterExpression):
                    pending.append(operand)
                    if parameters is not None and not parameters.issuperset(
                        operand.parameters
                    ):
                        has_missing_parameter = True
    return has_gradient and has_missing_parameter


def _number(value: Any) -> int | float | complex:
    # NumPy scalars supported by the original binder can be unboxed losslessly.
    if type(value).__module__.startswith("numpy") and hasattr(value, "item"):
        value = value.item()
    if isinstance(value, int) and -(1 << 63) <= value < 1 << 63:
        return value
    if isinstance(value, float) and isfinite(value):
        return value
    if isinstance(value, complex) and isfinite(value.real) and isfinite(value.imag):
        return value.real if value.imag == 0 else value
    raise ValueError(_UNSAFE)


def _substitute(
    operand: _Operand,
    replacements: dict[Parameter, _Operand],
    anchor: ParameterExpression,
    group_negation: bool,
) -> _Operand:
    if isinstance(operand, Parameter):
        return replacements.get(operand, operand)
    if isinstance(operand, _Operation):
        children = tuple(
            _substitute(child, replacements, anchor, group_negation)
            for child in operand.operands
        )
        if all(
            before is after
            for before, after in zip(operand.operands, children, strict=True)
        ):
            return operand
        if group_negation and operand.opcode in (0, 1):
            term, offset = children
            if (
                isinstance(offset, (int, float))
                and isinstance(term, _Operation)
                and term.opcode == 2
            ):
                left, right = term.operands
                if isinstance(right, (int, float)) and right == -1:
                    left, right = right, left
                if isinstance(left, (int, float)) and left == -1:
                    constant = offset if operand.opcode == 0 else -offset
                    if isinstance(constant, int) and constant == 1 << 63:
                        # Negating the minimum replay integer is exact as a float.
                        constant = float(constant)
                    return _operation(18, (right, constant), anchor)
        return _operation(operand.opcode, children, anchor)
    return operand


def _from_replay(
    expression: Any, anchor: ParameterExpression, group_negation: bool = False
) -> _Operand:
    if isinstance(expression, Parameter):
        return expression
    if not isinstance(expression, ParameterExpression):
        return _number(expression)

    current: _Operand | None = None
    for entry in expression._qpy_replay:
        bindings = getattr(entry, "binds", None)
        if bindings is not None:
            if current is None and len(bindings) == 1:
                # Binding a bare Parameter has no preceding arithmetic record.
                current = next(iter(bindings))
            if current is None or any(
                not isinstance(key, Parameter) for key in bindings
            ):
                raise ValueError(_UNSAFE)
            replacements = {
                key: _from_replay(value, anchor, group_negation)
                for key, value in bindings.items()
            }
            current = _substitute(current, replacements, anchor, group_negation)
            continue

        opcode = int(entry.op)
        left = (
            current
            if entry.lhs is None
            else _from_replay(entry.lhs, anchor, group_negation)
        )
        if left is None:
            raise ValueError(_UNSAFE)
        if opcode in _BINARY:
            right = (
                current
                if entry.rhs is None
                else _from_replay(entry.rhs, anchor, group_negation)
            )
            if right is None:
                raise ValueError(_UNSAFE)
            current = _operation(opcode, (left, right), anchor)
        elif opcode in _UNARY and entry.rhs is None:
            current = _operation(opcode, (left,), anchor)
        else:
            raise ValueError(_UNSAFE)
    if current is None:
        raise ValueError(_UNSAFE)
    return current


def _as_expression(value: Any, anchor: ParameterExpression) -> ParameterExpression:
    return value if isinstance(value, ParameterExpression) else anchor + value


def _evaluated(operand: _Operand) -> ParameterExpression | int | float | complex:
    return operand.expression if isinstance(operand, _Operation) else operand


def _operation(
    opcode: int, operands: tuple[_Operand, ...], anchor: ParameterExpression
) -> _Operand:
    left = _evaluated(operands[0])
    if opcode in _UNARY:
        value = getattr(_as_expression(left, anchor), _UNARY[opcode])()
    else:
        right = _evaluated(operands[1])
        if not isinstance(left, ParameterExpression) and not isinstance(
            right, ParameterExpression
        ):
            left = _as_expression(left, anchor)
        value = _BINARY[opcode](left, right)
    if not isinstance(value, ParameterExpression):
        return _number(value)
    # The Rust expression may already be constant even if the legacy Python
    # wrapper tracks a symbol. Fold it before substitution so x/x stays one
    # when a later record binds x to zero. Restore declared symbols separately.
    native = value._symbol_expr
    try:
        constant = _number(native.value())
    except (RuntimeError, ValueError):
        pass
    else:
        if native == _as_expression(constant, anchor)._symbol_expr:
            return constant
    return _Operation(opcode, operands, value)


def _from_symengine(
    node: Any, symbols: dict[Any, Parameter], anchor: ParameterExpression
) -> tuple[Any, bool]:
    # Qiskit 2.0 already installs SymEngine as its parameter-expression backend.
    # Later legacy QPY writers use a Rust expression backend without a CAS API.
    import symengine as se

    real_literals = False

    def visit(value: Any) -> Any:
        nonlocal real_literals
        if isinstance(value, se.Symbol):
            if value not in symbols:
                raise ValueError(_UNSAFE)
            return symbols[value]
        if isinstance(value, se.Integer):
            return _number(int(value))
        if isinstance(value, se.RealDouble):
            return _number(float(value))
        if isinstance(value, se.ComplexDouble):
            literal = _number(complex(value))
            real_literals = True
            return literal
        if isinstance(value, se.Rational):
            # Applying exact rational arithmetic to a Qiskit expression keeps
            # it exact for legacy readers and avoids a numeric-only unary call.
            return (anchor + _number(int(value.p))) / _number(int(value.q))
        if value == se.pi:
            return (anchor - 1).arccos()
        if value == se.E:
            return (anchor + 1).exp()
        name = type(value).__name__
        if name == "Pow" and value.args[0] == se.E:
            return _as_expression(visit(value.args[1]), anchor).exp()
        if name not in {"Add", "Mul", "Pow", *_SYMBOLIC_UNARY}:
            raise ValueError(_UNSAFE)
        operands = tuple(visit(item) for item in value.args)
        if name == "Add":
            return reduce(operator.add, operands)
        if name == "Mul":
            return reduce(operator.mul, operands)
        if name == "Pow":
            return operator.pow(*operands)
        return getattr(_as_expression(operands[0], anchor), _SYMBOLIC_UNARY[name])()

    return visit(node), real_literals


def normalize_legacy_replay(
    expression: ParameterExpression,
) -> ParameterExpression | int | float | complex:
    """Rebuild a legacy replay with substitutions or stale gradient symbols."""
    if not _needs_rebuilt_replay(expression):
        return expression
    parameters = sorted(
        expression.parameters, key=lambda parameter: parameter.uuid.bytes
    )
    try:
        if not parameters:
            return _number(expression.numeric())
        anchor = 0 * parameters[0]
        original = expression._symbol_expr
        real_literals = False
        if type(original).__module__.startswith("symengine"):
            symbols = {
                symbol: parameter
                for parameter, symbol in expression._parameter_symbols.items()
            }
            rebuilt, real_literals = _from_symengine(original, symbols, anchor)
        else:
            rebuilt = _evaluated(_from_replay(expression, anchor))
            if str(_as_expression(rebuilt, anchor)._symbol_expr) != str(original):
                # Rust can consider a flattened sum equal to a grouped one,
                # even though binding parameters separately rounds differently.
                grouped = _evaluated(_from_replay(expression, anchor, True))
                if str(_as_expression(grouped, anchor)._symbol_expr) == str(original):
                    rebuilt = grouped
        normalized = _as_expression(rebuilt, anchor)
        for parameter in parameters:
            if parameter not in normalized.parameters:
                normalized = normalized + 0 * parameter
        if not normalized._qpy_replay:
            normalized = normalized + 0
        equivalent = normalized._symbol_expr == original or (
            real_literals
            and (original - normalized._symbol_expr).expand().is_zero is True
        )
    except (
        ArithmeticError,
        AttributeError,
        QiskitError,
        RecursionError,
        TypeError,
    ) as exc:
        raise ValueError(_UNSAFE) from exc

    if set(normalized.parameters) != set(parameters) or not equivalent:
        raise ValueError(_UNSAFE)
    return normalized
