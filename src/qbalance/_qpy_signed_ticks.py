# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Represent signed duration literals in legacy Python QPY."""

from __future__ import annotations

from collections.abc import Callable
from copy import copy
from typing import Any

_MIN_TICKS = -(1 << 63)
_INVALID = "Invalid QBalance QPY signed tick literal"


def _rewrite(expression: Any, transform: Callable[[Any, str], Any]) -> Any:
    from qiskit.circuit.classical import expr

    def visit(node: Any, path: str) -> Any:
        replacement = transform(node, path)
        if replacement is not node:
            return replacement
        if isinstance(node, (expr.Cast, expr.Unary)):
            operand = visit(node.operand, path + "0")
            if operand is not node.operand:
                if isinstance(node, expr.Cast):
                    return expr.Cast(operand, node.type, implicit=node.implicit)
                return expr.Unary(node.op, operand, node.type)
        elif isinstance(node, expr.Binary):
            left, right = visit(node.left, path + "0"), visit(node.right, path + "1")
            if left is not node.left or right is not node.right:
                return expr.Binary(node.op, left, right, node.type)
        elif isinstance(node, expr.Index):
            target, index = visit(node.target, path + "0"), visit(
                node.index, path + "1"
            )
            if target is not node.target or index is not node.index:
                return expr.Index(target, index, node.type)
        return node

    return visit(expression, "")


def _subtraction(ticks: int) -> Any:
    from qiskit.circuit import Duration
    from qiskit.circuit.classical import expr

    zero = Duration.dt(0)
    if ticks == _MIN_TICKS:
        half = Duration.dt(1 << 62)
        return expr.sub(expr.sub(zero, half), half)
    return expr.sub(zero, Duration.dt(-ticks))


def encode_signed_ticks(expression: Any) -> tuple[Any, dict[str, int]]:
    from qiskit.circuit import Duration
    from qiskit.circuit.classical import expr

    positions: dict[str, int] = {}

    def encode(node: Any, path: str) -> Any:
        if (
            isinstance(node, expr.Value)
            and isinstance(node.value, Duration)
            and node.value.unit() == "dt"
            and (ticks := int(node.value.value())) < 0
        ):
            positions[path] = ticks
            return _subtraction(ticks)
        return node

    return _rewrite(expression, encode), positions


def decode_signed_ticks(expression: Any, positions: Any) -> Any:
    from qiskit.circuit import Duration
    from qiskit.circuit.classical import expr

    if not isinstance(positions, dict) or not positions:
        raise ValueError(_INVALID)
    pending = dict(positions)

    def decode(node: Any, path: str) -> Any:
        if path not in pending:
            return node
        ticks = pending.pop(path)
        if type(ticks) is not int or not _MIN_TICKS <= ticks < 0:
            raise ValueError(_INVALID)
        if node != _subtraction(ticks):
            raise ValueError(_INVALID)
        return expr.lift(Duration.dt(ticks))

    restored = _rewrite(expression, decode)
    if pending:
        raise ValueError(_INVALID)
    return restored


def _classical_expression(operation: Any) -> Any:
    from qiskit.circuit import IfElseOp, Store, SwitchCaseOp, WhileLoopOp

    if type(operation) is Store:
        return operation.rvalue
    if type(operation) is SwitchCaseOp:
        return operation.target
    if type(operation) in (IfElseOp, WhileLoopOp):
        return operation.condition
    return None


def _with_classical_expression(operation: Any, expression: Any) -> Any:
    from qiskit.circuit import Store, SwitchCaseOp

    restored = copy(operation)
    if type(restored) is Store:
        restored.params = [operation.lvalue, expression]
    elif type(restored) is SwitchCaseOp:
        restored.target = expression
    else:
        restored.condition = expression
    return restored


def encode_classical_signed_ticks(operation: Any) -> tuple[Any, dict[str, int]]:
    from qiskit.circuit.classical import expr

    expression = _classical_expression(operation)
    if not isinstance(expression, expr.Expr):
        return operation, {}
    carrier, positions = encode_signed_ticks(expression)
    if not positions:
        return operation, positions
    return _with_classical_expression(operation, carrier), positions


def decode_classical_signed_ticks(operation: Any, positions: Any) -> Any:
    from qiskit.circuit.classical import expr

    expression = _classical_expression(operation)
    if not isinstance(expression, expr.Expr):
        raise ValueError(_INVALID)
    return _with_classical_expression(
        operation, decode_signed_ticks(expression, positions)
    )
