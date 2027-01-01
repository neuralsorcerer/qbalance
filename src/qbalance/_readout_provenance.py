# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Find count slots that can safely stand for measurement parity."""

from __future__ import annotations

from collections.abc import Iterable
from numbers import Integral
from operator import add, and_, floordiv, ge, gt, le, lt, mul, or_, sub, xor
from typing import Any

from qiskit.circuit import ClassicalRegister, Clbit, ControlFlowOp, Measure
from qiskit.circuit.classical import expr, types
from qiskit.circuit.controlflow import (
    CASE_DEFAULT,
    ForLoopOp,
    IfElseOp,
    SwitchCaseOp,
    WhileLoopOp,
)

from qbalance.utils import (
    _authored_readout_definition,
    _classical_store_operation,
    _indexset_length,
    _is_identity_store,
    _loop_jump_kind,
    _measurement_blocks_cover_paths,
    _stored_clbits,
    bit_index,
    instruction_parts,
)

_ZERO = 1
_ONE = 2
_MEASURED_ZERO = 4
_MEASURED_ONE = 8
_ZEROS = _ZERO | _MEASURED_ZERO
_ONES = _ONE | _MEASURED_ONE
_MEASURED = _MEASURED_ZERO | _MEASURED_ONE
_COMPARISONS = frozenset({expr.Binary.Op.EQUAL, expr.Binary.Op.NOT_EQUAL})
_ORDERED_COMPARISONS = {
    expr.Binary.Op.LESS: lt,
    expr.Binary.Op.LESS_EQUAL: le,
    expr.Binary.Op.GREATER: gt,
    expr.Binary.Op.GREATER_EQUAL: ge,
}
_LOGICAL = frozenset({expr.Binary.Op.LOGIC_AND, expr.Binary.Op.LOGIC_OR})
_BOOL_BITWISE = {
    expr.Binary.Op.BIT_AND: expr.Binary.Op.LOGIC_AND,
    expr.Binary.Op.BIT_OR: expr.Binary.Op.LOGIC_OR,
    expr.Binary.Op.BIT_XOR: expr.Binary.Op.BIT_XOR,
}
_UINT_BITWISE = {
    expr.Binary.Op.BIT_AND: and_,
    expr.Binary.Op.BIT_OR: or_,
    expr.Binary.Op.BIT_XOR: xor,
}
_UINT_ARITHMETIC = {
    expr.Binary.Op.ADD: add,
    expr.Binary.Op.SUB: sub,
    expr.Binary.Op.MUL: mul,
    expr.Binary.Op.DIV: floordiv,
}
_UINT_SHIFTS = frozenset({expr.Binary.Op.SHIFT_LEFT, expr.Binary.Op.SHIFT_RIGHT})

_State = dict[Any, int]
_Paths = dict[str, _State]


def _merge(left: _State, right: _State) -> _State:
    return {bit: value | right[bit] for bit, value in left.items()}


def _join(left: _State | None, right: _State | None) -> _State | None:
    if left is None:
        return right
    if right is None:
        return left
    return _merge(left, right)


def _merge_exits(paths: _Paths, following: _Paths) -> None:
    for kind, state in following.items():
        previous = paths.get(kind)
        paths[kind] = state if previous is None else _merge(previous, state)


def _known_bit(bit: Any, state: _State) -> int | None:
    possible = state.get(bit, _ZERO | _ONE)
    if not possible & _ONES:
        return 0
    if not possible & _ZEROS:
        return 1
    return None


def _indexed_bit(node: Any, state: _State) -> Any | None:
    if isinstance(node, expr.Index) and isinstance(node.target, expr.Var):
        register = node.target.var
        if isinstance(register, ClassicalRegister):
            index = _known_value(node.index, state)
            if index is not None and 0 <= index < len(register):
                return register[index]
    return None


def _register_value_bits(value: Any) -> tuple[Clbit, ...] | None:
    """Find the little-endian register bits visible through casts and right shifts."""
    if isinstance(value, ClassicalRegister):
        return tuple(value)
    if (
        isinstance(value, expr.Var)
        and isinstance(value.var, ClassicalRegister)
        and isinstance(value.type, types.Uint)
        and value.type.width == len(value.var)
    ):
        return tuple(value.var)
    if (
        isinstance(value, expr.Cast)
        and isinstance(value.type, types.Uint)
        and isinstance(value.operand.type, types.Uint)
    ):
        bits = _register_value_bits(value.operand)
        if bits is not None:
            # Narrowing drops high bits. Widening introduces known zero bits,
            # so it cannot recover bits discarded by a previous cast.
            return bits[: value.type.width]
    if (
        isinstance(value, expr.Binary)
        and value.op == expr.Binary.Op.SHIFT_RIGHT
        and isinstance(value.type, types.Uint)
        and value.left.type == value.type
        and isinstance(value.right, expr.Value)
        and isinstance(value.right.type, types.Uint)
    ):
        shift = _known_value(value.right, {})
        bits = _register_value_bits(value.left)
        if shift is not None and bits is not None:
            # Bits shifted out of the low end disappear. Any new high bits
            # are zero and need no backing slots, as with a widening cast.
            return bits[shift:]
    return None


def _literal_uint_shift_amount(operand: Any) -> int | None:
    """Read an unsigned literal shift count from a supported expression."""
    if not isinstance(operand, expr.Binary) or operand.op not in _UINT_SHIFTS:
        return None
    amount = operand.right
    if isinstance(amount, expr.Value) and isinstance(amount.type, types.Uint):
        value = amount.value
        if (
            isinstance(value, int)
            and value >= 0
            and value.bit_length() <= amount.type.width
        ):
            return value
    return None


def _uint_significant_width(operand: Any) -> int | None:
    """Bound the number of non-padding bits in a register-backed expression."""
    if isinstance(operand.type, types.Bool):
        if isinstance(operand, expr.Value):
            return int(bool(operand.value))
        return 1
    if not isinstance(operand.type, types.Uint):
        return None
    width = int(operand.type.width)
    if isinstance(operand, expr.Var) and isinstance(operand.var, ClassicalRegister):
        return width if len(operand.var) == width else None
    if isinstance(operand, expr.Value):
        value = operand.value
        if isinstance(value, int) and value >= 0 and value.bit_length() <= width:
            return value.bit_length()
    elif isinstance(operand, (expr.Cast, expr.Unary)):
        child_width = _uint_significant_width(operand.operand)
        if child_width is not None:
            if isinstance(operand, expr.Cast):
                return min(width, child_width)
            if operand.op == expr.Unary.Op.BIT_NOT:
                return width
    elif (shift := _literal_uint_shift_amount(operand)) is not None:
        child_width = _uint_significant_width(operand.left)
        if child_width is not None:
            if operand.op == expr.Binary.Op.SHIFT_LEFT:
                return (
                    min(width, child_width + shift)
                    if child_width and shift < width
                    else 0
                )
            return max(0, min(width, child_width - shift))
    elif isinstance(operand, expr.Binary) and operand.op in _UINT_BITWISE:
        left = _uint_significant_width(operand.left)
        right = _uint_significant_width(operand.right)
        if left is not None and right is not None:
            if operand.op == expr.Binary.Op.BIT_AND:
                return min(width, left, right)
            return min(width, max(left, right))
    return None


def _is_boolean_negation(value: Any) -> bool:
    """Recognize logical negation and the bitwise complement of a Bool."""
    return isinstance(value, expr.Unary) and (
        value.op == expr.Unary.Op.LOGIC_NOT
        or (value.op == expr.Unary.Op.BIT_NOT and isinstance(value.type, types.Bool))
    )


def _boolean_operator(value: expr.Binary) -> expr.Binary.Op | None:
    """Treat bitwise operators on Bool expressions as Boolean operations."""
    if value.op in _LOGICAL:
        return value.op
    if isinstance(value.type, types.Bool):
        return _BOOL_BITWISE.get(value.op)
    return None


def _truncate_uint(value: int, width: int) -> int:
    return (
        value
        if value >= 0 and value.bit_length() <= width
        else value & ((1 << width) - 1)
    )


def _known_uint_binary(value: expr.Binary, state: _State, width: int) -> int | None:
    """Evaluate unsigned operations when the necessary operands are known."""
    op = value.op
    arithmetic = _UINT_ARITHMETIC.get(op)
    bitwise = _UINT_BITWISE.get(op)
    if arithmetic is None and bitwise is None and op not in _UINT_SHIFTS:
        return None
    left = _known_value(value.left, state)
    right = _known_value(value.right, state)
    if left is not None and right is not None:
        if bitwise is not None:
            return int(bitwise(left, right))
        if arithmetic is not None:
            if op == expr.Binary.Op.DIV and right == 0:
                return None
            return _truncate_uint(arithmetic(left, right), width)
        if right >= width:
            return 0
        if op == expr.Binary.Op.SHIFT_RIGHT:
            return left >> right
        return _truncate_uint(left, width - right) << right

    known = left if left is not None else right
    if op == expr.Binary.Op.BIT_AND and known == 0:
        return 0
    if (
        op == expr.Binary.Op.BIT_OR
        and known is not None
        and known.bit_count() == known.bit_length() == width
    ):
        return known
    return None


def _known_value(value: Any, state: _State) -> int | None:
    """Evaluate direct reads and simple deterministic expressions when known."""
    if isinstance(value, expr.Var):
        value = value.var
    if isinstance(value, expr.Value):
        if not isinstance(value.value, Integral):
            return None
        literal = int(value.value)
        if isinstance(value.type, types.Bool) and literal in (0, 1):
            return literal
        if (
            isinstance(value.type, types.Uint)
            and literal >= 0
            and literal.bit_length() <= value.type.width
        ):
            return literal
        return None
    if isinstance(value, Clbit):
        return _known_bit(value, state)
    register_bits = _register_value_bits(value)
    if register_bits is not None:
        result = 0
        for index, bit in enumerate(register_bits):
            known = _known_bit(bit, state)
            if known is None:
                return None
            result |= known << index
        return result
    if isinstance(value, expr.Index):
        bit = _indexed_bit(value, state)
        return _known_bit(bit, state) if bit is not None else None
    if isinstance(value, expr.Cast):
        operand = _known_value(value.operand, state)
        if operand is not None and isinstance(value.type, types.Bool):
            return int(bool(operand))
        if operand is not None and isinstance(value.type, types.Uint):
            return _truncate_uint(operand, value.type.width)
    if _is_boolean_negation(value):
        operand = _known_value(value.operand, state)
        return int(not operand) if operand is not None else None
    if (
        isinstance(value, expr.Unary)
        and value.op == expr.Unary.Op.BIT_NOT
        and isinstance(value.type, types.Uint)
    ):
        operand = _known_value(value.operand, state)
        return None if operand is None else _truncate_uint(~operand, value.type.width)
    if isinstance(value, expr.Binary) and value.op in _COMPARISONS:
        operand = value.left
        equality = value.op == expr.Binary.Op.EQUAL
        if (
            isinstance(operand, expr.Var)
            and isinstance(operand.var, (Clbit, ClassicalRegister))
            and isinstance(operand.type, (types.Bool, types.Uint))
            and isinstance(value.right, expr.Var)
            and operand == value.right
        ):
            return int(equality)
        left = _known_value(value.left, state)
        right = _known_value(value.right, state)
        if left is not None and right is not None:
            return int((left == right) == equality)
    if isinstance(value, expr.Binary) and value.op in _ORDERED_COMPARISONS:
        left = _known_value(value.left, state)
        right = _known_value(value.right, state)
        if left is not None and right is not None:
            return int(_ORDERED_COMPARISONS[value.op](left, right))
    if isinstance(value, expr.Binary) and isinstance(value.type, types.Uint):
        return _known_uint_binary(value, state, value.type.width)
    if (
        isinstance(value, expr.Binary)
        and (logical := _boolean_operator(value)) is not None
    ):
        left = _known_value(value.left, state)
        right = _known_value(value.right, state)
        if logical == expr.Binary.Op.BIT_XOR:
            return left ^ right if left is not None and right is not None else None
        decisive = int(logical == expr.Binary.Op.LOGIC_OR)
        if decisive in (left, right):
            return decisive
        if left is not None and right is not None:
            return 1 - decisive
    return None


def _one_bit_slot(value: Any, state: _State) -> Any | None:
    """Find the underlying slot when an expression preserves a single bit."""
    if isinstance(value, expr.Cast):
        if isinstance(value.type, types.Bool) or (
            isinstance(value.type, types.Uint) and value.type.width > 0
        ):
            return _one_bit_slot(value.operand, state)
    if isinstance(value, expr.Var):
        value = value.var
    elif isinstance(value, expr.Index):
        value = _indexed_bit(value, state)
    if isinstance(value, ClassicalRegister) and len(value) == 1:
        value = value[0]
    return value if isinstance(value, Clbit) and value in state else None


def _register_value_paths(
    register_bits: tuple[Clbit, ...],
    expected: int,
    state: _State,
    *,
    mask: int | None = None,
) -> tuple[_State | None, _State | None]:
    """Refine equality paths using the register's bit order and retained bits."""
    expected = int(expected)
    if (
        expected < 0
        or expected.bit_length() > len(register_bits)
        or (mask is not None and expected & ~mask)
    ):
        return None, state

    matching: _State = {}
    differing: _State = {}
    for index, bit in enumerate(register_bits):
        if mask is not None and not mask & (1 << index):
            continue
        possible = state.get(bit)
        if possible is None:
            return state, state
        required = _ONES if (expected >> index) & 1 else _ZEROS
        match = possible & required
        if not match:
            return None, state
        matching[bit] = match
        if other := possible & ~required:
            differing[bit] = other

    if not differing:
        return state, None
    # Several possible differences form a disjunction. Only a unique
    # differing bit can be narrowed on the unequal path.
    unequal = state | differing if len(differing) == 1 else state
    return state | matching, unequal


def _less_than_paths(
    value: Any, bound: int, state: _State
) -> tuple[_State | None, _State | None]:
    """Refine bit possibilities below and at or above an unsigned bound."""
    bits = _register_value_bits(value)
    if bits is None:
        bit = _one_bit_slot(value, state)
        if bit is None:
            return state, state
        bits = (bit,)
    if any(bit not in state for bit in bits):
        return state, state

    minimum = sum(
        1 << index for index, bit in enumerate(bits) if not state[bit] & _ZEROS
    )
    maximum = sum(1 << index for index, bit in enumerate(bits) if state[bit] & _ONES)
    if maximum < bound:
        return state, None
    if minimum >= bound:
        return None, state

    below, at_or_above = state.copy(), state.copy()
    for index, bit in enumerate(bits):
        place = 1 << index
        # Force this bit in the most favorable value for each path. If the
        # comparison still fails, that bit value can't occur on the path.
        if (minimum | place) >= bound:
            below[bit] &= _ZEROS
        if (maximum & ~place) < bound:
            at_or_above[bit] &= _ONES
    return below, at_or_above


def _ordered_comparison_paths(
    value: expr.Binary, state: _State
) -> tuple[_State | None, _State | None]:
    """Split an unsigned ordering comparison with one known operand."""
    left, right = value.left, value.right
    if value.op in {expr.Binary.Op.GREATER, expr.Binary.Op.GREATER_EQUAL}:
        left, right = right, left
    inclusive = value.op in {expr.Binary.Op.LESS_EQUAL, expr.Binary.Op.GREATER_EQUAL}
    bound = _known_value(right, state)
    if bound is not None:
        return _less_than_paths(left, bound + int(inclusive), state)
    bound = _known_value(left, state)
    if bound is None:
        return state, state
    below, at_or_above = _less_than_paths(right, bound + int(not inclusive), state)
    return at_or_above, below


def _value_paths(
    value: Any, expected: int, state: _State
) -> tuple[_State | None, _State | None]:
    """Refine matching and other paths for supported classical expressions."""
    known = _known_value(value, state)
    if known is not None:
        return (state, None) if known == expected else (None, state)

    if _is_boolean_negation(value):
        if expected not in (0, 1):
            return None, state
        if isinstance(value.operand.type, types.Bool):
            return _value_paths(value.operand, 1 - expected, state)
    if (
        isinstance(value, expr.Unary)
        and value.op == expr.Unary.Op.BIT_NOT
        and isinstance(value.type, types.Uint)
        and value.operand.type == value.type
    ):
        # Complement is its own inverse at the declared width. Keep that
        # width through casts so a widened register's padding is also checked.
        width = value.type.width
        if expected < 0 or expected.bit_length() > width:
            return None, state
        return _value_paths(value.operand, _truncate_uint(~expected, width), state)
    if isinstance(value, expr.Binary) and value.op in _COMPARISONS:
        if expected not in (0, 1):
            return None, state
        operand, other = value.left, value.right
        reference = _known_value(other, state)
        if reference is None:
            operand, reference = other, _known_value(operand, state)
        if reference is not None:
            equal, unequal = _value_paths(operand, reference, state)
            requires_equal = (value.op == expr.Binary.Op.EQUAL) == bool(expected)
            return (equal, unequal) if requires_equal else (unequal, equal)
    if isinstance(value, expr.Binary) and value.op in _ORDERED_COMPARISONS:
        if expected not in (0, 1):
            return None, state
        true, false = _ordered_comparison_paths(value, state)
        return (true, false) if expected else (false, true)
    if (
        isinstance(value, expr.Binary)
        and (logical := _boolean_operator(value)) is not None
    ):
        if expected not in (0, 1):
            return None, state
        if logical == expr.Binary.Op.BIT_XOR:
            left = _known_value(value.left, state)
            if left is not None:
                return _value_paths(value.right, expected ^ left, state)
            right = _known_value(value.right, state)
            if right is not None:
                return _value_paths(value.left, expected ^ right, state)
            return state, state
        # OR is true if either operand is true, and AND is false if either
        # is false. The other result requires both operands to agree.
        decisive = int(logical == expr.Binary.Op.LOGIC_OR)
        matching, remaining = _value_paths(value.left, decisive, state)
        other = None
        if remaining is not None:
            right_match, other = _value_paths(value.right, decisive, remaining)
            matching = _join(matching, right_match)
        return (matching, other) if expected == decisive else (other, matching)

    register_bits = _register_value_bits(value)
    if register_bits is not None:
        return _register_value_paths(register_bits, expected, state)
    if (
        isinstance(value, expr.Binary)
        and isinstance(value.type, types.Uint)
        and value.op in _UINT_BITWISE
    ):
        operand = value.left
        mask = _known_value(value.right, state)
        if mask is None:
            operand, mask = value.right, _known_value(value.left, state)
        if mask is not None:
            register_bits = _register_value_bits(operand)
            if register_bits is not None:
                if value.op == expr.Binary.Op.BIT_XOR:
                    return _register_value_paths(register_bits, expected ^ mask, state)
                if value.op == expr.Binary.Op.BIT_OR:
                    if (expected & mask) != mask:
                        return None, state
                    # Forced ones carry no information about the source slots.
                    expected &= ~mask
                    mask = ~mask
                return _register_value_paths(register_bits, expected, state, mask=mask)
    if isinstance(value, expr.Cast) and isinstance(value.operand.type, types.Uint):
        if isinstance(value.type, types.Bool):
            if expected not in (0, 1):
                return None, state
            zero_path, nonzero_path = _value_paths(value.operand, 0, state)
            return (nonzero_path, zero_path) if expected else (zero_path, nonzero_path)
        if (
            isinstance(value.type, types.Uint)
            and value.type.width >= value.operand.type.width
        ):
            return _value_paths(value.operand, expected, state)
    bit = _one_bit_slot(value, state)
    if bit is None:
        return state, state
    if expected not in (0, 1):
        return None, state

    one = state[bit] & _ONES
    zero = state[bit] & _ZEROS
    positive = (state | {bit: one}) if one else None
    negative = (state | {bit: zero}) if zero else None
    return (positive, negative) if expected else (negative, positive)


def _condition_paths(
    condition: Any, state: _State
) -> tuple[_State | None, _State | None]:
    value, expected = condition if isinstance(condition, tuple) else (condition, 1)
    if isinstance(value, (ClassicalRegister, Clbit)):
        width = 1 if isinstance(value, Clbit) else len(value)
        if (
            not isinstance(expected, Integral)
            or expected < 0
            or int(expected).bit_length() > width
        ):
            # Some backends mask out-of-range legacy tuple values to the
            # operand width. Keep both paths when their meaning can vary.
            return state, state
    return _value_paths(value, expected, state)


def _known_uint_store_bits(
    value: expr.Expr, state: _State, width: int, *, start: int = 0
) -> tuple[int | None, ...]:
    """Read a little-endian window of known bits, zero-extending as needed."""
    # Clip before applying operators such as complement. Bits discarded by
    # a narrowing cast or a shift stay discarded at any later wider type.
    if isinstance(value.type, types.Uint):
        active_width = min(width, max(0, int(value.type.width) - start))
    elif isinstance(value.type, types.Bool):
        active_width = min(width, max(0, 1 - start))
    else:
        active_width = width
    padding = (0,) * (width - active_width)
    if not active_width:
        return padding
    inverted = False
    while (
        isinstance(value, expr.Unary)
        and value.op == expr.Unary.Op.BIT_NOT
        and isinstance(value.type, types.Uint)
        and value.operand.type == value.type
    ):
        inverted = not inverted
        value = value.operand
    source_bits = _register_value_bits(value)
    if source_bits is not None:
        visible = source_bits[start : start + active_width]
        known_bits = tuple(_known_bit(bit, state) for bit in visible) + (0,) * (
            active_width - len(visible)
        )
    elif (
        isinstance(value, expr.Cast)
        and isinstance(value.type, types.Uint)
        and isinstance(value.operand.type, (types.Bool, types.Uint))
    ):
        known_bits = _known_uint_store_bits(
            value.operand, state, active_width, start=start
        )
    elif (
        isinstance(value, expr.Binary)
        and value.op in _UINT_SHIFTS
        and isinstance(value.type, types.Uint)
        and value.left.type == value.type
        and isinstance(value.right, expr.Value)
        and isinstance(value.right.type, types.Uint)
        and (shift := _known_value(value.right, {})) is not None
    ):
        if value.op == expr.Binary.Op.SHIFT_LEFT:
            leading_zeros = min(active_width, max(0, shift - start))
            known_bits = (0,) * leading_zeros + _known_uint_store_bits(
                value.left,
                state,
                active_width - leading_zeros,
                start=max(0, start - shift),
            )
        else:
            known_bits = _known_uint_store_bits(
                value.left, state, active_width, start=start + shift
            )
    elif (
        isinstance(value, expr.Binary)
        and isinstance(value.type, types.Uint)
        and value.left.type == value.right.type == value.type
        and (bitwise := _UINT_BITWISE.get(value.op)) is not None
    ):
        left = _known_uint_store_bits(value.left, state, active_width, start=start)
        right = _known_uint_store_bits(value.right, state, active_width, start=start)
        merged: list[int | None] = []
        for left_bit, right_bit in zip(left, right, strict=True):
            if left_bit is not None and right_bit is not None:
                merged.append(int(bitwise(left_bit, right_bit)))
            elif value.op == expr.Binary.Op.BIT_AND and 0 in (left_bit, right_bit):
                merged.append(0)
            elif value.op == expr.Binary.Op.BIT_OR and 1 in (left_bit, right_bit):
                merged.append(1)
            else:
                merged.append(None)
        known_bits = tuple(merged)
    else:
        known = _known_value(value, state)
        if known is None:
            known_bits = (None,) * active_width
        else:
            known >>= start
            known_bits = tuple((known >> index) & 1 for index in range(active_width))
    if inverted:
        known_bits = tuple(None if bit is None else 1 - bit for bit in known_bits)
    return known_bits + padding


def _correlated_index_addresses(
    index: Any, state: _State, width: int, register_size: int
) -> list[int] | None:
    """Resolve repeated bit references under the same bounded assignment."""
    sources: set[Clbit] = set()
    repeated = False
    for variable in expr.iter_vars(index):
        resource = variable.var
        if not isinstance(resource, (Clbit, ClassicalRegister)):
            return None
        source_bits = (resource,) if isinstance(resource, Clbit) else resource
        for bit in source_bits:
            if _known_bit(bit, state) is None:
                repeated |= bit in sources
                sources.add(bit)
                # Keep enumeration bounded by the number of valid addresses.
                if (1 << len(sources)) > register_size:
                    return None
    if not repeated:
        return None

    addresses = set()
    for assignment in range(1 << len(sources)):
        assigned = state | {
            bit: _ONE if assignment & (1 << position) else _ZERO
            for position, bit in enumerate(sources)
        }
        bits = _known_uint_store_bits(index, assigned, width)
        if None in bits:
            return None
        address = sum(1 << position for position, bit in enumerate(bits) if bit == 1)
        if address >= register_size:
            return None
        addresses.add(address)
    return sorted(addresses)


def _indexed_write_bits(target: Any, state: _State) -> tuple[Clbit, ...] | None:
    """Resolve destinations of an indexed store when every address fits."""
    known = _indexed_bit(target, state)
    if known is not None:
        return (known,)
    if not (
        isinstance(target, expr.Index)
        and isinstance(target.target, expr.Var)
        and isinstance(target.target.var, ClassicalRegister)
        and isinstance(target.index.type, types.Uint)
    ):
        return None
    register, index = target.target.var, target.index
    width = int(index.type.width)
    address_width = len(register).bit_length()
    # A cast or mask can keep every address small even when the declared
    # type is wide. Use that bound before projecting any individual bits.
    index_width = _uint_significant_width(index) if width > address_width else width
    if index_width is None or index_width > address_width:
        return None
    bits = _known_uint_store_bits(index, state, index_width)
    fixed = sum(1 << position for position, bit in enumerate(bits) if bit == 1)
    varying = sum(1 << position for position, bit in enumerate(bits) if bit is None)
    if varying:
        addresses = _correlated_index_addresses(
            index, state, index_width, len(register)
        )
        if addresses is not None:
            return tuple(register[address] for address in addresses)
    upper = fixed | varying
    if upper >= len(register):
        return None
    return tuple(
        register[offset]
        for offset in range(fixed, upper + 1)
        if offset & ~varying == fixed
    )


def _after_store(operation: Any, state: _State) -> _State:
    if _is_identity_store(operation):
        return state
    target = operation.lvalue
    indexed_bits = _indexed_write_bits(target, state)
    strong_write = isinstance(target, expr.Var) or (
        indexed_bits is not None and len(indexed_bits) == 1
    )
    if isinstance(target, expr.Var) and isinstance(target.var, ClassicalRegister):
        # Registers are little-endian. Use the lvalue's order, independent of
        # the order in which the same bits appear in the enclosing circuit.
        bits = tuple(target.var)
        bit_values = _known_uint_store_bits(operation.rvalue, state, len(bits))
    else:
        bits = (
            indexed_bits
            if indexed_bits is not None
            else tuple(_stored_clbits(operation))
        )
        bit_values = (_known_value(operation.rvalue, state),) * len(bits)
    stored = {}
    for bit, bit_value in zip(bits, bit_values, strict=True):
        if bit not in state or (
            bit_value is not None and _known_bit(bit, state) == bit_value
        ):
            # A branch can establish that this write preserves the readout.
            continue
        possible = _ZERO | _ONE
        if bit_value is not None:
            possible = _ONE if bit_value else _ZERO
        stored[bit] = possible if strong_write else state[bit] | possible
    return state | stored


def _paths(
    data: Iterable[Any], state: _State, active_definitions: frozenset[int]
) -> _Paths:
    exits: _Paths = {}
    for entry in data:
        operation, _, cargs = instruction_parts(entry)
        if (jump := _loop_jump_kind(operation)) is not None:
            _merge_exits(exits, {jump: state})
            return exits
        if isinstance(operation, Measure):
            state = state | dict.fromkeys(cargs, _MEASURED)
        elif (store := _classical_store_operation(operation)) is not None:
            state = _after_store(store, state)

        if isinstance(operation, (ForLoopOp, WhileLoopOp)) and operation.blocks:
            following = _loop_paths(
                operation, operation.blocks[0], cargs, state, active_definitions
            )
        else:
            if isinstance(operation, ControlFlowOp) and operation.blocks:
                paths = _branch_paths(
                    operation, operation.blocks, cargs, state, active_definitions
                )
            elif (
                definition := _authored_readout_definition(
                    operation, cargs, active_definitions
                )
            ) is not None:
                paths = _block_paths(
                    definition, cargs, state, active_definitions | {id(definition)}
                )
            else:
                continue
            following = paths.pop("fallthrough", None)
            _merge_exits(exits, paths)
        if following is None:
            return exits
        state = following
    _merge_exits(exits, {"fallthrough": state})
    return exits


def _block_paths(
    block: Any,
    cargs: tuple[Any, ...],
    state: _State,
    active_definitions: frozenset[int],
) -> _Paths:
    outer_slots = dict(zip(block.clbits, cargs))
    inputs = {bit: state[outer] for bit, outer in outer_slots.items()}
    return {
        kind: state | {outer_slots[bit]: value for bit, value in exit_state.items()}
        for kind, exit_state in _paths(block.data, inputs, active_definitions).items()
    }


def _switch_paths(
    operation: Any,
    cargs: tuple[Any, ...],
    state: _State,
    active_definitions: frozenset[int],
) -> _Paths:
    """Analyze explicit labels and pass their remaining paths to the default."""
    paths: _Paths = {}
    unmatched: _State | None = state
    target = operation.target
    remaining_bits = {0, 1}
    default = None
    for labels, block in operation.cases_specifier():
        if CASE_DEFAULT in labels:
            default = block
            continue
        for label in labels:
            if unmatched is None:
                return paths
            remaining_bits.discard(label)
            matching, unmatched = _value_paths(target, label, unmatched)
            if matching is not None:
                _merge_exits(
                    paths, _block_paths(block, cargs, matching, active_definitions)
                )

    if unmatched is None:
        return paths
    if default is None:
        if not _measurement_blocks_cover_paths(operation, operation.blocks):
            _merge_exits(paths, {"fallthrough": unmatched})
        return paths

    target_type = getattr(target, "type", None)
    visible_bits = _register_value_bits(target)
    if (
        isinstance(target_type, types.Bool)
        or (isinstance(target_type, types.Uint) and target_type.width == 1)
        or _one_bit_slot(target, unmatched) is not None
        or (visible_bits is not None and len(visible_bits) == 1)
    ):
        # Keep the two one-bit states distinct while analyzing the default.
        # Its body may use the selector to correlate more than one slot.
        for value in sorted(remaining_bits):
            matching, _ = _value_paths(target, value, unmatched)
            if matching is not None:
                _merge_exits(
                    paths, _block_paths(default, cargs, matching, active_definitions)
                )
    else:
        _merge_exits(paths, _block_paths(default, cargs, unmatched, active_definitions))
    return paths


def _branch_paths(
    operation: Any,
    blocks: tuple[Any, ...],
    cargs: tuple[Any, ...],
    state: _State,
    active_definitions: frozenset[int],
) -> _Paths:
    if isinstance(operation, IfElseOp):
        true, false = _condition_paths(operation.condition, state)
        paths = (
            _block_paths(blocks[0], cargs, true, active_definitions)
            if true is not None
            else {}
        )
        if false is not None:
            alternative = (
                _block_paths(blocks[1], cargs, false, active_definitions)
                if len(blocks) > 1
                else {"fallthrough": false}
            )
            _merge_exits(paths, alternative)
        return paths

    if isinstance(operation, SwitchCaseOp):
        return _switch_paths(operation, cargs, state, active_definitions)

    paths = (
        {}
        if _measurement_blocks_cover_paths(operation, blocks)
        else {"fallthrough": state}
    )
    for block in blocks:
        _merge_exits(paths, _block_paths(block, cargs, state, active_definitions))
    return paths


def _loop_paths(
    operation: Any,
    block: Any,
    cargs: tuple[Any, ...],
    state: _State,
    active_definitions: frozenset[int],
) -> _State | None:
    remaining = (
        _indexset_length(operation.params[0])
        if isinstance(operation, ForLoopOp)
        else None
    )
    if remaining == 0:
        return state
    exits: _State | None = None
    later_entries: _State | None = None
    exact_entries: dict[bytes, int] = {}
    # Bound the exact prefix by the same per-slot state budget as widening.
    exact_limit = 4 * len(cargs) + 1
    while True:
        if remaining is None:
            entered, skipped = _condition_paths(operation.condition, state)
            exits = _join(exits, skipped)
            if entered is None:
                return exits
            state = entered

        exact_iteration = len(exact_entries) <= exact_limit
        if exact_iteration:
            # Keep early iterations separate. A repeated entry has the same
            # future readouts and exits. Include the guard's state for while loops.
            key = (
                bytes(state.values())
                if remaining is None
                else bytes(state[bit] for bit in cargs)
            )
            previous = exact_entries.get(key)
            if previous is not None:
                if remaining is None:
                    return exits
                remaining %= previous - remaining
                if remaining == 0:
                    return _join(exits, state)
            exact_entries[key] = remaining or 0
        paths = _block_paths(block, cargs, state, active_definitions)
        exits = _join(exits, paths.get("break_loop"))
        following = _join(paths.get("fallthrough"), paths.get("continue_loop"))
        if following is None:
            return exits

        if remaining is not None:
            remaining -= 1
            if remaining == 0:
                return _join(exits, following)
        if exact_iteration:
            state = following
            continue

        # Widen while loops and finite loops with long, nonrepeating traces.
        # Each widening adds at most four possibilities per bit.
        widened = (
            following if later_entries is None else _merge(later_entries, following)
        )
        if widened == later_entries:
            return _join(exits, following) if remaining is not None else exits
        later_entries = state = widened


def _output_bit_state(circuit: Any) -> _State:
    return _paths(circuit.data, dict.fromkeys(circuit.clbits, _ZERO), frozenset()).get(
        "fallthrough", {}
    )


def measurement_parity_slots(
    circuit: Any,
) -> tuple[tuple[int, ...] | None, tuple[int, ...]]:
    """Return measured slots and report any also filled by nonzero classical writes.

    Untouched classical memory starts at zero and contributes neutral parity.
    A slot with a possible nonzero classical write and a possible readout is
    ambiguous in aggregate counts. Return both its measured status and the
    conflict so consumers can preserve counts without misreporting parity.
    """
    if not hasattr(circuit, "clbits") or not hasattr(circuit, "data"):
        return None, ()
    state = _output_bit_state(circuit)
    measured: list[int] = []
    conflicts: list[int] = []
    for bit, possible in state.items():
        if possible & _MEASURED:
            slot = bit_index(circuit, bit)
            measured.append(slot)
            if possible & _ONE:
                conflicts.append(slot)
    projection = (
        None if len(measured) == len(circuit.clbits) else tuple(sorted(measured))
    )
    return projection, tuple(sorted(conflicts))
