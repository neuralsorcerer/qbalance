# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Canonicalize QPY expression symbols and native vector references."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from struct import Struct
from typing import Any, Protocol

_COUNT = Struct("!H")
_VECTOR = Struct("!HQ16s")
_INLINE_ELEMENT = Struct("!HQ16sQ")
_INDEXED_ELEMENT = Struct("!HQ")
_EXPRESSION = Struct("!QQ")
_REPLAY = Struct("!Bc16sc16s")
_REPLAY_LEFT = Struct("!Bc").size
_REPLAY_RIGHT = Struct("!Bc16sc").size
_REPLAY_OPCODES = frozenset((*range(15), *range(16, 21), 255))
_REPLAY_OPERANDS = b"ifcpnse"
_SYMBOL = Struct("!ccQ")
_PARAMETER = Struct("!H16s")
_U64 = Struct("!Q")
_MAP_ITEM = Struct("!HcH")


class _Cursor(Protocol):
    @property
    def remaining(self) -> int: ...

    def unpack(self, layout: Struct, /) -> tuple[Any, ...]: ...

    def take(self, size: int, /) -> bytes: ...


@dataclass(frozen=True)
class VectorMap:
    """Native vector references use indices scoped to the enclosing circuit."""

    indices: tuple[int, ...]
    roots_and_sizes: tuple[tuple[int, int], ...]


def normalize_vector_table(cursor: _Cursor) -> tuple[bytes, VectorMap]:
    """Return UUID-ordered rows and a map from old to canonical indices."""
    (count,) = cursor.unpack(_COUNT)
    if count > cursor.remaining // _VECTOR.size:
        raise ValueError("Truncated QPY parameter vector table")

    rows: dict[bytes, tuple[int, bytes]] = {}
    roots_and_sizes: list[tuple[int, int]] = []
    for index in range(count):
        name_size, size, uuid = cursor.unpack(_VECTOR)
        name = cursor.take(name_size)
        name.decode("utf-8")
        if uuid in rows:
            raise ValueError("Duplicate QPY parameter vector UUID")
        rows[uuid] = (index, _VECTOR.pack(name_size, size, uuid) + name)
        roots_and_sizes.append((int.from_bytes(uuid, "big"), size))

    indices = [0] * count
    table = [_COUNT.pack(count)]
    for new_index, uuid in enumerate(sorted(rows)):
        old_index, row = rows[uuid]
        indices[old_index] = new_index
        table.append(row)
    return b"".join(table), VectorMap(tuple(indices), tuple(roots_and_sizes))


def _normalize_element(
    payload: bytes, offset: int, vectors: VectorMap | None
) -> tuple[bytes, int]:
    if vectors is None:
        end = offset + _INLINE_ELEMENT.size
        if end > len(payload):
            raise ValueError("Truncated QPY inline parameter vector element")
        name_size, _, uuid_bytes, element_index = _INLINE_ELEMENT.unpack_from(
            payload, offset
        )
        uuid = int.from_bytes(uuid_bytes, "big")
        end += name_size
        # An element can remain in a circuit after its vector has shrunk.
        # The inline record carries its UUID and preserves the authored size.
        if end > len(payload) or uuid < element_index:
            raise ValueError("Invalid QPY inline parameter vector element")
        return payload[offset:end], uuid

    if offset + _INDEXED_ELEMENT.size > len(payload):
        raise ValueError("Truncated QPY parameter vector reference")
    vector_index, element_index = _INDEXED_ELEMENT.unpack_from(payload, offset)
    if vector_index >= len(vectors.indices):
        raise ValueError("Unknown QPY parameter vector reference")
    root, size = vectors.roots_and_sizes[vector_index]
    uuid = root + element_index
    if element_index >= size or uuid >= 1 << 128:
        raise ValueError("Invalid QPY parameter vector element")
    return _INDEXED_ELEMENT.pack(vectors.indices[vector_index], element_index), uuid


def _normalize_expression(payload: bytes, vectors: VectorMap | None) -> bytes:
    if len(payload) < _EXPRESSION.size:
        raise ValueError("Truncated QPY parameter expression")
    symbol_count, replay_size = _EXPRESSION.unpack_from(payload)
    offset = _EXPRESSION.size + replay_size
    if offset > len(payload) or replay_size % _REPLAY.size:
        raise ValueError("Invalid QPY parameter expression replay size")

    # These fixed-size replay entries refer to symbols by UUID. The legacy
    # substitution opcode carries variable-size typed values.
    replay = memoryview(payload)[_EXPRESSION.size : offset]
    for opcode, lhs, _, rhs, _ in _REPLAY.iter_unpack(replay):
        if (
            opcode not in _REPLAY_OPCODES
            or lhs not in _REPLAY_OPERANDS
            or rhs not in _REPLAY_OPERANDS
        ):
            raise ValueError("Unsupported QPY parameter expression replay entry")

    prefix = payload[:offset]
    symbols: dict[int, bytes] = {}
    for _ in range(symbol_count):
        if offset + _SYMBOL.size > len(payload):
            raise ValueError("Truncated QPY parameter expression symbol")
        symbol, value, value_size = _SYMBOL.unpack_from(payload, offset)
        start = offset
        offset += _SYMBOL.size
        if symbol != value or value_size:
            raise ValueError("Unsupported QPY parameter expression symbol value")
        if symbol == b"v":
            element, uuid = _normalize_element(payload, offset, vectors)
            row = payload[start:offset] + element
            offset += len(element)
        elif symbol == b"p":
            if offset + _PARAMETER.size > len(payload):
                raise ValueError("Truncated QPY parameter expression symbol")
            name_size, uuid_bytes = _PARAMETER.unpack_from(payload, offset)
            uuid = int.from_bytes(uuid_bytes, "big")
            offset += _PARAMETER.size + name_size
            if offset > len(payload):
                raise ValueError("Truncated QPY parameter expression symbol name")
            row = payload[start:offset]
        else:
            raise ValueError("Unknown QPY parameter expression symbol type")
        if uuid in symbols:
            # QPY resolves replay operands through a UUID-keyed map, so the
            # order of duplicate definitions could affect their meaning.
            raise ValueError("Duplicate QPY parameter expression symbol UUID")
        symbols[uuid] = row
    if offset != len(payload):
        raise ValueError("Unexpected data after QPY parameter expression")
    return prefix + b"".join(symbols[uuid] for uuid in sorted(symbols))


def normalize_parameter(tag: bytes, payload: bytes, vectors: VectorMap | None) -> bytes:
    """Normalize references and symbol order while preserving expression replay."""
    if tag == b"v":
        element, _ = _normalize_element(payload, 0, vectors)
        if len(payload) != len(element):
            raise ValueError("Invalid QPY parameter vector reference size")
        return element
    if tag == b"e":
        return _normalize_expression(payload, vectors)
    return payload


def visit_complex_replay_operands(
    data: bytes, version: int, visit_operand: Callable[[int], None]
) -> None:
    """Locate complex operands inside a complete parameter expression."""

    def advance(position: int, size: int, end: int) -> int:
        if size > end - position:
            raise ValueError("Truncated QPY parameter expression")
        return position + size

    def walk_mapping(position: int, end: int) -> None:
        header_end = advance(position, _U64.size, end)
        (count,) = _U64.unpack_from(data, position)
        position = header_end
        for _ in range(count):
            header_end = advance(position, _MAP_ITEM.size, end)
            key_size, tag, size = _MAP_ITEM.unpack_from(data, position)
            position = advance(header_end, key_size, end)
            stop = advance(position, size, end)
            if tag == b"e" and walk_expression(position, stop) != stop:
                raise ValueError("Unexpected data in QPY parameter binding")
            position = stop
        if position != end:
            raise ValueError("Unexpected data in QPY parameter substitution")

    def walk_expression(position: int, end: int) -> int:
        replay_start = advance(position, _EXPRESSION.size, end)
        symbol_count, replay_size = _EXPRESSION.unpack_from(data, position)
        replay_end = advance(replay_start, replay_size, end)
        position = replay_start
        while position < replay_end:
            stop = advance(position, _REPLAY.size, replay_end)
            opcode, lhs, left, rhs, right = _REPLAY.unpack_from(data, position)
            if lhs == b"u" and rhs == b"n" and opcode in (13, 15):
                (size,) = _U64.unpack_from(left)
                mapping_end = advance(stop, size, replay_end)
                walk_mapping(stop, mapping_end)
                position = mapping_end
                continue
            if (
                opcode not in _REPLAY_OPCODES
                or lhs not in _REPLAY_OPERANDS
                or rhs not in _REPLAY_OPERANDS
            ):
                raise ValueError("Unsupported QPY parameter expression replay entry")
            if lhs == b"c" and left[:8] != left[8:]:
                visit_operand(position + _REPLAY_LEFT)
            if rhs == b"c" and right[:8] != right[8:]:
                visit_operand(position + _REPLAY_RIGHT)
            position = stop

        for _ in range(symbol_count):
            header_end = advance(position, _SYMBOL.size, end)
            symbol, value, value_size = _SYMBOL.unpack_from(data, position)
            position = header_end
            if symbol == b"p":
                header_end = advance(position, _PARAMETER.size, end)
                name_size, _ = _PARAMETER.unpack_from(data, position)
                position = advance(header_end, name_size, end)
            elif symbol == b"v":
                if version >= 18:
                    position = advance(position, _INDEXED_ELEMENT.size, end)
                else:
                    header_end = advance(position, _INLINE_ELEMENT.size, end)
                    name_size, _, _, _ = _INLINE_ELEMENT.unpack_from(data, position)
                    position = advance(header_end, name_size, end)
            elif symbol == b"e":
                position = walk_expression(position, end)
            else:
                raise ValueError("Unknown QPY parameter expression symbol")
            stop = advance(position, value_size, end)
            if value == b"e" and walk_expression(position, stop) != stop:
                raise ValueError("Unexpected data in QPY parameter expression symbol")
            position = stop
        return position

    if walk_expression(0, len(data)) != len(data):
        raise ValueError("Unexpected data after QPY parameter expression")
