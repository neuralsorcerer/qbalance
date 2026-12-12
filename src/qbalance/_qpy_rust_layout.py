# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Normalize the extra register table in a QPY transpilation layout."""

from struct import Struct
from typing import Any

_LAYOUT_HEADER = Struct("!BiiiIi")
_LEGACY_REGISTER = Struct("!cBIHB")
_REGISTER_V18 = Struct("!cBIHBB")
_SIGNED_INDEX = Struct("!i")
_NO_LAYOUT = _LAYOUT_HEADER.pack(0, -1, -1, -1, 0, 0)


def _unpack_at(structure: Struct, data: bytes, offset: int) -> tuple[Any, ...]:
    if offset + structure.size > len(data):
        raise ValueError("Truncated QPY layout")
    return structure.unpack_from(data, offset)


def _layout_parts(
    data: bytes, version: int, offset: int
) -> tuple[int, int, dict[bytes, bytes]]:
    if not 13 <= version <= 18:
        raise ValueError(f"Unsupported QPY layout version {version}")
    exists, initial, input_mapping, final, extras, input_qubits = _unpack_at(
        _LAYOUT_HEADER, data, offset
    )
    start = offset
    offset += _LAYOUT_HEADER.size
    if data[start:offset] == _NO_LAYOUT:
        return offset, offset, {}
    if exists != 1 or min(initial, input_mapping, final, input_qubits) < -1:
        raise ValueError("Invalid QPY layout header")

    records: dict[bytes, bytes] = {}
    register = _LEGACY_REGISTER if version < 18 else _REGISTER_V18
    for _ in range(extras):
        kind, standalone, size, name_size, in_circuit, *options = _unpack_at(
            register, data, offset
        )
        if kind not in (b"q", b"a") or standalone > 1 or in_circuit > 1:
            raise ValueError("Invalid extra QPY layout register")
        name_start = offset + register.size
        name_end = name_start + name_size
        if version < 18:
            end = name_end + 8 * size
        else:
            (attachment,) = options
            if attachment not in (0, 1):
                raise ValueError("Invalid QPY layout register attachment")
            end = name_end + 4 * (1 if attachment else size)
        if end > len(data):
            raise ValueError("Truncated extra QPY layout register")
        name = data[name_start:name_end]
        name.decode("utf-8")
        if name in records:
            # Layout references use names. A later record would override an
            # earlier one with that name, making their order significant.
            raise ValueError("Duplicate extra QPY layout register name")
        records[name] = data[offset:end]
        offset = end
    registers_end = offset

    for _ in range(max(0, initial)):
        (index,) = _unpack_at(_SIGNED_INDEX, data, offset)
        offset += _SIGNED_INDEX.size
        if index < -1:
            raise ValueError("Invalid QPY layout qubit index")
        if index == -1 and version == 18:
            continue
        (name_size,) = _unpack_at(_SIGNED_INDEX, data, offset)
        offset += _SIGNED_INDEX.size
        if index == -1:
            if name_size != -1:
                raise ValueError("Invalid anonymous QPY layout qubit")
            continue
        if name_size < 0 or offset + name_size > len(data):
            raise ValueError("Invalid QPY layout register name length")
        data[offset : offset + name_size].decode("utf-8")
        offset += name_size
    end = offset + 4 * (max(0, input_mapping) + max(0, final))
    if end > len(data):
        raise ValueError("Invalid QPY layout length")
    return end, registers_end, records


def layout_end(data: bytes, version: int, offset: int) -> int:
    """Locate the end of a complete layout record embedded in a QPY stream."""
    return _layout_parts(data, version, offset)[0]


def normalize_layout(data: bytes, version: int) -> bytes:
    """Sort complete extra register records without changing any layout references."""
    end, registers_end, records = _layout_parts(data, version, 0)
    if end != len(data):
        raise ValueError("Invalid QPY layout length")
    sorted_records = b"".join(records[name] for name in sorted(records))
    return data[: _LAYOUT_HEADER.size] + sorted_records + data[registers_end:]
