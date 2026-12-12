# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Normalize unordered sections of QPY v16 through v18 for cache keys."""

from __future__ import annotations

import struct
from collections.abc import Callable
from functools import partial
from typing import Any

from qbalance._qpy_rust_custom import normalize_registry
from qbalance._qpy_rust_layout import normalize_layout
from qbalance._qpy_rust_parameters import normalize_parameter, normalize_vector_table

_FILE = struct.Struct("!6sBBBBQcc")
_CIRCUIT = struct.Struct("!HcHIIQIQI")
_LEGACY_REGISTER = struct.Struct("!cBIHB")
_REGISTER_18 = struct.Struct("!cBIHBB")
_VARIABLE = struct.Struct("!16sBHc")
_ANNOTATION = struct.Struct("!IQ")
_INSTRUCTION = struct.Struct("!HHHIIBHqII")
_TYPED_DATA = struct.Struct("!cQ")
_U32 = struct.Struct("!I")
_U64 = struct.Struct("!Q")
_ParameterNormalizer = Callable[[bytes, bytes], bytes]


class _Cursor:
    def __init__(self, data: bytes):
        self.data = data
        self.offset = 0

    @property
    def remaining(self) -> int:
        return len(self.data) - self.offset

    def take(self, size: int) -> bytes:
        if not 0 <= size <= self.remaining:
            raise ValueError("Truncated or invalid QPY record")
        start = self.offset
        self.offset += size
        return self.data[start : self.offset]

    def unpack(self, fields: struct.Struct) -> tuple[Any, ...]:
        return fields.unpack(self.take(fields.size))


def _skip_registers(cursor: _Cursor, version: int, count: int) -> None:
    # The circuit register table preserves declaration order. Only check its
    # boundaries here. The separate layout register table is name-indexed.
    for _ in range(count):
        if version < 18:
            _, _, size, name_size, _ = cursor.unpack(_LEGACY_REGISTER)
            indices_size = 8 * size
        else:
            _, _, size, name_size, _, attachment = cursor.unpack(_REGISTER_18)
            if attachment not in (0, 1):
                raise ValueError("Unknown QPY register attachment")
            indices_size = 4 * (1 if attachment else size)
        cursor.take(name_size + indices_size)


def _skip_annotations(cursor: _Cursor) -> None:
    (count,) = cursor.unpack(_U32)
    for _ in range(count):
        namespace, size = cursor.unpack(_ANNOTATION)
        cursor.take(namespace + size)


def _typed_value(
    cursor: _Cursor, version: int, remap_parameter: _ParameterNormalizer
) -> bytes:
    tag, size = cursor.unpack(_TYPED_DATA)
    payload = cursor.take(size)
    if tag == b"q":
        payload = _normalize_circuit(payload, version)
    elif tag == b"t" and not (size == 9 and payload[:1] in b"tpnums"):
        # QPY's tuple tag is shared with the fixed-width Duration payload.
        # A tuple has an eight-byte count and at least nine bytes per member.
        sub = _Cursor(payload)
        (count,) = sub.unpack(_U64)
        items = [_typed_value(sub, version, remap_parameter) for _ in range(count)]
        if sub.remaining:
            raise ValueError("Unexpected data at end of QPY tuple")
        payload = _U64.pack(count) + b"".join(items)
    else:
        payload = remap_parameter(tag, payload)
    return _TYPED_DATA.pack(tag, len(payload)) + payload


def _instruction(
    cursor: _Cursor,
    version: int,
    rename: Callable[[bytes], bytes],
    remap_parameter: _ParameterNormalizer,
    *,
    base_gate: bool = False,
) -> bytes:
    header = cursor.unpack(_INSTRUCTION)
    name_size, label_size, params, qubits, clbits, extras, register_size, *_ = header
    raw_name = cursor.take(name_size)
    name = rename(raw_name)
    # Keep the namespace of native instruction names disjoint from the
    # canonical aliases of serialized custom definitions.
    name = (b"\x00" if name == raw_name else b"\x01") + name
    label = cursor.take(label_size)
    condition_key = extras & 0x03
    if extras & ~0x83 or condition_key == 3:
        raise ValueError("Unknown QPY instruction extras")
    if condition_key == 2:
        if register_size:
            raise ValueError("Unexpected register size on a QPY expression")
        condition = _typed_value(cursor, version, remap_parameter)
    else:
        if not condition_key and register_size:
            raise ValueError("Unexpected register size on an unconditional instruction")
        condition = cursor.take(register_size)
    operands = b"" if base_gate else cursor.take(5 * (qubits + clbits))
    values = [_typed_value(cursor, version, remap_parameter) for _ in range(params)]
    start = cursor.offset
    if extras & 0x80:
        (count,) = cursor.unpack(_U32)
        for _ in range(count):
            _, size = cursor.unpack(_ANNOTATION)
            cursor.take(size)
    annotations = cursor.data[start : cursor.offset]
    return b"".join(
        (
            _INSTRUCTION.pack(len(name), *header[1:]),
            name,
            label,
            condition,
            operands,
            *values,
            annotations,
        )
    )


def _normalize_instruction(
    data: bytes,
    version: int,
    rename: Callable[[bytes], bytes],
    *,
    base_gate: bool,
    remap_parameter: _ParameterNormalizer,
) -> bytes:
    cursor = _Cursor(data)
    output = _instruction(cursor, version, rename, remap_parameter, base_gate=base_gate)
    if cursor.remaining:
        raise ValueError("Unexpected data at end of QPY base gate")
    return output


def _normalize_circuit(data: bytes, version: int) -> bytes:
    cursor = _Cursor(data)
    (
        name_size,
        phase_tag,
        phase_size,
        _,
        _,
        metadata_size,
        regs,
        operations,
        variables,
    ) = cursor.unpack(_CIRCUIT)
    phase_start = cursor.offset + name_size
    phase_end = phase_start + phase_size
    cursor.take(name_size + phase_size + metadata_size)
    _skip_registers(cursor, version, regs)
    for _ in range(variables):
        _, _, name_size, kind = cursor.unpack(_VARIABLE)
        if kind not in b"bufd":
            raise ValueError("Unknown QPY variable type")
        cursor.take(name_size + (4 if kind == b"u" else 0))
    _skip_annotations(cursor)
    table_start = cursor.offset
    table, vectors = normalize_vector_table(cursor) if version == 18 else (b"", None)
    remap_parameter = partial(normalize_parameter, vectors=vectors)
    phase = remap_parameter(phase_tag, data[phase_start:phase_end])
    if len(phase) != phase_size:
        raise ValueError("Unexpected change to QPY global-phase length")
    prefix = data[:phase_start] + phase + data[phase_end:table_start] + table

    registry, rename = normalize_registry(
        cursor,
        version,
        _normalize_circuit,
        partial(_normalize_instruction, remap_parameter=remap_parameter),
        normalize_parameter=remap_parameter,
    )
    instructions = [
        _instruction(cursor, version, rename, remap_parameter)
        for _ in range(operations)
    ]
    calibrations = cursor.take(2) if version < 18 else b""
    if calibrations and calibrations != b"\x00\x00":
        raise ValueError("Unknown QPY calibration data")
    layout = normalize_layout(cursor.take(cursor.remaining), version)
    return b"".join((prefix, registry, *instructions, calibrations, layout))


def normalize_qpy_fingerprint(data: bytes) -> bytes:
    """Normalize supported QPY records or retain the original fingerprint bytes."""
    try:
        cursor = _Cursor(data)
        magic, version, _, _, _, count, _, kind = cursor.unpack(_FILE)
        if (
            magic != b"QISKIT"
            or version not in (16, 17, 18)
            or kind != b"q"
            or not count
        ):
            return data
        offsets = [cursor.unpack(_U64)[0] for _ in range(count)]
        if offsets[0] != cursor.offset or offsets[-1] >= len(data):
            return data
        ends = [*offsets[1:], len(data)]
        if any(start >= end for start, end in zip(offsets, ends, strict=True)):
            return data
        programs = [
            _normalize_circuit(data[start:end], version)
            for start, end in zip(offsets, ends, strict=True)
        ]
        # Canonical aliases are internal to the fingerprint. Separate this
        # domain from ordinary QPY and frame each normalized program by size.
        output = [b"qbalance:qpy-fingerprint:v2\x00", data[: _FILE.size]]
        for program in programs:
            output.extend((_U64.pack(len(program)), program))
        return b"".join(output)
    except (OverflowError, RecursionError, ValueError, struct.error):
        # Unknown layouts may miss the cache but never omit circuit bytes.
        return data
