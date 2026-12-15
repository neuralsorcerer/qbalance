# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Canonical custom-operation registries for QPY fingerprints."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from struct import Struct
from typing import Any, Protocol

from qbalance._qpy_sparse_observable import (
    _SPARSE_FIELDS,
    sparse_observable_lengths,
)

_COUNT = Struct("!Q")
_RECORD = Struct("!HcIIBQIIQ")
_PAULI_EVOLUTION = Struct("!QBcQQ")
_GENERATED_SUFFIX = re.compile(
    rb"(?:0|[1-9][0-9]*|[0-9a-f]{32}|[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})"
)
_CANONICAL_SUFFIX = b"qbalance"
_CUSTOM_TYPES = (b"i", b"g", b"c", b"a", b"p")


class _Cursor(Protocol):
    @property
    def remaining(self) -> int: ...

    def unpack(self, layout: Struct, /) -> tuple[Any, ...]: ...

    def take(self, size: int, /) -> bytes: ...


class _NormalizeInstruction(Protocol):
    def __call__(
        self,
        data: bytes,
        version: int,
        rename: Callable[[bytes], bytes],
        /,
        *,
        base_gate: bool,
    ) -> bytes: ...


@dataclass(frozen=True)
class _Record:
    name: bytes
    kind: bytes
    qubits: int
    clbits: int
    definition: bytes | None
    control_qubits: int
    control_state: int
    base_instruction: bytes

    def pack(self, name: bytes, base_instruction: bytes) -> bytes:
        if len(name) > 0xFFFF:
            raise ValueError(
                "QPY custom operation name exceeds the documented field size"
            )
        definition = self.definition or b""
        return (
            _RECORD.pack(
                len(name),
                self.kind,
                self.qubits,
                self.clbits,
                self.definition is not None,
                len(definition),
                self.control_qubits,
                self.control_state,
                len(base_instruction),
            )
            + name
            + definition
            + base_instruction
        )


def pauli_time_field(data: bytes, version: int) -> tuple[bytes, int, int]:
    """Return the binary type tag and bounds of a Pauli evolution time."""
    if len(data) < _PAULI_EVOLUTION.size:
        raise ValueError("Truncated QPY Pauli evolution definition")
    count, standalone, time_tag, time_size, synthesis_size = (
        _PAULI_EVOLUTION.unpack_from(data)
    )
    # The operator encodings are independent of the parent parameter table.
    # The two tail sizes identify the only typed value that needs rewriting.
    synthesis_start = len(data) - synthesis_size
    time_start = synthesis_start - time_size
    operators_start = _PAULI_EVOLUTION.size
    minimum_operator_size = _COUNT.size + (version >= 17)
    if (
        not count
        or standalone not in (0, 1)
        or (standalone and count != 1)
        or time_tag not in b"bifcpev"
        or not time_size
        or not synthesis_size
        or time_start - operators_start < count * minimum_operator_size
    ):
        raise ValueError("Invalid QPY Pauli evolution definition")

    return time_tag, time_start, synthesis_start


def _normalize_pauli_time(
    data: bytes, version: int, normalize_parameter: Callable[[bytes, bytes], bytes]
) -> bytes:
    time_tag, time_start, synthesis_start = pauli_time_field(data, version)
    count, standalone, _, _, synthesis_size = _PAULI_EVOLUTION.unpack_from(data)
    time = normalize_parameter(time_tag, data[time_start:synthesis_start])
    header = _PAULI_EVOLUTION.pack(
        count, standalone, time_tag, len(time), synthesis_size
    )
    return (
        header
        + data[_PAULI_EVOLUTION.size : time_start]
        + time
        + data[synthesis_start:]
    )


def sparse_evolution_header_patches(
    data: bytes, operator_end: int, *, in_bytes: bool
) -> list[tuple[int, bytes]]:
    """Find same-size header replacements in a v17 Pauli evolution payload."""
    count, _, _, _, _ = _PAULI_EVOLUTION.unpack_from(data)
    offset = _PAULI_EVOLUTION.size
    patches: list[tuple[int, bytes]] = []
    for _ in range(count):
        if offset >= operator_end:
            raise ValueError("Truncated QPY Pauli evolution operators")
        kind = data[offset]
        offset += 1
        if kind == 0:
            (size,) = _COUNT.unpack_from(data, offset)
            offset += _COUNT.size + size
        elif kind == 1:
            fields = _SPARSE_FIELDS.unpack_from(data, offset)
            fields_in_bytes = sparse_observable_lengths(fields, in_bytes=True)
            normalized = (
                fields_in_bytes
                if in_bytes
                else sparse_observable_lengths(fields, in_bytes=False)
            )
            if fields != normalized:
                patches.append((offset, _SPARSE_FIELDS.pack(*normalized)))
            offset += _SPARSE_FIELDS.size + sum(fields_in_bytes[1:])
        else:
            raise ValueError("Unknown QPY Pauli evolution operator")
    if offset != operator_end:
        raise ValueError("Invalid QPY Pauli evolution operator lengths")
    return patches


def normalize_registry(
    cursor: _Cursor,
    version: int,
    normalize_circuit: Callable[[bytes, int], bytes],
    normalize_instruction: _NormalizeInstruction,
    normalize_parameter: Callable[[bytes, bytes], bytes] | None = None,
) -> tuple[bytes, Callable[[bytes], bytes]]:
    """Canonicalize named QPY records and return a lookup for exact references.

    Each circuit has its own registry. Definition circuits have independent
    registries, but a wrapped base gate can reference another record in this
    registry. Rust may assign that base gate an ID while iterating its hash map,
    so sorting raw names alone leaves the result dependent on that iteration.
    """
    if version not in (16, 17, 18):
        raise ValueError("unsupported QPY custom operation registry version")
    (count,) = cursor.unpack(_COUNT)
    if count > cursor.remaining // _RECORD.size:
        raise ValueError("truncated QPY custom operation registry")

    records: dict[bytes, _Record] = {}
    for _ in range(count):
        (
            name_size,
            kind,
            qubits,
            clbits,
            has_definition,
            size,
            controls,
            state,
            base_size,
        ) = cursor.unpack(_RECORD)
        raw_name = cursor.take(name_size)
        raw_name.decode("utf-8")
        name, separator, suffix = raw_name.rpartition(b"_")
        if (
            not separator
            or not _GENERATED_SUFFIX.fullmatch(suffix)
            or raw_name in records
        ):
            raise ValueError("invalid or duplicate QPY custom operation name")
        if kind not in _CUSTOM_TYPES or has_definition != bool(size):
            raise ValueError("unsupported QPY custom operation definition")
        if bool(base_size) != (kind in (b"c", b"a")):
            raise ValueError("invalid QPY custom operation base instruction")
        if (kind == b"a" and has_definition) or (kind == b"p" and not has_definition):
            raise ValueError("invalid QPY annotated or Pauli evolution definition")

        definition = cursor.take(size) if has_definition else None
        if definition is not None:
            if kind != b"p":
                definition = normalize_circuit(definition, version)
            elif normalize_parameter is not None:
                definition = _normalize_pauli_time(
                    definition, version, normalize_parameter
                )
        records[raw_name] = _Record(
            name,
            kind,
            qubits,
            clbits,
            definition,
            controls,
            state,
            cursor.take(base_size),
        )

    resolved: dict[bytes, bytes] = {}
    visiting: set[bytes] = set()
    groups: dict[bytes, tuple[_Record, bytes, int]] = {}

    def rename(raw_name: bytes) -> bytes:
        if raw_name in resolved:
            return resolved[raw_name]
        if raw_name not in records:
            _, separator, suffix = raw_name.rpartition(b"_")
            if raw_name in (
                b"Gate",
                b"Instruction",
                b"ControlledGate",
                b"AnnotatedOperation",
            ) or (
                separator
                and (
                    _GENERATED_SUFFIX.fullmatch(suffix)
                    or suffix.startswith(_CANONICAL_SUFFIX)
                )
            ):
                raise ValueError("dangling QPY custom operation reference")
            return raw_name
        if raw_name in visiting:
            raise ValueError("cyclic QPY custom operation reference")

        visiting.add(raw_name)
        record = records[raw_name]
        base = record.base_instruction
        if base:
            base = normalize_instruction(base, version, rename, base_gate=True)
        identity = sha256(record.pack(record.name, base)).hexdigest().encode("ascii")
        key = record.name + b"_" + _CANONICAL_SUFFIX + identity
        if key in groups:
            prior, prior_base, copies = groups[key]
            if prior.pack(prior.name, prior_base) != record.pack(record.name, base):
                raise ValueError("ambiguous QPY custom operation identity")
            groups[key] = (prior, prior_base, copies + 1)
        else:
            groups[key] = (record, base, 1)
        resolved[raw_name] = key
        visiting.remove(raw_name)
        return key

    for raw_name in records:
        rename(raw_name)

    entries: dict[bytes, bytes] = {}
    for key, (record, base, copies) in groups.items():
        entries[key] = record.pack(key, base)
        # Equivalent registrations share a canonical reference. Keep the extra
        # rows with distinct, unused aliases to preserve the registry size.
        for copy in range(1, copies):
            alias = key + b"d" + str(copy).encode("ascii")
            entries[alias] = record.pack(alias, base)
    return (
        _COUNT.pack(count) + b"".join(entries[key] for key in sorted(entries)),
        rename,
    )
