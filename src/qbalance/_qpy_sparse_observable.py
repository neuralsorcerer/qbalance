# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Exact transport for sparse observable Pauli evolution operators."""

from __future__ import annotations

from collections.abc import Sequence
from struct import Struct
from typing import Any

import numpy as np

_INVALID = "Invalid QBalance QPY sparse evolution record"
_SPARSE_FIELDS = Struct("!IQQQQ")
_WIDTHS = (8, 2, 4, 8)
_DTYPES = (np.complex128, np.uint16, np.uint32, np.uint64)


def needs_sparse_evolution_transport(operation: Any) -> bool:
    from qiskit import qpy
    from qiskit.quantum_info import SparseObservable

    if qpy.QPY_VERSION >= 17:
        return False
    operators = operation.operator
    if not isinstance(operators, list):
        return isinstance(operators, SparseObservable)
    return any(isinstance(operator, SparseObservable) for operator in operators)


def encode_sparse_evolution(operation: Any, record: dict[str, Any]) -> list[Any]:
    from qiskit.quantum_info import SparseObservable
    from qiskit.synthesis import evolution

    synthesis = type(operation.synthesis)
    if getattr(evolution, synthesis.__name__, None) is not synthesis:
        raise ValueError("QPY sparse evolution requires a Qiskit synthesis strategy")
    record.update(synthesis=synthesis.__name__, settings=operation.synthesis.settings)

    params = [operation.time]
    operators = operation.operator
    grouped = isinstance(operators, list)
    encoded_operators = []
    for operator in operators if grouped else [operators]:
        if isinstance(operator, SparseObservable):
            encoded_operators.append({"observable_qubits": operator.num_qubits})
            parts = (
                operator.coeffs,
                operator.bit_terms,
                operator.indices,
                operator.boundaries,
            )
            params.extend(
                np.array(part, dtype=dtype)
                for part, dtype in zip(parts, _DTYPES, strict=True)
            )
        else:
            encoded_operators.append({})
            params.append(operator.to_list(array=True))
    record.update(grouped=grouped, operators=encoded_operators)
    return params


def decode_sparse_evolution(
    constructor: type[Any], params: Sequence[Any], record: dict[str, Any]
) -> Any:
    from qiskit.quantum_info import SparseObservable, SparsePauliOp
    from qiskit.synthesis import evolution

    synthesis_name = record.get("synthesis")
    synthesis = (
        getattr(evolution, synthesis_name, None)
        if isinstance(synthesis_name, str)
        else None
    )
    settings, grouped, operators = (
        record.get("settings"),
        record.get("grouped"),
        record.get("operators"),
    )
    if (
        not params
        or not isinstance(synthesis, type)
        or not issubclass(synthesis, evolution.EvolutionSynthesis)
        or not isinstance(settings, dict)
        or type(grouped) is not bool
        or not isinstance(operators, list)
        or not operators
        or (not grouped and len(operators) != 1)
    ):
        raise ValueError(_INVALID)
    decoded = []
    index = 1
    for operator in operators:
        if not isinstance(operator, dict):
            raise ValueError(_INVALID)
        if not operator:
            if index >= len(params) or not isinstance(params[index], np.ndarray):
                raise ValueError(_INVALID)
            decoded.append(SparsePauliOp.from_list(params[index]))
            index += 1
            continue

        width = operator.get("observable_qubits")
        parts = params[index : index + 4]
        if (
            type(width) is not int
            or width < 0
            or len(parts) != 4
            or any(
                not isinstance(part, np.ndarray)
                or part.ndim != 1
                or part.dtype != dtype
                for part, dtype in zip(parts, _DTYPES, strict=True)
            )
        ):
            raise ValueError(_INVALID)
        decoded.append(SparseObservable.from_raw_parts(width, *parts))
        index += 4
    if index != len(params):
        raise ValueError(_INVALID)
    return constructor(
        decoded if grouped else decoded[0],
        time=params[0],
        synthesis=synthesis(**settings),
    )


def sparse_observable_lengths(
    fields: tuple[int, int, int, int, int], *, in_bytes: bool
) -> tuple[int, int, int, int, int]:
    """Convert count- and byte-sized headers to the selected v17 form."""
    qubits, coeffs, terms, indices, bounds = fields
    if coeffs % 2 == 0 and terms == indices and bounds == coeffs // 2 + 1:
        counts = (coeffs, terms, indices, bounds)
    elif (
        coeffs % 16 == 0
        and terms % 2 == 0
        and indices == 2 * terms
        and bounds == coeffs // 2 + 8
    ):
        counts = (coeffs // 8, terms // 2, indices // 4, bounds // 8)
    else:
        raise ValueError("Invalid QPY sparse observable field lengths")
    coeffs, terms, indices, bounds = (
        (value * width for value, width in zip(counts, _WIDTHS, strict=True))
        if in_bytes
        else counts
    )
    return qubits, coeffs, terms, indices, bounds
