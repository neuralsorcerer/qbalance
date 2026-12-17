# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""QPY compatibility for Pauli evolution gates."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import cache
from struct import Struct
from typing import Any

import numpy as np

_INVALID = "Invalid QBalance QPY Pauli evolution record"
_SPARSE_FIELDS = Struct("!IQQQQ")
_WIDTHS = (8, 2, 4, 8)
_DTYPES = (np.complex128, np.uint16, np.uint32, np.uint64)
_BIT_GENERATORS = {
    kind.__name__: kind
    for kind in (
        np.random.MT19937,
        np.random.PCG64,
        np.random.PCG64DXSM,
        np.random.Philox,
        np.random.SFC64,
    )
}
DriftGenerators = dict[int, tuple[dict[str, Any], np.random.Generator]]


@cache
def _lie_trotter_writer_type() -> type[Any]:
    from qiskit.synthesis.evolution import LieTrotter as QiskitLieTrotter

    # QPY records the class name and settings, then instantiates the named
    # Qiskit class. Include the option missing from the native settings.
    class LieTrotter(QiskitLieTrotter):
        @property
        def settings(self) -> dict[str, Any]:
            return {**super().settings, "preserve_order": self.preserve_order}

    return LieTrotter


@cache
def _matrix_exponential_writer_type() -> type[Any]:
    from qiskit.synthesis.evolution import MatrixExponential as QiskitMatrixExponential

    # QPY looks up the original class by name on read. The stateless class
    # has no settings, but inherits a property that raises NotImplementedError.
    class MatrixExponential(QiskitMatrixExponential):
        @property
        def settings(self) -> dict[str, Any]:
            return {}

    return MatrixExponential


def _has_no_matrix_exponential_settings(kind: type[Any]) -> bool:
    from qiskit.synthesis.evolution import EvolutionSynthesis, MatrixExponential

    return kind is MatrixExponential and kind.settings is EvolutionSynthesis.settings


def pauli_evolution_for_native_qpy(operation: Any) -> Any:
    from qiskit.synthesis.evolution import LieTrotter

    synthesis = operation.synthesis
    if _has_no_matrix_exponential_settings(type(synthesis)):
        operation = operation.copy()
        operation.synthesis = _matrix_exponential_writer_type()()
        return operation
    if type(synthesis) is not LieTrotter or synthesis.preserve_order:
        return operation
    settings = synthesis.settings
    if settings.get("preserve_order") is False:
        return operation
    operation = operation.copy()
    operation.synthesis = _lie_trotter_writer_type()(
        **{**settings, "preserve_order": False}
    )
    return operation


def needs_pauli_evolution_transport(operation: Any) -> bool:
    from qiskit import qpy
    from qiskit.quantum_info import SparseObservable
    from qiskit.synthesis.evolution import QDrift

    # Native QPY records the Hamiltonian and synthesis settings but drops
    # any decomposition already assigned to the gate.
    if operation._definition is not None or type(operation.synthesis) is QDrift:
        return True
    if qpy.QPY_VERSION >= 17:
        return False
    operators = operation.operator
    if not isinstance(operators, list):
        return isinstance(operators, SparseObservable)
    return any(isinstance(operator, SparseObservable) for operator in operators)


def _json_rng_state(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _json_rng_state(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.integer):
        return int(value)
    return value


def _restore_drift_generator(
    record: dict[str, Any], generators: DriftGenerators
) -> np.random.Generator:
    index = record.get("rng_id")
    state = record.get("rng_state")
    if type(index) is not int or index < 0 or not isinstance(state, dict):
        raise ValueError(_INVALID)
    if index in generators:
        saved_state, generator = generators[index]
        if state != saved_state:
            raise ValueError(_INVALID)
        return generator

    name = state.get("bit_generator")
    kind = _BIT_GENERATORS.get(name) if isinstance(name, str) else None
    if kind is None:
        raise ValueError(_INVALID)
    bit_generator = kind(0)
    try:
        bit_generator.state = state
    except (OverflowError, KeyError, TypeError, ValueError) as error:
        raise ValueError(_INVALID) from error
    generator = np.random.Generator(bit_generator)
    generators[index] = state, generator
    return generator


def encode_pauli_evolution(
    operation: Any, record: dict[str, Any], register_rng: Callable[[Any], int]
) -> list[Any]:
    from qiskit.quantum_info import SparseObservable
    from qiskit.synthesis import evolution

    strategy = operation.synthesis
    synthesis = type(strategy)
    if getattr(evolution, synthesis.__name__, None) is not synthesis:
        raise ValueError("QPY Pauli evolution requires a Qiskit synthesis strategy")
    settings = (
        {}
        if _has_no_matrix_exponential_settings(synthesis)
        else dict(strategy.settings)
    )
    if synthesis is evolution.LieTrotter and not strategy.preserve_order:
        settings["preserve_order"] = False
    if synthesis is evolution.QDrift:
        # ProductFormula includes a generic order argument that QDrift's
        # constructor does not accept. Save the live generator state too.
        settings.pop("order", None)
        bit_generator = strategy.rng.bit_generator
        kind = type(bit_generator)
        if kind is not _BIT_GENERATORS.get(kind.__name__):
            raise ValueError("QPY QDrift transport requires a NumPy bit generator")
        record.update(
            rng_id=register_rng(bit_generator),
            rng_state=_json_rng_state(bit_generator.state),
        )
    record.update(synthesis=synthesis.__name__, settings=settings)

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


def _synthesize_sparse_observable_matrix(evolution: Any) -> Any:
    from qiskit.quantum_info import SparseObservable, SparsePauliOp
    from qiskit.synthesis.evolution import MatrixExponential

    def convert(operator: Any) -> Any:
        if isinstance(operator, SparseObservable):
            return SparsePauliOp.from_sparse_observable(operator)
        return operator

    # Convert only a temporary gate, so the loaded gate retains the original
    # observable and grouping for future bindings and exports.
    operators = evolution.operator
    converted = evolution.copy()
    converted.operator = (
        [convert(operator) for operator in operators]
        if isinstance(operators, list)
        else convert(operators)
    )
    return MatrixExponential().synthesize(converted)


def decode_pauli_evolution(
    constructor: type[Any],
    params: Sequence[Any],
    record: dict[str, Any],
    generators: DriftGenerators,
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
    if synthesis is evolution.QDrift:
        settings = dict(settings)
        settings.pop("order", None)
        if "rng_id" in record or "rng_state" in record:
            settings["seed"] = _restore_drift_generator(record, generators)
    strategy = synthesis(**settings)
    if (
        synthesis is evolution.MatrixExponential
        and not hasattr(SparseObservable, "to_matrix")
        and any(isinstance(operator, SparseObservable) for operator in decoded)
    ):
        # Keep the exact built-in strategy type and its ability to travel to
        # transpiler workers. This instance alone needs the legacy conversion.
        strategy.synthesize = _synthesize_sparse_observable_matrix
    return constructor(
        decoded if grouped else decoded[0],
        time=params[0],
        synthesis=strategy,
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
