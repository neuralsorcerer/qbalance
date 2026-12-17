# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import inspect
import re
import warnings
from collections.abc import Callable, Iterable, Mapping
from functools import reduce
from numbers import Integral
from typing import Any, Dict, Optional, Self

import numpy as np
from qiskit.circuit import ControlFlowOp, ForLoopOp, Parameter

from qbalance._warnings import warning_filter_lock
from qbalance.errors import OptionalDependencyError
from qbalance.logging import get_logger
from qbalance.utils import (
    _classical_operands,
    _classical_store_operation,
    _contains_measurement,
    _is_inactive_control_flow,
    _loop_jump_kind,
    _lower_literal_clbit_indices,
    _reachable_measurement_blocks,
    _readout_blocks,
    _replace_control_flow_blocks,
    _static_indexed_clbit,
    _statically_reachable_blocks,
    executable_instruction_parts,
    validate_integral,
)

log = get_logger(__name__)

_AER_RUNNERS = {
    ("qiskit_aer.backends.aerbackend", "AerBackend"),
    ("qiskit.providers.fake_provider.generic_backend_v2", "GenericBackendV2"),
    ("qiskit_ibm_runtime.fake_provider.fake_backend", "FakeBackendV2"),
}
_AER_TRUNCATION_ERRORS = (
    "ERROR: Failed to load circuits: _Map_base::at",
    "ERROR: Failed to load circuits: unordered_map::at",
    "ERROR: Failed to load circuits: unordered_map::at: key not found",
    "ERROR: Failed to load circuits: invalid unordered_map<K, T> key",
)
_COUNT_DIGITS = re.compile(r"[01]+|0[bB][01]+|0[xX][0-9a-fA-F]+")
# The odd 64-bit golden-ratio increment spaces nearby stream indices far
# apart while visiting every seed in Aer's signed 64-bit interval.
_SIMULATOR_SEED_STRIDE = 0x9E3779B97F4A7C15


class _AerLoopIndex(int):
    """Expose an ordinal to Aer's jump labels and the original value to Qiskit."""

    ordinal: int

    def __new__(cls, value: int, ordinal: int) -> Self:
        index = super().__new__(cls, value)
        index.ordinal = ordinal
        return index

    def __format__(self, specification: str) -> str:
        return super().__format__(specification) if specification else str(self.ordinal)

    def __reduce__(self) -> tuple[type[Self], tuple[int, int]]:
        return type(self), (int(self), self.ordinal)


class _AerRepeatedForLoop(ForLoopOp):
    """Keep Aer's submission-only iteration labels across Qiskit circuit copies."""

    # Qiskit's packed ForLoopOp stores bare integer indices. Keep the
    # Python operation so copies also keep the per-iteration labels.
    _control_flow_type = None

    def replace_blocks(self, blocks: Iterable[Any]) -> Self:
        (body,) = blocks
        indices, binder, _ = self.params
        return type(self)(indices, binder, body, label=self.label)


def _offset_simulator_seed(seed: int, offset: int) -> int:
    """Derive a spaced stream seed in Aer's non-negative signed 64-bit range."""
    # Aer can increment the job seed for every shot, so consecutive job
    # seeds can make most of their shots reuse the same random inputs.
    return (seed + offset * _SIMULATOR_SEED_STRIDE) % (1 << 63)


def _ensure_backend(backend: Any) -> Any:
    """Return ``backend`` if it can run circuits, else an Aer simulator of it.

    A backend without ``run`` is wrapped in ``AerSimulator.from_backend``.

    Raises:
        OptionalDependencyError: If wrapping is needed and qiskit-aer is not
            installed.
    """
    if callable(getattr(backend, "run", None)):
        return backend
    try:
        from qiskit_aer import AerSimulator
    except Exception as e:  # pragma: no cover
        raise OptionalDependencyError(
            "Backend has no .run(); install qbalance[aer] to execute with AerSimulator"
        ) from e
    from qbalance.backends.aer import _aer_from_backend

    return _aer_from_backend(backend, AerSimulator)


def _is_stock_aer_simulator(backend: Any, *, include_qasm: bool = False) -> bool:
    classes = {(cls.__module__, cls.__name__) for cls in type(backend).__mro__}
    stock: type[Any]
    if ("qiskit_aer.backends.aer_simulator", "AerSimulator") in classes:
        from qiskit_aer import AerSimulator

        stock = AerSimulator
    elif (
        include_qasm
        and ("qiskit_aer.backends.qasm_simulator", "QasmSimulator") in classes
    ):
        from qiskit_aer.backends.qasm_simulator import QasmSimulator

        if type(backend) is not QasmSimulator:
            return False
        stock = QasmSimulator
    else:
        return False
    return (
        isinstance(backend, stock)
        and getattr(backend.run, "__func__", None) is stock.run
        and getattr(backend._compile, "__func__", None) is stock._compile
    )


def _prepare_aer_pulse_aliases(backend: Any, circuits: Iterable[Any]) -> list[Any]:
    """Expose verified pulse aliases and preserve open-control noise in Aer."""
    prepared = list(circuits)
    if not _is_stock_aer_simulator(backend):
        return prepared

    from qiskit import QuantumCircuit
    from qiskit.circuit import CircuitInstruction, ControlledGate
    from qiskit.circuit.library import (
        CXGate,
        CYGate,
        CZGate,
        UnitaryGate,
        XGate,
        YGate,
        ZGate,
    )
    from qiskit.exceptions import QiskitError
    from qiskit.quantum_info import Operator
    from qiskit_aer.backends.backend_utils import BASIS_GATES

    from qbalance.transpile._target_operations import target_alias_source
    from qbalance.transpile.noise_aware_layout import (
        _gate_registration_supported,
        _registered_gate_names,
    )

    target = backend.target
    aliases = _registered_gate_names(target)
    registered = {
        name: target.operation_from_name(name)
        for intrinsic, names in aliases.items()
        for name in names
        if name != intrinsic
    }
    noise_model = getattr(backend.options, "noise_model", None)
    noise_instructions = set(getattr(noise_model, "noise_instructions", ()))
    if not registered and not noise_instructions:
        return prepared
    method_basis = set(BASIS_GATES[backend.options.method])
    native_basis = method_basis.intersection(backend.configuration().basis_gates)
    ideal_label = "qbalance_ideal_correction"
    while ideal_label in noise_instructions:
        ideal_label += "_"
    pauli_corrections = {
        CXGate: XGate(label=ideal_label),
        CYGate: YGate(label=ideal_label),
        CZGate: ZGate(label=ideal_label),
    }

    def has_open_control(operation: Any) -> bool:
        return (
            isinstance(operation, ControlledGate)
            and operation.ctrl_state.bit_count() != operation.num_ctrl_qubits
        )

    def rewrite(block: QuantumCircuit, physical: tuple[int, ...]) -> QuantumCircuit:
        replacements: dict[int, tuple[CircuitInstruction, ...]] = {}
        for index, entry in enumerate(block.data):
            operation = entry.operation
            control_flow = isinstance(operation, ControlFlowOp)
            native_open_control = has_open_control(operation) and (
                (operation.label or operation.name) in noise_instructions
                or (
                    operation.name in target.operation_names
                    and (
                        "x" in noise_instructions
                        or operation.name.partition("_o")[0] in noise_instructions
                    )
                )
            )
            if (
                not control_flow
                and not native_open_control
                and operation.name not in registered
            ):
                continue
            qubits = tuple(physical[block.find_bit(bit).index] for bit in entry.qubits)
            if control_flow:
                children = tuple(rewrite(child, qubits) for child in operation.blocks)
                if any(
                    new is not old
                    for new, old in zip(children, operation.blocks, strict=True)
                ):
                    replacements[index] = (
                        entry.replace(
                            operation=_replace_control_flow_blocks(operation, children)
                        ),
                    )
                continue

            native = (
                operation
                if native_open_control
                else target_alias_source(
                    operation, operation.name, registered[operation.name]
                )
            )
            if native is None or (
                not native_open_control
                and not _gate_registration_supported(
                    target, operation.name, native, qubits
                )
            ):
                continue
            label = operation.label if operation.label is not None else native.label
            if label is None and operation.name in noise_instructions:
                # Aer dispatches by the intrinsic name and applies
                # any label-specific noise from the submitted gate.
                label = operation.name
            name = (
                native.name.partition("_o")[0]
                if isinstance(native, ControlledGate)
                else native.name
            )
            open_control_noise = has_open_control(native) and (
                (label or name) in noise_instructions or "x" in noise_instructions
            )
            if open_control_noise:
                # Aer wraps its closed operation in X gates on the control.
                # A target Pauli followed by its closed controlled gate moves
                # the intended noise after the complete unitary.
                pulse = pauli_corrections.get(native.base_class)
                if (
                    pulse is not None
                    and pulse.name in native_basis
                    and name in native_basis
                ):
                    replacements[index] = (
                        CircuitInstruction(pulse, (entry.qubits[1],)),
                        entry.replace(operation=native.base_class(label=label)),
                    )
                    continue
            if open_control_noise or name not in native_basis:
                # Some target gates, such as iSWAP, have no Aer opcode. A
                # single unitary keeps their exact action and noise label.
                if "unitary" in method_basis and not native.is_parameterized():
                    try:
                        unitary = UnitaryGate(Operator(native), label=label or name)
                    except (QiskitError, TypeError, ValueError):
                        pass
                    else:
                        replacements[index] = (entry.replace(operation=unitary),)
                        continue
                if open_control_noise:
                    raise ValueError(
                        f"Aer cannot preserve the noise of open-control gate "
                        f"{operation.name!r} with its current method and basis."
                    )
                continue
            elif label != native.label:
                native = native.to_mutable()
                native.label = label
            replacements[index] = (entry.replace(operation=native),)
        if not replacements:
            return block
        # Rebuild the instruction data so Qiskit can register replacement
        # control-flow blocks without invalidating references to the originals.
        lowered = block.copy_empty_like()
        lowered.data = [
            replacement
            for index, entry in enumerate(block.data)
            for replacement in replacements.get(index, (entry,))
        ]
        # Appending the same physical instructions resets duration metadata.
        lowered._duration = block._duration
        lowered._unit = block._unit
        return lowered

    return [
        (
            rewrite(circuit, tuple(range(circuit.num_qubits)))
            if isinstance(circuit, QuantumCircuit)
            else circuit
        )
        for circuit in prepared
    ]


def _prepare_aer_classical_circuits(backend: Any, circuits: Iterable[Any]) -> list[Any]:
    """Prepare control-flow circuits for affected versions of Aer."""
    prepared = list(circuits)
    if not any(
        (cls.__module__, cls.__name__) in _AER_RUNNERS for cls in type(backend).__mro__
    ):
        return prepared
    try:
        from qiskit_aer import __version__ as aer_version
    except ImportError:
        return prepared  # Fake backends can use BasicSimulator without Aer.
    release = re.match(r"^(\d+)\.(\d+)\.(\d+)", aer_version)
    if not release or tuple(map(int, release.groups())) > (0, 18, 4):
        return prepared

    for index, circuit in enumerate(prepared):
        has_bool, reads, rewrite = _aer_classical_requirements(circuit)
        if reads:
            raise ValueError(
                f"Aer {aer_version} cannot safely execute reads of standalone "
                "classical variables in conditions or stores."
            )
        if has_bool or rewrite:
            prepared[index] = _copy_aer_classical_circuit(circuit, drop_vars=has_bool)
    return prepared


def _prepare_aer_circuits(backend: Any, circuits: Iterable[Any]) -> list[Any]:
    """Apply the Aer submission adaptations shared by single circuits and batches."""
    prepared = _prepare_aer_classical_circuits(backend, circuits)
    return _prepare_aer_pulse_aliases(backend, prepared)


def _has_symbolic_global_phase(circuit: Any) -> bool:
    return bool(getattr(getattr(circuit, "global_phase", None), "parameters", ()))


def _aer_classical_requirements(
    circuit: Any, clbit_map: Mapping[Any, Any] | None = None
) -> tuple[bool, bool, bool]:
    """Find unsupported declarations, unsafe reads, and instructions to rewrite."""
    nested = clbit_map is not None
    rewrite = nested and _has_symbolic_global_phase(circuit)
    has_vars = getattr(circuit, "num_vars", 0) > 0
    has_control_flow = getattr(circuit, "has_control_flow_op", None)
    if (
        not rewrite
        and not has_vars
        and callable(has_control_flow)
        and not has_control_flow()
    ):
        count_ops = getattr(circuit, "count_ops", None)
        if callable(count_ops):
            names = count_ops()
            if {"store", "aer_store"}.isdisjoint(names) and (
                not nested or "initialize" not in names
            ):
                return False, False, False

    from qiskit.circuit.classical import expr, types
    from qiskit.circuit.controlflow import node_resources

    clbit_map = clbit_map or {}
    remapped = {bit for bit, physical in clbit_map.items() if bit != physical}
    has_bool = has_vars and any(
        isinstance(var.type, types.Bool) for var in circuit.iter_vars()
    )
    for operation, qubits, clbits in executable_instruction_parts(
        getattr(circuit, "data", None) or (), include_loop_jump=True
    ):
        if _loop_jump_kind(operation) is not None:
            # Keep the jump and drop any dead instructions that follow it.
            rewrite = True
            break
        lowered = _lower_aer_out_of_range_condition(operation)
        rewrite = rewrite or lowered is not operation
        operation = lowered
        if _is_inactive_control_flow(operation):
            rewrite = True
            continue
        if remapped and any(
            not remapped.isdisjoint(node_resources(expr.lift(operand)).clbits)
            for operand in _classical_operands(operation, include_write_target=True)
        ):
            # Aer's flattened instructions remap explicit operands, but can
            # keep the original child bits embedded in classical expressions.
            raise ValueError(
                "Aer cannot safely execute classical control-flow operands "
                "whose bits are remapped by an enclosing block."
            )
        if has_vars and any(
            variable.standalone
            for operand in _classical_operands(operation, include_write_target=False)
            for variable in expr.iter_vars(expr.lift(operand))
        ):
            return has_bool, True, rewrite
        blocks, literal_condition = _readout_blocks(operation)
        rewrite = (
            rewrite
            or (literal_condition is not None and len(blocks) < len(operation.blocks))
            or _classical_control_needs_anchor(operation, qubits, blocks)
            or _has_unused_aer_loop_binder(operation)
            or _has_repeated_aer_loop_indices(operation)
            or _is_aer_uint_switch_expression(operation)
            or (nested and _aer_needs_initialize_expansion(operation))
            or _aer_wide_literal_store(operation) is not None
            or _lower_aer_classical_operation(operation) is not operation
        )
        physical_clbits = tuple(clbit_map.get(bit, bit) for bit in clbits)
        for block in blocks:
            block_has_bool, block_reads, block_rewrite = _aer_classical_requirements(
                block, dict(zip(block.clbits, physical_clbits))
            )
            has_bool = has_bool or block_has_bool
            rewrite = rewrite or block_rewrite
            if block_reads:
                return has_bool, True, rewrite
    return has_bool, False, rewrite


def _classical_control_needs_anchor(
    operation: Any, qubits: tuple[Any, ...], blocks: Any
) -> bool:
    """Whether affected Aer versions need a wire to run this control flow."""
    name = getattr(operation, "name", "")
    return (
        not qubits and bool(blocks) and name in {"if_else", "switch_case", "while_loop"}
    )


def _aer_needs_initialize_expansion(operation: Any) -> bool:
    """Match the initializer forms Aer expands before native assembly."""
    from qiskit.circuit.library import Initialize

    return isinstance(operation, Initialize) and (
        len(operation.params) == 1 or not isinstance(operation.params[0], complex)
    )


def _aer_wide_literal_store(operation: Any) -> tuple[Any, int] | None:
    """Find register stores whose literals exceed Aer's native uint64 range."""
    from qiskit.circuit import ClassicalRegister, Store
    from qiskit.circuit.classical import expr, types

    if type(operation) is Store:
        target, value = operation.lvalue, operation.rvalue
        if (
            isinstance(target, expr.Var)
            and isinstance(target.var, ClassicalRegister)
            and isinstance(value, expr.Value)
            and isinstance(value.type, types.Uint)
            and isinstance(value.value, int)
            and value.value >= 0
            and 64 < value.value.bit_length() <= min(value.type.width, len(target.var))
        ):
            return target.var, value.value
    return None


def _lower_aer_out_of_range_condition(operation: Any) -> Any:
    """Prevent Aer from masking impossible legacy register comparisons."""
    condition = getattr(operation, "condition", None)
    if not isinstance(condition, tuple):
        return operation

    from qiskit.circuit import ClassicalRegister, IfElseOp, WhileLoopOp
    from qiskit.circuit.classical import expr

    if not isinstance(operation, (IfElseOp, WhileLoopOp)):
        return operation
    register, expected = condition
    if (
        isinstance(register, ClassicalRegister)
        and isinstance(expected, Integral)
        and (expected < 0 or int(expected).bit_length() > len(register))
    ):
        # A classical register is unsigned. Its value cannot equal this
        # literal, even if the low bits match Aer's masked operand.
        if isinstance(operation, IfElseOp):
            return IfElseOp(expr.lift(False), *operation.blocks, label=operation.label)
        return WhileLoopOp(expr.lift(False), operation.blocks[0], label=operation.label)
    return operation


def _reduce_aer_comparison_tree(
    terms: list[Any], combine: Callable[[Any, Any], Any]
) -> Any:
    """Keep comparisons shallow because Aer visits their expressions recursively."""
    while len(terms) > 1:
        tail = terms[-1:] if len(terms) % 2 else []
        terms = [
            combine(left, right) for left, right in zip(terms[::2], terms[1::2])
        ] + tail
    return terms[0]


def _lower_aer_wide_register_comparison(expression: Any) -> Any:
    """Compare large registers without routing their bits through Aer Uint values."""
    from qiskit.circuit import ClassicalRegister
    from qiskit.circuit.classical import expr, types

    op = expression.op
    reverse_ordering = {
        expr.Binary.Op.LESS: expr.Binary.Op.GREATER,
        expr.Binary.Op.LESS_EQUAL: expr.Binary.Op.GREATER_EQUAL,
        expr.Binary.Op.GREATER: expr.Binary.Op.LESS,
        expr.Binary.Op.GREATER_EQUAL: expr.Binary.Op.LESS_EQUAL,
    }
    if (
        op not in (expr.Binary.Op.EQUAL, expr.Binary.Op.NOT_EQUAL)
        and op not in reverse_ordering
    ):
        return expression
    register, literal = expression.left, expression.right
    if isinstance(register, expr.Value):
        register, literal = literal, register
        op = reverse_ordering.get(op, op)
    if not (
        isinstance(register, expr.Var)
        and isinstance(register.var, ClassicalRegister)
        and len(register.var) > 64
        and isinstance(literal, expr.Value)
        and isinstance(literal.type, types.Uint)
        and literal.type == register.type
        and isinstance(literal.value, int)
        and literal.value >= 0
        and literal.value.bit_length() <= len(register.var)
    ):
        return expression

    bits = register.var
    negate = op in (
        expr.Binary.Op.NOT_EQUAL,
        expr.Binary.Op.GREATER,
        expr.Binary.Op.GREATER_EQUAL,
    )
    boundary = literal.value + (
        op in (expr.Binary.Op.LESS_EQUAL, expr.Binary.Op.GREATER)
    )
    if boundary.bit_length() > len(bits):
        return expr.lift(not negate)
    digits = f"{boundary:0{len(bits)}b}"[::-1]
    matches = [
        expr.lift(bit) if digit == "1" else expr.logic_not(bit)
        for bit, digit in zip(bits, digits, strict=True)
    ]
    if op in reverse_ordering:
        # In an ordered comparison the high bits decide unless they match.
        # Compare with a strict upper bound and invert for the greater tests.
        def combine(low: Any, high: Any) -> tuple[Any, Any]:
            low_equal, low_less = low
            high_equal, high_less = high
            return (
                expr.logic_and(high_equal, low_equal),
                expr.logic_or(high_less, expr.logic_and(high_equal, low_less)),
            )

        _, result = _reduce_aer_comparison_tree(
            [
                (match, expr.logic_not(match) if digit == "1" else expr.lift(False))
                for digit, match in zip(digits, matches, strict=True)
            ],
            combine,
        )
    else:
        result = _reduce_aer_comparison_tree(matches, expr.logic_and)
    return expr.logic_not(result) if negate else result


def _lower_aer_classical_expressions(expression: Any) -> Any:
    """Rewrite unsigned truth tests and wide comparisons for Aer."""
    from qiskit.circuit.classical import expr, types

    if isinstance(expression, (expr.Cast, expr.Unary)):
        operand = _lower_aer_classical_expressions(expression.operand)
        if isinstance(expression, expr.Cast):
            if isinstance(operand.type, types.Uint) and isinstance(
                expression.type, types.Bool
            ):
                return _lower_aer_wide_register_comparison(
                    expr.not_equal(operand, expr.Value(0, operand.type))
                )
            if operand is not expression.operand:
                return expr.Cast(operand, expression.type, implicit=expression.implicit)
        elif operand is not expression.operand:
            return expr.Unary(expression.op, operand, expression.type)
    elif isinstance(expression, expr.Binary):
        left = _lower_aer_classical_expressions(expression.left)
        right = _lower_aer_classical_expressions(expression.right)
        if left is not expression.left or right is not expression.right:
            expression = expr.Binary(expression.op, left, right, expression.type)
        return _lower_aer_wide_register_comparison(expression)
    elif isinstance(expression, expr.Index):
        target = _lower_aer_classical_expressions(expression.target)
        index = _lower_aer_classical_expressions(expression.index)
        if target is not expression.target or index is not expression.index:
            return expr.Index(target, index, expression.type)
    return expression


def _lower_aer_classical_operation(operation: Any) -> Any:
    """Rewrite classical expressions for affected Aer versions."""
    from qiskit.circuit import (
        ClassicalRegister,
        IfElseOp,
        Store,
        SwitchCaseOp,
        WhileLoopOp,
    )
    from qiskit.circuit.classical import expr, types
    from qiskit.circuit.controlflow import CASE_DEFAULT

    def lower(expression: Any) -> Any:
        return _lower_aer_classical_expressions(
            _lower_literal_clbit_indices(expression)
        )

    store = _classical_store_operation(operation)
    if store is not None:
        target, value = store.lvalue, store.rvalue
        lowered_target, lowered_value = lower(target), lower(value)
        if lowered_target is not target or lowered_value is not value:
            lowered_store = Store(lowered_target, lowered_value)
            if store is operation:
                return lowered_store
            return type(operation)(
                operation.num_qubits, operation.num_clbits, lowered_store
            )
    elif isinstance(operation, (IfElseOp, WhileLoopOp)):
        condition = operation.condition
        lowered = lower(condition)
        if lowered is not condition:
            if isinstance(operation, IfElseOp):
                return IfElseOp(lowered, *operation.blocks, label=operation.label)
            return WhileLoopOp(lowered, operation.blocks[0], label=operation.label)
    elif isinstance(operation, SwitchCaseOp):
        target = _static_indexed_clbit(operation.target)
        if target is not None:
            return SwitchCaseOp(
                target, operation.cases_specifier(), label=operation.label
            )
        target = operation.target
        if (
            isinstance(target, expr.Var)
            and isinstance(target.var, ClassicalRegister)
            and isinstance(target.type, types.Uint)
            and target.type.width == len(target.var)
            and target.type.width > 64
        ):
            # Aer's direct register dispatch compares every bit. Dispatch
            # through an expression instead builds a uint64 comparison.
            return SwitchCaseOp(
                target.var, operation.cases_specifier(), label=operation.label
            )
        if (
            isinstance(target, expr.Expr)
            and not isinstance(target, expr.Var)
            and isinstance(target.type, types.Bool)
        ):
            # The switch assembler only accepts direct bit/register reads.
            # A Boolean selector needs at most two bodies, so the same
            # branches can run under the expression-aware conditional path.
            cases = operation.cases()
            default = cases.get(CASE_DEFAULT)
            true_body, false_body = cases.get(1, default), cases.get(0, default)
            if true_body is None and false_body is None:
                return operation
            condition = lower(target)
            if true_body is None:
                return IfElseOp(
                    expr.logic_not(condition), false_body, label=operation.label
                )
            return IfElseOp(condition, true_body, false_body, label=operation.label)
    return operation


def _is_aer_uint_switch_expression(operation: Any) -> bool:
    """Detect unsigned switch selectors that Aer cannot compare directly."""
    from qiskit.circuit import SwitchCaseOp
    from qiskit.circuit.classical import expr, types

    return (
        isinstance(operation, SwitchCaseOp)
        and isinstance(operation.target, expr.Expr)
        and not isinstance(operation.target, expr.Var)
        and isinstance(operation.target.type, types.Uint)
    )


def _lower_aer_uint_switch(
    operation: Any, qubits: tuple[Any, ...], clbits: tuple[Any, ...]
) -> tuple[Any, tuple[Any, ...]]:
    """Run computed switch selectors as mutually exclusive Aer conditions."""
    from qiskit import QuantumCircuit
    from qiskit.circuit import Clbit, IfElseOp
    from qiskit.circuit.classical import expr
    from qiskit.circuit.controlflow import CASE_DEFAULT, node_resources

    selector = _lower_aer_classical_expressions(
        _lower_literal_clbit_indices(operation.target)
    )
    resources = node_resources(selector)
    extra = tuple(bit for bit in resources.clbits if bit not in clbits)
    clbits += extra
    fallback = None
    cases = tuple(operation.cases_specifier())
    for index, (labels, block) in reversed(tuple(enumerate(cases))):
        if extra:
            # An explicitly constructed switch can omit selector bits from
            # its case wires. Only the new conditional wrappers read them.
            block = block.copy()
            block.add_bits([Clbit() for _ in extra])
        if CASE_DEFAULT in labels:
            if index:
                fallback = block
                continue
            condition = expr.lift(True)
        else:
            condition = reduce(
                expr.logic_or,
                (
                    expr.equal(selector, expr.Value(label, selector.type))
                    for label in labels
                ),
                expr.lift(False),
            )
        branch = IfElseOp(condition, block, fallback)
        if index == 0:
            branch.label = operation.label
            return branch, clbits
        # Put later cases inside the false arm. An earlier case can update
        # the selector, so independent conditional instructions are unsafe.
        fallback = QuantumCircuit(
            list(qubits),
            list(clbits),
            *resources.cregs,
            captures=(*branch.iter_captured_vars(), *branch.iter_captured_stretches()),
        )
        fallback.append(branch, qubits, clbits, copy=False)
    raise AssertionError("SwitchCaseOp must have at least one case")


def _has_repeated_aer_loop_indices(operation: Any) -> bool:
    """Detect loops for which Aer generates duplicate jump destinations."""
    if not isinstance(operation, ForLoopOp):
        return False
    indices = operation.params[0]
    return not isinstance(indices, range) and len(indices) != len(set(indices))


def _uses_loop_parameter(circuit: Any, binder: Parameter) -> bool:
    """Find uses of a parameter that the current loop can bind."""
    if binder not in circuit.parameters:
        return False
    if binder in getattr(circuit.global_phase, "parameters", ()):
        return True
    for entry in circuit.data:
        operation = entry.operation
        if _is_inactive_control_flow(operation):
            continue
        if isinstance(operation, ForLoopOp) and operation.params[1] == binder:
            # A nested loop owns its binder. Older Qiskit includes that
            # declaration in the containing circuit's parameter view.
            continue
        if isinstance(operation, ControlFlowOp):
            if any(_uses_loop_parameter(block, binder) for block in operation.blocks):
                return True
        elif any(
            binder in getattr(parameter, "parameters", ())
            for parameter in getattr(operation, "params", ())
        ):
            return True
    return False


def _has_unused_aer_loop_binder(operation: Any) -> bool:
    """Detect loop parameters that Aer cannot bind in the remaining body."""
    if not isinstance(operation, ForLoopOp):
        return False
    _, binder, body = operation.params
    return isinstance(binder, Parameter) and not _uses_loop_parameter(body, binder)


def _can_break_current_loop(body: Any) -> bool:
    """Check for a reachable break of this loop, excluding nested loop exits."""
    from qiskit.circuit import BreakLoopOp, WhileLoopOp

    for operation, _, _ in executable_instruction_parts(
        body.data, include_loop_jump=True, resolve_literals=True
    ):
        if isinstance(operation, BreakLoopOp):
            return True
        if isinstance(operation, ControlFlowOp) and not isinstance(
            operation, (ForLoopOp, WhileLoopOp)
        ):
            blocks, _ = _statically_reachable_blocks(operation)
            if any(_can_break_current_loop(block) for block in blocks):
                return True
    return False


def _lower_aer_for_loop(operation: Any) -> Iterable[Any]:
    """Prepare Aer's static loop binders and per-iteration labels."""
    if not isinstance(operation, ForLoopOp):
        yield operation
        return

    indices, binder, body = operation.params
    repeated = _has_repeated_aer_loop_indices(operation)
    if _has_unused_aer_loop_binder(operation) or (binder is None and repeated):
        # Aer tries to bind an explicitly declared but unused parameter.
        # Ordinals preserve the iteration count and the original break scope.
        if repeated:
            indices = range(len(indices))
        yield ForLoopOp(indices, None, body, label=operation.label)
        return
    if not repeated or not isinstance(binder, Parameter):
        yield operation
        return
    if _can_break_current_loop(body):
        # Aer 0.16–0.18 formats each value to name its continue label,
        # then binds that value to the parameter. Give the two uses separate
        # representations so a break still exits the entire loop.
        labelled = tuple(
            _AerLoopIndex(value, ordinal) for ordinal, value in enumerate(indices)
        )
        yield _AerRepeatedForLoop(labelled, binder, body, label=operation.label)
        return

    start = 0
    seen: set[int] = set()
    for position, value in enumerate(indices):
        if value in seen:
            yield ForLoopOp(
                indices[start:position], binder, body, label=operation.label
            )
            start = position
            seen.clear()
        seen.add(value)
    yield ForLoopOp(indices[start:], binder, body, label=operation.label)


def _copy_aer_classical_circuit(
    circuit: Any, *, drop_vars: bool, nested: bool = False
) -> Any:
    """Copy a circuit with compatible classical storage and branch wiring for Aer."""
    from qiskit.circuit import Qubit
    from qiskit.circuit.classical import expr

    # Aer allocates Bool declarations using a type width that Bool lacks.
    # Since no standalone values are read, their writes can also be omitted.
    prepared = circuit.copy_empty_like(vars_mode="drop" if drop_vars else "alike")
    if nested and _has_symbolic_global_phase(circuit):
        # Aer flattens the block's instructions and discards its global phase.
        # Remove that phase before checking which loop parameters it can bind.
        prepared.global_phase = 0
    for operation, qubits, clbits in executable_instruction_parts(
        circuit.data, include_loop_jump=True
    ):
        operation = _lower_aer_out_of_range_condition(operation)
        if _is_inactive_control_flow(operation):
            continue
        if nested and _aer_needs_initialize_expansion(operation):
            # Aer expands these encodings at the root, then flattens control
            # flow. Expand the same definition here before that step.
            prepared.compose(
                operation.definition.decompose(), qubits, clbits, inplace=True
            )
            continue
        if (wide_store := _aer_wide_literal_store(operation)) is not None:
            register, value = wide_store
            digits = reversed(f"{value:0{len(register)}b}")
            # A whole-register literal write can use equivalent Bool stores,
            # including zeros that clear bits left over from earlier writes.
            for bit, digit in zip(register, digits, strict=True):
                prepared.store(bit, digit == "1")
            continue
        store = _classical_store_operation(operation)
        if drop_vars and store is not None:
            target = store.lvalue
            variable = target.target if isinstance(target, expr.Index) else target
            if isinstance(variable, expr.Var) and variable.standalone:
                continue
        blocks = _reachable_measurement_blocks(operation)
        if blocks:
            _, literal_condition = _readout_blocks(operation)
            selected = None
            if operation.name == "if_else" and literal_condition is not None:
                selected = 0 if literal_condition else 1
            copies = []
            for index, block in enumerate(blocks):
                if selected is not None and index != selected:
                    # Keep the shared wires, and remove the dead arm's
                    # instructions, declarations, and unobservable phase.
                    child = block.copy_empty_like(vars_mode="drop")
                    child.global_phase = 0
                else:
                    child = _copy_aer_classical_circuit(
                        block, drop_vars=drop_vars, nested=True
                    )
                copies.append(child)
            if not qubits and (
                _classical_control_needs_anchor(operation, qubits, blocks)
                or any(block.num_qubits for block in copies)
            ):
                # A barrier does not change the measured computation. It
                # gives Aer a wire on which to place the branch's jumps.
                if not prepared.qubits:
                    prepared.add_bits([Qubit()])
                qubits = (prepared.qubits[0],)
                for block in copies:
                    if not block.qubits:
                        block.add_bits([Qubit()])
                        block.barrier(0)
            label = operation.label
            operation = operation.replace_blocks(copies)
            operation.label = label
        if _is_aer_uint_switch_expression(operation):
            operation, clbits = _lower_aer_uint_switch(operation, qubits, clbits)
        operation = _lower_aer_classical_operation(operation)
        for lowered in _lower_aer_for_loop(operation):
            prepared.append(lowered, qubits, clbits)
    return prepared


def _prepare_run_kwargs(func: Any, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Return the subset of ``kwargs`` that ``func`` accepts.

    For backends taking ``**kwargs`` with an options mapping, seeds and shot
    memory must be explicit parameters or supported backend options.
    """
    try:
        params = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return dict(kwargs)

    allowed = {
        param.name
        for param in params.values()
        if param.kind
        in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    if any(param.kind is inspect.Parameter.VAR_KEYWORD for param in params.values()):
        options = getattr(getattr(func, "__self__", None), "options", None)
        if not isinstance(options, Mapping):
            return dict(kwargs)
        return {
            k: v
            for k, v in kwargs.items()
            if k not in {"seed_simulator", "seed_transpiler", "memory"}
            or k in allowed
            or k in options
        }

    return {k: v for k, v in kwargs.items() if k in allowed}


def _submit_backend_job(
    run: Callable[..., Any], run_input: Any, options: Dict[str, Any]
) -> Any:
    module = getattr(run, "__module__", None)
    if module == "qiskit.providers.fake_provider.generic_backend_v2":
        from qiskit.utils import optionals

        if not optionals.HAS_AER:
            # GenericBackendV2 supports noiseless execution without Aer. Its
            # notice otherwise aborts submission when warnings are errors.
            # Serialize our warning contexts on Python with global filters.
            with warning_filter_lock, warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message=r"(?-i:Aer not found using BasicSimulator and no noise)\Z",
                    category=RuntimeWarning,
                    module=rf"{re.escape(module)}\Z",
                )
                return run(run_input, **options)
    return run(run_input, **options)


def _aer_job_backend(job: Any, run: Callable[..., Any]) -> Any:
    """Find the stock Aer simulator behind a supported submission method."""
    backend = getattr(run, "__self__", None)
    implementation = getattr(run, "__func__", None)
    module = getattr(run, "__module__", None)
    if _is_stock_aer_simulator(
        backend, include_qasm=True
    ) and implementation is getattr(getattr(backend, "run", None), "__func__", None):
        return backend
    if module == "qiskit.providers.fake_provider.generic_backend_v2":
        from qiskit.providers.fake_provider import GenericBackendV2

        if (
            not isinstance(backend, GenericBackendV2)
            or implementation is not GenericBackendV2.run
        ):
            return None
    elif module == "qiskit_ibm_runtime.fake_provider.fake_backend":
        from qiskit_ibm_runtime.fake_provider.fake_backend import FakeBackendV2

        if (
            not isinstance(backend, FakeBackendV2)
            or implementation is not FakeBackendV2.run
        ):
            return None
    else:
        return None

    from qiskit_aer.jobs import AerJob

    simulator = job.backend() if isinstance(job, AerJob) else None
    return simulator if _is_stock_aer_simulator(simulator) else None


def _can_trim_aer_circuit(circuit: Any) -> bool:
    """Check that no instruction depends on the width of its enclosing circuit."""
    from qiskit import QuantumCircuit
    from qiskit.circuit import Store
    from qiskit.circuit.library import GlobalPhaseGate

    if (
        type(circuit) is not QuantumCircuit
        or circuit.num_vars
        or getattr(circuit, "num_stretches", 0)
    ):
        return False
    for entry in circuit.data:
        operation = entry.operation
        if type(operation) is Store:
            # Stores address classical resources, which the trim preserves.
            continue
        if (
            operation.name.startswith(("save_", "set_"))
            or operation.name in ("snapshot", "store", "aer_store")
            or (
                not entry.qubits
                and getattr(operation, "base_class", None) is not GlobalPhaseGate
            )
        ):
            return False
        if isinstance(operation, ControlFlowOp) and not all(
            _can_trim_aer_circuit(block) for block in operation.blocks
        ):
            return False
    return True


def _trim_unused_aer_suffix(circuit: Any) -> Any:
    """Omit only trailing physical wires that no submitted instruction uses."""
    from qiskit import QuantumCircuit
    from qiskit.circuit.exceptions import CircuitError

    if type(circuit) is not QuantumCircuit:
        return circuit
    width = 1 + max(
        (circuit.find_bit(bit).index for entry in circuit.data for bit in entry.qubits),
        default=-1,
    )
    if not 0 < width < circuit.num_qubits or not _can_trim_aer_circuit(circuit):
        return circuit

    qubits = circuit.qubits[:width]
    retained = set(qubits)
    try:
        trimmed = QuantumCircuit(
            qubits,
            circuit.clbits,
            name=circuit.name,
            global_phase=circuit.global_phase,
            metadata=dict(circuit.metadata),
        )
        trimmed.add_register(
            *(register for register in circuit.qregs if retained.issuperset(register)),
            *circuit.cregs,
        )
        for entry in circuit.data:
            trimmed.append(entry, copy=False)
    except CircuitError:
        return circuit
    return trimmed


def _backend_job_result(
    job: Any, run: Callable[..., Any], run_input: Any, options: Dict[str, Any]
) -> Any:
    """Recover Aer control flow from truncation and idle-wire memory failures."""
    result = job.result()
    if getattr(result, "success", None) is not False:
        return result

    from qiskit.result import Result

    if not isinstance(result, Result):
        return result

    circuits = run_input if isinstance(run_input, (list, tuple)) else (run_input,)
    truncation_failure = (
        result.results == []
        and isinstance(result.status, str)
        and result.status in _AER_TRUNCATION_ERRORS
    )
    memory_failure = (
        bool(result.results)
        and len(result.results) == len(circuits)
        and all(
            entry.success is False
            and entry.shots == 0
            and not entry.data.to_dict()
            and isinstance(status := getattr(entry, "status", None), str)
            and status.startswith("ERROR: Insufficient memory to run circuit ")
            for entry in result.results
        )
    )
    if not (truncation_failure or memory_failure):
        return result

    simulator = _aer_job_backend(job, run)
    if simulator is None:
        return result
    truncation = options.get(
        "enable_truncation", getattr(simulator.options, "enable_truncation", False)
    )
    if not isinstance(truncation, (bool, np.bool_)) or not truncation:
        return result

    from qiskit import QuantumCircuit

    if not any(
        isinstance(circuit, QuantumCircuit)
        and any(isinstance(entry.operation, ControlFlowOp) for entry in circuit.data)
        for circuit in circuits
    ):
        return result

    # Aer can retain control-flow markers after dropping their unused wires,
    # or allocate those wires when it cannot truncate. Neither failure has
    # produced shots, so a retry can reuse the original simulator seeds.
    retry_input = run_input
    from qiskit_aer.noise import NoiseModel

    noise_model = options.get(
        "noise_model", getattr(simulator.options, "noise_model", None)
    )
    if (
        options.get("n_qubits") is None
        and getattr(simulator.options, "n_qubits", None) is None
        and (
            noise_model is None
            or (
                type(noise_model) is NoiseModel and not noise_model._custom_noise_passes
            )
        )
    ):
        # Disabling truncation uses the full declared width, so omit any
        # provably unused trailing wires without changing physical indices.
        trimmed = [_trim_unused_aer_suffix(circuit) for circuit in circuits]
        changes = tuple(
            original is not prepared
            for original, prepared in zip(circuits, trimmed, strict=True)
        )
        if memory_failure and not all(changes):
            return result
        if any(changes):
            if isinstance(run_input, list):
                retry_input = trimmed
            elif isinstance(run_input, tuple):
                retry_input = tuple(trimmed)
            else:
                retry_input = trimmed[0]
    if memory_failure and retry_input is run_input:
        return result
    try:
        retry = simulator.run(
            retry_input, **{**options, "enable_truncation": False}
        ).result()
    except Exception:
        return result
    if getattr(retry, "success", None) is True and getattr(retry, "results", None):
        return retry
    return result


def _measures_nothing(circuit: Any) -> bool:
    """Whether ``circuit`` is a real circuit without a single measurement."""
    data = getattr(circuit, "data", None)
    if data is None or not hasattr(circuit, "num_clbits"):
        return False  # not a QuantumCircuit; let the backend decide
    return not _contains_measurement(data)


def _count_outcomes(counts: Mapping[Any, Any], width: int | None) -> dict[int, int]:
    """Validate and combine counts that represent the same numeric outcome."""
    from qiskit.result import Counts

    if isinstance(counts, Counts):
        # Keep Qiskit's validation of nonbinary outcomes. Its integer view
        # can overwrite aliases, and the formatted view can lose slots
        # omitted from the register header. Keep the view with the raw keys.
        integer_outcomes = counts.int_outcomes()
        if counts.hex_raw is not None:
            raw = counts.hex_raw
            counts = raw if len(raw) > len(integer_outcomes) else integer_outcomes
    else:
        int_outcomes = getattr(counts, "int_outcomes", None)
        if callable(int_outcomes):
            counts = int_outcomes()

    by_outcome: dict[int, int] = {}
    for key, frequency in counts.items():
        if isinstance(key, Integral) and not isinstance(key, (bool, np.timedelta64)):
            outcome = int(key)
        elif isinstance(key, str):
            digits = key.replace(" ", "").replace("_", "")
            if _COUNT_DIGITS.fullmatch(digits) is None:
                raise ValueError(f"Invalid backend count key {key!r}.")
            base = 0 if digits.lower().startswith(("0b", "0x")) else 2
            outcome = int(digits, base)
        else:
            raise ValueError(f"Invalid backend count key {key!r}.")
        if outcome < 0:
            raise ValueError(f"Invalid backend count key {key!r}.")
        if width is not None and outcome.bit_length() > width:
            raise ValueError(f"Backend count key {key!r} does not fit {width} bits.")
        if (
            not isinstance(frequency, Integral)
            or isinstance(frequency, (bool, np.timedelta64))
            or frequency < 0
        ):
            raise ValueError("Backend counts must be non-negative integers.")
        by_outcome[outcome] = by_outcome.get(outcome, 0) + int(frequency)
    return by_outcome


def _complete_readout_counts(counts: Mapping[str, Any]) -> Mapping[str, Any]:
    """Recover memory slots or frequencies lost by Qiskit's key formatting."""
    from qiskit.result import Counts

    native_counts = counts
    if not isinstance(native_counts, Counts):
        return counts

    width = native_counts.memory_slots
    registers = native_counts.creg_sizes
    incomplete_layout = (
        width is not None
        and bool(registers)
        and sum(size for _, size in registers) != width
    )
    raw = native_counts.hex_raw
    aliases = raw is not None and len(raw) > len(native_counts)
    if not incomplete_layout and not aliases:
        return counts

    return dict(
        Counts(
            _count_outcomes(native_counts, width),
            creg_sizes=None if incomplete_layout else registers,
            memory_slots=width,
        )
    )


def _register_separators(counts: Mapping[str, Any]) -> str | None:
    """Return a count key to copy register separators from, if keys have any."""
    for key in counts:
        return key if " " in key else None
    return None


def _with_separators(bits: str, template: str | None) -> str:
    """Re-insert ``template``'s register separators into a bare bitstring."""
    if template is None or len(bits) != len(template.replace(" ", "")):
        return bits
    digits = iter(bits)
    return "".join(char if char == " " else next(digits) for char in template)


def _canonical_counts(counts: Any, circuit: Any) -> Dict[str, int]:
    """Return one histogram in the circuit's classical memory-slot order."""
    if isinstance(counts, (list, tuple)) and len(counts) == 1:
        counts = counts[0]
    if not isinstance(counts, Mapping):
        raise ValueError(
            "A backend job for one circuit must return one counts mapping."
        )

    clbits = getattr(circuit, "clbits", None)
    if clbits is None:
        return dict(counts)

    from qiskit.result import Counts

    cregs = getattr(circuit, "cregs", ())
    contiguous = tuple(bit for reg in cregs for bit in reg) == tuple(clbits)
    registers = [(reg.name, len(reg)) for reg in cregs] if contiguous else None
    width = len(clbits)
    return dict(
        Counts(_count_outcomes(counts, width), creg_sizes=registers, memory_slots=width)
    )


def _qiskit_experiment_index(result: Any, circuit: Any) -> int | None:
    """Resolve a Qiskit experiment when the result identifies it unambiguously."""
    if len(result.results) == 1:
        # A provider can rename the sole experiment on submission.
        return 0
    name = getattr(circuit, "name", None)
    if name is None:
        return None
    matches = [
        index
        for index, entry in enumerate(result.results)
        if (getattr(entry, "header", None) or {}).get("name") == name
    ]
    if len(matches) > 1:
        raise ValueError(f"Backend returned multiple experiments named {name!r}.")
    return matches[0] if matches else None


def _read_experiment_counts(get_counts: Callable[..., Any], experiment: Any) -> Any:
    """Call the result adapter according to its experiment selection API."""
    try:
        signature = inspect.signature(get_counts)
    except (TypeError, ValueError):
        try:
            return get_counts(experiment)
        except TypeError:
            return get_counts()

    parameter = signature.parameters.get("experiment")
    if parameter is not None and parameter.kind is inspect.Parameter.KEYWORD_ONLY:
        return get_counts(experiment=experiment)
    try:
        signature.bind(experiment)
    except TypeError:
        return get_counts()
    return get_counts(experiment)


def run_counts(
    backend: Any,
    circuit: Any,
    shots: int = 1024,
    seed_simulator: Optional[int] = None,
    seed_transpiler: Optional[int] = None,
) -> Dict[str, int]:
    """Run ``circuit`` on ``backend`` and return its counts.

    A backend without ``run`` is executed through
    ``AerSimulator.from_backend``. Without Aer, ``GenericBackendV2`` uses
    Qiskit's noise-free ``BasicSimulator``. The seeds are passed only to
    ``run`` methods that accept them.

    Args:
        backend: Backend to run on.
        circuit: Compiled circuit with at least one measurement
            (measurements inside control-flow blocks count).
        shots (default: 1024): Number of shots, a positive integer.
        seed_simulator (default: None): Simulator seed.
        seed_transpiler (default: None): Transpiler seed, for backends
            whose ``run`` transpiles.

    Returns:
        Counts keyed by Qiskit bitstrings, with at least one observed shot.
        Partial histograms are allowed. Their total cannot exceed the requested
        or reported shots, when known. Numeric outcomes are converted to the
        circuit's memory width. Classical registers that do not partition the
        memory slots in order use flat bitstrings.

    Raises:
        ValueError: If ``shots`` is not a positive integer, a seed is not an
            integer or ``None`` (booleans are rejected), or the circuit
            measures nothing, or uses standalone classical reads on an
            affected Aer simulator, or if the backend returns ambiguous results
            or invalid counts.
        OptionalDependencyError: If the backend has no ``run`` and
            qiskit-aer is not installed.
    """
    run_kwargs = {"shots": validate_integral("shots", shots, positive=True)}
    for name, seed in (
        ("seed_simulator", seed_simulator),
        ("seed_transpiler", seed_transpiler),
    ):
        if seed is not None:
            run_kwargs[name] = validate_integral(name, seed)

    if _measures_nothing(circuit):
        # Backends answer with an opaque "No counts for experiment <object at
        # 0x...>" long after the job was submitted.
        raise ValueError(
            f"Circuit {getattr(circuit, 'name', '')!r} has no measurements, "
            "so executing it yields no counts."
        )

    b = _ensure_backend(backend)
    (executable,) = _prepare_aer_circuits(b, (circuit,))
    run_callable = b.run

    call_kwargs = _prepare_run_kwargs(run_callable, run_kwargs)

    job = _submit_backend_job(run_callable, executable, call_kwargs)
    result = _backend_job_result(job, run_callable, executable, call_kwargs)

    from qiskit.result import Result

    index = (
        _qiskit_experiment_index(result, executable)
        if isinstance(result, Result)
        else None
    )
    counts = None
    if (
        type(result) is Result
        and index is not None
        and getattr(circuit, "clbits", None) is not None
    ):
        # The standard accessor builds a Counts object before returning it.
        # For example, converting 0b1 and 0b001 to integer keys there can drop
        # one frequency. Preserve the raw histogram until we can merge aliases.
        counts = result.data(index).get("counts")
    if counts is None:
        experiment = executable if index is None else index
        counts = _read_experiment_counts(result.get_counts, experiment)

    canonical = _canonical_counts(counts, circuit)
    total = sum(canonical.values())
    if total <= 0:
        raise ValueError("Backend counts must contain at least one observed shot.")
    requested = call_kwargs.get("shots")
    if requested is not None and total > requested:
        raise ValueError(
            f"Backend returned {total} counts for {requested} requested shots."
        )
    if index is not None:
        try:
            reported = validate_integral("reported shots", result.results[index].shots)
        except ValueError:
            # Qiskit also allows range metadata in place of a scalar shot total.
            reported = None
        if reported is not None and total > reported:
            raise ValueError(
                f"Backend returned {total} counts for {reported} reported shots."
            )
    return canonical
