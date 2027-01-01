# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import inspect
import re
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping
from graphlib import CycleError, TopologicalSorter
from numbers import Integral
from operator import and_, or_, xor
from typing import Any, Dict, Optional, Self

import numpy as np
from qiskit.circuit import (
    Clbit,
    ControlFlowOp,
    ForLoopOp,
    Measure,
    Parameter,
    Reset,
    Store,
)

from qbalance._readout_provenance import (
    _is_boolean_negation,
    _literal_uint_shift_amount,
    _uint_significant_width,
)
from qbalance._warnings import warning_filter_lock
from qbalance.errors import OptionalDependencyError
from qbalance.logging import get_logger
from qbalance.utils import (
    _classical_operands,
    _classical_store_operation,
    _contains_measurement,
    _control_flow_kind,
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
_AER_UINT_REGISTER_READ_BITS = 32
_AER_UINT_SCALAR_BITS = 64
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
        HamiltonianGate,
        UnitaryGate,
        XGate,
        YGate,
        ZGate,
    )
    from qiskit.exceptions import QiskitError
    from qiskit.quantum_info import Operator
    from qiskit_aer.backends.backend_utils import BASIS_GATES, MAX_QUBITS_STATEVECTOR

    from qbalance.transpile._target_aliases import _uses_legacy_open_cx_registration
    from qbalance.transpile._target_operations import (
        _is_fixed_array_gate,
        target_alias_source,
    )
    from qbalance.transpile.noise_aware_layout import (
        _gate_registration_supported,
        _registered_gate_names,
    )

    def is_array_pulse(operation: Any) -> bool:
        return type(operation) is HamiltonianGate or _is_fixed_array_gate(operation)

    target = backend.target
    aliases = _registered_gate_names(target)
    registered = {}
    for intrinsic, names in aliases.items():
        for name in names:
            pulse = target.operation_from_name(name)
            if name != intrinsic or (name != "unitary" and is_array_pulse(pulse)):
                registered[name] = pulse
    noise_model = getattr(backend.options, "noise_model", None)
    noise_instructions = set(getattr(noise_model, "noise_instructions", ()))
    if not registered and not noise_instructions:
        return prepared
    method_basis = set(BASIS_GATES[backend.options.method])
    native_basis = method_basis.intersection(backend.configuration().basis_gates)
    matrix_qubit_limit = MAX_QUBITS_STATEVECTOR // 2
    configured_memory = getattr(backend.options, "max_memory_mb", None)
    memory_mb = int(configured_memory) if isinstance(configured_memory, Integral) else 0
    if memory_mb > 0:
        # A dense complex matrix needs 16 * 4**n bytes, compared with
        # 16 * 2**n for the statevector from which Aer derives its limit.
        matrix_qubit_limit = min(matrix_qubit_limit, (memory_mb.bit_length() + 15) // 2)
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
            open_control = has_open_control(operation)
            if (
                not control_flow
                and not open_control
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

            native_open_control = open_control and (
                (operation.label or operation.name) in noise_instructions
                or (
                    (
                        "x" in noise_instructions
                        or operation.name.partition("_o")[0] in noise_instructions
                    )
                    and (
                        operation.name in target.operation_names
                        or _uses_legacy_open_cx_registration(target, operation, qubits)
                    )
                )
            )
            if not native_open_control and operation.name not in registered:
                continue
            calibration = registered.get(operation.name)
            typed_array = (
                operation.name != "unitary"
                and is_array_pulse(operation)
                and is_array_pulse(calibration)
            )
            native = (
                operation
                if native_open_control or typed_array
                else target_alias_source(operation, operation.name, calibration)
            )
            if native is None or (
                (typed_array or not native_open_control)
                and not _gate_registration_supported(
                    target, operation.name, native, qubits
                )
            ):
                continue
            native_label = (
                registered[operation.name].label if typed_array else native.label
            )
            label = operation.label if operation.label is not None else native_label
            if not label and operation.name in noise_instructions:
                # Aer dispatches by the intrinsic name and applies
                # label-specific noise. It treats an empty label as absent.
                label = operation.name
            if typed_array and type(native) is UnitaryGate:
                if "unitary" in method_basis:
                    unitary = native.copy("unitary")
                    unitary.label = label
                    replacements[index] = (entry.replace(operation=unitary),)
                continue
            name = registered[operation.name].name if typed_array else native.name
            if isinstance(native, ControlledGate):
                name = name.partition("_o")[0]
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
            if typed_array or open_control_noise or name not in native_basis:
                # Some target gates, such as iSWAP, have no Aer opcode. A
                # single unitary keeps their exact action and noise label.
                if "unitary" in method_basis and not native.is_parameterized():
                    if typed_array and native.num_qubits > matrix_qubit_limit:
                        raise ValueError(
                            f"Dense Aer lowering of {operation.name!r} exceeds "
                            "the simulator memory limit."
                        )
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

    noise_model = getattr(getattr(backend, "options", None), "noise_model", None)
    noise_labels = frozenset(getattr(noise_model, "noise_instructions", ()))
    if not noise_labels:
        noise_model = None
    for index, circuit in enumerate(prepared):
        has_bool, reads, rewrite = _aer_classical_requirements(
            circuit, noise_labels=noise_labels
        )
        if reads:
            raise ValueError(
                f"Aer {aer_version} cannot safely execute reads of standalone "
                "classical variables in conditions or stores."
            )
        if has_bool or rewrite:
            prepared[index] = _copy_aer_classical_circuit(
                circuit, drop_vars=has_bool, noise_model=noise_model
            )
    return prepared


def _prepare_aer_circuits(backend: Any, circuits: Iterable[Any]) -> list[Any]:
    """Apply the Aer submission adaptations shared by single circuits and batches."""
    prepared = _prepare_aer_classical_circuits(backend, circuits)
    return _prepare_aer_pulse_aliases(backend, prepared)


def _has_symbolic_global_phase(circuit: Any) -> bool:
    return bool(getattr(getattr(circuit, "global_phase", None), "parameters", ()))


def _aer_classical_name(operation: Any) -> str | None:
    """Find a native readout, reset, or store that Aer dispatches by name."""
    if isinstance(operation, Measure) and operation.name != "measure":
        return "measure"
    if isinstance(operation, Reset) and operation.name != "reset":
        return "reset"
    if isinstance(operation, Store) and operation.name != "store":
        return "store"
    return None


def _aer_classical_requirements(
    circuit: Any,
    clbit_map: Mapping[Any, Any] | None = None,
    *,
    noise_labels: frozenset[str] = frozenset(),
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
            if (
                {"store", "aer_store"}.isdisjoint(names)
                and (not nested or "initialize" not in names)
                and not any(
                    _aer_classical_name(entry.operation) is not None
                    or _aer_readout_noise_label(entry.operation) in noise_labels
                    for entry in circuit.data
                )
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
        lowered = _lower_aer_constant_control_flow(operation)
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
        blocks, literal_condition = _readout_blocks(operation, resolve_constants=True)
        rewrite = (
            rewrite
            or (literal_condition is not None and len(blocks) < len(operation.blocks))
            or _classical_control_needs_anchor(operation, qubits, blocks)
            or _has_unused_aer_loop_binder(operation)
            or _has_repeated_aer_loop_indices(operation)
            or _is_aer_uint_switch_expression(operation)
            or (nested and _aer_needs_initialize_expansion(operation))
            or _aer_wide_register_store(operation) is not None
            or _aer_indexed_register_store(operation) is not None
            or _lower_aer_classical_operation(operation) is not operation
            or _aer_readout_noise_label(operation) in noise_labels
        )
        physical_clbits = tuple(clbit_map.get(bit, bit) for bit in clbits)
        for block in blocks:
            block_has_bool, block_reads, block_rewrite = _aer_classical_requirements(
                block,
                dict(zip(block.clbits, physical_clbits)),
                noise_labels=noise_labels,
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
    return (
        not qubits
        and bool(blocks)
        and _control_flow_kind(operation) in {"if_else", "switch_case", "while_loop"}
    )


def _aer_needs_initialize_expansion(operation: Any) -> bool:
    """Match the initializer forms Aer expands before native assembly."""
    from qiskit.circuit.library import Initialize

    return isinstance(operation, Initialize) and (
        len(operation.params) == 1 or not isinstance(operation.params[0], complex)
    )


def _aer_register_copy_stores(
    destination: Iterable[Clbit], source: Iterable[tuple[Clbit | None, bool]]
) -> Iterator[tuple[Clbit, Any]]:
    """Emit Boolean stores that read the original bits even for aliased views."""
    from qiskit.circuit.classical import expr

    pending = dict(zip(destination, source, strict=True))
    destinations = tuple(pending)
    sources = {bit for bit, _ in pending.values()}
    # Bits are unique within each register. A bit absent from the source
    # starts a chain whose destinations can be overwritten in dependency order.
    for start in destinations:
        if start in sources:
            continue
        current = start
        while current in pending:
            next_bit, complement = pending.pop(current)
            if next_bit is None:
                yield current, complement
                break
            yield current, expr.logic_not(next_bit) if complement else next_bit
            current = next_bit

    # The remaining components are cycles. Adjacent XOR swaps rotate the
    # original values without adding a temporary bit to the readout memory.
    for start in destinations:
        current = start
        while current in pending:
            next_bit, complement = pending.pop(current)
            assert next_bit is not None  # Chains ending in constants are exhausted.
            if next_bit != start:
                swap = expr.bit_xor(current, next_bit)
                yield current, swap
                yield next_bit, swap
                yield current, swap
            if complement:
                yield current, expr.logic_not(current)
            current = next_bit


def _aer_uint_store_writes(
    value: Any, register: Any
) -> Iterable[tuple[Clbit, Any]] | None:
    """Resolve an unsigned register store into equivalent per-bit writes."""
    from qiskit.circuit import ClassicalRegister
    from qiskit.circuit.classical import expr, types

    if _needs_aer_uint_projection(value):
        return _aer_projected_register_stores(value, register)
    output_width = len(register)
    transformations = []
    widest = output_width
    source = value
    while isinstance(source.type, types.Uint):
        widest = max(widest, source.type.width)
        complement = (
            isinstance(source, expr.Unary) and source.op == expr.Unary.Op.BIT_NOT
        )
        if not (isinstance(source, expr.Cast) or complement):
            break
        transformations.append((min(output_width, source.type.width), complement))
        source = source.operand

    # Aer evaluates complements and casts through a fixed-width scalar. A
    # widened Bool fits in that scalar until a complement sets its high bits.
    if (
        transformations
        and widest > _AER_UINT_SCALAR_BITS
        and (
            isinstance(source, expr.Value)
            or (
                isinstance(source.type, types.Bool)
                and any(complement for _, complement in transformations)
            )
        )
    ):
        return _aer_projected_register_stores(value, register)

    # Aer can corrupt wide register reads through its 32-bit intermediates.
    if (
        isinstance(source, expr.Binary)
        and source.op
        in (
            expr.Binary.Op.BIT_AND,
            expr.Binary.Op.BIT_OR,
            expr.Binary.Op.BIT_XOR,
        )
        and (
            widest > _AER_UINT_REGISTER_READ_BITS
            or any(
                isinstance(variable.var, ClassicalRegister)
                and len(variable.var) > _AER_UINT_REGISTER_READ_BITS
                for variable in expr.iter_vars(source)
            )
        )
    ):
        return _aer_projected_register_stores(value, register)
    if not (
        widest > _AER_UINT_REGISTER_READ_BITS
        and isinstance(source, expr.Var)
        and isinstance(source.var, ClassicalRegister)
        and isinstance(source.type, types.Uint)
        and source.type.width == len(source.var)
    ):
        return None
    bits: list[tuple[Clbit | None, bool]] = [
        (bit, False) for bit in source.var[:output_width]
    ]
    for width, complement in reversed(transformations):
        if complement:
            bits = [(bit, not inverted) for bit, inverted in bits]
        else:
            # Only bits that can survive to the destination need storage.
            del bits[width:]
            bits.extend([(None, False)] * (width - len(bits)))
    if len(bits) != output_width:
        return None
    return _aer_register_copy_stores(register, bits)


def _aer_wide_register_store(operation: Any) -> Iterable[tuple[Clbit, Any]] | None:
    """Describe register stores that Aer can execute one bit at a time."""
    from qiskit.circuit import ClassicalRegister
    from qiskit.circuit.classical import expr, types

    if type(operation) is not Store:
        return None
    target, value = operation.lvalue, operation.rvalue
    if not (
        isinstance(target, expr.Var)
        and isinstance(target.var, ClassicalRegister)
        and isinstance(target.type, types.Uint)
    ):
        return None
    register = target.var
    if (
        isinstance(value, expr.Value)
        and isinstance(value.type, types.Uint)
        and isinstance(value.value, int)
        and value.value >= 0
        and _AER_UINT_SCALAR_BITS
        < value.value.bit_length()
        <= min(value.type.width, len(register))
    ):
        digits = reversed(f"{value.value:0{len(register)}b}")
        return (
            (bit, digit == "1") for bit, digit in zip(register, digits, strict=True)
        )

    return _aer_uint_store_writes(_lower_literal_clbit_indices(value), register)


def _lower_aer_constant_control_flow(operation: Any) -> Any:
    """Resolve branches proved independent of runtime reads before Aer preflight."""
    if not isinstance(operation, ControlFlowOp):
        return operation

    from qiskit.circuit import ClassicalRegister, IfElseOp, SwitchCaseOp, WhileLoopOp
    from qiskit.circuit.classical import expr

    if isinstance(operation, SwitchCaseOp):
        blocks, known = _readout_blocks(operation, resolve_constants=True)
        if known is not None and blocks:
            return IfElseOp(expr.lift(True), blocks[0], label=operation.label)
        return operation
    if not isinstance(operation, (IfElseOp, WhileLoopOp)):
        return operation
    condition = operation.condition
    if isinstance(condition, tuple):
        register, expected = condition
        if not (
            isinstance(register, ClassicalRegister)
            and isinstance(expected, Integral)
            and (expected < 0 or int(expected).bit_length() > len(register))
        ):
            return operation
        # Legacy comparisons can match the low bits of an impossible value.
        literal = False
    elif isinstance(condition, expr.Expr) and not isinstance(
        condition, (expr.Value, expr.Var)
    ):
        _, known = _readout_blocks(operation, resolve_constants=True)
        if known is None:
            return operation
        literal = known
    else:
        return operation
    predicate = expr.lift(literal)
    if isinstance(operation, IfElseOp):
        return IfElseOp(predicate, *operation.blocks, label=operation.label)
    return WhileLoopOp(predicate, operation.blocks[0], label=operation.label)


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


def _needs_aer_uint_projection(operand: Any) -> bool:
    """Find shifts and wide complements that need Boolean lowering."""
    from qiskit.circuit.classical import expr, types

    if (
        isinstance(operand, expr.Unary)
        and operand.op == expr.Unary.Op.BIT_NOT
        and isinstance(operand.type, types.Uint)
        and operand.type.width > _AER_UINT_SCALAR_BITS
    ):
        return True
    if isinstance(operand, (expr.Cast, expr.Unary)):
        return _needs_aer_uint_projection(operand.operand)
    if isinstance(operand, expr.Binary):
        return (
            _literal_uint_shift_amount(operand) is not None
            or _needs_aer_uint_projection(operand.left)
            or _needs_aer_uint_projection(operand.right)
        )
    return False


def _aer_uint_comparison_bits(
    operand: Any, width: int, *, start: int = 0
) -> list[Any] | None:
    """Expose a window of unsigned register bits as Boolean operands."""
    from qiskit.circuit import ClassicalRegister
    from qiskit.circuit.classical import expr, types

    if isinstance(operand.type, types.Bool):
        # Casting a computed Bool to Uint contributes just this low bit.
        # Its own comparison or index may also need lowering before use.
        if start == 0 and width > 0:
            return [_lower_aer_classical_expressions(operand)]
        return []
    if not isinstance(operand.type, types.Uint):
        return None
    width = max(0, min(width, operand.type.width - start))
    if width == 0:
        return [] if _uint_significant_width(operand) is not None else None
    if isinstance(operand, expr.Var) and isinstance(operand.var, ClassicalRegister):
        return [expr.lift(bit) for bit in operand.var[start : start + width]]
    if isinstance(operand, expr.Value):
        value = operand.value
        if (
            not isinstance(value, int)
            or value < 0
            or value.bit_length() > operand.type.width
        ):
            return None
        low = (value >> start) & ((1 << width) - 1)
        return [expr.lift(digit == "1") for digit in reversed(f"{low:0{width}b}")]
    if isinstance(operand, (expr.Cast, expr.Unary)):
        bits = _aer_uint_comparison_bits(operand.operand, width, start=start)
        if bits is None:
            return None
        if isinstance(operand, expr.Cast):
            return bits + [expr.lift(False)] * (width - len(bits))
        if operand.op == expr.Unary.Op.BIT_NOT:
            return [expr.logic_not(bit) for bit in bits]
    elif isinstance(operand, expr.Binary):
        shift = _literal_uint_shift_amount(operand)
        if shift is not None:
            left_shift = operand.op == expr.Binary.Op.SHIFT_LEFT
            padding = min(width, max(0, shift - start)) if left_shift else 0
            source_start = max(0, start - shift) if left_shift else start + shift
            bits = _aer_uint_comparison_bits(
                operand.left, width - padding, start=source_start
            )
            if bits is None:
                return None
            zero = expr.lift(False)
            return [zero] * padding + bits + [zero] * (width - padding - len(bits))
        bitwise = {
            expr.Binary.Op.BIT_AND: expr.bit_and,
            expr.Binary.Op.BIT_OR: expr.bit_or,
            expr.Binary.Op.BIT_XOR: expr.bit_xor,
        }.get(operand.op)
        if bitwise is not None:
            left = _aer_uint_comparison_bits(operand.left, width, start=start)
            right = _aer_uint_comparison_bits(operand.right, width, start=start)
            if left is not None and right is not None and len(left) == len(right):
                return [bitwise(a, b) for a, b in zip(left, right, strict=True)]
    return None


def _aer_store_bit_source(bit: Any) -> tuple[Clbit | None, bool] | None:
    """Represent a Boolean value as a constant or one optionally inverted bit."""
    from qiskit.circuit.classical import expr, types

    if isinstance(bit, expr.Var) and isinstance(bit.var, Clbit):
        return bit.var, False
    if isinstance(bit, expr.Value) and isinstance(bit.type, types.Bool):
        return None, bool(bit.value)
    if _is_boolean_negation(bit):
        operand = _aer_store_bit_source(bit.operand)
        return None if operand is None else (operand[0], not operand[1])
    if not isinstance(bit, expr.Binary):
        return None
    combine = {
        expr.Binary.Op.BIT_AND: and_,
        expr.Binary.Op.BIT_OR: or_,
        expr.Binary.Op.BIT_XOR: xor,
    }.get(bit.op)
    if combine is None:
        return None
    left = _aer_store_bit_source(bit.left)
    right = _aer_store_bit_source(bit.right)
    if left is None or right is None:
        return None
    left_bit, left_zero = left
    right_bit, right_zero = right
    if left_bit is not None and right_bit is not None and left_bit != right_bit:
        return None
    # Evaluate the two values of the shared source bit. Equal results make
    # a constant, and a true result at zero represents an inversion.
    zero = combine(left_zero, right_zero)
    one = combine(
        left_zero ^ (left_bit is not None), right_zero ^ (right_bit is not None)
    )
    source = left_bit if left_bit is not None else right_bit
    return source if zero != one else None, zero


def _aer_projected_register_stores(
    value: Any, register: Any
) -> Iterable[tuple[Clbit, Any]] | None:
    """Schedule projected Boolean writes against the original register values."""
    from qiskit.circuit.classical import expr

    projected = _aer_uint_comparison_bits(value, len(register))
    if projected is None or len(projected) != len(register):
        return None
    sources: list[tuple[Clbit | None, bool]] = []
    used: set[Clbit] = set()
    for bit in projected:
        source = _aer_store_bit_source(bit)
        if source is None or source[0] in used:
            break
        if source[0] is not None:
            used.add(source[0])
        sources.append(source)
    else:
        return _aer_register_copy_stores(register, sources)

    # A write that reads another destination must run before that bit is
    # overwritten. Reading the destination itself is safe within the store.
    writes: dict[Clbit, Any] = dict(zip(register, projected, strict=True))
    predecessors: dict[Clbit, set[Clbit]] = {bit: set() for bit in writes}
    for destination, expression in writes.items():
        for variable in expr.iter_vars(expression):
            read = variable.var
            if read in predecessors and read != destination:
                predecessors[read].add(destination)
    try:
        order = tuple(TopologicalSorter(predecessors).static_order())
    except CycleError:
        return None
    return ((bit, writes[bit]) for bit in order)


def _lower_aer_complement_comparison(expression: Any) -> Any:
    """Compare a padded complement by reversing the order on its input."""
    from qiskit.circuit.classical import expr

    operators = expr.Binary.Op
    reverse = {
        operators.LESS: operators.GREATER,
        operators.LESS_EQUAL: operators.GREATER_EQUAL,
        operators.GREATER: operators.LESS,
        operators.GREATER_EQUAL: operators.LESS_EQUAL,
    }
    left, right, op = expression.left, expression.right, expression.op
    if isinstance(left, expr.Value):
        left, right, op = right, left, reverse.get(op, op)
    if not (
        isinstance(left, expr.Unary)
        and left.op == expr.Unary.Op.BIT_NOT
        and isinstance(right, expr.Value)
        and isinstance(right.value, int)
        and right.value >= 0
    ):
        return expression

    width = left.type.width
    inner_width = _uint_significant_width(left.operand)
    literal_width = right.value.bit_length()
    if inner_width is None or inner_width >= width or literal_width > width:
        return expression
    if literal_width < width:
        # The complemented padding sets the highest bit. Avoid materializing
        # a mask for a very large virtual width when the order is already known.
        return expr.lift(
            op in (operators.GREATER, operators.GREATER_EQUAL, operators.NOT_EQUAL)
        )

    # For unsigned W-bit values, complement is the decreasing map
    # x -> (2**W - 1) - x. The literal already occupies W bits.
    reflected = expr.Value(((1 << width) - 1) ^ right.value, right.type)
    comparison = expr.Binary(
        reverse.get(op, op), left.operand, reflected, expression.type
    )
    lowered = _lower_aer_wide_register_comparison(comparison)
    return expression if lowered is comparison else lowered


def _lower_aer_wide_register_comparison(expression: Any) -> Any:
    """Compare wide register-backed operands without reading them as Aer Uints."""
    from qiskit.circuit import ClassicalRegister
    from qiskit.circuit.classical import expr, types

    op = expression.op
    ordering = (
        expr.Binary.Op.LESS,
        expr.Binary.Op.LESS_EQUAL,
        expr.Binary.Op.GREATER,
        expr.Binary.Op.GREATER_EQUAL,
    )
    if op not in (expr.Binary.Op.EQUAL, expr.Binary.Op.NOT_EQUAL, *ordering):
        return expression
    left, right = expression.left, expression.right
    if not isinstance(left.type, types.Uint) or left.type != right.type:
        return expression
    width = left.type.width
    register_width = max(
        (
            len(variable.var)
            for operand in (left, right)
            for variable in expr.iter_vars(operand)
            if isinstance(variable.var, ClassicalRegister)
        ),
        default=0,
    )
    if width <= 0:
        return expression
    needs_projection = _needs_aer_uint_projection(left) or _needs_aer_uint_projection(
        right
    )
    if (
        max(width, register_width) <= _AER_UINT_REGISTER_READ_BITS
        and not needs_projection
    ):
        return expression
    if width > register_width:
        left_width = _uint_significant_width(left)
        right_width = _uint_significant_width(right)
        if left_width is None or right_width is None:
            return expression
        # A larger literal is ordered ahead of every possible value of a
        # zero-extended operand without evaluating any of its padding bits.
        if isinstance(left, expr.Value) and left_width > right_width:
            return expr.lift(
                op
                in (
                    expr.Binary.Op.NOT_EQUAL,
                    expr.Binary.Op.GREATER,
                    expr.Binary.Op.GREATER_EQUAL,
                )
            )
        if isinstance(right, expr.Value) and right_width > left_width:
            return expr.lift(
                op
                in (
                    expr.Binary.Op.NOT_EQUAL,
                    expr.Binary.Op.LESS,
                    expr.Binary.Op.LESS_EQUAL,
                )
            )
        # A shift or complement can contribute bits above the backing register.
        # Still bound the projection by a scalar width or the physical register.
        width = max(1, left_width, right_width)
        projection_width = max(
            register_width, _AER_UINT_REGISTER_READ_BITS if needs_projection else 1
        )
        if width > projection_width:
            return _lower_aer_complement_comparison(expression)
    left_bits = _aer_uint_comparison_bits(left, width)
    right_bits = _aer_uint_comparison_bits(right, width)
    if (
        left_bits is None
        or right_bits is None
        or len(left_bits) != width
        or len(right_bits) != width
    ):
        return expression
    if op in (expr.Binary.Op.GREATER, expr.Binary.Op.LESS_EQUAL):
        left_bits, right_bits = right_bits, left_bits
    pairs = list(zip(left_bits, right_bits, strict=True))
    if op in ordering:
        # In an ordered comparison the high bits decide unless they match.
        # Compare using strict less-than and invert for the inclusive tests.
        def combine(low: Any, high: Any) -> tuple[Any, Any]:
            low_equal, low_less = low
            high_equal, high_less = high
            return (
                expr.logic_and(high_equal, low_equal),
                expr.logic_or(high_less, expr.logic_and(high_equal, low_less)),
            )

        _, result = _reduce_aer_comparison_tree(
            [
                (expr.equal(a, b), expr.logic_and(expr.logic_not(a), b))
                for a, b in pairs
            ],
            combine,
        )
    else:
        result = _reduce_aer_comparison_tree(
            [expr.equal(a, b) for a, b in pairs], expr.logic_and
        )
    negate = op in (
        expr.Binary.Op.NOT_EQUAL,
        expr.Binary.Op.LESS_EQUAL,
        expr.Binary.Op.GREATER_EQUAL,
    )
    return expr.logic_not(result) if negate else result


def _aer_index_addresses(
    index: Any, target_width: int, max_choices: int
) -> tuple[list[int], list[Any]] | None:
    """Enumerate the bounded, in-range addresses of a Boolean selector."""
    from qiskit.circuit.classical import expr

    width = _uint_significant_width(index)
    if width is None or width > target_width.bit_length():
        return None
    selector = _aer_uint_comparison_bits(index, width)
    if selector is None or len(selector) != width:
        return None

    # Fixed bits and reads of the same source bit constrain which addresses
    # are possible. Each variable contributes a mask for each of its values.
    fixed = 0
    variable: list[tuple[int, int, Any]] = []
    by_source: dict[Clbit, tuple[int, int]] = {}
    for position, bit in enumerate(selector):
        mask = 1 << position
        source = _aer_store_bit_source(bit)
        if source is None:
            variable.append((0, mask, bit))
            continue
        clbit, inverted = source
        if clbit is None:
            if inverted:
                fixed |= mask
        else:
            when_zero, when_one = by_source.get(clbit, (0, 0))
            by_source[clbit] = (
                (when_zero | mask, when_one)
                if inverted
                else (when_zero, when_one | mask)
            )
    variable.extend(
        (when_zero, when_one, expr.lift(bit))
        for bit, (when_zero, when_one) in by_source.items()
    )
    # Each mask owns distinct address bits, so the largest combined address
    # is obtained by choosing the larger of each pair of masks.
    if (
        fixed + sum(max(when_zero, when_one) for when_zero, when_one, _ in variable)
        >= target_width
        or (1 << len(variable)) > max_choices
    ):
        return None

    addresses = [fixed]
    for when_zero, when_one, _ in variable:
        addresses = [
            address | mask for mask in (when_zero, when_one) for address in addresses
        ]
    return addresses, [bit for _, _, bit in variable]


def _lower_aer_register_index(target: Any, index: Any) -> Any | None:
    """Read a selected unsigned expression bit through supported Boolean logic."""
    from qiskit.circuit import ClassicalRegister
    from qiskit.circuit.classical import expr, types

    if not isinstance(target.type, types.Uint):
        return None
    target_width = target.type.width
    if (
        isinstance(index, expr.Value)
        and isinstance(index.type, types.Uint)
        and isinstance(index.value, int)
        and 0 <= index.value < target_width
    ):
        # A fixed read of a computed value needs only its selected bit.
        bits = _aer_uint_comparison_bits(target, 1, start=index.value)
        if bits:
            return bits[0]

    # Casts can advertise far more bits than the circuit represents. Bound
    # the expanded selection by its backing registers or a scalar width.
    register_width = max(
        (
            len(variable.var)
            for variable in expr.iter_vars(target)
            if isinstance(variable.var, ClassicalRegister)
        ),
        default=0,
    )
    parts = _aer_index_addresses(
        index, target_width, max(register_width, _AER_UINT_SCALAR_BITS)
    )
    if parts is None:
        return None
    addresses, selector = parts
    choices = []
    for address in addresses:
        bits = _aer_uint_comparison_bits(target, 1, start=address)
        if not bits:
            return None
        choices.append(bits[0])
    # Each selector bit chooses within pairs of increasingly large groups.
    for bit in selector:
        zero = expr.logic_not(bit)
        choices = [
            expr.logic_or(expr.logic_and(zero, low), expr.logic_and(bit, high))
            for low, high in zip(choices[::2], choices[1::2], strict=True)
        ]
    return choices[0]


def _aer_indexed_register_store(operation: Any) -> tuple[list[Clbit], list[Any]] | None:
    """Identify native stores with an in-range computed register destination."""
    from qiskit.circuit import ClassicalRegister
    from qiskit.circuit.classical import expr

    if type(operation) is not Store:
        return None
    target = operation.lvalue
    if not isinstance(target, expr.Index) or isinstance(target.index, expr.Value):
        return None
    destination = target.target
    if not isinstance(destination, expr.Var) or not isinstance(
        destination.var, ClassicalRegister
    ):
        return None
    register = destination.var
    parts = _aer_index_addresses(target.index, len(register), len(register))
    if parts is None:
        return None
    addresses, selector = parts
    return [register[address] for address in addresses], selector


def _append_aer_indexed_store(
    circuit: Any, destinations: list[Clbit], selector: list[Any], value: Any
) -> None:
    """Choose the store destination before applying any classical writes."""
    from qiskit.circuit import Qubit

    if not selector:
        circuit.store(destinations[0], value)
        return
    if not circuit.qubits:
        circuit.add_bits([Qubit()])
    anchor = circuit.qubits[0]

    def append_choice(level: int, offset: int) -> None:
        if level < 0:
            circuit.store(destinations[offset], value)
            # Aer needs a qubit in a control-flow body even for a store.
            circuit.barrier(anchor)
            return
        with circuit.if_test(selector[level]) as otherwise:
            append_choice(level - 1, offset | (1 << level))
        with otherwise:
            append_choice(level - 1, offset)

    append_choice(len(selector) - 1, 0)


def _lower_aer_classical_expressions(expression: Any, *, lvalue: bool = False) -> Any:
    """Rewrite classical reads into expressions supported by Aer."""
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
        if (
            not lvalue
            and (read := _lower_aer_register_index(target, index)) is not None
        ):
            return read
        if target is not expression.target or index is not expression.index:
            return expr.Index(target, index, expression.type)
    return expression


def _lower_aer_classical_operation(operation: Any) -> Any:
    """Rewrite classical expressions for affected Aer versions."""
    from qiskit.circuit import ClassicalRegister, IfElseOp, SwitchCaseOp, WhileLoopOp
    from qiskit.circuit.classical import expr, types
    from qiskit.circuit.controlflow import CASE_DEFAULT

    def lower(expression: Any, *, lvalue: bool = False) -> Any:
        return _lower_aer_classical_expressions(
            _lower_literal_clbit_indices(expression), lvalue=lvalue
        )

    if (native_name := _aer_classical_name(operation)) is not None:
        operation = operation.copy(native_name)

    store = _classical_store_operation(operation)
    if store is not None:
        target, value = store.lvalue, store.rvalue
        lowered_target, lowered_value = lower(target, lvalue=True), lower(value)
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
            and target.type.width > _AER_UINT_REGISTER_READ_BITS
        ):
            # Aer's direct register dispatch compares every bit. Dispatch
            # through an expression instead misreads wide register values.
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
            comparisons = [
                _lower_aer_wide_register_comparison(
                    expr.equal(selector, expr.Value(label, selector.type))
                )
                for label in labels
            ]
            condition = (
                _reduce_aer_comparison_tree(comparisons, expr.logic_or)
                if comparisons
                else expr.lift(False)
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


def _aer_readout_noise_label(operation: Any) -> str | None:
    """Find a reset or measurement noise label omitted by Aer's opcode."""
    if isinstance(operation, Reset):
        native = "reset"
    elif isinstance(operation, Measure):
        native = "measure"
    else:
        return None
    label = str(operation.label or operation.name)
    return label if label != native else None


def _aer_quantum_error(noise_model: Any, label: str, qubit: int) -> Any:
    local = getattr(noise_model, "_local_quantum_errors", {}).get(label, {})
    error = local.get((qubit,))
    if error is None:
        error = getattr(noise_model, "_default_quantum_errors", {}).get(label)
    return error


def _copy_aer_classical_circuit(
    circuit: Any,
    *,
    drop_vars: bool,
    nested: bool = False,
    noise_model: Any = None,
    physical_qubits: tuple[int, ...] | None = None,
) -> Any:
    """Copy a circuit with compatible classical storage and branch wiring for Aer."""
    from qiskit.circuit import Qubit
    from qiskit.circuit.classical import expr

    if physical_qubits is None and noise_model is not None:
        physical_qubits = tuple(range(circuit.num_qubits))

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
        operation = _lower_aer_constant_control_flow(operation)
        if _is_inactive_control_flow(operation):
            continue
        if nested and _aer_needs_initialize_expansion(operation):
            # Aer expands these encodings at the root, then flattens control
            # flow. Expand the same definition here before that step.
            prepared.compose(
                operation.definition.decompose(), qubits, clbits, inplace=True
            )
            continue
        if (wide_store := _aer_wide_register_store(operation)) is not None:
            for bit, value in wide_store:
                prepared.store(bit, value)
            continue
        if (indexed_store := _aer_indexed_register_store(operation)) is not None:
            destinations, selector = indexed_store
            value = _lower_aer_classical_expressions(
                _lower_literal_clbit_indices(operation.rvalue)
            )
            _append_aer_indexed_store(prepared, destinations, selector, value)
            continue
        store = _classical_store_operation(operation)
        if drop_vars and store is not None:
            target = store.lvalue
            variable = target.target if isinstance(target, expr.Index) else target
            if isinstance(variable, expr.Var) and variable.standalone:
                continue
        blocks = _reachable_measurement_blocks(operation)
        if blocks:
            _, literal_condition = _readout_blocks(operation, resolve_constants=True)
            selected = None
            if (
                literal_condition is not None
                and _control_flow_kind(operation) == "if_else"
            ):
                selected = 0 if literal_condition else 1
            child_qubits = (
                tuple(physical_qubits[circuit.find_bit(bit).index] for bit in qubits)
                if physical_qubits is not None
                else None
            )
            copies = []
            for index, block in enumerate(blocks):
                if selected is not None and index != selected:
                    # Keep the shared wires, and remove the dead arm's
                    # instructions, declarations, and unobservable phase.
                    child = block.copy_empty_like(vars_mode="drop")
                    child.global_phase = 0
                else:
                    child = _copy_aer_classical_circuit(
                        block,
                        drop_vars=drop_vars,
                        nested=True,
                        noise_model=noise_model,
                        physical_qubits=child_qubits,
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
        noise_label = _aer_readout_noise_label(operation)
        if physical_qubits is not None and noise_label is not None:
            physical_qubit = physical_qubits[circuit.find_bit(qubits[0]).index]
            error = _aer_quantum_error(noise_model, noise_label, physical_qubit)
            if error is not None:
                if isinstance(operation, Reset):
                    from qiskit_aer.noise import QuantumError

                    # The channel resets before applying the labeled error and
                    # bypasses any noise on the native reset opcode.
                    operation = QuantumError(Reset()).compose(error).to_instruction()
                else:
                    native_error = _aer_quantum_error(
                        noise_model, "measure", physical_qubit
                    )
                    if native_error is None:
                        prepared.append(error.to_instruction(), qubits)
                    elif native_error != error:
                        raise ValueError(
                            "Aer cannot select between native measurement noise "
                            f"and {noise_label!r} on qubit {physical_qubit}."
                        )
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
        from qbalance.backends.aer import _ignore_unconfigured_generic_relaxation

        with _ignore_unconfigured_generic_relaxation(getattr(run, "__self__", None)):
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
    return not _contains_measurement(data, include_definitions=True)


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
    if parameter is not None and parameter.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    ):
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
            affected Aer simulator, or Aer has conflicting quantum errors for
            a measurement, or the backend returns ambiguous results or invalid counts.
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
    get_counts = result.get_counts
    counts = None
    if (
        index is not None
        and getattr(get_counts, "__func__", None) is Result.get_counts
        and getattr(circuit, "clbits", None) is not None
    ):
        # The standard accessor builds a Counts object before returning it.
        # For example, converting 0b1 and 0b001 to integer keys there can drop
        # one frequency. Preserve the raw histogram until we can merge aliases.
        counts = result.data(index).get("counts")
    if counts is None:
        experiment = executable if index is None else index
        counts = _read_experiment_counts(get_counts, experiment)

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
