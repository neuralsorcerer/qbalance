# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""QPY transport for circuit information that native QPY can omit."""

from __future__ import annotations

import json
import math
import struct
import uuid
import warnings
from collections.abc import Callable
from copy import copy
from functools import cache, partial
from io import BytesIO
from itertools import count
from numbers import Integral
from pathlib import Path
from types import FunctionType, SimpleNamespace
from typing import Any, BinaryIO

import numpy as np

from qbalance._qpy_annotations import (
    annotated_power_scope,
    decode_annotated_controls,
    decode_annotated_powers,
    encode_annotated_controls,
    encode_annotated_powers,
)
from qbalance._qpy_library_instructions import (
    decode_library_instruction,
    encode_instruction_name,
    encode_library_instruction,
    has_literal_library_arguments,
    library_label_record,
    needs_library_transport,
    restore_instruction_name,
    restore_library_label,
)
from qbalance._qpy_loop_parameters import (
    LoopParameterAliases,
    decode_loop_indices,
    encode_loop_indices,
    encode_loop_parameter,
    loop_parameter_alias,
    parameter_vector,
    restore_legacy_loop_indices,
    restore_loop_parameter,
)
from qbalance._qpy_open_controls import (
    GateLabels,
    controlled_gate_readable_payload,
    is_open_control_reader_error,
    labeled_native_control,
    native_control_template,
    native_gate_label_key,
    native_qpy_readable_payload,
    python_qft_base_header,
    python_variable_control_header,
    restore_native_gate,
)
from qbalance._qpy_scalar_arguments import (
    decode_scalar_argument,
    encode_scalar_argument,
    integer_scalar_record,
)
from qbalance._qpy_signed_ticks import (
    decode_classical_signed_ticks,
    decode_signed_ticks,
    encode_classical_signed_ticks,
    encode_signed_ticks,
)
from qbalance._qpy_sparse_observable import (
    DriftGenerators,
    pauli_evolution_for_native_qpy,
    sparse_observable_lengths,
)
from qbalance._qpy_vector_parameters import (
    conflicting_vector_roots,
    is_retained_vector_parameter,
    remap_operation,
    vector_parameter_decoder,
    vector_parameter_encoder,
)
from qbalance._qpy_wide_switch import (
    ambiguous_legacy_register_name,
    decode_clbit_condition,
    decode_legacy_register_condition,
    decode_legacy_register_reference,
    decode_wide_condition,
    decode_wide_switch,
    encode_wide_condition,
    encode_wide_switch,
    switch_case_scope,
)
from qbalance._warnings import warning_filter_lock
from qbalance.utils import (
    _circuit_schedule,
    _replace_control_flow_blocks,
    _unique_json_object,
    restore_circuit_schedule,
)

_ENCODING_KEY = "_qbalance_qpy_delays"
_ENCODING = "qbalance.delay.v1"
_SYMBOLIC_NAME = "qbalance_symbolic_delay"
_EXPRESSION_DELAY_NAME = "qbalance_expression_delay"
_REFLECTED_REPLAY = {1: 18, 3: 19, 4: 20, 18: 1, 19: 3, 20: 4}
_NANOSECONDS_PER_UNIT = {"ps": 1e-3, "ns": 1.0, "us": 1e3, "ms": 1e6, "s": 1e9}
_QPY_INTEGER_LIMIT = 1 << 63


def _is_encoding(value: Any) -> bool:
    return isinstance(value, dict) and value.get("format") == _ENCODING


def _restore_empty_label(operation: Any, kind: Any) -> Any:
    from qiskit.circuit import Instruction

    from qbalance._named_instructions import native_base_of_named_instruction

    if (
        not isinstance(operation, Instruction)
        or (
            native_base_of_named_instruction(operation) or operation.base_class
        ).__name__
        != kind
    ):
        raise ValueError("QBalance QPY empty label does not match its instruction")
    if operation.label == "":
        return operation
    restored = operation.to_mutable()
    restored.label = ""
    return restored


def _has_unsafe_complex_replay(value: Any, visiting: set[int] | None = None) -> bool:
    from qiskit import QuantumCircuit
    from qiskit.circuit import (
        AnnotatedOperation,
        Instruction,
        Parameter,
        ParameterExpression,
    )

    if isinstance(
        value, (tuple, list, QuantumCircuit, AnnotatedOperation, Instruction)
    ):
        return _has_unsafe_complex_graph(value, set() if visiting is None else visiting)
    if not isinstance(value, ParameterExpression) or isinstance(value, Parameter):
        return False
    # The Rust QPY reader reverses the components of complex replay operands.
    # Plain complex instruction arguments use a separate representation.
    return any(
        (isinstance(operand, complex) and operand.real != operand.imag)
        or _has_unsafe_complex_replay(operand, visiting)
        for entry in value._qpy_replay
        for operand in (entry.lhs, entry.rhs)
    )


def _has_unsafe_complex_graph(value: Any, visiting: set[int]) -> bool:
    from qiskit import QuantumCircuit
    from qiskit.circuit import (
        AnnotatedOperation,
        ControlFlowOp,
        ControlledGate,
        Gate,
        Instruction,
    )

    identity = id(value)
    if identity in visiting:
        return False
    visiting.add(identity)
    try:
        contains_replay = partial(_has_unsafe_complex_replay, visiting=visiting)
        if isinstance(value, (tuple, list)):
            return any(contains_replay(item) for item in value)
        if isinstance(value, QuantumCircuit):
            return contains_replay(value.global_phase) or any(
                contains_replay(entry.operation) for entry in value.data
            )
        if isinstance(value, AnnotatedOperation):
            return contains_replay(value.base_op)
        if isinstance(value, ControlFlowOp):
            return any(contains_replay(block) for block in value.blocks)
        if any(contains_replay(parameter) for parameter in value.params):
            return True
        if isinstance(value, ControlledGate) and contains_replay(value.base_gate):
            return True
        # Inspect definitions saved by QPY without expanding the lazy
        # decompositions of standard gates that are serialized by name.
        definition = (
            value.definition
            if type(value) in (Gate, Instruction)
            or not value.base_class.__module__.startswith("qiskit.")
            else value._definition
        )
        return contains_replay(definition)
    finally:
        visiting.remove(identity)


def _rewrite_definition(
    operation: Any, recurse: Callable[[Any], Any], *, stored: bool = False
) -> Any:
    # Open controlled gates wrap their stored, closed-control definition in X gates.
    definition = operation._definition if stored else operation.definition
    if definition is not None:
        rewritten = recurse(definition)
        if definition is not rewritten:
            operation = copy(operation) if stored else operation.copy()
            operation.definition = rewritten
    return operation


def _rewrite_operation(
    operation: Any,
    path: str,
    recurse: Callable[[str, Any], Any],
    transform: Callable[[str, Any], Any],
    prepare: Callable[[str, Any], Any] | None = None,
) -> Any:
    from qiskit.circuit import (
        AnnotatedOperation,
        ControlFlowOp,
        ControlledGate,
        Gate,
        Instruction,
    )

    if prepare is not None:
        operation = prepare(path, operation)
    original = operation
    kind = type(operation)
    if kind in (AnnotatedOperation, ControlledGate) or (
        isinstance(operation, ControlledGate) and needs_library_transport(operation)
    ):
        if kind is not AnnotatedOperation:
            operation = _rewrite_definition(
                operation, partial(recurse, f"{path}.definition"), stored=True
            )
        attribute = "base_op" if kind is AnnotatedOperation else "base_gate"
        base = getattr(operation, attribute)
        if base is not None:
            rewritten = _rewrite_operation(
                base, f"{path}.base", recurse, transform, prepare
            )
            if rewritten is not base:
                if operation is original:
                    operation = copy(operation)
                setattr(operation, attribute, rewritten)
    elif isinstance(operation, ControlFlowOp):
        if not path.endswith(".base"):
            blocks = operation.blocks
            rewritten_blocks = tuple(
                recurse(f"{path}.{index}", block) for index, block in enumerate(blocks)
            )
            if any(
                old is not new
                for old, new in zip(blocks, rewritten_blocks, strict=True)
            ):
                operation = _replace_control_flow_blocks(operation, rewritten_blocks)
                if operation.name != original.name:
                    operation.name = original.name
    elif needs_library_transport(operation):
        operation = _rewrite_definition(
            operation, partial(recurse, f"{path}.definition"), stored=True
        )
    elif kind in (Gate, Instruction) or (
        isinstance(operation, Instruction)
        and not operation.base_class.__module__.startswith("qiskit.")
    ):
        operation = _rewrite_definition(
            operation, partial(recurse, f"{path}.definition")
        )
    return transform(path, operation)


def _rewrite_operations(
    circuit: Any,
    recurse: Callable[[str, Any], Any],
    transform: Callable[[str, Any], Any],
    *,
    remap_phase: Callable[[Any], Any] | None = None,
    prepare: Callable[[str, Any], Any] | None = None,
    remap_clbits: Callable[[str, tuple[Any, ...]], tuple[Any, ...]] | None = None,
) -> Any:
    rewritten_entries = []
    changed = False
    for index, entry in enumerate(circuit.data):
        original = entry.operation
        path = str(index)
        operation = _rewrite_operation(original, path, recurse, transform, prepare)
        if operation is not original:
            changed = True
            clbits = (
                entry.clbits
                if remap_clbits is None
                else remap_clbits(path, entry.clbits)
            )
            entry = entry.replace(operation=operation, clbits=clbits)
        rewritten_entries.append(entry)
    phase = circuit.global_phase if remap_phase is not None else None
    rewritten_phase = remap_phase(phase) if remap_phase is not None else phase
    if not changed and rewritten_phase is phase:
        return circuit
    # Rebuild the operation list instead of replacing a Qiskit control-flow
    # entry in place. Its circuit data maintains a separate block table.
    result = circuit.copy_empty_like()
    if rewritten_phase is not phase:
        result.global_phase = rewritten_phase
    for entry in rewritten_entries:
        result.append(entry, copy=False)
    return result


def _duration_expression(magnitude: float, unit: str) -> Any:
    from qiskit.circuit import Duration
    from qiskit.circuit.classical import expr

    nanoseconds = magnitude * _NANOSECONDS_PER_UNIT[unit]
    if math.isfinite(nanoseconds) and (nanoseconds != 0 or magnitude == 0):
        # Qiskit converts the unit literal to ticks before multiplying it.
        # Using the same unit for equivalent inputs avoids inconsistent
        # floating-point rounding from converting each physical literal.
        return expr.mul(Duration.ns(1), nanoseconds)

    # Keep the original magnitude if scaling to nanoseconds would lose it.
    factory = getattr(Duration, unit, None)
    if factory is not None:
        return expr.lift(factory(magnitude))
    # Qiskit 2.0 has no literal picosecond type.
    return expr.mul(expr.mul(Duration.ns(1), magnitude), _NANOSECONDS_PER_UNIT[unit])


def _restore_delay_magnitude(magnitude: Any, unit: str) -> Any:
    from qiskit.circuit import Delay

    if type(magnitude) is int and unit in _NANOSECONDS_PER_UNIT:
        # Recent constructors coerce physical integers to binary64. The
        # duration setter can retain the exact integer already in the artifact.
        delay = Delay(0, unit)
        delay.duration = magnitude
        return delay
    return Delay(magnitude, unit)


def _box_float_carrier(value: float, unit: str) -> tuple[Any, str]:
    if unit != "dt":
        return value, unit
    from qiskit.circuit import Duration
    from qiskit.circuit.classical import expr

    return expr.mul(Duration.dt(1), value), "expr"


def _fractional_tick_duration(value: Any) -> Any:
    if (
        type(value) is float
        and math.isfinite(value)
        and value > 0
        and not value.is_integer()
    ):
        return _box_float_carrier(value, "dt")[0]
    return None


def _rewrite_literal_argument(
    value: Any,
    path: str,
    rewrite_circuit: Callable[[str, Any], Any],
    rewrite_scalar: Callable[[str, Any], Any] | None = None,
    *,
    rewrite_sequence: Callable[[str, Any], Any] | None = None,
) -> Any:
    from qiskit import QuantumCircuit

    if isinstance(value, QuantumCircuit):
        return rewrite_circuit(path, value)
    if isinstance(value, tuple) or type(value) is list:
        rewritten = tuple(
            _rewrite_literal_argument(
                item,
                f"{path}.{index}",
                rewrite_circuit,
                rewrite_scalar,
                rewrite_sequence=rewrite_sequence,
            )
            for index, item in enumerate(value)
        )
        if any(a is not b for a, b in zip(value, rewritten, strict=True)):
            value = list(rewritten) if type(value) is list else rewritten
        if rewrite_sequence is not None:
            return rewrite_sequence(path, value)
    elif rewrite_scalar is not None:
        return rewrite_scalar(path, value)
    return value


def _rewrite_instruction_circuits(
    operation: Any, path: str, rewrite_circuit: Callable[[str, Any], Any]
) -> Any:
    positions = count()
    return remap_operation(
        operation,
        lambda value: _rewrite_literal_argument(
            value, f"{path}.params.{next(positions)}", rewrite_circuit
        ),
    )


def _encode_operations(
    circuit: Any,
    fingerprint: bool,
    native_version: int | None,
    *,
    register_rng: Callable[[Any], int],
    loop_binders: frozenset[Any] = frozenset(),
    ancestors: frozenset[int] = frozenset(),
) -> tuple[Any, dict[str, Any]]:
    from qiskit import QuantumCircuit
    from qiskit.circuit import (
        BoxOp,
        ClassicalRegister,
        Clbit,
        ControlFlowOp,
        ControlledGate,
        Delay,
        Duration,
        ForLoopOp,
        Gate,
        IfElseOp,
        Instruction,
        ParameterExpression,
        Store,
        SwitchCaseOp,
        WhileLoopOp,
    )
    from qiskit.circuit.classical import expr
    from qiskit.circuit.library import MCMTGate, PauliEvolutionGate, QFTGate
    from qiskit.circuit.parametervector import ParameterVectorElement

    from qbalance._qpy_ancillas import encode_ancillas

    if id(circuit) in ancestors:
        raise ValueError("Cannot export a cyclic QPY circuit graph")
    ancestors = ancestors | {id(circuit)}
    records: dict[str, Any] = {}
    box_durations: dict[str, int | dict[str, Any]] = {}
    box_signed_ticks: dict[str, dict[str, int]] = {}
    box_fractional_ticks: dict[str, float | dict[str, Any]] = {}
    box_float_durations: dict[str, dict[str, Any]] = {}
    classical_signed_ticks: dict[str, dict[str, int]] = {}
    wide_conditions: dict[str, int] = {}
    clbit_conditions: dict[str, str] = {}
    legacy_register_references: dict[str, int | None] = {}
    wide_switches: dict[str, dict[str, Any]] = {}
    annotated_controls: dict[str, list[list[int]]] = {}
    annotated_powers: dict[str, dict[str, int | list[Any]]] = {}
    integer_powers: dict[str, dict[str, int | list[Any]]] = {}
    scalar_powers: dict[str, dict[str, int | list[Any]]] = {}
    switch_wire_clbits: dict[str, tuple[Any, ...]] = {}
    open_cx_labels: dict[str, str] = {}
    control_labels: dict[str, dict[str, str | int]] = {}
    loops: dict[str, Any] = {}
    loop_indices: dict[str, dict[str, list[Any]]] = {}
    library_instructions: dict[str, Any] = {}
    library_labels: dict[str, dict[str, str | None]] = {}
    pauli_integer_times: dict[str, int] = {}
    empty_labels: dict[str, str] = {}
    instruction_names: dict[str, dict[str, str]] = {}
    circuit_arguments: list[str] = []
    list_arguments: list[str] = []
    scalar_arguments: dict[str, list[Any]] = {}
    children: dict[str, Any] = {}
    # QPY v18 identifies vector table rows by root alone. Preserve conflicting
    # descriptors while leaving the standalone parameters' UUIDs intact.
    split_roots, scoped_roots = (
        conflicting_vector_roots(circuit) if native_version == 18 else (set(), set())
    )
    remap_vector_parameter, vector_parameters, vector_uses = vector_parameter_encoder(
        loop_binders, split_roots, scoped_roots
    )
    native_loops = native_version in (17, 18)
    legacy_registers = native_version is None or native_version < 18
    validate_replay = native_loops and not fingerprint

    def remap_parameter(value: Any, path: str) -> Any:
        if validate_replay and _has_unsafe_complex_replay(value):
            raise ValueError(
                "Cannot export a complex parameter expression with native QPY "
                "because the reader swaps its real and imaginary components"
            )
        return remap_vector_parameter(value, path)

    def uses_loop_carrier(operation: Any) -> bool:
        return type(operation) is ForLoopOp and (
            native_loops
            or is_retained_vector_parameter(operation.params[1])
            or (
                isinstance(operation.params[1], ParameterVectorElement)
                and operation.params[1] in loop_binders
            )
        )

    def encode_child(key: str, child: Any, *, opaque_argument: bool = False) -> Any:
        child_binders = loop_binders
        literal_argument = ".params." in key
        index, _, path = key.partition(".")
        if opaque_argument:
            # A circuit argument can be wrapped in a literal tuple before
            # the loop writer substitutes its binder. Transport retained
            # vector elements inside that argument independently.
            child_binders = frozenset()
        elif path == "0":
            parent = circuit.data[int(index)].operation
            if uses_loop_carrier(parent):
                binder = parent.params[1]
                child_binders = (child_binders - {binder}) | {binder}
        rewritten, details = _encode_operations(
            child,
            fingerprint,
            native_version,
            register_rng=register_rng,
            loop_binders=child_binders,
            ancestors=ancestors,
        )
        # Qiskit's Rust QPY writer does not keep metadata on control-flow
        # block bodies. Put the restoration data in the parent program.
        if child.metadata:
            details["metadata"] = child.metadata
        if literal_argument or (
            native_loops and (path.isdecimal() or key.endswith(".definition"))
        ):
            details["name"] = child.name
        if (schedule := _circuit_schedule(child)) is not None:
            details["schedule"] = schedule
        if details:
            children[key] = details
        return rewritten

    def encode_scalar(
        path: str, value: Any, *, generic_instruction: bool, argument_path: str
    ) -> Any:
        carrier, record = encode_scalar_argument(
            value,
            rust_writer=native_loops,
            wide_integers=generic_instruction,
            legacy_registers=legacy_registers and generic_instruction,
            direct_argument=generic_instruction and path == argument_path,
            numeric_gate=not generic_instruction,
            fingerprint=fingerprint,
        )
        if record is not None:
            scalar_arguments[path] = record
        return carrier

    def encode_sequence(path: str, value: Any) -> Any:
        if type(value) is list:
            # Preserve the list shape while using the native tuple record.
            list_arguments.append(path)
            return tuple(value)
        return value

    def prepare_operation(index: str, operation: Any) -> Any:
        if type(operation) is MCMTGate or (
            native_version is None
            and index.endswith(".base")
            and type(operation) is QFTGate
        ):
            # Synthesize a lazy MCMT from its original base gate before that
            # gate becomes a QPY carrier. The Python reader needs an early
            # QFT carrier because annotated bases have no operands.
            operation, library_instructions[index] = encode_library_instruction(
                operation, register_rng, fingerprint=fingerprint
            )
        if type(operation) is SwitchCaseOp and index.isdecimal():
            if native_version is None:
                # Record literal positions in the selector before wide case lowering.
                operation, signed_ticks = encode_classical_signed_ticks(operation)
                if signed_ticks:
                    classical_signed_ticks[index] = signed_ticks
            entry = circuit.data[int(index)]
            operation, record, clbits = encode_wide_switch(operation, entry)
            if record is not None:
                wide_switches[index] = record
                switch_wire_clbits[index] = clbits
        operation, powers, native_integers, native_scalars = encode_annotated_powers(
            operation
        )
        if powers:
            annotated_powers[index] = powers
        if native_integers:
            integer_powers[index] = native_integers
        if native_scalars:
            scalar_powers[index] = native_scalars
        return operation

    def encode(index: str, operation: Any) -> Any:
        operation, control_records = encode_annotated_controls(operation)
        if control_records:
            annotated_controls[index] = control_records
        literal_library_arguments = has_literal_library_arguments(operation)
        if literal_library_arguments:
            # Expose the carrier's literal arguments before recursively
            # visiting their scalar values and parameter expressions.
            operation, library_instructions[index] = encode_library_instruction(
                operation, register_rng, fingerprint=fingerprint
            )
        if isinstance(operation, Instruction) and not isinstance(
            operation, ControlFlowOp
        ):
            parameters = operation.params
            wrap_circuits = (
                native_loops
                and not fingerprint
                and parameters
                and all(
                    parameter is None or isinstance(parameter, QuantumCircuit)
                    for parameter in parameters
                )
            )
            positions = count()

            def encode_argument(value: Any) -> Any:
                key = f"{index}.params.{next(positions)}"

                def encode_literal(child_key: str, child: Any) -> Any:
                    return encode_child(
                        child_key,
                        child,
                        opaque_argument=bool(wrap_circuits) or child_key != key,
                    )

                value = _rewrite_literal_argument(
                    remap_parameter(value, key),
                    key,
                    encode_literal,
                    (
                        partial(
                            encode_scalar,
                            generic_instruction=type(operation) is Instruction,
                            argument_path=key,
                        )
                        if type(operation) in (Gate, Instruction)
                        else None
                    ),
                    rewrite_sequence=(
                        encode_sequence if type(operation) is Instruction else None
                    ),
                )
                if wrap_circuits and isinstance(value, QuantumCircuit):
                    # Rust otherwise loads the entire list as control-flow blocks.
                    circuit_arguments.append(key)
                    return (value,)
                return value

            operation = remap_operation(operation, encode_argument)
        if literal_library_arguments:
            return operation
        if needs_library_transport(operation):
            carrier, record = encode_library_instruction(
                operation, register_rng, fingerprint=fingerprint
            )
            library_instructions[index] = record
            return carrier
        library_label = library_label_record(operation, rust_writer=native_loops)
        operation, instruction_name = encode_instruction_name(operation)
        if instruction_name is not None:
            instruction_names[index] = instruction_name
        if (
            isinstance(operation, Instruction)
            and not isinstance(operation, Delay)
            and operation.label == ""
            and index not in wide_switches
            and (library_label is None or "label" not in library_label)
        ):
            # Native QPY gives an explicit empty label and a missing label
            # the same zero-length field.
            empty_labels[index] = operation.base_class.__name__
        if type(operation) is PauliEvolutionGate:
            if type(time := operation.time) is int:
                try:
                    wire_time = float(time)
                except OverflowError as error:
                    raise ValueError(
                        "QPY cannot preserve the integer Pauli evolution time"
                    ) from error
                if wire_time != time:
                    raise ValueError(
                        "QPY cannot preserve the integer Pauli evolution time"
                    )
                # Native QPY readers accept a floating-point evolution time.
                pauli_integer_times[index] = time
                operation = copy(operation)
                operation.time = wire_time
            return pauli_evolution_for_native_qpy(operation)
        if library_label is not None:
            library_labels[index] = library_label
        wrapped = index.endswith(".base")
        if wrapped and isinstance(operation, ControlFlowOp):
            if native_version is not None:
                raise ValueError(
                    "Rust QPY cannot serialize a wrapped control-flow operation"
                )
            return operation
        if native_version is None and type(operation) in (IfElseOp, Store, WhileLoopOp):
            operation, signed_ticks = encode_classical_signed_ticks(operation)
            if signed_ticks:
                classical_signed_ticks[index] = signed_ticks
        if (
            legacy_registers
            and type(operation) is SwitchCaseOp
            and isinstance(operation.target, ClassicalRegister)
            and ambiguous_legacy_register_name(operation.target.name)
        ):
            legacy_register_references[index] = None
            operation = copy(operation)
            operation.target = expr.lift(operation.target)
            return operation
        if type(operation) in (IfElseOp, WhileLoopOp) and isinstance(
            operation.condition, tuple
        ):
            register, value = operation.condition
            if (
                isinstance(register, Clbit)
                and isinstance(value, Integral)
                and value not in (0, 1)
            ):
                # Legacy Clbit comparisons use the integer's truth value.
                # Native QPY either drops the integer or enforces a signed limit.
                clbit_conditions[index] = hex(int(value))
                operation = copy(operation)
                operation.condition = (register, True)
                return operation
            if isinstance(register, ClassicalRegister) and isinstance(value, Integral):
                comparison = int(value)
                if comparison >= 1 << 63:
                    # Compare bit by bit to avoid signed literal limits.
                    wide_conditions[index] = comparison
                    operation = copy(operation)
                    operation.condition = encode_wide_condition(register, comparison)
                    return operation
                if (
                    comparison >= 0
                    and legacy_registers
                    and ambiguous_legacy_register_name(register.name)
                ):
                    # Older tuple encodings use NUL to tag a clbit. Typed
                    # expressions carry the register kind in a separate field.
                    legacy_register_references[index] = comparison
                    operation = copy(operation)
                    operation.condition = expr.lift_legacy_condition(
                        (register, comparison)
                    )
                    return operation
        if type(operation) is ForLoopOp:
            operation, indices = encode_loop_indices(operation)
            if indices:
                loop_indices[index] = indices
        if not fingerprint and uses_loop_carrier(operation):
            operation, loop = encode_loop_parameter(operation)
            if loop is not None:
                if not native_loops:
                    loop["python_writer"] = True
                loops[index] = loop
            return operation
        if (
            not fingerprint
            and native_version in (17, 18)
            and isinstance(operation, ControlledGate)
            and operation.label
        ):
            template = native_control_template(operation)
            if template is not None and type(operation) is template.base_class:
                gate = template.base_class.__name__
                state = operation.ctrl_state
                if state != template.ctrl_state or gate == "C4XGate":
                    # The Rust reader labels these gates before making them mutable.
                    if gate == "CXGate":
                        open_cx_labels[index] = operation.label
                    else:
                        control_labels[index] = {
                            "gate": gate,
                            "state": state,
                            "label": operation.label,
                        }
                    # A closed C4X singleton would serialize as a generic gate.
                    carrier = operation.to_mutable()
                    carrier.label = None
                    return carrier
        if (
            native_version is None
            and type(operation) is BoxOp
            and isinstance(operation.duration, expr.Expr)
        ):
            duration, signed_ticks = encode_signed_ticks(operation.duration)
            if signed_ticks:
                box_signed_ticks[index] = signed_ticks
                operation = copy(operation)
                operation.duration = duration
        if (
            type(operation) is BoxOp
            and operation.unit == "dt"
            and isinstance(operation.duration, (float, np.floating))
        ):
            ticks, scalar = encode_scalar_argument(operation.duration, rust_writer=True)
            duration = _fractional_tick_duration(ticks)
            if duration is not None:
                # The Rust reader rebuilds bare numeric dt durations as integers.
                box_fractional_ticks[index] = (
                    ticks if scalar is None else {"value": ticks, "scalar": scalar}
                )
                operation = copy(operation)
                operation.duration, operation.unit = duration, "expr"
                return operation
        if type(operation) is BoxOp and (
            isinstance(operation.duration, np.floating)
            or (
                native_loops
                and operation.unit == "dt"
                and type(operation.duration) is float
            )
        ):
            value, scalar = encode_scalar_argument(
                operation.duration, rust_writer=True, numeric_gate=True
            )
            if (
                native_loops
                and operation.unit == "dt"
                and type(value) is float
                and not math.isfinite(value)
            ):
                raise ValueError("Box duration needs a finite QPY tick carrier")
            if type(value) is float and math.isfinite(value):
                box_float_durations[index] = {
                    "unit": operation.unit,
                    "value": value,
                    "scalar": scalar,
                }
                operation = copy(operation)
                operation.duration, operation.unit = _box_float_carrier(
                    value, operation.unit
                )
                return operation
        if type(operation) is BoxOp and isinstance(operation.duration, Integral):
            magnitude = int(operation.duration)
            in_range = -_QPY_INTEGER_LIMIT <= magnitude < _QPY_INTEGER_LIMIT
            if operation.unit == "dt":
                if not in_range:
                    raise ValueError("Box duration exceeds the QPY tick range")
                needs_expression = native_loops and abs(magnitude) > 1 << 53
                numpy_integer = isinstance(operation.duration, np.integer)
                if needs_expression or numpy_integer:
                    box_durations[index] = (
                        {
                            "ticks": magnitude,
                            "scalar": integer_scalar_record(operation.duration),
                        }
                        if numpy_integer
                        else magnitude
                    )
                    operation = copy(operation)
                    if needs_expression:
                        # A duration expression keeps signed ticks exact.
                        operation.duration = expr.lift(Duration.dt(magnitude))
                        operation.unit = "expr"
                    else:
                        operation.duration = magnitude
                    return operation
            elif operation.unit in _NANOSECONDS_PER_UNIT and (
                isinstance(operation.duration, np.integer)
                or (type(operation.duration) is int and (native_loops or not in_range))
            ):
                scalar = integer_scalar_record(operation.duration)
                try:
                    value = float(magnitude)
                except OverflowError as error:
                    raise ValueError(
                        "Box duration needs a finite QPY physical-time carrier"
                    ) from error
                box_float_durations[index] = {
                    "unit": operation.unit,
                    "value": value,
                    "scalar": scalar,
                }
                operation = copy(operation)
                operation.duration = value
                return operation
        if not isinstance(operation, Delay):
            return operation
        unit, magnitude, label = operation.unit, operation.duration, operation.label
        if (
            unit == "dt"
            and isinstance(magnitude, Integral)
            and not -_QPY_INTEGER_LIMIT <= int(magnitude) < _QPY_INTEGER_LIMIT
        ):
            raise ValueError("Delay duration exceeds the QPY tick range")
        if unit == "expr" and native_version is None:
            magnitude, signed_ticks = encode_signed_ticks(magnitude)
            if signed_ticks:
                records[index] = {
                    "unit": unit,
                    "label": label,
                    "signed_ticks": signed_ticks,
                }
                operation = copy(operation)
                operation.duration = magnitude
        if wrapped and unit == "expr":
            # A constant duration expression needs a circuit context in the
            # legacy writer. Capture any stretches used by the expression.
            records.setdefault(index, {"unit": unit, "label": label})
            captures = tuple(dict.fromkeys(expr.iter_identifiers(magnitude)))
            body = QuantumCircuit(1, name=_EXPRESSION_DELAY_NAME, captures=captures)
            body.append(Delay(magnitude), [0])
            container = Instruction(_EXPRESSION_DELAY_NAME, 1, 0, [], label=label)
            container.definition = body
            return container
        physical_unit = unit in _NANOSECONDS_PER_UNIT
        scalar = None
        if physical_unit and isinstance(magnitude, np.floating):
            magnitude, scalar = encode_scalar_argument(
                magnitude, rust_writer=True, numeric_gate=True
            )
        if isinstance(magnitude, ParameterExpression) or (wrapped and physical_unit):
            # Store symbolic durations and wrapped physical units as primitive
            # instruction parameters to preserve their values and identities.
            record = records[index] = {"unit": unit, "label": label}
            if isinstance(magnitude, Integral):
                # The native writer may narrow a numeric carrier to binary64.
                magnitude, scalar = encode_scalar_argument(
                    int(magnitude), rust_writer=native_loops, numeric_gate=True
                )
            if scalar is not None:
                record["scalar"] = scalar
                if fingerprint:
                    operation = copy(operation)
                    operation.duration = magnitude
            if fingerprint:
                # QPY assigns fresh names to generic instructions on each dump.
                # Keep the native delay and include its metadata in the hash.
                return operation
            return Instruction(_SYMBOLIC_NAME, 1, 0, [magnitude, unit], label=label)
        if physical_unit:
            record = records[index] = {
                "unit": unit,
                "magnitude": (
                    int(magnitude)
                    if isinstance(magnitude, Integral)
                    else float(magnitude)
                ),
                "label": label,
            }
            if scalar is not None:
                record["scalar"] = scalar
            return Delay(_duration_expression(float(magnitude), unit))
        if label is not None:
            records.setdefault(index, {"unit": unit, "label": label})
        return operation

    rewritten = _rewrite_operations(
        circuit,
        encode_child,
        encode,
        remap_phase=partial(remap_parameter, path="phase"),
        prepare=prepare_operation,
        remap_clbits=lambda index, clbits: switch_wire_clbits.get(index, clbits),
    )
    encoded, ancillas = encode_ancillas(
        rewritten, native_registers=native_version is not None and native_version >= 18
    )
    details: dict[str, Any] = {}
    if ancillas is not None:
        details["ancillas"] = ancillas
    if records:
        details["instructions"] = records
    if box_durations:
        details["box_durations"] = box_durations
    if box_signed_ticks:
        details["box_signed_ticks"] = box_signed_ticks
    if box_fractional_ticks:
        details["box_fractional_ticks"] = box_fractional_ticks
    if box_float_durations:
        details["box_float_durations"] = box_float_durations
    if classical_signed_ticks:
        details["classical_signed_ticks"] = classical_signed_ticks
    if wide_conditions:
        details["wide_conditions"] = wide_conditions
    if clbit_conditions:
        details["clbit_conditions"] = clbit_conditions
    if legacy_register_references:
        details["legacy_register_references"] = legacy_register_references
    if wide_switches:
        details["wide_switches"] = wide_switches
    if annotated_controls:
        details["annotated_controls"] = annotated_controls
    if annotated_powers:
        details["annotated_powers"] = annotated_powers
    if integer_powers:
        details["integer_powers"] = integer_powers
    if scalar_powers:
        details["scalar_powers"] = scalar_powers
    if open_cx_labels:
        details["open_cx_labels"] = open_cx_labels
    if control_labels:
        details["control_labels"] = control_labels
    if loops:
        details["loop_parameters"] = loops
    if loop_indices:
        details["loop_indices"] = loop_indices
    if library_instructions:
        details["library_instructions"] = library_instructions
    if library_labels:
        details["library_labels"] = library_labels
    if pauli_integer_times:
        details["pauli_integer_times"] = pauli_integer_times
    if empty_labels:
        details["empty_labels"] = empty_labels
    if instruction_names:
        details["instruction_names"] = instruction_names
    if circuit_arguments:
        details["circuit_arguments"] = circuit_arguments
    if list_arguments:
        details["list_arguments"] = list_arguments
    if scalar_arguments:
        details["scalar_arguments"] = scalar_arguments
    if vector_parameters:
        details["vector_parameters"] = dict(sorted(vector_parameters.items()))
    if vector_uses:
        details["vector_parameter_uses"] = {
            path: dict(sorted(records.items()))
            for path, records in sorted(vector_uses.items())
        }
    if children:
        details["children"] = children
    return encoded, details


def _encode_circuit(
    circuit: Any,
    *,
    fingerprint: bool,
    native_version: int | None,
    preserve_top_level_schedule: bool,
    bundle_rng_ids: dict[int, int] | None = None,
) -> Any:
    if not hasattr(circuit, "metadata") or not hasattr(circuit, "data"):
        return circuit
    from qiskit import QuantumCircuit

    if not isinstance(circuit, QuantumCircuit):
        return circuit

    rng_ids = {} if bundle_rng_ids is None else bundle_rng_ids
    uses_bundle_rng = False

    def register_rng(generator: Any) -> int:
        nonlocal uses_bundle_rng
        uses_bundle_rng = bundle_rng_ids is not None
        return rng_ids.setdefault(id(generator), len(rng_ids))

    encoded, details = _encode_operations(
        circuit, fingerprint, native_version, register_rng=register_rng
    )
    if (
        preserve_top_level_schedule
        and (schedule := _circuit_schedule(circuit)) is not None
    ):
        details["schedule"] = schedule
    if uses_bundle_rng:
        details["qdrift_rng_scope"] = "bundle"
    user_metadata = circuit.metadata.get(_ENCODING_KEY)
    if details or _is_encoding(user_metadata):
        if encoded is circuit:
            encoded = circuit.copy()
        encoding = {"format": _ENCODING, **details}
        if _ENCODING_KEY in circuit.metadata:
            encoding["user_metadata"] = user_metadata
        encoded.metadata = {**encoded.metadata, _ENCODING_KEY: encoding}
    if encoded.metadata and not fingerprint:
        # Validate the emitted keys, including metadata carried for child circuits.
        json.loads(
            json.dumps(encoded.metadata),
            object_pairs_hook=partial(
                _unique_json_object, description="QPY circuit metadata"
            ),
        )
    return encoded


def _decode_operations(
    circuit: Any,
    encoding: Any,
    restore_loops: bool,
    generators: DriftGenerators,
    loop_aliases: LoopParameterAliases | None = None,
) -> Any:
    from qiskit import QuantumCircuit
    from qiskit.circuit import (
        BoxOp,
        ControlFlowOp,
        Delay,
        Duration,
        IfElseOp,
        Instruction,
        SwitchCaseOp,
        WhileLoopOp,
    )
    from qiskit.circuit.classical import expr
    from qiskit.circuit.library import PauliEvolutionGate

    if not isinstance(encoding, dict):
        raise ValueError("Invalid QBalance QPY delay encoding")
    records = encoding.get("instructions", {})
    box_durations = encoding.get("box_durations", {})
    box_signed_ticks = encoding.get("box_signed_ticks", {})
    box_fractional_ticks = encoding.get("box_fractional_ticks", {})
    box_float_durations = encoding.get("box_float_durations", {})
    classical_signed_ticks = encoding.get("classical_signed_ticks", {})
    wide_conditions = encoding.get("wide_conditions", {})
    clbit_conditions = encoding.get("clbit_conditions", {})
    legacy_register_references = encoding.get("legacy_register_references", {})
    wide_switches = encoding.get("wide_switches", {})
    annotated_controls = encoding.get("annotated_controls", {})
    annotated_powers = encoding.get("annotated_powers", {})
    integer_powers = encoding.get("integer_powers", {})
    scalar_powers = encoding.get("scalar_powers", {})
    children = encoding.get("children", {})
    loops = encoding.get("loop_parameters", {})
    loop_indices = encoding.get("loop_indices", {})
    open_cx_labels = encoding.get("open_cx_labels", {})
    control_labels = encoding.get("control_labels", {})
    library_instructions = encoding.get("library_instructions", {})
    library_labels = encoding.get("library_labels", {})
    pauli_integer_times = encoding.get("pauli_integer_times", {})
    empty_labels = encoding.get("empty_labels", {})
    instruction_names = encoding.get("instruction_names", {})
    circuit_arguments = encoding.get("circuit_arguments", [])
    list_arguments = encoding.get("list_arguments", [])
    scalar_arguments = encoding.get("scalar_arguments", {})
    vector_parameters = encoding.get("vector_parameters", {})
    vector_uses = encoding.get("vector_parameter_uses", {})
    if not isinstance(records, dict) or not isinstance(children, dict):
        raise ValueError("Invalid QBalance QPY delay instructions")
    if (
        not isinstance(box_durations, dict)
        or not isinstance(box_signed_ticks, dict)
        or not isinstance(box_fractional_ticks, dict)
        or not isinstance(box_float_durations, dict)
        or box_durations.keys() & box_signed_ticks.keys()
        or box_fractional_ticks.keys()
        & (box_durations.keys() | box_signed_ticks.keys())
        or box_float_durations.keys()
        & (box_durations.keys() | box_signed_ticks.keys() | box_fractional_ticks.keys())
    ):
        raise ValueError("Invalid QBalance QPY box durations")
    if (
        not isinstance(wide_conditions, dict)
        or not isinstance(legacy_register_references, dict)
        or not isinstance(clbit_conditions, dict)
        or wide_conditions.keys() & legacy_register_references.keys()
        or clbit_conditions.keys()
        & (wide_conditions.keys() | legacy_register_references.keys())
    ):
        raise ValueError("Invalid QBalance QPY condition references")
    if not isinstance(classical_signed_ticks, dict) or classical_signed_ticks.keys() & (
        wide_conditions.keys()
        | legacy_register_references.keys()
        | clbit_conditions.keys()
    ):
        raise ValueError("Invalid QBalance QPY classical signed ticks")
    if not isinstance(wide_switches, dict):
        raise ValueError("Invalid QBalance QPY wide switches")
    if not isinstance(annotated_controls, dict):
        raise ValueError("Invalid QBalance QPY annotated controls")
    if (
        not isinstance(annotated_powers, dict)
        or not isinstance(integer_powers, dict)
        or not isinstance(scalar_powers, dict)
        or annotated_powers.keys() & integer_powers.keys()
        or scalar_powers.keys() & (annotated_powers.keys() | integer_powers.keys())
    ):
        raise ValueError("Invalid QBalance QPY annotated powers")
    native_powers = integer_powers | scalar_powers
    if not isinstance(loops, dict):
        raise ValueError("Invalid QBalance QPY loop parameters")
    if not isinstance(loop_indices, dict):
        raise ValueError("Invalid QBalance QPY loop indices")
    if not isinstance(library_instructions, dict):
        raise ValueError("Invalid QBalance QPY library instructions")
    if not isinstance(library_labels, dict):
        raise ValueError("Invalid QBalance QPY library labels")
    if not isinstance(pauli_integer_times, dict):
        raise ValueError("Invalid QBalance QPY Pauli evolution times")
    if not isinstance(empty_labels, dict):
        raise ValueError("Invalid QBalance QPY empty labels")
    if not isinstance(instruction_names, dict):
        raise ValueError("Invalid QBalance QPY instruction names")
    if not isinstance(scalar_arguments, dict):
        raise ValueError("Invalid QBalance QPY instruction scalars")
    if (
        not isinstance(circuit_arguments, list)
        or not all(isinstance(path, str) for path in circuit_arguments)
        or len(circuit_arguments) != len(set(circuit_arguments))
    ):
        raise ValueError("Invalid QBalance QPY circuit arguments")
    if (
        not isinstance(list_arguments, list)
        or not all(isinstance(path, str) for path in list_arguments)
        or len(list_arguments) != len(set(list_arguments))
    ):
        raise ValueError("Invalid QBalance QPY list arguments")
    if not isinstance(open_cx_labels, dict):
        raise ValueError("Invalid QBalance QPY open CX labels")
    if not isinstance(control_labels, dict) or control_labels.keys() & open_cx_labels:
        raise ValueError("Invalid QBalance QPY controlled gate labels")
    native_labels = {
        **{
            path: {"gate": "CXGate", "state": 0, "label": label}
            for path, label in open_cx_labels.items()
        },
        **control_labels,
    }
    unrestored = set(records)
    unrestored_boxes = (
        set(box_durations)
        | set(box_signed_ticks)
        | set(box_fractional_ticks)
        | set(box_float_durations)
    )
    unrestored_conditions = (
        wide_conditions.keys()
        | legacy_register_references.keys()
        | clbit_conditions.keys()
    )
    unrestored_classical_ticks = set(classical_signed_ticks)
    unrestored_wide_switches = set(wide_switches)
    unrestored_annotations = set(annotated_controls)
    unrestored_powers = annotated_powers.keys() | native_powers.keys()
    switch_extra_clbits: dict[str, int] = {}
    missing_children = set(children)
    unrestored_loops = set(loops)
    unrestored_loop_indices = set(loop_indices)
    unrestored_controls = set(native_labels)
    unrestored_library = set(library_instructions)
    unrestored_library_labels = set(library_labels)
    unrestored_pauli_times = set(pauli_integer_times)
    unrestored_empty_labels = set(empty_labels)
    unrestored_names = set(instruction_names)
    unrestored_circuits = set(circuit_arguments)
    unrestored_lists = set(list_arguments)
    unrestored_scalars = set(scalar_arguments)
    has_vector_records = bool(vector_parameters or vector_uses)
    active_aliases = {} if loop_aliases is None else loop_aliases
    remap_parameter, unrestored_parameters, unrestored_vector_uses = (
        vector_parameter_decoder(
            vector_parameters,
            vector_uses,
            circuit.parameters if has_vector_records else (),
            active_aliases,
        )
    )

    def should_restore_loop(record: Any) -> bool:
        return restore_loops or (
            isinstance(record, dict) and record.get("python_writer") is True
        )

    def decode_child(key: str, child: Any) -> Any:
        if key not in children:
            return child
        missing_children.remove(key)
        aliases = active_aliases
        index, _, arm = key.partition(".")
        if arm == "0" and index in loops:
            loop = loops[index]
            alias_key, original = loop_parameter_alias(
                circuit.data[int(index)].operation, loop
            )
            aliases = {**aliases, alias_key: (original, should_restore_loop(loop))}
        return _decode_operations(
            child, children[key], restore_loops, generators, aliases
        )

    def decode_scalar(path: str, value: Any) -> Any:
        if path not in scalar_arguments:
            return value
        unrestored_scalars.remove(path)
        return decode_scalar_argument(value, scalar_arguments[path])

    def decode_sequence(path: str, value: Any) -> Any:
        if path in unrestored_scalars:
            return decode_scalar(path, value)
        if path not in unrestored_lists:
            return value
        if type(value) is not tuple:
            raise ValueError(
                "QBalance QPY list argument does not match its instruction"
            )
        unrestored_lists.remove(path)
        return list(value)

    def decode(index: str, operation: Any) -> Any:
        if index in annotated_controls:
            unrestored_annotations.remove(index)
            operation = decode_annotated_controls(operation, annotated_controls[index])
        if index in native_powers:
            unrestored_powers.remove(index)
            operation = decode_annotated_powers(
                operation, native_powers[index], opaque=False
            )
        if isinstance(operation, Instruction) and not isinstance(
            operation, ControlFlowOp
        ):
            positions = count()

            def decode_argument(value: Any) -> Any:
                key = f"{index}.params.{next(positions)}"
                if key in unrestored_circuits:
                    if (
                        not isinstance(value, tuple)
                        or len(value) != 1
                        or not isinstance(value[0], QuantumCircuit)
                    ):
                        raise ValueError(
                            "QBalance QPY circuit argument does not match its instruction"
                        )
                    value = value[0]
                    unrestored_circuits.remove(key)
                return _rewrite_literal_argument(
                    remap_parameter(value, key) if has_vector_records else value,
                    key,
                    decode_child,
                    decode_scalar if scalar_arguments else None,
                    rewrite_sequence=(
                        decode_sequence
                        if scalar_arguments
                        or (type(operation) is Instruction and list_arguments)
                        else None
                    ),
                )

            operation = remap_operation(operation, decode_argument)
        if index in annotated_powers:
            unrestored_powers.remove(index)
            operation = decode_annotated_powers(operation, annotated_powers[index])
        if index in library_instructions:
            unrestored_library.remove(index)
            return decode_library_instruction(
                operation, library_instructions[index], generators
            )
        if index in loops:
            unrestored_loops.remove(index)
            loop = loops[index]
            if should_restore_loop(loop):
                operation = restore_loop_parameter(operation, loop)
        if index in loop_indices:
            unrestored_loop_indices.remove(index)
            operation = decode_loop_indices(operation, loop_indices[index])
        if index in native_labels:
            record = native_labels[index]
            template = native_control_template(operation)
            if not (
                template is not None
                and isinstance(record, dict)
                and record.get("gate") == template.base_class.__name__
                and type(record.get("state")) is int
                and record["state"] == operation.ctrl_state
                and (
                    operation.ctrl_state != template.ctrl_state
                    or record["gate"] == "C4XGate"
                )
                and isinstance(record.get("label"), str)
                and operation.label is None
            ):
                raise ValueError(
                    "QBalance QPY label does not match its controlled gate"
                )
            unrestored_controls.remove(index)
            operation = labeled_native_control(
                record["gate"], record["state"], record["label"]
            )
        if index in library_labels:
            unrestored_library_labels.remove(index)
            operation = restore_library_label(operation, library_labels[index])
        if index in empty_labels:
            unrestored_empty_labels.remove(index)
            operation = _restore_empty_label(operation, empty_labels[index])
        if index in wide_switches:
            unrestored_wide_switches.remove(index)
            switch_record = wide_switches[index]
            operation = decode_wide_switch(operation, switch_record)
            switch_extra_clbits[index] = switch_record.get("extra_clbits", 0)
        if index in unrestored_conditions:
            unrestored_conditions.remove(index)
            operation = copy(operation)
            if (
                index in legacy_register_references
                and legacy_register_references[index] is None
            ):
                if type(operation) is not SwitchCaseOp:
                    raise ValueError(
                        "QBalance QPY register target does not match its instruction"
                    )
                operation.target = decode_legacy_register_reference(operation.target)
            elif type(operation) not in (IfElseOp, WhileLoopOp):
                raise ValueError(
                    "QBalance QPY register predicate does not match its instruction"
                )
            elif index in wide_conditions:
                operation.condition = decode_wide_condition(
                    operation.condition, wide_conditions[index]
                )
            elif index in clbit_conditions:
                operation.condition = decode_clbit_condition(
                    operation.condition, clbit_conditions[index]
                )
            else:
                operation.condition = decode_legacy_register_condition(
                    operation.condition, legacy_register_references[index]
                )
        if index in classical_signed_ticks:
            unrestored_classical_ticks.remove(index)
            operation = decode_classical_signed_ticks(
                operation, classical_signed_ticks[index]
            )
        if index in box_signed_ticks:
            if type(operation) is not BoxOp or not isinstance(
                operation.duration, expr.Expr
            ):
                raise ValueError("QBalance QPY signed ticks require a box expression")
            unrestored_boxes.remove(index)
            operation = copy(operation)
            operation.duration = decode_signed_ticks(
                operation.duration, box_signed_ticks[index]
            )
        elif index in box_fractional_ticks:
            record = box_fractional_ticks[index]
            magnitude = record.get("value") if isinstance(record, dict) else record
            duration = _fractional_tick_duration(magnitude)
            if (
                type(operation) is not BoxOp
                or duration is None
                or operation.unit != "expr"
                or operation.duration != duration
            ):
                raise ValueError(
                    "QBalance QPY fractional duration does not match its box"
                )
            unrestored_boxes.remove(index)
            operation = copy(operation)
            if isinstance(record, dict):
                magnitude = decode_scalar_argument(
                    magnitude, record.get("scalar"), numpy_float_only=True
                )
            operation.duration, operation.unit = magnitude, "dt"
        elif index in box_float_durations:
            record = box_float_durations[index]
            value = record.get("value") if isinstance(record, dict) else None
            unit = record.get("unit") if isinstance(record, dict) else None
            if (
                type(operation) is not BoxOp
                or type(value) is not float
                or not math.isfinite(value)
                or not isinstance(unit, str)
                or (unit != "dt" and unit not in _NANOSECONDS_PER_UNIT)
                or "scalar" not in record
                or (record["scalar"] is None and unit != "dt")
                or (operation.duration, operation.unit)
                != _box_float_carrier(value, unit)
            ):
                raise ValueError(
                    "QBalance QPY floating duration does not match its box"
                )
            unrestored_boxes.remove(index)
            operation = copy(operation)
            scalar = record["scalar"]
            duration = (
                value
                if scalar is None
                else decode_scalar_argument(
                    value, scalar, numpy_float_only=unit == "dt"
                )
            )
            if unit != "dt" and not (
                type(duration) is int or isinstance(duration, (np.integer, np.floating))
            ):
                raise ValueError("Invalid QBalance QPY physical box duration")
            operation.duration = duration
            operation.unit = unit
        elif index in box_durations:
            record = box_durations[index]
            numpy_integer = isinstance(record, dict)
            ticks = record.get("ticks") if numpy_integer else record
            if (
                type(operation) is not BoxOp
                or type(ticks) is not int
                or not -_QPY_INTEGER_LIMIT <= ticks < _QPY_INTEGER_LIMIT
            ):
                raise ValueError("QBalance QPY duration does not match its box")
            if operation.unit == "expr":
                matches = abs(ticks) > 1 << 53 and operation.duration == expr.lift(
                    Duration.dt(ticks)
                )
            else:
                matches = (
                    numpy_integer
                    and operation.unit == "dt"
                    and type(operation.duration) is int
                    and operation.duration == ticks
                )
            if not matches:
                raise ValueError("QBalance QPY duration does not match its box")
            if numpy_integer:
                duration = decode_scalar_argument(ticks, record.get("scalar"))
                if not isinstance(duration, np.integer) or int(duration) != ticks:
                    raise ValueError("Invalid QBalance QPY integer box duration")
            else:
                duration = ticks
            unrestored_boxes.remove(index)
            operation = copy(operation)
            operation.duration, operation.unit = duration, "dt"
        if index not in records:
            return operation
        unrestored.remove(index)
        record = records[index]
        if not isinstance(record, dict) or not isinstance(record.get("unit"), str):
            raise ValueError("Invalid QBalance QPY delay record")
        unit = record["unit"]
        if (
            type(operation) is Instruction
            and operation.name == _SYMBOLIC_NAME
            and len(operation.params) == 2
            and operation.params[1] == unit
        ):
            magnitude = operation.params[0]
            if "scalar" in record:
                magnitude = decode_scalar_argument(magnitude, record["scalar"])
            delay = _restore_delay_magnitude(magnitude, unit)
        elif (
            type(operation) is Instruction and operation.name == _EXPRESSION_DELAY_NAME
        ):
            body = operation.definition
            if (
                unit != "expr"
                or operation.params
                or body is None
                or body.num_qubits != 1
                or body.num_clbits
                or len(body.data) != 1
                or not isinstance(body.data[0].operation, Delay)
                or body.data[0].operation.unit != unit
            ):
                raise ValueError("Invalid QBalance QPY wrapped duration expression")
            delay = body.data[0].operation.copy()
        elif isinstance(operation, Delay) and "magnitude" in record:
            magnitude = record["magnitude"]
            if "scalar" in record:
                magnitude = decode_scalar_argument(
                    magnitude, record["scalar"], numpy_float_only=True
                )
            delay = _restore_delay_magnitude(magnitude, unit)
        elif isinstance(operation, Delay) and operation.unit == unit:
            delay = operation.copy()
        else:
            raise ValueError("QBalance QPY delay record does not match its instruction")
        if "signed_ticks" in record:
            if not isinstance(delay.duration, expr.Expr):
                raise ValueError(
                    "QBalance QPY signed ticks require a duration expression"
                )
            delay.duration = decode_signed_ticks(delay.duration, record["signed_ticks"])
        delay.label = record.get("label")
        return delay

    def decode_instruction(index: str, operation: Any) -> Any:
        operation = decode(index, operation)
        if index in pauli_integer_times:
            time = pauli_integer_times[index]
            if (
                type(operation) is not PauliEvolutionGate
                or type(time) is not int
                or type(operation.time) is not float
                or operation.time != time
            ):
                raise ValueError(
                    "QBalance QPY Pauli evolution time does not match its gate"
                )
            unrestored_pauli_times.remove(index)
            operation = copy(operation)
            # The constructor converts a built-in int to float. Restore the stored value.
            operation._params = [time]
        if index in instruction_names:
            unrestored_names.remove(index)
            operation = restore_instruction_name(operation, instruction_names[index])
        return operation

    restored = circuit
    if "ancillas" in encoding:
        from qbalance._qpy_ancillas import decode_ancillas

        restored = decode_ancillas(circuit, encoding["ancillas"])

    def restore_clbits(index: str, clbits: tuple[Any, ...]) -> tuple[Any, ...]:
        extra = switch_extra_clbits.get(index, 0)
        return clbits[:-extra] if extra else clbits

    rewrite = partial(
        _rewrite_operations,
        restored,
        decode_child,
        decode_instruction,
        remap_phase=(
            (lambda phase: remap_parameter(phase, "phase"))
            if has_vector_records
            else None
        ),
        remap_clbits=restore_clbits,
    )
    if ["numpy_single_element_array"] in scalar_arguments.values():
        # Older NumPy permits this scalar conversion after a warning. Raising
        # the warning here makes Qiskit keep the original array argument.
        with warning_filter_lock, warnings.catch_warnings():
            warnings.filterwarnings(
                "error",
                message=r"Conversion of an array with ndim > 0 to a scalar is deprecated",
                category=DeprecationWarning,
            )
            decoded = rewrite()
    else:
        decoded = rewrite()
    if unrestored or missing_children:
        raise ValueError("QBalance QPY delay record refers to a missing instruction")
    if unrestored_boxes:
        raise ValueError("QBalance QPY box duration refers to a missing instruction")
    if unrestored_classical_ticks:
        raise ValueError(
            "QBalance QPY classical signed ticks refer to a missing instruction"
        )
    if unrestored_conditions:
        raise ValueError(
            "QBalance QPY condition reference refers to a missing instruction"
        )
    if unrestored_wide_switches:
        raise ValueError("QBalance QPY wide switch refers to a missing instruction")
    if unrestored_annotations:
        raise ValueError(
            "QBalance QPY annotated control refers to a missing instruction"
        )
    if unrestored_powers:
        raise ValueError("QBalance QPY annotated power refers to a missing instruction")
    if unrestored_loops:
        raise ValueError("QBalance QPY loop record refers to a missing instruction")
    if unrestored_loop_indices:
        raise ValueError("QBalance QPY loop indices refer to a missing instruction")
    if unrestored_library:
        raise ValueError("QBalance QPY library record refers to a missing instruction")
    if unrestored_library_labels:
        raise ValueError("QBalance QPY library label refers to a missing instruction")
    if unrestored_pauli_times:
        raise ValueError("QBalance QPY Pauli time refers to a missing instruction")
    if unrestored_empty_labels:
        raise ValueError("QBalance QPY empty label refers to a missing instruction")
    if unrestored_names:
        raise ValueError("QBalance QPY name refers to a missing instruction")
    if unrestored_circuits:
        raise ValueError(
            "QBalance QPY circuit argument refers to a missing instruction"
        )
    if unrestored_lists:
        raise ValueError("QBalance QPY list argument refers to a missing instruction")
    if unrestored_scalars:
        raise ValueError("QBalance QPY scalar argument refers to a missing instruction")
    if unrestored_controls:
        raise ValueError(
            "QBalance QPY controlled gate label refers to a missing instruction"
        )
    if unrestored_parameters or unrestored_vector_uses:
        raise ValueError("QBalance QPY parameter record refers to a missing parameter")
    if "metadata" in encoding or "name" in encoding:
        if decoded is circuit:
            decoded = circuit.copy()
        if "metadata" in encoding:
            decoded.metadata = encoding["metadata"]
        if "name" in encoding:
            name = encoding["name"]
            if not isinstance(name, str):
                raise ValueError("Invalid QBalance QPY embedded circuit name")
            decoded.name = name
    return decoded


def _restore_scope_timing(circuit: Any, encoding: dict[str, Any]) -> None:
    # Parameter substitution and insertion of a control-flow block can drop
    # delay labels and instruction names. Follow the validated decode paths.
    records = encoding.get("instructions", {})
    children = encoding.get("children", {})
    instruction_names = encoding.get("instruction_names", {})
    empty_labels = encoding.get("empty_labels", {})
    wide_switches = encoding.get("wide_switches", {})

    def restore_child(path: str, child: Any) -> Any:
        scope, path = annotated_power_scope(encoding, path)
        instruction, _, branch = path.partition(".")
        record = scope.get("wide_switches", {}).get(instruction)
        if record is not None and "extra_clbits" in record and branch.isdecimal():
            child_encoding = switch_case_scope(scope, instruction, int(branch), record)
        else:
            child_encoding = scope.get("children", {}).get(path)
        if child_encoding:
            _restore_scope_timing(child, child_encoding)
        return child

    def restore_fields(path: str, operation: Any) -> Any:
        operation = _rewrite_instruction_circuits(operation, path, restore_child)
        scope, path = annotated_power_scope(encoding, path)
        label = scope.get("instructions", {}).get(path, {}).get("label")
        if label is not None and operation.label != label:
            operation = operation.copy()
            operation.label = label
        empty_label_kind = scope.get("empty_labels", {}).get(path)
        if empty_label_kind is not None:
            operation = _restore_empty_label(operation, empty_label_kind)
        name = scope.get("instruction_names", {}).get(path)
        if name is not None and operation._name != name["name"]:
            operation = restore_instruction_name(operation, name)
        return operation

    indices = dict.fromkeys(
        int(path.partition(".")[0])
        for path in (
            *records,
            *children,
            *instruction_names,
            *wide_switches,
            *empty_labels,
        )
    )
    for index in indices:
        entry = circuit.data[index]
        original = entry.operation
        operation = _rewrite_operation(
            original, str(index), restore_child, restore_fields
        )
        if operation is not original:
            circuit.data[index] = entry.replace(operation=operation)
    # Restore timings after decoding delays and after any binder assignment
    # or control-flow insertion has finished rebuilding the child circuit.
    restore_circuit_schedule(circuit, encoding.get("schedule"))


def _decode_circuit(
    circuit: Any, *, restore_loops: bool, bundle_generators: DriftGenerators
) -> Any:
    if not hasattr(circuit, "metadata") or not hasattr(circuit, "data"):
        return circuit
    from qiskit import QuantumCircuit

    if not isinstance(circuit, QuantumCircuit):
        return circuit

    encoding = circuit.metadata.get(_ENCODING_KEY)
    if not _is_encoding(encoding):
        return circuit
    rng_scope = encoding.get("qdrift_rng_scope", "circuit")
    if rng_scope not in ("circuit", "bundle"):
        raise ValueError("Invalid QBalance QPY QDrift generator scope")
    generators = bundle_generators if rng_scope == "bundle" else {}
    decoded = _decode_operations(circuit, encoding, restore_loops, generators)
    if decoded is circuit:
        decoded = circuit.copy()
    _restore_scope_timing(decoded, encoding)
    metadata = dict(decoded.metadata)
    metadata.pop(_ENCODING_KEY)
    if "user_metadata" in encoding:
        metadata[_ENCODING_KEY] = encoding["user_metadata"]
    decoded.metadata = metadata
    return decoded


def _restore_annotated_parameters(
    circuit: Any, *, repair_annotations: bool = True, repair_loop_indices: bool = False
) -> Any:
    from qiskit import QuantumCircuit
    from qiskit.circuit import AnnotatedOperation, ParameterExpression

    if not isinstance(circuit, QuantumCircuit):
        return circuit

    def restore_child(_key: str, child: Any) -> Any:
        return _restore_annotated_parameters(
            child,
            repair_annotations=repair_annotations,
            repair_loop_indices=repair_loop_indices,
        )

    def restore_entry(index: str, operation: Any) -> Any:
        operation = _rewrite_instruction_circuits(operation, index, restore_child)
        if repair_loop_indices:
            operation = restore_legacy_loop_indices(operation)
        if (
            not repair_annotations
            or index.endswith(".base")
            or not isinstance(operation, AnnotatedOperation)
        ):
            return operation
        if not any(
            isinstance(parameter, (ParameterExpression, QuantumCircuit))
            and parameter.parameters
            for parameter in operation.params
        ):
            return operation
        # Rust QPY loads the base's values but does not register their uses in
        # the enclosing circuit. Reappend even if other operations register
        # the same symbols, or those bindings will skip the annotated entry.
        return copy(operation)

    return _rewrite_operations(circuit, restore_child, restore_entry)


def _restore_native_gate_labels(circuits: list[Any], labels: GateLabels) -> list[Any]:
    from qiskit import QuantumCircuit
    from qiskit.circuit import IfElseOp

    remaining = set(labels)

    def restore_child(_key: str, circuit: Any) -> Any:
        def restore_entry(index: str, operation: Any) -> Any:
            operation = _rewrite_instruction_circuits(operation, index, restore_child)
            key = native_gate_label_key(operation)
            if key is None or key not in labels:
                return operation
            record = labels[key]
            gate = restore_native_gate(operation, record)
            remaining.discard(key)
            if record.condition is None:
                return gate
            entry = circuit.data[int(index)] if index.isdecimal() else None
            if entry is None or entry.clbits:
                raise ValueError("QPY direct gate condition has unexpected operands")
            target, value = record.condition.target, record.condition.value
            if isinstance(target, int):
                if target >= circuit.num_clbits:
                    raise ValueError(
                        "QPY direct gate condition refers to a missing bit"
                    )
                bit_or_register = circuit.clbits[target]
            else:
                matches = [
                    register for register in circuit.cregs if register.name == target
                ]
                if len(matches) != 1:
                    raise ValueError(
                        "QPY direct gate condition refers to a missing register"
                    )
                bit_or_register = matches[0]
            body = QuantumCircuit(list(entry.qubits), name="legacy_condition")
            body.append(gate, body.qubits, copy=False)
            return IfElseOp((bit_or_register, value), body)

        return _rewrite_operations(circuit, restore_child, restore_entry)

    restored = [restore_child("", circuit) for circuit in circuits]
    if remaining:
        raise ValueError("Cannot locate a temporary QPY gate label")
    return restored


def _copy_writer_function(
    function: FunctionType, namespace: dict[str, Any]
) -> FunctionType:
    duplicate = FunctionType(
        function.__code__,
        namespace,
        function.__name__,
        function.__defaults__,
        function.__closure__,
    )
    duplicate.__kwdefaults__ = function.__kwdefaults__
    return duplicate


def _copy_writer_globals(writer: FunctionType) -> dict[str, Any]:
    original = writer.__globals__
    namespace = dict(original)
    for name, value in original.items():
        if isinstance(value, FunctionType) and value.__globals__ is original:
            namespace[name] = _copy_writer_function(value, namespace)
    return namespace


def _fix_legacy_register_expression_writer(namespace: dict[str, Any]) -> None:
    writer = namespace["_ExprWriter"]
    write_var = writer.visit_var
    register_type = namespace["ClassicalRegister"]
    type_keys = namespace["type_keys"]
    formats = namespace["formats"]
    encoding = namespace["common"].ENCODE

    def visit_var(visitor: Any, node: Any, /) -> None:
        if not isinstance(node.var, register_type) or node.var.name.isascii():
            write_var(visitor, node)
            return
        # The wire length counts UTF-8 bytes, which can exceed the character count.
        name = node.var.name.encode(encoding)
        visitor.file_obj.write(type_keys.Expression.VAR)
        visitor._write_expr_type(node.type)
        visitor.file_obj.write(type_keys.ExprVar.REGISTER)
        visitor.file_obj.write(struct.pack(formats.EXPR_VAR_REGISTER_PACK, len(name)))
        visitor.file_obj.write(name)

    namespace["_ExprWriter"] = type(
        writer.__name__, (writer,), {"__slots__": (), "visit_var": visit_var}
    )


def _legacy_value_writer(
    replay: FunctionType,
) -> tuple[SimpleNamespace, Callable[[Any, int], Any]]:
    from qbalance._qpy_legacy_replay import normalize_legacy_replay

    namespace = _copy_writer_globals(replay)
    _fix_legacy_register_expression_writer(namespace)
    layout = struct.Struct(namespace["formats"].PARAM_EXPR_ELEM_V13_PACK)
    encode_operand = namespace["_encode_replay_entry"]
    encode_substitution = namespace["_encode_replay_subs"]
    substitution_type = namespace["_SUBS"]
    expression_type = namespace["ParameterExpression"]
    parameter_type = namespace["Parameter"]
    dumps_value = namespace["dumps_value"]
    loads_value = namespace["loads_value"]

    def prepare_value(value: Any, version: int) -> Any:
        if (
            version <= 15
            and isinstance(value, expression_type)
            and not isinstance(value, parameter_type)
        ):
            return normalize_legacy_replay(value)
        return value

    def dump_value(value: Any, *, version: int, **kwargs: Any) -> Any:
        try:
            prepared = prepare_value(value, version)
        except ValueError as normalization_error:
            # Keep previously readable expressions when the legacy reader can
            # verify the exact payload. Cache eligibility still requires a
            # verified normalization, which does not depend on reader quirks.
            try:
                encoded = dumps_value(value, version=version, **kwargs)
                restored = loads_value(
                    *encoded,
                    version,
                    {},
                    use_symengine=kwargs.get("use_symengine", False),
                )
            except Exception as exc:
                raise normalization_error from exc

            def identities(expression: Any) -> set[tuple[type, str, uuid.UUID]]:
                return {(type(p), p.name, p.uuid) for p in expression.parameters}

            if (
                not isinstance(restored, expression_type)
                or identities(restored) != identities(value)
                or restored._symbol_expr != value._symbol_expr
            ):
                raise
            return encoded
        return dumps_value(prepared, version=version, **kwargs)

    def write_replay(
        file_obj: BinaryIO, expression: Any, version: int
    ) -> dict[Any, Any]:
        symbols: dict[Any, Any] = {}
        for entry in expression._qpy_replay:
            if isinstance(entry, substitution_type):
                symbols.update(encode_substitution(entry, file_obj, version))
                continue
            lhs_tag, lhs = encode_operand(entry.lhs, file_obj, version)
            rhs_tag, rhs = encode_operand(entry.rhs, file_obj, version, True)
            opcode = int(entry.op)
            if lhs_tag != "n" and rhs_tag == "n" and opcode in _REFLECTED_REPLAY:
                # The right expression is already on the stack. The Python
                # reader pushes the explicit left operand and then pops that
                # operand as the right one. Swap fields and use the reflected
                # opcode so both Python and Rust readers compute the same value.
                lhs_tag, rhs_tag = rhs_tag, lhs_tag
                lhs, rhs = rhs, lhs
                opcode = _REFLECTED_REPLAY[opcode]
            file_obj.write(
                layout.pack(opcode, lhs_tag.encode(), lhs, rhs_tag.encode(), rhs)
            )
        return symbols

    namespace["_write_parameter_expression_v13"] = write_replay
    namespace["dumps_value"] = dump_value
    return SimpleNamespace(**namespace), prepare_value


def _uses_rust_qpy(qpy: Any) -> bool:
    dump = qpy.dump
    if not isinstance(dump, FunctionType) or dump.__module__ != "qiskit.qpy.interface":
        return False
    common = dump.__globals__.get("common")
    minimum = getattr(common, "QPY_RUST_WRITE_MIN_VERSION", None)
    version = getattr(qpy, "QPY_VERSION", None)
    return isinstance(minimum, int) and isinstance(version, int) and version >= minimum


def _legacy_qpy_dumper(
    qpy: Any, *, fingerprint: bool
) -> Callable[[Any, BinaryIO], None]:
    """Scope changes to the calls made by this Python QPY writer."""
    dump: Callable[[Any, BinaryIO], None] = qpy.dump
    if getattr(qpy, "QPY_VERSION", None) not in (13, 14, 15, 16, 17) or _uses_rust_qpy(
        qpy
    ):
        return dump
    if not isinstance(dump, FunctionType) or dump.__module__ != "qiskit.qpy.interface":
        return dump

    binary_io = dump.__globals__.get("binary_io")
    writer = getattr(binary_io, "write_circuit", None)
    if (
        not isinstance(writer, FunctionType)
        or writer.__globals__.get("uuid") is not uuid
    ):
        return dump

    value = writer.__globals__.get("value")
    replay = getattr(value, "_write_parameter_expression_v13", None)
    if not fingerprint and not isinstance(replay, FunctionType):
        return dump

    namespace = _copy_writer_globals(writer)
    if isinstance(replay, FunctionType):
        values, prepare_value = _legacy_value_writer(replay)
        namespace["value"] = values
        if qpy.QPY_VERSION <= 15:
            dumps_parameter = namespace["_dumps_instruction_parameter"]

            def dump_parameter(
                param: Any, *args: Any, version: int, **kwargs: Any
            ) -> Any:
                if (
                    isinstance(param, values.ParameterExpression)
                    and not param.parameters
                ):
                    # Instruction scalars use a different byte order from
                    # scalars written by the generic QPY value serializer.
                    param = prepare_value(param, version)
                return dumps_parameter(param, *args, version=version, **kwargs)

            namespace["_dumps_instruction_parameter"] = dump_parameter
    if fingerprint:
        # Only custom-operation registry IDs use this scoped UUID generator.
        identifiers = count()
        namespace["uuid"] = SimpleNamespace(
            **{
                **vars(uuid),
                "uuid4": lambda: uuid.UUID(int=next(identifiers), version=4),
            }
        )
    interface = dict(dump.__globals__)
    interface["binary_io"] = SimpleNamespace(
        **{**vars(binary_io), "write_circuit": namespace["write_circuit"]}
    )
    return _copy_writer_function(dump, interface)


def dump_qpy(
    qpy: Any,
    circuits: Any,
    handle: BinaryIO,
    *,
    fingerprint: bool = False,
    preserve_top_level_schedule: bool = False,
) -> None:
    """Write an artifact or stable QPY fingerprint input."""
    encode = partial(
        _encode_circuit,
        fingerprint=fingerprint,
        native_version=qpy.QPY_VERSION if _uses_rust_qpy(qpy) else None,
        preserve_top_level_schedule=preserve_top_level_schedule and not fingerprint,
    )
    if isinstance(circuits, (list, tuple)):
        bundle_rng_ids: dict[int, int] | None = {} if len(circuits) > 1 else None
        circuits = [
            encode(circuit, bundle_rng_ids=bundle_rng_ids) for circuit in circuits
        ]
    else:
        circuits = encode(circuits)
    dump = _legacy_qpy_dumper(qpy, fingerprint=fingerprint)
    dump(circuits, handle)


def fingerprint_qpy_bytes(qpy: Any, circuit: Any) -> bytes:
    """Serialize a circuit for hashing without changing the artifact writer."""
    buffer = BytesIO()
    dump_qpy(qpy, circuit, buffer, fingerprint=True)
    payload = buffer.getvalue()
    if getattr(qpy, "QPY_VERSION", None) in (16, 17, 18):
        from qbalance._qpy_rust_fingerprint import normalize_qpy_fingerprint

        return normalize_qpy_fingerprint(payload)
    return payload


def _legacy_qpy_loader(
    qpy: Any, version: int | None
) -> Callable[[BinaryIO], list[Any]]:
    """Load affected QPY records with the compatible Python reader."""
    load: Callable[[BinaryIO], list[Any]] = qpy.load
    if (
        getattr(qpy, "QPY_VERSION", None) not in (13, 14, 15, 16, 17, 18)
        or not isinstance(load, FunctionType)
        or load.__module__ != "qiskit.qpy.interface"
    ):
        return load
    has_rust_reader = (
        getattr(getattr(qpy, "common", None), "QPY_RUST_READ_MIN_VERSION", None)
        is not None
    )
    # Qiskit 2.4's Rust reader cannot reconstruct the roots of sparse inline
    # vectors and warns about missing elements. Later Rust readers repair them.
    sparse_inline_vectors = str(load.__globals__.get("__version__", "")).startswith(
        "2.4."
    )
    # The Rust reader swaps the real and imaginary components of complex
    # replay operands written by the Python QPY v14 through v16 writer.
    legacy_replay = has_rust_reader and version in (14, 15, 16)
    use_python = has_rust_reader and (sparse_inline_vectors or legacy_replay)
    if has_rust_reader and not use_python:
        return load

    binary_io = load.__globals__.get("binary_io")
    read_circuit = getattr(binary_io, "read_circuit", None)
    if not isinstance(read_circuit, FunctionType):
        return load
    value_reader = read_circuit.__globals__.get("value")
    read_vector = getattr(value_reader, "_read_parameter_vec", None)
    if not isinstance(read_vector, FunctionType):
        return load

    values = _copy_writer_globals(read_vector)
    formats = values["formats"]
    vector_header = struct.Struct(formats.PARAMETER_VECTOR_ELEMENT_PACK)
    invalid_qpy = values["exceptions"].QpyError

    def read_rooted_vector(file_obj: BinaryIO, vectors: dict[Any, Any]) -> Any:
        name_size, size, element_bytes, index = vector_header.unpack(
            file_obj.read(vector_header.size)
        )
        name = file_obj.read(name_size).decode(values["common"].ENCODE)
        element = uuid.UUID(bytes=element_bytes)
        root_int = element.int - index
        if index >= size or root_int < 0 or root_int + size > 1 << 128:
            raise invalid_qpy("Invalid QPY parameter vector element")
        root = uuid.UUID(int=root_int)
        # A copied vector can retain its root while being resized independently.
        # Preserve the specific name and length recorded for each element.
        key = (root, name, size)
        entry = vectors.get(key)
        if entry is None:
            vector = parameter_vector(name, size, root)
            # The reader checks this collection's length at the end of the
            # circuit. Every element was reconstructed from the recorded root.
            vectors[key] = (vector, range(size))
        else:
            vector, _ = entry
        return vector[index]

    values["_read_parameter_vec"] = read_rooted_vector
    circuits = _copy_writer_globals(read_circuit)
    circuit_formats = circuits["formats"]
    sparse_header = getattr(circuit_formats, "SPARSE_OBSERVABLE", None)
    if sparse_header is not None:

        def read_sparse_header(fields: tuple[int, int, int, int, int]) -> Any:
            return sparse_header._make(sparse_observable_lengths(fields, in_bytes=True))

        circuits["formats"] = SimpleNamespace(
            **{
                **vars(circuit_formats),
                "SPARSE_OBSERVABLE": SimpleNamespace(_make=read_sparse_header),
            }
        )
    if sparse_inline_vectors and version == 17:
        load_value = values["loads_value"]

        def load_rust_bool(
            type_key: bytes, data: bytes, version: int, *args: Any, **kwargs: Any
        ) -> Any:
            if version == 17 and type_key == b"b":
                if data not in (b"\x00", b"\x01"):
                    raise invalid_qpy("Invalid QPY Boolean value")
                return data == b"\x01"
            return load_value(type_key, data, version, *args, **kwargs)

        values["loads_value"] = load_rust_bool
        library = circuits["library"]
        compatible_library = dict(vars(library))
        measurement = getattr(library, "PauliProductMeasurement", None)
        if measurement is not None:

            def read_pauli_measurement(z: Any, x: Any, phase: Any, label: Any) -> Any:
                # Rust writes the sign as a Boolean. Python expects the
                # exponent of -i, which is 2 for a negative Pauli product.
                return measurement._from_pauli_data(
                    z, x, 2 * phase if type(phase) is bool else phase, label
                )

            compatible_library["PauliProductMeasurement"] = type(
                measurement.__name__,
                (measurement,),
                {"_from_pauli_data": staticmethod(read_pauli_measurement)},
            )
        rotation = getattr(library, "PauliProductRotationGate", None)
        if rotation is not None:

            def read_pauli_rotation(_cls: type[Any], z: Any, x: Any, angle: Any) -> Any:
                return rotation._from_pauli_data(z, x, angle)

            compatible_library["PauliProductRotationGate"] = type(
                rotation.__name__,
                (rotation,),
                {"__new__": staticmethod(read_pauli_rotation)},
            )
        circuits["library"] = SimpleNamespace(**compatible_library)
    circuits["value"] = SimpleNamespace(**values)
    if legacy_replay:
        # Modern Qiskit dispatches to Rust before its per-circuit reader. Use
        # the same scoped threshold in the interface and in nested reads.
        circuits["common"] = SimpleNamespace(
            **{**vars(circuits["common"]), "QPY_RUST_READ_MIN_VERSION": 17}
        )
    read_instruction = circuits.get("_read_instruction")
    if isinstance(read_instruction, FunctionType):

        def reader_with_constructor(
            kind: type[Any], construct: Callable[..., Any]
        ) -> FunctionType:
            constructor = type(
                kind.__name__, (kind,), {"__new__": staticmethod(construct)}
            )
            library = SimpleNamespace(
                **{**vars(circuits["library"]), kind.__name__: constructor}
            )
            return _copy_writer_function(
                read_instruction, {**circuits, "library": library}
            )

        def read_with_gate_fields(
            file_obj: BinaryIO,
            circuit: Any,
            registers: Any,
            custom_operations: dict[str, Any],
            version: int,
            *args: Any,
            **kwargs: Any,
        ) -> Any:
            reader = read_instruction
            qft = (
                python_qft_base_header(file_obj, custom_operations)
                if circuit is None and 13 <= version <= 17
                else None
            )
            if qft is not None:
                from qiskit.circuit.library import QFTGate

                width, label = qft

                def construct_qft(_cls: type[Any], _num_operands: int) -> Any:
                    gate = QFTGate(width)
                    gate.label = label
                    return gate

                reader = reader_with_constructor(QFTGate, construct_qft)
            control = (
                python_variable_control_header(file_obj, custom_operations)
                if qft is None and 13 <= version <= 17
                else None
            )
            if control is not None:
                kind, state = control

                def construct(_cls: type[Any], *params: Any, **options: Any) -> Any:
                    # Qiskit 2.0's supported MCX constructor calls its own
                    # pending-deprecated ancilla helper, even for closed gates.
                    if kind.__name__ == "MCXGate":
                        with warning_filter_lock, warnings.catch_warnings():
                            warnings.filterwarnings(
                                "ignore",
                                message=(
                                    r"(?-i:The method ``qiskit\.circuit\.library\."
                                    r"standard_gates\.x\.MCXGate\.get_num_ancilla_qubits"
                                    r"\(\)`` is pending deprecation\b)"
                                ),
                                category=PendingDeprecationWarning,
                                module=r"qiskit\.circuit\.library\.standard_gates\.x\Z",
                            )
                            return kind(*params, ctrl_state=state, **options)
                    return kind(*params, ctrl_state=state, **options)

                reader = reader_with_constructor(kind, construct)
            return reader(
                file_obj,
                circuit,
                registers,
                custom_operations,
                version,
                *args,
                **kwargs,
            )

        circuits["_read_instruction"] = read_with_gate_fields
    read_modern_circuit = circuits["read_circuit"]

    def read_by_version(file_obj: BinaryIO, version: int, **kwargs: Any) -> Any:
        # Historical QPY producers could assign unrelated IDs to the vector's
        # elements. Preserve the older reader's behavior for those formats.
        reader = read_modern_circuit if 13 <= version <= 17 else read_circuit
        if reader is read_modern_circuit and use_python:
            kwargs["use_rust"] = False
        return reader(file_obj, version, **kwargs)

    if use_python:
        # Nested instruction definitions and control-flow bodies call the
        # circuit reader directly through its module globals.
        circuits["read_circuit"] = read_by_version

    interface = dict(load.__globals__)
    if legacy_replay:
        interface["common"] = circuits["common"]
    interface["binary_io"] = SimpleNamespace(
        **{**vars(binary_io), "read_circuit": read_by_version}
    )
    return _copy_writer_function(load, interface)


@cache
def _rust_reader_reverses_complex_replay(
    dump: Callable[..., Any], load: Callable[..., Any], version: int
) -> bool:
    """Check the installed reader before compensating for byte order."""
    from qiskit import QuantumCircuit
    from qiskit.circuit import Instruction, Parameter

    parameter = Parameter("probe")
    circuit = QuantumCircuit(1, name="qbalance_complex_replay_probe")
    circuit.append(Instruction("probe", 1, 0, [(2 + 3j) * parameter]), [0])
    payload = BytesIO()
    dump(circuit, payload, version=version)
    payload.seek(0)
    (restored,) = load(payload)
    expression = restored.data[0].operation.params[0]
    return bool(expression.bind({parameter: 1}).numeric() == 3 + 2j)


def _restore_detached_arguments(
    qpy: Any, circuits: list[Any], detached: dict[str, bytes]
) -> list[Any]:
    from qiskit import QuantumCircuit

    restored_arguments: dict[str, Any] = {}

    def restore_value(value: Any) -> Any:
        if isinstance(value, str) and value in detached:
            if value not in restored_arguments:
                (child,) = load_qpy(qpy, BytesIO(detached[value]))
                restored_arguments[value] = child
            return restored_arguments[value]
        if isinstance(value, QuantumCircuit):
            return restore_child("", value)
        if isinstance(value, tuple):
            rewritten = tuple(restore_value(item) for item in value)
            if any(a is not b for a, b in zip(value, rewritten, strict=True)):
                return rewritten
        return value

    def restore_entry(_index: str, operation: Any) -> Any:
        return remap_operation(operation, restore_value)

    def restore_child(_path: str, circuit: Any) -> Any:
        return _rewrite_operations(circuit, restore_child, restore_entry)

    restored = [restore_child("", circuit) for circuit in circuits]
    if restored_arguments.keys() != detached.keys():
        raise ValueError("Cannot locate a temporary QPY circuit argument")
    return restored


def _read_qpy_programs(load: Callable[..., list[Any]], handle: BinaryIO) -> list[Any]:
    try:
        return load(handle)
    except BaseException as error:
        kind = type(error)
        if (
            kind.__module__ == "pyo3_runtime"
            and kind.__name__ == "PanicException"
            and str(error) == "all instructions with blocks should be control flow"
        ):
            raise ValueError(
                "Cannot safely recover direct QPY circuit arguments"
            ) from error
        raise


def load_qpy(qpy: Any, handle: BinaryIO) -> list[Any]:
    rust_minimum = getattr(
        getattr(qpy, "common", None), "QPY_RUST_READ_MIN_VERSION", None
    )
    get_version = getattr(qpy, "get_qpy_version", None)
    version = None
    repair_annotations = False
    check_unrecognized_replay = False
    if isinstance(rust_minimum, int) and callable(get_version):
        version = get_version(handle)
        repair_annotations = version >= rust_minimum
    load = _legacy_qpy_loader(qpy, version)
    detached: dict[str, bytes] = {}
    if (
        version in (13, 17, 18)
        and version <= qpy.QPY_VERSION
        and repair_annotations
        and load is qpy.load
        and isinstance(load, FunctionType)
        and load.__module__ == "qiskit.qpy.interface"
    ):
        data = handle.read()
        handle.seek(0)
        reverse_complex = _rust_reader_reverses_complex_replay(qpy.dump, load, version)
        readable, detached = native_qpy_readable_payload(
            data,
            reverse_complex=reverse_complex,
            sparse_lengths_in_bytes=qpy.QPY_VERSION >= 18 if version == 17 else None,
        )
        check_unrecognized_replay = reverse_complex and readable is None
        if readable is not None and readable is not data:
            handle = BytesIO(readable)
    recovered = None
    if version in (None, 13):
        prefix = handle.read(8)
        handle.seek(0)
        # Qiskit 1.x wrote c_if as a packed instruction with a tuple predicate.
        # Python warns for single-qubit gates. Rust can misinterpret operands.
        if len(prefix) == 8 and prefix[:7] == b"QISKIT\x0d" and prefix[7] < 2:
            recovered = controlled_gate_readable_payload(
                handle.read(),
                historical_conditions=True,
                single_qubit_only=not repair_annotations,
            )
            handle.seek(0)
    try:
        if recovered is None:
            circuits = _read_qpy_programs(load, handle)
        else:
            payload, labels = recovered
            loaded = _read_qpy_programs(load, BytesIO(payload))
            circuits = _restore_native_gate_labels(loaded, labels)
    except TypeError as error:
        if (
            recovered is not None
            or not repair_annotations
            or not is_open_control_reader_error(error)
        ):
            raise
        handle.seek(0)
        recovered = controlled_gate_readable_payload(handle.read())
        if recovered is None:
            raise
        payload, labels = recovered
        try:
            loaded = _read_qpy_programs(load, BytesIO(payload))
            circuits = _restore_native_gate_labels(loaded, labels)
        except Exception:
            raise error from None
    if check_unrecognized_replay and any(
        _has_unsafe_complex_replay(circuit) for circuit in circuits
    ):
        raise ValueError("Cannot safely repair complex QPY replay operands")
    if detached:
        circuits = _restore_detached_arguments(qpy, circuits, detached)
    repair_loop_indices = (version is None or version <= 17) and (
        getattr(qpy.load, "__module__", None) == "qiskit.qpy.interface"
    )
    if repair_annotations or repair_loop_indices:
        # Restoring a loop index assigns parameters in its body. Register
        # annotated operations with the circuit binder before that assignment.
        circuits = [
            _restore_annotated_parameters(
                circuit,
                repair_annotations=repair_annotations,
                repair_loop_indices=repair_loop_indices,
            )
            for circuit in circuits
        ]
    # The Python reader cannot reconstruct every lexical scope supported by
    # Rust-written artifacts. Its temporary binders can still be unrolled.
    bundle_generators: DriftGenerators = {}
    return [
        _decode_circuit(
            circuit,
            restore_loops=repair_annotations,
            bundle_generators=bundle_generators,
        )
        for circuit in circuits
    ]


def load_qpy_circuits(path: Path | str) -> list[Any]:
    """Load every circuit from a standalone QPY artifact.

    Restore ancilla registers, delays, and parameter bindings for annotated
    operations and vector-backed loop indices, plus schedules stored in the
    artifact. For schedule timings recorded in a dataset index, use
    ``CircuitDataset.load_circuits()``.
    """
    from qiskit import qpy

    with Path(path).open("rb") as handle:
        return load_qpy(qpy, handle)
