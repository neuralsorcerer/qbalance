# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""QPY transport for circuit information that native QPY can omit."""

from __future__ import annotations

import math
import struct
import uuid
import warnings
from collections.abc import Callable
from copy import copy
from functools import partial
from io import BytesIO
from itertools import count
from numbers import Integral
from pathlib import Path
from threading import Lock
from types import FunctionType, SimpleNamespace
from typing import Any, BinaryIO

from qbalance._qpy_loop_parameters import encode_loop_parameter, restore_loop_parameter
from qbalance._qpy_open_controls import (
    GateLabels,
    controlled_gate_readable_payload,
    is_open_control_reader_error,
    labeled_native_control,
    native_control_template,
    native_gate_label_key,
    python_variable_control_header,
    restore_native_gate,
)
from qbalance.utils import _replace_control_flow_blocks

_ENCODING_KEY = "_qbalance_qpy_delays"
_ENCODING = "qbalance.delay.v1"
_SYMBOLIC_NAME = "qbalance_symbolic_delay"
_EXPRESSION_DELAY_NAME = "qbalance_expression_delay"
_REFLECTED_REPLAY = {1: 18, 3: 19, 4: 20, 18: 1, 19: 3, 20: 4}
_NANOSECONDS_PER_UNIT = {"ps": 1e-3, "ns": 1.0, "us": 1e3, "ms": 1e6, "s": 1e9}
_MCX_CONSTRUCTION_WARNING_LOCK = Lock()


def _is_encoding(value: Any) -> bool:
    return isinstance(value, dict) and value.get("format") == _ENCODING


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
) -> Any:
    from qiskit.circuit import (
        AnnotatedOperation,
        ControlFlowOp,
        ControlledGate,
        Gate,
        Instruction,
    )

    original = operation
    kind = type(operation)
    if kind in (AnnotatedOperation, ControlledGate):
        if kind is ControlledGate:
            operation = _rewrite_definition(
                operation, partial(recurse, f"{path}.definition"), stored=True
            )
        attribute = "base_op" if kind is AnnotatedOperation else "base_gate"
        base = getattr(operation, attribute)
        if base is not None:
            rewritten = _rewrite_operation(base, f"{path}.base", recurse, transform)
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
) -> Any:
    rewritten_entries = []
    changed = False
    for index, entry in enumerate(circuit.data):
        original = entry.operation
        operation = _rewrite_operation(original, str(index), recurse, transform)
        if operation is not original:
            changed = True
            entry = entry.replace(operation=operation)
        rewritten_entries.append(entry)
    if not changed:
        return circuit
    # Rebuild the operation list instead of replacing a Qiskit control-flow
    # entry in place. Its circuit data maintains a separate block table.
    result = circuit.copy_empty_like()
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


def _encode_operations(
    circuit: Any, fingerprint: bool, native_version: int | None
) -> tuple[Any, dict[str, Any]]:
    from qiskit import QuantumCircuit
    from qiskit.circuit import (
        ControlFlowOp,
        ControlledGate,
        Delay,
        ForLoopOp,
        Instruction,
        ParameterExpression,
    )
    from qiskit.circuit.classical import expr

    from qbalance._qpy_ancillas import encode_ancillas

    records: dict[str, Any] = {}
    open_cx_labels: dict[str, str] = {}
    control_labels: dict[str, dict[str, str | int]] = {}
    loops: dict[str, Any] = {}
    children: dict[str, Any] = {}

    def encode_child(key: str, child: Any) -> Any:
        rewritten, details = _encode_operations(child, fingerprint, native_version)
        # Qiskit's Rust QPY writer does not keep metadata on control-flow
        # block bodies. Put the restoration data in the parent program.
        if child.metadata:
            details["metadata"] = child.metadata
        if details:
            children[key] = details
        return rewritten

    def encode(index: str, operation: Any) -> Any:
        wrapped = index.endswith(".base")
        if wrapped and isinstance(operation, ControlFlowOp):
            if native_version is not None:
                raise ValueError(
                    "Rust QPY cannot serialize a wrapped control-flow operation"
                )
            return operation
        if (
            not fingerprint
            and native_version in (17, 18)
            and isinstance(operation, ForLoopOp)
        ):
            operation, loop = encode_loop_parameter(operation)
            if loop is not None:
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
        if not isinstance(operation, Delay):
            return operation
        unit, magnitude, label = operation.unit, operation.duration, operation.label
        if wrapped and unit == "expr":
            # A constant duration expression needs a circuit context in the
            # legacy writer. Capture any stretches used by the expression.
            records[index] = {"unit": unit, "label": label}
            captures = tuple(dict.fromkeys(expr.iter_identifiers(magnitude)))
            body = QuantumCircuit(1, name=_EXPRESSION_DELAY_NAME, captures=captures)
            body.append(Delay(magnitude), [0])
            container = Instruction(_EXPRESSION_DELAY_NAME, 1, 0, [], label=label)
            container.definition = body
            return container
        if isinstance(magnitude, ParameterExpression) or (
            wrapped and unit in _NANOSECONDS_PER_UNIT
        ):
            # Store symbolic durations and wrapped physical units as primitive
            # instruction parameters to preserve their values and identities.
            records[index] = {"unit": unit, "label": label}
            if fingerprint:
                # QPY assigns fresh names to generic instructions on each dump.
                # Keep the native parameter bytes here and hash the unit record
                # too. This QPY stream is only hashed and is never loaded.
                return operation
            return Instruction(_SYMBOLIC_NAME, 1, 0, [magnitude, unit], label=label)
        if unit in _NANOSECONDS_PER_UNIT:
            records[index] = {
                "unit": unit,
                "magnitude": (
                    int(magnitude)
                    if isinstance(magnitude, Integral)
                    else float(magnitude)
                ),
                "label": label,
            }
            return Delay(_duration_expression(float(magnitude), unit))
        if label is not None:
            records[index] = {"unit": unit, "label": label}
        return operation

    rewritten = _rewrite_operations(circuit, encode_child, encode)
    encoded, ancillas = encode_ancillas(
        rewritten, native_registers=native_version is not None and native_version >= 18
    )
    details: dict[str, Any] = {}
    if ancillas is not None:
        details["ancillas"] = ancillas
    if records:
        details["instructions"] = records
    if open_cx_labels:
        details["open_cx_labels"] = open_cx_labels
    if control_labels:
        details["control_labels"] = control_labels
    if loops:
        details["loop_parameters"] = loops
    if children:
        details["children"] = children
    return encoded, details


def _encode_circuit(
    circuit: Any, *, fingerprint: bool, native_version: int | None
) -> Any:
    if not hasattr(circuit, "metadata") or not hasattr(circuit, "data"):
        return circuit
    from qiskit import QuantumCircuit

    if not isinstance(circuit, QuantumCircuit):
        return circuit

    encoded, details = _encode_operations(circuit, fingerprint, native_version)
    user_metadata = circuit.metadata.get(_ENCODING_KEY)
    if details or _is_encoding(user_metadata):
        if encoded is circuit:
            encoded = circuit.copy()
        encoding = {"format": _ENCODING, **details}
        if _ENCODING_KEY in circuit.metadata:
            encoding["user_metadata"] = user_metadata
        encoded.metadata = {**encoded.metadata, _ENCODING_KEY: encoding}
    return encoded


def _decode_operations(circuit: Any, encoding: Any, restore_loops: bool) -> Any:
    from qiskit.circuit import Delay, Instruction

    if not isinstance(encoding, dict):
        raise ValueError("Invalid QBalance QPY delay encoding")
    records = encoding.get("instructions", {})
    children = encoding.get("children", {})
    loops = encoding.get("loop_parameters", {})
    open_cx_labels = encoding.get("open_cx_labels", {})
    control_labels = encoding.get("control_labels", {})
    if not isinstance(records, dict) or not isinstance(children, dict):
        raise ValueError("Invalid QBalance QPY delay instructions")
    if not isinstance(loops, dict):
        raise ValueError("Invalid QBalance QPY loop parameters")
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
    missing_children = set(children)
    unrestored_loops = set(loops)
    unrestored_controls = set(native_labels)

    def decode_child(key: str, child: Any) -> Any:
        if key not in children:
            return child
        missing_children.remove(key)
        return _decode_operations(child, children[key], restore_loops)

    def decode(index: str, operation: Any) -> Any:
        if index in loops:
            unrestored_loops.remove(index)
            if restore_loops:
                operation = restore_loop_parameter(operation, loops[index])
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
            return labeled_native_control(
                record["gate"], record["state"], record["label"]
            )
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
            delay = Delay(operation.params[0], unit)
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
            delay = Delay(record["magnitude"], unit)
        elif isinstance(operation, Delay) and operation.unit == unit:
            delay = operation.copy()
        else:
            raise ValueError("QBalance QPY delay record does not match its instruction")
        delay.label = record.get("label")
        return delay

    restored = circuit
    if "ancillas" in encoding:
        from qbalance._qpy_ancillas import decode_ancillas

        restored = decode_ancillas(circuit, encoding["ancillas"])
    decoded = _rewrite_operations(restored, decode_child, decode)
    if unrestored or missing_children:
        raise ValueError("QBalance QPY delay record refers to a missing instruction")
    if unrestored_loops:
        raise ValueError("QBalance QPY loop record refers to a missing instruction")
    if unrestored_controls:
        raise ValueError(
            "QBalance QPY controlled gate label refers to a missing instruction"
        )
    if "metadata" in encoding:
        if decoded is circuit:
            decoded = circuit.copy()
        decoded.metadata = encoding["metadata"]
    return decoded


def _restore_delay_labels(circuit: Any, encoding: dict[str, Any]) -> None:
    # Parameter substitution and insertion of a control-flow block can drop
    # delay labels. Follow the same paths as the validated decode traversal.
    records = encoding.get("instructions", {})
    children = encoding.get("children", {})

    def restore_child(path: str, child: Any) -> Any:
        if path in children:
            _restore_delay_labels(child, children[path])
        return child

    def restore_label(path: str, operation: Any) -> Any:
        label = records.get(path, {}).get("label")
        if label is not None and operation.label != label:
            operation = operation.copy()
            operation.label = label
        return operation

    indices = dict.fromkeys(
        int(path.partition(".")[0]) for path in (*records, *children)
    )
    for index in indices:
        entry = circuit.data[index]
        original = entry.operation
        operation = _rewrite_operation(
            original, str(index), restore_child, restore_label
        )
        if operation is not original:
            circuit.data[index] = entry.replace(operation=operation)


def _decode_circuit(circuit: Any, *, restore_loops: bool) -> Any:
    if not hasattr(circuit, "metadata") or not hasattr(circuit, "data"):
        return circuit
    from qiskit import QuantumCircuit

    if not isinstance(circuit, QuantumCircuit):
        return circuit

    encoding = circuit.metadata.get(_ENCODING_KEY)
    if not _is_encoding(encoding):
        return circuit
    decoded = _decode_operations(circuit, encoding, restore_loops)
    if decoded is circuit:
        decoded = circuit.copy()
    _restore_delay_labels(decoded, encoding)
    metadata = dict(decoded.metadata)
    metadata.pop(_ENCODING_KEY)
    if "user_metadata" in encoding:
        metadata[_ENCODING_KEY] = encoding["user_metadata"]
    decoded.metadata = metadata
    return decoded


def _restore_annotated_parameters(circuit: Any) -> Any:
    from qiskit import QuantumCircuit
    from qiskit.circuit import AnnotatedOperation, ParameterExpression

    if not isinstance(circuit, QuantumCircuit):
        return circuit

    def restore_child(_key: str, child: Any) -> Any:
        return _restore_annotated_parameters(child)

    def restore_entry(index: str, operation: Any) -> Any:
        if index.endswith(".base") or not isinstance(operation, AnnotatedOperation):
            return operation
        if not any(
            isinstance(parameter, ParameterExpression) and parameter.parameters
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


def _legacy_value_writer(
    replay: FunctionType,
) -> tuple[SimpleNamespace, Callable[[Any, int], Any]]:
    from qbalance._qpy_legacy_replay import normalize_legacy_replay

    namespace = _copy_writer_globals(replay)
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
    qpy: Any, circuits: Any, handle: BinaryIO, *, fingerprint: bool = False
) -> None:
    """Write an artifact or stable QPY fingerprint input."""
    encode = partial(
        _encode_circuit,
        fingerprint=fingerprint,
        native_version=qpy.QPY_VERSION if _uses_rust_qpy(qpy) else None,
    )
    if isinstance(circuits, (list, tuple)):
        circuits = [encode(circuit) for circuit in circuits]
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


def _legacy_qpy_loader(qpy: Any) -> Callable[[BinaryIO], list[Any]]:
    """Use vector roots when loading modern QPY with the Python reader."""
    load: Callable[[BinaryIO], list[Any]] = qpy.load
    if (
        getattr(qpy, "QPY_VERSION", None) not in (13, 14, 15, 16, 17)
        or getattr(getattr(qpy, "common", None), "QPY_RUST_READ_MIN_VERSION", None)
        is not None
        or not isinstance(load, FunctionType)
        or load.__module__ != "qiskit.qpy.interface"
    ):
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
    vector_type = values["ParameterVector"]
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
            vector = vector_type(name)
            vector._root_uuid = root
            vector.resize(size)
            # The reader checks this collection's length at the end of the
            # circuit. Every element was reconstructed from the recorded root.
            vectors[key] = (vector, range(size))
        else:
            vector, _ = entry
        return vector[index]

    values["_read_parameter_vec"] = read_rooted_vector
    circuits = _copy_writer_globals(read_circuit)
    circuits["value"] = SimpleNamespace(**values)
    read_instruction = circuits.get("_read_instruction")
    if isinstance(read_instruction, FunctionType):

        def read_with_control_state(
            file_obj: BinaryIO,
            circuit: Any,
            registers: Any,
            custom_operations: dict[str, Any],
            version: int,
            *args: Any,
            **kwargs: Any,
        ) -> Any:
            reader = read_instruction
            control = (
                python_variable_control_header(file_obj, custom_operations)
                if 13 <= version <= 17
                else None
            )
            if control is not None:
                kind, state = control

                def construct(_cls: type[Any], *params: Any, **options: Any) -> Any:
                    # Qiskit 2.0's supported MCX constructor calls its own
                    # pending-deprecated ancilla helper, even for closed gates.
                    if kind.__name__ == "MCXGate":
                        with _MCX_CONSTRUCTION_WARNING_LOCK, warnings.catch_warnings():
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

                constructor = type(
                    kind.__name__, (kind,), {"__new__": staticmethod(construct)}
                )
                library = SimpleNamespace(
                    **{**vars(circuits["library"]), kind.__name__: constructor}
                )
                reader = _copy_writer_function(
                    read_instruction, {**circuits, "library": library}
                )
            return reader(
                file_obj,
                circuit,
                registers,
                custom_operations,
                version,
                *args,
                **kwargs,
            )

        circuits["_read_instruction"] = read_with_control_state
    read_modern_circuit = circuits["read_circuit"]

    def read_by_version(file_obj: BinaryIO, version: int, **kwargs: Any) -> Any:
        # Historical QPY producers could assign unrelated IDs to the vector's
        # elements. Preserve the older reader's behavior for those formats.
        reader = read_modern_circuit if 13 <= version <= 17 else read_circuit
        return reader(file_obj, version, **kwargs)

    interface = dict(load.__globals__)
    interface["binary_io"] = SimpleNamespace(
        **{**vars(binary_io), "read_circuit": read_by_version}
    )
    return _copy_writer_function(load, interface)


def load_qpy(qpy: Any, handle: BinaryIO) -> list[Any]:
    rust_minimum = getattr(
        getattr(qpy, "common", None), "QPY_RUST_READ_MIN_VERSION", None
    )
    get_version = getattr(qpy, "get_qpy_version", None)
    version = None
    repair_annotations = False
    if isinstance(rust_minimum, int) and callable(get_version):
        version = get_version(handle)
        repair_annotations = version >= rust_minimum
    load = _legacy_qpy_loader(qpy)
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
            circuits = load(handle)
        else:
            payload, labels = recovered
            circuits = _restore_native_gate_labels(load(BytesIO(payload)), labels)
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
            circuits = _restore_native_gate_labels(load(BytesIO(payload)), labels)
        except Exception:
            raise error from None
    if repair_annotations:
        # Restoring a loop index assigns parameters in its body. Register
        # annotated operations with the circuit binder before that assignment.
        circuits = [_restore_annotated_parameters(circuit) for circuit in circuits]
    # The Python reader cannot reconstruct every lexical scope supported by
    # Rust-written artifacts. Its temporary binders can still be unrolled.
    return [
        _decode_circuit(circuit, restore_loops=repair_annotations)
        for circuit in circuits
    ]


def load_qpy_circuits(path: Path | str) -> list[Any]:
    """Load every circuit from a standalone QPY artifact.

    Restore ancilla registers, delays, and parameter bindings for annotated
    operations and vector-backed loop indices. For schedule timings recorded in
    a dataset index, use ``CircuitDataset.load_circuits()``.
    """
    from qiskit import qpy

    with Path(path).open("rb") as handle:
        return load_qpy(qpy, handle)
