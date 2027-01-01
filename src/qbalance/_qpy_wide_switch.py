# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Preserve register conditions and switch labels limited by QPY wire formats."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

_WIDE_CASE = 1 << 63
_INVALID = "Invalid QBalance QPY wide switch"


def _balanced_combine(terms: list[Any], combine: Callable[[Any, Any], Any]) -> Any:
    # Balance the tree so large case groups do not hit the QPY expression
    # recursion limit merely because they contain many labels.
    while len(terms) > 1:
        joined = [
            combine(terms[index], terms[index + 1])
            for index in range(0, len(terms) - 1, 2)
        ]
        if len(terms) % 2:
            joined.append(terms[-1])
        terms = joined
    return terms[0]


def _selector(target: Any, groups: list[list[int | None]]) -> Any:
    from qiskit.circuit.classical import expr, types

    target = expr.lift(target)
    index_type = types.Uint(len(groups).bit_length())
    terms = []
    for index, labels in enumerate(groups, start=1):
        comparisons = [
            expr.equal(target, expr.Value(int(value), target.type))
            for value in labels
            if value is not None
        ]
        if comparisons:
            predicate = _balanced_combine(comparisons, expr.logic_or)
            terms.append(
                expr.mul(
                    expr.cast(predicate, index_type), expr.Value(index, index_type)
                )
            )
    # The original case table has unique labels, so at most one group
    # contributes its index. Zero has no explicit case.
    return _balanced_combine(terms, expr.bit_or)


def _compact_cases(groups: list[list[int | None]]) -> list[tuple[Any, ...]]:
    from qiskit.circuit import CASE_DEFAULT

    return [
        (CASE_DEFAULT,) if None in labels else (index,)
        for index, labels in enumerate(groups, start=1)
    ]


def _register_predicate(register: Any, labels: list[int | None]) -> Any:
    from qiskit.circuit.classical import expr

    identity = expr.equal(register, register)
    if None in labels:
        return identity
    comparisons = []
    for value in labels:
        assert value is not None
        conditions = [
            expr.lift(bit) if value & (1 << index) else expr.logic_not(bit)
            for index, bit in enumerate(register)
        ]
        comparisons.append(_balanced_combine(conditions, expr.logic_and))
    return expr.logic_and(_balanced_combine(comparisons, expr.logic_or), identity)


def encode_wide_condition(register: Any, value: int) -> Any:
    from qiskit.circuit.classical import expr

    # A widened comparison to a value outside the register's range is false.
    # Retain the register identity without a literal that may overflow.
    if value.bit_length() > len(register):
        return expr.logic_and(False, expr.equal(register, register))
    return _register_predicate(register, [value])


def decode_wide_condition(predicate: Any, value: Any) -> tuple[Any, int]:
    from qiskit.circuit.classical import expr

    register = _predicate_register(predicate)
    if (
        type(value) is not int
        or value < _WIDE_CASE
        or register is None
        or (
            predicate != encode_wide_condition(register, value)
            and predicate != expr.lift_legacy_condition((register, value))
        )
    ):
        raise ValueError("Invalid QBalance QPY register predicate")
    return register, value


def decode_clbit_condition(condition: Any, integer: Any) -> tuple[Any, int]:
    """Restore a nonzero legacy integer from its true single-bit carrier."""
    from qiskit.circuit import Clbit

    error = "Invalid QBalance QPY classical-bit predicate"
    if (
        not isinstance(condition, tuple)
        or len(condition) != 2
        or not isinstance(condition[0], Clbit)
        or type(condition[1]) not in (bool, int)
        or condition[1] != 1
        or not isinstance(integer, str)
    ):
        raise ValueError(error)
    try:
        value = int(integer, 16)
    except ValueError as exc:
        raise ValueError(error) from exc
    if value in (0, 1) or hex(value) != integer:
        raise ValueError(error)
    return condition[0], value


def ambiguous_legacy_register_name(name: str) -> bool:
    return not name or name.startswith("\x00")


def decode_legacy_register_condition(predicate: Any, value: Any) -> tuple[Any, int]:
    from qiskit.circuit.classical import expr

    register = _predicate_register(predicate)
    if (
        type(value) is not int
        or not 0 <= value < _WIDE_CASE
        or register is None
        or not ambiguous_legacy_register_name(register.name)
        or predicate != expr.lift_legacy_condition((register, value))
    ):
        raise ValueError("Invalid QBalance QPY register predicate")
    return register, value


def decode_legacy_register_reference(target: Any) -> Any:
    from qiskit.circuit import ClassicalRegister
    from qiskit.circuit.classical import expr

    if (
        not isinstance(target, expr.Var)
        or not isinstance(target.var, ClassicalRegister)
        or not ambiguous_legacy_register_name(target.var.name)
        or target != expr.lift(target.var)
    ):
        raise ValueError("Invalid QBalance QPY register reference")
    return target.var


def _register_switch(
    operation: Any, entry: Any, register: Any, groups: list[list[int | None]]
) -> tuple[Any, tuple[Any, ...]]:
    from qiskit import QuantumCircuit
    from qiskit.circuit import IfElseOp
    from qiskit.circuit.classical import expr

    qubits = entry.qubits
    clbits = tuple(dict.fromkeys((*entry.clbits, *register)))
    captures = tuple(
        dict.fromkeys(
            capture for block in operation.blocks for capture in block.iter_captures()
        )
    )

    def scope(instruction: Any) -> Any:
        circuit = QuantumCircuit(
            list(qubits), list(clbits), captures=captures, name="qbalance_switch_scope"
        )
        circuit.add_register(register)
        circuit.append(
            instruction, qubits, clbits[: instruction.num_clbits], copy=False
        )
        return circuit

    blocks = operation.blocks
    if len(clbits) != len(entry.clbits):
        blocks = tuple(scope(IfElseOp(expr.lift(True), block)) for block in blocks)
    has_default = None in groups[-1]
    if has_default and len(groups) == 1:
        return (
            IfElseOp(
                _register_predicate(register, groups[0]),
                blocks[0],
                label=operation.label,
            ),
            clbits,
        )

    fallback = blocks[-1] if has_default else None
    for index in range(len(groups) - has_default - 1, -1, -1):
        branch = IfElseOp(
            _register_predicate(register, groups[index]),
            blocks[index],
            fallback,
            label=operation.label if index == 0 else None,
        )
        if index == 0:
            return branch, clbits
        fallback = scope(branch)
    raise ValueError(_INVALID)


def encode_wide_switch(
    operation: Any, entry: Any
) -> tuple[Any, dict[str, Any] | None, tuple[Any, ...]]:
    from qiskit.circuit import CASE_DEFAULT, ClassicalRegister, SwitchCaseOp
    from qiskit.circuit.classical import expr

    groups = [
        [None if value is CASE_DEFAULT else value for value in labels]
        for labels, _ in operation.cases_specifier()
    ]
    if not any(
        value is not None and value >= _WIDE_CASE for group in groups for value in group
    ):
        return operation, None, entry.clbits
    original_register = isinstance(operation.target, ClassicalRegister)
    target = expr.lift(operation.target)
    register = target.var if isinstance(target, expr.Var) else None
    record = {
        "cases": groups,
        "register_target": original_register,
        "label": operation.label,
        "name": operation.name,
    }
    if isinstance(register, ClassicalRegister):
        carrier, clbits = _register_switch(operation, entry, register, groups)
        record["extra_clbits"] = len(clbits) - len(entry.clbits)
        return carrier, record, clbits
    carrier = SwitchCaseOp(
        _selector(target, groups),
        zip(_compact_cases(groups), operation.blocks, strict=True),
        label=operation.label,
    )
    return carrier, record, entry.clbits


def _target_from_selector(selector: Any) -> Any:
    from qiskit.circuit.classical import expr

    term = selector
    while isinstance(term, expr.Binary) and term.op == expr.Binary.Op.BIT_OR:
        term = term.left
    if (
        not isinstance(term, expr.Binary)
        or term.op != expr.Binary.Op.MUL
        or not isinstance(term.left, expr.Cast)
    ):
        raise ValueError(_INVALID)
    predicate = term.left.operand
    while (
        isinstance(predicate, expr.Binary) and predicate.op == expr.Binary.Op.LOGIC_OR
    ):
        predicate = predicate.left
    if not isinstance(predicate, expr.Binary) or predicate.op != expr.Binary.Op.EQUAL:
        raise ValueError(_INVALID)
    return predicate.left


def _predicate_register(predicate: Any) -> Any:
    from qiskit.circuit import ClassicalRegister
    from qiskit.circuit.classical import expr

    if isinstance(predicate, expr.Binary) and predicate.op == expr.Binary.Op.LOGIC_AND:
        predicate = predicate.right
    if not isinstance(predicate, expr.Binary) or predicate.op != expr.Binary.Op.EQUAL:
        return None
    target = predicate.left
    if isinstance(target, expr.Cast):
        target = target.operand
    if isinstance(target, expr.Var) and isinstance(target.var, ClassicalRegister):
        return target.var
    return None


def _register_switch_blocks(
    carrier: Any, groups: list[list[int | None]], extra: Any
) -> tuple[Any, list[Any]]:
    from qiskit.circuit import IfElseOp
    from qiskit.circuit.classical import expr

    if (
        type(carrier) is not IfElseOp
        or type(extra) is not int
        or not 0 <= extra <= carrier.num_clbits
    ):
        raise ValueError(_INVALID)
    register = _predicate_register(carrier.condition)
    if register is None:
        raise ValueError(_INVALID)
    blocks = []
    branch = carrier
    for index, group in enumerate(groups):
        if type(branch) is not IfElseOp or branch.condition != _register_predicate(
            register, group
        ):
            raise ValueError(_INVALID)
        blocks.append(branch.blocks[0])
        if index + 1 == len(groups):
            if len(branch.blocks) != 1:
                raise ValueError(_INVALID)
            break
        if len(branch.blocks) != 2:
            raise ValueError(_INVALID)
        fallback = branch.blocks[1]
        if index + 2 == len(groups) and None in groups[-1]:
            blocks.append(fallback)
            break
        if len(fallback.data) != 1:
            raise ValueError(_INVALID)
        next_entry = fallback.data[0]
        if next_entry.qubits != tuple(fallback.qubits) or next_entry.clbits != tuple(
            fallback.clbits
        ):
            raise ValueError(_INVALID)
        branch = next_entry.operation

    if extra:
        originals = []
        for block in blocks:
            if len(block.data) != 1:
                raise ValueError(_INVALID)
            entry = block.data[0]
            inner = entry.operation
            if (
                type(inner) is not IfElseOp
                or inner.condition != expr.lift(True)
                or len(inner.blocks) != 1
                or entry.qubits != tuple(block.qubits)
                or entry.clbits != tuple(block.clbits[:-extra])
            ):
                raise ValueError(_INVALID)
            originals.append(inner.blocks[0])
        blocks = originals
    return register, blocks


def decode_wide_switch(carrier: Any, record: Any) -> Any:
    from qiskit.circuit import CASE_DEFAULT, SwitchCaseOp
    from qiskit.circuit.classical import expr

    if not isinstance(record, dict):
        raise ValueError(_INVALID)
    groups = record.get("cases")
    label = record.get("label")
    name = record.get("name")
    register_target = record.get("register_target")
    if (
        not isinstance(groups, list)
        or not groups
        or not isinstance(name, str)
        or not (label is None or isinstance(label, str))
        or type(register_target) is not bool
        or not all(
            isinstance(group, list)
            and group
            and all(label is None or isinstance(label, int) for label in group)
            for group in groups
        )
        or not any(
            value is not None and value >= _WIDE_CASE
            for group in groups
            for value in group
        )
    ):
        raise ValueError(_INVALID)

    if "extra_clbits" in record:
        register, blocks = _register_switch_blocks(
            carrier, groups, record["extra_clbits"]
        )
        target = register if register_target else expr.lift(register)
    else:
        if (
            register_target
            or type(carrier) is not SwitchCaseOp
            or [labels for labels, _ in carrier.cases_specifier()]
            != _compact_cases(groups)
        ):
            raise ValueError(_INVALID)
        target = _target_from_selector(carrier.target)
        if carrier.target != _selector(target, groups):
            raise ValueError(_INVALID)
        blocks = carrier.blocks
    cases = [
        (tuple(CASE_DEFAULT if value is None else value for value in labels), block)
        for labels, block in zip(groups, blocks, strict=True)
    ]
    operation = SwitchCaseOp(target, cases, label=label)
    operation.name = name
    return operation


def switch_case_scope(
    encoding: dict[str, Any], instruction: str, index: int, record: dict[str, Any]
) -> dict[str, Any]:
    """Find the original case's metadata in the nested wire representation."""
    groups = record["cases"]
    default = None in groups[index] and len(groups) > 1
    route = ["1"] * (index - default) + ["1" if default else "0"]
    if record["extra_clbits"]:
        route.append("0")
    for arm in route:
        encoding = encoding.get("children", {}).get(f"{instruction}.{arm}", {})
        instruction = "0"
    return encoding
