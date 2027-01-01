# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Keep calibrated instruction names through Qiskit's packed circuit copies."""

from typing import Any, cast

from qiskit import QuantumCircuit
from qiskit.circuit import ControlFlowOp, Measure, Reset


class _NamedMeasure(Measure):
    _standard_instruction_type = None


class _NamedReset(Reset):
    _standard_instruction_type = None


_MEASURE_TYPES = (Measure, type(Measure()), _NamedMeasure)
_RESET_TYPES = (Reset, type(Reset()), _NamedReset)


def native_base_of_named_instruction(
    operation: Any,
) -> type[Measure] | type[Reset] | None:
    """Get the native form of a QBalance carrier without asking Qiskit to pack it."""
    if type(operation) is _NamedMeasure:
        return cast(type[Measure], Measure)
    if type(operation) is _NamedReset:
        return cast(type[Reset], Reset)
    return None


def native_instruction_name(operation: Any) -> str | None:
    """Recognize the built-in instructions and their approved named forms."""
    if type(operation) in _MEASURE_TYPES:
        return "measure"
    if type(operation) in _RESET_TYPES:
        return "reset"
    return None


def rename_native_instruction(operation: Measure | Reset, name: str) -> Measure | Reset:
    """Copy a readout or reset with a name that survives DAG conversions."""
    if isinstance(operation, Measure):
        return (
            Measure(label=operation.label)
            if name == "measure"
            else _NamedMeasure(label=operation.label).copy(name)
        )
    return (
        Reset(label=operation.label)
        if name == "reset"
        else _NamedReset(label=operation.label).copy(name)
    )


def preserve_native_instruction_names(circuit: Any) -> Any:
    """Copy authored Measure and Reset aliases before Qiskit packs the circuit."""
    if not isinstance(circuit, QuantumCircuit):
        return circuit
    from qbalance.utils import _replace_control_flow_blocks

    replacements = {}
    for index, entry in enumerate(circuit.data):
        operation = entry.operation
        if isinstance(operation, ControlFlowOp):
            blocks = tuple(
                preserve_native_instruction_names(block) for block in operation.blocks
            )
            if any(
                new is not old
                for new, old in zip(blocks, operation.blocks, strict=True)
            ):
                replacements[index] = _replace_control_flow_blocks(operation, blocks)
        elif isinstance(operation, (Measure, Reset)) and (
            (native := native_instruction_name(operation)) is not None
            and operation.name != native
            and native_base_of_named_instruction(operation) is None
        ):
            replacements[index] = rename_native_instruction(operation, operation.name)
    if not replacements:
        return circuit
    copied = circuit.copy_empty_like()
    copied.data = [
        entry.replace(operation=replacements[index]) if index in replacements else entry
        for index, entry in enumerate(circuit.data)
    ]
    return copied
