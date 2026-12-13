# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""QPY transport for library instructions whose constructors need extra data."""

from __future__ import annotations

from functools import cache
from numbers import Complex, Integral
from typing import Any

_CARRIER_NAME = "qbalance_library_instruction"
_INVALID = "Invalid QBalance QPY library instruction record"


@cache
def library_instruction_types() -> dict[str, type[Any]]:
    from qiskit.circuit import library

    return {
        name: kind
        for name in (
            "Isometry",
            "StatePreparation",
            "UCGate",
            "UCPauliRotGate",
            "UniformSuperpositionGate",
        )
        if (kind := getattr(library, name, None)) is not None
    }


def needs_library_transport(operation: Any) -> bool:
    kind = type(operation)
    classes = library_instruction_types()
    if kind is classes["StatePreparation"]:
        # Native QPY can write forward state preparation, but the reader
        # reconstructs an inverse as the forward operation.
        return bool(operation._inverse)
    return kind in classes.values()


def encode_library_instruction(operation: Any) -> tuple[Any, dict[str, Any]]:
    from qiskit.circuit import Instruction

    kind = type(operation).__name__
    record: dict[str, Any] = {
        "class": kind,
        "name": operation.name,
        "label": operation.label,
    }
    params = operation.params
    if kind == "Isometry":
        record.update(
            zero=int(operation.num_ancillas_zero),
            dirty=int(operation.num_ancillas_dirty),
            epsilon=float(operation._epsilon),
        )
    elif kind == "UCGate":
        simplify, controls = operation.simp_contr
        record.update(
            diagonal=bool(operation.up_to_diagonal),
            simplify=bool(simplify),
            controls=sorted(controls),
        )
    elif kind == "UCPauliRotGate":
        record["axis"] = operation.rot_axes
    elif kind == "StatePreparation":
        record["inverse"] = bool(operation._inverse)
        if operation._from_label:
            record["input"] = "label"
        elif operation._from_int:
            record["input"] = "mask"
        else:
            record["input"] = "amplitudes"
    elif kind == "UniformSuperpositionGate":
        if not isinstance(params[0], Integral):
            raise ValueError("Uniform superposition needs an integer state count")
        record["states"] = int(params[0])
        params = []

    # Store the numeric arguments using QPY's native array and scalar formats.
    return Instruction(_CARRIER_NAME, operation.num_qubits, 0, params), record


def decode_library_instruction(carrier: Any, record: Any) -> Any:
    from qiskit.circuit import Instruction

    if (
        type(carrier) is not Instruction
        or carrier.name != _CARRIER_NAME
        or carrier.num_clbits
        or not isinstance(record, dict)
        or not isinstance(record.get("name"), str)
        or not (record.get("label") is None or isinstance(record["label"], str))
    ):
        raise ValueError(_INVALID)

    kind = record.get("class")
    constructor = (
        library_instruction_types().get(kind) if isinstance(kind, str) else None
    )
    if constructor is None:
        raise ValueError(_INVALID)

    if kind == "Isometry":
        zero, dirty, epsilon = (
            record.get("zero"),
            record.get("dirty"),
            record.get("epsilon"),
        )
        if (
            len(carrier.params) != 1
            or type(zero) is not int
            or type(dirty) is not int
            or zero < 0
            or dirty < 0
            or not isinstance(epsilon, (int, float))
        ):
            raise ValueError(_INVALID)
        operation = constructor(carrier.params[0], zero, dirty, epsilon)
    elif kind == "UCGate":
        diagonal, simplify, controls = (
            record.get("diagonal"),
            record.get("simplify"),
            record.get("controls"),
        )
        if (
            type(diagonal) is not bool
            or type(simplify) is not bool
            or not isinstance(controls, list)
            or any(
                type(index) is not int or not 1 <= index < carrier.num_qubits
                for index in controls
            )
            or len(controls) != len(set(controls))
            or (not simplify and controls)
        ):
            raise ValueError(_INVALID)
        count = len(controls) if simplify else carrier.num_qubits - 1
        if count < 0 or len(carrier.params) != 1 << count:
            raise ValueError(_INVALID)
        # The parameters already hold the simplified list. Construct without
        # simplifying again, then restore the original width and control wires.
        operation = constructor(carrier.params, diagonal, mux_simp=False)
        operation.num_qubits = carrier.num_qubits
        operation.simp_contr = (simplify, set(controls))
    elif kind == "UCPauliRotGate":
        axis = record.get("axis")
        if axis not in ("X", "Y", "Z"):
            raise ValueError(_INVALID)
        operation = constructor(carrier.params, axis)
    elif kind == "StatePreparation":
        inverse = record.get("inverse")
        if type(inverse) is not bool:
            raise ValueError(_INVALID)
        mode = record.get("input")
        if mode == "label" and all(isinstance(item, str) for item in carrier.params):
            operation = constructor("".join(carrier.params), inverse=inverse)
        elif mode == "mask" and len(carrier.params) == 1:
            mask = carrier.params[0]
            if not isinstance(mask, Complex):
                raise ValueError(_INVALID)
            mask = complex(mask)
            if mask.imag or not mask.real.is_integer():
                raise ValueError(_INVALID)
            operation = constructor(int(mask.real), carrier.num_qubits, inverse=inverse)
        elif mode == "amplitudes":
            operation = constructor(carrier.params, inverse=inverse)
        else:
            raise ValueError(_INVALID)
    elif kind == "UniformSuperpositionGate":
        states = record.get("states")
        if carrier.params or type(states) is not int:
            raise ValueError(_INVALID)
        operation = constructor(states, carrier.num_qubits)
    else:
        raise ValueError(_INVALID)

    if operation.num_qubits != carrier.num_qubits:
        raise ValueError(_INVALID)
    operation.definition = carrier.definition
    operation.name = record["name"]
    operation.label = record.get("label")
    return operation
