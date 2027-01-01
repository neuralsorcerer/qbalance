# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""QPY transport for library instructions whose constructors need extra data."""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from math import isfinite
from numbers import Complex, Integral, Real
from typing import Any, cast

import numpy as np

from qbalance._qpy_sparse_observable import (
    DriftGenerators,
    decode_pauli_evolution,
    encode_pauli_evolution,
    needs_pauli_evolution_transport,
)

_CARRIER_NAME = "qbalance_library_instruction"
_INVALID = "Invalid QBalance QPY library instruction record"
_ADDERS = ("FullAdderGate", "HalfAdderGate", "ModularAdderGate")
_FLAG_GATES = ("AndGate", "OrGate")
_ORACLES = ("BitFlipOracleGate", "PhaseOracleGate")
_FUNCTION_ARRAYS = ("slope", "offset", "domain", "image", "breakpoints")
_PAULI_ROTATIONS = {
    "LinearPauliRotationsGate": ("slope", "offset"),
    "PolynomialPauliRotationsGate": ("coeffs",),
    "PiecewiseLinearPauliRotationsGate": ("breakpoints", "slopes", "offsets"),
    "PiecewisePolynomialPauliRotationsGate": ("breakpoints", "coeffs"),
}
_NATIVE_DEFINITION_PARAMETERS = {"HamiltonianGate": 2, "PauliGate": 1, "UnitaryGate": 1}
_UNIFORM_PAULI_ROTATIONS = ("UCRXGate", "UCRYGate", "UCRZGate")
_NATIVE_LABEL_GATES = (
    "DiagonalGate",
    "Initialize",
    "QFTGate",
    "StatePreparation",
    *_UNIFORM_PAULI_ROTATIONS,
)
_NATIVE_LIBRARY_NAMES = {
    "DiagonalGate": "diagonal",
    "HamiltonianGate": "hamiltonian",
    "Initialize": "initialize",
    "LinearFunction": "linear_function",
    "PauliEvolutionGate": "PauliEvolution",
    "PauliGate": "pauli",
    "PauliProductMeasurement": "pauli_product_measurement",
    "PauliProductRotationGate": "pauli_product_rotation",
    "PermutationGate": "permutation",
    "QFTGate": "qft",
    "RVGate": "rv",
    "StatePreparation": "state_preparation",
    "UCRXGate": "ucrx",
    "UCRYGate": "ucry",
    "UCRZGate": "ucrz",
    "UnitaryGate": "unitary",
}
_NATIVE_CIRCUIT_NAMES = {
    "Barrier": "barrier",
    "BoxOp": "box",
    "BreakLoopOp": "break_loop",
    "ContinueLoopOp": "continue_loop",
    "ForLoopOp": "for_loop",
    "IfElseOp": "if_else",
    "Store": "store",
    "SwitchCaseOp": "switch_case",
    "WhileLoopOp": "while_loop",
}


def _integer(value: Any) -> int:
    if not isinstance(value, Integral):
        raise ValueError("QPY gate constructor requires an integer value")
    return int(value)


def _coefficient(value: Any) -> int | float:
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real) and isfinite(number := float(value)):
        return number
    raise ValueError("QPY gate transport requires finite real coefficients")


def _valid_coefficient(value: Any) -> bool:
    return type(value) is int or (type(value) is float and isfinite(value))


@cache
def library_instruction_types() -> dict[str, type[Any]]:
    from qiskit.circuit import library
    from qiskit.circuit.library import generalized_gates

    classes = {
        name: kind
        for name in (
            *_ADDERS,
            *_FLAG_GATES,
            *_ORACLES,
            *_PAULI_ROTATIONS,
            *_NATIVE_DEFINITION_PARAMETERS,
            *_UNIFORM_PAULI_ROTATIONS,
            "BitwiseXorGate",
            "DiagonalGate",
            "ExactReciprocalGate",
            "Initialize",
            "InnerProductGate",
            "IntegerComparatorGate",
            "Isometry",
            "LinearAmplitudeFunctionGate",
            "LinearFunction",
            "MCMTGate",
            "MSGate",
            "MultiplierGate",
            "PauliEvolutionGate",
            "PermutationGate",
            "PiecewiseChebyshevGate",
            "QuadraticFormGate",
            "QFTGate",
            "RVGate",
            "StatePreparation",
            "UCGate",
            "UCPauliRotGate",
            "UniformSuperpositionGate",
            "WeightedSumGate",
        )
        if (kind := getattr(library, name, None)) is not None
    }
    if (mcg := getattr(generalized_gates, "MCGupDiag", None)) is not None:
        classes["MCGupDiag"] = mcg
    return classes


def needs_library_transport(operation: Any) -> bool:
    kind = type(operation)
    classes = library_instruction_types()
    if kind in (classes.get("Initialize"), classes["StatePreparation"]):
        # Native QPY can write forward state preparation, but the reader
        # reconstructs an inverse as forward and limits integer masks to u32.
        state = operation._stateprep if kind is classes.get("Initialize") else operation
        return bool(
            state._inverse
            or operation._definition is not None
            or (
                state._from_int
                and (
                    not 0 <= state._params_arg < 1 << 32
                    or len(state.params) != 1
                    or type(state.params[0]) is not complex
                    or state.params[0] != state._params_arg
                )
            )
        )
    if kind is classes.get("RVGate"):
        return bool(
            operation._decomposer.basis != "U" or operation._definition is not None
        )
    if kind is classes.get("PauliEvolutionGate"):
        return needs_pauli_evolution_transport(operation)
    if kind is classes.get("LinearFunction"):
        return (
            operation.original_circuit is not None or operation._definition is not None
        )
    name = kind.__name__
    if name in (
        "DiagonalGate",
        "PermutationGate",
        "QFTGate",
        *_NATIVE_DEFINITION_PARAMETERS,
        *_UNIFORM_PAULI_ROTATIONS,
    ):
        return kind is classes.get(name) and operation._definition is not None
    return kind in classes.values()


def has_literal_library_arguments(operation: Any) -> bool:
    kind = type(operation)
    name = kind.__name__
    if kind is not library_instruction_types().get(name):
        return False
    if name in ("Initialize", "StatePreparation"):
        state = operation._stateprep if name == "Initialize" else operation
        return bool(state._from_int and needs_library_transport(operation))
    if name in _NATIVE_DEFINITION_PARAMETERS or name in _UNIFORM_PAULI_ROTATIONS:
        return operation._definition is not None
    return (
        name == "MSGate"
        or name in _PAULI_ROTATIONS
        or (name == "LinearFunction" and operation.original_circuit is not None)
    )


@cache
def _native_library_label_types() -> dict[str, type[Any]]:
    from qiskit.circuit import library

    return {
        name: kind
        for name in _NATIVE_LABEL_GATES
        if (kind := getattr(library, name, None)) is not None
    }


def _native_controlled_base(operation: Any) -> Any:
    from qiskit.circuit import ControlledGate, library

    if not isinstance(operation, ControlledGate):
        return None
    kind = operation.base_class
    if kind is not ControlledGate and getattr(library, kind.__name__, None) is kind:
        return operation.base_gate
    return None


def library_label_record(
    operation: Any, *, rust_writer: bool
) -> dict[str, str | None] | None:
    from qiskit.circuit import ControlledGate

    kind = type(operation)
    if rust_writer and kind is ControlledGate and operation.label:
        # The Rust reader reconstructs generic controlled gates without their labels.
        return {"class": kind.__name__, "label": operation.label}
    if kind is not _native_library_label_types().get(kind.__name__):
        base = _native_controlled_base(operation)
        if base is None or kind is not operation.base_class:
            return None
        fields: dict[str, str | None] = {}
        if base.label is not None:
            fields["base_label"] = base.label
        canonical = _native_instruction_names().get(type(base))
        if canonical is not None and base._name != canonical:
            fields["base_name"] = base._name
        if not fields:
            return None
        return {
            "class": kind.__name__,
            "base_class": base.base_class.__name__,
            **fields,
        }
    label = operation.label
    if label is None and kind.__name__ != "StatePreparation":
        return None
    return {"class": kind.__name__, "label": label}


def restore_library_label(operation: Any, record: Any) -> Any:
    from qiskit.circuit import ControlledGate

    message = "QBalance QPY label does not match its library instruction"
    if isinstance(record, dict) and ("base_label" in record or "base_name" in record):
        base = _native_controlled_base(operation)
        if (
            base is None
            or record.get("class") != operation.base_class.__name__
            or record.get("base_class") != base.base_class.__name__
            or ("base_label" in record and not isinstance(record["base_label"], str))
            or (
                "base_name" in record
                and (
                    not isinstance(record["base_name"], str)
                    or type(base) not in _native_instruction_names()
                )
            )
        ):
            raise ValueError(message)
        label = record.get("base_label", base.label)
        name = record.get("base_name", base._name)
        if base.label == label and base._name == name:
            return operation
        restored = operation.to_mutable()
        restored.base_gate = base.to_mutable()
        restored.base_gate.label = label
        restored.base_gate.name = name
        return restored

    kind = type(operation)
    if (
        not isinstance(record, dict)
        or record.get("class") != kind.__name__
        or (
            kind is not ControlledGate
            and kind is not _native_library_label_types().get(kind.__name__)
        )
        or "label" not in record
        or (record["label"] is not None and not isinstance(record["label"], str))
    ):
        raise ValueError(message)
    if operation.label == record["label"]:
        return operation
    restored = operation.to_mutable()
    restored.label = record["label"]
    return restored


@cache
def _native_instruction_names() -> dict[type[Any], str]:
    from qiskit import circuit
    from qiskit.circuit import Instruction, library

    names = {}
    for name, operation in library.get_standard_gate_name_mapping().items():
        if isinstance(operation, Instruction):
            names[type(operation)] = name
            names[operation.base_class] = name
    for class_name, name in _NATIVE_LIBRARY_NAMES.items():
        if (kind := getattr(library, class_name, None)) is not None:
            names[kind] = name
    for class_name, name in _NATIVE_CIRCUIT_NAMES.items():
        if (kind := getattr(circuit, class_name, None)) is not None:
            names[kind] = name
    return names


def encode_instruction_name(operation: Any) -> tuple[Any, dict[str, str] | None]:
    canonical = _native_instruction_names().get(type(operation))
    if canonical is None:
        from qbalance._named_instructions import native_base_of_named_instruction

        native_base = native_base_of_named_instruction(operation)
        if native_base is None:
            return operation, None
        carrier = native_base(label=operation.label)
        if carrier.name == operation._name:
            return carrier, None
        return carrier, {"class": native_base.__name__, "name": operation._name}
    if operation._name == canonical:
        return operation, None
    # An open controlled gate computes its displayed name from the base
    # name and control state. Keep the base name so the suffix is added once.
    record = {"class": operation.base_class.__name__, "name": operation._name}
    carrier = operation.to_mutable()
    carrier.name = canonical
    return carrier, record


def restore_instruction_name(operation: Any, record: Any) -> Any:
    from qiskit.circuit import Measure, Reset

    from qbalance._named_instructions import (
        native_base_of_named_instruction,
        rename_native_instruction,
    )

    native_base = native_base_of_named_instruction(operation)
    if (
        (native_base or type(operation)) not in _native_instruction_names()
        or not isinstance(record, dict)
        or record.get("class") != (native_base or operation.base_class).__name__
        or not isinstance(record.get("name"), str)
    ):
        raise ValueError("QBalance QPY name does not match its native instruction")
    if native_base is not None or operation.base_class in (Measure, Reset):
        return rename_native_instruction(operation, record["name"])
    restored = operation.to_mutable()
    restored.name = record["name"]
    return restored


def _rotation_argument(value: Any, *, decode: bool = False) -> Any:
    if isinstance(value, (list, tuple)):
        items = (_rotation_argument(item, decode=decode) for item in value)
        return list(items) if decode else tuple(items)
    return value


def encode_library_instruction(
    operation: Any,
    register_rng: Callable[[Any], int],
    *,
    fingerprint: bool = False,
) -> tuple[Any, dict[str, Any]]:
    from qiskit.circuit import ControlledGate, Gate, Instruction, QuantumCircuit

    kind = type(operation).__name__
    record: dict[str, Any] = {
        "class": kind,
        "name": operation.name,
        "label": operation.label,
    }
    params = operation.params
    if kind in ("Isometry", "MCGupDiag"):
        record.update(
            zero=int(operation.num_ancillas_zero),
            dirty=int(operation.num_ancillas_dirty),
        )
        if kind == "Isometry":
            record["epsilon"] = float(operation._epsilon)
        else:
            record["controls"] = int(operation.num_controls)
    elif kind == "UCGate":
        simplify, controls = operation.simp_contr
        record.update(
            diagonal=bool(operation.up_to_diagonal),
            simplify=bool(simplify),
            controls=sorted(controls),
        )
    elif kind == "UCPauliRotGate" or kind in _UNIFORM_PAULI_ROTATIONS:
        record["axis"] = operation.rot_axes
    elif kind in ("Initialize", "StatePreparation"):
        state = operation._stateprep if kind == "Initialize" else operation
        if kind == "StatePreparation":
            record["inverse"] = bool(state._inverse)
        if state._from_label:
            record["input"] = "label"
        elif state._from_int:
            # Synthesis uses the live parameter, while inverse construction
            # uses the original integer, which can exceed binary64 precision.
            record.update(
                input="mask",
                mask=hex(state._params_arg),
            )
        else:
            record["input"] = "amplitudes"
    elif kind == "UniformSuperpositionGate":
        if not isinstance(params[0], Integral):
            raise ValueError("Uniform superposition needs an integer state count")
        record["states"] = int(params[0])
        params = []
    elif kind in _ADDERS or kind == "MultiplierGate":
        record["state_qubits"] = int(operation._num_state_qubits)
        if kind == "MultiplierGate":
            record["result_qubits"] = int(operation._num_result_qubits)
    elif kind in _FLAG_GATES:
        flags = operation.flags
        record["flags"] = None if flags is None else [_integer(flag) for flag in flags]
    elif kind in _ORACLES:
        from qiskit.synthesis.boolean.boolean_expression import BooleanExpression

        expression = operation.boolean_expression
        if type(expression) is not BooleanExpression:
            raise ValueError("QPY oracle transport requires a Qiskit BooleanExpression")
        record.update(expression=expression.expression, variables=list(expression.args))
    elif kind in _PAULI_ROTATIONS:
        auxiliary_qubits = 1
        if kind == "PiecewiseLinearPauliRotationsGate":
            auxiliary_qubits += len(operation.breakpoints) > 1
        elif kind == "PiecewisePolynomialPauliRotationsGate":
            auxiliary_qubits += operation.num_compare
        record.update(
            state_qubits=operation.num_qubits - auxiliary_qubits,
            basis=operation.basis,
        )
        # These constructor values do not bind through the enclosing circuit.
        params = [
            tuple(
                _rotation_argument(getattr(operation, field))
                for field in _PAULI_ROTATIONS[kind]
            )
        ]
    elif kind == "ExactReciprocalGate":
        record.update(
            scaling=_coefficient(operation.scaling), signed=bool(operation.neg_vals)
        )
    elif kind == "PiecewiseChebyshevGate":
        function = operation.f_x
        if callable(function):
            if not fingerprint:
                raise ValueError(
                    "Cannot export a piecewise Chebyshev gate with a Python callable"
                )
            # The gate implements its precomputed polynomials. Hash these
            # without reevaluating the function or serializing its code.
            function = None
        else:
            function = _coefficient(function)
        record.update(
            function=function,
            state_qubits=int(operation.num_state_qubits),
            degree=int(operation.degree),
            breakpoints=[_integer(item) for item in operation.breakpoints],
            polynomials=[
                [_coefficient(item) for item in row] for row in operation.polynomials
            ],
        )
    elif kind == "BitwiseXorGate":
        record["amount"] = _integer(operation.amount)
    elif kind == "IntegerComparatorGate":
        record["value"] = _integer(operation.value)
        record["geq"] = bool(operation.geq)
    elif kind == "WeightedSumGate":
        record["state_qubits"] = int(operation.num_state_qubits)
        record["weights"] = [_integer(weight) for weight in params]
        params = []
    elif kind == "QuadraticFormGate":
        record.update(
            result_qubits=int(operation.num_result_qubits),
            quadratic=[
                [_coefficient(item) for item in row] for row in operation.quadratic
            ],
            linear=[_coefficient(item) for item in operation.linear],
            offset=_coefficient(operation.offset),
        )
    elif kind == "PauliEvolutionGate":
        params = encode_pauli_evolution(operation, record, register_rng)
    elif kind == "RVGate":
        record["basis"] = operation._decomposer.basis
    elif kind == "MSGate" and isinstance(params[0], list):
        # Matrix entries remain opaque to circuit parameter binding.
        params = [tuple(tuple(row) for row in params[0])]
    elif kind == "LinearFunction":
        record["definition_supplied"] = operation._definition is not None
        # Stock QPY rebuilds from the matrix, dropping the stored definition and
        # original circuit. Keep any original circuit opaque in the carrier.
        params = [operation.linear]
        if operation.original_circuit is not None:
            params.append((operation.original_circuit,))
    elif kind == "QFTGate":
        definition = operation._definition
        record["definition_supplied"] = definition is not None
        if definition is None and not fingerprint:
            definition = operation.copy().definition
        carrier = Gate(_CARRIER_NAME, operation.num_qubits, [])
        carrier.definition = definition
        return carrier, record
    elif kind == "LinearAmplitudeFunctionGate":
        record["state_qubits"] = (
            operation.num_qubits - 1 - (len(operation.breakpoints) > 1)
        )
        for key in _FUNCTION_ARRAYS:
            record[key] = [float(item) for item in getattr(operation, key)]
        record["rescaling_factor"] = float(operation.rescaling_factor)
        if not isfinite(record["rescaling_factor"]) or any(
            not isfinite(item) for key in _FUNCTION_ARRAYS for item in record[key]
        ):
            raise ValueError("Amplitude function QPY transport requires finite values")
    elif kind == "MCMTGate":
        controls = operation.num_ctrl_qubits
        definition = operation._definition
        record.update(
            name=operation._name,
            controls=controls,
            targets=operation.num_target_qubits,
            control_state=operation.ctrl_state,
            definition_supplied=definition is not None,
        )
        if definition is None:
            if fingerprint:
                definition = QuantumCircuit(
                    operation.num_qubits, name="qbalance_mcmt_fingerprint"
                )
            else:
                closed = operation.copy()
                closed.ctrl_state = (1 << controls) - 1
                definition = closed.definition
        return (
            ControlledGate(
                _CARRIER_NAME,
                operation.num_qubits,
                params,
                num_ctrl_qubits=controls,
                definition=definition,
                ctrl_state=operation.ctrl_state,
                base_gate=operation.base_gate,
            ),
            record,
        )

    # Store the numeric arguments using QPY's native array and scalar formats.
    carrier = Instruction(_CARRIER_NAME, operation.num_qubits, 0, params)
    carrier.definition = operation._definition
    if kind in ("Initialize", "StatePreparation") or (
        kind == "RVGate" and not operation.is_parameterized()
    ):
        record["definition_supplied"] = carrier._definition is not None
        if carrier._definition is None and not fingerprint:
            definition = operation.copy().definition
            if kind == "Initialize":
                # A generated Initialize body contains another StatePreparation.
                # Expand it so a stock reader cannot clamp a wide nested mask.
                definition = definition.decompose(
                    library_instruction_types()["StatePreparation"]
                )
            carrier.definition = definition
    if kind == "LinearFunction" and carrier._definition is None and not fingerprint:
        carrier.definition = operation.copy().definition
        carrier.definition.name = _CARRIER_NAME
    return carrier, record


def decode_library_instruction(
    carrier: Any, record: Any, generators: DriftGenerators
) -> Any:
    from qiskit.circuit import ControlledGate, Gate, Instruction, QuantumCircuit

    if (
        not isinstance(record, dict)
        or not isinstance(record.get("name"), str)
        or not (record.get("label") is None or isinstance(record["label"], str))
    ):
        raise ValueError(_INVALID)

    kind = record.get("class")
    if not isinstance(kind, str):
        raise ValueError(_INVALID)
    constructor = library_instruction_types().get(kind)
    expected = {"MCMTGate": ControlledGate, "QFTGate": Gate}.get(kind, Instruction)
    if (
        constructor is None
        or type(carrier) is not expected
        or carrier._name != _CARRIER_NAME
        or carrier.num_clbits
    ):
        raise ValueError(_INVALID)

    definition = carrier._definition
    if (
        kind in ("Initialize", "StatePreparation", "RVGate")
        and "definition_supplied" in record
    ):
        supplied = record["definition_supplied"]
        if type(supplied) is not bool or definition is None:
            raise ValueError(_INVALID)
        if not supplied:
            definition = None
    if kind == "MCMTGate":
        controls, targets, state, supplied = (
            record.get("controls"),
            record.get("targets"),
            record.get("control_state"),
            record.get("definition_supplied"),
        )
        if (
            type(controls) is not int
            or controls != carrier.num_ctrl_qubits
            or type(targets) is not int
            or targets < 1
            or controls + targets != carrier.num_qubits
            or type(state) is not int
            or state != carrier.ctrl_state
            or type(supplied) is not bool
            or carrier.base_gate is None
            or definition is None
        ):
            raise ValueError(_INVALID)
        operation = constructor(carrier.base_gate, controls, targets, ctrl_state=state)
        if not supplied:
            definition = None
    elif kind == "QFTGate":
        supplied = record.get("definition_supplied")
        if carrier.params or type(supplied) is not bool or definition is None:
            raise ValueError(_INVALID)
        operation = constructor(carrier.num_qubits)
        if not supplied:
            definition = None
    elif kind == "LinearFunction":
        supplied = record.get("definition_supplied")
        params = carrier.params
        if (
            len(params) not in (1, 2)
            or not isinstance(matrix := params[0], np.ndarray)
            or matrix.dtype != np.bool_
            or matrix.shape != (carrier.num_qubits, carrier.num_qubits)
            or type(supplied) is not bool
            or (len(params) == 1 and not supplied)
            or definition is None
        ):
            raise ValueError(_INVALID)
        operation = constructor(matrix)
        if len(params) == 2:
            items = params[1]
            if (
                not isinstance(items, tuple)
                or len(items) != 1
                or not isinstance(items[0], QuantumCircuit)
            ):
                raise ValueError(_INVALID)
            # The circuit may have been edited since the matrix was computed.
            operation.params = [operation.linear, items[0]]
        if not supplied:
            definition = None
    elif kind == "DiagonalGate":
        if definition is None or not all(
            isinstance(value, complex) for value in carrier.params
        ):
            raise ValueError(_INVALID)
        operation = constructor(carrier.params)
    elif kind in _NATIVE_DEFINITION_PARAMETERS:
        if (
            definition is None
            or len(carrier.params) != _NATIVE_DEFINITION_PARAMETERS[kind]
        ):
            raise ValueError(_INVALID)
        operation = constructor(*carrier.params)
    elif kind == "PermutationGate":
        if (
            definition is None
            or len(carrier.params) != 1
            or not isinstance(pattern := carrier.params[0], np.ndarray)
            or pattern.dtype != np.int32
            or pattern.shape != (carrier.num_qubits,)
        ):
            raise ValueError(_INVALID)
        operation = constructor(pattern)
    elif kind in ("Isometry", "MCGupDiag"):
        zero, dirty = record.get("zero"), record.get("dirty")
        if (
            len(carrier.params) != 1
            or type(zero) is not int
            or type(dirty) is not int
            or zero < 0
            or dirty < 0
        ):
            raise ValueError(_INVALID)
        if kind == "Isometry":
            epsilon = record.get("epsilon")
            if not isinstance(epsilon, (int, float)):
                raise ValueError(_INVALID)
            operation = constructor(carrier.params[0], zero, dirty, epsilon)
        else:
            controls = record.get("controls")
            if type(controls) is not int or controls < 0:
                raise ValueError(_INVALID)
            operation = constructor(carrier.params[0], controls, zero, dirty)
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
    elif kind in _UNIFORM_PAULI_ROTATIONS:
        axis = record.get("axis")
        if definition is None or axis not in ("X", "Y", "Z"):
            raise ValueError(_INVALID)
        operation = constructor(carrier.params)
        operation.rot_axes = axis
    elif kind in ("Initialize", "StatePreparation"):
        state_options: dict[str, bool] = {}
        if kind == "StatePreparation":
            inverse = record.get("inverse")
            if type(inverse) is not bool:
                raise ValueError(_INVALID)
            state_options["inverse"] = inverse
        mode = record.get("input")
        if mode == "label" and all(isinstance(item, str) for item in carrier.params):
            operation = constructor("".join(carrier.params), **state_options)
        elif mode == "mask" and "mask" in record:
            digits = record["mask"]
            if (
                not isinstance(digits, str)
                or "definition_supplied" not in record
                or len(carrier.params) != 1
                or not isinstance(carrier.params[0], Complex)
            ):
                raise ValueError(_INVALID)
            try:
                authored_mask = int(digits, 16)
            except ValueError as error:
                raise ValueError(_INVALID) from error
            if hex(authored_mask) != digits:
                raise ValueError(_INVALID)
            operation = constructor(authored_mask, carrier.num_qubits, **state_options)
            operation.params[0] = carrier.params[0]
        elif mode == "mask" and len(carrier.params) == 1:
            mask = carrier.params[0]
            if not isinstance(mask, Complex):
                raise ValueError(_INVALID)
            mask = complex(mask)
            if mask.imag or not mask.real.is_integer():
                raise ValueError(_INVALID)
            operation = constructor(int(mask.real), carrier.num_qubits, **state_options)
        elif mode == "amplitudes":
            operation = constructor(carrier.params, **state_options)
        else:
            raise ValueError(_INVALID)
    elif kind == "UniformSuperpositionGate":
        states = record.get("states")
        if carrier.params or type(states) is not int:
            raise ValueError(_INVALID)
        operation = constructor(states, carrier.num_qubits)
    elif kind in _FLAG_GATES:
        flags = record.get("flags")
        if (
            carrier.params
            or "flags" not in record
            or (
                flags is not None
                and (
                    not isinstance(flags, list)
                    or any(type(flag) is not int for flag in flags)
                )
            )
        ):
            raise ValueError(_INVALID)
        operation = constructor(carrier.num_qubits - 1, flags)
    elif kind in _ORACLES:
        expression, variables = record.get("expression"), record.get("variables")
        if (
            carrier.params
            or not isinstance(expression, str)
            or not isinstance(variables, list)
            or not all(isinstance(variable, str) for variable in variables)
            or len(set(variables)) != len(variables)
        ):
            raise ValueError(_INVALID)
        operation = constructor(expression, var_order=variables)
        if operation.boolean_expression.args != variables:
            raise ValueError(_INVALID)
    elif kind in _PAULI_ROTATIONS:
        states, basis = record.get("state_qubits"), record.get("basis")
        fields = _PAULI_ROTATIONS[kind]
        if (
            type(states) is not int
            or states < 0
            or not isinstance(basis, str)
            or len(carrier.params) != 1
            or not isinstance(carrier.params[0], tuple)
            or len(carrier.params[0]) != len(fields)
        ):
            raise ValueError(_INVALID)
        rotation_options = dict(
            zip(fields, _rotation_argument(carrier.params[0], decode=True), strict=True)
        )
        operation = constructor(states, basis=basis, **rotation_options)
    elif kind == "ExactReciprocalGate":
        scaling, signed = record.get("scaling"), record.get("signed")
        if (
            carrier.params
            or not _valid_coefficient(scaling)
            or type(signed) is not bool
        ):
            raise ValueError(_INVALID)
        operation = constructor(carrier.num_qubits - 1, scaling, signed)
    elif kind == "PiecewiseChebyshevGate":
        function, states, degree, breakpoints, polynomials = (
            record.get("function"),
            record.get("state_qubits"),
            record.get("degree"),
            record.get("breakpoints"),
            record.get("polynomials"),
        )
        if (
            carrier.params
            or not _valid_coefficient(function)
            or type(states) is not int
            or states < 0
            or type(degree) is not int
            or not isinstance(breakpoints, list)
            or not breakpoints
            or any(type(item) is not int for item in breakpoints)
            or not isinstance(polynomials, list)
            or not all(
                isinstance(row, list)
                and row
                and all(_valid_coefficient(item) for item in row)
                for row in polynomials
            )
        ):
            raise ValueError(_INVALID)
        operation = constructor(function, states, degree, breakpoints)
        operation.polynomials = polynomials
    elif kind == "BitwiseXorGate":
        amount = record.get("amount")
        if carrier.params or type(amount) is not int:
            raise ValueError(_INVALID)
        operation = constructor(carrier.num_qubits, amount)
    elif kind == "InnerProductGate":
        if carrier.params or carrier.num_qubits % 2:
            raise ValueError(_INVALID)
        operation = constructor(carrier.num_qubits // 2)
    elif kind == "IntegerComparatorGate":
        value, geq = record.get("value"), record.get("geq")
        if carrier.params or type(value) is not int or type(geq) is not bool:
            raise ValueError(_INVALID)
        operation = constructor(carrier.num_qubits - 1, value, geq)
    elif kind == "WeightedSumGate":
        states, weights = record.get("state_qubits"), record.get("weights")
        if (
            carrier.params
            or type(states) is not int
            or not isinstance(weights, list)
            or any(type(weight) is not int for weight in weights)
        ):
            raise ValueError(_INVALID)
        operation = constructor(states, weights)
    elif kind == "QuadraticFormGate":
        result, quadratic, linear, offset = (
            record.get("result_qubits"),
            record.get("quadratic"),
            record.get("linear"),
            record.get("offset"),
        )
        if (
            carrier.params
            or type(result) is not int
            or not isinstance(quadratic, list)
            or not all(
                isinstance(row, list)
                and len(row) == len(quadratic)
                and all(_valid_coefficient(item) for item in row)
                for row in quadratic
            )
            or not isinstance(linear, list)
            or not all(_valid_coefficient(item) for item in linear)
            or not _valid_coefficient(offset)
        ):
            raise ValueError(_INVALID)
        operation = constructor(result, quadratic or None, linear or None, offset)
    elif kind == "PauliEvolutionGate":
        operation = decode_pauli_evolution(
            constructor, carrier.params, record, generators
        )
    elif kind == "RVGate":
        basis = record.get("basis")
        if len(carrier.params) != 3 or not isinstance(basis, str):
            raise ValueError(_INVALID)
        operation = constructor(*carrier.params, basis=basis)
    elif kind == "MSGate":
        if len(carrier.params) != 1:
            raise ValueError(_INVALID)
        operation = constructor(carrier.num_qubits, carrier.params[0])
    elif kind in (*_ADDERS, "MultiplierGate", "LinearAmplitudeFunctionGate"):
        states = record.get("state_qubits")
        if carrier.params or type(states) is not int or states < 1:
            raise ValueError(_INVALID)
        if kind == "MultiplierGate":
            result = record.get("result_qubits")
            if type(result) is not int:
                raise ValueError(_INVALID)
            operation = constructor(states, result)
        elif kind == "LinearAmplitudeFunctionGate":
            options = [record.get(key) for key in _FUNCTION_ARRAYS]
            factor = record.get("rescaling_factor")
            if (
                not all(
                    isinstance(items, list)
                    and items
                    and all(
                        type(item) in (int, float) and isfinite(item) for item in items
                    )
                    for items in options
                )
                or not isinstance(factor, (int, float))
                or not isfinite(factor)
            ):
                raise ValueError(_INVALID)
            slope, offset, domain, image, breakpoints = cast(list[list[float]], options)
            operation = constructor(
                states,
                slope,
                offset,
                tuple(domain),
                tuple(image),
                rescaling_factor=factor,
                breakpoints=breakpoints,
            )
        else:
            operation = constructor(states)
    else:
        raise ValueError(_INVALID)

    if operation.num_qubits != carrier.num_qubits:
        raise ValueError(_INVALID)
    operation.definition = definition
    operation.name = record["name"]
    operation.label = record.get("label")
    return operation
