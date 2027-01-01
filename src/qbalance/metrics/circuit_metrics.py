# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from typing import Any, Dict

from qiskit.circuit import Operation
from qiskit.circuit.library import TdgGate, TGate

from qbalance.utils import (
    _is_measurement,
    executed_operation_count,
    operation_depth,
    operation_size,
    two_qubit_operation_count,
)


def _representable_count(count: int) -> int | float:
    """Use the usual float representation when it preserves the count."""
    try:
        value = float(count)
    except OverflowError:
        return count
    return value if value == count else count


def _matches_instruction(
    operation: Any, instruction_types: tuple[type, ...], names: tuple[str, ...]
) -> bool:
    """Recognize typed instructions and lightweight circuit stand-ins."""
    if isinstance(operation, Operation):
        return isinstance(operation, instruction_types)
    return getattr(operation, "name", "") in names


def extract_circuit_metrics(circuit: Any) -> Dict[str, int | float]:
    """Return structural metrics of ``circuit``.

    ``depth`` and ``size`` count operations only: barriers and delays are
    directives, not operations (see :func:`qbalance.utils.operation_depth`).
    ``width`` is the number of qubits, ``two_qubit_ops`` counts operations
    on exactly two qubits, ``measures`` the measurements, including those in
    authored readout definitions, and ``t_count``
    the ``t`` and ``tdg`` gates.  Every count is of what one shot executes: a
    control-flow instruction contributes what its blocks run (see
    :func:`qbalance.utils.control_flow_cost`).

    Args:
        circuit: The circuit, typically a compiled one.

    Returns:
        ``depth``, ``size``, ``width``, ``two_qubit_ops``, ``measures`` and
        ``t_count``. Counts are floats when exactly representable and integers
        otherwise.
    """
    meas = executed_operation_count(
        circuit,
        lambda operation, qargs: _is_measurement(operation),
        active_definitions=frozenset(),
    )
    t = executed_operation_count(
        circuit,
        lambda operation, qargs: _matches_instruction(
            operation, (TGate, TdgGate), ("t", "tdg")
        ),
    )
    counts = {
        "depth": operation_depth(circuit),
        "size": operation_size(circuit),
        "width": int(circuit.num_qubits),
        "two_qubit_ops": two_qubit_operation_count(circuit),
        "measures": meas,
        "t_count": t,
    }
    return {name: _representable_count(count) for name, count in counts.items()}
