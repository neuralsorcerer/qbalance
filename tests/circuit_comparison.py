# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from qiskit import QuantumCircuit


def without_final_measurements(circuit: QuantumCircuit) -> QuantumCircuit:
    """Copy the circuit without its final measurements, keeping its layout."""
    unmeasured = circuit.copy()
    layout = unmeasured.layout
    # Qiskit 2.2 re-adds the same quantum registers during removal. Clear the
    # copy's layout for that step and restore it for operator comparisons.
    unmeasured._layout = None
    unmeasured.remove_final_measurements()
    unmeasured._layout = layout
    return unmeasured
