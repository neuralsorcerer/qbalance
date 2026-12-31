# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from typing import Any

from qiskit.circuit import Barrier, ControlFlowOp, Gate, Store
from qiskit.circuit.library import CXGate, RXGate, SwapGate, XGate
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.transpiler import AnalysisPass, TransformationPass
from qiskit.transpiler.exceptions import TranspilerError

from qbalance.transpile._target_operations import (
    make_target_alias_gate,
    target_alias_name_is_safe,
    target_alias_source,
    target_name_conflicts,
)
from qbalance.transpile.noise_aware_layout import (
    _gate_registration_supported,
    _target_gate_alias,
)
from qbalance.utils import _replace_control_flow_blocks

_HAS_REQUIRED_ALIAS = "qbalance_has_required_target_alias"
_ALREADY_IN_ALIAS_BASIS = "qbalance_already_in_required_alias_basis"


def _uses_legacy_open_cx_registration(
    target: Any, operation: Any, qubits: tuple[int, ...]
) -> bool:
    return (
        isinstance(operation, CXGate)
        and operation.base_class is CXGate
        and operation.ctrl_state == 0
        and operation.name == "cx_o0"
        and _gate_registration_supported(target, "cx", operation, qubits)
        and not _gate_registration_supported(target, operation.name, operation, qubits)
    )


class _TargetNamedGate(Gate):
    """A gate carrying its target name while Qiskit looks up its calibration."""

    def __init__(self, name: str, original: Gate, *, keep_if_scheduled: bool) -> None:
        super().__init__(
            name, original.num_qubits, original.params, label=original.label
        )
        self.original = original
        self.keep_if_scheduled = keep_if_scheduled


class SelectTimedNativeGates(TransformationPass):
    """Use a timed target registration when the chosen gate has no duration."""

    def __init__(
        self, target: Any, aliases: dict[str, list[str]], durations: Any
    ) -> None:
        super().__init__()
        self._target = target
        self._aliases = aliases
        self._alias_names = {
            name
            for intrinsic, names in aliases.items()
            for name in names
            if name != intrinsic
        }
        self._durations = durations

    def _has_duration(
        self, gate: Gate, name: str, qubits: tuple[int, ...], unit: str
    ) -> bool:
        from qbalance.transpile._dd_padding import _calibrated_duration

        try:
            duration = _calibrated_duration(
                gate, list(qubits), self._durations, unit, lookup=name
            )
        except TranspilerError:
            return False
        return duration is not None

    def _source_gate(self, gate: Gate) -> Gate | None:
        if isinstance(gate, _TargetNamedGate):
            return gate.original if gate.keep_if_scheduled else None
        if type(gate) is Gate and gate.name in self._alias_names:
            registered = self._target.operation_from_name(gate.name)
            return target_alias_source(gate, gate.name, registered)
        return gate if gate.name in self._aliases else None

    def _timed_replacement(
        self, gate: Gate, original: Gate, qubits: tuple[int, ...], unit: str
    ) -> Gate:
        if original.label != gate.label:
            original = original.to_mutable()
            original.label = gate.label
        if (
            original.name != gate.name
            and _gate_registration_supported(
                self._target, original.name, original, qubits
            )
            and self._has_duration(original, original.name, qubits, unit)
        ):
            return original
        for name in self._aliases.get(original.name, ()):
            if (
                name not in (gate.name, original.name)
                and target_alias_name_is_safe(name, original)
                and _gate_registration_supported(self._target, name, original, qubits)
                and self._has_duration(original, name, qubits, unit)
            ):
                return make_target_alias_gate(name, original)
        return gate

    def run(self, dag: Any) -> Any:
        from qbalance.transpile._dd_padding import _duration_units

        unit = (
            "dt"
            if self._durations.dt is not None
            or _duration_units(self._durations) == {"dt"}
            else "s"
        )
        for node in dag.gate_nodes():
            gate = node.op
            original = self._source_gate(gate)
            if original is None:
                continue
            qubits = tuple(dag.find_bit(bit).index for bit in node.qargs)
            if not self._has_duration(gate, gate.name, qubits, unit):
                replacement = self._timed_replacement(gate, original, qubits, unit)
                if replacement is not gate:
                    dag.substitute_node(node, replacement, inplace=True)
        return dag


class TargetGateNames(TransformationPass):
    """Apply or restore gate aliases in a circuit laid out on physical wires."""

    def __init__(
        self,
        target: Any = None,
        aliases: dict[str, list[str]] | None = None,
        *,
        calibrate: bool = False,
    ):
        super().__init__()
        self._target = target
        self._aliases = aliases or {}
        self._calibrate = calibrate

    def _named_gate(
        self, operation: Gate, qubits: tuple[int, ...], *, scheduled: bool
    ) -> Any:
        original = (
            operation.original if isinstance(operation, _TargetNamedGate) else operation
        )
        if self._target is None:
            if (
                scheduled
                and isinstance(operation, _TargetNamedGate)
                and operation.keep_if_scheduled
            ):
                return make_target_alias_gate(operation.name, original)
            return original
        if type(original) is Gate and original.name in self._target.operation_names:
            registered = self._target.operation_from_name(original.name)
            if target_alias_source(original, original.name, registered) is not None:
                self.property_set[_HAS_REQUIRED_ALIAS] = True
                return original
        names = self._aliases.get(original.name, [])
        needs_registered_name = isinstance(
            original, (XGate, RXGate, SwapGate, CXGate)
        ) and original.base_class in (
            XGate,
            RXGate,
            SwapGate,
            CXGate,
        )
        required = bool(names) and (
            original.name not in self._target.operation_names
            or target_name_conflicts(self._target, original, qubits)
        )
        if required or self._calibrate:
            names = [
                name
                for name in names
                if name == original.name or target_alias_name_is_safe(name, original)
            ]
        name = _target_gate_alias(
            self._target,
            original,
            qubits,
            names,
            calibrate=self._calibrate or (required and needs_registered_name),
        )
        if name is None and _uses_legacy_open_cx_registration(
            self._target, original, qubits
        ):
            # Keep the existing temporary spelling for this target and
            # restore the typed open CX at the end of the preset.
            name = "cx"
            required = False
        if name is None:
            return original
        if required:
            # Keep the registered name when the intrinsic spelling would not
            # dispatch this operation on the selected physical wires.
            self.property_set[_HAS_REQUIRED_ALIAS] = True
            return make_target_alias_gate(name, original)
        keep_if_scheduled = self._calibrate and target_alias_name_is_safe(
            name, original
        )
        if (
            isinstance(operation, _TargetNamedGate)
            and name == operation.name
            and keep_if_scheduled == operation.keep_if_scheduled
        ):
            return operation
        return _TargetNamedGate(name, original, keep_if_scheduled=keep_if_scheduled)

    def _rewrite(self, dag: Any, physical: tuple[int, ...], starts: Any = None) -> bool:
        changed = False
        for node in dag.op_nodes():
            operation = node.op
            qubits = tuple(physical[dag.find_bit(bit).index] for bit in node.qargs)
            if isinstance(operation, Gate):
                replacement = self._named_gate(
                    operation, qubits, scheduled=starts is not None and node in starts
                )
            elif isinstance(operation, ControlFlowOp):
                blocks = []
                for block in operation.blocks:
                    child = circuit_to_dag(block)
                    blocks.append(
                        dag_to_circuit(child) if self._rewrite(child, qubits) else block
                    )
                replacement = (
                    _replace_control_flow_blocks(operation, blocks)
                    if any(
                        old is not new
                        for old, new in zip(operation.blocks, blocks, strict=True)
                    )
                    else operation
                )
            else:
                continue
            if replacement is not operation:
                # Earlier Qiskit releases include the operation in schedule keys.
                start = (
                    starts.pop(node) if starts is not None and node in starts else None
                )
                renamed = dag.substitute_node(node, replacement, inplace=True)
                if start is not None:
                    starts[renamed] = start
                changed = True
        return changed

    def run(self, dag: Any) -> Any:
        self._rewrite(
            dag, tuple(range(dag.num_qubits())), self.property_set["node_start_time"]
        )
        return dag


class CheckTargetAliasBasis(AnalysisPass):
    """Check exact physical support before bypassing redundant basis translation."""

    def __init__(
        self,
        target: Any,
        *,
        require_alias: bool = True,
        protected_pulses_property: str | None = None,
    ):
        super().__init__()
        self._target = target
        self._require_alias = require_alias
        self._protected_pulses_property = protected_pulses_property

    def _in_basis(self, dag: Any, physical: tuple[int, ...]) -> bool:
        for node in dag.op_nodes():
            operation = node.op
            if isinstance(operation, (Barrier, Store)):
                continue
            qubits = tuple(physical[dag.find_bit(bit).index] for bit in node.qargs)
            source = (
                operation.original
                if isinstance(operation, _TargetNamedGate)
                else operation
            )
            if not _gate_registration_supported(
                self._target, operation.name, source, qubits
            ):
                return False
            if isinstance(operation, ControlFlowOp) and not all(
                self._in_basis(circuit_to_dag(block), qubits)
                for block in operation.blocks
            ):
                return False
        return True

    def run(self, dag: Any) -> None:
        protected_pulses = (
            self._protected_pulses_property is not None
            and self.property_set[self._protected_pulses_property]
        )
        self.property_set[_ALREADY_IN_ALIAS_BASIS] = (
            not self._require_alias
            or self.property_set[_HAS_REQUIRED_ALIAS]
            or protected_pulses
        ) and self._in_basis(dag, tuple(range(dag.num_qubits())))
