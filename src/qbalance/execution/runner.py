# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import inspect
import re
from collections.abc import Iterable, Mapping
from numbers import Integral
from typing import Any, Dict, Optional

from qbalance.errors import OptionalDependencyError
from qbalance.logging import get_logger
from qbalance.utils import (
    _LOOP_JUMPS,
    _classical_operands,
    _contains_measurement,
    _lower_literal_clbit_indices,
    _reachable_measurement_blocks,
    _static_indexed_clbit,
    executable_instruction_parts,
)

log = get_logger(__name__)

_AER_RUNNERS = {
    ("qiskit_aer.backends.aerbackend", "AerBackend"),
    ("qiskit.providers.fake_provider.generic_backend_v2", "GenericBackendV2"),
    ("qiskit_ibm_runtime.fake_provider.fake_backend", "FakeBackendV2"),
}


def _offset_simulator_seed(seed: int, offset: int) -> int:
    """Keep derived simulator seeds in Aer's non-negative signed 64-bit range."""
    return (seed + offset) % (1 << 63)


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
    return AerSimulator.from_backend(backend)


def _prepare_aer_classical_circuits(backend: Any, circuits: Iterable[Any]) -> list[Any]:
    """Prepare classical declarations for the affected versions of Aer."""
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

    for index, circuit in enumerate(prepared):
        has_bool, reads, rewrite = _aer_classical_requirements(circuit)
        if reads:
            raise ValueError(
                f"Aer {aer_version} cannot safely execute reads of standalone "
                "classical variables in conditions or stores."
            )
        if has_bool or rewrite:
            prepared[index] = _copy_aer_classical_circuit(circuit, drop_vars=has_bool)
    return prepared


def _aer_classical_requirements(circuit: Any) -> tuple[bool, bool, bool]:
    """Find unsupported declarations, unsafe reads, and instructions to rewrite."""
    has_vars = getattr(circuit, "num_vars", 0) > 0
    has_control_flow = getattr(circuit, "has_control_flow_op", None)
    if not has_vars and callable(has_control_flow) and not has_control_flow():
        count_ops = getattr(circuit, "count_ops", None)
        if callable(count_ops) and "store" not in count_ops():
            return False, False, False

    from qiskit.circuit.classical import expr, types

    has_bool = has_vars and any(
        isinstance(var.type, types.Bool) for var in circuit.iter_vars()
    )
    rewrite = False
    for operation, qubits, _ in executable_instruction_parts(
        getattr(circuit, "data", None) or (), include_loop_jump=True
    ):
        if operation.name in _LOOP_JUMPS:
            # Keep the jump and drop any dead instructions that follow it.
            rewrite = True
            break
        if has_vars and any(
            variable.standalone
            for operand in _classical_operands(operation, include_write_target=False)
            for variable in expr.iter_vars(expr.lift(operand))
        ):
            return has_bool, True, rewrite
        blocks = _reachable_measurement_blocks(operation)
        rewrite = (
            rewrite
            or _classical_control_needs_anchor(operation, qubits, blocks)
            or _lower_aer_classical_indices(operation) is not operation
        )
        for block in blocks:
            block_has_bool, block_reads, block_rewrite = _aer_classical_requirements(
                block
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
    name = getattr(operation, "name", "")
    return (
        not qubits and bool(blocks) and name in {"if_else", "switch_case", "while_loop"}
    )


def _lower_aer_classical_indices(operation: Any) -> Any:
    """Replace literal indices in classical instructions accepted by Qiskit."""
    from qiskit.circuit import IfElseOp, Store, SwitchCaseOp, WhileLoopOp

    if operation.name == "store":
        target, value = operation.lvalue, operation.rvalue
        lowered_target = _lower_literal_clbit_indices(target)
        lowered_value = _lower_literal_clbit_indices(value)
        if lowered_target is not target or lowered_value is not value:
            return Store(lowered_target, lowered_value)
    elif operation.name in {"if_else", "while_loop"}:
        condition = operation.condition
        lowered = _lower_literal_clbit_indices(condition)
        if lowered is not condition:
            if operation.name == "if_else":
                return IfElseOp(lowered, *operation.blocks, label=operation.label)
            return WhileLoopOp(lowered, operation.blocks[0], label=operation.label)
    elif operation.name == "switch_case":
        target = _static_indexed_clbit(operation.target)
        if target is not None:
            return SwitchCaseOp(
                target, operation.cases_specifier(), label=operation.label
            )
    return operation


def _copy_aer_classical_circuit(circuit: Any, *, drop_vars: bool) -> Any:
    """Copy a circuit with compatible classical storage and branch wiring for Aer."""
    from qiskit.circuit import Qubit
    from qiskit.circuit.classical import expr

    # Aer allocates Bool declarations using a type width that Bool lacks.
    # Since no standalone values are read, their writes can also be omitted.
    prepared = circuit.copy_empty_like(vars_mode="drop" if drop_vars else "alike")
    for operation, qubits, clbits in executable_instruction_parts(
        circuit.data, include_loop_jump=True
    ):
        if drop_vars and operation.name == "store":
            target = operation.lvalue
            variable = target.target if isinstance(target, expr.Index) else target
            if isinstance(variable, expr.Var) and variable.standalone:
                continue
        blocks = _reachable_measurement_blocks(operation)
        if blocks:
            copies = [
                _copy_aer_classical_circuit(block, drop_vars=drop_vars)
                for block in blocks
            ]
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
        prepared.append(_lower_aer_classical_indices(operation), qubits, clbits)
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


def _measures_nothing(circuit: Any) -> bool:
    """Whether ``circuit`` is a real circuit without a single measurement."""
    data = getattr(circuit, "data", None)
    if data is None or not hasattr(circuit, "num_clbits"):
        return False  # not a QuantumCircuit; let the backend decide
    return not _contains_measurement(data)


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
    # Qiskit Counts may already have collapsed different outcomes when the
    # register header covered fewer slots than the circuit. Retrieve raw keys.
    int_outcomes = getattr(counts, "int_outcomes", None)
    if callable(int_outcomes):
        counts = int_outcomes()

    by_outcome: dict[int, int] = {}
    for key, frequency in counts.items():
        if isinstance(key, Integral) and not isinstance(key, bool):
            outcome = int(key)
        elif isinstance(key, str):
            digits = key.replace(" ", "").replace("_", "")
            base = 0 if digits.lower().startswith(("0b", "0x")) else 2
            try:
                outcome = int(digits, base)
            except ValueError as e:
                raise ValueError(f"Invalid backend count key {key!r}.") from e
        else:
            raise ValueError(f"Invalid backend count key {key!r}.")
        if outcome < 0 or outcome.bit_length() > width:
            raise ValueError(f"Backend count key {key!r} does not fit {width} bits.")
        if (
            not isinstance(frequency, Integral)
            or isinstance(frequency, bool)
            or frequency < 0
        ):
            raise ValueError("Backend counts must be non-negative integers.")
        by_outcome[outcome] = by_outcome.get(outcome, 0) + int(frequency)
    return dict(Counts(by_outcome, creg_sizes=registers, memory_slots=width))


def run_counts(
    backend: Any,
    circuit: Any,
    shots: int = 1024,
    seed_simulator: Optional[int] = None,
    seed_transpiler: Optional[int] = None,
) -> Dict[str, int]:
    """Run ``circuit`` on ``backend`` and return its counts.

    A backend without ``run`` is executed through
    ``AerSimulator.from_backend``.  The seeds are passed only to ``run``
    methods that accept them.

    Args:
        backend: Backend to run on.
        circuit: Compiled circuit with at least one measurement
            (measurements inside control-flow blocks count).
        shots (default: 1024): Number of shots, a positive integer.
        seed_simulator (default: None): Simulator seed.
        seed_transpiler (default: None): Transpiler seed, for backends
            whose ``run`` transpiles.

    Returns:
        Counts keyed by Qiskit bitstrings. Numeric outcomes are converted to
        the circuit's memory width. Circuits with classical registers that do
        not partition the memory slots in order use flat bitstrings.

    Raises:
        ValueError: If ``shots`` is not a positive integer, a seed is not an
            integer or ``None`` (booleans are rejected), or the circuit
            measures nothing, or uses standalone classical reads on an
            affected Aer simulator, or if the backend returns invalid counts.
        OptionalDependencyError: If the backend has no ``run`` and
            qiskit-aer is not installed.
    """
    if not isinstance(shots, Integral) or isinstance(shots, bool) or shots <= 0:
        raise ValueError("shots must be a positive integer.")
    if seed_simulator is not None and (
        not isinstance(seed_simulator, Integral) or isinstance(seed_simulator, bool)
    ):
        raise ValueError("seed_simulator must be an integer or None.")
    if seed_transpiler is not None and (
        not isinstance(seed_transpiler, Integral) or isinstance(seed_transpiler, bool)
    ):
        raise ValueError("seed_transpiler must be an integer or None.")

    if _measures_nothing(circuit):
        # Backends answer with an opaque "No counts for experiment <object at
        # 0x...>" long after the job was submitted.
        raise ValueError(
            f"Circuit {getattr(circuit, 'name', '')!r} has no measurements, "
            "so executing it yields no counts."
        )

    b = _ensure_backend(backend)
    (executable,) = _prepare_aer_classical_circuits(b, (circuit,))
    run_callable = b.run

    run_kwargs: Dict[str, Any] = {"shots": int(shots)}
    if seed_simulator is not None:
        run_kwargs["seed_simulator"] = int(seed_simulator)
    if seed_transpiler is not None:
        run_kwargs["seed_transpiler"] = int(seed_transpiler)

    call_kwargs = _prepare_run_kwargs(run_callable, run_kwargs)

    job = run_callable(executable, **call_kwargs)
    result = job.result()

    from qiskit.result import Result

    # Providers can rename an experiment as they submit it. Since this run
    # requested one circuit, a sole Qiskit experiment is unambiguous by index.
    experiment = (
        0 if isinstance(result, Result) and len(result.results) == 1 else executable
    )
    get_counts = result.get_counts
    try:
        counts = get_counts(experiment)
    except TypeError:
        # Some backend adapters expose only a no-argument accessor. Preserve
        # real errors from accessors whose signature accepts the circuit.
        try:
            inspect.signature(get_counts).bind(experiment)
        except (TypeError, ValueError):
            counts = get_counts()
        else:
            raise

    return _canonical_counts(counts, circuit)
