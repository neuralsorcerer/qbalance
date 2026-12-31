# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence

from qbalance.errors import OptionalDependencyError, QBalanceError
from qbalance.execution.runner import (
    _complete_readout_counts,
    _register_separators,
    _with_separators,
)
from qbalance.logging import get_logger
from qbalance.utils import backend_display_name, validate_integral

log = get_logger(__name__)


class _CalibrationSimulator:
    """A simulator that prepares M3 jobs for its own options and basis.

    mthree submits its calibration circuits through ``backend.run`` and offers
    no way to seed them, so on a simulator the calibration -- and with it the
    mitigated result -- changed from one run to the next.  Everything mthree
    reads besides ``run`` (``configuration()``, ``name``, ``version``,
    ``properties()``) is forwarded to the wrapped backend, which is never
    modified: its own options stay as the caller set them. Calibration prep
    that falls outside the target basis is translated on its physical wires.
    """

    def __init__(
        self, backend: Any, seed: Optional[int], *, target: Any, x_replacement: Any
    ):
        self._backend = backend
        self._seed = None if seed is None else int(seed)
        self._target = target
        self._x_replacement = x_replacement
        self._jobs = 0

    def __getattr__(self, name: str) -> Any:
        # Read the wrapped backend from __dict__: before __init__ has set it
        # (copy and pickle create instances that way), ``self._backend``
        # would re-enter this method forever.
        try:
            backend = self.__dict__["_backend"]
        except KeyError:
            raise AttributeError(name) from None
        return getattr(backend, name)

    def run(self, run_input: Any, **options: Any) -> Any:
        """Run the calibration on its original physical qubits."""
        if self._target is not None or self._x_replacement is not None:
            from qbalance.execution.runner import _prepare_aer_pulse_aliases

            batch = isinstance(run_input, list)
            circuits = list(run_input) if batch else [run_input]
            if self._target is not None:
                from qbalance.transpile.suppression import translate_twirled_instances

                try:
                    circuits = translate_twirled_instances(
                        circuits, self._target, transform="M3 calibration"
                    )
                except QBalanceError:
                    # Aer can run the verified X replacement even when its
                    # declared native basis cannot synthesize X. Restrict
                    # this fallback to the preparation and readout circuits
                    # that M3 generates.
                    original = run_input if batch else [run_input]
                    if self._x_replacement is None or not _is_mthree_calibration_batch(
                        original
                    ):
                        raise
            if self._x_replacement is not None:
                circuits = [
                    _replace_calibration_x(circuit, self._x_replacement)
                    for circuit in circuits
                ]
            circuits = _prepare_aer_pulse_aliases(self._backend, circuits)
            run_input = circuits if batch else circuits[0]
        if self._seed is not None:
            from qbalance.execution.runner import _offset_simulator_seed

            # Ensembles reserve negative stream indices for calibration.
            options.setdefault(
                "seed_simulator", _offset_simulator_seed(self._seed, -self._jobs)
            )
            self._jobs += 1
        return self._backend.run(run_input, **options)


def _is_local_simulator(backend: Any) -> bool:
    """Whether mthree would treat ``backend`` as a simulator.

    That is mthree's own test: the configuration says so (Aer), or the name
    marks a device snapshot (qiskit-ibm-runtime's ``fake_*`` backends report
    the device's configuration but run on Aer).
    """
    try:
        if getattr(backend.configuration(), "simulator", False):
            return True
    except Exception:
        return False
    return "fake" in backend_display_name(backend)


def _accepts_seed(backend: Any) -> bool:
    """Whether ``backend.run`` takes a ``seed_simulator`` keyword."""
    from qbalance.execution.runner import _prepare_run_kwargs

    run = getattr(backend, "run", None)
    return callable(run) and bool(_prepare_run_kwargs(run, {"seed_simulator": 0}))


def _aer_calibration_x_replacement(backend: Any) -> Any | None:
    """Represent a calibration X when Aer filters it out of the runtime basis."""
    from qbalance.execution.runner import _is_stock_aer_simulator

    if (
        not _is_stock_aer_simulator(backend)
        or "x" in backend.configuration().basis_gates
    ):
        return None

    from qiskit.circuit.library import PauliGate, UnitaryGate, XGate
    from qiskit_aer.backends.backend_utils import BASIS_GATES
    from qiskit_aer.noise import NoiseModel

    noise = getattr(backend.options, "noise_model", None)
    if noise is not None and (
        type(noise) is not NoiseModel or noise._custom_noise_passes
    ):
        return None

    supported = BASIS_GATES[backend.options.method]
    if "x" in getattr(noise, "noise_instructions", ()):
        # A labelled unitary keeps X's attached noise. Aer dispatches the
        # Pauli opcode without gate noise, even when it has an explicit label.
        if "unitary" in supported:
            return UnitaryGate(XGate().to_matrix(), label="x")
    elif "pauli" in supported:
        return PauliGate("X")
    return None


def _replace_calibration_x(circuit: Any, replacement: Any) -> Any:
    """Replace intrinsic X preparation on the same physical wires."""
    from qiskit.circuit.library import XGate

    if "x" not in circuit.count_ops():
        return circuit
    prepared = circuit.copy_empty_like()
    for entry in circuit.data:
        if entry.operation.base_class is XGate:
            entry = entry.replace(operation=replacement)
        prepared.append(entry)
    return prepared


def _is_mthree_calibration_batch(circuits: Sequence[Any]) -> bool:
    """Check for the standard instructions used to generate M3 calibration."""
    from qiskit.circuit import Barrier, Measure, Reset
    from qiskit.circuit.library import XGate

    allowed = (Barrier, Measure, Reset, XGate)
    return all(
        entry.operation.base_class in allowed and entry.operation.label is None
        for circuit in circuits
        for entry in circuit.data
    )


def _local_calibration_system(backend: Any, seed: Optional[int]) -> Any:
    """Seed locally and check calibration prep on the simulator's physical wires."""
    from qiskit.circuit.library import XGate

    from qbalance.transpile.noise_aware_layout import _gate_registration_supported

    target = getattr(backend, "target", None)
    supports = getattr(target, "instruction_supported", None)
    width = getattr(target, "num_qubits", None)
    preparation = XGate()
    if not callable(supports) or (
        isinstance(width, int)
        and all(
            _gate_registration_supported(target, "x", preparation, (qubit,))
            for qubit in range(width)
        )
    ):
        target = None
    seed = seed if seed is not None and _accepts_seed(backend) else None
    x_replacement = _aer_calibration_x_replacement(backend)
    if seed is None and target is None and x_replacement is None:
        return backend
    return _CalibrationSimulator(
        backend, seed, target=target, x_replacement=x_replacement
    )


def _calibration_system(backend: Any, seed: Optional[int] = None) -> Any:
    """Return the backend M3 should run its calibration circuits on.

    mthree reads ``backend.configuration()``, which Qiskit's
    ``GenericBackendV2`` (every ``fake:generic`` spec) does not provide, so M3
    failed on those backends every time.  ``GenericBackendV2`` executes on an
    Aer simulator carrying ``NoiseModel.from_backend(self)`` by default.
    Calibrate on a private ``AerSimulator.from_backend`` with the active noise
    model if the fake backend has already run. That measures the same readout
    channel even after the caller changes ``backend.options.noise_model`` and
    allows setting ``seed`` without side effects.

    Any other local simulator (``aer:`` specs, ``fake:ibm`` snapshots) is
    calibrated on itself, with every calibration job run under ``seed`` (see
    :class:`_CalibrationSimulator`).  Either way a given ``seed`` makes the
    calibration -- and the mitigated result -- reproducible. Backends without
    a run method use the same Aer fallback as execution. A runnable hardware
    backend calibrates on the device.
    """
    from qiskit.providers import BackendV2

    if isinstance(backend, BackendV2) and not callable(getattr(backend, "run", None)):
        from qbalance.execution.runner import _ensure_backend

        backend = _ensure_backend(backend)
    if callable(getattr(backend, "configuration", None)):
        if _is_local_simulator(backend):
            return _local_calibration_system(backend, seed)
        return backend
    try:
        from qiskit.providers.fake_provider import GenericBackendV2
    except Exception:  # pragma: no cover - qiskit always provides it
        return backend
    if not isinstance(backend, GenericBackendV2):
        return backend
    try:
        from qiskit_aer import AerSimulator
    except Exception:
        # Without Aer, GenericBackendV2 runs noiselessly and there is no
        # readout channel to calibrate; let mthree report the problem.
        return backend
    from qbalance.backends.aer import _aer_from_backend

    simulator = _aer_from_backend(backend, AerSimulator)
    if isinstance(getattr(backend, "_sim", None), AerSimulator):
        # A readout-only model can omit X from its own basis. Keep the native
        # backend basis so the calibration's X preparation still executes.
        simulator.set_options(
            basis_gates=backend.operation_names, noise_model=backend.options.noise_model
        )
    if seed is not None:
        simulator.set_options(seed_simulator=int(seed))
    return _local_calibration_system(simulator, seed)


def _validated_readout_counts(counts: Mapping[str, int]) -> Dict[str, int]:
    """Restore the observed outcomes of one binary classical memory layout."""
    observed = {}
    width = None
    for key, count in _complete_readout_counts(counts).items():
        count = validate_integral("counts value", count, non_negative=True)
        # M3 chooses the correction basis from the keys. An explicit zero
        # bin represents the same observations as an omitted bin.
        if not count:
            continue
        bits = key.replace(" ", "") if isinstance(key, str) else ""
        if not bits or bits.strip("01"):
            raise ValueError("observed count keys must be binary bitstrings")
        if width is not None and len(bits) != width:
            raise ValueError("observed count keys must all have the same width")
        width = len(bits)
        observed[key] = count
    return observed


def _without_separators(counts: Mapping[str, int]) -> Dict[str, int]:
    """Return ``counts`` keyed by bitstrings with register separators removed."""
    merged: Dict[str, int] = {}
    for key, value in counts.items():
        bits = key.replace(" ", "")
        merged[bits] = merged.get(bits, 0) + value
    return merged


class _KeyLayout:
    """Where the bits M3 corrects sit inside Qiskit count keys.

    A count key has one character per classical bit, classical bit 0
    rightmost, with a space between registers.  M3 needs exactly one character
    per measured qubit, so keys are projected onto the measured bits for the
    correction and expanded back afterwards. Bits outside the measurement
    map must have a fixed value, which can be nonzero after a classical store.
    """

    def __init__(self, counts: Mapping[str, int], clbits: Optional[Sequence[int]]):
        template = next((key for key, count in counts.items() if count > 0), "")
        self.template = _register_separators(counts)
        self.reference = template.replace(" ", "")
        self.width = len(self.reference)
        self.clbits = (
            None if clbits is None else [validate_integral("clbit", c) for c in clbits]
        )
        if self.clbits is not None and any(
            c < 0 or c >= self.width for c in self.clbits
        ):
            raise ValueError(
                f"clbits {self.clbits} do not fit count keys of {self.width} bits"
            )
        if self.clbits is not None and len(set(self.clbits)) != len(self.clbits):
            raise ValueError("clbits must identify distinct classical bits")

    def project(self, counts: Mapping[str, int]) -> Dict[str, int]:
        """Return ``counts`` keyed by the measured bits only, in M3's order."""
        if self.clbits is None:
            return _without_separators(counts)
        projected: Dict[str, int] = {}
        fixed = set(range(self.width)).difference(self.clbits)
        for key, value in counts.items():
            bits = key.replace(" ", "")
            if len(bits) != self.width:
                raise ValueError("count keys must all have the same width")
            if value and any(bits[-1 - c] != self.reference[-1 - c] for c in fixed):
                raise ValueError("classical bits outside the measurement map vary")
            reduced = "".join(bits[len(bits) - 1 - c] for c in reversed(self.clbits))
            projected[reduced] = projected.get(reduced, 0) + value
        return projected

    def expand(self, reduced: str) -> str:
        """Return the full count key for a key over the measured bits."""
        if self.clbits is None:
            return _with_separators(reduced, self.template)
        chars = list(self.reference)
        for index, clbit in enumerate(self.clbits):
            chars[self.width - 1 - clbit] = reduced[len(reduced) - 1 - index]
        return _with_separators("".join(chars), self.template)


def _validated_measured_qubits(qubits: Sequence[int]) -> List[int]:
    """Validate physical addresses without removing repeated measurements."""
    return [validate_integral("measured qubit", q, non_negative=True) for q in qubits]


def _project_readout_counts(
    counts: Mapping[str, int], clbits: Optional[Sequence[int]], measured_width: int
) -> tuple[_KeyLayout, Dict[str, int]]:
    """Check the measurement map and prepare its observed correction basis."""
    layout = _KeyLayout(counts, clbits)
    width = layout.width if layout.clbits is None else len(layout.clbits)
    if not measured_width or width != measured_width:
        raise ValueError(
            "measured_qubits must identify one physical qubit per projected readout bit"
        )
    return layout, layout.project(counts)


def _normalize_probabilities(probs: Mapping[str, float]) -> Dict[str, float]:
    """Ensure the returned M3 probabilities have unit mass."""
    # M3's solve and projection can retain single-precision roundoff. Entropy
    # and maximum-probability metrics consume this mapping directly.
    total = math.fsum(probs.values())
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError("M3 returned an invalid probability normalization")
    return {key: value / total for key, value in probs.items()}


def apply_mthree_mitigation(
    backend: Any,
    raw_counts: Dict[str, int],
    measured_qubits: List[int],
    shots: Optional[int] = None,
    calibration_shots: int = 10_000,
    clbits: Optional[Sequence[int]] = None,
) -> Dict[str, float]:
    """Apply M3 readout mitigation to one counts mapping.

    The readout of ``measured_qubits`` is calibrated on the backend (for
    ``GenericBackendV2``, which mthree cannot calibrate, on
    ``AerSimulator.from_backend(backend)``), the counts are corrected, and
    the result is projected onto the nearest probability distribution.
    Pass counts exactly as measured, before any untwirling. The correction
    basis includes only outcomes with positive counts.

    Args:
        backend: Backend the counts were measured on.
        raw_counts: Counts as returned by the backend.
        measured_qubits: Physical qubit feeding each classical bit, ordered by
            classical bit index.  Getting this order wrong degrades the
            correction silently rather than failing.
        shots (default: None): Accepted for call-site symmetry and recorded by
            callers; mthree derives the shot count from ``raw_counts`` and takes
            its calibration budget from ``calibration_shots``, so this value is
            not used here.
        calibration_shots (default: 10000): Positive integer shot budget for calibration.
        clbits (default: None): Classical bit each entry of ``measured_qubits``
            writes (see :func:`qbalance.utils.measured_clbits`).  Needed when
            the counts carry classical bits no measurement writes; ``None``
            means every bit of the keys is measured, in order.

    Returns:
        Mitigated probabilities keyed like ``raw_counts``. Register separators
        and the fixed values of bits outside the measurement map are preserved
        when the key format represents every memory slot. Qiskit ``Counts``
        with incomplete register coverage use full-width flat bitstrings.

    Raises:
        OptionalDependencyError: If mthree is not installed.
        ValueError: If a count is not a non-negative integer, there are
            no observed shots, or observed keys are nonbinary or differ in
            width. Also raised when ``clbits`` names a bit outside the count
            keys, repeats a bit, or leaves out a bit whose value varies, or
            when ``measured_qubits`` includes an invalid physical index or
            does not match the projected width, or the calibration budget is invalid.
        Exception: Whatever mthree raises when it cannot calibrate the
            backend (``GenericBackendV2`` without qiskit-aer, for one).
    """
    try:
        import mthree
    except Exception as e:  # pragma: no cover
        raise OptionalDependencyError(
            "mthree is required (install qbalance[mitigation])"
        ) from e

    calibration_shots = validate_integral(
        "calibration_shots", calibration_shots, positive=True
    )
    measured_qubits = _validated_measured_qubits(measured_qubits)
    complete_counts = _validated_readout_counts(raw_counts)
    if not complete_counts:
        raise ValueError("raw_counts must contain at least one shot")
    layout, projected = _project_readout_counts(
        complete_counts, clbits, len(measured_qubits)
    )
    mit = mthree.M3Mitigation(_calibration_system(backend))
    # Calibration prepares each physical wire once. Correction still needs
    # a calibration matrix for every position in the measured bitstring.
    # Correction immediately needs the calibration. With asynchronous M3,
    # failures during result processing can escape only as thread exceptions.
    mit.cals_from_system(
        list(dict.fromkeys(measured_qubits)), calibration_shots, async_cal=False
    )
    quasi = mit.apply_correction(projected, measured_qubits)
    # Widen the solve's weights before M3 adds its projection offset.
    # A NumPy float32 scalar can round that offset back to single precision.
    for key, weight in quasi.items():
        quasi[key] = float(weight)
    probs = quasi.nearest_probability_distribution()  # best-effort true probs
    # Convert to python dict, keyed like the counts that came in.
    return _normalize_probabilities(
        {layout.expand(key): float(value) for key, value in probs.items()}
    )


def mitigate_twirled_counts(
    backend: Any,
    raw_counts: Sequence[Dict[str, int]],
    flip_maps: Sequence[Dict[int, int]],
    measured_qubits: List[int],
    calibration_shots: int = 10_000,
    seed: Optional[int] = None,
    clbits: Optional[Sequence[int]] = None,
) -> Dict[str, float]:
    """M3-correct a measurement-twirled ensemble and combine the instances.

    Each instance carries its own twirl flip pattern, so the instances cannot
    be pooled before mitigation: M3's calibration describes the physical
    readout channel, which only matches the counts as measured.  Every
    instance is therefore corrected on its raw counts, untwirled with its own
    flip map, and weighted by its shot share; the combined quasi-distribution
    is projected onto the nearest probability distribution once, at the end.
    Each correction basis includes only outcomes with positive counts and is
    validated before calibration.

    Args:
        backend: Backend the instances ran on.
        raw_counts: Raw counts per instance, as returned by the backend.
        flip_maps: Measurement-twirl flip map per instance.
        measured_qubits: Physical qubit feeding each classical bit, ordered by
            classical bit index (shared by all instances).
        calibration_shots (default: 10000): Positive integer shot budget for calibration.
        seed (default: None): Simulator seed of the calibration on a local
            simulator -- the one qbalance creates for ``GenericBackendV2``, or
            the backend itself (Aer, ``fake:ibm`` snapshots) -- which makes
            the result reproducible there.  Hardware calibrates as it runs.
        clbits (default: None): Classical bit each entry of ``measured_qubits``
            writes; needed when the counts carry classical bits no measurement
            writes.  ``None`` means every bit of the keys is measured, in order.

    Returns:
        Mitigated, untwirled probabilities in the first sampled instance's
        bitstring format.

    Raises:
        OptionalDependencyError: If mthree is not installed.
        ValueError: If ``raw_counts`` and ``flip_maps`` differ in length, a count
            is not a non-negative integer, there are no shots, or observed
            keys are nonbinary or differ in width across sampled instances.
            Also raised when a sampled instance has an incompatible readout map,
            a physical qubit index is invalid, or the calibration budget is invalid.
    """
    try:
        import mthree
        from mthree.classes import QuasiDistribution
    except Exception as e:  # pragma: no cover
        raise OptionalDependencyError(
            "mthree is required (install qbalance[mitigation])"
        ) from e
    from qbalance.transpile.suppression import apply_measurement_untwirl_counts

    if len(raw_counts) != len(flip_maps):
        raise ValueError("raw_counts and flip_maps must have the same length")
    calibration_shots = validate_integral(
        "calibration_shots", calibration_shots, positive=True
    )
    measured_qubits = _validated_measured_qubits(measured_qubits)
    # Validate every correction basis before calibration can submit a job.
    corrections = []
    total = 0
    width = 0
    for raw, flip_map in zip(raw_counts, flip_maps):
        counts = _validated_readout_counts(raw)
        if not counts:
            continue
        observed_width = len(next(iter(counts)).replace(" ", ""))
        if width and observed_width != width:
            raise ValueError("sampled M3 instances must have the same memory width")
        width = observed_width
        layout, projected = _project_readout_counts(
            counts, clbits, len(measured_qubits)
        )
        instance_shots = sum(counts.values())
        corrections.append((layout, projected, flip_map, instance_shots))
        total += instance_shots
    if not corrections:
        raise ValueError("raw_counts must contain at least one shot")
    template = corrections[0][0].template

    mit = mthree.M3Mitigation(_calibration_system(backend, seed))
    mit.cals_from_system(
        list(dict.fromkeys(measured_qubits)), calibration_shots, async_cal=False
    )
    weighted_masses: Dict[str, tuple[int, int]] = {}
    for layout, projected, flip_map, instance_shots in corrections:
        quasi = mit.apply_correction(projected, measured_qubits)
        untwirled = apply_measurement_untwirl_counts(
            {
                layout.expand(key).replace(" ", ""): float(value)
                for key, value in quasi.items()
            },
            flip_map,
        )
        # Combine the integer shot counts and the binary64 quasi weights
        # before rounding. Rounded shot shares can erase or reverse a rare
        # outcome when positive and negative corrections nearly cancel.
        for key, value in untwirled.items():
            numerator, denominator = value.as_integer_ratio()
            subtotal, previous_denominator = weighted_masses.get(key, (0, 1))
            common_denominator = max(denominator, previous_denominator)
            weighted_masses[key] = (
                subtotal * (common_denominator // previous_denominator)
                + instance_shots * numerator * (common_denominator // denominator),
                common_denominator,
            )
    combined = {
        key: numerator / (total * denominator)
        for key, (numerator, denominator) in weighted_masses.items()
    }
    probs = QuasiDistribution(combined, shots=total).nearest_probability_distribution()
    return _normalize_probabilities(
        {_with_separators(key, template): float(value) for key, value in probs.items()}
    )
