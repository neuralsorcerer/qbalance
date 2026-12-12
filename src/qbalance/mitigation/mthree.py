# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence

from qbalance.errors import OptionalDependencyError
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

    def __init__(self, backend: Any, seed: Optional[int], *, target: Any):
        self._backend = backend
        self._seed = None if seed is None else int(seed)
        self._target = target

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
        if self._target is not None:
            from qbalance.execution.runner import _prepare_aer_pulse_aliases
            from qbalance.transpile.suppression import translate_twirled_instances

            batch = isinstance(run_input, list)
            circuits = list(run_input) if batch else [run_input]
            translated = translate_twirled_instances(
                circuits, self._target, transform="M3 calibration"
            )
            translated = _prepare_aer_pulse_aliases(self._backend, translated)
            run_input = translated if batch else translated[0]
        if self._seed is not None:
            options.setdefault("seed_simulator", self._seed)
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
    if seed is None and target is None:
        return backend
    return _CalibrationSimulator(backend, seed, target=target)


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
    calibration -- and the mitigated result -- reproducible.  A hardware
    backend is returned unchanged: its calibration must come from the device.
    """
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
    simulator = AerSimulator.from_backend(backend)
    if isinstance(getattr(backend, "_sim", None), AerSimulator):
        # A readout-only model can omit X from its own basis. Keep the native
        # backend basis so the calibration's X preparation still executes.
        simulator.set_options(
            basis_gates=backend.operation_names, noise_model=backend.options.noise_model
        )
    if seed is not None:
        simulator.set_options(seed_simulator=int(seed))
    return _local_calibration_system(simulator, None)


def _register_separators(counts: Mapping[str, Any]) -> Optional[str]:
    """Return a count key to copy register separators from, if keys have any.

    Qiskit separates classical registers with spaces in count keys ("10 1"),
    but mthree requires one character per measured qubit.  Every key of one
    circuit's counts shares the same register layout, so any key serves as
    the template.
    """
    for key in counts:
        return key if " " in key else None
    return None


def _without_separators(counts: Mapping[str, Any]) -> Dict[str, Any]:
    """Return ``counts`` keyed by bitstrings with register separators removed."""
    merged: Dict[str, Any] = {}
    for key, value in counts.items():
        bits = key.replace(" ", "")
        merged[bits] = merged.get(bits, 0) + value
    return merged


def _with_separators(bits: str, template: Optional[str]) -> str:
    """Re-insert ``template``'s register separators into a bare bitstring."""
    if template is None or len(bits) != len(template.replace(" ", "")):
        return bits
    digits = iter(bits)
    return "".join(char if char == " " else next(digits) for char in template)


class _KeyLayout:
    """Where the bits M3 corrects sit inside Qiskit count keys.

    A count key has one character per classical bit, classical bit 0
    rightmost, with a space between registers.  M3 needs exactly one character
    per measured qubit, so keys are projected onto the measured bits for the
    correction and expanded back afterwards. Bits outside the measurement
    map must have a fixed value, which can be nonzero after a classical store.
    """

    def __init__(self, counts: Mapping[str, Any], clbits: Optional[Sequence[int]]):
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

    def project(self, counts: Mapping[str, Any]) -> Dict[str, Any]:
        """Return ``counts`` keyed by the measured bits only, in M3's order."""
        if self.clbits is None:
            return _without_separators(counts)
        projected: Dict[str, Any] = {}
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
    Pass counts exactly as measured, before any untwirling.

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
        calibration_shots (default: 10000): Shot budget for mthree's calibration.
        clbits (default: None): Classical bit each entry of ``measured_qubits``
            writes (see :func:`qbalance.utils.measured_clbits`).  Needed when
            the counts carry classical bits no measurement writes; ``None``
            means every bit of the keys is measured, in order.

    Returns:
        Mitigated probabilities keyed like ``raw_counts``. Register separators
        and the fixed values of bits outside the measurement map are preserved.

    Raises:
        OptionalDependencyError: If mthree is not installed.
        ValueError: If ``clbits`` names a bit outside the count keys, repeats a
            bit, or leaves out a bit whose value varies between outcomes.
        Exception: Whatever mthree raises when it cannot calibrate the
            backend (``GenericBackendV2`` without qiskit-aer, for one).
    """
    try:
        import mthree
    except Exception as e:  # pragma: no cover
        raise OptionalDependencyError(
            "mthree is required (install qbalance[mitigation])"
        ) from e

    layout = _KeyLayout(raw_counts, clbits)
    projected = layout.project(raw_counts)
    mit = mthree.M3Mitigation(_calibration_system(backend))
    # Calibration prepares each physical wire once. Correction still needs
    # a calibration matrix for every position in the measured bitstring.
    mit.cals_from_system(list(dict.fromkeys(measured_qubits)), calibration_shots)
    quasi = mit.apply_correction(projected, measured_qubits)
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

    Args:
        backend: Backend the instances ran on.
        raw_counts: Raw counts per instance, as returned by the backend.
        flip_maps: Measurement-twirl flip map per instance.
        measured_qubits: Physical qubit feeding each classical bit, ordered by
            classical bit index (shared by all instances).
        calibration_shots (default: 10000): Shot budget for M3's calibration.
        seed (default: None): Simulator seed of the calibration on a local
            simulator -- the one qbalance creates for ``GenericBackendV2``, or
            the backend itself (Aer, ``fake:ibm`` snapshots) -- which makes
            the result reproducible there.  Hardware calibrates as it runs.
        clbits (default: None): Classical bit each entry of ``measured_qubits``
            writes; needed when the counts carry classical bits no measurement
            writes.  ``None`` means every bit of the keys is measured, in order.

    Returns:
        Mitigated, untwirled probabilities keyed by bitstring.

    Raises:
        OptionalDependencyError: If mthree is not installed.
        ValueError: If ``raw_counts`` and ``flip_maps`` differ in length or hold
            no shots.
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
    total = sum(sum(counts.values()) for counts in raw_counts)
    if total <= 0:
        raise ValueError("raw_counts must contain at least one shot")

    mit = mthree.M3Mitigation(_calibration_system(backend, seed))
    mit.cals_from_system(list(dict.fromkeys(measured_qubits)), calibration_shots)
    contributions: Dict[str, list[float]] = {}
    for counts, flip_map in zip(raw_counts, flip_maps):
        instance_shots = sum(counts.values())
        if instance_shots <= 0:
            continue
        layout = _KeyLayout(counts, clbits)
        quasi = mit.apply_correction(layout.project(counts), measured_qubits)
        untwirled = apply_measurement_untwirl_counts(
            {layout.expand(key): float(value) for key, value in quasi.items()},
            flip_map,
        )
        weight = instance_shots / total
        for key, value in untwirled.items():
            contributions.setdefault(key, []).append(weight * value)
    # Positive and negative quasi weights can cancel. Sum each outcome
    # accurately before projecting so smaller terms survive that cancellation.
    combined = {key: math.fsum(terms) for key, terms in contributions.items()}
    probs = QuasiDistribution(combined, shots=total).nearest_probability_distribution()
    return _normalize_probabilities({key: float(value) for key, value in probs.items()})
