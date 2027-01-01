# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import re
import warnings
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any, Iterator

from qbalance._warnings import warning_filter_lock
from qbalance.backends import resolver as backend_resolver
from qbalance.backends.resolver import resolve_backend
from qbalance.errors import OptionalDependencyError, QBalanceError
from qbalance.logging import get_logger

log = get_logger(__name__)
_IBM_MAX_CIRCUITS_WARNING = (
    "max_circuits is deprecated as of qiskit-ibm-runtime 0.37.0 and will be "
    "removed no sooner than 3 months after the release date. Please see our "
    "documentation on job limits https://docs.quantum.ibm.com/guides/job-limits#job-limits."
)


@contextmanager
def _ignore_ibm_max_circuits_warning(caller_module: str) -> Iterator[None]:
    """Allow legacy IBM Runtime circuit limits to be read by a backend adapter."""
    with warning_filter_lock, warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=rf"(?-i:{re.escape(_IBM_MAX_CIRCUITS_WARNING)})\Z",
            category=DeprecationWarning,
            module=rf"{re.escape(caller_module)}\Z",
        )
        yield


@contextmanager
def _ignore_unconfigured_generic_relaxation(backend: Any) -> Iterator[None]:
    """Silence Aer's notice when a stock fake backend opted out of noise data."""
    from qiskit.providers.fake_provider import GenericBackendV2

    if (
        type(backend) is not GenericBackendV2
        or getattr(backend, "_noise_info", None) is not False
        or backend.target.qubit_properties
    ):
        yield
        return
    notice = (
        f"Qiskit backend {backend} has no QubitProperties, so the resulting"
        " noise model will not include any thermal relaxation errors."
    )
    with warning_filter_lock, warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=rf"(?-i:{re.escape(notice)})\Z",
            category=UserWarning,
            module=r"qiskit_aer\.noise\.noise_model\Z",
        )
        yield


def _readout_probabilities(properties: Any) -> tuple[float, float] | None:
    """Read the two directional errors, using the symmetric error as a fallback."""
    if properties is None:
        return None
    error = properties.error
    one = getattr(properties, "prob_meas1_prep0", None)
    zero = getattr(properties, "prob_meas0_prep1", None)
    one = error if one is None else one
    zero = error if zero is None else zero
    if one is None or zero is None:
        return None
    return float(one), float(zero)


def _target_noise_options(backend: Any) -> dict[str, Any]:
    """Keep target readout calibration alongside Aer's gate and relaxation noise."""
    from qiskit.circuit import Measure
    from qiskit.transpiler import Target

    target = getattr(backend, "target", None)
    if not isinstance(target, Target) or target.num_qubits is None:
        return {}
    measurements = {
        name: target[name]
        for name in target.operation_names
        if isinstance(target.operation_from_name(name), Measure)
    }
    if not measurements and "measure" not in target.operation_names:
        return {}

    from qiskit_aer.noise import NoiseModel, ReadoutError

    noise = NoiseModel.from_backend(backend, readout_error=False)
    canonical = measurements.pop("measure", {})
    for qubit in range(target.num_qubits):
        wires = (qubit,)
        probabilities = _readout_probabilities(
            canonical.get(wires, canonical.get(None))
        )
        if probabilities is None:
            # Aer can model one readout distribution per physical qubit.
            alternatives = {
                pair
                for registrations in measurements.values()
                if (
                    pair := _readout_probabilities(
                        registrations.get(wires, registrations.get(None))
                    )
                )
                is not None
            }
            if len(alternatives) == 1:
                (probabilities,) = alternatives
        if probabilities is not None and probabilities != (0.0, 0.0):
            one, zero = probabilities
            noise.add_readout_error(
                ReadoutError([[1 - one, one], [zero, 1 - zero]]), [qubit]
            )
    return {"noise_model": None if noise.is_ideal() else noise}


def _aer_with_target_configuration(
    backend: Any,
    simulator_cls: Any,
    coupling_map: Any,
    noise_options: dict[str, Any],
) -> Any:
    """Construct the stock Aer configuration for inputs its factory cannot encode."""
    from qiskit_aer.backends.backendconfiguration import AerBackendConfiguration
    from qiskit_aer.backends.backendproperties import target_to_backend_properties
    from qiskit_aer.noise import NoiseModel

    target = backend.target
    # Legacy properties describe physical wire tuples. Keep global operations
    # and their calibrations in the Target and the noise model.
    physical_properties = {
        name: {wires: props for wires, props in entries.items() if wires is not None}
        for name, entries in target.items()
    }
    properties = target_to_backend_properties(
        SimpleNamespace(num_qubits=target.num_qubits, items=physical_properties.items)
    )
    with _ignore_ibm_max_circuits_warning(__name__):
        max_experiments = backend.max_circuits
    configuration = AerBackendConfiguration(
        backend_name=f"aer_simulator_from({backend.name})",
        backend_version=backend.backend_version,
        n_qubits=backend.num_qubits,
        basis_gates=backend.operation_names,
        gates=[],
        max_shots=1_000_000,
        coupling_map=None if coupling_map is None else list(coupling_map.get_edges()),
        max_experiments=max_experiments,
        description=(
            "created by AerSimulator.from_backend"
            if backend.description is None
            else backend.description
        ),
    )
    if "noise_model" not in noise_options:
        noise = NoiseModel.from_backend(backend)
        if not noise.is_ideal():
            noise_options = {"noise_model": noise}
    return simulator_cls(
        configuration=configuration,
        properties=properties,
        target=target,
        **noise_options,
    )


def _aer_from_backend(backend: Any, simulator_cls: Any) -> Any:
    """Copy a backend into Aer with scoped compatibility warning filters."""
    if type(backend) is simulator_cls:
        # A simulator already has an effective noise model and may have no
        # coupling map. Aer's device factory assumes a map and reconstructs
        # noise from calibration properties instead of using runtime options.
        return simulator_cls(
            configuration=backend.configuration(),
            properties=backend.properties(),
            target=backend.target,
            **backend.options,
        )

    from qiskit.circuit import Measure
    from qiskit.providers import BackendV2

    # Older Runtime snapshots warn when Aer reads max_circuits to make a
    # simulator configuration. Keep the original factory and calibration.
    with (
        _ignore_unconfigured_generic_relaxation(backend),
        _ignore_ibm_max_circuits_warning("qiskit_aer.backends.aer_simulator"),
    ):
        noise_options = _target_noise_options(backend)
        if isinstance(backend, BackendV2):
            coupling_map = backend.coupling_map
            target = backend.target
            has_global_readout_alias = any(
                name != "measure"
                and target[name].get(None) is not None
                and isinstance(target.operation_from_name(name), Measure)
                for name in target.operation_names
            )
            if coupling_map is None or has_global_readout_alias:
                return _aer_with_target_configuration(
                    backend, simulator_cls, coupling_map, noise_options
                )
        return simulator_cls.from_backend(backend, **noise_options)


def resolve(spec: str) -> Any:
    """Build an Aer simulator from an ``aer:`` backend spec.

    ``aer:simulator`` is an ideal ``AerSimulator``, and
    ``aer:from_backend:SPEC`` one carrying the noise model and coupling map
    of the backend ``SPEC`` resolves to (``aer:from_backend:fake:ibm:fez``,
    say).

    Args:
        spec: The backend spec, ``aer:MODE[:...]``.

    Returns:
        The ``AerSimulator``.

    Raises:
        QBalanceError: If the spec is malformed, names an unknown mode, or
            the nested spec cannot be resolved.
        OptionalDependencyError: If qiskit-aer (or a package the nested
            backend needs) is not installed.
    """
    # Strip each part so the same tolerant spelling the fake plugin accepts
    # ("aer : simulator") resolves here too.
    parts = [part.strip() for part in spec.split(":")]
    if (
        len(parts) < 2
        or parts[0] != "aer"
        or not all(parts)
        or (parts[1] == "simulator" and len(parts) != 2)
    ):
        raise QBalanceError(f"Invalid aer backend spec: {spec!r}")

    mode = parts[1]
    if mode not in {"simulator", "from_backend"}:
        raise QBalanceError(f"Unknown aer backend mode: {mode!r}")
    if mode == "from_backend" and len(parts) < 3:
        raise QBalanceError("aer:from_backend requires a nested backend spec")

    try:
        from qiskit_aer import AerSimulator
    except Exception as e:  # pragma: no cover
        raise OptionalDependencyError(
            "qiskit-aer is required for aer backends (install qbalance[aer])"
        ) from e

    if mode == "simulator":
        return AerSimulator()

    nested = ":".join(parts[2:])
    backend = resolve_backend(nested)
    plugins = backend_resolver._PLUGINS
    if (
        parts[2] == "aer"
        and plugins is not None
        and plugins.get("aer") is resolve
        and type(backend) is AerSimulator
        and backend.coupling_map is None
    ):
        # The built-in resolver just created this simulator. Reuse it when
        # there is no coupling map for AerSimulator.from_backend to copy.
        return backend
    try:
        return _aer_from_backend(backend, AerSimulator)
    except Exception as e:
        raise QBalanceError(
            f"Could not build an Aer simulator from {nested!r}: {e}"
        ) from e
