# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import re
import warnings
from contextlib import contextmanager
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

    # Older Runtime snapshots warn when Aer reads max_circuits to make a
    # simulator configuration. Keep the original factory and calibration.
    with (
        _ignore_unconfigured_generic_relaxation(backend),
        warning_filter_lock,
        warnings.catch_warnings(),
    ):
        warnings.filterwarnings(
            "ignore",
            message=rf"(?-i:{re.escape(_IBM_MAX_CIRCUITS_WARNING)})\Z",
            category=DeprecationWarning,
            module=r"qiskit_aer\.backends\.aer_simulator\Z",
        )
        return simulator_cls.from_backend(backend)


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
