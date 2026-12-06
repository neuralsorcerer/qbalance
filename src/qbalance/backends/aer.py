# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from typing import Any

from qbalance.backends.resolver import resolve_backend
from qbalance.errors import OptionalDependencyError, QBalanceError
from qbalance.logging import get_logger

log = get_logger(__name__)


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
    try:
        return AerSimulator.from_backend(backend)
    except Exception as e:
        raise QBalanceError(
            f"Could not build an Aer simulator from {nested!r}: {e}"
        ) from e
