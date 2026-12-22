# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from pathlib import Path
from typing import Any, List

from platformdirs import user_data_dir

from qbalance.dataset import load_dataset, save_dataset
from qbalance.logging import get_logger
from qbalance.utils import _directory_write_lock

log = get_logger(__name__)

# Each dataset name becomes a path component. Its circuit names identify a full index.
_BUILTIN_DATASETS = {"tiny": ("bell", "ghz3", "qft4")}


def _make_tiny() -> List[Any]:
    """Return the circuits of the ``tiny`` dataset: ``bell``, ``ghz3`` and ``qft4``."""
    import numpy as np
    from qiskit import QuantumCircuit

    circuits: List[QuantumCircuit] = []

    qc1 = QuantumCircuit(2, 2, name="bell")
    qc1.h(0)
    qc1.cx(0, 1)
    qc1.measure([0, 1], [0, 1])
    circuits.append(qc1)

    qc2 = QuantumCircuit(3, 3, name="ghz3")
    qc2.h(0)
    qc2.cx(0, 1)
    qc2.cx(1, 2)
    qc2.measure([0, 1, 2], [0, 1, 2])
    circuits.append(qc2)

    qc3 = QuantumCircuit(4, 4, name="qft4")
    for i in range(4):
        qc3.h(i)
        for j in range(i + 1, 4):
            qc3.cp(np.pi / (2 ** (j - i)), j, i)
    qc3.measure(range(4), range(4))
    circuits.append(qc3)

    return circuits


def _is_materialized(root: Path, name: str) -> bool:
    """Check that the complete built-in dataset can be loaded."""
    expected = _BUILTIN_DATASETS[name]
    try:
        dataset = load_dataset(root)
        if tuple(dataset.names()) != expected:
            return False
        return tuple(circuit.name for circuit in dataset.load_circuits()) == expected
    except (
        FileNotFoundError,
        IsADirectoryError,
        NotADirectoryError,
        PermissionError,
        ValueError,
    ):
        return False


def get_builtin_dataset_dir(name: str) -> Path:
    """Return the directory of a built-in dataset, writing it on first use.

    The dataset lives under the platform's user data directory
    (``platformdirs.user_data_dir("qbalance")/datasets/NAME``) and is
    reused while its index and readable circuits match the built-in names.
    Incomplete copies are rebuilt.

    Args:
        name: Built-in dataset name; ``"tiny"`` is the only one.

    Returns:
        The dataset directory.

    Raises:
        KeyError: If ``name`` is not a built-in dataset.
    """
    # Validate before the name reaches the filesystem.  It is joined straight
    # into a path, so "/abs" would discard the data directory entirely and
    # "../.." would climb out of it -- and mkdir(parents=True) ran before the
    # name was ever checked, creating those directories on the way to raising.
    if name not in _BUILTIN_DATASETS:
        raise KeyError(f"Unknown built-in dataset: {name}")

    root = Path(user_data_dir("qbalance")) / "datasets" / name
    if _is_materialized(root, name):
        return root

    root.parent.mkdir(parents=True, exist_ok=True)
    # Keep the completeness check and any repair together across processes.
    # save_dataset acquires its own publication lock while installing the result.
    with _directory_write_lock(root.parent, name=".qbalance-builtin.lock"):
        circuits = _make_tiny()
        try:
            save_dataset(root, circuits, overwrite=False)
        except FileExistsError:
            if not _is_materialized(root, name):
                save_dataset(root, circuits, overwrite=True)
    return root
