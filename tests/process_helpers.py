# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from multiprocessing.process import BaseProcess
from time import monotonic, sleep

# Spawned workers import Qiskit before reaching their first event.
WORKER_TIMEOUT = 60
# Let the peer start and the parent finish observing contention before release.
WORKER_RELEASE_TIMEOUT = 2 * WORKER_TIMEOUT


def join_worker(process: BaseProcess) -> None:
    """Wait for a worker to exit successfully with a bounded deadline."""
    deadline = monotonic() + WORKER_TIMEOUT
    # Poll the exit status directly so delayed sentinel readiness cannot hide an exit.
    while (exitcode := process.exitcode) is None:
        remaining = deadline - monotonic()
        if remaining <= 0:
            break
        sleep(min(remaining, 0.1))
    if exitcode is not None:
        process.join(timeout=0)
    assert exitcode == 0
