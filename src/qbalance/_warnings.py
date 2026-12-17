# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Coordinate temporary warning filters within QBalance."""

from threading import RLock

# Supported interpreters can use process-wide warning filters. Use a shared
# reentrant lock in case a guarded call enters another compatibility path.
warning_filter_lock = RLock()
