# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from importlib.metadata import entry_points
from typing import Any, Callable, Dict, Union

from qbalance.errors import QBalanceError
from qbalance.logging import get_logger

log = get_logger(__name__)

BackendLike = Any


def _load_backend_plugins() -> Dict[str, Callable[[str], BackendLike]]:
    """Return the resolver of every ``qbalance.backends`` entry point by name.

    A plugin that fails to import or does not provide a callable is logged
    and skipped.
    """
    eps = entry_points()
    group = eps.select(group="qbalance.backends")
    out: Dict[str, Callable[[str], BackendLike]] = {}
    for ep in group:
        try:
            resolver = ep.load()
        except Exception as e:  # pragma: no cover
            log.warning("Failed to load backend plugin %s: %s", ep.name, e)
            continue
        if not callable(resolver):
            log.warning(
                "Failed to load backend plugin %s: expected a callable", ep.name
            )
            continue
        out[ep.name] = resolver
    return out


_PLUGINS: Dict[str, Callable[[str], BackendLike]] | None = None


def resolve_backend(spec_or_obj: Union[str, BackendLike]) -> BackendLike:
    """Return the backend a spec names, or ``spec_or_obj`` itself.

    A string is dispatched on its kind, the part before the first ``:``,
    to the resolver registered under the ``qbalance.backends`` entry-point
    group (``fake`` and ``aer`` ship with qbalance).  Anything else is
    taken to be a backend already and returned unchanged.

    Args:
        spec_or_obj: A backend spec such as ``"fake:generic:5"``, or a
            backend object.

    Returns:
        The backend.

    Raises:
        QBalanceError: If the spec is empty or its kind has no plugin, or
            the plugin rejects it.  ``OptionalDependencyError``, a
            subclass, when the plugin needs a package that is not
            installed.
    """
    if not isinstance(spec_or_obj, str):
        return spec_or_obj

    global _PLUGINS
    if _PLUGINS is None:
        _PLUGINS = _load_backend_plugins()

    spec = spec_or_obj.strip()
    if not spec:
        raise QBalanceError(
            f"Backend spec must be a non-empty string. Available kinds: {sorted(_PLUGINS.keys())}"
        )

    # Plugins parse their own spec parts tolerantly, so strip the kind here too;
    # otherwise "fake : generic : 5" is rejected as an unknown kind "fake ".
    kind = spec.split(":")[0].strip()
    plugin = _PLUGINS.get(kind)
    if plugin is None:
        raise QBalanceError(
            f"Unknown backend kind {kind!r}. Available: {sorted(_PLUGINS.keys())}"
        )
    return plugin(spec)


__all__ = ["resolve_backend", "BackendLike"]
