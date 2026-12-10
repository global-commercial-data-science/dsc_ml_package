"""Plugin discovery through the ``dsc_ml_package.components`` entry-point group.

A team package declares::

    [project.entry-points."dsc_ml_package.components"]
    pricing = "pricing_features.components"

Importing ``pricing_features.components`` registers its components, which are
then addressable as ``pricing.<name>``.
"""

from __future__ import annotations

from importlib import import_module
from importlib.metadata import entry_points

from .logging import get_logger

GROUP = "dsc_ml_package.components"
log = get_logger("plugins")
_loaded: set[str] = set()


def _group_entries():
    eps = entry_points()
    if hasattr(eps, "select"):
        return list(eps.select(group=GROUP))
    return list(eps.get(GROUP, []))  # Python 3.9


def load_plugins() -> list[str]:
    from . import catalog

    loaded = []
    for ep in _group_entries():
        if ep.name in _loaded:
            continue
        catalog._NAMESPACE.append(ep.name)
        try:
            import_module(ep.value.split(":")[0])
            _loaded.add(ep.name)
            loaded.append(ep.name)
        except Exception as exc:  # a broken plugin must not break the core
            log.warning("Could not load plugin %s (%s): %s", ep.name, ep.value, exc)
        finally:
            catalog._NAMESPACE.pop()
    return loaded
