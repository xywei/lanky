"""Optional ecosystem interoperability bridges for lanky (strictly lazy PEP 562 access).

Importing :mod:`lanky.interop` never imports optional third-party dependencies
(such as ``pymbolic``) or bridge submodules until explicitly accessed.
"""

from __future__ import annotations

import importlib
from types import MappingProxyType, ModuleType

#: Canonical mapping from bridge name to its implementation module.
BRIDGE_MODULES: MappingProxyType[str, str] = MappingProxyType(
    {
        "maxima": "lanky.interop.maxima",
        "pymbolic": "lanky.interop.pymbolic",
    }
)

__all__ = [
    "BRIDGE_MODULES",
    "get_bridge",
    "list_bridges",
    "maxima",
    "pymbolic",
]


def list_bridges() -> tuple[str, ...]:
    """Return the sorted names of all optional interop bridges without importing them."""
    return tuple(BRIDGE_MODULES)


def get_bridge(name: str) -> ModuleType:
    """Lazily import and return the interop bridge named ``name``."""
    target = BRIDGE_MODULES.get(name)
    if target is None:
        available = ", ".join(BRIDGE_MODULES)
        raise KeyError(f"unknown lanky interop bridge {name!r}; available: {available}")
    module = importlib.import_module(target)
    globals()[name] = module
    return module


def __getattr__(name: str) -> ModuleType:
    if name in BRIDGE_MODULES:
        return get_bridge(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(BRIDGE_MODULES))
