"""Domain-pack libraries namespace for lanky (lazy PEP 562 access).

Groups built-in mathematical and domain-specific lemma/procedure packs under
:mod:`lanky.libraries` while preserving 100% backward compatibility for direct
imports (``lanky.known``, ``lanky.hpc``, ``lanky.algebra``, ``lanky.series_bounds``).

Importing :mod:`lanky.libraries` or calling :func:`list_libraries` is strictly
lazy and never eagerly imports any domain pack, ``numpy``, ``sympy``,
``pymbolic``, or ``lanky.lean``.
"""

from __future__ import annotations

import importlib
from types import MappingProxyType, ModuleType

#: Canonical mapping from short domain-pack name to its implementation module.
LIBRARY_MODULES: MappingProxyType[str, str] = MappingProxyType(
    {
        "algebra": "lanky.algebra",
        "hpc": "lanky.hpc",
        "known": "lanky.known",
        "series_bounds": "lanky.series_bounds",
    }
)

#: Short human-readable descriptions of each built-in domain pack.
LIBRARY_DESCRIPTIONS: MappingProxyType[str, str] = MappingProxyType(
    {
        "algebra": (
            "Exact Q(i)[X] polynomial-ring algebra, differential operators, "
            "finite symmetry groups, and plugin evidence."
        ),
        "hpc": (
            "Core-Lean formal lemma library for HPC indexing, Karras radix trees, "
            "octree colleague/List-2 geometry, and dual-tree DFS stack bounds."
        ),
        "known": (
            "Built-in Mathlib-proved mathematical library facts (exp, log, sums, "
            "triangle inequalities, Horner/Estrin and downward-recurrence bounds)."
        ),
        "series_bounds": (
            "Interval polynomial approximation bounds for exp, cos, and sin "
            "with exact integer verification and Lean proof scripts."
        ),
    }
)

__all__ = [
    "LIBRARY_DESCRIPTIONS",
    "LIBRARY_MODULES",
    "algebra",
    "get_library",
    "hpc",
    "known",
    "list_libraries",
    "series_bounds",
]


def list_libraries() -> tuple[str, ...]:
    """Return the sorted names of all built-in domain packs without importing them."""
    return tuple(LIBRARY_MODULES)


def get_library(name: str) -> ModuleType:
    """Lazily import and return the built-in domain pack named ``name``."""
    target = LIBRARY_MODULES.get(name)
    if target is None:
        available = ", ".join(LIBRARY_MODULES)
        raise KeyError(f"unknown lanky library {name!r}; available: {available}")
    module = importlib.import_module(target)
    globals()[name] = module
    return module


def __getattr__(name: str) -> ModuleType:
    if name in LIBRARY_MODULES:
        return get_library(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(LIBRARY_MODULES))
