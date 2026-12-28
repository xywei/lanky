"""Written-proof compilation facade: backend-independent IR lowering + Lean delegation.

Backend-independent IR types and termination measures live in
:mod:`lanky.proofs._compile_ir` and :mod:`lanky.proof_ir`. Lean 4 code
emission is isolated in :mod:`lanky.backends.lean.lower` and loaded lazily so
importing :mod:`lanky.proofs` never creates a cycle or pulls in the Lean backend
eagerly.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING, Any

from lanky.proof_ir.lower import lower_proof_to_ir
from lanky.proofs._compile_ir import (  # noqa: F401
    Command,
    Instance,
    Measure,
    Origin,
    Step,
    _applied,
    _binds_a_family,
    _children,
    _Context,
    _denominators,
    _equations,
    _indented,
    _is_cyclic_eq,
    _is_modulus_squared,
    _is_zero,
    _label_of,
    _Line,
    _linear,
    _listing,
    _mentions,
    _Names,
    _needs_a_point,
    _node_sig,
    _Param,
    _powers,
    _same_variable,
    _sides,
    _sides_of,
    _subst,
    _upper_bound,
    measure,
)

if TYPE_CHECKING:
    from lanky.proofs.trace import Proof

__all__ = [
    "Command",
    "Instance",
    "Measure",
    "Origin",
    "Step",
    "cited_text",
    "compile_proof",
    "lower_proof_to_ir",
    "measure",
    "nonzero_lines",
    "shift_lines",
]

_LAZY_LEAN_ATTRS = frozenset({"_Compiler", "_CompilerEmitMixin", "_ORIGINAL_COMBINATION", "_Scope"})


def compile_proof(proof: Proof, mathlib: bool, as_cited: str | None = None) -> Command:
    """Compile a traced :class:`~lanky.proofs.trace.Proof` into a Lean :class:`Command`."""
    from lanky.backends.lean.lower import compile_proof as _lean_compile_proof

    return _lean_compile_proof(proof, mathlib, as_cited)


def cited_text(theorem: Any, mathlib: bool) -> str:
    """Restated Lean proposition for a cited theorem (proved text if recorded, else printed)."""
    from lanky.backends.lean.lower import cited_text as _lean_cited_text

    return _lean_cited_text(theorem, mathlib)


def nonzero_lines(
    terms: Iterable[Any],
    scope: Any,
    *,
    _denoms: Callable[[Any], Sequence[Any]] = _denominators,
) -> list[str]:
    """Emit ``try have nz ... ≠ 0`` lines for integer and modulus-squared denominators."""
    from lanky.backends.lean.lower import nonzero_lines as _lean_nonzero_lines

    return _lean_nonzero_lines(terms, scope, _denoms=_denoms)


def shift_lines(
    goal: Any,
    facts: Sequence[Any],
    scope: Any,
    *,
    _pows: Callable[[Any], Sequence[Any]] = _powers,
) -> list[str]:
    """Emit ``pow_succ``/``pow_add`` rewrites aligning goal powers with shifted fact exponents."""
    from lanky.backends.lean.lower import shift_lines as _lean_shift_lines

    return _lean_shift_lines(goal, facts, scope, _pows=_pows)


def __getattr__(name: str) -> Any:
    if name in _LAZY_LEAN_ATTRS:
        from lanky.backends.lean import lower as _lean_lower

        return getattr(_lean_lower, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
