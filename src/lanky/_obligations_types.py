"""Data structures for multi-part Lean obligations and solver hints."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

#: A name in a part's script: ``{h3}``, the guard's conjunct at position 3, and
#: ``{x:acc}``, the variable ``acc`` (:attr:`Hints.script`).
_SCRIPT_NAMES = re.compile(r"\{(?:h(\d+)|x:([A-Za-z_][A-Za-z0-9_']*))\}")


@dataclass(frozen=True)
class Instance:
    """One universal hypothesis instantiated at a point: ``have := h3 r``."""

    hypothesis: int
    arguments: tuple[Any, ...]


@dataclass(frozen=True)
class Piece:
    """One piecewise witness region for an existential (or disjunctive) goal."""

    values: tuple[Any, ...]
    condition: Any = None
    disjunct: int | None = None


@dataclass(frozen=True)
class Application:
    """A universal theorem hypothesis applied or rewritten with named binder values."""

    hypothesis: int
    values: tuple[tuple[str, Any], ...] = ()


@dataclass(frozen=True)
class Product:
    """Nonlinear nonnegativity hint ``0 ≤ left * right`` via ``Int.mul_nonneg``."""

    left: Any
    right: Any
    in_cases: bool = False


@dataclass(frozen=True)
class Quotient:
    """Floor-division/remainder facts for ``dividend // divisor`` with symbolic divisor."""

    dividend: Any
    divisor: Any


@dataclass(frozen=True)
class Rewrite:
    """Rewrite step using an equality hypothesis (globally via ``simp`` or at ``arguments``)."""

    hypothesis: int
    arguments: tuple[Any, ...] = ()
    backwards: bool = False


@dataclass(frozen=True)
class Hints:
    """Untrusted solver hints for discharging a :class:`Part` in Lean."""

    instances: tuple[Instance, ...] = ()
    witness: tuple[Piece, ...] = ()
    splits: tuple[Any, ...] = ()
    applications: tuple[Application, ...] = ()
    products: tuple[Product, ...] = ()
    quotients: tuple[Quotient, ...] = ()
    ring: bool = False
    rewrites: tuple[Rewrite | Application, ...] = ()
    script: str = ""

    def __post_init__(self) -> None:
        if not self.script:
            return
        if not isinstance(self.script, str):
            raise TypeError(
                f"a part's script is the text of a tactic block, and {self.script!r} "
                "is not text"
            )
        from lanky.audit import screen

        reason = screen(_SCRIPT_NAMES.sub("x", self.script), library=True)
        if reason is not None:
            raise ValueError(f"a part's script is a proof, and this one is not: {reason}")

    def __bool__(self) -> bool:
        return bool(
            self.instances
            or self.witness
            or self.splits
            or self.applications
            or self.products
            or self.quotients
            or self.ring
            or self.rewrites
            or self.script
        )

    @property
    def multiplies(self) -> bool:
        """Whether the part's arithmetic multiplies unknowns, and is multiplied out."""
        return bool(self.products or self.quotients or self.ring)


@dataclass(frozen=True)
class Part:
    """One closed conjunct of an :class:`Obligation`, checked independently by Lean."""

    name: str
    label: str
    term: Any
    hints: Hints = field(default_factory=Hints)
    fallback: Any = field(default=None, compare=False, repr=False)
    mathlib: bool = False
    citations: tuple[Any, ...] = ()


@dataclass(frozen=True)
class Counterexample:
    """A concrete counterexample for one refuted :class:`Part`."""

    part: str
    point: Mapping[str, int]
    text: str = ""
    tables: Mapping[str, Mapping[tuple[int, ...], int]] = field(default_factory=dict)


@dataclass(frozen=True)
class Obligation:
    """A plugin claim offered to Lean: parts to prove, a counterexample, or a decline reason."""

    parts: tuple[Part, ...] = ()
    counterexample: Counterexample | None = None
    declined: str = ""
    rests_on: tuple[str, ...] = ()
    decider: str = ""
    stated_by: str = ""


def obligation_of(term: Any) -> Obligation | None:
    """Return ``term.lean_obligation()`` if callable and an :class:`Obligation`, else ``None``."""
    method = getattr(term, "lean_obligation", None)
    if not callable(method):
        return None
    obligation = method()
    return obligation if isinstance(obligation, Obligation) else None
