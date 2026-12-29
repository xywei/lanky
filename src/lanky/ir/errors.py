"""IR exceptions, evaluation-mode context flags, and three-valued logic helpers."""

from __future__ import annotations

import enum
import functools
import sys
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any


@contextmanager
def _override(var: ContextVar[Any], value: Any) -> Iterator[None]:
    """Temporarily set a ``ContextVar`` to ``value`` and restore it on exit."""
    token = var.set(value)
    try:
        yield
    finally:
        var.reset(token)

__all__ = [
    "MixedDomains",
    "NamedNumber",
    "NumbersOnly",
    "PlainMistake",
    "Polarity",
    "ReadTooEarly",
    "SymbolicBoolError",
    "Undecided",
    "UndefinedValue",
    "UnknownName",
    "UnknownVariableError",
    "UnorderedComplex",
    "UnsupportedExpressionError",
    "as_term",
    "closed_truth",
    "conjoin",
    "disjoin",
    "exact_reading",
    "is_totalized",
    "totalized",
]


class SymbolicBoolError(TypeError):
    """Raised when Python asks for the truth value of a symbolic proposition."""


class MixedDomains(ValueError):
    """Raised when one comprehension walks a literal domain and binds a symbolic one."""


class Undecided(Exception):
    """Raised when evaluation cannot answer a term from the points it was given."""


class UndefinedValue(ArithmeticError):
    """Raised when an elementary function is evaluated where Python gives it no value."""


class PlainMistake(Exception):  # noqa: N818 - the message is the whole answer
    """A mistake in the file, said in one line: ``lanky check`` prints it with no traceback."""


class NumbersOnly(PlainMistake, TypeError):
    """A statement applies ``math.sin`` or NumPy's ``arctan``, which work on numbers only."""


class UnknownName(PlainMistake, AttributeError):
    """A statement asks lanky for a function it does not have, as ``lanky.tanh``."""


class ReadTooEarly(PlainMistake, TypeError):
    """Python read an annotation before lanky could, and a variable of it was another value."""


class UnorderedComplex(TypeError):
    """An ordering comparison that has no truth value at a complex operand."""


class UnknownVariableError(Exception):
    """Raised when evaluating a symbolic variable missing from the evaluation context."""


class UnsupportedExpressionError(Exception):
    """Raised when an evaluator or conversion cannot handle a symbolic expression."""


class Polarity(enum.Enum):
    """Where a proposition stands in the statement being evaluated."""

    POSITIVE = 1
    NEGATIVE = -1
    MIXED = 0

    def flipped(self) -> Polarity:
        """Where the operand of a negation that stands here stands."""
        return Polarity(-self.value)


#: What an operand with no answer at the values in hand raises: a quantifier the
#: draws leave open (:class:`Undecided`), a division by zero, which Python
#: raises where Lean's integer division is total, and an elementary function
#: outside its Python domain (:class:`UndefinedValue`), where Mathlib's is
#: total. None of them is a truth value, and none is an error in the statement.
_OPEN = (Undecided, ZeroDivisionError, UndefinedValue, UnorderedComplex)


#: Whether evaluation reads numbers exactly, as the property tester does (see
#: :func:`exact_reading`).
_EXACT: ContextVar[bool] = ContextVar("lanky_exact_reading", default=False)


def exact_reading() -> Any:
    """Evaluate with exact rationals and interval enclosures while the block runs."""
    return _override(_EXACT, True)


#: Whether a proposition with no variable in it answers for its truth (see
#: :func:`closed_truth`).
_CLOSED_TRUTH: ContextVar[bool] = ContextVar("lanky_closed_truth", default=False)


def closed_truth() -> Any:
    """Answer the truth of a variable-free proposition while the block runs."""
    return _override(_CLOSED_TRUTH, True)


#: Whether what Python has no value for is read as Lean has it (see :func:`totalized`).
_TOTALIZED: ContextVar[bool] = ContextVar("lanky_totalized", default=False)


def totalized() -> Any:
    """Read partial operations as Lean's total operations while the block runs (#99)."""
    return _override(_TOTALIZED, True)


def is_totalized() -> bool:
    """Whether the block of :func:`totalized` is running."""
    return _TOTALIZED.get()


@functools.cache
def _intervals() -> Any:
    """:mod:`lanky.intervals`, imported when first asked for, since it imports this module."""
    from lanky import intervals

    return intervals


class NamedNumber:
    """A number a statement keeps by its name, as ``pi`` (:mod:`lanky.definitions`)."""

    term: Any


def as_term(value: Any) -> Any:
    """``value``, or the term of a number that has a name."""
    return value.term if isinstance(value, NamedNumber) else value


def conjoin(operands: Iterable[Callable[[], bool]]) -> bool:
    """The conjunction of ``operands``, read three-valued, as Kleene's strong ``and``."""
    pending: Exception | None = None
    for operand in operands:
        try:
            if not operand():
                return False
        except _OPEN as exc:
            if pending is None:
                pending = exc
    if pending is not None:
        raise pending
    return True


def disjoin(operands: Iterable[Callable[[], bool]]) -> bool:
    """The disjunction of ``operands``, read three-valued; the mirror of :func:`conjoin`."""
    pending: Exception | None = None
    for operand in operands:
        try:
            if operand():
                return True
        except _OPEN as exc:
            if pending is None:
                pending = exc
    if pending is not None:
        raise pending
    return False


@functools.cache
def _prelude_types() -> tuple[Any, Any, Any, Any]:
    """``(FinType, FnType, Refined, SumType)``, imported lazily to avoid a cycle."""
    from lanky.prelude import FinType, FnType, Refined, SumType

    return FinType, FnType, Refined, SumType


@functools.cache
def _refined_type() -> type:
    """:class:`lanky.prelude.Refined`, imported when first asked for."""
    from lanky.prelude import Refined

    return Refined


def _base_domain(domain: Any) -> Any:
    """The domain a refinement refines, through any number of refinements."""
    refined = _refined_type()
    while isinstance(domain, refined):
        domain = domain.base
    return domain


def _terms_hook(name: str, default: Any) -> Any:
    """Look up a monkeypatchable hook on ``lanky.terms`` when that facade is loaded."""
    mod = sys.modules.get("lanky.terms")
    return default if mod is None else getattr(mod, name, default)
