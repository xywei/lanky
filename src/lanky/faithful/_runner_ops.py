"""Shared runner constants, Kleene logic, arithmetic guards, and outcome helpers."""

from __future__ import annotations

import ast
import operator
import sys
import time
from collections.abc import Callable, Iterable
from contextvars import ContextVar
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy

from lanky.terms import (
    Term,
    is_totalized,
    render,
)
from lanky.testing import MAX_NAT, Table

_MISSING = object()
_STATE: ContextVar[_ReadState | None] = ContextVar("lanky_faithful_state", default=None)


def _faithful_attr(name: str, default: Any) -> Any:
    """Read a configurable attribute or hook from ``lanky.faithful`` when loaded."""
    mod = sys.modules.get("lanky.faithful")
    return default if mod is None else getattr(mod, name, default)


CORNERS = MAX_NAT + 1


SAMPLES = 32


SEED = 0


SORT_POINTS = 2


WRITTEN_MAX = 4096


SIZE_POINTS = 1024


WALK_POINTS = 1 << 15


DRAW_SECONDS = 5.0


SLOW_DRAWS = 4


POWER_BITS = 1 << 20


def _is_truth(value: Any) -> bool:
    """Whether ``value`` is a truth value, Python's or numpy's."""
    return isinstance(value, bool | numpy.bool_)


def _kleene(settles: bool, operands: Iterable[Callable[[], Any]]) -> bool:
    """A conjunction (``settles`` false) or a disjunction of truth values, read three-valued."""
    pending: Exception | None = None
    for operand in operands:
        try:
            value = _truth(operand())
        except Exception as exc:  # noqa: BLE001 - an operand with no answer is passed over
            if pending is None:
                pending = exc
            continue
        if value == settles:
            return settles
    if pending is not None:
        raise pending
    return not settles


def _truth(value: Any) -> bool:
    """``value`` as a truth value, or :exc:`TypeError` where it is none, as lanky reads it."""
    if _is_truth(value):
        return bool(value)
    raise TypeError(f"{_shown(value)} is not a truth value")


def _not(value: Any) -> Any:
    """``~value`` as lanky means it: ``not`` of a truth value, Python's ``~`` of anything else."""
    if _is_truth(value):
        return not value
    return ~value


def _connective(settles: bool) -> Callable[[Callable[[], Any], Callable[[], Any]], Any]:
    """``&`` (``settles`` false) or ``|`` (true) as lanky reads them, of two operands not yet
    run.
    """
    python = operator.or_ if settles else operator.and_

    def apply(left: Callable[[], Any], right: Callable[[], Any]) -> Any:
        pending: Exception | None = None
        try:
            first = left()
        except Exception as exc:  # noqa: BLE001 - an operand with no answer is passed over
            pending, first = exc, _MISSING
        if first is not _MISSING and not _is_truth(first):
            return python(first, right())
        if first is not _MISSING and bool(first) == settles:
            return settles
        try:
            second = right()
        except Exception:
            if pending is not None:
                raise pending from None
            raise
        if not _is_truth(second):
            if pending is not None:
                raise pending
            return python(first, second)
        if bool(second) == settles:
            return settles
        if pending is not None:
            raise pending
        return not settles

    return apply


def _both(*operands: Callable[[], Any]) -> bool:
    """``and`` in a generator's ``if`` clause, read three-valued as one conjunction of guards."""
    return _kleene(False, (lambda op=op: _truthy(op()) for op in operands))


def _truthy(value: Any) -> bool:
    """A truth value as it is, and anything else by its truthiness, as ``and`` reads it."""
    return bool(value) if not _is_truth(value) else value


class _GivenUp(BaseException):  # noqa: N818 - not an error, a draw given up
    """A draw given up: it is no ``Exception``, so neither reading passes over it."""

    verdict = "given up"


class _TooLarge(_GivenUp):
    """A reading at a counted draw walked more than :data:`WALK_POINTS` points (:class:`_Draw`)."""

    verdict = "unwalked"


class _TooSlow(_GivenUp):
    """The readings at a draw ran past :data:`DRAW_SECONDS`, or a power past :data:`POWER_BITS`."""

    verdict = "slow"


class _ReadState:
    __slots__ = ("budget", "deadline", "given_up", "ticks")

    def __init__(self, budget: int | None, deadline: float) -> None:
        self.budget = budget
        self.deadline = deadline
        self.given_up: list[_GivenUp] = []
        self.ticks = 0


def _giving_up(exc: _GivenUp) -> _GivenUp:
    state = _STATE.get()
    if state is not None:
        state.given_up.append(exc)
    return exc


def _kept() -> None:
    state = _STATE.get()
    if state is None:
        return
    if state.given_up:
        raise state.given_up[0]
    if time.monotonic() > state.deadline:
        raise _giving_up(
            _TooSlow(
                f"the readings at this draw took more than "
                f"{_faithful_attr('DRAW_SECONDS', DRAW_SECONDS):g} seconds"
            )
        )


def _on_time() -> None:
    state = _STATE.get()
    if state is not None and time.monotonic() > state.deadline:
        raise _giving_up(
            _TooSlow(
                f"the readings at this draw took more than "
                f"{_faithful_attr('DRAW_SECONDS', DRAW_SECONDS):g} seconds"
            )
        )


def _step_state(state: _ReadState) -> None:
    state.ticks += 1
    if not (state.ticks & 63) and time.monotonic() > state.deadline:
        raise _giving_up(
            _TooSlow(
                f"the readings at this draw took more than "
                f"{_faithful_attr('DRAW_SECONDS', DRAW_SECONDS):g} seconds"
            )
        )
    if state.budget is not None:
        state.budget -= 1
        if state.budget < 0:
            raise _giving_up(_TooLarge(f"the walk took more than {WALK_POINTS} points"))


def _step() -> None:
    state = _STATE.get()
    if state is not None:
        _step_state(state)


def _bits(value: Any) -> int | None:
    """How many bits an exact number has, an integer's, or a fraction's larger part's."""
    if isinstance(value, bool):
        return 1
    if isinstance(value, int):
        return value.bit_length()
    if isinstance(value, Fraction):
        return max(value.numerator.bit_length(), value.denominator.bit_length())
    return None


def _computable(name: str, left: Any, right: Any) -> None:
    """Give the draw up where a power or a left shift would have more than :data:`POWER_BITS`
    bits.
    """
    if name == "lshift":
        if isinstance(left, int) and isinstance(right, int) and left and right > POWER_BITS:
            raise _giving_up(
                _TooSlow(f"a left shift by {right} has more than {POWER_BITS} bits")
            )
        return
    if isinstance(right, Fraction) and right.denominator == 1:
        right = right.numerator
    if not isinstance(right, int) or isinstance(right, bool):
        return
    bits = _bits(left)
    if bits is None or bits < 2 or (right < 0 and isinstance(left, int)):
        return
    if abs(right) * bits > POWER_BITS:
        raise _giving_up(
            _TooSlow(
                f"a power of a number of {bits} bits to the {right} has more than "
                f"{POWER_BITS} bits"
            )
        )


def _lean_total(name: str, left: Any, right: Any) -> Any:
    """Lean's value where Python's operation raised ``ZeroDivisionError``; else ``_MISSING``."""
    try:
        zero = left == 0 and right < 0 if name == "pow" else right == 0
    except Exception:  # noqa: BLE001 - operands that cannot say are not a division by zero
        return _MISSING
    if not _is_truth(zero) or not zero:
        return _MISSING
    return left if name == "mod" else 0


def _arithmetic(name: str) -> Callable[[Any, Any], Any]:
    """Python's operator ``name``, as both readings compute it at a draw."""
    python = getattr(operator, name)

    def apply(left: Any, right: Any) -> Any:
        if name in ("pow", "lshift"):
            _computable(name, left, right)
        try:
            return python(left, right)
        except ZeroDivisionError:
            if not is_totalized():
                raise
            total = _lean_total(name, left, right)
            if total is _MISSING:
                raise
            return total

    apply.__name__ = apply.__qualname__ = f"lanky_{name}"
    return apply


_ARITHMETIC: dict[type, str] = {
    ast.Div: ".lanky.truediv",
    ast.FloorDiv: ".lanky.floordiv",
    ast.Mod: ".lanky.mod",
    ast.Pow: ".lanky.pow",
    ast.LShift: ".lanky.lshift",
}


@dataclass(frozen=True)
class _Outcome:
    """What one reading of one annotation came to at one draw: a value, or what it raised."""

    value: Any = None
    error: Exception | None = None
    #: What a sum with no value came to at its points, where that is the difference.
    sums: str = ""
    #: A quantified annotation reached its answer without visiting a body.
    empty_domain: bool = False

    def text(self) -> str:
        """The outcome as a reason says it."""
        if self.error is not None:
            said = f"raises {type(self.error).__name__}: {self.error}"
        else:
            said = f"computes {_shown(self.value)}"
        if self.sums:
            said += f", its sums with no value coming to {self.sums} at their points"
        return said


def _shown(value: Any) -> str:
    """A value as a reason shows it: a term rendered, a family as its values, short."""
    if isinstance(value, Term):
        text = render(value)
    elif isinstance(value, Table):
        text = repr(value.values)
    else:
        text = repr(value)
    return text if len(text) <= 120 else text[:117] + "..."
