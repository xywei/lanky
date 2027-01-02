"""The computer-algebra oracle: heuristic simplification of algebraic identities via SymPy."""

from __future__ import annotations

import math
import os
import time
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec

from lanky.cas import Untranslatable, check_shape, equations, simplify_difference, sympy_module
from lanky.deadline import Expired, deadline, ran_late
from lanky.ledger import Fact, Status
from lanky.opaque_parameters import symbols_of
from lanky.terms import Term, render

__all__ = ["DEFAULT_TIMEOUT", "CasOracle"]

#: Seconds the simplifier may take over one fact before it is declined, unless
#: ``LANKY_CAS_TIMEOUT`` says otherwise.
DEFAULT_TIMEOUT = 60.0

#: How much of a term or a difference a reason quotes.
_QUOTED = 160


#: The deadline each fact gets (see :mod:`lanky.deadline`), and what it raises.
_deadline = deadline
_Expired = Expired


def _quoted(text: str) -> str:
    """``text`` on one line, shortened to what a reason quotes."""
    text = " ".join(str(text).split())
    return text if len(text) <= _QUOTED else text[: _QUOTED - 3] + "..."


def _sympy_version() -> str | None:
    """The installed sympy's version, read without importing it."""
    try:
        return version("sympy")
    except PackageNotFoundError:
        return None


class CasOracle:
    """Decide an identity by simplifying the difference of its sides to zero, with sympy."""

    name = "cas"

    def __init__(self, timeout: float | None = None) -> None:
        #: Seconds per fact; ``None`` reads ``LANKY_CAS_TIMEOUT`` when a fact is offered.
        self.timeout = timeout

    def trust_class(self) -> str:
        """A simplifier, whose answers are not guaranteed: ``heuristic``."""
        return "heuristic"

    def availability(self) -> tuple[bool, str]:
        """Whether sympy is here to be asked, and the one-line reason if not.

        Answered without importing sympy, which takes a moment, so ``lanky
        check`` does not pay for it to print a status line.
        """
        if os.environ.get("LANKY_CAS_DISABLE"):
            return False, "disabled by LANKY_CAS_DISABLE"
        if find_spec("sympy") is None:
            return False, 'sympy is not installed (pip install "lanky[cas]")'
        installed = _sympy_version()
        return True, f"sympy {installed}" if installed else ""

    def can_establish(self, fact: Fact, /) -> bool:
        """Whether ``fact`` asserts equations of a shape :mod:`lanky.cas` accepts."""
        if not isinstance(fact.term, Term):
            return False
        try:
            check_shape(fact.term)
        except Untranslatable:
            return False
        return True

    def limits(self) -> dict[str, float]:
        """What sympy may use on one fact, for ``--report json``. It counts no steps."""
        return {"seconds_per_fact": self._seconds()}

    def _seconds(self) -> float:
        if self.timeout is not None:
            return self.timeout
        given = os.environ.get("LANKY_CAS_TIMEOUT")
        if given is None:
            return DEFAULT_TIMEOUT
        try:
            seconds = float(given)
        except ValueError:
            seconds = math.nan
        if not math.isfinite(seconds):
            raise ValueError(
                f"LANKY_CAS_TIMEOUT is {given!r}, which is not a finite number of seconds"
            )
        return seconds

    def establish(self, fact: Fact, /) -> Fact | None:
        """Return ``DECIDED`` when SymPy simplifies every equation difference to ``0``."""
        try:
            check_shape(fact.term)
            sympy = sympy_module()
        except (Untranslatable, ImportError) as exc:
            return self._declined(fact, str(exc))
        try:
            seconds = self._seconds()
        except ValueError as exc:
            return self._declined(fact, str(exc))
        started = time.monotonic()
        translating = True
        owner = object()
        try:
            with _deadline(seconds, owner):
                found = equations(fact.term)
                expand = any(symbol.expand_func for symbol in symbols_of(fact.term))
                translating = False
                for equation in found:
                    difference = simplify_difference(
                        equation.left - equation.right, expand_func=expand
                    )
                    if difference != 0:
                        return self._declined(
                            fact,
                            f"sympy simplifies the difference of the sides of "
                            f"{_quoted(render(equation.term))} to {_quoted(difference)}, "
                            "not 0",
                        )
        except _Expired as exc:
            if exc.owner is not owner:
                raise
            if translating:
                return self._late(
                    fact, f"sympy did not finish translating the statement within {seconds:g} s"
                )
            return self._late(fact, f"sympy did not finish within {seconds:g} s")
        except Untranslatable as exc:
            return self._declined(fact, str(exc))
        except Exception as exc:  # noqa: BLE001 - a simplifier that fails declines
            return self._declined(fact, f"sympy raised {type(exc).__name__}: {_quoted(exc)}")
        return fact.with_status(
            Status.DECIDED,
            self.name,
            cas_equations=len(found),
            cas_seconds=round(time.monotonic() - started, 3),
            cas_version=f"sympy {sympy.__version__}",
        )

    def _late(self, fact: Fact, reason: str) -> Fact:
        """The fact declined by the clock. sympy counts no steps, so it has no other limit."""
        declined = self._declined(fact, reason)
        return declined.with_status(
            declined.status, **ran_late(fact.provenance, self.name, reason)
        )

    def _declined(self, fact: Fact, reason: str) -> Fact:
        """The fact unchanged, with why the simplifier did not decide it."""
        return fact.with_status(fact.status, declined=f"{self.name}: {reason}")
