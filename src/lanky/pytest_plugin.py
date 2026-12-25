"""A pytest plugin: theorems are collected as test items."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from lanky.theory import Claim

__all__ = ["TheoremItem", "pytest_pycollect_makeitem"]


class TheoremFailure(AssertionError):
    """A theorem was refuted by a draw, mentions a name nothing in it binds, or is misread."""


class TheoremItem(pytest.Item):
    """One collected theorem, run as a property test."""

    def __init__(self, *, theorem: Claim, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.theorem = theorem

    def runtest(self) -> None:
        """Sample the statement; fail on a counterexample, skip on a vacuous pass."""
        from lanky.ledger import Status
        from lanky.testing import OpenStatement

        reading = self.theorem.faithful_fact()
        if reading.status is Status.REFUTED:
            provenance = reading.provenance
            raise TheoremFailure(
                f"{self.theorem.statement}\n"
                f"the term is not what the annotations compute: {provenance.get('witness')}\n"
                f"counterexample: {provenance.get('counterexample')}\n"
                f"{provenance.get('reason')}"
            )
        try:
            report = self.theorem.report()
        except OpenStatement as exc:
            raise TheoremFailure(f"{self.theorem.statement}\n{exc}") from None
        if not report.ok:
            raise TheoremFailure(
                f"{self.theorem.statement}\n"
                f"counterexample: {report.counterexample}"
            )
        if report.valid == 0:
            # The reason comes from the report, because "no valid draw" has
            # more than one cause: hypotheses nothing satisfied, a draw that
            # could not be completed, or a statement no draw could decide.
            reason = report.reason or "no draw satisfied the hypotheses"
            pytest.skip(f"{reason}: {self.name}")
        if report.goal_reached == 0:
            # The goal held at every valid draw because its quantifier got
            # through to no point at any of them: its guard never held.
            pytest.skip(f"{report.reason}: {self.name}")

    def repr_failure(self, excinfo: Any, style: Any = None) -> str:
        """Report the counterexample without a Python traceback."""
        if isinstance(excinfo.value, TheoremFailure):
            return str(excinfo.value)
        return super().repr_failure(excinfo, style)

    def reportinfo(self) -> tuple[Any, int, str]:
        """Point at the theorem's source line."""
        return self.path, self.theorem.line - 1, f"{self.theorem.noun} {self.name}"


def pytest_pycollect_makeitem(collector: Any, name: str, obj: object) -> Any:
    """Collect a theorem as a test item, unless its name is private."""
    if name.startswith("_"):
        return None
    theory = sys.modules.get("lanky.theory")
    if theory is None:
        return None
    if isinstance(obj, theory.Claim):
        return TheoremItem.from_parent(collector, name=name, theorem=obj)
    return None
