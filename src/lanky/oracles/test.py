"""The property-test oracle: execution-based sampling and counterexample refutation."""

from __future__ import annotations

import pymbolic.primitives as prim

from lanky.ledger import Fact, Status
from lanky.terms import Forall, conjuncts
from lanky.testing import OpenStatement, check

__all__ = ["TestOracle"]


class TestOracle:
    """Establish facts by sampling them."""

    name = "property-test"

    #: Not a pytest test class, despite the name.
    __test__ = False

    def __init__(self, samples: int = 200, seed: int = 0) -> None:
        self.samples = samples
        self.seed = seed

    def trust_class(self) -> str:
        """Evidence from execution, the weakest class."""
        return "test"

    def can_establish(self, fact: Fact, /) -> bool:
        """Whether ``fact.term`` is an evaluable expression node or concrete ``bool``."""
        return isinstance(fact.term, prim.ExpressionNode | bool)

    def establish(self, fact: Fact, /) -> Fact | None:
        """Sample the fact's term; ``TESTED``, ``REFUTED``, or decline."""
        term = fact.term
        if isinstance(term, Forall):
            variables = [(var.name, domain) for var, domain in term.binders]
            hypotheses = list(conjuncts(term.guard))
            goal = term.body
        else:
            variables, hypotheses, goal = [], [], term
        try:
            report = check(variables, hypotheses, goal, self.samples, self.seed)
        except (OpenStatement, NameError, AttributeError) as exc:
            # A name nothing binds has no value at a draw (#67), nor has one misspelt
            # in the body of a function the statement calls: say which, as the reason
            # the tester declined, which `lanky check` prints.
            return fact.with_status(fact.status, declined=f"{self.name}: {exc}")
        except Exception as exc:  # noqa: BLE001 - an oracle that cannot run declines
            return fact.with_status(
                fact.status, reason=f"{self.name} could not run: {exc}"
            )
        scope = (
            {"size_limits": report.size_limits, "sampled_sizes": report.sampled_sizes}
            if report.size_limits else {}
        )
        if not report.ok:
            return fact.with_status(
                Status.REFUTED,
                self.name,
                counterexample=report.counterexample,
                **scope,
                samples=report.samples,
                valid=report.valid,
                reason=report.reason,
            )
        # A goal whose quantifier got through to no point at any draw is
        # recorded as such, whatever else the report says, so that the check
        # can ask whether its guard is empty (see lanky.check.goal_guard_fact).
        goal = (
            {"goal_reached": report.goal_reached}
            if report.goal_reached is not None else {}
        )
        if report.valid == 0:
            # A pass over no valid draw is not evidence, so the status must not
            # improve. Returning the fact with the reason rather than ``None``
            # keeps the attempt in the ledger: the row stays ``ASSUMED`` and
            # says why nothing tested it. A draw the statement could not be
            # answered at (an unwitnessed existential over a sampled domain)
            # lands here too, which is the point: it is not a refutation. So
            # does a draw of a sort the tester has no sampler for, which never
            # reached the hypotheses, and ``unsampleable`` says how many.
            return fact.with_status(
                fact.status,
                untested=report.reason or "no draw satisfied the hypotheses",
                samples=report.samples,
                valid=0,
                undecided=report.undecided or None,
                unsampleable=report.unsampleable or None,
                skipped=report.skipped or None,
                **scope,
                **goal,
            )
        extra = {"undecided": report.undecided} if report.undecided else {}
        if report.reason and report.goal_reached != 0:
            # A pass on thin evidence says so (#55); a goal whose guard no draw
            # got through is said by the check instead, as goal_unreached.
            extra["reason"] = report.reason
        return fact.with_status(
            Status.TESTED,
            self.name,
            samples=report.samples,
            valid=report.valid,
            **extra,
            **scope,
            **goal,
        )
