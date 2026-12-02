"""The property-test oracle: the weakest oracle, and the one always available.

The design idea. A statement whose variables have sorts is a predicate, so it
can be sampled. That is evidence and not proof, which is exactly what the trust
class ``test`` records in the ledger. Its real value is the other direction: a
counterexample is definite, so this oracle is the one that can answer
``REFUTED``, and it carries the counterexample in the fact's provenance where a
reader can see it.

A pass over zero valid draws establishes nothing, so in that case the oracle
leaves the status alone, records ``untested`` and the reason in the fact's
provenance, and the fact is reported as ``ASSUMED`` rather than as a vacuous
pass.

A term that is already a concrete ``bool`` belongs here too. ``-> 1 == 2`` has
no binders and no hypotheses, so Python answered the annotation while it was
being evaluated and the fact's term is ``False`` rather than a pymbolic node.
Nothing is sampled there, but everything else about it is this oracle's
business: ``True`` is ``TESTED`` over the one draw there is and ``False`` is
``REFUTED``, which is what keeps a false closed claim out of the ledger's
``ASSUMED`` rows and makes ``lanky check`` exit 1 on it.

A goal that is a universal is watched for one more thing: whether its
quantifier got through to any point of its guarded domain at any draw. When it
never did, a pass says nothing about the goal's body, and the provenance
records ``goal_reached: 0`` for :func:`lanky.check.establish` to examine.
Positive counts are also retained, distinguishing measured coverage from a
plugin tester that did not count it.

A pass whose draws mostly decided nothing, or whose valid draws are all at a
few assignments, is still ``TESTED``, and its ``reason`` says that the
evidence is thin (:func:`lanky.testing.thin_pass_reason`); ``lanky check``
prints it under the table.

A statement that mentions a name nothing in it binds, a misspelt parameter or
sort, has no value for it at any draw, so it is not sampled (#67, #74): the
fact keeps its status, and the reason is recorded as ``declined``, which
``lanky check`` prints in a ``DECLINED`` line naming the names
(:class:`lanky.testing.OpenStatement`).
"""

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
        """Willing to try any fact that has a term to evaluate.

        A concrete ``bool`` is such a term. It is not a pymbolic node, because
        a closed comparison such as ``1 == 2`` is answered by Python before
        lanky sees it, and declining it used to leave the falsest statement
        there is sitting in the ledger as ``ASSUMED``.
        """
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
        except OpenStatement as exc:
            # A name nothing binds has no value at a draw (#67): say which, as
            # the reason the tester declined, which `lanky check` prints.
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
