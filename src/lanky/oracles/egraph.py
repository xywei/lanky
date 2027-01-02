"""Proof-carrying E-graph equational oracle (:mod:`lanky.egraph`).

Attempts to establish universally quantified algebraic equalities by bounded
equality saturation over verified ring/Horner rewrite rules, extracting a
step-by-step :class:`~lanky.egraph.EquivalenceProof` and independently
replaying every step via :func:`~lanky.egraph.replay_proof` before accepting
the equality.

Trust class is ``heuristic``: bounded saturation is incomplete (it may hit
iteration/node limits or lack a rule for an identity) and does not refute
false claims or inconsistent hypotheses. Every accepted equality carries its
verified proof certificate and cited ``lemmas_used`` in fact provenance.
"""

from __future__ import annotations

import os
import time
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from lanky.ledger import Fact, Status

if TYPE_CHECKING:
    from lanky.egraph import EquivalenceProof, Expr, PatNode, RewriteRule
    from lanky.proof_ir.types import Certificate, Obligation

__all__ = ["DEFAULT_MAX_ITERS", "DEFAULT_MAX_NODES", "EGraphOracle"]

#: Default iteration cap per equation during E-graph saturation.
DEFAULT_MAX_ITERS = 10

#: Default canonical E-node budget per equation during E-graph saturation.
DEFAULT_MAX_NODES = 4_000

_NUMERIC_SORTS = frozenset({"Nat", "Int", "Real", "Complex"})
_NAT_SORTS = frozenset({"Nat"})
_SAFE_OPS = frozenset(
    {
        "var",
        "const",
        "add",
        "sub",
        "mul",
        "neg",
        "pow",
        "fma",
        "abs",
        "min",
        "max",
        "elementary",
    }
)
_PARTIAL_ELEMENTARY = frozenset({"log", "sqrt"})


def _classify_domain(domain: Any) -> tuple[bool, bool]:
    """Return ``(is_numeric, uses_nat)`` for a scalar binder domain, unwrapping refinements."""
    from lanky.prelude import FinType, Refined, Sort

    while isinstance(domain, Refined):
        domain = domain.base
    if isinstance(domain, FinType):
        return True, True
    if isinstance(domain, Sort):
        if domain.name in _NUMERIC_SORTS:
            return True, domain.name in _NAT_SORTS
        return False, False
    return False, False


def _is_safe_expr(expr: Expr, *, allow_sub_neg: bool) -> bool:
    """Return whether ``expr`` uses only total operators sound under our rewrite rules."""
    stack = [expr]
    while stack:
        cur = stack.pop()
        if cur.op not in _SAFE_OPS:
            return False
        if not allow_sub_neg:
            if cur.op in ("sub", "neg"):
                return False
            if cur.op == "const" and not isinstance(cur.value, bool):
                if isinstance(cur.value, complex):
                    return False
                try:
                    if cur.value < 0:
                        return False
                except TypeError:
                    return False
        if cur.op == "elementary" and cur.value in _PARTIAL_ELEMENTARY:
            return False
        if cur.op == "pow" and len(cur.children) == 2:
            exp = cur.children[1]
            if exp.op == "const" and isinstance(exp.value, (int, float)) and exp.value < 0:
                return False
            if exp.op == "neg":
                return False
        stack.extend(cur.children)
    return True


def _expr_to_ground_pattern(expr: Expr) -> PatNode:
    """Lift a concrete :class:`Expr` to a ground :class:`PatNode` (zero pattern variables)."""
    from lanky.egraph import PatNode

    return PatNode(
        expr.op,
        tuple(_expr_to_ground_pattern(child) for child in expr.children),
        expr.value,
    )


def _extract_problem(
    term: Any,
) -> list[tuple[Expr, Expr, list[tuple[Expr, Expr]], bool]] | None:
    """Extract ``[(lhs, rhs, equational_hyps, uses_nat), ...]`` or ``None`` if outside fragment."""
    from lanky.egraph import from_term
    from lanky.prelude import Refined
    from lanky.terms import Comparison, Forall, LogicalAnd, Term, conjuncts

    if not isinstance(term, Term):
        return None

    out: list[tuple[Expr, Expr, list[tuple[Expr, Expr]], bool]] = []

    def _collect_hyps(props: Sequence[Any], allow_sub_neg: bool) -> list[tuple[Expr, Expr]]:
        hyps: list[tuple[Expr, Expr]] = []
        for prop in props:
            if isinstance(prop, Comparison) and prop.operator == "==":
                try:
                    hl = from_term(prop.left)
                    hr = from_term(prop.right)
                except TypeError:
                    continue
                if _is_safe_expr(hl, allow_sub_neg=allow_sub_neg) and _is_safe_expr(
                    hr, allow_sub_neg=allow_sub_neg
                ):
                    hyps.append((hl, hr))
        return hyps

    def _walk(node: Any, hyps: list[tuple[Expr, Expr]], uses_nat: bool) -> bool:
        if isinstance(node, Forall):
            local_nat = uses_nat
            raw_props: list[Any] = []
            for _var, domain in node.binders:
                ok, is_nat = _classify_domain(domain)
                if not ok:
                    return False
                local_nat = local_nat or is_nat
                cur_dom = domain
                while isinstance(cur_dom, Refined):
                    for prop in cur_dom.props:
                        raw_props.extend(conjuncts(prop))
                    cur_dom = cur_dom.base
            if node.guard is not None:
                raw_props.extend(conjuncts(node.guard))
            next_hyps = [*hyps, *_collect_hyps(raw_props, allow_sub_neg=not local_nat)]
            return _walk(node.body, next_hyps, local_nat)
        if isinstance(node, LogicalAnd):
            if not node.children:
                return False
            return all(_walk(child, hyps, uses_nat) for child in node.children)
        if isinstance(node, Comparison) and node.operator == "==":
            try:
                lhs = from_term(node.left)
                rhs = from_term(node.right)
            except TypeError:
                return False
            allow_sub_neg = not uses_nat
            if not _is_safe_expr(lhs, allow_sub_neg=allow_sub_neg) or not _is_safe_expr(
                rhs, allow_sub_neg=allow_sub_neg
            ):
                return False
            out.append((lhs, rhs, list(hyps), uses_nat))
            return True
        return False

    if not _walk(term, [], False) or not out:
        return None
    return out


class EGraphOracle:
    """Establish algebraic equalities by bounded proof-carrying E-graph saturation.

    Every established equality is independently verified step-by-step via
    :func:`lanky.egraph.replay_proof`, and its :class:`~lanky.egraph.EquivalenceProof`
    and cited ``lemmas_used`` are attached to the returned :class:`~lanky.ledger.Fact`
    provenance.
    """

    name = "egraph"

    def __init__(
        self,
        *,
        rules: Sequence[RewriteRule] | None = None,
        max_iters: int = DEFAULT_MAX_ITERS,
        max_nodes: int = DEFAULT_MAX_NODES,
        fold_constants: bool = True,
    ) -> None:
        self.rules = None if rules is None else tuple(rules)
        self.max_iters = max_iters
        self.max_nodes = max_nodes
        self.fold_constants = fold_constants

    def trust_class(self) -> str:
        """Bounded equational saturation is sound on its ruleset but incomplete: ``heuristic``."""
        return "heuristic"

    def availability(self) -> tuple[bool, str]:
        """Always available (pure Python) unless disabled by ``LANKY_EGRAPH_DISABLE``."""
        if os.environ.get("LANKY_EGRAPH_DISABLE"):
            return False, "disabled by LANKY_EGRAPH_DISABLE"
        return True, "proof-carrying e-graph"

    def limits(self) -> dict[str, int]:
        """What one search may use, for ``--report json``: counts, and no clock."""
        return {"iterations": self.max_iters, "nodes": self.max_nodes}

    def can_establish(self, fact: Fact, /) -> bool:
        """Whether ``fact`` asserts algebraic equalities accepted by the E-graph engine."""
        if fact.term is None:
            return False
        return _extract_problem(fact.term) is not None

    def establish(self, fact: Fact, /) -> Fact | None:
        """Return ``DECIDED`` with proof provenance when every equation saturates & replays."""
        if fact.term is None:
            return None
        problem = _extract_problem(fact.term)
        if problem is None:
            return None

        from lanky.egraph import (
            DEFAULT_RULES,
            SEMIRING_RULES,
            EGraph,
            RewriteRule,
            replay_proof,
        )

        started = time.monotonic()
        proofs: list[EquivalenceProof] = []
        all_lemmas: set[str] = set()
        total_steps = 0

        for lhs, rhs, hyps, uses_nat in problem:
            if self.rules is not None:
                active_rules = self.rules
            else:
                active_rules = SEMIRING_RULES if uses_nat else DEFAULT_RULES

            eg = EGraph()
            lhs_id = eg.add_expr(lhs)
            rhs_id = eg.add_expr(rhs)

            hyp_rules: list[RewriteRule] = []
            for idx, (h_lhs, h_rhs) in enumerate(hyps):
                hl_id = eg.add_expr(h_lhs)
                hr_id = eg.add_expr(h_rhs)
                rname = f"hyp_eq_{idx}"
                lref = f"hypothesis.eq_{idx}"
                eg.union(hl_id, hr_id, rule_name=rname, lemma_ref=lref)
                hyp_rules.append(
                    RewriteRule(
                        rname,
                        _expr_to_ground_pattern(h_lhs),
                        _expr_to_ground_pattern(h_rhs),
                        lemma_ref=lref,
                        bidirectional=True,
                    )
                )

            eg.rebuild()
            if not eg.equivalent(lhs_id, rhs_id):
                eg.saturate(
                    active_rules,
                    max_iters=self.max_iters,
                    max_nodes=self.max_nodes,
                    fold_constants=self.fold_constants,
                    stop_when=lambda g, a=lhs_id, b=rhs_id: g.equivalent(a, b),
                )

            if not eg.equivalent(lhs_id, rhs_id):
                return None

            proof = eg.explain(lhs_id, rhs_id)
            replay_rules = (*active_rules, *hyp_rules) if hyp_rules else active_rules
            if not replay_proof(proof, replay_rules):
                return None

            proofs.append(proof)
            all_lemmas.update(proof.lemmas_used)
            total_steps += len(proof.steps)

        return fact.with_status(
            Status.DECIDED,
            self.name,
            egraph_equations=len(proofs),
            egraph_steps=total_steps,
            egraph_seconds=round(time.monotonic() - started, 4),
            lemmas_used=sorted(all_lemmas),
            egraph_proof=proofs[0] if len(proofs) == 1 else tuple(proofs),
            egraph_proofs=tuple(proofs),
            egraph_trace=[step.format() for proof in proofs for step in proof.steps],
        )

    def prove_obligation(self, obligation: Obligation, /) -> Certificate:
        """Attempt to discharge ``obligation`` via proof-carrying E-graph saturation."""
        from lanky.egraph import (
            DEFAULT_RULES,
            SEMIRING_RULES,
            EGraph,
            RewriteRule,
            replay_proof,
        )
        from lanky.ir.nodes import Comparison
        from lanky.proof_ir.lower import obligation_to_term
        from lanky.proof_ir.types import (
            AlgebraicIdentity,
            AlgebraicRewrite,
            AssertStep,
            Certificate,
            Discharge,
            EvidenceTier,
            ProofNode,
        )

        term = obligation_to_term(obligation)
        problem = _extract_problem(term)
        if problem is None:
            return Certificate(
                obligation_id=obligation.id,
                status="declined",
                evidence_tier=None,
                proof=None,
                backend=self.name,
                metadata={
                    "obligation_digest": obligation.digest(),
                    "reason": "obligation outside E-graph equational fragment",
                },
            )

        started = time.monotonic()
        proofs: list[tuple[EquivalenceProof, str]] = []
        all_lemmas: set[str] = set()
        total_steps = 0

        for lhs, rhs, hyps, uses_nat in problem:
            if self.rules is not None:
                active_rules = self.rules
                ruleset_name = "custom"
            else:
                active_rules = SEMIRING_RULES if uses_nat else DEFAULT_RULES
                ruleset_name = "semiring" if uses_nat else "default"

            eg = EGraph()
            lhs_id = eg.add_expr(lhs)
            rhs_id = eg.add_expr(rhs)

            hyp_rules: list[RewriteRule] = []
            for idx, (h_lhs, h_rhs) in enumerate(hyps):
                hl_id = eg.add_expr(h_lhs)
                hr_id = eg.add_expr(h_rhs)
                rname = f"hyp_eq_{idx}"
                lref = f"hypothesis.eq_{idx}"
                eg.union(hl_id, hr_id, rule_name=rname, lemma_ref=lref)
                hyp_rules.append(
                    RewriteRule(
                        rname,
                        _expr_to_ground_pattern(h_lhs),
                        _expr_to_ground_pattern(h_rhs),
                        lemma_ref=lref,
                        bidirectional=True,
                    )
                )

            eg.rebuild()
            if not eg.equivalent(lhs_id, rhs_id):
                eg.saturate(
                    active_rules,
                    max_iters=self.max_iters,
                    max_nodes=self.max_nodes,
                    fold_constants=self.fold_constants,
                    stop_when=lambda g, a=lhs_id, b=rhs_id: g.equivalent(a, b),
                )

            if not eg.equivalent(lhs_id, rhs_id):
                return Certificate(
                    obligation_id=obligation.id,
                    status="unproved",
                    evidence_tier=None,
                    proof=None,
                    backend=self.name,
                    metadata={
                        "obligation_digest": obligation.digest(),
                        "reason": "E-graph saturation did not equate sides within budget",
                        "egraph_seconds": round(time.monotonic() - started, 4),
                    },
                )

            proof = eg.explain(lhs_id, rhs_id)
            replay_rules = (*active_rules, *hyp_rules) if hyp_rules else active_rules
            if not replay_proof(proof, replay_rules):
                return Certificate(
                    obligation_id=obligation.id,
                    status="unproved",
                    evidence_tier=None,
                    proof=None,
                    backend=self.name,
                    metadata={
                        "obligation_digest": obligation.digest(),
                        "reason": "E-graph proof failed independent replay verification",
                    },
                )

            proofs.append((proof, ruleset_name))
            all_lemmas.update(proof.lemmas_used)
            total_steps += len(proof.steps)

        if len(proofs) == 1:
            eq_proof, ruleset = proofs[0]
            proof_node: ProofNode = Discharge(
                justification=AlgebraicRewrite(proof=eq_proof, ruleset=ruleset),
                goal=obligation.goal,
                origin=obligation.origin,
            )
        else:
            from lanky.egraph import to_term

            proof_node = Discharge(
                justification=AlgebraicIdentity(method="conjunction"),
                goal=obligation.goal,
                origin=obligation.origin,
            )
            for idx in range(len(proofs) - 1, -1, -1):
                eq_proof, ruleset = proofs[idx]
                sub_goal = Comparison(to_term(eq_proof.source), "==", to_term(eq_proof.target))
                proof_node = AssertStep(
                    prop=sub_goal,
                    justification=AlgebraicRewrite(proof=eq_proof, ruleset=ruleset),
                    rest=proof_node,
                    label=f"eq_{idx}",
                    origin=obligation.origin,
                )

        return Certificate(
            obligation_id=obligation.id,
            status="proved",
            evidence_tier=EvidenceTier.EGRAPH_PROVED,
            proof=proof_node,
            counterexample=None,
            backend=self.name,
            metadata={
                "obligation_digest": obligation.digest(),
                "egraph_equations": len(proofs),
                "egraph_steps": total_steps,
                "egraph_seconds": round(time.monotonic() - started, 4),
                "lemmas_used": sorted(all_lemmas),
            },
        )
