"""Backend-independent lowering between traced proofs, claims, facts, and :mod:`lanky.proof_ir`."""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

from lanky.ir.nodes import Forall, LogicalAnd, Var
from lanky.ir.pretty import conjuncts
from lanky.proof_ir.types import (
    AlgebraicIdentity,
    AssertStep,
    CaseSplit,
    ChainLink,
    ChainStep,
    Discharge,
    Hole,
    Induction,
    Justification,
    LemmaRef,
    Obligation,
    Origin,
    ProofNode,
)

__all__ = [
    "lower_proof_to_ir",
    "obligation_from_claim",
    "obligation_from_fact",
    "obligation_from_proof",
    "obligation_to_term",
]


# {{{ Obligation conversion helpers


def obligation_to_term(obligation: Obligation) -> Any:
    """Assemble an :class:`Obligation` into a closed :class:`~lanky.ir.nodes.Term`."""
    guard: Any = None
    if len(obligation.hypotheses) == 1:
        guard = obligation.hypotheses[0]
    elif len(obligation.hypotheses) > 1:
        guard = LogicalAnd(obligation.hypotheses)
    if obligation.params:
        binders = tuple((Var(name), domain) for name, domain in obligation.params)
        return Forall(binders, obligation.goal, guard)
    if guard is not None:
        return Forall((), obligation.goal, guard)
    return obligation.goal


def obligation_from_fact(fact: Any, *, tags: Sequence[str] = ()) -> Obligation:
    """Build an :class:`Obligation` from a :class:`~lanky.ledger.Fact`."""
    term = getattr(fact, "term", None)
    params: list[tuple[str, Any]] = []
    hyps: list[Any] = []
    goal: Any = term
    while isinstance(goal, Forall):
        for var, domain in goal.binders:
            params.append((var.name, domain))
        if goal.guard is not None:
            hyps.extend(conjuncts(goal.guard))
        goal = goal.body
    where = getattr(fact, "where", "") or ""
    file_name: str | None = None
    line_num: int | None = None
    if ":" in where:
        head, tail = where.rsplit(":", 1)
        file_name = head or None
        if tail.isdigit():
            line_num = int(tail)
    elif where:
        file_name = where
    origin = Origin(
        kind=str(getattr(fact, "kind", "fact") or "fact"),
        line=line_num,
        file=file_name,
        detail={"owner": str(getattr(fact, "owner", "") or "")},
    )
    ob_id = str(getattr(fact, "id", "") or "")
    if not ob_id:
        tmp = Obligation(
            id="tmp",
            params=tuple(params),
            hypotheses=tuple(hyps),
            goal=goal,
            origin=origin,
            tags=tuple(tags),
        )
        ob_id = f"ob:{tmp.digest()[:16]}"
    return Obligation(
        id=ob_id,
        params=tuple(params),
        hypotheses=tuple(hyps),
        goal=goal,
        origin=origin,
        tags=tuple(tags),
    )


def obligation_from_claim(claim: Any, *, tags: Sequence[str] = ()) -> Obligation:
    """Build an :class:`Obligation` from a ``@claim`` object."""
    params = list(getattr(claim, "variables", ()))
    hyps = [part for _name, prop in getattr(claim, "hypotheses", ()) for part in conjuncts(prop)]
    goal = getattr(claim, "goal", None)
    if isinstance(goal, Forall):
        for var, domain in goal.binders:
            params.append((var.name, domain))
        if goal.guard is not None:
            hyps.extend(conjuncts(goal.guard))
        goal = goal.body
    path = getattr(claim, "path", None)
    line = getattr(claim, "line", None)
    origin = Origin(
        kind="claim",
        line=line if isinstance(line, int) else None,
        file=os.path.basename(path) if isinstance(path, str) and path else None,
        detail={"name": str(getattr(claim, "__name__", "") or "")},
    )
    ob_id = str(getattr(claim, "fact_id", None) or getattr(claim, "__name__", None) or "claim")
    return Obligation(
        id=ob_id,
        params=tuple(params),
        hypotheses=tuple(hyps),
        goal=goal,
        origin=origin,
        tags=tuple(tags),
    )


def obligation_from_proof(proof: Any, *, tags: Sequence[str] = ()) -> Obligation:
    """Build an :class:`Obligation` from a traced written :class:`~lanky.proofs._trace_ir.Proof`."""
    theorem = proof.theorem
    base = obligation_from_claim(theorem, tags=tags)
    if proof.goal is None or proof.goal is theorem.goal:
        return base
    params = list(getattr(theorem, "variables", ()))
    hyps = [part for _name, prop in getattr(theorem, "hypotheses", ()) for part in conjuncts(prop)]
    goal = proof.goal
    if isinstance(goal, Forall):
        for var, domain in goal.binders:
            params.append((var.name, domain))
        if goal.guard is not None:
            hyps.extend(conjuncts(goal.guard))
        goal = goal.body
    return Obligation(
        id=base.id,
        params=tuple(params),
        hypotheses=tuple(hyps),
        goal=goal,
        origin=base.origin,
        tags=base.tags,
    )


# }}}


# {{{ Written Proof -> ProofNode lowering


def _citation_to_lemma_ref(citation: Any) -> LemmaRef:
    source = citation.source
    bindings: dict[str, Any] = {}
    values = getattr(citation, "values", None)
    if values is not None:
        param_names: tuple[str, ...] = ()
        if hasattr(source, "params"):
            param_names = tuple(source.params)
        elif hasattr(source, "variables"):
            param_names = tuple(name for name, _ in source.variables)
        for idx, val in enumerate(values):
            key = param_names[idx] if idx < len(param_names) else f"_{idx}"
            if val is not None:
                bindings[key] = val
    module = str(getattr(source, "module", "") or "")
    fact_id = getattr(source, "fact_id", None)
    return LemmaRef(
        citation=str(citation.name),
        bindings=bindings,
        module=module,
        fact_id=str(fact_id) if fact_id else None,
    )


def _citations_to_justification(
    facts: Sequence[Any] | None, *, hole: bool = False, routine: bool = False
) -> Justification:
    if hole:
        return Hole("by(...)")
    if not facts:
        return AlgebraicIdentity(method="routine" if routine else "algebra")
    refs = tuple(_citation_to_lemma_ref(c) for c in facts)
    if len(refs) == 1:
        return refs[0]
    return AlgebraicIdentity(method="combination", witnesses=refs)


def _node_uses_claim_call(node: Any) -> bool:
    """Return whether any leaf or assert under ``node`` recursively cites the claim."""
    if node is None:
        return False
    for item in getattr(node, "items", ()):
        for fact in getattr(item, "facts", ()) or ():
            if getattr(fact, "is_claim", False):
                return True
        for part in getattr(item, "parts", ()) or ():
            for link in getattr(part, "links", ()) or ():
                for fact in getattr(link, "facts", ()) or ():
                    if getattr(fact, "is_claim", False):
                        return True
    if node.leaf is not None:
        return any(getattr(c, "is_claim", False) for c in node.leaf.citations)
    return _node_uses_claim_call(node.then) or _node_uses_claim_call(node.otherwise)


def _lower_leaf(leaf: Any, goal: Any, file_name: str | None) -> ProofNode:
    origin = Origin(
        kind="hole" if leaf.hole else "leaf",
        line=leaf.line,
        file=file_name,
    )
    just = _citations_to_justification(
        leaf.facts,
        hole=bool(leaf.hole),
        routine=leaf.facts is None,
    )
    return Discharge(justification=just, goal=goal, origin=origin)


def _wrap_items(items: Sequence[Any], cont: ProofNode, file_name: str | None) -> ProofNode:
    """Wrap ``cont`` with pre-split ``Asserted`` / ``TracedChain`` steps in execution order."""
    from lanky.proofs._trace_ir import Asserted, TracedChain

    node = cont
    for item in reversed(items):
        if not isinstance(item, Asserted):
            continue
        for part in reversed(item.parts):
            if isinstance(part, TracedChain) and len(part.links) > 1:
                links: list[ChainLink] = []
                for left, link in part.steps():
                    link_just = _citations_to_justification(link.facts, hole=bool(link.hole))
                    link_origin = Origin("link", link.line, file_name)
                    links.append(
                        ChainLink(
                            left=left,
                            relation=link.relation,
                            right=link.term,
                            justification=link_just,
                            origin=link_origin,
                        )
                    )
                chain_origin = Origin("chain", part.line or item.line, file_name)
                node = ChainStep(
                    links=tuple(links),
                    rest=node,
                    label=part.name or "",
                    origin=chain_origin,
                )
            elif isinstance(part, TracedChain):
                _left, single_link = next(part.steps())
                step_just = _citations_to_justification(
                    single_link.facts, hole=bool(single_link.hole or item.hole)
                )
                step_origin = Origin("asserted", single_link.line or item.line, file_name)
                node = AssertStep(
                    prop=part.claim,
                    justification=step_just,
                    rest=node,
                    label=part.name or "",
                    origin=step_origin,
                )
            else:
                step_just = _citations_to_justification(item.facts, hole=bool(item.hole))
                step_origin = Origin("asserted", item.line, file_name)
                node = AssertStep(
                    prop=part,
                    justification=step_just,
                    rest=node,
                    origin=step_origin,
                )
    return node


def _lower_node(node: Any, goal: Any, file_name: str | None) -> ProofNode:
    if node is None:
        return Discharge(
            justification=AlgebraicIdentity(method="contradiction", detail="unreachable branch"),
            goal=goal,
        )
    if node.leaf is not None and node.question is None:
        core = _lower_leaf(node.leaf, goal, file_name)
    else:
        question = node.question
        assert question is not None
        split_origin = Origin("split", question.line, file_name)
        then_ir = _lower_node(node.then, goal, file_name)
        else_ir = _lower_node(node.otherwise, goal, file_name)
        core = CaseSplit(
            condition=question.prop,
            then_branch=then_ir,
            else_branch=else_ir,
            origin=split_origin,
        )
    return _wrap_items(node.items, core, file_name)


def lower_proof_to_ir(proof: Any) -> ProofNode:
    """Lower a traced written :class:`~lanky.proofs._trace_ir.Proof` into a :class:`ProofNode`.

    Handles case splits, intermediate assertions, chained comparisons, open holes,
    and inductive/recursive written proofs (attaching the computed termination measure).
    """
    from lanky.proofs._compile_ir import measure as compute_measure

    file_name = os.path.basename(proof.path) if getattr(proof, "path", None) else None
    conclusion = proof.conclusion
    goal = conclusion.body if isinstance(conclusion, Forall) else conclusion
    root = proof.root

    if proof.claim is not None and proof.calls:
        conditions = [
            part
            for _name, prop in getattr(proof.theorem, "hypotheses", ())
            for part in conjuncts(prop)
        ]
        if isinstance(conclusion, Forall) and conclusion.guard is not None:
            conditions.extend(conjuncts(conclusion.guard))
        measured = compute_measure(proof.claim, proof.calls, conditions)
        ind_origin = Origin("induction", proof.claim.line, file_name, {"said": measured.said})

        # If the top-level split cleanly separates a non-recursive base case from a
        # recursive step, surface both explicitly on the Induction node.
        if root.question is not None and not root.items:
            then_rec = _node_uses_claim_call(root.then)
            else_rec = _node_uses_claim_call(root.otherwise)
            if not then_rec and else_rec:
                return Induction(
                    var=measured.names[0],
                    measure=measured.names,
                    base=_lower_node(root.then, goal, file_name),
                    step=_lower_node(root.otherwise, goal, file_name),
                    direction=measured.kind,
                    bound=measured.bound,
                    origin=ind_origin,
                )
            if then_rec and not else_rec:
                return Induction(
                    var=measured.names[0],
                    measure=measured.names,
                    base=_lower_node(root.otherwise, goal, file_name),
                    step=_lower_node(root.then, goal, file_name),
                    direction=measured.kind,
                    bound=measured.bound,
                    origin=ind_origin,
                )

        body_ir = _lower_node(root, goal, file_name)
        return Induction(
            var=measured.names[0],
            measure=measured.names,
            base=None,
            step=body_ir,
            direction=measured.kind,
            bound=measured.bound,
            origin=ind_origin,
        )

    return _lower_node(root, goal, file_name)


# }}}
