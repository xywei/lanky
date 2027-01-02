"""The steps a written proof leaves open, ``by(...)``: what each needs, and what is known there."""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

from lanky.citations import Citation
from lanky.proofs._trace_ir import Asserted, ClaimDef, Leaf, Proof, Question
from lanky.proofs.cases import decide, shape_of
from lanky.terms import Comparison, Forall, conjuncts, free_variables, render

__all__ = ["open_steps"]

#: The most facts the line to start from names.
MAX_STARTING_FACTS = 4


def open_steps(proof: Proof) -> list[dict[str, Any]]:
    """Each step ``proof`` leaves open, with its goal, the facts known there and a line to paste.

    An entry has ``where`` and ``source``, the line; ``goal``, what is to be shown;
    ``when``, the conditions of its case, each with its line; ``known``, a name and a
    statement for each fact; ``paste``, a line to put in its place; and ``enough``,
    whether the algebra of the step follows from the facts that line names. Every
    text is Python as a proof writes it.
    """
    out: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for leaf in proof.leaves:
        for line, goal, before, asserted in _left_open(proof, leaf):
            when = [
                (item.condition, item.line)
                for item in before
                if isinstance(item, Question) and not item.forced
            ]
            key = (line, _said(goal), tuple(_said(condition) for condition, _ in when))
            if key in seen:
                continue
            seen.add(key)
            out.append(_account(proof, leaf, line, goal, before, asserted, when))
    return sorted(out, key=lambda entry: entry["line"] or 0)


def _left_open(
    proof: Proof, leaf: Leaf
) -> Iterator[tuple[int | None, Any, tuple[Any, ...], Asserted | None]]:
    """The open steps of one case: the line, the goal, and what the case holds before it."""
    for index, item in enumerate(leaf.order):
        if isinstance(item, Asserted) and item.hole:
            for part in item.parts:
                yield item.line, part, leaf.order[:index], item
    if leaf.hole:
        goal = proof.conclusion
        if proof.claim is not None and isinstance(goal, Forall):
            goal = goal.body
        yield leaf.line, goal, leaf.order, None


def _account(
    proof: Proof,
    leaf: Leaf,
    line: int | None,
    goal: Any,
    before: Sequence[Any],
    asserted: Asserted | None,
    when: Sequence[tuple[Any, int]],
) -> dict[str, Any]:
    import linecache

    base = os.path.basename(proof.path)
    domain = _domain(proof)
    known = [[name, _said(prop)] for name, prop in proof.theorem.hypotheses]
    if domain:
        known.append(["the loop's domain", " and ".join(_said(part) for part in domain)])
    for item in before:
        if isinstance(item, Asserted):
            said = " and ".join(_said(part) for part in item.parts)
            known.append([f"line {item.line}", f"{said} (known from here on, without citing it)"])
    if proof.claim is not None:
        known.append([_conclusion_name(proof), "the conclusion, at a point the loop has filled in"])
    named = {name for name, _ in proof.theorem.hypotheses}
    for cited in proof.cited:
        name = Citation(cited, None, None).name
        if name not in named and getattr(cited, "term", None) is not None:
            named.add(name)
            known.append([name, _said(cited.term)])
    facts = [
        *(part for _name, prop in proof.theorem.hypotheses for part in conjuncts(prop)),
        *domain,
        *(condition for condition, _ in when),
    ]
    found = _a_fact_that_closes(proof, goal, facts)
    cited = [found.text()] if found is not None else _about_the_same(proof, goal)
    if asserted is not None:
        said = " and ".join(_said(part) for part in asserted.parts)
        paste = f"assert {said}, by({', '.join(cited)})"
    else:
        paste = f"{'yield' if leaf.point else 'return'} by({', '.join(cited)})"
    return {
        "line": line,
        "where": f"{base}:{line}",
        "source": linecache.getline(proof.path, line).strip() if line else "",
        "goal": _said(goal),
        "when": [[_said(condition), f"{base}:{at}"] for condition, at in when],
        "known": known,
        "paste": paste,
        "enough": found is not None,
    }


def _said(term: Any) -> str:
    """A statement, or a chain of them, as a proof writes it."""
    from lanky.outline import python_source
    from lanky.proofs._trace_ir import TracedChain

    if isinstance(term, TracedChain):
        links = " ".join(f"{link.relation} {_said(link.term)}" for link in term.links)
        return f"{_said(term.start)} {links}"
    try:
        return python_source(term)
    except Exception:  # noqa: BLE001 - a term the surface cannot write is shown as the table does
        return render(term)


def _domain(proof: Proof) -> list[Any]:
    goal = proof.conclusion
    if proof.claim is None or not isinstance(goal, Forall):
        return []
    return [part for part in conjuncts(goal.guard) if part is not None]


def _conclusion_name(proof: Proof) -> str:
    assert proof.claim is not None
    return f"{proof.claim.name}[...]"


def _types(proof: Proof) -> dict[str, Any]:
    from lanky.proofs.report import _case_types

    return _case_types(proof)


def _relation(goal: Any) -> Any:
    """``goal`` as one comparison, or ``None``."""
    goal = getattr(goal, "claim", goal)
    return goal if isinstance(goal, Comparison) else None


def _a_fact_that_closes(proof: Proof, goal: Any, facts: Sequence[Any]) -> Citation | None:
    """A hypothesis, or the conclusion at an earlier point, from which ``goal`` follows alone.

    Its conditions hold in the case, and the algebra is checked with exact numbers by
    sympy. Lean has not seen it: the next check does.
    """
    from lanky.induction import Lemma
    from lanky.matching import candidate_points, instantiate
    from lanky.proofs.report import _candidates, combination

    claim = _relation(goal)
    if claim is None or claim.operator != "==":
        return None
    types = _types(proof)
    for source in _candidates(proof):
        if isinstance(source, ClaimDef):
            prop = proof.conclusion
        else:
            prop = getattr(source, "prop", None)
            prop = getattr(source, "term", None) if prop is None else prop
        if prop is None:
            continue
        name = Citation(source, None, None).name
        for part in conjuncts(prop) or (prop,):
            shape = shape_of(part)
            if not isinstance(shape.body, Comparison) or shape.body.operator != "==":
                continue
            unknowns = [var.name for var, _ in shape.binders]
            try:
                points = candidate_points(
                    Lemma(name, shape.binders, shape.premises, shape.body), [claim], types
                )
                for values in points:
                    if _closes(source, shape, unknowns, values, claim, facts, types, instantiate,
                               combination):
                        bracket = Citation(source, tuple(values) or None, None, bracket=True)
                        return bracket
            except Exception:  # noqa: BLE001 - a fact that cannot be tried is not offered
                continue
    return None


def _closes(
    source: Any, shape: Any, unknowns: Sequence[str], values: Sequence[Any], claim: Any,
    facts: Sequence[Any], types: Mapping[str, Any], instantiate: Any, combination: Any,
) -> bool:
    from lanky.proofs._trace_finalize import earlier_point

    if isinstance(source, ClaimDef) and not earlier_point(source, values):
        return False
    solution = dict(zip(unknowns, values, strict=True))
    _body, guards = shape.at(solution)
    if not all(decide(guard, facts, types) is True for guard in guards):
        return False
    return combination(claim, [instantiate(shape.body, solution)], types) is not None


def _about_the_same(proof: Proof, goal: Any) -> list[str]:
    """The hypotheses that share a table or a variable with ``goal``, for a line to start from."""
    wanted = _names(goal)
    if proof.claim is not None:
        wanted -= set(proof.claim.params)
    sharing = [
        name
        for name, prop in proof.theorem.hypotheses
        if wanted & _names(prop)
    ]
    return (sharing or [name for name, _ in proof.theorem.hypotheses])[:MAX_STARTING_FACTS]


def _names(term: Any) -> set[str]:
    if hasattr(term, "links"):
        out = set(free_variables(term.start))
        for link in term.links:
            out |= set(free_variables(link.term))
        return out
    try:
        return set(free_variables(term))
    except Exception:  # noqa: BLE001 - a term with no variables to name shares none
        return set()
