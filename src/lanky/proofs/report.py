"""Translate Lean's written-proof answers and algebra diagnostics back to Python source lines."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import pymbolic.primitives as prim

from lanky._term_ops import unrefined
from lanky.audit import TRUSTED_AXIOMS, audit_failure
from lanky.citations import Citation
from lanky.proofs.cases import Shape, _has_sympy, affine, from_affine, shape_of
from lanky.proofs.trace import (
    Asserted,
    ClaimDef,
    Given,
    Leaf,
    Proof,
    ProofError,
    earlier_point,
    shown,
)
from lanky.terms import Forall, Var, init_args, render

__all__ = [
    "CLOSED_WITH_HOLES",
    "Failure",
    "also_needs",
    "audit",
    "case_text",
    "combination",
    "explain_failure",
    "failure_of",
    "fix_for",
    "left_over",
    "read",
    "tidy",
    "verdict",
]

ALLOWED_AXIOMS = TRUSTED_AXIOMS
CLOSED_WITH_HOLES = "closed with holes"

_REFUSAL_HEADLINES = {
    "self-reference": "the claim calls itself in its own proof",
    "later": "the conclusion is cited where the loop has not reached",
    "no-point": "a fact cited by its name fits no single point",
    "measure": "the conclusion is not cited at earlier points",
    "claim": "the claim's tree is not used as lanky reads it",
    "form": "the claim's tree is not used as lanky reads it",
    "close": "a case of the proof has no closing line",
    "return": "a return gives something that is no reason",
    "loop-return": "a return ends the loop at its first point",
    "mixed": "the proof closes cases with yield and also returns",
    "yield": "a yield is not where a point of the conclusion's domain is",
    "assert": "an assert is not a step lanky reads",
    "false": "a step of its proof is false",
    "question": "the proof asks a question lanky does not split on",
    "raised": "the proof raised",
    "paths": "the proof does not run the same way on every path",
    "cite": "a fact is cited at the wrong number of values",
    "unsupported": "Lean cannot state part of the proof",
    "chain": "the chain does not give the claim",
}


@dataclass(frozen=True)
class Failure:
    """One diagnostic failure on a written proof, mapped to its Python line and fix."""

    kind: str
    line: int | None
    headline: str
    lines: tuple[str, ...] = ()
    fix: str | None = None
    repair: Any = field(default=None, compare=False, repr=False)
    branch: str | None = None
    branch_location: str | None = None
    residual: str | None = None

    def to_dict(self, path: str | None = None) -> dict[str, Any]:
        """Serialize the failure for ledger provenance, attaching a source snippet if ``path``."""
        out: dict[str, Any] = {
            "kind": self.kind,
            "line": self.line,
            "headline": self.headline,
            "lines": list(self.lines),
            "fix": self.fix,
            "branch": self.branch,
            "residual": self.residual,
        }
        if self.branch_location is not None:
            out["branch_location"] = self.branch_location
        if path and self.line:
            import linecache

            out["source"] = linecache.getline(path, self.line).strip()
            out["where"] = f"{os.path.basename(path)}:{self.line}"
        return out


def failure_of(error: ProofError) -> Failure:
    """Convert a pre-Lean :class:`ProofError` into a :class:`Failure`."""
    return Failure(
        error.kind,
        error.line,
        _REFUSAL_HEADLINES.get(error.kind, "the proof is refused"),
        (error.message,),
        error.fix,
    )


# {{{ the algebra of a step


def _algebra(claim: Any, types: Mapping[str, Any]) -> Any:
    if not _has_sympy():
        return None
    from lanky.induction import Case, _Algebra, _sympy
    from lanky.prelude import FnType

    sympy = _sympy()
    if sympy is None:
        return None
    families = frozenset(
        name for name, sort in types.items() if isinstance(unrefined(sort), FnType)
    )
    return _Algebra(sympy, Case("step", claim, (), dict(types), {}, families), sums=True)


def combination(claim: Any, bodies: Sequence[Any], types: Mapping[str, Any]) -> list[Any] | None:
    """Find linear-combination multipliers combining ``bodies`` into ``claim``, or ``None``."""
    from lanky.induction import _Instance, _solve, _Unsupported

    algebra = _algebra(claim, types)
    if algebra is None:
        return None
    sympy = algebra.sympy
    try:
        goal = algebra.side(claim, {})
        instances = [
            _Instance(None, (), (side := algebra.side(body, {})), algebra.applications(side))  # type: ignore[arg-type]
            for body in bodies
        ]
    except (_Unsupported, Exception):  # noqa: BLE001 - unreadable terms yield no combination
        return None
    try:
        multipliers = _solve(sympy, goal, instances)
    except Exception:  # noqa: BLE001 - solver failure yields no combination
        multipliers = None
    if multipliers is None:
        multipliers = _one_of_them(sympy, goal, [inst.side for inst in instances])
    return None if multipliers is None else [algebra.back(m) for m in multipliers]


def _one_of_them(sympy: Any, goal: Any, sides: Sequence[Any]) -> list[Any] | None:
    for index, side in enumerate(sides):
        for sign in (1, -1):
            try:
                if sympy.expand(goal - sign * side) != 0:
                    continue
            except Exception:  # noqa: BLE001 - unexpandable term does not match
                break
            multipliers = [sympy.Integer(0)] * len(sides)
            multipliers[index] = sympy.Integer(sign)
            return multipliers
    return None


def left_over(claim: Any, bodies: Sequence[Any], types: Mapping[str, Any]) -> Any | None:
    """Residual term remaining after cancelling ``bodies`` from ``claim`` as best they pair."""
    from lanky.induction import _Unsupported

    algebra = _algebra(claim, types)
    if algebra is None:
        return None
    sympy = algebra.sympy
    try:
        remainder = sympy.expand(algebra.side(claim, {}))
        sides = [sympy.expand(algebra.side(body, {})) for body in bodies]
    except (_Unsupported, Exception):  # noqa: BLE001 - unreadable algebra leaves no residual
        return None
    used = [False] * len(sides)

    def take(index: int, mine: Any, theirs: Any) -> None:
        nonlocal remainder
        own = sides[index].coeff(mine)
        if own == 0:
            return
        remainder = sympy.expand(remainder - (remainder.coeff(theirs) / own) * sides[index])
        used[index] = True

    for _ in range(len(sides)):
        for index, side in enumerate(sides):
            if not used[index]:
                apps = algebra.applications(side) & algebra.applications(remainder)
                shared = sorted(apps, key=str)
                if shared:
                    take(index, shared[0], shared[0])
    for index, side in enumerate(sides):
        if used[index]:
            continue
        for mine in sorted(algebra.applications(side), key=str):
            theirs = [
                atom
                for atom in sorted(algebra.applications(remainder), key=str)
                if atom.func == mine.func
            ]
            if theirs:
                take(index, mine, theirs[0])
                break
    return 0 if remainder == 0 else back(algebra, remainder)


def back(algebra: Any, expr: Any) -> Any:
    """Convert a sympy expression (including applications) back to a lanky term."""
    from lanky.cas import from_sympy

    sympy = algebra.sympy
    atoms = sorted(algebra.applications(expr), key=str)
    variables: dict[str, Any] = {name: Var(name) for name in algebra.case.variables}
    sums = {atom: term for term, atom in getattr(algebra, "atoms", ())}
    marks = {}
    for index, atom in enumerate(atoms):
        mark = sympy.Symbol(f"lanky_application_{index}")
        marks[atom] = mark
        if atom in sums:
            variables[mark.name] = sums[atom]
            continue
        arguments = tuple(_tidy_argument(from_sympy(arg, variables)) for arg in atom.args)
        idx = arguments if len(arguments) > 1 else arguments[0]
        variables[mark.name] = Var(str(atom.func))[idx]
    return from_sympy(expr.xreplace(marks), variables)


def tidy(term: Any) -> Any:
    """Rewrite family arguments in ``term`` into canonical affine form."""
    from lanky.terms import Exists, Sum

    if isinstance(term, prim.Subscript):
        index = term.index if isinstance(term.index, tuple) else (term.index,)
        index = tuple(_tidy_argument(item) for item in index)
        return type(term)(tidy(term.aggregate), index if len(index) > 1 else index[0])
    if isinstance(term, prim.Call):
        return type(term)(
            tidy(term.function), tuple(_tidy_argument(item) for item in term.parameters)
        )
    if isinstance(term, Forall | Exists | Sum):
        return term
    if isinstance(term, prim.ExpressionNode):
        return type(term)(
            *(
                tuple(tidy(item) for item in child) if isinstance(child, tuple) else tidy(child)
                for child in init_args(term)
            )
        )
    return term


def tidy_prop(prop: Any) -> Any:
    """Tidy a proposition, normalizing affine comparison sides."""
    from lanky.terms import Comparison

    if isinstance(prop, prim.Comparison):
        sides = [
            tidy(side) if (form := affine(side)) is None else from_affine(form)
            for side in (prop.left, prop.right)
        ]
        return Comparison(sides[0], prop.operator, sides[1])
    return tidy(prop)


def _tidy_argument(argument: Any) -> Any:
    form = affine(argument)
    return tidy(argument) if form is None else from_affine(form)


# }}}


# {{{ the cases and what the facts say


def _branch_info(conditions: Sequence[tuple[Any, int]], path: str) -> tuple[str | None, str | None]:
    if not conditions:
        return None, None
    said = " and ".join(render(cond) for cond, _ in conditions)
    lines = ", ".join(dict.fromkeys(str(line) for _, line in conditions if line))
    return said, (f"{os.path.basename(path)}:{lines}" if lines else None)


def case_text(conditions: Sequence[tuple[Any, int]], path: str) -> str:
    """Format a case's path conditions as ``When ... (file.py:48, 50)``, or ``""``."""
    said, loc = _branch_info(conditions, path)
    if said is None:
        return ""
    return f"When {said}" + (f" ({loc})" if loc else "")


def _label(citation: Citation, values: Sequence[Any]) -> str:
    if citation.values is not None:
        return citation.text()
    if not values:
        return citation.name
    return f"{citation.name}, at ({', '.join(shown(v) for v in values)})"


def _shapes(source: Any, proof: Proof) -> list[Shape]:
    if isinstance(source, ClaimDef):
        goal = proof.conclusion
        body = goal.body if isinstance(goal, Forall) else goal
        binders = tuple(
            (Var(name), domain) for name, domain in zip(source.params, source.domains, strict=True)
        )
        return [Shape(binders, tuple(("value", name) for name in source.params), body)]
    if isinstance(source, Given):
        return [shape_of(part) for part in source.parts]
    return [shape_of(source.term)]


def _key(value: Any) -> str:
    return "None" if value is None else shown(value)


def fix_for(step: Any, proof: Proof, measure: Any = None) -> tuple[int, Citation] | None:
    """Suggest re-pointing one cited fact of ``step`` so a linear combination closes it."""
    from lanky.induction import Lemma
    from lanky.matching import candidate_points, instantiate

    del measure
    instances = list(step.instances)
    claim = step.claim
    for index, instance in enumerate(instances):
        citation = instance.citation
        if citation.values is None:
            continue
        shapes = _shapes(citation.source, proof)
        if instance.part >= len(shapes):
            continue
        shape = shapes[instance.part]
        if not isinstance(shape.body, prim.Comparison):
            continue
        unknowns = [var.name for var, _ in shape.binders]
        others = [other.body for pos, other in enumerate(instances) if pos != index]
        lemma = Lemma(citation.name, shape.binders, shape.premises, shape.body)
        tried: set[tuple[str, ...]] = {tuple(_key(v) for v in citation.values)}
        try:
            points = candidate_points(lemma, [*others, claim], step.types)
        except Exception:  # noqa: BLE001 - unmatchable fact offers no fix
            continue
        for values in points:
            key = tuple(_key(v) for v in values)
            if key in tried or (citation.is_claim and not earlier_point(citation.source, values)):
                continue
            tried.add(key)
            body = instantiate(shape.body, dict(zip(unknowns, values, strict=True)))
            if combination(claim, [*others, body], step.types) is not None:
                return index, replace(citation, values=tuple(values))
    return None


def also_needs(step: Any, proof: Proof, measure: Any = None) -> Citation | None:
    """Find an uncited fact available in ``proof`` whose addition makes ``step`` follow."""
    from lanky.induction import Lemma
    from lanky.matching import candidate_points

    del measure
    instances = list(step.instances)
    bodies = [inst.body for inst in instances]
    if not _equation(step.claim) or not all(_equation(body) for body in bodies):
        return None
    if combination(step.claim, bodies, step.types) is not None:
        return None
    terms = [*bodies, step.claim]
    cited: dict[str, set[tuple[str, ...]]] = {}
    for inst in instances:
        cited.setdefault(inst.citation.name, set()).add(tuple(_key(v) for v in inst.values))
    for source in _candidates(proof):
        shapes = _shapes(source, proof)
        if not shapes:
            continue
        unknowns = [var.name for var, _ in shapes[0].binders]
        if any([var.name for var, _ in s.binders] != unknowns for s in shapes):
            continue
        name = Citation(source, None, None).name
        tried = set(cited.get(name, ()))
        if not all(_equation(s.body) for s in shapes):
            continue
        if not unknowns:
            if () not in tried and combination(
                step.claim, [*bodies, *(s.body for s in shapes)], step.types
            ) is not None:
                return Citation(source, None, step.where)
            continue
        for shape in shapes:
            lemma = Lemma(name, shape.binders, shape.premises, shape.body)
            try:
                points = candidate_points(lemma, terms, step.types)
            except Exception:  # noqa: BLE001 - unmatchable fact adds nothing
                continue
            for values in points:
                key = tuple(_key(v) for v in values)
                if key in tried:
                    continue
                tried.add(key)
                if isinstance(source, ClaimDef) and not earlier_point(source, values):
                    continue
                solution = dict(zip(unknowns, values, strict=True))
                extra = [each.at(solution)[0] for each in shapes]
                if combination(step.claim, [*bodies, *extra], step.types) is not None:
                    return Citation(source, tuple(values), step.where, bracket=True)
    return None


def _equation(term: Any) -> bool:
    return isinstance(term, prim.Comparison) and term.operator == "=="


def _candidates(proof: Proof) -> list[Any]:
    givens: dict[str, Given] = {}
    for leaf in proof.leaves:
        for citation in leaf.citations:
            if isinstance(citation.source, Given):
                givens.setdefault(citation.source.name, citation.source)
    out: list[Any] = [
        givens[name] if name in givens else Given(name, prop, None)  # type: ignore[arg-type]
        for name, prop in getattr(proof.theorem, "hypotheses", ())
    ]
    if proof.claim is not None:
        out.append(proof.claim)
    out.extend(proof.cited)
    return out


def written_with(step: Any, citation: Citation) -> str:
    """Format ``step`` rewritten to include ``citation`` in its ``by(...)``."""
    owner = getattr(step, "owner", None)
    if isinstance(owner, Asserted):
        texts = [*(fact.text() for fact in owner.facts), citation.text()]
        return f"assert ..., by({', '.join(texts)})"
    leaf: Leaf | None = step.leaf
    texts = [*(fact.text() for fact in (leaf.facts if leaf else ()) or ()), citation.text()]
    word = "yield" if leaf is not None and leaf.point else "return"
    return f"{word} by({', '.join(texts)})"


def known_lines(
    claim: Any, types: Mapping[str, Any], exclude: Sequence[str] = ()
) -> tuple[list[str], list[str]]:
    """Suggest facts from :mod:`lanky.known` matching ``claim`` as ``(lines, names)``."""
    try:
        from lanky.suggest import suggestions

        fitting = suggestions(claim, dict(types), exclude=tuple(exclude))
    except Exception:  # noqa: BLE001 - suggestions are best-effort help
        return [], []
    return [s.text for s in fitting], list(dict.fromkeys(s.name for s in fitting))


# }}}


# {{{ reading Lean's answer


def audit(
    messages: Sequence[Mapping[str, Any]], declared: str | Sequence[str], holes: bool = False
) -> str | None:
    """Return an error string if the axiom audit of ``declared`` fails, else ``None``."""
    names = (declared,) if isinstance(declared, str) else tuple(declared)
    allowed = TRUSTED_AXIOMS | {"sorryAx"} if holes else TRUSTED_AXIOMS
    return audit_failure([str(m.get("data", "")) for m in messages], names, allowed)


def verdict(proof: Proof, command: Any, record: Mapping[str, Any]) -> tuple[str, list[Failure]]:
    """Classify Lean's response as ``closed``, ``closed with holes``, or ``failed``."""
    messages = list(record.get("messages") or ())
    errors = [m for m in messages if m.get("severity") == "error"]
    sorries = list(record.get("sorries") or ())
    allowed = set(getattr(command, "hole_lines", ()) or ())
    stray = [item for item in sorries if item.get("line") not in allowed]
    names = getattr(command, "audited", ()) or (command.declared,)
    if not errors and not sorries and audit(messages, names) is None:
        return "closed", []
    if not errors and sorries and not stray and audit(messages, names, holes=True) is None:
        return CLOSED_WITH_HOLES, []
    closed, failures = read(proof, command, record)
    return ("closed" if closed else "failed"), failures


def read(proof: Proof, command: Any, record: Mapping[str, Any]) -> tuple[bool, list[Failure]]:
    """Return ``(accepted, failures)`` mapping Lean messages back to Python source lines."""
    messages = list(record.get("messages") or ())
    errors = [m for m in messages if m.get("severity") == "error"]
    sorries = list(record.get("sorries") or ())
    problem = audit(messages, getattr(command, "audited", ()) or (command.declared,))
    if not errors and not sorries and problem is None:
        return True, []
    failures: list[Failure] = []
    seen: set[tuple[Any, str]] = set()
    for error in errors:
        origin = command.origin_at(error.get("line"), error.get("column"))
        failure = _failure(proof, command, origin, error=error)
        key = (failure.line, failure.kind)
        if key not in seen:
            seen.add(key)
            failures.append(failure)
    negative = [f for f in failures if f.kind == "negative"]
    if negative:
        return False, negative
    measured = [f for f in failures if f.kind == "measure"]
    others = [f for f in failures if f.kind != "measure"]
    if measured and not others:
        return False, measured[:1]
    failures = others
    if not failures:
        if sorries:
            failures.append(Failure("lean", None, "Lean accepted the proof with a sorry in it"))
        elif problem is not None:
            failures.append(Failure("lean", None, problem))
    failures.sort(key=lambda f: (f.line is None, f.line or 0))
    return False, failures


def _lean_error_summary(error: Mapping[str, Any] | None, *, limit: int = 160) -> str | None:
    if not isinstance(error, Mapping):
        return None
    data = str(error.get("data") or "").strip()
    first = next((line.strip() for line in data.splitlines() if line.strip()), "") if data else ""
    if not first:
        return None
    return f"{first[: limit - 3].rstrip()}..." if len(first) > limit else first


def _lean_hint_lines(error: Mapping[str, Any] | None) -> tuple[str, ...]:
    summary = _lean_error_summary(error)
    return (
        (f"Lean said: {summary}", "--show-lean shows what Lean said")
        if summary
        else ("--show-lean shows what Lean said",)
    )


def _failure(
    proof: Proof,
    command: Any,
    origin: Any,
    error: Mapping[str, Any] | None = None,
) -> Failure:
    if origin is None:
        return Failure("lean", None, "Lean did not accept the proof", _lean_hint_lines(error))
    detail, kind = origin.detail, origin.kind
    if kind == "condition":
        return _condition(proof, origin)
    if kind == "step":
        return _step(proof, command, detail["step"])
    if kind == "routine":
        claim = detail.get("claim")
        conditions = detail.get("conditions") or ()
        branch, branch_loc = _branch_info(conditions, proof.path)
        case = case_text(conditions, proof.path)
        lead = f"{case}, the" if case else "The"
        lines = [f"{lead} case's claim is {render(claim)}, and lanky could not show it alone."]
        word = "yield" if detail.get("point") else "return"
        fix = f"give the facts it needs, as {word} by(f, g)"
        known, names = known_lines(claim, _case_types(proof), exclude=(proof.theorem.__name__,))
        if known:
            lines.append("What lanky knows of its shape:")
            lines.extend(f"  {line}" for line in known)
            fix += f", after from lanky.known import {', '.join(names)}"
        return Failure(
            "routine",
            origin.line,
            "a case lanky was left to close does not follow",
            tuple(lines),
            fix,
            branch=branch,
            branch_location=branch_loc,
        )
    if kind == "measure":
        claim = proof.claim
        params = ", ".join(claim.params) if claim else ""
        name = getattr(proof.theorem, "qualname", None) or proof.theorem.__name__
        return Failure(
            "measure",
            origin.line,
            "the conclusion is not cited at earlier points",
            (
                f"Lean could not show that each citation of {name}.conclusion is at an "
                f"earlier point of the loop than ({params}).",
            ),
            "cite the conclusion where one value is smaller and stays a natural number, or "
            "loop over a bounded domain with reversed(...) for a value that climbs",
        )
    if kind in ("cite", "call"):
        citation = detail.get("citation")
        named = citation.text() if citation is not None else "a fact"
        headline = f"Lean could not apply {named}"
    elif kind in ("chain", "link", "asserted", "asserted-end"):
        headline = "Lean could not read a step of the chain"
    elif kind in ("split", "pin"):
        headline = f"Lean could not split the case on {render(detail.get('condition'))}"
    else:
        headline = "Lean did not accept the proof"
    return Failure("lean", origin.line, headline, _lean_hint_lines(error))


def _case_types(proof: Proof) -> dict[str, Any]:
    types = dict(getattr(proof.theorem, "variables", ()))
    if proof.claim is not None:
        types.update(zip(proof.claim.params, proof.claim.domains, strict=True))
    elif isinstance(goal := getattr(proof.theorem, "goal", None), Forall):
        types.update((var.name, domain) for var, domain in goal.binders)
    return types


def _condition(proof: Proof, origin: Any) -> Failure:
    detail = origin.detail
    citation: Citation = detail["citation"]
    condition = detail.get("condition")
    values = detail.get("values") or ()
    conditions = detail.get("conditions") or ()
    negative = detail.get("negative")
    if negative and citation.is_claim and citation.values is not None:
        value = citation.values[list(citation.source.params).index(negative)]
        form = affine(value)
        drop = (
            -form.get(None, 0)
            if form is not None and set(form) <= {negative, None} and form.get(negative) == 1
            else None
        )
        if drop is not None and drop > 0:
            return Failure(
                "negative",
                origin.line,
                "the claim is cited at a negative value",
                (
                    f"{citation.text()} is at a negative {negative} when {negative} = "
                    f"{int(drop) - 1}: split off {negative} < {int(drop)} first.",
                ),
                f"split off {negative} < {int(drop)} first",
            )
        return Failure(
            "negative",
            origin.line,
            "the claim is cited at a negative value",
            (
                f"{citation.text()} may be at a negative {negative} in this case: split off "
                f"the cases where {render(value)} < 0 first.",
            ),
        )
    label = _label(citation, values)
    known = [*(detail.get("guards") or ()), *(fact for fact, _ in conditions)]
    has = " and ".join(render(tidy_prop(fact)) for fact in known) or "nothing that shows it"
    shown_cond = render(tidy_prop(condition)) if condition is not None else "a condition"
    return Failure(
        "condition",
        origin.line,
        "a condition of a cited fact is not met",
        (f"{label} needs {shown_cond}, and this case has {has}.",),
        f"cite {citation.name} in a case where {shown_cond}, or split that case off first",
    )


def _step(proof: Proof, command: Any, step: Any) -> Failure:
    branch, branch_loc = _branch_info(step.conditions, proof.path)
    case = case_text(step.conditions, proof.path)
    lead = f"{case}, the step needs" if case else "The step needs"
    lines = [f"{lead}   {render(tidy(step.claim))}"]
    labels = [_label(inst.citation, inst.values) for inst in step.instances]
    width = max((len(lbl) for lbl in labels), default=0)
    for label, inst in zip(labels, step.instances, strict=True):
        lines.append(f"  {label.ljust(width)} says   {render(tidy(inst.body))}")
    remainder = left_over(step.claim, [inst.body for inst in step.instances], step.types)
    residual: str | None = None
    if remainder is not None and not _is_zero(remainder):
        residual = f"{render(tidy(remainder))} == 0"
        lines.extend(("Left over:", f"    {residual}"))
    fix, repair = None, None
    found = fix_for(step, proof, command.measure)
    if found is not None:
        index, citation = found
        fix, repair = f"{citation.text()} makes the step follow", ("point", index, citation)
    elif (extra := also_needs(step, proof, command.measure)) is not None:
        said = _instance_bodies(extra, proof)
        says = f", which says {render(tidy(said[0]))}" if len(said) == 1 else ""
        lines.append(f"It also needs {_label(extra, ())}{says}.")
        fix, repair = written_with(step, extra), ("add", extra)
    if fix is None:
        cited = [inst.citation.name for inst in step.instances]
        known, names = known_lines(step.claim, step.types, exclude=(*cited, proof.theorem.__name__))
        if known:
            lines.append("No fact the proof cites gets there. What lanky knows of its shape:")
            lines.extend(f"  {line}" for line in known)
            one = "it" if len(names) == 1 else "one of them"
            fix = (
                f"cite {one}, after from lanky.known import {', '.join(names)}; "
                "or split the step in two"
            )
        elif residual is not None:
            fix = "cite the fact that gives what is left over, or split the step in two"
    return Failure(
        "step",
        step.where,
        "a step of its proof does not follow",
        tuple(lines),
        fix,
        repair,
        branch=branch,
        branch_location=branch_loc,
        residual=residual,
    )


def _instance_bodies(citation: Citation, proof: Proof) -> list[Any]:
    shapes = _shapes(citation.source, proof)
    if citation.values is None:
        return [shape.body for shape in shapes]
    return [
        shape.at(
            {var.name: val for (var, _), val in zip(shape.binders, citation.values, strict=False)}
        )[0]
        for shape in shapes
    ]


# }}}


def explain_failure(failure: Failure, *, path: str | None = None) -> dict[str, Any]:
    """Return a reverse-mapped diagnostic summary of a written-proof :class:`Failure`."""
    record = failure.to_dict(path=path)
    record["branches"] = [failure.branch] if failure.branch else []
    record["residual_goal"] = failure.residual
    return record


def _is_zero(term: Any) -> bool:
    return isinstance(term, int | float) and not isinstance(term, bool) and term == 0
