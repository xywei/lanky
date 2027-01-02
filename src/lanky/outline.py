"""Render proofs found by lanky back into Python bodies (``--proofs``) and outlines (``--steps``).

The Lean oracle attaches a :class:`FamilyPlan` or :class:`SumPlan` to a :class:`Script`; when it
closes a claim, :func:`found_proof` builds an untrusted provenance record formatted by
:func:`proof_lines` and :func:`step_lines`.
"""

from __future__ import annotations

import numbers
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from lanky._outline_render import (  # noqa: F401
    _TIDY,
    _domain_source,
    _first_seen,
    _from_affine,
    _generators,
    _head,
    _is_integer,
    _key,
    _negative_number,
    _simple,
    _tidy,
    _TidyRewriter,
    proof_lines,
    python_source,
    step_lines,
    written_step_lines,
)
from lanky._term_ops import (
    affine_int as _affine,
)
from lanky._term_ops import (
    application_spine as _spine,
)
from lanky._term_ops import (
    applications as _applications,
)
from lanky.induction import substitute
from lanky.terms import (
    Add,
    Comparison,
    Exists,
    Forall,
    LogicalAnd,
    Product,
    Subscript,
    Sum,
    Var,
    conjuncts,
    structurally_equal,
)
from lanky.visitor import TermRewriter

__all__ = [
    "FamilyPlan",
    "Script",
    "SumPlan",
    "found_proof",
    "hypothesis_names",
    "proof_lines",
    "python_source",
    "step_lines",
]


# {{{ what the ladder hands over


class Script(str):
    """A Lean tactic script carrying its ladder ``rung`` label and optional search ``plan``."""

    rung: str
    plan: Any

    def __new__(cls, text: str, rung: str = "", plan: Any = None) -> Script:
        script = super().__new__(cls, text)
        script.rung = rung
        script.plan = plan
        return script


@dataclass(frozen=True, eq=False)
class FamilyPlan:
    """Family-induction plan recorded by the search for :func:`found_proof`."""

    goal: Forall
    target: Var
    order: str
    step: int
    lowest: int
    successor: str
    hypothesis: str
    renaming: Mapping[str, Var]
    base: tuple[tuple[int | None, Any, tuple[Any, ...]], ...]
    inductive: tuple[Any, tuple[Any, ...]]
    split_sum: Any = None


@dataclass(frozen=True, eq=False)
class SumPlan:
    """Finite-sum exchange plan recorded by :mod:`lanky.sums`."""

    goal: Any
    left: Any
    order: tuple[int, ...]


# }}}


# {{{ the record


#: The words for a whole-goal tactic of the ladder, by the tactic as written.
_WHOLE_GOAL = {
    "omega": "by integer arithmetic",
    "decide": "by evaluating it",
    "simp": "by simplifying it",
    "simp_all": "by simplifying it with its hypotheses",
    "simp_all <;> omega": "by simplifying it, then by integer arithmetic",
    "norm_num": "by arithmetic on its numbers",
    "positivity": "by showing each part of it positive",
    "ring": "by algebra",
    "field_simp": "by algebra, clearing its denominators",
    "(field_simp; ring)": "by algebra, clearing its denominators",
    "linarith": "by linear arithmetic from its hypotheses",
    "nlinarith": "by nonlinear arithmetic from its hypotheses",
    "(push_cast; ring)": "by algebra",
}

#: The words for a script the ladder writes inline, by how its text starts.
_INLINE = (
    (
        "simp_all [",
        "by simplifying it with the rules for exp, log and sqrt, then linear arithmetic",
    ),
    ("simp (disch", "by simplifying it, a complex number by its real and imaginary parts"),
    ("simp [", "by simplifying it with the rules for exp, log and sqrt"),
    ("intro ", "under its quantifiers, by arithmetic and simplification"),
)


def _rung_of_text(text: str) -> str:
    """The words for a script that carries none: a whole-goal tactic, or an inline script."""
    words = _WHOLE_GOAL.get(text)
    if words is not None:
        return words
    if "Complex.ext_iff" in text:
        return "by simplifying it, a complex number by its real and imaginary parts"
    for start, words in _INLINE:
        if text.startswith(start):
            return words
    return "by a script of lanky's ladder"


def found_proof(
    fact: Any, statement: Any, tactic: str, *, given: bool = False
) -> dict[str, Any]:
    """Build the ``found_proof`` provenance record (``how``, optional ``body`` and ``steps``)."""
    if given:
        return {"how": "by the Lean script use_tactic gives it"}
    plan = getattr(tactic, "plan", None)
    rung = getattr(tactic, "rung", "") or _rung_of_text(str(tactic).strip())
    record: dict[str, Any] = {"how": rung}
    owner = getattr(fact, "owner", None) or "claim"
    try:
        if isinstance(plan, FamilyPlan):
            record.update(_family_record(plan, hypothesis_names(fact, statement), owner))
        elif isinstance(plan, SumPlan):
            record.update(_sum_record(plan, owner))
    except Exception:  # noqa: BLE001 - the record is a view, and never costs the proof
        pass
    return record


def hypothesis_names(fact: Any, statement: Any) -> dict[str, str]:
    """Map each Lean guard-hypothesis name in ``statement`` back to its Python parameter name."""
    sequent = getattr(fact, "provenance", {}).get("sequent")
    entries = sequent.get("hypotheses") if isinstance(sequent, dict) else None
    guard = getattr(getattr(fact, "term", None), "guard", None)
    if not entries or guard is None:
        return {}
    names = [str(entry[0]) for entry in entries]
    if len(names) == 1:
        props = [guard]
    elif isinstance(guard, LogicalAnd) and len(guard.children) == len(names):
        props = list(guard.children)
    else:
        return {}
    python = [name for name, prop in zip(names, props, strict=True) for _ in conjuncts(prop)]
    terms = statement.hypothesis_terms or (None,) * len(statement.hypotheses)
    lean = [
        name
        for (name, _), term in zip(statement.hypotheses, terms, strict=False)
        if term is not None
    ]
    if len(lean) != len(python):
        return {}
    return dict(zip(lean, python, strict=True))


# }}}


# {{{ the induction


#: Seconds sympy may take to write the terms of one case's chain, after the
#: proof; past them the case is one line, the claim and the facts it rests on.
CHAIN_SECONDS = 5.0

#: How many orders a step takes at a time, in words.
_AT_A_TIME = {2: "two", 3: "three", 4: "four"}


def _family_how(plan: FamilyPlan) -> str:
    """``by induction on a, two at a time``."""
    words = f"by induction on {plan.target.name}"
    if plan.step > 1:
        count = _AT_A_TIME.get(plan.step, str(plan.step))
        words += f", {count} at a time"
    return words


def _family_record(
    plan: FamilyPlan, names: Mapping[str, str], owner: str = "claim"
) -> dict[str, Any]:
    """The body and the outline of an induction over families.

    The body is a loop over ``owner.conclusion.domain``, printed only where
    its order fits the induction found (:func:`_loop_fits`); else the record
    holds the strategy in words alone, with the order of the conclusion's
    ``for`` that would fit.
    """
    variables = [var.name for var, _ in plan.goal.binders]
    order = plan.target.name
    cases: list[tuple[str | None, Any, tuple[Any, ...]]] = []
    for value, case, uses in plan.base:
        if value is None:
            orders = list(range(plan.lowest, plan.step))
            condition = (
                f"{order} == {orders[0]}" if len(orders) == 1 else f"{order} < {plan.step}"
            )
        else:
            condition = f"{order} == {value}"
        if plan.split_sum is not None and case.name == "zero":
            condition += f" and {python_source(_user(plan, plan.split_sum))} == 0"
        cases.append((condition, case, uses))
    cases.append((None, *plan.inductive))

    body = [f"for {', '.join(variables)} in {owner}.conclusion.domain:"]
    outline: list[tuple[str, list[tuple[str, str]]]] = []
    points: list[tuple[Any, ...]] = []
    for index, (condition, case, uses) in enumerate(cases):
        cited = _citations(plan, case, uses, names, owner, points)
        # the two conjuncts of p & q at one point are one citation
        texts = list(dict.fromkeys(text for text, _ in cited))
        # by() adds nothing: the case follows directly
        closed = f"yield by({', '.join(texts)})"
        if condition is None and index == 0:
            body.append(f"    {closed}")
        elif condition is None:
            body += ["    else:", f"        {closed}"]
        else:
            keyword = "if" if index == 0 else "elif"
            body += [f"    {keyword} {condition}:", f"        {closed}"]
        label = "otherwise:" if condition is None else f"if {condition}:"
        outline.append((label, _case_chain(plan, case, cited)))

    point = variables[0] if len(variables) == 1 else f"({', '.join(variables)})"
    head = f"the claim at {point}, for every {_binders_words(plan.goal)}, {_family_how(plan)}"
    steps = [head, *_outline(outline)]
    if _loop_fits(variables, points):
        return {"how": _family_how(plan), "body": body, "steps": steps}
    fitting = [order, *(name for name in variables if name != order)]
    how = _family_how(plan)
    if _loop_fits(fitting, [_reordered(variables, fitting, values) for values in points]):
        how += (
            f"; write the conclusion's for over {', '.join(fitting)} in that order, and a "
            f"loop over {owner}.conclusion.domain fits it"
        )
    return {"how": how, "steps": steps}


def _loop_fits(variables: list[str], points: list[tuple[Any, ...]]) -> bool:
    """Whether each point the induction cites comes earlier in a loop over ``variables``.

    The loop's order is lexicographic in the conclusion's ``for``, outer
    variables first (design 3.5): the first variable where a cited point
    differs from the loop's has to be smaller there.
    """
    from lanky.proofs.trace import _earlier

    return all(
        _earlier(variables, values, [1] * len(variables)) is None
        and any(_key((value,)) != name for name, value in zip(variables, values, strict=True))
        for values in points
    )


def _reordered(variables: list[str], order: list[str], values: tuple[Any, ...]) -> tuple[Any, ...]:
    """A point's values in another order of the variables."""
    at = dict(zip(variables, values, strict=True))
    return tuple(at[name] for name in order)


def _binders_words(goal: Forall) -> str:
    """``a, b in Nat``, ``i in Fin[n] and a, b in Nat``, with the claim's guard after ``with``."""
    groups: list[tuple[str, list[str]]] = []
    for var, domain in goal.binders:
        text = _domain_source(domain)
        if groups and groups[-1][0] == text:
            groups[-1][1].append(var.name)
        else:
            groups.append((text, [var.name]))
    parts = [f"{', '.join(names)} in {text}" for text, names in groups]
    words = parts[0] if len(parts) == 1 else f"{', '.join(parts[:-1])} and {parts[-1]}"
    if goal.guard is not None:
        words += f" with {python_source(goal.guard)}"
    return words


def _user(plan: FamilyPlan, term: Any) -> Any:
    """A term of a case in the claim's names: the step's order ``successor + step`` is the order."""
    values: dict[str, Any] = {
        introduced.name: Var(name) for name, introduced in plan.renaming.items()
    }
    if plan.order != plan.target.name:
        values[plan.order] = plan.target
    values[plan.successor] = Add((plan.target, -plan.step))
    return _tidy(substitute(term, values))


def _point(values: tuple[Any, ...]) -> str:
    """``(a - 2, b)``, or ``n - 1`` for one value."""
    texts = [python_source(value) for value in values]
    return texts[0] if len(texts) == 1 else f"({', '.join(texts)})"


def _citations(
    plan: FamilyPlan,
    case: Any,
    uses: tuple[Any, ...],
    names: Mapping[str, str],
    owner: str = "claim",
    points: list[tuple[Any, ...]] | None = None,
) -> list[tuple[str, Any]]:
    """Each fact a case's certificate uses, cited as a written proof cites it, in chain order.

    Pairs of the citation's text and the use it stands for, one per use: the
    two conjuncts of ``p & q`` at one point are two uses with one text, which
    the body writes once and the outline takes a link each for.
    """
    lemmas = {lemma.name: lemma for lemma in case.lemmas}
    ordered = _chain_order(case, uses, lemmas)
    index = [var.name for var, _ in plan.goal.binders].index(plan.target.name)

    # the points each fact is used at, to tell whether its name alone says which
    found: dict[str, set[str]] = {}
    for use in ordered:
        if use.lemma != plan.hypothesis and use.lemma in lemmas:
            name = names.get(use.lemma, use.lemma)
            found.setdefault(name, set()).add(_key(use.arguments))

    cited: list[tuple[str, Any]] = []
    for use in ordered:
        lemma = lemmas.get(use.lemma)
        if lemma is None:
            continue
        values = tuple(_user(plan, value) for value in use.arguments)
        if use.lemma == plan.hypothesis:
            # the hypothesis takes the smaller order first; the claim, its variables in order
            values = (*values[1 : index + 1], values[0], *values[index + 1 :])
            text = f"{owner}.conclusion[{', '.join(python_source(value) for value in values)}]"
            if points is not None:
                points.append(values)
        else:
            name = names.get(use.lemma, use.lemma)
            alone = not lemma.binders or (
                len(found[name]) == 1 and _fits_alone(lemma, use, case)
            )
            text = name if alone else f"{name}[{', '.join(map(python_source, values))}]"
        cited.append((text, use))
    return cited


def _instance(lemma: Any, arguments: tuple[Any, ...]) -> Any:
    """A lemma's equation at the values of its binders."""
    values = {var.name: value for (var, _), value in zip(lemma.binders, arguments, strict=True)}
    return substitute(lemma.equation, values)


def _fits_alone(lemma: Any, use: Any, case: Any) -> bool:
    """Whether the case's claim fits the lemma at one point only, and that is the use's.

    Each application of a family in the lemma's equation is matched against
    each in the claim, solving the offsets of its binders (``x + 2 == a``
    gives ``x = a - 2``). A match that leaves a binder unsolved, or solves
    one two ways, is no match.
    """
    unknowns = [var.name for var, _ in lemma.binders]
    found: set[str] = set()
    for family, pattern in _applications(lemma.equation):
        for other, target in _applications(case.goal):
            if family != other or len(pattern) != len(target):
                continue
            solved = _solve(pattern, target, unknowns)
            if solved is not None:
                found.add(_key(tuple(solved[name] for name in unknowns)))
    return found == {_key(use.arguments)}


def _solve(
    pattern: tuple[Any, ...], target: tuple[Any, ...], unknowns: list[str]
) -> dict[str, Any] | None:
    """The values of ``unknowns`` that make the arguments ``pattern`` the arguments ``target``."""
    values: dict[str, Any] = {}
    for written, wanted in zip(pattern, target, strict=True):
        form = _affine(written)
        if form is None:
            if _key((written,)) != _key((wanted,)):
                return None
            continue
        present = [name for name in unknowns if form.get(name)]
        if not present:
            if _key((written,)) != _key((wanted,)):
                return None
            continue
        if len(present) > 1 or abs(form[present[0]]) != 1:
            return None
        name = present[0]
        rest = _from_affine({key: value for key, value in form.items() if key != name})
        # written = sign * name + rest, so name = sign * (wanted - rest)
        value = Add((wanted, Product((-1, rest))))
        if form[name] < 0:
            value = Product((-1, value))
        value = _tidy(value)
        if name in values and _key((values[name],)) != _key((value,)):
            return None
        values[name] = value
    if set(values) != set(unknowns):
        return None
    return values


def _chain_order(case: Any, uses: tuple[Any, ...], lemmas: Mapping[str, Any]) -> list[Any]:
    """The uses in the order a chain from the claim's left side to its right takes them.

    The first is a use that mentions an application of the claim's left side,
    and each next one mentions an application the one before brought in, as
    a textbook's displayed calculation goes: ``R[a, b]``, the recurrence to
    ``-R[a - 2, b + 2]``, the claim there to ``-D[a - 2, b + 2]``, the PDE to
    ``D[a, b]``. Ties keep the order the search found the uses in.
    """
    atoms = []
    for use in uses:
        lemma = lemmas.get(use.lemma)
        applied = _applications(_instance(lemma, use.arguments)) if lemma is not None else []
        atoms.append({_key((Var(name), *arguments)) for name, arguments in applied})
    goal = case.goal
    start = _applications(goal.left) if isinstance(goal, Comparison) else []
    if not start:
        start = _applications(goal)
    seen = {_key((Var(name), *arguments)) for name, arguments in start}
    latest = set(seen)
    remaining = list(range(len(uses)))
    ordered = []
    while remaining:
        pick = next((i for i in remaining if atoms[i] & latest), None)
        if pick is None:
            pick = next((i for i in remaining if atoms[i] & seen), remaining[0])
        remaining.remove(pick)
        ordered.append(uses[pick])
        fresh = atoms[pick] - seen
        seen |= atoms[pick]
        latest = fresh or latest
    return ordered


def _reason(plan: FamilyPlan, use: Any, text: str, lemma: Any, multiplier: str | None) -> str:
    """Why a link of a case's chain holds: ``by pde, at (a - 2, b)``."""
    if use.lemma == plan.hypothesis:
        reason = f"by the claim at {_point_of_call(text)}"
    else:
        name = text.split("[", 1)[0]
        reason = f"by {name}"
        if lemma is not None and lemma.binders:
            reason += f", at {_point(tuple(_user(plan, value) for value in use.arguments))}"
    if multiplier is not None:
        reason += f", times {multiplier}"
    return reason


def _together(plan: FamilyPlan, cited: list[tuple[str, Any]], lemmas: Mapping[str, Any]) -> str:
    """Why a case holds, said at once: ``from recurrence at (a - 2, b) and pde at (a - 2, b)``."""
    if not cited:
        return "by algebra"
    if len(cited) == 1:
        text, use = cited[0]
        return _reason(plan, use, text, lemmas.get(use.lemma), None)
    words = list(
        dict.fromkeys(
            _reason(plan, use, text, lemmas.get(use.lemma), None)[len("by ") :].replace(
                ", at ", " at "
            )
            for text, use in cited
        )
    )
    if len(words) == 1:
        return f"by {words[0]}"
    return f"from {', '.join(words[:-1])} and {words[-1]}"


def _point_of_call(text: str) -> str:
    """The point of ``name.conclusion[a - 2, b + 2]``: ``(a - 2, b + 2)``, or ``n - 1``."""
    inside = text[text.index("[") + 1 : -1]
    return f"({inside})" if "," in inside else inside


def _case_chain(
    plan: FamilyPlan, case: Any, cited: list[tuple[str, Any]]
) -> list[tuple[str, str]]:
    """A case's outline as ``(term, reason)`` lines: a chain from its claim's left side.

    Each link takes away one cited fact times its multiplier, so it follows
    from that fact by algebra, and the last link ends at the claim's right
    side. sympy writes the terms between, as the search found the
    multipliers with it; where it cannot, the case is one line, the claim
    with every fact it rests on.
    """
    from lanky.deadline import Expired, deadline

    lemmas = {lemma.name: lemma for lemma in case.lemmas}
    goal = case.goal
    claim_text = python_source(_user(plan, goal))
    owner = object()
    try:
        with deadline(CHAIN_SECONDS, owner):
            links = _sympy_chain(plan, case, cited, lemmas)
    except Expired as exc:
        if exc.owner is not owner:
            raise
        links = None
    except Exception:  # noqa: BLE001 - without sympy, or a term it cannot read: one line
        links = None
    if links is None:
        return [(claim_text, _together(plan, cited, lemmas))]
    left = python_source(_user(plan, goal.left))
    lines = []
    for position, (term, reason) in enumerate(links):
        lines.append((f"{left} == {term}" if position == 0 else f"== {term}", reason))
    return lines


def _sympy_chain(
    plan: FamilyPlan, case: Any, cited: list[tuple[str, Any]], lemmas: Mapping[str, Any]
) -> list[tuple[str, str]] | None:
    """The links of a case's chain, each term in the claim's names, with its reason."""
    from lanky import cas as _cas
    from lanky.induction import _Algebra

    if not _cas.is_available():
        return None
    algebra = _Algebra(None, case)
    goal = case.goal
    current = algebra.convert(goal.left, {})
    right = algebra.convert(goal.right, {})
    links: list[tuple[Any, str]] = []
    for text, use in cited:
        lemma = lemmas[use.lemma]
        side = algebra.side(_instance(lemma, use.arguments), {})
        multiplier = algebra.convert(use.multiplier, {})
        current = _tidied(current - multiplier * side)
        shown = None
        if multiplier not in (1, -1):
            shown = python_source(_coefficients_first(_user(plan, use.multiplier)))
        links.append((current, _reason(plan, use, text, lemma, shown)))
    if not links:
        return None
    if _cas.simplify_expr(current - right) != 0:
        # the chain stops short of the claim: say what is left
        links.append((right, "by algebra"))
    out = []
    for position, (term, reason) in enumerate(links):
        if position == len(links) - 1:
            shown_term = _user(plan, goal.right)
        else:
            shown_term = _user(plan, _from_cas(term))
        out.append((python_source(shown_term), reason))
    return out


def _tidied(expr: Any) -> Any:
    """``expr`` with the coefficient of each application gathered and factored."""
    from lanky import cas as _cas

    applications = sorted(_cas.applied_undef_atoms(expr), key=str)
    expanded = _cas.expand_expr(expr)
    if not applications:
        return _cas.factor_expr(expanded)
    return _cas.collect_expr(expanded, applications, func=_cas.factor_expr)


def _from_cas(expr: Any) -> Any:
    """A CAS expression as a lanky term, a family's application as one in brackets."""
    from lanky import cas as _cas

    applications = sorted(_cas.applied_undef_atoms(expr), key=str)
    marks = {
        application: _cas.make_symbol(f"_lanky_application_{index}")
        for index, application in enumerate(applications)
    }
    variables = {
        mark.name: Subscript(
            Var(application.func.__name__),
            tuple(_tidy(_from_cas(argument)) for argument in application.args),
        )
        for application, mark in marks.items()
    }
    return _coefficients_first(_tidy(_cas.from_sympy(expr.xreplace(marks), variables)))


class _CoefficientsFirstRewriter(TermRewriter):
    """Order product factors as numbers, then general factors, then family applications."""

    def visit_Forall(self, node: Forall) -> Forall:
        return node

    def visit_Exists(self, node: Exists) -> Exists:
        return node

    def visit_Sum(self, node: Sum) -> Sum:
        return node

    def visit_Product(self, node: Any) -> Any:
        rebuilt = self.generic_visit(node)

        def rank(child: Any) -> int:
            if isinstance(child, numbers.Number):
                return 0
            return 2 if _spine(child) is not None else 1

        ordered = tuple(sorted(rebuilt.children, key=rank))
        if any(a is not b for a, b in zip(ordered, rebuilt.children, strict=True)):
            return type(rebuilt)(ordered)
        return rebuilt


_COEFFICIENTS_FIRST = _CoefficientsFirstRewriter()


def _coefficients_first(term: Any) -> Any:
    """Order product factors as numbers, then general factors, then family applications."""
    return _COEFFICIENTS_FIRST.visit(term)


def _outline(cases: list[tuple[str, list[tuple[str, str]]]]) -> list[str]:
    """The cases' lines: labels in a column, chains under their first ``==``, reasons aligned."""
    width = max(len(label) for label, _ in cases) + 2
    rows: list[tuple[str, str]] = []
    for label, lines in cases:
        indent = " " * width
        under = 0
        for position, (term, reason) in enumerate(lines):
            if position == 0:
                under = term.find(" == ") + 1 if " == " in term else 0
                rows.append((f"  {label.ljust(width)}{term}", reason))
            else:
                rows.append((f"  {indent}{' ' * under}{term}", reason))
    column = max(len(text) for text, _ in rows) + 2
    return [f"{text.ljust(column)}{reason}".rstrip() for text, reason in rows]


# }}}


# {{{ the sums


def _sum_record(plan: SumPlan, owner: str = "claim") -> dict[str, Any]:
    """The chain of an exchange of sums: the left side, its sums in one order, the right side."""
    goal = plan.goal
    body_term = goal.body if isinstance(goal, Forall) else goal
    left, right = body_term.left, body_term.right
    spread = plan.left
    binders = [spread.binders[index] for index in plan.order]
    renaming = _original_names(spread, binders)
    middle = Sum(
        tuple((Var(renaming.get(var.name, var.name)), domain) for var, domain in binders),
        _renamed(spread.body, renaming),
        None,
    )
    head: list[str] = []
    indent = ""
    if isinstance(goal, Forall):
        variables = [var.name for var, _ in goal.binders]
        point = variables[0] if len(variables) == 1 else f"({', '.join(variables)})"
        head = [f"the claim at {point}, for every {_binders_words(goal)}"]
        indent = "  "
    first = python_source(left)
    if structurally_equal(middle, left):
        why = "the products distributed into the sums, which are in one order already"
        return {
            "how": "by distributing the products into the sums, which are in one order already",
            "steps": [*head, f"{indent}{first} == {python_source(right)}  {why}"],
        }
    order = ", ".join(renaming.get(var.name, var.name) for var, _ in binders)
    chain = [first, f"== {python_source(middle)}", f"== {python_source(right)}"]
    asserted = ["assert (", *(f"    {line}" for line in chain), ")"]
    if isinstance(goal, Forall):
        signature = ", ".join(var.name for var, _ in goal.binders)
        body = [
            f"for {signature} in {owner}.conclusion.domain:",
            *(f"    {line}" for line in asserted),
            "    yield by()",
        ]
    else:
        body = [*asserted, "return by()"]
    steps = [
        f"{indent}{first} == {python_source(middle)}",
        f"{indent}{' ' * (len(first) + 1)}== {python_source(right)}",
    ]
    reasons = [f"the sums in the order {order}", "the products distributed into the sums"]
    column = max(len(line) for line in steps) + 2
    return {
        "how": "by putting the sums in one order",
        "body": body,
        "steps": [
            *head,
            *(f"{line.ljust(column)}{reason}" for line, reason in zip(steps, reasons, strict=True)),
        ],
    }


def _original_names(spread: Any, binders: list[tuple[Var, Any]]) -> dict[str, str]:
    """The names the user gave the sums' binders, where :func:`lanky.sums.spread` made fresh ones.

    ``spread`` names a binder ``i_1`` for an ``i``; the ``i`` is given back
    unless two binders would share it or the summand already uses it.
    """
    taken = _names(spread.body) - {var.name for var, _ in binders}
    stems = {var.name: re.sub(r"_\d+$", "", var.name) for var, _ in binders}
    if len(set(stems.values())) != len(stems) or set(stems.values()) & taken:
        return {}
    return stems


def _renamed(term: Any, renaming: Mapping[str, str]) -> Any:
    return substitute(term, {old: Var(new) for old, new in renaming.items()})


def _names(term: Any) -> set[str]:
    """Every variable ``term`` mentions."""
    from lanky.sums import mentioned

    return mentioned(term)


# }}}


