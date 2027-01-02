"""Family-induction and linear-combination Lean tactic builders."""

from __future__ import annotations

import time
from dataclasses import replace
from typing import Any

from lanky._term_ops import applications as _applications
from lanky.backends.lean.printer import (
    LeanStatement,
    UnsupportedTerm,
    _fresh,
    _goal_intro,
    combination_norm,
    dialect,
    is_natural,
    lean_identifier,
    number_type,
    render_term,
)
from lanky.backends.lean.printer import is_plain_number as _is_number
from lanky.deadline import Expired, deadline
from lanky.induction import (
    Case,
    Finder,
    Lemma,
    Use,
    domain_conditions,
    find_certificate,
    lemma_of,
    positive_guard_splits,
    substitute,
    substitute_domain,
)
from lanky.outline import FamilyPlan, Script
from lanky.prelude import FinType, FnType, Nat, Refined
from lanky.terms import (
    Add,
    Comparison,
    Forall,
    Quotient,
    Term,
    Var,
    conjuncts,
    free_variables,
    init_args,
)

_GUARD_DISCHARGER = "(by omega)"
_MAX_STEP = 4


def _family_names(statement: LeanStatement) -> frozenset[str]:
    """The statement's binders that are families, whose applications a certificate combines."""
    names = set()
    for name, sort in statement.types.items():
        while isinstance(sort, Refined):
            sort = sort.base
        if isinstance(sort, FnType):
            names.add(name)
    return frozenset(names)


def _offset(argument: Any) -> tuple[str, int] | None:
    """``("a", 2)`` for the argument ``a + 2``, ``("a", 0)`` for ``a``, and ``None`` otherwise."""
    if isinstance(argument, Var):
        return argument.name, 0
    if isinstance(argument, Add):
        names = [child for child in argument.children if isinstance(child, Var)]
        constants = [
            child
            for child in argument.children
            if isinstance(child, int) and not isinstance(child, bool)
        ]
        if len(names) == 1 and len(names) + len(constants) == len(argument.children):
            return names[0].name, sum(constants)
    return None


def _steps(target: Var, goal: Forall, lemmas: list[Lemma]) -> list[int]:
    positions = {
        (name, index)
        for name, arguments in _applications(goal.body)
        for index, argument in enumerate(arguments)
        if target.name in free_variables(argument)
    }
    steps = {1}
    for lemma in lemmas:
        offsets: dict[str, list[int]] = {}
        for name, arguments in _applications(lemma.equation):
            for index, argument in enumerate(arguments):
                found = _offset(argument)
                if (name, index) in positions and found is not None:
                    offsets.setdefault(found[0], []).append(found[1])
        for values in offsets.values():
            spread = max(values) - min(values)
            if 0 < spread <= _MAX_STEP:
                steps.add(spread)
    start = _lowest_order(target, goal.guard)
    if start:
        steps |= {step + start for step in steps if step + start <= _MAX_STEP}
    return sorted(steps)


def _lowest_order(target: Var, guard: Any) -> int:
    lowest = 0
    for condition in conjuncts(guard):
        if not isinstance(condition, Comparison):
            continue
        left, operator, right = condition.left, condition.operator, condition.right
        if isinstance(right, Var) and right.name == target.name:
            left, right = right, left
            operator = {"<=": ">=", "<": ">", ">=": "<=", ">": "<"}.get(operator, operator)
        if not (isinstance(left, Var) and left.name == target.name):
            continue
        if not isinstance(right, int) or isinstance(right, bool):
            continue
        if operator == ">=":
            lowest = max(lowest, right)
        elif operator == ">":
            lowest = max(lowest, right + 1)
    return lowest


def _guard_excludes(guard: Any, target: Var, value: int) -> bool:
    from lanky.terms import evaluate

    for condition in conjuncts(guard):
        instance = substitute(condition, {target.name: value})
        if free_variables(instance):
            continue
        try:
            if evaluate(instance, {}) is False:
                return True
        except Exception:  # noqa: BLE001
            continue
    return False


def _divides(term: Any, names: set[str]) -> bool:
    if isinstance(term, Quotient) and free_variables(term.denominator) & names:
        return True
    if isinstance(term, tuple):
        return any(_divides(item, names) for item in term)
    if isinstance(term, Term):
        return any(_divides(child, names) for child in init_args(term))
    return False


def _bounds_of(domain: Any) -> tuple[Any, Any] | None:
    while isinstance(domain, Refined):
        domain = domain.base
    if isinstance(domain, FinType):
        return 0, domain.bound - 1
    return (0, None) if is_natural(domain) else None


def induction_over_families(statement: LeanStatement) -> bool:
    """Whether :func:`family_induction_scripts` searches for ``statement``'s steps."""
    return _family_plan(statement) is not None


def _family_plan(statement: LeanStatement) -> tuple[_FamilyGoal, list[Var]] | None:
    if not statement.mathlib:
        return None
    goal = statement.goal_term
    if not isinstance(goal, Forall) or not (
        isinstance(goal.body, Comparison) and goal.body.operator == "=="
    ):
        return None
    families = _family_names(statement)
    if not families or ({var.name for var, _ in goal.binders} & set(statement.types)):
        return None
    terms = statement.hypothesis_terms or (None,) * len(statement.hypotheses)
    lemmas = [
        lemma
        for (name, _), term in zip(statement.hypotheses, terms, strict=False)
        if term is not None
        for lemma in (lemma_of(name, term),)
        if lemma is not None
    ]
    if not lemmas:
        return None
    with dialect(statement.mathlib):
        names, variables, _, naturals, introduced = _goal_intro(statement)
    shared = _FamilyGoal(goal, families, lemmas, names, variables, naturals, introduced)
    orders = [
        target
        for target in variables
        if target.name in naturals and _introduced_as_natural(shared, target)
    ]
    return (shared, orders) if orders else None


def _introduced_as_natural(shared: _FamilyGoal, target: Var) -> bool:
    position = shared.names.index(shared.introduced[target.name])
    return shared.names[position + 1 : position + 2] == [shared.naturals[target.name]]


def family_induction_scripts(
    statement: LeanStatement, finder: Finder | None = None, until: float | None = None
) -> list[str]:
    """Strong induction on an order with each case closed by ``linear_combination`` certificates."""
    plan = _family_plan(statement)
    if plan is None:
        return []
    shared, orders = plan
    scripts: list[str] = []
    for target in orders:
        for step in _steps(target, shared.goal, shared.lemmas):
            left = None if until is None else until - time.monotonic()
            if left is not None and left <= 0:
                return scripts
            owner = object()
            try:
                with deadline(left, owner):
                    script = _family_induction(
                        statement, shared, target, step, finder or find_certificate
                    )
            except Expired as exc:
                if exc.owner is not owner:
                    raise
                return scripts
            if script is not None:
                scripts.append(script)
    return scripts


class _FamilyGoal:
    """What every case of one family induction shares, read off the statement once."""

    def __init__(
        self,
        goal: Forall,
        families: frozenset[str],
        lemmas: list[Lemma],
        names: list[str],
        variables: list[Var],
        naturals: dict[str, str],
        introduced: dict[str, str],
    ) -> None:
        self.goal = goal
        self.families = families
        self.lemmas = lemmas
        self.names = names
        self.variables = variables
        self.naturals = naturals
        self.introduced = introduced
        # a variable introduced under another name than its own is written so
        self.renaming = {
            var.name: Var(introduced[var.name])
            for var in variables
            if introduced[var.name] != lean_identifier(var.name)
        }


def _family_induction(
    statement: LeanStatement, shared: _FamilyGoal, target: Var, step: int, finder: Finder
) -> str | None:
    """The script for an induction on ``target`` with this step; ``None`` if a case has none."""
    goal, renaming = shared.goal, shared.renaming
    order = shared.introduced[target.name]
    # the order as the cases name it: the name it is introduced under (see _goal_intro)
    name = renaming.get(target.name, target).name
    position = shared.names.index(order)
    natural_guard = shared.naturals[target.name]
    if shared.names[position + 1] != natural_guard:
        return None
    # Only the order and the guard that makes it a natural are introduced to
    # be traded for a Nat; the rest of the goal stays as the statement binds it,
    # so the induction hypothesis takes the order's other guards, the later
    # variables and the goal's guards in the order they are printed. The
    # earlier variables are reverted before the induction, so the hypothesis
    # holds at any values of them too, and come first.
    earlier = shared.names[:position]
    later = shared.names[position + 2 :]
    used = set(shared.names) | {binder for binder, _ in statement.binders}
    used |= {hypothesis for hypothesis, _ in statement.hypotheses}
    induction_name = _fresh("ih", used)
    below = _fresh("hbase", used)
    successor = _fresh("k", used)
    smaller = _fresh("m", used)
    body = substitute(goal.body, renaming)
    domains = {var.name: domain for var, domain in goal.binders}
    index = [var.name for var, _ in goal.binders].index(target.name)

    # the names every case has in scope, and what is known of their values
    types: dict[str, Any] = dict(statement.types)
    bounds: dict[str, tuple[Any, Any]] = {}
    for variable, sort in statement.types.items():
        found = _bounds_of(sort)
        if found is not None:
            bounds[variable] = found
    for var, domain in goal.binders:
        if var.name == target.name:
            continue
        renamed = renaming.get(var.name, var).name
        types[renamed] = substitute_domain(domain, renaming)
        found = _bounds_of(types[renamed])
        if found is not None:
            bounds[renamed] = found
    # the order's own upper bound, a point of Fin[n] being at most n - 1
    _, highest = _bounds_of(substitute_domain(domains[target.name], renaming)) or (0, None)

    def induction_hypothesis(below_this: Any) -> Lemma | None:
        """The induction hypothesis, at every order below ``below_this``.

        Its premises are in the order Lean's hypothesis takes them: the
        smaller order and that it is smaller, then the earlier variables,
        each with its domain's guards, then the order's own guards beyond
        ``0 ≤ m``, then the later variables with theirs, then the goal's
        guards.
        """
        m = Var(smaller)
        values = {**renaming, target.name: m}
        premises: list[tuple[str, Any]] = [
            ("value", smaller),
            ("proof", Comparison(m, "<", below_this)),
        ]
        binders: list[tuple[Var, Any]] = [(m, Nat)]

        def generalized(var: Var, domain: Any) -> None:
            renamed = renaming.get(var.name, var)
            binders.append((renamed, substitute_domain(domain, values)))
            premises.append(("value", renamed.name))
            premises.extend(
                ("proof", substitute(guard, values)) for guard in domain_conditions(var, domain)
            )

        for var, domain in goal.binders[:index]:
            generalized(var, domain)
        own = domain_conditions(target, domains[target.name])[1:]
        premises.extend(("proof", substitute(guard, values)) for guard in own)
        for var, domain in goal.binders[index + 1 :]:
            generalized(var, domain)
        premises.extend(("proof", substitute(guard, values)) for guard in conjuncts(goal.guard))
        if len(premises) - 2 != len(earlier) + len(later):
            return None
        return Lemma(
            induction_name,
            tuple(binders),
            tuple(premises),
            substitute(goal.body, values),
            conditions=(Comparison(0, "<=", m),),
        )

    # the goal's guards, which every case has as hypotheses: a guard of a
    # lemma is shown from them too (lanky.induction.Case.facts)
    guards = [substitute(guard, renaming) for guard in conjuncts(goal.guard)]

    def case(label: str, value: Any, own: dict[str, Any], inductive: bool) -> Case | None:
        """The case where the order is ``value``; ``own`` maps its new name to its bounds."""
        lemmas = list(shared.lemmas)
        if inductive:
            hypothesis = induction_hypothesis(value)
            if hypothesis is None:
                return None
            lemmas.append(hypothesis)
        return Case(
            name=label,
            goal=substitute(body, {name: value}),
            lemmas=tuple(lemmas),
            variables={**types, **dict.fromkeys(own, Nat)},
            bounds={**bounds, **own},
            families=shared.families,
            step=step,
            order=name,
            facts=tuple(substitute(guard, {name: value}) for guard in guards),
        )

    printing = {**types, name: Nat, successor: Nat}
    # the ring the equation is in, which a multiplier is ascribed: the wider side's
    ring = number_type(Add((body.left, body.right)), printing, mathlib=True)

    # the uses of the last certificate a case was closed with
    certificate: list[Use] = []
    # each case closed, with its certificate, by its name: for lanky check --proofs
    cases_closed: dict[str, tuple[Case, tuple[Use, ...]]] = {}

    def closing(this: Case | None) -> str | None:
        """The ``linear_combination`` that checks the certificate the finder gives for a case."""
        if this is None:
            return None
        try:
            uses = finder(this)
        except Exception:  # noqa: BLE001 - a hook that fails finds nothing
            return None
        if not uses:
            return None
        certificate[:] = uses
        try:
            text = _combination(statement, tuple(uses), this.lemmas, printing, ring)
        except UnsupportedTerm:
            return None
        if text is not None:
            cases_closed[this.name] = (this, tuple(uses))
        return text

    base_case = case("base", Var(name), {name: (0, step - 1)}, inductive=False)
    assert base_case is not None
    base = closing(base_case)
    split_sum = None
    if base is not None:
        base_lines = [base]
    else:
        base_lines = []
        indices = {renaming.get(var.name, var).name for var, _ in goal.binders}
        for total, variables in positive_guard_splits(base_case, indices):
            zeros = dict.fromkeys(variables, 0)
            zero = closing(
                replace(
                    base_case,
                    name="zero",
                    goal=substitute(base_case.goal, zeros),
                    bounds={**base_case.bounds, **dict.fromkeys(variables, (0, 0))},
                    facts=tuple(substitute(fact, zeros) for fact in base_case.facts),
                )
            )
            if zero is None:
                continue
            positive = closing(
                replace(
                    base_case, name="positive", facts=(*base_case.facts, Comparison(total, ">=", 1))
                )
            )
            if positive is None:
                continue
            split_sum = total
            printed = render_term(total, printing, True, statement.shadowed)
            boundary = _fresh("hzero", used)
            base_lines = [f"by_cases {boundary} : ({printed} : {statement.qualified('Int')}) = 0"]
            zero_lines = []
            for variable in variables:
                at = lean_identifier(variable)
                equal = _fresh("hvalue", used)
                zero_lines += [f"have {equal} : {at} = 0 := by omega", f"subst {at}"]
            zero_lines.append(zero)
            base_lines += [f"· {zero_lines[0]}", *(f"  {line}" for line in zero_lines[1:])]
            base_lines.append(f"· {positive}")
            break
    if not base_lines:
        base_lines = [f"interval_cases {order}"]
        for value in range(step):
            if _guard_excludes(goal.guard, target, value):
                # the goal's guard is false here, and among the hypotheses
                base_lines.append("· omega")
                continue
            closed = closing(case(str(value), value, {}, inductive=True))
            if closed is None:
                return None
            base_lines.append(f"· {closed}")
    highest_successor = None if highest is None else highest - step
    successive = closing(
        case("step", Var(successor) + step, {successor: (0, highest_successor)}, inductive=True)
    )
    if successive is None:
        return None
    # The orders the step reaches are naturals cast into the ring, k + 1 to k +
    # step, which the goal or the certificate may divide by; field_simp's own
    # discharger shows only ↑k + 1 is not zero, so the step says so of each.
    nonzero = []
    divides = _divides(body, {name}) or any(
        _divides(use.multiplier, {successor}) for use in certificate
    )
    if ring in ("ℝ", "ℂ") and divides:
        for offset in range(1, step + 1):
            fact = _fresh("hnz", used)
            nonzero.append(
                f"    try have {fact} : (({successor} : {ring}) + {offset}) ≠ 0 := "
                "by first | (norm_cast <;> omega) | norm_cast | positivity"
            )
    lines = [
        f"intro {' '.join([*earlier, order, natural_guard])}",
        f"obtain ⟨{order}, rfl⟩ := {statement.qualified('Int.eq_ofNat_of_zero_le')} "
        f"{natural_guard}",
        f"clear {natural_guard}",
    ]
    if earlier:
        lines.append(f"revert {' '.join(earlier)}")
    lines += [
        f"induction {order} using {statement.qualified('Nat.strong_induction_on')} with",
        f"| _ {order} {induction_name} =>",
    ]
    if earlier or later:
        lines.append(f"  intro {' '.join([*earlier, *later])}")
    lines += [
        f"  by_cases {below} : {order} < {step}",
        f"  · {base_lines[0]}",
        *(f"    {line}" for line in base_lines[1:]),
        f"  · obtain ⟨{successor}, rfl⟩ : ∃ {successor} : {statement.qualified('Nat')}, "
        f"{order} = {successor} + {step} := ⟨{order} - {step}, by omega⟩",
        *nonzero,
        f"    {successive}",
    ]
    # what was found, in the claim's terms, for lanky check --proofs (see lanky.outline)
    if base is not None:
        found_base = ((None, *cases_closed["base"]),)
    elif split_sum is not None:
        found_base = ((None, *cases_closed["zero"]), (None, *cases_closed["positive"]))
    else:
        found_base = tuple(
            (value, *cases_closed[str(value)])
            for value in range(step)
            if str(value) in cases_closed
        )
    plan = FamilyPlan(
        goal=goal,
        target=target,
        order=name,
        step=step,
        lowest=_lowest_order(target, goal.guard),
        successor=successor,
        hypothesis=induction_name,
        renaming=dict(renaming),
        base=found_base,
        inductive=cases_closed["step"],
        split_sum=split_sum,
    )
    return Script("\n".join(lines), f"by induction on {target.name}", plan)


def _combination(
    statement: LeanStatement,
    uses: tuple[Use, ...],
    lemmas: tuple[Lemma, ...],
    types: dict[str, Any],
    ring: str,
) -> str | None:
    """The ``linear_combination`` that checks a certificate; ``None`` if it names no lemma here.

    Each use is its lemma applied to its values, with every guard discharged
    by :data:`_GUARD_DISCHARGER`, and multiplied by its multiplier, which is
    ascribed the ring the goal is in so that Lean elaborates it there.
    """
    by_name = {lemma.name: lemma for lemma in lemmas}
    parts: list[str] = []
    # a use taken once is written first, so the combination does not open with a sign
    for use in sorted(uses, key=lambda use: not _is_number(use.multiplier, 1)):
        lemma = by_name.get(use.lemma)
        if lemma is None or len(use.arguments) != len(lemma.binders):
            return None
        values = dict(zip((var.name for var, _ in lemma.binders), use.arguments, strict=True))
        arguments = [
            render_term(values[item], types, True, statement.shadowed, atomic=True)
            if kind == "value"
            else _GUARD_DISCHARGER
            for kind, item in lemma.premises
        ]
        proof = " ".join([lemma.name, *arguments])
        multiplier = use.multiplier
        if _is_number(multiplier, 1):
            term = proof
        elif _is_number(multiplier, -1) and parts:
            parts.append(f"- {proof}")
            continue
        else:
            factor = render_term(multiplier, types, True, statement.shadowed)
            term = f"({factor} : {ring}) * ({proof})"
        parts.append(f"+ {term}" if parts else term)
    if not parts:
        return None
    return f"linear_combination (norm := {combination_norm(statement)}) {' '.join(parts)}"


