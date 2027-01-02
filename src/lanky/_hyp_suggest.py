"""Missing-hypothesis / guard synthesizer for :mod:`lanky.explain`.

Analyzes open or refuted obligations and synthesizes concrete, copy-pasteable
Python fix suggestions for common bound and domain gaps (unbounded indices,
missing positivity, nonzero divisors, missing upper bounds, range ordering,
and real domain guards).
"""

from __future__ import annotations

import itertools
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

from lanky._hyp_facts import (  # noqa: F401
    HypothesisSuggestion,
    _difference_pair,
    _emit_nonzero_for_positive_square,
    _emit_positivity,
    _emit_range_ordering,
    _emit_unbounded_index_family,
    _emit_unbounded_scalar_index,
    _emit_upper_bound,
    _even_power_base,
    _format_sort,
    _goal_comparison_texts,
    _int_literal,
    _is_scalar_order_operand,
    _is_zero_lit,
    _KnownFacts,
    _mentions_minus_one,
    _negated,
    _NodeCollector,
    _normalize_python_sort,
    _replace_fn_entries,
    _var_plus_const,
    _walk_nodes,
)
from lanky._term_ops import (
    application_spine_or_empty as _application_spine,
)
from lanky._term_ops import (
    unrefined as _unrefined,
)
from lanky.ledger import Fact, Status
from lanky.prelude import FinType, FnType, Sort
from lanky.terms import (
    Comparison,
    Elementary,
    FloorDiv,
    Forall,
    LogicalAnd,
    Quotient,
    Remainder,
    Term,
    Var,
    conjuncts,
    free_variables,
    render,
    structurally_equal,
)

__all__ = [
    "HypothesisSuggestion",
    "checked_repair",
    "suggest_missing_hypotheses",
]




# {{{ sort formatting helpers






# }}}


# {{{ missing-hypothesis / guard synthesizer


def suggest_missing_hypotheses(
    fact_or_term: Any,
    *,
    types: Mapping[str, Any] | None = None,
    counterexample: Mapping[str, Any] | None = None,
    provenance: Mapping[str, Any] | None = None,
) -> list[HypothesisSuggestion]:
    """Analyze an open or refuted obligation and synthesize copy-pasteable Python fix suggestions.

    Handles common bound and domain gaps:

    - **Unbounded index**: ``(0 <= idx[i]) & (idx[i] < m)`` or ``arr[idx[i]]`` when
      ``idx: Fn[Fin[n], Int]`` (or scalar ``i: Int``) is unbounded -> narrow to
      ``Fin[m]`` or add ``(0 <= idx[i]) & (idx[i] < m)``.
    - **Missing positivity**: ``n - 1 >= 0``, ``n > 0``, ``m >= 1``, ``arr[0]``
      on ``Fn[Fin[n], ...]`` -> add ``n > 0`` / ``n >= 1``.
    - **Missing nonzero divisor**: ``x // d``, ``x % d``, ``x / d`` without
      ``d != 0`` -> add a hypothesis parameter ``h_d_nonzero: d != 0`` to
      ``@claim`` (or a ``@condition`` block, or refine ``d: Int & (d != 0)``).
    - **Missing upper bound**: ``i < n``, ``i + k < n``, or ``arr[i]`` on
      ``Fn[Fin[n], ...]`` where ``i: Nat`` is not bounded by ``n``.
    - **Range ordering**: ``a <= b`` / ``b - a >= 0`` / ``Fin[b - a]`` without
      an ordering hypothesis.
    - **Real domain guards**: ``log(x)`` without ``x > 0``, ``sqrt(x)`` without
      ``x >= 0``.
    """
    term: Any = fact_or_term
    prov: Mapping[str, Any] = provenance or {}
    ce: Mapping[str, Any] | None = counterexample
    scope: dict[str, Any] = dict(types or {})

    if isinstance(fact_or_term, Fact):
        term = fact_or_term.term
        prov = provenance if provenance is not None else fact_or_term.provenance
        if ce is None and isinstance(prov, Mapping):
            raw_ce = prov.get("counterexample")
            if isinstance(raw_ce, Mapping):
                ce = raw_ce
    elif hasattr(fact_or_term, "term") and hasattr(fact_or_term, "variables"):
        term = fact_or_term.term
        for vname, vsort in fact_or_term.variables:
            scope.setdefault(vname, vsort)

    if isinstance(term, Forall):
        for var, domain in term.binders:
            scope.setdefault(var.name, domain)
        guard_terms = list(conjuncts(term.guard)) if term.guard is not None else []
        goal = term.body
    else:
        guard_terms = []
        goal = term

    suggestions: list[HypothesisSuggestion] = []
    seen_keys: set[tuple[str, str]] = set()

    def add(item: HypothesisSuggestion) -> None:
        key = (item.kind, item.expression)
        if key not in seen_keys:
            seen_keys.add(key)
            suggestions.append(item)

    # 1. Written-proof fixes recorded by proofs/report.py
    if isinstance(prov, Mapping):
        proof_info = prov.get("proof")
        if isinstance(proof_info, Mapping):
            for failure in proof_info.get("failures") or ():
                if isinstance(failure, Mapping) and failure.get("fix"):
                    fix_text = str(failure["fix"])
                    add(
                        HypothesisSuggestion(
                            kind="written_proof_fix",
                            expression=fix_text,
                            message=str(failure.get("headline") or "Written proof step failed"),
                            fix=fix_text,
                        )
                    )

        # 1b. @condition suggestions recorded by check_path (_suggest_conditions)
        raw_cond_suggs = prov.get("suggestion")
        if isinstance(raw_cond_suggs, str):
            raw_cond_suggs = [raw_cond_suggs]
        if isinstance(raw_cond_suggs, list | tuple):
            for entry in raw_cond_suggs:
                text = str(entry).strip()
                if not text:
                    continue
                add(
                    HypothesisSuggestion(
                        kind="condition",
                        expression=text,
                        message="Matching @condition in this file excludes every failing draw",
                        fix=text,
                    )
                )

    if goal is None or isinstance(goal, bool):
        return suggestions

    # Collect local scopes inside quantified goals (e.g. `for i in Fin[n]`).
    goal_scope = dict(scope)
    goal_guards = list(guard_terms)
    inner_goal = goal
    while isinstance(inner_goal, Forall):
        for var, dom in inner_goal.binders:
            goal_scope[var.name] = dom
        if inner_goal.guard is not None:
            goal_guards.extend(conjuncts(inner_goal.guard))
        inner_goal = inner_goal.body

    known_in_goal = _KnownFacts(goal_scope, goal_guards)

    # 2. Division / modulo by possible zero (`d != 0`).
    _suggest_nonzero_divisors(term, goal_scope, known_in_goal, add)

    # 3. Family accesses against Fn[Fin[m], ...] (unbounded index / upper bound / positivity).
    _suggest_family_access_bounds(goal, goal_scope, known_in_goal, add)

    # 4. Goal comparisons (unbounded index checks, positivity, upper bounds, range ordering).
    # Suppress tautological suggestions that merely echo a goal conjunct as a hypothesis
    # without offering a genuine type narrowing (e.g. `h_pos: x*x > 0` for `-> x*x > 0`).
    goal_texts = _goal_comparison_texts(inner_goal)

    def add_from_goal(item: HypothesisSuggestion) -> None:
        if item.expression in goal_texts and "Narrow " not in item.fix:
            return
        add(item)

    _suggest_from_comparisons(inner_goal, goal_scope, known_in_goal, ce, add_from_goal)

    # 5. Range ordering from Fin[b - a] domains in term.
    _suggest_fin_difference_ordering(term, goal_scope, known_in_goal, add)

    # 6. Real domain guards for log / sqrt.
    _suggest_domain_guards(term, goal_scope, known_in_goal, add)

    return suggestions


# {{{ a repair that was seen to help

#: How many missing hypotheses are tried, alone and then two at a time.
_TRIED = 4


def checked_repair(fact: Fact, claim: Any, conditions: Sequence[Any] = ()) -> str:
    """One sentence with a hypothesis or a condition that mends ``fact``; empty for none.

    Each candidate is tried before it is named. A false claim has to hold at every point drawn
    with it; an open one has to be decided with it, or to have a value at every point drawn.
    """
    refuted = fact.status is Status.REFUTED and fact.decided_by == "property-test"
    open_ = fact.status is Status.TESTED and fact.provenance.get("undecided")
    if not (refuted or open_) or not isinstance(fact.term, Forall):
        return ""
    try:
        if refuted:
            named = _mending_condition(claim, conditions)
            if named:
                return named
        for props in _candidates(fact):
            said = _mends(fact, props, refuted)
            if said:
                return f"Add {' and '.join(map(render, props))}: {said}."
    except Exception:  # noqa: BLE001 - a repair that cannot be tried is not named
        return ""
    return ""


def _candidates(fact: Fact) -> Iterator[tuple[Any, ...]]:
    """The hypotheses worth trying, as terms: each alone, then each two together."""
    from lanky.terms import BUILTIN_OVERRIDES, Scope, _compiled

    names = [var.name for var, _ in fact.term.binders]
    goals = list(conjuncts(fact.term.body))
    found: list[Any] = []
    for entry in suggest_missing_hypotheses(fact):
        if entry.kind in ("written_proof_fix", "condition"):
            continue
        texts = [entry.expression]
        if entry.kind == "nonzero_divisor":
            texts.append(entry.expression.removesuffix("!= 0") + "> 0")
        for text in texts:
            try:
                scope = Scope({**BUILTIN_OVERRIDES, **{name: Var(name) for name in names}})
                prop = eval(_compiled(text), scope, None)
            except Exception:  # noqa: BLE001 - a text for the reader, and no hypothesis
                continue
            if (
                isinstance(prop, Term)
                and free_variables(prop) <= set(names)
                # the claim itself, as its own hypothesis, mends every claim
                and not any(structurally_equal(prop, goal) for goal in goals)
                and render(prop) not in map(render, found)
            ):
                found.append(prop)
    # x > 0 and y > 0 before x*y > 0
    found.sort(key=lambda prop: sorted(map(names.index, free_variables(prop))))
    found.sort(key=lambda prop: len(free_variables(prop)))
    found = found[:_TRIED]
    for count in (1, 2):
        yield from itertools.combinations(found, count)


def _mends(fact: Fact, props: Sequence[Any], refuted: bool) -> str:
    """What was seen with ``props`` assumed as well; empty where they do not help."""
    from dataclasses import replace

    from lanky.oracles.polynomials import PolynomialOracle
    from lanky.testing import check

    variables = [(var.name, sort) for var, sort in fact.term.binders]
    hypotheses = [*conjuncts(fact.term.guard), *props]
    if not refuted:
        guard = hypotheses[0] if len(hypotheses) == 1 else LogicalAnd(tuple(hypotheses))
        assumed = replace(fact, term=Forall(fact.term.binders, fact.term.body, guard))
        oracle = PolynomialOracle()
        decided = oracle.establish(assumed) if oracle.can_establish(assumed) else None
        if decided is not None and decided.status is Status.DECIDED:
            return "then exact algebra decides it"
    report = check(variables, hypotheses, fact.term.body)
    if not _solid(report) or (not refuted and report.undecided):
        return ""
    if refuted:
        return f"then it is true at all {report.valid} points tried here"
    if not _has_no_value_somewhere(fact):
        return ""
    them = "it" if len(props) == 1 else "them"
    return f"without {them}, the claim has no value at some points"


def _has_no_value_somewhere(fact: Fact) -> bool:
    """Whether a point drawn has no value, such as ``1 / 0``: a draw can be open otherwise."""
    from lanky.terms import UndefinedValue, evaluate, exact_reading
    from lanky.testing import valid_draws

    variables = [(var.name, sort) for var, sort in fact.term.binders]
    with exact_reading():
        for context in valid_draws(variables, conjuncts(fact.term.guard)):
            try:
                evaluate(fact.term.body, context)
            except (ZeroDivisionError, UndefinedValue):
                return True
            except Exception:  # noqa: BLE001 - open for another reason
                continue
    return False


def _solid(report: Any) -> bool:
    """Whether a run held at enough points that reached the claim to say so."""
    return bool(report.ok and report.valid and not report.reason and report.goal_reached != 0)


def _mending_condition(claim: Any, conditions: Sequence[Any]) -> str:
    """The first condition of the file under which the false claim held at every point drawn."""
    from lanky.conditions import suggested_conditions, with_clause
    from lanky.testing import check

    for found in conditions:
        if not suggested_conditions(claim, [found]):
            continue
        variables, hypotheses, goal = dict(claim.variables), [], claim.goal
        hypotheses += [prop for _, prop in claim.hypotheses]
        while isinstance(goal, Forall):
            variables |= {var.name: domain for var, domain in goal.binders}
            hypotheses += conjuncts(goal.guard)
            goal = goal.body
        variables |= dict(found.variables)
        hypotheses += [prop for _, prop in found.hypotheses]
        report = check(list(variables.items()), hypotheses, goal)
        if _solid(report):
            return (
                f"Put it under with {with_clause(found)}: "
                f"then it is true at all {report.valid} points tried here."
            )
    return ""


# }}}








def _suggest_nonzero_divisors(
    term: Any,
    scope: Mapping[str, Any],
    known: _KnownFacts,
    add: Any,
) -> None:
    """Suggest ``d != 0`` guards for divisions/remainders whose divisor may be zero."""
    for node in _walk_nodes(term):
        if not isinstance(node, FloorDiv | Remainder | Quotient):
            continue
        denom = node.denominator
        if known.is_nonzero(denom):
            continue
        d_str = render(denom)
        expr_vars = tuple(sorted(free_variables(denom)))
        refine_hint = ""
        if isinstance(denom, Var) and denom.name in scope:
            sort_str = _format_sort(scope[denom.name])
            refine_hint = f", or refine `{denom.name}: {sort_str} & ({d_str} != 0)`"
        h_name = f"h_{denom.name}_nonzero" if isinstance(denom, Var) else "h_nonzero"
        add(
            HypothesisSuggestion(
                kind="nonzero_divisor",
                expression=f"{d_str} != 0",
                message=f"Divisor `{d_str}` may be zero in `{render(node)}`",
                fix=(
                    f"Add hypothesis `{h_name}: {d_str} != 0` to `@claim` "
                    f"(or a `@condition` block){refine_hint}"
                ),
                variables=expr_vars,
            )
        )


def _suggest_family_access_bounds(
    goal: Any,
    scope: Mapping[str, Any],
    known: _KnownFacts,
    add: Any,
) -> None:
    """Suggest narrowing or preconditions when a family is indexed outside its declared ``Fin``."""
    for node in _walk_nodes(goal):
        fam_name, args = _application_spine(node)
        if fam_name is None or fam_name not in scope:
            continue
        fsort = _unrefined(scope[fam_name])
        if not isinstance(fsort, FnType):
            continue
        for arg, idx_domain in zip(args, fsort.indices, strict=False):
            raw_dom = _unrefined(idx_domain)
            if not isinstance(raw_dom, FinType):
                continue
            bound = raw_dom.bound
            bound_str = render(bound)

            # Case A: Indexing by a constant c >= 0 (e.g. a[0] on Fn[Fin[n], ...]) -> need n > c
            c_val = _int_literal(arg)
            if c_val is not None and c_val >= 0:
                if not known.is_lt(arg, bound):
                    if c_val == 0:
                        _emit_positivity(bound, scope, add, context=f"for `{render(node)}`")
                    else:
                        b_vars = tuple(sorted(free_variables(bound)))
                        add(
                            HypothesisSuggestion(
                                kind="positivity",
                                expression=f"{bound_str} > {c_val}",
                                message=(
                                    f"Access `{render(node)}` requires `{bound_str} > {c_val}` "
                                    f"(i.e. `{bound_str} >= {c_val + 1}`)"
                                ),
                                fix=(
                                    f"Add precondition `h_size: {bound_str} > {c_val}` "
                                    f"(or `{bound_str} >= {c_val + 1}`)"
                                ),
                                variables=b_vars,
                            )
                        )
                continue

            # Case B: Indexing by another family `idx[i]` where `idx: Fn[..., Int|Nat]`
            inner_fam, _inner_args = _application_spine(arg)
            if inner_fam is not None and inner_fam in scope:
                if not (known.is_nonneg(arg) and known.is_lt(arg, bound)):
                    _emit_unbounded_index_family(inner_fam, arg, bound, scope, add)
                continue

            # Case C: Indexing by scalar variable `i` or affine `i + k`
            if isinstance(arg, Var) and arg.name in scope:
                var_sort = _unrefined(scope[arg.name])
                if isinstance(var_sort, Sort) and var_sort.name == "Int":
                    if not (known.is_nonneg(arg) and known.is_lt(arg, bound)):
                        _emit_unbounded_scalar_index(arg.name, bound, scope, add)
                elif not known.is_lt(arg, bound):
                    _emit_upper_bound(arg, bound, scope, add, array_name=fam_name)
                continue

            if not known.is_lt(arg, bound):
                _emit_upper_bound(arg, bound, scope, add, array_name=fam_name)


def _collect_comparison_demands(
    goal: Any,
    scope: Mapping[str, Any],
    known: _KnownFacts,
    add: Any,
) -> tuple[dict[str, Any], dict[str, tuple[Any, Any]], list[Comparison]]:
    demanded_nonneg: dict[str, Any] = {}
    demanded_upper: dict[str, tuple[Any, Any]] = {}
    other_comparisons: list[Comparison] = []

    for part in conjuncts(goal):
        if not isinstance(part, Comparison):
            continue
        left, op, right = part.left, part.operator, part.right
        if op == ">":
            left, right, op = right, left, "<"
        elif op == ">=":
            left, right, op = right, left, "<="

        if op == "<=" and _is_zero_lit(left):
            var_name, offset = _var_plus_const(right)
            if var_name is not None and offset < 0:
                if not known.is_le(-offset, Var(var_name)):
                    _emit_positivity(
                        Var(var_name),
                        scope,
                        add,
                        min_value=-offset,
                        context=f"for `{render(part)}`",
                    )
                continue
            diff = _difference_pair(right)
            if (
                diff is not None
                and _is_scalar_order_operand(diff[0])
                and _is_scalar_order_operand(diff[1])
            ):
                if not known.is_le(diff[1], diff[0]):
                    _emit_range_ordering(diff[1], diff[0], strict=False, add=add)
                continue
            demanded_nonneg[render(right)] = right
            continue

        if (op == "<" and _is_zero_lit(left)) or (op == "<=" and _int_literal(left) == 1):
            if op == "<" and _is_zero_lit(left) and (base := _even_power_base(right)) is not None:
                if not known.is_nonzero(base):
                    _emit_nonzero_for_positive_square(base, part, scope, add)
                continue
            if not known.is_positive(right):
                _emit_positivity(right, scope, add, context=f"for `{render(part)}`")
            continue

        if op == "<=" and (k := _int_literal(left)) is not None and k >= 2:
            if not known.is_le(left, right):
                _emit_positivity(right, scope, add, min_value=k, context=f"for `{render(part)}`")
            continue

        if op == "<":
            if not known.is_lt(left, right):
                demanded_upper[render(left)] = (left, right)
            continue

        if op == "<=":
            b_base, b_off = _var_plus_const(right)
            if b_base is not None and b_off == -1:
                bound_expr = Var(b_base)
                if not known.is_lt(left, bound_expr):
                    demanded_upper[render(left)] = (left, bound_expr)
                continue
            other_comparisons.append(Comparison(left, op, right))
            continue

        if op == "!=" and (_is_zero_lit(left) or _is_zero_lit(right)):
            target = right if _is_zero_lit(left) else left
            if not known.is_nonzero(target):
                t_str = render(target)
                add(
                    HypothesisSuggestion(
                        kind="nonzero_divisor",
                        expression=f"{t_str} != 0",
                        message=f"Expression `{t_str}` is not guaranteed nonzero",
                        fix=(
                            f"Add hypothesis `h_nonzero: {t_str} != 0` to `@claim` "
                            "(or a `@condition` block)"
                        ),
                        variables=tuple(sorted(free_variables(target))),
                    )
                )
    return demanded_nonneg, demanded_upper, other_comparisons


def _emit_demanded_bounds(
    demanded_nonneg: Mapping[str, Any],
    demanded_upper: Mapping[str, tuple[Any, Any]],
    other_comparisons: Sequence[Comparison],
    scope: Mapping[str, Any],
    known: _KnownFacts,
    add: Any,
) -> None:
    handled_nonneg: set[str] = set()
    for expr_str, (expr, bound) in demanded_upper.items():
        fam, _ = _application_spine(expr)
        if fam is not None and fam in scope:
            _emit_unbounded_index_family(fam, expr, bound, scope, add)
            handled_nonneg.add(expr_str)
            continue
        if isinstance(expr, Var) and expr.name in scope:
            vsort = _unrefined(scope[expr.name])
            if isinstance(vsort, Sort) and vsort.name == "Int":
                _emit_unbounded_scalar_index(expr.name, bound, scope, add)
                handled_nonneg.add(expr_str)
                continue
            if isinstance(vsort, Sort) and vsort.name == "Nat":
                _emit_upper_bound(expr, bound, scope, add)
                handled_nonneg.add(expr_str)
                continue
        if isinstance(expr, Var) and isinstance(bound, Var):
            _emit_range_ordering(expr, bound, strict=True, add=add)
        else:
            _emit_upper_bound(expr, bound, scope, add)

    for expr_str, expr in demanded_nonneg.items():
        if expr_str in handled_nonneg or known.is_nonneg(expr):
            continue
        fam, _ = _application_spine(expr)
        if fam is not None and fam in scope:
            fsort = _unrefined(scope[fam])
            if isinstance(fsort, FnType) and isinstance(_unrefined(fsort.entries), Sort):
                old_sort = _format_sort(scope[fam])
                new_sort = _replace_fn_entries(fsort, "Nat")
                add(
                    HypothesisSuggestion(
                        kind="unbounded_index",
                        expression=f"0 <= {expr_str}",
                        message=f"Family `{fam}` has signed codomain (`{old_sort}`)",
                        fix=(
                            f"Narrow `{fam}` from `{old_sort}` to `{new_sort}`, "
                            f"or add precondition `0 <= {expr_str}`"
                        ),
                        variables=(fam,),
                    )
                )
                continue
        if isinstance(expr, Var) and expr.name in scope:
            vsort = _unrefined(scope[expr.name])
            if isinstance(vsort, Sort) and vsort.name == "Int":
                add(
                    HypothesisSuggestion(
                        kind="positivity",
                        expression=f"{expr.name} >= 0",
                        message=f"Parameter `{expr.name}` has sort `Int` (may be negative)",
                        fix=(
                            f"Narrow `{expr.name}` from `Int` to `Nat`, "
                            f"or add precondition `h_{expr.name}: {expr.name} >= 0`"
                        ),
                        variables=(expr.name,),
                    )
                )

    for comp in other_comparisons:
        if not known.is_le(comp.left, comp.right):
            if _is_scalar_order_operand(comp.left) and _is_scalar_order_operand(comp.right):
                _emit_range_ordering(comp.left, comp.right, strict=False, add=add)


def _suggest_from_comparisons(
    goal: Any,
    scope: Mapping[str, Any],
    known: _KnownFacts,
    counterexample: Mapping[str, Any] | None,
    add: Any,
) -> None:
    """Analyze comparison obligations in ``goal`` to synthesize missing guards."""
    demanded_nonneg, demanded_upper, other_comparisons = _collect_comparison_demands(
        goal, scope, known, add
    )
    _emit_demanded_bounds(demanded_nonneg, demanded_upper, other_comparisons, scope, known, add)
    if counterexample:
        for name, val in counterexample.items():
            if val == 0 and name in scope:
                vsort = _unrefined(scope[name])
                if isinstance(vsort, Sort) and vsort.name == "Nat":
                    if not known.is_positive(Var(name)) and _mentions_minus_one(goal, name):
                        _emit_positivity(
                            Var(name), scope, add, context="counterexample fails at 0"
                        )


def _suggest_fin_difference_ordering(
    term: Any,
    scope: Mapping[str, Any],
    known: _KnownFacts,
    add: Any,
) -> None:
    """Suggest ``a <= b`` when ``Fin[b - a]`` appears without an ordering hypothesis."""
    for node in _walk_nodes(term):
        if isinstance(node, FinType):
            diff = _difference_pair(node.bound)
            if diff is not None:
                hi, lo = diff
                if not known.is_le(lo, hi):
                    _emit_range_ordering(lo, hi, strict=False, add=add)


def _suggest_domain_guards(
    term: Any,
    scope: Mapping[str, Any],
    known: _KnownFacts,
    add: Any,
) -> None:
    """Suggest ``x > 0`` for ``log(x)`` and ``x >= 0`` for ``sqrt(x)`` when unguarded."""
    for node in _walk_nodes(term):
        if not isinstance(node, Elementary):
            continue
        arg = node.argument
        arg_str = render(arg)
        if node.function == "log" and not known.is_positive(arg):
            add(
                HypothesisSuggestion(
                    kind="domain_guard",
                    expression=f"{arg_str} > 0",
                    message=f"`log({arg_str})` requires a positive argument",
                    fix=(
                        f"Add domain hypothesis `h_log: {arg_str} > 0` to `@claim` "
                        f"(or a `@condition` block)"
                    ),
                    variables=tuple(sorted(free_variables(arg))),
                )
            )
        elif node.function == "sqrt" and not known.is_nonneg(arg):
            add(
                HypothesisSuggestion(
                    kind="domain_guard",
                    expression=f"{arg_str} >= 0",
                    message=f"`sqrt({arg_str})` requires a non-negative argument",
                    fix=(
                        f"Add domain hypothesis `h_sqrt: {arg_str} >= 0` to `@claim` "
                        f"(or a `@condition` block)"
                    ),
                    variables=tuple(sorted(free_variables(arg))),
                )
            )


































# }}}
