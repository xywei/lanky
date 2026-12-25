"""Missing-hypothesis / guard synthesizer for :mod:`lanky.explain`.

Analyzes open or refuted obligations and synthesizes concrete, copy-pasteable
Python fix suggestions for common bound and domain gaps (unbounded indices,
missing positivity, nonzero divisors, missing upper bounds, range ordering,
and real domain guards).
"""

from __future__ import annotations

import itertools
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import pymbolic.primitives as prim

from lanky._term_ops import (
    application_spine_or_empty as _application_spine,
)
from lanky._term_ops import (
    negated_product,
)
from lanky._term_ops import (
    unrefined as _unrefined,
)
from lanky.ledger import Fact, Status
from lanky.prelude import FinType, FnType, Refined, Sort, SumType
from lanky.terms import (
    Abs,
    Elementary,
    Exists,
    Forall,
    Sum,
    Var,
    conjuncts,
    free_variables,
    render,
    structurally_equal,
)
from lanky.visitor import TermVisitor

__all__ = [
    "HypothesisSuggestion",
    "checked_repair",
    "suggest_missing_hypotheses",
]


@dataclass(frozen=True)
class HypothesisSuggestion:
    """A concrete, copy-pasteable Python fix suggestion for a missing hypothesis or guard."""

    kind: str
    expression: str
    message: str
    fix: str
    variables: tuple[str, ...] = ()

    @property
    def text(self) -> str:
        """Single-line human-readable summary of the suggestion."""
        return f"{self.message}: {self.fix}" if self.message else self.fix

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-ready dictionary."""
        return {
            "kind": self.kind,
            "expression": self.expression,
            "message": self.message,
            "fix": self.fix,
            "variables": list(self.variables),
        }


# {{{ sort formatting helpers


def _normalize_python_sort(text: str) -> str:
    """Normalize mathematical ``Fin(n)`` notation in sort strings to Python ``Fin[n]`` syntax."""
    out: list[str] = []
    i = 0
    length = len(text)
    while i < length:
        if (
            text.startswith("Fin(", i)
            and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_"))
        ):
            out.append("Fin[")
            i += 4
            depth = 1
            start = i
            while i < length and depth > 0:
                ch = text[i]
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0:
                        break
                i += 1
            inner = _normalize_python_sort(text[start:i])
            out.append(inner)
            if i < length and text[i] == ")":
                out.append("]")
                i += 1
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def _format_sort(sort: Any) -> str:
    """Format a lanky sort using Python annotation syntax (``Fin[n]``, ``Fn[Fin[n], Real]``).

    While :class:`~lanky.prelude.FinType`'s ``__str__`` renders mathematical
    notation ``Fin(n)`` for statements and ledgers, ``lanky explain`` formats
    parameters and copy-pasteable fix suggestions consistently in Python
    annotation syntax (``Fin[n]``).
    """
    if isinstance(sort, Refined):
        props = " & ".join(render(prop) for prop in sort.props)
        base = _format_sort(sort.base)
        return f"{base} & ({props})" if len(sort.props) > 1 else f"{base} & {props}"
    if isinstance(sort, FinType):
        return f"Fin[{render(sort.bound)}]"
    if isinstance(sort, FnType):
        indices, entries = sort._chain(through_refinements=False)
        parts = [_format_sort(idx) for idx in indices]
        parts.append(_format_sort(entries))
        return f"Fn[{', '.join(parts)}]"
    if isinstance(sort, SumType):
        return " + ".join(_format_sort(piece) for piece in sort.pieces)
    if isinstance(sort, Sort):
        return str(sort)
    return _normalize_python_sort(str(sort))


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
    from lanky.terms import BUILTIN_OVERRIDES, Scope, _compiled, structurally_equal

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
                isinstance(prop, prim.ExpressionNode)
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
        guard = hypotheses[0] if len(hypotheses) == 1 else prim.LogicalAnd(tuple(hypotheses))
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


class _KnownFacts:
    """Lightweight syntactic summary of facts already established by types & hypotheses."""

    def __init__(self, scope: Mapping[str, Any], guards: Sequence[Any]) -> None:
        self.scope = dict(scope)
        self.nonzero: set[str] = set()
        self.positive: set[str] = set()
        self.nonneg: set[str] = set()
        self.upper_bounds: set[tuple[str, str]] = set()  # (expr_str, bound_str) for expr < bound
        self.le_pairs: set[tuple[str, str]] = set()  # (a_str, b_str) for a <= b
        self.lt_pairs: set[tuple[str, str]] = set()  # (a_str, b_str) for a < b
        self.lower_min: dict[str, int] = {}  # var -> minimum known integer value
        self.bounded_families: set[tuple[str, str]] = set()  # (family_name, bound_str)
        self.nonneg_families: set[str] = set()

        for name, sort in self.scope.items():
            self._absorb_sort(name, sort)
        for guard in guards:
            self._absorb_prop(guard)

    def _absorb_sort(self, name: str, sort: Any) -> None:
        current = sort
        while isinstance(current, Refined):
            for prop in current.props:
                self._absorb_prop(prop)
            current = current.base
        if isinstance(current, Sort) and current.name == "Nat":
            self.nonneg.add(name)
            self.lower_min[name] = max(self.lower_min.get(name, -10**9), 0)
        elif isinstance(current, FinType):
            bound_str = render(current.bound)
            self.nonneg.add(name)
            self.lower_min[name] = max(self.lower_min.get(name, -10**9), 0)
            self.upper_bounds.add((name, bound_str))
            self.lt_pairs.add((name, bound_str))
            self.le_pairs.add((name, bound_str))
        elif isinstance(current, FnType):
            entries = _unrefined(current.entries)
            if isinstance(entries, FinType):
                self.bounded_families.add((name, render(entries.bound)))

    def _record_lower(self, target: str, minimum: int) -> None:
        self.lower_min[target] = max(self.lower_min.get(target, -10**9), minimum)
        if minimum >= 0:
            self.nonneg.add(target)
        if minimum >= 1:
            self.positive.add(target)
            self.nonzero.add(target)

    def _absorb_prop(self, prop: Any) -> None:
        if isinstance(prop, Forall):
            self._absorb_prop(prop.body)
            return
        if isinstance(prop, prim.LogicalAnd):
            for child in prop.children:
                self._absorb_prop(child)
            return
        if not isinstance(prop, prim.Comparison):
            return
        left, op, right = prop.left, prop.operator, prop.right
        if op == ">":
            left, right, op = right, left, "<"
        elif op == ">=":
            left, right, op = right, left, "<="

        l_str, r_str = render(left), render(right)
        if op == "!=":
            if _is_zero_lit(right):
                self.nonzero.add(l_str)
            elif _is_zero_lit(left):
                self.nonzero.add(r_str)
        elif op == "<":
            self.lt_pairs.add((l_str, r_str))
            self.le_pairs.add((l_str, r_str))
            self.upper_bounds.add((l_str, r_str))
            fam, _ = _application_spine(left)
            if fam is not None:
                self.bounded_families.add((fam, r_str))
            if _is_zero_lit(left):
                self._record_lower(r_str, 1)
            elif _is_zero_lit(right):
                self.nonzero.add(l_str)
            elif (val := _int_literal(left)) is not None:
                self._record_lower(r_str, val + 1)
        elif op == "<=":
            self.le_pairs.add((l_str, r_str))
            if _is_zero_lit(left):
                self._record_lower(r_str, 0)
                fam, _ = _application_spine(right)
                if fam is not None:
                    self.nonneg_families.add(fam)
            elif (val := _int_literal(left)) is not None:
                self._record_lower(r_str, val)
            base, offset = _var_plus_const(right)
            if base is not None and offset == -1:
                self.upper_bounds.add((l_str, base))
                self.lt_pairs.add((l_str, base))
                fam, _ = _application_spine(left)
                if fam is not None:
                    self.bounded_families.add((fam, base))

    def is_nonzero(self, expr: Any) -> bool:
        val = _int_literal(expr)
        if val is not None:
            return val != 0
        if isinstance(expr, float | Fraction) and not isinstance(expr, bool):
            return expr != 0
        text = render(expr)
        if text in self.nonzero or text in self.positive:
            return True
        # n + k with n >= 0 and k > 0 is always positive
        base, offset = _var_plus_const(expr)
        if base is not None and offset > 0 and self.is_nonneg_name(base):
            return True
        return False

    def is_positive(self, expr: Any) -> bool:
        val = _int_literal(expr)
        if val is not None:
            return val > 0
        if isinstance(expr, float | Fraction) and not isinstance(expr, bool):
            return expr > 0
        text = render(expr)
        if text in self.positive or self.lower_min.get(text, -10**9) >= 1:
            return True
        base, offset = _var_plus_const(expr)
        if base is not None and offset > 0 and self.is_nonneg_name(base):
            return True
        return False

    def is_nonneg(self, expr: Any) -> bool:
        val = _int_literal(expr)
        if val is not None:
            return val >= 0
        if isinstance(expr, float | Fraction) and not isinstance(expr, bool):
            return expr >= 0
        text = render(expr)
        if self.is_nonneg_name(text):
            return True
        base, offset = _var_plus_const(expr)
        if base is not None and offset >= 0 and self.is_nonneg_name(base):
            return True
        fam, _ = _application_spine(expr)
        if fam is not None:
            if fam in self.nonneg_families:
                return True
            if fam in self.scope:
                fsort = _unrefined(self.scope[fam])
                if isinstance(fsort, FnType):
                    entries = _unrefined(fsort.entries)
                    if isinstance(entries, FinType) or (
                        isinstance(entries, Sort) and entries.name == "Nat"
                    ):
                        return True
        return False

    def is_nonneg_name(self, name: str) -> bool:
        return name in self.nonneg or name in self.positive or self.lower_min.get(name, -1) >= 0

    def is_lt(self, expr: Any, bound: Any) -> bool:
        e_str, b_str = render(expr), render(bound)
        if (e_str, b_str) in self.upper_bounds or (e_str, b_str) in self.lt_pairs:
            return True
        # e < b holds if e is literal c >= 0 and b >= c + 1, or b = x + k with k > c and x >= 0
        e_val = _int_literal(expr)
        b_val = _int_literal(bound)
        if e_val is not None and b_val is not None:
            return e_val < b_val
        if e_val is not None and e_val >= 0:
            if self.lower_min.get(b_str, -10**9) > e_val:
                return True
            b_base, b_off = _var_plus_const(bound)
            if b_base is not None and b_off > e_val and self.is_nonneg_name(b_base):
                return True
        # i + k < n + m when i < n and k <= m
        e_base, e_off = _var_plus_const(expr)
        b_base, b_off = _var_plus_const(bound)
        if e_base is not None:
            if (e_base, b_str) in self.upper_bounds and e_off <= 0:
                return True
            if b_base is not None and (e_base, b_base) in self.upper_bounds and e_off <= b_off:
                return True
        fam, _ = _application_spine(expr)
        if fam is not None and (fam, b_str) in self.bounded_families:
            return True
        return False

    def is_le(self, a: Any, b: Any) -> bool:
        a_str, b_str = render(a), render(b)
        if a_str == b_str:
            return True
        if (a_str, b_str) in self.le_pairs or (a_str, b_str) in self.lt_pairs:
            return True
        a_val = _int_literal(a)
        b_val = _int_literal(b)
        if a_val is not None and b_val is not None:
            return a_val <= b_val
        if a_val is not None:
            if self.lower_min.get(b_str, -10**9) >= a_val:
                return True
            b_base, b_off = _var_plus_const(b)
            if b_base is not None and b_off >= a_val and self.is_nonneg_name(b_base):
                return True
        return self.is_lt(a, b)


class _NodeCollector(TermVisitor[None]):
    """Collect every sub-expression and domain node reachable from an expression."""

    def __init__(self, out: list[Any]) -> None:
        self.out = out

    def visit(self, node: Any) -> None:
        self.out.append(node)
        super().visit(node)

    def _visit_binder(self, node: Forall | Exists | Sum) -> None:
        self.generic_visit(node)
        for _v, dom in node.binders:
            self.visit(dom)

    visit_Forall = _visit_binder
    visit_Exists = _visit_binder
    visit_Sum = _visit_binder

    def visit_Refined(self, node: Refined) -> None:
        self.visit(node.base)
        for prop in node.props:
            self.visit(prop)

    def visit_FnType(self, node: FnType) -> None:
        self.visit(node.domain)
        self.visit(node.codomain)

    def visit_FinType(self, node: FinType) -> None:
        self.visit(node.bound)


def _walk_nodes(expr: Any) -> list[Any]:
    """Return every sub-expression / domain node reachable from ``expr``."""
    out: list[Any] = []
    _NodeCollector(out).visit(expr)
    return out


def _suggest_nonzero_divisors(
    term: Any,
    scope: Mapping[str, Any],
    known: _KnownFacts,
    add: Any,
) -> None:
    """Suggest ``d != 0`` guards for divisions/remainders whose divisor may be zero."""
    for node in _walk_nodes(term):
        if not isinstance(node, prim.FloorDiv | prim.Remainder | prim.Quotient):
            continue
        denom = node.denominator
        if known.is_nonzero(denom):
            continue
        d_str = render(denom)
        expr_vars = tuple(sorted(free_variables(denom)))
        refine_hint = ""
        if isinstance(denom, prim.Variable) and denom.name in scope:
            sort_str = _format_sort(scope[denom.name])
            refine_hint = f", or refine `{denom.name}: {sort_str} & ({d_str} != 0)`"
        h_name = f"h_{denom.name}_nonzero" if isinstance(denom, prim.Variable) else "h_nonzero"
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
            if isinstance(arg, prim.Variable) and arg.name in scope:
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
) -> tuple[dict[str, Any], dict[str, tuple[Any, Any]], list[prim.Comparison]]:
    demanded_nonneg: dict[str, Any] = {}
    demanded_upper: dict[str, tuple[Any, Any]] = {}
    other_comparisons: list[prim.Comparison] = []

    for part in conjuncts(goal):
        if not isinstance(part, prim.Comparison):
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
            other_comparisons.append(prim.Comparison(left, op, right))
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
    other_comparisons: Sequence[prim.Comparison],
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
        if isinstance(expr, prim.Variable) and expr.name in scope:
            vsort = _unrefined(scope[expr.name])
            if isinstance(vsort, Sort) and vsort.name == "Int":
                _emit_unbounded_scalar_index(expr.name, bound, scope, add)
                handled_nonneg.add(expr_str)
                continue
            if isinstance(vsort, Sort) and vsort.name == "Nat":
                _emit_upper_bound(expr, bound, scope, add)
                handled_nonneg.add(expr_str)
                continue
        if isinstance(expr, prim.Variable) and isinstance(bound, prim.Variable):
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
        if isinstance(expr, prim.Variable) and expr.name in scope:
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


def _emit_unbounded_index_family(
    fam_name: str,
    access_expr: Any,
    bound: Any,
    scope: Mapping[str, Any],
    add: Any,
) -> None:
    """Emit a suggestion narrowing ``idx: Fn[..., Int|Nat]`` to ``Fn[..., Fin[m]]``."""
    raw_sort = scope.get(fam_name)
    fsort = _unrefined(raw_sort)
    bound_str = render(bound)
    access_str = render(access_expr)
    if not isinstance(fsort, FnType):
        return
    entries = _unrefined(fsort.entries)
    if isinstance(entries, FinType) and render(entries.bound) == bound_str:
        return
    old_sort = _format_sort(raw_sort)
    new_sort = _replace_fn_entries(fsort, f"Fin[{bound_str}]")
    vars_involved = tuple(dict.fromkeys((fam_name, *sorted(free_variables(bound)))))
    add(
        HypothesisSuggestion(
            kind="unbounded_index",
            expression=f"(0 <= {access_str}) & ({access_str} < {bound_str})",
            message=f"Index family `{fam_name}` ({old_sort}) is not bounded by `{bound_str}`",
            fix=(
                f"Narrow `{fam_name}` from `{old_sort}` to `{new_sort}`, "
                f"or add precondition `(0 <= {access_str}) & ({access_str} < {bound_str})`"
            ),
            variables=vars_involved,
        )
    )


def _emit_unbounded_scalar_index(
    var_name: str,
    bound: Any,
    scope: Mapping[str, Any],
    add: Any,
) -> None:
    """Emit a suggestion narrowing ``i: Int`` to ``Fin[n]`` or adding ``0 <= i < n``."""
    bound_str = render(bound)
    vars_involved = tuple(dict.fromkeys((var_name, *sorted(free_variables(bound)))))
    add(
        HypothesisSuggestion(
            kind="unbounded_index",
            expression=f"0 <= {var_name} < {bound_str}",
            message=(
                f"Index `{var_name}` has unbounded sort `Int` "
                f"(needs `0 <= {var_name} < {bound_str}`)"
            ),
            fix=(
                f"Narrow `{var_name}` from `Int` to `Fin[{bound_str}]`, "
                f"or add precondition `h_{var_name}: (0 <= {var_name}) & "
                f"({var_name} < {bound_str})` (i.e. `0 <= {var_name} < {bound_str}`)"
            ),
            variables=vars_involved,
        )
    )


def _emit_upper_bound(
    expr: Any,
    bound: Any,
    scope: Mapping[str, Any],
    add: Any,
    *,
    array_name: str | None = None,
) -> None:
    """Emit a suggestion adding an upper-bound precondition ``expr < bound``."""
    expr_str = render(expr)
    bound_str = render(bound)
    vars_involved = tuple(sorted(free_variables(expr) | free_variables(bound)))
    if isinstance(expr, prim.Variable) and expr.name in scope:
        vsort = _unrefined(scope[expr.name])
        if isinstance(vsort, Sort) and vsort.name == "Nat":
            add(
                HypothesisSuggestion(
                    kind="upper_bound",
                    expression=f"{expr_str} < {bound_str}",
                    message=(
                        f"Index `{expr_str}` (`Nat`) lacks upper bound "
                        f"`{expr_str} < {bound_str}`"
                    ),
                    fix=(
                        f"Narrow `{expr_str}` from `Nat` to `Fin[{bound_str}]`, "
                        f"or add hypothesis `h_{expr.name}: {expr_str} < {bound_str}` to `@claim`"
                    ),
                    variables=vars_involved,
                )
            )
            return
    if array_name is None:
        base_name, offset = _var_plus_const(expr)
        if base_name is not None and offset > 0 and base_name in scope:
            vsort = _unrefined(scope[base_name])
            if isinstance(vsort, FinType) and structurally_equal(vsort.bound, bound):
                tight_bound = f"{bound_str} - {offset}"
                add(
                    HypothesisSuggestion(
                        kind="upper_bound",
                        expression=f"{base_name} < {tight_bound}",
                        message=(
                            f"Index `{base_name}` (`Fin[{bound_str}]`) can reach "
                            f"`{bound_str} - 1`, so `{expr_str} < {bound_str}` fails at "
                            f"`{base_name} = {tight_bound}`"
                        ),
                        fix=(
                            f"Narrow `{base_name}` from `Fin[{bound_str}]` to "
                            f"`Fin[{tight_bound}]` (with `{bound_str} >= {offset}`), "
                            f"or check for an off-by-one in `{expr_str} < {bound_str}`"
                        ),
                        variables=vars_involved,
                    )
                )
                return
    context = f" for `{array_name}[{expr_str}]`" if array_name else ""
    add(
        HypothesisSuggestion(
            kind="upper_bound",
            expression=f"{expr_str} < {bound_str}",
            message=f"Missing upper bound `{expr_str} < {bound_str}`{context}",
            fix=f"Add upper-bound hypothesis `h_bound: {expr_str} < {bound_str}` to `@claim`",
            variables=vars_involved,
        )
    )


def _emit_positivity(
    target: Any,
    scope: Mapping[str, Any],
    add: Any,
    *,
    min_value: int = 1,
    context: str = "",
) -> None:
    """Emit a positivity / lower-bound guard suggestion (``n > 0`` / ``n >= 1``)."""
    t_str = render(target)
    vars_involved = tuple(sorted(free_variables(target)))
    ctx_suffix = f" ({context})" if context else ""
    if min_value == 1:
        expr_str = f"{t_str} > 0"
        h_name = f"h_{target.name}_pos" if isinstance(target, prim.Variable) else "h_pos"
        refine = ""
        if isinstance(target, prim.Variable) and target.name in scope:
            sort_str = _format_sort(scope[target.name])
            refine = f" / refine `{target.name}: {sort_str} & ({t_str} > 0)`"
        add(
            HypothesisSuggestion(
                kind="positivity",
                expression=expr_str,
                message=f"`{t_str}` is not guaranteed positive{ctx_suffix}",
                fix=(
                    f"Add positivity hypothesis `{h_name}: {t_str} > 0` (or `{t_str} >= 1`) "
                    f"to `@claim`{refine}"
                ),
                variables=vars_involved,
            )
        )
    else:
        expr_str = f"{t_str} >= {min_value}"
        h_name = f"h_{target.name}" if isinstance(target, prim.Variable) else "h_min"
        add(
            HypothesisSuggestion(
                kind="positivity",
                expression=expr_str,
                message=f"`{t_str}` is not guaranteed >= {min_value}{ctx_suffix}",
                fix=f"Add hypothesis `{h_name}: {t_str} >= {min_value}` to `@claim`",
                variables=vars_involved,
            )
        )


def _emit_range_ordering(lo: Any, hi: Any, *, strict: bool, add: Any) -> None:
    """Emit a range-ordering suggestion (``a <= b`` or ``a < b``)."""
    op = "<" if strict else "<="
    lo_str, hi_str = render(lo), render(hi)
    vars_involved = tuple(sorted(free_variables(lo) | free_variables(hi)))
    add(
        HypothesisSuggestion(
            kind="range_ordering",
            expression=f"{lo_str} {op} {hi_str}",
            message=f"Ordering `{lo_str} {op} {hi_str}` is not guaranteed by the hypotheses",
            fix=f"Add ordering hypothesis `h_order: {lo_str} {op} {hi_str}` to `@claim`",
            variables=vars_involved,
        )
    )


def _replace_fn_entries(fsort: FnType, new_entry: str) -> str:
    """Format ``fsort`` with its final entry type replaced by ``new_entry``."""
    indices, _entries = fsort._chain(through_refinements=False)
    parts = [_format_sort(idx) for idx in indices]
    parts.append(new_entry)
    return f"Fn[{', '.join(parts)}]"


def _int_literal(expr: Any) -> int | None:
    """Return integer value if ``expr`` is an integer literal (not ``bool``)."""
    if isinstance(expr, bool):
        return None
    if isinstance(expr, int):
        return expr
    if isinstance(expr, Fraction) and expr.denominator == 1:
        return int(expr)
    return None


def _is_zero_lit(expr: Any) -> bool:
    """Whether ``expr`` is the numeric literal ``0``."""
    if isinstance(expr, bool):
        return False
    return isinstance(expr, int | float | Fraction) and expr == 0


def _is_scalar_order_operand(expr: Any) -> bool:
    """Whether ``expr`` is a simple scalar/affine bound (not a family application or sum)."""
    if isinstance(expr, prim.Variable):
        return True
    name, _offset = _var_plus_const(expr)
    return name is not None


def _var_plus_const(expr: Any) -> tuple[str | None, int]:
    """Recognize ``v`` or ``v + c`` / ``v - c`` for a variable ``v`` and integer ``c``."""
    if isinstance(expr, prim.Variable):
        return expr.name, 0
    if isinstance(expr, prim.Sum) and len(expr.children) == 2:
        a, b = expr.children
        if isinstance(a, prim.Variable) and (val := _int_literal(b)) is not None:
            return a.name, val
        if isinstance(b, prim.Variable) and (val := _int_literal(a)) is not None:
            return b.name, val
    return None, 0


def _difference_pair(expr: Any) -> tuple[Any, Any] | None:
    """Recognize ``b - a`` (pymbolic ``Sum((b, Product((-1, a))))``) -> ``(b, a)``."""
    if not isinstance(expr, prim.Sum) or len(expr.children) != 2:
        return None
    c0, c1 = expr.children
    neg0 = _negated(c0)
    neg1 = _negated(c1)
    if neg1 is not None and neg0 is None and _int_literal(neg1) is None:
        return c0, neg1
    if neg0 is not None and neg1 is None and _int_literal(neg0) is None:
        return c1, neg0
    return None


def _negated(expr: Any) -> Any | None:
    """Return ``x`` if ``expr`` is ``-x`` (``Product((-1, x))``), else ``None``."""
    if isinstance(expr, prim.Product) and len(expr.children) == 2:
        return negated_product(expr, allow_trailing=True)
    return None


def _goal_comparison_texts(goal: Any) -> set[str]:
    """Rendered comparison forms of every conjunct of ``goal`` (including flipped inequalities)."""
    flip = {"<": ">", ">": "<", "<=": ">=", ">=": "<=", "==": "==", "!=": "!="}
    texts: set[str] = set()
    for part in conjuncts(goal):
        if not isinstance(part, prim.Comparison):
            continue
        l_str, r_str = render(part.left), render(part.right)
        texts.add(f"{l_str} {part.operator} {r_str}")
        texts.add(f"{r_str} {flip[part.operator]} {l_str}")
    return texts


def _even_power_base(expr: Any) -> Any | None:
    """Return ``b`` when ``expr`` is ``b * b``, ``b ** (2k)`` (``k >= 1``), or ``abs_(b)``."""
    if isinstance(expr, Abs):
        return expr.operand
    if isinstance(expr, prim.Product) and len(expr.children) == 2:
        a, b = expr.children
        if structurally_equal(a, b):
            return a
    if isinstance(expr, prim.Power):
        exp_val = _int_literal(expr.exponent)
        if exp_val is not None and exp_val >= 2 and exp_val % 2 == 0:
            return expr.base
    return None


def _emit_nonzero_for_positive_square(
    base: Any,
    part: Any,
    scope: Mapping[str, Any],
    add: Any,
) -> None:
    """For ``b * b > 0`` / ``b**2 > 0`` / ``abs_(b) > 0``, suggest ``b != 0`` (or ``b > 0``)."""
    if isinstance(base, prim.Variable) and base.name in scope:
        vsort = _unrefined(scope[base.name])
        if isinstance(vsort, Sort) and vsort.name == "Nat":
            _emit_positivity(base, scope, add, context=f"for `{render(part)}`")
            return
    b_str = render(base)
    vars_involved = tuple(sorted(free_variables(base)))
    refine = ""
    if isinstance(base, prim.Variable) and base.name in scope:
        sort_str = _format_sort(scope[base.name])
        refine = f" / refine `{base.name}: {sort_str} & ({b_str} != 0)`"
    h_name = f"h_{base.name}_nonzero" if isinstance(base, prim.Variable) else "h_nonzero"
    add(
        HypothesisSuggestion(
            kind="nonzero_divisor",
            expression=f"{b_str} != 0",
            message=f"`{b_str}` may be zero in `{render(part)}`",
            fix=f"Add hypothesis `{h_name}: {b_str} != 0` to `@claim`{refine}",
            variables=vars_involved,
        )
    )


def _mentions_minus_one(expr: Any, var_name: str) -> bool:
    """Whether ``expr`` contains ``var_name - k`` for some positive ``k``."""
    for node in _walk_nodes(expr):
        name, offset = _var_plus_const(node)
        if name == var_name and offset < 0:
            return True
    return False


# }}}
