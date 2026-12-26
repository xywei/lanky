"""Core diagnosis types, AST constant extraction, exact evaluation, and attribution."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from fractions import Fraction
from numbers import Integral
from typing import Any, Literal

import pymbolic.primitives as prim

from lanky._term_ops import unrefined
from lanky.intervals import ComplexValue
from lanky.prelude import FinType, FnType, Refined, Sort
from lanky.terms import (
    Exists,
    Forall,
    LankyEvaluationMapper,
    Polarity,
    Sum,
    Undecided,
    UndefinedValue,
    conjuncts,
    count_walk_points,
    evaluate,
    exact_reading,
    free_names,
    render,
    truth_value,
)
from lanky.testing import (
    SkipSample,
    Table,
    _describe,
    _falsify,
    _PointBudget,
    _WalkLimit,
    in_sort,
    sort_sampler,
)
from lanky.theory import Claim, _as_family
from lanky.visitor import TermVisitor

DiagnosisStatus = Literal[
    "NO_COUNTEREXAMPLE_FOUND",
    "COUNTEREXAMPLE_FOUND",
    "HYPOTHESIS_UNSATISFIABLE",
]

ObligationKind = Literal["nat_underflow", "div_by_zero", "index_oob"]
ObligationStatus = Literal["UNCHECKED", "SAFE", "PROVED", "VIOLATED", "UNSATISFIABLE"]

_GAPS = (ZeroDivisionError, UndefinedValue)

#: Maximum bound allowed for a variable that sizes a Fin/Fn domain during fuzzing.
_MAX_SIZE_BOUND = 6

#: Maximum bound allowed for a variable appearing in a Power exponent during fuzzing.
_MAX_EXP_BOUND = 16
_EXP_NAT_BOUNDARIES: tuple[int, ...] = (0, 1, 2, 3, 4, 8, 16)
_EXP_INT_BOUNDARIES: tuple[int, ...] = (0, 1, 2, -1, 3, 4, 8)

#: Adversarial boundary values for non-size Nat variables.
_NAT_BOUNDARIES: tuple[int, ...] = (
    0,
    1,
    2,
    3,
    4,
    7,
    8,
    15,
    16,
    31,
    32,
    63,
    64,
    127,
    128,
    255,
    256,
    2**15 - 1,
    2**15,
    2**16,
    2**31 - 1,
    2**31,
)

#: Adversarial boundary values for non-size Int variables.
_INT_BOUNDARIES: tuple[int, ...] = (
    0,
    1,
    -1,
    2,
    -2,
    3,
    -3,
    8,
    -8,
    16,
    -16,
    2**15 - 1,
    -(2**15),
    2**31 - 1,
    -(2**31),
    2**31,
)

#: Adversarial boundary values for Real variables (exact rationals).
_REAL_BOUNDARIES: tuple[Fraction, ...] = (
    Fraction(0),
    Fraction(1),
    Fraction(-1),
    Fraction(1, 2),
    Fraction(-1, 2),
    Fraction(2),
    Fraction(-2),
    Fraction(1, 4),
    Fraction(-1, 4),
    Fraction(1, 1000),
    Fraction(-1, 1000),
    Fraction(1000),
    Fraction(-1000),
)

#: Adversarial boundary values for Complex variables.
_COMPLEX_BOUNDARIES: tuple[ComplexValue, ...] = (
    ComplexValue(Fraction(0), Fraction(0)),
    ComplexValue(Fraction(1), Fraction(0)),
    ComplexValue(Fraction(-1), Fraction(0)),
    ComplexValue(Fraction(0), Fraction(1)),
    ComplexValue(Fraction(0), Fraction(-1)),
    ComplexValue(Fraction(1), Fraction(1)),
)

#: Small boundary pool for size variables (Fin[n] / Fn[Fin[n], ...]).
_SIZE_NAT_BOUNDARIES: tuple[int, ...] = (0, 1, 2, 3, 4)
_SIZE_INT_BOUNDARIES: tuple[int, ...] = (0, 1, 2, -1, 3)


# {{{ public data structures


@dataclass(frozen=True)
class ViolatedSubexpr:
    """The exact atomic comparison or conjunct that failed at a counterexample."""

    expr: str
    operator: str | None = None
    lhs_expr: str | None = None
    rhs_expr: str | None = None
    lhs_value: Any = None
    rhs_value: Any = None
    term: Any = field(default=None, repr=False, compare=False)
    point: dict[str, Any] = field(default_factory=dict)

    def format(self) -> str:
        """Format the violated subexpression with evaluated LHS and RHS when available."""
        if self.operator is not None and self.lhs_expr is not None and self.rhs_expr is not None:
            return (
                f"{self.expr} (LHS {self.lhs_expr} = {_fmt_val(self.lhs_value)}, "
                f"RHS {self.rhs_expr} = {_fmt_val(self.rhs_value)})"
            )
        return self.expr

    def __str__(self) -> str:
        return self.format()


@dataclass
class ClaimDiagnosis:
    """Structured counterexample diagnosis for a :class:`~lanky.theory.Claim`."""

    claim_name: str
    status: DiagnosisStatus
    minimal_witness: dict[str, Any] | None = None
    violated_subexpr: ViolatedSubexpr | None = None
    summary: str = ""
    raw_witness: dict[str, Any] | None = None
    trials: int = 0
    valid_trials: int = 0
    undecided_trials: int = 0
    shrink_steps: int = 0


@dataclass(frozen=True)
class SafetyObligation:
    """One synthesized arithmetic-safety obligation extracted from a claim."""

    kind: ObligationKind
    expr_str: str
    condition_term: Any
    status: ObligationStatus = "UNCHECKED"
    witness: dict[str, Any] | None = None
    condition_str: str = ""
    detail: str = ""


@dataclass
class ArithSafetyReport:
    """Aggregated arithmetic-safety check report for a claim."""

    claim_name: str
    ok: bool
    obligations: list[SafetyObligation] = field(default_factory=list)
    violations: list[SafetyObligation] = field(default_factory=list)
    summary: str = ""

    @property
    def unguarded_hazards(self) -> list[SafetyObligation]:
        """Obligations with a concrete counterexample (unguarded arithmetic hazards)."""
        return self.violations

    @property
    def num_hazards(self) -> int:
        """Number of unguarded arithmetic hazards found."""
        return len(self.violations)


# }}}


# {{{ formatting & input helpers


def _fmt_val(value: Any) -> str:
    described = _describe(value)
    if isinstance(described, Fraction):
        return str(described)
    return repr(described)


def _fmt_assignment(mapping: Mapping[str, Any]) -> str:
    return ", ".join(f"{name}={_fmt_val(val)}" for name, val in mapping.items())


def _require_claim(claim_fn: Any) -> Claim:
    if not isinstance(claim_fn, Claim):
        raise TypeError(f"expected a @claim, got {type(claim_fn).__name__}")
    return claim_fn


def _normalize_witness(
    variables: Sequence[tuple[str, Any]],
    witness: Mapping[str, Any],
) -> dict[str, Any]:
    """Convert a plain-Python witness dict into evaluation-ready values (Tables, Fractions)."""
    ctx: dict[str, Any] = {}
    for name, sort in variables:
        if name not in witness:
            raise ValueError(f"witness is missing variable {name!r}")
        raw = witness[name]
        base = unrefined(sort)
        if isinstance(base, FnType):
            ctx[name] = _as_family(raw, sort, name)
        elif isinstance(base, Sort) and base.name == "Real" and isinstance(raw, float):
            ctx[name] = Fraction(raw).limit_denominator(10**9)
        else:
            ctx[name] = raw
    return ctx


def _describe_witness(
    variables: Sequence[tuple[str, Any]],
    context: Mapping[str, Any],
) -> dict[str, Any]:
    """Return a plain-Python dict for ``variables`` in their declared order."""
    return {name: _describe(context[name]) for name, _ in variables if name in context}


def _clone_value(value: Any) -> Any:
    if isinstance(value, Table):
        return Table(
            [_clone_value(v) for v in value.values],
            name=value.name,
            codomain=value.codomain,
        )
    if isinstance(value, list):
        return [_clone_value(v) for v in value]
    return value


def _clone_context(context: Mapping[str, Any]) -> dict[str, Any]:
    return {k: _clone_value(v) for k, v in context.items()}


# }}}


# {{{ AST constant extraction & scalar equality resolution


class _DomainTermVisitor(TermVisitor[None]):
    """Base visitor traversing expressions, binder domains, prelude types, and sequences."""

    def _visit_binder(self, node: Forall | Exists | Sum) -> None:
        for _var, dom in node.binders:
            self.visit(dom)
        self.generic_visit(node)

    visit_Forall = _visit_binder
    visit_Exists = _visit_binder
    visit_Sum = _visit_binder

    def visit_Refined(self, node: Refined) -> None:
        self.visit(node.base)
        for prop in node.props:
            self.visit(prop)

    def visit_FinType(self, node: FinType) -> None:
        self.visit(node.bound)

    def visit_FnType(self, node: FnType) -> None:
        self.visit(node.domain)
        self.visit(node.codomain)

    def _visit_seq(self, node: tuple[Any, ...] | list[Any]) -> None:
        for item in node:
            self.visit(item)

    visit_tuple = _visit_seq
    visit_list = _visit_seq


class _ExponentVarsVisitor(_DomainTermVisitor):
    def __init__(self) -> None:
        self.found: set[str] = set()

    def visit_Power(self, node: Any) -> None:
        self.found.update(free_names(node.exponent))
        self.generic_visit(node)


class _IntConstantsVisitor(_DomainTermVisitor):
    def __init__(self) -> None:
        self.found: set[int] = set()

    def visit_bool(self, node: bool) -> None:
        return

    def visit_int(self, node: int) -> None:
        self.found.add(node)

    def generic_visit(self, node: Any) -> None:
        if isinstance(node, Integral):
            self.found.add(int(node))
            return
        super().generic_visit(node)


def _extract_exponent_vars(exprs: Sequence[Any]) -> set[str]:
    """Collect variable names appearing inside any ``Power`` exponent in ``exprs``."""
    visitor = _ExponentVarsVisitor()
    for expr in exprs:
        visitor.visit(expr)
    return visitor.found


def _extract_int_constants(exprs: Sequence[Any]) -> list[int]:
    """Collect distinct integer literals mentioned anywhere in ``exprs``."""
    visitor = _IntConstantsVisitor()
    for expr in exprs:
        visitor.visit(expr)
    return sorted(visitor.found)


def _extract_scalar_equalities(
    hypotheses: Sequence[Any],
    sorts: Mapping[str, Any],
) -> dict[str, list[Any]]:
    """Map variable names to RHS expressions from ``v == expr`` hypotheses."""
    eqs: dict[str, list[Any]] = {}
    for prop in hypotheses:
        for conj in conjuncts(prop):
            if not isinstance(conj, prim.Comparison) or conj.operator != "==":
                continue
            for left, right in ((conj.left, conj.right), (conj.right, conj.left)):
                if not isinstance(left, prim.Variable) or left.name not in sorts:
                    continue
                if left.name in free_names(right):
                    continue
                base = unrefined(sorts[left.name])
                if isinstance(base, Sort) and base.name in (
                    "Nat", "Int", "Real", "Complex", "Bool"
                ):
                    eqs.setdefault(left.name, []).append(right)
                elif isinstance(base, FinType):
                    eqs.setdefault(left.name, []).append(right)
    return eqs


def _try_solve_scalar(
    name: str,
    sort: Any,
    eq_exprs: Sequence[Any],
    context: dict[str, Any],
    sampler: Any,
    sizes: set[str],
) -> tuple[bool, Any]:
    """Attempt to compute ``name`` from a ``name == expr`` hypothesis whose inputs are ready."""
    for rhs in eq_exprs:
        deps = free_names(rhs)
        if not deps <= set(context):
            continue
        try:
            val = evaluate(rhs, context, sampler)
        except Exception:  # noqa: BLE001
            continue
        if isinstance(val, Fraction) and unrefined(sort) in (Sort("Nat"), Sort("Int")):
            if val.denominator != 1:
                continue
            val = int(val)
        if not in_sort(val, sort, context):
            continue
        if name in sizes and isinstance(val, int) and not isinstance(val, bool):
            if val < 0 or val > _MAX_SIZE_BOUND * 2:
                continue
        return True, val
    return False, None


# }}}


# {{{ exact evaluation, validity checking, and subexpression attribution


def _check_sorts(
    variables: Sequence[tuple[str, Any]],
    context: dict[str, Any],
    sampler: Any,
) -> bool:
    """Return True iff every variable in ``context`` satisfies its sort and any refinements."""
    for name, sort in variables:
        if name not in context:
            return False
        if not in_sort(context[name], sort, context):
            return False
        base = unrefined(sort)
        if isinstance(base, FnType):
            if not _check_table_shape(context[name], base, context):
                return False
        if isinstance(sort, Refined):
            try:
                if not sort.holds(context, sampler):
                    return False
            except (Undecided, *_GAPS):
                return False
    return True


def _check_table_shape(value: Any, sort: FnType, context: dict[str, Any]) -> bool:
    """Check that a Table's length and nested entries match ``sort``."""
    dom = unrefined(sort.domain)
    if not isinstance(dom, FinType):
        return True
    if not isinstance(value, Table):
        return False
    try:
        bound = int(evaluate(dom.bound, context))
    except Exception:  # noqa: BLE001
        return False
    if bound < 0 or len(value.values) != bound:
        return False
    cod = unrefined(sort.codomain)
    if isinstance(cod, FnType):
        return all(_check_table_shape(row, cod, context) for row in value.values)
    return all(in_sort(entry, sort.codomain, context) for entry in value.values)


def _hypotheses_hold(
    hypotheses: Sequence[Any],
    context: dict[str, Any],
    sampler: Any,
) -> bool:
    for prop in hypotheses:
        val = evaluate(prop, context, sampler, Polarity.NEGATIVE)
        if not truth_value(val, prop):
            return False
    return True


def _eval_candidate(
    variables: Sequence[tuple[str, Any]],
    hypotheses: Sequence[Any],
    goal: Any,
    context: dict[str, Any],
    rng: random.Random,
) -> Literal["INVALID", "UNDECIDED", "PASS", "FAIL"]:
    """Evaluate one candidate assignment under ``exact_reading()`` and a walk budget."""
    budget = _PointBudget()
    sampler = sort_sampler(rng, context)
    with exact_reading(), count_walk_points(budget.step):
        try:
            if not _check_sorts(variables, context, sampler):
                return "INVALID"
            if hypotheses and not _hypotheses_hold(hypotheses, context, sampler):
                return "INVALID"
            holds, _witness, _failing = _falsify(goal, context, sampler)
            return "PASS" if holds else "FAIL"
        except (_WalkLimit, SkipSample, Undecided, *_GAPS, TypeError, ValueError, OverflowError):
            return "UNDECIDED"


def _attribute_violation(
    goal: Any,
    context: dict[str, Any],
    sampler: Any,
) -> ViolatedSubexpr:
    """Locate the exact atomic comparison/conjunct that failed, with evaluated LHS/RHS."""
    if isinstance(goal, Forall):
        scope = dict(context)
        mapper = LankyEvaluationMapper(scope, sampler, Polarity.POSITIVE)
        try:
            with closing(mapper.guarded_assignments(goal)) as walk:
                for unsure in walk:
                    if unsure is not None:
                        continue
                    try:
                        holds, _witness, _failing = _falsify(goal.body, scope, sampler)
                    except (Undecided, *_GAPS):
                        continue
                    if not holds:
                        point = {var.name: _describe(scope[var.name]) for var, _ in goal.binders}
                        inner = _attribute_violation(goal.body, scope, sampler)
                        extra = {k: v for k, v in inner.point.items() if k not in point}
                        merged = {**point, **extra}
                        return ViolatedSubexpr(
                            expr=inner.expr,
                            operator=inner.operator,
                            lhs_expr=inner.lhs_expr,
                            rhs_expr=inner.rhs_expr,
                            lhs_value=inner.lhs_value,
                            rhs_value=inner.rhs_value,
                            term=inner.term,
                            point=merged,
                        )
        except Undecided:
            pass
        return ViolatedSubexpr(expr=render(goal), term=goal)

    if isinstance(goal, prim.LogicalAnd):
        for child in conjuncts(goal):
            try:
                holds, _w, _f = _falsify(child, context, sampler)
            except (Undecided, *_GAPS):
                continue
            if not holds:
                return _attribute_violation(child, context, sampler)
        return ViolatedSubexpr(expr=render(goal), term=goal)

    if isinstance(goal, prim.Comparison):
        lhs_val: Any = None
        rhs_val: Any = None
        try:
            lhs_val = _describe(evaluate(goal.left, context, sampler))
        except Exception:  # noqa: BLE001
            lhs_val = "<unevaluable>"
        try:
            rhs_val = _describe(evaluate(goal.right, context, sampler))
        except Exception:  # noqa: BLE001
            rhs_val = "<unevaluable>"
        return ViolatedSubexpr(
            expr=render(goal),
            operator=goal.operator,
            lhs_expr=render(goal.left),
            rhs_expr=render(goal.right),
            lhs_value=lhs_val,
            rhs_value=rhs_val,
            term=goal,
        )

    return ViolatedSubexpr(expr=render(goal), term=goal)


# }}}


