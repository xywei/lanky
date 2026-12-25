"""Counterexample diagnosis, boundary fuzzing, delta shrinking, and arithmetic-safety checks.

Given any :class:`~lanky.theory.Claim`:

* :func:`diagnose_claim` probes structured adversarial boundary inputs (zeros,
  ones, negative values, ``lo == hi`` empty ranges, empty/singleton tables,
  AST constant neighbors, and ``int32`` overflow boundaries) plus randomized
  valid draws, delta-shrinks any counterexample toward zero/minimum length, and
  attributes failure to the exact atomic subexpression with evaluated LHS/RHS.
* :func:`shrink_counterexample` minimizes an existing counterexample while
  preserving variable sorts, hypotheses, and goal violation.
* :func:`arith_safety_obligations` walks the claim's parsed IR term to
  synthesize explicit child safety obligations for ``Nat``/unsigned underflow,
  division/modulo by zero, and array/``Fin[n]`` out-of-bounds accesses.
* :func:`check_arith_safety` checks every synthesized obligation via boundary
  fuzzing + delta shrinking, and optionally verifies safe obligations with
  registered kernel oracles (e.g. core Lean 4) when ``verify_lean=True``.
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterator, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from fractions import Fraction
from numbers import Integral
from typing import Any, Literal

import pymbolic.primitives as prim

from lanky._term_ops import (
    affine_int,
    application_spine,
    negated_product,
    unrefined,
)
from lanky.intervals import ComplexValue
from lanky.prelude import FinType, FnType, Refined, Sort
from lanky.terms import (
    Abs,
    Comparison,
    Exists,
    Extremum,
    Forall,
    LankyEvaluationMapper,
    LogicalAnd,
    LogicalNot,
    Polarity,
    Sum,
    Undecided,
    UndefinedValue,
    Var,
    conjuncts,
    count_walk_points,
    evaluate,
    exact_reading,
    free_names,
    init_args,
    render,
    structurally_equal,
    truth_value,
)
from lanky.testing import (
    MAX_NAT,
    REJECTION_FACTOR,
    SkipSample,
    Table,
    _describe,
    _falsify,
    _PointBudget,
    _WalkLimit,
    in_sort,
    sample_value,
    sampling_order,
    satisfy_hypotheses,
    sort_sampler,
    walk_shape,
)
from lanky.theory import Claim, _as_family

__all__ = [
    "ArithSafetyReport",
    "ClaimDiagnosis",
    "SafetyObligation",
    "ViolatedSubexpr",
    "arith_safety_obligations",
    "check_arith_safety",
    "diagnose_claim",
    "shrink_counterexample",
]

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


def _extract_exponent_vars(exprs: Sequence[Any]) -> set[str]:
    """Collect variable names appearing inside any ``Power`` exponent in ``exprs``."""
    found: set[str] = set()

    def visit(node: Any) -> None:
        if node is None or isinstance(node, bool | Integral | float | Fraction | str):
            return
        if isinstance(node, prim.Power):
            found.update(free_names(node.exponent))
            visit(node.base)
            visit(node.exponent)
            return
        if isinstance(node, Forall | Exists | Sum):
            for _var, dom in node.binders:
                visit(dom)
            if node.guard is not None:
                visit(node.guard)
            visit(node.body)
            return
        if isinstance(node, Refined):
            visit(node.base)
            for prop in node.props:
                visit(prop)
            return
        if isinstance(node, FinType):
            visit(node.bound)
            return
        if isinstance(node, FnType):
            visit(node.domain)
            visit(node.codomain)
            return
        if isinstance(node, prim.ExpressionNode):
            for child in init_args(node):
                visit(child)
            return
        if isinstance(node, tuple | list):
            for item in node:
                visit(item)

    for expr in exprs:
        visit(expr)
    return found


def _extract_int_constants(exprs: Sequence[Any]) -> list[int]:
    """Collect distinct integer literals mentioned anywhere in ``exprs``."""
    found: set[int] = set()

    def visit(node: Any) -> None:
        if isinstance(node, bool):
            return
        if isinstance(node, Integral):
            found.add(int(node))
            return
        if isinstance(node, Forall | Exists | Sum):
            for _var, dom in node.binders:
                visit(dom)
            if node.guard is not None:
                visit(node.guard)
            visit(node.body)
            return
        if isinstance(node, Refined):
            visit(node.base)
            for prop in node.props:
                visit(prop)
            return
        if isinstance(node, FinType):
            visit(node.bound)
            return
        if isinstance(node, FnType):
            visit(node.domain)
            visit(node.codomain)
            return
        if isinstance(node, prim.ExpressionNode):
            for child in init_args(node):
                visit(child)
            return
        if isinstance(node, tuple | list):
            for item in node:
                visit(item)

    for expr in exprs:
        visit(expr)
    return sorted(found)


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


# {{{ complexity metric & delta counterexample shrinker


def _value_complexity(value: Any) -> tuple[int, float, int]:
    """Lexicographic complexity ``(table_len, scalar_magnitude, negative_count)``."""
    if isinstance(value, Table):
        t_len = len(value.values)
        mag = 0.0
        neg = 0
        for item in value.values:
            c_len, c_mag, c_neg = _value_complexity(item)
            t_len += c_len
            mag += c_mag
            neg += c_neg
        return (t_len, mag, neg)
    if isinstance(value, bool):
        return (0, 1.0 if value else 0.0, 0)
    if isinstance(value, Integral):
        v = int(value)
        return (0, float(abs(v)), 1 if v < 0 else 0)
    if isinstance(value, Fraction):
        return (0, float(abs(value.numerator) + (value.denominator - 1)), 1 if value < 0 else 0)
    if isinstance(value, float):
        return (0, abs(value), 1 if value < 0 else 0)
    if isinstance(value, ComplexValue | complex):
        r_len, r_mag, r_neg = _value_complexity(value.real)
        i_len, i_mag, i_neg = _value_complexity(value.imag)
        return (r_len + i_len, r_mag + i_mag, r_neg + i_neg)
    return (0, 0.0, 0)


def _context_complexity(
    variables: Sequence[tuple[str, Any]],
    context: Mapping[str, Any],
) -> tuple[int, float, int]:
    t_len = 0
    mag = 0.0
    neg = 0
    for name, _ in variables:
        if name in context:
            c_len, c_mag, c_neg = _value_complexity(context[name])
            t_len += c_len
            mag += c_mag
            neg += c_neg
    return (t_len, mag, neg)


def _resize_table(
    table: Table,
    sort: FnType,
    context: dict[str, Any],
    *,
    from_tail: bool = False,
) -> Table | None:
    """Resize ``table`` (recursively) to match updated bounds in ``context``."""
    dom = unrefined(sort.domain)
    if not isinstance(dom, FinType):
        return _clone_value(table)
    try:
        new_bound = int(evaluate(dom.bound, context))
    except Exception:  # noqa: BLE001
        return None
    if new_bound < 0 or new_bound > 256:
        return None
    vals = table.values
    if new_bound <= len(vals):
        sliced = vals[len(vals) - new_bound :] if from_tail else vals[:new_bound]
    else:
        pad_count = new_bound - len(vals)
        pad_val = _default_zero_for_sort(sort.codomain, context)
        if pad_val is None:
            return None
        sliced = [*vals, *(_clone_value(pad_val) for _ in range(pad_count))]
    cod = unrefined(sort.codomain)
    if isinstance(cod, FnType):
        new_rows: list[Any] = []
        for row in sliced:
            if not isinstance(row, Table):
                return None
            resized = _resize_table(row, cod, context, from_tail=from_tail)
            if resized is None:
                return None
            new_rows.append(resized)
        return Table(new_rows, name=table.name, codomain=table.codomain)
    return Table([_clone_value(v) for v in sliced], name=table.name, codomain=table.codomain)


def _default_zero_for_sort(sort: Any, context: dict[str, Any]) -> Any:
    base = unrefined(sort)
    if isinstance(base, Sort):
        if base.name in ("Nat", "Int"):
            return 0
        if base.name == "Real":
            return Fraction(0)
        if base.name in ("Bool", "Prop"):
            return False
        if base.name == "Complex":
            return ComplexValue(Fraction(0), Fraction(0))
    if isinstance(base, FinType):
        try:
            bound = int(evaluate(base.bound, context))
        except Exception:  # noqa: BLE001
            return None
        return 0 if bound > 0 else None
    if isinstance(base, FnType):
        dom = unrefined(base.domain)
        if isinstance(dom, FinType):
            try:
                bound = int(evaluate(dom.bound, context))
            except Exception:  # noqa: BLE001
                return None
            if bound < 0 or bound > 256:
                return None
            if bound == 0:
                return Table([], codomain=base.codomain)
            entry = _default_zero_for_sort(base.codomain, context)
            if entry is None:
                return None
            return Table([_clone_value(entry) for _ in range(bound)], codomain=base.codomain)
    return None


def _adapt_dependents(
    ordered_vars: Sequence[tuple[str, Any]],
    hypotheses: Sequence[Any],
    sorts: Mapping[str, Any],
    scalar_eqs: Mapping[str, list[Any]],
    sizes: set[str],
    candidate: dict[str, Any],
    rng: random.Random,
    *,
    from_tail: bool = False,
    recompute_defs: bool = False,
) -> dict[str, Any] | None:
    """Resize dependent tables and optionally re-run definitional hypotheses."""
    ctx = _clone_context(candidate)
    sampler = sort_sampler(rng, ctx)
    with exact_reading():
        if recompute_defs and scalar_eqs:
            for name, sort in ordered_vars:
                if name in scalar_eqs:
                    ok, val = _try_solve_scalar(name, sort, scalar_eqs[name], ctx, sampler, sizes)
                    if ok:
                        ctx[name] = val
        for name, sort in ordered_vars:
            base = unrefined(sort)
            if isinstance(base, FinType):
                try:
                    bound = int(evaluate(base.bound, ctx))
                except Exception:  # noqa: BLE001
                    return None
                if bound <= 0:
                    return None
                if isinstance(ctx.get(name), int) and ctx[name] >= bound:
                    ctx[name] = bound - 1
            elif isinstance(base, FnType) and isinstance(ctx.get(name), Table):
                resized = _resize_table(ctx[name], base, ctx, from_tail=from_tail)
                if resized is None:
                    return None
                ctx[name] = resized
        if recompute_defs and hypotheses:
            try:
                satisfy_hypotheses(hypotheses, ctx, sorts, sampler)
            except (SkipSample, Undecided, *_GAPS, TypeError, ValueError):
                pass
    return ctx


def _shrink_int_candidates(x: int, *, allow_neg: bool) -> list[int]:
    """Ordered candidate values strictly closer to 0 (or positive twin) than ``x``."""
    out: list[int] = []
    if x == 0:
        return out
    out.append(0)
    if x < 0 and allow_neg:
        out.append(-x)
    if abs(x) > 1:
        out.append(1 if x > 0 else -1)
    # Binary search halving steps toward 0
    step = abs(x) // 2
    while step >= 1:
        cand = x - step if x > 0 else x + step
        if cand != x and cand not in out and (allow_neg or cand >= 0):
            out.append(cand)
        step //= 2
    neighbor = x - 1 if x > 0 else x + 1
    if neighbor not in out and (allow_neg or neighbor >= 0):
        out.append(neighbor)
    return out


def _shrink_real_candidates(x: Fraction) -> list[Fraction]:
    out: list[Fraction] = []
    if x == 0:
        return out
    out.append(Fraction(0))
    if x < 0:
        out.append(-x)
    if abs(x) > 1:
        out.append(Fraction(1) if x > 0 else Fraction(-1))
    trunc = Fraction(int(x))
    if trunc != x and trunc not in out:
        out.append(trunc)
    half = x / 2
    if half != x and half not in out:
        out.append(half)
    for denom in (1, 2, 4, 10):
        approx = Fraction(round(x * denom), denom)
        if approx != x and abs(approx) <= abs(x) and approx not in out:
            out.append(approx)
    return out


def _shrink_context(
    variables: Sequence[tuple[str, Any]],
    hypotheses: Sequence[Any],
    goal: Any,
    initial: dict[str, Any],
    *,
    max_steps: int = 500,
    seed: int = 0,
) -> tuple[dict[str, Any], int]:
    """Delta-shrink ``initial`` toward zero/minimum length while preserving violation."""
    rng = random.Random(seed)
    ordered = sampling_order(variables)
    sorts = dict(ordered)
    sizes, _depth = walk_shape(ordered, hypotheses, goal)
    scalar_eqs = _extract_scalar_equalities(hypotheses, sorts)

    best = _clone_context(initial)
    best_score = _context_complexity(ordered, best)
    steps = 0

    def try_candidate(
        raw_cand: dict[str, Any],
        *,
        adapt: bool = False,
    ) -> bool:
        nonlocal best, best_score, steps
        variants: list[dict[str, Any]] = []
        if not adapt:
            variants.append(raw_cand)
        else:
            for from_tail in (False, True):
                for recompute in (False, True):
                    adapted = _adapt_dependents(
                        ordered,
                        hypotheses,
                        sorts,
                        scalar_eqs,
                        sizes,
                        raw_cand,
                        rng,
                        from_tail=from_tail,
                        recompute_defs=recompute,
                    )
                    if adapted is not None:
                        variants.append(adapted)
        for cand in variants:
            score = _context_complexity(ordered, cand)
            if score >= best_score:
                continue
            if _eval_candidate(ordered, hypotheses, goal, cand, rng) == "FAIL":
                best = cand
                best_score = score
                steps += 1
                return True
        return False

    def shrink_table_entries(
        table: Table, setter_path: list[int], var_name: str, entry_sort: Any
    ) -> bool:
        """Shrink entries of a Table in-place via candidate clones."""
        changed = False
        cod = unrefined(entry_sort)
        for idx in range(len(table.values)):
            if steps >= max_steps:
                return changed
            val = table.values[idx]
            if isinstance(val, Table) and isinstance(cod, FnType):
                if shrink_table_entries(val, [*setter_path, idx], var_name, cod.codomain):
                    changed = True
                continue
            if isinstance(val, int) and not isinstance(val, bool):
                allow_neg = isinstance(cod, Sort) and cod.name == "Int"
                cands = _shrink_int_candidates(val, allow_neg=allow_neg)
            elif isinstance(val, Fraction):
                cands = _shrink_real_candidates(val)
            elif isinstance(val, bool) and val:
                cands = [False]
            else:
                continue
            for new_v in cands:
                if steps >= max_steps:
                    return changed
                probe = _clone_context(best)
                target = probe[var_name]
                for p in setter_path:
                    target = target.values[p]
                target.values[idx] = new_v
                # Try both direct and with hypothesis recomputation (e.g., scan tables)
                if try_candidate(probe, adapt=False) or try_candidate(probe, adapt=True):
                    changed = True
                    # Refresh table reference from updated best
                    target = best[var_name]
                    for p in setter_path:
                        target = target.values[p]
                    table = target
                    break
        return changed

    improved = True
    while improved and steps < max_steps:
        improved = False

        # Pass 1: individual scalar variables (including size variables with table resizing)
        for name, sort in ordered:
            if steps >= max_steps:
                break
            val = best[name]
            base = unrefined(sort)
            is_size = name in sizes
            if isinstance(val, int) and not isinstance(val, bool):
                allow_neg = isinstance(base, Sort) and base.name == "Int"
                # First try direct quick targets (0, 1, -1, -val) then binary search toward 0
                if val == 0:
                    continue
                quick = [0]
                if val < 0 and allow_neg:
                    quick.append(-val)
                if abs(val) > 1:
                    quick.append(1 if val > 0 else -1)
                shrunk_var = False
                for q in quick:
                    if not allow_neg and q < 0:
                        continue
                    probe = _clone_context(best)
                    probe[name] = q
                    if try_candidate(probe, adapt=is_size or bool(scalar_eqs)) or (
                        not is_size and try_candidate(probe, adapt=True)
                    ):
                        shrunk_var = True
                        improved = True
                        break
                if shrunk_var:
                    continue
                # Binary search between 0 and current val
                lo_v = 0
                hi_v = abs(val)
                sign = 1 if val > 0 else -1
                while lo_v + 1 < hi_v and steps < max_steps:
                    mid = (lo_v + hi_v) // 2
                    probe = _clone_context(best)
                    probe[name] = sign * mid
                    if try_candidate(probe, adapt=is_size or bool(scalar_eqs)) or (
                        not is_size and try_candidate(probe, adapt=True)
                    ):
                        hi_v = mid
                        improved = True
                    else:
                        lo_v = mid
            elif isinstance(val, Fraction):
                for q in _shrink_real_candidates(val):
                    if steps >= max_steps:
                        break
                    probe = _clone_context(best)
                    probe[name] = q
                    if try_candidate(probe, adapt=bool(scalar_eqs)):
                        improved = True
                        break
            elif isinstance(val, bool) and val:
                probe = _clone_context(best)
                probe[name] = False
                if try_candidate(probe, adapt=False):
                    improved = True
            elif isinstance(val, Table) and isinstance(base, FnType):
                if shrink_table_entries(val, [], name, base.codomain):
                    improved = True

        # Pass 2: coupled shift of integer variables toward 0 (handles lo < hi, a == b + 1)
        if not improved and steps < max_steps:
            int_vars = [
                (name, sort)
                for name, sort in ordered
                if isinstance(best[name], int) and not isinstance(best[name], bool)
            ]
            # Try shifting all non-size positive int variables down together
            pos_vars = [
                name
                for name, _ in int_vars
                if best[name] > 0 and name not in sizes
            ]
            if len(pos_vars) >= 2:
                max_delta = min(best[name] for name in pos_vars)
                lo_d = 0
                hi_d = max_delta
                # First try full shift by max_delta
                probe = _clone_context(best)
                for name in pos_vars:
                    probe[name] = best[name] - max_delta
                if try_candidate(probe, adapt=bool(scalar_eqs)):
                    improved = True
                else:
                    while lo_d + 1 < hi_d and steps < max_steps:
                        mid = (lo_d + hi_d + 1) // 2
                        probe = _clone_context(best)
                        for name in pos_vars:
                            probe[name] = best[name] - mid
                        if try_candidate(probe, adapt=bool(scalar_eqs)):
                            improved = True
                            break
                        hi_d = mid - 1
            # Try shrinking pairs of integer variables together by equal delta
            if not improved and 2 <= len(int_vars) <= 8:
                for i in range(len(int_vars)):
                    if improved or steps >= max_steps:
                        break
                    n1, s1 = int_vars[i]
                    v1 = best[n1]
                    for j in range(i + 1, len(int_vars)):
                        if improved or steps >= max_steps:
                            break
                        n2, s2 = int_vars[j]
                        v2 = best[n2]
                        if v1 > 0 and v2 > 0:
                            delta = min(v1, v2)
                            for d in (delta, max(1, delta // 2), 1):
                                probe = _clone_context(best)
                                probe[n1] = v1 - d
                                probe[n2] = v2 - d
                                need_adapt = (n1 in sizes) or (n2 in sizes) or bool(scalar_eqs)
                                if try_candidate(probe, adapt=need_adapt):
                                    improved = True
                                    break
                        elif v1 < 0 and v2 < 0:
                            delta = min(-v1, -v2)
                            for d in (delta, max(1, delta // 2), 1):
                                probe = _clone_context(best)
                                probe[n1] = v1 + d
                                probe[n2] = v2 + d
                                if try_candidate(probe, adapt=bool(scalar_eqs)):
                                    improved = True
                                    break

    return best, steps


def shrink_counterexample(
    claim_fn: Claim,
    witness: Mapping[str, Any],
    *,
    max_steps: int = 500,
) -> dict[str, Any]:
    """Delta-shrink ``witness`` toward zero/minimum array lengths while keeping it a counterexample.

    Raises :class:`TypeError` if ``claim_fn`` is not a :class:`~lanky.theory.Claim`,
    or :class:`ValueError` if ``witness`` does not satisfy the hypotheses and violate
    the claim's goal.
    """
    claim = _require_claim(claim_fn)
    variables = claim.variables
    hypotheses = [prop for _, prop in claim.hypotheses]
    goal = claim.goal
    ctx = _normalize_witness(variables, witness)
    rng = random.Random(0)
    verdict = _eval_candidate(variables, hypotheses, goal, ctx, rng)
    if verdict != "FAIL":
        raise ValueError(
            f"supplied witness is not a counterexample to {claim.__name__} "
            f"(evaluation status: {verdict})"
        )
    shrunk, _steps = _shrink_context(variables, hypotheses, goal, ctx, max_steps=max_steps)
    return _describe_witness(variables, shrunk)


# }}}


# {{{ adversarial boundary fuzzer


def _boundary_pool_for_sort(
    sort: Any,
    *,
    is_size: bool,
    is_exp: bool = False,
    ast_constants: Sequence[int],
) -> list[Any]:
    """Ordered adversarial scalar boundary candidates for ``sort``."""
    base = unrefined(sort)
    if isinstance(base, Sort):
        if base.name == "Nat":
            if is_size:
                pool = list(_SIZE_NAT_BOUNDARIES)
            elif is_exp:
                pool = list(_EXP_NAT_BOUNDARIES)
            else:
                pool = list(_NAT_BOUNDARIES)
            cap = _MAX_SIZE_BOUND if is_size else (_MAX_EXP_BOUND if is_exp else None)
            for c in ast_constants:
                for neighbor in (c - 1, c, c + 1):
                    if neighbor >= 0 and (cap is None or neighbor <= cap):
                        if neighbor not in pool:
                            pool.append(neighbor)
            return pool
        if base.name == "Int":
            if is_size:
                pool = list(_SIZE_INT_BOUNDARIES)
            elif is_exp:
                pool = list(_EXP_INT_BOUNDARIES)
            else:
                pool = list(_INT_BOUNDARIES)
            cap = _MAX_SIZE_BOUND if is_size else (_MAX_EXP_BOUND if is_exp else None)
            for c in ast_constants:
                for neighbor in (c - 1, c, c + 1):
                    if cap is None or -2 <= neighbor <= cap:
                        if neighbor not in pool:
                            pool.append(neighbor)
            return pool
        if base.name == "Real":
            rpool: list[Any] = list(_REAL_BOUNDARIES)
            for c in ast_constants:
                for neighbor in (c - 1, c, c + 1):
                    frac = Fraction(neighbor)
                    if frac not in rpool:
                        rpool.append(frac)
            return rpool
        if base.name in ("Bool", "Prop"):
            return [False, True]
        if base.name == "Complex":
            return list(_COMPLEX_BOUNDARIES)
    return [0, 1]


def _make_boundary_table(
    sort: FnType,
    context: dict[str, Any],
    name: str,
    pattern: str,
    rng: random.Random,
) -> Table | None:
    """Build a structured adversarial Table for ``Fn[Fin[bound], codomain]``."""
    dom = unrefined(sort.domain)
    if not isinstance(dom, FinType):
        return None
    try:
        bound = int(evaluate(dom.bound, context))
    except Exception:  # noqa: BLE001
        return None
    if bound < 0 or bound > 64:
        return None
    if bound == 0:
        return Table([], name=name, codomain=sort.codomain)
    cod = unrefined(sort.codomain)
    if isinstance(cod, FnType):
        rows: list[Any] = []
        for _ in range(bound):
            row = _make_boundary_table(cod, context, "a family", pattern, rng)
            if row is None:
                return None
            rows.append(row)
        return Table(rows, name=name, codomain=sort.codomain)
    if isinstance(cod, FinType):
        try:
            cbound = int(evaluate(cod.bound, context))
        except Exception:  # noqa: BLE001
            return None
        if cbound <= 0:
            return None
        if pattern == "zeros":
            vals = [0] * bound
        elif pattern == "ones":
            vals = [min(1, cbound - 1)] * bound
        elif pattern == "inc":
            vals = [i % cbound for i in range(bound)]
        elif pattern == "max":
            vals = [cbound - 1] * bound
        else:
            vals = [rng.randrange(cbound) for _ in range(bound)]
        return Table(vals, name=name, codomain=sort.codomain)
    if isinstance(cod, Sort):
        if cod.name == "Nat":
            if pattern == "zeros":
                vals = [0] * bound
            elif pattern == "ones":
                vals = [1] * bound
            elif pattern == "inc":
                vals = list(range(bound))
            elif pattern == "dec":
                vals = list(range(bound - 1, -1, -1))
            else:
                vals = [rng.randrange(MAX_NAT + 1) for _ in range(bound)]
            return Table(vals, name=name, codomain=sort.codomain)
        if cod.name == "Int":
            if pattern == "zeros":
                vals = [0] * bound
            elif pattern == "ones":
                vals = [1] * bound
            elif pattern == "neg":
                vals = [-1] * bound
            elif pattern == "inc":
                vals = list(range(bound))
            else:
                vals = [rng.randrange(-MAX_NAT, MAX_NAT + 1) for _ in range(bound)]
            return Table(vals, name=name, codomain=sort.codomain)
        if cod.name == "Real":
            if pattern == "zeros":
                vals = [Fraction(0)] * bound
            elif pattern == "ones":
                vals = [Fraction(1)] * bound
            elif pattern == "neg":
                vals = [Fraction(-1)] * bound
            else:
                vals = [Fraction(rng.randrange(-4, 5), rng.randrange(1, 5)) for _ in range(bound)]
            return Table(vals, name=name, codomain=sort.codomain)
        if cod.name in ("Bool", "Prop"):
            vals = [pattern == "ones"] * bound if pattern in ("zeros", "ones") else [
                rng.random() < 0.5 for _ in range(bound)
            ]
            return Table(vals, name=name, codomain=sort.codomain)
    return None


def _complete_assignment(
    ordered_vars: Sequence[tuple[str, Any]],
    hypotheses: Sequence[Any],
    sorts: Mapping[str, Any],
    scalar_eqs: Mapping[str, list[Any]],
    sizes: set[str],
    partial: Mapping[str, Any],
    table_pattern: str,
    rng: random.Random,
    *,
    max_int: int = MAX_NAT,
) -> dict[str, Any] | None:
    """Fill remaining variables, solve scalar equalities, and satisfy table definitions."""
    ctx: dict[str, Any] = {}
    sampler = sort_sampler(rng, ctx)
    with exact_reading():
        for name, sort in ordered_vars:
            if name in partial:
                ctx[name] = _clone_value(partial[name])
                continue
            if name in scalar_eqs:
                ok, solved = _try_solve_scalar(name, sort, scalar_eqs[name], ctx, sampler, sizes)
                if ok:
                    ctx[name] = solved
                    continue
            base = unrefined(sort)
            if isinstance(base, FnType) and isinstance(unrefined(base.domain), FinType):
                tbl = _make_boundary_table(base, ctx, name, table_pattern, rng)
                if tbl is not None:
                    ctx[name] = tbl
                    continue
            try:
                cap = min(max_int, _MAX_SIZE_BOUND) if name in sizes else max_int
                ctx[name] = sample_value(sort, rng, ctx, name, largest_integer=cap)
            except (SkipSample, Undecided, *_GAPS, TypeError, ValueError):
                return None
        if hypotheses:
            try:
                satisfy_hypotheses(hypotheses, ctx, sorts, sampler)
            except (SkipSample, Undecided, *_GAPS, TypeError, ValueError):
                return None
    return ctx


def _generate_boundary_partials(
    ordered_vars: Sequence[tuple[str, Any]],
    sizes: set[str],
    exp_vars: set[str],
    ast_constants: Sequence[int],
    pools: Mapping[str, list[Any]],
    scalar_eqs: Mapping[str, list[Any]],
) -> Iterator[tuple[dict[str, Any], str]]:
    """Yield structured adversarial partial assignments ``(partial, table_pattern)``."""
    scalar_vars = [
        (name, sort)
        for name, sort in ordered_vars
        if not isinstance(unrefined(sort), FnType | FinType)
    ]
    independent_scalars = [
        (name, sort) for name, sort in scalar_vars if name not in scalar_eqs
    ]

    def val_for(sort: Any, target: int, *, is_size: bool, is_exp: bool = False) -> Any:
        base = unrefined(sort)
        cap = _MAX_SIZE_BOUND if is_size else (_MAX_EXP_BOUND if is_exp else None)
        if isinstance(base, Sort):
            if base.name == "Nat":
                v = max(0, target)
                return min(v, cap) if cap is not None else v
            if base.name == "Int":
                return min(max(target, -1), cap) if cap is not None else target
            if base.name == "Real":
                return Fraction(target)
            if base.name in ("Bool", "Prop"):
                return bool(target)
            if base.name == "Complex":
                return ComplexValue(Fraction(target), Fraction(0))
        return max(0, target)

    # Tier 1: Uniform anchors (all-0, all-1, all--1, all-2, lo==hi, int32 boundary)
    for anchor in (0, 1, -1, 2, 3, 2**15, 2**31 - 1):
        partial = {
            name: val_for(sort, anchor, is_size=name in sizes, is_exp=name in exp_vars)
            for name, sort in independent_scalars
        }
        for pat in ("zeros", "ones", "inc"):
            yield partial, pat

    # Tier 1b: Empty & single-element sizes with adversarial non-size values
    if sizes:
        for sz in (0, 1, 2):
            for non_sz in (0, 1, -1, 2, 2**31 - 1):
                partial = {
                    name: val_for(
                        sort,
                        sz if name in sizes else non_sz,
                        is_size=name in sizes,
                        is_exp=name in exp_vars,
                    )
                    for name, sort in independent_scalars
                }
                for pat in ("zeros", "ones", "inc"):
                    yield partial, pat

    # Tier 1c: Adjacent pairs (lo, hi) = (0, 1), (1, 0), (-1, 0), (1, 2), (2^31-1, 2^31)
    if len(independent_scalars) >= 2:
        for a, b in ((0, 1), (1, 0), (-1, 0), (0, -1), (1, 2), (2, 1), (0, 2), (2**31 - 1, 2**31)):
            partial = {}
            for idx, (name, sort) in enumerate(independent_scalars):
                partial[name] = val_for(
                    sort,
                    a if idx % 2 == 0 else b,
                    is_size=name in sizes,
                    is_exp=name in exp_vars,
                )
            yield partial, "zeros"
            yield partial, "inc"

    # Tier 2: Single-variable boundary sweep from bases 0 and 1
    for base_anchor in (0, 1):
        base_map = {
            name: val_for(sort, base_anchor, is_size=name in sizes, is_exp=name in exp_vars)
            for name, sort in independent_scalars
        }
        for name, _sort in independent_scalars:
            for cand in pools.get(name, ()):
                partial = dict(base_map)
                partial[name] = cand
                yield partial, "zeros"
                if any(isinstance(unrefined(s), FnType) for _, s in ordered_vars):
                    yield partial, "ones"

    # Tier 3: Pairwise small-boundary grid for up to 6 independent scalar variables
    if 2 <= len(independent_scalars) <= 6:
        for i in range(len(independent_scalars)):
            n1, s1 = independent_scalars[i]
            p1 = pools.get(n1, ())[:5]
            for j in range(i + 1, len(independent_scalars)):
                n2, s2 = independent_scalars[j]
                p2 = pools.get(n2, ())[:5]
                base_map = {
                    name: val_for(sort, 0, is_size=name in sizes, is_exp=name in exp_vars)
                    for name, sort in independent_scalars
                }
                for v1 in p1:
                    for v2 in p2:
                        partial = dict(base_map)
                        partial[n1] = v1
                        partial[n2] = v2
                        yield partial, "zeros"


def _diagnose_term(
    claim_name: str,
    variables: Sequence[tuple[str, Any]],
    hypotheses: Sequence[Any],
    goal: Any,
    *,
    max_trials: int = 200,
    seed: int = 0,
    shrink_steps_limit: int = 500,
) -> ClaimDiagnosis:
    """Core boundary fuzzer + delta shrinker + failure attributor on a raw term."""
    if not variables and not hypotheses and not isinstance(goal, prim.ExpressionNode):
        holds = bool(truth_value(goal, goal))
        if holds:
            return ClaimDiagnosis(
                claim_name=claim_name,
                status="NO_COUNTEREXAMPLE_FOUND",
                summary=f"{claim_name}: constant True; no counterexample exists",
                trials=1,
                valid_trials=1,
            )
        violated = ViolatedSubexpr(expr=render(goal), term=goal)
        return ClaimDiagnosis(
            claim_name=claim_name,
            status="COUNTEREXAMPLE_FOUND",
            minimal_witness={},
            raw_witness={},
            violated_subexpr=violated,
            summary=f"{claim_name}: constant False violates {violated.format()}",
            trials=1,
            valid_trials=1,
        )

    rng = random.Random(seed)
    ordered = sampling_order(variables)
    sorts = dict(ordered)
    sizes, depth = walk_shape(ordered, hypotheses, goal)
    exp_vars = _extract_exponent_vars([*hypotheses, goal])
    ast_constants = _extract_int_constants([*hypotheses, goal])
    scalar_eqs = _extract_scalar_equalities(hypotheses, sorts)
    pools = {
        name: _boundary_pool_for_sort(
            sort,
            is_size=name in sizes,
            is_exp=name in exp_vars,
            ast_constants=ast_constants,
        )
        for name, sort in ordered
    }
    max_size_draw = min(_MAX_SIZE_BOUND, max(2, int(256 ** (1 / depth)))) if depth else MAX_NAT

    trials = 0
    valid_trials = 0
    undecided_trials = 0
    seen: set[str] = set()

    def test_context(ctx: dict[str, Any]) -> ClaimDiagnosis | None:
        nonlocal trials, valid_trials, undecided_trials
        key = repr(_describe_witness(ordered, ctx))
        if key in seen:
            return None
        seen.add(key)
        trials += 1
        verdict = _eval_candidate(ordered, hypotheses, goal, ctx, rng)
        if verdict == "INVALID":
            return None
        if verdict == "UNDECIDED":
            undecided_trials += 1
            return None
        valid_trials += 1
        if verdict == "FAIL":
            raw_desc = _describe_witness(variables, ctx)
            shrunk_ctx, s_steps = _shrink_context(
                variables, hypotheses, goal, ctx, max_steps=shrink_steps_limit, seed=seed
            )
            min_desc = _describe_witness(variables, shrunk_ctx)
            with exact_reading():
                violated = _attribute_violation(goal, shrunk_ctx, sort_sampler(rng, shrunk_ctx))
            at_part = f" (at {_fmt_assignment(violated.point)})" if violated.point else ""
            witness_str = _fmt_assignment(min_desc) if min_desc else "{}"
            summary = f"Counterexample {witness_str}{at_part} violates {violated.format()}"
            return ClaimDiagnosis(
                claim_name=claim_name,
                status="COUNTEREXAMPLE_FOUND",
                minimal_witness=min_desc,
                raw_witness=raw_desc,
                violated_subexpr=violated,
                summary=summary,
                trials=trials,
                valid_trials=valid_trials,
                undecided_trials=undecided_trials,
                shrink_steps=s_steps,
            )
        return None

    # Phase 1: Structured adversarial boundary probes
    boundary_budget = max(max_trials * 2, 100)
    for partial, pattern in _generate_boundary_partials(
        ordered, sizes, exp_vars, ast_constants, pools, scalar_eqs
    ):
        if trials >= boundary_budget and valid_trials >= max_trials:
            break
        ctx = _complete_assignment(
            ordered, hypotheses, sorts, scalar_eqs, sizes, partial, pattern, rng,
            max_int=max_size_draw,
        )
        if ctx is None:
            continue
        found = test_context(ctx)
        if found is not None:
            return found

    # Phase 2: Randomized trials (mixing boundary-pool picks and standard sampling)
    random_budget = max_trials * REJECTION_FACTOR
    for step in range(random_budget):
        if valid_trials >= max_trials:
            break
        partial = {}
        if step % 3 == 0:
            # Boundary-biased random draw
            for name, sort in ordered:
                if name in scalar_eqs:
                    continue
                if not isinstance(unrefined(sort), FnType | FinType):
                    pool = pools.get(name)
                    if pool:
                        partial[name] = rng.choice(pool)
        pattern = rng.choice(("rand", "zeros", "ones", "inc"))
        ctx = _complete_assignment(
            ordered, hypotheses, sorts, scalar_eqs, sizes, partial, pattern, rng,
            max_int=max_size_draw,
        )
        if ctx is None:
            continue
        found = test_context(ctx)
        if found is not None:
            return found

    if valid_trials == 0:
        return ClaimDiagnosis(
            claim_name=claim_name,
            status="HYPOTHESIS_UNSATISFIABLE",
            minimal_witness=None,
            violated_subexpr=None,
            summary=(
                f"No assignment satisfied the hypotheses of {claim_name} "
                f"across {trials} trials"
            ),
            trials=trials,
            valid_trials=0,
            undecided_trials=undecided_trials,
        )

    return ClaimDiagnosis(
        claim_name=claim_name,
        status="NO_COUNTEREXAMPLE_FOUND",
        minimal_witness=None,
        violated_subexpr=None,
        summary=(
            f"No counterexample found for {claim_name} across "
            f"{valid_trials} valid trials ({trials} probes)"
        ),
        trials=trials,
        valid_trials=valid_trials,
        undecided_trials=undecided_trials,
    )


def diagnose_claim(
    claim_fn: Claim,
    *,
    max_trials: int = 200,
    seed: int = 0,
) -> ClaimDiagnosis:
    """Adversarially fuzz ``claim_fn``, delta-shrink any counterexample, and attribute failure."""
    claim = _require_claim(claim_fn)
    return _diagnose_term(
        claim.__name__,
        claim.variables,
        [prop for _, prop in claim.hypotheses],
        claim.goal,
        max_trials=max_trials,
        seed=seed,
    )


# }}}


# {{{ automatic arithmetic-safety obligation synthesizer


def _is_nonzero_literal(expr: Any) -> bool:
    if isinstance(expr, bool):
        return False
    if isinstance(expr, Fraction):
        return expr != 0
    if isinstance(expr, Integral):
        return int(expr) != 0
    if isinstance(expr, float):
        return expr != 0.0 and not math.isnan(expr)
    return False


def _split_sum_terms(node: prim.Sum) -> tuple[list[Any], list[Any]]:
    """Split an ``Add``/``prim.Sum`` node into positive terms and subtracted magnitudes."""
    pos: list[Any] = []
    neg: list[Any] = []
    for child in node.children:
        if isinstance(child, bool):
            pos.append(child)
        elif isinstance(child, Integral) and int(child) < 0:
            neg.append(-int(child))
        elif isinstance(child, Fraction) and child < 0:
            neg.append(-child)
        elif isinstance(child, float) and child < 0:
            neg.append(-child)
        else:
            unneg = negated_product(child, allow_trailing=True)
            if unneg is not None:
                neg.append(unneg)
            elif (
                isinstance(child, prim.Product)
                and len(child.children) >= 2
                and isinstance(child.children[0], Integral)
                and not isinstance(child.children[0], bool)
                and int(child.children[0]) < 0
            ):
                coeff = -int(child.children[0])
                rest = child.children[1:]
                mag = rest[0] if len(rest) == 1 else prim.Product(rest)
                neg.append(mag if coeff == 1 else prim.Product((coeff, mag)))
            else:
                pos.append(child)
    return pos, neg


def _sum_of(terms: Sequence[Any]) -> Any:
    if not terms:
        return 0
    acc = terms[0]
    for item in terms[1:]:
        acc = acc + item
    return acc


def _is_symmetric_abs_diff(node: Extremum) -> bool:
    """Whether ``max(a - b, b - a)`` is the signed absolute-difference idiom ``|a - b|``."""
    if node.function != "max" or len(node.arguments) != 2:
        return False
    left, right = node.arguments
    if isinstance(left, prim.Sum) and isinstance(right, prim.Sum):
        lp, ln = _split_sum_terms(left)
        rp, rn = _split_sum_terms(right)
        if lp and ln and rp and rn:
            if structurally_equal(_sum_of(lp), _sum_of(rn)) and structurally_equal(
                _sum_of(ln), _sum_of(rp)
            ):
                return True
    fl = affine_int(left)
    fr = affine_int(right)
    if fl is not None and fr is not None:
        nl = {k: v for k, v in fl.items() if v}
        nr = {k: -v for k, v in fr.items() if v}
        if nl and nl == nr:
            return True
    return False


def _is_nat_sort(sort: Any) -> bool:
    base = unrefined(sort)
    if isinstance(base, FinType):
        return True
    return isinstance(base, Sort) and base.name == "Nat"


def _is_nat_expr(expr: Any, env: Mapping[str, Any]) -> bool:
    """Whether ``expr`` is composed exclusively of non-negative (``Nat``/``Fin``) quantities."""
    if isinstance(expr, bool):
        return False
    if isinstance(expr, Integral):
        return int(expr) >= 0
    if isinstance(expr, prim.Variable):
        sort = env.get(expr.name)
        return sort is not None and _is_nat_sort(sort)
    spine = application_spine(expr)
    if spine is not None:
        fname, args = spine
        cur = env.get(fname)
        for _ in args:
            cur = unrefined(cur)
            if not isinstance(cur, FnType):
                return False
            cur = cur.codomain
        return cur is not None and _is_nat_sort(cur)
    if isinstance(expr, prim.Product):
        return all(_is_nat_expr(c, env) for c in expr.children)
    if isinstance(expr, prim.Power):
        return _is_nat_expr(expr.base, env) and _is_nat_expr(expr.exponent, env)
    if isinstance(expr, prim.FloorDiv | prim.Remainder):
        return _is_nat_expr(expr.numerator, env) and _is_nat_expr(expr.denominator, env)
    if isinstance(expr, prim.Sum):
        pos, neg = _split_sum_terms(expr)
        return all(_is_nat_expr(c, env) for c in pos) and all(_is_nat_expr(c, env) for c in neg)
    if isinstance(expr, Extremum):
        return all(_is_nat_expr(c, env) for c in expr.arguments)
    if isinstance(expr, Abs):
        return True
    if isinstance(expr, Sum):
        inner_env = {**env, **{v.name: d for v, d in expr.binders}}
        return _is_nat_expr(expr.body, inner_env)
    return False


def _conjoin_terms(props: Sequence[Any]) -> Any:
    items = [p for p in props if p is not None and p is not True]
    if not items:
        return None
    if len(items) == 1:
        return items[0]
    return LogicalAnd(tuple(items))


def _disjuncts(expr: Any) -> list[Any]:
    if isinstance(expr, prim.LogicalOr):
        out: list[Any] = []
        for child in expr.children:
            out.extend(_disjuncts(child))
        return out
    return [expr]


def _contains_divisor(expr: Any, divisor: Any) -> bool:
    """Whether ``expr`` divides/modulos by an expression structurally equal to ``divisor``."""
    stack = [expr]
    while stack:
        node = stack.pop()
        if isinstance(node, prim.FloorDiv | prim.Remainder | prim.Quotient):
            if structurally_equal(node.denominator, divisor):
                return True
        if isinstance(node, Forall | Exists | Sum):
            stack.extend(p for p in (node.guard, node.body) if p is not None)
        elif isinstance(node, prim.ExpressionNode):
            stack.extend(init_args(node))
        elif isinstance(node, tuple | list):
            stack.extend(node)
    return False


def _contains_node(expr: Any, target: Any) -> bool:
    stack = [expr]
    while stack:
        node = stack.pop()
        if structurally_equal(node, target):
            return True
        if isinstance(node, Forall | Exists | Sum):
            stack.extend(p for p in (node.guard, node.body) if p is not None)
        elif isinstance(node, prim.ExpressionNode):
            stack.extend(init_args(node))
        elif isinstance(node, tuple | list):
            stack.extend(node)
    return False


def _wrap_obligation_term(
    variables: Sequence[tuple[str, Any]],
    top_hyps: Sequence[Any],
    scopes: Sequence[tuple[tuple[tuple[Var, Any], ...], list[Any]]],
    path_guards: Sequence[Any],
    condition: Any,
) -> Any:
    """Wrap ``condition`` in its enclosing quantifier scopes and parent claim hypotheses."""
    inner = condition
    trailing = list(path_guards)
    if scopes:
        for idx in range(len(scopes) - 1, -1, -1):
            binders, guards = scopes[idx]
            combined = [*guards, *trailing] if idx == len(scopes) - 1 else list(guards)
            inner = Forall(binders, inner, _conjoin_terms(combined))
        trailing = []
    top_binders = tuple((Var(name), sort) for name, sort in variables)
    top_guard = _conjoin_terms([*top_hyps, *trailing])
    return Forall(top_binders, inner, top_guard)


def _comparison_ge(lhs: Any, rhs: Any) -> Any:
    if (
        isinstance(lhs, Integral)
        and not isinstance(lhs, bool)
        and isinstance(rhs, Integral)
        and not isinstance(rhs, bool)
    ):
        return int(lhs) >= int(rhs)
    return Comparison(lhs, ">=", rhs)


def _comparison_ne(lhs: Any, rhs: Any) -> Any:
    if (
        isinstance(lhs, Integral)
        and not isinstance(lhs, bool)
        and isinstance(rhs, Integral)
        and not isinstance(rhs, bool)
    ):
        return int(lhs) != int(rhs)
    return Comparison(lhs, "!=", rhs)


def _comparison_lt(lhs: Any, rhs: Any) -> Any:
    if (
        isinstance(lhs, Integral)
        and not isinstance(lhs, bool)
        and isinstance(rhs, Integral)
        and not isinstance(rhs, bool)
    ):
        return int(lhs) < int(rhs)
    return Comparison(lhs, "<", rhs)


def _bounds_condition(idx: Any, bound: Any) -> Any | None:
    """Build ``(0 <= idx) & (idx < bound)``, returning ``None`` if statically satisfied."""
    if isinstance(idx, Integral) and not isinstance(idx, bool):
        i_val = int(idx)
        if i_val < 0:
            return Comparison(idx, ">=", 0)
        if isinstance(bound, Integral) and not isinstance(bound, bool):
            return None if i_val < int(bound) else Comparison(idx, "<", bound)
        return Comparison(idx, "<", bound)
    lo = Comparison(idx, ">=", 0)
    hi = Comparison(idx, "<", bound)
    return LogicalAnd((lo, hi))


def arith_safety_obligations(claim_fn: Claim) -> list[SafetyObligation]:
    """Walk ``claim_fn``'s IR and synthesize explicit arithmetic-safety obligations.

    Extracts:
    * ``nat_underflow``: ``a - b`` on ``Nat`` expressions (``a >= b``) and signed
      expressions passed into ``Nat``-indexed families (``idx >= 0``).
    * ``div_by_zero``: ``a // b``, ``a % b``, or ``a / b`` where ``b`` is not a
      nonzero numeric literal (``b != 0``).
    * ``index_oob``: family applications ``f(idx)`` where ``f`` expects ``Fin[n]``
      (``0 <= idx < n``).
    """
    claim = _require_claim(claim_fn)
    variables = claim.variables
    base_env: dict[str, Any] = dict(variables)
    all_hyp_conjuncts: list[Any] = []
    for _name, prop in claim.hypotheses:
        all_hyp_conjuncts.extend(conjuncts(prop))

    obligations: list[SafetyObligation] = []
    seen_keys: set[tuple[str, str]] = set()

    def record(
        kind: ObligationKind,
        expr_str: str,
        condition: Any,
        active_hyps: Sequence[Any],
        scopes: Sequence[tuple[tuple[tuple[Var, Any], ...], list[Any]]],
        path_guards: Sequence[Any],
    ) -> None:
        if condition is True:
            return
        term = _wrap_obligation_term(variables, active_hyps, scopes, path_guards, condition)
        cond_str = render(condition)
        dedup_key = (kind, render(term))
        if dedup_key in seen_keys:
            return
        seen_keys.add(dedup_key)
        obligations.append(
            SafetyObligation(
                kind=kind,
                expr_str=expr_str,
                condition_term=term,
                status="UNCHECKED",
                witness=None,
                condition_str=cond_str,
            )
        )

    def walk(
        node: Any,
        env: dict[str, Any],
        active_hyps: Sequence[Any],
        scopes: list[tuple[tuple[tuple[Var, Any], ...], list[Any]]],
        path_guards: list[Any],
        *,
        in_disjunction_branch: bool = False,
        skip_top_sub: bool = False,
    ) -> None:
        if node is None or isinstance(node, bool | Integral | float | Fraction | str):
            return

        # Quantifiers & finite sums: extend binder scope and walk domain, guard, body
        if isinstance(node, Forall | Exists | Sum):
            inner_env = dict(env)
            for var, dom in node.binders:
                walk_type(dom, inner_env, active_hyps, scopes, path_guards)
                inner_env[var.name] = dom
            guard_conjuncts = list(conjuncts(node.guard)) if node.guard is not None else []
            for g_idx, g_conj in enumerate(guard_conjuncts):
                other_g = [g for k, g in enumerate(guard_conjuncts) if k != g_idx]
                scopes.append((node.binders, other_g))
                walk(g_conj, inner_env, active_hyps, scopes, path_guards)
                scopes.pop()
            scopes.append((node.binders, guard_conjuncts))
            walk(node.body, inner_env, active_hyps, scopes, path_guards)
            scopes.pop()
            return

        # Logical disjunction: each branch may assume the negation of sibling branches
        if isinstance(node, prim.LogicalOr):
            branches = _disjuncts(node)
            for b_idx, branch in enumerate(branches):
                neg_others = [LogicalNot(other) for k, other in enumerate(branches) if k != b_idx]
                walk(
                    branch,
                    env,
                    active_hyps,
                    scopes,
                    [*path_guards, *neg_others],
                    in_disjunction_branch=True,
                )
            return

        # Logical conjunction: inside a disjunction branch, earlier conjuncts guard later ones
        if isinstance(node, prim.LogicalAnd):
            parts = list(conjuncts(node))
            branch_guards = list(path_guards)
            for part in parts:
                walk(
                    part,
                    env,
                    active_hyps,
                    scopes,
                    branch_guards,
                    in_disjunction_branch=in_disjunction_branch,
                )
                if in_disjunction_branch:
                    branch_guards = [*branch_guards, part]
            return

        # Symmetric absolute-difference idiom: max(a - b, b - a)
        if isinstance(node, Extremum) and _is_symmetric_abs_diff(node):
            for child in node.arguments:
                walk(child, env, active_hyps, scopes, path_guards, skip_top_sub=True)
            return

        # Absolute value: abs(a - b) is signed difference, still inspect inner operands
        if isinstance(node, Abs):
            walk(node.operand, env, active_hyps, scopes, path_guards, skip_top_sub=True)
            return

        # Division / remainder by zero
        if isinstance(node, prim.FloorDiv | prim.Remainder | prim.Quotient):
            den = node.denominator
            if not _is_nonzero_literal(den):
                filtered_hyps = [h for h in active_hyps if not _contains_divisor(h, den)]
                record(
                    "div_by_zero",
                    render(node),
                    _comparison_ne(den, 0),
                    filtered_hyps,
                    scopes,
                    path_guards,
                )
            walk(node.numerator, env, active_hyps, scopes, path_guards)
            walk(den, env, active_hyps, scopes, path_guards)
            return

        # Family / array application: check Fin[n] and Nat index bounds
        spine = application_spine(node)
        if spine is not None:
            fname, args = spine
            cur = env.get(fname)
            for idx_arg in args:
                cur = unrefined(cur)
                if not isinstance(cur, FnType):
                    break
                dom = unrefined(cur.domain)
                if isinstance(dom, FinType):
                    cond = _bounds_condition(idx_arg, dom.bound)
                    if cond is not None:
                        filtered_hyps = [h for h in active_hyps if not _contains_node(h, node)]
                        record(
                            "index_oob",
                            render(node),
                            cond,
                            filtered_hyps,
                            scopes,
                            path_guards,
                        )
                elif isinstance(dom, Sort) and dom.name == "Nat":
                    if not _is_nat_expr(idx_arg, env) or (
                        isinstance(idx_arg, prim.Sum) and bool(_split_sum_terms(idx_arg)[1])
                    ):
                        filtered_hyps = [h for h in active_hyps if not _contains_node(h, node)]
                        record(
                            "nat_underflow",
                            render(node),
                            _comparison_ge(idx_arg, 0),
                            filtered_hyps,
                            scopes,
                            path_guards,
                        )
                cur = cur.codomain
            for idx_arg in args:
                walk(idx_arg, env, active_hyps, scopes, path_guards)
            return

        # Nat subtraction underflow: a - b where both a and b are Nat expressions
        if isinstance(node, prim.Sum):
            pos, neg = _split_sum_terms(node)
            if not skip_top_sub and neg:
                if all(_is_nat_expr(c, env) for c in pos) and all(
                    _is_nat_expr(c, env) for c in neg
                ):
                    lhs = _sum_of(pos)
                    rhs = _sum_of(neg)
                    cond = _comparison_ge(lhs, rhs)
                    if cond is not True:
                        record(
                            "nat_underflow",
                            render(node),
                            cond,
                            active_hyps,
                            scopes,
                            path_guards,
                        )
            for child in pos:
                walk(child, env, active_hyps, scopes, path_guards)
            for child in neg:
                walk(child, env, active_hyps, scopes, path_guards)
            return

        if isinstance(node, prim.ExpressionNode):
            for child in init_args(node):
                if isinstance(child, tuple | list):
                    for item in child:
                        walk(item, env, active_hyps, scopes, path_guards)
                else:
                    walk(child, env, active_hyps, scopes, path_guards)

    def walk_type(
        sort: Any,
        env: dict[str, Any],
        active_hyps: Sequence[Any],
        scopes: list[tuple[tuple[tuple[Var, Any], ...], list[Any]]],
        path_guards: list[Any],
    ) -> None:
        if isinstance(sort, Refined):
            walk_type(sort.base, env, active_hyps, scopes, path_guards)
            for prop in sort.props:
                walk(prop, env, active_hyps, scopes, path_guards)
        elif isinstance(sort, FinType):
            walk(sort.bound, env, active_hyps, scopes, path_guards)
        elif isinstance(sort, FnType):
            walk_type(sort.domain, env, active_hyps, scopes, path_guards)
            walk_type(sort.codomain, env, active_hyps, scopes, path_guards)

    # 1. Variable sorts (e.g., Fin[m - 1] bounds)
    for _name, sort in variables:
        walk_type(sort, base_env, all_hyp_conjuncts, [], [])

    # 2. Hypotheses (each conjunct checked under all OTHER hypothesis conjuncts)
    for h_idx, h_conj in enumerate(all_hyp_conjuncts):
        other_hyps = [c for k, c in enumerate(all_hyp_conjuncts) if k != h_idx]
        walk(h_conj, base_env, other_hyps, [], [])

    # 3. Goal (checked under all hypotheses)
    walk(claim.goal, base_env, all_hyp_conjuncts, [], [])

    return obligations


def _verify_obligation_with_lean(
    claim: Claim,
    obligation: SafetyObligation,
    index: int,
) -> tuple[ObligationStatus, dict[str, Any] | None, str]:
    """Offer a synthesized safety obligation to registered kernel (Lean) oracles."""
    from lanky.ledger import Fact, Status
    from lanky.plugins import LeanSessionOracle, oracle_availability, registry

    fact = Fact(
        id=f"safety:{claim.module}.{claim.qualname}#{index}",
        kind="safety-obligation",
        statement=f"{obligation.kind} safety of {obligation.expr_str}: {obligation.condition_str}",
        term=obligation.condition_term,
        status=Status.ASSUMED,
        owner=f"{claim.qualname}[{obligation.kind}:{index}]",
    )

    lean_reason = ""
    for oracle in registry.sorted_oracles():
        if not isinstance(oracle, LeanSessionOracle) and oracle.trust_class() != "kernel":
            continue
        available, reason = oracle_availability(oracle)
        if not available:
            lean_reason = lean_reason or f"{oracle.name} unavailable: {reason}"
            continue
        try:
            if not oracle.can_establish(fact):
                continue
            result = oracle.establish(fact)
        except Exception as exc:  # noqa: BLE001
            lean_reason = f"{oracle.name} raised {type(exc).__name__}: {exc}"
            continue
        if result is None:
            continue
        if result.status is Status.PROVED:
            return "PROVED", None, f"proved by {oracle.name}"
        if result.status is Status.REFUTED:
            return (
                "VIOLATED",
                result.provenance.get("counterexample"),
                str(result.provenance.get("reason") or f"refuted by {oracle.name}"),
            )
        lean_reason = str(result.provenance.get("lean_reason") or f"{oracle.name} could not decide")
    return "SAFE", None, f"fuzzed safe; {lean_reason}" if lean_reason else "fuzzed safe"


def check_arith_safety(
    claim_fn: Claim,
    *,
    verify_lean: bool = False,
    max_trials: int = 200,
    seed: int = 0,
) -> ArithSafetyReport:
    """Synthesize and check all arithmetic-safety obligations for ``claim_fn``.

    Each extracted obligation is first tested with boundary fuzzing and delta
    shrinking. When ``verify_lean=True``, obligations that pass fuzzing are also
    submitted to the registered Lean kernel oracle via :data:`lanky.plugins.registry`.
    """
    claim = _require_claim(claim_fn)
    raw_obligations = arith_safety_obligations(claim)
    checked: list[SafetyObligation] = []
    violations: list[SafetyObligation] = []

    for index, ob in enumerate(raw_obligations):
        term = ob.condition_term
        if isinstance(term, Forall):
            ob_vars = tuple((var.name, sort) for var, sort in term.binders)
            ob_hyps = list(conjuncts(term.guard)) if term.guard is not None else []
            ob_goal = term.body
        else:
            ob_vars = ()
            ob_hyps = []
            ob_goal = term

        diag = _diagnose_term(
            f"{claim.__name__}:{ob.kind}:{ob.expr_str}",
            ob_vars,
            ob_hyps,
            ob_goal,
            max_trials=max_trials,
            seed=seed,
        )

        if diag.status == "COUNTEREXAMPLE_FOUND":
            witness = dict(diag.minimal_witness or {})
            if diag.violated_subexpr and diag.violated_subexpr.point:
                for k, v in diag.violated_subexpr.point.items():
                    witness.setdefault(k, v)
            final_ob = SafetyObligation(
                kind=ob.kind,
                expr_str=ob.expr_str,
                condition_term=ob.condition_term,
                status="VIOLATED",
                witness=witness,
                condition_str=ob.condition_str,
                detail=diag.summary,
            )
            checked.append(final_ob)
            violations.append(final_ob)
        elif diag.status == "HYPOTHESIS_UNSATISFIABLE":
            final_ob = SafetyObligation(
                kind=ob.kind,
                expr_str=ob.expr_str,
                condition_term=ob.condition_term,
                status="UNSATISFIABLE",
                witness=None,
                condition_str=ob.condition_str,
                detail=diag.summary,
            )
            checked.append(final_ob)
        else:
            status: ObligationStatus = "SAFE"
            witness = None
            detail = diag.summary
            if verify_lean:
                status, witness, detail = _verify_obligation_with_lean(claim, ob, index)
            final_ob = SafetyObligation(
                kind=ob.kind,
                expr_str=ob.expr_str,
                condition_term=ob.condition_term,
                status=status,
                witness=witness,
                condition_str=ob.condition_str,
                detail=detail,
            )
            checked.append(final_ob)
            if status == "VIOLATED":
                violations.append(final_ob)

    ok = len(violations) == 0
    if ok:
        proved_count = sum(1 for o in checked if o.status == "PROVED")
        if proved_count:
            summary = (
                f"{claim.__name__}: 0 unguarded hazards across {len(checked)} "
                f"obligations ({proved_count} kernel-proved)"
            )
        else:
            summary = (
                f"{claim.__name__}: 0 unguarded hazards across {len(checked)} obligations"
            )
    else:
        first = violations[0]
        w_str = _fmt_assignment(first.witness) if first.witness else "{}"
        summary = (
            f"{claim.__name__}: {len(violations)} unguarded hazard(s) found "
            f"(first: {first.kind} in {first.expr_str} at {w_str})"
        )

    return ArithSafetyReport(
        claim_name=claim.__name__,
        ok=ok,
        obligations=checked,
        violations=violations,
        summary=summary,
    )


# }}}
