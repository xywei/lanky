"""The property tester: a statement is a predicate, so run it."""

from __future__ import annotations

import random
from collections.abc import Callable, Iterator
from contextlib import closing
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

import pymbolic.primitives as prim

from lanky._term_ops import application_spine as _applied
from lanky._testing_sampling import (  # noqa: F401
    _FRAC_TABLE,
    _GAPS,
    _NAMED_ASSIGNMENTS,
    DISTINCT_FLOOR,
    MAX_NAT,
    REJECTION_FACTOR,
    SAMPLED_SORTS,
    SIZE_COMBINATIONS,
    SORT_SAMPLE_POINTS,
    OpenStatement,
    PointFamily,
    SkipSample,
    Table,
    Unevaluable,
    Unsampleable,
    _describe,
    _entry_sort,
    _fraction,
    _point_key,
    _refinement_holds,
    _sample_scalar_sort,
    _sample_table,
    _shown,
    _TotalizedFamily,
    apply_at,
    in_sort,
    no_sampler,
    sample_value,
    sampling_order,
    sort_names,
    sort_sampler,
    totalized_value,
)
from lanky.prelude import FinType, FnType, Refined, Sort, SumType
from lanky.terms import (
    _OPEN,
    _POINT_COUNTER,
    _UNSET,
    Exists,
    Forall,
    LankyEvaluationMapper,
    Polarity,
    Undecided,
    UndefinedValue,
    binder_assignments,
    compile_eval,
    conjoin,
    count_walk_points,
    evaluate,
    exact_reading,
    free_names,
    render,
    sort_free_names,
    truth_value,
)
from lanky.terms import Sum as SumTerm
from lanky.visitor import TermFolder

__all__ = [
    "OpenStatement",
    "SkipSample",
    "Table",
    "TestReport",
    "Unevaluable",
    "Unsampleable",
    "apply_at",
    "check",
    "goal_unreached_reason",
    "in_sort",
    "no_sampler",
    "sample_value",
    "sampling_order",
    "statement_free_names",
    "thin_pass_reason",
    "totalized_value",
    "truth_value",
    "valid_draws",
]

#: Hard limit including actual binder points and finite-family entries.
DRAW_POINTS = 8192

# {{{ satisfying definitional hypotheses


def _definition(prop: Any) -> tuple[Any, Any] | None:
    """Read ``f(i) == e`` as the pair ``(f(i), e)``, or answer ``None``."""
    if not isinstance(prop, prim.Comparison) or prop.operator != "==":
        return None
    for left, right in ((prop.left, prop.right), (prop.right, prop.left)):
        if _applied(left) is not None:
            return left, right
    return None


#: The sorts whose variables a definitional hypothesis may assign whole: a
#: number of a field, which no index argument enumerates.
_ASSIGNED_WHOLE = ("Real", "Complex")


def _scalar_definition(prop: Any, sorts: dict[str, Any]) -> tuple[str, Any] | None:
    """Read ``x == e`` as the pair ``(x, e)`` when ``x`` is a real or complex variable."""
    if not isinstance(prop, prim.Comparison) or prop.operator != "==":
        return None
    left = prop.left
    if not isinstance(left, prim.Variable) or left.name not in sorts:
        return None
    sort = sorts[left.name]
    if not isinstance(sort, Sort) or sort.name not in _ASSIGNED_WHOLE:
        return None
    if left.name in free_names(prop.right):
        return None
    return left.name, prop.right


def _conjuncts_of(hypotheses: Any) -> list[Any]:
    """The hypotheses with each conjunction taken apart, in the order written."""
    found: list[Any] = []
    stack = list(reversed(list(hypotheses)))
    while stack:
        prop = stack.pop()
        if isinstance(prop, prim.LogicalAnd):
            stack.extend(reversed(prop.children))
        else:
            found.append(prop)
    return found


def _family_sort(sort: Any) -> Any:
    """``sort`` with the refinements of a family taken off: the family they refine."""
    inner = sort
    while isinstance(inner, Refined):
        inner = inner.base
    return inner if isinstance(inner, FnType) else sort


def _row_sort(sort: Any) -> Any:
    """What a family of ``sort`` holds at one index; ``None`` when ``sort`` is not a family."""
    family = _family_sort(sort)
    return family.codomain if isinstance(family, FnType) else None


def satisfy_hypotheses(
    hypotheses: Any,
    context: dict[str, Any],
    sorts: Any = None,
    sampler: Any = None,
) -> None:
    """Satisfy definitional hypotheses by construction where possible."""
    from lanky.terms import _EXACT

    sorts_map = dict(sorts or {})
    plan = _compile_definitions(hypotheses, sorts_map, exact=_EXACT.get())
    if plan:
        _run_definitions(plan, context, sorts_map, sampler)


# }}}


@dataclass
class TestReport:
    """What a property test found."""

    ok: bool
    counterexample: dict[str, Any] | None = None
    samples: int = 0
    valid: int = 0
    undecided: int = 0
    unsampleable: int = 0
    reason: str = ""
    skipped: list[str] = field(default_factory=list)
    goal_reached: int | None = None
    size_limits: dict[str, int] = field(default_factory=dict)
    sampled_sizes: dict[str, list[int]] = field(default_factory=dict)


class _Reach:
    """Whether the walk of a goal's quantifier got through to a point, at one draw."""

    def __init__(self) -> None:
        self.reached = False


def check(
    variables: Any,
    hypotheses: Any,
    goal: Any,
    samples: int = 200,
    seed: int = 0,
) -> TestReport:
    """Test ``goal`` under ``hypotheses`` by drawing values for ``variables``."""
    if goal is None:
        goal = True
    if not variables and not hypotheses and not isinstance(goal, prim.ExpressionNode):
        return _constant_report(goal)
    free = statement_free_names(variables, hypotheses, goal)
    if free:
        raise OpenStatement(free)
    with exact_reading():
        return _sample(variables, hypotheses, goal, samples, seed)


def statement_free_names(variables: Any, hypotheses: Any, goal: Any) -> list[str]:
    """The names a statement mentions that are not its variables and that nothing binds, sorted."""
    found: set[str] = set()
    for name, sort in variables:
        found |= sort_free_names(sort, name)
    for prop in (*hypotheses, goal):
        found |= free_names(prop)
    return sorted(found - {name for name, _ in variables})


def valid_draws(
    variables: Any, hypotheses: Any, samples: int = 200, seed: int = 0
) -> Iterator[dict[str, Any]]:
    """The draws the hypotheses admit, made as :func:`check` makes them, one context at a time."""
    rng = random.Random(seed)
    variables = sampling_order(variables)
    sorts = dict(variables)
    found = 0
    for _ in range(samples * REJECTION_FACTOR):
        if found >= samples:
            return
        context: dict[str, Any] = {}
        sampler = sort_sampler(rng, context)
        try:
            for name, sort in variables:
                context[name] = sample_value(sort, rng, context, name)
            satisfy_hypotheses(hypotheses, context, sorts, sampler)
            if not _hypotheses_hold(hypotheses, context, sampler):
                continue
        except (SkipSample, Undecided, *_GAPS):
            continue
        found += 1
        yield context


class _WalkShapeFolder(TermFolder[int]):
    """Collect free size names and maximum domain-nesting depth in a statement."""

    def __init__(self) -> None:
        self.sizes: set[str] = set()

    def combine(self, node: Any, child_results: tuple[int, ...]) -> int:
        return max(child_results, default=0)

    def visit_FinType(self, node: FinType) -> int:
        names = sort_free_names(node)
        self.sizes.update(names)
        return 1 if names else 0

    def visit_FnType(self, node: FnType) -> int:
        return self.visit(node.domain) + self.visit(node.codomain)

    def visit_Refined(self, node: Refined) -> int:
        return max(self.visit(node.base), *(self.visit(prop) for prop in node.props))

    def visit_SumType(self, node: SumType) -> int:
        return max((self.visit(piece) for piece in node.pieces), default=0)

    def _visit_binder(self, node: Forall | Exists | SumTerm) -> int:
        for _var, domain in node.binders:
            self.visit(domain)
        return len(node.binders) + max(self.visit(node.body), self.visit(node.guard))

    visit_Forall = _visit_binder
    visit_Exists = _visit_binder
    visit_Sum = _visit_binder

    def _visit_seq(self, node: tuple[Any, ...] | list[Any]) -> int:
        return max((self.visit(item) for item in node), default=0)

    visit_tuple = _visit_seq
    visit_list = _visit_seq


def walk_shape(variables: Any, hypotheses: Any, goal: Any) -> tuple[set[str], int]:
    """The free size names and the nesting depth of domains in a statement."""
    folder = _WalkShapeFolder()
    depth = max(
        [
            *(folder.visit(sort) for _, sort in variables),
            *(folder.visit(prop) for prop in hypotheses),
            folder.visit(goal),
        ],
        default=0,
    )
    return folder.sizes, depth


class _WalkLimit(Exception):
    """An unfinished property draw has consumed its visit budget."""


class _PointBudget:
    def __init__(self) -> None:
        self.remaining = DRAW_POINTS

    def step(self) -> None:
        if self.remaining == 0:
            raise _WalkLimit(
                f"the property draw exceeded {DRAW_POINTS} binder points or table entries"
            )
        self.remaining -= 1


def _sample(
    variables: Any, hypotheses: Any, goal: Any, samples: int, seed: int
) -> TestReport:
    """The draws :func:`check` describes, made and evaluated one by one."""
    budget = _PointBudget()
    with count_walk_points(budget.step):
        return _sample_draws(variables, hypotheses, goal, samples, seed, budget)


def _compile_definitions(
    hypotheses: Any, sorts: dict[str, Any], *, exact: bool = True
) -> list[tuple[Any, ...]]:
    """Pre-compile definitional hypotheses once per test run."""
    plan: list[tuple[Any, ...]] = []
    for prop in _conjuncts_of(hypotheses):
        definition = _definition(prop)
        if definition is not None:
            call, value_expr = definition
            applied = _applied(call)
            if applied is not None:
                name, idx_exprs = applied
                plan.append((
                    "def",
                    name,
                    tuple(compile_eval(e, exact=exact, polarity=Polarity.MIXED) for e in idx_exprs),
                    compile_eval(value_expr, exact=exact, polarity=Polarity.MIXED),
                    call,
                    value_expr,
                ))
            continue
        whole = _scalar_definition(prop, sorts)
        if whole is not None:
            name, value_expr = whole
            vfn = compile_eval(value_expr, exact=exact, polarity=Polarity.MIXED)
            plan.append(("scalar", name, vfn))
            continue
        if isinstance(prop, Forall) and prop.guard is None:
            definition = _definition(prop.body)
            if definition is None:
                continue
            if not all(LankyEvaluationMapper.is_exhaustive(d) for _v, d in prop.binders):
                continue
            call, value_expr = definition
            applied = _applied(call)
            if applied is None:
                continue
            name, idx_exprs = applied
            idx_fns = tuple(
                compile_eval(e, exact=exact, polarity=Polarity.MIXED) for e in idx_exprs
            )
            val_fn = compile_eval(value_expr, exact=exact, polarity=Polarity.MIXED)
            plain_fin = all(type(d) is FinType for _v, d in prop.binders)
            bfns = (
                tuple(
                    (v.name, compile_eval(d.bound, exact=exact, polarity=Polarity.MIXED))
                    for v, d in prop.binders
                )
                if plain_fin
                else None
            )
            plan.append(("forall", prop.binders, bfns, name, idx_fns, val_fn, call, value_expr))
    return plan


def _assign_compiled_def(
    name: str,
    idx_fns: tuple[Callable[[dict[str, Any], Any], Any], ...],
    val_fn: Callable[[dict[str, Any], Any], Any],
    call: Any,
    value_expr: Any,
    context: dict[str, Any],
    sorts: dict[str, Any],
) -> None:
    table = context.get(name)
    codomain = sorts.get(name)
    indices: list[int] = []
    n_idx = len(idx_fns)
    for k, ifn in enumerate(idx_fns):
        if not isinstance(table, Table):
            return
        index = int(ifn(context, None))
        if not 0 <= index < len(table):
            return
        indices.append(index)
        if k + 1 < n_idx:
            table = table.values[index]
        codomain = _row_sort(codomain)
    if isinstance(_family_sort(codomain), FnType):
        return
    value = val_fn(context, None)
    if codomain is not None and not in_sort(value, codomain, context):
        at = ", ".join(map(str, indices))
        raise SkipSample(
            f"{name}({at}) = {value!r} is outside {codomain}, so no draw "
            f"satisfies {render(call)} == {render(value_expr)} at this sort"
        )
    table[indices[-1]] = value


_DEF_IGNORED = (TypeError, ValueError, KeyError, IndexError, *_GAPS, Undecided)


def _run_forall_fin_def(
    bfns: tuple[tuple[str, Callable[[dict[str, Any], Any], Any]], ...],
    name: str,
    idx_fns: tuple[Callable[[dict[str, Any], Any], Any], ...],
    val_fn: Callable[[dict[str, Any], Any], Any],
    call: Any,
    value_expr: Any,
    context: dict[str, Any],
    sorts: dict[str, Any],
    sampler: Any,
) -> None:
    counter = _POINT_COUNTER.get()
    last = len(bfns) - 1

    def _loop(level: int) -> None:
        vname, bfn = bfns[level]
        saved = context.get(vname, _UNSET)
        try:
            n = int(bfn(context, sampler))
            for pt in range(n):
                if counter is not None:
                    counter()
                context[vname] = pt
                if level == last:
                    try:
                        _assign_compiled_def(
                            name, idx_fns, val_fn, call, value_expr, context, sorts
                        )
                    except _DEF_IGNORED:
                        pass
                else:
                    _loop(level + 1)
        finally:
            if saved is _UNSET:
                context.pop(vname, None)
            else:
                context[vname] = saved

    _loop(0)


def _run_definitions(
    plan: list[tuple[Any, ...]],
    context: dict[str, Any],
    sorts: dict[str, Any],
    sampler: Any,
) -> None:
    for step in plan:
        kind = step[0]
        if kind == "def":
            _, name, idx_fns, val_fn, call, value_expr = step
            try:
                _assign_compiled_def(name, idx_fns, val_fn, call, value_expr, context, sorts)
            except _DEF_IGNORED:
                pass
        elif kind == "scalar":
            _, name, val_fn = step
            try:
                value = val_fn(context, None)
                if not in_sort(value, sorts[name], context):
                    raise SkipSample(f"{name} = {value!r} is outside {sorts[name]}")
                context[name] = value
            except _DEF_IGNORED:
                pass
        else:
            _, binders, bfns, name, idx_fns, val_fn, call, value_expr = step
            if bfns is not None:
                try:
                    _run_forall_fin_def(
                        bfns, name, idx_fns, val_fn, call, value_expr, context, sorts, sampler
                    )
                except (Undecided, *_GAPS, TypeError):
                    continue
            else:
                try:
                    for _ in binder_assignments(binders, context, sampler):
                        try:
                            _assign_compiled_def(
                                name, idx_fns, val_fn, call, value_expr, context, sorts
                            )
                        except _DEF_IGNORED:
                            pass
                except (Undecided, *_GAPS, TypeError):
                    continue


def _hypotheses_hold_compiled(
    compiled: tuple[tuple[Any, Callable[[dict[str, Any], Any], Any]], ...],
    context: dict[str, Any],
    sampler: Any,
) -> bool:
    pending: Exception | None = None
    for h, fn in compiled:
        try:
            val = fn(context, sampler)
            if type(val) is not bool:
                val = truth_value(val, h)
            if not val:
                return False
        except _OPEN as exc:
            if pending is None:
                pending = exc
    if pending is not None:
        raise pending
    return True


def _make_goal_checker(
    goal: Any,
) -> Callable[[dict[str, Any], Any, _Reach], tuple[bool, dict[str, Any], Any]]:
    """Pre-compile fast passing-draw checker for ``goal``; falls back to ``_falsify`` on failure."""
    if isinstance(goal, Forall):
        if all(type(d) is FinType for _v, d in goal.binders):
            bound_fns = tuple(
                (v.name, compile_eval(d.bound, exact=True, polarity=Polarity.MIXED))
                for v, d in goal.binders
            )
            guard_node = goal.guard
            guard_fn = (
                None
                if guard_node is None
                else compile_eval(guard_node, exact=True, polarity=Polarity.NEGATIVE)
            )
            body_node = goal.body
            body_fn = compile_eval(body_node, exact=True, polarity=Polarity.POSITIVE)
            if not bound_fns:
                def _check0(
                    context: dict[str, Any], sampler: Any, reach: _Reach
                ) -> tuple[bool, dict[str, Any], Any]:
                    admitted: bool | Exception = True
                    if guard_fn is not None:
                        try:
                            g = guard_fn(context, sampler)
                            if type(g) is not bool:
                                g = truth_value(g, guard_node)
                            if not g:
                                return True, {}, None
                        except _OPEN as exc:
                            admitted = exc
                    if admitted is True:
                        reach.reached = True
                    b = body_fn(context, sampler)
                    if type(b) is not bool:
                        b = truth_value(b, body_node)
                    if b:
                        return True, {}, None
                    if admitted is not True:
                        raise admitted  # type: ignore[misc]
                    return _falsify(body_node, context, sampler)

                return _check0

            last = len(bound_fns) - 1

            def _check_fin(
                context: dict[str, Any], sampler: Any, reach: _Reach
            ) -> tuple[bool, dict[str, Any], Any]:
                counter = _POINT_COUNTER.get()
                pending: Exception | None = None

                def _loop(level: int) -> tuple[bool, dict[str, Any], Any] | None:
                    nonlocal pending
                    vname, bfn = bound_fns[level]
                    saved = context.get(vname, _UNSET)
                    try:
                        try:
                            n = int(bfn(context, sampler))
                        except _OPEN as exc:
                            if pending is None:
                                pending = exc
                            return None
                        for pt in range(n):
                            if counter is not None:
                                counter()
                            context[vname] = pt
                            if level == last:
                                admitted: bool | Exception = True
                                if guard_fn is not None:
                                    try:
                                        g = guard_fn(context, sampler)
                                        if type(g) is not bool:
                                            g = truth_value(g, guard_node)
                                        if not g:
                                            continue
                                    except _OPEN as exc:
                                        admitted = exc
                                if admitted is True:
                                    reach.reached = True
                                try:
                                    b = body_fn(context, sampler)
                                    if type(b) is not bool:
                                        b = truth_value(b, body_node)
                                except _OPEN as exc:
                                    if pending is None:
                                        pending = exc
                                    continue
                                if b:
                                    continue
                                if admitted is not True:
                                    if pending is None:
                                        pending = admitted  # type: ignore[assignment]
                                    continue
                                _, witness, failing = _falsify(body_node, context, sampler)
                                point = {var.name: context[var.name] for var, _ in goal.binders}
                                point.update((k, v) for k, v in witness.items() if k not in point)
                                return False, point, failing
                            else:
                                res = _loop(level + 1)
                                if res is not None:
                                    return res
                    finally:
                        if saved is _UNSET:
                            context.pop(vname, None)
                        else:
                            context[vname] = saved
                    return None

                res = _loop(0)
                if res is not None:
                    return res
                if pending is not None:
                    raise pending
                return True, {}, None

            return _check_fin
        return lambda context, sampler, reach: _falsify_universal(goal, context, sampler, reach)

    goal_fn = compile_eval(goal, exact=True, polarity=Polarity.POSITIVE)

    def _check_plain(
        context: dict[str, Any], sampler: Any, _reach: _Reach
    ) -> tuple[bool, dict[str, Any], Any]:
        val = goal_fn(context, sampler)
        holds = val if type(val) is bool else truth_value(val, goal)
        if holds:
            return True, {}, None
        return _falsify(goal, context, sampler)

    return _check_plain


def _stated_intervals(variables: Any, hypotheses: Any) -> dict[str, tuple[Fraction, Fraction]]:
    """The interval each real variable is kept in, where the hypotheses name both its ends."""
    from lanky.series_bounds import interval

    found = {}
    for name, sort in variables:
        if isinstance(sort, Sort) and sort.name == "Real":
            ends = interval(name, hypotheses)
            if ends is not None:
                found[name] = ends
    return found


def _hard_points(variables: Any, hypotheses: Any, goal: Any) -> list[Fraction]:
    """Where a bound on ``exp``, ``cos`` or ``sin`` is closest to breaking; often empty."""
    from lanky.series_bounds import hard_points, read

    if len(variables) != 1 or getattr(variables[0][1], "name", "") != "Real":
        return []
    problem = read(variables[0][0], hypotheses, goal)
    return [] if problem is None else hard_points(problem)


def _sample_draws(
    variables: Any, hypotheses: Any, goal: Any, samples: int, seed: int, budget: _PointBudget
) -> TestReport:
    rng = random.Random(seed)
    variables = sampling_order(variables)
    sorts = dict(variables)
    report = TestReport(ok=True, goal_reached=0 if isinstance(goal, Forall) else None)
    sizes, depth = walk_shape(variables, hypotheses, goal)
    maximum = int(SIZE_COMBINATIONS ** (1 / depth)) if depth else MAX_NAT
    limited = {
        name for name, sort in variables
        if name in sizes and getattr(sort.base if isinstance(sort, Refined) else sort, "name", "")
        in ("Int", "Nat") and maximum < MAX_NAT
    }
    report.size_limits = {name: maximum for name in sorted(limited)}
    reached_sizes: dict[str, set[int]] = {name: set() for name in limited}

    def exhausted(exc: _WalkLimit) -> TestReport:
        report.undecided += 1
        report.reason = str(exc) + f" after {report.valid} completed draws"
        report.skipped.append(str(exc))
        return report

    def_plan = _compile_definitions(hypotheses, sorts)
    compiled_hyps = tuple(
        (h, compile_eval(h, exact=True, polarity=Polarity.NEGATIVE)) for h in hypotheses
    )
    check_goal = _make_goal_checker(goal)
    var_specs = tuple(
        (name, sort, maximum if name in limited else MAX_NAT) for name, sort in variables
    )
    intervals = _stated_intervals(variables, hypotheses)
    hard = _hard_points(variables, hypotheses, goal)

    def draws() -> Iterator[dict[str, Any]]:
        """For each draw, the variables that are not drawn from their whole sort.

        The draws every claim gets come in full, whole numbers and simple fractions among
        them. Points between two stated ends are drawn after them, not in their place.
        """
        for point in hard:
            yield {variables[0][0]: point}
        for ends in ({}, intervals) if intervals else ({},):
            wanted = report.valid + samples
            for _ in range(samples * REJECTION_FACTOR):
                if report.valid >= wanted:
                    break
                yield {
                    name: low + (high - low) * Fraction(rng.randrange(65), 64)
                    for name, (low, high) in ends.items()
                }

    undecided_reason = ""
    unsampleable_reason = ""
    decided: dict[str, dict[str, Any]] = {}
    reached: set[str] = set()
    track_distinct = True
    for chosen in draws():
        report.samples += 1
        budget.remaining = DRAW_POINTS
        context: dict[str, Any] = {}
        sampler = sort_sampler(rng, context)
        try:
            for name, sort, max_int in var_specs:
                if name in chosen:
                    context[name] = chosen[name]
                else:
                    context[name] = sample_value(sort, rng, context, name, largest_integer=max_int)
            if def_plan:
                _run_definitions(def_plan, context, sorts, sampler)
        except _WalkLimit as exc:
            return exhausted(exc)
        except SkipSample as exc:
            if isinstance(exc, Unsampleable):
                report.unsampleable += 1
                unsampleable_reason = unsampleable_reason or str(exc)
            elif isinstance(exc, Unevaluable):
                report.undecided += 1
                undecided_reason = undecided_reason or str(exc)
            if len(report.skipped) < 3:
                report.skipped.append(str(exc))
            continue
        reach = _Reach()
        try:
            if compiled_hyps and not _hypotheses_hold_compiled(compiled_hyps, context, sampler):
                continue
            satisfied, witness, failing = check_goal(context, sampler, reach)
        except _WalkLimit as exc:
            return exhausted(exc)
        except (Undecided, *_GAPS) as exc:
            _count_reach(report, reach)
            report.undecided += 1
            if track_distinct:
                reached.add(repr({name: _describe(context[name]) for name, _ in variables}))
            undecided_reason = undecided_reason or _undecided_reason(exc)
            if len(report.skipped) < 3:
                report.skipped.append(_undecided_reason(exc))
            continue
        _count_reach(report, reach)
        report.valid += 1
        for name in limited:
            reached_sizes[name].add(context[name])
            report.sampled_sizes[name] = sorted(reached_sizes[name])
        if track_distinct:
            assignment = {name: _describe(context[name]) for name, _ in variables}
            key = repr(assignment)
            reached.add(key)
            decided.setdefault(key, assignment)
            if len(decided) > DISTINCT_FLOOR:
                track_distinct = False
        if not satisfied:
            report.ok = False
            found = {**context, **{k: v for k, v in witness.items() if k not in context}}
            report.counterexample = {k: _describe(v) for k, v in found.items()}
            report.reason = _refutation_reason(failing)
            return report
    if report.valid == 0:
        if report.undecided:
            report.reason = f"no draw could decide the statement: {undecided_reason}"
        elif report.unsampleable:
            report.reason = f"no draw could be completed: {unsampleable_reason}"
        else:
            report.reason = (
                "no draw satisfied the hypotheses, so nothing was tested"
                if hypotheses
                else "no draw could be completed"
            )
    elif report.goal_reached == 0:
        report.reason = goal_unreached_reason(goal, report.valid)
    else:
        report.reason = thin_pass_reason(
            report.valid,
            report.undecided,
            list(decided.values()),
            len(reached),
            undecided_reason,
        )
    if report.valid == 0 and limited:
        restricted = ", ".join(f"|{name}| <= {maximum}" for name in sorted(limited))
        report.reason += f" within the sampled size range {restricted}"
    return report


def thin_pass_reason(
    valid: int,
    undecided: int,
    decided: list[dict[str, Any]],
    reached: int,
    undecided_reason: str = "",
) -> str:
    """Why a pass rests on thin evidence, or ``""`` when it does not (#55)."""
    few = len(decided) < min(DISTINCT_FLOOR, reached)
    if undecided <= valid and not few:
        return ""
    named = [assignment for assignment in decided if assignment]
    where = ""
    if named and len(named) <= _NAMED_ASSIGNMENTS:
        where = ", ".join(repr(assignment) for assignment in named)
        where = where if len(named) == 1 else f"one of {where}"
    if undecided > valid:
        head = f"{undecided} draws decided nothing, more than the {valid} valid ones"
        if where:
            head += f", which are all at {where}"
    else:
        head = (
            f"its {valid} valid draws take {len(decided)} of the {reached} distinct "
            "assignments the draws that reached the statement took"
        )
        if where:
            head += f", and are all at {where}"
    lines = [f"the pass rests on thin evidence: {head}"]
    if undecided and undecided_reason:
        lines.append(f"a draw that decided nothing: {undecided_reason}")
    return "\n".join(lines)


def goal_unreached_reason(goal: Forall, valid: int) -> str:
    """Why a pass of a universal goal whose quantifier reached no point says nothing."""
    if goal.guard is not None:
        what = f"the goal's guard {render(goal.guard)} never held"
    else:
        what = "the goal's quantifier reached no point of its domain"
    return f"{what} in {valid} valid draws"


def _hypotheses_hold(hypotheses: Any, context: dict[str, Any], sampler: Any) -> bool:
    """Whether a draw satisfies the hypotheses, for certain."""
    return conjoin(
        lambda h=h: truth_value(evaluate(h, context, sampler, Polarity.NEGATIVE), h)
        for h in hypotheses
    )


def _count_reach(report: TestReport, reach: _Reach) -> None:
    """Count a draw at which the goal's quantifier got through to a point."""
    if reach.reached and report.goal_reached is not None:
        report.goal_reached += 1


def _falsify(
    goal: Any,
    context: dict[str, Any],
    sampler: Any,
    reach: _Reach | None = None,
) -> tuple[bool, dict[str, Any], Any]:
    """Evaluate ``goal``, and when it is false say at which quantified point."""
    if isinstance(goal, Forall):
        return _falsify_universal(goal, context, sampler, reach)
    if isinstance(goal, prim.LogicalAnd):
        pending: Exception | None = None
        for child in goal.children:
            try:
                holds, witness, failing = _falsify(child, context, sampler)
            except (Undecided, *_GAPS) as exc:
                if pending is None:
                    pending = exc
                continue
            if not holds:
                return False, witness, failing
        if pending is not None:
            raise pending
        return True, {}, None
    holds = truth_value(evaluate(goal, context, sampler), goal)
    return holds, {}, None if holds else goal


def _falsify_universal(
    goal: Forall,
    context: dict[str, Any],
    sampler: Any,
    reach: _Reach | None,
) -> tuple[bool, dict[str, Any], Any]:
    """:func:`_falsify` of a universal: its points one by one, read three-valued."""
    scope = dict(context)
    mapper = LankyEvaluationMapper(scope, sampler, Polarity.POSITIVE)
    pending: Exception | None = None
    try:
        with closing(mapper.guarded_assignments(goal)) as walk:
            for unsure in walk:
                if unsure is not None and not unsure.bound:
                    pending = pending or unsure.reason
                    continue
                if unsure is None and reach is not None:
                    reach.reached = True
                try:
                    holds, witness, failing = _falsify(goal.body, scope, sampler)
                except (Undecided, *_GAPS) as exc:
                    pending = pending or exc
                    continue
                if holds:
                    continue
                if unsure is not None:
                    pending = pending or unsure.reason
                    continue
                point = {var.name: scope[var.name] for var, _ in goal.binders}
                point.update((k, v) for k, v in witness.items() if k not in point)
                return False, point, failing
    except Undecided:
        if pending is None:
            raise
    if pending is not None:
        raise pending
    return True, {}, None


def _refutation_reason(failing: Any) -> str:
    """Why the goal is false at the counterexample, as a line for a report."""
    if isinstance(failing, Exists) and failing.binders:
        domains = ", ".join(f"{var.name} in {domain}" for var, domain in failing.binders)
        guard = "" if failing.guard is None else f" where {render(failing.guard)}"
        if all(LankyEvaluationMapper.is_exhaustive(domain) for _, domain in failing.binders):
            why = "because the domain is enumerated"
        else:
            why = "because the enumerated binders before the first sampled one have no point"
        return (
            f"the goal is false at this assignment: no point of {domains}{guard} "
            f"is a witness to {render(failing.body)}, and every point was tried, "
            f"{why}"
        )
    return "the goal is false at this assignment"


def _constant_report(goal: Any) -> TestReport:
    """The report for a statement that is already a concrete value."""
    if truth_value(goal, goal):
        return TestReport(ok=True, samples=1, valid=1)
    return TestReport(
        ok=False,
        counterexample={},
        samples=1,
        valid=1,
        reason=(
            "the statement is the constant False: it binds no variable and "
            "assumes nothing, so there is no assignment to blame and nothing "
            "that could make it true"
        ),
    )


def _undecided_reason(exc: Exception) -> str:
    """Why a draw decided nothing, as a line for a report."""
    if isinstance(exc, ZeroDivisionError):
        return (
            "the statement divides by zero at this draw, which Python raises on "
            "and Lean's total integer division does not, so the two readings "
            "differ here rather than the statement being false"
        )
    if isinstance(exc, UndefinedValue):
        return f"{exc}, so the two readings differ here rather than the statement being false"
    return str(exc)
