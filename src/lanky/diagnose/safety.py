"""Automatic arithmetic-safety obligation synthesis and verification."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from fractions import Fraction
from numbers import Integral
from typing import Any

import pymbolic.primitives as prim

from lanky._term_ops import affine_int, application_spine, negated_product, unrefined
from lanky.diagnose.core import (
    ArithSafetyReport,
    ObligationKind,
    ObligationStatus,
    SafetyObligation,
    _fmt_assignment,
    _require_claim,
)
from lanky.diagnose.fuzz import _diagnose_term
from lanky.prelude import FinType, FnType, Refined, Sort
from lanky.terms import (
    Abs,
    Comparison,
    Exists,
    Extremum,
    Forall,
    LogicalAnd,
    LogicalNot,
    Sum,
    Var,
    conjuncts,
    render,
    structurally_equal,
)
from lanky.theory import Claim
from lanky.visitor import TermVisitor, children, walk_terms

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


class _IsNatExprVisitor(TermVisitor[bool]):
    """Check whether an expression is composed exclusively of non-negative quantities."""

    def __init__(self, env: Mapping[str, Any]) -> None:
        self.env = env

    def visit(self, node: Any) -> bool:
        spine = application_spine(node)
        if spine is not None:
            fname, args = spine
            cur = self.env.get(fname)
            for _ in args:
                cur = unrefined(cur)
                if not isinstance(cur, FnType):
                    return False
                cur = cur.codomain
            return cur is not None and _is_nat_sort(cur)
        return super().visit(node)

    def visit_bool(self, node: bool) -> bool:
        return False

    def visit_int(self, node: int) -> bool:
        return node >= 0

    def visit_Var(self, node: Any) -> bool:
        sort = self.env.get(node.name)
        return sort is not None and _is_nat_sort(sort)

    def _visit_all_children(self, node: Any) -> bool:
        return all(self.visit(c) for c in children(node))

    visit_Product = _visit_all_children
    visit_Power = _visit_all_children
    visit_FloorDiv = _visit_all_children
    visit_Remainder = _visit_all_children
    visit_Extremum = _visit_all_children

    def visit_Add(self, node: prim.Sum) -> bool:
        pos, neg = _split_sum_terms(node)
        return all(self.visit(c) for c in pos) and all(self.visit(c) for c in neg)

    def visit_Abs(self, node: Abs) -> bool:
        return True

    def visit_Sum(self, node: Sum) -> bool:
        inner_env = {**self.env, **{v.name: d for v, d in node.binders}}
        return _IsNatExprVisitor(inner_env).visit(node.body)

    def generic_visit(self, node: Any) -> bool:
        return isinstance(node, Integral) and int(node) >= 0


def _is_nat_expr(expr: Any, env: Mapping[str, Any]) -> bool:
    """Whether ``expr`` is composed exclusively of non-negative (``Nat``/``Fin``) quantities."""
    return _IsNatExprVisitor(env).visit(expr)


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
    return any(
        isinstance(node, prim.FloorDiv | prim.Remainder | prim.Quotient)
        and structurally_equal(node.denominator, divisor)
        for node in walk_terms(expr)
    )


def _contains_node(expr: Any, target: Any) -> bool:
    return any(structurally_equal(node, target) for node in walk_terms(expr))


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

        for child in children(node):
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
