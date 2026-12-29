"""Sterbenz-aware condition scoring, E-graph candidate enumeration, and ProofIR builders.

Internal helper module for :mod:`lanky.diagnose._piecewise_synth`.
This module never imports any Lean backend.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Any

from lanky.diagnose._piecewise_types import _Box
from lanky.diagnose.cancellation import (
    CondBoundCert,
    _abs_bounds,
    _add_cond_bounds,
    _cond_more_severe,
)
from lanky.intervals.float_format import (
    _as_bounds_pair,
    _box_env,
    _enclose_node,
    _split_boxes,
)
from lanky.ir.errors import Undecided, UndefinedValue
from lanky.ir.nodes import (
    Abs,
    Add,
    Call,
    Comparison,
    Elementary,
    LogicalAnd,
    OpaqueCall,
    Power,
    Product,
    Quotient,
    Term,
    Var,
)
from lanky.ir.pretty import render, structurally_equal
from lanky.proof_ir.types import (
    AlgebraicRewrite,
    Certificate,
    Discharge,
    EvidenceTier,
    IntervalCert,
    Obligation,
    Origin,
)

if TYPE_CHECKING:
    from lanky.egraph.types import EquivalenceProof, Expr, RewriteRule


# {{{ Sterbenz-aware condition scoring


def _as_negated(node: Any) -> Any | None:
    if isinstance(node, Product) and len(node.children) >= 2:
        first = node.children[0]
        if (type(first) is int and first == -1) or (isinstance(first, Fraction) and first == -1):
            rest = node.children[1:]
            return rest[0] if len(rest) == 1 else Product(rest)
    return None


def _is_atomic_input(node: Any) -> bool:
    return isinstance(node, (Var, int, Fraction)) and not isinstance(node, bool)


def _sterbenz_pair_for_add(node: Add, box: _Box) -> tuple[Any, Any, bool] | None:
    """Return ``(u, v, opposite_sign)`` iff ``node`` is Sterbenz-exact on ``box``."""
    if len(node.children) != 2:
        return None
    c0, c1 = node.children
    neg0, neg1 = _as_negated(c0), _as_negated(c1)
    if neg1 is not None and _is_atomic_input(c0) and _is_atomic_input(neg1):
        u, v, opposite = c0, neg1, False
    elif neg0 is not None and _is_atomic_input(c1) and _is_atomic_input(neg0):
        u, v, opposite = c1, neg0, False
    elif _is_atomic_input(c0) and _is_atomic_input(c1):
        u, v, opposite = c0, c1, True
    else:
        return None

    env = _box_env(box)
    try:
        u_lo, u_hi = _as_bounds_pair(_enclose_node(u, env))
        v_lo, v_hi = _as_bounds_pair(_enclose_node(v, env))
    except (KeyError, ValueError, TypeError, ZeroDivisionError, Undecided, UndefinedValue):
        return None

    if not opposite:
        if u_lo > 0 and v_lo > 0 and v_hi <= 2 * u_lo and u_hi <= 2 * v_lo:
            return (u, v, False)
        if u_hi < 0 and v_hi < 0 and (-v_lo) <= 2 * (-u_hi) and (-u_lo) <= 2 * (-v_hi):
            return (u, v, False)
        return None
    if u_lo > 0 and v_hi < 0 and (-v_lo) <= 2 * u_lo and u_hi <= 2 * (-v_hi):
        return (u, v, True)
    if u_hi < 0 and v_lo > 0 and v_hi <= 2 * (-u_hi) and (-u_lo) <= 2 * v_lo:
        return (u, v, True)
    return None


def _effective_cond_on_box(
    expr: Any,
    box: _Box,
    max_subdivisions: int = 16,
) -> tuple[Fraction | None, Fraction, bool, tuple[tuple[Any, Any, bool], ...]]:
    """Compute Sterbenz-aware ``(cond_upper, cond_lower_min, sterbenz_exact, sterbenz_pairs)``."""
    sub_boxes = _split_boxes(dict(box), max_subdivisions)
    worst_upper: Fraction | None = Fraction(1)
    min_lower: Fraction | None = None
    sterbenz_pairs: list[tuple[Any, Any, bool]] = []
    seen_pairs: set[tuple[str, str, bool]] = set()
    used_sterbenz = False

    for sub in sub_boxes:
        sub_env = _box_env(sub)
        sub_worst_lower = Fraction(1)

        def _walk(
            node: Any,
            in_denom: bool = False,
            env: Mapping[str, Any] = sub_env,
        ) -> tuple[Fraction | None, Any]:
            nonlocal worst_upper, sub_worst_lower, used_sterbenz
            if not isinstance(node, Term) or isinstance(node, Var):
                return Fraction(1), _enclose_node(node, env)
            if isinstance(node, Add):
                c_bounds: list[tuple[Fraction, Fraction]] = []
                acc: Any = None
                for idx, ch in enumerate(node.children):
                    _, cv = _walk(ch, in_denom=in_denom, env=env)
                    if cv is None:
                        worst_upper = None
                        return None, None
                    c_bounds.append(_as_bounds_pair(cv))
                    acc = cv if idx == 0 else acc + cv
                if acc is None:
                    return Fraction(1), None
                c_lo, c_hi = _add_cond_bounds(c_bounds, _as_bounds_pair(acc))
                has_mixed = not (
                    all(lo >= 0 for lo, _ in c_bounds) or all(hi <= 0 for _, hi in c_bounds)
                )
                if has_mixed and not in_denom:
                    sp = _sterbenz_pair_for_add(node, box)
                    if sp is not None:
                        used_sterbenz = True
                        pkey = (str(sp[0]), str(sp[1]), sp[2])
                        if pkey not in seen_pairs:
                            seen_pairs.add(pkey)
                            sterbenz_pairs.append(sp)
                        return Fraction(1), acc
                if has_mixed:
                    if _cond_more_severe(c_hi, worst_upper):
                        worst_upper = c_hi
                    if c_lo > sub_worst_lower:
                        sub_worst_lower = c_lo
                return c_hi, acc
            if isinstance(node, Quotient):
                _, nv = _walk(node.numerator, in_denom=in_denom, env=env)
                d_chi, dv = _walk(node.denominator, in_denom=True, env=env)
                if dv is None:
                    worst_upper = None
                    return None, None
                d_lo, d_hi = _as_bounds_pair(dv)
                if d_lo <= 0 <= d_hi:
                    worst_upper = None
                    return None, None
                if _cond_more_severe(d_chi, worst_upper):
                    worst_upper = d_chi
                if nv is None:
                    return d_chi, None
                try:
                    return d_chi, nv / dv
                except (ZeroDivisionError, Undecided, UndefinedValue):
                    worst_upper = None
                    return None, None
            if isinstance(node, Product):
                acc = None
                for idx, ch in enumerate(node.children):
                    _, cv = _walk(ch, in_denom=in_denom, env=env)
                    if cv is None:
                        return Fraction(1), None
                    acc = cv if idx == 0 else acc * cv
                return Fraction(1), acc
            if isinstance(node, Power):
                _, bv = _walk(node.base, in_denom=in_denom, env=env)
                _, ev = _walk(node.exponent, in_denom=in_denom, env=env)
                if bv is None or ev is None:
                    return Fraction(1), None
                try:
                    from lanky.intervals.elem import power

                    return Fraction(1), power(bv, ev)
                except (ZeroDivisionError, Undecided, UndefinedValue, ValueError):
                    return Fraction(1), None
            if isinstance(node, Abs):
                c_hi, iv = _walk(node.operand, in_denom=in_denom, env=env)
                return c_hi, None if iv is None else abs(iv)
            if isinstance(node, Elementary):
                _, iv = _walk(node.argument, in_denom=in_denom, env=env)
                if iv is None:
                    return Fraction(1), None
                try:
                    from lanky.intervals.float_format import _eval_call_interval

                    val = _eval_call_interval(node.function, (iv,))
                except (ZeroDivisionError, Undecided, UndefinedValue, ValueError):
                    worst_upper = None
                    return None, None
                if node.function == "log" and isinstance(node.argument, Add):
                    a_lo, a_hi = _abs_bounds(*_as_bounds_pair(val))
                    if a_lo == 0:
                        worst_upper = None
                        return None, val
                    c_lo = max(Fraction(1), Fraction(1) / a_hi) if a_hi > 0 else Fraction(1)
                    c_hi = max(Fraction(1), Fraction(1) / a_lo)
                    if _cond_more_severe(c_hi, worst_upper):
                        worst_upper = c_hi
                    if c_lo > sub_worst_lower:
                        sub_worst_lower = c_lo
                    return c_hi, val
                return Fraction(1), val
            if isinstance(node, (Call, OpaqueCall)):
                raw_args = node.parameters if isinstance(node, Call) else node.arguments
                vals = [_walk(a, in_denom=in_denom, env=env)[1] for a in raw_args]
                if any(v is None for v in vals):
                    return Fraction(1), None
                fn_name = (
                    (node.function.name if isinstance(node.function, Var) else str(node.function))
                    if isinstance(node, Call)
                    else node.symbol.name
                )
                try:
                    from lanky.intervals.float_format import _eval_call_interval

                    return Fraction(1), _eval_call_interval(fn_name, vals)
                except (ZeroDivisionError, Undecided, UndefinedValue, ValueError):
                    return Fraction(1), None
            return Fraction(1), None

        _walk(expr)
        min_lower = sub_worst_lower if min_lower is None else min(min_lower, sub_worst_lower)

    return worst_upper, (min_lower or Fraction(1)), used_sterbenz, tuple(sterbenz_pairs)


# }}}


# {{{ E-graph saturation & candidate enumeration


@dataclass(frozen=True)
class _Candidate:
    expr: Expr
    term: Any
    proof: EquivalenceProof
    used_extra_rule: bool
    ast_size: int


def _enumerate_candidates(
    source_term: Any,
    extra_rules: Sequence[RewriteRule],
    *,
    max_iters: int,
    max_nodes: int,
) -> list[_Candidate]:
    """Saturate ``source_term`` once in :mod:`lanky.egraph` and extract distinct candidates."""
    from lanky.egraph.cancellation import CANCELLATION_RULES, CancellationCostModel
    from lanky.egraph.engine import EGraph
    from lanky.egraph.interop import from_term, to_term
    from lanky.egraph.rules import RING_RULES, _dedup_rules
    from lanky.egraph.types import AstSizeCost, ENode, OpCostModel, replay_proof

    class _NoSubCostModel(OpCostModel):
        def node_cost(
            self,
            node: ENode,
            child_costs: tuple[float, ...],
            child_depths: tuple[int, ...] = (),
        ) -> float:
            s = sum(child_costs)
            if node.op == "call" and node.value in ("expm1", "log1p"):
                return 0.5 + s
            if node.op == "call":
                return (15.0 if node.value == "cos" else 1.0) + s
            if node.op in ("sub", "neg"):
                return 50.0 + s
            if node.op in ("pow", "div"):
                return 2.0 + s
            if node.op == "elementary":
                return (12.0 if node.value in ("exp", "log") else 2.0) + s
            return self.op_cost(node.op) + s

    source_expr = from_term(source_term)
    rules = _dedup_rules(RING_RULES, CANCELLATION_RULES, extra_rules)
    extra_names = frozenset(r.name for r in extra_rules)

    eg = EGraph()
    rid = eg.add_expr(source_expr)
    eg.saturate(rules, max_iters=max_iters, max_nodes=max_nodes, fold_constants=True)

    raw_exprs: list[Expr] = []
    seen_exprs: set[Expr] = {source_expr}

    def _add(ex: Expr) -> None:
        if ex not in seen_exprs:
            seen_exprs.add(ex)
            raw_exprs.append(ex)

    for model in (CancellationCostModel(), _NoSubCostModel(), AstSizeCost()):
        try:
            _add(eg.extract(rid, model)[0])
        except Exception:  # noqa: BLE001
            pass
    for tid in list(eg._eclasses[eg.find(rid)].values())[:32]:
        try:
            _add(eg.expr_of(tid))
        except Exception:  # noqa: BLE001
            pass

    candidates: list[_Candidate] = []
    for cand_expr in raw_exprs:
        try:
            proof = eg.explain(source_expr, cand_expr)
            if not replay_proof(proof, rules=rules):
                continue
            cand_term = to_term(cand_expr)
            if structurally_equal(cand_term, source_term):
                continue
            candidates.append(
                _Candidate(
                    expr=cand_expr,
                    term=cand_term,
                    proof=proof,
                    used_extra_rule=any(st.rule_name in extra_names for st in proof.steps),
                    ast_size=cand_expr.size(),
                )
            )
        except Exception:  # noqa: BLE001
            continue
    return candidates


def _candidate_score(cond: Fraction | None) -> tuple[int, float]:
    return (1, math.inf) if cond is None else (0, float(cond))


def _verify_candidate_on_box(
    source_term: Any,
    cand: _Candidate,
    box: _Box,
    max_subdivisions: int,
) -> tuple[bool, bool | None]:
    from lanky.egraph.cancellation import verify_cancellation_rewrite

    iv_ok, diff_b, _, _, detail = verify_cancellation_rewrite(
        source_term, cand.term, box, max_subdivisions=min(max_subdivisions, 8)
    )
    if iv_ok:
        return True, True
    if diff_b is not None:
        return False, False
    if cand.used_extra_rule and "unsupported function call" in detail:
        return True, None
    return False, False


# }}}


# {{{ ProofIR obligation builders


def _box_hypotheses(box: _Box) -> tuple[Any, ...]:
    hyps: list[Any] = []
    for k in sorted(box):
        lo, hi = box[k]
        v = Var(k)
        hyps.extend((Comparison(v, ">=", lo), Comparison(v, "<=", hi)))
    return tuple(hyps)


def _guard_for_box(sub_box: _Box, domain: _Box) -> Any:
    parts: list[Any] = []
    for k in sorted(sub_box):
        lo, hi = sub_box[k]
        d_lo, d_hi = domain[k]
        v = Var(k)
        if lo > d_lo:
            parts.append(Comparison(v, ">=", lo))
        if hi < d_hi:
            parts.append(Comparison(v, "<=", hi))
    if not parts:
        return True
    return parts[0] if len(parts) == 1 else LogicalAnd(tuple(parts))


def _collect_add_sites(expr: Any, *, exclude_sterbenz_box: _Box | None = None) -> list[Add]:
    sites: list[Add] = []
    seen: set[str] = set()

    def _walk(node: Any, in_denom: bool = False) -> None:
        if not isinstance(node, Term):
            return
        if isinstance(node, Quotient):
            _walk(node.numerator, in_denom=in_denom)
            _walk(node.denominator, in_denom=True)
            return
        for child in node.children():
            _walk(child, in_denom=in_denom)
        if isinstance(node, Add) and len(node.children) >= 2:
            if (
                exclude_sterbenz_box is not None
                and not in_denom
                and _sterbenz_pair_for_add(node, exclude_sterbenz_box) is not None
            ):
                return
            key = render(node)
            if key not in seen:
                seen.add(key)
                sites.append(node)

    _walk(expr)
    return sites


def _build_cond_bound_obligation(
    expr: Any,
    box: _Box,
    threshold: Fraction,
    cond_cert: CondBoundCert,
    ob_id: str,
    origin: Origin | None,
    *,
    exclude_sterbenz: bool = False,
) -> tuple[Obligation, Certificate] | None:
    from lanky.prelude import Real

    sites = _collect_add_sites(expr, exclude_sterbenz_box=box if exclude_sterbenz else None)
    if not sites:
        return None
    goal_parts = [
        Comparison(Quotient(Add(tuple(Abs(c) for c in site.children)), Abs(site)), "<=", threshold)
        for site in sites
    ]
    goal: Any = goal_parts[0] if len(goal_parts) == 1 else LogicalAnd(tuple(goal_parts))
    ob = Obligation(
        id=ob_id,
        params=tuple((k, Real) for k in sorted(box)),
        hypotheses=_box_hypotheses(box),
        goal=goal,
        origin=origin,
        tags=("cancellation", "conditioning", "piecewise"),
    )
    src_just = (
        cond_cert.certificate.proof.justification
        if isinstance(cond_cert.certificate.proof, Discharge)
        and isinstance(cond_cert.certificate.proof.justification, IntervalCert)
        else IntervalCert(
            bounds=box, scheme="cancellation_cond_bound", error_bound=cond_cert.max_cond_upper
        )
    )
    cert = Certificate(
        obligation_id=ob.id,
        status="proved",
        evidence_tier=EvidenceTier.INTERVAL_PROVED,
        proof=Discharge(justification=src_just, goal=ob.goal, origin=origin),
        backend="cancellation_audit",
        metadata={"obligation_digest": ob.digest(), "threshold": threshold},
    )
    return ob, cert


def _build_sterbenz_obligation(
    pairs: Sequence[tuple[Any, Any, bool]], box: _Box, ob_id: str, origin: Origin | None
) -> tuple[Obligation, Certificate] | None:
    from lanky.prelude import Real

    if not pairs:
        return None
    env = _box_env(box)
    parts: list[Any] = []
    for u, v, opposite in pairs:
        u_lo, _ = _as_bounds_pair(_enclose_node(u, env))
        v_lo, _ = _as_bounds_pair(_enclose_node(v, env))
        if not opposite:
            au, av = (u, v) if u_lo > 0 and v_lo > 0 else (Product((-1, u)), Product((-1, v)))
        else:
            au, av = (u, Product((-1, v))) if u_lo > 0 else (Product((-1, u)), v)
        parts.extend(
            (
                Comparison(Quotient(av, Fraction(2)), "<=", au),
                Comparison(au, "<=", Product((Fraction(2), av))),
            )
        )
    goal: Any = parts[0] if len(parts) == 1 else LogicalAnd(tuple(parts))
    ob = Obligation(
        id=ob_id,
        params=tuple((k, Real) for k in sorted(box)),
        hypotheses=_box_hypotheses(box),
        goal=goal,
        origin=origin,
        tags=("cancellation", "sterbenz", "piecewise"),
    )
    icert = IntervalCert(bounds=box, scheme="interval", detail="Sterbenz lemma exact band")
    cert = Certificate(
        obligation_id=ob.id,
        status="proved",
        evidence_tier=EvidenceTier.INTERVAL_PROVED,
        proof=Discharge(justification=icert, goal=ob.goal, origin=origin),
        backend="piecewise_synth",
        metadata={"obligation_digest": ob.digest(), "sterbenz_exact": True},
    )
    return ob, cert


def _build_equiv_obligation(
    source_term: Any,
    target_term: Any,
    box: _Box,
    proof: EquivalenceProof,
    ob_id: str,
    origin: Origin | None,
    interval_verified: bool | None,
) -> tuple[Obligation, Certificate]:
    from lanky.prelude import Real

    goal = Comparison(source_term, "==", target_term)
    ob = Obligation(
        id=ob_id,
        params=tuple((k, Real) for k in sorted(box)),
        hypotheses=_box_hypotheses(box),
        goal=goal,
        origin=origin,
        tags=("cancellation", "rewrite", "piecewise"),
    )
    cert = Certificate(
        obligation_id=ob.id,
        status="proved",
        evidence_tier=EvidenceTier.EGRAPH_PROVED,
        proof=Discharge(
            justification=AlgebraicRewrite(proof=proof, ruleset="cancellation"),
            goal=goal,
            origin=origin,
        ),
        backend="egraph",
        metadata={
            "obligation_digest": ob.digest(),
            "ruleset": "cancellation",
            "interval_verified": interval_verified,
            "lemmas_used": sorted(proof.lemmas_used),
        },
    )
    return ob, cert


# }}}
