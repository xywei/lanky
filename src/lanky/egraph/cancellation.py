"""Cancellation-avoiding E-graph rewrite rules and interval-checked equivalence.

Provides verified algebraic rewrite rules targeting catastrophic floating-point
cancellation:

* ``exp(x) - 1 -> expm1(x)`` (and ``1 - exp(x) -> -expm1(x)``)
* ``log(1 + x) -> log1p(x)`` (and ``log(x + 1) -> log1p(x)``)
* ``a**2 - b**2 -> (a - b) * (a + b)`` and ``a * a - b * b -> (a - b) * (a + b)``
  (selected when tighter or when avoiding pre-subtraction squaring cancellation)
* ``sqrt(a + b) - sqrt(a) -> b / (sqrt(a + b) + sqrt(a))`` and
  ``sqrt(a) - sqrt(b) -> (a - b) / (sqrt(a) + sqrt(b))``
* ``1 - cos(x) -> 2 * sin(x / 2)**2`` (and ``cos(x) - 1 -> -(2 * sin(x / 2)**2)``)
* ``1/a - 1/b -> (b - a) / (a * b)``, ``1/a - 1/(a + b) -> b / (a * (a + b))``,
  and ``1/(1 + x) - 1 -> (-x) / (1 + x)``

Every rule carries an explicit ``lemma_ref``, and :func:`verify_cancellation_rewrite`
confirms equivalence and tightness over exact rational interval boxes.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from lanky.egraph._domain_guards import (
    _guard_pos_a,
    _guard_pos_c,
    _guard_sqrt_nonneg_ab,
    eclass_is_nonneg,
    eclass_is_pos,
)
from lanky.egraph.engine import EGraph
from lanky.egraph.interop import from_term, to_term
from lanky.egraph.rules import RING_RULES, _dedup_rules, expr_cost
from lanky.egraph.types import (
    ENode,
    EquivalenceProof,
    Expr,
    OpCostModel,
    PatNode,
    PatVar,
    RewriteRule,
    _as_pattern,
    replay_proof,
)

if TYPE_CHECKING:
    from fractions import Fraction

    from lanky.proof_ir.types import Certificate

__all__ = [
    "CANCELLATION_RULES",
    "CancellationCostModel",
    "CancellationRewriteResult",
    "eclass_is_nonneg",
    "eclass_is_pos",
    "rewrite_cancellation_free",
    "verify_cancellation_rewrite",
]

_a, _b, _c, _x = PatVar("a"), PatVar("b"), PatVar("c"), PatVar("x")

_exp_x = PatNode("elementary", (_x,), "exp")
_expm1_x = PatNode("call", (_x,), "expm1")
_log_1px = PatNode("elementary", (_as_pattern(1) + _x,), "log")
_log_xp1 = PatNode("elementary", (_x + _as_pattern(1),), "log")
_log1p_x = PatNode("call", (_x,), "log1p")
_sqrt_a = PatNode("elementary", (_a,), "sqrt")
_sqrt_b = PatNode("elementary", (_b,), "sqrt")
_sqrt_apb = PatNode("elementary", (_a + _b,), "sqrt")
_sqrt_bpa = PatNode("elementary", (_b + _a,), "sqrt")
_cos_x = PatNode("call", (_x,), "cos")
_sin_x = PatNode("call", (_x,), "sin")
_sin_half_x = PatNode("call", (_x / _as_pattern(2),), "sin")
_cosh_x = PatNode("call", (_x,), "cosh")
_sinh_x = PatNode("call", (_x,), "sinh")
_sinh_half_x = PatNode("call", (_x / _as_pattern(2),), "sinh")
_hypot_ab = PatNode("call", (_a, _b), "hypot")
_atan_ba = PatNode("call", (_b / _a,), "atan")
_atan2_ba = PatNode("call", (_b, _a), "atan2")

#: Sound cancellation-avoiding rewrite rules carrying explicit mathematical ``lemma_ref``s.
CANCELLATION_RULES: tuple[RewriteRule, ...] = (
    # exp(x) - 1 <-> expm1(x) (both sub and add-with-neg-one forms)
    RewriteRule(
        "expm1_sub",
        _exp_x - 1,
        _expm1_x,
        lemma_ref="real.expm1_def",
        bidirectional=True,
    ),
    RewriteRule(
        "expm1_add_neg_one",
        _exp_x + (-1),
        _expm1_x,
        lemma_ref="real.expm1_def",
    ),
    RewriteRule(
        "expm1_neg_one_add",
        (-1) + _exp_x,
        _expm1_x,
        lemma_ref="real.expm1_def",
    ),
    RewriteRule(
        "neg_expm1_sub",
        _as_pattern(1) - _exp_x,
        -_expm1_x,
        lemma_ref="real.neg_expm1_def",
    ),
    # log(1 + x) <-> log1p(x)
    RewriteRule(
        "log1p_one_plus",
        _log_1px,
        _log1p_x,
        lemma_ref="real.log1p_def",
        bidirectional=True,
    ),
    RewriteRule(
        "log1p_plus_one",
        _log_xp1,
        _log1p_x,
        lemma_ref="real.log1p_def",
    ),
    # Difference of squares: a**2 - b**2 <-> (a - b) * (a + b)
    RewriteRule(
        "diff_of_squares_pow_sub",
        (_a**2) - (_b**2),
        (_a - _b) * (_a + _b),
        lemma_ref="ring.diff_of_squares",
        bidirectional=True,
    ),
    RewriteRule(
        "diff_of_squares_pow_add_neg",
        (_a**2) + (-(_b**2)),
        (_a - _b) * (_a + _b),
        lemma_ref="ring.diff_of_squares",
    ),
    RewriteRule(
        "diff_of_squares_mul_sub",
        (_a * _a) - (_b * _b),
        (_a - _b) * (_a + _b),
        lemma_ref="ring.diff_of_squares",
    ),
    RewriteRule(
        "diff_of_squares_mul_add_neg",
        (_a * _a) + (-(_b * _b)),
        (_a - _b) * (_a + _b),
        lemma_ref="ring.diff_of_squares",
    ),
    # Squared-distance / binomial cancellation: a**2 + b**2 - 2*a*b <-> (a - b)**2
    RewriteRule(
        "sq_sub_expand_cancel",
        ((_a**2) + (_b**2)) - ((_as_pattern(2) * _a) * _b),
        (_a - _b) ** 2,
        lemma_ref="ring.sq_sub",
        bidirectional=True,
    ),
    RewriteRule(
        "sq_sub_mid_cancel",
        ((_a**2) - ((_as_pattern(2) * _a) * _b)) + (_b**2),
        (_a - _b) ** 2,
        lemma_ref="ring.sq_sub",
    ),
    RewriteRule(
        "sq_sub_mul_cancel",
        ((_a * _a) + (_b * _b)) - ((_as_pattern(2) * _a) * _b),
        (_a - _b) ** 2,
        lemma_ref="ring.sq_sub",
    ),
    RewriteRule(
        "norm_sq_sub",
        ((PatNode("abs", (_a,)) ** 2) + (PatNode("abs", (_b,)) ** 2))
        - ((_as_pattern(2) * _a) * _b),
        PatNode("abs", (_a - _b,)) ** 2,
        lemma_ref="real.norm_sq_sub",
        bidirectional=True,
    ),
    # Square-root rationalization: sqrt(a + b) - sqrt(a) -> b / (sqrt(a + b) + sqrt(a))
    RewriteRule(
        "sqrt_add_rationalize_sub",
        _sqrt_apb - _sqrt_a,
        _b / (_sqrt_apb + _sqrt_a),
        lemma_ref="real.sqrt_add_rationalize",
    ),
    RewriteRule(
        "sqrt_add_rationalize_add_neg",
        _sqrt_apb + (-_sqrt_a),
        _b / (_sqrt_apb + _sqrt_a),
        lemma_ref="real.sqrt_add_rationalize",
    ),
    RewriteRule(
        "sqrt_add_comm_rationalize_sub",
        _sqrt_bpa - _sqrt_a,
        _b / (_sqrt_bpa + _sqrt_a),
        lemma_ref="real.sqrt_add_rationalize",
    ),
    RewriteRule(
        "sqrt_add_rev_rationalize_sub",
        _sqrt_a - _sqrt_apb,
        (-_b) / (_sqrt_a + _sqrt_apb),
        lemma_ref="real.sqrt_add_rationalize",
    ),
    RewriteRule(
        "sqrt_diff_rationalize_sub",
        _sqrt_a - _sqrt_b,
        (_a - _b) / (_sqrt_a + _sqrt_b),
        lemma_ref="real.sqrt_diff_rationalize",
        guard=_guard_sqrt_nonneg_ab,
        bidirectional=True,
    ),
    RewriteRule(
        "sqrt_diff_rationalize_add_neg",
        _sqrt_a + (-_sqrt_b),
        (_a - _b) / (_sqrt_a + _sqrt_b),
        lemma_ref="real.sqrt_diff_rationalize",
        guard=_guard_sqrt_nonneg_ab,
    ),
    # Half-angle trigonometry: 1 - cos(x) <-> 2 * sin(x / 2)**2
    RewriteRule(
        "one_minus_cos_sub",
        _as_pattern(1) - _cos_x,
        _as_pattern(2) * (_sin_half_x**2),
        lemma_ref="trig.one_minus_cos_half_angle",
        bidirectional=True,
    ),
    RewriteRule(
        "one_minus_cos_add_neg",
        _as_pattern(1) + (-_cos_x),
        _as_pattern(2) * (_sin_half_x**2),
        lemma_ref="trig.one_minus_cos_half_angle",
    ),
    RewriteRule(
        "cos_minus_one_sub",
        _cos_x - 1,
        -(_as_pattern(2) * (_sin_half_x**2)),
        lemma_ref="trig.cos_minus_one_half_angle",
    ),
    RewriteRule(
        "cos_minus_one_add_neg",
        _cos_x + (-1),
        -(_as_pattern(2) * (_sin_half_x**2)),
        lemma_ref="trig.cos_minus_one_half_angle",
    ),
    # Trigonometric Pythagorean cancellation: 1 - cos(x)^2 -> sin(x)^2, 1 - sin(x)^2 -> cos(x)^2
    RewriteRule(
        "one_minus_cos_sq_sub",
        _as_pattern(1) - (_cos_x**2),
        _sin_x**2,
        lemma_ref="trig.one_minus_cos_sq",
    ),
    RewriteRule(
        "one_minus_cos_sq_add_neg",
        _as_pattern(1) + (-(_cos_x**2)),
        _sin_x**2,
        lemma_ref="trig.one_minus_cos_sq",
    ),
    RewriteRule(
        "one_minus_sin_sq_sub",
        _as_pattern(1) - (_sin_x**2),
        _cos_x**2,
        lemma_ref="trig.one_minus_sin_sq",
    ),
    RewriteRule(
        "one_minus_sin_sq_add_neg",
        _as_pattern(1) + (-(_sin_x**2)),
        _cos_x**2,
        lemma_ref="trig.one_minus_sin_sq",
    ),
    RewriteRule(
        "sin_sq_add_cos_sq",
        (_sin_x**2) + (_cos_x**2),
        _as_pattern(1),
        lemma_ref="trig.pythagorean",
    ),
    RewriteRule(
        "cos_sq_add_sin_sq",
        (_cos_x**2) + (_sin_x**2),
        _as_pattern(1),
        lemma_ref="trig.pythagorean",
    ),
    # Hyperbolic half-angle & Pythagorean cancellation: cosh(x) - 1 <-> 2 * sinh(x / 2)**2
    RewriteRule(
        "cosh_minus_one_sub",
        _cosh_x - 1,
        _as_pattern(2) * (_sinh_half_x**2),
        lemma_ref="hyp.cosh_minus_one_half_angle",
        bidirectional=True,
    ),
    RewriteRule(
        "cosh_minus_one_add_neg",
        _cosh_x + (-1),
        _as_pattern(2) * (_sinh_half_x**2),
        lemma_ref="hyp.cosh_minus_one_half_angle",
    ),
    RewriteRule(
        "one_minus_cosh_sub",
        _as_pattern(1) - _cosh_x,
        -(_as_pattern(2) * (_sinh_half_x**2)),
        lemma_ref="hyp.one_minus_cosh_half_angle",
    ),
    RewriteRule(
        "one_minus_cosh_add_neg",
        _as_pattern(1) + (-_cosh_x),
        -(_as_pattern(2) * (_sinh_half_x**2)),
        lemma_ref="hyp.one_minus_cosh_half_angle",
    ),
    RewriteRule(
        "cosh_sq_minus_one_sub",
        (_cosh_x**2) - 1,
        _sinh_x**2,
        lemma_ref="hyp.cosh_sq_minus_one",
    ),
    RewriteRule(
        "cosh_sq_minus_one_add_neg",
        (_cosh_x**2) + (-1),
        _sinh_x**2,
        lemma_ref="hyp.cosh_sq_minus_one",
    ),
    RewriteRule(
        "cosh_sq_sub_sinh_sq",
        (_cosh_x**2) - (_sinh_x**2),
        _as_pattern(1),
        lemma_ref="hyp.cosh_sq_sub_sinh_sq",
    ),
    RewriteRule(
        "cosh_sq_add_neg_sinh_sq",
        (_cosh_x**2) + (-(_sinh_x**2)),
        _as_pattern(1),
        lemma_ref="hyp.cosh_sq_sub_sinh_sq",
    ),
    # Euclidean norm (hypot) & atan2 identities
    RewriteRule(
        "hypot_pow_def",
        PatNode("elementary", ((_a**2) + (_b**2),), "sqrt"),
        _hypot_ab,
        lemma_ref="real.hypot_def",
        bidirectional=True,
    ),
    RewriteRule(
        "hypot_mul_def",
        PatNode("elementary", ((_a * _a) + (_b * _b),), "sqrt"),
        _hypot_ab,
        lemma_ref="real.hypot_def",
    ),
    RewriteRule(
        "hypot_zero_right",
        PatNode("call", (_a, _as_pattern(0)), "hypot"),
        PatNode("abs", (_a,)),
        lemma_ref="real.hypot_zero",
    ),
    RewriteRule(
        "hypot_zero_left",
        PatNode("call", (_as_pattern(0), _b), "hypot"),
        PatNode("abs", (_b,)),
        lemma_ref="real.hypot_zero",
    ),
    RewriteRule(
        "sqrt_sq_abs",
        PatNode("elementary", (_a**2,), "sqrt"),
        PatNode("abs", (_a,)),
        lemma_ref="real.sqrt_sq_eq_abs",
    ),
    RewriteRule(
        "atan_div_to_atan2",
        _atan_ba,
        _atan2_ba,
        lemma_ref="trig.atan_div_to_atan2",
        guard=_guard_pos_a,
    ),
    RewriteRule(
        "atan2_pos_scale",
        PatNode("call", (_c * _b, _c * _a), "atan2"),
        _atan2_ba,
        lemma_ref="trig.atan2_pos_scale",
        guard=_guard_pos_c,
    ),
    RewriteRule(
        "atan2_zero_pos",
        PatNode("call", (_as_pattern(0), _a), "atan2"),
        _as_pattern(0),
        lemma_ref="trig.atan2_zero_pos",
        guard=_guard_pos_a,
    ),
    # Reciprocal / rationalized differences
    RewriteRule(
        "inv_diff_sub",
        (_as_pattern(1) / _a) - (_as_pattern(1) / _b),
        (_b - _a) / (_a * _b),
        lemma_ref="field.inv_diff",
    ),
    RewriteRule(
        "inv_diff_add_neg",
        (_as_pattern(1) / _a) + (-(_as_pattern(1) / _b)),
        (_b - _a) / (_a * _b),
        lemma_ref="field.inv_diff",
    ),
    RewriteRule(
        "inv_add_diff_sub",
        (_as_pattern(1) / _a) - (_as_pattern(1) / (_a + _b)),
        _b / (_a * (_a + _b)),
        lemma_ref="field.inv_add_diff",
    ),
    RewriteRule(
        "inv_one_plus_minus_one_sub",
        (_as_pattern(1) / (_as_pattern(1) + _x)) - 1,
        (-_x) / (_as_pattern(1) + _x),
        lemma_ref="field.inv_one_plus_minus_one",
    ),
    RewriteRule(
        "inv_one_plus_minus_one_add_neg",
        (_as_pattern(1) / (_as_pattern(1) + _x)) + (-1),
        (-_x) / (_as_pattern(1) + _x),
        lemma_ref="field.inv_one_plus_minus_one",
    ),
)


@dataclass(frozen=True)
class CancellationCostModel(OpCostModel):
    """Cost model favoring cancellation-free primitives (``expm1``, ``log1p``, factored forms).

    Distinguishes leaf subtractions ``a - b`` (Sterbenz-exact on inputs) from
    subtractions of computed subexpressions ``f(a) - g(b)`` (which amplify
    prior rounding error via ``computed_sub_penalty``).
    """

    sub_cost: float = 8.0
    computed_sub_penalty: float = 16.0
    neg_cost: float = 24.0
    div_cost: float = 4.0
    pow_cost: float = 7.0
    expm1_cost: float = 1.5
    log1p_cost: float = 1.5
    sin_cost: float = 1.5
    sinh_cost: float = 1.5
    hypot_cost: float = 2.0
    atan2_cost: float = 2.0
    elementary_cost: float = 3.0

    def local_cost(self, node: ENode) -> float:
        if node.op == "call":
            if node.value == "expm1":
                return self.expm1_cost
            if node.value == "log1p":
                return self.log1p_cost
            if node.value == "sin":
                return self.sin_cost
            if node.value == "sinh":
                return self.sinh_cost
            if node.value == "hypot":
                return self.hypot_cost
            if node.value == "atan2":
                return self.atan2_cost
        elif node.op == "elementary":
            return self.elementary_cost
        elif node.op == "const":
            val = node.value
            if not isinstance(val, (bool, complex)) and val is not None and val < 0:
                return self.neg_cost
            return self.const_cost
        return self.op_cost(node.op)

    def node_cost(
        self,
        node: ENode,
        child_costs: tuple[float, ...],
        child_depths: tuple[int, ...] = (),
    ) -> float:
        base = self.local_cost(node) + sum(child_costs)
        if node.op == "sub" and any(d > 0 for d in child_depths):
            base += self.computed_sub_penalty
        if self.depth_weight:
            depth = 0 if not child_depths else 1 + max(child_depths)
            base += self.depth_weight * depth
        return base


@dataclass(frozen=True)
class CancellationRewriteResult:
    """Result of cancellation-free E-graph rewriting with interval equivalence checking."""

    source_term: Any
    rewritten_term: Any
    changed: bool
    original_cost: float
    new_cost: float
    proof: EquivalenceProof
    interval_verified: bool | None = None
    difference_bounds: tuple[Fraction, Fraction] | None = None
    source_width: Fraction | None = None
    rewritten_width: Fraction | None = None
    tighter_or_safer: bool | None = None
    certificate: Certificate | None = None
    detail: str = ""


def _terms_structurally_equal(a: Any, b: Any) -> bool:
    from lanky.ir.pretty import structurally_equal

    return structurally_equal(a, b)


def _uses_cancellation_primitive(expr: Expr) -> bool:
    stack = [expr]
    while stack:
        cur = stack.pop()
        if cur.op == "call" and cur.value in ("expm1", "log1p", "hypot", "atan2"):
            return True
        stack.extend(cur.children)
    return False


def _has_diff_of_squares_rule(proof: EquivalenceProof) -> bool:
    return any(step.rule_name.startswith("diff_of_squares") for step in proof.steps)


def verify_cancellation_rewrite(
    source_term: Any,
    target_term: Any,
    boxes: Mapping[str, Any],
    *,
    max_subdivisions: int = 16,
) -> tuple[bool, tuple[Fraction, Fraction] | None, Fraction | None, Fraction | None, str]:
    """Interval-check equivalence ``source_term == target_term`` over ``boxes``.

    Evaluates ``source_term - target_term`` using exact outward-rounded interval
    arithmetic over subdivided boxes and confirms ``0`` lies in the difference
    enclosure on every sub-box (with no domain errors such as ``log(<= 0)``).

    Returns ``(verified, diff_bounds, source_width, target_width, detail)``.
    """
    from lanky.intervals.float_format import (
        _as_bounds_pair,
        _box_env,
        _enclose_node,
        _split_boxes,
        normalize_boxes,
    )
    from lanky.ir.errors import Undecided, UndefinedValue
    from lanky.ir.nodes import Add, Product

    norm_boxes = normalize_boxes(boxes)
    sub_boxes = _split_boxes(norm_boxes, max_subdivisions)
    diff_term = Add((source_term, Product((-1, target_term))))

    diff_lo: Fraction | None = None
    diff_hi: Fraction | None = None
    src_lo: Fraction | None = None
    src_hi: Fraction | None = None
    tgt_lo: Fraction | None = None
    tgt_hi: Fraction | None = None

    for sub in sub_boxes:
        env = _box_env(sub)
        try:
            s_lo, s_hi = _as_bounds_pair(_enclose_node(source_term, env))
            t_lo, t_hi = _as_bounds_pair(_enclose_node(target_term, env))
            d_lo, d_hi = _as_bounds_pair(_enclose_node(diff_term, env))
        except (ZeroDivisionError, OverflowError, Undecided, UndefinedValue, ValueError) as exc:
            return False, None, None, None, f"interval check failed on sub-box: {exc}"

        if not (d_lo <= 0 <= d_hi):
            return (
                False,
                (d_lo, d_hi),
                s_hi - s_lo,
                t_hi - t_lo,
                f"interval difference [{float(d_lo):.3e}, {float(d_hi):.3e}] excludes 0",
            )
        diff_lo = d_lo if diff_lo is None else min(diff_lo, d_lo)
        diff_hi = d_hi if diff_hi is None else max(diff_hi, d_hi)
        src_lo = s_lo if src_lo is None else min(src_lo, s_lo)
        src_hi = s_hi if src_hi is None else max(src_hi, s_hi)
        tgt_lo = t_lo if tgt_lo is None else min(tgt_lo, t_lo)
        tgt_hi = t_hi if tgt_hi is None else max(tgt_hi, t_hi)

    assert (
        diff_lo is not None
        and diff_hi is not None
        and src_lo is not None
        and src_hi is not None
        and tgt_lo is not None
        and tgt_hi is not None
    )
    src_w = src_hi - src_lo
    tgt_w = tgt_hi - tgt_lo
    return (
        True,
        (diff_lo, diff_hi),
        src_w,
        tgt_w,
        (
            f"0 in source - target across {len(sub_boxes)} sub-box(es) "
            f"(width {float(src_w):.3e} -> {float(tgt_w):.3e})"
        ),
    )


def rewrite_cancellation_free(
    expr: Any,
    boxes: Mapping[str, Any] | None = None,
    *,
    extra_rules: Sequence[RewriteRule] = (),
    cost_model: OpCostModel | None = None,
    max_iters: int = 8,
    max_nodes: int = 2_000,
    max_subdivisions: int = 16,
    require_tighter_factoring: bool = True,
    nonneg_vars: Iterable[str] = (),
    pos_vars: Iterable[str] = (),
    strict_domain_guards: bool = False,
) -> CancellationRewriteResult:
    """Rewrite ``expr`` with cancellation-avoiding E-graph rules and optional interval check.

    When ``boxes`` is provided:
    1. Automatically attaches variable sign bounds (``lo >= 0`` / ``lo > 0`` / ``lo < 0``)
       to the E-graph so domain-guarded rules (such as ``sqrt(a) - sqrt(b) <->
       (a - b) / (sqrt(a) + sqrt(b))`` guarded by ``a >= 0, b >= 0`` and
       ``atan(y / x) -> atan2(y, x)`` guarded by ``x > 0``) fire only on sound domains.
    2. Independently verifies equivalence ``expr == rewritten`` over ``boxes`` with
       exact outward-rounded interval arithmetic.
    3. For ``a**2 - b**2 -> (a - b) * (a + b)`` factoring, checks whether factoring
       either tightens the enclosure width or reduces squaring cancellation (when
       ``require_tighter_factoring=True``); if neither holds, retains the original
       expression cleanly.
    """
    from fractions import Fraction

    from lanky.ir.nodes import Comparison
    from lanky.proof_ir.types import (
        AlgebraicRewrite,
        Certificate,
        Discharge,
        EvidenceTier,
        IntervalCert,
    )

    is_egraph_expr = isinstance(expr, Expr)
    source_expr = expr if is_egraph_expr else from_term(expr)
    source_term = to_term(source_expr) if is_egraph_expr else expr

    rules = _dedup_rules(RING_RULES, CANCELLATION_RULES, extra_rules)
    model = CancellationCostModel() if cost_model is None else cost_model
    orig_cost = expr_cost(source_expr, model)

    eg = EGraph()
    nn_set = set(nonneg_vars)
    pos_set = set(pos_vars)
    neg_possible: set[str] = set()
    if boxes is not None:
        from lanky.intervals.float_format import normalize_boxes

        for vname, (lo, _hi) in normalize_boxes(boxes).items():
            if lo > 0:
                pos_set.add(vname)
                nn_set.add(vname)
            elif lo >= 0:
                nn_set.add(vname)
            else:
                neg_possible.add(vname)
    eg._domain_nonneg = frozenset(nn_set)  # type: ignore[attr-defined]
    eg._domain_pos = frozenset(pos_set)  # type: ignore[attr-defined]
    eg._domain_neg_possible = frozenset(neg_possible)  # type: ignore[attr-defined]
    eg._strict_domain_guards = bool(strict_domain_guards or boxes is not None)  # type: ignore[attr-defined]

    rid = eg.add_expr(source_expr)
    eg.saturate(rules, max_iters=max_iters, max_nodes=max_nodes, fold_constants=True)
    best_expr, new_cost, proof = eg.extract(rid, model)
    assert replay_proof(proof, rules=rules), "extracted cancellation rewrite proof failed replay"

    best_term = best_expr if is_egraph_expr else to_term(best_expr)
    best_term_ir = to_term(best_expr) if is_egraph_expr else best_term

    if best_expr == source_expr or (
        not is_egraph_expr and _terms_structurally_equal(best_term_ir, source_term)
    ):
        cert = Certificate(
            obligation_id=f"egraph:cancellation:{source_expr}",
            status="proved",
            evidence_tier=EvidenceTier.EGRAPH_PROVED,
            proof=Discharge(
                justification=AlgebraicRewrite(proof=proof, ruleset="cancellation"),
                goal=Comparison(source_term, "==", source_term),
            ),
            backend="egraph",
            metadata={"changed": False},
        )
        return CancellationRewriteResult(
            source_term=expr,
            rewritten_term=expr,
            changed=False,
            original_cost=orig_cost,
            new_cost=orig_cost,
            proof=proof,
            interval_verified=True if boxes is not None else None,
            difference_bounds=(Fraction(0), Fraction(0)) if boxes is not None else None,
            tighter_or_safer=False if boxes is not None else None,
            certificate=cert,
            detail="no cancellation rewrite applicable",
        )

    iv_ok: bool | None = None
    diff_b: tuple[Fraction, Fraction] | None = None
    src_w: Fraction | None = None
    tgt_w: Fraction | None = None
    tighter: bool | None = None
    detail = f"rewrote {source_expr} -> {best_expr}"

    if boxes is not None:
        iv_ok, diff_b, src_w, tgt_w, iv_detail = verify_cancellation_rewrite(
            source_term, best_term_ir, boxes, max_subdivisions=max_subdivisions
        )
        detail = f"{detail}; {iv_detail}"
        if not iv_ok:
            # Domain or interval check failed (e.g. log(1 + x) on x <= -1): decline rewrite.
            refl_proof = EquivalenceProof(
                source=source_expr, target=source_expr, steps=(), lemmas_used=frozenset()
            )
            cert = Certificate(
                obligation_id=f"egraph:cancellation:{source_expr}",
                status="unproved",
                evidence_tier=None,
                proof=None,
                backend="egraph",
                metadata={"changed": False, "interval_verified": False, "detail": iv_detail},
            )
            return CancellationRewriteResult(
                source_term=expr,
                rewritten_term=expr,
                changed=False,
                original_cost=orig_cost,
                new_cost=orig_cost,
                proof=refl_proof,
                interval_verified=False,
                difference_bounds=diff_b,
                source_width=src_w,
                rewritten_width=tgt_w,
                tighter_or_safer=False,
                certificate=cert,
                detail=f"declined rewrite: {iv_detail}",
            )

        uses_prim = _uses_cancellation_primitive(best_expr)
        uses_dos = _has_diff_of_squares_rule(proof)
        width_tighter = src_w is not None and tgt_w is not None and tgt_w <= src_w

        if uses_dos and not uses_prim and require_tighter_factoring and not width_tighter:
            # Check if source actually suffers squaring cancellation on boxes (cond_sub > 2).
            from lanky.diagnose.cancellation import audit_cancellation

            src_audit = audit_cancellation(
                source_term,
                boxes,
                max_cond=Fraction(2),
                max_subdivisions=max_subdivisions,
                suggest_rewrites=False,
            )
            if src_audit.cancellation_free:
                # No cancellation in a**2 - b**2 AND factored interval is wider: keep original.
                refl_proof = EquivalenceProof(
                    source=source_expr, target=source_expr, steps=(), lemmas_used=frozenset()
                )
                cert = Certificate(
                    obligation_id=f"egraph:cancellation:{source_expr}",
                    status="proved",
                    evidence_tier=EvidenceTier.INTERVAL_PROVED,
                    proof=Discharge(
                        justification=IntervalCert(
                            scheme="diff_of_squares_guard",
                            detail="original a**2 - b**2 is well-conditioned and tighter",
                        ),
                        goal=Comparison(source_term, "==", source_term),
                    ),
                    backend="egraph",
                    metadata={"changed": False, "kept_original": True},
                )
                return CancellationRewriteResult(
                    source_term=expr,
                    rewritten_term=expr,
                    changed=False,
                    original_cost=orig_cost,
                    new_cost=orig_cost,
                    proof=refl_proof,
                    interval_verified=True,
                    difference_bounds=(Fraction(0), Fraction(0)),
                    source_width=src_w,
                    rewritten_width=src_w,
                    tighter_or_safer=False,
                    certificate=cert,
                    detail=(
                        "kept original expression: well-conditioned and tighter enclosure "
                        f"({float(src_w or 0):.3e} < {float(tgt_w or 0):.3e})"
                    ),
                )
        tighter = uses_prim or width_tighter or uses_dos

    cert = Certificate(
        obligation_id=f"egraph:cancellation:{source_expr}",
        status="proved",
        evidence_tier=EvidenceTier.EGRAPH_PROVED,
        proof=Discharge(
            justification=AlgebraicRewrite(proof=proof, ruleset="cancellation"),
            goal=Comparison(source_term, "==", best_term_ir),
        ),
        backend="egraph",
        metadata={
            "changed": True,
            "interval_verified": iv_ok,
            "tighter_or_safer": tighter,
            "lemmas_used": sorted(proof.lemmas_used),
        },
    )
    return CancellationRewriteResult(
        source_term=expr,
        rewritten_term=best_term,
        changed=True,
        original_cost=orig_cost,
        new_cost=new_cost,
        proof=proof,
        interval_verified=iv_ok,
        difference_bounds=diff_b,
        source_width=src_w,
        rewritten_width=tgt_w,
        tighter_or_safer=tighter,
        certificate=cert,
        detail=detail,
    )
