"""Built-in verified algebraic rule packs and high-level ``simplify_with_proof`` API."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

from lanky.egraph.engine import EGraph
from lanky.egraph.interop import from_term, to_term, verify_proof_with_lanky
from lanky.egraph.types import (
    CostModel,
    ENode,
    EquivalenceProof,
    Expr,
    OpCostModel,
    PatNode,
    Pattern,
    PatVar,
    ProofVerificationResult,
    RewriteRule,
    SaturationStats,
    _as_pattern,
    render_expr,
)

# {{{ Built-in verified algebraic rule packs

_a, _b, _c, _x = PatVar("a"), PatVar("b"), PatVar("c"), PatVar("x")

#: Verified commutative-ring rewrite rules (every rule carries a ``lemma_ref``).
RING_RULES: tuple[RewriteRule, ...] = (
    RewriteRule("add_comm", _a + _b, _b + _a, lemma_ref="ring.add_comm"),
    RewriteRule(
        "add_assoc", (_a + _b) + _c, _a + (_b + _c), lemma_ref="ring.add_assoc", bidirectional=True
    ),
    RewriteRule("mul_comm", _a * _b, _b * _a, lemma_ref="ring.mul_comm"),
    RewriteRule(
        "mul_assoc", (_a * _b) * _c, _a * (_b * _c), lemma_ref="ring.mul_assoc", bidirectional=True
    ),
    RewriteRule("add_zero_right", _a + 0, _a, lemma_ref="ring.add_zero"),
    RewriteRule("add_zero_left", 0 + _a, _a, lemma_ref="ring.zero_add"),
    RewriteRule("mul_one_right", _a * 1, _a, lemma_ref="ring.mul_one"),
    RewriteRule("mul_one_left", 1 * _a, _a, lemma_ref="ring.one_mul"),
    RewriteRule("mul_zero_right", _a * 0, _as_pattern(0), lemma_ref="ring.mul_zero"),
    RewriteRule("mul_zero_left", 0 * _a, _as_pattern(0), lemma_ref="ring.zero_mul"),
    RewriteRule("sub_self", _a - _a, _as_pattern(0), lemma_ref="ring.sub_self"),
    RewriteRule("sub_zero", _a - 0, _a, lemma_ref="ring.sub_zero"),
    RewriteRule(
        "sub_def", _a - _b, _a + (-_b), lemma_ref="ring.sub_eq_add_neg", bidirectional=True
    ),
    RewriteRule(
        "neg_neg",
        PatNode("neg", (PatNode("neg", (_a,)),)),
        _a,
        lemma_ref="ring.neg_neg",
    ),
    RewriteRule("add_neg_self", _a + (-_a), _as_pattern(0), lemma_ref="ring.add_neg_cancel"),
    RewriteRule(
        "neg_one_mul", (-1) * _a, -_a, lemma_ref="ring.neg_one_mul", bidirectional=True
    ),
    RewriteRule(
        "neg_mul_left", (-_a) * _b, -(_a * _b), lemma_ref="ring.neg_mul", bidirectional=True
    ),
    RewriteRule(
        "neg_mul_right", _a * (-_b), -(_a * _b), lemma_ref="ring.mul_neg", bidirectional=True
    ),
    RewriteRule(
        "mul_distrib_left",
        _a * (_b + _c),
        _a * _b + _a * _c,
        lemma_ref="ring.mul_distrib_left",
        bidirectional=True,
    ),
    RewriteRule(
        "mul_distrib_right",
        (_a + _b) * _c,
        _a * _c + _b * _c,
        lemma_ref="ring.mul_distrib_right",
        bidirectional=True,
    ),
)

#: Verified Horner polynomial factoring & small-integer power lowering rules.
HORNER_RULES: tuple[RewriteRule, ...] = (
    RewriteRule(
        "horner_factor_right",
        _a * _x + _b * _x,
        (_a + _b) * _x,
        lemma_ref="poly.horner_step",
    ),
    RewriteRule(
        "horner_factor_left",
        _x * _a + _x * _b,
        _x * (_a + _b),
        lemma_ref="poly.horner_step_left",
    ),
    RewriteRule(
        "horner_unit_right",
        _a * _x + _x,
        (_a + 1) * _x,
        lemma_ref="poly.horner_unit_right",
    ),
    RewriteRule(
        "horner_unit_left",
        _x + _a * _x,
        (1 + _a) * _x,
        lemma_ref="poly.horner_unit_left",
    ),
    RewriteRule("pow_zero", _x**0, _as_pattern(1), lemma_ref="poly.pow_zero"),
    RewriteRule("pow_one", _x**1, _x, lemma_ref="poly.pow_one"),
    RewriteRule("pow_two", _x**2, _x * _x, lemma_ref="poly.pow_two"),
    RewriteRule("pow_three", _x**3, (_x * _x) * _x, lemma_ref="poly.pow_three"),
    RewriteRule("pow_four", _x**4, ((_x * _x) * _x) * _x, lemma_ref="poly.pow_four"),
    RewriteRule("horner_add_comm", _a + _b, _b + _a, lemma_ref="ring.add_comm"),
    RewriteRule(
        "horner_add_assoc",
        (_a + _b) + _c,
        _a + (_b + _c),
        lemma_ref="ring.add_assoc",
        bidirectional=True,
    ),
    RewriteRule("horner_mul_comm", _a * _b, _b * _a, lemma_ref="ring.mul_comm"),
    RewriteRule(
        "horner_mul_assoc",
        (_a * _b) * _c,
        _a * (_b * _c),
        lemma_ref="ring.mul_assoc",
        bidirectional=True,
    ),
    RewriteRule("horner_add_zero", _a + 0, _a, lemma_ref="ring.add_zero"),
    RewriteRule("horner_mul_one", _a * 1, _a, lemma_ref="ring.mul_one"),
    RewriteRule("horner_mul_zero", _a * 0, _as_pattern(0), lemma_ref="ring.mul_zero"),
)

#: Verified fused multiply-add (FMA) grouping & expansion rules.
FMA_RULES: tuple[RewriteRule, ...] = (
    RewriteRule(
        "fma_group_left",
        _a * _b + _c,
        PatNode("fma", (_a, _b, _c)),
        lemma_ref="ring.fma_group",
        bidirectional=True,
    ),
    RewriteRule(
        "fma_group_right",
        _c + _a * _b,
        PatNode("fma", (_a, _b, _c)),
        lemma_ref="ring.fma_group_comm",
    ),
)

_cos_x = PatNode("call", (_x,), "cos")
_sin_x = PatNode("call", (_x,), "sin")
_cosh_x = PatNode("call", (_x,), "cosh")
_sinh_x = PatNode("call", (_x,), "sinh")

#: Verified trigonometric/hyperbolic double-angle and polynomial/telescoping recurrence rules.
RECURRENCE_RULES: tuple[RewriteRule, ...] = (
    RewriteRule(
        "cos_double_angle",
        PatNode("call", (_as_pattern(2) * _x,), "cos"),
        _as_pattern(2) * (_cos_x**2) - 1,
        lemma_ref="trig.cos_double_angle",
        bidirectional=True,
    ),
    RewriteRule(
        "sin_double_angle",
        PatNode("call", (_as_pattern(2) * _x,), "sin"),
        (_as_pattern(2) * _sin_x) * _cos_x,
        lemma_ref="trig.sin_double_angle",
        bidirectional=True,
    ),
    RewriteRule(
        "cosh_double_angle",
        PatNode("call", (_as_pattern(2) * _x,), "cosh"),
        _as_pattern(2) * (_cosh_x**2) - 1,
        lemma_ref="hyp.cosh_double_angle",
        bidirectional=True,
    ),
    RewriteRule(
        "sinh_double_angle",
        PatNode("call", (_as_pattern(2) * _x,), "sinh"),
        (_as_pattern(2) * _sinh_x) * _cosh_x,
        lemma_ref="hyp.sinh_double_angle",
        bidirectional=True,
    ),
    RewriteRule(
        "diff_sq_step",
        ((_a + 1) ** 2) - (_a**2),
        _as_pattern(2) * _a + 1,
        lemma_ref="poly.diff_sq_step",
        bidirectional=True,
    ),
    RewriteRule(
        "diff_cube_step",
        ((_a + 1) ** 3) - (_a**3),
        (_as_pattern(3) * (_a**2) + _as_pattern(3) * _a) + 1,
        lemma_ref="poly.diff_cube_step",
        bidirectional=True,
    ),
    RewriteRule(
        "telescoping_inv_step",
        _as_pattern(1) / (_a * (_a + 1)),
        (_as_pattern(1) / _a) - (_as_pattern(1) / (_a + 1)),
        lemma_ref="field.telescoping_inv",
        bidirectional=True,
    ),
)


def _dedup_rules(*packs: Sequence[RewriteRule]) -> tuple[RewriteRule, ...]:
    seen: set[tuple[Pattern, Pattern, bool]] = set()
    out: list[RewriteRule] = []
    for pack in packs:
        for rule in pack:
            key = (rule.lhs, rule.rhs, rule.bidirectional)
            if key not in seen:
                seen.add(key)
                out.append(rule)
    return tuple(out)


def _pattern_has_op(pat: Pattern, ops: frozenset[str]) -> bool:
    if isinstance(pat, PatVar):
        return False
    if pat.op in ops:
        return True
    return any(_pattern_has_op(c, ops) for c in pat.children)


def _pattern_has_negative_const(pat: Pattern) -> bool:
    if isinstance(pat, PatVar):
        return False
    if pat.op == "const" and isinstance(pat.value, (int, float)) and pat.value < 0:
        return True
    return any(_pattern_has_negative_const(c) for c in pat.children)


#: Combined verified ring + Horner rewrite pack used by :func:`simplify_with_proof` and
#: :class:`lanky.oracles.egraph.EGraphOracle`.
DEFAULT_RULES: tuple[RewriteRule, ...] = _dedup_rules(RING_RULES, HORNER_RULES)

#: Commutative-semiring subset of :data:`DEFAULT_RULES` (no subtraction or negation),
#: sound over natural numbers (``Nat``, ``Fin``) as well as rings.
SEMIRING_RULES: tuple[RewriteRule, ...] = tuple(
    rule
    for rule in DEFAULT_RULES
    if not _pattern_has_op(rule.lhs, frozenset({"sub", "neg"}))
    and not _pattern_has_op(rule.rhs, frozenset({"sub", "neg"}))
    and not _pattern_has_negative_const(rule.lhs)
    and not _pattern_has_negative_const(rule.rhs)
)

# }}}


# {{{ High-level simplification API


def expr_cost(expr: Expr | Any, cost_model: CostModel | None = None) -> float:
    """Compute bottom-up cost of ``expr`` under ``cost_model`` (default: :class:`OpCostModel`)."""
    e = expr if isinstance(expr, Expr) else from_term(expr)
    model: CostModel = OpCostModel() if cost_model is None else cost_model

    def _walk(node: Expr) -> tuple[float, int]:
        if not node.children:
            enode = ENode(node.op, (), node.value)
            return float(model.node_cost(enode, (), ())), 0
        child_results = [_walk(c) for c in node.children]
        child_costs = tuple(c for c, _ in child_results)
        child_depths = tuple(d for _, d in child_results)
        enode = ENode(node.op, tuple(range(len(node.children))), node.value)
        return float(model.node_cost(enode, child_costs, child_depths)), 1 + max(child_depths)

    return _walk(e)[0]


@dataclass(frozen=True)
class SimplifyResult:
    """Outcome of :func:`simplify_with_proof`, supporting 4-tuple unpacking.

    Unpacks as ``(simplified_expr, original_cost, new_cost, proof)``.
    """

    simplified_expr: Any
    original_cost: float
    new_cost: float
    proof: EquivalenceProof
    stats: SaturationStats | None = None

    @property
    def expr(self) -> Any:
        """Alias for :attr:`simplified_expr`."""
        return self.simplified_expr

    @property
    def lemmas_used(self) -> frozenset[str]:
        """Set of ``lemma_ref`` identifiers cited in :attr:`proof`."""
        return self.proof.lemmas_used

    @property
    def improved(self) -> bool:
        """Whether simplification strictly reduced cost."""
        return self.new_cost < self.original_cost - 1e-12

    @property
    def cost_delta(self) -> float:
        """Cost reduction ``original_cost - new_cost`` (non-negative)."""
        return self.original_cost - self.new_cost

    def _as_tuple(self) -> tuple[Any, float, float, EquivalenceProof]:
        return (self.simplified_expr, self.original_cost, self.new_cost, self.proof)

    def __iter__(self) -> Iterator[Any]:
        return iter(self._as_tuple())

    def __len__(self) -> int:
        return 4

    def __getitem__(self, index: int | slice) -> Any:
        return self._as_tuple()[index]

    def verify(
        self,
        *,
        rules: Iterable[RewriteRule] | None = None,
        sort: Any = None,
        check_each_step: bool = True,
    ) -> ProofVerificationResult:
        """Verify :attr:`proof` via replay and ``PolynomialOracle``."""
        return verify_proof_with_lanky(
            self.proof,
            sort=sort,
            check_each_step=check_each_step,
            rules=rules,
        )

    def __str__(self) -> str:
        return (
            f"SimplifyResult({render_expr(self.proof.source)} -> {render_expr(self.proof.target)}, "
            f"cost {self.original_cost:g} -> {self.new_cost:g}, "
            f"steps={len(self.proof.steps)})"
        )


def simplify_with_proof(
    expr: Any,
    *,
    rules: Sequence[RewriteRule] | None = None,
    cost_model: CostModel | None = None,
    max_iters: int = 10,
    max_nodes: int = 3_000,
    fold_constants: bool = True,
) -> SimplifyResult:
    """Simplify ``expr`` via bounded E-graph saturation and return a proof certificate.

    Works directly on :mod:`lanky.terms` expressions (returning a :mod:`lanky.terms`
    node in :attr:`SimplifyResult.simplified_expr`) as well as pure
    :class:`lanky.egraph.Expr` trees (preserving the input representation).

    Returns a :class:`SimplifyResult` which unpacks cleanly as
    ``(simplified_expr, original_cost, new_cost, proof)``.
    """
    is_egraph_expr = isinstance(expr, Expr)
    source_expr = expr if is_egraph_expr else from_term(expr)
    active_rules = DEFAULT_RULES if rules is None else tuple(rules)
    model: CostModel = OpCostModel() if cost_model is None else cost_model

    original_cost = expr_cost(source_expr, model)
    eg = EGraph()
    rid = eg.add_expr(source_expr)
    stats = eg.saturate(
        active_rules,
        max_iters=max_iters,
        max_nodes=max_nodes,
        fold_constants=fold_constants,
    )
    best_expr, new_cost, proof = eg.extract(rid, model)
    out_expr: Any = best_expr if is_egraph_expr else to_term(best_expr)
    return SimplifyResult(
        simplified_expr=out_expr,
        original_cost=original_cost,
        new_cost=new_cost,
        proof=proof,
        stats=stats,
    )


# }}}
