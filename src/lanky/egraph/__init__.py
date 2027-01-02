"""RSI-ready hash-consed proof-carrying E-graph engine.

Pure Python at import time (zero eager ``sympy``, ``lean``, ``numpy``, or
``pymbolic`` imports) with lazy bidirectional interop for :mod:`lanky.terms`
and exact algebraic proof checking via :class:`lanky.oracles.polynomials.PolynomialOracle`.

Every rewrite rule carries an explicit ``lemma_ref`` citing the mathematical
identity justifying the step. Every merge in the E-graph records a
justification edge in an acyclic proof forest (Nieuwenhuis-Oliveras style
proof-producing congruence closure), enabling :meth:`EGraph.explain` and
:meth:`EGraph.extract` to produce minimal, step-by-step, replayable
:class:`EquivalenceProof` certificates.
"""

from __future__ import annotations

from lanky.egraph.cancellation import (  # noqa: F401
    CANCELLATION_RULES,
    CancellationCostModel,
    CancellationRewriteResult,
    eclass_is_nonneg,
    eclass_is_pos,
    rewrite_cancellation_free,
    verify_cancellation_rewrite,
)
from lanky.egraph.engine import EGraph
from lanky.egraph.interop import fma, from_term, to_term, verify_proof_with_lanky
from lanky.egraph.rules import (  # noqa: F401
    DEFAULT_RULES,
    FMA_RULES,
    HORNER_RULES,
    RECURRENCE_RULES,
    RING_RULES,
    SEMIRING_RULES,
    SimplifyResult,
    _dedup_rules,
    _pattern_has_negative_const,
    _pattern_has_op,
    expr_cost,
    simplify_with_proof,
)
from lanky.egraph.types import (  # noqa: F401
    _INFIX_OPS,
    AstSizeCost,
    CostModel,
    CseCostModel,
    EClassId,
    ENode,
    EquivalenceProof,
    Expr,
    NotEquivalentError,
    OpCostModel,
    PatNode,
    Pattern,
    PatVar,
    ProofStep,
    ProofVerificationResult,
    RewriteRule,
    SaturationStats,
    _as_expr,
    _as_pattern,
    _eval_exact_const,
    _instantiate_pattern_expr,
    _is_fraction,
    _normalize_const,
    _PatOps,
    _pattern_vars,
    _ProofEdge,
    _prune_proof_steps,
    _replace_at,
    _subterm_at,
    _WitnessTree,
    const,
    render_expr,
    replay_proof,
    var,
)

__all__ = [
    "AstSizeCost",
    "CANCELLATION_RULES",
    "CancellationCostModel",
    "CancellationRewriteResult",
    "CostModel",
    "CseCostModel",
    "DEFAULT_RULES",
    "EClassId",
    "EGraph",
    "ENode",
    "EquivalenceProof",
    "Expr",
    "FMA_RULES",
    "HORNER_RULES",
    "NotEquivalentError",
    "OpCostModel",
    "PatNode",
    "PatVar",
    "Pattern",
    "ProofStep",
    "ProofVerificationResult",
    "RECURRENCE_RULES",
    "RING_RULES",
    "RewriteRule",
    "SEMIRING_RULES",
    "SaturationStats",
    "SimplifyResult",
    "const",
    "eclass_is_nonneg",
    "eclass_is_pos",
    "expr_cost",
    "fma",
    "from_term",
    "render_expr",
    "replay_proof",
    "rewrite_cancellation_free",
    "simplify_with_proof",
    "to_term",
    "var",
    "verify_cancellation_rewrite",
    "verify_proof_with_lanky",
]
