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

from lanky.diagnose.cancellation import (  # noqa: F401
    DEFAULT_MAX_COND,
    CancellationAudit,
    CancellationHotspot,
    CondBoundCert,
    audit_cancellation,
)
from lanky.diagnose.core import (  # noqa: F401
    _COMPLEX_BOUNDARIES,
    _EXP_INT_BOUNDARIES,
    _EXP_NAT_BOUNDARIES,
    _GAPS,
    _INT_BOUNDARIES,
    _MAX_EXP_BOUND,
    _MAX_SIZE_BOUND,
    _NAT_BOUNDARIES,
    _REAL_BOUNDARIES,
    _SIZE_INT_BOUNDARIES,
    _SIZE_NAT_BOUNDARIES,
    ArithSafetyReport,
    ClaimDiagnosis,
    DiagnosisStatus,
    ObligationKind,
    ObligationStatus,
    SafetyObligation,
    ViolatedSubexpr,
    _attribute_violation,
    _check_sorts,
    _check_table_shape,
    _clone_context,
    _clone_value,
    _describe_witness,
    _DomainTermVisitor,
    _eval_candidate,
    _ExponentVarsVisitor,
    _extract_exponent_vars,
    _extract_int_constants,
    _extract_scalar_equalities,
    _fmt_assignment,
    _fmt_val,
    _hypotheses_hold,
    _IntConstantsVisitor,
    _normalize_witness,
    _require_claim,
    _try_solve_scalar,
)
from lanky.diagnose.fuzz import (  # noqa: F401
    _boundary_pool_for_sort,
    _complete_assignment,
    _diagnose_term,
    _generate_boundary_partials,
    _make_boundary_table,
    diagnose_claim,
)
from lanky.diagnose.safety import (  # noqa: F401
    _bounds_condition,
    _comparison_ge,
    _comparison_ne,
    _conjoin_terms,
    _contains_divisor,
    _contains_node,
    _disjuncts,
    _is_nat_expr,
    _is_nat_sort,
    _is_nonzero_literal,
    _is_symmetric_abs_diff,
    _IsNatExprVisitor,
    _split_sum_terms,
    _sum_of,
    _verify_obligation_with_lean,
    _wrap_obligation_term,
    arith_safety_obligations,
    check_arith_safety,
)
from lanky.diagnose.shrink import (  # noqa: F401
    _adapt_dependents,
    _context_complexity,
    _default_zero_for_sort,
    _resize_table,
    _shrink_context,
    _shrink_int_candidates,
    _shrink_real_candidates,
    _value_complexity,
    shrink_counterexample,
)

__all__ = [
    "ArithSafetyReport",
    "CancellationAudit",
    "CancellationHotspot",
    "ClaimDiagnosis",
    "CondBoundCert",
    "DEFAULT_MAX_COND",
    "GuardedBranch",
    "GuardedIf",
    "GuardedTermNode",
    "PiecewiseBranch",
    "PiecewiseProofBundle",
    "PiecewiseSafeTerm",
    "PiecewiseSynthesisResult",
    "SafetyObligation",
    "ViolatedSubexpr",
    "arith_safety_obligations",
    "audit_cancellation",
    "check_arith_safety",
    "diagnose_claim",
    "shrink_counterexample",
    "synthesize_safe_piecewise",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "GuardedBranch": ("lanky.diagnose._piecewise_synth", "GuardedBranch"),
    "GuardedIf": ("lanky.diagnose._piecewise_synth", "GuardedIf"),
    "GuardedTermNode": ("lanky.diagnose._piecewise_synth", "GuardedTermNode"),
    "PiecewiseBranch": ("lanky.diagnose._piecewise_synth", "PiecewiseBranch"),
    "PiecewiseProofBundle": ("lanky.diagnose._piecewise_synth", "PiecewiseProofBundle"),
    "PiecewiseSafeTerm": ("lanky.diagnose._piecewise_synth", "PiecewiseSafeTerm"),
    "PiecewiseSynthesisResult": ("lanky.diagnose._piecewise_synth", "PiecewiseSynthesisResult"),
    "synthesize_safe_piecewise": ("lanky.diagnose._piecewise_synth", "synthesize_safe_piecewise"),
}


def __getattr__(name: str) -> object:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    mod_name, attr = target
    value = getattr(importlib.import_module(mod_name), attr)
    globals()[name] = value
    return value
