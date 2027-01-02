"""lanky: mathematics written as Python, that you can run and check.

Property testing, SymPy, Lean and plug-ins check a statement.
Annotations are evaluated in a symbolic scope to build terms, and evaluated at
concrete values as property tests. Top-level exports are loaded lazily (PEP 562)
so ``import lanky`` stays fast and never pulls in numpy, pymbolic, or oracles
until needed.
"""

from __future__ import annotations

import importlib

__version__ = "0.20.0"

_EXPORTS: dict[str, tuple[str, str | None]] = {
    "algebra": ("lanky.algebra", None),
    "calculus": ("lanky.calculus", None),
    "DifferentiationError": ("lanky.calculus", "DifferentiationError"),
    "TaylorExpansion": ("lanky.calculus", "TaylorExpansion"),
    "TaylorIdentityResult": ("lanky.calculus", "TaylorIdentityResult"),
    "diff": ("lanky.calculus", "diff"),
    "grad": ("lanky.calculus", "grad"),
    "hessian": ("lanky.calculus", "hessian"),
    "jacobian": ("lanky.calculus", "jacobian"),
    "laplacian": ("lanky.calculus", "laplacian"),
    "taylor_coefficients": ("lanky.calculus", "taylor_coefficients"),
    "taylor_expand": ("lanky.calculus", "taylor_expand"),
    "taylor_identity_obligation": ("lanky.calculus", "taylor_identity_obligation"),
    "taylor_series": ("lanky.calculus", "taylor_series"),
    "verify_taylor_identity": ("lanky.calculus", "verify_taylor_identity"),
    "check": ("lanky.check", None),
    "check_path": ("lanky.check", "check_path"),
    "diagnose": ("lanky.diagnose", None),
    "egraph": ("lanky.egraph", None),
    "CANCELLATION_RULES": ("lanky.egraph", "CANCELLATION_RULES"),
    "CancellationCostModel": ("lanky.egraph", "CancellationCostModel"),
    "CancellationRewriteResult": ("lanky.egraph", "CancellationRewriteResult"),
    "CseCostModel": ("lanky.egraph", "CseCostModel"),
    "RECURRENCE_RULES": ("lanky.egraph", "RECURRENCE_RULES"),
    "SimplifyResult": ("lanky.egraph", "SimplifyResult"),
    "rewrite_cancellation_free": ("lanky.egraph", "rewrite_cancellation_free"),
    "simplify_with_proof": ("lanky.egraph", "simplify_with_proof"),
    "verify_cancellation_rewrite": ("lanky.egraph", "verify_cancellation_rewrite"),
    "ArithSafetyReport": ("lanky.diagnose", "ArithSafetyReport"),
    "CancellationAudit": ("lanky.diagnose", "CancellationAudit"),
    "CancellationHotspot": ("lanky.diagnose", "CancellationHotspot"),
    "ClaimDiagnosis": ("lanky.diagnose", "ClaimDiagnosis"),
    "CondBoundCert": ("lanky.diagnose", "CondBoundCert"),
    "GuardedBranch": ("lanky.diagnose", "GuardedBranch"),
    "GuardedIf": ("lanky.diagnose", "GuardedIf"),
    "PiecewiseBranch": ("lanky.diagnose", "PiecewiseBranch"),
    "PiecewiseProofBundle": ("lanky.diagnose", "PiecewiseProofBundle"),
    "PiecewiseSafeTerm": ("lanky.diagnose", "PiecewiseSafeTerm"),
    "PiecewiseSynthesisResult": ("lanky.diagnose", "PiecewiseSynthesisResult"),
    "SafetyObligation": ("lanky.diagnose", "SafetyObligation"),
    "ViolatedSubexpr": ("lanky.diagnose", "ViolatedSubexpr"),
    "arith_safety_obligations": ("lanky.diagnose", "arith_safety_obligations"),
    "audit_cancellation": ("lanky.diagnose", "audit_cancellation"),
    "check_arith_safety": ("lanky.diagnose", "check_arith_safety"),
    "diagnose_claim": ("lanky.diagnose", "diagnose_claim"),
    "shrink_counterexample": ("lanky.diagnose", "shrink_counterexample"),
    "synthesize_safe_piecewise": ("lanky.diagnose", "synthesize_safe_piecewise"),
    "FloatFormatCert": ("lanky.intervals", "FloatFormatCert"),
    "FloatFormatHotspot": ("lanky.intervals", "FloatFormatHotspot"),
    "FloatFormatSpec": ("lanky.intervals", "FloatFormatSpec"),
    "IEEE_FORMATS": ("lanky.intervals", "IEEE_FORMATS"),
    "certify_float_format": ("lanky.intervals", "certify_float_format"),
    "certify_csr_disjoint_writes": ("lanky.hpc", "certify_csr_disjoint_writes"),
    "ErrorBudgetCert": ("lanky.proof_ir", "ErrorBudgetCert"),
    "bernstein_ellipse_bound": ("lanky.proof_ir", "bernstein_ellipse_bound"),
    "multipole_truncation_bound": ("lanky.proof_ir", "multipole_truncation_bound"),
    "trapezoidal_strip_bound": ("lanky.proof_ir", "trapezoidal_strip_bound"),
    "hpc": ("lanky.hpc", None),
    "interop": ("lanky.interop", None),
    "known": ("lanky.known", None),
    "Condition": ("lanky.conditions", "Condition"),
    "ConditionNotMet": ("lanky.conditions", "ConditionNotMet"),
    "Conditions": ("lanky.conditions", "Conditions"),
    "condition": ("lanky.conditions", "condition"),
    "Fact": ("lanky.ledger", "Fact"),
    "Ledger": ("lanky.ledger", "Ledger"),
    "Status": ("lanky.ledger", "Status"),
    "Support": ("lanky.ledger", "Support"),
    "fact_id": ("lanky.ledger", "fact_id"),
    "Executor": ("lanky.plugins", "Executor"),
    "LemmaLibrary": ("lanky.plugins", "LemmaLibrary"),
    "Oracle": ("lanky.plugins", "Oracle"),
    "ProvenanceClassifier": ("lanky.plugins", "ProvenanceClassifier"),
    "Registry": ("lanky.plugins", "Registry"),
    "TacticStrategy": ("lanky.plugins", "TacticStrategy"),
    "Theory": ("lanky.plugins", "Theory"),
    "Verb": ("lanky.plugins", "Verb"),
    "registry": ("lanky.plugins", "registry"),
    "Bool": ("lanky.prelude", "Bool"),
    "Complex": ("lanky.prelude", "Complex"),
    "Fin": ("lanky.prelude", "Fin"),
    "Fn": ("lanky.prelude", "Fn"),
    "Int": ("lanky.prelude", "Int"),
    "Nat": ("lanky.prelude", "Nat"),
    "Prop": ("lanky.prelude", "Prop"),
    "Real": ("lanky.prelude", "Real"),
    "Sort": ("lanky.prelude", "Sort"),
    "Rewrite": ("lanky.rewrites", "Rewrite"),
    "RewriteTerm": ("lanky.rewrites", "RewriteTerm"),
    "rewrite": ("lanky.rewrites", "rewrite"),
    "by": ("lanky.surface", "by"),
    "Abs": ("lanky.terms", "Abs"),
    "Dim": ("lanky.terms", "Dim"),
    "Elementary": ("lanky.terms", "Elementary"),
    "Exists": ("lanky.terms", "Exists"),
    "Forall": ("lanky.terms", "Forall"),
    "HasSum": ("lanky.terms", "HasSum"),
    "MixedPartial": ("lanky.terms", "MixedPartial"),
    "Scope": ("lanky.terms", "Scope"),
    "Sum": ("lanky.terms", "Sum"),
    "Undecided": ("lanky.terms", "Undecided"),
    "Var": ("lanky.terms", "Var"),
    "abs_": ("lanky.terms", "abs_"),
    "conj": ("lanky.terms", "conj"),
    "dims": ("lanky.terms", "dims"),
    "evaluate": ("lanky.terms", "evaluate"),
    "exists": ("lanky.terms", "exists"),
    "exp": ("lanky.terms", "exp"),
    "forall": ("lanky.terms", "forall"),
    "has_sum": ("lanky.terms", "has_sum"),
    "imag": ("lanky.terms", "imag"),
    "log": ("lanky.terms", "log"),
    "mixed_partial": ("lanky.terms", "mixed_partial"),
    "opaque": ("lanky.terms", "opaque"),
    "real": ("lanky.terms", "real"),
    "render": ("lanky.terms", "render"),
    "sqrt": ("lanky.terms", "sqrt"),
    "sum": ("lanky.terms", "sum_"),
    "CitedClaim": ("lanky.theory", "CitedClaim"),
    "Claim": ("lanky.theory", "Claim"),
    "claim": ("lanky.theory", "claim"),
    "proof_ir": ("lanky.proof_ir", None),
    "traits": ("lanky.traits", None),
    "visitor": ("lanky.visitor", None),
}



def _library() -> dict[str, object]:
    """The functions of :mod:`lanky.functions`, by name."""
    from lanky.definitions import library

    return library()


def __getattr__(name: str) -> object:
    if name == "__all__":
        return sorted({*_EXPORTS, *_library(), "__version__"})
    target = _EXPORTS.get(name)
    if target is None:
        if not name.startswith("_") and name in _library():
            globals()[name] = _library()[name]
            return globals()[name]
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr = target
    mod = importlib.import_module(mod_name)
    value = mod if attr is None else getattr(mod, attr)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__getattr__("__all__")))
