"""Backend-agnostic ProofIR & ObligationIR: content-addressed obligations and certificates.

When to use / Gotchas:
    * Use :class:`Obligation` to package typed parameters, hypotheses, and a
      goal, and :class:`Certificate` to record verdicts with exact
      :class:`EvidenceTier` labels (blanket ``"verified"`` raises ``ValueError``).
    * Every node round-trips cleanly via ``to_dict()`` / ``from_dict()`` and
      exposes a deterministic SHA-256 ``digest()``.
    * Exports load lazily (PEP 562) in ``< 5 ms`` with zero Lean/SymPy/NumPy
      imports.

Example:
    >>> from lanky.ir import Comparison, Var
    >>> from lanky.prelude import Int
    >>> from lanky.proof_ir import Obligation
    >>> x = Var("x")
    >>> ob = Obligation(id="sq", params=(("x", Int),), goal=Comparison(x * x, ">=", 0))
    >>> len(ob.digest()) == 64
    True

Trust / Evidence:
    Untrusted proof-exchange format (outside the Lean TCB). Individual
    :class:`Certificate` objects declare ``lean-proved``, ``egraph-proved``,
    ``interval-proved``, ``isl-decided``, ``cas-checked``,
    ``numerically-tested``, or ``refuted``.
"""

from __future__ import annotations

import importlib

_SUBMODULE_EXPORTS: dict[str, tuple[str, ...]] = {
    "lanky.proof_ir.error_budget": (
        "ERROR_BUDGET_MODELS",
        "ErrorBudgetCert",
        "bernstein_ellipse_bound",
        "multipole_truncation_bound",
        "trapezoidal_strip_bound",
    ),
    "lanky.proof_ir.lattice": (
        "EVIDENCE_TIER_RANK",
        "TRUSTED_LEAN_AXIOMS",
        "ProofStatus",
        "SoundnessError",
        "assert_not_refuted",
        "can_waive",
        "is_valid_lean_witness",
        "merge_evidence_tiers",
        "upgrade_to_lean_proved",
        "waive_obligation",
    ),
    "lanky.proof_ir.lower": (
        "domain_guard_obligations",
        "lower_proof_to_ir",
        "obligation_from_claim",
        "obligation_from_fact",
        "obligation_from_proof",
        "obligation_to_term",
    ),
    "lanky.proof_ir.rank_invariance": (
        "DEFAULT_NONZERO_SENTINELS",
        "REDUCTION_STRATEGIES",
        "RankInvarianceObligation",
        "WRITE_KINDS",
    ),
    "lanky.proof_ir.schedule": (
        "DEPENDENCE_KINDS",
        "MemoryDependence",
        "ScheduleOrderObligation",
    ),
    "lanky.proof_ir.serde": (
        "SCHEMA_VERSION",
        "certificate_from_dict",
        "certificate_to_dict",
        "deserialize_domain",
        "deserialize_term",
        "justification_from_dict",
        "justification_to_dict",
        "obligation_from_dict",
        "obligation_to_dict",
        "origin_from_dict",
        "origin_to_dict",
        "proof_node_from_dict",
        "proof_node_to_dict",
        "serialize_domain",
        "serialize_term",
    ),
    "lanky.proof_ir.types": (
        "CERTIFICATE_STATUSES",
        "EVIDENCE_TIERS",
        "ROUNDING_SCHEMES",
        "AlgebraicIdentity",
        "AlgebraicRewrite",
        "AssertStep",
        "CaseSplit",
        "Certificate",
        "ChainLink",
        "ChainStep",
        "Discharge",
        "EvidenceTier",
        "ExternalOracle",
        "Hole",
        "Induction",
        "IntervalCert",
        "Justification",
        "LemmaRef",
        "Obligation",
        "Origin",
        "ProofNode",
        "RoundingCert",
    ),
}

_EXPORTS: dict[str, str] = {
    name: mod_name for mod_name, names in _SUBMODULE_EXPORTS.items() for name in names
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> object:
    mod_name = _EXPORTS.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(mod_name), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
