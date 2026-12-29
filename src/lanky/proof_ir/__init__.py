"""Public, backend-agnostic unified ProofIR & ObligationIR package.

Unifies written proofs (:mod:`lanky.proofs`), proof obligations, E-graph
:class:`~lanky.egraph.types.EquivalenceProof` certificates, interval enclosures,
and external oracle verdicts into one immutable, content-addressed,
JSON-serializable IR with exact evidence-tier labels.

Exports are loaded lazily (PEP 562) so ``import lanky.proof_ir`` avoids pulling
in serialization or lowering dependencies until accessed.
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
    "lanky.proof_ir.lower": (
        "domain_guard_obligations",
        "lower_proof_to_ir",
        "obligation_from_claim",
        "obligation_from_fact",
        "obligation_from_proof",
        "obligation_to_term",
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
