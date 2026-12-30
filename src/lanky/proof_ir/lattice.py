"""Soundness-by-construction ProofStatus lattice and Lean witness capability checks.

Enforces two core Trusted Computing Base (TCB) invariants in pure Python with
zero Lean/SymPy/NumPy/pymbolic imports:

1. **Absorbing ``REFUTED`` bottom (``⊥``)**:
   A refuted obligation or certificate can never be waived, upgraded, or masked
   by combining evidence tiers. :func:`can_waive`, :func:`waive_obligation`,
   :func:`merge_evidence_tiers`, and :func:`upgrade_to_lean_proved` enforce
   this strictly, raising :class:`SoundnessError` (a :class:`ValueError`
   subclass) on any attempted violation.
2. **Unforgeable ``lean-proved`` witness enforcement**:
   ``evidence_tier="lean-proved"`` certificates can only be minted live via
   :func:`upgrade_to_lean_proved` with a genuine, runtime-sealed
   ``LeanProofWitness`` minted inside ``src/lanky/backends/lean/``. Persisted
   JSON certificates deserialized via :func:`~lanky.proof_ir.certificate_from_dict`
   are validated for witness consistency and explicitly marked
   ``cert.is_deserialized == True`` (``cert.has_live_lean_witness == False``).
"""

from __future__ import annotations

import enum
import re
import weakref
from collections.abc import Iterable, Mapping
from typing import Any

from lanky.proof_ir.types import Certificate, EvidenceTier, Obligation, ProofNode

__all__ = [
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
]


class SoundnessError(ValueError):
    """Raised when an operation would violate the ProofIR soundness lattice or TCB."""


class ProofStatus(enum.StrEnum):
    """Canonical lifecycle statuses for proof obligations and certificates.

    ``REFUTED`` is the absorbing bottom (``⊥``): once an obligation is refuted
    by a valid counterexample, it can never transition to ``WAIVED`` or any
    proved tier.
    """

    PROVED = "proved"
    DECIDED = "decided"
    CHECKED = "checked"
    TESTED = "tested"
    WAIVED = "waived"
    UNPROVED = "unproved"
    DECLINED = "declined"
    REFUTED = "refuted"


#: Axioms permitted in a kernel-checked Lean 4 proof witness.
TRUSTED_LEAN_AXIOMS: frozenset[str] = frozenset(
    {"propext", "Classical.choice", "Quot.sound"}
)

#: Strength order of evidence tiers; ``REFUTED`` is absorbing bottom (``-1``).
EVIDENCE_TIER_RANK: dict[EvidenceTier | None, int] = {
    EvidenceTier.REFUTED: -1,
    None: 0,
    EvidenceTier.NUMERICALLY_TESTED: 1,
    EvidenceTier.CAS_CHECKED: 2,
    EvidenceTier.INTERVAL_PROVED: 3,
    EvidenceTier.EGRAPH_PROVED: 4,
    EvidenceTier.ISL_DECIDED: 5,
    EvidenceTier.LEAN_PROVED: 6,
}

_VALID_STATUS_STRS: frozenset[str] = frozenset(s.value for s in ProofStatus)
_VALID_TIER_STRS: frozenset[str] = frozenset(t.value for t in EvidenceTier)
_SHA256_HEX_RE = re.compile(r"\A[0-9a-f]{64}\Z")
_WITNESS_MODULE = "lanky.backends.lean.witness"
_WITNESS_CLASS_NAME = "LeanProofWitness"

# Process-private registry of genuinely minted LeanProofWitness instances.
# WeakSet ensures witnesses do not leak memory while preventing forging via
# duck-typing, subclassing, or object.__new__.
_MINTED_WITNESSES: weakref.WeakSet[Any] = weakref.WeakSet()


# {{{ LeanProofWitness capability verification (Lean-free)


def _validate_witness_fields(
    *,
    lean_version: Any,
    file_sha256: Any,
    axioms: Any,
    exit_code: Any,
    has_sorry: Any,
    label: str = "LeanProofWitness",
) -> None:
    if not isinstance(lean_version, str) or not lean_version.strip():
        raise SoundnessError(
            f"{label}.lean_version must be a non-empty string, got {lean_version!r}"
        )
    if not isinstance(file_sha256, str) or _SHA256_HEX_RE.match(file_sha256) is None:
        raise SoundnessError(
            f"{label}.file_sha256 must be a 64-char lowercase hex SHA-256, got {file_sha256!r}"
        )
    if type(exit_code) is not int or exit_code != 0:
        raise SoundnessError(f"{label}.exit_code must be exact int 0, got {exit_code!r}")
    if has_sorry is not False:
        raise SoundnessError(f"{label}.has_sorry must be False, got {has_sorry!r}")
    if not isinstance(axioms, tuple | list):
        raise SoundnessError(f"{label}.axioms must be a tuple/list of strings, got {type(axioms)}")
    untrusted = [
        str(ax) for ax in axioms if not isinstance(ax, str) or ax not in TRUSTED_LEAN_AXIOMS
    ]
    if untrusted:
        raise SoundnessError(
            f"{label} depends on untrusted axiom(s) {untrusted!r}; "
            f"allowed axioms are {sorted(TRUSTED_LEAN_AXIOMS)}"
        )


def _register_lean_witness(witness: Any) -> None:
    """Internal registration hook called exclusively by ``lanky.backends.lean.witness``."""
    cls = type(witness)
    if cls.__module__ != _WITNESS_MODULE or cls.__name__ != _WITNESS_CLASS_NAME:
        raise SoundnessError(
            f"Only {_WITNESS_MODULE}.{_WITNESS_CLASS_NAME} may be registered as a Lean witness, "
            f"got {cls.__module__}.{cls.__name__}"
        )
    _validate_witness_fields(
        lean_version=getattr(witness, "lean_version", None),
        file_sha256=getattr(witness, "file_sha256", None),
        axioms=getattr(witness, "axioms", None),
        exit_code=getattr(witness, "exit_code", None),
        has_sorry=getattr(witness, "has_sorry", None),
    )
    _MINTED_WITNESSES.add(witness)


def is_valid_lean_witness(witness: Any) -> bool:
    """Return ``True`` iff ``witness`` is a genuine, live-minted ``LeanProofWitness``."""
    if witness is None:
        return False
    cls = type(witness)
    if cls.__module__ != _WITNESS_MODULE or cls.__name__ != _WITNESS_CLASS_NAME:
        return False
    try:
        if witness not in _MINTED_WITNESSES:
            return False
    except TypeError:
        return False
    try:
        _validate_witness_fields(
            lean_version=witness.lean_version,
            file_sha256=witness.file_sha256,
            axioms=witness.axioms,
            exit_code=witness.exit_code,
            has_sorry=witness.has_sorry,
        )
    except (AttributeError, SoundnessError):
        return False
    return True


def _validate_persisted_lean_metadata(metadata: Mapping[str, Any]) -> None:
    """Validate optional witness metadata on persisted JSON ``lean-proved`` certificates."""
    raw_witness = metadata.get("lean_witness")
    if raw_witness is None:
        return
    if not isinstance(raw_witness, Mapping):
        raise SoundnessError(
            f"Persisted lean_witness metadata must be a mapping, got {type(raw_witness).__name__}"
        )
    _validate_witness_fields(
        lean_version=raw_witness.get("lean_version"),
        file_sha256=raw_witness.get("file_sha256"),
        axioms=raw_witness.get("axioms"),
        exit_code=raw_witness.get("exit_code"),
        has_sorry=raw_witness.get("has_sorry"),
        label="Persisted lean_witness",
    )


# }}}


# {{{ Absorbing REFUTED ProofStatus lattice helpers


def _is_refuted_value(value: Any) -> bool:
    if isinstance(value, Certificate):
        return (
            value.is_refuted
            or value.status == ProofStatus.REFUTED.value
            or value.evidence_tier == EvidenceTier.REFUTED.value
        )
    if value is None:
        return False
    if isinstance(value, ProofStatus):
        return value is ProofStatus.REFUTED
    if isinstance(value, EvidenceTier):
        return value is EvidenceTier.REFUTED
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm not in _VALID_STATUS_STRS and norm not in _VALID_TIER_STRS:
            raise ValueError(
                f"Unknown ProofStatus/EvidenceTier {value!r}; expected one of "
                f"{sorted(_VALID_STATUS_STRS | _VALID_TIER_STRS)}"
            )
        return norm == ProofStatus.REFUTED.value
    raise TypeError(
        f"Expected ProofStatus, EvidenceTier, Certificate, str, or None, got {type(value).__name__}"
    )


def can_waive(status: ProofStatus | EvidenceTier | Certificate | str | None) -> bool:
    """Return ``True`` iff ``status`` may be waived (``REFUTED`` is absorbing ``⊥``)."""
    return not _is_refuted_value(status)


def assert_not_refuted(
    value: ProofStatus | EvidenceTier | Certificate | str | None,
    *,
    action: str = "transition",
) -> None:
    """Raise :class:`SoundnessError` if ``value`` is ``REFUTED`` (absorbing bottom ``⊥``)."""
    if _is_refuted_value(value):
        raise SoundnessError(
            f"Cannot {action} a REFUTED obligation/certificate: REFUTED is absorbing bottom (⊥)"
        )


def waive_obligation(
    obligation: Obligation | Certificate | Any,
    reason: str,
    *,
    prior: Certificate | None = None,
    status: ProofStatus | EvidenceTier | str | None = None,
    actor: str = "",
    metadata: Mapping[str, Any] | None = None,
) -> Certificate:
    """Explicitly waive an unsettled obligation or certificate, refusing ``REFUTED``.

    ``REFUTED`` is an absorbing bottom (``⊥``): attempting to waive a refuted
    :class:`Certificate`, or an :class:`Obligation` whose ``prior`` certificate
    or ``status`` is ``REFUTED``, raises :class:`SoundnessError`.
    """
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("waive_obligation requires a non-empty reason string")

    extra_meta = dict(metadata) if metadata is not None else {}
    if actor:
        extra_meta["waived_by"] = str(actor)

    if isinstance(obligation, Certificate):
        if not can_waive(obligation):
            raise SoundnessError(
                f"Cannot waive REFUTED certificate {obligation.obligation_id!r}: "
                "REFUTED is absorbing bottom (⊥)"
            )
        if prior is not None and not can_waive(prior):
            raise SoundnessError(
                f"Cannot waive certificate {obligation.obligation_id!r} with REFUTED prior: "
                "REFUTED is absorbing bottom (⊥)"
            )
        if status is not None and not can_waive(status):
            raise SoundnessError(
                f"Cannot waive certificate {obligation.obligation_id!r} with REFUTED status: "
                "REFUTED is absorbing bottom (⊥)"
            )
        merged_meta = {
            **dict(obligation.metadata),
            **extra_meta,
            "waived_reason": reason.strip(),
            "waived_from_status": obligation.status,
            "waived_from_tier": obligation.evidence_tier,
        }
        return Certificate(
            obligation_id=obligation.obligation_id,
            status=ProofStatus.WAIVED.value,
            evidence_tier=None,
            proof=None,
            counterexample=None,
            backend="waiver",
            metadata=merged_meta,
        )

    ob_id = getattr(obligation, "id", None)
    digest_fn = getattr(obligation, "digest", None)
    if not isinstance(ob_id, str) or not ob_id.strip() or not callable(digest_fn):
        raise TypeError(
            "waive_obligation expects an Obligation, ProofIR obligation node, or Certificate, "
            f"got {type(obligation).__name__}"
        )

    if prior is not None:
        if not isinstance(prior, Certificate):
            raise TypeError(f"prior must be a Certificate or None, got {type(prior).__name__}")
        if prior.obligation_id != ob_id:
            raise ValueError(
                f"prior certificate obligation_id {prior.obligation_id!r} does not match "
                f"obligation {ob_id!r}"
            )
        if not can_waive(prior):
            raise SoundnessError(
                f"Cannot waive REFUTED obligation {ob_id!r}: REFUTED is absorbing bottom (⊥)"
            )
    if status is not None and not can_waive(status):
        raise SoundnessError(
            f"Cannot waive obligation {ob_id!r} with REFUTED status: "
            "REFUTED is absorbing bottom (⊥)"
        )

    merged_meta = {
        **extra_meta,
        "obligation_digest": str(digest_fn()),
        "waived_reason": reason.strip(),
    }
    if prior is not None:
        merged_meta["waived_from_status"] = prior.status
        merged_meta["waived_from_tier"] = prior.evidence_tier
    elif status is not None:
        merged_meta["waived_from_status"] = str(status)

    return Certificate(
        obligation_id=ob_id,
        status=ProofStatus.WAIVED.value,
        evidence_tier=None,
        proof=None,
        counterexample=None,
        backend="waiver",
        metadata=merged_meta,
    )


def _normalize_tier(item: Any) -> EvidenceTier | None:
    if isinstance(item, Certificate):
        if item.is_refuted or item.status == ProofStatus.REFUTED.value:
            return EvidenceTier.REFUTED
        item = item.evidence_tier
    if item is None:
        return None
    if isinstance(item, EvidenceTier):
        return item
    if isinstance(item, str):
        if item not in _VALID_TIER_STRS:
            raise ValueError(
                f"Invalid evidence tier {item!r}; must be one of {sorted(_VALID_TIER_STRS)} "
                "(never blanket 'verified')"
            )
        return EvidenceTier(item)
    raise TypeError(
        f"Expected EvidenceTier, Certificate, str, or None, got {type(item).__name__}"
    )


def merge_evidence_tiers(*tiers: Any) -> EvidenceTier | None:
    """Lattice meet of evidence tiers with ``REFUTED`` as absorbing bottom (``⊥``).

    Accepts either variadic tier arguments or a single iterable of tiers /
    :class:`Certificate` objects. Returns the weakest tier across all inputs:
    if *any* input is ``REFUTED``, returns :attr:`EvidenceTier.REFUTED`
    regardless of stronger tiers or ``None``.
    """
    items: list[Any]
    if len(tiers) == 1 and isinstance(tiers[0], Iterable) and not isinstance(
        tiers[0], (str, bytes, Certificate)
    ):
        items = list(tiers[0])
    else:
        items = list(tiers)
    if not items:
        raise ValueError("merge_evidence_tiers requires at least one evidence tier")

    normalized = [_normalize_tier(item) for item in items]
    if any(t is EvidenceTier.REFUTED for t in normalized):
        return EvidenceTier.REFUTED
    return min(normalized, key=lambda t: EVIDENCE_TIER_RANK[t])


def upgrade_to_lean_proved(
    cert: Certificate,
    witness: Any,
    *,
    proof: ProofNode | None = None,
    backend: str = "lean",
    extra_metadata: Mapping[str, Any] | None = None,
) -> Certificate:
    """Upgrade ``cert`` to ``evidence_tier="lean-proved"`` using a genuine ``LeanProofWitness``.

    Enforces:
    * ``cert`` must not be ``REFUTED`` (absorbing bottom ``⊥`` -> :class:`SoundnessError`).
    * ``witness`` must be a live, runtime-sealed ``LeanProofWitness`` minted inside
      ``src/lanky/backends/lean/`` (refuses raw ``"lean-proved"``, dicts, fake
      objects, ``has_sorry=True``, ``exit_code != 0``, or untrusted axioms).
    * If both ``cert`` and ``witness`` carry an ``obligation_digest``, they must match.
    """
    if not isinstance(cert, Certificate):
        raise TypeError(f"upgrade_to_lean_proved expects a Certificate, got {type(cert).__name__}")
    assert_not_refuted(cert, action="upgrade")
    if not is_valid_lean_witness(witness):
        raise SoundnessError(
            "upgrade_to_lean_proved requires a genuine LeanProofWitness minted by "
            f"lanky.backends.lean after live Lean verification, got {type(witness).__name__}"
        )

    cert_digest = cert.metadata.get("obligation_digest")
    witness_digest = getattr(witness, "obligation_digest", None)
    if (
        cert_digest is not None
        and witness_digest is not None
        and str(cert_digest) != str(witness_digest)
    ):
        raise SoundnessError(
            f"LeanProofWitness obligation_digest {witness_digest!r} does not match "
            f"certificate obligation_digest {cert_digest!r}"
        )

    witness_meta = {
        "lean_version": witness.lean_version,
        "file_sha256": witness.file_sha256,
        "axioms": list(witness.axioms),
        "exit_code": witness.exit_code,
        "has_sorry": witness.has_sorry,
        "verification_mode": getattr(witness, "verification_mode", "live-lean"),
    }
    merged_meta: dict[str, Any] = {
        **dict(cert.metadata),
        **(dict(extra_metadata) if extra_metadata is not None else {}),
        "lean_witness": witness_meta,
        "lean_version": witness.lean_version,
        "lean_checked": True,
    }
    if cert.evidence_tier is not None and "replayed_from" not in merged_meta:
        merged_meta["replayed_from"] = cert.evidence_tier

    return Certificate._from_lean_witness(
        obligation_id=cert.obligation_id,
        witness=witness,
        proof=proof if proof is not None else cert.proof,
        backend=backend,
        metadata=merged_meta,
    )


# }}}
