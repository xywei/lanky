"""Backend-agnostic ProofIR & ObligationIR core types.

Defines immutable, content-addressed, JSON-serializable ADTs for:

- :class:`Origin`: source location / provenance metadata.
- :class:`Obligation`: typed mathematical goal with parameters, hypotheses, and tags.
- :class:`Justification` ADT: :class:`AlgebraicRewrite`, :class:`IntervalCert`,
  :class:`RoundingCert`, :class:`LemmaRef`, :class:`AlgebraicIdentity`,
  :class:`ExternalOracle`, :class:`Hole`.
- :class:`ProofNode` ADT: :class:`CaseSplit`, :class:`Induction`, :class:`AssertStep`,
  :class:`ChainLink`, :class:`ChainStep`, :class:`Discharge`.
- :class:`Certificate`: structured verdict with exact :class:`EvidenceTier`.

This module imports no Lean backend, SymPy, NumPy, or ``pymbolic``.
"""

from __future__ import annotations

import enum
import hashlib
import json
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields, is_dataclass
from fractions import Fraction
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from lanky.ir.nodes import PropTerm, Term, TermKey

if TYPE_CHECKING:
    from lanky.egraph.types import EquivalenceProof

__all__ = [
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
]


# {{{ Evidence tiers and status vocabulary


class EvidenceTier(enum.StrEnum):
    """Exact evidence-tier labels emitted by proof/check backends.

    Blanket labels such as ``"verified"`` are explicitly forbidden.
    """

    LEAN_PROVED = "lean-proved"
    EGRAPH_PROVED = "egraph-proved"
    INTERVAL_PROVED = "interval-proved"
    CAS_CHECKED = "cas-checked"
    ISL_DECIDED = "isl-decided"
    NUMERICALLY_TESTED = "numerically-tested"
    REFUTED = "refuted"


#: Canonical set of permitted non-``None`` evidence-tier labels.
EVIDENCE_TIERS: frozenset[str] = frozenset(tier.value for tier in EvidenceTier)

#: Canonical set of permitted :attr:`Certificate.status` values.
CERTIFICATE_STATUSES: frozenset[str] = frozenset(
    {"proved", "decided", "checked", "tested", "waived", "refuted", "unproved", "declined"}
)

_UNSETTLED_STATUSES: frozenset[str] = frozenset({"unproved", "declined", "waived"})

_CERT_GATE = threading.local()


# }}}


# {{{ Term-safe structural equality, hashing, and immutability helpers


def _freeze_mapping(mapping: Mapping[str, Any] | None) -> Mapping[str, Any]:
    if mapping is None:
        return MappingProxyType({})
    if isinstance(mapping, MappingProxyType):
        return mapping
    return MappingProxyType(dict(mapping))


def _struct_key(value: Any) -> Any:
    """Convert any IR / Python value into a ``Term``-safe, hashable comparison key."""
    if isinstance(value, Term):
        return TermKey(value)
    if isinstance(value, _StructuralDataclass):
        return value._structural_tuple()
    if isinstance(value, Mapping):
        return tuple(sorted((str(k), _struct_key(v)) for k, v in value.items()))
    if isinstance(value, tuple):
        return tuple(_struct_key(v) for v in value)
    if isinstance(value, list):
        return ("__list__", tuple(_struct_key(v) for v in value))
    if isinstance(value, frozenset):
        return ("__frozenset__", frozenset(_struct_key(v) for v in value))
    if isinstance(value, set):
        return ("__set__", frozenset(_struct_key(v) for v in value))
    if isinstance(value, bool):
        return ("__bool__", value)
    if isinstance(value, (int, float, complex, str, Fraction)) or value is None:
        return value
    if is_dataclass(value) and not isinstance(value, type):
        return (
            type(value),
            tuple((f.name, _struct_key(getattr(value, f.name))) for f in fields(value)),
        )
    return value


def _struct_eq(left: Any, right: Any) -> bool:
    if left is right:
        return True
    if isinstance(left, Term) or isinstance(right, Term):
        if not (isinstance(left, Term) and isinstance(right, Term)):
            return False
        return TermKey(left) == TermKey(right)
    if isinstance(left, _StructuralDataclass) and isinstance(right, _StructuralDataclass):
        if type(left) is not type(right):
            return False
        return all(
            _struct_eq(getattr(left, f.name), getattr(right, f.name)) for f in fields(left)
        )
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        if len(left) != len(right) or set(left.keys()) != set(right.keys()):
            return False
        return all(_struct_eq(left[k], right[k]) for k in left)
    if isinstance(left, tuple) and isinstance(right, tuple):
        return len(left) == len(right) and all(
            _struct_eq(a, b) for a, b in zip(left, right, strict=True)
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _struct_eq(a, b) for a, b in zip(left, right, strict=True)
        )
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left is right
    return bool(left == right)


class _StructuralDataclass:
    """Mixin giving frozen dataclasses ``Term``-safe structural ``__eq__`` and ``__hash__``."""

    def _structural_tuple(self) -> tuple[Any, ...]:
        return (type(self), *(_struct_key(getattr(self, f.name)) for f in fields(self)))  # type: ignore[arg-type]

    def __eq__(self, other: object) -> bool:
        if type(self) is not type(other):
            return NotImplemented
        return _struct_eq(self, other)

    def __hash__(self) -> int:
        return hash(self._structural_tuple())


# }}}


# {{{ Origin & Obligation


@dataclass(frozen=True, eq=False)
class Origin(_StructuralDataclass):
    """Backend-independent source origin for an obligation, proof node, or step."""

    kind: str
    line: int | None = None
    file: str | None = None
    detail: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        if not isinstance(self.kind, str) or not self.kind:
            raise ValueError(f"Origin.kind must be a non-empty string, got {self.kind!r}")
        object.__setattr__(self, "detail", _freeze_mapping(self.detail))

    def to_dict(self) -> dict[str, Any]:
        """Serialize this origin to a JSON-compatible dictionary."""
        from lanky.proof_ir.serde import origin_to_dict

        return origin_to_dict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Origin:
        """Reconstruct an :class:`Origin` from :meth:`to_dict` output."""
        from lanky.proof_ir.serde import origin_from_dict

        return origin_from_dict(data)


@dataclass(frozen=True, eq=False)
class Obligation(_StructuralDataclass):
    """Typed, content-addressed mathematical proof obligation for oracles and replay.

    When to use / Gotchas:
        * Package ``(name, domain_or_sort)`` pairs in ``params`` (keeping
          ``Nat`` / ``Fin[n]`` / ``Refined`` domain guards explicit), assumed
          propositions in ``hypotheses``, and the target proposition in ``goal``.
        * :meth:`digest` hashes ``(params, hypotheses, goal)`` canonically and
          is checked by Lean replay to prevent certificate–obligation mismatch.
        * Use :func:`~lanky.proof_ir.domain_guard_obligations` to extract
          division-by-zero, ``sqrt``, and ``log`` side conditions.

    Example:
        >>> from lanky.ir import Comparison, Var
        >>> from lanky.prelude import Int
        >>> from lanky.proof_ir import Obligation
        >>> x = Var("x")
        >>> ob = Obligation(id="id", params=(("x", Int),), goal=Comparison(x + 0, "==", x))
        >>> ob.id
        'id'

    Trust / Evidence:
        Untrusted problem statement (outside the Lean TCB); verdict strength is
        recorded on the resulting :class:`Certificate`.
    """

    id: str
    params: tuple[tuple[str, Any], ...] = ()
    hypotheses: tuple[PropTerm, ...] = ()
    goal: Any = True
    origin: Origin | None = None
    tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError(f"Obligation.id must be a non-empty string, got {self.id!r}")
        norm_params: list[tuple[str, Any]] = []
        for entry in self.params:
            if not isinstance(entry, tuple | list) or len(entry) != 2:
                raise TypeError(f"Obligation.params entries must be (name, domain), got {entry!r}")
            name, domain = entry
            if not isinstance(name, str) or not name:
                raise TypeError(f"Obligation parameter name must be a non-empty str, got {name!r}")
            norm_params.append((name, domain))
        object.__setattr__(self, "params", tuple(norm_params))
        if isinstance(self.hypotheses, (Term, str)):
            raise TypeError("Obligation.hypotheses must be a sequence of propositions")
        object.__setattr__(self, "hypotheses", tuple(self.hypotheses))
        if isinstance(self.tags, str):
            raise TypeError("Obligation.tags must be a sequence of strings, not a bare str")
        norm_tags = tuple(self.tags)
        for tag in norm_tags:
            if not isinstance(tag, str):
                raise TypeError(f"Obligation.tags entries must be str, got {tag!r}")
        object.__setattr__(self, "tags", norm_tags)
        if self.origin is not None and not isinstance(self.origin, Origin):
            raise TypeError(f"Obligation.origin must be Origin or None, got {type(self.origin)}")

    def digest(self) -> str:
        """Deterministic SHA-256 content-addressed digest of ``(params, hypotheses, goal)``."""
        cached: str | None = self.__dict__.get("_cached_digest")
        if cached is not None:
            return cached
        from lanky.proof_ir.serde import serialize_domain, serialize_term

        payload = {
            "params": [[name, serialize_domain(dom)] for name, dom in self.params],
            "hypotheses": [serialize_term(h) for h in self.hypotheses],
            "goal": serialize_term(self.goal),
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        computed = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        object.__setattr__(self, "_cached_digest", computed)
        return computed

    def to_dict(self) -> dict[str, Any]:
        """Serialize this obligation to a JSON-compatible dictionary."""
        from lanky.proof_ir.serde import obligation_to_dict

        return obligation_to_dict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Obligation:
        """Reconstruct an :class:`Obligation` from :meth:`to_dict` output."""
        from lanky.proof_ir.serde import obligation_from_dict

        return obligation_from_dict(data)


# }}}


# {{{ Justification ADT


class Justification(_StructuralDataclass):
    """Abstract base for structured proof-step justifications."""

    def to_dict(self) -> dict[str, Any]:
        """Serialize this justification to a JSON-compatible dictionary."""
        from lanky.proof_ir.serde import justification_to_dict

        return justification_to_dict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Justification:
        """Reconstruct a :class:`Justification` from :meth:`to_dict` output."""
        from lanky.proof_ir.serde import justification_from_dict

        return justification_from_dict(data)


@dataclass(frozen=True, eq=False)
class AlgebraicRewrite(Justification):
    """Equational proof-carrying rewrite produced by :mod:`lanky.egraph`."""

    proof: EquivalenceProof
    ruleset: str = ""

    def __post_init__(self) -> None:
        from lanky.egraph.types import EquivalenceProof

        if not isinstance(self.proof, EquivalenceProof):
            raise TypeError(
                f"AlgebraicRewrite.proof must be an EquivalenceProof, got {type(self.proof)}"
            )


@dataclass(frozen=True, eq=False)
class IntervalCert(Justification):
    """Exact interval enclosure or IEEE-754 rounding bound certificate.

    Preserves exact ``Fraction`` input boxes (``bounds`` and per-leaf
    ``subdivisions``) and output enclosures (``output_bounds``) so downstream
    backends (such as Lean 4 proof replay) can replay interval certificates
    without re-running interval subdivision search.
    """

    bounds: Mapping[str, tuple[Fraction, Fraction]] = field(
        default_factory=lambda: MappingProxyType({})
    )
    scheme: str = "interval"
    error_bound: Fraction | None = None
    domain: tuple[Fraction, Fraction] | None = None
    subboxes: int = 1
    output_bounds: tuple[Fraction, Fraction] | None = None
    subdivisions: tuple[Mapping[str, tuple[Fraction, Fraction]], ...] = ()
    detail: str = ""

    def __post_init__(self) -> None:
        def _freeze_box(
            raw: Mapping[str, tuple[Any, Any]], label: str
        ) -> Mapping[str, tuple[Fraction, Fraction]]:
            norm: dict[str, tuple[Fraction, Fraction]] = {}
            for name, pair in raw.items():
                if not isinstance(pair, tuple | list) or len(pair) != 2:
                    raise TypeError(f"{label}[{name!r}] must be (lo, hi), got {pair!r}")
                lo = pair[0] if isinstance(pair[0], Fraction) else Fraction(pair[0])
                hi = pair[1] if isinstance(pair[1], Fraction) else Fraction(pair[1])
                norm[str(name)] = (lo, hi)
            return MappingProxyType(norm)

        object.__setattr__(self, "bounds", _freeze_box(self.bounds, "IntervalCert.bounds"))
        if self.error_bound is not None and not isinstance(self.error_bound, Fraction):
            object.__setattr__(self, "error_bound", Fraction(self.error_bound))
        if self.domain is not None:
            raw0, raw1 = self.domain
            d0 = raw0 if isinstance(raw0, Fraction) else Fraction(raw0)
            d1 = raw1 if isinstance(raw1, Fraction) else Fraction(raw1)
            object.__setattr__(self, "domain", (d0, d1))
        if self.output_bounds is not None:
            o0, o1 = self.output_bounds
            lo_o = o0 if isinstance(o0, Fraction) else Fraction(o0)
            hi_o = o1 if isinstance(o1, Fraction) else Fraction(o1)
            object.__setattr__(self, "output_bounds", (lo_o, hi_o))
        norm_subs = tuple(
            _freeze_box(sub, f"IntervalCert.subdivisions[{idx}]")
            for idx, sub in enumerate(self.subdivisions)
        )
        object.__setattr__(self, "subdivisions", norm_subs)
        if self.subboxes < 1:
            raise ValueError(f"IntervalCert.subboxes must be >= 1, got {self.subboxes}")


#: Canonical set of permitted :attr:`RoundingCert.scheme` values.
ROUNDING_SCHEMES: frozenset[str] = frozenset(
    {
        "gamma_bound",
        "gamma_monotonicity",
        "summation",
        "dot_product",
        "horner",
        "fma_step",
    }
)


@dataclass(frozen=True, eq=False)
class RoundingCert(Justification):
    """Higham forward floating-point rounding error certificate.

    Captures exact rational unit roundoff ``u`` (e.g. ``2**-53`` for FP64,
    ``2**-24`` for FP32), effective operation count ``n`` satisfying
    ``n * u < 1``, exact Higham constant ``gamma_n = n * u / (1 - n * u)``,
    and the rounding ``scheme`` (``"dot_product"``, ``"horner"``,
    ``"summation"``, ``"fma_step"``, ``"gamma_bound"``, or
    ``"gamma_monotonicity"``).
    """

    u: Fraction
    n: int
    gamma_n: Fraction | None = None
    scheme: str = "dot_product"
    upper_bound: Fraction | None = None
    degree: int | None = None
    fma: bool = False
    precision: str = ""
    detail: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.u, bool):
            raise TypeError(f"RoundingCert.u must be a rational number, got {self.u!r}")
        u_q = self.u if isinstance(self.u, Fraction) else Fraction(self.u)
        if u_q < 0:
            raise ValueError(f"RoundingCert.u must be >= 0, got {u_q}")
        object.__setattr__(self, "u", u_q)

        if isinstance(self.n, bool) or not isinstance(self.n, int) or self.n < 0:
            raise ValueError(f"RoundingCert.n must be a nonnegative int, got {self.n!r}")
        nu = Fraction(self.n) * u_q
        if nu >= 1:
            raise ValueError(
                f"RoundingCert requires n * u < 1 (Higham side condition), "
                f"got n={self.n}, u={u_q}, n*u={nu}"
            )
        expected_gamma = nu / (Fraction(1) - nu)
        if self.gamma_n is None:
            gamma_q = expected_gamma
        else:
            if isinstance(self.gamma_n, bool):
                raise TypeError(f"RoundingCert.gamma_n must be rational, got {self.gamma_n!r}")
            gamma_q = (
                self.gamma_n if isinstance(self.gamma_n, Fraction) else Fraction(self.gamma_n)
            )
            if gamma_q != expected_gamma:
                raise ValueError(
                    f"RoundingCert.gamma_n={gamma_q} does not match exact "
                    f"n*u/(1 - n*u)={expected_gamma}"
                )
        object.__setattr__(self, "gamma_n", gamma_q)

        if self.scheme not in ROUNDING_SCHEMES:
            raise ValueError(
                f"RoundingCert.scheme must be one of {sorted(ROUNDING_SCHEMES)}, "
                f"got {self.scheme!r}"
            )
        if self.upper_bound is not None:
            if isinstance(self.upper_bound, bool):
                raise TypeError(
                    f"RoundingCert.upper_bound must be rational, got {self.upper_bound!r}"
                )
            ub_q = (
                self.upper_bound
                if isinstance(self.upper_bound, Fraction)
                else Fraction(self.upper_bound)
            )
            if ub_q < gamma_q:
                raise ValueError(
                    f"RoundingCert.upper_bound={ub_q} must be >= gamma_n={gamma_q}"
                )
            object.__setattr__(self, "upper_bound", ub_q)
        if self.degree is not None:
            if isinstance(self.degree, bool) or not isinstance(self.degree, int) or self.degree < 0:
                raise ValueError(
                    f"RoundingCert.degree must be a nonnegative int, got {self.degree!r}"
                )
        if not isinstance(self.fma, bool):
            raise TypeError(f"RoundingCert.fma must be bool, got {type(self.fma)}")
        if not self.precision:
            if u_q == Fraction(1, 1 << 53):
                object.__setattr__(self, "precision", "fp64")
            elif u_q == Fraction(1, 1 << 24):
                object.__setattr__(self, "precision", "fp32")


@dataclass(frozen=True, eq=False)
class LemmaRef(Justification):
    """Citation of a named theorem, hypothesis, or library lemma with point bindings."""

    citation: str
    bindings: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    module: str = ""
    fact_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.citation, str) or not self.citation.strip():
            raise ValueError(f"LemmaRef.citation must be a non-empty string, got {self.citation!r}")
        object.__setattr__(self, "bindings", _freeze_mapping(self.bindings))


@dataclass(frozen=True, eq=False)
class AlgebraicIdentity(Justification):
    """Algebraic, linear-arithmetic, or linear-combination discharge justification."""

    method: str = "algebra"
    detail: str = ""
    witnesses: tuple[Justification, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "witnesses", tuple(self.witnesses))


@dataclass(frozen=True, eq=False)
class ExternalOracle(Justification):
    """Discharge delegated to an external oracle/backend carrying its witness payload."""

    backend: str
    witness: Any = None
    tactic: str = ""
    detail: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.backend, str) or not self.backend.strip():
            raise ValueError(
                f"ExternalOracle.backend must be a non-empty string, got {self.backend!r}"
            )


@dataclass(frozen=True, eq=False)
class Hole(Justification):
    """Explicit open proof hole (e.g. ``by(...)`` in a written proof)."""

    reason: str = "by(...)"


# }}}


# {{{ ProofNode ADT


class ProofNode(_StructuralDataclass):
    """Abstract base for backend-independent structured proof trees."""

    def to_dict(self) -> dict[str, Any]:
        """Serialize this proof tree to a JSON-compatible dictionary."""
        from lanky.proof_ir.serde import proof_node_to_dict

        return proof_node_to_dict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ProofNode:
        """Reconstruct a :class:`ProofNode` from :meth:`to_dict` output."""
        from lanky.proof_ir.serde import proof_node_from_dict

        return proof_node_from_dict(data)


@dataclass(frozen=True, eq=False)
class CaseSplit(ProofNode):
    """Conditional branch split on ``condition``."""

    condition: Any
    then_branch: ProofNode
    else_branch: ProofNode
    origin: Origin | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.then_branch, ProofNode):
            raise TypeError(
                f"CaseSplit.then_branch must be ProofNode, got {type(self.then_branch)}"
            )
        if not isinstance(self.else_branch, ProofNode):
            raise TypeError(
                f"CaseSplit.else_branch must be ProofNode, got {type(self.else_branch)}"
            )


@dataclass(frozen=True, eq=False)
class Induction(ProofNode):
    """Inductive / well-founded recursive proof with explicit decreasing measure."""

    var: str
    measure: tuple[str, ...]
    base: ProofNode | None
    step: ProofNode
    direction: str = "down"
    bound: Any = None
    origin: Origin | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.var, str) or not self.var:
            raise ValueError(f"Induction.var must be a non-empty str, got {self.var!r}")
        norm_measure = (self.measure,) if isinstance(self.measure, str) else tuple(self.measure)
        object.__setattr__(self, "measure", norm_measure)
        if self.base is not None and not isinstance(self.base, ProofNode):
            raise TypeError(f"Induction.base must be ProofNode or None, got {type(self.base)}")
        if not isinstance(self.step, ProofNode):
            raise TypeError(f"Induction.step must be ProofNode, got {type(self.step)}")
        if self.direction not in ("down", "up", "lex"):
            raise ValueError(
                f"Induction.direction must be 'down', 'up', or 'lex', got {self.direction!r}"
            )


@dataclass(frozen=True, eq=False)
class AssertStep(ProofNode):
    """An intermediate proposition asserted with ``justification`` before ``rest``."""

    prop: Any
    justification: Justification
    rest: ProofNode
    label: str = ""
    origin: Origin | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.justification, Justification):
            raise TypeError(
                f"AssertStep.justification must be Justification, got {type(self.justification)}"
            )
        if not isinstance(self.rest, ProofNode):
            raise TypeError(f"AssertStep.rest must be ProofNode, got {type(self.rest)}")


@dataclass(frozen=True, eq=False)
class ChainLink(_StructuralDataclass):
    """One comparison link ``left <relation> right`` inside a :class:`ChainStep`."""

    left: Any
    relation: str
    right: Any
    justification: Justification
    origin: Origin | None = None

    def __post_init__(self) -> None:
        if self.relation not in ("==", "<=", "<", ">=", ">", "!="):
            raise ValueError(f"ChainLink.relation invalid: {self.relation!r}")
        if not isinstance(self.justification, Justification):
            raise TypeError(
                f"ChainLink.justification must be Justification, got {type(self.justification)}"
            )


@dataclass(frozen=True, eq=False)
class ChainStep(ProofNode):
    """A sequence of chained comparison links followed by continuation ``rest``."""

    links: tuple[ChainLink, ...]
    rest: ProofNode
    label: str = ""
    origin: Origin | None = None

    def __post_init__(self) -> None:
        links: Sequence[ChainLink] = tuple(self.links)
        if not links:
            raise ValueError("ChainStep.links must be non-empty")
        for link in links:
            if not isinstance(link, ChainLink):
                raise TypeError(f"ChainStep.links entries must be ChainLink, got {type(link)}")
        object.__setattr__(self, "links", links)
        if not isinstance(self.rest, ProofNode):
            raise TypeError(f"ChainStep.rest must be ProofNode, got {type(self.rest)}")


@dataclass(frozen=True, eq=False)
class Discharge(ProofNode):
    """Leaf proof node discharging the current goal with ``justification``."""

    justification: Justification
    goal: Any = None
    origin: Origin | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.justification, Justification):
            raise TypeError(
                f"Discharge.justification must be Justification, got {type(self.justification)}"
            )


# }}}


# {{{ Certificate


@dataclass(frozen=True, eq=False)
class Certificate(_StructuralDataclass):
    """Immutable, JSON-serializable verdict and proof/counterexample witness for an obligation.

    When to use / Gotchas:
        * ``evidence_tier`` must be a member of :class:`EvidenceTier` (or ``None``
          strictly when ``status`` is ``"unproved"`` or ``"declined"``); blanket
          labels such as ``"verified"`` are rejected with ``ValueError``.
        * Check :attr:`is_proved` / :attr:`evidence_tier` explicitly before
          treating a certificate as a proof; ``numerically-tested`` is evidence,
          not a proof.
        * Upgrade ``egraph-proved`` / ``interval-proved`` certificates to
          ``lean-proved`` via :func:`lanky.backends.lean.replay_proof_ir`.

    Example:
        >>> from lanky.proof_ir import Certificate, EvidenceTier
        >>> c = Certificate(obligation_id="demo", status="unproved", evidence_tier=None)
        >>> c.is_proved
        False

    Trust / Evidence:
        Carries exact per-certificate tier: ``lean-proved`` (Lean 4 kernel +
        ``#print axioms``), ``egraph-proved``, ``interval-proved``,
        ``isl-decided``, ``cas-checked``, ``numerically-tested``, or ``refuted``.
    """

    obligation_id: str
    status: str
    evidence_tier: str | None
    proof: ProofNode | None = None
    counterexample: Mapping[str, Any] | None = None
    backend: str = ""
    metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        if not isinstance(self.obligation_id, str) or not self.obligation_id.strip():
            raise ValueError(
                f"Certificate.obligation_id must be a non-empty string, got {self.obligation_id!r}"
            )
        if self.status not in CERTIFICATE_STATUSES:
            raise ValueError(
                f"Certificate.status must be one of {sorted(CERTIFICATE_STATUSES)}, "
                f"got {self.status!r}"
            )
        if self.evidence_tier is None:
            if self.status not in _UNSETTLED_STATUSES:
                raise ValueError(
                    f"Certificate with status {self.status!r} requires an explicit evidence_tier "
                    f"in {sorted(EVIDENCE_TIERS)}"
                )
        else:
            tier_str = str(self.evidence_tier)
            if tier_str not in EVIDENCE_TIERS:
                raise ValueError(
                    f"Invalid Certificate.evidence_tier {tier_str!r}; must be one of "
                    f"{sorted(EVIDENCE_TIERS)} (never blanket 'verified')"
                )
            object.__setattr__(self, "evidence_tier", tier_str)
            if self.status == "refuted" and tier_str != EvidenceTier.REFUTED.value:
                from lanky.proof_ir.lattice import SoundnessError

                raise SoundnessError(
                    f"Refuted certificate must use evidence_tier='refuted', got {tier_str!r}"
                )
            if tier_str == EvidenceTier.REFUTED.value and self.status != "refuted":
                from lanky.proof_ir.lattice import SoundnessError

                raise SoundnessError(
                    f"Certificate with evidence_tier='refuted' must have status='refuted', "
                    f"got status={self.status!r}"
                )
            if self.status == "waived":
                from lanky.proof_ir.lattice import SoundnessError

                raise SoundnessError(
                    f"Waived certificate must have evidence_tier=None, got {tier_str!r}"
                )
            if tier_str == EvidenceTier.LEAN_PROVED.value:
                gate_mode = getattr(_CERT_GATE, "mode", None)
                if gate_mode not in ("witness", "deserialized"):
                    from lanky.proof_ir.lattice import SoundnessError

                    raise SoundnessError(
                        "Cannot construct a 'lean-proved' Certificate directly without a "
                        "genuine LeanProofWitness; use upgrade_to_lean_proved(cert, witness) "
                        "after live Lean verification"
                    )
        if self.proof is not None and not isinstance(self.proof, ProofNode):
            raise TypeError(f"Certificate.proof must be ProofNode or None, got {type(self.proof)}")
        if self.counterexample is not None:
            object.__setattr__(self, "counterexample", _freeze_mapping(self.counterexample))
        object.__setattr__(self, "metadata", _freeze_mapping(self.metadata))

    @classmethod
    def _from_lean_witness(
        cls,
        *,
        obligation_id: str,
        witness: Any,
        proof: ProofNode | None = None,
        backend: str = "lean",
        metadata: Mapping[str, Any] | None = None,
    ) -> Certificate:
        from lanky.proof_ir.lattice import SoundnessError, is_valid_lean_witness

        if not is_valid_lean_witness(witness):
            raise SoundnessError(
                "Certificate._from_lean_witness requires a genuine live LeanProofWitness"
            )
        prev = getattr(_CERT_GATE, "mode", None)
        _CERT_GATE.mode = "witness"
        try:
            cert = cls(
                obligation_id=obligation_id,
                status="proved",
                evidence_tier=EvidenceTier.LEAN_PROVED,
                proof=proof,
                counterexample=None,
                backend=backend,
                metadata=metadata if metadata is not None else MappingProxyType({}),
            )
        finally:
            _CERT_GATE.mode = prev
        object.__setattr__(cert, "_lean_witness", witness)
        object.__setattr__(cert, "_deserialized", False)
        return cert

    @classmethod
    def _from_deserialized_dict(
        cls,
        *,
        obligation_id: str,
        status: str,
        evidence_tier: str | None,
        proof: ProofNode | None,
        counterexample: Mapping[str, Any] | None,
        backend: str,
        metadata: Mapping[str, Any],
    ) -> Certificate:
        if evidence_tier == EvidenceTier.LEAN_PROVED.value:
            from lanky.proof_ir.lattice import _validate_persisted_lean_metadata

            _validate_persisted_lean_metadata(metadata)
        prev = getattr(_CERT_GATE, "mode", None)
        _CERT_GATE.mode = "deserialized"
        try:
            cert = cls(
                obligation_id=obligation_id,
                status=status,
                evidence_tier=evidence_tier,
                proof=proof,
                counterexample=counterexample,
                backend=backend,
                metadata=metadata,
            )
        finally:
            _CERT_GATE.mode = prev
        object.__setattr__(cert, "_deserialized", True)
        return cert

    @property
    def is_proved(self) -> bool:
        """Whether this certificate establishes the obligation (not refuted/unproved/declined)."""
        return self.status in ("proved", "decided") and self.evidence_tier in (
            EvidenceTier.LEAN_PROVED.value,
            EvidenceTier.EGRAPH_PROVED.value,
            EvidenceTier.INTERVAL_PROVED.value,
            EvidenceTier.ISL_DECIDED.value,
        )

    @property
    def is_refuted(self) -> bool:
        """Whether this certificate refutes the obligation."""
        return self.status == "refuted" and self.evidence_tier == EvidenceTier.REFUTED.value

    @property
    def is_waived(self) -> bool:
        """Whether this certificate records an explicit waiver of an unsettled obligation."""
        return self.status == "waived"

    @property
    def is_deserialized(self) -> bool:
        """Whether this certificate was reconstructed from persisted JSON (not live-minted)."""
        return bool(self.__dict__.get("_deserialized", False))

    @property
    def lean_witness(self) -> Any | None:
        """The live ``LeanProofWitness`` attached when minted in-process, or ``None``."""
        return self.__dict__.get("_lean_witness", None)

    @property
    def has_live_lean_witness(self) -> bool:
        """Whether this certificate holds a genuinely minted, live ``LeanProofWitness``."""
        witness = self.__dict__.get("_lean_witness", None)
        if witness is None:
            return False
        from lanky.proof_ir.lattice import is_valid_lean_witness

        return is_valid_lean_witness(witness)

    def digest(self) -> str:
        """Deterministic SHA-256 digest of this certificate's serialized content."""
        cached: str | None = self.__dict__.get("_cached_digest")
        if cached is not None:
            return cached
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        computed = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        object.__setattr__(self, "_cached_digest", computed)
        return computed

    def to_dict(self) -> dict[str, Any]:
        """Serialize this certificate to a JSON-compatible dictionary."""
        from lanky.proof_ir.serde import certificate_to_dict

        return certificate_to_dict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Certificate:
        """Reconstruct a :class:`Certificate` from :meth:`to_dict` output."""
        from lanky.proof_ir.serde import certificate_from_dict

        return certificate_from_dict(data)


# }}}
