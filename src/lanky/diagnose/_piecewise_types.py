"""Immutable data structures, float64 evaluator, and JSON serde for piecewise synthesis.

This module never imports any Lean backend.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

from lanky.diagnose.cancellation import CondBoundCert
from lanky.intervals.float_format import _to_fraction
from lanky.ir.nodes import (
    Abs,
    Add,
    Call,
    Elementary,
    OpaqueCall,
    Power,
    Product,
    Quotient,
    Term,
    Var,
)
from lanky.ir.pretty import render
from lanky.proof_ir.types import Certificate, Obligation, ProofNode, _StructuralDataclass

if TYPE_CHECKING:
    from lanky.egraph.types import EquivalenceProof

__all__ = [
    "GuardedBranch",
    "GuardedIf",
    "GuardedTermNode",
    "PiecewiseBranch",
    "PiecewiseProofBundle",
    "PiecewiseSafeTerm",
    "PiecewiseSynthesisResult",
    "SynthStatus",
]

SynthStatus = Literal["already-safe", "synthesized", "partial", "unrepaired"]
_Box = Mapping[str, tuple[Fraction, Fraction]]


def _enc_opt_frac(val: Fraction | None) -> Any:
    from lanky.proof_ir.serde import _encode_value

    return None if val is None else _encode_value(val)


def _dec_opt_frac(val: Any) -> Fraction | None:
    from lanky.proof_ir.serde import _decode_value

    return None if val is None else _decode_value(val)


def _enc_box(box: _Box) -> dict[str, list[Any]]:
    from lanky.proof_ir.serde import _encode_value

    return {k: [_encode_value(lo), _encode_value(hi)] for k, (lo, hi) in box.items()}


def _dec_box(data: Mapping[str, Any] | None) -> dict[str, tuple[Fraction, Fraction]]:
    from lanky.proof_ir.serde import _decode_value

    return {
        str(k): (_decode_value(pair[0]), _decode_value(pair[1]))
        for k, pair in (data or {}).items()
    }


def _eval_float64(
    node: Any, point: Mapping[str, Any], *, extra_funcs: Mapping[str, Any] = ()
) -> float:
    """Evaluate a native ``lanky.ir.Term`` in IEEE-754 float64."""
    if isinstance(node, (int, float, Fraction)) and not isinstance(node, bool):
        return float(node)
    if isinstance(node, Var):
        return float(point[node.name])
    if isinstance(node, Add):
        return sum(_eval_float64(c, point, extra_funcs=extra_funcs) for c in node.children)
    if isinstance(node, Product):
        acc = 1.0
        for c in node.children:
            acc *= _eval_float64(c, point, extra_funcs=extra_funcs)
        return acc
    if isinstance(node, Quotient):
        return _eval_float64(node.numerator, point, extra_funcs=extra_funcs) / _eval_float64(
            node.denominator, point, extra_funcs=extra_funcs
        )
    if isinstance(node, Power):
        return _eval_float64(node.base, point, extra_funcs=extra_funcs) ** _eval_float64(
            node.exponent, point, extra_funcs=extra_funcs
        )
    if isinstance(node, Abs):
        return abs(_eval_float64(node.operand, point, extra_funcs=extra_funcs))
    fn_map: dict[str, Any] = {
        "exp": math.exp,
        "expm1": math.expm1,
        "log": math.log,
        "log1p": math.log1p,
        "sqrt": math.sqrt,
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        **dict(extra_funcs),
    }
    if isinstance(node, Elementary):
        arg = _eval_float64(node.argument, point, extra_funcs=extra_funcs)
        return float(fn_map[node.function](arg))
    if isinstance(node, (Call, OpaqueCall)):
        name = (
            (node.function.name if isinstance(node.function, Var) else str(node.function))
            if isinstance(node, Call)
            else node.symbol.name
        )
        raw_args = node.parameters if isinstance(node, Call) else node.arguments
        args = [_eval_float64(a, point, extra_funcs=extra_funcs) for a in raw_args]
        return float(fn_map[name](*args))
    raise TypeError(f"cannot evaluate {type(node).__name__} in float64")


@dataclass(frozen=True, eq=False)
class GuardedBranch(_StructuralDataclass):
    """Leaf of a guarded piecewise TermIR tree selecting a certified branch."""

    term: Any
    branch_id: str
    rewritten: bool = False

    def render(self) -> str:
        return render(self.term) if isinstance(self.term, Term) else str(self.term)

    def to_dict(self) -> dict[str, Any]:
        from lanky.proof_ir.serde import _encode_value

        return {
            "__type__": "guarded_branch",
            "term": _encode_value(self.term),
            "branch_id": self.branch_id,
            "rewritten": self.rewritten,
        }


@dataclass(frozen=True, eq=False)
class GuardedIf(_StructuralDataclass):
    """Decision node ``if condition then then_branch else else_branch``."""

    condition: Any
    split_var: str
    threshold: Fraction
    then_branch: GuardedTermNode
    else_branch: GuardedTermNode

    def render(self) -> str:
        cond_s = render(self.condition) if isinstance(self.condition, Term) else str(self.condition)
        return f"(if {cond_s} then {self.then_branch.render()} else {self.else_branch.render()})"

    def to_dict(self) -> dict[str, Any]:
        from lanky.proof_ir.serde import _encode_value

        return {
            "__type__": "guarded_if",
            "condition": _encode_value(self.condition),
            "split_var": self.split_var,
            "threshold": _encode_value(self.threshold),
            "then_branch": self.then_branch.to_dict(),
            "else_branch": self.else_branch.to_dict(),
        }


GuardedTermNode = GuardedBranch | GuardedIf


def _guarded_node_from_dict(data: Mapping[str, Any]) -> GuardedTermNode:
    from lanky.proof_ir.serde import _decode_value

    tag = data.get("__type__")
    if tag == "guarded_branch":
        return GuardedBranch(
            term=_decode_value(data["term"]),
            branch_id=str(data["branch_id"]),
            rewritten=bool(data.get("rewritten", False)),
        )
    if tag == "guarded_if":
        return GuardedIf(
            condition=_decode_value(data["condition"]),
            split_var=str(data["split_var"]),
            threshold=_decode_value(data["threshold"]),
            then_branch=_guarded_node_from_dict(data["then_branch"]),
            else_branch=_guarded_node_from_dict(data["else_branch"]),
        )
    raise ValueError(f"unknown guarded node type: {tag!r}")


@dataclass(frozen=True, eq=False)
class PiecewiseBranch(_StructuralDataclass):
    """One certified sub-region branch of a :class:`PiecewiseSafeTerm`."""

    branch_id: str
    sub_box: _Box
    guard: Any
    term: Any
    rewritten: bool
    cond_before: CondBoundCert
    cond_after: CondBoundCert
    effective_cond_before: Fraction | None
    effective_cond_after: Fraction | None
    digits_lost_before: float
    digits_lost_after: float
    digits_recovered: float
    equiv_cert: Certificate | None = None
    equiv_proof: EquivalenceProof | None = None
    sterbenz_exact: bool = False
    sterbenz_pairs: tuple[tuple[Any, Any, bool], ...] = ()
    lemmas_used: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.sub_box, MappingProxyType):
            object.__setattr__(self, "sub_box", MappingProxyType(dict(self.sub_box)))
        object.__setattr__(self, "sterbenz_pairs", tuple(self.sterbenz_pairs))
        object.__setattr__(self, "lemmas_used", tuple(self.lemmas_used))

    def to_dict(self) -> dict[str, Any]:
        from lanky.proof_ir.serde import _encode_value

        return {
            "__type__": "piecewise_branch",
            "branch_id": self.branch_id,
            "sub_box": _enc_box(self.sub_box),
            "guard": _encode_value(self.guard),
            "term": _encode_value(self.term),
            "rewritten": self.rewritten,
            "cond_before": self.cond_before.to_dict(),
            "cond_after": self.cond_after.to_dict(),
            "effective_cond_before": _enc_opt_frac(self.effective_cond_before),
            "effective_cond_after": _enc_opt_frac(self.effective_cond_after),
            "digits_lost_before": (
                None if math.isinf(self.digits_lost_before) else self.digits_lost_before
            ),
            "digits_lost_after": (
                None if math.isinf(self.digits_lost_after) else self.digits_lost_after
            ),
            "digits_recovered": (
                None if math.isinf(self.digits_recovered) else self.digits_recovered
            ),
            "equiv_cert": None if self.equiv_cert is None else self.equiv_cert.to_dict(),
            "equiv_proof": None if self.equiv_proof is None else _encode_value(self.equiv_proof),
            "sterbenz_exact": self.sterbenz_exact,
            "sterbenz_pairs": [
                [_encode_value(u), _encode_value(v), opp] for u, v, opp in self.sterbenz_pairs
            ],
            "lemmas_used": list(self.lemmas_used),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PiecewiseBranch:
        from lanky.proof_ir.serde import _decode_value

        raw_db, raw_da, raw_dr = (
            data.get("digits_lost_before"),
            data.get("digits_lost_after"),
            data.get("digits_recovered"),
        )
        return cls(
            branch_id=str(data["branch_id"]),
            sub_box=_dec_box(data.get("sub_box")),
            guard=_decode_value(data["guard"]),
            term=_decode_value(data["term"]),
            rewritten=bool(data["rewritten"]),
            cond_before=CondBoundCert.from_dict(data["cond_before"]),
            cond_after=CondBoundCert.from_dict(data["cond_after"]),
            effective_cond_before=_dec_opt_frac(data.get("effective_cond_before")),
            effective_cond_after=_dec_opt_frac(data.get("effective_cond_after")),
            digits_lost_before=math.inf if raw_db is None else float(raw_db),
            digits_lost_after=math.inf if raw_da is None else float(raw_da),
            digits_recovered=math.inf if raw_dr is None else float(raw_dr),
            equiv_cert=(
                None
                if data.get("equiv_cert") is None
                else Certificate.from_dict(data["equiv_cert"])
            ),
            equiv_proof=(
                None
                if data.get("equiv_proof") is None
                else _decode_value(data["equiv_proof"])
            ),
            sterbenz_exact=bool(data.get("sterbenz_exact", False)),
            sterbenz_pairs=tuple(
                (_decode_value(p[0]), _decode_value(p[1]), bool(p[2]))
                for p in data.get("sterbenz_pairs", ())
            ),
            lemmas_used=tuple(str(x) for x in data.get("lemmas_used", ())),
        )


@dataclass(frozen=True, eq=False)
class PiecewiseProofBundle(_StructuralDataclass):
    """Backend-agnostic ProofIR bundle for a synthesized :class:`PiecewiseSafeTerm`."""

    obligations: tuple[tuple[Obligation, Certificate], ...]
    proof_tree: ProofNode | None
    certificate: Certificate

    def __post_init__(self) -> None:
        object.__setattr__(self, "obligations", tuple(self.obligations))

    @property
    def evidence_tier(self) -> str | None:
        return self.certificate.evidence_tier

    @property
    def status(self) -> str:
        return self.certificate.status

    def digest(self) -> str:
        return self.certificate.digest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "__type__": "piecewise_proof_bundle",
            "obligations": [
                {"obligation": ob.to_dict(), "certificate": cert.to_dict()}
                for ob, cert in self.obligations
            ],
            "proof_tree": None if self.proof_tree is None else self.proof_tree.to_dict(),
            "certificate": self.certificate.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PiecewiseProofBundle:
        obligations = tuple(
            (
                Obligation.from_dict(item["obligation"]),
                Certificate.from_dict(item["certificate"]),
            )
            for item in data.get("obligations", ())
        )
        raw_tree = data.get("proof_tree")
        return cls(
            obligations=obligations,
            proof_tree=None if raw_tree is None else ProofNode.from_dict(raw_tree),
            certificate=Certificate.from_dict(data["certificate"]),
        )


@dataclass(frozen=True, eq=False)
class PiecewiseSafeTerm(_StructuralDataclass):
    """Guarded piecewise TermIR tree with per-branch certificates and recovery summary."""

    source_term: Any
    domain: _Box
    max_cond: Fraction
    guard_tree: GuardedTermNode
    branches: tuple[PiecewiseBranch, ...]
    guard_thresholds: Mapping[str, tuple[Fraction, ...]]
    worst_cond_before: Fraction | None
    worst_cond_after: Fraction | None
    worst_digits_lost_before: float
    worst_digits_lost_after: float
    digits_recovered: float
    proof_bundle: PiecewiseProofBundle
    summary: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.domain, MappingProxyType):
            object.__setattr__(self, "domain", MappingProxyType(dict(self.domain)))
        object.__setattr__(self, "branches", tuple(self.branches))
        if not isinstance(self.guard_thresholds, MappingProxyType):
            object.__setattr__(
                self,
                "guard_thresholds",
                MappingProxyType({k: tuple(v) for k, v in self.guard_thresholds.items()}),
            )

    def render(self) -> str:
        return self.guard_tree.render()

    def select_branch(self, point: Mapping[str, Any]) -> PiecewiseBranch:
        """Select the active :class:`PiecewiseBranch` for concrete input ``point``."""
        node = self.guard_tree
        while isinstance(node, GuardedIf):
            val = _to_fraction(point[node.split_var], f"point[{node.split_var!r}]")
            node = node.then_branch if val <= node.threshold else node.else_branch
        return {b.branch_id: b for b in self.branches}[node.branch_id]

    def evaluate(self, point: Mapping[str, Any], *, extra_funcs: Mapping[str, Any] = ()) -> float:
        """Evaluate the synthesized guarded piecewise expression in IEEE-754 float64."""
        return _eval_float64(self.select_branch(point).term, point, extra_funcs=extra_funcs)

    def digest(self) -> str:
        return self.proof_bundle.digest()

    def to_dict(self) -> dict[str, Any]:
        from lanky.proof_ir.serde import _encode_value

        return {
            "__type__": "piecewise_safe_term",
            "source_term": _encode_value(self.source_term),
            "domain": _enc_box(self.domain),
            "max_cond": _encode_value(self.max_cond),
            "guard_tree": self.guard_tree.to_dict(),
            "branches": [b.to_dict() for b in self.branches],
            "guard_thresholds": {
                k: [_encode_value(t) for t in ts] for k, ts in self.guard_thresholds.items()
            },
            "worst_cond_before": _enc_opt_frac(self.worst_cond_before),
            "worst_cond_after": _enc_opt_frac(self.worst_cond_after),
            "worst_digits_lost_before": (
                None if math.isinf(self.worst_digits_lost_before) else self.worst_digits_lost_before
            ),
            "worst_digits_lost_after": (
                None if math.isinf(self.worst_digits_lost_after) else self.worst_digits_lost_after
            ),
            "digits_recovered": (
                None if math.isinf(self.digits_recovered) else self.digits_recovered
            ),
            "proof_bundle": self.proof_bundle.to_dict(),
            "summary": self.summary,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PiecewiseSafeTerm:
        from lanky.proof_ir.serde import _decode_value

        thresholds = {
            str(k): tuple(_decode_value(t) for t in ts)
            for k, ts in (data.get("guard_thresholds") or {}).items()
        }
        raw_db, raw_da, raw_dr = (
            data.get("worst_digits_lost_before"),
            data.get("worst_digits_lost_after"),
            data.get("digits_recovered"),
        )
        return cls(
            source_term=_decode_value(data["source_term"]),
            domain=_dec_box(data.get("domain")),
            max_cond=_decode_value(data["max_cond"]),
            guard_tree=_guarded_node_from_dict(data["guard_tree"]),
            branches=tuple(PiecewiseBranch.from_dict(b) for b in data.get("branches", ())),
            guard_thresholds=thresholds,
            worst_cond_before=_dec_opt_frac(data.get("worst_cond_before")),
            worst_cond_after=_dec_opt_frac(data.get("worst_cond_after")),
            worst_digits_lost_before=math.inf if raw_db is None else float(raw_db),
            worst_digits_lost_after=math.inf if raw_da is None else float(raw_da),
            digits_recovered=math.inf if raw_dr is None else float(raw_dr),
            proof_bundle=PiecewiseProofBundle.from_dict(data["proof_bundle"]),
            summary=str(data.get("summary", "")),
        )


@dataclass(frozen=True, eq=False)
class PiecewiseSynthesisResult(_StructuralDataclass):
    """Top-level outcome of :func:`synthesize_safe_piecewise`."""

    status: SynthStatus
    piecewise: PiecewiseSafeTerm
    initial_audit: CondBoundCert

    @property
    def is_safe(self) -> bool:
        return self.status in ("already-safe", "synthesized")

    @property
    def proof_bundle(self) -> PiecewiseProofBundle:
        return self.piecewise.proof_bundle

    @property
    def certificate(self) -> Certificate:
        return self.piecewise.proof_bundle.certificate

    @property
    def evidence_tier(self) -> str | None:
        return self.piecewise.proof_bundle.certificate.evidence_tier

    @property
    def branches(self) -> tuple[PiecewiseBranch, ...]:
        return self.piecewise.branches

    @property
    def guard_tree(self) -> GuardedTermNode:
        return self.piecewise.guard_tree

    @property
    def guard_thresholds(self) -> Mapping[str, tuple[Fraction, ...]]:
        return self.piecewise.guard_thresholds

    @property
    def worst_cond_before(self) -> Fraction | None:
        return self.piecewise.worst_cond_before

    @property
    def worst_cond_after(self) -> Fraction | None:
        return self.piecewise.worst_cond_after

    @property
    def worst_digits_lost_before(self) -> float:
        return self.piecewise.worst_digits_lost_before

    @property
    def worst_digits_lost_after(self) -> float:
        return self.piecewise.worst_digits_lost_after

    @property
    def digits_recovered(self) -> float:
        return self.piecewise.digits_recovered

    @property
    def summary(self) -> str:
        return self.piecewise.summary

    def select_branch(self, point: Mapping[str, Any]) -> PiecewiseBranch:
        return self.piecewise.select_branch(point)

    def evaluate(self, point: Mapping[str, Any], *, extra_funcs: Mapping[str, Any] = ()) -> float:
        return self.piecewise.evaluate(point, extra_funcs=extra_funcs)

    def render(self) -> str:
        return self.piecewise.render()

    def digest(self) -> str:
        return self.piecewise.digest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "__type__": "piecewise_synthesis_result",
            "status": self.status,
            "piecewise": self.piecewise.to_dict(),
            "initial_audit": self.initial_audit.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PiecewiseSynthesisResult:
        return cls(
            status=data["status"],
            piecewise=PiecewiseSafeTerm.from_dict(data["piecewise"]),
            initial_audit=CondBoundCert.from_dict(data["initial_audit"]),
        )
