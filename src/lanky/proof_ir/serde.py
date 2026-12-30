"""Lossless pure-Python JSON serialization for :mod:`lanky.proof_ir` and native ``TermIR``."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from fractions import Fraction
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from lanky.egraph.types import EquivalenceProof, Expr
from lanky.ir.nodes import (
    Abs,
    Add,
    BitwiseXor,
    Call,
    Comparison,
    Dim,
    Elementary,
    Exists,
    Extremum,
    FloorDiv,
    Forall,
    HasSum,
    LeftShift,
    LogicalAnd,
    LogicalNot,
    LogicalOr,
    MixedPartial,
    OpaqueCall,
    Power,
    Product,
    Quotient,
    Remainder,
    RightShift,
    Subscript,
    Sum,
    Term,
    Var,
)
from lanky.prelude import FinType, FnType, Refined, Sort, SumType
from lanky.proof_ir.types import (
    AlgebraicIdentity,
    AlgebraicRewrite,
    AssertStep,
    CaseSplit,
    Certificate,
    ChainLink,
    ChainStep,
    Discharge,
    ExternalOracle,
    Hole,
    Induction,
    IntervalCert,
    Justification,
    LemmaRef,
    Obligation,
    Origin,
    ProofNode,
    RoundingCert,
)

__all__ = [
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
]

SCHEMA_VERSION = 1


# {{{ Generic scalar & domain JSON codecs


def _encode_value(value: Any) -> Any:
    """Encode an arbitrary value (Term, domain, Fraction, Mapping, sequence, scalar) to JSON."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return {"__type__": "float", "value": value}
    if isinstance(value, complex):
        return {"__type__": "complex", "real": value.real, "imag": value.imag}
    if isinstance(value, Fraction):
        return {"__type__": "fraction", "num": value.numerator, "den": value.denominator}
    if isinstance(value, Term):
        return serialize_term(value)
    if isinstance(value, (Sort, FinType, FnType, Refined, SumType)):
        return serialize_domain(value)
    cls_name = type(value).__name__
    if cls_name == "EquivalenceProof" and type(value).__module__.startswith("lanky.egraph"):
        return _encode_equiv_proof(value)
    if cls_name == "Expr" and type(value).__module__.startswith("lanky.egraph"):
        return _encode_egraph_expr(value)
    if isinstance(value, Origin):
        return origin_to_dict(value)
    if isinstance(value, Justification):
        return justification_to_dict(value)
    if isinstance(value, ProofNode):
        return proof_node_to_dict(value)
    if isinstance(value, Obligation):
        return obligation_to_dict(value)
    if isinstance(value, Certificate):
        return certificate_to_dict(value)
    if isinstance(value, Mapping):
        return {
            "__type__": "mapping",
            "items": [[str(k), _encode_value(v)] for k, v in value.items()],
        }
    if isinstance(value, tuple):
        return {"__type__": "tuple", "items": [_encode_value(v) for v in value]}
    if isinstance(value, list):
        return [_encode_value(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return {"__type__": "set", "items": sorted(_encode_value(v) for v in value)}
    return {"__type__": "repr", "text": repr(value)}


def _decode_value(data: Any) -> Any:
    """Decode a JSON object produced by :func:`_encode_value`."""
    if data is None or isinstance(data, (bool, int, float, str)):
        return data
    if isinstance(data, list):
        return [_decode_value(v) for v in data]
    if not isinstance(data, Mapping):
        return data
    tag = data.get("__type__")
    if tag is None:
        if "term_op" in data:
            return deserialize_term(data)
        if "domain_kind" in data:
            return deserialize_domain(data)
        if "node_kind" in data:
            return proof_node_from_dict(data)
        if "just_kind" in data:
            return justification_from_dict(data)
        return {str(k): _decode_value(v) for k, v in data.items()}
    if tag == "float":
        return float(data["value"])
    if tag == "complex":
        return complex(data["real"], data["imag"])
    if tag == "fraction":
        return Fraction(int(data["num"]), int(data["den"]))
    if tag == "mapping":
        return {str(k): _decode_value(v) for k, v in data["items"]}
    if tag == "tuple":
        return tuple(_decode_value(v) for v in data["items"])
    if tag == "set":
        return frozenset(_decode_value(v) for v in data["items"])
    if tag == "egraph_expr":
        return _decode_egraph_expr(data)
    if tag == "egraph_proof":
        return _decode_equiv_proof(data)
    if tag == "origin":
        return origin_from_dict(data)
    if tag == "obligation":
        return obligation_from_dict(data)
    if tag == "certificate":
        return certificate_from_dict(data)
    if tag == "repr":
        return data["text"]
    return {str(k): _decode_value(v) for k, v in data.items()}


def serialize_domain(domain: Any) -> Any:
    """Serialize a :mod:`lanky.prelude` domain/sort to a JSON-compatible object."""
    if isinstance(domain, Sort):
        return {"domain_kind": "Sort", "name": domain.name, "exactness": domain.exactness}
    if isinstance(domain, FinType):
        return {"domain_kind": "FinType", "bound": serialize_term(domain.bound)}
    if isinstance(domain, FnType):
        return {
            "domain_kind": "FnType",
            "domain": serialize_domain(domain.domain),
            "codomain": serialize_domain(domain.codomain),
        }
    if isinstance(domain, Refined):
        return {
            "domain_kind": "Refined",
            "base": serialize_domain(domain.base),
            "props": [serialize_term(p) for p in domain.props],
        }
    if isinstance(domain, SumType):
        return {
            "domain_kind": "SumType",
            "parts": [serialize_domain(p) for p in domain.parts],
        }
    if isinstance(domain, str):
        return {"domain_kind": "str", "value": domain}
    return _encode_value(domain)


def deserialize_domain(data: Any) -> Any:
    """Deserialize a :mod:`lanky.prelude` domain/sort from :func:`serialize_domain`."""
    if not isinstance(data, Mapping) or "domain_kind" not in data:
        return _decode_value(data)
    kind = data["domain_kind"]
    if kind == "Sort":
        return Sort(str(data["name"]), str(data.get("exactness", "exact")))
    if kind == "FinType":
        return FinType(deserialize_term(data["bound"]))
    if kind == "FnType":
        return FnType(deserialize_domain(data["domain"]), deserialize_domain(data["codomain"]))
    if kind == "Refined":
        return Refined(
            deserialize_domain(data["base"]),
            tuple(deserialize_term(p) for p in data["props"]),
        )
    if kind == "SumType":
        return SumType(tuple(deserialize_domain(p) for p in data["parts"]))
    if kind == "str":
        return str(data["value"])
    raise ValueError(f"Unknown domain_kind: {kind!r}")


# }}}


# {{{ Native TermIR JSON codec


def _encode_binders(binders: tuple[tuple[Var, Any], ...]) -> list[list[Any]]:
    return [[var.name, serialize_domain(dom)] for var, dom in binders]


def _decode_binders(items: Any) -> tuple[tuple[Var, Any], ...]:
    return tuple((Var(str(name)), deserialize_domain(dom)) for name, dom in items)


def serialize_term(node: Any) -> Any:
    """Serialize any native :class:`~lanky.ir.nodes.Term` or literal scalar to JSON."""
    if not isinstance(node, Term):
        return _encode_value(node)
    if isinstance(node, Dim):
        return {"term_op": "Dim", "name": node.name}
    if isinstance(node, Var):
        return {"term_op": "Var", "name": node.name}
    if isinstance(node, Add):
        return {"term_op": "Add", "children": [serialize_term(c) for c in node.children]}
    if isinstance(node, Product):
        return {"term_op": "Product", "children": [serialize_term(c) for c in node.children]}
    if isinstance(node, Quotient):
        return {
            "term_op": "Quotient",
            "numerator": serialize_term(node.numerator),
            "denominator": serialize_term(node.denominator),
        }
    if isinstance(node, FloorDiv):
        return {
            "term_op": "FloorDiv",
            "numerator": serialize_term(node.numerator),
            "denominator": serialize_term(node.denominator),
        }
    if isinstance(node, Remainder):
        return {
            "term_op": "Remainder",
            "numerator": serialize_term(node.numerator),
            "denominator": serialize_term(node.denominator),
        }
    if isinstance(node, Power):
        return {
            "term_op": "Power",
            "base": serialize_term(node.base),
            "exponent": serialize_term(node.exponent),
        }
    if isinstance(node, BitwiseXor):
        return {"term_op": "BitwiseXor", "children": [serialize_term(c) for c in node.children]}
    if isinstance(node, LeftShift):
        return {
            "term_op": "LeftShift",
            "shiftee": serialize_term(node.shiftee),
            "shift": serialize_term(node.shift),
        }
    if isinstance(node, RightShift):
        return {
            "term_op": "RightShift",
            "shiftee": serialize_term(node.shiftee),
            "shift": serialize_term(node.shift),
        }
    if isinstance(node, Call):
        return {
            "term_op": "Call",
            "function": serialize_term(node.function),
            "parameters": [serialize_term(p) for p in node.parameters],
        }
    if isinstance(node, Subscript):
        if isinstance(node.index, tuple):
            idx_payload: Any = {
                "tuple": True,
                "items": [serialize_term(i) for i in node.index],
            }
        else:
            idx_payload = {"tuple": False, "item": serialize_term(node.index)}
        return {
            "term_op": "Subscript",
            "aggregate": serialize_term(node.aggregate),
            "index": idx_payload,
        }
    if isinstance(node, Comparison):
        return {
            "term_op": "Comparison",
            "left": serialize_term(node.left),
            "operator": node.operator,
            "right": serialize_term(node.right),
        }
    if isinstance(node, LogicalAnd):
        return {"term_op": "LogicalAnd", "children": [serialize_term(c) for c in node.children]}
    if isinstance(node, LogicalOr):
        return {"term_op": "LogicalOr", "children": [serialize_term(c) for c in node.children]}
    if isinstance(node, LogicalNot):
        return {"term_op": "LogicalNot", "child": serialize_term(node.child)}
    if isinstance(node, Forall):
        return {
            "term_op": "Forall",
            "binders": _encode_binders(node.binders),
            "body": serialize_term(node.body),
            "guard": None if node.guard is None else serialize_term(node.guard),
        }
    if isinstance(node, Exists):
        return {
            "term_op": "Exists",
            "binders": _encode_binders(node.binders),
            "body": serialize_term(node.body),
            "guard": None if node.guard is None else serialize_term(node.guard),
        }
    if isinstance(node, Sum):
        return {
            "term_op": "Sum",
            "binders": _encode_binders(node.binders),
            "body": serialize_term(node.body),
            "guard": None if node.guard is None else serialize_term(node.guard),
        }
    if isinstance(node, Abs):
        return {"term_op": "Abs", "operand": serialize_term(node.operand)}
    if isinstance(node, Extremum):
        return {
            "term_op": "Extremum",
            "function": node.function,
            "arguments": [serialize_term(a) for a in node.arguments],
        }
    if isinstance(node, Elementary):
        return {
            "term_op": "Elementary",
            "function": node.function,
            "argument": serialize_term(node.argument),
        }
    if isinstance(node, MixedPartial):
        return {
            "term_op": "MixedPartial",
            "variable": serialize_term(node.variable),
            "body": serialize_term(node.body),
            "point": serialize_term(node.point),
            "orders": [serialize_term(o) for o in node.orders],
        }
    if isinstance(node, HasSum):
        return {
            "term_op": "HasSum",
            "series": serialize_term(node.series),
            "limit": serialize_term(node.limit),
        }
    if isinstance(node, OpaqueCall):
        sym = node.symbol
        sig = getattr(sym, "signature", None)
        arity = (
            len(sig.indices)
            if sig is not None and hasattr(sig, "indices")
            else len(node.arguments)
        )
        is_def = (
            getattr(sym, "body", None) is not None
            and getattr(sym, "parameters", None) is not None
        )
        return {
            "term_op": "OpaqueCall",
            "symbol": {
                "name": sym.name,
                "arity": arity,
                "lean_name": getattr(sym, "lean_name", None),
                "sympy_name": getattr(sym, "sympy_name", None),
                "is_library_def": is_def,
            },
            "arguments": [serialize_term(a) for a in node.arguments],
        }
    # Custom plugin Term subclass fallback (renders deterministically)
    return {
        "term_op": "Custom",
        "class": f"{type(node).__module__}.{type(node).__qualname__}",
        "rendered": node.render_term(),
        "children": [serialize_term(c) for c in node.children()],
    }


def deserialize_term(data: Any) -> Any:
    """Deserialize a native :class:`~lanky.ir.nodes.Term` or literal scalar from JSON."""
    if not isinstance(data, Mapping) or "term_op" not in data:
        return _decode_value(data)
    op = data["term_op"]
    if op == "Dim":
        return Dim(str(data["name"]))
    if op == "Var":
        return Var(str(data["name"]))
    if op == "Add":
        return Add(tuple(deserialize_term(c) for c in data["children"]))
    if op == "Product":
        return Product(tuple(deserialize_term(c) for c in data["children"]))
    if op == "Quotient":
        return Quotient(deserialize_term(data["numerator"]), deserialize_term(data["denominator"]))
    if op == "FloorDiv":
        return FloorDiv(deserialize_term(data["numerator"]), deserialize_term(data["denominator"]))
    if op == "Remainder":
        return Remainder(deserialize_term(data["numerator"]), deserialize_term(data["denominator"]))
    if op == "Power":
        return Power(deserialize_term(data["base"]), deserialize_term(data["exponent"]))
    if op == "BitwiseXor":
        return BitwiseXor(tuple(deserialize_term(c) for c in data["children"]))
    if op == "LeftShift":
        return LeftShift(deserialize_term(data["shiftee"]), deserialize_term(data["shift"]))
    if op == "RightShift":
        return RightShift(deserialize_term(data["shiftee"]), deserialize_term(data["shift"]))
    if op == "Call":
        return Call(
            deserialize_term(data["function"]),
            tuple(deserialize_term(p) for p in data["parameters"]),
        )
    if op == "Subscript":
        idx_data = data["index"]
        idx: Any = (
            tuple(deserialize_term(i) for i in idx_data["items"])
            if idx_data["tuple"]
            else deserialize_term(idx_data["item"])
        )
        return Subscript(deserialize_term(data["aggregate"]), idx)
    if op == "Comparison":
        return Comparison(
            deserialize_term(data["left"]),
            str(data["operator"]),
            deserialize_term(data["right"]),
        )
    if op == "LogicalAnd":
        return LogicalAnd(tuple(deserialize_term(c) for c in data["children"]))
    if op == "LogicalOr":
        return LogicalOr(tuple(deserialize_term(c) for c in data["children"]))
    if op == "LogicalNot":
        return LogicalNot(deserialize_term(data["child"]))
    if op == "Forall":
        guard = None if data["guard"] is None else deserialize_term(data["guard"])
        return Forall(_decode_binders(data["binders"]), deserialize_term(data["body"]), guard)
    if op == "Exists":
        guard = None if data["guard"] is None else deserialize_term(data["guard"])
        return Exists(_decode_binders(data["binders"]), deserialize_term(data["body"]), guard)
    if op == "Sum":
        guard = None if data["guard"] is None else deserialize_term(data["guard"])
        return Sum(_decode_binders(data["binders"]), deserialize_term(data["body"]), guard)
    if op == "Abs":
        return Abs(deserialize_term(data["operand"]))
    if op == "Extremum":
        return Extremum(
            str(data["function"]),
            tuple(deserialize_term(a) for a in data["arguments"]),
        )
    if op == "Elementary":
        return Elementary(str(data["function"]), deserialize_term(data["argument"]))
    if op == "MixedPartial":
        return MixedPartial(
            deserialize_term(data["variable"]),
            deserialize_term(data["body"]),
            deserialize_term(data["point"]),
            *(deserialize_term(o) for o in data["orders"]),
        )
    if op == "HasSum":
        return HasSum(deserialize_term(data["series"]), deserialize_term(data["limit"]))
    if op == "OpaqueCall":
        sym_data = data["symbol"]
        sym_name = str(sym_data["name"])
        args = tuple(deserialize_term(a) for a in data["arguments"])
        if sym_data.get("is_library_def"):
            from lanky.definitions import named

            found = named(sym_name)
            if found is not None:
                return OpaqueCall(found, args)
        import dataclasses

        from lanky.ir.nodes import opaque

        arity = max(1, int(sym_data.get("arity", len(args) or 1)))
        sym = opaque(sym_name, arity, sympy_name=sym_data.get("sympy_name"))
        if sym_data.get("lean_name") is not None:
            sym = dataclasses.replace(sym, lean_name=str(sym_data["lean_name"]))
        return OpaqueCall(sym, args)
    raise ValueError(f"Unsupported serialized term_op: {op!r}")


# }}}


# {{{ E-graph EquivalenceProof JSON codec


def _encode_egraph_expr(expr: Expr) -> dict[str, Any]:
    return {
        "__type__": "egraph_expr",
        "op": expr.op,
        "children": [_encode_egraph_expr(c) for c in expr.children],
        "value": _encode_value(expr.value),
    }


def _decode_egraph_expr(data: Mapping[str, Any]) -> Expr:
    from lanky.egraph.types import Expr

    return Expr(
        str(data["op"]),
        tuple(_decode_egraph_expr(c) for c in data["children"]),
        _decode_value(data["value"]),
    )


def _encode_equiv_proof(proof: EquivalenceProof) -> dict[str, Any]:
    return {
        "__type__": "egraph_proof",
        "source": _encode_egraph_expr(proof.source),
        "target": _encode_egraph_expr(proof.target),
        "steps": [
            {
                "before": _encode_egraph_expr(s.before),
                "after": _encode_egraph_expr(s.after),
                "rule_name": s.rule_name,
                "lemma_ref": s.lemma_ref,
                "direction": s.direction,
                "path": list(s.path),
                "substitution": {k: _encode_egraph_expr(v) for k, v in s.substitution.items()},
            }
            for s in proof.steps
        ],
        "lemmas_used": sorted(proof.lemmas_used),
    }


def _decode_equiv_proof(data: Mapping[str, Any]) -> EquivalenceProof:
    from lanky.egraph.types import EquivalenceProof, ProofStep

    steps = tuple(
        ProofStep(
            before=_decode_egraph_expr(s["before"]),
            after=_decode_egraph_expr(s["after"]),
            rule_name=str(s["rule_name"]),
            lemma_ref=str(s["lemma_ref"]),
            direction=s["direction"],
            path=tuple(int(i) for i in s.get("path", ())),
            substitution=MappingProxyType(
                {str(k): _decode_egraph_expr(v) for k, v in s.get("substitution", {}).items()}
            ),
        )
        for s in data.get("steps", ())
    )
    return EquivalenceProof(
        source=_decode_egraph_expr(data["source"]),
        target=_decode_egraph_expr(data["target"]),
        steps=steps,
        lemmas_used=frozenset(str(x) for x in data.get("lemmas_used", ())),
    )


# }}}


# {{{ Origin, Obligation, Justification, ProofNode, Certificate codecs


def origin_to_dict(origin: Origin) -> dict[str, Any]:
    return {
        "__type__": "origin",
        "kind": origin.kind,
        "line": origin.line,
        "file": origin.file,
        "detail": {str(k): _encode_value(v) for k, v in origin.detail.items()},
    }


def origin_from_dict(data: Mapping[str, Any]) -> Origin:
    raw_detail = data.get("detail") or {}
    return Origin(
        kind=str(data["kind"]),
        line=None if data.get("line") is None else int(data["line"]),
        file=None if data.get("file") is None else str(data["file"]),
        detail={str(k): _decode_value(v) for k, v in raw_detail.items()},
    )


def obligation_to_dict(obligation: Obligation) -> dict[str, Any]:
    params_d = [[name, serialize_domain(dom)] for name, dom in obligation.params]
    hyps_d = [serialize_term(h) for h in obligation.hypotheses]
    goal_d = serialize_term(obligation.goal)
    digest: str | None = obligation.__dict__.get("_cached_digest")
    if digest is None:
        canonical = json.dumps(
            {"params": params_d, "hypotheses": hyps_d, "goal": goal_d},
            sort_keys=True,
            separators=(",", ":"),
        )
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        object.__setattr__(obligation, "_cached_digest", digest)
    return {
        "__type__": "obligation",
        "schema_version": SCHEMA_VERSION,
        "id": obligation.id,
        "digest": digest,
        "params": params_d,
        "hypotheses": hyps_d,
        "goal": goal_d,
        "origin": None if obligation.origin is None else origin_to_dict(obligation.origin),
        "tags": list(obligation.tags),
    }


def obligation_from_dict(data: Mapping[str, Any]) -> Obligation:
    raw_origin = data.get("origin")
    return Obligation(
        id=str(data["id"]),
        params=tuple((str(n), deserialize_domain(d)) for n, d in data.get("params", ())),
        hypotheses=tuple(deserialize_term(h) for h in data.get("hypotheses", ())),
        goal=deserialize_term(data["goal"]),
        origin=None if raw_origin is None else origin_from_dict(raw_origin),
        tags=tuple(str(t) for t in data.get("tags", ())),
    )


def justification_to_dict(just: Justification) -> dict[str, Any]:
    if isinstance(just, AlgebraicRewrite):
        return {
            "just_kind": "AlgebraicRewrite",
            "proof": _encode_equiv_proof(just.proof),
            "ruleset": just.ruleset,
        }
    if isinstance(just, IntervalCert):
        return {
            "just_kind": "IntervalCert",
            "bounds": {
                k: [_encode_value(lo), _encode_value(hi)] for k, (lo, hi) in just.bounds.items()
            },
            "scheme": just.scheme,
            "error_bound": None if just.error_bound is None else _encode_value(just.error_bound),
            "domain": (
                None
                if just.domain is None
                else [_encode_value(just.domain[0]), _encode_value(just.domain[1])]
            ),
            "subboxes": just.subboxes,
            "output_bounds": (
                None
                if just.output_bounds is None
                else [_encode_value(just.output_bounds[0]), _encode_value(just.output_bounds[1])]
            ),
            "subdivisions": [
                {k: [_encode_value(lo), _encode_value(hi)] for k, (lo, hi) in sub.items()}
                for sub in just.subdivisions
            ],
            "detail": just.detail,
        }
    if isinstance(just, RoundingCert):
        return {
            "just_kind": "RoundingCert",
            "u": _encode_value(just.u),
            "n": just.n,
            "gamma_n": _encode_value(just.gamma_n),
            "scheme": just.scheme,
            "upper_bound": (
                None if just.upper_bound is None else _encode_value(just.upper_bound)
            ),
            "degree": just.degree,
            "fma": just.fma,
            "precision": just.precision,
            "detail": just.detail,
        }
    if type(just).__name__ == "ErrorBudgetCert" and type(just).__module__.startswith(
        "lanky.proof_ir"
    ):
        return {
            "just_kind": "ErrorBudgetCert",
            "model": just.model,  # type: ignore[attr-defined]
            "params": {
                str(k): _encode_value(v) for k, v in just.params.items()  # type: ignore[attr-defined]
            },
            "bound": _encode_value(just.bound),  # type: ignore[attr-defined]
            "bound_lo": (
                None
                if just.bound_lo is None  # type: ignore[attr-defined]
                else _encode_value(just.bound_lo)  # type: ignore[attr-defined]
            ),
            "detail": just.detail,  # type: ignore[attr-defined]
        }
    if isinstance(just, LemmaRef):
        return {
            "just_kind": "LemmaRef",
            "citation": just.citation,
            "bindings": {str(k): _encode_value(v) for k, v in just.bindings.items()},
            "module": just.module,
            "fact_id": just.fact_id,
        }
    if isinstance(just, AlgebraicIdentity):
        return {
            "just_kind": "AlgebraicIdentity",
            "method": just.method,
            "detail": just.detail,
            "witnesses": [justification_to_dict(w) for w in just.witnesses],
        }
    if isinstance(just, ExternalOracle):
        return {
            "just_kind": "ExternalOracle",
            "backend": just.backend,
            "witness": _encode_value(just.witness),
            "tactic": just.tactic,
            "detail": just.detail,
        }
    if isinstance(just, Hole):
        return {"just_kind": "Hole", "reason": just.reason}
    raise TypeError(f"Unsupported Justification type: {type(just)}")


def justification_from_dict(data: Mapping[str, Any]) -> Justification:
    kind = data["just_kind"]
    if kind == "AlgebraicRewrite":
        return AlgebraicRewrite(
            proof=_decode_equiv_proof(data["proof"]),
            ruleset=str(data.get("ruleset", "")),
        )
    if kind == "IntervalCert":
        bounds = {
            str(k): (_decode_value(pair[0]), _decode_value(pair[1]))
            for k, pair in (data.get("bounds") or {}).items()
        }
        raw_dom = data.get("domain")
        dom = None if raw_dom is None else (_decode_value(raw_dom[0]), _decode_value(raw_dom[1]))
        raw_err = data.get("error_bound")
        raw_out = data.get("output_bounds")
        out_b = None if raw_out is None else (_decode_value(raw_out[0]), _decode_value(raw_out[1]))
        raw_subs = data.get("subdivisions") or ()
        subs = tuple(
            {
                str(k): (_decode_value(pair[0]), _decode_value(pair[1]))
                for k, pair in sub.items()
            }
            for sub in raw_subs
        )
        return IntervalCert(
            bounds=bounds,
            scheme=str(data.get("scheme", "interval")),
            error_bound=None if raw_err is None else _decode_value(raw_err),
            domain=dom,
            subboxes=int(data.get("subboxes", 1)),
            output_bounds=out_b,
            subdivisions=subs,
            detail=str(data.get("detail", "")),
        )
    if kind == "RoundingCert":
        raw_ub = data.get("upper_bound")
        raw_deg = data.get("degree")
        return RoundingCert(
            u=_decode_value(data["u"]),
            n=int(data["n"]),
            gamma_n=_decode_value(data["gamma_n"]),
            scheme=str(data.get("scheme", "dot_product")),
            upper_bound=None if raw_ub is None else _decode_value(raw_ub),
            degree=None if raw_deg is None else int(raw_deg),
            fma=bool(data.get("fma", False)),
            precision=str(data.get("precision", "")),
            detail=str(data.get("detail", "")),
        )
    if kind == "ErrorBudgetCert":
        from lanky.proof_ir.error_budget import ErrorBudgetCert

        raw_params = data.get("params") or {}
        raw_lo = data.get("bound_lo")
        return ErrorBudgetCert(
            model=str(data["model"]),
            params={str(k): _decode_value(v) for k, v in raw_params.items()},
            bound=_decode_value(data["bound"]),
            bound_lo=None if raw_lo is None else _decode_value(raw_lo),
            detail=str(data.get("detail", "")),
        )
    if kind == "LemmaRef":
        bindings = {str(k): _decode_value(v) for k, v in (data.get("bindings") or {}).items()}
        return LemmaRef(
            citation=str(data["citation"]),
            bindings=bindings,
            module=str(data.get("module", "")),
            fact_id=None if data.get("fact_id") is None else str(data["fact_id"]),
        )
    if kind == "AlgebraicIdentity":
        return AlgebraicIdentity(
            method=str(data.get("method", "algebra")),
            detail=str(data.get("detail", "")),
            witnesses=tuple(justification_from_dict(w) for w in data.get("witnesses", ())),
        )
    if kind == "ExternalOracle":
        return ExternalOracle(
            backend=str(data["backend"]),
            witness=_decode_value(data.get("witness")),
            tactic=str(data.get("tactic", "")),
            detail=str(data.get("detail", "")),
        )
    if kind == "Hole":
        return Hole(reason=str(data.get("reason", "by(...)")))
    raise ValueError(f"Unknown Justification kind: {kind!r}")


def proof_node_to_dict(node: ProofNode) -> dict[str, Any]:
    origin_d = None if getattr(node, "origin", None) is None else origin_to_dict(node.origin)  # type: ignore[attr-defined]
    if isinstance(node, CaseSplit):
        return {
            "node_kind": "CaseSplit",
            "condition": serialize_term(node.condition),
            "then_branch": proof_node_to_dict(node.then_branch),
            "else_branch": proof_node_to_dict(node.else_branch),
            "origin": origin_d,
        }
    if isinstance(node, Induction):
        return {
            "node_kind": "Induction",
            "var": node.var,
            "measure": list(node.measure),
            "base": None if node.base is None else proof_node_to_dict(node.base),
            "step": proof_node_to_dict(node.step),
            "direction": node.direction,
            "bound": None if node.bound is None else serialize_term(node.bound),
            "origin": origin_d,
        }
    if isinstance(node, AssertStep):
        return {
            "node_kind": "AssertStep",
            "prop": serialize_term(node.prop),
            "justification": justification_to_dict(node.justification),
            "rest": proof_node_to_dict(node.rest),
            "label": node.label,
            "origin": origin_d,
        }
    if isinstance(node, ChainStep):
        return {
            "node_kind": "ChainStep",
            "links": [
                {
                    "left": serialize_term(link.left),
                    "relation": link.relation,
                    "right": serialize_term(link.right),
                    "justification": justification_to_dict(link.justification),
                    "origin": None if link.origin is None else origin_to_dict(link.origin),
                }
                for link in node.links
            ],
            "rest": proof_node_to_dict(node.rest),
            "label": node.label,
            "origin": origin_d,
        }
    if isinstance(node, Discharge):
        return {
            "node_kind": "Discharge",
            "justification": justification_to_dict(node.justification),
            "goal": None if node.goal is None else serialize_term(node.goal),
            "origin": origin_d,
        }
    raise TypeError(f"Unsupported ProofNode type: {type(node)}")


def proof_node_from_dict(data: Mapping[str, Any]) -> ProofNode:
    kind = data["node_kind"]
    raw_origin = data.get("origin")
    origin = None if raw_origin is None else origin_from_dict(raw_origin)
    if kind == "CaseSplit":
        return CaseSplit(
            condition=deserialize_term(data["condition"]),
            then_branch=proof_node_from_dict(data["then_branch"]),
            else_branch=proof_node_from_dict(data["else_branch"]),
            origin=origin,
        )
    if kind == "Induction":
        raw_base = data.get("base")
        raw_bound = data.get("bound")
        return Induction(
            var=str(data["var"]),
            measure=tuple(str(m) for m in data["measure"]),
            base=None if raw_base is None else proof_node_from_dict(raw_base),
            step=proof_node_from_dict(data["step"]),
            direction=str(data.get("direction", "down")),
            bound=None if raw_bound is None else deserialize_term(raw_bound),
            origin=origin,
        )
    if kind == "AssertStep":
        return AssertStep(
            prop=deserialize_term(data["prop"]),
            justification=justification_from_dict(data["justification"]),
            rest=proof_node_from_dict(data["rest"]),
            label=str(data.get("label", "")),
            origin=origin,
        )
    if kind == "ChainStep":
        links = tuple(
            ChainLink(
                left=deserialize_term(item["left"]),
                relation=str(item["relation"]),
                right=deserialize_term(item["right"]),
                justification=justification_from_dict(item["justification"]),
                origin=(
                    None if item.get("origin") is None else origin_from_dict(item["origin"])
                ),
            )
            for item in data["links"]
        )
        return ChainStep(
            links=links,
            rest=proof_node_from_dict(data["rest"]),
            label=str(data.get("label", "")),
            origin=origin,
        )
    if kind == "Discharge":
        raw_goal = data.get("goal")
        return Discharge(
            justification=justification_from_dict(data["justification"]),
            goal=None if raw_goal is None else deserialize_term(raw_goal),
            origin=origin,
        )
    raise ValueError(f"Unknown ProofNode kind: {kind!r}")


def certificate_to_dict(cert: Certificate) -> dict[str, Any]:
    return {
        "__type__": "certificate",
        "schema_version": SCHEMA_VERSION,
        "obligation_id": cert.obligation_id,
        "status": cert.status,
        "evidence_tier": cert.evidence_tier,
        "proof": None if cert.proof is None else proof_node_to_dict(cert.proof),
        "counterexample": (
            None
            if cert.counterexample is None
            else {str(k): _encode_value(v) for k, v in cert.counterexample.items()}
        ),
        "backend": cert.backend,
        "metadata": {str(k): _encode_value(v) for k, v in cert.metadata.items()},
    }


def certificate_from_dict(data: Mapping[str, Any]) -> Certificate:
    raw_proof = data.get("proof")
    raw_cex = data.get("counterexample")
    raw_meta = data.get("metadata") or {}
    return Certificate._from_deserialized_dict(
        obligation_id=str(data["obligation_id"]),
        status=str(data["status"]),
        evidence_tier=None if data.get("evidence_tier") is None else str(data["evidence_tier"]),
        proof=None if raw_proof is None else proof_node_from_dict(raw_proof),
        counterexample=(
            None
            if raw_cex is None
            else {str(k): _decode_value(v) for k, v in raw_cex.items()}
        ),
        backend=str(data.get("backend", "")),
        metadata={str(k): _decode_value(v) for k, v in raw_meta.items()},
    )


# }}}
