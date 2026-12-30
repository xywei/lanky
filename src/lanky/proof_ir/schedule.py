"""Backend-agnostic ProofIR obligation for loop schedule dependence preservation.

Represents RAW / WAR / WAW dependence-order preservation across loop schedule
transformations (fission, fusion, reversal, interchange, skewing, tiling):

    theta_before(w) <lex theta_before(r)  ==>  theta_after(w) <lex theta_after(r)

Provides:
* :class:`MemoryDependence`: typed RAW/WAR/WAW dependence edge on a buffer.
* :class:`ScheduleOrderObligation`: immutable, content-addressed ProofIR node
  with a fast finite-model counterexample refuter (:meth:`refute_finite_model`)
  and lowering to standard :class:`~lanky.proof_ir.Obligation`s for Lean 4
  replay (:meth:`to_obligations`, :meth:`to_obligation`).

This module imports no Lean backend, SymPy, NumPy, or ``pymbolic``.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from lanky.ir.nodes import (
    Add,
    Comparison,
    FloorDiv,
    LogicalAnd,
    LogicalNot,
    LogicalOr,
    Product,
    Remainder,
    Term,
    Var,
)
from lanky.prelude import Int, Nat
from lanky.proof_ir.types import (
    Certificate,
    EvidenceTier,
    Obligation,
    Origin,
    _StructuralDataclass,
)

__all__ = [
    "DEPENDENCE_KINDS",
    "MemoryDependence",
    "ScheduleOrderObligation",
]

#: Canonical memory dependence kinds.
DEPENDENCE_KINDS: frozenset[str] = frozenset({"RAW", "WAR", "WAW"})


def _as_expr_tuple(raw: Any, label: str) -> tuple[Any, ...]:
    if isinstance(raw, tuple):
        items = raw
    elif isinstance(raw, list):
        items = tuple(raw)
    else:
        items = (raw,)
    if not items:
        raise ValueError(f"{label} must be non-empty")
    for item in items:
        if isinstance(item, bool) or not isinstance(item, (int, Term)):
            raise TypeError(f"{label} entries must be int or Term, got {item!r}")
    return items


def _eval_int_expr(expr: Any, env: Mapping[str, int]) -> int:
    """Exact integer evaluator for affine/integer TermIR schedule & index expressions."""
    if isinstance(expr, bool):
        raise TypeError(f"Expected integer expression, got bool {expr!r}")
    if isinstance(expr, int):
        return expr
    if isinstance(expr, Var):
        if expr.name not in env:
            raise KeyError(f"Unbound variable {expr.name!r} in schedule expression")
        return env[expr.name]
    if isinstance(expr, Add):
        return sum(_eval_int_expr(c, env) for c in expr.children)
    if isinstance(expr, Product):
        acc = 1
        for c in expr.children:
            acc *= _eval_int_expr(c, env)
        return acc
    if isinstance(expr, FloorDiv):
        num = _eval_int_expr(expr.numerator, env)
        den = _eval_int_expr(expr.denominator, env)
        if den == 0:
            raise ZeroDivisionError("division by zero in schedule expression")
        return num // den
    if isinstance(expr, Remainder):
        num = _eval_int_expr(expr.numerator, env)
        den = _eval_int_expr(expr.denominator, env)
        if den == 0:
            raise ZeroDivisionError("modulo by zero in schedule expression")
        return num % den
    raise TypeError(f"Unsupported schedule integer expression: {type(expr).__name__} ({expr!r})")


def _eval_guard(expr: Any, env: Mapping[str, int]) -> bool:
    if isinstance(expr, bool):
        return expr
    if isinstance(expr, Comparison):
        left = _eval_int_expr(expr.left, env)
        right = _eval_int_expr(expr.right, env)
        op = expr.operator
        if op == "==":
            return left == right
        if op == "!=":
            return left != right
        if op == "<":
            return left < right
        if op == "<=":
            return left <= right
        if op == ">":
            return left > right
        if op == ">=":
            return left >= right
        raise ValueError(f"Unsupported guard operator {op!r}")
    if isinstance(expr, LogicalAnd):
        return all(_eval_guard(c, env) for c in expr.children)
    if isinstance(expr, LogicalOr):
        return any(_eval_guard(c, env) for c in expr.children)
    if isinstance(expr, LogicalNot):
        return not _eval_guard(expr.child, env)
    raise TypeError(f"Unsupported guard expression: {type(expr).__name__}")


def _subst_vars(expr: Any, mapping: Mapping[str, Var]) -> Any:
    if isinstance(expr, (bool, int)):
        return expr
    if isinstance(expr, Var):
        return mapping.get(expr.name, expr)
    if isinstance(expr, Add):
        return Add(tuple(_subst_vars(c, mapping) for c in expr.children))
    if isinstance(expr, Product):
        return Product(tuple(_subst_vars(c, mapping) for c in expr.children))
    if isinstance(expr, FloorDiv):
        return FloorDiv(
            _subst_vars(expr.numerator, mapping), _subst_vars(expr.denominator, mapping)
        )
    if isinstance(expr, Remainder):
        return Remainder(
            _subst_vars(expr.numerator, mapping), _subst_vars(expr.denominator, mapping)
        )
    if isinstance(expr, Comparison):
        return Comparison(
            _subst_vars(expr.left, mapping),
            expr.operator,
            _subst_vars(expr.right, mapping),
        )
    if isinstance(expr, LogicalAnd):
        return LogicalAnd(tuple(_subst_vars(c, mapping) for c in expr.children))
    if isinstance(expr, LogicalOr):
        return LogicalOr(tuple(_subst_vars(c, mapping) for c in expr.children))
    if isinstance(expr, LogicalNot):
        return LogicalNot(_subst_vars(expr.child, mapping))
    return expr


def _and_all(parts: Sequence[Any]) -> Any:
    if len(parts) == 1:
        return parts[0]
    return LogicalAnd(tuple(parts))


def _or_all(parts: Sequence[Any]) -> Any:
    if len(parts) == 1:
        return parts[0]
    return LogicalOr(tuple(parts))


def _lex_lt_prop(left: Sequence[Any], right: Sequence[Any]) -> Any:
    """Build the exact TermIR proposition ``left <lex right`` for equal-length tuples."""
    if len(left) != len(right):
        raise ValueError(
            f"Lexicographic comparison requires equal timestamp arities, "
            f"got {len(left)} vs {len(right)}"
        )
    disjuncts: list[Any] = []
    eq_prefix: list[Any] = []
    for a, b in zip(left, right, strict=True):
        lt_part = Comparison(a, "<", b)
        disjuncts.append(_and_all([*eq_prefix, lt_part]) if eq_prefix else lt_part)
        eq_prefix.append(Comparison(a, "==", b))
    return _or_all(disjuncts)


@dataclass(frozen=True, eq=False)
class MemoryDependence(_StructuralDataclass):
    """A RAW, WAR, or WAW dependence edge between two statements on ``buffer``."""

    kind: str
    buffer: str
    source_stmt: str
    target_stmt: str
    source_index: tuple[Any, ...]
    target_index: tuple[Any, ...]
    source_guard: Any = True
    target_guard: Any = True

    def __post_init__(self) -> None:
        if self.kind not in DEPENDENCE_KINDS:
            raise ValueError(
                f"MemoryDependence.kind must be one of {sorted(DEPENDENCE_KINDS)}, "
                f"got {self.kind!r}"
            )
        if not isinstance(self.buffer, str) or not self.buffer.strip():
            raise ValueError(f"MemoryDependence.buffer must be non-empty str, got {self.buffer!r}")
        if not isinstance(self.source_stmt, str) or not self.source_stmt.strip():
            raise ValueError("MemoryDependence.source_stmt must be non-empty str")
        if not isinstance(self.target_stmt, str) or not self.target_stmt.strip():
            raise ValueError("MemoryDependence.target_stmt must be non-empty str")
        src_idx = _as_expr_tuple(self.source_index, "MemoryDependence.source_index")
        tgt_idx = _as_expr_tuple(self.target_index, "MemoryDependence.target_index")
        if len(src_idx) != len(tgt_idx):
            raise ValueError(
                f"MemoryDependence index ranks must match, got {len(src_idx)} vs {len(tgt_idx)}"
            )
        object.__setattr__(self, "source_index", src_idx)
        object.__setattr__(self, "target_index", tgt_idx)


@dataclass(frozen=True, eq=False)
class ScheduleOrderObligation(_StructuralDataclass):
    """Backend-agnostic ProofIR obligation for schedule dependence-order preservation.

    States that for every dependence edge ``(s_src, s_tgt)`` on ``buffer`` and
    every pair of in-bounds iterations ``(p_src, p_tgt)`` accessing the same
    address:

        theta_before(s_src, p_src) <lex theta_before(s_tgt, p_tgt)
          ==> theta_after(s_src, p_src) <lex theta_after(s_tgt, p_tgt)
    """

    id: str
    index_vars: tuple[str, ...]
    domain_bounds: Mapping[str, tuple[Any, Any]]
    theta_before: Mapping[str, tuple[Any, ...]]
    theta_after: Mapping[str, tuple[Any, ...]]
    dependences: tuple[MemoryDependence, ...]
    size_params: tuple[str, ...] = ("n",)
    transform: str = ""
    origin: Origin | None = None
    tags: tuple[str, ...] = field(default=("schedule-order",))

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError(f"ScheduleOrderObligation.id must be non-empty str, got {self.id!r}")
        idx_vars = (
            (self.index_vars,) if isinstance(self.index_vars, str) else tuple(self.index_vars)
        )
        if not idx_vars or not all(isinstance(v, str) and v for v in idx_vars):
            raise ValueError("ScheduleOrderObligation.index_vars must be non-empty tuple of names")
        object.__setattr__(self, "index_vars", idx_vars)

        sz_params = (
            (self.size_params,) if isinstance(self.size_params, str) else tuple(self.size_params)
        )
        if not all(isinstance(v, str) and v for v in sz_params):
            raise ValueError("ScheduleOrderObligation.size_params entries must be non-empty str")
        object.__setattr__(self, "size_params", sz_params)

        norm_bounds: dict[str, tuple[Any, Any]] = {}
        for var in idx_vars:
            if var not in self.domain_bounds:
                raise ValueError(f"ScheduleOrderObligation.domain_bounds missing index var {var!r}")
            lo, hi = self.domain_bounds[var]
            norm_bounds[var] = (lo, hi)
        object.__setattr__(self, "domain_bounds", MappingProxyType(norm_bounds))

        def _norm_sched(raw: Mapping[str, Any], label: str) -> Mapping[str, tuple[Any, ...]]:
            out = {str(k): _as_expr_tuple(v, f"{label}[{k!r}]") for k, v in raw.items()}
            if not out:
                raise ValueError(f"{label} must be non-empty")
            arities = {len(v) for v in out.values()}
            if len(arities) != 1:
                raise ValueError(f"{label} timestamps must share one arity, got {sorted(arities)}")
            return MappingProxyType(out)

        tb = _norm_sched(self.theta_before, "theta_before")
        ta = _norm_sched(self.theta_after, "theta_after")
        if set(tb.keys()) != set(ta.keys()):
            raise ValueError(
                f"theta_before statements {sorted(tb)} do not match theta_after {sorted(ta)}"
            )
        object.__setattr__(self, "theta_before", tb)
        object.__setattr__(self, "theta_after", ta)

        deps = tuple(self.dependences)
        for dep in deps:
            if not isinstance(dep, MemoryDependence):
                raise TypeError(f"dependences entries must be MemoryDependence, got {type(dep)}")
            if dep.source_stmt not in tb or dep.target_stmt not in tb:
                raise ValueError(
                    f"Dependence ({dep.source_stmt} -> {dep.target_stmt}) references unknown stmt"
                )
        object.__setattr__(self, "dependences", deps)
        object.__setattr__(self, "tags", tuple(str(t) for t in self.tags))

    def refute_finite_model(self, *, max_n: int = 4) -> Certificate:
        """Exhaustively search small sizes ``1..max_n`` for a dependence-order counterexample.

        Returns:
            * ``Certificate(status="refuted", evidence_tier="refuted", counterexample=...)``
              immediately upon finding an inverted dependence edge.
            * ``Certificate(status="tested", evidence_tier="numerically-tested")``
              if every tested instance up to ``max_n`` preserves all dependences.
        """
        if max_n < 1:
            raise ValueError(f"max_n must be >= 1, got {max_n}")

        checked_pairs = 0
        size_grid = (
            itertools.product(range(1, max_n + 1), repeat=len(self.size_params))
            if self.size_params
            else [()]
        )

        for sizes in size_grid:
            base_env = dict(zip(self.size_params, sizes, strict=True))
            ranges: list[range] = []
            for var in self.index_vars:
                lo_e, hi_e = self.domain_bounds[var]
                lo = _eval_int_expr(lo_e, base_env)
                hi = _eval_int_expr(hi_e, base_env)
                ranges.append(range(lo, hi))
            points = list(itertools.product(*ranges))
            if not points:
                continue

            for dep in self.dependences:
                # Bucket source instances by accessed address for O(|D|) conflict matching
                src_by_addr: dict[
                    tuple[int, ...],
                    list[tuple[dict[str, int], tuple[int, ...], tuple[int, ...]]],
                ] = {}
                for pt in points:
                    env = {**base_env, **dict(zip(self.index_vars, pt, strict=True))}
                    if not _eval_guard(dep.source_guard, env):
                        continue
                    addr = tuple(_eval_int_expr(e, env) for e in dep.source_index)
                    t_bef = tuple(
                        _eval_int_expr(e, env) for e in self.theta_before[dep.source_stmt]
                    )
                    t_aft = tuple(
                        _eval_int_expr(e, env) for e in self.theta_after[dep.source_stmt]
                    )
                    src_by_addr.setdefault(addr, []).append((env, t_bef, t_aft))

                for pt in points:
                    env_t = {**base_env, **dict(zip(self.index_vars, pt, strict=True))}
                    if not _eval_guard(dep.target_guard, env_t):
                        continue
                    addr = tuple(_eval_int_expr(e, env_t) for e in dep.target_index)
                    candidates = src_by_addr.get(addr)
                    if not candidates:
                        continue
                    t_bef_tgt = tuple(
                        _eval_int_expr(e, env_t) for e in self.theta_before[dep.target_stmt]
                    )
                    t_aft_tgt = tuple(
                        _eval_int_expr(e, env_t) for e in self.theta_after[dep.target_stmt]
                    )
                    for env_s, t_bef_src, t_aft_src in candidates:
                        if t_bef_src < t_bef_tgt:
                            checked_pairs += 1
                            if not (t_aft_src < t_aft_tgt):
                                cex = {
                                    "sizes": dict(base_env),
                                    "dependence_kind": dep.kind,
                                    "buffer": dep.buffer,
                                    "address": addr[0] if len(addr) == 1 else list(addr),
                                    "source_stmt": dep.source_stmt,
                                    "target_stmt": dep.target_stmt,
                                    "source_point": {v: env_s[v] for v in self.index_vars},
                                    "target_point": {v: env_t[v] for v in self.index_vars},
                                    "before_source": list(t_bef_src),
                                    "before_target": list(t_bef_tgt),
                                    "after_source": list(t_aft_src),
                                    "after_target": list(t_aft_tgt),
                                }
                                return Certificate(
                                    obligation_id=self.id,
                                    status="refuted",
                                    evidence_tier=EvidenceTier.REFUTED,
                                    proof=None,
                                    counterexample=cex,
                                    backend="finite-model-schedule",
                                    metadata={
                                        "obligation_digest": self.digest(),
                                        "transform": self.transform,
                                        "dependence_kind": dep.kind,
                                        "buffer": dep.buffer,
                                        "max_n": max_n,
                                        "reason": (
                                            f"{dep.kind} dependence on {dep.buffer!r} inverted: "
                                            f"{dep.source_stmt}({cex['source_point']}) -> "
                                            f"{dep.target_stmt}({cex['target_point']}) "
                                            f"was {t_bef_src} < {t_bef_tgt}, "
                                            f"became {t_aft_src} vs {t_aft_tgt}"
                                        ),
                                    },
                                )

        return Certificate(
            obligation_id=self.id,
            status="tested",
            evidence_tier=EvidenceTier.NUMERICALLY_TESTED,
            proof=None,
            counterexample=None,
            backend="finite-model-schedule",
            metadata={
                "obligation_digest": self.digest(),
                "transform": self.transform,
                "max_n": max_n,
                "checked_dependence_pairs": checked_pairs,
            },
        )

    def to_obligations(self) -> tuple[Obligation, ...]:
        """Lower each dependence edge to a backend-agnostic :class:`Obligation` over ``Int``."""
        src_map = {v: Var(f"{v}_src") for v in self.index_vars}
        tgt_map = {v: Var(f"{v}_tgt") for v in self.index_vars}
        params: list[tuple[str, Any]] = [(s, Nat) for s in self.size_params]
        for v in self.index_vars:
            params.append((f"{v}_src", Int))
            params.append((f"{v}_tgt", Int))
        params_t = tuple(params)

        out: list[Obligation] = []
        for idx, dep in enumerate(self.dependences):
            hyps: list[Any] = []
            for v in self.index_vars:
                lo_e, hi_e = self.domain_bounds[v]
                hyps.append(Comparison(lo_e, "<=", src_map[v]))
                hyps.append(Comparison(src_map[v], "<", hi_e))
                hyps.append(Comparison(lo_e, "<=", tgt_map[v]))
                hyps.append(Comparison(tgt_map[v], "<", hi_e))
            if dep.source_guard is not True:
                hyps.append(_subst_vars(dep.source_guard, src_map))
            if dep.target_guard is not True:
                hyps.append(_subst_vars(dep.target_guard, tgt_map))
            for s_idx, t_idx in zip(dep.source_index, dep.target_index, strict=True):
                hyps.append(
                    Comparison(_subst_vars(s_idx, src_map), "==", _subst_vars(t_idx, tgt_map))
                )

            before_src = tuple(_subst_vars(e, src_map) for e in self.theta_before[dep.source_stmt])
            before_tgt = tuple(_subst_vars(e, tgt_map) for e in self.theta_before[dep.target_stmt])
            after_src = tuple(_subst_vars(e, src_map) for e in self.theta_after[dep.source_stmt])
            after_tgt = tuple(_subst_vars(e, tgt_map) for e in self.theta_after[dep.target_stmt])
            hyps.append(_lex_lt_prop(before_src, before_tgt))
            goal = _lex_lt_prop(after_src, after_tgt)

            out.append(
                Obligation(
                    id=f"{self.id}:dep_{idx}_{dep.kind}_{dep.buffer}",
                    params=params_t,
                    hypotheses=tuple(hyps),
                    goal=goal,
                    origin=self.origin,
                    tags=(*self.tags, dep.kind.lower()),
                )
            )
        return tuple(out)

    def to_obligation(self) -> Obligation:
        """Lower to a single :class:`Obligation` (conjoining all dependence edges)."""
        obs = self.to_obligations()
        if not obs:
            return Obligation(
                id=self.id,
                params=tuple((s, Nat) for s in self.size_params),
                hypotheses=(),
                goal=Comparison(0, "==", 0),
                origin=self.origin,
                tags=self.tags,
            )
        if len(obs) == 1:
            first = obs[0]
            return Obligation(
                id=self.id,
                params=first.params,
                hypotheses=first.hypotheses,
                goal=first.goal,
                origin=self.origin,
                tags=self.tags,
            )
        # Combine multiple edges as conjunction of implications over shared parameters.
        implications = [
            _or_all([LogicalNot(_and_all(list(ob.hypotheses))), ob.goal])
            if ob.hypotheses
            else ob.goal
            for ob in obs
        ]
        return Obligation(
            id=self.id,
            params=obs[0].params,
            hypotheses=(),
            goal=_and_all(implications),
            origin=self.origin,
            tags=self.tags,
        )

    def digest(self) -> str:
        """Deterministic SHA-256 content-addressed digest of this obligation."""
        cached: str | None = self.__dict__.get("_cached_digest")
        if cached is not None:
            return cached
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        computed = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        object.__setattr__(self, "_cached_digest", computed)
        return computed

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        from lanky.proof_ir.serde import SCHEMA_VERSION, origin_to_dict, serialize_term

        return {
            "__type__": "schedule_order_obligation",
            "schema_version": SCHEMA_VERSION,
            "id": self.id,
            "index_vars": list(self.index_vars),
            "size_params": list(self.size_params),
            "domain_bounds": {
                k: [serialize_term(lo), serialize_term(hi)]
                for k, (lo, hi) in self.domain_bounds.items()
            },
            "theta_before": {
                k: [serialize_term(e) for e in v] for k, v in self.theta_before.items()
            },
            "theta_after": {
                k: [serialize_term(e) for e in v] for k, v in self.theta_after.items()
            },
            "dependences": [
                {
                    "kind": d.kind,
                    "buffer": d.buffer,
                    "source_stmt": d.source_stmt,
                    "target_stmt": d.target_stmt,
                    "source_index": [serialize_term(e) for e in d.source_index],
                    "target_index": [serialize_term(e) for e in d.target_index],
                    "source_guard": serialize_term(d.source_guard),
                    "target_guard": serialize_term(d.target_guard),
                }
                for d in self.dependences
            ],
            "transform": self.transform,
            "origin": None if self.origin is None else origin_to_dict(self.origin),
            "tags": list(self.tags),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ScheduleOrderObligation:
        """Reconstruct a :class:`ScheduleOrderObligation` from :meth:`to_dict` output."""
        from lanky.proof_ir.serde import deserialize_term, origin_from_dict

        raw_origin = data.get("origin")
        return cls(
            id=str(data["id"]),
            index_vars=tuple(str(v) for v in data["index_vars"]),
            size_params=tuple(str(v) for v in data.get("size_params", ("n",))),
            domain_bounds={
                str(k): (deserialize_term(pair[0]), deserialize_term(pair[1]))
                for k, pair in data["domain_bounds"].items()
            },
            theta_before={
                str(k): tuple(deserialize_term(e) for e in vec)
                for k, vec in data["theta_before"].items()
            },
            theta_after={
                str(k): tuple(deserialize_term(e) for e in vec)
                for k, vec in data["theta_after"].items()
            },
            dependences=tuple(
                MemoryDependence(
                    kind=str(d["kind"]),
                    buffer=str(d["buffer"]),
                    source_stmt=str(d["source_stmt"]),
                    target_stmt=str(d["target_stmt"]),
                    source_index=tuple(deserialize_term(e) for e in d["source_index"]),
                    target_index=tuple(deserialize_term(e) for e in d["target_index"]),
                    source_guard=deserialize_term(d.get("source_guard", True)),
                    target_guard=deserialize_term(d.get("target_guard", True)),
                )
                for d in data["dependences"]
            ),
            transform=str(data.get("transform", "")),
            origin=None if raw_origin is None else origin_from_dict(raw_origin),
            tags=tuple(str(t) for t in data.get("tags", ("schedule-order",))),
        )
