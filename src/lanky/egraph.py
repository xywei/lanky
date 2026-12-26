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

import math
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal, Protocol, runtime_checkable

__all__ = [
    "AstSizeCost",
    "CostModel",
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
    "RING_RULES",
    "RewriteRule",
    "SEMIRING_RULES",
    "SaturationStats",
    "SimplifyResult",
    "const",
    "expr_cost",
    "fma",
    "from_term",
    "render_expr",
    "replay_proof",
    "simplify_with_proof",
    "to_term",
    "var",
    "verify_proof_with_lanky",
]

#: Identifier for an equivalence class (and concrete term node) inside an :class:`EGraph`.
EClassId = int

_INFIX_OPS: dict[str, tuple[str, int]] = {
    "add": ("+", 10),
    "sub": ("-", 10),
    "mul": ("*", 20),
    "div": ("/", 20),
    "floordiv": ("//", 20),
    "mod": ("%", 20),
    "pow": ("**", 30),
    "xor": ("^", 5),
    "lshift": ("<<", 8),
    "rshift": (">>", 8),
}


class NotEquivalentError(ValueError):
    """Raised when :meth:`EGraph.explain` is asked to justify two non-equivalent terms."""


# {{{ Core pure-Python expression & E-node types


def _is_fraction(value: Any) -> bool:
    """Return whether ``value`` is a :class:`fractions.Fraction` without eager import."""
    mod = sys.modules.get("fractions")
    return mod is not None and isinstance(value, mod.Fraction)


def _normalize_const(value: Any) -> Any:
    """Normalize exact scalar constants so hash-consing avoids int/Fraction drift."""
    if isinstance(value, bool):
        return value
    if _is_fraction(value) and value.denominator == 1:
        return int(value.numerator)
    return value


def _as_expr(value: Any) -> Expr:
    if isinstance(value, Expr):
        return value
    if isinstance(value, bool):
        return Expr("bool", (), value)
    if isinstance(value, (int, float, complex)) or _is_fraction(value):
        return Expr("const", (), _normalize_const(value))
    raise TypeError(f"cannot lift {value!r} to an egraph Expr")


@dataclass(frozen=True, slots=True)
class ENode:
    """One hash-consed operator node whose children are :data:`EClassId`s."""

    op: str
    children: tuple[EClassId, ...] = ()
    value: Any = None

    def __post_init__(self) -> None:
        if self.op == "const":
            if isinstance(self.value, bool):
                object.__setattr__(self, "op", "bool")
            else:
                object.__setattr__(self, "value", _normalize_const(self.value))


@dataclass(frozen=True, slots=True)
class Expr:
    """Standalone immutable expression tree decoupled from mutable E-graph IDs."""

    op: str
    children: tuple[Expr, ...] = ()
    value: Any = None

    def __post_init__(self) -> None:
        if self.op == "const":
            if isinstance(self.value, bool):
                object.__setattr__(self, "op", "bool")
            else:
                object.__setattr__(self, "value", _normalize_const(self.value))

    def __add__(self, other: Any) -> Expr:
        return Expr("add", (self, _as_expr(other)))

    def __radd__(self, other: Any) -> Expr:
        return Expr("add", (_as_expr(other), self))

    def __sub__(self, other: Any) -> Expr:
        return Expr("sub", (self, _as_expr(other)))

    def __rsub__(self, other: Any) -> Expr:
        return Expr("sub", (_as_expr(other), self))

    def __mul__(self, other: Any) -> Expr:
        return Expr("mul", (self, _as_expr(other)))

    def __rmul__(self, other: Any) -> Expr:
        return Expr("mul", (_as_expr(other), self))

    def __truediv__(self, other: Any) -> Expr:
        return Expr("div", (self, _as_expr(other)))

    def __rtruediv__(self, other: Any) -> Expr:
        return Expr("div", (_as_expr(other), self))

    def __floordiv__(self, other: Any) -> Expr:
        return Expr("floordiv", (self, _as_expr(other)))

    def __rfloordiv__(self, other: Any) -> Expr:
        return Expr("floordiv", (_as_expr(other), self))

    def __mod__(self, other: Any) -> Expr:
        return Expr("mod", (self, _as_expr(other)))

    def __rmod__(self, other: Any) -> Expr:
        return Expr("mod", (_as_expr(other), self))

    def __pow__(self, other: Any) -> Expr:
        return Expr("pow", (self, _as_expr(other)))

    def __rpow__(self, other: Any) -> Expr:
        return Expr("pow", (_as_expr(other), self))

    def __neg__(self) -> Expr:
        return Expr("neg", (self,))

    def __str__(self) -> str:
        return render_expr(self)

    def size(self) -> int:
        """Total AST node count."""
        return 1 + sum(c.size() for c in self.children)

    def op_counts(self) -> dict[str, int]:
        """Histogram of operator tags across this tree."""
        counts: dict[str, int] = {}
        stack = [self]
        while stack:
            cur = stack.pop()
            counts[cur.op] = counts.get(cur.op, 0) + 1
            stack.extend(cur.children)
        return counts

    def free_vars(self) -> frozenset[str]:
        """All variable names occurring in this tree."""
        names: set[str] = set()
        stack = [self]
        while stack:
            cur = stack.pop()
            if cur.op == "var" and isinstance(cur.value, str):
                names.add(cur.value)
            stack.extend(cur.children)
        return frozenset(names)


def const(value: Any) -> Expr:
    """Build a constant :class:`Expr`."""
    return Expr("const", (), _normalize_const(value))


def var(name: str) -> Expr:
    """Build a variable :class:`Expr`."""
    return Expr("var", (), name)


def fma(a: Any, b: Any, c: Any) -> Expr:
    """Build a fused multiply-add ``fma(a, b, c) = a * b + c`` :class:`Expr`."""
    return Expr("fma", (from_term(a), from_term(b), from_term(c)))


def render_expr(expr: Expr, _parent_prec: int = 0) -> str:
    """Render an :class:`Expr` into concise mathematical notation."""
    if expr.op == "var":
        return str(expr.value)
    if expr.op in ("const", "bool"):
        if _is_fraction(expr.value) and expr.value.denominator != 1:
            text = f"{expr.value.numerator}/{expr.value.denominator}"
            return f"({text})" if _parent_prec > 15 else text
        return repr(expr.value)
    if expr.op == "neg" and len(expr.children) == 1:
        inner = render_expr(expr.children[0], 25)
        text = f"-{inner}"
        return f"({text})" if _parent_prec > 25 else text
    if expr.op in _INFIX_OPS and len(expr.children) == 2:
        sym, prec = _INFIX_OPS[expr.op]
        left = render_expr(expr.children[0], prec)
        right_prec = prec + 1 if expr.op in ("sub", "div", "floordiv", "mod", "pow") else prec
        right = render_expr(expr.children[1], right_prec)
        sep = f" {sym} " if sym not in ("*", "**") else sym
        text = f"{left}{sep}{right}"
        return f"({text})" if prec < _parent_prec else text
    if expr.op == "subscript" and len(expr.children) >= 2:
        base = render_expr(expr.children[0], 40)
        idx = ", ".join(render_expr(c, 0) for c in expr.children[1:])
        return f"{base}[{idx}]"
    args = ", ".join(render_expr(c, 0) for c in expr.children)
    if expr.op == "call" and expr.value is not None:
        return f"{expr.value}({args})"
    if expr.value is not None:
        return f"{expr.op}[{expr.value}]({args})"
    return f"{expr.op}({args})"


def _subterm_at(expr: Expr, path: tuple[int, ...]) -> Expr:
    cur = expr
    for idx in path:
        cur = cur.children[idx]
    return cur


def _replace_at(expr: Expr, path: tuple[int, ...], replacement: Expr) -> Expr:
    if not path:
        return replacement
    idx = path[0]
    new_child = _replace_at(expr.children[idx], path[1:], replacement)
    if new_child == expr.children[idx]:
        return expr
    new_children = list(expr.children)
    new_children[idx] = new_child
    return Expr(expr.op, tuple(new_children), expr.value)


# }}}


# {{{ Pattern language and verified rewrite rules


def _as_pattern(value: Any) -> Pattern:
    if isinstance(value, (PatVar, PatNode)):
        return value
    if isinstance(value, bool):
        return PatNode("bool", (), value)
    if isinstance(value, (int, float, complex)) or _is_fraction(value):
        return PatNode("const", (), _normalize_const(value))
    raise TypeError(f"cannot lift {value!r} to an egraph Pattern")


class _PatOps:
    """Arithmetic builder operators shared by :class:`PatVar` and :class:`PatNode`."""

    def __add__(self, other: Any) -> PatNode:
        return PatNode("add", (self, _as_pattern(other)))  # type: ignore[arg-type]

    def __radd__(self, other: Any) -> PatNode:
        return PatNode("add", (_as_pattern(other), self))  # type: ignore[arg-type]

    def __sub__(self, other: Any) -> PatNode:
        return PatNode("sub", (self, _as_pattern(other)))  # type: ignore[arg-type]

    def __rsub__(self, other: Any) -> PatNode:
        return PatNode("sub", (_as_pattern(other), self))  # type: ignore[arg-type]

    def __mul__(self, other: Any) -> PatNode:
        return PatNode("mul", (self, _as_pattern(other)))  # type: ignore[arg-type]

    def __rmul__(self, other: Any) -> PatNode:
        return PatNode("mul", (_as_pattern(other), self))  # type: ignore[arg-type]

    def __truediv__(self, other: Any) -> PatNode:
        return PatNode("div", (self, _as_pattern(other)))  # type: ignore[arg-type]

    def __rtruediv__(self, other: Any) -> PatNode:
        return PatNode("div", (_as_pattern(other), self))  # type: ignore[arg-type]

    def __pow__(self, other: Any) -> PatNode:
        return PatNode("pow", (self, _as_pattern(other)))  # type: ignore[arg-type]

    def __rpow__(self, other: Any) -> PatNode:
        return PatNode("pow", (_as_pattern(other), self))  # type: ignore[arg-type]

    def __neg__(self) -> PatNode:
        return PatNode("neg", (self,))  # type: ignore[arg-type]


@dataclass(frozen=True, slots=True)
class PatVar(_PatOps):
    """Pattern variable matching any E-class."""

    name: str


@dataclass(frozen=True, slots=True)
class PatNode(_PatOps):
    """Pattern operator node matching an :class:`ENode` with the same ``op`` and ``value``."""

    op: str
    children: tuple[Pattern, ...] = ()
    value: Any = None

    def __post_init__(self) -> None:
        if self.op == "const":
            if isinstance(self.value, bool):
                object.__setattr__(self, "op", "bool")
            else:
                object.__setattr__(self, "value", _normalize_const(self.value))


Pattern = PatVar | PatNode


def _instantiate_pattern_expr(pat: Pattern, subst: Mapping[str, Expr]) -> Expr:
    if isinstance(pat, PatVar):
        return subst[pat.name]
    return Expr(
        pat.op,
        tuple(_instantiate_pattern_expr(child, subst) for child in pat.children),
        pat.value,
    )


def _pattern_vars(pat: Pattern) -> frozenset[str]:
    if isinstance(pat, PatVar):
        return frozenset({pat.name})
    out: set[str] = set()
    for c in pat.children:
        out.update(_pattern_vars(c))
    return frozenset(out)


@dataclass(frozen=True)
class RewriteRule:
    """A verified algebraic rewrite rule carrying a mandatory ``lemma_ref``."""

    name: str
    lhs: Pattern
    rhs: Pattern
    lemma_ref: str
    guard: Callable[[EGraph, Mapping[str, EClassId]], bool] | None = None
    bidirectional: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("RewriteRule.name must be a non-empty string")
        if not isinstance(self.lemma_ref, str) or not self.lemma_ref.strip():
            raise ValueError(
                f"RewriteRule {self.name!r} must carry a non-empty lemma_ref"
            )
        if not isinstance(self.lhs, (PatVar, PatNode)):
            raise TypeError(f"RewriteRule.lhs must be a Pattern, got {self.lhs!r}")
        if not isinstance(self.rhs, (PatVar, PatNode)):
            raise TypeError(f"RewriteRule.rhs must be a Pattern, got {self.rhs!r}")
        lhs_vars = _pattern_vars(self.lhs)
        rhs_vars = _pattern_vars(self.rhs)
        if not rhs_vars <= lhs_vars:
            missing = sorted(rhs_vars - lhs_vars)
            raise ValueError(
                f"RewriteRule {self.name!r} rhs references unbound pattern vars: {missing}"
            )
        if self.bidirectional and not lhs_vars <= rhs_vars:
            missing = sorted(lhs_vars - rhs_vars)
            raise ValueError(
                f"Bidirectional RewriteRule {self.name!r} lhs references vars absent from "
                f"rhs: {missing}"
            )


# }}}


# {{{ Proof certificates & statistics


@dataclass(frozen=True)
class ProofStep:
    """One atomic verified rewrite step transforming ``before`` into ``after``."""

    before: Expr
    after: Expr
    rule_name: str
    lemma_ref: str
    direction: Literal["forward", "backward"]
    path: tuple[int, ...] = ()
    substitution: Mapping[str, Expr] = field(default_factory=lambda: MappingProxyType({}))

    @property
    def is_congruence(self) -> bool:
        """Whether this rewrite was applied inside a subterm (congruence context)."""
        return bool(self.path)

    def format(self) -> str:
        loc = f" at path {self.path}" if self.path else ""
        arrow = "->" if self.direction == "forward" else "<-"
        return (
            f"{render_expr(self.before)} == {render_expr(self.after)}  "
            f"[{self.rule_name} ({arrow}) | {self.lemma_ref}{loc}]"
        )


@dataclass(frozen=True)
class EquivalenceProof:
    """Step-by-step proof certificate that ``source == target`` in the E-graph."""

    source: Expr
    target: Expr
    steps: tuple[ProofStep, ...]
    lemmas_used: frozenset[str]

    def __len__(self) -> int:
        return len(self.steps)

    def format(self) -> str:
        lines = [f"Proof: {render_expr(self.source)} == {render_expr(self.target)}"]
        if not self.steps:
            lines.append("  (reflexivity)")
        else:
            for idx, step in enumerate(self.steps, start=1):
                lines.append(f"  {idx}. {step.format()}")
        if self.lemmas_used:
            lines.append(f"  Lemmas: {', '.join(sorted(self.lemmas_used))}")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.format()


@dataclass(frozen=True)
class SaturationStats:
    """Summary metrics from a bounded :meth:`EGraph.saturate` run."""

    iterations: int
    applied_rewrites: int
    congruence_merges: int
    num_classes: int
    num_nodes: int
    saturated: bool
    stop_reason: Literal["saturated", "iter_limit", "node_limit", "goal_reached"]
    elapsed_ms: float


@dataclass(frozen=True)
class ProofVerificationResult:
    """Outcome of verifying an :class:`EquivalenceProof` against exact algebra."""

    verified: bool
    status: str
    oracle: str
    steps_checked: int
    lemmas_used: frozenset[str]
    detail: str = ""

    def __bool__(self) -> bool:
        return self.verified


# }}}


# {{{ Cost models


@runtime_checkable
class CostModel(Protocol):
    """Protocol for pluggable bottom-up E-graph extraction cost models."""

    def node_cost(
        self,
        node: ENode,
        child_costs: tuple[float, ...],
        child_depths: tuple[int, ...] = (),
    ) -> float:
        """Return total cost for selecting ``node`` given optimal child costs/depths."""
        ...


@dataclass(frozen=True)
class AstSizeCost:
    """Minimize total AST node count (every node costs 1)."""

    def node_cost(
        self,
        node: ENode,
        child_costs: tuple[float, ...],
        child_depths: tuple[int, ...] = (),
    ) -> float:
        return 1.0 + sum(child_costs)


@dataclass(frozen=True)
class OpCostModel:
    """Weighted operation cost model (e.g. penalizing multiplies / favoring FMA & Horner)."""

    mul_cost: float = 4.0
    add_cost: float = 1.0
    sub_cost: float = 1.0
    div_cost: float = 10.0
    floordiv_cost: float = 10.0
    mod_cost: float = 10.0
    pow_cost: float = 12.0
    neg_cost: float = 1.0
    fma_cost: float = 4.0
    const_cost: float = 0.5
    var_cost: float = 0.5
    default_cost: float = 2.0
    depth_weight: float = 0.0

    def op_cost(self, op: str) -> float:
        table = {
            "mul": self.mul_cost,
            "add": self.add_cost,
            "sub": self.sub_cost,
            "div": self.div_cost,
            "floordiv": self.floordiv_cost,
            "mod": self.mod_cost,
            "pow": self.pow_cost,
            "neg": self.neg_cost,
            "fma": self.fma_cost,
            "const": self.const_cost,
            "bool": self.const_cost,
            "var": self.var_cost,
        }
        return table.get(op, self.default_cost)

    def node_cost(
        self,
        node: ENode,
        child_costs: tuple[float, ...],
        child_depths: tuple[int, ...] = (),
    ) -> float:
        base = self.op_cost(node.op) + sum(child_costs)
        if self.depth_weight:
            depth = 0 if not child_depths else 1 + max(child_depths)
            base += self.depth_weight * depth
        return base


# }}}


# {{{ Internal proof forest edge & witness tree types


@dataclass(frozen=True, slots=True)
class _ProofEdge:
    """Directed justification edge stored in the proof forest."""

    kind: Literal["rewrite", "congruence"]
    timestamp: int
    rule_name: str = "congruence"
    lemma_ref: str = "congruence"
    direction: Literal["forward", "backward"] = "forward"
    subst: tuple[tuple[str, int], ...] = ()

    def flipped(self) -> _ProofEdge:
        if self.kind == "congruence":
            return self
        new_dir: Literal["forward", "backward"] = (
            "backward" if self.direction == "forward" else "forward"
        )
        return _ProofEdge(
            kind="rewrite",
            timestamp=self.timestamp,
            rule_name=self.rule_name,
            lemma_ref=self.lemma_ref,
            direction=new_dir,
            subst=self.subst,
        )


@dataclass(frozen=True, slots=True)
class _WitnessTree:
    """Read-only alignment tree mapping a concrete :class:`Expr` to a witness ``tid``."""

    expr: Expr
    witness_tid: int
    children: tuple[_WitnessTree, ...]


# }}}


# {{{ Flat hash-consed Proof-Carrying E-Graph


class EGraph:
    """Hash-consed flat-arena E-graph with congruence closure and proof extraction.

    Each concrete node added to the E-graph is assigned a dense integer
    identifier (serving as both its concrete term ID and initial :data:`EClassId`).
    A fast path-compressing union-find maintains equivalence classes, while a
    separate acyclic proof forest (merged by size without path compression)
    records the exact rewrite or congruence edge for every merge.
    """

    def __init__(self) -> None:
        # Union-find (with path compression) over dense integer IDs
        self._uf_parent: list[int] = []
        # Concrete immutable raw ENode per tid (children are concrete tids)
        self._term_nodes: list[ENode] = []
        # Current canonical ENode last registered in _hashcons/_eclasses for this tid
        self._current_canon: list[ENode | None] = []
        # Whether this tid is currently the active hashcons representative for its canon node
        self._canon_alive: list[bool] = []

        # Canonical ENode -> active witness tid
        self._hashcons: dict[ENode, int] = {}
        # Root EClassId -> {canonical ENode: witness tid}
        self._eclasses: dict[EClassId, dict[ENode, int]] = {}
        # Root EClassId -> list of parent witness tids referencing this class
        self._parents: dict[EClassId, list[int]] = {}
        # Operator tag -> set of root EClassIds containing a node with that op
        self._op_index: dict[str, set[EClassId]] = defaultdict(set)
        # Worklist of roots needing congruence repair in rebuild()
        self._worklist: list[EClassId] = []

        # Acyclic Proof Forest (NO path compression; union by size via re-rooting)
        self._pf_parent: list[int] = []
        self._pf_edge: list[_ProofEdge | None] = []
        self._pf_size: list[int] = []
        self._pf_clock: int = 0

    # {{{ Introspection

    @property
    def num_classes(self) -> int:
        """Number of distinct equivalence classes."""
        return len(self._eclasses)

    @property
    def class_count(self) -> int:
        """Alias for :attr:`num_classes`."""
        return len(self._eclasses)

    @property
    def num_nodes(self) -> int:
        """Number of distinct canonical E-nodes currently in the hashcons."""
        return len(self._hashcons)

    @property
    def node_count(self) -> int:
        """Alias for :attr:`num_nodes`."""
        return len(self._hashcons)

    def classes(self) -> tuple[EClassId, ...]:
        """All canonical root :data:`EClassId`s."""
        return tuple(self._eclasses.keys())

    def nodes(self, cid: EClassId) -> tuple[ENode, ...]:
        """All canonical :class:`ENode`s in ``find(cid)``."""
        root = self.find(cid)
        return tuple(self._eclasses[root].keys())

    def equivalent(self, a: EClassId | Expr, b: EClassId | Expr) -> bool:
        """Return whether ``a`` and ``b`` belong to the same equivalence class."""
        ta = a if isinstance(a, int) else self._resolve_witness_id(a)
        tb = b if isinstance(b, int) else self._resolve_witness_id(b)
        if ta is None or tb is None:
            return False
        return self.find(ta) == self.find(tb)

    def get_const(self, cid: EClassId) -> Any | None:
        """Return a constant value stored in class ``cid``, or ``None``."""
        root = self.find(cid)
        for node in self._eclasses[root]:
            if node.op == "const":
                return node.value
        return None

    def is_const(self, cid: EClassId) -> bool:
        """Whether class ``cid`` contains a ``const`` node."""
        return self.get_const(cid) is not None

    def is_nonzero_const(self, cid: EClassId) -> bool:
        """Whether class ``cid`` contains a non-zero constant."""
        val = self.get_const(cid)
        return val is not None and val != 0

    def expr_of(self, tid: EClassId) -> Expr:
        """Reconstruct the exact concrete :class:`Expr` of term ID ``tid``."""
        raw = self._term_nodes[tid]
        return Expr(raw.op, tuple(self.expr_of(c) for c in raw.children), raw.value)

    # }}}

    # {{{ Union-Find & Proof Forest primitives

    def find(self, cid: EClassId) -> EClassId:
        """Find the canonical root :data:`EClassId` with path compression."""
        root = cid
        while self._uf_parent[root] != root:
            root = self._uf_parent[root]
        cur = cid
        while self._uf_parent[cur] != root:
            nxt = self._uf_parent[cur]
            self._uf_parent[cur] = root
            cur = nxt
        return root

    def _pf_root(self, tid: int) -> int:
        cur = tid
        while self._pf_parent[cur] != cur:
            cur = self._pf_parent[cur]
        return cur

    def _pf_reroot(self, tid: int) -> None:
        """Make ``tid`` the root of its proof-forest tree without altering undirected edges."""
        chain: list[int] = []
        cur = tid
        while self._pf_parent[cur] != cur:
            chain.append(cur)
            cur = self._pf_parent[cur]
        chain.append(cur)  # old root
        if len(chain) <= 1:
            return
        old_root = chain[-1]
        total_size = self._pf_size[old_root]
        for idx in range(len(chain) - 1, 0, -1):
            parent_node = chain[idx]
            child_node = chain[idx - 1]
            edge = self._pf_edge[child_node]
            assert edge is not None
            self._pf_parent[parent_node] = child_node
            self._pf_edge[parent_node] = edge.flipped()
        self._pf_parent[tid] = tid
        self._pf_edge[tid] = None
        self._pf_size[tid] = total_size

    def _pf_link(self, u: int, v: int, edge: _ProofEdge) -> bool:
        """Link ``u`` and ``v`` in the proof forest if not already connected.

        ``edge`` is oriented from ``u`` to ``v``.
        """
        ru = self._pf_root(u)
        rv = self._pf_root(v)
        if ru == rv:
            return False
        # Re-root the smaller tree so total re-rooting work is O(N log N).
        if self._pf_size[ru] <= self._pf_size[rv]:
            self._pf_reroot(u)
            self._pf_parent[u] = v
            self._pf_edge[u] = edge
            self._pf_size[rv] += self._pf_size[u]
        else:
            self._pf_reroot(v)
            self._pf_parent[v] = u
            self._pf_edge[v] = edge.flipped()
            self._pf_size[ru] += self._pf_size[v]
        return True

    def _pf_path(self, start: int, end: int) -> list[tuple[int, int, _ProofEdge]]:
        """Return the unique directed edge sequence ``(u, v, edge)`` from ``start`` to ``end``."""
        if start == end:
            return []
        ancestors: dict[int, int] = {}
        up_start: list[int] = []
        cur = start
        while True:
            ancestors[cur] = len(up_start)
            up_start.append(cur)
            if self._pf_parent[cur] == cur:
                break
            cur = self._pf_parent[cur]

        up_end: list[int] = []
        cur = end
        while cur not in ancestors:
            up_end.append(cur)
            if self._pf_parent[cur] == cur:
                raise NotEquivalentError(
                    f"term IDs {start} and {end} are not connected in the proof forest"
                )
            cur = self._pf_parent[cur]
        lca = cur
        lca_idx = ancestors[lca]

        edges: list[tuple[int, int, _ProofEdge]] = []
        # Walk start -> lca (following parent pointers directly)
        for node in up_start[:lca_idx]:
            p = self._pf_parent[node]
            edge = self._pf_edge[node]
            assert edge is not None
            edges.append((node, p, edge))
        # Walk lca -> end (reversing edges from end -> lca)
        for node in reversed(up_end):
            p = self._pf_parent[node]
            edge = self._pf_edge[node]
            assert edge is not None
            edges.append((p, node, edge.flipped()))
        return edges

    # }}}

    # {{{ Adding nodes, expressions, and lanky terms

    def _alloc_tid(self, raw: ENode) -> int:
        tid = len(self._uf_parent)
        self._uf_parent.append(tid)
        self._term_nodes.append(raw)
        self._current_canon.append(None)
        self._canon_alive.append(False)
        self._pf_parent.append(tid)
        self._pf_edge.append(None)
        self._pf_size.append(1)
        return tid

    def _add_raw(self, op: str, raw_children: tuple[int, ...], value: Any = None) -> int:
        """Intern concrete node ``(op, raw_children, value)`` and return its concrete ``tid``."""
        raw = ENode(op, raw_children, value)
        canon_children = tuple(self.find(c) for c in raw_children)
        canon = ENode(op, canon_children, value)
        existing_tid = self._hashcons.get(canon)
        if existing_tid is not None:
            # Exact same concrete children -> zero allocation!
            if self._term_nodes[existing_tid].children == raw_children:
                return existing_tid
            # Different concrete children that are already equivalent ->
            # allocate a concrete tid and attach via a congruence proof edge.
            tid = self._alloc_tid(raw)
            existing_root = self.find(existing_tid)
            self._uf_parent[tid] = existing_root
            self._pf_clock += 1
            self._pf_link(
                tid,
                existing_tid,
                _ProofEdge(kind="congruence", timestamp=self._pf_clock),
            )
            return tid

        tid = self._alloc_tid(raw)
        self._current_canon[tid] = canon
        self._canon_alive[tid] = True
        self._hashcons[canon] = tid
        self._eclasses[tid] = {canon: tid}
        self._parents[tid] = []
        self._op_index[op].add(tid)
        for child_root in set(canon_children):
            self._parents[child_root].append(tid)
        return tid

    def add(self, node: ENode) -> EClassId:
        """Add an :class:`ENode` to the E-graph and return its :data:`EClassId`."""
        return self._add_raw(node.op, node.children, node.value)

    def add_expr(self, expr: Expr) -> EClassId:
        """Recursively add a pure-Python :class:`Expr` and return its concrete :data:`EClassId`."""
        child_tids = tuple(self.add_expr(c) for c in expr.children)
        return self._add_raw(expr.op, child_tids, expr.value)

    def add_term(self, term: Any) -> EClassId:
        """Convert a :mod:`lanky.terms` expression into the E-graph and return its ID."""
        return self.add_expr(from_term(term))

    # }}}

    # {{{ Union & congruence closure rebuild()

    def _merge_uf(self, r1: EClassId, r2: EClassId) -> EClassId:
        """Merge canonical roots ``r1`` and ``r2`` in union-find/eclasses/parents."""
        if r1 == r2:
            return r1
        # Keep the class with more nodes as the surviving root
        if len(self._eclasses[r1]) < len(self._eclasses[r2]):
            r1, r2 = r2, r1
        self._uf_parent[r2] = r1

        moved_nodes = self._eclasses.pop(r2)
        target_nodes = self._eclasses[r1]
        for canon, witness_tid in moved_nodes.items():
            self._op_index[canon.op].discard(r2)
            self._op_index[canon.op].add(r1)
            if canon not in target_nodes:
                target_nodes[canon] = witness_tid
            else:
                # Duplicate canonical node after merge; keep active hashcons owner
                active = self._hashcons.get(canon)
                if active is not None:
                    target_nodes[canon] = active

        moved_parents = self._parents.pop(r2, [])
        if moved_parents:
            self._parents[r1].extend(moved_parents)
        self._worklist.append(r1)
        return r1

    def _union_tids(self, u: int, v: int, edge: _ProofEdge) -> EClassId:
        ru = self.find(u)
        rv = self.find(v)
        if ru == rv:
            return ru
        self._pf_link(u, v, edge)
        return self._merge_uf(ru, rv)

    def union(
        self,
        a: EClassId,
        b: EClassId,
        *,
        rule_name: str = "external",
        lemma_ref: str = "external.axiom",
        direction: Literal["forward", "backward"] = "forward",
        subst: Mapping[str, EClassId] | None = None,
    ) -> EClassId:
        """Merge classes ``a`` and ``b`` with an explicit proof justification."""
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return ra
        self._pf_clock += 1
        edge = _ProofEdge(
            kind="rewrite",
            timestamp=self._pf_clock,
            rule_name=rule_name,
            lemma_ref=lemma_ref,
            direction=direction,
            subst=tuple(sorted(subst.items())) if subst else (),
        )
        return self._union_tids(a, b, edge)

    def rebuild(self) -> int:
        """Restore hashcons & congruence-closure invariants via worklist repair.

        Returns the number of congruence merges performed.
        """
        congruence_merges = 0
        while self._worklist:
            todo = list(dict.fromkeys(self.find(cid) for cid in self._worklist))
            self._worklist.clear()
            for cid in todo:
                congruence_merges += self._repair(cid)
        return congruence_merges

    def _repair(self, cid: EClassId) -> int:
        root = self.find(cid)
        parent_tids = self._parents.get(root, [])
        self._parents[root] = []

        congruence_merges = 0
        # 1. Re-canonicalize every live parent node in hashcons & eclasses
        surviving: list[int] = []
        for tid in parent_tids:
            if not self._canon_alive[tid]:
                continue
            prev_canon = self._current_canon[tid]
            raw = self._term_nodes[tid]
            new_canon = ENode(raw.op, tuple(self.find(c) for c in raw.children), raw.value)
            owner = self.find(tid)

            if prev_canon is not None and prev_canon != new_canon:
                if self._hashcons.get(prev_canon) == tid:
                    del self._hashcons[prev_canon]
                owner_nodes = self._eclasses.get(owner)
                if owner_nodes is not None and owner_nodes.get(prev_canon) == tid:
                    del owner_nodes[prev_canon]
                    if not any(n.op == prev_canon.op for n in owner_nodes):
                        self._op_index[prev_canon.op].discard(owner)
                self._current_canon[tid] = new_canon

            existing_tid = self._hashcons.get(new_canon)
            if existing_tid is not None and existing_tid != tid:
                self._canon_alive[tid] = False
                if self.find(tid) != self.find(existing_tid):
                    self._pf_clock += 1
                    self._union_tids(
                        tid,
                        existing_tid,
                        _ProofEdge(kind="congruence", timestamp=self._pf_clock),
                    )
                    congruence_merges += 1
            else:
                self._hashcons[new_canon] = tid
                owner = self.find(tid)
                self._eclasses[owner][new_canon] = tid
                self._op_index[new_canon.op].add(owner)
                surviving.append(tid)

        # 2. Deduplicate surviving parents for the (possibly updated) root
        final_root = self.find(root)
        seen_parents: dict[ENode, int] = {}
        for tid in self._parents[final_root]:
            if self._canon_alive[tid]:
                canon = self._current_canon[tid]
                if canon is not None:
                    seen_parents[canon] = tid
        for tid in surviving:
            if not self._canon_alive[tid]:
                continue
            canon = self._current_canon[tid]
            assert canon is not None
            if canon in seen_parents and seen_parents[canon] != tid:
                other_tid = seen_parents[canon]
                if self.find(tid) != self.find(other_tid):
                    self._pf_clock += 1
                    self._union_tids(
                        tid,
                        other_tid,
                        _ProofEdge(kind="congruence", timestamp=self._pf_clock),
                    )
                    congruence_merges += 1
            else:
                seen_parents[canon] = tid
        self._parents[final_root] = list(seen_parents.values())
        return congruence_merges

    # }}}

    # {{{ E-matching & bounded equality saturation

    def _ematch_compiled(
        self,
        pat: Pattern,
        cid: EClassId,
        subst: dict[str, EClassId],
        out: list[dict[str, EClassId]],
        class_op_nodes: Mapping[EClassId, Mapping[tuple[str, int], list[ENode]]],
    ) -> None:
        """Backtracking e-matcher over a read-phase canonical snapshot (zero generator overhead)."""
        if isinstance(pat, PatVar):
            name = pat.name
            bound = subst.get(name)
            if bound is None:
                subst[name] = cid
                out.append(dict(subst))
                del subst[name]
            elif bound == cid:
                out.append(dict(subst))
            return

        pat_children = pat.children
        pat_arity = len(pat_children)
        nodes = class_op_nodes.get(cid, {}).get((pat.op, pat_arity))
        if not nodes:
            return

        pat_val = pat.value

        for node in nodes:
            if node.value != pat_val:
                continue
            if pat_arity == 0:
                out.append(dict(subst))
            elif pat_arity == 1:
                self._ematch_compiled(pat_children[0], node.children[0], subst, out, class_op_nodes)
            elif pat_arity == 2:
                self._ematch_pair(
                    pat_children[0],
                    pat_children[1],
                    node.children[0],
                    node.children[1],
                    subst,
                    out,
                    class_op_nodes,
                )
            else:
                self._ematch_tuple(pat_children, node.children, 0, subst, out, class_op_nodes)

    def _ematch_pair(
        self,
        p0: Pattern,
        p1: Pattern,
        c0: EClassId,
        c1: EClassId,
        subst: dict[str, EClassId],
        out: list[dict[str, EClassId]],
        class_op_nodes: Mapping[EClassId, Mapping[tuple[str, int], list[ENode]]],
    ) -> None:
        """Fast path for binary operators (the common case in algebraic rules)."""
        if isinstance(p0, PatVar):
            n0 = p0.name
            b0 = subst.get(n0)
            if b0 is None:
                subst[n0] = c0
                self._ematch_compiled(p1, c1, subst, out, class_op_nodes)
                del subst[n0]
            elif b0 == c0:
                self._ematch_compiled(p1, c1, subst, out, class_op_nodes)
            return
        mid: list[dict[str, EClassId]] = []
        self._ematch_compiled(p0, c0, subst, mid, class_op_nodes)
        for m in mid:
            self._ematch_compiled(p1, c1, m, out, class_op_nodes)

    def _ematch_tuple(
        self,
        pats: tuple[Pattern, ...],
        cids: tuple[EClassId, ...],
        idx: int,
        subst: dict[str, EClassId],
        out: list[dict[str, EClassId]],
        class_op_nodes: Mapping[EClassId, Mapping[tuple[str, int], list[ENode]]],
    ) -> None:
        if idx == len(pats):
            out.append(dict(subst))
            return
        p = pats[idx]
        c = cids[idx]
        if isinstance(p, PatVar):
            name = p.name
            bound = subst.get(name)
            if bound is None:
                subst[name] = c
                self._ematch_tuple(pats, cids, idx + 1, subst, out, class_op_nodes)
                del subst[name]
            elif bound == c:
                self._ematch_tuple(pats, cids, idx + 1, subst, out, class_op_nodes)
            return
        mid: list[dict[str, EClassId]] = []
        self._ematch_compiled(p, c, subst, mid, class_op_nodes)
        for m in mid:
            self._ematch_tuple(pats, cids, idx + 1, m, out, class_op_nodes)

    def _lookup_pattern_canonical(
        self, pat: Pattern, subst: Mapping[str, EClassId]
    ) -> int | None:
        """Fast read-phase lookup assuming ``subst`` values are canonical roots."""
        if isinstance(pat, PatVar):
            return subst[pat.name]
        child_roots: list[EClassId] = []
        for child in pat.children:
            found = self._lookup_pattern_canonical(child, subst)
            if found is None:
                return None
            child_roots.append(self.find(found))
        canon = ENode(pat.op, tuple(child_roots), pat.value)
        return self._hashcons.get(canon)

    def _lookup_pattern(self, pat: Pattern, subst: Mapping[str, EClassId]) -> int | None:
        """Read-only lookup: return witness tid if ``pat(subst)`` already exists in hashcons."""
        if isinstance(pat, PatVar):
            return subst[pat.name]
        child_roots: list[EClassId] = []
        for child in pat.children:
            found = self._lookup_pattern(child, subst)
            if found is None:
                return None
            child_roots.append(self.find(found))
        canon = ENode(pat.op, tuple(child_roots), pat.value)
        return self._hashcons.get(canon)

    def _instantiate_pattern(self, pat: Pattern, subst: Mapping[str, EClassId]) -> int:
        if isinstance(pat, PatVar):
            return subst[pat.name]
        child_tids = tuple(self._instantiate_pattern(c, subst) for c in pat.children)
        return self._add_raw(pat.op, child_tids, pat.value)

    def _fold_constants_pass(self, max_nodes: int) -> int:
        """Proof-carrying exact constant folding for ``int``/``Fraction`` arithmetic."""
        merges = 0
        pending: list[tuple[int, Any]] = []
        for root in tuple(self._eclasses):
            if self.get_const(root) is not None:
                continue
            for node, witness_tid in tuple(self._eclasses[root].items()):
                if node.op not in ("add", "sub", "mul", "neg", "pow", "fma"):
                    continue
                vals = [self.get_const(c) for c in node.children]
                if any(v is None or isinstance(v, (bool, float, complex)) for v in vals):
                    continue
                folded = _eval_exact_const(node.op, vals)
                if folded is not None:
                    pending.append((witness_tid, folded))
                    break
        for witness_tid, folded in pending:
            if self.num_nodes >= max_nodes:
                break
            # Build exact const-child witness so the proof edge connects const op -> const
            raw = self._term_nodes[witness_tid]
            const_child_tids = tuple(
                self._add_raw("const", (), self.get_const(c)) for c in raw.children
            )
            exact_lhs_tid = self._add_raw(raw.op, const_child_tids, raw.value)
            const_rhs_tid = self._add_raw("const", (), folded)
            if self.find(exact_lhs_tid) != self.find(const_rhs_tid):
                self._pf_clock += 1
                self._union_tids(
                    exact_lhs_tid,
                    const_rhs_tid,
                    _ProofEdge(
                        kind="rewrite",
                        timestamp=self._pf_clock,
                        rule_name="const_fold",
                        lemma_ref="arith.const_eval",
                        direction="forward",
                    ),
                )
                merges += 1
        return merges

    def saturate(
        self,
        rules: Sequence[RewriteRule],
        *,
        max_iters: int = 30,
        max_nodes: int = 10_000,
        fold_constants: bool = True,
        stop_when: Callable[[EGraph], bool] | None = None,
    ) -> SaturationStats:
        """Run bounded equality saturation until fixpoint, goal predicate, or budget."""
        t0 = time.perf_counter()
        self.rebuild()

        if stop_when is not None and stop_when(self):
            return SaturationStats(
                iterations=0,
                applied_rewrites=0,
                congruence_merges=0,
                num_classes=self.num_classes,
                num_nodes=self.num_nodes,
                saturated=False,
                stop_reason="goal_reached",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # Expand bidirectional rules into directed (lhs, rhs, rule, direction) pairs
        directed: list[tuple[Pattern, Pattern, RewriteRule, Literal["forward", "backward"]]] = []
        for rule in rules:
            directed.append((rule.lhs, rule.rhs, rule, "forward"))
            if rule.bidirectional:
                directed.append((rule.rhs, rule.lhs, rule, "backward"))

        total_applied = 0
        total_cong = 0
        iterations = 0
        stop_reason: Literal["saturated", "iter_limit", "node_limit", "goal_reached"] = (
            "iter_limit"
        )

        for _ in range(max_iters):
            iterations += 1
            if self.num_nodes >= max_nodes:
                stop_reason = "node_limit"
                break

            # Build per-iteration canonical (op, arity) index for fast e-matching
            class_op_nodes: dict[EClassId, dict[tuple[str, int], list[ENode]]] = {}
            op_arity_classes: dict[tuple[str, int], list[EClassId]] = defaultdict(list)
            for root, node_map in self._eclasses.items():
                buckets: dict[tuple[str, int], list[ENode]] = defaultdict(list)
                for node in node_map:
                    buckets[(node.op, len(node.children))].append(node)
                class_op_nodes[root] = buckets
                for key in buckets:
                    op_arity_classes[key].append(root)
            all_roots = tuple(self._eclasses.keys())

            # Read phase: collect matches against the current E-graph snapshot
            matches: list[
                tuple[
                    EClassId,
                    Pattern,
                    Pattern,
                    RewriteRule,
                    Literal["forward", "backward"],
                    dict[str, EClassId],
                ]
            ] = []

            for lhs, rhs, rule, direction in directed:
                if isinstance(lhs, PatNode):
                    candidate_classes = op_arity_classes.get((lhs.op, len(lhs.children)), ())
                else:
                    candidate_classes = all_roots
                for cid in candidate_classes:
                    found_substs: list[dict[str, EClassId]] = []
                    self._ematch_compiled(lhs, cid, {}, found_substs, class_op_nodes)
                    for subst in found_substs:
                        if rule.guard is not None and not rule.guard(self, subst):
                            continue
                        # Skip if rhs is already present in the exact same class
                        existing_rhs = self._lookup_pattern_canonical(rhs, subst)
                        if existing_rhs is not None and self.find(existing_rhs) == cid:
                            continue
                        matches.append((cid, lhs, rhs, rule, direction, subst))

            # Write phase: apply collected matches up to max_nodes
            iter_changes = 0
            hit_node_limit = False
            for cid, lhs, rhs, rule, direction, subst in matches:
                if self.num_nodes >= max_nodes:
                    hit_node_limit = True
                    break
                # Re-check equivalence in case an earlier match in this batch merged them
                existing_rhs = self._lookup_pattern(rhs, subst)
                if existing_rhs is not None and self.find(existing_rhs) == self.find(cid):
                    continue
                lhs_tid = self._instantiate_pattern(lhs, subst)
                rhs_tid = self._instantiate_pattern(rhs, subst)
                if self.find(lhs_tid) != self.find(rhs_tid):
                    self._pf_clock += 1
                    edge = _ProofEdge(
                        kind="rewrite",
                        timestamp=self._pf_clock,
                        rule_name=rule.name,
                        lemma_ref=rule.lemma_ref,
                        direction=direction,
                        subst=tuple(sorted(subst.items())),
                    )
                    self._union_tids(lhs_tid, rhs_tid, edge)
                    total_applied += 1
                    iter_changes += 1

            if fold_constants and not hit_node_limit:
                folded = self._fold_constants_pass(max_nodes)
                total_applied += folded
                iter_changes += folded

            cong = self.rebuild()
            total_cong += cong

            if stop_when is not None and stop_when(self):
                stop_reason = "goal_reached"
                break
            if hit_node_limit or self.num_nodes >= max_nodes:
                stop_reason = "node_limit"
                break
            if iter_changes == 0 and cong == 0:
                stop_reason = "saturated"
                break

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return SaturationStats(
            iterations=iterations,
            applied_rewrites=total_applied,
            congruence_merges=total_cong,
            num_classes=self.num_classes,
            num_nodes=self.num_nodes,
            saturated=(stop_reason == "saturated"),
            stop_reason=stop_reason,
            elapsed_ms=elapsed_ms,
        )

    # }}}

    # {{{ Read-only proof extraction (explain)

    def _resolve_witness_tree(self, expr: Expr) -> _WitnessTree | None:
        child_trees: list[_WitnessTree] = []
        child_roots: list[EClassId] = []
        for child in expr.children:
            sub = self._resolve_witness_tree(child)
            if sub is None:
                return None
            child_trees.append(sub)
            child_roots.append(self.find(sub.witness_tid))
        canon = ENode(expr.op, tuple(child_roots), expr.value)
        witness_tid = self._hashcons.get(canon)
        if witness_tid is None:
            return None
        return _WitnessTree(expr=expr, witness_tid=witness_tid, children=tuple(child_trees))

    def _resolve_witness_id(self, expr: Expr) -> int | None:
        tree = self._resolve_witness_tree(expr)
        return None if tree is None else tree.witness_tid

    def _to_witness_tree(self, item: EClassId | Expr | Any) -> _WitnessTree:
        if isinstance(item, int) and not isinstance(item, bool):
            if item < 0 or item >= len(self._term_nodes):
                raise IndexError(f"unknown EClassId {item}")
            return self._witness_tree_of_tid(item)
        expr = item if isinstance(item, Expr) else from_term(item)
        tree = self._resolve_witness_tree(expr)
        if tree is None:
            raise NotEquivalentError(
                f"expression {render_expr(expr)!r} is not represented in this E-graph"
            )
        return tree

    def _witness_tree_of_tid(self, tid: int) -> _WitnessTree:
        raw = self._term_nodes[tid]
        children = tuple(self._witness_tree_of_tid(c) for c in raw.children)
        expr = Expr(raw.op, tuple(c.expr for c in children), raw.value)
        return _WitnessTree(expr=expr, witness_tid=tid, children=children)

    def _emit_tid_path(
        self,
        start_tid: int,
        end_tid: int,
        prefix: tuple[int, ...],
        cur_expr: Expr,
        steps: list[ProofStep],
    ) -> Expr:
        if start_tid == end_tid:
            return cur_expr
        for u, v, edge in self._pf_path(start_tid, end_tid):
            if edge.kind == "rewrite":
                target_sub = self.expr_of(v)
                next_expr = _replace_at(cur_expr, prefix, target_sub)
                if next_expr != cur_expr:
                    subst_map = MappingProxyType(
                        {name: self.expr_of(tid) for name, tid in edge.subst}
                    )
                    steps.append(
                        ProofStep(
                            before=cur_expr,
                            after=next_expr,
                            rule_name=edge.rule_name,
                            lemma_ref=edge.lemma_ref,
                            direction=edge.direction,
                            path=prefix,
                            substitution=subst_map,
                        )
                    )
                    cur_expr = next_expr
            else:
                raw_u = self._term_nodes[u]
                raw_v = self._term_nodes[v]
                for idx, (cu, cv) in enumerate(zip(raw_u.children, raw_v.children, strict=True)):
                    if cu != cv:
                        cur_expr = self._emit_tid_path(cu, cv, (*prefix, idx), cur_expr, steps)
        return cur_expr

    def _align_tree_to_witness(
        self,
        tree: _WitnessTree,
        prefix: tuple[int, ...],
        cur_expr: Expr,
        steps: list[ProofStep],
    ) -> Expr:
        """Transform ``tree.expr`` at ``prefix`` into ``expr_of(tree.witness_tid)``."""
        raw_w = self._term_nodes[tree.witness_tid]
        for idx, (child_tree, w_child_tid) in enumerate(
            zip(tree.children, raw_w.children, strict=True)
        ):
            child_prefix = (*prefix, idx)
            cur_expr = self._align_tree_to_witness(child_tree, child_prefix, cur_expr, steps)
            cur_expr = self._emit_tid_path(
                child_tree.witness_tid, w_child_tid, child_prefix, cur_expr, steps
            )
        return cur_expr

    def _align_witness_to_tree(
        self,
        tree: _WitnessTree,
        prefix: tuple[int, ...],
        cur_expr: Expr,
        steps: list[ProofStep],
    ) -> Expr:
        """Transform ``expr_of(tree.witness_tid)`` at ``prefix`` into ``tree.expr``."""
        raw_w = self._term_nodes[tree.witness_tid]
        for idx, (child_tree, w_child_tid) in enumerate(
            zip(tree.children, raw_w.children, strict=True)
        ):
            child_prefix = (*prefix, idx)
            cur_expr = self._emit_tid_path(
                w_child_tid, child_tree.witness_tid, child_prefix, cur_expr, steps
            )
            cur_expr = self._align_witness_to_tree(child_tree, child_prefix, cur_expr, steps)
        return cur_expr

    def explain(
        self, e1: EClassId | Expr | Any, e2: EClassId | Expr | Any
    ) -> EquivalenceProof:
        """Extract a minimal, replayable step-by-step :class:`EquivalenceProof` for ``e1 == e2``."""
        tree1 = self._to_witness_tree(e1)
        tree2 = self._to_witness_tree(e2)
        if self.find(tree1.witness_tid) != self.find(tree2.witness_tid):
            raise NotEquivalentError(
                f"{render_expr(tree1.expr)!r} and {render_expr(tree2.expr)!r} "
                "are in different E-classes"
            )
        if tree1.expr == tree2.expr:
            return EquivalenceProof(
                source=tree1.expr,
                target=tree2.expr,
                steps=(),
                lemmas_used=frozenset(),
            )

        raw_steps: list[ProofStep] = []
        cur = tree1.expr
        cur = self._align_tree_to_witness(tree1, (), cur, raw_steps)
        cur = self._emit_tid_path(tree1.witness_tid, tree2.witness_tid, (), cur, raw_steps)
        cur = self._align_witness_to_tree(tree2, (), cur, raw_steps)
        assert cur == tree2.expr

        pruned = _prune_proof_steps(tree1.expr, raw_steps)
        lemmas = frozenset(step.lemma_ref for step in pruned)
        return EquivalenceProof(
            source=tree1.expr,
            target=tree2.expr,
            steps=pruned,
            lemmas_used=lemmas,
        )

    # }}}

    # {{{ Cost-model extraction

    def _compute_best_nodes(
        self, cost_model: CostModel
    ) -> tuple[dict[EClassId, float], dict[EClassId, int], dict[EClassId, tuple[ENode, int]]]:
        best_cost: dict[EClassId, float] = {}
        best_depth: dict[EClassId, int] = {}
        best_node: dict[EClassId, tuple[ENode, int]] = {}

        max_rounds = len(self._eclasses) + 2
        for _ in range(max_rounds):
            changed = False
            for root, nodes in self._eclasses.items():
                for node, witness_tid in nodes.items():
                    if any(c not in best_cost for c in node.children):
                        continue
                    child_costs = tuple(best_cost[c] for c in node.children)
                    child_depths = tuple(best_depth[c] for c in node.children)
                    cand_cost = float(cost_model.node_cost(node, child_costs, child_depths))
                    cand_depth = 0 if not child_depths else 1 + max(child_depths)

                    prev_cost = best_cost.get(root, math.inf)
                    prev_depth = best_depth.get(root, 1 << 30)
                    # Strict cost decrease, or tie-break by smaller depth for determinism
                    if cand_cost < prev_cost - 1e-12 or (
                        abs(cand_cost - prev_cost) <= 1e-12 and cand_depth < prev_depth
                    ):
                        best_cost[root] = cand_cost
                        best_depth[root] = cand_depth
                        best_node[root] = (node, witness_tid)
                        changed = True
            if not changed:
                break
        return best_cost, best_depth, best_node

    def _build_extracted_tree(
        self,
        root: EClassId,
        best_node: Mapping[EClassId, tuple[ENode, int]],
        visiting: set[EClassId],
    ) -> _WitnessTree:
        cid = self.find(root)
        if cid in visiting:
            raise RuntimeError(f"cycle detected while extracting E-class {cid}")
        visiting.add(cid)
        try:
            node, witness_tid = best_node[cid]
            child_trees = tuple(
                self._build_extracted_tree(c, best_node, visiting) for c in node.children
            )
            expr = Expr(node.op, tuple(c.expr for c in child_trees), node.value)
            return _WitnessTree(expr=expr, witness_tid=witness_tid, children=child_trees)
        finally:
            visiting.remove(cid)

    def extract(
        self,
        root_id: EClassId,
        cost_model: CostModel | None = None,
    ) -> tuple[Expr, float, EquivalenceProof]:
        """Extract the minimum-cost :class:`Expr` in ``root_id`` along with its proof."""
        self.rebuild()
        model: CostModel = AstSizeCost() if cost_model is None else cost_model
        best_cost, _, best_node = self._compute_best_nodes(model)
        root = self.find(root_id)
        if root not in best_node:
            raise ValueError(f"E-class {root_id} has no extractable finite-cost expression")
        extracted_tree = self._build_extracted_tree(root, best_node, set())
        source_tree = self._witness_tree_of_tid(root_id)

        raw_steps: list[ProofStep] = []
        cur = source_tree.expr
        cur = self._emit_tid_path(
            source_tree.witness_tid, extracted_tree.witness_tid, (), cur, raw_steps
        )
        cur = self._align_witness_to_tree(extracted_tree, (), cur, raw_steps)
        assert cur == extracted_tree.expr

        pruned = _prune_proof_steps(source_tree.expr, raw_steps)
        proof = EquivalenceProof(
            source=source_tree.expr,
            target=extracted_tree.expr,
            steps=pruned,
            lemmas_used=frozenset(step.lemma_ref for step in pruned),
        )
        return extracted_tree.expr, best_cost[root], proof

    def extract_term_with_proof(
        self,
        root_id: EClassId,
        cost_model: CostModel | None = None,
    ) -> tuple[Any, float, EquivalenceProof]:
        """Extract the optimal expression as a :mod:`lanky.terms` node, cost, and proof."""
        expr, cost, proof = self.extract(root_id, cost_model)
        return to_term(expr), cost, proof

    def extract_term(
        self,
        root_id: EClassId,
        cost_model: CostModel | None = None,
    ) -> Any:
        """Extract the optimal expression in ``root_id`` as a :mod:`lanky.terms` node."""
        expr, _, _ = self.extract(root_id, cost_model)
        return to_term(expr)

    # }}}

    # {{{ Invariant self-check (for testing & debugging)

    def check_invariants(self) -> None:
        """Assert union-find, hashcons, op-index, and proof-forest invariants."""
        for root, nodes in self._eclasses.items():
            assert self.find(root) == root, f"non-root key {root} in _eclasses"
            for canon, witness_tid in nodes.items():
                assert all(self.find(c) == c for c in canon.children), (
                    f"non-canonical child in {canon}"
                )
                assert self._hashcons.get(canon) == witness_tid, (
                    f"hashcons mismatch for {canon}"
                )
                assert self.find(witness_tid) == root, (
                    f"witness {witness_tid} not in root {root}"
                )
                assert root in self._op_index[canon.op], (
                    f"root {root} missing from _op_index[{canon.op!r}]"
                )
        total_eclass_nodes = sum(len(nodes) for nodes in self._eclasses.values())
        assert total_eclass_nodes == len(self._hashcons), (
            f"eclass node count {total_eclass_nodes} != hashcons size {len(self._hashcons)}"
        )
        # Proof-forest components must partition tids identically to union-find
        uf_to_pf: dict[int, int] = {}
        pf_to_uf: dict[int, int] = {}
        for tid in range(len(self._uf_parent)):
            uf_r = self.find(tid)
            pf_r = self._pf_root(tid)
            if uf_r in uf_to_pf:
                assert uf_to_pf[uf_r] == pf_r, f"UF class {uf_r} split across PF trees"
            else:
                uf_to_pf[uf_r] = pf_r
            if pf_r in pf_to_uf:
                assert pf_to_uf[pf_r] == uf_r, f"PF tree {pf_r} merges distinct UF classes"
            else:
                pf_to_uf[pf_r] = uf_r

    # }}}


# }}}


# {{{ Proof pruning, replay, and exact arithmetic helpers


def _prune_proof_steps(source: Expr, raw_steps: list[ProofStep]) -> tuple[ProofStep, ...]:
    """Remove no-ops and any cyclic detours ``A -> ... -> A`` from a proof trace."""
    seen: dict[Expr, int] = {source: 0}
    out: list[ProofStep] = []
    for step in raw_steps:
        if step.before == step.after:
            continue
        if step.after in seen:
            keep = seen[step.after]
            for dropped in out[keep:]:
                seen.pop(dropped.after, None)
            del out[keep:]
            continue
        out.append(step)
        seen[step.after] = len(out)
    return tuple(out)


def _eval_exact_const(op: str, vals: list[Any]) -> Any | None:
    """Evaluate exact ``int``/``Fraction`` arithmetic without floating-point rounding."""
    if not all(
        (isinstance(v, int) or _is_fraction(v)) and not isinstance(v, bool) for v in vals
    ):
        return None
    if op == "add" and len(vals) == 2:
        return _normalize_const(vals[0] + vals[1])
    if op == "sub" and len(vals) == 2:
        return _normalize_const(vals[0] - vals[1])
    if op == "mul" and len(vals) == 2:
        return _normalize_const(vals[0] * vals[1])
    if op == "neg" and len(vals) == 1:
        return _normalize_const(-vals[0])
    if op == "fma" and len(vals) == 3:
        return _normalize_const(vals[0] * vals[1] + vals[2])
    if op == "pow" and len(vals) == 2:
        base, exp = vals
        if isinstance(exp, int) and 0 <= exp <= 16:
            return _normalize_const(base**exp)
    return None


def replay_proof(
    proof: EquivalenceProof,
    rules: Iterable[RewriteRule] | None = None,
) -> bool:
    """Independently replay ``proof`` step-by-step from ``source`` to ``target``.

    If ``rules`` is provided, every rewrite step is additionally checked against
    its named :class:`RewriteRule` (verifying that ``before`` at ``step.path``
    matches the instantiated pattern and ``after`` replaces it with the opposite
    side, or for ``const_fold`` that exact evaluation matches).
    """
    rule_map: dict[str, RewriteRule] | None = (
        {r.name: r for r in rules} if rules is not None else None
    )
    if not proof.steps:
        return proof.source == proof.target

    cur = proof.source
    for step in proof.steps:
        if step.before != cur:
            return False
        if not step.lemma_ref:
            return False
        if rule_map is not None:
            if step.rule_name == "const_fold":
                sub_before = _subterm_at(step.before, step.path)
                sub_after = _subterm_at(step.after, step.path)
                if sub_after.op != "const":
                    return False
                if not all(c.op == "const" for c in sub_before.children):
                    return False
                expected_val = _eval_exact_const(
                    sub_before.op, [c.value for c in sub_before.children]
                )
                if expected_val is None or sub_after != const(expected_val):
                    return False
                if _replace_at(step.before, step.path, sub_after) != step.after:
                    return False
            else:
                rule = rule_map.get(step.rule_name)
                if rule is None or rule.lemma_ref != step.lemma_ref:
                    return False
                src_pat, dst_pat = (
                    (rule.lhs, rule.rhs) if step.direction == "forward" else (rule.rhs, rule.lhs)
                )
                try:
                    expected_src = _instantiate_pattern_expr(src_pat, step.substitution)
                    expected_dst = _instantiate_pattern_expr(dst_pat, step.substitution)
                    if _subterm_at(step.before, step.path) != expected_src:
                        return False
                    if _replace_at(step.before, step.path, expected_dst) != step.after:
                        return False
                except (KeyError, IndexError):
                    return False
        cur = step.after
    return cur == proof.target


# }}}


# {{{ Lazy lanky.terms & PolynomialOracle interop


def from_term(term: Any) -> Expr:
    """Convert a :mod:`lanky.terms` / pymbolic / scalar value into an :class:`Expr`."""
    if isinstance(term, Expr):
        return term
    if isinstance(term, bool):
        return Expr("bool", (), term)
    if isinstance(term, (int, float, complex)) or _is_fraction(term):
        return Expr("const", (), _normalize_const(term))
    import numbers

    if isinstance(term, numbers.Number):
        return Expr("const", (), term)

    import pymbolic.primitives as prim

    from lanky.terms import Abs, Elementary, Extremum, NamedNumber, as_term

    if isinstance(term, NamedNumber):
        term = as_term(term)
        if isinstance(term, (int, float, complex)) or _is_fraction(term):
            return Expr("const", (), _normalize_const(term))

    if isinstance(term, prim.Variable):
        return Expr("var", (), term.name)

    if isinstance(term, prim.Sum):
        if not term.children:
            return const(0)
        acc = from_term(term.children[0])
        for child in term.children[1:]:
            acc = Expr("add", (acc, from_term(child)))
        return acc

    if isinstance(term, prim.Product):
        if not term.children:
            return const(1)
        acc = from_term(term.children[0])
        for child in term.children[1:]:
            acc = Expr("mul", (acc, from_term(child)))
        return acc

    if isinstance(term, prim.Quotient):
        return Expr("div", (from_term(term.numerator), from_term(term.denominator)))

    if isinstance(term, prim.FloorDiv):
        return Expr("floordiv", (from_term(term.numerator), from_term(term.denominator)))

    if isinstance(term, prim.Remainder):
        return Expr("mod", (from_term(term.numerator), from_term(term.denominator)))

    if isinstance(term, prim.Power):
        return Expr("pow", (from_term(term.base), from_term(term.exponent)))

    if isinstance(term, prim.BitwiseXor):
        acc = from_term(term.children[0])
        for child in term.children[1:]:
            acc = Expr("xor", (acc, from_term(child)))
        return acc

    if isinstance(term, prim.LeftShift):
        return Expr("lshift", (from_term(term.shiftee), from_term(term.shift)))

    if isinstance(term, prim.RightShift):
        return Expr("rshift", (from_term(term.shiftee), from_term(term.shift)))

    if isinstance(term, prim.Call):
        fn_name = term.function.name if isinstance(term.function, prim.Variable) else str(
            term.function
        )
        args = tuple(from_term(p) for p in term.parameters)
        if fn_name == "fma" and len(args) == 3:
            return Expr("fma", args)
        return Expr("call", args, fn_name)

    if isinstance(term, prim.Subscript):
        idx = term.index_tuple
        return Expr("subscript", (from_term(term.aggregate), *(from_term(i) for i in idx)))

    if isinstance(term, Abs):
        return Expr("abs", (from_term(term.operand),))

    if isinstance(term, Elementary):
        return Expr("elementary", (from_term(term.argument),), term.function)

    if isinstance(term, Extremum):
        return Expr(term.function, tuple(from_term(c) for c in term.arguments))

    raise TypeError(f"unsupported term type for E-graph conversion: {type(term).__name__}")


def to_term(expr: Expr, *, expand_fma: bool = False) -> Any:
    """Convert an :class:`Expr` back into a :mod:`lanky.terms` AST node."""
    from lanky.terms import (
        Abs,
        Add,
        BitwiseXor,
        Call,
        Elementary,
        Extremum,
        FloorDiv,
        LeftShift,
        Power,
        Product,
        Quotient,
        Remainder,
        RightShift,
        Subscript,
        Var,
    )

    if expr.op in ("const", "bool"):
        return expr.value
    if expr.op == "var":
        return Var(str(expr.value))
    if expr.op == "add":
        a, b = to_term(expr.children[0], expand_fma=expand_fma), to_term(
            expr.children[1], expand_fma=expand_fma
        )
        return Add((a, b))
    if expr.op == "sub":
        a, b = to_term(expr.children[0], expand_fma=expand_fma), to_term(
            expr.children[1], expand_fma=expand_fma
        )
        return Add((a, Product((-1, b))))
    if expr.op == "mul":
        a, b = to_term(expr.children[0], expand_fma=expand_fma), to_term(
            expr.children[1], expand_fma=expand_fma
        )
        return Product((a, b))
    if expr.op == "neg":
        a = to_term(expr.children[0], expand_fma=expand_fma)
        return Product((-1, a))
    if expr.op == "div":
        a, b = to_term(expr.children[0], expand_fma=expand_fma), to_term(
            expr.children[1], expand_fma=expand_fma
        )
        return Quotient(a, b)
    if expr.op == "floordiv":
        a, b = to_term(expr.children[0], expand_fma=expand_fma), to_term(
            expr.children[1], expand_fma=expand_fma
        )
        return FloorDiv(a, b)
    if expr.op == "mod":
        a, b = to_term(expr.children[0], expand_fma=expand_fma), to_term(
            expr.children[1], expand_fma=expand_fma
        )
        return Remainder(a, b)
    if expr.op == "pow":
        a, b = to_term(expr.children[0], expand_fma=expand_fma), to_term(
            expr.children[1], expand_fma=expand_fma
        )
        return Power(a, b)
    if expr.op == "fma":
        a, b, c = (to_term(child, expand_fma=expand_fma) for child in expr.children)
        if expand_fma:
            return Add((Product((a, b)), c))
        return Call(Var("fma"), (a, b, c))
    if expr.op == "xor":
        a, b = to_term(expr.children[0], expand_fma=expand_fma), to_term(
            expr.children[1], expand_fma=expand_fma
        )
        return BitwiseXor((a, b))
    if expr.op == "lshift":
        a, b = to_term(expr.children[0], expand_fma=expand_fma), to_term(
            expr.children[1], expand_fma=expand_fma
        )
        return LeftShift(a, b)
    if expr.op == "rshift":
        a, b = to_term(expr.children[0], expand_fma=expand_fma), to_term(
            expr.children[1], expand_fma=expand_fma
        )
        return RightShift(a, b)
    if expr.op == "call":
        args = tuple(to_term(c, expand_fma=expand_fma) for c in expr.children)
        return Call(Var(str(expr.value)), args)
    if expr.op == "subscript":
        agg = to_term(expr.children[0], expand_fma=expand_fma)
        idx = tuple(to_term(c, expand_fma=expand_fma) for c in expr.children[1:])
        return Subscript(agg, idx[0] if len(idx) == 1 else idx)
    if expr.op == "abs":
        return Abs(to_term(expr.children[0], expand_fma=expand_fma))
    if expr.op == "elementary":
        return Elementary(str(expr.value), to_term(expr.children[0], expand_fma=expand_fma))
    if expr.op in ("min", "max"):
        return Extremum(expr.op, tuple(to_term(c, expand_fma=expand_fma) for c in expr.children))
    raise TypeError(f"unsupported E-graph op {expr.op!r} for lanky.terms conversion")


def verify_proof_with_lanky(
    proof: EquivalenceProof,
    *,
    sort: Any = None,
    check_each_step: bool = True,
    rules: Iterable[RewriteRule] | None = None,
) -> ProofVerificationResult:
    """Verify an :class:`EquivalenceProof` via replay and ``lanky``'s ``PolynomialOracle``.

    Checks structural step-chain replay first, then submits the algebraic
    equivalence (and optionally every intermediate step) to
    :class:`lanky.oracles.polynomials.PolynomialOracle`. Fused multiply-add
    nodes ``fma(a, b, c)`` are lowered via their ring definition ``a * b + c``
    for exact polynomial checking.
    """
    if not replay_proof(proof, rules=rules):
        return ProofVerificationResult(
            verified=False,
            status="replay_failed",
            oracle="replay",
            steps_checked=0,
            lemmas_used=proof.lemmas_used,
            detail="proof step chain failed structural replay",
        )

    from lanky.ledger import Fact, Status
    from lanky.oracles.polynomials import PolynomialOracle
    from lanky.prelude import Real
    from lanky.terms import Comparison, Forall, Var, render

    var_sort = Real if sort is None else sort
    oracle = PolynomialOracle()

    def _check_pair(lhs_expr: Expr, rhs_expr: Expr, label: str) -> tuple[bool, str, str]:
        names = sorted(lhs_expr.free_vars() | rhs_expr.free_vars())
        lhs_t = to_term(lhs_expr, expand_fma=True)
        rhs_t = to_term(rhs_expr, expand_fma=True)
        eq_term = Comparison(lhs_t, "==", rhs_t)
        binders = tuple((Var(name), var_sort) for name in names)
        goal = Forall(binders, eq_term) if binders else eq_term
        fact = Fact(
            id=f"claim:egraph:{label}",
            kind="claim",
            statement=render(goal),
            term=goal,
            owner="egraph",
        )
        if not oracle.can_establish(fact):
            return False, "declined", f"PolynomialOracle declined {label}"
        verdict = oracle.establish(fact)
        if verdict is None:
            return False, "declined", f"PolynomialOracle returned None for {label}"
        if verdict.status is Status.DECIDED:
            return True, "decided", ""
        return (
            False,
            verdict.status.value,
            verdict.provenance.get("declined", f"{label} was {verdict.status.value}"),
        )

    checked = 0
    if check_each_step and proof.steps:
        for idx, step in enumerate(proof.steps):
            ok, status, detail = _check_pair(step.before, step.after, f"step_{idx}")
            if not ok:
                return ProofVerificationResult(
                    verified=False,
                    status=status,
                    oracle=oracle.name,
                    steps_checked=checked,
                    lemmas_used=proof.lemmas_used,
                    detail=detail,
                )
            checked += 1

    ok, status, detail = _check_pair(proof.source, proof.target, "endpoint")
    return ProofVerificationResult(
        verified=ok,
        status=status,
        oracle=oracle.name,
        steps_checked=checked if check_each_step and proof.steps else (1 if ok else 0),
        lemmas_used=proof.lemmas_used,
        detail=detail,
    )


# }}}


# {{{ Built-in verified algebraic rule packs

_a, _b, _c, _x = PatVar("a"), PatVar("b"), PatVar("c"), PatVar("x")

#: Verified commutative-ring rewrite rules (every rule carries a ``lemma_ref``).
RING_RULES: tuple[RewriteRule, ...] = (
    RewriteRule("add_comm", _a + _b, _b + _a, lemma_ref="ring.add_comm"),
    RewriteRule(
        "add_assoc", (_a + _b) + _c, _a + (_b + _c), lemma_ref="ring.add_assoc", bidirectional=True
    ),
    RewriteRule("mul_comm", _a * _b, _b * _a, lemma_ref="ring.mul_comm"),
    RewriteRule(
        "mul_assoc", (_a * _b) * _c, _a * (_b * _c), lemma_ref="ring.mul_assoc", bidirectional=True
    ),
    RewriteRule("add_zero_right", _a + 0, _a, lemma_ref="ring.add_zero"),
    RewriteRule("add_zero_left", 0 + _a, _a, lemma_ref="ring.zero_add"),
    RewriteRule("mul_one_right", _a * 1, _a, lemma_ref="ring.mul_one"),
    RewriteRule("mul_one_left", 1 * _a, _a, lemma_ref="ring.one_mul"),
    RewriteRule("mul_zero_right", _a * 0, _as_pattern(0), lemma_ref="ring.mul_zero"),
    RewriteRule("mul_zero_left", 0 * _a, _as_pattern(0), lemma_ref="ring.zero_mul"),
    RewriteRule("sub_self", _a - _a, _as_pattern(0), lemma_ref="ring.sub_self"),
    RewriteRule("sub_zero", _a - 0, _a, lemma_ref="ring.sub_zero"),
    RewriteRule(
        "sub_def", _a - _b, _a + (-_b), lemma_ref="ring.sub_eq_add_neg", bidirectional=True
    ),
    RewriteRule(
        "neg_neg",
        PatNode("neg", (PatNode("neg", (_a,)),)),
        _a,
        lemma_ref="ring.neg_neg",
    ),
    RewriteRule("add_neg_self", _a + (-_a), _as_pattern(0), lemma_ref="ring.add_neg_cancel"),
    RewriteRule(
        "neg_one_mul", (-1) * _a, -_a, lemma_ref="ring.neg_one_mul", bidirectional=True
    ),
    RewriteRule(
        "neg_mul_left", (-_a) * _b, -(_a * _b), lemma_ref="ring.neg_mul", bidirectional=True
    ),
    RewriteRule(
        "neg_mul_right", _a * (-_b), -(_a * _b), lemma_ref="ring.mul_neg", bidirectional=True
    ),
    RewriteRule(
        "mul_distrib_left",
        _a * (_b + _c),
        _a * _b + _a * _c,
        lemma_ref="ring.mul_distrib_left",
        bidirectional=True,
    ),
    RewriteRule(
        "mul_distrib_right",
        (_a + _b) * _c,
        _a * _c + _b * _c,
        lemma_ref="ring.mul_distrib_right",
        bidirectional=True,
    ),
)

#: Verified Horner polynomial factoring & small-integer power lowering rules.
HORNER_RULES: tuple[RewriteRule, ...] = (
    RewriteRule(
        "horner_factor_right",
        _a * _x + _b * _x,
        (_a + _b) * _x,
        lemma_ref="poly.horner_step",
    ),
    RewriteRule(
        "horner_factor_left",
        _x * _a + _x * _b,
        _x * (_a + _b),
        lemma_ref="poly.horner_step_left",
    ),
    RewriteRule(
        "horner_unit_right",
        _a * _x + _x,
        (_a + 1) * _x,
        lemma_ref="poly.horner_unit_right",
    ),
    RewriteRule(
        "horner_unit_left",
        _x + _a * _x,
        (1 + _a) * _x,
        lemma_ref="poly.horner_unit_left",
    ),
    RewriteRule("pow_zero", _x**0, _as_pattern(1), lemma_ref="poly.pow_zero"),
    RewriteRule("pow_one", _x**1, _x, lemma_ref="poly.pow_one"),
    RewriteRule("pow_two", _x**2, _x * _x, lemma_ref="poly.pow_two"),
    RewriteRule("pow_three", _x**3, (_x * _x) * _x, lemma_ref="poly.pow_three"),
    RewriteRule("pow_four", _x**4, ((_x * _x) * _x) * _x, lemma_ref="poly.pow_four"),
    RewriteRule("horner_add_comm", _a + _b, _b + _a, lemma_ref="ring.add_comm"),
    RewriteRule(
        "horner_add_assoc",
        (_a + _b) + _c,
        _a + (_b + _c),
        lemma_ref="ring.add_assoc",
        bidirectional=True,
    ),
    RewriteRule("horner_mul_comm", _a * _b, _b * _a, lemma_ref="ring.mul_comm"),
    RewriteRule(
        "horner_mul_assoc",
        (_a * _b) * _c,
        _a * (_b * _c),
        lemma_ref="ring.mul_assoc",
        bidirectional=True,
    ),
    RewriteRule("horner_add_zero", _a + 0, _a, lemma_ref="ring.add_zero"),
    RewriteRule("horner_mul_one", _a * 1, _a, lemma_ref="ring.mul_one"),
    RewriteRule("horner_mul_zero", _a * 0, _as_pattern(0), lemma_ref="ring.mul_zero"),
)

#: Verified fused multiply-add (FMA) grouping & expansion rules.
FMA_RULES: tuple[RewriteRule, ...] = (
    RewriteRule(
        "fma_group_left",
        _a * _b + _c,
        PatNode("fma", (_a, _b, _c)),
        lemma_ref="ring.fma_group",
        bidirectional=True,
    ),
    RewriteRule(
        "fma_group_right",
        _c + _a * _b,
        PatNode("fma", (_a, _b, _c)),
        lemma_ref="ring.fma_group_comm",
    ),
)


def _dedup_rules(*packs: Sequence[RewriteRule]) -> tuple[RewriteRule, ...]:
    seen: set[tuple[Pattern, Pattern, bool]] = set()
    out: list[RewriteRule] = []
    for pack in packs:
        for rule in pack:
            key = (rule.lhs, rule.rhs, rule.bidirectional)
            if key not in seen:
                seen.add(key)
                out.append(rule)
    return tuple(out)


def _pattern_has_op(pat: Pattern, ops: frozenset[str]) -> bool:
    if isinstance(pat, PatVar):
        return False
    if pat.op in ops:
        return True
    return any(_pattern_has_op(c, ops) for c in pat.children)


def _pattern_has_negative_const(pat: Pattern) -> bool:
    if isinstance(pat, PatVar):
        return False
    if pat.op == "const" and isinstance(pat.value, (int, float)) and pat.value < 0:
        return True
    return any(_pattern_has_negative_const(c) for c in pat.children)


#: Combined verified ring + Horner rewrite pack used by :func:`simplify_with_proof` and
#: :class:`lanky.oracles.egraph.EGraphOracle`.
DEFAULT_RULES: tuple[RewriteRule, ...] = _dedup_rules(RING_RULES, HORNER_RULES)

#: Commutative-semiring subset of :data:`DEFAULT_RULES` (no subtraction or negation),
#: sound over natural numbers (``Nat``, ``Fin``) as well as rings.
SEMIRING_RULES: tuple[RewriteRule, ...] = tuple(
    rule
    for rule in DEFAULT_RULES
    if not _pattern_has_op(rule.lhs, frozenset({"sub", "neg"}))
    and not _pattern_has_op(rule.rhs, frozenset({"sub", "neg"}))
    and not _pattern_has_negative_const(rule.lhs)
    and not _pattern_has_negative_const(rule.rhs)
)

# }}}


# {{{ High-level simplification API


def expr_cost(expr: Expr | Any, cost_model: CostModel | None = None) -> float:
    """Compute bottom-up cost of ``expr`` under ``cost_model`` (default: :class:`OpCostModel`)."""
    e = expr if isinstance(expr, Expr) else from_term(expr)
    model: CostModel = OpCostModel() if cost_model is None else cost_model

    def _walk(node: Expr) -> tuple[float, int]:
        if not node.children:
            enode = ENode(node.op, (), node.value)
            return float(model.node_cost(enode, (), ())), 0
        child_results = [_walk(c) for c in node.children]
        child_costs = tuple(c for c, _ in child_results)
        child_depths = tuple(d for _, d in child_results)
        enode = ENode(node.op, tuple(range(len(node.children))), node.value)
        return float(model.node_cost(enode, child_costs, child_depths)), 1 + max(child_depths)

    return _walk(e)[0]


@dataclass(frozen=True)
class SimplifyResult:
    """Outcome of :func:`simplify_with_proof`, supporting 4-tuple unpacking.

    Unpacks as ``(simplified_expr, original_cost, new_cost, proof)``.
    """

    simplified_expr: Any
    original_cost: float
    new_cost: float
    proof: EquivalenceProof
    stats: SaturationStats | None = None

    @property
    def expr(self) -> Any:
        """Alias for :attr:`simplified_expr`."""
        return self.simplified_expr

    @property
    def lemmas_used(self) -> frozenset[str]:
        """Set of ``lemma_ref`` identifiers cited in :attr:`proof`."""
        return self.proof.lemmas_used

    @property
    def improved(self) -> bool:
        """Whether simplification strictly reduced cost."""
        return self.new_cost < self.original_cost - 1e-12

    @property
    def cost_delta(self) -> float:
        """Cost reduction ``original_cost - new_cost`` (non-negative)."""
        return self.original_cost - self.new_cost

    def _as_tuple(self) -> tuple[Any, float, float, EquivalenceProof]:
        return (self.simplified_expr, self.original_cost, self.new_cost, self.proof)

    def __iter__(self) -> Iterator[Any]:
        return iter(self._as_tuple())

    def __len__(self) -> int:
        return 4

    def __getitem__(self, index: int | slice) -> Any:
        return self._as_tuple()[index]

    def verify(
        self,
        *,
        rules: Iterable[RewriteRule] | None = None,
        sort: Any = None,
        check_each_step: bool = True,
    ) -> ProofVerificationResult:
        """Verify :attr:`proof` via replay and ``PolynomialOracle``."""
        return verify_proof_with_lanky(
            self.proof,
            sort=sort,
            check_each_step=check_each_step,
            rules=rules,
        )

    def __str__(self) -> str:
        return (
            f"SimplifyResult({render_expr(self.proof.source)} -> {render_expr(self.proof.target)}, "
            f"cost {self.original_cost:g} -> {self.new_cost:g}, "
            f"steps={len(self.proof.steps)})"
        )


def simplify_with_proof(
    expr: Any,
    *,
    rules: Sequence[RewriteRule] | None = None,
    cost_model: CostModel | None = None,
    max_iters: int = 10,
    max_nodes: int = 3_000,
    fold_constants: bool = True,
) -> SimplifyResult:
    """Simplify ``expr`` via bounded E-graph saturation and return a proof certificate.

    Works directly on :mod:`lanky.terms` expressions (returning a :mod:`lanky.terms`
    node in :attr:`SimplifyResult.simplified_expr`) as well as pure
    :class:`lanky.egraph.Expr` trees (preserving the input representation).

    Returns a :class:`SimplifyResult` which unpacks cleanly as
    ``(simplified_expr, original_cost, new_cost, proof)``.
    """
    is_egraph_expr = isinstance(expr, Expr)
    source_expr = expr if is_egraph_expr else from_term(expr)
    active_rules = DEFAULT_RULES if rules is None else tuple(rules)
    model: CostModel = OpCostModel() if cost_model is None else cost_model

    original_cost = expr_cost(source_expr, model)
    eg = EGraph()
    rid = eg.add_expr(source_expr)
    stats = eg.saturate(
        active_rules,
        max_iters=max_iters,
        max_nodes=max_nodes,
        fold_constants=fold_constants,
    )
    best_expr, new_cost, proof = eg.extract(rid, model)
    out_expr: Any = best_expr if is_egraph_expr else to_term(best_expr)
    return SimplifyResult(
        simplified_expr=out_expr,
        original_cost=original_cost,
        new_cost=new_cost,
        proof=proof,
        stats=stats,
    )


# }}}
