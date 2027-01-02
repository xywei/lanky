"""Core pure-Python E-graph expression, pattern, proof, and cost-model types."""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

if TYPE_CHECKING:
    from lanky.egraph.engine import EGraph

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
    _op_table: dict[str, float] = field(init=False, repr=False, compare=False, hash=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "_op_table",
            {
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
            },
        )

    def op_cost(self, op: str) -> float:
        return self._op_table.get(op, self.default_cost)

    def local_cost(self, node: ENode) -> float:
        """Cost of ``node`` itself, excluding its children."""
        return self._op_table.get(node.op, self.default_cost)

    def node_cost(
        self,
        node: ENode,
        child_costs: tuple[float, ...],
        child_depths: tuple[int, ...] = (),
    ) -> float:
        base = self.local_cost(node) + sum(child_costs)
        if self.depth_weight:
            depth = 0 if not child_depths else 1 + max(child_depths)
            base += self.depth_weight * depth
        return base


@dataclass(frozen=True)
class CseCostModel(OpCostModel):
    """DAG/CSE-aware operation cost model that prices shared subexpressions once.

    Ideal for polynomial/Horner/Estrin extraction where repeated powers or
    subexpressions (such as ``x * x`` or ``(a + b)``) are hoisted by CSE.
    """

    cse_aware: bool = True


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
                expr_side, const_side = (
                    (sub_before, sub_after)
                    if step.direction == "forward"
                    else (sub_after, sub_before)
                )
                if const_side.op != "const":
                    return False
                if not all(c.op == "const" for c in expr_side.children):
                    return False
                expected_val = _eval_exact_const(
                    expr_side.op, [c.value for c in expr_side.children]
                )
                if expected_val is None or const_side != const(expected_val):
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


