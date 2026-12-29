"""Lazy native ``lanky.ir.Term`` conversion and ``PolynomialOracle`` proof verification."""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable
from typing import Any

from lanky.egraph.types import (
    EquivalenceProof,
    Expr,
    ProofVerificationResult,
    RewriteRule,
    _is_fraction,
    _normalize_const,
    const,
    replay_proof,
)

# {{{ Plugin TermIR template for congruence-preserving e-graph round-trips


@dataclasses.dataclass(frozen=True)
class _Hole:
    """Placeholder child used to extract child-independent metadata from a plugin ``Term``."""

    index: int


class _PluginTag:
    """Hashable, equality-safe descriptor for a custom plugin :class:`~lanky.ir.Term` node."""

    __slots__ = ("prototype", "key")

    def __init__(self, prototype: Any, key: Any) -> None:
        self.prototype = prototype
        self.key = key

    def rebuild(self, new_children: tuple[Any, ...]) -> Any:
        return self.prototype.with_children(new_children)

    def __hash__(self) -> int:
        return hash(self.key)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _PluginTag) and self.key == other.key

    def __repr__(self) -> str:
        return f"PluginTag({type(self.prototype).__name__})"


def _make_plugin_tag(term: Any, arity: int) -> _PluginTag:
    try:
        skeleton = term.with_children(tuple(_Hole(i) for i in range(arity)))
        return _PluginTag(skeleton, skeleton.structural_key())
    except Exception:  # noqa: BLE001 - plugin constructor may validate child types
        return _PluginTag(term, term.structural_key())


# }}}


# {{{ Lazy native lanky.ir.Term & PolynomialOracle interop


def fma(a: Any, b: Any, c: Any) -> Expr:
    """Build a fused multiply-add ``fma(a, b, c) = a * b + c`` :class:`Expr`."""
    return Expr("fma", (from_term(a), from_term(b), from_term(c)))


def from_term(term: Any) -> Expr:
    """Convert a native :class:`lanky.ir.Term` or scalar value into an :class:`Expr`."""
    if isinstance(term, Expr):
        return term
    if isinstance(term, bool):
        return Expr("bool", (), term)
    if isinstance(term, (int, float, complex)) or _is_fraction(term):
        return Expr("const", (), _normalize_const(term))
    import numbers

    if isinstance(term, numbers.Number):
        return Expr("const", (), term)

    from lanky.ir.errors import NamedNumber, as_term
    from lanky.ir.nodes import (
        Abs,
        Add,
        BitwiseXor,
        Call,
        Elementary,
        Extremum,
        FloorDiv,
        LeftShift,
        OpaqueCall,
        OpKind,
        Power,
        Product,
        Quotient,
        Remainder,
        RightShift,
        Subscript,
        Term,
        Var,
    )

    if isinstance(term, NamedNumber):
        term = as_term(term)
        if isinstance(term, (int, float, complex)) or _is_fraction(term):
            return Expr("const", (), _normalize_const(term))

    if not isinstance(term, Term):
        raise TypeError(f"unsupported term type for E-graph conversion: {type(term).__name__}")

    op = term.op
    if op is OpKind.VAR or isinstance(term, Var):
        return Expr("var", (), term.name)

    if op is OpKind.ADD or isinstance(term, Add):
        if not term.children:
            return const(0)
        acc = from_term(term.children[0])
        for child in term.children[1:]:
            acc = Expr("add", (acc, from_term(child)))
        return acc

    if op is OpKind.PRODUCT or isinstance(term, Product):
        if not term.children:
            return const(1)
        acc = from_term(term.children[0])
        for child in term.children[1:]:
            acc = Expr("mul", (acc, from_term(child)))
        return acc

    if op is OpKind.QUOTIENT or isinstance(term, Quotient):
        return Expr("div", (from_term(term.numerator), from_term(term.denominator)))

    if op is OpKind.FLOOR_DIV or isinstance(term, FloorDiv):
        return Expr("floordiv", (from_term(term.numerator), from_term(term.denominator)))

    if op is OpKind.REMAINDER or isinstance(term, Remainder):
        return Expr("mod", (from_term(term.numerator), from_term(term.denominator)))

    if op is OpKind.POWER or isinstance(term, Power):
        return Expr("pow", (from_term(term.base), from_term(term.exponent)))

    if op is OpKind.BITWISE_XOR or isinstance(term, BitwiseXor):
        acc = from_term(term.children[0])
        for child in term.children[1:]:
            acc = Expr("xor", (acc, from_term(child)))
        return acc

    if op is OpKind.LEFT_SHIFT or isinstance(term, LeftShift):
        return Expr("lshift", (from_term(term.shiftee), from_term(term.shift)))

    if op is OpKind.RIGHT_SHIFT or isinstance(term, RightShift):
        return Expr("rshift", (from_term(term.shiftee), from_term(term.shift)))

    if op is OpKind.CALL or isinstance(term, Call):
        fn_name = term.function.name if isinstance(term.function, Var) else str(term.function)
        args = tuple(from_term(p) for p in term.parameters)
        if fn_name == "fma" and len(args) == 3:
            return Expr("fma", args)
        return Expr("call", args, fn_name)

    if op is OpKind.OPAQUE_CALL or isinstance(term, OpaqueCall):
        args = tuple(from_term(a) for a in term.arguments)
        return Expr("call", args, term.symbol.name)

    if op is OpKind.SUBSCRIPT or isinstance(term, Subscript):
        idx = term.index_tuple
        return Expr("subscript", (from_term(term.aggregate), *(from_term(i) for i in idx)))

    if op is OpKind.ABS or isinstance(term, Abs):
        return Expr("abs", (from_term(term.operand),))

    if op is OpKind.ELEMENTARY or isinstance(term, Elementary):
        return Expr("elementary", (from_term(term.argument),), term.function)

    if op is OpKind.EXTREMUM or isinstance(term, Extremum):
        return Expr(term.function, tuple(from_term(c) for c in term.arguments))

    if op is OpKind.CUSTOM:
        raw_children = term.children()
        tag = _make_plugin_tag(term, len(raw_children))
        return Expr(
            f"plugin:{type(term).__name__}",
            tuple(from_term(c) for c in raw_children),
            tag,
        )

    raise TypeError(f"unsupported term type for E-graph conversion: {type(term).__name__}")


def to_term(expr: Expr, *, expand_fma: bool = False) -> Any:
    """Convert an :class:`Expr` back into a native :class:`lanky.ir.Term` AST node."""
    from lanky.ir.nodes import (
        Abs,
        Add,
        BitwiseXor,
        Call,
        Elementary,
        Extremum,
        FloorDiv,
        LeftShift,
        OpaqueCall,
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
        if expr.value in ("sin", "cos", "tan") and len(args) == 1:
            from lanky import functions as _fns

            return OpaqueCall(getattr(_fns, str(expr.value)), args)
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
    if isinstance(expr.value, _PluginTag):
        rebuilt = tuple(to_term(c, expand_fma=expand_fma) for c in expr.children)
        return expr.value.rebuild(rebuilt)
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
