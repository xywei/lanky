"""Dialect selection, term rendering, and theorem header helpers for Lean 4 replay."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Literal

from lanky import mathlib as mathlib_mode
from lanky.backends.lean._replay_num_certs import _cert_is_num_cert
from lanky.backends.lean._replay_transcendentals import _has_transcendental
from lanky.backends.lean.printer import UnsupportedTerm, lean_identifier, statement_of
from lanky.backends.lean.printer_statements import _lean_name, _refuse_free_names
from lanky.ir.nodes import (
    Abs,
    Add,
    Call,
    Comparison,
    Elementary,
    Forall,
    LogicalAnd,
    LogicalNot,
    LogicalOr,
    OpaqueCall,
    OpaqueFunction,
    Power,
    Product,
    Quotient,
    Subscript,
    Term,
    Var,
)
from lanky.ir.pretty import conjuncts, render
from lanky.prelude import FinType, FnType, Refined, Sort
from lanky.proof_ir.lower import obligation_to_term
from lanky.proof_ir.types import Certificate, Discharge, IntervalCert, Obligation, RoundingCert

DialectKind = Literal["core-int", "core-rat", "mathlib-real"]

_MATHLIB_REAL_UNARY = frozenset({"sin", "cos", "tan", "sinh", "cosh", "tanh"})
_MATHLIB_UNARY_SYMBOLS: dict[str, OpaqueFunction] = {}


def _mathlib_unary_symbol(name: str) -> OpaqueFunction:
    sym = _MATHLIB_UNARY_SYMBOLS.get(name)
    if sym is None:
        from lanky.prelude import Fn, Real

        sym = OpaqueFunction(
            name=name,
            signature=Fn[Real, Real],
            evaluator=None,
            sympy_name=name,
            lean_name=f"Real.{name}",
        )
        _MATHLIB_UNARY_SYMBOLS[name] = sym
    return sym


def _lift_mathlib_unary_calls(expr: Any) -> Any:
    """Lift ``Call(Var('cosh'|'sinh'|...), (u,))`` into Lean-named ``OpaqueCall`` nodes."""
    if not isinstance(expr, Term):
        return expr
    if (
        isinstance(expr, Call)
        and isinstance(expr.function, Var)
        and expr.function.name in _MATHLIB_REAL_UNARY
        and len(expr.parameters) == 1
    ):
        arg = _lift_mathlib_unary_calls(expr.parameters[0])
        return OpaqueCall(_mathlib_unary_symbol(expr.function.name), (arg,))
    old_kids = expr.children()
    new_kids = tuple(_lift_mathlib_unary_calls(c) for c in old_kids)
    if all(a is b for a, b in zip(old_kids, new_kids, strict=True)):
        return expr
    return expr.with_children(new_kids)


_LEAN_REL = {
    "==": "=",
    "!=": "≠",
    "<": "<",
    "<=": "≤",
    ">": ">",
    ">=": "≥",
}


def _is_non_integer_fraction(val: Any) -> bool:
    return isinstance(val, Fraction) and val.denominator != 1


def _term_needs_rational(node: Any) -> bool:
    if isinstance(node, float) or _is_non_integer_fraction(node):
        return True
    if not isinstance(node, Term):
        return False
    if isinstance(node, Quotient):
        return True
    if isinstance(node, Elementary):
        return True
    return any(_term_needs_rational(child) for child in node.children())


def _sort_base_name(domain: Any) -> str:
    cur = domain
    while isinstance(cur, Refined):
        cur = cur.base
    if isinstance(cur, FinType):
        return "Nat"
    if isinstance(cur, Sort):
        return cur.name
    return ""


def _cert_has_non_integer_bounds(cert: Certificate) -> bool:
    proof = cert.proof
    if not isinstance(proof, Discharge) or not isinstance(proof.justification, IntervalCert):
        return False
    icert = proof.justification
    for lo, hi in icert.bounds.values():
        if _is_non_integer_fraction(lo) or _is_non_integer_fraction(hi):
            return True
    for sub in icert.subdivisions:
        for lo, hi in sub.values():
            if _is_non_integer_fraction(lo) or _is_non_integer_fraction(hi):
                return True
    if icert.output_bounds is not None:
        if any(_is_non_integer_fraction(v) for v in icert.output_bounds):
            return True
    return False


def _cert_is_rounding(cert: Certificate) -> bool:
    return isinstance(cert.proof, Discharge) and isinstance(
        cert.proof.justification, RoundingCert
    )


def _has_pi(node: Any) -> bool:
    if not isinstance(node, Term):
        return False
    if isinstance(node, OpaqueCall) and node.symbol.name == "pi" and len(node.arguments) == 0:
        return True
    return any(_has_pi(child) for child in node.children())


def _select_dialect(
    obligation: Obligation, cert: Certificate, mathlib: bool | None
) -> DialectKind:
    use_mathlib = (
        bool(mathlib) if mathlib is not None else (mathlib_mode.project_directory() is not None)
    )
    sort_names = {_sort_base_name(dom) for _, dom in obligation.params}
    has_transc = (
        _has_transcendental(obligation.goal)
        or _has_pi(obligation.goal)
        or any(_has_transcendental(h) or _has_pi(h) for h in obligation.hypotheses)
    )
    if "Complex" in sort_names or has_transc:
        if mathlib is False:
            raise UnsupportedTerm(
                "Complex or transcendental certificate replay requires Mathlib "
                "(LANKY_LEAN_MATHLIB or mathlib=True)"
            )
        return "mathlib-real"
    if use_mathlib:
        return "mathlib-real"
    needs_rat = (
        "Real" in sort_names
        or _cert_is_rounding(cert)
        or _cert_is_num_cert(cert)
        or _term_needs_rational(obligation.goal)
        or any(_term_needs_rational(h) for h in obligation.hypotheses)
        or _cert_has_non_integer_bounds(cert)
    )
    return "core-rat" if needs_rat else "core-int"


def _fmt_fraction(val: Fraction | int, dialect_kind: DialectKind) -> str:
    q = val if isinstance(val, Fraction) else Fraction(val)
    if dialect_kind == "core-int":
        if q.denominator != 1:
            raise UnsupportedTerm(f"non-integer rational {q} in core-int dialect")
        return f"({q.numerator})" if q.numerator < 0 else str(q.numerator)
    ty = "Rat" if dialect_kind == "core-rat" else "ℝ"
    if q.denominator == 1:
        return f"({q.numerator} : {ty})"
    return f"(({q.numerator} : {ty}) / ({q.denominator} : {ty}))"


def _fmt_int_exp(exp: Any) -> str:
    if isinstance(exp, Fraction) and exp.denominator == 1:
        exp = int(exp.numerator)
    if isinstance(exp, int) and not isinstance(exp, bool) and exp >= 0:
        return str(exp)
    raise UnsupportedTerm(f"replay exponent must be a nonnegative integer literal, got {exp!r}")


def _as_negated(node: Any) -> Any | None:
    if isinstance(node, Product) and len(node.children) >= 2:
        first = node.children[0]
        if (
            (type(first) is int and first == -1)
            or (isinstance(first, Fraction) and first == -1)
        ):
            rest = node.children[1:]
            return rest[0] if len(rest) == 1 else Product(rest)
    return None


def _render_int_index(expr: Any) -> str:
    """Render an integer index expression (for ``Subscript`` and ``Fin`` bounds)."""
    if isinstance(expr, int) and not isinstance(expr, bool):
        return f"({expr})" if expr < 0 else str(expr)
    if isinstance(expr, Fraction) and expr.denominator == 1:
        v = int(expr.numerator)
        return f"({v})" if v < 0 else str(v)
    if isinstance(expr, Var):
        return lean_identifier(expr.name)
    if isinstance(expr, Add):
        if not expr.children:
            return "0"
        parts: list[str] = []
        for idx, child in enumerate(expr.children):
            neg = _as_negated(child)
            if neg is not None:
                inner = _render_int_index(neg)
                parts.append(f"(-{inner})" if idx == 0 else f" - {inner}")
            else:
                inner = _render_int_index(child)
                parts.append(inner if idx == 0 else f" + {inner}")
        return f"({''.join(parts)})"
    if isinstance(expr, Product):
        if not expr.children:
            return "1"
        acc = _render_int_index(expr.children[0])
        for child in expr.children[1:]:
            acc = f"({acc} * {_render_int_index(child)})"
        return acc
    raise UnsupportedTerm(f"unsupported index expression {render(expr)} in Lean replay")


def _render_term_dialect(expr: Any, dialect_kind: DialectKind) -> str:
    """Render a native :class:`Term` or scalar into Lean 4 syntax for ``dialect_kind``."""
    if isinstance(expr, bool):
        return "True" if expr else "False"
    if isinstance(expr, int):
        if dialect_kind == "core-int":
            return f"({expr})" if expr < 0 else str(expr)
        return _fmt_fraction(Fraction(expr), dialect_kind)
    if isinstance(expr, Fraction):
        return _fmt_fraction(expr, dialect_kind)
    if isinstance(expr, float):
        return _fmt_fraction(Fraction(expr), dialect_kind)
    if isinstance(expr, Var):
        return lean_identifier(expr.name)
    if isinstance(expr, Add):
        if not expr.children:
            return _fmt_fraction(0, dialect_kind)
        parts: list[str] = []
        for idx, child in enumerate(expr.children):
            neg = _as_negated(child)
            if neg is not None:
                inner = _render_term_dialect(neg, dialect_kind)
                parts.append(f"(-{inner})" if idx == 0 else f" - {inner}")
            else:
                inner = _render_term_dialect(child, dialect_kind)
                parts.append(inner if idx == 0 else f" + {inner}")
        return f"({''.join(parts)})"
    if isinstance(expr, Product):
        if not expr.children:
            return _fmt_fraction(1, dialect_kind)
        neg = _as_negated(expr)
        if neg is not None:
            return f"(-{_render_term_dialect(neg, dialect_kind)})"
        acc = _render_term_dialect(expr.children[0], dialect_kind)
        for child in expr.children[1:]:
            acc = f"({acc} * {_render_term_dialect(child, dialect_kind)})"
        return acc
    if isinstance(expr, Quotient):
        num = _render_term_dialect(expr.numerator, dialect_kind)
        den = _render_term_dialect(expr.denominator, dialect_kind)
        return f"({num} / {den})"
    if isinstance(expr, Power):
        base = _render_term_dialect(expr.base, dialect_kind)
        exp = _fmt_int_exp(expr.exponent)
        return f"({base} ^ {exp})"
    if isinstance(expr, Abs):
        inner = _render_term_dialect(expr.operand, dialect_kind)
        if dialect_kind == "mathlib-real":
            return f"|{inner}|"
        zero = _fmt_fraction(0, dialect_kind)
        return f"(if {zero} ≤ {inner} then {inner} else -{inner})"
    if isinstance(expr, Elementary):
        if dialect_kind != "mathlib-real":
            raise UnsupportedTerm(
                f"elementary function {expr.function!r} requires Mathlib dialect"
            )
        if expr.function not in ("exp", "log", "sqrt"):
            raise UnsupportedTerm(f"unsupported elementary function {expr.function!r}")
        inner = _render_term_dialect(expr.argument, dialect_kind)
        return f"(Real.{expr.function} {inner})"
    if isinstance(expr, OpaqueCall) and len(expr.arguments) == 0:
        if expr.symbol.name == "pi" or getattr(expr.symbol, "lean_name", None) == "Real.pi":
            if dialect_kind != "mathlib-real":
                raise UnsupportedTerm("constant 'pi' requires Mathlib dialect")
            return "Real.pi"
    if isinstance(expr, OpaqueCall) and len(expr.arguments) == 1:
        lean_name = getattr(expr.symbol, "lean_name", None)
        if expr.symbol.name in _MATHLIB_REAL_UNARY or lean_name in (
            "Real.sin",
            "Real.cos",
            "Real.tan",
            "Real.sinh",
            "Real.cosh",
            "Real.tanh",
        ):
            if dialect_kind != "mathlib-real":
                raise UnsupportedTerm(
                    f"trigonometric/hyperbolic function {expr.symbol.name!r} requires Mathlib"
                )
            inner = _render_term_dialect(expr.arguments[0], dialect_kind)
            fn_lean = lean_name or f"Real.{expr.symbol.name}"
            return f"({fn_lean} {inner})"
    if (
        isinstance(expr, Call)
        and isinstance(expr.function, Var)
        and expr.function.name in _MATHLIB_REAL_UNARY
        and len(expr.parameters) == 1
    ):
        if dialect_kind != "mathlib-real":
            raise UnsupportedTerm(
                f"trigonometric/hyperbolic function {expr.function.name!r} requires Mathlib"
            )
        inner = _render_term_dialect(expr.parameters[0], dialect_kind)
        return f"(Real.{expr.function.name} {inner})"
    if isinstance(expr, Subscript):
        agg = _render_term_dialect(expr.aggregate, dialect_kind)
        if isinstance(expr.index, tuple):
            idxs = " ".join(_render_int_index(i) for i in expr.index)
            return f"({agg} {idxs})"
        return f"({agg} {_render_int_index(expr.index)})"
    if isinstance(expr, Forall):
        body = _render_term_dialect(expr.body, dialect_kind)
        if expr.guard is not None:
            for part in reversed(conjuncts(expr.guard)):
                body = f"{_render_term_dialect(part, dialect_kind)} → {body}"
        for var, dom in reversed(expr.binders):
            vid = lean_identifier(var.name)
            cur = dom
            guards: list[str] = []
            while isinstance(cur, Refined):
                for p in cur.props:
                    guards.extend(_render_term_dialect(c, dialect_kind) for c in conjuncts(p))
                cur = cur.base
            if isinstance(cur, FinType):
                bnd = _render_int_index(cur.bound)
                guards = [f"(0 : Int) ≤ {vid}", f"{vid} < {bnd}", *guards]
                for g in reversed(guards):
                    body = f"{g} → {body}"
                body = f"∀ {vid} : Int, {body}"
            elif isinstance(cur, Sort) and cur.name == "Nat":
                guards = [f"(0 : Int) ≤ {vid}", *guards]
                for g in reversed(guards):
                    body = f"{g} → {body}"
                body = f"∀ {vid} : Int, {body}"
            elif isinstance(cur, Sort) and cur.name == "Int":
                for g in reversed(guards):
                    body = f"{g} → {body}"
                body = f"∀ {vid} : Int, {body}"
            else:
                raise UnsupportedTerm(f"unsupported quantifier binder domain {dom!r} in replay")
        return f"({body})"
    if isinstance(expr, Comparison):
        rel = _LEAN_REL.get(expr.operator)
        if rel is None:
            raise UnsupportedTerm(f"unsupported comparison operator {expr.operator!r}")
        left = _render_term_dialect(expr.left, dialect_kind)
        right = _render_term_dialect(expr.right, dialect_kind)
        return f"{left} {rel} {right}"
    if isinstance(expr, LogicalAnd):
        return " ∧ ".join(f"({_render_term_dialect(c, dialect_kind)})" for c in expr.children)
    if isinstance(expr, LogicalOr):
        return " ∨ ".join(f"({_render_term_dialect(c, dialect_kind)})" for c in expr.children)
    if isinstance(expr, LogicalNot):
        return f"¬({_render_term_dialect(expr.child, dialect_kind)})"
    raise UnsupportedTerm(f"cannot render {type(expr).__name__} ({render(expr)}) for Lean replay")


@dataclass(frozen=True)
class _TheoremHeader:
    declared_name: str
    params_str: str
    goal_str: str
    hyp_names: tuple[str, ...]
    dialect: DialectKind
    mathlib: bool


def _build_theorem_header(
    obligation: Obligation,
    dialect_kind: DialectKind,
    theorem_name: str | None,
) -> _TheoremHeader:
    raw_name = theorem_name or obligation.id or "lanky_replay"
    lean_name = _lean_name(raw_name)
    term = obligation_to_term(obligation)
    if dialect_kind == "mathlib-real":
        term = _lift_mathlib_unary_calls(term)
    _refuse_free_names(term)

    if dialect_kind != "core-rat":
        use_mathlib = dialect_kind == "mathlib-real"
        stmt = statement_of(term, lean_name, mathlib=use_mathlib)
        hyp_names = tuple(name for name, _ in stmt.hypotheses)
        return _TheoremHeader(
            declared_name=stmt.declared_name,
            params_str=stmt.parameters,
            goal_str=stmt.goal,
            hyp_names=hyp_names,
            dialect=dialect_kind,
            mathlib=use_mathlib,
        )

    binders: list[str] = []
    hyps: list[tuple[str, str]] = []
    taken: set[str] = {name for name, _ in obligation.params}
    hyp_counter = 0

    def next_hyp() -> str:
        nonlocal hyp_counter
        while True:
            cand = f"h{hyp_counter}"
            hyp_counter += 1
            if cand not in taken:
                taken.add(cand)
                return cand

    for name, domain in obligation.params:
        ident = lean_identifier(name)
        cur = domain
        refined_props: list[Any] = []
        while isinstance(cur, Refined):
            refined_props = [*cur.props, *refined_props]
            cur = cur.base
        if isinstance(cur, FnType):
            dom_s = _sort_base_name(cur.domain)
            cod_s = _sort_base_name(cur.codomain)
            if dom_s in ("Nat", "Int") and cod_s == "Real":
                binders.append(f"({ident} : Int → Rat)")
            else:
                raise UnsupportedTerm(
                    f"core-rat replay does not support function domain {domain!r}"
                )
        else:
            binders.append(f"({ident} : Rat)")
            if isinstance(cur, Sort) and cur.name == "Nat":
                hyps.append((next_hyp(), f"(0 : Rat) ≤ {ident}"))
            elif isinstance(cur, FinType):
                bound_str = _render_term_dialect(cur.bound, "core-rat")
                hyps.append((next_hyp(), f"(0 : Rat) ≤ {ident}"))
                hyps.append((next_hyp(), f"{ident} < {bound_str}"))
            elif isinstance(cur, Sort) and cur.name in ("Int", "Real"):
                pass
            else:
                raise UnsupportedTerm(
                    f"core-rat replay does not support parameter domain {domain!r}"
                )
        for prop in refined_props:
            for part in conjuncts(prop):
                hyps.append((next_hyp(), _render_term_dialect(part, "core-rat")))

    for hyp in obligation.hypotheses:
        for part in conjuncts(hyp):
            hyps.append((next_hyp(), _render_term_dialect(part, "core-rat")))

    all_params = [*binders, *(f"({hn} : {ht})" for hn, ht in hyps)]
    goal_str = _render_term_dialect(obligation.goal, "core-rat")
    return _TheoremHeader(
        declared_name=f"Lanky.{lean_name}",
        params_str=" ".join(all_params),
        goal_str=goal_str,
        hyp_names=tuple(hn for hn, _ in hyps),
        dialect="core-rat",
        mathlib=False,
    )
