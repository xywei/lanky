"""Kernel-checked Lean 4 proof replay for E-graph and interval certificates.

Translates untrusted :mod:`lanky.proof_ir` certificates produced by pure-Python
engines (:class:`~lanky.oracles.egraph.EGraphOracle` and
:class:`~lanky.oracles.intervals.IntervalOracle`) into standalone, human-readable
Lean 4 theorems and verifies them through the real Lean 4 kernel
(:class:`~lanky.backends.lean.session.LeanSession`).

Successful kernel verification removes both Python engines from the Trusted
Computing Base (TCB), upgrading ``egraph-proved`` and ``interval-proved``
certificates to ``evidence_tier="lean-proved"`` with zero ``sorry``, zero
custom ``axiom``, and full ``#print axioms`` auditing.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from lanky import mathlib as mathlib_mode
from lanky.audit import audit_lines, refusal
from lanky.backends.lean._replay_intervals import _emit_interval_tactic
from lanky.backends.lean._replay_num_certs import (
    _cert_is_num_cert,
    _dispatch_num_cert_tactic,
)
from lanky.backends.lean._replay_rounding import _emit_rounding_tactic
from lanky.backends.lean._replay_transcendentals import (
    _emit_transcendental_taylor_tactic,
    _has_transcendental,
)
from lanky.backends.lean.printer import (
    ELABORATION_OPTIONS,
    UnsupportedTerm,
    lean_identifier,
    statement_of,
)
from lanky.backends.lean.printer_statements import _lean_name, _refuse_free_names
from lanky.backends.lean.session import DEFAULT_TIMEOUT, LeanSession, _shared_session
from lanky.backends.lean.witness import verify_lean_source_and_mint_witness
from lanky.ir.nodes import (
    Abs,
    Add,
    Comparison,
    Elementary,
    Forall,
    LogicalAnd,
    LogicalNot,
    LogicalOr,
    OpaqueCall,
    Power,
    Product,
    Quotient,
    Subscript,
    Term,
    Var,
)
from lanky.ir.pretty import conjuncts, render
from lanky.prelude import FinType, FnType, Refined, Sort
from lanky.proof_ir.lattice import upgrade_to_lean_proved
from lanky.proof_ir.lower import obligation_to_term
from lanky.proof_ir.types import (
    AlgebraicRewrite,
    AssertStep,
    Certificate,
    Discharge,
    EvidenceTier,
    ExternalOracle,
    IntervalCert,
    Obligation,
    ProofNode,
    RoundingCert,
)

if TYPE_CHECKING:
    from lanky.egraph.types import EquivalenceProof, Expr

__all__ = [
    "export_lean_certificate",
    "render_standalone_lean",
    "replay_certificate_in_lean",
]

DialectKind = Literal["core-int", "core-rat", "mathlib-real"]

_LEAN_REL = {
    "==": "=",
    "!=": "≠",
    "<": "<",
    "<=": "≤",
    ">": ">",
    ">=": "≥",
}


# {{{ Dialect selection and statement header rendering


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
        num = f"({q.numerator} : {ty})" if q.numerator < 0 else f"({q.numerator} : {ty})"
        return num
    return f"(({q.numerator} : {ty}) / ({q.denominator} : {ty}))"


def _fmt_int_exp(exp: Any) -> str:
    if isinstance(exp, Fraction) and exp.denominator == 1:
        exp = int(exp.numerator)
    if isinstance(exp, int) and not isinstance(exp, bool) and exp >= 0:
        return str(exp)
    raise UnsupportedTerm(f"replay exponent must be a nonnegative integer literal, got {exp!r}")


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
        if expr.symbol.name in ("sin", "cos") or lean_name in ("Real.sin", "Real.cos"):
            if dialect_kind != "mathlib-real":
                raise UnsupportedTerm(
                    f"trigonometric function {expr.symbol.name!r} requires Mathlib dialect"
                )
            inner = _render_term_dialect(expr.arguments[0], dialect_kind)
            fn_lean = lean_name or f"Real.{expr.symbol.name}"
            return f"({fn_lean} {inner})"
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

    # Core Lean 4 Rat dialect (zero Mathlib): minimal auditable statement printer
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


# }}}


# {{{ E-graph AlgebraicRewrite -> Lean 4 calc replay


def _render_egraph_expr(expr: Expr, dialect_kind: DialectKind) -> str:
    """Render an :class:`~lanky.egraph.types.Expr` into Lean 4 source."""
    op = expr.op
    if op == "var":
        return lean_identifier(str(expr.value))
    if op == "const":
        val = expr.value
        if isinstance(val, int) and not isinstance(val, bool):
            return _fmt_fraction(Fraction(val), dialect_kind)
        if isinstance(val, Fraction):
            return _fmt_fraction(val, dialect_kind)
        if isinstance(val, float):
            return _fmt_fraction(Fraction(val), dialect_kind)
        raise UnsupportedTerm(f"unsupported e-graph constant {val!r}")
    if op == "neg" and len(expr.children) == 1:
        return f"(-{_render_egraph_expr(expr.children[0], dialect_kind)})"
    if op == "add" and len(expr.children) == 2:
        a = _render_egraph_expr(expr.children[0], dialect_kind)
        b = _render_egraph_expr(expr.children[1], dialect_kind)
        return f"({a} + {b})"
    if op == "sub" and len(expr.children) == 2:
        a = _render_egraph_expr(expr.children[0], dialect_kind)
        b = _render_egraph_expr(expr.children[1], dialect_kind)
        return f"({a} - {b})"
    if op == "mul" and len(expr.children) == 2:
        a = _render_egraph_expr(expr.children[0], dialect_kind)
        b = _render_egraph_expr(expr.children[1], dialect_kind)
        return f"({a} * {b})"
    if op == "div" and len(expr.children) == 2:
        a = _render_egraph_expr(expr.children[0], dialect_kind)
        b = _render_egraph_expr(expr.children[1], dialect_kind)
        return f"({a} / {b})"
    if op == "pow" and len(expr.children) == 2:
        base = _render_egraph_expr(expr.children[0], dialect_kind)
        exp_node = expr.children[1]
        if exp_node.op != "const":
            raise UnsupportedTerm(f"non-constant power exponent in e-graph replay: {exp_node}")
        exp = _fmt_int_exp(exp_node.value)
        return f"({base} ^ {exp})"
    if op == "fma" and len(expr.children) == 3:
        a = _render_egraph_expr(expr.children[0], dialect_kind)
        b = _render_egraph_expr(expr.children[1], dialect_kind)
        c = _render_egraph_expr(expr.children[2], dialect_kind)
        return f"(({a} * {b}) + {c})"
    if op == "abs" and len(expr.children) == 1:
        inner = _render_egraph_expr(expr.children[0], dialect_kind)
        if dialect_kind == "mathlib-real":
            return f"|{inner}|"
        zero = _fmt_fraction(0, dialect_kind)
        return f"(if {zero} ≤ {inner} then {inner} else -{inner})"
    if op in ("min", "max") and len(expr.children) == 2:
        a = _render_egraph_expr(expr.children[0], dialect_kind)
        b = _render_egraph_expr(expr.children[1], dialect_kind)
        return f"({op} {a} {b})"
    raise UnsupportedTerm(f"unsupported e-graph op {op!r} in Lean replay")


def _extract_egraph_rewrites(proof: ProofNode, goal: Any) -> list[tuple[AlgebraicRewrite, Any]]:
    """Extract ordered ``(AlgebraicRewrite, comparison_goal)`` pairs from ``proof``."""
    if isinstance(proof, Discharge) and isinstance(proof.justification, AlgebraicRewrite):
        return [(proof.justification, goal)]
    if isinstance(proof, AssertStep):
        items: list[tuple[AlgebraicRewrite, Any]] = []
        cur: ProofNode = proof
        while isinstance(cur, AssertStep):
            if not isinstance(cur.justification, AlgebraicRewrite):
                raise UnsupportedTerm(
                    f"unexpected justification {type(cur.justification).__name__} in e-graph replay"
                )
            items.append((cur.justification, cur.prop))
            cur = cur.rest
        if items:
            return items
    raise UnsupportedTerm("certificate proof does not contain an AlgebraicRewrite")


def _egraph_step_tactic(
    rule_name: str, dialect_kind: DialectKind, hyp_names: Sequence[str]
) -> str:
    if dialect_kind == "mathlib-real":
        if rule_name.startswith("hyp_eq_"):
            if hyp_names:
                hyps_csv = ", ".join(hyp_names)
                return f"first | (simp only [{hyps_csv}]; ring) | (simp_all; ring) | grind"
            return "simp_all; ring"
        if rule_name == "const_fold":
            return "first | norm_num | ring"
        return "ring"
    # Core Lean 4 (Int or Rat): grind handles commutative ring identities, powers,
    # constant folding, congruence closure, and local equational hypotheses cleanly.
    return "grind"


def _emit_egraph_calc(
    eq_proof: EquivalenceProof,
    eq_goal: Any,
    dialect_kind: DialectKind,
    hyp_names: Sequence[str],
    indent: str = "",
) -> list[str]:
    if not (isinstance(eq_goal, Comparison) and eq_goal.operator == "=="):
        raise UnsupportedTerm("E-graph replay requires an equality comparison goal")

    goal_lhs = _render_term_dialect(eq_goal.left, dialect_kind)
    goal_rhs = _render_term_dialect(eq_goal.right, dialect_kind)
    src_str = _render_egraph_expr(eq_proof.source, dialect_kind)
    align_tactic = "ring" if dialect_kind == "mathlib-real" else "grind"

    if not eq_proof.steps:
        if goal_lhs == goal_rhs:
            return [f"{indent}rfl"]
        return [f"{indent}{align_tactic}"]

    lines: list[str] = [f"{indent}calc {goal_lhs}"]
    current_str = goal_lhs
    if current_str != src_str:
        lines.append(
            f"{indent}  _ = {src_str} := by {align_tactic} -- align with E-graph source"
        )
        current_str = src_str

    for idx, step in enumerate(eq_proof.steps, start=1):
        after_str = _render_egraph_expr(step.after, dialect_kind)
        if after_str == current_str:
            continue
        tactic = _egraph_step_tactic(step.rule_name, dialect_kind, hyp_names)
        arrow = "->" if step.direction == "forward" else "<-"
        lines.append(
            f"{indent}  _ = {after_str} := by {tactic} "
            f"-- step {idx}: {step.rule_name} ({arrow}, {step.lemma_ref})"
        )
        current_str = after_str

    if current_str != goal_rhs:
        lines.append(
            f"{indent}  _ = {goal_rhs} := by {align_tactic} -- align with goal RHS"
        )
    elif current_str == goal_lhs:
        return [f"{indent}rfl"]

    return lines


def _emit_egraph_tactic(
    cert: Certificate,
    obligation: Obligation,
    header: _TheoremHeader,
) -> str:
    assert cert.proof is not None
    items = _extract_egraph_rewrites(cert.proof, obligation.goal)
    if len(items) == 1:
        rw_just, eq_goal = items[0]
        calc_lines = _emit_egraph_calc(
            rw_just.proof, eq_goal, header.dialect, header.hyp_names
        )
        return "\n".join(calc_lines)

    # Multi-equation conjunction: split with constructor and emit one calc block per conjunct
    lines: list[str] = []
    for idx, (rw_just, eq_goal) in enumerate(items):
        is_last = idx == len(items) - 1
        if not is_last:
            lines.append("constructor")
            sub = _emit_egraph_calc(rw_just.proof, eq_goal, header.dialect, header.hyp_names)
            lines.append(f"· {sub[0]}")
            lines.extend(f"  {line}" for line in sub[1:])
        else:
            sub = _emit_egraph_calc(rw_just.proof, eq_goal, header.dialect, header.hyp_names)
            lines.append(f"· {sub[0]}")
            lines.extend(f"  {line}" for line in sub[1:])
    return "\n".join(lines)


# }}}


# {{{ Public standalone rendering, kernel replay, and export APIs


def _verify_digest_match(cert: Certificate, obligation: Obligation) -> None:
    expected = cert.metadata.get("obligation_digest")
    if expected is not None and str(expected) != obligation.digest():
        raise ValueError(
            f"certificate obligation_digest {expected!r} does not match obligation "
            f"{obligation.id!r} (digest {obligation.digest()!r})"
        )


def _assemble_standalone_lean(
    header: _TheoremHeader,
    tactic: str,
    obligation: Obligation,
    source_tier: str,
) -> str:
    reason = refusal(tactic, library=True)
    if reason is not None:
        raise ValueError(f"generated Lean replay tactic failed audit screen: {reason[0]}")

    body = "\n".join("  " + line if line.strip() else line for line in tactic.splitlines())
    sig = f"theorem {header.declared_name}"
    if header.params_str:
        sig = f"{sig} {header.params_str}"

    preamble_lines = [
        "/- Standalone Lean 4 proof certificate exported by lanky.",
        f"   Obligation: {obligation.id}",
        f"   Replayed from: {source_tier}",
        f"   Dialect: {header.dialect}",
        "   Verify directly with `lean` / `lake build` (zero Python/lanky runtime). -/",
    ]
    if header.mathlib:
        preamble_lines.append("import Mathlib")
    preamble = "\n".join(preamble_lines)
    return (
        f"{preamble}\n\n"
        f"{ELABORATION_OPTIONS}\n"
        f"{sig} : {header.goal_str} := by\n"
        f"{body}\n\n"
        f"{audit_lines((header.declared_name,))}\n"
    )


def render_standalone_lean(
    cert: Certificate,
    obligation: Obligation,
    *,
    theorem_name: str | None = None,
    mathlib: bool | None = None,
) -> str:
    """Render a standalone, self-contained Lean 4 file replaying ``cert`` for ``obligation``.

    Supports:

    * ``egraph-proved`` certificates carrying :class:`~lanky.proof_ir.AlgebraicRewrite`
    * ``interval-proved`` certificates carrying :class:`~lanky.proof_ir.IntervalCert`
    * Already ``lean-proved`` certificates carrying Lean source in ``witness`` / ``metadata``

    The emitted ``.lean`` text contains zero ``sorry``, zero custom ``axiom``,
    disables ``autoImplicit``, and ends with ``#print axioms`` for kernel audit.
    """
    _verify_digest_match(cert, obligation)

    if cert.evidence_tier == EvidenceTier.LEAN_PROVED.value:
        if (
            isinstance(cert.proof, Discharge)
            and isinstance(cert.proof.justification, ExternalOracle)
            and isinstance(cert.proof.justification.witness, str)
            and cert.proof.justification.witness.strip()
        ):
            return cert.proof.justification.witness
        saved = cert.metadata.get("lean_source")
        if isinstance(saved, str) and saved.strip():
            return saved
        raise UnsupportedTerm("lean-proved certificate has no embedded Lean source to export")

    if cert.proof is None:
        raise UnsupportedTerm(
            f"cannot replay certificate with status={cert.status!r} and no ProofNode"
        )

    dialect_kind = _select_dialect(obligation, cert, mathlib)
    header = _build_theorem_header(obligation, dialect_kind, theorem_name)

    if cert.evidence_tier in (
        EvidenceTier.EGRAPH_PROVED.value,
        EvidenceTier.INTERVAL_PROVED.value,
        EvidenceTier.NUMERICALLY_TESTED.value,
    ):
        num_tactic = _dispatch_num_cert_tactic(
            cert, obligation, header.dialect, header.hyp_names,
            _fmt_fraction, _render_term_dialect, _as_negated,
        )
        if num_tactic is not None:
            return _assemble_standalone_lean(header, num_tactic, obligation, cert.evidence_tier)

    if cert.evidence_tier == EvidenceTier.EGRAPH_PROVED.value:
        tactic = _emit_egraph_tactic(cert, obligation, header)
        return _assemble_standalone_lean(header, tactic, obligation, cert.evidence_tier)

    if cert.evidence_tier == EvidenceTier.INTERVAL_PROVED.value:
        if isinstance(cert.proof, Discharge) and isinstance(
            cert.proof.justification, RoundingCert
        ):
            tactic = _emit_rounding_tactic(
                cert, obligation, header.dialect, header.hyp_names, _fmt_fraction
            )
            return _assemble_standalone_lean(header, tactic, obligation, cert.evidence_tier)
        if (
            isinstance(cert.proof, Discharge)
            and isinstance(cert.proof.justification, IntervalCert)
            and cert.proof.justification.scheme == "transcendental-taylor"
        ):
            tactic = _emit_transcendental_taylor_tactic(
                cert, obligation, header.dialect, _render_term_dialect
            )
            return _assemble_standalone_lean(header, tactic, obligation, cert.evidence_tier)
        tactic = _emit_interval_tactic(
            cert, obligation, header.dialect, _fmt_fraction, _render_term_dialect, _as_negated
        )
        return _assemble_standalone_lean(header, tactic, obligation, cert.evidence_tier)

    raise UnsupportedTerm(
        f"Lean replay supports 'egraph-proved', 'interval-proved', and 'numerically-tested' "
        f"certificates, got evidence_tier={cert.evidence_tier!r}"
    )


def replay_certificate_in_lean(
    cert: Certificate,
    obligation: Obligation,
    *,
    check_in_lean: bool = True,
    theorem_name: str | None = None,
    mathlib: bool | None = None,
    session: LeanSession | None = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> Certificate:
    """Replay an E-graph or interval :class:`Certificate` in the Lean 4 kernel.

    When to use / Gotchas:
        Use directly for ``(Certificate, Obligation)`` pairs, or prefer
        :func:`lanky.backends.lean.replay_proof_ir` to dispatch any v0.16/v0.17
        wrapper (``CondBoundCert``, ``FloatFormatCert``, ``ErrorBudgetCert``,
        ``PiecewiseSynthesisResult``). ``check_in_lean=False`` renders and audits
        ``metadata["lean_source"]`` without upgrading ``evidence_tier``; digest
        mismatches raise ``ValueError``.

    Trust / Evidence:
        ``lean-proved`` **only** when ``check_in_lean=True`` and Lean's kernel +
        ``#print axioms`` accept the theorem (recording ``replayed_from``).
    """
    _verify_digest_match(cert, obligation)
    dialect_kind = _select_dialect(obligation, cert, mathlib)
    lean_source = render_standalone_lean(
        cert,
        obligation,
        theorem_name=theorem_name,
        mathlib=(dialect_kind == "mathlib-real"),
    )

    if not check_in_lean:
        return Certificate(
            obligation_id=obligation.id,
            status=cert.status,
            evidence_tier=cert.evidence_tier,
            proof=cert.proof,
            counterexample=cert.counterexample,
            backend=cert.backend,
            metadata={
                **dict(cert.metadata),
                "obligation_digest": obligation.digest(),
                "lean_source": lean_source,
                "lean_dialect": dialect_kind,
                "lean_checked": False,
            },
        )

    active_session = session
    if active_session is None:
        project = mathlib_mode.project_directory() if dialect_kind == "mathlib-real" else None
        if dialect_kind == "mathlib-real" and project is None:
            return Certificate(
                obligation_id=obligation.id,
                status="declined",
                evidence_tier=None,
                proof=None,
                counterexample=None,
                backend="lean",
                metadata={
                    "obligation_digest": obligation.digest(),
                    "replayed_from": cert.evidence_tier,
                    "lean_dialect": dialect_kind,
                    "lean_source": lean_source,
                    "reason": (
                        "Mathlib replay requires LANKY_LEAN_MATHLIB (set up via "
                        "`python -m lanky.mathlib DIR`)"
                    ),
                },
            )
        active_session = _shared_session(project)
        active_session.timeout = timeout

    # Note: LeanSession with Mathlib already has Mathlib imported in its REPL env,
    # so strip the leading `import Mathlib` line when sending to the REPL while
    # preserving `import Mathlib` in the standalone exported `lean_source`.
    repl_source = (
        "\n".join(
            line for line in lean_source.splitlines() if line.strip() != "import Mathlib"
        )
        + "\n"
        if dialect_kind == "mathlib-real"
        else lean_source
    )

    if not active_session.ready():
        return Certificate(
            obligation_id=obligation.id,
            status="declined",
            evidence_tier=None,
            proof=None,
            counterexample=None,
            backend="lean",
            metadata={
                "obligation_digest": obligation.digest(),
                "replayed_from": cert.evidence_tier,
                "lean_dialect": dialect_kind,
                "lean_source": lean_source,
                "reason": active_session.error or "Lean session unavailable",
            },
        )

    witness, detail, answered = verify_lean_source_and_mint_witness(
        lean_source,
        session=active_session,
        repl_source=repl_source,
        obligation_digest=obligation.digest(),
        theorem_name=theorem_name or obligation.id,
        timeout=timeout,
    )
    if witness is not None:
        return upgrade_to_lean_proved(
            cert,
            witness,
            proof=Discharge(
                justification=ExternalOracle(
                    backend="lean",
                    witness=lean_source,
                    tactic=f"replay({cert.evidence_tier})",
                    detail=f"kernel-checked Lean 4 replay ({dialect_kind})",
                ),
                goal=obligation.goal,
                origin=obligation.origin,
            ),
            backend="lean",
            extra_metadata={
                "obligation_digest": obligation.digest(),
                "replayed_from": cert.evidence_tier,
                "lean_dialect": dialect_kind,
                "lean_source": lean_source,
            },
        )

    return Certificate(
        obligation_id=obligation.id,
        status="unproved" if answered else "declined",
        evidence_tier=None,
        proof=None,
        counterexample=None,
        backend="lean",
        metadata={
            "obligation_digest": obligation.digest(),
            "replayed_from": cert.evidence_tier,
            "lean_dialect": dialect_kind,
            "lean_version": active_session.version,
            "lean_source": lean_source,
            "lean_checked": False,
            "reason": detail or "Lean kernel rejected replayed certificate",
        },
    )


def export_lean_certificate(
    cert: Certificate,
    obligation: Obligation,
    path: str | os.PathLike[str] | None = None,
    *,
    check_in_lean: bool = False,
    theorem_name: str | None = None,
    mathlib: bool | None = None,
    session: LeanSession | None = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> str:
    """Export ``cert`` as a standalone ``.lean`` certificate file (optionally kernel-checked).

    If ``check_in_lean=True``, verifies the emitted ``.lean`` source in Lean's
    kernel first and raises :class:`RuntimeError` if Lean rejects it. If
    ``path`` is given, writes the UTF-8 ``.lean`` file to ``path``. Returns the
    standalone ``.lean`` source text.
    """
    if check_in_lean:
        upgraded = replay_certificate_in_lean(
            cert,
            obligation,
            check_in_lean=True,
            theorem_name=theorem_name,
            mathlib=mathlib,
            session=session,
            timeout=timeout,
        )
        if upgraded.evidence_tier != EvidenceTier.LEAN_PROVED.value:
            reason = upgraded.metadata.get("reason", "Lean kernel did not accept proof")
            raise RuntimeError(f"Lean replay verification failed: {reason}")
        source = str(upgraded.metadata["lean_source"])
    else:
        source = render_standalone_lean(
            cert,
            obligation,
            theorem_name=theorem_name,
            mathlib=mathlib,
        )

    if path is not None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(source, encoding="utf-8")
    return source


# }}}
