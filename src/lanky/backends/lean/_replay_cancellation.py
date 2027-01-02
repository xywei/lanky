"""Lean 4 proof replay for ``CondBoundCert`` and cancellation-free algebraic rewrites.

Discharges:
1. Exact rational/dyadic upper bounds on the addition/subtraction condition number
   ``sum(|t_i|) / |sum(t_i)| <= K`` (with automatic coarse-to-fine split-tree
   pruning and same-sign ``cond = 1`` fast path).
2. Cancellation-free algebraic equivalence rewrites:
   * Difference of squares: ``a^2 - b^2 == (a - b) * (a + b)`` (core-rat & Mathlib)
   * Rationalized algebraic differences: ``1/a - 1/b == (b - a) / (a * b)``,
     ``1/(1 + x) - 1 == -x / (1 + x)`` (core-rat & Mathlib)
   * Square-root rationalization:
     ``sqrt(a) - sqrt(b) == (a - b) / (sqrt(a) + sqrt(b))`` (Mathlib)
   * Half-angle trigonometry: ``1 - cos(x) == 2 * sin(x / 2)^2`` (Mathlib)
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from fractions import Fraction
from typing import TYPE_CHECKING, Any, Literal

from lanky.backends.lean._replay_error_budget import _G0, _emit_div_le
from lanky.backends.lean._replay_intervals import (
    _build_split_tree,
    _IntervalLeafEmitter,
    _SplitLeaf,
    _SplitNode,
)
from lanky.backends.lean.printer import UnsupportedTerm, lean_identifier
from lanky.ir.nodes import (
    Abs,
    Add,
    Call,
    Comparison,
    Elementary,
    LogicalAnd,
    OpaqueCall,
    Product,
    Quotient,
    Term,
    Var,
)
from lanky.ir.pretty import conjuncts, render
from lanky.prelude import Real
from lanky.proof_ir.types import (
    Certificate,
    Discharge,
    IntervalCert,
    Obligation,
    Origin,
)

if TYPE_CHECKING:
    from lanky.diagnose.cancellation import CondBoundCert

DialectKind = Literal["core-int", "core-rat", "mathlib-real"]

__all__ = [
    "_emit_cancellation_rewrite_tactic",
    "_emit_cond_bound_tactic",
    "_prune_split_tree",
    "_subtree_bbox",
    "cond_bound_obligation",
]


# {{{ Adaptive coarse-to-fine split-tree pruning


def _subtree_bbox(tree: _SplitLeaf | _SplitNode) -> dict[str, tuple[Fraction, Fraction]]:
    """Compute the axis-aligned bounding box covering all leaves in ``tree``."""
    if isinstance(tree, _SplitLeaf):
        return dict(tree.box)
    lb = _subtree_bbox(tree.left)
    rb = _subtree_bbox(tree.right)
    return {
        k: (min(lb[k][0], rb[k][0]), max(lb[k][1], rb[k][1]))
        for k in lb
    }


def _prune_split_tree(
    tree: _SplitLeaf | _SplitNode,
    box_sufficient: Callable[[Mapping[str, tuple[Fraction, Fraction]]], bool],
) -> _SplitLeaf | _SplitNode:
    """Collapse any subtree or adjacent same-axis leaves whose bounding box discharges the goal."""
    if isinstance(tree, _SplitLeaf):
        return tree
    bbox = _subtree_bbox(tree)
    if box_sufficient(bbox):
        return _SplitLeaf(bbox)
    left = _prune_split_tree(tree.left, box_sufficient)
    right = _prune_split_tree(tree.right, box_sufficient)
    # Coalesce adjacent same-axis leaves across nested splits (e.g. [a,b] | ([b,c] | [c,d])).
    if (
        isinstance(left, _SplitNode)
        and left.var == tree.var
        and isinstance(left.right, _SplitLeaf)
        and isinstance(right, _SplitLeaf)
    ):
        merged = {
            k: (
                min(left.right.box[k][0], right.box[k][0]),
                max(left.right.box[k][1], right.box[k][1]),
            )
            for k in right.box
        }
        if box_sufficient(merged):
            return _prune_split_tree(
                _SplitNode(var=tree.var, mid=left.mid, left=left.left, right=_SplitLeaf(merged)),
                box_sufficient,
            )
    if (
        isinstance(right, _SplitNode)
        and right.var == tree.var
        and isinstance(right.left, _SplitLeaf)
        and isinstance(left, _SplitLeaf)
    ):
        merged = {
            k: (
                min(left.box[k][0], right.left.box[k][0]),
                max(left.box[k][1], right.left.box[k][1]),
            )
            for k in left.box
        }
        if box_sufficient(merged):
            return _prune_split_tree(
                _SplitNode(var=tree.var, mid=right.mid, left=_SplitLeaf(merged), right=right.right),
                box_sufficient,
            )
    return _SplitNode(var=tree.var, mid=tree.mid, left=left, right=right)


# }}}


# {{{ CondBoundCert replay


def _split_cond_quotient(prop: Any) -> tuple[list[Any], Any, Fraction] | None:
    """Recognize ``(sum_i |t_i|) / |sum_i t_i| <= K`` or ``(|a| + |b|) / |a + b| <= K``."""
    if not isinstance(prop, Comparison) or prop.operator not in ("<=", "<"):
        return None
    if not isinstance(prop.left, Quotient):
        return None
    rhs = prop.right
    if isinstance(rhs, int) and not isinstance(rhs, bool):
        k_q = Fraction(rhs)
    elif isinstance(rhs, Fraction):
        k_q = rhs
    else:
        return None

    num = prop.left.numerator
    den = prop.left.denominator
    if not isinstance(den, Abs):
        return None
    if isinstance(num, Abs):
        abs_terms = [num.operand]
    elif isinstance(num, Add) and all(isinstance(c, Abs) for c in num.children):
        abs_terms = [c.operand for c in num.children]  # type: ignore[union-attr]
    else:
        return None
    return abs_terms, den.operand, k_q


def _emit_cond_leaf_proof(
    box: Mapping[str, tuple[Fraction, Fraction]],
    goal: Any,
    dialect: DialectKind,
    fmt_fraction: Callable[[Fraction | int, DialectKind], str],
    render_term: Callable[[Any, DialectKind], str],
    as_negated: Callable[[Any], Any | None],
) -> list[str]:
    """Emit a tight leaf-box proof for a cancellation condition-number bound."""
    parts = list(conjuncts(goal))
    emitter = _IntervalLeafEmitter(box, dialect, fmt_fraction, render_term, as_negated)
    lin = "linarith" if dialect == "mathlib-real" else _G0
    zero = fmt_fraction(0, dialect)
    part_hyps: list[str] = []

    for idx, part in enumerate(parts):
        parsed = _split_cond_quotient(part)
        if parsed is None:
            sub_lines = _IntervalLeafEmitter(
                box, dialect, fmt_fraction, render_term, as_negated
            ).emit_goal_proof(part)
            hp = f"hcond_part_{idx}"
            emitter.lines.append(f"have {hp} : {render_term(part, dialect)} := by")
            emitter.lines.extend(f"  {ln}" for ln in sub_lines)
            part_hyps.append(hp)
            continue

        abs_terms, den_inner, k_q = parsed
        term_bounds = [emitter.bound_expr(t) for t in abs_terms]
        den_lo, den_hi = emitter.bound_expr(den_inner)
        if den_lo <= 0 <= den_hi:
            raise UnsupportedTerm(
                f"cancellation denominator {render(den_inner)} contains 0 on sub-box"
            )

        part_s = render_term(part, dialect)
        num_s = render_term(part.left.numerator, dialect)
        den_s = render_term(part.left.denominator, dialect)
        k_s = fmt_fraction(k_q, dialect)
        den_inner_s = render_term(den_inner, dialect)
        all_nonneg = all(lo >= 0 for lo, _ in term_bounds)
        all_nonpos = all(hi <= 0 for _, hi in term_bounds)

        if (all_nonneg or all_nonpos) and k_q >= 1:
            hp = f"hcond_part_{idx}"
            emitter.lines.append(f"have {hp} : {part_s} := by")
            for tidx, t in enumerate(abs_terms):
                t_s = render_term(t, dialect)
                if all_nonneg:
                    emitter.lines.append(f"  have ht_{tidx} : {zero} ≤ {t_s} := by {lin}")
                else:
                    emitter.lines.append(f"  have ht_{tidx} : {t_s} ≤ {zero} := by {lin}")
            if den_lo > 0:
                emitter.lines.append(f"  have hden_pos : {zero} < {den_inner_s} := by {lin}")
            else:
                emitter.lines.append(f"  have hden_neg : {den_inner_s} < {zero} := by {lin}")
            if dialect == "mathlib-real":
                rws = [
                    f"abs_of_nonneg ht_{tidx}" if all_nonneg else f"abs_of_nonpos ht_{tidx}"
                    for tidx in range(len(abs_terms))
                ]
                rws.append("abs_of_pos hden_pos" if den_lo > 0 else "abs_of_neg hden_neg")
                emitter.lines.append(f"  rw [{', '.join(rws)}]")
                pos_expr = den_inner_s if den_lo > 0 else f"-{den_inner_s}"
                emitter.lines.append(f"  have hpos : {zero} < ({pos_expr}) := by linarith")
                emitter.lines.append("  rw [div_le_iff₀ hpos]")
                emitter.lines.append("  linarith")
            else:
                if den_lo > 0:
                    emitter.lines.append(f"  have hden_nn : {zero} ≤ {den_inner_s} := by {_G0}")
                    emitter.lines.append(
                        f"  have hden_abs : {zero} < {den_s} := by "
                        f"simp only [hden_nn, ↓reduceIte]; {_G0}"
                    )
                else:
                    emitter.lines.append(f"  have hden_n : ¬({zero} ≤ {den_inner_s}) := by {_G0}")
                    emitter.lines.append(
                        f"  have hden_abs : {zero} < {den_s} := by "
                        f"simp only [hden_n, ↓reduceIte]; {_G0}"
                    )
                emitter.lines.append(f"  have hnum_le_den : {num_s} ≤ {den_s} := by")
                for tidx, t in enumerate(abs_terms):
                    t_s = render_term(t, dialect)
                    a_s = render_term(Abs(t), dialect)
                    if all_nonneg:
                        emitter.lines.append(
                            f"    have ha_{tidx} : {a_s} = {t_s} := by "
                            f"simp only [ht_{tidx}, ↓reduceIte]"
                        )
                    else:
                        emitter.lines.append(
                            f"    have ha_{tidx} : {a_s} = -{t_s} := by "
                            f"by_cases hc : {zero} ≤ {t_s} <;> simp only [hc, ↓reduceIte] <;> {_G0}"
                        )
                if den_lo > 0:
                    emitter.lines.append(
                        f"    have hd_eq : {den_s} = {den_inner_s} := by "
                        "simp only [hden_nn, ↓reduceIte]"
                    )
                else:
                    emitter.lines.append(
                        f"    have hd_eq : {den_s} = -{den_inner_s} := by "
                        "simp only [hden_n, ↓reduceIte]"
                    )
                emitter.lines.append(f"    {_G0}")
                emitter.lines.append(f"  have hmul_le : {num_s} ≤ {k_s} * {den_s} := by")
                emitter.lines.append(
                    f"    have hw := Rat.mul_nonneg "
                    f"(show {zero} ≤ {k_s} - {fmt_fraction(1, dialect)} by {_G0}) "
                    f"(show {zero} ≤ {den_s} by {_G0})"
                )
                emitter.lines.append(f"    {_G0}")
                sub_div: list[str] = []
                _emit_div_le(
                    sub_div, num_s, den_s, k_s,
                    den_pos_hyp="hden_abs", mul_le_hyp="hmul_le", target_hyp="hfin",
                    dialect=dialect, fmt_fraction=fmt_fraction,
                )
                emitter.lines.extend(f"  {ln}" for ln in sub_div)
                emitter.lines.append("  exact hfin")
            part_hyps.append(hp)
            continue

        # General mixed-sign path: bound each |t_i| and |sum t_i| using _G0 (no grind if-splits).
        num_hi = Fraction(0)
        for tidx, (t, (t_lo, t_hi)) in enumerate(zip(abs_terms, term_bounds, strict=True)):
            t_s = render_term(t, dialect)
            a_s = render_term(Abs(t), dialect)
            if t_lo >= 0:
                a_lo, a_hi = t_lo, t_hi
            elif t_hi <= 0:
                a_lo, a_hi = -t_hi, -t_lo
            else:
                a_lo, a_hi = Fraction(0), max(-t_lo, t_hi)
            num_hi += a_hi
            ha = f"hca_{idx}_{tidx}"
            if dialect == "mathlib-real":
                emitter.lines.append(
                    f"have {ha} : {fmt_fraction(a_lo, dialect)} ≤ {a_s} ∧ "
                    f"{a_s} ≤ {fmt_fraction(a_hi, dialect)} := by"
                )
                emitter.lines.append(f"  by_cases hc : {zero} ≤ {t_s}")
                emitter.lines.append("  · rw [abs_of_nonneg hc]; constructor <;> linarith")
                emitter.lines.append("  · rw [abs_of_neg (by linarith)]; constructor <;> linarith")
            else:
                emitter.lines.append(
                    f"have {ha} : {fmt_fraction(a_lo, dialect)} ≤ {a_s} ∧ "
                    f"{a_s} ≤ {fmt_fraction(a_hi, dialect)} := by"
                )
                if t_lo >= 0:
                    emitter.lines.append(
                        f"  have hsg : {zero} ≤ {t_s} := by {_G0}"
                    )
                    emitter.lines.append(
                        f"  simp only [hsg, ↓reduceIte]; constructor <;> {_G0}"
                    )
                elif t_hi < 0:
                    emitter.lines.append(
                        f"  have hsg : ¬({zero} ≤ {t_s}) := by {_G0}"
                    )
                    emitter.lines.append(
                        f"  simp only [hsg, ↓reduceIte]; constructor <;> {_G0}"
                    )
                else:
                    emitter.lines.append(
                        f"  by_cases hc : {zero} ≤ {t_s} <;> simp only [hc, ↓reduceIte] <;> "
                        f"constructor <;> {_G0}"
                    )

        if den_lo > 0:
            v_lo, v_hi = den_lo, den_hi
        else:
            v_lo, v_hi = -den_hi, -den_lo
        if v_lo <= 0:
            raise UnsupportedTerm("cancellation denominator abs lower bound is not positive")
        if num_hi / v_lo > k_q:
            raise UnsupportedTerm(
                f"sub-box condition upper bound {num_hi / v_lo} exceeds threshold {k_q}"
            )
        hden_abs = f"hcd_{idx}"
        if dialect == "mathlib-real":
            emitter.lines.append(
                f"have {hden_abs} : {fmt_fraction(v_lo, dialect)} ≤ {den_s} ∧ "
                f"{den_s} ≤ {fmt_fraction(v_hi, dialect)} := by"
            )
            emitter.lines.append(f"  by_cases hc : {zero} ≤ {den_inner_s}")
            emitter.lines.append("  · rw [abs_of_nonneg hc]; constructor <;> linarith")
            emitter.lines.append("  · rw [abs_of_neg (by linarith)]; constructor <;> linarith")
        else:
            emitter.lines.append(
                f"have {hden_abs} : {fmt_fraction(v_lo, dialect)} ≤ {den_s} ∧ "
                f"{den_s} ≤ {fmt_fraction(v_hi, dialect)} := by"
            )
            if den_lo > 0:
                emitter.lines.append(f"  have hsg : {zero} ≤ {den_inner_s} := by {_G0}")
                emitter.lines.append(f"  simp only [hsg, ↓reduceIte]; constructor <;> {_G0}")
            else:
                emitter.lines.append(f"  have hsg : ¬({zero} ≤ {den_inner_s}) := by {_G0}")
                emitter.lines.append(f"  simp only [hsg, ↓reduceIte]; constructor <;> {_G0}")

        u_hi = num_hi
        hp = f"hcond_part_{idx}"
        emitter.lines.append(f"have {hp} : {part_s} := by")
        emitter.lines.append(
            f"  have hnum_le : {num_s} ≤ {fmt_fraction(u_hi, dialect)} := by {lin}"
        )
        emitter.lines.append(f"  have hden_pos : {zero} < {den_s} := by {lin}")
        if dialect == "mathlib-real":
            emitter.lines.append(f"  have hmul_le : {num_s} ≤ {k_s} * {den_s} := by linarith")
            emitter.lines.append("  exact (div_le_iff₀ hden_pos).mpr hmul_le")
        else:
            emitter.lines.append(f"  have hmul_le : {num_s} ≤ {k_s} * {den_s} := by")
            emitter.lines.append(
                f"    have h1 : {fmt_fraction(u_hi, dialect)} ≤ "
                f"{k_s} * {fmt_fraction(v_lo, dialect)} := by {_G0}"
            )
            emitter.lines.append(
                f"    have hw := Rat.mul_nonneg (show {zero} ≤ {k_s} by {_G0}) "
                f"(show {zero} ≤ {den_s} - {fmt_fraction(v_lo, dialect)} by {_G0})"
            )
            emitter.lines.append(f"    {_G0}")
            sub_div = []
            _emit_div_le(
                sub_div, num_s, den_s, k_s,
                den_pos_hyp="hden_pos", mul_le_hyp="hmul_le", target_hyp="hfin",
                dialect=dialect, fmt_fraction=fmt_fraction,
            )
            emitter.lines.extend(f"  {ln}" for ln in sub_div)
            emitter.lines.append("  exact hfin")
        part_hyps.append(hp)

    out = list(emitter.lines)
    if len(part_hyps) == 1:
        out.append(f"exact {part_hyps[0]}")
    else:
        for hp in part_hyps[:-1]:
            out.append("constructor")
            out.append(f"· exact {hp}")
        out.append(f"· exact {part_hyps[-1]}")
    return out


def _emit_cond_split_tree(
    tree: _SplitLeaf | _SplitNode,
    goal: Any,
    dialect: DialectKind,
    split_idx: list[int],
    fmt_fraction: Callable[[Fraction | int, DialectKind], str],
    render_term: Callable[[Any, DialectKind], str],
    as_negated: Callable[[Any], Any | None],
) -> list[str]:
    if isinstance(tree, _SplitLeaf):
        return _emit_cond_leaf_proof(
            tree.box, goal, dialect, fmt_fraction, render_term, as_negated
        )
    idx = split_idx[0]
    split_idx[0] += 1
    var_s = lean_identifier(tree.var)
    mid_s = fmt_fraction(tree.mid, dialect)
    lin = "linarith" if dialect == "mathlib-real" else _G0
    left_lines = _emit_cond_split_tree(
        tree.left, goal, dialect, split_idx, fmt_fraction, render_term, as_negated
    )
    right_lines = _emit_cond_split_tree(
        tree.right, goal, dialect, split_idx, fmt_fraction, render_term, as_negated
    )
    out: list[str] = [f"by_cases hsplit_{idx} : {var_s} ≤ {mid_s}"]
    out.append(f"· {left_lines[0]}")
    out.extend(f"  {ln}" for ln in left_lines[1:])
    out.append(f"· have hsplit_{idx}_ge : {mid_s} ≤ {var_s} := by {lin}")
    out.extend(f"  {ln}" for ln in right_lines)
    return out


def _emit_cond_bound_tactic(
    cert: Certificate,
    obligation: Obligation,
    dialect: DialectKind,
    fmt_fraction: Callable[[Fraction | int, DialectKind], str],
    render_term: Callable[[Any, DialectKind], str],
    as_negated: Callable[[Any], Any | None],
) -> str:
    """Emit a Lean 4 proof discharging an ``IntervalCert(scheme='cancellation_cond_bound')``."""
    if not (
        isinstance(cert.proof, Discharge)
        and isinstance(cert.proof.justification, IntervalCert)
    ):
        raise UnsupportedTerm("certificate proof does not contain an IntervalCert")
    icert = cert.proof.justification
    boxes = icert.subdivisions if icert.subdivisions else (icert.bounds,)
    if not boxes or not boxes[0]:
        raise UnsupportedTerm("cancellation IntervalCert contains no variable bounds")

    def _box_ok(box: Mapping[str, tuple[Fraction, Fraction]]) -> bool:
        try:
            _emit_cond_leaf_proof(
                box, obligation.goal, dialect, fmt_fraction, render_term, as_negated
            )
            return True
        except UnsupportedTerm:
            return False

    tree = _prune_split_tree(_build_split_tree(boxes), _box_ok)
    lines = _emit_cond_split_tree(
        tree, obligation.goal, dialect, [0], fmt_fraction, render_term, as_negated
    )
    return "\n".join(lines)


def _collect_add_sites(expr: Any) -> list[Add]:
    sites: list[Add] = []
    seen: set[str] = set()

    def _walk(node: Any) -> None:
        if not isinstance(node, Term):
            return
        for child in node.children():
            _walk(child)
        if isinstance(node, Add) and len(node.children) >= 2:
            key = render(node)
            if key not in seen:
                seen.add(key)
                sites.append(node)

    _walk(expr)
    return sites


def cond_bound_obligation(
    cond_cert: CondBoundCert,
    expr: Any,
    *,
    obligation_id: str | None = None,
    origin: Origin | None = None,
) -> tuple[Obligation, Certificate]:
    """Build a self-contained ProofIR ``(Obligation, Certificate)`` for ``cond_cert``."""
    if not cond_cert.cancellation_free or not cond_cert.is_proved:
        raise ValueError(
            f"cannot build Lean-replayable obligation for non-proved CondBoundCert "
            f"(status={cond_cert.status!r})"
        )
    sites = _collect_add_sites(expr)
    if not sites:
        raise UnsupportedTerm(
            f"expression {render(expr)} has no addition/subtraction sites to bound"
        )

    params = tuple((k, Real) for k in sorted(cond_cert.bounds))
    hyps: list[Any] = []
    for k in sorted(cond_cert.bounds):
        lo, hi = cond_cert.bounds[k]
        v = Var(k)
        hyps.append(Comparison(v, ">=", lo))
        hyps.append(Comparison(v, "<=", hi))

    goal_parts: list[Any] = []
    for site in sites:
        num = Add(tuple(Abs(c) for c in site.children))
        den = Abs(site)
        goal_parts.append(Comparison(Quotient(num, den), "<=", cond_cert.threshold))
    goal: Any = goal_parts[0] if len(goal_parts) == 1 else LogicalAnd(tuple(goal_parts))

    ob_id = obligation_id or f"cond_bound:{cond_cert.expr_str}"
    ob = Obligation(
        id=ob_id,
        params=params,
        hypotheses=tuple(hyps),
        goal=goal,
        origin=origin,
        tags=("cancellation", "conditioning"),
    )
    src_just = (
        cond_cert.certificate.proof.justification
        if isinstance(cond_cert.certificate.proof, Discharge)
        and isinstance(cond_cert.certificate.proof.justification, IntervalCert)
        else IntervalCert(
            bounds=cond_cert.bounds,
            scheme="cancellation_cond_bound",
            error_bound=cond_cert.max_cond_upper,
        )
    )
    cert = Certificate(
        obligation_id=ob.id,
        status=cond_cert.certificate.status,
        evidence_tier=cond_cert.certificate.evidence_tier,
        proof=Discharge(justification=src_just, goal=ob.goal, origin=origin),
        counterexample=None,
        backend=cond_cert.certificate.backend,
        metadata={
            **dict(cond_cert.certificate.metadata),
            "obligation_digest": ob.digest(),
        },
    )
    return ob, cert


# }}}


# {{{ Cancellation-free algebraic rewrite replay


def _collect_quotient_denominators(expr: Any) -> list[tuple[Any, Any]]:
    found: list[tuple[Any, Any]] = []
    seen: set[tuple[str, str]] = set()

    def _walk(node: Any) -> None:
        if not isinstance(node, Term):
            return
        for child in node.children():
            _walk(child)
        if isinstance(node, Quotient):
            key = (render(node.numerator), render(node.denominator))
            if key not in seen:
                seen.add(key)
                found.append((node.numerator, node.denominator))

    _walk(expr)
    return found


def _unary_fn_arg(node: Any, names: tuple[str, ...]) -> tuple[str, Any] | None:
    if isinstance(node, OpaqueCall) and node.symbol.name in names and len(node.arguments) == 1:
        return node.symbol.name, node.arguments[0]
    if (
        isinstance(node, Call)
        and isinstance(node.function, Var)
        and node.function.name in names
        and len(node.parameters) == 1
    ):
        return node.function.name, node.parameters[0]
    return None


def _has_trig_or_sqrt(expr: Any) -> tuple[bool, bool]:
    has_trig = False
    has_sqrt = False

    def _walk(node: Any) -> None:
        nonlocal has_trig, has_sqrt
        if not isinstance(node, Term):
            return
        if isinstance(node, Elementary) and node.function == "sqrt":
            has_sqrt = True
        if _unary_fn_arg(node, ("sin", "cos", "tan", "sinh", "cosh", "tanh")) is not None:
            has_trig = True
        for child in node.children():
            _walk(child)

    _walk(expr)
    return has_trig, has_sqrt


def _collect_sqrt_args(expr: Any) -> list[Any]:
    args: list[Any] = []
    seen: set[str] = set()

    def _walk(node: Any) -> None:
        if not isinstance(node, Term):
            return
        if isinstance(node, Elementary) and node.function == "sqrt":
            key = render(node.argument)
            if key not in seen:
                seen.add(key)
                args.append(node.argument)
        for child in node.children():
            _walk(child)

    _walk(expr)
    return args


def _emit_rat_mul_ne_zero(
    lines: list[str], a_str: str, b_str: str, out_hyp: str, zero: str
) -> None:
    lines.append(f"have {out_hyp} : {a_str} * {b_str} ≠ {zero} := by")
    lines.append("  intro hzero")
    lines.append(f"  by_cases ha0 : {zero} < {a_str}")
    lines.append(f"  · by_cases hb0 : {zero} < {b_str}")
    lines.append(f"    · have := Rat.mul_pos ha0 hb0; {_G0}")
    lines.append(f"    · have := Rat.mul_pos ha0 (show {zero} < -({b_str}) by {_G0}); {_G0}")
    lines.append(f"  · by_cases hb0 : {zero} < {b_str}")
    lines.append(f"    · have := Rat.mul_pos (show {zero} < -({a_str}) by {_G0}) hb0; {_G0}")
    lines.append(
        f"    · have := Rat.mul_pos (show {zero} < -({a_str}) by {_G0}) "
        f"(show {zero} < -({b_str}) by {_G0}); {_G0}"
    )


def _emit_cancellation_rewrite_tactic(
    obligation: Obligation,
    dialect: DialectKind,
    fmt_fraction: Callable[[Fraction | int, DialectKind], str],
    render_term: Callable[[Any, DialectKind], str],
) -> str:
    """Emit a Lean 4 proof for a cancellation-free algebraic rewrite equivalence."""
    goal = obligation.goal
    if not (isinstance(goal, Comparison) and goal.operator == "=="):
        raise UnsupportedTerm("cancellation rewrite replay expects an equality goal")

    has_trig, has_sqrt = _has_trig_or_sqrt(goal)
    quots = _collect_quotient_denominators(goal)
    zero = fmt_fraction(0, dialect)

    if has_trig:
        if dialect != "mathlib-real":
            raise UnsupportedTerm(
                "trigonometric/hyperbolic cancellation rewrite requires Mathlib dialect"
            )
        found_fn: dict[str, Any] = {}
        stack: list[Any] = [goal.left, goal.right]
        while stack:
            cur = stack.pop()
            hit = _unary_fn_arg(cur, ("cos", "sin", "cosh", "sinh"))
            if hit is not None and hit[0] not in found_fn:
                found_fn[hit[0]] = hit[1]
            if isinstance(cur, Term):
                stack.extend(cur.children())

        if "cosh" in found_fn:
            u_s = render_term(found_fn["cosh"], dialect)
            return "\n".join(
                [
                    f"have hhalf : {u_s} = ({u_s} / (2 : ℝ)) + ({u_s} / (2 : ℝ)) := by ring",
                    f"have hcosh_eq : Real.cosh ({u_s}) = "
                    f"(1 : ℝ) + (2 : ℝ) * (Real.sinh ({u_s} / (2 : ℝ))) ^ 2 := by",
                    "  conv_lhs => rw [hhalf, Real.cosh_add]",
                    f"  have hhyp := Real.cosh_sq_sub_sinh_sq ({u_s} / (2 : ℝ))",
                    "  nlinarith",
                    f"have hhyp_u := Real.cosh_sq_sub_sinh_sq ({u_s})",
                    "first | linarith | nlinarith",
                ]
            )
        if "cos" in found_fn:
            u_s = render_term(found_fn["cos"], dialect)
            return "\n".join(
                [
                    f"have hhalf : {u_s} = (2 : ℝ) * ({u_s} / (2 : ℝ)) := by ring",
                    f"have hcos_eq : Real.cos ({u_s}) = "
                    f"(1 : ℝ) - (2 : ℝ) * (Real.sin ({u_s} / (2 : ℝ))) ^ 2 := by",
                    "  conv_lhs => rw [hhalf, Real.cos_two_mul']",
                    f"  have hpy_h := Real.sin_sq_add_cos_sq ({u_s} / (2 : ℝ))",
                    "  linarith",
                    f"have hpy := Real.sin_sq_add_cos_sq ({u_s})",
                    "first | linarith | nlinarith",
                ]
            )
        raise UnsupportedTerm(
            "cannot locate cos(...)/cosh(...) subterm for trig/hyperbolic rewrite replay"
        )

    if has_sqrt:
        if dialect != "mathlib-real":
            raise UnsupportedTerm("sqrt rationalization rewrite requires Mathlib dialect")
        sqrt_args = _collect_sqrt_args(goal)
        lines: list[str] = []
        sq_hyps: list[str] = []
        for idx, arg in enumerate(sqrt_args):
            a_s = render_term(arg, dialect)
            lines.append(f"have harg_nn_{idx} : (0 : ℝ) ≤ {a_s} := by linarith")
            lines.append(
                f"have hsq_{idx} : (Real.sqrt {a_s}) ^ 2 = {a_s} := Real.sq_sqrt harg_nn_{idx}"
            )
            sq_hyps.append(f"hsq_{idx}")
        if isinstance(goal.right, Quotient):
            den_s = render_term(goal.right.denominator, dialect)
            lhs_s = render_term(goal.left, dialect)
            pos_tries = " | ".join(
                f"(have hpos_{idx} : (0 : ℝ) < {render_term(a, dialect)} := by linarith; "
                "positivity)"
                for idx, a in enumerate(sqrt_args)
            )
            lines.append(
                f"have hden_ne : {den_s} ≠ (0 : ℝ) := by "
                f"first | positivity | {pos_tries} | (exact ne_of_gt (by linarith)) | linarith"
            )
            lines.append("rw [eq_div_iff hden_ne]")
            sq_first_two = sq_hyps[:2]
            lines.append(
                f"have hexp : ({lhs_s}) * ({den_s}) = "
                + " - ".join(f"(Real.sqrt {render_term(a, dialect)}) ^ 2" for a in sqrt_args[:2])
                + " := by first | ring | (ring_nf; ring)"
            )
            lines.append(f"rw [hexp, {', '.join(sq_first_two)}]")
            lines.append("try ring")
        else:
            lines.append(f"field_simp; nlinarith [{', '.join(sq_hyps)}]")
        return "\n".join(lines)

    if quots:
        if dialect == "mathlib-real":
            lines = []
            for idx, (_n, d) in enumerate(quots):
                d_s = render_term(d, dialect)
                lines.append(
                    f"have hd_ne_{idx} : {d_s} ≠ (0 : ℝ) := by first | positivity | grind | aesop"
                )
            lines.append("field_simp")
            lines.append("ring")
            return "\n".join(lines)

        lines = []
        den_strs: list[str] = []
        den_ne_hyps: list[str] = []
        seen_dens: set[str] = set()
        for idx, (num_t, den_t) in enumerate(quots):
            n_s = render_term(num_t, dialect)
            d_s = render_term(den_t, dialect)
            if d_s not in seen_dens:
                seen_dens.add(d_s)
                hne = f"hd_ne_{len(den_strs)}"
                if isinstance(den_t, Product) and len(den_t.children) == 2:
                    c0 = render_term(den_t.children[0], dialect)
                    c1 = render_term(den_t.children[1], dialect)
                    lines.append(f"have {hne}_0 : {c0} ≠ {zero} := by {_G0}")
                    lines.append(f"have {hne}_1 : {c1} ≠ {zero} := by {_G0}")
                    _emit_rat_mul_ne_zero(lines, c0, c1, hne, zero)
                else:
                    lines.append(f"have {hne} : {d_s} ≠ {zero} := by {_G0}")
                den_strs.append(d_s)
                den_ne_hyps.append(hne)
            ref_hne = den_ne_hyps[den_strs.index(d_s)]
            lines.append(f"have hcan_{idx} := Rat.div_mul_cancel {ref_hne} (a := {n_s})")

        prod_str = den_strs[0]
        for idx in range(1, len(den_strs)):
            next_ne = f"hprod_ne_{idx}"
            _emit_rat_mul_ne_zero(lines, prod_str, den_strs[idx], next_ne, zero)
            prod_str = f"({prod_str} * {den_strs[idx]})"

        lhs_s = render_term(goal.left, dialect)
        rhs_s = render_term(goal.right, dialect)
        diff_s = f"({lhs_s} - {rhs_s})"
        lines.append(f"have hdiff_zero : {diff_s} * {prod_str} = {zero} := by grind")
        lines.append(f"by_cases heq : {lhs_s} = {rhs_s}")
        lines.append("· exact heq")
        lines.append(f"· by_cases h1 : {zero} < {diff_s}")
        lines.append(f"  · by_cases h2 : {zero} < {prod_str}")
        lines.append(f"    · have := Rat.mul_pos h1 h2; {_G0}")
        lines.append(f"    · have := Rat.mul_pos h1 (show {zero} < -{prod_str} by {_G0}); {_G0}")
        lines.append(f"  · by_cases h2 : {zero} < {prod_str}")
        lines.append(f"    · have := Rat.mul_pos (show {zero} < -{diff_s} by {_G0}) h2; {_G0}")
        lines.append(
            f"    · have := Rat.mul_pos (show {zero} < -{diff_s} by {_G0}) "
            f"(show {zero} < -{prod_str} by {_G0}); {_G0}"
        )
        return "\n".join(lines)

    return "ring" if dialect == "mathlib-real" else "grind"


# }}}
