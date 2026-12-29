"""Interval ``IntervalCert`` -> Lean 4 subdivision and bilinear-enclosure emitter."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Literal

from lanky.backends.lean._replay_transcendentals import emit_transcendental_leaf_bound
from lanky.backends.lean.printer import UnsupportedTerm, lean_identifier
from lanky.intervals.core import Interval, _bounds
from lanky.ir.errors import exact_reading
from lanky.ir.eval import evaluate
from lanky.ir.nodes import (
    Abs,
    Add,
    Comparison,
    Elementary,
    LogicalAnd,
    OpaqueCall,
    Power,
    Product,
    Quotient,
    TermKey,
    Var,
)
from lanky.ir.pretty import conjuncts, render
from lanky.proof_ir.types import Certificate, Discharge, IntervalCert, Obligation

DialectKind = Literal["core-int", "core-rat", "mathlib-real"]

__all__ = ["_emit_interval_tactic"]


@dataclass(frozen=True)
class _SplitLeaf:
    box: Mapping[str, tuple[Fraction, Fraction]]


@dataclass(frozen=True)
class _SplitNode:
    var: str
    mid: Fraction
    left: _SplitTree
    right: _SplitTree


_SplitTree = _SplitLeaf | _SplitNode


def _build_split_tree(
    boxes: Sequence[Mapping[str, tuple[Fraction, Fraction]]],
) -> _SplitTree:
    """Reconstruct a balanced binary guillotine split tree from ``IntervalCert.subdivisions``."""
    if len(boxes) == 1:
        return _SplitLeaf(boxes[0])
    var_names = sorted(boxes[0].keys())
    _Box = Mapping[str, tuple[Fraction, Fraction]]
    best: tuple[int, str, Fraction, list[_Box], list[_Box]] | None = None
    for var in var_names:
        candidates = sorted({b[var][1] for b in boxes} | {b[var][0] for b in boxes})
        for mid in candidates[1:-1]:
            left = [b for b in boxes if b[var][1] <= mid]
            right = [b for b in boxes if b[var][0] >= mid]
            if left and right and len(left) + len(right) == len(boxes):
                imbalance = abs(len(left) - len(right))
                if best is None or imbalance < best[0]:
                    best = (imbalance, var, mid, left, right)
                    if imbalance <= 1:
                        break
        if best is not None and best[0] <= 1:
            break
    if best is not None:
        _, var, mid, left, right = best
        return _SplitNode(
            var=var,
            mid=mid,
            left=_build_split_tree(left),
            right=_build_split_tree(right),
        )
    raise UnsupportedTerm(
        f"cannot reconstruct axis-aligned split tree from {len(boxes)} interval subdivisions"
    )


class _IntervalLeafEmitter:
    """Bottom-up exact interval enclosure witness emitter for one leaf sub-box."""

    def __init__(
        self,
        box: Mapping[str, tuple[Fraction, Fraction]],
        dialect_kind: DialectKind,
        fmt_fraction: Callable[[Fraction | int, DialectKind], str],
        render_term: Callable[[Any, DialectKind], str],
        as_negated: Callable[[Any], Any | None],
    ) -> None:
        self.box = box
        self.dialect = dialect_kind
        self._fmt_fraction = fmt_fraction
        self._render_term = render_term
        self._as_negated = as_negated
        self.lines: list[str] = []
        self._cache: dict[TermKey, tuple[Fraction, Fraction]] = {}
        self._counter = 0

    def _fresh(self, stem: str) -> str:
        name = f"{stem}_{self._counter}"
        self._counter += 1
        return name

    def _lit(self, q: Fraction | int) -> str:
        return self._fmt_fraction(q, self.dialect)

    def _lin(self) -> str:
        return "linarith" if self.dialect == "mathlib-real" else "grind"

    def _mul_nonneg(self) -> str:
        if self.dialect == "core-int":
            return "Int.mul_nonneg"
        if self.dialect == "core-rat":
            return "Rat.mul_nonneg"
        return "mul_nonneg"

    def _mul_pos(self) -> str:
        if self.dialect == "core-int":
            return "Int.mul_pos"
        if self.dialect == "core-rat":
            return "Rat.mul_pos"
        return "mul_pos"

    def _div_mul_cancel(self) -> str:
        return "div_mul_cancel₀" if self.dialect == "mathlib-real" else "Rat.div_mul_cancel"

    def _ring(self) -> str:
        return "ring" if self.dialect == "mathlib-real" else "grind"

    def _emit_bilinear_bound(
        self,
        u_str: str,
        v_str: str,
        prod_str: str,
        a: Fraction,
        b: Fraction,
        c: Fraction,
        d: Fraction,
    ) -> tuple[Fraction, Fraction]:
        corners = (a * c, a * d, b * c, b * d)
        lo = min(corners)
        hi = max(corners)
        lin = self._lin()
        zero = self._lit(0)
        if a == b or c == d:
            hb = self._fresh("hmul")
            self.lines.append(
                f"have {hb} : {self._lit(lo)} ≤ {prod_str} ∧ {prod_str} ≤ {self._lit(hi)} := "
                f"by constructor <;> {lin}"
            )
            return lo, hi

        mn = self._mul_nonneg()
        ring = self._ring()
        a_s, b_s, c_s, d_s = self._lit(a), self._lit(b), self._lit(c), self._lit(d)
        lo_s, hi_s = self._lit(lo), self._lit(hi)
        w00 = self._fresh("hw00")
        w01 = self._fresh("hw01")
        w10 = self._fresh("hw10")
        w11 = self._fresh("hw11")
        self.lines.append(
            f"have {w00} : {zero} ≤ ({b_s} - {u_str}) * ({d_s} - {v_str}) := "
            f"{mn} (by {lin}) (by {lin})"
        )
        self.lines.append(
            f"have {w01} : {zero} ≤ ({b_s} - {u_str}) * ({v_str} - {c_s}) := "
            f"{mn} (by {lin}) (by {lin})"
        )
        self.lines.append(
            f"have {w10} : {zero} ≤ ({u_str} - {a_s}) * ({d_s} - {v_str}) := "
            f"{mn} (by {lin}) (by {lin})"
        )
        self.lines.append(
            f"have {w11} : {zero} ≤ ({u_str} - {a_s}) * ({v_str} - {c_s}) := "
            f"{mn} (by {lin}) (by {lin})"
        )
        scale = (b - a) * (d - c)
        scale_s = self._lit(scale)
        lo_terms = [
            f"(({b_s} - {u_str}) * ({d_s} - {v_str})) * {self._lit(a * c - lo)}",
            f"(({b_s} - {u_str}) * ({v_str} - {c_s})) * {self._lit(a * d - lo)}",
            f"(({u_str} - {a_s}) * ({d_s} - {v_str})) * {self._lit(b * c - lo)}",
            f"(({u_str} - {a_s}) * ({v_str} - {c_s})) * {self._lit(b * d - lo)}",
        ]
        hi_terms = [
            f"(({b_s} - {u_str}) * ({d_s} - {v_str})) * {self._lit(hi - a * c)}",
            f"(({b_s} - {u_str}) * ({v_str} - {c_s})) * {self._lit(hi - a * d)}",
            f"(({u_str} - {a_s}) * ({d_s} - {v_str})) * {self._lit(hi - b * c)}",
            f"(({u_str} - {a_s}) * ({v_str} - {c_s})) * {self._lit(hi - b * d)}",
        ]
        hlo_id = self._fresh("hlo_id")
        hhi_id = self._fresh("hhi_id")
        self.lines.append(
            f"have {hlo_id} : {scale_s} * ({prod_str} - {lo_s}) = {' + '.join(lo_terms)} := "
            f"by {ring}"
        )
        self.lines.append(
            f"have {hhi_id} : {scale_s} * ({hi_s} - {prod_str}) = {' + '.join(hi_terms)} := "
            f"by {ring}"
        )
        hb = self._fresh("hmul")
        self.lines.append(
            f"have {hb} : {lo_s} ≤ {prod_str} ∧ {prod_str} ≤ {hi_s} := by constructor <;> {lin}"
        )
        return lo, hi

    def _emit_square_bound(
        self, u_str: str, sq_str: str, a: Fraction, b: Fraction
    ) -> tuple[Fraction, Fraction]:
        zero = self._lit(0)
        lin = self._lin()
        mn = self._mul_nonneg()
        ring = self._ring()
        if a == b:
            lo = hi = a * a
            hb = self._fresh("hsq_bnd")
            self.lines.append(
                f"have {hb} : {self._lit(lo)} ≤ {sq_str} ∧ {sq_str} ≤ {self._lit(hi)} := "
                f"by constructor <;> {lin}"
            )
            return lo, hi
        if a >= 0:
            lo, hi = a * a, b * b
            a_s, b_s = self._lit(a), self._lit(b)
            wlo = self._fresh("hsq_lo_w")
            whi = self._fresh("hsq_hi_w")
            idlo = self._fresh("hsq_lo_id")
            idhi = self._fresh("hsq_hi_id")
            hb = self._fresh("hsq_bnd")
            self.lines.append(
                f"have {wlo} : {zero} ≤ ({u_str} - {a_s}) * ({u_str} + {a_s}) := "
                f"{mn} (by {lin}) (by {lin})"
            )
            self.lines.append(
                f"have {whi} : {zero} ≤ ({b_s} - {u_str}) * ({b_s} + {u_str}) := "
                f"{mn} (by {lin}) (by {lin})"
            )
            self.lines.append(
                f"have {idlo} : {sq_str} - {self._lit(lo)} = "
                f"({u_str} - {a_s}) * ({u_str} + {a_s}) := by {ring}"
            )
            self.lines.append(
                f"have {idhi} : {self._lit(hi)} - {sq_str} = "
                f"({b_s} - {u_str}) * ({b_s} + {u_str}) := by {ring}"
            )
            self.lines.append(
                f"have {hb} : {self._lit(lo)} ≤ {sq_str} ∧ {sq_str} ≤ {self._lit(hi)} := "
                f"by constructor <;> {lin}"
            )
            return lo, hi
        if b <= 0:
            lo, hi = b * b, a * a
            na_s, nb_s = self._lit(-a), self._lit(-b)
            wlo = self._fresh("hsq_lo_w")
            whi = self._fresh("hsq_hi_w")
            idlo = self._fresh("hsq_lo_id")
            idhi = self._fresh("hsq_hi_id")
            hb = self._fresh("hsq_bnd")
            self.lines.append(
                f"have {wlo} : {zero} ≤ (-{u_str} - {nb_s}) * (-{u_str} + {nb_s}) := "
                f"{mn} (by {lin}) (by {lin})"
            )
            self.lines.append(
                f"have {whi} : {zero} ≤ ({na_s} + {u_str}) * ({na_s} - {u_str}) := "
                f"{mn} (by {lin}) (by {lin})"
            )
            self.lines.append(
                f"have {idlo} : {sq_str} - {self._lit(lo)} = "
                f"(-{u_str} - {nb_s}) * (-{u_str} + {nb_s}) := by {ring}"
            )
            self.lines.append(
                f"have {idhi} : {self._lit(hi)} - {sq_str} = "
                f"({na_s} + {u_str}) * ({na_s} - {u_str}) := by {ring}"
            )
            self.lines.append(
                f"have {hb} : {self._lit(lo)} ≤ {sq_str} ∧ {sq_str} ≤ {self._lit(hi)} := "
                f"by constructor <;> {lin}"
            )
            return lo, hi
        hi_mag = max(-a, b)
        lo = Fraction(0)
        hi = hi_mag * hi_mag
        hsq_lo = self._fresh("hsq_lo")
        if self.dialect == "mathlib-real":
            self.lines.append(f"have {hsq_lo} : {zero} ≤ {sq_str} := by")
            self.lines.append(f"  have hrew : {sq_str} = {u_str} * {u_str} := by ring")
            self.lines.append("  rw [hrew]")
            self.lines.append(f"  exact mul_self_nonneg {u_str}")
        else:
            hs = self._fresh("hsgn")
            self.lines.append(f"have {hsq_lo} : {zero} ≤ {sq_str} := by")
            self.lines.append(f"  by_cases {hs} : {zero} ≤ {u_str}")
            self.lines.append(f"  · have hpos_sq := {mn} {hs} {hs}")
            self.lines.append(f"    {lin}")
            self.lines.append(f"  · have hneg : {zero} ≤ -{u_str} := by {lin}")
            self.lines.append(f"    have hneg_sq := {mn} hneg hneg")
            self.lines.append(f"    {lin}")
        m_s = self._lit(hi_mag)
        hw = self._fresh("hsq_hi_w")
        hid = self._fresh("hsq_hi_id")
        hsq_hi = self._fresh("hsq_hi")
        self.lines.append(
            f"have {hw} : {zero} ≤ ({m_s} - {u_str}) * ({m_s} + {u_str}) := "
            f"{mn} (by {lin}) (by {lin})"
        )
        self.lines.append(
            f"have {hid} : {self._lit(hi)} - {sq_str} = ({m_s} - {u_str}) * ({m_s} + {u_str}) := "
            f"by {ring}"
        )
        self.lines.append(f"have {hsq_hi} : {sq_str} ≤ {self._lit(hi)} := by {lin}")
        return lo, hi

    def bound_expr(self, expr: Any) -> tuple[Fraction, Fraction]:
        """Compute exact interval ``(lo, hi)`` for ``expr`` and emit Lean proof witnesses."""
        if isinstance(expr, int) and not isinstance(expr, bool):
            q = Fraction(expr)
            return q, q
        if isinstance(expr, Fraction):
            return expr, expr
        if isinstance(expr, float):
            q = Fraction(expr)
            return q, q
        if isinstance(expr, Var):
            if expr.name not in self.box:
                raise UnsupportedTerm(f"variable {expr.name!r} missing from interval box")
            return self.box[expr.name]

        key = TermKey(expr)
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        result = self._bound_compound(expr)
        self._cache[key] = result
        return result

    def _bound_compound(self, expr: Any) -> tuple[Fraction, Fraction]:
        lin = self._lin()
        if isinstance(expr, Add):
            lo = Fraction(0)
            hi = Fraction(0)
            for child in expr.children:
                c_lo, c_hi = self.bound_expr(child)
                lo += c_lo
                hi += c_hi
            e_s = self._render_term(expr, self.dialect)
            hb = self._fresh("hadd")
            self.lines.append(
                f"have {hb} : {self._lit(lo)} ≤ {e_s} ∧ {e_s} ≤ {self._lit(hi)} := "
                f"by constructor <;> {lin}"
            )
            return lo, hi

        if isinstance(expr, Product):
            neg = self._as_negated(expr)
            if neg is not None:
                c_lo, c_hi = self.bound_expr(neg)
                lo, hi = -c_hi, -c_lo
                e_s = self._render_term(expr, self.dialect)
                hb = self._fresh("hneg")
                self.lines.append(
                    f"have {hb} : {self._lit(lo)} ≤ {e_s} ∧ {e_s} ≤ {self._lit(hi)} := "
                    f"by constructor <;> {lin}"
                )
                return lo, hi
            if not expr.children:
                return Fraction(1), Fraction(1)
            acc_expr = expr.children[0]
            acc_lo, acc_hi = self.bound_expr(acc_expr)
            acc_str = self._render_term(acc_expr, self.dialect)
            for child in expr.children[1:]:
                c_lo, c_hi = self.bound_expr(child)
                c_str = self._render_term(child, self.dialect)
                prod_str = f"({acc_str} * {c_str})"
                acc_lo, acc_hi = self._emit_bilinear_bound(
                    acc_str, c_str, prod_str, acc_lo, acc_hi, c_lo, c_hi
                )
                acc_str = prod_str
            return acc_lo, acc_hi

        if isinstance(expr, Power):
            return self._bound_power(expr)

        if isinstance(expr, Quotient):
            return self._bound_quotient(expr)

        if isinstance(expr, Abs):
            return self._bound_abs(expr)

        if isinstance(expr, (Elementary, OpaqueCall)):
            return emit_transcendental_leaf_bound(self, expr)

        raise UnsupportedTerm(
            f"interval Lean replay does not support {type(expr).__name__} ({render(expr)})"
        )

    def _bound_power(self, expr: Power) -> tuple[Fraction, Fraction]:
        lin = self._lin()
        ring = self._ring()
        exp = expr.exponent
        if isinstance(exp, Fraction) and exp.denominator == 1:
            exp = int(exp.numerator)
        if not (isinstance(exp, int) and not isinstance(exp, bool) and exp >= 0):
            raise UnsupportedTerm(
                f"interval replay requires nonnegative integer power, got {exp!r}"
            )
        base_lo, base_hi = self.bound_expr(expr.base)
        base_str = self._render_term(expr.base, self.dialect)
        pow_str = self._render_term(expr, self.dialect)
        if exp == 0:
            hb = self._fresh("hpow0")
            self.lines.append(f"have {hb} : {pow_str} = {self._lit(1)} := by {ring}")
            return Fraction(1), Fraction(1)
        if exp == 1:
            hb = self._fresh("hpow1")
            self.lines.append(f"have {hb} : {pow_str} = {base_str} := by {ring}")
            return base_lo, base_hi
        if exp == 2:
            hpow_eq = self._fresh("hpow2")
            self.lines.append(
                f"have {hpow_eq} : {pow_str} = ({base_str} * {base_str}) := by {ring}"
            )
            lo, hi = self._emit_square_bound(
                base_str, f"({base_str} * {base_str})", base_lo, base_hi
            )
            hb = self._fresh("hpow_bnd")
            self.lines.append(
                f"have {hb} : {self._lit(lo)} ≤ {pow_str} ∧ {pow_str} ≤ {self._lit(hi)} := "
                f"by constructor <;> {lin}"
            )
            return lo, hi
        if exp % 2 == 0:
            half_term = Power(expr.base, exp // 2)
            h_lo, h_hi = self.bound_expr(half_term)
            half_str = self._render_term(half_term, self.dialect)
            hpow_eq = self._fresh("hpow_even")
            self.lines.append(
                f"have {hpow_eq} : {pow_str} = ({half_str} * {half_str}) := by {ring}"
            )
            lo, hi = self._emit_square_bound(half_str, f"({half_str} * {half_str})", h_lo, h_hi)
            hb = self._fresh("hpow_bnd")
            self.lines.append(
                f"have {hb} : {self._lit(lo)} ≤ {pow_str} ∧ {pow_str} ≤ {self._lit(hi)} := "
                f"by constructor <;> {lin}"
            )
            return lo, hi
        prev_term = Power(expr.base, exp - 1)
        p_lo, p_hi = self.bound_expr(prev_term)
        prev_str = self._render_term(prev_term, self.dialect)
        hpow_eq = self._fresh("hpow_step")
        self.lines.append(
            f"have {hpow_eq} : {pow_str} = ({prev_str} * {base_str}) := by {ring}"
        )
        lo, hi = self._emit_bilinear_bound(
            prev_str, base_str, f"({prev_str} * {base_str})", p_lo, p_hi, base_lo, base_hi
        )
        hb = self._fresh("hpow_bnd")
        self.lines.append(
            f"have {hb} : {self._lit(lo)} ≤ {pow_str} ∧ {pow_str} ≤ {self._lit(hi)} := "
            f"by constructor <;> {lin}"
        )
        return lo, hi

    def _bound_quotient(self, expr: Quotient) -> tuple[Fraction, Fraction]:
        if self.dialect == "core-int":
            raise UnsupportedTerm(
                "Quotient interval replay requires rational or Mathlib dialect"
            )
        lin = self._lin()
        u_lo, u_hi = self.bound_expr(expr.numerator)
        v_lo, v_hi = self.bound_expr(expr.denominator)
        if v_lo <= 0 <= v_hi:
            raise UnsupportedTerm("interval divisor contains 0 in leaf sub-box")
        u_s = self._render_term(expr.numerator, self.dialect)
        v_s = self._render_term(expr.denominator, self.dialect)
        q_s = self._render_term(expr, self.dialect)
        corners = (u_lo / v_lo, u_lo / v_hi, u_hi / v_lo, u_hi / v_hi)
        lo, hi = min(corners), max(corners)
        lo_s, hi_s = self._lit(lo), self._lit(hi)
        zero = self._lit(0)
        mp = self._mul_pos()
        cancel = self._div_mul_cancel()
        hne = self._fresh("hv_ne")
        hcan = self._fresh("hdiv_cancel")
        self.lines.append(f"have {hne} : {v_s} ≠ {zero} := by {lin}")
        self.lines.append(f"have {hcan} : {q_s} * {v_s} = {u_s} := {cancel} {hne}")
        pos_factor = v_s if v_lo > 0 else f"(-{v_s})"
        hlo_m = self._fresh("hdiv_lo_m")
        hhi_m = self._fresh("hdiv_hi_m")
        hlo = self._fresh("hdiv_lo")
        hhi = self._fresh("hdiv_hi")
        if v_lo > 0:
            self.lines.append(f"have {hlo_m} : {lo_s} * {v_s} ≤ {u_s} := by {lin}")
            self.lines.append(f"have {hhi_m} : {u_s} ≤ {hi_s} * {v_s} := by {lin}")
        else:
            self.lines.append(f"have {hlo_m} : {u_s} ≤ {lo_s} * {v_s} := by {lin}")
            self.lines.append(f"have {hhi_m} : {hi_s} * {v_s} ≤ {u_s} := by {lin}")
        self.lines.append(f"have {hlo} : {lo_s} ≤ {q_s} := by")
        self.lines.append(f"  by_cases hc : {lo_s} ≤ {q_s}")
        self.lines.append("  · exact hc")
        self.lines.append(
            f"  · have hpos : {zero} < ({lo_s} - {q_s}) * {pos_factor} := "
            f"{mp} (by {lin}) (by {lin})"
        )
        self.lines.append(f"    {lin}")
        self.lines.append(f"have {hhi} : {q_s} ≤ {hi_s} := by")
        self.lines.append(f"  by_cases hc : {q_s} ≤ {hi_s}")
        self.lines.append("  · exact hc")
        self.lines.append(
            f"  · have hpos : {zero} < ({q_s} - {hi_s}) * {pos_factor} := "
            f"{mp} (by {lin}) (by {lin})"
        )
        self.lines.append(f"    {lin}")
        return lo, hi

    def _bound_abs(self, expr: Abs) -> tuple[Fraction, Fraction]:
        lin = self._lin()
        u_lo, u_hi = self.bound_expr(expr.operand)
        if u_lo >= 0:
            lo, hi = u_lo, u_hi
        elif u_hi <= 0:
            lo, hi = -u_hi, -u_lo
        else:
            lo, hi = Fraction(0), max(-u_lo, u_hi)
        u_s = self._render_term(expr.operand, self.dialect)
        a_s = self._render_term(expr, self.dialect)
        zero = self._lit(0)
        hb = self._fresh("habs")
        self.lines.append(
            f"have {hb} : {self._lit(lo)} ≤ {a_s} ∧ {a_s} ≤ {self._lit(hi)} := by"
        )
        self.lines.append(f"  by_cases hc : {zero} ≤ {u_s}")
        if self.dialect == "mathlib-real":
            self.lines.append("  · rw [abs_of_nonneg hc]")
            self.lines.append(f"    constructor <;> {lin}")
            self.lines.append(f"  · rw [abs_of_neg (by {lin})]")
            self.lines.append(f"    constructor <;> {lin}")
        else:
            self.lines.append("  · simp only [hc, ↓reduceIte]")
            self.lines.append(f"    constructor <;> {lin}")
            self.lines.append("  · simp only [hc, ↓reduceIte]")
            self.lines.append(f"    constructor <;> {lin}")
        return lo, hi

    def emit_goal_proof(self, goal: Any) -> list[str]:
        """Emit Lean tactic lines proving ``goal`` on ``self.box``."""
        if isinstance(goal, LogicalAnd):
            parts = list(conjuncts(goal))
            for part in parts:
                self._collect_goal_bounds(part)
            lin = self._lin()
            if len(parts) == 1:
                self.lines.append(lin)
                return list(self.lines)
            out = list(self.lines)
            for _idx in range(len(parts) - 1):
                out.append("constructor")
                out.append(f"· {lin}")
            out.append(f"· {lin}")
            return out
        self._collect_goal_bounds(goal)
        self.lines.append(self._lin())
        return list(self.lines)

    def _collect_goal_bounds(self, prop: Any) -> None:
        if isinstance(prop, Comparison):
            self.bound_expr(prop.left)
            self.bound_expr(prop.right)
            env = {
                name: (lo if lo == hi else Interval(lo, hi))
                for name, (lo, hi) in self.box.items()
            }
            with exact_reading():
                diff_val = evaluate(prop.left - prop.right, env)
            _bounds(diff_val)
            return
        raise UnsupportedTerm(
            "interval Lean replay expects comparison or conjunction goal, "
            f"got {type(prop).__name__}"
        )


def _emit_split_tree(
    tree: _SplitTree,
    goal: Any,
    dialect_kind: DialectKind,
    split_idx: list[int],
    fmt_fraction: Callable[[Fraction | int, DialectKind], str],
    render_term: Callable[[Any, DialectKind], str],
    as_negated: Callable[[Any], Any | None],
) -> list[str]:
    if isinstance(tree, _SplitLeaf):
        emitter = _IntervalLeafEmitter(
            tree.box, dialect_kind, fmt_fraction, render_term, as_negated
        )
        return emitter.emit_goal_proof(goal)

    idx = split_idx[0]
    split_idx[0] += 1
    var_s = lean_identifier(tree.var)
    mid_s = fmt_fraction(tree.mid, dialect_kind)
    lin = "linarith" if dialect_kind == "mathlib-real" else "grind"
    left_lines = _emit_split_tree(
        tree.left, goal, dialect_kind, split_idx, fmt_fraction, render_term, as_negated
    )
    right_lines = _emit_split_tree(
        tree.right, goal, dialect_kind, split_idx, fmt_fraction, render_term, as_negated
    )

    out: list[str] = [f"by_cases hsplit_{idx} : {var_s} ≤ {mid_s}"]
    out.append(f"· {left_lines[0]}")
    out.extend(f"  {line}" for line in left_lines[1:])
    out.append(f"· have hsplit_{idx}_ge : {mid_s} ≤ {var_s} := by {lin}")
    out.extend(f"  {line}" for line in right_lines)
    return out


def _emit_interval_tactic(
    cert: Certificate,
    obligation: Obligation,
    dialect_kind: DialectKind,
    fmt_fraction: Callable[[Fraction | int, DialectKind], str],
    render_term: Callable[[Any, DialectKind], str],
    as_negated: Callable[[Any], Any | None],
) -> str:
    if not (
        isinstance(cert.proof, Discharge)
        and isinstance(cert.proof.justification, IntervalCert)
    ):
        raise UnsupportedTerm("certificate proof does not contain an IntervalCert")
    icert = cert.proof.justification
    boxes = icert.subdivisions if icert.subdivisions else (icert.bounds,)
    if not boxes or not boxes[0]:
        raise UnsupportedTerm("IntervalCert contains no variable bounds for Lean replay")
    tree = _build_split_tree(boxes)
    lines = _emit_split_tree(
        tree, obligation.goal, dialect_kind, [0], fmt_fraction, render_term, as_negated
    )
    return "\n".join(lines)
