"""Higham FP64/FP32 forward rounding error ``RoundingCert`` -> Lean 4 proof replay.

Emits self-contained, zero-``sorry``, zero-custom-``axiom`` Lean 4 tactic scripts
for both core Lean 4 (``core-rat``, zero Mathlib) and Mathlib (``mathlib-real``,
over ``ℝ``), covering:

* Higham ``gamma_n = n * u / (1 - n * u)`` well-definedness & monotonicity,
* Concrete FP64 / FP32 exact rational ``gamma_n`` upper bounds (e.g. ``n = 8, 64, 1024``),
* Single fused / unfused multiply-add rounding steps (``fma_step``),
* Recursive summation (``summation``, Higham Eq. (4.4)),
* Inner / dot product (``dot_product``, Higham Theorem 3.1), and
* Horner polynomial evaluation (``horner``, Higham Theorem 5.1, unfused ``gamma_{2d}``
  and fused ``gamma_d``).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from fractions import Fraction
from typing import Literal

from lanky.backends.lean.printer import UnsupportedTerm
from lanky.proof_ir.types import Certificate, Discharge, Obligation, RoundingCert

DialectKind = Literal["core-int", "core-rat", "mathlib-real"]

__all__ = ["_emit_rounding_tactic"]

_G0 = "grind (ematch := 0) (splits := 0)"


def _rabs(expr: str) -> str:
    """Core-Lean-4 ``Rat`` absolute value spelling matching ``replay.py``."""
    return f"(if (0 : Rat) ≤ {expr} then {expr} else -({expr}))"


def _clear_cmd(names: Sequence[str]) -> str:
    return f"clear {' '.join(names)}; " if names else ""


def _core_rat_helpers(base_clear: Sequence[str] = ()) -> list[str]:
    """Emit compact, fast core-Lean-4 ``Rat`` algebraic & absolute-value helpers."""
    c0 = _clear_cmd(base_clear)
    c1 = _clear_cmd(["habs_nn", *base_clear])
    c2 = _clear_cmd(["habs_add", "habs_nn", *base_clear])
    c3 = _clear_cmd(["habs_mul", "habs_add", "habs_nn", *base_clear])
    c4 = _clear_cmd(["hmul_le", "habs_mul", "habs_add", "habs_nn", *base_clear])
    c5 = _clear_cmd(["hdiv_le", "hmul_le", "habs_mul", "habs_add", "habs_nn", *base_clear])
    return [
        "have habs_nn : ∀ a : Rat, (0 : Rat) ≤ (if (0 : Rat) ≤ a then a else -a) := by",
        f"  {c0}intro a; by_cases h : (0 : Rat) ≤ a <;> simp only [h, ↓reduceIte] <;> {_G0}",
        "have habs_add : ∀ a b : Rat, (if (0 : Rat) ≤ a + b then a + b else -(a + b)) ≤ "
        "(if (0 : Rat) ≤ a then a else -a) + (if (0 : Rat) ≤ b then b else -b) := by",
        f"  {c1}intro a b; by_cases h1 : (0 : Rat) ≤ a <;> by_cases h2 : (0 : Rat) ≤ b "
        f"<;> by_cases h3 : (0 : Rat) ≤ a + b <;> simp only [h1, h2, h3, ↓reduceIte] <;> {_G0}",
        "have habs_mul : ∀ a b : Rat, (if (0 : Rat) ≤ a * b then a * b else -(a * b)) = "
        "(if (0 : Rat) ≤ a then a else -a) * (if (0 : Rat) ≤ b then b else -b) := by",
        f"  {c2}intro a b; by_cases ha : (0 : Rat) ≤ a <;> by_cases hb : (0 : Rat) ≤ b "
        "<;> simp only [ha, hb, ↓reduceIte]",
        "  · have hm := Rat.mul_nonneg ha hb; "
        f"by_cases hab : (0 : Rat) ≤ a * b <;> simp only [hab, ↓reduceIte] <;> {_G0}",
        f"  · have hm := Rat.mul_nonneg ha (show (0 : Rat) ≤ -b by {_G0}); "
        f"by_cases hab : (0 : Rat) ≤ a * b <;> simp only [hab, ↓reduceIte] <;> {_G0}",
        f"  · have hm := Rat.mul_nonneg (show (0 : Rat) ≤ -a by {_G0}) hb; "
        f"by_cases hab : (0 : Rat) ≤ a * b <;> simp only [hab, ↓reduceIte] <;> {_G0}",
        f"  · have hm := Rat.mul_nonneg (show (0 : Rat) ≤ -a by {_G0}) "
        f"(show (0 : Rat) ≤ -b by {_G0}); "
        f"by_cases hab : (0 : Rat) ≤ a * b <;> simp only [hab, ↓reduceIte] <;> {_G0}",
        "have hmul_le : ∀ {a b c d : Rat}, (0 : Rat) ≤ a → a ≤ b → (0 : Rat) ≤ c → c ≤ d → "
        "a * c ≤ b * d := by",
        f"  {c3}intro a b c d ha hab hc hcd",
        f"  have h1 := Rat.mul_nonneg (show (0 : Rat) ≤ b - a by {_G0}) hc",
        f"  have h2 := Rat.mul_nonneg (show (0 : Rat) ≤ b by {_G0}) "
        f"(show (0 : Rat) ≤ d - c by {_G0})",
        f"  {_G0}",
        "have hdiv_le : ∀ {a b c : Rat}, (0 : Rat) < b → a ≤ c * b → a / b ≤ c := by",
        f"  {c4}intro a b c hb hle",
        f"  have hne : b ≠ (0 : Rat) := by {_G0}",
        "  have hc := Rat.div_mul_cancel hne (a := a)",
        "  by_cases h : a / b ≤ c",
        "  · exact h",
        f"  · have hbad := Rat.mul_pos (show (0 : Rat) < a / b - c by {_G0}) hb",
        f"    {_G0}",
        "have hle_div : ∀ {a b c : Rat}, (0 : Rat) < b → c * b ≤ a → c ≤ a / b := by",
        f"  {c5}intro a b c hb hle",
        f"  have hne : b ≠ (0 : Rat) := by {_G0}",
        "  have hc := Rat.div_mul_cancel hne (a := a)",
        "  by_cases h : c ≤ a / b",
        "  · exact h",
        f"  · have hbad := Rat.mul_pos (show (0 : Rat) < c - a / b by {_G0}) hb",
        f"    {_G0}",
    ]


def _core_rat_gamma_step_helpers(
    base_clear: Sequence[str] = (), *, include_2u: bool = True
) -> list[str]:
    """Emit core-Lean-4 ``Rat`` Higham ``gamma_m`` recurrence lemmas."""
    c_step = _clear_cmd(["hdiv_le", "hmul_le", "habs_mul", "habs_add", "habs_nn", *base_clear])
    c_2u = _clear_cmd(
        ["hstep_1", "hdiv_le", "hmul_le", "habs_mul", "habs_add", "habs_nn", *base_clear]
    )
    lines = [
        "have hstep_1 : ∀ (m : Nat) (u : Rat), (0 : Rat) ≤ u → "
        "((m : Rat) + (1 : Rat)) * u < (1 : Rat) → "
        "(((m : Rat) * u) / ((1 : Rat) - (m : Rat) * u)) * ((1 : Rat) + u) + u ≤ "
        "(((m : Rat) + (1 : Rat)) * u) / ((1 : Rat) - ((m : Rat) + (1 : Rat)) * u) := by",
        f"  {c_step}intro m u hu hlt2",
        "  have hm0 : (0 : Rat) ≤ (m : Rat) := Rat.natCast_nonneg",
        "  have hmu : (0 : Rat) ≤ (m : Rat) * u := Rat.mul_nonneg hm0 hu",
        f"  have hlt1 : (m : Rat) * u < (1 : Rat) := by {_G0}",
        f"  have hd1 : (0 : Rat) < (1 : Rat) - (m : Rat) * u := by {_G0}",
        f"  have hd2 : (0 : Rat) < (1 : Rat) - ((m : Rat) + (1 : Rat)) * u := by {_G0}",
        f"  have hne1 : (1 : Rat) - (m : Rat) * u ≠ (0 : Rat) := by {_G0}",
        "  have hc1 := Rat.div_mul_cancel hne1 (a := (m : Rat) * u)",
        "  have hmul1 : ((((m : Rat) * u) / ((1 : Rat) - (m : Rat) * u)) * ((1 : Rat) + u) + u) * "
        f"((1 : Rat) - (m : Rat) * u) = ((m : Rat) + (1 : Rat)) * u := by {_G0}",
        "  apply hle_div hd2",
        f"  have hsq : (0 : Rat) ≤ ((m : Rat) + (1 : Rat)) * (u * u) := "
        f"Rat.mul_nonneg (by {_G0}) (Rat.mul_nonneg hu hu)",
        "  have hid : ((((m : Rat) * u) / ((1 : Rat) - (m : Rat) * u)) * ((1 : Rat) + u) + u) * "
        "((1 : Rat) - ((m : Rat) + (1 : Rat)) * u) * ((1 : Rat) - (m : Rat) * u) = "
        "(((m : Rat) + (1 : Rat)) * u) * ((1 : Rat) - (m : Rat) * u) - "
        f"(((m : Rat) + (1 : Rat)) * (u * u)) := by {_G0}",
        "  by_cases h : ((((m : Rat) * u) / ((1 : Rat) - (m : Rat) * u)) * ((1 : Rat) + u) + u) * "
        "((1 : Rat) - ((m : Rat) + (1 : Rat)) * u) ≤ ((m : Rat) + (1 : Rat)) * u",
        "  · exact h",
        "  · have hbad := Rat.mul_pos (show (0 : Rat) < ((((m : Rat) * u) / "
        "((1 : Rat) - (m : Rat) * u)) * ((1 : Rat) + u) + u) * "
        "((1 : Rat) - ((m : Rat) + (1 : Rat)) * u) - ((m : Rat) + (1 : Rat)) * u "
        f"by {_G0}) hd1",
        f"    {_G0}",
    ]
    if include_2u:
        lines += [
            "have h2u_ge : ∀ (k : Nat) (u : Rat), (0 : Rat) ≤ u → "
            "((k : Rat) + (2 : Rat)) * u < (1 : Rat) → "
            "(2 : Rat) * u + u * u ≤ (((k : Rat) + (2 : Rat)) * u) / "
            "((1 : Rat) - ((k : Rat) + (2 : Rat)) * u) := by",
            f"  {c_2u}intro k u hu hlt",
            f"  have hd : (0 : Rat) < (1 : Rat) - ((k : Rat) + (2 : Rat)) * u := by {_G0}",
            "  apply hle_div hd",
            "  have hk0 : (0 : Rat) ≤ (k : Rat) := Rat.natCast_nonneg",
            "  have h1 := Rat.mul_nonneg hk0 hu",
            f"  have h2 := Rat.mul_nonneg (show (0 : Rat) ≤ (2 : Rat) * (k : Rat) + (3 : Rat) "
            f"by {_G0}) (Rat.mul_nonneg hu hu)",
            f"  have h3 := Rat.mul_nonneg (Rat.mul_nonneg (show (0 : Rat) ≤ (k : Rat) + (2 : Rat) "
            f"by {_G0}) hu) (Rat.mul_nonneg hu hu)",
            "  have hid : (((k : Rat) + (2 : Rat)) * u) - ((2 : Rat) * u + u * u) * "
            "((1 : Rat) - ((k : Rat) + (2 : Rat)) * u) = (k : Rat) * u + "
            "((2 : Rat) * (k : Rat) + (3 : Rat)) * (u * u) + "
            f"(((k : Rat) + (2 : Rat)) * u) * (u * u) := by {_G0}",
            f"  {_G0}",
        ]
    return lines


def _mathlib_gamma_step_helpers() -> list[str]:
    """Emit Mathlib ``ℝ`` Higham ``gamma_m`` recurrence lemmas."""
    return [
        "have hstep_1 : ∀ (m : ℕ) (u : ℝ), 0 ≤ u → ((m : ℝ) + 1) * u < 1 → "
        "(((m : ℝ) * u) / (1 - (m : ℝ) * u)) * (1 + u) + u ≤ "
        "(((m : ℝ) + 1) * u) / (1 - ((m : ℝ) + 1) * u) := by",
        "  intro m u hu hlt2",
        "  have hm0 : (0 : ℝ) ≤ (m : ℝ) := Nat.cast_nonneg m",
        "  have hd1 : (0 : ℝ) < 1 - (m : ℝ) * u := by nlinarith",
        "  have hd2 : (0 : ℝ) < 1 - ((m : ℝ) + 1) * u := by linarith",
        "  rw [le_div_iff₀ hd2]",
        "  have hmul_d1 : ((((m : ℝ) * u) / (1 - (m : ℝ) * u)) * (1 + u) + u) * "
        "(1 - (m : ℝ) * u) = ((m : ℝ) + 1) * u := by",
        "    field_simp [ne_of_gt hd1]; ring",
        "  have hsub : ((((m : ℝ) * u) / (1 - (m : ℝ) * u)) * (1 + u) + u) * "
        "(1 - ((m : ℝ) + 1) * u) * (1 - (m : ℝ) * u) ≤ "
        "(((m : ℝ) + 1) * u) * (1 - (m : ℝ) * u) := by",
        "    have hrew : ((((m : ℝ) * u) / (1 - (m : ℝ) * u)) * (1 + u) + u) * "
        "(1 - ((m : ℝ) + 1) * u) * (1 - (m : ℝ) * u) = "
        "(((m : ℝ) + 1) * u) * (1 - ((m : ℝ) + 1) * u) := by",
        "      linear_combination (1 - ((m : ℝ) + 1) * u) * hmul_d1",
        "    rw [hrew]",
        "    nlinarith [sq_nonneg u, mul_nonneg hm0 (sq_nonneg u)]",
        "  exact le_of_mul_le_mul_right hsub hd1",
        "have h2u_ge : ∀ (k : ℕ) (u : ℝ), 0 ≤ u → ((k : ℝ) + 2) * u < 1 → "
        "2 * u + u * u ≤ (((k : ℝ) + 2) * u) / (1 - ((k : ℝ) + 2) * u) := by",
        "  intro k u hu hlt",
        "  have hk0 : (0 : ℝ) ≤ (k : ℝ) := Nat.cast_nonneg k",
        "  have hd : (0 : ℝ) < 1 - ((k : ℝ) + 2) * u := by linarith",
        "  rw [le_div_iff₀ hd]",
        "  nlinarith [sq_nonneg u, mul_nonneg hk0 hu, mul_nonneg hk0 (sq_nonneg u), "
        "mul_nonneg (mul_nonneg (show (0 : ℝ) ≤ (k : ℝ) + 2 by linarith) hu) (sq_nonneg u)]",
    ]


def _emit_gamma_monotonicity(dialect_kind: DialectKind, hyp_names: Sequence[str]) -> str:
    if dialect_kind == "mathlib-real":
        lines = [
            "have hnu1 : 0 ≤ n1 * u := mul_nonneg (by linarith) (by linarith)",
            "have hdiff_n : 0 ≤ (n2 - n1) * u := mul_nonneg (by linarith) (by linarith)",
            "have hd1 : 0 < 1 - n1 * u := by linarith",
            "have hd2 : 0 < 1 - n2 * u := by linarith",
            "constructor",
            "· exact div_nonneg hnu1 (le_of_lt hd1)",
            "· rw [div_le_div_iff₀ hd1 hd2]",
            "  nlinarith",
        ]
        return "\n".join(lines)

    h_u, h_n1 = hyp_names[0], hyp_names[1]
    lines = [
        f"have hnu1 : (0 : Rat) ≤ n1 * u := Rat.mul_nonneg {h_n1} {h_u}",
        f"have hdiff_n : (0 : Rat) ≤ (n2 - n1) * u := "
        f"Rat.mul_nonneg (show (0 : Rat) ≤ n2 - n1 by {_G0}) {h_u}",
        f"have hd1 : (0 : Rat) < (1 : Rat) - n1 * u := by {_G0}",
        f"have hd2 : (0 : Rat) < (1 : Rat) - n2 * u := by {_G0}",
        f"have hd1_ne : (1 : Rat) - n1 * u ≠ (0 : Rat) := by {_G0}",
        f"have hd2_ne : (1 : Rat) - n2 * u ≠ (0 : Rat) := by {_G0}",
        "have hc1 := Rat.div_mul_cancel hd1_ne (a := n1 * u)",
        "have hc2 := Rat.div_mul_cancel hd2_ne (a := n2 * u)",
        "constructor",
        "· by_cases h : (0 : Rat) ≤ (n1 * u) / ((1 : Rat) - n1 * u)",
        "  · exact h",
        "  · have hbad := Rat.mul_pos (show (0 : Rat) < -((n1 * u) / ((1 : Rat) - n1 * u)) "
        f"by {_G0}) hd1",
        "    have hid : (-((n1 * u) / ((1 : Rat) - n1 * u))) * ((1 : Rat) - n1 * u) = "
        f"-(n1 * u) := by {_G0}",
        f"    {_G0}",
        "· by_cases h : (n1 * u) / ((1 : Rat) - n1 * u) ≤ (n2 * u) / ((1 : Rat) - n2 * u)",
        "  · exact h",
        "  · have hd12 := Rat.mul_pos hd1 hd2",
        "    have hbad := Rat.mul_pos (show (0 : Rat) < (n1 * u) / ((1 : Rat) - n1 * u) - "
        f"(n2 * u) / ((1 : Rat) - n2 * u) by {_G0}) hd12",
        "    have hid : ((n1 * u) / ((1 : Rat) - n1 * u) - (n2 * u) / ((1 : Rat) - n2 * u)) * "
        f"(((1 : Rat) - n1 * u) * ((1 : Rat) - n2 * u)) = -((n2 - n1) * u) := by {_G0}",
        f"    {_G0}",
    ]
    return "\n".join(lines)


def _emit_gamma_bound(
    rcert: RoundingCert,
    dialect_kind: DialectKind,
    fmt_fraction: Callable[[Fraction | int, DialectKind], str],
) -> str:
    if dialect_kind == "mathlib-real":
        return "refine ⟨by norm_num, by norm_num, by norm_num⟩"

    n_lit = fmt_fraction(Fraction(rcert.n), dialect_kind)
    u_lit = fmt_fraction(rcert.u, dialect_kind)
    ub = rcert.upper_bound if rcert.upper_bound is not None else rcert.gamma_n
    assert ub is not None
    ub_lit = fmt_fraction(ub, dialect_kind)
    nu_s = f"({n_lit} * {u_lit})"
    den_s = f"((1 : Rat) - {nu_s})"
    g_s = f"({nu_s} / {den_s})"
    lines = [
        f"have hden_pos : (0 : Rat) < {den_s} := by {_G0}",
        f"have hden_ne : {den_s} ≠ (0 : Rat) := by {_G0}",
        f"have hcan := Rat.div_mul_cancel hden_ne (a := {nu_s})",
        f"refine ⟨by {_G0}, ?_, ?_⟩",
        f"· by_cases h : (0 : Rat) ≤ {g_s}",
        "  · exact h",
        f"  · have hbad := Rat.mul_pos (show (0 : Rat) < -({g_s}) by {_G0}) hden_pos",
        f"    have hid : (-({g_s})) * {den_s} = -({nu_s}) := by {_G0}",
        f"    {_G0}",
        f"· by_cases h : {g_s} ≤ {ub_lit}",
        "  · exact h",
        f"  · have hbad := Rat.mul_pos (show (0 : Rat) < {g_s} - {ub_lit} by {_G0}) hden_pos",
        f"    have hid : ({g_s} - {ub_lit}) * {den_s} = {nu_s} - {ub_lit} * {den_s} := by {_G0}",
        f"    {_G0}",
    ]
    return "\n".join(lines)


def _emit_fma_step(
    rcert: RoundingCert,
    dialect_kind: DialectKind,
    hyp_names: Sequence[str],
    fmt_fraction: Callable[[Fraction | int, DialectKind], str],
) -> str:
    u_lit = fmt_fraction(rcert.u, dialect_kind)
    ub = rcert.upper_bound if rcert.upper_bound is not None else rcert.gamma_n
    assert ub is not None
    ub_lit = fmt_fraction(ub, dialect_kind)

    if dialect_kind == "mathlib-real":
        if rcert.fma:
            hd = hyp_names[0]
            return "\n".join(
                [
                    "have hrew : (a * b + c) * (1 + d) - (a * b + c) = (a * b + c) * d := by ring",
                    "rw [hrew, abs_mul]",
                    "have htri : |a * b + c| ≤ |a| * |b| + |c| := by "
                    "simpa [abs_mul] using abs_add_le (a * b) c",
                    f"have hub : {u_lit} ≤ {ub_lit} := by norm_num",
                    f"have hd_ub : |d| ≤ {ub_lit} := le_trans {hd} hub",
                    "have hstep := mul_le_mul htri hd_ub (abs_nonneg d) (by positivity)",
                    "linarith",
                ]
            )
        hdm, hda = hyp_names[0], hyp_names[1]
        return "\n".join(
            [
                "have hrew : (a * b * (1 + dm) + c) * (1 + da) - (a * b + c) = "
                "a * b * (dm + da + dm * da) + c * da := by ring",
                "rw [hrew]",
                "have htri := abs_add_le (a * b * (dm + da + dm * da)) (c * da)",
                "rw [abs_mul, abs_mul, abs_mul] at htri",
                "have hdm_da_abs : |dm + da + dm * da| ≤ "
                f"2 * {u_lit} + {u_lit} * {u_lit} := by",
                "  have ht1 := abs_add_le (dm + da) (dm * da)",
                "  have ht2 := abs_add_le dm da",
                "  rw [abs_mul] at ht1",
                f"  have hp := mul_le_mul {hdm} {hda} (abs_nonneg da) (by norm_num)",
                "  linarith",
                f"have hub1 : 2 * {u_lit} + {u_lit} * {u_lit} ≤ {ub_lit} := by norm_num",
                f"have hub2 : {u_lit} ≤ {ub_lit} := by norm_num",
                "have hb1 := mul_le_mul_of_nonneg_left (le_trans hdm_da_abs hub1) "
                "(mul_nonneg (abs_nonneg a) (abs_nonneg b))",
                f"have hb2 := mul_le_mul_of_nonneg_left (le_trans {hda} hub2) (abs_nonneg c)",
                "linarith",
            ]
        )

    # core-rat
    base_clear = (
        [*reversed(hyp_names), "d", "c", "b", "a"]
        if rcert.fma
        else [*reversed(hyp_names), "da", "dm", "c", "b", "a"]
    )
    lines = _core_rat_helpers(base_clear)
    if rcert.fma:
        lines += [
            "have hrew : (a * b + c) * ((1 : Rat) + d) - (a * b + c) = (a * b + c) * d := "
            f"by {_G0}",
            "rw [hrew]",
            "have hpm := habs_mul (a * b + c) d",
            "have htri := habs_add (a * b) c",
            "have hab := habs_mul a b",
            f"have hub : {u_lit} ≤ {ub_lit} := by {_G0}",
            f"have hle1 : {_rabs('a * b + c')} ≤ {_rabs('a')} * {_rabs('b')} + {_rabs('c')} := "
            f"by {_G0}",
            f"have hle2 : {_rabs('d')} ≤ {ub_lit} := by {_G0}",
            "have hb := hmul_le (habs_nn (a * b + c)) hle1 (habs_nn d) hle2",
            f"{_G0}",
        ]
        return "\n".join(lines)

    hdm, hda = hyp_names[0], hyp_names[1]
    lines += [
        "have hrew : ((a * b) * ((1 : Rat) + dm) + c) * ((1 : Rat) + da) - (a * b + c) = "
        f"(a * b) * (dm + da + dm * da) + c * da := by {_G0}",
        "rw [hrew]",
        "have htri := habs_add ((a * b) * (dm + da + dm * da)) (c * da)",
        "have hp1 := habs_mul (a * b) (dm + da + dm * da)",
        "have hp2 := habs_mul c da",
        "have hab := habs_mul a b",
        "have ht1 := habs_add (dm + da) (dm * da)",
        "have ht2 := habs_add dm da",
        "have hp3 := habs_mul dm da",
        f"have hprod_u := hmul_le (habs_nn dm) {hdm} (habs_nn da) {hda}",
        f"have hub1 : (2 : Rat) * {u_lit} + {u_lit} * {u_lit} ≤ {ub_lit} := by {_G0}",
        f"have hub2 : {u_lit} ≤ {ub_lit} := by {_G0}",
        f"have hle1 : {_rabs('a * b')} ≤ {_rabs('a')} * {_rabs('b')} := by {_G0}",
        f"have hle2 : {_rabs('dm + da + dm * da')} ≤ {ub_lit} := by {_G0}",
        f"have hle3 : {_rabs('da')} ≤ {ub_lit} := by {_G0}",
        "have hb1 := hmul_le (habs_nn (a * b)) hle1 (habs_nn (dm + da + dm * da)) hle2",
        "have hb2 := hmul_le (habs_nn c) Rat.le_refl (habs_nn da) hle3",
        f"{_G0}",
    ]
    return "\n".join(lines)


def _emit_summation(
    rcert: RoundingCert,
    dialect_kind: DialectKind,
    hyp_names: Sequence[str],
    fmt_fraction: Callable[[Fraction | int, DialectKind], str],
) -> str:
    n = rcert.n
    u_lit = fmt_fraction(rcert.u, dialect_kind)
    ub = rcert.upper_bound if rcert.upper_bound is not None else rcert.gamma_n
    assert ub is not None
    ub_lit = fmt_fraction(ub, dialect_kind)
    hs0, hsh0, hsa0, hs, hsh, hsa, hd = hyp_names[:7]

    if dialect_kind == "mathlib-real":
        lines = [
            *_mathlib_gamma_step_helpers(),
            f"let u : ℝ := {u_lit}",
            "have hu : (0 : ℝ) ≤ u := by norm_num [u]",
            f"have hsa_ge : ∀ m : ℕ, m ≤ {n} → |s (m : ℤ)| ≤ s_abs (m : ℤ) := by",
            "  intro m; induction m with",
            f"  | zero => intro _; simp [{hs0}, {hsa0}]",
            "  | succ m ih =>",
            "    intro hm",
            "    have hkm : (0 : ℤ) ≤ (m : ℤ) := by omega",
            f"    have hlt : (m : ℤ) < {n} := by omega",
            "    have hprev := ih (by omega)",
            "    have hcast : ((m + 1 : ℕ) : ℤ) = (m : ℤ) + 1 := by omega",
            f"    rw [hcast, {hs} (m : ℤ) hkm hlt, {hsa} (m : ℤ) hkm hlt]",
            "    linarith [abs_add_le (s (m : ℤ)) (x (m : ℤ))]",
            f"have hsa_nn : ∀ m : ℕ, m ≤ {n} → (0 : ℝ) ≤ s_abs (m : ℤ) := "
            "fun m hm => le_trans (abs_nonneg _) (hsa_ge m hm)",
            f"have hmain : ∀ m : ℕ, m ≤ {n} → "
            "|sh (m : ℤ) - s (m : ℤ)| ≤ (((m : ℝ) * u) / (1 - (m : ℝ) * u)) * s_abs (m : ℤ) := by",
            "  intro m; induction m with",
            f"  | zero => intro _; simp [{hs0}, {hsh0}, {hsa0}]",
            "  | succ m ih =>",
            "    intro hm",
            "    have hkm : (0 : ℤ) ≤ (m : ℤ) := by omega",
            f"    have hlt : (m : ℤ) < {n} := by omega",
            "    have hprev := ih (by omega)",
            "    have hcast : ((m + 1 : ℕ) : ℤ) = (m : ℤ) + 1 := by omega",
            f"    rw [hcast, {hs} (m : ℤ) hkm hlt, {hsh} (m : ℤ) hkm hlt, {hsa} (m : ℤ) hkm hlt]",
            f"    have hd_m : |d (m : ℤ)| ≤ u := {hd} (m : ℤ) hkm hlt",
            "    have hlt_m1 : ((m : ℝ) + 1) * u < 1 := by",
            f"      have hle : (m : ℝ) + 1 ≤ ({n} : ℝ) := by exact_mod_cast hm",
            f"      have hnu : ({n} : ℝ) * u < 1 := by norm_num [u]",
            "      nlinarith",
            "    have hdecomp : (sh (m : ℤ) + x (m : ℤ)) * (1 + d (m : ℤ)) - "
            "(s (m : ℤ) + x (m : ℤ)) = (sh (m : ℤ) - s (m : ℤ)) * (1 + d (m : ℤ)) + "
            "s (m : ℤ) * d (m : ℤ) + x (m : ℤ) * d (m : ℤ) := by ring",
            "    rw [hdecomp]",
            "    have ht1 := abs_add_le ((sh (m : ℤ) - s (m : ℤ)) * (1 + d (m : ℤ)) + "
            "s (m : ℤ) * d (m : ℤ)) (x (m : ℤ) * d (m : ℤ))",
            "    have ht2 := abs_add_le ((sh (m : ℤ) - s (m : ℤ)) * (1 + d (m : ℤ))) "
            "(s (m : ℤ) * d (m : ℤ))",
            "    simp only [abs_mul] at ht1 ht2",
            "    have h1pd : |1 + d (m : ℤ)| ≤ 1 + u := by "
            "linarith [abs_add_le (1 : ℝ) (d (m : ℤ)), show |(1 : ℝ)| = 1 by norm_num]",
            "    have hb1 := mul_le_mul hprev h1pd (abs_nonneg _) "
            "(mul_nonneg (div_nonneg (mul_nonneg (Nat.cast_nonneg m) hu) (by nlinarith)) "
            "(hsa_nn m (by omega)))",
            "    have hb2 := mul_le_mul (hsa_ge m (by omega)) hd_m (abs_nonneg _) "
            "(hsa_nn m (by omega))",
            "    have hst := hstep_1 m u hu hlt_m1",
            "    have hstep_s := mul_le_mul_of_nonneg_right hst (hsa_nn m (by omega))",
            "    have hu_le_g : u ≤ (((m : ℝ) + 1) * u) / (1 - ((m : ℝ) + 1) * u) := by",
            "      rw [le_div_iff₀ (by linarith)]",
            "      nlinarith [Nat.cast_nonneg (α := ℝ) m, sq_nonneg u]",
            "    have hb3 := mul_le_mul_of_nonneg_left (le_trans hd_m hu_le_g) "
            "(abs_nonneg (x (m : ℤ)))",
            "    push_cast",
            "    have hid : (((m : ℝ) * u) / (1 - (m : ℝ) * u)) * s_abs (m : ℤ) * (1 + u) + "
            "s_abs (m : ℤ) * u = "
            "((((m : ℝ) * u) / (1 - (m : ℝ) * u)) * (1 + u) + u) * s_abs (m : ℤ) := by ring",
            "    have hid2 : (((m : ℝ) + 1) * u) / (1 - ((m : ℝ) + 1) * u) * "
            "(s_abs (m : ℤ) + |x (m : ℤ)|) = "
            "(((m : ℝ) + 1) * u) / (1 - ((m : ℝ) + 1) * u) * s_abs (m : ℤ) + "
            "|x (m : ℤ)| * ((((m : ℝ) + 1) * u) / (1 - ((m : ℝ) + 1) * u)) := by ring",
            "    calc |(sh (m : ℤ) - s (m : ℤ)) * (1 + d (m : ℤ)) + s (m : ℤ) * d (m : ℤ) + "
            "x (m : ℤ) * d (m : ℤ)|",
            "        ≤ |(sh (m : ℤ) - s (m : ℤ)) * (1 + d (m : ℤ)) + s (m : ℤ) * d (m : ℤ)| + "
            "|x (m : ℤ)| * |d (m : ℤ)| := ht1",
            "      _ ≤ |sh (m : ℤ) - s (m : ℤ)| * |1 + d (m : ℤ)| + |s (m : ℤ)| * |d (m : ℤ)| + "
            "|x (m : ℤ)| * |d (m : ℤ)| := add_le_add ht2 (le_refl _)",
            "      _ ≤ ((((m : ℝ) * u) / (1 - (m : ℝ) * u)) * s_abs (m : ℤ) * (1 + u) + "
            "s_abs (m : ℤ) * u) + |x (m : ℤ)| * "
            "((((m : ℝ) + 1) * u) / (1 - ((m : ℝ) + 1) * u)) := "
            "add_le_add (add_le_add hb1 hb2) hb3",
            "      _ = ((((m : ℝ) * u) / (1 - (m : ℝ) * u)) * (1 + u) + u) * s_abs (m : ℤ) + "
            "|x (m : ℤ)| * ((((m : ℝ) + 1) * u) / (1 - ((m : ℝ) + 1) * u)) := by rw [hid]",
            "      _ ≤ (((m : ℝ) + 1) * u) / (1 - ((m : ℝ) + 1) * u) * s_abs (m : ℤ) + "
            "|x (m : ℤ)| * ((((m : ℝ) + 1) * u) / (1 - ((m : ℝ) + 1) * u)) := "
            "add_le_add hstep_s (le_refl _)",
            "      _ = _ := hid2.symm",
            f"have hfinal := hmain {n} (le_refl {n})",
            f"have hge_ub : ((({n} : ℕ) : ℝ) * u) / (1 - (({n} : ℕ) : ℝ) * u) ≤ {ub_lit} := "
            "by norm_num [u]",
            f"have hmul_ub := mul_le_mul_of_nonneg_right hge_ub (hsa_nn {n} (le_refl {n}))",
            f"have hcast_n : (({n} : ℕ) : ℤ) = ({n} : ℤ) := rfl",
            "rw [hcast_n] at hfinal hmul_ub",
            "linarith",
        ]
        return "\n".join(lines)

    # core-rat: prove symbolic-u theorem first so grind never unfolds 2^-53 inside induction
    base_clear = [*reversed(hyp_names), "d", "s_abs", "sh", "s", "x"]
    lines = [
        *_core_rat_helpers(base_clear),
        *_core_rat_gamma_step_helpers(base_clear, include_2u=False),
        f"have hsa_ge : ∀ m : Nat, m ≤ {n} → "
        "(if (0 : Rat) ≤ s (m : Int) then s (m : Int) else -(s (m : Int))) ≤ s_abs (m : Int) := by",
        "  intro m; induction m with",
        f"  | zero => intro _; rw [show ((0 : Nat) : Int) = 0 by rfl, {hs0}, {hsa0}]; {_G0}",
        "  | succ m ih =>",
        "    intro hm",
        "    have hkm : (0 : Int) ≤ (m : Int) := by omega",
        f"    have hlt : (m : Int) < {n} := by omega",
        "    have hprev := ih (by omega)",
        "    have hstep : ((m + 1 : Nat) : Int) = (m : Int) + 1 := by omega",
        f"    rw [hstep, {hs} (m : Int) hkm hlt, {hsa} (m : Int) hkm hlt]",
        "    have htri := habs_add (s (m : Int)) (x (m : Int))",
        f"    {_G0}",
        f"have hsa_nn : ∀ m : Nat, m ≤ {n} → (0 : Rat) ≤ s_abs (m : Int) := by",
        f"  intro m hm; have h1 := habs_nn (s (m : Int)); have h2 := hsa_ge m hm; {_G0}",
        f"have hmain : ∀ (u : Rat), (0 : Rat) ≤ u → ({n} : Rat) * u < (1 : Rat) → "
        f"(∀ k : Int, 0 ≤ k → k < {n} → (if (0 : Rat) ≤ d k then d k else -(d k)) ≤ u) → "
        f"∀ m : Nat, m ≤ {n} → "
        "(if (0 : Rat) ≤ sh (m : Int) - s (m : Int) then sh (m : Int) - s (m : Int) "
        "else -(sh (m : Int) - s (m : Int))) ≤ "
        "(((m : Rat) * u) / ((1 : Rat) - (m : Rat) * u)) * s_abs (m : Int) := by",
        "  intro u hu hnu hd_u m; induction m with",
        f"  | zero => intro _; rw [show ((0 : Nat) : Int) = 0 by rfl, {hs0}, {hsh0}, {hsa0}]; "
        f"{_G0}",
        "  | succ m ih =>",
        "    intro hm",
        "    have hkm : (0 : Int) ≤ (m : Int) := by omega",
        f"    have hlt : (m : Int) < {n} := by omega",
        "    have hprev := ih (by omega)",
        "    have hstep : ((m + 1 : Nat) : Int) = (m : Int) + 1 := by omega",
        f"    rw [hstep, {hs} (m : Int) hkm hlt, {hsh} (m : Int) hkm hlt, "
        f"{hsa} (m : Int) hkm hlt]",
        "    have hd_m := hd_u (m : Int) hkm hlt",
        "    have hcast_m1 : (((m + 1 : Nat) : Rat)) = (m : Rat) + (1 : Rat) := by "
        "simp [Rat.natCast_add]",
        "    have hlt_m1 : ((m : Rat) + (1 : Rat)) * u < (1 : Rat) := by",
        f"      have hle : (m : Rat) + (1 : Rat) ≤ ({n} : Rat) := by "
        "rw [← hcast_m1]; exact Rat.natCast_le_natCast.mpr hm",
        f"      have h1 := Rat.mul_nonneg (show (0 : Rat) ≤ ({n} : Rat) - "
        f"((m : Rat) + (1 : Rat)) by {_G0}) hu",
        f"      {_G0}",
        "    have hdecomp : (sh (m : Int) + x (m : Int)) * ((1 : Rat) + d (m : Int)) - "
        "(s (m : Int) + x (m : Int)) = ((sh (m : Int) - s (m : Int)) * ((1 : Rat) + d (m : Int)) + "
        f"s (m : Int) * d (m : Int)) + x (m : Int) * d (m : Int) := by {_G0}",
        "    rw [hdecomp]",
        "    have ht1 := habs_add ((sh (m : Int) - s (m : Int)) * ((1 : Rat) + d (m : Int)) + "
        "s (m : Int) * d (m : Int)) (x (m : Int) * d (m : Int))",
        "    have ht2 := habs_add ((sh (m : Int) - s (m : Int)) * ((1 : Rat) + d (m : Int))) "
        "(s (m : Int) * d (m : Int))",
        "    have hp1 := habs_mul (sh (m : Int) - s (m : Int)) ((1 : Rat) + d (m : Int))",
        "    have hp2 := habs_mul (s (m : Int)) (d (m : Int))",
        "    have hp3 := habs_mul (x (m : Int)) (d (m : Int))",
        "    have h1pd : (if (0 : Rat) ≤ (1 : Rat) + d (m : Int) then (1 : Rat) + d (m : Int) "
        "else -((1 : Rat) + d (m : Int))) ≤ (1 : Rat) + u := by",
        f"      have ht := habs_add (1 : Rat) (d (m : Int)); {_G0}",
        "    have hb1 := hmul_le (habs_nn _) hprev (habs_nn _) h1pd",
        "    have hb2 := hmul_le (habs_nn _) (hsa_ge m (by omega)) (habs_nn _) hd_m",
        "    have hst := hstep_1 m u hu hlt_m1",
        "    have hdiff := Rat.mul_nonneg (show (0 : Rat) ≤ (((m : Rat) + (1 : Rat)) * u) / "
        "((1 : Rat) - ((m : Rat) + (1 : Rat)) * u) - "
        "((((m : Rat) * u) / ((1 : Rat) - (m : Rat) * u)) * ((1 : Rat) + u) + u) "
        f"by {_G0}) (hsa_nn m (by omega))",
        "    have hu_le_g : u ≤ (((m : Rat) + (1 : Rat)) * u) / "
        "((1 : Rat) - ((m : Rat) + (1 : Rat)) * u) := by",
        f"      apply hle_div (by {_G0})",
        "      have hm0 : (0 : Rat) ≤ (m : Rat) := Rat.natCast_nonneg",
        "      have h1 := Rat.mul_nonneg hm0 hu",
        f"      have h2 := Rat.mul_nonneg (show (0 : Rat) ≤ (m : Rat) + (1 : Rat) by {_G0}) "
        "(Rat.mul_nonneg hu hu)",
        f"      {_G0}",
        "    have hd_g : (if (0 : Rat) ≤ d (m : Int) then d (m : Int) else -(d (m : Int))) ≤ "
        "(((m : Rat) + (1 : Rat)) * u) / ((1 : Rat) - ((m : Rat) + (1 : Rat)) * u) := "
        f"by {_G0}",
        "    have hb3 := hmul_le (habs_nn (x (m : Int))) Rat.le_refl "
        "(habs_nn (d (m : Int))) hd_g",
        f"    {_G0}",
        f"have hfinal := hmain ({u_lit}) (by {_G0}) (by {_G0}) {hd} {n} (by omega)",
        f"have hge_ub : ((({n} : Nat) : Rat) * ({u_lit})) / "
        f"((1 : Rat) - (({n} : Nat) : Rat) * ({u_lit})) ≤ {ub_lit} := by",
        f"  apply hdiv_le (by {_G0}); {_G0}",
        f"have hmul_ub := Rat.mul_nonneg (show (0 : Rat) ≤ {ub_lit} - "
        f"((({n} : Nat) : Rat) * ({u_lit})) / ((1 : Rat) - (({n} : Nat) : Rat) * ({u_lit})) "
        f"by {_G0}) (hsa_nn {n} (by omega))",
        f"{_G0}",
    ]
    return "\n".join(lines)


def _emit_dot_product(
    rcert: RoundingCert,
    dialect_kind: DialectKind,
    hyp_names: Sequence[str],
    fmt_fraction: Callable[[Fraction | int, DialectKind], str],
) -> str:
    n = rcert.n
    u_lit = fmt_fraction(rcert.u, dialect_kind)
    ub = rcert.upper_bound if rcert.upper_bound is not None else rcert.gamma_n
    assert ub is not None
    ub_lit = fmt_fraction(ub, dialect_kind)
    hs0, hsh0, hsa0, hda0, hs, hsh, hsa, hdm, hda = hyp_names[:9]

    if dialect_kind == "mathlib-real":
        lines = [
            *_mathlib_gamma_step_helpers(),
            f"let u : ℝ := {u_lit}",
            "have hu : (0 : ℝ) ≤ u := by norm_num [u]",
            f"have hsa_ge : ∀ m : ℕ, m ≤ {n} → |s (m : ℤ)| ≤ s_abs (m : ℤ) := by",
            "  intro m; induction m with",
            f"  | zero => intro _; simp [{hs0}, {hsa0}]",
            "  | succ m ih =>",
            "    intro hm",
            "    have hkm : (0 : ℤ) ≤ (m : ℤ) := by omega",
            f"    have hlt : (m : ℤ) < {n} := by omega",
            "    have hprev := ih (by omega)",
            "    have hcast : ((m + 1 : ℕ) : ℤ) = (m : ℤ) + 1 := by omega",
            f"    rw [hcast, {hs} (m : ℤ) hkm hlt, {hsa} (m : ℤ) hkm hlt]",
            "    have htri := abs_add_le (s (m : ℤ)) (x (m : ℤ) * y (m : ℤ))",
            "    rw [abs_mul] at htri; linarith",
            f"have hsa_nn : ∀ m : ℕ, m ≤ {n} → (0 : ℝ) ≤ s_abs (m : ℤ) := "
            "fun m hm => le_trans (abs_nonneg _) (hsa_ge m hm)",
            f"have hmain : ∀ m : ℕ, m ≤ {n} → "
            "|sh (m : ℤ) - s (m : ℤ)| ≤ (((m : ℝ) * u) / (1 - (m : ℝ) * u)) * s_abs (m : ℤ) := by",
            "  intro m; induction m with",
            f"  | zero => intro _; simp [{hs0}, {hsh0}, {hsa0}]",
            "  | succ m ih =>",
            "    intro hm",
            "    have hkm : (0 : ℤ) ≤ (m : ℤ) := by omega",
            f"    have hlt : (m : ℤ) < {n} := by omega",
            "    have hprev := ih (by omega)",
            "    have hcast : ((m + 1 : ℕ) : ℤ) = (m : ℤ) + 1 := by omega",
            f"    rw [hcast, {hs} (m : ℤ) hkm hlt, {hsh} (m : ℤ) hkm hlt, {hsa} (m : ℤ) hkm hlt]",
            f"    have hdm_m : |dm (m : ℤ)| ≤ u := {hdm} (m : ℤ) hkm hlt",
            f"    have hda_m : |da (m : ℤ)| ≤ u := {hda} (m : ℤ) hkm hlt",
            "    have hlt_m1 : ((m : ℝ) + 1) * u < 1 := by",
            f"      have hle : (m : ℝ) + 1 ≤ ({n} : ℝ) := by exact_mod_cast hm",
            f"      have hnu : ({n} : ℝ) * u < 1 := by norm_num [u]",
            "      nlinarith",
            "    cases m with",
            "    | zero =>",
            f"      rw [show ((0 : ℕ) : ℤ) = 0 by rfl, {hs0}, {hsh0}, {hsa0}, {hda0}]",
            "      have hrew : (0 + x 0 * y 0 * (1 + dm 0)) * (1 + 0) - (0 + x 0 * y 0) = "
            "(x 0 * y 0) * dm 0 := by ring",
            "      rw [hrew, abs_mul, abs_mul]",
            "      have hu_le_g1 : u ≤ ((1 : ℝ) * u) / (1 - (1 : ℝ) * u) := by",
            "        rw [le_div_iff₀ (by push_cast at hlt_m1; linarith)]",
            "        nlinarith [sq_nonneg u]",
            "      have hb := mul_le_mul_of_nonneg_left (le_trans hdm_m hu_le_g1) "
            "(mul_nonneg (abs_nonneg (x 0)) (abs_nonneg (y 0)))",
            "      push_cast; linarith",
            "    | succ k =>",
            "      have hdecomp : (sh ((k + 1 : ℕ) : ℤ) + x ((k + 1 : ℕ) : ℤ) * "
            "y ((k + 1 : ℕ) : ℤ) * (1 + dm ((k + 1 : ℕ) : ℤ))) * "
            "(1 + da ((k + 1 : ℕ) : ℤ)) - (s ((k + 1 : ℕ) : ℤ) + x ((k + 1 : ℕ) : ℤ) * "
            "y ((k + 1 : ℕ) : ℤ)) = (sh ((k + 1 : ℕ) : ℤ) - s ((k + 1 : ℕ) : ℤ)) * "
            "(1 + da ((k + 1 : ℕ) : ℤ)) + s ((k + 1 : ℕ) : ℤ) * da ((k + 1 : ℕ) : ℤ) + "
            "(x ((k + 1 : ℕ) : ℤ) * y ((k + 1 : ℕ) : ℤ)) * (dm ((k + 1 : ℕ) : ℤ) + "
            "da ((k + 1 : ℕ) : ℤ) + dm ((k + 1 : ℕ) : ℤ) * da ((k + 1 : ℕ) : ℤ)) := by ring",
            "      rw [hdecomp]",
            "      have ht1 := abs_add_le ((sh ((k + 1 : ℕ) : ℤ) - s ((k + 1 : ℕ) : ℤ)) * "
            "(1 + da ((k + 1 : ℕ) : ℤ)) + s ((k + 1 : ℕ) : ℤ) * da ((k + 1 : ℕ) : ℤ)) "
            "((x ((k + 1 : ℕ) : ℤ) * y ((k + 1 : ℕ) : ℤ)) * (dm ((k + 1 : ℕ) : ℤ) + "
            "da ((k + 1 : ℕ) : ℤ) + dm ((k + 1 : ℕ) : ℤ) * da ((k + 1 : ℕ) : ℤ)))",
            "      have ht2 := abs_add_le ((sh ((k + 1 : ℕ) : ℤ) - s ((k + 1 : ℕ) : ℤ)) * "
            "(1 + da ((k + 1 : ℕ) : ℤ))) (s ((k + 1 : ℕ) : ℤ) * da ((k + 1 : ℕ) : ℤ))",
            "      simp only [abs_mul] at ht1 ht2",
            "      have h1pda : |1 + da ((k + 1 : ℕ) : ℤ)| ≤ 1 + u := by "
            "linarith [abs_add_le (1 : ℝ) (da ((k + 1 : ℕ) : ℤ)), "
            "show |(1 : ℝ)| = 1 by norm_num]",
            "      have hb1 := mul_le_mul hprev h1pda (abs_nonneg _) "
            "(mul_nonneg (div_nonneg (mul_nonneg (Nat.cast_nonneg (k + 1)) hu) (by nlinarith)) "
            "(hsa_nn (k + 1) (by omega)))",
            "      have hb2 := mul_le_mul (hsa_ge (k + 1) (by omega)) hda_m (abs_nonneg _) "
            "(hsa_nn (k + 1) (by omega))",
            "      have hst := hstep_1 (k + 1) u hu hlt_m1",
            "      have hstep_s := mul_le_mul_of_nonneg_right hst (hsa_nn (k + 1) (by omega))",
            "      have hdm_da_abs : |dm ((k + 1 : ℕ) : ℤ) + da ((k + 1 : ℕ) : ℤ) + "
            "dm ((k + 1 : ℕ) : ℤ) * da ((k + 1 : ℕ) : ℤ)| ≤ 2 * u + u * u := by",
            "        have hta := abs_add_le (dm ((k + 1 : ℕ) : ℤ) + da ((k + 1 : ℕ) : ℤ)) "
            "(dm ((k + 1 : ℕ) : ℤ) * da ((k + 1 : ℕ) : ℤ))",
            "        have htb := abs_add_le (dm ((k + 1 : ℕ) : ℤ)) (da ((k + 1 : ℕ) : ℤ))",
            "        rw [abs_mul] at hta",
            "        have hpu := mul_le_mul hdm_m hda_m (abs_nonneg _) hu",
            "        linarith",
            "      have h2u := h2u_ge k u hu (by push_cast at hlt_m1; linarith)",
            "      have hb3 := mul_le_mul_of_nonneg_left (le_trans hdm_da_abs h2u) "
            "(mul_nonneg (abs_nonneg (x ((k + 1 : ℕ) : ℤ))) (abs_nonneg (y ((k + 1 : ℕ) : ℤ))))",
            "      push_cast at hstep_s hb1 hb2 hb3 ht1 ht2 ⊢",
            "      have hid : (((((k : ℝ) + 1) * u) / (1 - ((k : ℝ) + 1) * u)) * "
            "s_abs ((k : ℤ) + 1)) * (1 + u) + s_abs ((k : ℤ) + 1) * u = "
            "(((((k : ℝ) + 1) * u) / (1 - ((k : ℝ) + 1) * u)) * (1 + u) + u) * "
            "s_abs ((k : ℤ) + 1) := by ring",
            "      have hid2 : (((((k : ℝ) + 1) + 1) * u) / (1 - (((k : ℝ) + 1) + 1) * u)) * "
            "(s_abs ((k : ℤ) + 1) + |x ((k : ℤ) + 1)| * |y ((k : ℤ) + 1)|) = "
            "(((((k : ℝ) + 1) + 1) * u) / (1 - (((k : ℝ) + 1) + 1) * u)) * "
            "s_abs ((k : ℤ) + 1) + (|x ((k : ℤ) + 1)| * |y ((k : ℤ) + 1)|) * "
            "(((((k : ℝ) + 2) * u) / (1 - ((k : ℝ) + 2) * u))) := by ring",
            "      calc _ ≤ _ + |x ((k : ℤ) + 1)| * |y ((k : ℤ) + 1)| * "
            "|dm ((k : ℤ) + 1) + da ((k : ℤ) + 1) + dm ((k : ℤ) + 1) * da ((k : ℤ) + 1)| := ht1",
            "        _ ≤ |sh ((k : ℤ) + 1) - s ((k : ℤ) + 1)| * |1 + da ((k : ℤ) + 1)| + "
            "|s ((k : ℤ) + 1)| * |da ((k : ℤ) + 1)| + "
            "|x ((k : ℤ) + 1)| * |y ((k : ℤ) + 1)| * "
            "|dm ((k : ℤ) + 1) + da ((k : ℤ) + 1) + dm ((k : ℤ) + 1) * da ((k : ℤ) + 1)| := "
            "add_le_add ht2 (le_refl _)",
            "        _ ≤ _ := add_le_add (add_le_add hb1 hb2) hb3",
            "        _ = (((((k : ℝ) + 1) * u) / (1 - ((k : ℝ) + 1) * u)) * (1 + u) + u) * "
            "s_abs ((k : ℤ) + 1) + (|x ((k : ℤ) + 1)| * |y ((k : ℤ) + 1)|) * "
            "(((((k : ℝ) + 2) * u) / (1 - ((k : ℝ) + 2) * u))) := by rw [hid]",
            "        _ ≤ _ := add_le_add hstep_s (le_refl _)",
            "        _ = _ := hid2.symm",
            f"have hfinal := hmain {n} (le_refl {n})",
            f"have hge_ub : ((({n} : ℕ) : ℝ) * u) / (1 - (({n} : ℕ) : ℝ) * u) ≤ {ub_lit} := "
            "by norm_num [u]",
            f"have hmul_ub := mul_le_mul_of_nonneg_right hge_ub (hsa_nn {n} (le_refl {n}))",
            f"have hcast_n : (({n} : ℕ) : ℤ) = ({n} : ℤ) := rfl",
            "rw [hcast_n] at hfinal hmul_ub",
            "linarith",
        ]
        return "\n".join(lines)

    # core-rat: prove symbolic-u theorem first so grind never unfolds 2^-53 inside induction
    base_clear = [*reversed(hyp_names), "da", "dm", "s_abs", "sh", "s", "y", "x"]
    lines = [
        *_core_rat_helpers(base_clear),
        *_core_rat_gamma_step_helpers(base_clear, include_2u=True),
        f"have hsa_ge : ∀ m : Nat, m ≤ {n} → "
        "(if (0 : Rat) ≤ s (m : Int) then s (m : Int) else -(s (m : Int))) ≤ s_abs (m : Int) := by",
        "  intro m; induction m with",
        f"  | zero => intro _; rw [show ((0 : Nat) : Int) = 0 by rfl, {hs0}, {hsa0}]; {_G0}",
        "  | succ m ih =>",
        "    intro hm",
        "    have hkm : (0 : Int) ≤ (m : Int) := by omega",
        f"    have hlt : (m : Int) < {n} := by omega",
        "    have hprev := ih (by omega)",
        "    have hstep : ((m + 1 : Nat) : Int) = (m : Int) + 1 := by omega",
        f"    rw [hstep, {hs} (m : Int) hkm hlt, {hsa} (m : Int) hkm hlt]",
        "    have htri := habs_add (s (m : Int)) (x (m : Int) * y (m : Int))",
        "    have hprod := habs_mul (x (m : Int)) (y (m : Int))",
        f"    {_G0}",
        f"have hsa_nn : ∀ m : Nat, m ≤ {n} → (0 : Rat) ≤ s_abs (m : Int) := by",
        f"  intro m hm; have h1 := habs_nn (s (m : Int)); have h2 := hsa_ge m hm; {_G0}",
        f"have hmain : ∀ (u : Rat), (0 : Rat) ≤ u → ({n} : Rat) * u < (1 : Rat) → "
        f"(∀ k : Int, 0 ≤ k → k < {n} → (if (0 : Rat) ≤ dm k then dm k else -(dm k)) ≤ u) → "
        f"(∀ k : Int, 0 ≤ k → k < {n} → (if (0 : Rat) ≤ da k then da k else -(da k)) ≤ u) → "
        f"∀ m : Nat, m ≤ {n} → "
        "(if (0 : Rat) ≤ sh (m : Int) - s (m : Int) then sh (m : Int) - s (m : Int) "
        "else -(sh (m : Int) - s (m : Int))) ≤ "
        "(((m : Rat) * u) / ((1 : Rat) - (m : Rat) * u)) * s_abs (m : Int) := by",
        "  intro u hu hnu hdm_u hda_u m; induction m with",
        f"  | zero => intro _; rw [show ((0 : Nat) : Int) = 0 by rfl, {hs0}, {hsh0}, {hsa0}]; "
        f"{_G0}",
        "  | succ m ih =>",
        "    intro hm",
        "    have hkm : (0 : Int) ≤ (m : Int) := by omega",
        f"    have hlt : (m : Int) < {n} := by omega",
        "    have hprev := ih (by omega)",
        "    have hstep : ((m + 1 : Nat) : Int) = (m : Int) + 1 := by omega",
        f"    rw [hstep, {hs} (m : Int) hkm hlt, {hsh} (m : Int) hkm hlt, "
        f"{hsa} (m : Int) hkm hlt]",
        "    have hdm_m := hdm_u (m : Int) hkm hlt",
        "    have hda_m := hda_u (m : Int) hkm hlt",
        "    have hcast_m1 : (((m + 1 : Nat) : Rat)) = (m : Rat) + (1 : Rat) := by "
        "simp [Rat.natCast_add]",
        "    have hlt_m1 : ((m : Rat) + (1 : Rat)) * u < (1 : Rat) := by",
        f"      have hle : (m : Rat) + (1 : Rat) ≤ ({n} : Rat) := by "
        "rw [← hcast_m1]; exact Rat.natCast_le_natCast.mpr hm",
        f"      have h1 := Rat.mul_nonneg (show (0 : Rat) ≤ ({n} : Rat) - "
        f"((m : Rat) + (1 : Rat)) by {_G0}) hu",
        f"      {_G0}",
        "    cases m with",
        "    | zero =>",
        f"      rw [show ((0 : Nat) : Int) = 0 by rfl, {hs0}, {hsh0}, {hsa0}, {hda0}]",
        "      have heq : ((0 : Rat) + (x 0 * y 0) * ((1 : Rat) + dm 0)) * ((1 : Rat) + (0 : Rat)) "
        f"- ((0 : Rat) + x 0 * y 0) = (x 0 * y 0) * dm 0 := by {_G0}",
        "      rw [heq]",
        "      have hprod := habs_mul (x 0 * y 0) (dm 0)",
        "      have hxy := habs_mul (x 0) (y 0)",
        "      have hu_le_g1 : u ≤ (((1 : Nat) : Rat) * u) / "
        "((1 : Rat) - (((1 : Nat) : Rat) * u)) := by",
        f"        apply hle_div (by {_G0})",
        f"        have hsq := Rat.mul_nonneg hu hu; {_G0}",
        "      have hdm_g1 : (if (0 : Rat) ≤ dm 0 then dm 0 else -(dm 0)) ≤ "
        f"(((1 : Nat) : Rat) * u) / ((1 : Rat) - (((1 : Nat) : Rat) * u)) := by {_G0}",
        "      have hb := hmul_le (habs_nn (x 0 * y 0)) Rat.le_refl (habs_nn (dm 0)) hdm_g1",
        "      rw [hxy] at hprod hb",
        "      have h01 : (((0 + 1 : Nat) : Rat)) = ((1 : Nat) : Rat) := rfl",
        "      rw [h01]",
        f"      {_G0}",
        "    | succ k =>",
        "      have hdecomp : (sh ((k + 1 : Nat) : Int) + (x ((k + 1 : Nat) : Int) * "
        "y ((k + 1 : Nat) : Int)) * ((1 : Rat) + dm ((k + 1 : Nat) : Int))) * "
        "((1 : Rat) + da ((k + 1 : Nat) : Int)) - (s ((k + 1 : Nat) : Int) + "
        "x ((k + 1 : Nat) : Int) * y ((k + 1 : Nat) : Int)) = "
        "((sh ((k + 1 : Nat) : Int) - s ((k + 1 : Nat) : Int)) * "
        "((1 : Rat) + da ((k + 1 : Nat) : Int)) + s ((k + 1 : Nat) : Int) * "
        "da ((k + 1 : Nat) : Int)) + (x ((k + 1 : Nat) : Int) * y ((k + 1 : Nat) : Int)) * "
        "(dm ((k + 1 : Nat) : Int) + da ((k + 1 : Nat) : Int) + "
        f"dm ((k + 1 : Nat) : Int) * da ((k + 1 : Nat) : Int)) := by {_G0}",
        "      rw [hdecomp]",
        "      have ht1 := habs_add ((sh ((k + 1 : Nat) : Int) - s ((k + 1 : Nat) : Int)) * "
        "((1 : Rat) + da ((k + 1 : Nat) : Int)) + s ((k + 1 : Nat) : Int) * "
        "da ((k + 1 : Nat) : Int)) ((x ((k + 1 : Nat) : Int) * y ((k + 1 : Nat) : Int)) * "
        "(dm ((k + 1 : Nat) : Int) + da ((k + 1 : Nat) : Int) + "
        "dm ((k + 1 : Nat) : Int) * da ((k + 1 : Nat) : Int)))",
        "      have ht2 := habs_add ((sh ((k + 1 : Nat) : Int) - s ((k + 1 : Nat) : Int)) * "
        "((1 : Rat) + da ((k + 1 : Nat) : Int))) "
        "(s ((k + 1 : Nat) : Int) * da ((k + 1 : Nat) : Int))",
        "      have hp1 := habs_mul (sh ((k + 1 : Nat) : Int) - s ((k + 1 : Nat) : Int)) "
        "((1 : Rat) + da ((k + 1 : Nat) : Int))",
        "      have hp2 := habs_mul (s ((k + 1 : Nat) : Int)) (da ((k + 1 : Nat) : Int))",
        "      have hp3 := habs_mul (x ((k + 1 : Nat) : Int) * y ((k + 1 : Nat) : Int)) "
        "(dm ((k + 1 : Nat) : Int) + da ((k + 1 : Nat) : Int) + "
        "dm ((k + 1 : Nat) : Int) * da ((k + 1 : Nat) : Int))",
        "      have hxy := habs_mul (x ((k + 1 : Nat) : Int)) (y ((k + 1 : Nat) : Int))",
        "      have h1pda : (if (0 : Rat) ≤ (1 : Rat) + da ((k + 1 : Nat) : Int) "
        "then (1 : Rat) + da ((k + 1 : Nat) : Int) else -((1 : Rat) + da ((k + 1 : Nat) : Int))) "
        "≤ (1 : Rat) + u := by",
        f"        have ht := habs_add (1 : Rat) (da ((k + 1 : Nat) : Int)); {_G0}",
        "      have hb1 := hmul_le (habs_nn _) hprev (habs_nn _) h1pda",
        "      have hb2 := hmul_le (habs_nn _) (hsa_ge (k + 1) (by omega)) (habs_nn _) hda_m",
        "      have hst := hstep_1 (k + 1) u hu hlt_m1",
        "      have hdiff1 := Rat.mul_nonneg (show (0 : Rat) ≤ "
        "(((((k + 1 : Nat) : Rat) + (1 : Rat)) * u) / "
        "((1 : Rat) - (((k + 1 : Nat) : Rat) + (1 : Rat)) * u)) - "
        "((((((k + 1 : Nat) : Rat) * u) / ((1 : Rat) - (((k + 1 : Nat) : Rat) * u))) * "
        f"((1 : Rat) + u) + u)) by {_G0}) (hsa_nn (k + 1) (by omega))",
        "      have hda_dm_abs : (if (0 : Rat) ≤ dm ((k + 1 : Nat) : Int) + "
        "da ((k + 1 : Nat) : Int) + dm ((k + 1 : Nat) : Int) * da ((k + 1 : Nat) : Int) "
        "then dm ((k + 1 : Nat) : Int) + da ((k + 1 : Nat) : Int) + "
        "dm ((k + 1 : Nat) : Int) * da ((k + 1 : Nat) : Int) "
        "else -(dm ((k + 1 : Nat) : Int) + da ((k + 1 : Nat) : Int) + "
        "dm ((k + 1 : Nat) : Int) * da ((k + 1 : Nat) : Int))) ≤ (2 : Rat) * u + u * u := by",
        "        have hta := habs_add (dm ((k + 1 : Nat) : Int) + da ((k + 1 : Nat) : Int)) "
        "(dm ((k + 1 : Nat) : Int) * da ((k + 1 : Nat) : Int))",
        "        have htb := habs_add (dm ((k + 1 : Nat) : Int)) (da ((k + 1 : Nat) : Int))",
        "        have hpm := habs_mul (dm ((k + 1 : Nat) : Int)) (da ((k + 1 : Nat) : Int))",
        "        have hpu := hmul_le (habs_nn _) hdm_m (habs_nn _) hda_m",
        f"        {_G0}",
        "      have hcast_k2 : (((k + 1 : Nat) : Rat) + (1 : Rat)) = (k : Rat) + (2 : Rat) := by "
        f"simp [Rat.natCast_add]; {_G0}",
        f"      have h2u := h2u_ge k u hu (by {_G0})",
        "      have hda_g : (if (0 : Rat) ≤ dm ((k + 1 : Nat) : Int) + da ((k + 1 : Nat) : Int) "
        "+ dm ((k + 1 : Nat) : Int) * da ((k + 1 : Nat) : Int) then dm ((k + 1 : Nat) : Int) + "
        "da ((k + 1 : Nat) : Int) + dm ((k + 1 : Nat) : Int) * da ((k + 1 : Nat) : Int) else "
        "-(dm ((k + 1 : Nat) : Int) + da ((k + 1 : Nat) : Int) + "
        "dm ((k + 1 : Nat) : Int) * da ((k + 1 : Nat) : Int))) ≤ "
        "((((k + 1 : Nat) : Rat) + (1 : Rat)) * u) / "
        f"((1 : Rat) - (((k + 1 : Nat) : Rat) + (1 : Rat)) * u) := by {_G0}",
        "      have hb3 := hmul_le (habs_nn (x ((k + 1 : Nat) : Int) * y ((k + 1 : Nat) : Int))) "
        "Rat.le_refl (habs_nn _) hda_g",
        "      rw [hxy] at hp3 hb3",
        "      rw [hcast_m1]",
        f"      clear h2u hst hda_g hda_dm_abs h1pda hdm_m hda_m hprev ih hstep_1 h2u_ge hle_div "
        f"hdiv_le hmul_le habs_mul habs_add habs_nn hsa_nn hsa_ge hdm_u hda_u "
        f"{' '.join(reversed(hyp_names))}",
        f"      {_G0}",
        f"have hfinal := hmain ({u_lit}) (by clear {' '.join(reversed(hyp_names))} "
        f"hmain hsa_nn hsa_ge hstep_1 h2u_ge hle_div hdiv_le hmul_le habs_mul habs_add habs_nn; "
        f"{_G0}) (by clear {' '.join(reversed(hyp_names))} "
        f"hmain hsa_nn hsa_ge hstep_1 h2u_ge hle_div hdiv_le hmul_le habs_mul habs_add habs_nn; "
        f"{_G0}) {hdm} {hda} {n} (by omega)",
        f"have hge_ub : ((({n} : Nat) : Rat) * ({u_lit})) / "
        f"((1 : Rat) - (({n} : Nat) : Rat) * ({u_lit})) ≤ {ub_lit} := by",
        f"  clear hfinal hmain hsa_nn hsa_ge hstep_1 h2u_ge hle_div hmul_le habs_mul habs_add "
        f"habs_nn {' '.join(reversed(hyp_names))}",
        f"  apply hdiv_le (by {_G0}); {_G0}",
        f"have hmul_ub := Rat.mul_nonneg (show (0 : Rat) ≤ {ub_lit} - "
        f"((({n} : Nat) : Rat) * ({u_lit})) / ((1 : Rat) - (({n} : Nat) : Rat) * ({u_lit})) "
        f"by clear hfinal hmain hsa_nn hsa_ge hstep_1 h2u_ge hle_div hdiv_le hmul_le habs_mul "
        f"habs_add habs_nn {' '.join(reversed(hyp_names))}; {_G0}) (hsa_nn {n} (by omega))",
        f"clear hmain hsa_nn hsa_ge hstep_1 h2u_ge hle_div hdiv_le hmul_le habs_mul habs_add "
        f"habs_nn {' '.join(reversed(hyp_names))}",
        f"{_G0}",
    ]
    return "\n".join(lines)


def _emit_horner(
    rcert: RoundingCert,
    dialect_kind: DialectKind,
    hyp_names: Sequence[str],
    fmt_fraction: Callable[[Fraction | int, DialectKind], str],
) -> str:
    deg = rcert.degree if rcert.degree is not None else (rcert.n if rcert.fma else rcert.n // 2)
    eff_n = rcert.n
    mult = 1 if rcert.fma else 2
    u_lit = fmt_fraction(rcert.u, dialect_kind)
    ub = rcert.upper_bound if rcert.upper_bound is not None else rcert.gamma_n
    assert ub is not None
    ub_lit = fmt_fraction(ub, dialect_kind)

    if rcert.fma:
        hp0, hh0, hpa0, hp, hpa, hh, hda = hyp_names[:7]
        hdm = ""
    else:
        hp0, hh0, hpa0, hp, hpa, hh, hdm, hda = hyp_names[:8]

    if dialect_kind == "mathlib-real":
        m_extra_sig = (
            f"(∀ k : ℤ, 0 ≤ k → k < {deg} → |da k| ≤ u) → "
            if rcert.fma
            else (
                f"(∀ k : ℤ, 0 ≤ k → k < {deg} → |dm k| ≤ u) → "
                f"(∀ k : ℤ, 0 ≤ k → k < {deg} → |da k| ≤ u) → "
            )
        )
        m_intro = "intro u hu hnu hda_u m" if rcert.fma else "intro u hu hnu hdm_u hda_u m"
        lines = [
            *_mathlib_gamma_step_helpers(),
            f"have hpa_ge : ∀ m : ℕ, m ≤ {deg} → |p (m : ℤ)| ≤ p_abs (m : ℤ) := by",
            "  intro m; induction m with",
            f"  | zero => intro _; simp [{hp0}, {hpa0}]",
            "  | succ m ih =>",
            "    intro hm",
            "    have hkm : (0 : ℤ) ≤ (m : ℤ) := by omega",
            f"    have hlt : (m : ℤ) < {deg} := by omega",
            "    have hprev := ih (by omega)",
            "    have hcast : ((m + 1 : ℕ) : ℤ) = (m : ℤ) + 1 := by omega",
            f"    rw [hcast, {hp} (m : ℤ) hkm hlt, {hpa} (m : ℤ) hkm hlt]",
            "    have htri := abs_add_le (p (m : ℤ) * x) (b ((m : ℤ) + 1))",
            "    rw [abs_mul] at htri",
            "    have hmx := mul_le_mul_of_nonneg_right hprev (abs_nonneg x)",
            "    linarith",
            f"have hpa_nn : ∀ m : ℕ, m ≤ {deg} → (0 : ℝ) ≤ p_abs (m : ℤ) := "
            "fun m hm => le_trans (abs_nonneg _) (hpa_ge m hm)",
            f"have hmain : ∀ (u : ℝ), (0 : ℝ) ≤ u → ({eff_n} : ℝ) * u < 1 → "
            f"{m_extra_sig}"
            f"∀ m : ℕ, m ≤ {deg} → "
            "|h (m : ℤ) - p (m : ℤ)| ≤ "
            f"(((({mult} * m : ℕ) : ℝ) * u) / (1 - (({mult} * m : ℕ) : ℝ) * u)) * "
            "p_abs (m : ℤ) := by",
            f"  {m_intro}; induction m with",
            f"  | zero => intro _; simp [{hp0}, {hh0}, {hpa0}]",
            "  | succ m ih =>",
            "    intro hm",
            "    have hkm : (0 : ℤ) ≤ (m : ℤ) := by omega",
            f"    have hlt : (m : ℤ) < {deg} := by omega",
            "    have hprev := ih (by omega)",
            "    have hcast : ((m + 1 : ℕ) : ℤ) = (m : ℤ) + 1 := by omega",
            f"    rw [hcast, {hp} (m : ℤ) hkm hlt, {hh} (m : ℤ) hkm hlt, {hpa} (m : ℤ) hkm hlt]",
            "    have hda_m : |da (m : ℤ)| ≤ u := hda_u (m : ℤ) hkm hlt",
            f"    have hlt_top : ((({mult} * (m + 1) : ℕ) : ℝ)) * u < 1 := by",
            f"      have hle : (({mult} * (m + 1) : ℕ) : ℝ) ≤ ({eff_n} : ℝ) := by "
            f"exact_mod_cast (show {mult} * (m + 1) ≤ {eff_n} by omega)",
            "      nlinarith",
        ]
        if rcert.fma:
            lines += [
                "    have hdecomp : (h (m : ℤ) * x + b ((m : ℤ) + 1)) * (1 + da (m : ℤ)) - "
                "(p (m : ℤ) * x + b ((m : ℤ) + 1)) = (h (m : ℤ) - p (m : ℤ)) * x * "
                "(1 + da (m : ℤ)) + p (m : ℤ) * x * da (m : ℤ) + "
                "b ((m : ℤ) + 1) * da (m : ℤ) := by ring",
                "    rw [hdecomp]",
                "    have ht1 := abs_add_le ((h (m : ℤ) - p (m : ℤ)) * x * (1 + da (m : ℤ)) + "
                "p (m : ℤ) * x * da (m : ℤ)) (b ((m : ℤ) + 1) * da (m : ℤ))",
                "    have ht2 := abs_add_le ((h (m : ℤ) - p (m : ℤ)) * x * (1 + da (m : ℤ))) "
                "(p (m : ℤ) * x * da (m : ℤ))",
                "    simp only [abs_mul] at ht1 ht2",
                "    have h1pda : |1 + da (m : ℤ)| ≤ 1 + u := by "
                "linarith [abs_add_le (1 : ℝ) (da (m : ℤ)), show |(1 : ℝ)| = 1 by norm_num]",
                "    have hb1a := mul_le_mul_of_nonneg_right hprev (abs_nonneg x)",
                "    have hb1 := mul_le_mul hb1a h1pda (abs_nonneg _) "
                "(mul_nonneg (mul_nonneg (div_nonneg (mul_nonneg (Nat.cast_nonneg _) hu) "
                "(by push_cast at hlt_top ⊢; nlinarith)) (hpa_nn m (by omega))) (abs_nonneg x))",
                "    have hb2a := mul_le_mul_of_nonneg_right (hpa_ge m (by omega)) (abs_nonneg x)",
                "    have hb2 := mul_le_mul hb2a hda_m (abs_nonneg _) "
                "(mul_nonneg (hpa_nn m (by omega)) (abs_nonneg x))",
                "    have hst := hstep_1 m u hu (by push_cast at hlt_top; linarith)",
                "    have hstep_px := mul_le_mul_of_nonneg_right hst "
                "(mul_nonneg (hpa_nn m (by omega)) (abs_nonneg x))",
                "    have hu_le_g : u ≤ (((m : ℝ) + 1) * u) / (1 - ((m : ℝ) + 1) * u) := by",
                "      rw [le_div_iff₀ (by push_cast at hlt_top; linarith)]",
                "      nlinarith [Nat.cast_nonneg (α := ℝ) m, sq_nonneg u]",
                "    have hb3 := mul_le_mul_of_nonneg_left (le_trans hda_m hu_le_g) "
                "(abs_nonneg (b ((m : ℤ) + 1)))",
                "    push_cast at hb1 hb2 hb3 hstep_px ⊢",
                "    simp only [one_mul] at hb1 ⊢",
                "    have hid : (((m : ℝ) * u) / (1 - (m : ℝ) * u) * p_abs (m : ℤ) * |x|) * "
                "(1 + u) + p_abs (m : ℤ) * |x| * u = "
                "((((m : ℝ) * u) / (1 - (m : ℝ) * u)) * (1 + u) + u) * "
                "(p_abs (m : ℤ) * |x|) := by ring",
                "    have hid2 : (((m : ℝ) + 1) * u) / (1 - ((m : ℝ) + 1) * u) * "
                "(p_abs (m : ℤ) * |x| + |b ((m : ℤ) + 1)|) = "
                "(((m : ℝ) + 1) * u) / (1 - ((m : ℝ) + 1) * u) * (p_abs (m : ℤ) * |x|) + "
                "|b ((m : ℤ) + 1)| * ((((m : ℝ) + 1) * u) / (1 - ((m : ℝ) + 1) * u)) := by ring",
                "    calc _ ≤ _ + |b ((m : ℤ) + 1)| * |da (m : ℤ)| := ht1",
                "      _ ≤ |h (m : ℤ) - p (m : ℤ)| * |x| * |1 + da (m : ℤ)| + "
                "|p (m : ℤ)| * |x| * |da (m : ℤ)| + |b ((m : ℤ) + 1)| * |da (m : ℤ)| := "
                "add_le_add ht2 (le_refl _)",
                "      _ ≤ _ := add_le_add (add_le_add hb1 hb2) hb3",
                "      _ = ((((m : ℝ) * u) / (1 - (m : ℝ) * u)) * (1 + u) + u) * "
                "(p_abs (m : ℤ) * |x|) + |b ((m : ℤ) + 1)| * "
                "((((m : ℝ) + 1) * u) / (1 - ((m : ℝ) + 1) * u)) := by rw [hid]",
                "      _ ≤ _ := add_le_add hstep_px (le_refl _)",
                "      _ = _ := hid2.symm",
            ]
        else:
            lines += [
                "    have hdm_m : |dm (m : ℤ)| ≤ u := hdm_u (m : ℤ) hkm hlt",
                "    have hdecomp : (h (m : ℤ) * x * (1 + dm (m : ℤ)) + b ((m : ℤ) + 1)) * "
                "(1 + da (m : ℤ)) - (p (m : ℤ) * x + b ((m : ℤ) + 1)) = "
                "(h (m : ℤ) - p (m : ℤ)) * x * ((1 + dm (m : ℤ)) * (1 + da (m : ℤ))) + "
                "p (m : ℤ) * x * (dm (m : ℤ) + da (m : ℤ) + dm (m : ℤ) * da (m : ℤ)) + "
                "b ((m : ℤ) + 1) * da (m : ℤ) := by ring",
                "    rw [hdecomp]",
                "    have ht1 := abs_add_le ((h (m : ℤ) - p (m : ℤ)) * x * "
                "((1 + dm (m : ℤ)) * (1 + da (m : ℤ))) + p (m : ℤ) * x * "
                "(dm (m : ℤ) + da (m : ℤ) + dm (m : ℤ) * da (m : ℤ))) "
                "(b ((m : ℤ) + 1) * da (m : ℤ))",
                "    have ht2 := abs_add_le ((h (m : ℤ) - p (m : ℤ)) * x * "
                "((1 + dm (m : ℤ)) * (1 + da (m : ℤ)))) "
                "(p (m : ℤ) * x * (dm (m : ℤ) + da (m : ℤ) + dm (m : ℤ) * da (m : ℤ)))",
                "    simp only [abs_mul] at ht1 ht2",
                "    have h1pdm : |1 + dm (m : ℤ)| ≤ 1 + u := by "
                "linarith [abs_add_le (1 : ℝ) (dm (m : ℤ)), show |(1 : ℝ)| = 1 by norm_num]",
                "    have h1pda : |1 + da (m : ℤ)| ≤ 1 + u := by "
                "linarith [abs_add_le (1 : ℝ) (da (m : ℤ)), show |(1 : ℝ)| = 1 by norm_num]",
                "    have h1p2 : |1 + dm (m : ℤ)| * |1 + da (m : ℤ)| ≤ (1 + u) * (1 + u) := "
                "mul_le_mul h1pdm h1pda (abs_nonneg _) (by linarith)",
                "    have hdm_da_abs : |dm (m : ℤ) + da (m : ℤ) + dm (m : ℤ) * da (m : ℤ)| ≤ "
                "2 * u + u * u := by",
                "      have hta := abs_add_le (dm (m : ℤ) + da (m : ℤ)) (dm (m : ℤ) * da (m : ℤ))",
                "      have htb := abs_add_le (dm (m : ℤ)) (da (m : ℤ))",
                "      rw [abs_mul] at hta",
                "      have hpu := mul_le_mul hdm_m hda_m (abs_nonneg _) hu",
                "      linarith",
                "    have hb1a := mul_le_mul_of_nonneg_right hprev (abs_nonneg x)",
                "    have hgm_nn : (0 : ℝ) ≤ (((2 * m : ℕ) : ℝ) * u) / "
                "(1 - ((2 * m : ℕ) : ℝ) * u) := div_nonneg "
                "(mul_nonneg (Nat.cast_nonneg _) hu) (by push_cast at hlt_top ⊢; nlinarith)",
                "    have hb1 := mul_le_mul hb1a h1p2 "
                "(mul_nonneg (abs_nonneg _) (abs_nonneg _)) "
                "(mul_nonneg (mul_nonneg hgm_nn (hpa_nn m (by omega))) (abs_nonneg x))",
                "    have hb2a := mul_le_mul_of_nonneg_right (hpa_ge m (by omega)) (abs_nonneg x)",
                "    have hb2 := mul_le_mul hb2a hdm_da_abs (abs_nonneg _) "
                "(mul_nonneg (hpa_nn m (by omega)) (abs_nonneg x))",
                "    have hst1 := hstep_1 (2 * m) u hu (by push_cast at hlt_top ⊢; nlinarith)",
                "    have hst2 := hstep_1 (2 * m + 1) u hu (by push_cast at hlt_top ⊢; linarith)",
                "    have hst_comb : ((((2 * m : ℕ) : ℝ) * u) / (1 - ((2 * m : ℕ) : ℝ) * u)) * "
                "((1 + u) * (1 + u)) + (2 * u + u * u) ≤ "
                "(((2 * (m + 1) : ℕ) : ℝ) * u) / (1 - ((2 * (m + 1) : ℕ) : ℝ) * u) := by",
                "      have hm_mul := mul_le_mul_of_nonneg_right hst1 "
                "(show (0 : ℝ) ≤ 1 + u by linarith)",
                "      push_cast at hst1 hst2 hm_mul ⊢",
                "      have hid_c : ((((2 * (m : ℝ)) * u) / (1 - (2 * (m : ℝ)) * u)) * "
                "(1 + u) + u) * (1 + u) + u = "
                "(((2 * (m : ℝ)) * u) / (1 - (2 * (m : ℝ)) * u)) * ((1 + u) * (1 + u)) + "
                "(2 * u + u * u) := by ring",
                "      have hid_g : (((2 * (m : ℝ) + 1) + 1) * u) / "
                "(1 - ((2 * (m : ℝ) + 1) + 1) * u) = "
                "(2 * ((m : ℝ) + 1) * u) / (1 - 2 * ((m : ℝ) + 1) * u) := by ring",
                "      linarith",
                "    have hstep_px := mul_le_mul_of_nonneg_right hst_comb "
                "(mul_nonneg (hpa_nn m (by omega)) (abs_nonneg x))",
                "    have hu_le_g : u ≤ (((2 * (m + 1) : ℕ) : ℝ) * u) / "
                "(1 - ((2 * (m + 1) : ℕ) : ℝ) * u) := by",
                "      rw [le_div_iff₀ (by linarith)]",
                "      push_cast; nlinarith [Nat.cast_nonneg (α := ℝ) m, sq_nonneg u]",
                "    have hb3 := mul_le_mul_of_nonneg_left (le_trans hda_m hu_le_g) "
                "(abs_nonneg (b ((m : ℤ) + 1)))",
                "    have hid : ((((2 * m : ℕ) : ℝ) * u) / (1 - ((2 * m : ℕ) : ℝ) * u) * "
                "p_abs (m : ℤ) * |x|) * ((1 + u) * (1 + u)) + "
                "(p_abs (m : ℤ) * |x|) * (2 * u + u * u) = "
                "(((((2 * m : ℕ) : ℝ) * u) / (1 - ((2 * m : ℕ) : ℝ) * u)) * "
                "((1 + u) * (1 + u)) + (2 * u + u * u)) * (p_abs (m : ℤ) * |x|) := by ring",
                "    have hid2 : (((2 * (m + 1) : ℕ) : ℝ) * u) / "
                "(1 - ((2 * (m + 1) : ℕ) : ℝ) * u) * "
                "(p_abs (m : ℤ) * |x| + |b ((m : ℤ) + 1)|) = "
                "(((2 * (m + 1) : ℕ) : ℝ) * u) / (1 - ((2 * (m + 1) : ℕ) : ℝ) * u) * "
                "(p_abs (m : ℤ) * |x|) + |b ((m : ℤ) + 1)| * "
                "((((2 * (m + 1) : ℕ) : ℝ) * u) / (1 - ((2 * (m + 1) : ℕ) : ℝ) * u)) := by ring",
                "    calc _ ≤ _ + |b ((m : ℤ) + 1)| * |da (m : ℤ)| := ht1",
                "      _ ≤ |h (m : ℤ) - p (m : ℤ)| * |x| * (|1 + dm (m : ℤ)| * |1 + da (m : ℤ)|) "
                "+ |p (m : ℤ)| * |x| * |dm (m : ℤ) + da (m : ℤ) + dm (m : ℤ) * da (m : ℤ)| "
                "+ |b ((m : ℤ) + 1)| * |da (m : ℤ)| := add_le_add ht2 (le_refl _)",
                "      _ ≤ _ := add_le_add (add_le_add hb1 hb2) hb3",
                "      _ = (((((2 * m : ℕ) : ℝ) * u) / (1 - ((2 * m : ℕ) : ℝ) * u)) * "
                "((1 + u) * (1 + u)) + (2 * u + u * u)) * (p_abs (m : ℤ) * |x|) + "
                "|b ((m : ℤ) + 1)| * ((((2 * (m + 1) : ℕ) : ℝ) * u) / "
                "(1 - ((2 * (m + 1) : ℕ) : ℝ) * u)) := by rw [hid]",
                "      _ ≤ _ := add_le_add hstep_px (le_refl _)",
                "      _ = _ := hid2.symm",
            ]
        m_args = f"{hda}" if rcert.fma else f"{hdm} {hda}"
        lines += [
            f"have hfinal := hmain ({u_lit}) (by norm_num) (by norm_num) {m_args} "
            f"{deg} (le_refl {deg})",
            f"have hge_ub : ((({eff_n} : ℕ) : ℝ) * ({u_lit})) / "
            f"(1 - (({eff_n} : ℕ) : ℝ) * ({u_lit})) ≤ {ub_lit} := by norm_num",
            f"have hmul_ub := mul_le_mul_of_nonneg_right hge_ub (hpa_nn {deg} (le_refl {deg}))",
            f"have hcast_d : (({deg} : ℕ) : ℤ) = ({deg} : ℤ) := rfl",
            f"have hcast_n : ({mult} * {deg} : ℕ) = ({eff_n} : ℕ) := rfl",
            "rw [hcast_d, hcast_n] at hfinal",
            "rw [hcast_d] at hmul_ub",
            "linarith",
        ]
        return "\n".join(lines)

    # core-rat: prove symbolic-u theorem first so grind never unfolds 2^-53 inside induction
    hmain_extra_sig = (
        f"(∀ k : Int, 0 ≤ k → k < {deg} → (if (0 : Rat) ≤ da k then da k else -(da k)) ≤ u) → "
        if rcert.fma
        else (
            f"(∀ k : Int, 0 ≤ k → k < {deg} → (if (0 : Rat) ≤ dm k then dm k else -(dm k)) ≤ u) → "
            f"(∀ k : Int, 0 ≤ k → k < {deg} → (if (0 : Rat) ≤ da k then da k else -(da k)) ≤ u) → "
        )
    )
    hmain_intro = "intro u hu hnu hda_u m" if rcert.fma else "intro u hu hnu hdm_u hda_u m"
    base_clear = (
        [*reversed(hyp_names), "da", "p_abs", "h", "p", "b", "x"]
        if rcert.fma
        else [*reversed(hyp_names), "da", "dm", "p_abs", "h", "p", "b", "x"]
    )
    lines = [
        *_core_rat_helpers(base_clear),
        *_core_rat_gamma_step_helpers(base_clear, include_2u=False),
        f"have hpa_ge : ∀ m : Nat, m ≤ {deg} → "
        "(if (0 : Rat) ≤ p (m : Int) then p (m : Int) else -(p (m : Int))) ≤ p_abs (m : Int) := by",
        "  intro m; induction m with",
        f"  | zero => intro _; rw [show ((0 : Nat) : Int) = 0 by rfl, {hp0}, {hpa0}]; {_G0}",
        "  | succ m ih =>",
        "    intro hm",
        "    have hkm : (0 : Int) ≤ (m : Int) := by omega",
        f"    have hlt : (m : Int) < {deg} := by omega",
        "    have hprev := ih (by omega)",
        "    have hstep : ((m + 1 : Nat) : Int) = (m : Int) + 1 := by omega",
        f"    rw [hstep, {hp} (m : Int) hkm hlt, {hpa} (m : Int) hkm hlt]",
        "    have htri := habs_add (p (m : Int) * x) (b ((m : Int) + 1))",
        "    have hpm := habs_mul (p (m : Int)) x",
        "    have hmx := hmul_le (habs_nn _) hprev (habs_nn x) Rat.le_refl",
        f"    {_G0}",
        f"have hpa_nn : ∀ m : Nat, m ≤ {deg} → (0 : Rat) ≤ p_abs (m : Int) := by",
        f"  intro m hm; have h1 := habs_nn (p (m : Int)); have h2 := hpa_ge m hm; {_G0}",
        f"have hmain : ∀ (u : Rat), (0 : Rat) ≤ u → ({eff_n} : Rat) * u < (1 : Rat) → "
        f"{hmain_extra_sig}"
        f"∀ m : Nat, m ≤ {deg} → "
        "(if (0 : Rat) ≤ h (m : Int) - p (m : Int) then h (m : Int) - p (m : Int) "
        "else -(h (m : Int) - p (m : Int))) ≤ "
        f"(((({mult} * m : Nat) : Rat) * u) / ((1 : Rat) - (({mult} * m : Nat) : Rat) * u)) * "
        "p_abs (m : Int) := by",
        f"  {hmain_intro}; induction m with",
        f"  | zero => intro _; rw [show ((0 : Nat) : Int) = 0 by rfl, {hp0}, {hh0}, {hpa0}]; "
        f"{_G0}",
        "  | succ m ih =>",
        "    intro hm",
        "    have hkm : (0 : Int) ≤ (m : Int) := by omega",
        f"    have hlt : (m : Int) < {deg} := by omega",
        "    have hprev := ih (by omega)",
        "    have hstep : ((m + 1 : Nat) : Int) = (m : Int) + 1 := by omega",
        f"    rw [hstep, {hp} (m : Int) hkm hlt, {hh} (m : Int) hkm hlt, "
        f"{hpa} (m : Int) hkm hlt]",
        "    have hda_m := hda_u (m : Int) hkm hlt",
        f"    have hlt_top : ((({mult} * (m + 1) : Nat) : Rat)) * u < (1 : Rat) := by",
        f"      have hle : (({mult} * (m + 1) : Nat) : Rat) ≤ (({eff_n} : Nat) : Rat) := "
        f"Rat.natCast_le_natCast.mpr (by omega)",
        f"      have h1 := Rat.mul_nonneg (show (0 : Rat) ≤ (({eff_n} : Nat) : Rat) - "
        f"(({mult} * (m + 1) : Nat) : Rat) by {_G0}) hu",
        f"      {_G0}",
    ]
    if rcert.fma:
        lines += [
            "    have hdecomp : (h (m : Int) * x + b ((m : Int) + 1)) * ((1 : Rat) + da (m : Int)) "
            "- (p (m : Int) * x + b ((m : Int) + 1)) = ((h (m : Int) - p (m : Int)) * x * "
            "((1 : Rat) + da (m : Int)) + p (m : Int) * x * da (m : Int)) + "
            f"b ((m : Int) + 1) * da (m : Int) := by {_G0}",
            "    rw [hdecomp]",
            "    have ht1 := habs_add ((h (m : Int) - p (m : Int)) * x * "
            "((1 : Rat) + da (m : Int)) + p (m : Int) * x * da (m : Int)) "
            "(b ((m : Int) + 1) * da (m : Int))",
            "    have ht2 := habs_add ((h (m : Int) - p (m : Int)) * x * "
            "((1 : Rat) + da (m : Int))) (p (m : Int) * x * da (m : Int))",
            "    have hp1a := habs_mul ((h (m : Int) - p (m : Int)) * x) "
            "((1 : Rat) + da (m : Int))",
            "    have hp1b := habs_mul (h (m : Int) - p (m : Int)) x",
            "    have hp2a := habs_mul (p (m : Int) * x) (da (m : Int))",
            "    have hp2b := habs_mul (p (m : Int)) x",
            "    have hp3 := habs_mul (b ((m : Int) + 1)) (da (m : Int))",
            "    have h1pda : (if (0 : Rat) ≤ (1 : Rat) + da (m : Int) "
            "then (1 : Rat) + da (m : Int) else -((1 : Rat) + da (m : Int))) ≤ (1 : Rat) + u := by",
            f"      have ht := habs_add (1 : Rat) (da (m : Int)); {_G0}",
            "    have hb1a := hmul_le (habs_nn _) hprev (habs_nn x) Rat.le_refl",
            "    have hb1_l : (if (0 : Rat) ≤ (h (m : Int) - p (m : Int)) * x "
            "then (h (m : Int) - p (m : Int)) * x else -((h (m : Int) - p (m : Int)) * x)) ≤ "
            "((((1 * m : Nat) : Rat) * u) / ((1 : Rat) - ((1 * m : Nat) : Rat) * u) * "
            f"p_abs (m : Int)) * (if (0 : Rat) ≤ x then x else -x) := by {_G0}",
            "    have hb1 := hmul_le (habs_nn _) hb1_l (habs_nn _) h1pda",
            "    have hb2a := hmul_le (habs_nn _) (hpa_ge m (by omega)) (habs_nn x) "
            "Rat.le_refl",
            "    have hb2_l : (if (0 : Rat) ≤ p (m : Int) * x then p (m : Int) * x "
            "else -(p (m : Int) * x)) ≤ p_abs (m : Int) * (if (0 : Rat) ≤ x then x else -x) "
            f":= by {_G0}",
            "    have hb2 := hmul_le (habs_nn _) hb2_l (habs_nn _) hda_m",
            "    have hcast_1 : (((1 * (m + 1) : Nat) : Rat)) = (m : Rat) + (1 : Rat) := by "
            "simp [Rat.natCast_add]",
            "    have hcast_0 : (((1 * m : Nat) : Rat)) = (m : Rat) := by "
            "simp",
            f"    have hst := hstep_1 m u hu (by {_G0})",
            "    have hpx_nn := Rat.mul_nonneg (hpa_nn m (by omega)) (habs_nn x)",
            "    have hdiff := Rat.mul_nonneg (show (0 : Rat) ≤ (((m : Rat) + (1 : Rat)) * u) / "
            "((1 : Rat) - ((m : Rat) + (1 : Rat)) * u) - "
            "((((m : Rat) * u) / ((1 : Rat) - (m : Rat) * u)) * ((1 : Rat) + u) + u) "
            f"by {_G0}) hpx_nn",
            "    have hu_le_g : u ≤ (((m : Rat) + (1 : Rat)) * u) / "
            "((1 : Rat) - ((m : Rat) + (1 : Rat)) * u) := by",
            f"      apply hle_div (by {_G0})",
            "      have hm0 : (0 : Rat) ≤ (m : Rat) := Rat.natCast_nonneg",
            "      have h1 := Rat.mul_nonneg hm0 hu",
            f"      have h2 := Rat.mul_nonneg (show (0 : Rat) ≤ (m : Rat) + (1 : Rat) by {_G0}) "
            "(Rat.mul_nonneg hu hu)",
            f"      {_G0}",
            "    have hda_g : (if (0 : Rat) ≤ da (m : Int) then da (m : Int) else -(da (m : Int))) "
            "≤ (((m : Rat) + (1 : Rat)) * u) / ((1 : Rat) - ((m : Rat) + (1 : Rat)) * u) "
            f":= by {_G0}",
            "    have hb3 := hmul_le (habs_nn (b ((m : Int) + 1))) Rat.le_refl "
            "(habs_nn (da (m : Int))) hda_g",
            f"    clear hda_g hu_le_g hpx_nn hst hb2a hb1a h1pda hda_m hprev ih hstep_1 hle_div "
            f"hdiv_le hmul_le habs_mul habs_add habs_nn hpa_nn hpa_ge hda_u "
            f"{' '.join(reversed(hyp_names))}",
            f"    {_G0}",
        ]
    else:
        lines += [
            "    have hdm_m := hdm_u (m : Int) hkm hlt",
            "    have hdecomp : ((h (m : Int) * x) * ((1 : Rat) + dm (m : Int)) + "
            "b ((m : Int) + 1)) * ((1 : Rat) + da (m : Int)) - "
            "(p (m : Int) * x + b ((m : Int) + 1)) = ((h (m : Int) - p (m : Int)) * x * "
            "(((1 : Rat) + dm (m : Int)) * ((1 : Rat) + da (m : Int))) + p (m : Int) * x * "
            "(dm (m : Int) + da (m : Int) + dm (m : Int) * da (m : Int))) + "
            f"b ((m : Int) + 1) * da (m : Int) := by {_G0}",
            "    rw [hdecomp]",
            "    have ht1 := habs_add ((h (m : Int) - p (m : Int)) * x * "
            "(((1 : Rat) + dm (m : Int)) * ((1 : Rat) + da (m : Int))) + p (m : Int) * x * "
            "(dm (m : Int) + da (m : Int) + dm (m : Int) * da (m : Int))) "
            "(b ((m : Int) + 1) * da (m : Int))",
            "    have ht2 := habs_add ((h (m : Int) - p (m : Int)) * x * "
            "(((1 : Rat) + dm (m : Int)) * ((1 : Rat) + da (m : Int)))) "
            "(p (m : Int) * x * (dm (m : Int) + da (m : Int) + dm (m : Int) * da (m : Int)))",
            "    have hp1a := habs_mul ((h (m : Int) - p (m : Int)) * x) "
            "(((1 : Rat) + dm (m : Int)) * ((1 : Rat) + da (m : Int)))",
            "    have hp1b := habs_mul (h (m : Int) - p (m : Int)) x",
            "    have hp1c := habs_mul ((1 : Rat) + dm (m : Int)) ((1 : Rat) + da (m : Int))",
            "    have hp2a := habs_mul (p (m : Int) * x) "
            "(dm (m : Int) + da (m : Int) + dm (m : Int) * da (m : Int))",
            "    have hp2b := habs_mul (p (m : Int)) x",
            "    have hp3 := habs_mul (b ((m : Int) + 1)) (da (m : Int))",
            "    have h1pdm : (if (0 : Rat) ≤ (1 : Rat) + dm (m : Int) "
            "then (1 : Rat) + dm (m : Int) else -((1 : Rat) + dm (m : Int))) ≤ (1 : Rat) + u := by",
            f"      have ht := habs_add (1 : Rat) (dm (m : Int)); {_G0}",
            "    have h1pda : (if (0 : Rat) ≤ (1 : Rat) + da (m : Int) "
            "then (1 : Rat) + da (m : Int) else -((1 : Rat) + da (m : Int))) ≤ (1 : Rat) + u := by",
            f"      have ht := habs_add (1 : Rat) (da (m : Int)); {_G0}",
            "    have h1p2 := hmul_le (habs_nn _) h1pdm (habs_nn _) h1pda",
            "    have hdm_da_abs : (if (0 : Rat) ≤ dm (m : Int) + da (m : Int) + "
            "dm (m : Int) * da (m : Int) then dm (m : Int) + da (m : Int) + "
            "dm (m : Int) * da (m : Int) else -(dm (m : Int) + da (m : Int) + "
            "dm (m : Int) * da (m : Int))) ≤ (2 : Rat) * u + u * u := by",
            "      have hta := habs_add (dm (m : Int) + da (m : Int)) "
            "(dm (m : Int) * da (m : Int))",
            "      have htb := habs_add (dm (m : Int)) (da (m : Int))",
            "      have hpm := habs_mul (dm (m : Int)) (da (m : Int))",
            "      have hpu := hmul_le (habs_nn _) hdm_m (habs_nn _) hda_m",
            f"      {_G0}",
            "    have hb1a := hmul_le (habs_nn _) hprev (habs_nn x) Rat.le_refl",
            "    have hb1_l : (if (0 : Rat) ≤ (h (m : Int) - p (m : Int)) * x "
            "then (h (m : Int) - p (m : Int)) * x else -((h (m : Int) - p (m : Int)) * x)) ≤ "
            "((((2 * m : Nat) : Rat) * u) / ((1 : Rat) - ((2 * m : Nat) : Rat) * u) * "
            f"p_abs (m : Int)) * (if (0 : Rat) ≤ x then x else -x) := by {_G0}",
            "    have hb1_r : (if (0 : Rat) ≤ ((1 : Rat) + dm (m : Int)) * "
            "((1 : Rat) + da (m : Int)) then ((1 : Rat) + dm (m : Int)) * "
            "((1 : Rat) + da (m : Int)) else -(((1 : Rat) + dm (m : Int)) * "
            f"((1 : Rat) + da (m : Int)))) ≤ ((1 : Rat) + u) * ((1 : Rat) + u) := by {_G0}",
            "    have hb1 := hmul_le (habs_nn _) hb1_l (habs_nn _) hb1_r",
            "    have hb2a := hmul_le (habs_nn _) (hpa_ge m (by omega)) (habs_nn x) "
            "Rat.le_refl",
            "    have hb2_l : (if (0 : Rat) ≤ p (m : Int) * x then p (m : Int) * x "
            "else -(p (m : Int) * x)) ≤ p_abs (m : Int) * (if (0 : Rat) ≤ x then x else -x) "
            f":= by {_G0}",
            "    have hb2 := hmul_le (habs_nn _) hb2_l (habs_nn _) hdm_da_abs",
            "    have hcast_2m1 : (((2 * m + 1 : Nat) : Rat)) = ((2 * m : Nat) : Rat) + (1 : Rat) "
            ":= by simp [Rat.natCast_add]",
            "    have hcast_2m2 : (((2 * (m + 1) : Nat) : Rat)) = "
            "((2 * m + 1 : Nat) : Rat) + (1 : Rat) := by "
            f"simp [Rat.natCast_add, Rat.natCast_mul]; {_G0}",
            f"    have hlt_2m1 : (((2 * m : Nat) : Rat) + (1 : Rat)) * u < (1 : Rat) := by {_G0}",
            "    have hst1 := hstep_1 (2 * m) u hu hlt_2m1",
            f"    have hst2 := hstep_1 (2 * m + 1) u hu (by {_G0})",
            "    have hst1_mul := Rat.mul_nonneg (show (0 : Rat) ≤ "
            "((((2 * m : Nat) : Rat) + (1 : Rat)) * u) / "
            "((1 : Rat) - (((2 * m : Nat) : Rat) + (1 : Rat)) * u) - "
            "(((((2 * m : Nat) : Rat) * u) / ((1 : Rat) - ((2 * m : Nat) : Rat) * u)) * "
            f"((1 : Rat) + u) + u) by {_G0}) (show (0 : Rat) ≤ (1 : Rat) + u by {_G0})",
            "    have hst_comb : ((((2 * m : Nat) : Rat) * u) / "
            "((1 : Rat) - ((2 * m : Nat) : Rat) * u)) * (((1 : Rat) + u) * ((1 : Rat) + u)) + "
            "((2 : Rat) * u + u * u) ≤ (((2 * (m + 1) : Nat) : Rat) * u) / "
            f"((1 : Rat) - ((2 * (m + 1) : Nat) : Rat) * u) := by {_G0}",
            "    have hpx_nn := Rat.mul_nonneg (hpa_nn m (by omega)) (habs_nn x)",
            "    have hdiff := Rat.mul_nonneg (show (0 : Rat) ≤ "
            "(((2 * (m + 1) : Nat) : Rat) * u) / ((1 : Rat) - ((2 * (m + 1) : Nat) : Rat) * u) - "
            "(((((2 * m : Nat) : Rat) * u) / ((1 : Rat) - ((2 * m : Nat) : Rat) * u)) * "
            f"(((1 : Rat) + u) * ((1 : Rat) + u)) + ((2 : Rat) * u + u * u)) by {_G0}) hpx_nn",
            "    have hu_le_g : u ≤ (((2 * (m + 1) : Nat) : Rat) * u) / "
            "((1 : Rat) - ((2 * (m + 1) : Nat) : Rat) * u) := by",
            f"      apply hle_div (by {_G0})",
            "      have hm0 : (0 : Rat) ≤ (m : Rat) := Rat.natCast_nonneg",
            "      have hcast_m : (((2 * (m + 1) : Nat) : Rat)) = "
            "(2 : Rat) * (m : Rat) + (2 : Rat) := by "
            f"simp [Rat.natCast_add, Rat.natCast_mul]; {_G0}",
            "      have h1 := Rat.mul_nonneg (show (0 : Rat) ≤ (2 : Rat) * (m : Rat) + (1 : Rat) "
            f"by {_G0}) hu",
            "      have h2 := Rat.mul_nonneg (show (0 : Rat) ≤ (2 : Rat) * (m : Rat) + (2 : Rat) "
            f"by {_G0}) (Rat.mul_nonneg hu hu)",
            f"      {_G0}",
            "    have hda_g : (if (0 : Rat) ≤ da (m : Int) then da (m : Int) else -(da (m : Int))) "
            "≤ (((2 * (m + 1) : Nat) : Rat) * u) / "
            f"((1 : Rat) - ((2 * (m + 1) : Nat) : Rat) * u) := by {_G0}",
            "    have hb3 := hmul_le (habs_nn (b ((m : Int) + 1))) Rat.le_refl "
            "(habs_nn (da (m : Int))) hda_g",
            f"    clear hda_g hu_le_g hpx_nn hst_comb hst1_mul hst2 hst1 hlt_2m1 hb2a hb1a "
            f"hdm_da_abs h1p2 h1pda h1pdm hdm_m hda_m hprev ih hstep_1 hle_div hdiv_le hmul_le "
            f"habs_mul habs_add habs_nn hpa_nn hpa_ge hdm_u hda_u {' '.join(reversed(hyp_names))}",
            f"    {_G0}",
        ]
    hmain_args = f"{hda}" if rcert.fma else f"{hdm} {hda}"
    hc_top = (
        f"hmain hpa_nn hpa_ge hstep_1 hle_div hdiv_le hmul_le habs_mul habs_add habs_nn "
        f"{' '.join(reversed(hyp_names))}"
    )
    hc_ub = (
        f"hfinal hmain hpa_nn hpa_ge hstep_1 hle_div hmul_le habs_mul habs_add habs_nn "
        f"{' '.join(reversed(hyp_names))}"
    )
    lines += [
        f"have hfinal := hmain ({u_lit}) (by clear {hc_top}; {_G0}) "
        f"(by clear {hc_top}; {_G0}) {hmain_args} {deg} (by omega)",
        f"have hge_ub : ((({eff_n} : Nat) : Rat) * ({u_lit})) / "
        f"((1 : Rat) - (({eff_n} : Nat) : Rat) * ({u_lit})) "
        f"≤ {ub_lit} := by",
        f"  clear {hc_ub}",
        f"  apply hdiv_le (by {_G0}); {_G0}",
        f"have hmul_ub := Rat.mul_nonneg (show (0 : Rat) ≤ {ub_lit} - "
        f"((({eff_n} : Nat) : Rat) * ({u_lit})) / "
        f"((1 : Rat) - (({eff_n} : Nat) : Rat) * ({u_lit})) "
        f"by clear hfinal {hc_top}; {_G0}) (hpa_nn {deg} (by omega))",
        f"have hcast_n : ({mult} * {deg} : Nat) = ({eff_n} : Nat) := rfl",
        "rw [hcast_n] at hfinal",
        f"clear {hc_top}",
        f"{_G0}",
    ]
    return "\n".join(lines)


def _emit_rounding_tactic(
    cert: Certificate,
    obligation: Obligation,
    dialect_kind: DialectKind,
    hyp_names: Sequence[str],
    fmt_fraction: Callable[[Fraction | int, DialectKind], str],
) -> str:
    """Emit a self-contained Lean 4 tactic script replaying a :class:`RoundingCert`."""
    del obligation
    if not (
        isinstance(cert.proof, Discharge)
        and isinstance(cert.proof.justification, RoundingCert)
    ):
        raise UnsupportedTerm("certificate proof does not contain a RoundingCert")
    if dialect_kind == "core-int":
        raise UnsupportedTerm(
            "RoundingCert Lean replay requires core-rat or mathlib-real dialect"
        )
    rcert = cert.proof.justification
    if rcert.scheme == "gamma_monotonicity":
        return _emit_gamma_monotonicity(dialect_kind, hyp_names)
    if rcert.scheme == "gamma_bound":
        return _emit_gamma_bound(rcert, dialect_kind, fmt_fraction)
    if rcert.scheme == "fma_step":
        return _emit_fma_step(rcert, dialect_kind, hyp_names, fmt_fraction)
    if rcert.scheme == "summation":
        return _emit_summation(rcert, dialect_kind, hyp_names, fmt_fraction)
    if rcert.scheme == "dot_product":
        return _emit_dot_product(rcert, dialect_kind, hyp_names, fmt_fraction)
    if rcert.scheme == "horner":
        return _emit_horner(rcert, dialect_kind, hyp_names, fmt_fraction)
    raise UnsupportedTerm(f"unsupported RoundingCert scheme {rcert.scheme!r}")
