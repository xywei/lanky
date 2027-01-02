"""Shared rounding helpers and Horner Higham rounding Lean 4 tactic emitter."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from fractions import Fraction
from typing import Literal

from lanky.proof_ir.types import RoundingCert

DialectKind = Literal["core-int", "core-rat", "mathlib-real"]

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

