"""Elementary transcendental (``exp``, ``log``, ``sqrt``, ``sin``, ``cos``) Lean 4 / Mathlib replay.

Supports two complementary kernel-checked replay mechanisms (both zero ``sorry``,
zero custom ``axiom``, full ``#print axioms`` audit):

1. **Leaf-box elementary enclosure emitter** (:func:`emit_transcendental_leaf_bound`):
   Plugs into :class:`~lanky.backends.lean._replay_intervals._IntervalLeafEmitter`
   to prove tight rational enclosures ``lo ≤ f(u) ∧ f(u) ≤ hi`` on any leaf sub-box
   using Mathlib's ``Real.exp_le_exp``, ``Real.log_le_log``, ``Real.le_log_iff_exp_le``,
   ``Real.log_le_iff_le_exp``, ``Real.le_sqrt_of_sq_le``, ``Real.sqrt_le_iff``,
   ``Real.sum_le_exp_of_nonneg``, and ``Complex.exp_bound'``.
2. **Symbolic Taylor-remainder & exact elementary replay**
   (:func:`_emit_transcendental_taylor_tactic`):
   Replays ``IntervalCert(scheme="transcendental-taylor")`` certificates via
   :mod:`lanky.series_bounds` or exact Mathlib Taylor/monotone lemmas
   (``Real.add_one_le_exp``, ``Real.sum_le_exp_of_nonneg``, ``Real.log_le_sub_one_of_pos``,
   ``Real.sin_le``, ``Real.one_sub_sq_div_two_le_cos``, MVT alternating Taylor bounds,
   and certified Bernstein polynomial positivity witnesses).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from fractions import Fraction
from typing import Any, Literal

from lanky.backends.lean._replay_transcendentals_leaf import (  # noqa: F401
    _emit_point_exp_bounds,
    _emit_symbolic_exp_trig_taylor,
    _has_transcendental,
    _lit_real,
    _poly_term_from_coeffs,
    _round_down_dyadic,
    _round_up_dyadic,
    _sqrt_rational_bounds,
    _taylor_eval_exp,
    _taylor_terms_for_point,
    emit_transcendental_leaf_bound,
)
from lanky.backends.lean.printer import UnsupportedTerm, lean_identifier
from lanky.ir.nodes import Abs, Comparison
from lanky.ir.pretty import conjuncts
from lanky.oracles.intervals import (
    _poly_add,
    _poly_bounds_on,
    _poly_deriv,
    _poly_mul,
    _poly_pow,
    _taylor_poly_exp,
    _term_to_univariate_poly,
    _unwrap_transcendental_call,
)
from lanky.proof_ir.types import Certificate, Discharge, IntervalCert, Obligation

DialectKind = Literal["core-int", "core-rat", "mathlib-real"]

__all__ = [
    "_emit_transcendental_taylor_tactic",
    "_has_transcendental",
    "emit_transcendental_leaf_bound",
]

_TRIG_SIGNS = {
    "exp": (1, 1, 1, 1),
    "cos": (1, 0, -1, 0),
    "sin": (0, 1, 0, -1),
}

# {{{ Exact Bernstein polynomial positivity emitter for symbolic Taylor witnesses


def _bernstein_coeffs(poly: tuple[Fraction, ...], lo: Fraction, hi: Fraction) -> list[Fraction]:
    deg = len(poly) - 1
    if deg == 0:
        return [poly[0]]
    width = hi - lo
    shifted = list(poly)
    for i in range(deg):
        for k in range(deg - 1, i - 1, -1):
            shifted[k] += lo * shifted[k + 1]
    scaled = [shifted[k] * (width**k) for k in range(deg + 1)]
    out: list[Fraction] = []
    for i in range(deg + 1):
        val = Fraction(0)
        for k in range(i + 1):
            val += scaled[k] * Fraction(math.comb(i, k), math.comb(deg, k))
        out.append(val)
    return out


def _render_poly_real(poly: tuple[Fraction, ...], var_s: str) -> str:
    parts = [
        f"({_lit_real(c)} * {var_s} ^ {k})" if k > 0 else _lit_real(c)
        for k, c in enumerate(poly)
        if c != 0 or k == 0
    ]
    return " + ".join(parts) if parts else "(0 : ℝ)"


def _poly_fun_prop_expr(poly: tuple[Fraction, ...], kind: str, pt: str = "s") -> str:
    """Build Mathlib ``Continuous`` / ``Differentiable`` / ``HasDerivAt`` term for ``poly``."""
    terms: list[str] = []
    for k, c in enumerate(poly):
        if c == 0 and k != 0:
            continue
        c_s = _lit_real(c)
        if k == 0:
            if kind == "cont":
                terms.append("continuous_const")
            elif kind == "diff":
                terms.append(f"(differentiable_const ({c_s}))")
            else:
                terms.append(f"(hasDerivAt_const {pt} ({c_s}))")
        else:
            if kind == "cont":
                terms.append(f"((continuous_pow {k}).const_mul ({c_s}))")
            elif kind == "diff":
                terms.append(f"((differentiable_pow {k}).const_mul ({c_s}))")
            else:
                terms.append(f"((hasDerivAt_pow {k} {pt}).const_mul ({c_s}))")
    if not terms:
        if kind == "cont":
            return "continuous_const"
        if kind == "diff":
            return "(differentiable_const (0 : ℝ))"
        return f"(hasDerivAt_const {pt} (0 : ℝ))"
    acc = terms[0]
    for item in terms[1:]:
        acc = f"({acc}.add {item})"
    return acc


def _emit_poly_nonneg_on_interval(
    poly: tuple[Fraction, ...],
    var_s: str,
    lo: Fraction,
    hi: Fraction,
    *,
    strict: bool,
    depth: int = 5,
    indent: str = "",
) -> list[str]:
    """Emit Lean tactic lines proving ``0 ≤ poly(x)`` (or ``0 < poly(x)``) on ``[lo, hi]``."""
    deg = len(poly) - 1
    if deg == 0:
        return [f"{indent}norm_num"]
    if lo == hi:
        return [
            f"{indent}have hx_eq : {var_s} = {_lit_real(lo)} := by linarith",
            f"{indent}rw [hx_eq]; norm_num",
        ]

    b_coeffs = _bernstein_coeffs(poly, lo, hi)
    ok = (min(b_coeffs) > 0) if strict else (min(b_coeffs) >= 0)
    if ok:
        width = hi - lo
        lo_s, hi_s = _lit_real(lo), _lit_real(hi)
        w_pow = _lit_real(width**deg)
        terms = [
            f"({_lit_real(c * math.comb(deg, i))} * "
            f"({var_s} - {lo_s}) ^ {i} * ({hi_s} - {var_s}) ^ {deg - i})"
            for i, c in enumerate(b_coeffs)
            if c != 0
        ]
        if not terms:
            return [
                f"{indent}have hzero : {_render_poly_real(poly, var_s)} = 0 := by ring",
                f"{indent}linarith",
            ]
        sum_s = " + ".join(terms)
        lines = [
            f"{indent}have hlo_sub : (0 : ℝ) ≤ {var_s} - {lo_s} := by linarith",
            f"{indent}have hhi_sub : (0 : ℝ) ≤ {hi_s} - {var_s} := by linarith",
            f"{indent}have hbern_id : ({w_pow}) * ({_render_poly_real(poly, var_s)}) = "
            f"{sum_s} := by ring",
        ]
        if strict:
            min_c = min(b_coeffs)
            # (hi - lo)^deg = sum C(deg, i) * (x - lo)^i * (hi - x)^(deg - i)
            excess = [
                f"({_lit_real((c - min_c) * math.comb(deg, i))} * "
                f"({var_s} - {lo_s}) ^ {i} * ({hi_s} - {var_s}) ^ {deg - i})"
                for i, c in enumerate(b_coeffs)
                if c > min_c
            ]
            excess_s = " + ".join(excess) if excess else "(0 : ℝ)"
            lines += [
                f"{indent}have hexcess : (0 : ℝ) ≤ {excess_s} := by positivity",
                f"{indent}have hsplit : {sum_s} = {_lit_real(min_c)} * ({w_pow}) + "
                f"({excess_s}) := by ring",
                f"{indent}nlinarith",
            ]
        else:
            lines += [
                f"{indent}have hbern_nn : (0 : ℝ) ≤ {sum_s} := by positivity",
                f"{indent}nlinarith",
            ]
        return lines

    if depth <= 0:
        raise UnsupportedTerm("polynomial Bernstein certificate exceeded subdivision depth")
    mid = (lo + hi) / 2
    mid_s = _lit_real(mid)
    left_lines = _emit_poly_nonneg_on_interval(
        poly, var_s, lo, mid, strict=strict, depth=depth - 1, indent=f"{indent}  "
    )
    right_lines = _emit_poly_nonneg_on_interval(
        poly, var_s, mid, hi, strict=strict, depth=depth - 1, indent=f"{indent}  "
    )
    return [
        f"{indent}rcases le_total {var_s} {mid_s} with hbern_l | hbern_r",
        f"{indent}· {left_lines[0].lstrip()}",
        *left_lines[1:],
        f"{indent}· {right_lines[0].lstrip()}",
        *right_lines[1:],
    ]


def _emit_sin_cubic_lower_lemma(name: str) -> list[str]:
    """Prove ``∀ t ≥ 0, t - t^3 / 6 ≤ Real.sin t`` from ``Real.one_sub_sq_div_two_le_cos``."""
    return [
        f"have {name} : ∀ t : ℝ, (0 : ℝ) ≤ t → t - t ^ 3 / 6 ≤ Real.sin t := by",
        "  intro t ht",
        "  have hmono : MonotoneOn (fun s : ℝ => Real.sin s - (s - s ^ 3 / 6)) (Set.Ici 0) := by",
        "    apply monotoneOn_of_deriv_nonneg (convex_Ici 0)",
        "    · exact (Real.continuous_sin.sub "
        "(continuous_id.sub ((continuous_pow 3).div_const 6))).continuousOn",
        "    · exact (Real.differentiable_sin.sub "
        "(differentiable_id.sub ((differentiable_pow 3).div_const 6))).differentiableOn",
        "    · intro s _",
        "      have hd : HasDerivAt (fun z : ℝ => Real.sin z - (z - z ^ 3 / 6)) "
        "(Real.cos s - (1 - s ^ 2 / 2)) s := by",
        "        have h1 : HasDerivAt (fun z : ℝ => z - z ^ 3 / 6) (1 - s ^ 2 / 2) s := by",
        "          convert (hasDerivAt_id s).sub (((hasDerivAt_pow 3 s).div_const 6)) "
        "using 1; ring",
        "        exact (Real.hasDerivAt_sin s).sub h1",
        "      rw [hd.deriv]; linarith [Real.one_sub_sq_div_two_le_cos (x := s)]",
        "  have h0 := hmono (Set.left_mem_Ici) ht ht",
        "  simp only [Real.sin_zero] at h0; linarith",
    ]


def _emit_cos_quartic_upper_lemma(name: str, sin_cubic_name: str) -> list[str]:
    """Prove ``∀ t : ℝ, Real.cos t ≤ 1 - t ^ 2 / 2 + t ^ 4 / 24`` from ``sin_cubic_lower``."""
    return [
        f"have {name}_nonneg : ∀ t : ℝ, (0 : ℝ) ≤ t → "
        "Real.cos t ≤ 1 - t ^ 2 / 2 + t ^ 4 / 24 := by",
        "  intro t ht",
        "  have hmono : MonotoneOn "
        "(fun s : ℝ => (1 - s ^ 2 / 2 + s ^ 4 / 24) - Real.cos s) (Set.Ici 0) := by",
        "    apply monotoneOn_of_deriv_nonneg (convex_Ici 0)",
        "    · exact (((continuous_const.sub ((continuous_pow 2).div_const 2)).add "
        "((continuous_pow 4).div_const 24)).sub Real.continuous_cos).continuousOn",
        "    · exact ((((differentiable_const 1).sub ((differentiable_pow 2).div_const 2)).add "
        "((differentiable_pow 4).div_const 24)).sub Real.differentiable_cos).differentiableOn",
        "    · intro s hs",
        "      have hs0 : (0 : ℝ) ≤ s := le_of_lt (by simpa [interior_Ici] using hs)",
        "      have hd : HasDerivAt "
        "(fun z : ℝ => (1 - z ^ 2 / 2 + z ^ 4 / 24) - Real.cos z) "
        "(Real.sin s - (s - s ^ 3 / 6)) s := by",
        "        have h1 : HasDerivAt (fun z : ℝ => 1 - z ^ 2 / 2 + z ^ 4 / 24) "
        "(-s + s ^ 3 / 6) s := by",
        "          convert (((hasDerivAt_const s (1 : ℝ)).sub "
        "((hasDerivAt_pow 2 s).div_const 2)).add "
        "((hasDerivAt_pow 4 s).div_const 24)) using 1; ring",
        "        convert h1.sub (Real.hasDerivAt_cos s) using 1; ring",
        f"      rw [hd.deriv]; linarith [{sin_cubic_name} s hs0]",
        "  have h0 := hmono (Set.left_mem_Ici) ht ht",
        "  simp only [Real.cos_zero] at h0; linarith",
        f"have {name} : ∀ t : ℝ, Real.cos t ≤ 1 - t ^ 2 / 2 + t ^ 4 / 24 := by",
        "  intro t; by_cases ht : (0 : ℝ) ≤ t",
        f"  · exact {name}_nonneg t ht",
        f"  · have h := {name}_nonneg (-t) (by linarith); rw [Real.cos_neg] at h; linarith",
    ]


def _emit_elementary_witness_conjunct(
    small: Any,
    large: Any,
    strict: bool,
    witness: dict[str, Any],
    var_name: str,
    lo: Fraction,
    hi: Fraction,
    render_term: Callable[[Any, DialectKind], str],
    idx: int,
) -> list[str]:
    """Emit Lean/Mathlib proof lines for one elementary comparison conjunct."""
    var_s = lean_identifier(var_name)
    kind = str(witness["kind"])
    rel = "<" if strict else "≤"
    lines: list[str] = []

    def poly_step(name: str, poly: tuple[Fraction, ...], is_strict: bool) -> None:
        p_s = _render_poly_real(poly, var_s)
        r = "<" if is_strict else "≤"
        lines.append(f"have {name} : (0 : ℝ) {r} {p_s} := by")
        lines.extend(
            _emit_poly_nonneg_on_interval(poly, var_s, lo, hi, strict=is_strict, indent="  ")
        )

    small_call = _unwrap_transcendental_call(small)
    large_call = _unwrap_transcendental_call(large)

    if small_call is None and large_call is not None:
        fn, arg = large_call
        p_poly = _term_to_univariate_poly(small, var_name)
        u_poly = _term_to_univariate_poly(arg, var_name)
        assert p_poly is not None and u_poly is not None
        p_s = render_term(small, "mathlib-real")
        u_s = render_term(arg, "mathlib-real")
        p_real = _render_poly_real(p_poly, var_s)
        u_real = _render_poly_real(u_poly, var_s)
        lines.append(f"have hp_eq_{idx} : ({p_s}) = ({p_real}) := by ring")
        lines.append(f"have hu_eq_{idx} : ({u_s}) = ({u_real}) := by ring")

        if kind == "exp_add_one":
            diff_poly = _poly_add(_poly_add((Fraction(1),), u_poly), p_poly, Fraction(-1))
            poly_step(f"hdiff_{idx}", diff_poly, strict)
            lines.append(f"have hexp_{idx} := Real.add_one_le_exp ({u_s})")
            lines.append("linarith")
            return lines

        if kind == "exp_nonneg_taylor":
            n_terms = int(witness["terms"])
            t_poly = _taylor_poly_exp(u_poly, n_terms)
            poly_step(f"hu_nn_{idx}", u_poly, False)
            poly_step(f"hdiff_{idx}", _poly_add(t_poly, p_poly, Fraction(-1)), strict)
            t_u_s = " + ".join(
                f"({u_s}) ^ {k} / (({k} : ℕ).factorial : ℝ)" for k in range(n_terms)
            )
            lines += [
                f"have hexp_{idx} : ({t_u_s}) ≤ Real.exp ({u_s}) := by",
                f"  have h := Real.sum_le_exp_of_nonneg "
                f"(show (0 : ℝ) ≤ {u_s} by linarith) {n_terms}",
                "  simp only [Finset.sum_range_succ, Finset.sum_range_zero] at h; linarith",
                f"have ht_eq_{idx} : ({t_u_s}) = ({_render_poly_real(t_poly, var_s)}) := by "
                f"rw [hu_eq_{idx}]; norm_num [Nat.factorial]; ring",
                "linarith",
            ]
            return lines

        if kind == "exp_taylor_lower":
            n_terms = int(witness["terms"])
            u_lo, u_hi = _poly_bounds_on(u_poly, lo, hi)
            m_rad = max(abs(u_lo), abs(u_hi))
            rem = Fraction(2) * (m_rad**n_terms) / math.factorial(n_terms)
            poly_step(f"hu_lo_{idx}", _poly_add(u_poly, (u_lo,), Fraction(-1)), False)
            poly_step(f"hu_hi_{idx}", _poly_add((u_hi,), u_poly, Fraction(-1)), False)
            lines.append(f"have hulo_{idx} : {_lit_real(u_lo)} ≤ ({u_s}) := by linarith")
            lines.append(f"have huhi_{idx} : ({u_s}) ≤ {_lit_real(u_hi)} := by linarith")
            t_str, _ = _emit_symbolic_exp_trig_taylor(
                lines, "exp", u_s, m_rad, n_terms, f"ht_{idx}"
            )
            t_poly = _taylor_poly_exp(u_poly, n_terms)
            diff_poly = _poly_add(_poly_add(t_poly, (rem,), Fraction(-1)), p_poly, Fraction(-1))
            poly_step(f"hdiff_{idx}", diff_poly, strict)
            lines += [
                f"have ht_eq_{idx} : ({t_str}) = ({_render_poly_real(t_poly, var_s)}) := by "
                f"rw [hu_eq_{idx}]; ring",
                f"have ⟨herr_{idx}, _⟩ := abs_le.mp ht_{idx}_err",
                "linarith",
            ]
            return lines

        if kind == "log_deriv_mono":
            du_poly = _poly_deriv(u_poly)
            dp_poly = _poly_deriv(p_poly)
            num_poly = _poly_add(du_poly, _poly_mul(u_poly, dp_poly), Fraction(-1))
            lo_s = _lit_real(lo)
            hi_s = _lit_real(hi)
            u_z = _render_poly_real(u_poly, "z")
            p_z = _render_poly_real(p_poly, "z")
            u_s_var = _render_poly_real(u_poly, "s")
            du_s_var = _render_poly_real(du_poly, "s")
            dp_s_var = _render_poly_real(dp_poly, "s")
            u_cont = _poly_fun_prop_expr(u_poly, "cont")
            p_cont = _poly_fun_prop_expr(p_poly, "cont")
            u_diff = _poly_fun_prop_expr(u_poly, "diff")
            p_diff = _poly_fun_prop_expr(p_poly, "diff")
            u_hd = _poly_fun_prop_expr(u_poly, "deriv", "s")
            p_hd = _poly_fun_prop_expr(p_poly, "deriv", "s")
            u_pos_lines = _emit_poly_nonneg_on_interval(
                u_poly, "s", lo, hi, strict=True, indent="  "
            )
            num_nn_lines = _emit_poly_nonneg_on_interval(
                num_poly, "s", lo, hi, strict=False, indent="        "
            )
            lines += [
                f"have hu_pos_on_{idx} : ∀ s ∈ Set.Icc ({lo_s}) ({hi_s}), "
                f"(0 : ℝ) < ({u_s_var}) := by",
                "  intro s hs",
                "  have hs_lo := hs.1; have hs_hi := hs.2",
                *u_pos_lines,
                f"have hmono_{idx} : MonotoneOn (fun z : ℝ => Real.log ({u_z}) - ({p_z})) "
                f"(Set.Icc ({lo_s}) ({hi_s})) := by",
                f"  apply monotoneOn_of_deriv_nonneg (convex_Icc ({lo_s}) ({hi_s}))",
                f"  · exact (({u_cont}).continuousOn.log "
                f"(fun s hs => ne_of_gt (hu_pos_on_{idx} s hs))).sub ({p_cont}).continuousOn",
                f"  · exact (({u_diff}).differentiableOn.log "
                f"(fun s hs => ne_of_gt (hu_pos_on_{idx} s (interior_subset hs)))).sub "
                f"({p_diff}).differentiableOn",
                "  · intro s hs",
                "    have hs_mem := interior_subset hs",
                "    have hs_lo := hs_mem.1; have hs_hi := hs_mem.2",
                f"    have hu_pos_s : (0 : ℝ) < ({u_s_var}) := hu_pos_on_{idx} s hs_mem",
                f"    have hdu : HasDerivAt (fun z : ℝ => {u_z}) ({du_s_var}) s := by",
                f"      convert {u_hd} using 1; ring",
                f"    have hdp : HasDerivAt (fun z : ℝ => {p_z}) ({dp_s_var}) s := by",
                f"      convert {p_hd} using 1; ring",
                f"    have hd : HasDerivAt (fun z : ℝ => Real.log ({u_z}) - ({p_z})) "
                f"(({du_s_var}) / ({u_s_var}) - ({dp_s_var})) s := "
                "(hdu.log (ne_of_gt hu_pos_s)).sub hdp",
                "    rw [hd.deriv]",
                f"    have hnum_nn : (0 : ℝ) ≤ ({_render_poly_real(num_poly, 's')}) := by",
                *num_nn_lines,
                f"    have hrew : ({du_s_var}) / ({u_s_var}) - ({dp_s_var}) = "
                f"({_render_poly_real(num_poly, 's')}) / ({u_s_var}) := by",
                "      field_simp [ne_of_gt hu_pos_s]; ring",
                "    rw [hrew]; exact div_nonneg hnum_nn (le_of_lt hu_pos_s)",
                f"have h0_{idx} := hmono_{idx} (Set.left_mem_Icc.mpr (by norm_num)) "
                "⟨by linarith, by linarith⟩ (by linarith)",
                f"dsimp only at h0_{idx}",
                f"have hlo_u_{idx} : ({_render_poly_real(u_poly, lo_s)}) = 1 := by norm_num",
                f"have hlo_p_{idx} : ({_render_poly_real(p_poly, lo_s)}) ≤ 0 := by norm_num",
                f"rw [hlo_u_{idx}, Real.log_one] at h0_{idx}",
                f"rw [hu_eq_{idx}, hp_eq_{idx}]; linarith",
            ]
            return lines

        if kind == "log_via_exp_upper":
            n_terms = int(witness["terms"])
            p_lo, p_hi = _poly_bounds_on(p_poly, lo, hi)
            m_rad = max(abs(p_lo), abs(p_hi))
            rem = Fraction(2) * (m_rad**n_terms) / math.factorial(n_terms)
            poly_step(f"hu_pos_{idx}", u_poly, True)
            poly_step(f"hp_lo_{idx}", _poly_add(p_poly, (p_lo,), Fraction(-1)), False)
            poly_step(f"hp_hi_{idx}", _poly_add((p_hi,), p_poly, Fraction(-1)), False)
            lines.append(f"have hplo_{idx} : {_lit_real(p_lo)} ≤ ({p_s}) := by linarith")
            lines.append(f"have hphi_{idx} : ({p_s}) ≤ {_lit_real(p_hi)} := by linarith")
            t_str, _ = _emit_symbolic_exp_trig_taylor(
                lines, "exp", p_s, m_rad, n_terms, f"ht_{idx}"
            )
            exp_hi = _poly_add(_taylor_poly_exp(p_poly, n_terms), (rem,))
            poly_step(f"hdiff_{idx}", _poly_add(u_poly, exp_hi, Fraction(-1)), strict)
            t_exp_p = _render_poly_real(_taylor_poly_exp(p_poly, n_terms), var_s)
            lines += [
                f"have ht_eq_{idx} : ({t_str}) = ({t_exp_p}) := by rw [hp_eq_{idx}]; ring",
                f"have ⟨_, herr_{idx}⟩ := abs_le.mp ht_{idx}_err",
            ]
            if strict:
                lines.append(
                    f"exact (Real.lt_log_iff_exp_lt (show (0 : ℝ) < {u_s} by linarith)).mpr "
                    "(by linarith)"
                )
            else:
                lines.append(
                    f"exact (Real.le_log_iff_exp_le (show (0 : ℝ) < {u_s} by linarith)).mpr "
                    "(by linarith)"
                )
            return lines

        if kind == "sqrt_nonneg":
            poly_step(f"hp_le0_{idx}", tuple(-c for c in p_poly), strict)
            lines.append(f"have hsq0_{idx} := Real.sqrt_nonneg ({u_s})")
            lines.append("linarith")
            return lines

        if kind == "sqrt_sq_lower":
            diff_poly = _poly_add(u_poly, _poly_mul(p_poly, p_poly), Fraction(-1))
            poly_step(f"hdiff_{idx}", diff_poly, strict)
            if strict:
                lines += [
                    f"by_cases hneg_{idx} : ({p_s}) < 0",
                    f"· linarith [Real.sqrt_nonneg ({u_s})]",
                    f"· have hsq_lt : ({p_s}) ^ 2 < ({u_s}) := by "
                    f"nlinarith [hp_eq_{idx}, hu_eq_{idx}, hdiff_{idx}]",
                    "  exact (Real.lt_sqrt (by linarith)).mpr hsq_lt",
                ]
            else:
                lines += [
                    f"have hsq_le : ({p_s}) ^ 2 ≤ ({u_s}) := by "
                    f"nlinarith [hp_eq_{idx}, hu_eq_{idx}, hdiff_{idx}]",
                    "exact Real.le_sqrt_of_sq_le hsq_le",
                ]
            return lines

        if kind == "cos_quad_lower":
            u2 = _poly_mul(u_poly, u_poly)
            c2 = _poly_add((Fraction(1),), u2, Fraction(-1, 2))
            poly_step(f"hdiff_{idx}", _poly_add(c2, p_poly, Fraction(-1)), strict)
            lines += [
                f"have hcos_{idx} := Real.one_sub_sq_div_two_le_cos (x := {u_s})",
                f"have hc2_eq_{idx} : 1 - ({u_s}) ^ 2 / 2 = ({_render_poly_real(c2, var_s)}) := by "
                f"rw [hu_eq_{idx}]; ring",
                "linarith",
            ]
            return lines

        if kind == "sin_nonneg":
            poly_step(f"hu_nn_{idx}", u_poly, False)
            poly_step(f"hu_pi_{idx}", _poly_add((Fraction(3),), u_poly, Fraction(-1)), False)
            poly_step(f"hp_le0_{idx}", tuple(-c for c in p_poly), strict)
            lines += [
                f"have hsin_{idx} := Real.sin_nonneg_of_nonneg_of_le_pi "
                f"(show (0 : ℝ) ≤ {u_s} by linarith) "
                f"(by linarith [Real.pi_gt_three])",
                "linarith",
            ]
            return lines

        if kind == "sin_cubic_lower":
            u3 = _poly_pow(u_poly, 3)
            s3 = _poly_add(u_poly, u3, Fraction(-1, 6))
            poly_step(f"hu_nn_{idx}", u_poly, False)
            poly_step(f"hdiff_{idx}", _poly_add(s3, p_poly, Fraction(-1)), strict)
            lines.extend(_emit_sin_cubic_lower_lemma(f"hsin3_{idx}"))
            lines += [
                f"have hsin_lb_{idx} := hsin3_{idx} ({u_s}) (by linarith)",
                f"have hs3_eq_{idx} : ({u_s}) - ({u_s}) ^ 3 / 6 = "
                f"({_render_poly_real(s3, var_s)}) := by rw [hu_eq_{idx}]; ring",
                "linarith",
            ]
            return lines

    if small_call is not None and large_call is None:
        fn, arg = small_call
        u_poly = _term_to_univariate_poly(arg, var_name)
        q_poly = _term_to_univariate_poly(large, var_name)
        assert u_poly is not None and q_poly is not None
        u_s = render_term(arg, "mathlib-real")
        q_s = render_term(large, "mathlib-real")
        u_real = _render_poly_real(u_poly, var_s)
        q_real = _render_poly_real(q_poly, var_s)
        lines.append(f"have hu_eq_{idx} : ({u_s}) = ({u_real}) := by ring")
        lines.append(f"have hq_eq_{idx} : ({q_s}) = ({q_real}) := by ring")

        if kind == "exp_taylor_upper":
            n_terms = int(witness["terms"])
            u_lo, u_hi = _poly_bounds_on(u_poly, lo, hi)
            m_rad = max(abs(u_lo), abs(u_hi))
            rem = Fraction(2) * (m_rad**n_terms) / math.factorial(n_terms)
            poly_step(f"hu_lo_{idx}", _poly_add(u_poly, (u_lo,), Fraction(-1)), False)
            poly_step(f"hu_hi_{idx}", _poly_add((u_hi,), u_poly, Fraction(-1)), False)
            lines.append(f"have hulo_{idx} : {_lit_real(u_lo)} ≤ ({u_s}) := by linarith")
            lines.append(f"have huhi_{idx} : ({u_s}) ≤ {_lit_real(u_hi)} := by linarith")
            t_str, _ = _emit_symbolic_exp_trig_taylor(
                lines, "exp", u_s, m_rad, n_terms, f"ht_{idx}"
            )
            t_poly = _taylor_poly_exp(u_poly, n_terms)
            diff_poly = _poly_add(q_poly, _poly_add(t_poly, (rem,)), Fraction(-1))
            poly_step(f"hdiff_{idx}", diff_poly, strict)
            lines += [
                f"have ht_eq_{idx} : ({t_str}) = ({_render_poly_real(t_poly, var_s)}) := by "
                f"rw [hu_eq_{idx}]; ring",
                f"have ⟨_, herr_{idx}⟩ := abs_le.mp ht_{idx}_err",
                "linarith",
            ]
            return lines

        if kind == "log_sub_one":
            poly_step(f"hu_pos_{idx}", u_poly, True)
            diff_poly = _poly_add(q_poly, _poly_add(u_poly, (Fraction(-1),)), Fraction(-1))
            poly_step(f"hdiff_{idx}", diff_poly, strict)
            lines.append(
                f"have hlog_{idx} := Real.log_le_sub_one_of_pos (show (0 : ℝ) < {u_s} by linarith)"
            )
            lines.append("linarith")
            return lines

        if kind == "log_via_exp_nonneg":
            n_terms = int(witness["terms"])
            poly_step(f"hu_pos_{idx}", u_poly, True)
            poly_step(f"hq_nn_{idx}", q_poly, False)
            exp_lo = _taylor_poly_exp(q_poly, n_terms)
            poly_step(f"hdiff_{idx}", _poly_add(exp_lo, u_poly, Fraction(-1)), strict)
            t_q_s = " + ".join(
                f"({q_s}) ^ {k} / (({k} : ℕ).factorial : ℝ)" for k in range(n_terms)
            )
            lines += [
                f"have hexp_{idx} : ({t_q_s}) ≤ Real.exp ({q_s}) := by",
                f"  have h := Real.sum_le_exp_of_nonneg "
                f"(show (0 : ℝ) ≤ {q_s} by linarith) {n_terms}",
                "  simp only [Finset.sum_range_succ, Finset.sum_range_zero] at h; linarith",
                f"have ht_eq_{idx} : ({t_q_s}) = ({_render_poly_real(exp_lo, var_s)}) := by "
                f"rw [hq_eq_{idx}]; norm_num [Nat.factorial]; ring",
            ]
            if strict:
                lines.append(
                    f"exact (Real.log_lt_iff_lt_exp (show (0 : ℝ) < {u_s} by linarith)).mpr "
                    "(by linarith)"
                )
            else:
                lines.append(
                    f"exact (Real.log_le_iff_le_exp (show (0 : ℝ) < {u_s} by linarith)).mpr "
                    "(by linarith)"
                )
            return lines

        if kind == "log_via_exp_lower":
            n_terms = int(witness["terms"])
            q_lo, q_hi = _poly_bounds_on(q_poly, lo, hi)
            m_rad = max(abs(q_lo), abs(q_hi))
            rem = Fraction(2) * (m_rad**n_terms) / math.factorial(n_terms)
            poly_step(f"hu_pos_{idx}", u_poly, True)
            poly_step(f"hq_lo_{idx}", _poly_add(q_poly, (q_lo,), Fraction(-1)), False)
            poly_step(f"hq_hi_{idx}", _poly_add((q_hi,), q_poly, Fraction(-1)), False)
            lines.append(f"have hqlo_{idx} : {_lit_real(q_lo)} ≤ ({q_s}) := by linarith")
            lines.append(f"have hqhi_{idx} : ({q_s}) ≤ {_lit_real(q_hi)} := by linarith")
            t_str, _ = _emit_symbolic_exp_trig_taylor(
                lines, "exp", q_s, m_rad, n_terms, f"ht_{idx}"
            )
            exp_lo = _poly_add(_taylor_poly_exp(q_poly, n_terms), (rem,), Fraction(-1))
            poly_step(f"hdiff_{idx}", _poly_add(exp_lo, u_poly, Fraction(-1)), strict)
            t_exp_q = _render_poly_real(_taylor_poly_exp(q_poly, n_terms), var_s)
            lines += [
                f"have ht_eq_{idx} : ({t_str}) = ({t_exp_q}) := by rw [hq_eq_{idx}]; ring",
                f"have ⟨herr_{idx}, _⟩ := abs_le.mp ht_{idx}_err",
            ]
            if strict:
                lines.append(
                    f"exact (Real.log_lt_iff_lt_exp (show (0 : ℝ) < {u_s} by linarith)).mpr "
                    "(by linarith)"
                )
            else:
                lines.append(
                    f"exact (Real.log_le_iff_le_exp (show (0 : ℝ) < {u_s} by linarith)).mpr "
                    "(by linarith)"
                )
            return lines

        if kind == "sqrt_sq_upper":
            poly_step(f"hq_nn_{idx}", q_poly, False)
            diff_poly = _poly_add(_poly_mul(q_poly, q_poly), u_poly, Fraction(-1))
            poly_step(f"hdiff_{idx}", diff_poly, strict)
            if strict:
                lines += [
                    f"have hq_pos : (0 : ℝ) < ({q_s}) := by "
                    f"nlinarith [hq_eq_{idx}, hu_eq_{idx}, hq_nn_{idx}, hdiff_{idx}]",
                    f"exact (Real.sqrt_lt' hq_pos).mpr "
                    f"(by nlinarith [hq_eq_{idx}, hu_eq_{idx}, hdiff_{idx}])",
                ]
            else:
                lines += [
                    f"exact Real.sqrt_le_iff.mpr "
                    f"⟨by linarith, by nlinarith [hq_eq_{idx}, hu_eq_{idx}, hdiff_{idx}]⟩",
                ]
            return lines

        if kind == "sin_le_self":
            poly_step(f"hu_nn_{idx}", u_poly, False)
            poly_step(f"hdiff_{idx}", _poly_add(q_poly, u_poly, Fraction(-1)), strict)
            lines.append(f"have hsin_{idx} := Real.sin_le (show (0 : ℝ) ≤ {u_s} by linarith)")
            lines.append("linarith")
            return lines

        if kind == "sin_le_one":
            poly_step(f"hdiff_{idx}", _poly_add(q_poly, (Fraction(-1),)), strict)
            lines.append(f"have hsin_{idx} := Real.sin_le_one ({u_s})")
            lines.append("linarith")
            return lines

        if kind == "cos_le_one":
            poly_step(f"hdiff_{idx}", _poly_add(q_poly, (Fraction(-1),)), strict)
            lines.append(f"have hcos_{idx} := Real.cos_le_one ({u_s})")
            lines.append("linarith")
            return lines

        if kind == "cos_quartic_upper":
            u2 = _poly_mul(u_poly, u_poly)
            u4 = _poly_mul(u2, u2)
            c4 = _poly_add(_poly_add((Fraction(1),), u2, Fraction(-1, 2)), u4, Fraction(1, 24))
            poly_step(f"hdiff_{idx}", _poly_add(q_poly, c4, Fraction(-1)), strict)
            lines.extend(_emit_sin_cubic_lower_lemma(f"hsin3_{idx}"))
            lines.extend(_emit_cos_quartic_upper_lemma(f"hcos4_{idx}", f"hsin3_{idx}"))
            lines += [
                f"have hcos_ub_{idx} := hcos4_{idx} ({u_s})",
                f"have hc4_eq_{idx} : 1 - ({u_s}) ^ 2 / 2 + ({u_s}) ^ 4 / 24 = "
                f"({_render_poly_real(c4, var_s)}) := by rw [hu_eq_{idx}]; ring",
                "linarith",
            ]
            return lines

    raise UnsupportedTerm(
        f"unsupported elementary Taylor witness kind {kind!r} for relation {rel!r}"
    )


def _emit_transcendental_taylor_tactic(
    cert: Certificate,
    obligation: Obligation,
    dialect_kind: DialectKind,
    render_term: Callable[[Any, DialectKind], str],
) -> str:
    """Emit a Lean 4 / Mathlib tactic script replaying a ``transcendental-taylor`` cert."""
    if dialect_kind != "mathlib-real":
        raise UnsupportedTerm(
            "transcendental Taylor replay requires Mathlib (LANKY_LEAN_MATHLIB / mathlib=True)"
        )
    if not (
        isinstance(cert.proof, Discharge)
        and isinstance(cert.proof.justification, IntervalCert)
    ):
        raise UnsupportedTerm("certificate proof does not contain an IntervalCert")

    icert = cert.proof.justification
    if len(icert.bounds) != 1:
        raise UnsupportedTerm("transcendental Taylor replay requires a 1-variable interval box")
    ((var_name, (lo, hi)),) = icert.bounds.items()

    strategy = str(cert.metadata.get("strategy", ""))
    if strategy == "series_bounds":
        from lanky.backends.lean.printer import render_term as printer_render_term
        from lanky.prelude import Real
        from lanky.series_bounds import _call, _split, decided, read, script

        problem = read(var_name, obligation.hypotheses, obligation.goal)
        if problem is None:
            raise UnsupportedTerm("could not reconstruct series_bounds problem for Lean replay")
        reason = decided(problem)
        if reason is None:
            raise UnsupportedTerm("could not reconstruct verified series_bounds certificate")

        # Map each (function, scale) call to how Lean prints its argument
        arguments: dict[tuple[str, Fraction], str] = {}
        stack: list[Any] = [obligation.goal]
        while stack:
            node = stack.pop()
            called = _call(node)
            if called is not None:
                ((call_key, _),) = _split(node, var_name)[1].items()
                arguments[call_key] = printer_render_term(called[1], {var_name: Real}, True)
                continue
            if hasattr(node, "children"):
                stack.extend(node.children())
        return script(problem, reason, arguments)

    # Exact elementary Taylor/monotone witnesses
    raw_witnesses = cert.metadata.get("witnesses")
    if not isinstance(raw_witnesses, list | tuple) or not raw_witnesses:
        # Re-derive witnesses cleanly if metadata wasn't preserved across bare IntervalCert
        from lanky.oracles.intervals import _certify_single_transcendental_cmp

        derived: list[dict[str, Any]] = []
        for part in conjuncts(obligation.goal):
            if not isinstance(part, Comparison) or part.operator not in ("<=", "<", ">=", ">"):
                raise UnsupportedTerm(f"expected comparison in transcendental goal, got {part!r}")
            strict = part.operator in ("<", ">")
            small, large = (
                (part.left, part.right)
                if part.operator in ("<=", "<")
                else (part.right, part.left)
            )
            if isinstance(small, Abs):
                w1 = _certify_single_transcendental_cmp(
                    small.operand, large, strict, var_name, lo, hi
                )
                w2 = _certify_single_transcendental_cmp(
                    -small.operand, large, strict, var_name, lo, hi
                )
                if w1 is None or w2 is None:
                    raise UnsupportedTerm("could not derive elementary witness for Abs goal")
                derived.extend([w1, w2])
            else:
                w = _certify_single_transcendental_cmp(small, large, strict, var_name, lo, hi)
                if w is None:
                    raise UnsupportedTerm(f"could not derive elementary witness for {part!r}")
                derived.append(w)
        raw_witnesses = derived

    parts = list(conjuncts(obligation.goal))
    w_iter = iter(raw_witnesses)
    out: list[str] = []

    def emit_one_part(part: Any, idx: int) -> list[str]:
        if not isinstance(part, Comparison) or part.operator not in ("<=", "<", ">=", ">"):
            raise UnsupportedTerm(f"expected comparison in transcendental goal, got {part!r}")
        strict = part.operator in ("<", ">")
        small, large = (
            (part.left, part.right) if part.operator in ("<=", "<") else (part.right, part.left)
        )
        if isinstance(small, Abs):
            w1 = next(w_iter)
            w2 = next(w_iter)
            b1 = _emit_elementary_witness_conjunct(
                small.operand, large, strict, w1, var_name, lo, hi, render_term, idx * 2
            )
            b2 = _emit_elementary_witness_conjunct(
                -small.operand, large, strict, w2, var_name, lo, hi, render_term, idx * 2 + 1
            )
            lemma = "abs_lt.mpr" if strict else "abs_le.mpr"
            return [
                f"refine {lemma} ⟨?_, ?_⟩",
                f"· {b2[0]}",
                *(f"  {line}" for line in b2[1:]),
                f"· {b1[0]}",
                *(f"  {line}" for line in b1[1:]),
            ]
        w = next(w_iter)
        return _emit_elementary_witness_conjunct(
            small, large, strict, w, var_name, lo, hi, render_term, idx
        )

    if len(parts) == 1:
        return "\n".join(emit_one_part(parts[0], 0))

    for idx, part in enumerate(parts):
        sub = emit_one_part(part, idx)
        if idx < len(parts) - 1:
            out.append("constructor")
        out.append(f"· {sub[0]}")
        out.extend(f"  {line}" for line in sub[1:])
    return "\n".join(out)
