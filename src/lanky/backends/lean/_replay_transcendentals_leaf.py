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
from fractions import Fraction
from typing import Any, Literal

from lanky.backends.lean.printer import UnsupportedTerm
from lanky.intervals.elem import _exp_bounds, _log_bounds
from lanky.ir.nodes import Add, Elementary, OpaqueCall, Power, Product
from lanky.oracles.intervals import (
    _unwrap_transcendental_call,
)

DialectKind = Literal["core-int", "core-rat", "mathlib-real"]

__all__ = [
    "_has_transcendental",
    "emit_transcendental_leaf_bound",
]

_TRIG_SIGNS = {
    "exp": (1, 1, 1, 1),
    "cos": (1, 0, -1, 0),
    "sin": (0, 1, 0, -1),
}


_EXTRA_TRANSCENDENTAL_NAMES = frozenset({"sin", "cos", "tan", "sinh", "cosh", "tanh"})


def _has_transcendental(node: Any) -> bool:
    """Return True if ``node`` contains elementary, trig, or hyperbolic transcendentals."""
    from lanky.ir.nodes import Call, OpaqueCall, Term, Var

    if not isinstance(node, Term):
        return False
    if _unwrap_transcendental_call(node) is not None:
        return True
    if (
        isinstance(node, Call)
        and isinstance(node.function, Var)
        and node.function.name in _EXTRA_TRANSCENDENTAL_NAMES
        and len(node.parameters) == 1
    ):
        return True
    if (
        isinstance(node, OpaqueCall)
        and node.symbol.name in _EXTRA_TRANSCENDENTAL_NAMES
        and len(node.arguments) == 1
    ):
        return True
    return any(_has_transcendental(child) for child in node.children())


def _lit_real(q: Fraction | int) -> str:
    f = q if isinstance(q, Fraction) else Fraction(q)
    if f.denominator == 1:
        return f"({f.numerator} : ℝ)"
    return f"(({f.numerator} : ℝ) / ({f.denominator} : ℝ))"


def _round_down_dyadic(q: Fraction, bits: int = 16) -> Fraction:
    scale = 1 << bits
    return Fraction(math.floor(q * scale), scale)


def _round_up_dyadic(q: Fraction, bits: int = 16) -> Fraction:
    scale = 1 << bits
    return Fraction(math.ceil(q * scale), scale)


def _sqrt_rational_bounds(a: Fraction, b: Fraction, bits: int = 16) -> tuple[Fraction, Fraction]:
    """Compute compact rationals ``lo, hi >= 0`` with ``lo^2 <= a`` and ``b <= hi^2``."""
    scale = 1 << bits
    # Exact square root check when a or b is a perfect rational square
    a_prod = a.numerator * a.denominator
    a_root = math.isqrt(a_prod)
    if a_root * a_root == a_prod:
        lo = Fraction(a_root, a.denominator)
    else:
        lo_num = math.isqrt((a.numerator * scale * scale) // a.denominator)
        lo = Fraction(lo_num, scale)
        while lo * lo > a:
            lo -= Fraction(1, scale)

    b_prod = b.numerator * b.denominator
    b_root = math.isqrt(b_prod)
    if b_root * b_root == b_prod:
        hi = Fraction(b_root, b.denominator)
    else:
        hi_num = math.isqrt((b.numerator * scale * scale) // b.denominator)
        hi = Fraction(hi_num, scale)
        while hi * hi < b:
            hi += Fraction(1, scale)
    return lo, hi


def _taylor_terms_for_point(q: Fraction, target_err: Fraction = Fraction(1, 1 << 14)) -> int:
    m = abs(q)
    n = max(4, math.ceil(2 * m) + 2)
    while n < 24 and Fraction(2) * (m**n) / math.factorial(n) > target_err:
        n += 1
    return n


def _taylor_eval_exp(q: Fraction, terms: int) -> Fraction:
    total = Fraction(0)
    p = Fraction(1)
    for k in range(terms):
        total += p / math.factorial(k)
        p *= q
    return total


def _emit_point_exp_bounds(
    lines: list[str],
    q: Fraction,
    prefix: str,
    want_lower: bool,
    want_upper: bool,
    terms: int | None = None,
) -> tuple[Fraction, Fraction]:
    """Emit Lean/Mathlib proofs of ``lo ≤ Real.exp q`` and/or ``Real.exp q ≤ hi``."""
    q_s = _lit_real(q)
    if q == 0:
        if want_lower:
            lines.append(
                f"have {prefix}_lo : (1 : ℝ) ≤ Real.exp {q_s} := by "
                "rw [show ((0 : ℝ)) = 0 from rfl, Real.exp_zero]"
            )
        if want_upper:
            lines.append(
                f"have {prefix}_hi : Real.exp {q_s} ≤ (1 : ℝ) := by "
                "rw [show ((0 : ℝ)) = 0 from rfl, Real.exp_zero]"
            )
        return Fraction(1), Fraction(1)

    n = _taylor_terms_for_point(q) if terms is None else terms
    m = abs(q)
    while 2 * m > n + 1:
        n += 1
    t_val = _taylor_eval_exp(q, n)
    rem = Fraction(2) * (m**n) / math.factorial(n)

    if want_lower and not want_upper and q > 0:
        lo = t_val
        lines += [
            f"have {prefix}_lo : {_lit_real(lo)} ≤ Real.exp {q_s} := by",
            f"  have hsum := Real.sum_le_exp_of_nonneg (show (0 : ℝ) ≤ {q_s} by norm_num) {n}",
            "  simp only [Finset.sum_range_succ, Finset.sum_range_zero, Nat.factorial] at hsum",
            "  norm_num at hsum ⊢; linarith",
        ]
        return lo, t_val + rem

    lo = t_val if q > 0 else (t_val - rem)
    hi = t_val + rem
    sums = "Finset.sum_range_succ, Finset.sum_range_zero, Nat.factorial"
    lines += [
        f"have {prefix}_err : |Real.exp {q_s} - {_lit_real(t_val)}| ≤ {_lit_real(rem)} := by",
        f"  have hbd := Complex.exp_bound' (x := ({q_s} : ℂ)) (n := {n}) (by",
        "    rw [Complex.norm_real, Real.norm_eq_abs]; norm_num)",
        f"  have hrew : Complex.exp ({q_s} : ℂ) - ∑ m ∈ Finset.range {n}, "
        f"({q_s} : ℂ) ^ m / (m.factorial : ℂ) = ((Real.exp {q_s} - {_lit_real(t_val)} : ℝ) : ℂ) "
        ":= by",
        f"    rw [← Complex.ofReal_exp]; simp only [{sums}]; push_cast; ring",
        "  rw [hrew, Complex.norm_real, Real.norm_eq_abs] at hbd",
        "  rw [Complex.norm_real, Real.norm_eq_abs] at hbd",
        f"  have hnum : |({q_s})| ^ {n} / (({n} : ℕ).factorial : ℝ) * 2 = "
        f"{_lit_real(rem)} := by norm_num [Nat.factorial]",
        "  linarith",
    ]
    if want_lower:
        lines.append(
            f"have {prefix}_lo : {_lit_real(lo)} ≤ Real.exp {q_s} := by "
            f"have ⟨h1, _⟩ := abs_le.mp {prefix}_err; linarith"
        )
    if want_upper:
        lines.append(
            f"have {prefix}_hi : Real.exp {q_s} ≤ {_lit_real(hi)} := by "
            f"have ⟨_, h2⟩ := abs_le.mp {prefix}_err; linarith"
        )
    return lo, hi


def _emit_symbolic_exp_trig_taylor(
    lines: list[str],
    fn: str,
    arg_s: str,
    m_rad: Fraction,
    terms: int,
    prefix: str,
) -> tuple[str, Fraction]:
    """Emit Mathlib proof of ``|Real.<fn> arg_s - T_N(arg_s)| ≤ R_N`` via ``Complex.exp_bound'``."""
    rem = Fraction(2) * (m_rad**terms) / math.factorial(terms)
    m_s = _lit_real(m_rad)
    rem_s = _lit_real(rem)

    def _poly_str(fn_name: str) -> str:
        s = _TRIG_SIGNS[fn_name]
        parts = [
            f"({_lit_real(Fraction(s[k % 4], math.factorial(k)))} * ({arg_s}) ^ {k})"
            for k in range(terms)
            if s[k % 4] != 0
        ]
        return " + ".join(parts) if parts else "(0 : ℝ)"

    t_str = _poly_str(fn)
    sums = "Finset.sum_range_succ, Finset.sum_range_zero, Nat.factorial"

    if fn == "exp":
        angle = f"(({arg_s}) : ℂ)"
        lines += [
            f"have {prefix}_abs : |{arg_s}| ≤ {m_s} := abs_le.mpr ⟨by linarith, by linarith⟩",
            f"have {prefix}_err : |Real.exp ({arg_s}) - ({t_str})| ≤ {rem_s} := by",
            f"  have hnorm : ‖{angle}‖ ≤ {m_s} := by simpa using {prefix}_abs",
            f"  have hbd := Complex.exp_bound' (x := {angle}) (n := {terms}) (by",
            "    rw [div_le_iff₀ (by positivity)]; push_cast; linarith)",
            f"  have hnum : ‖{angle}‖ ^ {terms} / (({terms} : ℕ).factorial : ℝ) * 2 "
            f"≤ {rem_s} := by",
            f"    calc ‖{angle}‖ ^ {terms} / (({terms} : ℕ).factorial : ℝ) * 2",
            f"        ≤ {m_s} ^ {terms} / (({terms} : ℕ).factorial : ℝ) * 2 := by gcongr",
            "      _ = _ := by norm_num [Nat.factorial]",
            f"  have hrew : Complex.exp {angle} - ∑ m ∈ Finset.range {terms}, "
            f"{angle} ^ m / (m.factorial : ℂ) = "
            f"((Real.exp ({arg_s}) - ({t_str}) : ℝ) : ℂ) := by",
            f"    rw [← Complex.ofReal_exp]; simp only [{sums}]; push_cast; ring",
            "  rw [hrew, Complex.norm_real, Real.norm_eq_abs] at hbd",
            "  linarith",
        ]
        return t_str, rem

    cos_str = _poly_str("cos")
    sin_str = _poly_str("sin")
    angle = f"((({arg_s}) : ℂ) * Complex.I)"
    turns = ("1", "Complex.I", "-1", "-Complex.I")
    part = "re" if fn == "cos" else "im"
    i_lines: list[str] = []
    for m_idx in range(terms):
        around = (
            f"rw [show {m_idx} = 4 * {m_idx // 4} + {m_idx % 4} from rfl, pow_add, pow_mul, "
            "Complex.I_pow_four]; "
            if m_idx >= 4
            else ""
        )
        i_lines.append(
            f"  have {prefix}_i{m_idx} : Complex.I ^ {m_idx} = {turns[m_idx % 4]} := by "
            f"{around}simp [pow_succ]"
        )
    i_names = ", ".join(f"{prefix}_i{m_idx}" for m_idx in range(terms))
    lines += [
        f"have {prefix}_abs : |{arg_s}| ≤ {m_s} := abs_le.mpr ⟨by linarith, by linarith⟩",
        f"have {prefix}_err : |Real.{fn} ({arg_s}) - ({t_str})| ≤ {rem_s} := by",
        f"  have hnorm : ‖{angle}‖ ≤ {m_s} := by simpa using {prefix}_abs",
        f"  have hbd := Complex.exp_bound' (x := {angle}) (n := {terms}) (by",
        "    rw [div_le_iff₀ (by positivity)]; push_cast; linarith)",
        f"  have hnum : ‖{angle}‖ ^ {terms} / (({terms} : ℕ).factorial : ℝ) * 2 ≤ {rem_s} := by",
        f"    calc ‖{angle}‖ ^ {terms} / (({terms} : ℕ).factorial : ℝ) * 2",
        f"        ≤ {m_s} ^ {terms} / (({terms} : ℕ).factorial : ℝ) * 2 := by gcongr",
        "      _ = _ := by norm_num [Nat.factorial]",
        *i_lines,
        f"  have htwo : Complex.exp {angle} - ∑ m ∈ Finset.range {terms}, "
        f"{angle} ^ m / (m.factorial : ℂ) = "
        f"((Real.cos ({arg_s}) - ({cos_str}) : ℝ) : ℂ) + "
        f"((Real.sin ({arg_s}) - ({sin_str}) : ℝ) : ℂ) * Complex.I := by",
        "    rw [Complex.exp_mul_I, ← Complex.ofReal_cos, ← Complex.ofReal_sin]",
        f"    simp only [{sums}, mul_pow, {i_names}]",
        "    push_cast; ring",
        f"  have hpart : ∀ a b : ℝ, ((a : ℂ) + (b : ℂ) * Complex.I).{part} = "
        f"{'a' if fn == 'cos' else 'b'} := by intro a b; simp",
        "  have hle_norm : |Real."
        f"{fn} ({arg_s}) - ({t_str})| ≤ ‖Complex.exp {angle} - "
        f"∑ m ∈ Finset.range {terms}, {angle} ^ m / (m.factorial : ℂ)‖ := by",
        "    rw [htwo]",
        f"    refine le_trans (le_of_eq ?_) (Complex.abs_{part}_le_norm _)",
        "    rw [hpart]",
        "  linarith",
    ]
    return t_str, rem


def _poly_term_from_coeffs(
    arg: Any, fn: str, terms: int
) -> Any:
    signs = _TRIG_SIGNS[fn]
    addends: list[Any] = []
    for k in range(terms):
        s = signs[k % 4]
        if s == 0:
            continue
        coeff = Fraction(s, math.factorial(k))
        if k == 0:
            addends.append(coeff)
        elif k == 1:
            addends.append(Product((coeff, arg)))
        else:
            addends.append(Product((coeff, Power(arg, k))))
    if not addends:
        return Fraction(0)
    if len(addends) == 1:
        return addends[0]
    return Add(tuple(addends))


def emit_transcendental_leaf_bound(
    emitter: Any,
    expr: Elementary | OpaqueCall,
) -> tuple[Fraction, Fraction]:
    """Emit Mathlib bounds ``lo ≤ f(u) ∧ f(u) ≤ hi`` inside ``_IntervalLeafEmitter``."""
    if emitter.dialect != "mathlib-real":
        raise UnsupportedTerm(
            "transcendental interval Lean replay requires Mathlib "
            "(LANKY_LEAN_MATHLIB / mathlib=True)"
        )
    unwrapped = _unwrap_transcendental_call(expr)
    if unwrapped is None:
        raise UnsupportedTerm(f"unsupported elementary call in interval replay: {expr}")
    fn, arg = unwrapped
    a, b = emitter.bound_expr(arg)
    arg_s = emitter._render_term(arg, emitter.dialect)
    expr_s = emitter._render_term(expr, emitter.dialect)

    if fn == "sqrt":
        if a < 0:
            raise UnsupportedTerm(f"sqrt argument enclosure [{a}, {b}] is not nonnegative")
        lo, hi = _sqrt_rational_bounds(a, b, bits=16)
        hb = emitter._fresh("hsqrt")
        emitter.lines += [
            f"have {hb}_lo : {_lit_real(lo)} ≤ {expr_s} := "
            "Real.le_sqrt_of_sq_le (by nlinarith)",
            f"have {hb}_hi : {expr_s} ≤ {_lit_real(hi)} := "
            "Real.sqrt_le_iff.mpr ⟨by norm_num, by nlinarith⟩",
        ]
        return lo, hi

    if fn == "exp":
        p_lo = emitter._fresh("hexp_a")
        p_hi = emitter._fresh("hexp_b")
        lo_a, _ = _emit_point_exp_bounds(
            emitter.lines, a, p_lo, want_lower=True, want_upper=False
        )
        _, hi_b = _emit_point_exp_bounds(
            emitter.lines, b, p_hi, want_lower=False, want_upper=True
        )
        hb = emitter._fresh("hexp")
        emitter.lines += [
            f"have {hb}_lo : {_lit_real(lo_a)} ≤ {expr_s} := "
            f"le_trans {p_lo}_lo (Real.exp_le_exp.mpr (by linarith))",
            f"have {hb}_hi : {expr_s} ≤ {_lit_real(hi_b)} := "
            f"le_trans (Real.exp_le_exp.mpr (by linarith)) {p_hi}_hi",
        ]
        return lo_a, hi_b

    if fn == "log":
        if a <= 0:
            raise UnsupportedTerm(f"log argument enclosure [{a}, {b}] is not strictly positive")
        hb = emitter._fresh("hlog")
        if a == 1:
            lo = Fraction(0)
            emitter.lines.append(
                f"have {hb}_lo : (0 : ℝ) ≤ {expr_s} := by "
                f"rw [← Real.log_one]; exact Real.log_le_log (by norm_num) (by linarith)"
            )
        else:
            raw_lo, _ = _log_bounds(a)
            lo = _round_down_dyadic(raw_lo - Fraction(1, 1 << 12), bits=12)
            # Ensure exp(lo) <= a strictly with comfortable margin for concrete Taylor bound
            while _exp_bounds(lo)[1] >= a:
                lo -= Fraction(1, 1 << 10)
            p_a = emitter._fresh("hlog_ea")
            _, exp_lo_hi = _emit_point_exp_bounds(
                emitter.lines, lo, p_a, want_lower=False, want_upper=True
            )
            while exp_lo_hi > a:
                lo -= Fraction(1, 1 << 10)
                p_a = emitter._fresh("hlog_ea")
                _, exp_lo_hi = _emit_point_exp_bounds(
                    emitter.lines, lo, p_a, want_lower=False, want_upper=True
                )
            emitter.lines += [
                f"have {hb}_a : {_lit_real(lo)} ≤ Real.log {_lit_real(a)} := "
                f"(Real.le_log_iff_exp_le (by norm_num)).mpr (by linarith [{p_a}_hi])",
                f"have {hb}_lo : {_lit_real(lo)} ≤ {expr_s} := "
                f"le_trans {hb}_a (Real.log_le_log (by norm_num) (by linarith))",
            ]

        if b == 1:
            hi = Fraction(0)
            emitter.lines.append(
                f"have {hb}_hi : {expr_s} ≤ (0 : ℝ) := by "
                f"rw [← Real.log_one]; exact Real.log_le_log (by linarith) (by linarith)"
            )
        else:
            _, raw_hi = _log_bounds(b)
            hi = _round_up_dyadic(raw_hi + Fraction(1, 1 << 12), bits=12)
            while _exp_bounds(hi)[0] <= b:
                hi += Fraction(1, 1 << 10)
            p_b = emitter._fresh("hlog_eb")
            exp_hi_lo, _ = _emit_point_exp_bounds(
                emitter.lines, hi, p_b, want_lower=True, want_upper=False
            )
            while exp_hi_lo < b:
                hi += Fraction(1, 1 << 10)
                p_b = emitter._fresh("hlog_eb")
                exp_hi_lo, _ = _emit_point_exp_bounds(
                    emitter.lines, hi, p_b, want_lower=True, want_upper=False
                )
            emitter.lines += [
                f"have {hb}_b : Real.log {_lit_real(b)} ≤ {_lit_real(hi)} := "
                f"(Real.log_le_iff_le_exp (by norm_num)).mpr (by linarith [{p_b}_lo])",
                f"have {hb}_hi : {expr_s} ≤ {_lit_real(hi)} := "
                f"le_trans (Real.log_le_log (by linarith) (by linarith)) {hb}_b",
            ]
        return lo, hi

    # sin or cos: Taylor polynomial + Complex.exp_bound' remainder + polynomial enclosure
    m_rad = max(abs(a), abs(b))
    terms = max(6, math.ceil(2 * m_rad) + 2)
    while (
        terms < 16
        and Fraction(2) * (m_rad**terms) / math.factorial(terms) > Fraction(1, 1 << 10)
    ):
        terms += 1
    pref = emitter._fresh(f"h{fn}")
    t_str, rem = _emit_symbolic_exp_trig_taylor(emitter.lines, fn, arg_s, m_rad, terms, pref)
    poly_term = _poly_term_from_coeffs(arg, fn, terms)
    p_lo, p_hi = emitter.bound_expr(poly_term)
    poly_term_s = emitter._render_term(poly_term, emitter.dialect)
    lo = max(Fraction(-1), p_lo - rem)
    hi = min(Fraction(1), p_hi + rem)
    emitter.lines += [
        f"have {pref}_peq : ({t_str}) = {poly_term_s} := by ring",
        f"have {pref}_lo : {_lit_real(lo)} ≤ {expr_s} := by",
        f"  have ⟨h1, _⟩ := abs_le.mp {pref}_err",
        f"  have htriv := Real.neg_one_le_{fn} ({arg_s})",
        "  linarith",
        f"have {pref}_hi : {expr_s} ≤ {_lit_real(hi)} := by",
        f"  have ⟨_, h2⟩ := abs_le.mp {pref}_err",
        f"  have htriv := Real.{fn}_le_one ({arg_s})",
        "  linarith",
    ]
    return lo, hi


