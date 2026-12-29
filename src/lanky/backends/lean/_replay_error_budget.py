"""Lean 4 proof replay for :class:`~lanky.proof_ir.ErrorBudgetCert`.

Discharges classical analytical truncation error envelopes into standalone,
zero-``sorry``, zero-custom-``axiom`` Lean 4 theorems (both zero-Mathlib
``core-rat`` and Mathlib ``mathlib-real``):

* **Multipole / local-ball truncation**:
  ``M * (r / R) ^ (p + 1) / (1 - r / R) <= target`` via :math:`O(\\log p)`
  outward-rounded rational binary exponentiation.
* **Bernstein ellipse**:
  ``2 * M / (rho ^ p * (rho - 1)) <= target`` via :math:`O(\\log p)`
  downward-rounded rational binary exponentiation.
* **Periodic trapezoidal strip**:
  ``2 * M * exp(-2 * pi * a * N) <= target`` using exact rational
  ``(1 + x_lo / k) ^ (-k)`` / Taylor upper bounds in ``core-rat`` and genuine
  ``Real.exp`` + ``Real.pi_gt_d4`` / ``Real.add_one_le_exp`` /
  ``Real.sum_le_exp_of_nonneg`` in ``mathlib-real``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from fractions import Fraction
from typing import Any, Literal

from lanky.backends.lean.printer import UnsupportedTerm
from lanky.ir.nodes import (
    Abs,
    Add,
    Comparison,
    Elementary,
    Power,
    Product,
    Quotient,
    Var,
)
from lanky.prelude import Real
from lanky.proof_ir.error_budget import ErrorBudgetCert
from lanky.proof_ir.types import Certificate, Discharge, Obligation, Origin

DialectKind = Literal["core-int", "core-rat", "mathlib-real"]

__all__ = [
    "_G0",
    "_emit_div_le",
    "_emit_error_budget_tactic",
    "_emit_pow_lower",
    "_emit_pow_upper",
    "_round_down_sig",
    "_round_up_sig",
    "error_budget_obligation",
]

_G0 = "grind (ematch := 0) (splits := 0)"


# {{{ Compact rational outward rounding & O(log n) binary-exponentiation emitters


def _round_up_sig(q: Fraction, sig_bits: int = 56) -> Fraction:
    """Return a compact rational ``r >= q`` with at most ~``sig_bits`` significant bits."""
    if q <= 0:
        return Fraction(0)
    if q.numerator.bit_length() <= sig_bits + 8 and q.denominator.bit_length() <= sig_bits + 8:
        return q
    exp2 = q.numerator.bit_length() - q.denominator.bit_length()
    shift = sig_bits - exp2
    if shift >= 0:
        num = q.numerator << shift
        scaled = (num + q.denominator - 1) // q.denominator
        return Fraction(scaled, 1 << shift)
    denom = q.denominator << (-shift)
    scaled = (q.numerator + denom - 1) // denom
    return Fraction(scaled << (-shift), 1)


def _round_down_sig(q: Fraction, sig_bits: int = 56) -> Fraction:
    """Return a compact rational ``0 <= r <= q`` with at most ~``sig_bits`` significant bits."""
    if q <= 0:
        return Fraction(0)
    if q.numerator.bit_length() <= sig_bits + 8 and q.denominator.bit_length() <= sig_bits + 8:
        return q
    exp2 = q.numerator.bit_length() - q.denominator.bit_length()
    shift = sig_bits - exp2
    if shift >= 0:
        scaled = (q.numerator << shift) // q.denominator
        return Fraction(scaled, 1 << shift)
    denom = q.denominator << (-shift)
    scaled = q.numerator // denom
    return Fraction(scaled << (-shift), 1)


def _emit_div_le(
    lines: list[str],
    num_str: str,
    den_str: str,
    rhs_str: str,
    *,
    den_pos_hyp: str,
    mul_le_hyp: str,
    target_hyp: str,
    dialect: DialectKind,
    fmt_fraction: Callable[[Fraction | int, DialectKind], str],
) -> None:
    """Emit ``have <target_hyp> : num / den <= rhs`` from ``den > 0`` and ``num <= rhs * den``."""
    if dialect == "mathlib-real":
        lines.append(
            f"have {target_hyp} : {num_str} / {den_str} ≤ {rhs_str} := "
            f"(div_le_iff₀ {den_pos_hyp}).mpr {mul_le_hyp}"
        )
        return
    zero = fmt_fraction(0, dialect)
    hne = f"{target_hyp}_ne"
    hcan = f"{target_hyp}_can"
    lines.append(f"have {hne} : {den_str} ≠ {zero} := by {_G0}")
    lines.append(f"have {hcan} := Rat.div_mul_cancel {hne} (a := {num_str})")
    lines.append(f"have {target_hyp} : {num_str} / {den_str} ≤ {rhs_str} := by")
    lines.append(f"  by_cases hc : {num_str} / {den_str} ≤ {rhs_str}")
    lines.append("  · exact hc")
    lines.append(
        f"  · have hbad := Rat.mul_pos (show {zero} < {num_str} / {den_str} - {rhs_str} by {_G0}) "
        f"{den_pos_hyp}"
    )
    lines.append(f"    {_G0}")


def _emit_pow_upper(
    lines: list[str],
    base_str: str,
    base_q: Fraction,
    exp: int,
    *,
    dialect: DialectKind,
    fmt_fraction: Callable[[Fraction | int, DialectKind], str],
    prefix: str,
    sig_bits: int = 56,
) -> tuple[str, Fraction]:
    """Emit an O(log exp) proof of ``base_str ^ exp <= upper_q`` for ``base_q >= 0``."""
    zero = fmt_fraction(0, dialect)
    lit = lambda q: fmt_fraction(q, dialect)  # noqa: E731
    tac_num = "norm_num" if dialect == "mathlib-real" else _G0
    if exp == 0:
        h = f"{prefix}_p0"
        lines.append(f"have {h} : {base_str} ^ 0 ≤ {lit(1)} := by {tac_num}")
        return h, Fraction(1)
    if base_q == 0:
        h = f"{prefix}_p0"
        lines.append(f"have {h} : {base_str} ^ {exp} ≤ {zero} := by {tac_num}")
        return h, Fraction(0)

    bits = bin(exp)[3:]
    cur_exp = 1
    cur_u = _round_up_sig(base_q, sig_bits)
    h_cur = f"{prefix}_u1"
    h_nn = f"{prefix}_nn1"
    lines.append(f"have {h_nn} : {zero} ≤ {base_str} ^ 1 := by {tac_num}")
    lines.append(f"have {h_cur} : {base_str} ^ 1 ≤ {lit(cur_u)} := by {tac_num}")

    step = 0
    for bit in bits:
        step += 1
        next_exp = cur_exp * 2
        next_u = _round_up_sig(cur_u * cur_u, sig_bits)
        h_next = f"{prefix}_usq_{step}"
        h_next_nn = f"{prefix}_nnsq_{step}"
        if dialect == "mathlib-real":
            lines.append(f"have {h_next_nn} : {zero} ≤ {base_str} ^ {next_exp} := by positivity")
            lines.append(f"have {h_next} : {base_str} ^ {next_exp} ≤ {lit(next_u)} := by")
            lines.append(
                f"  calc {base_str} ^ {next_exp} = ({base_str} ^ {cur_exp}) ^ 2 := by ring"
            )
            lines.append(f"    _ ≤ ({lit(cur_u)}) ^ 2 := pow_le_pow_left₀ {h_nn} {h_cur} 2")
            lines.append(f"    _ ≤ {lit(next_u)} := by norm_num")
        else:
            lines.append(f"have {h_next_nn} : {zero} ≤ {base_str} ^ {next_exp} := by")
            lines.append(
                f"  have heq : {base_str} ^ {next_exp} = "
                f"({base_str} ^ {cur_exp}) * ({base_str} ^ {cur_exp}) := by {_G0}"
            )
            lines.append(f"  have hm := Rat.mul_nonneg {h_nn} {h_nn}")
            lines.append(f"  {_G0}")
            lines.append(f"have {h_next} : {base_str} ^ {next_exp} ≤ {lit(next_u)} := by")
            lines.append(
                f"  have heq : {base_str} ^ {next_exp} = "
                f"({base_str} ^ {cur_exp}) * ({base_str} ^ {cur_exp}) := by {_G0}"
            )
            lines.append(
                f"  have hw := Rat.mul_nonneg "
                f"(show {zero} ≤ {lit(cur_u)} - {base_str} ^ {cur_exp} by {_G0}) "
                f"(show {zero} ≤ {lit(cur_u)} + {base_str} ^ {cur_exp} by {_G0})"
            )
            lines.append(f"  have hnum : {lit(cur_u)} * {lit(cur_u)} ≤ {lit(next_u)} := by {_G0}")
            lines.append(f"  {_G0}")
        cur_exp, cur_u, h_cur, h_nn = next_exp, next_u, h_next, h_next_nn

        if bit == "1":
            next_exp = cur_exp + 1
            next_u = _round_up_sig(cur_u * base_q, sig_bits)
            h_next = f"{prefix}_umul_{step}"
            h_next_nn = f"{prefix}_nnmul_{step}"
            if dialect == "mathlib-real":
                lines.append(
                    f"have {h_next_nn} : {zero} ≤ {base_str} ^ {next_exp} := by positivity"
                )
                lines.append(f"have {h_next} : {base_str} ^ {next_exp} ≤ {lit(next_u)} := by")
                lines.append(
                    f"  calc {base_str} ^ {next_exp} = ({base_str} ^ {cur_exp}) * {base_str} "
                    f":= by ring"
                )
                lines.append(
                    f"    _ ≤ {lit(cur_u)} * {base_str} := "
                    f"mul_le_mul_of_nonneg_right {h_cur} (by norm_num)"
                )
                lines.append(f"    _ ≤ {lit(next_u)} := by norm_num")
            else:
                lines.append(f"have {h_next_nn} : {zero} ≤ {base_str} ^ {next_exp} := by")
                lines.append(
                    f"  have heq : {base_str} ^ {next_exp} = "
                    f"({base_str} ^ {cur_exp}) * {base_str} := by {_G0}"
                )
                lines.append(
                    f"  have hm := Rat.mul_nonneg {h_nn} (show {zero} ≤ {base_str} by {_G0})"
                )
                lines.append(f"  {_G0}")
                lines.append(f"have {h_next} : {base_str} ^ {next_exp} ≤ {lit(next_u)} := by")
                lines.append(
                    f"  have heq : {base_str} ^ {next_exp} = "
                    f"({base_str} ^ {cur_exp}) * {base_str} := by {_G0}"
                )
                lines.append(
                    f"  have hw := Rat.mul_nonneg "
                    f"(show {zero} ≤ {lit(cur_u)} - {base_str} ^ {cur_exp} by {_G0}) "
                    f"(show {zero} ≤ {base_str} by {_G0})"
                )
                lines.append(
                    f"  have hnum : {lit(cur_u)} * {base_str} ≤ {lit(next_u)} := by {_G0}"
                )
                lines.append(f"  {_G0}")
            cur_exp, cur_u, h_cur, h_nn = next_exp, next_u, h_next, h_next_nn

    return h_cur, cur_u


def _emit_pow_lower(
    lines: list[str],
    base_str: str,
    base_q: Fraction,
    exp: int,
    *,
    dialect: DialectKind,
    fmt_fraction: Callable[[Fraction | int, DialectKind], str],
    prefix: str,
    sig_bits: int = 56,
) -> tuple[str, Fraction]:
    """Emit an O(log exp) proof of ``lower_q <= base_str ^ exp`` for ``base_q > 0``."""
    zero = fmt_fraction(0, dialect)
    lit = lambda q: fmt_fraction(q, dialect)  # noqa: E731
    tac_num = "norm_num" if dialect == "mathlib-real" else _G0
    if exp == 0:
        h = f"{prefix}_l0"
        lines.append(f"have {h} : {lit(1)} ≤ {base_str} ^ 0 := by {tac_num}")
        return h, Fraction(1)

    bits = bin(exp)[3:]
    cur_exp = 1
    cur_l = _round_down_sig(base_q, sig_bits)
    h_cur = f"{prefix}_l1"
    lines.append(f"have {h_cur} : {lit(cur_l)} ≤ {base_str} ^ 1 := by {tac_num}")

    step = 0
    for bit in bits:
        step += 1
        next_exp = cur_exp * 2
        next_l = _round_down_sig(cur_l * cur_l, sig_bits)
        h_next = f"{prefix}_lsq_{step}"
        if dialect == "mathlib-real":
            lines.append(f"have {h_next} : {lit(next_l)} ≤ {base_str} ^ {next_exp} := by")
            lines.append(f"  calc {lit(next_l)} ≤ ({lit(cur_l)}) ^ 2 := by norm_num")
            lines.append(
                f"    _ ≤ ({base_str} ^ {cur_exp}) ^ 2 := pow_le_pow_left₀ (by norm_num) {h_cur} 2"
            )
            lines.append(f"    _ = {base_str} ^ {next_exp} := by ring")
        else:
            lines.append(f"have {h_next} : {lit(next_l)} ≤ {base_str} ^ {next_exp} := by")
            lines.append(
                f"  have heq : {base_str} ^ {next_exp} = "
                f"({base_str} ^ {cur_exp}) * ({base_str} ^ {cur_exp}) := by {_G0}"
            )
            lines.append(
                f"  have hw := Rat.mul_nonneg "
                f"(show {zero} ≤ {base_str} ^ {cur_exp} - {lit(cur_l)} by {_G0}) "
                f"(show {zero} ≤ {base_str} ^ {cur_exp} + {lit(cur_l)} by {_G0})"
            )
            lines.append(f"  have hnum : {lit(next_l)} ≤ {lit(cur_l)} * {lit(cur_l)} := by {_G0}")
            lines.append(f"  {_G0}")
        cur_exp, cur_l, h_cur = next_exp, next_l, h_next

        if bit == "1":
            next_exp = cur_exp + 1
            next_l = _round_down_sig(cur_l * base_q, sig_bits)
            h_next = f"{prefix}_lmul_{step}"
            if dialect == "mathlib-real":
                lines.append(f"have {h_next} : {lit(next_l)} ≤ {base_str} ^ {next_exp} := by")
                lines.append(f"  calc {lit(next_l)} ≤ {lit(cur_l)} * {base_str} := by norm_num")
                lines.append(
                    f"    _ ≤ ({base_str} ^ {cur_exp}) * {base_str} := "
                    f"mul_le_mul_of_nonneg_right {h_cur} (by norm_num)"
                )
                lines.append(f"    _ = {base_str} ^ {next_exp} := by ring")
            else:
                lines.append(f"have {h_next} : {lit(next_l)} ≤ {base_str} ^ {next_exp} := by")
                lines.append(
                    f"  have heq : {base_str} ^ {next_exp} = "
                    f"({base_str} ^ {cur_exp}) * {base_str} := by {_G0}"
                )
                lines.append(
                    f"  have hw := Rat.mul_nonneg "
                    f"(show {zero} ≤ {base_str} ^ {cur_exp} - {lit(cur_l)} by {_G0}) "
                    f"(show {zero} ≤ {base_str} by {_G0})"
                )
                lines.append(
                    f"  have hnum : {lit(next_l)} ≤ {lit(cur_l)} * {base_str} := by {_G0}"
                )
                lines.append(f"  {_G0}")
            cur_exp, cur_l, h_cur = next_exp, next_l, h_next

    return h_cur, cur_l


# }}}


# {{{ ErrorBudgetCert tactic emitter & obligation builder


def _eval_taylor_exp_poly(y: Fraction, order: int) -> Fraction:
    acc = Fraction(1)
    term = Fraction(1)
    for j in range(1, order + 1):
        term = term * y / j
        acc += term
    return acc


def _select_trapezoidal_rat_params(
    a_q: Fraction,
    n_int: int,
    m_q: Fraction,
    target: Fraction,
    *,
    mathlib: bool = False,
) -> tuple[Fraction, int, int, Fraction]:
    """Choose ``(pi_lo, k, taylor_order, base_val)`` with ``2*M / base_val^k <= target``."""
    if mathlib:
        # Real.pi_gt_d4 guarantees 3.1415 < Real.pi across Mathlib versions.
        pi_lo = Fraction(31415, 10000)
    else:
        from lanky.intervals.elem import pi_value

        pi_lo = _round_down_sig(pi_value().lo, sig_bits=40)

    x_lo = 2 * pi_lo * a_q * n_int
    if m_q == 0 or target <= 0:
        return pi_lo, 1, 1, Fraction(1) + x_lo

    needed_denom = (2 * m_q) / target
    for order in (1, 2, 4):
        for s in range(0, 17):
            k = 1 << s
            y = x_lo / k
            if y > 4 and order > 1:
                continue
            base = _eval_taylor_exp_poly(y, order)
            cur = _round_down_sig(base, sig_bits=56)
            for _ in range(s):
                cur = _round_down_sig(cur * cur, sig_bits=56)
            if cur >= needed_denom:
                return pi_lo, k, order, base

    k_fb = 1 << min(12, max(0, int(math.ceil(math.log2(max(1.0, float(x_lo) * 2.0))))))
    return pi_lo, k_fb, 1, Fraction(1) + x_lo / k_fb


def _extract_target_from_goal(goal: Any, default: Fraction) -> Fraction:
    if isinstance(goal, Comparison) and goal.operator == "<=":
        rhs = goal.right
        if isinstance(rhs, Fraction):
            return rhs
        if isinstance(rhs, int) and not isinstance(rhs, bool):
            return Fraction(rhs)
    return default


def _emit_multipole_steps(
    lines: list[str],
    eb: ErrorBudgetCert,
    target: Fraction,
    dialect: DialectKind,
    fmt_fraction: Callable[[Fraction | int, DialectKind], str],
) -> None:
    lit = lambda q: fmt_fraction(q, dialect)  # noqa: E731
    zero = lit(0)
    tac_num = "norm_num" if dialect == "mathlib-real" else _G0
    ratio = Fraction(eb.params["ratio"])
    order = int(eb.params["order"])
    m_val = Fraction(eb.params["M_bound"])
    exp_n = order + 1

    chosen_bits = 56
    for bits in (56, 128, 256):
        tmp: list[str] = []
        _, u_pow = _emit_pow_upper(
            tmp, lit(ratio), ratio, exp_n, dialect=dialect, fmt_fraction=fmt_fraction,
            prefix="hmp", sig_bits=bits,
        )
        if (m_val * u_pow) / (Fraction(1) - ratio) <= target:
            chosen_bits = bits
            break
    h_pow, u_pow = _emit_pow_upper(
        lines, lit(ratio), ratio, exp_n, dialect=dialect, fmt_fraction=fmt_fraction,
        prefix="hmp", sig_bits=chosen_bits,
    )
    den_str = f"({lit(1)} - {lit(ratio)})"
    num_str = f"({lit(m_val)} * ({lit(ratio)} ^ {exp_n}))"
    lines.append(f"have hmp_den_pos : {zero} < {den_str} := by {tac_num}")
    lines.append(f"have hmp_num_le : {num_str} ≤ {lit(target)} * {den_str} := by")
    if dialect == "mathlib-real":
        lines.append(
            f"  have h1 : {num_str} ≤ {lit(m_val)} * {lit(u_pow)} := "
            f"mul_le_mul_of_nonneg_left {h_pow} (by norm_num)"
        )
        lines.append(
            f"  have h2 : {lit(m_val)} * {lit(u_pow)} ≤ {lit(target)} * {den_str} := by norm_num"
        )
        lines.append("  linarith")
    else:
        lines.append(
            f"  have hw := Rat.mul_nonneg (show {zero} ≤ {lit(m_val)} by {_G0}) "
            f"(show {zero} ≤ {lit(u_pow)} - ({lit(ratio)} ^ {exp_n}) by {_G0})"
        )
        lines.append(
            f"  have h2 : {lit(m_val)} * {lit(u_pow)} ≤ {lit(target)} * {den_str} := by {_G0}"
        )
        lines.append(f"  {_G0}")
    _emit_div_le(
        lines, num_str, den_str, lit(target),
        den_pos_hyp="hmp_den_pos", mul_le_hyp="hmp_num_le", target_hyp="h_model_le_target",
        dialect=dialect, fmt_fraction=fmt_fraction,
    )


def _emit_bernstein_steps(
    lines: list[str],
    eb: ErrorBudgetCert,
    target: Fraction,
    dialect: DialectKind,
    fmt_fraction: Callable[[Fraction | int, DialectKind], str],
) -> None:
    lit = lambda q: fmt_fraction(q, dialect)  # noqa: E731
    zero = lit(0)
    rho = Fraction(eb.params["rho"])
    deg = int(eb.params["degree"])
    m_val = Fraction(eb.params["M_bound"])

    chosen_bits = 56
    for bits in (56, 128, 256):
        tmp: list[str] = []
        _, l_pow = _emit_pow_lower(
            tmp, lit(rho), rho, deg, dialect=dialect, fmt_fraction=fmt_fraction,
            prefix="hbe", sig_bits=bits,
        )
        if l_pow > 0 and (2 * m_val) / (l_pow * (rho - 1)) <= target:
            chosen_bits = bits
            break
    h_pow, l_pow = _emit_pow_lower(
        lines, lit(rho), rho, deg, dialect=dialect, fmt_fraction=fmt_fraction,
        prefix="hbe", sig_bits=chosen_bits,
    )
    num_str = f"({lit(2)} * {lit(m_val)})"
    den_str = f"(({lit(rho)} ^ {deg}) * ({lit(rho)} - {lit(1)}))"
    if dialect == "mathlib-real":
        lines.append(f"have hbe_den_pos : {zero} < {den_str} := by positivity")
        lines.append(
            f"have hbe_den_lb : {lit(l_pow)} * ({lit(rho)} - {lit(1)}) ≤ {den_str} := "
            f"mul_le_mul_of_nonneg_right {h_pow} (by norm_num)"
        )
        lines.append(f"have hbe_num_le : {num_str} ≤ {lit(target)} * {den_str} := by")
        lines.append(
            f"  have h1 : {num_str} ≤ {lit(target)} * ({lit(l_pow)} * ({lit(rho)} - {lit(1)})) "
            ":= by norm_num"
        )
        lines.append(
            f"  have h2 : {lit(target)} * ({lit(l_pow)} * ({lit(rho)} - {lit(1)})) ≤ "
            f"{lit(target)} * {den_str} := mul_le_mul_of_nonneg_left hbe_den_lb (by norm_num)"
        )
        lines.append("  linarith")
    else:
        lines.append(f"have hbe_den_lb : {lit(l_pow)} * ({lit(rho)} - {lit(1)}) ≤ {den_str} := by")
        lines.append(
            f"  have hw := Rat.mul_nonneg (show {zero} ≤ ({lit(rho)} ^ {deg}) - {lit(l_pow)} "
            f"by {_G0}) (show {zero} ≤ {lit(rho)} - {lit(1)} by {_G0})"
        )
        lines.append(f"  {_G0}")
        lines.append(f"have hbe_den_pos : {zero} < {den_str} := by {_G0}")
        lines.append(f"have hbe_num_le : {num_str} ≤ {lit(target)} * {den_str} := by")
        lines.append(
            f"  have h1 : {num_str} ≤ {lit(target)} * ({lit(l_pow)} * ({lit(rho)} - {lit(1)})) "
            f":= by {_G0}"
        )
        lines.append(
            f"  have hw2 := Rat.mul_nonneg (show {zero} ≤ {lit(target)} by {_G0}) "
            f"(show {zero} ≤ {den_str} - {lit(l_pow)} * ({lit(rho)} - {lit(1)}) by {_G0})"
        )
        lines.append(f"  {_G0}")
    _emit_div_le(
        lines, num_str, den_str, lit(target),
        den_pos_hyp="hbe_den_pos", mul_le_hyp="hbe_num_le", target_hyp="h_model_le_target",
        dialect=dialect, fmt_fraction=fmt_fraction,
    )


def _emit_trapezoidal_steps(
    lines: list[str],
    eb: ErrorBudgetCert,
    target: Fraction,
    dialect: DialectKind,
    fmt_fraction: Callable[[Fraction | int, DialectKind], str],
) -> None:
    lit = lambda q: fmt_fraction(q, dialect)  # noqa: E731
    zero = lit(0)
    a_q = Fraction(eb.params["strip_halfwidth"])
    n_int = int(eb.params["n_nodes"])
    m_val = Fraction(eb.params["M_bound"])
    pi_lo, k, taylor_ord, base_q = _select_trapezoidal_rat_params(
        a_q, n_int, m_val, target, mathlib=(dialect == "mathlib-real")
    )
    x_lo = 2 * pi_lo * a_q * n_int
    y_q = x_lo / k
    base_str = lit(base_q)
    h_pow, l_pow = _emit_pow_lower(
        lines, base_str, base_q, k, dialect=dialect, fmt_fraction=fmt_fraction,
        prefix="htrap", sig_bits=56,
    )
    if dialect == "mathlib-real":
        exp_arg = f"({lit(2)} * Real.pi * {lit(a_q)} * {lit(n_int)})"
        lines.append(f"have hpi_lo : {lit(pi_lo)} < Real.pi := by linarith [Real.pi_gt_d4]")
        lines.append(f"have hx_lo : {lit(x_lo)} ≤ {exp_arg} := by linarith")
        lines.append(
            f"have hexp_mono : Real.exp (-{exp_arg}) ≤ Real.exp (-{lit(x_lo)}) := "
            "Real.exp_le_exp.mpr (by linarith)"
        )
        if taylor_ord == 1:
            lines.append(
                f"have hstep : {base_str} ≤ Real.exp {lit(y_q)} := by "
                f"linarith [Real.add_one_le_exp {lit(y_q)}]"
            )
        else:
            lines.append(f"have hstep : {base_str} ≤ Real.exp {lit(y_q)} := by")
            lines.append(
                f"  have hsum := Real.sum_le_exp_of_nonneg "
                f"(show {zero} ≤ {lit(y_q)} by norm_num) {taylor_ord + 1}"
            )
            lines.append(
                f"  have hfin : ∑ i ∈ Finset.range {taylor_ord + 1}, "
                f"({lit(y_q)}) ^ i / (i.factorial : ℝ) = {base_str} := by "
                "norm_num [Finset.sum_range_succ, Nat.factorial]"
            )
            lines.append("  linarith")
        lines.append(f"have hexp_lb : ({base_str}) ^ {k} ≤ Real.exp {lit(x_lo)} := by")
        lines.append(f"  have hmul : ({k} : ℕ) * {lit(y_q)} = {lit(x_lo)} := by norm_num")
        lines.append("  rw [← hmul, Real.exp_nat_mul]")
        lines.append(f"  exact pow_le_pow_left₀ (by norm_num) hstep {k}")
        lines.append(f"have hexp_neg_ub : Real.exp (-{lit(x_lo)}) ≤ {lit(1)} / {lit(l_pow)} := by")
        lines.append("  rw [Real.exp_neg, inv_eq_one_div]")
        lines.append(
            f"  exact one_div_le_one_div_of_le (by norm_num) (le_trans {h_pow} hexp_lb)"
        )
        if (2 * m_val) / l_pow <= target:
            lines.append(
                f"have h_model_le_target : {lit(2)} * {lit(m_val)} * Real.exp (-{exp_arg}) "
                f"≤ {lit(target)} := by"
            )
            lines.append(
                f"  have h2m : {lit(2)} * {lit(m_val)} * Real.exp (-{exp_arg}) ≤ "
                f"{lit(2)} * {lit(m_val)} * ({lit(1)} / {lit(l_pow)}) := "
                "mul_le_mul_of_nonneg_left (le_trans hexp_mono hexp_neg_ub) (by norm_num)"
            )
            lines.append(
                f"  have hnum : {lit(2)} * {lit(m_val)} * ({lit(1)} / {lit(l_pow)}) "
                f"≤ {lit(target)} := by norm_num"
            )
            lines.append("  linarith")
        return

    rat_ub = (2 * m_val) / l_pow
    eff_rhs = target if rat_ub <= target else rat_ub
    num_str = f"({lit(2)} * {lit(m_val)})"
    den_str = f"({base_str} ^ {k})"
    lines.append(f"have htrap_den_pos : {zero} < {den_str} := by {_G0}")
    lines.append(f"have htrap_num_le : {num_str} ≤ {lit(eff_rhs)} * {den_str} := by")
    lines.append(f"  have h1 : {num_str} ≤ {lit(eff_rhs)} * {lit(l_pow)} := by {_G0}")
    lines.append(
        f"  have hw := Rat.mul_nonneg (show {zero} ≤ {lit(eff_rhs)} by {_G0}) "
        f"(show {zero} ≤ {den_str} - {lit(l_pow)} by {_G0})"
    )
    lines.append(f"  {_G0}")
    _emit_div_le(
        lines, num_str, den_str, lit(eff_rhs),
        den_pos_hyp="htrap_den_pos", mul_le_hyp="htrap_num_le", target_hyp="h_model_le_target",
        dialect=dialect, fmt_fraction=fmt_fraction,
    )


def _emit_error_budget_tactic(
    cert: Certificate,
    obligation: Obligation,
    dialect: DialectKind,
    hyp_names: Sequence[str],
    fmt_fraction: Callable[[Fraction | int, DialectKind], str],
    render_term: Callable[[Any, DialectKind], str],
) -> str:
    """Emit a standalone Lean 4 proof discharging an :class:`ErrorBudgetCert` obligation."""
    if not (
        isinstance(cert.proof, Discharge)
        and isinstance(cert.proof.justification, ErrorBudgetCert)
    ):
        raise UnsupportedTerm("certificate proof does not contain an ErrorBudgetCert")

    eb = cert.proof.justification
    target = _extract_target_from_goal(obligation.goal, eb.bound)
    if eb.bound > target:
        raise UnsupportedTerm(
            f"ErrorBudgetCert bound {eb.bound} exceeds obligation target {target}"
        )

    lit = lambda q: fmt_fraction(q, dialect)  # noqa: E731
    tac_num = "norm_num" if dialect == "mathlib-real" else _G0
    lines: list[str] = []

    if eb.model == "multipole_truncation":
        _emit_multipole_steps(lines, eb, target, dialect, fmt_fraction)
    elif eb.model == "bernstein_ellipse":
        _emit_bernstein_steps(lines, eb, target, dialect, fmt_fraction)
    elif eb.model == "trapezoidal_strip":
        _emit_trapezoidal_steps(lines, eb, target, dialect, fmt_fraction)
    else:
        raise UnsupportedTerm(f"unsupported ErrorBudgetCert model {eb.model!r}")

    lines.append(f"have h_bound_le_target : {lit(eb.bound)} ≤ {lit(target)} := by {tac_num}")
    if dialect == "mathlib-real":
        lines.append(
            "first | exact h_model_le_target | linarith | (norm_num; linarith) | "
            "(refine le_trans (le_of_eq ?_) h_model_le_target; ring_nf)"
        )
    else:
        del hyp_names, render_term
        lines.append(f"first | exact h_model_le_target | {_G0} | grind")
    return "\n".join(lines)


def error_budget_obligation(
    eb: ErrorBudgetCert,
    *,
    tol: Any = None,
    analytical: bool = False,
    mathlib: bool = False,
    obligation_id: str | None = None,
    origin: Origin | None = None,
) -> Obligation:
    """Build a :class:`~lanky.proof_ir.Obligation` for an :class:`ErrorBudgetCert`."""
    from lanky.proof_ir.error_budget import _to_exact_fraction

    target = eb.bound if tol is None else _to_exact_fraction(tol, "tol")
    if target < 0:
        raise ValueError(f"tol must be >= 0, got {target}")

    ob_id = obligation_id or f"error_budget:{eb.model}:{eb.digest()[:12]}"
    if not analytical:
        err_var = Var("truncation_error")
        return Obligation(
            id=ob_id,
            params=(("truncation_error", Real),),
            hypotheses=(Comparison(Abs(err_var), "<=", eb.bound),),
            goal=Comparison(Abs(err_var), "<=", target),
            origin=origin,
            tags=("error_budget", eb.model),
        )

    if eb.model == "multipole_truncation":
        ratio = Fraction(eb.params["ratio"])
        order = int(eb.params["order"])
        m_val = Fraction(eb.params["M_bound"])
        lhs: Any = Quotient(Product((m_val, Power(ratio, order + 1))), Add((Fraction(1), -ratio)))
    elif eb.model == "bernstein_ellipse":
        rho = Fraction(eb.params["rho"])
        deg = int(eb.params["degree"])
        m_val = Fraction(eb.params["M_bound"])
        lhs = Quotient(
            Product((Fraction(2), m_val)),
            Product((Power(rho, deg), Add((rho, Fraction(-1))))),
        )
    elif eb.model == "trapezoidal_strip":
        a_q = Fraction(eb.params["strip_halfwidth"])
        n_int = int(eb.params["n_nodes"])
        m_val = Fraction(eb.params["M_bound"])
        if mathlib:
            from lanky.functions import pi as pi_const

            pi_term = getattr(pi_const, "term", pi_const)
            exponent = Product(
                (Fraction(-1), Product((Fraction(2), pi_term, a_q, Fraction(n_int))))
            )
            lhs = Product((Fraction(2), m_val, Elementary("exp", exponent)))
        else:
            _pi_lo, k, _ord, base_q = _select_trapezoidal_rat_params(
                a_q, n_int, m_val, target, mathlib=False
            )
            lhs = Quotient(Product((Fraction(2), m_val)), Power(base_q, k))
    else:
        raise UnsupportedTerm(f"unsupported ErrorBudgetCert model {eb.model!r}")

    return Obligation(
        id=f"{ob_id}:analytical",
        params=(),
        hypotheses=(),
        goal=Comparison(lhs, "<=", target),
        origin=origin,
        tags=("error_budget", eb.model, "analytical"),
    )


# }}}
