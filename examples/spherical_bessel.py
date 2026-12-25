"""How many terms of its series does a spherical Bessel function need near 0?

``i_n(x)`` and ``j_n(x)`` are divided by their size near 0, ``x**n / (2*n + 1)!!``, so that
each is 1 at 0. What is left is the sum of ``bessel_term(n, z, k)`` over ``k = 0, 1, 2, ...``,
with ``z = x**2`` for ``i_n`` and ``z = -x**2`` for ``j_n`` (NIST DLMF, Eqs. 10.53.1 and
10.53.3, https://dlmf.nist.gov/10.53).
"""

from __future__ import annotations

from fractions import Fraction
from itertools import count

from lanky import Fin, Fn, Nat, Real, by, claim
from lanky.known import rest_of_a_series
from lanky.oracles.lean import use_tactic


def bessel_term(n: Nat, z: Real, k: Nat) -> Real:
    """Term k of the series at order n: 1 for k = 0, and then each from the one before."""
    term = Fraction(1)
    for j in range(k):
        term = term * z / (2 * (j + 1) * (2 * n + 2 * j + 3))
    return term


@claim
def terms_halve(
    n: Nat,
    kept: Nat,
    terms: Nat,
    z: Real,
    term: Fn[Nat, Real],
    order: kept <= terms,
    follows: all(
        term[k + 1] == term[k] * z / (2 * (k + 1) * (2 * n + 2 * k + 3)) for k in Fin[terms]
    ),
    not_large: abs(z) <= 3,
) -> all(abs(term[k + 1]) <= 1 / 2 * abs(term[k]) for k in Fin[terms] if k >= kept):
    """Up to x**2 = 3, each term is at most half the one before, at every order n."""


@claim(under=terms_halve)
def what_a_cut_leaves_out() -> (
    abs(sum(term[k] for k in Fin[terms]) - sum(term[k] for k in Fin[kept]))
    <= 2 * abs(term[kept])
):
    """So the first kept terms are off by at most twice the first term left out."""
    return by(rest_of_a_series(kept, terms, 1 / 2, term))


@claim
def fourth_term_is_tiny(n: Nat, z: Real, near_zero: abs(z) <= 1 / 10**4) -> (
    abs(bessel_term(n, z, 3)) <= 2 / 10**16
):
    """Up to x = 1/100 the fourth term is at most 2e-16. So three terms are off by at most
    twice that, for i_n and j_n of every order n."""


use_tactic(
    terms_halve,
    """intro k from_zero held _
have k_real : (0 : ℝ) ≤ k := by exact_mod_cast from_zero
have n_real : (0 : ℝ) ≤ n := by exact_mod_cast ‹0 ≤ n›
have divisor : (6 : ℝ) ≤ 2 * (k + 1) * (2 * n + 2 * k + 3) := by
  nlinarith [mul_nonneg k_real n_real, mul_nonneg k_real k_real]
rw [follows k from_zero held, abs_div, abs_mul,
  abs_of_pos (by positivity : (0 : ℝ) < 2 * (k + 1) * (2 * n + 2 * k + 3)),
  div_le_iff₀ (by linarith)]
nlinarith [mul_le_mul_of_nonneg_left not_large (abs_nonneg (term k)),
  mul_le_mul_of_nonneg_left divisor (abs_nonneg (term k))]""",
)
use_tactic(
    fourth_term_is_tiny,
    """have n_real : (0 : ℝ) ≤ n := by exact_mod_cast ‹0 ≤ n›
have cube : |z| ^ 3 ≤ (1.0001 / 10 ^ 4) ^ 3 :=
  pow_le_pow_left₀ (abs_nonneg z) (near_zero.trans (by norm_num)) 3
have divisor : (5040 : ℝ) ≤
    2 * (2 * n + 0 + 3) * (4 * (2 * n + 2 + 3)) * (6 * (2 * n + 4 + 3)) := by
  nlinarith [pow_nonneg n_real 2, pow_nonneg n_real 3]
have one_fraction : 1 * z / (2 * (2 * n + 0 + 3)) * z / (4 * (2 * n + 2 + 3)) * z
    / (6 * (2 * n + 4 + 3))
    = z ^ 3 / (2 * (2 * n + 0 + 3) * (4 * (2 * n + 2 + 3)) * (6 * (2 * n + 4 + 3))) := by
  field_simp
rw [one_fraction, abs_div, abs_pow, abs_of_pos (by linarith : (0 : ℝ) <
  2 * (2 * n + 0 + 3) * (4 * (2 * n + 2 + 3)) * (6 * (2 * n + 4 + 3))),
  div_le_iff₀ (by linarith)]
linarith""",
)


if __name__ == "__main__":
    for x in 0.01, 0.1, 1:
        kept = next(k for k in count() if 2 * bessel_term(0, x**2, k) <= 1e-16)
        print(f"i_0 up to x = {x}: {kept} terms are off by at most 1e-16")
