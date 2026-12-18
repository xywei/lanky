"""Two consequences of the cylindrical-function recurrences, for a positive argument.

Lean has no definition of the Hankel function. It checks each consequence for any
complex-valued function with the cited identity. The ordinary Python callback uses
mpmath and the CAS bridge recognizes the same Hankel function in SymPy.
"""

from __future__ import annotations

import mpmath

from lanky import Complex, Fn, Int, Real, claim, opaque
from lanky.oracles.lean import use_tactic

H = opaque(
    "H",
    2,
    evaluate=mpmath.hankel1,
    signature=Fn[Int, Real, Complex],
    sympy_name="hankel1",
    expand_func=True,
)
dH0 = opaque(
    "dH0", 1, evaluate=lambda z: mpmath.diff(lambda t: mpmath.hankel1(0, t), z),
    signature=Fn[Real, Complex],
)


@claim(cite="NIST DLMF, Eq. (10.6.1), https://dlmf.nist.gov/10.6.E1a")
def recurrence(n: Int, z: Real, positive: z > 0) -> (
    H(n - 1, z) + H(n + 1, z) == (2 * n / z) * H(n, z)
):
    ...


@claim(cite="NIST DLMF, Eq. (10.6.3), https://dlmf.nist.gov/10.6.E3c")
def derivative(z: Real, positive: z > 0) -> dH0(z) == -H(1, z):
    ...


@claim(uses=recurrence)
def order_two(z: Real, positive: z > 0) -> H(0, z) + H(2, z) == (2 / z) * H(1, z):
    ...


@claim(uses=derivative)
def derivative_sum(z: Real, positive: z > 0) -> dH0(z) + H(1, z) == 0:
    ...


use_tactic(order_two, "simpa using recurrence 1 z positive")
use_tactic(derivative_sum, "rw [derivative z positive]; ring")
