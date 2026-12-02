"""Compressed Taylor coefficients of the two-dimensional outgoing Helmholtz kernel.

Run ``lanky check examples/helmholtz_recurrence.py`` where sumpy is installed.
For real k > 0 and r > 0, G(r) = (i/4) H₀⁽¹⁾(kr). SymPy differentiates this
function, and mpmath independently differentiates it at positive wavenumbers and
points off the source. The finite coefficient equations use sumpy's actual
weights. Lean checks the algebra of the Bessel equation under its cited
recurrence and the table reconstruction under the differentiated PDE.
"""

from __future__ import annotations

from hankel_recurrence import H
from sumpy_recurrence import reconstructs

from lanky import Complex, Int, Real, claim
from lanky.cas import from_sympy
from lanky.oracles.lean import use_tactic


@claim(cite="NIST DLMF, Eq. (10.6.1), https://dlmf.nist.gov/10.6.E1a")
def recurrence(n: Int, z: Real, positive: z > 0) -> (
    H(n - 1, z) + H(n + 1, z) == (2 * n / z) * H(n, z)
):
    """The two consecutive orders around n suffice to check the radial identity."""


def radial_operator(z):
    """SymPy's H₀''(z) + H₀'(z)/z + H₀(z), read with the same H as the citation."""
    import sympy

    t = sympy.Symbol("z", positive=True)
    h = sympy.hankel1(0, t)
    return from_sympy(h.diff(t, 2) + h.diff(t) / t + h, {"z": z}, functions=(H,))


@claim(uses=recurrence)
def bessel_equation(z: Real, positive: z > 0) -> radial_operator(z) == 0:
    """The order-zero Bessel equation at a positive radius."""


use_tactic(
    bessel_equation,
    """have hm := recurrence (-1) z positive
have hp := recurrence 1 z positive
norm_num at hm hp ⊢
linear_combination (1/4) * hm + (1/4) * hp""",
)


def outgoing(x, y, functions, *, k):
    """The same kernel for SymPy and mpmath, including its source normalization."""
    imaginary = functions.I if hasattr(functions, "I") else functions.j
    return imaginary / 4 * functions.hankel1(0, k * functions.sqrt(x**2 + y**2))


@reconstructs(
    outgoing, order=3, points=3, digits=22, parameters=("k",), values=Complex, functions=(H,),
    uses=bessel_equation,
    cite="D. Colton and R. Kress, Inverse Acoustic and Electromagnetic Scattering Theory, "
    "4th ed., §3.5, (3.106): the smooth outgoing fundamental solution away from its source",
)
def compressed_helmholtz():
    """Read the (2, 0), (0, 2), and k²(0, 0) coefficients directly from sumpy."""
    from sumpy.expansion import LinearPDEBasedExpansionTermsWrangler
    from sumpy.kernel import HelmholtzKernel

    return LinearPDEBasedExpansionTermsWrangler(
        order=3, dim=2, max_mi=None, knl=HelmholtzKernel(2),
    )
