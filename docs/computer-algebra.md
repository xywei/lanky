# Decide an identity with a computer algebra system

## Polynomials need nothing installed

Lanky settles an equation of polynomials alone. It expands both sides with exact
numbers, and they are equal everywhere exactly when the expanded forms are the same.
Save this as `squares.py`:

```python
from __future__ import annotations

from lanky import Real, claim


@claim
def difference_of_squares(a: Real, b: Real) -> (a + b) * (a - b) == a**2 - b**2:
    pass


@claim
def square_of_a_sum(a: Real, b: Real) -> (a + b) ** 2 == a**2 + b**2:
    pass


@claim
def cancels(x: Real, y: Real, apart: x != y) -> (x**2 - y**2) / (x - y) == x + y:
    pass


@claim
def cancels_everywhere(x: Real, y: Real) -> (x**2 - y**2) / (x - y) == x + y:
    pass
```

```console
$ lanky check squares.py
difference_of_squares holds: exact algebra decided it.
square_of_a_sum is false: it breaks at a = 1 and b = 1.
cancels holds: exact algebra decided it.
cancels_everywhere is not proved: true at all 200 points tried here. Add x - y != 0: then exact algebra decides it.
```

The last claim has no value at `x == y`, so it does not hold there. With Mathlib
installed, Lean answers first.

What it reads:

- Variables that are integers, real or complex numbers, and entries such as `T[0, 2]` of
  a family of fixed size. A float is the binary number it is: `0.1` is not a tenth.
- `+`, `-`, `*`, powers with a fixed integer, `real`, `imag` and `conj`, and `sum` and
  `all` over a fixed range. [octant_transform.py](../examples/octant_transform.py) checks
  the sign transform on eight octants this way.
- A division, where an assumption shows that the divisor is not zero, such as `x != 0`,
  `x > 0` or `x != y`. Assumptions are used for nothing else.

What it does not read: a size, an expansion order or an exponent that is a variable,
derivatives, inequalities, `abs`, and functions such as `exp`. Those go to the other
checkers, as before. A claim that takes too long to expand is `not settled`. The answer
is about exact numbers. It says nothing about the rounding of a computed result.

## What SymPy adds

Between a sample and a proof there is a third kind of evidence: a computer
algebra system that simplifies the difference of two formulas to zero, which
is how a test of a numerical code usually checks an identity at a fixed size.
The `cas` extra installs sympy, and with it lanky's oracle `cas`, of the trust
class `heuristic`:

```sh
uv sync --group dev --extra cas    # in this checkout; pip install "lanky[cas]" elsewhere
```

It takes a statement that asserts equations, alone, in a conjunction or under
universals whose variables range over numbers, with sides built from
arithmetic, `abs`, `exp`, `log` and `sqrt`, and asks `sympy.simplify` for the
difference of the sides of each equation. When every one is `0`, the row
reads `decided (heuristic)  cas`: `exp(x + y) == exp(x) * exp(y)` over `Real`,
which the property tester tests and core Lean cannot state, is one. When one
is not, sympy may only have failed to find the identity, so the fact is
declined, with the difference in the reason, and the tester, which can refute
it, is asked next. A variable is a sympy symbol with what its sort grants, real
for `Real` and an integer that is not negative for `Nat` and `Fin[n]`, so
`sqrt(x**2) == abs(x)` is decided over `Real` and declined over `Complex`,
where it is false. A logarithm or a square root of a real argument is taken
only where sympy can show the argument is not negative: below zero sympy's
value is complex, where Python's `math` raises and Mathlib's is real, so
`sqrt(x)**2 == x` over `Real` is left to the tester, and over `Nat` decided.
The hypotheses are not read, since an identity that holds everywhere holds
wherever they do. And a fact sympy decided is sampled all the
same: a counterexample overrules it, as it overrules any heuristic.
`LANKY_CAS_DISABLE=1` turns the oracle off, and `LANKY_CAS_TIMEOUT` caps the
seconds sympy may take over one fact (60), translating the statement into
sympy and simplifying it.

`examples/sumpy_recurrence.py` is the worked case, and a consumer of the kind
the [pytential demonstration](citations.md#check-a-derivation-against-what-it-rests-on) is. sumpy's `LinearPDEBasedExpansionTermsWrangler`
stores only the Taylor coefficients of a kernel that the kernel's PDE does not
determine, and reconstructs the rest by a recurrence: the 2-D Laplace kernel
`log r` is harmonic, so a derivative with two or more `x`'s is minus the one
with two `x`'s fewer and two `y`'s more. The claim is that every coefficient
through order 6 it reconstructs is the derivative it stands for. The
recurrence is read off the wrangler, which is handed a symbol for each stored
derivative and gives back each coefficient as a combination of them, so the
claim is about sumpy's code and not a transcription of it. sumpy, and sympy
and mpmath through it, are imported inside the file; none of them is a
dependency of lanky, and `uv pip install sumpy` puts sumpy in the environment.

```console
$ uv run python examples/sumpy_recurrence.py
sumpy's compressed Taylor wrangler for G = log(sqrt(x**2 + y**2)), the 2-D Laplace
kernel, stores 13 of the 28 derivatives through order 6 and reconstructs the rest:

(a, b)  reconstructed  direct derivative of G                                                             difference (sympy)  difference (mpmath)
------  -------------  ---------------------------------------------------------------------------------  ------------------  -------------------
(0, 0)  stored         log(x**2 + y**2)/2                                                                 0                   within 1e-20
(0, 1)  stored         y/(x**2 + y**2)                                                                    0                   within 1e-20
(1, 0)  stored         x/(x**2 + y**2)                                                                    0                   within 1e-20
(0, 2)  stored         (x - y)*(x + y)/(x**2 + y**2)**2                                                   0                   within 1e-20
(1, 1)  stored         -2*x*y/(x**2 + y**2)**2                                                            0                   within 1e-20
(2, 0)  -(0, 2)        -(x - y)*(x + y)/(x**2 + y**2)**2                                                  0                   within 1e-20
(0, 3)  stored         -2*y*(3*x**2 - y**2)/(x**2 + y**2)**3                                              0                   within 1e-20
(1, 2)  stored         -2*x*(x**2 - 3*y**2)/(x**2 + y**2)**3                                              0                   within 1e-20
(2, 1)  -(0, 3)        2*y*(3*x**2 - y**2)/(x**2 + y**2)**3                                               0                   within 1e-20
(3, 0)  -(1, 2)        2*x*(x**2 - 3*y**2)/(x**2 + y**2)**3                                               0                   within 1e-20
(0, 4)  stored         -6*(x**2 - 2*x*y - y**2)*(x**2 + 2*x*y - y**2)/(x**2 + y**2)**4                    0                   within 1e-20
(1, 3)  stored         24*x*y*(x - y)*(x + y)/(x**2 + y**2)**4                                            0                   within 1e-20
(2, 2)  -(0, 4)        6*(x**2 - 2*x*y - y**2)*(x**2 + 2*x*y - y**2)/(x**2 + y**2)**4                     0                   within 1e-20
(3, 1)  -(1, 3)        -24*x*y*(x - y)*(x + y)/(x**2 + y**2)**4                                           0                   within 1e-20
(4, 0)  (0, 4)         -6*(x**2 - 2*x*y - y**2)*(x**2 + 2*x*y - y**2)/(x**2 + y**2)**4                    0                   within 1e-20
(0, 5)  stored         24*y*(5*x**4 - 10*x**2*y**2 + y**4)/(x**2 + y**2)**5                               0                   within 1e-20
(1, 4)  stored         24*x*(x**4 - 10*x**2*y**2 + 5*y**4)/(x**2 + y**2)**5                               0                   within 1e-20
(2, 3)  -(0, 5)        -24*y*(5*x**4 - 10*x**2*y**2 + y**4)/(x**2 + y**2)**5                              0                   within 1e-20
(3, 2)  -(1, 4)        -24*x*(x**4 - 10*x**2*y**2 + 5*y**4)/(x**2 + y**2)**5                              0                   within 1e-20
(4, 1)  (0, 5)         24*y*(5*x**4 - 10*x**2*y**2 + y**4)/(x**2 + y**2)**5                               0                   within 1e-20
(5, 0)  (1, 4)         24*x*(x**4 - 10*x**2*y**2 + 5*y**4)/(x**2 + y**2)**5                               0                   within 1e-20
(0, 6)  stored         120*(x - y)*(x + y)*(x**2 - 4*x*y + y**2)*(x**2 + 4*x*y + y**2)/(x**2 + y**2)**6   0                   within 1e-20
(1, 5)  stored         -240*x*y*(x**2 - 3*y**2)*(3*x**2 - y**2)/(x**2 + y**2)**6                          0                   within 1e-20
(2, 4)  -(0, 6)        -120*(x - y)*(x + y)*(x**2 - 4*x*y + y**2)*(x**2 + 4*x*y + y**2)/(x**2 + y**2)**6  0                   within 1e-20
(3, 3)  -(1, 5)        240*x*y*(x**2 - 3*y**2)*(3*x**2 - y**2)/(x**2 + y**2)**6                           0                   within 1e-20
(4, 2)  (0, 6)         120*(x - y)*(x + y)*(x**2 - 4*x*y + y**2)*(x**2 + 4*x*y + y**2)/(x**2 + y**2)**6   0                   within 1e-20
(5, 1)  (1, 5)         -240*x*y*(x**2 - 3*y**2)*(3*x**2 - y**2)/(x**2 + y**2)**6                          0                   within 1e-20
(6, 0)  -(0, 6)        -120*(x - y)*(x + y)*(x**2 - 4*x*y + y**2)*(x**2 + 4*x*y + y**2)/(x**2 + y**2)**6  0                   within 1e-20

Every reconstructed coefficient is the direct derivative. sympy simplifies each
difference to 0, and mpmath's derivatives, at 30 digits, agree at 20 points to
within 1e-20, relative to the derivative or to 1, whichever is larger.

Through order 6 the wrangler follows the recurrence
reconstructed(a + 2, b) == -reconstructed(a, b + 2), which is the PDE sumpy
declares for the kernel, G_xx + G_yy == 0, solved for G_xx.

`lanky check examples/sumpy_recurrence.py` puts the claim in the ledger: tested by
mpmath, decided by the CAS oracle where sympy is installed, and proved for every
order by Lean where Mathlib is, under the kernel's harmonicity at every order.
```

The ledger has the kernel's harmonicity, a claim with a proof, and the one
claim four times, with the evidence for each, and before the last two the one
step the claim takes on a citation:

```console
$ uv run lanky check --table examples/sumpy_recurrence.py
STATUS                                 EFFECTIVE            BY           WHERE                     OWNER              STATEMENT
-------------------------------------  -------------------  -----------  ------------------------  -----------------  ---------------------------------------------------------------------------------------------------
decided                                tested               polynomials  sumpy_recurrence.py:154   harmonic           x : Real, y : Real
                                                                                                                      | away: x**2 + y**2 > 0
                                                                                                                      |- (1 - 2*x**2 / (x**2 + y**2)) / (x**2 + y**2) + (1 - 2*y**2 / (x**2 + y**2)) / (x**2 + y**2) == 0
tested                                 tested               python       sumpy_recurrence.py:154   harmonic           the term computes what the annotations compute
tested                                 tested               mpmath       sumpy_recurrence.py:1039  compressed_taylor  at 20 points: reconstructed(a, b) == diff(log(sqrt(x**2 + y**2)), x, a, y, b) for a + b <= 6
decided (heuristic)                    decided (heuristic)  cas          sumpy_recurrence.py:1039  compressed_taylor  x : Real, y : Real | x**2 + y**2 > 0 |- reconstructed(a, b)
                                                                                                                        == diff(log(sqrt(x**2 + y**2)), x, a, y, b) for a + b <= 6
assumed                                assumed              -            sumpy_recurrence.py:1039  compressed_taylor  x : Real, y : Real | x**2 + y**2 > 0 |- every order:
                                                                                                                        diff(G, x, a + 2, y, b) + diff(G, x, a, y, b + 2) == 0 for every a, b,
                                                                                                                        with G = log(sqrt(x**2 + y**2)): harmonic differentiated a times in x and b times in y
assumed under harmonic at every order  assumed              -            sumpy_recurrence.py:1039  compressed_taylor  every order: reconstructed(a, b) == diff(log(sqrt(x**2 + y**2)), x, a, y, b) for every a, b,
                                                                                                                        by reconstructed(a + 2, b) == -reconstructed(a, b + 2)
assumed under harmonic at every order  assumed              -            sumpy_recurrence.py:1039  compressed_taylor  every order p: reconstructed(a, b) == diff(log(sqrt(x**2 + y**2)), x, a, y, b) for a + b <= p,
                                                                                                                        by reconstructed(a + 2, b) == -reconstructed(a, b + 2) inside it

7 facts: 3 assumed, 2 decided, 2 tested

WITHOUT LEAN: compressed_taylor is not proved. To have Lean prove what it can: pip install "lanky[lean]", and Lean v4.29.1 from elan (elan default leanprover/lean4:v4.29.1).
WITHOUT MATHLIB: compressed_taylor is not proved, since only Lean with Mathlib can state it. To have Lean prove it: python -m lanky.mathlib ~/mathlib (about 7 GB), then export LANKY_LEAN_MATHLIB=~/mathlib.

WARNING compressed_taylor at sumpy_recurrence.py:1039: hypotheses never satisfied in 4000 draws
  no oracle could show them inconsistent, so the claim may be vacuous

WARNING compressed_taylor at sumpy_recurrence.py:1039: hypotheses never satisfied in 4000 draws
  no oracle could show them inconsistent, so the claim may be vacuous

NOT CHECKED harmonic at sumpy_recurrence.py:154: without Lean, each step of its proof was tested at drawn points instead (line 162).
```

- **The harmonicity.** `harmonic` is a claim with a proof: `G_xx + G_yy == 0` away from
  the origin, with the second derivatives sympy's. It is the PDE the
  wrangler's recurrence comes from. Its body is its proof, a calculation of
  two steps, read aloud: "Let r2 be x**2 + y**2. The Laplacian equals 2 / r2
  minus 2 (x**2 + y**2) / r2**2, which equals 0." lanky's search finds a
  proof alone too, clearing the denominators and then by algebra, so the
  body is for the reader.

  ```python
  @claim
  def harmonic(x: Real, y: Real, away: x**2 + y**2 > 0) -> log_r_laplacian(x, y) == 0:
      r2 = x**2 + y**2
      assert log_r_laplacian(x, y) == 2 / r2 - 2 * (x**2 + y**2) / r2**2 == 0
      return by()
  ```

  Without Lean the `polynomials` oracle decides it by exact algebra, and the
  `NOT CHECKED` line says that each step was tested at drawn points instead; with Mathlib Lean proves it
  (see [A claim for every order](lean.md#a-claim-for-every-order)). Its reading is
  `tested`: the annotation, sympy's Laplacian included, run again as Python
  at drawn points, computes what its term does.
- **The PDE at every order.** `mixed_partial(field, z, a, b)` denotes the real
  derivative along the real axis `a` times and the imaginary axis `b` times.
  The wrangler supplies the PDE coefficients. Lean proves their combination
  for `log|z|` at every pair of orders away from the origin. Locally either
  `log(z)` or `log(-z)` is analytic and has this real part. Each imaginary
  direction contributes a factor of `i` in its complex multilinear
  derivative. Two imaginary directions contribute `-1`, which cancels the
  two real directions. The reconstruction proofs retain the analytic fact's
  ID as a dependency.
- **The claim at points.** mpmath takes every derivative numerically, by
  finite differences at 30 digits, at 20 points away from the origin, and
  finds each reconstructed one within `1e-20` of the derivative it stands
  for, relative to the derivative or to 1, whichever is larger: relative to
  a derivative of size 1 or more, and absolutely below that, where the
  finite differences are accurate to their digits of the kernel's scale
  rather than of the derivative's, and a derivative that is `0` at a point
  comes out as a few units in its last digits. The oracle that does it,
  `mpmath`, of the trust class `test`, is the file's own, as a plugin's
  would be, and records the tolerance with the fact.
- **The claim as formulas.** One statement over real `x` and `y`, with
  `x**2 + y**2 > 0` as its hypothesis and an equation per coefficient, between
  the wrangler's combination of sympy's derivatives and sympy's derivative.
  The CAS oracle simplifies each of the 28 differences to `0`, and the
  property tester samples the statement afterwards and finds nothing against
  it. The two rows share the recurrence and no other computation.
- **Without the oracle**, `LANKY_CAS_DISABLE=1`, the second row reads
  `tested  property-test`: the tester evaluates the same 28 equations exactly,
  in rational arithmetic, at each of its draws.
- **The claim for every order.** Over two tables of reals indexed by `(a,
  b)`, the derivatives `D` and the reconstruction `R`: if `D` satisfies the
  PDE at every order, `D(a + 2)(b) + D(a)(b + 2) == 0`, and `R` is `D` where
  the wrangler stores (`a < 2`) and follows the recurrence `R(a + 2)(b) ==
  -R(a)(b + 2)` everywhere else, then `R` is `D`. The derivatives of `log r`
  at a point are such a `D`, by the PDE at every order, which is why the row
  records that analytic PDE as a dependency, and the wrangler's reconstruction is
  such an `R`: the
  recurrence is read off the PDE sumpy declares for the kernel, as the
  wrangler reads it, and the wrangler's weights through order 6 are checked
  against it, as the Python run above says. Core Lean cannot state the row,
  since it is over the reals, and the tester cannot draw a table over `Nat`,
  so it is `assumed` here; Lean proves it with Mathlib (see
  [Prove it with Mathlib](lean.md#prove-it-with-mathlib)).
- **The claim on the triangle of every order.** What a wrangler of order `p`
  does: it has the coefficients up to that order, and follows the
  recurrence only where the derivative it gives is inside it. Over the order
  `p` as well as the two tables: `R` is `D` where the wrangler stores and
  the order reaches (`a < 2` and `a + b <= p`), and follows the recurrence
  where `a + b + 2 <= p`; then `R` is `D` on the triangle `a + b <= p`. It is
  the corollary a kernel of order `p` cites, since its arrays end at the
  order, and it rests on the PDE at every order as the claim for every order
  does.
- **A wrong recurrence fails the check.** Flip the sign of one reconstructed
  coefficient in the wrangler and the first two rows are refuted: mpmath
  names the coefficient and the point, sympy declines with the difference it
  is left with, twice a stored derivative, and the tester finds a point of
  its own. `lanky check` exits 1. The last two rows are not there: the
  wrangler's weights no longer follow its PDE's recurrence, so it makes no
  claim for every order.
