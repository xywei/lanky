# What lanky knows

Lanky ships a library of known facts, `lanky.known`: claims stated in Python,
each with a proof that Lean checks with Mathlib. A proof of yours cites them by name.

Some claims are one known fact away from a proof. sumpy evaluates the 2-D
Laplace kernel `log|alpha|` as half the log of `alpha` times its conjugate,
one logarithm and no square root, and `examples/log_of_the_modulus.py` says
why that is right:

```python
from lanky.known import log_of_a_power, modulus_squared


@claim
def log_of_the_modulus(alpha: Complex, nonzero: alpha != 0) -> (
    log(abs(alpha)) == log(real(alpha * conj(alpha))) / 2
):
    """log|alpha| with no square root: half the log of alpha times its conjugate."""
    assert log(abs(alpha)) == log(abs(alpha) ** 2) / 2, by(log_of_a_power)
    return by(modulus_squared)
```

Read aloud: "log|alpha| is half the log of |alpha| squared, by the log of a
power; the rest is the modulus squared." The step is known for the rest of
the proof, so `return by(modulus_squared)` is asked only for the rest of the
way, from where the step ended to the claim's other side. The claim has no
`for`, so it is proved without a loop, and closes with `return by(...)`. The
two facts come from `lanky.known`, under plain names. Each is a claim stated
in Python, like any other, with a docstring that cites the Mathlib lemma it
is:

```python
@claim
def log_of_a_power(x: Real, n: Nat) -> log(x**n) == n * log(x):
    """The log of a power is the exponent times the log (Mathlib: Real.log_pow)."""


@claim
def modulus_squared(z: Complex) -> real(z * conj(z)) == abs(z) ** 2:
    """z times its conjugate is |z| squared, a real number
    (Mathlib: Complex.mul_conj, Complex.normSq_eq_norm_sq)."""
```

The same library includes `collect`, which factors `a*x + b*x` into
`(a+b)*x`, and `two_passes`, which rewrites a separable double sum.
For `p` rows and `q` columns, `two_passes` takes each row's factor
`A[r]` outside its inner sum over `s`. The two extents can differ and
either may be zero. Both claims concern real numbers. A floating-point
implementation still needs a separate accuracy check.

Each fact's Lean proof is written once, against the statement lanky prints,
and kept in a table the Lean oracle reads (`lanky.oracles.known`), so the
library itself is checked like a file of yours, and with Mathlib every row is
proved:

```console
$ LANKY_LEAN_MATHLIB=~/mathlib uv run lanky check --table src/lanky/known.py
STATUS  EFFECTIVE  BY      WHERE         OWNER                         STATEMENT
------  ---------  ------  ------------  ----------------------------  ------------------------------------------
proved  tested     lean    known.py:71   log_of_a_power                x : Real, n : Nat |- log(x**n) == n*log(x)
tested  tested     python  known.py:71   log_of_a_power                the term computes what the annotations ...
...
proved  tested     lean    known.py:111  modulus_squared               z : Complex |- real(z*conj(z)) == abs(z)**2
...

102 facts: 51 proved, 51 tested
```

You need neither Lean nor Mathlib to use the library. Lean proved each fact
when lanky was released, and a plain install says so:

```pycon
>>> from lanky import check
>>> from lanky.known import exp_of_a_sum
>>> check(exp_of_a_sum)
exp_of_a_sum holds: Lean proved it when this version was made.
```

With Mathlib set up, the same call has Lean prove it again and says `Lean
proved it`. `check(known)`, after `from lanky import check, known`, does the whole
library. In the table of `lanky check --table` the row reads `proved at release`. If a
fact or its proof was changed after the release, the answer is `not proved`,
with the reason. A proof at release is as good as the lanky you installed; to
trust only your own Lean, run it here.

`log_of_a_power` has no hypothesis that `x` is positive, because Lean's
logarithm is total and agrees with Python's wherever Python's has a value.
The claim keeps its own `nonzero`, which says where `log` means what its
reader thinks.

Lean's search alone does not prove `log_of_the_modulus`: no power is in
sight for the log of a power to apply to, which is why the proof asserts the
term where the two facts meet as a step. With the proof, and
Mathlib, the claim reads `proved`, and the two facts it cites are rows of the
file's ledger, marked with the module they come from, so that what the claim
rests on is in the ledger it is counted in:

```console
$ LANKY_LEAN_MATHLIB=~/mathlib uv run lanky check --table examples/log_of_the_modulus.py
STATUS  EFFECTIVE  BY      WHERE                     OWNER               STATEMENT
------  ---------  ------  ------------------------  ------------------  -----------------------------------------------------------------------------------
proved  tested     lean    log_of_the_modulus.py:44  log_of_the_modulus  alpha : Complex | alpha != 0 |- log(abs(alpha)) == log(real(alpha*conj(alpha))) / 2
                                                                         by its proof, log_of_the_modulus.py:49-50: 2 steps, using log_of_a_power
                                                                           and modulus_squared from lanky.known
tested  tested     python  log_of_the_modulus.py:44  log_of_the_modulus  the term computes what the annotations compute
proved  tested     lean    lanky.known               log_of_a_power      x : Real, n : Nat |- log(x**n) == n*log(x)
tested  tested     python  lanky.known               log_of_a_power      the term computes what the annotations compute
proved  tested     lean    lanky.known               modulus_squared     z : Complex |- real(z*conj(z)) == abs(z)**2
tested  tested     python  lanky.known               modulus_squared     the term computes what the annotations compute

6 facts: 3 proved, 3 tested
```

A cited claim is restated in the citing proof's Lean by the text its own
command proved, `Lanky.log_of_a_power.as_cited`, byte for byte, never printed
again for the citation. Where a claim has no proof and Lean found none alone,
`lanky check` names the known facts whose shape occurs in the claim, the term
each fits, and its values there:

```text
NOT PROVED log_of_the_modulus at log_of_the_modulus.py:44: alpha : Complex | alpha != 0 |- log(abs(alpha)) == ...
  Lean found no proof alone. What lanky knows of its shape:
    modulus_squared rewrites real(z*conj(z)); here real(alpha*conj(alpha)), at z = alpha
  A proof cites them by name: from lanky.known import modulus_squared
```

## A fact over a family

A fact can be about any terms: `one_more_term` says that a sum to `n + 1` is
the sum to `n` plus its last term, whatever the terms are, as a fact over a
family `f`:

```python
@claim
def one_more_term(f: Fn[Nat, Real], n: Nat) -> (
    sum(f[k] for k in Fin[n + 1]) == sum(f[k] for k in Fin[n]) + f[n]
):
    """The sum to n + 1 is the sum to n plus its last term (Mathlib: Finset.sum_range_succ)."""
```

`examples/nicomachus.py` proves Nicomachus's theorem with it, by the
induction a textbook writes:

```python
from lanky.known import one_more_term


@claim
def nicomachus() -> all(
    sum(i**3 for i in Fin[n + 1]) == sum(i for i in Fin[n + 1]) ** 2 for n in Nat
):
    """The sum of the first cubes is the square of the sum of the first numbers."""
    for n in nicomachus.conclusion.domain:
        if n == 0:
            yield by()
        else:
            assert (
                sum(i**3 for i in Fin[n + 1])
                == sum(i**3 for i in Fin[n]) + n**3
                == sum(i for i in Fin[n]) ** 2 + n**3
                == (sum(i for i in Fin[n]) + n) ** 2
                == sum(i for i in Fin[n + 1]) ** 2
            ), by(one_more_term, nicomachus.conclusion[n - 1], gauss(n - 1))
            yield by()
```

Read it aloud: "For each n, in order. At n = 0, it follows directly.
Otherwise, the cubes to n + 1 sum to the cubes to n plus n cubed; that is the
square of the sum to n, plus n cubed; that is the square of the sum to n plus
n; and that is the square of the sum to n + 1: by one more term, nicomachus
at n − 1, and Gauss for n − 1."

`n` is the variable of the conclusion's `for`, not a parameter, because the
proof argues from smaller `n`: that is where a variable you induct on
belongs. `gauss` keeps `n` as a parameter, and `gauss(n - 1)` is that claim
for the input `n - 1`. The calculation is one `assert` of Python's own
chained comparison; its two ends are the conclusion's two sides, so the case
closes with `yield by()`, nothing to add.

`one_more_term` is cited by its name alone, and lanky finds the family and the
point from the link each citation supports: `f` is `i ↦ i**3` at the first
link and `i ↦ i` at the last, both at `n`. The links name their sums' index
`i` and the fact names it `k`, which is the reader's choice and no
difference. At `n - 1` the fact's left side is a term of the first link too,
but only at `n` are both of its sides, so `n` is the point. To say the family
yourself, give it as an input, written as a `lambda`:
`one_more_term(lambda i: i**3, n)`.
`--steps` shows the points lanky found:

```text
$ LANKY_LEAN_MATHLIB=~/mathlib uv run lanky check --table --steps nicomachus examples/nicomachus.py
...
STEPS nicomachus at nicomachus.py:65, as its proof says them:
  the claim, induction on n, 2 cases, 4 steps, 1 routine, using one_more_term and gauss
  nicomachus.py:74  otherwise:  sum(i**3 for i in Fin(n + 1)) == sum(i**3 for i in Fin(n)) + n**3  by one_more_term at (lambda i: i**3, n), the claim at (n - 1), gauss at (n - 1) and one_more_term at (lambda i: i, n)
                                                              == sum(i for i in Fin(n))**2 + n**3
                                                              == (sum(i for i in Fin(n)) + n)**2
                                                              == sum(i for i in Fin(n + 1))**2
```

The sums of `lanky.known` are stated over the reals, and these are sums of
integers. An equation between integers holds where its cast into the reals
does, so lanky states the fact at its point over the integers, as the step
reads it, and Lean shows it from the fact over the reals through the cast:
`one_more_term`, `geometric_sum` and the other sums apply to sums of `Nat`s
and `Int`s as they are. With Mathlib all three claims of the file read
`proved`, `gauss` and `cubes` by lanky's own induction:

```text
$ LANKY_LEAN_MATHLIB=~/mathlib uv run lanky check --table examples/nicomachus.py
STATUS  EFFECTIVE  BY      WHERE             OWNER          STATEMENT
------  ---------  ------  ----------------  -------------  -----------------------------------------------------------------------------------------------
proved  tested     lean    nicomachus.py:60  gauss          n : Nat |- 2*sum(i for i in Fin(n + 1)) == n*(n + 1)
tested  tested     python  nicomachus.py:60  gauss          the term computes what the annotations compute
proved  tested     lean    nicomachus.py:65  nicomachus     forall n in Nat. sum(i**3 for i in Fin(n + 1)) == sum(i for i in Fin(n + 1))**2
                                                            by its proof, nicomachus.py:70-81:
                                                              induction on n, 2 cases, 4 steps, 1 routine, using one_more_term and gauss
tested  tested     python  nicomachus.py:65  nicomachus     the term computes what the annotations compute
proved  tested     lean    nicomachus.py:84  cubes          n : Nat |- 4*sum(i**3 for i in Fin(n + 1)) == (n*(n + 1))**2
tested  tested     python  nicomachus.py:84  cubes          the term computes what the annotations compute
proved  tested     lean    lanky.known       one_more_term  f : Fn[Nat, Real], n : Nat |- sum(f[k] for k in Fin(n + 1)) == sum(f[k] for k in Fin(n)) + f[n]
tested  tested     python  lanky.known       one_more_term  the term computes what the annotations compute

8 facts: 4 proved, 4 tested
```

## Where a downward recurrence starts

Some functions, such as Bessel functions of high order, are computed by a recurrence
that runs downward, `y[n - 1] = a[n] * y[n] - b[n] * y[n + 1]`. Miller's method starts
it far up, from 1 and 0, and divides by `y[0]` at the end. How far up? Two facts say it
for exact numbers:

- `downward_recurrence_tail` is the exact error. The start leaves out
  `b[n] * ... * b[N]` times the value at `N + 1`, times a growth factor that you
  compute upward.
- `downward_recurrence_start` turns it into a check with bounds on `a` and `b`, so that
  one start serves a whole range of points.

Each asks for a bound on the function you want above the start. That is how it knows
which solution you mean: the one that grows with `n` has no such bound, and the loop
does not find it.

Two more facts are about the loop itself:

- `downward_recurrence_rounding` bounds what rounding does to `y[0]`: the error made at
  each step, times a growth factor that you compute upward, added up. It also covers
  Clenshaw's sum, and a loop that runs upward.
- `downward_recurrence_rounding_all` generalizes that to every index `m` in `0 .. N` at
  once using the upward Green's function `v[m, n]`.
- `downward_recurrence_divisor` is a lower bound for `y[0]`, the number Miller's method
  divides by. One run of the loop, with bounds on `a` and `b`, serves a range of points.
- `quotient_perturbation_bound` bounds the final normalization error `|a_hat / b_hat - a / b|`
  when `|b| >= b_min > 0` and perturbations `da, db` satisfy `db < b_min`.

## Rounding of Horner and Estrin evaluation, and conditioning

- `horner_rounding_bound` bounds the forward rounding error of degree-`n` Horner evaluation
  by `eps * sum(|x|**k * size[k])`.
- `estrin_rounding_bound` bounds the forward rounding error of depth-`L` Estrin tree
  evaluation, including repeated-squaring power rounding errors `eta[level]`.
- `orthogonal_preserves_norm` and `orthogonal_preserves_condition` prove `||Q x||_2 == ||x||_2`
  and `cond_2(Q A) == cond_2(A)` for any orthonormal-column matrix `Q`.
- `radix2_diagonal_norm_bound` and `radix2_similarity_condition_bound` bound 2-norms and
  condition numbers under exact power-of-two diagonal scaling `D` and similarity
  equilibration `D A D^-1`.

The first one is about real numbers with a stated error in each step: at most `eps` times
the size of the terms added there. That is the whole model of rounding. Whether your
arithmetic keeps to it is for you to say. Underflow, for one, breaks it.

## Where a series can be cut

`rest_of_a_series` bounds what the terms left out add up to. If from the first of them on
each term is at most `q` times the one before, with `q < 1`, the sum is at most the size of
that first term, divided by `1 - q`. So one look at the first term left out decides the cut, for any number of terms after it.

`examples/spherical_bessel.py` uses it with `q = 1/2`. Up to `x = 1/100`, three terms of
the scaled series of `i_n` and `j_n` are within `4e-16`, for every order `n` at once.

## Places in a buffer

A program that stores many short rows in one long buffer has to know two things:
no cell falls outside, and no two cells share a place. `lanky.known` says it for the
common ways to store rows:

| Stored | Stays inside | Every place used exactly once |
| --- | --- | --- |
| Rows laid end to end, as in a CSR matrix | `rows_in_bounds` | `rows_covered_once` |
| Lower triangle, `j <= i`, row after row | `lower_triangle_in_bounds` | `lower_triangle_covered_once` |
| Upper triangle, `i <= j`, row after row | `upper_triangle_in_bounds` | `upper_triangle_covered_once` |
| Full blocks, then a remainder | | `blocks_and_a_remainder` |

"Exactly once" is a count. One cell of the triangle is stored at each place:

```python
@claim
def lower_triangle_covered_once(
    size: Nat, place: Nat, in_buffer: place < size * (size + 1) // 2
) -> sum(1 for i in Fin[size] for j in Fin[i + 1] if i * (i + 1) // 2 + j == place) == 1:
    """A lower triangle packed row after row fills its buffer: exactly one cell is
    stored at each place (Mathlib: Finset.card_eq_one, by induction on the rows)."""
```

The triangle of all `(m, n)` with `0 <= m <= n <= p` has `size = p + 1`. It is a lower
triangle if `n` is the row, and an upper triangle if `m` is the row.

A full array needs no fact from the library. That its addresses fit in 32 bits is a
claim you write yourself, and Lean with Mathlib finds the proof alone:

```python
@claim
def address_fits_in_int32(
    i: Nat, j: Nat, rows: Nat, columns: Nat,
    row: i < rows, column: j < columns, small: rows * columns <= 2**31,
) -> i * columns + j < 2**31:
    """The address of a cell of a full array is a 32-bit integer."""
```

Without `small` the claim is false, and `lanky check` shows sizes where it breaks. These
claims are about whole numbers. That the program computes them without overflow on the
way, as in `i * (i + 1)` before it is halved, is a separate question.
