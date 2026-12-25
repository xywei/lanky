"""Built-in library facts (``from lanky.known import ...``), each proved once with Mathlib.

Each entry is a :func:`~lanky.theory.claim` citing its Mathlib lemma; proofs live in
:mod:`lanky.oracles.known` and are loaded lazily by the Lean oracle. Unproved claims receive
shape-matched suggestions from this module via :mod:`lanky.suggest`.
"""

from __future__ import annotations

from lanky.prelude import Complex, Fin, Fn, Int, Nat, Real
from lanky.terms import conj, exp, log, real, sqrt
from lanky.theory import claim

__all__ = [
    "abs_of_negative",
    "abs_of_positive",
    "blocked_sum",
    "blocks_and_a_remainder",
    "collect",
    "complex_triangle_inequality",
    "distribute",
    "downward_recurrence_divisor",
    "downward_recurrence_rounding",
    "downward_recurrence_rounding_all",
    "downward_recurrence_start",
    "downward_recurrence_tail",
    "estrin_rounding_bound",
    "exp_of_a_sum",
    "fiber_exchange",
    "geometric_sum",
    "horner_rounding_bound",
    "log_of_a_power",
    "log_of_a_product",
    "lower_triangle_covered_once",
    "lower_triangle_in_bounds",
    "modulus_of_a_product",
    "modulus_squared",
    "one_more_block",
    "one_more_term",
    "orthogonal_preserves_condition",
    "orthogonal_preserves_norm",
    "power_of_two_keeps_digits",
    "power_of_two_moves_range",
    "quotient_perturbation_bound",
    "radix2_diagonal_norm_bound",
    "radix2_similarity_condition_bound",
    "rescaled_recurrence",
    "rescaled_running_sum",
    "rescaled_running_sum_between",
    "rest_of_a_series",
    "rows_covered_once",
    "rows_in_bounds",
    "running_sum",
    "running_sum_between",
    "shifted_sum",
    "square_root_squared",
    "sum_exchange",
    "sum_of_a_constant",
    "sum_of_sums",
    "triangle_exchange",
    "triangle_inequality",
    "triangle_inequality_for_sums",
    "two_passes",
    "upper_triangle_covered_once",
    "upper_triangle_in_bounds",
]

# {{{ logarithms, exponentials and roots


@claim
def log_of_a_power(x: Real, n: Nat) -> log(x**n) == n * log(x):
    """The log of a power is the exponent times the log (Mathlib: Real.log_pow)."""


@claim
def log_of_a_product(x: Real, y: Real, x_positive: x > 0, y_positive: y > 0) -> (
    log(x * y) == log(x) + log(y)
):
    """The log of a product of positive numbers is the sum of their logs
    (Mathlib: Real.log_mul)."""


@claim
def exp_of_a_sum(x: Real, y: Real) -> exp(x + y) == exp(x) * exp(y):
    """The exponential of a sum is the product of the exponentials (Mathlib: Real.exp_add)."""


@claim
def square_root_squared(x: Real, nonnegative: x >= 0) -> sqrt(x) ** 2 == x:
    """The square root of a number that is not negative, squared, is the number
    (Mathlib: Real.sq_sqrt)."""


# }}}


# {{{ absolute values and moduli


@claim
def abs_of_positive(x: Real, positive: x > 0) -> abs(x) == x:
    """A positive number is its own absolute value (Mathlib: abs_of_pos)."""


@claim
def abs_of_negative(x: Real, negative: x < 0) -> abs(x) == -x:
    """A negative number's absolute value is its negation (Mathlib: abs_of_neg)."""


@claim
def modulus_squared(z: Complex) -> real(z * conj(z)) == abs(z) ** 2:
    """z times its conjugate is |z| squared, a real number
    (Mathlib: Complex.mul_conj, Complex.normSq_eq_norm_sq)."""


@claim
def modulus_of_a_product(z: Complex, w: Complex) -> abs(z * w) == abs(z) * abs(w):
    """The modulus of a product is the product of the moduli (Mathlib: norm_mul)."""


@claim
def triangle_inequality(x: Real, y: Real) -> abs(x + y) <= abs(x) + abs(y):
    """The absolute value of a sum is at most the sum of the absolute values
    (Mathlib: abs_add_le)."""


@claim
def complex_triangle_inequality(z: Complex, w: Complex) -> abs(z + w) <= abs(z) + abs(w):
    """The modulus of a sum is at most the sum of the moduli (Mathlib: norm_add_le)."""


# }}}


# {{{ products


@claim
def collect(a: Real, b: Real, x: Real) -> a * x + b * x == (a + b) * x:
    """Two products with the same right factor combine into one (Mathlib: add_mul)."""


# }}}


# {{{ finite sums


@claim
def one_more_term(f: Fn[Nat, Real], n: Nat) -> (
    sum(f[k] for k in Fin[n + 1]) == sum(f[k] for k in Fin[n]) + f[n]
):
    """The sum to n + 1 is the sum to n plus its last term (Mathlib: Finset.sum_range_succ)."""


@claim
def one_more_block(f: Fn[Nat, Real], n: Nat, B: Nat) -> (
    sum(f[k] for k in Fin[n + B]) == sum(f[k] for k in Fin[n]) + sum(f[n + i] for i in Fin[B])
):
    """The sum to n + B is the sum to n plus the next B terms, a block of them
    (Mathlib: Finset.sum_range_add).

    The shape of a loop over blocks: the terms seen after one more block of B.
    """


@claim
def blocked_sum(
    n: Nat, width: Nat, f: Fn[Int, Real], positive: width > 0
) -> sum(f[k] for k in Fin[n]) == sum(
    sum(f[b * width + j] for j in Fin[width] if b * width + j < n)
    for b in Fin[(n + width - 1) // width]
):
    """Group consecutive terms into blocks, skipping missing terms in the final block
    (Mathlib: Finset.sum_sigma', Finset.sum_nbij').

    Each k occurs at block k // width and position k % width. The family
    is indexed by integers, but both sums read only 0 through n - 1. The
    equality holds over the reals. Floating-point partial sums may round
    differently.
    """


@claim
def blocks_and_a_remainder(n: Nat, width: Nat, f: Fn[Int, Real], positive: width > 0) -> (
    sum(f[k] for k in Fin[n])
    == sum(sum(f[b * width + j] for j in Fin[width]) for b in Fin[n // width])
    + sum(f[n // width * width + j] for j in Fin[n % width])
):
    """Full blocks, then the terms left over, take every term exactly once
    (Mathlib: Finset.sum_nbij', Finset.sum_range_add).

    The shape of a loop unrolled or vectorized by width, with a scalar loop
    for its tail. blocked_sum keeps the tail as a last block with a guard.
    """


@claim
def shifted_sum(m: Nat, n: Nat, f: Fn[Nat, Real]) -> (
    sum(f[k] for k in Fin[n] if k >= m) == sum(f[k + m] for k in Fin[n - m])
):
    """The terms from m on, picked out by a guard, are a sum from 0 of the terms shifted
    by m (Mathlib: Finset.sum_filter, Finset.sum_nbij').

    The shape of a series that starts at order 1, ``for k in Fin[p + 1] if k >= 1``.
    """


@claim
def geometric_sum(r: Real, n: Nat) -> (r - 1) * sum(r**k for k in Fin[n]) == r**n - 1:
    """The first n powers of r, summed, times r - 1 (Mathlib: geom_sum_mul)."""


@claim
def rest_of_a_series(
    kept: Nat,
    terms: Nat,
    q: Real,
    term: Fn[Nat, Real],
    order: kept <= terms,
    below_one: q < 1,
    shrinks: all(abs(term[k + 1]) <= q * abs(term[k]) for k in Fin[terms] if k >= kept),
) -> (
    (1 - q) * abs(sum(term[k] for k in Fin[terms]) - sum(term[k] for k in Fin[kept]))
    <= abs(term[kept])
):
    """A sum cut after the first kept terms is off by at most the first term left out,
    divided by 1 - q, if from there on each term is at most q times the one before
    (Mathlib: Finset.abs_sum_le_sum_abs, by induction on terms).

    The bound does not depend on how many terms there are, so it also holds for the value
    of an infinite series whose terms go on like this. Exact numbers, no rounding.
    """


@claim
def sum_of_a_constant(c: Real, n: Nat) -> sum(c for k in Fin[n]) == n * c:
    """n terms that are all c add up to n times c (Mathlib: Finset.sum_const)."""


@claim
def distribute(c: Real, f: Fn[Nat, Real], n: Nat) -> (
    c * sum(f[k] for k in Fin[n]) == sum(c * f[k] for k in Fin[n])
):
    """A factor of every term comes out of the sum (Mathlib: Finset.mul_sum)."""


@claim
def sum_of_sums(f: Fn[Nat, Real], g: Fn[Nat, Real], n: Nat) -> (
    sum(f[k] + g[k] for k in Fin[n]) == sum(f[k] for k in Fin[n]) + sum(g[k] for k in Fin[n])
):
    """The sum of two terms, summed, is the two sums added (Mathlib: Finset.sum_add_distrib)."""


@claim
def triangle_inequality_for_sums(f: Fn[Nat, Real], n: Nat) -> (
    abs(sum(f[k] for k in Fin[n])) <= sum(abs(f[k]) for k in Fin[n])
):
    """The absolute value of a sum is at most the sum of the absolute values of its terms
    (Mathlib: Finset.abs_sum_le_sum_abs)."""


@claim
def sum_exchange(n: Nat, m: Nat, f: Fn[Fin[n], Fin[m], Real]) -> (
    sum(sum(f[i, j] for j in Fin[m]) for i in Fin[n])
    == sum(sum(f[i, j] for i in Fin[n]) for j in Fin[m])
):
    """Two finite sums exchange (Mathlib: Finset.sum_comm)."""


@claim
def two_passes(
    p: Nat, q: Nat, A: Fn[Fin[p], Real], B: Fn[Fin[q], Real], U: Fn[Fin[p], Fin[q], Real]
) -> (
    sum(A[r] * B[s] * U[r, s] for r in Fin[p] for s in Fin[q])
    == sum(A[r] * sum(B[s] * U[r, s] for s in Fin[q]) for r in Fin[p])
):
    """A separable weighted sum first sums each row, then combines the row sums
    (Mathlib: Finset.mul_sum, mul_assoc)."""


@claim
def triangle_exchange(q: Nat, f: Fn[Fin[q], Fin[q], Real]) -> (
    sum(f[a, b] for a in Fin[q] for b in Fin[q - a])
    == sum(f[a, b] for b in Fin[q] for a in Fin[q - b])
):
    """A sum over the triangle a + b < q, by rows or by columns (Mathlib: Finset.sum_comm').

    The shape of a compressed Taylor expansion's coefficients, whose orders
    a + b stay below q.
    """


@claim
def running_sum(
    T: Nat,
    a: Real,
    acc: Fn[Nat, Real],
    g: Fn[Nat, Real],
    starts: acc[0] == a,
    adds: all(acc[t + 1] == acc[t] + g[t] for t in Fin[T]),
) -> acc[T] == a + sum(g[t] for t in Fin[T]):
    """Start at a and add g[t] at each of T steps: the state holds a plus the T terms
    (Mathlib: Finset.sum_range_succ, by induction on T).

    The shape of a sum kept as it runs, one cell per step: a scan, a streaming
    mean, a sum walked a block at a time with g[t] the block's sum.
    """


@claim
def rescaled_running_sum(
    T: Nat,
    acc: Fn[Nat, Real],
    kept: Fn[Nat, Real],
    w: Fn[Nat, Real],
    r: Fn[Nat, Real],
    g: Fn[Nat, Real],
    starts: kept[0] == w[0] * acc[0],
    adds: all(acc[t + 1] == acc[t] + g[t] for t in Fin[T]),
    rescales: all(r[t] * w[t] == w[t + 1] for t in Fin[T]),
    keeps: all(kept[t + 1] == r[t] * kept[t] + w[t + 1] * g[t] for t in Fin[T]),
) -> kept[T] == w[T] * acc[T]:
    """A running sum kept scaled by w[t]: rescale by r[t] = w[t + 1] / w[t] at each
    step and add the step's term scaled by w[t + 1], and the state is the running
    sum times its last scale (Mathlib: mul_add, by induction on T).

    Any scale holds, and the scale may move at every step: the running maximum
    of a softmax, w[t] = exp(-m[t]) and r[t] = exp(m[t] - m[t + 1]), and the
    scaled forward algorithm of a hidden Markov model.
    """


@claim
def running_sum_between(
    first: Int,
    last: Int,
    a: Real,
    acc: Fn[Int, Real],
    g: Fn[Int, Real],
    within: (0 <= first) & (first <= last + 1),
    starts: acc[first] == a,
    adds: all(acc[t + 1] == acc[t] + g[t] for t in Fin[last + 1] if first <= t),
) -> acc[last + 1] == a + sum(g[t] for t in Fin[last + 1] if first <= t):
    """Start at a in the cell of block first and add g[t] at each block up to last:
    the cell after last holds a plus those terms (Mathlib: Finset.sum_insert, by
    induction on the blocks).

    A running sum between the first and the last block. The shape of a walk over
    a row's blocks that starts where the row does: a sliding window starts at
    its first key's block, not at block 0.
    """


@claim
def rescaled_running_sum_between(
    first: Int,
    last: Int,
    acc: Fn[Int, Real],
    kept: Fn[Int, Real],
    w: Fn[Int, Real],
    r: Fn[Int, Real],
    g: Fn[Int, Real],
    within: (0 <= first) & (first <= last + 1),
    starts: kept[first] == w[first] * acc[first],
    adds: all(acc[t + 1] == acc[t] + g[t] for t in Fin[last + 1] if first <= t),
    rescales: all(r[t] * w[t] == w[t + 1] for t in Fin[last + 1] if first <= t),
    keeps: all(
        kept[t + 1] == r[t] * kept[t] + w[t + 1] * g[t]
        for t in Fin[last + 1]
        if first <= t
    ),
) -> kept[last + 1] == w[last + 1] * acc[last + 1]:
    """A running sum between two blocks, kept at any scale: the kept state is the
    running sum times its last scale (Mathlib: mul_add, by induction on the blocks).

    rescaled_running_sum from block first rather than block 0, as a walk over a
    row's blocks starts where the row does.
    """


@claim
def fiber_exchange(n: Nat, m: Nat, c: Fn[Fin[n], Fin[m]], y: Fn[Fin[n], Real]) -> (
    sum(sum(y[i] for i in Fin[n] if c[i] == j) for j in Fin[m]) == sum(y[i] for i in Fin[n])
):
    """A sum regrouped by a map: what each j receives, summed over j, is the total
    (Mathlib: Finset.sum_fiberwise_of_maps_to).

    The scatter of an assembly loop: c[i] is where term i goes.
    """


# }}}


# {{{ recurrences that run downward

# All are about y[n - 1] = a[n] * y[n] - b[n] * y[n + 1], for n from N down to 1.


@claim
def downward_recurrence_tail(
    N: Nat,
    a: Fn[Nat, Real],
    b: Fn[Nat, Real],
    f: Fn[Nat, Real],
    t: Fn[Nat, Real],
    v: Fn[Nat, Real],
    tail: Fn[Nat, Real],
    wanted: all(f[n] == a[n + 1] * f[n + 1] - b[n + 1] * f[n + 2] for n in Fin[N]),
    computed: all(t[n] == a[n + 1] * t[n + 1] - b[n + 1] * t[n + 2] for n in Fin[N]),
    starts: (t[N] == 1) & (t[N + 1] == 0),
    rises: (v[0] == 0)
    & (v[1] == 1)
    & all(v[n + 2] == a[n + 1] * v[n + 1] - b[n] * v[n] for n in Fin[N]),
    shrinks: (tail[N + 1] == f[N + 1])
    & all(tail[n + 1] == b[n + 1] * tail[n + 2] for n in Fin[N]),
) -> all(t[0] * f[n] - f[0] * t[n] == v[n] * tail[n] for n in Fin[N + 2]):
    """What a downward recurrence leaves out when it starts from 1 and 0 at index N
    (Mathlib: linear_combination, by induction on n).

    f is the solution you want and t is what Miller's loop computes. t[n] * f[0] / t[0]
    differs from f[n] by v[n] * tail[n] / t[0], where tail[n] is the product
    b[n] * ... * b[N] * f[N + 1]. No size of a or b is assumed: the tail is small where
    that product is. Olver (1967, J. Res. NBS 71B, eq. 5.01) and Gautschi (1967, SIAM
    Review 9, eq. 3.15) have the error in other forms. Exact numbers, no rounding.
    """


@claim
def downward_recurrence_start(
    N: Nat,
    last: Nat,
    tol: Real,
    a: Fn[Nat, Real],
    b: Fn[Nat, Real],
    f: Fn[Nat, Real],
    t: Fn[Nat, Real],
    A: Fn[Nat, Real],
    B: Fn[Nat, Real],
    V: Fn[Nat, Real],
    T: Fn[Nat, Real],
    wanted: all(f[n] == a[n + 1] * f[n + 1] - b[n + 1] * f[n + 2] for n in Fin[N]),
    computed: all(t[n] == a[n + 1] * t[n + 1] - b[n + 1] * t[n + 2] for n in Fin[N]),
    starts: (t[N] == 1) & (t[N + 1] == 0),
    steps: all(
        (abs(a[n + 1]) <= A[n + 1]) & (abs(b[n + 1]) <= B[n + 1]) for n in Fin[N]
    ),
    rises: (V[0] == 0)
    & (V[1] >= 1)
    & all(V[n + 2] >= A[n + 1] * V[n + 1] + B[n] * V[n] for n in Fin[N]),
    shrinks: (T[N + 1] >= abs(f[N + 1]))
    & all(T[n + 1] >= B[n + 1] * T[n + 2] for n in Fin[N]),
    before: last <= N,
    nonzero: t[0] != 0,
    small: all(V[n] * T[n] <= tol * abs(t[0]) for n in Fin[last + 1]),
) -> all(abs(f[n] - t[n] * f[0] / t[0]) <= tol for n in Fin[last + 1]):
    """N is a good start: the downward recurrence gives f[0], ..., f[last] within tol
    (Mathlib: mul_le_mul, div_le_iff₀).

    A and B bound the sizes of a and b, so one check covers a whole range of points. Two
    conditions carry it. small: B[n] * ... * B[N] has to beat the growth V[n]. shrinks:
    f[N + 1] has a known bound. That one names the solution: one that grows with n has no
    such bound, and a downward loop does not find it. Exact numbers, no rounding.
    """


@claim
def rescaled_recurrence(
    N: Nat,
    a: Fn[Nat, Real],
    b: Fn[Nat, Real],
    t: Fn[Nat, Real],
    w: Fn[Nat, Real],
    c: Fn[Nat, Real],
    d: Fn[Nat, Real],
    kept: Fn[Nat, Real],
    computed: all(t[n] == a[n + 1] * t[n + 1] - b[n + 1] * t[n + 2] for n in Fin[N]),
    rescales: all(
        (c[n + 1] * w[n + 1] == a[n + 1] * w[n]) & (d[n + 1] * w[n + 2] == b[n + 1] * w[n])
        for n in Fin[N]
    ),
    starts: (kept[N] == w[N] * t[N]) & (kept[N + 1] == w[N + 1] * t[N + 1]),
    keeps: all(kept[n] == c[n + 1] * kept[n + 1] - d[n + 1] * kept[n + 2] for n in Fin[N]),
) -> all(kept[n] == w[n] * t[n] for n in Fin[N + 2]):
    """A downward recurrence kept at any scale: with the coefficients a[n] * w[n - 1] / w[n]
    and b[n] * w[n - 1] / w[n + 1] every value is w[n] times the old one
    (Mathlib: linear_combination, by induction on n).

    The scale may move at every step, for example to keep the numbers of a loop in range.
    """


@claim
def downward_recurrence_rounding(
    N: Nat,
    eps: Real,
    a: Fn[Nat, Real],
    b: Fn[Nat, Real],
    g: Fn[Nat, Real],
    y: Fn[Nat, Real],
    c: Fn[Nat, Real],
    size: Fn[Nat, Real],
    v: Fn[Nat, Real],
    exact: all(y[n] == g[n] + a[n + 1] * y[n + 1] - b[n + 1] * y[n + 2] for n in Fin[N]),
    starts: (c[N] == y[N]) & (c[N + 1] == y[N + 1]),
    rounded: all(
        abs(c[n] - (g[n] + a[n + 1] * c[n + 1] - b[n + 1] * c[n + 2])) <= eps * size[n]
        for n in Fin[N]
    ),
    sizes: all(
        size[n] == abs(g[n]) + abs(a[n + 1] * c[n + 1]) + abs(b[n + 1] * c[n + 2])
        for n in Fin[N]
    ),
    rises: (v[0] == 0)
    & (v[1] == 1)
    & all(v[n + 2] == a[n + 1] * v[n + 1] - b[n] * v[n] for n in Fin[N]),
) -> abs(c[0] - y[0]) <= eps * sum(abs(v[n + 1]) * size[n] for n in Fin[N]):
    """How far rounding moves y[0], when every step of a downward recurrence is off by at
    most eps times the size of its terms (Mathlib: abs_add_le, by induction on n).

    y is exact and c is what the loop computes. The error made at step n reaches y[0]
    times v[n + 1], which you compute upward, as in downward_recurrence_tail. With g == 0
    this is Miller's loop, and with the coefficients of a sum in g it is Clenshaw's. An
    upward loop is the same loop with the index counted from the top.

    The model of rounding is the condition rounded, and nothing else: real numbers c with
    that error in each step. It allows for cancellation, because size adds the terms
    without their signs. If each product, sum and difference is off by at most u times its
    exact value, eps == (1 + u)**3 - 1 will do. Underflow is not in the model. See Elliott
    (1968, J. Austral. Math. Soc. 8, 213) for Clenshaw's sum.
    """


@claim
def downward_recurrence_divisor(
    N: Nat,
    a: Fn[Nat, Real],
    b: Fn[Nat, Real],
    t: Fn[Nat, Real],
    A: Fn[Nat, Real],
    B: Fn[Nat, Real],
    low: Fn[Nat, Real],
    computed: all(t[n] == a[n + 1] * t[n + 1] - b[n + 1] * t[n + 2] for n in Fin[N]),
    starts: (t[N] == 1) & (t[N + 1] == 0),
    steps: all(
        (abs(a[n + 1]) >= A[n + 1]) & (abs(b[n + 1]) <= B[n + 1]) for n in Fin[N]
    ),
    lowest: (low[N] == 1)
    & (low[N + 1] == 0)
    & all(low[n] <= A[n + 1] * low[n + 1] - B[n + 1] * low[n + 2] for n in Fin[N]),
    positive: all(low[n] > 0 for n in Fin[N]),
) -> all(abs(t[n]) >= low[n] for n in Fin[N + 1]):
    """A lower bound for the divisor t[0] of Miller's method: run the loop once with a
    bound below the size of a and one above the size of b. It holds if that stays positive
    (Mathlib: abs_sub_abs_le_abs_sub, le_of_mul_le_mul_right, by induction on n).

    One run of low serves every a and b within the bounds A and B. If A >= 1 + B at every
    step, low == 1 meets the condition at every n up to N. Exact numbers, no rounding.
    """


@claim
def downward_recurrence_rounding_all(
    N: Nat,
    eps: Real,
    a: Fn[Nat, Real],
    b: Fn[Nat, Real],
    g: Fn[Nat, Real],
    y: Fn[Nat, Real],
    c: Fn[Nat, Real],
    size: Fn[Nat, Real],
    v: Fn[Nat, Nat, Real],
    exact: all(y[n] == g[n] + a[n + 1] * y[n + 1] - b[n + 1] * y[n + 2] for n in Fin[N]),
    starts: (c[N] == y[N]) & (c[N + 1] == y[N + 1]),
    rounded: all(
        abs(c[n] - (g[n] + a[n + 1] * c[n + 1] - b[n + 1] * c[n + 2])) <= eps * size[n]
        for n in Fin[N]
    ),
    sizes: all(
        size[n] == abs(g[n]) + abs(a[n + 1] * c[n + 1]) + abs(b[n + 1] * c[n + 2])
        for n in Fin[N]
    ),
    rises: all(
        (v[m, m] == 0)
        & (v[m, m + 1] == 1)
        & all(
            v[m, n + 2] == a[n + 1] * v[m, n + 1] - b[n] * v[m, n]
            for n in Fin[N]
            if n >= m
        )
        for m in Fin[N + 1]
    ),
) -> all(
    abs(c[m] - y[m]) <= eps * sum(abs(v[m, n + 1]) * size[n] for n in Fin[N] if n >= m)
    for m in Fin[N + 1]
):
    """How far rounding moves every value y[m] of a downward recurrence at once, using the
    upward Green's function v[m, n] from each index m (Mathlib: abs_add_le, by induction).

    Generalizes downward_recurrence_rounding from y[0] alone to all m = 0, ..., N in one
    statement: an error at step n >= m reaches y[m] scaled by v[m, n + 1].
    """


@claim
def quotient_perturbation_bound(
    a: Real,
    b: Real,
    a_hat: Real,
    b_hat: Real,
    da: Real,
    db: Real,
    b_min: Real,
    positive: b_min > 0,
    away: abs(b) >= b_min,
    num_err: abs(a_hat - a) <= da,
    den_err: abs(b_hat - b) <= db,
    den_safe: db < b_min,
) -> abs(a_hat / b_hat - a / b) <= (da + abs(a / b) * db) / (b_min - db):
    """Final normalization division error when numerator and denominator are perturbed and
    the exact denominator stays at least b_min away from zero
    (Mathlib: abs_sub_abs_le_abs_sub, div_le_div₀).

    Pairs with downward_recurrence_divisor (for b_min) and downward_recurrence_rounding_all
    (for da and db) to bound the final normalization f[n] = (t[n] * f[0]) / t[0] of
    Miller's algorithm.
    """


# }}}


# {{{ rounding of Horner and Estrin polynomial evaluation


@claim
def horner_rounding_bound(
    n: Nat,
    x: Real,
    eps: Real,
    a: Fn[Nat, Real],
    p: Fn[Nat, Real],
    h: Fn[Nat, Real],
    size: Fn[Nat, Real],
    exact_start: p[n] == a[n],
    exact_step: all(p[k] == a[k] + x * p[k + 1] for k in Fin[n]),
    starts: h[n] == a[n],
    rounded: all(abs(h[k] - (a[k] + x * h[k + 1])) <= eps * size[k] for k in Fin[n]),
    sizes: all(size[k] == abs(a[k]) + abs(x * h[k + 1]) for k in Fin[n]),
) -> abs(h[0] - p[0]) <= eps * sum(abs(x) ** k * size[k] for k in Fin[n]):
    """How far rounding moves Horner's evaluation of a degree-n polynomial, when each step
    is off by at most eps times the magnitude sum of its terms
    (Mathlib: abs_add_le, by induction on n).

    p[0] is the exact polynomial sum(a[k] * x**k) and h[0] is what Horner's loop computes.
    Under IEEE-754 arithmetic with unit roundoff u (no underflow), eps == (1 + u)**2 - 1
    holds for unfused multiply-add and eps == u holds for FMA.
    """


@claim
def estrin_rounding_bound(
    L: Nat,
    eps: Real,
    X: Fn[Nat, Real],
    Xhat: Fn[Nat, Real],
    eta: Fn[Nat, Real],
    P: Fn[Nat, Nat, Real],
    Q: Fn[Nat, Nat, Real],
    S: Fn[Nat, Nat, Real],
    E: Fn[Nat, Nat, Real],
    pow_err: all(abs(Xhat[level] - X[level]) <= eta[level] for level in Fin[L]),
    leaves: all(abs(Q[0, j] - P[0, j]) <= E[0, j] for j in Fin[2**L]),
    exact_tree: all(
        P[level + 1, j] == P[level, 2 * j] + X[level] * P[level, 2 * j + 1]
        for level in Fin[L]
        for j in Fin[2**L]
        if j * 2 ** (level + 1) < 2**L
    ),
    rounded_tree: all(
        abs(Q[level + 1, j] - (Q[level, 2 * j] + Xhat[level] * Q[level, 2 * j + 1]))
        <= eps * S[level, j]
        for level in Fin[L]
        for j in Fin[2**L]
        if j * 2 ** (level + 1) < 2**L
    ),
    sizes: all(
        S[level, j] == abs(Q[level, 2 * j]) + abs(Xhat[level] * Q[level, 2 * j + 1])
        for level in Fin[L]
        for j in Fin[2**L]
        if j * 2 ** (level + 1) < 2**L
    ),
    bounds: all(
        E[level + 1, j]
        >= eps * S[level, j]
        + E[level, 2 * j]
        + abs(X[level]) * E[level, 2 * j + 1]
        + eta[level] * abs(Q[level, 2 * j + 1])
        for level in Fin[L]
        for j in Fin[2**L]
        if j * 2 ** (level + 1) < 2**L
    ),
) -> abs(Q[L, 0] - P[L, 0]) <= E[L, 0]:
    """How far rounding moves Estrin's binary-tree evaluation of depth L, accounting for
    both per-node multiply-add rounding and repeated-squaring error in Xhat[level]
    (Mathlib: abs_add_le, by induction on L).

    P[level, j] is the exact tree with X[level] = x**(2**level), Q[level, j] is the
    computed tree with rounded powers Xhat[level], and E[L, 0] bounds |Q[L, 0] - P[L, 0]|.
    """


# }}}


# {{{ scaling by powers of two and orthogonal changes of basis

# Numbers are counted in units of the smallest one a format has. A number of the format is
# then m * 2**e, with a whole number m of limited length, the digits, and e >= 0.


@claim
def power_of_two_keeps_digits(m: Int, e: Nat, k: Nat) -> (m * 2 ** (e + k)) / 2**k == m * 2**e:
    """Scaled down by 2**k, a number keeps its digits m, and only the exponent moves
    (Mathlib: pow_add).

    The exponent has to have room for it, e + k >= k: 3 / 2 is not a whole number of
    units. Read from right to left it is scaling up, which always has room below.
    """


@claim
def power_of_two_moves_range(
    x: Real,
    low: Nat,
    high: Nat,
    k: Nat,
    within: (2 ** (low + k) <= abs(x)) & (abs(x) < 2 ** (high + k)),
) -> (2**low <= abs(x / 2**k)) & (abs(x / 2**k) < 2**high):
    """Scaled down by 2**k, sizes from 2**(low + k) to 2**(high + k) become sizes from
    2**low to 2**high (Mathlib: le_div_iff₀, div_lt_iff₀).

    With high == low + 1 for the largest entry of a column, this picks the k that brings
    that entry to a size from 2**low to 2**(low + 1). power_of_two_keeps_digits says
    which of the other entries keep all their digits.
    """


@claim
def orthogonal_preserves_norm(
    n: Nat,
    Q: Fn[Fin[n], Fin[n], Real],
    x: Fn[Fin[n], Real],
    unit_columns: all(sum(Q[k, i] * Q[k, i] for k in Fin[n]) == 1 for i in Fin[n]),
    orthogonal_columns: all(
        sum(Q[k, i] * Q[k, j] for k in Fin[n]) == 0
        for i in Fin[n]
        for j in Fin[n]
        if i != j
    ),
) -> sqrt(sum(sum(Q[k, i] * x[i] for i in Fin[n]) ** 2 for k in Fin[n])) == sqrt(
    sum(x[i] ** 2 for i in Fin[n])
):
    """An orthogonal matrix Q (Q^T Q = I) preserves the Euclidean 2-norm: ||Q x||_2 == ||x||_2
    (Mathlib: Finset.sum_comm, Finset.sum_eq_single).
    """


@claim
def orthogonal_preserves_condition(
    m: Nat,
    n: Nat,
    Q: Fn[Fin[m], Fin[m], Real],
    A: Fn[Fin[m], Fin[n], Real],
    x: Fn[Fin[n], Real],
    sigma_min: Real,
    sigma_max: Real,
    unit_columns: all(sum(Q[k, i] * Q[k, i] for k in Fin[m]) == 1 for i in Fin[m]),
    orthogonal_columns: all(
        sum(Q[k, i] * Q[k, j] for k in Fin[m]) == 0
        for i in Fin[m]
        for j in Fin[m]
        if i != j
    ),
    lower: sigma_min * sqrt(sum(x[j] ** 2 for j in Fin[n]))
    <= sqrt(sum(sum(A[i, j] * x[j] for j in Fin[n]) ** 2 for i in Fin[m])),
    upper: sqrt(sum(sum(A[i, j] * x[j] for j in Fin[n]) ** 2 for i in Fin[m]))
    <= sigma_max * sqrt(sum(x[j] ** 2 for j in Fin[n])),
) -> (
    sigma_min * sqrt(sum(x[j] ** 2 for j in Fin[n]))
    <= sqrt(
        sum(
            sum(sum(Q[k, i] * A[i, j] for i in Fin[m]) * x[j] for j in Fin[n]) ** 2
            for k in Fin[m]
        )
    )
) & (
    sqrt(
        sum(
            sum(sum(Q[k, i] * A[i, j] for i in Fin[m]) * x[j] for j in Fin[n]) ** 2
            for k in Fin[m]
        )
    )
    <= sigma_max * sqrt(sum(x[j] ** 2 for j in Fin[n]))
):
    """Left multiplication by an orthogonal matrix Q preserves every 2-norm singular-value
    bound of A, hence cond_2(Q A) == cond_2(A)
    (Mathlib: Finset.sum_comm, Finset.sum_eq_single).
    """


@claim
def radix2_diagonal_norm_bound(
    n: Nat,
    e_min: Nat,
    e_max: Nat,
    e: Fn[Fin[n], Nat],
    x: Fn[Fin[n], Real],
    exponents: all((e_min <= e[i]) & (e[i] <= e_max) for i in Fin[n]),
) -> (
    2**e_min * sqrt(sum(x[i] ** 2 for i in Fin[n]))
    <= sqrt(sum((2 ** e[i] * x[i]) ** 2 for i in Fin[n]))
) & (
    sqrt(sum((2 ** e[i] * x[i]) ** 2 for i in Fin[n]))
    <= 2**e_max * sqrt(sum(x[i] ** 2 for i in Fin[n]))
):
    """A radix-2 diagonal scaling D = diag(2**e[i]) with e_min <= e[i] <= e_max scales the
    2-norm by between 2**e_min and 2**e_max, so cond_2(D) <= 2**(e_max - e_min)
    (Mathlib: Real.sqrt_le_sqrt, Finset.sum_le_sum).
    """


@claim
def radix2_similarity_condition_bound(
    n: Nat,
    e_min: Nat,
    span: Nat,
    e: Fn[Fin[n], Nat],
    A: Fn[Fin[n], Fin[n], Real],
    x: Fn[Fin[n], Real],
    sigma_min: Real,
    sigma_max: Real,
    nonneg_min: sigma_min >= 0,
    nonneg_max: sigma_max >= 0,
    exponents: all((e_min <= e[i]) & (e[i] <= e_min + span) for i in Fin[n]),
    lower: sigma_min * sqrt(sum((x[j] / 2 ** e[j]) ** 2 for j in Fin[n]))
    <= sqrt(sum(sum(A[i, j] * (x[j] / 2 ** e[j]) for j in Fin[n]) ** 2 for i in Fin[n])),
    upper: sqrt(sum(sum(A[i, j] * (x[j] / 2 ** e[j]) for j in Fin[n]) ** 2 for i in Fin[n]))
    <= sigma_max * sqrt(sum((x[j] / 2 ** e[j]) ** 2 for j in Fin[n])),
) -> (
    (sigma_min / 2**span) * sqrt(sum(x[j] ** 2 for j in Fin[n]))
    <= sqrt(
        sum(
            sum((2 ** e[i] * A[i, j] / 2 ** e[j]) * x[j] for j in Fin[n]) ** 2
            for i in Fin[n]
        )
    )
) & (
    sqrt(
        sum(
            sum((2 ** e[i] * A[i, j] / 2 ** e[j]) * x[j] for j in Fin[n]) ** 2
            for i in Fin[n]
        )
    )
    <= (sigma_max * 2**span) * sqrt(sum(x[j] ** 2 for j in Fin[n]))
):
    """Radix-2 diagonal similarity equilibration D A D^-1 with exponents in [e_min, e_min + span]
    bounds the 2-norm amplification between sigma_min / 2**span and sigma_max * 2**span, so
    cond_2(D A D^-1) <= 2**(2 * span) * cond_2(A)
    (Mathlib: Real.sqrt_le_sqrt, Finset.sum_le_sum, pow_add).
    """


# }}}


# {{{ places in a buffer


@claim
def rows_in_bounds(
    starts: Fn[Nat, Int],
    rows: Nat,
    b: Nat,
    a_row: b < rows,
    in_order: all(starts[k] <= starts[k + 1] for k in Fin[rows]),
) -> starts[b + 1] <= starts[rows]:
    """Rows laid end to end stay inside the buffer: none ends after the last one
    (Mathlib: Int.le_induction).

    The row starts of a CSR matrix, or the first point of each box of a tree.
    """


@claim
def rows_covered_once(
    starts: Fn[Nat, Int],
    rows: Nat,
    place: Nat,
    from_zero: starts[0] == 0,
    in_order: all(starts[b] <= starts[b + 1] for b in Fin[rows]),
    in_buffer: place < starts[rows],
) -> sum(1 for b in Fin[rows] if (starts[b] <= place) & (place < starts[b + 1])) == 1:
    """Rows laid end to end leave no gap and never overlap: exactly one row holds
    each place of the buffer (Mathlib: Finset.card_eq_one, by induction on the rows).

    An empty row holds no place, and is allowed.
    """


@claim
def lower_triangle_in_bounds(
    i: Nat, j: Nat, size: Nat, in_triangle: (j <= i) & (i < size)
) -> i * (i + 1) // 2 + j < size * (size + 1) // 2:
    """A lower triangle packed row after row stays inside its buffer
    (Mathlib: Int.ediv_mul_cancel, Int.even_mul_succ_self).

    Row i holds i + 1 cells, so i * (i + 1) // 2 cells come before it.
    """


@claim
def lower_triangle_covered_once(
    size: Nat, place: Nat, in_buffer: place < size * (size + 1) // 2
) -> sum(1 for i in Fin[size] for j in Fin[i + 1] if i * (i + 1) // 2 + j == place) == 1:
    """A lower triangle packed row after row fills its buffer: exactly one cell is
    stored at each place (Mathlib: Finset.card_eq_one, by induction on the rows).

    No two cells share a place, and no place is left empty.
    """


@claim
def upper_triangle_in_bounds(
    i: Nat, j: Nat, size: Nat, in_triangle: (i <= j) & (j < size)
) -> i * (2 * size - i + 1) // 2 + (j - i) < size * (size + 1) // 2:
    """An upper triangle packed row after row stays inside its buffer
    (Mathlib: Int.ediv_mul_cancel, Int.even_mul_succ_self).

    Row i holds size - i cells, so i * (2 * size - i + 1) // 2 cells come before it.
    """


@claim
def upper_triangle_covered_once(
    size: Nat, place: Nat, in_buffer: place < size * (size + 1) // 2
) -> (
    sum(
        1
        for i in Fin[size]
        for j in Fin[size]
        if (i <= j) & (i * (2 * size - i + 1) // 2 + (j - i) == place)
    )
    == 1
):
    """An upper triangle packed row after row fills its buffer: exactly one cell is
    stored at each place (Mathlib: Finset.card_eq_one, by induction on the rows).

    No two cells share a place, and no place is left empty.
    """


# }}}
