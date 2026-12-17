"""What lanky knows: library facts with plain names, each proved once with Mathlib.

``from lanky.known import log_of_a_power`` reads "from what lanky knows".
Each entry is an ordinary :func:`~lanky.theory.theorem`: a statement in
Python, under a plain name, with a docstring that says the fact in words and
cites the Mathlib lemma it is (``Mathlib: Real.log_pow``). The Mathlib names
are book citations, and they never appear in a user's file: a proof cites the
fact by its Python name, as it cites a hypothesis or a theorem of its own::

    from lanky.known import log_of_a_power, modulus_squared


    @claim
    def log_of_the_modulus(alpha: Complex, nonzero: alpha != 0) -> (
        log(abs(alpha)) == log(real(alpha * conj(alpha))) / 2
    ):
        \"\"\"log|alpha| with no square root: half the log of alpha times its conjugate.\"\"\"
        assert log(abs(alpha)) == log(abs(alpha) ** 2) / 2, by(log_of_a_power)
        return by(modulus_squared)

Each fact's Lean proof is written once, against the statement as lanky
prints it (the integer reading of :mod:`lanky.lean`: a natural is an ``Int``
with ``0 ≤ n`` among its hypotheses), and kept in a table the Lean oracle
reads, :mod:`lanky.oracles.known`. The table is screened for raw text before
Lean sees it (:func:`lanky.audit.screen`), and a CI job with Mathlib
proves every entry under the current printer, so a change to the printer
fails that job rather than silently turning the library into ``tested``. So
``lanky check`` on this file reads ``proved`` for every row where Mathlib is
installed, and ``tested`` without it, as any file does.

Importing this module builds the theorems below and nothing more: it pins no
tactic and reads no proof. The Lean oracle reads the table when it is asked
about one of these facts, under ``lanky check``, and only then does Lean
start. ``python file.py`` behaves exactly as it did before the import.

The sums are stated over the reals, and apply to sums of integers as they
are. ``one_more_term`` cited at ``sum(i**3 for i in Fin[n + 1])``, a sum of
naturals, has its family at ``i ↦ i**3``, whose values are integers; the
fact at that point is stated over the integers, as the step reads it, and
Lean shows it from the fact over the reals through the cast, which is
injective. So ``examples/nicomachus.py``'s proof cites it as it stands::

    assert (
        sum(i**3 for i in Fin[n + 1])
        == sum(i**3 for i in Fin[n]) + n**3
        == sum(i for i in Fin[n]) ** 2 + n**3
        == (sum(i for i in Fin[n]) + n) ** 2
        == sum(i for i in Fin[n + 1]) ** 2
    ), by(one_more_term, nicomachus.conclusion[n - 1], gauss(n - 1))

A fact here has no hypothesis it does not need. ``log_of_a_power`` holds for
every real ``x``, ``0`` and the negative numbers included, because Lean's
logarithm is total; Python's ``math.log`` has no value there, and where it
has one the two agree (see :mod:`lanky.semantics`). A theorem that cites it
keeps its own ``nonzero`` to say where ``log`` means what its reader thinks.

When Lean cannot prove a claim alone, ``lanky check`` names the facts of
this module whose shape occurs in it, which side of each fits and at what
values (:mod:`lanky.suggest`)::

    modulus_squared rewrites real(z*conj(z)); here real(alpha*conj(alpha)), at z = alpha
"""

from __future__ import annotations

from typing import Any

from lanky.prelude import Complex, Fin, Fn, Int, Nat, Real
from lanky.terms import conj, exp, log, real, sqrt
from lanky.theory import claim

__all__ = [
    "abs_of_negative",
    "abs_of_positive",
    "blocked_sum",
    "collect",
    "complex_triangle_inequality",
    "distribute",
    "exp_of_a_sum",
    "expand_reduction",
    "fiber_exchange",
    "geometric_sum",
    "log_of_a_power",
    "log_of_a_product",
    "merge_is_associative",
    "merge_is_commutative",
    "merge_with_nothing",
    "merged_parts",
    "merged_state",
    "modulus_of_a_product",
    "modulus_squared",
    "one_more_block",
    "one_more_term",
    "rescaled_running_sum",
    "rescaled_running_sum_between",
    "running_sum",
    "running_sum_between",
    "shifted_sum",
    "square_root_squared",
    "strided_partition_sum",
    "sum_exchange",
    "sum_of_a_constant",
    "sum_of_sums",
    "triangle_exchange",
    "triangle_inequality",
    "triangle_inequality_for_sums",
    "two_passes",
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
def merged_state(
    n: Nat,
    s: Fn[Int, Real],
    v: Fn[Int, Real],
    start: Int,
    middle: Int,
    end: Int,
    m1: Real,
    l1: Real,
    O1: Real,
    m2: Real,
    l2: Real,
    O2: Real,
    m: Real,
    ordered: (start <= middle) & (middle <= end),
    first_mass: l1 == sum(exp(s[j] - m1) for j in Fin[n] if (start <= j) & (j < middle)),
    first_numerator: O1
    == sum(exp(s[j] - m1) * v[j] for j in Fin[n] if (start <= j) & (j < middle)),
    second_mass: l2 == sum(exp(s[j] - m2) for j in Fin[n] if (middle <= j) & (j < end)),
    second_numerator: O2
    == sum(exp(s[j] - m2) * v[j] for j in Fin[n] if (middle <= j) & (j < end)),
) -> (
    exp(m1 - m) * l1 + exp(m2 - m) * l2
    == sum(exp(s[j] - m) for j in Fin[n] if (start <= j) & (j < end))
) & (
    exp(m1 - m) * O1 + exp(m2 - m) * O2
    == sum(exp(s[j] - m) * v[j] for j in Fin[n] if (start <= j) & (j < end))
):
    """Two partial states of a softmax, merged: each a peak m, a mass l and a weighted
    numerator O over its keys, the keys from start to middle and from middle to end;
    rescale each by exp(its peak - m) and add, and the merge is the state of all the
    keys at the peak m, any m (Mathlib: Finset.sum_union, Real.exp_add).

    Split-K decode merges the parts of a long key axis this way. A part's keys past
    n are not there, so a part may end in a masked tail; a part of no keys is the
    state (any peak, 0, 0), merge_with_nothing.
    """


def _merged(x: Any, y: Any, m: Any) -> tuple[Any, Any, Any]:
    """Two partial states ``(peak, mass, numerator)`` merged at the peak ``m``."""
    m1, l1, O1 = x
    m2, l2, O2 = y
    return (m, exp(m1 - m) * l1 + exp(m2 - m) * l2, exp(m1 - m) * O1 + exp(m2 - m) * O2)


def _same_state(x: Any, y: Any) -> Any:
    """Two states are one: the same peak, mass and numerator."""
    return (x[0] == y[0]) & (x[1] == y[1]) & (x[2] == y[2])


@claim
def merge_is_associative(
    m1: Real,
    l1: Real,
    O1: Real,
    m2: Real,
    l2: Real,
    O2: Real,
    m3: Real,
    l3: Real,
    O3: Real,
    m12: Real,
    m23: Real,
    m: Real,
) -> _same_state(
    _merged(_merged((m1, l1, O1), (m2, l2, O2), m12), (m3, l3, O3), m),
    _merged((m1, l1, O1), _merged((m2, l2, O2), (m3, l3, O3), m23), m),
):
    """Three partial states merged in either grouping, at any peaks in between, are one
    state (Mathlib: Real.exp_add, ring): the parts of split-K merge in a tree."""


@claim
def merge_is_commutative(
    m1: Real, l1: Real, O1: Real, m2: Real, l2: Real, O2: Real, m: Real
) -> _same_state(
    _merged((m1, l1, O1), (m2, l2, O2), m), _merged((m2, l2, O2), (m1, l1, O1), m)
):
    """Two partial states merged in either order are one state (Mathlib: add_comm)."""


@claim
def merge_with_nothing(m1: Real, l1: Real, O1: Real, m0: Real) -> _same_state(
    _merged((m1, l1, O1), (m0, 0, 0), m1), (m1, l1, O1)
):
    """A state of no keys, mass and numerator 0 at any peak m0, changes nothing it is
    merged with (Mathlib: Real.exp_zero): the empty start of a merge."""


@claim
def merged_parts(
    K: Nat,
    top: Real,
    peak: Fn[Int, Real],
    kept: Fn[Int, Real],
    total: Fn[Int, Real],
    scaled: all(kept[k] == exp(-peak[k]) * total[k] for k in Fin[K]),
) -> sum(exp(peak[k] - top) * kept[k] for k in Fin[K]) == exp(-top) * sum(
    total[k] for k in Fin[K]
):
    """K parts, each kept at its own peak, merged at any top: rescale each by
    exp(peak - top) and add, and the merge is the total kept at the top
    (Mathlib: Finset.mul_sum, Real.exp_add). merged_state over any number of parts."""


@claim
def fiber_exchange(n: Nat, m: Nat, c: Fn[Fin[n], Fin[m]], y: Fn[Fin[n], Real]) -> (
    sum(sum(y[i] for i in Fin[n] if c[i] == j) for j in Fin[m]) == sum(y[i] for i in Fin[n])
):
    """A sum regrouped by a map: what each j receives, summed over j, is the total
    (Mathlib: Finset.sum_fiberwise_of_maps_to).

    The scatter of an assembly loop: c[i] is where term i goes.
    """


@claim
def expand_reduction(
    m: Nat,
    n: Nat,
    acc: Fn[Fin[m], Fin[n + 1], Real],
    f: Fn[Fin[m], Fin[n], Real],
    starts: all(acc[i, 0] == 0 for i in Fin[m]),
    adds: all(acc[i, j + 1] == acc[i, j] + f[i, j] for j in Fin[n] for i in Fin[m]),
) -> all(acc[i, n] == sum(f[i, j] for j in Fin[n]) for i in Fin[m]):
    """Zero-initialize each cell i and accumulate f[i, j] over an outer j loop:
    every cell holds its own sum (Mathlib: Finset.sum_range_succ, by induction on n).

    The shape of reduction expansion: distributing an independent outer loop over
    a zero-initialized accumulation sum preserves every cell's sum.
    """


@claim
def strided_partition_sum(
    B: Nat, W: Nat, f: Fn[Int, Real], positive: W > 0
) -> sum(f[j] for j in Fin[B]) == sum(
    sum(f[tid + k * W] for k in Fin[(B + W - 1) // W] if tid + k * W < B)
    for tid in Fin[W]
):
    """Partition a sum into W strided residue classes, skipping tail indices past B
    (Mathlib: Finset.sum_sigma', Finset.sum_nbij').

    Each j in 0..B-1 falls in residue class tid = j % W at stride step k = j // W,
    with tid + k * W == j. The family is indexed by integers, but both sums read
    only 0 through B - 1. The equality holds over the reals. Floating-point partial
    sums may round differently.
    """


# }}}
