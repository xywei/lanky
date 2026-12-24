"""Why a bound on a sum over primes puts the zeros of zeta on a line.

A proof of the Riemann hypothesis was released in November 2026. The computer program Lean
has checked it, and people are still reading it. Almost all of its length proves one bound
on one sum over primes. This file is about the short rest: why that bound is enough. It
takes the bound as given, in the box of part 4, and does not explain it.

    python examples/primes_and_zeros.py         prints the tables (a few seconds)
    lanky check examples/primes_and_zeros.py    checks the four statements marked @claim

A @claim reads as a sentence: for the inputs in the brackets, what follows the arrow holds.
"""

from __future__ import annotations

from functools import cache
from math import log, pi

from lanky import Complex, Fin, Fn, Nat, Real, claim, real

# ---------------------------------------------------------------------------------------
# 1. The question: where is zeta zero?


def zeta(s: Complex) -> Complex:
    """1 + 1/2**s + 1/3**s + 1/4**s + ...

    The sum itself settles only when the real part of s is above 1. Adding what an
    integral says about the terms after the N-th gives its value further left as well,
    here to about six digits.
    """
    s, N = complex(s), 1000
    rest = N ** (1 - s) / (s - 1) - N**-s / 2 + s * N ** (-s - 1) / 12
    return sum(n**-s for n in range(1, N + 1)) + rest


# The first ten zeros above the real axis are at 1/2 + i*t, for these t, to six decimals.
# Zeta at the ten points of HEIGHTS: at most 7e-07 in size.
HEIGHTS = [14.134725, 21.022040, 25.010858, 30.424876, 32.935062,
           37.586178, 40.918719, 43.327073, 48.005151, 49.773832]


@claim(cite="Alpöge with Claude, 2026. Lean: riemannZeta_eq_zero_re")
def riemann_hypothesis() -> all(
    real(s) == 1 / 2 for s in Complex if (zeta(s) == 0) & (0 < real(s)) & (real(s) < 1)
):
    """Every zero of zeta with real part between 0 and 1 has real part exactly 1/2.

    (Zeta is also zero at -2, -4, -6, ... Those are well understood and not in question.)
    """


# ---------------------------------------------------------------------------------------
# 2. A zero is a wave in the primes


@cache
def smallest_factor(n: Nat) -> Nat:
    """The smallest prime that divides n. For n > 1 it is n itself exactly when n is prime."""
    if n % 2 == 0:
        return 2
    return next((k for k in range(3, int(n**0.5) + 1, 2) if n % k == 0), n)


def log_prime(n):
    """log(p) when n is a prime p or a power of it (p, p*p, p*p*p, ...), and otherwise 0."""
    p = smallest_factor(n)
    while n > 1 and n % p == 0:
        n = n // p
    return log(p) if n == 1 else 0


def prime_sum(x):
    """Add log(p) * (1/n - 1/x) over the primes, and powers of primes, n up to x."""
    return sum(log_prime(n) * (1 / n - 1 / x) for n in range(2, x + 1))


def trend(x):
    """The smooth curve that prime_sum follows. 0.577216 is Euler's constant."""
    return log(x) - 1 - 0.577216 + log(2 * pi) / x


def wave(zero, x):
    """What the zero, together with its mirror image below the real axis, adds at x.

    Its size is x ** (b - 1), where b is the real part of the zero. The imaginary part
    sets how fast it swings as log(x) grows.
    """
    return 2 * (x ** (zero - 1) / (zero * (1 - zero))).real


# One column below knows only primes, the other only zeros. They agree, up to the waves of
# the zeros that are not in HEIGHTS.
#
#        x    primes: prime_sum - trend    zeros: ten waves
#      100             -0.001162             -0.001177
#      300              0.000674              0.000496
#     1000             -0.000307             -0.000353
#     3000              0.000290              0.000312
#    10000             -0.000009             -0.000024
#    30000              0.000046              0.000038
#
# So asking where the zeros are is asking how large the waves are. A zero on the line
# makes a wave of size x ** (-1/2). A zero to its right, b > 1/2, makes one that dies out
# more slowly, and for large x it stands far above every wave from the line.


# ---------------------------------------------------------------------------------------
# 3. The sum the proof uses
#
# The proof does not bound prime_sum. It filters the primes twice, because the filtered
# sum is the one its method can reach:
#
#   * keep only n = 1, 18481, 36961, ..., the numbers that leave remainder 1 modulo 18480;
#   * pick a prime d, and drop n if it leaves the same remainder modulo d as some square
#     does. That is about half of them. Count the others twice.

STEP = 18480
D = 9239  # the smallest d the proof allows: a prime that is 9239 modulo 18480


def weight(n, d):
    """How much n counts: 2*log(p), or log(p) if d divides n, or 0 if a filter drops it."""
    if n % STEP != 1 or n == 1:
        return 0
    test = pow(n, (d - 1) // 2, d)  # n ** ((d - 1) / 2) modulo d
    if test == 1:  # n leaves the same remainder as a square (Euler's test)
        return 0
    return log_prime(n) if test == 0 else 2 * log_prime(n)


def filtered_sum(x, d=D):
    """prime_sum again, over what the two filters keep. (The range steps from 1 by 18480.)"""
    return sum(weight(n, d) * (1 / n - 1 / x) for n in range(1, int(x) + 1, STEP))


@cache
def level(d):
    """filtered_sum(x) - log(x)/3840 settles at a number as x grows. Here it is read at 10**9."""
    return filtered_sum(10**9, d) - log(10**9) / 3840


def excess(x: Real, d: Nat) -> Real:
    """How far the filtered sum is above its smooth curve, log(x)/3840 + level.

    3840 of the remainders modulo 18480 have no factor in common with 18480. The primes
    are shared out evenly among those, so one of them gets 1/3840 of the total. The
    second filter does not change that: it drops half and counts the other half twice.
    """
    return filtered_sum(x, d) - log(x) / 3840 - level(d)


# The filters change the waves, and only in this way:
#
#   * every zero of zeta still adds its wave, now divided by 3840;
#   * the first filter adds the zeros of some relatives of zeta. Their waves also carry a
#     plus sign;
#   * the second filter adds zeros of further functions, which depend on d. Their waves
#     carry a MINUS sign.


# ---------------------------------------------------------------------------------------
# 4. THE BOX: what this file does not explain


def bound(x, eps):
    """A large number times x ** (-1/2 + eps)."""
    return 491552 * x ** (-1 / 2 + eps)


@claim(cite="Alpöge with Claude, 2026. Lean: New.eventually_primeRemainder_le_mul_rpow")
def primes_never_run_far_ahead() -> all(
    any(all(excess(x, d) <= bound(x, eps) for x in Real if x >= start) for start in Real)
    for d in Nat if (d % 18480 == 9239) & (smallest_factor(d) == d)
    for eps in Real if eps > 0
):
    """For each allowed prime d and each eps > 0: from some start on, excess is below bound.

    This is the new result. By the count of the Riemann Proof Atlas (arXiv 2612.08225),
    794 of the 802 files of the proof are behind it. Three things to notice.

    It is one-sided: it does not say how far below its curve the sum can fall.
    It does not say where start is, so no table can test it.
    The size of 491552 is of no importance. Only the power of x is used below.
    """


#            x    filtered_sum    excess (d = 9239)    bound (eps = 0.01)
#       100000        0.000000             0.00072              1744
#      1000000        0.000087             0.00021               564
#     10000000        0.000537             0.00006               183
#
# The excess is far below the bound here. The bound is not meant to be close.


# ---------------------------------------------------------------------------------------
# 5. Why the bound leaves no zero to the right of the line
#
# Suppose zeta had a zero at b + i*t with b > 1/2. Its wave has size x ** (b - 1), which
# in the end is larger than any constant times x ** (-1/2 + eps), if eps < b - 1/2. The
# table shows it for b = 3/4: the wave passes the bound between 10**40 and 10**50.
#
#         x    size of a wave with b = 3/4, over 3840    bound (eps = 0.01)
#     1e+10                       8e-09                       6e+00
#     1e+20                       3e-11                       8e-05
#     1e+30                       8e-14                       1e-09
#     1e+40                       3e-16                       1e-14
#     1e+50                       8e-19                       2e-19
#     1e+60                       3e-21                       2e-24
#
# That is the idea. But could the other waves cancel this one just where it is high? They
# cannot, and this is the reason:
#
#   a. Choose d so that the functions behind the MINUS waves have no zero as far right as
#      ours, neither at its height nor on the real axis. There is always such a d. (That was
#      known before 2026, and it is why the box is stated for every allowed d.) Now every
#      wave that matters has a plus sign.
#
#   b. Let  gap(x) = bound(x) - excess(x),  with eps < b - 1/2. By the box, gap is never
#      negative once x is large. Add up  gap(x) * x ** (-s)  over all x, and call it
#      total(s). For a real s the factors x ** (-s) are positive. For s = r + i*t they
#      have the same size as for s = r, but turn like the hand of a clock.
#
#   c. As s moves in to b + i*t from the right, the hand turns in step with our wave, all
#      the pushes add up, and total(s) grows without limit. Without the turning the total
#      can only be larger: turning cancels, it never adds. That is the next claim. So on
#      the real axis total(s) must grow without limit too, at b or already at some r to
#      the right of b.


@claim
def turning_only_cancels(push: Fn[Nat, Complex], n: Nat) -> (
    abs(sum(push[k] for k in Fin[n])) <= sum(abs(push[k]) for k in Fin[n])
):
    """n pushes in different directions take you no further than n pushes in one direction.

    push[0], push[1], ... are any complex numbers. Fin[n] is Python's range(n).
    """


#   d. Only a zero at r itself, of zeta or of a relative, can make the total grow without
#      limit there. By (a) its wave has a plus sign in excess, so a minus sign in gap, and
#      the total goes to minus infinity. (r is below 1: there are no zeros from 1 on.) But
#      gap is never negative for large x, so the total cannot go to minus infinity.
#
# So there was no such zero. (Values of gap at small x may be negative. They change the
# total by a finite amount, which does not matter to something that grows without limit.)


# ---------------------------------------------------------------------------------------
# 6. Both sides
#
# So far: no zero of zeta has real part above 1/2. Zeta has a symmetry, known since 1859:
# if b + i*t is a zero with 0 < b < 1, so is (1 - b) + i*t. A zero left of the line would
# have a mirror image right of it.


@claim
def only_the_line_is_left(b: Real, zero: b <= 1 / 2, mirror_image: 1 - b <= 1 / 2) -> b == 1 / 2:
    """If neither a zero nor its mirror image is right of the line, both are on it."""


# That is riemann_hypothesis of part 1.


# ---------------------------------------------------------------------------------------
# 7. Who checked what
#
#   * The box and riemann_hypothesis are taken from the proof, which is not repeated here
#     (github.com/leanprover-community/riemann-hypothesis). In primes_and_zeros.lean, next
#     to this file, Lean confirms that the proof gives both for the functions as they are
#     defined here, and that the box is enough for riemann_hypothesis, which is the step of
#     parts 5 and 6. That the functions were copied correctly was checked by eye. The
#     statements are about the exact zeta and level, the program computes some digits.
#   * The two short claims of parts 5 and 6 are checked when you run  lanky check.
#   * The comments a. to d. were written for people, and no program has checked them. The
#     tables show what happens at the numbers in them. They prove nothing about the rest.


# ---------------------------------------------------------------------------------------
# The tables

if __name__ == "__main__":
    zeros = [1 / 2 + 1j * t for t in HEIGHTS]

    largest = max(abs(zeta(zero)) for zero in zeros)
    print(f"zeta at the ten points of HEIGHTS: at most {largest:.0e} in size")

    print("\n      x    primes: prime_sum - trend    zeros: ten waves")
    for x in (100, 300, 1000, 3000, 10000, 30000):
        print(f"{x:7}{prime_sum(x) - trend(x):22.6f}{sum(wave(z, x) for z in zeros):22.6f}")

    print(f"\n          x    filtered_sum    excess (d = {D})    bound (eps = 0.01)")
    for x in (10**5, 10**6, 10**7):
        print(f"{x:11}{filtered_sum(x):16.6f}{excess(x, D):20.5f}{bound(x, 0.01):18.0f}")

    print("\n       x    size of a wave with b = 3/4, over 3840    bound (eps = 0.01)")
    zero = 3 / 4 + 1j * HEIGHTS[0]
    for x in (1e10, 1e20, 1e30, 1e40, 1e50, 1e60):
        size = 2 * x ** (3 / 4 - 1) / abs(zero * (1 - zero)) / 3840
        print(f"{x:8.0e}{size:28.0e}{bound(x, 0.01):28.0e}")
