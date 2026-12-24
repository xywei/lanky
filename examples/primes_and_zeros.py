"""Why a bound on a sum over primes puts the zeros of zeta on a line.

A proof of the Riemann hypothesis was released in November 2026. The computer program Lean
has checked it, and people are still reading it. Almost all of its length proves one bound
on one sum over primes. This file is about the short rest: why that bound is enough. It
takes the bound as given, in the box of part 4, and does not explain it.

    python examples/primes_and_zeros.py         prints the tables (a few seconds)
    lanky check examples/primes_and_zeros.py    answers for each statement marked @claim

Two of the four, in parts 1 and 4, are taken from that proof and only cited here. The two in
parts 5 and 6 are checked here. A @claim reads as a sentence: for the inputs in the brackets, what follows the arrow holds.
"""

from __future__ import annotations

from functools import cache
from math import cos, log, pi

from lanky import Complex, Fin, Fn, Nat, Real, claim, real

# ---------------------------------------------------------------------------------------
# 1. The question: where is zeta zero?


def zeta(s: Complex) -> Complex:
    """1 + 1/2**s + 1/3**s + 1/4**s + ...

    The sum itself settles only when the real part of s is above 1. Adding what an
    integral says about the terms after the N-th gives its value further left as well: to
    five decimals for real part 0 and up, imaginary part up to 100. Outside it is far off.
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

    (Zeta is also zero at -2, -4, -6, ... Those are well understood and not in question,
    and the function above does not reach them.)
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
    """The smooth curve that prime_sum follows. 0.5772157 is Euler's constant."""
    return log(x) - 1 - 0.5772157 + log(2 * pi) / x


def wave(zero, x):
    """What the zero b + i*t, together with the zero b - i*t below it, adds at x.

    Its size is x ** (b - 1), times 2 / |zero * (1 - zero)|, which does not depend on x.
    The imaginary part t sets how fast it swings as log(x) grows.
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
#    30000              0.000045              0.000038
#
# So asking where the zeros are is asking how large the waves are. A zero on the line
# makes a wave that shrinks like x ** (-1/2). A zero to its right, b > 1/2, makes one that
# dies out more slowly, and for large x it stands far above any single wave from the line.
# (Whether many of them together could hide it is the question of part 5.)


# ---------------------------------------------------------------------------------------
# 3. The sum the proof uses
#
# Why does a prime count log(p) * (1/n - 1/x)? The deep part of the proof ends in a sum with
# exactly these weights. They are also gentle: n enters with weight 0 when x reaches it and
# then gains slowly, so the sum never jumps. And they divide each wave by zero * (1 - zero),
# as in wave above, so that the many zeros high up matter little.
#
# The proof does not bound prime_sum. It filters the primes twice, because the filtered
# sum is the one its method can reach. (Its deep part also sets 18480 = 16*3*5*7*11 and 9239.)
#
#   * keep only n = 1, 18481, 36961, ..., the numbers that leave remainder 1 modulo 18480;
#   * pick a prime d, and drop n if it leaves the same remainder modulo d as the square of
#     a number that d does not divide. That is about half of them. Count the others twice,
#     but a multiple of d once.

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
    """The number at which filtered_sum(x) - log(x)/3840 settles, read off roughly at 10**9."""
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
#   * the first filter adds the zeros of relatives of zeta: the same sum with a repeating
#     pattern of factors, such as 1 - 1/3**s + 1/5**s - 1/7**s + ... (Dirichlet
#     L-functions). Their waves also carry a plus sign;
#   * the second filter adds the zeros of zeta and those relatives with one more factor in
#     each term: 1 if n passes as a square modulo d, 0 if d divides n, and otherwise -1.
#     Their waves carry a MINUS sign.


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
# The smallest n that counts: 258721. Before it, no power of a prime passes both filters, so
# the first sum is exactly 0. The excess is approximate, since level is, and far below the
# bound, which is not meant to be close.


# ---------------------------------------------------------------------------------------
# 5. Why the bound leaves no zero to the right of the line
#
# Suppose zeta had a zero at b + i*t with b > 1/2. Its wave has size x ** (b - 1), which
# in the end is larger than any constant times x ** (-1/2 + eps), if eps < b - 1/2:
#
#         x    size of a wave with b = 3/4, over 3840    bound (eps = 0.01)
#     1e+20                       3e-11                       8e-05
#     1e+40                       3e-16                       1e-14
#     1e+60                       3e-21                       2e-24
#
# But could the other waves cancel this one wherever it is high? They cannot. To see it,
# pick out one wave at a time: multiply by x ** (-s) and add up over all x from 1 on.


def total(f, s):
    """Add up f(x) * x ** (-s) for x from 1 on. (The area below it, in strips x/100 wide.)"""
    return sum(f(x) * x ** (-s) * x / 100 for x in (1.01**k for k in range(70000)))


# Try it on two waves with b = 3/4. The steady one is x ** (b - 1). The swinging one is
# x ** (b - 1) * cos(14 * log(x)), as from a zero at height 14. Let s come down to b:
#
#     s - b    steady wave    swinging wave    size, s + 14i in place of s
#       0.1             10                0                    5
#      0.05             20                0                   10
#     0.025             40                0                   20
#    0.0125             80                0                   40
#
#   Column 1: a steady wave has the total 1 / (s - b), which grows without limit.
#   Column 2: a swinging wave does not grow there, because its ups and downs cancel.
#   Column 3: x ** (-14i) turns like the hand of a clock. In step with the swing it undoes
#   the turning, and the total grows again. (Half as much: a cosine turns both ways at once.)
#
# So a wave makes the total grow without limit only where s comes to its own zero. Now the
# argument, for the zero at b + i*t:
#
#   a. Choose d so that the functions behind the MINUS waves have no zero as far right as
#      ours, neither at its height nor on the real axis. There is always such a d. (That was
#      known before 2026, and it is why the box is stated for every allowed d.) Now every
#      wave that matters has a plus sign.
#
#   b. Let gap(x) = bound(x) - excess(x), with eps < b - 1/2. The box says that gap is never
#      negative once x is large. (Smaller x change the totals by a finite amount only.)
#
#   c. Let s come to b + i*t from the right. Our wave is in gap, so the size of total(gap, s) grows without
#      limit, as in column 3.
#
#   d. Now leave out the turning: let s be real. For large x the pushes of gap all point the
#      same way, so their total is at least as large as with turning. That is the next claim.
#      So as s comes down, the total first grows without limit at some real r that is at
#      least b. There it goes UP, since only finitely much of it can be negative.


@claim
def turning_only_cancels(push: Fn[Nat, Complex], n: Nat) -> (
    abs(sum(push[k] for k in Fin[n])) <= sum(abs(push[k]) for k in Fin[n])
):
    """n pushes in different directions take you no further than n pushes in one direction.

    push[0], push[1], ... are any complex numbers. Fin[n] is Python's range(n).
    """


#   e. What makes it grow at the real number r? Not a swinging wave, by column 2, nor all the
#      infinitely many together: this last point is taken from the proof, the table does not
#      show it. It takes a steady wave, from a zero at r itself, of zeta or of a relative. By
#      (a) it has a plus sign in excess, so a minus sign in gap, and the total goes DOWN.
#
# Up by (d), down by (e): it cannot be both, so there was no such zero. This is why a bound
# from one side is enough: gap only had to be never negative.
#
# (Left out: bound also changes the total near r by a finite amount only. And r is below 1,
# since zeta and its relatives have no zeros from 1 on, a fact from 1896 that is in Lean's
# library; so r * (1 - r) in a wave is positive.)


# ---------------------------------------------------------------------------------------
# 6. Both sides
#
# So far: no zero of zeta has real part above 1/2. Zeta has a symmetry, known since 1859:
# if b + i*t is a zero with 0 < b < 1, so is (1 - b) + i*t, its mirror image in the line. A
# zero left of the line would have its mirror image right of it.


@claim
def only_the_line_is_left(b: Real, zero: b <= 1 / 2, mirror_image: 1 - b <= 1 / 2) -> b == 1 / 2:
    """If neither a zero nor its mirror image is right of the line, both are on it."""


# That is riemann_hypothesis of part 1.


# ---------------------------------------------------------------------------------------
# 7. Who checked what
#
#   * The box and riemann_hypothesis are taken from the proof, which is not repeated here
#     (github.com/leanprover-community/riemann-hypothesis). In primes_and_zeros.lean, next
#     to this file, Lean confirms that the proof gives both, and that the box is enough for
#     riemann_hypothesis, which is the step of parts 5 and 6.
#   * The Python functions compute approximations: zeta adds 1000 terms, level is read at
#     10**9. The statements and Lean are about the exact functions. That Lean's definitions
#     say the same as the Python ones, but exactly, was checked by eye.
#   * The two short claims of parts 5 and 6 are tried on numbers when you run  lanky check,
#     and proved if Lean and Mathlib are installed.
#   * The comments a. to e. were written for people, and no program has checked them. The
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

    print(f"The smallest n that counts: {next(n for n in range(1, 10**6, STEP) if weight(n, D))}")

    print("\n       x    size of a wave with b = 3/4, over 3840    bound (eps = 0.01)")
    b, zero = 3 / 4, 3 / 4 + 1j * HEIGHTS[0]
    for x in (1e20, 1e40, 1e60):
        size = 2 * x ** (b - 1) / abs(zero * (1 - zero)) / 3840
        print(f"{x:8.0e}{size:28.0e}{bound(x, 0.01):28.0e}")

    print("\n    s - b    steady wave    swinging wave    size, s + 14i in place of s")
    for h in (0.1, 0.05, 0.025, 0.0125):
        steady = total(lambda x: x ** (b - 1), b + h)
        alone = total(lambda x: x ** (b - 1) * cos(14 * log(x)), b + h)
        in_step = abs(total(lambda x: x ** (b - 1) * cos(14 * log(x)), b + h + 14j))
        print(f"{h:9}{steady:15.0f}{alone:17.0f}{in_step:21.0f}")
