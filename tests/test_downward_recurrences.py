"""Where a downward recurrence may start, what rounding adds to it, and scaling by powers of two.

The recurrence is the one of the spherical Bessel functions, scaled so that every function is
1 at 0: ``f[n - 1] = f[n] - z**2 / ((2 * n + 1) * (2 * n + 3)) * f[n + 1]``. Its other solution
grows with n. All numbers are fractions, so nothing here is rounded, except where a test
runs a loop in floats and reads each result as the exact number it holds.
"""

from __future__ import annotations

import math
from fractions import Fraction

import pytest

from lanky import ConditionNotMet, claim
from lanky.known import (
    downward_recurrence_divisor,
    downward_recurrence_rounding,
    downward_recurrence_start,
    downward_recurrence_tail,
    power_of_two_keeps_digits,
    power_of_two_moves_range,
    rescaled_recurrence,
)
from lanky.prelude import Int, Nat, Real

LAST, TOL = 6, Fraction(1, 10**12)


def b(n: int, z2: Fraction) -> Fraction:
    return z2 / ((2 * n + 1) * (2 * n + 3))


def down(n: int, z2: Fraction, here: Fraction, above: Fraction) -> list[Fraction]:
    """The solution with the values ``here`` and ``above`` at n and n + 1."""
    values = [above, here]
    for k in range(n, 0, -1):
        values.append(values[-1] - b(k, z2) * values[-2])
    return values[::-1]


def up(z2: Fraction, size: int) -> list[Fraction]:
    """The solution from 0 at 0 and 1 at 1, times b[1] * ... * b[n - 1]."""
    values = [Fraction(0), Fraction(1)]
    for n in range(1, size - 1):
        values.append(values[n] - (b(n - 1, z2) if n > 1 else 0) * values[n - 1])
    return values


def wanted(z2: Fraction, size: int) -> list[Fraction]:
    """The solution that stays bounded, to 40 more terms than any start here."""
    return down(80, z2, Fraction(1), Fraction(1))[:size]


def family(N: int, z2: Fraction, f: list[Fraction]):
    """The arguments of downward_recurrence_start for a loop from N and the solution f."""
    ones = [Fraction(1)] * (N + 2)
    steps = [b(n, z2) for n in range(N + 2)]
    V = [Fraction(0), Fraction(1)]
    for n in range(N):
        V.append(V[n + 1] + (steps[n] * V[n]))
    T = [Fraction(0)] * (N + 1) + [Fraction(1)]
    for n in range(N, -1, -1):
        T[n] = steps[n] * T[n + 1]
    return dict(
        N=N, last=LAST, tol=TOL, a=ones, b=steps, f=f, t=down(N, z2, Fraction(1), Fraction(0)),
        A=ones, B=steps, V=V, T=T,
    )


def first_start(z2: Fraction) -> int:
    for N in range(LAST, 60):
        given = family(N, z2, wanted(z2, N + 2))
        if all(given["V"][n] * given["T"][n] <= TOL * abs(given["t"][0]) for n in range(LAST + 1)):
            return N
    raise AssertionError("no start")


def worst(given: dict) -> Fraction:
    f, t = given["f"], given["t"]
    return max(abs(f[n] - t[n] * f[0] / t[0]) for n in range(LAST + 1))


@pytest.mark.parametrize("z2", [Fraction(0), Fraction(1, 7), Fraction(4), Fraction(30)])
@pytest.mark.parametrize("N", [1, 2, 9])
def test_the_tail_is_what_the_loop_leaves_out(z2: Fraction, N: int) -> None:
    f = wanted(z2, N + 2)
    steps = [b(n, z2) for n in range(N + 2)]
    tail = [Fraction(0)] * (N + 1) + [f[N + 1]]
    for n in range(N, -1, -1):
        tail[n] = steps[n] * tail[n + 1]
    v = [Fraction(0), Fraction(1)]
    for n in range(N):
        v.append(v[n + 1] - steps[n] * v[n])
    given = dict(N=N, a=[1] * (N + 2), b=steps, f=f, t=down(N, z2, Fraction(1), Fraction(0)))
    assert downward_recurrence_tail(**given, v=v, tail=tail)
    if z2:
        tail[1] *= 2
        with pytest.raises(ConditionNotMet):
            downward_recurrence_tail(**given, v=v, tail=tail)


@pytest.mark.parametrize("z2", [Fraction(1, 7), Fraction(4), Fraction(30)])
def test_a_start_that_meets_the_conditions_is_good_and_a_lower_one_is_refused(z2) -> None:
    N = first_start(z2)
    good = family(N, z2, wanted(z2, N + 2))
    assert downward_recurrence_start(**good)
    assert worst(good) <= TOL
    for lower in (1, 3):
        low = family(N - lower, z2, wanted(z2, N - lower + 2))
        with pytest.raises(ConditionNotMet, match="V"):
            downward_recurrence_start(**low)
    # and far below it the values are wrong, not only unproved
    assert worst(family(N - 3, z2, wanted(z2, N))) > TOL


def test_the_solution_that_grows_is_not_the_one_a_downward_loop_finds() -> None:
    z2 = Fraction(4)
    N = first_start(z2)
    # from f[0] = 1 and f[1] = 1/2 upward: a solution with a part that grows
    f = [Fraction(1), Fraction(1, 2)]
    for n in range(1, N + 1):
        f.append((f[n] - f[n - 1]) / b(n, z2))
    given = family(N, z2, f)
    assert worst(given) > 1
    with pytest.raises(ConditionNotMet, match="T"):
        downward_recurrence_start(**given)


def test_a_bound_on_the_coefficients_that_fails_is_refused() -> None:
    z2 = Fraction(4)
    N = first_start(z2)
    given = family(N, z2, wanted(z2, N + 2))
    given["B"] = [value / 2 for value in given["B"]]
    with pytest.raises(ConditionNotMet, match="B"):
        downward_recurrence_start(**given)


def test_a_recurrence_whose_tail_does_not_shrink_has_no_start() -> None:
    """The Chebyshev recurrence at x = 1/2: both solutions stay of one size."""
    N = 12
    f = [Fraction(1), Fraction(1, 2)]
    for n in range(1, N + 1):
        f.append(f[n] - f[n - 1])
    ones = [Fraction(1)] * (N + 2)
    V = [Fraction(0), Fraction(1)]
    for n in range(N):
        V.append(V[n + 1] + V[n])
    t = [Fraction(0), Fraction(1)]
    for _ in range(N):
        t.append(t[-1] - t[-2])
    with pytest.raises(ConditionNotMet):
        downward_recurrence_start(
            N=N, last=LAST, tol=TOL, a=ones, b=ones, f=f, t=t[::-1], A=ones, B=ones, V=V, T=ones
        )


# {{{ rounding


def rounded_loop(a: list[float], b: list[float], g: list[float], here: float, above: float):
    """The arguments of downward_recurrence_rounding for a loop run in floats."""
    N = len(g)
    computed = [0.0] * N + [here, above]
    for n in range(N - 1, -1, -1):
        computed[n] = g[n] + (a[n + 1] * computed[n + 1] - b[n + 1] * computed[n + 2])
    A, B, G, c = ([Fraction(value) for value in row] for row in (a, b, g, computed))
    y = [Fraction(0)] * N + c[N:]
    for n in range(N - 1, -1, -1):
        y[n] = G[n] + A[n + 1] * y[n + 1] - B[n + 1] * y[n + 2]
    size = [abs(G[n]) + abs(A[n + 1] * c[n + 1]) + abs(B[n + 1] * c[n + 2]) for n in range(N)]
    v = [Fraction(0), Fraction(1)]
    for n in range(N):
        v.append(A[n + 1] * v[n + 1] - B[n] * v[n])
    eps = (1 + Fraction(1, 2**53)) ** 3 - 1
    return dict(N=N, eps=eps, a=A, b=B, g=G, y=y, c=c, size=size, v=v)


def moved(given: dict) -> tuple[Fraction, Fraction]:
    """How far y[0] moved, and the bound on it."""
    bound = given["eps"] * sum(
        abs(given["v"][n + 1]) * given["size"][n] for n in range(given["N"])
    )
    return abs(given["c"][0] - given["y"][0]), bound


def miller(x: float, N: int) -> dict:
    """The spherical Bessel recurrence, downward from 1 and 0."""
    return rounded_loop(
        [(2 * n + 1) / x for n in range(N + 1)], [1.0] * (N + 1), [0.0] * N, 1.0, 0.0
    )


def clenshaw(x: float, N: int) -> dict:
    """The sum of T_n(x) / (n + 1) over the Chebyshev polynomials T_n. The last step has x
    for 2 * x."""
    return rounded_loop(
        [0.0, x] + [2 * x] * (N - 1), [1.0] * (N + 1), [1 / (n + 1) for n in range(N)], 0.0, 0.0
    )


def upward(x: float, N: int) -> dict:
    """The spherical Bessel recurrence, upward to the order N + 1: the same loop, with the
    index counted from the top. It starts at the floats next to j_1 and j_0."""
    zeroth = math.sin(x) / x
    return rounded_loop(
        [0.0] + [(2 * (N - n) + 1) / x for n in range(N)],
        [1.0] * (N + 1), [0.0] * N, (zeroth - math.cos(x)) / x, zeroth,
    )


@pytest.mark.parametrize("loop", [miller, clenshaw, upward])
@pytest.mark.parametrize("x", [0.3, 0.77, 6.1])
@pytest.mark.parametrize("N", [1, 2, 20])
def test_rounding_moves_the_result_by_no_more_than_the_sum(loop, x: float, N: int) -> None:
    if loop is clenshaw:
        x /= 10
    given = loop(x, N)
    assert downward_recurrence_rounding(**given)
    actual, bound = moved(given)
    assert actual <= bound


def test_the_sum_tells_a_stable_direction_from_an_unstable_one() -> None:
    """Downward the bound stays near one rounding error of the result. Upward, above the
    order x, it is larger than the result."""
    down, up = miller(0.77, 20), upward(0.77, 20)
    assert moved(down)[1] < Fraction(1, 10**14) * abs(down["y"][0])
    assert moved(up)[1] > abs(up["y"][0])


def test_a_step_that_is_off_by_more_is_refused() -> None:
    given = miller(0.77, 20)
    given["c"][7] *= 1 + Fraction(1, 2**40)
    with pytest.raises(ConditionNotMet, match="eps"):
        downward_recurrence_rounding(**given)


def test_errors_do_not_just_add_up() -> None:
    """An error made early is multiplied on its way down: here by a, for N = 2."""

    @claim
    def errors_add(a: Real, first: Real, second: Real) -> (
        abs(second + a * first) <= abs(second) + abs(first)
    ):
        """Wrong on purpose: the growth factor v is left out."""

    assert not errors_add.report(n=60, seed=1).ok
    # and in the upward loop the errors are far more than their sum
    up = upward(0.77, 20)
    assert moved(up)[0] > up["eps"] * sum(up["size"])


# }}}


# {{{ the divisor


def divisor(N: int, z2: Fraction, largest: Fraction) -> dict:
    """The arguments of downward_recurrence_divisor, for all z**2 up to ``largest``."""
    ones = [Fraction(1)] * (N + 2)
    return dict(
        N=N, a=ones, b=[b(n, z2) for n in range(N + 2)], t=down(N, z2, Fraction(1), Fraction(0)),
        A=ones, B=[b(n, largest) for n in range(N + 2)],
        low=down(N, largest, Fraction(1), Fraction(0)),
    )


@pytest.mark.parametrize("z2", [Fraction(0), Fraction(1, 7), Fraction(4), Fraction(-4)])
@pytest.mark.parametrize("N", [0, 1, 12])
def test_one_run_bounds_the_divisor_for_a_range_of_points(z2: Fraction, N: int) -> None:
    given = divisor(N, z2, Fraction(4))
    assert downward_recurrence_divisor(**given)
    assert abs(given["t"][0]) >= given["low"][0] > Fraction(2, 5)


def test_a_range_with_a_zero_in_it_has_no_bound() -> None:
    """z = 5 is past the first zero of j_0, at pi, so the divisor vanishes on the way."""
    with pytest.raises(ConditionNotMet, match="low"):
        downward_recurrence_divisor(**divisor(12, Fraction(4), Fraction(25)))


def test_a_coefficient_outside_its_bound_is_refused() -> None:
    with pytest.raises(ConditionNotMet, match="B"):
        downward_recurrence_divisor(**divisor(12, Fraction(5), Fraction(4)))


def test_without_dominance_the_divisor_can_be_zero() -> None:
    @claim
    def never_zero(a1: Real, a2: Real, b1: Real, large: (abs(a1) >= 1) & (abs(a2) >= 1)) -> (
        a1 * a2 - b1 != 0
    ):
        """Wrong on purpose, for N = 2: the condition says nothing about b."""

    assert not never_zero.report(n=2000, seed=1).ok


# }}}


def test_a_recurrence_kept_at_powers_of_two() -> None:
    z2, N = Fraction(30), 12
    t = down(N, z2, Fraction(1), Fraction(0))
    w = [Fraction(2) ** (3 * n - 7) for n in range(N + 2)]
    a = [Fraction(1)] * (N + 2)
    steps = [b(n, z2) for n in range(N + 2)]
    c = [Fraction(0)] + [a[n] * w[n - 1] / w[n] for n in range(1, N + 1)]
    d = [Fraction(0)] + [steps[n] * w[n - 1] / w[n + 1] for n in range(1, N + 1)]
    kept = [w[n] * t[n] for n in range(N + 2)]
    given = dict(N=N, a=a, b=steps, t=t, w=w, c=c, d=d)
    assert rescaled_recurrence(**given, kept=kept)
    c[4] *= 2  # one coefficient scaled the wrong way
    with pytest.raises(ConditionNotMet):
        rescaled_recurrence(**given, kept=kept)


def test_scaling_down_keeps_the_digits_and_moves_the_range() -> None:
    assert power_of_two_keeps_digits(-5, 3, 7)
    assert power_of_two_moves_range(Fraction(-40), 2, 3, 3)
    with pytest.raises(ConditionNotMet):
        power_of_two_moves_range(Fraction(3), 2, 3, 3)


def test_scaling_down_without_room_is_refuted() -> None:
    """A digit falls off the end: 3 units, halved, are not a whole number of units."""

    @claim
    def no_room_needed(m: Int, e: Nat, k: Nat) -> (m * 2**e) // 2**k * 2**k == m * 2**e:
        """Wrong on purpose: k may be larger than e."""

    @claim
    def range_stays(x: Real, high: Nat, k: Nat, within: abs(x) < 2**high) -> (
        abs(x * 2**k) < 2**high
    ):
        """Wrong on purpose: scaling up may leave the range at the top."""

    for wrong in (no_room_needed, range_stays):
        report = wrong.report(n=200, seed=1)
        assert not report.ok
        assert report.counterexample is not None


def test_the_sign_of_the_tail_matters() -> None:
    """For N = 1 and n = 1 the loop has t[0] = a and t[1] = 1, and the tail is b * f[2]."""

    @claim
    def other_sign(a: Real, b: Real, here: Real, above: Real) -> (
        a * here - (a * here - b * above) == -(b * above)
    ):
        """Wrong on purpose."""

    assert not other_sign.report(n=60, seed=1).ok
