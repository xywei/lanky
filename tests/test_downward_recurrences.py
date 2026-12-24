"""Where a downward recurrence may start, and scaling by powers of two, on exact numbers.

The recurrence is the one of the spherical Bessel functions, scaled so that every function is
1 at 0: ``f[n - 1] = f[n] - z**2 / ((2 * n + 1) * (2 * n + 3)) * f[n + 1]``. Its other solution
grows with n. All numbers are fractions, so nothing here is rounded.
"""

from __future__ import annotations

from fractions import Fraction

import pytest

from lanky import ConditionNotMet, claim
from lanky.known import (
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
