"""Voltage and current a quarter turn apart: what the power does.

``python examples/alternating_current.py`` prints a few values.
``lanky check examples/alternating_current.py`` checks the three claims. The last one is wrong,
and the check says where.
"""

from __future__ import annotations

from lanky import Real, claim, cos, pi, sin


def power(t):
    """Voltage cos(t) times current sin(t)."""
    return cos(t) * sin(t)


@claim
def repeats_every_half_turn(t: Real) -> power(t + pi) == power(t):
    """Two pulses of power for each turn."""


@claim
def at_most_one_half(t: Real) -> power(t) <= 1 / 2:
    """The power never passes one half."""
    assert (cos(t) - sin(t)) ** 2 >= 0
    assert cos(t) ** 2 + sin(t) ** 2 == 1
    assert power(t) <= 1 / 2


@claim
def below_the_parabola(t: Real) -> cos(t) <= 1 - t**2 / 2:
    """Wrong on purpose: near 0 the cosine looks like this parabola, but it is above it."""


if __name__ == "__main__":
    for t in (0, pi / 4, pi / 4 + pi):
        print(f"t = {t:.4f}   power = {power(t):.4f}")
