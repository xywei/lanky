"""A fast exp for small x, and how far off it can be."""

from __future__ import annotations

from lanky import Real, claim, exp


def fast_exp(x):
    return 1 + x + x**2 / 2


@claim
def fast_exp_is_close(x: Real, small: 0 <= x <= 1 / 8) -> abs(exp(x) - fast_exp(x)) <= 0.0004:
    """From 0 to 1/8, three terms are within 0.0004 of e^x."""
