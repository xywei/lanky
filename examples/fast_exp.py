"""A fast exp for small x, and how far off it can be."""

from __future__ import annotations

from lanky import Real, claim, exp


def fast_exp(x):
    return 1 + x + x**2 / 2


@claim
def fast_exp_is_close(x: Real, given: 0 <= x <= 1 / 8) -> abs(exp(x) - fast_exp(x)) <= 0.0004:
    """From 0 to 1/8, three terms are within 0.0004 of e^x."""


if __name__ == "__main__":
    errors = [abs(exp(k / 32) - fast_exp(k / 32)) for k in range(5)]
    print(f"largest error at 0, 1/32, ..., 1/8: {max(errors):.6f}")
