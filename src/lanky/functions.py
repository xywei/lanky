"""The functions of the library, each defined by its body.

To add one, write it here: a ``def``, a docstring, and a body made of arithmetic, ``exp``,
``log``, ``sqrt``, ``real``, ``imag`` and the functions above it. Then ``from lanky import``
finds it, a claim can use it, and the tester computes it to a known error. Nothing else has
to change. Lean must know a function of the same name; where the names differ, write
``@definition(lean="Real.arctan")``.
"""

from __future__ import annotations

from lanky.definitions import definition
from lanky.prelude import Real
from lanky.terms import exp, imag, log, real


@definition
def sin(x: Real) -> Real:
    """The sine of an angle x in radians: the height of the point at angle x on the unit circle."""
    return imag(exp(1j * x))


@definition
def cos(x: Real) -> Real:
    """The cosine of an angle x in radians: how far right that point is."""
    return real(exp(1j * x))


@definition
def pi() -> Real:
    """Half a turn in radians: twice the angle of the number 1j."""
    return 2 * imag(log(1j))


@definition(proof="exact Real.tan_eq_sin_div_cos x")
def tan(x: Real) -> Real:
    """The tangent of an angle x in radians: the slope of the line at that angle."""
    return sin(x) / cos(x)
