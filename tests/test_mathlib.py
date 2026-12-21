"""Mathlib mode: the printer's Mathlib dialect, the project, and the oracle in it.

The printer is tested against golden source, as in ``test_lean.py``, and needs
no Lean. So do the project files, the switch that turns the mode on, and the
terms, draws and notes that come with ``Real``, ``Complex`` and ``exp``, ``log``
and ``sqrt``. The oracle in Mathlib mode is tested against a real Lean with a
real Mathlib, and those tests skip unless ``LANKY_LEAN_MATHLIB`` names a project
(``python -m lanky.mathlib DIR`` makes one). The CI job that fetches Mathlib
sets ``LANKY_LEAN_MATHLIB_TEST_REQUIRED=1``, under which they fail instead.
"""

from __future__ import annotations

import cmath
import json
import math
import os
import random
import subprocess
import sys
from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path
from typing import NoReturn

import pymbolic.primitives as prim
import pytest

from conftest import claims
from lanky import claim, conj, exp, imag, log, real, sqrt
from lanky import mathlib as mathlib_mode
from lanky.check import goal_guard_fact, hypotheses_fact
from lanky.intervals import ComplexValue, exp_value
from lanky.lean import (
    UnsupportedTerm,
    domain_guards,
    elementary_arguments,
    lean_identifier,
    lean_type,
    print_lean,
    statement_of,
)
from lanky.ledger import Fact, Status
from lanky.oracles.lean import (
    BASE_TACTICS,
    MATHLIB_TACTICS,
    LeanOracle,
    LeanSession,
    combination_norm,
    conjunction_scripts,
    family_induction_scripts,
    fiber_scripts,
    part_scripts,
    reduction_scripts,
    sum_scripts,
    tactic_ladder,
)
from lanky.prelude import Bool, Complex, Fin, FinType, Fn, Int, Nat, Real, Refined
from lanky.semantics import (
    DIVISION_BY_ZERO,
    OUTSIDE_THE_DOMAIN,
    TRUE_DIVISION_BY_ZERO,
    notes,
)
from lanky.terms import (
    Abs,
    Elementary,
    Exists,
    Forall,
    Product,
    Sum,
    UndefinedValue,
    Var,
    evaluate,
    exact_reading,
    render,
    structurally_equal,
)
from lanky.testing import check, in_sort, sample_value

ROOT = Path(__file__).resolve().parent.parent

x = Var("x")
y = Var("y")
z = Var("z")
w = Var("w")
n = Var("n")
m = Var("m")
i = Var("i")
j = Var("j")


def mathlib(expr: object, **sorts: object) -> str:
    """``expr`` printed in the Mathlib dialect, its free names bound at ``sorts``."""
    binders = tuple((Var(name), sort) for name, sort in sorts.items())
    text = print_lean(Forall(binders, expr) if binders else expr, mathlib=True)
    # drop the binders, and the guards naturals get, so a test reads the body
    for name, sort in sorts.items():
        text = text.removeprefix(f"∀ {name} : {lean_type(sort, mathlib=True)}, ")
        for guard in domain_guards(Var(name), sort, mathlib=True):
            text = text.removeprefix(f"{guard} → ")
    return text


# {{{ the claims used below

# A theorem under a public name is also collected as a property test (see
# lanky.pytest_plugin). The ones under a private name are not: a false one, and
# two it cannot draw. The exponential identities and the division undone were
# private while the tester read the reals in floating point and refuted them by
# rounding (#33); drawn exactly, they are tested like the rest.


@claim
def gauss(n: Nat) -> 2 * sum(i for i in Fin[n + 1]) == n * (n + 1):
    """Twice the sum of ``0 .. n`` is ``n * (n + 1)``."""


@claim
def squares(n: Nat) -> 6 * sum(i**2 for i in Fin[n + 1]) == n * (n + 1) * (2 * n + 1):
    """The sum of the first squares."""


@claim
def exp_add(x: Real, y: Real) -> exp(x + y) == exp(x) * exp(y):
    """The exponential turns sums into products."""


@claim
def exp_positive(x: Real) -> exp(x) > 0:
    """The exponential is positive."""


@claim
def complex_exp_add(z: Complex, w: Complex) -> exp(z + w) == exp(z) * exp(w):
    """And so does the complex exponential."""


@claim
def binomial(x: Real.exact, y: Real.exact) -> (x + y) ** 2 == x**2 + 2 * x * y + y**2:
    """A ring identity over the reals."""


@claim
def divided_back(x: Real, y: Real, hy: y != 0) -> x / y * y == x:
    """True division, undone, away from zero."""


@claim
def by_the_conjugate(z: Complex, w: Complex, away: z != 0) -> (
    -w * conj(z) * (1 / real(z * conj(z))) == -w / z
):
    """A complex division multiplied out by the conjugate: one real division."""


@claim
def modulus_squared(z: Complex) -> real(z * conj(z)) == real(z) ** 2 + imag(z) ** 2:
    """``z`` times its conjugate is the sum of the squares of its parts."""


@claim
def _conjugate_misread(z: Complex, w: Complex, away: z != 0) -> (
    w * conj(z) * (1 / real(z * conj(z))) == -w / z
):
    """Off by a sign, so nothing proves it."""


@claim
def _not_a_theorem(x: Real, y: Real) -> x * y <= x**3 + y**2:
    """False at x = -1, y = 1/2, so nothing proves it."""


@claim
def _sqrt_of_negative(x: Real & (x < 0)) -> sqrt(x) == 0:
    """True of Mathlib's total square root, and never evaluable in Python."""


@claim
def _contradictory(x: Real, h1: x > 1, h2: x < 0) -> x == 2:
    """Vacuous: no real is above one and below zero."""


@claim
def commutes(a: Nat, b: Nat) -> a + b == b + a:
    """Core Lean's kind of claim, which Mathlib mode must still prove."""


@claim
def scan_monotone(
    n: Nat,
    cnt: Fn[Fin[n], Nat],
    off: Fn[Fin[n + 1], Nat],
    h0: off(0) == 0,
    hs: all(off(r + 1) == off(r) + cnt(r) for r in Fin[n]),
) -> all(off(a) <= off(b) for a in Fin[n + 1] for b in Fin[n + 1] if a <= b):
    """The scan from the README, which the core induction proves."""


@claim
def exp_log_off_the_cut(x: Real) -> exp(log(x + 1j)) == x + 1j:
    """The principal logarithm undone, where the imaginary part keeps it off the cut."""


@claim
def root_squared(x: Real, y: Real, hy: y != 0) -> sqrt(x + y * 1j) ** 2 == x + y * 1j:
    """The principal square root squared, where a hypothesis keeps it off the cut."""


@claim
def exp_log_above_the_axis(x: Real, y: Real, hy: y > 0) -> exp(log(x + y * 1j)) == x + y * 1j:
    """The logarithm undone, where only a hypothesis shows its argument is not zero."""


@claim
def exp_log_of_a_positive(x: Real) -> exp(log(x * x + 1 + 0j)) == x * x + 1 + 0j:
    """The logarithm undone on the positive real axis, which is off the cut."""


@claim
def every_order(
    D: Fn[Nat, Fn[Nat, Real]],
    R: Fn[Nat, Fn[Nat, Real]],
    pde: all(D(a + 2)(b) + D(a)(b + 2) == 0 for a in Nat for b in Nat),
    stored: all(R(a)(b) == D(a)(b) for a in Nat for b in Nat if a < 2),
    recurrence: all(R(a + 2)(b) == -R(a)(b + 2) for a in Nat for b in Nat),
) -> all(R(a)(b) == D(a)(b) for a in Nat for b in Nat):
    """A table that follows Laplace's recurrence is a harmonic function's derivatives."""


@claim
def every_order_helmholtz(
    k: Real,
    D: Fn[Nat, Fn[Nat, Real]],
    R: Fn[Nat, Fn[Nat, Real]],
    pde: all(D(a + 2)(b) + D(a)(b + 2) + k**2 * D(a)(b) == 0 for a in Nat for b in Nat),
    stored: all(R(a)(b) == D(a)(b) for a in Nat for b in Nat if a < 2),
    recurrence: all(R(a + 2)(b) == -R(a)(b + 2) - k**2 * R(a)(b) for a in Nat for b in Nat),
) -> all(R(a)(b) == D(a)(b) for a in Nat for b in Nat):
    """The same for Helmholtz's PDE: a multiplier of the step is ``-k**2``."""


@claim
def every_order_from_zero(
    k: Real,
    D: Fn[Nat, Fn[Nat, Real]],
    R: Fn[Nat, Fn[Nat, Real]],
    pde: all(D(a + 2)(b) + D(a)(b + 2) + k**2 * D(a)(b) == 0 for a in Nat for b in Nat),
    stored: all(R(a)(b) == D(a)(b) for a in Nat for b in Nat if a < 2),
    recurrence: all(R(a + 2)(b) == -R(a)(b + 2) - k**2 * R(a)(b) for a in Nat for b in Nat),
) -> all(0 == R(a)(b) - D(a)(b) for a in Nat for b in Nat):
    """Helmholtz's, with a literal left side: the multiplier is ascribed ``ℝ`` all the same."""


@claim
def telescoping(
    f: Fn[Nat, Real],
    start: f(0) == 0,
    step: all(f(n + 1) == f(n) + 1 / ((n + 1) * (n + 2)) for n in Nat),
) -> all(f(n) == n / (n + 1) for n in Nat):
    """A sum of ``1 / ((n + 1)(n + 2))``: the step is closed by ``field_simp``."""


@claim
def every_order_along_b(
    D: Fn[Nat, Fn[Nat, Real]],
    R: Fn[Nat, Fn[Nat, Real]],
    pde: all(D(a + 2)(b) + D(a)(b + 2) == 0 for a in Nat for b in Nat),
    stored: all(R(a)(b) == D(a)(b) for a in Nat for b in Nat if b < 2),
    recurrence: all(R(a)(b + 2) == -R(a + 2)(b) for a in Nat for b in Nat),
) -> all(R(a)(b) == D(a)(b) for a in Nat for b in Nat):
    """Laplace's recurrence solved for ``G_yy``: induced on ``b``, at every ``a``."""


@claim
def on_the_triangle(
    p: Nat,
    D: Fn[Nat, Fn[Nat, Real]],
    R: Fn[Nat, Fn[Nat, Real]],
    pde: all(D(a + 2)(b) + D(a)(b + 2) == 0 for a in Nat for b in Nat),
    stored: all(R(a)(b) == D(a)(b) for a in Nat for b in Nat if a < 2 if a + b <= p),
    recurrence: all(R(a + 2)(b) == -R(a)(b + 2) for a in Nat for b in Nat if a + b + 2 <= p),
) -> all(R(a)(b) == D(a)(b) for a in Nat for b in Nat if a + b <= p):
    """The reconstruction of order ``p``: the recurrence inside the triangle alone (#86)."""


@claim
def counting(
    n: Nat,
    f: Fn[Nat, Fn[Nat, Real]],
    start: all(f(0)(b) == b for b in Nat),
    step: all(f(i + 1)(b) == f(i)(b) + 1 for i in Nat for b in Nat),
) -> all(f(i)(b) == i + b for i in Fin[n] for b in Nat):
    """Induced on a point of ``Fin[n]``, whose bound the hypothesis takes before ``b``."""


@claim
def _lost_sign(
    D: Fn[Nat, Fn[Nat, Real]],
    R: Fn[Nat, Fn[Nat, Real]],
    pde: all(D(a + 2)(b) + D(a)(b + 2) == 0 for a in Nat for b in Nat),
    stored: all(R(a)(b) == D(a)(b) for a in Nat for b in Nat if a < 2),
    recurrence: all(R(a + 2)(b) == R(a)(b + 2) for a in Nat for b in Nat),
) -> all(R(a)(b) == D(a)(b) for a in Nat for b in Nat):
    """False: with its sign lost the recurrence gives ``R(2)(0) == D(0)(2) == -D(2)(0)``."""


@claim
def _shifted_index(
    D: Fn[Nat, Fn[Nat, Real]],
    R: Fn[Nat, Fn[Nat, Real]],
    pde: all(D(a + 2)(b) + D(a)(b + 2) == 0 for a in Nat for b in Nat),
    stored: all(R(a)(b) == D(a)(b) for a in Nat for b in Nat if a < 2),
    recurrence: all(R(a + 2)(b) == -R(a)(b + 1) for a in Nat for b in Nat),
) -> all(R(a)(b) == D(a)(b) for a in Nat for b in Nat):
    """False: the recurrence takes one ``y`` too few."""


@claim
def _doubled(
    D: Fn[Nat, Fn[Nat, Real]],
    R: Fn[Nat, Fn[Nat, Real]],
    pde: all(D(a + 2)(b) + D(a)(b + 2) == 0 for a in Nat for b in Nat),
    stored: all(R(a)(b) == D(a)(b) for a in Nat for b in Nat if a < 2),
    recurrence: all(R(a + 2)(b) == -2 * R(a)(b + 2) for a in Nat for b in Nat),
) -> all(R(a)(b) == D(a)(b) for a in Nat for b in Nat):
    """False: the recurrence's coefficient is twice the PDE's."""


@claim
def _short_of_the_triangle(
    p: Nat,
    D: Fn[Nat, Fn[Nat, Real]],
    R: Fn[Nat, Fn[Nat, Real]],
    pde: all(D(a + 2)(b) + D(a)(b + 2) == 0 for a in Nat for b in Nat),
    stored: all(R(a)(b) == D(a)(b) for a in Nat for b in Nat if a < 2 if a + b <= p),
    recurrence: all(R(a + 2)(b) == -R(a)(b + 2) for a in Nat for b in Nat if a + b + 3 <= p),
) -> all(R(a)(b) == D(a)(b) for a in Nat for b in Nat if a + b <= p):
    """False: the recurrence stops one order short of the triangle's edge."""


@claim
def _short_base(
    D: Fn[Nat, Fn[Nat, Real]],
    R: Fn[Nat, Fn[Nat, Real]],
    pde: all(D(a + 2)(b) + D(a)(b + 2) == 0 for a in Nat for b in Nat),
    stored: all(R(a)(b) == D(a)(b) for a in Nat for b in Nat if a < 1),
    recurrence: all(R(a + 2)(b) == -R(a)(b + 2) for a in Nat for b in Nat),
) -> all(R(a)(b) == D(a)(b) for a in Nat for b in Nat):
    """False: nothing says what ``R(1)(b)`` is."""


@claim
def exchanged(n: Nat, m: Nat, f: Fn[Fin[n], Fin[m], Real]) -> sum(
    sum(f[i, j] for j in Fin[m]) for i in Fin[n]
) == sum(sum(f[i, j] for i in Fin[n]) for j in Fin[m]):
    """Two finite sums exchange."""


@claim
def factorized(
    n: Nat,
    F: Fn[Fin[n], Fin[n], Real],
    G: Fn[Fin[n], Fin[n], Real],
    H: Fn[Fin[n], Fin[n], Real],
    u: Fn[Fin[n], Fin[n], Fin[n], Real],
    a: Fin[n],
    b: Fin[n],
    c: Fin[n],
) -> sum(
    H[c, r] * G[b, q] * F[a, p] * u[p, q, r] for p in Fin[n] for q in Fin[n] for r in Fin[n]
) == sum(
    H[c, r] * sum(G[b, q] * sum(F[a, p] * u[p, q, r] for p in Fin[n]) for q in Fin[n])
    for r in Fin[n]
):
    """Sum factorization: a tensor-product operator applied as three one-axis passes."""


@claim
def scattered(
    nc: Nat,
    nv: Nat,
    d: Nat,
    cell: Fn[Fin[nc], Fin[d], Fin[nv]],
    yl: Fn[Fin[nc], Fin[d], Real],
    y: Fn[Fin[nv], Real],
    scatter: all(
        y[i] == sum(yl[c, k] for c in Fin[nc] for k in Fin[d] if cell[c, k] == i)
        for i in Fin[nv]
    ),
) -> sum(y[i] for i in Fin[nv]) == sum(yl[c, k] for c in Fin[nc] for k in Fin[d]):
    """A scatter-add keeps the total: what the cells add into the nodes is what they hold."""


@claim
def gathered(nc: Nat, nv: Nat, cell: Fn[Fin[nc], Fin[nv]], x: Fn[Fin[nc], Real]) -> sum(
    sum(x[c] for c in Fin[nc] if cell[c] == i) for i in Fin[nv]
) == sum(x[c] for c in Fin[nc]):
    """The same with one value per cell, the fibers written out."""


@claim
def transposed(
    nf: Nat,
    m: Nat,
    nv: Nat,
    node: Fn[Fin[nf], Fin[m], Fin[nv]],
    h: Fn[Fin[nf], Fin[m], Real],
    u: Fn[Fin[nv], Real],
) -> sum(
    sum(h[f, a] for f in Fin[nf] for a in Fin[m] if node[f, a] == i) * u[i]
    for i in Fin[nv]
) == sum(h[f, a] * u[node[f, a]] for f in Fin[nf] for a in Fin[m]):
    """A scatter is the transpose of a gather: what it adds into ``i``, weighted by ``u[i]``."""


@claim
def transposed_weight_first(
    nf: Nat, nv: Nat, node: Fn[Fin[nf], Fin[nv]], h: Fn[Fin[nf], Real], u: Fn[Fin[nv], Real]
) -> sum(u[i] * sum(h[p] for p in Fin[nf] if node[p] == i) for i in Fin[nv]) == sum(
    h[p] * u[node[p]] for p in Fin[nf]
):
    """The same with the weight first on the left and last on the right."""


@claim
def _two_fibers(
    nf: Nat, nv: Nat, node: Fn[Fin[nf], Fin[nv]], h: Fn[Fin[nf], Real]
) -> sum(
    sum(h[p] for p in Fin[nf] if node[p] == i) * sum(h[p] for p in Fin[nf] if node[p] == i)
    for i in Fin[nv]
) == sum(h[p] for p in Fin[nf]):
    """False: the squares of what a scatter adds are not its total."""


@claim
def three_rows(J: Real, u: Fn[Fin[3], Real]) -> all(
    J * (u[j] + u[0]) == J * u[j] + J * u[0] for j in Fin[3]
):
    """A claim over a concrete ``Fin[3]``: three equations, a conjunction."""


@claim
def mixed(
    n: Nat,
    A: Fn[Fin[n], Fin[n], Real],
    B: Fn[Fin[n], Fin[n], Real],
    C: Fn[Fin[n], Fin[n], Real],
    D: Fn[Fin[n], Fin[n], Real],
    p: Fin[n],
    q: Fin[n],
) -> all(
    sum(A[i, j] * B[k, s] * (C[j, p] * D[s, q]) for j in Fin[n] for s in Fin[n])
    == sum(A[i, j] * C[j, p] for j in Fin[n]) * sum(B[k, s] * D[s, q] for s in Fin[n])
    for i in Fin[n]
    for k in Fin[n]
):
    """The Kronecker product's mixed product, entry by entry, with the rows under universals."""


@claim
def _swapped_factors(
    n: Nat,
    F: Fn[Fin[n], Fin[n], Real],
    G: Fn[Fin[n], Fin[n], Real],
    H: Fn[Fin[n], Fin[n], Real],
    u: Fn[Fin[n], Fin[n], Fin[n], Real],
    a: Fin[n],
    b: Fin[n],
    c: Fin[n],
) -> sum(
    H[c, r] * G[b, q] * F[a, p] * u[p, q, r] for p in Fin[n] for q in Fin[n] for r in Fin[n]
) == sum(
    F[c, r] * sum(G[b, q] * sum(H[a, p] * u[p, q, r] for p in Fin[n]) for q in Fin[n])
    for r in Fin[n]
):
    """False: the passes apply the first axis's factor along the third."""


@claim
def series(
    alpha: Complex,
    beta: Complex,
    c: Fn[Nat, Complex],
    away: alpha != 0,
    first: alpha * c(1) == beta,
    ode: all((n + 1) * alpha * c(n + 1) + n * beta * c(n) == 0 for n in Nat if n >= 1),
) -> all(c(n) == -((-beta / alpha) ** n) / n for n in Nat if n >= 1):
    """The series of ``log(alpha + tau * beta)``, from order 1 on: a claim the guard starts at 1."""


@claim
def _series_lost_sign(
    alpha: Complex,
    beta: Complex,
    c: Fn[Nat, Complex],
    away: alpha != 0,
    first: alpha * c(1) == beta,
    ode: all((n + 1) * alpha * c(n + 1) + n * beta * c(n) == 0 for n in Nat if n >= 1),
) -> all(c(n) == (-beta / alpha) ** n / n for n in Nat if n >= 1):
    """False: the closed form with its sign lost is ``-c(n)``."""


#: False in Python, ``log x - πi`` against ``log x + πi``, and true in Lean. A
#: term built here and not an annotation, where ``complex`` would be a variable.
_ACROSS_THE_CUT = Forall(
    ((x, Real),), log(x * complex(-1, -0.0)) == log(x * complex(-1, 0.0)), x > 0
)


# }}}


# {{{ core Lean is what it was


def test_core_lean_still_declines_what_only_mathlib_prints() -> None:
    """Without ``mathlib=True`` every function prints core Lean, as it always has."""
    with pytest.raises(UnsupportedTerm, match="Real needs Mathlib"):
        lean_type(Real)
    with pytest.raises(UnsupportedTerm):
        lean_type(Complex)
    for term in (
        gauss.term,
        exp_add.term,
        Forall(((x, Real),), Abs(x) >= 0),
        Forall(((n, Nat),), n / 2 >= 0),
        Forall(((n, Nat),), n + 0.5 >= 0),
    ):
        with pytest.raises(UnsupportedTerm):
            print_lean(term)
        with pytest.raises(UnsupportedTerm):
            statement_of(term)


def test_the_core_fragment_prints_the_same_in_both_dialects() -> None:
    """Mathlib mode reads more, and what core Lean read it reads the same way.

    The one difference is the ascription on a floor division by a literal,
    which keeps it integer division next to a real (see below); a statement
    without one is printed character for character as core Lean prints it.
    """
    for stated in (commutes, scan_monotone):
        assert print_lean(stated.term, mathlib=True) == print_lean(stated.term)
        core, full = statement_of(stated.term, "t"), statement_of(stated.term, "t", mathlib=True)
        assert (full.binders, full.hypotheses, full.goal) == (
            core.binders,
            core.hypotheses,
            core.goal,
        )
        assert full.mathlib and not core.mathlib


def test_the_dialect_does_not_outlive_the_call() -> None:
    assert print_lean(exp_positive.term, mathlib=True)
    with pytest.raises(UnsupportedTerm):
        print_lean(exp_positive.term)
    with pytest.raises(UnsupportedTerm):
        lean_type(Real)


def test_core_ladder_is_unchanged() -> None:
    assert tactic_ladder(statement_of(commutes.term, "commutes")) == list(BASE_TACTICS)
    assert reduction_scripts(statement_of(commutes.term, "commutes")) == []


# }}}


# {{{ the Mathlib dialect


def test_real_and_complex_are_mathlibs_types() -> None:
    assert lean_type(Real, mathlib=True) == "ℝ"
    assert lean_type(Real.exact, mathlib=True) == "ℝ"
    assert lean_type(Complex, mathlib=True) == "ℂ"
    assert lean_type(Fn[Fin[n], Real], mathlib=True) == "Int → ℝ"
    assert lean_type(Fn[Real, Complex], mathlib=True) == "ℝ → ℂ"
    assert lean_type(Real & (x > 0), mathlib=True) == "ℝ"
    # the index types and naturals are what they were
    assert lean_type(Nat, mathlib=True) == "Int"
    assert lean_type(FinType(n), mathlib=True) == "Int"


def test_a_float_is_the_rational_python_holds() -> None:
    """``0.1`` is not a tenth in Python, and it is not printed as one.

    Every float is ascribed ``ℝ``, the integral ones included: ``2.0 ** n`` is
    float arithmetic in Python, and a bare ``2`` would let Lean read it as
    natural arithmetic, where ``1 - 2 ** n`` truncates.
    """
    assert mathlib(x + 0.5, x=Real) == "x + (1 / 2 : ℝ)"
    assert mathlib(x * -0.5, x=Real) == "x * (-1 / 2 : ℝ)"
    assert mathlib(x + 0.1, x=Real) == "x + (3602879701896397 / 36028797018963968 : ℝ)"
    assert mathlib(1 - 2.0**n >= 0, n=Nat) == "1 - (2 : ℝ) ^ n.toNat ≥ 0"
    # pymbolic's operators refuse a Fraction, so a plugin builds these node by node
    assert mathlib(Product((x, Fraction(1, 3))), x=Real) == "x * (1 / 3 : ℝ)"
    # and an integral one is still the integer it equals
    assert mathlib(Product((n, Fraction(2, 1))), n=Nat) == "n * 2"
    with pytest.raises(UnsupportedTerm, match="not a real number"):
        print_lean(Forall(((x, Real),), x < math.inf), mathlib=True)


def test_a_complex_literal_is_its_parts_around_i() -> None:
    assert mathlib(z * complex(1.5, -2), z=Complex) == "z * (3 / 2 - 2 * Complex.I : ℂ)"
    assert mathlib(z + 1j, z=Complex) == "z + (0 + 1 * Complex.I : ℂ)"


def test_true_division_is_division_in_a_field() -> None:
    """Python's ``/`` never divides integers as integers, and neither does the print."""
    assert mathlib(x / y, x=Real, y=Real) == "(x : ℝ) / y"
    assert mathlib(n / 2 >= 0, n=Nat) == "(n : ℝ) / 2 ≥ 0"
    assert mathlib(z / w, z=Complex, w=Complex) == "(z : ℂ) / w"
    assert mathlib(n / z, n=Nat, z=Complex) == "(n : ℂ) / z"
    assert mathlib((x + 1) / (x - 1), x=Real) == "(x + 1 : ℝ) / (x - 1)"


def test_floor_division_stays_integer_division_next_to_a_real() -> None:
    """``x + n // 2`` must not become ``x + ↑n / 2``, which divides in ``ℝ``.

    Lean casts every leaf of an arithmetic tree to the widest type in it, so
    the floor division is ascribed, which makes it a leaf of type ``ℤ`` that is
    cast whole. ``Int.fdiv`` is an application and a leaf already. A floor
    division of a real is Python's float floor, which Lean does not have.
    """
    assert mathlib(x + n // 2, x=Real, n=Nat) == "x + (n / 2 : ℤ)"
    assert mathlib(x + n % 3, x=Real, n=Nat) == "x + (n % 3 : ℤ)"
    assert mathlib(x + n // m, x=Real, n=Nat, m=Nat) == "x + Int.fdiv n m"
    for term in (x // 2, x % 2, n // x):
        with pytest.raises(UnsupportedTerm, match="floor division or a remainder"):
            print_lean(Forall(((x, Real), (n, Nat)), term >= 0), mathlib=True)


def test_an_absolute_value_is_bars_or_a_norm() -> None:
    assert mathlib(Abs(x) >= 0, x=Real) == "|x| ≥ 0"
    assert mathlib(Abs(n - 3) >= 0, n=Nat) == "|n - 3| ≥ 0"
    # Python's abs of a complex number is its modulus, a real
    assert mathlib(Abs(z) >= 0, z=Complex) == "‖z‖ ≥ 0"
    # bars do not nest unambiguously, so the inner one is bracketed
    assert mathlib(Abs(Abs(x) - 1) >= 0, x=Real) == "|(|x| - 1)| ≥ 0"


def test_the_elementary_functions_are_mathlibs() -> None:
    assert mathlib(exp(x) > 0, x=Real) == "Real.exp x > 0"
    assert mathlib(log(x + 1) <= x, x=Real) == "Real.log (x + 1) ≤ x"
    assert mathlib(sqrt(x**2) == Abs(x), x=Real) == "Real.sqrt (x ^ 2) = |x|"
    assert mathlib(exp(z) != 0, z=Complex) == "Complex.exp z ≠ 0"
    # an integer argument is cast where the function is applied, as math.exp(n) casts
    assert mathlib(exp(n) >= 1, n=Nat) == "Real.exp n ≥ 1"
    # and the complex logarithm and square root are Mathlib's principal branches (#59)
    assert mathlib(sqrt(z) == z, z=Complex) == "Complex.sqrt z = z"
    assert mathlib(log(z) == log(z), z=Complex) == "Complex.log z = Complex.log z"
    assert mathlib(Abs(log(z + 2)) < 1, z=Complex) == "‖Complex.log (z + 2)‖ < 1"
    with pytest.raises(UnsupportedTerm, match="needs Real.exp"):
        print_lean(exp_positive.term)
    # a node built by hand with a function lanky has no Mathlib name for
    with pytest.raises(UnsupportedTerm, match="does not print"):
        print_lean(Forall(((x, Real),), Elementary("sin", x) <= 1), mathlib=True)


def test_the_parts_of_a_complex_number_are_mathlibs() -> None:
    assert mathlib(real(z * conj(z)) >= 0, z=Complex) == (
        "Complex.re (z * (starRingEnd ℂ) z) ≥ 0"
    )
    assert mathlib(imag(z) == -imag(conj(z)), z=Complex) == (
        "Complex.im z = (-1) * Complex.im ((starRingEnd ℂ) z)"
    )
    # of a real or a natural they are what Python's .real, .imag and
    # .conjugate() are, with no cast in the way of a tactic
    assert mathlib(real(x) == x, x=Real) == "x = x"
    assert mathlib(imag(x) == 0, x=Real) == "(0 : ℝ) = 0"
    assert mathlib(conj(n) == n, n=Nat) == "n = n"
    with pytest.raises(UnsupportedTerm, match="Mathlib"):
        print_lean(modulus_squared.term)
    # of a truth value or a family Python has no part, so neither is printed
    # as 0 or as itself, which Lean would prove (Codex)
    b, f = Var("b"), Var("f")
    with pytest.raises(UnsupportedTerm, match="takes a part of b, which is not a number"):
        mathlib(imag(b) == 0, b=Bool)
    with pytest.raises(UnsupportedTerm, match="takes a part of b, which is not a number"):
        mathlib(real(b) == b, b=Bool)
    with pytest.raises(UnsupportedTerm, match="takes a part of f, which is not a number"):
        mathlib(imag(f) == 0, f=Fn[Nat, Real])


def test_the_parts_are_pythons_at_numbers_and_nodes_of_terms() -> None:
    assert (real(1 + 2j), imag(1 + 2j), conj(1 + 2j)) == (1.0, 2.0, 1 - 2j)
    assert (real(2.5), imag(3), conj(Fraction(1, 2))) == (2.5, 0, Fraction(1, 2))
    assert render(real(z) + imag(z) + conj(z)) == "real(z) + imag(z) + conj(z)"
    assert structurally_equal(conj(z), Elementary("conj", z))
    assert evaluate(real(z * conj(z)), {"z": 3 + 4j}) == 25.0
    # the exact reading takes a drawn complex number apart exactly
    drawn = ComplexValue(Fraction(1, 3), Fraction(-2))
    with exact_reading():
        assert evaluate(conj(z), {"z": drawn}) == ComplexValue(Fraction(1, 3), Fraction(2))
        assert evaluate(imag(z), {"z": drawn}) == Fraction(-2)
        assert evaluate(real(z * conj(z)), {"z": drawn}) == Fraction(37, 9)


def test_an_identity_of_parts_gets_the_scripts_that_take_them_apart() -> None:
    statement = statement_of(by_the_conjugate.term, "t", mathlib=True)
    scripts = part_scripts(statement)
    # the hypothesis z != 0 says the cast of normSq z is not zero, for field_simp
    assert scripts[0].splitlines()[0] == (
        "try have hz0 : ((Complex.normSq (z) : ℝ) : ℂ) ≠ 0 := by exact_mod_cast "
        "(Complex.normSq_pos.mpr (by assumption)).ne'"
    )
    assert scripts[1] == (
        "simp only [Complex.mul_conj, Complex.ofReal_re, Complex.normSq_apply]\nring"
    )
    # a hypothesis whose side Mathlib alone prints is said of normSq too
    conjugated = Forall(((z, Complex),), real(z * conj(z)) > 0, conj(z) != 0)
    first = part_scripts(statement_of(conjugated, "c", mathlib=True))[0]
    assert first.splitlines()[0].startswith(
        "try have hz0 : ((Complex.normSq ((starRingEnd ℂ) z) : ℝ) : ℂ) ≠ 0"
    )
    ladder = tactic_ladder(statement)
    assert all(script in ladder for script in scripts)
    # before Mathlib's whole-goal tactics, none of which takes a conjugate apart
    assert ladder.index(scripts[0]) < ladder.index("ring")
    plain = statement_of(exp_add.term, "t", mathlib=True)
    assert not any("Complex.mul_conj" in script for script in tactic_ladder(plain))


def test_a_complex_logarithm_carries_the_claim_that_it_is_off_the_cut() -> None:
    """``cmath.log`` picks a side of its cut by the sign of a zero, and Lean cannot (#59).

    At ``x = 1`` the two sides are ``-πi`` and ``πi`` in Python, while both
    print as ``Complex.log (x * (-1 + 0 * Complex.I : ℂ))``, which Lean's
    ``simp`` proves equal. Printed as it stands, the statement was a proof of
    something Python refutes at every positive ``x``, so it is printed with a
    side condition, that the argument is off the cut, which is false there,
    and which the Lean oracle has to prove before the statement counts.
    """
    assert evaluate(log(x * complex(-1.0, -0.0)), {"x": 1.0}) == pytest.approx(-math.pi * 1j)
    assert evaluate(log(x * complex(-1.0, 0.0)), {"x": 1.0}) == pytest.approx(math.pi * 1j)
    statement = statement_of(_ACROSS_THE_CUT, "across", mathlib=True)
    argument = "x * (-1 + 0 * Complex.I : ℂ)"
    assert statement.goal == f"Complex.log ({argument}) = Complex.log ({argument})"
    # the two arguments print alike, and the claim about them is made once
    (condition,) = statement.side_conditions
    assert condition.source("intros\nnorm_num") == (
        "set_option autoImplicit false in\n"
        "theorem Lanky.across_branch_cut_0 (x : ℝ) (h0 : x > 0) : "
        f"0 < Complex.re ({argument}) ∨ Complex.im ({argument}) ≠ 0 := by\n"
        "  intros\n  norm_num\n"
        "\n#print axioms _root_.Lanky.across_branch_cut_0\n"
    )
    # a square root's cut is the negative axis, and zero is on neither side of it
    root = statement_of(Forall(((z, Complex),), sqrt(z + 1j) == sqrt(z + 1j)), "r", mathlib=True)
    (condition,) = root.side_conditions
    assert condition.proposition == (
        "∀ z : ℂ, 0 ≤ Complex.re (z + (0 + 1 * Complex.I : ℂ)) "
        "∨ Complex.im (z + (0 + 1 * Complex.I : ℂ)) ≠ 0"
    )
    # the real logarithm of a real argument is Mathlib's, and claims nothing more
    assert mathlib(log(Abs(z)) <= Abs(z), z=Complex) == "Real.log ‖z‖ ≤ ‖z‖"
    for term in (Forall(((z, Complex),), log(Abs(z)) <= Abs(z)), exp_add.term):
        assert statement_of(term, mathlib=True).side_conditions == ()
    # and core Lean prints neither the numbers nor the functions, so it has nothing to claim
    with pytest.raises(UnsupportedTerm, match="Real needs Mathlib"):
        statement_of(_ACROSS_THE_CUT)
    with pytest.raises(UnsupportedTerm, match="needs Real.log"):
        statement_of(Forall(((n, Nat),), log(n * 1j) == log(n * 1j)))


def test_a_literal_on_the_cut_is_declined_and_one_off_it_needs_no_claim() -> None:
    """A literal argument is looked at where it is printed (#59).

    Only a node built by hand holds one, since ``lanky.log`` of a number is
    Python's value. ``log`` of a negative real or of zero is declined, the
    second because ``cmath.log`` raises where Lean's total logarithm is ``0``;
    ``sqrt`` of zero is ``0`` in both readings, and a literal off the cut is
    a point where the two branches agree, with nothing to claim.
    """
    for function, value in (("log", complex(-1, 0)), ("log", complex(-1, -0.0)), ("log", 0j)):
        with pytest.raises(UnsupportedTerm, match="branch cut"):
            print_lean(Forall(((x, Real),), Elementary(function, value) == x), mathlib=True)
    with pytest.raises(UnsupportedTerm, match="complex square root on its branch cut"):
        print_lean(Forall(((x, Real),), Elementary("sqrt", complex(-4, 0)) == x), mathlib=True)
    for function, value, printed in (
        ("sqrt", 0j, "Complex.sqrt (0 + 0 * Complex.I : ℂ)"),
        ("log", 1j, "Complex.log (0 + 1 * Complex.I : ℂ)"),
        ("log", complex(2, 0), "Complex.log (2 + 0 * Complex.I : ℂ)"),
        ("sqrt", complex(-4, 1), "Complex.sqrt (-4 + 1 * Complex.I : ℂ)"),
    ):
        term = Forall(((z, Complex),), Elementary(function, value) == z)
        statement = statement_of(term, "lit", mathlib=True)
        assert statement.goal == f"{printed} = z"
        assert statement.side_conditions == ()


def test_a_side_condition_assumes_what_python_has_evaluated_by_then() -> None:
    """The claim that an argument is off the cut is made under the guards around it (#59).

    A theorem's hypotheses, a refinement and the ``if`` of a generator around
    the argument hold wherever Python computes it, and a guard that takes a
    logarithm itself has a claim of its own, without its own guard. An
    existential can instead exhibit a point where both the conditions and its
    predicate hold.
    """

    def conditions(term: object) -> list[str]:
        statement = statement_of(term, "c", mathlib=True)
        return [condition.proposition for condition in statement.side_conditions]

    def off(argument: str) -> str:
        return f"0 < Complex.re ({argument}) ∨ Complex.im ({argument}) ≠ 0"

    xy = "x + y * (0 + 1 * Complex.I : ℂ)"
    assert conditions(exp_log_off_the_cut.term) == [
        "∀ x : ℝ, x + (0 + 1 * Complex.I : ℂ) ≠ 0"
    ]
    hypothesis = Forall(((x, Real), (y, Real)), exp(log(x + y * 1j)) == x + y * 1j, y > 0)
    assert conditions(hypothesis) == [f"∀ x : ℝ, ∀ y : ℝ, y > 0 → {xy} ≠ 0"]
    nested = Forall(((x, Real),), Forall(((y, Real),), log(x + y * 1j) == 0, y > 0))
    assert conditions(nested) == [f"∀ x : ℝ, ∀ y : ℝ, y > 0 → {off(xy)}"]
    in_the_guard = Forall(((x, Real),), Forall(((y, Real),), y > 0, Abs(log(x + y * 1j)) < 1))
    assert conditions(in_the_guard) == [f"∀ x : ℝ, ∀ y : ℝ, {off(xy)}"]
    witness = Exists(((x, Real),), log(x + 1j) == 0)
    (condition,) = conditions(witness)
    assert condition.startswith(f"(∀ x : ℝ, {off('x + (0 + 1 * Complex.I : ℂ)')}) ∨ (∃ x : ℝ, ")
    assert "∧ Complex.log" in condition
    summed = Forall(
        ((n, Nat),),
        Sum(((i, Refined(FinType(n), (i > 0,))),), Abs(log(i * 1j)), i % 2 == 0) >= 0,
    )
    assert conditions(summed) == [
        "∀ n : Int, 0 ≤ n → ∀ i : Int, 0 ≤ i → i < n → i > 0 → (i % 2 : ℤ) = 0 → "
        + off("i * (0 + 1 * Complex.I : ℂ)")
    ]
    # one claim per argument, however often it is taken
    twice = Forall(((x, Real),), log(x + 1j) + sqrt(x + 1j) == log(x + 1j))
    assert len(conditions(twice)) == 2
    # a refinement that takes one would have to be claimed before its binder exists
    refined = Forall(((z, Refined(Complex, (Abs(log(z)) < 1,))),), z == z)
    with pytest.raises(UnsupportedTerm, match="domain of z"):
        statement_of(refined, mathlib=True)
    # and a complex logarithm is a complex number, which Python does not order
    with pytest.raises(UnsupportedTerm, match="orders complex numbers"):
        print_lean(Forall(((x, Real),), log(x + 1j) < 1), mathlib=True)


def test_a_complex_logarithm_or_square_root_carries_no_note() -> None:
    """Lean proves one only off the cut and away from zero, where the readings are one (#59)."""
    assert notes(exp_log_off_the_cut.term, mathlib=True) == ()
    assert notes(root_squared.term, mathlib=True) == ()
    assert notes(Forall(((z, Complex),), sqrt(z) * sqrt(z) == z), mathlib=True) == ()
    # a real one beside it still has its note
    both = Forall(((x, Real),), log(x + 1j) == log(x) + 0j)
    assert notes(both, mathlib=True) == (OUTSIDE_THE_DOMAIN,)
    kinds = [(node.function, kind) for node, kind in elementary_arguments(both)]
    assert kinds == [("log", "Complex"), ("log", "Real")]
    summed = Forall(((n, Nat),), Sum(((i, FinType(n)),), log(i + 1j)) == 0)
    assert [kind for _, kind in elementary_arguments(summed)] == ["Complex"]


def test_complex_numbers_are_not_ordered() -> None:
    assert mathlib(z == w, z=Complex, w=Complex) == "z = w"
    assert mathlib(Abs(z) < 1, z=Complex) == "‖z‖ < 1"
    for term in (z < w, z >= 0, exp(z) > 0):
        with pytest.raises(UnsupportedTerm, match="orders complex numbers"):
            print_lean(Forall(((z, Complex), (w, Complex)), term), mathlib=True)


def test_a_reduction_is_a_finset_sum() -> None:
    """``Fin[n]`` is ``Finset.Ico (0 : ℤ) n``, so the binder is an integer.

    A sum that is an operand is bracketed, because the body of ``∑`` extends as
    far to the right as it can, and a guard or a refinement filters it with
    ``with``.
    """
    assert print_lean(gauss.term, mathlib=True) == (
        "∀ n : Int, 0 ≤ n → 2 * (∑ i ∈ Finset.Ico (0 : ℤ) (n + 1), i) = n * (n + 1)"
    )
    guarded = Sum(((i, FinType(n)),), i**2, i % 2 == 0)
    assert mathlib(guarded >= 0, n=Nat) == (
        "(∑ i ∈ Finset.Ico (0 : ℤ) n with (i % 2 : ℤ) = 0, i ^ 2) ≥ 0"
    )
    nested = Sum(((i, FinType(n)), (j, FinType(i))), i * j + 1)
    assert mathlib(nested == 0, n=Nat) == (
        "(∑ i ∈ Finset.Ico (0 : ℤ) n, ∑ j ∈ Finset.Ico (0 : ℤ) i, (i * j + 1)) = 0"
    )
    refined = Sum(((i, Refined(FinType(n), (i > 2,))),), x * i)
    assert mathlib(refined >= 0, n=Nat, x=Real) == (
        "(∑ i ∈ Finset.Ico (0 : ℤ) n with i > 2, x * i) ≥ 0"
    )
    with pytest.raises(UnsupportedTerm, match="no finite extent"):
        print_lean(Forall(((n, Nat),), Sum(((i, Nat),), i) >= 0), mathlib=True)


#: Two sums that are false in Python and true read over ``Nat``: ``i - 1``
#: truncates at ``i = 0``, so the first sum is ``1`` there and ``0`` in Python,
#: and a count ``- 3`` truncates to ``0`` at ``n = 0``, where Python has ``-3``.
_LITERAL_BOUND = Sum(((i, FinType(3)),), i - 1) == 1
_NUMERAL_BODY = Forall(((n, Nat),), Sum(((i, FinType(n)),), 1) - 3 >= 0)


def test_a_sum_is_over_integers_whatever_types_its_bound_and_body() -> None:
    """A numeral nothing types is a ``Nat`` to Lean, and ``Nat`` subtraction truncates.

    ``Finset.Ico 0 3`` is a set of naturals, and ``∑ i ∈ s, 1`` is a natural,
    so without the ascriptions both claims below were proved (by ``decide``
    and by ``omega``), while Python evaluates them to ``False``.
    """
    assert evaluate(_LITERAL_BOUND, {}) is False
    assert print_lean(_LITERAL_BOUND, mathlib=True) == (
        "(∑ i ∈ Finset.Ico (0 : ℤ) 3, (i - 1)) = 1"
    )
    assert print_lean(_NUMERAL_BODY, mathlib=True) == (
        "∀ n : Int, 0 ≤ n → (∑ i ∈ Finset.Ico (0 : ℤ) n, (1 : ℤ)) - 3 ≥ 0"
    )
    negative = Forall(((n, Nat),), Sum(((i, FinType(n)),), -2) <= 0)
    assert print_lean(negative, mathlib=True) == (
        "∀ n : Int, 0 ≤ n → (∑ i ∈ Finset.Ico (0 : ℤ) n, (-2 : ℤ)) ≤ 0"
    )
    # a float body is ascribed already, and a body with a variable in it is typed by it
    assert mathlib(Sum(((i, FinType(n)),), 0.5) >= 0, n=Nat) == (
        "(∑ i ∈ Finset.Ico (0 : ℤ) n, (1 / 2 : ℝ)) ≥ 0"
    )


#: Two claims whose operand is arithmetic on numerals alone, which only a term
#: built node by node holds: false in Python and true read over ``Nat``, where
#: ``1 - 2`` is ``0``. ``abs(-1) == 0`` is false, and so is ``-n == 0`` at
#: ``n = 1``.
_CLOSED_ABS = prim.Comparison(Abs(prim.Sum((1, -2))), "==", 0)
_CLOSED_BODY = Forall(
    ((n, Nat),), prim.Comparison(Sum(((i, FinType(n)),), prim.Sum((1, -2))), "==", 0)
)


def test_arithmetic_on_numerals_alone_is_ascribed_where_nothing_types_it() -> None:
    """``abs`` and ``∑`` take their type from the operand, which here has no type to give.

    A comparison with no variable on either side is ascribed ``Int``, and so is
    such a base of a power; an absolute value of one, and the body of a sum,
    are ascribed the same way, or Lean reads ``1 - 2`` as a truncated ``Nat``
    subtraction and proves both claims.
    """
    assert evaluate(_CLOSED_ABS, {}) is False
    assert evaluate(_CLOSED_BODY.body, {"n": 1}) is False
    assert print_lean(_CLOSED_ABS, mathlib=True) == "|(1 - 2 : ℤ)| = 0"
    assert print_lean(_CLOSED_BODY, mathlib=True) == (
        "∀ n : Int, 0 ≤ n → (∑ i ∈ Finset.Ico (0 : ℤ) n, (1 - 2 : ℤ)) = 0"
    )
    # an operand with a variable in it is typed by the variable, as before
    assert mathlib(Abs(x - 1) >= 0, x=Real) == "|x - 1| ≥ 0"
    assert mathlib(Sum(((i, FinType(n)),), i - 1) >= 0, n=Nat) == (
        "(∑ i ∈ Finset.Ico (0 : ℤ) n, (i - 1)) ≥ 0"
    )


def test_an_index_type_with_a_real_bound_is_declined() -> None:
    """``Fin[2.5]`` is ``range(2)`` to the tester and three points to ``i < 5/2``."""
    for domain in (FinType(x), FinType(2.5), FinType(x + 1)):
        with pytest.raises(UnsupportedTerm, match="bound"):
            print_lean(Forall(((x, Real), (i, domain)), i >= 0), mathlib=True)
        with pytest.raises(UnsupportedTerm, match="bound"):
            print_lean(Forall(((x, Real),), Sum(((i, domain),), i) >= 0), mathlib=True)
    # an integral Fraction is an integer bound
    assert "i < 3" in print_lean(Forall(((i, FinType(Fraction(3, 1))),), i >= 0), mathlib=True)


#: ``round(0.5) == 1`` with ``round`` a free name, as an annotation read it
#: before #63 made it Python's: false in Python, where ``round(0.5)`` is ``0``,
#: and true of Mathlib's ``round``, which rounds half up (#64).
_FREE_ROUND = Forall((), Var("round")(0.5) == 1)


def test_a_free_name_is_not_handed_to_mathlib() -> None:
    """A free name is shown, and declined where Mathlib has a declaration of that name (#64)."""
    assert print_lean(_FREE_ROUND, mathlib=True) == "round (1 / 2 : ℝ) = 1"
    with pytest.raises(UnsupportedTerm, match="mentions round, which no parameter"):
        statement_of(_FREE_ROUND, "rounds_half_up", mathlib=True)
    a, b = Var("a"), Var("b")
    smaller = Forall(((a, Nat), (b, Nat)), Var("min")(a, b) <= a)
    with pytest.raises(UnsupportedTerm, match="mentions min, which no parameter"):
        statement_of(smaller, "minimum", mathlib=True)


def test_a_mathlib_statement_is_marked_and_arranged_as_a_theorem() -> None:
    statement = statement_of(gauss.term, "gauss", mathlib=True)
    assert statement.mathlib
    assert statement.binders == (("n", "Int"),)
    assert statement.hypotheses == (("h0", "0 ≤ n"),)
    assert statement.goal == "2 * (∑ i ∈ Finset.Ico (0 : ℤ) (n + 1), i) = n * (n + 1)"
    assert gauss.lean(mathlib=True) == print_lean(gauss.term, mathlib=True)
    divided = statement_of(divided_back.term, "divided_back", mathlib=True)
    assert divided.binders == (("x", "ℝ"), ("y", "ℝ"))
    assert divided.hypotheses == (("h0", "y ≠ 0"),)
    assert divided.goal == "((x : ℝ) / y) * y = x"
    assert divided.proposition == "∀ x : ℝ, ∀ y : ℝ, y ≠ 0 → ((x : ℝ) / y) * y = x"
    # declared in a namespace of its own, where no Mathlib lemma can already have the name
    assert statement.declared_name == "Lanky.gauss"
    assert "\ntheorem Lanky.gauss (n : Int) (h0 : 0 ≤ n) :" in statement.source("omega")
    # and so is a core statement, where no root declaration of core Lean can (#39)
    core = statement_of(commutes.term, "commutes")
    assert core.declared_name == "Lanky.commutes"
    assert "\ntheorem Lanky.commutes (a : Int)" in core.source("omega")


def test_the_mathlib_ladder_follows_the_core_one() -> None:
    """Core Lean's attempts come first, then Mathlib's, then the sum induction."""
    ladder = tactic_ladder(statement_of(exp_positive.term, "exp_positive", mathlib=True))
    assert ladder == [*BASE_TACTICS, *MATHLIB_TACTICS]
    (script,) = reduction_scripts(statement_of(gauss.term, "gauss", mathlib=True))
    assert script.startswith(
        "obtain ⟨n, rfl⟩ := Int.eq_ofNat_of_zero_le h0\ninduction n with\n| zero =>\n"
    )
    assert "Finset.insert_Ico_right_eq_Ico_add_one" in script
    assert "first | (have hih := ih (by omega)) | (have hih := ih) | skip" in script
    assert tactic_ladder(statement_of(gauss.term, "gauss", mathlib=True))[-1] == script
    # The composition uses exp_log directly, then retains the general Mathlib attempts.
    ladder = tactic_ladder(statement_of(exp_log_off_the_cut.term, "e", mathlib=True))
    special = ladder.pop(len(BASE_TACTICS))
    assert special.startswith("apply Complex.exp_log\n")
    assert ladder[: len(BASE_TACTICS) + len(MATHLIB_TACTICS)] == [*BASE_TACTICS, *MATHLIB_TACTICS]
    # A raw logarithm retains its branch condition and the two whole-goal attempts (#59).
    z = Var("z")
    raw = Forall(((z, Complex),), log(z) == z)
    ladder = tactic_ladder(statement_of(raw, "raw", mathlib=True))
    assert ladder[: len(BASE_TACTICS) + len(MATHLIB_TACTICS)] == [*BASE_TACTICS, *MATHLIB_TACTICS]
    plain, discharged = ladder[len(BASE_TACTICS) + len(MATHLIB_TACTICS) :]
    assert plain.startswith("simp [Real.exp_add, ") and plain.endswith(", Complex.ext_iff]")
    assert "Complex.exp_log, Complex.sqrt" in plain
    assert discharged.startswith("simp (disch := (simp [Complex.ext_iff] <;> first | positivity")
    assert discharged.endswith(plain.removeprefix("simp "))
    # a quantified goal is the core induction's, and a sum over no natural bound is nobody's
    assert reduction_scripts(statement_of(scan_monotone.term, "s", mathlib=True)) == []
    constant = Forall(((x, Real),), Sum(((i, FinType(3)),), x) == 3 * x)
    assert reduction_scripts(statement_of(constant, "c", mathlib=True)) == []


def test_finite_sums_are_exchanged_by_a_script_python_writes() -> None:
    """Distribute, exchange adjacent sums one at a time, compare the summands under all of them.

    For sum factorization, the left side's sums are ``p, q, r`` and the right
    side's, distributed, ``r, q, p``: three exchanges, at depths 1, 0 and 1,
    and then three ``Finset.sum_congr``. Two sums need one exchange and no
    ``conv`` path into a binder.
    """
    (script,) = sum_scripts(statement_of(factorized.term, "factorized", mathlib=True))
    lines = script.splitlines()
    assert lines[0] == "try simp only [Finset.mul_sum, Finset.sum_mul, Finset.sum_div]"
    assert lines[1:4] == [
        "all_goals (conv_lhs => enter [2, x]; rw [Finset.sum_comm])",
        "all_goals (conv_lhs => rw [Finset.sum_comm])",
        "all_goals (conv_lhs => enter [2, x]; rw [Finset.sum_comm])",
    ]
    assert lines[4] == (
        "all_goals refine Finset.sum_congr rfl fun x _ => Finset.sum_congr rfl fun x_1 _ => "
        "Finset.sum_congr rfl fun x_2 _ => ?_"
    )
    # ring, then the laws of the exponential, then the closers
    assert lines[5].startswith("all_goals first | ring1 | (simp only [neg_one_mul, Real.exp_add")
    assert "| (first | omega" in lines[5]
    (script,) = sum_scripts(statement_of(exchanged.term, "exchanged", mathlib=True))
    assert script.splitlines()[1] == "all_goals (conv_lhs => rw [Finset.sum_comm])"
    # a goal under universals is introduced first
    (script,) = sum_scripts(statement_of(mixed.term, "mixed", mathlib=True))
    assert script.startswith("intro i hd hd_1 k hd_2 hd_3\n")
    # in the ladder after the family induction and before Mathlib's whole-goal tactics
    ladder = tactic_ladder(statement_of(factorized.term, "factorized", mathlib=True))
    assert ladder[len(BASE_TACTICS)] == sum_scripts(
        statement_of(factorized.term, "factorized", mathlib=True)
    )[0]
    # and core Lean, which has no sums, has no such script
    assert sum_scripts(statement_of(commutes.term, "commutes", mathlib=True)) == []


def test_a_family_into_a_fin_is_bounded_where_lean_reads_it() -> None:
    """``Fn[..., Fin[nv]]`` prints as ``Int → Int → Nat``, and its bound is a hypothesis.

    Without it, the total of a scatter is a stronger claim in Lean than in
    Python: a cell sent past the last node would drop its value from the sum.
    """
    statement = statement_of(scattered.term, "scattered", mathlib=True)
    assert statement.codomain_bounds == (("cell", "h3"),)
    assert dict(statement.hypotheses)["h3"] == (
        "∀ cell_arg : Int, 0 ≤ cell_arg → cell_arg < nc → ∀ cell_arg1 : Int, "
        "0 ≤ cell_arg1 → cell_arg1 < d → (cell cell_arg cell_arg1 : Int) < nv"
    )
    # it follows the family, once nc, d and nv are parameters
    assert "(cell : Int → Int → Nat) (h3 : ∀ cell_arg" in statement.source("sorry")
    # a refinement anywhere in the type is looked through
    f = Var("f")
    for refined in (
        Fn[Fin[n], Fn[Fin[m], Fin[n]] & (m >= 1)],
        Fn[Fin[n], Fn[Fin[m], Fin[n] & (n >= 1)]],
        Fn[Fin[n] & (n >= 1), Fin[m]],
    ):
        claim = Forall(((n, Nat), (m, Nat), (f, refined)), n >= 0)
        statement = statement_of(claim, "refined", mathlib=True)
        assert [family for family, _ in statement.codomain_bounds] == ["f"], refined
    # a family into a plain sort gets none
    plain = Forall(((n, Nat), (f, Fn[Fin[n + 1], Nat])), f(0) >= 0)
    assert statement_of(plain, "plain", mathlib=True).codomain_bounds == ()


def test_a_scatter_keeps_its_total_by_a_script_python_writes() -> None:
    """Rewrite ``y``, turn the filter into an ``if``, move the sum over ``i`` inward, add it up.

    One exchange per argument of the map, each followed by a step under the
    outer sum on both sides; then ``Finset.sum_ite_eq`` leaves whether the
    cell is a node, which the family's bound says.
    """
    statement = statement_of(scattered.term, "scattered", mathlib=True)
    (script,) = fiber_scripts(statement)
    assert script.splitlines() == [
        "rw [Finset.sum_congr rfl fun x hx => h4 x (Finset.mem_Ico.mp hx).1 "
        "(Finset.mem_Ico.mp hx).2]",
        "simp only [Finset.sum_filter]",
        "rw [Finset.sum_comm]",
        "refine Finset.sum_congr rfl fun c_ hc_ => ?_",
        "rw [Finset.sum_comm]",
        "refine Finset.sum_congr rfl fun k_ hk_ => ?_",
        "first | rw [Finset.sum_ite_eq] | rw [Finset.sum_ite_eq']",
        "rw [if_pos (Finset.mem_Ico.mpr ⟨by omega, h3 c_ (Finset.mem_Ico.mp hc_).1 "
        "(Finset.mem_Ico.mp hc_).2 k_ (Finset.mem_Ico.mp hk_).1 "
        "(Finset.mem_Ico.mp hk_).2⟩)]",
    ]
    assert script in tactic_ladder(statement)
    # written out, with no hypothesis to rewrite with, and the sides either way
    (script,) = fiber_scripts(statement_of(gathered.term, "gathered", mathlib=True))
    assert script.splitlines()[0] == "simp only [Finset.sum_filter]"
    swapped = Forall(
        gathered.term.binders, gathered.term.body.right == gathered.term.body.left
    )
    (script,) = fiber_scripts(statement_of(swapped, "swapped", mathlib=True))
    assert script.splitlines()[:2] == ["symm", "simp only [Finset.sum_filter]"]
    # a sum with no map, or a map with no bound, has no script
    assert fiber_scripts(statement_of(factorized.term, "factorized", mathlib=True)) == []


def test_a_scatter_is_the_transpose_of_a_gather_by_the_same_script() -> None:
    """A weight at ``i`` moves into the fibers' sums and their ``if`` before the exchanges.

    ``Finset.sum_ite_eq`` then puts it at the cell's node, ``u[node[f, a]]``,
    which is the gather on the right; ``ring1`` closes a weight written on the
    other side of the value.
    """
    statement = statement_of(transposed.term, "transposed", mathlib=True)
    (script,) = fiber_scripts(statement)
    lines = script.splitlines()
    assert lines[0] == (
        "simp only [Finset.sum_filter, Finset.sum_mul, Finset.mul_sum, ite_mul, "
        "mul_ite, zero_mul, mul_zero]"
    )
    assert lines[1:5] == [
        "rw [Finset.sum_comm]",
        "refine Finset.sum_congr rfl fun f_ hf_ => ?_",
        "rw [Finset.sum_comm]",
        "refine Finset.sum_congr rfl fun a_ ha_ => ?_",
    ]
    assert lines[-1] == "all_goals ring1"
    assert script in tactic_ladder(statement)
    first = statement_of(transposed_weight_first.term, "first", mathlib=True)
    (script,) = fiber_scripts(first)
    assert script.splitlines()[0].startswith("simp only [Finset.sum_filter, Finset.sum_mul")
    # a weight on a sum that is not over a fiber has no script
    assert fiber_scripts(statement_of(factorized.term, "factorized", mathlib=True)) == []
    # nor does a product of two fibers' sums, which is no scatter
    assert fiber_scripts(statement_of(_two_fibers.term, "_two_fibers", mathlib=True)) == []


def test_a_conjunction_is_proved_a_conjunct_at_a_time() -> None:
    """``all(... for j in Fin[3])`` is three equations, which ``ring`` proves one at a time."""
    statement = statement_of(three_rows.term, "three_rows", mathlib=True)
    (script,) = conjunction_scripts(statement)
    assert script.startswith("(repeat' apply And.intro) <;> (first | ring1")
    assert script in tactic_ladder(statement)
    assert conjunction_scripts(statement_of(factorized.term, "f", mathlib=True)) == []


def test_no_exchange_is_proposed_where_no_order_makes_the_summands_one(cas) -> None:
    """With the first and third axes' factors swapped, sympy finds no order: there is no script."""
    statement = statement_of(_swapped_factors.term, "_swapped_factors", mathlib=True)
    assert sum_scripts(statement) == []


def test_a_claim_from_an_order_on_is_induced_with_a_step_its_guard_raises(cas) -> None:
    """``n >= 1`` starts the claim at order 1: step 2, order 0 vacuous, the step's casts nonzero.

    With step 1 the step's induction hypothesis would be needed at order 0,
    where the guard is false; two orders at a time, order 0 is a base case
    ``omega`` closes from the guard, order 1 is ``first``, and the step
    divides by ``k + 2``, which it shows is not zero first.
    """
    from lanky.oracles.lean import _steps

    statement = statement_of(series.term, "series", mathlib=True)
    goal = statement.goal_term
    assert _steps(goal.binders[0][0], goal, []) == [1, 2]
    (script,) = family_induction_scripts(statement)
    lines = script.splitlines()
    assert "  by_cases hbase : n < 2" in lines
    base = lines.index("  · interval_cases n")
    assert lines[base + 1] == "    · omega"
    assert lines[base + 2].startswith("    · linear_combination (norm := ")
    assert lines[base + 2].endswith("((1 : ℂ) / alpha : ℂ) * (h1)")
    nonzero = [line.strip() for line in lines if line.strip().startswith("try have hnz")]
    assert [line.split(" : ", 1)[1].split(" := ")[0] for line in nonzero] == [
        "((k : ℂ) + 1) ≠ 0",
        "((k : ℂ) + 2) ≠ 0",
    ]
    step = lines[-1]
    assert "(h2 (k + 1) (by omega) (by omega))" in step
    assert "(ih (k + 1) (by omega) (by omega))" in step
    assert "/ (alpha * (k + 2))" in step


def test_the_combination_norm_names_its_lemmas_as_the_statement_does() -> None:
    """A variable named ``Int`` has ``Int.toNat_natCast`` written from the root."""
    plain = statement_of(series.term, "series", mathlib=True)
    assert "simp only [Int.toNat_natCast, div_pow, mul_pow]" in combination_norm(plain)
    shadowed = statement_of(Forall(((Var("Int"), Real),), Var("Int") == Var("Int")), "s", True)
    assert "_root_.Int.toNat_natCast" in combination_norm(shadowed)


# }}}


# {{{ the project, and the switch


def test_the_project_is_pinned_to_one_mathlib() -> None:
    """The three files lanky ships pin Mathlib, its toolchain and every dependency."""
    template = mathlib_mode.TEMPLATE
    assert sorted(path.name for path in template.iterdir()) == sorted(mathlib_mode.PROJECT_FILES)
    toolchain = (template / "lean-toolchain").read_text(encoding="utf-8").strip()
    assert toolchain == mathlib_mode.TOOLCHAIN == "leanprover/lean4:v4.29.1"
    lakefile = (template / "lakefile.toml").read_text(encoding="utf-8")
    assert f'rev = "{mathlib_mode.MATHLIB_REVISION}"' in lakefile
    manifest = json.loads((template / "lake-manifest.json").read_text(encoding="utf-8"))
    (entry,) = [package for package in manifest["packages"] if package["name"] == "mathlib"]
    assert entry["inputRev"] == mathlib_mode.MATHLIB_REVISION
    assert len(entry["rev"]) == 40
    # every dependency is pinned to a commit, not to a branch
    assert all(len(package["rev"]) == 40 for package in manifest["packages"])


def test_writing_the_project_copies_the_pinned_files(tmp_path) -> None:
    target = tmp_path / "mathlib"
    assert mathlib_mode.main([str(target), "--no-fetch"]) == 0
    for name in mathlib_mode.PROJECT_FILES:
        assert (target / name).read_bytes() == (mathlib_mode.TEMPLATE / name).read_bytes()
    assert mathlib_mode.revision(target) == (
        "v4.29.1 (5e932f97dd25535344f80f9dd8da3aab83df0fe6)"
    )
    # a hand-edited file is put back, and what Lake keeps is left alone
    (target / "lean-toolchain").write_text("leanprover/lean4:v4.34.0\n", encoding="utf-8")
    (target / ".lake").mkdir()
    mathlib_mode.write_project(target)
    assert (target / "lean-toolchain").read_text(encoding="utf-8").strip().endswith("v4.29.1")
    assert (target / ".lake").is_dir()


def test_the_documented_command_runs_without_a_warning(tmp_path) -> None:
    """#162: ``python -m lanky.mathlib DIR`` printed a ``RuntimeWarning`` from runpy first.

    ``import lanky`` imports :mod:`lanky.mathlib`, and ``python -m`` imports
    ``lanky`` before it runs the command, so the command is the package's
    ``__main__``, which nothing imports. The warnings are turned on, so that
    one set off in the environment cannot hide it.
    """
    run = subprocess.run(
        [sys.executable, "-W", "always", "-m", "lanky.mathlib", "mathlib", "--no-fetch"],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        timeout=300,
    )
    assert run.returncode == 0, run.stderr
    assert run.stderr == ""
    assert run.stdout == (
        f"wrote the pinned Mathlib project (v4.29.1) to {tmp_path.resolve() / 'mathlib'}\n"
    )
    target = tmp_path / "mathlib"
    for name in mathlib_mode.PROJECT_FILES:
        assert (target / name).read_bytes() == (mathlib_mode.TEMPLATE / name).read_bytes()


def test_a_project_that_is_not_ready_is_named_with_the_fix(tmp_path) -> None:
    missing = tmp_path / "nowhere"
    assert "not a directory" in mathlib_mode.problem(missing)
    assert "python -m lanky.mathlib" in mathlib_mode.problem(missing)
    assert "no lean-toolchain" in mathlib_mode.problem(tmp_path)
    mathlib_mode.write_project(tmp_path)
    assert "no Mathlib under .lake/packages" in mathlib_mode.problem(tmp_path)
    (tmp_path / ".lake" / "packages" / "mathlib").mkdir(parents=True)
    assert mathlib_mode.problem(tmp_path) is None


def test_the_oracle_follows_the_variable_when_it_is_asked(monkeypatch, tmp_path) -> None:
    """The registered oracle is built at import; the mode is read when a session is wanted.

    Unset, it is core Lean, with a session of its own; set, a session in the
    project named, kept apart from the core one.
    """
    monkeypatch.delenv("LANKY_LEAN_MATHLIB", raising=False)
    oracle = LeanOracle()
    core = oracle.session
    assert core.mathlib is None
    monkeypatch.setenv("LANKY_LEAN_MATHLIB", str(tmp_path))
    assert oracle.session.mathlib == str(tmp_path)
    assert oracle.session is not core
    monkeypatch.setenv("LANKY_LEAN_MATHLIB", "")
    assert oracle.session is core
    # an oracle given a session keeps it, whatever the variable says
    pinned = LeanSession()
    monkeypatch.setenv("LANKY_LEAN_MATHLIB", str(tmp_path))
    assert LeanOracle(session=pinned).session is pinned
    # and so does one a session is assigned to, as when session was an attribute
    oracle.session = pinned
    assert oracle.session is pinned


def test_mathlib_mode_takes_what_core_lean_declines(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("LANKY_LEAN_MATHLIB", str(tmp_path))
    oracle = LeanOracle()
    for stated in (gauss, exp_add, complex_exp_add, divided_back, _sqrt_of_negative):
        assert oracle.can_establish(stated.fact()), stated.__name__
    monkeypatch.delenv("LANKY_LEAN_MATHLIB")
    for stated in (gauss, exp_add, complex_exp_add, divided_back, _sqrt_of_negative):
        assert not oracle.can_establish(stated.fact()), stated.__name__
    assert oracle.can_establish(commutes.fact())


def test_an_unready_project_makes_the_oracle_unavailable(monkeypatch, tmp_path) -> None:
    """Asked for Mathlib and not given it, the oracle says why rather than fall back.

    Falling back to core Lean would hide the mistake: every claim that needs
    Mathlib would quietly read ``tested``.
    """
    import lanky.oracles.lean as lean_oracle

    monkeypatch.delenv("LANKY_LEAN_DISABLE", raising=False)
    monkeypatch.setattr(lean_oracle.shutil, "which", lambda name: f"/bin/{name}")
    monkeypatch.setattr(lean_oracle, "_lean_interact_installed", lambda: True)
    monkeypatch.setenv("LANKY_LEAN_MATHLIB", str(tmp_path / "missing"))
    oracle = LeanOracle()
    available, reason = oracle.availability()
    assert not available
    assert "not a directory" in reason and "python -m lanky.mathlib" in reason
    result = oracle.establish(exp_positive.fact())
    assert result.status is Status.ASSUMED
    assert reason in result.provenance["lean_declined"]
    # a project that looks ready is available, untested, and names where Mathlib is
    mathlib_mode.write_project(tmp_path)
    (tmp_path / ".lake" / "packages" / "mathlib").mkdir(parents=True)
    monkeypatch.setenv("LANKY_LEAN_MATHLIB", str(tmp_path))
    available, reason = oracle.availability()
    assert available
    assert reason.startswith("untested until the first fact") and str(tmp_path) in reason


def test_the_oracles_line_names_the_lean_the_repl_runs(monkeypatch, tmp_path) -> None:
    """#152: before any session, the line says which Lean, and which Mathlib, it would run.

    ``lean --version`` beside it names the Lean on the ``PATH``, which need not
    be the REPL's. In core mode the Lean is the pinned one, else the one on the
    ``PATH``; in Mathlib mode it is the project's toolchain, and a pin that
    says otherwise is the reason the session will refuse to start.
    """
    import lanky.oracles._lean_session as lean_session
    import lanky.oracles.lean as lean_oracle

    monkeypatch.delenv("LANKY_LEAN_DISABLE", raising=False)
    monkeypatch.setattr(lean_oracle.shutil, "which", lambda name: f"/bin/{name}")
    monkeypatch.setattr(lean_oracle, "_lean_interact_installed", lambda: True)
    monkeypatch.delenv("LANKY_LEAN_MATHLIB", raising=False)
    monkeypatch.setenv("LANKY_LEAN_VERSION", "v4.29.1")
    assert LeanOracle().availability() == (
        True,
        "untested until the first fact: the REPL is built on demand, Lean v4.29.1",
    )
    monkeypatch.delenv("LANKY_LEAN_VERSION")
    monkeypatch.setattr(lean_session, "_lean_on_path_version", lambda: "v4.30.0")
    monkeypatch.setattr(lean_session, "_RESOLVED", ())
    assert LeanOracle().availability()[1].endswith(", Lean v4.30.0")
    mathlib_mode.write_project(tmp_path)
    (tmp_path / ".lake" / "packages" / "mathlib").mkdir(parents=True)
    monkeypatch.setenv("LANKY_LEAN_MATHLIB", str(tmp_path))
    assert LeanOracle().availability() == (
        True,
        "untested until the first fact: the REPL is built on demand, "
        f"Lean v4.29.1, with Mathlib v4.29.1 from {tmp_path}",
    )
    monkeypatch.setenv("LANKY_LEAN_VERSION", "v4.30.0")
    assert LeanOracle().availability() == (
        False,
        f"LANKY_LEAN_VERSION is v4.30.0, but the Mathlib project at {tmp_path} "
        "runs Lean v4.29.1",
    )


def _stand_in_lake(directory: Path) -> Path:
    """A ``lake`` that downloads one archive where it is told to and leaves a Mathlib behind.

    It runs in the project, as the cache tool does, and so reads a relative
    ``MATHLIB_CACHE_DIR`` from there.
    """
    import sys

    lake = directory / "lake"
    lake.write_text(
        f"#!{sys.executable}\n"
        "import os, pathlib\n"
        "archives = pathlib.Path(os.environ['MATHLIB_CACHE_DIR'])\n"
        "archives.mkdir(parents=True, exist_ok=True)\n"
        "(archives / 'a.ltar').write_bytes(bytes(2_000_000))\n"
        "pathlib.Path('.lake', 'packages', 'mathlib').mkdir(parents=True, exist_ok=True)\n",
        encoding="utf-8",
    )
    lake.chmod(0o755)
    return lake


def test_the_archives_mathlib_downloads_stay_in_the_project(
    monkeypatch, tmp_path, capsys
) -> None:
    """#151: deleting the project deletes the packed files the cache tool downloaded.

    The tool's own default is ``~/.cache/mathlib``, outside the project. A
    place ``MATHLIB_CACHE_DIR`` names is the user's and is kept, and the
    closing lines say it is outside. The ``lake`` here is a stand-in.
    """
    lake = _stand_in_lake(tmp_path)
    monkeypatch.delenv("MATHLIB_CACHE_DIR", raising=False)
    project = tmp_path / "mathlib"
    assert mathlib_mode.main([str(project), "--lake", str(lake)]) == 0
    archives = project / ".lake" / "mathlib-cache"
    assert mathlib_mode.archive_directory(project) == archives
    assert (archives / "a.ltar").is_file()
    printed = capsys.readouterr().out
    assert (
        f"Mathlib's packed downloads (2 MB) are in {archives}, inside the project: "
        "deleting the project deletes them"
    ) in printed
    elsewhere = tmp_path / "elsewhere"
    monkeypatch.setenv("MATHLIB_CACHE_DIR", str(elsewhere))
    assert mathlib_mode.main([str(project), "--lake", str(lake)]) == 0
    assert (elsewhere / "a.ltar").is_file()
    assert "which MATHLIB_CACHE_DIR names, outside the project" in capsys.readouterr().out
    monkeypatch.setenv("MATHLIB_CACHE_DIR", "")  # empty is unset, as for lanky's variables
    assert mathlib_mode.archive_directory(project) == archives


def test_a_relative_project_keeps_the_downloads_in_itself(monkeypatch, tmp_path, capsys) -> None:
    """#155: ``python -m lanky.mathlib mathlib`` put the archives in ``mathlib/mathlib``.

    The command named ``mathlib/.lake/mathlib-cache`` to the cache tool, which
    runs in the project and read it from there, and then said 0 MB were in
    the place it meant. The project is now read from where the command runs,
    as a relative ``MATHLIB_CACHE_DIR`` is, and the line to export names it
    in full, so that it works from any directory.
    """
    lake = _stand_in_lake(tmp_path)
    monkeypatch.delenv("MATHLIB_CACHE_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    here = Path.cwd()
    assert mathlib_mode.main(["mathlib", "--lake", str(lake)]) == 0
    archives = here / "mathlib" / ".lake" / "mathlib-cache"
    assert (archives / "a.ltar").is_file()
    assert not (here / "mathlib" / "mathlib").exists()
    assert mathlib_mode.archive_directory("mathlib") == archives
    printed = capsys.readouterr().out
    assert f"Mathlib's packed downloads (2 MB) are in {archives}, inside the project" in printed
    assert f"ready: export LANKY_LEAN_MATHLIB={here / 'mathlib'}\n" in printed
    monkeypatch.setenv("MATHLIB_CACHE_DIR", "archives")
    assert mathlib_mode.main(["mathlib", "--lake", str(lake)]) == 0
    assert (here / "archives" / "a.ltar").is_file()
    assert not (here / "mathlib" / "archives").exists()


def test_a_pinned_version_that_is_not_the_projects_is_refused(monkeypatch, tmp_path) -> None:
    """``LANKY_LEAN_VERSION`` says which Lean; a Mathlib project already has one."""
    pytest.importorskip("lean_interact")
    mathlib_mode.write_project(tmp_path)
    (tmp_path / ".lake" / "packages" / "mathlib").mkdir(parents=True)

    class Config:
        def __init__(self, project, **options) -> None:
            self.lean_version = "v4.29.1"

    class Server:
        def __init__(self, config) -> None:
            raise AssertionError("no server is started for a refused session")

    monkeypatch.setenv("LANKY_LEAN_VERSION", "v4.30.0")
    session = LeanSession(mathlib=str(tmp_path))
    assert not session._start_with_mathlib(Config, Server, {})
    assert "LANKY_LEAN_VERSION is v4.30.0" in session.error
    assert "runs Lean v4.29.1" in session.error


class _Answers:
    """A REPL whose ``import Mathlib`` says nothing, as the REPL answers an import that failed."""

    def __init__(self, config, probe: list[str] | Exception) -> None:
        self.config = config
        self.probe = probe
        self.commands: list[tuple[str, object]] = []

    def run(self, command, timeout=None):
        from types import SimpleNamespace

        self.commands.append((command.cmd, getattr(command, "env", None)))
        if command.cmd == "import Mathlib":
            return SimpleNamespace(env=0, messages=[])
        if isinstance(self.probe, Exception):
            raise self.probe
        errors = [SimpleNamespace(severity="error", data=text) for text in self.probe]
        return SimpleNamespace(env=1, messages=errors)

    def kill(self) -> None:
        pass


def _session_with(monkeypatch, tmp_path, probe: list[str] | Exception, said: str | None):
    """A Mathlib session started on a REPL that answers the probe with ``probe``.

    Lean asked to import Mathlib on its own says ``said``.
    """
    import lanky.oracles._lean_session as lean_session

    pytest.importorskip("lean_interact")
    mathlib_mode.write_project(tmp_path)
    (tmp_path / ".lake" / "packages" / "mathlib").mkdir(parents=True, exist_ok=True)

    class Config:
        lake_path = "lake"

        def __init__(self, project, **options) -> None:
            self.lean_version = "v4.29.1"

    servers: list[_Answers] = []

    def server(config):
        servers.append(_Answers(config, probe))
        return servers[-1]

    asked: list[tuple[str, str]] = []

    def failure(directory: str, lake: str = "lake") -> str | None:
        asked.append((directory, lake))
        return said

    monkeypatch.setattr(lean_session, "_import_failure", failure, raising=False)
    monkeypatch.delenv("LANKY_LEAN_VERSION", raising=False)
    session = LeanSession(mathlib=str(tmp_path))
    started = session._start_with_mathlib(Config, server, {})
    return session, started, servers[0], asked


def test_a_mathlib_lean_does_not_import_is_named_once_with_the_fix(monkeypatch, tmp_path) -> None:
    """#138: the REPL answers an import that fails with an empty environment and no error.

    A ``lake exe cache get`` that stopped half way left damaged compiled
    files, the session started with no Mathlib in it, and every claim about
    reals read ``not proved by Lean: expected token``. The import is checked,
    and Lean says why it failed when it imports Mathlib on its own, which the
    session's error, the oracle's reason, gives with the fix.
    """
    damaged = "failed to read file '/m/Batteries/Tactic/Lint/Basic.ir', invalid header"
    session, started, server, asked = _session_with(
        monkeypatch, tmp_path, ["expected token"], damaged
    )
    assert not started
    assert session.error == (
        f"Mathlib could not be imported from {tmp_path}: {damaged}; "
        "run `lake exe cache get!` there"
    )
    from lanky.oracles._lean_session import MATHLIB_PROBE

    # the probe runs where the import left the session
    assert server.commands == [("import Mathlib", None), (MATHLIB_PROBE, 0)]
    assert asked == [(str(tmp_path), "lake")]
    oracle = LeanOracle(session=session)
    monkeypatch.setattr("lanky.oracles.lean._lean_interact_installed", lambda: True)
    monkeypatch.setattr("lanky.oracles.lean.shutil.which", lambda name: f"/bin/{name}")
    monkeypatch.delenv("LANKY_LEAN_DISABLE", raising=False)
    assert oracle.availability() == (False, session.error)

    # a Mathlib Lean imports on its own and that does not read lanky's statements
    session, started, _server, _asked = _session_with(
        monkeypatch, tmp_path, ["expected token"], None
    )
    assert not started
    assert session.error.startswith(f"Mathlib from {tmp_path} does not read what lanky prints: ")
    assert f"with expected token; `python -m lanky.mathlib {tmp_path}` sets up" in session.error

    # and one that imports is the session it was
    session, started, _server, asked = _session_with(monkeypatch, tmp_path, [], damaged)
    assert started
    assert session.error is None
    # the commands go where the import left the session, with linters off there
    from lanky.oracles._lean_session import QUIET_LINTERS

    assert _server.commands[-1] == (QUIET_LINTERS, 0)
    assert session.environment == 1
    assert asked == []
    session.close()

    # as is one whose probe was not answered, which says nothing of the import (Codex)
    timeout = TimeoutError("The Lean server did not respond in time and is now killed.")
    session, started, _server, asked = _session_with(monkeypatch, tmp_path, timeout, damaged)
    assert started
    assert session.error is None
    assert asked == []
    session.close()


def test_lean_on_its_own_says_why_mathlib_does_not_import(tmp_path) -> None:
    """#138: ``lake env lean --stdin`` on ``import Mathlib`` reports what the REPL loses."""
    import stat
    import sys

    from lanky.oracles._lean_session import _import_failure

    if sys.platform == "win32":
        pytest.skip("the stand-in for lake is a shell script")
    lake = tmp_path / "lake"
    lake.write_text(
        "#!/bin/sh\n"
        'test "$*" = "env lean --stdin" || exit 2\n'
        "read line\n"
        'test "$line" = "import Mathlib" || exit 3\n'
        "echo \"<stdin>:1:0: error: failed to read file 'Basic.ir', invalid header\"\n"
        "exit 1\n",
        encoding="utf-8",
    )
    lake.chmod(lake.stat().st_mode | stat.S_IXUSR)
    assert _import_failure(str(tmp_path), str(lake)) == (
        "failed to read file 'Basic.ir', invalid header"
    )
    lake.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    assert _import_failure(str(tmp_path), str(lake)) is None
    assert _import_failure(str(tmp_path), str(tmp_path / "no-lake")) is None


# }}}


# {{{ terms, draws and notes over the reals


def test_the_elementary_functions_are_pythons_at_numbers() -> None:
    assert exp(0) == 1.0
    assert log(Fraction(1)) == 0.0
    assert sqrt(4) == 2.0
    assert exp(0j) == 1 + 0j
    assert isinstance(exp(1j), complex)
    for value, function in ((0, log), (-1.0, log), (-1, sqrt), (1000, exp), (0j, log)):
        with pytest.raises(UndefinedValue, match="has no value in Python"):
            function(value)
    with pytest.raises(TypeError):
        exp(True)


def test_an_elementary_function_of_a_term_is_a_node() -> None:
    term = exp(x + 1)
    assert isinstance(term, Elementary)
    assert structurally_equal(term, Elementary("exp", x + 1))
    assert not structurally_equal(term, Elementary("log", x + 1))
    assert render(log(x) + sqrt(y)) == "log(x) + sqrt(y)"
    assert evaluate(exp(x) > 1, {"x": 0.5}) is True
    assert evaluate(log(z), {"z": -1 + 0j}) == pytest.approx(math.pi * 1j)
    with pytest.raises(UndefinedValue):
        evaluate(log(x), {"x": 0})


def test_complex_is_a_sort_that_draws_complex_numbers() -> None:
    """A draw of ``Complex`` has two fractions for parts, whatever its exactness class (#33)."""
    assert Complex.exactness == "approx"
    assert str(Complex) == "Complex"
    assert str(Complex.exact) == "Complex[exact]"
    rng = random.Random(0)
    for sort in (Complex, Complex.exact, Complex.reassoc):
        drawn = [sample_value(sort, rng, {}) for _ in range(20)]
        assert all(isinstance(value, ComplexValue) for value in drawn)
        assert all(
            isinstance(v.real, Fraction) and isinstance(v.imag, Fraction) for v in drawn
        )
    assert in_sort(1 + 2j, Complex, {})
    assert in_sort(0.5, Complex, {})
    assert in_sort(ComplexValue(Fraction(1), Fraction(2)), Complex, {})
    assert not in_sort(True, Complex, {})
    assert not in_sort("1j", Complex, {})


def test_real_is_drawn_exactly_whatever_its_exactness_class() -> None:
    """The exactness class says how a kernel computes, not what a statement means (#33)."""
    rng = random.Random(0)
    for sort in (Real, Real.exact, Real.reassoc, Real.approx):
        drawn = [sample_value(sort, rng, {}) for _ in range(50)]
        assert all(type(value) is Fraction for value in drawn)
        assert any(value == 0 for value in drawn)
        assert any(value.denominator > 1 for value in drawn)
    assert in_sort(exp_value(Fraction(1)), Real, {})


def test_identities_rounding_broke_are_tested(tmp_path) -> None:
    """#33: the float reading refuted these, and Lean proves them over ``ℝ``.

    Drawn as fractions, with ``exp`` enclosed, they hold at every draw: the
    ring identities exactly, and the exponential ones to within enclosures
    that agree to far more bits than a float has. ``lanky check`` exits 0 on
    them, where it exited 1. (``(x + 1) - 1 == x`` happened to hold at the
    floats the old draws made, which were multiples of ``2**-52``; a tenth
    is not one, and ``0.1`` is the rational the float holds.)
    """

    @claim
    def add_one_back(x: Real) -> (x + 1) - 1 == x:
        """Exact in ``ℝ``."""

    @claim
    def add_a_tenth_back(x: Real) -> (x + 0.1) - 0.1 == x:
        """Exact in ``ℝ``, and false at most floats."""

    for stated in (exp_add, add_one_back, add_a_tenth_back, divided_back, complex_exp_add):
        report = stated.report(100)
        assert report.ok, (stated.__name__, report.counterexample)
        assert report.valid == 100, stated.__name__
    source = (
        "from __future__ import annotations\n"
        "from lanky import exp, claim\n"
        "from lanky.prelude import Real\n\n\n"
        "@claim\n"
        "def exp_add(x: Real, y: Real) -> exp(x + y) == exp(x) * exp(y):\n"
        '    """The exponential turns sums into products."""\n\n\n'
        "@claim\n"
        "def add_back(x: Real) -> (x + 0.1) - 0.1 == x:\n"
        '    """Adding a tenth and taking it away."""\n'
    )
    path = tmp_path / "reals.py"
    path.write_text(source, encoding="utf-8")
    from lanky import cli
    from lanky.check import check_path

    assert [fact.status for fact in claims(check_path(str(path)))] == [Status.TESTED, Status.TESTED]
    assert cli.main(["check", str(path)]) == 0


def test_a_false_real_identity_is_still_refuted() -> None:
    """A refutation is where the enclosures exclude the claim, so it is as definite as a proof."""
    cases = [
        ([("x", Real), ("y", Real)], exp(x + y) == exp(x) + exp(y)),
        ([("x", Real)], sqrt(x**2) == x),
        ([("x", Real)], log(exp(x) + 1) <= x),
        ([("z", Complex), ("w", Complex)], exp(z + w) == exp(z) + exp(w)),
    ]
    for variables, goal in cases:
        report = check(variables, [], goal)
        assert not report.ok, render(goal)
        assert report.reason == "the goal is false at this assignment"
    report = _not_a_theorem.report()
    assert not report.ok
    x_value, y_value = report.counterexample["x"], report.counterexample["y"]
    assert x_value * y_value > x_value**3 + y_value**2


def test_a_claim_rounding_hid_is_refuted() -> None:
    """``x + 1e-20 == x`` holds at every float the old draws reached, and at no rational."""
    report = check([("x", Real)], [], x + 1e-20 == x)
    assert not report.ok
    assert set(report.counterexample) == {"x"}


def test_an_exponential_that_underflows_a_float_is_no_counterexample() -> None:
    """``math.exp(x - 1000)`` is ``0.0``, and ``exp(x - 1000) > 0`` was refuted; it holds."""
    report = check([("x", Real)], [], exp(x - 1000) > 0)
    assert report.ok and report.valid == 200


def test_an_equality_is_evidence_only_where_it_is_asserted() -> None:
    """The negation of a true identity is refuted where it is decided, and only there.

    At most draws the two sides of ``exp(x + y) == exp(x) * exp(y)`` agree to
    within their enclosures, which is no certain ``True`` under a negation, so
    those draws decide nothing. Where ``x`` or ``y`` is ``0``, both sides are
    one enclosure, of the exponential of the other, since ``exp(0)`` is ``1``
    exactly and ``x + 0`` is ``x``, and there the negation is false.
    """
    report = check([("x", Real), ("y", Real)], [], ~(exp(x + y) == exp(x) * exp(y)))
    assert not report.ok
    assert 0 in report.counterexample.values()
    assert report.undecided > 0
    # an order the enclosures straddle is decided at x = 0 only, where it is exact
    report = check([("x", Real)], [], exp(x) * exp(-x) <= 1)
    assert report.ok and report.undecided > report.valid > 0
    # one enclosure is one number: exp(x) == exp(y) holds for certain where x is y
    report = check([("x", Real), ("y", Real)], [exp(x) == exp(y)], x == y)
    assert report.ok and report.valid > 0 and report.undecided == 0


def test_an_exact_complex_identity_is_tested_exactly() -> None:
    @claim
    def difference_of_squares(z: Complex.exact, w: Complex.exact) -> (z + w) * (z - w) == (
        z * z - w * w
    ):
        """A ring identity, exact at the fractions a draw has for parts."""

    report = difference_of_squares.report(50)
    assert report.ok and report.valid == 50


def test_a_function_outside_its_python_domain_decides_nothing() -> None:
    """``sqrt`` of a negative number is a gap between the readings, not a refutation.

    Every draw of ``x < 0`` has no value in Python, so none decides anything,
    and the report says why; Mathlib's square root of a negative number is
    ``0``, where Lean proves the claim (see the Mathlib tests below).
    """
    report = _sqrt_of_negative.report(20)
    assert report.ok
    assert report.valid == 0
    assert report.undecided > 0
    assert "has no value in Python" in report.reason
    # and a draw inside the domain is a draw like any other
    report = check([("x", Real)], [], log(exp(x)) <= x + 1)
    assert report.ok and report.valid > 0


def test_a_function_outside_its_python_domain_is_an_operand_with_no_answer() -> None:
    """A connective reads ``log(0)`` as it reads a division by zero (#25).

    Python has no value there and Mathlib's is total, so another operand
    still settles the connective, whichever side it is written on, and a
    conjunct the draw breaks refutes the goal however the other one fares.
    """
    for stated in ((log(x) > 1) & (x > 0), (x > 0) & (log(x) > 1)):
        assert evaluate(stated, {"x": 0}) is False
    for stated in ((log(x) > 1) | (x == 0), (x == 0) | (log(x) > 1)):
        assert evaluate(stated, {"x": 0}) is True
    with pytest.raises(UndefinedValue):
        evaluate((log(x) > 1) | (x > 0), {"x": 0})
    report = check([("x", Real)], [], (sqrt(x) >= 0) & (x >= 0))
    assert not report.ok
    assert report.counterexample["x"] < 0


def test_the_readings_gaps_over_the_reals_are_noted_in_mathlib_mode() -> None:
    assert TRUE_DIVISION_BY_ZERO in notes(divided_back.term, mathlib=True)
    assert notes(Forall(((x, Real),), x / 2 == x * 0.5), mathlib=True) == ()
    assert notes(_sqrt_of_negative.term, mathlib=True) == (OUTSIDE_THE_DOMAIN,)
    assert OUTSIDE_THE_DOMAIN in notes(
        Forall(((x, Real),), log(x * x) == 2 * log(x)), mathlib=True
    )
    assert notes(Forall(((x, Real),), Elementary("log", 2) > 0), mathlib=True) == ()
    assert notes(exp_add.term, mathlib=True) == ()
    # the integer note is the integer one, and the two can stand together
    both = Forall(((n, Nat), (x, Real)), n // n + x / x == 2)
    assert notes(both, mathlib=True) == (DIVISION_BY_ZERO, TRUE_DIVISION_BY_ZERO)


def test_core_mode_notes_what_it_always_noted(monkeypatch) -> None:
    """Core Lean declines a true division, a ``log`` and a ``sqrt``: no reading to part from.

    So out of Mathlib mode a statement with one records what it recorded before
    Mathlib mode existed, and the mode is read from the variable, as the
    oracle reads it.
    """
    both = Forall(((n, Nat), (x, Real)), n // n + x / x == 2)
    monkeypatch.delenv("LANKY_LEAN_MATHLIB", raising=False)
    assert notes(divided_back.term) == ()
    assert notes(_sqrt_of_negative.term) == ()
    assert notes(both) == (DIVISION_BY_ZERO,)
    assert notes(both, mathlib=False) == (DIVISION_BY_ZERO,)
    monkeypatch.setenv("LANKY_LEAN_MATHLIB", "/nowhere")
    assert notes(both) == (DIVISION_BY_ZERO, TRUE_DIVISION_BY_ZERO)
    assert notes(_sqrt_of_negative.term) == (OUTSIDE_THE_DOMAIN,)


# }}}


# {{{ the oracle, with Lean and Mathlib


def _without_mathlib(reason: str) -> NoReturn:
    """Skip a test that needs Mathlib, or fail it where Mathlib was promised."""
    if os.environ.get("LANKY_LEAN_MATHLIB_TEST_REQUIRED"):
        pytest.fail(f"LANKY_LEAN_MATHLIB_TEST_REQUIRED is set, but {reason}", pytrace=False)
    pytest.skip(reason)


@pytest.fixture(scope="module")
def mathlib_oracle(mathlib_project: str | None) -> Iterator[LeanOracle]:
    """One Mathlib session for the module, or a skip that says why not."""
    if mathlib_project is None:
        _without_mathlib("LANKY_LEAN_MATHLIB names no Lake project with Mathlib")
    if os.environ.get("LANKY_LEAN_DISABLE"):
        _without_mathlib("the Lean oracle is disabled by LANKY_LEAN_DISABLE")
    timeout = float(os.environ.get("LANKY_LEAN_TEST_TIMEOUT", "120"))
    oracle = LeanOracle(session=LeanSession(timeout, mathlib=mathlib_project))
    available, reason = oracle.availability()
    if not available:
        _without_mathlib(f"no Lean oracle here: {reason}")
    if not oracle.session.start():
        _without_mathlib(f"the Mathlib session did not open: {oracle.session.error}")
    yield oracle
    oracle.session.close()


def test_the_project_reaches_every_pytest_xdist_worker(pytester, monkeypatch) -> None:
    """``mathlib_project`` is the project the run was started with, in each worker too (#148).

    The suite's conftest takes ``LANKY_LEAN_MATHLIB`` out of the environment
    when it is imported, which pytest-xdist's controller does before it starts
    the workers, so in each worker the fixture was ``None``: the tests that
    want Mathlib skipped, or failed under ``LANKY_LEAN_MATHLIB_TEST_REQUIRED``.
    Here a run with the conftest and a test that reads the fixture, once
    without workers and once with two.
    """
    pytest.importorskip("xdist")
    pytester.makeconftest((Path(__file__).parent / "conftest.py").read_text(encoding="utf-8"))
    pytester.makepyfile(
        test_probe="""
        def test_the_fixture(mathlib_project):
            assert mathlib_project == "/a/mathlib/project"
        """
    )
    monkeypatch.setenv("LANKY_LEAN_MATHLIB", "/a/mathlib/project")
    autoload_off = os.environ.get("PYTEST_DISABLE_PLUGIN_AUTOLOAD")
    xdist = ["-p", "xdist.plugin"] if autoload_off else []
    for arguments in ([], [*xdist, "-n", "2"]):
        pytester.runpytest_subprocess(*arguments).assert_outcomes(passed=1)


def test_mathlib_refuses_a_name_the_declaration_does_not_bind(
    mathlib_oracle: LeanOracle,
) -> None:
    """#68: in Mathlib mode too, an unbound name is an unknown identifier and not a variable.

    The project the session runs in sets no option, so ``x - 1 ≥ 0`` with
    ``x`` bound by nothing is a statement about a natural there as in core
    Lean, which ``omega`` proves, unless ``autoImplicit`` is off.
    """
    from lanky.lean import ELABORATION_OPTIONS, LeanStatement

    source = LeanStatement("free_goal", (), (), "x - 1 ≥ 0", mathlib=True).source("omega")
    assert source.startswith(f"{ELABORATION_OPTIONS}\n")
    closed, detail = mathlib_oracle.session.run(source)
    assert not closed
    assert "Unknown identifier" in detail or "unknown identifier" in detail, detail
    closed, detail = mathlib_oracle.session.run(source.removeprefix(f"{ELABORATION_OPTIONS}\n"))
    assert closed, detail


def test_the_session_imports_mathlib_and_says_which(mathlib_oracle: LeanOracle) -> None:
    session = mathlib_oracle.session
    assert session.version == "v4.29.1"
    assert session.mathlib_revision == mathlib_mode.revision(session.mathlib)
    available, reason = mathlib_oracle.availability()
    assert available
    assert reason == f"Lean v4.29.1 with Mathlib {session.mathlib_revision}"
    closed, detail = session.run("example (x : ℝ) : 0 ≤ x ^ 2 := by positivity\n")
    assert closed, detail


def test_mathlib_proves_gauss_by_induction_on_its_bound(mathlib_oracle: LeanOracle) -> None:
    """The row the README shows as ``tested`` is ``proved`` with Mathlib."""
    proved = mathlib_oracle.establish(gauss.fact())
    assert proved.status is Status.PROVED
    assert proved.decided_by == "lean"
    assert proved.provenance["tactic"].startswith("obtain ⟨n, rfl⟩")
    assert proved.provenance["lean_source"].startswith(
        "import Mathlib\n\nset_option autoImplicit false in\ntheorem Lanky.gauss"
    )
    assert proved.provenance["lean_mathlib"] == mathlib_oracle.session.mathlib_revision
    assert mathlib_oracle.establish(squares.fact()).status is Status.PROVED


@pytest.mark.parametrize(
    "claim",
    [exp_add, exp_positive, complex_exp_add, binomial, divided_back, _sqrt_of_negative],
    ids=lambda claim: claim.__name__,
)
def test_mathlib_proves_real_and_complex_claims(mathlib_oracle: LeanOracle, claim) -> None:
    proved = mathlib_oracle.establish(claim.fact())
    assert proved.status is Status.PROVED, proved.provenance.get("lean_reason")


@pytest.mark.parametrize(
    "claim",
    [scattered, gathered, transposed, transposed_weight_first, three_rows],
    ids=lambda claim: claim.__name__,
)
def test_mathlib_proves_a_scatter_keeps_its_total_and_a_conjunction(
    mathlib_oracle: LeanOracle, claim
) -> None:
    proved = mathlib_oracle.establish(claim.fact())
    assert proved.status is Status.PROVED, proved.provenance.get("lean_reason")


def test_mathlib_proves_an_unhinted_real_plugin_part(mathlib_oracle: LeanOracle) -> None:
    from lanky.obligations import Obligation, Part
    from test_obligations import claim, fact_of

    u, v = Var("u"), Var("v")
    swap = Part(
        "swap",
        "reverse the equality",
        claim(((u, Real), (v, Real)), [u == v], v == u),
        mathlib=True,
    )
    add = Part(
        "add",
        "use the equality in a sum",
        claim(((u, Real), (v, Real)), [u == v], u + v == 2 * v),
        mathlib=True,
    )
    proved = mathlib_oracle.establish(fact_of(Obligation(parts=(swap, add))))
    assert proved.status is Status.PROVED, proved.provenance
    assert all(record["proved"] for record in proved.provenance["lean_parts"])
    assert proved.provenance["lean_parts"][1]["how"] == "linarith"


def test_mathlib_proves_all_entries_of_the_tabulated_element_mass(
    mathlib_oracle: LeanOracle,
) -> None:
    """Loopty's P1 triangle mass matrix has nine entries sharing the quadrature table."""

    @claim
    def element_mass(
        J: Real,
        FE: Fn[Fin[3], Fin[3], Real],
        W: Fn[Fin[3], Real],
        tabulated: all(
            FE[q, m] == (Fraction(2, 3) if m == (0, 2, 1)[q] else Fraction(1, 6))
            for q in Fin[3]
            for m in Fin[3]
        ) & all(W[q] == Fraction(1, 6) for q in Fin[3]),
    ) -> all(
        sum(FE[q, j] * FE[q, k] * W[q] * abs(J) for q in Fin[3])
        == abs(J) * (2 if j == k else 1) / 24
        for j in Fin[3]
        for k in Fin[3]
    ):
        """Mass of each pair of basis functions, integrated at the rule's three points."""

    proved = mathlib_oracle.establish(element_mass.fact())
    assert proved.status is Status.PROVED, proved.provenance.get("lean_reason")
    assert proved.provenance["found_proof"]["how"] == "a conjunct at a time, by algebra"


def test_mathlib_proves_a_claim_by_rewriting_with_its_equations(
    mathlib_oracle: LeanOracle,
) -> None:
    """What statements store, unfolded; an identity used backwards; the sums written out.

    The two parts of ``test_obligations.py``: two one-axis passes are the
    dense operator by the two-axis sum factorization taken at a field's
    sections, and a sum over ``Fin[3]`` is its three terms.
    """
    from lanky.obligations import Obligation
    from test_obligations import DENSE, WRITTEN_OUT, fact_of

    for part in (DENSE, WRITTEN_OUT):
        fact = mathlib_oracle.establish(fact_of(Obligation(parts=(part,), decider="theorem")))
        assert fact.status is Status.PROVED, fact.provenance.get("lean_parts")
        (record,) = fact.provenance["lean_parts"]
        assert record["how"] == "the equations rewritten with, in order, then ring"


@pytest.mark.parametrize(
    "claim", [by_the_conjugate, modulus_squared], ids=lambda claim: claim.__name__
)
def test_mathlib_proves_an_identity_of_the_parts(mathlib_oracle: LeanOracle, claim) -> None:
    proved = mathlib_oracle.establish(claim.fact())
    assert proved.status is Status.PROVED, proved.provenance.get("lean_reason")


def test_mathlib_does_not_prove_a_misread_conjugate(mathlib_oracle: LeanOracle) -> None:
    result = mathlib_oracle.establish(_conjugate_misread.fact())
    assert result.status is Status.ASSUMED


def test_mathlib_mode_still_proves_what_core_lean_proves(mathlib_oracle: LeanOracle) -> None:
    proved = mathlib_oracle.establish(commutes.fact())
    assert proved.status is Status.PROVED
    assert proved.provenance["tactic"] == "omega"
    proved = mathlib_oracle.establish(scan_monotone.fact())
    assert proved.status is Status.PROVED
    assert "induction" in proved.provenance["tactic"]


@pytest.mark.parametrize(
    ("owner", "term"),
    [
        ("mul_comm", Forall(((x, Real), (y, Real)), x * y == y * x)),
        ("sq_nonneg", Forall(((x, Real),), x**2 >= 0)),
        ("two_mul", Forall(((n, Nat),), 2 * n == n + n)),
    ],
    ids=["mul_comm", "sq_nonneg", "two_mul"],
)
def test_a_claim_named_after_a_mathlib_lemma_is_proved(
    mathlib_oracle: LeanOracle, owner: str, term: object
) -> None:
    """Mathlib has ``mul_comm`` at the root, and a claim of that name was never proved.

    Every attempt was refused with "`mul_comm` has already been declared",
    whatever its tactic; in the ``Lanky`` namespace the name is free.
    """
    fact = Fact(id=owner, kind="claim", statement=owner, term=term, owner=owner)
    proved = mathlib_oracle.establish(fact)
    assert proved.status is Status.PROVED, proved.provenance.get("lean_reason")
    assert f"\ntheorem Lanky.{owner} " in proved.provenance["lean_source"]


def test_a_claim_over_words_mathlib_reserves_is_proved(mathlib_oracle: LeanOracle) -> None:
    """#38 in Mathlib mode: Mathlib reserves words core Lean does not.

    A claim named ``lemma`` over variables named ``to`` and ``over``, three
    words Mathlib's parser takes as keywords, did not parse in the Mathlib
    dialect, and every attempt failed on it.
    """
    to, over = Var("to"), Var("over")
    term = Forall(((to, Real), (over, Real)), to * over == over * to)
    fact = Fact(id="lemma", kind="claim", statement="lemma", term=term, owner="lemma")
    proved = mathlib_oracle.establish(fact)
    assert proved.status is Status.PROVED, proved.provenance.get("lean_reason")
    assert "\ntheorem Lanky.«lemma» («to» : ℝ) («over» : ℝ) : " in proved.provenance["lean_source"]


_REAL, _COMPLEX, _FINSET, _RFL = Var("Real"), Var("Complex"), Var("Finset"), Var("rfl")


@pytest.mark.parametrize(
    ("owner", "term", "tactic"),
    [
        ("exp_named_Real", Forall(((_REAL, Real),), exp(_REAL) > 0), None),
        (
            "exp_add_named_Real",
            Forall(((_REAL, Real), (y, Real)), exp(_REAL + y) == exp(_REAL) * exp(y)),
            None,
        ),
        (
            "named_Complex",
            Forall(((_COMPLEX, Complex),), _COMPLEX + complex(0, 1) == complex(0, 1) + _COMPLEX),
            None,
        ),
        (
            "log_named_Complex",
            Forall(
                ((_COMPLEX, Real),),
                exp(log(_COMPLEX + complex(0, 1))) == _COMPLEX + complex(0, 1),
            ),
            None,
        ),
        (
            "gauss_named_rfl",
            Forall(((_RFL, Nat),), 2 * Sum(((i, FinType(_RFL + 1)),), i) == _RFL * (_RFL + 1)),
            "obtain ⟨x, rfl⟩ := Int.eq_ofNat_of_zero_le h0\ninduction x with",
        ),
        (
            "gauss_named_Finset",
            Forall(
                ((_FINSET, Nat),),
                2 * Sum(((i, FinType(_FINSET + 1)),), i) == _FINSET * (_FINSET + 1),
            ),
            "obtain ⟨Finset, rfl⟩ := Int.eq_ofNat_of_zero_le h0",
        ),
    ],
    ids=[
        "exp_named_Real",
        "exp_add_named_Real",
        "named_Complex",
        "log_named_Complex",
        "gauss_rfl",
        "gauss_Finset",
    ],
)
def test_names_lean_gives_a_meaning_to_are_kept_apart_in_mathlib(
    mathlib_oracle: LeanOracle, owner: str, term: object, tactic: str | None
) -> None:
    """#43 in Mathlib mode: a variable named ``Real``, ``Complex``, ``Finset`` or ``rfl``.

    After a binder named ``Real``, ``Real.exp`` and the lemma ``Real.exp_add``
    are fields of the variable, and so are ``Complex.I`` and ``Finset.Ico``
    and the lemmas the sum's peel names after one named so; they are named
    from the root, and so are ``Complex.re`` and ``Complex.im`` in the claim
    that a complex logarithm's argument is off the cut (#59). A parameter
    named ``rfl`` that the reduction's induction trades for a natural is
    traded under a fresh name, since the ``rcases`` pattern ``⟨rfl, rfl⟩``
    substitutes twice.
    """
    fact = Fact(id=owner, kind="claim", statement=owner, term=term, owner=owner)
    proved = mathlib_oracle.establish(fact)
    assert proved.status is Status.PROVED, proved.provenance.get("lean_reason")
    if tactic is not None:
        assert proved.provenance["tactic"].startswith(tactic), proved.provenance["tactic"]


#: Lean source that prints every token of the parser's table, one to a line.
_PRINT_TOKENS = """\
open Lean Parser in
#eval show CoreM Unit from do
  for token in (getTokenTable (← getEnv)).findPrefix "" do
    IO.println token
"""


def test_every_word_mathlib_reserves_is_quoted(mathlib_oracle: LeanOracle) -> None:
    """The keyword list has Mathlib's words too, read from the Mathlib this suite runs against."""
    import re

    from lean_interact import Command

    session = mathlib_oracle.session
    response = session.server.run(
        Command(cmd=_PRINT_TOKENS, env=session.environment), timeout=session.timeout
    )
    printed = "\n".join(
        str(item.data)
        for item in response.messages
        if str(getattr(item, "severity", "")).endswith("info")
    )
    reserved = {word for word in printed.split() if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", word)}
    assert {"fun", "lemma", "to", "over"} <= reserved
    assert sorted(word for word in reserved if not lean_identifier(word).startswith("«")) == []


def test_a_false_real_claim_is_not_proved_and_not_refuted(mathlib_oracle: LeanOracle) -> None:
    result = mathlib_oracle.establish(_not_a_theorem.fact())
    assert result.status is Status.ASSUMED
    assert result.provenance["lean_tried"] == len(BASE_TACTICS) + len(MATHLIB_TACTICS)


def test_every_printed_statement_elaborates(mathlib_oracle: LeanOracle) -> None:
    """Lean reading each printed proposition as a ``Prop`` is the printer's type check."""
    terms = [
        gauss.term,
        squares.term,
        exp_add.term,
        complex_exp_add.term,
        divided_back.term,
        _sqrt_of_negative.term,
        Forall(((x, Real), (n, Nat)), x + n // 2 <= x + n),
        Forall(((z, Complex),), Abs(z * complex(1.5, -2)) >= 0),
        Forall(((n, Nat),), Sum(((i, FinType(n)),), i**2, i % 2 == 0) >= 0),
        Forall(((n, Nat), (x, Real)), Sum(((i, Refined(FinType(n), (i > 2,))),), x * i) >= 0),
        Forall(((x, Real),), Abs(Abs(x) - 1) + 0.1 >= 0),
        Forall(((n, Nat),), log(n + 1) >= 0),
        Forall(((z, Complex),), log(Abs(z) + 1) >= 0),
        Forall(((z, Complex),), log(Abs(z)) <= Abs(z)),
        _LITERAL_BOUND,
        _NUMERAL_BODY,
        Forall(((n, Nat),), Sum(((i, FinType(n)),), -2) <= 0),
        _CLOSED_ABS,
        _CLOSED_BODY,
        exp_log_off_the_cut.term,
        root_squared.term,
        _ACROSS_THE_CUT,
        Forall(((z, Complex),), Abs(log(z + 2)) + Abs(sqrt(z)) >= 0),
        Forall(((n, Nat),), Sum(((i, FinType(n)),), log(i + 1j), i % 2 == 0) == 0),
    ]
    for term in terms:
        source = f"example : Prop := {print_lean(term, mathlib=True)}\n"
        closed, detail = mathlib_oracle.session.run(source)
        assert closed, (source, detail)
        # and so does every claim that a complex argument is off the cut (#59)
        for condition in statement_of(term, "t", mathlib=True).side_conditions:
            source = f"example : Prop := {condition.proposition}\n"
            closed, detail = mathlib_oracle.session.run(source)
            assert closed, (source, detail)


def test_floor_division_next_to_a_real_is_integer_division(mathlib_oracle: LeanOracle) -> None:
    """``x + (2 * n + 1) // 2 == x + n`` is true in Python and false read in ``ℝ``.

    Printed without its ascription the floor division would be real division
    of the cast ``2 * n + 1``, which is ``n + 1/2``. The script pinned here
    proves the Python statement by rewriting the integer quotient, which it
    can only find if the print kept it an integer.
    """
    halved = Forall(((x, Real), (n, Nat)), x + (2 * n + 1) // 2 == x + n)
    fact = Fact(id="halved", kind="claim", statement="halved", term=halved)
    mathlib_oracle.tactics[fact.id] = "have h : (2 * n + 1) / 2 = n := by omega\nrw [h]"
    try:
        proved = mathlib_oracle.establish(fact)
    finally:
        mathlib_oracle.tactics.clear()
    assert proved.status is Status.PROVED, proved.provenance.get("lean_reason")
    assert "x + ((2 * n + 1) / 2 : ℤ) = x + n" in proved.provenance["lean_source"]


def test_a_sum_python_refutes_is_not_proved(mathlib_oracle: LeanOracle) -> None:
    """Read over ``Nat``, all four were theorems: ``decide`` and ``omega`` proved the first two."""
    for label, term in (
        ("literal_bound", _LITERAL_BOUND),
        ("numeral_body", _NUMERAL_BODY),
        ("closed_abs", _CLOSED_ABS),
        ("closed_body", _CLOSED_BODY),
    ):
        fact = Fact(id=label, kind="claim", statement=label, term=term)
        result = mathlib_oracle.establish(fact)
        assert result.status is Status.ASSUMED, (label, result.provenance.get("tactic"))
    # and what Python computes is what Lean proves, read over the integers
    for label, term in (
        ("literal_bound_true", Sum(((i, FinType(3)),), i - 1) == 0),
        ("numeral_body_true", Forall(((n, Nat),), Sum(((i, FinType(n)),), 1) == n)),
        ("closed_abs_true", prim.Comparison(Abs(prim.Sum((1, -2))), "==", 1)),
        ("closed_body_true", prim.Comparison(Sum(((i, FinType(3)),), prim.Sum((1, -2))), "==", -3)),
    ):
        fact = Fact(id=label, kind="claim", statement=label, term=term)
        proved = mathlib_oracle.establish(fact)
        assert proved.status is Status.PROVED, (label, proved.provenance.get("lean_reason"))


def test_mathlib_does_not_prove_a_statement_about_its_own_round(
    mathlib_oracle: LeanOracle,
) -> None:
    """#64: ``round(0.5) == 1`` read ``proved lean``, about Mathlib's ``round``.

    The theorem written with Python's ``round`` is ``0 == 1`` now (#63), and
    the free name, which only a term built by hand still holds, is declined.
    """
    fact = Fact(id="free:round", kind="claim", statement="round(0.5) == 1", term=_FREE_ROUND)
    declined = mathlib_oracle.establish(fact)
    assert declined.status is Status.ASSUMED
    assert "mentions round" in declined.provenance["declined"]


def _table(i: object) -> int:
    """A lookup a claim calls, which answers from a term's hash while the claim is read (#80)."""
    return {0: 1}.get(i, 0)


def _misread() -> tuple:
    """#88 and #80: two claims whose term says something else than the annotation."""

    @claim
    def identity(
        n: Nat, f: Fn[Fin[n], Nat]
    ) -> all((f(i) * 0 == 1) | (i is not 0) for i in Fin[n]):  # noqa: F632
        """False at i = 0, where 0 is not 0 is False."""

    @claim
    def through_helper(n: Nat, f: Fn[Fin[n], Nat]) -> all(f(i) * 0 == _table(i) for i in Fin[n]):
        """False at i = 0, where the lookup gives 1."""

    return identity, through_helper


def test_mathlib_is_never_asked_about_a_claim_whose_reading_is_refuted(
    mathlib_oracle: LeanOracle, monkeypatch
) -> None:
    """#91 in Mathlib mode: Lean proves the misread term, and is not asked about the claim."""
    from lanky.check import establish
    from lanky.plugins import registry

    monkeypatch.setattr(registry, "oracles", [mathlib_oracle])
    for stated in _misread():
        proved = mathlib_oracle.establish(stated.fact())
        assert (proved.status, proved.decided_by) == (Status.PROVED, "lean"), stated.__name__
        reading = stated.faithful_fact()
        assert reading.status is Status.REFUTED, reading.provenance
        fact = establish(stated.fact(reading))
        assert (fact.status, fact.decided_by) == (Status.ASSUMED, None)
        assert fact.rests_on == (reading.id,)


def test_a_killed_server_is_started_again_with_mathlib(mathlib_oracle: LeanOracle) -> None:
    """The REPL driver kills a server whose command ran past its timeout.

    The next command starts it again and imports Mathlib first, so a slow
    attempt costs that attempt and not every one after it.
    """
    session = mathlib_oracle.session
    session.server.kill()
    closed, detail = session.run("example (x : ℝ) : Real.exp x > 0 := by positivity\n")
    assert closed, detail


def test_mathlib_shows_real_hypotheses_inconsistent(
    mathlib_project: str | None, mathlib_oracle: LeanOracle, monkeypatch
) -> None:
    """Vacuity is asked of the strongest oracle, and Mathlib's ``linarith`` answers it."""
    from lanky.check import establish

    monkeypatch.setenv("LANKY_LEAN_MATHLIB", mathlib_project)
    fact = establish(_contradictory.fact())
    assert fact.provenance.get("vacuous"), fact.provenance
    assert fact.provenance["vacuous_by"] == "lean"


def test_a_ring_identity_needs_mathlib(
    mathlib_project: str | None, mathlib_oracle: LeanOracle, monkeypatch
) -> None:
    """``(x + y) ** 2`` expanded is tested in core mode and proved in Mathlib mode."""
    from lanky.check import establish

    monkeypatch.delenv("LANKY_LEAN_MATHLIB", raising=False)
    core = establish(binomial.fact())
    assert (core.status, core.decided_by) == (Status.TESTED, "property-test")
    monkeypatch.setenv("LANKY_LEAN_MATHLIB", mathlib_project)
    proved = establish(binomial.fact())
    assert (proved.status, proved.decided_by) == (Status.PROVED, "lean")
    assert proved.provenance["lean_source"].startswith("import Mathlib\n")


def test_the_quickstarts_mathlib_ledger_is_the_one_check_prints(
    mathlib_project: str | None, mathlib_oracle: LeanOracle, monkeypatch, capsys
) -> None:
    """``lanky check examples/gauss.py`` in Mathlib mode proves both rows, as documented."""
    from lanky import cli

    monkeypatch.setenv("LANKY_LEAN_MATHLIB", mathlib_project)
    assert cli.main(["check", str(ROOT / "examples" / "gauss.py")]) == 0
    printed = [line.rstrip() for line in capsys.readouterr().out.splitlines()]
    lines = (ROOT / "docs" / "quickstart.md").read_text(encoding="utf-8").splitlines()
    command = "$ LANKY_LEAN_MATHLIB=~/mathlib uv run lanky check examples/gauss.py"
    at = lines.index(command)
    shown = []
    for line in lines[at + 1 :]:
        if line.startswith(("$ ", "```")):
            break
        shown.append(line.rstrip())
    assert shown == printed
    # each proof rests on its claim's reading, which the draws tested (#91); a
    # statement too long for its column goes on under its row
    rows = [line for line in printed if not line.startswith(" ")]
    assert [line.split()[:3] for line in rows[2:6:2]] == [["proved", "tested", "lean"]] * 2
    assert [line.split()[:3] for line in rows[3:7:2]] == [["tested", "tested", "python"]] * 2


def test_mathlibs_principal_branches_are_pythons_off_the_cut(
    mathlib_oracle: LeanOracle,
) -> None:
    """The conventions the printer relies on, read off the pinned Mathlib (#59).

    ``Complex.log z`` is ``Real.log ‖z‖ + arg z * I``, with the argument in
    ``(-π, π]``, and ``Complex.sqrt z`` is ``z ^ (2⁻¹ : ℂ)``, which away from
    zero is ``exp (log z * 2⁻¹)``, the root of half the argument: ``cmath``'s
    principal branches. On the cut Lean takes the side of ``π``, which
    ``cmath`` takes for a positive zero imaginary part and not for a negative
    one, and its logarithm of zero is ``0``, where ``cmath`` has none.
    """
    source = (
        "example (z : ℂ) : Complex.log z = Real.log ‖z‖ + Complex.arg z * Complex.I := rfl\n"
        "example (z : ℂ) : Complex.arg z ∈ Set.Ioc (-Real.pi) Real.pi := Complex.arg_mem_Ioc z\n"
        "example (z : ℂ) : Complex.sqrt z = z ^ (2⁻¹ : ℂ) := rfl\n"
        "example (z : ℂ) (h : z ≠ 0) : z ^ (2⁻¹ : ℂ) = Complex.exp (Complex.log z * 2⁻¹) :=\n"
        "  Complex.cpow_def_of_ne_zero h _\n"
        "example : Complex.log (-1) = Real.pi * Complex.I := Complex.log_neg_one\n"
        "example : Complex.sqrt (-1) = Complex.I := Complex.sqrt_neg_one\n"
        "example : Complex.log 0 = 0 := Complex.log_zero\n"
    )
    closed, detail = mathlib_oracle.session.run(source)
    assert closed, detail
    assert cmath.log(complex(-1, 0.0)) == pytest.approx(math.pi * 1j)
    assert cmath.log(complex(-1, -0.0)) == pytest.approx(-math.pi * 1j)
    assert cmath.sqrt(complex(-1, -0.0)) == pytest.approx(-1j)


@pytest.mark.parametrize(
    "claim",
    [exp_log_off_the_cut, root_squared, exp_log_above_the_axis, exp_log_of_a_positive],
    ids=lambda claim: claim.__name__,
)
def test_mathlib_proves_a_complex_logarithm_or_root_off_the_cut(
    mathlib_oracle: LeanOracle, claim
) -> None:
    """Printed, and proved once the claim that its argument is off the cut is (#59).

    The file that replays the proof proves that claim first, under a name of
    its own, and the provenance lists it. The last two need the ladder's
    ``simp`` with a discharger: ``Complex.exp_log`` wants the argument
    nonzero, which takes the hypothesis ``y > 0``, or ``positivity``.
    """
    owner = claim.__name__
    fact = Fact(id=owner, kind="claim", statement=owner, term=claim.term, owner=owner)
    proved = mathlib_oracle.establish(fact)
    assert proved.status is Status.PROVED, (
        proved.provenance.get("lean_declined") or proved.provenance.get("lean_reason")
    )
    source = proved.provenance["lean_source"]
    assert source.startswith(
        f"import Mathlib\n\nset_option autoImplicit false in\ntheorem Lanky.{owner}_branch_cut_0 "
    )
    assert f"\ntheorem Lanky.{owner} " in source
    (condition,) = statement_of(claim.term, owner, mathlib=True).side_conditions
    assert proved.provenance["lean_side_conditions"] == [condition.proposition]
    closed, detail = mathlib_oracle.session.run(source.removeprefix("import Mathlib\n\n"))
    assert closed, detail


def test_a_statement_that_may_reach_the_cut_is_declined(mathlib_oracle: LeanOracle) -> None:
    """Lean cannot keep the argument off the cut, so it does not prove the statement (#59).

    ``_ACROSS_THE_CUT`` is false in Python and true in Lean, whose ``ℂ`` has
    no signed zero; the claim that its argument is off the cut is false at
    every positive ``x``. A complex logarithm of zero is undefined in Python.
    """
    for owner, term in (
        ("across", _ACROSS_THE_CUT),
        ("at_zero", Forall(((z, Complex),), exp(log(z)) == z)),
    ):
        fact = Fact(id=owner, kind="claim", statement=owner, term=term, owner=owner)
        result = mathlib_oracle.establish(fact)
        assert result.status is Status.ASSUMED
        declined = result.provenance["lean_declined"]
        assert declined.startswith("Lean could not prove ∀ "), declined
        assert "branch cut" in declined
        assert result.provenance["declined"] == f"lean: {declined}"
        assert "lean_tried" not in result.provenance


@pytest.mark.parametrize(
    "term",
    [
        Forall(((z, Complex),), exp(log(z)) == z, z != 0),
        Forall(((z, Complex),), exp(log(z + 2)) == z + 2, Abs(z) < 1),
        Forall(((x, Real),), sqrt(x + 1j) * sqrt(x + 1j) == x + 1j),
        Exists(((x, Real),), log(x + 0j) == 0),
        Forall(((x, Real), (y, Real)), True, (y != 0) & (log(x + y * 1j) == 0)),
    ],
    ids=["both-sides", "norm-bound", "two-roots", "safe-witness", "previous-conjunct"],
)
def test_a_complex_branch_is_checked_where_it_changes_the_reading(
    mathlib_oracle: LeanOracle, term
) -> None:
    fact = Fact(id="branch", kind="claim", statement="branch", term=term)
    proved = mathlib_oracle.establish(fact)
    assert proved.status is Status.PROVED, proved.provenance
    assert proved.provenance["lean_side_conditions"]
    closed, detail = mathlib_oracle.session.run(
        proved.provenance["lean_source"].removeprefix("import Mathlib\n\n")
    )
    assert closed, detail


def test_safe_witnesses_for_different_operands_cannot_be_combined(
    mathlib_oracle: LeanOracle,
) -> None:
    # The first logarithm can agree at x=1 and the second at x=-1; no x makes
    # both readings defined on the appropriate branch and the predicate true.
    term = Exists(((x, Real),), log(x + 0j) + log(-x + 0j) == 0)
    fact = Fact(id="together", kind="claim", statement="together", term=term)
    result = mathlib_oracle.establish(fact)
    assert result.status is Status.ASSUMED
    assert "could not prove" in result.provenance["lean_declined"]


def test_composition_preserves_an_independent_raw_log_and_checks_literals() -> None:
    term = Forall(((z, Complex),), exp(log(z)) + log(z) == z + log(z))
    conditions = statement_of(term, mathlib=True).side_conditions
    assert len(conditions) == 2
    assert conditions[0].goal == "z ≠ 0"
    assert "Complex.re z" in conditions[1].goal
    for point in (complex(-1, 0.0), complex(-1, -0.0)):
        term = Elementary("exp", Elementary("log", point)) == point
        literal = statement_of(term, mathlib=True)
        assert literal.side_conditions == ()
        assert "Complex.exp (Complex.log" in literal.goal
    with pytest.raises(UnsupportedTerm, match="branch cut"):
        statement_of(Elementary("exp", Elementary("log", 0j)) == 0, mathlib=True)


def test_an_individual_side_tactic_is_audited_and_kept(
    mathlib_oracle: LeanOracle, monkeypatch
) -> None:
    from lanky.oracles import lean

    oracle = LeanOracle(session=mathlib_oracle.session)
    monkeypatch.setattr(lean, "_lean_oracles", lambda: [oracle])
    fact = Fact(id="pinned", kind="claim", statement="pinned", term=root_squared.term)
    lean.use_tactic(fact, "right; simpa using h0", side_condition=0)
    proved = oracle.establish(fact)
    assert proved.status is Status.PROVED, proved.provenance
    assert "  right; simpa using h0" in proved.provenance["lean_source"]
    lean.use_tactic(fact, "native_decide", side_condition=0)
    guarded = oracle.establish(fact)
    assert guarded.status is Status.ASSUMED
    assert "native_decide" in guarded.provenance["tactic_refused"]["reason"]
    with pytest.raises(ValueError, match="zero-based"):
        lean.use_tactic(fact, "trivial", side_condition=-1)


def test_a_pinned_tactic_does_not_skip_the_side_conditions(mathlib_oracle: LeanOracle) -> None:
    """A per-fact tactic proves the statement only after its side conditions (#59).

    ``simp`` proves ``_ACROSS_THE_CUT`` as printed, both sides being one
    ``Complex.log`` in Lean; pinned to the fact, it is still never tried,
    because the claim that the argument is off the cut fails first.
    """
    statement = statement_of(_ACROSS_THE_CUT, "across", mathlib=True)
    closed, detail = mathlib_oracle.session.run(statement.source("simp"))
    assert closed, detail
    oracle = LeanOracle(session=mathlib_oracle.session)
    oracle.tactics["across"] = "simp"
    fact = Fact(id="across", kind="claim", statement="across", term=_ACROSS_THE_CUT)
    result = oracle.establish(fact)
    assert result.status is Status.ASSUMED
    assert result.provenance["lean_declined"].startswith("Lean could not prove ∀ ")


def test_hypotheses_on_the_cut_are_not_shown_inconsistent(mathlib_oracle: LeanOracle) -> None:
    """The vacuity questions carry the side conditions of the guards they ask about (#59).

    ``log(x * complex(-1, -0.0)) != log(x * complex(-1, 0.0))`` holds at every
    positive ``x`` in Python, and is false in Lean, where both sides are one
    ``Complex.log``: ``simp_all`` shows hypotheses with it in them
    inconsistent, and a goal's guard with it in it empty, which would make
    the claim vacuous and fail the check. Neither question is answered.
    """
    unequal = log(x * complex(-1, -0.0)) != log(x * complex(-1, 0.0))
    on_the_cut = log(y * complex(-1, -0.0)) != log(y * complex(-1, 0.0))
    claims = (
        (Forall(((x, Real),), x == 7, (x > 0) & unequal), hypotheses_fact),
        (Forall(((x, Real),), Forall(((y, Real),), y == x, on_the_cut), x > 0), goal_guard_fact),
    )
    for term, question in claims:
        fact = question(Fact(id="c", kind="claim", statement="c", term=term, owner="c"))
        statement = statement_of(fact.term, "c", mathlib=True)
        closed, detail = mathlib_oracle.session.run(statement.source("simp_all"))
        assert closed, detail
        result = mathlib_oracle.establish(fact)
        assert result.status is Status.ASSUMED, fact.kind
        assert result.provenance["lean_declined"].startswith("Lean could not prove ∀ ")


# }}}


# {{{ induction over families, each case closed by a certificate Lean checks


@pytest.mark.parametrize(
    "claim",
    [
        every_order,
        every_order_helmholtz,
        every_order_from_zero,
        telescoping,
        every_order_along_b,
        counting,
        on_the_triangle,
    ],
    ids=lambda claim: claim.__name__,
)
def test_mathlib_proves_a_claim_for_every_order(mathlib_oracle: LeanOracle, claim) -> None:
    """By strong induction on the order, with the step a linear combination Python found.

    ``every_order`` is the claim the sumpy demonstration makes for every
    order; Helmholtz's step needs a multiplier that is not a number, and the
    telescoping sum's needs ``field_simp``. ``every_order_along_b`` is induced
    on its second variable, and its step takes the hypothesis at ``a + 2``,
    which holds there because the first is generalized too; ``counting``'s
    order is a point of ``Fin[n]``, whose bound comes before the later
    variable. ``on_the_triangle`` asks the recurrence only inside ``a + b <=
    p``, and its step takes it where the goal's own guard says so.
    """
    pytest.importorskip("sympy", reason="the search for the certificate is sympy's")
    proved = mathlib_oracle.establish(claim.fact())
    assert proved.status is Status.PROVED, proved.provenance.get("lean_reason")
    tactic = proved.provenance["tactic"]
    assert " using Nat.strong_induction_on with\n" in tactic
    assert "linear_combination (norm := " in tactic
    source = proved.provenance["lean_source"]
    assert source.startswith("import Mathlib\n\n")
    assert "\ntheorem Lanky." in source


def test_lean_checks_the_discovered_centre_and_storage_cases(mathlib_oracle: LeanOracle) -> None:
    """The search gets only every_box's statement and must supply both base certificates."""
    from dataclasses import replace

    from lanky.check import import_path
    from lanky.outline import found_proof

    pytest.importorskip("sympy")
    example = Path(__file__).resolve().parent.parent / "examples" / "every_box.py"
    every_box = import_path(example).every_box
    statement = statement_of(
        every_box.term, "every_box_discovered", mathlib=True, hypotheses=every_box.hypothesis_names
    )
    (script,) = family_induction_scripts(statement)
    closed, detail = mathlib_oracle.session.run(statement.source(script))
    assert closed, detail
    body = found_proof(every_box.fact(), statement, script)["body"]
    assert body[1:5] == [
        "    if a < 2 and a + b == 0:",
        "        yield by(centre_copy, centre)",
        "    elif a < 2:",
        "        yield by(copies, stored)",
    ]
    assert "every_box.conclusion[i, a - 2, b + 2]" in body[-1]
    # The centre and the recurrence leave positive stored orders unconstrained without copies.
    terms = list(statement.hypothesis_terms)
    copies = [name for name, _ in statement.hypotheses].index("copies")
    terms[copies] = None
    assert family_induction_scripts(replace(statement, hypothesis_terms=tuple(terms))) == []


def test_lean_checks_a_certificate_and_refuses_a_wrong_one(mathlib_oracle: LeanOracle) -> None:
    """Python searches and Lean checks: a certificate with one sign wrong is no proof."""
    pytest.importorskip("sympy", reason="the search for the certificate is sympy's")
    from lanky.induction import Use
    from lanky.oracles.lean import family_induction_scripts

    statement = statement_of(every_order.term, "every_order", mathlib=True)
    a, b, k = Var("a"), Var("b"), Var("k")

    def found(sign: int):
        def finder(case):
            if (case.order, case.step) != ("a", 2):
                return None
            if case.name == "base":
                return (Use("h1", (a, b)),)
            return (Use("h2", (k, b)), Use("h0", (k, b), -1), Use("ih", (k, b + 2), sign))

        return finder

    (right,) = family_induction_scripts(statement, found(-1))
    (wrong,) = family_induction_scripts(statement, found(1))
    closed, detail = mathlib_oracle.session.run(statement.source(right))
    assert closed, detail
    closed, detail = mathlib_oracle.session.run(statement.source(wrong))
    assert not closed
    assert "ring" in detail or "linarith" in detail or "failed" in detail


@pytest.mark.parametrize(
    "claim",
    [_lost_sign, _shifted_index, _doubled, _short_base, _short_of_the_triangle],
    ids=lambda claim: claim.__name__,
)
def test_a_claim_for_every_order_from_a_wrong_recurrence_is_not_proved(
    mathlib_oracle: LeanOracle, claim
) -> None:
    """No certificate is found for it, and nothing else in the ladder proves it.

    The recurrence with its sign lost, an index off by one, a coefficient
    doubled, a base that leaves ``R(1)(b)`` unsaid, and a recurrence that
    stops one order short of the triangle's edge.
    """
    from lanky.oracles.lean import family_induction_scripts

    statement = statement_of(claim.term, claim.__name__, mathlib=True)
    assert family_induction_scripts(statement) == []
    result = mathlib_oracle.establish(claim.fact())
    assert result.status is Status.ASSUMED


def test_a_certificate_that_uses_the_claim_where_it_is_proved_is_refused(
    mathlib_oracle: LeanOracle, monkeypatch
) -> None:
    """A hook that hands the induction hypothesis at the order being proved proves nothing.

    lanky's search never proposes that use, and a hook is not trusted to keep
    from it: the hypothesis takes a proof that its order is below the one
    being proved, which ``omega`` cannot give, so Lean refuses every script,
    and the false claim stays unproved however its certificate is written.
    """
    pytest.importorskip("sympy", reason="the search for the certificate is sympy's")
    from lanky.induction import Use
    from lanky.oracles.lean import family_induction_scripts

    a, b, k = Var("a"), Var("b"), Var("k")

    def circular(case):
        if case.name == "base":
            return (Use("h1", (a, b)),)
        return (Use("ih", (k + case.step, b)),)

    statement = statement_of(_lost_sign.term, "_lost_sign", mathlib=True)
    scripts = family_induction_scripts(statement, circular)
    assert scripts
    for script in scripts:
        closed, _detail = mathlib_oracle.session.run(statement.source(script))
        assert not closed, script
    fact = _lost_sign.fact()
    monkeypatch.setitem(mathlib_oracle.certificates, fact.id, circular)
    assert mathlib_oracle.establish(fact).status is Status.ASSUMED


def test_mathlib_proves_a_claim_from_an_order_on(mathlib_oracle: LeanOracle) -> None:
    """The line-Taylor series over ``ℂ``: step 2, a vacuous order 0, a division by the order."""
    pytest.importorskip("sympy", reason="the search for the certificate is sympy's")
    proved = mathlib_oracle.establish(series.fact())
    assert proved.status is Status.PROVED, proved.provenance.get("lean_reason")
    tactic = proved.provenance["tactic"]
    assert "by_cases hbase : n < 2" in tactic
    assert "    · omega" in tactic
    assert mathlib_oracle.establish(_series_lost_sign.fact()).status is Status.ASSUMED


# }}}


# {{{ exchanging finite sums


@pytest.mark.parametrize("claim", [exchanged, factorized, mixed], ids=lambda claim: claim.__name__)
def test_mathlib_exchanges_finite_sums(mathlib_oracle: LeanOracle, claim) -> None:
    """Distributed, the sums in one order, the summands compared: proved for every size."""
    proved = mathlib_oracle.establish(claim.fact())
    assert proved.status is Status.PROVED, proved.provenance.get("lean_reason")
    tactic = proved.provenance["tactic"]
    assert "rw [Finset.sum_comm]" in tactic
    assert "Finset.sum_congr rfl" in tactic


def test_a_factorization_with_its_factors_swapped_is_not_proved(mathlib_oracle: LeanOracle) -> None:
    """No order makes the summands one, and nothing else in the ladder proves it."""
    result = mathlib_oracle.establish(_swapped_factors.fact())
    assert result.status is Status.ASSUMED


# }}}


# {{{ a plugin's parts about reals


def _real_fact(part, status: Status = Status.DECIDED) -> Fact:
    """A plugin's fact whose claim is ``part``, decided by its solver."""
    from lanky.obligations import Obligation

    class Stated:
        def lean_obligation(self):
            return Obligation(parts=(part,), decider="solver")

    return Fact(
        id="postcondition:kernel@1",
        kind="postcondition",
        statement=part.label,
        term=Stated(),
        status=status,
        decided_by="solver",
        where="kernel.py:1",
        owner="kernel",
    )


def _recurrence_part(sign: int = -1):
    """``R[a + 2, b] == sign * R[a, b + 2]``, from what ``R`` stores: ``-R[a - 2, b + 2]``."""
    from lanky.obligations import Hints, Instance, Part

    a, b, R = Var("a"), Var("b"), Var("R")
    table = Fn[Int, Fn[Int, Real]]
    stores = Forall(((a, Int), (b, Int)), R(a)(b) == -R(a - 2)(b + 2), (a >= 2) & (b >= 0))
    return Part(
        "post",
        "R[a + 2, b] == -R[a, b + 2]",
        Forall(
            ((R, table), (a, Int), (b, Int)),
            R(a + 2)(b) == sign * R(a)(b + 2),
            prim.LogicalAnd((stores, a >= 0, b >= 0)),
        ),
        Hints(instances=(Instance(0, (a + 2, b)),)),
        mathlib=True,
    )


def test_mathlib_proves_a_plugins_part_about_reals(mathlib_oracle: LeanOracle) -> None:
    """The equation an array of reals stores, taken at the point, by ``linarith``.

    And the claim with its sign lost is not proved: the instance gives
    ``R (a + 2) b = -R a (b + 2)``, which says nothing of ``R a (b + 2)``.
    """
    proved = mathlib_oracle.establish(_real_fact(_recurrence_part()))
    assert proved.status is Status.PROVED, proved.provenance.get("lean_reason")
    assert proved.provenance["tactic"] == "linarith, with the hypotheses taken at 1 point"
    assert proved.provenance["lean_source"].startswith("import Mathlib\n\n")
    assert proved.provenance["lean_mathlib"]
    wrong = mathlib_oracle.establish(_real_fact(_recurrence_part(sign=1)))
    assert wrong.status is Status.DECIDED


def test_mathlib_applies_a_theorem_a_hypothesis_is(mathlib_oracle: LeanOracle) -> None:
    """The theorem as it was proved, applied with what the plugin bound; the rest is assumption.

    And the theorem applied to a claim it does not give is no proof.
    """
    from lanky.obligations import Application, Hints, Part

    a, b, p, c, D, R = (Var(name) for name in ("a", "b", "p", "c", "D", "R"))
    table = Fn[Nat, Fn[Nat, Real]]
    stored = Forall(((a, Nat), (b, Nat)), c(a)(b) == D(a)(b), (a < 2) & (a + b <= p))
    copies = Forall(((a, Nat), (b, Nat)), R(a)(b) == c(a)(b), (a < 2) & (a + b <= p))
    goal = Forall(((a, Nat), (b, Nat)), R(a)(b) == D(a)(b), (a < 2) & (a + b <= p))
    theorem_term = Forall(
        ((p, Nat), (c, table), (D, table), (R, table)), goal, prim.LogicalAnd((stored, copies))
    )

    def applied(claim):
        return Part(
            "applied",
            "the theorem applied",
            Forall(
                ((p, Nat), (c, table), (R, table)),
                Forall(((D, table),), claim, stored),
                prim.LogicalAnd((theorem_term, copies)),
            ),
            Hints(applications=(Application(0, (("p", p), ("c", c), ("R", R))),)),
            mathlib=True,
        )

    proved = mathlib_oracle.establish(_real_fact(applied(goal)))
    assert proved.status is Status.PROVED, proved.provenance.get("lean_reason")
    assert proved.provenance["tactic"] == "the theorem applied"
    backwards = Forall(((a, Nat), (b, Nat)), D(a)(b) == R(a)(b) + 1, (a < 2) & (a + b <= p))
    wrong = mathlib_oracle.establish(_real_fact(applied(backwards)))
    assert wrong.status is Status.DECIDED


# }}}


def _inverse_mass_contraction(volume: bool):
    """The two tensor contractions in Loopty's advection example."""
    Mi, M, S, w, end, g = (Var(name) for name in ("Mi", "M", "S", "w", "end", "g"))
    a, b, c, t, s, r, k, p, q = (Var(name) for name in "abctsrkpq")
    cells = Fin[n]
    matrix = Fn[cells, cells, Real]

    def summed(body, *points):
        return Sum(tuple((point, cells) for point in points), body)

    entry = summed(Mi[p, c] * M[c, q], c)
    diagonal = Forall(((p, cells),), summed(Mi[p, c] * M[c, p], c) == 1)
    off = Forall(((p, cells), (q, cells)), entry == 0, p != q)
    parameters = [(n, Nat), (Mi, matrix), (M, matrix), (k, cells), (j, cells), (i, cells)]
    if volume:
        parameters.extend(((S, matrix), (w, Fn[cells, cells, cells, Real])))
        weight = summed(M[c, t] * M[b, s] * S[a, r] * w[t, s, r], t, s, r)
        target = summed(summed(Mi[i, a] * S[a, r], a) * w[k, j, r], r)
    else:
        parameters.extend(((end, Fn[cells, Real]), (g, matrix)))
        weight = end[a] * summed(M[c, t] * M[b, s] * g[t, s], t, s)
        target = summed(Mi[i, a] * end[a], a) * g[k, j]
    left = summed(Mi[k, c] * Mi[j, b] * Mi[i, a] * weight, c, b, a)
    return Forall(tuple(parameters), left == target, diagonal & off)


@pytest.mark.parametrize("volume", [True, False], ids=["inverse-mass-inward", "lift-inward"])
def test_mathlib_contracts_each_identity_row_of_the_tensor_operator(mathlib_oracle, volume):
    term = _inverse_mass_contraction(volume)
    fact = Fact(id="inward", kind="claim", statement="inward", term=term)
    result = mathlib_oracle.establish(fact)
    assert result.status is Status.PROVED, result.provenance
    assert "Finset.sum_eq_single" in result.provenance["lean_source"]
    assert "Finset.sum_comm" in result.provenance["lean_source"]


def test_a_single_identity_row_needs_both_entry_hypotheses(mathlib_oracle):
    from lanky.identity_sums import identity_sum_scripts

    A, f, k, p, q, t = (Var(name) for name in ("A", "f", "k", "p", "q", "t"))
    cells = Fin[n]
    binders = ((n, Nat), (A, Fn[cells, cells, Real]), (f, Fn[cells, Real]), (k, cells))
    left = Sum(((t, cells),), A[k, t] * f[t])
    diag = Forall(((p, cells),), A[p, p] == 1)
    off = Forall(((p, cells), (q, cells)), A[p, q] == 0, p != q)
    term = Forall(binders, left == f[k], diag & off)
    fact = Fact(id="single_row", kind="claim", statement="single_row", term=term)
    assert mathlib_oracle.establish(fact).status is Status.PROVED
    assert not identity_sum_scripts(statement_of(Forall(binders, left == f[k], diag), mathlib=True))
    altered = Forall(binders, left == 2 * f[k], diag & off)
    assert not identity_sum_scripts(statement_of(altered, mathlib=True))


def _dense_matrix_action():
    H, G, F, u = (Var(name) for name in ("H", "G", "F", "u"))
    a, b, c, p, q, r, i = (Var(name) for name in "abcpqri")
    rows = (a, b, c)
    cells, cube = Fin[n], Fin[n**3]
    table = Fn[cells, cells, Real]
    row = a + n*b + n**2*c
    decode_row = (row % n, row // n % n, row // n**2)
    decode_col = (i % n, i // n % n, i // n**2)
    dense = H[decode_row[2], decode_col[2]] * G[decode_row[1], decode_col[1]]
    dense *= F[decode_row[0], decode_col[0]] * u[i]
    evaluated = H[c, r] * G[b, q] * F[a, p] * u[p + n*q + n**2*r]
    params = ((n, Nat), (H, table), (G, table), (F, table), (u, Fn[cube, Real]))
    return Forall(
        (*params, *((v, cells) for v in rows)),
        Sum(((i, cube),), dense) == Sum(((p, cells), (q, cells), (r, cells)), evaluated),
    )


def test_mathlib_reindexes_the_complete_dense_matrix_action(mathlib_oracle):
    term = _dense_matrix_action()
    claim = Fact(id="dense_action", kind="claim", statement="dense_action", term=term)
    result = mathlib_oracle.establish(claim)
    assert result.status is Status.PROVED, result.provenance
    assert len(result.provenance["lean_side_conditions"]) == 2
    assert "Finset.sum_nbij'" in result.provenance["lean_source"]


def test_a_digit_outside_the_base_and_an_unrelated_flat_index_are_declined():
    a, b, c, f = (Var(k) for k in "abcf")
    family = Fn[Fin[n], Real]
    bad = a + n*b + n**2*c
    binders = ((n, Nat), (f, family), (a, Fin[n]), (b, Fin[n + 1]), (c, Fin[n]))
    with pytest.raises(UnsupportedTerm, match="outside the domain"):
        statement_of(Forall(binders, f[bad // n % n] == f[bad // n % n]), mathlib=True)
    with pytest.raises(UnsupportedTerm, match="outside the domain"):
        statement_of(Forall(((n, Nat), (f, family), (i, Int)), f[i // n**2] == 0), mathlib=True)

def _guarded_sum(kind):
    f, g, pred = (Var(name) for name in ("f", "g", "pred"))
    a, b = Var("a"), Var("b")
    cells = Fin[n]
    matrix = Fn[cells, cells, Real]
    params = [(n, Nat), (f, matrix), (g, matrix), (pred, Fn[cells, cells, Bool])]
    # Use both forms of a two-axis sum that the printer accepts.
    forward = ((a, cells), (b, cells))
    transposed = ((b, cells), (a, cells))
    if kind == "triangle":
        left = Sum(((a, cells),), Sum(((b, Fin[n-a]),), f[a, b] * g[a, b]))
        right = Sum(((b, cells), (a, Fin[n-b])), f[a, b] * g[a, b])
    elif kind == "filtered-exchange":
        left = Sum(forward, f[a, b], (a + b < n) & pred[a, b])
        right = Sum(transposed, f[a, b], pred[a, b] & (b + a < n))
    elif kind == "partition":
        left = Sum(forward, f[a, b], pred[a, b]) + Sum(forward, f[a, b], ~pred[a, b])
        right = Sum(forward, f[a, b])
    else:
        left = Sum(forward, f[a, b] + g[a, b], pred[a, b])
        right = Sum(forward, f[a, b], pred[a, b]) + Sum(forward, g[a, b], pred[a, b])
    return Forall(tuple(params), left == right)


@pytest.mark.parametrize("kind", ["triangle", "filtered-exchange", "partition", "distribute"])
def test_mathlib_exchanges_dependent_or_filtered_sums(mathlib_oracle, kind):
    from lanky.oracles.lean import domain_sum_scripts

    term = _guarded_sum(kind)
    claim = Fact(id="guarded", kind="claim", statement="guarded", term=term)
    assert domain_sum_scripts(statement_of(term, mathlib=True))
    result = mathlib_oracle.establish(claim)
    assert result.status is Status.PROVED, result.provenance


def test_exchanging_a_triangle_rejects_a_changed_summand(mathlib_oracle):
    from lanky.oracles.lean import domain_sum_scripts

    source = _guarded_sum("triangle")
    current = source.body.right
    shifted = Sum(current.binders, current.body + 1)
    term = Forall(source.binders, source.body.left == shifted)
    statement = statement_of(term, "altered", mathlib=True)
    scripts = domain_sum_scripts(statement)
    assert not any("sum_comm'" in script for script in scripts)
    for script in scripts:
        closed, _detail = mathlib_oracle.session.run(statement.source(script))
        assert not closed
