"""pytential's QBX on the surface: sumpy's line-Taylor coefficients of the 2-D Laplace kernel.

Run it as ``gauss.py`` and ``sumpy_recurrence.py`` are run, where sumpy imports.

``python examples/line_taylor.py``
    Builds sumpy's ``LineTaylorLocalExpansion`` of the 2-D Laplace kernel
    through order ``ORDER``, the expansion pytential's direct QBX evaluates a
    layer potential on its own surface with, and prints each coefficient
    beside the closed form, with what sympy simplifies their difference to.

``uv run lanky check examples/line_taylor.py``
    The ledger. ``line_ode``, the differential equation the kernel solves
    along the line, and ``line_taylor``, the closed form of the coefficients
    for every order, are ``proved`` by Lean where Mathlib is installed (see
    :mod:`lanky.mathlib`). Without it, ``line_taylor`` reads ``assumed``,
    since no sampled family met the coefficient recurrence. Without
    Mathlib, ``line_ode`` is ``decided`` by exact algebra. sumpy's own
    coefficients through ``ORDER`` are ``decided (heuristic)`` by the CAS
    oracle (the ``cas`` extra), or ``tested`` by the property tester, which
    evaluates the same equations exactly, without it.

The mathematics. QBX evaluates a layer potential at a target ``t`` on the
surface through an expansion about a center ``c`` off it. For the 2-D Laplace
kernel ``G(x) = log |x|`` (its factor ``-1/(2 pi)`` is left out) and a source
``s``, the kernel at ``t - s`` is ``G(alpha + tau * beta)`` at ``tau = 1``,
with ``alpha = c - s`` and ``beta = t - c``, and sumpy's line-Taylor expansion
expands it in ``tau``, along the line from the center through the target,
rather than in ``x`` and ``y``: its ``k``-th coefficient is the ``k``-th
derivative in ``tau`` at ``0``, and the expansion divides it by ``k!``.
Read ``alpha`` and ``beta`` as complex numbers, and ``|alpha + tau * beta|``
is the modulus of ``alpha + tau * beta`` at every real ``tau``, so the kernel
along the line is the real part of ``log(alpha + tau * beta)``.

Its coefficients in ``tau`` are ``log(alpha)`` and, for ``n >= 1``, ``a[n] ==
-(-beta / alpha) ** n / n``. The function ``f(tau) = log(alpha + tau * beta)``
solves ``(alpha + tau * beta) * f'(tau) == beta`` (``line_ode``): sympy
differentiates ``f``, which gives ``beta / (alpha + tau * beta)``, and Lean
proves the rest, algebra once ``alpha + tau * beta`` is not zero, which is
``off``. Write ``f`` as the sum of ``a[n] * tau ** n`` and compare the powers
of ``tau`` on the two sides: ``alpha * a[1] == beta`` at ``tau ** 0``, and
``(n + 1) * alpha * a[n + 1] + n * beta * a[n] == 0`` at ``tau ** n`` for ``n
>= 1``. ``line_taylor`` takes these two as hypotheses about any table ``a`` of
complex numbers, and concludes the closed form for every ``n``.

The ``line_kernel_series`` theorem identifies the convergent series for
the real kernel on ``abs(tau * beta / alpha) < 1``, including centers on
the logarithm's branch cut. ``line_coefficient_recurrence`` proves that
those same coefficients satisfy both hypotheses above. The finite row
checks sumpy's own coefficients one order at a time.

The claim's body is its proof, read aloud: "For each n, in order: at n = 1,
by the first term. Otherwise the ODE at n - 1 gives a[n] from a[n - 1], and
it holds by line_taylor at n - 1." ``line_taylor.conclusion[n - 1]`` is the
conclusion at the point before, which the loop has filled in: the
induction. ``ode[n - 1]`` is the ODE at the point ``n - 1``; the guard ``n
>= 1`` comes with ``line_taylor.conclusion.domain``, so in the ``else`` case
``n >= 2`` and ``n - 1`` is inside the domain. The multiplier of the
conclusion at ``n - 1`` is Python's to find (see :mod:`lanky.induction`),
and Lean checks every step. lanky also finds this proof alone, an induction
two orders at a time, so the body is for the reader: it fixes the proof's
shape, and only the multipliers are searched for. ``python`` never runs it.

The third row ties the theorem to sumpy's code. sumpy's ``k``-th
coefficient, divided by ``k!``, is the real part of ``a[k]``, which is
``(a[k] + conj(a[k])) / 2``, written out with the conjugates of ``alpha`` and
``beta``. The CAS oracle simplifies the difference of the two sides of each
of the ``ORDER + 1`` equations to zero.

sumpy, and sympy through it, are imported inside the functions that use them;
neither is a dependency of lanky.
"""

from __future__ import annotations

import functools
import math
import os
from typing import Any

from lanky import by, claim, has_sum, log, real
from lanky.cas import from_sympy
from lanky.check import module_name
from lanky.ledger import Fact, fact_id
from lanky.oracles.lean import decline, use_tactic
from lanky.plugins import registry
from lanky.prelude import Complex, Fn, Nat, Real
from lanky.terms import Comparison, Forall, LogicalAnd, Var

#: The order through which sumpy's coefficients are checked.
ORDER = 6

#: Where comparing the coefficients is taken from: the power series of a
#: function analytic at a point, whose coefficients a linear differential
#: equation relates.
AHLFORS = "L. V. Ahlfors, Complex Analysis, 3rd ed., McGraw-Hill, 1979, chs. 2 and 5"


def log_line(alpha: Any, beta: Any, tau: Any, functions: Any) -> Any:
    """The kernel along the line from the center through the target, as a complex logarithm.

    ``functions`` is the module whose ``log`` is meant, sympy's here.
    """
    return functions.log(alpha + tau * beta)


def _tau_derivative_formula(kernel: Any) -> str:
    """Differentiate once and capture the exact expression as immutable annotation input."""
    import sympy

    a, b = sympy.symbols("alpha beta")
    t = sympy.Symbol("tau", real=True)
    return sympy.srepr(sympy.diff(kernel(a, b, t, sympy), t))


_LOG_LINE_DERIVATIVE = _tau_derivative_formula(log_line)


def log_line_derivative(alpha: Any, beta: Any, tau: Any) -> Any:
    return from_sympy(_LOG_LINE_DERIVATIVE, {"alpha": alpha, "beta": beta, "tau": tau})


@claim
def line_ode(
    alpha: Complex, beta: Complex, tau: Real, off: alpha + tau * beta != 0
) -> (alpha + tau * beta) * log_line_derivative(alpha, beta, tau) == beta:
    """``f(tau) = log(alpha + tau * beta)`` solves ``(alpha + tau * beta) * f'(tau) == beta``.

    Wherever ``alpha + tau * beta`` is not zero, and off the logarithm's
    branch cut, where it is analytic. sympy takes the derivative, ``beta /
    (alpha + tau * beta)``, and what is left is algebra, which lanky proves
    alone. Its series in ``tau`` about ``0``, for ``alpha`` not zero, has
    coefficients that the equation relates by comparing powers of ``tau``
    (Ahlfors, :data:`AHLFORS`): those are the hypotheses of
    :func:`line_taylor`. :func:`line_kernel_series` checks convergence directly.
    """


@claim
def line_taylor(
    alpha: Complex,
    beta: Complex,
    a: Fn[Nat, Complex],
    nonzero: alpha != 0,
    first_term: alpha * a[1] == beta,
    ode: all((n + 1) * alpha * a[n + 1] + n * beta * a[n] == 0 for n in Nat if n >= 1),
) -> all(a[n] == -((-beta / alpha) ** n) / n for n in Nat if n >= 1):
    """The line-Taylor coefficients of ``log(alpha + tau * beta)``, at every order.

    ``first_term`` and ``ode`` are ``line_ode`` read on the coefficients, at
    ``tau ** 0`` and at ``tau ** n``.
    """
    for n in line_taylor.conclusion.domain:
        if n == 1:
            yield by(first_term)
        else:
            assert a[n] == (n - 1) / n * (-beta / alpha) * a[n - 1], by(ode[n - 1])
            yield by(line_taylor.conclusion[n - 1])


# {{{ sumpy's coefficients, through ORDER


class LineTaylor:
    """sumpy's claim that its line-Taylor coefficients of the 2-D Laplace kernel are the log series.

    Built by :func:`expands` from a function that returns the expansion. The
    function runs once, where it is decorated, and the coefficients are read
    off what it returns, in sympy, over the parts ``a0``, ``a1`` of ``alpha``
    and ``b0``, ``b1`` of ``beta``.

    Attributes:
        order: The order through which the coefficients are checked.
        coefficients: sumpy's coefficient of each order, a sympy expression.
    """

    noun = "line-taylor"

    def __init__(self, fn: Any, *, order: int) -> None:
        self.fn = fn
        functools.update_wrapper(self, fn)
        self.order = order
        code = fn.__code__
        self.path, self.line = code.co_filename, code.co_firstlineno
        self.where = f"{os.path.basename(self.path)}:{self.line}"
        self.qualname = getattr(fn, "__qualname__", fn.__name__)
        self.module = module_name(self.path) or fn.__module__
        try:
            expansion = fn()
        except ImportError as exc:
            raise ImportError(
                f"{self.qualname} at {self.where} checks sumpy's own expansion, and sumpy "
                f"is not importable here ({exc}); pip install sumpy"
            ) from exc
        self.coefficients = _read_coefficients(expansion)[: order + 1]

    def statement(self) -> str:
        """``coefficient(k) / k! == re(a[k])`` through the order, in words a reader knows."""
        return (
            f"a0, a1, b0, b1 : Real | a0**2 + a1**2 > 0 |- with alpha = a0 + a1*1j and "
            f"beta = b0 + b1*1j, sumpy's coefficient(0) == log(abs(alpha)) and "
            f"coefficient(k) / k! == re(-(-beta / alpha)**k / k) for 1 <= k <= {self.order}"
        )

    def term(self) -> Forall:
        """The claim as one statement over the parts of ``alpha`` and ``beta``, an equation each."""
        a0, a1, b0, b1 = (Var(name) for name in ("a0", "a1", "b0", "b1"))
        names = {"a0": a0, "a1": a1, "b0": b0, "b1": b1}
        alpha, beta = a0 + a1 * 1j, b0 + b1 * 1j
        # the conjugates, written out, so that a real part is (z + conj(z)) / 2
        alpha_bar, beta_bar = a0 - a1 * 1j, b0 - b1 * 1j
        equations = [Comparison(from_sympy(self.coefficients[0], names), "==", log(abs(alpha)))]
        for k in range(1, len(self.coefficients)):
            sumpy = from_sympy(self.coefficients[k] / math.factorial(k), names)
            series = -((-beta / alpha) ** k + (-beta_bar / alpha_bar) ** k) / (2 * k)
            equations.append(Comparison(sumpy, "==", series))
        return Forall(
            ((a0, Real), (a1, Real), (b0, Real), (b1, Real)),
            LogicalAnd(tuple(equations)),
            a0**2 + a1**2 > 0,
        )

    def fact_id(self) -> str:
        """The id of the claim's one fact."""
        return fact_id(self.noun, self.qualname, module=self.module, line=self.line)

    def facts(self) -> tuple[Fact, ...]:
        """The claim through the order, for the CAS oracle."""
        return (
            Fact(
                id=self.fact_id(),
                kind=self.noun,
                statement=self.statement(),
                term=self.term(),
                provenance={"path": self.path, "line": self.line},
                where=self.where,
                owner=self.qualname,
            ),
        )

    def __call__(self) -> Any:
        """The expansion, built again."""
        return self.fn()

    def __repr__(self) -> str:
        """Print the name and the statement."""
        return f"<{self.noun} {self.__name__}: {self.statement()}>"


def _read_coefficients(expansion: Any) -> list[Any]:
    """sumpy's coefficient of each order, as sympy expressions in ``a0``, ``a1``, ``b0``, ``b1``.

    The expansion is handed sumpy's own symbolic vectors for ``alpha``, the
    center less the source, and ``beta``, the target less the center, as
    pytential hands it the geometry, and ``rscale`` ``1``, which the
    line-Taylor expansion ignores.
    """
    import sympy
    from sumpy.symbolic import make_sym_vector

    avec, bvec = make_sym_vector("a", 2), make_sym_vector("b", 2)
    rows = expansion.coefficients_from_source(expansion.kernel, avec, bvec, rscale=1)
    return [sympy.sympify(row) for row in rows]


class LineTaylorTheory:
    """The facts a :class:`LineTaylor` claims; what a plugin's theory would be."""

    name = "line-taylor"

    def facts(self, obj: Any, /) -> tuple:
        """The claim's facts, or nothing for an object it does not own."""
        return obj.facts() if isinstance(obj, LineTaylor) else ()


# Each import of this file defines the class anew, and a check imports the file
# under a name of its own, so the theory of the latest import replaces that of
# an earlier one, which would not recognize this import's claims.
registry.register_theory(LineTaylorTheory(), replace=True)

#: Why Lean is not asked about the claim through ``ORDER``.
FOR_THE_CAS = (
    "the claim through the order checked is the CAS oracle's, one equation per "
    "coefficient; Lean's is the claim for every order, line_taylor"
)


def expands(*, order: int) -> Any:
    """Claim that the expansion the decorated function returns has the log series as coefficients.

    The function takes no arguments and returns sumpy's line-Taylor
    expansion of the 2-D Laplace kernel. It runs once, where it is
    decorated, and the claim is read off what it returns, through ``order``.
    """

    def decorate(fn: Any) -> LineTaylor:
        claim = LineTaylor(fn, order=order)
        try:
            decline(claim.fact_id(), FOR_THE_CAS)
        except LookupError:  # no Lean oracle registered, so none to keep away
            pass
        return registry.register_object(claim)

    return decorate


@expands(order=ORDER)
def qbx_expansion():
    """sumpy's line-Taylor expansion of the 2-D Laplace kernel, as pytential's QBX takes it."""
    from sumpy.expansion.local import LineTaylorLocalExpansion
    from sumpy.kernel import LaplaceKernel

    return LineTaylorLocalExpansion(LaplaceKernel(2), ORDER)


# }}}


def _line_coefficient(alpha, beta, n):
    """The normalized complex Taylor coefficient at positive order n."""
    return -((-beta / alpha) ** n) / n


@claim
def line_kernel_series(
    alpha: Complex, beta: Complex, tau: Real, nonzero: alpha != 0,
    disk: abs((-beta / alpha) * tau) < 1,
) -> has_sum(
    sum(real(_line_coefficient(alpha, beta, n + 1) * tau ** (n + 1)) for n in Nat),
    log(abs(alpha + tau * beta)) - log(abs(alpha)),
):
    """Every coefficient is part of a convergent expansion throughout the open disk."""


use_tactic(
    line_kernel_series,
    """let w : ℂ := (-beta / alpha) * tau
have hw : ‖w‖ < 1 := by simpa [w] using disk
have hs : HasSum (fun n : ℕ => -(w^n / n)) (Complex.log (1-w)) := by
  simpa using (Complex.hasSum_taylorSeries_neg_log hw).neg
have shifted := (hasSum_nat_add_iff' (f := fun n : ℕ => -(w^n / n)) 1).2 hs
have final : HasSum (fun n : ℕ => -(w^(n+1) / (n+1))) (Complex.log (1-w)) := by
  simpa using shifted
have wn : 1 - w ≠ 0 := by
  intro he
  have eq : w = 1 := (sub_eq_zero.mp he).symm
  simp [eq] at hw
have factor : alpha + (tau : ℂ) * beta = alpha * (1-w) := by
  dsimp [w]
  field_simp
  ring
rw [factor, norm_mul, Real.log_mul (norm_ne_zero_iff.mpr nonzero) (norm_ne_zero_iff.mpr wn)]
rw [add_sub_cancel_left]
convert Complex.reCLM.hasSum final using 1
· funext n
  simp only [Complex.reCLM_apply]
  apply congrArg Complex.re
  dsimp only [w]
  simp only [Int.ofNat_eq_natCast, Int.cast_natCast]
  have idx : ((n : ℤ) + 1).toNat = n + 1 := by omega
  rw [idx]
  simp only [mul_pow, neg_one_mul]
  ring
· simp [Complex.log_re]""",
)


@claim
def line_coefficient_recurrence(alpha: Complex, beta: Complex, nonzero: alpha != 0) -> (
    (alpha * _line_coefficient(alpha, beta, 1) == beta)
    & all(
        (n + 1) * alpha * _line_coefficient(alpha, beta, n + 1)
        + n * beta * _line_coefficient(alpha, beta, n) == 0
        for n in Nat if n >= 1
    )
):
    """The coefficients in the convergent kernel series satisfy both hypotheses of line_taylor."""


use_tactic(
    line_coefficient_recurrence,
    """constructor
· field_simp
· intro n hn hpos
  obtain ⟨k, rfl⟩ := Int.eq_ofNat_of_zero_le hn
  have hk : (k : ℂ) ≠ 0 := by exact_mod_cast (show k ≠ 0 by omega)
  have hsucc : (k : ℂ) + 1 ≠ 0 := by exact_mod_cast (Nat.succ_ne_zero k)
  have idx : ((k : ℤ) + 1).toNat = k + 1 := by omega
  simp only [Int.toNat_natCast, idx]
  push_cast
  rw [pow_succ]
  field_simp
  ring""",
)


# {{{ running it


def main() -> int:
    """Print each coefficient beside the closed form; exit 1 unless every one agrees."""
    import sympy

    a0, a1, b0, b1 = sympy.symbols("a0 a1 b0 b1", real=True)
    swap = dict(zip(sympy.symbols("a0 a1 b0 b1"), (a0, a1, b0, b1), strict=True))
    alpha, beta = a0 + sympy.I * a1, b0 + sympy.I * b1
    point = {a0: sympy.Rational(3, 2), a1: sympy.Rational(-1, 2), b0: sympy.Rational(1, 4), b1: 1}
    rows = [("k", "closed form", "sympy: sumpy's / k! - closed form", "sumpy's / k! at a point")]
    agree = True
    for k, coefficient in enumerate(qbx_expansion.coefficients):
        coefficient = coefficient.xreplace(swap) / math.factorial(k)
        if k == 0:
            closed, shown = sympy.log(sympy.Abs(alpha)), "log|alpha|"
        else:
            closed = sympy.re(sympy.expand_complex(-((-beta / alpha) ** k) / k))
            shown = f"re(-(-beta/alpha)**{k} / {k})"
        difference = sympy.simplify(coefficient - closed)
        agree = agree and difference == 0
        value = float(coefficient.xreplace(point))
        rows.append((str(k), shown, str(difference), f"{value:.6g}"))
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    for index, row in enumerate(rows):
        cells = zip(row, widths, strict=True)
        print("  ".join(cell.ljust(width) for cell, width in cells).rstrip())
        if index == 0:
            print("  ".join("-" * width for width in widths))
    print()
    print(
        "With alpha = a0 + a1*1j the center less the source and beta = b0 + b1*1j the target\n"
        "less the center, sumpy's line-Taylor coefficients of log|x| are the real parts of\n"
        f"the series of log(alpha + tau*beta) through order {qbx_expansion.order}; the point is\n"
        "alpha = 3/2 - 1/2*1j, beta = 1/4 + 1j."
        if agree
        else "Some coefficient is NOT the closed form: see the table."
    )
    print()
    print(
        "`lanky check examples/line_taylor.py` puts it in the ledger: decided through the\n"
        "order by the CAS oracle, and the closed form proved for every order by Lean where\n"
        "Mathlib is installed, as is the differential equation the kernel solves."
    )
    return 0 if agree else 1


if __name__ == "__main__":
    raise SystemExit(main())

# }}}
