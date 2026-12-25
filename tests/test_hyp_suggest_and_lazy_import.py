"""Regression tests for #303 (non-tautological suggestions) and #305 (lazy prelude/theory)."""

# ruff: noqa: F821

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import lanky
from lanky import Fin, Nat, Real, abs_, claim
from lanky.diagnostics import suggest_missing_hypotheses


def test_square_positivity_suggests_nonzero_not_goal() -> None:
    """``x * x > 0`` suggests ``x != 0``, never tautological ``x*x > 0``."""

    @claim
    def missing_nonzero(x: Real) -> x * x > 0:
        pass

    suggs = suggest_missing_hypotheses(missing_nonzero)
    exprs = [s.expression for s in suggs]
    assert "x != 0" in exprs
    assert "x*x > 0" not in exprs
    assert all("x*x > 0" not in s.fix for s in suggs)


def test_even_power_and_abs_positivity_suggest_nonzero() -> None:
    """``x**2 > 0`` and ``abs_(x) > 0`` suggest ``x != 0``; ``n * n > 0`` suggests ``n > 0``."""

    @claim
    def sq_pow(x: Real) -> x**2 > 0:
        pass

    @claim
    def abs_pos(x: Real) -> abs_(x) > 0:
        pass

    @claim
    def nat_sq(n: Nat) -> n * n > 0:
        pass

    assert any(s.expression == "x != 0" for s in suggest_missing_hypotheses(sq_pow))
    assert any(s.expression == "x != 0" for s in suggest_missing_hypotheses(abs_pos))
    assert any(s.expression == "n > 0" for s in suggest_missing_hypotheses(nat_sq))
    assert not any(s.expression == "n*n > 0" for s in suggest_missing_hypotheses(nat_sq))


def test_fin_off_by_one_suggests_narrowing_not_tautology() -> None:
    """``i: Fin[n] |- i + 1 < n`` suggests narrowing ``Fin[n]`` -> ``Fin[n - 1]``."""

    @claim
    def off_by_one(n: Nat, i: Fin[n]) -> i + 1 < n:
        pass

    suggs = suggest_missing_hypotheses(off_by_one)
    assert any(
        s.kind == "upper_bound" and s.expression == "i < n - 1" and "Fin[n - 1]" in s.fix
        for s in suggs
    )
    assert not any(s.expression == "i + 1 < n" for s in suggs)


def test_tautological_goal_comparisons_are_suppressed() -> None:
    """Plain goal comparisons without type narrowing must not be echoed as hypotheses."""

    @claim
    def bare_sum_pos(x: Real, y: Real) -> x + y > 0:
        pass

    @claim
    def bare_order(a: Real, b: Real) -> a < b:
        pass

    @claim
    def bare_nonzero(x: Real) -> x + 1 != 0:
        pass

    assert suggest_missing_hypotheses(bare_sum_pos) == []
    assert suggest_missing_hypotheses(bare_order) == []
    assert suggest_missing_hypotheses(bare_nonzero) == []


def test_prelude_and_theory_defer_pymbolic_and_numpy_imports() -> None:
    """Importing prelude sorts and ``claim``/``condition`` must not load pymbolic or numpy."""
    src_dir = str(Path(lanky.__file__).resolve().parent.parent)
    env = {**os.environ, "PYTHONPATH": src_dir}
    code = (
        "import sys\n"
        "from lanky import Bool, Complex, Fin, Fn, Int, Nat, Prop, Real, Sort, claim, condition\n"
        "assert list(Fin[4]) == [0, 1, 2, 3]\n"
        "assert Fin[4] == Fin[4] and str(Fin[4]) == 'Fin(4)'\n"
        "for mod in ('pymbolic', 'numpy', 'lanky.terms', 'lanky.testing'):\n"
        "    assert mod not in sys.modules, f'unexpectedly imported {mod}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
