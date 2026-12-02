"""The two analytic statements have scope and meaning independent of finite sampling."""

from __future__ import annotations

import pytest

from lanky import Complex, Int, Nat, Real, Undecided, Var, claim, has_sum, log, mixed_partial
from lanky.lean import UnsupportedTerm, print_lean, statement_of
from lanky.terms import Sum, evaluate, free_names, free_variables


@claim
def divergent(a: Real) -> has_sum(sum(a + n for n in Nat), a):  # noqa: F821
    """A matching finite prefix gives no certificate of this divergent series."""


def test_series_keeps_integer_indices_and_declines_a_sampled_sum():
    source = print_lean(divergent.term, mathlib=True)
    assert "HasSum (fun n : Nat => let n : Int := Int.ofNat n;" in source
    with pytest.raises(UnsupportedTerm, match="Mathlib"):
        print_lean(divergent.term, mathlib=False)
    with pytest.raises(Undecided, match="finite sample"):
        evaluate(divergent.goal, {"a": 0})
    with pytest.raises(Undecided, match="finite sample"):
        has_sum(0, 0)
    n = Var("n")
    with pytest.raises(ValueError, match="unguarded"):
        has_sum(Sum(((n, Nat),), 1, n > 0), 1)


def test_mixed_partial_binds_the_field_argument_and_checks_both_orders():
    w, z, a, p = (Var(name) for name in ("w", "z", "a", "p"))
    term = mixed_partial(lambda t: log(abs(t + w)), z, a, 2)
    assert free_names(term) == free_variables(term) == {"w", "z", "a"}
    with pytest.raises(ValueError, match="captured value"):
        mixed_partial(lambda w: w + Var("w"), z, a, 2)
    with pytest.raises(Undecided, match="derivative certificate"):
        mixed_partial(lambda t: log(abs(t)), 3j, 1, 2)
    from lanky.terms import Forall

    bad = Forall(((z, Complex), (p, Int)), mixed_partial(lambda t: abs(t), z, p, 0) == 0)
    with pytest.raises(UnsupportedTerm, match="not known to be natural"):
        statement_of(bad, "signed", mathlib=True)
    # A complex-valued field cannot silently be read as a real-valued field.
    with pytest.raises(UnsupportedTerm, match="real-valued"):
        statement_of(Forall(((z, Complex),), mixed_partial(lambda t: t, z, 1, 0) == 0),
                     "complex_value", mathlib=True)
