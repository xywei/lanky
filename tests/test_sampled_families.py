"""Property draws of scalar-indexed functions are finite observations of one family."""

from __future__ import annotations

import random
from fractions import Fraction

import pytest

from lanky import Complex, Fin, Fn, Nat, Real, claim
from lanky.intervals import ComplexValue
from lanky.terms import Undecided
from lanky.testing import SkipSample, sample_value


def test_both_spellings_observe_one_family_and_counterexample_lists_touched_cells():
    @claim
    def same(f: Fn[Nat, Nat, Real], i: Nat, j: Nat) -> f(i)(j) == f[i, j]:  # noqa: F821
        pass

    assert same.test(n=20) == (True, None)

    @claim
    def false(f: Fn[Nat, Nat, Nat]) -> f[20, 30] == f(20)(30) + 1:  # noqa: F821
        pass

    ok, witness = false.test(n=20)
    assert not ok
    assert isinstance(witness["f"][20][30], int)
    assert list(witness["f"]) == [20]
    assert list(witness["f"][20]) == [30]


def test_sorted_arguments_and_empty_codomain():
    natural = sample_value(Fn[Nat, Fin[3]], random.Random(12), {}, "f")
    with pytest.raises(Undecided, match="outside the domain"):
        natural[-1]
    assert natural[300] == natural(300)

    with pytest.raises(SkipSample, match="empty"):
        sample_value(Fn[Nat, Fin[0]], random.Random(12), {})
    with pytest.raises(SkipSample, match="empty"):
        sample_value(Fn[Nat, Nat & False], random.Random(12), {})


def test_equivalent_exact_complex_indices_share_a_cell():
    f = sample_value(Fn[Complex, Nat], random.Random(2), {})
    assert f(ComplexValue(Fraction(1, 2), 0)) == f(Fraction(1, 2))
    assert f(ComplexValue(Fraction(1, 2), 1)) == f(0.5 + 1j)
    assert len(f.values) == 2
