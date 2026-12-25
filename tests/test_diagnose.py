"""Tests for ``lanky.diagnose``: boundary fuzzing, delta shrinking, and arithmetic-safety checks."""

from __future__ import annotations

import os
import subprocess
import sys
from fractions import Fraction

import pytest

import lanky
import lanky.diagnose as diagnose_mod
import lanky.hpc as hpc
from lanky import (
    ArithSafetyReport,
    ClaimDiagnosis,
    Fin,
    Fn,
    Int,
    Nat,
    Real,
    SafetyObligation,
    arith_safety_obligations,
    check_arith_safety,
    claim,
    diagnose_claim,
    shrink_counterexample,
)

# {{{ 1. Exports and lazy-import layering


def test_public_exports_and_laziness() -> None:
    assert lanky.diagnose is diagnose_mod
    assert lanky.diagnose_claim is diagnose_mod.diagnose_claim
    assert lanky.shrink_counterexample is diagnose_mod.shrink_counterexample
    assert lanky.arith_safety_obligations is diagnose_mod.arith_safety_obligations
    assert lanky.check_arith_safety is diagnose_mod.check_arith_safety
    assert list(diagnose_mod.__all__) == sorted(diagnose_mod.__all__)

    program = (
        "import sys, lanky\n"
        "before = set(sys.modules)\n"
        "from lanky import diagnose_claim, shrink_counterexample, "
        "arith_safety_obligations, check_arith_safety\n"
        "new = sorted(set(sys.modules) - before)\n"
        "assert 'lanky.diagnose' in new, new\n"
        "forbidden = ('lanky.oracles', 'lean_interact', 'sympy')\n"
        "assert not [m for m in new if m.startswith(forbidden)], new\n"
        "print('ok')\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", program], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "ok"


def test_non_claim_inputs_raise_type_error() -> None:
    def plain(x: int) -> int:
        return x

    for fn in (diagnose_claim, arith_safety_obligations, check_arith_safety):
        with pytest.raises(TypeError, match="expected a @claim"):
            fn(plain)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="expected a @claim"):
        shrink_counterexample(plain, {"x": 1})  # type: ignore[arg-type]


# }}}


# {{{ 2. Adversarial boundary fuzzing


def test_boundary_fuzzer_catches_nat_underflow_at_zero() -> None:
    @claim
    def bad_underflow(m: Nat) -> 2 * m - 1 >= 0:
        """Missing m >= 1 guard causes underflow at m = 0."""

    diag = diagnose_claim(bad_underflow)
    assert isinstance(diag, ClaimDiagnosis)
    assert diag.status == "COUNTEREXAMPLE_FOUND"
    assert diag.minimal_witness == {"m": 0}
    assert diag.violated_subexpr is not None
    assert diag.violated_subexpr.operator == ">="
    assert diag.violated_subexpr.lhs_value == -1
    assert diag.violated_subexpr.rhs_value == 0
    assert "m=0" in diag.summary
    assert "-1" in diag.summary


def test_boundary_fuzzer_catches_negative_real_missing_guard() -> None:
    @claim
    def missing_pos_guard(param: Real, non_zero: param != 0) -> param > 0:
        """Expects param > 0 but only guards param != 0."""

    diag = diagnose_claim(missing_pos_guard)
    assert diag.status == "COUNTEREXAMPLE_FOUND"
    assert diag.minimal_witness is not None
    assert diag.minimal_witness["param"] == Fraction(-1)
    assert diag.violated_subexpr is not None
    assert diag.violated_subexpr.operator == ">"
    assert diag.violated_subexpr.lhs_value == Fraction(-1)
    assert diag.violated_subexpr.rhs_value == 0


def test_boundary_fuzzer_catches_empty_range_lo_eq_hi_and_empty_fin() -> None:
    @claim
    def empty_range_bug(lo: Nat, hi: Nat, ordered: lo <= hi) -> hi - lo >= 1:
        """Fails on empty range lo == hi."""

    diag = diagnose_claim(empty_range_bug)
    assert diag.status == "COUNTEREXAMPLE_FOUND"
    assert diag.minimal_witness == {"lo": 0, "hi": 0}
    assert diag.violated_subexpr is not None
    assert diag.violated_subexpr.lhs_value == 0
    assert diag.violated_subexpr.rhs_value == 1

    @claim
    def empty_array_bug(n: Nat, a: Fn[Fin[n], Nat]) -> n >= 1:
        """Assumes array is non-empty without hypothesis."""

    diag_arr = diagnose_claim(empty_array_bug)
    assert diag_arr.status == "COUNTEREXAMPLE_FOUND"
    assert diag_arr.minimal_witness == {"n": 0, "a": []}


def test_boundary_fuzzer_catches_int32_overflow_boundary() -> None:
    @claim
    def i32_plus_one(x: Nat, fits: x <= 2**31 - 1) -> x + 1 <= 2**31 - 1:
        """Off-by-one int32 overflow at x = 2^31 - 1."""

    diag = diagnose_claim(i32_plus_one)
    assert diag.status == "COUNTEREXAMPLE_FOUND"
    assert diag.minimal_witness == {"x": 2**31 - 1}
    assert diag.violated_subexpr is not None
    assert diag.violated_subexpr.lhs_value == 2**31
    assert diag.violated_subexpr.rhs_value == 2**31 - 1


def test_diagnose_claim_statuses_no_counterexample_and_unsatisfiable() -> None:
    @claim
    def valid_identity(n: Nat) -> n + 0 == n:
        """Trivially holds."""

    ok_diag = diagnose_claim(valid_identity, max_trials=40)
    assert ok_diag.status == "NO_COUNTEREXAMPLE_FOUND"
    assert ok_diag.minimal_witness is None
    assert ok_diag.violated_subexpr is None
    assert ok_diag.valid_trials > 0

    @claim
    def impossible(n: Nat, h1: n > 5, h2: n < 3) -> n == 4:
        """Unsatisfiable hypotheses."""

    unsat_diag = diagnose_claim(impossible, max_trials=40)
    assert unsat_diag.status == "HYPOTHESIS_UNSATISFIABLE"
    assert unsat_diag.minimal_witness is None
    assert unsat_diag.valid_trials == 0


# }}}


# {{{ 3. Delta counterexample shrinker


def test_shrink_counterexample_reduces_large_nat_to_zero_and_exact_threshold() -> None:
    @claim
    def eq_42(m: Nat) -> m == 42:
        """Fails for every m != 42."""

    shrunk = shrink_counterexample(eq_42, {"m": 47})
    assert shrunk == {"m": 0}

    @claim
    def lt_10(m: Nat) -> m < 10:
        """Fails for every m >= 10."""

    shrunk_threshold = shrink_counterexample(lt_10, {"m": 47})
    assert shrunk_threshold == {"m": 10}

    shrunk_huge = shrink_counterexample(lt_10, {"m": 10**7})
    assert shrunk_huge == {"m": 10}


def test_shrink_counterexample_coupled_pair_and_signed_ints() -> None:
    @claim
    def bad_gap(lo: Nat, hi: Nat, h: lo < hi) -> hi - lo >= 2:
        """Fails whenever hi == lo + 1."""

    shrunk = shrink_counterexample(bad_gap, {"lo": 50, "hi": 51})
    assert shrunk == {"lo": 0, "hi": 1}

    @claim
    def bad_abs_bound(x: Int) -> x * x < 9:
        """Fails for |x| >= 3; prefers positive +3 over -3."""

    shrunk_signed = shrink_counterexample(bad_abs_bound, {"x": -100})
    assert shrunk_signed == {"x": 3}


def test_shrink_counterexample_array_length_and_entries() -> None:
    @claim
    def all_positive(n: Nat, a: Fn[Fin[n], Nat]) -> all(a(i) > 0 for i in Fin[n]):
        """Fails if any entry is 0."""

    shrunk = shrink_counterexample(all_positive, {"n": 5, "a": [9, 8, 0, 6, 5]})
    assert shrunk == {"n": 1, "a": [0]}

    diag = diagnose_claim(all_positive)
    assert diag.status == "COUNTEREXAMPLE_FOUND"
    assert diag.minimal_witness == {"n": 1, "a": [0]}
    assert diag.violated_subexpr is not None
    assert diag.violated_subexpr.operator == ">"
    assert diag.violated_subexpr.lhs_value == 0
    assert diag.violated_subexpr.rhs_value == 0
    assert diag.violated_subexpr.point == {"i": 0}
    assert "i=0" in diag.summary


def test_shrink_counterexample_rejects_non_counterexample() -> None:
    @claim
    def always_true(m: Nat) -> m >= 0:
        """Always holds."""

    with pytest.raises(ValueError, match="not a counterexample"):
        shrink_counterexample(always_true, {"m": 5})


# }}}


# {{{ 4. Subexpression failure attribution


def test_subexpression_attribution_pinpoints_exact_failing_conjunct() -> None:
    @claim
    def multi_conjunct(m: Nat) -> (m >= 0) & (2 * m - 1 >= 0) & (m < 100):
        """Second conjunct fails at m = 0 while first and third hold."""

    diag = diagnose_claim(multi_conjunct)
    assert diag.status == "COUNTEREXAMPLE_FOUND"
    assert diag.minimal_witness == {"m": 0}
    assert diag.violated_subexpr is not None
    assert diag.violated_subexpr.operator == ">="
    assert diag.violated_subexpr.lhs_expr == "2*m - 1"
    assert diag.violated_subexpr.rhs_expr == "0"
    assert diag.violated_subexpr.lhs_value == -1
    assert diag.violated_subexpr.rhs_value == 0


# }}}


# {{{ 5. Automatic arithmetic-safety obligation synthesis


def test_arith_safety_catches_nat_underflow_div_zero_and_index_oob() -> None:
    @claim
    def buggy_nat_sub(m: Nat) -> 2 * m - 1 >= 0:
        """Unguarded Nat subtraction."""

    r_sub = check_arith_safety(buggy_nat_sub)
    assert isinstance(r_sub, ArithSafetyReport)
    assert not r_sub.ok
    assert r_sub.num_hazards == 1
    ob_sub = r_sub.violations[0]
    assert isinstance(ob_sub, SafetyObligation)
    assert ob_sub.kind == "nat_underflow"
    assert ob_sub.status == "VIOLATED"
    assert ob_sub.witness == {"m": 0}

    @claim
    def buggy_div(a: Nat, b: Nat) -> a // b <= a:
        """Unguarded floor division."""

    r_div = check_arith_safety(buggy_div)
    assert not r_div.ok
    assert any(
        v.kind == "div_by_zero" and v.witness and v.witness["b"] == 0
        for v in r_div.violations
    )

    @claim
    def buggy_mod_in_hyp(a: Nat, b: Nat, h: a % b == 0) -> a >= 0:
        """Unguarded modulo inside a hypothesis."""

    r_mod = check_arith_safety(buggy_mod_in_hyp)
    assert not r_mod.ok
    assert any(
        v.kind == "div_by_zero" and v.witness and v.witness["b"] == 0
        for v in r_mod.violations
    )

    @claim
    def buggy_oob(n: Nat, f: Fn[Fin[n], Nat], i: Nat) -> f(i) >= 0:
        """Unguarded Fin[n] array index."""

    r_oob = check_arith_safety(buggy_oob)
    assert not r_oob.ok
    assert any(
        v.kind == "index_oob" and v.witness == {"n": 0, "f": [], "i": 0}
        for v in r_oob.violations
    )

    @claim
    def buggy_off_by_one(n: Nat, f: Fn[Fin[n], Nat]) -> all(f(i + 1) >= 0 for i in Fin[n]):
        """Off-by-one array access i + 1 on Fin[n]."""

    r_off = check_arith_safety(buggy_off_by_one)
    assert not r_off.ok
    assert any(
        v.kind == "index_oob" and v.witness == {"n": 1, "f": [0], "i": 0}
        for v in r_off.violations
    )


def test_arith_safety_passes_guarded_claims_and_ignores_signed_int_sub() -> None:
    @claim
    def guarded_all(
        n: Nat,
        b: Nat,
        f: Fn[Fin[n + 1], Nat],
        pos_n: n >= 1,
        pos_b: b > 0,
    ) -> (2 * n - 1 >= 1) & (n // b <= n) & all(f(i + 1) >= 0 for i in Fin[n]):
        """Every subtraction, division, and array index is properly guarded."""

    obs = arith_safety_obligations(guarded_all)
    kinds = {ob.kind for ob in obs}
    assert kinds == {"nat_underflow", "div_by_zero", "index_oob"}
    assert all(ob.status == "UNCHECKED" for ob in obs)

    report = check_arith_safety(guarded_all, max_trials=60)
    assert report.ok, report.violations
    assert report.num_hazards == 0
    assert report.unguarded_hazards == []

    @claim
    def signed_difference(a: Int, b: Int) -> (a - b) + b == a:
        """Signed Int subtraction is not a Nat underflow hazard."""

    assert arith_safety_obligations(signed_difference) == []
    assert check_arith_safety(signed_difference).ok


# }}}


# {{{ 6. Self-check on merged lanky.hpc library


SAFE_HPC_CLAIMS = (
    hpc.exclusive_scan_monotone,
    hpc.exclusive_scan_matches_total,
    hpc.csr_range_in_bounds,
    hpc.triangular_pack_bijection,
    hpc.triangular_pack_surjective,
    hpc.tiled_remainder_coverage,
    hpc.linear_stride_in_bounds,
    hpc.linear_stride_3d_in_bounds,
    hpc.i32_overflow_guard,
    hpc.i32_overflow_guard_3d,
    hpc.karras_internal_node_count,
    hpc.karras_internal_node_count_by_splits,
    hpc.karras_split_in_range,
    hpc.colleague_symmetry_1d,
    hpc.colleague_symmetry_3d,
    hpc.parent_colleague_covers_child_colleagues,
    hpc.parent_colleague_covers_child_colleagues_3d,
    hpc.octree_dfs_stack_depth_bound,
    hpc.octree_dfs_stack_depth_bound_3d,
    hpc.mac_separation_monotone,
    hpc.mac_squared_separation_monotone,
)


@pytest.mark.parametrize("entry", SAFE_HPC_CLAIMS, ids=lambda c: c.__name__)
def test_hpc_claims_pass_arith_safety_with_zero_unguarded_hazards(entry) -> None:
    report = check_arith_safety(entry, max_trials=40)
    assert report.ok, f"{entry.__name__} failed: {report.violations}"
    assert report.num_hazards == 0


def test_verify_lean_gracefully_falls_back_when_lean_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    report = check_arith_safety(hpc.karras_internal_node_count, verify_lean=True, max_trials=30)
    assert report.ok
    assert len(report.obligations) == 2
    assert all(ob.status == "SAFE" for ob in report.obligations)


# }}}


# {{{ 7. Live core Lean 4 verification on synthesized safety obligations


@pytest.fixture(scope="module")
def core_lean_ready() -> None:
    """Ensure core Lean 4 is available, or skip unless LANKY_LEAN_TEST_REQUIRED is set."""

    def without(reason: str) -> None:
        if os.environ.get("LANKY_LEAN_TEST_REQUIRED"):
            pytest.fail(f"LANKY_LEAN_TEST_REQUIRED is set, but {reason}", pytrace=False)
        pytest.skip(reason)

    pytest.importorskip("lean_interact", reason="the Lean oracle needs lean-interact")
    if os.environ.get("LANKY_LEAN_DISABLE"):
        without("the Lean oracle is disabled by LANKY_LEAN_DISABLE")
    from lanky.oracles.lean import LeanOracle

    oracle = LeanOracle(timeout=float(os.environ.get("LANKY_LEAN_TEST_TIMEOUT", "120")))
    available, reason = oracle.availability()
    if not available:
        without(f"no Lean oracle here: {reason}")
    if not oracle.session.start():
        without(f"the Lean REPL could not be built: {oracle.session.error}")
    oracle.session.close()


def test_live_lean_proves_synthesized_safety_obligations(core_lean_ready: None) -> None:
    """Core Lean 4 kernel-proves synthesized Nat-underflow, div-by-zero, and OOB obligations."""
    r_karras = check_arith_safety(hpc.karras_internal_node_count, verify_lean=True, max_trials=30)
    assert r_karras.ok
    assert len(r_karras.obligations) == 2
    assert all(ob.status == "PROVED" for ob in r_karras.obligations), r_karras.obligations

    r_tiled = check_arith_safety(hpc.tiled_remainder_coverage, verify_lean=True, max_trials=30)
    assert r_tiled.ok
    assert any(ob.kind == "div_by_zero" and ob.status == "PROVED" for ob in r_tiled.obligations)
    assert any(ob.kind == "nat_underflow" and ob.status == "PROVED" for ob in r_tiled.obligations)

    r_scan = check_arith_safety(hpc.exclusive_scan_monotone, verify_lean=True, max_trials=30)
    assert r_scan.ok
    assert len(r_scan.obligations) >= 4
    assert all(ob.status == "PROVED" for ob in r_scan.obligations), r_scan.obligations


# }}}
