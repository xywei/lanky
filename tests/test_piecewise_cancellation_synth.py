"""Tests for Wave W3: Certified Piecewise Cancellation-Free Synthesis.

Covers:
1. ``already-safe`` 1-branch fast path with ``Interval`` domains and ``CondBoundCert``.
2. All standard cancellation-avoiding rewrite families:
   * Difference of squares (``a^2 - b^2 -> (a - b) * (a + b)``),
   * Reciprocal difference (``1/a - 1/b -> (b - a) / (a * b)``),
   * Square-root rationalization (``sqrt(a + b) - sqrt(a) -> b / (sqrt(a + b) + sqrt(a))``),
   * Half-angle trig (``1 - cos(x) -> 2 * sin(x / 2)^2``) near ``0``,
   * ``exp(x) - 1 -> expm1(x)`` and ``log(1 + x) -> log1p(x)`` near ``0``.
3. Custom barycentric-Lagrange derivative near-node rule (``|t - x_j| < 1e-2 -> l @ D``)
   recovering ``> 8`` digits of accuracy.
4. Guarded ``TermIR`` branch tree (``GuardedIf`` / ``GuardedBranch``), concrete float64
   evaluation, JSON serde round-trip, deterministic digests, and honest evidence tiers.
5. Live Lean 4 replay via ``lanky.backends.lean.replay_proof_ir`` + bare ``lean`` CLI
   compilation (``rc=0``, zero ``sorry``, zero custom axioms).
6. Architectural invariants: zero Lean leakage outside ``backends/lean/``, lazy exports,
   LOC ratchet (``_piecewise_synth.py < 700 LOC``, every file ``< 1,000 LOC``), and
   ``< 5 ms`` cold imports for ``lanky.ir`` and ``lanky.proof_ir``.
"""

from __future__ import annotations

import ast
import json
import math
import os
import shutil
import subprocess
import sys
from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path

import pytest

import lanky
from lanky.backends.lean import LeanSession, UnsupportedTerm, replay_proof_ir
from lanky.diagnose import (
    CondBoundCert,
    GuardedBranch,
    GuardedIf,
    PiecewiseBranch,
    PiecewiseProofBundle,
    PiecewiseSafeTerm,
    PiecewiseSynthesisResult,
    synthesize_safe_piecewise,
)
from lanky.egraph import PatNode, PatVar, RewriteRule
from lanky.functions import cos, sin
from lanky.intervals import Interval
from lanky.ir import Call, Quotient, Var, exp, log, sqrt, structurally_equal
from lanky.proof_ir import CaseSplit, EvidenceTier

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
SRC_ROOT = SRC_DIR / "lanky"
ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}


def _assert_clean_lean_source(source: str) -> None:
    assert "set_option autoImplicit false in" in source
    assert "#print axioms _root_.Lanky." in source
    for forbidden in ("sorry", "admit", "native_decide", "axiom "):
        assert forbidden not in source, f"forbidden token {forbidden!r} found in:\n{source}"


def _assert_clean_axioms_output(stdout: str, expected_min: int = 1) -> None:
    lines = [ln.strip() for ln in stdout.splitlines() if "depends on axioms:" in ln]
    assert len(lines) >= expected_min, f"expected >= {expected_min} axiom lines, got:\n{stdout}"
    for ln in lines:
        assert "sorryAx" not in ln, f"unexpected sorryAx in: {ln}"
        start = ln.find("[")
        end = ln.rfind("]")
        if start != -1 and end != -1:
            axioms = {a.strip() for a in ln[start + 1 : end].split(",") if a.strip()}
            assert axioms <= ALLOWED_AXIOMS, f"non-standard axioms in {ln}: {axioms}"


@pytest.fixture(scope="module")
def mathlib_session(mathlib_project: str | None) -> Iterator[tuple[object, str]]:
    if os.environ.get("LANKY_LEAN_DISABLE"):
        pytest.skip("the Lean oracle is disabled by LANKY_LEAN_DISABLE")
    mathlib_root = (mathlib_project or os.environ.get("LANKY_LEAN_MATHLIB", "")).strip()
    if not mathlib_root or not Path(mathlib_root).is_dir():
        pytest.skip("LANKY_LEAN_MATHLIB is not configured")
    session = LeanSession(
        timeout=float(os.environ.get("LANKY_LEAN_TEST_TIMEOUT", "120")),
        mathlib=mathlib_root,
    )
    if not session.ready():
        pytest.skip(f"Mathlib Lean REPL could not be started: {session.error}")
    yield session, mathlib_root
    session.close()


# {{{ 1. Already-safe fast path & core synthesis families


def test_already_safe_returns_trivial_one_branch_with_interval_domain() -> None:
    """Well-conditioned expressions short-circuit cleanly with ``status='already-safe'``."""
    a, b = Var("a"), Var("b")
    res = synthesize_safe_piecewise(
        a - b,
        {"a": Interval(Fraction(10), Fraction(12)), "b": Interval(Fraction(1), Fraction(2))},
        max_cond=Fraction(100),
    )
    assert isinstance(res, PiecewiseSynthesisResult)
    assert isinstance(res.piecewise, PiecewiseSafeTerm)
    assert res.status == "already-safe"
    assert res.is_safe
    assert len(res.branches) == 1
    assert isinstance(res.guard_tree, GuardedBranch)
    assert res.guard_thresholds == {}
    assert not res.branches[0].rewritten
    assert res.branches[0].equiv_cert is None
    assert isinstance(res.branches[0].cond_after, CondBoundCert)
    assert res.branches[0].cond_after.cancellation_free
    assert res.evidence_tier == EvidenceTier.INTERVAL_PROVED.value
    assert res.digits_recovered == 0.0
    assert res.evaluate({"a": 11.0, "b": 1.5}) == pytest.approx(9.5)

    # JSON serde round-trip & digest determinism
    rt = PiecewiseSynthesisResult.from_dict(json.loads(json.dumps(res.to_dict(), sort_keys=True)))
    assert rt == res
    assert rt.digest() == res.digest()


def test_synthesize_difference_of_squares_and_reciprocal_difference() -> None:
    """Synthesizes guarded Sterbenz-safe branches for ``a^2 - b^2`` and ``1/a - 1/b``."""
    a, b = Var("a"), Var("b")

    # 1. Difference of squares: a^2 - b^2 on a in [1, 3], b = 1
    res_sq = synthesize_safe_piecewise(
        a**2 - b**2,
        {"a": Interval(Fraction(1), Fraction(3)), "b": Fraction(1)},
        max_cond=Fraction(100),
        max_splits=8,
    )
    assert res_sq.status == "synthesized"
    assert res_sq.is_safe
    assert len(res_sq.branches) == 2
    assert isinstance(res_sq.guard_tree, GuardedIf)
    assert "a" in res_sq.guard_thresholds
    assert isinstance(res_sq.proof_bundle.proof_tree, CaseSplit)
    assert res_sq.evidence_tier == EvidenceTier.EGRAPH_PROVED.value

    near_b = res_sq.select_branch({"a": Fraction(100001, 100000), "b": Fraction(1)})
    far_b = res_sq.select_branch({"a": Fraction(5, 2), "b": Fraction(1)})
    assert near_b.rewritten
    assert near_b.sterbenz_exact
    assert near_b.equiv_cert is not None
    assert near_b.equiv_cert.evidence_tier == EvidenceTier.EGRAPH_PROVED.value
    assert "ring.diff_of_squares" in near_b.lemmas_used
    assert not far_b.rewritten
    assert far_b.cond_after.cancellation_free
    assert res_sq.evaluate({"a": 1.0 + 1e-8, "b": 1.0}) == pytest.approx(2e-8 + 1e-16, rel=1e-7)
    assert res_sq.evaluate({"a": 2.5, "b": 1.0}) == pytest.approx(5.25)

    # All-canceling narrow box recovers > 5 digits
    narrow_sq = synthesize_safe_piecewise(
        a**2 - b**2,
        {"a": (Fraction(1000001, 1000000), Fraction(1000002, 1000000)), "b": Fraction(1)},
        max_cond=Fraction(100),
    )
    assert narrow_sq.status == "synthesized"
    assert narrow_sq.digits_recovered >= 5.5

    # 2. Reciprocal difference: 1/a - 1/b on a in [1, 3], b = 1
    res_inv = synthesize_safe_piecewise(
        Quotient(1, a) - Quotient(1, b),
        {"a": (Fraction(1), Fraction(3)), "b": Fraction(1)},
        max_cond=Fraction(100),
        max_splits=8,
    )
    assert res_inv.status == "synthesized"
    assert len(res_inv.branches) == 2
    assert isinstance(res_inv.guard_tree, GuardedIf)
    near_inv = res_inv.select_branch({"a": Fraction(100001, 100000), "b": Fraction(1)})
    far_inv = res_inv.select_branch({"a": Fraction(5, 2), "b": Fraction(1)})
    assert near_inv.rewritten and near_inv.sterbenz_exact
    assert "field.inv_diff" in near_inv.lemmas_used
    assert not far_inv.rewritten
    assert res_inv.evaluate({"a": 1.0 + 1e-8, "b": 1.0}) == pytest.approx(
        -1e-8 / (1.0 + 1e-8), rel=1e-7
    )
    assert res_inv.evaluate({"a": 2.5, "b": 1.0}) == pytest.approx(-0.6)


def test_synthesize_sqrt_rationalization_and_one_minus_cos() -> None:
    """Synthesizes ``sqrt(a+b) - sqrt(a)`` and ``1 - cos(x)`` near ``0`` with full recovery."""
    a, b, x = Var("a"), Var("b"), Var("x")

    # 1. sqrt(a + b) - sqrt(a) -> b / (sqrt(a + b) + sqrt(a))
    res_sq = synthesize_safe_piecewise(
        sqrt(a + b) - sqrt(a),
        {"a": Fraction(1), "b": (Fraction(1, 10**8), Fraction(10))},
        max_cond=Fraction(100),
        max_splits=8,
    )
    assert res_sq.status == "synthesized"
    assert len(res_sq.branches) == 2
    assert isinstance(res_sq.guard_tree, GuardedIf)
    assert res_sq.digits_recovered >= 6.0
    near_sq = res_sq.select_branch({"a": Fraction(1), "b": Fraction(1, 10**8)})
    far_sq = res_sq.select_branch({"a": Fraction(1), "b": Fraction(5)})
    assert near_sq.rewritten
    assert near_sq.cond_after.cancellation_free
    assert {"real.sqrt_add_rationalize", "real.sqrt_diff_rationalize"} & set(near_sq.lemmas_used)
    assert not far_sq.rewritten
    # Full precision at b = 1e-8 (exact ~ 0.5e-8 - 0.125e-16)
    val_sq = res_sq.evaluate({"a": 1.0, "b": 1e-8})
    assert val_sq == pytest.approx(5e-9, rel=1e-7)

    # 2. 1 - cos(x) -> 2 * sin(x / 2)^2 near 0
    res_cos = synthesize_safe_piecewise(
        1 - cos(x),
        {"x": (Fraction(1, 10**6), Fraction(2))},
        max_cond=Fraction(100),
        max_splits=8,
    )
    assert res_cos.status == "synthesized"
    assert len(res_cos.branches) == 2
    assert isinstance(res_cos.guard_tree, GuardedIf)
    assert math.isinf(res_cos.digits_recovered) or res_cos.digits_recovered > 8.0
    near_cos = res_cos.select_branch({"x": Fraction(1, 10**6)})
    far_cos = res_cos.select_branch({"x": Fraction(1)})
    assert near_cos.rewritten
    assert structurally_equal(near_cos.term, 2 * sin(x / 2) ** 2)
    assert "trig.one_minus_cos_half_angle" in near_cos.lemmas_used
    assert not far_cos.rewritten
    # At x = 1e-7, naive 1 - cos(x) == 0.0 in float64, while synthesized gives 5e-15!
    assert res_cos.evaluate({"x": 1e-7}) == pytest.approx(5e-15, rel=1e-12)
    assert res_cos.evaluate({"x": 1.5}) == pytest.approx(1.0 - math.cos(1.5), rel=1e-12)


def test_synthesize_expm1_and_log1p_near_zero() -> None:
    """Synthesizes guarded ``expm1(x)`` and ``log1p(x)`` near ``x = 0`` and rejects bad domains."""
    x = Var("x")

    # 1. exp(x) - 1 -> expm1(x)
    res_exp = synthesize_safe_piecewise(
        exp(x) - 1,
        {"x": (Fraction(1, 10**8), Fraction(2))},
        max_cond=Fraction(100),
        max_splits=8,
    )
    assert res_exp.status == "synthesized"
    assert len(res_exp.branches) == 2
    assert res_exp.digits_recovered >= 6.0
    near_exp = res_exp.select_branch({"x": Fraction(1, 10**8)})
    far_exp = res_exp.select_branch({"x": Fraction(1)})
    assert near_exp.rewritten
    assert structurally_equal(near_exp.term, Call(Var("expm1"), (x,)))
    assert "real.expm1_def" in near_exp.lemmas_used
    assert not far_exp.rewritten
    assert res_exp.evaluate({"x": 1e-12}) == pytest.approx(1e-12, rel=1e-11)

    # 2. log(1 + x) -> log1p(x)
    res_log = synthesize_safe_piecewise(
        log(1 + x),
        {"x": (Fraction(1, 10**8), Fraction(2))},
        max_cond=Fraction(100),
        max_splits=8,
    )
    assert res_log.status == "synthesized"
    assert len(res_log.branches) == 2
    assert res_log.digits_recovered >= 6.0
    near_log = res_log.select_branch({"x": Fraction(1, 10**8)})
    far_log = res_log.select_branch({"x": Fraction(1)})
    assert near_log.rewritten
    assert structurally_equal(near_log.term, Call(Var("log1p"), (x,)))
    assert "real.log1p_def" in near_log.lemmas_used
    assert not far_log.rewritten
    assert res_log.evaluate({"x": 1e-12}) == pytest.approx(1e-12, rel=1e-11)

    # 3. Domain safety: log(1 + x) on x in [-2, -1] is rejected (no false rewrite!)
    bad_log = synthesize_safe_piecewise(log(1 + x), {"x": (-2, -1)}, max_cond=Fraction(100))
    assert bad_log.status == "unrepaired"
    assert bad_log.evidence_tier is None
    assert not bad_log.is_safe


# }}}


# {{{ 2. Custom barycentric-Lagrange derivative rule (|t - x_j| < 1e-2 -> l @ D, > 8 digits!)


def test_custom_barycentric_lagrange_derivative_recovers_over_8_digits() -> None:
    """User-supplied ``barycentric_deriv -> l @ D`` rule recovers ``> 8`` digits near node."""
    t, x_j = Var("t"), Var("x_j")
    d = t - x_j
    # Naive barycentric derivative form exhibiting catastrophic near-node cancellation:
    #   -1 / (t - x_j) - (-1 / (t - x_j)^2) / (1 / (t - x_j) + 1)
    # Algebraically identical to -1 / (1 + (t - x_j)), whose value at t = x_j is -1.
    bary_deriv = Quotient(-1, d) - Quotient(Quotient(-1, d * d), Quotient(1, d) + 1)

    pt, pxj = PatVar("t"), PatVar("x_j")
    pd = pt - pxj
    bary_lhs = (PatNode("const", (), -1) / pd) - (
        (PatNode("const", (), -1) / (pd * pd)) / ((PatNode("const", (), 1) / pd) + 1)
    )
    bary_rule = RewriteRule(
        "barycentric_near_node_l_dot_D",
        bary_lhs,
        PatNode("call", (pt, pxj), "l_dot_D"),
        lemma_ref="interp.barycentric_deriv_diffmat",
    )

    # Case A: Domain starting 1e-10 away from node x_j = 1/2 (near-node |t - x_j| < 1e-2!)
    res = synthesize_safe_piecewise(
        bary_deriv,
        {"t": (Fraction(1, 2) + Fraction(1, 10**10), Fraction(1)), "x_j": Fraction(1, 2)},
        max_cond=Fraction(100),
        max_splits=8,
        extra_rules=(bary_rule,),
    )
    assert res.status == "synthesized"
    assert res.is_safe
    assert len(res.branches) == 2
    assert isinstance(res.guard_tree, GuardedIf)
    assert "t" in res.guard_thresholds

    # Guard threshold isolates the near-node zone around x_j = 1/2
    near_branch = res.select_branch(
        {"t": Fraction(1, 2) + Fraction(1, 10**6), "x_j": Fraction(1, 2)}
    )
    far_branch = res.select_branch({"t": Fraction(3, 4), "x_j": Fraction(1, 2)})
    assert near_branch.rewritten
    assert structurally_equal(near_branch.term, Call(Var("l_dot_D"), (t, x_j)))
    assert "interp.barycentric_deriv_diffmat" in near_branch.lemmas_used
    assert near_branch.equiv_cert is not None
    assert near_branch.equiv_cert.evidence_tier == EvidenceTier.EGRAPH_PROVED.value
    assert not far_branch.rewritten
    assert far_branch.cond_after.cancellation_free

    # Strictly > 8 digits recovered (both structurally and on concrete float64 evaluation!)
    assert res.digits_recovered > 8.0
    assert res.worst_digits_lost_after <= 2.0

    # Concrete float64 accuracy check at t = 0.5 + 1e-9 (where naive formula loses > 9 digits!)
    t_near = 0.5 + 1e-9
    exact_val = -1.0 / (1.0 + 1e-9)
    l_dot_d_fn = lambda tv, xv: -1.0 / (1.0 + (tv - xv))  # noqa: E731
    synth_val = res.evaluate({"t": t_near, "x_j": 0.5}, extra_funcs={"l_dot_D": l_dot_d_fn})
    naive_d = t_near - 0.5
    naive_val = (-1.0 / naive_d) - ((-1.0 / (naive_d * naive_d)) / (1.0 / naive_d + 1.0))
    assert abs(synth_val - exact_val) < 1e-15
    assert abs(naive_val - exact_val) > 1e-8  # naive loses > 8 digits in float64!

    # Case B: Pure near-node sub-box |t - x_j| in [1e-11, 1e-2] -> finite > 10 digits recovered!
    narrow_res = synthesize_safe_piecewise(
        bary_deriv,
        {
            "t": (Fraction(1, 2) + Fraction(1, 10**11), Fraction(1, 2) + Fraction(1, 10**2)),
            "x_j": Fraction(1, 2),
        },
        max_cond=Fraction(100),
        max_splits=4,
        extra_rules=(bary_rule,),
    )
    assert narrow_res.status == "synthesized"
    assert narrow_res.digits_recovered > 8.0

    # JSON round-trip preserves everything including custom rule proofs
    rt = PiecewiseSynthesisResult.from_dict(json.loads(json.dumps(res.to_dict(), sort_keys=True)))
    assert rt == res
    assert rt.digest() == res.digest()


# }}}


# {{{ 3. Honest trust-boundary, architectural invariants, LOC ratchet, and cold imports


def test_unchecked_replay_and_missing_mathlib_preserve_honest_tiers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``check_in_lean=False`` never upgrades to ``lean-proved``; missing Mathlib declines."""
    a, b, x = Var("a"), Var("b"), Var("x")
    res_sq = synthesize_safe_piecewise(
        a**2 - b**2, {"a": (Fraction(1), Fraction(3)), "b": Fraction(1)}, max_cond=Fraction(100)
    )
    unchecked = replay_proof_ir(res_sq, check_in_lean=False, mathlib=False)
    assert unchecked.status == "proved"
    assert unchecked.evidence_tier == EvidenceTier.EGRAPH_PROVED.value
    assert unchecked.metadata["lean_checked"] is False
    _assert_clean_lean_source(str(unchecked.metadata["lean_source"]))

    # Also accepts PiecewiseSafeTerm and PiecewiseProofBundle directly!
    unchecked_pw = replay_proof_ir(res_sq.piecewise, check_in_lean=False, mathlib=False)
    unchecked_bundle = replay_proof_ir(res_sq.proof_bundle, check_in_lean=False, mathlib=False)
    assert unchecked_pw.metadata["lean_source"] == unchecked.metadata["lean_source"]
    assert unchecked_bundle.metadata["lean_source"] == unchecked.metadata["lean_source"]

    # Mathlib-only bundle (1 - cos(x)) declines honestly when LANKY_LEAN_MATHLIB is unset
    res_cos = synthesize_safe_piecewise(
        1 - cos(x), {"x": (Fraction(1, 10**4), Fraction(2, 10**4))}, max_cond=Fraction(100)
    )
    monkeypatch.delenv("LANKY_LEAN_MATHLIB", raising=False)
    declined = replay_proof_ir(res_cos, check_in_lean=True)
    assert declined.status == "declined"
    assert declined.evidence_tier is None
    with pytest.raises(UnsupportedTerm):
        replay_proof_ir(res_cos, check_in_lean=False, mathlib=False)


def test_architectural_invariants_layering_laziness_loc_and_cold_imports() -> None:
    """Enforce zero Lean leakage, lazy exports, LOC ratchet, and < 5 ms cold imports."""
    # 1. Zero Lean imports outside src/lanky/backends/lean/
    violations: list[str] = []
    for sub in ("ir", "proof_ir", "intervals", "egraph", "diagnose"):
        for path in sorted((SRC_ROOT / sub).rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if "lean" in alias.name.lower():
                            violations.append(f"{path.name}:{node.lineno}: import {alias.name}")
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    if "lean" in mod.lower():
                        violations.append(f"{path.name}:{node.lineno}: from {mod} import ...")
    assert not violations, "Lean imports leaked:\n" + "\n".join(violations)

    # 2. LOC ratchet: _piecewise_synth.py < 700 LOC and every touched file < 1,000 LOC
    synth_loc = len(
        (SRC_ROOT / "diagnose" / "_piecewise_synth.py").read_text(encoding="utf-8").splitlines()
    )
    assert synth_loc < 700, f"_piecewise_synth.py has {synth_loc} LOC (>= 700)"
    for rel in (
        "diagnose/__init__.py",
        "diagnose/_piecewise_synth.py",
        "diagnose/_piecewise_types.py",
        "diagnose/_piecewise_scoring.py",
        "diagnose/cancellation.py",
        "egraph/cancellation.py",
        "egraph/interop.py",
        "backends/lean/__init__.py",
        "backends/lean/_replay_cancellation.py",
        "backends/lean/_replay_num_certs.py",
        "backends/lean/_replay_intervals.py",
        "backends/lean/replay.py",
    ):
        loc = len((SRC_ROOT / rel).read_text(encoding="utf-8").splitlines())
        assert loc < 1000, f"src/lanky/{rel} has {loc} LOC (>= 1000)"

    # 3. Lazy exports from lanky.diagnose and top-level lanky
    assert lanky.synthesize_safe_piecewise is synthesize_safe_piecewise
    assert lanky.PiecewiseSafeTerm is PiecewiseSafeTerm
    assert lanky.PiecewiseSynthesisResult is PiecewiseSynthesisResult
    assert lanky.PiecewiseBranch is PiecewiseBranch
    assert lanky.PiecewiseProofBundle is PiecewiseProofBundle
    env = {**os.environ, "PYTHONPATH": str(SRC_DIR)}
    lazy_code = (
        "import sys, lanky.diagnose\n"
        "assert 'lanky.diagnose._piecewise_synth' not in sys.modules\n"
        "fn = lanky.diagnose.synthesize_safe_piecewise\n"
        "assert 'lanky.diagnose._piecewise_synth' in sys.modules\n"
        "for bad in ('lanky.backends.lean', 'sympy', 'numpy', 'pymbolic'):\n"
        "    assert bad not in sys.modules, f'eagerly imported {bad}'\n"
        "print('ok')\n"
    )
    proc_lazy = subprocess.run(
        [sys.executable, "-c", lazy_code], env=env, capture_output=True, text=True, check=False
    )
    assert proc_lazy.returncode == 0, proc_lazy.stderr or proc_lazy.stdout

    # 4. Cold-import latency < 5 ms for lanky.ir & lanky.proof_ir
    for mod in ("lanky.ir", "lanky.proof_ir"):
        code = (
            "import sys, time\n"
            "t0 = time.perf_counter()\n"
            f"import {mod}\n"
            "ms = (time.perf_counter() - t0) * 1000.0\n"
            "for bad in ('pymbolic', 'numpy', 'sympy', 'lean_interact', 'lanky.backends.lean'):\n"
            "    assert bad not in sys.modules, f'eagerly imported {bad}'\n"
            "print(f'{ms:.3f}')\n"
        )
        times: list[float] = []
        for _ in range(3):
            proc = subprocess.run(
                [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False
            )
            assert proc.returncode == 0, proc.stderr or proc.stdout
            times.append(float(proc.stdout.strip()))
        assert min(times) < 5.0, f"cold import {mod} took {times} ms (budget < 5.0 ms)"


# }}}


# {{{ 4. Live Lean 4 kernel replay & bare `lean` CLI compilation


def test_live_core_lean_replay_and_cli_for_piecewise_bundles(
    lean_session: object, tmp_path: Path
) -> None:
    """Synthesized ProofIR bundles replay cleanly in live Lean 4 (rc=0, zero sorry/axioms)."""
    a, b = Var("a"), Var("b")
    cases = (
        ("already_safe_sub", a - b, {"a": (10, 12), "b": (1, 2)}, Fraction(100)),
        (
            "diff_of_squares",
            a**2 - b**2,
            {"a": (Fraction(1), Fraction(3)), "b": Fraction(1)},
            Fraction(100),
        ),
        (
            "inv_diff",
            Quotient(1, a) - Quotient(1, b),
            {"a": (Fraction(1), Fraction(3)), "b": Fraction(1)},
            Fraction(100),
        ),
    )

    lean_bin = shutil.which("lean")
    for label, expr, dom, max_c in cases:
        res = synthesize_safe_piecewise(expr, dom, max_cond=max_c, max_splits=8)
        assert res.is_safe
        rep = replay_proof_ir(
            res,
            check_in_lean=True,
            theorem_name=f"pw_{label}",
            mathlib=False,
            session=lean_session,  # type: ignore[arg-type]
        )
        assert rep.status == "proved", f"{label} failed: {rep.metadata}"
        assert rep.evidence_tier == EvidenceTier.LEAN_PROVED.value
        assert rep.metadata["lean_checked"] is True
        assert rep.metadata["lean_dialect"] == "core-rat"
        src = str(rep.metadata["lean_source"])
        _assert_clean_lean_source(src)

        if lean_bin is not None:
            lean_file = tmp_path / f"{label}.lean"
            lean_file.write_text(src, encoding="utf-8")
            proc = subprocess.run(
                [lean_bin, str(lean_file)],
                capture_output=True,
                text=True,
                timeout=90,
                check=False,
            )
            assert proc.returncode == 0, (
                f"bare lean CLI failed on {label}:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
            _assert_clean_axioms_output(
                proc.stdout, expected_min=int(rep.metadata["obligation_count"])
            )


def test_live_mathlib_replay_for_sqrt_and_cos_bundles(
    mathlib_session: tuple[object, str],
) -> None:
    """When Mathlib is configured, ``sqrt(a+b)-sqrt(a)`` and ``1-cos(x)`` bundles replay cleanly."""
    sess, _ = mathlib_session
    a, b, x = Var("a"), Var("b"), Var("x")

    res_sqrt = synthesize_safe_piecewise(
        sqrt(a + b) - sqrt(a),
        {"a": Fraction(1), "b": (Fraction(1, 10**6), Fraction(2, 10**6))},
        max_cond=Fraction(100),
    )
    rep_sqrt = replay_proof_ir(
        res_sqrt, check_in_lean=True, theorem_name="pw_sqrt_rat", mathlib=True, session=sess  # type: ignore[arg-type]
    )
    assert rep_sqrt.status == "proved", rep_sqrt.metadata
    assert rep_sqrt.evidence_tier == EvidenceTier.LEAN_PROVED.value
    _assert_clean_lean_source(str(rep_sqrt.metadata["lean_source"]))

    res_cos = synthesize_safe_piecewise(
        1 - cos(x),
        {"x": (Fraction(1, 10**4), Fraction(2, 10**4))},
        max_cond=Fraction(100),
    )
    rep_cos = replay_proof_ir(
        res_cos, check_in_lean=True, theorem_name="pw_one_minus_cos", mathlib=True, session=sess  # type: ignore[arg-type]
    )
    assert rep_cos.status == "proved", rep_cos.metadata
    assert rep_cos.evidence_tier == EvidenceTier.LEAN_PROVED.value
    _assert_clean_lean_source(str(rep_cos.metadata["lean_source"]))


# }}}
