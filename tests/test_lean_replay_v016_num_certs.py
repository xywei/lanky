"""Tests for Wave W2: Lean 4 proof replay for v0.16 numerical-safety certificates.

Covers:
1. Unit & trust-boundary tests (no Lean required): standalone Lean rendering,
   forbidden-token / axiom-audit guards, honest evidence-tier preservation
   (``check_in_lean=False``, refuted certs, unmet tolerances, missing Mathlib),
   zero Lean leakage outside ``lanky.backends.lean``, < 1,000 LOC invariant,
   and < 5 ms cold imports for ``lanky.ir`` and ``lanky.proof_ir``.
2. Live core Lean 4 (``core-rat``, zero Mathlib) kernel replay tests verifying
   ``evidence_tier="lean-proved"``, zero ``sorry``, zero custom axioms, and
   bare ``lean`` CLI exit code 0 for:
   * ``CondBoundCert`` (``CancellationAudit`` subtraction, same-sign fast path,
     subdivided safe-branch digit-loss bound, plus difference-of-squares and
     rationalized-difference algebraic equivalences),
   * ``FloatFormatCert`` (``volumential``-inspired ``f32`` scale-window
     rescaling, ``f16``/``bf16``/``f32``/``f64`` normal-range enclosures, and
     ``ftz_safe_for_tol`` FTZ error budgets),
   * ``ErrorBudgetCert`` (multipole truncation, Bernstein ellipse, and periodic
     trapezoidal strip via exact rational ``(1 + x/k)^(-k)`` / Taylor bounds),
   * Upgrading ``numerically-tested`` certificates to ``lean-proved``.
3. Live Mathlib (``mathlib-real``) kernel replay tests (when ``LANKY_LEAN_MATHLIB``
   is configured) for ``1 - cos(x) = 2 * sin(x / 2)^2``, ``sqrt`` rationalization,
   and ``Real.exp`` trapezoidal strip bounds.
"""

from __future__ import annotations

import ast
import os
import shutil
import subprocess
import sys
from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path

import pytest

from lanky.backends.lean import (
    LeanSession,
    UnsupportedTerm,
    cond_bound_obligation,
    error_budget_obligation,
    export_lean_certificate,
    float_format_obligation,
    ftz_bound_obligation,
    render_standalone_lean,
    replay_cancellation_rewrite_in_lean,
    replay_certificate_in_lean,
    replay_cond_bound_in_lean,
    replay_error_budget_in_lean,
    replay_float_format_in_lean,
    replay_ftz_bound_in_lean,
    replay_proof_ir,
)
from lanky.diagnose import CancellationAudit, audit_cancellation
from lanky.egraph import rewrite_cancellation_free
from lanky.functions import cos, sin
from lanky.intervals import IEEE_FORMATS, certify_float_format
from lanky.ir import Comparison, Quotient, Var, sqrt
from lanky.prelude import Real
from lanky.proof_ir import (
    Certificate,
    Discharge,
    EvidenceTier,
    IntervalCert,
    Obligation,
    bernstein_ellipse_bound,
    multipole_truncation_bound,
    trapezoidal_strip_bound,
)

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
SRC_ROOT = SRC_DIR / "lanky"
ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}


def _assert_clean_lean_source(source: str) -> None:
    """Assert standalone Lean source has zero holes, custom axioms, or compiler-trust tactics."""
    assert "set_option autoImplicit false in" in source
    assert "#print axioms _root_.Lanky." in source
    for forbidden in ("sorry", "admit", "native_decide", "axiom "):
        assert forbidden not in source, f"forbidden token {forbidden!r} found in:\n{source}"


def _assert_clean_axioms_output(stdout: str) -> None:
    """Assert ``#print axioms`` output contains only standard Lean kernel axioms."""
    lines = [ln.strip() for ln in stdout.splitlines() if "depends on axioms:" in ln]
    assert lines, f"expected '#print axioms' line in Lean output, got:\n{stdout}"
    for ln in lines:
        assert "sorryAx" not in ln, f"unexpected sorryAx in: {ln}"
        start = ln.find("[")
        end = ln.rfind("]")
        if start != -1 and end != -1:
            axioms = {a.strip() for a in ln[start + 1 : end].split(",") if a.strip()}
            assert axioms <= ALLOWED_AXIOMS, f"non-standard axioms in {ln}: {axioms}"


@pytest.fixture(scope="module")
def mathlib_session(mathlib_project: str | None) -> Iterator[tuple[object, str]]:
    """Live Mathlib Lean 4 session, active whenever ``LANKY_LEAN_MATHLIB`` is configured."""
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


# {{{ 1. Unit, trust-boundary, isolation, LOC, and cold-import guards (no Lean needed)


def test_unchecked_replay_preserves_evidence_tiers_and_refuses_invalid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``check_in_lean=False`` never upgrades tier; refuted/unmet/missing-Mathlib stay honest."""
    a, b, x = Var("a"), Var("b"), Var("x")

    # 1. ErrorBudgetCert: unchecked keeps interval-proved; unmet tol stays unproved
    mp = multipole_truncation_bound(Fraction(1, 2), 12, Fraction(4))
    unchecked_mp = replay_error_budget_in_lean(
        mp, tol=Fraction(1, 1000), check_in_lean=False, mathlib=False
    )
    assert unchecked_mp.status == "proved"
    assert unchecked_mp.evidence_tier == EvidenceTier.INTERVAL_PROVED
    assert unchecked_mp.metadata["lean_checked"] is False
    _assert_clean_lean_source(str(unchecked_mp.metadata["lean_source"]))

    unmet_mp = replay_error_budget_in_lean(
        mp, tol=Fraction(1, 10**12), check_in_lean=False, mathlib=False
    )
    assert unmet_mp.status == "unproved"
    assert unmet_mp.evidence_tier is None

    # 2. CondBoundCert: unchecked keeps interval-proved; refuted stays refuted
    safe_c = audit_cancellation(a - b, {"a": (10, 12), "b": (1, 2)}, max_cond=Fraction(100))
    unchecked_c = replay_cond_bound_in_lean(safe_c, a - b, check_in_lean=False, mathlib=False)
    assert unchecked_c.evidence_tier == EvidenceTier.INTERVAL_PROVED
    assert unchecked_c.metadata["lean_checked"] is False
    _assert_clean_lean_source(str(unchecked_c.metadata["lean_source"]))

    refuted_c = audit_cancellation(
        Quotient(1, a - b), {"a": (0, 2), "b": 1}, max_cond=Fraction(100)
    )
    still_refuted = replay_cond_bound_in_lean(
        refuted_c, Quotient(1, a - b), check_in_lean=False, mathlib=False
    )
    assert still_refuted.status == "refuted"
    assert still_refuted.evidence_tier == EvidenceTier.REFUTED

    # 3. FloatFormatCert: unchecked keeps interval-proved; unmet FTZ raises ValueError
    ff_sub = certify_float_format(
        x * a,
        {"x": (Fraction(1, 10**20), Fraction(2, 10**20)), "a": Fraction(1, 10**20)},
        fmt="f32",
    )
    unchecked_ftz = replay_ftz_bound_in_lean(
        ff_sub, Fraction(1, 10**5), check_in_lean=False, mathlib=False
    )
    assert unchecked_ftz.evidence_tier == EvidenceTier.INTERVAL_PROVED
    _assert_clean_lean_source(str(unchecked_ftz.metadata["lean_source"]))
    with pytest.raises(ValueError, match="not FTZ-safe"):
        ftz_bound_obligation(ff_sub, Fraction(1, 10**45))

    # 4. Numerically-tested certificate stays numerically-tested when check_in_lean=False
    ob_mp = error_budget_obligation(mp, tol=Fraction(1, 1000), analytical=True)
    num_tested_cert = Certificate(
        obligation_id=ob_mp.id,
        status="tested",
        evidence_tier=EvidenceTier.NUMERICALLY_TESTED,
        proof=Discharge(justification=mp, goal=ob_mp.goal),
        backend="numeric_tester",
        metadata={"obligation_digest": ob_mp.digest()},
    )
    unchecked_nt = replay_certificate_in_lean(
        num_tested_cert, ob_mp, check_in_lean=False, mathlib=False
    )
    assert unchecked_nt.evidence_tier == EvidenceTier.NUMERICALLY_TESTED
    assert unchecked_nt.metadata["lean_checked"] is False
    _assert_clean_lean_source(str(unchecked_nt.metadata["lean_source"]))

    # 5. Mathlib-only rewrites decline honestly when LANKY_LEAN_MATHLIB is unset
    monkeypatch.delenv("LANKY_LEAN_MATHLIB", raising=False)
    declined = replay_cancellation_rewrite_in_lean(
        1 - cos(x),
        2 * sin(x / 2) ** 2,
        params=(("x", Real),),
        check_in_lean=True,
    )
    assert declined.status == "declined"
    assert declined.evidence_tier is None
    with pytest.raises(UnsupportedTerm):
        replay_cancellation_rewrite_in_lean(
            1 - cos(x),
            2 * sin(x / 2) ** 2,
            params=(("x", Real),),
            check_in_lean=False,
            mathlib=False,
        )

    # 6. Obligation digest mismatch is rejected
    ob_other = Obligation(id="mismatch", params=(("x", Real),), goal=Comparison(x, "==", x))
    with pytest.raises(ValueError, match="obligation_digest"):
        replay_certificate_in_lean(num_tested_cert, ob_other, check_in_lean=False)


def test_architectural_invariants_zero_lean_leakage_loc_and_cold_imports() -> None:
    """Enforce zero Lean leakage outside ``backends/lean/``, < 1,000 LOC, and < 5 ms imports."""
    # 1. Zero Lean imports anywhere in ir/, proof_ir/, intervals/, egraph/, diagnose/
    lean_free_dirs = ("ir", "proof_ir", "intervals", "egraph", "diagnose")
    violations: list[str] = []
    for sub in lean_free_dirs:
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
    assert not violations, "Lean imports leaked outside backends/lean/:\n" + "\n".join(violations)

    # 2. Every new/modified Lean replay module is strictly < 1,000 LOC
    for rel in (
        "backends/lean/__init__.py",
        "backends/lean/replay.py",
        "backends/lean/_replay_error_budget.py",
        "backends/lean/_replay_cancellation.py",
        "backends/lean/_replay_num_certs.py",
    ):
        loc = len((SRC_ROOT / rel).read_text(encoding="utf-8").splitlines())
        assert loc < 1000, f"src/lanky/{rel} has {loc} LOC (>= 1000)"

    # 3. Cold import latency (< 5 ms) and zero eager backend/CAS/NumPy imports
    env = {**os.environ, "PYTHONPATH": str(SRC_DIR)}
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
                [sys.executable, "-c", code],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, proc.stderr or proc.stdout
            times.append(float(proc.stdout.strip()))
        assert min(times) < 5.0, f"cold import {mod} took {times} ms (budget < 5.0 ms)"


# }}}


# {{{ 2. Live Core Lean 4 (core-rat, zero Mathlib) kernel replay tests


def test_cond_bound_cert_core_rat_lean_replay(lean_session: object) -> None:
    """Replay ``CancellationAudit`` / ``CondBoundCert`` bounds into Lean-proved certificates."""
    a, b, x = Var("a"), Var("b"), Var("x")
    auditor = CancellationAudit(max_cond=Fraction(100))

    # 1. Well-conditioned subtraction a - b on [10, 12] x [1, 2] (default 32 boxes pruned to 1!)
    c_sub = auditor.audit(a - b, {"a": (10, 12), "b": (1, 2)})
    assert c_sub.cancellation_free
    r_sub = replay_proof_ir(
        c_sub, expr=a - b, check_in_lean=True, mathlib=False, session=lean_session  # type: ignore[arg-type]
    )
    assert r_sub.status == "proved", r_sub.metadata
    assert r_sub.evidence_tier == EvidenceTier.LEAN_PROVED
    assert r_sub.metadata["replayed_from"] == EvidenceTier.INTERVAL_PROVED.value
    assert r_sub.metadata["lean_dialect"] == "core-rat"
    _assert_clean_lean_source(str(r_sub.metadata["lean_source"]))

    # 2. Same-sign summation a + b on [1, 10] x [2, 20] (cond = 1 <= 2 fast path!)
    c_same = audit_cancellation(a + b, {"a": (1, 10), "b": (2, 20)}, max_cond=Fraction(2))
    r_same = replay_cond_bound_in_lean(
        c_same, a + b, check_in_lean=True, mathlib=False, session=lean_session  # type: ignore[arg-type]
    )
    assert r_same.status == "proved", r_same.metadata
    assert r_same.evidence_tier == EvidenceTier.LEAN_PROVED
    _assert_clean_lean_source(str(r_same.metadata["lean_source"]))

    # 3. Subdivided safe-branch digit-loss bound: (x^2 + 2) - x on [0, 1], max_cond = 5/2
    expr_branch = (x**2 + 2) - x
    c_branch = audit_cancellation(
        expr_branch, {"x": (0, 1)}, max_cond=Fraction(5, 2), max_subdivisions=8
    )
    assert c_branch.cancellation_free
    r_branch = replay_cond_bound_in_lean(
        c_branch, expr_branch, check_in_lean=True, mathlib=False, session=lean_session  # type: ignore[arg-type]
    )
    assert r_branch.status == "proved", r_branch.metadata
    assert r_branch.evidence_tier == EvidenceTier.LEAN_PROVED
    assert "by_cases hsplit_" in str(r_branch.metadata["lean_source"])
    _assert_clean_lean_source(str(r_branch.metadata["lean_source"]))


def test_cancellation_rewrites_core_rat_lean_replay(lean_session: object) -> None:
    """Replay difference-of-squares and rationalized differences into Lean-proved certificates."""
    a, b, x = Var("a"), Var("b"), Var("x")

    # 1. Difference of squares directly from rewrite_cancellation_free E-graph certificate!
    near_boxes = {
        "a": (Fraction(1000, 1000), Fraction(1001, 1000)),
        "b": (Fraction(999, 1000), Fraction(1000, 1000)),
    }
    rw_res = rewrite_cancellation_free(a**2 - b**2, near_boxes)
    assert rw_res.changed and rw_res.certificate is not None
    ob_dos = Obligation(
        id=rw_res.certificate.obligation_id,
        params=(("a", Real), ("b", Real)),
        goal=Comparison(a**2 - b**2, "==", rw_res.rewritten_term),
    )
    r_dos = replay_certificate_in_lean(
        rw_res.certificate, ob_dos, check_in_lean=True, mathlib=False, session=lean_session  # type: ignore[arg-type]
    )
    assert r_dos.status == "proved", r_dos.metadata
    assert r_dos.evidence_tier == EvidenceTier.LEAN_PROVED
    assert r_dos.metadata["replayed_from"] == EvidenceTier.EGRAPH_PROVED.value
    _assert_clean_lean_source(str(r_dos.metadata["lean_source"]))

    # 2. Rationalized difference: 1/a - 1/b == (b - a) / (a * b)
    r_rat = replay_cancellation_rewrite_in_lean(
        Quotient(1, a) - Quotient(1, b),
        Quotient(b - a, a * b),
        params=(("a", Real), ("b", Real)),
        hypotheses=(a != 0, b != 0),
        check_in_lean=True,
        mathlib=False,
        session=lean_session,  # type: ignore[arg-type]
    )
    assert r_rat.status == "proved", r_rat.metadata
    assert r_rat.evidence_tier == EvidenceTier.LEAN_PROVED
    _assert_clean_lean_source(str(r_rat.metadata["lean_source"]))

    # 3. Rationalized near-1 difference: 1/(1 + x) - 1 == (-x) / (1 + x)
    r_one = replay_cancellation_rewrite_in_lean(
        Quotient(1, 1 + x) - 1,
        Quotient(-x, 1 + x),
        params=(("x", Real),),
        hypotheses=(1 + x != 0,),
        check_in_lean=True,
        mathlib=False,
        session=lean_session,  # type: ignore[arg-type]
    )
    assert r_one.status == "proved", r_one.metadata
    assert r_one.evidence_tier == EvidenceTier.LEAN_PROVED
    _assert_clean_lean_source(str(r_one.metadata["lean_source"]))


def test_float_format_volumential_rescale_and_ftz_core_rat_lean_replay(
    lean_session: object,
) -> None:
    """Replay ``volumential`` scale-window ``f32`` rescaling, ``f16``/``bf16``/``f64``, and FTZ."""
    x, y = Var("x"), Var("y")

    # 1. Volumential-inspired scale-window f32 rescaling:
    # Raw x in [2^-140, 2^-130] falls into x86 FP32 subnormal trap (< 2^-126 ~ 1.175e-38).
    raw_box = {"x": (Fraction(1, 1 << 140), Fraction(1, 1 << 130))}
    ff_raw = certify_float_format(x, raw_box, fmt="f32")
    assert not ff_raw.subnormal_free and ff_raw.is_refuted

    # Rescaling by s = 2^64 brings s * x into [2^-76, 2^-66] ⊂ [min_normal_f32, max_finite_f32]!
    scale = Fraction(1 << 64)
    ff_rescaled = certify_float_format(
        scale * x, raw_box, fmt="f32", check_intermediates=False
    )
    assert ff_rescaled.is_proved and ff_rescaled.risk_kind == "normal_safe"
    r_rescale = replay_proof_ir(
        ff_rescaled,
        expr=scale * x,
        check_in_lean=True,
        mathlib=False,
        session=lean_session,  # type: ignore[arg-type]
    )
    assert r_rescale.status == "proved", r_rescale.metadata
    assert r_rescale.evidence_tier == EvidenceTier.LEAN_PROVED
    assert r_rescale.metadata["lean_dialect"] == "core-rat"
    _assert_clean_lean_source(str(r_rescale.metadata["lean_source"]))

    # 2. f16, bf16, and f64 normal-range enclosures
    for fmt, expr, box in (
        ("f16", x + y, {"x": (1, 100), "y": (2, 200)}),
        ("bf16", x * y, {"x": (Fraction(1, 1 << 40), Fraction(1, 1 << 20)), "y": (1, 4)}),
        (
            "f64",
            x,
            {"x": (Fraction(1, 1 << 900), Fraction(1, 1 << 500))},
        ),
    ):
        ff = certify_float_format(expr, box, fmt=fmt)
        assert ff.is_proved
        rep = replay_float_format_in_lean(
            ff, expr, check_in_lean=True, mathlib=False, session=lean_session  # type: ignore[arg-type]
        )
        assert rep.status == "proved", f"{fmt} failed: {rep.metadata}"
        assert rep.evidence_tier == EvidenceTier.LEAN_PROVED
        _assert_clean_lean_source(str(rep.metadata["lean_source"]))

    # 3. FTZ error-budget safety (|x| < min_normal -> |fl_ftz - x| <= min_normal <= tol)
    ff_sub_1e40 = certify_float_format(
        x * y,
        {"x": (Fraction(1, 10**20), Fraction(2, 10**20)), "y": Fraction(1, 10**20)},
        fmt="f32",
    )
    assert ff_sub_1e40.ftz_safe_for_tol(Fraction(1, 10**5))
    r_ftz_f32 = replay_ftz_bound_in_lean(
        ff_sub_1e40, Fraction(1, 10**5), check_in_lean=True, mathlib=False, session=lean_session  # type: ignore[arg-type]
    )
    assert r_ftz_f32.status == "proved", r_ftz_f32.metadata
    assert r_ftz_f32.evidence_tier == EvidenceTier.LEAN_PROVED
    _assert_clean_lean_source(str(r_ftz_f32.metadata["lean_source"]))

    for fmt, tol in (
        ("f16", Fraction(1, 1000)),
        ("bf16", Fraction(1, 10**10)),
        ("f64", Fraction(1, 10**100)),
    ):
        r_ftz = replay_ftz_bound_in_lean(
            fmt, tol, check_in_lean=True, mathlib=False, session=lean_session  # type: ignore[arg-type]
        )
        assert r_ftz.status == "proved", f"FTZ {fmt} failed: {r_ftz.metadata}"
        assert r_ftz.evidence_tier == EvidenceTier.LEAN_PROVED


@pytest.mark.parametrize(
    ("label", "eb_builder", "tol", "analytical"),
    [
        (
            "multipole_p12_std",
            lambda: multipole_truncation_bound(Fraction(1, 2), 12, Fraction(4)),
            Fraction(1, 1000),
            False,
        ),
        (
            "multipole_p12_analytical",
            lambda: multipole_truncation_bound(Fraction(1, 2), 12, Fraction(4)),
            Fraction(1, 1000),
            True,
        ),
        (
            "multipole_p64_high_order",
            lambda: multipole_truncation_bound(Fraction(3, 5), 64, Fraction(10)),
            Fraction(1, 10**10),
            True,
        ),
        (
            "bernstein_p20_std",
            lambda: bernstein_ellipse_bound(Fraction(3, 2), 20, Fraction(5, 2)),
            Fraction(1, 100),
            False,
        ),
        (
            "bernstein_p20_analytical",
            lambda: bernstein_ellipse_bound(Fraction(3, 2), 20, Fraction(5, 2)),
            Fraction(1, 100),
            True,
        ),
        (
            "bernstein_p40_tight",
            lambda: bernstein_ellipse_bound(Fraction(5, 4), 40, Fraction(3)),
            Fraction(1, 100),
            True,
        ),
        (
            "trapezoidal_5h_std",
            lambda: trapezoidal_strip_bound(Fraction(5, 32), 32, Fraction(3, 2)),
            Fraction(1, 10**12),
            False,
        ),
        (
            "trapezoidal_5h_analytical",
            lambda: trapezoidal_strip_bound(Fraction(5, 32), 32, Fraction(3, 2)),
            Fraction(1, 10**12),
            True,
        ),
        (
            "trapezoidal_large_N256",
            lambda: trapezoidal_strip_bound(Fraction(1, 4), 256, Fraction(2)),
            Fraction(1, 10**50),
            True,
        ),
    ],
)
def test_error_budget_certs_core_rat_lean_replay(
    lean_session: object,
    label: str,
    eb_builder: object,
    tol: Fraction,
    analytical: bool,
) -> None:
    """Replay multipole, Bernstein ellipse, and trapezoidal strip certs into Lean-proved."""
    eb = eb_builder()  # type: ignore[operator]
    replayed = replay_proof_ir(
        eb,
        tol=tol,
        analytical=analytical,
        check_in_lean=True,
        mathlib=False,
        session=lean_session,  # type: ignore[arg-type]
    )
    assert replayed.status == "proved", f"{label} failed: {replayed.metadata}"
    assert replayed.evidence_tier == EvidenceTier.LEAN_PROVED
    assert replayed.metadata["replayed_from"] == EvidenceTier.INTERVAL_PROVED.value
    assert replayed.metadata["lean_dialect"] == "core-rat"
    _assert_clean_lean_source(str(replayed.metadata["lean_source"]))


def test_upgrade_numerically_tested_to_lean_proved(lean_session: object) -> None:
    """Certificates starting as ``numerically-tested`` upgrade cleanly to ``lean-proved``."""
    a, b, x = Var("a"), Var("b"), Var("x")

    # 1. ErrorBudgetCert starting as numerically-tested
    mp = multipole_truncation_bound(Fraction(1, 2), 12, Fraction(4))
    ob_mp = error_budget_obligation(mp, tol=Fraction(1, 1000), analytical=True)
    c_mp = Certificate(
        obligation_id=ob_mp.id,
        status="tested",
        evidence_tier=EvidenceTier.NUMERICALLY_TESTED,
        proof=Discharge(justification=mp, goal=ob_mp.goal),
        backend="numeric_tester",
        metadata={"obligation_digest": ob_mp.digest()},
    )
    up_mp = replay_certificate_in_lean(
        c_mp, ob_mp, check_in_lean=True, mathlib=False, session=lean_session  # type: ignore[arg-type]
    )
    assert up_mp.evidence_tier == EvidenceTier.LEAN_PROVED
    assert up_mp.metadata["replayed_from"] == EvidenceTier.NUMERICALLY_TESTED.value

    # 2. CondBoundCert starting as numerically-tested
    c_cond = audit_cancellation(a - b, {"a": (10, 12), "b": (1, 2)}, max_cond=Fraction(100))
    ob_cond, base_cond = cond_bound_obligation(c_cond, a - b)
    nt_cond = Certificate(
        obligation_id=ob_cond.id,
        status="tested",
        evidence_tier=EvidenceTier.NUMERICALLY_TESTED,
        proof=base_cond.proof,
        backend="numeric_tester",
        metadata={"obligation_digest": ob_cond.digest()},
    )
    up_cond = replay_certificate_in_lean(
        nt_cond, ob_cond, check_in_lean=True, mathlib=False, session=lean_session  # type: ignore[arg-type]
    )
    assert up_cond.evidence_tier == EvidenceTier.LEAN_PROVED
    assert up_cond.metadata["replayed_from"] == EvidenceTier.NUMERICALLY_TESTED.value

    # 3. FloatFormatCert starting as numerically-tested
    scale = Fraction(1 << 64)
    ff = certify_float_format(
        scale * x,
        {"x": (Fraction(1, 1 << 140), Fraction(1, 1 << 130))},
        fmt="f32",
        check_intermediates=False,
    )
    ob_ff = float_format_obligation(ff, scale * x)
    nt_ff = Certificate(
        obligation_id=ob_ff.id,
        status="tested",
        evidence_tier=EvidenceTier.NUMERICALLY_TESTED,
        proof=ff.certificate.proof,
        backend="numeric_tester",
        metadata={"obligation_digest": ob_ff.digest()},
    )
    up_ff = replay_certificate_in_lean(
        nt_ff, ob_ff, check_in_lean=True, mathlib=False, session=lean_session  # type: ignore[arg-type]
    )
    assert up_ff.evidence_tier == EvidenceTier.LEAN_PROVED
    assert up_ff.metadata["replayed_from"] == EvidenceTier.NUMERICALLY_TESTED.value


def test_standalone_bare_lean_cli_all_three_cert_families(tmp_path: Path) -> None:
    """Exported ``.lean`` files compile standalone with bare ``lean`` CLI (rc=0, clean axioms)."""
    lean_bin = shutil.which("lean")
    if lean_bin is None:
        pytest.skip("bare 'lean' binary not found on PATH")

    a, b, x = Var("a"), Var("b"), Var("x")
    scale = Fraction(1 << 64)
    c_sub = audit_cancellation(a - b, {"a": (10, 12), "b": (1, 2)}, max_cond=Fraction(100))
    ob_cond, cert_cond = cond_bound_obligation(c_sub, a - b)

    ff_scale = certify_float_format(
        scale * x,
        {"x": (Fraction(1, 1 << 140), Fraction(1, 1 << 130))},
        fmt="f32",
        check_intermediates=False,
    )
    ob_ff = float_format_obligation(ff_scale, scale * x)

    ob_ftz, cert_ftz = ftz_bound_obligation("f32", Fraction(1, 10**5))

    mp = multipole_truncation_bound(Fraction(1, 2), 12, Fraction(4))
    ob_mp = error_budget_obligation(mp, tol=Fraction(1, 1000), analytical=True)
    cert_mp = Certificate(
        obligation_id=ob_mp.id,
        status="proved",
        evidence_tier=EvidenceTier.INTERVAL_PROVED,
        proof=Discharge(justification=mp, goal=ob_mp.goal),
        backend="error_budget",
        metadata={"obligation_digest": ob_mp.digest()},
    )

    trap = trapezoidal_strip_bound(Fraction(5, 32), 32, Fraction(3, 2))
    ob_trap = error_budget_obligation(trap, tol=Fraction(1, 10**12), analytical=True)
    cert_trap = Certificate(
        obligation_id=ob_trap.id,
        status="proved",
        evidence_tier=EvidenceTier.INTERVAL_PROVED,
        proof=Discharge(justification=trap, goal=ob_trap.goal),
        backend="error_budget",
        metadata={"obligation_digest": ob_trap.digest()},
    )

    exports = (
        ("cond_sub", cert_cond, ob_cond),
        ("volumential_f32_rescale", ff_scale.certificate, ob_ff),
        ("f32_ftz_bound", cert_ftz, ob_ftz),
        ("multipole_p12", cert_mp, ob_mp),
        ("trapezoidal_5h", cert_trap, ob_trap),
    )
    for name, cert, ob in exports:
        lean_file = tmp_path / f"{name}.lean"
        src = export_lean_certificate(cert, ob, lean_file, check_in_lean=False, mathlib=False)
        _assert_clean_lean_source(src)
        assert isinstance(IEEE_FORMATS["f32"].min_normal, Fraction)
        assert isinstance(IntervalCert(), IntervalCert)
        assert render_standalone_lean(cert, ob, mathlib=False) == src

        proc = subprocess.run(
            [lean_bin, str(lean_file)],
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
        assert proc.returncode == 0, (
            f"bare lean failed on {name}:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
        _assert_clean_axioms_output(proc.stdout)


# }}}


# {{{ 3. Live Mathlib (mathlib-real) kernel replay tests (optional when Mathlib installed)


def test_mathlib_cancellation_rewrites_and_trapezoidal_exp(
    mathlib_session: tuple[object, str],
) -> None:
    """Replay ``1 - cos(x) = 2*sin(x/2)^2``, ``sqrt`` rationalization, and ``Real.exp`` bounds."""
    sess, _mathlib_root = mathlib_session
    a, b, x = Var("a"), Var("b"), Var("x")

    # 1. Half-angle trig cancellation-free identity: 1 - cos(x) == 2 * sin(x / 2)^2
    r_cos = replay_cancellation_rewrite_in_lean(
        1 - cos(x),
        2 * sin(x / 2) ** 2,
        params=(("x", Real),),
        check_in_lean=True,
        mathlib=True,
        session=sess,  # type: ignore[arg-type]
    )
    assert r_cos.status == "proved", r_cos.metadata
    assert r_cos.evidence_tier == EvidenceTier.LEAN_PROVED
    assert r_cos.metadata["lean_dialect"] == "mathlib-real"
    _assert_clean_lean_source(str(r_cos.metadata["lean_source"]))

    # 2. Square-root rationalization: sqrt(a) - sqrt(b) == (a - b) / (sqrt(a) + sqrt(b))
    r_sqrt = replay_cancellation_rewrite_in_lean(
        sqrt(a) - sqrt(b),
        Quotient(a - b, sqrt(a) + sqrt(b)),
        params=(("a", Real), ("b", Real)),
        hypotheses=(a >= 0, b >= 0, sqrt(a) + sqrt(b) > 0),
        check_in_lean=True,
        mathlib=True,
        session=sess,  # type: ignore[arg-type]
    )
    assert r_sqrt.status == "proved", r_sqrt.metadata
    assert r_sqrt.evidence_tier == EvidenceTier.LEAN_PROVED
    _assert_clean_lean_source(str(r_sqrt.metadata["lean_source"]))

    # 3. Genuine Real.exp periodic trapezoidal strip bound over ℝ
    trap = trapezoidal_strip_bound(Fraction(5, 32), 32, Fraction(3, 2))
    r_trap = replay_error_budget_in_lean(
        trap,
        tol=Fraction(1, 10**12),
        analytical=True,
        check_in_lean=True,
        mathlib=True,
        session=sess,  # type: ignore[arg-type]
    )
    assert r_trap.status == "proved", r_trap.metadata
    assert r_trap.evidence_tier == EvidenceTier.LEAN_PROVED
    assert "Real.exp" in str(r_trap.metadata["lean_source"])
    _assert_clean_lean_source(str(r_trap.metadata["lean_source"]))

    # 4. Multipole truncation bound over ℝ
    mp = multipole_truncation_bound(Fraction(1, 2), 12, Fraction(4))
    r_mp = replay_error_budget_in_lean(
        mp,
        tol=Fraction(1, 1000),
        analytical=True,
        check_in_lean=True,
        mathlib=True,
        session=sess,  # type: ignore[arg-type]
    )
    assert r_mp.status == "proved", r_mp.metadata
    assert r_mp.evidence_tier == EvidenceTier.LEAN_PROVED
    _assert_clean_lean_source(str(r_mp.metadata["lean_source"]))


# }}}
