"""Tests for Wave L5a: Higham FP64/FP32 forward rounding error certificates and
elementary transcendental Taylor-remainder / monotone interval enclosures replayed
into real Lean 4 kernel-checked ``lean-proved`` proofs.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path

import pytest

from lanky.backends.lean import (
    LeanOracle,
    LeanSession,
    UnsupportedTerm,
    export_lean_certificate,
    render_standalone_lean,
    replay_certificate_in_lean,
)
from lanky.functions import cos, sin
from lanky.ir import Abs, Var, exp, log, sqrt
from lanky.oracles.intervals import IntervalOracle, certify_higham_rounding
from lanky.prelude import Real
from lanky.proof_ir import (
    EvidenceTier,
    Obligation,
    RoundingCert,
    certificate_from_dict,
    certificate_to_dict,
    obligation_from_dict,
    obligation_to_dict,
)

ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}


def _assert_clean_lean_source(source: str) -> None:
    """Assert standalone Lean source has zero holes, custom axioms, or compiler-trust tactics."""
    assert "set_option autoImplicit false in" in source
    assert "#print axioms _root_.Lanky." in source
    for forbidden in ("sorry", "admit", "native_decide", "axiom "):
        assert forbidden not in source, f"forbidden token {forbidden!r} found in Lean source"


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
def lean_session() -> Iterator[object]:
    """Live core Lean 4 session (zero Mathlib)."""

    def without(reason: str) -> None:
        if os.environ.get("LANKY_LEAN_TEST_REQUIRED"):
            pytest.fail(f"LANKY_LEAN_TEST_REQUIRED is set, but {reason}", pytrace=False)
        pytest.skip(reason)

    if os.environ.get("LANKY_LEAN_DISABLE"):
        without("the Lean oracle is disabled by LANKY_LEAN_DISABLE")
    oracle = LeanOracle(timeout=float(os.environ.get("LANKY_LEAN_TEST_TIMEOUT", "120")))
    available, reason = oracle.availability()
    if not available:
        without(f"no Lean oracle here: {reason}")
    if not oracle.session.start():
        without(f"the Lean REPL could not be built: {oracle.session.error}")
    yield oracle.session
    oracle.close()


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


# ---------------------------------------------------------------------------
# 1. RoundingCert IR validation & lossless JSON serialization (no Lean needed)
# ---------------------------------------------------------------------------


def test_rounding_cert_validation_and_json_roundtrip() -> None:
    """``RoundingCert`` validates ``n * u < 1``, ``gamma_n``, and round-trips losslessly."""
    u64 = Fraction(1, 1 << 53)
    u32 = Fraction(1, 1 << 24)
    g64 = Fraction(64) * u64 / (1 - Fraction(64) * u64)

    rc = RoundingCert(u=u64, n=64, gamma_n=g64, scheme="dot_product")
    assert rc.precision == "fp64"
    assert rc.gamma_n == g64
    assert rc.upper_bound is None
    assert hash(rc) == hash(RoundingCert(u=u64, n=64, gamma_n=g64, scheme="dot_product"))

    rc_ub = RoundingCert(
        u=u64, n=64, gamma_n=g64, upper_bound=Fraction(1, 1 << 40), scheme="dot_product"
    )
    assert rc_ub.upper_bound == Fraction(1, 1 << 40)

    rc32 = RoundingCert(u=u32, n=16, scheme="summation")
    assert rc32.precision == "fp32"
    assert rc32.gamma_n == Fraction(16) * u32 / (1 - Fraction(16) * u32)

    # Validation guards
    with pytest.raises(ValueError, match="n \\* u < 1"):
        RoundingCert(u=Fraction(1, 4), n=4, scheme="summation")
    with pytest.raises(ValueError, match="gamma_n"):
        RoundingCert(u=u64, n=8, gamma_n=Fraction(1, 2), scheme="summation")
    with pytest.raises(ValueError, match="upper_bound"):
        RoundingCert(u=u64, n=8, upper_bound=Fraction(0), scheme="summation")
    with pytest.raises(ValueError, match="RoundingCert.scheme"):
        RoundingCert(u=u64, n=8, scheme="bogus")

    # Full Certificate & Obligation JSON round-trip for Higham dot product and Horner
    for kwargs in (
        dict(scheme="dot_product", n=64, precision="fp64"),
        dict(scheme="horner", degree=4, precision="fp32", fma=True),
        dict(scheme="gamma_bound", n=1024, precision="fp64"),
    ):
        ob, cert = certify_higham_rounding(**kwargs)
        assert cert.status == "proved"
        assert cert.evidence_tier == EvidenceTier.INTERVAL_PROVED
        assert isinstance(cert.proof.justification, RoundingCert)

        ob_rt = obligation_from_dict(json.loads(json.dumps(obligation_to_dict(ob))))
        cert_rt = certificate_from_dict(json.loads(json.dumps(certificate_to_dict(cert))))
        assert ob_rt == ob
        assert cert_rt == cert
        assert isinstance(cert_rt.proof.justification, RoundingCert)
        assert cert_rt.proof.justification == cert.proof.justification

    # OpaqueCall sin/cos Obligation JSON round-trip
    x = Var("x")
    ob_trig = Obligation(
        id="trig_serde_check",
        params=(("x", Real),),
        hypotheses=(x >= 0, x <= 1),
        goal=(sin(x) <= x) & (1 - x**2 / 2 <= cos(x)),
    )
    assert obligation_from_dict(json.loads(json.dumps(obligation_to_dict(ob_trig)))) == ob_trig


def test_evidence_tier_honesty_without_lean_execution(monkeypatch: pytest.MonkeyPatch) -> None:
    """No-check replay never upgrades to ``lean-proved``; missing Mathlib declines honestly."""
    ob_r, cert_r = certify_higham_rounding(scheme="gamma_bound", n=8, precision="fp64")
    no_check = replay_certificate_in_lean(cert_r, ob_r, check_in_lean=False)
    assert no_check.evidence_tier == EvidenceTier.INTERVAL_PROVED
    assert no_check.status == "proved"
    _assert_clean_lean_source(no_check.metadata["lean_source"])

    # Transcendental inequality without Mathlib must decline honestly (never fake lean-proved)
    monkeypatch.delenv("LANKY_LEAN_MATHLIB", raising=False)
    x = Var("x")
    ob_t = Obligation(
        id="exp_honest_decline",
        params=(("x", Real),),
        hypotheses=(x >= 0, x <= 1),
        goal=(exp(x) >= 1) & (exp(x) <= 3),
    )
    iv_t = IntervalOracle().prove_obligation(ob_t)
    assert iv_t.status == "proved"
    assert iv_t.evidence_tier == EvidenceTier.INTERVAL_PROVED
    declined = replay_certificate_in_lean(iv_t, ob_t, check_in_lean=True)
    assert declined.status == "declined"
    assert declined.evidence_tier is None
    with pytest.raises(UnsupportedTerm):
        replay_certificate_in_lean(iv_t, ob_t, check_in_lean=True, mathlib=False)


# ---------------------------------------------------------------------------
# 2. Live Lean 4 kernel replay of Higham FP64/FP32 rounding certs (core-rat)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("label", "kwargs"),
    [
        ("gamma_mono_fp64_n8", dict(scheme="gamma_monotonicity", n=8, precision="fp64")),
        ("gamma_bound_fp64_n8", dict(scheme="gamma_bound", n=8, precision="fp64")),
        ("gamma_bound_fp64_n1024", dict(scheme="gamma_bound", n=1024, precision="fp64")),
        ("gamma_bound_fp32_n64", dict(scheme="gamma_bound", n=64, precision="fp32")),
        ("fma_step_fp64_fused", dict(scheme="fma_step", precision="fp64", fma=True)),
        ("fma_step_fp64_unfused", dict(scheme="fma_step", precision="fp64", fma=False)),
        ("summation_fp64_n8", dict(scheme="summation", n=8, precision="fp64")),
        ("dot_product_fp64_n64", dict(scheme="dot_product", n=64, precision="fp64")),
        ("horner_fp64_deg4_unfused", dict(scheme="horner", degree=4, precision="fp64", fma=False)),
        ("horner_fp32_deg4_fma", dict(scheme="horner", degree=4, precision="fp32", fma=True)),
    ],
)
def test_higham_rounding_core_rat_lean_replay(
    lean_session: object, label: str, kwargs: dict[str, object]
) -> None:
    """Replay Higham FP64/FP32 rounding certificates into real Lean 4 ``lean-proved`` proofs."""
    ob, cert = certify_higham_rounding(**kwargs)
    assert cert.evidence_tier == EvidenceTier.INTERVAL_PROVED

    replayed = replay_certificate_in_lean(
        cert, ob, check_in_lean=True, mathlib=False, session=lean_session
    )
    assert replayed.status == "proved", f"{label} failed: {replayed.metadata}"
    assert replayed.evidence_tier == EvidenceTier.LEAN_PROVED
    assert replayed.metadata.get("replayed_from") == "interval-proved"
    assert replayed.metadata.get("lean_dialect") == "core-rat"
    _assert_clean_lean_source(replayed.metadata["lean_source"])


def test_higham_rounding_standalone_bare_lean_cli(tmp_path: Path) -> None:
    """Exported standalone ``.lean`` rounding proofs compile directly with bare ``lean`` CLI."""
    lean_bin = shutil.which("lean")
    if lean_bin is None:
        pytest.skip("bare 'lean' binary not found on PATH")

    for scheme, kwargs in (
        ("gamma_bound", dict(scheme="gamma_bound", n=1024, precision="fp64")),
        ("dot_product", dict(scheme="dot_product", n=64, precision="fp64")),
        ("horner", dict(scheme="horner", degree=4, precision="fp64", fma=False)),
    ):
        ob, cert = certify_higham_rounding(**kwargs)
        lean_file = tmp_path / f"higham_{scheme}.lean"
        export_lean_certificate(cert, ob, lean_file, mathlib=False)
        text = lean_file.read_text(encoding="utf-8")
        _assert_clean_lean_source(text)

        proc = subprocess.run(
            [lean_bin, str(lean_file)],
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
        assert proc.returncode == 0, (
            f"bare lean failed on {scheme}:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
        _assert_clean_axioms_output(proc.stdout)


# ---------------------------------------------------------------------------
# 3. Live Lean 4 / Mathlib replay of elementary transcendental inequalities
# ---------------------------------------------------------------------------


def _transcendental_cases() -> list[tuple[str, tuple[object, ...], object, str]]:
    x = Var("x")
    return [
        (
            "exp_monotone_box",
            (x >= 0, x <= 1),
            (exp(x) >= 1) & (exp(x) <= 3),
            "transcendental-monotone",
        ),
        (
            "exp_taylor_lower_nonneg",
            (x >= 0, x <= 1),
            exp(x) >= 1 + x + x**2 / 2,
            "transcendental-taylor",
        ),
        (
            "exp_taylor_remainder_abs",
            (x >= 0, x <= Fraction(1, 2)),
            Abs(exp(x) - (1 + x + x**2 / 2)) <= Fraction(1, 16),
            "transcendental-taylor",
        ),
        (
            "log_monotone_box",
            (x >= 1, x <= 2),
            (log(x) >= 0) & (log(x) <= 1),
            "transcendental-monotone",
        ),
        (
            "log_tangent_upper",
            (x >= Fraction(1, 2), x <= 2),
            log(x) <= x - 1,
            "transcendental-taylor",
        ),
        (
            "log_taylor_lower_mercator",
            (x >= 0, x <= Fraction(1, 2)),
            x - x**2 / 2 <= log(1 + x),
            "transcendental-taylor",
        ),
        (
            "sqrt_monotone_box",
            (x >= 2, x <= 3),
            (sqrt(x) >= Fraction(7, 5)) & (sqrt(x) <= Fraction(7, 4)),
            "transcendental-monotone",
        ),
        (
            "sqrt_taylor_upper",
            (x >= 0, x <= 1),
            sqrt(1 + x) <= 1 + x / 2,
            "transcendental-taylor",
        ),
        (
            "sin_linear_upper",
            (x >= 0, x <= 1),
            sin(x) <= x,
            "transcendental-taylor",
        ),
        (
            "sin_cubic_lower",
            (x >= 0, x <= 1),
            x - x**3 / 6 <= sin(x),
            "transcendental-taylor",
        ),
        (
            "sin_taylor_remainder_abs",
            (x >= Fraction(-1, 2), x <= Fraction(1, 2)),
            Abs(sin(x) - (x - x**3 / 6)) <= Fraction(1, 3000),
            "transcendental-taylor",
        ),
        (
            "cos_quad_lower",
            (x >= -1, x <= 1),
            1 - x**2 / 2 <= cos(x),
            "transcendental-taylor",
        ),
        (
            "cos_taylor_remainder_abs",
            (x >= Fraction(-1, 2), x <= Fraction(1, 2)),
            Abs(cos(x) - (1 - x**2 / 2)) <= Fraction(1, 256),
            "transcendental-taylor",
        ),
        (
            "cos_monotone_box",
            (x >= 0, x <= Fraction(1, 2)),
            (cos(x) >= Fraction(4, 5)) & (cos(x) <= 1),
            "transcendental-taylor",
        ),
    ]


@pytest.mark.parametrize(
    ("label", "hyps", "goal", "expected_scheme"),
    _transcendental_cases(),
    ids=[c[0] for c in _transcendental_cases()],
)
def test_transcendental_mathlib_lean_replay(
    mathlib_session: tuple[object, str],
    label: str,
    hyps: tuple[object, ...],
    goal: object,
    expected_scheme: str,
) -> None:
    """Replay ``exp``/``log``/``sqrt``/``sin``/``cos`` enclosures into Mathlib ``lean-proved``."""
    sess, _mathlib_root = mathlib_session
    ob = Obligation(id=label, params=(("x", Real),), hypotheses=hyps, goal=goal)
    iv = IntervalOracle().prove_obligation(ob)
    assert iv.status == "proved", f"IntervalOracle failed on {label}: {iv.metadata}"
    assert iv.evidence_tier == EvidenceTier.INTERVAL_PROVED
    assert iv.proof.justification.scheme == expected_scheme

    replayed = replay_certificate_in_lean(
        iv, ob, check_in_lean=True, mathlib=True, session=sess
    )
    assert replayed.status == "proved", f"Lean replay failed on {label}: {replayed.metadata}"
    assert replayed.evidence_tier == EvidenceTier.LEAN_PROVED
    assert replayed.metadata.get("replayed_from") == "interval-proved"
    assert replayed.metadata.get("lean_dialect") == "mathlib-real"
    _assert_clean_lean_source(replayed.metadata["lean_source"])


@pytest.mark.parametrize(
    ("label", "kwargs"),
    [
        ("mathlib_gamma_mono", dict(scheme="gamma_monotonicity", n=8, precision="fp64")),
        ("mathlib_summation_fp32", dict(scheme="summation", n=16, precision="fp32")),
        ("mathlib_dot_fp64", dict(scheme="dot_product", n=64, precision="fp64")),
        ("mathlib_horner_fp64", dict(scheme="horner", degree=8, precision="fp64", fma=False)),
    ],
)
def test_higham_rounding_mathlib_real_replay(
    mathlib_session: tuple[object, str], label: str, kwargs: dict[str, object]
) -> None:
    """Verify Higham FP64/FP32 rounding certificates also replay cleanly over Mathlib ``ℝ``."""
    sess, _mathlib_root = mathlib_session
    ob, cert = certify_higham_rounding(**kwargs)
    replayed = replay_certificate_in_lean(
        cert, ob, check_in_lean=True, mathlib=True, session=sess
    )
    assert replayed.status == "proved", f"{label} failed: {replayed.metadata}"
    assert replayed.evidence_tier == EvidenceTier.LEAN_PROVED
    assert replayed.metadata.get("replayed_from") == "interval-proved"
    assert replayed.metadata.get("lean_dialect") == "mathlib-real"
    _assert_clean_lean_source(replayed.metadata["lean_source"])


def test_transcendental_standalone_lake_env_lean_cli(
    mathlib_session: tuple[object, str], tmp_path: Path
) -> None:
    """Exported Mathlib transcendental ``.lean`` proof compiles directly via ``lake env lean``."""
    _sess, mathlib_root = mathlib_session
    lake_bin = shutil.which("lake")
    if lake_bin is None:
        pytest.skip("'lake' binary not found on PATH")

    x = Var("x")
    ob = Obligation(
        id="exp_taylor_cli_export",
        params=(("x", Real),),
        hypotheses=(x >= 0, x <= Fraction(1, 2)),
        goal=Abs(exp(x) - (1 + x + x**2 / 2)) <= Fraction(1, 16),
    )
    iv = IntervalOracle().prove_obligation(ob)
    assert iv.status == "proved"
    src = render_standalone_lean(iv, ob, mathlib=True)
    _assert_clean_lean_source(src)

    lean_file = tmp_path / "exp_taylor_cli_export.lean"
    lean_file.write_text(src, encoding="utf-8")
    proc = subprocess.run(
        [lake_bin, "env", "lean", str(lean_file)],
        cwd=mathlib_root,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, (
        f"lake env lean failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    _assert_clean_axioms_output(proc.stdout)
