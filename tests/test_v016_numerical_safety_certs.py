"""Tests for Wave W1 (lanky v0.16) numerical-safety & HPC certificates.

Covers:
1. ``CancellationAudit`` + ``CondBoundCert`` + cancellation-avoiding E-graph rules
   (including near-node Lagrange ``1/(x - x_j)`` cancellation and barycentric derivative
   subtractive blowup).
2. ``FloatFormatCert`` for IEEE-754 ``f16`` / ``bf16`` / ``f32`` / ``f64`` overflow,
   underflow, and subnormal-trap detection (including ``~1e-40`` FP32 subnormals).
3. ``ErrorBudgetCert`` in ``lanky.proof_ir`` (periodic trapezoidal strip, Bernstein
   ellipse, multipole truncation) with exact interval bounds, serde, and digests.
4. One-call ``lanky.libraries.hpc.certify_csr_disjoint_writes`` helper +
   ``csr_monotone_disjoint_writes`` formal claim.
5. Cold-import latency (< 5 ms), isolation, and < 1,000 LOC guards.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

import lanky
import lanky.libraries as libraries
import lanky.proof_ir as proof_ir
from lanky.diagnose import (
    CancellationAudit,
    CondBoundCert,
    audit_cancellation,
)
from lanky.egraph import (
    CANCELLATION_RULES,
    RING_RULES,
    CancellationCostModel,
    replay_proof,
    rewrite_cancellation_free,
    verify_cancellation_rewrite,
)
from lanky.intervals import (
    IEEE_FORMATS,
    FloatFormatCert,
    certify_float_format,
    resolve_float_format,
)
from lanky.ir import (
    Call,
    Quotient,
    Var,
    exp,
    log,
    structurally_equal,
)
from lanky.proof_ir import (
    ERROR_BUDGET_MODELS,
    AssertStep,
    CaseSplit,
    Certificate,
    Discharge,
    ErrorBudgetCert,
    EvidenceTier,
    Justification,
    LemmaRef,
    bernstein_ellipse_bound,
    multipole_truncation_bound,
    trapezoidal_strip_bound,
)

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
SRC_ROOT = SRC_DIR / "lanky"


# {{{ 1. CancellationAudit, CondBoundCert, and cancellation-avoiding E-graph rules


def test_cancellation_audit_detects_near_node_lagrange_and_barycentric_deriv() -> None:
    """Near-node ``1 / (x - x_j)`` and barycentric derivative subtraction trigger hotspots."""
    x, x_j = Var("x"), Var("x_j")

    # 1. Near-node 1 / (x - x_j): x close to x_j = 1/2 (gap 1e-6 .. 1e-5)
    expr_inv = Quotient(1, x - x_j)
    boxes = {
        "x": (Fraction(1, 2) + Fraction(1, 10**6), Fraction(1, 2) + Fraction(1, 10**5)),
        "x_j": Fraction(1, 2),
    }
    auditor = CancellationAudit(max_cond=Fraction(10**4), max_subdivisions=16)
    cert = auditor.audit(expr_inv, boxes)

    assert isinstance(cert, CondBoundCert)
    assert not cert.cancellation_free
    assert cert.is_refuted
    assert cert.evidence_tier == EvidenceTier.REFUTED
    assert cert.counterexample is not None
    assert cert.max_cond_upper is not None and cert.max_cond_upper >= Fraction(10**5)
    assert cert.max_digits_lost >= 5.0
    ops = {h.op for h in cert.hotspots}
    assert "sub" in ops
    assert "div" in ops
    assert any(
        h.witness is not None and (h.witness_cond or 0) >= Fraction(10**5)
        for h in cert.hotspots
    )

    # JSON round-trip and digest determinism
    rt = CondBoundCert.from_dict(json.loads(json.dumps(cert.to_dict(), sort_keys=True)))
    assert rt == cert
    assert rt.digest() == cert.digest()
    cert_rt = Certificate.from_dict(json.loads(json.dumps(cert.certificate.to_dict())))
    assert cert_rt == cert.certificate

    # 2. Naive barycentric derivative difference: -1/(x - x_j) - (-1/(x - x_j)^2)/(1/(x - x_j) + 1)
    d = x - x_j
    bary_diff = Quotient(-1, d) - Quotient(Quotient(-1, d * d), Quotient(1, d) + 1)
    cert_bary = audit_cancellation(bary_diff, boxes, max_cond=Fraction(10**4))
    assert not cert_bary.cancellation_free
    assert cert_bary.is_refuted
    assert cert_bary.max_digits_lost >= 5.0


def test_cancellation_audit_certifies_well_conditioned_and_catches_pole() -> None:
    """Well-separated subtraction is interval-proved safe; zero-crossing pole is unbounded."""
    a, b = Var("a"), Var("b")

    # Safe: a in [10, 12], b in [1, 2] -> cond = (|a|+|b|)/|a-b| <= 14/8 = 1.75 << 100
    safe_cert = audit_cancellation(
        a - b,
        {"a": (10, 12), "b": (1, 2)},
        max_cond=Fraction(100),
    )
    assert safe_cert.cancellation_free
    assert safe_cert.is_proved
    assert safe_cert.evidence_tier == EvidenceTier.INTERVAL_PROVED
    assert safe_cert.hotspots == ()
    assert safe_cert.max_cond_upper is not None and safe_cert.max_cond_upper <= Fraction(2)

    # Pole / zero-crossing: 1 / (a - b) with a in [0, 2], b = 1 -> denominator hits 0
    pole_cert = audit_cancellation(
        Quotient(1, a - b),
        {"a": (0, 2), "b": 1},
        max_cond=Fraction(100),
    )
    assert not pole_cert.cancellation_free
    assert pole_cert.max_cond_upper is None
    assert math.isinf(pole_cert.max_digits_lost)
    assert pole_cert.is_refuted
    assert pole_cert.counterexample is not None
    # Round-trips cleanly even with math.inf / None cond_upper
    rt = CondBoundCert.from_dict(json.loads(json.dumps(pole_cert.to_dict())))
    assert rt.max_cond_upper is None
    assert math.isinf(rt.max_digits_lost)
    assert rt.digest() == pole_cert.digest()


def test_egraph_cancellation_rules_with_interval_checked_equivalence() -> None:
    """``exp(x) - 1 -> expm1(x)``, ``log(1 + x) -> log1p(x)``, and ``a**2 - b**2`` factoring."""
    x, a, b = Var("x"), Var("a"), Var("b")
    all_rules = RING_RULES + CANCELLATION_RULES

    # 1. exp(x) - 1 -> expm1(x) on tiny x in [-1e-6, 1e-6]
    expr_exp = exp(x) - 1
    small_box = {"x": (Fraction(-1, 10**6), Fraction(1, 10**6))}
    res_exp = rewrite_cancellation_free(expr_exp, small_box)
    assert res_exp.changed
    assert structurally_equal(res_exp.rewritten_term, Call(Var("expm1"), (x,)))
    assert res_exp.interval_verified is True
    assert res_exp.difference_bounds is not None
    assert res_exp.difference_bounds[0] <= 0 <= res_exp.difference_bounds[1]
    assert res_exp.certificate is not None
    assert res_exp.certificate.evidence_tier == EvidenceTier.EGRAPH_PROVED
    assert replay_proof(res_exp.proof, all_rules)
    assert "real.expm1_def" in res_exp.proof.lemmas_used

    # 2. log(1 + x) -> log1p(x) on small x > -1
    expr_log = log(1 + x)
    res_log = rewrite_cancellation_free(expr_log, small_box)
    assert res_log.changed
    assert structurally_equal(res_log.rewritten_term, Call(Var("log1p"), (x,)))
    assert res_log.interval_verified is True
    assert replay_proof(res_log.proof, all_rules)
    assert "real.log1p_def" in res_log.proof.lemmas_used

    # Domain violation: log(1 + x) on x in [-2, -1] is rejected cleanly by interval check
    bad_log = rewrite_cancellation_free(expr_log, {"x": (-2, -1)})
    assert not bad_log.changed
    assert bad_log.interval_verified is False

    # 3. a**2 - b**2 -> (a - b) * (a + b) when a, b are close (canceling regime)
    expr_sq = a**2 - b**2
    near_boxes = {
        "a": (Fraction(1000, 1000), Fraction(1001, 1000)),
        "b": (Fraction(999, 1000), Fraction(1000, 1000)),
    }
    res_sq = rewrite_cancellation_free(expr_sq, near_boxes)
    assert res_sq.changed
    assert res_sq.interval_verified is True
    assert replay_proof(res_sq.proof, all_rules)
    assert "ring.diff_of_squares" in res_sq.proof.lemmas_used

    # When a and b are well-separated (no cancellation, wider factored interval), keep original!
    far_boxes = {"a": (10, 11), "b": (0, 1)}
    res_far = rewrite_cancellation_free(expr_sq, far_boxes)
    assert not res_far.changed
    assert res_far.interval_verified is True

    # Standalone interval equivalence verifier catches inequivalent expressions
    ok_same, diff_same, _, _, _ = verify_cancellation_rewrite(
        a**2 - b**2, (a - b) * (a + b), near_boxes
    )
    assert ok_same and diff_same is not None and diff_same[0] <= 0 <= diff_same[1]
    ok_bad, _, _, _, _ = verify_cancellation_rewrite(
        a**2 - b**2, (a - b) * (a - b), far_boxes
    )
    assert not ok_bad

    # CancellationAudit automatically surfaces the expm1 suggestion on exp(x) - 1!
    audit_exp = audit_cancellation(
        exp(x) - 1,
        {"x": (Fraction(1, 10**6), Fraction(2, 10**6))},
        max_cond=Fraction(10**4),
    )
    assert not audit_exp.cancellation_free
    assert audit_exp.suggested_rewrite is not None
    assert structurally_equal(audit_exp.suggested_rewrite, Call(Var("expm1"), (x,)))
    assert isinstance(CancellationCostModel(), CancellationCostModel)


# }}}


# {{{ 2. FloatFormatCert (f16 / bf16 / f32 / f64 overflow, underflow & subnormals)


def test_float_format_specs_exact_ieee754_constants() -> None:
    """Exact rational IEEE-754 bounds for f16, bf16, f32, and f64 match standard definitions."""
    assert set(IEEE_FORMATS) == {"f16", "bf16", "f32", "f64"}
    assert IEEE_FORMATS["f16"].max_finite == Fraction(65504)
    assert IEEE_FORMATS["f16"].min_normal == Fraction(1, 1 << 14)
    assert IEEE_FORMATS["f16"].min_subnormal == Fraction(1, 1 << 24)
    assert IEEE_FORMATS["bf16"].min_normal == Fraction(1, 1 << 126)
    assert IEEE_FORMATS["f32"].min_normal == Fraction(1, 1 << 126)
    assert IEEE_FORMATS["f32"].min_subnormal == Fraction(1, 1 << 149)
    assert IEEE_FORMATS["f64"].min_normal == Fraction(1, 1 << 1022)
    assert IEEE_FORMATS["f64"].min_subnormal == Fraction(1, 1 << 1074)
    assert resolve_float_format("fp32") == IEEE_FORMATS["f32"]
    assert resolve_float_format("bfloat16") == IEEE_FORMATS["bf16"]


def test_float_format_cert_detects_fp32_subnormals_and_f16_overflow() -> None:
    """Catches ``1e-40`` FP32 subnormal traps (``136x`` x86 slowdown) and FP16 overflow."""
    x, y = Var("x"), Var("y")

    # 1. FP32 subnormal trap: exp(-92) ~ 1.1e-40 lies in [1.4e-45, 1.175e-38)
    expr_tail = exp(-x)
    cert_sub = certify_float_format(expr_tail, {"x": (91, 93)}, fmt="f32")
    assert isinstance(cert_sub, FloatFormatCert)
    assert cert_sub.overflow_free
    assert not cert_sub.subnormal_free
    assert not cert_sub.underflow_free
    assert cert_sub.risk_kind == "subnormal_risk"
    assert cert_sub.needs_ftz_or_rescale is True
    assert cert_sub.recommended_format == "f64"
    assert cert_sub.is_refuted
    assert cert_sub.evidence_tier == EvidenceTier.REFUTED
    assert cert_sub.counterexample is not None
    # FTZ error bound is tiny (<= min_normal ~ 1.175e-38), so safe for tol=1e-5!
    assert cert_sub.ftz_error_bound <= IEEE_FORMATS["f32"].min_normal
    assert cert_sub.ftz_safe_for_tol(Fraction(1, 10**5))
    assert not cert_sub.ftz_safe_for_tol(Fraction(1, 10**45))

    # Same expression in f64 is strictly NORMAL_SAFE (interval-proved!)
    cert_f64 = certify_float_format(expr_tail, {"x": (91, 93)}, fmt="f64")
    assert cert_f64.overflow_free and cert_f64.underflow_free and cert_f64.subnormal_free
    assert cert_f64.risk_kind == "normal_safe"
    assert cert_f64.needs_ftz_or_rescale is False
    assert cert_f64.recommended_format == "f64"
    assert cert_f64.is_proved
    assert cert_f64.evidence_tier == EvidenceTier.INTERVAL_PROVED
    assert cert_f64.ftz_error_bound == Fraction(0)

    # 2. Direct 1e-40 value in f32
    cert_1e40 = certify_float_format(
        x * y,
        {"x": (Fraction(1, 10**20), Fraction(2, 10**20)), "y": Fraction(1, 10**20)},
        fmt="f32",
    )
    assert cert_1e40.overflow_free
    assert not cert_1e40.subnormal_free
    assert cert_1e40.recommended_format == "f64"

    # 3. f16 intermediate overflow: (x * x) / 1000 with x in [300, 400]
    # Root output is [90, 160] (fits f16), but intermediate x*x in [90000, 160000] > 65504!
    cert_f16 = certify_float_format((x * x) / 1000, {"x": (300, 400)}, fmt="f16")
    assert not cert_f16.overflow_free
    assert cert_f16.risk_kind == "overflow_risk"
    assert cert_f16.recommended_format == "f32"
    assert cert_f16.needs_ftz_or_rescale is True
    assert cert_f16.is_refuted
    assert any("x * x" in h.expr_str or "x*x" in h.expr_str for h in cert_f16.hotspots)

    # Exact zero is normal-safe (not flagged as subnormal/underflow)
    cert_zero = certify_float_format(x, {"x": 0}, fmt="f16")
    assert cert_zero.overflow_free and cert_zero.underflow_free and cert_zero.subnormal_free
    assert cert_zero.is_proved

    # JSON round-trip and digest determinism
    rt = FloatFormatCert.from_dict(json.loads(json.dumps(cert_sub.to_dict(), sort_keys=True)))
    assert rt == cert_sub
    assert rt.digest() == cert_sub.digest()
    assert (
        Certificate.from_dict(json.loads(json.dumps(cert_f64.certificate.to_dict())))
        == cert_f64.certificate
    )


# }}}


# {{{ 3. ErrorBudgetCert in lanky.proof_ir (rigorous interval truncation bounds)


def test_error_budget_certs_interval_soundness_serde_and_digest() -> None:
    """All 3 classical error-budget models evaluate rigorously and round-trip via ProofIR serde."""
    assert ERROR_BUDGET_MODELS == frozenset(
        {"trapezoidal_strip", "bernstein_ellipse", "multipole_truncation"}
    )

    # 1. Periodic trapezoidal strip bound: 2 * M * exp(-2 * pi * a * N)
    # Barnett's 5h rule: a = 5/N -> 2 * pi * 5 = 10*pi ~ 31.416 -> exp(-10*pi) ~ 2.27e-14
    a_strip = Fraction(5, 32)
    n_nodes = 32
    m_val = Fraction(3, 2)
    trap = trapezoidal_strip_bound(a_strip, n_nodes, m_val)
    assert isinstance(trap, ErrorBudgetCert)
    assert isinstance(trap, Justification)
    assert trap.model == "trapezoidal_strip"
    from decimal import Decimal, localcontext

    expected_trap = 2.0 * float(m_val) * math.exp(-2.0 * math.pi * float(a_strip) * n_nodes)
    with localcontext() as ctx:
        ctx.prec = 50
        pi_50 = Decimal("3.1415926535897932384626433832795028841971693993751")
        true_val = Decimal(3) * (-Decimal(10) * pi_50).exp()
        assert trap.bound_lo is not None
        lo_dec = Decimal(trap.bound_lo.numerator) / Decimal(trap.bound_lo.denominator)
        hi_dec = Decimal(trap.bound.numerator) / Decimal(trap.bound.denominator)
        assert lo_dec <= true_val <= hi_dec
    assert float(trap.bound) == pytest.approx(expected_trap, rel=1e-13)
    assert trap.meets_tolerance(Fraction(1, 10**12))
    assert not trap.meets_tolerance(Fraction(1, 10**15))

    # Very large exponent (a * N > EXP_LIMIT) still succeeds via factored interval power!
    trap_huge = trapezoidal_strip_bound(Fraction(1, 2), 10_000, 1)
    assert trap_huge.bound > 0
    assert trap_huge.meets_tolerance(Fraction(1, 10**100))

    # 2. Bernstein ellipse bound: 2 * M * rho**(-p) / (rho - 1)
    bern = bernstein_ellipse_bound(Fraction(3, 2), 20, Fraction(5, 2))
    assert bern.model == "bernstein_ellipse"
    exact_bern = (2 * Fraction(5, 2)) / (Fraction(3, 2) ** 20 * Fraction(1, 2))
    assert bern.bound == exact_bern
    assert bern.bound_lo == exact_bern
    assert bern.meets_tolerance(Fraction(1, 100))

    # 3. Multipole / local-ball truncation bound: M * (r/R)**(p+1) / (1 - r/R)
    ratio = Fraction(1, 2)
    mp = multipole_truncation_bound(ratio, 12, Fraction(4))
    assert mp.model == "multipole_truncation"
    exact_mp = Fraction(4) * (Fraction(1, 2) ** 13) / Fraction(1, 2)
    assert mp.bound == exact_mp
    assert mp.bound_lo == exact_mp
    assert mp.meets_tolerance(Fraction(1, 1000))

    # ProofIR serde round-trip + deterministic digest for both Justification & Certificate
    for eb in (trap, bern, mp):
        raw_j = json.dumps(eb.to_dict(), sort_keys=True)
        rt_j = Justification.from_dict(json.loads(raw_j))
        assert rt_j == eb
        assert isinstance(rt_j, ErrorBudgetCert)
        assert rt_j.digest() == eb.digest()
        assert len(eb.digest()) == 64

        cert_ok = eb.to_certificate()
        assert cert_ok.is_proved
        assert cert_ok.evidence_tier == EvidenceTier.INTERVAL_PROVED
        assert isinstance(cert_ok.proof, Discharge)
        assert cert_ok.proof.justification == eb
        rt_c = Certificate.from_dict(json.loads(json.dumps(cert_ok.to_dict(), sort_keys=True)))
        assert rt_c == cert_ok
        assert rt_c.digest() == cert_ok.digest()

    # Stricter tolerance than bound yields honest unproved certificate (never fake proof/refutation)
    cert_strict = mp.to_certificate(tol=Fraction(1, 10**12))
    assert cert_strict.status == "unproved"
    assert cert_strict.evidence_tier is None
    assert not cert_strict.is_proved
    assert not cert_strict.is_refuted

    # Invalid parameter validation
    with pytest.raises(ValueError):
        trapezoidal_strip_bound(0, 10, 1)
    with pytest.raises(ValueError):
        bernstein_ellipse_bound(1, 10, 1)
    with pytest.raises(ValueError):
        multipole_truncation_bound(1, 10, 1)


# }}}


# {{{ 4. lanky.libraries.hpc 1-line CSR DisjointWriteContract helper


def test_hpc_csr_disjoint_writes_helper_and_claim() -> None:
    """One-call ``lanky.libraries.hpc.certify_csr_disjoint_writes`` emits a ProofIR Certificate."""
    hpc_lib = libraries.hpc

    # Formal claim executes concretely on valid CSR scans
    assert hpc_lib.csr_monotone_disjoint_writes(4, [2, 0, 3, 1], [0, 2, 2, 5, 6])
    assert hpc_lib.csr_monotone_disjoint_writes(0, [], [0])

    # One-call ProofIR Certificate helper ready for LIRSchedule.parallelize_disjoint
    cert = hpc_lib.certify_csr_disjoint_writes(
        "rowptr", "i", "j", buffers=("out_vals", "out_idx")
    )
    assert isinstance(cert, Certificate)
    assert cert.is_proved
    assert cert.status == "proved"
    assert cert.evidence_tier == EvidenceTier.ISL_DECIDED
    assert cert.backend == "hpc"
    assert cert.metadata["contract_kind"] == "disjoint_writes"
    assert cert.metadata["rowptr_var"] == "rowptr"
    assert cert.metadata["loop_var"] == "i"
    assert cert.metadata["other_loop_var"] == "j"
    assert cert.metadata["buffers"] == ("out_vals", "out_idx")
    assert cert.metadata["claim"] == "csr_monotone_disjoint_writes"

    assert isinstance(cert.proof, AssertStep)
    assert isinstance(cert.proof.justification, LemmaRef)
    assert cert.proof.justification.citation == "csr_monotone_disjoint_writes"
    assert isinstance(cert.proof.rest, CaseSplit)

    # Works with Var arguments too and produces identical digest
    cert_vars = hpc_lib.certify_csr_disjoint_writes(
        Var("rowptr"), Var("i"), Var("j"), buffers=("out_vals", "out_idx")
    )
    assert cert_vars == cert
    assert cert_vars.digest() == cert.digest()

    # Full JSON round-trip via ProofIR serde
    rt = Certificate.from_dict(json.loads(json.dumps(cert.to_dict(), sort_keys=True)))
    assert rt == cert
    assert rt.digest() == cert.digest()

    # Rejects identical loop variables i == j
    with pytest.raises(ValueError, match="distinct"):
        hpc_lib.certify_csr_disjoint_writes("rowptr", "i", "i")


# }}}


# {{{ 5. Cold-import latency (< 5 ms), lazy exports, and < 1,000 LOC guard


def test_cold_imports_stay_under_5ms_and_lazy_exports_work() -> None:
    """``lanky``, ``lanky.ir``, and ``lanky.proof_ir`` cold-import in < 5 ms with zero leaks."""
    env = {**os.environ, "PYTHONPATH": str(SRC_DIR)}
    for mod in ("lanky", "lanky.ir", "lanky.proof_ir"):
        code = (
            "import sys, time\n"
            "t0 = time.perf_counter()\n"
            f"import {mod}\n"
            "ms = (time.perf_counter() - t0) * 1000.0\n"
            "for bad in ('pymbolic', 'numpy', 'sympy', 'lean_interact', 'lanky.backends.lean'):\n"
            "    assert bad not in sys.modules, f'eagerly imported {bad}'\n"
            "print(f'{ms:.3f}')\n"
        )
        # Take minimum across 3 cold subprocesses to avoid scheduler jitter.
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

    # Lazy top-level re-exports resolve identically
    assert lanky.ErrorBudgetCert is ErrorBudgetCert
    assert lanky.trapezoidal_strip_bound is trapezoidal_strip_bound
    assert lanky.bernstein_ellipse_bound is bernstein_ellipse_bound
    assert lanky.multipole_truncation_bound is multipole_truncation_bound
    assert lanky.FloatFormatCert is FloatFormatCert
    assert lanky.certify_float_format is certify_float_format
    assert lanky.CancellationAudit is CancellationAudit
    assert lanky.CondBoundCert is CondBoundCert
    assert lanky.audit_cancellation is audit_cancellation
    assert lanky.CANCELLATION_RULES is CANCELLATION_RULES
    assert lanky.rewrite_cancellation_free is rewrite_cancellation_free
    assert lanky.certify_csr_disjoint_writes is libraries.hpc.certify_csr_disjoint_writes
    assert proof_ir.ErrorBudgetCert is ErrorBudgetCert


def test_all_v016_new_and_modified_modules_strictly_below_1000_loc() -> None:
    """Hard invariant: every new or modified module in Wave W1 is strictly < 1,000 LOC."""
    touched = (
        SRC_ROOT / "__init__.py",
        SRC_ROOT / "hpc.py",
        SRC_ROOT / "oracles" / "hpc.py",
        SRC_ROOT / "proof_ir" / "__init__.py",
        SRC_ROOT / "proof_ir" / "error_budget.py",
        SRC_ROOT / "proof_ir" / "serde.py",
        SRC_ROOT / "intervals" / "__init__.py",
        SRC_ROOT / "intervals" / "float_format.py",
        SRC_ROOT / "diagnose" / "__init__.py",
        SRC_ROOT / "diagnose" / "cancellation.py",
        SRC_ROOT / "egraph" / "__init__.py",
        SRC_ROOT / "egraph" / "cancellation.py",
    )
    for path in touched:
        loc = len(path.read_text(encoding="utf-8").splitlines())
        assert loc < 1000, f"{path.relative_to(SRC_DIR)} has {loc} LOC (>= 1000)"


# }}}
