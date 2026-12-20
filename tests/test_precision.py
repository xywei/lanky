"""Tests for lanky.precision: exact mixed-precision error bounds and dynamic-range safety."""

from __future__ import annotations

import json
import math
import sys
from dataclasses import FrozenInstanceError
from fractions import Fraction

import numpy as np
import pytest

import lanky
from lanky import (
    BF16,
    FP8_E4M3,
    FP8_E5M2,
    FP16,
    FP32,
    FP64,
    INT8,
    NVFP4_E2M1,
    TF32,
    W7A8,
    Fact,
    Ledger,
    PrecisionFormat,
    Status,
    check_precision_budget,
    diagnostics,
    dot_error_bound,
    dynamic_range_safe,
    explain,
    select_minimal_precision,
)
from lanky.precision import (
    DECIDED_BY,
    DEFAULT_PRECISION_CANDIDATES,
    FORMATS,
    gamma_n,
)


class TestFormatSpecifications:
    """Exact IEEE-754, OCP FP8, NVIDIA NVFP4, and integer format constants."""

    def test_top_level_exports(self) -> None:
        required = (
            "PrecisionFormat",
            "FP64",
            "FP32",
            "TF32",
            "FP16",
            "BF16",
            "FP8_E4M3",
            "FP8_E5M2",
            "NVFP4_E2M1",
            "INT8",
            "W7A8",
            "dot_error_bound",
            "dynamic_range_safe",
            "check_precision_budget",
            "select_minimal_precision",
        )
        for name in required:
            assert hasattr(lanky, name), name
            assert name in lanky.__all__, name

    def test_all_ten_formats_registered(self) -> None:
        assert set(FORMATS) == {
            "FP64",
            "FP32",
            "TF32",
            "FP16",
            "BF16",
            "FP8_E4M3",
            "FP8_E5M2",
            "NVFP4_E2M1",
            "INT8",
            "W7A8",
        }
        for fmt in FORMATS.values():
            assert isinstance(fmt, PrecisionFormat)
            assert isinstance(fmt.unit_roundoff, Fraction)
            assert isinstance(fmt.max_finite, Fraction)
            assert isinstance(fmt.min_normal, Fraction)
            assert fmt.unit_roundoff == Fraction(1, 1 << (fmt.mantissa_bits + 1))
            assert fmt.machine_epsilon == 2 * fmt.unit_roundoff
            assert fmt.min_normal <= fmt.max_finite

    def test_ieee_formats_match_hardware_finfo(self) -> None:
        # FP64 vs Python sys.float_info
        assert FP64.mantissa_bits == 52
        assert FP64.exponent_bits == 11
        assert FP64.bit_width == 64
        assert FP64.unit_roundoff == Fraction(1, 1 << 53)
        assert float(FP64.unit_roundoff) == sys.float_info.epsilon / 2
        assert float(FP64.max_finite) == sys.float_info.max
        assert float(FP64.min_normal) == sys.float_info.min
        assert FP64.max_finite == Fraction(sys.float_info.max)

        # FP32 vs numpy.float32
        f32 = np.finfo(np.float32)
        assert FP32.mantissa_bits == 23
        assert FP32.exponent_bits == 8
        assert FP32.bit_width == 32
        assert FP32.unit_roundoff == Fraction(1, 1 << 24)
        assert float(FP32.unit_roundoff) == float(f32.eps) / 2
        assert float(FP32.max_finite) == float(f32.max)
        assert float(FP32.min_normal) == float(f32.tiny)
        assert FP32.max_finite == Fraction(float(f32.max))

        # FP16 vs numpy.float16
        f16 = np.finfo(np.float16)
        assert FP16.mantissa_bits == 10
        assert FP16.exponent_bits == 5
        assert FP16.bit_width == 16
        assert FP16.unit_roundoff == Fraction(1, 2048)
        assert FP16.max_finite == Fraction(65504, 1)
        assert float(FP16.max_finite) == float(f16.max)
        assert FP16.min_normal == Fraction(1, 16384)
        assert float(FP16.min_normal) == float(f16.tiny)

    def test_tf32_and_bf16_specs(self) -> None:
        # TF32: FP32 exponent range + FP16 mantissa precision
        assert TF32.mantissa_bits == 10
        assert TF32.exponent_bits == 8
        assert TF32.bit_width == 19
        assert TF32.unit_roundoff == FP16.unit_roundoff
        assert TF32.min_normal == FP32.min_normal
        assert TF32.max_finite == Fraction(2047 << 117, 1)

        # BF16: FP32 exponent range + 7 mantissa bits
        assert BF16.mantissa_bits == 7
        assert BF16.exponent_bits == 8
        assert BF16.bit_width == 16
        assert BF16.unit_roundoff == Fraction(1, 256)
        assert BF16.min_normal == FP32.min_normal
        assert BF16.max_finite == Fraction(255 << 120, 1)

    def test_ocp_fp8_specs(self) -> None:
        # E4M3 (E4M3FN): bias 7, no Inf, max = 1.75 * 2^8 = 448, min_normal = 2^-6
        assert FP8_E4M3.mantissa_bits == 3
        assert FP8_E4M3.exponent_bits == 4
        assert FP8_E4M3.bit_width == 8
        assert FP8_E4M3.unit_roundoff == Fraction(1, 16)
        assert FP8_E4M3.max_finite == Fraction(448, 1)
        assert FP8_E4M3.min_normal == Fraction(1, 64)
        assert not FP8_E4M3.is_block_scaled

        # E5M2: bias 15, IEEE Inf/NaN, max = 1.75 * 2^15 = 57344, min_normal = 2^-14
        assert FP8_E5M2.mantissa_bits == 2
        assert FP8_E5M2.exponent_bits == 5
        assert FP8_E5M2.bit_width == 8
        assert FP8_E5M2.unit_roundoff == Fraction(1, 8)
        assert FP8_E5M2.max_finite == Fraction(57344, 1)
        assert FP8_E5M2.min_normal == Fraction(1, 16384)

    def test_nvfp4_and_integer_specs(self) -> None:
        # NVFP4_E2M1: block-16 E2M1 with FP8_E4M3 scale
        assert NVFP4_E2M1.mantissa_bits == 1
        assert NVFP4_E2M1.exponent_bits == 2
        assert NVFP4_E2M1.bit_width == 4
        assert NVFP4_E2M1.unit_roundoff == Fraction(1, 4)
        assert NVFP4_E2M1.block_size == 16
        assert NVFP4_E2M1.block_scale_format == "FP8_E4M3"
        assert NVFP4_E2M1.is_block_scaled
        assert NVFP4_E2M1.max_finite == Fraction(6 * 448, 1)
        assert NVFP4_E2M1.min_normal == Fraction(1, 64)

        # INT8 & W7A8
        assert INT8.mantissa_bits == 7
        assert INT8.exponent_bits == 0
        assert INT8.bit_width == 8
        assert INT8.unit_roundoff == Fraction(1, 256)
        assert INT8.max_finite == Fraction(127, 1)
        assert INT8.min_normal == Fraction(1, 1)

        assert W7A8.mantissa_bits == 6
        assert W7A8.exponent_bits == 0
        assert W7A8.bit_width == 7
        assert W7A8.unit_roundoff == Fraction(1, 128)
        assert W7A8.max_finite == Fraction(63, 1)
        assert W7A8.min_normal == Fraction(1, 1)

    def test_precision_format_is_frozen_and_validated(self) -> None:
        with pytest.raises(FrozenInstanceError):
            FP32.name = "mutated"  # type: ignore[misc]

        with pytest.raises(ValueError, match="non-empty"):
            PrecisionFormat("", 1, 1, Fraction(1, 4), Fraction(6), Fraction(1))
        with pytest.raises(ValueError, match="non-negative"):
            PrecisionFormat("bad", -1, 1, Fraction(1, 4), Fraction(6), Fraction(1))
        with pytest.raises(ValueError, match="min_normal must not exceed"):
            PrecisionFormat("bad", 1, 1, Fraction(1, 4), Fraction(1), Fraction(2))
        with pytest.raises(ValueError, match="block_size must be positive"):
            PrecisionFormat("bad", 1, 1, Fraction(1, 4), Fraction(6), Fraction(1), block_size=0)


class TestExactErrorBounds:
    """Exact rational Higham gamma_n and mixed-precision dot_error_bound."""

    def test_gamma_n_exact_rational(self) -> None:
        assert gamma_n(0, FP16.unit_roundoff) == Fraction(0)
        assert gamma_n(1, Fraction(1, 16)) == Fraction(1, 15)
        assert gamma_n(64, FP16.unit_roundoff) == Fraction(64, 2048 - 64)
        assert gamma_n(64, FP16.unit_roundoff) == Fraction(1, 31)

    def test_dot_error_bound_exact_formula(self) -> None:
        assert dot_error_bound(0, FP16, FP32) == Fraction(0)
        assert dot_error_bound(64, FP16) == dot_error_bound(64, FP16, FP16)

        # Pure FP16 at n=64: 1/2048 + (64/2048) / (1 - 64/2048) = 1/2048 + 1/31
        pure_fp16 = dot_error_bound(64, FP16)
        assert pure_fp16 == Fraction(1, 2048) + Fraction(1, 31)
        assert isinstance(pure_fp16, Fraction)

        # Mixed FP16-in / FP32-acc at n=64: 1/2048 + 64 / (2^24 - 64)
        mixed_fp16_fp32 = dot_error_bound(64, FP16, FP32)
        assert mixed_fp16_fp32 == Fraction(1, 2048) + Fraction(64, (1 << 24) - 64)
        assert isinstance(mixed_fp16_fp32, Fraction)

        # Clean separation: mixed FP16+FP32acc is >60x tighter than pure FP16 at n=64
        assert mixed_fp16_fp32 < Fraction(1, 1000) < pure_fp16
        assert pure_fp16 / mixed_fp16_fp32 > 60

    def test_fp16_fp32acc_remains_finite_where_pure_fp16_diverges(self) -> None:
        with pytest.raises(ValueError, match="diverges"):
            dot_error_bound(2048, FP16)

        bound = dot_error_bound(2048, FP16, FP32)
        assert bound == Fraction(1, 2048) + Fraction(2048, (1 << 24) - 2048)
        assert bound < Fraction(1, 1000)

    @pytest.mark.parametrize(
        ("fmt", "diverge_n"),
        [
            (NVFP4_E2M1, 4),
            (FP8_E5M2, 8),
            (FP8_E4M3, 16),
            (W7A8, 128),
            (INT8, 256),
            (BF16, 256),
            (FP16, 2048),
        ],
    )
    def test_divergence_threshold_for_each_narrow_format(
        self, fmt: PrecisionFormat, diverge_n: int
    ) -> None:
        # One below threshold is finite and exact
        below = dot_error_bound(diverge_n - 1, fmt, fmt)
        assert below > 0
        # At threshold n * u == 1 diverges
        with pytest.raises(ValueError, match="diverges"):
            dot_error_bound(diverge_n, fmt, fmt)

    def test_invalid_inputs_rejected(self) -> None:
        with pytest.raises(ValueError, match="non-negative"):
            dot_error_bound(-1, FP32)
        with pytest.raises(TypeError, match="int"):
            dot_error_bound(True, FP32)
        with pytest.raises(ValueError, match="positive"):
            gamma_n(4, Fraction(0))


class TestDynamicRangeSafe:
    """Overflow, subnormal/underflow detection, witnesses, and rescaling proofs."""

    def test_exact_boundaries_decided_and_refuted(self) -> None:
        # Exact FP16 max_finite and min_normal -> DECIDED
        ok = dynamic_range_safe(FP16.max_finite, FP16.min_normal, FP16)
        assert isinstance(ok, Fact)
        assert ok.kind == "dynamic-range"
        assert ok.status is Status.DECIDED
        assert ok.decided_by == DECIDED_BY
        assert ok.provenance["overflow"] is False
        assert ok.provenance["underflow"] is False

        # Just above FP16.max_finite -> REFUTED
        too_big = dynamic_range_safe(FP16.max_finite + Fraction(1, 1000), FP16.min_normal, FP16)
        assert too_big.status is Status.REFUTED
        assert too_big.provenance["overflow"] is True
        assert too_big.provenance["underflow"] is False

        # Just below FP16.min_normal -> REFUTED
        too_small = dynamic_range_safe(1, FP16.min_normal - Fraction(1, 1 << 20), FP16)
        assert too_small.status is Status.REFUTED
        assert too_small.provenance["overflow"] is False
        assert too_small.provenance["underflow"] is True

    @pytest.mark.parametrize(
        ("fmt", "max_abs", "min_abs"),
        [
            (FP16, 100_000, 1.0),
            (FP8_E4M3, 1_000, 0.5),
            (FP8_E5M2, 100_000, 0.25),
            (NVFP4_E2M1, 5_000, 0.5),
            (INT8, 250, 4),
            (W7A8, 120, 4),
        ],
    )
    def test_overflow_detection_and_rescaling_proof(
        self, fmt: PrecisionFormat, max_abs: float, min_abs: float
    ) -> None:
        refuted = dynamic_range_safe(max_abs, min_abs, fmt, name=f"range_{fmt.name}")
        assert refuted.status is Status.REFUTED
        assert refuted.owner == f"range_{fmt.name}"
        assert refuted.provenance["overflow"] is True
        assert refuted.provenance["rescaling_feasible"] is True
        assert refuted.provenance["witness"]["overflow"] is True

        suggested = refuted.provenance["suggested_scale"]
        assert isinstance(suggested, Fraction)
        assert suggested > 1

        # Re-checking with the suggested scale produces a DECIDED rescaling proof!
        rescaled = dynamic_range_safe(max_abs, min_abs, fmt, scale=suggested)
        assert rescaled.status is Status.DECIDED
        assert rescaled.provenance["overflow"] is False
        assert rescaled.provenance["underflow"] is False

    def test_underflow_detection_and_rescaling_proof(self) -> None:
        refuted = dynamic_range_safe(1e-5, 1e-6, FP16)
        assert refuted.status is Status.REFUTED
        assert refuted.provenance["overflow"] is False
        assert refuted.provenance["underflow"] is True
        assert refuted.provenance["rescaling_feasible"] is True

        suggested = refuted.provenance["suggested_scale"]
        assert isinstance(suggested, Fraction)
        assert 0 < suggested < 1

        rescaled = dynamic_range_safe(1e-5, 1e-6, FP16, scale=suggested)
        assert rescaled.status is Status.DECIDED

    def test_overflow_only_without_min_nonzero(self) -> None:
        refuted = dynamic_range_safe(100_000, None, FP16)
        assert refuted.status is Status.REFUTED
        assert refuted.provenance["suggested_scale"] == Fraction(2, 1)
        assert dynamic_range_safe(100_000, None, FP16, scale=2).status is Status.DECIDED

    def test_infeasible_rescaling_when_range_exceeds_format(self) -> None:
        # Dynamic range 1e12 > FP16 normal dynamic range (~1.07e9)
        refuted = dynamic_range_safe(1e6, 1e-6, FP16)
        assert refuted.status is Status.REFUTED
        assert refuted.provenance["overflow"] is True
        assert refuted.provenance["underflow"] is True
        assert refuted.provenance["rescaling_feasible"] is False
        assert refuted.provenance["suggested_scale"] is None
        assert "input_dynamic_range" in refuted.provenance["witness"]
        assert "format_dynamic_range" in refuted.provenance["witness"]

    def test_tight_feasible_interval_without_power_of_two(self) -> None:
        # s_min = max_abs / 448 = 560 / 448 = 1.25
        # s_max = min_abs / (1/64) = (9/400) * 64 = 1.44
        # Interval [1.25, 1.44] contains no power of two; midpoint fallback must still prove safe.
        max_abs = Fraction(560, 1)
        min_abs = Fraction(9, 400)
        refuted = dynamic_range_safe(max_abs, min_abs, FP8_E4M3)
        assert refuted.status is Status.REFUTED
        assert refuted.provenance["rescaling_feasible"] is True
        suggested = refuted.provenance["suggested_scale"]
        assert isinstance(suggested, Fraction)
        assert Fraction(5, 4) <= suggested <= Fraction(36, 25)
        assert dynamic_range_safe(max_abs, min_abs, FP8_E4M3, scale=suggested).status is (
            Status.DECIDED
        )

    def test_zero_tensor_and_validation_errors(self) -> None:
        assert dynamic_range_safe(0, None, FP8_E4M3).status is Status.DECIDED

        with pytest.raises(ValueError, match="non-negative"):
            dynamic_range_safe(-1.0, None, FP16)
        with pytest.raises(ValueError, match="positive"):
            dynamic_range_safe(1.0, None, FP16, scale=0)
        with pytest.raises(ValueError, match="cannot exceed"):
            dynamic_range_safe(1.0, 2.0, FP16)
        with pytest.raises(ValueError, match="finite"):
            dynamic_range_safe(math.inf, None, FP16)
        with pytest.raises(ValueError, match="finite"):
            dynamic_range_safe(math.nan, None, FP16)


class TestCheckPrecisionBudget:
    """Exact certification and refutation of cond_est * dot_error_bound <= eps."""

    def test_fp32_decided_at_eps_1e_5_cond_10(self) -> None:
        fact = check_precision_budget(1e-5, n=15, cond_est=10.0, fmt_in=FP32, name="matvec_fp32")
        assert fact.kind == "precision-budget"
        assert fact.status is Status.DECIDED
        assert fact.decided_by == DECIDED_BY
        assert fact.owner == "matvec_fp32"
        assert fact.provenance["diverged"] is False
        assert fact.provenance["total_error_bound"] <= Fraction(1e-5)
        assert fact.provenance["headroom"] >= 0

    def test_fp16_fp32acc_decided_vs_pure_fp16_refuted_at_eps_1e_3(self) -> None:
        mixed = check_precision_budget(
            1e-3, n=64, cond_est=1.0, fmt_in=FP16, fmt_acc=FP32, name="gemm_mixed"
        )
        pure = check_precision_budget(
            1e-3, n=64, cond_est=1.0, fmt_in=FP16, fmt_acc=FP16, name="gemm_pure"
        )
        assert mixed.status is Status.DECIDED
        assert pure.status is Status.REFUTED
        assert pure.provenance["total_error_bound"] > Fraction(1e-3)
        assert pure.provenance["witness"]["excess"] > 0
        assert pure.provenance["witness"]["violation_ratio"] > 30

    def test_nvfp4_refuted_on_ill_conditioned_vandermonde(self) -> None:
        # Vandermonde transform with cond=1e4 in NVFP4_E2M1 (even with FP32 accumulator!)
        fact_fp32acc = check_precision_budget(
            1e-2,
            n=16,
            cond_est=1e4,
            fmt_in=NVFP4_E2M1,
            fmt_acc=FP32,
            name="vandermonde_nvfp4_fp32acc",
        )
        assert fact_fp32acc.status is Status.REFUTED
        assert fact_fp32acc.kind == "precision-budget"
        assert fact_fp32acc.provenance["diverged"] is False
        witness = fact_fp32acc.provenance["witness"]
        assert witness["format_in"] == "NVFP4_E2M1"
        assert witness["format_acc"] == "FP32"
        assert witness["total_error_bound"] > Fraction(2500, 1)
        assert witness["excess"] > Fraction(2499, 1)
        assert "counterexample" in fact_fp32acc.provenance

        # Pure NVFP4_E2M1 at n=16 also diverges (16 * 1/4 = 4 >= 1) and is cleanly REFUTED
        fact_pure = check_precision_budget(
            1e-2,
            n=16,
            cond_est=1e4,
            fmt_in=NVFP4_E2M1,
            name="vandermonde_nvfp4_pure",
        )
        assert fact_pure.status is Status.REFUTED
        assert fact_pure.provenance["diverged"] is True
        assert fact_pure.provenance["witness"]["n_times_u_acc"] == Fraction(4, 1)

    def test_exact_rational_boundary_sensitivity(self) -> None:
        exact_bound = Fraction(10, 1) * dot_error_bound(32, FP32, FP32)
        at_bound = check_precision_budget(exact_bound, n=32, cond_est=10, fmt_in=FP32)
        below_bound = check_precision_budget(
            exact_bound - Fraction(1, 10**30), n=32, cond_est=10, fmt_in=FP32
        )
        assert at_bound.status is Status.DECIDED
        assert at_bound.provenance["headroom"] == Fraction(0)
        assert below_bound.status is Status.REFUTED
        assert below_bound.provenance["excess"] == Fraction(1, 10**30)


class TestSelectMinimalPrecision:
    """Minimal-precision selection across 1e-12..1e-2 and custom candidate pools."""

    @pytest.mark.parametrize(
        ("eps", "expected_in", "expected_acc"),
        [
            (1e-12, FP64, FP64),
            (1e-10, FP64, FP64),
            (1e-8, FP64, FP64),
            (1e-7, FP32, FP64),
            (1e-6, FP32, FP64),
            (1e-5, FP32, FP32),
            (1e-4, FP32, FP32),
            (1e-3, FP16, FP32),
            (1e-2, BF16, FP32),
            (1e-1, FP8_E4M3, FP32),
            (3e-1, NVFP4_E2M1, FP32),
        ],
    )
    def test_ladder_across_tolerances(
        self, eps: float, expected_in: PrecisionFormat, expected_acc: PrecisionFormat
    ) -> None:
        fmt_in, fmt_acc, fact = select_minimal_precision(eps, n=64, cond_est=1.0)
        assert (fmt_in, fmt_acc) == (expected_in, expected_acc)
        assert fact.status is Status.DECIDED
        assert fact.provenance["total_error_bound"] <= Fraction(eps)

    def test_higher_condition_number_promotes_precision(self) -> None:
        in_well, acc_well, _ = select_minimal_precision(1e-3, n=64, cond_est=1.0)
        in_ill, acc_ill, fact_ill = select_minimal_precision(1e-3, n=64, cond_est=1e4)
        assert (in_well, acc_well) == (FP16, FP32)
        assert (in_ill, acc_ill) == (FP32, FP64)
        assert fact_ill.status is Status.DECIDED

    def test_custom_unsorted_candidates_with_integer_formats(self) -> None:
        candidates = [
            (FP64, FP64),
            (INT8, FP32),
            (W7A8, FP32),
            (FP32, FP32),
        ]
        # W7A8 bound at n=64 with FP32 acc is ~0.007816 <= 1e-2 (7-bit input is narrowest!)
        fmt_in, fmt_acc, fact = select_minimal_precision(1e-2, n=64, candidates=candidates)
        assert (fmt_in, fmt_acc) == (W7A8, FP32)
        assert fact.status is Status.DECIDED

        # At 5e-3, W7A8 (~0.00782) fails, so INT8 (~0.00391) is selected!
        fmt_in2, fmt_acc2, fact2 = select_minimal_precision(5e-3, n=64, candidates=candidates)
        assert (fmt_in2, fmt_acc2) == (INT8, FP32)
        assert fact2.status is Status.DECIDED

    def test_no_candidate_or_empty_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="must not be empty"):
            select_minimal_precision(1e-3, candidates=())

        with pytest.raises(ValueError, match="no candidate satisfies"):
            select_minimal_precision(1e-30, n=64, candidates=DEFAULT_PRECISION_CANDIDATES)

        with pytest.raises(ValueError, match="diverged"):
            select_minimal_precision(1.0, n=16, candidates=[(NVFP4_E2M1, NVFP4_E2M1)])


class TestExplainAndDiagnosticsCompatibility:
    """Facts emitted by lanky.precision work with Ledger, lanky.explain, and lanky.diagnostics."""

    def test_ledger_explain_and_diagnostics_roundtrip(self) -> None:
        ok_budget = check_precision_budget(
            1e-3, n=64, cond_est=1.0, fmt_in=FP16, fmt_acc=FP32, name="fp16_mixed_ok"
        )
        bad_budget = check_precision_budget(
            1e-3, n=16, cond_est=1e4, fmt_in=NVFP4_E2M1, fmt_acc=FP32, name="vandermonde_nvfp4"
        )
        bad_range = dynamic_range_safe(100_000, 1.0, FP16, name="fp16_overflow")

        ledger = Ledger([ok_budget, bad_budget, bad_range])
        assert len(ledger) == 3

        # Ledger rendering & JSON serialization work cleanly
        table = ledger.render()
        assert "decided" in table
        assert "refuted" in table
        parsed_ledger = json.loads(ledger.to_json())
        assert len(parsed_ledger) == 3

        # select_facts works by name/owner
        assert diagnostics.select_facts(ledger, fact="vandermonde_nvfp4") == [bad_budget]
        assert diagnostics.select_facts(ledger, fact="fp16_overflow") == [bad_range]

        # explain_fact on REFUTED precision-budget fact
        exp_bad = explain.explain_fact(bad_budget, ledger=ledger)
        assert exp_bad.state == "REFUTED"
        assert exp_bad.is_failure is True
        assert exp_bad.decided_by == DECIDED_BY
        assert exp_bad.counterexample is not None
        assert exp_bad.counterexample.witness is not None
        assert exp_bad.counterexample.witness["format_in"] == "NVFP4_E2M1"
        rendered_bad = exp_bad.render()
        assert "EXPLAIN [REFUTED] vandermonde_nvfp4" in rendered_bad
        assert "counterexample:" in rendered_bad
        assert json.loads(json.dumps(exp_bad.to_dict()))["state"] == "REFUTED"

        # explain_fact via lanky.diagnostics on REFUTED dynamic-range fact
        exp_range = diagnostics.explain_fact(bad_range, ledger=ledger)
        assert exp_range.state == "REFUTED"
        assert exp_range.is_failure is True
        assert exp_range.counterexample is not None
        assert exp_range.counterexample.witness["suggested_scale"] == Fraction(2, 1)
        rendered_range = exp_range.render()
        assert "EXPLAIN [REFUTED] fp16_overflow" in rendered_range
        assert "overflow in FP16" in rendered_range
        assert json.loads(json.dumps(exp_range.to_dict()))["counterexample"]["witness"][
            "suggested_scale"
        ] == "2"

        # explain_fact on DECIDED fact
        exp_ok = diagnostics.explain_fact(ok_budget, ledger=ledger)
        assert exp_ok.status == "decided"
        assert exp_ok.is_failure is False
        assert exp_ok.counterexample is None
        assert "EXPLAIN [OPEN] fp16_mixed_ok" in exp_ok.render()
        assert json.loads(json.dumps(exp_ok.to_dict()))["status"] == "decided"
