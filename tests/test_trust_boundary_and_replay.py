"""Tests for Trust Boundary, lossless TermIR audit, domain guards, and Lean 4 proof replay.

PYTEST_DONT_REWRITE
"""

# ruff: noqa: F821

from __future__ import annotations

import json
import os
import shutil
import subprocess
from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path

import pytest

from lanky import cli
from lanky.backends.lean import (
    LeanOracle,
    export_lean_certificate,
    render_standalone_lean,
    replay_certificate_in_lean,
)
from lanky.ir import (
    Abs,
    Add,
    BitwiseXor,
    Comparison,
    FloorDiv,
    Power,
    Product,
    Quotient,
    Remainder,
    Var,
    log,
    sqrt,
)
from lanky.oracles.egraph import EGraphOracle
from lanky.oracles.intervals import IntervalOracle
from lanky.prelude import Complex, Fin, Int, Nat, Real
from lanky.proof_ir import (
    EvidenceTier,
    Obligation,
    domain_guard_obligations,
    obligation_from_claim,
    obligation_to_term,
)
from lanky.theory import claim

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def lean_session() -> Iterator[object]:
    """Live Lean 4 session, skipping only when Lean is genuinely absent (unless required)."""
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


def _assert_clean_lean_source(source: str) -> None:
    """Assert standalone Lean source contains no holes, custom axioms, or compiler-trust tactics."""
    assert "set_option autoImplicit false in" in source
    assert "#print axioms _root_.Lanky." in source
    for forbidden in ("sorry", "admit", "native_decide", "axiom "):
        assert forbidden not in source, f"unexpected forbidden token {forbidden!r} in:\n{source}"


# {{{ 1. Lossless TermIR & zero-silent-simplification regression tests


def test_lossless_term_ir_forbids_unsafe_algebraic_cancellation() -> None:
    """``TermIR`` never silently cancels ``0*(1/x)``, ``x-x``, ``(x/y)*y``, or ``abs(x)**2``."""
    x, y = Var("x"), Var("y")

    # Zero annihilation with partial subterm MUST NOT fold to 0
    zero_times_inv = 0 * (1 / x)
    assert isinstance(zero_times_inv, Product)
    assert zero_times_inv.same(Product((0, Quotient(1, x))))

    zero_right = x * 0
    assert isinstance(zero_right, Product)
    assert zero_right.same(Product((x, 0)))

    # Self-subtraction MUST NOT fold to 0
    sub_self = x - x
    assert isinstance(sub_self, Add)
    assert len(sub_self.children) == 2
    assert sub_self.children[0] is x
    assert isinstance(sub_self.children[1], Product)
    assert sub_self.children[1].same(Product((-1, x)))

    # Self-division and quotient cancellation MUST NOT cancel
    div_self = x / x
    assert isinstance(div_self, Quotient)
    assert div_self.numerator is x and div_self.denominator is x

    quot_cancel = (x / y) * y
    assert isinstance(quot_cancel, Product)
    assert quot_cancel.same(Product((Quotient(x, y), y)))

    # abs(x)**2 MUST NOT fold to x**2
    abs_sq = Abs(x) ** 2
    assert isinstance(abs_sq, Power)
    assert isinstance(abs_sq.base, Abs)
    assert abs_sq.base.operand is x
    assert abs_sq.exponent == 2

    # Double negation, additive/multiplicative/power identities, floor division remain uncancelled
    neg_x = -x
    neg_neg = -neg_x
    assert isinstance(neg_neg, Product)
    assert neg_neg.children[0] == -1
    assert isinstance(neg_neg.children[1], Product)

    add_zero = x + 0
    assert isinstance(add_zero, Add)
    assert add_zero.same(Add((x, 0)))

    mul_one = 1 * x
    assert isinstance(mul_one, Product)
    assert mul_one.same(Product((1, x)))

    pow_zero = x**0
    assert isinstance(pow_zero, Power)
    assert pow_zero.base is x and pow_zero.exponent == 0

    fdiv_one = x // 1
    assert isinstance(fdiv_one, FloorDiv)
    assert fdiv_one.numerator is x and fdiv_one.denominator == 1


def test_lossless_term_ir_preserves_exact_fractions_and_never_coerces_floats() -> None:
    """Exact ``Fraction`` literals stay exact; ``float`` literals are never silently coerced."""
    x = Var("x")

    frac_expr = Fraction(1, 3) * x + Fraction(2, 5)
    assert isinstance(frac_expr, Add)
    assert isinstance(frac_expr.children[0], Product)
    assert frac_expr.children[0].children[0] == Fraction(1, 3)
    assert type(frac_expr.children[0].children[0]) is Fraction
    assert frac_expr.children[1] == Fraction(2, 5)
    assert type(frac_expr.children[1]) is Fraction

    # Float stays float (no silent decimal-to-Fraction guessing)
    float_expr = 0.1 + x
    assert isinstance(float_expr, Add)
    assert type(float_expr.children[0]) is float
    assert float_expr.children[0] == 0.1

    # Fraction ** Term recovers exact Fraction; float ** Term keeps float
    frac_pow = Fraction(1, 2) ** x
    assert isinstance(frac_pow, Power)
    assert type(frac_pow.base) is Fraction
    assert frac_pow.base == Fraction(1, 2)

    float_pow = 0.5**x
    assert isinstance(float_pow, Power)
    assert type(float_pow.base) is float

    # Safe purely syntactic normalizations (associative flattening) still apply
    y, z = Var("y"), Var("z")
    assert ((x + y) + z).same(Add((x, y, z)))
    assert ((x * y) * z).same(Product((x, y, z)))
    assert isinstance((x ^ y) ^ z, BitwiseXor)
    assert ((x ^ y) ^ z).same(BitwiseXor((x, y, z)))


# }}}


# {{{ 2. Sort checking & partial-operation domain-guard obligation preservation


def test_domain_guard_obligations_preserve_partial_side_conditions() -> None:
    """Partial operations ``/``, ``//``, ``%``, ``sqrt``, ``log`` emit explicit domain guards."""
    x, y, z, n, m = Var("x"), Var("y"), Var("z"), Var("n"), Var("m")

    # Crucial trust-boundary link: 0 * (1 / x) keeps the Quotient node so x != 0 is NOT lost!
    ob_zero_div = Obligation(
        id="ob:zero_times_inv",
        params=(("x", Real),),
        goal=Comparison(0 * (1 / x), "==", 0),
    )
    guards = domain_guard_obligations(ob_zero_div)
    assert len(guards) == 1
    assert "div-by-zero" in guards[0].tags
    assert guards[0].goal.same(Comparison(x, "!=", 0))

    # Combined quotient, floor div, remainder, sqrt, log
    ob_mixed = Obligation(
        id="ob:partial_ops",
        params=(("x", Real), ("y", Real), ("n", Int), ("m", Int)),
        hypotheses=(x >= 0,),
        goal=Comparison(
            (sqrt(x) + log(y) + (x / y)) + (FloorDiv(n, m) + Remainder(n, m)),
            ">=",
            0,
        ),
    )
    mixed_guards = domain_guard_obligations(ob_mixed)
    kinds = {g.tags[1] for g in mixed_guards}
    assert kinds == {"div-by-zero", "sqrt-domain", "log-domain"}
    # Every emitted guard preserves parameter sorts and active hypotheses
    for g in mixed_guards:
        assert g.params == ob_mixed.params
        assert g.hypotheses == ob_mixed.hypotheses

    # Nonzero/positive numeric literals and Complex sqrt/log do not emit redundant real guards
    ob_safe_literals = Obligation(
        id="ob:safe_literals",
        params=(("z", Complex),),
        goal=Comparison(sqrt(z) + log(z) + (Quotient(1, 2) + sqrt(4) + log(2)), "==", 0),
    )
    assert domain_guard_obligations(ob_safe_literals) == ()

    # @claim with refined sorts & nested domain constraints preserves every binder and guard
    @claim
    def safe_ratio(
        n: Nat,
        i: Fin[n],
        x: Real & (x >= 0),
        y: Real,
        nonzero: y != 0,
    ) -> sqrt(x) / y == sqrt(x) / y:
        """Ratio of sqrt(x) over nonzero y."""

    ob_claim = obligation_from_claim(safe_ratio)
    assert len(ob_claim.params) == 4
    assert ob_claim.params[0][1] is Nat
    assert isinstance(ob_claim.params[1][1], type(Fin[Var("n")]))
    assert str(ob_claim.params[2][1]).startswith("Real")
    assert len(ob_claim.hypotheses) == 1
    term = obligation_to_term(ob_claim)
    assert term is not None
    claim_guards = domain_guard_obligations(ob_claim)
    assert {g.tags[1] for g in claim_guards} == {"div-by-zero", "sqrt-domain"}


# }}}


# {{{ 3. E-graph AlgebraicRewrite -> Lean 4 kernel-checked proof replay


@pytest.mark.parametrize(
    ("ob_id", "params", "hyps", "goal_builder"),
    [
        (
            "eg_comm_int",
            (("x", Int), ("y", Int)),
            (),
            lambda x, y, z: Comparison(x + y, "==", y + x),
        ),
        (
            "eg_assoc_int",
            (("x", Int), ("y", Int), ("z", Int)),
            (),
            lambda x, y, z: Comparison((x + y) + z, "==", x + (y + z)),
        ),
        (
            "eg_distrib_int",
            (("x", Int), ("y", Int), ("z", Int)),
            (),
            lambda x, y, z: Comparison(x * (y + z), "==", x * y + x * z),
        ),
        (
            "eg_diff_squares",
            (("x", Int), ("y", Int)),
            (),
            lambda x, y, z: Comparison((x + y) * (x - y), "==", x**2 - y**2),
        ),
        (
            "eg_binomial_real",
            (("x", Real), ("y", Real)),
            (),
            lambda x, y, z: Comparison((x + y) ** 2, "==", x**2 + x * y + y * x + y**2),
        ),
        (
            "eg_horner_real",
            (("x", Real),),
            (),
            lambda x, y, z: Comparison(x**2 + 3 * x + 4, "==", (x + 3) * x + 4),
        ),
        (
            "eg_hyp_subst",
            (("x", Int), ("y", Int)),
            (Comparison(Var("x"), "==", Var("y")),),
            lambda x, y, z: Comparison(x + 1, "==", y + 1),
        ),
        (
            "eg_conjunction",
            (("x", Int), ("y", Int)),
            (),
            lambda x, y, z: (x + y == y + x) & (x * y == y * x),
        ),
    ],
)
def test_egraph_to_lean4_kernel_replay(
    lean_session: object,
    ob_id: str,
    params: tuple[tuple[str, object], ...],
    hyps: tuple[object, ...],
    goal_builder: object,
) -> None:
    """``EGraphOracle`` certificates replay into Lean 4 ``calc`` proofs verified by the kernel."""
    x, y, z = Var("x"), Var("y"), Var("z")
    ob = Obligation(id=ob_id, params=params, hypotheses=hyps, goal=goal_builder(x, y, z))  # type: ignore[operator]

    eg_cert = EGraphOracle().prove_obligation(ob)
    assert eg_cert.status == "proved"
    assert eg_cert.evidence_tier == EvidenceTier.EGRAPH_PROVED.value

    replayed = replay_certificate_in_lean(
        eg_cert, ob, check_in_lean=True, session=lean_session  # type: ignore[arg-type]
    )
    assert replayed.status == "proved", replayed.metadata
    assert replayed.evidence_tier == EvidenceTier.LEAN_PROVED.value
    assert replayed.backend == "lean"
    assert replayed.metadata["replayed_from"] == EvidenceTier.EGRAPH_PROVED.value
    assert replayed.metadata["lean_checked"] is True
    lean_source = str(replayed.metadata["lean_source"])
    _assert_clean_lean_source(lean_source)
    assert "calc " in lean_source or "rfl" in lean_source


# }}}


# {{{ 4. Interval IntervalCert -> Lean 4 kernel-checked proof replay


@pytest.mark.parametrize(
    ("ob_id", "params", "hyps_builder", "goal_builder", "expect_subdivided"),
    [
        (
            "iv_single_linear",
            (("x", Real),),
            lambda x, y: (x >= 0, x <= 1),
            lambda x, y: x + 2 >= 2,
            False,
        ),
        (
            "iv_single_quad_twosided",
            (("x", Real),),
            lambda x, y: (x >= Fraction(1, 2), x <= Fraction(3, 2)),
            lambda x, y: (x**2 >= Fraction(1, 4)) & (x**2 <= Fraction(9, 4)),
            False,
        ),
        (
            "iv_subdivided_poly",
            (("x", Real),),
            lambda x, y: (x >= 0, x <= 1),
            lambda x, y: x**2 - x + Fraction(1, 2) >= Fraction(1, 8),
            True,
        ),
        (
            "iv_mixed_sign_square",
            (("x", Real),),
            lambda x, y: (x >= -2, x <= 3),
            lambda x, y: (x**2 >= 0) & (x**2 <= 9),
            False,
        ),
        (
            "iv_bivariate_product",
            (("x", Real), ("y", Real)),
            lambda x, y: (x >= -1, x <= 2, y >= Fraction(1, 2), y <= 3),
            lambda x, y: x * y >= -3,
            False,
        ),
        (
            "iv_rational_quotient",
            (("x", Real),),
            lambda x, y: (x >= 1, x <= 2),
            lambda x, y: (1 / x >= Fraction(1, 2)) & (1 / x <= 1),
            False,
        ),
        (
            "iv_integer_box",
            (("x", Int),),
            lambda x, y: (x >= 0, x <= 4),
            lambda x, y: x**2 + 1 >= 1,
            False,
        ),
        (
            "iv_abs_box",
            (("x", Real),),
            lambda x, y: (x >= -2, x <= 3),
            lambda x, y: Abs(x) <= 3,
            False,
        ),
    ],
)
def test_interval_to_lean4_kernel_replay(
    lean_session: object,
    ob_id: str,
    params: tuple[tuple[str, object], ...],
    hyps_builder: object,
    goal_builder: object,
    expect_subdivided: bool,
) -> None:
    """``IntervalOracle`` single-box & subdivided certificates replay cleanly in Lean 4."""
    x, y = Var("x"), Var("y")
    ob = Obligation(
        id=ob_id,
        params=params,
        hypotheses=hyps_builder(x, y),  # type: ignore[operator]
        goal=goal_builder(x, y),  # type: ignore[operator]
    )

    iv_cert = IntervalOracle().prove_obligation(ob)
    assert iv_cert.status == "proved"
    assert iv_cert.evidence_tier == EvidenceTier.INTERVAL_PROVED.value
    if expect_subdivided:
        assert int(iv_cert.metadata["subboxes"]) > 1

    replayed = replay_certificate_in_lean(
        iv_cert, ob, check_in_lean=True, session=lean_session  # type: ignore[arg-type]
    )
    assert replayed.status == "proved", replayed.metadata
    assert replayed.evidence_tier == EvidenceTier.LEAN_PROVED.value
    assert replayed.backend == "lean"
    assert replayed.metadata["replayed_from"] == EvidenceTier.INTERVAL_PROVED.value
    assert replayed.metadata["lean_checked"] is True
    lean_source = str(replayed.metadata["lean_source"])
    _assert_clean_lean_source(lean_source)
    if expect_subdivided:
        assert "by_cases hsplit_" in lean_source


# }}}


# {{{ 5. Trust-boundary enforcement, standalone `.lean` export, CLI, and docs


def test_unchecked_replay_never_upgrades_tier_and_rejects_obligation_swap() -> None:
    """``check_in_lean=False`` keeps original tier; mismatched digest raises ``ValueError``."""
    x, y = Var("x"), Var("y")
    ob1 = Obligation(id="ob1", params=(("x", Int), ("y", Int)), goal=Comparison(x + y, "==", y + x))
    ob2 = Obligation(id="ob2", params=(("x", Int), ("y", Int)), goal=Comparison(x * y, "==", y * x))

    cert = EGraphOracle().prove_obligation(ob1)
    unchecked = replay_certificate_in_lean(cert, ob1, check_in_lean=False)
    assert unchecked.evidence_tier == EvidenceTier.EGRAPH_PROVED.value
    assert unchecked.metadata["lean_checked"] is False
    _assert_clean_lean_source(str(unchecked.metadata["lean_source"]))

    with pytest.raises(ValueError, match="obligation_digest"):
        replay_certificate_in_lean(cert, ob2, check_in_lean=False)


def test_standalone_lean_export_compiles_with_bare_lean_cli(
    lean_session: object, tmp_path: Path
) -> None:
    """Exported ``.lean`` files compile standalone with bare ``lean`` (zero Python/lanky)."""
    del lean_session  # ensures Lean availability via shared fixture
    lean_bin = shutil.which("lean")
    if lean_bin is None:
        pytest.skip("lean executable not on PATH")

    x = Var("x")
    ob = Obligation(
        id="standalone_subdiv_cert",
        params=(("x", Real),),
        hypotheses=(x >= 0, x <= 1),
        goal=x**2 - x + Fraction(1, 2) >= Fraction(1, 8),
    )
    cert = IntervalOracle().prove_obligation(ob)
    out_file = tmp_path / "standalone_subdiv_cert.lean"
    source = export_lean_certificate(cert, ob, out_file, check_in_lean=False)
    _assert_clean_lean_source(source)
    assert out_file.read_text(encoding="utf-8") == source

    proc = subprocess.run([lean_bin, str(out_file)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert "Lanky.standalone_subdiv_cert" in proc.stdout
    assert "sorryAx" not in proc.stdout

    # Also exercise `lanky export-lean` CLI end-to-end with bundled JSON input
    bundle = tmp_path / "bundle.json"
    bundle.write_text(
        json.dumps({"certificate": cert.to_dict(), "obligation": ob.to_dict()}),
        encoding="utf-8",
    )
    cli_out = tmp_path / "cli_export.lean"
    assert cli.main(["export-lean", str(bundle), "-o", str(cli_out)]) == 0
    assert cli_out.read_text(encoding="utf-8") == render_standalone_lean(cert, ob)


def test_trust_boundary_documentation_exists_and_is_linked() -> None:
    """``docs/trust-boundary.md`` documents all 4 layers and is linked from README & source map."""
    doc = ROOT / "docs" / "trust-boundary.md"
    assert doc.is_file()
    text = doc.read_text(encoding="utf-8")
    for required in (
        "de Bruijn",
        "TermIR",
        "ProofIR",
        "Layer 1",
        "Layer 2",
        "Layer 3",
        "Layer 4",
        "lean-proved",
        "egraph-proved",
        "interval-proved",
        "replay_certificate_in_lean",
        "export_lean_certificate",
        "lanky export-lean",
        "domain_guard_obligations",
    ):
        assert required in text, f"docs/trust-boundary.md missing {required!r}"

    assert "docs/trust-boundary.md" in (ROOT / "README.md").read_text(encoding="utf-8")
    assert "docs/trust-boundary.md" in (ROOT / "docs" / "source-map.md").read_text(encoding="utf-8")


# }}}
