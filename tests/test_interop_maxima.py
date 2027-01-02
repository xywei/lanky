"""Tests for the strictly-lazy ``lanky.interop.maxima`` bridge and CAS cross-check helper."""

from __future__ import annotations

import ast
import dataclasses
import subprocess
import sys
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

import lanky
import lanky.interop as interop
from lanky.interop import maxima as bridge
from lanky.ir import (
    Abs,
    BitwiseXor,
    Call,
    Comparison,
    Dim,
    Elementary,
    Exists,
    ExprTerm,
    Extremum,
    FloorDiv,
    Forall,
    HasSum,
    LeftShift,
    LogicalAnd,
    LogicalNot,
    LogicalOr,
    MixedPartial,
    Power,
    Product,
    Quotient,
    Remainder,
    RightShift,
    Subscript,
    Sum,
    Var,
    evaluate,
    exact_reading,
    opaque,
    structurally_equal,
)
from lanky.prelude import Fin, Int, Nat
from lanky.proof_ir import Certificate, EvidenceTier, Obligation

SRC_MAXIMA = Path(__file__).resolve().parents[1] / "src" / "lanky" / "interop" / "maxima.py"
HAS_MAXIMA = bridge.is_available()
requires_maxima = pytest.mark.skipif(not HAS_MAXIMA, reason="maxima CLI binary not on PATH")


# {{{ Lazy-loading, zero heavy/pymbolic imports, and LOC hygiene


def test_maxima_module_loc_and_zero_forbidden_imports() -> None:
    """``lanky/interop/maxima.py`` stays < 600 LOC and never imports pymbolic/sympy/lean/numpy."""
    source = SRC_MAXIMA.read_text(encoding="utf-8")
    loc = len(source.splitlines())
    assert loc < 600, f"maxima.py is {loc} LOC (limit < 600)"

    tree = ast.parse(source, filename=str(SRC_MAXIMA))
    forbidden_prefixes = ("pymbolic", "sympy", "numpy", "lanky.lean", "lanky.oracles")
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if any(
                    alias.name == p or alias.name.startswith(f"{p}.") for p in forbidden_prefixes
                ):
                    found.append(f"line {node.lineno}: import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if any(mod == p or mod.startswith(f"{p}.") for p in forbidden_prefixes):
                found.append(f"line {node.lineno}: from {mod} import ...")
    assert not found, f"Forbidden imports in maxima.py: {found}"


def test_lanky_interop_maxima_is_strictly_lazy_and_spawns_no_subprocess() -> None:
    """Importing ``lanky.interop`` or ``maxima`` spawns no subprocess and loads no heavy deps."""
    code = (
        "import subprocess, sys\n"
        "sys.modules['pymbolic'] = None\n"
        "sys.modules['pymbolic.primitives'] = None\n"
        "def _forbid_run(*args, **kwargs):\n"
        "    raise AssertionError('subprocess spawned during import!')\n"
        "subprocess.run = _forbid_run\n"
        "subprocess.Popen = _forbid_run\n"
        "import lanky\n"
        "assert 'lanky.interop' not in sys.modules\n"
        "interop_mod = lanky.interop\n"
        "assert interop_mod.list_bridges() == ('maxima', 'pymbolic')\n"
        "assert 'lanky.interop.maxima' not in sys.modules\n"
        "assert 'lanky.interop.pymbolic' not in sys.modules\n"
        "maxima_bridge = interop_mod.maxima\n"
        "assert maxima_bridge is interop_mod.get_bridge('maxima')\n"
        "assert 'lanky.interop.pymbolic' not in sys.modules\n"
        "for heavy in ('numpy', 'sympy', 'lanky.lean', 'lanky.oracles', 'lanky.proof_ir'):\n"
        "    assert heavy not in sys.modules, f'eagerly imported {heavy}'\n"
        "assert sys.modules['pymbolic'] is None\n"
        "from lanky.ir import Var\n"
        "x = Var('x')\n"
        "assert maxima_bridge.to_maxima(x**2 + 1) == 'x^2 + 1'\n"
        "assert maxima_bridge.from_maxima('x^2 + 1').same(x**2 + 1)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_interop_namespace_exposes_maxima() -> None:
    """``lanky.interop.maxima`` and ``get_bridge('maxima')`` resolve to the bridge module."""
    assert "maxima" in interop.list_bridges()
    assert "maxima" in dir(interop)
    assert interop.maxima is bridge
    assert interop.get_bridge("maxima") is bridge


# }}}


# {{{ to_maxima & from_maxima round-trip tests


def test_roundtrip_arithmetic_unary_minus_and_nested_powers() -> None:
    """Arithmetic, unary minus, quotients, and nested powers round-trip structurally."""
    x, y, z = Var("x"), Var("y"), Var("z")
    double_neg_x = Product((-1, -x))
    cases = [
        x,
        0,
        42,
        -7,
        True,
        False,
        x + y + z,
        x - y,
        x - y - z,
        x - (y + z),
        x - 5,
        -x,
        double_neg_x,
        x - (-y),
        -(x + y),
        -(x * y),
        (-x) * y,
        x * (-y),
        x * y * z,
        Quotient(x, y),
        Quotient(x + 1, y - 1),
        Quotient(x * y, z),
        Product((Quotient(x, y), z)),
        Quotient(Quotient(x, y), z),
        Quotient(x, Quotient(y, z)),
        Quotient(-x, y),
        -(Quotient(x, y)),
        Power(x + 1, 3),
        Power(Power(x, y), z),
        Power(x, Power(y, z)),
        Power(-x, 2),
        -(Power(x, 2)),
        Power(x, -2),
        Power(x, -y),
        Power(2, -3),
    ]

    for term in cases:
        rendered = bridge.to_maxima(term)
        assert isinstance(rendered, str) and rendered
        rebuilt = bridge.from_maxima(rendered)
        assert structurally_equal(rebuilt, term), (
            f"round-trip mismatch for {term!r}: rendered={rendered!r}, rebuilt={rebuilt!r}"
        )

    # Check specific Maxima syntax details
    assert bridge.to_maxima(Power(Power(x, y), z)) == "(x^y)^z"
    assert bridge.to_maxima(Power(x, Power(y, z))) == "x^y^z"
    assert bridge.to_maxima(Power(-x, 2)) == "(-x)^2"
    assert bridge.to_maxima(-(Power(x, 2))) == "-x^2"
    assert bridge.to_maxima(double_neg_x) == "-(-x)"
    assert bridge.to_maxima(Dim("N")) == "N"
    assert structurally_equal(bridge.from_maxima("N"), Var("N"))


def test_exact_fractions_never_float_truncated() -> None:
    """Exact ``Fraction`` scalars emit exact ``p/q`` syntax and round-trip without float loss."""
    x = Var("x")
    big_frac = Fraction(1, 3)
    huge_frac = Fraction(10**25 + 1, 10**25 + 3)

    assert bridge.to_maxima(big_frac) == "1/3"
    assert bridge.to_maxima(Fraction(-3, 4)) == "-3/4"
    assert bridge.to_maxima(Fraction(6, 2)) == "3"
    assert bridge.to_maxima(huge_frac) == f"{10**25 + 1}/{10**25 + 3}"
    assert bridge.from_maxima(bridge.to_maxima(huge_frac)) == huge_frac

    expr = Fraction(1, 2) * x + Fraction(3, 4) - Fraction(5, 6)
    rendered = bridge.to_maxima(expr)
    assert rendered == "(1/2)*x + 3/4 - 5/6"
    assert "." not in rendered

    rebuilt = bridge.from_maxima(rendered)
    assert structurally_equal(rebuilt, expr)
    with exact_reading():
        assert evaluate(rebuilt, {"x": 2}) == Fraction(11, 12)

    # Negative rational powers and quotients with fractions
    frac_pow = Power(Fraction(1, 2), 3)
    assert bridge.to_maxima(frac_pow) == "(1/2)^3"
    assert structurally_equal(bridge.from_maxima("(1/2)^3"), frac_pow)

    x_half = Power(x, Fraction(1, 2))
    assert bridge.to_maxima(x_half) == "x^(1/2)"
    assert structurally_equal(bridge.from_maxima("x^(1/2)"), x_half)

    # Division by zero stays Quotient(1, 0) rather than raising ZeroDivisionError
    assert structurally_equal(bridge.from_maxima("1/0"), Quotient(1, 0))


def test_roundtrip_abs_elementary_extremum_comparisons_logic_and_calls() -> None:
    """``Abs``, ``Elementary``, ``Extremum``, comparisons, logic, and calls round-trip."""
    x, y, z, i, j = Var("x"), Var("y"), Var("z"), Var("i"), Var("j")
    a, f = Var("a"), Var("f")

    cases = [
        Abs(x - y),
        Elementary("exp", x),
        Elementary("log", x + 1),
        Elementary("sqrt", x),
        Elementary("real", z),
        Elementary("imag", z),
        Elementary("conj", z),
        Extremum("min", (x, y)),
        Extremum("max", (x, y, z)),
        lanky.sin(x),
        lanky.cos(y),
        lanky.tan(x + y),
        lanky.pi.term,
        Comparison(x, "==", y),
        Comparison(x, "!=", y),
        Comparison(x, "<", y),
        Comparison(x, "<=", y),
        Comparison(x, ">", y),
        Comparison(x, ">=", y),
        LogicalAnd((x < y, y < z)),
        LogicalOr((x == 0, y == 0)),
        LogicalNot(x < y),
        LogicalAnd((x != 0, LogicalNot(LogicalOr((y < 0, z >= 1))))),
        Call(f, (x, y + 1)),
        Subscript(a, i),
        Subscript(a, (i, j)),
    ]

    for term in cases:
        rendered = bridge.to_maxima(term)
        rebuilt = bridge.from_maxima(rendered)
        assert structurally_equal(rebuilt, term), (
            f"round-trip mismatch for {term!r}: rendered={rendered!r}, rebuilt={rebuilt!r}"
        )

    # Explicit Maxima spelling checks
    assert bridge.to_maxima(Elementary("real", z)) == "realpart(z)"
    assert bridge.to_maxima(Elementary("imag", z)) == "imagpart(z)"
    assert bridge.to_maxima(Elementary("conj", z)) == "conjugate(z)"
    assert bridge.to_maxima(Elementary("sin", x)) == "sin(x)"
    assert bridge.to_maxima(Elementary("cos", x)) == "cos(x)"
    assert bridge.to_maxima(Elementary("tan", x)) == "tan(x)"
    assert bridge.to_maxima(Comparison(x, "==", y)) == "x = y"
    assert bridge.to_maxima(Comparison(x, "!=", y)) == "x # y"
    assert bridge.to_maxima(lanky.pi) == "%pi"

    # Complex literals and %e / ** / trailing ';' parsing
    assert bridge.to_maxima(1j) == "%i"
    assert bridge.to_maxima(1 + 2j) == "1 + 2*%i"
    assert evaluate(bridge.from_maxima("1 + 2*%i"), {}) == 1 + 2j
    assert structurally_equal(bridge.from_maxima("%e"), Elementary("exp", 1))
    assert structurally_equal(bridge.from_maxima("x ** 3;"), Power(x, 3))
    assert structurally_equal(bridge.from_maxima("1/2*x"), Product((Fraction(1, 2), x)))
    assert structurally_equal(bridge.from_maxima("-3/4"), Fraction(-3, 4))
    assert structurally_equal(bridge.from_maxima("-(3/4)"), Fraction(-3, 4))
    assert structurally_equal(bridge.from_maxima("x^-2"), Power(x, -2))

    # User-declared opaque function lowers cleanly
    g = opaque("bessel_j", 2)
    assert bridge.to_maxima(g(x, y)) == "bessel_j(x, y)"
    assert structurally_equal(bridge.from_maxima("bessel_j(x, y)"), Call(Var("bessel_j"), (x, y)))

    # recognize_builtins=False keeps raw Call / Var
    assert structurally_equal(
        bridge.from_maxima("abs(x)", recognize_builtins=False),
        Call(Var("abs"), (x,)),
    )
    assert structurally_equal(
        bridge.from_maxima("%pi", recognize_builtins=False),
        Var("%pi"),
    )


def test_untranslatable_formal_nodes_custom_nodes_and_on_unknown() -> None:
    """Formal-only & unsupported nodes raise ``Untranslatable`` unless ``on_unknown=`` handles."""
    x, y, i, n = Var("x"), Var("y"), Var("i"), Var("n")
    series = Sum(((i, Nat),), Power(x, i), None)

    formal_nodes = [
        Forall(((i, Fin[n]),), i < n, None),
        Exists(((i, Nat),), i == x, None),
        Sum(((i, Fin[n]),), i + 1, None),
        MixedPartial(x, Power(x, 2), y, 1, 2),
        HasSum(series, y),
    ]
    for node in formal_nodes:
        with pytest.raises(bridge.Untranslatable, match="formal-only"):
            bridge.to_maxima(node)

    for unsupported in (
        BitwiseXor((x, y)),
        LeftShift(x, 2),
        RightShift(x, 1),
        FloorDiv(x, 2),
        Remainder(x, 2),
        float("nan"),
        float("inf"),
        "raw_string",
    ):
        with pytest.raises(bridge.Untranslatable):
            bridge.to_maxima(unsupported)

    @dataclasses.dataclass(frozen=True, eq=False)
    class CustomOp(ExprTerm):
        tag: str
        operand: Any

        def children(self) -> tuple[Any, ...]:
            return (self.operand,)

        def with_children(self, new_children: Sequence[Any]) -> CustomOp:
            return CustomOp(self.tag, new_children[0])

    custom = CustomOp("axis_sum", x + 1)
    with pytest.raises(bridge.Untranslatable):
        bridge.to_maxima(2 * custom)

    handled = bridge.to_maxima(
        2 * custom,
        on_unknown=lambda node: f"custom_{node.tag}({bridge.to_maxima(node.operand)})",
    )
    assert handled == "2*custom_axis_sum(x + 1)"

    # Formal Sum can be handled by on_unknown=
    s_node = Sum(((i, Fin[n]),), i * x, None)
    assert (
        bridge.to_maxima(
            s_node + 1,
            on_unknown=lambda node: "S_total" if isinstance(node, Sum) else "",
        )
        == "S_total + 1"
    )

    # Non-str return from on_unknown raises TypeError
    with pytest.raises(TypeError, match="on_unknown must return str"):
        bridge.to_maxima(custom, on_unknown=lambda _node: 123)  # type: ignore[arg-type,return-value]


def test_from_maxima_parse_errors() -> None:
    """Malformed Maxima syntax raises ``MaximaParseError`` (subclass of ``Untranslatable``)."""
    bad_inputs = [
        "",
        "   ",
        "x +",
        "(x + 1",
        "x + 1)",
        "x @ y",
        "x = y = z",
        "x + 1;;",
        "-true",
    ]
    for bad in bad_inputs:
        with pytest.raises(bridge.MaximaParseError):
            bridge.from_maxima(bad)
        with pytest.raises(bridge.Untranslatable):
            bridge.from_maxima(bad)

    with pytest.raises(TypeError, match="from_maxima expects str"):
        bridge.from_maxima(123)  # type: ignore[arg-type]


# }}}


# {{{ Mocked subprocess tests for check_identity_maxima / maxima_simplify_zero / MaximaOracle


def test_check_identity_maxima_mocked_success_and_serde(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mocked Maxima returning ``0`` emits a serializable ``cas-checked`` ``Certificate``."""
    x, y = Var("x"), Var("y")
    captured: dict[str, Any] = {}

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs
        return subprocess.CompletedProcess(
            cmd,
            returncode=0,
            stdout=(
                "ratsimp(radcan(((x + y)*(x - y)) - (x^2 - y^2)))\n"
                "                                     0\n"
            ),
            stderr="",
        )

    monkeypatch.setattr(bridge.shutil, "which", lambda _name: "/usr/bin/maxima")
    monkeypatch.setattr(bridge.subprocess, "run", fake_run)

    cert = bridge.check_identity_maxima((x + y) * (x - y), x**2 - y**2, obligation_id="diff_sq")
    assert isinstance(cert, Certificate)
    assert cert.obligation_id == "diff_sq"
    assert cert.status == "checked"
    assert cert.evidence_tier == EvidenceTier.CAS_CHECKED.value == "cas-checked"
    assert cert.backend == "maxima"
    assert cert.proof is not None
    assert cert.metadata["maxima_output"] == "0"

    # Verify exact subprocess hygiene
    assert captured["cmd"][0] == "/usr/bin/maxima"
    assert "--very-quiet" in captured["cmd"]
    assert any("ratsimp(radcan(" in arg for arg in captured["cmd"])
    assert captured["kwargs"]["stdin"] is subprocess.DEVNULL
    assert captured["kwargs"]["timeout"] == 10.0

    # Round-trip ProofIR JSON serialization
    reloaded = Certificate.from_dict(cert.to_dict())
    assert reloaded == cert
    assert reloaded.evidence_tier == "cas-checked"

    # maxima_simplify_zero also returns (True, "0")
    ok, out = bridge.maxima_simplify_zero((x + y) * (x - y) - (x**2 - y**2))
    assert ok is True
    assert out == "0"


def test_check_identity_maxima_mocked_nonzero_declined(monkeypatch: pytest.MonkeyPatch) -> None:
    """Non-zero Maxima output or non-zero exit code returns a ``declined`` certificate."""
    x, y = Var("x"), Var("y")

    monkeypatch.setattr(bridge.shutil, "which", lambda _name: "/usr/bin/maxima")
    monkeypatch.setattr(
        bridge.subprocess,
        "run",
        lambda cmd, **kwargs: subprocess.CompletedProcess(
            cmd,
            returncode=0,
            stdout="(%o1) x - y\n",
            stderr="",
        ),
    )

    cert = bridge.check_identity_maxima(x, y)
    assert cert.status == "declined"
    assert cert.evidence_tier is None
    assert cert.proof is None
    assert cert.metadata["maxima_output"] == "x - y"

    # Floating-point "0.0" is never accepted as exact "0"
    monkeypatch.setattr(
        bridge.subprocess,
        "run",
        lambda cmd, **kwargs: subprocess.CompletedProcess(
            cmd, returncode=0, stdout="0.0\n", stderr=""
        ),
    )
    float_cert = bridge.check_identity_maxima(x, y)
    assert float_cert.status == "declined"
    assert float_cert.evidence_tier is None

    # Non-zero exit code is always declined even if stdout happens to say "0"
    monkeypatch.setattr(
        bridge.subprocess,
        "run",
        lambda cmd, **kwargs: subprocess.CompletedProcess(
            cmd, returncode=1, stdout="0\n", stderr="maxima error"
        ),
    )
    err_cert = bridge.check_identity_maxima(x, x)
    assert err_cert.status == "declined"
    assert err_cert.evidence_tier is None
    assert "maxima error" in err_cert.metadata["reason"]


def test_check_identity_maxima_mocked_timeout_and_missing_binary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Timeout returns ``declined`` cleanly; missing binary raises ``MaximaUnavailableError``."""
    x = Var("x")

    # 1. Timeout handling
    monkeypatch.setattr(bridge.shutil, "which", lambda _name: "/usr/bin/maxima")

    def fake_timeout(cmd: list[str], **kwargs: Any) -> Any:
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs["timeout"])

    monkeypatch.setattr(bridge.subprocess, "run", fake_timeout)

    cert = bridge.check_identity_maxima(x + 1, 1 + x, timeout=0.25)
    assert cert.status == "declined"
    assert cert.evidence_tier is None
    assert cert.metadata["timed_out"] is True
    assert "timed out (machine-dependent)" in cert.metadata["reason"]

    # Invalid timeout rejected
    with pytest.raises(ValueError, match="timeout"):
        bridge.check_identity_maxima(x, x, timeout=0)
    with pytest.raises(ValueError, match="timeout"):
        bridge.check_identity_maxima(x, x, timeout=float("nan"))

    # 2. Missing binary error
    monkeypatch.setattr(bridge.shutil, "which", lambda _name: None)
    assert bridge.is_available() is False
    assert bridge.maxima_version() is None
    with pytest.raises(bridge.MaximaUnavailableError, match="maxima"):
        bridge.check_identity_maxima(x, x)
    with pytest.raises(bridge.MaximaUnavailableError, match="maxima"):
        bridge.maxima_simplify_zero(x - x)


def test_maxima_version_and_oracle_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    """``maxima_version`` and ``MaximaOracle`` handle version lookup and ``Obligation`` checks."""
    x, y = Var("x"), Var("y")

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if "--version" in cmd:
            return subprocess.CompletedProcess(
                cmd, returncode=0, stdout="Maxima 5.47.0\n", stderr=""
            )
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="0\n", stderr="")

    monkeypatch.setattr(bridge.shutil, "which", lambda _name: "/usr/bin/maxima")
    monkeypatch.setattr(bridge.subprocess, "run", fake_run)

    assert bridge.is_available() is True
    assert bridge.maxima_version() == "Maxima 5.47.0"

    oracle = bridge.MaximaOracle(timeout=5.0)
    assert oracle.trust_class() == "heuristic"
    assert oracle.availability() == (True, "Maxima 5.47.0")

    ob = Obligation(
        id="maxima_diff_sq",
        params=(("x", Int), ("y", Int)),
        goal=Comparison((x + y) * (x - y), "==", x**2 - y**2),
    )
    cert = oracle.prove_obligation(ob)
    assert cert.status == "checked"
    assert cert.evidence_tier == "cas-checked"
    assert cert.obligation_id == "maxima_diff_sq"

    # Inequality obligation is cleanly declined
    ineq_ob = Obligation(
        id="ineq_ob",
        params=(("x", Int),),
        goal=Comparison(x, "<=", x + 1),
    )
    ineq_cert = oracle.prove_obligation(ineq_ob)
    assert ineq_cert.status == "declined"
    assert ineq_cert.evidence_tier is None

    # When maxima is absent, MaximaOracle.prove_obligation declines cleanly
    monkeypatch.setattr(bridge.shutil, "which", lambda _name: None)
    assert oracle.availability()[0] is False
    unavail_cert = oracle.prove_obligation(ob)
    assert unavail_cert.status == "declined"
    assert unavail_cert.evidence_tier is None


# }}}


# {{{ Live Maxima integration test (runs when maxima is installed, skips cleanly otherwise)


@requires_maxima
def test_live_maxima_identity_cross_check() -> None:
    """Live Maxima CLI cross-check verifies an algebraic identity and rejects a false one."""
    x, y = Var("x"), Var("y")
    assert bridge.maxima_version() is not None

    cert = bridge.check_identity_maxima(
        (x + y) ** 3,
        x**3 + 3 * x**2 * y + 3 * x * y**2 + y**3,
        obligation_id="live_cube_expand",
    )
    assert cert.status == "checked"
    assert cert.evidence_tier == "cas-checked"

    bad = bridge.check_identity_maxima(x + y, x - y, obligation_id="live_false")
    assert bad.status == "declined"
    assert bad.evidence_tier is None


# }}}
