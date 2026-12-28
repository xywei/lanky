"""Tests for the strictly-lazy ``lanky.interop.pymbolic`` bidirectional bridge."""

from __future__ import annotations

import dataclasses
import math
import subprocess
import sys
import tomllib
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

import lanky
import lanky.interop as interop
from lanky.interop import pymbolic as bridge
from lanky.ir import (
    Abs,
    Add,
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
from lanky.prelude import Fin, Nat

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"
HAS_PYMBOLIC = bridge.is_available()
requires_pymbolic = pytest.mark.skipif(not HAS_PYMBOLIC, reason="pymbolic extra not installed")


# {{{ Lazy-loading, packaging, and missing-dependency behavior (runs with or without pymbolic)


def test_pyproject_keeps_pymbolic_strictly_optional() -> None:
    """``pymbolic`` is declared only under ``[project.optional-dependencies]``, never core."""
    project = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]
    core_deps = project["dependencies"]
    assert not any(dep.lower().startswith("pymbolic") for dep in core_deps)
    optional = project["optional-dependencies"]
    assert "pymbolic" in optional
    assert any(dep.startswith("pymbolic>=") for dep in optional["pymbolic"])


def test_lanky_interop_namespace_is_strictly_lazy() -> None:
    """Importing ``lanky``, ``lanky.interop``, or its bridge never eagerly imports pymbolic."""
    code = (
        "import sys, lanky\n"
        "assert 'lanky.interop' not in sys.modules\n"
        "assert 'pymbolic' not in sys.modules\n"
        "interop_mod = lanky.interop\n"
        "assert interop_mod.list_bridges() == ('maxima', 'pymbolic')\n"
        "assert 'lanky.interop.pymbolic' not in sys.modules\n"
        "assert 'pymbolic' not in sys.modules\n"
        "pym_bridge = interop_mod.pymbolic\n"
        "assert pym_bridge is interop_mod.get_bridge('pymbolic')\n"
        "assert 'pymbolic' not in sys.modules\n"
        "assert 'pymbolic.primitives' not in sys.modules\n"
        "for heavy in ('numpy', 'sympy', 'lanky.lean', 'lanky.oracles'):\n"
        "    assert heavy not in sys.modules, f'eagerly imported {heavy}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_interop_unknown_bridge_errors() -> None:
    """Unknown bridge names raise clear ``AttributeError`` / ``KeyError``."""
    with pytest.raises(AttributeError):
        _ = interop.nonexistent_bridge  # type: ignore[attr-defined]
    with pytest.raises(KeyError, match="nonexistent_bridge"):
        interop.get_bridge("nonexistent_bridge")


def test_missing_pymbolic_raises_clear_install_hint() -> None:
    """When ``pymbolic`` is unavailable, calling translators raises a clear ``ImportError``."""
    code = (
        "import sys\n"
        "sys.modules['pymbolic'] = None\n"
        "sys.modules['pymbolic.primitives'] = None\n"
        "from lanky.interop import pymbolic as bridge\n"
        "from lanky.ir import Var\n"
        "assert bridge.is_available() is False\n"
        "assert bridge.optional_pymbolic() is None\n"
        "for fn, arg in (\n"
        "    (bridge.pymbolic_module, None),\n"
        "    (bridge.to_pymbolic, Var('x')),\n"
        "    (bridge.from_pymbolic, 1),\n"
        "):\n"
        "    try:\n"
        "        fn() if arg is None else fn(arg)\n"
        "    except ImportError as exc:\n"
        "        assert 'pip install \"lanky[pymbolic]\"' in str(exc), str(exc)\n"
        "    else:\n"
        "        raise AssertionError(f'{fn.__name__} did not raise ImportError')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


# }}}


# {{{ Live round-trip tests against real pymbolic


@requires_pymbolic
def test_roundtrip_arithmetic_bitwise_subscripts_calls_and_logic() -> None:
    """``Term -> pymbolic -> Term`` round-trips all core expression and proposition nodes."""
    import pymbolic.primitives as prim

    x, y, z, i, j = Var("x"), Var("y"), Var("z"), Var("i"), Var("j")
    a, f = Var("a"), Var("f")

    cases = [
        x,
        0,
        42,
        -7,
        3.5,
        1 + 2j,
        True,
        False,
        x + y + z,
        x - y,
        -x,
        x * y * z,
        Quotient(x, y),
        FloorDiv(x, y),
        Remainder(x, y),
        Power(x + 1, 3),
        BitwiseXor((x, y, z)),
        LeftShift(x, 2),
        RightShift(x, 1),
        Call(f, (x, y + 1)),
        Subscript(a, i),
        Subscript(a, (i, j)),
        Subscript(a, (i,)),
        Comparison(x, "==", y),
        Comparison(x, "!=", y),
        Comparison(x, "<", y),
        Comparison(x, "<=", y),
        Comparison(x, ">", y),
        Comparison(x, ">=", y),
        LogicalAnd((x < y, y < z)),
        LogicalOr((x == 0, y == 0)),
        LogicalNot(x < y),
        Abs(x - y),
        Elementary("exp", x),
        Elementary("log", x),
        Elementary("sqrt", x),
        Elementary("real", z),
        Elementary("imag", z),
        Elementary("conj", z),
        Extremum("min", (x, y)),
        Extremum("max", (x, y, z)),
        lanky.sin(x),
        lanky.cos(y),
        lanky.tan(x + y),
    ]

    for term in cases:
        pym = bridge.to_pymbolic(term)
        # Every translated expression must stringify cleanly with pymbolic's StringifyMapper.
        assert isinstance(str(pym), str)
        rebuilt = bridge.from_pymbolic(pym)
        assert structurally_equal(rebuilt, term), (
            f"round-trip mismatch for {term!r}: got {rebuilt!r} via {pym!r}"
        )

    # Dim lowers cleanly to pymbolic.Variable and comes back as Var with the same name.
    dim_pym = bridge.to_pymbolic(Dim("N"))
    assert dim_pym == prim.Variable("N")
    assert structurally_equal(bridge.from_pymbolic(dim_pym), Var("N"))

    # NamedNumber (lanky.pi) lowers to Call(Variable("pi"), ()) and round-trips to pi.term.
    pi_pym = bridge.to_pymbolic(lanky.pi)
    assert pi_pym == prim.Call(prim.Variable("pi"), ())
    assert str(pi_pym) == "pi()"
    assert structurally_equal(bridge.from_pymbolic(pi_pym), lanky.pi.term)

    # User-declared OpaqueCall lowers to prim.Call(Variable(name), args) and stringifies cleanly.
    g = opaque("bessel_j", 2)
    g_pym = bridge.to_pymbolic(g(x, y))
    assert g_pym == prim.Call(prim.Variable("bessel_j"), (prim.Variable("x"), prim.Variable("y")))
    assert str(g_pym) == "bessel_j(x, y)"
    assert structurally_equal(bridge.from_pymbolic(g_pym), Call(Var("bessel_j"), (x, y)))


@requires_pymbolic
def test_roundtrip_pymbolic_to_lanky_to_pymbolic() -> None:
    """``pymbolic -> Term -> pymbolic`` preserves structure and semantics across primitives."""
    import pymbolic.primitives as prim

    px, py, pz = prim.Variable("x"), prim.Variable("y"), prim.Variable("z")
    pa, pf = prim.Variable("a"), prim.Variable("f")

    cases = [
        px,
        prim.Sum((px, py, 3)),
        prim.Product((2, px, py)),
        prim.Quotient(px, py),
        prim.FloorDiv(px, 2),
        prim.Remainder(px, 4),
        prim.Power(px, py),
        prim.BitwiseXor((px, py)),
        prim.LeftShift(px, 3),
        prim.RightShift(px, 1),
        prim.Call(pf, (px, py)),
        prim.Call(prim.Variable("abs"), (px,)),
        prim.Call(prim.Variable("exp"), (px,)),
        prim.Call(prim.Variable("log"), (px,)),
        prim.Call(prim.Variable("sqrt"), (px,)),
        prim.Call(prim.Variable("sin"), (px,)),
        prim.Call(prim.Variable("cos"), (px,)),
        prim.Call(prim.Variable("min"), (px, py)),
        prim.Call(prim.Variable("max"), (px, py, pz)),
        prim.Subscript(pa, px),
        prim.Subscript(pa, (px, py)),
        prim.Comparison(px, "<=", py),
        prim.LogicalAnd((prim.Comparison(px, ">", 0), prim.Comparison(py, "<", 10))),
        prim.LogicalOr((prim.Comparison(px, "==", 0), prim.Comparison(py, "==", 0))),
        prim.LogicalNot(prim.Comparison(px, "!=", py)),
    ]

    for expr in cases:
        term = bridge.from_pymbolic(expr)
        rebuilt = bridge.to_pymbolic(term)
        assert rebuilt == expr, f"pymbolic round-trip mismatch: {expr!r} -> {term!r} -> {rebuilt!r}"

    # prim.Min / prim.Max map to Extremum and lower to clean Call(Variable("min"/"max"), args).
    assert structurally_equal(
        bridge.from_pymbolic(prim.Min((px, py))),
        Extremum("min", (Var("x"), Var("y"))),
    )
    assert structurally_equal(
        bridge.from_pymbolic(prim.Max((px, py, pz))),
        Extremum("max", (Var("x"), Var("y"), Var("z"))),
    )
    assert bridge.to_pymbolic(bridge.from_pymbolic(prim.Min((px, py)))) == prim.Call(
        prim.Variable("min"), (px, py)
    )

    # prim.NaN converts to float("nan").
    nan_term = bridge.from_pymbolic(prim.NaN())
    assert isinstance(nan_term, float) and math.isnan(nan_term)

    # recognize_builtins=False keeps Call(Var("abs"), (Var("x"),)) raw.
    raw_call = bridge.from_pymbolic(
        prim.Call(prim.Variable("abs"), (px,)),
        recognize_builtins=False,
    )
    assert isinstance(raw_call, Call)
    assert structurally_equal(raw_call, Call(Var("abs"), (Var("x"),)))


@requires_pymbolic
def test_exact_fractions_and_integers_bridge_cleanly() -> None:
    """Exact ``int`` and ``Fraction`` values lower cleanly to pymbolic and preserve exact value."""
    import pymbolic.primitives as prim
    from pymbolic.mapper.evaluator import evaluate as pymbolic_eval

    x = Var("x")
    expr = Fraction(1, 2) * x + Fraction(3, 4) + Fraction(6, 2)
    pym = bridge.to_pymbolic(expr)

    # Integer-valued Fraction(6, 2) simplifies to exact int 3; non-integers become prim.Quotient.
    assert pym == prim.Sum(
        (
            prim.Product((prim.Quotient(1, 2), prim.Variable("x"))),
            prim.Quotient(3, 4),
            3,
        )
    )
    # pymbolic's StringifyMapper and EvaluationMapper both succeed without foreign-object errors.
    assert str(pym) == "(1 / 2)*x + 3 / 4 + 3"
    assert pymbolic_eval(pym, {"x": 2}) == pytest.approx(4.75)

    # Round-trip back into lanky preserves exact rational semantics under exact_reading().
    rebuilt = bridge.from_pymbolic(pym)
    with exact_reading():
        assert evaluate(rebuilt, {"x": 2}) == Fraction(19, 4)

    # Direct Fraction passed into from_pymbolic is preserved verbatim.
    exact_frac = bridge.from_pymbolic(Fraction(5, 7))
    assert type(exact_frac) is Fraction and exact_frac == Fraction(5, 7)


@requires_pymbolic
def test_formal_only_and_unknown_nodes_raise_or_delegate_to_on_unknown() -> None:
    """Formal-only nodes and unknown pymbolic nodes raise ``Untranslatable`` unless hooked."""
    import pymbolic.primitives as prim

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
            bridge.to_pymbolic(node)

    # Nested custom plugin Term raises Untranslatable by default, and delegates to on_unknown=.
    @dataclasses.dataclass(frozen=True, eq=False)
    class CustomReduction(ExprTerm):
        tag: str
        operand: Any

        def children(self) -> tuple[Any, ...]:
            return (self.operand,)

        def with_children(self, new_children: Sequence[Any]) -> CustomReduction:
            return CustomReduction(self.tag, new_children[0])

    custom = CustomReduction("axis_sum", x + 1)
    with pytest.raises(bridge.Untranslatable):
        bridge.to_pymbolic(2 * custom)

    handled = bridge.to_pymbolic(
        2 * custom,
        on_unknown=lambda node: prim.Call(
            prim.Variable(f"custom_{node.tag}"),
            (bridge.to_pymbolic(node.operand),),
        ),
    )
    assert handled == prim.Product(
        (2, prim.Call(prim.Variable("custom_axis_sum"), (prim.Sum((prim.Variable("x"), 1)),)))
    )
    assert str(handled) == "2*custom_axis_sum(x + 1)"

    # Formal Sum can also be bridged via on_unknown=.
    s_node = Sum(((i, Fin[n]),), i * x, None)
    s_pym = bridge.to_pymbolic(
        s_node + 1,
        on_unknown=lambda node: prim.Variable("S_total") if isinstance(node, Sum) else node,
    )
    assert s_pym == prim.Sum((prim.Variable("S_total"), 1))

    # Unsupported pymbolic primitives (If, Lookup, CallWithKwargs) raise unless on_unknown= handles.
    from constantdict import constantdict

    px, py = prim.Variable("x"), prim.Variable("y")
    pym_if = prim.If(prim.Comparison(px, ">", 0), px, py)
    pym_lookup = prim.Lookup(prim.Variable("math"), "sin")
    pym_kwcall = prim.CallWithKwargs(prim.Variable("f"), (px,), constantdict({"axis": 0}))
    for unsupported in (pym_if, pym_lookup, pym_kwcall):
        with pytest.raises(bridge.Untranslatable):
            bridge.from_pymbolic(unsupported)

    # Nested on_unknown hook in from_pymbolic translates prim.If cleanly.
    hooked = bridge.from_pymbolic(
        prim.Sum((pym_if, 1)),
        on_unknown=lambda node: Call(
            Var("where"),
            (
                bridge.from_pymbolic(node.condition),
                bridge.from_pymbolic(node.then),
                bridge.from_pymbolic(node.else_),
            ),
        ),
    )
    assert structurally_equal(hooked, Add((Call(Var("where"), (x > 0, x, y)), 1)))


# }}}
