"""Tests for native zero-pymbolic TermIR, plugin extensibility, and CI zero-pymbolic ratchet."""

from __future__ import annotations

import ast
import dataclasses
import pickle
import subprocess
import sys
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

from lanky.egraph import DEFAULT_RULES, EGraph, from_term, simplify_with_proof, to_term
from lanky.ir import (
    Abs,
    Add,
    BitwiseXor,
    Comparison,
    ExprTerm,
    OpKind,
    Power,
    Product,
    PropTerm,
    Subscript,
    SymbolicBoolError,
    Term,
    TermKey,
    UnknownVariableError,
    UnsupportedExpressionError,
    Var,
    evaluate,
    free_names,
    free_variables,
    render,
    structurally_equal,
)
from lanky.traits import OpTrait, has_trait, op_traits, register_op_traits
from lanky.visitor import (
    TermFolder,
    TermRewriter,
    TermVisitor,
    children,
    free_vars,
    rebuild,
    substitute_term,
    term_size,
    walk_terms,
)

SRC_ROOT = Path(__file__).resolve().parents[1] / "src" / "lanky"


# {{{ Mock plugin Term subclasses


@dataclasses.dataclass(frozen=True, eq=False)
class MockReduction(ExprTerm):
    """External plugin expression node (e.g. a domain-specific axis reduction)."""

    kind: str
    operand: Any
    axis: str

    def children(self) -> tuple[Any, ...]:
        return (self.operand,)

    def with_children(self, new_children: Sequence[Any]) -> MockReduction:
        if len(new_children) != 1:
            raise ValueError(f"MockReduction expects 1 child, got {len(new_children)}")
        if new_children[0] is self.operand:
            return self
        return MockReduction(self.kind, new_children[0], self.axis)

    def render_term(self, outer: int = 0) -> str:
        return f"reduce[{self.kind}, {self.axis}]({render(self.operand)})"


@dataclasses.dataclass(frozen=True, eq=False, slots=True)
class MockPredicate(PropTerm):
    """External plugin proposition node with custom structural key."""

    tag: str
    lhs: Any
    rhs: Any

    def children(self) -> tuple[Any, ...]:
        return (self.lhs, self.rhs)

    def with_children(self, new_children: Sequence[Any]) -> MockPredicate:
        if len(new_children) != 2:
            raise ValueError(f"MockPredicate expects 2 children, got {len(new_children)}")
        if new_children[0] is self.lhs and new_children[1] is self.rhs:
            return self
        return MockPredicate(self.tag, new_children[0], new_children[1])

    def render_term(self, outer: int = 0) -> str:
        return f"{self.tag}({render(self.lhs)}, {render(self.rhs)})"


register_op_traits(MockReduction, OpTrait.PURE | OpTrait.LINEAR)
register_op_traits(MockPredicate, OpTrait.PURE | OpTrait.BOOLEAN)


# }}}


# {{{ Native TermIR core tests


def test_native_term_hierarchy_flattening_and_fraction_semantics() -> None:
    """Native arithmetic flattens Add/Product/BitwiseXor and supports int & Fraction cleanly."""
    x, y, z = Var("x"), Var("y"), Var("z")
    assert isinstance(x, ExprTerm)
    assert isinstance(x, Term)
    assert x.op is OpKind.VAR

    # Nested Add/Product/BitwiseXor flatten cleanly
    sum3 = (x + y) + z
    assert isinstance(sum3, Add)
    assert sum3.children == (x, y, z)
    assert sum3.children() == (x, y, z)
    assert type(sum3.children()) is tuple
    assert render(sum3) == "x + y + z"

    prod3 = (x * y) * z
    assert isinstance(prod3, Product)
    assert prod3.children == (x, y, z)
    assert prod3.children() == (x, y, z)
    assert render(prod3) == "x*y*z"

    xor3 = (x ^ y) ^ z
    assert isinstance(xor3, BitwiseXor)
    assert xor3.children == (x, y, z)
    assert render(xor3) == "x ^ y ^ z"

    # Negation preserves rendering semantics
    assert render(x * -y) == "x*-y"
    assert render(-(x * y)) == "-x*y"
    assert render(-(x + y)) == "-(x + y)"

    # Exact Fraction & int arithmetic without workarounds
    half = Fraction(1, 2)
    expr = half * x + Fraction(3, 4) - y
    assert isinstance(expr, Add)
    assert evaluate(expr, {"x": 2, "y": Fraction(1, 4)}) == Fraction(3, 2)

    # Booleans are rejected by arithmetic operators
    with pytest.raises(TypeError):
        _ = x + True

    # Terms are NOT iterable despite implementing __getitem__ (prevents infinite subscript loops)
    from collections.abc import Iterable

    assert not isinstance(x, Iterable)
    with pytest.raises(TypeError, match="not iterable"):
        iter(x)

    # Comparisons build PropTerm instances, never bools
    cmp_term = x == y
    assert isinstance(cmp_term, PropTerm)
    assert isinstance(cmp_term, Comparison)
    assert cmp_term.op is OpKind.COMPARISON
    with pytest.raises(SymbolicBoolError):
        bool(cmp_term)

    # str() uses native render() without crashing on Abs or custom terms
    assert str(Abs(x)) == "abs(x)"
    assert Subscript(Var("a"), x).index_tuple == (x,)
    assert Subscript(Var("a"), (x, y)).index_tuple == (x, y)

    # Native evaluator errors
    with pytest.raises(UnknownVariableError):
        evaluate(x, {})
    with pytest.raises(UnsupportedExpressionError):
        evaluate(MockReduction("sum", x, "i"), {"x": 1})


def test_term_key_and_same_never_trigger_symbolic_bool_error() -> None:
    """``TermKey`` works safely as dict/set keys for expressions and propositions alike."""
    x, y = Var("x"), Var("y")
    p1 = (x + y) == 0
    p2 = (Var("x") + Var("y")) == 0
    p3 = (x + y) == 1

    assert p1.same(p2)
    assert not p1.same(p3)
    assert structurally_equal(p1, p2)

    k1, k2, k3 = TermKey(p1), TermKey(p2), TermKey(p3)
    assert k1 == k2
    assert k1 != k3
    assert hash(k1) == hash(k2)

    table = {k1: "matched", k3: "other"}
    assert table[k2] == "matched"
    assert len({k1, k2, k3}) == 2

    # Keys built from identical structure hash identically and have deterministic structural_key
    assert p1.structural_key() == p2.structural_key()
    assert p1.structural_key() != p3.structural_key()

    # Shared-subterm DAG hashing must stay linear in DAG size (never exponential in depth).
    dag: Any = Var("x") + Var("y")
    for idx in range(20):
        dag = (dag + Var("z")) * (dag - Var(f"c{idx % 4}"))
    h1 = hash(dag)
    h2 = hash(dag)
    assert h1 == h2
    assert TermKey(dag) == TermKey(dag)


# }}}


# {{{ Plugin-extensible Term contract tests


def test_mock_plugin_nodes_interoperate_with_visitor_rewriter_render_termkey_and_egraph() -> None:
    """External ``ExprTerm``/``PropTerm`` plugins work across every lanky core subsystem."""
    x, y, z = Var("x"), Var("y"), Var("z")
    red = MockReduction("sum", x + y, "i")
    red_dup = MockReduction("sum", Var("x") + Var("y"), "i")
    red_diff_axis = MockReduction("sum", x + y, "j")
    pred = MockPredicate("aligned", red, z)

    # 1. Hierarchy, op, traits
    assert isinstance(red, ExprTerm)
    assert isinstance(pred, PropTerm)
    assert red.op is OpKind.CUSTOM
    assert has_trait(red, OpTrait.PURE | OpTrait.LINEAR)
    assert has_trait(pred, OpTrait.PURE | OpTrait.BOOLEAN)
    assert not has_trait(red, OpTrait.BOOLEAN)
    assert op_traits(MockReduction) == (OpTrait.PURE | OpTrait.LINEAR)

    # 2. Operator overloading & render/str
    scaled = 2 * red + 1
    assert isinstance(scaled, Add)
    assert render(red) == "reduce[sum, i](x + y)"
    assert str(red) == "reduce[sum, i](x + y)"
    assert render(scaled) == "2*reduce[sum, i](x + y) + 1"
    assert render(pred) == "aligned(reduce[sum, i](x + y), z)"
    assert isinstance(red == z, Comparison)
    with pytest.raises(SymbolicBoolError):
        bool(pred)

    # 3. Structural equality, .same(), TermKey, and pickle
    assert red.same(red_dup)
    assert not red.same(red_diff_axis)
    assert structurally_equal(red, red_dup)
    assert not structurally_equal(red, red_diff_axis)
    assert TermKey(red) == TermKey(red_dup)
    assert TermKey(red) != TermKey(red_diff_axis)
    assert hash(TermKey(red)) == hash(TermKey(red_dup))
    assert {TermKey(red): 1}[TermKey(red_dup)] == 1
    assert pickle.loads(pickle.dumps(red)).same(red)
    assert pickle.loads(pickle.dumps(pred)).same(pred)

    # 4. Free-variable analysis
    assert free_names(red) == frozenset({"x", "y"})
    assert free_variables(red) == frozenset({"x", "y"})
    assert free_vars(red) == frozenset({"x", "y"})
    assert free_names(pred) == frozenset({"x", "y", "z"})
    assert free_vars(pred) == frozenset({"x", "y", "z"})

    # 5. children / rebuild / TermVisitor / TermFolder / TermRewriter / substitute_term
    assert children(red) == (red.operand,)
    assert structurally_equal(children(red), (x + y,))
    assert rebuild(red, (red.operand,)) is red
    assert children(pred) == (red, z)
    assert rebuild(pred, (red, z)) is pred

    visited: list[str] = []

    class PluginVisitor(TermVisitor[None]):
        def visit_MockReduction(self, node: MockReduction) -> None:
            visited.append(f"red:{node.kind}:{node.axis}")
            self.generic_visit(node)

        def visit_MockPredicate(self, node: MockPredicate) -> None:
            visited.append(f"pred:{node.tag}")
            self.generic_visit(node)

        def visit_Var(self, node: Var) -> None:
            visited.append(f"var:{node.name}")

    PluginVisitor().visit(pred)
    assert visited == ["pred:aligned", "red:sum:i", "var:x", "var:y", "var:z"]

    class CountNodes(TermFolder[int]):
        def combine(self, node: Any, child_results: tuple[int, ...]) -> int:
            return 1 + sum(child_results)

    assert CountNodes().visit(pred) == term_size(pred) == sum(1 for _ in walk_terms(pred))

    # Identity rewriter preserves object identity
    assert TermRewriter().visit(pred) is pred
    assert substitute_term(pred, {"unused": 99}) is pred

    # Partial rewrite updates plugin node cleanly while sharing untouched children
    rewritten = substitute_term(pred, {"x": Power(z, 2)})
    assert isinstance(rewritten, MockPredicate)
    assert rewritten.rhs is z
    assert isinstance(rewritten.lhs, MockReduction)
    assert rewritten.lhs.kind == "sum" and rewritten.lhs.axis == "i"
    assert render(rewritten) == "aligned(reduce[sum, i](z**2 + y), z)"

    # 6. Direct lanky.egraph interoperability (congruence closure + simplification + round-trip)
    eg = EGraph()
    r1 = eg.add_expr(from_term(MockReduction("sum", x + 0, "i")))
    r2 = eg.add_expr(from_term(MockReduction("sum", x, "i")))
    r_other = eg.add_expr(from_term(MockReduction("sum", x, "j")))
    eg.saturate(DEFAULT_RULES)
    assert eg.equivalent(r1, r2)
    assert not eg.equivalent(r1, r_other)

    simplified = simplify_with_proof(MockReduction("sum", x + 0, "i"))
    rebuilt_term = simplified.simplified_expr
    assert isinstance(rebuilt_term, MockReduction)
    assert rebuilt_term.same(MockReduction("sum", x, "i"))
    assert to_term(from_term(rebuilt_term)).same(rebuilt_term)


# }}}


# {{{ CI zero-pymbolic architecture ratchet


#: Only the strictly-lazy optional bridge module may import ``pymbolic`` inside function bodies.
ALLOWED_PYMBOLIC_IMPORTERS: frozenset[str] = frozenset({"lanky/interop/pymbolic.py"})


def test_zero_pymbolic_imports_across_entire_src_package() -> None:
    """CI ratchet: zero ``pymbolic`` imports outside ``src/lanky/interop/pymbolic.py`` (and none at
    module top level inside it).
    """
    violations: list[str] = []
    for path in sorted(SRC_ROOT.rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        if "pymbolic" not in source:
            continue
        tree = ast.parse(source, filename=str(path))
        rel = path.relative_to(SRC_ROOT.parent).as_posix()
        if rel in ALLOWED_PYMBOLIC_IMPORTERS:
            # Even in the optional bridge, module-level pymbolic imports are forbidden.
            for stmt in tree.body:
                if isinstance(stmt, ast.Import):
                    for alias in stmt.names:
                        if alias.name == "pymbolic" or alias.name.startswith("pymbolic."):
                            violations.append(
                                f"{rel}:{stmt.lineno}: top-level import {alias.name}"
                            )
                elif isinstance(stmt, ast.ImportFrom):
                    mod = stmt.module or ""
                    if mod == "pymbolic" or mod.startswith("pymbolic."):
                        violations.append(
                            f"{rel}:{stmt.lineno}: top-level from {mod} import ..."
                        )
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "pymbolic" or alias.name.startswith("pymbolic."):
                        violations.append(f"{rel}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "pymbolic" or mod.startswith("pymbolic."):
                    violations.append(f"{rel}:{node.lineno}: from {mod} import ...")
    assert not violations, "pymbolic imports found in src/lanky/:\n" + "\n".join(violations)


def test_end_to_end_zero_pymbolic_subprocess(tmp_path: Path) -> None:
    """End-to-end smoke test with ``sys.modules['pymbolic'] = None`` across all core subsystems."""
    claim_file = tmp_path / "sample_claims.py"
    claim_file.write_text(
        "from __future__ import annotations\n"
        "from lanky import Fin, Nat, Real, claim\n\n"
        "@claim\n"
        "def add_comm(x: Real, y: Real) -> x + y == y + x:\n"
        "    '''Addition commutes.'''\n\n"
        "@claim\n"
        "def fin_bound(n: Nat) -> all(i < n for i in Fin[n]):\n"
        "    '''Every Fin[n] index is below n.'''\n",
        encoding="utf-8",
    )

    script = f"""from __future__ import annotations
import sys
sys.modules["pymbolic"] = None
sys.modules["pymbolic.primitives"] = None
sys.modules["pymbolic.mapper"] = None
sys.modules["pymbolic.mapper.evaluator"] = None

from fractions import Fraction
import lanky
from lanky import Fin, Nat, Real, claim, exp, sqrt
from lanky.check import check_path
from lanky.diagnose import check_arith_safety, diagnose_claim
from lanky.egraph import replay_proof, simplify_with_proof
from lanky.faithful import faithful_fact
from lanky.intervals import Interval, compare, exact
from lanky.ir import TermKey, Var, evaluate, render, structurally_equal
from lanky.ledger import Status
from lanky.oracles.egraph import EGraphOracle
from lanky.oracles.test import TestOracle
from lanky.visitor import TermRewriter, TermVisitor, substitute_term

# 1. @claim + tracing
@claim
def square_nonneg(x: Real) -> x * x >= 0:
    '''Squares are nonnegative.'''

@claim
def sum_const(n: Nat) -> all(i + 1 > i for i in Fin[n]):
    '''Strict increment on Fin[n].'''

@claim
def bad_claim(x: Real) -> x * x > 0:
    '''False at x = 0.'''

assert TestOracle().establish(square_nonneg.fact()).status is Status.TESTED
assert TestOracle().establish(sum_const.fact()).status is Status.TESTED

# 2. TermVisitor / TermRewriter / TermKey
x, y = Var("x"), Var("y")
expr = (x + y) * Fraction(1, 2) + exp(x) + sqrt(y)
expr2 = (Var("x") + Var("y")) * Fraction(1, 2) + exp(Var("x")) + sqrt(Var("y"))
assert TermKey(expr) == TermKey(expr2)
assert structurally_equal(substitute_term(x + y, {{"x": 3}}), 3 + y)
assert TermRewriter().visit(expr) is expr
seen = []
class V(TermVisitor[None]):
    def visit_Var(self, n):
        seen.append(n.name)
V().visit(expr)
assert seen == ["x", "y", "x", "y"]
assert evaluate(x + Fraction(1, 3), {{"x": 2}}) == Fraction(7, 3)

# 3. egraph + EGraphOracle
res = simplify_with_proof(x * 1 + 0)
assert replay_proof(res.proof)
@claim
def ring_id(a: Real, b: Real) -> (a + b) * 1 + 0 == b + a:
    '''Ring identity for egraph oracle.'''
verdict = EGraphOracle().establish(ring_id.fact())
assert verdict is not None and verdict.status is Status.DECIDED

# 4. intervals
iv = Interval(Fraction(1), Fraction(2))
assert compare(">", iv, exact(0)) is True

# 5. diagnose
diag = diagnose_claim(bad_claim)
assert diag.minimal_witness is not None
safety = check_arith_safety(square_nonneg)
assert safety.ok

# 6. faithful
ff = faithful_fact(square_nonneg)
assert ff.status is Status.TESTED

# 7. lanky check (check_path)
ledger = check_path({str(claim_file)!r})
claim_entries = [entry for entry in ledger if entry.kind == "claim"]
assert len(claim_entries) == 2
assert all(entry.status in (Status.DECIDED, Status.TESTED, Status.PROVED) for entry in ledger)

# 8. lanky.interop stays strictly lazy and never imports pymbolic on import
import lanky.interop
assert "lanky.interop.pymbolic" not in sys.modules
assert lanky.interop.list_bridges() == ("maxima", "pymbolic")
assert sys.modules["pymbolic"] is None

import lanky.interop.pymbolic as pymbolic_bridge
assert pymbolic_bridge.is_available() is False
assert pymbolic_bridge.optional_pymbolic() is None
try:
    pymbolic_bridge.to_pymbolic(Var("x"))
except ImportError as exc:
    assert 'pip install "lanky[pymbolic]"' in str(exc)
else:
    raise AssertionError("expected ImportError when pymbolic is absent")

assert sys.modules["pymbolic"] is None
print("ZERO_PYMBOLIC_E2E_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Zero-pymbolic E2E failed:\n{proc.stderr}\n{proc.stdout}"
    assert "ZERO_PYMBOLIC_E2E_OK" in proc.stdout


# }}}
