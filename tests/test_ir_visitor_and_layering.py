"""Tests for OpTrait, TermVisitor/TermFolder/TermRewriter, and backend-isolation ratchets."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path
from typing import Any

import pymbolic.primitives as prim
import pytest

import lanky.terms as terms
from lanky.prelude import Fin, Fn, Nat, Real
from lanky.terms import (
    Abs,
    Add,
    BitwiseXor,
    BuiltinName,
    Call,
    Comparison,
    Dim,
    Elementary,
    Exists,
    Extremum,
    FloorDiv,
    Forall,
    HasSum,
    LeftShift,
    LogicalAnd,
    LogicalNot,
    LogicalOr,
    MixedPartial,
    OpaqueCall,
    Power,
    Product,
    Quotient,
    Remainder,
    RightShift,
    Subscript,
    Sum,
    Var,
    opaque,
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


# {{{ AST sample gallery


def _sample_nodes() -> list[Any]:
    """One representative instance for every AST node class in ``lanky.terms`` and pymbolic."""
    x, y, i, n = Var("x"), Var("y"), Var("i"), Var("n")
    f = Var("f")
    g = opaque("g", 2)
    series = Sum(((i, Nat),), Power(x, i), None)
    return [
        x,
        Dim("N"),
        BuiltinName("abs"),
        Add((x, y)),
        Product((x, y)),
        Quotient(x, y),
        FloorDiv(x, y),
        Remainder(x, y),
        Power(x, 2),
        BitwiseXor((x, y)),
        LeftShift(x, 1),
        RightShift(x, 1),
        Call(f, (x, y)),
        Subscript(f, x),
        Subscript(f, (x, y)),
        Comparison(x, "<", y),
        Comparison(x, "==", y),
        LogicalAnd((x < y, y < n)),
        LogicalOr((x < y, y < n)),
        LogicalNot(x < y),
        Forall(((i, Fin[n]),), i < n, None),
        Forall(((i, Fin[n]),), i < n, i >= 0),
        Exists(((i, Nat),), i == x, None),
        Exists(((i, Nat),), i == x, i > 0),
        Sum(((i, Fin[n]),), f[i], None),
        Sum(((i, Fin[n]),), f[i], i > 0),
        MixedPartial(x, Power(x, 2), y, 1, 2),
        HasSum(series, y),
        Abs(x),
        Extremum("max", (x, y)),
        Extremum("min", (x, y)),
        Elementary("exp", x),
        OpaqueCall(g, (x, y)),
        # Plain pymbolic counterparts
        prim.Variable("x"),
        prim.Sum((x, y)),
        prim.Product((x, y)),
        prim.Quotient(x, y),
        prim.FloorDiv(x, y),
        prim.Remainder(x, y),
        prim.Power(x, 2),
        prim.BitwiseXor((x, y)),
        prim.LeftShift(x, 1),
        prim.RightShift(x, 1),
        prim.Call(f, (x, y)),
        prim.Subscript(f, x),
        prim.Comparison(x, "<=", y),
        prim.LogicalAnd((x < y,)),
        prim.LogicalOr((x < y,)),
        prim.LogicalNot(x < y),
    ]


# }}}


# {{{ OpTrait tests


def test_every_lanky_terms_node_class_has_traits() -> None:
    """Every ``ExpressionNode`` subclass in ``lanky.terms`` has registered, pure traits."""
    node_classes = [
        obj
        for obj in vars(terms).values()
        if isinstance(obj, type) and issubclass(obj, prim.ExpressionNode)
    ]
    assert len(node_classes) >= 25
    for cls in node_classes:
        traits = op_traits(cls)
        assert traits != OpTrait.NONE, f"{cls.__name__} missing OpTrait registration"
        assert has_trait(cls, OpTrait.PURE), f"{cls.__name__} should carry OpTrait.PURE"


def test_op_trait_algebraic_properties() -> None:
    """Core arithmetic, integer, boolean, comparison, and quantifier traits match semantics."""
    x, y = Var("x"), Var("y")

    assert has_trait(Add, OpTrait.PURE | OpTrait.COMMUTATIVE | OpTrait.ASSOCIATIVE)
    assert has_trait(Add((x, y)), OpTrait.LINEAR | OpTrait.MONOTONE)
    assert not has_trait(Add, OpTrait.IDEMPOTENT)
    assert not has_trait(Add, OpTrait.EXACT_INT)

    assert has_trait(Product, OpTrait.PURE | OpTrait.COMMUTATIVE | OpTrait.ASSOCIATIVE)
    assert has_trait(Product, OpTrait.DISTRIBUTIVE)
    assert not has_trait(Product, OpTrait.LINEAR)

    assert op_traits(Quotient) == OpTrait.PURE
    assert not has_trait(Quotient, OpTrait.COMMUTATIVE)
    assert not has_trait(Quotient, OpTrait.EXACT_INT)

    for exact_cls in (FloorDiv, Remainder, LeftShift, RightShift):
        assert has_trait(exact_cls, OpTrait.PURE | OpTrait.EXACT_INT)
        assert not has_trait(exact_cls, OpTrait.COMMUTATIVE)

    assert has_trait(
        BitwiseXor, OpTrait.PURE | OpTrait.COMMUTATIVE | OpTrait.ASSOCIATIVE | OpTrait.EXACT_INT
    )

    assert has_trait(Comparison, OpTrait.PURE | OpTrait.BOOLEAN | OpTrait.COMPARISON)
    assert not has_trait(Comparison, OpTrait.COMMUTATIVE)
    assert has_trait(Comparison(x, "==", y), OpTrait.COMMUTATIVE | OpTrait.COMPARISON)
    assert has_trait(Comparison(x, "!=", y), OpTrait.COMMUTATIVE | OpTrait.COMPARISON)
    assert not has_trait(Comparison(x, "<", y), OpTrait.COMMUTATIVE)

    for logic_cls in (LogicalAnd, LogicalOr):
        assert has_trait(
            logic_cls,
            OpTrait.PURE
            | OpTrait.COMMUTATIVE
            | OpTrait.ASSOCIATIVE
            | OpTrait.IDEMPOTENT
            | OpTrait.DISTRIBUTIVE
            | OpTrait.BOOLEAN,
        )
    assert has_trait(LogicalNot, OpTrait.PURE | OpTrait.BOOLEAN)
    assert not has_trait(LogicalNot, OpTrait.COMMUTATIVE)

    for quant_cls in (Forall, Exists):
        assert has_trait(quant_cls, OpTrait.PURE | OpTrait.BOOLEAN | OpTrait.QUANTIFIER)

    assert has_trait(Sum, OpTrait.PURE | OpTrait.LINEAR | OpTrait.MONOTONE)
    assert has_trait(MixedPartial, OpTrait.PURE | OpTrait.LINEAR)
    assert has_trait(HasSum, OpTrait.PURE | OpTrait.BOOLEAN)
    assert has_trait(Abs, OpTrait.PURE | OpTrait.IDEMPOTENT)
    assert has_trait(
        Extremum("max", (x, y)),
        OpTrait.PURE
        | OpTrait.COMMUTATIVE
        | OpTrait.ASSOCIATIVE
        | OpTrait.IDEMPOTENT
        | OpTrait.MONOTONE,
    )
    assert has_trait(Elementary("exp", x), OpTrait.PURE | OpTrait.MONOTONE)
    assert has_trait(Elementary("log", x), OpTrait.PURE | OpTrait.MONOTONE)
    assert has_trait(Elementary("sqrt", x), OpTrait.PURE | OpTrait.MONOTONE)
    assert has_trait(Elementary("real", x), OpTrait.PURE | OpTrait.LINEAR | OpTrait.IDEMPOTENT)
    assert has_trait(Elementary("imag", x), OpTrait.PURE | OpTrait.LINEAR)
    assert not has_trait(Elementary("imag", x), OpTrait.IDEMPOTENT)
    assert has_trait(Elementary("conj", x), OpTrait.PURE | OpTrait.LINEAR)

    # Plain pymbolic counterparts
    assert op_traits(prim.Sum) == op_traits(Add)
    assert op_traits(prim.Product) == op_traits(Product)
    assert op_traits(prim.Variable) == op_traits(Var)

    # Non-AST values have NONE
    assert op_traits(42) == OpTrait.NONE
    assert op_traits(object()) == OpTrait.NONE


def test_register_op_traits_inheritance_and_validation() -> None:
    """``register_op_traits`` supports custom classes, MRO inheritance, and rejects bad inputs."""

    class CustomOp:
        pass

    class CustomSubOp(CustomOp):
        pass

    assert op_traits(CustomOp) == OpTrait.NONE
    assert op_traits(CustomSubOp()) == OpTrait.NONE

    registered = register_op_traits(CustomOp, OpTrait.PURE | OpTrait.COMMUTATIVE)
    assert registered == (OpTrait.PURE | OpTrait.COMMUTATIVE)
    assert has_trait(CustomOp, OpTrait.PURE | OpTrait.COMMUTATIVE)
    assert has_trait(CustomSubOp(), OpTrait.COMMUTATIVE)

    register_op_traits(CustomSubOp, OpTrait.PURE | OpTrait.IDEMPOTENT)
    assert has_trait(CustomSubOp, OpTrait.IDEMPOTENT)
    assert not has_trait(CustomSubOp, OpTrait.COMMUTATIVE)

    with pytest.raises(TypeError):
        register_op_traits("not-a-class", OpTrait.PURE)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        register_op_traits(CustomOp, 1)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        has_trait(CustomOp, 1)  # type: ignore[arg-type]


# }}}


# {{{ Visitor, Folder, Rewriter, and helper tests


def test_children_rebuild_and_identity_rewriter_across_all_nodes() -> None:
    """Every AST node round-trips via ``children``/``rebuild`` and ``TermRewriter`` identically."""
    identity = TermRewriter()
    for node in _sample_nodes():
        kids = children(node)
        assert rebuild(node, kids) is node, f"rebuild broke structural sharing for {node!r}"
        assert identity.visit(node) is node, f"identity rewrite allocated for {node!r}"
        assert term_size(node) == sum(1 for _ in walk_terms(node))


def test_rebuild_reconstructs_changed_children_preserving_metadata() -> None:
    """Changing a child via ``rebuild`` creates a new node while keeping metadata intact."""
    x, y, z, i, n = Var("x"), Var("y"), Var("z"), Var("i"), Var("n")
    g = opaque("g", 2)

    cmp_node = Comparison(x, "<=", y)
    rebuilt_cmp = rebuild(cmp_node, (z, y))
    assert rebuilt_cmp is not cmp_node
    assert isinstance(rebuilt_cmp, Comparison)
    assert rebuilt_cmp.operator == "<="
    assert rebuilt_cmp.left is z and rebuilt_cmp.right is y

    elem = Elementary("sqrt", x)
    rebuilt_elem = rebuild(elem, (z,))
    assert isinstance(rebuilt_elem, Elementary)
    assert rebuilt_elem.function == "sqrt"
    assert rebuilt_elem.argument is z

    ext = Extremum("min", (x, y))
    rebuilt_ext = rebuild(ext, (x, z))
    assert isinstance(rebuilt_ext, Extremum)
    assert rebuilt_ext.function == "min"
    assert rebuilt_ext.arguments == (x, z)

    ocall = OpaqueCall(g, (x, y))
    rebuilt_ocall = rebuild(ocall, (z, y))
    assert isinstance(rebuilt_ocall, OpaqueCall)
    assert rebuilt_ocall.symbol is g
    assert rebuilt_ocall.arguments == (z, y)

    sub_scalar = Subscript(Var("a"), x)
    rebuilt_sub_scalar = rebuild(sub_scalar, (Var("a"), z))
    assert isinstance(rebuilt_sub_scalar, Subscript)
    assert not isinstance(rebuilt_sub_scalar.index, tuple)
    assert rebuilt_sub_scalar.index is z

    sub_tuple = Subscript(Var("a"), (x, y))
    rebuilt_sub_tuple = rebuild(sub_tuple, (Var("a"), z, y))
    assert isinstance(rebuilt_sub_tuple, Subscript)
    assert isinstance(rebuilt_sub_tuple.index, tuple)
    assert rebuilt_sub_tuple.index == (z, y)

    fa = Forall(((i, Fin[n]),), i < n, i >= 0)
    rebuilt_fa = rebuild(fa, (i <= n, fa.guard))
    assert isinstance(rebuilt_fa, Forall)
    assert rebuilt_fa.binders is fa.binders
    assert structurally_equal(rebuilt_fa.body, i <= n)
    assert rebuilt_fa.guard is fa.guard

    mp = MixedPartial(x, Power(x, 2), y, 1, 2)
    rebuilt_mp = rebuild(mp, (Power(x, 3), y, 1, 2))
    assert isinstance(rebuilt_mp, MixedPartial)
    assert rebuilt_mp.variable is x
    assert structurally_equal(rebuilt_mp.body, Power(x, 3))

    with pytest.raises(ValueError):
        rebuild(x, (y,))
    with pytest.raises(ValueError):
        rebuild(Power(x, 2), (x,))
    with pytest.raises(ValueError):
        rebuild(Call(Var("f"), (x,)), ())


def test_visitor_single_dispatch_and_pymbolic_sum_disambiguation() -> None:
    """``prim.Sum`` dispatches to ``visit_Add`` while ``lanky.terms.Sum`` hits ``visit_Sum``."""
    x, y, i, n = Var("x"), Var("y"), Var("i"), Var("n")
    events: list[str] = []

    class RecordingVisitor(TermVisitor[None]):
        def visit_Add(self, node: Any) -> None:
            events.append(f"Add:{type(node).__module__}.{type(node).__name__}")
            self.generic_visit(node)

        def visit_Sum(self, node: Sum) -> None:
            events.append("Sum")
            self.generic_visit(node)

        def visit_Dim(self, node: Dim) -> None:
            events.append(f"Dim:{node.name}")

        def visit_Var(self, node: Any) -> None:
            events.append(f"Var:{node.name}")

    visitor = RecordingVisitor()
    visitor.visit(prim.Sum((x, Dim("N"))))
    visitor.visit(Sum(((i, Fin[n]),), Add((i, y)), None))
    visitor.visit(BuiltinName("abs"))
    visitor.visit(prim.Variable("z"))

    assert events == [
        "Add:pymbolic.primitives.Sum",
        "Var:x",
        "Dim:N",
        "Sum",
        "Add:lanky.terms.Add",
        "Var:i",
        "Var:y",
        "Var:abs",
        "Var:z",
    ]


def test_term_folder_depth_and_unimplemented_combine() -> None:
    """``TermFolder`` folds bottom-up cleanly and errors when ``combine`` is missing."""
    x, y, z = Var("x"), Var("y"), Var("z")

    class DepthFolder(TermFolder[int]):
        def combine(self, node: Any, child_results: tuple[int, ...]) -> int:
            return 1 + max(child_results, default=0)

    expr = Product((Add((x, Power(y, 2))), z))
    assert DepthFolder().visit(x) == 1
    assert DepthFolder().visit(expr) == 4
    assert term_size(expr) == 7

    with pytest.raises(NotImplementedError):
        TermFolder().visit(x)


def test_term_rewriter_structural_sharing_partial_rewrite() -> None:
    """Rewriting one branch keeps unchanged sibling subtrees identical by object identity."""
    x, y, z = Var("x"), Var("y"), Var("z")
    unchanged_branch = Product((y, Power(z, 3)))
    changed_branch = Add((x, 1))
    root = Add((unchanged_branch, changed_branch))

    class ReplaceXWithZero(TermRewriter):
        def visit_Var(self, node: Any) -> Any:
            return 0 if node.name == "x" else node

    rewritten = ReplaceXWithZero().visit(root)
    assert rewritten is not root
    assert rewritten.children[0] is unchanged_branch
    assert rewritten.children[1] is not changed_branch
    assert structurally_equal(rewritten.children[1], Add((0, 1)))

    # Rewriting a tree without ``x`` returns the exact same root object.
    assert ReplaceXWithZero().visit(unchanged_branch) is unchanged_branch


def test_walk_terms_preorder_and_deep_tree() -> None:
    """``walk_terms`` yields left-to-right pre-order and handles deep trees iteratively."""
    x, y = Var("x"), Var("y")
    expr = Add((Product((x, 2)), y))
    walked = list(walk_terms(expr))
    assert walked[0] is expr
    assert walked[1] is expr.children[0]
    assert walked[2] is x
    assert walked[3] == 2
    assert walked[4] is y
    assert len(walked) == term_size(expr)

    # Deep chain beyond typical recursion depth works iteratively.
    deep: Any = x
    for _ in range(1500):
        deep = Abs(deep)
    assert sum(1 for _ in walk_terms(deep)) == 1501


def test_free_vars_and_substitute_term_scoping_and_sharing() -> None:
    """``free_vars`` and ``substitute_term`` respect binder shadowing, domains, and sharing."""
    i, j, k, m, n, x, y = (Var(name) for name in ("i", "j", "k", "m", "n", "x", "y"))

    # Sequential dependent binders: i binds in Fin[i] and body; n and k remain free.
    dep = Forall(((i, Fin[n]), (j, Fin[i])), j < k, i >= 0)
    assert free_vars(dep) == frozenset({"n", "k"})

    # Refined binder domain: binder's own variable is excluded from its refinement props.
    ref = Forall(((i, Nat & (i > 0) & (i < m)),), i < k, None)
    assert free_vars(ref) == frozenset({"m", "k"})

    # FnType and SumType inside binder domains.
    fn_dom = Forall(((i, Fn[Fin[n], Real]),), i == x, None)
    assert free_vars(fn_dom) == frozenset({"n", "x"})
    sum_dom = Forall(((i, Fin[n] + Fin[m]),), i == x, None)
    assert free_vars(sum_dom) == frozenset({"n", "m", "x"})

    # MixedPartial: variable is bound in body, free in point/orders.
    mp = MixedPartial(x, Add((x, y)), x, 1, 2)
    assert free_vars(mp) == frozenset({"x", "y"})
    mp_no_point_x = MixedPartial(x, Add((x, y)), n, 1, 2)
    assert free_vars(mp_no_point_x) == frozenset({"y", "n"})

    # substitute_term structural sharing when mapping is empty or unused.
    assert substitute_term(dep, {}) is dep
    assert substitute_term(dep, {"unused": 99}) is dep
    assert substitute_term(dep, {Var("i"): 99}) is dep

    # Substituting free n and k updates both Fin[n] and body while keeping shadowed i untouched.
    sub_dep = substitute_term(dep, {"n": m, Var("k"): x, "i": 99})
    assert sub_dep is not dep
    assert structurally_equal(sub_dep.binders[0][1].bound, m)
    assert structurally_equal(sub_dep.binders[1][1].bound, i)
    assert structurally_equal(sub_dep.body, j < x)
    assert sub_dep.guard is dep.guard

    # Refined domain substitution respects own binder shadowing in props.
    sub_ref = substitute_term(ref, {"i": 99, "m": n})
    assert structurally_equal(sub_ref.binders[0][1].props[0], i > 0)
    assert structurally_equal(sub_ref.binders[0][1].props[1], i < n)

    # MixedPartial substitution shadows variable in body, not in point.
    sub_mp = substitute_term(mp, {"x": n, "y": k})
    assert structurally_equal(sub_mp.body, Add((x, k)))
    assert sub_mp.point is n

    # Plain pymbolic variables also substitute cleanly.
    plain = prim.Sum((prim.Variable("x"), prim.Variable("y")))
    assert structurally_equal(substitute_term(plain, {"x": 3}), prim.Sum((3, prim.Variable("y"))))

    with pytest.raises(TypeError):
        substitute_term(x, {123: y})


def test_dogfooded_outline_and_matching_preserve_structural_sharing() -> None:
    """Refactored helpers in ``outline.py`` and ``matching.py`` keep semantics and sharing."""
    from lanky.matching import FamilyValue, _apply_families, _names, _subterms
    from lanky.outline import _coefficients_first, _first_seen, _tidy

    x, y, i, n = Var("x"), Var("y"), Var("i"), Var("n")
    f = Var("f")

    fi = f[i]
    already_ordered = Product((2, x, fi))
    assert _coefficients_first(already_ordered) is already_ordered

    reordered = _coefficients_first(Product((fi, x, 2)))
    assert reordered.children == (2, x, fi)

    clean = Subscript(f, x)
    assert _tidy(clean) is clean
    assert _tidy(Power(x, 1)) is x
    assert _tidy(Quotient(x, 1)) is x
    assert _tidy(Quotient(0, x)) == 0
    assert _first_seen(Add((y, Product((2, x)), y))) == ["y", "x"]

    fam = {"f": FamilyValue((i,), Power(i, 2))}
    unrelated = Add((x, y))
    assert _apply_families(unrelated, fam) is unrelated
    applied = _apply_families(Add((x, f[n])), fam)
    assert structurally_equal(applied, Add((x, Power(n, 2))))

    quant = Forall(((i, Fin[n]),), f[i] == x, None)
    assert _names(quant) == {"i", "n", "f", "x"}
    subs = list(_subterms(quant))
    assert any(structurally_equal(term, f[i]) and local == frozenset({"i"}) for term, local in subs)


# }}}


# {{{ Backend-isolation layering ratchet tests


def _module_parts_for(path: Path) -> list[str]:
    rel = path.relative_to(SRC_ROOT.parent).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return parts


def _resolve_import_from(path: Path, node: ast.ImportFrom) -> str:
    if node.level == 0:
        return node.module or ""
    parts = _module_parts_for(path)
    package = parts if path.name == "__init__.py" else parts[:-1]
    ascend = node.level - 1
    base = package[: len(package) - ascend] if ascend else package
    if node.module:
        return ".".join([*base, node.module])
    return ".".join(base)


def _imports_matching(path: Path, prefixes: tuple[str, ...]) -> list[tuple[int, str]]:
    """Return ``(lineno, statement)`` for every import in ``path`` matching ``prefixes``."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                if any(name == p or name.startswith(f"{p}.") for p in prefixes):
                    found.append((node.lineno, f"import {name}"))
        elif isinstance(node, ast.ImportFrom):
            target = _resolve_import_from(path, node)
            if any(target == p or target.startswith(f"{p}.") for p in prefixes):
                names = ", ".join(alias.name for alias in node.names)
                found.append((node.lineno, f"from {target} import {names}"))
            else:
                for alias in node.names:
                    qualified = f"{target}.{alias.name}" if target else alias.name
                    if any(qualified == p or qualified.startswith(f"{p}.") for p in prefixes):
                        found.append((node.lineno, f"from {target} import {alias.name}"))
    return found


#: Legacy non-backend modules allowed to import ``lanky.lean`` until Phase 2 isolates them.
#: This set is a one-way ratchet: entries may be removed, NEVER added.
ALLOWED_NON_BACKEND_LEAN_IMPORTERS = frozenset(
    {
        "lanky/_cli_report.py",
        "lanky/explain.py",
        "lanky/matching.py",
        "lanky/obligations.py",
        "lanky/opaque_parameters.py",
        "lanky/proofs/compile.py",
        "lanky/proofs/driver.py",
        "lanky/proofs/hints.py",
        "lanky/semantics.py",
        "lanky/series_bounds.py",
        "lanky/suggest.py",
        "lanky/theory.py",
    }
)

#: Legacy non-backend modules allowed to import ``sympy`` until Phase 2 isolates them.
#: This set is a one-way ratchet: entries may be removed, NEVER added.
#: Phase 2A migrated ``induction.py``, ``sums.py``, and ``proofs/cases.py`` behind
#: ``lanky.cas`` capability helpers, driving the legacy allowlist to zero.
ALLOWED_NON_BACKEND_SYMPY_IMPORTERS: frozenset[str] = frozenset()


def test_traits_and_visitor_have_zero_backend_or_numeric_imports() -> None:
    """``traits.py`` and ``visitor.py`` import no lean, sympy, numpy, or pymbolic."""
    forbidden = ("lanky.lean", "lanky.oracles", "lanky.backends", "sympy", "numpy", "pymbolic")
    for filename in ("traits.py", "visitor.py"):
        path = SRC_ROOT / filename
        leaks = _imports_matching(path, forbidden)
        assert not leaks, f"{filename} has forbidden imports: {leaks}"

    # Verify in a clean subprocess that importing both modules loads none of the heavy backends.
    code = (
        "import sys, lanky.traits, lanky.visitor\n"
        "for mod in ('sympy', 'numpy', 'pymbolic', 'lanky.lean', 'lanky.oracles', "
        "'lanky.oracles.lean', 'lanky.backends', 'lanky.backends.lean'):\n"
        "    assert mod not in sys.modules, f'unexpectedly imported {mod}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_no_new_lean_imports_outside_backend_allowlist() -> None:
    """Ratchet: zero new non-backend modules import ``lanky.lean`` or ``lanky.backends.lean``."""
    oracles_dir = SRC_ROOT / "oracles"
    backends_dir = SRC_ROOT / "backends"
    violations: list[str] = []
    for path in sorted(SRC_ROOT.rglob("*.py")):
        if (
            oracles_dir in path.parents
            or backends_dir in path.parents
            or path == SRC_ROOT / "lean.py"
        ):
            continue
        rel = path.relative_to(SRC_ROOT.parent).as_posix()
        hits = _imports_matching(path, ("lanky.lean", "lanky.backends.lean"))
        if hits and rel not in ALLOWED_NON_BACKEND_LEAN_IMPORTERS:
            for lineno, detail in hits:
                violations.append(f"{rel}:{lineno}: {detail}")
    assert not violations, (
        "New non-backend Lean imports detected (blocked by RFC #312 layering ratchet):\n"
        + "\n".join(violations)
    )


def test_no_new_sympy_imports_outside_backend_allowlist() -> None:
    """Ratchet: zero non-backend modules may import ``sympy`` (see RFC #312)."""
    oracles_dir = SRC_ROOT / "oracles"
    backends_dir = SRC_ROOT / "backends"
    violations: list[str] = []
    for path in sorted(SRC_ROOT.rglob("*.py")):
        if (
            oracles_dir in path.parents
            or backends_dir in path.parents
            or path == SRC_ROOT / "cas.py"
        ):
            continue
        rel = path.relative_to(SRC_ROOT.parent).as_posix()
        hits = _imports_matching(path, ("sympy",))
        if hits and rel not in ALLOWED_NON_BACKEND_SYMPY_IMPORTERS:
            for lineno, detail in hits:
                violations.append(f"{rel}:{lineno}: {detail}")
    assert not violations, (
        "New non-backend sympy imports detected (blocked by RFC #312 layering ratchet):\n"
        + "\n".join(violations)
    )


# }}}
