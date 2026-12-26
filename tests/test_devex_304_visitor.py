"""Tests for #304 (lazy exports, onboarding docs, runtime hints) and #312 visitor adoption."""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

import lanky
from lanky import cli
from lanky.prelude import Fin, Fn, Int, Nat, Real
from lanky.terms import (
    Abs,
    Add,
    Call,
    Comparison,
    Elementary,
    Exists,
    FloorDiv,
    Forall,
    Power,
    Quotient,
    ReadTooEarly,
    Subscript,
    Sum,
    Var,
    opaque,
)

ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = ROOT / "src" / "lanky"


# {{{ 1. Lazy PEP 562 top-level exports & import speed (#304)


def test_lazy_top_level_exports_include_egraph_traits_visitor_and_known() -> None:
    """``egraph``, ``traits``, ``visitor``, ``known``, and ``hpc`` are lazily exported."""
    for name in ("egraph", "traits", "visitor", "known", "hpc"):
        assert name in lanky.__all__
        assert name in dir(lanky)

    import lanky.egraph as egraph_mod
    import lanky.traits as traits_mod
    import lanky.visitor as visitor_mod

    assert lanky.egraph is egraph_mod
    assert lanky.traits is traits_mod
    assert lanky.visitor is visitor_mod


def test_bare_import_lanky_is_fast_and_zero_dep() -> None:
    """Bare ``import lanky`` avoids eager submodule/backend loads and stays fast."""
    src_dir = str(SRC_ROOT.parent)
    env = {**os.environ, "PYTHONPATH": src_dir}
    code = (
        "import sys, time\n"
        "t0 = time.perf_counter()\n"
        "import lanky\n"
        "elapsed_ms = (time.perf_counter() - t0) * 1000.0\n"
        "for mod in (\n"
        "    'lanky.egraph', 'lanky.traits', 'lanky.visitor', 'lanky.known', 'lanky.hpc',\n"
        "    'lanky.oracles', 'numpy', 'pymbolic', 'sympy',\n"
        "):\n"
        "    assert mod not in sys.modules, f'eagerly imported {mod}'\n"
        "assert elapsed_ms < 50.0, f'import lanky took {elapsed_ms:.2f} ms'\n"
        "# Accessing lanky.traits and lanky.visitor keeps heavy numeric/solver deps unloaded.\n"
        "assert hasattr(lanky.traits, 'OpTrait')\n"
        "assert hasattr(lanky.visitor, 'TermVisitor')\n"
        "for mod in ('numpy', 'pymbolic', 'sympy', 'lanky.oracles'):\n"
        "    assert mod not in sys.modules, f'unexpectedly imported {mod}'\n"
        "# Accessing lanky.egraph resolves cleanly on demand.\n"
        "assert hasattr(lanky.egraph, 'EGraph')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_lanky_check_all_is_clean() -> None:
    """``lanky.check.__all__`` defines the public API without leaking stdlib internals."""
    import lanky.check as check_mod

    assert dir(check_mod) == sorted(check_mod.__all__)
    assert "check" in check_mod.__all__
    assert "check_path" in check_mod.__all__


# }}}


# {{{ 2. Onboarding docs, CLI epilog, and runtime missing-future-annotations hints (#304)


def test_cli_help_includes_annotations_and_ruff_hint(capsys) -> None:
    """``lanky --help`` surfaces the ``from __future__ import annotations`` / ``F821`` tip."""
    with pytest.raises(SystemExit) as raised:
        cli.main(["--help"])
    assert raised.value.code == 0
    out = capsys.readouterr().out
    assert "from __future__ import annotations" in out
    assert "F821" in out


def test_docs_provide_valid_copy_pasteable_pyproject_snippets_and_pep649_guidance() -> None:
    """``README.md``, ``quickstart.md``, and ``setup.md`` document Ruff, Pyright, and PEP 649."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    quickstart = (ROOT / "docs" / "quickstart.md").read_text(encoding="utf-8")
    setup = (ROOT / "docs" / "setup.md").read_text(encoding="utf-8")

    for page_text in (readme, quickstart, setup):
        assert "from __future__ import annotations" in page_text
        assert "PEP 649" in page_text

    readme_toml_blocks = re.findall(r"^```toml\n(.*?)^```$", readme, flags=re.MULTILINE | re.DOTALL)
    assert readme_toml_blocks, "README.md should include a copy-pasteable TOML snippet"
    parsed_readme = tomllib.loads(readme_toml_blocks[0])
    ignores = parsed_readme["tool"]["ruff"]["lint"]["per-file-ignores"]
    assert any("F821" in codes for codes in ignores.values())

    setup_toml_blocks = re.findall(r"^```toml\n(.*?)^```$", setup, flags=re.MULTILINE | re.DOTALL)
    assert setup_toml_blocks, "docs/setup.md should include a copy-pasteable TOML snippet"
    parsed_setup = tomllib.loads(setup_toml_blocks[0])
    setup_ignores = parsed_setup["tool"]["ruff"]["lint"]["per-file-ignores"]
    assert any("F821" in codes for codes in setup_ignores.values())
    assert "pyright" in parsed_setup["tool"]


def test_runtime_missing_future_annotations_raises_read_too_early_directly() -> None:
    """On Python 3.14+ (PEP 649), bare ``@claim`` / ``@condition`` give a clear ``ReadTooEarly``."""
    from lanky.mistakes import annotation_read_too_early

    # Direct unit test of the helper across Python 3.12-3.14.
    def sample_fn(x: int) -> int:
        return x

    param_err = NameError("name 'x' is not defined", name="x")
    hint = annotation_read_too_early(param_err, sample_fn)
    assert hint is not None
    assert "from __future__ import annotations" in hint

    unrelated_err = NameError("name 'unknown_symbol' is not defined", name="unknown_symbol")
    assert annotation_read_too_early(unrelated_err, sample_fn) is None

    if sys.version_info >= (3, 14):
        src_claim = (
            "from lanky import Real, claim\n\n"
            "@claim\n"
            "def bad_claim(x: Real) -> x ** 2 >= 0:\n"
            "    '''Missing future annotations.'''\n"
        )
        with pytest.raises(ReadTooEarly, match="from __future__ import annotations"):
            exec(compile(src_claim, "demo_claim.py", "exec", dont_inherit=True), {})

        src_cond = (
            "from lanky import Real, condition\n\n"
            "@condition\n"
            "def bad_cond(x: Real, pos: x > 0):\n"
            "    '''Missing future annotations.'''\n"
        )
        with pytest.raises(ReadTooEarly, match="from __future__ import annotations"):
            exec(compile(src_cond, "demo_cond.py", "exec", dont_inherit=True), {})


# }}}


# {{{ 3. Broadened TermVisitor / TermFolder / walk_terms / children adoption (Refs #312)


REFACTORED_MODULES = (
    "testing.py",
    "_term_ops.py",
    "semantics.py",
    "suggest.py",
    "_hyp_suggest.py",
    "diagnose/core.py",
    "diagnose/safety.py",
    "mistakes.py",
)


@pytest.mark.parametrize("filename", REFACTORED_MODULES)
def test_refactored_modules_adopt_lanky_visitor_and_drop_init_args(filename: str) -> None:
    """Every refactored module imports ``lanky.visitor`` and no longer uses ``init_args``."""
    source = (SRC_ROOT / filename).read_text(encoding="utf-8")
    tree = ast.parse(source, filename=filename)
    imports_visitor = False
    imports_init_args = False
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "lanky.visitor":
            imports_visitor = True
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "init_args":
                    imports_init_args = True
    assert imports_visitor, f"{filename} should import from lanky.visitor"
    assert not imports_init_args, f"{filename} should not import init_args"


def test_testing_walk_shape_with_term_folder() -> None:
    """``testing.walk_shape`` computes exact free sizes and domain depth via ``TermFolder``."""
    from lanky.testing import walk_shape

    n, m, i = Var("n"), Var("m"), Var("i")
    f = Var("f")
    variables = [("n", Nat), ("m", Nat), ("f", Fn[Fin[n], Fin[m], Real])]
    goal = Forall(((i, Fin[n]),), f[i, 0] == f[i, 0], None)
    sizes, depth = walk_shape(variables, [], goal)
    assert sizes == {"n", "m"}
    assert depth == 2

    nested = Forall(((i, Fin[n]),), Exists(((Var("j"), Fin[m]),), i + Var("j") >= 0, None), None)
    sizes2, depth2 = walk_shape([("n", Nat), ("m", Nat)], [], nested)
    assert sizes2 == {"n", "m"}
    assert depth2 == 2


def test_term_ops_applications_with_visitor() -> None:
    """``_term_ops`` application collectors match nested calls/subscripts inside binders."""
    from lanky._term_ops import application_nodes, application_triples, applications

    i, n = Var("i"), Var("n")
    f, g = Var("f"), Var("g")
    inner_call = Call(g, (i,))
    outer_sub = Subscript(f, inner_call)
    expr = Forall(((i, Fin[n]),), Comparison(outer_sub, ">=", 0), None)

    apps = applications(expr)
    assert [name for name, _ in apps] == ["f", "g"]

    nodes = application_nodes(expr, {"f": True, "g": True})
    assert nodes == [outer_sub, inner_call]

    triples: list[tuple[str, tuple[object, ...], object]] = []
    application_triples(expr, triples)
    assert [(name, node) for name, _args, node in triples] == [("f", outer_sub), ("g", inner_call)]


def test_semantics_visitor_checks() -> None:
    """``semantics`` helpers preserve exact sort and division detection via ``TermVisitor``."""
    from lanky.semantics import (
        divides_by_possible_zero,
        sorts_of,
        truly_divides_by_possible_zero,
    )

    x, y, n = Var("x"), Var("y"), Var("n")
    expr = Forall(
        ((n, Fin[Var("m")]), (x, Real), (y, Int)),
        Comparison(FloorDiv(n, y), "<=", Quotient(x, Var("d"))),
        None,
    )
    assert sorts_of(expr) == {"Nat", "Real", "Int"}
    assert divides_by_possible_zero(expr)
    assert truly_divides_by_possible_zero(expr)
    assert not divides_by_possible_zero(FloorDiv(n, 2))
    assert not truly_divides_by_possible_zero(Quotient(x, 3))


def test_suggest_and_hyp_suggest_with_visitor() -> None:
    """``suggest`` and ``_hyp_suggest`` traversals preserve exact behavior via ``lanky.visitor``."""
    from lanky._hyp_suggest import _walk_nodes
    from lanky.suggest import _has_function, _subterms

    x, n, i = Var("x"), Var("n"), Var("i")
    g = opaque("g", 1)
    assert _has_function(Abs(x))
    assert _has_function(Elementary("exp", x))
    assert _has_function(Add((1, g(x))))
    assert not _has_function(Add((x, 1)))

    quant = Forall(((i, Fin[n]),), Comparison(Abs(x + i), ">=", 0), None)
    subterms = [t for t, _scope in _subterms(quant, {"x": Real, "n": Nat})]
    assert any(isinstance(t, Abs) for t in subterms)

    walked = _walk_nodes(quant)
    assert any(node is quant for node in walked)
    assert any(isinstance(node, Abs) for node in walked)
    assert any(isinstance(node, Var) and node.name == "n" for node in walked)


def test_diagnose_visitor_extractors_and_nat_checker() -> None:
    """``diagnose`` extractors and ``_is_nat_expr`` preserve exact behavior via ``TermVisitor``."""
    from lanky.diagnose import (
        _contains_divisor,
        _contains_node,
        _extract_exponent_vars,
        _extract_int_constants,
        _is_nat_expr,
    )

    n, k, x = Var("n"), Var("k"), Var("x")
    expr = Forall(
        ((n, Fin[Add((k, 3))]),),
        Comparison(Power(x, k + 1), ">=", FloorDiv(n, k + 2)),
        None,
    )
    assert _extract_exponent_vars([expr]) == {"k"}
    assert _extract_int_constants([expr]) == [1, 2, 3]
    assert _contains_divisor(expr, k + 2)
    assert not _contains_divisor(expr, k + 99)
    assert _contains_node(expr, Power(x, k + 1))

    env = {"n": Nat, "k": Int, "x": Real}
    assert _is_nat_expr(Add((n, 2)), env)
    assert _is_nat_expr(Abs(k), env)
    assert not _is_nat_expr(k, env)
    assert not _is_nat_expr(True, env)
    assert _is_nat_expr(Sum(((Var("i"), Fin[n]),), Var("i") + 1, None), env)


# }}}
