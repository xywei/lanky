"""Tests for Phase 2A backend isolation: Lean backend package, shims, and CAS helpers."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

SRC_ROOT = Path(__file__).resolve().parents[1] / "src" / "lanky"


# {{{ Lean backend package & backward-compatible shims


def test_lean_backend_submodules_and_thin_compat_shims() -> None:
    """``lanky.backends.lean`` houses the full Lean stack; legacy paths are thin shims."""
    import lanky.backends.lean as lean_pkg
    import lanky.backends.lean.cache as backend_cache
    import lanky.backends.lean.oracle as backend_oracle
    import lanky.backends.lean.printer as backend_printer
    import lanky.backends.lean.session as backend_session
    import lanky.backends.lean.tactics as backend_tactics
    import lanky.lean as compat_lean
    import lanky.oracles._lean_cache as compat_cache
    import lanky.oracles._lean_session as compat_session
    import lanky.oracles.lean as compat_oracle

    # Legacy modules alias the isolated backend modules directly so monkeypatching works both ways.
    assert compat_lean is backend_printer
    assert compat_oracle is backend_oracle
    assert compat_session is backend_session
    assert compat_cache is backend_cache

    # Package-level lazy exports match the underlying submodules.
    assert lean_pkg.printer is backend_printer
    assert lean_pkg.tactics is backend_tactics
    assert lean_pkg.session is backend_session
    assert lean_pkg.cache is backend_cache
    assert lean_pkg.oracle is backend_oracle
    assert lean_pkg.LeanStatement is backend_printer.LeanStatement
    assert lean_pkg.statement_of is backend_printer.statement_of
    assert lean_pkg.print_lean is backend_printer.print_lean
    assert lean_pkg.tactic_ladder is backend_tactics.tactic_ladder
    assert lean_pkg.LeanSession is backend_session.LeanSession
    assert lean_pkg.ProofCache is backend_cache.ProofCache
    assert lean_pkg.LeanOracle is backend_oracle.LeanOracle

    # Key legacy exports remain available on the shims.
    for attr in ("LeanStatement", "UnsupportedTerm", "print_lean", "statement_of", "dialect"):
        assert hasattr(compat_lean, attr)
    for attr in (
        "LeanOracle",
        "LeanSession",
        "ProofCache",
        "tactic_ladder",
        "family_induction_scripts",
        "exponential_laws",
        "use_tactic",
        "_mathlib_tactics",
        "_steps",
        "_OPENED",
    ):
        assert hasattr(compat_oracle, attr)

    with pytest.raises(AttributeError):
        _ = lean_pkg.does_not_exist

    # Every legacy shim file stays thin.
    for rel in (
        "lean.py",
        "oracles/lean.py",
        "oracles/_lean_session.py",
        "oracles/_lean_cache.py",
    ):
        lines = (SRC_ROOT / rel).read_text(encoding="utf-8").splitlines()
        assert len(lines) <= 20, f"Shim {rel} unexpectedly grew to {len(lines)} lines"


def test_lean_backend_printer_import_is_lazy_and_isolated() -> None:
    """Importing ``lanky.backends.lean.printer`` or ``lanky.lean`` stays lazy."""
    code = (
        "import sys, lanky.backends, lanky.lean\n"
        "for mod in (\n"
        "    'lanky.backends.lean.oracle',\n"
        "    'lanky.backends.lean.session',\n"
        "    'lanky.backends.lean.cache',\n"
        "    'lanky.backends.lean.tactics',\n"
        "    'lanky.oracles',\n"
        "    'lanky.oracles.lean',\n"
        "    'sympy',\n"
        "):\n"
        "    assert mod not in sys.modules, f'eagerly imported {mod}'\n"
        "assert 'lanky.backends.lean.printer' in sys.modules\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_lean_session_shim_monkeypatching_is_shared_with_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Patching ``lanky.oracles._lean_session`` updates ``lanky.backends.lean.session`` directly."""
    import lanky.backends.lean.session as backend_session
    import lanky.oracles._lean_session as compat_session

    isolated: dict = {}
    monkeypatch.setattr(compat_session, "_SHARED", isolated)
    assert backend_session._SHARED is isolated
    sess = backend_session._shared_session(None)
    assert compat_session._shared_session(None) is sess


# }}}


# {{{ SymPy / CAS capability isolation


def test_migrated_core_modules_have_zero_direct_sympy_imports_or_raw_module_calls() -> None:
    """``induction.py``, ``sums.py``, ``outline.py``, and ``proofs/cases.py`` never import sympy."""
    migrated = (
        "induction.py",
        "sums.py",
        "outline.py",
        "proofs/cases.py",
    )
    for rel in migrated:
        path = SRC_ROOT / rel
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "sympy" and not alias.name.startswith("sympy."), (
                        f"{rel}:{node.lineno}: direct import {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert mod != "sympy" and not mod.startswith("sympy."), (
                    f"{rel}:{node.lineno}: direct from {mod} import ..."
                )
                if mod == "lanky.cas":
                    for alias in node.names:
                        assert alias.name != "sympy_module", (
                            f"{rel}:{node.lineno}: bypasses CAS helpers via sympy_module"
                        )


def test_cas_helpers_do_not_eagerly_import_sympy() -> None:
    """Importing CAS consumers and probing ``cas.is_available()`` keeps ``sympy`` unloaded."""
    code = (
        "import sys\n"
        "import lanky.cas, lanky.induction, lanky.sums, lanky.outline, lanky.proofs.cases\n"
        "_ = lanky.cas.is_available()\n"
        "assert 'sympy' not in sys.modules, 'sympy was eagerly imported'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_cas_is_available_and_optional_sympy_when_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``cas.is_available()`` and ``cas.optional_sympy()`` degrade cleanly when sympy is absent."""
    from lanky import cas

    monkeypatch.setitem(sys.modules, "sympy", None)
    assert cas.is_available() is False
    assert cas.optional_sympy() is None


def test_cas_capability_helpers_behavior() -> None:
    """Capability helpers in ``lanky.cas`` expose simplify/expand/factor/diff/solve_linear."""
    pytest.importorskip("sympy")
    from lanky import cas
    from lanky.terms import Var

    assert cas.is_available() is True
    assert cas.optional_sympy() is not None

    x = cas.make_symbol("x", real=True)
    y = cas.make_symbol("y", integer=True)
    f = cas.make_function("f")

    expanded = cas.expand_expr((x + 1) ** 2)
    assert expanded == x**2 + 2 * x + 1
    assert cas.factor_expr(expanded) == (x + 1) ** 2
    assert cas.simplify_expr((x**2 - 1) / (x - 1) - (x + 1)) == 0
    assert cas.cancel_expr((x**2 - 1) / (x - 1)) == x + 1
    assert cas.diff_expr(x**3 + 2 * x, x) == 3 * x**2 + 2

    collected = cas.collect_expr(x * f(y) + 2 * f(y), [f(y)], func=cas.factor_expr)
    assert collected == (x + 2) * f(y)
    assert cas.applied_undef_atoms(collected) == {f(y)}

    sols = cas.solve_linear([x + y - 5, x - y - 1], [x, y])
    assert sols == ((cas.make_integer(3), cas.make_integer(2)),)
    assert cas.solve_linear([x - x + 1], [x]) is None

    poly = cas.affine_poly(3 * x + 2 * y + 1, [x, y])
    assert poly is not None
    assert poly.coeff_monomial(x) == 3
    assert cas.affine_poly(x**2 + 1, [x]) is None

    assert cas.is_finite_expr(cas.make_rational(3, 4)) is True

    lowered = cas.lower_expr(Var("x") + 2 * Var("y"))
    assert cas.expand_expr(lowered - (cas.make_symbol("x") + 2 * cas.make_symbol("y"))) == 0


# }}}
