"""Tests for modular IR/faithful decomposition (#306) and lazy lanky.libraries namespace (#312)."""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

SRC_ROOT = Path(__file__).resolve().parents[1] / "src" / "lanky"
MONOLITH_LOC_LIMIT = 1000


# {{{ modularity & line-count guards


def test_ir_and_faithful_submodules_stay_below_monolith_threshold() -> None:
    """Every file in ``ir/``, ``faithful/``, ``libraries/``, and ``terms.py`` is < 1,000 LOC."""
    ir_files = sorted((SRC_ROOT / "ir").glob("*.py"))
    faithful_files = sorted((SRC_ROOT / "faithful").glob("*.py"))
    libraries_files = sorted((SRC_ROOT / "libraries").glob("*.py"))

    assert {p.name for p in ir_files} >= {
        "__init__.py",
        "errors.py",
        "eval.py",
        "nodes.py",
        "ops.py",
        "pretty.py",
        "scope.py",
        "trace.py",
    }
    assert {p.name for p in faithful_files} >= {
        "__init__.py",
        "compare.py",
        "draw.py",
        "runner.py",
        "snapshot.py",
    }
    assert {p.name for p in libraries_files} == {"__init__.py"}
    assert not (SRC_ROOT / "faithful.py").exists(), "old faithful.py monolith should be replaced"

    checked = [*ir_files, *faithful_files, *libraries_files, SRC_ROOT / "terms.py"]
    oversized: list[str] = []
    for path in checked:
        loc = len(path.read_text(encoding="utf-8").splitlines())
        if loc >= MONOLITH_LOC_LIMIT:
            oversized.append(f"{path.relative_to(SRC_ROOT.parent)} ({loc} LOC)")
    assert not oversized, f"Files exceeding {MONOLITH_LOC_LIMIT} LOC: {oversized}"

    terms_loc = len((SRC_ROOT / "terms.py").read_text(encoding="utf-8").splitlines())
    faithful_init_loc = len(
        (SRC_ROOT / "faithful" / "__init__.py").read_text(encoding="utf-8").splitlines()
    )
    assert terms_loc < 400, f"terms.py should remain a thin facade ({terms_loc} LOC)"
    assert faithful_init_loc < 350, (
        f"faithful/__init__.py should remain a thin facade ({faithful_init_loc} LOC)"
    )


_ISOLATED_SUBMODULES: tuple[str, ...] = (
    "lanky.ir",
    "lanky.ir._base",
    "lanky.ir._eval_compile",
    "lanky.ir.errors",
    "lanky.ir.ops",
    "lanky.ir.nodes",
    "lanky.ir.pretty",
    "lanky.ir.trace",
    "lanky.ir.scope",
    "lanky.ir.eval",
    "lanky.terms",
    "lanky.faithful",
    "lanky.faithful._runner_ops",
    "lanky.faithful.runner",
    "lanky.faithful.snapshot",
    "lanky.faithful.draw",
    "lanky.faithful.compare",
    "lanky.libraries",
)


def test_submodules_import_cleanly_in_isolation() -> None:
    """Every split submodule imports cleanly in a fresh interpreter with zero circular imports."""

    def _check_one(module_name: str) -> tuple[str, str | None]:
        proc = subprocess.run(
            [sys.executable, "-c", f"import {module_name}"],
            capture_output=True,
            text=True,
            check=False,
        )
        return module_name, None if proc.returncode == 0 else (proc.stderr or proc.stdout)

    workers = min(8, os.cpu_count() or 4)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_check_one, _ISOLATED_SUBMODULES))
    failures = [f"{mod}:\n{err}" for mod, err in results if err is not None]
    assert not failures, "failed importing submodules in isolation:\n" + "\n".join(failures)


# }}}


# {{{ 100% symbol compatibility for lanky.terms and lanky.faithful


def test_terms_facade_preserves_all_public_and_private_symbols() -> None:
    """``lanky.terms`` re-exports every public and internal symbol from ``lanky.ir``."""
    import lanky.ir as ir
    import lanky.terms as terms

    expected_public = {
        "Abs",
        "Add",
        "BUILTIN_OVERRIDES",
        "BitwiseXor",
        "BuiltinName",
        "Call",
        "CodeReads",
        "Comparison",
        "Dim",
        "ELEMENTARY_FUNCTIONS",
        "EVALUATED_BUILTINS",
        "Elementary",
        "Exists",
        "Extremum",
        "FloorDiv",
        "Forall",
        "HasSum",
        "LankyEvaluationMapper",
        "LeftShift",
        "LogicalAnd",
        "LogicalNot",
        "LogicalOr",
        "MixedDomains",
        "MixedPartial",
        "NamedNumber",
        "NumbersOnly",
        "OpaqueCall",
        "OpaqueFunction",
        "OpenPoint",
        "PlainMistake",
        "Polarity",
        "Power",
        "Product",
        "PropositionMixin",
        "Quotient",
        "ReadTooEarly",
        "Remainder",
        "RightShift",
        "Scope",
        "Subscript",
        "Sum",
        "SymbolicBoolError",
        "SymbolicMixin",
        "Undecided",
        "UndefinedValue",
        "UnknownName",
        "UnorderedComplex",
        "Var",
        "abs_",
        "as_term",
        "asked_by_if_clause",
        "asking_proof_questions",
        "binder_assignments",
        "binders",
        "closed_truth",
        "code_reads",
        "compile_eval",
        "concrete_sorts",
        "conj",
        "conjoin",
        "conjuncts",
        "count_walk_points",
        "counted_points",
        "current_trace",
        "dims",
        "disjoin",
        "elementary_value",
        "evaluate",
        "evaluate_annotations",
        "exact_reading",
        "exists",
        "exp",
        "forall",
        "free_names",
        "free_variables",
        "has_sum",
        "imag",
        "init_args",
        "is_totalized",
        "lift",
        "literal_binders",
        "log",
        "max_",
        "min_",
        "mixed_partial",
        "opaque",
        "reading_annotation",
        "real",
        "render",
        "rerunning",
        "sort_free_names",
        "sort_points",
        "sqrt",
        "structurally_equal",
        "sum_",
        "totalized",
        "truth_value",
    }
    expected_private = {
        "_ANNOTATION_CODE",
        "_CANONICAL_EXPR_TYPES",
        "_CLOSED_TRUTH",
        "_COUNTERPART",
        "_EXACT",
        "_OPEN",
        "_POINT_COUNTER",
        "_PROOF_QUESTIONS",
        "_READING",
        "_TOTALIZED",
        "_UNSET",
        "_asking_context",
        "_canonical_expr_type",
        "_compile_expr_body",
        "_compiled",
        "_reading",
        "_refuse_a_number",
        "_refuse_hashing",
        "_refuse_text",
        "_refuse_truth",
    }

    for name in expected_public:
        assert hasattr(terms, name), f"lanky.terms missing public symbol {name!r}"
        assert hasattr(ir, name), f"lanky.ir missing public symbol {name!r}"
        assert getattr(terms, name) is getattr(ir, name)

    for name in expected_private:
        assert hasattr(terms, name), f"lanky.terms missing internal symbol {name!r}"

    # Every AST node class keeps canonical ``lanky.terms`` module identity.
    node_classes = [
        obj
        for obj in vars(terms).values()
        if isinstance(obj, type) and issubclass(obj, terms.Term)
    ]
    assert len(node_classes) >= 27
    for cls in node_classes:
        assert cls.__module__ == "lanky.terms", f"{cls.__name__}.__module__ == {cls.__module__!r}"


def test_faithful_package_preserves_symbols_and_live_hooks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``lanky.faithful`` exposes every public/internal symbol and live configurable hooks."""
    import lanky.faithful as faithful
    from lanky.faithful import compare, draw, runner, snapshot

    expected_public = {
        "COPY_ELEMENTS",
        "COPY_ITEMS",
        "CORNERS",
        "DECIDED_BY",
        "DRAW_SECONDS",
        "KIND",
        "POWER_BITS",
        "SAMPLES",
        "SEED",
        "SIZE_POINTS",
        "SLOW_DRAWS",
        "SORT_POINTS",
        "STATEMENT",
        "WALK_POINTS",
        "WRITTEN",
        "WRITTEN_MAX",
        "DrawnFamily",
        "Snapshot",
        "capture",
        "faithful_fact",
    }
    expected_private = {
        "_CALLS",
        "_LANKY",
        "_LANKY_PREFIX",
        "_Outcome",
        "_Reading",
        "_Rerun",
        "_Tally",
        "_TOOL_IDS",
        "_World",
        "_cache_entries",
        "_compare",
        "_draws",
        "_package_code",
        "_run",
        "_unchanging",
        "rerun_condition",
    }

    assert set(faithful.__all__) == expected_public
    for name in expected_public | expected_private:
        assert hasattr(faithful, name), f"lanky.faithful missing symbol {name!r}"

    assert faithful._LANKY == SRC_ROOT.resolve()
    assert faithful.capture is snapshot.capture
    assert faithful.faithful_fact is compare.faithful_fact
    assert faithful.DrawnFamily is draw.DrawnFamily

    # Configurable attributes and hooks patched on ``lanky.faithful`` propagate live.
    monkeypatch.setattr(faithful, "DRAW_SECONDS", 0.125)
    monkeypatch.setattr(faithful, "COPY_ITEMS", 42)
    monkeypatch.setattr(faithful, "SAMPLES", 3)
    assert runner._faithful_attr("DRAW_SECONDS", runner.DRAW_SECONDS) == 0.125
    assert runner._faithful_attr("COPY_ITEMS", snapshot.COPY_ITEMS) == 42
    assert runner._faithful_attr("SAMPLES", runner.SAMPLES) == 3


# }}}


# {{{ lazy lanky.libraries domain-pack namespace


def test_libraries_discovery_is_lazy_and_has_zero_heavy_imports() -> None:
    """Importing ``lanky.libraries`` and listing packs loads no numpy/sympy/pymbolic/lean."""
    code = (
        "import sys, lanky.libraries as libs\n"
        "assert libs.list_libraries() == ('algebra', 'hpc', 'known', 'series_bounds')\n"
        "assert set(libs.LIBRARY_MODULES) == {'algebra', 'hpc', 'known', 'series_bounds'}\n"
        "assert set(libs.LIBRARY_DESCRIPTIONS) == {'algebra', 'hpc', 'known', 'series_bounds'}\n"
        "for forbidden in (\n"
        "    'numpy', 'sympy', 'pymbolic', 'lanky.lean', 'lanky.oracles',\n"
        "    'lanky.known', 'lanky.hpc', 'lanky.algebra', 'lanky.series_bounds',\n"
        "):\n"
        "    assert forbidden not in sys.modules, f'eagerly imported {forbidden}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


@pytest.mark.parametrize("name", ("algebra", "hpc", "known", "series_bounds"))
def test_libraries_attribute_and_get_library_match_top_level_modules(name: str) -> None:
    """``lanky.libraries.<name>`` and ``get_library(name)`` return the exact canonical module."""
    import lanky.libraries as libs

    via_attr = getattr(libs, name)
    via_getter = libs.get_library(name)
    canonical = importlib.import_module(f"lanky.{name}")

    assert via_attr is canonical
    assert via_getter is canonical
    assert name in dir(libs)


def test_libraries_unknown_name_errors() -> None:
    """Unknown domain-pack lookups raise clear ``AttributeError`` / ``KeyError``."""
    import lanky.libraries as libs

    with pytest.raises(AttributeError):
        _ = libs.nonexistent_pack  # type: ignore[attr-defined]
    with pytest.raises(KeyError, match="nonexistent_pack"):
        libs.get_library("nonexistent_pack")


# }}}
