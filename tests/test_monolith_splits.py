"""Global <1,500 LOC ratchet, facade API identity, and cold-import guards (#306)."""

from __future__ import annotations

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
SRC_ROOT = SRC_DIR / "lanky"
MONOLITH_LOC_LIMIT = 1500


# {{{ 1. Global <1,500 LOC ratchet across src/lanky/**/*.py


def test_no_source_module_reaches_monolith_loc_threshold() -> None:
    """Ratchet: every Python module in ``src/lanky/**/*.py`` stays strictly < 1,500 LOC."""
    checked = sorted(SRC_ROOT.rglob("*.py"))
    assert len(checked) >= 70
    oversized: list[str] = []
    for path in checked:
        loc = len(path.read_text(encoding="utf-8").splitlines())
        if loc >= MONOLITH_LOC_LIMIT:
            oversized.append(f"{path.relative_to(SRC_DIR).as_posix()} ({loc} LOC)")
    assert not oversized, (
        f"Source modules at or above {MONOLITH_LOC_LIMIT} LOC (blocked by #306 ratchet):\n"
        + "\n".join(oversized)
    )


def test_split_facades_stay_thin_and_replaced_monoliths_are_removed() -> None:
    """New package facades remain thin and old single-file monoliths are removed."""
    for removed in ("egraph.py", "diagnose.py", "intervals.py"):
        assert not (SRC_ROOT / removed).exists(), f"old monolith {removed} should be removed"

    thin_limits = {
        "backends/lean/printer.py": 260,
        "egraph/__init__.py": 150,
        "diagnose/__init__.py": 150,
        "intervals/__init__.py": 220,
        "proof_ir/__init__.py": 150,
        "proofs/compile.py": 150,
    }
    for rel, limit in thin_limits.items():
        loc = len((SRC_ROOT / rel).read_text(encoding="utf-8").splitlines())
        assert loc < limit, f"{rel} should remain a thin facade ({loc} >= {limit} LOC)"


# }}}


# {{{ 2. Acyclic isolated importability for all split submodules


SPLIT_SUBMODULES: tuple[str, ...] = (
    "lanky.backends.lean.printer_core",
    "lanky.backends.lean.printer_checks",
    "lanky.backends.lean.printer_expr",
    "lanky.backends.lean.printer_statements",
    "lanky.backends.lean.printer",
    "lanky.backends.lean._oracle_obligations",
    "lanky.backends.lean.oracle",
    "lanky.backends.lean.lower_emit",
    "lanky.backends.lean.lower",
    "lanky.proof_ir.types",
    "lanky.proof_ir.serde",
    "lanky.proof_ir.lower",
    "lanky.proof_ir",
    "lanky.oracles.intervals",
    "lanky.proofs._trace_ir",
    "lanky.proofs._trace_inspect",
    "lanky.proofs._trace_finalize",
    "lanky.proofs.trace",
    "lanky.proofs._compile_ir",
    "lanky.proofs._compile_emit",
    "lanky.proofs.compile",
    "lanky.egraph.types",
    "lanky.egraph.interop",
    "lanky.egraph.engine",
    "lanky.egraph.rules",
    "lanky.egraph",
    "lanky.diagnose.core",
    "lanky.diagnose.shrink",
    "lanky.diagnose.fuzz",
    "lanky.diagnose.safety",
    "lanky.diagnose",
    "lanky.intervals.core",
    "lanky.intervals.elem",
    "lanky.intervals.rounding",
    "lanky.intervals",
    "lanky._testing_sampling",
    "lanky.testing",
)


def test_split_submodules_import_cleanly_in_isolation() -> None:
    """Every split submodule imports cleanly in a fresh interpreter with zero circular imports."""
    env = {**os.environ, "PYTHONPATH": str(SRC_DIR)}

    def _check_one(module_name: str) -> tuple[str, str | None]:
        proc = subprocess.run(
            [sys.executable, "-c", f"import {module_name}"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        return module_name, None if proc.returncode == 0 else (proc.stderr or proc.stdout)

    workers = min(8, os.cpu_count() or 4)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_check_one, SPLIT_SUBMODULES))
    failures = [f"{mod}:\n{err}" for mod, err in results if err is not None]
    assert not failures, "failed importing split submodules in isolation:\n" + "\n".join(failures)


# }}}


# {{{ 3. 100% facade API identity across all 8 decomposed monoliths


def test_lean_printer_and_oracle_facade_identity() -> None:
    """``lanky.lean`` and ``lanky.oracles.lean`` preserve every public and compat symbol."""
    import lanky.backends.lean._oracle_obligations as oracle_ob
    import lanky.backends.lean.oracle as backend_oracle
    import lanky.backends.lean.printer as backend_printer
    import lanky.backends.lean.printer_checks as printer_checks
    import lanky.backends.lean.printer_core as printer_core
    import lanky.backends.lean.printer_expr as printer_expr
    import lanky.backends.lean.printer_statements as printer_statements
    import lanky.lean as compat_lean
    import lanky.oracles.lean as compat_oracle

    assert compat_lean is backend_printer
    assert compat_oracle is backend_oracle

    for name in backend_printer.__all__:
        assert hasattr(compat_lean, name), f"lanky.lean missing {name!r}"
    assert compat_lean.dialect is printer_core.dialect
    assert compat_lean.check_applications is printer_checks.check_applications
    assert compat_lean.print_lean is printer_expr.print_lean
    assert compat_lean.LeanStatement is printer_statements.LeanStatement
    assert compat_lean.statement_of is printer_statements.statement_of
    for priv in ("_fresh", "_KEYWORDS", "_goal_intro", "_EXPONENTIAL_LEMMAS", "_OffTheCut"):
        assert hasattr(compat_lean, priv), f"lanky.lean missing private symbol {priv!r}"

    for name in backend_oracle.__all__:
        assert hasattr(compat_oracle, name), f"lanky.oracles.lean missing {name!r}"
    assert compat_oracle._how_text is oracle_ob._how_text
    assert compat_oracle._missed_text is oracle_ob._missed_text
    assert compat_oracle._condition_sources is oracle_ob._condition_sources


def test_proofs_compile_and_trace_facade_identity() -> None:
    """``lanky.proofs.compile`` and ``lanky.proofs.trace`` keep 100% symbol identity."""
    import lanky.proofs._compile_ir as compile_ir
    import lanky.proofs._trace_finalize as trace_finalize
    import lanky.proofs._trace_inspect as trace_inspect
    import lanky.proofs._trace_ir as trace_ir
    import lanky.proofs.compile as proofs_compile
    import lanky.proofs.trace as proofs_trace

    for name in proofs_compile.__all__:
        assert hasattr(proofs_compile, name), f"lanky.proofs.compile missing {name!r}"
    assert proofs_compile.Origin is compile_ir.Origin
    assert proofs_compile.Command is compile_ir.Command
    assert proofs_compile.Measure is compile_ir.Measure
    assert proofs_compile.measure is compile_ir.measure
    assert proofs_compile._upper_bound is compile_ir._upper_bound
    assert hasattr(proofs_compile, "_Scope")
    assert hasattr(proofs_compile, "compile_proof")

    for name in proofs_trace.__all__:
        assert hasattr(proofs_trace, name), f"lanky.proofs.trace missing {name!r}"
    assert proofs_trace.Proof is trace_ir.Proof
    assert proofs_trace.ProofError is trace_ir.ProofError
    assert proofs_trace.ClaimDef is trace_ir.ClaimDef
    assert proofs_trace.TracedChain is trace_ir.TracedChain
    assert proofs_trace.written_lines is trace_inspect.written_lines
    assert proofs_trace.body_arguments is trace_inspect.body_arguments
    assert proofs_trace.active is trace_inspect.active
    assert proofs_trace.running is trace_inspect.running
    assert proofs_trace._tree is trace_finalize._tree
    assert proofs_trace._earlier is trace_finalize._earlier


def test_egraph_diagnose_intervals_testing_facade_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Package facades for ``egraph``, ``diagnose``, ``intervals``, and ``testing`` match 100%."""
    import lanky._testing_sampling as sampling
    import lanky.diagnose as diagnose
    import lanky.diagnose.core as diagnose_core
    import lanky.diagnose.fuzz as diagnose_fuzz
    import lanky.diagnose.safety as diagnose_safety
    import lanky.diagnose.shrink as diagnose_shrink
    import lanky.egraph as egraph
    import lanky.egraph.engine as egraph_engine
    import lanky.egraph.interop as egraph_interop
    import lanky.egraph.rules as egraph_rules
    import lanky.egraph.types as egraph_types
    import lanky.intervals as intervals
    import lanky.intervals.core as intervals_core
    import lanky.intervals.elem as intervals_elem
    import lanky.intervals.rounding as intervals_round
    import lanky.testing as testing

    for name in egraph.__all__:
        assert hasattr(egraph, name), f"lanky.egraph missing {name!r}"
    assert egraph.Expr is egraph_types.Expr
    assert egraph.EGraph is egraph_engine.EGraph
    assert egraph.from_term is egraph_interop.from_term
    assert egraph.simplify_with_proof is egraph_rules.simplify_with_proof

    for name in diagnose.__all__:
        assert hasattr(diagnose, name), f"lanky.diagnose missing {name!r}"
    assert diagnose.ClaimDiagnosis is diagnose_core.ClaimDiagnosis
    assert diagnose.shrink_counterexample is diagnose_shrink.shrink_counterexample
    assert diagnose.diagnose_claim is diagnose_fuzz.diagnose_claim
    assert diagnose.check_arith_safety is diagnose_safety.check_arith_safety

    for name in intervals.__all__:
        assert hasattr(intervals, name), f"lanky.intervals missing {name!r}"
    assert intervals.Interval is intervals_core.Interval
    assert intervals.ComplexValue is intervals_core.ComplexValue
    assert intervals.exp_value is intervals_elem.exp_value
    assert intervals.elementary is intervals_elem.elementary
    assert callable(intervals.elementary)
    assert intervals.horner_rounding_bound is intervals_round.horner_rounding_bound

    for name in testing.__all__:
        assert hasattr(testing, name), f"lanky.testing missing {name!r}"
    assert testing.Table is sampling.Table
    assert testing.sample_value is sampling.sample_value
    assert testing.sampling_order is sampling.sampling_order
    assert testing.in_sort is sampling.in_sort

    # Patching DRAW_POINTS on lanky.testing stays live.
    monkeypatch.setattr(testing, "DRAW_POINTS", 77)
    assert testing.DRAW_POINTS == 77


# }}}


# {{{ 4. Zero eager heavy imports on split pure/backend-independent submodules


@pytest.mark.parametrize(
    ("stmt", "forbidden"),
    [
        (
            "import lanky.egraph.types, lanky.egraph.interop, lanky.egraph.engine, "
            "lanky.egraph.rules, lanky.egraph",
            (
                "pymbolic",
                "numpy",
                "sympy",
                "fractions",
                "numbers",
                "lean_interact",
                "lanky.terms",
                "lanky.lean",
                "lanky.backends.lean",
                "lanky.oracles",
            ),
        ),
        (
            "import lanky.proofs._compile_ir, lanky.proofs._compile_emit",
            (
                "sympy",
                "lean_interact",
                "lanky.backends.lean.oracle",
                "lanky.backends.lean.session",
                "lanky.oracles",
            ),
        ),
        (
            "import lanky.proofs._trace_ir, lanky.proofs._trace_inspect, "
            "lanky.proofs._trace_finalize, lanky.proofs.trace",
            (
                "sympy",
                "lean_interact",
                "lanky.backends.lean.oracle",
                "lanky.backends.lean.session",
                "lanky.oracles",
            ),
        ),
        (
            "import lanky.backends.lean.printer",
            (
                "sympy",
                "lean_interact",
                "lanky.backends.lean.oracle",
                "lanky.backends.lean.session",
                "lanky.backends.lean.tactics",
                "lanky.oracles",
            ),
        ),
    ],
)
def test_split_submodules_keep_zero_eager_heavy_imports(
    stmt: str, forbidden: tuple[str, ...]
) -> None:
    """Decomposed packages and helpers never eagerly pull heavy or disallowed backends."""
    env = {**os.environ, "PYTHONPATH": str(SRC_DIR)}
    code = (
        "import sys\n"
        f"{stmt}\n"
        f"forbidden = {forbidden!r}\n"
        "leaked = [\n"
        "    m for m in sys.modules\n"
        "    if any(m == f or m.startswith(f + '.') for f in forbidden)\n"
        "]\n"
        "assert not leaked, f'eagerly imported forbidden modules: {leaked}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


# }}}
