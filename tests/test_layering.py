"""AST layering guard and modularization contracts for Core -> lanky.oracles.lean."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

SRC_ROOT = Path(__file__).resolve().parents[1] / "src" / "lanky"
FORBIDDEN_MODULES = frozenset(
    {
        "lanky.oracles.lean",
        "lanky.oracles._lean_session",
        "lanky.oracles._lean_cache",
    }
)
FORBIDDEN_ORACLE_NAMES = frozenset({"lean", "_lean_session", "_lean_cache"})


def _module_parts_for(path: Path) -> list[str]:
    """Dotted module components for ``path`` under ``src/``."""
    rel = path.relative_to(SRC_ROOT.parent).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return parts


def _resolve_import_from(path: Path, node: ast.ImportFrom) -> str:
    """Resolve an ``ast.ImportFrom`` (absolute or relative) to a dotted module name."""
    if node.level == 0:
        return node.module or ""
    parts = _module_parts_for(path)
    # In a package's __init__.py, level=1 stays in the package; in a regular
    # module, level=1 strips the module leaf to reach its enclosing package.
    package = parts if path.name == "__init__.py" else parts[:-1]
    ascend = node.level - 1
    base = package[: len(package) - ascend] if ascend else package
    if node.module:
        return ".".join([*base, node.module])
    return ".".join(base)


def _forbidden_imports(path: Path) -> list[tuple[int, str]]:
    """Every ``lanky.oracles.lean`` (or split submodule) import in ``path``."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                if name in FORBIDDEN_MODULES or any(
                    name.startswith(f"{mod}.") for mod in FORBIDDEN_MODULES
                ):
                    found.append((node.lineno, f"import {name}"))
        elif isinstance(node, ast.ImportFrom):
            target = _resolve_import_from(path, node)
            if target in FORBIDDEN_MODULES or any(
                target.startswith(f"{mod}.") for mod in FORBIDDEN_MODULES
            ):
                names = ", ".join(alias.name for alias in node.names)
                found.append((node.lineno, f"from {target} import {names}"))
            elif target == "lanky.oracles":
                for alias in node.names:
                    if alias.name in FORBIDDEN_ORACLE_NAMES:
                        found.append((node.lineno, f"from {target} import {alias.name}"))
    return found


def test_core_modules_never_import_oracles_lean() -> None:
    """AST guard: no core module under ``src/lanky`` imports ``lanky.oracles.lean``."""
    oracles_dir = SRC_ROOT / "oracles"
    violations: list[str] = []
    checked = 0
    for path in sorted(SRC_ROOT.rglob("*.py")):
        if oracles_dir in path.parents:
            continue
        checked += 1
        rel = path.relative_to(SRC_ROOT.parent)
        for lineno, detail in _forbidden_imports(path):
            violations.append(f"{rel}:{lineno}: {detail}")
    assert checked > 0
    assert not violations, "Core -> oracles.lean reverse imports found:\n" + "\n".join(violations)


def test_shared_helpers_live_in_lanky_lean_and_reexport_on_oracle() -> None:
    """Pure Lean/cache helpers live in ``lanky.lean`` and stay re-exported on ``oracles.lean``."""
    import lanky.lean as core_lean
    import lanky.oracles.lean as oracle_lean

    for name in (
        "_fresh",
        "_PATTERN_NAMES",
        "_goal_intro",
        "_CLOSERS",
        "_MATHLIB_CLOSERS",
        "_closers",
        "_EXPONENTIAL_LEMMAS",
        "exponential_laws",
        "sum_scripts",
        "default_proof_cache_dir",
    ):
        assert hasattr(core_lean, name), f"lanky.lean missing {name}"
        assert getattr(oracle_lean, name) is getattr(core_lean, name), (
            f"lanky.oracles.lean.{name} must re-export lanky.lean.{name}"
        )


def test_split_session_and_cache_reexports_on_oracles_lean() -> None:
    """Split session and cache modules are cleanly re-exported on ``lanky.oracles.lean``."""
    import lanky.oracles._lean_cache as lean_cache
    import lanky.oracles._lean_session as lean_session
    import lanky.oracles.lean as oracle_lean

    for name in (
        "ProofCache",
        "_DECLARED",
        "_READS_NAMES",
        "_kept_under",
        "_mathlib_key",
        "_unnamed",
        "default_proof_cache_dir",
    ):
        assert getattr(oracle_lean, name) is getattr(lean_cache, name), name

    for name in (
        "BUDGET_SPENT",
        "BUILD_LOCK",
        "DEFAULT_MATHLIB_JOBS",
        "DEFAULT_SESSION_MEMORY",
        "DEFAULT_TIMEOUT",
        "MATHLIB_IMPORT_TIMEOUT",
        "MATHLIB_PROBE",
        "QUIET_LINTERS",
        "QUIET_TIMEOUT",
        "UNAUDITED",
        "LeanSession",
        "_ASKING",
        "_ASKING_LOCK",
        "_OPENED",
        "_REAPER_PROGRAM",
        "_SHARED_LOCK",
        "_WATCHED",
        "_anonymous_kib",
        "_audit",
        "_children",
        "_elan_versions",
        "_errors",
        "_forget_group",
        "_held_memory",
        "_import_failure",
        "_jobs",
        "_lean_interact_installed",
        "_lean_on_path_version",
        "_locked",
        "_mathlib_jobs",
        "_message_record",
        "_out_of_time",
        "_pool_of",
        "_position_record",
        "_problems",
        "_process_tree",
        "_quieten",
        "_reaper",
        "_release_reaper",
        "_session_memory",
        "_setting_up",
        "_shared_session",
        "_spent",
        "_tell",
        "_version_key",
        "_watch_group",
        "candidate_versions",
        "default_cache_dir",
        "kill_servers",
    ):
        assert getattr(oracle_lean, name) is getattr(lean_session, name), name

    # ``tests/conftest.py`` replaces ``oracle_lean._SHARED`` per test via monkeypatch,
    # so assert presence and type rather than object identity inside pytest.
    assert isinstance(oracle_lean._SHARED, dict)
    assert isinstance(lean_session._SHARED, dict)


def test_monkeypatch_targets_on_oracles_lean_propagate_to_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Monkeypatching ``lanky.oracles.lean`` attributes propagates into ``_lean_session``."""
    import lanky.oracles.lean as lean_module

    # _SHARED
    isolated: dict = {}
    monkeypatch.setattr(lean_module, "_SHARED", isolated)
    session = lean_module._shared_session(None)
    assert len(isolated) == 1
    assert lean_module._shared_session(None) is session

    # _RESOLVED and _lean_on_path_version
    monkeypatch.delenv("LANKY_LEAN_VERSION", raising=False)
    monkeypatch.setattr(lean_module, "_RESOLVED", "v4.99.0")
    monkeypatch.setattr(lean_module, "_lean_on_path_version", lambda: "v4.98.0")
    monkeypatch.setattr(lean_module, "_elan_versions", lambda: [])
    assert lean_module.candidate_versions() == ["v4.99.0", "v4.98.0", None]

    # _held_memory in LeanSession._recycle
    killed: list[bool] = []
    server = SimpleNamespace(
        held=10.0,
        is_alive=lambda: True,
        kill=lambda: killed.append(True),
    )
    monkeypatch.setattr(lean_module, "_held_memory", lambda srv: srv.held)
    monkeypatch.setenv("LANKY_LEAN_SESSION_MEMORY", "5")
    s = lean_module.LeanSession()
    s.server = server
    s._recycle()  # baseline = 10.0
    assert not killed
    server.held = 20.0
    s._recycle()  # delta = 10.0 > 5.0
    assert killed == [True]
    assert s.restarts == 1

    # _children in _process_tree
    monkeypatch.setattr(lean_module, "_children", lambda pid: [pid + 1] if pid == 100 else [])
    assert lean_module._process_tree(100) == [100, 101]

    # _import_failure in LeanSession._import_failure
    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(
        lean_module,
        "_import_failure",
        lambda directory, lake="lake": calls.append((directory, lake)) or "boom",
    )
    ms = lean_module.LeanSession(mathlib="/tmp/fake-mathlib")
    ms.server = SimpleNamespace(config=SimpleNamespace(lake_path="/usr/bin/lake"))
    assert ms._import_failure() == "boom"
    assert calls == [("/tmp/fake-mathlib", "/usr/bin/lake")]


def test_proofs_lean_oracle_lookup_uses_capability_without_class_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``lanky.proofs._lean_oracle`` resolves by name/capability on ``registry.oracles``."""
    from lanky.plugins import registry
    from lanky.proofs import _lean_oracle

    class NamedWithoutWritten:
        name = "lean"

    class CapableLean:
        name = "lean"

        def written(self, source: str, fact=None):
            return None, "", False

    class CustomCapable:
        name = "custom-lean"

        def written(self, source: str, fact=None):
            return None, "", False

    # Skips an oracle named "lean" that lacks the written() capability.
    monkeypatch.setattr(registry, "oracles", [NamedWithoutWritten()])
    assert _lean_oracle() is None

    # Prefers an oracle named "lean" with written() over a custom-named one.
    custom = CustomCapable()
    primary = CapableLean()
    monkeypatch.setattr(registry, "oracles", [custom, primary])
    assert _lean_oracle() is primary

    # Falls back to a custom-named oracle with written().
    monkeypatch.setattr(registry, "oracles", [NamedWithoutWritten(), custom])
    assert _lean_oracle() is custom


def test_plugin_strategy_scripts_lazily_loads_entry_points(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``_plugin_strategy_scripts`` calls ``registry.load_entry_points()`` before reading."""
    from lanky.lean import statement_of
    from lanky.oracles.lean import _plugin_strategy_scripts
    from lanky.plugins import registry
    from lanky.prelude import Nat
    from lanky.terms import Forall, Var

    class LazyStrategy:
        name = "lazy-demo"

        def scripts(self, statement, *, refuting: bool = False):
            return ["omega"] if not refuting else []

    calls: list[bool] = []
    saved = list(registry.tactic_strategies)
    monkeypatch.setattr(registry, "tactic_strategies", [])

    def fake_load_entry_points(*, reload: bool = False) -> None:
        calls.append(True)
        if not registry.tactic_strategies:
            registry.tactic_strategies.append(LazyStrategy())

    monkeypatch.setattr(registry, "load_entry_points", fake_load_entry_points)
    try:
        n = Var("n")
        stmt = statement_of(Forall(((n, Nat),), n + 0 == n), "lazy_test", mathlib=False)
        scripts = _plugin_strategy_scripts(stmt, refuting=False)
        assert calls == [True]
        assert scripts == ["omega"]
    finally:
        registry.tactic_strategies[:] = saved
