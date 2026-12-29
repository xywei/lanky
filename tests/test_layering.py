"""AST layering guards, lazy startup, cleanup hooks, and typed oracle protocol contracts."""

from __future__ import annotations

import ast
import subprocess
import sys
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
    package = parts if path.name == "__init__.py" else parts[:-1]
    ascend = node.level - 1
    base = package[: len(package) - ascend] if ascend else package
    if node.module:
        return ".".join([*base, node.module])
    return ".".join(base)


def _forbidden_imports(path: Path) -> list[tuple[int, str]]:
    """Every ``lanky.oracles.lean`` (or split submodule) import in ``path``."""
    source = path.read_text(encoding="utf-8")
    if "oracles" not in source and "lean" not in source:
        return []
    tree = ast.parse(source, filename=str(path))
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


def _sys_modules_oracle_lookups(path: Path) -> list[tuple[int, str]]:
    """Every ``sys.modules`` lookup targeting ``lanky.oracles.*`` in ``path``."""
    source = path.read_text(encoding="utf-8")
    if "lanky.oracles" not in source:
        return []
    tree = ast.parse(source, filename=str(path))
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            is_sys_modules_call = (
                isinstance(func, ast.Attribute)
                and isinstance(func.value, ast.Attribute)
                and isinstance(func.value.value, ast.Name)
                and func.value.value.id == "sys"
                and func.value.attr == "modules"
            )
            if is_sys_modules_call:
                for arg in node.args:
                    if (
                        isinstance(arg, ast.Constant)
                        and isinstance(arg.value, str)
                        and arg.value.startswith("lanky.oracles")
                    ):
                        found.append((node.lineno, f"sys.modules.{func.attr}({arg.value!r})"))
        elif isinstance(node, ast.Subscript):
            is_sys_modules = (
                isinstance(node.value, ast.Attribute)
                and isinstance(node.value.value, ast.Name)
                and node.value.value.id == "sys"
                and node.value.attr == "modules"
            )
            if (
                is_sys_modules
                and isinstance(node.slice, ast.Constant)
                and isinstance(node.slice.value, str)
                and node.slice.value.startswith("lanky.oracles")
            ):
                found.append((node.lineno, f"sys.modules[{node.slice.value!r}]"))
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


def test_no_sys_modules_oracle_lookups_in_src() -> None:
    """AST guard: no module under ``src/lanky`` inspects ``sys.modules`` for ``lanky.oracles.*``."""
    violations: list[str] = []
    for path in sorted(SRC_ROOT.rglob("*.py")):
        rel = path.relative_to(SRC_ROOT.parent)
        for lineno, detail in _sys_modules_oracle_lookups(path):
            violations.append(f"{rel}:{lineno}: {detail}")
    assert not violations, "sys.modules oracle lookups found:\n" + "\n".join(violations)


def test_import_lanky_is_lazy_and_does_not_load_oracles() -> None:
    """Bare ``import lanky`` does not eagerly import ``lanky.oracles`` or ``lanky.oracles.lean``."""
    code = (
        "import sys, lanky\n"
        "for mod in ('lanky.oracles', 'lanky.oracles.lean', 'lanky.oracles._lean_session', "
        "'lanky.oracles.cas', 'lanky.oracles.test'):\n"
        "    assert mod not in sys.modules, f'eagerly imported {mod}'\n"
        "names = {o.name for o in lanky.registry.oracles}\n"
        "assert names >= {'lean', 'cas', 'property-test'}, names\n"
        "assert 'lanky.oracles.lean' in sys.modules\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_registry_cleanup_hooks_replace_sys_modules_shutdown() -> None:
    """``Registry.register_cleanup`` / ``run_cleanups`` deduplicates and invokes callbacks."""
    from lanky.plugins import Registry

    reg = Registry()
    calls: list[int] = []

    def cb() -> None:
        calls.append(1)

    reg.register_cleanup(cb)
    reg.register_cleanup(cb)
    reg.run_cleanups()
    assert calls == [1]


def test_lean_session_has_no_facade_reflection_and_direct_monkeypatching_works(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``_lean_session`` has no ``_facade`` reflection; direct patching works cleanly."""
    import lanky.oracles._lean_session as lean_session

    assert not hasattr(lean_session, "_facade")
    assert not hasattr(lean_session, "_sync_facade")

    isolated: dict = {}
    monkeypatch.setattr(lean_session, "_SHARED", isolated)
    session = lean_session._shared_session(None)
    assert len(isolated) == 1
    assert lean_session._shared_session(None) is session

    monkeypatch.delenv("LANKY_LEAN_VERSION", raising=False)
    monkeypatch.setattr(lean_session, "_RESOLVED", "v4.99.0")
    monkeypatch.setattr(lean_session, "_lean_on_path_version", lambda: "v4.98.0")
    monkeypatch.setattr(lean_session, "_elan_versions", lambda: [])
    assert lean_session.candidate_versions() == ["v4.99.0", "v4.98.0", None]

    killed: list[bool] = []
    server = SimpleNamespace(
        held=10.0,
        is_alive=lambda: True,
        kill=lambda: killed.append(True),
    )
    monkeypatch.setattr(lean_session, "_held_memory", lambda srv: srv.held)
    monkeypatch.setenv("LANKY_LEAN_SESSION_MEMORY", "5")
    s = lean_session.LeanSession()
    s.server = server
    s._recycle()
    assert not killed
    server.held = 20.0
    s._recycle()
    assert killed == [True]
    assert s.restarts == 1

    monkeypatch.setattr(lean_session, "_children", lambda pid: [pid + 1] if pid == 100 else [])
    assert lean_session._process_tree(100) == [100, 101]

    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(
        lean_session,
        "_import_failure",
        lambda directory, lake="lake": calls.append((directory, lake)) or "boom",
    )
    ms = lean_session.LeanSession(mathlib="/tmp/fake-mathlib")
    ms.server = SimpleNamespace(config=SimpleNamespace(lake_path="/usr/bin/lake"))
    assert ms._import_failure() == "boom"
    assert calls == [("/tmp/fake-mathlib", "/usr/bin/lake")]


def test_proofs_init_is_thin_facade_and_uses_written_proof_protocol(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``lanky.proofs`` is a thin facade and ``driver._lean_oracle`` uses ``WrittenProofOracle``."""
    from lanky.plugins import WrittenProofOracle, registry
    from lanky.proofs.driver import _lean_oracle

    init_lines = (SRC_ROOT / "proofs" / "__init__.py").read_text(encoding="utf-8").splitlines()
    assert len(init_lines) < 50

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

    assert not isinstance(NamedWithoutWritten(), WrittenProofOracle)
    assert isinstance(CapableLean(), WrittenProofOracle)
    assert isinstance(CustomCapable(), WrittenProofOracle)

    monkeypatch.setattr(registry, "oracles", [NamedWithoutWritten()])
    assert _lean_oracle() is None

    custom = CustomCapable()
    primary = CapableLean()
    monkeypatch.setattr(registry, "oracles", [custom, primary])
    assert _lean_oracle() is primary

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
