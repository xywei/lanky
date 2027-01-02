"""Module loading, source-root resolution, and claim-filter helpers for ``lanky.check``."""

from __future__ import annotations

import contextlib
import importlib.machinery
import importlib.util
import keyword
import os
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

from lanky import costs
from lanky.ledger import Fact, Ledger
from lanky.sources import SourceLoader, unchanged


@contextlib.contextmanager
def oracle_env(
    *, no_lean: bool = False, no_cas: bool = False, no_egraph: bool = False
) -> Iterator[None]:
    """Temporarily disable the Lean, CAS, and/or E-graph oracles via environment variables."""
    overrides: dict[str, str] = {}
    if no_lean:
        overrides["LANKY_LEAN_DISABLE"] = "1"
    if no_cas:
        overrides["LANKY_CAS_DISABLE"] = "1"
    if no_egraph:
        overrides["LANKY_EGRAPH_DISABLE"] = "1"
    if not overrides:
        yield
        return
    previous = {key: os.environ.get(key) for key in overrides}
    os.environ.update(overrides)
    try:
        yield
    finally:
        for key, old in previous.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old


def _matches_filter(fact: Fact, pattern: str) -> bool:
    """Whether ``fact`` matches a ``-k`` / ``--fact`` substring filter."""
    provenance = fact.provenance if isinstance(fact.provenance, dict) else {}
    fields = (
        fact.owner or "",
        fact.id or "",
        fact.statement or "",
        f"faithful:{fact.owner}" if fact.is_reading and fact.owner else "",
        str(provenance.get("label", "")),
    )
    return any(pattern in field for field in fields)


class NoSuchClaim(LookupError):
    """``--only PREFIX`` names no claim of a file."""

    def __init__(self, file: Any, prefix: str, names: Sequence[str]) -> None:
        #: The names the file does have, in its order.
        self.names = list(names)
        known = ", ".join(self.names) or "no claims at all"
        super().__init__(f"{file} has no claim whose name starts with {prefix!r}; it has {known}")


def _named(owner: str, prefix: str) -> bool:
    """Whether ``owner``, or a part of it after a dot, starts with ``prefix``."""
    parts = owner.split(".")
    return any(".".join(parts[at:]).startswith(prefix) for at in range(len(parts)))


def _only(
    groups: list[tuple[Any, list[Fact]]], prefix: str, file: Any
) -> tuple[list[tuple[Any, list[Fact]]], list[str]]:
    """The facts of the claims ``prefix`` names and of what those use, and the names left out.

    What a claim uses is what its written proof cites and the facts its own rest on, so
    the answer for it is the one the whole file would give.
    """
    from lanky.proofs import trace_proof, written_lines

    owners = list(dict.fromkeys(f.owner or f.id for _, facts in groups for f in facts))
    wanted = {owner for owner in owners if _named(owner, prefix)}
    if not prefix or not wanted:
        raise NoSuchClaim(file, prefix, [owner.rsplit("<locals>.", 1)[-1] for owner in owners])
    of_fact = {f.id: f.owner or f.id for _, facts in groups for f in facts}
    objects = {
        fact.owner or fact.id: obj for obj, facts in groups for fact in facts if obj is not None
    }
    pending = list(wanted)
    while pending:
        owner = pending.pop()
        used = [
            entry
            for _, facts in groups
            for fact in facts
            if (fact.owner or fact.id) == owner
            for entry in fact.rests_on
        ]
        fn = getattr(objects.get(owner), "fn", None)
        if fn is not None and written_lines(fn) is not None:
            try:
                cited = trace_proof(objects[owner]).cited
            except Exception:  # noqa: BLE001 - the check says why the proof cannot be read
                cited = ()
            used += [getattr(claim, "fact_id", None) for claim in cited]
        for entry in used:
            other = of_fact.get(entry)
            if other is not None and other not in wanted:
                wanted.add(other)
                pending.append(other)
    kept = [
        (obj, [fact for fact in facts if (fact.owner or fact.id) in wanted])
        for obj, facts in groups
    ]
    return kept, [owner for owner in owners if owner not in wanted]


def _record_only(
    groups: list[tuple[Any, list[Fact]]],
    prefix: str,
    file: Any,
    ledger: Ledger,
    record: Callable[[Fact], None],
    fact_filter: str | None,
) -> None:
    """Record the claims ``prefix`` names and what they use, and name the rest in ``ledger``.

    A checker may say only in its answer what the answer rests on, as the rules of a
    rewrite do, so the facts an answer names are added after it.
    """
    kept, left_out = _only(groups, prefix, file)
    for _obj, facts in kept:
        for fact in _filter_facts(facts, fact_filter):
            record(fact)
    while True:
        needed = {entry for fact in ledger for entry in fact.rests_on if entry not in ledger}
        owners = {
            fact.owner or fact.id for _, facts in groups for fact in facts if fact.id in needed
        } & set(left_out)
        if not owners:
            break
        left_out = [owner for owner in left_out if owner not in owners]
        for _obj, facts in groups:
            for fact in facts:
                if (fact.owner or fact.id) in owners:
                    record(fact)
    ledger.left_out = left_out


def _stated(theory: Any, obj: Any) -> list[Fact]:
    """The facts ``theory`` reads in ``obj``, with the seconds that took."""
    started = time.perf_counter()
    facts = list(theory.facts(obj))
    costs.read(facts, time.perf_counter() - started)
    return facts


def _filter_facts(facts: list[Fact], pattern: str | None) -> list[Fact]:
    """Keep facts matching ``pattern``, along with their paired ``faithful`` reading facts."""
    if not pattern:
        return facts
    matched_ids: set[str] = set()
    reading_ids: set[str] = set()
    for fact in facts:
        if _matches_filter(fact, pattern):
            matched_ids.add(fact.id)
            reading = fact.provenance.get("faithful") if isinstance(fact.provenance, dict) else None
            if isinstance(reading, str):
                reading_ids.add(reading)
    return [
        fact
        for fact in facts
        if fact.id in matched_ids or (fact.is_reading and fact.id in reading_ids)
    ]


class _PackageSpec(importlib.machinery.ModuleSpec):
    """A module spec whose parent package is given rather than read off its name."""

    def __init__(self, spec: importlib.machinery.ModuleSpec, package: str) -> None:
        super().__init__(
            spec.name, spec.loader, origin=spec.origin, loader_state=spec.loader_state
        )
        self.submodule_search_locations = spec.submodule_search_locations
        self.has_location = spec.has_location
        self._package = package

    @property
    def parent(self) -> str:
        """The package the checked file sits in."""
        return self._package


def _package_of(path: Path) -> tuple[str, Path] | None:
    """The package a file sits in, and the directory that package is found from."""
    parts: list[str] = []
    directory = path.parent
    while (
        directory.name.isidentifier()
        and not keyword.iskeyword(directory.name)
        and (directory / "__init__.py").is_file()
    ):
        parts.append(directory.name)
        directory = directory.parent
    if not parts:
        return None
    return ".".join(reversed(parts)), directory


def source_roots(path: str | Path) -> tuple[Path, ...]:
    """The directories a check of the file puts on ``sys.path``, resolved."""
    path = Path(path).resolve()
    roots = [path.parent]
    package = _package_of(path)
    if package is not None:
        roots.append(package[1])
    return tuple(dict.fromkeys(roots))


def module_name(path: str | Path) -> str | None:
    """The module name a file's path gives it under its source root, which fact ids use."""
    try:
        path = Path(path).resolve()
        if not path.is_file():
            return None
    except (OSError, RuntimeError, ValueError):
        # RuntimeError is how Python 3.12 reports a symbolic link loop
        return None
    package = _package_of(path)
    if package is None:
        return path.stem
    name = package[0]
    return name if path.stem == "__init__" else f"{name}.{path.stem}"


def _refuse_a_package_imported_elsewhere(path: Path, package: str, root: Path) -> None:
    """Raise ``ImportError`` if this process holds another package of the same name."""
    parts = package.split(".")
    for depth in range(1, len(parts) + 1):
        name = ".".join(parts[:depth])
        cached = sys.modules.get(name)
        if cached is None:
            continue
        expected = root.joinpath(*parts[:depth]).resolve()
        locations = [Path(entry).resolve() for entry in getattr(cached, "__path__", None) or ()]
        if expected not in locations:
            where = locations[0] if locations else getattr(cached, "__file__", None)
            raise ImportError(
                f"{path} sits in the package {package!r}, but {name!r} is already "
                f"imported from {where or 'somewhere else'} in this process, so a "
                "relative import in the file would resolve there; check it in a "
                "process of its own"
            )


def import_path(path: str | Path) -> Any:
    """Import a file as a module, from its text as it is now, and not as ``__main__``."""
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(str(path))
    name = f"lanky_checked_{path.stem}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {path}")
    if type(spec.loader) is importlib.machinery.SourceFileLoader:
        spec.loader = SourceLoader(name, str(path))
    package = _package_of(path)
    if package is not None:
        _refuse_a_package_imported_elsewhere(path, *package)
        spec = _PackageSpec(spec, package[0])
    module = importlib.util.module_from_spec(spec)
    directories = [str(root) for root in source_roots(path)]
    added = [entry for entry in directories if entry not in sys.path]
    for entry in reversed(added):
        sys.path.insert(0, entry)
    previous = sys.modules.get(name)
    sys.modules[name] = module
    try:
        with unchanged(path):
            spec.loader.exec_module(module)
    finally:
        for entry in added:
            sys.path.remove(entry)
        # The entry exists so that machinery that looks a class up by its
        # module (dataclasses, pickle) works while the file is executing. It is
        # dropped again afterwards: two files with the same basename would
        # otherwise share one entry, and a long-lived process would keep every
        # file it ever checked alive. The module object returned here, and the
        # globals its functions close over, stay valid either way.
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous
    return module


