"""``lanky check``: import a file, collect its facts, and try to establish them.

The design idea. The decorators are inert and registering, so checking a file is
importing it. Every decorated object lands in the registry in import order; each
registered theory is asked what facts that object claims; each fact is offered to
the oracles from the strongest trust class that is willing to take it down to the
weakest; whatever nobody establishes is recorded as ``ASSUMED`` rather than
dropped. The result is a ledger that reads like the source file.

A check collects the claims the file itself defines, and none from the modules
it imports: ``lanky check a.py b.py`` is how two files are checked together.
Each file gets a ledger of its own, and a claim has one id in all of them: the
id names its definition by the module name the file's path gives it
(:func:`module_name`), not by the name the check imported the file under, so a
theorem of ``helpers.py`` that ``main.py`` uses is the same id in both. Within
a file's ledger an id names one claim: two claims of one id, which a
definition that makes several claims gives them, are refused rather than one
replacing the other (see :func:`check_path`).

A check imports into the process that runs it. :func:`check_path` is the check
of one file in this process, and the modules the file imports stay imported
after it, so a second file that imports a module of the same name gets the one
already in ``sys.modules``, wherever it came from. The ``lanky check`` command
is what keeps files apart: files with different source roots (see
:func:`source_roots`) are checked in processes of their own.
"""

from __future__ import annotations

import contextlib
import importlib.machinery
import importlib.util
import inspect
import keyword
import os
import sys
import traceback
import types
from collections.abc import Iterator, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from lanky import semantics
from lanky.ledger import STATUS_STRENGTH, Fact, Ledger, Status
from lanky.plugins import (
    TRUST_STRENGTH,
    ExplainingOracle,
    ModuleFactProvider,
    ScriptOverrideOracle,
    oracle_availability,
    registry,
)
from lanky.prelude import FinType, FnType, Refined
from lanky.terms import Forall
from lanky.testing import goal_unreached_reason

__all__ = [
    "check",
    "check_path",
    "establish",
    "goal_guard_fact",
    "has_hypotheses",
    "hypotheses_fact",
    "import_path",
    "module_name",
    "oracle_env",
    "oracle_lines",
    "source_roots",
]


@contextlib.contextmanager
def oracle_env(*, no_lean: bool = False, no_cas: bool = False) -> Iterator[None]:
    """Temporarily disable the Lean and/or CAS oracles via environment variables."""
    overrides: dict[str, str] = {}
    if no_lean:
        overrides["LANKY_LEAN_DISABLE"] = "1"
    if no_cas:
        overrides["LANKY_CAS_DISABLE"] = "1"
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
    """A module spec whose parent package is given rather than read off its name.

    ``ModuleSpec.parent`` is the dotted name without its last part, and the
    name :func:`import_path` gives a checked file has no dots, so its parent
    would be empty. A relative import finds its package through
    ``__package__`` and warns when that disagrees with ``__spec__.parent``
    (``__package__`` itself is deprecated in favour of the spec), so the two
    are made to agree here rather than only ``__package__`` being set.
    """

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
    """The package a file sits in, and the directory that package is found from.

    The walk goes up through the directories that carry an ``__init__.py``
    and could be imported by name, so ``root/pkg/sub/mod.py`` gives
    ``("pkg.sub", root)``. A file whose directory is not a package gives
    ``None``.
    """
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
    """The directories a check of the file puts on ``sys.path``, resolved.

    They are the file's own directory and, for a file inside a package (see
    :func:`_package_of`), the directory that package is found from:
    ``root/pkg/sub/mod.py`` gives ``(root/pkg/sub, root)``, and ``main.py``
    in ``project`` gives ``(project,)``. :func:`import_path` puts exactly
    these on ``sys.path`` while the file executes, so they are what an
    absolute import in the file can find that a check of a file with other
    roots cannot.

    ``lanky check`` reads them to keep files apart: files with the same roots
    are checked in one process, and files with different ones each in a
    process of their own, since a module the first imported would otherwise
    answer the second's import of the same name.
    """
    path = Path(path).resolve()
    roots = [path.parent]
    package = _package_of(path)
    if package is not None:
        roots.append(package[1])
    return tuple(dict.fromkeys(roots))


def module_name(path: str | Path) -> str | None:
    """The module name a file's path gives it under its source root, which fact ids use.

    The name is the file's path relative to the last of its
    :func:`source_roots`, dotted: ``root/pkg/sub/mod.py`` is
    ``pkg.sub.mod``, a package's ``__init__.py`` is the package,
    ``pkg.sub``, and ``helpers.py`` in a directory that is not a package is
    ``helpers``. It is read off the path alone, so it is the same however
    the file was imported. The name a module is imported under is not:
    ``lanky check helpers.py`` imports the file under a name of its own (see
    :func:`import_path`), a file that does ``from helpers import lemma``
    imports it as ``helpers``, and a relative import in a package imports it
    as ``pkg.helpers``. A fact id keyed by that name would give one
    definition an id per way of reaching it, and a fact that rests on it
    would name an id its own file's ledger does not hold.

    :func:`lanky.ledger.fact_id` takes the name as its ``module``. A theorem,
    an axiom and a rewrite are keyed by it, and a plugin keys the facts of
    its own definitions the same way, from the file their code was compiled
    from (``fn.__code__.co_filename``).

    A directory without an ``__init__.py`` is not a package here, as it is
    not for :func:`source_roots`, so a file of a namespace package is named
    by its stem too: ``nspkg/helpers.py`` is ``helpers``, as a
    ``helpers.py`` beside ``nspkg`` is. Two files at the same place under
    different roots share a name that way, and a definition on the same line
    of each shares an id; ``where`` and the ``path`` in the provenance tell
    them apart.

    ``None`` for a path that names no file, such as the ``<string>`` a
    function compiled from a string records, a module read from a zip
    archive, or a symbolic link that leads back to itself. The caller then
    falls back on the function's ``__module__``, which is all there is to go
    on.
    """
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
    """Raise ``ImportError`` if this process holds another package of the same name.

    A relative import resolves through ``sys.modules`` before it looks at
    ``sys.path``, so once ``pkg`` (or ``pkg.sub``) has been imported from one
    source tree, a file of another tree's ``pkg`` would have its ``from
    .helpers import ...`` answered by the first tree's modules, and its ledger
    computed from code it does not contain. That happens when
    :func:`check_path` is called on ``a/pkg/mod.py`` and then on
    ``b/pkg/mod.py`` in one process; ``lanky check`` checks the two in
    processes of their own, since their source roots differ (see
    :func:`source_roots`). Every level of the package that is already
    imported has to be the directory the file sits under; a package imported
    from that same directory, by an earlier check of the same tree, say, is
    the one the file would get anyway.
    """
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
    """Import a file as a module, without making it ``__main__``.

    The file's directory goes on ``sys.path`` so that its imports work, and the
    module keeps a name of its own so that a ``__main__`` guard in the file does
    not fire while it is being checked. That name is registered in
    ``sys.modules`` only while the file executes and then withdrawn, so two
    files with the same basename do not share one entry; the module object
    returned here stays usable either way. Fact ids do not use that name:
    they are keyed by :func:`module_name`, which the file's path gives it,
    so a claim checked here has the id it has when another file imports it.

    A file inside a package keeps that name as well, and is given the package
    it sits in (see :func:`_package_of`), so that a relative import in it
    resolves the way it does when the package imports the file:
    ``__package__`` and ``__spec__.parent`` name the package, and the
    directory the package is found from joins ``sys.path`` while the file
    executes. The package is not imported up front. The file's first relative
    import imports it the ordinary way, and it then stays imported like any
    other package; a file with no relative import never runs its package's
    ``__init__``, as before. A package of the same name already imported
    from another directory is refused with ``ImportError`` rather than
    lent to the file (see :func:`_refuse_a_package_imported_elsewhere`).

    The directories that go on ``sys.path`` are the file's
    :func:`source_roots`, which is how ``lanky check`` decides which files
    share a process.
    """
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(str(path))
    name = f"lanky_checked_{path.stem}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {path}")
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


def establish(fact: Fact, verbose: bool = False) -> Fact:
    """Offer one fact to the oracles, strongest trust class first.

    Before anything is offered, the fact is annotated with the semantics gaps
    its term is exposed to (see :mod:`lanky.semantics`): a statement that may
    divide by zero is a theorem in Lean and an exception in Python. When a fact
    with such a gap, or with hypotheses, is established by something stronger
    than a test, the test is still run afterwards as a cross-check (see
    :func:`_cross_check`); it cannot change the status, but what it finds is
    recorded rather than lost.

    Last, a fact whose hypotheses no draw satisfied is examined for vacuity
    (:func:`_examine_vacuity`): a claim that nothing is ever at stake in says
    nothing, however strongly it is established, and the ledger says so. So
    is a fact whose goal is a universal that got through to no point of its
    guarded domain at any draw (:func:`_examine_goal_guard`): a goal whose
    guard never holds says nothing either, whatever the hypotheses do. A fact
    whose goal quantifies is cross-checked for that reason too.

    The oracle that settles a fact, establishing or refuting it, leaves its
    trust class in the provenance as ``trust_class``. A status says what kind
    of evidence a fact has, and the trust class says how far its decider is to
    be trusted: ``decided`` by a decision procedure and ``decided`` by a
    heuristic are worth different things, and the table marks the second
    (see :meth:`lanky.ledger.Ledger.render`). A heuristic's answer is not
    guaranteed and a counterexample is, so a fact a heuristic established is
    sampled all the same, and a counterexample overrules it
    (:func:`_cross_check`).

    A cited claim (:attr:`~lanky.ledger.Fact.is_cited`) is only ever refuted, or
    shown vacuous (see :func:`_examine_axiom`). It is ``assumed`` on its
    citation, which is its author's word and not an oracle's, and a stronger
    status from one would make it a theorem that says it is an axiom. Its
    semantics gaps are noted all the same, since the sampling that looks for
    a counterexample to it is the reading a gap leaves without an answer.

    A claim read off annotations names the fact that says its term computes
    what the annotations compute (#91, :mod:`lanky.faithful`): its id is the
    provenance key ``faithful``. Whatever an oracle establishes about the
    claim is about its term, and is about the claim only as far as the term
    reads the annotations, so the claim rests on that fact
    (:func:`_rest_on_the_reading`) and the ledger counts the reading as the
    weakest link it may be: a proof under a reading the draws tested is
    worth ``tested``. When the reading is refuted, the claim carries why, as
    ``unfaithful``, and is offered to no oracle at all, the property tester
    included: its term says something else than what was written, so a
    proof of the term would be a proof of another statement, and a pass a
    pass of one. It stays ``assumed``, resting on the refuted reading, and
    the refutation fails the check. The reading's fact itself
    (:attr:`~lanky.ledger.Fact.is_reading`) was established when it was
    made, by running the annotations, and is returned as it is.

    An oracle that raises is passed over, as one that declines is, and the
    fact records it as ``raised``, with the oracle's name and the exception,
    which ``lanky check`` prints under the table (:func:`_with_raise`, #137):
    a crash in a strategy is not a claim the oracle was not offered. An
    oracle that is not willing to try the fact may say why, and that is
    recorded too (:func:`_not_taken`, #132): the reason Lean's printer
    declines a statement, which ``--verbose`` prints.

    A plugin may hand over a fact its own checker settled when the fact was
    made: loopty's casts are decided by isl as each schedule step is taken.
    Such a fact is offered to the oracles as any other, and an oracle that
    hands it back with the status and the decider it came with, Lean's notes
    on why it did not prove it say, has not settled it: the walk goes on, as
    it does for a fact an oracle left ``assumed``, and the fact keeps what
    its checker gave it, with the notes (:func:`_settles`).
    """
    if fact.is_reading:
        return fact
    if fact.provenance.get("unfaithful"):
        if verbose:
            print("  not offered to the oracles: its term is not what the annotations compute")
        return _rest_on_the_reading(fact)
    gaps = semantics.notes(fact.term)
    if gaps:
        fact = fact.with_status(fact.status, semantics=list(gaps))
        if verbose:
            for note in gaps:
                print(f"  semantics: {note}")
    if fact.is_cited:
        return _examine_axiom(fact, verbose=verbose)
    if fact.is_condition:
        return _examine_condition(fact, verbose=verbose)
    for oracle in registry.sorted_oracles():
        available, reason = oracle_availability(oracle)
        if not available:
            continue
        try:
            if not oracle.can_establish(fact):
                fact = _not_taken(oracle, fact)
                continue
            result = oracle.establish(fact)
        except Exception as exc:  # noqa: BLE001 - one oracle must not stop the rest
            fact = _with_raise(fact, oracle, exc, verbose=verbose)
            continue
        if result is None:
            continue
        # an oracle that raised before this one is named whatever this one returns
        result = _with_raised(result, _declines(fact.provenance.get("raised")))
        if _settles(oracle, fact, result):
            result = result.with_status(result.status, trust_class=oracle.trust_class())
            fact = _cross_check(
                result, gaps, handed=fact, verbose=verbose, settled_by=oracle
            )
            break
        fact = _keep_declines(fact, result)
    fact = _examine_goal_guard(_examine_vacuity(fact, verbose=verbose), verbose=verbose)
    return _rest_on_the_reading(fact)


def _settles(oracle: Any, handed: Fact, result: Fact) -> bool:
    """Whether ``oracle`` settled ``handed`` by answering ``result``.

    An answer that is not ``assumed`` settles a fact the oracle was handed
    ``assumed``. A fact a plugin's checker settled when it made it (see
    :func:`establish`) is settled again only by an answer that changes its
    status, or is the oracle's own: Lean's proof of a cast isl decided, or
    isl's decision of it again. One that comes back as it was handed, with
    the reason an oracle did not prove it, is no answer of that oracle's,
    and its trust class would be a claim about who decided the fact that
    nobody made.
    """
    if result.status is Status.ASSUMED:
        return False
    if handed.status is Status.ASSUMED:
        return True
    return result.status is not handed.status or result.decided_by == oracle.name


def _rest_on_the_reading(fact: Fact) -> Fact:
    """``fact``, resting on its claim's ``faithful`` fact, where it is worth anything.

    A claim read off annotations names its reading's fact as ``faithful`` in
    its provenance (see :meth:`lanky.theory.Theorem.fact`). A pass, a
    decision and a proof are of the term, and of the claim only as far as
    the term computes what the annotations compute, which the reading's fact
    establishes by draws at best. So a fact ``tested`` or stronger rests on
    it, and the ledger shows the weakest link (see
    :meth:`lanky.ledger.Ledger.support`): ``proved``, worth ``tested``, or
    ``proved under faithful:claim`` where the reading could not be checked.
    So does a claim whose reading is refuted, which no oracle was asked
    about. A fact left ``assumed`` or ``refuted`` by an oracle is worth no
    less for it, so it does not name it.
    """
    reading = fact.provenance.get("faithful")
    if not isinstance(reading, str) or reading in fact.rests_on:
        return fact
    established = STATUS_STRENGTH.get(fact.status, 0) > STATUS_STRENGTH[Status.ASSUMED]
    if not established and not fact.provenance.get("unfaithful"):
        return fact
    return replace(fact, rests_on=(*fact.rests_on, reading))


def _declines(value: Any) -> list[Any]:
    """A ``declined`` entry as a list of reasons, one per oracle; empty for none."""
    if value is None:
        return []
    return list(value) if isinstance(value, list | tuple) else [value]


def _keep_declines(handed: Fact, result: Fact) -> Fact:
    """``result``, with the reasons the oracles before it declined ``handed`` for kept.

    ``declined`` holds one reason per oracle that declined (see
    :func:`lanky.cli.decline_lines`), and an oracle records its own as any
    provenance is recorded, over what the fact carried: with two that decline,
    the second one's reason took the first one's place, and ``lanky check``
    printed only the last. The earlier reasons come first, in the order the
    oracles were asked. A result that kept the entry as it was handed, or
    added to it, is left as it is; the reasons are compared by identity, since
    a plugin's could be a lanky term.
    """
    before = _declines(handed.provenance.get("declined"))
    after = _declines(result.provenance.get("declined"))
    if not before or (
        len(after) >= len(before) and all(a is b for a, b in zip(after, before, strict=False))
    ):
        return result
    reasons = before + after
    return result.with_status(result.status, declined=reasons)


def _not_taken(oracle: Any, fact: Fact) -> Fact:
    """``fact``, with what ``oracle`` says of why it is not willing to try it (#132).

    An oracle that says no in ``can_establish`` records nothing, so a fact
    it would have been asked about read as if it had never been offered to
    it: Lean's printer declines a theorem that applies a family at ``i //
    n**2``, and the row read ``tested`` with nothing anywhere saying that
    Lean was not asked, or why. An oracle may say why through an optional
    ``not_taken(fact)``, which gives the provenance entries to record, or
    an empty mapping for nothing to say (see :class:`lanky.plugins.Oracle`).
    Lean's gives the printer's reason as ``lean_declined``, which ``lanky
    check --verbose`` prints (:func:`lanky.cli.report_unproved`); it is not
    the standard ``declined``, since the oracle was not willing to try the
    fact, which is not having looked at it and declined.
    """
    if not isinstance(oracle, ExplainingOracle):
        return fact
    marks = oracle.not_taken(fact)
    if not isinstance(marks, dict) or not marks:
        return fact
    return fact.with_status(fact.status, **marks)


def _raise_entry(oracle: Any, exc: BaseException, context: str = "") -> str:
    """What an oracle that raised says in the ledger: ``lean raised ValueError: ...``.

    ``context`` says what it was doing, when that was not trying the fact
    itself: sampling it again after a stronger oracle established it, or
    answering whether it is vacuous.
    """
    entry = f"{oracle.name} raised {type(exc).__name__}: {exc}"
    return f"{entry}, {context}" if context else entry


def _print_raise(entry: str, exc: BaseException) -> None:
    """``--verbose``'s account of an oracle that raised: the entry, and where it raised."""
    print(f"  {entry}")
    for line in "".join(traceback.format_exception(exc)).rstrip().splitlines():
        print(f"    {line}")


def _with_raise(
    fact: Fact, oracle: Any, exc: BaseException, verbose: bool = False, context: str = ""
) -> Fact:
    """``fact``, with the exception ``oracle`` raised over it recorded as ``raised`` (#137).

    One oracle that raises must not stop the rest, and the walk goes on
    without it, but it used to go on without a word except under
    ``--verbose``: a bug in a strategy of Lean's made the Lean oracle raise
    on one claim, and the row read ``tested`` with nothing in the JSON
    saying that Lean was asked at all, which is what a reader concludes.
    The oracle's name and the exception are kept, one entry per raise, in
    the order they came (:func:`_raise_entry`), and ``lanky check`` prints
    them under the table (:func:`lanky.cli.report_raised`). ``--verbose``
    prints the traceback as well, which is what a report of the bug needs.
    """
    entry = _raise_entry(oracle, exc, context)
    if verbose:
        _print_raise(entry, exc)
    return _with_raised(fact, [entry])


def _with_raised(fact: Fact, entries: list[str]) -> Fact:
    """``fact``, with the ``entries`` it does not record yet added to its ``raised``."""
    before = _declines(fact.provenance.get("raised"))
    added = [entry for entry in entries if entry not in before]
    if not added:
        return fact
    return fact.with_status(fact.status, raised=[*before, *added])


def _overruled(fact: Fact, sampled: Fact, tester: str) -> Fact:
    """The refuted fact that a counterexample to a heuristic's answer leaves.

    ``fact`` is what the heuristic established and ``sampled`` the refutation
    the oracle ``tester`` of the ``test`` class found, sampling the fact as it
    was handed to the oracles, so that nothing the heuristic added to it (its
    ``detail``, what it said the fact rests on) is kept. The refutation stands
    in place of the answer, with the tester's trust class, and says what it
    overruled, as ``overruled`` in the provenance and in the last line of the
    ``reason``, which ``lanky check`` prints under the table.
    """
    overruled = f"{fact.decided_by}, a heuristic, {fact.status.value} it"
    reason = sampled.provenance.get("reason")
    note = f"{overruled}, and this draw overrules it"
    refuted = sampled.with_status(
        Status.REFUTED,
        tester,
        trust_class="test",
        overruled=overruled,
        reason=f"{reason}\n{note}" if reason else note,
    )
    # an oracle that raised on the way here is still named (#137)
    return _with_raised(refuted, _declines(fact.provenance.get("raised")))


def _examine_axiom(fact: Fact, verbose: bool = False) -> Fact:
    """Sample an axiom for a counterexample, and keep it ``assumed`` without one.

    An axiom is taken on its citation, so no oracle is asked to establish it.
    It can still be false as written: a citation copied down with a sign
    flipped or a bound off by one states something the reference does not,
    and everything that rests on it rests on that. A counterexample is
    definite whatever the citation says, so the oracles of the ``test`` trust
    class sample it, as they sample any statement, and a refutation is kept,
    with the citation still in the provenance, so that ``lanky check`` fails
    on it. A pass is not kept, since it would make the axiom a tested theorem.
    The stronger oracles are not asked: what they establish would be thrown
    away the same way, and a prover's attempt costs what a sample does not.

    What is kept of a pass is what it says against the hypotheses. An axiom
    whose hypotheses no draw satisfied is examined for vacuity as a theorem
    is (:func:`_examine_vacuity`), since hypotheses copied down wrong are as
    likely as a goal copied down wrong: when a stronger oracle shows them
    inconsistent the axiom is ``vacuous`` and the check fails, and otherwise
    it gets the same warning. That asks the stronger oracles about the
    hypotheses alone, never about the axiom. A goal whose guard no draw got
    through is examined the same way (:func:`_examine_goal_guard`), and the
    stronger oracles are asked about that guard alone.
    """
    marks: dict[str, Any] = {}
    goal: dict[str, Any] = {}
    for oracle in registry.sorted_oracles():
        if TRUST_STRENGTH.get(oracle.trust_class(), 0) != TRUST_STRENGTH["test"]:
            continue
        available, _reason = oracle_availability(oracle)
        if not available:
            continue
        try:
            if not oracle.can_establish(fact):
                continue
            result = oracle.establish(fact)
        except Exception as exc:  # noqa: BLE001 - one oracle must not stop the rest
            fact = _with_raise(fact, oracle, exc, verbose=verbose)
            continue
        if result is None:
            continue
        if result.status is Status.REFUTED:
            if verbose:
                print(f"  {oracle.name} refutes the cited claim {fact.owner} as it is written")
            return result.with_status(result.status, trust_class=oracle.trust_class())
        # A test oracle that does not count the goal's points (a plugin's,
        # say) records nothing about the guard, and says nothing against it,
        # so a later one that does is still heard, as for the hypotheses.
        if not goal:
            goal = _goal_marks(result.provenance, fact.term)
        if not marks:
            unsatisfied = _never_satisfied(result.provenance)
            untestable = _never_drawn(result.provenance)
            if unsatisfied:
                marks = {
                    "unsatisfied": unsatisfied,
                    "unsatisfied_detail": _skipped(result.provenance),
                }
            elif untestable:
                marks = {"untestable": untestable}
    marks.update(goal)
    if marks:
        fact = fact.with_status(fact.status, **marks)
    return _examine_goal_guard(_examine_vacuity(fact, verbose=verbose), verbose=verbose)


def _examine_condition(fact: Fact, verbose: bool = False) -> Fact:
    """A ``@condition``'s row: whether its conditions can hold at all, by draws; never proved.

    A condition is assumed, not claimed, so the only question about it is
    whether it says anything: conditions nothing satisfies make every claim
    under them vacuous. Its term is ``True`` under its conditions
    (:meth:`lanky.conditions.Condition.fact`), and only the oracles of the
    ``test`` trust class are asked about it: a pass over draws the
    conditions admitted is ``tested``, the evidence that they can hold. Where
    no draw satisfied them, the stronger oracles are asked whether they are
    inconsistent (:func:`_examine_vacuity`), and a condition that can never
    hold is ``vacuous`` and fails the check. A stronger oracle's proof of
    ``True`` would say nothing, so none is asked for one.
    """
    for oracle in registry.sorted_oracles():
        if TRUST_STRENGTH.get(oracle.trust_class(), 0) != TRUST_STRENGTH["test"]:
            continue
        available, _reason = oracle_availability(oracle)
        if not available:
            continue
        try:
            if not oracle.can_establish(fact):
                continue
            result = oracle.establish(fact)
        except Exception as exc:  # noqa: BLE001 - one oracle must not stop the rest
            fact = _with_raise(fact, oracle, exc, verbose=verbose)
            continue
        if result is None:
            continue
        if result.status is Status.TESTED:
            return result.with_status(result.status, trust_class=oracle.trust_class())
        # a later test oracle may draw what this one could not; what it said is kept
        fact = result
    return _examine_vacuity(fact, verbose=verbose)


def has_hypotheses(term: Any) -> bool:
    """Whether a statement assumes something that a draw of its variables can fail.

    That is a guard, which is what a theorem's hypotheses become, or a binder
    whose domain restricts its sort: a point of ``Fin[n]`` has to be below
    ``n``, and a refined variable has to satisfy its refinement. Lean states
    all of them as hypotheses of the theorem it is asked. So does a family
    whose values are restricted in the same way: ``Fn[Fin[1], Nat & False]``
    has no member, because its one value has nowhere to go. A variable of a
    plain sort, or a family into one, assumes nothing a draw can miss.
    """
    if not isinstance(term, Forall):
        return False
    if term.guard is not None:
        return True
    return any(_restricts(domain) for _var, domain in term.binders)


def _restricts(domain: Any) -> bool:
    """Whether a binder's domain, or the values of a family it is, restrict a sort."""
    if isinstance(domain, FinType | Refined):
        return True
    if isinstance(domain, FnType):
        return _restricts(domain.codomain)
    return False


def _never_satisfied(provenance: dict) -> str | None:
    """What a property test's record says about the hypotheses, if it is that none held.

    The record is the one :class:`~lanky.oracles.test.TestOracle` leaves when
    no draw was valid. A draw the statement could not be decided at (an
    existential no draw witnessed, a division by zero, a hypothesis whose
    sampled universal held at every draw, which admits no draw for certain)
    did not find the hypotheses false, so a record with any such draw says
    nothing against them. Neither does a draw of a sort
    the tester has no sampler for, which never reached them (see
    :func:`_never_drawn`).
    """
    if provenance.get("valid") != 0 or not provenance.get("untested"):
        return None
    if provenance.get("undecided") or provenance.get("unsampleable"):
        return None
    return f"hypotheses never satisfied in {provenance.get('samples', 0)} draws"


def _never_drawn(provenance: dict) -> str | None:
    """What a property test's record says when no draw reached the hypotheses at all.

    A family over ``Nat`` has no sampler, so every draw of a statement that
    quantifies over one stops before its hypotheses are evaluated
    (:class:`~lanky.testing.Unsampleable`). That is no evidence against the
    hypotheses, so it is no ground for a warning, but it is no evidence for
    them either, and the stronger oracles are still asked whether they are
    inconsistent.
    """
    if provenance.get("valid") != 0 or provenance.get("undecided"):
        return None
    if not provenance.get("unsampleable"):
        return None
    return provenance.get("untested") or "no draw could be completed"


def _skipped(provenance: dict) -> str | None:
    """Why a draw could not be completed, when a test's record says one could not.

    An empty ``Fin`` or a refinement no value satisfies is a hypothesis that
    fails before the guard is reached, and a reader of a warning needs to know
    which one it was.
    """
    skipped = provenance.get("skipped") or ()
    return f"a draw could not be completed: {skipped[0]}" if skipped else None


def _cross_check(
    fact: Fact,
    gaps: tuple[str, ...],
    handed: Fact | None = None,
    verbose: bool = False,
    settled_by: Any = None,
) -> Fact:
    """Sample a fact a stronger oracle established, and record what sampling says.

    ``fact`` is what the stronger oracle made of ``handed``, the fact as it
    was offered to the oracles, and ``handed`` is what is sampled (``fact``
    itself when it is not given). Only for a fact that carries a semantics
    note, has hypotheses (see :func:`has_hypotheses`) or has a goal that is a
    universal, and only to record what the sampled reading says. The status a
    stronger oracle gave stands.

    Except after a heuristic. Its answer is worth more than a sample's pass
    and is still not guaranteed, while a counterexample is definite, so a
    fact a heuristic established is sampled whether or not it has hypotheses,
    a goal quantifier or a semantics gap, and a refutation from any oracle of
    the ``test`` class stands in place of the answer (:func:`_overruled`). The
    fact is sampled once, and what those draws say about its hypotheses and
    its goal is recorded as for any other fact: drawn again to be recorded, a
    sample could come out otherwise the second time, and a counterexample
    found only then would only be recorded. Nothing is done for a heuristic's
    refutation, which a sample cannot overturn.

    A settling tester that did not count coverage of a universal goal is
    followed by later testers for that count only. Its verdict, decider and
    sample counts stand; a later counterexample is recorded as a disagreement.
    An explicit positive count stops this coverage search too.

    Three things are worth recording. A counterexample is the loud one: the
    Python reading is false where a stronger oracle established the statement,
    which with one reading of arithmetic for every oracle means that one of them
    is wrong. The second is a sampled reading that could not be run at all,
    which is what a division by zero does: Lean's division is total and
    Python's raises, so there is no counterexample and no evidence either, and a
    ledger that said nothing here would suggest the two readings had been
    compared. The third is that no draw satisfied the hypotheses, which is the
    evidence a vacuous claim leaves (see :func:`_examine_vacuity`); a proof from
    hypotheses nothing satisfies is valid and says nothing. A test that could
    not draw at all is recorded as ``untestable``, so that the hypotheses are
    still examined.

    A goal that is a universal whose quantifier got through to no point at any
    draw is recorded alongside whatever else is (:func:`_goal_marks`): a proof
    of a goal whose guard never holds is valid and says nothing, as a proof
    from hypotheses nothing satisfies does, and :func:`_examine_goal_guard`
    examines it.

    The two kinds of evidence are collected apart, as :func:`_examine_axiom`
    collects them (#41): what is said about the hypotheses (``unsatisfied``,
    ``untestable``, ``semantics_undecided``) comes from the first tester that
    says anything about them, and the goal's count from the first tester that
    has one, so the walk goes on through the testers of the ``test`` class
    until the goal's count is found or they run out. A tester registered ahead
    of the property tester (a plugin's sampler) that reports no valid draw and
    counts nothing about the goal used to end the walk, and the property
    tester's ``goal_reached: 0`` was never heard, so a proof of a goal whose
    guard is empty wherever the hypotheses hold read ``proved`` with a warning
    about the hypotheses, and not ``vacuous``. A counterexample still ends the
    walk at once, and is recorded alone: the draw that refutes the statement
    satisfied its hypotheses, whatever an earlier tester's draws did.
    """
    if fact.status in (Status.REFUTED, Status.ASSUMED):
        return fact
    coverage_only = fact.status is Status.TESTED
    if coverage_only and (
        settled_by is None
        or _goal_quantifier(fact.term) is None
        or _goal_marks(fact.provenance, fact.term)
    ):
        return fact
    heuristic = fact.is_heuristic
    if (
        not heuristic
        and not gaps
        and not has_hypotheses(fact.term)
        and _goal_quantifier(fact.term) is None
    ):
        return fact
    sampled = fact if handed is None else handed
    hypotheses: dict[str, Any] | None = None
    goal: dict[str, Any] = {}
    # A settling tester has already sampled once. Only later testers supply
    # missing coverage; their results do not replace its verdict or draw counts.
    after_settler = not coverage_only
    for oracle in registry.sorted_oracles():
        if not after_settler:
            after_settler = oracle is settled_by
            continue
        if TRUST_STRENGTH.get(oracle.trust_class(), 0) != TRUST_STRENGTH["test"]:
            continue
        available, _reason = oracle_availability(oracle)
        if not available:
            continue
        try:
            if not oracle.can_establish(sampled):
                continue
            result = oracle.establish(sampled)
        except Exception as exc:  # noqa: BLE001 - a cross-check must not fail a check
            fact = _with_raise(
                fact, oracle, exc, verbose=verbose, context="while it sampled the claim again"
            )
            continue
        if result is None:
            continue
        if result.status is Status.REFUTED:
            if heuristic:
                if verbose:
                    answer = f"{fact.decided_by}, a heuristic, {fact.status.value}"
                    print(f"  {oracle.name} refutes what {answer}")
                return _overruled(fact, result, oracle.name)
            return _record_refutation(fact, result, oracle.name, verbose=verbose)
        if hypotheses is None and not coverage_only:
            hypotheses = _hypotheses_marks(result, oracle.name, gaps, verbose=verbose)
        if not goal:
            goal = _goal_marks(result.provenance, fact.term)
            if goal:
                goal["goal_counted_by"] = oracle.name
            if verbose and goal.get("goal_unreached"):
                print(f"  {oracle.name}: {goal['goal_unreached']}")
        # After a heuristic every tester is asked for a counterexample;
        # otherwise the walk ends once the goal's count is heard.
        if goal and not heuristic:
            break
    marks = {**(hypotheses or {}), **goal}
    return fact.with_status(fact.status, **marks) if marks else fact


def _record_refutation(fact: Fact, result: Fact, tester: str, verbose: bool = False) -> Fact:
    """``fact`` with the counterexample a tester found to its sampled reading recorded.

    ``result`` is what the oracle ``tester`` made of the fact, whose status a
    stronger oracle gave and which stands (see :func:`_cross_check`).
    """
    counterexample = result.provenance.get("counterexample")
    if verbose:
        print(
            f"  {tester} refutes the sampled reading of a "
            f"{fact.status.value} fact: {counterexample}"
        )
    return fact.with_status(
        fact.status,
        semantics_disagreement=f"{tester} refutes this statement under lanky's Python reading",
        semantics_counterexample=counterexample,
    )


def _hypotheses_marks(
    result: Fact, tester: str, gaps: tuple[str, ...], verbose: bool = False
) -> dict[str, Any] | None:
    """What one sample says against a fact's hypotheses, or ``None`` when it says nothing.

    ``result`` is what the oracle ``tester`` made of the fact (see
    :func:`_cross_check`): that no draw satisfied the hypotheses
    (``unsatisfied``), that no draw could be completed (``untestable``), or,
    for a fact with a semantics gap, that the sampled reading could not be
    run (``semantics_undecided``).
    """
    unsatisfied = _never_satisfied(result.provenance)
    if unsatisfied:
        if verbose:
            print(f"  {tester}: {unsatisfied}")
        return {"unsatisfied": unsatisfied, "unsatisfied_detail": _skipped(result.provenance)}
    untestable = _never_drawn(result.provenance)
    if untestable:
        if verbose:
            print(f"  {tester}: {untestable}")
        return {"untestable": untestable}
    undecided = result.provenance.get("untested")
    if gaps and undecided and result.provenance.get("undecided"):
        if verbose:
            print(f"  {tester} could not run the sampled reading: {undecided}")
        return {"semantics_undecided": undecided}
    return None


def _examine_vacuity(fact: Fact, verbose: bool = False) -> Fact:
    """Ask whether a fact whose hypotheses no draw satisfied is vacuous.

    The property tester's word is evidence and not proof: hypotheses that hold
    somewhere the sampler rarely looks (``n == 1000`` over naturals drawn up to
    five) leave the same record as hypotheses that hold nowhere. So the
    stronger oracles are asked the definite question, whether the hypotheses
    alone prove ``False`` (:func:`_inconsistency`). When one of them says yes,
    the fact is marked ``vacuous`` in its provenance, the ledger shows it, and
    ``lanky check`` exits 1: the claim is true and says nothing, and the usual
    cause is a mistake in the hypotheses. When none can, the fact keeps
    ``unsatisfied`` in its provenance and ``lanky check`` prints a warning.

    A test that could not draw at all, because a sort has no sampler, is no
    evidence either way (:func:`_never_drawn`): the question is asked all the
    same, and when no oracle answers it nothing is printed, because nothing
    suggests the claim is vacuous.

    This runs whoever established the fact, so a statement whose goal no
    oracle can take but whose hypotheses Lean can refute is caught too.
    """
    if fact.status is Status.REFUTED or not has_hypotheses(fact.term):
        return fact
    unsatisfied = fact.provenance.get("unsatisfied") or _never_satisfied(fact.provenance)
    untestable = fact.provenance.get("untestable") or _never_drawn(fact.provenance)
    if not unsatisfied and not untestable:
        return fact
    if unsatisfied and "unsatisfied" not in fact.provenance:
        fact = fact.with_status(
            fact.status,
            unsatisfied=unsatisfied,
            unsatisfied_detail=_skipped(fact.provenance),
        )
    raised: list[str] = []
    found = _inconsistency(fact, verbose=verbose, raised=raised)
    fact = _with_raised(fact, raised)
    if found is None:
        return fact
    name, result = found
    if verbose:
        print(f"  {name} shows the hypotheses of {fact.owner} inconsistent")
    marks = {} if unsatisfied else {"untestable": untestable}
    return fact.with_status(
        fact.status,
        vacuous=f"the hypotheses are inconsistent: {result.status.value} by {name}",
        vacuous_by=name,
        vacuous_evidence=_evidence(result),
        **marks,
    )


def _evidence(result: Fact) -> dict:
    """What a stronger oracle recorded in showing a fact vacuous, less where it is."""
    return {
        key: value for key, value in result.provenance.items() if key not in ("path", "line")
    }


def _goal_quantifier(term: Any) -> Forall | None:
    """The universal a statement's goal is, or ``None`` when its goal is not one.

    A statement is a :class:`~lanky.terms.Forall` whose binders are its
    variables and whose guard is its hypotheses, and its goal is the body. When
    the body is a universal too, as the scan postconditions are, that is the
    goal's quantifier, and its guard is the one a goal can get wrong without
    the hypotheses knowing: ``if (p < q) & (p > q)`` holds nowhere, and the
    goal holds everywhere for that reason alone.

    A theorem with no parameters and no hypotheses is such a statement too,
    with no binders and no guard (:attr:`lanky.theory.Theorem.term`), so its
    goal's quantifier is the outermost one in its goal, as for any other
    theorem (#35).
    """
    if isinstance(term, Forall) and isinstance(term.body, Forall):
        return term.body
    return None


def _goal_marks(provenance: dict, term: Any) -> dict[str, Any]:
    """The explicit count of draws reaching the goal, including positive counts.

    Missing counts mean the tester did not count, not that the guard held.
    When the count is zero and there were valid draws, ``goal_unreached`` says how many,
    which is the warning ``lanky check`` prints. With no valid draw there is
    nothing to warn about that the record does not already say, but the
    question whether the guard is empty is still worth asking (see
    :func:`_examine_goal_guard`).
    """
    reached = provenance.get("goal_reached")
    if type(reached) is not int or reached < 0:
        return {}
    valid = provenance.get("goal_valid", provenance.get("valid")) or 0
    marks: dict[str, Any] = {"goal_reached": reached, "goal_valid": valid}
    if reached:
        return marks
    goal = _goal_quantifier(term)
    if valid and goal is not None:
        marks["goal_unreached"] = goal_unreached_reason(goal, valid)
    return marks


def _examine_goal_guard(fact: Fact, verbose: bool = False) -> Fact:
    """Ask whether a fact whose goal's guard no draw got through is vacuous.

    The property tester counts, per draw the hypotheses admit, whether the
    goal's quantifier got through to a point of its guarded domain. When it
    never did, the goal held at every draw because its body was never at
    stake, which is what a flipped or off-by-one guard does. That is evidence
    and not proof, as it is for the hypotheses (:func:`_examine_vacuity`), so
    the stronger oracles are asked the definite question: whether the guard is
    empty for every assignment the hypotheses admit (:func:`goal_guard_fact`).
    When one of them says yes, the fact is marked ``vacuous``, the ledger shows
    it, and ``lanky check`` exits 1. When none can, the fact keeps
    ``goal_unreached`` in its provenance, which ``lanky check`` prints as a
    warning, when there were valid draws to count.

    A guard that is empty for some assignments and not others is normal:
    ``Fin[n]`` has no point at ``n = 0``. Only a guard that is empty wherever
    the hypotheses hold is vacuous, which is why the question is asked for
    every assignment at once.

    A fact that is refuted or already vacuous, whose goal is not a universal,
    or whose record says nothing about the goal (a tester that could not run)
    is returned as it is.
    """
    if fact.status is Status.REFUTED or fact.is_vacuous:
        return fact
    goal = _goal_quantifier(fact.term)
    if goal is None or fact.provenance.get("goal_reached") != 0:
        return fact
    if "goal_unreached" not in fact.provenance:
        unreached = _goal_marks(fact.provenance, fact.term).get("goal_unreached")
        if unreached:
            fact = fact.with_status(fact.status, goal_unreached=unreached)
    raised: list[str] = []
    found = _stronger_than_a_heuristic(goal_guard_fact(fact), verbose=verbose, raised=raised)
    fact = _with_raised(fact, raised)
    if found is None:
        return fact
    name, result = found
    if verbose:
        print(f"  {name} shows the goal's guard of {fact.owner} empty")
    part = "guard" if goal.guard is not None else "domain"
    return fact.with_status(
        fact.status,
        vacuous=(
            f"the goal's {part} is empty wherever the hypotheses hold: "
            f"{result.status.value} by {name}"
        ),
        vacuous_by=name,
        vacuous_evidence=_evidence(result),
    )


def hypotheses_fact(fact: Fact) -> Fact:
    """The claim that a fact's hypotheses are inconsistent, as a fact of its own.

    Its term keeps the binders and the guard and replaces the goal by
    ``False``, so an oracle that establishes it has shown that nothing
    satisfies the hypotheses. It has an id and a kind of its own, so no
    tactic pinned to the original fact and no plugin that recognizes the
    original kind takes it for the original.

    Raises:
        ValueError: If the fact's term is not a quantified statement, which is
            the only kind that has hypotheses.
    """
    term = fact.term
    if not isinstance(term, Forall):
        raise ValueError(f"{fact.id} has no hypotheses: its term is not a quantified statement")
    return Fact(
        id=f"{fact.id}:hypotheses",
        kind="hypotheses",
        statement=f"the hypotheses of {fact.owner or fact.id} are inconsistent",
        term=Forall(term.binders, False, term.guard),
        provenance={
            key: fact.provenance[key] for key in ("path", "line") if key in fact.provenance
        },
        where=fact.where,
        owner=fact.owner,
    )


def goal_guard_fact(fact: Fact) -> Fact:
    """The claim that a fact's goal quantifies over nothing, as a fact of its own.

    The goal is a universal (see :func:`_goal_quantifier`), and the claim is
    that its guard is empty for every assignment the hypotheses admit:
    ``∀ outer, hypotheses → ∀ inner ∈ domain, guard → False``. Its term keeps
    the fact's binders and guard, and the goal's binders and guard, and
    replaces the goal's body by ``False``, so an oracle that establishes it
    has shown that the goal's body is never at stake. A guard that is empty
    only for some outer assignments (``Fin[n]`` at ``n = 0``) does not make
    the claim true, so it is never flagged. Like :func:`hypotheses_fact`, it
    has an id and a kind of its own.

    Raises:
        ValueError: If the fact's goal is not a universal.
    """
    goal = _goal_quantifier(fact.term)
    if goal is None:
        raise ValueError(f"{fact.id} has no goal quantifier: its goal is not a universal")
    term = fact.term
    return Fact(
        id=f"{fact.id}:goal-guard",
        kind="goal-guard",
        statement=(
            f"the guard of the goal of {fact.owner or fact.id} is empty wherever "
            "its hypotheses hold"
        ),
        term=Forall(term.binders, Forall(goal.binders, False, goal.guard), term.guard),
        provenance={
            key: fact.provenance[key] for key in ("path", "line") if key in fact.provenance
        },
        where=fact.where,
        owner=fact.owner,
    )


def _inconsistency(
    fact: Fact, verbose: bool = False, raised: list[str] | None = None
) -> tuple[str, Fact] | None:
    """The first decision procedure or kernel that proves the hypotheses inconsistent.

    Returns the oracle's name and the fact it established (see
    :func:`hypotheses_fact`), or ``None`` when no such oracle establishes it.
    A test cannot: no draw satisfying the hypotheses is exactly what is in
    question. Neither can a heuristic. Its answer is not guaranteed, and what
    keeps a wrong one out of the ledger elsewhere is a counterexample overruling
    it (:func:`_cross_check`), which a question no draw satisfies cannot have; so
    a vacuous fact, which fails the check, needs an answer that is. For consistent
    hypotheses every attempt fails, so what Lean is asked is its short ladder,
    which for a goal of ``False`` is the five cheap tactics.
    """
    return _stronger_than_a_heuristic(hypotheses_fact(fact), verbose=verbose, raised=raised)


def _stronger_than_a_heuristic(
    question: Fact, verbose: bool = False, raised: list[str] | None = None
) -> tuple[str, Fact] | None:
    """The first decision procedure or kernel that establishes ``question``.

    Returns the oracle's name and the fact it established, or ``None``. This
    is how a claim of vacuity is settled (:func:`hypotheses_fact`,
    :func:`goal_guard_fact`): a test is what raised the question, and cannot
    answer it, and a heuristic's answer is not guaranteed, while a vacuous
    fact fails the check (see :func:`_inconsistency`). An oracle that raises
    over the question is added to ``raised``, saying which question it was,
    for the caller to record on the fact it is about (#137).
    """
    for oracle in registry.sorted_oracles():
        if TRUST_STRENGTH.get(oracle.trust_class(), 0) <= TRUST_STRENGTH["heuristic"]:
            continue
        available, _reason = oracle_availability(oracle)
        if not available:
            continue
        try:
            if not oracle.can_establish(question):
                continue
            result = oracle.establish(question)
        except Exception as exc:  # noqa: BLE001 - one oracle must not stop the rest
            entry = _raise_entry(oracle, exc, f"while it was asked whether {question.statement}")
            if verbose:
                _print_raise(entry, exc)
            if raised is not None:
                raised.append(entry)
            continue
        if result is None:
            continue
        if STATUS_STRENGTH.get(result.status, 0) > STATUS_STRENGTH[Status.TESTED]:
            return oracle.name, result
    return None


def oracle_lines() -> list[str]:
    """One line per registered oracle: its trust class, and what it can do.

    An oracle that is available may still have something to say (that it has
    not been exercised yet, say), and it is printed in parentheses after
    ``available`` rather than dropped.
    """
    lines = []
    for oracle in registry.sorted_oracles():
        available, reason = oracle_availability(oracle)
        if available:
            state = f"available ({reason})" if reason else "available"
        else:
            state = f"unavailable: {reason}"
        lines.append(f"{oracle.name} ({oracle.trust_class()}): {state}")
    return lines


def _owned(obj: Any, path: Path, module: Any) -> bool | None:
    """Whether ``obj`` was defined by this check's import of the file at ``path``.

    The answer comes from the function the object wraps: the object itself
    when it is a function, or what its ``__wrapped__`` chain leads to, which
    :func:`functools.update_wrapper` sets and which ``@claim`` and loopty's
    decorators both use. Two things have to agree. The function's code was
    compiled from ``path``, which is where it was defined; and its globals are
    the namespace of the module :func:`import_path` just executed, which tells
    this execution of the file apart from another one in the same process. A
    package whose ``__init__`` imports the checked file runs it a second time,
    under its real name, when the check imports the package (a relative
    import in the file does), and the claims that copy registers are the same
    claims again.

    ``None`` when the object wraps no function, so that nothing about it says
    where it was written; :func:`check_path` then asks each of its facts for
    the path it records.
    """
    try:
        function = inspect.unwrap(obj)
    except ValueError:  # a cycle of ``__wrapped__``: nothing to read
        return None
    code = getattr(function, "__code__", None)
    if code is None:
        return None
    if Path(code.co_filename).resolve() != path:
        return False
    return getattr(function, "__globals__", None) is vars(module)


def _recorded_in(fact: Fact, path: Path) -> bool:
    """Whether ``fact`` records ``path`` as its source, or records no path at all.

    A fact that records nothing is kept: its object was decorated while the
    file was imported, nothing says it was written anywhere else, and a claim
    the ledger drops is a claim nobody sees.
    """
    recorded = fact.provenance.get("path")
    return recorded is None or Path(str(recorded)).resolve() == path


#: Why ``lanky check`` does not run under ``python -O``.
OPTIMIZED = (
    "lanky check reads each assert of a written proof as a step, and python -O removes "
    "every assert; run it without -O (and without PYTHONOPTIMIZE)"
)


def refuse_optimized() -> None:
    """Refuse to check under ``python -O``, which would remove every step of every proof.

    Raises:
        RuntimeError: Under ``-O`` or ``PYTHONOPTIMIZE``.
    """
    if not __debug__ or sys.flags.optimize:
        raise RuntimeError(OPTIMIZED)


def check_path(
    path: str | Path,
    verbose: bool = False,
    *,
    fact_filter: str | None = None,
) -> Ledger:
    """Check one file and return the ledger of the claims it defines.

    A claim belongs to the file it was written in. An object decorated while
    the file is imported is checked when it was defined by the file itself
    (see :func:`_owned`), and a claim that lives in a module the file imports
    is not collected, on the first check or any other: ``lanky check main.py
    helpers.py`` checks both files, each for its own claims. Ownership is read
    off where each object was defined rather than off the order of the
    imports, so a module that was imported before the check, and runs nothing
    now, changes nothing, and checking a file twice gives the same ledger
    twice. Nothing is withdrawn from ``sys.modules`` for that: an imported
    module stays imported, as it would anywhere else.

    Only the objects this import registers are considered, and they are
    released from the registry afterwards, so checking several files in one
    process keeps their ledgers apart and does not accumulate them. An object
    registered twice is one object, and its claims are collected once.

    Two claims with one id are refused (#52). An id names a definition, and
    a definition that makes several claims, a function that decorates a
    nested definition each time it is called, gives every one of them the
    id of its one line; :meth:`Ledger.add` replaces a fact of the same id,
    so the ledger kept the last of them and dropped the others without a
    word, a refuted one included. The first claim of an id is checked and
    kept, and each later one is recorded on it, by its statement, as
    ``duplicate_claims`` in its provenance, and is not checked; ``lanky
    check`` names the definition under the table and exits 1 (see
    :meth:`lanky.ledger.Ledger.duplicated`). Each claim needs an id of its
    own: a definition of its own, or a ``__qualname__`` of its own given to
    the function before it is decorated. A plugin's facts are collected
    here too, so two kernels one factory makes are refused the same way.

    A theorem whose body is a written proof (:mod:`lanky.proofs`) has it
    checked last, once every fact of the file is established, so that
    nothing the body does when it is traced can change what a run or a draw
    of the check read: a proof Lean accepts adds its account to the claim's
    fact as ``proof``, and proves a claim no oracle did; one Lean does not
    accept is recorded there with its failures, which fail ``lanky check``.

    What it does not keep apart is their imports. The file is imported into
    the calling process, and every check that process runs shares one
    ``sys.modules``: after ``check_path("a/main.py")`` has imported
    ``a/helpers.py`` as ``helpers``, ``check_path("b/main.py")`` gets that
    module for its own ``import helpers``, and its claims are built against
    the other directory's code without a word. (A relative import is the
    exception: a package of the same name imported from another directory is
    refused, see :func:`import_path`.) This function keeps that behavior, as
    any import in a long-lived process does. The ``lanky check`` command
    checks files whose source roots differ (see :func:`source_roots`) in
    processes of their own, and a caller of this function that checks files
    from several roots needs to do the same.
    """
    import lanky.oracles  # noqa: F401 - registers the built-in oracles

    refuse_optimized()
    registry.load_entry_points()
    path = Path(path).resolve()

    with registry.collecting() as decorated:
        try:
            module = import_path(path)
        except BaseException:
            # a file that raises after a use_tactic the screen refuses leaves
            # the script behind no more than one that imports does
            _forget_oracle_scripts(_collect_refused_scripts())
            raise
    # scripts pinned on an oracle that its screen refuses, by fact id: each
    # is said in its claim's row and forgotten after this check, so that a
    # script taken out of the file is not refused again
    refused = _collect_refused_scripts()
    try:
        ledger, claimed = _check_imported(
            path, module, decorated, refused, verbose, fact_filter=fact_filter
        )
    finally:
        _forget_oracle_scripts(refused)
    _suggest_conditions(ledger, claimed)
    # last, after every run and draw of the check, so that nothing a proof's
    # body does can change what they read
    from lanky.proofs import check_written_proofs

    check_written_proofs(ledger, claimed, verbose=verbose)
    return ledger


def check(
    target: Any,
    *,
    verbose: bool = False,
    fact_filter: str | None = None,
    no_lean: bool = False,
    no_cas: bool = False,
) -> Ledger:
    """Check a claim, a sequence of claims/facts, or a file path and return its :class:`Ledger`.

    This is the programmatic entry point corresponding to ``lanky check``:

    - Pass a :class:`~pathlib.Path` or ``str`` to import and check a file
      (delegating to :func:`check_path`).
    - Pass a single :class:`~lanky.theory.Claim` (or ``@condition``,
      ``@rewrite``, or :class:`~lanky.ledger.Fact`) or a sequence of them to
      collect their facts (including paired ``faithful`` reading facts),
      establish them through the registered oracles, attach ``@condition``
      suggestions, and check any written proofs.
    """
    with oracle_env(no_lean=no_lean, no_cas=no_cas):
        if isinstance(target, str | os.PathLike):
            return check_path(target, verbose=verbose, fact_filter=fact_filter)

        import lanky.oracles  # noqa: F401 - registers the built-in oracles

        refuse_optimized()
        registry.load_entry_points()

        is_collection = isinstance(target, Sequence | set | frozenset) and not isinstance(
            target, str | bytes | bytearray
        )
        items = list(target) if is_collection else [target]

        ledger = Ledger()
        claimed: list[Any] = []
        seen_objs: set[int] = set()

        def record(fact: Fact) -> None:
            if fact.id in ledger:
                if fact.is_reading:
                    return
                ledger.add(_with_duplicate(ledger[fact.id], fact))
                return
            if verbose:
                print(f"{fact.where} {fact.owner}: {fact.statement}")
            ledger.add(establish(fact, verbose=verbose))

        for item in items:
            if isinstance(item, Fact):
                for fact in _filter_facts([item], fact_filter):
                    record(fact)
                continue
            if id(item) in seen_objs:
                continue
            seen_objs.add(id(item))
            item_facts: list[Fact] = []
            for theory in registry.theories:
                item_facts.extend(theory.facts(item))
            if not item_facts:
                raise TypeError(
                    f"lanky.check() cannot check {type(item).__name__}: expected a Claim, "
                    "Condition, Rewrite, Fact, sequence of them, or file path"
                )
            claimed.append(item)
            for fact in _filter_facts(item_facts, fact_filter):
                record(fact)

        _suggest_conditions(ledger, claimed)
        from lanky.proofs import check_written_proofs

        check_written_proofs(ledger, claimed, verbose=verbose)
        return ledger


def _collect_refused_scripts() -> dict[str, dict[str, str]]:
    """Ask registered oracles for any pinned scripts their screen refused."""
    found: dict[str, dict[str, str]] = {}
    for oracle in registry.oracles:
        if not isinstance(oracle, ScriptOverrideOracle):
            continue
        for fact_id, account in oracle.refused_scripts().items():
            found.setdefault(fact_id, account)
    return found


def _forget_oracle_scripts(fact_ids: Any) -> None:
    """Ask registered oracles to drop pinned scripts for ``fact_ids``."""
    ids = tuple(fact_ids)
    if not ids:
        return
    for oracle in registry.oracles:
        if isinstance(oracle, ScriptOverrideOracle):
            oracle.forget_scripts(ids)


def _check_imported(
    path: Path,
    module: Any,
    decorated: list[Any],
    refused: dict[str, Any],
    verbose: bool,
    *,
    fact_filter: str | None = None,
) -> tuple[Ledger, list[Any]]:
    """The ledger of what importing ``path`` decorated, and the objects it claimed (see above)."""
    ledger = Ledger()
    collected: set[int] = set()
    claimed: list[Any] = []
    def record(fact: Fact) -> None:
        if fact.id in ledger:
            if fact.is_reading:
                # the claim it reads is the one recorded as refused
                return
            if verbose:
                print(
                    f"{fact.where} {fact.owner}: {fact.statement} (not checked: "
                    f"an earlier claim has the id {fact.id})"
                )
            ledger.add(_with_duplicate(ledger[fact.id], fact))
            return
        if verbose:
            print(f"{fact.where} {fact.owner}: {fact.statement}")
        established = establish(fact, verbose=verbose)
        said = refused.get(fact.id)
        if said is not None and "tactic_refused" not in established.provenance:
            established = established.with_status(established.status, tactic_refused=said)
        ledger.add(established)

    for obj in decorated:
        if id(obj) in collected:
            continue
        collected.add(id(obj))
        owned = _owned(obj, path, module)
        if owned is False:
            continue
        claimed.append(obj)
        for theory in registry.theories:
            owned_facts = [
                fact
                for fact in theory.facts(obj)
                if not (owned is None and not _recorded_in(fact, path))
            ]
            for fact in _filter_facts(owned_facts, fact_filter):
                record(fact)
    for theory in registry.theories:
        if isinstance(theory, ModuleFactProvider):
            for fact in _filter_facts(list(theory.module_facts(module)), fact_filter):
                record(fact)
    return ledger, claimed


def _suggest_conditions(ledger: Ledger, claimed: list[Any]) -> None:
    """Name the file's conditions that exclude every draw refuting a claim of it.

    A claim that fails at draws is a red test, and the condition that makes
    it green is often one the file already names: the CFL condition, for an
    upwind step that does not grow the solution. Each refuted claim is
    tested against each ``@condition`` of the file
    (:func:`lanky.conditions.suggested_conditions`), and the lines naming
    those that exclude every failing draw, with the ``with`` line to write,
    are kept as ``suggestion``, which ``lanky check`` prints under the
    refutation. Nothing rests on them.
    """
    from lanky.conditions import Condition, suggested_conditions
    from lanky.theory import Claim

    conditions = [obj for obj in claimed if isinstance(obj, Condition)]
    if not conditions:
        return
    for obj in claimed:
        if not isinstance(obj, Claim) or obj.fact_id not in ledger:
            continue
        fact = ledger[obj.fact_id]
        if fact.status is not Status.REFUTED:
            continue
        lines = suggested_conditions(obj, conditions)
        if lines:
            ledger.add(fact.with_status(fact.status, suggestion=lines))


def _with_duplicate(kept: Fact, claim: Fact) -> Fact:
    """``kept``, with ``claim``, a later claim of its id, recorded as refused.

    See :func:`check_path`.
    """
    claims = [*kept.provenance.get("duplicate_claims", ()), claim.statement]
    return kept.with_status(kept.status, duplicate_claims=claims)


class _CallableCheckModule(types.ModuleType):
    """Module subclass so ``lanky.check(target)`` works alongside ``import lanky.check``."""

    def __call__(
        self,
        target: Any,
        *,
        verbose: bool = False,
        fact_filter: str | None = None,
        no_lean: bool = False,
        no_cas: bool = False,
    ) -> Ledger:
        """Check a claim, sequence of claims/facts, or file path (see :func:`check`)."""
        return check(
            target,
            verbose=verbose,
            fact_filter=fact_filter,
            no_lean=no_lean,
            no_cas=no_cas,
        )


sys.modules[__name__].__class__ = _CallableCheckModule
