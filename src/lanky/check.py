"""``lanky check``: import a file, collect its facts, and try to establish them."""

from __future__ import annotations

import contextlib
import importlib.machinery
import importlib.util
import keyword
import os
import sys
import time
import types
from collections.abc import Callable, Iterator, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from lanky import costs
from lanky.ledger import STATUS_STRENGTH, Fact, Ledger, Status
from lanky.plugins import (
    TRUST_STRENGTH,
    ExplainingOracle,
    ModuleFactProvider,
    ScriptOverrideOracle,
    oracle_availability,
    registry,
)
from lanky.sources import SourceLoader, unchanged

__all__ = [
    "NoSuchClaim",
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
    "unchanged",
]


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


def _asked(oracle: Any, question: Fact) -> Fact | None:
    """What ``oracle`` says of ``question``, its seconds and its draws counted."""
    with costs.spending(oracle.name):
        result = oracle.establish(question)
        if result is not None and oracle.trust_class() == "test":
            samples = result.provenance.get("samples")
            if type(samples) is int:
                costs.count(oracle.name, samples=samples)
    return result


def establish(fact: Fact, verbose: bool = False) -> Fact:
    """Offer one fact to the oracles, strongest trust class first."""
    if fact.is_reading:
        return fact
    with costs.spending(fact=fact.id):
        return _establish(fact, verbose)


def _establish(fact: Fact, verbose: bool) -> Fact:
    if fact.provenance.get("unfaithful"):
        if verbose:
            print("  not offered to the oracles: its term is not what the annotations compute")
        return _rest_on_the_reading(fact)
    from lanky import semantics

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
            result = _asked(oracle, fact)
        except Exception as exc:  # noqa: BLE001 - one oracle must not stop the rest
            fact = _with_raise(fact, oracle, exc, verbose=verbose)
            continue
        if result is None:
            continue
        # an oracle that raised before this one is named whatever this one returns
        result = _with_raised(result, _declines(fact.provenance.get("raised")))
        if _settles(oracle, fact, result):
            result = result.with_status(result.status, trust_class=oracle.trust_class())
            if result.status in (Status.PROVED, Status.CERTIFIED, Status.REFUTED):
                # settled without the checker that ran out of time
                result = replace(
                    result,
                    provenance={k: v for k, v in result.provenance.items() if k != "timed_out"},
                )
            fact = _cross_check(
                result, gaps, handed=fact, verbose=verbose, settled_by=oracle
            )
            break
        fact = _keep_declines(fact, result)
    fact = _examine_goal_guard(_examine_vacuity(fact, verbose=verbose), verbose=verbose)
    return _rest_on_the_reading(fact)


def _settles(oracle: Any, handed: Fact, result: Fact) -> bool:
    """Whether ``oracle`` settled ``handed`` by answering ``result``."""
    if result.status is Status.ASSUMED:
        return False
    if handed.status is Status.ASSUMED:
        return True
    return result.status is not handed.status or result.decided_by == oracle.name


def _rest_on_the_reading(fact: Fact) -> Fact:
    """``fact``, resting on its claim's ``faithful`` fact, where it is worth anything."""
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
    """``result``, with the reasons the oracles before it declined ``handed`` for kept."""
    before = _declines(handed.provenance.get("declined"))
    after = _declines(result.provenance.get("declined"))
    if not before or (
        len(after) >= len(before) and all(a is b for a, b in zip(after, before, strict=False))
    ):
        return result
    reasons = before + after
    return result.with_status(result.status, declined=reasons)


def _not_taken(oracle: Any, fact: Fact) -> Fact:
    """``fact``, with what ``oracle`` says of why it is not willing to try it (#132)."""
    if not isinstance(oracle, ExplainingOracle):
        return fact
    marks = oracle.not_taken(fact)
    if not isinstance(marks, dict) or not marks:
        return fact
    return fact.with_status(fact.status, **marks)


def _raise_entry(oracle: Any, exc: BaseException, context: str = "") -> str:
    """What an oracle that raised says in the ledger: ``lean raised ValueError: ...``."""
    entry = f"{oracle.name} raised {type(exc).__name__}: {exc}"
    return f"{entry}, {context}" if context else entry


def _print_raise(entry: str, exc: BaseException) -> None:
    """``--verbose``'s account of an oracle that raised: the entry, and where it raised."""
    import traceback

    print(f"  {entry}")
    for line in "".join(traceback.format_exception(exc)).rstrip().splitlines():
        print(f"    {line}")


def _with_raise(
    fact: Fact, oracle: Any, exc: BaseException, verbose: bool = False, context: str = ""
) -> Fact:
    """``fact``, with the exception ``oracle`` raised over it recorded as ``raised`` (#137)."""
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
    """The refuted fact that a counterexample to a heuristic's answer leaves."""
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
    """Sample an axiom for a counterexample, and keep it ``assumed`` without one."""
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
            result = _asked(oracle, fact)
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
    """A ``@condition``'s row: whether its conditions can hold at all, by draws; never proved."""
    for oracle in registry.sorted_oracles():
        if TRUST_STRENGTH.get(oracle.trust_class(), 0) != TRUST_STRENGTH["test"]:
            continue
        available, _reason = oracle_availability(oracle)
        if not available:
            continue
        try:
            if not oracle.can_establish(fact):
                continue
            result = _asked(oracle, fact)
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
    """Whether a statement assumes something that a draw of its variables can fail."""
    from lanky.terms import Forall

    if not isinstance(term, Forall):
        return False
    if term.guard is not None:
        return True
    return any(_restricts(domain) for _var, domain in term.binders)


def _restricts(domain: Any) -> bool:
    from lanky.prelude import FinType, FnType, Refined

    if isinstance(domain, FinType | Refined):
        return True
    if isinstance(domain, FnType):
        return _restricts(domain.codomain)
    return False


def _never_satisfied(provenance: dict) -> str | None:
    """What a property test's record says about the hypotheses, if it is that none held."""
    if provenance.get("valid") != 0 or not provenance.get("untested"):
        return None
    if provenance.get("undecided") or provenance.get("unsampleable"):
        return None
    return f"hypotheses never satisfied in {provenance.get('samples', 0)} draws"


def _never_drawn(provenance: dict) -> str | None:
    """What a property test's record says when no draw reached the hypotheses at all."""
    if provenance.get("valid") != 0 or provenance.get("undecided"):
        return None
    if not provenance.get("unsampleable"):
        return None
    return provenance.get("untested") or "no draw could be completed"


def _skipped(provenance: dict) -> str | None:
    """Why a draw could not be completed, when a test's record says one could not."""
    skipped = provenance.get("skipped") or ()
    return f"a draw could not be completed: {skipped[0]}" if skipped else None


def _cross_check(
    fact: Fact,
    gaps: tuple[str, ...],
    handed: Fact | None = None,
    verbose: bool = False,
    settled_by: Any = None,
) -> Fact:
    """Sample a fact a stronger oracle established, and record what sampling says."""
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
            result = _asked(oracle, sampled)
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
    """``fact`` with the counterexample a tester found to its sampled reading recorded."""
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
    """What one sample says against a fact's hypotheses, or ``None`` when it says nothing."""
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
    """Ask whether a fact whose hypotheses no draw satisfied is vacuous."""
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
    late: list[str] = []
    found = _inconsistency(fact, verbose=verbose, raised=raised, late=late)
    fact = _with_late(_with_raised(fact, raised), late)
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


def _goal_quantifier(term: Any) -> Any:
    from lanky.terms import Forall

    if isinstance(term, Forall) and isinstance(term.body, Forall):
        return term.body
    return None


def _goal_marks(provenance: dict, term: Any) -> dict[str, Any]:
    reached = provenance.get("goal_reached")
    if type(reached) is not int or reached < 0:
        return {}
    valid = provenance.get("goal_valid", provenance.get("valid")) or 0
    marks: dict[str, Any] = {"goal_reached": reached, "goal_valid": valid}
    if reached:
        return marks
    goal = _goal_quantifier(term)
    if valid and goal is not None:
        from lanky.testing import goal_unreached_reason

        marks["goal_unreached"] = goal_unreached_reason(goal, valid)
    return marks


def _examine_goal_guard(fact: Fact, verbose: bool = False) -> Fact:
    """Ask whether a fact whose goal's guard no draw got through is vacuous."""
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
    late: list[str] = []
    found = _stronger_than_a_heuristic(
        goal_guard_fact(fact), verbose=verbose, raised=raised, late=late
    )
    fact = _with_late(_with_raised(fact, raised), late)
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
    """Build the fact claiming ``fact``'s hypotheses are inconsistent."""
    from lanky.terms import Forall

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
    """Build the fact claiming ``fact``'s universal goal quantifies over nothing."""
    from lanky.terms import Forall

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


def _with_late(fact: Fact, entries: list[str]) -> Fact:
    """``fact``, with what ran out of time over whether its conditions can be met."""
    return fact.with_status(fact.status, vacuity_timed_out=entries) if entries else fact


def _inconsistency(
    fact: Fact,
    verbose: bool = False,
    raised: list[str] | None = None,
    late: list[str] | None = None,
) -> tuple[str, Fact] | None:
    """The first decision procedure or kernel that proves the hypotheses inconsistent."""
    return _stronger_than_a_heuristic(
        hypotheses_fact(fact), verbose=verbose, raised=raised, late=late
    )


def _stronger_than_a_heuristic(
    question: Fact,
    verbose: bool = False,
    raised: list[str] | None = None,
    late: list[str] | None = None,
) -> tuple[str, Fact] | None:
    """The first decision procedure or kernel that establishes ``question``."""
    for oracle in registry.sorted_oracles():
        if TRUST_STRENGTH.get(oracle.trust_class(), 0) <= TRUST_STRENGTH["heuristic"]:
            continue
        available, _reason = oracle_availability(oracle)
        if not available:
            continue
        try:
            if not oracle.can_establish(question):
                continue
            result = _asked(oracle, question)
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
            if late is not None:
                late.clear()
            return oracle.name, result
        if late is not None:
            late.extend(
                f"{entry}, asked whether {question.statement}"
                for entry in result.provenance.get("timed_out") or ()
            )
    return None


def oracle_lines() -> list[str]:
    """One line per registered oracle: its trust class, and what it can do."""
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
    """Whether ``obj`` was defined by this check's import of the file at ``path``."""
    import inspect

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
    """Whether ``fact`` records ``path`` as its source, or records no path at all."""
    recorded = fact.provenance.get("path")
    return recorded is None or Path(str(recorded)).resolve() == path


#: Why ``lanky check`` does not run under ``python -O``.
OPTIMIZED = (
    "lanky check reads each assert of a written proof as a step, and python -O removes "
    "every assert; run it without -O (and without PYTHONOPTIMIZE)"
)


def refuse_optimized() -> None:
    """Refuse to check under ``python -O``, which would remove every step of every proof."""
    if not __debug__ or sys.flags.optimize:
        raise RuntimeError(OPTIMIZED)


def check_path(
    path: str | Path,
    verbose: bool = False,
    *,
    fact_filter: str | None = None,
    only: str | None = None,
) -> Ledger:
    """Check one file and return the ledger of the claims it defines.

    With ``only``, of the claims whose name starts with it, and of what those use;
    :class:`NoSuchClaim` when there are none.
    """
    import lanky.oracles  # noqa: F401 - registers the built-in oracles

    refuse_optimized()
    registry.load_entry_points()
    path = Path(path).resolve()
    # an edit while the check runs leaves it with an answer for a text that is gone
    with unchanged(path):
        return _check_file(path, verbose, fact_filter, only)


def _check_file(
    path: Path, verbose: bool, fact_filter: str | None, only: str | None = None
) -> Ledger:
    """The ledger of the file at ``path``, as :func:`check_path` returns it."""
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
            path, module, decorated, refused, verbose, fact_filter=fact_filter, only=only
        )
    finally:
        _forget_oracle_scripts(refused)
    _suggest_conditions(ledger, claimed)
    _suggest_repairs(ledger, claimed)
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
    only: str | None = None,
    no_lean: bool = False,
    no_cas: bool = False,
    no_egraph: bool = False,
) -> Ledger:
    """Check a claim, several, a module of them or a file; printed, a line for each claim."""
    if isinstance(target, types.ModuleType):
        from lanky.theory import Claim

        named = [value for value in vars(target).values() if isinstance(value, Claim)]
        target = [claim for claim in named if claim.__module__ == target.__name__]
    with oracle_env(no_lean=no_lean, no_cas=no_cas, no_egraph=no_egraph):
        if isinstance(target, str | os.PathLike):
            return check_path(target, verbose=verbose, fact_filter=fact_filter, only=only)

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

        groups: list[tuple[Any, list[Fact]]] = []
        for item in items:
            if isinstance(item, Fact):
                groups.append((None, [item]))
                continue
            if id(item) in seen_objs:
                continue
            seen_objs.add(id(item))
            item_facts: list[Fact] = []
            for theory in registry.theories:
                item_facts.extend(_stated(theory, item))
            if not item_facts:
                raise TypeError(
                    f"lanky.check() cannot check {type(item).__name__}: expected a Claim, "
                    "Condition, Rewrite, Fact, sequence of them, or file path"
                )
            claimed.append(item)
            groups.append((item, item_facts))
        if only is not None:
            _record_only(
                groups, only, "what lanky.check() was given", ledger, record, fact_filter
            )
            groups = []
        for _item, item_facts in groups:
            for fact in _filter_facts(item_facts, fact_filter):
                record(fact)

        _suggest_conditions(ledger, claimed)
        _suggest_repairs(ledger, claimed)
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
    only: str | None = None,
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

    groups: list[tuple[Any, list[Fact]]] = []

    def keep(obj: Any, facts: list[Fact]) -> None:
        if only is None:
            for fact in _filter_facts(facts, fact_filter):
                record(fact)
        else:
            groups.append((obj, facts))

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
                for fact in _stated(theory, obj)
                if not (owned is None and not _recorded_in(fact, path))
            ]
            keep(obj, owned_facts)
    for theory in registry.theories:
        if isinstance(theory, ModuleFactProvider):
            keep(None, list(theory.module_facts(module)))
    if only is not None:
        _record_only(groups, only, path.name, ledger, record, fact_filter)
    return ledger, claimed


def _suggest_conditions(ledger: Ledger, claimed: list[Any]) -> None:
    """Name the file's conditions that exclude every draw refuting a claim of it."""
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


def _suggest_repairs(ledger: Ledger, claimed: list[Any]) -> None:
    """Give each claim that breaks, or has no value somewhere, a repair that was seen to help."""
    from lanky._hyp_suggest import checked_repair
    from lanky.conditions import Condition
    from lanky.theory import Claim

    conditions = [obj for obj in claimed if isinstance(obj, Condition)]
    for obj in claimed:
        if not isinstance(obj, Claim) or obj.fact_id not in ledger:
            continue
        fact = ledger[obj.fact_id]
        repair = checked_repair(fact, obj, conditions)
        if repair:
            ledger.add(fact.with_status(fact.status, repair=repair))


def _with_duplicate(kept: Fact, claim: Fact) -> Fact:
    """``kept``, with ``claim``, a later claim of its id, recorded as refused."""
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
        only: str | None = None,
        no_lean: bool = False,
        no_cas: bool = False,
        no_egraph: bool = False,
    ) -> Ledger:
        """Check a claim, sequence of claims/facts, or file path (see :func:`check`)."""
        return check(
            target,
            verbose=verbose,
            fact_filter=fact_filter,
            only=only,
            no_lean=no_lean,
            no_cas=no_cas,
            no_egraph=no_egraph,
        )

    def __dir__(self) -> list[str]:
        return sorted(__all__)


sys.modules[__name__].__class__ = _CallableCheckModule
