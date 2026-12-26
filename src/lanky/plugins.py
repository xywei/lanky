"""Plugin interfaces and the registry."""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterable, Iterator
from typing import Any, Protocol, runtime_checkable


def entry_points(*args: Any, **kwargs: Any) -> Any:
    """Lazily delegate to :func:`importlib.metadata.entry_points`."""
    from importlib.metadata import entry_points as _entry_points

    return _entry_points(*args, **kwargs)

__all__ = [
    "ENTRY_POINT_GROUPS",
    "EXECUTOR_GROUP",
    "LEMMA_LIBRARY_GROUP",
    "ORACLE_GROUP",
    "PROVENANCE_CLASSIFIER_GROUP",
    "TACTIC_STRATEGY_GROUP",
    "THEORY_GROUP",
    "TRUST_STRENGTH",
    "VERB_GROUP",
    "DiagnosticOracle",
    "Executor",
    "ExplainingOracle",
    "LeanSessionOracle",
    "LemmaLibrary",
    "ModuleFactProvider",
    "Oracle",
    "ProvenanceClassifier",
    "Registry",
    "ScriptOverrideOracle",
    "TacticStrategy",
    "Theory",
    "Verb",
    "WrittenProofOracle",
    "oracle_availability",
    "registry",
]

#: Entry-point group for theories: vocabularies of statements and their decorators.
THEORY_GROUP = "lanky.theories"

#: Entry-point group for oracles: things that establish facts.
ORACLE_GROUP = "lanky.oracles"

#: Entry-point group for executors: things that run decorated Python objects.
EXECUTOR_GROUP = "lanky.executors"

#: Entry-point group for CLI verbs: subcommands of the ``lanky`` command.
VERB_GROUP = "lanky.verbs"

#: Entry-point group for pre-proved Lean lemma libraries.
LEMMA_LIBRARY_GROUP = "lanky.lemma_libraries"

#: Entry-point group for Lean tactic strategies consulted by the tactic ladder.
TACTIC_STRATEGY_GROUP = "lanky.tactic_strategies"

#: Entry-point group for diagnostic provenance classifiers.
PROVENANCE_CLASSIFIER_GROUP = "lanky.provenance_classifiers"

ENTRY_POINT_GROUPS = (
    THEORY_GROUP,
    ORACLE_GROUP,
    EXECUTOR_GROUP,
    VERB_GROUP,
    LEMMA_LIBRARY_GROUP,
    TACTIC_STRATEGY_GROUP,
    PROVENANCE_CLASSIFIER_GROUP,
)

#: How much a trust class is worth. Oracles are tried strongest first.
#:
#: ``kernel`` is a proof a proof checker accepted. ``decision-procedure`` is a
#: decider complete for the fragment it accepts: it answers every claim in the
#: fragment, declines everything outside it, and every answer it gives is right
#: (isl for Presburger arithmetic, or a rule engine whose rules settle every
#: claim they accept). ``heuristic`` is a decider that may fail to answer inside
#: its own fragment, or whose answers are not guaranteed: a computer-algebra
#: simplifier, or a rule set with gaps. Its answer is worth more than a test's
#: and less than a decision procedure's: the ledger marks a fact it settled
#: (see :meth:`lanky.ledger.Ledger.render`), a counterexample overrules what it
#: established, and it is not asked whether a fact's hypotheses are
#: inconsistent (see :func:`lanky.check.establish`). ``test`` is evidence from
#: execution.
TRUST_STRENGTH: dict[str, int] = {
    "kernel": 4,
    "decision-procedure": 3,
    "heuristic": 2,
    "test": 1,
}


@runtime_checkable
class Theory(Protocol):
    """A vocabulary of statements, exposed as a decorator."""

    name: str

    def __call__(self, obj: Any, /) -> Any:
        """Decorate ``obj``, registering it, and return something callable."""
        ...

    def facts(self, obj: Any, /) -> tuple:
        """The facts ``obj`` claims, or an empty tuple if this theory does not own it."""
        ...


@runtime_checkable
class ModuleFactProvider(Protocol):
    """Optional theory capability for declarations owned by a checked module."""

    def module_facts(self, module: Any, /) -> Iterable[Any]:
        """Yield this module's claims for the ordinary establishment and duplicate checks."""
        ...


@runtime_checkable
class Oracle(Protocol):
    """Something that establishes facts, and says how much it should be trusted."""

    name: str

    def trust_class(self) -> str:
        """Name the kind of evidence produced, one of the keys of :data:`TRUST_STRENGTH`."""
        ...

    def can_establish(self, fact: Any, /) -> bool:
        """Whether this oracle is willing to try this fact."""
        ...

    def establish(self, fact: Any, /) -> Any:
        """Try to establish ``fact``; return an updated fact, or ``None`` to decline."""
        ...


@runtime_checkable
class WrittenProofOracle(Protocol):
    """Optional oracle capability for checking written Python proof commands."""

    name: str

    def written(self, source: str, fact: Any = None) -> tuple[Any, str, bool]:
        """Check compiled proof ``source`` for ``fact`` and return ``(record, detail, cached)``."""
        ...


@runtime_checkable
class LeanSessionOracle(WrittenProofOracle, Oracle, Protocol):
    """Typed protocol for a Lean-backed oracle exposing session state and proved texts."""

    proved_texts: Any
    session: Any

    def availability(self) -> tuple[bool, str]:
        """Whether Lean is available in this environment, and why not when unavailable."""
        ...


@runtime_checkable
class DiagnosticOracle(Protocol):
    """Optional oracle capability for reporting missing pieces and remedies."""

    def missing(self, fact: Any, /) -> Any:
        """Return pieces preventing this oracle from proving ``fact``."""
        ...

    def remedy(self, piece: str, /) -> str:
        """Return a one-line user remedy for a missing ``piece``."""
        ...


@runtime_checkable
class ScriptOverrideOracle(Protocol):
    """Optional oracle capability for per-fact tactic script overrides."""

    def refused_scripts(self) -> dict[str, Any]:
        """Return scripts refused by the audit screen, keyed by fact id."""
        ...

    def forget_scripts(self, fact_ids: Iterable[str], /) -> None:
        """Forget pinned scripts for ``fact_ids``."""
        ...


@runtime_checkable
class ExplainingOracle(Protocol):
    """Optional oracle capability explaining why ``can_establish`` declined a fact."""

    def not_taken(self, fact: Any, /) -> dict[str, Any]:
        """Return provenance entries explaining why ``fact`` was not taken."""
        ...


@runtime_checkable
class Executor(Protocol):
    """Something that runs a decorated object."""

    name: str

    def run(self, obj: Any, /, *args: Any, **kwargs: Any) -> Any:
        """Run the decorated object and return its result."""
        ...


@runtime_checkable
class Verb(Protocol):
    """A subcommand of the ``lanky`` command-line tool."""

    name: str
    help: str

    def add_arguments(self, parser: Any, /) -> None:
        """Declare this verb's command-line arguments on ``parser``."""
        ...

    def run(self, args: Any, /) -> int:
        """Execute the verb and return a process exit code."""
        ...


@runtime_checkable
class LemmaLibrary(Protocol):
    """A pre-proved library of Lean tactic proofs for a module's claims."""

    name: str
    module: str

    def proof_of(self, fact: Any, /) -> str | None:
        """Return the Lean tactic script for ``fact``, or ``None`` if not covered."""
        ...


@runtime_checkable
class TacticStrategy(Protocol):
    """A plugin tactic generator consulted by the Lean oracle's tactic ladder."""

    name: str

    def scripts(self, statement: Any, /, *, refuting: bool = False) -> Iterable[str]:
        """Yield candidate Lean tactic scripts for ``statement``."""
        ...


@runtime_checkable
class ProvenanceClassifier(Protocol):
    """A plugin hook that classifies dependency facts and provenance hypotheses for diagnostics."""

    name: str

    def classify(self, fact: Any, /) -> str | None:
        """Classify a dependency ``fact``, or return ``None`` to defer."""
        ...


def oracle_availability(oracle: Any) -> tuple[bool, str]:
    """Whether ``oracle`` can do anything here, and why not when it cannot."""
    query = getattr(oracle, "availability", None)
    if query is None:
        return True, ""
    try:
        available, reason = query()
    except Exception as exc:  # noqa: BLE001 - one broken oracle must not stop the rest
        return False, f"its availability check raised {type(exc).__name__}: {exc}"
    return bool(available), str(reason)


class Registry:
    """What is installed and what has been decorated, in import order."""

    def __init__(self, *, auto_builtins: bool = False) -> None:
        self.theories: list[Any] = []
        self._oracles: list[Any] = []
        self._auto_builtins: bool = auto_builtins
        self._builtins_loaded: bool = False
        self.executors: list[Any] = []
        self.verbs: list[Any] = []
        self.lemma_libraries: list[Any] = []
        self.tactic_strategies: list[Any] = []
        self.provenance_classifiers: list[Any] = []
        self.objects: list[Any] = []
        #: Term type to lowering callable; how plugins turn ``Sum`` into a reduction.
        self.term_lowerings: dict[type, Any] = {}
        self._loaded_groups: set[str] = set()
        self._cleanups: list[Callable[[], None]] = []

    @property
    def oracles(self) -> list[Any]:
        """Registered oracles, lazily loading built-in oracles on first access."""
        if self._auto_builtins and not self._builtins_loaded:
            self.ensure_builtins()
        return self._oracles

    @oracles.setter
    def oracles(self, value: list[Any]) -> None:
        self._oracles = value
        self._builtins_loaded = True

    def ensure_builtins(self) -> None:
        """Register the built-in oracles on first use without eager import at startup."""
        if self._builtins_loaded:
            return
        self._builtins_loaded = True
        from lanky.oracles import register_builtins

        register_builtins(self)

    def register_cleanup(self, callback: Callable[[], None]) -> Callable[[], None]:
        """Register a process-shutdown cleanup callback (deduplicated by identity)."""
        if callback not in self._cleanups:
            self._cleanups.append(callback)
        return callback

    def run_cleanups(self) -> None:
        """Run all registered process-shutdown cleanup callbacks."""
        for callback in list(self._cleanups):
            callback()

    # {{{ in-process registration

    @staticmethod
    def _install(installed: list[Any], plugin: Any, replace: bool) -> Any:
        """Put ``plugin`` in ``installed`` unless its name is already there."""
        name = getattr(plugin, "name", None)
        if name is not None:
            for index, existing in enumerate(installed):
                if getattr(existing, "name", None) == name:
                    if replace:
                        installed[index] = plugin
                    return plugin
        installed.append(plugin)
        return plugin

    def register_theory(self, theory: Any, replace: bool = False) -> Any:
        """Register a theory; returns it, so this works as a decorator."""
        return self._install(self.theories, theory, replace)

    def register_oracle(self, oracle: Any, replace: bool = False) -> Any:
        """Register an oracle; returns it, so this works as a decorator."""
        return self._install(self._oracles, oracle, replace)

    def register_executor(self, executor: Any, replace: bool = False) -> Any:
        """Register an executor; returns it, so this works as a decorator."""
        return self._install(self.executors, executor, replace)

    def register_verb(self, verb: Any, replace: bool = False) -> Any:
        """Register a CLI verb; returns it, so this works as a decorator."""
        return self._install(self.verbs, verb, replace)

    def register_lemma_library(self, library: Any, replace: bool = False) -> Any:
        """Register a pre-proved Lean lemma library; returns it."""
        return self._install(self.lemma_libraries, library, replace)

    def register_tactic_strategy(self, strategy: Any, replace: bool = False) -> Any:
        """Register a Lean tactic strategy; returns it."""
        return self._install(self.tactic_strategies, strategy, replace)

    def register_provenance_classifier(self, classifier: Any, replace: bool = False) -> Any:
        """Register a diagnostic provenance classifier; returns it."""
        return self._install(self.provenance_classifiers, classifier, replace)

    def register_object(self, obj: Any) -> Any:
        """Record a decorated object in import order; returns it."""
        self.objects.append(obj)
        return obj

    @contextlib.contextmanager
    def collecting(self) -> Iterator[list[Any]]:
        """Collect the objects registered inside the block, then release them."""
        first = len(self.objects)
        collected: list[Any] = []
        try:
            yield collected
        finally:
            collected.extend(self.objects[first:])
            del self.objects[first:]

    def register_term_lowering(self, term_type: type, lowering: Any) -> Any:
        """Register how one term type is lowered by a plugin; returns the lowering."""
        self.term_lowerings[term_type] = lowering
        return lowering

    # }}}

    def sorted_oracles(self) -> list[Any]:
        """The oracles, strongest trust class first."""
        return sorted(
            self.oracles,
            key=lambda o: TRUST_STRENGTH.get(o.trust_class(), 0),
            reverse=True,
        )

    def load_entry_points(self, reload: bool = False) -> None:
        """Discover installed plugins through :data:`ENTRY_POINT_GROUPS`."""
        if self._auto_builtins:
            self.ensure_builtins()
        register = {
            THEORY_GROUP: self.register_theory,
            ORACLE_GROUP: self.register_oracle,
            EXECUTOR_GROUP: self.register_executor,
            VERB_GROUP: self.register_verb,
            LEMMA_LIBRARY_GROUP: self.register_lemma_library,
            TACTIC_STRATEGY_GROUP: self.register_tactic_strategy,
            PROVENANCE_CLASSIFIER_GROUP: self.register_provenance_classifier,
        }
        for group in ENTRY_POINT_GROUPS:
            if group in self._loaded_groups and not reload:
                continue
            self._loaded_groups.add(group)
            for entry_point in entry_points(group=group):
                plugin = entry_point.load()
                if isinstance(plugin, type):
                    plugin = plugin()
                register[group](plugin)

    def __repr__(self) -> str:
        """Summarize what is registered."""
        return (
            f"Registry(theories={len(self.theories)}, oracles={len(self._oracles)}, "
            f"executors={len(self.executors)}, verbs={len(self.verbs)}, "
            f"lemma_libraries={len(self.lemma_libraries)}, "
            f"tactic_strategies={len(self.tactic_strategies)}, "
            f"provenance_classifiers={len(self.provenance_classifiers)}, "
            f"objects={len(self.objects)})"
        )


#: The registry the decorators and the CLI use.
registry = Registry(auto_builtins=True)
