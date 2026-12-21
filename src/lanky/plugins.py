"""Plugin interfaces and the registry.

The design idea. lanky is a thin host. It owns the ledger and its extension
points, and knows nothing about any particular mathematics. A theory turns
decorated Python objects into facts; an oracle establishes facts and says how
much it should be trusted; an executor runs decorated objects; a verb is a
subcommand of the ``lanky`` command; a lemma library supplies pre-proved Lean
proofs for a module's claims; a tactic strategy contributes candidate Lean
scripts to the tactic ladder; and a provenance classifier labels dependency
facts and plugin provenance for diagnostics. The sister project loopty is a
plugin: it registers a kernel theory, an isl oracle, a loopy executor and a
``run`` verb, and lanky never imports it.

Two mechanisms make that work. Discovery is by entry points, in the groups
named below (:data:`ENTRY_POINT_GROUPS`), so installing loopty is all it takes.
Registration is also possible in process, which is what the decorators do:
``@claim`` records the decorated object in :data:`registry` in import order,
and ``lanky check FILE`` imports the file and then reads the registry.

The protocols are structural. A plugin satisfies one by having the right
methods; importing lanky at run time is not required of it.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterable, Iterator
from importlib.metadata import entry_points
from typing import Any, Protocol, runtime_checkable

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
    """A vocabulary of statements, exposed as a decorator.

    A theory turns an ordinary Python object, typically a typed function whose
    parameters are the variables and hypotheses and whose return annotation is
    the goal, into facts. It owns the reading of annotations and decides what
    they are allowed to say. A theory may additionally implement
    ``module_facts(module)`` to yield facts of declarations owned by the
    checked module, such as schedules the module builds for imported kernels.
    The ordinary checker establishes them and checks for duplicate ids.

    The decorator is inert in the mypy sense: it records the claim and returns
    something still callable, so the body remains executable Python.
    """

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
    """Something that establishes facts, and says how much it should be trusted.

    Oracles are the only way a fact's status improves. They are tried from the
    strongest trust class that can handle the fact to the weakest: a Lean kernel
    proof, then a decision procedure such as isl, then a heuristic such as a
    simplifier, then a property test (see :data:`TRUST_STRENGTH`). Hence both
    methods: :meth:`can_establish` is the cheap question asked of every oracle
    in turn, :meth:`establish` does the work.

    A rule engine chooses its class by what its rules cover. One whose rules
    settle every claim of the fragment it accepts, and which declines every
    claim outside it, is a decision procedure for that fragment and says
    ``decision-procedure``; one that can fail to answer a claim it accepts
    says ``heuristic``.

    An oracle may also expose ``availability() -> (bool, str)`` to explain, in
    one line, why it is not going to do anything (no Lean on the PATH, for
    instance). See :func:`oracle_availability`. It may expose
    ``not_taken(fact) -> dict``, the provenance entries that say why
    :meth:`can_establish` said no to one fact, which the check records on it
    (an empty mapping for nothing to say): Lean's names what its printer
    could not state (see :func:`lanky.check.establish`). And an oracle that
    accepts per-fact script overrides may expose ``refused_scripts() -> dict``
    and ``forget_scripts(fact_ids) -> None`` so the checker can report and
    clean up refused scripts without importing oracle implementations directly.
    """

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
    """Something that runs a decorated object.

    The default executor is plain ``python``: it calls the body. Others run the
    object differently (loopty hands its kernels to loopy), but all of them
    answer the same question: what happens when this object is actually run?
    """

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
    """A pre-proved library of Lean tactic proofs for a module's claims.

    Downstream packages can register their own pre-proved lemma libraries via
    :meth:`Registry.register_lemma_library` or the ``lanky.lemma_libraries``
    entry-point group without modifying core ``lanky``. Every script returned
    by :meth:`proof_of` is screened by :func:`lanky.audit.screen` before Lean
    sees it.
    """

    name: str
    module: str

    def proof_of(self, fact: Any, /) -> str | None:
        """Return the Lean tactic script for ``fact``, or ``None`` if not covered."""
        ...


@runtime_checkable
class TacticStrategy(Protocol):
    """A plugin tactic generator consulted by the Lean oracle's tactic ladder.

    Downstream packages can register domain-specific tactic strategies via
    :meth:`Registry.register_tactic_strategy` or the ``lanky.tactic_strategies``
    entry-point group. Every script yielded by :meth:`scripts` is screened by
    :func:`lanky.audit.screen` before Lean sees it.
    """

    name: str

    def scripts(self, statement: Any, /, *, refuting: bool = False) -> Iterable[str]:
        """Yield candidate Lean tactic scripts for ``statement``."""
        ...


@runtime_checkable
class ProvenanceClassifier(Protocol):
    """A plugin hook that classifies dependency facts and provenance hypotheses for diagnostics.

    Downstream packages can register domain-specific provenance classifiers via
    :meth:`Registry.register_provenance_classifier` or the
    ``lanky.provenance_classifiers`` entry-point group. :meth:`classify` returns
    a provenance label string (such as ``"schedule assumption"``) for a
    dependency ``Fact`` in ``rests_on``, or ``None`` to fall through to default
    classification. A classifier may also implement ``extra_hypotheses(fact)``
    returning an iterable of ``(name, proposition, provenance, source)`` tuples
    extracted from plugin-specific keys in ``fact.provenance``.
    """

    name: str

    def classify(self, fact: Any, /) -> str | None:
        """Classify a dependency ``fact``, or return ``None`` to defer."""
        ...


def oracle_availability(oracle: Any) -> tuple[bool, str]:
    """Whether ``oracle`` can do anything here, and why not when it cannot.

    An oracle that does not answer the question is assumed available, so the
    common case needs no code.

    An oracle whose answer is an exception is unavailable, with the exception as
    the reason. The probe is where an optional oracle finds out that a native
    dependency is missing, so raising there is the ordinary way for it to fail,
    and it must cost that one oracle and not the check: the callers ask before
    they reach the per-oracle handler in :func:`lanky.check.establish`, and an
    exception here used to abort the whole check and make ``lanky check``
    report the checked file as unimportable.
    """
    query = getattr(oracle, "availability", None)
    if query is None:
        return True, ""
    try:
        available, reason = query()
    except Exception as exc:  # noqa: BLE001 - one broken oracle must not stop the rest
        return False, f"its availability check raised {type(exc).__name__}: {exc}"
    return bool(available), str(reason)


class Registry:
    """What is installed and what has been decorated, in import order.

    The registry is deliberately plain: seven plugin lists, a list of decorated
    objects, and a table of term lowerings. ``lanky check FILE`` imports the file, which
    runs the decorators, which fill ``objects``; the theories then turn those
    objects into facts.

    A plugin is identified by its ``name`` within its kind, and registering a
    second one under a name already present is ignored. That matters because a
    plugin can arrive twice: loopty registers its kernel theory when
    ``loopty.kernel`` is imported and again through the ``lanky.theories`` entry
    point, and two copies of one theory would compute every fact twice. Pass
    ``replace=True`` to swap a registered plugin for another of the same name,
    which is the only way to displace one. An object with no ``name`` is not
    deduplicated, since there is nothing to compare.
    """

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
        """Put ``plugin`` in ``installed`` unless its name is already there.

        Returns the plugin, so every ``register_*`` works as a decorator whether
        or not the registration was a duplicate.
        """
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
        """Record a decorated object in import order; returns it.

        Decorated objects are not deduplicated: two theorems may well have the
        same name, and their order is the order of the file.
        """
        self.objects.append(obj)
        return obj

    @contextlib.contextmanager
    def collecting(self) -> Iterator[list[Any]]:
        """Collect the objects registered inside the block, then release them.

        ``lanky check FILE`` wants exactly the objects that importing ``FILE``
        decorated, and wants them gone afterwards, so that checking many files
        in one process neither mixes their ledgers nor grows without bound. The
        yielded list is filled when the block exits::

            with registry.collecting() as decorated:
                import_path(path)
            for obj in decorated:
                ...
        """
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
        """Discover installed plugins through :data:`ENTRY_POINT_GROUPS`.

        Each entry point may name an instance or a class; a class is
        instantiated with no arguments. Groups already loaded are skipped unless
        ``reload`` is set, so calling this on every command is cheap.
        """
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
