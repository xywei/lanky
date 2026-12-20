"""The registry: in-process registration and entry-point discovery."""

from __future__ import annotations

from importlib.metadata import EntryPoint

import pytest

from lanky import plugins
from lanky.oracles.test import TestOracle
from lanky.plugins import (
    ENTRY_POINT_GROUPS,
    PROVENANCE_CLASSIFIER_GROUP,
    Executor,
    LemmaLibrary,
    Oracle,
    ProvenanceClassifier,
    Registry,
    TacticStrategy,
    Theory,
    Verb,
)
from lanky.terms import Sum


class DemoOracle:
    """An oracle that establishes nothing, for testing the registry."""

    name = "demo"

    def trust_class(self) -> str:
        return "decision-procedure"

    def can_establish(self, fact, /) -> bool:
        return False

    def establish(self, fact, /) -> None:
        return None


class BrokenProbeOracle(DemoOracle):
    """An optional oracle whose probe for a native dependency raises."""

    name = "broken-probe"

    def availability(self) -> tuple[bool, str]:
        raise ImportError("libdemo.so: cannot open shared object file")


def test_the_entry_point_groups_are_part_of_the_contract() -> None:
    assert PROVENANCE_CLASSIFIER_GROUP == "lanky.provenance_classifiers"
    assert ENTRY_POINT_GROUPS == (
        "lanky.theories",
        "lanky.oracles",
        "lanky.executors",
        "lanky.verbs",
        "lanky.lemma_libraries",
        "lanky.tactic_strategies",
        "lanky.provenance_classifiers",
    )
    assert all(
        protocol is not None
        for protocol in (
            Theory,
            Oracle,
            Executor,
            Verb,
            LemmaLibrary,
            TacticStrategy,
            ProvenanceClassifier,
        )
    )


def test_in_process_registration() -> None:
    registry = Registry()
    assert registry.register_oracle(DemoOracle()).name == "demo"
    registry.register_theory("theory")
    registry.register_executor("executor")
    registry.register_verb("verb")
    obj = object()
    assert registry.register_object(obj) is obj
    assert registry.objects == [obj]
    assert len(registry.oracles) == 1
    assert "oracles=1" in repr(registry)


def test_oracles_are_sorted_strongest_first() -> None:
    registry = Registry()
    registry.register_oracle(TestOracle())
    registry.register_oracle(DemoOracle())
    assert [oracle.name for oracle in registry.sorted_oracles()] == [
        "demo",
        "property-test",
    ]


class RankedOracle(DemoOracle):
    """An oracle of a chosen name and trust class, which establishes nothing."""

    def __init__(self, name: str, trust: str) -> None:
        self.name = name
        self.trust = trust

    def trust_class(self) -> str:
        return self.trust


def test_a_heuristic_is_tried_after_a_decision_procedure_and_before_a_test() -> None:
    """``heuristic`` sits between ``test`` and ``decision-procedure``.

    A simplifier that is right when it answers, but may not answer, is worth
    more than a sample and less than a decision procedure, and is asked in
    that order. An unknown class is still tried last.
    """
    strength = plugins.TRUST_STRENGTH
    assert (
        strength["test"]
        < strength["heuristic"]
        < strength["decision-procedure"]
        < strength["kernel"]
    )
    registry = Registry()
    for name, trust in (
        ("sampler", "test"),
        ("unknown", "astrology"),
        ("simplifier", "heuristic"),
        ("prover", "kernel"),
        ("isl", "decision-procedure"),
    ):
        registry.register_oracle(RankedOracle(name, trust))
    assert [oracle.name for oracle in registry.sorted_oracles()] == [
        "prover",
        "isl",
        "simplifier",
        "sampler",
        "unknown",
    ]


def test_term_lowerings_are_a_table_a_plugin_fills() -> None:
    registry = Registry()

    def lower(term):
        return "lowered"

    registry.register_term_lowering(Sum, lower)
    assert registry.term_lowerings[Sum] is lower


def test_entry_point_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    points = {
        "lanky.oracles": [
            EntryPoint(
                name="demo",
                value="lanky.oracles.test:TestOracle",
                group="lanky.oracles",
            )
        ]
    }
    monkeypatch.setattr(
        plugins, "entry_points", lambda group: points.get(group, [])
    )
    registry = Registry()
    registry.load_entry_points()
    assert [oracle.name for oracle in registry.oracles] == ["property-test"]
    # a class named by an entry point is instantiated, and groups load once
    assert isinstance(registry.oracles[0], TestOracle)
    registry.load_entry_points()
    assert len(registry.oracles) == 1


def test_a_plugin_registered_twice_under_one_name_is_installed_once() -> None:
    """Two copies of one theory would compute every fact twice.

    A plugin can arrive twice: loopty registers its kernel theory when its
    module is imported and again through the ``lanky.theories`` entry point.
    The registry keeps the first and ignores the second, so a check does the
    work once.
    """
    registry = Registry()
    first, second = DemoOracle(), DemoOracle()
    assert registry.register_oracle(first) is first
    assert registry.register_oracle(second) is second
    assert registry.oracles == [first]

    # ... unless the caller says so, which is the only way to displace one
    registry.register_oracle(second, replace=True)
    assert registry.oracles == [second]

    # an object with no name has nothing to compare, so it is never dropped
    registry.register_theory("theory")
    registry.register_theory("theory")
    assert len(registry.theories) == 2


def test_entry_points_do_not_duplicate_an_already_registered_plugin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The real shape of the duplicate: in-process first, entry point second."""
    points = {
        "lanky.oracles": [
            EntryPoint(
                name="property-test",
                value="lanky.oracles.test:TestOracle",
                group="lanky.oracles",
            )
        ]
    }
    monkeypatch.setattr(plugins, "entry_points", lambda group: points.get(group, []))
    registry = Registry()
    registered = registry.register_oracle(TestOracle())
    registry.load_entry_points()
    assert registry.oracles == [registered]


def test_collecting_scopes_and_releases_decorated_objects() -> None:
    """``lanky check`` wants this import's objects, and wants them gone after."""
    registry = Registry()
    before = object()
    registry.register_object(before)
    inside = object()
    with registry.collecting() as collected:
        registry.register_object(inside)
    assert collected == [inside]
    assert registry.objects == [before]


def test_an_availability_probe_that_raises_is_an_unavailable_oracle() -> None:
    """Probing for a missing native dependency is how an optional oracle fails.

    The exception used to escape ``oracle_availability``, which the check
    calls before it reaches its per-oracle handler, so one broken optional
    oracle aborted the whole check. It is now the reason the oracle is
    unavailable, and an oracle with no probe is still available.
    """
    available, reason = plugins.oracle_availability(BrokenProbeOracle())
    assert available is False
    assert "ImportError" in reason
    assert "libdemo.so" in reason
    assert plugins.oracle_availability(DemoOracle()) == (True, "")


def test_lemma_library_tactic_strategy_and_provenance_classifier_registration() -> None:
    class DemoLibrary:
        name = "demo-lemmas"
        module = "demo.lemmas"

        def proof_of(self, fact, /) -> str | None:
            return "rfl" if getattr(fact, "owner", None) == "trivial" else None

    class DemoStrategy:
        name = "demo-strategy"

        def scripts(self, statement, /, *, refuting: bool = False):
            return () if refuting else ("simp",)

    class DemoClassifier:
        name = "demo-classifier"

        def classify(self, fact, /) -> str | None:
            return "custom assumption" if getattr(fact, "kind", None) == "custom" else None

    reg = Registry()
    lib = DemoLibrary()
    strat = DemoStrategy()
    clf = DemoClassifier()
    assert isinstance(lib, LemmaLibrary)
    assert isinstance(strat, TacticStrategy)
    assert isinstance(clf, ProvenanceClassifier)
    assert reg.register_lemma_library(lib) is lib
    assert reg.register_lemma_library(DemoLibrary()) is not lib
    assert reg.lemma_libraries == [lib]
    assert reg.register_tactic_strategy(strat) is strat
    assert reg.tactic_strategies == [strat]
    assert reg.register_provenance_classifier(clf) is clf
    assert reg.provenance_classifiers == [clf]
    summary = repr(reg)
    assert "lemma_libraries=1" in summary
    assert "tactic_strategies=1" in summary
    assert "provenance_classifiers=1" in summary


class DemoProvenanceClassifier:
    """A minimal ProvenanceClassifier loaded via entry points in tests."""

    name = "demo-ep-classifier"

    def classify(self, fact, /) -> str | None:
        if getattr(fact, "kind", None) == "ep-custom":
            return "ep custom assumption"
        return None


def test_provenance_classifier_entry_point_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    points = {
        PROVENANCE_CLASSIFIER_GROUP: [
            EntryPoint(
                name="demo-ep",
                value=f"{__name__}:DemoProvenanceClassifier",
                group=PROVENANCE_CLASSIFIER_GROUP,
            )
        ]
    }
    monkeypatch.setattr(plugins, "entry_points", lambda group: points.get(group, []))
    reg = Registry()
    reg.load_entry_points()
    assert len(reg.provenance_classifiers) == 1
    assert isinstance(reg.provenance_classifiers[0], DemoProvenanceClassifier)
    assert isinstance(reg.provenance_classifiers[0], ProvenanceClassifier)
    # Groups load once and deduplicate by name on reload
    reg.load_entry_points()
    assert len(reg.provenance_classifiers) == 1
    reg.load_entry_points(reload=True)
    assert len(reg.provenance_classifiers) == 1


def test_core_modules_do_not_invert_layering_into_lean_oracle() -> None:
    """Core modules read Lean statement/norm helpers from lanky.lean, not lanky.oracles.lean."""
    from pathlib import Path

    from lanky.lean import claim_statement, combination_norm, hypothesis_names, is_plain_number

    assert all(
        callable(fn)
        for fn in (claim_statement, combination_norm, hypothesis_names, is_plain_number)
    )
    src = Path(__file__).resolve().parents[1] / "src" / "lanky"
    for rel in ("check.py", "cli.py", "explain.py"):
        text = (src / rel).read_text(encoding="utf-8")
        assert "from lanky.oracles.lean import" not in text, rel
    compile_text = (src / "proofs" / "compile.py").read_text(encoding="utf-8")
    assert "from lanky.oracles.lean import combination_norm" not in compile_text
    assert "from lanky.oracles.lean import _is_number" not in compile_text


def test_check_path_invokes_generic_oracle_refused_and_forget_hooks(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """check_path reports and clears refused scripts via Oracle lifecycle hooks."""
    from lanky.check import check_path
    from lanky.plugins import registry

    target = tmp_path / "hook_demo.py"
    target.write_text(
        "from __future__ import annotations\n"
        "from lanky import claim\n"
        "from lanky.prelude import Nat\n\n"
        "@claim\n"
        "def trivial(n: Nat) -> n + 0 == n:\n"
        '    """Trivial."""\n',
        encoding="utf-8",
    )

    forgotten: list[tuple[str, ...]] = []

    class HookOracle(DemoOracle):
        name = "hook-oracle"

        def refused_scripts(self) -> dict[str, dict[str, str]]:
            return {
                "claim:hook_demo.trivial@5": {
                    "reason": "custom oracle refused script",
                    "fix": "remove the forbidden token",
                }
            }

        def forget_scripts(self, fact_ids) -> None:
            forgotten.append(tuple(fact_ids))

    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    monkeypatch.setattr(registry, "oracles", [*registry.oracles, HookOracle()])
    ledger = check_path(target)
    fact = next(f for f in ledger if f.owner == "trivial" and not f.is_reading)
    assert fact.provenance["tactic_refused"]["reason"] == "custom oracle refused script"
    assert forgotten == [("claim:hook_demo.trivial@5",)]
