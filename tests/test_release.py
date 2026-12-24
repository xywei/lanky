"""Library facts proved at release: what their receipts let through, and what they refuse."""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import pytest

import lanky
from lanky import known
from lanky.cli import main
from lanky.ledger import Fact, Status
from lanky.oracles import known as table
from lanky.oracles import release
from lanky.prelude import Nat, Real
from lanky.terms import exp, log
from lanky.theory import Claim, claim

ENTRIES = [getattr(known, name) for name in known.__all__]


@pytest.fixture(autouse=True)
def without_lean(monkeypatch) -> None:
    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    monkeypatch.setenv("LANKY_CAS_DISABLE", "1")


@pytest.fixture
def shipped(monkeypatch) -> dict[str, Any]:
    """The receipts, in a copy a test may tamper with."""
    receipts = copy.deepcopy(json.loads(release.RECEIPTS.read_text(encoding="utf-8")))
    monkeypatch.setattr(release, "_shipped", lambda: receipts)
    return receipts


def claimed(entry: Claim) -> Fact:
    """The claim's own row after a check."""
    (fact,) = [fact for fact in lanky.check(entry) if not fact.is_reading]
    return fact


def as_library_fact(other: Claim) -> Fact:
    """``other``'s statement under the id of the library fact it is named like."""
    fact = getattr(known, other.__name__).fact()
    return replace(other.fact(), id=fact.id, owner=fact.owner)


@pytest.mark.parametrize("entry", ENTRIES, ids=known.__all__)
def test_every_receipt_fits_the_library_as_it_is(entry: Claim) -> None:
    """After a change to a fact, its proof or the printer: python -m
    lanky.oracles.make_receipts, where Lean and Mathlib are."""
    assert release.refusal(entry.fact()) is None


def test_without_lean_a_library_fact_holds_in_one_line() -> None:
    assert repr(lanky.check(known.exp_of_a_sum)) == (
        "exp_of_a_sum holds: Lean proved it when this version was made."
    )
    fact = claimed(known.exp_of_a_sum)
    assert (fact.status, fact.decided_by) == (Status.PROVED, "lean")
    table_row = lanky.check(known.exp_of_a_sum).render().splitlines()[2]
    assert table_row.startswith("proved at release  tested     lean ")


def test_a_module_is_checked_a_line_for_each_of_its_claims(monkeypatch) -> None:
    lines = repr(lanky.check(known, fact_filter="triangle_inequality")).splitlines()
    assert [line.split()[0] for line in lines] == [
        "triangle_inequality",
        "complex_triangle_inequality",
        "triangle_inequality_for_sums",
    ]


# {{{ what voids a receipt


def test_one_changed_character_of_a_statement_voids_its_receipt() -> None:
    @claim
    def exp_of_a_sum(x: Real, y: Real) -> exp(x + y) == exp(x) * exp(x):
        """y became x."""

    @claim
    def log_of_a_power(x: Real, n: Nat) -> log(x**n) == n + log(x):
        """* became +."""

    for changed in (exp_of_a_sum, log_of_a_power):
        why = release.refusal(as_library_fact(changed))
        assert why == "its statement has changed since release"


def _statement(receipts: dict[str, Any]) -> None:
    kept = receipts["facts"]["exp_of_a_sum"]
    kept["statement"] = ("0" if kept["statement"][0] != "0" else "1") + kept["statement"][1:]


def _another_facts(receipts: dict[str, Any]) -> None:
    receipts["facts"]["exp_of_a_sum"] = receipts["facts"]["collect"]


def _proof(receipts: dict[str, Any]) -> None:
    receipts["facts"]["exp_of_a_sum"]["proof"] = "0" * 64


def _axiom(receipts: dict[str, Any]) -> None:
    receipts["facts"]["exp_of_a_sum"]["axioms"].append("sorryAx")


def _lean(receipts: dict[str, Any]) -> None:
    receipts["lean"] = "v4.28.0"


def _mathlib(receipts: dict[str, Any]) -> None:
    receipts["mathlib"] = None


def _missing(receipts: dict[str, Any]) -> None:
    del receipts["facts"]["exp_of_a_sum"]


def _malformed(receipts: dict[str, Any]) -> None:
    receipts["facts"] = ["exp_of_a_sum"]


@pytest.mark.parametrize(
    ("tamper", "why"),
    [
        (_statement, "its statement has changed since release"),
        (_another_facts, "its statement has changed since release"),
        (_proof, "its proof has changed since release"),
        (_axiom, "its proof at release rests on an axiom lanky does not take"),
        (_lean, "it was proved with another version of Lean or Mathlib"),
        (_mathlib, "it was proved with another version of Lean or Mathlib"),
        (_missing, "no proof of it was checked at release"),
        (_malformed, "no proof of it was checked at release"),
    ],
)
def test_a_receipt_that_does_not_fit_is_refused(
    shipped: dict[str, Any], tamper: Callable[[dict[str, Any]], None], why: str
) -> None:
    tamper(shipped)
    assert claimed(known.exp_of_a_sum).status is Status.TESTED
    assert repr(lanky.check(known.exp_of_a_sum)) == (
        f"exp_of_a_sum is not proved: {why}, but it is true at all 200 points tried here."
    )


def test_a_changed_proof_voids_its_receipt(monkeypatch) -> None:
    monkeypatch.setitem(table.PROOFS, "exp_of_a_sum", "exact Real.exp_add y x")
    assert release.refusal(known.exp_of_a_sum.fact()) == "its proof has changed since release"


def test_a_fitting_receipt_for_a_false_statement_is_refused_by_a_draw(
    shipped: dict[str, Any],
) -> None:
    """A receipt anyone wrote to fit is caught without Lean only where a draw breaks it."""

    @claim
    def exp_of_a_sum(x: Real, y: Real) -> exp(x + y) == exp(x) + exp(y):
        """False, under a receipt made for it."""

    fact = as_library_fact(exp_of_a_sum)
    shipped["facts"]["exp_of_a_sum"] = release.receipt(fact, ["propext"])
    assert release.refusal(fact) is None
    refused = release.ReleaseOracle().establish(fact)
    assert refused.status is Status.ASSUMED
    assert refused.provenance["release_refused"] == "an input tried here breaks it"


def test_lean_here_comes_before_a_receipt() -> None:
    fact = known.exp_of_a_sum.fact()
    rejected = fact.with_status(fact.status, lean_tried=1, lean_reason="unsolved goals")
    assert release.refusal(rejected) == "Lean did not accept its proof here"
    not_started = fact.with_status(fact.status, lean_tried=0, lean_reason="no session")
    assert release.refusal(not_started) is None


def test_a_claim_named_like_a_library_fact_has_no_receipt() -> None:
    @claim
    def exp_of_a_sum(x: Real, y: Real) -> exp(x + y) == exp(x) * exp(y):
        """The user's own."""

    assert not release.ReleaseOracle().can_establish(exp_of_a_sum.fact())


# }}}


# {{{ the answer in words


def test_the_answer_says_where_a_claim_breaks_and_what_is_not_proved() -> None:
    @claim
    def too_strong(x: Real) -> exp(x) >= 1 + x + x**2 / 2:
        """False for negative x."""

    @claim
    def tangent(x: Real) -> exp(x) >= 1 + x:
        """True, and nobody here proves it."""

    lines = repr(lanky.check([too_strong, tangent])).splitlines()
    assert lines[0].startswith("too_strong is false: at x = -")
    assert ", exp(x) is " in lines[0] and " and 1 + x + x**2 / 2 is " in lines[0]
    assert lines[1] == "tangent is not proved: true at all 200 points tried here."


def test_what_only_sympy_agrees_with_is_not_proved(cas) -> None:
    """``x / x == 1`` read ``holds: decided here by cas``, while the table said ``tested``."""

    @claim
    def x_over_x(x: Real) -> x / x == 1:
        """Not at 0."""

    said = "x_over_x is not proved: SymPy simplifies it to true."
    assert repr(lanky.check(x_over_x)) == said


def lean_says(name: str, **more: Any) -> Fact:
    return Fact(
        f"claim:{name}", "claim", name, status=Status.PROVED, decided_by="lean", owner=name, **more
    )


def lines_of(*facts: Fact) -> list[str]:
    return repr(lanky.Ledger(facts)).splitlines()


def test_the_answer_for_a_proof_and_for_one_that_rests_on_an_open_fact() -> None:
    proved, open_fact = lean_says("a"), Fact("claim:b", "claim", "b", owner="b")
    assert lines_of(proved) == ["a holds: Lean proved it."]
    resting = replace(proved, rests_on=("claim:b",))
    assert lines_of(resting, open_fact) == [
        "a is not settled: it rests on b, which is not proved here.",
        "b is not settled: nothing here could prove it or try it.",
    ]
    assert lines_of(resting, lean_says("b"))[0] == "a holds: Lean proved it."
    assert repr(lanky.Ledger()) == "nothing to check"


@pytest.mark.parametrize(
    "lemma",
    [
        {"status": Status.TESTED, "decided_by": "property-test"},
        {"status": Status.DECIDED, "decided_by": "cas", "provenance": {"trust_class": "heuristic"}},
        {"status": Status.REFUTED},
    ],
)
def test_nothing_holds_on_a_lemma_that_is_not_proved(lemma: dict[str, Any]) -> None:
    held = Fact("claim:b", "claim", "b", owner="b", **lemma)
    said = lines_of(lean_says("a", rests_on=("claim:b",)), held)[0]
    assert said == "a is not settled: it rests on b, which is not proved here."


@pytest.mark.parametrize(
    ("marks", "said"),
    [
        (
            {"semantics_disagreement": "they differ", "semantics_counterexample": {"x": 0}},
            "is not settled: Lean proved it, but in Python it breaks at x = 0.",
        ),
        (
            {"semantics_undecided": "no value"},
            "is not settled: Python has no answer at any input tried here.",
        ),
        ({"vacuous": "empty"}, "says nothing: no input meets its conditions."),
        (
            {"unsatisfied": "never"},
            "holds: Lean proved it, but no input tried here meets its conditions.",
        ),
        (
            {"duplicate_claims": ["a"]},
            "holds: Lean proved it. Another claim of the same name was not checked.",
        ),
    ],
)
def test_a_proof_with_a_doubt_says_the_doubt(marks: dict[str, Any], said: str) -> None:
    assert lines_of(lean_says("a", provenance=marks)) == [f"a {said}"]


def test_a_plugin_that_decides_for_certain_and_one_that_guesses() -> None:
    fact = Fact("bounds:k", "bounds", "i < n", status=Status.DECIDED, decided_by="isl", owner="k")
    guess = fact.with_status(Status.DECIDED, trust_class="heuristic")
    other = replace(fact, id="bounds:k2", statement="0 <= i")
    assert lines_of(fact) == ["k holds: isl decided it."]
    assert lines_of(guess) == ["k is not proved: isl agrees with it, which is no proof."]
    assert lines_of(fact, other) == [
        "k (i < n) holds: isl decided it.",
        "k (0 <= i) holds: isl decided it.",
    ]


PAGE = """\
from __future__ import annotations
from lanky import Real, by, claim, exp


@claim
def right(x: Real) -> exp(x) >= 1 + x:
    \"\"\"True.\"\"\"


@claim
def wrong(x: Real) -> exp(x) <= 2 + x:
    \"\"\"False from x = 2 on.\"\"\"


@claim
def badly_argued(x: Real) -> 2 * x <= x**2 + 1:
    \"\"\"True, and the argument is not.\"\"\"
    assert x**2 >= x + 1
    assert 2 * x <= x**2 + 1
    return by()
"""

#: What only ``--table`` says.
MACHINERY = ("STATUS", "EFFECTIVE", "heuristic", "cas", "property-test", "|-", "faithful", "facts:")


def test_lanky_check_prints_a_line_for_each_claim_and_the_table_when_asked(
    tmp_path, capsys
) -> None:
    file = tmp_path / "page.py"
    file.write_text(PAGE, encoding="utf-8")
    assert main(["check", str(file)]) == 1
    printed = capsys.readouterr().out
    lines = printed.splitlines()
    assert [line.split()[0] for line in lines] == ["right", "wrong", "badly_argued"]
    assert lines[0] == "right is not proved: true at all 200 points tried here."
    assert lines[1].startswith("wrong is false: at x = ")
    assert lines[2].startswith("badly_argued is not proved: a step of its proof is false (page.py:")
    assert ". At x = " in lines[2]
    assert not [word for word in MACHINERY if word in printed]
    assert main(["check", "--table", str(file)]) == 1
    printed = capsys.readouterr().out
    assert printed.startswith("STATUS") and "REFUTED wrong at page.py" in printed


def test_files_checked_in_processes_of_their_own_print_the_same_lines(tmp_path, capfd) -> None:
    files = [tmp_path / name / "page.py" for name in ("one", "two")]
    for file in files:
        file.parent.mkdir()
        file.write_text(PAGE, encoding="utf-8")
    assert main(["check", *map(str, files)]) == 1
    printed = capfd.readouterr().out
    assert printed.count("right is not proved: true at all") == 2 and "STATUS" not in printed


# }}}
