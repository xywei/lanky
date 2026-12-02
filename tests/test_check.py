"""Checking a file: import it, collect facts, run oracles, exit on a refutation."""

from __future__ import annotations

import json

import pytest

from conftest import ProcessWatch, claims, without_lean_line
from lanky import cli
from lanky.check import check_path, oracle_lines
from lanky.ledger import Fact, Ledger, Status
from lanky.terms import Var

FILE = '''
"""Two claims, one of them false."""

from __future__ import annotations

from lanky import claim
from lanky.prelude import Fin, Nat


@claim
def true_claim(n: Nat) -> 2 * sum(i for i in Fin[n + 1]) == n * (n + 1):
    """Gauss."""


@claim
def false_claim(n: Nat) -> sum(i for i in Fin[n + 1]) == n:
    """False as soon as n is at least two."""
'''


def write_file(tmp_path, text: str = FILE) -> str:
    path = tmp_path / "claims.py"
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_check_path_yields_a_ledger(tmp_path) -> None:
    ledger = check_path(write_file(tmp_path))
    # each claim is followed by the fact that its term reads its annotations (#91)
    assert [(fact.owner, fact.kind) for fact in ledger] == [
        ("true_claim", "claim"),
        ("true_claim", "faithful"),
        ("false_claim", "claim"),
        ("false_claim", "faithful"),
    ]

    tested = claims(ledger.by_status(Status.TESTED))
    assert [fact.owner for fact in tested] == ["true_claim"]
    assert tested[0].decided_by == "property-test"
    assert tested[0].provenance["valid"] > 0

    refuted = ledger.by_status(Status.REFUTED)
    assert [fact.owner for fact in refuted] == ["false_claim"]
    assert refuted[0].decided_by == "property-test"
    assert "n" in refuted[0].provenance["counterexample"]
    assert refuted[0].where.startswith("claims.py:")


def test_checking_twice_keeps_the_ledgers_apart(tmp_path) -> None:
    path = write_file(tmp_path)
    assert len(check_path(path)) == 4
    assert len(check_path(path)) == 4


def test_oracle_lines_name_the_trust_classes() -> None:
    lines = oracle_lines()
    assert any(line.startswith("lean (kernel):") for line in lines)
    assert any(line.startswith("property-test (test): available") for line in lines)


def test_cli_exits_one_on_a_refutation(tmp_path, capsys) -> None:
    out_json = tmp_path / "ledger.json"
    code = cli.main(["check", write_file(tmp_path), "--json", str(out_json)])
    assert code == 1
    printed = capsys.readouterr().out
    assert "REFUTED false_claim" in printed
    assert "counterexample" in printed
    # the reason follows the counterexample
    assert "  the goal is false at this assignment" in printed
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert {entry["status"] for entry in data} == {"tested", "refuted"}


def test_cli_exits_zero_when_nothing_is_refuted(tmp_path, capsys) -> None:
    text = FILE.split("@claim\ndef false_claim")[0]
    code = cli.main(["check", write_file(tmp_path, text), "--verbose"])
    assert code == 0
    printed = capsys.readouterr().out
    assert "property-test (test): available" in printed
    assert "2 facts: 2 tested" in printed


def test_cli_without_a_verb_prints_help(capsys) -> None:
    assert cli.main([]) == 0
    assert "check" in capsys.readouterr().out


def test_checking_a_file_does_not_accumulate_its_objects(tmp_path) -> None:
    """A process that checks many files must not keep every one of them.

    The decorators register into one process-wide registry, so a check has to
    scope itself to the objects its own import made and then let them go.
    """
    from lanky.plugins import registry

    path = write_file(tmp_path)
    check_path(path)
    after_one = len(registry.objects)
    check_path(path)
    assert len(registry.objects) == after_one


def test_an_imported_file_does_not_stay_in_sys_modules(tmp_path) -> None:
    """Two files with one basename would otherwise share a module entry."""
    import sys

    check_path(write_file(tmp_path))
    assert not [name for name in sys.modules if name.startswith("lanky_checked_")]


@pytest.mark.parametrize("lean", ["as installed", "disabled"])
def test_subtraction_over_nat_is_refuted_with_or_without_lean(
    tmp_path, monkeypatch, capsys, lean
) -> None:
    """#6: ``n - 1 >= 0`` has one verdict and one exit code on every machine.

    Lean used to prove it, because its ``Nat`` subtraction truncates, while
    the property tester refuted it at ``n = 0``; the check exited 0 where Lean
    was installed and 1 where it was not, and this test accepted either. Every
    oracle reads the statement over the integers now, so there is no semantics
    note, the fact is refuted, and ``lanky check`` exits 1, with Lean and
    without it. On a machine with Lean both parameters run.
    """
    if lean == "disabled":
        monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    path = tmp_path / "truncated.py"
    path.write_text(
        "from __future__ import annotations\n\n"
        "from lanky import claim\n"
        "from lanky.prelude import Nat\n\n\n"
        "@claim\n"
        "def truncated(n: Nat) -> n - 1 >= 0:\n"
        '    """True where Nat subtraction truncates; false at n = 0 in integers."""\n',
        encoding="utf-8",
    )
    (fact,) = claims(check_path(path))
    assert "semantics" not in fact.provenance
    assert fact.status is Status.REFUTED
    assert fact.decided_by == "property-test"
    assert fact.provenance["counterexample"] == {"n": 0}
    assert cli.main(["check", str(path)]) == 1
    printed = capsys.readouterr().out
    assert "REFUTED truncated" in printed
    assert "SEMANTICS" not in printed


CLOSED = '''
"""Two claims Python answers on its own."""

from __future__ import annotations

from lanky import claim


@claim
def certainly() -> 1 == 1:
    """True, with no variable to draw and no hypothesis to satisfy."""


@claim
def impossible() -> 1 == 2:
    """False, and nothing in the file says otherwise."""
'''


def test_cli_exits_one_on_a_false_closed_claim(tmp_path, capsys) -> None:
    """The shortest false theorem there is used to leave the check green.

    ``1 == 2`` is answered by Python while the annotation is evaluated, so the
    term is a ``bool``. The property oracle declined anything that was not a
    pymbolic node and Lean has no proof of a false statement, so the row read
    ``assumed`` and ``lanky check`` exited 0.
    """
    path = tmp_path / "closed.py"
    path.write_text(CLOSED, encoding="utf-8")
    out_json = tmp_path / "ledger.json"
    code = cli.main(["check", str(path), "--json", str(out_json)])
    printed = capsys.readouterr().out
    assert code == 1
    assert "REFUTED impossible" in printed
    # the reason is what explains it; the empty witness said nothing, and is
    # left out of the terminal while the JSON keeps it
    block = printed.split("REFUTED impossible", 1)[1].splitlines()[1:]
    assert block == [
        "  the statement is the constant False: it binds no variable and assumes "
        "nothing, so there is no assignment to blame and nothing that could make "
        "it true"
    ]
    assert "counterexample" not in printed
    (entry,) = [
        entry for entry in claims(json.loads(out_json.read_text(encoding="utf-8")))
        if entry["owner"] == "impossible"
    ]
    assert entry["provenance"]["counterexample"] == {}
    assert "constant False" in entry["provenance"]["reason"]


def test_a_true_closed_claim_is_tested_rather_than_assumed(tmp_path, monkeypatch) -> None:
    """The other side of it, with Lean out of the way so the decider is fixed."""
    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    path = tmp_path / "closed.py"
    path.write_text(CLOSED.split("@claim\ndef impossible")[0], encoding="utf-8")
    ledger = check_path(path)
    (fact,) = claims(ledger)
    assert fact.status is Status.TESTED
    assert fact.decided_by == "property-test"


def test_a_division_by_zero_is_a_gap_the_ledger_records(tmp_path) -> None:
    """``n // 0 == 0`` is a Lean theorem and a Python ZeroDivisionError.

    Whatever establishes it, the note has to be in the provenance and the
    sampled reading has to have been tried: with Lean the fact is proved and
    the cross-check records that the Python reading could not be run, without
    Lean the tester declines the draws and the row stays assumed.
    """
    from lanky.semantics import DIVISION_BY_ZERO

    path = tmp_path / "divzero.py"
    path.write_text(
        "from __future__ import annotations\n\n"
        "from lanky import claim\n"
        "from lanky.prelude import Nat\n\n\n"
        "@claim\n"
        "def div_zero(n: Nat) -> n // 0 == 0:\n"
        '    """Total in Lean, undefined in Python."""\n',
        encoding="utf-8",
    )
    ledger = check_path(path)
    (fact,) = claims(ledger)
    assert DIVISION_BY_ZERO in fact.provenance["semantics"]
    assert fact.status is not Status.REFUTED
    if fact.status is Status.ASSUMED:
        assert "zero" in fact.provenance["untested"]
    else:
        assert fact.status is Status.PROVED
        assert "zero" in fact.provenance["semantics_undecided"]


def test_an_axiom_records_its_division_by_zero_gap_too(tmp_path, capsys) -> None:
    """An axiom is sampled for a counterexample, and the gap is where sampling is blind.

    It used to skip the note: an axiom went to its own examination before the
    gaps were read, so ``n // m`` with ``m`` possibly zero left nothing in the
    provenance, and a reader could not tell that some draws were never
    answered. The note is in the provenance and the verbose output, and the
    axiom stays ``assumed``.
    """
    from lanky.semantics import DIVISION_BY_ZERO

    path = tmp_path / "divaxiom.py"
    path.write_text(
        "from __future__ import annotations\n\n"
        "from lanky import claim\n"
        "from lanky.prelude import Nat\n\n\n"
        '@claim(cite="the division algorithm")\n'
        "def divides(n: Nat, m: Nat) -> (n // m) * m + n % m == n:\n"
        '    """Floor division and remainder put a number back together."""\n',
        encoding="utf-8",
    )
    (fact,) = claims(check_path(path, verbose=True))
    assert fact.status is Status.ASSUMED
    assert fact.provenance["semantics"] == [DIVISION_BY_ZERO]
    assert f"  semantics: {DIVISION_BY_ZERO}" in capsys.readouterr().out.splitlines()


def test_an_application_outside_its_domain_is_never_proved(tmp_path, capsys) -> None:
    """A family applied past its own domain must not come back ``proved``.

    Lean sees a total ``Nat -> Nat`` once the family is erased, so the claim is
    a tautology there; the statement lanky wrote has no value at that point at
    all. The printer declines it, the tester cannot answer it either, and the
    ledger says assumed and why rather than proved.
    """
    path = tmp_path / "outside.py"
    path.write_text(
        "from __future__ import annotations\n\n"
        "from lanky import claim\n"
        "from lanky.prelude import Fin, Fn, Nat\n\n\n"
        "@claim\n"
        "def outside(n: Nat, f: Fn[Fin[n], Nat]) -> f(n) == f(n):\n"
        '    """One point past the domain f declares."""\n',
        encoding="utf-8",
    )
    assert cli.main(["check", str(path)]) == 0
    assert "assumed" in capsys.readouterr().out
    (fact,) = claims(check_path(path))
    assert fact.status is Status.ASSUMED
    assert fact.status is not Status.PROVED
    assert "outside the domain" in fact.provenance["untested"]


def test_a_file_that_does_not_exist_is_a_mistake_in_the_command(capsys) -> None:
    assert cli.main(["check", "/no/such/file.py"]) == 2
    assert "no such file" in capsys.readouterr().out


def test_a_missing_file_the_checked_file_opens_is_the_file_failing(tmp_path, capsys) -> None:
    """A ``FileNotFoundError`` raised inside the file is the file's, not the command's.

    The command-error branch used to catch every ``FileNotFoundError`` out of
    ``check_path``, so a file that exists and opens a data file that does not
    was reported as missing itself, with exit code 2 and no traceback.
    """
    path = tmp_path / "reads_data.py"
    path.write_text(
        "from __future__ import annotations\n\n"
        "from pathlib import Path\n\n"
        "DATA = (Path(__file__).parent / 'missing-data.json').read_text()\n",
        encoding="utf-8",
    )
    assert cli.main(["check", str(path)]) == 1
    printed = capsys.readouterr().out
    assert "no such file" not in printed
    assert "could not be imported" in printed
    assert "FileNotFoundError" in printed
    assert "missing-data.json" in printed


@pytest.mark.parametrize(
    ("name", "decorator", "fix"),
    [
        ("theorem", "@theorem", "@claim"),
        ("axiom", '@axiom(cite="Ahlfors 1979, ch. 5")', '@claim(cite="Ahlfors 1979, ch. 5")'),
    ],
)
def test_removed_decorators_report_their_use_and_check_the_next_file(
    tmp_path, capsys, name, decorator, fix
) -> None:
    old = tmp_path / "old_claims.py"
    old.write_text(f"from lanky import {name}\n\n{decorator}\ndef old(): pass\n", encoding="utf-8")
    importing = tmp_path / "imports_old.py"
    importing.write_text("import old_claims\n", encoding="utf-8")
    good = tmp_path / "good.py"
    good.write_text(
        "from __future__ import annotations\nfrom lanky import claim\n"
        "from lanky.prelude import Nat\n@claim(cite='next file')\n"
        "def next_claim(n: Nat) -> n == n: pass\n",
        encoding="utf-8",
    )

    assert cli.main(["check", str(importing), str(good)]) == 1
    output = capsys.readouterr().out
    assert "REFUSED old_claims.py:3:" in output
    assert f"\n  {decorator}\n" in output
    assert f"  @{name} is lanky 0.5's word" in output
    assert f"  Fix: {fix}\n" in output
    assert "Traceback" not in output
    assert "CITED next_claim" in output


def test_a_file_that_raises_on_import_fails_the_check(tmp_path, capsys) -> None:
    """A file that does not import is a broken claim, not a clean ledger."""
    from lanky.plugins import registry

    path = tmp_path / "boom.py"
    path.write_text(
        "from __future__ import annotations\n\n"
        "from lanky import claim\n"
        "from lanky.prelude import Nat\n\n\n"
        "@claim\n"
        "def fine(n: Nat) -> n + 0 == n:\n"
        '    """Registered before the file blows up."""\n\n\n'
        "raise RuntimeError('boom')\n",
        encoding="utf-8",
    )
    before = len(registry.objects)
    assert cli.main(["check", str(path)]) == 1
    printed = capsys.readouterr().out
    assert "could not be imported" in printed
    assert "RuntimeError: boom" in printed
    # whatever the file managed to register is released again
    assert len(registry.objects) == before


def test_an_oracle_whose_availability_probe_raises_does_not_stop_the_check(
    tmp_path, monkeypatch, capsys
) -> None:
    """One broken optional oracle costs itself, not the check.

    The probe used to raise straight out of ``establish`` and ``oracle_lines``,
    so ``lanky check`` reported the checked file as unimportable and the
    weaker oracles never ran.
    """
    from lanky.plugins import registry

    class BrokenProbe:
        name = "broken-probe"

        def trust_class(self) -> str:
            return "decision-procedure"

        def availability(self) -> tuple[bool, str]:
            raise ImportError("libdemo.so: cannot open shared object file")

        def can_establish(self, fact, /) -> bool:
            return True

        def establish(self, fact, /):
            raise AssertionError("an unavailable oracle is never asked")

    # load everything first, so that nothing registered during the test is
    # lost when the patched list is put back
    registry.load_entry_points()
    monkeypatch.setattr(registry, "oracles", [*registry.oracles, BrokenProbe()])

    ledger = check_path(write_file(tmp_path))
    assert [fact.status for fact in claims(ledger)] == [Status.TESTED, Status.REFUTED]
    (line,) = [line for line in oracle_lines() if line.startswith("broken-probe ")]
    assert line.startswith(
        "broken-probe (decision-procedure): unavailable: its availability check raised "
        "ImportError: libdemo.so"
    )

    assert cli.main(["check", write_file(tmp_path), "--verbose"]) == 1
    printed = capsys.readouterr().out
    assert "could not be imported" not in printed
    assert "REFUTED false_claim" in printed


class _Notes:
    """A prover that hands back what it was handed, with why it did not prove it."""

    name = "prover"

    def trust_class(self) -> str:
        return "kernel"

    def can_establish(self, fact, /) -> bool:
        return fact.kind == "cast"

    def establish(self, fact, /):
        return fact.with_status(fact.status, prover_reason="found no proof")


class _Checker:
    """The plugin's own checker, which decides its casts again."""

    name = "checker"

    def __init__(self) -> None:
        self.asked = 0

    def trust_class(self) -> str:
        return "decision-procedure"

    def can_establish(self, fact, /) -> bool:
        return fact.kind == "cast"

    def establish(self, fact, /):
        self.asked += 1
        return fact.with_status(Status.DECIDED, self.name)


def test_a_fact_handed_over_settled_is_not_settled_by_an_oracle_that_leaves_it(
    monkeypatch,
) -> None:
    """loopty hands over casts isl decided as each step was taken (loopty #191).

    A prover that gives one back as it came, with a note on why it did not
    prove it, used to count as having settled it: the row's trust class was
    the prover's, and the plugin's own checker was never asked again. Now the
    walk goes on, and the fact keeps its checker's status with the note.
    """
    from lanky.check import establish
    from lanky.plugins import registry

    checker = _Checker()
    registry.load_entry_points()
    monkeypatch.setattr(registry, "oracles", [_Notes(), checker])
    handed = Fact(
        id="cast:kernel@1:[c].tile",
        kind="cast",
        statement="the order after tile(t,i,8,8) runs every dependence forward",
        term=Var("cast"),
        status=Status.DECIDED,
        decided_by="checker",
        where="kernel.py:1",
        owner="kernel",
    )
    fact = establish(handed)
    assert fact.status is Status.DECIDED
    assert fact.decided_by == "checker"
    assert fact.provenance["trust_class"] == "decision-procedure"
    assert fact.provenance["prover_reason"] == "found no proof"
    assert checker.asked == 1

    # an oracle that proves it settles it, as before
    class _Proves(_Notes):
        def establish(self, fact, /):
            return fact.with_status(Status.PROVED, self.name)

    monkeypatch.setattr(registry, "oracles", [_Proves(), checker])
    fact = establish(handed)
    assert fact.status is Status.PROVED and fact.decided_by == "prover"
    assert fact.provenance["trust_class"] == "kernel"
    assert checker.asked == 1


HELPER = '''
"""A claim that lives in a module the checked file imports."""

from __future__ import annotations

from lanky import claim
from lanky.prelude import Nat


@claim
def helper_claim(n: Nat) -> n + 0 == n:
    """Collected when the file that imports this module is checked."""
'''


def _neighbourhood(tmp_path, neighbour: str) -> tuple:
    """A project holding FILE, importing a claim from a module next to it."""
    project = tmp_path / "project"
    project.mkdir()
    helper = project / f"{neighbour}.py"
    helper.write_text(HELPER, encoding="utf-8")
    main = project / "main_claims.py"
    main.write_text(
        FILE.replace(
            "from lanky.prelude import Fin, Nat\n",
            f"from lanky.prelude import Fin, Nat\nfrom {neighbour} import helper_claim\n",
        ),
        encoding="utf-8",
    )
    return main, helper


def test_a_claim_imported_from_a_neighbour_is_not_collected(tmp_path) -> None:
    """A check collects the claims the file defines, and none that it imports.

    Python imports a module once per process, so collecting whatever an
    import happened to register made the neighbour's theorem part of the
    first check of the file and missing from the second. Ownership is now
    read off where each object was defined, so every check of the file agrees,
    and the neighbour is left imported like any other module. Its claim is
    checked by checking its file, which finds it even though the module is
    cached.
    """
    import sys

    neighbour = "lanky_test_neighbour_claims"
    main, helper = _neighbourhood(tmp_path, neighbour)
    try:
        first = [fact.owner for fact in claims(check_path(main))]
        cached = sys.modules[neighbour]
        second = [fact.owner for fact in claims(check_path(main))]
        assert first == ["true_claim", "false_claim"]
        assert second == first
        assert sys.modules[neighbour] is cached
        assert [fact.owner for fact in claims(check_path(helper))] == ["helper_claim"]
    finally:
        sys.modules.pop(neighbour, None)


def test_a_neighbour_imported_before_the_check_changes_nothing(tmp_path, monkeypatch) -> None:
    """Import order is not ownership: a neighbour that runs nothing now is no different."""
    import importlib
    import sys

    from lanky.plugins import registry

    neighbour = "lanky_test_early_neighbour"
    main, _helper = _neighbourhood(tmp_path, neighbour)
    monkeypatch.syspath_prepend(str(main.parent))
    try:
        with registry.collecting():
            importlib.import_module(neighbour)
        assert [fact.owner for fact in claims(check_path(main))] == ["true_claim", "false_claim"]
    finally:
        sys.modules.pop(neighbour, None)


def test_the_cli_checks_a_neighbour_when_it_is_listed(tmp_path, monkeypatch, capsys) -> None:
    """``lanky check main.py helper.py`` is how two files are checked together.

    Each file gets its own ledger under a heading, and each claim is checked
    once: the helper's theorem under the helper, whichever order the files
    are listed in. ``--json`` writes one list of both files' facts.
    """
    import sys

    # Lean proves the helper's claim where it is installed; which oracle takes
    # it is not what this is about, and the counts below are the tester's.
    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    neighbour = "lanky_test_listed_neighbour"
    main, helper = _neighbourhood(tmp_path, neighbour)
    out_json = tmp_path / "ledger.json"
    try:
        for files in ([main, helper], [helper, main]):
            code = cli.main(["check", *map(str, files), "--json", str(out_json)])
            printed = capsys.readouterr().out
            assert code == 1  # false_claim
            assert printed.startswith(f"==> {files[0]} <==\n")
            assert f"\n\n==> {files[1]} <==\n" in printed
            # the claim's row and its reading's, under the helper's heading (the
            # WITHOUT LEAN line under it names the claim too)
            assert printed.count("  helper_claim  ") == 2
            assert "4 facts: 1 refuted, 3 tested" in printed
            assert "2 facts: 2 tested" in printed
            data = claims(json.loads(out_json.read_text(encoding="utf-8")))
            assert sorted(entry["owner"] for entry in data) == [
                "false_claim",
                "helper_claim",
                "true_claim",
            ]
    finally:
        sys.modules.pop(neighbour, None)


def test_the_cli_checks_nothing_when_one_of_several_files_is_missing(tmp_path, capsys) -> None:
    path = write_file(tmp_path)
    assert cli.main(["check", path, str(tmp_path / "absent.py")]) == 2
    printed = capsys.readouterr().out
    assert printed == f"lanky check: no such file: {tmp_path / 'absent.py'}\n"


def test_a_file_that_does_not_import_does_not_stop_the_others(tmp_path, capsys) -> None:
    broken = tmp_path / "broken.py"
    broken.write_text("raise RuntimeError('boom')\n", encoding="utf-8")
    assert cli.main(["check", str(broken), write_file(tmp_path)]) == 1
    printed = capsys.readouterr().out
    assert "could not be imported" in printed
    assert "REFUTED false_claim" in printed


def test_the_check_verb_reads_a_namespace_with_one_file(tmp_path, capsys) -> None:
    """``loopty check`` builds a namespace with ``file`` and hands it to the verb."""
    import argparse

    text = FILE.split("@claim\ndef false_claim")[0]
    namespace = argparse.Namespace(file=write_file(tmp_path, text), json=None, verbose=False)
    assert cli.CheckVerb().run(namespace) == 0
    printed = capsys.readouterr().out
    assert "==>" not in printed
    assert "2 facts: 2 tested" in printed


PLAIN = """
from lanky.plugins import registry


class Plain:
    def __init__(self, label, path=None):
        self.label = label
        self.path = path
        registry.register_object(self)


Plain("here", __file__)
Plain("elsewhere", "/nowhere/else.py")
Plain("unrecorded")
"""


def test_an_object_with_no_function_is_placed_by_the_path_its_fact_records(
    tmp_path, monkeypatch
) -> None:
    """A plugin's object that wraps no function is placed by its facts.

    A fact recording another file is not this file's claim; one recording no
    path at all is kept, because nothing says it was written anywhere else and
    a claim the ledger drops is a claim nobody sees.
    """
    from lanky.ledger import Fact
    from lanky.plugins import registry

    class PlainTheory:
        name = "plain"

        def facts(self, obj, /):
            if type(obj).__name__ != "Plain":
                return ()
            provenance = {"path": obj.path} if obj.path else {}
            return (
                Fact(
                    id=f"plain:{obj.label}",
                    kind="plain",
                    statement=obj.label,
                    provenance=provenance,
                    owner=obj.label,
                ),
            )

    registry.load_entry_points()
    monkeypatch.setattr(registry, "theories", [*registry.theories, PlainTheory()])
    path = tmp_path / "plain.py"
    path.write_text(PLAIN, encoding="utf-8")
    assert [fact.owner for fact in claims(check_path(path))] == ["here", "unrecorded"]


def _package(tmp_path, name: str, init: str = "") -> tuple:
    """``project/<name>/`` with a helper, a module using it, and a subpackage."""
    root = tmp_path / "project" / name
    (root / "sub").mkdir(parents=True)
    (root / "__init__.py").write_text(init, encoding="utf-8")
    (root / "helpers.py").write_text(HELPER + "\nVALUE = 2\n", encoding="utf-8")
    (root / "sub" / "__init__.py").write_text("", encoding="utf-8")
    header = (
        "from __future__ import annotations\n\n"
        "from lanky import claim\n"
        "from lanky.prelude import Nat\n"
    )
    mod = root / "mod.py"
    mod.write_text(
        header
        + "\nfrom . import helpers\nfrom .helpers import VALUE, helper_claim  # noqa: F401\n\n\n"
        "@claim\ndef mod_claim(n: Nat) -> n * helpers.VALUE == n + n:\n"
        '    """Uses what a relative import brought in."""\n',
        encoding="utf-8",
    )
    deep = root / "sub" / "deep.py"
    deep.write_text(
        header + "\nfrom ..helpers import VALUE\n\n\n"
        "@claim\ndef deep_claim(n: Nat) -> n + VALUE > n:\n"
        '    """Two levels down."""\n',
        encoding="utf-8",
    )
    return mod, deep


def test_a_file_inside_a_package_can_import_relatively(tmp_path) -> None:
    """``from .helpers import ...`` in ``pkg/mod.py`` works under ``lanky check``.

    The file was loaded as a top-level module with an empty ``__package__``,
    so a relative import failed with "attempted relative import with no known
    parent package" and the check reported an import failure. The module
    keeps its own name and is given its package; ``__spec__.parent`` agrees
    with ``__package__``, so the import system does not warn about the pair.
    """
    import sys
    import warnings

    from lanky.check import import_path
    from lanky.plugins import registry

    name = "lanky_test_pkg"
    mod, deep = _package(tmp_path, name)
    path_before = list(sys.path)
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="__package__ != __spec__")
            assert [fact.owner for fact in claims(check_path(mod))] == ["mod_claim"]
            assert [fact.owner for fact in claims(check_path(deep))] == ["deep_claim"]
            with registry.collecting():
                module = import_path(mod)
                deeper = import_path(deep)
        assert module.__name__ == "lanky_checked_mod"
        assert module.__package__ == module.__spec__.parent == name
        assert deeper.__package__ == deeper.__spec__.parent == f"{name}.sub"
        assert sys.path == path_before
        assert f"{name}.helpers" in sys.modules
    finally:
        for key in [key for key in sys.modules if key.split(".")[0] == name]:
            sys.modules.pop(key, None)


def test_a_package_that_imports_the_checked_file_does_not_double_its_claims(tmp_path) -> None:
    """The package's own copy of the checked file is not this check's.

    When ``pkg/__init__.py`` imports ``pkg.mod`` and the checked ``pkg/mod.py``
    imports relatively, the first check runs the file twice, once as the
    package's submodule and once under the check's own name, and both copies
    register the same theorem from the same file. Only the copy the check
    executed is collected, so the first ledger is the second one.
    """
    import sys

    name = "lanky_test_pkg_imports_mod"
    mod, _deep = _package(tmp_path, name, init="from . import mod  # noqa: F401\n")
    try:
        first = [fact.owner for fact in claims(check_path(mod))]
        assert f"{name}.mod" in sys.modules
        second = [fact.owner for fact in claims(check_path(mod))]
        assert first == second == ["mod_claim"]
    finally:
        for key in [key for key in sys.modules if key.split(".")[0] == name]:
            sys.modules.pop(key, None)


def test_a_package_init_is_checked_in_its_own_package(tmp_path) -> None:
    """``pkg/__init__.py`` resolves ``.helpers`` in ``pkg``, and its claim is collected once.

    Its relative import imports ``pkg``, which runs the same ``__init__.py``
    again under the package's name; that copy's theorem is not this check's.
    """
    import sys

    name = "lanky_test_pkg_init"
    init = (
        "from __future__ import annotations\n\n"
        "from lanky import claim\n"
        "from lanky.prelude import Nat\n\n"
        "from .helpers import VALUE\n\n\n"
        "@claim\n"
        "def init_claim(n: Nat) -> n + VALUE > n:\n"
        '    """Written in the package itself."""\n'
    )
    mod, _deep = _package(tmp_path, name, init=init)
    try:
        first = [fact.owner for fact in claims(check_path(mod.parent / "__init__.py"))]
        assert name in sys.modules
        second = [fact.owner for fact in claims(check_path(mod.parent / "__init__.py"))]
        assert first == second == ["init_claim"]
    finally:
        for key in [key for key in sys.modules if key.split(".")[0] == name]:
            sys.modules.pop(key, None)


def test_a_package_of_the_same_name_from_another_tree_is_refused(tmp_path) -> None:
    """``check_path`` must not check ``b/pkg/mod.py`` with ``a/pkg/mod.py``'s modules.

    The first file's relative import leaves ``pkg`` and ``pkg.helpers`` in
    ``sys.modules``, and a relative import resolves through that cache before
    it looks at ``sys.path``, so the second file's ``from . import helpers``
    was answered by the first tree. In one process the second file is refused
    instead, with the reason, and the first tree's package can still be
    checked again.
    """
    import sys

    name = "lanky_test_twin"
    first, _deep = _package(tmp_path / "a", name)
    second, _deep = _package(tmp_path / "b", name)
    try:
        assert [fact.owner for fact in claims(check_path(first))] == ["mod_claim"]
        with pytest.raises(ImportError) as refusal:
            check_path(second)
        assert str(refusal.value).startswith(
            f"{second.resolve()} sits in the package {name!r}, but "
            f"{name!r} is already imported from {first.parent.resolve()} in this process"
        )
        assert [fact.owner for fact in claims(check_path(first))] == ["mod_claim"]
    finally:
        for key in [key for key in sys.modules if key.split(".")[0] == name]:
            sys.modules.pop(key, None)


def test_the_cli_checks_twin_packages_in_processes_of_their_own(
    tmp_path, monkeypatch, capsys
) -> None:
    """``lanky check b/pkg/mod.py a/pkg/mod.py`` checks each file in its own tree.

    The command used to check both in one process, where the second was
    refused (see above) and the check failed on a file that is fine. The two
    have different source roots, so each is now checked in a child process of
    its own, and neither sees the other's package, nor the one this process
    imported before the command ran.
    """
    import sys

    # The two ledgers are found by their summaries, which read "1 proved"
    # rather than "1 tested" where Lean is installed.
    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    name = "lanky_test_twin_cli"
    first, _deep = _package(tmp_path / "a", name)
    second, _deep = _package(tmp_path / "b", name)
    try:
        assert [fact.owner for fact in claims(check_path(first))] == ["mod_claim"]
        assert cli.main(["check", str(second), str(first)]) == 0
        printed = capsys.readouterr().out
        assert "could not be imported" not in printed
        assert printed.startswith(f"==> {second} <==\n")
        assert f"\n\n==> {first} <==\n" in printed
        assert printed.count("2 facts: 2 tested") == 2
    finally:
        for key in [key for key in sys.modules if key.split(".")[0] == name]:
            sys.modules.pop(key, None)


# {{{ files from several source roots

ROOTS_HELPER = "lanky_test_roots_helpers"

ROOTED = f'''
"""A claim about the helper module in this file's directory."""

from __future__ import annotations

import os
import sys

import {ROOTS_HELPER} as helpers

from lanky import claim
from lanky.prelude import Nat

print("imported in process", os.getpid())
print("a line on stderr", file=sys.stderr)


@claim
def own_helper(n: Nat) -> n * helpers.VALUE == VALUE * n:
    """True of the helper next to this file, and of no other."""
'''


def _rooted(directory, value: int, name: str = "claims"):
    """``directory/<name>.py``, claiming that the helper beside it holds ``value``.

    Every directory's helper has the one module name, so a file checked with
    another directory's helper has its claim refuted at ``n = 1``.
    """
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{ROOTS_HELPER}.py").write_text(f"VALUE = {value}\n", encoding="utf-8")
    path = directory / f"{name}.py"
    path.write_text(ROOTED.replace("== VALUE * n", f"== {value} * n"), encoding="utf-8")
    return path


def _pids(printed: str) -> list[int]:
    """The process ids the checked files printed, in the order they printed them."""
    return [
        int(line.rsplit(" ", 1)[1])
        for line in printed.splitlines()
        if line.startswith("imported in process ")
    ]


def test_source_roots_are_the_directories_a_check_puts_on_sys_path(tmp_path) -> None:
    from lanky.check import source_roots

    plain = _rooted(tmp_path / "plain", 1)
    mod, deep = _package(tmp_path, "lanky_test_roots_pkg")
    project = (tmp_path / "project").resolve()
    assert source_roots(plain) == (plain.parent.resolve(),)
    assert source_roots(mod) == (mod.parent.resolve(), project)
    assert source_roots(deep) == (deep.parent.resolve(), project)
    assert source_roots(mod.parent / "helpers.py") == source_roots(mod)


def test_files_from_two_roots_are_checked_against_their_own_helpers(
    tmp_path, monkeypatch, capsys
) -> None:
    """The reproduction of #9: each directory's ``claims.py`` imports its own ``helpers``.

    Checked one after another in one process, the second file's import found
    the first directory's module in ``sys.modules``, and its claim was
    refuted against code it does not contain, whichever order the files were
    listed in. Each root is now checked in a process of its own, so both
    claims are tested, and ``--json`` holds both files' facts, in the order
    their ledgers were printed.
    """
    import sys
    from pathlib import Path

    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    first = _rooted(tmp_path / "a", 1)
    second = _rooted(tmp_path / "b", 2)
    out_json = tmp_path / "ledger.json"
    try:
        for files in ([first, second], [second, first]):
            code = cli.main(["check", *map(str, files), "--json", str(out_json)])
            captured = capsys.readouterr()
            assert "REFUTED" not in captured.out
            assert code == 0
            assert captured.out.startswith(f"==> {files[0]} <==\n")
            assert f"\n\n==> {files[1]} <==\n" in captured.out
            assert captured.out.count("2 facts: 2 tested") == 2
            assert captured.err.count("a line on stderr\n") == 2
            data = json.loads(out_json.read_text(encoding="utf-8"))
            assert [(entry["owner"], entry["status"]) for entry in claims(data)] == [
                ("own_helper", "tested"),
                ("own_helper", "tested"),
            ]
            assert [Path(entry["provenance"]["path"]) for entry in claims(data)] == [
                files[0].resolve(),
                files[1].resolve(),
            ]
        assert ROOTS_HELPER not in sys.modules
    finally:
        sys.modules.pop(ROOTS_HELPER, None)


def test_each_root_is_checked_in_one_process_of_its_own(tmp_path, monkeypatch, capsys) -> None:
    """One child process per distinct source root, and the ledgers printed root by root.

    ``a/x.py b/y.py a/z.py`` starts two processes, one for ``a`` and one for
    ``b``, neither of them this one; ``a``'s files share theirs and are
    printed first, in the order they were listed. The oracles are listed once,
    by this process, and each child prints its facts as it collects them.
    """
    import os
    import sys

    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    x = _rooted(tmp_path / "a", 1, "x")
    y = _rooted(tmp_path / "b", 2, "y")
    z = _rooted(tmp_path / "a", 1, "z")
    try:
        assert cli.main(["check", str(x), str(y), str(z), "--verbose"]) == 0
        printed = capsys.readouterr().out
        headings = [line for line in printed.splitlines() if line.startswith("==> ")]
        assert headings == [f"==> {x} <==", f"==> {z} <==", f"==> {y} <=="]
        pids = _pids(printed)
        assert len(pids) == 3
        assert pids[0] == pids[1] != pids[2]
        assert os.getpid() not in pids
        assert printed.count("property-test (test): available") == 1
        assert printed.count(" own_helper: n : Nat |- ") == 3
    finally:
        sys.modules.pop(ROOTS_HELPER, None)


LONG_CLAIM = '''
from __future__ import annotations

from lanky import claim
from lanky.prelude import Nat


@claim
def reordered(a: Nat, b: Nat, c: Nat) -> a + b + c == c + b + a:
    """Fits a line of 100 characters, and not one of 40."""
'''


def test_a_childs_ledger_fits_the_terminal_its_parent_prints_to(
    tmp_path, monkeypatch, capsys
) -> None:
    """A child prints to a pipe, and still sizes its table to the parent's terminal.

    At 100 characters the theorem is one line; in a terminal 20 columns wide
    the statement column is its narrowest, 40, and the theorem goes a part
    to a line, in each root's ledger.
    """
    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    monkeypatch.setattr(cli, "terminal_columns", lambda: 20)
    files = []
    for root in ("a", "b"):
        (tmp_path / root).mkdir()
        files.append(tmp_path / root / "long.py")
        files[-1].write_text(LONG_CLAIM, encoding="utf-8")
    assert cli.main(["check", *map(str, files)]) == 0
    lines = [line.strip() for line in capsys.readouterr().out.splitlines()]
    assert lines.count("|- a + b + c == c + b + a") == 2
    whole = "a : Nat, b : Nat, c : Nat |- a + b + c == c + b + a"
    assert not any(line.endswith(whole) for line in lines)


def test_files_of_one_root_are_checked_in_this_process(tmp_path, monkeypatch, capsys) -> None:
    """Files that share their roots are checked as they always were: here, one after another."""
    import os
    import sys

    def refuse(_spec_path):
        raise AssertionError("no child process is started for a single root")

    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    monkeypatch.setattr(cli, "_start_child", refuse)
    x = _rooted(tmp_path / "a", 1, "x")
    z = _rooted(tmp_path / "a", 1, "z")
    try:
        assert cli.main(["check", str(x), str(z)]) == 0
        printed = capsys.readouterr().out
        assert _pids(printed) == [os.getpid(), os.getpid()]
        assert printed.count("2 facts: 2 tested") == 2
        assert sys.modules[ROOTS_HELPER].VALUE == 1  # imported here, and still imported
    finally:
        sys.modules.pop(ROOTS_HELPER, None)


def test_a_root_whose_process_stops_is_reported_and_the_others_checked(
    tmp_path, monkeypatch, capsys
) -> None:
    """A checked file that ends its process fails the check, with a line, and stops nothing else.

    ``sys.exit`` while the file is imported used to end ``lanky check`` itself,
    with the file's exit code and without the files after it. With several
    roots it ends the child checking its root, before that child reports, and
    the command says so and goes on to the next root.
    """
    import sys

    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    stops = tmp_path / "a" / "stops.py"
    stops.parent.mkdir()
    stops.write_text("raise SystemExit(3)\n", encoding="utf-8")
    good = _rooted(tmp_path / "b", 2)
    try:
        assert cli.main(["check", str(stops), str(good)]) == 1
        printed = capsys.readouterr().out
        assert (
            f"lanky check: the process checking {stops} stopped with exit code 3 "
            "before it reported\n"
        ) in printed
        assert printed.count("2 facts: 2 tested") == 1
    finally:
        sys.modules.pop(ROOTS_HELPER, None)


def test_a_root_whose_process_cannot_start_is_reported(tmp_path, monkeypatch, capsys) -> None:
    """A child that cannot be started fails the check with a line, and the next root is tried."""
    import sys

    started = []
    start = cli._start_child

    def start_all_but_the_first(spec_path):
        started.append(spec_path)
        if len(started) == 1:
            raise OSError("no processes left")
        return start(spec_path)

    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    monkeypatch.setattr(cli, "_start_child", start_all_but_the_first)
    first = _rooted(tmp_path / "a", 1)
    second = _rooted(tmp_path / "b", 2)
    try:
        assert cli.main(["check", str(first), str(second)]) == 1
        printed = capsys.readouterr().out
        assert printed.startswith(
            f"lanky check: could not start a process to check {first}: no processes left\n\n"
            f"==> {second} <==\n"
        )
        assert printed.count("2 facts: 2 tested") == 1
        assert len(started) == 2
    finally:
        sys.modules.pop(ROOTS_HELPER, None)


def test_a_childs_output_is_copied_as_text_whatever_its_bytes() -> None:
    """A byte that is not UTF-8 is copied as its escape, and line endings as they came."""
    import io

    sink = io.StringIO()
    cli._copy_lines(io.BytesIO(b"caf\xc3\xa9\n\xff\r\nlast"), sink)
    assert sink.getvalue() == "café\n\\xff\r\nlast"
    cli._copy_lines(io.BytesIO(b"nowhere\n"), None)  # drained, not written

    # A character the sink cannot encode is escaped too, rather than failing the write.
    ascii_sink = io.TextIOWrapper(io.BytesIO(), encoding="ascii", newline="")
    cli._copy_lines(io.BytesIO(b"caf\xc3\xa9\nplain\n"), ascii_sink)
    ascii_sink.flush()
    assert ascii_sink.buffer.getvalue() == b"caf\\xe9\nplain\n"


def test_exit_codes_and_json_merge_across_roots(tmp_path, monkeypatch, capsys) -> None:
    """Each root's verdict and facts come back to the one command, in the order printed.

    A refutation in one child fails the check as it would in one process, and
    so does a file another child could not import; a root that passes changes
    neither. ``--json`` holds the facts of the files that imported, and each
    is what a check of that file alone writes.
    """
    import sys

    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    good = _rooted(tmp_path / "good", 1)
    bad = _rooted(tmp_path / "bad", 1)
    (bad.parent / f"{ROOTS_HELPER}.py").write_text("VALUE = 3\n", encoding="utf-8")
    broken = tmp_path / "broken" / "claims.py"
    broken.parent.mkdir()
    broken.write_text("def broken(:\n", encoding="utf-8")
    out_json = tmp_path / "ledger.json"
    alone = tmp_path / "alone.json"
    try:
        assert cli.main(["check", str(good), str(bad), str(broken), "--json", str(out_json)]) == 1
        printed = capsys.readouterr().out
        assert printed.count("2 facts: 2 tested") == 1
        assert printed.count("2 facts: 1 refuted, 1 tested") == 1
        assert "REFUTED own_helper at claims.py:" in printed
        assert f"lanky check: {broken} could not be imported" in printed
        assert "SyntaxError" in printed
        data = json.loads(out_json.read_text(encoding="utf-8"))
        assert [(entry["owner"], entry["status"]) for entry in claims(data)] == [
            ("own_helper", "tested"),
            ("own_helper", "refuted"),
        ]
        # each file's claim and its reading, in the order the ledgers were printed
        for file, entries in zip((good, bad), (data[:2], data[2:]), strict=True):
            sys.modules.pop(ROOTS_HELPER, None)
            cli.main(["check", str(file), "--json", str(alone)])
            assert json.loads(alone.read_text(encoding="utf-8")) == entries

        assert cli.main(["check", str(broken), str(good)]) == 1
        other = _rooted(tmp_path / "other", 2)
        assert cli.main(["check", str(good), str(other)]) == 0
    finally:
        sys.modules.pop(ROOTS_HELPER, None)


def test_a_child_may_print_what_this_process_cannot_encode(tmp_path, monkeypatch) -> None:
    """A checked file that prints a character this process's output refuses stops nothing.

    The child writes UTF-8 whatever the locale, and this process's output may
    be ASCII (``PYTHONIOENCODING=ascii``, say). Writing the line as it came
    raised ``UnicodeEncodeError`` here, which ended the whole command and left
    the next root unchecked; the character is escaped instead.
    """
    import io
    import sys

    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    accented = tmp_path / "a" / "accented.py"
    accented.parent.mkdir()
    accented.write_text("print('caf\\u00e9')\n", encoding="utf-8")
    good = _rooted(tmp_path / "b", 2)
    out = io.TextIOWrapper(io.BytesIO(), encoding="ascii", newline="")
    monkeypatch.setattr(sys, "stdout", out)
    try:
        assert cli.main(["check", str(accented), str(good)]) == 0
        out.flush()
        printed = out.buffer.getvalue().decode("ascii")
        assert "caf\\xe9\n" in printed
        assert printed.count("2 facts: 2 tested") == 1
    finally:
        sys.modules.pop(ROOTS_HELPER, None)


def _sleeper(script: str):
    """A Python child running ``script``, with both output streams piped here."""
    import subprocess
    import sys

    return subprocess.Popen(
        [sys.executable, "-c", script], stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )


def test_a_failing_stderr_does_not_stall_a_child(monkeypatch) -> None:
    """The thread copying standard error keeps reading when ``sys.stderr`` fails.

    It died at the first failed write, and a child writing more than a pipe
    holds to its standard error then blocked for good, while this process
    waited for its standard output to end.
    """
    import errno
    import io
    import sys
    import threading

    class Closed:
        encoding = "utf-8"

        def write(self, text):
            raise OSError(errno.EPIPE, "Broken pipe")

    out = io.StringIO()
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", Closed())
    child = _sleeper(
        "import sys\n"
        "for i in range(20000):\n"
        "    print('e' * 60, file=sys.stderr)\n"
        "print('done')\n"
    )
    returned = []
    follow = threading.Thread(target=lambda: returned.append(cli._follow(child)), daemon=True)
    follow.start()
    follow.join(timeout=30)
    if follow.is_alive():
        child.kill()
        follow.join(timeout=10)
        pytest.fail("the child blocked on its standard error")
    assert returned == [0]
    assert out.getvalue() == "done\n"


def test_a_copy_that_fails_kills_the_child(monkeypatch) -> None:
    """When this process cannot copy a child's output, the child is killed and reaped.

    It used to be left checking for no one, with this process waiting on it at
    the end of ``with``, whose closing of the standard error pipe blocks until
    the thread reading it sees the child's last line.
    """
    import sys
    import time

    class Closed:
        encoding = "utf-8"

        def write(self, text):
            raise BrokenPipeError(32, "Broken pipe")

    monkeypatch.setattr(sys, "stdout", Closed())
    child = _sleeper("import time\nprint('ready', flush=True)\ntime.sleep(30)\n")
    started = time.monotonic()
    with pytest.raises(BrokenPipeError):
        cli._follow(child)
    assert time.monotonic() - started < 20
    assert child.returncode is not None and child.returncode != 0


#: A child that says ``ready`` and then waits, with ``{handler}`` for ``SIGTERM``.
#:
#: The handler ``stop`` writes to the descriptor and leaves with ``os._exit``,
#: past ``sys.stdout``: ``print("ready", flush=True)`` runs the handlers of
#: signals that came while it wrote before it lets go of standard output, and
#: the parent sends ``SIGTERM`` as soon as it has read the line. On a loaded
#: machine the handler ran in there, and a ``print`` in it raised
#: ``RuntimeError: reentrant call``, so the child exited 1 (#149).
STOPPABLE = """\
import os
import signal
import time


def stop(*_):
    os.write(1, b"stopped\\n")
    os._exit(0)


signal.signal(signal.SIGTERM, {handler})
print("ready", flush=True)
time.sleep(30)
"""

#: Put before :data:`STOPPABLE`: standard output that sends this process
#: ``SIGTERM`` as soon as it has written, inside ``print``, which is where a
#: loaded machine delivered it now and then.
SIGNALLED_WHILE_PRINTING = """\
import io
import os
import signal
import sys


class Signalling(io.RawIOBase):
    def writable(self):
        return True

    def write(self, data):
        written = os.write(1, data)
        os.kill(os.getpid(), signal.SIGTERM)
        return written


sys.stdout = io.TextIOWrapper(io.BufferedWriter(Signalling()))
"""


@pytest.mark.skipif("sys.platform == 'win32'", reason="POSIX signals")
def test_the_stopped_child_ends_cleanly_when_sigterm_comes_while_it_prints() -> None:
    """The child of the next test exits 0 on ``SIGTERM``, wherever the signal finds it (#149).

    That test failed now and then on a loaded machine with the child's exit
    code 1, since its handler printed and the signal could come while
    ``print("ready")`` still held standard output. Here it comes there each
    time.
    """
    import subprocess
    import sys

    child = subprocess.run(
        [sys.executable, "-c", SIGNALLED_WHILE_PRINTING + STOPPABLE.format(handler="stop")],
        capture_output=True,
        timeout=60,
    )
    assert (child.returncode, child.stdout) == (0, b"ready\nstopped\n"), child.stderr


@pytest.mark.skipif("sys.platform == 'win32'", reason="POSIX signals")
@pytest.mark.parametrize(("handler", "returncode"), [("stop", 0), ("signal.SIG_IGN", -9)])
def test_an_interrupt_stops_the_child_with_sigterm_first(monkeypatch, handler, returncode) -> None:
    """An interrupt that reaches this process alone ends the child with ``SIGTERM`` first.

    The child was sent ``SIGKILL`` at once, which runs nothing in it, and a
    Lean REPL it had started went on with its attempt, since lean-interact
    starts the REPL in a session of its own; a child now kills its REPLs on
    ``SIGTERM``. One that has not ended a moment later, because a checked
    file ignores the signal, say, is still killed.

    The child that handles the signal is given a long grace, which it does
    not wait out, since on a loaded machine a second was not always enough
    for it to run its handler (#149); the one that ignores it, a second.
    """
    import io
    import sys

    monkeypatch.setattr(cli, "_STOP_GRACE", 60.0 if returncode == 0 else 1.0)
    out = io.StringIO()
    monkeypatch.setattr(sys, "stdout", out)
    child = _sleeper(STOPPABLE.format(handler=handler))
    assert child.stdout.readline() == b"ready\n"
    wait = child.wait
    interrupted = []

    def interrupt_once(timeout=None):
        if not interrupted:
            interrupted.append(True)
            raise KeyboardInterrupt
        return wait(timeout)

    monkeypatch.setattr(child, "wait", interrupt_once)
    with pytest.raises(KeyboardInterrupt):
        cli._follow(child)
    assert child.returncode == returncode
    if returncode == 0:
        assert out.getvalue() == "stopped\n"


#: A child of ``lanky check`` as far as its ``SIGTERM`` goes: the handler
#: :func:`lanky.cli._end_with_parent` installs, and a session whose server is
#: a process group of its own, as lean-interact starts the REPL. ``{extra}``
#: runs once all of that is in place.
TERMINATED = """\
import os, signal, subprocess, sys, time
from types import SimpleNamespace

from lanky import cli
from lanky.oracles import lean

repl = subprocess.Popen(
    [sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True
)
session = lean.LeanSession()
session.server = SimpleNamespace(_proc=repl)
lean._OPENED.add(session)
cli._end_with_parent(os.getppid())
print(repl.pid, flush=True)
{extra}
time.sleep(60)
"""

#: Linux sends the parent-death signal again each time the next thread the
#: child is attached to ends, and one can come while the REPLs are killed.
AGAIN = """\
kill = lean.kill_servers


def again():
    os.kill(os.getpid(), signal.SIGTERM)
    time.sleep(0.5)
    kill()


lean.kill_servers = again
"""

#: A process forked from the child, as ``multiprocessing`` forks one, ended by
#: ``SIGTERM`` as ``Pool.terminate`` ends its workers.
FORKED = """\
worker = os.fork()
if worker == 0:
    os.kill(os.getpid(), signal.SIGTERM)
    time.sleep(10)
    os._exit(0)
_, status = os.waitpid(worker, 0)
print(os.WTERMSIG(status) if os.WIFSIGNALED(status) else None, repl.poll(), flush=True)
repl.kill()
raise SystemExit(0)
"""


@pytest.mark.skipif("sys.platform == 'win32'", reason="POSIX signals")
def test_a_second_sigterm_does_not_end_the_child_before_its_repls(tmp_path) -> None:
    """#28: ``SIGTERM`` ends a child once its REPLs are killed, however many come.

    A command ended alone ends one thread after another, and Linux sends the
    child the parent-death signal once for each: the child was attached to
    the next thread each time. The handler went back to the default action
    before it killed the REPLs, and the second ``SIGTERM`` ended the child
    halfway, leaving the REPL running; that happened about one time in four
    with a real Lean REPL.
    """
    import signal
    import subprocess
    import sys

    child = subprocess.Popen(
        [sys.executable, "-c", TERMINATED.format(extra=AGAIN)], stdout=subprocess.PIPE
    )
    repl = ProcessWatch(int(child.stdout.readline()))
    try:
        child.send_signal(signal.SIGTERM)
        assert child.wait(timeout=60) == -signal.SIGTERM
        assert repl.wait(60), "the REPL outlived the child"
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()
        repl.kill()


@pytest.mark.skipif("sys.platform == 'win32'", reason="POSIX signals")
def test_a_process_forked_from_the_child_leaves_its_repls_alone(tmp_path) -> None:
    """A process forked from a child inherits its ``SIGTERM`` handler, and copies of its sessions.

    Ending such a process, as ``multiprocessing`` ends its workers, must not
    kill the REPLs, which are the child's: the handler kills them only in the
    process it was installed in, and otherwise ends the process it runs in.
    """
    import subprocess
    import sys

    child = subprocess.Popen(
        [sys.executable, "-c", TERMINATED.format(extra=FORKED)], stdout=subprocess.PIPE
    )
    out, _ = child.communicate(timeout=30)
    _, verdict = out.decode().splitlines()
    assert verdict == "15 None"
    assert child.returncode == 0


def _lanky_check(tmp_path, *files, options=(), **popen):
    """``lanky check FILE...`` as a process of its own, its interpreter given ``options``.

    Lean is off, and the environment variables that mirror interpreter
    options are left out, so that the options are the ones given here.
    """
    import os
    import subprocess
    import sys

    env = {**os.environ, "LANKY_LEAN_DISABLE": "1"}
    for name in ("PYTHONOPTIMIZE", "PYTHONWARNINGS", "PYTHONDEVMODE", "PYTHONINTMAXSTRDIGITS"):
        env.pop(name, None)
    return subprocess.Popen(
        [sys.executable, *options, "-m", "lanky.cli", "check", *map(str, files)],
        cwd=tmp_path,
        env=env,
        **popen,
    )


FLAGS = '''\
from __future__ import annotations

import sys

from lanky import claim
from lanky.prelude import Nat

print("child options:", sys.flags.optimize, sys.warnoptions, sorted(sys._xoptions.items()))


@claim
def reflexive(n: Nat) -> n == n:
    """True."""
'''


def test_a_child_is_started_with_this_interpreters_options(tmp_path) -> None:
    """#28: ``-W`` and ``-X`` given to the command's interpreter reach each child.

    A child was started as ``python -P -c ...``, so only the environment
    variables that mirror some of the options reached it. ``-O`` is refused
    before any child starts (see the next test).
    """
    import subprocess

    flags = tmp_path / "a" / "flags.py"
    flags.parent.mkdir()
    flags.write_text(FLAGS, encoding="utf-8")
    good = _rooted(tmp_path / "b", 2)
    options = ("-W", "always::UserWarning", "-X", "int_max_str_digits=5000")
    command = _lanky_check(
        tmp_path, flags, good, options=options, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    out, err = command.communicate(timeout=120)
    assert command.returncode == 0, (out, err)
    printed = [line for line in out.decode().splitlines() if line.startswith("child options:")]
    assert printed == [
        "child options: 0 ['always::UserWarning'] [('int_max_str_digits', '5000')]"
    ]


def test_check_refuses_to_run_under_python_o(tmp_path) -> None:
    """``python -O`` removes every ``assert``, so every step of every written proof: refused.

    The refusal is the command's, before any file is imported, with exit
    code 2, as for a file that is not there; ``check_path`` refuses too.
    """
    import subprocess

    flags = tmp_path / "a" / "flags.py"
    flags.parent.mkdir()
    flags.write_text(FLAGS, encoding="utf-8")
    command = _lanky_check(
        tmp_path, flags, options=("-O",), stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    out, err = command.communicate(timeout=120)
    assert command.returncode == 2, (out, err)
    text = out.decode()
    assert "python -O removes every assert" in text
    assert "child options:" not in text


#: A checked file that writes its process's pid and sleeps. The pid is written
#: whole or not at all, by a rename, since the test reads the file while it is
#: written.
SLOW = '''\
import os
import time

with open({pidfile!r} + ".part", "w", encoding="utf-8") as handle:
    handle.write(str(os.getpid()))
os.replace({pidfile!r} + ".part", {pidfile!r})
time.sleep(120)
'''


def _gone(pid: int) -> bool:
    """Whether process ``pid`` has ended; one ended and not yet reaped counts."""
    return ProcessWatch(pid).gone()


@pytest.mark.skipif("sys.platform == 'win32'", reason="POSIX signals")
@pytest.mark.parametrize("name", ["SIGTERM", "SIGKILL"])
def test_a_child_ends_when_the_command_is_ended_alone(tmp_path, name) -> None:
    """#28: a signal sent to ``lanky check`` alone ends the child checking a root too.

    Such a signal ends the command at once, with nothing run on the way out,
    and the child used to keep checking for no one: here, sleeping out the
    two minutes its file sleeps. It now gets ``SIGTERM`` when its parent ends.

    The test failed now and then under load (#53), after three seconds: its
    wait for the child had seen it a zombie and stopped, and the assertion
    after it asked again while the child was reaped, when ``kill`` still finds
    a process whose ``/proc`` entry is gone, and read it as running. The child
    is watched by ``ProcessWatch`` now, which answers once, and given a
    minute, which a passing run never waits for.
    """
    import signal
    import subprocess
    import time

    pidfile = tmp_path / "child.pid"
    slow = tmp_path / "a" / "slow.py"
    slow.parent.mkdir()
    slow.write_text(SLOW.format(pidfile=str(pidfile)), encoding="utf-8")
    good = _rooted(tmp_path / "b", 2)
    command = _lanky_check(
        tmp_path, slow, good, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    child = None
    try:
        deadline = time.monotonic() + 120
        while child is None:
            assert command.poll() is None, "the command ended before its child began"
            assert time.monotonic() < deadline, "the child never began"
            if pidfile.exists():
                child = ProcessWatch(int(pidfile.read_text(encoding="utf-8")))
            time.sleep(0.05)
        command.send_signal(getattr(signal, name))
        command.wait(timeout=60)
        assert child.wait(60), "the child outlived the command"
    finally:
        if command.poll() is None:
            command.kill()
            command.wait()
        if child is not None:
            child.kill()


LEAVES_ONE_RUNNING = '''\
import subprocess
import sys

left = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
with open({pidfile!r}, "w", encoding="utf-8") as handle:
    handle.write(str(left.pid))
print("left one running")
'''


def test_a_process_a_checked_file_leaves_running_does_not_hold_the_check_up(
    tmp_path, monkeypatch, capsys
) -> None:
    """#28: a background process that has a child's output as its own does not hold the command.

    The command read the child's output to its end, and a process the checked
    file started, and left running with the child's standard output and error
    as its own, kept them open for the minute it sleeps. Once the child has
    exited, its output is copied up to the last byte it wrote.
    """
    import os
    import signal
    import sys
    import time

    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    pidfile = tmp_path / "left.pid"
    leaves = tmp_path / "a" / "leaves.py"
    leaves.parent.mkdir()
    leaves.write_text(LEAVES_ONE_RUNNING.format(pidfile=str(pidfile)), encoding="utf-8")
    good = _rooted(tmp_path / "b", 2)
    started = time.monotonic()
    try:
        assert cli.main(["check", str(leaves), str(good)]) == 0
        assert time.monotonic() - started < 30
        printed = capsys.readouterr().out
        assert "left one running\n" in printed
        assert printed.count("2 facts: 2 tested") == 1
    finally:
        sys.modules.pop(ROOTS_HELPER, None)
        if pidfile.exists():
            left = int(pidfile.read_text(encoding="utf-8"))
            if not _gone(left):
                os.kill(left, signal.SIGKILL)


KEEPS_WRITING = '''\
import subprocess
import sys

left = subprocess.Popen(
    [
        sys.executable,
        "-c",
        "import time\\nfor i in range(200):\\n    print('still here', flush=True)\\n"
        "    time.sleep(0.2)\\n",
    ]
)
with open({pidfile!r}, "w", encoding="utf-8") as handle:
    handle.write(str(left.pid))
print("left one writing")
'''


def test_a_process_that_keeps_writing_does_not_hold_the_check_up(
    tmp_path, monkeypatch, capsys
) -> None:
    """#28: a process a checked file left writing to the child's output holds nothing up either.

    A stream was copied, once the child had exited, until it had been quiet
    for a second, and a process that writes more often than that, five
    times a second here for forty seconds, held the command up for as long
    as it wrote. What the child wrote is copied, and nothing written after
    it exited is, so none of it lands among the next root's ledger.
    """
    import os
    import signal
    import sys
    import time

    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    pidfile = tmp_path / "left.pid"
    writes = tmp_path / "a" / "writes.py"
    writes.parent.mkdir()
    writes.write_text(KEEPS_WRITING.format(pidfile=str(pidfile)), encoding="utf-8")
    good = _rooted(tmp_path / "b", 2)
    started = time.monotonic()
    try:
        assert cli.main(["check", str(writes), str(good)]) == 0
        assert time.monotonic() - started < 20
        printed = capsys.readouterr().out
        before, after = printed.split(f"==> {good} <==\n")
        assert "left one writing\n" in before
        assert "still here" not in after
        assert after.count("2 facts: 2 tested") == 1
    finally:
        sys.modules.pop(ROOTS_HELPER, None)
        if pidfile.exists():
            left = int(pidfile.read_text(encoding="utf-8"))
            if not _gone(left):
                os.kill(left, signal.SIGKILL)


def test_a_slow_output_loses_nothing_a_child_wrote(monkeypatch) -> None:
    """A slow ``sys.stdout`` (a pager, say) costs nothing the child wrote.

    Each write here takes a second, far longer than the child takes to write
    the rest and exit, and every line it wrote is still copied: what is
    copied once it has exited is what the stream held then, however long
    that takes.
    """
    import sys
    import time

    class Slow:
        encoding = "utf-8"

        def __init__(self) -> None:
            self.parts: list[str] = []

        def write(self, text: str) -> None:
            time.sleep(1.0)
            self.parts.append(text)

    out = Slow()
    monkeypatch.setattr(sys, "stdout", out)
    child = _sleeper(
        "import time\nfor i in range(3):\n    print(i, flush=True)\n    time.sleep(0.2)\n"
    )
    assert cli._follow(child) == 0
    assert "".join(out.parts) == "0\n1\n2\n"


def test_check_path_imports_into_the_calling_process(tmp_path, monkeypatch) -> None:
    """The API keeps one process, as documented: the command is what keeps roots apart.

    After ``check_path`` of the first directory's file, the second file's
    ``import helpers`` finds the first directory's module, and its claim is
    refuted against it.
    """
    import sys

    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    first = _rooted(tmp_path / "a", 1)
    second = _rooted(tmp_path / "b", 2)
    try:
        assert [fact.status for fact in claims(check_path(first))] == [Status.TESTED]
        assert [fact.status for fact in claims(check_path(second))] == [Status.REFUTED]
        assert sys.modules[ROOTS_HELPER].VALUE == 1
    finally:
        sys.modules.pop(ROOTS_HELPER, None)


# }}}


# {{{ what is printed under a REFUTED line


def _refuted(**provenance) -> Fact:
    """A refuted fact carrying exactly this provenance."""
    return Fact(
        id="claim:claim",
        kind="claim",
        statement="n : Nat |- n == n + 1",
        status=Status.REFUTED,
        decided_by="an-oracle",
        where="claims.py:7",
        owner="claim",
        provenance=provenance,
    )


def _block(capsys, fact: Fact) -> list[str]:
    """The lines ``lanky check`` prints under the fact's ``REFUTED`` line."""
    assert cli.CheckVerb._report(Ledger([fact])) is True
    printed = capsys.readouterr().out
    head = "REFUTED claim at claims.py:7: n : Nat |- n == n + 1"
    assert head in printed
    return printed.split(head, 1)[1].splitlines()[1:]


def test_a_refutation_with_a_reason_and_no_counterexample_prints_the_reason(
    capsys,
) -> None:
    """loopty's trace fact is refuted with a reason and no assignment to show.

    Only a fact with a ``counterexample`` got anything under its line, so the
    reason, which names the fix, was in the JSON alone, and loopty put an empty
    counterexample into the fact to have it printed.
    """
    fact = _refuted(reason="TraceError: the body branches on a loop index")
    assert _block(capsys, fact) == ["  TraceError: the body branches on a loop index"]
    assert cli.refutation_lines(fact) == ["TraceError: the body branches on a loop index"]
    # a reason of several lines is indented line by line under the REFUTED line
    fact = _refuted(reason="TraceError: the body branches\nwrite 'with when(...):' instead")
    assert _block(capsys, fact) == [
        "  TraceError: the body branches",
        "  write 'with when(...):' instead",
    ]


def test_a_refutation_prints_its_counterexample_and_then_its_reason(capsys) -> None:
    """The counterexample is printed as before, and the reason follows it."""
    fact = _refuted(
        counterexample={"n": 0},
        reason="the goal is false at this assignment",
    )
    assert _block(capsys, fact) == [
        "  counterexample: {'n': 0}",
        "  the goal is false at this assignment",
    ]


def test_a_refutation_with_only_a_counterexample_is_printed_as_before(capsys) -> None:
    assert _block(capsys, _refuted(counterexample={"n": 0})) == [
        "  counterexample: {'n': 0}"
    ]


def test_an_empty_counterexample_is_not_printed(capsys) -> None:
    """``{}`` names nothing; the reason beside it is what explains the fact."""
    fact = _refuted(counterexample={}, reason="false at no assignment in particular")
    assert _block(capsys, fact) == ["  false at no assignment in particular"]


def test_a_refutation_that_records_nothing_says_so(capsys) -> None:
    """A bare REFUTED line must not read as explained somewhere below it."""
    assert _block(capsys, _refuted()) == ["  no witness recorded"]
    assert _block(capsys, _refuted(counterexample={}, reason="")) == [
        "  no witness recorded"
    ]


def test_a_witness_is_printed_whichever_plugin_recorded_it(capsys) -> None:
    """``witness`` is a standard key, and printed like the counterexample (#20).

    loopty's isl oracle records one, and it counted against "no witness
    recorded" without being printed, so a refuted in-bounds fact came out with
    an empty block and the cell that escapes was in the JSON alone. A plugin's
    own keys, such as ``witness_text``, are still not lanky's to print.
    """
    fact = _refuted(witness=((0, 8), (1, 7)), witness_text="[t=0, i=8] -> [t=1, i=7]")
    assert _block(capsys, fact) == ["  witness: ((0, 8), (1, 7))"]
    # a term in the provenance is printed, and not asked for its truth value
    assert cli.refutation_lines(_refuted(witness=Var("n"))) == ["witness: n"]


def test_the_standard_keys_are_printed_in_one_order(capsys) -> None:
    """The counterexample and the witness, then the reason that talks about them."""
    fact = _refuted(
        reason="S0[t=0, i=8] runs before S0[t=1, i=7], which reads what it writes",
        witness="S0[t=0, i=8] -> S0[t=1, i=7]",
        counterexample={"n": 16},
    )
    assert _block(capsys, fact) == [
        "  counterexample: {'n': 16}",
        "  witness: S0[t=0, i=8] -> S0[t=1, i=7]",
        "  S0[t=0, i=8] runs before S0[t=1, i=7], which reads what it writes",
    ]


def test_a_witness_of_several_lines_is_indented_line_by_line(capsys) -> None:
    fact = _refuted(witness="S0[t=0, i=8]\nS0[t=1, i=7]")
    assert _block(capsys, fact) == ["  witness: S0[t=0, i=8]", "  S0[t=1, i=7]"]


def test_an_empty_witness_is_not_printed(capsys) -> None:
    """An empty witness names nothing, as an empty counterexample does not."""
    assert _block(capsys, _refuted(witness=(), reason="the pair was not kept")) == [
        "  the pair was not kept"
    ]
    assert _block(capsys, _refuted(witness="", counterexample={})) == [
        "  no witness recorded"
    ]


# }}}


# {{{ what is printed under a DECLINED line


def _left(status: Status = Status.ASSUMED, kind: str = "claim", **provenance) -> Fact:
    """A fact an oracle left at ``status``, carrying exactly this provenance."""
    return Fact(
        id="claim:claim",
        kind=kind,
        statement="verdict(eta*I + D)",
        status=status,
        where="claims.py:9",
        owner="claim",
        provenance=provenance,
    )


def _declined_block(capsys, fact: Fact) -> list[str] | None:
    """The lines under the fact's ``DECLINED`` line, or ``None`` when there is no such line."""
    assert cli.CheckVerb._report(Ledger([fact])) is (fact.status is Status.REFUTED)
    printed = capsys.readouterr().out
    head = "DECLINED claim at claims.py:9: verdict(eta*I + D)"
    if head not in printed:
        assert "DECLINED" not in printed
        return None
    return printed.split(head, 1)[1].split("\n\n", 1)[0].splitlines()[1:]


def test_a_fact_an_oracle_declined_says_why_under_the_table(capsys) -> None:
    """#37: an assumed row said nothing of the oracle that looked at it and declined.

    The pytential demonstration's rule engine declines a verdict that depends
    on a parameter's value, and records why as ``declined``; the row read
    ``assumed``, as for a claim no oracle knows, and the reason was in the
    JSON alone. It is printed under the table now, and does not fail the check.
    """
    reason = (
        "layer-rules: the identity coefficient -1/2*eta mentions eta, so the "
        "verdict depends on its value"
    )
    fact = _left(declined=reason)
    assert _declined_block(capsys, fact) == [f"  {reason}"]
    assert cli.decline_lines(fact) == [reason]
    # a reason of several lines is indented line by line, and so is one per oracle
    fact = _left(declined="layer-rules: two kernels\nLaplace(2) and Helmholtz(2, k=k)")
    assert _declined_block(capsys, fact) == [
        "  layer-rules: two kernels",
        "  Laplace(2) and Helmholtz(2, k=k)",
    ]
    fact = _left(declined=["first: outside its fragment", "second: no rule applies"])
    assert _declined_block(capsys, fact) == [
        "  first: outside its fragment",
        "  second: no rule applies",
    ]


def test_only_a_fact_left_assumed_gets_a_declined_line(capsys) -> None:
    """A decline a weaker oracle went on to settle is explained by its status.

    An axiom is assumed on its citation, which its ``CITED`` line gives, and
    an empty reason names nothing.
    """
    assert _declined_block(capsys, _left(Status.TESTED, declined="rules: no")) is None
    assert _declined_block(capsys, _left(Status.REFUTED, declined="rules: no")) is None
    assert _declined_block(capsys, _left(kind="cited", declined="rules: no")) is None
    assert _declined_block(capsys, _left(declined="")) is None
    assert _declined_block(capsys, _left()) is None
    assert cli.decline_lines(_left(declined=[])) == []


DECLINES = '''
from __future__ import annotations

from lanky import claim
from lanky.prelude import Fin, Fn, Nat, Sort


@claim
def opaque(f: Fn[Sort("Opaque", "exact"), Nat]) -> f(0) == f(0):
    """A family over an opaque sort, which no sampler draws, so the tester leaves it assumed."""
'''


class _DecliningOracle:
    """An oracle that is willing to try every fact and declines each, saying why.

    With no reason it hands the fact back as it was given, as an oracle that
    declines without saying why does.
    """

    def __init__(
        self,
        name: str = "stand-in",
        trust: str = "decision-procedure",
        reason: str | None = "outside its fragment",
    ) -> None:
        self.name, self._trust, self._reason = name, trust, reason

    def trust_class(self) -> str:
        return self._trust

    def can_establish(self, fact, /) -> bool:
        return fact.term is not None

    def establish(self, fact, /):
        if self._reason is None:
            return fact
        return fact.with_status(fact.status, declined=f"{self.name}: {self._reason}")


def test_lanky_check_prints_a_decline_and_exits_zero(tmp_path, monkeypatch, capsys) -> None:
    """The reason reaches ``lanky check`` through the oracles, and the exit code is 0."""
    from lanky.plugins import registry

    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    monkeypatch.setattr(registry, "oracles", [*registry.oracles, _DecliningOracle()])
    path = write_file(tmp_path, DECLINES)
    assert cli.main(["check", path]) == 0
    printed = capsys.readouterr().out
    assert "DECLINED opaque at claims.py:" in printed
    assert "\n  stand-in: outside its fragment\n" in printed


def test_each_oracle_that_declined_is_named_under_the_table(tmp_path, monkeypatch, capsys) -> None:
    """Two oracles that decline one fact each say why, in the order they were asked.

    An oracle records its reason as ``declined`` over what the fact carried,
    so the second one's took the first one's place, and the line under the
    table named only the last oracle that looked. One that declines without
    a reason adds nothing, and leaves the others' in place.
    """
    from lanky.plugins import registry

    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    oracles = [
        _DecliningOracle("rules", "heuristic", "no rule applies"),
        _DecliningOracle("quiet", "decision-procedure", None),
        _DecliningOracle("solver", "decision-procedure", "outside its fragment"),
    ]
    monkeypatch.setattr(registry, "oracles", [*registry.oracles, *oracles])
    path = write_file(tmp_path, DECLINES)
    (fact,) = claims(check_path(path))
    assert fact.status is Status.ASSUMED
    assert fact.provenance["declined"] == ["solver: outside its fragment", "rules: no rule applies"]
    assert cli.main(["check", path]) == 0
    printed = capsys.readouterr().out
    block = printed.split("DECLINED opaque at claims.py:", 1)[1].splitlines()
    assert block[1:3] == ["  solver: outside its fragment", "  rules: no rule applies"]
    assert printed.count("DECLINED ") == 1


FREE_NAMES = '''
from __future__ import annotations

from lanky import claim
from lanky.prelude import Fin, Fn, Nat


@claim
def typo(n: Nat) -> n + m >= n:
    """m was meant to be n."""


@claim
def short_circuited(n: Nat) -> (n >= 0) | (m > 0):
    """The tester never asked for m, and passed it."""


@claim
def misspelt(n: Nat, f: Fn[Fin[n], Flaot]) -> all(f(i) >= 0 for i in Fin[n]):
    """False for a family of floats, and Flaot is no sort."""


@claim
def drawn_later(f: Fn[Fin[n], Nat], n: Nat) -> all(f(i) >= 0 for i in Fin[n]):
    """A size written after the family it sizes is a variable all the same."""


@claim
def listed(n: Nat, f: Fn[Fin[n], Nat]) -> (n >= 0) | (f([m]) == 0):
    """m is in a list, which the walk for free names stopped at."""


@claim
def tupled(n: Nat, f: Fn[Fin[n], Nat]) -> (n >= 0) | (f((0, (m, 1))) == 0):
    """m is in a tuple inside a tuple."""


@claim
def mapped(n: Nat, f: Fn[Fin[n], Nat]) -> (n >= 0) | (f({"slot": [m]}) == 0):
    """m is in a list a dict holds as a value."""
'''


def _mentions(names: str) -> str:
    """What the tester says when it declines a statement for its free names."""
    return (
        f"property-test: the statement mentions {names}, which no parameter or "
        "binder of it binds, so no draw gives "
    )


def test_a_free_name_is_declined_by_the_tester_and_named(tmp_path, capsys) -> None:
    """#67 and #74: a name nothing binds is named under the table, and nothing is tested.

    ``typo`` read ``assumed`` with nothing to say why: the tester could not
    run it and recorded the reason where ``lanky check`` does not print it,
    and Lean declined it silently. ``short_circuited`` never asked for ``m``
    and read ``tested``. ``misspelt`` drew its family empty where ``n`` is 0,
    could draw it nowhere else, and read ``tested`` on those draws alone. A
    name inside a list, a nested tuple or a dict, an argument written as one,
    is free too: ``listed``, ``tupled`` and ``mapped`` read ``tested`` while
    the walk stopped at the container (#87 for the dict). The tester refuses
    each of them before it draws, and says which name it cannot give a
    value. A size written after the family it sizes is no free name.
    """
    path = write_file(tmp_path, FREE_NAMES)
    by_owner = {fact.owner: fact for fact in claims(check_path(path))}
    declined = (
        ("typo", "m"),
        ("short_circuited", "m"),
        ("misspelt", "Flaot"),
        ("listed", "m"),
        ("tupled", "m"),
        ("mapped", "m"),
    )
    for owner, names in declined:
        fact = by_owner[owner]
        assert fact.status is Status.ASSUMED, (owner, fact.provenance)
        assert fact.decided_by is None
        assert fact.provenance["declined"].startswith(_mentions(names)), fact.provenance
    later = by_owner["drawn_later"]
    assert (later.status, later.decided_by) == (Status.TESTED, "property-test")
    assert cli.main(["check", path]) == 0
    printed = capsys.readouterr().out
    for owner, names in declined:
        block = printed.split(f"DECLINED {owner} at claims.py:", 1)[1].splitlines()
        assert block[1].startswith(f"  {_mentions(names)}"), block
    # the claim's reading of its annotations cannot be run again without the
    # name either (#91), and nothing rests on it, so it adds no line
    assert printed.count("DECLINED ") == len(declined)


UNDRAWABLE = '''
from __future__ import annotations

from lanky import claim
from lanky.prelude import Fin, Fn, Nat, Sort


@claim
def families(n: Nat, f: Fn[Fin[n], Fn[Sort("Opaque", "exact"), Nat]]) -> all(
    f(i)(0) == 0 for i in Fin[n]
):
    """False: a family of families is not zero at zero for nothing."""
'''


def test_a_family_whose_values_cannot_be_drawn_is_not_tested_on_its_empty_draws(
    tmp_path,
) -> None:
    """#74: a family the tester cannot fill was passed where it is empty.

    The values of ``f`` are families over an opaque sort, which the tester cannot
    tabulate, so every draw with ``n > 0`` stopped, and the draws with ``n =
    0`` gave an empty table, where the goal holds: the claim read ``tested``
    on evidence from ``n = 0`` alone. Such a family is refused at every size
    now, so no draw is completed and the fact stays ``assumed``, saying why.
    """
    path = write_file(tmp_path, UNDRAWABLE)
    (fact,) = claims(check_path(path))
    assert fact.status is Status.ASSUMED, fact.provenance
    assert fact.provenance["valid"] == 0
    assert fact.provenance["unsampleable"] == fact.provenance["samples"]
    assert fact.provenance["untested"] == (
        "no draw could be completed: cannot draw the values of "
        "Fn[Fin(n), Opaque, Nat]: cannot tabulate a family over Opaque"
    )


# }}}


# {{{ what is printed when an oracle raised, or was not asked


class _Crashing:
    """A prover whose strategy has a bug: it raises on every claim it is handed."""

    name = "crashing"

    def trust_class(self) -> str:
        return "kernel"

    def can_establish(self, fact, /) -> bool:
        return fact.kind == "claim"

    def establish(self, fact, /):
        raise AttributeError("'Var' object has no attribute 'free_variables'")


def test_an_oracle_that_raises_is_named_in_the_ledger(tmp_path, monkeypatch, capsys) -> None:
    """#137: an oracle that raised was passed over without a word but under ``--verbose``.

    A bug in a strategy of Lean's made the oracle raise on one claim, and its
    row read ``tested``, with no ``lean_tried`` or ``lean_reason`` in the
    JSON: as if Lean had never been asked. The walk still goes on, and the
    fact says which oracle raised and what, in the provenance and under the
    table; ``--verbose`` prints where it raised.
    """
    from lanky.plugins import registry

    registry.load_entry_points()
    monkeypatch.setattr(registry, "oracles", [*registry.oracles, _Crashing()])
    path = write_file(tmp_path)
    true_claim, false_claim = claims(check_path(path))
    said = "crashing raised AttributeError: 'Var' object has no attribute 'free_variables'"
    assert (true_claim.status, true_claim.decided_by) == (Status.TESTED, "property-test")
    assert true_claim.provenance["raised"] == [said]
    assert false_claim.status is Status.REFUTED
    assert false_claim.provenance["raised"] == [said]

    out_json = tmp_path / "ledger.json"
    assert cli.main(["check", path, "--json", str(out_json)]) == 1  # the false claim, as before
    lines = capsys.readouterr().out.splitlines()
    at = lines.index(f"RAISED true_claim at {true_claim.where}: {true_claim.statement}")
    assert lines[at + 1 : at + 3] == [
        f"  {said}",
        "  the oracle failed, not the claim: the row says what the other oracles found, "
        "and lanky check --verbose prints where it raised",
    ]
    assert f"RAISED false_claim at {false_claim.where}: {false_claim.statement}" in lines
    written = {fact["owner"]: fact for fact in claims(json.loads(out_json.read_text()))}
    assert written["true_claim"]["provenance"]["raised"] == [said]

    cli.main(["check", path, "--verbose"])
    printed = capsys.readouterr().out
    assert f"  {said}\n    Traceback (most recent call last):" in printed
    assert 'raise AttributeError("\'Var\' object has no attribute' in printed


def test_show_lean_says_that_lean_raised_over_a_claim(capsys) -> None:
    """#137: ``--show-lean`` said ``not proved by Lean`` with no reason after Lean raised."""
    from lanky.cli import report_lean
    from lanky.prelude import Nat
    from lanky.terms import Forall

    n = Var("n")
    raised = [
        "lean raised ValueError: no such dimension, while it was asked whether the "
        "hypotheses of succ are inconsistent",
        "lean raised AttributeError: 'Var' object has no attribute 'free_variables'",
    ]
    ledger = Ledger()
    ledger.add(
        Fact(
            id="claim:succ@1",
            kind="claim",
            statement="n : Nat |- n + 1 > n",
            term=Forall(((n, Nat),), n + 1 > n),
            status=Status.TESTED,
            decided_by="property-test",
            provenance={"raised": raised},
            where="claims.py:1",
            owner="succ",
        )
    )
    report_lean(ledger)
    lines = capsys.readouterr().out.splitlines()
    assert lines[2] == f"  not proved by Lean: {raised[1]}"


class _CrashingOnVacuity:
    """A decision procedure that raises when it is asked whether hypotheses are inconsistent."""

    name = "crashing"

    def trust_class(self) -> str:
        return "decision-procedure"

    def can_establish(self, fact, /) -> bool:
        return fact.kind == "hypotheses"

    def establish(self, fact, /):
        raise ValueError("no such dimension")


def test_an_oracle_that_raises_over_a_question_of_vacuity_is_named(
    tmp_path, monkeypatch, capsys
) -> None:
    """#137: the question whether a claim is vacuous is asked of the stronger oracles too.

    One that raised there left the claim's warning as it was, and nothing
    said that the question had not been answered.
    """
    from lanky.plugins import registry

    registry.load_entry_points()
    monkeypatch.setattr(registry, "oracles", [*registry.oracles, _CrashingOnVacuity()])
    path = write_file(tmp_path, RARE)
    (fact,) = claims(check_path(path))
    assert fact.provenance["unsatisfied"]
    assert fact.provenance["raised"] == [
        "crashing raised ValueError: no such dimension, while it was asked whether "
        "the hypotheses of rare are inconsistent"
    ]
    assert cli.main(["check", path]) == 0
    printed = capsys.readouterr().out
    assert "RAISED rare at claims.py:" in printed
    assert "WARNING rare at claims.py:" in printed


PRINTER_DECLINES = '''
from __future__ import annotations

from lanky import claim
from lanky.prelude import Real


@claim
def floor_below(x: Real) -> x // 1 >= x - 1:
    """The floor of x, written as a term, which Python computes in floating point."""
'''


def test_a_claim_the_lean_printer_declines_says_that_lean_was_not_asked(
    tmp_path, monkeypatch, capsys
) -> None:
    """#132: a statement Lean's printer declines was not offered to Lean, and nothing said so.

    ``LeanOracle.can_establish`` asked the printer and said no, so the fact
    never reached ``establish``, where a decline is recorded: the row read
    ``tested`` and ``--verbose`` and ``--json`` were silent. The printer's
    reason is recorded as ``lean_declined``, and ``--verbose`` names it.
    Lean is said to be available here and is never asked, so nothing needs
    Lean.
    """
    from lanky.oracles.lean import LeanOracle
    from lanky.plugins import registry

    oracle = LeanOracle()
    monkeypatch.setattr(oracle, "availability", lambda: (True, ""))

    def establish(fact):
        raise AssertionError("a claim the printer declines is not offered to Lean")

    monkeypatch.setattr(oracle, "establish", establish)
    registry.load_entry_points()
    others = [entry for entry in registry.oracles if entry.name != "lean"]
    monkeypatch.setattr(registry, "oracles", [oracle, *others])
    from lanky.lean import UnsupportedTerm, statement_of

    path = write_file(tmp_path, PRINTER_DECLINES)
    (fact,) = claims(check_path(path))
    assert (fact.status, fact.decided_by) == (Status.TESTED, "property-test")
    # the printer's own reason, in the dialect of the session the oracle would open
    with pytest.raises(UnsupportedTerm) as declined:
        statement_of(fact.term, "floor_below", mathlib=False)
    reason = fact.provenance["lean_declined"]
    assert reason == str(declined.value)
    # Lean did not look at it and decline it, so there is no DECLINED line
    assert "declined" not in fact.provenance
    assert "raised" not in fact.provenance

    assert cli.main(["check", path]) == 0
    assert "NOT PROVED" not in capsys.readouterr().out
    assert cli.main(["check", path, "--verbose"]) == 0
    lines = capsys.readouterr().out.splitlines()
    at = lines.index(f"NOT PROVED floor_below at {fact.where}: {fact.statement}")
    assert lines[at + 1] == f"  property-test tested it; Lean was not asked: {reason}"

    # a statement the printer states, and a fact with nothing to state, give nothing
    from lanky.prelude import Nat
    from lanky.terms import Forall

    n = Var("n")
    stated = Fact(id="succ", kind="claim", statement="s", term=Forall(((n, Nat),), n + 1 > n))
    assert oracle.can_establish(stated)
    assert oracle.not_taken(stated) == {}
    assert oracle.not_taken(Fact(id="none", kind="claim", statement="s")) == {}


def test_an_oracle_may_say_why_it_does_not_take_a_fact(monkeypatch) -> None:
    """#132: ``not_taken`` gives the entries a check records when ``can_establish`` says no."""
    from lanky.check import establish
    from lanky.plugins import registry

    class Particular:
        name = "particular"

        def trust_class(self) -> str:
            return "decision-procedure"

        def can_establish(self, fact, /) -> bool:
            return False

        def establish(self, fact, /):
            raise AssertionError("never asked")

        def not_taken(self, fact, /) -> dict:
            return {"particular_declined": f"{fact.owner} is outside its fragment"}

    class Broken(Particular):
        name = "broken"

        def not_taken(self, fact, /) -> dict:
            raise RuntimeError("cannot say")

    registry.load_entry_points()
    monkeypatch.setattr(registry, "oracles", [Particular(), Broken()])
    handed = Fact(id="claim", kind="cast", statement="s", term=Var("c"), owner="kernel")
    fact = establish(handed)
    assert fact.status is Status.ASSUMED
    assert fact.provenance["particular_declined"] == "kernel is outside its fragment"
    assert fact.provenance["raised"] == ["broken raised RuntimeError: cannot say"]


def _proved(owner: str, line: int, statement: str, *names: str) -> Fact:
    """A fact Lean proved, whose source declares a theorem of each of ``names``."""
    source = "\n".join(
        f"set_option autoImplicit false in\ntheorem {name} (n : Int) : n = n := by\n  rfl"
        for name in names
    )
    return Fact(
        id=f"in-bounds:{owner}@{line}:{statement}",
        kind="in-bounds",
        statement=statement,
        term=Var("c"),
        status=Status.PROVED,
        decided_by="lean",
        provenance={"lean_source": source},
        where=f"stencil.py:{line}",
        owner=owner,
    )


def test_the_theorems_of_one_owners_facts_are_shown_under_names_of_their_own(capsys) -> None:
    """#120: ``--show-lean`` printed ``theorem Lanky.jacobi_in_bounds`` once per access.

    A part's theorem is named after the claim's owner and the part, so the
    three accesses of loopty's stencil declared one name three times, which
    a reader could not tell apart and Lean would not take in one file. Each
    is shown under a name of its own, counted over the whole ledger, and a
    name a row declares itself is never taken by a rename.
    """
    from lanky.cli import report_lean

    ledger = Ledger()
    ledger.add(_proved("jacobi", 62, "u[t + 1, i] is in bounds", "Lanky.jacobi_in_bounds"))
    ledger.add(_proved("jacobi", 62, "u[t, i - 1] is in bounds", "Lanky.jacobi_in_bounds"))
    ledger.add(
        _proved(
            "jacobi",
            62,
            "u[t, i + 1] is in bounds",
            "Lanky.jacobi_in_bounds",
            "Lanky.jacobi_in_bounds_2",
        )
    )
    ledger.add(_proved("fun", 70, "a quoted name", "Lanky.«fun»"))
    ledger.add(_proved("fun", 71, "another quoted name", "Lanky.«fun»"))
    report_lean(ledger)
    declared = [
        line.split()[1]
        for line in capsys.readouterr().out.splitlines()
        if line.strip().startswith("theorem ")
    ]
    assert declared == [
        "Lanky.jacobi_in_bounds",
        "Lanky.jacobi_in_bounds_3",
        "Lanky.jacobi_in_bounds_4",
        "Lanky.jacobi_in_bounds_2",
        "Lanky.«fun»",
        "Lanky.«fun_2»",
    ]
    # the names are the ledger's, whichever rows are shown
    report_lean(ledger, "u[t, i - 1]")
    shown = [line for line in capsys.readouterr().out.splitlines() if "theorem " in line]
    assert shown == ["    theorem Lanky.jacobi_in_bounds_3 (n : Int) : n = n := by"]
    # and the provenance keeps the source Lean was given
    assert "theorem Lanky.jacobi_in_bounds (n" in ledger[
        "in-bounds:jacobi@62:u[t, i - 1] is in bounds"
    ].provenance["lean_source"]


# }}}


# {{{ facts rest on facts

CITED = '''
"""An axiom, and a theorem that rests on it."""

from __future__ import annotations

from lanky import claim
from lanky.prelude import Fin, Nat


@claim
def gauss(n: Nat) -> 2 * sum(i for i in Fin[n + 1]) == n * (n + 1):
    """Gauss."""


@claim(cite="Nicomachus of Gerasa, Introduction to Arithmetic")
def nicomachus(n: Nat) -> sum(i**3 for i in Fin[n + 1]) == sum(i for i in Fin[n + 1]) ** 2:
    """The sum of the first cubes is the square of the sum of the first numbers."""


@claim(uses=[nicomachus, gauss])
def cubes(n: Nat) -> 4 * sum(i**3 for i in Fin[n + 1]) == (n * (n + 1)) ** 2:
    """The sum of the cubes, in closed form."""
'''


def test_a_theorem_resting_on_an_axiom_is_worth_the_axiom(tmp_path, capsys) -> None:
    """The axiom is ``assumed`` on its citation; the theorem is tested under it.

    Every statement here has a sum in it, which core Lean cannot print, so the
    ledger is the same with Lean and without it.
    """
    path = write_file(tmp_path, CITED)
    ledger = check_path(path)
    gauss, gauss_reading, nicomachus, nicomachus_reading, cubes, cubes_reading = ledger
    assert nicomachus.kind == "cited"
    assert nicomachus.status is Status.ASSUMED
    assert nicomachus.decided_by is None
    assert nicomachus.provenance["cite"] == "Nicomachus of Gerasa, Introduction to Arithmetic"
    # sampled for a counterexample, and nothing of a pass is kept
    assert "valid" not in nicomachus.provenance
    assert cubes.status is Status.TESTED
    # each claim's reading of its annotations is tested (#91), and a pass of a
    # theorem rests on it; an axiom, assumed on its citation, does not
    for reading in (gauss_reading, nicomachus_reading, cubes_reading):
        assert (reading.kind, reading.status) == ("faithful", Status.TESTED)
    assert cubes.rests_on == (nicomachus.id, gauss.id, cubes_reading.id)
    assert gauss.rests_on == (gauss_reading.id,)
    assert nicomachus.rests_on == ()
    assert ledger.support(cubes).effective is Status.ASSUMED
    assert ledger.support(cubes).under == (nicomachus.id,)
    assert ledger.support(gauss).effective is Status.TESTED

    out = tmp_path / "out.json"
    assert cli.main(["check", path, "--json", str(out)]) == 0
    # a statement too long for its column goes on under it, on lines of its
    # own, and what the machine lacks to prove a row is said under the table
    lines = [
        line
        for line in capsys.readouterr().out.splitlines()
        if not line.startswith((" ", "WITHOUT "))
    ]
    assert lines[0].split()[:3] == ["STATUS", "EFFECTIVE", "BY"]
    assert lines[2].startswith("tested                   tested     property-test")
    assert lines[3].startswith("tested                   tested     python")
    assert lines[4].startswith("assumed (cited)          assumed    -")
    assert lines[6].startswith("tested under nicomachus  assumed    property-test")
    assert lines[9] == "6 facts: 1 assumed, 5 tested"
    assert lines[-2:] == [
        "",
        f"CITED nicomachus at {nicomachus.where}: "
        "Nicomachus of Gerasa, Introduction to Arithmetic",
    ]
    data = claims(json.loads(out.read_text(encoding="utf-8")))
    assert [(row["owner"], row["status"], row["effective"], row["under"]) for row in data] == [
        ("gauss", "tested", "tested", []),
        ("nicomachus", "assumed", "assumed", []),
        ("cubes", "tested", "assumed", [nicomachus.id]),
    ]
    assert data[2]["rests_on"] == [nicomachus.id, gauss.id, cubes_reading.id]
    assert data[1]["provenance"]["cite"] == "Nicomachus of Gerasa, Introduction to Arithmetic"


def test_an_axiom_false_as_written_is_refuted(tmp_path, capsys) -> None:
    """A citation copied down wrong is caught, and fails the check.

    The cube became a square on one side. The reference says nothing of the
    sort, and the property tester's counterexample is definite whatever the
    citation says; what rests on the axiom is worth a refutation.
    """
    cube = "sum(i**3 for i in Fin[n + 1]) =="
    path = write_file(tmp_path, CITED.replace(cube, cube.replace("**3", "**2"), 1))
    ledger = check_path(path)
    _gauss, nicomachus, cubes = claims(ledger)
    assert nicomachus.status is Status.REFUTED
    assert nicomachus.decided_by == "property-test"
    assert nicomachus.provenance["cite"] == "Nicomachus of Gerasa, Introduction to Arithmetic"
    assert nicomachus.provenance["counterexample"]
    assert ledger.support(cubes).effective is Status.REFUTED

    assert cli.main(["check", path]) == 1
    printed = capsys.readouterr().out
    assert "\nrefuted (cited)  " in printed
    assert "tested under nicomachus  refuted    property-test" in printed
    assert "REFUTED nicomachus at claims.py:" in printed
    assert "  counterexample: {'n': " in printed
    # the reference is where to look for what was copied down wrong
    assert "\nCITED nicomachus at claims.py:" in printed


def test_an_axiom_is_never_offered_to_a_stronger_oracle(tmp_path, monkeypatch) -> None:
    """Whatever a prover would say of an axiom, it is not asked.

    An oracle stronger than a test that establishes everything it is shown
    would make the axiom ``proved``; it proves the theorem, and never sees the
    axiom.
    """
    from lanky.plugins import registry

    shown: list[str] = []

    class ProvesEverything:
        name = "proves-everything"

        def trust_class(self) -> str:
            return "kernel"

        def can_establish(self, fact, /) -> bool:
            return True

        def establish(self, fact, /):
            shown.append(fact.kind)
            return fact.with_status(Status.PROVED, self.name)

    registry.load_entry_points()
    monkeypatch.setattr(registry, "oracles", [*registry.oracles, ProvesEverything()])
    ledger = check_path(write_file(tmp_path, CITED))
    _gauss, nicomachus, cubes = claims(ledger)
    assert nicomachus.status is Status.ASSUMED
    assert cubes.status is Status.PROVED
    assert "cited" not in shown
    assert shown.count("claim") >= 2
    # nor is any claim's reading of its annotations, which the rerun settled (#91)
    assert "faithful" not in shown
    assert all(fact.status is Status.TESTED for fact in ledger if fact.is_reading)


def test_a_plugin_fact_rests_on_another_facts_id(tmp_path) -> None:
    """``rests_on`` is set by whoever builds the fact, and read off the ledger."""
    post = Fact(id="scan:postcondition", kind="postcondition", statement="...", owner="scan")
    restated = Fact(
        id="program:solve:scan:postcondition",
        kind="postcondition-in-scope",
        statement="after scan(...) in solve: ...",
        owner="solve",
        rests_on=(post.id,),
    )
    bounds = Fact(
        id="scan:bounds", kind="in-bounds", statement="...", status=Status.DECIDED, owner="scan"
    )
    ledger = Ledger([post, restated, bounds])
    assert ledger.support(restated).under == ("scan:postcondition",)
    row = ledger.render().splitlines()[3]
    # the kernel owns many facts, so the one meant is named by its id
    assert row.startswith("assumed under scan:postcondition  -")


SPELLED = (
    CITED
    + '''

@claim(uses=[cubes, "claim:helpers.lemma@12", "claim:helpers.lemma@12"])
def spelled(n: Nat) -> n + 0 == n:
    """Rests on a fact of this file, and on an id no fact here has."""
'''
)


def test_an_id_no_fact_in_the_ledger_has_is_named_under_the_table(tmp_path, capsys) -> None:
    """A ``uses=`` string that names nothing is an assumption, and is said to be one.

    It is sound to count it as ``assumed``, and the row does, but in the row
    it reads like any other assumption, and a misspelt id would pass for one.
    So the check names it under the table, once, under the fact that rests on
    it, and the exit code stays 0, because an id of another file's fact is
    this case too and is not a mistake.
    """
    path = write_file(tmp_path, SPELLED)
    out = tmp_path / "out.json"
    assert cli.main(["check", path, "--json", str(out)]) == 0
    printed = capsys.readouterr().out.splitlines()
    (index,) = [i for i, line in enumerate(printed) if line.startswith("UNRESOLVED")]
    assert printed[index].startswith("UNRESOLVED spelled at claims.py:")
    assert printed[index].endswith(
        ": rests on claim:helpers.lemma@12, which this ledger does not hold"
    )
    assert printed[index + 1] == (
        "  counted as an assumption; a fact of another file is in that file's ledger, "
        "not this one"
    )
    rows = claims(json.loads(out.read_text(encoding="utf-8")))
    nicomachus = rows[1]["id"]
    assert rows[-1]["rests_on"][:2] == [rows[2]["id"], "claim:helpers.lemma@12"]
    assert rows[-1]["under"] == [nicomachus, "claim:helpers.lemma@12"]
    assert rows[-1]["effective"] == "assumed"
    # a file whose facts rest on facts it holds prints no such line
    assert cli.main(["check", write_file(tmp_path, CITED)]) == 0
    assert "UNRESOLVED" not in capsys.readouterr().out


# {{{ fact ids are keyed by the path of the file that defines them

LEMMA = '''
"""A lemma that a theorem of another file uses."""

from __future__ import annotations

from lanky import claim
from lanky.prelude import Nat


@claim
def lemma(n: Nat) -> n + 0 == n:
    """Named by id in the ledger of the file that uses it."""
'''

USES_LEMMA = '''
"""A theorem that rests on a lemma of another file."""

from __future__ import annotations

from lanky import claim
from lanky.prelude import Nat

{imports}


@claim(uses=[lemma])
def user(n: Nat) -> n * 1 == n:
    """Rests on the imported lemma."""
'''


def _decorated_at(text: str) -> int:
    """The line of a file's first decorator, which is the line its theorem's id names."""
    lines = text.splitlines()
    return next(k for k, line in enumerate(lines, 1) if line.startswith("@claim"))


def test_module_name_reads_the_path_under_its_source_root(tmp_path, monkeypatch) -> None:
    """A file outside a package is its stem, and one inside it the dotted path from the root."""
    from lanky.check import module_name

    plain = _rooted(tmp_path / "plain", 1)
    mod, deep = _package(tmp_path, "lanky_test_names_pkg")
    assert module_name(plain) == "claims"
    assert module_name(mod) == "lanky_test_names_pkg.mod"
    assert module_name(deep) == "lanky_test_names_pkg.sub.deep"
    assert module_name(mod.parent / "__init__.py") == "lanky_test_names_pkg"
    assert module_name(deep.parent / "__init__.py") == "lanky_test_names_pkg.sub"
    # a directory whose name cannot be imported is not a package, whatever it holds
    odd = tmp_path / "not-a-package"
    odd.mkdir()
    (odd / "__init__.py").write_text("", encoding="utf-8")
    (odd / "claims.py").write_text("", encoding="utf-8")
    assert module_name(odd / "claims.py") == "claims"
    # a relative path is read from the working directory, as a check reads it
    monkeypatch.chdir(tmp_path / "project")
    assert module_name("lanky_test_names_pkg/sub/deep.py") == "lanky_test_names_pkg.sub.deep"
    # a function compiled from a string records a file name that names no file
    assert module_name("<string>") is None
    assert module_name(tmp_path / "missing.py") is None
    assert module_name(tmp_path) is None
    # nor does a link that leads back to itself, which Python 3.12 reports as a
    # RuntimeError rather than an OSError
    loop = tmp_path / "loop.py"
    loop.symlink_to(loop)
    assert module_name(loop) is None


def test_module_name_is_read_under_the_files_own_root_and_nothing_more(tmp_path) -> None:
    """The stated limit: two files at one place under two roots share a name.

    A namespace package, a directory with no ``__init__.py``, is not a package
    to a check, so its file is named by its stem, like a file beside it of the
    same name; and two trees with a package of one name give their modules one
    name. Their facts are told apart by ``where`` and the provenance's ``path``,
    which the id does not carry.
    """
    from lanky.check import module_name

    project = tmp_path / "project"
    (project / "nspkg").mkdir(parents=True)
    (project / "helpers.py").write_text("", encoding="utf-8")
    (project / "nspkg" / "helpers.py").write_text("", encoding="utf-8")
    assert module_name(project / "nspkg" / "helpers.py") == "helpers"
    assert module_name(project / "helpers.py") == "helpers"
    for tree in ("a", "b"):
        (tmp_path / tree / "pkg").mkdir(parents=True)
        (tmp_path / tree / "pkg" / "__init__.py").write_text("", encoding="utf-8")
        (tmp_path / tree / "pkg" / "helpers.py").write_text("", encoding="utf-8")
    assert module_name(tmp_path / "a" / "pkg" / "helpers.py") == "pkg.helpers"
    assert module_name(tmp_path / "b" / "pkg" / "helpers.py") == "pkg.helpers"


def test_a_theorem_has_one_id_whether_its_file_is_checked_or_imported(
    tmp_path, monkeypatch, capsys
) -> None:
    """#22: the id in a lemma's own ledger is the id a theorem of another file rests on.

    ``lanky check helpers.py`` imported the file under a name of its own, and
    the id was keyed by ``__module__``, so the lemma was
    ``claim:lanky_checked_<stem>.lemma@12`` in its own ledger and
    ``theorem:<stem>.lemma@12`` in the ``rests_on`` of a file that imports it.
    Both are now read off the file's path.
    """
    import sys

    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    name = "lanky_test_ids_lemma"
    project = tmp_path / "project"
    project.mkdir()
    helper = project / f"{name}.py"
    helper.write_text(LEMMA, encoding="utf-8")
    user = project / "user.py"
    user.write_text(USES_LEMMA.format(imports=f"from {name} import lemma"), encoding="utf-8")
    expected = f"claim:{name}.lemma@{_decorated_at(LEMMA)}"
    out = tmp_path / "out.json"
    try:
        (own,) = claims(check_path(helper))
        (using,) = claims(check_path(user))
        assert own.id == expected
        # and on its own reading of its annotations (#91)
        assert using.rests_on == (expected, using.provenance["faithful"])
        # and it is read off the path, not off where the check was run from
        for directory, relative in ((tmp_path, f"project/{name}.py"), (project, f"{name}.py")):
            monkeypatch.chdir(directory)
            assert [fact.id for fact in claims(check_path(relative))] == [expected]

        assert cli.main(["check", str(user), str(helper), "--json", str(out)]) == 0
        printed = capsys.readouterr().out.splitlines()
        # each file has its own ledger, and the id named is the one the other holds
        unresolved = (
            f"UNRESOLVED user at user.py:{_decorated_at(USES_LEMMA)}: rests on "
            f"{expected}, which this ledger does not hold"
        )
        assert unresolved in printed
        rows = {row["owner"]: row for row in claims(json.loads(out.read_text(encoding="utf-8")))}
        assert rows["lemma"]["id"] == expected
        assert rows["user"]["rests_on"] == [expected, rows["user"]["provenance"]["faithful"]]
    finally:
        sys.modules.pop(name, None)


def test_a_theorem_in_a_package_has_one_id_however_it_is_reached(tmp_path) -> None:
    """Checked directly, imported relatively and imported absolutely: one id.

    A check of a file in a package puts both its own directory and the
    package's root on ``sys.path``, so ``from .helpers import lemma`` and
    ``from helpers import lemma`` both work, and give the module the names
    ``pkg.helpers`` and ``helpers``. The id names the path, ``pkg.helpers``,
    whichever one the file that uses the lemma wrote.
    """
    import sys

    package, helpers = "lanky_test_ids_pkg", "lanky_test_ids_helpers"
    root = tmp_path / "project" / package
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("", encoding="utf-8")
    helper = root / f"{helpers}.py"
    helper.write_text(LEMMA, encoding="utf-8")
    relative = root / "relative.py"
    relative.write_text(
        USES_LEMMA.format(imports=f"from .{helpers} import lemma"), encoding="utf-8"
    )
    absolute = root / "absolute.py"
    absolute.write_text(
        USES_LEMMA.format(imports=f"from {helpers} import lemma"), encoding="utf-8"
    )
    expected = f"claim:{package}.{helpers}.lemma@{_decorated_at(LEMMA)}"
    try:
        (own,) = claims(check_path(helper))
        (by_relative,) = claims(check_path(relative))
        (by_absolute,) = claims(check_path(absolute))
        assert sys.modules[f"{package}.{helpers}"] is not sys.modules[helpers]
    finally:
        for key in [key for key in sys.modules if key.split(".")[0] in (package, helpers)]:
            sys.modules.pop(key, None)
    assert own.id == expected
    assert by_relative.rests_on[0] == by_absolute.rests_on[0] == expected
    assert by_relative.id == f"claim:{package}.relative.user@{_decorated_at(USES_LEMMA)}"


def test_a_theorem_with_no_file_behind_it_keeps_its_module() -> None:
    """A function compiled from a string is keyed by ``__module__``, all there is."""
    from lanky.plugins import registry

    namespace: dict = {"__name__": "lanky_test_generated"}
    with registry.collecting():
        exec(compile(LEMMA, "<generated>", "exec"), namespace)
    assert namespace["lemma"].fact_id == (
        f"claim:lanky_test_generated.lemma@{_decorated_at(LEMMA)}"
    )


FACTORY = """\
from __future__ import annotations

from lanky import claim
from lanky.prelude import Nat

K = 1


def make():
    @claim
    def lemma(n: Nat) -> n + K == n:
        \"\"\"True only for K = 0.\"\"\"
    return lemma


wrong = make()
K = 0
right = make()
"""


def test_two_claims_with_one_id_are_refused_and_fail_the_check(
    tmp_path, monkeypatch, capsys
) -> None:
    """#52: the ledger kept the last claim of a factory and dropped the refuted first one.

    Both claims are written at one line of one file, so they have one id, and
    ``Ledger.add`` replaced the first by the second: one ``tested`` row and
    exit code 0, though ``n + 1 == n`` is false at every ``n``. The first
    claim is checked and kept now, the second is named under the table and
    not checked, and the check fails on the definition whatever the claims
    say.
    """
    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    path = tmp_path / "factory.py"
    path.write_text(FACTORY, encoding="utf-8")
    ledger = check_path(path)
    (fact,) = claims(ledger)
    assert fact.id == "claim:factory.make.<locals>.lemma@10"
    assert fact.statement == "n : Nat |- n + 1 == n"
    assert fact.status is Status.REFUTED
    assert fact.provenance["duplicate_claims"] == ["n : Nat |- n + 0 == n"]
    assert [duplicated.id for duplicated in ledger.duplicated()] == [fact.id]
    out_json = tmp_path / "ledger.json"
    assert cli.main(["check", str(path), "--json", str(out_json)]) == 1
    printed = capsys.readouterr().out
    assert (
        "DUPLICATE make.<locals>.lemma at factory.py:10: 2 claims have the id "
        "claim:factory.make.<locals>.lemma@10\n"
        "  checked, in the table: n : Nat |- n + 1 == n\n"
        "  not checked: n : Nat |- n + 0 == n\n"
        "  each claim needs an id of its own: a definition of its own, or a "
        "__qualname__ of its own before it is decorated\n"
    ) in printed
    assert "REFUTED make.<locals>.lemma at factory.py:10" in printed
    (entry,) = claims(json.loads(out_json.read_text(encoding="utf-8")))
    assert entry["provenance"]["duplicate_claims"] == ["n : Nat |- n + 0 == n"]

    # two claims that are both true fail the check all the same: one of them
    # was never checked, and nothing says it is the same claim
    path = tmp_path / "true" / "factory.py"
    path.parent.mkdir()
    path.write_text(FACTORY.replace("K = 1", "K = 0"), encoding="utf-8")
    (fact,) = claims(check_path(path))
    assert fact.status is Status.TESTED
    assert fact.provenance["duplicate_claims"] == ["n : Nat |- n + 0 == n"]
    assert cli.main(["check", str(path)]) == 1
    assert "DUPLICATE make.<locals>.lemma at factory.py:10" in capsys.readouterr().out


def test_a_definition_with_several_duplicated_facts_gets_one_block(capsys) -> None:
    """A plugin's kernel owns a fact per obligation, and a factory duplicates each of them.

    The definition is named once, with every id under it and the claims of
    each, rather than once per obligation.
    """
    facts = [
        Fact(
            id=f"in-bounds:kernels.make.<locals>.double@8:S0:{access}",
            kind="in-bounds",
            statement=f"{access} is in bounds",
            status=Status.DECIDED,
            where="kernels.py:11",
            owner="make.<locals>.double",
            provenance={"duplicate_claims": [f"{access} is in bounds"]},
        )
        for access in ("read:x[i]", "write:y[i]")
    ]
    ledger = Ledger([*facts, Fact(id="claim:t", kind="claim", statement="t", owner="t")])
    assert cli.CheckVerb._report_duplicates(ledger) is True
    assert capsys.readouterr().out == (
        "\n"
        "DUPLICATE make.<locals>.double at kernels.py:11: several claims have each of the "
        "2 ids below\n"
        "  in-bounds:kernels.make.<locals>.double@8:S0:read:x[i]\n"
        "    checked, in the table: read:x[i] is in bounds\n"
        "    not checked: read:x[i] is in bounds\n"
        "  in-bounds:kernels.make.<locals>.double@8:S0:write:y[i]\n"
        "    checked, in the table: write:y[i] is in bounds\n"
        "    not checked: write:y[i] is in bounds\n"
        "  each claim needs an id of its own: a definition of its own, or a "
        "__qualname__ of its own before it is decorated\n"
    )
    assert cli.CheckVerb._report_duplicates(Ledger(facts[:0])) is False


NAMED_APART = """\
from __future__ import annotations

from lanky import claim
from lanky.plugins import registry
from lanky.prelude import Nat

K = 2


def make(name):
    def statement(n: Nat) -> n + K >= n:
        \"\"\"True for every K that is not negative.\"\"\"
    statement.__qualname__ = name
    return claim(statement)


two = make("claim_two")
K = 0
none = make("claim_none")
registry.register_object(none)
"""


def test_claims_a_factory_names_apart_are_two_facts(tmp_path, monkeypatch, capsys) -> None:
    """A ``__qualname__`` of its own, given before the function is decorated, is an id of its own.

    And an object registered twice is one object: its claims are collected
    once, and are not two claims of one id.
    """
    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    path = tmp_path / "factory.py"
    path.write_text(NAMED_APART, encoding="utf-8")
    ledger = check_path(path)
    assert [fact.owner for fact in claims(ledger)] == ["claim_two", "claim_none"]
    assert [fact.statement for fact in claims(ledger)] == [
        "n : Nat |- n + 2 >= n",
        "n : Nat |- n + 0 >= n",
    ]
    # each read in the module as it was when it was decorated, K = 2 and K = 0
    assert all(fact.status is Status.TESTED for fact in ledger)
    assert not ledger.duplicated()
    assert cli.main(["check", str(path)]) == 0
    assert "DUPLICATE" not in capsys.readouterr().out


# }}}


def test_the_quickstart_shows_the_ledger_citation_prints(capsys) -> None:
    """The quickstart's table for ``examples/citation.py`` is the real one.

    Every statement in the file has a sum in it, which core Lean cannot print,
    so the table is the same with Lean and without it, and both CI jobs hold
    the document to it. So are the lines under it, but for the ``WITHOUT
    LEAN`` line a machine without Lean prints above ``WITHOUT MATHLIB``.
    """
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    lines = (root / "docs" / "quickstart.md").read_text(encoding="utf-8").splitlines()
    start = lines.index("$ uv run lanky check examples/citation.py")
    shown = []
    for line in lines[start + 1 :]:
        if line.startswith(("$ ", "```")):
            break
        shown.append(line)
    assert cli.main(["check", str(root / "examples" / "citation.py")]) == 0
    printed = [line.rstrip() for line in capsys.readouterr().out.splitlines()]
    # a machine without Lean says so above what it lacks with Lean, Mathlib
    assert shown == without_lean_line(printed)


# }}}


# {{{ what stands behind a decision: a citation, a trust class


def test_lanky_check_prints_each_axioms_citation_under_the_table(tmp_path, capsys) -> None:
    """The citation is what stands behind an ``assumed (cited)`` row, so it is shown.

    It used to be in the JSON alone. A citation of several lines is indented
    under its first, and a file with no axiom prints no ``CITED`` line.
    """
    text = CITED.replace(
        '@claim(cite="Nicomachus of Gerasa, Introduction to Arithmetic")',
        '@claim(cite="Nicomachus of Gerasa, Introduction to Arithmetic,\\nbook II, ch. 20")',
    )
    path = write_file(tmp_path, text)
    _gauss, nicomachus, _cubes = claims(check_path(path))
    assert cli.main(["check", path]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert "6 facts: 1 assumed, 5 tested" in lines
    # last, after what the machine lacks to prove the claims (WITHOUT ...)
    assert lines[-3:] == [
        "",
        f"CITED nicomachus at {nicomachus.where}: "
        "Nicomachus of Gerasa, Introduction to Arithmetic,",
        "  book II, ch. 20",
    ]

    assert cli.main(["check", write_file(tmp_path)]) == 1
    assert "CITED" not in capsys.readouterr().out


def test_the_oracle_that_settles_a_fact_leaves_its_trust_class(tmp_path) -> None:
    """The status says what kind of evidence; ``trust_class`` says how far to trust its decider."""
    true_claim, false_claim = claims(check_path(write_file(tmp_path)))
    assert true_claim.provenance["trust_class"] == "test"
    assert false_claim.provenance["trust_class"] == "test"


class Simplifier:
    """A heuristic that decides every theorem it is shown, as a careless simplifier might."""

    name = "simplifier"

    def trust_class(self) -> str:
        return "heuristic"

    def can_establish(self, fact, /) -> bool:
        return fact.kind == "claim"

    def establish(self, fact, /):
        return fact.with_status(Status.DECIDED, self.name)


def test_a_fact_a_heuristic_decides_is_marked_in_the_table_and_the_json(
    tmp_path, monkeypatch, capsys
) -> None:
    """A heuristic is asked before the property tester, and its ``decided`` says what it is.

    Before the ``heuristic`` class existed, an oracle naming it ranked below
    the tester, which refuted ``false_claim`` before the simplifier was asked.
    Now the simplifier is asked first, and the tester still refutes
    ``false_claim``: a counterexample overrules a heuristic's answer, which is
    not guaranteed, and the provenance says whose answer it overruled.
    """
    from lanky.plugins import registry

    registry.load_entry_points()
    monkeypatch.setattr(registry, "oracles", [*registry.oracles, Simplifier()])
    path = write_file(tmp_path)
    true_claim, false_claim = claims(check_path(path))
    assert (true_claim.status, true_claim.decided_by) == (Status.DECIDED, "simplifier")
    assert true_claim.provenance["trust_class"] == "heuristic"
    assert true_claim.is_heuristic
    assert (false_claim.status, false_claim.decided_by) == (Status.REFUTED, "property-test")
    assert false_claim.provenance["trust_class"] == "test"
    assert not false_claim.is_heuristic
    assert false_claim.provenance["overruled"] == "simplifier, a heuristic, decided it"
    assert "n" in false_claim.provenance["counterexample"]
    out = tmp_path / "out.json"
    assert cli.main(["check", path, "--json", str(out)]) == 1
    printed = capsys.readouterr().out
    lines = printed.splitlines()
    # the decision rests on the claim's reading, which the draws tested (#91)
    assert lines[2].startswith("decided (heuristic)  tested     simplifier")
    assert lines[3].startswith("tested               tested     python")
    assert lines[4].startswith("refuted              refuted    property-test")
    heading = f"REFUTED false_claim at {false_claim.where}: {false_claim.statement}"
    block = lines[lines.index(heading) :]
    assert block[1:4] == [
        f"  counterexample: {false_claim.provenance['counterexample']}",
        "  the goal is false at this assignment",
        "  simplifier, a heuristic, decided it, and this draw overrules it",
    ]
    data = claims(json.loads(out.read_text(encoding="utf-8")))
    assert [row["provenance"]["trust_class"] for row in data] == ["heuristic", "test"]


class Hasty:
    """A heuristic that decides every theorem it is shown, the false ones too."""

    name = "hasty"

    def trust_class(self) -> str:
        return "heuristic"

    def can_establish(self, fact, /) -> bool:
        return fact.kind == "claim"

    def establish(self, fact, /):
        return fact.with_status(Status.DECIDED, self.name)


CLOSED_FACTS = '''
from __future__ import annotations

import pymbolic.primitives as prim

from lanky.ledger import Fact
from lanky.plugins import registry
from lanky.rewrites import Rewrite


class Closed(Rewrite):
    """Two statements with no variable and no hypothesis in them, one false."""

    def facts(self):
        return (
            Fact(id="closed:true", kind="claim", statement="1 - 2 < 0",
                 term=prim.Comparison(prim.Sum((1, -2)), "<", 0), owner="true_closed"),
            Fact(id="closed:false", kind="claim", statement="1 - 2 >= 0",
                 term=prim.Comparison(prim.Sum((1, -2)), ">=", 0), owner="false_closed"),
        )


def nothing():
    return None, None


claims = registry.register_object(Closed(nothing))
'''


def test_a_counterexample_overrules_a_heuristic_where_nothing_else_would_look(
    tmp_path, monkeypatch
) -> None:
    """A statement with no hypotheses and no semantics gap is sampled after a heuristic too.

    Only such facts are cross-checked after a decision procedure or a kernel,
    and there a counterexample is only recorded. After a heuristic every fact
    is sampled, and a counterexample stands in place of its answer.
    """
    from lanky.plugins import registry

    registry.load_entry_points()
    # Lean, where it is installed, proves the true statement before the
    # heuristic is asked, which is right and beside the point here.
    tester = [oracle for oracle in registry.oracles if oracle.trust_class() == "test"]
    monkeypatch.setattr(registry, "oracles", [*tester, Hasty()])
    true_closed, false_closed = check_path(write_file(tmp_path, CLOSED_FACTS))
    assert (true_closed.status, true_closed.decided_by) == (Status.DECIDED, "hasty")
    assert "overruled" not in true_closed.provenance
    assert (false_closed.status, false_closed.decided_by) == (Status.REFUTED, "property-test")
    assert false_closed.provenance["overruled"] == "hasty, a heuristic, decided it"


class Flaky:
    """A tester whose draws pass the first time it is asked, and refute every time after."""

    name = "flaky-test"

    def __init__(self) -> None:
        self.asked = 0

    def trust_class(self) -> str:
        return "test"

    def can_establish(self, fact, /) -> bool:
        return fact.kind == "claim"

    def establish(self, fact, /):
        self.asked += 1
        if self.asked == 1:
            return fact.with_status(Status.TESTED, self.name, samples=1, valid=1)
        return fact.with_status(
            Status.REFUTED, self.name, counterexample={"n": 0}, reason="drawn again"
        )


GUARDED = '''
from __future__ import annotations

from lanky import claim
from lanky.prelude import Nat


@claim
def guarded(n: Nat, h: n >= 1) -> n + 0 == n:
    """Its hypothesis holds at almost every draw."""
'''


def test_a_heuristics_answer_is_sampled_once(tmp_path, monkeypatch) -> None:
    """One sample both looks for a counterexample and says what is recorded.

    A fact with hypotheses that a heuristic established used to be sampled
    for a counterexample, and then sampled again to record what sampling
    says about the hypotheses. A tester seeded afresh, or one that keeps
    state, can pass the first time and refute the second, and that
    refutation was only recorded, leaving the heuristic's answer standing
    and the check passing.
    """
    from lanky.plugins import registry

    flaky = Flaky()
    monkeypatch.setattr(registry, "oracles", [flaky, Hasty()])
    (fact,) = claims(check_path(write_file(tmp_path, GUARDED)))
    assert flaky.asked == 1
    assert (fact.status, fact.decided_by) == (Status.DECIDED, "hasty")
    assert "semantics_disagreement" not in fact.provenance


class Leaning:
    """A heuristic that decides every theorem, on a lemma it names and a reason it gives."""

    name = "leaning"

    def trust_class(self) -> str:
        return "heuristic"

    def can_establish(self, fact, /) -> bool:
        return fact.kind == "claim"

    def establish(self, fact, /):
        from dataclasses import replace

        leaning = replace(fact, rests_on=(*fact.rests_on, "lemma"))
        return leaning.with_status(Status.DECIDED, self.name, detail="by the lemma")


def test_what_a_heuristic_added_goes_with_its_overruled_answer(tmp_path, monkeypatch) -> None:
    """The refutation is the tester's, of the fact as it was handed over.

    A heuristic's answer can come with what it rests on and why; once a
    counterexample overrules it, neither is what the refuted fact rests on,
    and only ``overruled`` says what the heuristic had answered.
    """
    from lanky.plugins import registry

    registry.load_entry_points()
    tester = [oracle for oracle in registry.oracles if oracle.trust_class() == "test"]
    monkeypatch.setattr(registry, "oracles", [*tester, Leaning()])
    true_claim, false_claim = claims(check_path(write_file(tmp_path)))
    reading = true_claim.provenance["faithful"]
    assert (true_claim.status, true_claim.rests_on) == (Status.DECIDED, ("lemma", reading))
    assert true_claim.provenance["detail"] == "by the lemma"
    assert (false_claim.status, false_claim.decided_by) == (Status.REFUTED, "property-test")
    assert false_claim.rests_on == ()
    assert "detail" not in false_claim.provenance
    assert false_claim.provenance["overruled"] == "leaning, a heuristic, decided it"


class RashSimplifier:
    """A heuristic that says every set of hypotheses is inconsistent."""

    name = "rash-simplifier"

    def trust_class(self) -> str:
        return "heuristic"

    def can_establish(self, fact, /) -> bool:
        return fact.kind == "hypotheses"

    def establish(self, fact, /):
        return fact.with_status(Status.PROVED, self.name)


RARE = '''
from __future__ import annotations

from lanky import claim
from lanky.prelude import Nat


@claim
def rare(n: Nat, h: n == 1000) -> n + 0 == n:
    """Its hypothesis holds only where the sampler does not look."""
'''


def test_a_heuristic_is_not_enough_to_make_a_fact_vacuous(tmp_path, monkeypatch, capsys) -> None:
    """A vacuous fact fails the check, and a heuristic's answer is not guaranteed.

    A counterexample overrules a heuristic elsewhere, and where no draw
    satisfies the hypotheses there is none to be had. So only a decision
    procedure or a kernel is asked whether the hypotheses are inconsistent,
    and here the fact keeps its warning.
    """
    from lanky.plugins import registry

    registry.load_entry_points()
    monkeypatch.setattr(registry, "oracles", [*registry.oracles, RashSimplifier()])
    path = write_file(tmp_path, RARE)
    (fact,) = claims(check_path(path))
    assert not fact.is_vacuous
    assert fact.provenance["unsatisfied"]
    assert cli.main(["check", path]) == 0
    assert "WARNING rare at claims.py:" in capsys.readouterr().out


# }}}
