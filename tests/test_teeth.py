"""``lanky check --teeth``: a strong claim rejects small changes, and a weak one is named."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

from lanky import cli
from lanky.teeth import Change, ClaimTeeth, check_teeth
from lanky.teeth._changes import changes_to, choose
from lanky.teeth._worker import check_claims

HEAD = """\
from __future__ import annotations

from lanky import Fin, Fn, Nat, Real, claim, sum

"""
ENERGY = (
    HEAD
    + '''
def energy(u, n):
    """Half the sum of the squares of the first n values."""
    return sum(u[i] * u[i] for i in Fin[n]) / 2


@claim
def one_more_value(n: Nat, u: Fn[Nat, Real]) -> (
    energy(u, n + 1) == energy(u, n) + u[n] * u[n] / 2
):
    """Strong: it says what each value adds."""


@claim
def agrees_with_itself(n: Nat, u: Fn[Nat, Real]) -> energy(u, n) - energy(u, n) == 0:
    """Weak: true whatever energy computes."""


@claim
def gauss(n: Nat) -> 2 * sum(i for i in Fin[n + 1]) == n * (n + 1):
    """About no function of this file."""
'''
)


@pytest.fixture
def energy(tmp_path: Path) -> Path:
    path = tmp_path / "energy.py"
    path.write_text(ENERGY, encoding="utf-8")
    return path


# {{{ the changes


def _changed(line: str) -> set[tuple[str, str]]:
    source = f"def f(a, b, n):\n    {line}\n"
    return {(change.what, change.after) for change in changes_to(source, {"f"})}


@pytest.mark.parametrize(
    ("line", "what", "after"),
    [
        ("return a + b", "an operator changed", "return a - b"),
        ("return a + b", "a term dropped", "return a"),
        ("return a - b", "a term dropped", "return -b"),
        ("return (a + b) * (a - b)", "an operator changed", "return (a + b) + (a - b)"),
        ("return (a + b) * (a - b)", "a factor dropped", "return (a - b)"),
        ("return (a + b) * (a - b)", "a term dropped", "return (a + b) * (-b)"),
        ("return -(a + b)", "a sign dropped", "return (a + b)"),
        ("return a[3]", "off by one", "return a[4]"),
        ("return a[3]", "off by one", "return a[2]"),
        ("return a[0.5]", "a constant changed", "return a[1.5]"),
        ("return a < b", "a comparison changed", "return a <= b"),
        ("return a if n > 0 else b", "a guard removed", "return a if True else b"),
        ("return a and b and n", "a guard weakened", "return b and n"),
        ("return a and b and n", "a guard weakened", "return a and n"),
        ("return a[b, n]", "two indices swapped", "return a[n, b]"),
        ("return a[1:n, b]", "two indices swapped", "return a[b, 1:n]"),
        ("return g(a, (b))", "two arguments swapped", "return g(b, (a))"),
        ("return list(range(n))", "a bound off by one", "return list(range(n - 1))"),
        ("return [i for i in Fin[n]]", "a bound off by one", "return [i for i in Fin[n + 1]]"),
        ("return [i for i in a if b]", "a guard removed", "return [i for i in a if True]"),
        ("return min(a, b)", "min and max, or any and all, swapped", "return max(a, b)"),
        ("a += b", "an update dropped", "pass"),
        ("a += b", "an operator changed", "a -= b"),
    ],
)
def test_each_kind_of_change(line: str, what: str, after: str) -> None:
    assert (what, after) in _changed(line)


def test_a_change_keeps_the_lines_where_they_were() -> None:
    source = 'def é(a):\n    "ü"\n    x = g(\n        "ö",\n        a + 1,\n    )\n    return x\n'
    changes = changes_to(source, {"é"})
    assert changes
    assert {change.source.count("\n") for change in changes} == {source.count("\n")}
    assert all(change.source.endswith("return x\n") for change in changes)
    for change in changes:
        assert change.source.split("\n")[change.line - 1].strip() == change.after


def test_a_change_that_compiles_to_the_same_code_is_left_out() -> None:
    assert ("two arguments swapped", "return g(a, a)") not in _changed("return g(a, a)")
    assert _changed("return 1 * 1") == {
        ("an operator changed", "return 1 + 1"),
        ("off by one", "return 0 * 1"),
    }


def test_the_text_of_an_f_string_an_annotation_and_a_docstring_are_left_alone() -> None:
    source = 'def f(a: g[1]) -> g[2]:\n    "3 + 4"\n    x: g[5] = f"{a + 6}"\n    return x\n'
    assert changes_to(source, {"f"}) == []


def test_the_budget_is_spread_and_the_seed_repeats_it() -> None:
    source = "def f(a):\n    return a + 1 + 2 + 3 + 4\n\n\ndef g(a):\n    return -a\n"
    every = changes_to(source, {"f", "g"})
    some = choose(every, 5, 0)
    assert len(some) == 5 and some == choose(every, 5, 0)
    assert {change.owner for change in some} == {"f", "g"}
    assert any(choose(every, 5, seed) != some for seed in range(1, 6))


# }}}


def test_a_strong_claim_has_teeth_and_a_weak_one_does_not(energy: Path) -> None:
    before = energy.read_bytes()
    report = check_teeth(energy, budget=100)
    strong, weak, other = report.claims
    assert report.possible == len(report.tried)
    assert (strong.name, strong.verdict) == ("one_more_value", "teeth")
    assert (weak.name, weak.verdict, weak.rejected) == ("agrees_with_itself", "NO TEETH", ())
    assert weak.passed
    assert (other.verdict, other.not_judged) == ("not judged", "it calls no function of this file")
    assert report.toothless == (weak,)
    rejected = {(change.what, change.after) for change in strong.rejected}
    assert ("off by one", "return sum(u[i] * u[i] for i in Fin[n]) / 3") in rejected
    assert ("a factor dropped", "return sum(u[i] for i in Fin[n]) / 2") in rejected
    assert set(report.survived).isdisjoint(strong.rejected)
    # the file, and its directory, are as they were
    assert energy.read_bytes() == before
    assert [entry.name for entry in energy.parent.iterdir()] == ["energy.py"]


def test_the_same_seed_gives_the_same_report(energy: Path) -> None:
    one, two = (check_teeth(energy, budget=3, seed=4) for _ in range(2))
    assert one == two and len(one.tried) == 3
    assert "3 of" in str(one) and f"(--budget {one.possible} tries all)" in str(one)


def test_one_change_is_too_few_to_call_a_claim_toothless(energy: Path) -> None:
    (claim,) = check_teeth(energy, budget=1, only="agrees").claims
    assert (claim.verdict, claim.tried, claim.more) == ("unclear", 1, True)
    report = check_teeth(energy, budget=1, only="agrees")
    assert "rejected 0 of 1; a larger --budget tries more" in str(report)


def test_a_survivor_is_listed_and_may_be_equivalent(tmp_path: Path) -> None:
    path = tmp_path / "sizes.py"
    path.write_text(
        HEAD
        + "def area(w, h):\n    return w * h\n\n\n"
        + "@claim\ndef grows(w: Nat, h: Nat) -> area(w, h) <= area(w, h + 1):\n    pass\n",
        encoding="utf-8",
    )
    report = check_teeth(path)
    (grows,) = report.claims
    assert {change.after for change in report.survived} == {
        "return w", "return h", "return w + h",
    }  # fmt: skip
    assert grows.verdict == "NO TEETH"
    assert "Survived, may be equivalent (3). No claim judged here rejects:" in str(report)


def test_a_change_no_statement_shows_is_not_counted(tmp_path: Path) -> None:
    path = tmp_path / "unused.py"
    path.write_text(
        HEAD
        + "def f(x, flag=False):\n    if flag:\n        return x + 1\n    return 2 * x\n\n\n"
        + "@claim\ndef doubled(x: Nat) -> f(x) == x + x:\n    pass\n",
        encoding="utf-8",
    )
    report = check_teeth(path)
    (doubled,) = report.claims
    assert doubled.verdict == "teeth" and not doubled.passed
    assert "return x - 1" in {change.after for change in report.unseen}
    assert not report.survived


def test_a_change_that_never_ends_is_stopped(tmp_path: Path) -> None:
    path = tmp_path / "halves.py"
    path.write_text(
        HEAD
        + "def halvings():\n    n, count = 8, 0\n    while n > 1:\n"
        + "        n = n // 2\n        count += 1\n    return count\n\n\n"
        + "@claim\ndef three(x: Nat) -> x + halvings() == x + 3:\n    pass\n",
        encoding="utf-8",
    )
    report = check_teeth(path, seconds=8)
    (three,) = report.claims
    assert three.verdict == "teeth"
    stopped = [change.after for change, why in report.not_tried if "stopped after 8" in why]
    assert "n = n // 1" in stopped


def test_a_change_the_file_does_not_import_under_is_not_counted(tmp_path: Path) -> None:
    path = tmp_path / "table.py"
    path.write_text(
        HEAD
        + "def last(row):\n    return row[2]\n\n\nLAST = last((1, 2, 5))\n\n\n"
        + "@claim\ndef five(x: Nat) -> x + last((1, 2, 5)) == x + 5:\n    pass\n",
        encoding="utf-8",
    )
    report = check_teeth(path)
    assert [why for _change, why in report.not_tried] == ["IndexError: tuple index out of range"]
    assert report.claims[0].verdict == "teeth"


def _rejected(path: Path, body: str) -> dict[str, tuple[str, int]]:
    path.write_text(HEAD.replace("claim,", "claim, condition,") + body, encoding="utf-8")
    report = check_teeth(path, budget=100)
    return {claim.name: (claim.verdict, len(claim.rejected)) for claim in report.claims}


def test_a_change_to_a_condition_is_seen(tmp_path: Path) -> None:
    # the statement says "under small (ok)", which does not show the bound
    found = _rejected(
        tmp_path / "under.py",
        "def limit():\n    return 2\n\n\n"
        "@condition\ndef small(x: Nat, ok: x < limit()):\n    pass\n\n\n"
        "with small as (x, ok):\n\n"
        "    @claim\n    def fits(y: Nat) -> x + y <= y + 1:\n        pass\n",
    )
    assert found == {"fits": ("teeth", 1)}


def test_a_change_is_seen_through_a_value_of_the_module(tmp_path: Path) -> None:
    found = _rejected(
        tmp_path / "value.py",
        "def last():\n    return 5\n\n\nLAST = last()\n\n\n"
        "@claim\ndef five(x: Nat) -> x + LAST == x + 5:\n    pass\n",
    )
    assert found == {"five": ("teeth", 2)}


def test_a_claim_it_cannot_follow_is_not_said_to_call_nothing(tmp_path: Path) -> None:
    path = tmp_path / "hidden.py"
    path.write_text(
        HEAD
        + "def f(x):\n    return x + 1\n\n\n"
        + "if True:\n\n    @claim\n    def c(x: Nat) -> f(x) == x + 1:\n        pass\n",
        encoding="utf-8",
    )
    (claim,) = check_teeth(path).claims
    assert claim.not_judged.startswith("its functions were not found")


def test_few_answers_beside_undecided_ones_are_unclear() -> None:
    change = Change("f", 1, "off by one", "1", "2", "")
    assert ClaimTeeth("c", passed=(change,)).verdict == "NO TEETH"
    assert ClaimTeeth("c", passed=(change,), undecided=(change,)).verdict == "unclear"


def test_an_import_that_misses_the_change_is_refused(energy: Path, monkeypatch) -> None:
    import types

    from lanky import check

    stale = types.ModuleType("stale")
    monkeypatch.setattr(check, "import_path", lambda _path: stale)
    said = check_claims(energy, {"source": ENERGY, "hiding": []}, {})
    assert said == {"error": "the import did not read the changed text"}


@pytest.mark.parametrize(
    ("claim", "why"),
    [
        ("@claim\ndef c(x: Nat) -> f(x) == x:", "it fails before anything is changed"),
        ('@claim(cite="A. Author 1999")\ndef c(x: Nat) -> f(x) >= x:', "it is taken on a citation"),
    ],
)
def test_a_claim_that_does_not_hold_here_is_not_judged(tmp_path: Path, claim, why) -> None:
    path = tmp_path / "broken.py"
    path.write_text(HEAD + f"def f(x):\n    return x + 1\n\n\n{claim}\n    pass\n", "utf-8")
    report = check_teeth(path)
    assert [(c.verdict, c.not_judged) for c in report.claims] == [("not judged", why)]
    assert not report.tried


# {{{ the command


def test_the_command_prints_the_report(energy: Path, tmp_path: Path, capsys) -> None:
    out = tmp_path / "teeth.json"
    assert cli.main(["check", "--teeth", "--json", str(out), str(energy)]) == 0
    printed = capsys.readouterr().out
    assert "NO TEETH    agrees_with_itself  rejected 0 of " in printed
    assert "teeth       one_more_value      rejected " in printed
    (report,) = json.loads(out.read_text(encoding="utf-8"))
    assert [claim["verdict"] for claim in report["claims"]] == ["teeth", "NO TEETH", "not judged"]


def test_strict_fails_on_a_claim_without_teeth(energy: Path, capsys) -> None:
    flags = ["check", "--teeth", "--strict", "--budget", "4", str(energy)]
    assert cli.main([*flags, "-k", "agrees"]) == 1
    assert cli.main([*flags, "-k", "one_more"]) == 0
    assert "agrees_with_itself" not in capsys.readouterr().out.split("energy.py:")[2]


def test_budget_and_seed_go_with_teeth(energy: Path, capsys) -> None:
    assert cli.main(["check", "--budget", "4", str(energy)]) == 2
    assert "--budget goes with --teeth" in capsys.readouterr().out
    assert cli.main(["check", "--teeth", "--budget", "0", str(energy)]) == 2
    capsys.readouterr()
    assert cli.main(["check", "--teeth", "--only", "agrees", str(energy)]) == 2
    assert "--teeth takes -k NAME and not --only" in capsys.readouterr().out


def test_a_file_that_does_not_import_is_said(tmp_path: Path, capsys) -> None:
    path = tmp_path / "bad.py"
    path.write_text("raise ValueError('no mesh')\n", encoding="utf-8")
    assert cli.main(["check", "--teeth", str(path)]) == 1
    assert "could not be checked as it is: ValueError: no mesh" in capsys.readouterr().out


def test_the_page_shows_what_the_command_prints(tmp_path: Path, capsys) -> None:
    page = (Path(__file__).parent.parent / "docs" / "teeth.md").read_text(encoding="utf-8")
    source, more, _api = re.findall(r"```python\n(.*?)```", page, re.DOTALL)
    command = r"\$ lanky check --teeth energy.py"
    (shown,) = re.findall(rf"```console\n{command}\n(.*?)```", page, re.DOTALL)
    path = tmp_path / "energy.py"
    path.write_text(source, encoding="utf-8")
    assert cli.main(["check", "--teeth", str(path)]) == 0
    assert capsys.readouterr().out == shown
    # the claim the page adds rejects what survived
    path.write_text(f"{source}\n\n{more}", encoding="utf-8")
    report = check_teeth(path)
    assert not report.survived and len(report.claims[-1].rejected) == 7


# }}}


def test_no_child_is_left(energy: Path) -> None:
    if not os.path.isdir("/proc"):
        pytest.skip("needs /proc")
    check_teeth(energy, budget=2)
    commands = [
        entry.read_bytes() for entry in Path("/proc").glob("[0-9]*/cmdline") if _readable(entry)
    ]
    assert not any(b"lanky.teeth._worker" in c and str(energy).encode() in c for c in commands)


def _readable(entry: Path) -> bool:
    try:
        entry.read_bytes()
    except OSError:
        return False
    return True


# }}}
