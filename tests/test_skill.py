"""The skill for coding agents: its front matter, its links, and its examples, run."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

from lanky import cli

ROOT = Path(__file__).resolve().parent.parent
SKILL = ROOT / "skills" / "idiomatic-lanky"
PAGE = (SKILL / "SKILL.md").read_text(encoding="utf-8")
FAILURES = (SKILL / "failures.md").read_text(encoding="utf-8")


def _blocks(page: str, fence: str) -> list[str]:
    return re.findall(rf"^```{fence}\n(.*?)^```$", page, re.M | re.S)


# The page's examples and answers, in the order it shows them.
TOO_WIDE, HEAT, OFFSETS = _blocks(PAGE, "python")
BREAKS, TESTED, TEETH, PROVED = _blocks(PAGE, "console")
FALSE, FALSE_STEP, LOOSE_STEP, LEFT_OPEN = _blocks(FAILURES, "console")


def _check(directory: Path, source: str, shown: str, capsys) -> int:
    """Run the command ``shown`` begins with on ``source``, and compare the answer."""
    command, *answer = shown.splitlines()
    dollar, program, *arguments = command.split()
    assert (dollar, program) == ("$", "lanky")
    *arguments, name = arguments
    path = directory / name
    path.write_text(source, encoding="utf-8")
    code = cli.main([*arguments, str(path)])
    assert capsys.readouterr().out.strip().splitlines() == answer
    return code


def _edit(source: str, old: str, new: str) -> str:
    assert source.count(old) == 1, old
    return source.replace(old, new)


@pytest.fixture
def no_lean(monkeypatch) -> None:
    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")


def test_the_front_matter_names_the_skill() -> None:
    _, front, _ = PAGE.split("---\n", 2)
    fields = dict(line.split(": ", 1) for line in front.splitlines())
    assert set(fields) == {"name", "description"}
    assert fields["name"] == SKILL.name
    assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", fields["name"])
    # The limit of the Agent Skills format. A plain YAML scalar holds no ": ".
    assert 0 < len(fields["description"]) <= 1024
    assert ": " not in fields["description"]


def test_every_link_leads_somewhere() -> None:
    for page in SKILL.glob("*.md"):
        for target in re.findall(r"\]\(([^)\s]+)\)", page.read_text(encoding="utf-8")):
            repository = "https://github.com/xywei/lanky/blob/main/"
            path, _, anchor = target.partition("#")
            if path.startswith(repository):
                found = ROOT / path.removeprefix(repository)
            else:
                # An agent may have only the skill's directory.
                found = page.parent / path
                assert found.parent == SKILL, target
            assert found.is_file(), target
            if anchor:
                headings = re.findall(r"^#+ (.*)$", found.read_text(encoding="utf-8"), re.M)
                assert anchor in {h.lower().replace(" ", "-") for h in headings}, target


def test_every_option_it_names_exists(capsys) -> None:
    with pytest.raises(SystemExit):
        cli.main(["check", "--help"])
    options = capsys.readouterr().out
    named = set(re.findall(r"(?<![-\w])--?[a-z][a-z-]*", " ".join(re.findall(r"`[^`\n]+`", PAGE))))
    assert {"--strict", "--no-lean", "--table", "--steps", "--only", "--teeth"} <= named
    for option in named:
        assert option in options, option


def test_the_skill_ships_in_the_source_and_not_in_the_package() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert "/skills" in project["tool"]["hatch"]["build"]["targets"]["sdist"]["include"]
    assert not list((ROOT / "src").rglob("SKILL.md"))
    assert "skills/idiomatic-lanky/SKILL.md" in (ROOT / "README.md").read_text(encoding="utf-8")


def test_the_claim_breaks_then_holds_then_shows_its_teeth(tmp_path, capsys, no_lean) -> None:
    for name, source, shown, code in (
        ("red", TOO_WIDE, BREAKS, 1),
        ("again", TOO_WIDE, FALSE, 1),
        ("green", HEAT, TESTED, 0),
        ("teeth", _edit(HEAT, "r <= 1 / 2", "r <= 1"), TEETH, 1),
    ):
        directory = tmp_path / name
        directory.mkdir()
        assert _check(directory, source, shown, capsys) == code, name


def test_a_loose_claim_passes_for_a_wrong_scheme(tmp_path, capsys, no_lean) -> None:
    """Rule 5: with room on the right side, the check cannot see a wrong coefficient."""
    wrong = _edit(HEAT, "left - 2 * u", "left - 3 * u")
    for name, source, code in (
        ("tight", wrong, 1),
        ("loose", _edit(wrong, "max(left, u, right)", "max(left, u, right) + 1000"), 0),
    ):
        path = tmp_path / name / "heat.py"
        path.parent.mkdir()
        path.write_text(source, encoding="utf-8")
        assert cli.main(["check", str(path)]) == code, name


def test_lanky_breaks_the_formula_itself(tmp_path, capsys, no_lean) -> None:
    """Rule 5: ``--teeth`` changes the functions of the file, and only those."""
    head, formula = "@claim\n", "u + r * (left - 2 * u + right)"
    step = f"def heat_step(left, u, right, r):\n    return {formula}\n\n\n"
    path = tmp_path / "heat.py"
    path.write_text(TOO_WIDE, encoding="utf-8")
    assert cli.main(["check", "--teeth", str(path)]) == 0
    assert "not judged  no_new_maximum" in capsys.readouterr().out
    called = _edit(TOO_WIDE, formula, "heat_step(left, u, right, r)")
    called = _edit(called, "r: Real)", "r: Real, stable: 0 <= r <= 1 / 2)")
    path.write_text(_edit(called, head, step + head), encoding="utf-8")
    assert cli.main(["check", "--teeth", "--strict", str(path)]) == 0
    assert "  teeth       no_new_maximum  rejected " in capsys.readouterr().out


def test_an_open_step_shows_its_goal(tmp_path, capsys, no_lean) -> None:
    """``by(...)`` fails the check, and prints what is left to show."""
    last = "by(step[r - 1], offsets_not_negative.conclusion[r - 1])"
    command, answer = LEFT_OPEN.splitlines()
    path = tmp_path / "offsets.py"
    path.write_text(_edit(OFFSETS, last, "by(...)"), encoding="utf-8")
    assert command == "$ lanky check --no-lean offsets.py"
    assert cli.main(["check", "--no-lean", str(path)]) == 1
    said = capsys.readouterr().out
    assert said.splitlines()[0] == answer
    for part in ("It is to show", "offset[r] >= 0", "Known here:", "yield by(start, step)"):
        assert part in said


def test_a_tested_claim_does_not_pass_strict(tmp_path, no_lean) -> None:
    path = tmp_path / "heat.py"
    path.write_text(HEAT, encoding="utf-8")
    assert cli.main(["check", str(path)]) == 0
    assert cli.main(["check", "--strict", str(path)]) == 1


def test_a_false_step_is_found_without_lean(tmp_path, capsys, no_lean) -> None:
    step = "            yield by(step[r - 1], "
    wrong = f"            assert offset[r] == offset[r - 1], by(step[r - 1])\n{step}"
    assert _check(tmp_path, _edit(OFFSETS, step, wrong), FALSE_STEP, capsys) == 1


@pytest.mark.usefixtures("lean_session")
def test_lean_proves_the_offsets_and_sees_a_missing_fact(tmp_path, capsys) -> None:
    for name, source, shown, code in (
        ("proved", OFFSETS, PROVED, 0),
        (
            "missing",
            _edit(OFFSETS, ", offsets_not_negative.conclusion[r - 1])", ")"),
            LOOSE_STEP,
            1,
        ),
    ):
        directory = tmp_path / name
        directory.mkdir()
        assert _check(directory, source, shown, capsys) == code, name


def test_strict_passes_a_file_without_claims(tmp_path, capsys, no_lean) -> None:
    """Rule 3: exit 0 says nothing when ``@claim`` was forgotten."""
    path = tmp_path / "heat.py"
    path.write_text(_edit(TOO_WIDE, "@claim\n", ""), encoding="utf-8")
    assert cli.main(["check", "--strict", str(path)]) == 0
    assert "nothing to check" in capsys.readouterr().out
    assert "`nothing to check`" in PAGE


@pytest.mark.usefixtures("lean_session")
def test_lean_sees_conditions_that_contradict_each_other(tmp_path, capsys) -> None:
    path = tmp_path / "small.py"
    path.write_text(
        "from __future__ import annotations\n\nfrom lanky import Nat, claim\n\n\n"
        "@claim\ndef small(n: Nat, low: n > 5, high: n < 3) -> n == 7:\n"
        '    """A claim about nothing."""\n',
        encoding="utf-8",
    )
    assert cli.main(["check", "--table", str(path)]) == 1
    assert "proved (vacuous)" in capsys.readouterr().out
    assert cli.main(["check", str(path)]) == 1
    said = capsys.readouterr().out.splitlines()[0].removeprefix("small ")
    assert f"`{said}`" in PAGE
    assert f"`{said}`" in FAILURES


@pytest.mark.parametrize(
    ("signature", "said", "code"),
    [
        ("x: Real, h: 0 < x & x < 1) -> x * x < x", "nothing here could prove it or try it", 0),
        ("x: Real, h: (0 < x) & (x < 1)) -> x * x < x", "true at all", 0),
        ("x: Real, h: 0 < x < 1) -> x * x < x", "true at all", 0),
        ("x: Real, a: x > 1, b: x < 0) -> x == 7", "no input tried here meets its conditions", 0),
        ("n: Nat) -> n + m >= n", "m is not defined", 0),
        ("n: Nat) -> n - 1 >= 0", "Add n > 0: then it is true at all 200 points", 1),
        ("x: Real, h: x > 0 and x < 1) -> x * x < x", "the truth value of the symbolic", 1),
    ],
)
def test_the_messages_it_explains(tmp_path, capsys, no_lean, signature, said, code) -> None:
    path = tmp_path / "small.py"
    path.write_text(
        "from __future__ import annotations\n\nfrom lanky import Nat, Real, claim\n\n\n"
        f'@claim\ndef small({signature}:\n    """A small claim."""\n',
        encoding="utf-8",
    )
    assert cli.main(["check", str(path)]) == code
    shown = capsys.readouterr()
    assert said in shown.out + shown.err
    assert said.split(" n > 0")[0] in FAILURES or said == "true at all"
