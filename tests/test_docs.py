"""The README's and the documentation's small files, as a reader writes them, are real runs.

The README has a reader write ``upwind.py``. The quickstart has
``upwind_step.py``, the CFL story, red and then green; ``docs/conditions.md``
has ``between.py``, the three things a ``with`` assumes; and
``docs/proofs.md`` has ``table.py``, a written proof over tables of integers,
which core Lean checks. Each file is written here from the page's own
snippets, and each block the page shows under it is held to what
``lanky check --table`` prints: the table, the line that says what the native run
did without Lean, a step written wrong, and each refusal, at its line.

The CFL story, the forms and every refusal read the same with core Lean and
without it, so they run either way. The proof's ``proved`` row and the
report of a step that does not follow need Lean, and skip without it, or
fail where ``LANKY_LEAN_TEST_REQUIRED`` says Lean was promised.

The last tests hold the links between the pages, the old anchors of the
quickstart and the index of the examples.
"""

from __future__ import annotations

import doctest
import os
import re
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from lanky import cli

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
QUICKSTART = ROOT / "docs" / "quickstart.md"
#: The pages whose blocks the markers below are looked up in, in this order.
PAGES = (QUICKSTART, *(ROOT / "docs" / name for name in ("conditions.md", "proofs.md")))


def _lines() -> list[str]:
    return [line for page in PAGES for line in page.read_text(encoding="utf-8").splitlines()]


def _after(marker: str) -> int:
    """The index of the first line of the pages that contains ``marker``."""
    lines = _lines()
    at = next((index for index, line in enumerate(lines) if marker in line), None)
    assert at is not None, f"the documentation no longer says {marker!r}"
    return at


def _fenced(fence: str, marker: str) -> list[str]:
    """The first ``fence`` block after ``marker``, its lines without the fence's indent."""
    lines = _lines()
    at = _after(marker)
    start = next(i for i in range(at, len(lines)) if lines[i].strip() == f"```{fence}")
    indent = len(lines[start]) - len(lines[start].lstrip())
    end = next(i for i in range(start + 1, len(lines)) if lines[i].strip() == "```")
    return [line[indent:].rstrip() for line in lines[start + 1 : end]]


def _python(marker: str) -> str:
    """The first python block after ``marker``, as source."""
    return "\n".join(_fenced("python", marker)) + "\n"


def _console(marker: str) -> list[str]:
    """What the first console block after ``marker`` shows its command printing."""
    block = _fenced("console", marker)
    assert block[0].startswith("$ "), block[0]
    return block[1:]


def _text(anchor: str) -> list[str]:
    """The text block of the pages that holds the line ``anchor``."""
    lines = _lines()
    at = next((i for i, line in enumerate(lines) if line.strip() == anchor.strip()), None)
    assert at is not None, f"the documentation no longer shows {anchor!r}"
    start = max(i for i in range(at + 1) if lines[i].strip() == "```text")
    indent = len(lines[start]) - len(lines[start].lstrip())
    end = next(i for i in range(at, len(lines)) if lines[i].strip() == "```")
    return [line[indent:].rstrip() for line in lines[start + 1 : end]]


def _check(directory: Path, name: str, source: str, capsys, code: int, *flags: str) -> list[str]:
    """``lanky check --table`` on ``source`` written as ``directory/name``, as the lines it prints.

    Each file gets a directory of its own, so that no import of one is taken
    for another, and the check has to exit with ``code``.
    """
    directory.mkdir()
    path = directory / name
    path.write_text(source, encoding="utf-8")
    assert cli.main(["check", *(flags or ("--table",)), str(path)]) == code
    return [line.rstrip() for line in capsys.readouterr().out.splitlines()]


def _holds(shown: list[str], printed: list[str]) -> None:
    """``shown``, its ``...`` lines aside, is printed in order, each run of lines together."""
    runs: list[list[str]] = [[]]
    for line in shown:
        if line == "...":
            runs.append([])
        else:
            runs[-1].append(line)
    at = 0
    for run in (run for run in runs if run):
        found = next(
            (i for i in range(at, len(printed) - len(run) + 1) if printed[i : i + len(run)] == run),
            None,
        )
        assert found is not None, ("\n".join(run), "\n".join(printed))
        at = found + len(run)


@pytest.fixture(scope="module")
def lean() -> Iterator[object]:
    """Core Lean, or a skip saying why not: a failure where Lean was promised."""
    from lanky.oracles.lean import LeanOracle

    def without(reason: str) -> None:
        if os.environ.get("LANKY_LEAN_TEST_REQUIRED"):
            pytest.fail(f"LANKY_LEAN_TEST_REQUIRED is set, but {reason}", pytrace=False)
        pytest.skip(reason)

    if os.environ.get("LANKY_LEAN_DISABLE"):
        without("the Lean oracle is disabled by LANKY_LEAN_DISABLE")
    oracle = LeanOracle(timeout=float(os.environ.get("LANKY_LEAN_TEST_TIMEOUT", "120")))
    available, reason = oracle.availability()
    if not available:
        without(f"no Lean oracle here: {reason}")
    if not oracle.session.start():
        without(f"the Lean REPL could not be built: {oracle.session.error}")
    yield oracle
    oracle.session.close()


# {{{ named conditions


def _red() -> str:
    return _python("this in `upwind_step.py`")


def _green() -> str:
    red = _red()
    at = red.index("@claim\ndef upwind_bounded")
    return red[:at] + _python("So put the claim under it")


def test_the_cfl_story_is_red_with_the_condition_named(tmp_path, capsys) -> None:
    """``upwind_bounded`` for every Courant number is refuted, and ``cfl`` named as the fix."""
    printed = _check(tmp_path / "red", "upwind_step.py", _red(), capsys, 1)
    assert printed == _console("That is false, and the check")


def test_the_cfl_story_is_green_under_the_condition(tmp_path, capsys) -> None:
    """Under ``with cfl as (nu, stable)`` the claim holds at every draw; the table is shown."""
    printed = _check(tmp_path / "green", "upwind_step.py", _green(), capsys, 0)
    shown = _console("So put the claim under it")
    assert printed[: len(shown)] == shown


def test_the_three_things_a_with_assumes(tmp_path, capsys) -> None:
    """A condition, another claim's conditions, and a whole claim, each in its row."""
    source = _python("Put this in `between.py`")
    printed = _check(tmp_path / "forms", "between.py", source, capsys, 0)
    shown = _console("Put this in `between.py`")
    assert printed[: len(shown)] == shown


def test_a_claim_with_no_goal_is_refused_naming_condition() -> None:
    """``docs/proofs.md`` quotes the refusal of a claim with no goal; it is the one raised."""
    from lanky import claim
    from lanky.prelude import Real

    def cfl(nu: Real, stable: (0 <= nu) & (nu <= 1)):  # noqa: ANN202, F821 - a claim written wrong
        """The CFL condition: the Courant number is between 0 and 1."""

    with pytest.raises(TypeError) as raised:
        claim(cfl)
    message = " ".join(str(raised.value).split())
    quoted = message[message.index("a claim needs a goal") :]
    assert quoted.endswith("A named set of assumptions with no goal is a @condition")
    assert quoted in " ".join(" ".join(_lines()).split())


# }}}


# {{{ a written proof


def _table() -> str:
    return _python("Put this in `table.py`")


#: The last case of ``table.py`` as the page has it, which the variants replace.
LAST_CASE = (
    "        else:\n"
    "            yield by(recurrence, compressed_taylor.conclusion[a - 2, b + 2], pde)\n"
)


def _variant(old: str, new: str) -> str:
    source = _table()
    assert source.count(old) == 1, old
    return source.replace(old, new)


#: The line under the table that says what the native run did, without Lean.
NOT_CHECKED = (
    "NOT CHECKED compressed_taylor at table.py:7: without Lean, its proof was not checked by "
    "Lean; it was run at 8 drawn values instead, and every step held."
)


def test_without_lean_the_proof_is_run_at_draws_and_says_so(monkeypatch, tmp_path, capsys) -> None:
    """Without Lean the claim reads ``assumed``, and the ``NOT CHECKED`` line is the one shown."""
    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    printed = _check(tmp_path / "table", "table.py", _table(), capsys, 0)
    row = next(line for line in printed if "compressed_taylor" in line)
    assert row.split()[:3] == ["assumed", "-", "table.py:7"]
    _holds(_text(NOT_CHECKED), printed)


def test_with_core_lean_the_proof_is_proved_as_shown(lean, tmp_path, capsys) -> None:
    """With core Lean the claim is ``proved``, by its proof, and the table is the one shown."""
    printed = _check(tmp_path / "table", "table.py", _table(), capsys, 0)
    assert printed == _console("With core Lean, the claim reads `proved`")


def test_a_sign_dropped_is_refuted_at_its_line_with_its_numbers(tmp_path, capsys) -> None:
    """The native run finds the calculation's dropped sign, with Lean or without."""
    source = _variant(LAST_CASE, _python("drop a sign in the middle"))
    printed = _check(tmp_path / "sign", "table.py", source, capsys, 1)
    _holds(_console("The native run finds it before Lean is asked"), printed)


def test_the_calculation_as_written_holds_at_every_draw(monkeypatch, tmp_path, capsys) -> None:
    """The calculation the page shows with the sign right is no step written wrong."""
    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    source = _variant(LAST_CASE, _python("Python's own chained"))
    printed = _check(tmp_path / "calculation", "table.py", source, capsys, 0)
    assert any(line.startswith("NOT CHECKED compressed_taylor") for line in printed)
    assert "every step held" in printed[-1]


def test_a_point_one_cell_off_is_named_with_its_fix(lean, tmp_path, capsys) -> None:
    """Every step holds at the draws; Lean says the step does not follow, and the fix is checked."""
    old = "            yield by(recurrence, compressed_taylor.conclusion[a - 2, b + 2], pde)\n"
    source = _variant(old, _python("one cell off"))
    printed = _check(tmp_path / "off", "table.py", source, capsys, 1)
    _holds(_console("Every step holds at the draws"), printed)


def test_a_step_left_open_prints_what_the_page_shows(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    """The goal, what is known there and the line to paste, without Lean."""
    pytest.importorskip("sympy")
    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    source = _variant("yield by(stored)\n", "yield by(...)\n")
    printed = _check(tmp_path / "open", "table.py", source, capsys, 1, "--no-lean")
    _holds(_console("no Lean for this"), printed)


#: Each refusal the page shows: the line it changes in ``table.py``, what it
#: writes there, and a line of the block it shows, which finds the block.
REFUSALS = {
    "no closing line": (
        "            yield by(stored)\n",
        "            continue\n",
        "UNPROVED compressed_taylor at table.py:7: a case of the proof has no closing line.",
    ),
    "a point not reached": (
        "compressed_taylor.conclusion[a - 2, b + 2], pde)",
        "compressed_taylor.conclusion[a + 1, b], pde)",
        "UNPROVED compressed_taylor at table.py:7: the conclusion is cited where the loop has "
        "not reached.",
    ),
    "not through the tree": (
        "compressed_taylor.conclusion.domain",
        "compressed_taylor.domain",
        "UNPROVED compressed_taylor at table.py:7: the claim's tree is not used as lanky reads it.",
    ),
    "condition in parentheses": (
        "yield by(recurrence, ",
        "yield by(recurrence(a - 2, b), ",
        "brackets give a point of a condition's domain, not recurrence(a - 2, b)",
    ),
}

#: The reports the page shows of a citation the proof makes wrong, which
#: lanky finds as it compiles the proof for Lean, where Lean is installed.
WITH_LEAN = {
    "a condition not met": (
        "            yield by(recurrence, compressed_taylor.conclusion[a - 2, b + 2], pde)\n",
        "            yield by(stored[a, b], recurrence[a - 2, b], "
        "compressed_taylor.conclusion[a - 2, b + 2], pde[a - 2, b])\n",
        "stored[a, b] needs a < 2, and this case has a >= 2.",
    ),
    "below zero": (
        "        if a < 2:\n",
        "        if a < 1:\n",
        "compressed_taylor.conclusion[a - 2, b + 2] is at a negative a when a = 1: "
        "split off a < 2 first.",
    ),
}


@pytest.mark.parametrize("name", sorted(REFUSALS))
def test_each_refusal_is_what_check_prints(name, tmp_path, capsys) -> None:
    """Each refusal is reported at its line, with Lean or without, with the line to write."""
    old, new, anchor = REFUSALS[name]
    printed = _check(tmp_path / "refused", "table.py", _variant(old, new), capsys, 1)
    _holds(_text(anchor), printed)


@pytest.mark.parametrize("name", sorted(WITH_LEAN))
def test_each_wrong_citation_is_named_where_lean_is(name, lean, tmp_path, capsys) -> None:
    """A cited fact whose condition fails, or the conclusion below zero, is named at its line."""
    old, new, anchor = WITH_LEAN[name]
    printed = _check(tmp_path / "cited", "table.py", _variant(old, new), capsys, 1)
    _holds(_text(anchor), printed)


#: Nicomachus's theorem as lanky 0.5 had it: ``n`` a parameter, and the claim at
#: ``n - 1`` a call of itself.
NICOMACHUS_05 = '''\
from __future__ import annotations

from lanky import by, claim
from lanky.known import one_more_term
from lanky.prelude import Fin, Nat


@claim
def gauss(n: Nat) -> 2 * sum(i for i in Fin[n + 1]) == n * (n + 1):
    """Twice the sum of 0 .. n is n * (n + 1)."""


@claim
def nicomachus(n: Nat) -> sum(i**3 for i in Fin[n + 1]) == sum(i for i in Fin[n + 1]) ** 2:
    """The sum of the first cubes is the square of the sum of the first numbers."""
    if n == 0:
        return by()
    assert sum(i**3 for i in Fin[n + 1]) == sum(i**3 for i in Fin[n]) + n**3, by(one_more_term)
    return by(nicomachus(n - 1), gauss(n - 1))
'''


def test_a_claim_that_calls_itself_is_refused_with_n_moved_into_the_for(tmp_path, capsys) -> None:
    """lanky 0.5's ``nicomachus(n - 1)`` is refused, with the conclusion's point as the fix."""
    printed = _check(tmp_path / "nicomachus", "nicomachus.py", NICOMACHUS_05, capsys, 1)
    _holds(
        _text("UNPROVED nicomachus at nicomachus.py:13: the claim calls itself in its own proof."),
        printed,
    )


# }}}


# {{{ the README, and the rest of the quickstart


def _blocks(page: Path, fence: str) -> list[str]:
    """Every ``fence`` block of ``page`` that is not indented, as source."""
    text = page.read_text(encoding="utf-8")
    return re.findall(rf"^```{fence}\n(.*?)^```$", text, flags=re.MULTILINE | re.DOTALL)


def _run_session(page: Path, name: str, source: str, directory: Path, monkeypatch) -> None:
    """Run every ``pycon`` block of ``page`` beside ``source``, written as ``name``."""
    directory.mkdir()
    (directory / name).write_text(source, encoding="utf-8")
    monkeypatch.syspath_prepend(str(directory))
    module = name.removesuffix(".py")
    monkeypatch.delitem(sys.modules, module, raising=False)
    sessions = _blocks(page, "pycon")
    assert sessions, page
    try:
        for text in sessions:
            test = doctest.DocTestParser().get_doctest(text, {}, page.name, str(page), 0)
            assert test.examples
            assert doctest.DocTestRunner(verbose=False).run(test).failed == 0
    finally:
        sys.modules.pop(module, None)


def test_the_readme_example_is_the_one_in_the_repository() -> None:
    """The condition and the claim the README opens with are ``examples/upwind.py``'s."""
    example = (ROOT / "examples" / "upwind.py").read_text(encoding="utf-8")
    source = _blocks(README, "python")[1]
    parts = source.split("\n\n\n")
    condition = next(part for part in parts if part.startswith("@condition"))
    block, claimed = next(part for part in parts if part.startswith("with ")).split("\n\n", 1)
    for part in (condition, block, claimed.rstrip("\n")):
        assert part in example, part


def test_the_readme_opens_with_a_claim_that_holds(tmp_path, capsys) -> None:
    """The first file of the README, on a plain install, gives the one line it shows."""
    source = _blocks(README, "python")[0]
    command, *shown = _blocks(README, "console")[0].splitlines()
    assert command == "$ lanky check angle.py"
    assert _check(tmp_path / "angle", "angle.py", source, capsys, 0, "--no-lean") == shown


def test_the_readme_checks_print_what_it_shows(tmp_path, capsys, monkeypatch) -> None:
    """``upwind.py`` is tested, and refuted with a time step twice as long; its calls answer."""
    source = _blocks(README, "python")[1]
    held, broken = (
        block.splitlines()[1:]
        for block in _blocks(README, "console")
        if block.startswith("$ lanky check upwind.py\n")
    )
    _holds(held, _check(tmp_path / "held", "upwind.py", source, capsys, 0, "--no-cas"))
    assert source.count("c * dt <= h") == 1
    assert "write `c * dt <= 2 * h` in the\ncondition" in README.read_text(encoding="utf-8")
    twice = source.replace("c * dt <= h", "c * dt <= 2 * h")
    _holds(broken, _check(tmp_path / "broken", "upwind.py", twice, capsys, 1, "--no-cas"))
    _run_session(README, "upwind.py", source, tmp_path / "session", monkeypatch)


def test_the_equations_of_polynomials_read_as_shown(monkeypatch, tmp_path, capsys) -> None:
    """``squares.py`` on a plain install: what holds, what is false, and what is left open."""
    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    page = ROOT / "docs" / "computer-algebra.md"
    source = next(block for block in _blocks(page, "python") if "cancels_everywhere" in block)
    command, *shown = next(
        block.splitlines() for block in _blocks(page, "console") if "squares.py" in block
    )
    assert command == "$ lanky check squares.py"
    assert _check(tmp_path / "plain", "squares.py", source, capsys, 1, "--no-cas") == shown


def test_the_quickstart_calls_answer_as_shown(tmp_path, monkeypatch) -> None:
    """``cfl(nu=0.5)`` and ``cfl(nu=3)``, beside ``upwind_step.py`` as the reader has it."""
    _run_session(QUICKSTART, "upwind_step.py", _green(), tmp_path / "session", monkeypatch)


def test_the_quickstart_proof_is_the_example_and_its_bad_step_is_found(tmp_path, capsys) -> None:
    """The proof shown is ``examples/nicomachus.py``'s; ``n**2`` in it is found, without Lean."""
    source = (ROOT / "examples" / "nicomachus.py").read_text(encoding="utf-8")
    shown = _python("This one is in `examples/nicomachus.py`")
    assert shown in source
    link = "== sum(i**3 for i in Fin[n]) + n**3\n"
    assert shown.count(link) == source.count(link) == 1
    wrong = source.replace(link, link.replace("n**3", "n**2"))
    printed = _check(tmp_path / "wrong", "nicomachus.py", wrong, capsys, 1)
    _holds(_console("in the second line of the chain"), printed)


# }}}


# {{{ rows shown of files whose whole table needs Mathlib


@pytest.mark.parametrize(
    "path",
    ["examples/nicomachus.py", "examples/log_of_the_modulus.py", "src/lanky/known.py"],
)
def test_the_rows_of_known_facts_are_at_their_lines(path, monkeypatch, capsys) -> None:
    """Each row ``docs/known.md`` shows has the place, owner and count the check gives it.

    The status needs Mathlib, and ``tests/test_known.py`` and
    ``tests/test_nicomachus.py`` hold it there. Where a row is, and whose, does
    not, and that is what drifts when a line is added to the file.
    """
    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    page = (ROOT / "docs" / "known.md").read_text(encoding="utf-8")
    command = f"$ LANKY_LEAN_MATHLIB=~/mathlib uv run lanky check --table {path}\n"
    shown = page.split(command, 1)[1].split("```", 1)[0].splitlines()
    assert cli.main(["check", "--table", str(ROOT / path)]) == 0
    printed = capsys.readouterr().out.splitlines()
    name = re.escape(Path(path).name)
    row = re.compile(rf"^\w.*?\s(({name}:\d+|lanky\.known)\s+\w+)\s")

    def places(lines: list[str]) -> list[str]:
        return [" ".join(m.group(1).split()) for line in lines if (m := row.match(line))]

    assert places(shown)
    assert set(places(shown)) <= set(places(printed))
    (count,) = [line.split(":")[0] for line in shown if re.match(r"\d+ facts:", line)]
    assert any(line.startswith(f"{count}:") for line in printed)


def test_a_vacuous_claim_reads_as_shown(lean, tmp_path, capsys) -> None:
    """``docs/unusual-claims.md``'s ``vacuous.py``, whose hypotheses nothing satisfies."""
    page = (ROOT / "docs" / "unusual-claims.md").read_text(encoding="utf-8")
    found = re.search(r"`(def vacuous\([^`]*)`", page)
    assert found is not None
    gauss = (ROOT / "examples" / "gauss.py").read_text(encoding="utf-8")
    head = gauss[gauss.index("from __future__") : gauss.index("@claim")]
    source = f'{head}@claim\n{found.group(1)}:\n    """Nothing satisfies h."""\n'
    printed = _check(tmp_path / "vacuous", "vacuous.py", source, capsys, 1)
    block = next(b for b in page.split("```") if "proved (vacuous)" in b and "STATUS" in b)
    shown = [line[2:].rstrip() for line in block.splitlines()[1:-1]]
    assert printed == shown


# }}}


# {{{ links between the pages

#: Where the repository's own pages are on GitHub, as the README links them.
MAIN = "https://github.com/xywei/lanky/blob/main/"

#: The headings the quickstart had when it was one long page. Other places link to them.
OLD_ANCHORS = (
    "the-file run-it-as-a-program run-it-as-a-test-suite check-it read-the-provenance "
    "one-reading-of-arithmetic check-the-reading name-a-condition red-then-green what-with-does "
    "three-things-to-assume two-claims-under-one-condition "
    "a-condition-in-the-schemes-own-variables take-a-result-on-a-citation "
    "check-a-derivation-against-what-it-rests-on "
    "decide-an-identity-with-a-computer-algebra-system prove-it-with-mathlib "
    "a-claim-for-every-order exchange-finite-sums a-claim-from-an-order-on the-proof-lanky-found "
    "write-a-proof the-whole-language-on-one-card a-proof-is-a-loop-that-fills-in-a-table "
    "two-runs-of-one-body when-a-step-fails what-lanky-refuses what-lanky-knows "
    "a-fact-over-a-family what-to-try-next where-things-are"
).split()

DOCUMENTS = [
    README,
    ROOT / "CONTRIBUTING.md",
    ROOT / "examples" / "README.md",
    *sorted((ROOT / "docs").glob("*.md")),
]


def _prose(page: Path) -> str:
    """The text of ``page`` without its fenced blocks."""
    text = page.read_text(encoding="utf-8")
    return re.sub(r"^ *```.*?^ *```$", "", text, flags=re.MULTILINE | re.DOTALL)


def _anchors(page: Path) -> set[str]:
    """The anchors GitHub gives the headings of ``page``, and the ones it writes itself."""
    text = _prose(page)
    headings = re.findall(r"^#+ +(.+)$", text, flags=re.MULTILINE)
    slugs = {re.sub(r"[^\w\- ]", "", h.lower()).strip().replace(" ", "-") for h in headings}
    return slugs | set(re.findall(r'<a id="([^"]+)">', text))


@pytest.mark.parametrize("page", DOCUMENTS, ids=lambda page: str(page.relative_to(ROOT)))
def test_every_link_to_the_repository_lands(page: Path) -> None:
    for target in re.findall(r"\]\(([^)\s]+)\)", _prose(page)):
        link = target.removeprefix(MAIN)
        if "://" in link:
            continue
        name, _, anchor = link.partition("#")
        base = ROOT if target.startswith(MAIN) else page.parent
        path = (base / name).resolve() if name else page
        assert path.exists(), f"{page.name} links to {target}"
        if anchor:
            assert anchor in _anchors(path), f"{page.name} links to {target}"


def test_old_links_into_the_quickstart_still_land() -> None:
    assert set(OLD_ANCHORS) <= _anchors(QUICKSTART)


def test_every_docs_page_is_linked_from_quickstart() -> None:
    """No markdown page in ``docs/`` is orphaned from ``docs/quickstart.md``."""
    text = QUICKSTART.read_text(encoding="utf-8")
    linked = set(re.findall(r"\]\(([\w-]+\.md)(?:#[^)]+)?\)", text))
    expected = {p.name for p in (ROOT / "docs").glob("*.md") if p.name != "quickstart.md"}
    missing = sorted(expected - linked)
    assert not missing, f"Orphan docs pages missing from docs/quickstart.md: {missing}"


def test_the_index_of_the_examples_names_each_file() -> None:
    index = (ROOT / "examples" / "README.md").read_text(encoding="utf-8")
    files = {path.name for path in (ROOT / "examples").glob("*.py")}
    assert set(re.findall(r"\]\((\w+\.py)\)", index)) == files


# }}}
