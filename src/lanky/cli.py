"""The ``lanky`` command: a host for verbs.

The design idea. The CLI owns argument parsing and plugin discovery and nothing
else. ``check`` is built in; every other verb arrives through the
``lanky.verbs`` entry-point group, which is how ``loopty run`` becomes a
subcommand of ``lanky`` without lanky knowing what loopty is.

``check`` exits 1 when any fact is ``REFUTED`` or vacuous, so it works in CI:
a refuted fact is a broken claim, and a vacuous one is a claim whose hypotheses
an oracle has shown inconsistent, or whose goal's guard it has shown empty
wherever the hypotheses hold, which is true and says nothing, while an assumed
one is a claim nobody got to. It exits 1 as well when two claims of a file have
one fact id, which a definition that makes several claims gives them: a ledger
holds one fact per id, so the later claims are named in a ``DUPLICATE`` block
and not checked (see :func:`lanky.check.check_path`). Every oracle reads a
statement the same way, as integer arithmetic (see :mod:`lanky.lean`), so
whether a claim is refuted does not depend on whether Lean is installed. What
Lean adds is proofs, and the proof that a claim is vacuous, which fails a check
that without it only warns (see below). Each refuted fact is repeated under the
table with what explains it: its ``counterexample``, its ``witness`` and its
``reason``, three standard provenance keys read the same way whichever oracle
or plugin refuted it, or a line saying that none was recorded (see
:func:`refutation_lines`).

A fact that rests on others is worth no more than they are, and the table says
so after its status (see :meth:`lanky.ledger.Ledger.support`); ``--json``
carries each fact's ``effective`` status and the ids it is ``under``. Neither
changes the exit code: a fact resting on a refuted one fails the check through
the refuted one, and a fact resting on an assumption is no more a failure than
the assumption.

Six more things are printed under the table and do not change the exit code.
Each cited claim is named in a ``CITED`` line with the source it is taken on,
which is the one thing that stands behind an ``assumed (cited)`` row. A fact
left ``assumed`` that an oracle looked at and declined, saying why, gets a
``DECLINED`` line with that reason, the standard provenance key ``declined``
(see :func:`decline_lines`): an ``assumed`` row is otherwise read as "no oracle
knows this kind of claim", where the one that knows it may have found it
outside what it decides. A fact an oracle raised over gets a ``RAISED`` line
with the oracle and the exception (see :func:`report_raised`): its row is
what the other oracles found, and would otherwise read as a claim that oracle
was never offered. A
statement whose sampled reading could not be run where a stronger oracle's
could, or disagrees with it, is reported under ``SEMANTICS`` (a division by
zero is the gap that remains; see :mod:`lanky.semantics`): the fact keeps the
status its oracle gave it. A statement whose hypotheses no draw satisfied, and
that no oracle could show inconsistent, gets a ``WARNING`` line: the claim may
be vacuous, or its hypotheses may hold only where the sampler does not look.
So does a statement whose goal is a universal whose guard held at no valid
draw, when no oracle could show the guard empty, and a ``tested`` fact whose
pass rests on thin evidence, with the ``reason`` the tester gave it: most of
its draws decided nothing, or its valid draws are all at a few assignments
(see :func:`lanky.testing.thin_pass_reason`).
And a fact that rests on an id no fact in the ledger has gets an
``UNRESOLVED`` line naming it: the id counts as an assumption, and it is either
written wrong or names a fact of another file, which is in that file's ledger.

Checking a file imports it, and a process imports a module of a given name
once. So ``check`` gives each distinct source root of the files it is handed
(see :func:`lanky.check.source_roots`) a child process of its own, and files
with the same roots share one: two directories that each hold a ``helpers.py``
are checked against their own. Files that all share their roots are checked in
this process, as :func:`lanky.check.check_path` checks a file, and print what
they always printed (see :meth:`CheckVerb.run`). A child is started with this
interpreter's command-line options and ends when this
process ends, however it ends, and cannot hold the command up once it has
exited, whatever it started (see :meth:`CheckVerb._check_in_children`).
"""

from __future__ import annotations

import argparse
import json
import linecache
import os
import shutil
import sys
import tempfile
import traceback
from pathlib import Path
from typing import Any

from lanky import _subproc
from lanky._cli_report import (
    _DECLARATION as _DECLARATION,
)
from lanky._cli_report import (
    _NAME_CHARACTER as _NAME_CHARACTER,
)
from lanky._cli_report import (
    _PIECE_NAMES as _PIECE_NAMES,
)
from lanky._cli_report import (
    _SETTLED_BY as _SETTLED_BY,
)
from lanky._cli_report import (
    _WHY_MISSING as _WHY_MISSING,
)
from lanky._cli_report import (
    _cached_line as _cached_line,
)
from lanky._cli_report import (
    _count,
    _print_detail,
    _strict_unproved,
    decline_lines,
    refutation_lines,
    report_citations,
    report_declines,
    report_duplicates,
    report_hypotheses,
    report_known,
    report_lean,
    report_missing,
    report_proofs,
    report_proved,
    report_raised,
    report_refused,
    report_steps,
    report_unproved,
    report_unresolved,
    report_written,
)
from lanky._cli_report import (
    _indented as _indented,
)
from lanky._cli_report import (
    _lean_lines as _lean_lines,
)
from lanky._cli_report import (
    _named_apart as _named_apart,
)
from lanky._cli_report import (
    _numbered as _numbered,
)
from lanky._cli_report import (
    _proof_lean_messages as _proof_lean_messages,
)
from lanky._cli_report import (
    _recorded as _recorded,
)
from lanky._cli_report import (
    _renamed as _renamed,
)
from lanky._cli_report import (
    _report_found as _report_found,
)
from lanky._cli_report import (
    _row_lean_lines as _row_lean_lines,
)
from lanky._cli_report import (
    _rows_named as _rows_named,
)
from lanky._cli_report import (
    _wrapped as _wrapped,
)
from lanky.check import check_path, oracle_env, oracle_lines, source_roots
from lanky.ledger import Ledger, Status
from lanky.plugins import registry
from lanky.surface import RemovedForm

__all__ = [
    "CheckVerb",
    "ExplainVerb",
    "build_parser",
    "decline_lines",
    "main",
    "refutation_lines",
    "report_known",
    "report_lean",
    "report_missing",
    "report_proofs",
    "report_proved",
    "report_raised",
    "report_refused",
    "report_steps",
    "report_unproved",
    "report_written",
    "terminal_columns",
]


class CheckVerb:
    """``lanky check FILE...``: print the ledger of everything each file claims."""

    name = "check"
    help = "check files: print every obligation and who decided it"

    def add_arguments(self, parser: argparse.ArgumentParser, /) -> None:
        """Declare the arguments of ``check``."""
        parser.add_argument(
            "files",
            nargs="*",
            metavar="FILE",
            help="a Python file to check for the claims it defines (several may be listed)",
        )
        parser.add_argument("--json", metavar="OUT", help="also write the ledger as JSON")
        parser.add_argument(
            "--verbose",
            action="store_true",
            help="list the oracles and the facts as they are collected",
        )
        parser.add_argument(
            "--show-lean",
            nargs="?",
            const="",
            default=None,
            metavar="TEXT",
            help=(
                "print the Lean of every row that has some, or of the rows whose "
                "owner, id or statement contains TEXT"
            ),
        )
        parser.add_argument(
            "--proofs",
            nargs="?",
            const="",
            default=None,
            metavar="TEXT",
            help=(
                "print the proof lanky found for each proved claim, as a Python body "
                "where Python can say it, or of the claims whose name contains TEXT"
            ),
        )
        parser.add_argument(
            "--steps",
            nargs="?",
            const="",
            default=None,
            metavar="TEXT",
            help=(
                "print the outline of the proof lanky found for each proved claim, "
                "or of the claims whose name contains TEXT"
            ),
        )
        parser.add_argument(
            "-k",
            "--fact",
            dest="fact_filter",
            default=None,
            metavar="SUBSTRING",
            help="only check facts whose owner, id, label, or statement contains SUBSTRING",
        )
        parser.add_argument(
            "--explain",
            action="store_true",
            help="print reverse-mapped diagnostics and fix suggestions for failing or open facts",
        )
        parser.add_argument(
            "--no-lean",
            action="store_true",
            help="disable the Lean oracle for this check (same as LANKY_LEAN_DISABLE=1)",
        )
        parser.add_argument(
            "--no-cas",
            action="store_true",
            help="disable the symbolic algebra oracle for this check (same as LANKY_CAS_DISABLE=1)",
        )
        parser.add_argument(
            "--strict",
            action="store_true",
            help="exit non-zero if any fact remains assumed or unproved",
        )

    def run(self, args: argparse.Namespace, /) -> int:
        """Check each file, print its ledger, and report refutations.

        Exit code 1 on any refutation or vacuous fact, and on two claims of
        one id, which leaves one of them unchecked; and 1 with the traceback
        when a file itself cannot be imported, because a file that does not
        import is a broken claim too. Exit code 2 when there is no such file,
        which is a mistake in the command rather than in the file, and then
        nothing is checked; and 2 under ``python -O``, which removes every
        ``assert``, and so every step of every written proof. An axiom's
        citation, the reason an oracle declined a fact left assumed, an
        oracle that raised, a semantics disagreement, a warning about
        hypotheses no draw satisfied or a pass on thin evidence, and an id a
        fact rests on that the ledger does not hold are printed but do not
        fail the check.

        Whether a file exists is asked before anything is imported rather than
        read off a ``FileNotFoundError``, because the file can raise one of its
        own: a checked file that opens a data file which is not there is a
        file that does not import, and deserves its traceback and exit code 1,
        not a claim that the file being checked is missing.

        Each file is checked for the claims it defines (see
        :func:`lanky.check.check_path`), so a claim imported from another
        module is checked by listing that module's file too. With several
        files each gets its own ledger under a ``==> FILE <==`` heading, and
        what one file's facts rest on in another is named, not resolved: an
        id names its definition by the module name the file's path gives it
        (:func:`lanky.check.module_name`), so it is the id the other file's
        ledger holds, and this file's ledger names it in an ``UNRESOLVED``
        line. Ids are unique within one file's ledger. Two files at the same
        place under different roots, ``a/helpers.py`` and ``b/helpers.py``,
        have one module name, as a file of a namespace package has with a
        file of its name beside the package, and ``where`` and the ``path``
        in the provenance tell their facts apart. A file that does not import
        does not stop the others, and ``--json`` writes the facts of every
        file that imported into one list. A namespace carrying a single
        ``file`` rather than ``files``, which is what ``loopty check`` builds,
        is read as a list of one.

        Files are checked one process per distinct source root (see
        :func:`lanky.check.source_roots`). When every file has the same
        roots, which a single file always does, they are checked in this
        process one after another, and a module one of them imports is there
        for the next, as it always was. When the roots differ, each distinct
        set of roots gets a child process of its own (see
        :meth:`_check_in_children`), started with this interpreter, this
        ``sys.path`` and the environment, so that no file is handed a module
        another directory's file imported under the same name. The ledgers are
        then printed root by root, in the order each root first appears among
        the files and within a root in the order the files are listed, and
        ``--json`` lists the facts in that order too. What each root's files
        print is what ``lanky check`` of those files alone prints, headings
        included (the oracles ``--verbose`` lists are listed once, above
        them all), and the check fails when any root's does.
        """
        files = getattr(args, "files", None)
        files = [*(files if files is not None else [args.file]), *_files_given_as_text(args)]
        files = _in_the_order_given(files, getattr(args, "argv", None))
        if not __debug__ or sys.flags.optimize:
            from lanky.check import OPTIMIZED

            print(f"lanky check: {OPTIMIZED}")
            return 2
        if not files:
            print("lanky check: name a file to check, as in lanky check examples/gauss.py")
            return 2
        missing = [file for file in files if not Path(file).is_file()]
        if missing:
            for file in missing:
                print(f"lanky check: no such file: {file}")
            return 2
        no_lean = bool(getattr(args, "no_lean", False))
        no_cas = bool(getattr(args, "no_cas", False))
        fact_filter = getattr(args, "fact_filter", None)
        explain = bool(getattr(args, "explain", False))
        strict = bool(getattr(args, "strict", False))
        with oracle_env(no_lean=no_lean, no_cas=no_cas):
            if args.verbose:
                for line in oracle_lines():
                    print(line)
                print()
            groups = _by_source_roots(files)
            show_lean = getattr(args, "show_lean", None)
            views = {
                "proofs": getattr(args, "proofs", None),
                "steps": getattr(args, "steps", None),
                "fact_filter": fact_filter,
                "explain": explain,
                "strict": strict,
            }
            if len(groups) == 1:
                code, checked, facts = self._check_files(
                    files,
                    verbose=args.verbose,
                    headings=len(files) > 1,
                    show_lean=show_lean,
                    **views,
                )
            else:
                code, checked, facts = self._check_in_children(
                    groups,
                    verbose=args.verbose,
                    facts_wanted=bool(args.json),
                    show_lean=show_lean,
                    **views,
                )
        if args.json and checked:
            Path(args.json).write_text(json.dumps(facts, indent=2, default=str), encoding="utf-8")
        return code

    @classmethod
    def _check_files(
        cls,
        files: list[str],
        *,
        verbose: bool,
        headings: bool,
        show_lean: str | None = None,
        proofs: str | None = None,
        steps: str | None = None,
        fact_filter: str | None = None,
        explain: bool = False,
        strict: bool = False,
    ) -> tuple[int, int, list[dict]]:
        """Check files in this process, printing each ledger as it is done.

        Returns the exit code, how many files imported, and the facts of
        those that did. With ``headings`` each file's ledger is printed under
        a ``==> FILE <==`` line, and a blank line separates one file from the
        next. ``show_lean`` is ``--show-lean``: ``None`` when it was not
        given, and the text the rows have to contain, maybe empty, when it
        was (see :meth:`_report_lean`); ``proofs`` and ``steps`` are
        ``--proofs`` and ``--steps``, read the same way (see
        :func:`report_proofs` and :func:`report_steps`).
        """
        code = 0
        checked = 0
        facts: list[dict] = []
        for index, file in enumerate(files):
            if headings:
                if index:
                    print()
                print(f"==> {file} <==")
            try:
                ledger = check_path(file, verbose=verbose, fact_filter=fact_filter)
            except RemovedForm as exc:
                where = file
                source = ""
                if exc.location:
                    path, line = exc.location
                    where = f"{os.path.basename(path)}:{line}"
                    source = linecache.getline(path, line).strip()
                print(f"REFUSED {where}: a form of lanky 0.5.")
                if source:
                    print(f"\n  {source}\n")
                print(f"  {exc.message}")
                if exc.fix:
                    print(f"  Fix: {exc.fix}")
                code = 1
                continue
            except Exception:  # noqa: BLE001 - the file is the user's, so show why
                print(f"lanky check: {file} could not be imported")
                print(traceback.format_exc().rstrip())
                code = 1
                continue
            checked += 1
            facts.extend(ledger.to_dicts())
            if cls._report(
                ledger,
                verbose=verbose,
                show_lean=show_lean,
                proofs=proofs,
                steps=steps,
                explain=explain,
                strict=strict,
            ):
                code = 1
        return code, checked, facts

    @staticmethod
    def _check_in_children(
        groups: list[list[str]],
        *,
        verbose: bool,
        facts_wanted: bool,
        show_lean: str | None = None,
        proofs: str | None = None,
        steps: str | None = None,
        fact_filter: str | None = None,
        explain: bool = False,
        strict: bool = False,
    ) -> tuple[int, int, list[dict]]:
        """Check each group of files in a child process of its own, one after another.

        A child is this interpreter running :data:`_CHILD`, which takes this
        process's ``sys.path`` and ``sys.argv`` before it imports lanky, so it
        finds what this process would find, and then checks its files as
        :meth:`_check_files` does, with headings. Its working directory and
        environment are this process's. What it prints is copied to this
        process's ``sys.stdout`` and ``sys.stderr`` line by line as it comes,
        so the output reads as a check in one process would, and a blank line
        separates one child's output from the next. What it reports (its
        exit code, how many of its files imported, and their facts when
        ``--json`` wants them) comes back through a file in a scratch
        directory rather than through its output, which the checked files
        write to as well.

        A child that stops before it reports, because a checked file ended
        the process (``sys.exit`` while it is imported, say) or it could not
        be started, gets a line saying so, and the check fails; the other
        groups are still checked.

        A child finds its plugins the way the ``lanky`` command does, through
        their entry points (see :meth:`lanky.plugins.Registry.load_entry_points`).
        A theory or an oracle that a program registered by hand in this
        process before calling the verb is not in a child, so such a program
        checks files of several roots with :func:`lanky.check.check_path`, a
        process per root.

        Three things keep a child's life inside this one's. It is started
        with this interpreter's command-line options (``-O``, ``-W``, ``-X``
        and the rest, see :func:`_interpreter_flags`), which reached it only
        through the environment variables that mirror them. If this command
        ends, each active child stops and cleans up its Lean processes. On
        POSIX it receives a signal. On Windows its stop pipe closes. After
        the child exits, the command copies its remaining output even when
        a background process keeps a pipe open (see :func:`_follow`).
        """
        code = 0
        checked = 0
        facts: list[dict] = []
        with tempfile.TemporaryDirectory(prefix="lanky-check-") as scratch:
            for index, files in enumerate(groups):
                if index:
                    print()
                spec_path = Path(scratch) / f"root-{index}.json"
                results = Path(scratch) / f"root-{index}-results.json"
                spec = {
                    "files": files,
                    "verbose": verbose,
                    "show_lean": show_lean,
                    "proofs": proofs,
                    "steps": steps,
                    "fact_filter": fact_filter,
                    "explain": explain,
                    "strict": strict,
                    "facts": facts_wanted,
                    "results": str(results),
                    "path": [os.fsdecode(entry) for entry in sys.path if _is_path(entry)],
                    "argv": list(sys.argv),
                    "parent": os.getpid(),
                    "columns": terminal_columns(),
                }
                spec_path.write_text(json.dumps(spec), encoding="utf-8")
                named = ", ".join(files)
                try:
                    child = _start_child(spec_path)
                except OSError as exc:
                    print(f"lanky check: could not start a process to check {named}: {exc}")
                    code = 1
                    continue
                returncode = _follow(child)
                report = _read_report(results)
                if report is None:
                    print(
                        f"lanky check: the process checking {named} stopped with "
                        f"{_how_it_ended(returncode)} before it reported"
                    )
                    code = 1
                    continue
                checked += report["checked"]
                facts.extend(report["facts"])
                if report["code"] != returncode:
                    print(
                        f"lanky check: the process checking {named} ended with "
                        f"{_how_it_ended(returncode)} after it reported"
                    )
                if report["code"] or returncode:
                    code = 1
        return code, checked, facts

    @staticmethod
    def _report(
        ledger: Ledger,
        *,
        verbose: bool = False,
        show_lean: str | None = None,
        proofs: str | None = None,
        steps: str | None = None,
        explain: bool = False,
        strict: bool = False,
    ) -> bool:
        """Print one ledger and what follows it; whether anything failed.

        A fact fails when it is refuted or vacuous, or when another claim had
        its id (see :meth:`_report_duplicates`), or under ``--strict`` when a
        fact remains assumed or unproved. A fact Lean was asked about
        and did not prove, and a refuted one whose counterexample Lean could
        not confirm, is named (see :meth:`_report_unproved`). ``--proofs``
        and ``--steps`` print the proofs lanky found (see
        :func:`report_proofs` and :func:`report_steps`), ``--show-lean``
        prints the Lean (see :meth:`_report_lean`), and ``--explain`` prints
        reverse-mapped explanations from the already-computed ledger; none of
        those views changes the exit code.
        """
        print(ledger.render(columns=terminal_columns()))
        report_proved(ledger)
        report_missing(ledger)
        CheckVerb._report_citations(ledger)
        CheckVerb._report_declines(ledger)
        report_raised(ledger)
        CheckVerb._report_unproved(ledger, verbose=verbose)
        report_known(ledger)
        for fact in ledger:
            disagreement = fact.provenance.get(
                "semantics_disagreement"
            ) or fact.provenance.get("semantics_undecided")
            if not disagreement:
                continue
            print()
            print(f"SEMANTICS {fact.owner} at {fact.where}: {disagreement}")
            counterexample = fact.provenance.get("semantics_counterexample")
            if counterexample:
                print(f"  counterexample: {counterexample}")
            for note in fact.provenance.get("semantics", ()):
                print(f"  {note}")
        vacuous = CheckVerb._report_hypotheses(ledger)
        CheckVerb._report_unresolved(ledger)
        duplicated = CheckVerb._report_duplicates(ledger)
        refused = report_refused(ledger)
        broken = report_written(ledger) or refused
        refuted = ledger.by_status(Status.REFUTED)
        if refuted:
            print()
        for fact in refuted:
            print(f"REFUTED {fact.owner} at {fact.where}: {fact.statement}")
            for line in refutation_lines(fact):
                print(f"  {line}")
        if proofs is not None:
            report_proofs(ledger, proofs)
        if steps is not None:
            report_steps(ledger, steps)
        if show_lean is not None:
            CheckVerb._report_lean(ledger, show_lean)
        if explain:
            from lanky.explain import explain_fact, select_facts

            for entry in select_facts(ledger, all_facts=False):
                print()
                print(explain_fact(entry, ledger=ledger).render())
        unproved = _strict_unproved(ledger) if strict else []
        if unproved:
            named = ", ".join(
                f"{fact.owner or fact.id} ({fact.status.value})" for fact in unproved
            )
            print()
            print(f"STRICT: {_count(len(unproved), 'fact')} not proved: {named}")
        return bool(refuted) or vacuous or duplicated or broken or bool(unproved)

    @staticmethod
    def _report_unproved(ledger: Ledger, *, verbose: bool = False) -> None:
        """Name what Lean was asked to prove and did not (see :func:`report_unproved`)."""
        report_unproved(ledger, verbose=verbose)

    @staticmethod
    def _report_lean(ledger: Ledger, text: str = "") -> None:
        """``--show-lean`` (see :func:`report_lean`)."""
        report_lean(ledger, text)

    @staticmethod
    def _report_duplicates(ledger: Ledger) -> bool:
        """Name each definition that made several claims with one id; whether there was one."""
        return report_duplicates(ledger)

    @staticmethod
    def _report_citations(ledger: Ledger) -> None:
        """Name each axiom under the table, with the citation it is taken on."""
        report_citations(ledger)

    @staticmethod
    def _report_declines(ledger: Ledger) -> None:
        """Say why an oracle declined each fact left ``assumed``, when it said."""
        report_declines(ledger)

    @staticmethod
    def _report_hypotheses(ledger: Ledger) -> bool:
        """Print what is known about hypotheses no draw satisfied; whether any are vacuous."""
        return report_hypotheses(ledger)

    @staticmethod
    def _report_unresolved(ledger: Ledger) -> None:
        """Name, under the fact that rests on it, each id no fact in the ledger has."""
        report_unresolved(ledger)

    @staticmethod
    def _print_detail(fact: Any) -> None:
        """The reason a draw could not be completed, when the tester recorded one."""
        _print_detail(fact)


class ExplainVerb:
    """``lanky explain FILE...``: reverse-mapped diagnostics and missing-hypothesis suggestions."""

    name = "explain"
    help = "explain failed or open obligations with reverse-mapped diagnostics and fix suggestions"

    def add_arguments(self, parser: argparse.ArgumentParser, /) -> None:
        """Declare the arguments of ``explain``."""
        parser.add_argument(
            "files",
            nargs="*",
            metavar="FILE",
            help="a Python file containing lanky claims to explain (several may be listed)",
        )
        parser.add_argument(
            "-k",
            "--fact",
            default=None,
            metavar="LABEL_OR_INDEX",
            help="explain matching fact(s) by owner name, id, label, substring, or 0-based index",
        )
        parser.add_argument(
            "--all",
            action="store_true",
            dest="all_facts",
            help="explain all facts in the file, including proved ones",
        )
        parser.add_argument(
            "--format",
            choices=("text", "json"),
            default="text",
            help="output format for stdout (default: text)",
        )
        parser.add_argument(
            "--json",
            default=None,
            metavar="OUT",
            help="also write structured JSON explanations to OUT (use '-' for stdout)",
        )
        parser.add_argument(
            "--no-lean",
            action="store_true",
            help="disable the Lean oracle for this run (same as LANKY_LEAN_DISABLE=1)",
        )
        parser.add_argument(
            "--no-cas",
            action="store_true",
            help="disable the symbolic algebra oracle for this run (same as LANKY_CAS_DISABLE=1)",
        )
        parser.add_argument(
            "--verbose",
            action="store_true",
            help="list the oracles and the facts as they are collected",
        )

    def run(self, args: argparse.Namespace, /) -> int:
        """Check ``args.files`` and print structured explanations for matching facts.

        Exit codes mirror :class:`CheckVerb`: ``0`` when all explained facts are
        non-refuted and non-vacuous, ``1`` when any explained fact is refuted,
        vacuous, or broken (or when a file fails to import), and ``2`` on
        CLI/file/selector errors or under ``python -O``.
        """
        from lanky.explain import explain_fact, select_facts

        if not __debug__ or sys.flags.optimize:
            from lanky.check import OPTIMIZED

            print(f"lanky explain: {OPTIMIZED}")
            return 2

        raw_files = getattr(args, "files", None)
        if raw_files is not None:
            files = list(raw_files)
        else:
            single = getattr(args, "path", None)
            files = [single] if single else []

        output_format = getattr(args, "format", "text")
        json_out = getattr(args, "json", None)
        json_stdout = output_format == "json" or json_out == "-"
        fact_query = getattr(args, "fact", None)
        all_facts = bool(getattr(args, "all_facts", False))
        no_lean = bool(getattr(args, "no_lean", False))
        no_cas = bool(getattr(args, "no_cas", False))

        if not files:
            print("lanky explain: name a file to explain, as in lanky explain examples/gauss.py")
            return 2
        missing = [file for file in files if not Path(file).is_file()]
        if missing:
            for file in missing:
                print(f"lanky explain: no such file: {file}")
            return 2

        code = 0
        all_explanations: list[Any] = []
        per_file: list[tuple[str, Ledger, list[Any]]] = []
        selector_error: str | None = None
        pre_filter = _explain_fact_filter(fact_query)

        with oracle_env(no_lean=no_lean, no_cas=no_cas):
            if args.verbose and not json_stdout:
                for line in oracle_lines():
                    print(line)
                print()

            for file in files:
                try:
                    ledger = check_path(
                        file,
                        verbose=args.verbose and not json_stdout,
                        fact_filter=pre_filter,
                    )
                except RemovedForm as exc:
                    where = file
                    source = ""
                    if exc.location:
                        loc_path, line = exc.location
                        where = f"{os.path.basename(loc_path)}:{line}"
                        source = linecache.getline(loc_path, line).strip()
                    print(f"REFUSED {where}: a form of lanky 0.5.")
                    if source:
                        print(f"\n  {source}\n")
                    print(f"  {exc.message}")
                    if exc.fix:
                        print(f"  Fix: {exc.fix}")
                    code = 1
                    continue
                except Exception:  # noqa: BLE001 - surface user file import failures
                    print(f"lanky explain: {file} could not be imported")
                    print(traceback.format_exc().rstrip())
                    code = 1
                    continue

                try:
                    selected = select_facts(ledger, fact=fact_query, all_facts=all_facts)
                except (IndexError, KeyError) as exc:
                    detail = exc.args[0] if exc.args else str(exc)
                    if len(files) == 1:
                        print(f"lanky explain: {detail}")
                        return 2
                    selector_error = detail
                    continue

                explanations = [explain_fact(entry, ledger=ledger) for entry in selected]
                if any(exp.is_failure for exp in explanations):
                    code = 1
                all_explanations.extend(explanations)
                per_file.append((file, ledger, explanations))

        if len(files) > 1 and fact_query is not None and not all_explanations and code == 0:
            print(f"lanky explain: {selector_error or f'no fact matching {fact_query!r}'}")
            return 2

        if json_out is not None or output_format == "json":
            payload = json.dumps(
                [exp.to_dict() for exp in all_explanations], indent=2, default=str
            )
            if json_out is not None and json_out != "-":
                Path(json_out).write_text(payload, encoding="utf-8")
            if json_stdout:
                print(payload)
                return code

        headings = len(files) > 1
        printed_any = False
        for file, ledger, explanations in per_file:
            if headings:
                if printed_any:
                    print()
                print(f"==> {file} <==")
                printed_any = True
            if not explanations:
                primary = [entry for entry in ledger if not entry.is_reading]
                if not primary:
                    print(f"No facts found in {file}.")
                else:
                    noun = "fact" if len(primary) == 1 else "facts"
                    print(
                        f"All {len(primary)} {noun} in {file} are proved "
                        "(use --all to explain proved facts)."
                    )
                printed_any = True
                continue
            for index, explanation in enumerate(explanations):
                if index:
                    print()
                print(explanation.render())
            printed_any = True
        return code


def _explain_fact_filter(fact_query: Any) -> str | None:
    """Return a pre-oracle ``fact_filter`` for :func:`check_path`, or ``None``.

    Numeric selectors (0-based indices into the file's ledger) and
    ``faithful:...`` reading selectors need the full ledger before
    :func:`~lanky.explain.select_facts` runs; any other non-empty string
    selector filters facts before oracle dispatch.
    """
    if not isinstance(fact_query, str):
        return None
    stripped = fact_query.strip()
    if not stripped or stripped.isdigit() or stripped.startswith("faithful:"):
        return None
    return stripped


#: The width of the terminal a child's parent prints to, ``None`` when it
#: prints to none (see :func:`_check_in_child`).
_PARENT_COLUMNS: int | None = None


def terminal_columns() -> int | None:
    """How wide the terminal the ledger is printed in is; ``None`` when it goes elsewhere.

    The table fits a terminal (see :meth:`lanky.ledger.Ledger.render`), and
    not a file or a pipe, so that what a transcript shows does not depend on
    the window it was made in. A child that checks the files of one source
    root (see :meth:`CheckVerb._check_in_children`) prints to a pipe its
    parent copies, and takes the width of the parent's terminal, so that its
    ledgers fit it as the parent's own would.
    """
    if _PARENT_COLUMNS is not None:
        return _PARENT_COLUMNS
    try:
        if not sys.stdout.isatty():
            return None
    except (AttributeError, ValueError):
        return None
    return shutil.get_terminal_size().columns


def _files_given_as_text(args: argparse.Namespace) -> list[str]:
    """The files ``--show-lean``, ``--proofs`` or ``--steps`` took as their text.

    Each of them takes an optional text, so ``lanky check --proofs
    examples/l2p.py`` hands it the file. A text that is the path of a Python
    file that exists is taken back as a file to check, and the option as
    given with no text.
    """
    taken = []
    for option in ("show_lean", "proofs", "steps"):
        value = getattr(args, option, None)
        if value and value.endswith(".py") and Path(value).is_file():
            taken.append(value)
            setattr(args, option, "")
    return taken


def _in_the_order_given(files: list[str], argv: list[str] | None) -> list[str]:
    """``files`` in the order the command line names them.

    An option that takes an optional text takes the file after it
    (:func:`_files_given_as_text`), so ``lanky check --proofs a.py b.py``
    reads ``a.py`` last among the files; the command line puts it first,
    and files of one root share their modules, so the order is kept
    (Codex, #171). Without the command line, ``files`` as they are.
    """
    if not argv:
        return files
    position: dict[str, int] = {}
    for index, token in enumerate(argv):
        if token.startswith("--") and "=" in token:
            # an option's value written attached, --proofs=a.py
            token = token.split("=", 1)[1]
        position.setdefault(token, index)
    return sorted(files, key=lambda file: position.get(file, len(argv)))


def _by_source_roots(files: list[str]) -> list[list[str]]:
    """The files grouped by their source roots, in the order each group first appears.

    Within a group the files keep the order they were listed in (see
    :func:`lanky.check.source_roots`).
    """
    groups: dict[tuple[Path, ...], list[str]] = {}
    for file in files:
        groups.setdefault(source_roots(file), []).append(file)
    return list(groups.values())


def _is_path(entry: Any) -> bool:
    """Whether a ``sys.path`` entry is a path a child can be handed.

    ``sys.path`` should hold strings, but nothing stops a program from putting
    a ``pathlib.Path`` or bytes there, or something the import system skips.
    """
    return isinstance(entry, str | bytes | os.PathLike)


#: Child-process and stream helpers, delegated to :mod:`lanky._subproc` and
#: kept on :mod:`lanky.cli` so existing callers and tests can import or patch them.
_CHILD = _subproc.CHILD_BOOTSTRAP
_STOP_GRACE = _subproc.DEFAULT_STOP_GRACE
_copy_lines = _subproc.copy_lines
_end_with_parent = _subproc.end_with_parent
_how_it_ended = _subproc.how_it_ended
_interpreter_flags = _subproc.interpreter_flags
_read_report = _subproc.read_report
_start_child = _subproc.start_child


def _follow(child: Any) -> int:
    """Copy a child's output here as it comes, wait for it, and return its exit code."""
    return _subproc.follow(child, stop_grace=_STOP_GRACE)


def _stop(child: Any) -> None:
    """End a child, and reap it: ``SIGTERM`` first, then ``SIGKILL`` if it is still there."""
    _subproc.stop(child, stop_grace=_STOP_GRACE)


def _check_in_child(spec: dict[str, Any]) -> int:
    """Check the files of one source root, in a child process ``lanky check`` started.

    The files are checked as :meth:`CheckVerb._check_files` checks them, each
    under its heading, and what is printed goes to the parent, which copies it
    line by line; so the output is UTF-8, whatever the locale says, and
    flushed at every line. A character UTF-8 cannot carry, such as a lone
    surrogate a checked file prints, is written as its escape rather than
    failing the print. Then the exit code, how many files imported and,
    when the parent asked for them, their facts are written to the file the
    parent reads. The facts are serialized as ``--json`` serializes them, so
    the parent writes what it would have written for a check of its own.

    Before anything is checked, the child arranges to end with its parent
    (see :func:`lanky._subproc.end_with_parent`), and takes the width of the
    terminal the parent prints to, if it prints to one, since its own output
    is a pipe (see :func:`terminal_columns`).
    """
    global _PARENT_COLUMNS
    _end_with_parent(spec["parent"], spec.get("stop_handle"))
    _PARENT_COLUMNS = spec.get("columns")
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="backslashreplace", line_buffering=True)
    code, checked, facts = CheckVerb._check_files(
        spec["files"],
        verbose=spec["verbose"],
        headings=True,
        show_lean=spec.get("show_lean"),
        proofs=spec.get("proofs"),
        steps=spec.get("steps"),
        fact_filter=spec.get("fact_filter"),
        explain=bool(spec.get("explain", False)),
        strict=bool(spec.get("strict", False)),
    )
    report = {"code": code, "checked": checked, "facts": facts if spec["facts"] else []}
    Path(spec["results"]).write_text(json.dumps(report, default=str), encoding="utf-8")
    return code


def build_parser() -> tuple[argparse.ArgumentParser, dict[str, Any]]:
    """Build the parser from the built-in verb and every registered one."""
    from lanky import __version__

    registry.load_entry_points()
    parser = argparse.ArgumentParser(prog="lanky", description="Python for math you can check.")
    parser.add_argument("--version", action="version", version=f"lanky {__version__}")
    subparsers = parser.add_subparsers(dest="verb")
    verbs: dict[str, Any] = {}
    for verb in [CheckVerb(), ExplainVerb(), *registry.verbs]:
        if verb.name in verbs:
            continue
        verbs[verb.name] = verb
        verb.add_arguments(subparsers.add_parser(verb.name, help=verb.help))
    return parser, verbs


def main(argv: Any = None) -> int:
    """Run a verb and return its exit code."""
    parser, verbs = build_parser()
    args = parser.parse_args(argv)
    # the command line as given, for the order of the files (_in_the_order_given)
    args.argv = [str(token) for token in (sys.argv[1:] if argv is None else argv)]
    if not args.verb:
        parser.print_help()
        return 0
    return verbs[args.verb].run(args)


if __name__ == "__main__":
    raise SystemExit(main())
