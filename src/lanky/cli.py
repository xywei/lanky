"""The ``lanky`` command: a host for verbs."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import sys
import tempfile
import traceback
from pathlib import Path
from typing import Any

from lanky import _subproc, costs
from lanky._cli_report import (
    _count,
    _print_detail,
    _strict_unproved,
    decline_lines,
    left_open,
    refutation_lines,
    report_citations,
    report_declines,
    report_duplicates,
    report_hypotheses,
    report_known,
    report_lean,
    report_missing,
    report_open_steps,
    report_proofs,
    report_proved,
    report_raised,
    report_refused,
    report_steps,
    report_timed_out,
    report_unproved,
    report_unresolved,
    report_written,
)
from lanky._cli_verbs import (  # noqa: F401
    ExplainVerb,
    ExportLeanVerb,
    _explain_fact_filter,
)
from lanky.check import NoSuchClaim, check_path, oracle_env, oracle_lines, source_roots
from lanky.ledger import Ledger, Status
from lanky.mistakes import plain
from lanky.plugins import registry

__all__ = [
    "CheckVerb",
    "ExplainVerb",
    "ExportLeanVerb",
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
    """``lanky check FILE...``: say of each claim of a file whether it holds, a line for each."""

    name = "check"
    help = "check files: say of each claim whether it holds, and where a false one breaks"

    def add_arguments(self, parser: argparse.ArgumentParser, /) -> None:
        """Declare the arguments of ``check``."""
        parser.add_argument(
            "files",
            nargs="*",
            metavar="FILE",
            help="a Python file to check for the claims it defines (several may be listed)",
        )
        parser.add_argument(
            "--table",
            action="store_true",
            help="print the table of everything that was checked, by whom, and what is missing",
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
            "--only",
            default=None,
            metavar="PREFIX",
            help=(
                "check only the claims whose name starts with PREFIX, and the claims "
                "they use; the rest of the file is left out"
            ),
        )
        parser.add_argument(
            "--report",
            choices=("json",),
            default=None,
            help=(
                "print what checking each claim cost, its seconds and how much of each "
                "budget it used, as JSON and nothing else; the usual lines go to stderr"
            ),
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
        parser.add_argument(
            "--teeth",
            action="store_true",
            help=(
                "change the functions of each file in small ways instead, and say which "
                "claims notice (with --strict, exit non-zero if one does not)"
            ),
        )
        parser.add_argument(
            "--budget",
            type=int,
            default=None,
            metavar="N",
            help="with --teeth: try at most N changes a file (default: 24)",
        )
        parser.add_argument(
            "--seed",
            type=int,
            default=None,
            metavar="N",
            help="with --teeth: which changes the budget picks (default: 0)",
        )

    def run(self, args: argparse.Namespace, /) -> int:
        """Check each file, print its ledger, and report refutations."""
        if getattr(args, "report", None) is None:
            return self._run(args, None)
        bills: list[dict] = []
        with contextlib.redirect_stdout(sys.stderr):
            code = self._run(args, bills)
            report = costs.document(bills)
        print(json.dumps(report, indent=2))
        return code

    def _run(self, args: argparse.Namespace, bills: list[dict] | None) -> int:
        """:meth:`run`, adding to ``bills`` what each file's claims cost when it is a list."""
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
        if getattr(args, "teeth", False):
            for option, instead in (("only", "-k NAME"), ("report", "--json OUT")):
                if getattr(args, option, None) is not None:
                    print(f"lanky check: --teeth takes {instead} and not --{option}")
                    return 2
            return _report_teeth(files, args)
        for option in ("budget", "seed"):
            if getattr(args, option, None) is not None:
                print(f"lanky check: --{option} goes with --teeth")
                return 2
        no_lean = bool(getattr(args, "no_lean", False))
        no_cas = bool(getattr(args, "no_cas", False))
        fact_filter = getattr(args, "fact_filter", None)
        explain = bool(getattr(args, "explain", False))
        strict = bool(getattr(args, "strict", False))
        only = getattr(args, "only", None)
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
                "table": bool(getattr(args, "table", False)),
                "only": only,
                "bills": bills,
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
        if only is not None and not checked and not code:
            return 2  # no file has a claim of that name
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
        table: bool = False,
        only: str | None = None,
        bills: list[dict] | None = None,
    ) -> tuple[int, int, list[dict]]:
        """Check files in this process, printing each ledger as it is done."""
        measuring = costs.collecting if bills is not None else contextlib.nullcontext
        code = 0
        checked = 0
        facts: list[dict] = []
        for index, file in enumerate(files):
            if headings:
                if index:
                    print()
                print(f"==> {file} <==")
            try:
                with measuring() as spent:
                    ledger = check_path(
                        file, verbose=verbose, fact_filter=fact_filter, only=only
                    )
                if bills is not None:
                    bills.append(spent.account(file, ledger))
            except NoSuchClaim as exc:
                print(f"lanky check: {exc}")
                continue
            except Exception as exc:  # noqa: BLE001 - the file is the user's, so show why
                said = plain(exc)
                print(f"lanky check: {said or f'{file} could not be imported'}")
                if said is None:
                    print(traceback.format_exc().rstrip())
                if bills is not None:
                    bills.append({"file": file, "error": said or f"{type(exc).__name__}: {exc}"})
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
                table=table,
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
        table: bool = False,
        only: str | None = None,
        bills: list[dict] | None = None,
    ) -> tuple[int, int, list[dict]]:
        """Check each group of files in a child process of its own, one after another."""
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
                    "table": table,
                    "only": only,
                    "costs": bills is not None,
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
                    said = f"could not start a process to check {named}: {exc}"
                    print(f"lanky check: {said}")
                    if bills is not None:
                        bills.append({"file": named, "error": said})
                    code = 1
                    continue
                returncode = _follow(child)
                report = _read_report(results)
                if report is None:
                    said = (
                        f"the process checking {named} stopped with "
                        f"{_how_it_ended(returncode)} before it reported"
                    )
                    print(f"lanky check: {said}")
                    if bills is not None:
                        bills.append({"file": named, "error": said})
                    code = 1
                    continue
                checked += report["checked"]
                facts.extend(report["facts"])
                if bills is not None:
                    bills.extend(report.get("costs") or ())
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
        table: bool = False,
    ) -> bool:
        """Print one ledger and what was asked for beside it; whether anything failed."""
        if table:
            CheckVerb._report_table(ledger, verbose=verbose)
        else:
            print(ledger)
        report_open_steps(ledger)
        if ledger.left_out:
            left = _count(len(ledger.left_out), "other claim")
            print()
            print(f"--only left {left} out: {', '.join(ledger.left_out)}")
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
        return _failed(ledger) or bool(unproved)

    @staticmethod
    def _report_table(ledger: Ledger, *, verbose: bool = False) -> None:
        """``--table``: every fact, who decided it, and what each oracle said."""
        print(ledger.render(columns=terminal_columns()))
        report_proved(ledger)
        report_missing(ledger)
        CheckVerb._report_citations(ledger)
        CheckVerb._report_declines(ledger)
        report_timed_out(ledger)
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
        CheckVerb._report_hypotheses(ledger)
        CheckVerb._report_unresolved(ledger)
        CheckVerb._report_duplicates(ledger)
        report_refused(ledger)
        report_written(ledger)
        refuted = ledger.by_status(Status.REFUTED)
        if refuted:
            print()
        for fact in refuted:
            print(f"REFUTED {fact.owner} at {fact.where}: {fact.statement}")
            for line in refutation_lines(fact):
                print(f"  {line}")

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






def _failed(ledger: Ledger) -> bool:
    """Whether a check of this ledger fails, whatever it was asked to print."""
    return bool(ledger.vacuous() or ledger.duplicated()) or any(
        fact.status is Status.REFUTED
        or isinstance(fact.provenance.get("tactic_refused"), dict)
        or left_open(fact)
        or (
            isinstance(proof := fact.provenance.get("proof"), dict)
            and proof.get("closed") is False
        )
        for fact in ledger
    )




#: The width of the terminal a child's parent prints to, ``None`` when it
#: prints to none (see :func:`_check_in_child`).
_PARENT_COLUMNS: int | None = None


def terminal_columns() -> int | None:
    """How wide the terminal the ledger is printed in is; ``None`` when it goes elsewhere."""
    if _PARENT_COLUMNS is not None:
        return _PARENT_COLUMNS
    try:
        if not sys.stdout.isatty():
            return None
    except (AttributeError, ValueError):
        return None
    return shutil.get_terminal_size().columns


def _report_teeth(files: list[str], args: argparse.Namespace) -> int:
    """``--teeth``: which claims of each file notice a small change to its functions."""
    from lanky.teeth import BUDGET, check_teeth

    budget = BUDGET if (given := getattr(args, "budget", None)) is None else given
    if budget < 1:
        print("lanky check: --budget is a number of changes, at least 1")
        return 2
    code = 0
    reports = []
    for index, file in enumerate(files):
        if index:
            print()
        try:
            report = check_teeth(
                file,
                budget=budget,
                seed=getattr(args, "seed", None) or 0,
                only=getattr(args, "fact_filter", None),
                no_cas=bool(getattr(args, "no_cas", False)),
            )
        except (RuntimeError, SyntaxError) as exc:
            print(f"lanky check: {exc}")
            code = 1
            continue
        reports.append(report.to_dict())
        print(report)
        if report.toothless and getattr(args, "strict", False):
            code = 1
    if getattr(args, "json", None):
        Path(args.json).write_text(json.dumps(reports, indent=2), encoding="utf-8")
    return code


def _files_given_as_text(args: argparse.Namespace) -> list[str]:
    """The files ``--show-lean``, ``--proofs`` or ``--steps`` took as their text."""
    taken = []
    for option in ("show_lean", "proofs", "steps"):
        value = getattr(args, option, None)
        if value and value.endswith(".py") and Path(value).is_file():
            taken.append(value)
            setattr(args, option, "")
    return taken


def _in_the_order_given(files: list[str], argv: list[str] | None) -> list[str]:
    """``files`` in the order the command line names them."""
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
    """The files grouped by their source roots, in the order each group first appears."""
    groups: dict[tuple[Path, ...], list[str]] = {}
    for file in files:
        groups.setdefault(source_roots(file), []).append(file)
    return list(groups.values())


def _is_path(entry: Any) -> bool:
    """Whether a ``sys.path`` entry is a path a child can be handed."""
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
    """Check the files of one source root, in a child process ``lanky check`` started."""
    global _PARENT_COLUMNS
    _end_with_parent(spec["parent"], spec.get("stop_handle"))
    _PARENT_COLUMNS = spec.get("columns")
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="backslashreplace", line_buffering=True)
    bills: list[dict] | None = [] if spec.get("costs") else None
    code, checked, facts = CheckVerb._check_files(
        spec["files"],
        only=spec.get("only"),
        bills=bills,
        verbose=spec["verbose"],
        headings=True,
        show_lean=spec.get("show_lean"),
        proofs=spec.get("proofs"),
        steps=spec.get("steps"),
        fact_filter=spec.get("fact_filter"),
        explain=bool(spec.get("explain", False)),
        strict=bool(spec.get("strict", False)),
        table=bool(spec.get("table", False)),
    )
    report = {
        "code": code,
        "checked": checked,
        "facts": facts if spec["facts"] else [],
        "costs": bills,
    }
    Path(spec["results"]).write_text(json.dumps(report, default=str), encoding="utf-8")
    return code


def build_parser() -> tuple[argparse.ArgumentParser, dict[str, Any]]:
    """Build the parser from the built-in verb and every registered one."""
    from lanky import __version__

    registry.load_entry_points()
    parser = argparse.ArgumentParser(
        prog="lanky",
        description="Python for math you can check.",
        epilog=(
            "Tip: put `from __future__ import annotations` at the top of every file "
            "with @claim/@condition (and ignore ruff F821 on claim files; see docs/setup.md)."
        ),
    )
    parser.add_argument("--version", action="version", version=f"lanky {__version__}")
    subparsers = parser.add_subparsers(dest="verb")
    verbs: dict[str, Any] = {}
    for verb in [CheckVerb(), ExplainVerb(), ExportLeanVerb(), *registry.verbs]:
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
