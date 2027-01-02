"""Explain and Lean-export CLI verb implementations."""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Any

from lanky.check import oracle_env, oracle_lines
from lanky.ledger import Ledger
from lanky.mistakes import plain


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
        """Check ``args.files`` and print structured explanations for matching facts."""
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

            import lanky.cli as _cli

            for file in files:
                try:
                    ledger = _cli.check_path(
                        file,
                        verbose=args.verbose and not json_stdout,
                        fact_filter=pre_filter,
                    )
                except Exception as exc:  # noqa: BLE001 - surface user file import failures
                    said = plain(exc)
                    print(f"lanky explain: {said or f'{file} could not be imported'}")
                    if said is None:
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


class ExportLeanVerb:
    """``lanky export-lean``: export a ProofIR certificate JSON pair to standalone Lean 4."""

    name = "export-lean"
    help = "export an E-graph, interval, or Lean ProofIR certificate as a standalone .lean file"

    def add_arguments(self, parser: argparse.ArgumentParser, /) -> None:
        """Declare the arguments of ``export-lean``."""
        parser.add_argument(
            "certificate",
            metavar="CERT_JSON",
            help=(
                "JSON file holding a serialized Certificate "
                "(or {'certificate': ..., 'obligation': ...})"
            ),
        )
        parser.add_argument(
            "--obligation",
            default=None,
            metavar="OB_JSON",
            help="JSON file holding the serialized Obligation (if not bundled in CERT_JSON)",
        )
        parser.add_argument(
            "-o",
            "--output",
            default=None,
            metavar="OUT_LEAN",
            help="write the standalone .lean file to OUT_LEAN (defaults to stdout)",
        )
        parser.add_argument(
            "--name",
            default=None,
            metavar="THEOREM",
            help="override the emitted Lean theorem name",
        )
        parser.add_argument(
            "--check",
            action="store_true",
            help="verify the exported theorem in the Lean 4 kernel before writing",
        )

    def run(self, args: argparse.Namespace, /) -> int:
        """Load JSON inputs, render (and optionally kernel-check) standalone Lean 4 source."""
        from lanky._cli_report import export_lean_certificate
        from lanky.proof_ir import Certificate, Obligation

        cert_path = Path(args.certificate)
        if not cert_path.is_file():
            print(f"lanky export-lean: no such file: {args.certificate}")
            return 2
        payload = json.loads(cert_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and "certificate" in payload and "obligation" in payload:
            cert = Certificate.from_dict(payload["certificate"])
            obligation = Obligation.from_dict(payload["obligation"])
        else:
            if not args.obligation:
                print("lanky export-lean: provide --obligation OB_JSON or a bundled JSON file")
                return 2
            ob_path = Path(args.obligation)
            if not ob_path.is_file():
                print(f"lanky export-lean: no such file: {args.obligation}")
                return 2
            cert = Certificate.from_dict(payload)
            obligation = Obligation.from_dict(json.loads(ob_path.read_text(encoding="utf-8")))
        try:
            source = export_lean_certificate(
                cert,
                obligation,
                args.output,
                check_in_lean=bool(args.check),
                theorem_name=args.name,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"lanky export-lean: {exc}")
            return 1
        if args.output is None:
            print(source, end="")
        return 0


def _explain_fact_filter(fact_query: Any) -> str | None:
    """Return a pre-oracle ``fact_filter`` for :func:`check_path`, or ``None``."""
    if not isinstance(fact_query, str):
        return None
    stripped = fact_query.strip()
    if not stripped or stripped.isdigit() or stripped.startswith("faithful:"):
        return None
    return stripped
