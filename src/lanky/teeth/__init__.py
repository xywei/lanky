"""Whether a claim can fail: change the functions it is about, and see whether it notices.

A claim that holds says little if it would also hold of a wrong function.
:func:`check_teeth` makes small changes to the functions of a file, such as a bound off by
one or a term dropped, and checks the claims again under each. The claims themselves are
left alone. A claim that rejects no change is reported as having no teeth, and a change
that no claim rejects is a gap in what the file claims, or a change that leaves the
meaning as it was.

``lanky check --teeth FILE`` prints the report. It is evidence about the claims and not
about the functions: nothing here makes a claim hold more firmly.
"""

from __future__ import annotations

import ast
import contextlib
import json
import os
import queue
import signal
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lanky.teeth._changes import Change, changes_to, choose

__all__ = ["Change", "ClaimTeeth", "TeethReport", "check_teeth"]

#: How many changes are tried when nobody says.
BUDGET = 24
#: How many changes a claim has to let pass before it is called toothless, where there
#: are others it is about that gave no answer.
ENOUGH = 3
#: How long the claims may take under one change, in seconds.
SECONDS = 20.0
#: How long a child may take to start, or to check the file as it is, in seconds.
_START_SECONDS = 300.0

REJECTED = ("refuted", "proof fails")


@dataclass(frozen=True)
class ClaimTeeth:
    """What one claim did when the functions it is about were changed."""

    name: str
    rejected: tuple[Change, ...] = ()
    passed: tuple[Change, ...] = ()
    undecided: tuple[Change, ...] = ()
    #: Why the claim was not judged, or the empty string.
    not_judged: str = ""
    #: Whether changes it is about were left out by the budget, or could not be checked.
    more: bool = False

    @property
    def tried(self) -> int:
        """The number of changes the claim was checked under."""
        return len(self.rejected) + len(self.passed) + len(self.undecided)

    @property
    def verdict(self) -> str:
        """``teeth``, ``NO TEETH``, ``unclear`` or ``not judged``."""
        if self.not_judged:
            return "not judged"
        if self.rejected:
            return "teeth"
        few = (self.more or self.undecided) and len(self.passed) < ENOUGH
        return "NO TEETH" if self.passed and not few else "unclear"


@dataclass(frozen=True)
class TeethReport:
    """What the claims of a file did under each change to its functions."""

    path: str
    seed: int
    #: How many changes there are, and the ones that were tried.
    possible: int
    tried: tuple[Change, ...]
    claims: tuple[ClaimTeeth, ...]
    #: Changes that a claim saw and none rejected. They may leave the meaning as it was.
    survived: tuple[Change, ...]
    #: Changes that left every claim's statement as it was.
    unseen: tuple[Change, ...] = ()
    #: Changes under which nothing could be checked, each with the reason.
    not_tried: tuple[tuple[Change, str], ...] = ()
    #: Functions of the file that no claim calls.
    unclaimed: tuple[str, ...] = field(default=())

    @property
    def toothless(self) -> tuple[ClaimTeeth, ...]:
        """The claims that rejected no change."""
        return tuple(claim for claim in self.claims if claim.verdict == "NO TEETH")

    def to_dict(self) -> dict[str, Any]:
        """The report as plain data, for ``--json``."""

        def plain(change: Change) -> dict[str, Any]:
            return {
                "function": change.owner, "line": change.line, "what": change.what,
                "before": change.before, "after": change.after,
            }  # fmt: skip

        return {
            "file": self.path,
            "seed": self.seed,
            "possible": self.possible,
            "tried": len(self.tried),
            "claims": [
                {
                    "name": claim.name, "verdict": claim.verdict, "why": claim.not_judged,
                    "rejected": [plain(change) for change in claim.rejected],
                    "passed": [plain(change) for change in claim.passed],
                    "undecided": [plain(change) for change in claim.undecided],
                }
                for claim in self.claims
            ],
            "survived": [plain(change) for change in self.survived],
            "unseen": [plain(change) for change in self.unseen],
            "not_tried": [{**plain(change), "why": why} for change, why in self.not_tried],
            "unclaimed": list(self.unclaimed),
        }  # fmt: skip

    def __str__(self) -> str:
        name = Path(self.path).name
        if not self.claims:
            return f"{name}: no claim to judge"
        out = [f"{name}: {len(self.tried)} of {self.possible} small changes tried"]
        if len(self.tried) < self.possible:
            out[0] += f" (--budget {self.possible} tries all)"
        out.append("")
        width = max((len(claim.name) for claim in self.claims), default=0)
        for claim in self.claims:
            line = f"  {claim.verdict:<10}  {claim.name:<{width}}  "
            if claim.not_judged:
                line += claim.not_judged
            else:
                line += f"rejected {len(claim.rejected)} of {claim.tried}"
                if claim.undecided:
                    line += f", no verdict on {len(claim.undecided)}"
                if claim.verdict == "unclear" and len(self.tried) < self.possible:
                    line += "; a larger --budget tries more"
            out.append(line)
        if self.toothless:
            out += ["", "A claim with no teeth also holds of a changed function:"]
            for claim in self.toothless:
                out.append(claim.passed[0].told(f"{claim.name} still passes"))
        if self.survived:
            count = len(self.survived)
            out += [
                "",
                f"Survived, may be equivalent ({count}). No claim judged here rejects:",
                *map(str, self.survived),
            ]
        if self.unclaimed:
            out += ["", f"No claim calls {', '.join(self.unclaimed)}."]
        if self.unseen:
            out += ["", f"Not counted: {_changes(len(self.unseen))} that no statement shows."]
        if self.not_tried:
            out += ["", f"Not counted: {_changes(len(self.not_tried))} that could not be checked:"]
            out += [change.told(why) for change, why in self.not_tried]
        return "\n".join(out)


def _changes(count: int) -> str:
    return "one change" if count == 1 else f"{count} changes"


def check_teeth(
    path: str | Path,
    *,
    budget: int = BUDGET,
    seed: int = 0,
    seconds: float = SECONDS,
    only: str | None = None,
    no_cas: bool = False,
) -> TeethReport:
    """Change the functions of a file in small ways, and report which claims notice.

    At most ``budget`` changes are tried, chosen by ``seed``, each for at most ``seconds``.
    ``only`` keeps the claims whose name contains it. Lean is not asked: a change is
    rejected by a counterexample, or by a written proof whose step is false.
    """
    path = Path(path).resolve()
    if budget < 1:
        raise ValueError(f"budget is a number of changes, at least 1, not {budget}")
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    reached, callers = _functions_of_claims(tree)
    spec = {
        "file": str(path),
        "no_cas": no_cas,
        "statements": {},
        "path": [os.fsdecode(entry) for entry in sys.path if isinstance(entry, str | bytes)],
        "tasks": [{"source": source, "hiding": []}],
    }
    (before,) = _run(spec, seconds)
    if "claims" not in before:
        raise RuntimeError(f"{path.name} could not be checked as it is: {before['error']}")

    claims: dict[str, str] = {}
    excused: dict[str, str] = {}
    for identifier, said in before["claims"].items():
        name = said["owner"]
        if only is not None and only not in name:
            continue
        claims[identifier] = name
        if said.get("cited"):
            excused[identifier] = "it is taken on a citation"
        elif said["outcome"] in ("refuted", "misread", "proof fails"):
            excused[identifier] = "it fails before anything is changed"
        elif said["outcome"] == "undecided":
            excused[identifier] = "nothing here decides it without Lean"
        elif name not in reached:
            excused[identifier] = (
                "its functions were not found: put it, as @claim, at the top level"
            )
        elif not reached[name]:
            excused[identifier] = "it calls no function of this file"
    judged = {key: name for key, name in claims.items() if key not in excused}
    owners = {owner for name in judged.values() for owner in reached[name]}
    every = changes_to(source, owners)
    tried = choose(every, budget, seed)
    spec["statements"] = {key: before["claims"][key]["statement"] for key in judged}
    spec["tasks"] = [
        {
            "source": change.source,
            "hiding": sorted(callers[change.owner]),
            "claims": [key for key, name in judged.items() if change.owner in reached[name]],
        }
        for change in tried
    ]
    answers = _run(spec, seconds)

    lists: dict[str, dict[str, list[Change]]] = {
        key: {"rejected": [], "passed": [], "undecided": []} for key in judged
    }
    survived, unseen, not_tried = [], [], []
    for change, answer in zip(tried, answers, strict=True):
        if "claims" not in answer:
            not_tried.append((change, answer["error"]))
            continue
        outcomes = set()
        for key, said in answer["claims"].items():
            outcome = "rejected" if said["outcome"] in REJECTED else said["outcome"]
            outcomes.add(outcome)
            if outcome in lists[key]:
                lists[key][outcome].append(change)
        if outcomes <= {"same"}:
            unseen.append(change)
        elif outcomes <= {"same", "misread"}:
            not_tried.append((change, "the claims could not be read under it"))
        elif "rejected" not in outcomes:
            survived.append(change)
    tried_out = set(tried) - {change for change, _why in not_tried}
    left_out = {change.owner for change in set(every) - tried_out}
    return TeethReport(
        path=str(path),
        seed=seed,
        possible=len(every),
        tried=tuple(tried),
        claims=tuple(
            ClaimTeeth(name, not_judged=excused[key])
            if key in excused
            else _judged(name, lists[key], more=bool(left_out & reached[name]))
            for key, name in claims.items()
        ),
        survived=tuple(survived),
        unseen=tuple(unseen),
        not_tried=tuple(not_tried),
        unclaimed=_unclaimed(tree, reached, set(claims.values())),
    )


def _judged(name: str, lists: dict[str, list[Change]], *, more: bool) -> ClaimTeeth:
    kept = {outcome: tuple(changes) for outcome, changes in lists.items()}
    nothing = "" if any(kept.values()) else "no change tried reaches it"
    return ClaimTeeth(name, **kept, not_judged=nothing, more=more)


# {{{ which functions a claim is about


def _functions_of_claims(tree: ast.Module) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """The plain functions each ``@claim`` leads to, and those that lead to each function.

    A name leads to what its definition names: a function, or a value of the module.
    """
    plain: dict[str, ast.AST] = {}
    values: dict[str, list[ast.AST]] = {}
    stated: dict[str, list[ast.AST]] = {}

    def visit(body: list[ast.stmt], around: list[ast.AST], prefix: str) -> None:
        for node in body:
            if isinstance(node, ast.With):
                items = [item.context_expr for item in node.items]
                visit(node.body, [*around, *items], prefix)
            elif isinstance(node, ast.ClassDef):
                visit(node.body, around, f"{prefix}{node.name}.")
            elif isinstance(node, ast.FunctionDef):
                if _is_statement(node):
                    # the statement, and the claim's or condition's own conditions
                    parts = [node.args, *node.decorator_list, *around]
                    if node.returns is not None:
                        parts.append(node.returns)
                    stated.setdefault(prefix + node.name, []).extend(parts)
                elif not prefix and not around:
                    plain[node.name] = node
            elif not prefix and not around:
                for name in ast.walk(node):
                    if isinstance(name, ast.Name) and isinstance(name.ctx, ast.Store):
                        values.setdefault(name.id, []).append(node)

    visit(tree.body, [], "")

    def names(nodes: list[ast.AST]) -> set[str]:
        return {name.id for node in nodes for name in ast.walk(node) if isinstance(name, ast.Name)}

    def led_to(parts: list[ast.AST]) -> set[str]:
        pending, seen = names(parts), set()
        while pending:
            name = pending.pop()
            if name in seen:
                continue
            seen.add(name)
            if name in plain:
                pending |= names([plain[name]])
            elif name in stated:
                pending |= names(stated[name])
            elif name in values:
                pending |= names(values[name])
        return seen & set(plain)

    callers = {name: {name} for name in plain}
    for caller, node in plain.items():
        for name in led_to([node]):
            callers[name].add(caller)
    return {claim: led_to(parts) for claim, parts in stated.items()}, callers


def _is_statement(node: ast.FunctionDef) -> bool:
    """Whether a def is a ``@claim``, a ``@condition`` or a ``@rewrite``, and not a function."""
    for decorator in node.decorator_list:
        called = decorator.func if isinstance(decorator, ast.Call) else decorator
        name = called.attr if isinstance(called, ast.Attribute) else getattr(called, "id", "")
        if name in ("claim", "condition", "rewrite"):
            return True
    return False


def _unclaimed(tree: ast.Module, reached: dict[str, set[str]], claims: set[str]) -> tuple[str, ...]:
    called = set().union(*reached.values()) if reached else set()
    return tuple(
        node.name
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and not _is_statement(node)
        and node.name not in called | claims
        and node.name != "main"
        and not node.name.startswith("_")
    )


# }}}


# {{{ the child process


def _run(spec: dict[str, Any], seconds: float) -> list[dict[str, Any]]:
    """The answer to each task, started again past a task that never ends or that crashes."""
    tasks = spec["tasks"]
    answers: list[dict[str, Any]] = []
    limit = seconds if spec["statements"] else _START_SECONDS
    with tempfile.TemporaryDirectory(prefix="lanky-teeth-") as scratch:
        spec_path = Path(scratch) / "spec.json"
        spec_path.write_text(json.dumps({**spec, "limit": limit}), encoding="utf-8")
        while len(answers) < len(tasks):
            _follow(spec_path, answers, len(tasks), limit)
    return answers


def _follow(spec_path: Path, answers: list[dict[str, Any]], tasks: int, seconds: float) -> None:
    """Add to ``answers`` what one child says, up to the first task it does not answer."""
    from lanky._subproc import interpreter_flags

    command = [sys.executable, *interpreter_flags(), "-m", "lanky.teeth._worker"]
    child = subprocess.Popen(
        [*command, str(spec_path), str(len(answers))],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        start_new_session=os.name != "nt",
    )
    lines: queue.Queue[str | None] = queue.Queue()
    complaints: list[str] = []

    def read() -> None:
        for line in child.stdout:
            lines.put(line)
        lines.put(None)

    def read_complaints() -> None:
        for line in child.stderr:
            complaints.append(line)
            del complaints[:-20]

    readers = [threading.Thread(target=it, daemon=True) for it in (read, read_complaints)]
    for reader in readers:
        reader.start()
    try:
        ready = False
        while len(answers) < tasks:
            try:
                line = lines.get(timeout=seconds if ready else _START_SECONDS)
            except queue.Empty:
                answers.append({"error": f"it was stopped after {seconds:g} seconds"})
                return
            if line is None:
                child.wait()
                readers[1].join(timeout=5)
                last = complaints[-1].strip() if complaints else "no message"
                if not ready:
                    raise RuntimeError(f"the process that checks the claims did not start: {last}")
                answers.append({"error": f"its process ended with {child.returncode}: {last}"})
                return
            if not ready:
                ready = True
                continue
            answers.append(json.loads(line))
    finally:
        _end(child)


def _end(child: subprocess.Popen) -> None:
    """Stop the child, and on a system with process groups whatever it started."""
    with contextlib.suppress(ProcessLookupError, PermissionError):
        if os.name == "nt":
            child.kill()
        else:
            os.killpg(child.pid, signal.SIGKILL)
    child.wait()


# }}}
