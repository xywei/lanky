"""The child process that checks the claims of a file under each change, one at a time.

Run as ``python -m lanky.teeth._worker SPEC FIRST``. It prints one line of JSON when it
is ready and one for each task from ``FIRST`` on. A process of its own means that a
change which never ends can be stopped, and that nothing a changed file does at import
reaches the caller. The file on disk is never written.
"""

from __future__ import annotations

import contextlib
import faulthandler
import importlib.machinery
import json
import linecache
import os
import re
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from lanky.ledger import STATUS_STRENGTH, Status

__all__ = ["check_claims", "main", "reading_as"]


@contextlib.contextmanager
def reading_as(path: Path, source: str) -> Iterator[None]:
    """Have an import of ``path``, and whoever asks for its lines, read ``source``."""
    loader = importlib.machinery.SourceFileLoader
    original = loader.get_code

    def get_code(self: Any, fullname: str) -> Any:
        if Path(self.path).resolve() != path:
            return original(self, fullname)
        return compile(source, self.path, "exec", dont_inherit=True)

    found = path.stat()
    name = str(path)
    # with the size and time of the file, so that linecache keeps the entry
    linecache.cache[name] = (found.st_size, found.st_mtime, source.splitlines(True), name)
    loader.get_code = get_code  # type: ignore[method-assign]
    try:
        yield
    finally:
        loader.get_code = original  # type: ignore[method-assign]
        linecache.cache.pop(name, None)


def check_claims(path: Path, task: dict[str, Any], before: dict[str, Any]) -> dict[str, Any]:
    """What each wanted claim of the file says of the text of ``task``.

    ``before`` maps the id of a claim to its statement in the unchanged file.
    """
    from lanky.check import _owned, establish, import_path
    from lanky.ledger import Ledger
    from lanky.plugins import registry
    from lanky.proofs import check_written_proofs
    from lanky.theory import Claim

    with reading_as(path, task["source"]):
        with registry.collecting() as decorated:
            try:
                module = import_path(path)
            except (Exception, SystemExit) as exc:  # noqa: BLE001 - the change did this
                told = f"{type(exc).__name__}: {str(exc).strip()}".partition("\n")[0]
                return {"error": told if len(told) <= 120 else told[:117] + "..."}
        wanted = task.get("claims")
        ledger = Ledger()
        kept: list[Any] = []
        said: dict[str, Any] = {}
        for claim in decorated:
            if not isinstance(claim, Claim) or not _owned(claim, path, module):
                continue
            if wanted is not None and claim.fact_id not in wanted:
                continue
            for theory in registry.theories:
                for fact in theory.facts(claim):
                    if fact.is_reading or fact.id in ledger or fact.id in said:
                        continue
                    if _same_statement(fact, task, before):
                        said[fact.id] = {"outcome": "same"}
                        continue
                    ledger.add(establish(fact))
                    kept.append(claim)
        # which may add the facts of other files that a proof cites
        mine = [fact.id for fact in ledger]
        check_written_proofs(ledger, kept)
        said.update({identifier: _outcome(ledger[identifier]) for identifier in mine})
        return {"claims": said}


def _same_statement(fact: Any, task: dict[str, Any], before: dict[str, Any]) -> bool:
    """Whether the change left the statement as it was, so that the claim cannot see it."""
    if before.get(fact.id) != fact.statement:
        return False
    # a function with a name of its own in statements is named there, not unfolded
    return not re.search(rf"\b{re.escape(task['owner'])}\(", fact.statement)


def _outcome(fact: Any) -> dict[str, Any]:
    provenance = fact.provenance
    proof = provenance.get("proof")
    out: dict[str, Any] = {
        "owner": fact.owner or fact.id,
        "status": fact.status.value,
        "statement": fact.statement,
    }
    if fact.is_cited:
        out["cited"] = True
    if provenance.get("unfaithful"):
        out["outcome"] = "misread"
        out["why"] = str(provenance["unfaithful"])
    elif fact.status is Status.REFUTED:
        out["outcome"] = "refuted"
        out["why"] = str(provenance.get("counterexample") or provenance.get("reason") or "")
    elif isinstance(proof, dict) and proof.get("closed") is False:
        out["outcome"] = "proof fails"
    elif fact.is_vacuous or STATUS_STRENGTH[fact.status] <= STATUS_STRENGTH[Status.ASSUMED]:
        out["outcome"] = "undecided"
    else:
        out["outcome"] = "passed"
    return out


def main(argv: list[str]) -> int:
    """Answer each task of the spec named in ``argv``, a line of JSON for each."""
    spec = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    sys.path[:] = spec["path"]
    # answers go out on a copy of stdout, and what the file prints goes nowhere
    answers = os.fdopen(os.dup(1), "w", encoding="utf-8")
    nowhere = os.open(os.devnull, os.O_WRONLY)
    os.dup2(nowhere, 1)

    def answer(said: dict[str, Any]) -> None:
        answers.write(json.dumps(said, default=str) + "\n")
        answers.flush()

    import lanky.oracles  # noqa: F401 - registers the built-in oracles
    from lanky.check import oracle_env
    from lanky.plugins import registry

    registry.load_entry_points()
    path = Path(spec["file"])
    with oracle_env(no_lean=True, no_cas=spec["no_cas"]):
        answer({"ready": True})
        for task in spec["tasks"][int(argv[1]) :]:
            # the caller stops a task that takes too long; if the caller is gone, this does
            faulthandler.dump_traceback_later(spec["limit"] + 10, exit=True)
            answer(check_claims(path, task, spec["statements"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
