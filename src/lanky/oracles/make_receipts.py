"""``python -m lanky.oracles.make_receipts``: prove the library, and write its receipts.

Run it where ``LANKY_LEAN_MATHLIB`` names a Mathlib project, after a fact of
:mod:`lanky.known`, its proof or the pinned Mathlib changes, and commit the file it
writes (see :mod:`lanky.oracles.release`).
"""

from __future__ import annotations

import json
from typing import Any

from lanky import known, mathlib
from lanky.audit import axioms_of
from lanky.lean import claim_statement
from lanky.oracles.known import proof_of
from lanky.oracles.lean import LeanSession
from lanky.oracles.release import RECEIPTS, pinned, receipt


def main() -> int:
    """Have Lean check every fact of :mod:`lanky.known`, and write the receipts."""
    project = mathlib.project_directory()
    if project is None:
        print(f"set {mathlib.ENVIRONMENT_VARIABLE} to a Mathlib project first")
        return 2
    versions = {"lean": mathlib.toolchain(project), "mathlib": mathlib.revision(project)}
    if versions != pinned():
        print(f"{project} has {versions}, and this lanky pins {pinned()}")
        return 1
    session = LeanSession(timeout=300.0, mathlib=project)
    facts: dict[str, Any] = {}
    for name in known.__all__:
        fact = getattr(known, name).fact()
        statement = claim_statement(fact, True)
        source = statement.source(proof_of(fact) or "")
        closed, why = (session.run(source) if session.ready() else (False, session.error))
        if not closed or statement.side_conditions:
            print(f"{name} is not proved: {why or 'it has side conditions'}")
            return 1
        said, why = session.said(source)
        if said is None:
            print(f"{name}: Lean did not name its axioms: {why}")
            return 1
        named = axioms_of([message["data"] for message in said["messages"]])
        facts[name] = receipt(fact, {axiom for found in named.values() for axiom in found[0]})
    session.close()
    text = json.dumps({**versions, "facts": facts}, indent=1) + "\n"
    RECEIPTS.write_text(text, encoding="utf-8")
    print(f"{len(facts)} facts proved; wrote {RECEIPTS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
