"""Library proofs checked when lanky was released, for a machine without Lean.

``python -m lanky.oracles.make_receipts``, run where Lean and Mathlib are, has Lean check the
proof of every fact of :mod:`lanky.known` and writes a receipt for each beside this file.
A receipt holds the hash of the exact statement Lean read, the hash of the proof (whose
text is in :mod:`lanky.oracles.known`) and the axioms Lean named, under the versions of
Lean and Mathlib. Without Lean, a fact whose receipt still fits is ``proved at release``.

What a receipt cannot show: it is a file in the package, not a signature. Whoever can
edit the package can write a receipt that fits, so CI writes them again from Lean and
compares. Lean on the user's machine always comes before a receipt.
"""

from __future__ import annotations

import functools
import hashlib
import json
from pathlib import Path
from typing import Any

from lanky import mathlib
from lanky.audit import TRUSTED_AXIOMS
from lanky.lean import claim_statement
from lanky.ledger import Fact, Status
from lanky.oracles.known import entry_name, proof_of
from lanky.oracles.test import TestOracle

__all__ = ["RECEIPTS", "ReleaseOracle", "pinned", "receipt", "refusal"]

#: The receipts, one for each fact of :mod:`lanky.known`.
RECEIPTS = Path(__file__).with_name("receipts.json")


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def pinned() -> dict[str, str | None]:
    """The Lean and Mathlib this lanky pins."""
    return {
        "lean": mathlib.toolchain(mathlib.TEMPLATE),
        "mathlib": mathlib.revision(mathlib.TEMPLATE),
    }


def receipt(fact: Fact, axioms: Any) -> dict[str, Any]:
    """The receipt of ``fact`` as lanky states and proves it now, resting on ``axioms``."""
    return {
        "statement": _hash(claim_statement(fact, True).source("")),
        "proof": _hash(proof_of(fact) or ""),
        "axioms": sorted(axioms),
    }


@functools.cache
def _shipped() -> dict[str, Any]:
    try:
        shipped = json.loads(RECEIPTS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return shipped if isinstance(shipped, dict) else {}


def refusal(fact: Fact) -> str | None:
    """Why the receipt of ``fact`` does not stand for a proof of it; ``None`` when it does."""
    shipped = _shipped()
    facts = shipped.get("facts")
    kept = facts.get(fact.owner) if isinstance(facts, dict) else None
    if not isinstance(kept, dict) or not isinstance(kept.get("axioms"), list):
        return "no proof of it was checked at release"
    if {key: shipped.get(key) for key in ("lean", "mathlib")} != pinned():
        return "it was proved with another version of Lean or Mathlib"
    now = receipt(fact, ())
    if kept.get("statement") != now["statement"]:
        return "its statement has changed since release"
    if kept.get("proof") != now["proof"]:
        return "its proof has changed since release"
    if not TRUSTED_AXIOMS.issuperset(map(str, kept["axioms"])):
        return "its proof at release rests on an axiom lanky does not take"
    if fact.provenance.get("lean_tried"):
        return "Lean did not accept its proof here"
    return None


class ReleaseOracle:
    """Takes a fact of :mod:`lanky.known` as proved when its receipt fits it as it is now."""

    name = "release"

    def trust_class(self) -> str:
        """The evidence is Lean's kernel, at release."""
        return "kernel"

    def availability(self) -> tuple[bool, str]:
        """Whether this lanky ships receipts."""
        if not _shipped():
            return False, "this lanky ships no proofs checked at release"
        return True, "library proofs checked when lanky was released"

    def can_establish(self, fact: Fact, /) -> bool:
        """Whether ``fact`` is one of the library's."""
        return entry_name(fact) is not None and fact.term is not None

    def establish(self, fact: Fact, /) -> Fact:
        """``fact`` proved at release, unless its receipt does not fit or a draw refutes it."""
        why = refusal(fact)
        if why is not None:
            return fact.with_status(fact.status, release_refused=why)
        sampled = TestOracle().establish(fact)
        if sampled is not None and sampled.status is Status.REFUTED:
            why = "an input tried here breaks it"
            return fact.with_status(fact.status, release_refused=why)
        script = proof_of(fact) or ""
        source = claim_statement(fact, True).source(script)
        return (sampled or fact).with_status(
            Status.PROVED,
            "lean",
            proved_at_release=True,
            tactic=script,
            lean_source=f"import Mathlib\n\n{source}",
            lean_version=_shipped()["lean"],
            lean_mathlib=_shipped()["mathlib"],
            lean_axioms=_shipped()["facts"][fact.owner]["axioms"],
        )
