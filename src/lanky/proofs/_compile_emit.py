"""Backend-independent written-proof lowering into :mod:`lanky.proof_ir`.

Lean-specific syntax tables and tactic emission live strictly inside the
Lean backend package.
"""

from __future__ import annotations

from lanky.proof_ir.lower import lower_proof_to_ir, obligation_from_proof

__all__ = [
    "lower_proof_to_ir",
    "obligation_from_proof",
]
