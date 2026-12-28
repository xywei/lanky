"""Written proofs: a claim's body says why it holds, and Lean checks it.

Public facade over :mod:`lanky.proofs.driver`, :mod:`lanky.proofs.compile`,
and :mod:`lanky.proofs.trace`.
"""

from __future__ import annotations

from lanky.proofs.compile import compile_proof, lower_proof_to_ir
from lanky.proofs.driver import check_written_proofs, prove
from lanky.proofs.trace import Proof, ProofError, trace_proof, written_lines

__all__ = [
    "Proof",
    "ProofError",
    "check_written_proofs",
    "compile_proof",
    "lower_proof_to_ir",
    "prove",
    "trace_proof",
    "written_lines",
]
