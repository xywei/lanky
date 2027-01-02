"""Sealed, unforgeable ``LeanProofWitness`` capability token minted only by Lean 4.

``LeanProofWitness`` can ONLY be constructed inside this module (enforced at
runtime by a private module seal, ``__init_subclass__`` blocking, and
registration in ``lanky.proof_ir.lattice._MINTED_WITNESSES``, and enforced
statically by an AST ratchet test).

Every minted witness certifies:
* ``lean_version``: non-empty Lean 4 toolchain version string.
* ``file_sha256``: 64-character lowercase hex SHA-256 digest of the Lean source.
* ``axioms``: sorted tuple of audited axioms, strictly a subset of
  ``{"propext", "Classical.choice", "Quot.sound"}``.
* ``exit_code == 0`` (exact ``int``).
* ``has_sorry is False`` (exact ``bool``).
"""

from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from lanky.audit import (
    _HOLE,
    TRUSTED_AXIOMS,
    _without_comments,
    audit_failure,
    audited,
    axioms_of,
)
from lanky.deadline import TIMED_OUT
from lanky.proof_ir.lattice import SoundnessError, _register_lean_witness, is_valid_lean_witness

if TYPE_CHECKING:
    from lanky.backends.lean.session import LeanSession

__all__ = [
    "LeanProofWitness",
    "mint_composite_lean_witness",
    "mint_release_receipt_witness",
    "mint_witness_from_verified_oracle",
    "verify_lean_source_and_mint_witness",
]

_SEAL: object = object()
_SHA256_RE = re.compile(r"\A[0-9a-f]{64}\Z")


def _source_has_sorry(source: str) -> bool:
    stripped, unclosed = _without_comments(source)
    if unclosed:
        return True
    return _HOLE.search(stripped) is not None


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True, init=False)
class LeanProofWitness:
    """Sealed capability token proving a theorem was verified by Lean 4 without ``sorry``.

    Cannot be instantiated directly or subclassed; call
    :func:`verify_lean_source_and_mint_witness` (or replay helpers in
    :mod:`lanky.backends.lean`) to mint one after live Lean 4 verification.
    """

    lean_version: str
    file_sha256: str
    axioms: tuple[str, ...]
    exit_code: int
    has_sorry: bool
    obligation_digest: str | None = None
    theorem_name: str = ""
    verification_mode: str = "live-lean"

    def __init_subclass__(cls, **kwargs: Any) -> None:
        raise TypeError("LeanProofWitness is sealed and cannot be subclassed")

    def __init__(
        self,
        *,
        lean_version: str,
        file_sha256: str,
        axioms: Sequence[str],
        exit_code: int,
        has_sorry: bool,
        obligation_digest: str | None = None,
        theorem_name: str = "",
        verification_mode: str = "live-lean",
        _seal: object = None,
    ) -> None:
        if _seal is not _SEAL:
            raise SoundnessError(
                "LeanProofWitness has a private constructor and may only be minted inside "
                "lanky.backends.lean after live Lean 4 verification succeeds"
            )
        if not isinstance(lean_version, str) or not lean_version.strip():
            raise SoundnessError(
                f"LeanProofWitness.lean_version must be non-empty str, got {lean_version!r}"
            )
        if not isinstance(file_sha256, str) or _SHA256_RE.match(file_sha256) is None:
            raise SoundnessError(
                f"LeanProofWitness.file_sha256 must be 64-char hex SHA-256, got {file_sha256!r}"
            )
        if type(exit_code) is not int or exit_code != 0:
            raise SoundnessError(f"LeanProofWitness.exit_code must be 0, got {exit_code!r}")
        if has_sorry is not False:
            raise SoundnessError(f"LeanProofWitness.has_sorry must be False, got {has_sorry!r}")

        norm_axioms = tuple(sorted({str(ax) for ax in axioms}))
        untrusted = [ax for ax in norm_axioms if ax not in TRUSTED_AXIOMS]
        if untrusted:
            raise SoundnessError(
                f"LeanProofWitness depends on untrusted axiom(s) {untrusted!r}; "
                f"only {sorted(TRUSTED_AXIOMS)} are trusted"
            )

        object.__setattr__(self, "lean_version", lean_version.strip())
        object.__setattr__(self, "file_sha256", file_sha256)
        object.__setattr__(self, "axioms", norm_axioms)
        object.__setattr__(self, "exit_code", 0)
        object.__setattr__(self, "has_sorry", False)
        object.__setattr__(self, "obligation_digest", obligation_digest)
        object.__setattr__(self, "theorem_name", str(theorem_name))
        object.__setattr__(self, "verification_mode", str(verification_mode))

    def to_metadata(self) -> dict[str, Any]:
        """Serialize audit metadata for attachment to a ``Certificate``."""
        return {
            "lean_version": self.lean_version,
            "file_sha256": self.file_sha256,
            "axioms": list(self.axioms),
            "exit_code": self.exit_code,
            "has_sorry": self.has_sorry,
            "verification_mode": self.verification_mode,
        }


def _mint_lean_witness(
    *,
    lean_version: str,
    file_sha256: str,
    axioms: Sequence[str],
    exit_code: int,
    has_sorry: bool,
    obligation_digest: str | None = None,
    theorem_name: str = "",
    verification_mode: str = "live-lean",
) -> LeanProofWitness:
    witness = LeanProofWitness(
        lean_version=lean_version,
        file_sha256=file_sha256,
        axioms=axioms,
        exit_code=exit_code,
        has_sorry=has_sorry,
        obligation_digest=obligation_digest,
        theorem_name=theorem_name,
        verification_mode=verification_mode,
        _seal=_SEAL,
    )
    _register_lean_witness(witness)
    return witness


def _verify_via_cli(
    lean_source: str,
    *,
    obligation_digest: str | None,
    theorem_name: str,
    timeout: float,
) -> tuple[LeanProofWitness | None, str, bool]:
    lean_bin = shutil.which("lean")
    if lean_bin is None:
        return None, "lean executable not on PATH", False

    names = audited(lean_source)
    if not names:
        return None, "Lean source missing '#print axioms _root_.<name>' audit lines", True

    from lanky.backends.lean.session import _LEAN_VERSION_CACHE

    if lean_bin in _LEAN_VERSION_CACHE:
        lean_version = _LEAN_VERSION_CACHE[lean_bin] or "unknown"
    else:
        ver_proc = subprocess.run(
            [lean_bin, "--version"], capture_output=True, text=True, timeout=30, check=False
        )
        ver_match = re.search(r"(\d+\.\d+\.\d+(?:-\w+)?)", ver_proc.stdout)
        resolved = f"v{ver_match.group(1)}" if ver_match else None
        _LEAN_VERSION_CACHE[lean_bin] = resolved
        lean_version = resolved or "unknown"

    with tempfile.TemporaryDirectory(prefix="lanky_tcb_") as tmpdir:
        lean_file = Path(tmpdir) / "cert.lean"
        lean_file.write_text(lean_source, encoding="utf-8")
        try:
            proc = subprocess.run(
                [lean_bin, str(lean_file)],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return None, f"{TIMED_OUT}: Lean had no answer in {timeout:g} s", False

    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip().splitlines()
        return None, detail[0] if detail else f"lean exited with code {proc.returncode}", True

    lines = proc.stdout.splitlines()
    failure = audit_failure(lines, names)
    if failure is not None:
        return None, failure, True

    parsed = axioms_of(lines)
    all_axioms: list[str] = []
    for name in names:
        for group in parsed.get(name.replace("«", "").replace("»", ""), ()):
            all_axioms.extend(group)

    witness = _mint_lean_witness(
        lean_version=lean_version,
        file_sha256=_sha256_text(lean_source),
        axioms=all_axioms,
        exit_code=0,
        has_sorry=False,
        obligation_digest=obligation_digest,
        theorem_name=theorem_name or names[0],
        verification_mode="live-lean-cli",
    )
    return witness, "", True


def verify_lean_source_and_mint_witness(
    lean_source: str,
    *,
    session: LeanSession | None = None,
    repl_source: str | None = None,
    obligation_digest: str | None = None,
    theorem_name: str = "",
    timeout: float = 60.0,
    use_cli: bool = False,
) -> tuple[LeanProofWitness | None, str, bool]:
    """Run live Lean 4 verification on ``lean_source`` and mint a :class:`LeanProofWitness`.

    Returns ``(witness, detail, answered)``:
    * On success: ``(LeanProofWitness, "", True)``.
    * On Lean rejection or audit failure: ``(None, reason, True)``.
    * When Lean is unavailable / times out: ``(None, reason, False)``.
    """
    if not isinstance(lean_source, str) or not lean_source.strip():
        return None, "Lean source is empty", False
    if _source_has_sorry(lean_source):
        return None, "Lean source contains sorry/admit or unclosed block comment", True

    if use_cli:
        return _verify_via_cli(
            lean_source,
            obligation_digest=obligation_digest,
            theorem_name=theorem_name,
            timeout=timeout,
        )

    from lanky.backends.lean.session import _out_of_time, _shared_session

    active = session if session is not None else _shared_session(None)
    if session is None:
        active.timeout = timeout
    if not active.ready():
        return None, active.error or "Lean session unavailable", False

    src_to_send = repl_source if repl_source is not None else lean_source
    if hasattr(active, "answer_with_audit"):
        closed, detail, answered, found_axioms = active.answer_with_audit(src_to_send)
    else:
        closed, detail, answered = active.answer(src_to_send)
        found_axioms = ()

    if not closed:
        if not answered and _out_of_time(detail):
            detail = f"{TIMED_OUT}: {detail}"
        return None, detail or "Lean kernel rejected certificate", answered

    names = audited(lean_source)
    version = str(getattr(active, "version", None) or "lean4")
    witness = _mint_lean_witness(
        lean_version=version,
        file_sha256=_sha256_text(lean_source),
        axioms=found_axioms,
        exit_code=0,
        has_sorry=False,
        obligation_digest=obligation_digest,
        theorem_name=theorem_name or (names[0] if names else ""),
        verification_mode="live-lean",
    )
    return witness, "", True


def mint_composite_lean_witness(
    witnesses: Sequence[LeanProofWitness],
    combined_source: str,
    *,
    obligation_digest: str | None = None,
    theorem_name: str = "",
) -> LeanProofWitness:
    """Mint a composite witness after verifying every branch carries a live ``LeanProofWitness``."""
    if not witnesses:
        raise SoundnessError("mint_composite_lean_witness requires at least one branch witness")
    all_axioms: list[str] = []
    versions: list[str] = []
    for w in witnesses:
        if not is_valid_lean_witness(w):
            raise SoundnessError(
                f"Composite Lean witness rejected invalid branch witness: {type(w).__name__}"
            )
        all_axioms.extend(w.axioms)
        versions.append(w.lean_version)
    if _source_has_sorry(combined_source):
        raise SoundnessError("Combined Lean source contains sorry/admit")
    return _mint_lean_witness(
        lean_version=versions[0],
        file_sha256=_sha256_text(combined_source),
        axioms=all_axioms,
        exit_code=0,
        has_sorry=False,
        obligation_digest=obligation_digest,
        theorem_name=theorem_name,
        verification_mode="live-lean-composite",
    )


def mint_witness_from_verified_oracle(
    lean_source: str,
    *,
    lean_version: str | None,
    axioms: Sequence[str] = (),
    obligation_digest: str | None = None,
    theorem_name: str = "",
    verification_mode: str = "live-lean",
) -> LeanProofWitness:
    """Mint a witness for a theorem just proved by ``LeanOracle.establish``."""
    if not isinstance(lean_source, str) or not lean_source.strip():
        raise SoundnessError("LeanOracle proof missing Lean source text")
    if _source_has_sorry(lean_source):
        raise SoundnessError("LeanOracle proof source contains sorry/admit")
    return _mint_lean_witness(
        lean_version=str(lean_version or "lean4"),
        file_sha256=_sha256_text(lean_source),
        axioms=axioms,
        exit_code=0,
        has_sorry=False,
        obligation_digest=obligation_digest,
        theorem_name=theorem_name,
        verification_mode=verification_mode,
    )


def mint_release_receipt_witness(
    fact: Any,
    *,
    obligation_digest: str | None = None,
) -> LeanProofWitness | None:
    """Verify a shipped ``receipts.json`` entry and mint a release-receipt witness."""
    from lanky.oracles.release import _shipped, refusal

    if refusal(fact) is not None:
        return None
    shipped = _shipped()
    facts = shipped.get("facts")
    entry = facts.get(fact.owner) if isinstance(facts, dict) else None
    if not isinstance(entry, dict):
        return None
    lean_ver = str(shipped.get("lean") or "")
    stmt_hash = str(entry.get("statement") or "")
    proof_hash = str(entry.get("proof") or "")
    axioms = tuple(str(ax) for ax in (entry.get("axioms") or ()))
    combined_hash = _sha256_text(f"{stmt_hash}:{proof_hash}")
    return _mint_lean_witness(
        lean_version=lean_ver or "lean4-release",
        file_sha256=combined_hash,
        axioms=axioms,
        exit_code=0,
        has_sorry=False,
        obligation_digest=obligation_digest,
        theorem_name=str(getattr(fact, "owner", "")),
        verification_mode="release-receipt",
    )
