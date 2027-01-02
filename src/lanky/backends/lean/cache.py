"""On-disk proof cache and key normalization for the Lean oracle."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

from lanky import audit, costs
from lanky import mathlib as mathlib_mode
from lanky.audit import audited, declares
from lanky.backends.lean.printer import default_proof_cache_dir

__all__ = [
    "ProofCache",
    "default_proof_cache_dir",
]


def _mathlib_key(directory: str | None) -> str | None:
    """The key of a Mathlib project's answers (:func:`lanky.mathlib.build_key`), or ``None``."""
    return None if directory is None else mathlib_mode.build_key(directory)


def _judge() -> str:
    """A digest of the code that says whether Lean's answer is a proof.

    The cache keeps that verdict, and not what Lean said. So a correction to the audit
    has to leave behind the verdicts given before it.
    """
    digest = hashlib.sha256()
    here = Path(__file__)
    for path in (Path(audit.__file__), here, here.with_name("session.py")):
        digest.update(path.read_bytes())
    return digest.hexdigest()


#: Read once, with the code it is the digest of.
_JUDGE = _judge()


_DECLARED = "\x00"

_READS_NAMES = re.compile(
    r"decl_name%|`|getDeclName|Lean\.Elab|Lean\.Meta|#eval"
    r"|(?<![\w'!?.])(?:run_tac|run_cmd|run_elab|run_meta|by_elab|elab|elab_rules|macro"
    r"|macro_rules|syntax|initialize)(?![\w'!?])"
)


def _unnamed(source: str) -> tuple[str, re.Pattern | None]:
    """Normalize a command by replacing its declared theorem name with ``_DECLARED``."""
    if _DECLARED in source or not declares(source) or _READS_NAMES.search(source):
        return source, None
    names = audited(source)
    if not names:
        return source, None
    name = names[0]
    quoted = re.escape(name)
    own = re.compile(
        rf"^(theorem ){quoted}(?=(?:\.as_cited)?\s)"
        rf"|^(#print axioms _root_\.){quoted}(?=(?:\.as_cited)?$)"
        rf"|(?<=:=\n)(  ){quoted}$",
        re.MULTILINE,
    )
    text = own.sub(lambda match: "".join(filter(None, match.groups())) + _DECLARED, source)
    last = re.escape(name.rsplit(".", 1)[-1].replace("«", "").replace("»", ""))
    unquoted = text.replace("«", " ").replace("»", " ")
    if re.search(rf"(?<![\w'!?]){last}(?![\w'!?])", unquoted):
        return source, None
    pattern = re.compile(r"(?<![\w'!?.])(_root_\.)?" + quoted + r"(?![\w'!?])")
    return text, pattern


def _kept_under(source: str) -> tuple[str, str, re.Pattern | None] | None:
    if _DECLARED in source:
        return None
    text, pattern = _unnamed(source)
    return (f"unnamed\n{text}" if pattern is not None else text), text, pattern


class ProofCache:
    """On-disk cache of Lean answers, stop records, and written-proof diagnostics."""

    def __init__(self, directory: str | None) -> None:
        self.directory = directory

    def _path(self, version: str | None, source: str) -> str | None:
        if not self.directory:
            return None
        from lanky.backends.lean.session import DEFAULT_HEARTBEATS, heartbeats

        # Lean's answer depends on the heartbeats it was given, so another count is another key
        given = heartbeats()
        counted = "" if given == DEFAULT_HEARTBEATS else f"heartbeats {given}\n"
        key = hashlib.sha256(f"{_JUDGE}\n{counted}{version}\n{source}".encode()).hexdigest()
        return os.path.join(self.directory, key[:2], f"{key}.json")

    def _read_json(self, version: str | None, text: str) -> dict | None:
        path = self._path(version, text)
        if path is None:
            return None
        try:
            with open(path, encoding="utf-8") as handle:
                record = json.load(handle)
        except (OSError, ValueError):
            return None
        return record if isinstance(record, dict) else None

    @staticmethod
    def _questions(questions: list[str]) -> str:
        return "stopped\n" + json.dumps(questions)

    def stopped(
        self, version: str | None, questions: list[str], budget: float | None, timeout: float
    ) -> dict | None:
        """Cached stop outcome for ``questions`` under at least as much time, or ``None``."""
        record = self._read_json(version, self._questions(questions))
        if record is None or record.get("questions") != questions:
            return None
        kept_budget, kept_timeout = record.get("budget"), record.get("timeout")
        if not isinstance(kept_timeout, int | float) or timeout > kept_timeout:
            return None
        if kept_budget is not None and (budget is None or budget > kept_budget):
            return None
        outcome = record.get("outcome")
        return outcome if isinstance(outcome, dict) else None

    def stop(
        self,
        version: str | None,
        questions: list[str],
        budget: float | None,
        timeout: float,
        outcome: dict,
    ) -> None:
        """Record where a check stopped when time ran out on ``questions``."""
        self._write(
            version,
            self._questions(questions),
            {
                "version": version,
                "questions": questions,
                "budget": budget,
                "timeout": timeout,
                "outcome": outcome,
            },
        )

    def key(self, version: str | None, source: str) -> str | None:
        """Where the answer to ``source`` under ``version`` is kept, or ``None``."""
        kept = _kept_under(source)
        return None if kept is None else self._path(version, kept[0])

    def get(self, version: str | None, source: str) -> tuple[bool, str] | None:
        """Return cached ``(closed, detail)`` for ``source`` under ``version``, or ``None``."""
        kept = _kept_under(source)
        if kept is None:
            return None
        hashed, text, name = kept
        record = self._read_json(version, hashed)
        if record is None or record.get("source") != text:
            return None
        costs.count("lean", from_cache=1)
        detail = str(record.get("detail", ""))
        if name is not None:
            detail = detail.replace(_DECLARED, audited(source)[0])
        return record.get("closed") is True, detail

    def put(self, version: str | None, source: str, closed: bool, detail: str) -> None:
        """Store Lean's answer for ``source`` under ``version``."""
        kept = _kept_under(source)
        if kept is None:
            return
        hashed, text, name = kept
        if name is not None:
            detail = name.sub(lambda match: (match.group(1) or "") + _DECLARED, detail)
        self._write(
            version,
            hashed,
            {"version": version, "source": text, "closed": closed, "detail": detail},
        )

    def said(self, version: str | None, source: str) -> dict | None:
        """Return cached diagnostics for a written-proof command, or ``None``."""
        record = self._read_json(version, f"said\n{source}")
        if record is None or record.get("source") != source:
            return None
        if not isinstance(record.get("messages"), list):
            return None
        costs.count("lean", from_cache=1)
        return record

    def keep_said(self, version: str | None, source: str, record: dict) -> None:
        """Store written-proof diagnostics for ``source`` under ``version``."""
        self._write(
            version, f"said\n{source}", {**record, "version": version, "source": source}
        )

    def _write(self, version: str | None, text: str, record: dict) -> None:
        path = self._path(version, text)
        if path is None:
            return
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            fd, scratch = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
        except OSError:
            return
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(record, handle, default=str)
            os.replace(scratch, path)
        except (OSError, TypeError, ValueError):
            with contextlib.suppress(OSError):
                os.remove(scratch)
