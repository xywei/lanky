"""On-disk proof cache and key normalization for the Lean oracle."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import tempfile

from lanky import mathlib as mathlib_mode
from lanky.audit import audited, declares
from lanky.lean import default_proof_cache_dir

__all__ = [
    "ProofCache",
    "default_proof_cache_dir",
]


def _mathlib_key(directory: str | None) -> str | None:
    """The key a Mathlib project's answers are kept under, read from its files.

    ``v4.29.1+mathlib@v4.29.1 (5e932f9...)``: the toolchain its REPL runs and
    the Mathlib its manifest pins, both known without starting a session, so
    that a warm check reads them back without one (#118). A Mathlib upgrade
    is a new key, and reads no stale answer. ``None`` when either cannot be
    read.
    """
    if directory is None:
        return None
    version = mathlib_mode.toolchain(directory)
    revision = mathlib_mode.revision(directory)
    if not version or not revision:
        return None
    return f"{version}+mathlib@{revision}"


#: What the declared name is replaced by in the text an answer is kept under
#: (:func:`_unnamed`): a character no Lean source holds.
_DECLARED = "\x00"

#: What, in a command, can read the name of the theorem it declares without
#: spelling it where lanky writes it: ``decl_name%``, a name quoted with
#: backquotes, and meta-programming, which can ask the elaborator what it is
#: declaring. A text holding any of them is kept under its name
#: (:func:`_unnamed`).
_READS_NAMES = re.compile(
    r"decl_name%|`|getDeclName|Lean\.Elab|Lean\.Meta|#eval"
    r"|(?<![\w'!?.])(?:run_tac|run_cmd|run_elab|run_meta|by_elab|elab|elab_rules|macro"
    r"|macro_rules|syntax|initialize)(?![\w'!?])"
)


def _unnamed(source: str) -> tuple[str, re.Pattern | None]:
    """``source`` with the theorem it declares renamed :data:`_DECLARED`, and the pattern.

    The name is the first one the axiom audit asks about (:func:`lanky.audit.audited`),
    and it is renamed only where lanky writes it: the theorem's header, the
    header of the ``as_cited`` theorem a citable claim declares under it and
    the proof of that from the theorem, ``:=`` and the name on a line of its
    own, and the axiom audit. Then the text is decided by Lean as it was:
    nothing in core Lean or Mathlib lives under ``Lanky``, every command is
    elaborated on its own, and nothing else in it can tell the name.

    A text that could is kept as it is, with ``None``: one that names the
    theorem anywhere else, by its full name, by its last component (which
    inside the theorem names it too) or quoted as ``Lanky.«f»``; one that
    reads the name some other way (:data:`_READS_NAMES`), as a statement
    that ``decl_name%`` is ``Lanky.f`` does, which Lean proves of ``Lanky.f``
    and refutes of ``Lanky.g``; one that holds
    :data:`_DECLARED` already; and one that declares nothing. A longer name
    that starts with the declared one, ``Lanky.f_x`` beside ``Lanky.f``, is
    another name, and is part of the text.
    """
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
        # named somewhere lanky does not write it
        return source, None
    pattern = re.compile(r"(?<![\w'!?.])(_root_\.)?" + quoted + r"(?![\w'!?])")
    return text, pattern


def _kept_under(source: str) -> tuple[str, str, re.Pattern | None] | None:
    """What an answer to ``source`` is hashed under, the text its record keeps, and the pattern.

    A text with its name taken out (:func:`_unnamed`) is hashed under
    ``unnamed`` and the text, so that no text kept as it is lands on its
    record; ``None`` for a text holding :data:`_DECLARED`, of which nothing is
    kept, since it could read a record kept under another part's name.
    """
    if _DECLARED in source:
        return None
    text, pattern = _unnamed(source)
    return (f"unnamed\n{text}" if pattern is not None else text), text, pattern


class ProofCache:
    """Lean's answers to the declarations an obligation sends, kept by their source.

    A file checked again sends Lean the same declarations, since a kernel's
    statements change only when the kernel does, and an obligation of a few
    dozen parts is seconds of Lean each time. So each answer that is Lean's
    own (:meth:`LeanSession.answer`), a proof accepted or an error reported,
    is kept under the hash of the Lean version and the declaration's source,
    and read back instead of asked again. A timeout, a spent budget and a
    REPL that could not be reached are not kept as answers, since asked again
    they may be answered. A part read back says so (``cached`` in its
    record), and its source is the one ``--show-lean`` prints and ``lean``
    replays.

    What a question came to when its time ran out is kept apart, as where it
    stopped (:meth:`stop`). A claim whose ladder its budget cut short, or a
    part an attempt at which timed out, is left open by the check, and the
    check after it, which reads every kept answer for nothing and so has the
    whole budget for the attempts that were never answered, used to start
    Lean for them (#134). With the record, a check given no more time than
    the one that stopped (:meth:`stopped`) leaves the question open as that
    check did, in its words, and starts no Lean; a check given more time, a
    larger budget or timeout, asks Lean again. Only a kept answer ever
    proves anything: the record says what was not answered, and why.

    An answer is kept under the declaration's text with the declared name
    taken out (:func:`_unnamed`), so two parts that state the same thing under
    two names, a third of a large kernel's, are asked once, and Lean's words
    come back about the theorem that was asked. Everything else in the text
    is in the key, the statement, every hypothesis and the script, and the
    record keeps that text and is read only for the same one.
    """

    def __init__(self, directory: str | None) -> None:
        self.directory = directory

    def _path(self, version: str | None, source: str) -> str | None:
        if not self.directory:
            return None
        key = hashlib.sha256(f"{version}\n{source}".encode()).hexdigest()
        return os.path.join(self.directory, key[:2], f"{key}.json")

    @staticmethod
    def _questions(questions: list[str]) -> str:
        """The text a stop record is kept under: every declaration of the question, in order."""
        return "stopped\n" + json.dumps(questions)

    def stopped(
        self, version: str | None, questions: list[str], budget: float | None, timeout: float
    ) -> dict | None:
        """What a check left open of ``questions`` when its time ran out, or ``None``.

        ``questions`` are the declarations of one question in the order they
        are asked, a claim's side conditions and ladder or a part's attempts,
        and the record is found only for the same ones under the same Lean
        (:meth:`stop`). It is ``None`` too when this check has more time
        than the one that stopped: a larger budget, ``None`` being none at
        all, or a larger timeout for each attempt.
        """
        path = self._path(version, self._questions(questions))
        if path is None:
            return None
        try:
            with open(path, encoding="utf-8") as handle:
                record = json.load(handle)
        except (OSError, ValueError):
            return None
        if not isinstance(record, dict) or record.get("questions") != questions:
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
        """Keep what a check came to on ``questions`` when its time ran out (see :meth:`stopped`).

        ``budget`` and ``timeout`` are the time it had, and ``outcome`` what
        it said, which a check with no more time says again.
        """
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
        """Where the answer to ``source`` is kept, the same for one answer; ``None`` for none."""
        kept = _kept_under(source)
        return None if kept is None else self._path(version, kept[0])

    def get(self, version: str | None, source: str) -> tuple[bool, str] | None:
        """The answer kept for ``source`` under ``version``, or ``None``."""
        kept = _kept_under(source)
        if kept is None:
            return None
        hashed, text, name = kept
        path = self._path(version, hashed)
        if path is None:
            return None
        try:
            with open(path, encoding="utf-8") as handle:
                record = json.load(handle)
        except (OSError, ValueError):
            return None
        if not isinstance(record, dict) or record.get("source") != text:
            return None
        detail = str(record.get("detail", ""))
        if name is not None:
            # Lean's words, about the theorem asked
            detail = detail.replace(_DECLARED, audited(source)[0])
        return bool(record.get("closed")), detail

    def put(self, version: str | None, source: str, closed: bool, detail: str) -> None:
        """Keep Lean's answer; a cache that cannot be written is no cache."""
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
        """Everything Lean said of a command, kept for ``source`` (:meth:`LeanSession.said`)."""
        path = self._path(version, f"said\n{source}")
        if path is None:
            return None
        try:
            with open(path, encoding="utf-8") as handle:
                record = json.load(handle)
        except (OSError, ValueError):
            return None
        if not isinstance(record, dict) or record.get("source") != source:
            return None
        if not isinstance(record.get("messages"), list):
            return None
        return record

    def keep_said(self, version: str | None, source: str, record: dict) -> None:
        """Keep what Lean said of a command, as :meth:`said` reads it back."""
        self._write(
            version, f"said\n{source}", {**record, "version": version, "source": source}
        )

    def _write(self, version: str | None, text: str, record: dict) -> None:
        """Write ``record`` where ``text`` is kept under ``version``, whole or not at all."""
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
