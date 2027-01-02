"""What a Lean command has to answer before lanky takes it as a proof, and what it may hold."""

from __future__ import annotations

import re
from collections.abc import Collection, Sequence

__all__ = [
    "REFUSED_WORDS",
    "TRUSTED_AXIOMS",
    "audit_failure",
    "audit_lines",
    "audited",
    "axioms_of",
    "refusal",
    "screen",
]

#: The axioms a proof may rest on: Lean's own, which Mathlib rests on too.
TRUSTED_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})

#: How lanky's audit of a theorem starts a line (see :func:`audit_lines`).
_AUDIT = "#print axioms _root_."

#: Lean's answer to ``#print axioms``: the theorem, then its axioms or none.
_ANSWER = re.compile(
    r"\A'(?P<name>.*)' (?:depends on axioms: \[(?P<axioms>[^\]]*)\]"
    r"|does not depend on any axioms)\s*\Z",
    re.DOTALL,
)


def audit_lines(names: Sequence[str]) -> str:
    """The audit lanky ends a command with: ``#print axioms _root_.<name>``, a line each."""
    return "\n".join(f"{_AUDIT}{name}" for name in names)


def audited(source: str) -> tuple[str, ...]:
    """The theorems the audit at the end of ``source`` asks about, in order; ``()`` for none."""
    names: list[str] = []
    for line in reversed(source.rstrip().splitlines()):
        if not line.strip():
            continue
        if not line.startswith(_AUDIT):
            break
        names.append(line[len(_AUDIT) :].strip())
    return tuple(reversed(names))


def declares(source: str) -> bool:
    """Whether ``source`` declares a theorem at the start of a line, as lanky's commands do."""
    return re.search(r"^theorem\s", source, re.MULTILINE) is not None


def _plain(name: str) -> str:
    """A Lean name without its quotation marks: ``Lanky.«fun»`` is ``Lanky.fun``."""
    return name.replace("«", "").replace("»", "")


def axioms_of(messages: Sequence[str]) -> dict[str, list[tuple[str, ...]]]:
    """The axioms Lean named for each theorem ``#print axioms`` asked about, answer by answer."""
    answers: dict[str, list[tuple[str, ...]]] = {}
    for message in messages:
        found = _ANSWER.match(str(message).strip())
        if found is None:
            continue
        said = found.group("axioms")
        axioms = tuple(
            part.strip() for part in (said or "").replace("\n", " ").split(",") if part.strip()
        )
        answers.setdefault(_plain(found.group("name")), []).append(axioms)
    return answers


def audit_failure(
    messages: Sequence[str], names: Sequence[str], allowed: Collection[str] = TRUSTED_AXIOMS
) -> str | None:
    """Why Lean's answers do not pass the audit of ``names``; ``None`` when they do."""
    answers = axioms_of(messages)
    for name in names:
        got = answers.get(_plain(name), [])
        if not got:
            return (
                f"Lean did not answer the axiom audit of {name}: something in the "
                "command stopped Lean before it, or declared the theorem under "
                "another name"
            )
        if len(got) > 1:
            return (
                f"Lean answered the axiom audit of {name} {len(got)} times, where lanky asked once"
            )
        untrusted = [axiom for axiom in got[0] if axiom not in allowed]
        if untrusted:
            listing = ", ".join(untrusted)
            return (
                f"{name} rests on {listing}, which lanky does not take as proof: a "
                "proof rests on propext, Classical.choice and Quot.sound at most"
            )
    return None


# {{{ the screen

#: The words a proof never needs and a command around it could use (see the
#: module docstring). ``native`` covers ``decide +native``, and
#: ``ofReduceBool`` and ``trustCompiler`` the axioms the compiler's answers
#: rest on.
_REFUSED_WORDS = (
    "run_tac",
    "run_cmd",
    "run_elab",
    "run_meta",
    "elab",
    "elab_rules",
    "macro",
    "macro_rules",
    "syntax",
    "notation",
    "infix",
    "infixl",
    "infixr",
    "prefix",
    "postfix",
    "axiom",
    "unsafe",
    "native_decide",
    "native",
    "ofReduceBool",
    "trustCompiler",
    "implemented_by",
    "extern",
    "namespace",
    "section",
    "end",
    "open",
    "export",
    "theorem",
    "lemma",
    "def",
    "abbrev",
    "instance",
    "example",
    "structure",
    "inductive",
    "class",
    "opaque",
    "attribute",
    "import",
    "initialize",
    "builtin_initialize",
    "set_option",
)

#: A character a Lean name can have, which a refused word must not touch on
#: either side: ``update_def`` and ``Nat.end`` are names, not the words.
_NAME_CHARACTER = r"[A-Za-z0-9_.'!?«»]"

_WORD = re.compile(
    rf"(?<!{_NAME_CHARACTER})(?P<word>{'|'.join(sorted(_REFUSED_WORDS, key=len, reverse=True))})"
    rf"(?!{_NAME_CHARACTER})"
)

#: The words a screened script may not use, each a token on its own: ``end``
#: is refused, ``Finset.sum_def`` and ``Foo.end`` are not.
REFUSED_WORDS = frozenset(_REFUSED_WORDS)

#: The holes a library proof may not leave: its claim reads proved on its
#: proof alone, and a hole would make that a failure on every check.
_HOLE = re.compile(rf"(?<!{_NAME_CHARACTER})(?P<word>sorry|admit)(?!{_NAME_CHARACTER})")

#: ``set_option maxHeartbeats N in``, which a library proof may use to give a
#: slow step its time, and nothing else may.
_HEARTBEATS = re.compile(
    rf"(?<!{_NAME_CHARACTER})set_option\s+maxHeartbeats\s+\d+\s+in(?!{_NAME_CHARACTER})"
)

#: The names whose axioms trust the compiler, refused wherever they stand, a
#: component of a longer name included: ``Lean.ofReduceBool``.
_COMPILER = re.compile(r"ofReduceBool|ofReduceNat|trustCompiler|native_decide|implemented_by")

#: A ``#`` command, ``#exit``, ``#print``, ``#eval``: a ``#`` and a name.
_COMMAND = re.compile(r"#\s*[A-Za-z_]")


def _without_comments(script: str) -> tuple[str, bool]:
    """``script`` with its comments blanked, and whether a block comment is left open."""
    out: list[str] = []
    depth = 0
    index = 0
    while index < len(script):
        if script.startswith("/-", index):
            depth += 1
            index += 2
            continue
        if depth and script.startswith("-/", index):
            depth -= 1
            index += 2
            continue
        if depth:
            out.append("\n" if script[index] == "\n" else " ")
            index += 1
            continue
        if script.startswith("--", index):
            end = script.find("\n", index)
            end = len(script) if end < 0 else end
            out.append(" " * (end - index))
            index = end
            continue
        out.append(script[index])
        index += 1
    return "".join(out), depth > 0


def screen(script: str, library: bool = False) -> str | None:
    """Why ``script`` cannot be handed to Lean as a proof; ``None`` when it can."""
    refused = refusal(script, library)
    return None if refused is None else refused[0]


#: What to write instead of a word the screen refuses, by what the word does.
_DECLARING = frozenset(
    {
        "theorem",
        "lemma",
        "def",
        "abbrev",
        "instance",
        "example",
        "structure",
        "inductive",
        "class",
        "opaque",
    }
)
_SCOPING = frozenset({"namespace", "section", "end", "export"})
_SYNTAX = frozenset(
    {
        "run_tac",
        "run_cmd",
        "run_elab",
        "run_meta",
        "elab",
        "elab_rules",
        "macro",
        "macro_rules",
        "syntax",
        "notation",
        "infix",
        "infixl",
        "infixr",
        "prefix",
        "postfix",
    }
)
_TRUSTING = frozenset({"axiom", "unsafe", "native", "extern", "implemented_by"})


def _fix_for_word(word: str) -> str:
    """What to write instead of a refused word, in a clause that follows ``Fix:``."""
    if word == "set_option":
        return (
            "take set_option out; to give each attempt more steps, set LANKY_LEAN_HEARTBEATS, "
            "and for more seconds, set LANKY_LEAN_BUDGET"
        )
    if word in _DECLARING:
        return (
            f"take {word} out; state what the proof needs with have inside the "
            "script, or as a @claim of its own"
        )
    if word == "open":
        return "take open out, and write each name in full, as Finset.sum_comm"
    if word == "import":
        return "take import out; lanky imports Mathlib itself where the claim needs it"
    if word in _SCOPING:
        return f"take {word} out; the script is one proof, and lanky writes the command around it"
    if word in _SYNTAX:
        return f"take {word} out, and write the proof in tactics"
    if word in _TRUSTING:
        return f"take {word} out; a proof rests on the kernel and Lean's three axioms alone"
    return f"take {word} out; a proof changes nothing outside itself"


def refusal(script: str, library: bool = False) -> tuple[str, str] | None:
    """Why the screen refuses ``script``, and what to write instead; ``None`` when it passes."""
    if not isinstance(script, str):
        return (
            f"a proof is Lean text, not {type(script).__name__}",
            "give the script as a string, the tactics that follow := by",
        )
    text, unclosed = _without_comments(script)
    if unclosed:
        return (
            "it opens a block comment, /-, and does not close it, which hides "
            "everything after it from Lean",
            "close the comment with -/",
        )
    command = _COMMAND.search(text)
    if command is not None:
        word = re.match(r"#\s*[A-Za-z_][A-Za-z0-9_]*", text[command.start() :])
        shown = word.group(0) if word else "#"
        return (
            f"it has {shown}, a Lean command",
            f"take {shown} out; lanky writes every command around the script, and "
            "lanky check --show-lean prints them",
        )
    compiler = _COMPILER.search(text)
    if compiler is not None:
        found = compiler.group(0)
        fix = (
            "prove it with decide, which the kernel checks"
            if found == "native_decide"
            else f"take {found} out; a proof rests on the kernel alone"
        )
        return f"it has {found}, which trusts the compiler and not the kernel", fix
    if library:
        text = _HEARTBEATS.sub(" ", text)
    found = _WORD.search(text)
    if found is not None:
        word = found.group("word")
        return f"it has {word}, which a proof never needs", _fix_for_word(word)
    if library:
        hole = _HOLE.search(text)
        if hole is not None:
            return (
                f"it leaves a hole ({hole.group('word')}), and a library proof leaves none",
                "finish the proof where the hole is",
            )
    return None


# }}}
