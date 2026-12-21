"""What a proof cites: one :class:`Citation` for every fact cited, and how each is restated in
Lean.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from lanky._term_ops import override as _override
from lanky._term_ops import shown_value as _shown
from lanky.terms import Forall, conjuncts, structurally_equal

__all__ = [
    "Citation",
    "CitedText",
    "Premise",
    "Proved",
    "ProvedTexts",
    "Restatement",
    "closed_with",
    "premises_of",
    "proved_text",
    "proved_texts",
    "restatements",
    "vacuity_question",
]


@dataclass(frozen=True, eq=False)
class Citation:
    """One fact cited, and where: by a step of a written proof, or by a hypothesis of a part."""

    source: Any
    values: tuple[Any, ...] | None = None
    line: int | None = None
    hypothesis: int | None = None
    bracket: bool = False

    @property
    def name(self) -> str:
        """The name the fact is cited by: ``pde``, ``log_of_a_power``, ``claim``."""
        source = self.source
        for attribute in ("__name__", "name"):
            name = getattr(source, attribute, None)
            if isinstance(name, str) and name:
                return name
        return getattr(source, "qualname", None) or repr(source)

    @property
    def fact(self) -> str:
        """The ledger id of a cited theorem, which the citing claim rests on; ``""`` for none."""
        return getattr(self.source, "fact_id", None) or ""

    @property
    def is_claim(self) -> bool:
        """Whether this is the claim at a point, which is the induction."""
        from lanky.proofs.trace import ClaimDef

        return isinstance(self.source, ClaimDef)

    def text(self, values: tuple[Any, ...] | None = None) -> str:
        """How the citation is written: ``pde[i, a - 2, b]``, ``stored``, ``gauss(n - 1)``."""
        values = self.values if values is None else values
        if values is None:
            return self.name
        written = getattr(self.source, "written", None)
        if callable(written):
            return str(written(tuple(values), self.bracket))
        if hasattr(self.source, "variables") and hasattr(self.source, "goal"):
            return _claim_text(self.source, self.name, tuple(values))
        if self.bracket:
            return f"{self.name}[{', '.join(_shown(value) for value in values)}]"
        return f"{self.name}({', '.join(_shown(value) for value in values)})"


def _claim_text(claim: Any, name: str, values: tuple[Any, ...]) -> str:
    """Another claim at values: ``gauss(n - 1)``, ``other.conclusion[k]``, or both."""
    from lanky.surface import levels

    count = len(getattr(claim, "variables", ()))
    inputs, point = values[:count], values[count:]
    text = name
    if any(value is not None for value in inputs):
        text += f"({', '.join('_' if value is None else _shown(value) for value in inputs)})"
    if any(value is not None for value in point):
        text += ".conclusion"
        start = 0
        for binders, _guard in levels(claim.goal):
            part = point[start : start + len(binders)]
            start += len(binders)
            if not part or all(value is None for value in part):
                break
            text += f"[{', '.join('_' if value is None else _shown(value) for value in part)}]"
    return text


class Premise:
    """A theorem a cited theorem's own proof cited, known by the text its command proved."""

    def __init__(
        self, name: str, fact_id: str, text: str, premises: tuple[Premise, ...] = ()
    ) -> None:
        self.__name__ = name
        self.fact_id = fact_id
        self.text = text
        self.premises = premises

    def __repr__(self) -> str:
        """``<premise log_of_a_power>``."""
        return f"<premise {self.__name__}>"


# {{{ cited texts


@dataclass(frozen=True)
class CitedText:
    """What a proved theorem's own command proved for its citers."""

    name: str
    text: str
    premises: tuple[str, ...] = ()


#: What each proved theorem's own command proved for its citers, by fact id:
#: a :class:`CitedText`, a :class:`Proved`, or its text alone; or the Lean
#: oracle's :class:`ProvedTexts` itself. The check of a file sets it as it goes.
_PROVED_TEXTS: ContextVar[Any] = ContextVar("lanky_proved_texts", default=None)


def proved_texts(texts: Mapping[str, Any] | ProvedTexts) -> Any:
    """Temporarily set ``texts`` as the map of proved cited-theorem statements."""
    return _override(_PROVED_TEXTS, texts if isinstance(texts, ProvedTexts) else dict(texts))


def proved_text(fact_id: str | None, term: Any = None) -> CitedText | None:
    """The text a theorem's own command proved, as the check recorded it; ``None`` for none."""
    texts = _PROVED_TEXTS.get()
    found = None if texts is None or fact_id is None else texts.get(fact_id)
    if found is None or isinstance(found, CitedText):
        return found
    if isinstance(found, Proved):
        if term is not None and found.term is not None and not structurally_equal(found.term, term):
            return None
        return CitedText(found.name.removeprefix("Lanky."), found.text, found.premises)
    return CitedText(fact_id or "", str(found))


def premises_of(fact_id: str, seen: tuple[str, ...] = (), term: Any = None) -> tuple[Premise, ...]:
    """The theorems a proved theorem's ``as_cited`` takes, each by its proved text."""
    found = proved_text(fact_id, term)
    if found is None:
        return ()
    out: list[Premise] = []
    for premise in found.premises:
        if premise in (*seen, fact_id):
            circle = " -> ".join((*seen, fact_id, premise))
            raise ValueError(f"the citations go round in a circle: {circle}")
        cited = proved_text(premise)
        if cited is None:
            raise ValueError(
                f"{found.name} was proved citing {premise}, which has no proved text; "
                "a citation rests on proved texts all the way down"
            )
        out.append(
            Premise(cited.name, premise, cited.text, premises_of(premise, (*seen, fact_id)))
        )
    return tuple(out)


def closed_with(source: str, name: str, text: str) -> bool:
    """Whether the command ``source`` proves ``text`` as ``name.as_cited``, byte for byte."""
    head = f"theorem {name}.as_cited"
    lines = source.splitlines()
    for index, line in enumerate(lines[:-1]):
        if not (line == head + " :" or (line.startswith(head + " (") and line.endswith(" :"))):
            continue
        statement = lines[index + 1]
        if statement in (f"    {text} :=", f"    {text} := by"):
            return True
    return False


# }}}


# {{{ the vacuity question


def vacuity_question(
    owner: str,
    theorems: Sequence[Any],
    where: str | None = None,
    points: Sequence[tuple[str, tuple[Any, ...]]] = (),
    mathlib: bool = False,
    variables: Sequence[tuple[Any, Any]] = (),
    conditions: Sequence[Any] = (),
    case: str = "",
) -> Any:
    """Whether the cited theorems without a proved text prove ``False`` together, as a fact."""
    from lanky.ledger import Fact
    from lanky.terms import LogicalAnd

    printed = [
        theorem
        for theorem in dict.fromkeys(theorems)
        if getattr(theorem, "term", None) is not None
        and proved_text(getattr(theorem, "fact_id", None), theorem.term) is None
    ]
    if not printed:
        return None
    terms = tuple(theorem.term for theorem in printed)
    guards = (*terms, *conditions)
    guard = guards[0] if len(guards) == 1 else LogicalAnd(guards)
    names = ", ".join(theorem.__name__ for theorem in printed)
    term: Any = Forall(tuple(variables), False, guard)
    position = {theorem.fact_id: index for index, theorem in enumerate(printed)}
    taken: list[tuple[int, tuple[Any, ...]]] = []
    seen: set[tuple[str, tuple[str, ...]]] = set()
    for fact_id, values in points:
        # a point once, told apart by its text: a term is not hashed
        key = (fact_id, tuple(_shown(value) for value in values))
        if key in seen or fact_id not in position:
            continue
        seen.add(key)
        if isinstance(terms[position[fact_id]], Forall):
            taken.append((position[fact_id], tuple(values)))
    if variables and not taken:
        return None
    if taken:
        from lanky.obligations import Hints, Instance, Obligation, Part

        label = f"the theorems {owner} cites without a proved text, where its proof takes them"
        if case:
            label += f" {case}"
        part = Part(
            "citations",
            label,
            term,
            Hints(instances=tuple(Instance(index, values) for index, values in taken)),
            mathlib=mathlib,
        )
        term = _Question(Obligation(parts=(part,)), names, case)
    suffix = "@" + re.sub(r"[^0-9A-Za-z]+", "-", case).strip("-") if case else ""
    said = f" {case}" if case else ""
    return Fact(
        id=f"{owner}:citations{suffix}",
        kind="hypotheses",
        statement=(
            f"the theorems {owner} cites without a proved text ({names}) are inconsistent{said}"
        ),
        term=term,
        where=where,
        owner=owner,
    )


class _Question:
    """The question of :func:`vacuity_question` taken at points, as Lean is asked it."""

    def __init__(self, obligation: Any, names: str, case: str = "") -> None:
        self.obligation = obligation
        self.names = names
        self.case = case

    def lean_obligation(self) -> Any:
        return self.obligation

    def __str__(self) -> str:
        where = f" {self.case}" if self.case else ""
        return f"{self.names}, where the proof takes them{where}, prove False"


#: The values tried for each integer variable when a case is looked for a point of.
_INTEGERS = (0, 1, 2, 3, 4, 5, 6, -1, -2, -3)

#: The values tried for a real or complex variable.
_NUMBERS = (1, 2, 0, -1, 3)

#: How many points are tried at most.
_TRIES = 4096

#: How many of the integers a case's conditions name are tried, with their neighbours.
_NAMED = 8


def _integers_named(conditions: Sequence[Any]) -> tuple[int, ...]:
    """The integers ``conditions`` name, past the small ones, each with its neighbours."""
    import numbers

    from lanky.terms import init_args

    found: dict[int, None] = {}
    stack = list(conditions)
    while stack and len(found) < _NAMED:
        item = stack.pop()
        if isinstance(item, bool):
            continue
        if isinstance(item, numbers.Integral):
            if int(item) not in _INTEGERS:
                found[int(item)] = None
            continue
        if isinstance(item, (tuple, list)):
            stack.extend(item)
        elif hasattr(item, "mapper_method"):
            try:
                stack.extend(init_args(item))
            except Exception:  # noqa: BLE001 - what cannot be taken apart names nothing
                continue
    return tuple(
        value + step for value in found for step in (0, -1, 1) if value + step not in _INTEGERS
    )


def satisfiable(variables: Sequence[tuple[Any, Any]], conditions: Sequence[Any]) -> bool:
    """Whether some values of ``variables`` satisfy ``conditions`` and their domains, as found."""
    from lanky.induction import domain_conditions
    from lanky.prelude import FinType, FnType, Refined, Sort
    from lanky.terms import evaluate

    named = _integers_named(conditions)
    integers = tuple(dict.fromkeys((*_INTEGERS, *named)))
    choices: list[tuple[Any, ...]] = []
    tests = list(conditions)
    for var, sort in variables:
        base = sort
        while isinstance(base, Refined):
            base = base.base
        tests += list(domain_conditions(var, sort))
        if isinstance(base, FinType) or (isinstance(base, Sort) and base.name in ("Nat", "Int")):
            choices.append(integers)
        elif isinstance(base, Sort) and base.name in ("Real", "Complex"):
            choices.append(_NUMBERS)
        elif isinstance(base, FnType):
            # a family is a value of its own sort, whatever the point; no
            # condition of the case may read it
            choices.append((None,))
        else:
            return False
    names = [var.name for var, _ in variables]
    for count, values in enumerate(itertools.product(*choices)):
        if count >= _TRIES:
            return False
        context = {name: value for name, value in zip(names, values, strict=True)}
        try:
            if all(evaluate(test, context) is True for test in tests):
                return True
        except Exception:  # noqa: BLE001 - a condition that cannot be evaluated finds no point
            return False
    return False


# }}}


# {{{ the texts a Lean oracle keeps


@dataclass(frozen=True)
class Proved:
    """The text a claim's command proved as ``as_cited``, and where it came from."""

    fact: str
    name: str
    text: str
    mathlib: bool
    term: Any = field(compare=False)
    premises: tuple[str, ...] = ()
    source: str = field(default="", compare=False, repr=False)


class ProvedTexts:
    """The ``as_cited`` texts of the claims a Lean oracle proved, by fact id."""

    def __init__(self) -> None:
        self._texts: dict[str, Proved] = {}

    def record(self, proved: Proved) -> bool:
        """Keep the text a claim's command proved; whether it was kept."""
        if proved.source and not closed_with(proved.source, proved.name, proved.text):
            self.forget(proved.fact)
            return False
        old = self._texts.get(proved.fact)
        if old is not None and old.text != proved.text:
            self._forget_citers(proved.fact)
        self._texts[proved.fact] = proved
        return True

    def forget(self, fact: str) -> None:
        """Drop what was kept of a claim that is no longer proved."""
        self._texts.pop(fact, None)
        self._forget_citers(fact)

    def _forget_citers(self, fact: str) -> None:
        """Drop the texts that take ``fact``'s as a premise, and theirs, and so on."""
        stack = [fact]
        while stack:
            current = stack.pop()
            citers = [other for other, kept in self._texts.items() if current in kept.premises]
            for other in citers:
                del self._texts[other]
            stack.extend(citers)

    def stale(self, terms: Mapping[str, Any]) -> list[str]:
        """Forget each text kept for another term than ``terms`` gives its claim; their ids."""
        dropped = []
        for fact, term in terms.items():
            kept = self._texts.get(fact)
            if kept is None or kept.term is None or term is None:
                continue
            if not structurally_equal(kept.term, term):
                self.forget(fact)
                dropped.append(fact)
        return dropped

    def mismatch(self, restated: Sequence[tuple[str, str, str, Any]]) -> str:
        """Why a command's restated texts are not the kept ones; ``""`` when every one is."""
        for name, fact, text, term in restated:
            kept = self._texts.get(fact)
            if kept is None or kept.text == text:
                continue
            if term is not None and kept.term is not None and not structurally_equal(
                kept.term, term
            ):
                # a text kept for the theorem's old statement is no text of it
                continue
            return (
                f"the proof restates {name} as a text other than the one its command proved, "
                "so Lean is not asked: a hypothesis that is not what Lean proved of it could "
                "prove anything"
            )
        return ""

    def get(self, fact: str) -> Proved | None:
        """The text kept for the claim ``fact``, or ``None``."""
        return self._texts.get(fact)

    def __contains__(self, fact: object) -> bool:
        return fact in self._texts

    def __len__(self) -> int:
        return len(self._texts)


@dataclass(frozen=True)
class Restatement:
    """How a part's citations are restated (:func:`restatements`)."""

    texts: dict[int, str] = field(default_factory=dict)
    notes: tuple[dict[str, Any], ...] = ()
    refused: str = ""


def restatements(part: Any, proved: ProvedTexts) -> Restatement:
    """The texts ``part`` restates its citations as, or why it is refused."""
    citations = tuple(getattr(part, "citations", ()) or ())
    if not citations:
        return Restatement()
    term = getattr(part, "term", None)
    guards = list(conjuncts(term.guard)) if isinstance(term, Forall) else []
    texts: dict[int, str] = {}
    notes: list[dict[str, Any]] = []
    for citation in sorted(citations, key=lambda citation: citation.hypothesis or 0):
        name = citation.name or citation.fact
        position = citation.hypothesis
        if position is None or not 0 <= position < len(guards):
            return Restatement(
                refused=f"the part cites {name} at hypothesis {position}, and has {len(guards)}"
            )
        found = proved.get(citation.fact)
        if found is None:
            notes.append(
                {
                    "theorem": name,
                    "fact": citation.fact,
                    "restated": "by the printer",
                    "why": f"no command of this check proved {name}'s statement",
                }
            )
            continue
        if not structurally_equal(guards[position], found.term):
            return Restatement(
                refused=(
                    f"the part restates {name} as something other than the statement "
                    f"Lean proved of it, so Lean is not asked: a hypothesis that is not "
                    f"what {found.name} proves could prove anything"
                )
            )
        texts[position] = found.text
        notes.append(
            {
                "theorem": name,
                "fact": citation.fact,
                "restated": f"as {found.name}.as_cited, which its command proved",
            }
        )
    return Restatement(texts=texts, notes=tuple(notes))


# }}}
