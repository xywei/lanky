"""Draw comparison, sys.monitoring watchdog, and top-level faithful_fact orchestration."""

from __future__ import annotations

import functools
import inspect
import math
import os
import sys
import time
import types
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy

from lanky._term_ops import override as _override
from lanky.deadline import TIMED_OUT
from lanky.faithful.draw import (
    _compile_reading,
    _described,
    _Draw,
    _draws,
    _Extent,
    _extent,
    _holds_term,
    _Reading,
    _value_at,
)
from lanky.faithful.runner import (
    _OPEN,
    _STATE,
    DECIDED_BY,
    DRAW_SECONDS,
    KIND,
    SEED,
    SLOW_DRAWS,
    STATEMENT,
    WALK_POINTS,
    _add,
    _bind,
    _compiled,
    _faithful_attr,
    _GivenUp,
    _is_truth,
    _kept,
    _kleene,
    _on_time,
    _Outcome,
    _ReadState,
    _reduction_names,
    _scope,
    _shown,
    _sum_fast,
    _TooSlow,
)
from lanky.faithful.snapshot import (
    _CACHED,
    Snapshot,
    _library_prefixes,
    _unchanging,
    _users_file,
)
from lanky.ledger import Fact, Status, fact_id
from lanky.prelude import LankyType
from lanky.terms import Exists, Forall, Term, Var, concrete_sorts, totalized
from lanky.terms import Sum as SumTerm
from lanky.testing import OpenStatement, statement_free_names

__all__ = [
    "faithful_fact",
    "rerun_condition",
]


# {{{ comparing


@dataclass(frozen=True)
class _Annotation:
    """One annotation of a claim: what it says, its source, and the term lanky read off it."""

    name: str
    role: str
    term: Any
    source: str
    code: Any = None
    given: Any = None
    #: Where the annotation is run again: ``0`` for the claim's own module,
    #: and ``k`` for the ``k``-th condition the claim holds under, whose
    #: annotations run in the condition's module (:mod:`lanky.conditions`).
    world: int = 0
    #: The condition the annotation is written in, for a reason to name.
    condition: str | None = None
    compiled: Callable[[dict[str, Any], _Reading], Any] | None = None

    @property
    def what(self) -> str:
        """The annotation as a reason names it."""
        if self.role == "goal":
            return "the goal"
        own = f" of {self.condition}" if self.condition else ""
        if self.role == "sort":
            return f"the sort of {self.name}{own}"
        return f"the hypothesis {self.name}{own}"


def _nan(value: Any) -> bool:
    """Whether ``value`` is a floating-point NaN, real or complex."""
    if isinstance(value, complex | numpy.complexfloating):
        return bool(numpy.isnan(value))
    if isinstance(value, float | numpy.floating):
        return math.isnan(value)
    return False


def _same(left: Any, right: Any) -> bool | None:
    """Whether two values the readings computed are the same; ``None`` where ``==`` cannot say."""
    if _nan(left) and _nan(right):
        return True
    try:
        answer = left == right
    except Exception:  # noqa: BLE001 - values == cannot compare are not compared
        return None
    if not _is_truth(answer):
        return None
    return bool(answer)


def _judge(python: _Outcome, term: _Outcome) -> str:
    """How the two readings of one annotation compare at one draw."""
    if python.error is not None and term.error is not None:
        if isinstance(python.error, _OPEN) and type(python.error) is type(term.error):
            # neither has a value here, for the one reason: a division by
            # zero, say, or a family applied outside its domain
            return "agreed"
        return "silent"
    if python.error is not None or term.error is not None:
        # one reading has a value and the other none: i.name raising at a
        # number, or Python stopping at 1 // 0 where the term's or is True
        return "differed"
    left, right = python.value, term.value
    if _holds_term(left) or _holds_term(right):
        return "uncomparable"
    if _is_truth(left) != _is_truth(right):
        # a truth value and a number: one reading is a proposition and the
        # other is not, which the tester and Lean read differently
        return "differed"
    if _is_truth(left):
        return "agreed" if bool(left) == bool(right) else "differed"
    same = _same(left, right)
    if same is None:
        return "uncomparable"
    return "agreed" if same else "differed"


#: The ids :mod:`sys.monitoring` names no tool for, one of which the check
#: takes while it runs a claim's draws (:func:`_watching`).
_TOOL_IDS = (3, 4)

#: Where lanky's own code lives, which is never the user's, whatever the
#: claim's source roots hold (:func:`_users_code`).
_LANKY = Path(__file__).resolve().parents[1]
_LANKY_PREFIX = str(_LANKY) + os.sep


@functools.lru_cache(maxsize=4096)
def _users_code(file: str, roots: tuple[Path, ...]) -> bool:
    """Whether code compiled from ``file`` is the user's, which a draw past its time stops."""
    if not roots or file.startswith("<"):
        return False
    if ".." not in file:
        if file.startswith(_LANKY_PREFIX) or file.startswith(_library_prefixes()):
            return False
    return not Path(file).resolve().is_relative_to(_LANKY) and _users_file(file, roots)


def _users_codes(roots: tuple[Path, ...], namespace: dict[str, Any] | None = None) -> list[Any]:
    """The code of the functions the user's modules hold now, their methods included."""
    if not roots:
        return []
    # a module of a subclass, a lazy one say, is no module of the user's,
    # and reading its attributes could load it
    modules = {
        name: module.__dict__
        for name, module in list(sys.modules.items())
        if type(module) is types.ModuleType
        and isinstance(module.__dict__.get("__file__"), str)
        and _users_code(module.__dict__["__file__"], roots)
    }
    if namespace is not None and isinstance(namespace.get("__name__"), str):
        modules.setdefault(namespace["__name__"], namespace)
    files: dict[str, bool] = {}
    found: list[Any] = []
    seen: set[int] = set()
    pending: list[Any] = [value for globals_ in modules.values() for value in globals_.values()]
    while pending:
        value = pending.pop()
        if id(value) in seen:
            continue
        seen.add(id(value))
        if isinstance(value, types.FunctionType):
            code = value.__code__
            if code.co_filename not in files:
                files[code.co_filename] = _users_code(code.co_filename, roots)
            if files[code.co_filename]:
                found.append(code)
            for cell in value.__closure__ or ():
                try:
                    pending.append(cell.cell_contents)
                except ValueError:  # an empty cell
                    continue
            pending.extend(value.__dict__.values())
        elif isinstance(value, type):
            name = getattr(value, "__module__", None)
            if isinstance(name, str) and name in modules:
                pending.extend(vars(value).values())
        elif isinstance(value, staticmethod | classmethod | types.MethodType):
            pending.append(value.__func__)
        elif isinstance(value, property):
            pending.extend((value.fget, value.fset, value.fdel))
        elif isinstance(value, functools.partial):
            pending.append(value.func)
        elif isinstance(value, _CACHED):
            pending.append(value.__wrapped__)
        elif not isinstance(value, types.ModuleType) and not _unchanging(value):
            # an object: its class's methods are what it runs
            pending.append(type(value))
    return found


def _nested_codes(code: Any) -> Iterator[Any]:
    """``code`` and the code compiled inside it, its lambdas and generators."""
    yield code
    for constant in code.co_consts:
        if isinstance(constant, types.CodeType):
            yield from _nested_codes(constant)


def _late(code: Any, offset: int, *rest: Any) -> None:
    """At a call or a turn of a loop in the user's code, give the draw up past its time."""
    state = _STATE.get()
    if state is not None and time.monotonic() > state.deadline:
        _on_time()


@contextmanager
def _watching(
    codes: Iterable[Any], roots: tuple[Path, ...] = (), namespace: dict[str, Any] | None = None
) -> Iterator[None]:
    """Stop the user's code at a draw that runs past its time, while the block runs (#101)."""
    monitoring = sys.monitoring
    tool = None
    for candidate in _TOOL_IDS:
        if monitoring.get_tool(candidate) is not None:
            continue
        try:
            monitoring.use_tool_id(candidate, "lanky faithful")
        except ValueError:  # pragma: no cover - taken since it was asked
            continue
        tool = candidate
        break
    if tool is None:
        yield
        return
    events = monitoring.events.PY_START | monitoring.events.JUMP
    watched: dict[int, Any] = {}
    try:
        monitoring.register_callback(tool, monitoring.events.PY_START, _late)
        monitoring.register_callback(tool, monitoring.events.JUMP, _late)
        try:
            users = _users_codes(roots, namespace)
        except Exception:  # noqa: BLE001 - what cannot be read is not watched
            users = []
        for each in (*codes, *users):
            for code in _nested_codes(each):
                # by id: hashing a code object reads all of it
                if id(code) in watched:
                    continue
                try:
                    monitoring.set_local_events(tool, code, events)
                except (TypeError, ValueError):  # pragma: no cover - code it cannot watch
                    continue
                watched[id(code)] = code
        yield
    finally:
        for code in watched.values():
            monitoring.set_local_events(tool, code, 0)
        monitoring.register_callback(tool, monitoring.events.PY_START, None)
        monitoring.register_callback(tool, monitoring.events.JUMP, None)
        monitoring.free_tool_id(tool)


def _compare(
    namespace: dict[str, Any],
    parameters: Sequence[str],
    annotations: Sequence[_Annotation],
    draw: _Draw,
    total: bool = False,
    deadline: float | None = None,
    worlds: Sequence[tuple[dict[str, Any], Sequence[str]]] = (),
) -> Iterator[tuple[_Annotation, str, _Outcome, _Outcome]]:
    """Each annotation, how its two readings compare at ``draw``, and the two outcomes."""
    scopes = []
    for globals_, names in ((namespace, parameters), *worlds):
        scope = _scope(globals_)
        for name in names:
            scope[name] = draw.context[name] if name in draw.context else Var(name)
        scope[".lanky.walrus"] = functools.partial(_bind, scope)
        scopes.append(scope)
    if deadline is None:
        deadline = time.monotonic() + _faithful_attr("DRAW_SECONDS", DRAW_SECONDS)
    for annotation in annotations:
        unsummed: list[list[tuple[str, Any]]] = []
        scope = scopes[annotation.world]
        scope[".lanky.sum"] = functools.partial(_add, unsummed)
        scope[".lanky.sum_fast"] = functools.partial(_sum_fast, unsummed)
        reading = _Reading(dict(draw.context), draw.samples)
        try:
            python, term = _both_readings(
                annotation, scope, reading, draw, unsummed, deadline, total
            )
        except _GivenUp as exc:
            yield annotation, exc.verdict, _Outcome(error=exc), _Outcome(error=exc)
            return
        if not total and not _same_points(unsummed, reading.unsummed):
            # a sum had no value on both sides, or on one, and its points differ
            python = replace(python, sums=_points_of(unsummed))
            term = replace(term, sums=_points_of(reading.unsummed))
            yield annotation, "differed", python, term
            continue
        if isinstance(python.error, MemoryError) or isinstance(term.error, MemoryError):
            exhausted = _Outcome(error=_TooSlow("the draw exceeded its memory budget"))
            yield annotation, "slow", exhausted, term
            return
        yield annotation, _judge(python, term), python, term


@contextmanager
def _reading(draw: _Draw, deadline: float, total: bool) -> Iterator[None]:
    """One reading at ``draw``: its walk's budget, the draw's time, and, with ``total``, Lean's."""
    state = _ReadState(WALK_POINTS if draw.counted else None, deadline)
    with _override(_STATE, state):
        if total:
            with totalized():
                yield
        else:
            yield


def _both_readings(
    annotation: _Annotation,
    scope: dict[str, Any],
    reading: _Reading,
    draw: _Draw,
    unsummed: list[list[tuple[str, Any]]],
    deadline: float,
    total: bool = False,
) -> tuple[_Outcome, _Outcome]:
    """Run the Python rerun and the term evaluator for ``annotation`` at ``draw``."""
    with _reading(draw, deadline, total), concrete_sorts(draw.samples):
        try:
            value = (
                eval(annotation.code, scope, None)
                if annotation.code is not None
                else annotation.given
            )
            if isinstance(value, LankyType | Term):
                built = _Reading(dict(draw.context), draw.samples)
                built.unsummed = unsummed
                value = _value_at(value, built)
            python = _Outcome(value)
        except Exception as exc:  # noqa: BLE001 - what the annotation raises is its answer
            python = _Outcome(error=exc)
        _kept()
    with _reading(draw, deadline, total):
        try:
            _on_time()
            if annotation.compiled is not None:
                answer = annotation.compiled(reading.context, reading)
            else:
                answer = _value_at(annotation.term, reading)
            quantified = isinstance(annotation.term, Forall | Exists | SumTerm)
            empty = quantified and not reading.visited_body
            term = _Outcome(answer, empty_domain=empty)
        except Exception as exc:  # noqa: BLE001 - what the term raises is its answer
            term = _Outcome(error=exc)
        _kept()
    return python, term


def _same_points(left: list[list[tuple[str, Any]]], right: list[list[tuple[str, Any]]]) -> bool:
    """Whether the sums that had no value came to the same at each point on both sides."""
    if len(left) != len(right):
        return False
    for ours, theirs in zip(left, right, strict=True):
        if len(ours) != len(theirs):
            return False
        for (tag, value), (other_tag, other) in zip(ours, theirs, strict=True):
            if tag != other_tag:
                return False
            if tag == "value" and not (_holds_term(value) or _same(value, other)):
                return False
    return True


def _points_of(unsummed: list[list[tuple[str, Any]]]) -> str:
    """What the sums with no value came to at their points, as a reason says it."""
    if not unsummed:
        return "no sum without a value"
    shown = [
        ", ".join(_shown(value) if tag == "value" else f"{tag} ({value})" for tag, value in sum_)
        for sum_ in unsummed
    ]
    return "; ".join(f"[{points}]" for points in shown)


@dataclass
class _Tally:
    """What the draws came to for each annotation, while none disagreed."""

    draws: int = 0
    agreed: dict[str, int] = field(default_factory=dict)
    #: Agreements that compared an actual value or visited a quantified body.
    covered: set[str] = field(default_factory=set)
    #: Annotations whose second reading still lacked a value on one or both sides.
    unfinished: set[str] = field(default_factory=set)
    #: What a draw's copy of the snapshot could not make again (:meth:`Snapshot.fresh_copy`).
    shared: dict[str, None] = field(default_factory=dict)
    unanswered: dict[str, str] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)
    skipped: list[str] = field(default_factory=list)
    #: Why each draw given up as ``slow`` was.
    slow: list[str] = field(default_factory=list)
    #: The draw at which the check made no more, past :data:`SLOW_DRAWS`
    #: draws too slow (#113), or ``None``.
    stopped: str | None = None

    def give_up(self, verdict: str, why: str) -> None:
        """Count a draw given up, ``unwalked`` or ``slow``, and say why."""
        self.counts[verdict] = self.counts.get(verdict, 0) + 1
        self.skipped.append(why)
        if verdict == "slow":
            self.slow.append(why)

    def record(
        self, annotation: _Annotation, verdict: str, python: _Outcome, term: _Outcome
    ) -> None:
        """Count one comparison that did not disagree."""
        if verdict == "agreed":
            self.agreed[annotation.name] = self.agreed.get(annotation.name, 0) + 1
            if not term.empty_domain:
                self.covered.add(annotation.name)
            return
        if verdict == "unfinished":
            self.unfinished.add(annotation.name)
        self.counts[verdict] = self.counts.get(verdict, 0) + 1
        if annotation.name not in self.unanswered:
            if verdict == "uncomparable":
                why = (
                    f"as Python it computes {_shown(python.value)} and its term "
                    f"{_shown(term.value)}, which == cannot compare"
                )
            else:
                why = f"as Python it {python.text()}, and its term {term.text()}"
            self.unanswered[annotation.name] = why


# }}}


def _cut_short(slow: Iterable[str]) -> dict[str, list[str]]:
    """The mark of a reading that a clock cut short, from what was said of its slow draws.

    A power with too many bits or a draw out of memory is slow too, and no clock.
    """
    if any("seconds" in said or TIMED_OUT in said for said in slow):
        return {"timed_out": [f"{DECIDED_BY}: its reading took too long at a draw"]}
    return {}


def _annotations(theorem: Any) -> list[_Annotation] | str:
    """The claim's annotations, in the order lanky read them; or why they cannot be run again."""
    terms: dict[str, tuple[str, Any]] = {name: ("sort", sort) for name, sort in theorem.variables}
    terms.update((name, ("hypothesis", prop)) for name, prop in theorem.hypotheses)
    terms["return"] = ("goal", theorem.goal)
    out: list[_Annotation] = []
    seen: set[str] = set()
    sources: list[tuple[int, Any, Any, str | None, dict[str, str]]] = []
    for index, assumed in enumerate(_held_under(theorem), start=1):
        keys = dict(getattr(assumed, "annotation_keys", None) or {})
        if not keys:
            keys = {name: name for name in inspect.signature(assumed.fn).parameters}
        fn = getattr(assumed, "source_fn", None) or assumed.fn
        sources.append((index, fn, assumed.snapshot.namespace, assumed.__name__, keys))
    own = {name: name for name in inspect.get_annotations(theorem.fn, eval_str=False)}
    sources.append((0, theorem.fn, theorem.namespace, None, own))
    for world, fn, namespace, owner, keys in sources:
        raw = inspect.get_annotations(fn, eval_str=False)
        parameters = [*inspect.signature(fn).parameters, *getattr(theorem, "bound", ())]
        names = _reduction_names(namespace, parameters)
        for name, key in keys.items():
            if key not in raw or name not in terms or name in seen:
                continue
            if name != "return":
                seen.add(name)
            refused = _annotation(name, raw[key], terms[name], names, world, owner)
            if isinstance(refused, str):
                return refused
            out.append(refused)
    return out


def _held_under(theorem: Any) -> tuple[Any, ...]:
    """What a claim holds under (:attr:`lanky.theory.Claim.held_under`); nothing for another."""
    return tuple(getattr(theorem, "held_under", ()) or ())


def _read_names(theorem: Any) -> list[str]:
    """The names a claim's own annotations read at drawn values: its parameters, and more."""
    names = getattr(theorem, "read_names", None)
    if names:
        return list(names)
    return [*inspect.signature(theorem.fn).parameters, *getattr(theorem, "bound", ())]


def _annotation(
    name: str,
    annotation: Any,
    reading: tuple[str, Any],
    names: dict[str, str],
    world: int,
    owner: str | None,
) -> _Annotation | str:
    """One annotation as the rerun runs it; or why it cannot be run again."""
    role, term = reading
    compiled = _compile_reading(term) if isinstance(term, Term) else None
    if isinstance(annotation, str):
        code = _compiled(annotation, names)
        return _Annotation(
            name, role, term, annotation.strip(), code=code, world=world, condition=owner,
            compiled=compiled,
        )
    if _holds_term(annotation):
        what = "the goal" if role == "goal" else f"the annotation of {name}"
        return (
            f"{what} was evaluated by Python when the function was defined, "
            "without `from __future__ import annotations`, and it holds a term, "
            "so there is no source to run again at a point"
        )
    return _Annotation(
        name, role, term, repr(annotation), given=annotation, world=world, condition=owner,
        compiled=compiled,
    )


def faithful_fact(theorem: Any) -> Fact:
    """The ``faithful`` fact of one claim, established by running its annotations again."""
    identifier = fact_id(KIND, theorem.qualname, module=theorem.module, line=theorem.line)

    def fact(status: Status, **provenance: Any) -> Fact:
        return Fact(
            id=identifier,
            kind=KIND,
            statement=STATEMENT,
            term=None,
            status=status,
            decided_by=None if status is Status.ASSUMED else DECIDED_BY,
            provenance={"path": theorem.path, "line": theorem.line, **provenance},
            where=theorem.where,
            owner=theorem.qualname,
        )

    def declined(why: str, **counts: Any) -> Fact:
        return fact(Status.ASSUMED, declined=f"{DECIDED_BY}: {why}", **counts)

    tally = _Tally()
    try:
        hypotheses = [prop for _, prop in theorem.hypotheses]
        free = statement_free_names(theorem.variables, hypotheses, theorem.goal)
        if free:
            names = OpenStatement(free).names
            listing = names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"
            return declined(
                f"the statement mentions {listing}, which no parameter or binder of it "
                "binds, so no draw gives it a value and its annotations cannot be run "
                "again at one"
            )
        annotations = _annotations(theorem)
        if isinstance(annotations, str):
            return declined(annotations)
        parameters = _read_names(theorem)
        snapshot = theorem.snapshot
        conditions = _held_under(theorem)
        lookups = [*snapshot.lookups, *(p for c in conditions for p in c.snapshot.lookups)]
        if lookups:
            return declined(
                f"dynamic module lookup through {', '.join(lookups)} can read live module state"
            )
        codes = [annotation.code for annotation in annotations if annotation.code is not None]
        extent = _extent(theorem, codes, snapshot.namespace)
        watched = [*snapshot.watched]
        for condition in conditions:
            watched.extend(condition.snapshot.watched)
        from lanky._faithful_worker import isolated

        watch_roots = () if (snapshot.immutable and not conditions) else snapshot.roots
        if watch_roots:
            _library_prefixes()

        def compare(begin: Callable[[str], None], skipped: dict[str, str]) -> Any:
            with _watching((*codes, *watched), watch_roots, snapshot.namespace):
                result = _run(
                    fact, tally, snapshot, parameters, annotations, theorem, extent,
                    begin=begin, skipped=skipped,
                )
            return vars(tally), result.provenance if result is not None else None

        counts, witness = isolated(compare, _faithful_attr("DRAW_SECONDS", DRAW_SECONDS))
        tally = _Tally(**counts)
        if witness is not None:
            return fact(Status.REFUTED, **witness)
    except Exception as exc:  # noqa: BLE001 - a fact, never a crash of the check
        marks = _cut_short([str(exc)])
        return declined(
            f"the annotations could not be run again: {type(exc).__name__}: {exc}", **marks
        )
    marks = _cut_short(tally.slow)
    if tally.stopped is not None:
        return declined(_too_slow(tally), **tally.counts, **marks)
    if not tally.draws:
        why = f" ({tally.skipped[0]})" if tally.skipped else ""
        return declined(
            f"no draw could be made{why}, so the annotations were run again at no point",
            **marks,
        )
    for annotation in annotations:
        if annotation.name in tally.unfinished and annotation.name not in tally.covered:
            return declined(
                f"{annotation.what} had no draw comparing a value at a point, even read as Lean "
                f"reads it ({tally.unanswered[annotation.name]})",
                **marks,
            )
        if not tally.agreed.get(annotation.name):
            return declined(
                f"{annotation.what} had no answer on both sides at any of {tally.draws} "
                f"draws, so its reading was not compared "
                f"({tally.unanswered.get(annotation.name, 'no draw compared it')})",
                **marks,
            )
    shared = [*snapshot.shared]
    for condition in conditions:
        shared.extend(condition.snapshot.shared)
    if shared or tally.shared:
        return declined(_not_copied((*shared, *tally.shared)), **tally.counts)
    return fact(
        Status.TESTED,
        draws=tally.draws,
        compared=sum(tally.agreed.values()),
        seed=SEED,
        **tally.counts,
    )


def _run(
    fact: Callable[..., Fact],
    tally: _Tally,
    snapshot: Snapshot,
    parameters: Sequence[str],
    annotations: Sequence[_Annotation],
    theorem: Any,
    extent: _Extent,
    *,
    begin: Callable[[str], None] | None = None,
    skipped: dict[str, str] | None = None,
) -> Fact | None:
    """Compare the readings at every draw, counting in ``tally``; the refutation, if one
    disagrees.
    """
    hypotheses = [prop for _, prop in theorem.hypotheses]
    draws_fn = _faithful_attr("_draws", _draws)
    compare_fn = _faithful_attr("_compare", _compare)
    slow_draws = _faithful_attr("SLOW_DRAWS", SLOW_DRAWS)
    for draw in draws_fn(theorem.variables, hypotheses, extent):
        if isinstance(draw, str):
            tally.skipped.append(draw)
            continue
        if tally.counts.get("slow", 0) > slow_draws:
            tally.stopped = draw.label
            return None
        if skipped and draw.label in skipped:
            tally.give_up("slow", f"{draw.label}: {skipped[draw.label]}")
            continue
        if begin is not None:
            begin(draw.label)
        tally.draws += 1
        # both readings of the draw, and its second reading, share its time
        deadline = time.monotonic() + _faithful_attr("DRAW_SECONDS", DRAW_SECONDS)
        stopped: dict[str, tuple[_Outcome, _Outcome]] = {}
        # every other comparison of the draw, counted only once the draw is
        # one: an annotation that agreed before a later one was given up must
        # not count that agreement, since the draw is not a draw
        done: list[tuple[_Annotation, str, _Outcome, _Outcome]] = []
        given_up = False
        namespace, shared = snapshot.fresh_copy()
        tally.shared.update(dict.fromkeys(shared))
        for annotation, verdict, python, term in compare_fn(
            namespace,
            parameters,
            annotations,
            draw,
            deadline=deadline,
            **_condition_worlds(theorem, tally),
        ):
            if verdict == "differed":
                return _refuted(fact, annotation, draw, python, term)
            if verdict in ("unwalked", "slow"):
                # given up, so the draw is not one
                tally.draws -= 1
                tally.give_up(verdict, f"{draw.label}: {python.error}")
                given_up = True
                continue
            if python.error is not None and term.error is not None:
                stopped[annotation.name] = (python, term)
                continue
            done.append((annotation, verdict, python, term))
        if given_up:
            continue
        if not stopped:
            for comparison in done:
                tally.record(*comparison)
            continue
        namespace, shared = snapshot.fresh_copy()
        tally.shared.update(dict.fromkeys(shared))
        for annotation, verdict, python, term in compare_fn(
            namespace,
            parameters,
            annotations,
            draw,
            total=True,
            deadline=deadline,
            **_condition_worlds(theorem, tally),
        ):
            if verdict in ("unwalked", "slow"):
                # what follows where Python stopped was not compared
                tally.draws -= 1
                tally.give_up(verdict, f"{draw.label}, read as Lean reads it: {python.error}")
                break
            if annotation.name not in stopped:
                continue
            if python.error is not None or term.error is not None:
                # The helper stopped again; neither the first reading nor
                # agreement on an empty Fin domain compares what follows it.
                done.append((annotation, "unfinished", python, term))
            elif verdict == "differed":
                return _refuted(
                    fact, annotation, draw, python, term, stopped=stopped[annotation.name]
                )
            else:
                done.append((annotation, verdict, python, term))
        else:
            for comparison in done:
                tally.record(*comparison)
    return None


def _condition_worlds(theorem: Any, tally: _Tally) -> dict[str, Any]:
    """``worlds=`` for :func:`_compare`: the conditions' modules, copied for a draw."""
    worlds = []
    for assumed in _held_under(theorem):
        namespace, shared = assumed.snapshot.fresh_copy()
        tally.shared.update(dict.fromkeys(shared))
        parameters = getattr(assumed, "world_parameters", None)
        if parameters is None:
            parameters = inspect.signature(assumed.fn).parameters
        worlds.append((namespace, list(parameters)))
    return {"worlds": worlds} if worlds else {}


def rerun_condition(condition: Any, values: dict[str, Any]) -> bool:
    """A condition called at concrete values inside a rerun: its annotations run again as Python."""
    namespace = condition.snapshot.fresh()
    parameters = list(inspect.signature(condition.fn).parameters)
    scope = _scope(namespace)
    for name in parameters:
        scope[name] = values[name] if name in values else Var(name)
    scope[".lanky.walrus"] = functools.partial(_bind, scope)
    scope[".lanky.sum"] = functools.partial(_add, [])
    scope[".lanky.sum_fast"] = functools.partial(_sum_fast, [])
    raw = inspect.get_annotations(condition.fn, eval_str=False)
    names = _reduction_names(condition.snapshot.namespace, parameters)
    operands: list[Callable[[], Any]] = []
    for name, _prop in condition.hypotheses:
        annotation = raw.get(name)
        if isinstance(annotation, str):
            code = _compiled(annotation, names)
            operands.append(functools.partial(eval, code, scope, None))
        else:
            operands.append(lambda annotation=annotation: annotation)
    return _kleene(False, operands)


def _too_slow(tally: _Tally) -> str:
    """Why a reading is not tested whose draws the check stopped, too many of them too slow."""
    listing = "; ".join(tally.slow[:3])
    if len(tally.slow) > 3:
        listing += f"; and {len(tally.slow) - 3} more"
    return (
        f"{len(tally.slow)} draws were given up as too slow ({listing}), more than the "
        f"{_faithful_attr('SLOW_DRAWS', SLOW_DRAWS)} a claim may give up so, "
        "so the check made no draw from "
        f"{tally.stopped} on, and the reading was not compared there"
    )


def _not_copied(shared: Sequence[str]) -> str:
    """Why a reading that agreed at every draw is not tested: what it reaches was not copied."""
    listing = "; ".join(shared[:3])
    if len(shared) > 3:
        listing += f"; and {len(shared) - 3} more"
    return (
        "the annotations reach what the check could not copy as it was when the claim "
        f"was read: {listing}. The rerun reads it as it is now, which may have changed "
        "since, so agreeing at every draw does not test the reading"
    )


#: What the second reading of a draw reads as Lean has it (see :func:`lanky.terms.totalized`).
_TOTALIZED = (
    "x / 0 and x // 0 are 0, x % 0 is x, 0 ** -k is 0, a logarithm and a square root "
    "outside their Python domain are Mathlib's, and a family outside its domain is 0"
)


def _refuted(
    fact: Any,
    annotation: _Annotation,
    draw: _Draw,
    python: _Outcome,
    term: _Outcome,
    stopped: tuple[_Outcome, _Outcome] | None = None,
) -> Fact:
    """The refutation at ``draw``, where ``annotation`` and its term disagree."""
    counterexample = {name: _described(value) for name, value in draw.context.items()}
    sampled = draw.samples.described()
    iterated = f" with each sort iterating its sample {sampled}" if sampled else ""
    term_text = _shown(annotation.term)
    found = f"{python.text()}, and its term, {term_text}, {term.text()}"
    differs = "the term says"
    extra: dict[str, Any] = {}
    if stopped is not None:
        first, second = stopped
        found = (
            f"{first.text()}, and its term, {term_text}, {second.text()}; read as Lean "
            f"reads what has no value in Python ({_TOTALIZED}), it {python.text()} "
            f"and its term {term.text()}"
        )
        differs = "what follows where Python stopped says"
        extra = {"totalized": True, "stopped": first.text()}
    return fact(
        Status.REFUTED,
        counterexample=counterexample,
        witness=f"{annotation.what}, {annotation.source}",
        python_answer=python.text(),
        term_answer=term.text(),
        draw=draw.label,
        **extra,
        reason=(
            f"{annotation.what}, run again as Python at these values{iterated}, "
            f"{found}: {differs} something else than what was written, so no "
            "oracle that decides or proves is asked about the claim"
        ),
    )
