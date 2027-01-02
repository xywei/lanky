"""``@claim``: a typed Python function is a statement."""

from __future__ import annotations

import ast
import functools
import inspect
import os
import sys
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from lanky.conditions import (
    Assuming,
    Condition,
    ConditionNotMet,
    Conditions,
    _call_arguments,
    _holds_term,
    assume_under,
    assuming_in_force,
)
from lanky.ledger import Fact, Status, fact_id
from lanky.plugins import registry

if TYPE_CHECKING:
    from lanky.testing import TestReport
from lanky._theory_helpers import (  # noqa: F401
    _SORT_HINTS,
    _as_family,
    _as_table,
    _bound_values,
    _builtin_in,
    _condition_parts,
    _entries,
    _Function,
    _global_loads,
    _iterable,
    _module_of,
    _refuse_a_bound_parameter,
    _refuse_a_builtin_annotation,
    _refuse_a_name_bound_elsewhere,
    _refuse_inside_a_proof,
    _Shape,
    _short,
    _takes,
    _under_entries,
    _where,
    fact_ids,
)

__all__ = [
    "CitedClaim",
    "Claim",
    "ClaimTheory",
    "claim",
    "fact_ids",
]
























class Claim(Assuming):
    """A statement read off a typed Python function: its variables, its conditions, its goal."""

    #: What the statement is called in messages, and the first word of its id.
    noun = "claim"

    #: The kind of its fact.
    kind = "claim"

    #: What a refusal of ``with`` calls its parts.
    what = "variables and conditions"

    def __init__(self, fn: Any, *, uses: Any = (), under: Any = ()) -> None:
        self.fn = fn
        functools.update_wrapper(self, fn)
        from lanky.opaque_parameters import cited

        entries = _entries(uses)
        given = fact_ids(entries)
        self.opaque_premises = cited(entries)
        from lanky.conditions import in_force
        from lanky.faithful import capture
        from lanky.terms import Term, evaluate_annotations

        outer = in_force()
        extra = _under_entries(under)
        self.under = assume_under(outer, extra) if extra else outer
        explicit_under = frozenset(id(item) for item in extra)
        bound = _bound_values(self.under)
        parts = [name for entry in self.under for name in entry.parts]
        self.bound = tuple(dict.fromkeys((*bound, *parts)))
        rests = [fact for entry in self.under for fact in entry.condition.rests_on]
        self.uses = tuple(dict.fromkeys((*given, *rests)))
        try:
            _refuse_a_bound_parameter(fn, self.under, explicit_under=explicit_under)
            #: Each hypothesis written as a call of a condition, ``ok: cfl(c, dt, h)``,
            #: by its name: the text as written, which the statement prints.
            self.written: dict[str, str] = {}
            brought = _brought_sorts(fn, self.bound, self.written)
            #: The variables a condition used as a hypothesis brings, with its sorts.
            self.brought = tuple(brought)
            _refuse_a_name_bound_elsewhere(fn, {**bound, **dict(brought)})
            # taken before the annotations are read, which may run a helper that
            # changes what it reads
            self.snapshot = capture(fn, bound=(*self.bound, *(name for name, _ in brought)))
            self.namespace = self.snapshot.namespace
            if extra:
                with assuming_in_force(self.under):
                    annotations = evaluate_annotations(fn, bound or None)
            else:
                annotations = evaluate_annotations(fn, bound or None)
        except (NameError, TypeError) as exc:
            from lanky.mistakes import annotation_read_too_early
            from lanky.terms import ReadTooEarly

            if not isinstance(exc, ReadTooEarly):
                said = annotation_read_too_early(exc, fn)
                if said is not None:
                    raise ReadTooEarly(said) from None
            raise
        self.goal = annotations.pop("return", None)
        if self.goal is None:
            code = fn.__code__
            raise TypeError(
                f"{getattr(fn, '__qualname__', fn.__name__)} at "
                f"{os.path.basename(code.co_filename)}:{code.co_firstlineno}: "
                f"a {self.noun} needs a goal; write the proposition it claims as the "
                "return annotation, as in `-> n + 0 == n`. A named set of assumptions "
                "with no goal is a @condition"
            )
        variables, hypotheses = _condition_parts(self.under)
        variables += [(name, sort) for name, sort in brought if name not in dict(variables)]
        _refuse_a_builtin_annotation(fn, "return", self.goal)
        for name, annotation in annotations.items():
            _refuse_a_builtin_annotation(fn, name, annotation)
            # A concrete bool is a proposition Python already answered, as in
            # ``h: 1 == 2``, so it is a hypothesis and not a sort: nothing in
            # the prelude is a bool value, and reading it as one used to send
            # the sampler looking for an inhabitant of ``False``.
            if isinstance(annotation, Term | bool):
                hypotheses.append((name, annotation))
            else:
                variables.append((name, annotation))
        self.variables = tuple(variables)
        self.hypotheses = tuple(hypotheses)
        code = fn.__code__
        self.path = code.co_filename
        self.line = code.co_firstlineno
        self.where = f"{os.path.basename(code.co_filename)}:{code.co_firstlineno}"
        self.qualname = getattr(fn, "__qualname__", fn.__name__)
        self.module = _module_of(fn)
        self._faithful: Fact | None = None
        self._conditions = Conditions(self)

    # {{{ the statement

    def _shown(self, name: str, prop: Any) -> str:
        """A hypothesis as the statement prints it: as written for a condition's call."""
        if name in self.written:
            return self.written[name]
        from lanky.terms import render

        return render(prop)

    @property
    def statement(self) -> str:
        """The statement as a sequent: variables, hypotheses, then the goal."""
        from lanky.terms import render

        variables = ", ".join(f"{name} : {sort}" for name, sort in self.own_variables)
        hypotheses = ", ".join(self._shown(name, prop) for name, prop in self.own_hypotheses)
        parts = [variables] if variables else []
        if hypotheses:
            parts.append(hypotheses)
        head = " | ".join(parts)
        goal = render(self.goal)
        said = f"{head} |- {goal}" if head else goal
        return f"under {self.under_label}: {said}" if self.under else said

    @property
    def sequent(self) -> dict[str, Any]:
        """The parts of :attr:`statement`, as text: variables, named hypotheses, goal."""
        from lanky.terms import render

        sequent: dict[str, Any] = {
            "variables": ", ".join(f"{name} : {sort}" for name, sort in self.variables),
            "hypotheses": [[name, self._shown(name, prop)] for name, prop in self.hypotheses],
            "goal": render(self.goal),
        }
        if self.under:
            sequent["under"] = self.under_label
            sequent["own"] = {
                "variables": ", ".join(f"{name} : {sort}" for name, sort in self.own_variables),
                "hypotheses": [
                    [name, self._shown(name, prop)] for name, prop in self.own_hypotheses
                ],
            }
        return sequent

    @property
    def own_variables(self) -> tuple[tuple[str, Any], ...]:
        """The variables the claim declares itself, without those of what it holds under."""
        return tuple((name, sort) for name, sort in self.variables if name not in self.bound)

    @property
    def own_hypotheses(self) -> tuple[tuple[str, Any], ...]:
        """The hypotheses the claim declares itself, without those of what it holds under."""
        return tuple((name, prop) for name, prop in self.hypotheses if name not in self.bound)

    @property
    def conditions(self) -> Conditions:
        """The claim's own conditions, the half before its goal."""
        return self._conditions

    @property
    def held_under(self) -> tuple[Any, ...]:
        """What the claim holds under, outermost first: conditions, claims' conditions, claims."""
        return tuple(entry.condition for entry in self.under)

    # {{{ the tree: name.conclusion (name.conditions is above)

    @property
    def conclusion(self) -> Any:
        """The half of the claim it concludes: ``.domain``, and ``[p]`` at a point of it."""
        from lanky.surface import Conclusion

        sibling = self._as_sibling(sys._getframe(1))
        if sibling is not None:
            return sibling.conclusion
        return Conclusion(self)

    def _as_sibling(self, frame: Any) -> Any:
        """This claim, cited for the block's values in the proof of a claim under its conditions."""
        if not self.under or self.own_variables:
            return None
        from lanky.proofs.trace import active

        runner = active()
        proving = getattr(runner, "theorem", None) if runner is not None else None
        if proving is None or proving is self:
            return None
        theirs = [entry.condition for entry in getattr(proving, "under", ())]
        if not all(any(entry.condition is other for other in theirs) for entry in self.under):
            return None
        values = self._block_inputs(runner, (), {}, frame)
        return runner.cite_theorem(self, values, {}, frame)

    @property
    def domain(self) -> Any:
        """Refused: a claim has no domain of its own; its conclusion has (the tree's spelling)."""
        raise self._not_on_the_tree(".domain", "conclusion.domain")

    @property
    def dom(self) -> Any:
        """Refused: ``.dom`` is spelled ``.conclusion.domain``."""
        raise self._not_on_the_tree(".dom", "conclusion.domain")

    def __getitem__(self, point: Any) -> Any:
        """Refused: a claim has no points of its own; its conclusion has (the tree's spelling)."""
        from lanky.surface import _shown

        values = point if isinstance(point, tuple) else (point,)
        shown = ", ".join(_shown(value) for value in values)
        raise self._not_on_the_tree(f"[{shown}]", f"conclusion[{shown}]")

    #: A claim is not iterated: ``__getitem__`` only refuses, and Python's
    #: fallback from ``iter`` to it would make every claim look iterable.
    __iter__ = None

    def _not_on_the_tree(self, written: str, spelled: str) -> Exception:
        """The refusal of ``name.domain`` or ``name[p]``, with the part of the tree meant."""
        from lanky.surface import FormError

        name = self.qualname
        return FormError(
            f"{name}{written}: a claim has no {'points' if written.startswith('[') else 'domain'} "
            f"of its own; its conclusion has, addressed through the claim's tree as "
            f"{name}.{spelled}",
            f"{name}.{spelled}",
        )

    # }}}

    @property
    def under_label(self) -> str:
        """``away_from_zero (nonzero)``: what it holds under, as its statement says; or ``""``."""
        from lanky.conditions import under_label

        return under_label(self.under)

    @property
    def cited_under(self) -> str:
        """``under away_from_zero``: what a row citing the claim says of its conditions; or
        ``""``.
        """
        if not self.under:
            return ""
        return "under " + ", ".join(entry.condition.__name__ for entry in self.under)

    @property
    def hypothesis_names(self) -> tuple[str, ...]:
        """A name for each conjunct of the term's guard: the parameter's, as Python has it."""
        from lanky.terms import conjuncts

        taken = {name for name, _ in self.variables} | {name for name, _ in self.hypotheses}
        names: list[str] = []
        for name, prop in self.hypotheses:
            parts = conjuncts(prop)
            if len(parts) == 1:
                names.append(name)
                continue
            for index in range(1, len(parts) + 1):
                part = f"{name}_{index}"
                while part in taken:
                    part += "_"
                taken.add(part)
                names.append(part)
        return tuple(names)

    @property
    def term(self) -> Any:
        """The statement as one closed term: the goal under its binders and guard."""
        from lanky.terms import Forall, LogicalAnd, Term, Var

        binders = tuple((Var(name), sort) for name, sort in self.variables)
        guard: Any = None
        props = [prop for _, prop in self.hypotheses]
        if len(props) == 1:
            guard = props[0]
        elif props:
            guard = LogicalAnd(tuple(props))
        if not binders and guard is None and not isinstance(self.goal, Term):
            return self.goal
        return Forall(binders, self.goal, guard)

    # }}}

    # {{{ as what a with statement assumes

    @property
    def names(self) -> tuple[str, ...]:
        """The claim's parameters, in its signature's order: what ``with name as (...)`` binds."""
        return tuple(inspect.signature(self.fn).parameters)

    @property
    def assumed_variables(self) -> tuple[tuple[str, Any], ...]:
        """What ``with line_taylor as (...)`` puts in each claim's statement: its variables."""
        return self.own_variables

    @property
    def assumed_hypotheses(self) -> tuple[tuple[str, Any], ...]:
        """Its conditions, and its goal, under its own name."""
        return (*self.own_hypotheses, (self.__name__, self.goal))

    @property
    def required(self) -> tuple[Any, ...]:
        """What the claim holds under itself, which has to be in force to assume it."""
        return self.held_under

    @property
    def rests_on(self) -> tuple[str, ...]:
        """A claim built on this one, by ``with``, rests on it: ``under line_taylor``."""
        return (self.fact_id,)

    @property
    def source_fn(self) -> Any:
        """The function its annotations are read from."""
        return self.fn

    @property
    def annotation_keys(self) -> dict[str, str]:
        """Each part's annotation: a parameter's own, and the goal's for the claim's name."""
        return {**{name: name for name in self.names}, self.__name__: "return"}

    @property
    def world_parameters(self) -> tuple[str, ...]:
        """Its parameters and what its own ``with`` blocks bound, drawn where it is read again."""
        return (*self.names, *self.bound)

    @property
    def label(self) -> str:
        """``line_taylor``: a claim built on it reads ``under line_taylor``."""
        return self.__name__

    @property
    def signature(self) -> str:
        """``line_taylor(a: Fn[Nat, Complex], first_term: ..., ode: ...)``, as written."""
        from lanky.conditions import signature_text

        return signature_text(self.fn, self.names, self.__name__)

    # }}}

    # {{{ asked at values

    def __call__(self, *values: Any, **concrete: Any) -> Any:
        """The claim for given inputs: natively whether it holds; in an annotation, the
        statement.
        """
        from lanky.proofs.trace import active

        runner = active()
        if runner is not None:
            frame = sys._getframe(1)
            values = self._block_inputs(runner, values, concrete, frame)
            return runner.cite_theorem(self, values, concrete, frame)
        inputs = _call_arguments(
            self.__name__,
            self.variables,
            self.hypotheses,
            values,
            concrete,
            self._filled_by_block(),
        )
        if any(_holds_term(value) for value in inputs.values()):
            return self._statement_at(inputs)
        return self._answer_at(inputs)

    def _filled_by_block(self) -> dict[str, Any]:
        """The values a ``with`` block running here gives the claim's conditions; ``{}`` else."""
        if not self.under:
            return {}
        from lanky.conditions import in_force

        here = in_force()
        filled: dict[str, Any] = {}
        for entry in self.under:
            running = next((other for other in here if other.condition is entry.condition), None)
            if running is None:
                return {}
            for name, value in running.values:
                if name in dict(entry.condition.assumed_variables):
                    filled.setdefault(name, value)
        return filled

    def _block_inputs(
        self, runner: Any, values: tuple, named: Mapping[str, Any], frame: Any
    ) -> tuple:
        """A sibling's inputs in a proof under the same conditions: the block's, then the call's."""
        proving = getattr(runner, "theorem", None)
        if proving is None or proving is self or not self.under:
            return values
        theirs = [entry.condition for entry in getattr(proving, "under", ())]
        if not all(any(entry.condition is other for other in theirs) for entry in self.under):
            return values
        block = [name for name, _ in self.variables if name in self.bound]
        own = ", ".join(name for name, _ in self.own_variables) or "none"
        where = ", ".join(entry.condition.__name__ for entry in self.under)
        from lanky.terms import Var

        fills = tuple(frame.f_globals.get(name, Var(name)) for name in block)
        given_block = [name for name in named if name in block]
        repeated = len(values) >= len(fills) > 0 and all(
            value is fill for value, fill in zip(values, fills, strict=False)
        )
        if given_block or repeated:
            raise TypeError(
                f"inside with {where}, {self.__name__} takes its own inputs, {own}; "
                f"{', '.join(block)} are the block's, and come from it: give "
                f"{self.__name__} its own inputs only"
            )
        return (*fills, *values)

    def _answer_at(self, inputs: Mapping[str, Any]) -> bool:
        """Whether the goal holds at concrete ``inputs``, its conditions holding there."""
        from lanky.terms import evaluate, rerunning, truth_value

        sorts = dict(self.variables)
        context = {
            name: _as_family(value, sorts.get(name), name) for name, value in inputs.items()
        }
        if rerunning():
            # the statement as a proposition, read where the faithfulness check
            # runs an annotation that calls the claim
            for _name, prop in self.hypotheses:
                if not truth_value(evaluate(prop, context), prop):
                    return True
            return truth_value(evaluate(self.goal, context), self.goal)
        for name, prop in self.hypotheses:
            if not truth_value(evaluate(prop, context), prop):
                raise ConditionNotMet(self._not_met(name, prop), self.__name__, name)
        return truth_value(evaluate(self.goal, context), self.goal)

    def _not_met(self, name: str, prop: Any) -> str:
        """Why the claim does not apply at the values it was asked at."""
        of = next(
            (
                f" of {entry.condition.__name__}"
                for entry in self.under
                if name in dict(entry.condition.assumed_hypotheses)
            ),
            "",
        )
        return (
            f"{self.__name__} does not apply at these values: its condition {name}{of}, "
            f"{self._shown(name, prop)}, fails there"
        )

    def _statement_at(self, inputs: Mapping[str, Any]) -> Any:
        """The statement at symbolic inputs: its goal, under its conditions where it has any."""
        from lanky.induction import substitute
        from lanky.terms import Forall, LogicalAnd, Term

        def put(prop: Any) -> Any:
            return substitute(prop, inputs) if isinstance(prop, Term) else prop

        goal = put(self.goal)
        props = [put(prop) for _, prop in self.hypotheses]
        if not props:
            return goal
        guard = props[0] if len(props) == 1 else LogicalAnd(tuple(props))
        return Forall((), goal, guard)

    def run_proof(self, **values: Any) -> None:
        """Run the written proof as plain Python at ``values``, as a REPL or pdb would."""
        from lanky.proofs.native import run_by_hand

        run_by_hand(self, **values)

    # }}}

    # {{{ property testing

    def report(self, n: int = 200, seed: int = 0) -> TestReport:
        """Check the reading, then sample the statement and report what the draws found."""
        from lanky.testing import TestReport, check

        reading = self.faithful_fact()
        sampled = check(self.variables, [p for _, p in self.hypotheses], self.goal, n, seed)
        if reading.status is Status.REFUTED:
            return TestReport(
                ok=False,
                counterexample=reading.provenance["counterexample"],
                reason=reading.provenance["reason"],
            )
        return sampled

    def test(self, n: int = 200, seed: int = 0) -> tuple[bool, dict | None]:
        """Property-test the statement: ``(ok, counterexample or None)``."""
        report = self.report(n, seed)
        return report.ok, report.counterexample

    # }}}

    @property
    def fact_id(self) -> str:
        """The id this claim's fact carries, unique per definition."""
        return fact_id(self.noun, self.qualname, module=self.module, line=self.line)

    def fact(self, reading: Fact | None = None) -> Fact:
        """This claim as a ledger entry, before any oracle has seen it."""
        provenance: dict[str, Any] = {
            "path": self.path,
            "line": self.line,
            "sequent": self.sequent,
            "hypothesis_names": list(self.hypothesis_names),
        }
        if self.under:
            provenance["cited_under"] = self.cited_under
        if reading is not None:
            provenance["faithful"] = reading.id
            if reading.status is Status.REFUTED:
                provenance["unfaithful"] = reading.provenance.get("reason") or (
                    "its faithful fact is refuted"
                )
        return Fact(
            id=self.fact_id,
            kind=self.kind,
            statement=self.statement,
            term=self.term,
            status=Status.ASSUMED,
            decided_by=None,
            provenance=provenance,
            where=self.where,
            owner=self.qualname,
            rests_on=self.uses,
            opaque_premises=self.opaque_premises,
        )

    def faithful_fact(self) -> Fact:
        """The claim's ``faithful`` fact: whether the term computes what the annotations do."""
        if self._faithful is None:
            from lanky.faithful import faithful_fact

            self._faithful = faithful_fact(self)
        return self._faithful

    @property
    def read_names(self) -> tuple[str, ...]:
        """The names its annotations read at drawn values: parameters, the blocks', the brought."""
        return tuple(
            dict.fromkeys(
                (
                    *inspect.signature(self.fn).parameters,
                    *self.bound,
                    *(name for name, _ in self.brought),
                )
            )
        )

    def lean(self, mathlib: bool = False) -> str:
        """The statement in Lean 4 syntax, when the printer supports it."""
        from lanky.lean import print_lean

        return print_lean(self.term, mathlib=mathlib)

    def __repr__(self) -> str:
        """Print the name and the statement."""
        return f"<{self.noun} {self.__name__}: {self.statement}>"


def _brought_sorts(
    fn: Any, bound: tuple[str, ...], written: dict[str, str]
) -> list[tuple[str, Any]]:
    """The variables a condition called in a hypothesis brings: ``ok: cfl(c, dt, h)``."""
    try:
        raw = inspect.get_annotations(fn, eval_str=False)
    except Exception:  # noqa: BLE001 - the reading says what is wrong with them
        return []
    parameters = set(inspect.signature(fn).parameters)
    namespace = getattr(fn, "__globals__", {})
    brought: dict[str, Any] = {}
    for name, annotation in raw.items():
        if name == "return" or not isinstance(annotation, str):
            continue
        try:
            node = ast.parse(annotation.strip(), mode="eval").body
        except SyntaxError:
            continue
        called = _called_condition(node, namespace)
        if called is None:
            continue
        written[name] = " ".join(annotation.split())
        sorts = list(called.assumed_variables)
        given: list[tuple[str, Any]] = []
        for index, argument in enumerate(node.args):
            if index < len(sorts) and isinstance(argument, ast.Name):
                given.append((argument.id, sorts[index][1]))
        by_name = dict(sorts)
        for keyword in node.keywords:
            if keyword.arg in by_name and isinstance(keyword.value, ast.Name):
                given.append((keyword.value.id, by_name[keyword.arg]))
        for variable, sort in given:
            if variable in parameters or variable in bound or variable in brought:
                continue
            brought[variable] = sort
    return list(brought.items())


def _called_condition(node: Any, namespace: Mapping[str, Any]) -> Any:
    """The condition an annotation calls, ``cfl(c, dt, h)`` or ``k.conditions(a)``; or ``None``."""
    if not isinstance(node, ast.Call):
        return None
    func = node.func
    if isinstance(func, ast.Name):
        found = namespace.get(func.id)
        return found if isinstance(found, Condition) else None
    if (
        isinstance(func, ast.Attribute)
        and func.attr == "conditions"
        and isinstance(func.value, ast.Name)
    ):
        owner = namespace.get(func.value.id)
        found = getattr(owner, "conditions", None) if isinstance(owner, Claim) else None
        return found if isinstance(found, Conditions) else None
    return None














def _refuse_a_misplaced_argument(fn: Any) -> None:
    """Raise ``TypeError`` if ``@claim`` was handed something other than a function."""
    if fn is None or (callable(fn) and not isinstance(fn, Claim | Assuming)):
        return
    if isinstance(fn, str):
        raise TypeError(
            f'@claim decorates a typed function, and {fn!r} is not one; a claim\'s source '
            f'goes in cite="..."'
        )
    if isinstance(fn, Condition | Conditions):
        raise TypeError(
            f"@claim decorates a typed function, and {fn!r} is not one; what a claim holds "
            f"under goes in under={fn.__name__}"
        )
    raise TypeError(
        f"@claim decorates a typed function, and {fn!r} is not one; what a claim rests on "
        "goes in uses=[...]"
    )


class CitedClaim(Claim):
    """A claim taken on a source: read like any claim, and never established."""

    kind = "cited"

    def __init__(self, fn: Any, *, cite: Any, uses: Any = (), under: Any = ()) -> None:
        name = getattr(fn, "__qualname__", None) or getattr(fn, "__name__", None) or repr(fn)
        self.cite = _citation(name, cite)
        super().__init__(fn, uses=uses, under=under)

    def fact(self, reading: Fact | None = None) -> Fact:
        """This claim as a ledger entry: ``assumed``, with its source."""
        fact = super().fact(reading)
        return fact.with_status(Status.ASSUMED, cite=self.cite)


def _citation(name: str, cite: Any) -> str:
    """The source a claim was cited on, or ``TypeError`` saying how to give one."""
    if not isinstance(cite, str):
        raise TypeError(f'{name}: a claim\'s source is a string, cite="...", not {cite!r}')
    if not cite.strip():
        raise TypeError(f"{name}: a claim's source is empty; name the reference")
    return cite


class ClaimTheory:
    """The built-in theory: ``@claim`` and ``@condition`` over typed Python functions."""

    name = "claim"

    def __call__(self, obj: Any, /) -> Claim:
        """Decorate ``obj`` as a claim and register it."""
        return registry.register_object(Claim(obj))

    def facts(self, obj: Any, /) -> tuple:
        """A claim's fact and its ``faithful`` fact; a condition's row; nothing for anything
        else.
        """
        if isinstance(obj, Condition):
            return (obj.fact(),)
        if not isinstance(obj, Claim):
            return ()
        reading = obj.faithful_fact()
        return (obj.fact(reading), reading)


#: The theory itself, also usable as the ``@claim`` decorator.
claim_theory = ClaimTheory()
registry.register_theory(claim_theory)


def claim(fn: Any = None, /, *, cite: Any = None, uses: Any = (), under: Any = ()) -> Any:
    """Turn a typed function into a :class:`Claim` and register it."""
    _refuse_inside_a_proof(fn)
    _refuse_a_misplaced_argument(fn)
    rests_on = fact_ids(uses)
    assumed = _under_entries(under)
    if cite is not None:
        _citation("@claim", cite)

    def decorate(fn: Any) -> Claim:
        if cite is not None:
            return registry.register_object(
                CitedClaim(fn, cite=cite, uses=rests_on, under=assumed)
            )
        return registry.register_object(Claim(fn, uses=rests_on, under=assumed))

    return decorate if fn is None else decorate(fn)




