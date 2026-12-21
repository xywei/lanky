"""Induction over families of expressions: Python searches for the step, Lean checks it.

A :class:`Case` describes one induction case (goal and usable :class:`Lemma` hypotheses).
:func:`find_certificate` searches for :class:`Use` instances and rational-function multipliers
(via sympy when installed) whose linear combination equals the goal; Lean verifies the result
via :func:`lanky.oracles.lean.family_induction_scripts`.
"""

from __future__ import annotations

import numbers
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

import pymbolic.primitives as prim

from lanky._term_ops import application_spine as _spine
from lanky._term_ops import unrefined as _unrefined
from lanky.prelude import FinType, FnType, Refined, Sort
from lanky.terms import (
    Abs,
    Comparison,
    Elementary,
    Exists,
    Extremum,
    Forall,
    Sum,
    Var,
    conjuncts,
    init_args,
)

__all__ = [
    "Case",
    "Finder",
    "Lemma",
    "Use",
    "domain_conditions",
    "find_certificate",
    "lemma_of",
    "positive_guard_splits",
    "substitute",
    "substitute_domain",
]

#: How many times the search widens its set of atoms before it gives up.
ROUNDS = 4

#: How many instances of the lemmas the search proposes at most.
MAX_INSTANCES = 48


# {{{ what a case is


@dataclass(frozen=True, eq=False)
class Lemma:
    """A hypothesis a case may use: an equation under universals and its Lean premises."""

    name: str
    binders: tuple[tuple[Var, Any], ...]
    premises: tuple[tuple[str, Any], ...]
    equation: Any
    conditions: tuple[Any, ...] = ()

    @property
    def guards(self) -> tuple[Any, ...]:
        """Every proposition a use has to make true, premises and conditions both."""
        return (*(term for kind, term in self.premises if kind == "proof"), *self.conditions)


@dataclass(frozen=True, eq=False)
class Case:
    """One case of an induction proof: its goal, usable lemmas, scope, bounds, and facts."""

    name: str
    goal: Any
    lemmas: tuple[Lemma, ...]
    variables: Mapping[str, Any]
    bounds: Mapping[str, tuple[Any, Any]]
    families: frozenset[str]
    step: int = 1
    order: str = ""
    facts: tuple[Any, ...] = ()


@dataclass(frozen=True, eq=False)
class Use:
    """One lemma use in a certificate: lemma name, binder arguments, and multiplier."""

    lemma: str
    arguments: tuple[Any, ...] = ()
    multiplier: Any = 1


#: What a certificate hook is: a case in, the uses whose combination is its
#: goal out, or ``None`` when it has none.
Finder = Callable[[Case], "tuple[Use, ...] | None"]


def domain_conditions(var: Var, domain: Any) -> list[Any]:
    """The guards a binder's domain gives its variable, as terms, in the order Lean takes them."""
    if isinstance(domain, Sort) and domain.name == "Nat":
        return [Comparison(0, "<=", var)]
    if isinstance(domain, FinType):
        return [Comparison(0, "<=", var), Comparison(var, "<", domain.bound)]
    if isinstance(domain, Refined):
        return [*domain_conditions(var, domain.base), *domain.props]
    return []


def lemma_of(name: str, term: Any) -> Lemma | None:
    """The lemma a hypothesis is, or ``None`` when it is not an equation under universals."""
    binders: list[tuple[Var, Any]] = []
    premises: list[tuple[str, Any]] = []
    node = term
    while isinstance(node, Forall):
        for var, domain in node.binders:
            binders.append((var, domain))
            premises.append(("value", var.name))
            premises += [("proof", guard) for guard in domain_conditions(var, domain)]
        premises += [("proof", guard) for guard in conjuncts(node.guard)]
        node = node.body
    if not (isinstance(node, prim.Comparison) and node.operator == "=="):
        return None
    names = [var.name for var, _ in binders]
    if len(set(names)) != len(names):
        return None
    return Lemma(name, tuple(binders), tuple(premises), node)


_SIMPLE_ATOMS = (int, bool, float, complex, Fraction, str, type(None))


def substitute(expr: Any, values: Mapping[str, Any]) -> Any:
    """``expr`` with each variable ``values`` names replaced by its value.

    A binder of a quantifier or a reduction hides the outer name it shares
    inside its body, guard and later domains, as it does in Python.
    """
    if not values or type(expr) in _SIMPLE_ATOMS:
        return expr
    if isinstance(expr, prim.Variable):
        return values.get(expr.name, expr)
    if isinstance(expr, tuple):
        out = tuple(substitute(item, values) for item in expr)
        return expr if all(a is b for a, b in zip(expr, out, strict=True)) else out
    if isinstance(expr, Forall | Exists | Sum):
        inner: Mapping[str, Any] = values
        binders: list[tuple[Var, Any]] = []
        changed = False
        for var, domain in expr.binders:
            new_domain = substitute_domain(domain, inner)
            if new_domain is not domain:
                changed = True
            binders.append((var, new_domain))
            if var.name in inner:
                if inner is values:
                    inner = dict(values)
                inner.pop(var.name, None)
        guard = None if expr.guard is None else substitute(expr.guard, inner)
        body = substitute(expr.body, inner)
        if not changed and guard is expr.guard and body is expr.body:
            return expr
        return type(expr)(tuple(binders), body, guard)
    if isinstance(expr, prim.ExpressionNode):
        args = init_args(expr)
        new_args = tuple(substitute(arg, values) for arg in args)
        if all(a is b for a, b in zip(args, new_args, strict=True)):
            return expr
        return type(expr)(*new_args)
    return expr


def substitute_domain(domain: Any, values: Mapping[str, Any]) -> Any:
    """A binder's domain with ``values`` put in its bound and its refinement, and a family's."""
    if not values:
        return domain
    if isinstance(domain, FinType):
        bound = substitute(domain.bound, values)
        return domain if bound is domain.bound else FinType(bound)
    if isinstance(domain, Refined):
        base = substitute_domain(domain.base, values)
        props = tuple(substitute(prop, values) for prop in domain.props)
        if base is domain.base and all(a is b for a, b in zip(domain.props, props, strict=True)):
            return domain
        return Refined(base, props)
    if isinstance(domain, FnType):
        dom = substitute_domain(domain.domain, values)
        cod = substitute_domain(domain.codomain, values)
        return domain if dom is domain.domain and cod is domain.codomain else FnType(dom, cod)
    return domain


# }}}


# {{{ the algebra, in sympy


class _Unsupported(Exception):
    """A term the search cannot read as an expression in sympy."""


def _sympy() -> Any | None:
    """sympy, or ``None`` where it is not installed."""
    try:
        import sympy
    except ImportError:
        return None
    return sympy


class _Algebra:
    """Terms of a case as sympy expressions, family applications (and optionally sums) as atoms."""

    def __init__(self, sympy: Any, case: Case, sums: bool = False) -> None:
        self.sympy = sympy
        self.case = case
        self.symbols: dict[str, Any] = {}
        self.functions: dict[str, Any] = {}
        self.sums = sums
        self.atoms: list[tuple[Any, Any]] = []

    def _sum_atom(self, expr: Any) -> Any:
        from lanky.matching import same

        for term, atom in self.atoms:
            if same(term, expr):
                return atom
        atom = self.sympy.Function(f"_sum{len(self.atoms)}")()
        self.atoms.append((expr, atom))
        return atom

    def symbol(self, name: str, sort: Any = None) -> Any:
        found = self.symbols.get(name)
        if found is None:
            found = self.symbols[name] = self._make(name, sort or self.case.variables.get(name))
        return found

    def bound_symbol(self, var: Var, sort: Any) -> Any:
        return self._make(var.name, sort, dummy=True)

    def _make(self, name: str, sort: Any, dummy: bool = False) -> Any:
        make = self.sympy.Dummy if dummy else self.sympy.Symbol
        base = _unrefined(sort)
        if isinstance(base, FinType) or (isinstance(base, Sort) and base.name in ("Nat", "Int")):
            return make(name, integer=True)
        if isinstance(base, Sort) and base.name == "Real":
            return make(name, real=True)
        return make(name)

    def convert(self, expr: Any, scope: Mapping[str, Any]) -> Any:
        from lanky.cas import _ELEMENTARY_NAMES, Untranslatable
        from lanky.cas import _number as cas_number

        sympy = self.sympy
        if isinstance(expr, bool):
            raise _Unsupported(f"{expr} is a truth value")
        if isinstance(expr, prim.Variable):
            if expr.name in scope:
                return scope[expr.name]
            if expr.name in self.case.families:
                raise _Unsupported(f"the family {expr.name} is used without being applied")
            return self.symbol(expr.name)
        if isinstance(expr, numbers.Number):
            try:
                return cas_number(expr, sympy)
            except Untranslatable as exc:
                raise _Unsupported(str(exc)) from exc
        if isinstance(expr, prim.Call | prim.Subscript):
            spine = _spine(expr)
            if spine is None or spine[0] not in self.case.families:
                raise _Unsupported("an application of something that is not a family")
            name, arguments = spine
            function = self.functions.get(name)
            if function is None:
                function = self.functions[name] = sympy.Function(name)
            return function(*(self.convert(argument, scope) for argument in arguments))
        if isinstance(expr, prim.Sum):
            return sympy.Add(*(self.convert(child, scope) for child in expr.children))
        if isinstance(expr, prim.Product):
            return sympy.Mul(*(self.convert(child, scope) for child in expr.children))
        if isinstance(expr, prim.Quotient):
            return self.convert(expr.numerator, scope) / self.convert(expr.denominator, scope)
        if isinstance(expr, prim.Power):
            return sympy.Pow(self.convert(expr.base, scope), self.convert(expr.exponent, scope))
        if isinstance(expr, Elementary):
            attr = _ELEMENTARY_NAMES.get(expr.function)
            if attr is None:
                raise _Unsupported(f"the function {expr.function}")
            return getattr(sympy, attr)(self.convert(expr.argument, scope))
        if isinstance(expr, Abs):
            return sympy.Abs(self.convert(expr.operand, scope))
        if isinstance(expr, Extremum):
            arguments = [self.convert(argument, scope) for argument in expr.arguments]
            return (sympy.Max if expr.function == "max" else sympy.Min)(*arguments)
        if self.sums and isinstance(expr, Sum):
            return self._sum_atom(expr)
        raise _Unsupported(f"a {type(expr).__name__}")

    def side(self, equation: Any, scope: Mapping[str, Any]) -> Any:
        """Equation as ``left - right`` with sum-exponent powers split."""
        difference = self.convert(equation.left, scope) - self.convert(equation.right, scope)
        return _split_powers(self.sympy, difference)

    def applications(self, expr: Any) -> set[Any]:
        return {atom for atom in expr.atoms(self.sympy.core.function.AppliedUndef)}

    def back(self, expr: Any) -> Any:
        """Convert a sympy expression over the case's names back to a lanky term."""
        from lanky.cas import from_sympy

        variables: dict[str, Any] = {name: Var(name) for name in self.case.variables}
        if self.atoms:
            taken = set(variables) | {str(symbol) for symbol in expr.free_symbols}
            marks = {}
            index = 0
            for term, atom in self.atoms:
                while f"_sum{index}" in taken:
                    index += 1
                name = f"_sum{index}"
                taken.add(name)
                marks[atom] = self.sympy.Symbol(name)
                variables[name] = term
            expr = expr.xreplace(marks)
        return _numbers_last(from_sympy(expr, variables))


def _numbers_last(term: Any) -> Any:
    """Put numeric constants last in every sum inside ``term``."""
    if isinstance(term, tuple):
        out = tuple(_numbers_last(item) for item in term)
        return term if all(a is b for a, b in zip(term, out, strict=True)) else out
    if not isinstance(term, prim.ExpressionNode) or isinstance(term, Forall | Exists | Sum):
        return term
    args = init_args(term)
    new_args = tuple(_numbers_last(argument) for argument in args)
    rebuilt = (
        term
        if all(a is b for a, b in zip(args, new_args, strict=True))
        else type(term)(*new_args)
    )
    if isinstance(rebuilt, prim.Sum):
        children = tuple(
            sorted(rebuilt.children, key=lambda child: isinstance(child, numbers.Number))
        )
        if any(a is not b for a, b in zip(children, rebuilt.children, strict=True)):
            rebuilt = type(rebuilt)(children)
    return rebuilt


def _split_powers(sympy: Any, expr: Any) -> Any:
    return sympy.expand(
        expr,
        power_exp=True,
        force=True,
        deep=True,
        mul=False,
        multinomial=False,
        power_base=False,
        log=False,
        basic=False,
    )


# }}}


# {{{ guards, read as affine inequalities


def _extreme(sympy: Any, expr: Any, bounds: Mapping[Any, tuple[Any, Any]], largest: bool) -> Any:
    """Largest (or smallest) value of an affine expression within ``bounds``, or ``None``."""
    expr = sympy.expand(expr)
    for _ in range(16):
        free = sorted(expr.free_symbols, key=str)
        if not free:
            return expr
        try:
            polynomial = sympy.Poly(expr, *free)
        except sympy.PolynomialError:
            return None
        if polynomial.total_degree() > 1:
            return None
        symbol = free[0]
        coefficient = polynomial.coeff_monomial(symbol)
        if not coefficient.is_number:
            return None
        if coefficient == 0:
            expr = expr.subs(symbol, 0)
            continue
        lower, upper = bounds.get(symbol, (None, None))
        bound = upper if (coefficient > 0) == largest else lower
        if bound is None:
            return None
        expr = sympy.expand(expr.subs(symbol, bound))
    return None


def _known(algebra: _Algebra, facts: Any) -> list[Any]:
    """Integer affine inequalities ``e <= 0`` extracted from ``facts``."""
    sympy = algebra.sympy
    out: list[Any] = []
    for fact in facts:
        if not isinstance(fact, prim.Comparison):
            continue
        try:
            difference = algebra.convert(fact.left, {}) - algebra.convert(fact.right, {})
        except _Unsupported:
            continue
        if difference.atoms(sympy.core.function.AppliedUndef) or not difference.is_integer:
            continue
        if fact.operator == "<=":
            out.append(difference)
        elif fact.operator == "<":
            out.append(difference + 1)
        elif fact.operator == ">=":
            out.append(-difference)
        elif fact.operator == ">":
            out.append(1 - difference)
        elif fact.operator == "==":
            out += [difference, -difference]
    return out


def _at_most(sympy: Any, expr: Any, limit: int, bounds: Any, known: list[Any]) -> bool:
    """Whether ``expr <= limit`` follows from ``bounds`` and at most two ``known`` facts."""
    from itertools import combinations

    for count in range(min(2, len(known)) + 1):
        for chosen in combinations(known, count):
            rest = expr - sum(chosen, sympy.Integer(0))
            highest = _extreme(sympy, rest, bounds, largest=True)
            if highest is not None and highest.is_number and highest <= limit:
                return True
    return False


def _implied(
    algebra: _Algebra,
    guard: Any,
    scope: Mapping[str, Any],
    bounds: Any,
    known: list[Any] | None = None,
) -> bool:
    """Whether ``bounds`` and ``known`` show ``guard`` under ``scope``."""
    sympy = algebra.sympy
    known = known or []
    if guard is True:
        return True
    if isinstance(guard, prim.LogicalAnd):
        return all(_implied(algebra, child, scope, bounds, known) for child in guard.children)
    if isinstance(guard, prim.LogicalOr):
        return any(_implied(algebra, child, scope, bounds, known) for child in guard.children)
    if not isinstance(guard, prim.Comparison):
        return False
    try:
        difference = algebra.convert(guard.left, scope) - algebra.convert(guard.right, scope)
    except _Unsupported:
        return False
    if difference.atoms(sympy.core.function.AppliedUndef):
        return False
    if guard.operator == "==":
        return sympy.expand(difference) == 0
    # between integers a strict inequality is one by at least 1
    gap = 1 if difference.is_integer else 0
    # the facts are about integers, and help with an integer guard alone
    usable = known if difference.is_integer else []
    if guard.operator in ("<", "<="):
        limit = -gap if guard.operator == "<" else 0
        return _at_most(sympy, difference, limit, bounds, usable)
    if guard.operator in (">", ">="):
        limit = -gap if guard.operator == ">" else 0
        return _at_most(sympy, -difference, limit, bounds, usable)
    if guard.operator == "!=":
        highest = _extreme(sympy, difference, bounds, largest=True)
        lowest = _extreme(sympy, difference, bounds, largest=False)
        return bool(
            (highest is not None and highest.is_number and highest < 0)
            or (lowest is not None and lowest.is_number and lowest > 0)
        )
    return False


# }}}


# {{{ the search


@dataclass(eq=False)
class _Instance:
    """A lemma at values: what is applied, and the equation it gives."""

    lemma: Lemma
    values: tuple[Any, ...]
    side: Any
    atoms: set[Any] = field(default_factory=set)


def _bounds(algebra: _Algebra, case: Case) -> dict[Any, tuple[Any, Any]]:
    """The case's bounds, by symbol."""
    out: dict[Any, tuple[Any, Any]] = {}
    for name, (lower, upper) in case.bounds.items():
        symbol = algebra.symbol(name)
        out[symbol] = tuple(
            None if bound is None else algebra.convert(bound, {}) for bound in (lower, upper)
        )
    return out


def _patterns(algebra: _Algebra, lemma: Lemma) -> tuple[dict[str, Any], Any, set[Any]] | None:
    """A lemma's binders as fresh symbols, its equation over them, and its applications."""
    scope = {var.name: algebra.bound_symbol(var, domain) for var, domain in lemma.binders}
    try:
        side = algebra.side(lemma.equation, scope)
    except _Unsupported:
        return None
    return scope, side, algebra.applications(side)


def positive_guard_splits(case: Case, indices: set[str]) -> Iterator[tuple[Any, tuple[str, ...]]]:
    """Positive sums of natural indices required by hypotheses matching the goal.

    A guard such as ``a+b >= 1`` has an exceptional boundary where each
    summand is zero. Its complement is one case with the original guard.
    Read the guard *at the matched point*, since the hypothesis can name its
    binders differently and can be applied with shifted arguments.
    """
    from lanky.matching import candidate_points
    from lanky.proofs.cases import affine, decide, from_affine, pins

    seen = set()
    for lemma in case.lemmas:
        guards = [
            guard for guard in lemma.guards
            if isinstance(guard, prim.Comparison) and guard.operator in ("<", "<=", ">", ">=")
        ]
        if not guards:
            continue
        for point in candidate_points(lemma, (case.goal,), case.variables):
            at = dict(zip((var.name for var, _ in lemma.binders), point, strict=True))
            for guard in guards:
                guard = substitute(guard, at)
                diff = guard.left - guard.right
                # Express the integer comparison as total >= 1.
                if guard.operator in ("<", "<="):
                    diff = -diff
                form = affine(diff + (1 if guard.operator in ("<=", ">=") else 0))
                if not form or not form.keys() <= indices or not all(
                    value.denominator == 1 and value > 0 for value in form.values()
                ):
                    continue
                key = frozenset(form.items())
                if key in seen or decide(guard, case.facts, case.variables) is not None:
                    continue
                total = from_affine(form)
                zero = dict(pins(Comparison(total, "==", 0), case.variables))
                if zero.keys() == form.keys() and all(value == 0 for value in zero.values()):
                    seen.add(key)
                    yield total, tuple(sorted(zero))


def _unify(sympy: Any, pattern: Any, atom: Any, unknowns: list[Any]) -> dict[Any, Any] | None:
    """Integer values of ``unknowns`` unifying family application ``pattern`` with ``atom``."""
    if pattern.func != atom.func or len(pattern.args) != len(atom.args):
        return None
    equations = [
        sympy.expand(left - right) for left, right in zip(pattern.args, atom.args, strict=True)
    ]
    equations = [equation for equation in equations if equation != 0]
    present = [unknown for unknown in unknowns if any(e.has(unknown) for e in equations)]
    if not present:
        return {} if not equations else None
    try:
        solutions = sympy.linsolve(equations, present)
    except (ValueError, TypeError, NotImplementedError, sympy.PolynomialError):
        return None
    if not isinstance(solutions, sympy.FiniteSet) or len(solutions) != 1:
        return None
    (solution,) = solutions
    values = dict(zip(present, solution, strict=True))
    for value in values.values():
        # sympy reads an integer combination of integer symbols as an integer
        if value.free_symbols & set(present) or value.is_integer is not True:
            return None
    return values


def _linear(sympy: Any, side: Any, atoms: list[Any]) -> tuple[list[Any], Any] | None:
    """``side`` as its coefficient on each atom and its constant term, or ``None`` if not linear."""
    marks = [sympy.Dummy(f"atom{index}") for index in range(len(atoms))]
    replaced = side.xreplace(dict(zip(atoms, marks, strict=True)))
    if replaced.atoms(sympy.core.function.AppliedUndef):
        return None
    coefficients = []
    for mark in marks:
        coefficient = sympy.diff(replaced, mark)
        if any(sympy.simplify(sympy.diff(coefficient, other)) != 0 for other in marks):
            return None
        coefficients.append(_split_powers(sympy, sympy.simplify(coefficient)))
    constant = _split_powers(sympy, sympy.simplify(replaced.subs({mark: 0 for mark in marks})))
    return coefficients, constant


def _solve(sympy: Any, goal: Any, instances: list[_Instance]) -> list[Any] | None:
    """Multipliers whose linear combination of ``instances`` equals ``goal``, or ``None``."""
    found = set(goal.atoms(sympy.core.function.AppliedUndef))
    for instance in instances:
        found |= instance.atoms
    atoms = sorted(found, key=str)
    target = _linear(sympy, goal, atoms)
    if target is None:
        return None
    forms = []
    for instance in instances:
        form = _linear(sympy, instance.side, atoms)
        if form is None:
            return None
        forms.append(form)
    unknowns = [sympy.Dummy(f"mu{index}") for index in range(len(instances))]
    pairs = list(zip(unknowns, forms, strict=True))
    zero = sympy.Integer(0)
    equations = [
        target[0][position] - sum((mu * form[0][position] for mu, form in pairs), zero)
        for position in range(len(atoms))
    ]
    equations.append(target[1] - sum((mu * form[1] for mu, form in pairs), zero))
    equations = [equation for equation in equations if sympy.simplify(equation) != 0]
    if not equations:
        return [sympy.Integer(0)] * len(instances)
    try:
        solutions = sympy.linsolve(equations, unknowns)
    except (ValueError, TypeError, NotImplementedError):
        return None
    if not isinstance(solutions, sympy.FiniteSet) or len(solutions) == 0:
        return None
    solution = next(iter(solutions))
    free = {unknown: 0 for unknown in unknowns}
    multipliers = [sympy.factor(sympy.simplify(value.subs(free))) for value in solution]
    combined = zip(multipliers, instances, strict=True)
    residual = goal - sum((multiplier * instance.side for multiplier, instance in combined), zero)
    if not _vanishes(sympy, residual):
        return None
    return multipliers


#: How many points :func:`_vanishes` evaluates a residual at, where sympy's
#: ``simplify`` does not take it to zero.
_POINTS = 4


def _vanishes(sympy: Any, residual: Any) -> bool:
    """Check whether ``residual`` simplifies to zero or vanishes at ``_POINTS`` exact points."""
    if sympy.simplify(_split_powers(sympy, residual)) == 0:
        return True
    applications = sorted(residual.atoms(sympy.core.function.AppliedUndef), key=str)
    marks = {
        application: sympy.Dummy(f"atom{index}") for index, application in enumerate(applications)
    }
    flat = residual.xreplace(marks)
    symbols = sorted(flat.free_symbols, key=str)
    checked = 0
    for attempt in range(4 * _POINTS):
        values = {}
        for place, symbol in enumerate(symbols):
            if symbol.is_integer:
                values[symbol] = sympy.Integer(2 + (3 * attempt + place) % 7)
            else:
                values[symbol] = sympy.Rational(
                    3 + (5 * attempt + 2 * place) % 11, 2 + (attempt + place) % 5
                )
        value = sympy.simplify(flat.xreplace(values))
        if value.has(sympy.zoo, sympy.nan, sympy.oo):
            continue
        if value != 0:
            return False
        checked += 1
        if checked == _POINTS:
            return True
    return False


def find_certificate(case: Case) -> tuple[Use, ...] | None:
    """Find lemma uses and multipliers whose combination equals ``case.goal``, or ``None``."""
    sympy = _sympy()
    if sympy is None:
        return None
    algebra = _Algebra(sympy, case)
    try:
        goal = algebra.side(case.goal, {})
        bounds = _bounds(algebra, case)
    except _Unsupported:
        return None
    facts = _known(algebra, case.facts)
    patterns = []
    for lemma in case.lemmas:
        found = _patterns(algebra, lemma)
        if found is not None:
            patterns.append((lemma, *found))
    # sorted wherever sympy hands back a set, so that a search is the same every time
    frontier = sorted(algebra.applications(goal), key=str)
    known = set(frontier)
    instances: list[_Instance] = []
    seen: set[tuple[str, tuple[Any, ...]]] = set()
    for _ in range(ROUNDS):
        fresh: list[Any] = []
        for atom in frontier:
            for lemma, scope, side, applications in patterns:
                unknowns = [scope[var.name] for var, _ in lemma.binders]
                for pattern in sorted(applications, key=str):
                    values = _unify(sympy, pattern, atom, unknowns)
                    if values is None or len(values) != len(unknowns):
                        continue
                    ordered = tuple(sympy.expand(values[unknown]) for unknown in unknowns)
                    key = (lemma.name, ordered)
                    if key in seen:
                        continue
                    seen.add(key)
                    at = dict(zip((var.name for var, _ in lemma.binders), ordered, strict=True))
                    if not all(
                        _implied(algebra, guard, at, bounds, facts) for guard in lemma.guards
                    ):
                        continue
                    instance_side = _split_powers(sympy, side.xreplace(values))
                    instance = _Instance(
                        lemma, ordered, instance_side, algebra.applications(instance_side)
                    )
                    instances.append(instance)
                    for application in sorted(instance.atoms - known, key=str):
                        known.add(application)
                        fresh.append(application)
            if len(instances) > MAX_INSTANCES:
                break
        if instances:
            multipliers = _solve(sympy, goal, instances)
            if multipliers is not None:
                return tuple(
                    Use(
                        instance.lemma.name,
                        tuple(algebra.back(value) for value in instance.values),
                        algebra.back(multiplier),
                    )
                    for instance, multiplier in zip(instances, multipliers, strict=True)
                    if multiplier != 0
                )
        if not fresh or len(instances) > MAX_INSTANCES:
            return None
        frontier = fresh
    return None


# }}}
