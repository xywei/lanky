"""Integer normalization, Python source rendering, and proof-outline views."""

from __future__ import annotations

import numbers
from collections.abc import Mapping
from fractions import Fraction
from typing import Any

from lanky._term_ops import (
    affine_int as _affine,
)
from lanky._term_ops import (
    application_spine as _spine,
)
from lanky._term_ops import (
    negated_product as _negated,
)
from lanky._term_ops import (
    parens as _wrap,
)
from lanky.prelude import FinType, Refined, Sort
from lanky.terms import (
    Abs,
    Add,
    Call,
    Comparison,
    Elementary,
    Exists,
    FloorDiv,
    Forall,
    LogicalAnd,
    LogicalNot,
    LogicalOr,
    OpaqueCall,
    Power,
    Product,
    Quotient,
    Remainder,
    Sum,
    Var,
)
from lanky.visitor import TermRewriter, walk_terms

# {{{ integer arguments, normalized


def _from_affine(form: Mapping[str, int], order: list[str] | None = None) -> Any:
    """The term an affine form is: its variables in ``order``, then its constant."""
    names = [name for name in (order or sorted(form)) if name and form.get(name)]
    names += [name for name in sorted(form) if name and form.get(name) and name not in names]
    children: list[Any] = []
    for name in names:
        coefficient = form[name]
        var = Var(name)
        if coefficient == 1:
            children.append(var)
        elif coefficient == -1:
            children.append(Product((-1, var)))
        else:
            children.append(Product((coefficient, var)))
    constant = form.get("", 0)
    if constant or not children:
        children.append(constant)
    return children[0] if len(children) == 1 else Add(tuple(children))


class _TidyRewriter(TermRewriter):
    """Normalize integer affine combinations and trivial ``** 1``, ``/ 1``, ``0 / x``."""

    def _visit_affine_or_recurse(self, node: Any) -> Any:
        form = _affine(node)
        if form is not None:
            return _from_affine(form, _first_seen(node))
        return self.generic_visit(node)

    visit_Add = _visit_affine_or_recurse
    visit_Product = _visit_affine_or_recurse

    def visit_Power(self, node: Any) -> Any:
        rebuilt = self.generic_visit(node)
        if _is_integer(rebuilt.exponent, 1):
            return rebuilt.base
        return rebuilt

    def visit_Quotient(self, node: Any) -> Any:
        rebuilt = self.generic_visit(node)
        if _is_integer(rebuilt.denominator, 1):
            return rebuilt.numerator
        if _is_integer(rebuilt.numerator, 0):
            return 0
        return rebuilt


_TIDY = _TidyRewriter()


def _tidy(expr: Any) -> Any:
    """Normalize integer affine combinations and trivial ``** 1``, ``/ 1``, ``0 / x``."""
    return _TIDY.visit(expr)


def _is_integer(value: Any, number: int) -> bool:
    """Whether ``value`` is the plain integer ``number``, and not a term that equals it."""
    return isinstance(value, numbers.Integral) and not isinstance(value, bool) and value == number


def _first_seen(expr: Any) -> list[str]:
    """The variables of ``expr`` in the order they first appear."""
    seen: list[str] = []
    for node in walk_terms(expr):
        if isinstance(node, Var) and node.name not in seen:
            seen.append(node.name)
    return seen


def _key(values: tuple[Any, ...]) -> str:
    """A key that two points share exactly when they are the same once normalized."""
    return "\x00".join(python_source(_tidy(value)) for value in values)


# }}}


# {{{ Python source


# Python's precedences, loosest first.
_OR, _AND, _NOT, _CMP, _ADD, _MUL, _NEG, _POW, _ATOM = range(1, 10)


def python_source(expr: Any, outer: int = 0) -> str:
    """A term as Python source, as ``ruff format`` writes it, in the surface's conventions.

    A family's application is written in brackets, ``R[a, b]``, however it
    was applied; a sum is ``sum(... for i in Fin[n] ...)``; ``*``, ``/``,
    ``+`` and ``-`` have spaces around them, and ``**`` has none between
    simple operands (``r**k``), as ``ruff format`` hugs it. A fraction is a
    true division, ``1 / 3``.
    """
    if isinstance(expr, bool):
        return str(expr)
    if isinstance(expr, Var):
        return expr.name
    if isinstance(expr, Fraction):
        if expr.denominator == 1:
            return python_source(int(expr.numerator), outer)
        text = f"{expr.numerator} / {expr.denominator}"
        if expr.numerator < 0:
            text = f"-{-expr.numerator} / {expr.denominator}"
        return _wrap(text, _MUL, outer)
    if isinstance(expr, numbers.Number):
        text = repr(expr) if isinstance(expr, complex) else str(expr)
        return _wrap(text, _NEG if text.startswith("-") else _ATOM, outer)
    if isinstance(expr, Sum):
        guard = f" if {python_source(expr.guard, _OR)}" if expr.guard is not None else ""
        return f"sum({python_source(expr.body)} {_generators(expr)}{guard})"
    if isinstance(expr, Forall | Exists):
        word = "all" if isinstance(expr, Forall) else "any"
        guard = f" if {python_source(expr.guard, _OR)}" if expr.guard is not None else ""
        return f"{word}({python_source(expr.body)} {_generators(expr)}{guard})"
    if isinstance(expr, Abs):
        return f"abs({python_source(expr.operand)})"
    if isinstance(expr, Elementary):
        return f"{expr.function}({python_source(expr.argument)})"
    if isinstance(expr, OpaqueCall):
        given = f"({', '.join(map(python_source, expr.arguments))})" if expr.arguments else ""
        return f"{expr.symbol.name}{given}"
    spine = _spine(expr)
    if spine is not None:
        name, arguments = spine
        return f"{name}[{', '.join(python_source(argument) for argument in arguments)}]"
    if isinstance(expr, Comparison):
        text = (
            f"{python_source(expr.left, _CMP + 1)} {expr.operator} "
            f"{python_source(expr.right, _CMP + 1)}"
        )
        return _wrap(text, _CMP, outer)
    if isinstance(expr, LogicalAnd | LogicalOr):
        joiner, level = (" and ", _AND) if isinstance(expr, LogicalAnd) else (" or ", _OR)
        text = joiner.join(python_source(child, level + 1) for child in expr.children)
        return _wrap(text, level, outer)
    if isinstance(expr, LogicalNot):
        return _wrap(f"not {python_source(expr.child, _NOT)}", _NOT, outer)
    if isinstance(expr, Add):
        parts = []
        for position, child in enumerate(expr.children):
            negated = _negated(child)
            if position and negated is not None:
                parts.append(f" - {python_source(negated, _MUL)}")
            elif position and _negative_number(child):
                parts.append(f" - {python_source(-child, _MUL)}")
            elif position:
                parts.append(f" + {python_source(child, _ADD + 1)}")
            else:
                parts.append(python_source(child, _ADD))
        return _wrap("".join(parts), _ADD, outer)
    if isinstance(expr, Product):
        negated = _negated(expr)
        if isinstance(negated, Product) and _negated(negated) is None:
            # -x * y is (-x) * y, a product whose first factor stands behind the minus
            factors = [f"-{python_source(negated.children[0], _NEG)}"]
            factors += [python_source(child, _MUL + 1) for child in negated.children[1:]]
            return _wrap(" * ".join(factors), _MUL, outer)
        if negated is not None:
            return _wrap(f"-{python_source(negated, _NEG)}", _NEG, outer)
        factors = [python_source(expr.children[0], _MUL)]
        factors += [python_source(child, _MUL + 1) for child in expr.children[1:]]
        return _wrap(" * ".join(factors), _MUL, outer)
    if isinstance(expr, Quotient | FloorDiv | Remainder):
        symbol = "/"
        if isinstance(expr, FloorDiv):
            symbol = "//"
        elif isinstance(expr, Remainder):
            symbol = "%"
        text = (
            f"{python_source(expr.numerator, _MUL)} {symbol} "
            f"{python_source(expr.denominator, _MUL + 1)}"
        )
        return _wrap(text, _MUL, outer)
    if isinstance(expr, Power):
        base = python_source(expr.base, _POW + 1)
        exponent = python_source(expr.exponent, _NEG)
        joiner = "**" if _simple(expr.base) and _simple(expr.exponent) else " ** "
        return _wrap(f"{base}{joiner}{exponent}", _POW, outer)
    if isinstance(expr, Call):
        arguments = ", ".join(python_source(argument) for argument in expr.parameters)
        return f"{python_source(expr.function, _ATOM)}({arguments})"
    return str(expr)


def _negative_number(value: Any) -> bool:
    return (
        isinstance(value, numbers.Real) and not isinstance(value, bool) and value < 0
    )


def _simple(expr: Any) -> bool:
    """Whether ``ruff format`` hugs ``**`` around an operand: a name or a plain number."""
    if isinstance(expr, Var):
        return True
    return (
        isinstance(expr, numbers.Number)
        and not isinstance(expr, bool | Fraction | complex)
    )


def _generators(expr: Forall | Exists | Sum) -> str:
    """``for i in Fin[n] for j in Fin[m]``."""
    return " ".join(f"for {var.name} in {_domain_source(domain)}" for var, domain in expr.binders)


def _domain_source(domain: Any) -> str:
    """A binder's domain as the user writes it: ``Fin[n]``, ``Nat``."""
    if isinstance(domain, FinType):
        return f"Fin[{python_source(domain.bound)}]"
    if isinstance(domain, Refined):
        props = " & ".join(f"({python_source(prop)})" for prop in domain.props)
        return f"{_domain_source(domain.base)} & {props}"
    if isinstance(domain, Sort):
        return str(domain)
    return str(domain)


# }}}


# {{{ the views


def _head(fact: Any) -> str:
    return f"{fact.owner or fact.id} at {fact.where}"


def proof_lines(fact: Any) -> list[str]:
    """What ``lanky check --proofs`` prints for a proved claim.

    ``PROOF name at file:line, how`` and, where the proof can be said in
    Python, a blank line and the body, indented as a function's body is, so
    that it pastes under the theorem's docstring.
    """
    found = fact.provenance.get("found_proof")
    proof = fact.provenance.get("proof")
    if not isinstance(found, dict) and isinstance(proof, dict) and proof.get("closed") is True:
        # proved by the body the file holds: it is already written out
        return [f"PROOF {_head(fact)}, by its proof as written, {proof.get('where')}"]
    if not isinstance(found, dict):
        return [f"PROOF {_head(fact)}, by {fact.decided_by or 'an oracle'}"]
    how = found.get("how") or "by lanky's ladder"
    body = found.get("body") or []
    if not body:
        return [f"PROOF {_head(fact)}, {how}"]
    return [f"PROOF {_head(fact)}, {how}:", "", *(f"    {line}" if line else "" for line in body)]


def step_lines(fact: Any) -> list[str]:
    """What ``lanky check --steps`` prints for a proved claim: its outline in lanky's notation.

    A claim with a written proof gets that proof's outline (:func:`written_step_lines`).
    """
    proof = fact.provenance.get("proof")
    if isinstance(proof, dict) and proof.get("outline"):
        return written_step_lines(fact)
    found = fact.provenance.get("found_proof")
    if not isinstance(found, dict):
        found = {"how": f"by {fact.decided_by or 'an oracle'}"}
    how = found.get("how") or "by lanky's ladder"
    # a rung with nothing more to say is an outline of one line
    steps = found.get("steps") or [f"the claim, {how}"]
    return [f"STEPS {_head(fact)}, as lanky found them:", *(f"  {line}" for line in steps)]


def written_step_lines(fact: Any) -> list[str]:
    """Render the aligned step outline of a written proof for ``lanky check --steps``."""
    import os

    proof = fact.provenance.get("proof") or {}
    rows = [tuple(row) for row in proof.get("outline") or ()]
    base = os.path.basename(str(fact.provenance.get("path") or "")) or str(
        fact.where or ""
    ).split(":")[0]
    summary = proof.get("summary") or ""
    holes = proof.get("holes") or ()
    head = f"STEPS {_head(fact)}, as its proof says them:"
    out = [head, f"  the claim, {summary}" if summary else "  the claim"]
    if holes:
        out.append(f"  left open at {', '.join(str(hole) for hole in holes)}, assumed there")
    shown: list[tuple[str, str, str, str, str]] = []
    previous_right = None
    for line, case, left, relation, right, reason in rows:
        where = f"{base}:{line}" if line is not None else ""
        if not case and previous_right is not None and left == previous_right:
            left = ""
        shown.append((where, case, left, f"{relation} {right}".strip(), reason))
        previous_right = right
    if not shown:
        return out
    width_where = max(len(row[0]) for row in shown)
    width_case = max(len(row[1]) for row in shown)
    width_left = max(len(row[2]) for row in shown)
    width_step = max(len(row[3]) for row in shown)
    for where, case, left, step, reason in shown:
        out.append(
            f"  {where:<{width_where}}  {case:<{width_case}}  {left:>{width_left}} "
            f"{step:<{width_step}}  {reason}".rstrip()
        )
    return out


# }}}
