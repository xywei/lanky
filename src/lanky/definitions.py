"""How a plain Python function becomes a word of the language.

The library's own functions are in :mod:`lanky.functions`, one ``def`` each. This module
is what :func:`definition` does with them, and nothing here changes when one is added.

The body is the definition, and everything else is read off it:

- its value at a number is what Python computes;
- its value to a stated error, which the tester needs, is the same body in the tester's
  exact arithmetic (:mod:`lanky.intervals`);
- where it has no value, the body has none;
- in Lean it is ``Real.`` and its name, or the name ``lean=`` gives. That the two are the
  same function is a statement like any other (:meth:`Definition.agreement`), and Lean
  proves it for each definition in the test suite;
- to SymPy it is SymPy's function of the same name, if there is one.

A package that has a faster way to compute one, a kernel compiler for instance, keeps its
own table by :attr:`~lanky.terms.OpaqueFunction.name`, and where the table has no entry it
compiles :meth:`Definition.unfold`, which is arithmetic, ``exp``, ``log`` and ``sqrt``.
"""

from __future__ import annotations

import ast
import dataclasses
import importlib
import inspect
import linecache
import math
import numbers
import operator
import os
from collections.abc import Callable
from fractions import Fraction
from typing import Any

import pymbolic.primitives as prim

from lanky.ledger import Fact, Status
from lanky.terms import (
    Comparison,
    Forall,
    NamedNumber,
    OpaqueCall,
    OpaqueFunction,
    UndefinedValue,
    Var,
    _reading,
    as_term,
    evaluate,
    exact_reading,
    init_args,
    reading_annotation,
    render,
)

__all__ = ["Constant", "Definition", "definition", "library"]


#: How Lean sees that a body made of ``exp``, ``log`` and the functions above it is the
#: function Mathlib has.
_PARTS = "simp [Complex.exp_re, Complex.exp_im, Complex.log_re, Complex.log_im]"
_BODY_IS_THE_FUNCTION = f"first | ({_PARTS}; done) | ({_PARTS}; ring)"


@dataclasses.dataclass(frozen=True)
class _Signature:
    """The sorts of a definition's arguments and of its value."""

    indices: tuple[Any, ...]
    entries: Any


@dataclasses.dataclass(frozen=True, eq=False)
class Definition(OpaqueFunction):
    """A named real function whose meaning is the body of a Python function."""

    parameters: tuple[str, ...] = ()
    body: Any = None
    lean_proof: str = _BODY_IS_THE_FUNCTION

    def __call__(self, *arguments: Any) -> Any:
        """A number at numbers, and a term at terms or in a statement being read."""
        self._count(arguments)
        if reading_annotation() or any(isinstance(a, prim.ExpressionNode) for a in arguments):
            return OpaqueCall(self, tuple(map(as_term, arguments)))
        return self.value(tuple(map(_number, arguments)))

    def _count(self, arguments: tuple[Any, ...]) -> None:
        if len(arguments) != len(self.parameters):
            wanted = ", ".join(self.parameters)
            raise TypeError(f"{self.name}({wanted}) got {len(arguments)} arguments")

    def value(self, arguments: tuple[Any, ...], *, exact: bool = False) -> Any:
        """The body at numbers: what Python computes, or in the exact reading an enclosure."""
        from lanky.intervals import Interval

        for argument in arguments:
            if isinstance(argument, bool) or not isinstance(argument, numbers.Real | Interval):
                raise TypeError(f"{self.name} takes real numbers, not {argument!r}")
        if not exact:
            try:
                return self.evaluator(*arguments)
            except (ValueError, OverflowError) as exc:
                shown = ", ".join(map(repr, arguments))
                raise UndefinedValue(f"{self.name}({shown}) has no value: {exc}") from exc
        with exact_reading():
            return evaluate(self.body, dict(zip(self.parameters, arguments, strict=True)))

    def unfold(self, *arguments: Any) -> Any:
        """The body at these arguments, as a term: what a compiler without a table entry reads."""
        from lanky.induction import substitute

        self._count(arguments)
        return substitute(self.body, dict(zip(self.parameters, arguments, strict=True)))

    def agreement(self) -> Fact:
        """The claim that the function Lean knows by this name is this body."""
        says = self._says()
        return Fact(
            id=f"claim:{self.evaluator.__module__}.{self.name}@0",
            kind="claim",
            statement=render(says),
            term=says,
            status=Status.ASSUMED,
            owner=self.name,
        )

    def _says(self) -> Any:
        variables = tuple(map(Var, self.parameters))
        says = Comparison(OpaqueCall(self, variables), "==", self.body)
        if not variables:
            return says
        return Forall(tuple(zip(variables, self.signature.indices, strict=True)), says)

    def __reduce__(self) -> Any:
        """A definition is found by its name, so that a copy is the same function."""
        return _found, (self.evaluator.__module__, self.name)

    def __repr__(self) -> str:
        return f"<{self.name}({', '.join(self.parameters)})>"


def _find(module: str, name: str) -> Any:
    return getattr(importlib.import_module(module), name)


def _found(module: str, name: str) -> Definition:
    found = _find(module, name)
    return found.definition if isinstance(found, Constant) else found


class Constant(NamedNumber):
    """A number with a name, such as ``pi``.

    In a program it is its value: ``2 * pi`` is a float. In a statement it is the number
    itself, with no rounding. It is not a ``float`` on purpose: a place that forgets to ask
    which of the two is meant fails, and does not take the rounded value for the number.
    """

    def __init__(self, definition: Definition) -> None:
        self.definition = definition
        self.term = OpaqueCall(definition, ())
        self.__doc__ = definition.evaluator.__doc__

    def __float__(self) -> float:
        return float(self.definition.value(()))

    def __repr__(self) -> str:
        return repr(float(self))

    def __format__(self, spec: str) -> str:
        return format(float(self), spec)

    def __hash__(self) -> int:
        return hash(float(self))

    def __bool__(self) -> bool:
        return bool(float(self))

    def __array__(self, dtype: Any = None, copy: Any = None) -> Any:
        import numpy

        return numpy.asarray(float(self), dtype=dtype)

    def __reduce__(self) -> Any:
        return _find, (self.definition.evaluator.__module__, self.definition.name)


def _symbolic(*operands: Any) -> bool:
    return reading_annotation() or any(isinstance(x, prim.ExpressionNode) for x in operands)


def _operation(name: str, *, swapped: bool = False) -> Callable[..., Any]:
    apply = getattr(operator, name)

    def binary(self: Constant, other: Any) -> Any:
        read = as_term if _symbolic(other) else _number
        left, right = read(self), read(other)
        return apply(right, left) if swapped else apply(left, right)

    return binary


def _unary(name: str) -> Callable[..., Any]:
    apply = getattr(operator, name)
    return lambda self: apply(self.term if reading_annotation() else float(self))


def _number(value: Any) -> Any:
    return float(value) if isinstance(value, Constant) else value


for _name in ("add", "sub", "mul", "truediv", "floordiv", "mod", "pow"):
    setattr(Constant, f"__{_name}__", _operation(_name))
    setattr(Constant, f"__r{_name}__", _operation(_name, swapped=True))
for _name in ("eq", "ne", "lt", "le", "gt", "ge"):
    setattr(Constant, f"__{_name}__", _operation(_name))
for _name in ("neg", "pos", "abs"):
    setattr(Constant, f"__{_name}__", _unary(_name))
del _name


def definition(
    function: Any = None, /, *, lean: str | None = None, proof: str | None = None
) -> Any:
    """Give ``function`` its name in statements; one without arguments is a constant.

    ``lean`` is the name Mathlib has for it, where that is not ``Real.`` and its own, and
    ``proof`` the Lean proof that the two agree, where simplifying does not find it.
    """
    if function is None:
        return lambda given: definition(given, lean=lean, proof=proof)
    from lanky.prelude import Real

    name = function.__name__
    if function.__module__ != "lanky.functions":
        # the name ties it to Lean's function, and only the library's test suite proves the tie
        raise TypeError(
            f"{name}: outside lanky.functions, write a plain def; a claim reads its body"
        )
    hints = inspect.get_annotations(function, eval_str=True)
    parameters = tuple(inspect.signature(function).parameters)
    if any(hints.get(place) is not Real for place in (*parameters, "return")):
        raise TypeError(f"{name}: a definition takes real numbers and gives one (x: Real) -> Real")
    if not function.__doc__:
        raise TypeError(f"{name}: say in a docstring what it is")
    with _reading(function.__code__):
        body = as_term(function(*map(Var, parameters)))
    made = Definition(
        name,
        _Signature((Real,) * len(parameters), Real),
        function,
        sympy_name=name,
        lean_name=lean or f"Real.{name}",
        parameters=parameters,
        body=body,
        lean_proof=proof or _BODY_IS_THE_FUNCTION,
    )
    object.__setattr__(made, "__doc__", function.__doc__)
    object.__setattr__(made, "__name__", name)
    return made if parameters else Constant(made)


def library() -> dict[str, Definition | Constant]:
    """Everything :mod:`lanky.functions` defines, by name."""
    import lanky.functions

    return {
        name: value
        for name, value in vars(lanky.functions).items()
        if isinstance(value, Definition | Constant)
    }


def named(name: str) -> Definition | None:
    """The library's definition of ``name``, which is also what SymPy calls it."""
    found = library().get(name)
    return found.definition if isinstance(found, Constant) else found


# {{{ the same names from math and NumPy

#: Where a reader may have taken a function from that lanky has under the same name.
_ELSEWHERE = ("math", "cmath", "numpy")


def numbers_only(
    exc: BaseException, claimed: Any, annotation: str, *, any_name: bool = False
) -> str | None:
    """What to write instead, where ``exc`` is ``math.sin`` or the like applied in a statement.

    ``any_name`` asks also for a function that lanky does not have, as ``math.atan``.
    """
    found, trace = None, exc.__traceback__
    while trace is not None:
        frame, trace = trace, trace.tb_next
        package = str(frame.tb_frame.f_globals.get("__name__")).partition(".")[0]
        ours = package in ("lanky", "pymbolic", "pytools")  # pymbolic multiplies with pytools
        if not ours or frame.tb_frame.f_code.co_filename == "<string>":
            found = frame
    if found is None:
        return None
    code = found.tb_frame.f_code
    path, line = code.co_filename, found.tb_lineno
    text = annotation.splitlines()
    if path == "<string>":
        path, line = claimed.__code__.co_filename, claimed.__code__.co_firstlineno
    else:
        text = linecache.getlines(path)
    called = _called(found, text)
    if called is None:
        return None
    name, home = called
    from lanky.mistakes import functions, no_such_function

    ours = name in functions()
    if not ours and (not any_name or name in {"floor", "ceil"}):
        return None
    instead = f"Write: from lanky import {name}" if ours else no_such_function(name)
    return (
        f"{os.path.basename(path)}:{line}: {name} comes from {home} here and works on numbers "
        f"only. {instead}"
    )


def _called(trace: Any, text: list[str]) -> tuple[str, str] | None:
    """The function of math or NumPy whose call failed here: its name and where it is from."""
    code, scope = trace.tb_frame.f_code, trace.tb_frame.f_globals
    first, last, start, end = list(code.co_positions())[trace.tb_lasti // 2]
    if None in (first, last, start, end) or last > len(text):
        return None
    lines = [line.encode() for line in text[first - 1 : last]]
    lines[-1] = lines[-1][:end]
    lines[0] = lines[0][start:]
    try:
        call = ast.parse(b"".join(lines).decode().strip(), mode="eval").body
    except (SyntaxError, ValueError):
        return None
    function = call.func if isinstance(call, ast.Call) else None
    if isinstance(function, ast.Attribute) and isinstance(function.value, ast.Name):
        value = getattr(dict.get(scope, function.value.id), function.attr, None)
    elif isinstance(function, ast.Name):
        value = dict.get(scope, function.id)
    else:
        return None
    home = getattr(value, "__module__", None) or type(value).__module__
    if not callable(value) or home not in _ELSEWHERE:
        return None
    return value.__name__, home


def rounded_pi(term: Any) -> str:
    """What to write instead, where ``term`` holds a float that is a simple multiple of pi."""

    def rounded(node: Any) -> bool:
        if isinstance(node, tuple):
            return any(map(rounded, node))
        if isinstance(node, prim.ExpressionNode):
            return rounded(init_args(node))
        if not isinstance(node, float | Fraction) or not node or not math.isfinite(node):
            return False
        value = float(node)
        ratio = Fraction(value / math.pi).limit_denominator(12)
        near = abs(float(ratio) * math.pi - value) <= 2 * math.ulp(value)
        return near and 0 < abs(ratio.numerator) <= 24

    if not rounded(term):
        return ""
    return "The pi here is rounded to 16 digits. Write: from lanky import pi"


# }}}
