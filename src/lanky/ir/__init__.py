"""Native lossless TermIR package: immutable AST nodes, operators, tracing, and evaluation.

When to use / Gotchas:
    * **Zero silent simplification**: ``0 * (1 / x)``, ``x - x``, ``x / x``,
      ``x + 0``, ``1 * x``, and ``float`` literals are preserved verbatim so
      poles and domain guards are never hidden.
    * ``==`` on :class:`Term` builds a :class:`Comparison` node; use
      :func:`structurally_equal` or :class:`TermKey` for Python ``bool``
      equality and dict/set keys.
    * Exports load lazily (PEP 562) in ``< 5 ms`` with zero ``sympy``,
      ``pymbolic``, ``numpy``, or Lean imports.

Example:
    >>> from fractions import Fraction
    >>> from lanky.ir import Quotient, Var, structurally_equal
    >>> x = Var("x")
    >>> expr = 0 * Quotient(1, x) + Fraction(1, 3)
    >>> structurally_equal(expr, Fraction(1, 3))
    False

Trust / Evidence:
    Untrusted lossless AST (outside the Lean TCB). Downstream certificates built
    from TermIR carry explicit tiers: ``lean-proved``, ``egraph-proved``,
    ``interval-proved``, or ``numerically-tested``.
"""

from __future__ import annotations

import importlib

_SUBMODULE_EXPORTS: dict[str, tuple[str, ...]] = {
    "lanky.ir.errors": (
        "MixedDomains",
        "NamedNumber",
        "NumbersOnly",
        "PlainMistake",
        "Polarity",
        "ReadTooEarly",
        "SymbolicBoolError",
        "Undecided",
        "UndefinedValue",
        "UnknownName",
        "UnknownVariableError",
        "UnorderedComplex",
        "UnsupportedExpressionError",
        "as_term",
        "closed_truth",
        "conjoin",
        "disjoin",
        "exact_reading",
        "is_totalized",
        "totalized",
    ),
    "lanky.ir.eval": (
        "LankyEvaluationMapper",
        "OpenPoint",
        "binder_assignments",
        "compile_eval",
        "count_walk_points",
        "counted_points",
        "evaluate",
        "truth_value",
    ),
    "lanky.ir.nodes": (
        "ELEMENTARY_FUNCTIONS",
        "Abs",
        "Add",
        "BitwiseXor",
        "Call",
        "Comparison",
        "Dim",
        "Elementary",
        "Exists",
        "ExprTerm",
        "Extremum",
        "FloorDiv",
        "Forall",
        "HasSum",
        "LeftShift",
        "LogicalAnd",
        "LogicalNot",
        "LogicalOr",
        "MixedPartial",
        "OpKind",
        "OpaqueCall",
        "OpaqueFunction",
        "Power",
        "Product",
        "PropTerm",
        "Quotient",
        "Remainder",
        "RightShift",
        "Subscript",
        "Sum",
        "Term",
        "TermKey",
        "Var",
        "dims",
        "init_args",
        "lift",
        "opaque",
    ),
    "lanky.ir.ops": (
        "CodeReads",
        "PropositionMixin",
        "SymbolicMixin",
        "asking_proof_questions",
        "code_reads",
    ),
    "lanky.ir.pretty": (
        "conjuncts",
        "free_names",
        "free_variables",
        "render",
        "sort_free_names",
        "structurally_equal",
    ),
    "lanky.ir.scope": (
        "EVALUATED_BUILTINS",
        "BuiltinName",
        "Scope",
        "evaluate_annotations",
    ),
    "lanky.ir.trace": (
        "BUILTIN_OVERRIDES",
        "abs_",
        "asked_by_if_clause",
        "binders",
        "concrete_sorts",
        "conj",
        "current_trace",
        "elementary_value",
        "exists",
        "exp",
        "forall",
        "has_sum",
        "imag",
        "literal_binders",
        "log",
        "max_",
        "min_",
        "mixed_partial",
        "reading_annotation",
        "real",
        "rerunning",
        "sort_points",
        "sqrt",
        "sum_",
    ),
}

_EXPORTS: dict[str, str] = {
    name: mod_name for mod_name, names in _SUBMODULE_EXPORTS.items() for name in names
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> object:
    mod_name = _EXPORTS.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(mod_name), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
