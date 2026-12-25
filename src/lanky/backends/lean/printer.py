"""Printing lanky terms as Lean 4 source (core Lean and Mathlib dialects).

Statements are printed under the integer reading matching Python's semantics:
``Nat`` and ``Fin[n]`` variables print as ``Int`` with bound hypotheses, ``//``
and ``%`` print as ``Int.fdiv``/``Int.fmod`` (or ``/`` and ``%`` for positive
literal divisors so ``omega`` sees them), and families print as total functions
whose applications are checked in-bounds (:func:`check_applications`).

With ``mathlib=True``, ``Real``/``Complex`` (``ℝ``/``ℂ``), field division,
``abs``/``‖·‖``, ``exp``/``log``/``sqrt``/parts, finite sums (``Finset.Ico``),
``MixedPartial``, and ``HasSum`` are printed, with complex branch-cut side
conditions (:attr:`LeanStatement.side_conditions`) where needed.
"""

from __future__ import annotations

import functools
import os
import re
from collections.abc import Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

import pymbolic.primitives as prim
from pymbolic import expr_dataclass

from lanky._term_ops import (
    CONSTANT_KEY as _CONSTANT,
)
from lanky._term_ops import (
    affine_int,
    is_positive_literal,
)
from lanky._term_ops import (
    fresh_name as _fresh,
)
from lanky._term_ops import (
    parens as _parens,
)
from lanky.audit import audit_lines
from lanky.prelude import FinType, FnType, Refined, Sort, SumType
from lanky.terms import (
    Abs,
    Add,
    BuiltinName,
    Call,
    Comparison,
    Dim,
    Elementary,
    Exists,
    Extremum,
    FloorDiv,
    Forall,
    HasSum,
    LogicalAnd,
    LogicalNot,
    LogicalOr,
    MixedPartial,
    OpaqueCall,
    Power,
    Product,
    Quotient,
    Remainder,
    Subscript,
    Sum,
    Var,
    conjuncts,
    free_names,
    free_variables,
    init_args,
    render,
    structurally_equal,
)

__all__ = [
    "COMBINATION_NORM",
    "ELABORATION_OPTIONS",
    "ROOT_NAMES",
    "LeanStatement",
    "UnsupportedTerm",
    "check_applications",
    "claim_statement",
    "combination_norm",
    "default_proof_cache_dir",
    "dialect",
    "domain_guards",
    "elementary_arguments",
    "exponential_laws",
    "global_name",
    "hypothesis_names",
    "is_natural",
    "is_plain_number",
    "lean_identifier",
    "lean_type",
    "number_type",
    "print_lean",
    "proof_exponents",
    "render_prop",
    "render_term",
    "statement_of",
    "sum_scripts",
]


_MATHLIB: ContextVar[bool] = ContextVar("lanky_lean_mathlib", default=False)


@contextmanager
def dialect(mathlib: bool | None) -> Iterator[None]:
    """Print in the Mathlib dialect, or in core Lean's, for the duration.

    ``None`` keeps whichever dialect is currently active.
    """
    if mathlib is None:
        yield
        return
    token = _MATHLIB.set(bool(mathlib))
    try:
        yield
    finally:
        _MATHLIB.reset(token)


def _in_mathlib() -> bool:
    return _MATHLIB.get()


#: Root names of core Lean and Mathlib written unqualified by the printer/tactics.
ROOT_NAMES = frozenset(
    {
        "Bool",
        "Complex",
        "False",
        "Finset",
        "Int",
        "Lanky",
        "Nat",
        "Real",
        "True",
        "starRingEnd",
    }
)

_SHADOWED: ContextVar[frozenset[str]] = ContextVar("lanky_lean_shadowed", default=frozenset())


@contextmanager
def _shadowing(names: Collection[str]) -> Iterator[None]:
    token = _SHADOWED.set(frozenset(names))
    try:
        yield
    finally:
        _SHADOWED.reset(token)


def global_name(name: str, shadowed: Collection[str] | None = None) -> str:
    """Lean source for a root declaration, prefixed with ``_root_.`` when shadowed."""
    if shadowed is None:
        shadowed = _SHADOWED.get()
    if not shadowed:
        return name
    return f"_root_.{name}" if name.split(".", 1)[0] in shadowed else name


def _shadowed_roots(term: Any) -> frozenset[str]:
    return frozenset(_mentioned(term)) & ROOT_NAMES


class UnsupportedTerm(NotImplementedError):
    """Raised for a term the active Lean dialect cannot faithfully express."""


# {{{ precedences, as Lean has them

_QUANT = 10
_ARROW = 20
_OR = 30
_AND = 35
_NOT = 40
_CMP = 50
_ADD = 65
_MUL = 70
_POW = 75
_APP = 1024
_ATOM = 2048

# }}}


# {{{ names and single-pass term analysis

#: Lean v4.29.1, v4.33.0-rc1, and pinned Mathlib reserved identifier tokens.
_KEYWORDS = frozenset(
    """
    Prop Sort StateRefT Type _ abbrev add_decl_doc assert_not_exists
    assert_not_imported at attribute axiom bif binder_predicate break builtin_dsimproc
    builtin_dsimproc_decl builtin_grind_propagator builtin_initialize builtin_simproc
    builtin_simproc_decl by by_elab calc catch class coinductive coinductive_fixpoint
    continue dbg_trace declare_bitwise_int_theorems declare_bitwise_uint_theorems
    declare_command_config_elab declare_config_elab declare_config_getter
    declare_eval_bin declare_eval_bin_bitwise declare_eval_bin_bool_pred
    declare_int_theorems declare_simp_like_tactic declare_sint_simprocs
    declare_syntax_cat declare_uint_simprocs declare_uint_theorems decreasing_by def
    deriving do docs_to_verso dsimproc dsimproc_decl elab elab_rules elab_stx_quot else
    end eval_prec eval_prio example exists export extends finally for forall from fun
    generalizing grind_annotated grind_pattern grind_propagator have haveI hiding if
    import in include include_str inductive inductive_fixpoint inferInstanceAs infix
    infixl infixr init_grind_norm init_quot initialize instance leading_parser let letI
    let_delayed let_expr let_fun let_tmp local logNamedError logNamedErrorAt
    logNamedWarning logNamedWarningAt macro macro_rules match match_expr matches
    max_prec meta mod_cast mut mutual namespace nat_lit no_index nofun nomatch
    noncomputable nonrec norm_cast_add_elim notation omit opaque open partial
    partial_fixpoint postfix prefix private protected public recommended_spelling
    register_builtin_option register_error_explanation register_grind_attr
    register_label_attr register_linter_set register_option register_parser_alias
    register_simp_attr register_tactic_tag renaming repeat reprove return run_cmd
    run_elab run_meta scoped seal section set_library_suggestions set_option show
    show_panel_widgets show_term show_term_elab simproc simproc_decl sorry structure
    suffices syntax tactic_alt tactic_extension tactic_name tactic_tag termination_by
    test_extern then theorem throwError throwErrorAt throwNamedError throwNamedErrorAt
    trailing_parser try unif_hint universe unless unsafe unseal until using variable
    where while with with_annotate_term with_weak_namespace without_expected_type

    builtin_cbv_simproc builtin_cbv_simproc_decl cbv_eval cbv_simproc cbv_simproc_decl
    declare_command_config_elab_legacy declare_config_elab_legacy declare_core_config_elab
    declare_term_config_elab def_eval_config_item deprecated_syntax idbg
    register_sym_dsimp register_sym_simp register_sym_simp_attr unlock_limits

    GL PiType add_aesop_rules alias assert_no_sorry assumeInstancesCommuteDummy
    declare_aesop_rule_sets deprecate deprecated_module distTriang erase_aesop_rules
    extend_docs from_lrat guard_min_heartbeats initialize_simps_projections
    insert_to_additive_translation irreducible_def kerodon lemma let_impl_detail
    library_note library_note2 lrat_proof mk_iff_of_inductive_prop name_poly_vars
    nosimp notation3 over proof_wanted recall register_hint says stacks sudo
    suppress_compilation to to_dual_insert_cast to_dual_insert_cast_fun unset_option
    unsuppress_compilation variables whatsnew
    """.split()
)

_PLAIN_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

_VAR_TYPES = frozenset((Var, Dim, BuiltinName, prim.Variable))
_LEAF_SCALARS = frozenset((int, float, bool, str, Fraction, complex, type(None)))
_CHILDREN_TYPES = frozenset((
    Add, Product, LogicalAnd, LogicalOr,
    prim.Sum, prim.Product, prim.LogicalAnd, prim.LogicalOr,
))
_BIN_CMP_TYPES = frozenset((Comparison, prim.Comparison))
_BIN_NUMDEN_TYPES = frozenset((
    FloorDiv, Remainder, Quotient, prim.FloorDiv, prim.Remainder, prim.Quotient,
))
_POWER_TYPES = frozenset((Power, prim.Power))
_CALL_TYPES = frozenset((Call, prim.Call))
_SUBSCRIPT_TYPES = frozenset((Subscript, prim.Subscript))
_APP_TYPES = frozenset((Call, prim.Call, Subscript, prim.Subscript))
_NOT_TYPES = frozenset((LogicalNot, prim.LogicalNot))
_QUANT_TYPES = frozenset((Forall, Exists, Sum))
_PROP_TYPES = frozenset((
    Comparison, prim.Comparison, LogicalAnd, LogicalOr, LogicalNot,
    prim.LogicalAnd, prim.LogicalOr, prim.LogicalNot, Forall, Exists, HasSum,
))
_ZERO_FORM: dict[str, int] = {_CONSTANT: 0}

_CANONICAL_TYPES: dict[type, type] = {
    Var: Var,
    Dim: Dim,
    BuiltinName: BuiltinName,
    prim.Variable: prim.Variable,
    int: int,
    float: float,
    bool: bool,
    str: str,
    Fraction: Fraction,
    complex: complex,
    type(None): type(None),
    tuple: tuple,
    list: list,
    set: set,
    frozenset: frozenset,
    dict: dict,
    Add: Add,
    prim.Sum: prim.Sum,
    Product: Product,
    prim.Product: prim.Product,
    Comparison: Comparison,
    prim.Comparison: prim.Comparison,
    Subscript: Subscript,
    prim.Subscript: prim.Subscript,
    Call: Call,
    prim.Call: prim.Call,
    FloorDiv: FloorDiv,
    prim.FloorDiv: prim.FloorDiv,
    Remainder: Remainder,
    prim.Remainder: prim.Remainder,
    Quotient: Quotient,
    prim.Quotient: prim.Quotient,
    Power: Power,
    prim.Power: prim.Power,
    LogicalAnd: LogicalAnd,
    prim.LogicalAnd: prim.LogicalAnd,
    LogicalOr: LogicalOr,
    prim.LogicalOr: prim.LogicalOr,
    LogicalNot: LogicalNot,
    prim.LogicalNot: prim.LogicalNot,
    Forall: Forall,
    Exists: Exists,
    Sum: Sum,
    Abs: Abs,
    Elementary: Elementary,
    Extremum: Extremum,
    OpaqueCall: OpaqueCall,
    MixedPartial: MixedPartial,
    HasSum: HasSum,
}


def _node_type(expr: Any) -> type:
    """Canonical lanky/pymbolic class for ``expr``, resolving plugin subclasses once."""
    t = type(expr)
    known = _CANONICAL_TYPES.get(t)
    if known is not None:
        return known
    for base in t.__mro__[1:]:
        known = _CANONICAL_TYPES.get(base)
        if known is not None:
            _CANONICAL_TYPES[t] = known
            return known
    _CANONICAL_TYPES[t] = t
    return t


def _unrefined(sort: Any) -> Any:
    while type(sort) is Refined:
        sort = sort.base
    return sort


def _spine(expr: Any) -> tuple[str, tuple[Any, ...]] | None:
    arguments: tuple[Any, ...] = ()
    node = expr
    while True:
        t = type(node)
        if t is Subscript or t is prim.Subscript:
            idx = node.index
            arguments = (*(idx if type(idx) is tuple else (idx,)), *arguments)
            node = node.aggregate
        elif t is Call or t is prim.Call:
            arguments = (*node.parameters, *arguments)
            node = node.function
        elif isinstance(node, prim.Call):
            arguments = (*node.parameters, *arguments)
            node = node.function
        elif isinstance(node, prim.Subscript):
            idx = node.index
            arguments = (*(idx if type(idx) is tuple else (idx,)), *arguments)
            node = node.aggregate
        else:
            break
    if node is expr or not arguments:
        return None
    if type(node) in _VAR_TYPES or isinstance(node, prim.Variable):
        return node.name, arguments
    return None
_CUT_FUNCTIONS = {
    "log": ("logarithm", "the non-positive real axis"),
    "sqrt": ("square root", "the negative real axis"),
}


@functools.lru_cache(maxsize=4096)
def lean_identifier(name: str) -> str:
    """Lean source for ``name``, quoting reserved keywords and non-ASCII names.

    Raises:
        UnsupportedTerm: For an empty name, one containing ``«``/``»``, or a
            non-printable name.
    """
    if _PLAIN_NAME.fullmatch(name) and name not in _KEYWORDS:
        return name
    if not name or "«" in name or "»" in name or not name.isprintable():
        raise UnsupportedTerm(f"the name {name!r} cannot be written as a Lean identifier")
    return f"«{name}»"


def _analyze(term: Any) -> tuple[set[str], set[str], bool, bool]:
    """Single-pass AST scan returning ``(mentioned, free, has_opaque, has_cut_elementary)``."""
    mentioned: set[str] = set()
    free: set[str] = set()
    bound: dict[str, int] = {}
    has_opaque = False
    has_cut = False

    def walk_sort(sort: Any, own: str | None) -> None:
        t = type(sort)
        if t is Sort:
            return
        if t is FinType:
            walk(sort.bound)
            return
        if t is FnType:
            walk_sort(sort.domain, None)
            walk_sort(sort.codomain, None)
            return
        if t is Refined:
            walk_sort(sort.base, own)
            if own is not None:
                bound[own] = bound.get(own, 0) + 1
            for prop in sort.props:
                walk(prop)
            if own is not None:
                bound[own] -= 1
            return
        if t is SumType:
            for piece in sort.pieces:
                walk_sort(piece, own)
            return
        if isinstance(sort, prim.ExpressionNode):
            walk(sort)

    def walk(node: Any) -> None:
        nonlocal has_opaque, has_cut
        t = _node_type(node)
        if t is Var or t is prim.Variable:
            name = node.name
            mentioned.add(name)
            if not bound.get(name):
                free.add(name)
            return
        if t is int:
            return
        if t in _SUBSCRIPT_TYPES:
            walk(node.aggregate)
            idx = node.index
            if type(idx) is tuple:
                for item in idx:
                    walk(item)
            else:
                walk(idx)
            return
        if t in _CHILDREN_TYPES:
            for child in node.children:
                walk(child)
            return
        if t in _LEAF_SCALARS:
            return
        if t in _VAR_TYPES:
            name = node.name
            mentioned.add(name)
            if not bound.get(name):
                free.add(name)
            return
        if t in _BIN_CMP_TYPES:
            walk(node.left)
            walk(node.right)
            return
        if t in _CALL_TYPES:
            walk(node.function)
            for arg in node.parameters:
                walk(arg)
            return
        if t in _BIN_NUMDEN_TYPES:
            walk(node.numerator)
            walk(node.denominator)
            return
        if t in _POWER_TYPES:
            walk(node.base)
            walk(node.exponent)
            return
        if t in _QUANT_TYPES:
            binders = node.binders
            for var, domain in binders:
                mentioned.add(var.name)
                walk_sort(domain, var.name)
                bound[var.name] = bound.get(var.name, 0) + 1
            walk(node.body)
            if node.guard is not None:
                walk(node.guard)
            for var, _ in binders:
                bound[var.name] -= 1
            return
        if t in _NOT_TYPES:
            walk(node.child)
            return
        if t is Abs:
            walk(node.operand)
            return
        if t is Elementary:
            if node.function in _CUT_FUNCTIONS:
                has_cut = True
            walk(node.argument)
            return
        if t is Extremum:
            for arg in node.arguments:
                walk(arg)
            return
        if t is OpaqueCall:
            has_opaque = has_opaque or node.symbol.lean_name is None
            for arg in node.arguments:
                walk(arg)
            return
        if t is MixedPartial:
            vname = node.variable.name
            mentioned.add(vname)
            walk(node.point)
            walk(node.x_order)
            walk(node.y_order)
            bound[vname] = bound.get(vname, 0) + 1
            walk(node.body)
            bound[vname] -= 1
            return
        if t is HasSum:
            walk(node.series)
            walk(node.limit)
            return
        if t is _OffTheCut:
            walk(node.argument)
            return
        if t is tuple or t is list or t is set or t is frozenset:
            for item in node:
                walk(item)
            return
        if t is dict:
            for key, val in node.items():
                walk(key)
                walk(val)
            return
        if isinstance(node, prim.Variable):
            name = node.name
            mentioned.add(name)
            if not bound.get(name):
                free.add(name)
            return
        if isinstance(node, prim.ExpressionNode):
            for child in init_args(node):
                walk(child)
            return
        if isinstance(node, FinType | FnType | Refined | SumType):
            walk_sort(node, None)

    walk(term)
    return mentioned, free, has_opaque, has_cut


def _mentioned(term: Any) -> set[str]:
    """Every name ``term`` mentions, free or bound, in a body, guard, or domain."""
    return _analyze(term)[0]


def _hypothesis_name(index: int, taken: set[str]) -> str:
    """Return ``h{index}`` (or ``h{index}_1``, ...) disjoint from ``taken``, adding it."""
    stem = name = f"h{index}"
    suffix = 1
    while name in taken:
        name = f"{stem}_{suffix}"
        suffix += 1
    taken.add(name)
    return name


# }}}


# {{{ sorts and types

_SORT_NAMES = {"Nat": "Int", "Int": "Int", "Bool": "Bool", "Prop": "Prop"}
_MATHLIB_SORT_NAMES = {"Real": "ℝ", "Complex": "ℂ"}
_NUMBER_KINDS = ("Int", "Real", "Complex")
_KIND_RANK = {"Int": 0, "Real": 1, "Complex": 2}
_FIELDS = {"Int": "ℝ", "Real": "ℝ", "Complex": "ℂ"}
_Types = Mapping[str, Any]


def lean_type(obj: Any, mathlib: bool | None = None) -> str:
    """The Lean type of a variable of a lanky type."""
    with dialect(mathlib):
        return _lean_type(obj)


def _lean_type(obj: Any) -> str:
    t = type(obj)
    if t is Sort:
        name = _SORT_NAMES.get(obj.name)
        if name is None and _in_mathlib():
            name = _MATHLIB_SORT_NAMES.get(obj.name)
        if name is None:
            raise UnsupportedTerm(
                f"the sort {obj.name} has no core-Lean counterpart (Real needs Mathlib)"
            )
        return global_name(name) if name in ROOT_NAMES else name
    if t is FinType:
        return global_name("Int")
    if t is FnType:
        domain = _lean_type(obj.domain)
        if isinstance(_unrefined(obj.domain), FnType):
            domain = f"({domain})"
        return f"{domain} → {_value_type(obj.codomain)}"
    if t is Refined:
        return _lean_type(obj.base)
    if isinstance(obj, Refined):
        return _lean_type(obj.base)
    # A plugin's own kind of Sort, Fin or Fn may mean more than its base says.
    raise UnsupportedTerm(f"cannot print the type {obj!r} in Lean")


def is_natural(obj: Any) -> bool:
    """Whether ``obj`` is ``Nat``, ``Fin[n]``, or a refinement of either."""
    base = _unrefined(obj)
    t = type(base)
    return t is FinType or (t is Sort and base.name == "Nat") or isinstance(base, FinType)


def _value_type(obj: Any) -> str:
    return global_name("Nat") if is_natural(obj) else _lean_type(obj)


def _scalar_bounds(domain: Any) -> tuple[Any, Any]:
    base = _unrefined(domain)
    if type(base) is FinType:
        return 0, base.bound - 1
    if type(base) is Sort and base.name == "Nat":
        return 0, None
    return None, None


def domain_guards(
    var: Var, domain: Any, types: _Types | None = None, mathlib: bool | None = None
) -> list[str]:
    """The propositions a binder's domain imposes on its variable."""
    with dialect(mathlib):
        return _domain_guards(var, domain, types or {})


def _domain_guards(
    var: Var, domain: Any, types: _Types, outer: int = _ARROW + 1
) -> list[str]:
    t = type(domain)
    if t is Sort:
        if domain.name == "Nat":
            return [f"0 ≤ {lean_identifier(var.name)}"]
        return []
    if t is FinType:
        if _in_mathlib():
            _require_integer_bound(domain, types)
        name = lean_identifier(var.name)
        return [f"0 ≤ {name}", f"{name} < {_render(domain.bound, _CMP + 1, types)}"]
    if t is Refined:
        inner = {**types, var.name: domain}
        return _domain_guards(var, domain.base, types, outer) + [
            _render_prop(p, outer, inner) for p in domain.props
        ]
    return []


# }}}


# {{{ expressions

_RELATIONS = {
    "==": "=",
    "!=": "≠",
    "<": "<",
    "<=": "≤",
    ">": ">",
    ">=": "≥",
}


def _integral(value: Any) -> Any:
    """Convert an integral ``Fraction`` to ``int``; leave everything else unchanged."""
    if type(value) is int:
        return value
    if type(value) is Fraction and value.denominator == 1:
        return int(value)
    return value


def _render_number(value: Any) -> str:
    t = type(value)
    if t is int:
        return str(value)
    if t is bool:
        return "true" if value else "false"
    if _in_mathlib() and t in (Fraction, float, complex):
        return _field_literal(value)
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if _in_mathlib() and isinstance(value, Fraction | float | complex):
        return _field_literal(value)
    if isinstance(value, Fraction):
        if value.denominator == 1:
            return str(value.numerator)
        raise UnsupportedTerm(
            f"the rational literal {value} needs a field, which is Mathlib"
        )
    if isinstance(value, float):
        raise UnsupportedTerm(
            f"the floating-point literal {value} has no core-Lean sort (Real needs Mathlib)"
        )
    raise UnsupportedTerm(f"cannot print the literal {value!r} in Lean")


def _rational_text(value: Fraction) -> str:
    if value.denominator == 1:
        return str(value.numerator)
    return f"{value.numerator} / {value.denominator}"


def _exact(value: float) -> Fraction:
    if value != value or value in (float("inf"), float("-inf")):
        raise UnsupportedTerm(f"the floating-point value {value} is not a real number")
    return Fraction(value)


def _field_literal(value: Fraction | float | complex) -> str:
    if isinstance(value, complex):
        real, imaginary = _exact(value.real), _exact(value.imag)
        sign = "-" if imaginary < 0 else "+"
        return (
            f"({_rational_text(real)} {sign} {_rational_text(abs(imaginary))} "
            f"* {global_name('Complex.I')} : ℂ)"
        )
    if isinstance(value, float):
        value = _exact(value)
    return f"({_rational_text(value)} : ℝ)"


def _negated(child: Any) -> tuple[bool, Any] | None:
    """Recognize ``(-1) * x`` or a negative integer literal for subtraction printing."""
    child = _integral(child)
    t = type(child)
    if t is int:
        return (True, -child) if child < 0 else None
    if t is Product or isinstance(child, prim.Product):
        if child.children:
            first = _integral(child.children[0])
            if type(first) is int and first == -1:
                rest = child.children[1:]
                return (True, rest[0] if len(rest) == 1 else prim.Product(rest))
    elif isinstance(child, int) and not isinstance(child, bool) and child < 0:
        return True, -child
    return None


def _render_sum(expr: prim.Sum, types: _Types) -> str:
    parts = []
    for position, child in enumerate(expr.children):
        negation = _negated(child)
        if negation is None:
            text = _render(child, _ADD, types)
            parts.append(text if position == 0 else f" + {text}")
        else:
            text = _render(negation[1], _MUL, types)
            parts.append(f"-{text}" if position == 0 else f" - {text}")
    return "".join(parts)


def _is_positive_literal(expr: Any) -> bool:
    return is_positive_literal(expr, integer_only=True)


def _render_division(expr: prim.FloorDiv | prim.Remainder, outer: int, types: _Types) -> str:
    floor = isinstance(expr, prim.FloorDiv)
    in_mathlib = _in_mathlib()
    if in_mathlib:
        _require_integers(expr, types)
    if _is_positive_literal(expr.denominator):
        symbol = "/" if floor else "%"
        text = (
            f"{_render(expr.numerator, _MUL, types)} {symbol} "
            f"{_render(expr.denominator, _MUL + 1, types)}"
        )
        if in_mathlib:
            return f"({text} : ℤ)"
        return _parens(text, _MUL, outer)
    function = global_name("Int.fdiv" if floor else "Int.fmod")
    text = (
        f"{function} {_render(expr.numerator, _ATOM, types)} "
        f"{_render(expr.denominator, _ATOM, types)}"
    )
    return _parens(text, _APP, outer)


def _application_type(expr: Any, types: _Types) -> Any:
    found = _spine(expr)
    if found is None:
        return None
    name, arguments = found
    current = types.get(name)
    if current is None:
        return None
    for _ in arguments:
        base = _unrefined(current)
        if type(base) is not FnType:
            return None
        current = base.codomain
    return current


def _application_text(expr: prim.Call | prim.Subscript, types: _Types) -> str:
    if isinstance(expr, prim.Call):
        head, arguments = expr.function, tuple(expr.parameters)
    else:
        head = expr.aggregate
        arguments = expr.index if type(expr.index) is tuple else (expr.index,)
    args = " ".join(_render(arg, _ATOM, types) for arg in arguments)
    return f"{_render(head, _APP, types)} {args}"


def _render_exponent(expr: Any, types: _Types) -> str:
    expr = _integral(expr)
    if type(expr) is int and expr >= 0:
        return str(expr)
    if isinstance(expr, int) and not isinstance(expr, bool) and expr >= 0:
        return str(expr)
    if isinstance(expr, prim.Variable) and is_natural(types.get(expr.name)):
        return f"{lean_identifier(expr.name)}.toNat"
    if isinstance(expr, prim.Call | prim.Subscript) and is_natural(_application_type(expr, types)):
        return _application_text(expr, types)
    form = _affine(expr)
    if (
        form is not None
        and all(coefficient >= 0 for coefficient in form.values())
        and all(is_natural(types.get(name)) for name in _names_of(expr))
    ):
        value = _render(expr, _QUANT, types)
        if _closed_arithmetic(expr):
            value = f"{value} : {global_name('Int')}"
        return f"({value}).toNat"
    shown_natural = _PROOF_EXPONENTS.get()
    if shown_natural is not None and shown_natural(expr):
        return f"({_render(expr, _QUANT, types)}).toNat"
    raise UnsupportedTerm(
        f"the exponent {render(expr)} is not known to be natural: Lean's ^ on Int "
        "takes a Nat, and a negative exponent is a float in Python"
    )


_PROOF_EXPONENTS: ContextVar[Any] = ContextVar("lanky_lean_proof_exponents", default=None)


@contextmanager
def proof_exponents(shown_natural: Any) -> Iterator[None]:
    """Print an exponent ``shown_natural`` says is natural as ``(e).toNat``, inside a step."""
    token = _PROOF_EXPONENTS.set(shown_natural)
    try:
        yield
    finally:
        _PROOF_EXPONENTS.reset(token)


def _render_base(expr: Any, types: _Types) -> str:
    expr = _integral(expr)
    if (type(expr) is int) or (isinstance(expr, int) and not isinstance(expr, bool)):
        return f"({expr} : {global_name('Int')})"
    if _closed_arithmetic(expr):
        return f"({_render(expr, _QUANT, types)} : {global_name('Int')})"
    return _render(expr, _POW + 1, types)


# {{{ the Mathlib dialect: kinds of number, and what only it prints


def _sort_kind(obj: Any) -> str:
    base = _unrefined(obj)
    if type(base) is Sort:
        name = base.name
        if name in ("Real", "Complex"):
            return name
        if name in ("Bool", "Prop"):
            return "Prop"
    return "Int"


def _widest_pair(a: str, b: str) -> str:
    ra = _KIND_RANK.get(a, -1)
    rb = _KIND_RANK.get(b, -1)
    if ra < 0 and rb < 0:
        return "Int"
    return a if ra >= rb else b


def _kind(expr: Any, types: _Types) -> str:
    """Numeric kind of ``expr`` (``Int``, ``Real``, ``Complex``, or ``Prop``)."""
    t = _node_type(expr)
    if t is int:
        return "Int"
    if t is Var or t is prim.Variable or t is Dim or t is BuiltinName:
        return _sort_kind(types.get(expr.name))
    if t is Subscript or t is Call or t is prim.Subscript or t is prim.Call:
        return _sort_kind(_application_type(expr, types))
    if t is Add or t is Product or t is prim.Sum or t is prim.Product:
        best = -1
        best_kind = "Int"
        for child in expr.children:
            k = _kind(child, types)
            r = _KIND_RANK.get(k, -1)
            if r > best:
                best = r
                best_kind = k
                if best == 2:
                    return "Complex"
        return best_kind
    if t is FloorDiv or t is Remainder or t is prim.FloorDiv or t is prim.Remainder:
        return "Int"
    if t is Power or t is prim.Power:
        k = _kind(expr.base, types)
        return k if k in _KIND_RANK else "Int"
    if t is Quotient or t is prim.Quotient:
        inner_k = _widest_pair(_kind(expr.numerator, types), _kind(expr.denominator, types))
        return _widest_pair("Real", inner_k)
    if t is float:
        return "Real"
    if t is Fraction:
        return "Int" if expr.denominator == 1 else "Real"
    if t is complex:
        return "Complex"
    if t is bool:
        return "Prop"
    if t in _PROP_TYPES or t is _OffTheCut:
        return "Prop"
    if t is Sum:
        inner = dict(types)
        for var, domain in expr.binders:
            inner[var.name] = domain
        return _kind(expr.body, inner)
    if t is Abs:
        return "Int" if _kind(expr.operand, types) == "Int" else "Real"
    if t is Elementary:
        argument = _kind(expr.argument, types)
        if expr.function in _PARTS:
            return argument if (expr.function == "conj" or argument != "Complex") else "Real"
        return "Complex" if argument == "Complex" else "Real"
    if t is Extremum:
        best = -1
        best_kind = "Int"
        for arg in expr.arguments:
            k = _kind(arg, types)
            r = _KIND_RANK.get(k, -1)
            if r > best:
                best, best_kind = r, k
        return best_kind
    if t is OpaqueCall:
        return _sort_kind(expr.symbol.signature.entries)
    if t is MixedPartial:
        return "Real"
    if isinstance(expr, prim.Variable):
        return _sort_kind(types.get(expr.name))
    if isinstance(expr, prim.Call | prim.Subscript):
        return _sort_kind(_application_type(expr, types))
    if isinstance(expr, int):
        return "Int"
    if isinstance(expr, Fraction | float):
        return "Int" if isinstance(expr, Fraction) and expr.denominator == 1 else "Real"
    if isinstance(expr, complex):
        return "Complex"
    return "Int"


def _require_integers(expr: prim.FloorDiv | prim.Remainder, types: _Types) -> None:
    for operand in (expr.numerator, expr.denominator):
        kind = _kind(operand, types)
        if kind != "Int":
            raise UnsupportedTerm(
                f"{render(expr)} is floor division or a remainder of a {kind} "
                f"operand ({render(operand)}), which Python computes in floating "
                "point and Lean's Int.fdiv and Int.fmod do not take"
            )


def _require_integer_bound(domain: FinType, types: _Types) -> None:
    kind = _kind(domain.bound, types)
    if kind != "Int":
        raise UnsupportedTerm(
            f"{domain} has a {kind} bound, which Python truncates to an integer "
            "and Lean would compare the index with as it stands"
        )


def _render_quotient(expr: prim.Quotient, outer: int, types: _Types) -> str:
    kind = _widest_pair(_kind(expr.numerator, types), _kind(expr.denominator, types))
    text = (
        f"({_render(expr.numerator, _QUANT, types)} : {_FIELDS[kind]}) / "
        f"{_render(expr.denominator, _MUL + 1, types)}"
    )
    return _parens(text, _MUL, outer)


def _render_abs(expr: Abs, types: _Types) -> str:
    inner = _render(expr.operand, _QUANT, types)
    if _closed_arithmetic(expr.operand):
        return f"|({inner} : ℤ)|"
    if _kind(expr.operand, types) == "Complex":
        return f"‖{inner}‖"
    if "|" in inner:
        inner = f"({inner})"
    return f"|{inner}|"


def _render_extremum(expr: Extremum, outer: int, types: _Types) -> str:
    if expr.function not in ("max", "min") or len(expr.arguments) < 2:
        raise UnsupportedTerm(f"{render(expr)} is no max or min of two or more values")
    if any(_kind(argument, types) == "Complex" for argument in expr.arguments):
        raise UnsupportedTerm(
            f"{render(expr)} compares complex numbers, which have no order, as in Python"
        )
    first, *rest = expr.arguments
    text = _render(first, _ATOM, types)
    for index, argument in enumerate(rest):
        text = f"{expr.function} {text} {_render(argument, _ATOM, types)}"
        if index < len(rest) - 1:
            text = f"({text})"
    return _parens(text, _APP, outer)


_ELEMENTARY = {
    "exp": ("Real.exp", "Complex.exp"),
    "log": ("Real.log", "Complex.log"),
    "sqrt": ("Real.sqrt", "Complex.sqrt"),
}

_PARTS = {
    "real": "Complex.re",
    "imag": "Complex.im",
    "conj": "starRingEnd",
}


def _render_elementary(expr: Elementary, outer: int, types: _Types) -> str:
    if expr.function in _PARTS:
        return _render_part(expr, outer, types)
    if expr.function not in _ELEMENTARY:
        raise UnsupportedTerm(
            f"{render(expr)} applies {expr.function!r}, which lanky does not print"
        )
    real, complex_ = _ELEMENTARY[expr.function]
    is_complex = _kind(expr.argument, types) == "Complex"
    if _exp_of_complex_log(expr, types):
        argument = expr.argument.argument
        if not isinstance(argument, complex) or argument != 0:
            logged = f"{global_name('Complex.log')} {_render(argument, _ATOM, types)}"
            return _parens(f"{global_name('Complex.exp')} ({logged})", _APP, outer)
    if is_complex and _literal_on_the_cut(expr.function, expr.argument):
        kind, axis = _CUT_FUNCTIONS[expr.function]
        raise UnsupportedTerm(
            f"{render(expr)} is a complex {kind} on its branch cut, {axis}, where "
            "Python and Lean do not agree: cmath picks a side of the cut by the "
            "sign of a zero imaginary part, or has no value at all, and Lean's "
            "complex numbers have no signed zero"
        )
    name = complex_ if is_complex else real
    return _parens(f"{global_name(name)} {_render(expr.argument, _ATOM, types)}", _APP, outer)


def _render_defined(expr: OpaqueCall, outer: int, types: _Types) -> str:
    name = global_name(expr.symbol.lean_name)
    if not expr.arguments:
        return name
    if any(_kind(argument, types) not in ("Int", "Real") for argument in expr.arguments):
        raise UnsupportedTerm(f"{render(expr)}: {expr.symbol.name} takes real numbers")
    given = " ".join(_render(argument, _ATOM, types) for argument in expr.arguments)
    return _parens(f"{name} {given}", _APP, outer)


def _render_part(expr: Elementary, outer: int, types: _Types) -> str:
    kind = _kind(expr.argument, types)
    argument = expr.argument
    family = isinstance(argument, prim.Variable) and isinstance(
        _unrefined(types.get(argument.name)), FnType
    )
    if kind not in _NUMBER_KINDS or family:
        raise UnsupportedTerm(
            f"{render(expr)} takes a part of {render(argument)}, which is not a "
            "number; Python's real, imag and conj take numbers only"
        )
    if kind != "Complex":
        if expr.function == "imag":
            return f"(0 : {'ℤ' if kind == 'Int' else 'ℝ'})"
        return _render(expr.argument, outer, types)
    rendered = _render(expr.argument, _ATOM, types)
    if expr.function == "conj":
        return _parens(f"({global_name('starRingEnd')} ℂ) {rendered}", _APP, outer)
    return _parens(f"{global_name(_PARTS[expr.function])} {rendered}", _APP, outer)


def _exp_of_complex_log(expr: Elementary, types: _Types) -> bool:
    return (
        expr.function == "exp"
        and isinstance(expr.argument, Elementary)
        and expr.argument.function == "log"
        and _kind(expr.argument.argument, types) == "Complex"
    )


def _literal_on_the_cut(function: str, argument: Any) -> bool:
    if function not in _CUT_FUNCTIONS or not isinstance(argument, complex) or argument.imag != 0:
        return False
    return argument.real <= 0 if function == "log" else argument.real < 0


@expr_dataclass(eq=False)
class _OffTheCut(prim.ExpressionNode):
    """Side-condition body stating ``argument`` lies off ``function``'s branch cut."""

    function: str
    argument: Any


_CANONICAL_TYPES[_OffTheCut] = _OffTheCut


def _render_off_the_cut(expr: _OffTheCut, outer: int, types: _Types) -> str:
    argument = _render(expr.argument, _ATOM, types)
    relation = "<" if expr.function == "log" else "≤"
    text = (
        f"0 {relation} {global_name('Complex.re')} {argument} ∨ "
        f"{global_name('Complex.im')} {argument} ≠ 0"
    )
    return _parens(text, _OR, outer)


def _side_conditions(term: Any, types: _Types | None = None) -> list[Any]:
    """Branch-cut side conditions ensuring complex operations match Python."""
    found: list[Any] = []
    _collect_cuts(term, (), _free_scope(term) if types is None else types, found)
    return found


def _collect_cuts(
    expr: Any,
    context: tuple[tuple[Any, Any], ...],
    types: _Types,
    found: list[Any],
) -> None:
    if isinstance(expr, Forall | Exists | Sum):
        inner = dict(types)
        for var, domain in expr.binders:
            inner[var.name] = domain
            _refuse_cuts_in_domain(var, domain, inner)
        if expr.guard is not None:
            _collect_cuts(expr.guard, (*context, (expr.binders, None)), inner, found)
        if isinstance(expr, Exists):
            conditions: list[Any] = []
            _collect_cuts(expr.body, (), inner, conditions)
            if conditions:
                safe = conditions[0] if len(conditions) == 1 else prim.LogicalAnd(tuple(conditions))
                every = Forall(expr.binders, safe, expr.guard)
                witness = Exists(expr.binders, prim.LogicalAnd((safe, expr.body)), expr.guard)
                _add_condition(prim.LogicalOr((every, witness)), context, found)
        else:
            _collect_cuts(expr.body, (*context, (expr.binders, expr.guard)), inner, found)
        return
    if isinstance(expr, prim.LogicalAnd | prim.LogicalOr):
        prior = context
        for child in expr.children:
            _collect_cuts(child, prior, types, found)
            needed = child if isinstance(expr, prim.LogicalAnd) else prim.LogicalNot(child)
            prior = (*prior, ((), needed))
        return
    if not isinstance(expr, prim.ExpressionNode):
        return
    if isinstance(expr, Elementary):
        if _exp_of_complex_log(expr, types):
            argument = expr.argument.argument
            if not isinstance(_integral(argument), int | float | Fraction | complex):
                _add_condition(prim.Comparison(argument, "!=", 0), context, found)
            _collect_cuts(argument, context, types, found)
            return
        if (
            expr.function in _CUT_FUNCTIONS
            and not isinstance(_integral(expr.argument), int | float | Fraction | complex)
            and _kind(expr.argument, types) == "Complex"
        ):
            _add_condition(_OffTheCut(expr.function, expr.argument), context, found)
    for child in _node_children(expr):
        _collect_cuts(child, context, types, found)


def _add_condition(
    condition: Any, context: tuple[tuple[Any, Any], ...], found: list[Any]
) -> None:
    for binders, guard in reversed(context):
        condition = Forall(binders, condition, guard)
    if not any(structurally_equal(condition, seen) for seen in found):
        found.append(condition)


def _refuse_cuts_in_domain(var: Var, domain: Any, types: _Types) -> None:
    for node in _domain_terms(domain):
        found: list[Any] = []
        _collect_cuts(node, (), types, found)
        if found:
            raise UnsupportedTerm(
                f"the domain of {var.name} ({domain}) takes a complex logarithm or "
                "square root, which lanky cannot keep off its branch cut there"
            )


def _domain_terms(domain: Any) -> list[Any]:
    t = type(domain)
    if t is Sort:
        return []
    if t is Refined:
        return [*_domain_terms(domain.base), *domain.props]
    if t is FinType:
        return [domain.bound]
    if t is FnType:
        return [*_domain_terms(domain.domain), *_domain_terms(domain.codomain)]
    return []


def elementary_arguments(term: Any) -> list[tuple[Elementary, str]]:
    """Every ``exp``, ``log``, and ``sqrt`` in ``term`` with its argument's numeric kind."""
    found: list[tuple[Elementary, str]] = []
    _walk_elementary(term, _free_scope(term), found)
    return found


def _walk_elementary(expr: Any, types: _Types, found: list[tuple[Elementary, str]]) -> None:
    if isinstance(expr, Forall | Exists | Sum):
        inner = dict(types)
        for var, domain in expr.binders:
            inner[var.name] = domain
            for node in _domain_terms(domain):
                _walk_elementary(node, inner, found)
        for part in (expr.guard, expr.body):
            _walk_elementary(part, inner, found)
        return
    if not isinstance(expr, prim.ExpressionNode):
        return
    if isinstance(expr, Elementary):
        found.append((expr, _kind(expr.argument, types)))
    for child in _node_children(expr):
        _walk_elementary(child, types, found)


def _node_children(node: Any) -> tuple[Any, ...]:
    """Direct child expressions of a non-quantifier ``ExpressionNode`` without ``init_args``."""
    t = _node_type(node)
    if t in _VAR_TYPES:
        return ()
    if t in _CHILDREN_TYPES:
        return node.children
    if t in _BIN_CMP_TYPES:
        return (node.left, node.right)
    if t in _SUBSCRIPT_TYPES:
        idx = node.index
        return (node.aggregate, *idx) if type(idx) is tuple else (node.aggregate, idx)
    if t in _CALL_TYPES:
        return (node.function, *node.parameters)
    if t in _BIN_NUMDEN_TYPES:
        return (node.numerator, node.denominator)
    if t in _POWER_TYPES:
        return (node.base, node.exponent)
    if t in _NOT_TYPES:
        return (node.child,)
    if t is Abs:
        return (node.operand,)
    if t is Elementary:
        return (node.argument,)
    if t is Extremum or t is OpaqueCall:
        return node.arguments
    if t is MixedPartial:
        return (node.variable, node.body, node.point, node.x_order, node.y_order)
    if t is HasSum:
        return (node.series, node.limit)
    if t is _OffTheCut:
        return (node.argument,)
    out: list[Any] = []
    for child in init_args(node):
        if type(child) is tuple:
            out.extend(child)
        else:
            out.append(child)
    return tuple(out)


def _render_reduction(expr: Sum, outer: int, types: _Types) -> str:
    layers = [dict(types)]
    for var, domain in expr.binders:
        if not isinstance(_unrefined(domain), FinType):
            raise UnsupportedTerm(
                f"{render(expr)} sums over {domain}, which is not a Fin: Mathlib's "
                "∑ is over a finite set, and the sum has no finite extent"
            )
        layers.append({**layers[-1], var.name: domain})
    inner = layers[-1]
    if _closed_arithmetic(expr.body):
        text = f"({_render(expr.body, _QUANT, inner)} : ℤ)"
    else:
        text = _render(expr.body, _ADD + 1, inner)
    guards = list(conjuncts(expr.guard))
    ico = global_name("Finset.Ico")
    for position in reversed(range(len(expr.binders))):
        var, domain = expr.binders[position]
        base = _unrefined(domain)
        _require_integer_bound(base, layers[position])
        bound = _render(base.bound, _ATOM, layers[position])
        conditions: list[str] = []
        refined = domain
        while isinstance(refined, Refined):
            conditions = [
                _render_prop(p, _AND + 1, layers[position + 1]) for p in refined.props
            ] + conditions
            refined = refined.base
        if position == len(expr.binders) - 1:
            conditions += [_render_prop(guard, _AND + 1, inner) for guard in guards]
        condition = f" with {' ∧ '.join(conditions)}" if conditions else ""
        text = f"∑ {lean_identifier(var.name)} ∈ {ico} (0 : ℤ) {bound}{condition}, {text}"
    return _parens(text, _QUANT, outer)


# }}}


def _render_quantifier(expr: Forall | Exists, outer: int, types: _Types) -> str:
    universal = type(expr) is Forall
    word = "∀" if universal else "∃"
    joiner = "→" if universal else "∧"
    condition_outer = _ARROW + 1 if universal else _AND + 1
    guards = list(conjuncts(expr.guard))
    if not expr.binders:
        if not guards:
            return _render_prop(expr.body, outer, types)
        text = _render_prop(expr.body, _ARROW if universal else _AND + 1, types)
        for guard in reversed(guards):
            text = f"{_render_prop(guard, condition_outer, types)} {joiner} {text}"
        return _parens(text, _ARROW if universal else _AND, outer)
    layers = [dict(types)]
    for var, domain in expr.binders:
        layers.append({**layers[-1], var.name: domain})
    inner = layers[-1]
    text = _render_prop(expr.body, _QUANT if universal else _AND + 1, inner)
    for position in reversed(range(len(expr.binders))):
        var, domain = expr.binders[position]
        conditions = _domain_guards(var, domain, layers[position], condition_outer)
        if position == len(expr.binders) - 1:
            conditions += [_render_prop(guard, condition_outer, inner) for guard in guards]
        for condition in reversed(conditions):
            text = f"{condition} {joiner} {text}"
        text = f"{word} {lean_identifier(var.name)} : {_lean_type(domain)}, {text}"
    return _parens(text, _QUANT, outer)


def _render_prop(expr: Any, outer: int, types: _Types) -> str:
    if type(expr) is bool:
        return global_name("True" if expr else "False")
    return _render(expr, outer, types)


def _render_mixed_partial(expr: MixedPartial, outer: int, types: _Types) -> str:
    from lanky.prelude import Complex

    if not _in_mathlib():
        raise UnsupportedTerm("mixed partial derivatives need Mathlib's iteratedFDeriv")
    inner = {**types, expr.variable.name: Complex}
    if _kind(expr.body, inner) not in ("Real", "Int") or _kind(expr.point, types) == "Prop":
        raise UnsupportedTerm("mixed_partial expects a real-valued scalar field on the plane")
    if _kind(expr.x_order, types) != "Int" or _kind(expr.y_order, types) != "Int":
        raise UnsupportedTerm("mixed_partial needs nonnegative integer orders")
    x = _render_exponent(expr.x_order, types)
    y = _render_exponent(expr.y_order, types)
    body = _render(expr.body, _QUANT, inner)
    field = f"(fun {lean_identifier(expr.variable.name)} : ℂ => ({body} : ℝ))"
    directions = (
        f"{global_name('Fin.append')} (fun _ : {global_name('Fin')} ({x}) => (1 : ℂ)) "
        f"(fun _ : {global_name('Fin')} ({y}) => {global_name('Complex.I')})"
    )
    return _parens(
        f"{global_name('iteratedFDeriv')} ℝ ({x} + {y}) {field} "
        f"({_render(expr.point, _QUANT, types)} : ℂ) ({directions})",
        _APP,
        outer,
    )


def _render_has_sum(expr: HasSum, outer: int, types: _Types) -> str:
    from lanky.prelude import Nat

    series = expr.series
    if not _in_mathlib():
        raise UnsupportedTerm("series convergence needs Mathlib's HasSum")
    if (
        not isinstance(series, Sum)
        or len(series.binders) != 1
        or series.binders[0][1] is not Nat
        or series.guard is not None
    ):
        raise UnsupportedTerm("HasSum requires an unguarded series over Nat")
    var, domain = series.binders[0]
    name = lean_identifier(var.name)
    inner = {**types, var.name: domain}
    kinds = (_kind(series.body, inner), _kind(expr.limit, types))
    if "Prop" in kinds:
        raise UnsupportedTerm("a series and its limit must have numeric values")
    scalar = "ℂ" if "Complex" in kinds else "ℝ"
    body = _render(series.body, _QUANT, inner)
    limit = _render(expr.limit, _QUANT, types)
    return _parens(
        f"{global_name('HasSum')} (fun {name} : {global_name('Nat')} => "
        f"let {name} : {global_name('Int')} := {global_name('Int.ofNat')} {name}; "
        f"({body} : {scalar})) ({limit} : {scalar})",
        _APP,
        outer,
    )


def _render_comparison(expr: prim.Comparison, outer: int, types: _Types) -> str:
    relation = _RELATIONS.get(expr.operator)
    if relation is None:
        raise UnsupportedTerm(f"unknown comparison operator {expr.operator!r}")
    if (
        _in_mathlib()
        and expr.operator not in ("==", "!=")
        and "Complex" in (_kind(expr.left, types), _kind(expr.right, types))
    ):
        raise UnsupportedTerm(
            f"{render(expr)} orders complex numbers, which Python refuses "
            "and Mathlib orders only under a scoped instance"
        )
    left = _render(expr.left, _CMP + 1, types)
    if _closed_arithmetic(expr.left) and _closed_arithmetic(expr.right):
        left = f"({_render(expr.left, _QUANT, types)} : {global_name('Int')})"
    text = f"{left} {relation} {_render(expr.right, _CMP + 1, types)}"
    return _parens(text, _CMP, outer)


def _render_app(expr: prim.Call | prim.Subscript, outer: int, types: _Types) -> str:
    t = type(expr)
    if t is Subscript or t is prim.Subscript:
        head = expr.aggregate
        idx = expr.index
        arguments = idx if type(idx) is tuple else (idx,)
    elif t is Call or t is prim.Call:
        head = expr.function
        arguments = expr.parameters
    elif isinstance(expr, prim.Call):
        head, arguments = expr.function, tuple(expr.parameters)
    else:
        head = expr.aggregate
        arguments = expr.index if type(expr.index) is tuple else (expr.index,)
    if type(head) is Var:
        args = " ".join(_render(arg, _ATOM, types) for arg in arguments)
        text = f"{lean_identifier(head.name)} {args}"
        cur = types.get(head.name)
        if cur is not None:
            for _ in arguments:
                base = _unrefined(cur)
                if type(base) is not FnType:
                    cur = None
                    break
                cur = base.codomain
            if cur is not None and is_natural(cur):
                return f"({text} : {global_name('Int')})"
        return _parens(text, _APP, outer)
    args = " ".join(_render(arg, _ATOM, types) for arg in arguments)
    text = f"{_render(head, _APP, types)} {args}"
    if is_natural(_application_type(expr, types)):
        return f"({text} : {global_name('Int')})"
    return _parens(text, _APP, outer)


def _render_literal(expr: Any, outer: int, types: _Types) -> str:
    expr = _integral(expr)
    text = _render_number(expr)
    if type(expr) is bool and text in types:
        text = global_name(f"Bool.{text}")
    atomic = text.startswith("(") or not _is_negative(expr)
    return _parens(text, _ATOM if atomic else _ADD, outer)


def _render(expr: Any, outer: int, types: _Types) -> str:
    """Print ``expr`` as Lean source, parenthesized for precedence ``outer``."""
    t = _node_type(expr)
    if t is Var or t is prim.Variable or t is Dim or t is BuiltinName:
        return lean_identifier(expr.name)
    if t is int:
        text = str(expr)
        return _parens(text, _ATOM if expr >= 0 else _ADD, outer)
    if t is Subscript or t is Call or t is prim.Subscript or t is prim.Call:
        return _render_app(expr, outer, types)
    if t is Product or t is prim.Product:
        return _parens(" * ".join(_render(c, _MUL + 1, types) for c in expr.children), _MUL, outer)
    if t is Add or t is prim.Sum:
        return _parens(_render_sum(expr, types), _ADD, outer)
    if t is Comparison or t is prim.Comparison:
        return _render_comparison(expr, outer, types)
    if t is Power or t is prim.Power:
        text = f"{_render_base(expr.base, types)} ^ {_render_exponent(expr.exponent, types)}"
        return _parens(text, _POW, outer)
    if t is FloorDiv or t is Remainder or t is prim.FloorDiv or t is prim.Remainder:
        return _render_division(expr, outer, types)
    if t is Quotient or t is prim.Quotient:
        if _in_mathlib():
            return _render_quotient(expr, outer, types)
        raise UnsupportedTerm(
            "true division needs a field, which is Mathlib; use // for the "
            "floor division Nat and Int have"
        )
    if t is Sum:
        if _in_mathlib():
            return _render_reduction(expr, outer, types)
        raise UnsupportedTerm(
            "a reduction needs Finset.sum, which is Mathlib; core Lean cannot state it"
        )
    if t is Forall or t is Exists:
        return _render_quantifier(expr, outer, types)
    if t is LogicalAnd or t is prim.LogicalAnd:
        text = " ∧ ".join(_render_prop(c, _AND + 1, types) for c in expr.children)
        return _parens(text, _AND, outer)
    if t is LogicalOr or t is prim.LogicalOr:
        text = " ∨ ".join(_render_prop(c, _OR + 1, types) for c in expr.children)
        return _parens(text, _OR, outer)
    if t is LogicalNot or t is prim.LogicalNot:
        return _parens(f"¬{_render_prop(expr.child, _APP, types)}", _NOT, outer)
    if t is float or t is Fraction or t is bool or t is complex:
        return _render_literal(expr, outer, types)
    if t is Elementary:
        if _in_mathlib():
            return _render_elementary(expr, outer, types)
        raise UnsupportedTerm(f"{expr.function} needs Real.{expr.function}, which is Mathlib")
    if t is Abs:
        if _in_mathlib():
            return _render_abs(expr, types)
        raise UnsupportedTerm(
            "an absolute value needs the abs of an ordered ring, which is Mathlib"
        )
    if t is Extremum:
        return _render_extremum(expr, outer, types)
    if t is OpaqueCall and expr.symbol.lean_name is not None:
        if _in_mathlib():
            return _render_defined(expr, outer, types)
        raise UnsupportedTerm(f"{expr.symbol.name} needs {expr.symbol.lean_name}, which is Mathlib")
    if t is OpaqueCall:
        from lanky.opaque_parameters import proof_application

        return _render(proof_application(expr), outer, types)
    if t is MixedPartial:
        return _render_mixed_partial(expr, outer, types)
    if t is HasSum:
        return _render_has_sum(expr, outer, types)
    if t is _OffTheCut:
        return _render_off_the_cut(expr, outer, types)
    if expr is None:
        raise UnsupportedTerm("cannot print an empty term in Lean")
    if isinstance(expr, prim.Variable):
        return lean_identifier(expr.name)
    if isinstance(expr, int | float | Fraction | bool | complex):
        return _render_literal(expr, outer, types)
    if isinstance(expr, prim.Call | prim.Subscript):
        return _render_app(expr, outer, types)
    raise UnsupportedTerm(f"cannot print {type(expr).__name__} in Lean: {expr!r}")


def _closed_arithmetic(expr: Any) -> bool:
    """Whether ``expr`` is closed arithmetic on integer literals alone."""
    t = _node_type(expr)
    if t is int:
        return True
    if t is Var or t is prim.Variable or t is bool or t is Subscript or t is Call:
        return False
    if t is Fraction:
        return expr.denominator == 1
    if t in (Add, Product, prim.Sum, prim.Product):
        return all(_closed_arithmetic(child) for child in expr.children)
    if t in (FloorDiv, Remainder, prim.FloorDiv, prim.Remainder):
        return _closed_arithmetic(expr.numerator) and _closed_arithmetic(expr.denominator)
    if t in _POWER_TYPES:
        return _closed_arithmetic(expr.base) and _closed_arithmetic(expr.exponent)
    expr = _integral(expr)
    return isinstance(expr, int) and not isinstance(expr, bool)


def _is_negative(value: Any) -> bool:
    return isinstance(value, int | float | Fraction) and not isinstance(value, bool) and value < 0


def print_lean(expr: Any, mathlib: bool | None = None) -> str:
    """Render a lanky term as one Lean 4 proposition."""
    mentioned, free, has_opaque, _ = _analyze(expr)
    if has_opaque:
        from lanky.opaque_parameters import parameterize

        expr, _ = parameterize(expr)
        mentioned, free, _, _ = _analyze(expr)
    roots = frozenset(mentioned) & ROOT_NAMES
    with dialect(mathlib), _shadowing(roots):
        check_applications(expr)
        return _render_prop(expr, _QUANT, dict.fromkeys(sorted(free)))


def render_term(
    expr: Any,
    types: Mapping[str, Any],
    mathlib: bool | None = None,
    shadowed: Collection[str] = frozenset(),
    atomic: bool = False,
) -> str:
    """Print one term as it stands inside a proof, with the names around it typed."""
    with dialect(mathlib), _shadowing(shadowed):
        return _render(expr, _ATOM if atomic else _QUANT, dict(types))


def render_prop(
    expr: Any,
    types: Mapping[str, Any],
    mathlib: bool | None = None,
    shadowed: Collection[str] = frozenset(),
) -> str:
    """Print one proposition as it stands inside a proof, with the names around it typed."""
    with dialect(mathlib), _shadowing(shadowed):
        return _render_prop(expr, _QUANT, dict(types))


def number_type(expr: Any, types: Mapping[str, Any], mathlib: bool | None = None) -> str:
    """The Lean type a term's value is in: ``Int``, ``ℝ``, or ``ℂ``."""
    with dialect(mathlib):
        kind = _kind(expr, dict(types))
        return _MATHLIB_SORT_NAMES.get(kind) or global_name("Int")


def _free_scope(term: Any) -> dict[str, Any]:
    return dict.fromkeys(sorted(free_variables(term)))


# }}}


# {{{ applications of a family, and the domain it declares

_SUBSTITUTIONS = 16


def _affine(expr: Any) -> dict[str, int] | None:
    """``expr`` as ``{variable: coefficient, "": constant}``, or ``None``."""
    t = type(expr)
    if t is int:
        return {_CONSTANT: expr}
    if t is Var or t is prim.Variable:
        return {_CONSTANT: 0, expr.name: 1}
    return affine_int(expr, integral_fn=_integral)


def _add(left: dict[str, int], right: dict[str, int]) -> dict[str, int]:
    total = dict(left)
    for name, coefficient in right.items():
        total[name] = total.get(name, 0) + coefficient
    return total


def _scale(form: dict[str, int], factor: int) -> dict[str, int]:
    return {name: coefficient * factor for name, coefficient in form.items()}


def _is_constant(form: dict[str, int]) -> bool:
    return all(value == 0 for name, value in form.items() if name != _CONSTANT)


@dataclass(slots=True)
class _Scope:
    """Binder bounds, family types, and affine guards active while checking applications."""

    lower: dict[str, dict[str, int]] = field(default_factory=dict)
    upper: dict[str, dict[str, int]] = field(default_factory=dict)
    families: dict[str, FnType] = field(default_factory=dict)
    bounded: set[str] = field(default_factory=set)
    bindings: dict[str, int] = field(default_factory=dict)
    seen: dict[str, dict[str, int]] = field(default_factory=dict)
    integers: set[str] = field(default_factory=set)
    guards: list[dict[str, int]] = field(default_factory=list)
    finite: dict[str, FinType] = field(default_factory=dict)
    extra_conditions: dict[str, Any] | None = None

    def copy(self) -> _Scope:
        return _Scope(
            dict(self.lower),
            dict(self.upper),
            dict(self.families),
            set(self.bounded),
            dict(self.bindings),
            dict(self.seen),
            set(self.integers),
            list(self.guards),
            dict(self.finite),
            self.extra_conditions,
        )

    def extended(self, binders: Any) -> _Scope:
        out = self.copy()
        for var, domain in binders:
            out.bind(var.name, domain)
        return out

    def declared_fin(self, value: Any, bound: Any) -> bool:
        """Whether ``value`` is an unshadowed variable bound to ``Fin[bound]``."""
        if not isinstance(value, Var) or _shadowed_in(value.name, self) is not None:
            return False
        actual = self.finite.get(value.name)
        return actual is not None and structurally_equal(actual.bound, bound)

    def nonnegative(self, expr: Any) -> bool:
        """Whether ``expr`` is provably at least zero in this scope."""
        return _nonnegative(expr, self)

    def bind(self, name: str, domain: Any) -> None:
        base = _unrefined(domain)
        if name in self.bindings:
            for bounds in (self.lower, self.upper):
                for dependent in [k for k, v in bounds.items() if v.get(name)]:
                    del bounds[dependent]
            if self.guards:
                self.guards = [guard for guard in self.guards if not guard.get(name)]
            self.integers.discard(name)
            self.lower.pop(name, None)
            self.upper.pop(name, None)
            self.families.pop(name, None)
            self.finite.pop(name, None)
            self.bounded.discard(name)
            self.seen.pop(name, None)
            self.bindings[name] = self.bindings.pop(name) + 1
        else:
            self.bindings[name] = 1
        tb = type(base)
        if tb is FinType or (tb is Sort and base.name in ("Nat", "Int")):
            self.integers.add(name)
        if tb is FnType or tb is FinType:
            self.seen[name] = {
                mentioned: self.bindings.get(mentioned, 0) for mentioned in _type_names(base)
            }
            if tb is FnType:
                self.families[name] = base
                return
            self.finite[name] = base
            self.lower[name] = _ZERO_FORM
            bound = base.bound
            t_bound = type(bound)
            if t_bound is Var:
                self.upper[name] = {_CONSTANT: -1, bound.name: 1}
            elif t_bound is int:
                self.upper[name] = {_CONSTANT: bound - 1}
            else:
                form = _affine(bound)
                if form is not None:
                    form[_CONSTANT] -= 1
                    self.upper[name] = form
            return
        if tb is Sort and base.name == "Nat":
            self.lower[name] = _ZERO_FORM


def _resolve(form: dict[str, int], scope: _Scope, maximize: bool) -> int | None:
    form = dict(form)
    bindings = scope.bindings
    upper, lower = scope.upper, scope.lower
    for _ in range(_SUBSTITUTIONS):
        name = None
        for key in reversed(bindings):
            if form.get(key):
                name = key
                break
        if name is None:
            return form[_CONSTANT] if _is_constant(form) else None
        coefficient = form[name]
        bound = (upper if (coefficient > 0) == maximize else lower).get(name)
        if bound is None:
            return None
        form[name] = 0
        for key, value in bound.items():
            form[key] = form.get(key, 0) + value * coefficient
    return None


def _at_least_zero(form: dict[str, int], scope: _Scope) -> bool:
    lowest = _resolve(form, scope, False)
    if lowest is not None and lowest >= 0:
        return True
    for guard in scope.guards:
        residual = _resolve(_add(form, _scale(guard, -1)), scope, False)
        if residual is not None and residual >= 0:
            return True
    return False


def _fits(argument: Any, domain: FinType, scope: _Scope) -> bool:
    if type(argument) is Var:
        fin = scope.finite.get(argument.name)
        if fin is not None:
            fb, db = fin.bound, domain.bound
            if fb is db or (type(fb) is Var and type(db) is Var and fb.name == db.name):
                if _shadowed_in(argument.name, scope) is None:
                    return True
    arg = _affine(argument)
    if arg is None:
        return False
    limit = _affine(domain.bound)
    if limit is None:
        return False
    remaining = _add(_add(limit, _scale(arg, -1)), {_CONSTANT: -1})
    return _at_least_zero(remaining, scope) and _at_least_zero(arg, scope)


def _strategy_domain_fits(argument: Any, domain: FinType, scope: _Scope) -> bool:
    if scope.extra_conditions is None:
        return False
    from lanky.plugins import registry

    for strategy in registry.tactic_strategies:
        checker = getattr(strategy, "check_domain", None)
        if not callable(checker):
            continue
        result = checker(argument, domain, scope)
        if result is not None:
            suffix, cond_term = result
            if suffix and cond_term is not None:
                scope.extra_conditions.setdefault(suffix, cond_term)
            return True
    return False


def _nonnegative(argument: Any, scope: _Scope) -> bool:
    arg = _affine(argument)
    if arg is None:
        return _nonnegative_polynomial(argument, scope) or _natural_value(argument, scope)
    return _at_least_zero(arg, scope)


def _nonnegative_polynomial(argument: Any, scope: _Scope) -> bool:
    expr = _integral(argument)
    if type(expr) is int:
        return expr >= 0
    if isinstance(expr, bool):
        return False
    if isinstance(expr, int):
        return expr >= 0
    if isinstance(expr, prim.Sum | prim.Product):
        return all(_nonnegative(child, scope) for child in expr.children)
    if isinstance(expr, prim.Power):
        exponent = _integral(expr.exponent)
        return (
            isinstance(exponent, int)
            and not isinstance(exponent, bool)
            and exponent >= 0
            and _nonnegative(expr.base, scope)
        )
    return False


def _natural_value(argument: Any, scope: _Scope) -> bool:
    found = _spine(argument)
    if found is None:
        return False
    name, arguments = found
    current: Any = scope.families.get(name)
    if current is None:
        return False
    for _ in arguments:
        base = _unrefined(current)
        if type(base) is not FnType:
            return False
        current = base.codomain
    return is_natural(current)


def _type_names(sort: Any) -> set[str]:
    names: set[str] = set()
    current = _unrefined(sort)
    while type(current) is FnType:
        names |= _type_names(current.domain)
        current = _unrefined(current.codomain)
    if type(current) is FinType:
        names |= _names_of(current.bound)
    return names


def _shadowed_in(family: str, scope: _Scope) -> str | None:
    seen = scope.seen.get(family)
    if not seen:
        return None
    bindings = scope.bindings
    for name in sorted(seen):
        then = seen[name]
        now = bindings.get(name, 0)
        if now != then and not (then == 0 and now == 1):
            return name
    return None


def _shadowed_refusal(expr: Any, name: str, family: Any, shadowed: str) -> UnsupportedTerm:
    return UnsupportedTerm(
        f"{render(expr)} applies {name}, whose type ({family}) mentions "
        f"{shadowed}, and a binder inside binds {shadowed} again: the bounds "
        f"lanky reads against are the inner {shadowed}'s, and {name}'s type means "
        f"the outer one, so lanky cannot place the application; name the inner "
        "binder apart"
    )


def _fin_value(argument: Any, domain: FinType, scope: _Scope) -> bool:
    found = _spine(argument)
    if found is None:
        return False
    name, arguments = found
    current: Any = scope.families.get(name)
    if current is None or name not in scope.bounded:
        return False
    if _shadowed_in(name, scope) is not None:
        return False
    for _ in arguments:
        base = _unrefined(current)
        if type(base) is not FnType:
            return False
        current = base.codomain
    values = _unrefined(current)
    if type(values) is not FinType:
        return False
    high, limit = _affine(values.bound), _affine(domain.bound)
    if high is None or limit is None:
        return False
    gap = _resolve(_add(high, _scale(limit, -1)), scope, True)
    return gap is not None and gap <= 0


def _check_chain(
    expr: Any,
    name: str,
    arguments: tuple[Any, ...],
    family: FnType,
    scope: _Scope,
) -> None:
    shadowed = _shadowed_in(name, scope)
    if shadowed is not None:
        raise _shadowed_refusal(expr, name, family, shadowed)
    current: Any = family
    for argument in arguments:
        base = current.base if isinstance(current, Refined) else current
        if type(base) is not FnType:
            raise UnsupportedTerm(
                f"{render(expr)} applies {name} more times than its type "
                f"({family}) has arguments, so the erased Lean function would "
                "be given an argument it does not take"
            )
        domain = base.domain
        td = type(domain)
        if td is Refined:
            raise UnsupportedTerm(
                f"{render(expr)} applies {name} over the refined domain "
                f"({domain}): a family prints as a total function and its "
                "bounds live in the guards, which carry nothing about a "
                "refinement, and lanky discharges an argument by affine "
                "arithmetic over the binders rather than by a solver, so it "
                "cannot show that the argument is a point of the domain"
            )
        if td is FinType:
            fits = (
                _fits(argument, domain, scope)
                or _fin_value(argument, domain, scope)
                or _strategy_domain_fits(argument, domain, scope)
            )
            bad = not fits
        elif td is Sort and domain.name == "Nat":
            bad = not (_nonnegative(argument, scope) or _natural_value(argument, scope))
        else:
            bad = False
        if bad:
            inner = _spine(argument)
            inner_family = scope.families.get(inner[0]) if inner else None
            if inner_family is not None:
                inner_shadowed = _shadowed_in(inner[0], scope)
                if inner_shadowed is not None:
                    raise _shadowed_refusal(argument, inner[0], inner_family, inner_shadowed)
            raise UnsupportedTerm(
                f"{render(expr)} applies {name} outside the domain it declares "
                f"({domain}): lanky cannot show that {render(argument)} is a point "
                f"of {domain}, and a family prints as a total function from Int, "
                "so Lean would be reasoning about a value the statement does not "
                "have"
            )
        current = base.codomain


def _check_domain_before(domain: Any, scope: _Scope) -> list[Any]:
    """Check domain terms evaluated before the binder exists; return refinement props."""
    t = type(domain)
    if t is Sort:
        return []
    if t is FinType:
        _check(domain.bound, scope)
        return []
    if t is Refined:
        props = _check_domain_before(domain.base, scope)
        props.extend(domain.props)
        return props
    if t is FnType:
        for part in (domain.domain, domain.codomain):
            for prop in _check_domain_before(part, scope):
                _check(prop, scope)
    return []


def _names_in_domain(domain: Any) -> set[str]:
    t = type(domain)
    if t is Sort:
        return set()
    if t is FinType:
        return _names_of(domain.bound)
    if t is Refined:
        return _names_in_domain(domain.base)
    if t is FnType:
        return _names_in_domain(domain.domain) | _names_in_domain(domain.codomain)
    return set()


def _check_capture(var: Var, domain: Any) -> None:
    if type(domain) is Sort:
        return
    if var.name in _names_in_domain(domain):
        raise UnsupportedTerm(
            f"the binder {var.name} in {domain} captures the {var.name} its own "
            f"domain mentions: Python reads {domain} before {var.name} is bound, "
            "and Lean would read the printed guard as the bound variable itself"
        )


def _check_guarded(term: Forall | Exists | Sum, scope: _Scope) -> None:
    if term.guard is None:
        _check(term.body, scope)
        return
    _check(term.guard, scope)
    extra_guards: list[dict[str, int]] = []
    for condition in conjuncts(term.guard):
        if not isinstance(condition, prim.Comparison):
            continue
        left, right = _affine(condition.left), _affine(condition.right)
        if left is None or right is None or not (_names_of(condition) <= scope.integers):
            continue
        difference = _add(left, _scale(right, -1))
        strict = {_CONSTANT: -1 if condition.operator in ("<", ">") else 0}
        if condition.operator in (">", ">=", "=="):
            extra_guards.append(_add(difference, strict))
        if condition.operator in ("<", "<=", "=="):
            extra_guards.append(_add(_scale(difference, -1), strict))
    if not extra_guards:
        _check(term.body, scope)
        return
    inner = scope.copy()
    inner.guards.extend(extra_guards)
    _check(term.body, inner)


def _check(expr: Any, scope: _Scope) -> None:
    t = _node_type(expr)
    if t is Var or t is int:
        return
    if t in _SUBSCRIPT_TYPES:
        found = _spine(expr)
        if found is not None:
            name, arguments = found
            family = scope.families.get(name)
            if family is not None:
                _check_chain(expr, name, arguments, family, scope)
        _check(expr.aggregate, scope)
        idx = expr.index
        if type(idx) is tuple:
            for item in idx:
                if type(item) is not Var and type(item) is not int:
                    _check(item, scope)
        elif type(idx) is not Var and type(idx) is not int:
            _check(idx, scope)
        return
    if t in _CHILDREN_TYPES:
        for child in expr.children:
            if type(child) is not Var and type(child) is not int:
                _check(child, scope)
        return
    if t in _BIN_CMP_TYPES:
        _check(expr.left, scope)
        _check(expr.right, scope)
        return
    if t in _QUANT_TYPES:
        _check_guarded(expr, _bound_scope(expr.binders, scope))
        return
    if t in _LEAF_SCALARS or t in _VAR_TYPES:
        return
    if t in _CALL_TYPES:
        found = _spine(expr)
        if found is not None:
            name, arguments = found
            family = scope.families.get(name)
            if family is not None:
                _check_chain(expr, name, arguments, family, scope)
        _check(expr.function, scope)
        for arg in expr.parameters:
            if type(arg) is not Var and type(arg) is not int:
                _check(arg, scope)
        return
    if not isinstance(expr, prim.ExpressionNode):
        return
    for child in _node_children(expr):
        if type(child) is not Var and type(child) is not int:
            _check(child, scope)


def _bound_scope(binders: Any, scope: _Scope, *, copy: bool = True) -> _Scope:
    inner = scope.copy() if copy else scope
    for var, domain in binders:
        if type(domain) is Sort:
            inner.bind(var.name, domain)
            continue
        _check_capture(var, domain)
        props = _check_domain_before(domain, inner)
        inner.bind(var.name, domain)
        for prop in props:
            _check(prop, inner)
    return inner


def check_applications(
    term: Any, codomain_bounds: bool = False, *, extra_conditions: dict[str, Any] | None = None
) -> None:
    """Refuse a statement that applies a family outside its declared domain or captures a binder."""
    scope = _Scope(extra_conditions=extra_conditions)
    if not (codomain_bounds and type(term) is Forall):
        _check(term, scope)
        return
    inner = _bound_scope(term.binders, scope, copy=False)
    last = {var.name: (var, domain) for var, domain in term.binders}
    inner.bounded = {
        name for name, (var, domain) in last.items() if codomain_bound(var, domain) is not None
    }
    _check_guarded(term, inner)


# }}}


# {{{ a term as a Lean theorem

ELABORATION_OPTIONS = "set_option autoImplicit false in"


@dataclass(eq=False)
class LeanStatement:
    """One closed lanky statement arranged as a Lean theorem."""

    name: str
    binders: tuple[tuple[str, str], ...]
    hypotheses: tuple[tuple[str, str], ...]
    goal: str
    goal_term: Any = None
    hypothesis_terms: tuple[Any, ...] = field(default_factory=tuple)
    anchors: tuple[int, ...] = field(default_factory=tuple)
    types: dict[str, Any] = field(default_factory=dict)
    mathlib: bool = False
    variables: tuple[str, ...] = field(default_factory=tuple)
    shadowed: frozenset[str] = frozenset()
    side_conditions: tuple[LeanStatement, ...] = field(default_factory=tuple)
    codomain_bounds: tuple[tuple[str, str], ...] = field(default_factory=tuple)
    citable: bool = False
    restated: tuple[tuple[int, str], ...] = field(default_factory=tuple)

    def qualified(self, name: str) -> str:
        """Root declaration as this statement's source names it."""
        return global_name(name, self.shadowed)

    def _parameters(self) -> list[tuple[bool, int]]:
        anchors = self.anchors or (len(self.binders),) * len(self.hypotheses)
        order: list[tuple[bool, int]] = []
        for position in range(len(self.binders) + 1):
            order += [(True, index) for index, at in enumerate(anchors) if at == position]
            if position < len(self.binders):
                order.append((False, position))
        return order

    @property
    def parameters(self) -> str:
        """The binders and hypotheses as Lean binder syntax."""
        return " ".join(
            "({} : {})".format(*(self.hypotheses if hypothesis else self.binders)[index])
            for hypothesis, index in self._parameters()
        )

    @property
    def proposition(self) -> str:
        """The statement as one closed proposition, binders and all."""
        text = self.goal
        restated = dict(self.restated)
        bounds = {hypothesis for _, hypothesis in self.codomain_bounds}
        for hypothesis, index in reversed(self._parameters()):
            if not hypothesis:
                name, sort = self.binders[index]
                text = f"∀ {name} : {sort}, {text}"
                continue
            name, prop = self.hypotheses[index]
            term = self.hypothesis_terms[index] if self.hypothesis_terms else None
            if index in restated:
                prop = f"({restated[index]})"
            elif term is not None:
                with dialect(self.mathlib), _shadowing(self.shadowed):
                    prop = _render_prop(term, _ARROW + 1, self.types)
            elif name in bounds:
                prop = f"({prop})"
            text = f"{prop} → {text}"
        return text

    @property
    def as_cited(self) -> str:
        """The text a proof that cites this claim restates."""
        return self.proposition

    @property
    def cited_name(self) -> str:
        """The theorem proving :attr:`as_cited`: ``Lanky.name.as_cited``."""
        return f"{self.declared_name}.as_cited"

    @property
    def audited(self) -> tuple[str, ...]:
        """The theorems :meth:`source` declares, in order."""
        return (self.declared_name, self.cited_name) if self.citable else (self.declared_name,)

    @property
    def declared_name(self) -> str:
        """The theorem name in the ``Lanky`` namespace: ``Lanky.name``."""
        return f"Lanky.{self.name}"

    def source(self, tactic: str) -> str:
        """The Lean command proving the statement by ``tactic`` and auditing axioms."""
        head = f"theorem {self.declared_name}"
        if self.parameters:
            head = f"{head} {self.parameters}"
        body = "\n".join("  " + line if line.strip() else line for line in tactic.splitlines())
        text = f"{ELABORATION_OPTIONS}\n{head} : {self.goal} := by\n{body}\n"
        if self.citable:
            text += (
                f"\n{ELABORATION_OPTIONS}\ntheorem {self.cited_name} :\n"
                f"    {self.as_cited} :=\n  {self.declared_name}\n"
            )
        return f"{text}\n{audit_lines(self.audited)}\n"


def _lean_name(name: str) -> str:
    cleaned = "".join(character if character.isalnum() else "_" for character in name)
    cleaned = cleaned.strip("_") or "lanky_claim"
    if cleaned[0].isdigit():
        cleaned = f"lanky_{cleaned}"
    return lean_identifier(cleaned)


def statement_of(
    term: Any,
    name: str = "lanky_claim",
    mathlib: bool | None = None,
    *,
    hypotheses: Sequence[str] | None = None,
    opaque_premises: Sequence[tuple[str, str, Any]] = (),
    citable: bool = False,
    restated: Mapping[int, str] | None = None,
) -> LeanStatement:
    """Arrange a closed lanky term as a :class:`LeanStatement`.

    Raises:
        UnsupportedTerm: If any part leaves the dialect, applies a family
            outside its domain, or mentions a free name.
    """
    mentioned, free, has_opaque, has_cut = _analyze(term)
    if has_opaque:
        from lanky.opaque_parameters import parameterize

        term, hypotheses = parameterize(term, opaque_premises, hypotheses)
        mentioned, free, _, has_cut = _analyze(term)
    names = tuple(hypotheses) if hypotheses is not None else None
    if names is not None and len(names) != len(conjuncts(getattr(term, "guard", None))):
        names = None
    roots = (frozenset(mentioned) & ROOT_NAMES) | (frozenset(names or ()) & ROOT_NAMES)
    with dialect(mathlib), _shadowing(roots):
        extra: dict[str, Any] = {}
        in_mathlib = _in_mathlib()
        statement = _statement_of(
            term,
            name,
            names,
            dict(restated or {}),
            extra if in_mathlib else None,
            analyzed=(mentioned, free),
        )
        statement.citable = citable
        if not statement.mathlib:
            return statement
        if has_cut:
            statement.side_conditions = tuple(
                _statement_of(condition, f"{name}_branch_cut_{index}")
                for index, condition in enumerate(_side_conditions(term, {}))
            )
        if extra:
            statement.side_conditions += tuple(
                _statement_of(extra[suffix], f"{name}_{suffix}")
                for suffix in sorted(extra)
            )
        return statement


def _refuse_free_names(term: Any, free: set[str] | None = None) -> None:
    names = sorted(free_names(term) if free is None else free)
    if not names:
        return
    listing = names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"
    raise UnsupportedTerm(
        f"the statement mentions {listing}, which no parameter or binder of it "
        "binds: Lean would read a free name as whatever Lean or Mathlib declares "
        "under it, and otherwise bind it implicitly at a type Lean infers, so a "
        "proof would be of another statement than the one lanky holds"
    )


def _statement_of(
    term: Any,
    name: str,
    names: tuple[str, ...] | None = None,
    restated: Mapping[int, str] | None = None,
    extra_conditions: dict[str, Any] | None = None,
    *,
    analyzed: tuple[set[str], set[str]] | None = None,
) -> LeanStatement:
    lean_name = _lean_name(name)
    mathlib = _in_mathlib()
    shadowed = _SHADOWED.get()
    if analyzed is None:
        mentioned, free, _, _ = _analyze(term)
    else:
        mentioned, free = analyzed
        mentioned = set(mentioned)
    _refuse_free_names(term, free)
    check_applications(term, codomain_bounds=True, extra_conditions=extra_conditions)
    if type(term) is not Forall:
        return LeanStatement(
            lean_name, (), (), _render_prop(term, _QUANT, {}),
            term, mathlib=mathlib, shadowed=shadowed,
        )

    binders: list[tuple[str, str]] = []
    hypotheses: list[tuple[str, str]] = []
    hypothesis_terms: list[Any] = []
    anchors: list[int] = []
    types: dict[str, Any] = {}
    taken = mentioned | set(names or ())
    bounds: list[tuple[str, Any]] = []
    bounded: list[tuple[str, str]] = []
    kept: list[tuple[int, str]] = []

    def bound_families(last: bool) -> None:
        if not bounds:
            return
        for bname, bound in list(bounds):
            if last or _names_of(bound) <= types.keys():
                text = _render_prop(bound, _QUANT, types)
                hypothesis = _hypothesis_name(len(hypotheses), taken)
                hypotheses.append((hypothesis, text))
                hypothesis_terms.append(None)
                anchors.append(len(binders))
                bounded.append((bname, hypothesis))
                bounds.remove((bname, bound))

    for var, domain in term.binders:
        guards = _domain_guards(var, domain, types)
        types[var.name] = domain
        binders.append((lean_identifier(var.name), _lean_type(domain)))
        for guard in guards:
            hypotheses.append((_hypothesis_name(len(hypotheses), taken), guard))
            hypothesis_terms.append(None)
            anchors.append(len(binders))
        if type(_unrefined(domain)) is FnType:
            bound = codomain_bound(var, domain, mentioned)
            if bound is not None:
                taken |= mentioned
                bounds.append((var.name, bound))
        if bounds:
            bound_families(last=False)
    bound_families(last=True)
    restated = dict(restated or {})
    for position, guard in enumerate(conjuncts(term.guard)):
        hypothesis = (
            lean_identifier(names[position])
            if names is not None
            else _hypothesis_name(len(hypotheses), taken)
        )
        if position in restated:
            kept.append((len(hypotheses), restated[position]))
            hypotheses.append((hypothesis, restated[position]))
            hypothesis_terms.append(guard)
            anchors.append(0)
            continue
        hypotheses.append((hypothesis, _render_prop(guard, _QUANT, types)))
        hypothesis_terms.append(guard)
        anchors.append(len(binders))
    return LeanStatement(
        name=lean_name,
        binders=tuple(binders),
        hypotheses=tuple(hypotheses),
        goal=_render_prop(term.body, _QUANT, types),
        goal_term=term.body,
        hypothesis_terms=tuple(hypothesis_terms),
        anchors=tuple(anchors),
        types=types,
        mathlib=mathlib,
        variables=tuple(var.name for var, _ in term.binders),
        shadowed=shadowed,
        codomain_bounds=tuple(bounded),
        restated=tuple(kept),
    )


def codomain_bound(var: Var, domain: Any, taken: set[str] | None = None) -> Any:
    """Proposition bounding a family's ``Fin``-valued codomain, or ``None``."""
    current: Any = _unrefined(domain)
    if type(current) is not FnType:
        return None
    arguments: list[Any] = []
    while type(current) is FnType:
        arguments.append(current.domain)
        current = _unrefined(current.codomain)
    if type(current) is not FinType:
        return None
    taken = set() if taken is None else taken
    binders: list[tuple[Var, Any]] = []
    binder_names: set[str] = set()
    for argument in arguments:
        base = _unrefined(argument)
        if type(base) is FinType:
            if _names_of(base.bound) & binder_names:
                return None
        elif not (type(base) is Sort and base.name in ("Nat", "Int")):
            return None
        stem = name = f"{var.name}_arg"
        suffix = 1
        while name in taken:
            name = f"{stem}{suffix}"
            suffix += 1
        taken.add(name)
        binder_names.add(name)
        binders.append((Var(name), argument))
    if _names_of(current.bound) & binder_names:
        return None
    applied = Var(var.name)[tuple(v for v, _ in binders) if len(binders) > 1 else binders[0][0]]
    return Forall(tuple(binders), applied < current.bound)


def _names_of(expr: Any) -> set[str]:
    if type(expr) in _LEAF_SCALARS:
        return set()
    if type(expr) is Var or type(expr) is prim.Variable:
        return {expr.name}
    if isinstance(expr, prim.ExpressionNode):
        return _analyze(expr)[1]
    return set()


# }}}


# {{{ statement helpers shared by core and oracles

COMBINATION_NORM = (
    "(first | ((try push_cast) <;> ring1) | ((try push_cast) <;> ring_nf <;> done) "
    "| ((try push_cast) <;> ring_nf <;> ring_nf <;> done) "
    "| ((try push_cast) <;> field_simp <;> ring1) "
    "| ((try push_cast) <;> ring_nf <;> field_simp <;> ring1) "
    "| ((try simp only [Int.toNat_natCast, div_pow, mul_pow]) <;> (try push_cast) "
    "<;> field_simp <;> ring_nf <;> ring1))"
)


def combination_norm(statement: LeanStatement) -> str:
    """:data:`COMBINATION_NORM` with root names qualified for ``statement``."""
    return COMBINATION_NORM.replace("Int.toNat_natCast", statement.qualified("Int.toNat_natCast"))


def is_plain_number(value: Any, number: int) -> bool:
    """Whether a multiplier is the plain number ``number``."""
    return not isinstance(value, bool | prim.ExpressionNode) and value == number


def hypothesis_names(fact: Any) -> tuple[str, ...] | None:
    """Python names of a claim's hypotheses from ``fact.provenance``, if present."""
    names = fact.provenance.get("hypothesis_names")
    if not isinstance(names, list | tuple) or not all(isinstance(n, str) for n in names):
        return None
    return tuple(names)


def claim_statement(fact: Any, mathlib: bool | None) -> LeanStatement:
    """The citable :class:`LeanStatement` for ``fact``."""
    return statement_of(
        fact.term,
        fact.owner or fact.id,
        mathlib=mathlib,
        hypotheses=hypothesis_names(fact),
        opaque_premises=tuple(p for p in fact.opaque_premises if p[0] in fact.rests_on),
        citable=True,
    )


def default_proof_cache_dir() -> str | None:
    """Proof cache directory from ``LANKY_LEAN_PROOF_CACHE`` or XDG cache, or ``None``."""
    chosen = os.environ.get("LANKY_LEAN_PROOF_CACHE")
    if chosen is not None:
        return None if chosen.strip().lower() in ("", "off", "0", "no") else chosen
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "lanky", "proofs")


_PATTERN_NAMES = frozenset({"rfl", "_"})


def _goal_intro(
    statement: LeanStatement,
) -> tuple[list[str], list[Var], list[Any], dict[str, str], dict[str, str]]:
    """Names to ``intro`` for the goal's quantifier, plus binder vars, guards, naturals, renames."""
    goal = statement.goal_term
    if not isinstance(goal, Forall):
        return [], [], [], {}, {}
    hypotheses = {name for name, _ in statement.hypotheses}
    used = {name for name, _ in statement.binders} | hypotheses
    used |= {lean_identifier(var.name) for var, _ in goal.binders}
    names: list[str] = []
    variables: list[Var] = []
    naturals: dict[str, str] = {}
    introduced: dict[str, str] = {}
    guards = list(conjuncts(goal.guard))
    scope = dict(statement.types)
    for position, (var, domain) in enumerate(goal.binders):
        if var.name in _PATTERN_NAMES:
            introduced[var.name] = _fresh("x", used)
        elif lean_identifier(var.name) in hypotheses:
            index = 1
            while lean_identifier(f"{var.name}_{index}") in used:
                index += 1
            introduced[var.name] = lean_identifier(f"{var.name}_{index}")
            used.add(introduced[var.name])
        else:
            introduced[var.name] = lean_identifier(var.name)
        names.append(introduced[var.name])
        variables.append(var)
        conditions = domain_guards(var, domain, scope)
        scope[var.name] = domain
        for index, _ in enumerate(conditions):
            names.append(_fresh("hd", used))
            if index == 0 and is_natural(domain):
                naturals[var.name] = names[-1]
        if position == len(goal.binders) - 1:
            for _ in guards:
                names.append(_fresh("hg", used))
    return names, variables, guards, naturals, introduced


_CLOSERS = "first | omega | (simp_all; done) | (simp_all <;> omega)"
_MATHLIB_CLOSERS = (
    f"{_CLOSERS} | linarith | nlinarith | positivity | (ring_nf; done) "
    "| (push_cast; ring) | (norm_num; done)"
)


def _closers(statement: LeanStatement) -> str:
    return _MATHLIB_CLOSERS if statement.mathlib else _CLOSERS


_EXPONENTIAL_LEMMAS = (
    "neg_one_mul",
    "Real.exp_add",
    "Real.exp_sub",
    "Real.exp_neg",
    "Complex.exp_add",
    "Complex.exp_sub",
    "Complex.exp_neg",
)


def exponential_laws(lemmas: tuple[str, ...] = _EXPONENTIAL_LEMMAS, *, split: bool = False) -> str:
    """Tactic rewriting exponential sums/differences into products/quotients and closing."""
    rewrite = f"simp only [{', '.join(lemmas)}]"
    close = "((try field_simp) <;> ring1)"
    if split:
        return f"({rewrite} <;> (repeat' apply And.intro) <;> (first | trivial | {close}))"
    return f"({rewrite} <;> {close})"


def sum_scripts(
    statement: LeanStatement, until: float | None = None, *, products_only: bool = False
) -> list[str]:
    """Candidate Mathlib scripts exchanging finite sums and comparing summands."""
    if not statement.mathlib:
        return []
    from lanky import sums
    from lanky.outline import Script, SumPlan

    goal = statement.goal_term
    body = goal.body if isinstance(goal, Forall) else goal
    if not (isinstance(body, prim.Comparison) and body.operator == "=="):
        return []
    with dialect(statement.mathlib):
        names, _, _, _, _ = _goal_intro(statement)
    taken = sums.mentioned(goal) | set(statement.types)
    left = sums.spread(body.left, taken)
    right = sums.spread(body.right, taken)
    if left is None or right is None or not left.binders:
        return []
    found = sums.orders(left, right, until, products_only=products_only)
    if not found:
        return []
    used = set(names) | {name for name, _ in statement.binders}
    used |= {name for name, _ in statement.hypotheses}
    binders = [_fresh("x", used) for _ in left.binders]
    commute = statement.qualified("Finset.sum_comm")
    congruence = statement.qualified("Finset.sum_congr")
    distribute = ", ".join(statement.qualified(name) for name in sums.DISTRIBUTE)
    head = [f"intro {' '.join(names)}"] if names else []
    head.append(f"try simp only [{distribute}]")
    exponential = exponential_laws(tuple(map(statement.qualified, _EXPONENTIAL_LEMMAS)))
    tail = [
        "all_goals refine "
        + " ".join(f"{congruence} rfl fun {name} _ =>" for name in binders)
        + " ?_",
        f"all_goals first | ring1 | {exponential} | ({_closers(statement)})",
    ]
    scripts = []
    for order in found:
        current = list(range(len(order)))
        exchanges = []
        for place, wanted in enumerate(order):
            at = current.index(wanted)
            for depth in range(at - 1, place - 1, -1):
                current[depth], current[depth + 1] = current[depth + 1], current[depth]
                path = ", ".join(f"2, {name}" for name in binders[:depth])
                enter = f"enter [{path}]; " if path else ""
                exchanges.append(f"all_goals (conv_lhs => {enter}rw [{commute}])")
        plan = SumPlan(goal, left, tuple(order))
        script = "\n".join([*head, *exchanges, *tail])
        scripts.append(Script(script, "by putting the sums in one order", plan))
    return scripts


# }}}
