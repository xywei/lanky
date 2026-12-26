"""Core Lean printer state, precedences, single-pass term analysis, and sort types."""

from __future__ import annotations

import functools
import re
from collections.abc import Collection, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from fractions import Fraction
from typing import Any

import pymbolic.primitives as prim
from pymbolic import expr_dataclass

from lanky._term_ops import CONSTANT_KEY as _CONSTANT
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
    init_args,
)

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



@expr_dataclass(eq=False)
class _OffTheCut(prim.ExpressionNode):
    """Side-condition body stating ``argument`` lies off ``function``'s branch cut."""

    function: str
    argument: Any


_CANONICAL_TYPES[_OffTheCut] = _OffTheCut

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


def _integral(value: Any) -> Any:
    """Convert an integral ``Fraction`` to ``int``; leave everything else unchanged."""
    if type(value) is int:
        return value
    if type(value) is Fraction and value.denominator == 1:
        return int(value)
    return value
