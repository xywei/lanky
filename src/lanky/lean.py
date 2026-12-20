"""Printing lanky terms as Lean 4 source, over core Lean only.

The design idea. Lean is the platform lanky is hosted on, so a lanky statement
has to arrive there as something Lean can elaborate on its own, with no Mathlib
and no ``lake exe cache get``. That constraint decides almost everything in this
module: what can be printed is exactly what core Lean's ``Int``, ``Nat`` and
``Bool``, its arithmetic, and its logical connectives can say. A reduction
(:class:`lanky.terms.Sum`) needs ``Finset.sum`` and an absolute value needs the
``abs`` of an ordered ring; both are Mathlib, so both raise
:exc:`UnsupportedTerm` rather than emit source Lean would reject with a puzzling
elaboration error. ``Real`` is out for the same reason.

*One reading of arithmetic, the integer one.* A statement means what it
computes when the file runs: the property tester draws a ``Nat`` as a Python
integer, so ``n - 1`` is ``-1`` at ``n = 0``, and isl reads index arithmetic
the same way. The printer states that same statement to Lean. A ``Nat`` or
``Fin`` variable is an ``Int`` whose bounds are hypotheses, ``0 ≤ n`` and, for
``Fin[m]``, ``n < m`` as well; every operation is ``Int``'s; and ``//`` and
``%`` are ``Int.fdiv`` and ``Int.fmod``, which round toward negative infinity
as Python's do. Lean's truncated ``Nat`` subtraction never appears, so
``n - 1 ≥ 0`` is as false in Lean as it is under the tester, and what Lean
proves is what the tester tests. Truncation could not have been matched on the
Python side anyway: pymbolic has no subtraction node, so ``a - b + c`` is one
flattened sum and has lost the association truncation depends on, while
integer arithmetic does not depend on it.

Two choices keep ``omega``, the workhorse tactic here, effective without
changing what anything means. A divisor that is a positive literal prints as
``/`` and ``%``, which on ``Int`` are Euclidean division and its remainder: for
a positive divisor those are floor division and its remainder exactly, and
``omega`` reasons about them where it knows nothing of ``Int.fdiv``. And a
family's natural values stay ``Nat`` (see below) and are cast to ``Int`` where
they are used as numbers, so that ``omega`` knows they are not negative without
being told. The one place the readings still part is division by zero:
``Int.fdiv x 0`` is ``0`` and Python raises, which :mod:`lanky.semantics`
records as a note.

*A bounded quantifier is an ``Int`` quantifier with guards.* ``Fin[n]`` prints
as ``∀ i : Int, 0 ≤ i → i < n → ...`` and not as ``∀ i : Fin n, ...``. The
``Fin`` form would be closer to the lanky type, but every arithmetic step then
carries a coercion ``(↑i : Nat)`` and a wraparound: ``i + 1`` in ``Fin n`` is not
``i + 1`` in the statement lanky means, and ``omega`` reasons about linear
arithmetic over ``Nat`` and ``Int`` rather than about coercions out of ``Fin``.
The guarded form says the same thing with nothing to unfold, so the goals the
tactic ladder sees are the goals it is good at.

*A family is a total function.* ``Fn[Fin[n], Nat]`` prints as ``Int → Nat``,
not as ``Fin n → Nat``, and an application of it used as a number is cast,
``(f i : Int)``. The bound lives in the guards of the quantifiers that apply
the family, so the printed statement constrains the family exactly where the
lanky statement does and leaves it unconstrained outside. That is sound exactly
as far as its premise goes: a statement that never mentions a point cannot
depend on its value. A statement that *does* mention one is a different matter,
and :func:`check_applications` is the premise made into a check. ``f(n)`` for an
``f : Fn[Fin[n], Nat]`` erases to an unrestricted ``f n``, which Lean is happy
to reason about and the lanky statement has no value for, so the printer
declines the whole statement (:exc:`UnsupportedTerm`) rather than proving
something about a point outside the domain. What "in bounds" means here is
"lanky can show it from the binders and the enclosing guards": an argument
is checked as an affine form against integer bounds and comparisons, so
``off(r + 1)`` against ``Fn[Fin[n + 1], Nat]`` with ``r`` in ``Fin[n]`` goes
through and anything the affine reading cannot settle is declined rather than
assumed. Declining costs a proof at worst; assuming costs soundness. A family
over ``Nat`` erases to a function from ``Int`` as well, so its arguments have
to be shown non-negative in the same way, or be the natural value of another
family.

Three things follow from taking that seriously. An application chain is checked
level by level: ``f(i)(j)`` for a family of families erases to ``f i j``, so
``j`` has a domain to leave just as ``i`` does. Every expression a domain
carries is walked too, under the binders it sits in, because a ``Fin`` bound, a
nested family type and a refinement predicate are all elaborated by Lean the way
a body is, and an impossible hypothesis about a point the statement has no value
for proves anything. And a family whose *domain* is refined is declined where it
is applied: the erasure keeps nothing of the refinement, and affine arithmetic
over the binders cannot establish one.

A name has to mean in the printed source what it meant in Python, too. A
generator's first domain is evaluated before its binder exists, so the bound in
``all(i > 0 for i in Fin[i])`` is an outer ``i``; printed as a guard after the
binder it would be the binder itself, and the statement vacuous, so a binder
that captures a name its own domain mentions is declined. Python accepts as a
name many words Lean reserves, ``fun``, ``at``, ``show``, ``scoped`` and
``end`` among them, and Mathlib reserves more, such as ``lemma`` and ``to``;
Lean cannot parse a statement with one of them where a name should be, so
such a name is printed quoted, ``«fun»``, which is the same name to Lean
(:func:`lean_identifier`). A hypothesis of a theorem keeps the name of its
Python parameter, ``pde`` or ``stored``, and each part of one written ``p &
q`` the name with ``_1``, ``_2`` after it, so that the printed theorem reads
as the file does (:func:`statement_of`). The hypotheses lanky adds, a
binder's bounds, and those of a statement whose hypotheses have no names,
are named ``h0``, ``h1``, ..., unless a variable of the statement or a
hypothesis already has that name: the hypothesis would shadow it, and the
goal's ``h0`` would be a proof. And a variable named ``true`` or ``false``
would be what the bare Boolean literal names, which makes ``true == True``
read ``true = true`` and proves it, so where one is in scope the literal is
``Bool.true``.

The names Lean already gives a meaning to are kept apart from the statement's
in two more ways. A theorem is declared in the ``Lanky`` namespace,
``theorem Lanky.and_comm``, since core Lean declares ``id``, ``trivial``,
``congr``, ``absurd``, ``and_comm`` and many more at the root, and Mathlib
thousands, and a claim named after one would be refused as already declared
at every attempt (:attr:`LeanStatement.declared_name`). And a variable named
like a root name the printer writes, ``Int``, ``Nat``, ``Bool``, ``Real``,
``Complex`` or ``Finset``, or ``True`` and ``False``, which only a term built
by hand can name a variable (:data:`ROOT_NAMES`), would be what that name
means after its binder: in ``(Int : Int) (b : Int)`` the second ``Int`` is the
variable, and ``Int.fdiv`` a field of it. A hypothesis named so, ``Real:
x > 0``, is in scope after it the same way. In a statement with such a
variable or hypothesis, and only there, those names are printed from the
root, ``_root_.Int`` (:func:`global_name`), and the tactic scripts name them
the same way.

*What a command holds besides the theorem.* A claim's command also proves the
text a proof that cites the claim will restate, ``theorem
Lanky.name.as_cited``, from the claim's own theorem (:attr:`LeanStatement.citable`),
and every command ends with an axiom audit of each theorem it declares
(:mod:`lanky.audit`). A part a plugin states may restate a cited claim; it
restates the text that claim's command proved, before any variable of its
own, and never prints the claim again (:attr:`LeanStatement.restated`).

An exponent is the one operand ``Int`` does not take: Lean's ``^`` on ``Int``
wants a ``Nat``. A literal is printed as it is, a ``Nat`` or ``Fin`` variable as
``e.toNat`` (which is ``e``, given ``0 ≤ e``), and a family's natural value
without its cast; anything else could be negative, where Python's ``**`` gives a
float, and is declined. A literal base is ascribed, ``(2 : Int) ^ m.toNat``:
with its variable only in the ``Nat`` exponent, nothing else would tell Lean
that ``1 - 2 ** m`` is integer arithmetic, and it would read a numeral with no
typed neighbour as a ``Nat``. A comparison with no variable on either side,
and a base with none in it, which only a term built node by node can hold,
are ascribed for the same reason: ``(1 - 2 : Int) ≥ 0``, where the bare ``1 -
2 ≥ 0`` is a truncated ``Nat`` subtraction Lean proves, and ``(1 - 2 : Int) ^
m.toNat``.

The printer is a recursive descent with Lean's own operator precedences, so the
emitted source is the source a Lean user would have written, and it is worth
reading on its own and not only as oracle input. It carries a scope, the lanky
type of every name bound around the subterm it prints, which is how it knows
that ``f i`` is a natural to cast and ``n`` a natural whose exponent form is
``n.toNat``.

*Mathlib mode.* Everything above is the default, and it is what every function
here prints unless asked for Mathlib (``mathlib=True``), which the Lean oracle
asks for when it runs in a Lake project with Mathlib (see
:mod:`lanky.mathlib`). The Mathlib dialect prints the core fragment exactly as
above, apart from one ascription described below, and declines less:

- ``Real`` and ``Complex`` are ``ℝ`` and ``ℂ``. A ``float`` literal is the
  exact rational number Python holds, ``(1 / 2 : ℝ)`` for ``0.5``, and a
  non-integral ``Fraction`` the same; a ``complex`` literal is
  ``(a + b * Complex.I : ℂ)``. A float is ascribed ``ℝ`` even when it is
  integral: ``2.0 ** n`` is float arithmetic in Python, and an unascribed
  ``2`` would make it natural arithmetic in Lean.
- True division is division in a field: ``x / y`` prints as ``(x : ℝ) / y``,
  or with ``ℂ`` when either side is complex, because Python's ``/`` on two
  integers is not integer division either. Lean's field division is total, so
  a divisor that may be zero is noted (:mod:`lanky.semantics`).
- An absolute value is ``|x|``, and ``‖z‖`` for a complex ``z``, which is the
  modulus Python's ``abs`` computes.
- ``exp``, ``log`` and ``sqrt`` (:class:`lanky.terms.Elementary`) are
  ``Real.exp``, ``Real.log`` and ``Real.sqrt``, and ``Complex.exp``,
  ``Complex.log`` and ``Complex.sqrt`` for a complex argument. The parts of
  a complex number are ``Complex.re z``, ``Complex.im z`` and ``(starRingEnd
  ℂ) z``, Mathlib's conjugate, each a function the kernel computes; of a
  real or an integer argument they are the argument itself, ``0`` and the
  argument, as Python's are. The complex
  logarithm and square root are principal branches, as ``cmath``'s are, and
  agree with them off the branch cut, the non-positive real axis; on it they
  cannot, and a statement that may reach it is declined (see *the branch
  cut*, below).
- A reduction over ``Fin`` binders is ``∑ i ∈ Finset.Ico (0 : ℤ) n, body``,
  with a guard or a refinement as ``with``. Its binder is an ``Int``, as a
  bounded quantifier's is, so the body is the same integer arithmetic. A sum
  over a domain with no bound, ``Nat``, is infinite and is declined.

What makes this more than a longer table is *coercion*. Lean elaborates a tree
of ``+``, ``-``, ``*`` and ``/`` by finding the largest type among its leaves
and casting every leaf to it, so ``x + n / 2`` with a real ``x`` would divide
the cast ``n`` in ``ℝ``. Every integer operation that is not a ring operation
is therefore kept out of such a tree: a floor division by a positive literal is
ascribed, ``(n / 2 : ℤ)``, which makes it a leaf the tree casts whole, and
``Int.fdiv`` and ``Int.fmod`` are applications, which are leaves already. The
ring operations commute with the cast, so an integer sum or product inside a
real one means the same thing either way. What each subterm is, an integer, a
real or a complex number, is read off the scope (:func:`_kind`), and a floor
division, a remainder or an order comparison over something that is not an
integer, or not real, is declined rather than printed with a meaning Python
does not give it. So is a ``Fin`` whose bound is not an integer, which the
tester walks as ``range(int(x))``.

The other half of coercion is a numeral with nothing around it to type it,
which Lean reads as a ``Nat``, as the core dialect's power base already shows.
A reduction is where the Mathlib dialect meets it: ``Finset.Ico 0 3`` would be
a set of naturals, and ``sum(i - 1 for i in Fin[3])`` a sum of truncated
differences, ``1`` where Python computes ``0``; and ``sum(1 for i in Fin[n])``
would be a natural, so that ``... - 3 >= 0`` holds in Lean at ``n = 0``. So the
lower bound is ascribed, ``(0 : ℤ)``, and so is a body that is an integer
numeral.

*The branch cut.* Mathlib's ``Complex.log z`` is ``Real.log ‖z‖ + arg z * I``
with ``Complex.arg`` in ``(-π, π]``, and ``Complex.sqrt z`` is ``z ^ (2⁻¹ :
ℂ)``, the root whose argument is half of ``z``'s: off the non-positive real
axis these are ``cmath.log`` and ``cmath.sqrt``, the principal branches the
tester encloses (:mod:`lanky.intervals`). On the axis they part. ``cmath``
reads the sign of a zero imaginary part to pick a side of the cut, so
``log(x * complex(-1, -0.0))`` is ``-πi`` at ``x = 1`` and ``log(x *
complex(-1, 0.0))`` is ``πi``, while Lean's complex numbers have no signed
zero and both are ``π * I``: printed as they stand, the two make an equation
Lean proves and Python refutes at every positive ``x``. The tester leaves a
draw on the cut undecided, and the printer's reading has to stop there too.

A literal argument, which only a term built by hand holds (``lanky.log`` of a
number is Python's value), is looked at: ``Elementary("log", -1 + 0j)`` is
declined where it is printed, as is the logarithm of ``0j``, which ``cmath``
has no value for and Lean's total logarithm makes ``0``, and one off the cut
needs nothing more. Any other argument is something only a proof can keep
off the cut, so the statement carries the claim that it is off as a *side
condition* (:attr:`LeanStatement.side_conditions`): a theorem of its own,
``0 < Complex.re a ∨ Complex.im a ≠ 0`` for a logarithm of ``a``, which
leaves out zero as well, and ``0 ≤ Complex.re a ∨ Complex.im a ≠ 0`` for a
square root, which is ``0`` at ``0`` in both readings. It quantifies over the
binders around the argument, with the guards Python has evaluated by the time
it reaches it. The conditions of a conjunct assume the preceding conjuncts
are true, and those of a disjunct assume the preceding disjuncts are false.
Each predecessor has its own conditions checked first. A guard is checked
before it can be used for its body. For an existential, either every eligible
point has safe readings, or one eligible point simultaneously has safe readings
and satisfies the whole predicate. In the first case the truth of the
existential agrees pointwise. In the second case that same witness makes the
existential true in both readings, even if another point reaches a cut.

An exponential applied directly to a complex logarithm only needs its argument
to be nonzero. The two branches of the logarithm at a negative real differ by
`2πi` and have the same exponential. Other uses of that logarithm still need
their own cut conditions. A complex logarithm or square root in a binder's
domain is declined. The oracle proves every condition before proving the
statement and keeps each proof for replay.
"""

from __future__ import annotations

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

from lanky.audit import audit_lines
from lanky.prelude import FinType, FnType, Refined, Sort
from lanky.terms import (
    Abs,
    Elementary,
    Exists,
    Extremum,
    Forall,
    HasSum,
    MixedPartial,
    OpaqueCall,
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


#: Whether the printer is writing for a Lean session that has imported Mathlib.
#: The public functions take ``mathlib=`` and set it for the call; the private
#: ones read it, so that every helper a statement goes through prints in one
#: dialect without the flag being threaded through each of them.
_MATHLIB: ContextVar[bool] = ContextVar("lanky_lean_mathlib", default=False)


@contextmanager
def dialect(mathlib: bool | None) -> Iterator[None]:
    """Print in the Mathlib dialect, or in core Lean's, for the duration.

    ``None`` keeps whichever dialect is in effect, which is what a public
    function called from inside another one wants.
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
    """Whether the dialect in effect is Mathlib's."""
    return _MATHLIB.get()


#: The root names of core Lean and Mathlib that the printer and the Lean
#: oracle's tactic scripts write unqualified: the types a variable, a value or
#: a cast is given, and the namespaces of the functions, constants and lemmas
#: they apply (``Int.fdiv``, ``Finset.Ico``, ``Complex.I``, ``Real.exp_add``),
#: and ``starRingEnd``, which Mathlib's complex conjugate is.
#: ``True`` and ``False`` are the propositions a Boolean constant prints as.
#: A variable named like one of them would be what the name means after its
#: binder, so a statement that has one prints them from the root
#: (:func:`global_name`). ``Lanky`` is the namespace lanky declares its
#: theorems in, which a proof names them by.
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

#: The root names a variable of the statement being printed is named like,
#: which are printed from the root while it is printed (see :func:`global_name`).
_SHADOWED: ContextVar[frozenset[str]] = ContextVar("lanky_lean_shadowed", default=frozenset())


@contextmanager
def _shadowing(names: Collection[str]) -> Iterator[None]:
    """Print ``names``, root names a variable shadows, from the root for the duration."""
    token = _SHADOWED.set(frozenset(names))
    try:
        yield
    finally:
        _SHADOWED.reset(token)


def global_name(name: str, shadowed: Collection[str] | None = None) -> str:
    """Lean source for a root declaration, ``Int`` or ``Int.fdiv``, whatever a variable is named.

    The name as it stands, unless its first component is among ``shadowed``,
    the root names some variable of the statement is named like: then it is
    ``_root_.Int``, which names the declaration whatever is bound. After a
    binder ``(Int : Int)`` a bare ``Int`` is the variable, so ``(b : Int)``
    says ``b`` has a value of the variable as its type, which does not
    elaborate, and ``Int.fdiv b 2`` reads ``fdiv`` as a field of it. Only a
    statement with such a variable gets the prefix, so every other statement
    prints as it always did. ``shadowed`` defaults to the names of the
    statement being printed (see :func:`print_lean` and :func:`statement_of`).
    """
    if shadowed is None:
        shadowed = _SHADOWED.get()
    return f"_root_.{name}" if name.split(".", 1)[0] in shadowed else name


def _shadowed_roots(term: Any) -> frozenset[str]:
    """The root names (:data:`ROOT_NAMES`) a name bound or free in ``term`` is spelled like."""
    return frozenset(_mentioned(term)) & ROOT_NAMES


class UnsupportedTerm(NotImplementedError):
    """Raised for a term core Lean cannot express without Mathlib.

    Declining is the point. An oracle that emits source Lean rejects wastes a
    session and reports an elaboration error where the honest answer is "this
    statement is outside the fragment", so :meth:`LeanOracle.can_establish` asks
    the printer first and leaves such a fact to a weaker oracle.
    """


# {{{ precedences, as Lean has them

#: ``∀`` and ``∃`` extend as far to the right as they can.
_QUANT = 10
#: ``→``, right associative.
_ARROW = 20
_OR = 30
_AND = 35
_NOT = 40
#: ``=``, ``<``, ``≤`` and friends.
_CMP = 50
_ADD = 65
_MUL = 70
_POW = 75
#: Function application binds tighter than any operator.
_APP = 1024
_ATOM = 2048


def _parens(text: str, inner: int, outer: int) -> str:
    """Parenthesize when the printed operator binds more loosely than its context."""
    return f"({text})" if inner < outer else text


# }}}


# {{{ names

#: The words Lean reads as keywords, of those a Python name can spell: every
#: token in the parser's table of Lean v4.29.1 that is written like an ASCII
#: identifier, followed by the additional core tokens of v4.33.0-rc1 and the
#: tokens added by ``import Mathlib`` in the pinned project (see :mod:`lanky.mathlib`).
#: Both dialects quote every one of them: quoting a name that needs no quoting
#: changes nothing Lean reads, and the Mathlib dialect prints the core fragment
#: exactly as core Lean does. The Lean tests compare the list with the table
#: of the Lean they run against, so a toolchain that reserves a new word fails
#: them rather than a proof.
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

#: A name Lean reads as it is written, unless it is a keyword: an ASCII letter
#: or ``_``, then ASCII letters, digits and ``_``. Lean's names allow more than
#: this (Greek letters, subscripts, ``'``, ``!`` and ``?``), and a name that
#: uses more is quoted, which costs nothing.
_PLAIN_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def lean_identifier(name: str) -> str:
    """Lean source for the name ``name``, which reads as that name and nothing else.

    A Python name is most often a Lean name as it stands. The exceptions are
    the words Lean reserves (:data:`_KEYWORDS`), which Python accepts as names
    (``def f(fun: Nat)`` has a variable ``fun``, and a theorem may be called
    ``scoped``), and a name with a character outside ASCII letters, digits and
    ``_``, such as ``λ``, a Lean keyword too, or ``é``, which Lean does not
    start a name with. Those are written ``«fun»``, Lean 4's quotation of an
    identifier, which is the same name to Lean and never a keyword.

    Raises:
        UnsupportedTerm: For a name the quotation cannot hold: an empty one,
            or one with ``«``, ``»`` or a character that does not print. No
            Python identifier is one, but a :class:`~lanky.terms.Var` built
            by hand can be.
    """
    if _PLAIN_NAME.fullmatch(name) and name not in _KEYWORDS:
        return name
    if not name or "«" in name or "»" in name or not name.isprintable():
        raise UnsupportedTerm(f"the name {name!r} cannot be written as a Lean identifier")
    return f"«{name}»"


def _mentioned(term: Any) -> set[str]:
    """Every name ``term`` mentions, free or bound, in a body, a guard or a domain."""
    found: set[str] = set()
    stack = [term]
    while stack:
        node = stack.pop()
        if isinstance(node, Var | prim.Variable):
            found.add(node.name)
        elif isinstance(node, Forall | Exists | Sum):
            for var, domain in node.binders:
                found.add(var.name)
                stack.append(domain)
            stack.extend(child for child in (node.body, node.guard) if child is not None)
        elif isinstance(node, Refined):
            stack.append(node.base)
            stack.extend(node.props)
        elif isinstance(node, FinType):
            stack.append(node.bound)
        elif isinstance(node, FnType):
            stack.extend((node.domain, node.codomain))
        elif isinstance(node, prim.ExpressionNode):
            for child in init_args(node):
                stack.extend(child if isinstance(child, tuple) else (child,))
    return found


def _hypothesis_name(index: int, taken: set[str]) -> str:
    """``h{index}``, or ``h{index}_1`` and on while a name in ``taken`` is that.

    ``taken`` holds every name the statement mentions (:func:`_mentioned`),
    and gets the one returned. A hypothesis named like a variable would
    shadow it in the parameters after it, so ``def named(h0: Nat, b: Nat) ->
    h0 + b == b + h0`` would state that a proof plus ``b`` is ``b`` plus a
    proof, and nothing would prove it.
    """
    stem = name = f"h{index}"
    suffix = 1
    while name in taken:
        name = f"{stem}_{suffix}"
        suffix += 1
    taken.add(name)
    return name


# }}}


# {{{ sorts and types

#: The scalar sorts core Lean has, and the Lean type a variable of each gets. A
#: natural is an ``Int`` whose non-negativity is a hypothesis (see
#: :func:`domain_guards`), so that its arithmetic is integer arithmetic.
_SORT_NAMES = {"Nat": "Int", "Int": "Int", "Bool": "Bool", "Prop": "Prop"}

#: The sorts Mathlib adds, as the Mathlib dialect prints them.
_MATHLIB_SORT_NAMES = {"Real": "ℝ", "Complex": "ℂ"}

#: The kinds of number a subterm can be (:func:`_kind`), smallest first: an
#: operation on two of them is carried out in the larger.
_NUMBER_KINDS = ("Int", "Real", "Complex")

#: The field each kind of number divides in, as the Mathlib dialect prints it.
_FIELDS = {"Int": "ℝ", "Real": "ℝ", "Complex": "ℂ"}

#: What the printer knows about the names bound around a subterm: the lanky
#: type of each, read off the binder that bound it.
_Types = Mapping[str, Any]


def lean_type(obj: Any, mathlib: bool | None = None) -> str:
    """The Lean type of a variable of a lanky type.

    A natural is an ``Int`` here, and so is a point of ``Fin[n]``: their bounds
    are hypotheses (:func:`domain_guards`), and their arithmetic is integer
    arithmetic (see the module docstring). ``Real`` and ``Complex`` are ``ℝ``
    and ``ℂ`` in the Mathlib dialect (``mathlib=True``), and are declined in
    core Lean's.

    A family is a function from ``Int``, and its values keep their own type:
    ``Fn[Fin[n], Nat]`` is ``Int → Nat``, and an application of it that is used
    as a number is cast to ``Int`` where it stands (see :func:`_render`). A
    family whose domain is itself a family needs brackets around the domain,
    because ``→`` is right associative: ``Fn[Fn[Fin[n], Nat], Nat]`` is
    ``(Int → Nat) → Nat``, and without the brackets it would read as the
    two-argument ``Int → Int → Nat``, which is a different type and the one a
    family of families already prints as.
    """
    with dialect(mathlib):
        return _lean_type(obj)


def _lean_type(obj: Any) -> str:
    """:func:`lean_type`, in the dialect in effect."""
    if isinstance(obj, Sort):
        name = _SORT_NAMES.get(obj.name)
        if name is None and _in_mathlib():
            name = _MATHLIB_SORT_NAMES.get(obj.name)
        if name is None:
            raise UnsupportedTerm(
                f"the sort {obj.name} has no core-Lean counterpart "
                "(Real needs Mathlib)"
            )
        # Prop is a keyword, and ℝ and ℂ are notations, which no variable shadows
        return global_name(name) if name in ROOT_NAMES else name
    if isinstance(obj, FinType):
        return global_name("Int")
    if isinstance(obj, FnType):
        domain = _lean_type(obj.domain)
        if isinstance(_unrefined(obj.domain), FnType):
            domain = f"({domain})"
        return f"{domain} → {_value_type(obj.codomain)}"
    if isinstance(obj, Refined):
        return _lean_type(obj.base)
    raise UnsupportedTerm(f"cannot print the type {obj!r} in Lean")


def is_natural(obj: Any) -> bool:
    """Whether the inhabitants of a lanky type are naturals.

    ``Nat``, ``Fin[n]`` and a refinement of either. A variable of such a type
    prints as an ``Int`` with ``0 ≤ x`` among its hypotheses, which is what a
    tactic script has to trade back for a ``Nat`` before it can induce on it.
    """
    base = _unrefined(obj)
    return isinstance(base, FinType) or (isinstance(base, Sort) and base.name == "Nat")


def _value_type(obj: Any) -> str:
    """The Lean type of a family's values; a natural value stays a ``Nat``.

    A value is never bound by a binder, so there is nowhere to state its
    non-negativity as a hypothesis, and ``Nat`` says it for free: ``omega``
    knows that ``(f i : Int)`` is not negative when ``f i`` is a ``Nat``.
    Every application used as a number is cast to ``Int``, so the arithmetic is
    integer arithmetic all the same.
    """
    if is_natural(obj):
        return global_name("Nat")
    return _lean_type(obj)


def _unrefined(obj: Any) -> Any:
    """The type a refinement refines, or ``obj`` itself; a refinement prints as its base."""
    while isinstance(obj, Refined):
        obj = obj.base
    return obj


def _scalar_bounds(domain: Any) -> tuple[Any, Any]:
    """What a binder's domain says about the value of its variable.

    ``(lower, upper)`` as terms, with ``None`` where there is no bound. A
    refinement is read through to its base: its propositions may well pin the
    variable down further, but only the base is a bound this module can use
    without a solver.
    """
    if isinstance(domain, Refined):
        return _scalar_bounds(domain.base)
    if isinstance(domain, FinType):
        return 0, domain.bound - 1
    if isinstance(domain, Sort) and domain.name == "Nat":
        return 0, None
    return None, None


def domain_guards(
    var: Var, domain: Any, types: _Types | None = None, mathlib: bool | None = None
) -> list[str]:
    """The propositions a binder's domain imposes on its variable.

    ``Nat`` gives ``0 ≤ n`` and ``Fin[n]`` gives ``0 ≤ i`` and ``i < n``,
    because both print as ``Int`` (:func:`lean_type`); a refinement gives its
    base's guards and then its own propositions; any other sort gives nothing,
    because the Lean type already says it.

    ``types`` gives the lanky type of every name bound around the binder (see
    :func:`_render`). A ``Fin`` bound is read with those names, and a
    refinement's propositions with the variable itself added, since they are
    about that variable. ``mathlib`` picks the dialect they are printed in.

    Each proposition is printed to stand to the left of an arrow, as a
    universal's guard and a theorem's hypothesis do, which needs no brackets
    around a disjunction.
    """
    with dialect(mathlib):
        return _domain_guards(var, domain, types or {})


def _domain_guards(
    var: Var, domain: Any, types: _Types, outer: int = _ARROW + 1
) -> list[str]:
    """:func:`domain_guards`, in the dialect in effect.

    ``outer`` is the precedence a refinement's proposition is printed at: the
    left of an arrow by default, and a conjunct (``_AND + 1``) for an
    existential, whose conditions are joined to its body with ``∧``, which
    binds more tightly than the ``∨`` of a disjunction (#61).
    """
    name = _render(var, _CMP + 1, types)
    if isinstance(domain, Sort) and domain.name == "Nat":
        return [f"0 ≤ {name}"]
    if isinstance(domain, FinType):
        if _in_mathlib():
            _require_integer_bound(domain, types)
        return [f"0 ≤ {name}", f"{name} < {_render(domain.bound, _CMP + 1, types)}"]
    if isinstance(domain, Refined):
        inner = {**types, var.name: domain}
        return _domain_guards(var, domain.base, types, outer) + [
            _render_prop(p, outer, inner) for p in domain.props
        ]
    return []


# }}}


# {{{ expressions

#: lanky comparison operators and the Lean relations that mean the same.
_RELATIONS = {
    "==": "=",
    "!=": "≠",
    "<": "<",
    "<=": "≤",
    ">": ">",
    ">=": "≥",
}


def _integral(value: Any) -> Any:
    """An integral ``Fraction`` as the ``int`` it equals; anything else as it is.

    ``Fraction(2, 1)`` prints as the numeral ``2``, so every rule that treats
    an integer literal specially has to see it as one: the ``Int`` ascription
    of a power's base, a literal exponent, a positive literal divisor, and a
    negative summand read back as a subtraction. The base is the one that
    matters: without its ascription ``1 - Fraction(2, 1) ** n >= 0`` printed
    over ``Nat``, where Lean proves it with truncated subtraction and Python
    refutes it at ``n = 1``. A term's operators take a ``Fraction`` operand
    as they take an ``int`` (#76), so ``Fraction(2, 1) ** n`` written in an
    annotation holds one, as a term built node by node can.
    """
    if isinstance(value, Fraction) and value.denominator == 1:
        return int(value)
    return value


def _render_number(value: Any) -> str:
    """Print a numeric literal, refusing the ones that need a field."""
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
            f"the floating-point literal {value} has no core-Lean sort "
            "(Real needs Mathlib)"
        )
    raise UnsupportedTerm(f"cannot print the literal {value!r} in Lean")


def _rational_text(value: Fraction) -> str:
    """``p / q``, or ``p`` when the rational is an integer, with no ascription."""
    if value.denominator == 1:
        return str(value.numerator)
    return f"{value.numerator} / {value.denominator}"


def _exact(value: float) -> Fraction:
    """The rational number a finite ``float`` is, refusing an infinity or a NaN."""
    if value != value or value in (float("inf"), float("-inf")):
        raise UnsupportedTerm(f"the floating-point value {value} is not a real number")
    return Fraction(value)


def _field_literal(value: Fraction | float | complex) -> str:
    """Print a rational, float or complex literal in the Mathlib dialect.

    A float is the dyadic rational Python holds, not the decimal it was
    written as: ``0.1`` is ``3602879701896397 / 36028797018963968``, which is
    what the file computes with. It is ascribed ``ℝ`` whatever its value, since
    a bare integral numeral would take the type of its neighbours, ``Nat`` among
    them (see the module docstring). A complex literal is its two parts around
    ``Complex.I``.
    """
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
    """Recognize ``(-1) * x`` so that a sum of it prints as a subtraction."""
    child = _integral(child)
    if isinstance(child, prim.Product) and child.children:
        first = _integral(child.children[0])
        if isinstance(first, int) and first == -1:
            rest = child.children[1:]
            if len(rest) == 1:
                return True, rest[0]
            return True, prim.Product(rest)
    if isinstance(child, int) and not isinstance(child, bool) and child < 0:
        return True, -child
    return None


def _render_sum(expr: prim.Sum, types: _Types) -> str:
    """Print an addition, reading a negated summand back as a subtraction.

    Subtraction is not a node: pymbolic builds ``a - b`` as a sum with ``(-1) *
    b`` in it, and it prints as the ``-`` it was written as. Every operand is an
    ``Int`` (see the module docstring), so this is integer subtraction, which is
    what the property tester computes too; association does not matter to it,
    which is why the flattened sum can be printed as it stands.
    """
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
    """Whether a divisor is an integer literal that is plainly above zero."""
    expr = _integral(expr)
    return isinstance(expr, int) and not isinstance(expr, bool) and expr > 0


def _render_division(expr: prim.FloorDiv | prim.Remainder, outer: int, types: _Types) -> str:
    """Print ``//`` or ``%`` with Python's rounding, which is floor rounding.

    ``Int.fdiv`` and ``Int.fmod`` round toward negative infinity as Python's
    ``//`` and ``%`` do, so they are what a divisor gets whose sign Lean cannot
    see. A positive literal divisor prints as ``/`` and ``%`` instead. Lean's
    ``Int`` division is Euclidean (``Int.ediv`` and ``Int.emod``), which for a
    positive divisor is floor division and its remainder exactly, and ``omega``
    reasons about it where it knows nothing of ``Int.fdiv``. A zero divisor
    prints as ``Int.fdiv x 0``, which Lean evaluates to ``0`` where Python
    raises; :mod:`lanky.semantics` records that gap.

    In the Mathlib dialect both operands have to be integers, and the literal
    form is ascribed, ``(n / 2 : ℤ)``: next to a real it would otherwise be
    real division of the cast ``n`` (see the module docstring).
    """
    floor = isinstance(expr, prim.FloorDiv)
    if _in_mathlib():
        _require_integers(expr, types)
    if _is_positive_literal(expr.denominator):
        symbol = "/" if floor else "%"
        text = (
            f"{_render(expr.numerator, _MUL, types)} {symbol} "
            f"{_render(expr.denominator, _MUL + 1, types)}"
        )
        if _in_mathlib():
            # a leaf of type ℤ, which a real tree around it casts whole
            return f"({text} : ℤ)"
        return _parens(text, _MUL, outer)
    function = global_name("Int.fdiv" if floor else "Int.fmod")
    text = (
        f"{function} {_render(expr.numerator, _ATOM, types)} "
        f"{_render(expr.denominator, _ATOM, types)}"
    )
    return _parens(text, _APP, outer)


def _application_type(expr: Any, types: _Types) -> Any:
    """The lanky type of an application's value, when its family is in scope.

    ``f(i)(j)`` for an ``f : Fn[Fin[n], Fn[Fin[m], Nat]]`` is a ``Nat``, and
    ``f(i)`` alone is a family. ``None`` when the head is not a family the
    statement binds, as in an open term, or when the chain applies it more
    often than its type allows, which :func:`check_applications` refuses.
    """
    found = _spine(expr)
    if found is None:
        return None
    name, arguments = found
    current = types.get(name)
    for _ in arguments:
        base = _unrefined(current)
        if not isinstance(base, FnType):
            return None
        current = base.codomain
    return current


def _application_text(expr: prim.Call | prim.Subscript, types: _Types) -> str:
    """Print an application as Lean writes one, ``f a b``, with no cast."""
    if isinstance(expr, prim.Call):
        head, arguments = expr.function, tuple(expr.parameters)
    else:
        head = expr.aggregate
        arguments = expr.index if isinstance(expr.index, tuple) else (expr.index,)
    args = " ".join(_render(arg, _ATOM, types) for arg in arguments)
    return f"{_render(head, _APP, types)} {args}"


def _render_exponent(expr: Any, types: _Types) -> str:
    """Print an exponent, which Lean's ``^`` on ``Int`` takes as a ``Nat``.

    A non-negative literal elaborates as a ``Nat`` as it stands. A natural
    variable is an ``Int`` in the printed statement, and ``n.toNat`` is ``n``
    given the ``0 ≤ n`` among its hypotheses. A family's natural value is a
    ``Nat`` already and is printed without its cast. An affine expression in
    natural variables with non-negative coefficients and constant is itself
    natural, so its integer value can also be converted with ``.toNat``.

    Raises:
        UnsupportedTerm: When the exponent cannot be shown to be natural.
    """
    expr = _integral(expr)
    if isinstance(expr, int) and not isinstance(expr, bool) and expr >= 0:
        return str(expr)
    if isinstance(expr, Var | prim.Variable) and is_natural(types.get(expr.name)):
        return f"{lean_identifier(expr.name)}.toNat"
    if isinstance(expr, prim.Call | prim.Subscript) and is_natural(
        _application_type(expr, types)
    ):
        return _application_text(expr, types)
    form = _affine(expr)
    if (
        form is not None
        and all(coefficient >= 0 for coefficient in form.values())
        and all(is_natural(types.get(name)) for name in free_variables(expr))
    ):
        value = _render(expr, _QUANT, types)
        if _closed_arithmetic(expr):
            value = f"{value} : {global_name('Int')}"
        return f"({value}).toNat"
    shown_natural = _PROOF_EXPONENTS.get()
    if shown_natural is not None and shown_natural(expr):
        # inside a step of a proof, where the case shows the exponent is a
        # natural (see proof_exponents)
        return f"({_render(expr, _QUANT, types)}).toNat"
    raise UnsupportedTerm(
        f"the exponent {render(expr)} is not known to be natural: Lean's ^ on Int "
        "takes a Nat, and a negative exponent is a float in Python"
    )


#: Inside a step of a written proof, what says an exponent is a natural; ``None``
#: when only the type and its affine bounds can establish that (see proof_exponents).
_PROOF_EXPONENTS: ContextVar[Any] = ContextVar("lanky_lean_proof_exponents", default=None)


@contextmanager
def proof_exponents(shown_natural: Any) -> Iterator[None]:
    """Print an exponent ``shown_natural`` says is a natural as ``(e).toNat``, inside a step.

    A statement declines an exponent its types cannot show is natural
    (:func:`_render_exponent`): ``x ** (n - 1)``
    could be a negative power, where Python's ``**`` answers a float. Inside
    a step of a proof the case may show ``n - 1 >= 0``, and the step is
    printed under this, with ``shown_natural`` the case's judgement
    (as :mod:`lanky.proofs.compile` reads the case). A wrong judgement prints
    a term Lean reads as another power, which can only make the step fail:
    the step's goal and its facts are the claim's and the hypotheses',
    stated by the printer without this.
    """
    token = _PROOF_EXPONENTS.set(shown_natural)
    try:
        yield
    finally:
        _PROOF_EXPONENTS.reset(token)


def _render_base(expr: Any, types: _Types) -> str:
    """Print the base of a power, ascribing ``Int`` to a literal one.

    Lean gives a numeral the type its neighbours have, and ``Nat`` when none
    of them has one. A variable that appears only in an exponent is printed as
    ``n.toNat``, a ``Nat``, which gives the base no type at all, so ``1 - 2 **
    m >= 0`` would elaborate as a statement about ``Nat``, where the
    subtraction truncates and the claim is true, while Python computes ``-1``
    at ``m = 1``. Ascribing the literal base, ``(2 : Int) ^ m.toNat``, gives
    every numeral around it the type ``Int``. So is a base of literals alone,
    ``(1 - 2 : Int) ^ m.toNat``, which only a term built node by node holds,
    since Python computes ``(1 - 2)`` before lanky sees it: bare, ``(1 - 2) ^
    m.toNat ≥ 0`` is ``0 ^ m.toNat ≥ 0`` over ``Nat``, which Lean proves. Any
    other base is typed already: it has a variable, a cast or a call in it
    that is an ``Int``, or it is a power whose own base this rule has typed.
    An integral ``Fraction`` is the ``int`` it equals (:func:`_integral`), and
    is ascribed the same way.
    """
    expr = _integral(expr)
    if isinstance(expr, int) and not isinstance(expr, bool):
        return f"({expr} : {global_name('Int')})"
    if _closed_arithmetic(expr):
        return f"({_render(expr, _QUANT, types)} : {global_name('Int')})"
    return _render(expr, _POW + 1, types)


# {{{ the Mathlib dialect: kinds of number, and what only it prints


def _sort_kind(obj: Any) -> str:
    """What a variable of a lanky type is as a number: ``Int``, ``Real`` or ``Complex``.

    A natural, an integer and a point of ``Fin`` are all integers (see the
    module docstring). ``Prop`` for a truth value, and ``Int`` for anything
    this cannot read, such as a family used without being applied, which is
    not a number in any case and meets no operation that would care.
    """
    base = _unrefined(obj)
    if isinstance(base, Sort):
        if base.name in ("Real", "Complex"):
            return base.name
        if base.name in ("Bool", "Prop"):
            return "Prop"
    return "Int"


def _widest(kinds: Any) -> str:
    """The largest kind of number among ``kinds``, which an operation on them is in."""
    found = [kind for kind in kinds if kind in _NUMBER_KINDS]
    return max(found, key=_NUMBER_KINDS.index) if found else "Int"


def _kind(expr: Any, types: _Types) -> str:
    """What ``expr`` is as a number: ``Int``, ``Real`` or ``Complex``, or ``Prop``.

    The printer needs to know where the coercions Lean would insert could
    change a meaning (see the module docstring), and this is how it knows: a
    variable is what its binder says, a literal what Python made it, an
    arithmetic operation the widest of its operands, a true division at least
    real, and an application what its family's codomain is. A name nothing in
    scope binds, a free variable of an open term, counts as an integer, which
    is how core Lean's printer has always read it.
    """
    if isinstance(expr, bool):
        return "Prop"
    if isinstance(expr, Var | prim.Variable):
        return _sort_kind(types.get(expr.name))
    expr = _integral(expr)
    if isinstance(expr, int):
        return "Int"
    if isinstance(expr, Fraction | float):
        return "Real"
    if isinstance(expr, complex):
        return "Complex"
    if isinstance(expr, prim.Comparison | prim.LogicalAnd | prim.LogicalOr | prim.LogicalNot):
        return "Prop"
    if isinstance(expr, Forall | Exists | _OffTheCut):
        return "Prop"
    if isinstance(expr, MixedPartial):
        return "Real"
    if isinstance(expr, HasSum):
        return "Prop"
    if isinstance(expr, prim.Sum | prim.Product):
        return _widest(_kind(child, types) for child in expr.children)
    if isinstance(expr, prim.Power):
        return _widest([_kind(expr.base, types)])
    if isinstance(expr, prim.FloorDiv | prim.Remainder):
        return "Int"
    if isinstance(expr, prim.Quotient):
        return _widest(["Real", _kind(expr.numerator, types), _kind(expr.denominator, types)])
    if isinstance(expr, Abs):
        return "Int" if _kind(expr.operand, types) == "Int" else "Real"
    if isinstance(expr, Extremum):
        return _widest(_kind(argument, types) for argument in expr.arguments)
    if isinstance(expr, OpaqueCall):
        return _sort_kind(expr.symbol.signature.entries)
    if isinstance(expr, Elementary):
        argument = _kind(expr.argument, types)
        if expr.function in _PARTS:
            # a part of a complex number is real, and of a real number or an
            # integer the number itself (or 0), of its kind
            if expr.function == "conj" or argument != "Complex":
                return argument
            return "Real"
        return "Complex" if argument == "Complex" else "Real"
    if isinstance(expr, Sum):
        inner = dict(types)
        for var, domain in expr.binders:
            inner[var.name] = domain
        return _kind(expr.body, inner)
    if isinstance(expr, prim.Call | prim.Subscript):
        return _sort_kind(_application_type(expr, types))
    return "Int"


def _require_integers(expr: prim.FloorDiv | prim.Remainder, types: _Types) -> None:
    """Refuse a floor division or a remainder whose operands are not both integers.

    Python's ``//`` and ``%`` take floats as well, where ``x // 1`` is the floor
    of ``x`` as a float; Lean's ``Int.fdiv`` and ``Int.fmod`` do not, and
    printing them over a cast ``x`` would be a different operation.
    """
    for operand in (expr.numerator, expr.denominator):
        kind = _kind(operand, types)
        if kind != "Int":
            raise UnsupportedTerm(
                f"{render(expr)} is floor division or a remainder of a {kind} "
                f"operand ({render(operand)}), which Python computes in floating "
                "point and Lean's Int.fdiv and Int.fmod do not take"
            )


def _require_integer_bound(domain: FinType, types: _Types) -> None:
    """Refuse a ``Fin`` whose bound is not an integer.

    The tester walks ``Fin[x]`` as ``range(int(x))``, which truncates a real
    ``x``, while the guard ``i < x`` over a cast ``i`` does not: ``Fin[2.5]``
    has two points in Python and three in Lean. Core Lean cannot print a real
    bound at all; the Mathlib dialect could, and must not.
    """
    kind = _kind(domain.bound, types)
    if kind != "Int":
        raise UnsupportedTerm(
            f"{domain} has a {kind} bound, which Python truncates to an integer "
            "and Lean would compare the index with as it stands"
        )


def _render_quotient(expr: prim.Quotient, outer: int, types: _Types) -> str:
    """Print true division as division in ``ℝ``, or in ``ℂ`` when a side is complex.

    Python's ``/`` never divides integers as integers: ``7 / 2`` is ``3.5``.
    Ascribing the numerator to the field makes Lean divide there too, since
    the division is then in the widest type among its leaves.
    """
    kind = _widest([_kind(expr.numerator, types), _kind(expr.denominator, types)])
    text = (
        f"({_render(expr.numerator, _QUANT, types)} : {_FIELDS[kind]}) / "
        f"{_render(expr.denominator, _MUL + 1, types)}"
    )
    return _parens(text, _MUL, outer)


def _render_abs(expr: Abs, types: _Types) -> str:
    """Print ``|x|``, or ``‖z‖`` for a complex ``z``, the modulus Python's ``abs`` gives.

    An operand of integer literals alone, which only a term built node by node
    holds, is ascribed ``ℤ`` (see :func:`_closed_arithmetic`): ``abs`` takes
    its type from its operand, so bare, ``|1 - 2| = 0`` is a truncated ``Nat``
    subtraction Lean proves, while Python computes ``abs(-1) == 0``, false.
    """
    inner = _render(expr.operand, _QUANT, types)
    if _closed_arithmetic(expr.operand):
        return f"|({inner} : ℤ)|"
    if _kind(expr.operand, types) == "Complex":
        return f"‖{inner}‖"
    if "|" in inner:
        # bars nest ambiguously, so an inner absolute value gets brackets
        inner = f"({inner})"
    return f"|{inner}|"


def _render_extremum(expr: Extremum, outer: int, types: _Types) -> str:
    """Print ``max(a, b, c)`` as ``max (max a b) c``, Lean's ``max`` of two, and ``min`` alike.

    Core Lean orders the naturals and the integers, and Mathlib the reals;
    complex numbers have no order, in Lean as in Python, so ``max`` of one
    is declined.
    """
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
        # by position: in max(x, y, y) both y are one term, and an identity
        # test would take the first for the last and leave max max x y y
        if index < len(rest) - 1:
            text = f"({text})"
    return _parens(text, _APP, outer)


#: What each elementary function is called in Mathlib, for a real argument and
#: for a complex one.
_ELEMENTARY = {
    "exp": ("Real.exp", "Complex.exp"),
    "log": ("Real.log", "Complex.log"),
    "sqrt": ("Real.sqrt", "Complex.sqrt"),
}

#: What each part of a complex number is called in Mathlib: the real part, the
#: imaginary part and the conjugate, which ``starRingEnd ℂ`` is.
_PARTS = {
    "real": "Complex.re",
    "imag": "Complex.im",
    "conj": "starRingEnd",
}

#: The functions with a branch cut on the complex plane, what each is called
#: where the printer says why a statement is declined, and where its cut is:
#: a logarithm's takes zero in, where ``cmath.log`` has no value.
_CUT_FUNCTIONS = {
    "log": ("logarithm", "the non-positive real axis"),
    "sqrt": ("square root", "the negative real axis"),
}


def _render_elementary(expr: Elementary, outer: int, types: _Types) -> str:
    """Print ``exp``, ``log`` or ``sqrt`` as Mathlib's function of the argument's kind.

    An integer argument is cast to ``ℝ`` by Lean where it is applied, which is
    what Python's ``math.exp(n)`` does too. A complex argument gets the
    complex function, the principal branch for the logarithm and the square
    root, which is ``cmath``'s off the branch cut. A literal on the cut, or
    the logarithm of a complex zero, is declined here (see *the branch cut*
    in the module docstring); any other complex argument is printed, and the
    statement carries a side condition that keeps it off the cut
    (:attr:`LeanStatement.side_conditions`). The complex exponential is
    entire, and has no cut to disagree about. An
    :class:`~lanky.terms.Elementary` built by hand with any other function is
    declined.

    A part of a complex number is ``Complex.re z``, ``Complex.im z`` or
    ``(starRingEnd ℂ) z`` (:func:`_render_part`).
    """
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
        # A direct logarithm still refuses a literal on the cut. Under exp
        # either branch has the same image, except at zero where cmath raises.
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


def _render_part(expr: Elementary, outer: int, types: _Types) -> str:
    """Print ``real(z)``, ``imag(z)`` or ``conj(z)`` as Mathlib's part of ``z``.

    Of a complex argument, ``Complex.re z``, ``Complex.im z`` and
    ``(starRingEnd ℂ) z``. Of a real number or an integer they are what
    Python's ``.real``, ``.imag`` and ``.conjugate()`` are, the argument
    itself and ``0``, which is printed as such: ``Complex.re`` of a real
    ``x`` would be of ``x`` cast to ``ℂ``, which is ``x`` too, with a cast
    in the way of every tactic.

    Of anything else, a truth value or a family not applied, Python has no
    part (:func:`lanky.terms.elementary_value` raises), so it is declined:
    ``imag(b)`` printed as ``0`` would let Lean prove what Python cannot
    evaluate.
    """
    kind = _kind(expr.argument, types)
    argument = expr.argument
    family = isinstance(argument, Var | prim.Variable) and isinstance(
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
    argument = _render(expr.argument, _ATOM, types)
    if expr.function == "conj":
        return _parens(f"({global_name('starRingEnd')} ℂ) {argument}", _APP, outer)
    return _parens(f"{global_name(_PARTS[expr.function])} {argument}", _APP, outer)


def _exp_of_complex_log(expr: Elementary, types: _Types) -> bool:
    return (
        expr.function == "exp"
        and isinstance(expr.argument, Elementary)
        and expr.argument.function == "log"
        and _kind(expr.argument.argument, types) == "Complex"
    )


def _literal_on_the_cut(function: str, argument: Any) -> bool:
    """Whether a literal argument of a complex ``log`` or ``sqrt`` is on its branch cut.

    The cut is the non-positive real axis for the logarithm, zero included,
    where ``cmath.log`` raises, and the negative real axis for the square
    root, which is ``0`` at ``0`` in Python and in Lean. Anything but a
    literal is not looked at here, and is left to a side condition.
    """
    if function not in _CUT_FUNCTIONS or not isinstance(argument, complex):
        return False
    if argument.imag != 0:
        return False
    return argument.real <= 0 if function == "log" else argument.real < 0


@expr_dataclass(eq=False)
class _OffTheCut(prim.ExpressionNode):
    """The proposition that ``argument`` is off the branch cut of ``function``.

    Not a lanky term: it is the body of a side condition, which only the
    printer builds (:func:`_side_conditions`) and only the printer prints, as
    ``0 < Complex.re a ∨ Complex.im a ≠ 0`` for ``log``, which leaves out zero
    too, and ``0 ≤ Complex.re a ∨ Complex.im a ≠ 0`` for ``sqrt``. It is a
    pymbolic node so that every walk of a term (its free variables, the names
    it mentions, the applications of a family in it) goes through
    ``argument`` as it would through any operand.
    """

    function: str
    argument: Any


def _render_off_the_cut(expr: _OffTheCut, outer: int, types: _Types) -> str:
    """Print the side condition that a complex argument is off its branch cut."""
    argument = _render(expr.argument, _ATOM, types)
    relation = "<" if expr.function == "log" else "≤"
    text = (
        f"0 {relation} {global_name('Complex.re')} {argument} ∨ "
        f"{global_name('Complex.im')} {argument} ≠ 0"
    )
    return _parens(text, _OR, outer)


def _side_conditions(term: Any) -> list[Any]:
    """The conditions under which the printed complex operations agree with Python.

    Each condition carries the surrounding binders and established guards.
    A bare logarithm or square root requires an off-cut argument. An
    exponential of a logarithm needs a nonzero argument. A true existential
    can exhibit one safe witness for all reads in its predicate.

    Raises:
        UnsupportedTerm: For a complex logarithm or square root in a binder's
            domain, a refinement predicate say, which the side condition
            would have to quantify over the binder it is about.
    """
    found: list[Any] = []
    _collect_cuts(term, (), _free_scope(term), found)
    return found


def _collect_cuts(
    expr: Any,
    context: tuple[tuple[Any, Any], ...],
    types: _Types,
    found: list[Any],
) -> None:
    """Add to ``found`` the side condition of every complex ``log`` and ``sqrt`` in ``expr``.

    ``context`` is the ``(binders, guard)`` of every quantifier and reduction
    around ``expr``, outermost first, the guard ``None`` where it has not been
    evaluated yet, and ``types`` the scope the printer would have there.
    """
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
    for child in init_args(expr):
        for item in child if isinstance(child, tuple) else (child,):
            _collect_cuts(item, context, types, found)


def _add_condition(
    condition: Any, context: tuple[tuple[Any, Any], ...], found: list[Any]
) -> None:
    for binders, guard in reversed(context):
        condition = Forall(binders, condition, guard)
    if not any(structurally_equal(condition, seen) for seen in found):
        found.append(condition)


def _refuse_cuts_in_domain(var: Var, domain: Any, types: _Types) -> None:
    """Decline a complex ``log`` or ``sqrt`` in what a binder's domain carries.

    A refinement predicate is about the variable being bound, which a side
    condition would have to quantify over before its own refinement holds, and
    a ``Fin`` bound or a family type with a complex logarithm in it is not
    something a statement needs. Declining costs a proof at worst.
    """
    for node in _domain_terms(domain):
        found: list[Any] = []
        _collect_cuts(node, (), types, found)
        if found:
            raise UnsupportedTerm(
                f"the domain of {var.name} ({domain}) takes a complex logarithm or "
                "square root, which lanky cannot keep off its branch cut there"
            )


def _domain_terms(domain: Any) -> list[Any]:
    """The expressions a binder's domain carries: refinement predicates, bounds, family types."""
    if isinstance(domain, Refined):
        return [*_domain_terms(domain.base), *domain.props]
    if isinstance(domain, FinType):
        return [domain.bound]
    if isinstance(domain, FnType):
        return [*_domain_terms(domain.domain), *_domain_terms(domain.codomain)]
    return []


def elementary_arguments(term: Any) -> list[tuple[Elementary, str]]:
    """Every ``exp``, ``log`` and ``sqrt`` in ``term``, with what its argument is as a number.

    ``Int``, ``Real`` or ``Complex``, as the Mathlib dialect reads the argument
    where the function is applied, which is what decides between ``Real.log``
    and ``Complex.log`` (see :func:`_render_elementary`): so
    :mod:`lanky.semantics` notes the gaps of the function that is printed. A
    body, a guard and every expression a binder's domain carries are walked,
    each under the binders around it.
    """
    found: list[tuple[Elementary, str]] = []
    _walk_elementary(term, _free_scope(term), found)
    return found


def _walk_elementary(expr: Any, types: _Types, found: list[tuple[Elementary, str]]) -> None:
    """Add to ``found`` every elementary function in ``expr``, read in the scope ``types``."""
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
    for child in init_args(expr):
        for item in child if isinstance(child, tuple) else (child,):
            _walk_elementary(item, types, found)


def _render_reduction(expr: Sum, outer: int, types: _Types) -> str:
    """Print a reduction as Mathlib's ``∑``, one ``Finset.Ico`` per binder.

    ``Fin[n]`` is ``Finset.Ico (0 : ℤ) n``, so the binder is an integer as a
    quantifier's is, and ``n`` below ``0`` gives the empty sum Python's
    ``range`` gives. The ascription is what makes the binder an integer when
    the bound is a literal, and a body of integer literals alone, a numeral or
    arithmetic on numerals (see :func:`_closed_arithmetic`), is ascribed too,
    which makes the sum an integer: without them Lean reads both as naturals,
    whose subtraction truncates (see the module docstring). A
    refinement of the domain, and the generator's guard on the last binder,
    filter it with ``with``. The body extends as far right as it can, so a sum
    that is an operand is bracketed.

    Raises:
        UnsupportedTerm: For a binder over anything but ``Fin`` or a
            refinement of it: a sum over ``Nat`` has no finite extent.
    """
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
    for position in reversed(range(len(expr.binders))):
        var, domain = expr.binders[position]
        _require_integer_bound(_unrefined(domain), layers[position])
        bound = _render(_unrefined(domain).bound, _ATOM, layers[position])
        conditions = []
        refined = domain
        while isinstance(refined, Refined):
            conditions = [
                _render_prop(p, _AND + 1, layers[position + 1]) for p in refined.props
            ] + conditions
            refined = refined.base
        if position == len(expr.binders) - 1:
            conditions += [_render_prop(guard, _AND + 1, inner) for guard in guards]
        condition = f" with {' ∧ '.join(conditions)}" if conditions else ""
        text = (
            f"∑ {lean_identifier(var.name)} ∈ {global_name('Finset.Ico')} (0 : ℤ) "
            f"{bound}{condition}, {text}"
        )
    return _parens(text, _QUANT, outer)


# }}}


def _render_quantifier(expr: Forall | Exists, outer: int, types: _Types) -> str:
    """Print ``∀`` or ``∃`` one binder at a time, each guard next to its binder.

    Nesting the binders rather than grouping them keeps every guard beside the
    variable it constrains, which is how a Lean user writes it and how the
    oracle's ``intro`` list lines up with the statement. Each binder's guards
    are printed with the binders before it in scope, and the body and the
    generator's guard with all of them.

    A universal's conditions are joined to its body with ``→``, which binds
    more loosely than any connective, and an existential's with ``∧``, which
    binds more tightly than ``∨``. So an existential's conditions are printed
    as conjuncts: a guard or a refinement that is a disjunction is bracketed.
    Printed at an arrow's antecedent, as a universal's are, ``any(x == -1 for
    x in Fin[3] if (x > 5) | (x < 1))`` read ``∃ x : Int, 0 ≤ x ∧ x < 3 ∧ x >
    5 ∨ x < 1 ∧ x = -1``, which Lean reads as a disjunction that ``x = -1``
    satisfies, and proved a statement Python refutes (#61).
    """
    universal = isinstance(expr, Forall)
    word = "∀" if universal else "∃"
    # where a condition stands: an arrow's antecedent, or a conjunct
    condition_outer = _ARROW + 1 if universal else _AND + 1
    guards = list(conjuncts(expr.guard))
    layers = [dict(types)]
    for var, domain in expr.binders:
        layers.append({**layers[-1], var.name: domain})
    inner = layers[-1]
    if not expr.binders:
        # A closed statement whose hypotheses are its only parameters: there is
        # no variable to quantify, but the guard is still the antecedent and
        # dropping it would print a strictly stronger claim than was written.
        text = _render_prop(expr.body, _ARROW if universal else _AND + 1, inner)
        for guard in reversed(guards):
            joiner = "→" if universal else "∧"
            text = f"{_render_prop(guard, condition_outer, inner)} {joiner} {text}"
        if not guards:
            return _render_prop(expr.body, outer, inner)
        return _parens(text, _ARROW if universal else _AND, outer)
    # A universal's body is the rightmost thing in the formula, and an arrow is
    # right associative, so it never needs brackets; an existential's body sits
    # to the right of a conjunction, where a quantifier would swallow the rest.
    text = _render_prop(expr.body, _QUANT if universal else _AND + 1, inner)
    for position in reversed(range(len(expr.binders))):
        var, domain = expr.binders[position]
        conditions = _domain_guards(var, domain, layers[position], condition_outer)
        if position == len(expr.binders) - 1:
            conditions += [_render_prop(guard, condition_outer, inner) for guard in guards]
        if universal:
            for condition in reversed(conditions):
                text = f"{condition} → {text}"
        else:
            for condition in reversed(conditions):
                text = f"{condition} ∧ {text}"
        text = f"{word} {lean_identifier(var.name)} : {_lean_type(domain)}, {text}"
    return _parens(text, _QUANT, outer)


def _render_prop(expr: Any, outer: int, types: _Types) -> str:
    """Print a term that stands where Lean expects a proposition.

    The one term that reads differently in the two positions is a Boolean
    constant. ``-> 1 == 2`` is answered by Python while the annotation is
    evaluated, so the statement lanky holds is the ``bool`` ``False``, and the
    proposition that says so in Lean is ``False`` and not the ``Bool`` literal
    ``false``: the literal elaborates as a proposition only through the
    ``Bool``-to-``Prop`` coercion, which is a second reading of the statement
    where lanky means exactly one. In a value position, as an operand of a
    comparison, ``false`` is still what is printed.
    """
    if isinstance(expr, bool):
        return global_name("True" if expr else "False")
    return _render(expr, outer, types)


def _render(expr: Any, outer: int, types: _Types) -> str:
    """Print ``expr`` as Lean source, parenthesized for a context of ``outer``.

    ``types`` maps the names bound around ``expr`` to their lanky types. It is
    what tells an application of a family with natural values, which is cast
    to ``Int`` where it is used as a number, from anything else; a name it does
    not know, a free variable of an open term, is printed as it stands. A name
    is quoted where Lean would read it as something else (:func:`lean_identifier`).
    """
    if isinstance(expr, Var | prim.Variable):
        return lean_identifier(expr.name)
    expr = _integral(expr)
    if isinstance(expr, int | float | Fraction | bool | complex):
        text = _render_number(expr)
        if isinstance(expr, bool) and text in types:
            # a variable named ``true`` is in scope, and the bare literal
            # would be that variable (see the module docstring)
            text = global_name(f"Bool.{text}")
        # an ascribed literal is bracketed already, whatever its sign
        atomic = text.startswith("(") or not _is_negative(expr)
        return _parens(text, _ATOM if atomic else _ADD, outer)
    if expr is None:
        raise UnsupportedTerm("cannot print an empty term in Lean")
    if isinstance(expr, Forall | Exists):
        return _render_quantifier(expr, outer, types)
    if isinstance(expr, MixedPartial):
        from lanky.prelude import Complex

        if not _in_mathlib():
            raise UnsupportedTerm("mixed partial derivatives need Mathlib's iteratedFDeriv")
        inner = dict(types, **{expr.variable.name: Complex})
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
            f"({_render(expr.point, _QUANT, types)} : ℂ) ({directions})", _APP, outer,
        )
    if isinstance(expr, HasSum):
        from lanky.prelude import Nat

        series = expr.series
        if not _in_mathlib():
            raise UnsupportedTerm("series convergence needs Mathlib's HasSum")
        if (not isinstance(series, Sum) or len(series.binders) != 1
                or series.binders[0][1] is not Nat or series.guard is not None):
            raise UnsupportedTerm("HasSum requires an unguarded series over Nat")
        var, domain = series.binders[0]
        name = lean_identifier(var.name)
        inner = dict(types, **{var.name: domain})
        kinds = (_kind(series.body, inner), _kind(expr.limit, types))
        if "Prop" in kinds:
            raise UnsupportedTerm("a series and its limit must have numeric values")
        scalar = "ℂ" if "Complex" in kinds else "ℝ"
        body = _render(series.body, _QUANT, inner)
        limit = _render(expr.limit, _QUANT, types)
        # Lanky's nonnegative indices use integer arithmetic, including subtraction.
        return _parens(
            f"{global_name('HasSum')} (fun {name} : {global_name('Nat')} => "
            f"let {name} : {global_name('Int')} := {global_name('Int.ofNat')} {name}; "
            f"({body} : {scalar})) ({limit} : {scalar})", _APP, outer,
        )
    if isinstance(expr, Sum):
        if _in_mathlib():
            return _render_reduction(expr, outer, types)
        raise UnsupportedTerm(
            "a reduction needs Finset.sum, which is Mathlib; core Lean cannot "
            "state it"
        )
    if isinstance(expr, Abs):
        if _in_mathlib():
            return _render_abs(expr, types)
        raise UnsupportedTerm(
            "an absolute value needs the abs of an ordered ring, which is Mathlib"
        )
    if isinstance(expr, Extremum):
        return _render_extremum(expr, outer, types)
    if isinstance(expr, OpaqueCall):
        from lanky.opaque_parameters import proof_application

        return _render(proof_application(expr), outer, types)
    if isinstance(expr, Elementary):
        if _in_mathlib():
            return _render_elementary(expr, outer, types)
        raise UnsupportedTerm(
            f"{expr.function} needs Real.{expr.function}, which is Mathlib"
        )
    if isinstance(expr, _OffTheCut):
        return _render_off_the_cut(expr, outer, types)
    if isinstance(expr, prim.Comparison):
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
    if isinstance(expr, prim.LogicalAnd):
        text = " ∧ ".join(_render_prop(child, _AND + 1, types) for child in expr.children)
        return _parens(text, _AND, outer)
    if isinstance(expr, prim.LogicalOr):
        text = " ∨ ".join(_render_prop(child, _OR + 1, types) for child in expr.children)
        return _parens(text, _OR, outer)
    if isinstance(expr, prim.LogicalNot):
        return _parens(f"¬{_render_prop(expr.child, _APP, types)}", _NOT, outer)
    if isinstance(expr, prim.Sum):
        return _parens(_render_sum(expr, types), _ADD, outer)
    if isinstance(expr, prim.Product):
        text = " * ".join(_render(child, _MUL + 1, types) for child in expr.children)
        return _parens(text, _MUL, outer)
    if isinstance(expr, prim.FloorDiv | prim.Remainder):
        return _render_division(expr, outer, types)
    if isinstance(expr, prim.Quotient):
        if _in_mathlib():
            return _render_quotient(expr, outer, types)
        raise UnsupportedTerm(
            "true division needs a field, which is Mathlib; use // for the "
            "floor division Nat and Int have"
        )
    if isinstance(expr, prim.Power):
        text = f"{_render_base(expr.base, types)} ^ {_render_exponent(expr.exponent, types)}"
        return _parens(text, _POW, outer)
    if isinstance(expr, prim.Call | prim.Subscript):
        text = _application_text(expr, types)
        if is_natural(_application_type(expr, types)):
            # A natural value is a Nat in Lean (see _value_type); used as a
            # number it is cast, so that its arithmetic is integer arithmetic.
            return f"({text} : {global_name('Int')})"
        return _parens(text, _APP, outer)
    raise UnsupportedTerm(f"cannot print {type(expr).__name__} in Lean: {expr!r}")


def _closed_arithmetic(expr: Any) -> bool:
    """Whether ``expr`` is arithmetic on integer literals alone, with no name in it.

    Such an expression gives Lean nothing to read the type of its numerals
    off, and Lean then reads them as ``Nat``, where ``1 - 2`` is ``0`` and
    ``-1`` does not elaborate. lanky reads every statement as integer
    arithmetic, so a comparison of two of them is ascribed ``Int`` (see
    :func:`_render`), and so is the base of a power (see
    :func:`_render_base`). Python answers such a comparison itself when it is
    written in an annotation, so only a term built node by node holds one:
    a plugin's claim that a coefficient it computed is not zero, say.
    """
    expr = _integral(expr)
    if isinstance(expr, bool):
        return False
    if isinstance(expr, int):
        return True
    if isinstance(expr, prim.Sum | prim.Product):
        return all(_closed_arithmetic(child) for child in expr.children)
    if isinstance(expr, prim.FloorDiv | prim.Remainder):
        return _closed_arithmetic(expr.numerator) and _closed_arithmetic(expr.denominator)
    if isinstance(expr, prim.Power):
        return _closed_arithmetic(expr.base) and _closed_arithmetic(expr.exponent)
    return False


def _is_negative(value: Any) -> bool:
    """Whether a literal needs parentheses where an operand is expected."""
    return isinstance(value, int | float | Fraction) and not isinstance(value, bool) and value < 0


def print_lean(expr: Any, mathlib: bool | None = None) -> str:
    """Render a lanky term as one Lean 4 proposition.

    ``mathlib=True`` prints in the Mathlib dialect (see the module docstring),
    for a session that has imported Mathlib. A root name some variable of the
    term is named like is printed from the root (:func:`global_name`).

    Raises:
        UnsupportedTerm: If the term leaves the fragment of the dialect, or
            applies a family outside the domain it declares
            (:func:`check_applications`).
    """
    from lanky.opaque_parameters import parameterize

    expr, _ = parameterize(expr)
    with dialect(mathlib), _shadowing(_shadowed_roots(expr)):
        check_applications(expr)
        return _render_prop(expr, _QUANT, _free_scope(expr))


def render_term(
    expr: Any,
    types: Mapping[str, Any],
    mathlib: bool | None = None,
    shadowed: Collection[str] = frozenset(),
    atomic: bool = False,
) -> str:
    """Print one term as it stands inside a proof, with the names around it typed.

    :func:`print_lean` prints a statement, whose names it binds itself. A
    tactic script also writes terms, the arguments a hypothesis is applied to
    and the multipliers of a linear combination (see :mod:`lanky.induction`),
    in a context whose names a statement bound: ``types`` gives the lanky type
    of each, as a statement's scope would, and ``shadowed`` the root names a
    variable of the statement is named like (:attr:`LeanStatement.shadowed`).
    ``atomic`` brackets anything but a name or a literal, as the argument of
    an application needs.

    Raises:
        UnsupportedTerm: If the term leaves the fragment of the dialect.
    """
    with dialect(mathlib), _shadowing(shadowed):
        return _render(expr, _ATOM if atomic else _QUANT, dict(types))


def render_prop(
    expr: Any,
    types: Mapping[str, Any],
    mathlib: bool | None = None,
    shadowed: Collection[str] = frozenset(),
) -> str:
    """Print one proposition as it stands inside a proof, with the names around it typed.

    :func:`render_term` for a proposition: a case split's condition, or a
    fact a written proof states on the way (see :mod:`lanky.proofs`).

    Raises:
        UnsupportedTerm: If the proposition leaves the fragment of the dialect.
    """
    with dialect(mathlib), _shadowing(shadowed):
        return _render_prop(expr, _QUANT, dict(types))


def number_type(expr: Any, types: Mapping[str, Any], mathlib: bool | None = None) -> str:
    """The Lean type a term's value is in: ``Int``, ``ℝ`` or ``ℂ``.

    What the printer reads a subterm as (see the module docstring), and what
    a multiplier of a linear combination is ascribed, so that Lean elaborates
    it in the ring the equation it multiplies is in. A truth value, which is
    no number, is read as an integer, as :func:`_kind` reads what it cannot
    place.
    """
    with dialect(mathlib):
        kind = _kind(expr, dict(types))
        return _MATHLIB_SORT_NAMES.get(kind) or global_name("Int")


def _free_scope(term: Any) -> dict[str, Any]:
    """The scope an open term is printed in: its free names, with no type known.

    A free name gets no type from this, and is printed as it always was; that
    it is in scope is what keeps a ``true`` among them from being taken for
    the Boolean literal (see :func:`_render`).
    """
    return dict.fromkeys(sorted(free_variables(term)))


# }}}


# {{{ applications of a family, and the domain it declares

#: The key an affine form keeps its constant term under; no variable is named "".
_CONSTANT = ""

#: How many bounds one argument may be resolved through before giving up.
_SUBSTITUTIONS = 16


def _affine(expr: Any) -> dict[str, int] | None:
    """``expr`` as ``{variable: coefficient}`` plus a constant, or ``None``.

    Affine is as far as this goes, and far enough: an index expression is
    ``r + 1`` or ``2 * i`` or ``n - 1``, and anything else (a division, a
    family application, a product of two variables) is not something the check
    can reason about, so it answers ``None`` and the caller declines. An
    integral ``Fraction`` is the integer it equals (:func:`_integral`), as it
    is where it is printed.
    """
    if isinstance(expr, bool):
        return None
    expr = _integral(expr)
    if isinstance(expr, int):
        return {_CONSTANT: expr}
    if isinstance(expr, Var | prim.Variable):
        return {_CONSTANT: 0, expr.name: 1}
    if isinstance(expr, prim.Sum):
        total: dict[str, int] = {_CONSTANT: 0}
        for child in expr.children:
            part = _affine(child)
            if part is None:
                return None
            total = _add(total, part)
        return total
    if isinstance(expr, prim.Product):
        total = {_CONSTANT: 1}
        for child in expr.children:
            part = _affine(child)
            if part is None or not (_is_constant(total) or _is_constant(part)):
                return None
            total = (
                _scale(part, total[_CONSTANT])
                if _is_constant(total)
                else _scale(total, part[_CONSTANT])
            )
        return total
    return None


def _add(left: dict[str, int], right: dict[str, int]) -> dict[str, int]:
    """Sum two affine forms."""
    total = dict(left)
    for name, coefficient in right.items():
        total[name] = total.get(name, 0) + coefficient
    return total


def _scale(form: dict[str, int], factor: int) -> dict[str, int]:
    """Multiply an affine form by an integer."""
    return {name: coefficient * factor for name, coefficient in form.items()}


def _is_constant(form: dict[str, int]) -> bool:
    """Whether the form has no variable left with a nonzero coefficient."""
    return all(value == 0 for name, value in form.items() if name != _CONSTANT)


@dataclass
class _Scope:
    """What is in scope while a statement's applications are checked.

    ``lower`` and ``upper`` are affine forms, so the upper bound of an ``i`` in
    ``Fin[n + 1]`` is ``n``, itself in terms of a variable with bounds of its
    own. ``families`` is the parameters whose sort is a family over an index
    type: those, and only those, have a domain to leave. ``bounded`` is the
    names of the statement's own families whose ``Fin`` values its Lean
    statement bounds by a hypothesis (:func:`codomain_bound`); a binder of
    the same name inside drops its name, since the hypothesis is about the
    family it shadows. ``bindings`` counts how often each name has been bound
    on the way down, and ``seen`` holds, for each family, those counts for the
    names its type mentions when it was bound, so that a family whose type
    mentions a name bound again after it is not read against the inner one
    (:func:`_shadowed_in`). ``integers`` names the integer-valued binders in
    scope. ``guards`` are affine forms known to be nonnegative throughout
    the body of an enclosing quantifier or reduction.
    """

    lower: dict[str, dict[str, int]] = field(default_factory=dict)
    upper: dict[str, dict[str, int]] = field(default_factory=dict)
    families: dict[str, FnType] = field(default_factory=dict)
    bounded: set[str] = field(default_factory=set)
    bindings: dict[str, int] = field(default_factory=dict)
    seen: dict[str, dict[str, int]] = field(default_factory=dict)
    integers: set[str] = field(default_factory=set)
    guards: list[dict[str, int]] = field(default_factory=list)
    finite: dict[str, FinType] = field(default_factory=dict)
    radix_bounds: set[str] | None = None

    def extended(self, binders: Any) -> _Scope:
        """This scope with the binders of one quantifier added."""
        out = _Scope(
            dict(self.lower),
            dict(self.upper),
            dict(self.families),
            set(self.bounded),
            dict(self.bindings),
            dict(self.seen),
            integers=set(self.integers),
            guards=list(self.guards),
            finite=dict(self.finite),
            radix_bounds=self.radix_bounds,
        )
        for var, domain in binders:
            out.bind(var.name, domain)
        return out

    def bind(self, name: str, domain: Any) -> None:
        """Record what one binder's domain says about its variable.

        Whatever an outer binder of the same name said is dropped first: an
        inner binder shadows it, and carrying the old bounds over would be
        reasoning about the wrong variable.
        """
        base = _unrefined(domain)
        if name in self.bindings:
            # i < n from an outer Fin[n] refers to the old n, just as an
            # enclosing guard does. Neither can constrain a newly bound n.
            for bounds in (self.lower, self.upper):
                for dependent, bound in list(bounds.items()):
                    if bound.get(name):
                        del bounds[dependent]
            self.guards = [guard for guard in self.guards if not guard.get(name)]
        self.integers.discard(name)
        if is_natural(base) or (isinstance(base, Sort) and base.name == "Int"):
            self.integers.add(name)
        self.lower.pop(name, None)
        self.upper.pop(name, None)
        self.families.pop(name, None)
        self.finite.pop(name, None)
        self.bounded.discard(name)
        self.seen.pop(name, None)
        self.bindings[name] = self.bindings.pop(name, 0) + 1
        if isinstance(base, FnType | FinType):
            self.seen[name] = {
                mentioned: self.bindings.get(mentioned, 0)
                for mentioned in _type_names(base)
            }
            if isinstance(base, FnType):
                self.families[name] = base
                return
            self.finite[name] = base
        low, high = _scalar_bounds(domain)
        for bound, table in ((low, self.lower), (high, self.upper)):
            form = None if bound is None else _affine(bound)
            if form is not None:
                table[name] = form


def _resolve(form: dict[str, int], scope: _Scope, maximize: bool) -> int | None:
    """The largest (or smallest) value an affine form can take, as an integer.

    Each variable is replaced by the bound that pushes the form the way this
    call wants it: an upper bound for a positive coefficient when maximizing, a
    lower bound for a negative one, and the other way round when minimizing.
    The bounds are affine too, so start with the innermost binder: substituting
    its bound can cancel an outer variable (the ``n`` in ``n - i`` for
    ``i : Fin[n]``). A substitution can introduce another variable, so a
    variable with no bound in the direction that is needed means the form is
    unbounded as far as lanky can tell, and ``None`` says so.
    """
    form = dict(form)
    for _ in range(_SUBSTITUTIONS):
        name = next((key for key in reversed(scope.bindings) if form.get(key)), None)
        if name is None:
            return form[_CONSTANT] if _is_constant(form) else None
        coefficient = form[name]
        wants_upper = (coefficient > 0) == maximize
        bound = (scope.upper if wants_upper else scope.lower).get(name)
        if bound is None:
            return None
        form[name] = 0
        form = _add(form, _scale(bound, coefficient))
    return None


def _at_least_zero(form: dict[str, int], scope: _Scope) -> bool:
    """A binder lower bound, or a checked guard plus a nonnegative affine remainder."""
    lowest = _resolve(form, scope, False)
    if lowest is not None and lowest >= 0:
        return True
    for guard in scope.guards:
        residual = _resolve(_add(form, _scale(guard, -1)), scope, False)
        if residual is not None and residual >= 0:
            return True
    return False


def _fits(argument: Any, domain: FinType, scope: _Scope) -> bool:
    """Whether ``argument`` is a point of ``domain`` for every value in scope.

    Two obligations, both discharged by affine arithmetic rather than by a
    solver: ``argument <= bound - 1`` and ``argument >= 0``. The second one is
    not redundant, because an ``Int`` index can be negative and ``Fin`` starts
    at zero.
    """
    arg = _affine(argument)
    limit = _affine(domain.bound)
    if arg is None or limit is None:
        return False
    remaining = _add(_add(limit, _scale(arg, -1)), {_CONSTANT: -1})
    return _at_least_zero(remaining, scope) and _at_least_zero(arg, scope)


def _radix_fits(argument: Any, domain: FinType, scope: _Scope) -> bool:
    """Require the digits and the family's extent to refer to the same lexical base."""
    from lanky.radix import decoded, packed, power_base

    if scope.radix_bounds is None:
        return False

    def declared(value: Any, bound: Any) -> bool:
        if not isinstance(value, Var) or _shadowed_in(value.name, scope) is not None:
            return False
        actual = scope.finite.get(value.name)
        return actual is not None and structurally_equal(actual.bound, bound)

    base = power_base(domain.bound, 3)
    if base is not None:
        digits = packed(argument, base)
        if digits is not None and all(declared(digit, base) for digit in digits):
            scope.radix_bounds.add("packed")
            return True
        return declared(argument, domain.bound)
    view = decoded(argument)
    if view is None:
        return False
    index, base, _axis = view
    if not structurally_equal(base, domain.bound) or not _nonnegative(base, scope):
        return False
    digits = packed(index, base)
    if digits is not None and all(declared(digit, base) for digit in digits):
        scope.radix_bounds.add("packed")
        return True
    if declared(index, base**3):
        scope.radix_bounds.add("unpacked")
        return True
    return False


def _nonnegative(argument: Any, scope: _Scope) -> bool:
    """Whether ``argument`` is at least zero for every value in scope.

    This is the whole obligation for a family over ``Nat``, which prints as a
    function from ``Int`` like every family: ``f(n - 1)`` for an
    ``f : Fn[Nat, Nat]`` names the point ``-1`` at ``n = 0``, which the family
    does not have.
    """
    arg = _affine(argument)
    if arg is None:
        return _nonnegative_polynomial(argument, scope) or _natural_value(argument, scope)
    return _at_least_zero(arg, scope)


def _nonnegative_polynomial(argument: Any, scope: _Scope) -> bool:
    """Whether ``argument`` is a sum of products of things :func:`_nonnegative` shows.

    ``B * t + j`` is not affine, and is at least zero wherever ``B``, ``t``
    and ``j`` are: the key at offset ``j`` in the block ``t`` of ``B`` keys.
    A sum or a product of terms each at least zero is at least zero, and so
    is a natural power of one; so is a value of a family whose values are
    naturals (:func:`_natural_value`), as in ``first + seen[t] + j``, the key
    at offset ``j`` in the block ``t`` of a loop that starts at ``first``.
    Nothing else is read.
    """
    expr = _integral(argument)
    if isinstance(expr, bool):
        return False
    if isinstance(expr, int):
        return expr >= 0
    if isinstance(expr, prim.Sum | prim.Product):
        return all(_nonnegative(child, scope) for child in expr.children)
    if isinstance(expr, prim.Power):
        exponent = _integral(expr.exponent)
        return isinstance(exponent, int) and exponent >= 0 and _nonnegative(expr.base, scope)
    return False


def _natural_value(argument: Any, scope: _Scope) -> bool:
    """Whether ``argument`` applies a family in scope whose values are naturals.

    ``g(f(i))`` for an ``f : Fn[Fin[n], Nat]`` and a ``g : Fn[Nat, Nat]`` is
    not affine, so :func:`_nonnegative` cannot read it, but its value is a
    ``Nat`` in the printed source as in the lanky statement, which is all a
    point of ``Nat`` has to be. The inner application is checked against its
    own domain where the walk reaches it.
    """
    found = _spine(argument)
    if found is None:
        return False
    name, arguments = found
    current: Any = scope.families.get(name)
    if current is None:
        return False
    for _ in arguments:
        base = _unrefined(current)
        if not isinstance(base, FnType):
            return False
        current = base.codomain
    return is_natural(current)


def _type_names(sort: Any) -> set[str]:
    """The names the ``Fin`` bounds in a family's type mention, at every level."""
    names: set[str] = set()
    current = _unrefined(sort)
    while isinstance(current, FnType):
        names |= _type_names(current.domain)
        current = _unrefined(current.codomain)
    if isinstance(current, FinType):
        names |= _names_of(current.bound)
    return names


def _shadowed_in(family: str, scope: _Scope) -> str | None:
    """A name the family's type mentions that a binder bound again after it; or ``None``.

    ``node: Fn[Fin[1], Fin[n]]`` under an inner ``n in Fin[m]``: the bounds
    in scope are the inner ``n``'s, and ``node``'s type means the outer one,
    so neither its domain nor its values can be read against them. A family
    bound after the inner ``n`` means that one, as a cited theorem's own
    parameters do inside a claim with the same names, and is read as usual;
    so is a name first bound after the family, which its type can only mean.
    """
    for name, then in sorted(scope.seen.get(family, {}).items()):
        now = scope.bindings.get(name, 0)
        if now != then and not (then == 0 and now == 1):
            return name
    return None


def _shadowed_refusal(expr: Any, name: str, family: Any, shadowed: str) -> UnsupportedTerm:
    """The refusal of an application of a family whose type names a shadowed name."""
    return UnsupportedTerm(
        f"{render(expr)} applies {name}, whose type ({family}) mentions "
        f"{shadowed}, and a binder inside binds {shadowed} again: the bounds "
        f"lanky reads against are the inner {shadowed}'s, and {name}'s type means "
        f"the outer one, so lanky cannot place the application; name the inner "
        "binder apart"
    )


def _fin_value(argument: Any, domain: FinType, scope: _Scope) -> bool:
    """Whether ``argument`` applies a family whose values are points of ``domain``.

    ``u[node[f, a]]`` for a ``node: Fn[Fin[nf], Fin[m], Fin[nv]]`` and a ``u:
    Fn[Fin[nv], Real]``: a gather through a map. ``node[f, a]`` is not affine,
    so :func:`_fits` cannot read it, but its value is a point of ``Fin[nv]``
    by its type, and the Lean statement says so too, by the hypothesis it
    takes after ``node`` (:func:`codomain_bound`). Only a family in
    ``scope.bounded`` has that hypothesis. The values' bound has to be at most
    the domain's, and the inner application is checked against its own domain
    where the walk reaches it.
    """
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
        if not isinstance(base, FnType):
            return False
        current = base.codomain
    values = _unrefined(current)
    if not isinstance(values, FinType):
        return False
    high, limit = _affine(values.bound), _affine(domain.bound)
    if high is None or limit is None:
        return False
    gap = _resolve(_add(high, _scale(limit, -1)), scope, True)
    return gap is not None and gap <= 0


def _spine(expr: Any) -> tuple[str, tuple[Any, ...]] | None:
    """``(family name, arguments in order)`` for a chain of applications.

    ``f(i)`` is one application and ``f(i)(j)`` is two, because a family whose
    codomain is itself a family is applied again. The outer call's function is
    then the inner call rather than a variable, so reading only the innermost
    one would leave ``j`` unchecked while Lean, which sees the erased total
    ``Int → Int → Nat``, is free to reason about it. A subscript is the same
    application written differently, and a multi-argument call or a multi-index
    subscript is the same chain again: both print as successive applications.
    """
    arguments: tuple[Any, ...] = ()
    while True:
        if isinstance(expr, prim.Call):
            arguments = (*expr.parameters, *arguments)
            expr = expr.function
        elif isinstance(expr, prim.Subscript):
            index = expr.index if isinstance(expr.index, tuple) else (expr.index,)
            arguments = (*index, *arguments)
            expr = expr.aggregate
        elif isinstance(expr, Var | prim.Variable):
            return (expr.name, arguments) if arguments else None
        else:
            return None


def _check_chain(
    expr: Any,
    name: str,
    arguments: tuple[Any, ...],
    family: FnType,
    scope: _Scope,
) -> None:
    """Check every level of one application chain against its own domain.

    The declared type is walked alongside the arguments, so ``f(i)(j)`` for an
    ``f : Fn[Fin[n], Fn[Fin[m], Nat]]`` discharges ``i`` against ``Fin[n]`` and
    ``j`` against ``Fin[m]``; a level whose domain is refined is declined
    outright, because the erasure drops the refinement and affine arithmetic
    over the binders cannot put it back. So is a family whose type mentions
    a name a binder inside has bound again (:func:`_shadowed_in`): its bounds
    mean the outer name, and the bounds in scope are the inner one's.

    Raises:
        UnsupportedTerm: If a level cannot be shown to stay in bounds, if a
            level's domain is refined, if the family's type mentions a name
            bound again inside, or if the chain applies the family more times
            than its type has arguments.
    """
    shadowed = _shadowed_in(name, scope)
    if shadowed is not None:
        raise _shadowed_refusal(expr, name, family, shadowed)
    current: Any = family
    for argument in arguments:
        base = current.base if isinstance(current, Refined) else current
        if not isinstance(base, FnType):
            raise UnsupportedTerm(
                f"{render(expr)} applies {name} more times than its type "
                f"({family}) has arguments, so the erased Lean function would "
                "be given an argument it does not take"
            )
        domain = base.domain
        if isinstance(domain, Refined):
            raise UnsupportedTerm(
                f"{render(expr)} applies {name} over the refined domain "
                f"({domain}): a family prints as a total function and its "
                "bounds live in the guards, which carry nothing about a "
                "refinement, and lanky discharges an argument by affine "
                "arithmetic over the binders rather than by a solver, so it "
                "cannot show that the argument is a point of the domain"
            )
        natural_domain = isinstance(domain, Sort) and domain.name == "Nat"
        fits = isinstance(domain, FinType) and (
            _fits(argument, domain, scope) or _fin_value(argument, domain, scope)
            or _radix_fits(argument, domain, scope)
        )
        if (isinstance(domain, FinType) and not fits) or (
            natural_domain
            and not (_nonnegative(argument, scope) or _natural_value(argument, scope))
        ):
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


def _check_domain(domain: Any, scope: _Scope, refined: _Scope) -> None:
    """Check the applications in the expressions one binder domain carries.

    A domain is not a pymbolic node, so the walk has to know how to open one,
    and it has to: Lean elaborates a ``Fin`` bound, a family's domain and
    codomain and a refinement's predicates exactly as it elaborates a body, so
    an application in any of them is erased exactly as one in a body is. A
    binder ``i : Nat & (f(n) != f(n))`` over an ``f : Fn[Fin[n], Nat]``
    otherwise hands Lean an impossible hypothesis about a point the family does
    not have, and anything follows from it.

    The predicates are checked under ``refined``, which has the binder itself:
    a refinement talks about its own variable, and the base's guard (``i < n``
    for a ``Fin[n] & p``) is printed before the predicate and so stands as its
    antecedent. Everything else is checked under ``scope``, the binders that
    precede this one.
    """
    if isinstance(domain, Refined):
        _check_domain(domain.base, scope, refined)
        for prop in domain.props:
            _check(prop, refined)
        return
    if isinstance(domain, FinType):
        _check(domain.bound, scope)
        return
    if isinstance(domain, FnType):
        # A refinement inside a family type refines the family's own index,
        # which has no binder here, so there is no scope to add.
        _check_domain(domain.domain, scope, scope)
        _check_domain(domain.codomain, scope, scope)


def _names_in_domain(domain: Any) -> frozenset[str]:
    """The variables a binder's domain mentions, apart from its own refinement.

    A refinement's predicates are about the variable being bound (``k : Nat &
    (k > 0)``) and are printed after it on purpose, so they are not counted.
    Everything else in the domain, a ``Fin`` bound above all, was evaluated by
    Python before the binder existed and talks about whatever the name meant
    there.
    """
    if isinstance(domain, Refined):
        return _names_in_domain(domain.base)
    if isinstance(domain, FinType):
        return free_variables(domain.bound)
    if isinstance(domain, FnType):
        return _names_in_domain(domain.domain) | _names_in_domain(domain.codomain)
    return frozenset()


def _check_capture(var: Var, domain: Any) -> None:
    """Refuse a binder whose own domain mentions a variable of the same name.

    ``def bad(i: Nat) -> all(i > 0 for i in Fin[i])`` is a sound Python
    statement: the ``Fin[i]`` is evaluated before the generator binds its
    ``i``, so it means the parameter, and the statement is false at ``i = 1``.
    The printed guard sits after the binder, where Lean reads it as the inner
    ``i``: ``∀ i : Int, 0 ≤ i → i < i → i > 0`` is vacuous, ``omega`` proves it, and the
    ledger would say ``proved``. Declining leaves the fact to the tester, which
    reads it the way Python does; renaming the binder in the printed source
    would keep the proof, and is the natural next step if a real statement is
    ever declined here.

    Raises:
        UnsupportedTerm: If the binder captures a name its domain mentions.
    """
    if var.name in _names_in_domain(domain):
        raise UnsupportedTerm(
            f"the binder {var.name} in {domain} captures the {var.name} its own "
            f"domain mentions: Python reads {domain} before {var.name} is bound, "
            "and Lean would read the printed guard as the bound variable itself"
        )


def _check_guarded(term: Forall | Exists | Sum, scope: _Scope) -> None:
    """Check the guard before using its affine comparisons in the body."""
    if term.guard is None:
        _check(term.body, scope)
        return
    _check(term.guard, scope)
    inner = scope.extended(())
    for condition in conjuncts(term.guard):
        if not isinstance(condition, prim.Comparison):
            continue
        left, right = _affine(condition.left), _affine(condition.right)
        if left is None or right is None or free_variables(condition) - scope.integers:
            continue
        difference = _add(left, _scale(right, -1))
        strict = {_CONSTANT: -1 if condition.operator in ("<", ">") else 0}
        if condition.operator in (">", ">=", "=="):
            inner.guards.append(_add(difference, strict))
        if condition.operator in ("<", "<=", "=="):
            inner.guards.append(_add(_scale(difference, -1), strict))
    _check(term.body, inner)


def _check(expr: Any, scope: _Scope) -> None:
    """Check every application below ``expr``, under the binders it sits in.

    Every binder is also checked for capturing a name its own domain mentions
    (:func:`_check_capture`), which the printed source would otherwise read
    as a different statement.
    """
    if isinstance(expr, Forall | Exists | Sum):
        _check_guarded(expr, _bound_scope(expr.binders, scope))
        return
    if not isinstance(expr, prim.ExpressionNode):
        return
    found = _spine(expr)
    if found is not None:
        name, arguments = found
        family = scope.families.get(name)
        if family is not None:
            _check_chain(expr, name, arguments, family, scope)
    for child in init_args(expr):
        if isinstance(child, tuple):
            for item in child:
                _check(item, scope)
        else:
            _check(child, scope)


def _bound_scope(binders: Any, scope: _Scope) -> _Scope:
    """``scope`` with ``binders`` bound in order, each checked as it is bound.

    A binder is checked for capturing a name its own domain mentions, and its
    domain's applications under the binders before it.
    """
    inner = scope
    for var, domain in binders:
        _check_capture(var, domain)
        preceding = inner
        inner = inner.extended(((var, domain),))
        _check_domain(domain, preceding, inner)
    return inner


def check_applications(
    term: Any, codomain_bounds: bool = False, *, radix_bounds: set[str] | None = None
) -> None:
    """Refuse a statement that applies a family outside the domain it declares.

    This is what makes the erasure of ``Fn[Fin[n], B]`` to ``Int → B`` sound
    rather than merely usual (see the module docstring). Only a family the
    statement's own binders declare is checked: a bare ``f(a)`` with no binder
    for ``f`` is an open term, and an open term is somebody else's statement.

    Everywhere an application can hide is visited: the body, the guard, and the
    expressions the binder domains carry, which are the ``Fin`` bounds, the
    nested family types and the refinement predicates. Every level of a chained
    application is checked against its own domain.

    The same walk refuses a binder that captures a name its own domain
    mentions (:func:`_check_capture`), which is a different way for the
    printed statement to stop being the one lanky holds.

    ``codomain_bounds`` says the statement is printed with a hypothesis
    bounding the values of each of its own families into a ``Fin``
    (:func:`statement_of`): then ``u[node[p]]`` is in ``u``'s domain where
    ``node``'s values are (:func:`_fin_value`).

    Raises:
        UnsupportedTerm: If an application cannot be shown to stay in bounds,
            if the domain of the family it applies is refined, if it applies
            a family more times than its type has arguments, or if a binder
            captures a name its own domain mentions.
    """
    scope = _Scope(radix_bounds=radix_bounds)
    if not (codomain_bounds and isinstance(term, Forall)):
        _check(term, scope)
        return
    # the statement's own parameters, then the families among them whose
    # bound it takes; a binder of the same name inside drops the name again
    inner = _bound_scope(term.binders, scope)
    last = {var.name: (var, domain) for var, domain in term.binders}
    inner.bounded = {
        name for name, (var, domain) in last.items() if codomain_bound(var, domain) is not None
    }
    _check_guarded(term, inner)


# }}}


# {{{ a term as a Lean theorem

#: What every declaration lanky sends Lean is elaborated under (#68). Lean binds
#: a name a declaration's signature does not know as an implicit argument, at
#: a type it infers, unless ``autoImplicit`` is off: ``theorem
#: Lanky.free_goal : x - 1 ≥ 0`` was a statement about a natural ``x``, which
#: ``omega`` proved, and ``(h0 : int)`` bound ``int`` as a type (#64). The
#: printer declines a statement with a free name (:func:`statement_of`); with
#: the option off, Lean would refuse one the printer let through as an unknown
#: identifier rather than read it as a variable.
ELABORATION_OPTIONS = "set_option autoImplicit false in"


@dataclass(eq=False)
class LeanStatement:
    """One lanky statement, arranged the way a Lean theorem is written.

    A closed lanky statement is a :class:`~lanky.terms.Forall` whose binders are
    the variables and whose guard is the hypotheses. Lean writes those as the
    theorem's parameters rather than as a nest of ``∀`` and ``→``, which is not
    only more readable: it gives every hypothesis a name, and a tactic script
    cannot do induction without naming the hypothesis it induces on.

    A binder's own guards (``0 ≤ n``, and ``i < n`` for a point of ``Fin[n]``)
    follow it in the parameter list, and the statement's hypotheses follow
    the last binder, which is where :func:`print_lean` puts them too.

    Every name is Lean source: a keyword Python accepts as a name is quoted
    (:func:`lean_identifier`), and a hypothesis is never named like a
    variable of the statement.

    Attributes:
        name: The theorem's Lean name (see :attr:`declared_name`).
        binders: ``(name, Lean type)`` pairs, in order.
        hypotheses: ``(name, Lean proposition)`` pairs; the names are invented
            here, since a lanky guard is a conjunction and carries none:
            ``h0``, ``h1``, ..., each with a suffix if a variable of the
            statement has its name.
        goal: The conclusion, as Lean source.
        goal_term: The conclusion as a lanky term, which is what a tactic
            strategy inspects to decide what to induce on.
        hypothesis_terms: The hypotheses as lanky terms, in the order of
            ``hypotheses``; ``None`` for a guard a binder's domain gave.
        anchors: For each hypothesis, how many binders precede it in the
            parameter list. Empty means every hypothesis follows every binder.
        types: The lanky type of each binder, which the printer needs to
            render a hypothesis again (it decides where a family's value is
            cast to ``Int``).
        mathlib: Whether the statement was printed in the Mathlib dialect,
            and so has to be elaborated where Mathlib is imported.
        variables: The lanky name of each binder, in the order of
            ``binders``, which is what ``types`` is keyed by and what a
            strategy compares with a term's names; ``binders`` has the names
            as Lean source.
        shadowed: The root names (:data:`ROOT_NAMES`) a variable of the
            statement is named like, which the statement prints from the root
            and a tactic script has to name the same way (:meth:`qualified`).
        side_conditions: Statements Lean has to prove before this one means
            in Lean what it means in Python: in the Mathlib dialect, that each
            complex readings agree at the required points (see the module
            docstring). A direct exponential of a logarithm needs nonzero,
            and a true existential may have a safe witness. Empty
            for a statement with none, and in the core dialect, which prints
            neither function.
        codomain_bounds: For each family whose values are a ``Fin``, the
            hypothesis that bounds them (see :func:`codomain_bound`), as
            ``(lanky name, hypothesis name)`` pairs.
        citable: Whether the command also proves the text a proof that
            cites this claim restates, ``theorem Lanky.name.as_cited :
            <text> := Lanky.name`` (:attr:`as_cited`), after the claim's
            own theorem. Set for a claim, which a proof or a plugin's part
            may cite; not for a part, a side condition or a question.
        restated: The hypotheses restated from the text a cited claim's
            command proved, as ``(position in hypotheses, text)`` pairs: the
            hypothesis is printed as that text, byte for byte, and before
            every binder, where no name of this statement can mean anything
            in it (see :func:`statement_of`).
    """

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
        """A root declaration as this statement's source names it (see :func:`global_name`).

        ``Int.eq_ofNat_of_zero_le`` as it stands, and
        ``_root_.Int.eq_ofNat_of_zero_le`` in a statement with a variable
        named ``Int``, in which the bare name would be read as a field of it.
        """
        return global_name(name, self.shadowed)

    def _parameters(self) -> list[tuple[bool, int]]:
        """The parameters in order, as ``(is_hypothesis, index)`` pairs."""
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
        """The statement as one closed proposition, binders and all.

        A hypothesis that is itself quantified needs parentheses here, where it
        stands to the left of an arrow, and none in the binder syntax above, so
        the term is rendered again rather than the text reused.
        """
        text = self.goal
        restated = dict(self.restated)
        # a family's bound is a universal, printed for a binder, where it needs
        # no brackets; to the left of an arrow it does
        bounds = {hypothesis for _, hypothesis in self.codomain_bounds}
        for hypothesis, index in reversed(self._parameters()):
            if not hypothesis:
                name, sort = self.binders[index]
                text = f"∀ {name} : {sort}, {text}"
                continue
            name, prop = self.hypotheses[index]
            term = self.hypothesis_terms[index] if self.hypothesis_terms else None
            if index in restated:
                # a cited claim's text, as its command proved it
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
        """The text a proof that cites this claim restates: the claim as one proposition.

        It is :attr:`proposition`, which states what the theorem's parameters
        and goal state, so the claim's own theorem proves it as it stands.
        A claim's command proves it (:attr:`citable`), so a citation restates
        only a text Lean has proved of the claim it names.
        """
        return self.proposition

    @property
    def cited_name(self) -> str:
        """The theorem that proves :attr:`as_cited`: ``Lanky.name.as_cited``."""
        return f"{self.declared_name}.as_cited"

    @property
    def audited(self) -> tuple[str, ...]:
        """The theorems :meth:`source` declares, which its axiom audit asks about, in order."""
        if self.citable:
            return (self.declared_name, self.cited_name)
        return (self.declared_name,)

    @property
    def declared_name(self) -> str:
        """The name the theorem is declared under: ``Lanky.name``, in either dialect.

        Core Lean declares ``id``, ``trivial``, ``congr``, ``absurd`` and
        ``and_comm`` at the root, and Mathlib declares thousands of lemmas
        there, ``mul_comm``, ``sq_nonneg`` and ``two_mul`` among them, so a
        claim named after one was refused as already declared at every
        attempt, whatever its tactic, and fell through to the tester. So is a
        keyword that is also a root declaration, ``inferInstanceAs``, which
        quoting cannot help, and a name that cleaning turns into one: ``True_``
        is declared as ``True``. Nothing in core Lean or Mathlib lives under
        ``Lanky``, and the prefix changes nothing else: the statement's own
        names are its binders and fully qualified constants. It used to be
        the Mathlib dialect's alone, so a core proof's ``lean_source`` named
        the theorem at the root.
        """
        return f"Lanky.{self.name}"

    def source(self, tactic: str) -> str:
        """The Lean command that proves the statement by ``tactic``, and audits the proof.

        The tactic block is indented as a block, so a multi-line script can be
        passed in as written, and none of its lines starts where lanky's own
        commands do. The theorem is declared under :attr:`declared_name`,
        with auto-bound implicits off (:data:`ELABORATION_OPTIONS`). A
        :attr:`citable` claim's command goes on to prove :attr:`as_cited`
        from it. The command ends with the axiom audit of every theorem it
        declares (:func:`lanky.audit.audit_lines`), whose positive answer the
        session asks for before it takes the command as a proof.
        """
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
    """Turn a Python qualified name into a usable Lean identifier.

    A name that is a Lean keyword once cleaned, a theorem called ``scoped``
    or ``open``, say, is quoted (:func:`lean_identifier`), and so is one with
    a letter outside ASCII.
    """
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
    """Arrange a closed lanky term as a Lean theorem.

    The top-level quantifier becomes the theorem's parameters and its guard
    becomes the named hypotheses; everything below stays a proposition. A
    natural variable is an ``Int`` parameter followed by ``0 ≤ n``, as
    :func:`lean_type` and :func:`domain_guards` have it. ``mathlib=True``
    prints it in the Mathlib dialect (see the module docstring).

    ``hypotheses`` names the conjuncts of the guard, in order, as Python
    names: a theorem's are its parameters' (:attr:`lanky.theory.Theorem.hypothesis_names`),
    so that ``pde``, ``stored`` and ``recurrence`` are what the printed
    theorem calls them. A name that is a Lean keyword is quoted, ``«fun»``,
    and one spelled like a root name (``Real``, ``Finset``, ``Lanky``) has
    that name printed from the root, as a variable's does. Without them, or
    with a number of them other than the guard's conjuncts, the hypotheses
    are ``h0``, ``h1``, ... as they always were.

    ``citable`` makes the command prove :attr:`LeanStatement.as_cited` as
    well, for a claim a proof or a plugin's part may cite. ``restated`` maps
    the position of a conjunct of the guard to the text it is restated as:
    the text a cited claim's own command proved, which is printed as it is,
    before every binder (:attr:`LeanStatement.restated`). The conjunct's term
    is kept, for the scripts that read it.

    A root name some variable of the statement is named like is printed from
    the root (:func:`global_name`), and the statement records which in
    :attr:`LeanStatement.shadowed`.

    In the Mathlib dialect, a statement that takes the complex logarithm or
    square root of something other than a literal carries the claims that keep
    it off the branch cut as :attr:`LeanStatement.side_conditions`, each a
    statement of its own named after this one, ``name_branch_cut_0`` and on.

    The term has to be closed: a name that no parameter or binder of it binds
    is declined (#64). :func:`print_lean` prints such a name as it stands,
    which is fine for showing an open term and wrong for proving one, since
    Lean reads the name as whatever it or Mathlib declares under it, Mathlib's
    ``round``, which rounds half up where Python's rounds half to even, and
    otherwise binds it implicitly, at a type it infers: ``x - 1 ≥ 0`` with a
    free ``x`` is a statement about a natural ``x``, which ``omega`` proves.

    Raises:
        UnsupportedTerm: If any part of the statement leaves the fragment,
            applies a family outside the domain it declares
            (:func:`check_applications`), or mentions a free name.
    """
    from lanky.opaque_parameters import parameterize

    term, hypotheses = parameterize(term, opaque_premises, hypotheses)
    names = tuple(hypotheses) if hypotheses is not None else None
    if names is not None and len(names) != len(conjuncts(getattr(term, "guard", None))):
        names = None
    roots = _shadowed_roots(term) | (frozenset(names or ()) & ROOT_NAMES)
    with dialect(mathlib), _shadowing(roots):
        indices: set[str] = set()
        statement = _statement_of(
            term, name, names, dict(restated or {}), indices if _in_mathlib() else None
        )
        statement.citable = citable
        if not statement.mathlib:
            return statement
        statement.side_conditions = tuple(
            _statement_of(condition, f"{name}_branch_cut_{index}")
            for index, condition in enumerate(_side_conditions(term))
        )
        if indices:
            from lanky.radix import bounds_term

            statement.side_conditions += tuple(
                _statement_of(bounds_term(kind), f"{name}_index_bounds_{kind}")
                for kind in sorted(indices)
            )
        return statement


def _refuse_free_names(term: Any) -> None:
    """Decline a statement that mentions a name nothing in it binds (see :func:`statement_of`).

    Raises:
        UnsupportedTerm: Naming every such name.
    """
    names = sorted(free_names(term))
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
    radix_bounds: set[str] | None = None,
) -> LeanStatement:
    """:func:`statement_of`, in the dialect in effect, with no side condition.

    ``names`` name the guard's conjuncts (one each), and ``restated`` gives
    the conjuncts restated from a cited claim's proved text, by position.
    """
    lean_name = _lean_name(name)
    mathlib = _in_mathlib()
    shadowed = _SHADOWED.get()
    _refuse_free_names(term)
    check_applications(term, codomain_bounds=True, radix_bounds=radix_bounds)
    if not isinstance(term, Forall):
        return LeanStatement(
            lean_name, (), (), print_lean(term), term, mathlib=mathlib, shadowed=shadowed
        )

    binders: list[tuple[str, str]] = []
    hypotheses: list[tuple[str, str]] = []
    hypothesis_terms: list[Any] = []
    anchors: list[int] = []
    types: dict[str, Any] = _free_scope(term)
    # the names the statement mentions, which a family's bound names its
    # binders apart from, as it always did, so that the text of the statement
    # is the same whatever its hypotheses are called
    mentioned = _mentioned(term)
    # and the names a hypothesis lanky names (h0, ...) keeps clear of, which
    # take the hypotheses' Python names too
    taken = mentioned | set(names or ())
    bounds: list[tuple[str, Any]] = []
    bounded: list[tuple[str, str]] = []
    kept: list[tuple[int, str]] = []

    def bound_families(last: bool) -> None:
        # a family's bound follows it as soon as every name it mentions is a
        # parameter, which for nc and nv declared first is right after it
        for name, bound in list(bounds):
            if last or _names_of(bound) <= set(types):
                text = _render_prop(bound, _QUANT, types)
                hypothesis = _hypothesis_name(len(hypotheses), taken)
                hypotheses.append((hypothesis, text))
                hypothesis_terms.append(None)
                anchors.append(len(binders))
                bounded.append((name, hypothesis))
                bounds.remove((name, bound))

    for var, domain in term.binders:
        guards = _domain_guards(var, domain, types)
        types = {**types, var.name: domain}
        binders.append((lean_identifier(var.name), _lean_type(domain)))
        for guard in guards:
            hypotheses.append((_hypothesis_name(len(hypotheses), taken), guard))
            hypothesis_terms.append(None)
            anchors.append(len(binders))
        bound = codomain_bound(var, domain, mentioned)
        taken |= mentioned
        if bound is not None:
            bounds.append((var.name, bound))
        bound_families(last=False)
    bound_families(last=True)
    restated = dict(restated or {})
    for position, guard in enumerate(conjuncts(term.guard)):
        if names is not None:
            hypothesis = lean_identifier(names[position])
        else:
            hypothesis = _hypothesis_name(len(hypotheses), taken)
        if position in restated:
            # the text a cited claim's command proved, before every binder
            kept.append((len(hypotheses), restated[position]))
            hypotheses.append((hypothesis, restated[position]))
            hypothesis_terms.append(guard)
            anchors.append(0)
            continue
        text = _render_prop(guard, _QUANT, types)
        hypotheses.append((hypothesis, text))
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
    """What a family's ``Fin`` values are below, as a lanky proposition; or ``None``.

    A family whose values are points of a ``Fin``, ``cell: Fn[Fin[nc],
    Fin[d], Fin[nv]]``, prints as ``Int → Int → Nat``, which says the values
    are not negative and not that they are below ``nv``. Without the bound a
    claim that rests on it, that the cells a map picks are cells of ``y``,
    is a stronger claim in Lean than in Python, and one Lean cannot prove. So
    the statement takes it as a hypothesis after the family: ``∀ c, 0 ≤ c →
    c < nc → ∀ j, 0 ≤ j → j < d → (cell c j : Int) < nv``.

    Only for arguments over a ``Fin``, a ``Nat`` or an ``Int`` whose bound
    mentions none of the arguments before it, and a ``Fin`` of the values
    that mentions none of them either: ``None`` otherwise, and the statement
    is as it was. A refinement anywhere in the type is looked through: of an
    argument, it guards the binder as it guards a quantifier's; of the
    values, or of the family at some index, it is erased in Lean, and the
    ``Fin`` under it still bounds the values. The binders are named afresh
    from ``taken``, which gets them.
    """
    if not isinstance(_unrefined(domain), FnType):
        return None
    arguments: list[Any] = []
    current: Any = _unrefined(domain)
    while isinstance(current, FnType):
        arguments.append(current.domain)
        # a refinement of a family's values is erased in Lean as the
        # family's own is; the Fin under it still bounds them
        current = _unrefined(current.codomain)
    if not isinstance(current, FinType):
        return None
    taken = set() if taken is None else taken
    binders: list[tuple[Var, Any]] = []
    for argument in arguments:
        base = _unrefined(argument)
        if isinstance(base, FinType):
            if _names_of(base.bound) & {v.name for v, _ in binders}:
                return None
        elif not (isinstance(base, Sort) and base.name in ("Nat", "Int")):
            return None
        stem = name = f"{var.name}_arg"
        suffix = 1
        while name in taken:
            name = f"{stem}{suffix}"
            suffix += 1
        taken.add(name)
        binders.append((Var(name), argument))
    if _names_of(current.bound) & {v.name for v, _ in binders}:
        return None
    applied = Var(var.name)[tuple(v for v, _ in binders) if len(binders) > 1 else binders[0][0]]
    return Forall(tuple(binders), applied < current.bound)


def _names_of(expr: Any) -> set[str]:
    """The names a bound mentions; none for a number."""
    if isinstance(expr, prim.ExpressionNode):
        return free_names(expr)
    return set()


# }}}


# {{{ statement helpers shared by core and oracles


#: Normalization tactic for ``linear_combination`` over Lean statements (see
#: :func:`combination_norm`).
COMBINATION_NORM = (
    "(first | ((try push_cast) <;> ring1) | ((try push_cast) <;> ring_nf <;> done) "
    "| ((try push_cast) <;> ring_nf <;> ring_nf <;> done) "
    "| ((try push_cast) <;> field_simp <;> ring1) "
    "| ((try push_cast) <;> ring_nf <;> field_simp <;> ring1) "
    "| ((try simp only [Int.toNat_natCast, div_pow, mul_pow]) <;> (try push_cast) "
    "<;> field_simp <;> ring_nf <;> ring1))"
)


def combination_norm(statement: LeanStatement) -> str:
    """:data:`COMBINATION_NORM`, with its root names as ``statement`` names them."""
    return COMBINATION_NORM.replace(
        "Int.toNat_natCast", statement.qualified("Int.toNat_natCast")
    )


def is_plain_number(value: Any, number: int) -> bool:
    """Whether a multiplier is the plain number ``number``, and not a term that equals it."""
    return not isinstance(value, bool | prim.ExpressionNode) and value == number


def hypothesis_names(fact: Any) -> tuple[str, ...] | None:
    """The Python names of a claim's hypotheses, one per conjunct of its guard, if it has them.

    A theorem records them as ``hypothesis_names`` in its fact's provenance
    (:attr:`lanky.theory.Theorem.hypothesis_names`), and so may a plugin's
    claim. ``None`` for a claim that records none, whose hypotheses Lean
    calls ``h0``, ``h1``, ...
    """
    names = fact.provenance.get("hypothesis_names")
    if not isinstance(names, list | tuple) or not all(isinstance(n, str) for n in names):
        return None
    return tuple(names)


def claim_statement(fact: Any, mathlib: bool | None) -> LeanStatement:
    """The statement a claim's command proves: its term, as Lean, in ``mathlib``'s dialect.

    Its hypotheses are named as the file names them (:func:`hypothesis_names`),
    and the command proves the claim's ``as_cited`` text after it, which a
    proof or a plugin's part that cites the claim restates
    (:mod:`lanky.citations`).

    Raises:
        UnsupportedTerm: If the printer declines the claim's term.
    """
    return statement_of(
        fact.term,
        fact.owner or fact.id,
        mathlib=mathlib,
        hypotheses=hypothesis_names(fact),
        opaque_premises=tuple(p for p in fact.opaque_premises if p[0] in fact.rests_on),
        citable=True,
    )


def default_proof_cache_dir() -> str | None:
    """Where Lean's answers about obligations are kept; ``None`` when nowhere.

    ``$LANKY_LEAN_PROOF_CACHE`` when it is set, and not kept at all when it is
    ``off``; else ``proofs`` beside the REPL's build, under
    ``$XDG_CACHE_HOME/lanky`` or ``~/.cache/lanky``.
    """
    chosen = os.environ.get("LANKY_LEAN_PROOF_CACHE")
    if chosen is not None:
        return None if chosen.strip().lower() in ("", "off", "0", "no") else chosen
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "lanky", "proofs")


def _fresh(stem: str, used: set[str]) -> str:
    """A name like ``stem`` that nothing in ``used`` already answers to."""
    name = stem
    index = 1
    while name in used:
        name = f"{stem}_{index}"
        index += 1
    used.add(name)
    return name


#: The names ``intro`` and an ``rcases`` pattern read as a pattern rather than
#: as a name: ``rfl`` substitutes the equation it is given, and ``_`` (which the
#: printer writes ``«_»``, the same name) introduces nothing a script can name.
_PATTERN_NAMES = frozenset({"rfl", "_"})


def _goal_intro(
    statement: LeanStatement,
) -> tuple[list[str], list[Var], list[Any], dict[str, str], dict[str, str]]:
    """What ``intro`` must name to strip the goal's own quantifier.

    The printer emits one binder at a time with its guards right after it
    (``∀ a : Int, 0 ≤ a → a < n + 1 → ...``), so the names are a variable, its
    guards, the next variable, its guards, and the generator's own guard comes
    last. Returning the binder variables and the guards as terms as well is
    what lets a strategy decide which variable to induce on, and the fourth
    value names, for each natural variable, the hypothesis ``0 ≤ a`` that makes
    it one, which is what an induction on it has to start from. The names are
    Lean source, so a variable named like a keyword is quoted, as the printer
    quotes it (:func:`lanky.lean.lean_identifier`); the fourth value is keyed
    by the lanky name, and so is the fifth, the name each variable is
    introduced as.

    That is its own name, unless it is one that ``intro`` and ``rcases`` read
    as a pattern (:data:`_PATTERN_NAMES`): ``intro rfl`` substitutes, and fails
    on a variable, so a variable named ``rfl`` is introduced under a fresh
    name, ``x``, and a strategy names it so. Nor is it a variable named like a
    hypothesis of the statement, which keeps its Python name, ``k`` say: the
    variable would hide it from every step after the ``intro``, so it is
    introduced as ``k_1``.

    The guards are rendered to be counted, and rendering a bound such as
    ``Fin[2 ** n]`` needs to know that ``n`` is a natural, so each binder's
    guards are rendered with the statement's own binders and the goal's
    earlier ones in scope, as the printer rendered them.
    """
    goal = statement.goal_term
    if not isinstance(goal, Forall):
        return [], [], [], {}, {}
    used = {name for name, _ in statement.binders} | {name for name, _ in statement.hypotheses}
    # every binder's name is taken before a guard is named, so that a guard of
    # an earlier binder is never named like a later one, which would shadow it
    used |= {lean_identifier(var.name) for var, _ in goal.binders}
    names: list[str] = []
    variables: list[Var] = []
    naturals: dict[str, str] = {}
    introduced: dict[str, str] = {}
    guards = list(conjuncts(goal.guard))
    scope = dict(statement.types)
    hypotheses = {name for name, _ in statement.hypotheses}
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
        scope = {**scope, var.name: domain}
        for index, _ in enumerate(conditions):
            names.append(_fresh("hd", used))
            if index == 0 and is_natural(domain):
                naturals[var.name] = names[-1]
        if position == len(goal.binders) - 1:
            for _ in guards:
                names.append(_fresh("hg", used))
    return names, variables, guards, naturals, introduced


#: What a compound attempt falls back through once the context is set up. Each
#: arm has to close the goal: a ``simp_all`` that only simplifies would end the
#: ``first`` with the goal still open, and the arms after it would never run.
_CLOSERS = "first | omega | (simp_all; done) | (simp_all <;> omega)"

#: :data:`_CLOSERS`, with Mathlib's closing tactics after the core ones.
_MATHLIB_CLOSERS = (
    f"{_CLOSERS} | linarith | nlinarith | positivity | (ring_nf; done) "
    "| (push_cast; ring) | (norm_num; done)"
)


def _closers(statement: LeanStatement) -> str:
    """What an attempt falls back through, with Mathlib's tactics where it is imported."""
    return _MATHLIB_CLOSERS if statement.mathlib else _CLOSERS


#: The laws of the exponential that turn a sum or a difference in its argument
#: into a product or a quotient: what :func:`exponential_laws` rewrites with.
#: ``neg_one_mul`` comes first because the printer writes ``exp(-c)`` as
#: ``Real.exp ((-1) * c)``, which ``Real.exp_neg`` does not match as it stands.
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
    """An identity between products of exponentials: split each one, clear them, and compare.

    ``exp(a - b) * exp(s - a) == exp(s - b)`` is not an identity of ``ring``,
    whose atoms ``exp(a - b)``, ``exp(s - a)`` and ``exp(s - b)`` are three
    unknowns. Rewritten by the laws of the exponential, ``exp(x + y) ==
    exp(x) * exp(y)``, ``exp(x - y) == exp(x) / exp(y)`` and ``exp(-x) == 1 /
    exp(x)``, each is a quotient of the exponentials of the variables, whose
    denominators ``field_simp`` knows are not zero, and what is left is an
    identity of ``ring``. That is the algebra of a softmax over shifted
    scores: moving the offset of a sum, ``exp(a - b) * sum(exp(s[j] - a) ...)``,
    and merging two partial sums at a new offset.

    ``split`` is for a goal that is a conjunction, as a claim about the parts
    of a state is: each conjunct is taken alone after the rewrite, and one
    the rewrite left ``True`` (``m == m``) is closed as it stands. Every arm
    closes its goal or fails.
    """
    rewrite = f"simp only [{', '.join(lemmas)}]"
    close = "((try field_simp) <;> ring1)"
    if split:
        return f"({rewrite} <;> (repeat' apply And.intro) <;> (first | trivial | {close}))"
    return f"({rewrite} <;> {close})"


def sum_scripts(
    statement: LeanStatement, until: float | None = None, *, products_only: bool = False
) -> list[str]:
    """Exchange finite sums: distribute, put the sums in one order, and compare the summands.

    Mathlib mode only, for a goal that is an equation, under any universals,
    between two sides that are sums, products of sums or quotients of a sum
    (see :mod:`lanky.sums`). Python reads both sides as ``simp only`` leaves
    them once it has distributed the products into the sums
    (:func:`lanky.sums.spread`), and finds the order of the left side's sums
    under which its summand is the right side's (:func:`lanky.sums.orders`).
    The script distributes with ``Finset.mul_sum``, ``Finset.sum_mul`` and
    ``Finset.sum_div``, exchanges adjacent sums of the left side with
    ``Finset.sum_comm`` until they are in that order, one exchange per
    ``conv``, and then compares the summands under every sum at once with
    ``Finset.sum_congr`` and ``ring``, or the closers after it, or the laws of
    the exponential (:func:`exponential_laws`), which is how the summands of
    ``exp(a - b) * sum(exp(s[j] - a) ...)`` and ``sum(exp(s[j] - b) ...)``
    agree. One script per
    order Python proposes; Lean checks each, so an order that is wrong costs
    an attempt and never a proof. Sum factorization, ``sum(H[c, r] * G[b, q]
    * F[a, p] * u[p, q, r] for p ... for q ... for r ...)`` against the three
    one-axis passes, is proved this way for every size.

    ``until``, a time on :func:`time.monotonic`'s clock, ends the search for
    the order, which is Python and counts against the claim's budget, as the
    family induction's search does.
    """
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
    # each step after the first may find the goal closed already: simp and
    # conv close it by rfl once the two sides are one term
    head = [f"intro {' '.join(names)}"] if names else []
    head.append(f"try simp only [{distribute}]")
    exponential = exponential_laws(tuple(map(statement.qualified, _EXPONENTIAL_LEMMAS)))
    tail = [
        "all_goals refine "
        + " ".join(f"{congruence} rfl fun {name} _ =>" for name in binders)
        + " ?_",
        # the laws come before the closers, whose `ring` succeeds without closing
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
        # the order found, for lanky check --proofs (see lanky.outline)
        plan = SumPlan(goal, left, tuple(order))
        script = "\n".join([*head, *exchanges, *tail])
        scripts.append(Script(script, "by putting the sums in one order", plan))
    return scripts


# }}}
