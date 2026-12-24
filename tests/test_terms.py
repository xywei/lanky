"""Terms: the scope, the operators that build propositions, and binder tracing."""

from __future__ import annotations

import math
import random
import sys
from contextlib import closing

import pymbolic.primitives as prim
import pytest

import lanky
from lanky.prelude import Complex, Fin, Fn, Int, Nat, Real, Refined
from lanky.terms import (
    Abs,
    BuiltinName,
    Comparison,
    Exists,
    Forall,
    LankyEvaluationMapper,
    MixedDomains,
    OpenPoint,
    Polarity,
    Power,
    Product,
    PropositionMixin,
    Scope,
    Sum,
    SymbolicBoolError,
    Undecided,
    UndefinedValue,
    Var,
    abs_,
    asked_by_if_clause,
    binder_assignments,
    binders,
    current_trace,
    evaluate,
    evaluate_annotations,
    exists,
    forall,
    free_variables,
    render,
    structurally_equal,
    sum_,
)
from lanky.testing import Table, check, sort_sampler


def test_scope_invents_variables() -> None:
    scope = Scope()
    assert isinstance(scope["n"], Var)
    assert scope["n"].name == "n"
    # the same name is the same variable on the next lookup
    assert scope["n"] is scope["n"]


def test_scope_leaves_dunders_alone() -> None:
    with pytest.raises(KeyError):
        Scope()["__builtins__"]


def test_comparison_is_a_term_not_a_bool() -> None:
    n = Var("n")
    claim = n + 1 == 2 * n
    assert isinstance(claim, Comparison)
    assert render(claim) == "n + 1 == 2*n"
    assert evaluate(claim, {"n": 1}) is True
    assert evaluate(claim, {"n": 3}) is False


def test_a_comparison_of_an_xor_or_a_shift_is_a_term_not_a_bool() -> None:
    # ^, << and >> built pymbolic's own nodes, whose == compared structurally
    # and answered False, and whose < raised: a kernel's when((k ^ 1) == 0)
    # was traced as a guard that never holds.
    n = Var("n")
    for term, shown in (
        (n ^ 1, "n ^ 1"),
        (1 ^ n, "1 ^ n"),
        (n << 2, "n << 2"),
        (2 << n, "2 << n"),
        (n >> 1, "n >> 1"),
        (8 >> n, "8 >> n"),
    ):
        assert render(term) == shown
        for claim in (term == 0, term != 0, term < 3, term >= n, (term + 1) * 2 > n):
            assert isinstance(claim, Comparison), claim
    assert evaluate((n ^ 1) == 0, {"n": 1}) is True
    assert evaluate((n ^ 1) == 0, {"n": 2}) is False
    assert evaluate((n << 2) > 5, {"n": 2}) is True
    assert evaluate((8 >> n) != 2, {"n": 2}) is False
    assert structurally_equal(n ^ 1, prim.BitwiseXor((Var("n"), 1)))


def test_python_abs_of_a_term_is_lankys_abs() -> None:
    """#94: ``abs()`` of a term was pymbolic's ``Call`` of a variable named ``abs``.

    An ordering of that raised ``expressions don't have an order``, and its
    ``==`` was pymbolic's structural equality, a ``bool`` while the term was
    built: ``(127 == abs(c[i])) * 1`` held ``0``, so a kernel traced it as a
    constant where its body compares.
    """
    k = Var("k")
    element = Var("c")[Var("i")]
    assert isinstance(abs(k), Abs)
    assert structurally_equal(abs(k), Abs(k))
    assert render(abs(k)) == "abs(k)"
    for claim in (
        abs(k) > 2,
        abs(k) + 1 > 2,
        abs(k) * 2 <= k,
        127 == abs(element),
        abs(element) == 127,
        k != abs(element),
        abs(k - 1) >= 0,
    ):
        assert isinstance(claim, Comparison), claim
    assert evaluate(abs(k) > 2, {"k": -3}) is True
    assert evaluate(abs(k) > 2, {"k": 2}) is False
    assert evaluate(127 == abs(element), {"c": [-127], "i": 0}) is True
    assert evaluate(127 == abs(element), {"c": [126], "i": 0}) is False
    # and in a claim, which the property tester samples
    assert check([("k", Int)], [], abs(k) >= 0).ok


def test_truth_value_of_a_proposition_is_refused() -> None:
    with pytest.raises(SymbolicBoolError):
        bool(Var("n") == 0)


def test_symbolic_iteration_binds_one_variable() -> None:
    n = Var("n")
    bound = binders(i for i in Fin[n])
    assert len(bound) == 1
    var, domain = bound[0]
    assert var.name == "i"
    assert domain == Fin[n]


def test_sum_is_a_term_over_a_symbolic_domain() -> None:
    n = Var("n")
    total = sum_(i for i in Fin[n + 1])
    assert isinstance(total, Sum)
    assert render(total) == "sum(i for i in Fin(n + 1))"
    assert evaluate(total, {"n": 4}) == 10


def test_sum_is_a_number_over_a_concrete_domain() -> None:
    assert sum_(i for i in Fin[5]) == 10
    assert forall(i >= 0 for i in Fin[5]) is True


def test_generator_filter_becomes_a_guard() -> None:
    n = Var("n")
    claim = forall(a <= b for a in Fin[n] for b in Fin[n] if a <= b)
    assert isinstance(claim, Forall)
    assert [var.name for var, _ in claim.binders] == ["a", "b"]
    assert render(claim.guard) == "a <= b"
    assert evaluate(claim, {"n": 3}) is True


def test_evaluate_annotations_reads_a_theorem_signature() -> None:
    def scan_monotone(
        n: Nat,
        off: Fn[Fin[n + 1], Nat],
        h0: off(0) == 0,
        hs: all(off(r + 1) >= off(r) for r in Fin[n]),
    ) -> all(off(a) <= off(b) for a in Fin[n + 1] for b in Fin[n + 1] if a <= b):
        """A signature is a statement; the body is never run."""

    annotations = evaluate_annotations(scan_monotone)
    assert list(annotations) == ["n", "off", "h0", "hs", "return"]
    assert annotations["n"] is Nat
    assert annotations["off"] == Fn[Fin[Var("n") + 1], Nat]
    assert render(annotations["h0"]) == "off(0) == 0"
    assert render(annotations["hs"]) == "forall r in Fin(n). off(r + 1) >= off(r)"
    assert isinstance(annotations["return"], Forall)


def test_evaluate_annotations_handles_evaluated_annotations() -> None:
    # Without "from __future__ import annotations" the annotation is an object
    # already; both forms have to work.
    #
    # Two details make this fixture an honest test of the eager path.
    # ``dont_inherit=True``, because compile() otherwise inherits the future
    # statements of *this* module, which has "from __future__ import
    # annotations" at the top, and the fixture would quietly test the string
    # path a second time. And a binding for ``n`` in the namespace, because an
    # eager annotation is evaluated at definition time, where a name lanky
    # would have invented does not exist yet: giving it a Var is what the
    # defaulting Scope does for the string path, done by hand.
    source = "def f(n: Nat) -> n >= 0:\n    pass\n"
    namespace: dict = {"Nat": Nat, "n": Var("n")}
    exec(compile(source, "<eager>", "exec", dont_inherit=True), namespace)
    function = namespace["f"]
    # the annotations really are objects here, not the strings the other path
    # hands over, which is the whole point of the fixture
    assert not isinstance(function.__annotations__["return"], str)
    assert isinstance(function.__annotations__["return"], Comparison)
    annotations = evaluate_annotations(function)
    assert annotations["n"] is Nat
    assert render(annotations["return"]) == "n >= 0"


def test_any_and_abs_are_replaced_too() -> None:
    n = Var("n")
    annotations = evaluate_annotations(_any_and_abs)
    goal = annotations["return"]
    assert render(goal) == "exists i in Fin(n). abs(i - n) == 1"
    assert evaluate(goal, {"n": 2}) is True
    assert evaluate(goal, {"n": 0}) is False
    assert abs_(-3) == 3
    assert render(abs_(n)) == "abs(n)"


def _any_and_abs(n: Nat) -> any(abs(i - n) == 1 for i in Fin[n]):
    """A signature using the two remaining replaced builtins."""


def _bounded_step(nu: Real, u0: Real, u1: Real) -> abs(u0 - nu * (u0 - u1)) <= max(
    abs(u0), abs(u1)
):
    """The CFL story's claim: one upwind step stays within the larger of its two values."""


def test_max_and_min_of_terms_are_one_node_every_reading_reads() -> None:
    """An annotation's ``max`` and ``min`` of terms, as Python's of numbers (design 2.7)."""
    from fractions import Fraction

    from lanky.lean import UnsupportedTerm, render_term
    from lanky.terms import Extremum, max_, min_

    goal = evaluate_annotations(_bounded_step)["return"]
    assert render(goal) == "abs(u0 - nu*(u0 - u1)) <= max(abs(u0), abs(u1))"
    assert evaluate(goal, {"nu": Fraction(1, 2), "u0": 1, "u1": -1}) is True
    assert evaluate(goal, {"nu": 2, "u0": 1, "u1": -1}) is False
    x, y = Var("x"), Var("y")
    smaller = min_(x, y, 0)
    assert isinstance(smaller, Extremum) and render(smaller) == "min(x, y, 0)"
    assert evaluate(smaller, {"x": -3, "y": 2}) == -3
    assert max_(1, 4, 2) == 4 and min_([3, 1]) == 1 and max_(k for k in range(3)) == 2
    with pytest.raises(TypeError, match=r"applies Python's max to a symbolic value"):
        max_([x, y])
    assert render_term(max_(x, y, 0), {"x": Int, "y": Int}) == "max (max x y) 0"
    # the last argument by position: both y are one term (Codex, #187)
    assert render_term(max_(x, y, y), {"x": Int, "y": Int}) == "max (max x y) y"
    assert render_term(min_(y, x, y, y), {"x": Int, "y": Int}) == "min (min (min y x) y) y"
    with pytest.raises(UnsupportedTerm, match="complex numbers, which have no order"):
        render_term(max_(x, y), {"x": Complex, "y": Complex}, mathlib=True)


def _mixed(
    n: Nat, g: Fn[Fin[3], Fin[n], Real], t: Fn[Fin[3], Fin[n], Real]
) -> all(t(x, i) == sum(g(d, c) for d in Fin[3] for c in Fin[n]) for x in Fin[3] for i in Fin[n]):
    """A literal domain beside a symbolic one, in a universal and in a sum."""


def test_a_literal_domain_beside_a_symbolic_one_is_a_binder_in_an_annotation() -> None:
    """``for x in Fin[3] for i in Fin[n]`` is read as two binders, not refused.

    The comprehension walked ``Fin[3]`` and bound a generic point of
    ``Fin[n]`` at each of its points, which has no reading; the annotation
    is read again with ``Fin[3]`` a binder over ``Fin(3)``.
    """
    goal = evaluate_annotations(_mixed)["return"]
    assert isinstance(goal, Forall)
    assert [(var.name, str(sort)) for var, sort in goal.binders] == [
        ("x", "Fin(3)"),
        ("i", "Fin(n)"),
    ]
    total = goal.body.right
    assert isinstance(total, Sum)
    assert [(var.name, str(sort)) for var, sort in total.binders] == [
        ("d", "Fin(3)"),
        ("c", "Fin(n)"),
    ]
    # sum over d < 3 and c < 2 of d + c is 9, wherever t is read
    values = {"n": 2, "g": lambda d, c: d + c, "t": lambda x, i: 9}
    assert evaluate(goal, values) is True
    values["t"] = lambda x, i: 9 + x
    assert evaluate(goal, values) is False


def _walked(c: Fn[Fin[2], Real]) -> sum(c(t) for t in Fin[2]) == c(0) + c(1):
    """A literal domain alone: walked, as it always was."""


def _indexed(n: Nat, f: Fn[Fin[n], Real]) -> all(
    f(i) >= (1, 2, 3)[x] for x in Fin[3] for i in Fin[n]
):
    """A literal domain whose point indexes a tuple: it has to be walked."""


def test_a_literal_domain_alone_is_walked_and_a_point_python_needs_is_refused() -> None:
    """Only an annotation that mixes is read again, and only where it can be.

    A literal domain on its own is walked point by point, so a sum over it is
    its terms. A mixed one whose point the body uses as a Python value, an
    index into a tuple, cannot be a binder, and is refused, naming the mix.
    The refusal outside an annotation is the same error.
    """
    goal = evaluate_annotations(_walked)["return"]
    assert render(goal) == "0 + c(0) + c(1) == c(0) + c(1)"
    with pytest.raises(MixedDomains, match="beside one with a symbolic"):
        evaluate_annotations(_indexed)
    n = Var("n")
    with pytest.raises(MixedDomains, match="nest the walk over the literal domain"):
        forall(i >= x for x in Fin[3] for i in Fin[n])


def test_a_quantifier_over_a_sort_is_sampled_not_enumerated() -> None:
    claim = forall(x >= 0 for x in Nat)
    assert render(claim) == "forall x in Nat. x >= 0"
    with pytest.raises(ValueError, match="infinitely many values"):
        evaluate(claim, {})
    assert evaluate(claim, {}, sort_sampler(random.Random(0), {})) is True


def test_structural_equality_ignores_the_proposition_operators() -> None:
    n = Var("n")
    assert structurally_equal(2 * n, 2 * n)
    assert not structurally_equal(2 * n, 3 * n)


# {{{ how a guard may be written


def test_a_generator_if_clause_becomes_the_guard() -> None:
    """The one place Python may ask for the truth value of a proposition."""
    n = Var("n")
    claim = forall(a <= b for a in Fin[n] for b in Fin[n] if a <= b)
    assert render(claim) == "forall a in Fin(n), b in Fin(n) where a <= b. a <= b"


def test_the_connectives_build_a_compound_guard() -> None:
    n = Var("n")
    both = forall(a <= b for a in Fin[n] for b in Fin[n] if (a <= b) & (b < n))
    assert render(both) == "forall a in Fin(n), b in Fin(n) where a <= b and b < n. a <= b"
    either = forall(a <= b for a in Fin[n] for b in Fin[n] if (a <= b) | (b < n))
    assert render(either) == "forall a in Fin(n), b in Fin(n) where a <= b or b < n. a <= b"
    negated = forall(a <= b for a in Fin[n] for b in Fin[n] if ~(a <= b))
    assert render(negated) == "forall a in Fin(n), b in Fin(n) where not (a <= b). a <= b"


def test_python_or_between_propositions_is_refused() -> None:
    """``or`` short-circuits on the answer lanky gives while capturing a guard.

    Answering the first test truthfully is what records it, and that skips the
    second operand entirely, so the disjunction would silently narrow to its
    left half. There is no answer that both records the guard and keeps the
    right operand, so the only honest thing is to refuse.
    """
    n = Var("n")
    with pytest.raises(SymbolicBoolError, match="short-circuits"):
        forall(a <= b for a in Fin[n] for b in Fin[n] if a <= b or b < n)


def test_python_and_or_as_a_value_is_refused() -> None:
    """In the body of a generator, ``and`` would drop its left operand."""
    n = Var("n")
    p = Var("p")
    q = Var("q")
    with pytest.raises(SymbolicBoolError, match="short-circuits"):
        forall((p(i) < 1) and (q(i) < 1) for i in Fin[n])
    with pytest.raises(SymbolicBoolError, match="short-circuits"):
        forall((p(i) < 1) or (q(i) < 1) for i in Fin[n])


def test_python_not_in_a_guard_is_refused() -> None:
    """``not`` inverts the answer that captures the guard, emptying the range."""
    n = Var("n")
    with pytest.raises(SymbolicBoolError, match="``~"):
        forall(a <= b for a in Fin[n] for b in Fin[n] if not (a <= b))


def test_an_if_statement_inside_a_traced_call_is_refused() -> None:
    """A guard recorded from another frame would belong to the wrong generator."""
    n = Var("n")

    def helper(x):
        if x < 3:  # the mistake: a proposition is not a bool
            return 1
        return 0

    with pytest.raises(SymbolicBoolError, match="outside the ``if`` clause"):
        forall(helper(i) for i in Fin[n])


def test_python_and_between_propositions_still_works() -> None:
    """Documented, because it survives by an accident of CPython's compiler.

    A conjunction in a comprehension filter compiles to two successive tests,
    exactly as two ``if`` clauses do, so both halves are captured and the guard
    is the conjunction that was written. It cannot be told apart from ``if a if
    b`` in the bytecode, so it is not refused; ``&`` is still what to write.
    """
    n = Var("n")
    claim = forall(a <= b for a in Fin[n] for b in Fin[n] if a <= b and b < n)
    assert render(claim) == "forall a in Fin(n), b in Fin(n) where a <= b and b < n. a <= b"


def test_a_truth_value_asked_outside_the_if_clause_is_refused() -> None:
    """A conditional, ``not`` and a comparison of tuples ask from the generator's frame too.

    Each was read as a guard, since the check took any layout it did not know
    for one, and each said something else, which Lean then proved:
    ``all((f(i) if i < 3 else -1) >= 0 for ...)`` was ``f(i) >= 0`` below
    ``3``, and false wherever ``n > 3`` in Python; ``~any(not (i < k) for
    ...)`` was ``~any(False ... if i < k)``, which holds, while Python finds
    ``i = k``; and ``all((i, 0) == (k, 0) for ...)``, or ``if (i, 0) <= (k,
    0)``, recorded the items' ``i == k`` as the guard. Only the ``if`` clause
    records one now.
    """
    n, f = Var("n"), Var("f")
    refused = "and not by its ``if`` clause: a conditional expression"
    with pytest.raises(SymbolicBoolError, match=refused):
        forall((f(i) if i < 3 else -1) >= 0 for i in Fin[n])
    with pytest.raises(SymbolicBoolError, match=refused):
        forall(i >= 0 for i in Fin[n] if (i > 1 if i < 3 else i > 5))
    with pytest.raises(SymbolicBoolError, match=refused):
        exists(not (i < k) for i in Fin[n] for k in Fin[n])
    with pytest.raises(SymbolicBoolError, match=refused):
        forall((i, 0) == (k, 0) for i in Fin[n] for k in Fin[n])
    with pytest.raises(SymbolicBoolError, match=refused):
        forall(i == k for i in Fin[n] for k in Fin[n] if (i, 0) <= (k, 0))
    with pytest.raises(SymbolicBoolError, match=refused):
        forall(i == k for i in Fin[n] for k in Fin[n] if [i] < [k])
    with pytest.raises(SymbolicBoolError, match=refused):
        forall(i == k for i in Fin[n] for k in Fin[n] if (i, 0) != (k, 0))


def test_an_if_clause_is_a_guard_wherever_it_stands() -> None:
    """The clauses the stricter check still reads: every ``if``, and tuples compared with ``==``.

    A comparison with the term on the right is answered by the term's
    reflected operator (``0 < i`` is ``i > 0``), and the items of two tuples
    compared with ``==`` are the clause's own question, asked item by item.
    """
    n = Var("n")
    reflected = forall(i > 0 for i in Fin[n] if 0 < i)
    assert render(reflected) == "forall i in Fin(n) where i > 0. i > 0"
    two = forall(i >= 0 for i in Fin[n] if i > 0 if i < 3)
    assert render(two) == "forall i in Fin(n) where i > 0 and i < 3. i >= 0"
    outer = forall(i <= k for i in Fin[n] if i < 3 for k in Fin[n])
    assert render(outer) == "forall i in Fin(n), k in Fin(n) where i < 3. i <= k"
    tuples = forall(i == k for i in Fin[n] for k in Fin[n] if (i, 0) == (k, 0))
    assert render(tuples) == "forall i in Fin(n), k in Fin(n) where i == k. i == k"


def test_an_if_clause_on_a_line_of_its_own_reads_as_on_one_line() -> None:
    """Python 3.12 compiles the clause differently when it stands on its own line.

    Each condition then jumps to the one instruction that goes on to the next
    point, and ``if a and b``, or two ``if`` clauses, was refused as a use of
    ``and`` that drops a condition (loopty's #917).
    """
    f, n = Var("f"), Var("n")
    # fmt: off
    joined = sum_(
        f(i) for i in Fin[n]
        if (i > 0) and (i < 3)
    )
    assert render(joined) == "sum(f(i) for i in Fin(n) if i > 0 and i < 3)"
    three = sum_(
        f(i)
        for i in Fin[n]
        if (i > 0)
        and (i < 3)
        and (i < n)
    )
    assert render(three) == "sum(f(i) for i in Fin(n) if i > 0 and i < 3 and i < n)"
    two = sum_(
        f(i) for i in Fin[n]
        if i > 0
        if i < 3
    )
    assert render(two) == "sum(f(i) for i in Fin(n) if i > 0 and i < 3)"
    nested = sum_(
        f(i) for i in Fin[n]
        if (i > 0) and (i < 3)
        for k in Fin[n]
        if (k > 0) and (k < i)
    )
    assert render(nested) == (
        "sum(f(i) for i in Fin(n), k in Fin(n) if i > 0 and i < 3 and k > 0 and k < i)"
    )
    # what drops a condition on one line drops it here too
    with pytest.raises(SymbolicBoolError):
        sum_(
            f(i) for i in Fin[n]
            if (i > 0) or (i < 3)
        )
    with pytest.raises(SymbolicBoolError):
        sum_(
            f(i) for i in Fin[n]
            if not ((i > 0) and (i < 3))
        )
    with pytest.raises(SymbolicBoolError):
        sum_(
            f(i) for i in Fin[n]
            if not ((i > 0) or (i < 3))
        )
    with pytest.raises(SymbolicBoolError):
        sum_(
            f(i) for i in Fin[n]
            if (i > 0) and ((i < 3) or (i > 5))
        )
    with pytest.raises(SymbolicBoolError):
        sum_(
            f(i) for i in Fin[n]
            if 0 < i < 3
        )
    with pytest.raises(SymbolicBoolError):
        sum_(
            (f(i) if (i > 0) and (i < 3) else 0) for i in Fin[n]
            if i < 9
        )
    # fmt: on


def test_a_concrete_comprehension_is_left_alone() -> None:
    """Nothing symbolic, nothing to refuse: plain Python keeps working."""
    assert forall(x > 0 for x in [1, 2, 3] if x > 0 and x < 3) is True
    assert forall(x > 0 for x in [1, 2, 3] if x > 5 or x < 3) is True


def test_a_proposition_is_not_a_bool_outside_tracing() -> None:
    n = Var("n")
    with pytest.raises(SymbolicBoolError, match="undefined"):
        bool(n < 1)


def test_a_symbolic_guard_over_a_concrete_domain_is_refused() -> None:
    """A concrete domain is walked, and a symbolic guard over it used to be dropped (#24).

    Capturing the guard answers ``True``, so every point was yielded and the
    builtin answered over all of them: ``sum(1 for i in Fin[3] if n > 100)``
    was ``3``, and ``all`` and ``any`` with a concrete body lost the guard
    the same way. Each is refused now, naming a way to keep the condition.
    """
    f, n = Var("f"), Var("n")
    with pytest.raises(SymbolicBoolError, match="give the domain a symbolic bound"):
        sum_(1 for i in Fin[3] if n > 100)
    with pytest.raises(SymbolicBoolError, match=r"as in ~\(condition\) \| all\(body for"):
        forall(i >= 0 for i in Fin[3] if n > 100)
    with pytest.raises(SymbolicBoolError, match=r"as in \(condition\) & any\(body for"):
        exists(i >= 0 for i in Fin[3] if n > 100)
    # a sum of symbolic values is added up without asking any of them for a
    # truth value, so nothing else noticed the guard go
    with pytest.raises(SymbolicBoolError, match="its guard 'n > 1' is symbolic"):
        sum_(f(i) for i in Fin[2] if n > 1)
    # a guard that mentions the point is named as each point recorded it
    with pytest.raises(SymbolicBoolError, match="its guard 'n > 0 and n > 1'"):
        sum_(1 for i in Fin[2] if i < n)
    # a guard written with `not` held at no point, and the message says why
    with pytest.raises(SymbolicBoolError, match="if it was written with Python's `not`"):
        forall(i >= 0 for i in Fin[3] if not (n > 100))
    # so does one joined with `and` to a concrete condition that holds at no
    # point, and the message does not claim it was a `not`
    with pytest.raises(SymbolicBoolError, match="no point got through it: if it was") as raised:
        sum_(1 for i in Fin[3] if (n > 3) and (i > 5))
    assert "so it was written with" not in str(raised.value)


def test_the_ways_the_refusal_names_keep_the_condition() -> None:
    """A concrete guard is Python's, and the two spellings the refusal suggests work.

    A condition that does not mention the loop variable stands outside the
    quantifier, and a domain with a symbolic bound keeps its guard in the term.
    """
    m, n = Var("m"), Var("n")
    assert sum_(1 for i in Fin[3] if i > 0) == 2
    assert forall(i >= 1 for i in Fin[3] if i > 0) is True
    outside = ~(n > 100) | forall(i > 0 for i in Fin[3])
    assert evaluate(outside, {"n": 3}) is True
    assert evaluate(outside, {"n": 101}) is False
    kept = sum_(1 for i in Fin[m] if n > 100)
    assert render(kept) == "sum(1 for i in Fin(m) if n > 100)"
    assert evaluate(kept, {"m": 3, "n": 3}) == 0
    assert evaluate(kept, {"m": 3, "n": 101}) == 3


def test_all_and_any_over_a_concrete_domain_join_the_terms_they_are_given() -> None:
    """A body that is a term at each point is their conjunction, or their disjunction.

    The builtin asked each value for a truth value: a proposition refused it,
    so ``all(exp(k) >= 1 + k for k in range(3))`` could not be read once
    ``exp`` of a number was a term in an annotation (#81), and a term that is
    a number answered from its structure, so ``all(f(k) for k in range(3))``
    was ``True``. A concrete value that settles the quantifier still does.
    """
    f, n, x = Var("f"), Var("n"), Var("x")
    joined = forall(x > k for k in range(3))
    assert structurally_equal(joined, prim.LogicalAnd((x > 0, x > 1, x > 2)))
    assert evaluate(joined, {"x": 3}) is True
    assert evaluate(joined, {"x": 2}) is False
    some = exists(x > k for k in Fin[3])
    assert structurally_equal(some, prim.LogicalOr((x > 0, x > 1, x > 2)))
    assert evaluate(some, {"x": 1}) is True
    assert evaluate(some, {"x": 0}) is False
    # a single term is itself, and a concrete value settles what it can
    assert structurally_equal(forall(x > k for k in range(1)), x > 0)
    assert forall(x > k if k else k > 0 for k in range(2)) is False
    assert exists(x > k if k else k == 0 for k in range(2)) is True
    assert structurally_equal(forall(x > k if k else k == 0 for k in range(2)), x > 1)
    assert forall(x > k for k in range(0)) is True
    assert exists(x > k for k in range(0)) is False
    # a term that is a number is held as it is, and has no truth value there
    numbers = forall(f(k) for k in range(2))
    assert structurally_equal(numbers, prim.LogicalAnd((f(0), f(1))))
    with pytest.raises(TypeError, match="not a truth value"):
        evaluate(numbers, {"f": Table([0, 1], name="f")})
    # the body can carry a condition the guard could not
    carried = forall(~(n > 100) | (i >= 0) for i in Fin[2])
    assert evaluate(carried, {"n": 3}) is True


# }}}


# {{{ a host that answers the truth values lanky does not


#: lanky's refusals of a truth value asked inside a traced generator, word for
#: word: a host's question changes none of them.
_REFUSED = {
    "boolop": (
        "the proposition {prop!r} was used as an operand of Python's ``and``, "
        "``or`` or ``not``, which short-circuits on a truth value and would "
        "silently drop part of what you wrote; build the connective instead: "
        "``&`` for and, ``|`` for or, ``~`` for not (mind the precedence: "
        "``(a < b) & (b < c)``)"
    ),
    "foreign": (
        "the truth value of {prop!r} was asked for outside the ``if`` clause of "
        "the generator being traced, most likely by an ``if`` or a ``while`` "
        "statement inside a function the annotation calls; a proposition becomes "
        "a bool only when it is evaluated at concrete values"
    ),
    "call": (
        "the truth value of {prop!r} was asked for by a function the generator "
        "being traced calls, or by an ``in`` test, and not by its ``if`` clause: "
        "Python's ``min``, ``max`` and ``sorted`` compare their arguments, and "
        "``x in range(3)`` compares ``x`` with each number in turn, so reading "
        "the answer as a guard would keep one comparison of many and say "
        "something else; a proposition becomes a bool only when it is evaluated "
        "at concrete values"
    ),
    "value": (
        "the truth value of {prop!r} was asked for by the generator being "
        "traced, and not by its ``if`` clause: a conditional expression ``a if "
        "c else b`` picks one branch by it, Python's ``not`` negates it, and a "
        "comparison of two tuples or lists compares their items one by one, "
        "so reading the answer as a guard would keep one branch or one "
        "comparison and say something else; write the condition with the "
        "connectives ``&``, ``|`` and ``~``, in the generator's ``if`` clause "
        "where it is one, and compare items rather than tuples"
    ),
}


def _below_three(x):
    """A helper with an ``if`` of its own, which a term may call."""
    if x < 3:
        return 1
    return 0


@pytest.fixture
def host(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, bool]]:
    """A host tracer's answer to a proposition's truth value, for one test.

    It asks :func:`asked_by_if_clause` from the frame that asked, as a host's
    ``__bool__`` does, and keeps each question with its answer. The
    generator's ``if`` clause is lanky's, and the stand-in records it as the
    guard, as lanky does; every other question it answers ``True``, as one
    run of a host that follows each branch would.
    """
    asked: list[tuple[str, bool]] = []

    def answer(prop: PropositionMixin) -> bool:
        clause = asked_by_if_clause(sys._getframe(1), prop)
        asked.append((render(prop), clause))
        if clause:
            current_trace().add_guard(prop)
        return True

    monkeypatch.setattr(PropositionMixin, "__bool__", answer)
    return asked


def test_the_if_clause_is_the_generators_question(host) -> None:
    """lanky keeps the ``if`` clause, and ``if a and b`` is two questions, both the clause's."""
    f, n = Var("f"), Var("n")
    kept = sum_(f(i) for i in Fin[n] if i < 3)
    assert host == [("i < 3", True)]
    assert render(kept) == "sum(f(i) for i in Fin(n) if i < 3)"
    host.clear()
    both = sum_(f(i) for i in Fin[n] if (i > 0) and (i < 3))
    assert host == [("i > 0", True), ("i < 3", True)]
    assert render(both) == "sum(f(i) for i in Fin(n) if i > 0 and i < 3)"
    host.clear()
    # two tuples compared with == in the clause ask its question item by item
    forall(i == k for i in Fin[n] for k in Fin[n] if (i, 0) == (k, 0))
    assert host == [("i == k", True)]


def test_a_question_in_the_term_is_the_hosts(host) -> None:
    """A conditional expression, ``not``, tuples compared and ``min`` ask in the term.

    None of them is the ``if`` clause, so the host answers each, and asking
    records no guard: the sum the host's answer gives has none.
    """
    f, n = Var("f"), Var("n")
    chosen = sum_((f(i) if i < 3 else 0) for i in Fin[n])
    assert host == [("i < 3", False)]
    assert render(chosen) == "sum(f(i) for i in Fin(n))"
    host.clear()
    exists(not (i < k) for i in Fin[n] for k in Fin[n])
    assert host == [("i < k", False)]
    host.clear()
    forall((i, 0) == (k, 0) for i in Fin[n] for k in Fin[n])
    assert host == [("i == k", False)]
    host.clear()
    sum_(min(i, j) for i in Fin[n] for j in Fin[n])
    assert host == [("j < i", False)]


def test_a_helpers_if_is_the_hosts(host) -> None:
    """An ``if`` in a function the term calls asks from the helper's frame."""
    n = Var("n")
    sum_(_below_three(i) for i in Fin[n])
    assert host == [("i < 3", False)]


def test_the_question_is_about_the_innermost_generator(host) -> None:
    """In a sum inside a sum's term, the inner generator's clause and term are the inner's."""
    f, n = Var("f"), Var("n")
    sum_(sum_((f(j) if i < j else 0) for j in Fin[n]) for i in Fin[n] if i > 0)
    assert host == [("i > 0", True), ("i < j", False)]
    host.clear()
    sum_(sum_(f(j) for j in Fin[n] if j < i) for i in Fin[n])
    assert host == [("j < i", True)]


def test_a_question_the_clause_asks_in_a_way_lanky_refuses_is_not_the_clauses(host) -> None:
    """``if a or b`` asks about ``a`` as an operand, and ``if (i, 0) <= (k, 0)`` about the items.

    Neither is the clause's question, and the host that answers it decides
    which points the clause keeps, which is why a host compares the guards
    of its runs.
    """
    n = Var("n")
    forall(i >= 0 for i in Fin[n] if (i > 0) or (i < 3))
    assert host == [("i > 0", False)]
    host.clear()
    forall(i == k for i in Fin[n] for k in Fin[n] if (i, 0) <= (k, 0))
    assert host == [("i == k", False)]


def test_outside_a_binder_trace_no_question_is_an_if_clause(host) -> None:
    n = Var("n")
    assert current_trace() is None
    assert asked_by_if_clause(sys._getframe(), n < 1) is False
    assert bool(n < 1) is True
    assert host == [("n < 1", False)]


def test_a_host_reads_the_binders_and_names_of_the_innermost_trace() -> None:
    """``current_trace()``, and its ``binders`` and ``names``, are what a host's domain reads."""
    f, n = Var("f"), Var("n")
    seen = []

    def look(*points):
        trace = current_trace()
        seen.append(([var.name for var, _domain in trace.binders], list(trace.names)))
        return f(*points)

    sum_(look(i, j) for i in Fin[n] for j in Fin[n])
    assert seen == [(["i", "j"], ["i", "j"])]
    assert current_trace() is None


@pytest.mark.parametrize(
    ("kind", "prop", "traced"),
    [
        ("value", "i < 3", lambda f, n: sum_((f(i) if i < 3 else 0) for i in Fin[n])),
        ("value", "i < k", lambda f, n: exists(not (i < k) for i in Fin[n] for k in Fin[n])),
        ("value", "i == k", lambda f, n: forall((i, 0) == (k, 0) for i in Fin[n] for k in Fin[n])),
        ("boolop", "i > 0", lambda f, n: sum_(f(i) for i in Fin[n] if (i > 0) or (i < 3))),
        ("call", "j < i", lambda f, n: sum_(min(i, j) for i in Fin[n] for j in Fin[n])),
        ("foreign", "i < 3", lambda f, n: sum_(_below_three(i) for i in Fin[n])),
    ],
    ids=["conditional", "not", "tuples", "or", "min", "helper"],
)
def test_with_no_host_every_refusal_reads_as_it_did(kind, prop, traced) -> None:
    """Without a host, lanky refuses each question but the clause's, in the words it used."""
    with pytest.raises(SymbolicBoolError) as raised:
        traced(Var("f"), Var("n"))
    assert str(raised.value) == _REFUSED[kind].format(prop=prop)


def _branch(n: Nat, f: Fn[Fin[n], Nat]) -> all((f(i) if i < 3 else -1) >= 0 for i in Fin[n]):
    """False wherever ``n > 3``: a conditional expression in a claim."""


def test_a_claim_and_an_annotation_still_refuse_a_conditional_expression() -> None:
    expected = _REFUSED["value"].format(prop="i < 3")
    with pytest.raises(SymbolicBoolError) as raised:
        evaluate_annotations(_branch)
    assert str(raised.value) == expected
    with pytest.raises(SymbolicBoolError) as raised:
        lanky.claim(_branch)
    assert str(raised.value) == expected


# }}}


# {{{ Python's builtins in an annotation


def test_a_builtin_name_is_a_variable_that_calls_the_builtin() -> None:
    """A builtin's name is a :class:`BuiltinName`: Python's function when called concretely.

    It is still a variable where it is not called, a free name, so a plugin
    that refuses a sort written as a free name (loopty's ``a: float``) still
    sees one (#63).
    """
    scope = Scope()
    assert isinstance(scope["min"], BuiltinName)
    assert isinstance(scope["float"], prim.Variable)
    assert structurally_equal(scope["float"], Var("float"))
    assert not isinstance(scope["n"], BuiltinName)
    assert scope["min"] is scope["min"]
    assert scope["round"](0.5) == 0
    assert scope["len"](Fin[3]) == 3


def _negative_zero(z: Complex) -> z * complex(-1, -0.0) == -z:
    """A complex literal with a negative zero imaginary part, written as Python writes one."""


def _rounds_half_up() -> round(0.5) == 1:
    """False in Python, where ``round(0.5)`` is ``0``."""


def _named_like_builtins(min: Nat, len: Nat) -> min + len >= min:
    """Parameters named like builtins, which are the parameters."""


def test_a_builtin_at_concrete_arguments_is_pythons() -> None:
    """``complex(-1, -0.0)`` is the number, and ``round(0.5) == 1`` is answered (#63).

    Both were applications of a free name, ``complex`` or ``round``, which no
    oracle could read as the file run as a program does: the tester could not
    evaluate them, and Lean read ``round`` as Mathlib's, which rounds half up
    (#64).
    """
    goal = evaluate_annotations(_negative_zero)["return"]
    (literal,) = [child for child in goal.left.children if isinstance(child, complex)]
    assert literal == complex(-1, 0)
    assert math.copysign(1.0, literal.imag) == -1.0
    assert evaluate_annotations(_rounds_half_up)["return"] is False
    # a parameter named like a builtin is the parameter, as it always was
    goal = evaluate_annotations(_named_like_builtins)["return"]
    assert render(goal) == "min + len >= min"
    assert not any(isinstance(var, BuiltinName) for var in goal.left.children)


def _uses_min(x: Real, y: Real) -> min(x, y) <= x:
    """True in Python, and about Lean's ``min`` once printed."""


def _uses_complex(x: Real) -> abs(complex(x, 1)) >= 1:
    """``complex`` of a variable, which Python computes and lanky has no term for."""


def _pairwise(n: Nat) -> all(max(i, j) >= i for i in Fin[n] for j in Fin[n]):
    """A builtin in the body of a quantifier."""


def _through_a_generator(n: Nat, f: Fn[Fin[n], Nat]) -> all(
    max(f(i) * k for k in range(3)) >= 0 for i in Fin[n]
):
    """A builtin that compares what a generator over a concrete domain yields."""


def _over_a_symbolic_domain(n: Nat, f: Fn[Fin[n], Nat]) -> all(
    max(f(k) for k in Fin[n]) >= f(i) for i in Fin[n]
):
    """A builtin over a symbolic domain, which would have bound a binder of the quantifier."""


def _prints(n: Nat) -> print(n) == 0:
    """A builtin that is no part of a statement."""


def test_a_builtin_of_a_symbolic_value_is_refused() -> None:
    """``complex(x, 1)`` is refused, naming ``complex``, where it applied a free name (#63).

    ``max`` and ``min`` of terms are lanky's own now, the larger and the
    smaller of their arguments (:class:`lanky.terms.Extremum`); anything else
    is still Python's, refused where it would compute on a term.
    """
    assert render(evaluate_annotations(_uses_min)["return"]) == "min(x, y) <= x"
    with pytest.raises(TypeError, match=r"complex\(x, 1\) applies Python's complex"):
        evaluate_annotations(_uses_complex)
    assert "max(i, j) >= i" in render(evaluate_annotations(_pairwise)["return"])
    # a generator is not looked into, and what the builtin does with it is
    # refused where it asks a proposition for its truth value
    with pytest.raises(SymbolicBoolError, match=r"max\(\(\.\.\. for \.\.\.\)\) asks"):
        evaluate_annotations(_through_a_generator)
    # or where it iterates a symbolic domain, which binds no binder of the
    # quantifier around it
    with pytest.raises(TypeError, match=r"Python's max raised .*cannot iterate Fin\(n\)"):
        evaluate_annotations(_over_a_symbolic_domain)
    with pytest.raises(TypeError, match="calls Python's print, which is no part of a statement"):
        evaluate_annotations(_prints)


def test_a_builtin_that_compares_inside_a_traced_generator_is_refused() -> None:
    """A truth value a builtin asks for is no guard, though it is asked from the generator's frame.

    A builtin has no frame of its own, so ``min(i, j)``, with Python's own
    ``min`` (imported, or this module's), asked for ``j < i`` from the
    generator being traced, and the answer was recorded as its guard: ``all(min(i,
    j) == j for ...)``, false at ``i = 0, j = 1``, became ``j == j`` wherever
    ``j < i``, which Lean proves (#63). So did ``i in range(3)``, which asks for
    ``i == 0`` and stops.
    """
    n = Var("n")
    with pytest.raises(SymbolicBoolError, match="asked for by a function the generator"):
        forall(min(i, j) == j for i in Fin[n] for j in Fin[n])
    with pytest.raises(SymbolicBoolError, match="or by an ``in`` test"):
        forall(i >= 0 for i in Fin[n] if i in range(3))


def _zipped(n: Nat) -> any(i != j for i, j in zip(Fin[n], Fin[n], strict=True)):
    """False in Python, where zip pairs each point with itself."""


def _counted(n: Nat) -> all(k == 0 for k, i in enumerate(Fin[n])):
    """False in Python wherever ``n > 1``, where the count reaches 1."""


def _zipped_generators(n: Nat) -> any(
    i != j for i, j in zip((a for a in Fin[n]), Fin[n], strict=True)
):
    """A generator handed to zip, which zip iterates as lazily as a domain."""


def _zipped_concretely() -> all(i == j for i, j in zip(Fin[3], Fin[3], strict=True)):
    """True: zip over concrete domains, which is Python's."""


def _counted_concretely() -> all(k == 2 - i for k, i in enumerate(reversed(range(3)))):
    """True: Python's enumerate and reversed, which pair ``0`` with ``2``."""


def test_a_builtin_that_iterates_does_so_where_it_is_called() -> None:
    """``zip`` and ``enumerate`` over a symbolic domain are refused, not traced.

    They hand back an iterator that does its work when it is iterated, which
    was while the generator around it was traced: ``zip(Fin[n], Fin[n])``
    bound two independent binders, so ``any(i != j ...)``, false in Python,
    held at ``n = 2``; and ``enumerate(Fin[n])`` bound one point counted
    ``0``, so ``all(k == 0 ...)``, false wherever ``n > 1``, was proved by
    ``simp`` (#63's builtins, which an annotation could not call before).
    """
    with pytest.raises(TypeError, match=r"Python's zip raised at zip\(Fin\(n\), Fin\(n\), strict"):
        evaluate_annotations(_zipped)
    with pytest.raises(TypeError, match=r"Python's enumerate raised .*cannot iterate Fin\(n\)"):
        evaluate_annotations(_counted)
    with pytest.raises(TypeError, match=r"Python's zip raised .*cannot iterate Fin\(n\)"):
        evaluate_annotations(_zipped_generators)
    assert evaluate_annotations(_zipped_concretely)["return"] is True
    assert evaluate_annotations(_counted_concretely)["return"] is True


# }}}


# {{{ three-valued connectives


def _undecided() -> bool:
    raise Undecided("open")


def test_conjoin_and_disjoin_are_kleenes_strong_connectives() -> None:
    """The settling answer wins wherever it stands, and the walk stops there.

    A false operand settles a conjunction and a true one a disjunction,
    whatever an operand before it could not answer; with nothing to settle
    it, the first open answer is raised again. An operand after the settling
    one is never asked.
    """
    from lanky.terms import conjoin, disjoin

    asked: list[bool] = []

    def ask(value: bool):
        def operand() -> bool:
            asked.append(value)
            return value

        return operand

    assert conjoin([_undecided, ask(False), ask(False)]) is False
    assert asked == [False]
    assert disjoin([_undecided, ask(True), ask(True)]) is True
    assert conjoin([ask(True), ask(True)]) is True
    assert disjoin([ask(False), ask(False)]) is False
    with pytest.raises(Undecided, match="open"):
        conjoin([_undecided, ask(True)])
    with pytest.raises(Undecided, match="open"):
        disjoin([ask(False), _undecided])
    with pytest.raises(ZeroDivisionError):
        conjoin([lambda: 1 // 0 > 0, _undecided, ask(True)])
    assert conjoin([]) is True
    assert disjoin([]) is False


def test_a_connective_goes_on_past_an_undecided_operand() -> None:
    """``p | q`` and ``q | p`` agree, and so do ``p & q`` and ``q & p`` (#25).

    ``~all(k < 100 for k in Nat)`` is undecided: the universal held at every
    draw, and under ``~`` that would be used as a certainty. A disjunction
    with a true operand is true, and a conjunction with a false one false,
    whatever that operand is, and the walk used to stop at the undecided
    operand and give the answer up when it came first.
    """
    k, n = Var("k"), Var("n")
    undecided = ~Forall(((k, Nat),), k < 100)
    for claim in (undecided | (n >= 0), (n >= 0) | undecided):
        assert evaluate(claim, {"n": 3}, _sampler()) is True
    for claim in (undecided & (n < 0), (n < 0) & undecided):
        assert evaluate(claim, {"n": 3}, _sampler()) is False
    for claim in (
        undecided | (n < 0),
        (n < 0) | undecided,
        undecided & (n >= 0),
        (n >= 0) & undecided,
    ):
        with pytest.raises(Undecided, match="assumes or denies it"):
            evaluate(claim, {"n": 3}, _sampler())
    # an operand after an undecided one is asked now, and one that is not a
    # proposition is refused, where the undecided operand used to hide it
    with pytest.raises(TypeError, match="not a proposition"):
        evaluate(undecided | (n + 1), {"n": 3}, _sampler())


def test_a_division_by_zero_is_an_operand_with_no_answer() -> None:
    """Python raises where Lean's division is total, and another operand can still settle it.

    ``(10 // n > 1) | (n == 0)`` is true at ``n = 0`` under every reading of
    the division, and it raised ``ZeroDivisionError``; a false operand before
    the division still keeps it from being evaluated at all.
    """
    n = Var("n")
    assert evaluate((10 // n > 1) | (n == 0), {"n": 0}) is True
    assert evaluate((10 // n > 1) & (n != 0), {"n": 0}) is False
    assert evaluate((n > 0) & (10 // n > 1), {"n": 0}) is False
    with pytest.raises(ZeroDivisionError):
        evaluate((10 // n > 1) | (n > 0), {"n": 0})


def test_a_refinement_is_one_conjunction_read_three_valued() -> None:
    """``T & p & q`` rejects a point ``q`` rejects, whatever ``p`` could not answer there.

    As a parameter's sort and as a binder's domain alike: at ``i = 0`` the
    first proposition divides by zero, and the second rejects the point.
    """
    i, n = Var("i"), Var("n")
    assert (Nat & (10 // n > 1) & (n > 5)).holds({"n": 0}) is False
    claim = Forall(((i, Fin[3] & (10 // i > 1) & (i > 5)),), i < 0)
    assert evaluate(claim, {}) is True
    with pytest.raises(ZeroDivisionError):
        (Nat & (10 // n > 1) & (n < 5)).holds({"n": 0})


def _drawn(*points: int):
    """A sampler that draws ``points``, in that order, from whatever it is asked for."""
    return lambda domain: list(points)


def test_a_quantifier_goes_on_past_a_point_with_no_answer() -> None:
    """A universal is the conjunction of its points, and an existential their disjunction (#29).

    Each quantifier used to stop at the first point its body had no answer
    at, though a later point settles it: the body fails there, for a
    universal, or holds there, for an existential. Spelled out point by
    point, the same claim was settled, since the connectives are read
    three-valued (#25), so the two spellings disagreed. Now they agree.
    """
    i, k = Var("i"), Var("k")
    undecided = ~Forall(((k, Nat),), k < 100)
    pointwise = Forall(((i, Fin[2]),), undecided & (i < 1))
    spelled = (undecided & True) & (undecided & False)
    assert evaluate(pointwise, {}, _sampler()) is False
    assert evaluate(spelled, {}, _sampler()) is False
    witnessed = Exists(((i, Fin[2]),), undecided | (i == 1))
    assert evaluate(witnessed, {}, _sampler()) is True
    # a division by zero is a point with no answer too
    assert evaluate(Forall(((i, Fin[3]),), 10 // i > 100), {}) is False
    assert evaluate(Exists(((i, Fin[3]),), 10 // i == 5), {}) is True
    # and so is a draw of a sampled domain: a later draw still refutes it
    assert evaluate(Forall(((k, Nat),), (10 // k >= 0) & (k < 3)), {}, _drawn(0, 4)) is False
    # with nothing to settle it, the first open answer is raised again
    with pytest.raises(ZeroDivisionError):
        evaluate(Forall(((i, Fin[3]),), 10 // i >= 0), {})
    with pytest.raises(Undecided, match="assumes or denies it"):
        evaluate(Forall(((i, Fin[2]),), undecided | (i > 5)), {}, _sampler())
    with pytest.raises(ZeroDivisionError):
        evaluate(Exists(((i, Fin[3]),), 10 // i == 7), {})
    # a point after one with no answer is evaluated now, and a body that is not
    # a proposition there is refused, where the point before used to hide it
    g = Var("g")
    with pytest.raises(TypeError, match="not a truth value"):
        evaluate(Forall(((i, Fin[2]),), g(1 - i)), {"g": Table([5], name="g")})


def test_a_point_whose_guard_has_no_answer_is_settled_by_its_body() -> None:
    """``i in Fin[3] if 10 // i > 4``: the guard divides by zero at ``i = 0``.

    The point is neither in the guarded domain nor out of it. A universal's
    point is an implication, which holds when its body does, whatever the
    guard; an existential's is a conjunction, which fails when its body does.
    Otherwise the point is open, and the quantifier is settled by another
    point or not at all. The guard used to end the walk at ``i = 0``.
    """
    i = Var("i")
    guard = 10 // i > 4
    # the body holds at i = 0, and i = 2 is a counterexample
    assert evaluate(Forall(((i, Fin[3]),), i < 2, guard), {}) is False
    # the body holds at every point, the open one included
    assert evaluate(Forall(((i, Fin[3]),), i >= 0, guard), {}) is True
    # the body fails at the open point and nowhere else: no counterexample
    with pytest.raises(ZeroDivisionError):
        evaluate(Forall(((i, Fin[3]),), i > 0, guard), {})
    # a witness at i = 2, after the open point
    assert evaluate(Exists(((i, Fin[3]),), i == 2, guard), {}) is True
    # the body fails at the open point, which is then no witness either way
    assert evaluate(Exists(((i, Fin[3]),), i == 5, guard), {}) is False
    # the body holds at the open point and nowhere else: no certain witness
    with pytest.raises(ZeroDivisionError):
        evaluate(Exists(((i, Fin[3]),), i == 0, guard), {})


def test_a_point_whose_refinement_or_domain_has_no_answer_does_not_end_the_walk() -> None:
    """A refinement is read as a guard is, and a domain with no answer stands for its points.

    ``Fin[3] & (10 // i > 4)`` cannot place ``i = 0``. ``j in Fin[10 // i]``
    has no points to walk at ``i = 0``, so that part of the domain is open as
    a whole, and the body is not read there; ``i = 1`` still settles the
    quantifier. Both used to end the walk with the division by zero.
    """
    i, j = Var("i"), Var("j")
    refined = Fin[3] & (10 // i > 4)
    assert evaluate(Forall(((i, refined),), i < 2), {}) is False
    assert evaluate(Exists(((i, refined),), i == 2), {}) is True
    with pytest.raises(ZeroDivisionError):
        evaluate(Exists(((i, refined),), i == 0), {})
    nested = ((i, Fin[2]), (j, Fin[10 // i]))
    assert evaluate(Forall(nested, j < 3), {}) is False
    assert evaluate(Exists(nested, j == 4), {}) is True
    with pytest.raises(ZeroDivisionError):
        evaluate(Forall(nested, j < 10), {})
    # a reduction has no such reading: a sum over an open part has no value
    with pytest.raises(ZeroDivisionError):
        evaluate(Sum(nested, j), {})


def test_a_point_with_no_answer_is_not_reached_and_keeps_the_sampled_rules() -> None:
    """The sampled rules stand: a point with no answer is not evidence that a universal holds.

    A sampled universal whose guard has no answer at any draw reached no
    point, so its pass is undecided wherever it stands; and one that held at
    every draw it could answer is undecided under a negation, raising the
    draw it could not answer, rather than saying that it held at every draw.
    """
    k = Var("k")
    with pytest.raises(Undecided, match="passed the guard 10 // k > 100 for certain, so"):
        evaluate(Forall(((k, Nat),), k >= 0, 10 // k > 100), {}, _drawn(0, 0))
    with pytest.raises(ZeroDivisionError):
        evaluate(Forall(((k, Nat),), k < 0, 10 // k > 100), {}, _drawn(0, 0))
    with pytest.raises(ZeroDivisionError):
        evaluate(~Forall(((k, Nat),), 10 // k >= 0), {}, _drawn(0, 1))
    mapper = LankyEvaluationMapper({}, _drawn(0, 4))
    with closing(mapper.guarded_assignments(Forall(((k, Nat),), k >= 0, 10 // k > 1))) as walk:
        points = [(mapper.context["k"], point) for point in walk]
    assert [k for k, _ in points] == [0, 4]
    assert isinstance(points[0][1], OpenPoint) and points[0][1].bound
    assert isinstance(points[0][1].reason, ZeroDivisionError)
    assert points[1][1] is None


# }}}


# {{{ three-valued quantifiers, against every completion of the gaps


#: What an open point raises, as the evaluator and the tester read it.
_NO_ANSWER = (Undecided, ZeroDivisionError, UndefinedValue)

#: Ways to complete ``x // 0`` and ``x % 0``, Lean's first (``Int.fdiv x 0 =
#: 0``, ``Int.fmod x 0 = x``). A statement read three-valued is settled only
#: where every completion settles it the same way.
_COMPLETIONS = (
    (lambda x: 0, lambda x: x),
    (lambda x: 1, lambda x: 0),
    (lambda x: -1, lambda x: 1),
    (lambda x: 3, lambda x: -x),
    (lambda x: x, lambda x: 2),
)

#: The universe a ``Nat`` binder is drawn from, and that the completed reading
#: quantifies over: what is certain over draws from it is true of all of it.
_UNIVERSE = range(5)


class _Completed(LankyEvaluationMapper):
    """The evaluator with every gap filled: no point of any walk is open.

    A division or a remainder by zero takes the completion's value, and a
    ``Nat`` binder ranges over all of :data:`_UNIVERSE`, enumerated.
    """

    def __init__(self, context, completion) -> None:
        super().__init__(context)
        self.div, self.mod = completion

    def map_floor_div(self, expr):
        numerator, denominator = self.rec(expr.numerator), self.rec(expr.denominator)
        return self.div(numerator) if denominator == 0 else numerator // denominator

    def map_remainder(self, expr):
        numerator, denominator = self.rec(expr.numerator), self.rec(expr.denominator)
        return self.mod(numerator) if denominator == 0 else numerator % denominator

    def is_exhaustive(self, domain) -> bool:
        return True

    def _points(self, domain):
        while isinstance(domain, Refined):
            domain = domain.base
        if domain is Nat:
            return _UNIVERSE
        return domain.points(self.rec)


class _Statements:
    """Random statements over small domains, with divisions by zero in them."""

    def __init__(self, rng: random.Random, sampled: bool) -> None:
        self.rng = rng
        self.sampled = sampled
        self.names = 0

    def value(self, scope, depth):
        rng = self.rng
        kinds = ["constant", "variable", "variable"]
        if depth > 0:
            kinds += ["sum", "product", "quotient", "quotient", "remainder"]
        kind = rng.choice(kinds)
        if kind == "constant":
            return rng.randint(-1, 5)
        if kind == "variable":
            return Var(rng.choice(scope))
        a, b = self.value(scope, depth - 1), self.value(scope, depth - 1)
        if kind == "sum":
            return prim.Sum((a, b))
        if kind == "product":
            return prim.Product((a, b))
        if kind == "quotient":
            return prim.FloorDiv(a, b)
        return prim.Remainder(a, b)

    def comparison(self, scope):
        operator = self.rng.choice(["<", "<=", "==", "!=", ">", ">="])
        return prim.Comparison(self.value(scope, 1), operator, self.value(scope, 1))

    def domain(self, scope, name):
        rng = self.rng
        if self.sampled and rng.random() < 0.4:
            domain = Nat
        else:
            v = Var(rng.choice(scope))
            bound = rng.choice(
                [rng.randint(0, 3), prim.Sum((v, 1)), prim.FloorDiv(6, v), prim.Remainder(5, v)]
            )
            domain = Fin[bound]
        if rng.random() < 0.3:
            domain = domain & self.comparison([*scope, name])
        return domain

    def quantifier(self, scope, depth, kind=None):
        binders = []
        inner = list(scope)
        for _ in range(self.rng.choice([1, 1, 2])):
            self.names += 1
            name = f"v{self.names}"
            binders.append((Var(name), self.domain(inner, name)))
            inner.append(name)
        guard = self.comparison(inner) if self.rng.random() < 0.5 else None
        kind = kind or self.rng.choice([Forall, Exists])
        return kind(tuple(binders), self.proposition(inner, depth - 1), guard)

    def proposition(self, scope, depth):
        kinds = ["comparison", "comparison"]
        if depth > 0:
            kinds += ["and", "or", "not", "quantifier", "quantifier", "quantifier"]
        kind = self.rng.choice(kinds)
        if kind == "comparison":
            return self.comparison(scope)
        if kind == "quantifier":
            return self.quantifier(scope, depth)
        if kind == "not":
            return prim.LogicalNot(self.proposition(scope, depth - 1))
        children = (self.proposition(scope, depth - 1), self.proposition(scope, depth - 1))
        return prim.LogicalAnd(children) if kind == "and" else prim.LogicalOr(children)


def _sampler_of(rng: random.Random):
    """A sampler that draws four points of :data:`_UNIVERSE` from whatever it is asked for."""
    return lambda domain: [rng.choice(_UNIVERSE) for _ in range(4)]


@pytest.mark.parametrize("sampled", [False, True])
def test_what_the_evaluator_settles_every_completion_settles_alike(sampled) -> None:
    """A quantifier read three-valued answers only what every reading of its gaps answers.

    The points are a conjunction or a disjunction (#29), so a point with no
    answer, a body, guard, refinement or domain bound that divides by zero,
    is passed over and another point may settle the quantifier. That is
    sound only if each completion of the gaps, Lean's included, settles it
    the same way, and here it is checked on random statements. Over an
    enumerated domain both answers are certain. Over draws a ``False``
    standing ``POSITIVE`` is, and so is a ``True`` standing ``NEGATIVE``; the
    other answer is evidence, and is not checked.
    """
    rng = random.Random(29)
    statements = _Statements(rng, sampled)
    settled = 0
    for _ in range(3000):
        context = {"n": rng.randint(0, 4)}
        statement = statements.proposition(["n"], 3)
        polarity = rng.choice([Polarity.POSITIVE, Polarity.NEGATIVE])
        sampler = _sampler_of(random.Random(rng.random())) if sampled else None
        try:
            answer = evaluate(statement, dict(context), sampler, polarity)
        except _NO_ANSWER:
            continue
        if sampled and answer is not (polarity is Polarity.NEGATIVE):
            continue
        settled += 1
        for completion in _COMPLETIONS:
            completed = _Completed(dict(context), completion)(statement)
            assert completed is answer, (render(statement), context, polarity)
    assert settled > 500


@pytest.mark.parametrize("sampled", [False, True])
def test_a_counterexample_the_tester_names_is_one_in_every_completion(sampled) -> None:
    """The tester's walk of a universal goal refutes it only where every completion does.

    And the point it names is in the guarded domain, with the body false
    there, whatever the gaps are filled with.
    """
    from lanky.testing import _falsify

    rng = random.Random(55)
    statements = _Statements(rng, sampled)
    refuted = 0
    for _ in range(3000):
        context = {"n": rng.randint(0, 4)}
        goal = statements.quantifier(["n"], 3, kind=Forall)
        sampler = _sampler_of(random.Random(rng.random())) if sampled else None
        try:
            holds, point, _failing = _falsify(goal, dict(context), sampler)
        except _NO_ANSWER:
            continue
        if holds:
            if not sampled:
                for completion in _COMPLETIONS:
                    assert _Completed(dict(context), completion)(goal) is True
            continue
        refuted += 1
        at = {**context, **{var.name: point[var.name] for var, _ in goal.binders}}
        for completion in _COMPLETIONS:
            assert _Completed(dict(context), completion)(goal) is False, render(goal)
            reading = _Completed(dict(at), completion)
            for _var, domain in goal.binders:
                assert all(reading(p) for p in getattr(domain, "props", ())), render(goal)
            assert goal.guard is None or reading(goal.guard), render(goal)
            assert reading(goal.body) is False, (render(goal), at)
    assert refuted > 100


# }}}


def test_a_nested_quantifier_keeps_its_binder_names() -> None:
    """A target a nested comprehension closes over is a cell, not a local.

    ``co_varnames`` has only ``.0`` in it for the outer generator here, so the
    names come off the bytecode instead; without that the statement prints
    ``_i0`` and the reader has to guess.
    """
    n = Var("n")
    f = Var("f")
    claim = forall(forall(f(i)(j) >= 0 for j in Fin[n]) for i in Fin[n])
    assert render(claim) == "forall i in Fin(n). forall j in Fin(n). f(i)(j) >= 0"


def test_two_for_clauses_keep_both_names() -> None:
    """CPython fuses the second store with a load; the target is still there."""
    n = Var("n")
    p = Var("p")
    claim = forall(p(a) <= p(b) for a in Fin[n] for b in Fin[n] if a <= b)
    assert render(claim) == "forall a in Fin(n), b in Fin(n) where a <= b. p(a) <= p(b)"


def test_a_sampled_existential_declines_rather_than_answering_false() -> None:
    """``any`` over a sampled sort has no ``False`` to give.

    The draws are four points of an infinite domain, so finding no witness is
    not finding that there is none. The evaluator says so by raising rather
    than by answering, and the property tester drops the draw.
    """
    claim = exists(x == 100 for x in Nat)
    assert render(claim) == "exists x in Nat. x == 100"
    with pytest.raises(Undecided, match="undecided"):
        evaluate(claim, {}, sort_sampler(random.Random(0), {}))
    # a witness among the draws is still an answer
    assert evaluate(exists(x == 0 for x in Nat), {}, sort_sampler(random.Random(0), {}))


def test_an_existential_over_an_index_type_answers_both_ways() -> None:
    """``Fin`` is enumerated, so nothing is held back over it."""
    assert evaluate(exists(i == 2 for i in Fin[4]), {}) is True
    assert evaluate(exists(i == 9 for i in Fin[4]), {}) is False


def test_a_sampled_universal_is_still_refutable() -> None:
    """A failing draw of a ``forall`` is a real counterexample, sampled or not."""
    assert evaluate(forall(x < 3 for x in Nat), {}, sort_sampler(random.Random(1), {})) is False
    assert evaluate(forall(x >= 0 for x in Nat), {}, sort_sampler(random.Random(1), {})) is True


def test_a_short_circuiting_quantifier_restores_the_binder_it_shadowed() -> None:
    """A witness ends the walk early, and the binding has to go back anyway.

    ``all(any(i == 0 for i in Fin[1]) & (i < 2) for i in Fin[3])`` is false at
    the outer ``i = 2``. The inner existential finds its witness at ``i = 0``
    and returns there, so the restoration that used to sit after the loop was
    never reached and the outer ``i < 2`` was answered at the inner ``0``: a
    false statement passed.
    """
    i = Var("i")
    j = Var("j")
    shadowing = Forall(((i, Fin[3]),), Exists(((i, Fin[1]),), i == 0) & (i < 2))
    assert render(shadowing) == "forall i in Fin(3). (exists i in Fin(1). i == 0) and i < 2"
    assert evaluate(shadowing, {}) is False
    # the same shape with nothing shadowed is unchanged
    nested = Forall(((i, Fin[3]),), Exists(((j, Fin[3]),), j == i) & (i < 3))
    assert evaluate(nested, {}) is True
    assert evaluate(Forall(((i, Fin[3]),), Exists(((j, Fin[3]),), j == i) & (i < 2)), {}) is False


def test_an_abandoned_walk_restores_the_binding_it_replaced() -> None:
    """The restoration is in a ``finally``, so leaving the walk early is safe."""
    context = {"i": 7}
    with closing(binder_assignments(((Var("i"), Fin[3]),), context)) as walk:
        for _ in walk:
            break
    assert context["i"] == 7
    fresh: dict[str, object] = {}
    with closing(binder_assignments(((Var("k"), Fin[3]),), fresh)) as walk:
        for _ in walk:
            break
    assert "k" not in fresh


def test_a_binderless_quantifier_renders_as_a_sequent() -> None:
    """A closed statement with hypotheses and no variables is not "forall nothing"."""
    body = Var("p") > 0
    guard = Var("p") > 1
    assert render(Forall((), body, guard)) == "p > 1 |- p > 0"
    assert render(Forall((), body, None)) == "p > 0"


# {{{ a quantifier over a refined domain


def test_a_refined_domain_is_its_base_filtered_by_the_refinement() -> None:
    """``Fin[4] & (k > 0)`` is ``{1, 2, 3}``, and both quantifiers see exactly that.

    The evaluator used to read the domain as if the refinement were not there:
    it had no ``points``, so it was handed to the sampler (and without one it
    could not be walked at all), and the sampler drew from ``Fin[4]`` unfiltered.
    """
    k = Var("k")
    domain = Fin[4] & (k > 0)
    assert evaluate(Forall(((k, domain),), k > 0), {}) is True
    assert evaluate(Exists(((k, domain),), k == 0), {}) is False
    assert evaluate(Exists(((k, domain),), k == 3), {}) is True
    assert evaluate(Sum(((k, domain),), k), {}) == 6
    # a refinement of a refinement keeps both, the inner one read first
    nested = Refined(Refined(Fin[6], (k > 0,)), (6 // k > 1,))
    assert evaluate(Sum(((k, nested),), k), {}) == 1 + 2 + 3
    # the refinement may name other variables in scope, read where it is bound
    n = Var("n")
    assert evaluate(Sum(((k, Fin[5] & (k < n)),), k), {"n": 3}) == 0 + 1 + 2


def test_a_refined_domain_is_enumerated_when_its_base_is() -> None:
    k, n = Var("k"), Var("n")
    assert LankyEvaluationMapper.is_exhaustive(Fin[n] & (k > 0))
    assert LankyEvaluationMapper.is_exhaustive(Refined(Fin[n] & (k > 0), (k < 5,)))
    assert not LankyEvaluationMapper.is_exhaustive(Nat & (k > 0))


def test_a_sampled_refined_domain_keeps_only_the_draws_it_admits() -> None:
    """``Nat & (k > 0)`` is sampled from ``Nat`` and filtered, never read as ``Nat``."""
    k = Var("k")
    claim = Forall(((k, Nat & (k > 0)),), k > 0)
    for seed in range(20):
        assert evaluate(claim, {}, sort_sampler(random.Random(seed), {})) is True
    seen: list[int] = []
    context: dict[str, object] = {}
    walk = binder_assignments(((k, Nat & (k > 0)),), context, sort_sampler(random.Random(0), {}))
    with closing(walk):
        for _ in walk:
            seen.append(context["k"])
    assert seen
    assert all(point > 0 for point in seen)


def test_a_forall_no_draw_of_a_refinement_reaches_is_undecided() -> None:
    """A ``forall`` that looked at no point has not been shown to hold anywhere.

    ``Nat & (k == 1000)`` rejects every draw, so answering ``True`` would be a
    vacuous pass. Over an enumerated base an empty domain is really empty, and
    the vacuous answer is the right one.
    """
    k = Var("k")
    sampler = sort_sampler(random.Random(0), {})
    with pytest.raises(Undecided, match="satisfied its refinement"):
        evaluate(Forall(((k, Nat & (k == 1000)),), k == 1000), {}, sampler)
    with pytest.raises(Undecided, match="undecided"):
        evaluate(Exists(((k, Nat & (k == 1000)),), k == 1000), {}, sampler)
    assert evaluate(Forall(((k, Fin[3] & (k > 5)),), k == 1000), {}) is True
    assert evaluate(Exists(((k, Fin[3] & (k > 5)),), k == k), {}) is False


def test_a_refinement_that_cannot_be_answered_raises_as_a_guard_does() -> None:
    """``Fin[3] & (6 // k > 1)`` has no answer at ``k = 0``, and says so.

    It says so when nothing else settles the quantifier (#29): the body fails
    at ``k = 0`` alone, which is a counterexample only if the point is in the
    domain. A body that holds at ``k = 0`` settles the point whatever the
    refinement says there.
    """
    k = Var("k")
    with pytest.raises(ZeroDivisionError):
        evaluate(Forall(((k, Fin[3] & (6 // k > 1)),), k > 0), {})
    assert evaluate(Forall(((k, Fin[3] & (6 // k > 1)),), k >= 0), {}) is True
    with pytest.raises(TypeError, match="not a truth value"):
        evaluate(Forall(((k, Fin[3] & (k + 1)),), k >= 0), {})


def test_a_filtered_walk_restores_the_binding_it_replaced() -> None:
    """A rejected point is bound to be judged; the old binding still comes back."""
    k = Var("k")
    context = {"k": 7}
    with closing(binder_assignments(((k, Fin[3] & (k > 5)),), context)) as walk:
        assert list(walk) == []
    assert context["k"] == 7
    shadowing = Forall(((k, Fin[3]),), Exists(((k, Fin[3] & (k > 1)),), k == 2) & (k < 2))
    assert evaluate(shadowing, {}) is False


def test_free_variables_see_inside_a_refined_binder_domain() -> None:
    """``Fin[n] & (k < m)`` for the binder ``k`` mentions ``n`` and ``m``.

    The domain was read through ``bound``, which a refinement does not have, so
    neither name was found.
    """
    k, n, m = Var("k"), Var("n"), Var("m")
    assert free_variables(Forall(((k, Fin[n] & (k < m)),), k >= 0)) == {"n", "m"}
    assert free_variables(Exists(((k, Nat & (k > 0)),), k == 1)) == frozenset()


def test_a_fraction_literal_is_a_constant() -> None:
    """A term built node by node may carry a ``Fraction``, and it evaluates as one.

    pymbolic's operators refuse a ``Fraction`` operand, so only a plugin puts
    one into a term, and pymbolic's evaluator refused it as an invalid foreign
    object: the tester could not run such a statement at all, where it should
    refute ``1 - Fraction(2, 1) ** n >= 0`` at ``n = 1``.
    """
    from fractions import Fraction

    import pymbolic.primitives as prim

    from lanky.testing import check

    n = Var("n")
    below = prim.Comparison(
        prim.Sum((1, prim.Product((-1, prim.Power(Fraction(2, 1), n))))), ">=", 0
    )
    assert evaluate(below, {"n": 0}) is True
    assert evaluate(below, {"n": 1}) is False
    assert evaluate(prim.Sum((n, Fraction(1, 2))), {"n": 1}) == Fraction(3, 2)
    report = check([("n", Nat)], [], below)
    assert not report.ok
    assert report.counterexample["n"] >= 1


def test_free_variables_read_a_later_domain_with_the_earlier_binders_bound() -> None:
    """``Fin[i]`` after ``i in Fin[n]`` is the binder ``i``, and not a free name.

    The generator ``all(j < n for i in Fin[n] for j in Fin[i])`` evaluates
    ``Fin[i]`` once the outer ``i`` is bound. The domains used to be collected
    without subtracting the binders before them, so ``i`` came back free. A
    binder's own domain is read before it exists, and keeps its free name.
    """
    i, j, k, n, m = Var("i"), Var("j"), Var("k"), Var("n"), Var("m")
    assert free_variables(Forall(((i, Fin[n]), (j, Fin[i])), j < n)) == {"n"}
    assert free_variables(Sum(((i, Fin[n]), (j, Fin[i + m])), j)) == {"n", "m"}
    # a refinement of a later binder may name an earlier one
    assert free_variables(Exists(((i, Fin[n]), (j, Nat & (j < i))), j == 0)) == {"n"}
    # a binder's own domain is evaluated before the binder is bound
    assert free_variables(Forall(((i, Fin[i]),), i > 0)) == {"i"}
    assert free_variables(Forall(((i, Fin[n]), (j, Fin[j])), j < n)) == {"n", "j"}
    # a binder that shadows an earlier one reads its domain with the earlier one
    # bound, ``all(i < n for i in Fin[n] for i in Fin[i])``, whether the two sit
    # in one quantifier or in nested ones
    assert free_variables(Forall(((i, Fin[n]), (i, Fin[i])), i < n)) == {"n"}
    assert free_variables(Exists(((i, Fin[n]),), Forall(((i, Fin[i]),), i < n))) == {"n"}
    assert free_variables(Forall(((i, Fin[i]), (i, Fin[i])), i < n)) == {"i", "n"}
    # a later domain inside a nested quantifier sees the outer binders as well
    inner = Exists(((j, Fin[i]), (k, Fin[j + m])), k < n)
    assert free_variables(Forall(((i, Fin[n]),), inner)) == {"n", "m"}


# }}}


# {{{ where a sampled quantifier stands


def _sampler(seed: int = 0):
    """A sampler of the tester's own, drawing naturals up to five."""
    return sort_sampler(random.Random(seed), {})


def test_a_sampled_forall_is_confirmed_only_where_it_is_asserted() -> None:
    """``all(k < 100 for k in Nat)`` holds at every draw, and is false.

    Standing where the statement asserts it, that is evidence, the ``TESTED``
    kind; standing anywhere else the ``True`` would be used as a certainty,
    and evaluation declines. A draw that breaks it is a counterexample
    wherever it stands, so ``k < 3`` is ``False`` in every position.
    """
    k = Var("k")
    held = Forall(((k, Nat),), k < 100)
    broken = Forall(((k, Nat),), k < 3)
    assert evaluate(held, {}, _sampler()) is True
    assert evaluate(held, {}, _sampler(), Polarity.POSITIVE) is True
    for polarity in (Polarity.NEGATIVE, Polarity.MIXED):
        with pytest.raises(Undecided, match="evidence that it holds and not proof"):
            evaluate(held, {}, _sampler(), polarity)
        assert evaluate(broken, {}, _sampler(), polarity) is False
    # under a negation, and on either side of a comparison between propositions
    with pytest.raises(Undecided, match="assumes or denies it"):
        evaluate(~held, {}, _sampler())
    with pytest.raises(Undecided, match="used as a value"):
        evaluate(held == True, {}, _sampler())  # noqa: E712 - a proposition, not a bool
    assert evaluate(~broken, {}, _sampler()) is True
    # two negations put it back where it is asserted
    assert evaluate(~~held, {}, _sampler()) is True
    assert evaluate(~~broken, {}, _sampler()) is False


def test_a_universal_reads_its_guard_and_refinements_as_its_antecedent() -> None:
    """A universal's guard and refinements stand opposite to it; an existential's with it.

    ``all(i < 0 for i in Fin[3] if all(k < 100 for k in Nat))`` is true,
    because the guard is false, and it used to be refuted at ``i = 0`` on the
    strength of four draws of ``k``. As a refinement of the binder domain the
    same guard reads the same way. An existential's guard is a conjunct of
    what it claims, so where the existential is asserted a pass is evidence
    for it.
    """
    i, k = Var("i"), Var("k")
    held = Forall(((k, Nat),), k < 100)
    guarded = Forall(((i, Fin[3]),), i < 0, held)
    refined = Forall(((i, Fin[3] & held),), i < 0)
    for claim in (guarded, refined):
        with pytest.raises(Undecided, match="assumes or denies it"):
            evaluate(claim, {}, _sampler())
    assert evaluate(Exists(((i, Fin[3]),), i == 0, held), {}, _sampler()) is True
    assert evaluate(Exists(((i, Fin[3] & held),), i == 0), {}, _sampler()) is True
    # a guard a draw refutes is false for certain, and the universal is vacuous
    broken = Forall(((k, Nat),), k < 3)
    assert evaluate(Forall(((i, Fin[3]),), i < 0, broken), {}, _sampler()) is True


def test_a_sum_over_a_sampled_domain_is_undecided() -> None:
    """Four draws of ``Nat`` are not ``Nat``, and their sum is not the sum.

    A sampled universal inside a sum is used as a value, so it declines too,
    and a sum over an enumerated domain is still added up.
    """
    i, k = Var("i"), Var("k")
    with pytest.raises(Undecided, match="sum over draws is not the sum"):
        evaluate(Sum(((k, Nat),), 1), {}, _sampler())
    with pytest.raises(Undecided, match="sum over draws is not the sum"):
        evaluate(Sum(((i, Fin[3]), (k, Nat)), k), {}, _sampler())
    with pytest.raises(Undecided, match="used as a value"):
        evaluate(Sum(((i, Fin[3]),), 1, Forall(((k, Nat),), k < 100)), {}, _sampler())
    assert evaluate(Sum(((i, Fin[3]),), 1, Forall(((k, Nat),), k < 3)), {}, _sampler()) == 0
    assert evaluate(Sum(((i, Fin[4]),), i), {}, _sampler()) == 6


def test_a_guard_that_rejects_every_draw_leaves_a_universal_undecided() -> None:
    """``all(k < 0 for k in Nat if k > 100)`` held at no draw, because none passed the guard.

    It used to answer ``True``, a vacuous pass over draws that says nothing
    about the guarded domain; the refinement spelling of the same statement
    was already declined. Over an enumerated domain the guarded domain really
    is empty, and the vacuous ``True`` stands.
    """
    k, n = Var("k"), Var("n")
    with pytest.raises(Undecided, match="no draw of Nat passed the guard k > 100"):
        evaluate(Forall(((k, Nat),), k < 0, k > 100), {}, _sampler())
    with pytest.raises(Undecided, match="satisfied its refinement"):
        evaluate(Forall(((k, Nat & (k > 100)),), k < 0), {}, _sampler())
    assert evaluate(Forall(((k, Fin[n]),), k < 0, k > 100), {"n": 5}, _sampler()) is True


def test_a_walk_that_never_draws_is_exhaustive() -> None:
    """Over ``i in Fin[n], k in Nat`` at ``n = 0`` nothing is drawn, and the answer is exact.

    The first binder has no point, so the domain is empty whatever ``Nat``
    would have given: the universal is vacuously true, the existential false,
    and the sum zero. A walk that drew from ``Nat`` is still the sampled kind.
    """
    i, k, n = Var("i"), Var("k"), Var("n")
    binders_ = ((i, Fin[n]), (k, Nat & (k > 100)))
    assert evaluate(Forall(binders_, k < 0), {"n": 0}, _sampler()) is True
    assert evaluate(~Forall(((i, Fin[n]), (k, Nat)), k < 100), {"n": 0}, _sampler()) is False
    assert evaluate(Exists(((i, Fin[n]), (k, Nat)), k >= 0), {"n": 0}, _sampler()) is False
    assert evaluate(Sum(((i, Fin[n]), (k, Nat)), k), {"n": 0}, _sampler()) == 0
    with pytest.raises(Undecided, match="satisfied its refinement"):
        evaluate(Forall(binders_, k < 0), {"n": 2}, _sampler())
    with pytest.raises(Undecided, match="no witness"):
        evaluate(Exists(((i, Fin[n]), (k, Nat)), k > 100), {"n": 2}, _sampler())


def _atoms(inner: bool) -> list:
    """Propositions whose truth is known, paired with it, as functions of the point.

    The sampled ones are the point: their draws say something else, or
    nothing. ``all(k < 100 for k in Nat)`` is false and holds at every draw,
    ``all(k >= 0 for k in Nat)`` is true and holds at every draw, ``all(k < 3
    for k in Nat)`` is false and usually broken, ``any(k > 1000 for k in
    Nat)`` is true and never witnessed, and a guard above every draw leaves a
    false universal with no point. ``inner`` adds the ones that mention the
    binder ``i`` of an enclosing quantifier.
    """
    i, k, n = Var("i"), Var("k"), Var("n")
    atoms = [
        (Forall(((k, Nat),), k < 100), lambda p: False),
        (Forall(((k, Nat),), k >= 0), lambda p: True),
        (Forall(((k, Nat),), k < 3), lambda p: False),
        (Forall(((k, Nat),), k < 0, k > 100), lambda p: False),
        (Exists(((k, Nat),), k > 1000), lambda p: True),
        (Exists(((k, Nat),), k == 0), lambda p: True),
        (n < 2, lambda p: p["n"] < 2),
        (n < 0, lambda p: False),
    ]
    if inner:
        atoms += [
            (i == n, lambda p: p["i"] == p["n"]),
            (Forall(((k, Nat),), k < 100 + i), lambda p: False),
            (Forall(((k, Nat),), k + i >= i), lambda p: True),
        ]
    return atoms


def _statement(rng: random.Random, depth: int, inner: bool = False) -> tuple:
    """A random statement over :func:`_atoms`, with its truth as a function of the point."""
    i, n = Var("i"), Var("n")
    shape = rng.randrange(9) if depth else 0
    if shape == 0 or (inner and shape >= 5):
        return rng.choice(_atoms(inner))
    left, true_left = _statement(rng, depth - 1, inner)
    right, true_right = _statement(rng, depth - 1, inner)
    if shape == 1:
        return ~left, lambda p: not true_left(p)
    if shape == 2:
        return left & right, lambda p: true_left(p) and true_right(p)
    if shape == 3:
        return left | right, lambda p: true_left(p) or true_right(p)
    if shape == 4:
        return left == right, lambda p: true_left(p) == true_right(p)
    # a quantifier over Fin[n + 1], with a guard or a refinement read from a
    # statement about its binder, or a sum counting the points of one
    body, true_body = _statement(rng, depth - 1, inner=True)
    guard, true_guard = _statement(rng, depth - 1, inner=True)

    def points(p):
        return [{**p, "i": value} for value in range(p["n"] + 1)]

    if shape == 5:
        return Forall(((i, Fin[n + 1]),), body, guard), lambda p: all(
            true_body(q) for q in points(p) if true_guard(q)
        )
    if shape == 6:
        return Forall(((i, Fin[n + 1] & guard),), body), lambda p: all(
            true_body(q) for q in points(p) if true_guard(q)
        )
    if shape == 7:
        return Exists(((i, Fin[n + 1]),), body, guard), lambda p: any(
            true_body(q) for q in points(p) if true_guard(q)
        )
    count = rng.randrange(3)
    return Sum(((i, Fin[n + 1]),), 1, body) == count, lambda p: count == sum(
        1 for q in points(p) if true_body(q)
    )


def test_every_answer_is_one_its_position_allows() -> None:
    """Random statements over propositions whose truth is known, at every polarity.

    Standing ``POSITIVE`` a ``False`` has to be false, which is what makes a
    refutation real; standing ``NEGATIVE`` a ``True`` has to be true, which is
    what lets a hypothesis admit a draw; standing ``MIXED`` every answer has
    to be right. ``Undecided`` is always allowed. The statements combine the
    atoms with the connectives, comparisons between propositions, guarded and
    refined quantifiers over ``Fin[n + 1]`` and sums, and the rule the pieces
    are tested for one by one above has to hold for every combination.
    """
    rng = random.Random(0)
    decided = 0
    for trial in range(200):
        term, truth = _statement(rng, 4)
        for n in range(4):
            for polarity in Polarity:
                try:
                    answer = evaluate(term, {"n": n}, _sampler(trial), polarity)
                except Undecided:
                    continue
                decided += 1
                expected = truth({"n": n})
                if polarity is Polarity.POSITIVE:
                    allowed = answer or not expected
                elif polarity is Polarity.NEGATIVE:
                    allowed = expected or not answer
                else:
                    allowed = answer is expected
                assert allowed, (render(term), n, polarity, answer)
    # the check is only worth something if a fair share of answers were given
    assert decided > 500


def _divided(rng: random.Random, depth: int) -> tuple:
    """A random statement whose atoms may divide by zero, with its truth per reading.

    ``10 // n > 1`` and ``10 % n == 0`` have no value at ``n = 0`` in Python,
    and a total division gives them one, so the truth takes a ``reading``
    that says what each of them is there. The sampled atoms of
    :func:`_atoms` are mixed in, so that an open answer meets an evidence
    one in the same connective.
    """
    n = Var("n")
    shape = rng.randrange(4) if depth else 0
    if shape == 0:
        divided = [
            (10 // n > 1, lambda p, r: r[0] if p["n"] == 0 else 10 // p["n"] > 1),
            (10 % n == 0, lambda p, r: r[1] if p["n"] == 0 else 10 % p["n"] == 0),
        ]
        sampled = [
            (atom, lambda p, r, truth=truth: truth(p)) for atom, truth in _atoms(False)
        ]
        return rng.choice(divided + sampled)
    left, true_left = _divided(rng, depth - 1)
    right, true_right = _divided(rng, depth - 1)
    if shape == 1:
        return ~left, lambda p, r: not true_left(p, r)
    if shape == 2:
        return left & right, lambda p, r: true_left(p, r) and true_right(p, r)
    return left | right, lambda p, r: true_left(p, r) or true_right(p, r)


def test_every_answer_holds_under_every_reading_of_a_division_by_zero() -> None:
    """A connective settled past a division by zero is settled whatever the quotient is.

    ``&`` and ``|`` read a ``ZeroDivisionError`` as an operand with no answer
    (#25), and another operand may settle them: ``(10 // n > 1) | (n == 0)``
    is true at ``n = 0`` under every reading of the division, Lean's total
    one included. So every answer, at every polarity, has to be one its
    position allows under each reading, and the tester's refutations have to
    be real under each.
    """
    rng = random.Random(0)
    readings = [(a, b) for a in (False, True) for b in (False, True)]
    decided = 0
    for trial in range(150):
        term, truth = _divided(rng, 4)
        for n in range(3):
            for polarity in (Polarity.POSITIVE, Polarity.NEGATIVE):
                try:
                    answer = evaluate(term, {"n": n}, _sampler(trial), polarity)
                except (Undecided, ZeroDivisionError):
                    continue
                decided += 1
                for reading in readings:
                    expected = truth({"n": n}, reading)
                    if polarity is Polarity.POSITIVE:
                        allowed = answer or not expected
                    else:
                        allowed = expected or not answer
                    assert allowed, (render(term), n, polarity, answer, reading)
        report = check([("n", Nat)], [], term, samples=20, seed=trial)
        if not report.ok:
            point = {"n": report.counterexample["n"]}
            assert not any(truth(point, reading) for reading in readings), render(term)
    assert decided > 300


# }}}


# {{{ a Fraction as an operand, and the text a term renders as


def test_a_fraction_is_an_operand_as_an_int_is() -> None:
    """``x ** Fraction(1, 3)`` keeps its exponent, and ``Fraction(1, 3) * x`` is a product (#76).

    pymbolic's operators take no ``Fraction``, so Python fell back on the
    ``Fraction``'s own: the exponent became the float ``0.3333333333333333``,
    which every oracle reads as the rational it holds and not as a third, and
    the product raised ``TypeError``. Every operator builds its node now, as
    pymbolic builds it for a number, on either side of the term, and the node
    is lanky's, so the next operator is lanky's too. For ``Fraction(1, 3) **
    x`` Python asks the ``Fraction`` first, and before CPython 3.12.5 its
    ``__pow__`` handed the term the float ``0.3333333333333333``
    (gh-119189); the base is the ``Fraction`` on every version, and a float
    written as one stays a float.
    """
    from fractions import Fraction

    x = Var("x")
    third = Fraction(1, 3)
    built = {
        "x + 1/3": (x + third, prim.Sum((x, third))),
        "1/3 + x": (third + x, prim.Sum((third, x))),
        "x - 1/3": (x - third, prim.Sum((x, -third))),
        "1/3 - x": (third - x, prim.Sum((third, prim.Product((-1, x))))),
        "x * 1/3": (x * third, prim.Product((x, third))),
        "1/3 * x": (third * x, prim.Product((third, x))),
        "x / 1/3": (x / third, prim.Quotient(x, third)),
        "1/3 / x": (third / x, prim.Quotient(third, x)),
        "x // 1/3": (x // third, prim.FloorDiv(x, third)),
        "1/3 // x": (third // x, prim.FloorDiv(third, x)),
        "x % 1/3": (x % third, prim.Remainder(x, third)),
        "1/3 % x": (third % x, prim.Remainder(third, x)),
        "x ** 1/3": (x**third, prim.Power(x, third)),
        "1/3 ** x": (third**x, prim.Power(third, x)),
    }
    for written, (term, expected) in built.items():
        assert structurally_equal(term, expected), (written, render(term))
        # a lanky node, whose comparison builds a proposition
        assert isinstance(term == 0, Comparison), written
    assert render(x**third) == "x**(1/3)"
    assert render(third * x) == "1/3*x"
    assert render(third**x) == "(1/3)**x"
    assert render(Fraction(2) ** x) == "2**x"
    assert structurally_equal(0.5**x, prim.Power(0.5, x))
    assert structurally_equal(float(third) ** x, prim.Power(float(third), x))
    assert evaluate(third * x, {"x": 6}) == 2
    # a statement over the reals with a cube root, which the float exponent
    # had the tester refute at x = 2
    report = check([("x", Real & (x > 0))], [], (x**third) ** 3 == x)
    assert report.ok and report.valid == 200, report


def test_a_negation_renders_as_a_unary_minus() -> None:
    """``-x`` reads ``-x`` wherever it stands, and not ``-1*x`` (#69).

    pymbolic builds a negation as a product whose first factor is ``-1``,
    and only a summand was read back as a subtraction. A negation is a unary
    minus now, at the precedence Python gives one, between ``*`` and ``**``.
    """
    x, y, n = Var("x"), Var("y"), Var("n")
    assert render(-x) == "-x"
    assert render(-x == -x) == "-x == -x"
    assert render(-(x * y)) == "-x*y"
    assert render((-x) ** 2) == "(-x)**2"
    assert render(-(x**2)) == "-x**2"
    assert render(x * -y) == "x*-y"
    assert render(y - x) == "y - x"
    assert render(-x + y) == "-x + y"
    # behind a unary minus, a floor division keeps its brackets: Python reads
    # -n // 2 as (-n) // 2
    assert render(-(n // 2) + 1) == "-(n // 2) + 1"
    assert render(-(n // 2) * y) == "-(n // 2)*y"
    assert render(-(x + y)) == "-(x + y)"


def test_a_rendered_term_brackets_what_python_would_read_otherwise() -> None:
    """A floor division after a factor, a negative base, and a power as a base keep brackets.

    ``a*b // c`` is ``(a*b) // c`` to Python, ``-2**n`` is ``-(2**n)``,
    ``x**y**2`` is ``x**(y**2)``, and a ``Fraction`` prints with a slash,
    so each of them read as another number than the term's.
    """
    from fractions import Fraction

    a, b, n, x, y = (Var(name) for name in "abnxy")
    assert render(a * (b // 2)) == "a*(b // 2)"
    assert render(a * (b % 2)) == "a*(b % 2)"
    assert render(2 * (n // 2) == n) == "2*(n // 2) == n"
    assert render(Power(-2, n)) == "(-2)**n"
    assert render((x**y) ** 2) == "(x**y)**2"
    assert render(x ** (y**2)) == "x**y**2"
    assert render(x / Fraction(1, 3)) == "x / (1/3)"
    assert render(x**-1) == "x**(-1)"


def _random_arithmetic(rng: random.Random, depth: int) -> object:
    """A random arithmetic term over ``x``, ``y`` and ``z``, built with lanky's operators."""
    from fractions import Fraction

    if depth == 0 or rng.random() < 0.2:
        return rng.choice(
            [Var("x"), Var("y"), Var("z"), 2, 3, -2, Fraction(1, 3), Fraction(-3, 2)]
        )
    left, right = _random_arithmetic(rng, depth - 1), _random_arithmetic(rng, depth - 1)
    choice = rng.randrange(8)
    if choice == 0:
        # a negated literal is a node only when it is built as one
        return -left if isinstance(left, prim.ExpressionNode) else Product((-1, left))
    if choice == 1:
        return Power(left, rng.randrange(3))
    operators = [
        lambda p, q: p + q,
        lambda p, q: p - q,
        lambda p, q: p * q,
        lambda p, q: p / q,
        lambda p, q: p // q,
        lambda p, q: p % q,
    ]
    if not any(isinstance(side, prim.ExpressionNode) for side in (left, right)):
        left = Var("x")
    operator = operators[choice - 2]
    try:
        return operator(left, right)
    except ZeroDivisionError:
        return left


def test_a_rendered_term_reads_back_as_the_same_number() -> None:
    """Python reads what :func:`render` prints as the number the term evaluates to.

    The ledger's statement column is the text, so a bracket it drops says
    something else than the claim: ``-(n // 2) + 1`` printed ``-n // 2 + 1``,
    and ``(-2)**n`` printed ``-2**n``. Random terms are rendered, the text is
    parsed as Python parses it, and evaluated with every number exact, and it
    has to agree with the term's exact reading.
    """
    import ast
    from fractions import Fraction

    from lanky.terms import exact_reading

    class _Exact(ast.NodeTransformer):
        """Every number a ``Fraction``: ``1/3`` is a third, and ``a // b / c`` no float.

        An integer literal is made one, and so is a floor division's value,
        which Python gives as an ``int`` even of two fractions. The parse is
        Python's, which is what is being tested.
        """

        def visit_Constant(self, node: ast.Constant) -> ast.AST:
            if isinstance(node.value, int):
                return ast.Call(ast.Name("Fraction", ast.Load()), [node], [])
            return node

        def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
            self.generic_visit(node)
            if isinstance(node.op, ast.FloorDiv):
                return ast.Call(ast.Name("Fraction", ast.Load()), [node], [])
            return node

    rng = random.Random(7)
    compared = 0
    for _ in range(600):
        term = _random_arithmetic(rng, 4)
        if not isinstance(term, prim.ExpressionNode):
            continue
        text = render(term)
        tree = ast.fix_missing_locations(_Exact().visit(ast.parse(text, mode="eval")))
        code = compile(tree, "<rendered>", "eval")
        for values in (
            {"x": Fraction(2), "y": Fraction(-3), "z": Fraction(5)},
            {"x": Fraction(-5, 2), "y": Fraction(7), "z": Fraction(-1)},
        ):
            try:
                with exact_reading():
                    expected = evaluate(term, dict(values))
                read = eval(code, {"__builtins__": {}, "Fraction": Fraction}, dict(values))
            except (ZeroDivisionError, Undecided, OverflowError):
                continue
            assert read == expected, (text, values)
            compared += 1
    assert compared > 500


def test_subclasses_of_add_product_and_sum_render_and_evaluate() -> None:
    """Plugin subclasses of Add, Product, and Sum dispatch like their base classes."""
    from lanky.terms import Add, compile_eval

    class _Difference(Add):
        pass

    class _ExplicitProduct(Product):
        pass

    class _CustomSum(Sum):
        pass

    x, y, i, n = Var("x"), Var("y"), Var("i"), Var("n")
    diff = _Difference((x, _ExplicitProduct((-1, y))))
    assert render(diff) == "x - y"
    assert evaluate(diff, {"x": 7, "y": 2}) == 5
    fn = compile_eval(diff)
    assert fn({"x": 7, "y": 2}, None) == 5

    custom_sum = _CustomSum(((i, Fin[n]),), i)
    assert render(custom_sum) == "sum(i for i in Fin(n))"
    assert evaluate(custom_sum, {"n": 4}) == 6


# }}}
