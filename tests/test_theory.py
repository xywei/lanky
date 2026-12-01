"""The @claim theory: statements, native calls, and property tests."""

from __future__ import annotations

import functools
import math
import re
import threading

import numpy as np
import pytest

from lanky import claim, exp
from lanky.conditions import ConditionNotMet
from lanky.ledger import Fact, Status
from lanky.oracles.test import TestOracle
from lanky.plugins import registry
from lanky.prelude import Fin, Fn, Int, Nat, Real
from lanky.terms import Undecided, Var, evaluate_annotations
from lanky.theory import Axiom, CitedClaim, Claim, Theorem


@claim
def gauss(n: Nat) -> 2 * sum(i for i in Fin[n + 1]) == n * (n + 1):
    """Twice the sum of 0 .. n is n * (n + 1)."""


def false_theorem() -> Theorem:
    """A deliberately false theorem, built inside a function.

    It lives here rather than at module level so that lanky's pytest plugin,
    which collects module-level theorems as test items, does not collect a
    statement this suite means to refute.
    """

    @claim
    def wrong(n: Nat) -> sum(i for i in Fin[n + 1]) == n:
        """False as soon as n is at least two."""

    return wrong


@claim
def bounded(n: Nat, k: Int, h: k >= n) -> k + 1 > n:
    """A hypothesis restricts which draws count."""


def test_the_signature_is_the_statement() -> None:
    assert isinstance(gauss, Theorem)
    assert gauss.variables == (("n", Nat),)
    assert gauss.hypotheses == ()
    assert gauss.statement == "n : Nat |- 2*sum(i for i in Fin(n + 1)) == n*(n + 1)"
    assert bounded.statement == "n : Nat, k : Int | k >= n |- k + 1 > n"


def test_the_decorator_registers_in_import_order() -> None:
    names = [obj.__name__ for obj in registry.objects if isinstance(obj, Theorem)]
    assert "gauss" in names
    assert names.index("gauss") < names.index("bounded")


def test_calling_a_claim_evaluates_it_at_concrete_values() -> None:
    assert gauss(n=4) is True
    assert gauss(4) is True
    assert false_theorem()(n=3) is False
    # a claim whose condition fails at the values does not apply there
    with pytest.raises(ConditionNotMet) as refused:
        bounded(n=3, k=0)
    assert str(refused.value) == (
        "bounded does not apply at these values: its condition h, k >= n, fails there"
    )
    assert refused.value.claim == "bounded" and refused.value.condition == "h"
    assert bounded(n=3, k=5) is True
    assert bounded(3, 5) is True
    with pytest.raises(TypeError, match="needs values for n"):
        gauss()
    with pytest.raises(TypeError, match="h is a condition of bounded, which the call answers"):
        bounded(n=3, k=5, h=True)
    with pytest.raises(TypeError, match="bounded is given n twice"):
        bounded(3, n=3, k=5)


def test_calling_a_claim_at_symbolic_values_is_its_statement() -> None:
    from lanky.terms import Forall, render

    applied = gauss(Var("m") - 1)
    assert render(applied) == "2*sum(i for i in Fin(m - 1 + 1)) == (m - 1)*(m - 1 + 1)"
    implied = bounded(Var("m"), Var("j"))
    assert isinstance(implied, Forall) and implied.binders == ()
    assert render(implied.guard) == "j >= m"
    assert render(implied.body) == "j + 1 > m"


def test_a_true_theorem_passes_the_property_test() -> None:
    ok, counterexample = gauss.test(n=30)
    assert ok
    assert counterexample is None
    report = gauss.report(n=30)
    assert report.valid == 30


def test_direct_sampling_reports_a_refuted_reading_before_testing_its_term(tmp_path) -> None:
    from lanky.check import import_path

    path = tmp_path / "misread.py"
    path.write_text(
        "from __future__ import annotations\nfrom lanky import claim\n"
        "from lanky.prelude import Nat\n"
        "def table(i): return 1 if isinstance(i, int) and i > 0 else 0\n"
        "@claim\ndef looked_up(n: Nat) -> table(n) == 0: pass\n",
        encoding="utf-8",
    )
    looked_up = import_path(path).looked_up
    report = looked_up.report(n=4)
    assert not report.ok and report.counterexample["n"] > 0
    assert "something else than what was written" in report.reason
    assert looked_up.test(n=4) == (False, report.counterexample)


def test_a_false_theorem_returns_a_counterexample() -> None:
    ok, counterexample = false_theorem().test(n=30)
    assert not ok
    assert counterexample is not None
    assert counterexample["n"] not in (0, 1)


def test_hypotheses_filter_the_draws() -> None:
    report = bounded.report(n=20)
    assert report.ok
    assert 0 < report.valid <= 20
    assert report.samples > report.valid


def test_a_theorem_becomes_an_assumed_fact_until_an_oracle_speaks() -> None:
    fact = gauss.fact()
    # the id names the definition, not only the qualified name: module, name
    # and line, which is what keeps two same-named theorems apart in one ledger;
    # the module is the one this file's path gives it, tests/ being no package
    assert fact.id == f"claim:test_theory.gauss@{gauss.line}"
    assert fact.id == gauss.fact_id
    assert fact.kind == "claim"
    assert fact.status is Status.ASSUMED
    assert fact.owner == "gauss"
    assert fact.where.startswith("test_theory.py:")
    assert fact.statement == gauss.statement


def test_the_closed_term_carries_binders_and_guard() -> None:
    term = bounded.term
    assert [var.name for var, _ in term.binders] == ["n", "k"]
    assert term.guard is not None


def test_families_are_sampled_as_tables() -> None:
    @claim
    def head_is_smallest(
        n: Nat,
        f: Fn[Fin[n + 1], Nat],
        h0: f(0) == 0,
    ) -> f(0) <= f(n):
        """The sampler satisfies a definitional hypothesis rather than rejecting."""

    report = head_is_smallest.report(n=20)
    assert report.ok
    assert report.valid == 20


def test_a_family_with_several_indices_is_applied_at_all_of_them_at_once() -> None:
    """``F[i, j]``, ``F(i, j)`` and ``F(i)(j)`` are one entry, to the tester and natively.

    A matrix is ``Fn[Fin[n], Fin[m], Int]``, a family of families. The tester
    drew it as a table of tables and applied a table at one index only, so a
    claim that wrote ``F[i, j]`` could not be tested at all ("could not
    run"), and a theorem called with a nested list could not read it.
    """
    from lanky.faithful import faithful_fact

    @claim
    def entries(n: Nat, m: Nat, F: Fn[Fin[n], Fin[m], Int]) -> all(
        (F[i, j] == F(i)(j)) & (F(i, j) == F[i][j]) for i in Fin[n] for j in Fin[m]
    ):
        """Three spellings of one entry."""

    report = entries.report(n=30)
    assert report.ok, report.counterexample
    assert report.valid == 30
    assert entries(n=2, m=3, F=[[1, 2, 3], [4, 5, 6]])
    assert faithful_fact(entries).status is Status.TESTED

    @claim
    def symmetric(n: Nat, F: Fn[Fin[n], Fin[n], Int]) -> all(
        F[i, j] == F[j, i] for i in Fin[n] for j in Fin[n]
    ):
        """False: a matrix is not symmetric in general."""

    ok, counterexample = symmetric.test(n=60)
    assert not ok
    assert counterexample is not None
    assert symmetric(n=2, F=[[1, 2], [2, 3]])
    assert not symmetric(n=2, F=[[1, 2], [3, 4]])


def test_a_family_over_a_sort_is_applied_at_several_indices_in_its_reading() -> None:
    """A family over ``Nat`` is drawn as the reading applies it, at one index or several."""
    from lanky.faithful import faithful_fact

    @claim
    def entries(f: Fn[Nat, Nat, Int]) -> all(f[a, b] == f(a)(b) for a in Nat for b in Nat):
        """Two spellings of one entry of a family the tester cannot tabulate."""

    assert faithful_fact(entries).status is Status.TESTED


def test_a_table_is_applied_at_as_many_indices_as_it_has() -> None:
    from lanky.testing import Table

    matrix = Table([Table([1, 2]), Table([3, 4])], name="F")
    assert matrix[1, 0] == matrix(1, 0) == matrix(1)(0) == matrix[1][0] == 3
    with pytest.raises(TypeError, match=r"^F is applied at 3 indices and has 2: at 2 indices it "):
        matrix[1, 0, 0]
    with pytest.raises(TypeError, match=r"^F is applied at no index: write F\[i\]"):
        matrix()


def test_a_claim_that_gives_a_matrix_three_indices_says_so_in_its_reason() -> None:
    """``F[i, i, i]`` of a matrix: the tester could not run it, and says how many ``F`` has."""

    @claim
    def over(n: Nat, F: Fn[Fin[n], Fin[n], Int], i: Fin[n]) -> F[i, i, i] == F[i, i, i]:
        """A matrix applied at three indices."""

    fact = TestOracle().establish(over.fact())
    assert fact.status is Status.ASSUMED
    assert re.search(
        r"F is applied at 3 indices and has 2: at 2 indices it holds -?\d+, which is not a "
        r"family$",
        fact.provenance["reason"],
    ), fact.provenance["reason"]


def test_a_matrix_given_to_a_theorem_in_the_wrong_shape_is_refused_by_name() -> None:
    """A flat list, a dict, a scalar or an array with an axis too many: the message says why."""

    @claim
    def trace(n: Nat, F: Fn[Fin[n], Fin[n], Int]) -> sum(F[i, i] for i in Fin[n]) == sum(
        F(i)(i) for i in Fin[n]
    ):
        """True."""

    wanted = (
        r"give F as nested lists, one level per index, F=\[\[\.\.\.\], \[\.\.\.\]\], an "
        r"array with 2 axes, or a function$"
    )
    shown = r"F, a family with 2 indices \(Fn\[Fin\(n\), Fin\(n\), Int\]\)"
    with pytest.raises(TypeError, match=rf"^F\[0\] is 1, where {shown}, needs a row: {wanted}"):
        trace(n=2, F=[1, 2, 3, 4])
    with pytest.raises(TypeError, match=rf"^F is a dict, where {shown}, needs a family: {wanted}"):
        trace(n=2, F={(0, 0): 1, (0, 1): 2, (1, 0): 3, (1, 1): 4})
    with pytest.raises(TypeError, match=rf"^F is 3, where {shown}, needs a family: {wanted}"):
        trace(n=2, F=3)
    with pytest.raises(
        TypeError, match=rf"^F\[0\]\[0\] is array\(\[1, 1\]\), where {shown}, has an entry: "
    ):
        trace(n=2, F=np.ones((2, 2, 2), dtype=int))
    # a row too short is a point outside the domain, named by its row
    with pytest.raises(Undecided, match=r"^F\[1\] is applied at 1, which is outside"):
        trace(n=2, F=[[1, 2], [3]])


def test_a_function_given_for_a_matrix_is_applied_as_the_claim_writes_the_entry() -> None:
    """``lambda i, j: ...``, ``lambda i: lambda j: ...`` or a list of rows that are functions."""

    @claim
    def spellings(n: Nat, F: Fn[Fin[n], Fin[n], Int], i: Fin[n], j: Fin[n]) -> (
        F[i, j] == F(i)(j)
    ) & (F(i, j) == F[i][j]):
        """Three spellings of one entry."""

    @claim
    def symmetric(n: Nat, F: Fn[Fin[n], Fin[n], Int], i: Fin[n], j: Fin[n]) -> F[i, j] == F(j)(i):
        """Holds for a symmetric matrix only."""

    at_once, one_at_a_time = (lambda i, j: 10 * i + j), (lambda i: lambda j: 10 * i + j)
    for F in (at_once, one_at_a_time, [lambda j: j, lambda j: 10 + j]):
        assert spellings(n=2, F=F, i=1, j=0)
        assert not symmetric(n=2, F=F, i=1, j=0)
    assert symmetric(n=3, F=lambda i, j: i + j, i=2, j=1)

    @claim
    def refined_rows(
        n: Nat, F: Fn[Fin[n], Fn[Fin[n], Int] & True], i: Fin[n], j: Fin[n]
    ) -> F[i, j] == F(i)(j):
        """A family whose rows are refined has two indices all the same."""

    assert refined_rows(n=2, F=at_once, i=1, j=0)
    assert refined_rows(n=2, F=[[1, 2], [3, 4]], i=1, j=0)


def test_a_counterexample_shows_a_matrix_as_nested_lists() -> None:
    """As a theorem called as a function takes it, and as the JSON ledger can hold it."""

    @claim
    def symmetric(n: Nat, F: Fn[Fin[n], Fin[n], Int]) -> all(
        F[i, j] == F[j, i] for i in Fin[n] for j in Fin[n]
    ):
        """False."""

    report = symmetric.report(n=60)
    assert not report.ok
    matrix = report.counterexample["F"]
    assert isinstance(matrix, list) and all(isinstance(row, list) for row in matrix)
    assert all(isinstance(entry, int) for row in matrix for entry in row)
    assert not symmetric(n=report.counterexample["n"], F=matrix)


def test_a_hypothesis_defines_a_matrix_entry_by_entry() -> None:
    """``all(F[i, j] == ... )`` fills the tester's table, as ``f(i) == ...`` always did.

    Read only as a filter, a random matrix met the definition only at the
    smallest sizes, and a false claim about a matrix so defined read
    ``tested`` on them. ``f[i] == ...``, ``F(i, j) == ...`` and ``F(i)(j) ==
    ...`` define an entry too.
    """

    @claim
    def antisymmetric(
        n: Nat,
        F: Fn[Fin[n], Fin[n], Int],
        defined: all(F[i, j] == i - j for i in Fin[n] for j in Fin[n]),
    ) -> all(F[i, j] == F[j, i] for i in Fin[n] for j in Fin[n]):
        """False: ``i - j`` is antisymmetric."""

    report = antisymmetric.report(n=60)
    assert not report.ok
    assert report.counterexample["n"] >= 2
    assert report.counterexample["F"][0][1] == -1

    @claim
    def symmetric(
        n: Nat,
        F: Fn[Fin[n], Fin[n], Int],
        G: Fn[Fin[n], Fin[n], Int],
        defined: all(F(i, j) == i + j for i in Fin[n] for j in Fin[n]),
        copied: all(G(i)(j) == F[j, i] for i in Fin[n] for j in Fin[n]),
    ) -> all(G[i, j] == F[i, j] for i in Fin[n] for j in Fin[n]):
        """True: ``i + j`` is symmetric, and ``G`` is its transpose."""

    report = symmetric.report(n=60)
    assert report.ok, report.counterexample
    assert report.valid == report.samples == 60

    @claim
    def even(n: Nat, f: Fn[Fin[n], Int], defined: all(f[i] == 2 * i for i in Fin[n])) -> all(
        f[i] % 2 == 1 for i in Fin[n] if i > 0
    ):
        """False: every entry is even."""

    report = even.report(n=60)
    assert not report.ok


def test_the_lean_printer_is_not_here_yet() -> None:
    with pytest.raises(NotImplementedError):
        gauss.lean()


# {{{ axioms, and what a theorem uses


def cited() -> Axiom:
    """An axiom, built inside a function so that pytest does not collect it."""

    @claim(cite="Nicomachus of Gerasa, Introduction to Arithmetic")
    def nicomachus(n: Nat) -> sum(i**3 for i in Fin[n + 1]) == sum(i for i in Fin[n + 1]) ** 2:
        """The sum of the first cubes is the square of the sum of the first numbers."""

    return nicomachus


def test_a_cited_claim_is_a_statement_taken_on_a_source() -> None:
    nicomachus = cited()
    assert isinstance(nicomachus, CitedClaim)
    assert isinstance(nicomachus, Claim)
    assert Axiom is CitedClaim and Theorem is Claim
    assert nicomachus.cite == "Nicomachus of Gerasa, Introduction to Arithmetic"
    assert nicomachus.variables == (("n", Nat),)
    fact = nicomachus.fact()
    assert fact.id == f"claim:{__name__}.cited.<locals>.nicomachus@{nicomachus.line}"
    assert fact.id == nicomachus.fact_id
    assert fact.kind == "cited"
    assert fact.is_cited and fact.is_axiom
    assert fact.status is Status.ASSUMED
    assert fact.decided_by is None
    assert fact.provenance["cite"] == nicomachus.cite
    assert fact.rests_on == ()
    assert repr(nicomachus).startswith("<claim nicomachus: n : Nat |- ")
    # it is still a statement: it can be called and sampled
    assert nicomachus(n=4)
    assert nicomachus.report(n=20).ok
    assert nicomachus in registry.objects


def test_a_cited_claim_needs_a_source_that_says_something() -> None:
    with pytest.raises(TypeError, match="a claim's source is empty"):
        claim(cite="  ")
    with pytest.raises(TypeError, match=r"a claim's source is a string, cite=\"\.\.\.\""):
        claim(cite=("Kress", 1989))
    with pytest.raises(TypeError, match="a claim needs a goal"):

        @claim(cite="a textbook")
        def no_goal(n: Nat):
            """No return annotation."""


def test_a_claim_with_no_goal_is_refused_naming_condition() -> None:
    with pytest.raises(TypeError) as refused:

        @claim
        def stable(nu: Real, ok: (0 <= nu) & (nu <= 1)):
            """A set of assumptions, written as a claim."""

    message = str(refused.value)
    assert "a claim needs a goal" in message
    assert message.endswith("A named set of assumptions with no goal is a @condition")


def test_the_0_5_decorators_are_refused_with_the_line_to_write() -> None:
    from lanky import axiom, theorem
    from lanky.surface import RemovedForm

    def statement(n: Nat) -> n + 0 == n:
        """Addition of zero."""

    with pytest.raises(RemovedForm) as refused:
        theorem(statement)
    assert str(refused.value) == "@theorem is lanky 0.5's word for a claim; write @claim"
    assert refused.value.fix == "@claim"
    with pytest.raises(RemovedForm, match=r"write @claim\(uses=\[\.\.\.\]\)"):
        theorem(uses=[gauss])
    with pytest.raises(RemovedForm) as refused:
        axiom(cite="Kress, ch. 6")
    assert str(refused.value) == (
        "@axiom is lanky 0.5's word for a claim taken on a source; "
        'write @claim(cite="Kress, ch. 6")'
    )
    with pytest.raises(RemovedForm, match=r'write @claim\(cite="\.\.\."\)'):
        axiom(statement)


def test_a_theorem_names_what_it_uses() -> None:
    """``uses=`` takes theorems, axioms, facts and ids; they become ``rests_on``."""
    nicomachus = cited()
    plugin_fact = Fact(id="scan:postcondition", kind="postcondition", statement="...")

    @claim(uses=[nicomachus, gauss, plugin_fact, "kernel:spmv:traced", nicomachus])
    def cubes(n: Nat) -> 4 * sum(i**3 for i in Fin[n + 1]) == (n * (n + 1)) ** 2:
        """The sum of the cubes, in closed form."""

    assert isinstance(cubes, Theorem)
    assert cubes.uses == (
        nicomachus.fact_id,
        gauss.fact_id,
        "scan:postcondition",
        "kernel:spmv:traced",
    )
    assert cubes.fact().rests_on == cubes.uses
    assert cubes.fact().kind == "claim"
    assert cubes in registry.objects

    # one entry need not be wrapped, and none is said with an empty list
    @claim(uses=nicomachus)
    def single(n: Nat) -> n + 0 == n:
        """Uses one fact."""

    @claim(uses=[])
    def none(n: Nat) -> n + 0 == n:
        """Uses nothing."""

    @claim()
    def bare(n: Nat) -> n + 0 == n:
        """Called with no arguments at all."""

    assert single.fact().rests_on == (nicomachus.fact_id,)
    assert none.fact().rests_on == ()
    assert bare.fact().rests_on == ()
    assert gauss.fact().rests_on == ()


def test_uses_refuses_what_does_not_name_one_fact() -> None:
    """Refused where the decorator is written, not when the file is checked."""
    with pytest.raises(TypeError, match="is none of them"):

        @claim(uses=[object()])
        def lemma(n: Nat) -> n + 0 == n:
            """Uses something that is not a fact."""

    with pytest.raises(TypeError, match="or a list of them"):
        claim(uses=3)


def test_uses_none_is_refused_rather_than_read_as_nothing() -> None:
    """``uses=lemma`` with ``lemma`` bound to ``None`` by mistake names no fact.

    Read as "uses nothing", the theorem would be worth its own status with
    nothing to say that what it was meant to rest on went missing.
    """
    with pytest.raises(TypeError, match="uses=None names no fact"):

        @claim(uses=None)
        def lemma(n: Nat) -> n + 0 == n:
            """Meant to rest on something."""

    with pytest.raises(TypeError, match="uses=None names no fact"):
        claim(cite="a textbook", uses=None)
    with pytest.raises(TypeError, match="is none of them"):
        claim(uses=[None])


def test_a_decorator_refuses_what_is_not_the_function_it_decorates() -> None:
    """``@claim(gauss)`` is ``uses=`` without its keyword, ``@claim("...")`` is ``cite=``.

    Read as the function to decorate, the first failed on a theorem having no
    code object and the second on a missing citation, neither saying why.
    """
    with pytest.raises(TypeError, match=r"@claim decorates a typed function.*uses=\[\.\.\.\]"):

        @claim(gauss)
        def lemma(n: Nat) -> n + 0 == n:
            """Meant to use gauss."""

    with pytest.raises(TypeError, match="@claim decorates a typed function"):
        claim([gauss])
    with pytest.raises(TypeError, match=r'@claim decorates a typed function.*cite="\.\.\."'):

        @claim("Kress, Linear Integral Equations")
        def kress(n: Nat) -> n + 0 == n:
            """Meant to be cited."""

    with pytest.raises(TypeError, match="@claim decorates a typed function"):
        claim(cited(), cite="a textbook")


def test_an_axiom_can_rest_on_facts_too() -> None:
    @claim(cite="a textbook", uses=[gauss])
    def restated(n: Nat) -> n + 0 == n:
        """A cited result stated in terms of another."""

    assert restated.fact().rests_on == (gauss.fact_id,)
    assert restated.fact().provenance["cite"] == "a textbook"


# }}}


def test_a_builtin_answered_at_concrete_values_is_refuted() -> None:
    """``round(0.5) == 1`` is Python's ``0 == 1``, and the tester refutes it (#63).

    ``round`` was a free name, so the statement applied a variable nobody
    binds: the tester could not run it, and Mathlib proved it about its own
    ``round``, which rounds half up (#64).
    """

    @claim
    def rounds_half_up() -> round(0.5) == 1:
        """False in Python, where round(0.5) is 0."""

    assert rounds_half_up.term is False
    assert TestOracle().establish(rounds_half_up.fact()).status is Status.REFUTED


def test_math_of_a_variable_names_the_call_and_the_term_to_write() -> None:
    """``math.floor(x)`` in an annotation failed with pymbolic's ``UnknownVariableError: x`` (#112).

    ``math.floor(exp(x))`` failed with pymbolic's ``UnsupportedExpressionError``
    instead, and neither named the call or what to write. Each is refused
    while the annotation is read, naming the call and the term that is the
    floor, and so is ``math.ceil``; the other functions of ``math`` ask for
    a float, and are refused naming the term and the terms to write.
    """

    def floor_below(x: Real) -> math.floor(x) >= x - 1:
        """The floor of x is above x - 1."""

    with pytest.raises(
        TypeError,
        match=r"^math\.floor\(x\) applies Python's math\.floor to a symbolic value, which "
        r"lanky has no term for: math\.floor computes on a number, and x is no number "
        r"until it is evaluated\. Write x // 1, which is the floor of x as a term$",
    ):
        claim(floor_below)

    def floor_of_exp(x: Real) -> math.floor(exp(x)) >= 0:
        """The floor of exp(x) is not negative."""

    with pytest.raises(TypeError, match=r"Write exp\(x\) // 1, which is the floor of exp\(x\)"):
        claim(floor_of_exp)

    def ceil_above(x: Real) -> math.ceil(x + 1) >= x:
        """The ceiling of x + 1 is above x."""

    with pytest.raises(
        TypeError,
        match=r"^math\.ceil\(x \+ 1\) applies .* Write -\(-\(x \+ 1\) // 1\), which is the "
        r"ceiling of x \+ 1 as a term$",
    ):
        claim(ceil_above)

    def root(x: Real) -> math.sqrt(x * x) >= 0:
        """A square root is not negative."""

    with pytest.raises(
        TypeError,
        match=r"^x\*x was made a Python number by the annotation, as math\.sqrt, "
        r"math\.isclose and the other functions of Python's math module make their "
        r"arguments: .* lanky\.exp, lanky\.log and lanky\.sqrt are terms, and so is "
        r"\(x\*x\) // 1, the floor of x\*x$",
    ):
        claim(root)

    def close(x: Real) -> math.isclose(x, 1.0) | (x != 1):
        """Inside a generator too, and in any argument."""

    with pytest.raises(TypeError, match=r"^x was made a Python number by the annotation"):
        claim(close)

    # the term the message names is the claim, read and tested
    @claim
    def floor_term(x: Real) -> x // 1 >= x - 1:
        """The floor of x, as a term."""

    assert TestOracle().establish(floor_term.fact()).status is Status.TESTED

    # a number is Python's as before, and code that is not an annotation's
    # gets pymbolic's error, which loopty's tracer explains in its own terms
    assert math.floor(exp(2)) == 7 and math.ceil(exp(2)) == 8
    with pytest.raises(Exception, match="cannot handle") as raised:
        math.floor(exp(Var("x")))
    assert not isinstance(raised.value, TypeError)


def test_an_annotation_that_is_a_builtin_is_refused() -> None:
    """``x: int`` made ``int`` a hypothesis and ``x`` a free name (#63).

    Lean then bound ``x`` implicitly, as a natural, and proved ``x - 1 >= 0``,
    which is false at ``x = 0`` (#64). The theorem is refused where it is
    written, naming the sort meant, with ``from __future__ import
    annotations`` and without it.
    """

    def as_int(x: int) -> x - 1 >= 0:
        """False at x = 0."""

    with pytest.raises(
        TypeError,
        match=r"as_int at test_theory.py:\d+: the parameter x is annotated with int, "
        r"which is Python's int and not a lanky sort or a proposition; write Int "
        r"from lanky.prelude, or Nat for a natural",
    ):
        claim(as_int)

    def as_float(n: Nat, x: float) -> x * n >= 0:
        """A real number, written as Python's type."""

    with pytest.raises(TypeError, match="the parameter x is annotated with float.*write Real"):
        claim(as_float)

    def a_bool(n: Nat) -> bool:
        """A goal that is a type, and no proposition."""

    with pytest.raises(TypeError, match="the goal is annotated with bool"):
        claim(a_bool)

    # without the future import the annotation is the type itself, refused alike
    namespace: dict = {"x": Var("x")}
    source = "def eager(x: int) -> x >= 0:\n    pass\n"
    exec(compile(source, "<eager>", "exec", dont_inherit=True), namespace)
    with pytest.raises(TypeError, match="the parameter x is annotated with int"):
        claim(namespace["eager"])


def test_a_builtin_named_inside_an_annotation_is_refused() -> None:
    """A builtin named and not called anywhere in an annotation is refused too.

    ``f: Fn[Fin[n], float]`` made ``float``, a free name, the sort of the
    family's values: the tester could draw no value of it, passed the claim
    on the draws where ``n`` is ``0`` and the family empty, and so read
    ``all(f(i) >= 0 for i in Fin[n])`` as tested, which is false for a
    family of floats. Lean could not print the type. The same holds for a
    builtin as a family's index, inside a refinement, as a ``Fin`` bound or
    as a value in a proposition.
    """

    def floats(n: Nat, f: Fn[Fin[n], float]) -> all(f(i) >= 0 for i in Fin[n]):
        """False for a family of floats."""

    with pytest.raises(
        TypeError,
        match=r"the parameter f is annotated with Fn\[Fin\(n\), float\], which names "
        r"Python's float without calling it, .*; write Real from lanky.prelude",
    ):
        claim(floats)

    def nested(n: Nat, f: Fn[Fin[n], Fn[Int, int]]) -> all(f(i)(0) >= 0 for i in Fin[n]):
        """A builtin in a family of families."""

    with pytest.raises(TypeError, match=r"the parameter f is annotated .*Python's int"):
        claim(nested)

    def refined(x: int & (x > 0)) -> x >= 1:
        """A refinement of a builtin, which read as the proposition ``int and x > 0``."""

    with pytest.raises(TypeError, match=r"the parameter x is annotated with int and x > 0"):
        claim(refined)

    def bounded(i: Fin[len]) -> i >= 0:
        """A builtin as a size."""

    with pytest.raises(TypeError, match=r"Python's len without calling it.*bind len as a"):
        claim(bounded)

    def compared(n: Nat) -> n >= int:
        """A builtin as a value."""

    # Python asks the subclass first, BuiltinName, so the comparison is reflected
    with pytest.raises(TypeError, match=r"the goal is annotated with int <= n, which names"):
        claim(compared)

    # without the future import the type is what the family is built of
    namespace: dict = {"Fn": Fn, "Fin": Fin}
    source = "def eager(f: Fn[Fin[3], float]) -> True:\n    pass\n"
    exec(compile(source, "<eager>", "exec", dont_inherit=True), namespace)
    with pytest.raises(TypeError, match=r"parameter f is annotated with .*, which names Python's"):
        claim(namespace["eager"])

    # a builtin called at concrete values leaves nothing behind, and a name
    # bound by the theorem is the theorem's
    @claim
    def concrete(n: Nat, min: Fn[Fin[n], Nat]) -> all(min(i) >= round(0.4) for i in Fin[n]):
        """True: round(0.4) is 0, and min is the family."""

    assert concrete.report().ok


def test_a_term_is_no_key_of_a_dict_or_a_set_in_an_annotation() -> None:
    """#73: a lookup keyed by a term answered from its hash, as if the key were absent.

    A dict or a set finds a key by its hash before it compares anything, and
    a term's hash is its structure's, so ``{0: 1}.get(i, 0)`` was ``0``
    while the annotation was read, and the statement became ``f(i)*0 ==
    0``, which Lean proved with ``omega``, false at ``i = 0``. ``i in {0, 1}``
    was ``False`` the same way, and nothing asked a term for a truth value
    lanky could refuse. A term is unhashable to the annotation's own code
    now, as a list is, and the theorem is refused where it is written.
    """
    refused = r"i was hashed by the annotation, as a dict or a set lookup or display"

    def looked_up(n: Nat, f: Fn[Fin[n], Nat]) -> all(
        f(i) * 0 == {0: 1}.get(i, 0) for i in Fin[n]
    ):
        """False in Python at i = 0, where the lookup gives 1."""

    with pytest.raises(TypeError, match=refused):
        claim(looked_up)

    def member(n: Nat) -> all(i in {0, 1} for i in Fin[n]):
        """False wherever n > 2; read as False everywhere."""

    with pytest.raises(TypeError, match=refused):
        claim(member)

    def displayed(n: Nat) -> all({i: 1}[0] == 1 for i in Fin[n]):
        """A dict display keyed by a term."""

    with pytest.raises(TypeError, match=refused):
        claim(displayed)

    def subscripted(n: Nat) -> all({0: 1}[i] == 1 for i in Fin[n]):
        """This one raised KeyError, and is refused with the reason now."""

    with pytest.raises(TypeError, match=refused):
        claim(subscripted)

    def quantified(n: Nat) -> {all(i >= 0 for i in Fin[n]): 1}.get(True, 0) == 1:
        """A quantifier as a key, whose hash pymbolic generates."""

    with pytest.raises(TypeError, match=r"forall i in Fin\(n\)\. i >= 0 was hashed"):
        claim(quantified)

    # concrete keys, and a term as a value, are no business of the hash
    @claim
    def concrete(n: Nat) -> {0: n, 1: 1}.get(0) == n:
        """A lookup by a concrete key."""

    assert concrete.statement == "n : Nat |- n == n"
    # outside an annotation a term hashes as pymbolic's node does
    x = Var("x")
    assert hash(x) == hash(Var("x"))
    assert {x: 1}[x] == 1


def test_a_builtin_the_annotation_calls_hashes_no_term() -> None:
    """#73: a builtin called by name in an annotation hashed a term in lanky's frame.

    A builtin an annotation names runs in :class:`lanky.terms.BuiltinName`,
    so a hash it asked for was asked in lanky's frame and not refused: ``set(i
    for k in range(1))`` held ``i``, and ``0 not in`` it read ``True``;
    ``dict((i, 1) for k in range(1)).get(0, 0)`` read ``0``; and ``max`` with
    a key that looks ``i`` up read as if ``i`` were never ``0``. Lean proved
    each statement, and each is false at ``i = 0``. A hash a builtin asks for
    is refused as the annotation's own is.
    """

    def set_of(n: Nat, f: Fn[Fin[n], Nat]) -> all(
        (f(i) * 0 == 1) | (0 not in set(i for k in range(1))) for i in Fin[n]
    ):
        """False at i = 0, where the set holds 0."""

    with pytest.raises(TypeError, match=r"Python's set raised .*i was hashed by the annotation"):
        claim(set_of)

    def dict_of(n: Nat, f: Fn[Fin[n], Nat]) -> all(
        f(i) * 0 == dict((i, 1) for k in range(1)).get(0, 0) for i in Fin[n]
    ):
        """False at i = 0, where the lookup gives 1."""

    with pytest.raises(TypeError, match=r"Python's dict raised .*i was hashed by the annotation"):
        claim(dict_of)

    def keyed(n: Nat, f: Fn[Fin[n], Nat]) -> all(
        f(i) * 0 + max([0, 1], key=functools.partial({0: 5}.get, i)) == 1 for i in Fin[n]
    ):
        """False at i = 0, where both keys are 5 and max gives 0."""

    with pytest.raises(TypeError, match=r"Python's max raised .*i was hashed by the annotation"):
        claim(keyed)

    def ordered(n: Nat, f: Fn[Fin[n], Nat]) -> all(
        f(i) * 0 + sorted([1, 0], key=functools.partial({0: 5}.get, i))[0] == 0 for i in Fin[n]
    ):
        """False at i = 0, where both keys are 5 and sorted keeps 1 first."""

    with pytest.raises(TypeError, match=r"Python's sorted raised .*i was hashed by the"):
        claim(ordered)

    # at concrete values a builtin is Python's, a generator and a key included
    @claim
    def concrete(n: Nat) -> len(set(k % 2 for k in range(4))) + max(
        [0, 1, 2], key=functools.partial({0: 5}.get, 0)
    ) + n >= 2:
        """True: two residues, and every key is 5, so max gives the first, 0."""

    assert concrete.statement == "n : Nat |- 2 + n >= 2"


def test_a_term_is_no_text_in_an_annotation() -> None:
    """A term made into text in an annotation answered with its name, whatever its value.

    An f-string, ``str.format`` or a ``%`` format asked a term for its text,
    which is what it is written as: ``f"{i}"`` was ``"i"`` while the
    annotation was read, so ``{"0": 1}.get(f"{i}", 0)`` was ``0`` and
    ``len(f"{i}")`` was ``1``. Lean proved the statements built on them, false
    at ``i = 0`` and at ``i = 10``, and nothing asked a term for a truth value
    lanky could refuse. A term's text is refused to the annotation's own code
    now, as its hash is (#73).
    """
    refused = r"i was made into text by the annotation, as an f-string"

    def formatted(n: Nat, f: Fn[Fin[n], Nat]) -> all(
        f(i) * 0 == {"0": 1}.get(f"{i}", 0) for i in Fin[n]
    ):
        """False at i = 0, where the lookup gives 1."""

    def counted(n: Nat, f: Fn[Fin[n], Nat]) -> all(f(i) * 0 + len(f"{i}") == 1 for i in Fin[n]):
        """False at i = 10, which has two digits."""

    def converted(n: Nat, f: Fn[Fin[n], Nat]) -> all(
        f(i) * 0 == {"0": 1}.get(f"{i!s}", 0) + {"0": 1}.get(f"{i!r}", 0) for i in Fin[n]
    ):
        """False at i = 0."""

    def percent(n: Nat, f: Fn[Fin[n], Nat]) -> all(
        f(i) * 0 == {"0": 1}.get("%s" % i, 0)  # noqa: UP031 - the form under test
        for i in Fin[n]
    ):
        """False at i = 0."""

    def formatted_by_method(n: Nat, f: Fn[Fin[n], Nat]) -> all(
        f(i) * 0 == {"0": 1}.get("{}".format(i), 0)  # noqa: UP032 - the form under test
        for i in Fin[n]
    ):
        """False at i = 0."""

    def keyed(n: Nat, f: Fn[Fin[n], Nat]) -> all(
        f(i) * 0 + max([0, 1], key=functools.partial("{}{}".format, i)) == 1 for i in Fin[n]
    ):
        """A key function a builtin calls, whose text of i sorts after its value's."""

    for stated in (formatted, counted, converted, percent, formatted_by_method):
        with pytest.raises(TypeError, match=refused):
            claim(stated)
    with pytest.raises(TypeError, match=r"Python's max raised .*i was made into text"):
        claim(keyed)

    # concrete values are Python's, and a term prints as before outside one
    @claim
    def concrete(n: Nat) -> len(f"{12}") + len("%s" % 3) + n >= 3:  # noqa: UP031
        """True: two digits and one."""

    assert concrete.statement == "n : Nat |- 3 + n >= 3"
    x = Var("x")
    assert (f"{x}", f"{x!r}", "%s" % x, str(x)) == ("x", "Var('x')", "x", "x")  # noqa: UP031


def test_a_number_term_has_no_truth_value_in_an_annotation() -> None:
    """The truth value of a term that is a number was pymbolic's, the same at every value.

    Python reads a number as true where it is not zero, and pymbolic answered
    for a term from its structure: ``i`` was true and ``i*0`` false. ``1 if i
    else 0`` was ``1``, ``i and True`` was ``True`` and ``(i - i) or 5`` was
    ``i - i``, and Lean proved the statements built on them, each false at ``i
    = 0``. A proposition's truth value was refused there already; a number's
    is refused now in the annotation's own code, an ``if`` clause included.
    """
    from lanky.terms import SymbolicBoolError

    def conditional(n: Nat, f: Fn[Fin[n], Nat]) -> all(
        f(i) * 0 + (1 if i else 0) == 1 for i in Fin[n]
    ):
        """False at i = 0, where the conditional gives 0."""

    def conjoined(n: Nat, f: Fn[Fin[n], Nat]) -> all(
        (f(i) * 0 == 1) | (i and True) for i in Fin[n]
    ):
        """False at i = 0, where i and True is 0."""

    def disjoined(n: Nat, f: Fn[Fin[n], Nat]) -> all(
        f(i) * 0 + ((i - i) or 5) == 0 for i in Fin[n]
    ):
        """False everywhere, where (i - i) or 5 is 5."""

    def negated(n: Nat, f: Fn[Fin[n], Nat]) -> all(
        (f(i) * 0 == 0) & (not (i * 0)) for i in Fin[n]
    ):
        """True as written, since i*0 is 0, and refused all the same, as a number's truth is."""

    def filtered(n: Nat, f: Fn[Fin[n], Nat]) -> all(f(i) >= 1 for i in Fin[n] if i):
        """An if clause that is a number, which no guard was recorded for."""

    for stated, shown in (
        (conditional, "i"),
        (conjoined, "i"),
        (disjoined, "i - i"),
        (negated, "i*0"),
        (filtered, "i"),
    ):
        with pytest.raises(
            SymbolicBoolError,
            match=rf"the truth value of {re.escape(shown)} was asked for by the annotation",
        ):
            claim(stated)

    # concrete values are Python's, and pymbolic answers outside an annotation
    @claim
    def concrete(n: Nat) -> (1 if 3 else 0) + (0 or n) >= n:
        """True: 3 is true, and 0 or n is n."""

    assert concrete.statement == "n : Nat |- 1 + n >= n"
    x = Var("x")
    assert bool(x) and bool(x + 1)


def test_a_thread_reading_an_annotation_unmarks_only_its_own() -> None:
    """#73: the annotation being read is each thread's own.

    The code of the annotations being read was one list for the process, and
    reading one pushed its code and popped the last. A thread that began
    reading before another and finished first popped the other's code, and a
    dict lookup keyed by a term in the other's annotation then answered from
    the hash. Here the first annotation is read in a thread and held until the
    second one, read here, has begun; the first then finishes, and the second
    looks ``n`` up in a dict, which is refused.
    """
    first_in, second_in, first_out = threading.Event(), threading.Event(), threading.Event()

    def hold_first() -> int:
        first_in.set()
        assert second_in.wait(30)
        return 0

    def hold_second() -> int:
        second_in.set()
        assert first_out.wait(30)
        return 0

    namespace: dict = {"hold_first": hold_first, "hold_second": hold_second}
    source = (
        "from __future__ import annotations\n"
        "def first() -> hold_first():\n    pass\n"
        "def second() -> hold_second() + {0: 1}.get(n, 0):\n    pass\n"
    )
    exec(compile(source, "<threads>", "exec"), namespace)

    def read_first() -> None:
        try:
            evaluate_annotations(namespace["first"])
        finally:
            first_out.set()

    thread = threading.Thread(target=read_first)
    thread.start()
    try:
        assert first_in.wait(30)
        with pytest.raises(TypeError, match="n was hashed by the annotation"):
            evaluate_annotations(namespace["second"])
    finally:
        second_in.set()
        thread.join(30)
    assert not thread.is_alive()
