"""What lanky knows: the library facts, their Lean proofs, the screen, and suggestions by shape.

Most of this needs no Lean: the facts are theorems like any other, their
proofs a table of text, the screen a reading of words, and the suggestions a
matcher over terms. The tests that need Lean with Mathlib, that each fact is
proved by its table proof under the current printer, skip unless
``LANKY_LEAN_MATHLIB`` names a project, and fail instead where CI promised
one (``LANKY_LEAN_MATHLIB_TEST_REQUIRED``): that job is what keeps the table
and the printer in step.
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import NoReturn

import pytest

import lanky.known as known
from conftest import claims
from lanky import ConditionNotMet, claim, conj, exp, log, real
from lanky.audit import REFUSED_WORDS, screen
from lanky.check import check_path
from lanky.cli import report_known
from lanky.lean import render_term, statement_of
from lanky.ledger import Status
from lanky.oracles import known as table
from lanky.oracles.lean import LeanOracle, LeanSession
from lanky.prelude import Complex, Fin, Fn, Int, Nat, Real
from lanky.suggest import suggestions
from lanky.terms import Var
from lanky.theory import Claim

ROOT = Path(__file__).resolve().parent.parent
DEMO = ROOT / "examples" / "log_of_the_modulus.py"
ENTRIES = [getattr(known, name) for name in known.__all__]


# {{{ the library


def test_every_fact_is_a_theorem_named_in_all_with_a_proof_in_the_table() -> None:
    assert list(known.__all__) == sorted(known.__all__)
    assert all(isinstance(entry, Claim) for entry in ENTRIES)
    assert set(known.__all__) == set(table.PROOFS)
    # what the module defines and does not name would be a fact with no proof
    defined = {name for name, value in vars(known).items() if isinstance(value, Claim)}
    assert defined == set(known.__all__)


@pytest.mark.parametrize("entry", ENTRIES, ids=known.__all__)
def test_every_fact_cites_its_mathlib_name_and_states_it_in_words(entry: Claim) -> None:
    doc = entry.__doc__ or ""
    assert "(Mathlib: " in doc, doc
    first = doc.strip().splitlines()[0]
    assert first[0].isupper() or first[0] in "nz", first
    # the module is lanky.known wherever the package is installed
    assert entry.fact_id.startswith(f"claim:lanky.known.{entry.__name__}@")


@pytest.mark.parametrize("entry", ENTRIES, ids=known.__all__)
def test_every_fact_prints_for_lean_with_mathlib(entry: Claim) -> None:
    """The printer states each fact, with no branch cut to keep it off: the proof is about it."""
    statement = statement_of(entry.term, entry.__name__, mathlib=True)
    assert statement.declared_name == f"Lanky.{entry.__name__}"
    assert not statement.side_conditions


@pytest.mark.parametrize("entry", ENTRIES, ids=known.__all__)
def test_no_draw_refutes_a_fact(entry: Claim) -> None:
    report = entry.report(n=60, seed=1)
    assert report.ok, report.counterexample


def test_a_running_sum_and_a_rescaled_one_are_library_facts() -> None:
    """The reasons of a sum kept as it runs, and of one kept scaled by any factor."""
    running = statement_of(known.running_sum.term, "running_sum", mathlib=True)
    assert running.goal == "acc T = a + (∑ t ∈ Finset.Ico (0 : ℤ) T, g t)"
    rescaled = statement_of(
        known.rescaled_running_sum.term, "rescaled_running_sum", mathlib=True
    )
    assert rescaled.goal == "kept T = w T * acc T"
    # any scale: no hypothesis that a scale is not zero
    assert not any("≠" in text for _name, text in rescaled.hypotheses)


def test_a_running_sum_between_two_blocks_is_a_library_fact_with_no_bound_of_its_own() -> None:
    """The walk of a row that starts at its first block: the sum is over the blocks
    up to last, from first on, and Lean is given no number of blocks to find."""
    between = statement_of(known.running_sum_between.term, "running_sum_between", mathlib=True)
    assert between.goal == (
        "acc (last + 1) = a + (∑ t ∈ Finset.Ico (0 : ℤ) (last + 1) with first ≤ t, g t)"
    )
    assert [text for _name, text in between.hypotheses][-1] == (
        "∀ t : Int, 0 ≤ t → t < last + 1 → first ≤ t → acc (t + 1) = acc t + g t"
    )
    rescaled = statement_of(
        known.rescaled_running_sum_between.term, "rescaled_running_sum_between", mathlib=True
    )
    assert rescaled.goal == "kept (last + 1) = w (last + 1) * acc (last + 1)"
    # any scale, as rescaled_running_sum: no hypothesis that a scale is not zero
    assert not any("≠" in text for _name, text in rescaled.hypotheses)


def test_a_running_sum_between_two_blocks_holds_where_python_computes_it() -> None:
    """At concrete values, as the tester reads it: from block 2 to block 4."""
    g = {t: float(t * t) for t in range(-2, 8)}
    acc = {2: 1.5}
    for t in range(2, 5):
        acc[t + 1] = acc[t] + g[t]
    assert known.running_sum_between(2, 4, 1.5, acc.__getitem__, g.__getitem__)


def test_a_merge_with_the_rescale_upside_down_is_refuted() -> None:
    """exp(m - m1) where exp(m1 - m) belongs: the tester finds a point it fails at."""

    @claim
    def upside_down(m1: Real, l1: Real, m2: Real, l2: Real, m: Real) -> (
        exp(m - m1) * l1 + exp(m2 - m) * l2 == exp(m1 - m) * l1 + exp(m2 - m) * l2
    ):
        """Wrong on purpose."""

    report = upside_down.report(n=60, seed=1)
    assert not report.ok
    assert report.counterexample is not None


@pytest.mark.parametrize(("n", "width"), [(0, 3), (3, 5), (5, 2), (6, 3), (5, 1)])
def test_blocked_sum_never_reads_padding(n: int, width: int) -> None:
    def value(i: int) -> int:
        assert 0 <= i < n
        return 1 << i

    assert known.blocked_sum(n, width, value)


def test_blocked_sum_requires_positive_width() -> None:
    with pytest.raises(ConditionNotMet, match="width > 0"):
        known.blocked_sum(0, 0, [])


@pytest.mark.parametrize(("n", "width"), [(0, 3), (3, 5), (5, 2), (6, 3), (5, 1)])
def test_blocks_and_a_remainder_read_each_term_once(n: int, width: int) -> None:
    def value(i: int) -> int:
        assert 0 <= i < n
        return 1 << i

    assert known.blocks_and_a_remainder(n, width, value)


def test_packed_triangles_and_rows_hold_where_python_computes_them() -> None:
    """Every size up to 6, every cell and every place, the empty triangle included."""
    for size in range(7):
        cells = [(i, j) for i in range(size) for j in range(size)]
        assert all(known.lower_triangle_in_bounds(i, j, size) for i, j in cells if j <= i)
        assert all(known.upper_triangle_in_bounds(i, j, size) for i, j in cells if i <= j)
        for place in range(size * (size + 1) // 2):
            assert known.lower_triangle_covered_once(size, place)
            assert known.upper_triangle_covered_once(size, place)
    # rows of 2, 0, 3 and 1 cells
    starts = [0, 2, 2, 5, 6]
    assert all(known.rows_in_bounds(starts, 4, b) for b in range(4))
    assert all(known.rows_covered_once(starts, 4, place) for place in range(6))


def test_a_place_outside_the_buffer_and_rows_out_of_order_are_not_the_facts_inputs() -> None:
    with pytest.raises(ConditionNotMet, match="place"):
        known.lower_triangle_covered_once(3, 6)
    with pytest.raises(ConditionNotMet, match="starts"):
        known.rows_covered_once([0, 3, 2, 5], 3, 4)


def test_an_address_that_may_not_fit_in_32_bits_is_refuted() -> None:
    @claim
    def always_fits(
        i: Nat, j: Nat, rows: Nat, columns: Nat, row: i < rows, column: j < columns
    ) -> i * columns + j < 2**4:
        """Wrong on purpose, with a bound that small draws reach."""

    assert not always_fits.report(n=200, seed=1).ok


def test_wrong_packings_are_refuted() -> None:
    """The slips a packed loop is written with: each has a place it breaks at."""

    @claim
    def rows_too_short(
        size: Nat, place: Nat, in_buffer: place < size * (size + 1) // 2
    ) -> sum(
        1 for i in Fin[size] for j in Fin[i + 1] if i * (i - 1) // 2 + j == place
    ) == 1:
        """Wrong on purpose: the starts of a triangle with no diagonal."""

    @claim
    def lower_starts_in_an_upper_triangle(
        size: Nat, place: Nat, in_buffer: place < size * (size + 1) // 2
    ) -> sum(
        1
        for i in Fin[size]
        for j in Fin[size]
        if (i <= j) & (i * (i + 1) // 2 + j == place)
    ) == 1:
        """Wrong on purpose: in bounds, and two cells share a place from size 4 on."""

    @claim
    def overlapping_rows(
        starts: Fn[Nat, Int],
        rows: Nat,
        place: Nat,
        from_zero: starts[0] == 0,
        in_order: all(starts[b] <= starts[b + 1] for b in Fin[rows]),
        in_buffer: place < starts[rows],
    ) -> sum(1 for b in Fin[rows] if (starts[b] <= place) & (place <= starts[b + 1])) == 1:
        """Wrong on purpose: a row that takes the first place of the next one."""

    @claim
    def no_tail(n: Nat, width: Nat, f: Fn[Int, Real], positive: width > 0) -> (
        sum(f[k] for k in Fin[n])
        == sum(sum(f[b * width + j] for j in Fin[width]) for b in Fin[n // width])
    ):
        """Wrong on purpose: the terms left over are dropped."""

    for wrong in (
        rows_too_short, lower_starts_in_an_upper_triangle, overlapping_rows, no_tail,
    ):
        report = wrong.report(n=200, seed=1)
        assert not report.ok, wrong.__name__
        assert report.counterexample is not None


def test_two_passes_accepts_rectangular_and_empty_families() -> None:
    assert known.two_passes(2, 3, [2, -1], [3, 1, 4], [[1, 2, 3], [4, 5, 6]])
    assert known.two_passes(0, 3, [], [3, 1, 4], [])
    assert known.two_passes(2, 0, [2, -1], [], [[], []])


def test_domain_specific_gpu_and_attention_lemmas_are_evicted_from_core_known() -> None:
    """Core lanky.known keeps general mathematics; domain libraries plug in via LemmaLibrary."""
    evicted = {
        "expand_reduction",
        "strided_partition_sum",
        "merged_state",
        "merge_is_associative",
        "merge_is_commutative",
        "merge_with_nothing",
        "merged_parts",
    }
    assert evicted.isdisjoint(set(known.__all__))
    assert evicted.isdisjoint(set(table.PROOFS))
    general = {
        "running_sum",
        "blocked_sum",
        "fiber_exchange",
        "running_sum_between",
        "rescaled_running_sum_between",
        "one_more_block",
        "rows_covered_once",
        "lower_triangle_covered_once",
        "blocks_and_a_remainder",
    }
    assert general <= set(known.__all__)


def test_plugin_lemma_library_hook_proves_domain_lemmas_and_screens_proofs(
    asked, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Downstream packages register pre-proved lemma libraries without modifying core lanky."""
    from lanky.ledger import Fact
    from lanky.oracles.known import TableLemmaLibrary
    from lanky.plugins import registry

    oracle, sent = asked

    @claim
    def strided_partition_sum(
        B: Nat, W: Nat, f: Fn[Int, Real], positive: W > 0
    ) -> sum(f[j] for j in Fin[B]) == sum(
        sum(f[tid + k * W] for k in Fin[(B + W - 1) // W] if tid + k * W < B)
        for tid in Fin[W]
    ):
        """Domain-specific GPU strided partition lemma shipped by an external plugin."""

    plugin_fact = Fact(
        id="claim:demo_gpu.known.strided_partition_sum@1",
        kind="claim",
        statement=strided_partition_sum.fact().statement,
        term=strided_partition_sum.term,
        status=Status.ASSUMED,
        where="demo_gpu/known.py:1",
        owner="strided_partition_sum",
    )
    plugin_proof = "exact rfl"
    plugin_lib = TableLemmaLibrary(
        "demo_gpu.known",
        {"strided_partition_sum": plugin_proof},
        name="demo_gpu.known",
    )
    monkeypatch.setattr(registry, "lemma_libraries", [*registry.lemma_libraries, plugin_lib])

    assert table.proof_of(plugin_fact) == plugin_proof
    proved = oracle.establish(plugin_fact)
    assert proved.status is Status.PROVED
    assert proved.provenance["tactic"] == plugin_proof
    assert len(sent) == 1

    # Screening applies identically to plugin lemma libraries
    bad_lib = TableLemmaLibrary(
        "demo_gpu.bad",
        {"strided_partition_sum": "native_decide"},
        name="demo_gpu.bad",
    )
    bad_fact = Fact(
        id="claim:demo_gpu.bad.strided_partition_sum@1",
        kind="claim",
        statement=plugin_fact.statement,
        term=plugin_fact.term,
        status=Status.ASSUMED,
        where="demo_gpu/bad.py:1",
        owner="strided_partition_sum",
    )
    monkeypatch.setattr(registry, "lemma_libraries", [*registry.lemma_libraries, bad_lib])
    sent.clear()
    declined = oracle.establish(bad_fact)
    assert declined.status is Status.ASSUMED
    assert "demo_gpu.bad" in declined.provenance["lean_declined"]
    assert "native_decide" in declined.provenance["lean_declined"]
    assert not sent


def test_plugin_tactic_strategy_hook_extends_ladder_and_screens_scripts(
    asked, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Downstream packages can register domain-specific tactic strategies via Registry."""
    from lanky.oracles.lean import tactic_ladder
    from lanky.plugins import registry

    oracle, sent = asked

    class CustomStrategy:
        name = "demo-custom-strategy"

        def scripts(self, statement, /, *, refuting: bool = False):
            if not refuting and statement.name == "demo_goal":
                return ("-- custom domain tactic\nomega",)
            return ()

    @claim
    def demo_goal(n: Nat) -> n + 0 == n:
        """Simple claim exercising a registered tactic strategy."""

    monkeypatch.setattr(
        registry, "tactic_strategies", [*registry.tactic_strategies, CustomStrategy()]
    )
    stmt = statement_of(demo_goal.term, "demo_goal", mathlib=True)
    ladder = tactic_ladder(stmt)
    assert "-- custom domain tactic\nomega" in ladder

    # Unsafe scripts from a plugin strategy are refused before Lean runs
    class UnsafeStrategy:
        name = "demo-unsafe-strategy"

        def scripts(self, statement, /, *, refuting: bool = False):
            return ("native_decide",)

    monkeypatch.setattr(
        registry, "tactic_strategies", [*registry.tactic_strategies, UnsafeStrategy()]
    )
    declined = oracle.establish(demo_goal.fact())
    assert declined.status is Status.ASSUMED
    assert "demo-unsafe-strategy" in declined.provenance["lean_declined"]
    assert "native_decide" in declined.provenance["lean_declined"]
    assert not sent


def test_importing_the_library_pins_nothing_and_starts_no_lean() -> None:
    """``from lanky.known import ...`` builds theorems and nothing more."""
    program = (
        "import sys, lanky\n"
        "from lanky.oracles.lean import _lean_oracles\n"
        "before = set(sys.modules)\n"
        "import lanky.known\n"
        "new = sorted(set(sys.modules) - before)\n"
        "assert 'lanky.known' in new, new\n"
        "kept = ('lanky.oracles', 'lanky.suggest', 'lean_interact', 'sympy')\n"
        "assert not [name for name in new if name.startswith(kept)], new\n"
        "assert all(not oracle.tactics for oracle in _lean_oracles())\n"
        "assert 'lean_interact' not in sys.modules\n"
        "print('ok')\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", program], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "ok"


def test_the_table_does_not_import_the_library() -> None:
    """The oracle reads the table, and the table reads no theorem of the library."""
    program = (
        "import sys, lanky.oracles.known\nassert 'lanky.known' not in sys.modules\nprint('ok')\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", program], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr


@claim
def log_of_a_power(x: Real, n: Nat) -> log(x**n) == n * log(x):
    """A user's own theorem, named like a fact of the library."""


# kept under a private name, so that the pytest plugin does not collect it
_users_own = log_of_a_power
del log_of_a_power


def test_a_theorem_named_like_a_fact_is_not_one() -> None:
    assert _users_own.__name__ == "log_of_a_power"
    assert table.entry_name(known.log_of_a_power.fact()) == "log_of_a_power"
    assert table.entry_name(_users_own.fact()) is None
    assert table.proof_of(_users_own.fact()) is None
    assert table.proof_of(known.log_of_a_power.fact()) == table.PROOFS["log_of_a_power"]


@pytest.mark.parametrize("name", sorted(table.PROOFS))
def test_every_proof_of_the_table_passes_the_screen(name: str) -> None:
    assert screen(table.PROOFS[name], library=True) is None


def test_a_table_proof_the_screen_refuses_is_not_sent(monkeypatch) -> None:
    monkeypatch.setitem(table.PROOFS, "modulus_squared", "native_decide")
    with pytest.raises(ValueError, match="modulus_squared is refused: it has native_decide"):
        table.proof_of(known.modulus_squared.fact())


# }}}


# {{{ the screen


@pytest.mark.parametrize(
    ("text", "said"),
    [
        ("simp\n  #exit", "has #exit, a Lean command"),
        ("#print axioms Lanky.t", "has #print, a Lean command"),
        ("set_option debug.skipKernelTC true in\nsimp", "has set_option"),
        ("native_decide", "has native_decide, which trusts the compiler"),
        ("exact absurd (axiom_x) h\naxiom x : False", "has axiom"),
        ("open Real in simp", "has open"),
        ("simp\nend", "has end"),
        ("theorem t : True := trivial", "has theorem"),
        ("run_tac pure ()", "has run_tac"),
        ("elab \"x\" : tactic => pure ()", "has elab"),
        ("attribute [simp] foo", "has attribute"),
        ("instance : Inhabited Nat := ⟨0⟩", "has instance"),
        ("import Mathlib", "has import"),
        ("macro \"x\" : tactic => `(tactic| rfl)", "has macro"),
    ],
)
def test_the_screen_refuses_what_a_proof_does_not_need(text: str, said: str) -> None:
    for library in (False, True):
        reason = screen(text, library=library)
        assert reason is not None and said in reason, (library, reason)


def test_the_screen_reads_words_not_parts_of_names() -> None:
    assert screen("rw [Finset.sum_def, Foo.end, Real.open_ball]\nsimp [Nat.instance_x]") is None
    assert screen("exact sum_insert_def") is None
    assert screen("exact h --#eval 1") is None  # a comment is not read by Lean


def test_a_library_proof_may_give_a_step_more_time_and_may_not_leave_a_hole() -> None:
    timed = "set_option maxHeartbeats 400000 in\nnlinarith [sq_nonneg x]"
    assert screen(timed, library=True) is None
    assert "has set_option" in screen(timed)
    assert "leaves a hole (sorry)" in screen("sorry", library=True)
    assert "leaves a hole (admit)" in screen("admit", library=True)
    assert screen("sorry") is None  # Lean's answer reports a hole as a failure already
    assert "block comment" in screen("simp /- and the rest", library=True)
    assert "a proof is Lean text" in screen(None)  # type: ignore[arg-type]


def test_the_refused_words_are_the_designs() -> None:
    assert REFUSED_WORDS >= {
        "set_option",
        "run_tac",
        "elab",
        "elab_rules",
        "macro",
        "macro_rules",
        "syntax",
        "notation",
        "axiom",
        "unsafe",
        "native_decide",
        "namespace",
        "section",
        "end",
        "open",
        "theorem",
        "lemma",
        "def",
        "abbrev",
        "instance",
        "attribute",
        "import",
        "initialize",
    }


# }}}


# {{{ the oracle reads the table


class _Session:
    """A Mathlib session that answers yes to every attempt, and keeps what it was asked."""

    mathlib = "/a/mathlib/project"
    mathlib_revision = "a revision"
    version = "v4.29.1"
    error = None
    timeout = 60.0

    def ready(self) -> bool:
        return True


@pytest.fixture
def asked(monkeypatch) -> Iterator[tuple[LeanOracle, list[str]]]:
    """An oracle whose Lean says yes to everything, with the sources it was sent."""
    monkeypatch.setenv("LANKY_LEAN_PROOF_CACHE", "off")
    oracle = LeanOracle(session=_Session())  # type: ignore[arg-type]
    sent: list[str] = []

    def ask(session, source, until=None):
        sent.append(source)
        return True, "", False, True

    monkeypatch.setattr(oracle, "availability", lambda: (True, ""))
    monkeypatch.setattr(oracle, "_ask", ask)
    monkeypatch.setattr(oracle, "_cache_version", lambda: None)
    yield oracle, sent


def test_a_fact_of_the_library_is_proved_by_its_table_proof_alone(asked) -> None:
    oracle, sent = asked
    proved = oracle.establish(known.one_more_term.fact())
    assert proved.status is Status.PROVED
    assert proved.provenance["tactic"] == table.PROOFS["one_more_term"]
    assert len(sent) == 1
    assert sent[0].startswith("set_option autoImplicit false in\ntheorem Lanky.one_more_term")
    assert "  rw [last, Finset.sum_insert (by simp)]" in sent[0]


def test_a_theorem_named_like_a_fact_gets_the_ladder(asked) -> None:
    oracle, sent = asked
    proved = oracle.establish(_users_own.fact())
    assert proved.status is Status.PROVED
    assert table.PROOFS["log_of_a_power"] not in sent[0]


def test_a_refused_table_proof_declines_the_fact(asked, monkeypatch) -> None:
    oracle, sent = asked
    monkeypatch.setitem(table.PROOFS, "exp_of_a_sum", "simp\n#exit")
    declined = oracle.establish(known.exp_of_a_sum.fact())
    assert declined.status is Status.ASSUMED
    assert "exp_of_a_sum is refused: it has #exit, a Lean command" in declined.provenance[
        "lean_declined"
    ]
    assert not sent


def test_a_pinned_tactic_still_comes_first(asked) -> None:
    oracle, sent = asked
    fact = known.abs_of_positive.fact()
    oracle.tactics[fact.id] = "exact abs_of_pos (by assumption)"
    oracle.establish(fact)
    assert sent and "exact abs_of_pos (by assumption)" in sent[0]


# }}}


# {{{ suggestions by shape


@claim
def log_of_the_modulus(alpha: Complex, nonzero: alpha != 0) -> (
    log(abs(alpha)) == log(real(alpha * conj(alpha))) / 2
):
    """The design's example 1.3, with no proof: Lean's search alone does not prove it."""


def test_the_modulus_squared_fits_the_log_of_the_modulus() -> None:
    (only,) = suggestions(log_of_the_modulus.term)
    assert only.name == "modulus_squared"
    assert only.text == (
        "modulus_squared rewrites real(z*conj(z)); here real(alpha*conj(alpha)), at z = alpha"
    )


def test_a_fact_fits_only_terms_of_its_types() -> None:
    """``modulus_squared``'s ``z`` is complex, so the real ``x * conj(x)`` is not its shape."""

    @claim
    def real_square(x: Real) -> real(x * conj(x)) == x**2:
        """x times itself."""

    assert [s.name for s in suggestions(real_square.term)] == []


def test_a_family_fits_what_the_claim_sums() -> None:
    @claim
    def powers(r: Real, n: Nat) -> sum(r**k for k in Fin[n + 1]) >= 0:
        """Not a theorem; only its shape matters here."""

    texts = [s.text for s in suggestions(powers.term)]
    assert (
        "one_more_term rewrites sum(f[k] for k in Fin(n + 1)); "
        "here sum(r**k for k in Fin(n + 1)), at f = k -> r**k"
    ) in texts
    # a sum of anything fits fiber_exchange's right side, which is not said
    assert not any(text.startswith("fiber_exchange") for text in texts)
    assert not any(text.startswith("strided_partition_sum") for text in texts)


def test_a_series_from_order_one_fits_the_shifted_sum() -> None:
    @claim
    def series(z: Real, p: Nat) -> sum(z**k / k for k in Fin[p + 1] if k >= 1) >= 0:
        """Only its shape matters here."""

    (first, *_) = suggestions(series.term)
    assert first.text == (
        "shifted_sum rewrites sum(f[k] for k in Fin(n) if k >= m); "
        "here sum(z**k / k for k in Fin(p + 1) if k >= 1), at m = 1, n = p + 1, f = k -> z**k / k"
    )


def test_a_factor_fits_what_the_others_leave() -> None:
    @claim
    def scaled(x: Real, a: Fn[Nat, Real], n: Nat) -> (
        2 * x * sum(a[k] for k in Fin[n]) == sum(2 * x * a[k] for k in Fin[n])
    ):
        """distribute, at c = 2 * x."""

    texts = [s.text for s in suggestions(scaled.term)]
    assert texts[0] == (
        "distribute rewrites c*sum(f[k] for k in Fin(n)); "
        "here 2*x*sum(a[k] for k in Fin(n)), at c = 2*x, f = a"
    )


def test_an_inequality_bounds_the_side_it_fits() -> None:
    @claim
    def bounded(z: Complex, w: Complex) -> abs(z + 2 * w) <= 3 * abs(w) + abs(z):
        """Only its shape matters here."""

    texts = [s.text for s in suggestions(bounded.term)]
    assert texts == [
        "complex_triangle_inequality bounds abs(z + w) from above; "
        "here abs(z + 2*w), at w = 2*w"
    ]


def test_a_sum_over_a_triangle_and_a_regrouped_sum_fit_their_exchanges() -> None:
    @claim
    def triangle(q: Nat, D: Fn[Fin[q], Fin[q], Real]) -> (
        sum(D[a, b] for a in Fin[q] for b in Fin[q - a]) >= 0
    ):
        """Only its shape matters here."""

    @claim
    def regrouped(
        nc: Nat, nv: Nat, cell: Fn[Fin[nc], Fin[nv]], h: Fn[Fin[nc], Real]
    ) -> sum(sum(h[p] for p in Fin[nc] if cell[p] == i) for i in Fin[nv]) >= 0:
        """Only its shape matters here."""

    assert suggestions(triangle.term)[0].text == (
        "triangle_exchange rewrites sum(f[a, b] for a in Fin(q), b in Fin(q - a)); "
        "here sum(D[a, b] for a in Fin(q), b in Fin(q - a)), at f = D"
    )
    assert suggestions(regrouped.term)[0].text.startswith(
        "fiber_exchange rewrites sum(sum(y[i] for i in Fin(n) if c[i] == j) for j in Fin(m)); "
        "here sum(sum(h[p] for p in Fin(nc) if cell[p] == i) for i in Fin(nv)), "
        "at n = nc, m = nv, c = cell, y = h"
    )


def test_a_step_with_its_types_given_gets_suggestions_too() -> None:
    """What a written proof's step report asks: a step is a comparison, its scope apart."""
    alpha = Var("alpha")
    step = log(abs(alpha) ** 2) / 2 == log(abs(alpha))
    texts = [s.text for s in suggestions(step, {"alpha": Complex})]
    # the two facts the demonstration's chain cites, each where it applies
    assert texts == [
        "log_of_a_power rewrites log(x**n); here log(abs(alpha)**2), at x = abs(alpha), n = 2",
        "modulus_squared, right to left, rewrites abs(z)**2; here abs(alpha)**2, at z = alpha",
    ]
    others = suggestions(step, {"alpha": Complex}, exclude=["log_of_a_power"])
    assert [s.name for s in others] == ["modulus_squared"]


def test_lanky_check_names_the_facts_that_fit_a_claim_lean_did_not_prove(capsys) -> None:
    fact = log_of_the_modulus.fact().with_status(
        Status.TESTED, "property-test", lean_tried=31, lean_reason="linarith failed"
    )
    untried = fact.with_status(Status.TESTED, "property-test", lean_tried=0)
    report_known([untried])  # type: ignore[arg-type]
    assert capsys.readouterr().out == ""
    report_known([fact])  # type: ignore[arg-type]
    printed = capsys.readouterr().out.splitlines()
    assert printed[1].startswith("NOT PROVED log_of_the_modulus at test_known.py:")
    assert printed[2:] == [
        "  Lean found no proof alone. What lanky knows of its shape:",
        "    modulus_squared rewrites real(z*conj(z)); here real(alpha*conj(alpha)), at z = alpha",
        "  A proof cites them by name: from lanky.known import modulus_squared",
    ]


def test_a_fact_of_the_library_is_not_suggested_for_itself(capsys) -> None:
    fact = known.modulus_squared.fact().with_status(
        Status.TESTED, "property-test", lean_tried=1, lean_reason="the proof failed"
    )
    report_known([fact])  # type: ignore[arg-type]
    assert "modulus_squared rewrites" not in capsys.readouterr().out


# }}}


# {{{ the demonstration


def test_the_demonstration_runs_as_a_program() -> None:
    done = subprocess.run(
        [sys.executable, str(DEMO)], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr
    lines = done.stdout.splitlines()
    assert lines[0].split() == ["alpha", "log|alpha|", "log(alpha", "*", "conj(alpha))", "/", "2"]
    assert lines[1].startswith("(3+4j)")


def test_without_lean_the_demonstration_reads_tested(monkeypatch) -> None:
    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    (claim,) = [fact for fact in claims(check_path(DEMO)) if fact.owner == "log_of_the_modulus"]
    assert claim.status is Status.TESTED


# }}}


# {{{ with Lean and Mathlib


def _without_mathlib(reason: str) -> NoReturn:
    """Skip a test that needs Mathlib, or fail it where Mathlib was promised."""
    if os.environ.get("LANKY_LEAN_MATHLIB_TEST_REQUIRED"):
        pytest.fail(f"LANKY_LEAN_MATHLIB_TEST_REQUIRED is set, but {reason}", pytrace=False)
    pytest.skip(reason)


@pytest.fixture(scope="module")
def mathlib_oracle(mathlib_project: str | None) -> Iterator[LeanOracle]:
    """One Mathlib session for the module, or a skip that says why not."""
    pytest.importorskip("lean_interact", reason="the Lean oracle needs lean-interact")
    if mathlib_project is None:
        _without_mathlib("LANKY_LEAN_MATHLIB names no Lake project with Mathlib")
    if os.environ.get("LANKY_LEAN_DISABLE"):
        _without_mathlib("the Lean oracle is disabled by LANKY_LEAN_DISABLE")
    timeout = float(os.environ.get("LANKY_LEAN_TEST_TIMEOUT", "120"))
    oracle = LeanOracle(session=LeanSession(timeout, mathlib=mathlib_project))
    available, reason = oracle.availability()
    if not available:
        _without_mathlib(f"no Lean oracle here: {reason}")
    if not oracle.session.start():
        _without_mathlib(f"the Mathlib session did not open: {oracle.session.error}")
    yield oracle
    oracle.session.close()


@pytest.mark.parametrize("entry", ENTRIES, ids=known.__all__)
def test_with_mathlib_every_fact_is_proved_by_its_table_proof(
    mathlib_oracle: LeanOracle, entry: Claim, monkeypatch
) -> None:
    """The CI job's point: the table's proofs hold under the printer as it is."""
    monkeypatch.setenv("LANKY_LEAN_PROOF_CACHE", "off")
    proved = mathlib_oracle.establish(entry.fact())
    assert proved.status is Status.PROVED, proved.provenance.get("lean_reason")
    assert proved.decided_by == "lean"
    assert proved.provenance["tactic"] == table.PROOFS[entry.__name__]


def test_with_mathlib_lean_alone_proves_that_an_address_fits_in_32_bits(
    mathlib_oracle: LeanOracle,
) -> None:
    """The claim of ``docs/known.md`` that needs no fact, as the page writes it."""
    page = (ROOT / "docs" / "known.md").read_text(encoding="utf-8")
    start = page.index("@claim\ndef address_fits_in_int32")
    code = "from __future__ import annotations\n" + page[start : page.index("```", start)]
    namespace = {"claim": claim, "Nat": Nat, "__name__": "page"}
    exec(compile(code, "page.py", "exec"), namespace)  # noqa: S102 - our own page
    fact = namespace["address_fits_in_int32"].fact()  # type: ignore[attr-defined]
    proved = mathlib_oracle.establish(fact)
    assert proved.status is Status.PROVED, proved.provenance.get("lean_reason")


def test_with_mathlib_the_two_facts_as_cited_prove_the_log_of_the_modulus(
    mathlib_oracle: LeanOracle,
) -> None:
    """The demonstration's proof as a written proof compiles it: the facts restated, a calc.

    The seam with the proof compiler: each fact is restated byte for byte
    from the proposition lanky prints for it, which its own command proved,
    and the chain's two links are closed as a link is, by the restated fact
    at the point lanky matched (``x := ‖alpha‖, n := 2`` and ``z := alpha``),
    with the literal exponent rewritten to ``2`` by ``rfl``.
    """
    claim = statement_of(log_of_the_modulus.term, "log_of_the_modulus", mathlib=True)
    cited = {
        entry.__name__: statement_of(entry.term, entry.__name__, mathlib=True).proposition
        for entry in (known.log_of_a_power, known.modulus_squared)
    }
    middle = render_term(log(abs(Var("alpha")) ** 2) / 2, claim.types, mathlib=True)
    left = render_term(log(abs(Var("alpha"))), claim.types, mathlib=True)
    right = render_term(
        log(real(Var("alpha") * conj(Var("alpha")))) / 2, claim.types, mathlib=True
    )
    restated = " ".join(f"({name} : {text})" for name, text in cited.items())
    source = (
        "set_option autoImplicit false in\n"
        f"theorem Lanky.log_of_the_modulus (alpha : ℂ) {restated} (nonzero : alpha ≠ 0) :\n"
        f"    {claim.goal} := by\n"
        f"  calc {left}\n"
        f"      = {middle} := by\n"
        "        have step := log_of_a_power ‖alpha‖ 2 (by norm_num)\n"
        "        rw [show Int.toNat 2 = 2 from rfl] at step\n"
        "        push_cast at step\n"
        "        linear_combination (-1 / 2 : ℝ) * step\n"
        f"    _ = {right} := by\n"
        "        rw [modulus_squared alpha]\n"
        "#print axioms Lanky.log_of_the_modulus\n"
    )
    closed, detail = mathlib_oracle.session.run(source)
    assert closed, f"{detail}\n{source}"


def test_with_mathlib_the_demonstration_is_proved_by_its_proof_citing_two_known_facts(
    mathlib_project: str | None, monkeypatch
) -> None:
    """Lean's search alone fails on the claim; the demonstration's proof proves it.

    The proof is a chain that cites two facts of :mod:`lanky.known`, which
    are established into the demonstration's ledger, as rows marked with
    their module, and the claim rests on them.
    """
    pytest.importorskip("lean_interact", reason="the Lean oracle needs lean-interact")
    if mathlib_project is None:
        _without_mathlib("LANKY_LEAN_MATHLIB names no Lake project with Mathlib")
    if os.environ.get("LANKY_LEAN_DISABLE"):
        _without_mathlib("the Lean oracle is disabled by LANKY_LEAN_DISABLE")
    monkeypatch.setenv("LANKY_LEAN_MATHLIB", mathlib_project)
    ledger = check_path(DEMO)
    (claim,) = [fact for fact in claims(ledger) if fact.owner == "log_of_the_modulus"]
    assert claim.status is Status.PROVED, claim.provenance
    proof = claim.provenance["proof"]
    assert proof["closed"] is True, proof
    assert claim.provenance["lean_tried"] > 0  # the ladder was asked first, and failed
    assert "using log_of_a_power and modulus_squared from lanky.known" in proof["summary"]
    known_rows = [fact for fact in claims(ledger) if fact.where == "lanky.known"]
    assert {fact.owner for fact in known_rows} == {"log_of_a_power", "modulus_squared"}
    assert all(fact.status is Status.PROVED for fact in known_rows)
    assert set(claim.rests_on) >= {fact.id for fact in known_rows}
    assert claim.provenance["lean_as_cited"].startswith("∀ alpha : ℂ, alpha ≠ 0 →")


# }}}
