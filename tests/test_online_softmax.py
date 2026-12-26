"""The online softmax of FlashAttention: any offset, one step, the loop, merging, sinks.

``examples/online_softmax.py`` states why FlashAttention's streaming loop is
exact over the reals. What that takes, each a test here: the property tester
draws a state a step defines whole (``l_new == exp(m - m_new) * l + ...``)
rather than waiting for a random draw to meet it, so the step is tested and a
wrong step is refuted with its numbers; the ladder knows the laws of the
exponential, so moving an offset and merging two states need no body; and a
sum to ``n + B`` is the sum to ``n`` plus a block (``one_more_block``).

The Python half needs no Lean. The example is checked by Lean with Mathlib
where ``LANKY_LEAN_MATHLIB`` names a project, and skips where it does not.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import claims
from lanky import claim, exp
from lanky.check import check_path
from lanky.ledger import Status
from lanky.oracles.lean import MATHLIB_TACTICS, exponential_laws, sum_scripts, tactic_ladder
from lanky.prelude import Fin, Fn, Nat, Real

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = ROOT / "examples" / "online_softmax.py"

#: Every claim of the example, in the order the file states them.
CLAIMS = (
    "offset_comes_out",
    "offset_comes_out_of_l",
    "any_offset",
    "move_the_offset",
    "move_the_offset_of_l",
    "move_the_offset_after",
    "move_the_offset_of_l_after",
    "offset_comes_out_after",
    "offset_comes_out_of_l_after",
    "any_offset_after",
    "online_step",
    "every_key_seen",
    "online_softmax",
    "merge",
    "merge_is_associative",
    "merge_is_commutative",
    "merge_with_nothing",
    "sink_any_offset",
    "sink_any_offset_after",
    "sink_step",
    "every_key_seen_with_sink",
    "sink_softmax",
    "sink_merge",
)

#: The wrong step: the old output rescaled by exp(m_new - m), the factor upside down.
RIGHT_STEP = (
    "rescale_O: O_new == exp(m - m_new) * O + outputs_after(s, v, a + n, B, m_new),\n"
    ") -> state_of_keys_after("
)
WRONG_STEP = RIGHT_STEP.replace("exp(m - m_new) * O", "exp(m_new - m) * O")


def test_the_loop_in_floating_point_agrees_for_three_offsets() -> None:
    """The running maximum, a stale maximum and a fixed shift all give attention, and so do
    a split in two merged, and the same with a sink in one of the parts, and a window that
    starts inside a block, whose first and last blocks are partial."""
    run = subprocess.run(
        [sys.executable, str(EXAMPLE)], capture_output=True, text=True, cwd=ROOT, timeout=600
    )
    assert run.returncode == 0, run.stdout + run.stderr
    found = re.findall(r"differs by (\S+)", run.stdout)
    assert len(found) == 7, run.stdout
    assert all(float(gap) < 1e-12 for gap in found), run.stdout


def test_without_lean_every_claim_is_tested_at_draws_it_satisfies(monkeypatch) -> None:
    """Each claim is a property test with real evidence: none refuted, none vacuous.

    A step defines the next state whole (``l_new == exp(m - m_new) * l + ...``)
    and the loop defines its states over ``Fin[T + 1]``, so the tester draws
    states that satisfy them instead of waiting for a random draw to.
    """
    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    monkeypatch.setenv("LANKY_EGRAPH_DISABLE", "1")
    ledger = check_path(EXAMPLE)
    facts = {fact.owner: fact for fact in claims(ledger)}
    assert set(CLAIMS) <= set(facts)
    for name in CLAIMS:
        fact = facts[name]
        assert fact.status is Status.TESTED, (name, fact.status)
        assert fact.provenance["valid"] > 0, (name, fact.provenance)
    conditions = {fact.owner: fact for fact in ledger if fact.kind == "condition"}
    for name in ("online_loop", "online_loop_with_sink"):
        assert conditions[name].status is Status.TESTED, (name, conditions[name].provenance)
        assert conditions[name].provenance["valid"] > 0, conditions[name].provenance


def test_a_wrong_step_is_refuted_with_its_numbers(tmp_path, capsys, monkeypatch) -> None:
    """Rescale O by exp(m_new - m), the factor upside down, and the step is refuted."""
    from lanky import cli

    source = EXAMPLE.read_text(encoding="utf-8")
    assert RIGHT_STEP in source
    path = tmp_path / "wrong_step.py"
    path.write_text(source.replace(RIGHT_STEP, WRONG_STEP), encoding="utf-8")
    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    code = cli.main(["check", "--table", str(path)])
    out = capsys.readouterr().out
    assert code == 1, out
    block = out[out.index("REFUTED online_step") :]
    assert "counterexample:" in block, block
    for name in ("'m'", "'m_new'", "'O'", "'O_new'"):
        assert name in block.splitlines()[1], block
    facts = {fact.owner: fact for fact in claims(check_path(path))}
    assert facts["online_step"].status is Status.REFUTED
    # the rest of the file still stands
    assert facts["move_the_offset"].status is not Status.REFUTED


# {{{ the laws of the exponential, in the ladder


def test_the_ladder_ends_with_the_laws_of_the_exponential() -> None:
    laws = exponential_laws(split=True)
    assert MATHLIB_TACTICS[-1] == laws
    assert laws.startswith("(simp only [neg_one_mul, Real.exp_add, Real.exp_sub, Real.exp_neg, ")
    assert "field_simp" in laws and laws.endswith("ring1)))")
    # it cannot show False, so a question of vacuity does not ask it
    from lanky.oracles.lean import _mathlib_tactics

    assert laws not in _mathlib_tactics((), refuting=True)


def test_the_summands_of_a_moved_offset_are_compared_by_the_laws() -> None:
    """Distributed, ``exp(a - b) * exp(s[j] - a) * v[j]`` against ``exp(s[j] - b) * v[j]``."""
    from lanky.lean import statement_of

    @claim
    def moved(n: Nat, s: Fn[Nat, Real], v: Fn[Nat, Real], a: Real, b: Real) -> (
        exp(a - b) * sum(exp(s[j] - a) * v[j] for j in Fin[n])
        == sum(exp(s[j] - b) * v[j] for j in Fin[n])
    ):
        """Moving the offset."""

    statement = statement_of(moved.term, "moved", mathlib=True)
    (script,) = sum_scripts(statement)
    assert "Finset.mul_sum" in script
    assert exponential_laws() in script.splitlines()[-1]
    assert script in tactic_ladder(statement)


def test_a_key_after_the_keys_a_loop_has_seen_is_a_point_of_nat() -> None:
    """``s[first + seen[t] + j]``: ``seen`` is a family of naturals, so the key is at least zero
    and Lean can state a loop whose blocks hold any number of keys."""
    from lanky.lean import statement_of

    @claim
    def later(
        T: Nat, first: Nat, s: Fn[Nat, Real], seen: Fn[Fin[T + 1], Nat], t: Fin[T]
    ) -> sum(exp(s[first + seen[t] + j]) for j in Fin[3]) >= 0:
        """Three keys after the ones the loop has seen."""

    statement = statement_of(later.term, "later", mathlib=True)
    assert "seen" in statement.goal and "first" in statement.goal


# }}}


# {{{ with Lean and Mathlib


def _with_mathlib(mathlib_project: str | None, monkeypatch) -> None:
    """Point the Lean oracle at Mathlib, or skip, or fail where Mathlib was promised."""
    reason = None
    if mathlib_project is None:
        reason = "LANKY_LEAN_MATHLIB names no Lake project with Mathlib"
    elif os.environ.get("LANKY_LEAN_DISABLE"):
        reason = "the Lean oracle is disabled by LANKY_LEAN_DISABLE"
    else:
        from lanky.oracles.lean import LeanOracle

        available, why = LeanOracle().availability()
        if not available:
            reason = f"no Lean oracle here: {why}"
    if reason is not None:
        if os.environ.get("LANKY_LEAN_MATHLIB_TEST_REQUIRED"):
            pytest.fail(f"LANKY_LEAN_MATHLIB_TEST_REQUIRED is set, but {reason}", pytrace=False)
        pytest.skip(reason)
    monkeypatch.setenv("LANKY_LEAN_MATHLIB", mathlib_project)


def test_with_mathlib_every_claim_is_proved(mathlib_project, monkeypatch) -> None:
    """Every claim reads proved; the loops by their written induction over the blocks."""
    _with_mathlib(mathlib_project, monkeypatch)
    try:
        import sympy  # noqa: F401
    except ImportError:
        # the multipliers of a step's linear combination are found by sympy
        reason = "the steps' linear combinations need sympy, lanky's cas extra"
        if os.environ.get("LANKY_LEAN_MATHLIB_TEST_REQUIRED"):
            pytest.fail(f"LANKY_LEAN_MATHLIB_TEST_REQUIRED is set, but {reason}", pytrace=False)
        pytest.skip(reason)
    facts = {fact.owner: fact for fact in claims(check_path(EXAMPLE))}
    for name in CLAIMS:
        fact = facts[name]
        assert (fact.status, fact.decided_by) == (Status.PROVED, "lean"), (
            name,
            fact.provenance.get("lean_reason"),
        )
        account = fact.provenance.get("proof") or {}
        source = fact.provenance.get("lean_source", "") + account.get("lean_source", "")
        assert "sorry" not in source, name
    for name in ("every_key_seen", "every_key_seen_with_sink"):
        account = facts[name].provenance["proof"]
        assert account["closed"] is True, account
        assert account["summary"].startswith("induction on t, 2 cases"), account
    # the sibling's conclusion, cited by its name inside the with block
    assert facts["every_key_seen"].id in facts["online_softmax"].rests_on
    assert facts["one_more_block"].status is Status.PROVED
    assert facts["one_more_block"].id in facts["online_step"].rests_on


SIBLING = """\
from __future__ import annotations

from lanky import by, claim, condition
from lanky.prelude import Fin, Fn, Int, Nat


@condition
def counter(
    T: Nat,
    c: Fn[Fin[T + 1], Int],
    d: Fn[Fin[T + 1], Int],
    start: (c[0] == 0) & (d[0] == 0),
    step_c: all(c[t + 1] == c[t] + 2 for t in Fin[T]),
    step_d: all(d[t + 1] == d[t] + 1 for t in Fin[T]),
):
    \"\"\"Two counters, by two and by one.\"\"\"


with counter as (T, c, d, start, step_c, step_d):

    @claim
    def counted() -> all((c[t] == 2 * t) & (d[t] == t) for t in Fin[T + 1]):
        \"\"\"After t steps, c is 2 t and d is t.\"\"\"
        for t in counted.conclusion.domain:
            if t == 0:
                yield by(start)
            else:
                yield by(counted.conclusion[t - 1], step_c[t - 1], step_d[t - 1])

    @claim
    def twice() -> c[T] == 2 * d[T]:
        \"\"\"At the end, c is twice d.\"\"\"
        return by(counted.conclusion[T])
"""


def test_a_sibling_conclusion_is_cited_by_its_name_in_the_block(tmp_path) -> None:
    """``counted.conclusion[T]`` in another claim of the block is that claim for this block.

    Its conclusion is a conjunction, which no step lines up with as it stands:
    the block's variables are the block's names, and only the point is left.
    """
    from lanky.oracles.lean import LeanOracle

    if os.environ.get("LANKY_LEAN_DISABLE"):
        pytest.skip("the Lean oracle is disabled by LANKY_LEAN_DISABLE")
    available, why = LeanOracle().availability()
    if not available:
        if os.environ.get("LANKY_LEAN_TEST_REQUIRED"):
            pytest.fail(f"LANKY_LEAN_TEST_REQUIRED is set, but {why}", pytrace=False)
        pytest.skip(f"no Lean oracle here: {why}")
    path = tmp_path / "sibling.py"
    path.write_text(SIBLING, encoding="utf-8")
    facts = {fact.owner: fact for fact in claims(check_path(path))}
    for name in ("counted", "twice"):
        assert (facts[name].status, facts[name].decided_by) == (Status.PROVED, "lean"), (
            name,
            facts[name].provenance.get("proof"),
        )
    assert facts["counted"].id in facts["twice"].rests_on


# }}}
