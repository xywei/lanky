# Unusual claims, and what lanky says

A false claim, a missing goal, a misspelt name, a hypothesis nothing can
satisfy. Each entry is worth trying once, to see the message you will meet
later in a claim of your own.

- Write a false claim and check it. The status is `refuted`, the
  counterexample is in the provenance, `lanky check` repeats the fact under
  the table with the counterexample and the reason, and it exits 1. The block
  under a `REFUTED` line is built from three standard provenance keys, read
  the same way whichever oracle or plugin refuted the fact: the
  `counterexample`, a `witness` (a plugin's refuting object, such as the cell
  loopty's isl oracle finds outside an array), and the `reason`, each when it
  says something, or `no witness recorded` when none does. That holds
  for `def impossible() -> 1 == 2` as well, which has no variable to name in a
  counterexample: Python answers the annotation itself, the term is the `bool`
  `False`, and the row still reads `refuted`, with the reason (the statement
  is the constant `False`) printed where a counterexample would be. The JSON
  keeps the empty counterexample.
  Without `--table`, the plain line ends with a repair where Lanky found one
  and saw it help: `def pred(n: Nat) -> n - 1 >= 0` reads `pred is false: it
  breaks at n = 0. Add n > 0: then it is true at all 200 points tried here.`
- Leave off a claim's return annotation. `@claim` raises `TypeError`
  where the function is defined, because a claim needs a goal, and names
  `@condition`, which is what a named set of assumptions with no goal is.
  `lanky check` reports the file as one that does not import.
- Call one of Python's builtins in a claim. At numbers it is Python's:
  `def half() -> round(0.5) == 1` is `0 == 1`, answered while the annotation
  is read, and the row reads `refuted`, as running the file would say. At a
  variable it is refused where the claim is defined, naming it:
  `def unit(x: Real) -> abs(complex(x, 1)) >= 1` raises `TypeError`,
  `complex(x, 1) applies Python's complex to a symbolic value`, since lanky
  has no term for it. (`max` and `min` of terms are lanky's own, and read as
  written.) `def wrong(x: int) -> x - 1 >= 0` is refused too, naming `Int` and
  `Nat`: `int` is Python's type, and not a sort. So is `f: Fn[Fin[n], float]`,
  naming `Real`.
- Look a point up in a dict: `def looked_up(n: Nat, f: Fn[Fin[n], Nat]) ->
  all(f(i) * 0 == {0: 1}.get(i, 0) for i in Fin[n])`. A dict finds a key by
  its hash, and a term's hash is its structure's, so the lookup would answer
  `0`, as if `i` were never `0`, and the claim would be `f(i)*0 == 0`. A term
  is unhashable to an annotation's own code instead, so the claim is
  refused where it is defined (`i was hashed by the annotation, as a dict or
  a set lookup or display there hashes its keys`), and so is `i in {0, 1}`.
  A table indexed by a point is a family, with hypotheses that give its
  values. Put the lookup in a function the claim calls, and the refusal does
  not see it; the reading's check does, as
  [Check the reading](check.md#check-the-reading) shows.
- Misspell a name: `def typo(n: Nat) -> n + m >= n`. No parameter binds `m`,
  so no draw gives it a value, and the tester draws nothing; Lean is not
  handed it either. The row reads `assumed`, and the tester says why under
  the table:

  ```text
  DECLINED typo at typo.py:7: n : Nat |- n + m >= n
    property-test: the statement mentions m, which no parameter or binder of it binds, so no draw gives it a value and the statement cannot be tested; a name misspelt, not imported, or meant as a parameter is the usual cause
  ```

  The plain line is `typo is not settled (typo.py:7): m is not defined. Make it
  a parameter, or import it.` A function Lanky does not have, such as `atan`,
  is named with the ones it has.

  A misspelt sort, `f: Fn[Fin[n], Flaot]`, is named the same way. Under
  `pytest` such a claim fails, naming the name.
- Choose a branch inside a quantifier: `all((f(i) if i < 3 else -1) >= 0 for
  i in Fin[n])`. The conditional asks `i < 3` for a truth value, which lanky
  has only where it records a guard, so it is refused where the claim is
  defined, as `not` in a body and a comparison of two tuples are. A
  condition on the points goes in the generator's `if` clause, written with
  `&`, `|` and `~`.
- Make two claims from one definition, with a function that decorates a
  nested `def` each time it is called. A fact id names a definition, so both
  claims have one id; the first is checked and stays in the table, and
  `lanky check` names the others in a `DUPLICATE` block under it, unchecked,
  and exits 1. A factory that wants several claims gives each function a
  `__qualname__` of its own before it decorates it.
- Write a claim whose hypotheses no sample can satisfy, such as
  `def vacuous(n: Nat, h: (n > 2) & (n < 1)) -> n == n + 1`. Without Lean the
  fact comes back `assumed`, rather than passing vacuously; its provenance
  carries `untested` with the reason and `valid: 0`, and under the table:

  ```text
  WARNING vacuous at vacuous.py:7: hypotheses never satisfied in 4000 draws
    no oracle could show them inconsistent, so the claim may be vacuous
  ```

  With Lean, `omega` proves the goal from the contradictory hypotheses, which
  is a valid proof of a claim that says nothing. The tester's cross-check
  finds that no draw satisfied the hypotheses, Lean then proves them
  inconsistent on their own (`theorem vacuous ... : False`), and the ledger
  says so and exits 1:

  ```text
  STATUS            EFFECTIVE  BY      WHERE         OWNER    STATEMENT
  ----------------  ---------  ------  ------------  -------  ----------------------------------------------
  proved (vacuous)  tested     lean    vacuous.py:7  vacuous  n : Nat | n > 2 and n < 1 |- n == n + 1
  tested            tested     python  vacuous.py:7  vacuous  the term computes what the annotations compute

  2 facts: 1 proved, 1 tested; 1 vacuous

  VACUOUS vacuous at vacuous.py:7: n : Nat | n > 2 and n < 1 |- n == n + 1
    the hypotheses are inconsistent: proved by lean, so the goal is never at stake
    hypotheses never satisfied in 4000 draws
  ```

  `--json` carries the mark as `vacuous` in the provenance, next to the proof
  of inconsistency. Hypotheses that hold only where the sampler does not look,
  `h: n == 1000` with naturals drawn up to five, get the warning on both
  machines: Lean proves the claim and cannot prove `False`, and the exit code
  is 0. Under `pytest` a claim with unsatisfiable hypotheses is reported as
  skipped.
- A goal's own guard can be vacuous too. Flip the one in `scan_monotone`'s
  goal in `examples/gauss.py`, `if (a < b) & (a > b)` for `if a <= b`. The
  hypotheses still hold at every draw, and so does the goal, because its
  guard holds at no point, so nothing about the offsets is at stake. The
  property tester counts, per draw, whether the goal's quantifier got through
  its guard to a point, and when it never did, it says so. Without Lean the
  row reads `tested`, and under the table:

  ```text
  WARNING scan_monotone at gauss.py:39: the goal's guard a < b and a > b never held in 200 valid draws
    no oracle could show it empty, so the goal may be vacuous
  ```

  With Lean, `omega` proves the goal from its guard, and Lean is then asked
  whether the guard is empty wherever the hypotheses hold, which is the goal
  with its body replaced by `False`. It is, so the row reads
  `proved (vacuous)`, a `VACUOUS` block follows the table, and `lanky check`
  exits 1. A guard that is empty only for some values of the variables, as
  `Fin[n]` is at `n = 0`, gets through at some draw and is never flagged. A
  guard that holds only where the sampler does not look, such as `a == 7`, gets
  the warning with Lean too, since Lean cannot show it empty. Under `pytest`
  such a claim is skipped, with the guard in the reason.
- Write `def unwitnessed() -> any(x == 100 for x in Nat)` and check it with
  `LANKY_LEAN_DISABLE=1`, so that the property tester is the only oracle. `Nat`
  is sampled rather than enumerated, so no draw witnesses the statement, and no
  draw refutes it either: the row reads `assumed`, its provenance says why, and
  `lanky check` exits 0. Write the same shape over an index type,
  `def enumerated(n: Nat) -> any(i == 0 for i in Fin[n + 1])`, and the domain is
  walked rather than sampled, so that row reads `tested`. (With Lean on the
  machine both rows read `proved lean` instead: `simp` finds the witness the
  sampler cannot. The point is what each oracle can honestly say, and the
  status column is where it says it.)
- The mirror image is a sampled `all`, again with `LANKY_LEAN_DISABLE=1`.
  `def bounded(n: Nat) -> all(k < 100 for k in Nat)` holds at every draw, and
  the row reads `tested`: that is evidence, and the goal is where the
  statement asserts it. Negate it,
  `def denied(n: Nat) -> ~all(k < 100 for k in Nat)`, which is true, and the
  same draws would refute it, so the tester reads a pass of a sampled `all`
  under `~`, in a hypothesis or the guard of an `all`, or inside a sum as
  undecided: the row reads `assumed`, with the reason. A draw that breaks a
  sampled `all` is a counterexample wherever it stands. An undecided operand
  does not decide a connective, though: `~all(k < 100 for k in Nat) | (n >= 0)`
  reads `tested`, because `n >= 0` holds at every draw and a disjunction with
  a true operand is true, and it reads the same with the operands swapped.
  Nor does an undecided point decide a quantifier, whose points are a
  conjunction (`all`) or a disjunction (`any`):
  `all(~all(k < 100 for k in Nat) & (i < 1) for i in Fin[n + 2])` is refuted
  at `i = 1`, though its body has no answer at `i = 0`, as the same claim
  spelled out point by point is. A point whose guard has no answer, as
  `if 10 // i > 3` at `i = 0`, is settled by a body that holds there, for an
  `all`, or fails there, for an `any`, and is open otherwise.
- `uv sync --group dev --extra lean`, put a Lean toolchain the REPL supports on
  `PATH` ([setup](setup.md#set-up-lean-and-mathlib) says which; CI uses v4.29.1), and watch
  a row change from `tested` to `proved`. The first run builds a Lean REPL,
  takes about a minute, and is cached in `$XDG_CACHE_HOME/lanky/lean-repl`
  (`~/.cache/lanky/lean-repl` by default), which is outside the virtual
  environment and survives a reinstall; `LANKY_LEAN_CACHE_DIR` moves it and
  `LANKY_LEAN_VERSION` skips the toolchain probe.
- Install [loopty](https://github.com/xywei/loopty) in the same environment and
  run `lanky check` on a file of loop kernels. The same table fills with
  in-bounds and disjointness facts decided by isl, and `lanky run` appears as a
  subcommand because loopty registered a verb.
