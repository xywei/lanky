# Check a file and read the result

What `lanky check` prints for one small file, `examples/gauss.py`, and what
each word of it means. Run the commands from a checkout, as the
[quickstart](quickstart.md#clone-the-examples) sets it up. The output is
copied from a terminal, and the test suite compares the tables with a real
run. It also writes the files you are asked to write here, `gap.py` and
`misread.py`, and checks what each prints.

## The file

`examples/gauss.py` holds two claims. The first is Gauss's schoolboy sum:

```python
@claim
def gauss(n: Nat) -> 2 * sum(i for i in Fin[n + 1]) == n * (n + 1):
    """Twice the sum of ``0 .. n`` is ``n * (n + 1)``."""
```

The second is the fact a sparse matrix layout needs:

```python
@claim
def scan_monotone(
    n: Nat,
    cnt: Fn[Fin[n], Nat],
    off: Fn[Fin[n + 1], Nat],
    h0: off(0) == 0,
    hs: all(off(r + 1) == off(r) + cnt(r) for r in Fin[n]),
) -> all(off(a) <= off(b) for a in Fin[n + 1] for b in Fin[n + 1] if a <= b):
    """The offsets of an exclusive scan over counts are monotone."""
```

Nothing here is new syntax. `n: Nat` is a variable, `h0: off(0) == 0` is a
hypothesis (a parameter whose annotation is a proposition), and the return
annotation is the goal. The annotations are Python expressions that lanky
evaluates: `==` on a lanky term builds a proposition rather than answering a
bool, `all(...)` over a generator becomes a universal quantifier, the generator's
`if` clause becomes its guard, and `sum(...)` becomes a reduction. In an
annotation `all`, `any`, `sum` and `abs` are lanky's, so an annotation that
calls one of them in a module that binds the name to a function of its own,
as `from numpy import abs` does, is refused; call that one by another name,
`np.abs`. A file like this needs `from __future__ import annotations` so the
annotations are not evaluated by Python first. Where the line is missing and it
matters, `lanky check` says so: `Python read this def before Lanky could.`

The bodies are docstrings, so these claims have no proof written out, and
lanky's strategies try to prove them. A body can also be the proof, written
in Python ([Write a proof](proofs.md)). Importing or running the file
never runs a proof.

Notice that `off` is a parameter and not a return value. That is deliberate and
it is the same convention a kernel uses: a kernel writes its output into an array
its caller allocated, so the claim about the output is a claim about a parameter.
That is what lets this claim be the postcondition of a kernel somewhere else.

## Run it as a program

```console
$ uv run python examples/gauss.py
gauss at n = 4: True
scan_monotone at n = 3: True

gauss: n : Nat |- 2*sum(i for i in Fin(n + 1)) == n*(n + 1)
  ok after 50 valid draws of 50

scan_monotone: n : Nat, cnt : Fn[Fin(n), Nat], off : Fn[Fin(n + 1), Nat] | off(0) == 0, forall r in Fin(n). off(r + 1) == off(r) + cnt(r) |- forall a in Fin(n + 1), b in Fin(n + 1) where a <= b. off(a) <= off(b)
  ok after 50 valid draws of 50
```

A claim is callable: `gauss(n=4)`, or `gauss(4)`, answers whether it holds
at those values, `True` or `False`. Where one of a claim's conditions fails
at the values, the question does not apply, and the call raises
`lanky.ConditionNotMet`, naming the condition. Calling a claim never runs
its proof. `.report(n=50)` samples. Both evaluate the term lanky built from
the annotations, and neither checks that the term is what the annotations
say; `lanky check` and `pytest` do, as
[Check the reading](#check-the-reading) shows
([#96](https://github.com/xywei/lanky/issues/96)).

`50 valid draws of 50` is worth a second look. `scan_monotone` has a recurrence
as a hypothesis, and a random `off` satisfies it essentially never, so rejection
sampling would report `0 valid draws` and prove nothing. The sampler instead
*satisfies* definitional hypotheses of the shape `f(i) == e` by construction, so
all fifty draws are real evidence. When it cannot, the count says so and the
oracle declines rather than claiming a pass.

## Run it as a test suite

```console
$ uv run pytest examples/gauss.py -q
..                                                                       [100%]
2 passed in 0.03s
```

lanky registers a pytest plugin under the `pytest11` entry point, so each
claim in a collected module becomes a test item.

## Check it

```console
$ uv run lanky check --table examples/gauss.py
STATUS  EFFECTIVE  BY             WHERE        OWNER          STATEMENT
------  ---------  -------------  -----------  -------------  -------------------------------------------------------------------------
tested  tested     property-test  gauss.py:31  gauss          n : Nat |- 2*sum(i for i in Fin(n + 1)) == n*(n + 1)
tested  tested     python         gauss.py:31  gauss          the term computes what the annotations compute
proved  tested     lean           gauss.py:39  scan_monotone  n : Nat, cnt : Fn[Fin(n), Nat], off : Fn[Fin(n + 1), Nat]
                                                              | h0: off(0) == 0
                                                              | hs: forall r in Fin(n). off(r + 1) == off(r) + cnt(r)
                                                              |- forall a in Fin(n + 1), b in Fin(n + 1) where a <= b. off(a) <= off(b)
tested  tested     python         gauss.py:39  scan_monotone  the term computes what the annotations compute

4 facts: 1 proved, 3 tested

WITHOUT MATHLIB: gauss is not proved, since only Lean with Mathlib can state it. To have Lean prove it: python -m lanky.mathlib ~/mathlib (about 7 GB), then export LANKY_LEAN_MATHLIB=~/mathlib.
```

Without `--table` there is one plain line for each claim: that it holds and who
checked it, where it breaks, or that it is not proved. The pages here show the
table, which says everything that was checked.

This is the command the project exists for. It imported the file, read the
registry the decorators filled, turned each claim into a `Fact`, and offered
each fact to the oracles strongest first. Each claim is two rows: the claim,
and under it its reading, which [Check the reading](#check-the-reading) below
is about.

The table holds the claims defined in `gauss.py` itself. A claim the file
imports from another module is not in it, whether or not that module was
imported before, so checking a file twice gives the same table twice. To check
the other module's claims, list its file as well: `lanky check a.py b.py`
prints one ledger per file, each under a `==> a.py <==` heading. A file inside
a package may use relative imports; it is given its package while it is
checked.

Files from different source roots, the directories a check puts on
`sys.path` (the file's own, and for a file in a package the one its package is
found from), are checked in processes of their own, one per root, because a
process imports a module of one name once: `lanky check a/claims.py
b/claims.py` checks each file against the `helpers.py` beside it. Files that
share their roots share a process, and `check_path` imports into the process
that calls it. A child runs with the interpreter options the command was
started with, as in `python -O -m lanky.cli check ...`, and ends with the
command.

The two claims differ, and the difference is the product.

- `scan_monotone` is `proved` by `lean`. The Lean oracle printed the statement as
  core Lean 4, found a tactic script, and elaborated the whole declaration in a
  fresh environment. There is no Mathlib anywhere in this.
- `gauss` is `tested` by `property-test`. Its reduction needs `Finset`, which
  needs Mathlib, so the Lean printer declines the term and the next oracle down
  takes it. In Mathlib mode Lean proves it too; see
  [Prove it with Mathlib](lean.md#prove-it-with-mathlib).
- Under each claim, `tested python` is its reading: the term every oracle is
  handed is what lanky's run of the annotations on symbolic terms built, and
  the annotations, run again as plain Python at drawn values, computed what
  the term computes at every draw. A proof is of the term, so it rests on its
  reading, and the `EFFECTIVE` column says what it is worth: `proved`,
  worth `tested`.

Without the Lean extra installed, or with `LANKY_LEAN_DISABLE=1`, both claims
read `tested property-test`, the `EFFECTIVE` column is not printed, since
nothing is then worth less than its own status, and the exit code is 0 either
way. Nothing about the code changes; only the strength of the evidence does,
and the table says which.

What a row lacks to be proved here is said under the table, a line for each
piece that is missing, with the rows that need it and the command that
installs it. Core Lean cannot state Gauss's sum, so the `WITHOUT MATHLIB`
line above names `gauss`. On a machine without Lean, or with
`LANKY_LEAN_DISABLE=1`, the check also prints, above it,

```text
WITHOUT LEAN: gauss and scan_monotone are not proved. To have Lean prove what it can: pip install "lanky[lean]", and Lean v4.29.1 from elan (elan default leanprover/lean4:v4.29.1).
```

and where Mathlib is set up but sympy is not, an induction over families,
whose steps sympy finds, gets a `WITHOUT SYMPY` line that names the `cas`
extra. A Lean that is installed and cannot be started has no command to
give: its line names the reason instead, as `--verbose` does below.

A statement too long for its column is printed whole, on the lines under its
row: a claim a part to a line, its variables, each hypothesis under the
name of its parameter, and `|-` before the goal, as `scan_monotone`'s is
above; any other statement wrapped outside the brackets where it can be, and
indented under a bracket where it cannot.

### Check one claim again

`--only PREFIX` checks the claims whose name starts with `PREFIX`, and leaves the rest
of the file out:

```console
$ uv run lanky check --only scan examples/gauss.py
scan_monotone holds: Lean proved it.

--only left one other claim out: gauss
```

The claims a selected one uses are checked with it, those its written proof cites and
those its facts rest on, so its line is the one a check of the whole file prints. The
exit code is about the selected claims only, which is why the last line names what was
left out. A prefix no claim has is an error: the command prints the names there are
and exits with status 2. In Python it is `lanky.check("gauss.py", only="scan")`.
(`-k TEXT` is a looser filter: it takes any part of a name, an id or a statement, and
does not add what a claim uses.)

### What a check cost

`--report json` prints what checking each claim cost, as one JSON object and nothing
else on standard output. The usual lines go to standard error, and the exit code is the
same.

```console
$ uv run lanky check --report json examples/gauss.py 2>/dev/null
{
  "schema": "lanky-cost/1",
  "limits": {
    "cas": {"seconds_per_fact": 60.0},
    "egraph": {"iterations": 10, "nodes": 4000},
    "lean": {
      "heartbeats_per_attempt": 200000,
      "seconds_per_attempt": 300.0,
      "seconds_per_claim": 600.0,
      "seconds_per_vacuity_question": 150.0
    }
  },
  "files": [ ... ]
}
```

(The objects are printed here on fewer lines.) Each entry of `files` has

| Key | Meaning |
|---|---|
| `file`, `seconds` | the file, and the whole time of its check, its import included |
| `claims` | the claims, the one that took longest first |
| `error` | in place of `claims`, why the file could not be checked |

and each claim has its name `claim`, `where` it is, its `seconds`, the
`reading_seconds` of those spent on reading it ([Check the reading](#check-the-reading)),
and its `facts`. A fact has its `id`, `status`, who decided it in `by`, its `seconds`,
`timed_out` where a clock stopped a checker, and `checkers`, an entry for each checker
that was asked, whether or not it settled the claim:

| Key | Meaning |
|---|---|
| `seconds` | time in this checker, without that of a checker it called |
| `attempts` (`lean`) | proofs sent to Lean, each with `heartbeats_per_attempt` at most |
| `out_of_heartbeats` (`lean`) | how many of them used that up |
| `from_cache` (`lean`) | answers read from the proof cache, which cost no heartbeats |
| `iterations`, `nodes`, `stopped_at_a_limit` (`egraph`) | the size of its searches, and how many were cut |
| `samples` (`property-test`) | points drawn |

The entry `lanky` is its own work between them. Lean reports no count of the heartbeats
a proof that succeeded used, so the report does not give one. Seconds vary from run to
run; the counts do not, as long as the cache is in the same state and no clock ran out.

### Timed out

Every checker stops at a count where it has one, so that a slow machine and a fast one
give the same verdict. Lean stops an attempt at its heartbeats, and the attempts at a
claim after sixteen that used theirs up; the e-graph counts iterations and nodes, and a
draw counts the points it walks. Seconds are the last resort. A verdict they decided is
labelled, in the claim's line and under the table, and another machine may settle it:

```text
parabola is not proved: true at all 200 points tried here. Lean timed out (machine-dependent).
```

Where Lean or a counterexample settled the claim, no label is put on that verdict. One can
still follow about the written proof, or about whether the claim's conditions can be met.
SymPy and Maxima count no
steps, so their only limit is a clock. The limits are in
[Setup](setup.md#cli-flags-and-environment-variables).

`--verbose` prints the oracles and their availability first:

```console
$ uv run lanky check --table examples/gauss.py --verbose
lean (kernel): available (untested until the first fact: the REPL is built on demand, Lean v4.29.1)
property-test (test): available
...
```

The parenthetical is the honest part. What was checked is cheap: `lean` is on
`PATH` and the driver imports. The Lean named is the one the REPL will run,
`LANKY_LEAN_VERSION` when it pins one and else the `lean` on `PATH`; with
Mathlib it is the project's toolchain, and the line names the Mathlib too
(`Lean v4.29.1, with Mathlib v4.29.1 from /home/you/mathlib`). Whether a REPL
can actually be built is found out on the first fact and then remembered, so
after anything has been attempted the line names the Lean version in use
instead.

On a machine with no Lean it reads
`lean (kernel): unavailable: lean_interact is not installed (pip install "lanky[lean]")`,
which is a one-line reason and not an error.

## One reading of arithmetic

A lanky statement is read by more than one oracle: the property tester
evaluates it with Python's arithmetic, and Lean elaborates what the printer
sends it. They read the same statement, the integer one. `Nat` means an integer
that is not negative, so a natural prints as an `Int` with `0 ≤ n` as a
hypothesis, subtraction is integer subtraction, and `//` and `%` print as
`Int.fdiv` and `Int.fmod`, which round toward negative infinity as Python's do
(a positive literal divisor prints as `/` and `%`, which agree with them there
and which `omega` understands). Lean's truncated `Nat` subtraction never
appears.

Put this in `gap.py`, with the same two imports `examples/gauss.py` has:

```python
@claim
def truncated(n: Nat) -> n - 1 >= 0:
    """False at n = 0, and false in Lean too."""
```

```console
$ uv run lanky check --table gap.py
STATUS   BY             WHERE     OWNER      STATEMENT
-------  -------------  --------  ---------  ----------------------------------------------
refuted  property-test  gap.py:7  truncated  n : Nat |- n - 1 >= 0
tested   python         gap.py:7  truncated  the term computes what the annotations compute

2 facts: 1 refuted, 1 tested

REFUTED truncated at gap.py:7: n : Nat |- n - 1 >= 0
  counterexample: {'n': 0}
  the goal is false at this assignment
```

That is the output with the Lean extra and without it, and `lanky check` exits
1 either way. Lean is given `theorem Lanky.truncated (n : Int) (h0 : 0 ≤ n) :
n - 1 ≥ 0`, which is false at `n = 0` as the Python reading is, so no tactic closes it
and the tester's counterexample is the answer. A statement whose integer
reading is true keeps its proof: `n - 1 <= n` reads `proved lean`.

One gap is left. Division by anything that is not a nonzero literal is total in
Lean, where `Int.fdiv n 0` is `0`, and an exception in Python. Put
`def div_zero(n: Nat) -> n // 0 == 0` in the same `gap.py` in place of
`truncated`, and with Lean the row reads `proved` by `lean`, worth its
`tested` reading, with this under the table:

```text
SEMANTICS div_zero at gap.py:7: no draw could decide the statement: the statement divides by zero at this draw, which Python raises on and Lean's total integer division does not, so the two readings differ here rather than the statement being false
  division or remainder by a divisor that is not a nonzero literal: Lean's integer division is total (Int.fdiv x 0 is 0 and Int.fmod x 0 is x) while Python raises ZeroDivisionError, so the sampled reading cannot answer where Lean can
```

(two lines in the terminal, each wrapped by your pager rather than by lanky.)
The sampled reading is not a counterexample there, and it is not agreement
either: it is a reading that could not be run, which is worth saying. Without
Lean the row is `assumed`, and the exit code is 0 both ways, because nothing
was refuted. `lanky.semantics.notes(term)` is the check. The reading is
`tested` both ways: run again as Python, the annotation raises
`ZeroDivisionError` at every draw, and so does its term, and two readings
with no value at a point for one reason agree there.

## Check the reading

An annotation is Python, and lanky reads it by running it on symbolic terms:
`==` builds a proposition, `all(...)` a quantifier, `f(i)` an application.
Most of Python goes through a term's overloads and builds more of the term.
Some of it answers from the term object instead, the same at every value the
term stands for, and then the term every oracle is handed says something else
than what was written: `is`, an attribute, a hash, a text, a number's truth
value, a comparison of two types, in the annotation or in a function or a
library it calls. lanky refuses the cases it can see while it reads, and
checks the rest by their results. Put this in `misread.py`, with the same two
imports:

```python
def table(i):
    return {0: 1}.get(i, 0)


@claim
def looked_up(n: Nat, f: Fn[Fin[n], Nat]) -> all(f(i) * 0 == table(i) for i in Fin[n]):
    """False at i = 0, where the table gives 1."""
```

```console
$ uv run lanky check --table misread.py
STATUS                            EFFECTIVE  BY      WHERE          OWNER      STATEMENT
--------------------------------  ---------  ------  -------------  ---------  ---------------------------------------------------------------
assumed under faithful:looked_up  refuted    -       misread.py:11  looked_up  n : Nat, f : Fn[Fin(n), Nat] |- forall i in Fin(n). f(i)*0 == 0
refuted                           refuted    python  misread.py:11  looked_up  the term computes what the annotations compute

2 facts: 1 assumed, 1 refuted

REFUTED looked_up at misread.py:11: the term computes what the annotations compute
  counterexample: {'n': 1, 'f': [1]}
  witness: the goal, all(f(i) * 0 == table(i) for i in Fin[n])
  the goal, run again as Python at these values, computes False, and its term, forall i in Fin(n). f(i)*0 == 0, computes True: the term says something else than what was written, so no oracle that decides or proves is asked about the claim
```

While the annotation is read, `i` is a term, the dict has no key it hashes
to, and `table(i)` is `0`, so the term is `f(i)*0 == 0`, which Lean proves
with `omega`. Each claim also gets a fact of kind `faithful`, its reading:
the annotations are run again as plain Python at drawn values, the term is
evaluated at the same values, and the two have to agree. At `n = 1`,
`table(0)` is `1`, and the goal is false where its term is true. So the
reading is refuted, with the draw, the annotation as written and both
answers; the claim is offered to no oracle, Lean included, and stays
`assumed` under its refuted reading, worth `refuted`; and `lanky check` exits
1. That is the output with Lean and without it. `pytest misread.py` fails the
claim with the same draw.

- **The draws.** Six of small values and domain ends come first, every
  natural the tester draws and a domain's first and last points, smallest
  first, so a refutation names a small point; then one at each integer
  written in the claim, or in a helper it calls, and next to it, so that a
  helper that answers otherwise only at `1000` is reached there; then 32 of
  the property tester's, with a definitional hypothesis satisfied by
  construction, as the tester satisfies it. The readings are compared whether
  or not a draw satisfies the hypotheses. A bounded quantifier is enumerated,
  as Python enumerates it, and one over a sort, `for k in Nat`, runs over a
  sample of about five of its values and the integers the claim writes, the
  same on both sides. A family over a sort, `Fn[Nat, Real]`, which the tester
  cannot tabulate, is drawn at each point as either reading applies it.
- **The module as it was.** The annotations run again in a copy of what
  they reach, taken just before the claim was read: the names they read, the
  functions of this module and of the modules beside it that they call, and
  the tables, lists and arrays those read and close over. So a
  `TABLE.clear()` after the claim does not change what `table(0)` gives the
  rerun, and each draw starts from that copy, whatever a helper changed at
  the draw before. What the copy cannot hold as it was, an object of a class
  of yours, a class that holds methods or data, a structure past the budget,
  leaves the reading `assumed`, naming it.
- **Agreement.** The same truth value, or the same value, for every
  annotation: the goal, each hypothesis and each variable's sort. A truth
  value against a number disagrees, and so does an exception on one side
  only, whatever it is: `i.name` raising at a number where its term has a
  value, or `1 // i` leaving Python with no answer at `i = 0` where the term
  has one. Where both have no answer for one reason, a family applied outside
  its domain or a division by zero, they agree, and the draw is read again
  with what Python has no value for read as Lean has it, `x // 0` as `0` say,
  so that what Python would have evaluated after it is compared too. `~`,
  `&` and `|` of truth values are lanky's `not`, `and` and `or` there too, and
  not Python's `~True`, which is `-2`, and they and the quantifiers are read
  three-valued on both sides, as lanky reads them: an operand or a point with no answer,
  whatever was raised, is passed over, and one after it that settles the
  whole settles it. So `(i == 0) | (f(i - 1) <= f(i))` is true at `i = 0`,
  and a misreading at `i = 1` is compared even where both readings have no
  answer at `i = 0`, where Python's `all` would stop. The two readings make
  the same operations in the same order, a sum included, so nothing is put
  down to rounding.
- **What rests on it.** Every pass, decision and proof of a claim rests on
  its reading, which is why `scan_monotone`'s proof above is worth `tested`.
  A reading that cannot be run at a point is `assumed`, with the reason: a
  variable of a sort no value can be drawn of, an annotation Python evaluated
  when the function was defined, without `from __future__ import
  annotations`, one that had no answer on both sides at any draw, or one that
  reaches what the copy could not hold as it was. A proof
  of such a claim reads `proved under faithful:name`, worth `assumed`, and a
  `DECLINED` line under the table gives the reason.
- **It is sampled.** A disagreement only at a point no draw reaches escapes
  it, as a counterexample no draw reaches escapes the tester. A draw whose
  readings take more than five seconds is given up, and a helper is stopped
  there; past four such draws of a claim, the check makes no more, and the
  reading is `assumed`. One step Python takes in C, `sum(range(10 ** n))`
  inside a helper, and a library's own code are not stopped, and run to
  their end ([#108](https://github.com/xywei/lanky/issues/108)).
