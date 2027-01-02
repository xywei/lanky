# Write a proof

lanky finds a proof where it can, and a claim it proves alone needs no body.
Where it cannot, or where a proof helps the reader, the claim's body is the
proof. It is written with the checks an engineer already writes, `assert`,
`if` and `for`, and the reason for each step comes after it, in `by(...)`.

The test suite writes `table.py` from the snippets on this page, and compares
what each check prints with the blocks shown.

## The whole language, on one card

```python
from __future__ import annotations          # every lanky file: annotations are read by lanky, not run on import
from lanky import by, claim, condition
```

| You write | It means |
|---|---|
| `@condition def cfl(nu: Real, stable: (0 <= nu) & (nu <= 1)): """..."""` | a named set of assumptions: typed variables and named conditions, a docstring, no goal, no body |
| `@claim def name(variables, named conditions) -> goal:` | a claim. With no body, lanky's strategies try to prove it; with a body, the body is its proof. |
| `@claim(cite="Ahlfors 1979, ch. 5")` | a claim taken on a source |
| `@claim(under=cfl)` / `@claim(under=(cfl, mesh))` | a claim under one or more named conditions (or `.conditions` / `@claim`), binding their variables and hypotheses without repeating `with ... as (...)` |
| `with cfl as (nu, stable):` | assuming cfl. `as` binds every name of its signature, in order. Every claim defined in the block holds under it. |
| `with some_claim.conditions as (...)` | assuming another claim's conditions |
| `with some_claim as (...)` | assuming a whole claim, its goal included |
| `cfl(nu=0.5)`, `gauss(n - 1)` | parentheses give a claim or condition for given inputs (its typed parameters): natively `True` or `False`, in `by(...)` a fact, in a conclusion a statement to prove. Calling a claim evaluates its statement; it never runs its proof. |
| `assert x == y, by(f, g)` | a step: `x == y` holds by these facts. It is known for the rest of its case. Chains (`x == y == z`) and `<=`, `<`, `>=`, `>` work as in Python. |
| `assert x == y` | a step that lanky closes by itself (algebra and its strategies) |
| `line_taylor.conditions`, `line_taylor.conclusion` | the two halves of a claim; `line_taylor.conditions.ode` is one condition |
| `for n in line_taylor.conclusion.domain:` | each point the conclusion's `for` ranges over, in increasing order; `for i, a, b in ...domain:` for several variables of one `for` |
| `every_box.conclusion[i].domain` | a nested domain: the conclusion at a point is itself a `for` |
| `yield by(f, g)` | closes the case at this point |
| `return by(f, g)` | closes a claim proved without a loop over its conclusion's domain |
| `by()` | nothing to add: it follows directly (lanky's strategies, with the steps asserted) |
| `by(...)` | a step or case left open. The check prints what it needs and what is known there ([Leave a step open](#leave-a-step-open)), and the claim is not proved by this proof. |
| a fact by name: `ode`, `pde`, `gauss` | lanky finds the point or inputs at which it applies |
| `ode[n - 1]`, `pde[i, a - 2, b]`, `every_box.conclusion[i][a, b]` | brackets give a statement at a point of its domain |
| `line_taylor.conclusion[n - 1]` inside `line_taylor`'s proof | the claim's own conclusion at an earlier point: induction. It is checked to be earlier. |

Four rules hold the card together:

- **Parentheses give a claim for inputs; brackets give a statement at a
  point of its domain.** These are Python's own call and index.
- **Everything is addressed through the tree:** `name.conditions`,
  `name.conclusion`, `name.conclusion.domain`, `name.conclusion[p]`,
  `name.conclusion[p].domain`. A claim has no `.domain` of its own, and
  lanky refuses one with the fix shown.
- **Every case of a proof ends with a closing line**, `yield by(...)` or
  `return by(...)`, and `by()` when nothing is needed. No case is left
  looking skipped.
- **The claim's own name is spelled out** in its proof. There is no `this`
  and no `self` (in a class, write `MyClass.name`, as Python requires). A
  claim refers to itself only through its conclusion's points, so it never
  calls itself. A variable you induct on belongs in the conclusion's `for`.

**Inputs and points.** A claim's inputs are its typed parameters; its
conditions are never passed. Inside its own proof, `name.conclusion` is the
conclusion for this proof's inputs. A cited `other.conclusion[p]` finds the
other claim's inputs by matching, or takes them from a call,
`other(x, y).conclusion[p]`. A conclusion `all(... for i in A for a in B
for b in C if g)` has one domain, whose points are `(i, a, b)` where the
guard holds. A conclusion `all(all(... for a in B) for i in A)` has a domain
over `i`, and `conclusion[i]` has its own domain over `a`.

## A proof is a loop that fills in a table

Put this in `table.py`:

```python
from __future__ import annotations

from lanky import by, claim
from lanky.prelude import Fn, Int, Nat


@claim
def compressed_taylor(
    D: Fn[Nat, Nat, Int],
    R: Fn[Nat, Nat, Int],
    pde: all(D[a + 2, b] + D[a, b + 2] == 0 for a in Nat for b in Nat),
    stored: all(R[a, b] == D[a, b] for a in Nat for b in Nat if a < 2),
    recurrence: all(R[a + 2, b] == -R[a, b + 2] for a in Nat for b in Nat),
) -> all(R[a, b] == D[a, b] for a in Nat for b in Nat):
    """What sumpy stores of a harmonic table, reconstructed, is the table."""
    for a, b in compressed_taylor.conclusion.domain:
        if a < 2:
            yield by(stored)
        else:
            yield by(recurrence, compressed_taylor.conclusion[a - 2, b + 2], pde)
```

It is the claim of the [sumpy demonstration](computer-algebra.md)
over tables of integers, so that core Lean checks it. `D` is any table that
satisfies Laplace's equation at every order, as a harmonic kernel's
derivatives do. `R` agrees with `D` where sumpy stores (`a < 2`), and
follows the recurrence everywhere else. `examples/every_box.py` is the same
proof over tables of reals, box by box in sumpy's storage order, where the
base case rests on two pairs of hypotheses. With the CAS extra and Mathlib,
lanky's search finds both pieces from the guard `a + b >= 1` and checks a
certificate for each. The written proof reads `by its proof,
every_box.py:112-118: induction on a, 3 cases, 3 steps`.

Read it aloud: *"For each point (a, b) of the conclusion, in order. If a <
2, by what is stored. Otherwise by the recurrence, the conclusion at (a − 2,
b + 2), and the PDE."* The point (a − 2, b + 2) comes earlier in the loop
than (a, b), because `a`, the outer variable, is smaller there.

For an engineer, the claim is a table of true and false over its domain,
and the proof is a loop that fills it in, in order. Each entry may use
entries already filled. That is induction, with no function standing for a
proof. It reads like the kernel that fills the table itself, here
`examples/every_box.py`'s claim beside loopty's kernel:

```python
# loopty kernel                                 # lanky proof
for box, a, b in R.dom:                         for i, a, b in every_box.conclusion.domain:
    if a < 2:                                       if a + b == 0:
        R[box, a, b] = C[box, a, b]                     yield by(centre_copy, centre)
    else:                                           elif a < 2:
        R[box, a, b] = -R[box, a - 2, b + 2]            yield by(copies, stored)
                                                    else:
                                                        yield by(recurrence, every_box.conclusion[i, a - 2, b + 2], pde)
```

- `stored`, `recurrence` and `pde` are cited by name alone, and lanky finds
  the point at which each applies by matching it against the case: `stored`
  at `(a, b)`, `recurrence` and `pde` at `(a - 2, b)`. Write the point
  yourself where you want to say it, in brackets: `recurrence[a - 2, b]`.
- `yield by(...)` closes the case at the point the loop is at. A `yield`
  serves the innermost loop over a domain.
- The step can be written out as a calculation, Python's own chained
  comparison in one `assert`, with the facts it uses after it. Its two ends
  are the case's two sides, so the case then closes with `yield by()`:

  ```python
          else:
              assert R[a, b] == -R[a - 2, b + 2] == -D[a - 2, b + 2] == D[a, b], by(
                  recurrence[a - 2, b], compressed_taylor.conclusion[a - 2, b + 2], pde[a - 2, b]
              )
              yield by()
  ```

  Each link is a step at the line of the term it reaches, and each fact
  serves the links it fits.

A conclusion can nest its domains. `examples/every_box.py`'s claim over every
box `i` could read `all(all(... for a in Nat for b in Nat if a + b <= p) for
i in Fin[n])`, and its proof is then two loops:

```python
    for i in every_box.conclusion.domain:
        for a, b in every_box.conclusion[i].domain:
            if a + b == 0:
                yield by(centre_copy, centre)
            elif a < 2:
                yield by(copies, stored)
            else:
                yield by(recurrence, every_box.conclusion[i][a - 2, b + 2], pde)
```

A cited point must come earlier in the loops: lexicographic in the binders,
outer domains first, and strict. An argument from the point above, toward a
bound, walks a bounded domain from the top down, and "earlier" then means
earlier in that reversed loop:

```python
@claim
def climb(
    p: Nat, H: Fn[Nat, Int], top: H[p] == 0, step: all(H[k] == H[k + 1] for k in Nat if k < p)
) -> all(H[k] == 0 for k in Nat if k <= p):
    for k in reversed(climb.conclusion.domain):
        if k == p:
            yield by(top)
        else:
            yield by(step[k], climb.conclusion[k + 1])
```

A claim with no `for` in its conclusion has no loop, and closes with
`return by(...)`, as `log_of_the_modulus` does in
[What lanky knows](known.md).

## Two runs of one body

Running or importing the file runs no proof: `python table.py` prints
nothing, and `pytest` samples the statement, never the proof. The body runs
only under `lanky check`, in two ways.

- **Natively**, at the check's draws, as plain Python. The values are exact,
  `Fraction`s and exact complex numbers, never floats.
  `compressed_taylor.conclusion.domain` gives the domain's first points, and
  a table over the naturals, such as `D` and `R`, is filled in from the
  hypotheses that define it. Each `assert`, and the conclusion at each point
  where its case closes, is checked at those values. A failure is reported
  at its line, with its numbers, and needs no Lean. The native run only
  tests: it never proves.
- **Traced**, on symbolic values, once per path through the body. The loop
  gives one symbolic point, with the domain's guard known, and Lean proves
  each step and each case. The conclusion over its points is a theorem of
  its own in Lean, and a cited earlier point is a call of it, with the
  measure lanky finds: an argument that gets smaller at every call, one that
  climbs toward a bound under `reversed(...)`, or a pair. `--show-lean`
  prints it.

With core Lean, the claim reads `proved`, and its row says how, on a line
of its own:

```console
$ uv run lanky check --table table.py
STATUS  EFFECTIVE  BY      WHERE       OWNER              STATEMENT
------  ---------  ------  ----------  -----------------  --------------------------------------------------------------------
proved  tested     lean    table.py:7  compressed_taylor  D : Fn[Nat, Nat, Int], R : Fn[Nat, Nat, Int]
                                                          | pde: forall a in Nat, b in Nat. D[a + 2, b] + D[a, b + 2] == 0
                                                          | stored: forall a in Nat, b in Nat where a < 2. R[a, b] == D[a, b]
                                                          | recurrence: forall a in Nat, b in Nat. R[a + 2, b] == -R[a, b + 2]
                                                          |- forall a in Nat, b in Nat. R[a, b] == D[a, b]
                                                          by its proof, table.py:16-20: induction on a, 2 cases, 2 steps
tested  tested     python  table.py:7  compressed_taylor  the term computes what the annotations compute

2 facts: 1 proved, 1 tested

WARNING compressed_taylor at table.py:7: hypotheses never satisfied in 4000 draws
  no oracle could show them inconsistent, so the claim may be vacuous
```

Without Lean the row reads `assumed`, since the property tester draws no
table over `Nat`, and a line under the table says what the native run did
instead:

```text
NOT CHECKED compressed_taylor at table.py:7: without Lean, its proof was not checked by Lean; it was run at 8 drawn values instead, and every step held.
```

`--steps` prints the proof's outline, a row per step at its Python line,
with the points lanky found for the facts cited by name:

```text
$ uv run lanky check --table --steps compressed_taylor table.py
...
STEPS compressed_taylor at table.py:7, as its proof says them:
  the claim, induction on a, 2 cases, 2 steps
  table.py:18  if a < 2:   R[a, b] == D[a, b]  by stored, at (a, b)
  table.py:20  otherwise:  R[a, b] == D[a, b]  by recurrence at (a - 2, b), the claim at (a - 2, b + 2) and pde at (a - 2, b)
```

`lanky check` refuses to run under `python -O`, which removes every
`assert`, and with them every step: *"lanky check reads each assert of a
written proof as a step, and python -O removes every assert; run it without
-O (and without PYTHONOPTIMIZE)"*. To run a proof by hand, in a REPL or
under pdb, call `compressed_taylor.run_proof(D=..., R=...)` with the tables.
Floats compare exactly there, so give it `Fraction`s.

## Leave a step open

Write `by(...)`, with three real dots, where you do not know the reason yet:

```python
        if a < 2:
            yield by(...)
```

The check says what has to be shown there, what is known, and a line to paste. It needs
no Lean for this:

```console
$ uv run lanky check table.py
compressed_taylor is not proved: its proof is left open at table.py:18.

LEFT OPEN at table.py:18, in compressed_taylor:

    yield by(...)

  It is to show, when a < 2 (table.py:17):
    R[a, b] == D[a, b]

  Known here:
    pde                                all(D[a + 2, b] + D[a, b + 2] == 0 for a in Nat for b in Nat)
    stored                             all(R[a, b] == D[a, b] for a in Nat for b in Nat if a < 2)
    recurrence                         all(R[a + 2, b] == -R[a, b + 2] for a in Nat for b in Nat)
    compressed_taylor.conclusion[...]  the conclusion, at a point the loop has filled in

  Paste this in its place. By sympy's algebra it is enough; check it again:
    yield by(stored[a, b])
```

The names on the left are the ones `by(...)` takes. An `assert ..., by(...)` is a step
left open in the same way, and a step asserted above it is listed with its line.

The line to paste is a suggestion, and Lean has not seen it. Lanky tries each hypothesis,
and the conclusion at each earlier point, alone; where none is enough it prints a line to
start from, which names the facts that speak of the same tables. SymPy (the `cas` extra)
does the algebra, so without it there is always a line to start from and never more.

**A proof with an open step never counts as a proof.** The command exits with status 1,
also where Lanky proved the claim alone, and the line then says that it holds *but the
proof written here is left open*. For a claim that is false, the check prints the input
that breaks it and no line to paste.

## When a step fails

Write the last case as a calculation, and drop a sign in the middle:

```python
        else:
            assert R[a, b] == -R[a - 2, b + 2] == D[a - 2, b + 2] == D[a, b], by(
                recurrence[a - 2, b], compressed_taylor.conclusion[a - 2, b + 2], pde[a - 2, b]
            )
            yield by()
```

The native run finds it before Lean is asked, with Lean or without:

```console
$ uv run lanky check --table table.py
...
UNPROVED compressed_taylor at table.py:7: a step of its proof is false.

  table.py:20    assert R[a, b] == -R[a - 2, b + 2] == D[a - 2, b + 2] == D[a, b], by(

  At a = 2, b = 0: the left side is 5, the right side -5.
```

A step can also be true and still not follow from what it cites. Cite the
conclusion one cell off, with each fact at its point:

```python
            yield by(recurrence[a - 2, b], compressed_taylor.conclusion[a - 2, b + 3], pde[a - 2, b])
```

Every step holds at the draws, so the native run passes it, and Lean does
not:

```console
$ uv run lanky check --table table.py
...
UNPROVED compressed_taylor at table.py:7: a step of its proof does not follow.

  table.py:20    yield by(recurrence[a - 2, b], compressed_taylor.conclusion[a - 2, b + 3], pde[a - 2, b])

  When a >= 2 (table.py:17), the step needs   R[a, b] == D[a, b]
    recurrence[a - 2, b]                       says   R[a, b] == -R[a - 2, b + 2]
    compressed_taylor.conclusion[a - 2, b + 3] says   R[a - 2, b + 3] == D[a - 2, b + 3]
    pde[a - 2, b]                              says   D[a, b] + D[a - 2, b + 2] == 0
  Left over:
      D[a - 2, b + 2] + R[a - 2, b + 3] - D[a - 2, b + 3] - R[a - 2, b + 2] == 0
  Fix: compressed_taylor.conclusion[a - 2, b + 2] makes the step follow (checked).
```

Python computes what is left over, from the facts at their points; Lean only
says that the step failed. The fix is the fact at another point, and
`(checked)` means Lean accepted the proof with it. Where no fact the step
cites works at any point, the report looks for one the proof can cite and
did not, a hypothesis, the conclusion at an earlier point or a claim the
proof cites elsewhere, and names it with the step as it would be written,
`Fix: yield by(...) (checked)`. And where nothing in the proof gets there,
it names the facts of `lanky.known` whose shape the step has, the term each
fits and its values there, as for a claim with no proof (see
[What lanky knows](known.md)):

```text
  No fact the proof cites gets there. What lanky knows of its shape:
    log_of_a_power rewrites log(x**n); here log(abs(alpha)**2), at x = abs(alpha), n = 2
    modulus_squared rewrites real(z*conj(z)); here real(alpha*conj(alpha)), at z = alpha
  Fix: cite one of them, after from lanky.known import log_of_a_power, modulus_squared; or split the step in two.
```

Where Lean is installed, lanky also reads each citation as it compiles the
proof, and names one that cannot apply before Lean is asked. A fact cited
where its condition does not hold is named, with the case:

```text
  table.py:20    yield by(stored[a, b], recurrence[a - 2, b], compressed_taylor.conclusion[a - 2, b + 2], pde[a - 2, b])

  stored[a, b] needs a < 2, and this case has a >= 2.
  Fix: cite stored in a case where a < 2, or split that case off first.
```

So is the conclusion cited below zero, here with the first case written `if
a < 1:`, which leaves `a = 1` to the recurrence:

```text
  table.py:20    yield by(recurrence, compressed_taylor.conclusion[a - 2, b + 2], pde)

  compressed_taylor.conclusion[a - 2, b + 2] is at a negative a when a = 1: split off a < 2 first.
  Fix: split off a < 2 first.
```

A broken proof fails the check, even for a claim lanky could prove alone.
Its row still reads `proved`, by lanky's own proof, and a `WARNING` line
says that your proof fails at its line and that lanky proved the claim
without it. The multipliers each step is closed with are kept, by the step,
beside the proof cache, so a check of a proof that has not changed runs no
sympy and sends Lean the same text; Lean checks them whatever they are.

## What lanky refuses

lanky refuses a proof it would have to guess at, at its line and before
Lean is asked, with the line to write:

- **A case with no closing line.** `continue`, a bare `return` or a path that
  just ends reads as "skipped":

  ```text
  UNPROVED compressed_taylor at table.py:7: a case of the proof has no closing line.

    table.py:18    continue

    when a < 2 (table.py:17), continue at line 18 ends the case with no closing line: close it with yield by() if it follows directly, or give its reasons, yield by(f, g)
    Fix: yield by().
  ```

- **A point the loop has not reached:**

  ```text
  UNPROVED compressed_taylor at table.py:7: the conclusion is cited where the loop has not reached.

    table.py:20    yield by(recurrence, compressed_taylor.conclusion[a + 1, b], pde)

    compressed_taylor.conclusion[a + 1, b] is not filled in yet when the loop is at (a, b)
    Fix: cite the conclusion at a point the loop has filled in, as compressed_taylor.conclusion[a - 1, b].
  ```

- **A part of the claim not addressed through its tree**, such as
  `compressed_taylor.domain`, `compressed_taylor[a, b]` or `.dom`:

  ```text
  UNPROVED compressed_taylor at table.py:7: the claim's tree is not used as lanky reads it.

    table.py:16    for a, b in compressed_taylor.domain:

    compressed_taylor.domain: a claim has no domain of its own; its conclusion has, addressed through the claim's tree as compressed_taylor.conclusion.domain
    Fix: compressed_taylor.conclusion.domain.
  ```

- **A claim that calls itself.** Recursion is not how lanky spells
  induction. Here `nicomachus` keeps `n` as a parameter, as lanky 0.5 had
  it, and calls itself at `n - 1`:

  ```text
  UNPROVED nicomachus at nicomachus.py:13: the claim calls itself in its own proof.

    nicomachus.py:19    return by(nicomachus(n - 1), gauss(n - 1))

    nicomachus(n - 1) at nicomachus.py:19 calls the claim in its own proof, and a claim does not call itself; to argue from an earlier case, put n in the conclusion's for, -> all(... for n in ...), and cite nicomachus.conclusion[n - 1]
    Fix: nicomachus.conclusion[n - 1].
  ```

  [A fact over a family](known.md#a-fact-over-a-family) has the claim with `n` in
  its conclusion's `for`.

- **`return` in a proof that loops.** `return by(...)` would end the loop at
  its first point, so each case of a loop closes with `yield by(...)`.
- **A condition cited in parentheses instead of brackets.** Brackets give a
  point of a condition's domain (`recurrence[a - 2, b]`), and parentheses give
  inputs to a claim:

  ```text
  UNPROVED compressed_taylor at table.py:7: the claim's tree is not used as lanky reads it.

    table.py:20    yield by(recurrence(a - 2, b), compressed_taylor.conclusion[a - 2, b + 2], pde)

    brackets give a point of a condition's domain, not recurrence(a - 2, b)
    Fix: recurrence[a - 2, b].
  ```
- **A claim with no goal**, which is a condition: *"a claim needs a goal;
  write the proposition it claims as the return annotation, as in `-> n + 0
  == n`. A named set of assumptions with no goal is a @condition"*.
