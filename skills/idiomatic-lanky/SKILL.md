---
name: idiomatic-lanky
description: State, check and prove mathematical claims in Python with Lanky. Use when writing or editing @claim or @condition code, running lanky check or lanky explain, reading a refuted, tested, decided, assumed or unproved result, writing a proof with assert, by(...) and yield, citing lanky.known, or getting a claim proved by Lean.
---

# Idiomatic Lanky

A claim is a Python function. Its parameters are the variables and the conditions. Its return annotation is what you claim. `lanky check` looks for numbers that break the claim, then asks for a proof, and says which of the two it has.

## The loop

Example: one explicit step of the heat equation replaces `u` by `u + r * (left - 2 * u + right)`. We want to say that it makes no new maximum. Save this as `heat.py`:

```python
from __future__ import annotations

from lanky import Real, claim


@claim
def no_new_maximum(left: Real, u: Real, right: Real, r: Real) -> (
    u + r * (left - 2 * u + right) <= max(left, u, right)
):
    """One explicit heat step makes no new maximum."""
```

```console
$ lanky check heat.py
no_new_maximum is false: it breaks at left = 1, u = -7/3, right = 2 and r = 4/3.
```

The command exits 1. Work the numbers out by hand before you change anything. Here `r` is too large: the time step has a limit, and the claim forgot it. That limit is part of the problem, so give it a name:

```python
from __future__ import annotations

from lanky import Real, claim, condition


@condition
def small_step(r: Real, stable: (0 <= r) & (r <= 1 / 2)):
    """The time step is small enough: r = dt / h**2 is at most one half."""


with small_step as (r, stable):

    @claim
    def no_new_maximum(left: Real, u: Real, right: Real) -> (
        u + r * (left - 2 * u + right) <= max(left, u, right)
    ):
        """One explicit heat step makes no new maximum."""
```

```console
$ lanky check heat.py
small_step can be met.
no_new_maximum is not proved: true at all 400 points tried here.
```

Now it exits 0. That is evidence, not a proof, and the line says so.

Does the claim have teeth? Break it on purpose. With `r <= 1` in the condition, the check has to fail:

```console
$ lanky check heat.py
small_step can be met.
no_new_maximum is false: it breaks at r = 1, left = 2, u = 1/2 and right = 7/2.
```

It does, so the condition is needed and the check can see when it is missing. Put it back.

## The rules

1. **State the claim first.** Write it as the problem says it, before you look for a proof. Read it aloud. If an engineer could not tell what it says, rewrite it.
2. **Check after every edit.** Change one thing, then run `lanky check FILE`. Add `--no-lean` for a quick answer, and `--only NAME` for one claim of a long file, with the claims it uses.
3. **Say which answer you need, and check for that one.** `lanky check` exits 1 when a claim is false, when a written proof fails, when a `by(...)` in it is left open, or when Lean shows that no input can meet the conditions. It exits 0 when a claim is only tested, or when nothing could settle it. So read the line of each claim. If the claim must be proved, done means `lanky check --strict FILE` exits 0 and names your claim. It also exits 0 on `nothing to check`, which is what a file says when the `@claim` line is missing. With `--only`, the other claims were not checked.
4. **Never buy a pass.** Do not weaken a claim, add a condition, write `cite=`, or leave `by(...)` in a proof to make the check quiet. A condition belongs in the claim only if the problem has it. If a claim stays open, leave it as it is, and report which goal is open, what the check said and what you tried.
5. **Show that the claim has teeth.** Break the formula, a coefficient or a condition on purpose. The check has to fail. If it still passes, the claim says too little: with `+ 1000` on the right side, `no_new_maximum` holds for every wrong scheme you will ever write.

   Lanky can do the breaking too. Put the formula in a plain function that the claim calls, as in `heat_step(left, u, right, r) <= max(left, u, right)`. Then `lanky check --teeth FILE` changes the function in small ways, and lists the changes each claim rejects. `NO TEETH` means the claim rejected none of them. A claim that calls no function of the file is `not judged`. [Can your claim fail?](https://github.com/xywei/lanky/blob/main/docs/teeth.md) reads the report.
6. **Do not say more than the check said.** `tested` is not proved. A claim about `Real` says nothing of rounding. A claim about a formula says nothing of the program that uses it.

## Read the answer

| The line says | Status with `--table` | What you have | `--strict` |
| --- | --- | --- | --- |
| `holds: Lean proved it.` | `proved` | A proof for every value. | passes |
| `holds: series decided it.` | `decided` | An exact method settled it for every value. `decided (heuristic)` marks a method with no guarantee, such as computer algebra. | fails |
| `is not proved: true at all 400 points tried here.` | `tested` | Evidence. Nothing broke it yet. | fails |
| `is taken from its source, not proved.` | `assumed (cited)` | The word of the source you named in `cite=`. | fails |
| `is not proved: no input tried here meets its conditions.` | `assumed` | Nothing. The conditions may contradict each other. | fails |
| `says nothing: no input meets its conditions.` | `proved (vacuous)` | Nothing. Lean showed that the conditions contradict each other. The check exits 1 even without `--strict`. | fails |
| `is not settled: ...` | `assumed`, or `tested` on top of a weaker claim | Nothing yet, or no more than the claim it rests on. | fails |
| `is false: it breaks at ...` | `refuted` | A counterexample. | fails |

`--strict` asks for Lean. Without Lean installed no claim of your own passes it, and `decided` does not pass it either. `lanky check --table FILE` shows every fact, who settled it, and what to install for more.

[Read a failed check](./failures.md) has the messages you will meet, and what to do about each.

## Write a claim

| You want | Write |
| --- | --- |
| A number, a whole number, an index below `n` | `x: Real`, `k: Nat` or `k: Int`, `i: Fin[n]` |
| A table or a sequence | `f: Fn[Fin[n], Real]`, read as `f[i]` |
| A condition | a named parameter: `positive: h > 0` |
| Two conditions in one | `(0 <= r) & (r <= 1 / 2)`, with the parentheses, or `0 <= r <= 1 / 2` |
| For every `i` | `all(f[i] >= 0 for i in Fin[n] if i > 2)` |
| There is an `i` | `any(f[i] == 0 for i in Fin[n])` |
| A sum | `sum(f[i] for i in Fin[n])` |
| Conditions that several claims share | `@condition`, then `with name as (...):` |

The names come from `lanky` and `lanky.prelude`. The first line of the file is `from __future__ import annotations`. In an annotation write `&`, `|` and `~`, not `and`, `or` and `not`.

Call a claim at your own numbers to try it: `no_new_maximum(r=0.5, left=1, u=0, right=2)` answers `True` or `False`.

## Write a proof

Try the check without a proof first. Lean closes many claims alone. When it does not, or when a proof helps the reader, write the proof as the body of the claim. Save this as `offsets.py`:

```python
from __future__ import annotations

from lanky import by, claim
from lanky.prelude import Fin, Fn, Int, Nat


@claim
def offsets_not_negative(
    n: Nat,
    count: Fn[Fin[n], Nat],
    offset: Fn[Fin[n + 1], Int],
    start: offset[0] == 0,
    step: all(offset[r + 1] == offset[r] + count[r] for r in Fin[n]),
) -> all(offset[r] >= 0 for r in Fin[n + 1]):
    """The row offsets of a sparse matrix are never negative."""
    for r in offsets_not_negative.conclusion.domain:
        if r == 0:
            yield by(start)
        else:
            yield by(step[r - 1], offsets_not_negative.conclusion[r - 1])
```

Read it aloud: for each row `r`, in order. At the first row, by `start`. Otherwise, by the step from the row before, and the claim at the row before. That is induction, written as the loop that fills in a table.

With Lean installed:

```console
$ lanky check --strict offsets.py
offsets_not_negative holds: Lean proved it.
```

| You write | It means |
| --- | --- |
| `assert x == y, by(fact)` | A step. It is known from there on. |
| `assert a == b == c, by(f, g)` | A calculation, one link at a time. |
| `yield by(f, g)` | This case of the loop is closed. |
| `return by(f, g)` | The claim is closed. Use it where the proof has no loop. |
| `by()` | It follows directly. |
| `step[r - 1]` | A condition at a point: square brackets. |
| `gauss(n - 1)` | Another claim at inputs: round brackets. |
| `name.conclusion[r - 1]` | The claim itself at an earlier point. |

- Every case ends with a closing line.
- Not sure what to cite? Write `by(...)`, with the three dots. The check then prints the goal at that line, the facts you have, and often a line to start from. It exits 1 until you fill the dots in, even if Lean proves the claim by itself.
- A claim never calls itself. A variable you argue along, such as `r` here, belongs in the `for` of the conclusion.
- Common facts are in `lanky.known`, such as `exp_of_a_sum`. Import the one you need and name it in `by(...)`.
- `lanky check --steps FILE` prints the proof step by step, and the point at which each fact was used.

Without Lean, `lanky check` runs the proof at drawn numbers and reports a step that is false there. It cannot tell whether a true step follows from the facts it names.

[Write a proof](https://github.com/xywei/lanky/blob/main/docs/proofs.md) has the whole notation, and [What Lanky knows](https://github.com/xywei/lanky/blob/main/docs/known.md) the library. [Setup](https://github.com/xywei/lanky/blob/main/docs/setup.md#set-up-lean-and-mathlib) says how to install Lean, and Mathlib, which claims about real numbers and sums need.

## Stop when you see yourself doing this

- **Adding a condition because the counterexample went away.** Say first why the problem has that condition. Then give it a name and a docstring.
- **Changing the claim until it passes.** Go back to what the problem says. A false claim is a result: report the counterexample.
- **Calling `tested` a proof**, in a docstring, a commit message or a reply.
- **Citing a source for something you could not prove.** `cite=` is for a result from the literature that you looked up.
- **Hiding a formula in a helper that looks up a table or asks `if` about a variable.** Lanky reads annotations with symbols in them. Write the cases as conditions, or put the condition in the `if` of the `for`.
- **Writing a proof that restates the claim.** Name the facts that make it true.
