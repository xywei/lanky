# Can your claim fail?

A claim that holds can still say very little. It may be true of every function, so it
would also hold of one with a mistake in it. `lanky check --teeth` looks for such claims.
It makes small mistakes in your functions on purpose, and reports which claims notice.

## Try it

Put this in `energy.py`:

```python
from __future__ import annotations

from lanky import Fin, Fn, Nat, Real, claim, sum


def energy(u, n):
    """Half the sum of the squares of the first n values."""
    return sum(u[i] ** 2 for i in Fin[n]) / 2


@claim
def never_negative(n: Nat, u: Fn[Nat, Real]) -> energy(u, n) >= 0:
    """Energy is never below zero."""


@claim
def nothing_left(n: Nat, u: Fn[Nat, Real]) -> energy(u, n) - energy(u, n) == 0:
    """True, and true of any function."""
```

`lanky check energy.py` finds no counterexample to either claim. Now ask whether the
claims could fail at all:

```console
$ lanky check --teeth energy.py
energy.py: 7 of 7 small changes tried

  teeth       never_negative  rejected 2 of 7
  NO TEETH    nothing_left    rejected 0 of 7

A claim with no teeth also holds of a changed function:
  line 8, energy: an operator changed; nothing_left still passes
    - return sum(u[i] ** 2 for i in Fin[n]) / 2
    + return sum(u[i] ** 2 for i in Fin[n]) * 2

Survived, may be equivalent (5). No claim rejects:
  line 8, energy: an operator changed
    - return sum(u[i] ** 2 for i in Fin[n]) / 2
    + return sum(u[i] ** 2 for i in Fin[n]) * 2
  line 8, energy: a bound off by one
    - return sum(u[i] ** 2 for i in Fin[n]) / 2
    + return sum(u[i] ** 2 for i in Fin[n - 1]) / 2
  line 8, energy: a bound off by one
    - return sum(u[i] ** 2 for i in Fin[n]) / 2
    + return sum(u[i] ** 2 for i in Fin[n + 1]) / 2
  line 8, energy: off by one
    - return sum(u[i] ** 2 for i in Fin[n]) / 2
    + return sum(u[i] ** 2 for i in Fin[n]) / 3
  line 8, energy: off by one
    - return sum(u[i] ** 2 for i in Fin[n]) / 2
    + return sum(u[i] ** 2 for i in Fin[n]) / 1
```

`nothing_left` holds of every wrong `energy` too. Delete it, or say what you meant.
`never_negative` notices a wrong power, since a cube can be negative. It does not notice a
wrong divisor or a missing value, and the list at the end says so. One more claim closes
that gap, and rejects all seven changes:

```python
@claim
def one_more_value(n: Nat, u: Fn[Nat, Real]) -> (
    energy(u, n + 1) == energy(u, n) + u[n] ** 2 / 2
):
    """Each value adds half its square."""
```

## Read the report

| Line | What it says |
| --- | --- |
| `teeth` | The claim rejected at least one change. |
| `NO TEETH` | The claim held, or passed its tests, under every change it was checked under. |
| `unclear` | No change was rejected, and too few were tried or decided to say more. |
| `not judged` | The claim could not take part. The line gives the reason. |
| `Survived, may be equivalent` | No claim rejects this change. Either your claims leave it open, or it changes nothing that matters. |
| `Not counted` | The change did not reach any statement, or the file could not be checked under it. |

A change is **rejected** when Lanky finds a counterexample to the claim, or when a step of
the claim's written proof is false.

Some changes leave the meaning as it was. Adding the terms of a sum in another order is
one. Lanky leaves out a change that compiles to the same program, and does not count one
that leaves a claim's statement the same. It cannot recognise the rest, so read a survivor
as a question and not as a fault.

## What is changed

Only the plain functions of the file that a claim calls, directly or through another
function. The claim, its conditions and its proof stay as they are. So a claim that calls
no function of the file is not judged.

One change is made at a time: a number or a bound off by one, `+` for `-`, a term or a
factor dropped, a comparison changed, a guard removed or weakened, two indices or two
arguments swapped, `min` for `max`, or an update dropped.

## Choose how much to try

- `--budget N` tries at most `N` changes a file. The default is 24, spread over the
  functions and the kinds of change. The first line says how many there are.
- `--seed N` picks another selection. The same seed gives the same report.
- `-k NAME` keeps the claims whose name contains `NAME`.
- `--strict` exits with 1 when a claim has no teeth. Use it in a test run.
- `--json OUT` writes the report as data.

A change is given up after 20 seconds. Your file is not written to.

From Python:

```python
from lanky.teeth import check_teeth

report = check_teeth("energy.py", budget=50)
print([claim.name for claim in report.toothless])
```

## What it does not say

The report is about your claims and not about your functions. `teeth` means that the claim
can fail, not that it says everything you need. Lean is not asked, so a claim that only
Lean can decide is not judged. And the property tester draws a limited number of points,
so a change that matters at no point drawn survives.
