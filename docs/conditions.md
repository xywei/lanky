# Name a condition

Results often share their conditions, and engineers give those conditions a
name: the CFL condition, an expansion point that is not zero, a conforming
mesh. lanky has a word for one, `@condition`. It is stated once, and the
claims that hold under it are written in a `with` block. The
[quickstart](quickstart.md#red-then-green) finds one the way you fix a
failing test: red, then green. This page has the rest: what `with` does, the
three things it can assume, and two worked examples.

## What `with` does

- `with cfl as (nu, stable):` binds every name in `cfl`'s signature, in
  order: its variables and its named conditions. Another count, or another
  name, is refused, and the message shows the signature.
- Every claim defined in the block holds under the condition. Its statement
  is the condition's variables and conditions, then its own, and its row in
  the ledger says so first: `under cfl (stable): ...`. A row that cites the
  claim says `under cfl`.
- The condition has a row of its own, `can hold: ...`, which checks by draws
  that its conditions can hold at all. A condition is assumed, not claimed,
  so this row is never `proved`. A condition that can never hold is
  `vacuous`, and fails the check.
- A `with` block is not a Python scope. The claims in it keep their
  module-level names, and are cited, called and tested by those names.
- A claim in the block that declares a bound name as its own parameter is
  refused. So is a claim after the block that still uses one: `nu belongs to
  cfl; use it inside with cfl as (nu, stable):`.
- Several conditions compose: in one `with` statement, `with cfl as (...),
  mesh as (...):`, or in Python's parenthesized form over several lines, or
  one `with` inside another. A variable that two conditions both declare,
  with one sort, is one variable.
- When a condition has many parameters, `@claim(under=cfl)` — or
  `@claim(under=(cfl, mesh))` for several — puts a claim under those
  conditions without repeating the `as (...)` tuple or indenting the
  definition. Every bound variable and named condition is injected into the
  claim's annotations and proof body (under `from __future__ import
  annotations`), and `under=` accepts a `@condition`, another claim's
  `.conditions`, or a whole `@claim`, just like `with`.

## Three things to assume

`with` assumes one of three things:

| You write | It assumes |
|---|---|
| `with cfl as (nu, stable):` | a condition |
| `with between.conditions as (u0, u1, rising):` | another claim's conditions, without its goal |
| `with between as (u0, u1, rising):` | a whole claim, its goal included |

Put this in `between.py`:

```python
from __future__ import annotations

from lanky import claim, condition
from lanky.prelude import Real


@condition
def cfl(nu: Real, stable: (0 <= nu) & (nu <= 1)):
    """The CFL condition: the Courant number is between 0 and 1."""


with cfl as (nu, stable):

    @claim
    def between(u0: Real, u1: Real, rising: u0 <= u1) -> (
        (u0 <= u0 - nu * (u0 - u1)) & (u0 - nu * (u0 - u1) <= u1)
    ):
        """With u0 <= u1, one upwind step lands between them."""


with cfl as (nu, stable), between.conditions as (u0, u1, rising):

    @claim
    def no_overshoot() -> u0 - nu * (u0 - u1) <= u1:
        """Under the same conditions, the step does not pass its upwind neighbour."""


with cfl as (nu, stable), between as (u0, u1, rising):

    @claim
    def bounded() -> abs(u0 - nu * (u0 - u1)) <= max(abs(u0), abs(u1)):
        """Given that it lands between them, the step is no larger than either."""
```

```console
$ uv run lanky check --table between.py
STATUS  BY             WHERE          OWNER         STATEMENT
------  -------------  -------------  ------------  ----------------------------------------------------------------------------
tested  property-test  between.py:7   cfl           can hold: nu : Real | nu >= 0 and nu <= 1
tested  property-test  between.py:14  between       under cfl (stable): u0 : Real, u1 : Real
                                                    | rising: u0 <= u1
                                                    |- u0 <= u0 - nu*(u0 - u1) and u0 - nu*(u0 - u1) <= u1
tested  python         between.py:14  between       the term computes what the annotations compute
tested  property-test  between.py:23  no_overshoot  under cfl (stable), between.conditions (rising): u0 - nu*(u0 - u1) <= u1
tested  python         between.py:23  no_overshoot  the term computes what the annotations compute
tested  property-test  between.py:30  bounded       under cfl (stable), between: abs(u0 - nu*(u0 - u1)) <= max(abs(u0), abs(u1))
tested  python         between.py:30  bounded       the term computes what the annotations compute

7 facts: 7 tested
```

- `no_overshoot` holds under the same conditions as `between`: `between`'s
  own `rising`, and `cfl`, which `between` holds under. Its `with` names
  `cfl` too, because `between`'s conditions only make sense where `cfl` is
  in force. Leave `cfl` out and lanky refuses the block, with the line to
  write: *"with between.conditions as (u0, u1, rising): assumes between,
  which holds under cfl, and cfl is not in force here; write with cfl as
  (nu, stable), between.conditions as (u0, u1, rising):"*.
- `bounded` assumes `between` whole, its goal included, so a proof of
  `bounded` can cite `between` by name. A claim built on another rests on
  it: its row reads `under ... between`, and it is worth no more than
  `between` is. Nothing built on an unproved claim passes for proved.

## Two claims under one condition

In loopty's `examples/layer_potential.py`, the series of a logarithm and of
a reciprocal share their expansion point `alpha`, which must not be zero.
That is a condition, and both claims hold under it:

```python
@condition
def away_from_zero(alpha: Complex, beta: Complex, nonzero: alpha != 0):
    """The expansion point alpha is not zero."""


with away_from_zero as (alpha, beta, nonzero):

    @claim
    def line_taylor(
        a: Fn[Nat, Complex],
        first_term: alpha * a[1] == beta,
        ode: all((n + 1) * alpha * a[n + 1] + n * beta * a[n] == 0 for n in Nat if n >= 1),
    ) -> all(a[n] == coefficient(-beta / alpha, n) for n in Nat if n >= 1):
        """The Taylor coefficients of log(alpha + tau * beta), from the ODE they satisfy."""
        for n in line_taylor.conclusion.domain:
            if n == 1:
                yield by(first_term)
            else:
                assert a[n] == (n - 1) / n * (-beta / alpha) * a[n - 1], by(ode[n - 1])
                yield by(line_taylor.conclusion[n - 1])

    @claim
    def reciprocal_taylor(
        b: Fn[Nat, Complex],
        first_term: b[0] == 1,
        ode: all(alpha * b[n + 1] + beta * b[n] == 0 for n in Nat),
    ) -> all(b[n] == (-beta / alpha) ** n for n in Nat):
        """The Taylor coefficients of alpha / (alpha + tau * beta)."""
        for n in reciprocal_taylor.conclusion.domain:
            if n == 0:
                yield by(first_term)
            else:
                assert b[n] == (-beta / alpha) * b[n - 1], by(ode[n - 1])
                yield by(reciprocal_taylor.conclusion[n - 1])
```

Read aloud: *"Assume alpha is not zero. line_taylor: for each n, in order.
At n = 1, by the first term. Otherwise the ODE at n − 1 gives a[n] from
a[n − 1], and it holds by line_taylor at n − 1."* `coefficient(r, n)` is a
helper in the file, `-(r ** n) / n`. The bodies are proofs, which
[Write a proof](proofs.md) explains. Put in a file of their own,
`taylor.py`, with the imports and the helper, and checked with Mathlib, each
row names the condition first, and its last line says how the proof went:

```text
proved  tested     lean           taylor.py:19  line_taylor        under away_from_zero (nonzero): a : Fn[Nat, Complex]
                                                                   | first_term: alpha*a[1] == beta
                                                                   | ode: forall n in Nat where n >= 1. (n + 1)*alpha*a[n + 1] + n*beta*a[n] == 0
                                                                   |- forall n in Nat where n >= 1. a[n] == -(-beta / alpha)**n / n
                                                                   by its proof, taylor.py:26-31: induction on n, 2 cases, 3 steps
...
proved  tested     lean           taylor.py:33  reciprocal_taylor  under away_from_zero (nonzero): b : Fn[Nat, Complex]
                                                                   | first_term: b[0] == 1
                                                                   | ode: forall n in Nat. alpha*b[n + 1] + beta*b[n] == 0
                                                                   |- forall n in Nat. b[n] == (-beta / alpha)**n
                                                                   by its proof, taylor.py:40-45: induction on n, 2 cases, 3 steps
```

A claim elsewhere that cites `line_taylor` reads `under away_from_zero`, so
the condition is never lost on the way.

## A condition in the scheme's own variables

`examples/upwind.py` states the CFL condition in the scheme's own variables,
the wave speed `c`, the time step `dt` and the mesh width `h`, and claims two
things under it:

```python
@condition
def cfl(
    c: Real,
    dt: Real,
    h: Real,
    forward: c >= 0,
    positive: (dt > 0) & (h > 0),
    stable: c * dt <= h,
):
    """The CFL condition of the upwind scheme for u_t + c u_x = 0, with c >= 0."""


with cfl as (c, dt, h, forward, positive, stable):

    @claim
    def courant() -> c * dt / h <= 1:
        """Under the CFL condition, the Courant number is at most one."""

    @claim
    def no_new_extremum(u_left: Real, u: Real, rising: u_left <= u) -> (
        (u_left <= u - c * dt / h * (u - u_left)) & (u - c * dt / h * (u - u_left) <= u)
    ):
        """An upwind step keeps each value between its old value and its upwind neighbour."""


@claim
def courant_number(ok: cfl(c, dt, h)) -> 0 <= c * dt / h:
    """Wherever the CFL condition holds, the Courant number is not negative either."""
```

Read it aloud: *"The CFL condition is c, dt and h with c not negative, dt
and h positive, and c dt at most h. Under it, the Courant number is at most
one, and an upwind step makes no new extremum."*

Parentheses give a claim or a condition for inputs. Called at numbers, a
condition says whether it holds, and so does a claim. A claim under a
condition takes the condition's variables like its own: with `dt` and `h`
the fractions `1/10` and `1/5`, `courant(c=1, dt=dt, h=h)` is `True`. Where
one of its conditions fails, the question does not apply, and the call says
so instead of answering: `courant(c=3, dt=dt, h=h)` raises
`lanky.ConditionNotMet`, *"courant does not apply at these values: its
condition stable of cfl, c*dt <= h, fails there"*. Calling a claim never
runs its proof. In an annotation, a condition called at symbolic values is
the proposition, as `ok: cfl(c, dt, h)` is in `courant_number`, where it
also gives `c`, `dt` and `h` their sorts.

```console
$ uv run python examples/upwind.py
cfl(c=1, dt=1/10, h=1/5) = True
cfl(c=3, dt=1/10, h=1/5) = False
courant at them: True
no_new_extremum at u_left = 0, u = 1: True
```

The ledger names the condition before each claim's own variables and
hypotheses, as the file does:

```console
$ uv run lanky check --table examples/upwind.py
STATUS  BY             WHERE         OWNER            STATEMENT
------  -------------  ------------  ---------------  -----------------------------------------------------------------------------
tested  property-test  upwind.py:33  cfl              can hold: c : Real, dt : Real, h : Real | c >= 0, dt > 0 and h > 0, c*dt <= h
tested  property-test  upwind.py:47  courant          under cfl (forward, positive, stable): c*dt / h <= 1
tested  python         upwind.py:47  courant          the term computes what the annotations compute
tested  property-test  upwind.py:51  no_new_extremum  under cfl (forward, positive, stable): u_left : Real, u : Real
                                                      | rising: u_left <= u
                                                      |- u_left <= u - c*dt / h*(u - u_left) and u - c*dt / h*(u - u_left) <= u
tested  python         upwind.py:51  no_new_extremum  the term computes what the annotations compute
tested  property-test  upwind.py:58  courant_number   c : Real, dt : Real, h : Real | cfl(c, dt, h) |- c*dt / h >= 0
tested  python         upwind.py:58  courant_number   the term computes what the annotations compute

7 facts: 7 tested
```

In `courant_number`, `cfl(c, dt, h)` is printed as it is written. The
property tester draws the condition's variables with each claim's own, and
satisfies the condition's conditions as it satisfies a claim's hypotheses;
the check of each claim's reading runs the condition's annotations again at
the same draws. A first version of `cfl` had no `positive: dt > 0`, and the
tester refuted `no_new_extremum` at `dt = -7/3`: a step back in time is no
upwind step. Lean, with Mathlib, is handed each claim with the condition's
conditions as hypotheses, and a written proof cites them by name, `stable`
or `positive`, as it cites its own.

## When Lean finds no proof

The quickstart's `upwind_bounded` holds at every draw under `cfl`, and that is
not a proof. With Mathlib, lanky's strategies find no proof alone, and say what
might help:

```text
NOT PROVED upwind_bounded at upwind_step.py:14: under cfl (stable): forall u0 in Real, u1 in Real. abs(u0 - nu*(u0 - u1)) <= max(abs(u0), abs(u1))
  Lean found no proof alone. What lanky knows of its shape:
    abs_of_negative rewrites abs(x); here abs(u0 - nu*(u0 - u1)), at x = u0 - nu*(u0 - u1)
    abs_of_positive rewrites abs(x); here abs(u0 - nu*(u0 - u1)), at x = u0 - nu*(u0 - u1)
    triangle_inequality bounds abs(x + y) from above; here abs(u0 - nu*(u0 - u1)), at x = u0, y = -nu*(u0 - u1)
  A proof cites them by name: from lanky.known import abs_of_negative, abs_of_positive, triangle_inequality
```

A written proof starts from there ([Write a proof](proofs.md)).
