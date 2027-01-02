# Quickstart

You write a statement as a Python function. Lanky tells you whether it holds,
and how it knows. In one sitting you will write a claim, watch it fail, fix it,
and read a proof written in Python. You need Python 3.12 or newer and one
package:

```sh
python -m pip install lanky
```

Every output below was copied from a terminal. The test suite writes the files
from the snippets on this page and compares what Lanky prints with the blocks
shown. Every claim file starts with `from __future__ import annotations` (keep
it at the top across Python 3.12–3.14, including Python 3.14's PEP 649); if you
run Ruff or Pyright on your claim files, see
[Read a claim file](setup.md#read-a-claim-file) for a copy-pasteable
`pyproject.toml` snippet.

## Red, then green

One step of the upwind scheme for `u_t + c u_x = 0` moves each value toward
its upwind neighbour by the Courant number `nu`, which is `c * dt / h`. Put
this in `upwind_step.py`:

```python
from __future__ import annotations

from lanky import claim, condition
from lanky.prelude import Real


@condition
def cfl(nu: Real, stable: (0 <= nu) & (nu <= 1)):
    """The CFL condition: the Courant number is between 0 and 1."""


@claim
def upwind_bounded() -> all(
    abs(u0 - nu * (u0 - u1)) <= max(abs(u0), abs(u1))
    for nu in Real for u0 in Real for u1 in Real
):
    """One upwind step does not grow the solution."""
```

`cfl` is a condition: a typed variable, a named condition on it and a
docstring, with no goal and no body. `upwind_bounded` is a claim with no
proof. It says that one step is never larger than the larger of the two
values it mixes, whatever the Courant number. That is false, and the check
shows where. (`lanky check` alone prints one plain line for each claim. This
page asks for the table, which says more.)

```console
$ lanky check --table upwind_step.py
STATUS   BY             WHERE              OWNER           STATEMENT
-------  -------------  -----------------  --------------  ------------------------------------------------------------------------------------------
tested   property-test  upwind_step.py:7   cfl             can hold: nu : Real | nu >= 0 and nu <= 1
refuted  property-test  upwind_step.py:12  upwind_bounded  forall nu in Real, u0 in Real, u1 in Real. abs(u0 - nu*(u0 - u1)) <= max(abs(u0), abs(u1))
tested   python         upwind_step.py:12  upwind_bounded  the term computes what the annotations compute

3 facts: 1 refuted, 2 tested

REFUTED upwind_bounded at upwind_step.py:12: forall nu in Real, u0 in Real, u1 in Real. abs(u0 - nu*(u0 - u1)) <= max(abs(u0), abs(u1))
  counterexample: {'nu': Fraction(-7, 3), 'u0': Fraction(2, 1), 'u1': Fraction(1, 4)}
  the goal is false at this assignment
  The condition cfl in this file excludes every failing draw: put the claim under with cfl as (nu, stable).
```

The claim is red, as a failing test is, and `lanky check` exits 1. At
`nu = -7/3` the step runs against the wind and the value grows. The last
line is the one to read. Lanky tried each `@condition` in the file on the
draws that failed: `cfl` is false at every one of them, and true at a draw
that passed. So put the claim under it, as the line says, and take `nu` out
of the claim's own `for`, since the condition binds it now:

```python
with cfl as (nu, stable):

    @claim
    def upwind_bounded() -> all(
        abs(u0 - nu * (u0 - u1)) <= max(abs(u0), abs(u1)) for u0 in Real for u1 in Real
    ):
        """One upwind step does not grow the solution."""
```

```console
$ lanky check --table upwind_step.py
STATUS  BY             WHERE              OWNER           STATEMENT
------  -------------  -----------------  --------------  --------------------------------------------------------------------------------------------------
tested  property-test  upwind_step.py:7   cfl             can hold: nu : Real | nu >= 0 and nu <= 1
tested  property-test  upwind_step.py:14  upwind_bounded  under cfl (stable): forall u0 in Real, u1 in Real. abs(u0 - nu*(u0 - u1)) <= max(abs(u0), abs(u1))
tested  python         upwind_step.py:14  upwind_bounded  the term computes what the annotations compute

3 facts: 3 tested
```

Read it aloud: *"Assume the CFL condition: nu is between 0 and 1. Then one
upwind step is never larger than the larger of the two values."* The claim
is green: it held at every draw, and `lanky check` exits 0. (The lines that
start with `WITHOUT` are left out here; the next section says what they are.)

That is the whole loop. A claim that fails at its draws is a red test, with
the values that fail it, and Lanky names any condition in the file that rules
those values out. Adding the condition makes the claim green.

## Read the answer

The first column says how strong the evidence is, and `BY` says who gave it.

| Status | What it means |
| --- | --- |
| `tested` | It held at every value tried. This is evidence, not a proof. |
| `decided` | An algorithm settled it. `decided (heuristic)` marks one with no guarantee, such as computer algebra. |
| `proved` | Lean, a proof checker, accepted a proof for every value. |
| `assumed` | Nothing established it. `assumed (cited)` names the source you gave. |
| `refuted` | It is false, and the values that break it are printed below the table. |

When a fact is worth less than its own status, because it rests on something
weaker, an `EFFECTIVE` column says what it is worth.

Each claim has a second row, *the term computes what the annotations compute*.
Lanky reads your annotations into a formula and checks the formula. The second
row says that the formula and your Python gave the same results at the values
tried. The first row of the file, *can hold*, says that some values satisfy the
condition, so the claims under it are about something.

Below the table, lines such as `WITHOUT LEAN` and `WITHOUT MATHLIB` say what a
stronger checker would need. You can ignore them until you want a proof.
[Check a file and read the result](check.md) explains the rest of the output.

## Ask at numbers, and in your tests

Conditions and claims are functions you can call. In the directory that holds
`upwind_step.py`:

```pycon
>>> from upwind_step import cfl
>>> cfl(nu=0.5)
True
>>> cfl(nu=3)
False
```

If you use pytest, each claim is also a test. Lanky brings the plugin:

```console
$ python -m pytest -q upwind_step.py
.                                                                        [100%]
1 passed in 0.19s
```

## Clone the examples

The rest of this page, and the other pages, use files from the repository. You
need [uv](https://docs.astral.sh/uv/):

```sh
git clone https://github.com/xywei/lanky.git
cd lanky
uv sync --group dev              # add --extra lean for the Lean oracle, --extra cas for the CAS one
uv pip install sumpy             # only for the examples that check sumpy's own code
```

The [index of examples](../examples/README.md) lists them from the easiest on,
and says which ones need sumpy.

## Read a proof written in Python

Checking more values never becomes a proof. A proof is the body of the claim,
written with `for`, `if` and `assert`. This one is in `examples/nicomachus.py`:
the sum of the first cubes is the square of the sum of the first numbers.

```python
@claim
def nicomachus() -> all(
    sum(i**3 for i in Fin[n + 1]) == sum(i for i in Fin[n + 1]) ** 2 for n in Nat
):
    """The sum of the first cubes is the square of the sum of the first numbers."""
    for n in nicomachus.conclusion.domain:
        if n == 0:
            yield by()
        else:
            assert (
                sum(i**3 for i in Fin[n + 1])
                == sum(i**3 for i in Fin[n]) + n**3
                == sum(i for i in Fin[n]) ** 2 + n**3
                == (sum(i for i in Fin[n]) + n) ** 2
                == sum(i for i in Fin[n + 1]) ** 2
            ), by(one_more_term, nicomachus.conclusion[n - 1], gauss(n - 1))
            yield by()
```

`Fin[n]` is the range 0 to n - 1. Read it aloud: *"For each n, in order. At
n = 0, it follows directly. Otherwise, take the last term off the sum, use the
claim at n - 1, and use Gauss's sum for n - 1."* `one_more_term` is a fact that
ships with Lanky, and `gauss` is a claim in the same file.

Lanky runs the steps at drawn values even when Lean is not installed. Change
`n**3` to `n**2` in the second line of the chain, and it finds the bad step:

```console
$ uv run lanky check --table examples/nicomachus.py
...
UNPROVED nicomachus at nicomachus.py:65: a step of its proof is false.

  nicomachus.py:74    assert (

  At n = 2: the left side is 9, the right side 5.
```

With Lean and its mathematics library Mathlib installed, the unchanged file reads `proved`
for all three of its claims. [Setup](setup.md#set-up-lean-and-mathlib) has the
commands; Mathlib takes about 7 GB of disk. [Write a proof](proofs.md) teaches
the rest of the notation.

## Where to go next

| Page | What is in it |
| --- | --- |
| [API cheatsheet & runnable recipes](cheatsheet.md) | Quick decision table, copy-pasteable recipes (`TermIR`, `Interval`, cancellation synthesis, `FloatFormatCert`, `ErrorBudgetCert`, Lean replay, interop, `ProofStatus` lattice, `ScheduleOrderObligation`, stateful `RankInvarianceObligation`), and trust boundary at a glance. |
| [Trust boundary & Lean proof replay](trust-boundary.md) | De Bruijn / LCF trust layers, absorbing-`REFUTED` lattice, sealed `LeanProofWitness`, and `core-rat` / `mathlib-real` replay. |
| [Counterexample diagnosis & cancellation synthesis](diagnose.md) | Boundary fuzzing, delta shrinking, arithmetic safety, `CancellationAudit`, and `synthesize_safe_piecewise` (`GuardedIf`/`GuardedBranch`). |
| [Proof-carrying E-graph engine](egraph.md) | Equality saturation, `RING_RULES` / `HORNER_RULES` / `FMA_RULES` / `CANCELLATION_RULES` / `RECURRENCE_RULES`, and replayable rewrite proofs. |
| [Symbolic calculus & Taylor expansion](calculus.md) | Exact symbolic `diff`, `grad`, `jacobian`, `hessian`, `laplacian`, multivariate `taylor_expand`, and E-graph/Lean identity verification. |
| [HPC indexing, octrees & distributed invariants](hpc.md) | Core-Lean HPC lemmas, `certify_csr_disjoint_writes`, `ScheduleOrderObligation`, and stateful `RankInvarianceObligation`. |
| [Check a file and read the result](check.md) | Every word `lanky check` prints, how a statement's arithmetic is read, and how your annotations are checked. |
| [Can your claim fail?](teeth.md) | `lanky check --teeth`: change the functions a claim is about, and see whether it notices. |
| [Name a condition](conditions.md) | `@condition`, and what `with` can assume. |
| [Write a proof](proofs.md) | The whole notation on one card, what a failing step prints, and what Lanky refuses. |
| [What Lanky knows](known.md) | The facts that ship with Lanky, and how a proof cites them. |
| [Proofs checked by Lean](lean.md) | What is recorded of a proof, Mathlib setup, and three worked cases from numerical codes. |
| [Decide an identity with computer algebra](computer-algebra.md) | Polynomials, which Lanky settles alone, and what SymPy can add. |
| [Take a result on a citation](citations.md) | Results from the literature, and a derivation checked against them. |
| [Unusual claims](unusual-claims.md) | False, empty and misspelt claims, and what Lanky says to each. |
| [Installation and optional tools](setup.md) | Extras, Lean, Mathlib, flags and environment variables. |
| [Evidence supplied by plugins](plugin-evidence.md) | Add a checker of your own. |
| [Where things are](source-map.md) | A map of the source. |

### Moved sections

This page used to hold all of the above. Old links to its sections land here.

- <a id="the-file"></a>[The file](check.md#the-file), <a id="run-it-as-a-program"></a>[Run it as a program](check.md#run-it-as-a-program), <a id="run-it-as-a-test-suite"></a>[Run it as a test suite](check.md#run-it-as-a-test-suite), <a id="check-it"></a>[Check it](check.md#check-it), <a id="one-reading-of-arithmetic"></a>[One reading of arithmetic](check.md#one-reading-of-arithmetic), <a id="check-the-reading"></a>[Check the reading](check.md#check-the-reading)
- <a id="name-a-condition"></a>[Name a condition](conditions.md), <a id="what-with-does"></a>[What `with` does](conditions.md#what-with-does), <a id="three-things-to-assume"></a>[Three things to assume](conditions.md#three-things-to-assume), <a id="two-claims-under-one-condition"></a>[Two claims under one condition](conditions.md#two-claims-under-one-condition), <a id="a-condition-in-the-schemes-own-variables"></a>[A condition in the scheme's own variables](conditions.md#a-condition-in-the-schemes-own-variables)
- <a id="take-a-result-on-a-citation"></a>[Take a result on a citation](citations.md), <a id="check-a-derivation-against-what-it-rests-on"></a>[Check a derivation against what it rests on](citations.md#check-a-derivation-against-what-it-rests-on)
- <a id="decide-an-identity-with-a-computer-algebra-system"></a>[Decide an identity with a computer algebra system](computer-algebra.md)
- <a id="read-the-provenance"></a>[Read the provenance](lean.md#read-the-provenance), <a id="prove-it-with-mathlib"></a>[Prove it with Mathlib](lean.md#prove-it-with-mathlib), <a id="a-claim-for-every-order"></a>[A claim for every order](lean.md#a-claim-for-every-order), <a id="exchange-finite-sums"></a>[Exchange finite sums](lean.md#exchange-finite-sums), <a id="a-claim-from-an-order-on"></a>[A claim from an order on](lean.md#a-claim-from-an-order-on), <a id="the-proof-lanky-found"></a>[The proof lanky found](lean.md#the-proof-lanky-found)
- <a id="write-a-proof"></a>[Write a proof](proofs.md), <a id="the-whole-language-on-one-card"></a>[The whole language, on one card](proofs.md#the-whole-language-on-one-card), <a id="a-proof-is-a-loop-that-fills-in-a-table"></a>[A proof is a loop that fills in a table](proofs.md#a-proof-is-a-loop-that-fills-in-a-table), <a id="two-runs-of-one-body"></a>[Two runs of one body](proofs.md#two-runs-of-one-body), <a id="when-a-step-fails"></a>[When a step fails](proofs.md#when-a-step-fails), <a id="what-lanky-refuses"></a>[What lanky refuses](proofs.md#what-lanky-refuses)
- <a id="what-lanky-knows"></a>[What lanky knows](known.md), <a id="a-fact-over-a-family"></a>[A fact over a family](known.md#a-fact-over-a-family)
- <a id="what-to-try-next"></a>[What to try next](unusual-claims.md)
- <a id="where-things-are"></a>[Where things are](source-map.md)
