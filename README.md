# Lanky

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25635111.svg)](https://doi.org/10.5281/zenodo.25635111)

Write mathematical claims as Python functions, run them on concrete inputs, and
check them with property testing, exact polynomial/series decision procedures,
proof-carrying E-graph rewrites, or Lean 4—with every result labeled by the
exact strength of evidence.

For a small angle, `sin(x)` is close to `x`. How close? Save this as `angle.py`:

```python
from __future__ import annotations

from lanky import Real, claim, sin


@claim
def small_angle(x: Real, small: -0.1 <= x <= 0.1) -> abs(sin(x) - x) <= 0.0002:
    """For a small angle, sin x is close to x."""
```

```console
$ lanky check angle.py
small_angle holds: series decided it.
```

That is for every real number in the interval, not only for the ones tried.

## Install

You need Python 3.12 or newer.

```sh
python -m pip install lanky
```

## Write a statement

A statement is a function. Lanky tells you whether it holds, how strong the
evidence is, and, when it fails, which numbers break it.

Moving a wave across a mesh with the upwind scheme is safe only if the time step
is short enough: the CFL condition. Name the condition, and say what holds
under it. Save this as `upwind.py`:

```python
from __future__ import annotations

from lanky import Real, claim, condition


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
    def no_new_extremum(u_left: Real, u: Real, rising: u_left <= u) -> (
        (u_left <= u - c * dt / h * (u - u_left)) & (u - c * dt / h * (u - u_left) <= u)
    ):
        """An upwind step keeps each value between its old value and its upwind neighbour."""
```

The parameters are the variables and the assumptions. The return annotation is
what you claim.

The first line, `from __future__ import annotations`, belongs at the top of every
file with claims. It leaves the annotations for Lanky to read across Python 3.12–3.14
(including Python 3.14's deferred PEP 649 annotations).

Static linters such as Ruff report `F821` (undefined name) on symbolic variables in
annotations. Add a per-file ignore in `pyproject.toml` (see
[Setup](https://github.com/xywei/lanky/blob/main/docs/setup.md#read-a-claim-file)
for Pyright settings and the `dims(...)` alternative):

```toml
[tool.ruff.lint.per-file-ignores]
"claims/**/*.py" = ["F821"]
```

## Run it

Start Python in the same directory, and ask at numbers of your own:

```pycon
>>> from upwind import cfl, no_new_extremum
>>> no_new_extremum(c=1, dt=0.1, h=0.2, u_left=0, u=1)
True
>>> cfl(c=3, dt=0.1, h=0.2)
False
```

Then let Lanky look for numbers that break it:

```console
$ lanky check upwind.py
cfl can be met.
no_new_extremum is not proved: true at all 110 points tried here.
```

The claim held at every value tried. That is evidence, not a proof. Now allow a time step twice as long: write `c * dt <= 2 * h` in the
condition.

```console
$ lanky check upwind.py
cfl can be met.
no_new_extremum is false: it breaks at c = 7/2, dt = 1, h = 2, u_left = 1/2 and u = 7/2.
```

The command then exits with status 1, so it can guard a build. If you use
pytest, `python -m pytest upwind.py` runs each claim as a test. From Python, you
can also call `lanky.diagnose_claim(claim)` for boundary fuzzing, shrunk
counterexamples, and arithmetic-safety checks, or `lanky.simplify_with_proof(expr)`
for algebraic simplification with a replayable rewrite certificate.

The [quickstart](https://github.com/xywei/lanky/blob/main/docs/quickstart.md)
goes on from here, up to a proof written in Python with `for`, `if` and `assert`.

## Who checks it

Several checkers sit behind one command. You write the same Python for all of
them, and the answer never says more than was checked. `lanky check --table`
prints everything that was checked, with the status in the first column.

| Status | Checker | Install |
| --- | --- | --- |
| `tested` | Property testing: Lanky draws values and evaluates your statement. | included |
| `decided` | Exact arithmetic: polynomial expansion and series bounds, with exact numbers. | included |
| `decided (heuristic)` | Proof-carrying E-graph rewrites (checked by step-by-step replay) or [SymPy](https://www.sympy.org) simplification. | included (`[cas]` for SymPy) |
| `proved` | [Lean](https://lean-lang.org), a proof checker, accepts a proof for every value. | `pip install "lanky[lean]"`, then [set up Lean](https://github.com/xywei/lanky/blob/main/docs/setup.md#set-up-lean-and-mathlib) |

A plug-in can add its own checker. A label never says more than was checked. If
nothing settled a claim it reads `assumed`, and a claim that rests on something
weaker is worth no more than that.

Lean does not prove every true claim on its own: `no_new_extremum` stays
`tested` until someone writes its proof. It does prove `scan_monotone` in
[gauss.py](https://github.com/xywei/lanky/blob/main/examples/gauss.py),
which says that the row offsets of a sparse matrix, built by adding up
nonnegative counts, never decrease.

<details>
<summary>See the full answer for gauss.py, with Lean installed</summary>

```console
$ lanky check --table examples/gauss.py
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

`proved` is what Lean said about the formula. The `EFFECTIVE` column reads
`tested` because Lanky compared that formula with your Python only at drawn
values, and the proof depends on that reading.

</details>

## Where to go next

| If you want to | Start here |
| --- | --- |
| Pick an API fast & copy runnable recipes | [API cheatsheet](https://github.com/xywei/lanky/blob/main/docs/cheatsheet.md) |
| Give a coding agent instructions for Lanky | [Skill](https://github.com/xywei/lanky/blob/main/skills/idiomatic-lanky/SKILL.md). Copy its directory into your agent's `skills` directory. |
| Learn it in one sitting | [Quickstart](https://github.com/xywei/lanky/blob/main/docs/quickstart.md) |
| See worked files, from the easiest on | [Examples](https://github.com/xywei/lanky/blob/main/examples/README.md) |
| Write a proof in Python | [Write a proof](https://github.com/xywei/lanky/blob/main/docs/proofs.md) |
| Check whether your claims could fail (`--teeth`) | [Can your claim fail?](https://github.com/xywei/lanky/blob/main/docs/teeth.md) |
| Understand the trust boundary, `LeanProofWitness` & Lean replay | [Trust boundary](https://github.com/xywei/lanky/blob/main/docs/trust-boundary.md) |
| Diagnose counterexamples & synthesize cancellation-free branches | [Diagnosis & synthesis](https://github.com/xywei/lanky/blob/main/docs/diagnose.md) |
| Rewrite expressions with proof-carrying E-graphs | [Proof-carrying E-graph](https://github.com/xywei/lanky/blob/main/docs/egraph.md) |
| Differentiate terms & expand multivariate Taylor series | [Symbolic calculus & Taylor](https://github.com/xywei/lanky/blob/main/docs/calculus.md) |
| Use HPC index, schedule & MPI rank-invariance tools | [HPC & distributed lemmas](https://github.com/xywei/lanky/blob/main/docs/hpc.md) |
| Inspect Lean proofs & Mathlib worked examples | [Proofs checked by Lean](https://github.com/xywei/lanky/blob/main/docs/lean.md) |
| Use facts that Lanky already knows | [What Lanky knows](https://github.com/xywei/lanky/blob/main/docs/known.md) |
| Install Lean, SymPy, Pymbolic or Mathlib, or look up a flag | [Setup](https://github.com/xywei/lanky/blob/main/docs/setup.md) |
| Add a checker of your own | [Plugin evidence](https://github.com/xywei/lanky/blob/main/docs/plugin-evidence.md) |
| Navigate the codebase | [Source map](https://github.com/xywei/lanky/blob/main/docs/source-map.md) |
| Add a fact, or fix something | [Contributing](https://github.com/xywei/lanky/blob/main/CONTRIBUTING.md) |
| See what changed | [Changelog](https://github.com/xywei/lanky/blob/main/CHANGELOG.md) |

## Lanky and Loopty

[Loopty](https://github.com/xywei/loopty) is for fast numerical kernels in
Python. Lanky is for the mathematics.

- **A fact lives in Lanky.** For example: a softmax stays the same when you
  subtract one number from all scores
  ([online_softmax.py](https://github.com/xywei/lanky/blob/main/examples/online_softmax.py)).
- **A method lives in Loopty.** It turns a fact into a faster kernel. For
  example: walk the scores block by block and subtract the largest one so far.

Loopty uses Lanky. Lanky never imports Loopty and works without it.

## AI disclosure

This project is developed with substantial assistance from AI coding agents
(Anthropic's Claude, via Claude Code). Design, direction, and review are by Xiaoyu
Wei. Generated text and code are reviewed before release, but readers should assume
AI involvement throughout.

## Citing

If you use lanky in your work, please cite it via its permanent Zenodo concept
DOI ([`10.5281/zenodo.25635111`](https://doi.org/10.5281/zenodo.25635111), which
always resolves to the latest release) or the metadata in
[CITATION.cff](https://github.com/xywei/lanky/blob/main/CITATION.cff) (also
available from GitHub's "Cite this repository" button):

```bibtex
@software{wei_lanky,
  author  = {Wei, Xiaoyu},
  title   = {lanky},
  doi     = {10.5281/zenodo.25635111},
  url     = {https://github.com/xywei/lanky},
  year    = {2026}
}
```

## License

[MIT](https://github.com/xywei/lanky/blob/main/LICENSE).
