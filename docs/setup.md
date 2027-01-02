# Installation and optional tools

The base package requires Python 3.12 or newer. Install it in an activated
virtual environment with `python -m pip install lanky`. The [quickstart](quickstart.md)
uses the examples from a source checkout. For examples that match a particular
PyPI release, clone its Git tag and install that version in your environment.

## Choose a checker

| To use | Install | What it adds |
| --- | --- | --- |
| Property testing | `python -m pip install lanky` | Draws inputs, checks the claim, and reports a counterexample when it finds one. |
| Symbolic algebra | `python -m pip install "lanky[cas]"` | Uses SymPy for supported identities. The ledger identifies a heuristic CAS decision. |
| Lean | `python -m pip install "lanky[lean]"` | Submits supported statements to Lean and records the checked proof. |
| Pymbolic interop | `python -m pip install "lanky[pymbolic]"` | Lazily translates between `lanky.ir` (`TermIR`) and `pymbolic` expressions. |

When using a uv checkout, pass the corresponding extra to uv, for example
`uv run --extra lean lanky check examples/gauss.py`. For the development
environment, use `uv sync --group dev`.

## Set up Lean and Mathlib

Install the elan toolchain manager, then select the Lean version used in CI:

```sh
elan default leanprover/lean4:v4.29.1
```

Core Lean can check the scan monotonicity example. For results that use
Mathlib, such as Gauss's finite sum, fetch the pinned compiled library
from an environment with the Lean extra installed:

```sh
python -m lanky.mathlib ~/mathlib
export LANKY_LEAN_MATHLIB=~/mathlib
lanky check examples/gauss.py
```

Allow about 7 GB for the Mathlib project. The first Lean check also needs
network access to set up its REPL. [elan installation](https://github.com/leanprover/elan#installation)

Lean checks the parts of a fact at once, in up to `LANKY_LEAN_JOBS` sessions
(four, or fewer on a smaller machine). Every check in one process shares
these sessions, and at most `LANKY_LEAN_MATHLIB_JOBS` of them (two by default)
import Mathlib. A Mathlib session holds about half a GB of its own, beside some
6 GB of library files it maps, which the system shares between sessions and
takes back when memory runs short. A session starts its REPL again once it has
grown by `LANKY_LEAN_SESSION_MEMORY` MiB (512 by default). With these defaults
a test suite that uses Mathlib runs with four jobs in 8 GB of memory:

```sh
LANKY_LEAN_MATHLIB=~/mathlib LANKY_LEAN_JOBS=4 python -m pytest
```

Four Mathlib sessions fill those 8 GB, so raise `LANKY_LEAN_MATHLIB_JOBS` only
where there is more memory.

## Common commands

Check a subset of claims, or diagnose failures in one pass:

```sh
# Filter claims before dispatching to oracles (fast iteration on large files)
lanky check examples/online_softmax.py -k sink_step --explain

# Disable Lean or SymPy for quick property-test runs, or fail CI on unproved claims
lanky check examples/gauss.py --no-lean
lanky check examples/gauss.py --no-cas
lanky check examples/gauss.py --strict

# Explain open or refuted obligations across one or more files (text or JSON)
lanky explain examples/gauss.py examples/upwind.py
lanky explain examples/gauss.py -k gauss --format json

# Export & optionally kernel-check a standalone .lean proof from ProofIR JSON
lanky export-lean cert.json --obligation obligation.json --check -o cert.lean
```

From Python, with the claims of `examples/gauss.py` imported:

```python
import lanky

ledger = lanky.check(gauss)                  # a single @claim
ledger = lanky.check([gauss, scan_monotone]) # a sequence of @claim / @condition objects
ledger = lanky.check("examples/gauss.py")    # or a file path
```

## CLI flags and environment variables

Common `lanky check` / `lanky explain` flags:

- `--table`: print the table of every fact, who decided it, and what is missing, in `lanky check`. Without it there is one plain line for each claim.
- `-k SUBSTRING` / `--fact SUBSTRING`: filter facts before oracle dispatch (in `lanky check`) or select matching facts (in `lanky explain`).
- `--explain`: print reverse-mapped diagnostics and missing-hypothesis suggestions for failing or open facts directly from the checked ledger without re-running oracles.
- `--no-lean` / `--no-cas`: disable the Lean or SymPy oracle for a single invocation.
- `--only PREFIX`: check only the claims whose name starts with `PREFIX`, and the claims they use ([Check one claim again](check.md#check-one-claim-again)).
- `--report json`: print what checking each claim cost, as JSON ([What a check cost](check.md#what-a-check-cost)).
- `--strict`: exit non-zero in `lanky check` if any claim remains `assumed` or unproved (in addition to refuted or vacuous claims).

Environment variables recognized by the built-in oracles:

| Variable | Default | Effect |
| --- | --- | --- |
| `LANKY_LEAN_DISABLE` | unset | Disable the Lean oracle (`1`); same as `--no-lean`. |
| `LANKY_CAS_DISABLE` | unset | Disable the SymPy CAS oracle (`1`); same as `--no-cas`. |
| `LANKY_LEAN_MATHLIB` | unset | Path to a compiled Lake/Mathlib project created by `python -m lanky.mathlib DIR`. |
| `LANKY_LEAN_JOBS` | up to `4` | Max concurrent Lean REPL sessions. |
| `LANKY_LEAN_MATHLIB_JOBS` | `2` | Max concurrent Mathlib REPL sessions (capped by `LANKY_LEAN_JOBS`). |
| `LANKY_LEAN_SESSION_MEMORY` | `512` | Restart a Lean REPL after it grows by this many MiB (`0` disables). |
| `LANKY_LEAN_HEARTBEATS` | `200000` | Lean's own count of the work of one attempt. It stops at the same place on every machine, so this is the limit to raise first. |
| `LANKY_LEAN_TIMEOUT` | `300` | Last resort: seconds for one attempt. |
| `LANKY_LEAN_BUDGET` | `600` | Last resort: seconds for all attempts at a claim (`0` for no limit). |
| `LANKY_LEAN_VACUITY_BUDGET` | `150` | Last resort: seconds for each question whether a claim's conditions can be met. |
| `LANKY_LEAN_VERSION` | auto | Pin the Lean toolchain version and skip probing `PATH`. |
| `LANKY_LEAN_CACHE_DIR` | XDG cache | Directory for Lean REPL build artifacts. |
| `LANKY_LEAN_PROOF_CACHE` | XDG cache | Proof cache directory, or `off` to disable caching. |
| `LANKY_CAS_TIMEOUT` | `60` | Seconds for SymPy on one fact; it counts no steps, so this is its only limit. |

What a limit of seconds stopped is labelled [timed out (machine-dependent)](check.md#timed-out).

## Read a claim file

Put `from __future__ import annotations` at the top of every file that defines
`@claim` or `@condition` statements:

- On Python 3.12 and 3.13, Python otherwise evaluates parameter and return
  annotations eagerly at `def` time before `@claim` can run, raising `NameError`
  on symbolic parameter names.
- On Python 3.14+, PEP 649 defers annotation evaluation into `__annotate__`,
  which Lanky still checks for stringified annotations so claim files remain
  portable across Python 3.12–3.14 (raising `ReadTooEarly` with the missing
  `from __future__ import annotations` line if omitted).

Because symbolic parameters and sizes inside annotations are bound by Lanky at
collection time rather than as module-level Python names, static checkers such
as Ruff report `F821` (undefined name). Copy this into your `pyproject.toml` for
your claim files:

```toml
[tool.ruff.lint.per-file-ignores]
# Lanky claims bind symbolic variables inside annotations (e.g. `x: Real -> x**2 >= 0`).
"claims/**/*.py" = ["F821"]

[tool.pyright]
# Optional: silence undefined-variable diagnostics in claim files.
executionEnvironments = [
  { root = "claims", reportUndefinedVariable = "none" },
]
```

Alternatively, you can declare symbolic sizes explicitly with `Dim` / `dims`,
which satisfies static checkers without suppressing `F821` for size names:

```python
from lanky import Fin, Fn, Nat, Real, claim, dims

n, m = dims("n m")


@claim
def bounded(a: Fn[Fin[n], Fin[m], Real]) -> n + m >= 0:
    ...
```

The checker loads Python code, including helpers used by its annotations.
Use a trusted checkout when running an example.
