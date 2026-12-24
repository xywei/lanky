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

## CLI flags and environment variables

Common `lanky check` / `lanky explain` flags:

- `--table`: print the table of every fact, who decided it, and what is missing, in `lanky check`. Without it there is one plain line for each claim.
- `-k SUBSTRING` / `--fact SUBSTRING`: filter facts before oracle dispatch (in `lanky check`) or select matching facts (in `lanky explain`).
- `--explain`: print reverse-mapped diagnostics and missing-hypothesis suggestions for failing or open facts directly from the checked ledger without re-running oracles.
- `--no-lean` / `--no-cas`: disable the Lean or SymPy oracle for a single invocation.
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
| `LANKY_LEAN_TIMEOUT` | `60` | Per-attempt Lean tactic timeout in seconds. |
| `LANKY_LEAN_BUDGET` | `120` | Total Lean tactic-ladder budget per claim in seconds. |
| `LANKY_LEAN_VACUITY_BUDGET` | `30` | Lean budget for vacuity/guard-emptiness checks in seconds. |
| `LANKY_LEAN_VERSION` | auto | Pin the Lean toolchain version and skip probing `PATH`. |
| `LANKY_LEAN_CACHE_DIR` | XDG cache | Directory for Lean REPL build artifacts. |
| `LANKY_LEAN_PROOF_CACHE` | XDG cache | Proof cache directory, or `off` to disable caching. |
| `LANKY_CAS_TIMEOUT` | `60` | Per-fact SymPy timeout in seconds. |

## Read a claim file

A file can use `from __future__ import annotations` for symbolic sizes, or
declare reusable dimension tokens with `Dim` / `dims("n m")` (for example
`n, m = dims("n m")`) to satisfy static checkers without suppressing `F821`.
The checker loads Python code, including helpers used by its annotations.
Use a trusted checkout when running an example.
