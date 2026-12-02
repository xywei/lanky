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

## Read a claim file

A file can use `from __future__ import annotations` for symbolic sizes.
The checker loads Python code, including helpers used by its annotations.
Use a trusted checkout when running an example.
