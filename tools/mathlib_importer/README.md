# From Mathlib to a page of claims (an experiment)

A person who needs a fact should find it already there, in plain Python:

```python
from __future__ import annotations

from page import x_plus_1_is_at_most_exp

from lanky import Real, by, claim, exp


@claim
def two_rates(a: Real, b: Real) -> (1 + a) + (1 + b) <= exp(a) + exp(b):
    return by(x_plus_1_is_at_most_exp(a), x_plus_1_is_at_most_exp(b))
```

This tool writes such facts from Mathlib's theorems. `page.py` is its output for the
functions Lanky has today, 107 claims, with no edit by hand. Lean proves each claim from
the theorem it came from, so a mistake in the translation is refused and does not become a
wrong fact.

It is not part of the package, and nothing in `lanky.known` changed.

## Run it

`DIR` is the project that `python -m lanky.mathlib DIR` sets up.

```sh
cd DIR && IMPORTER_OUT=theorems.jsonl lake env lean .../extract.lean    # about 5 minutes
python importer.py write theorems.jsonl OUT [--today] [--all]
cd DIR && lake env lean OUT/check_0.lean > OUT/check_0.log              # each check file
python importer.py read OUT                                             # the counts below
python importer.py page OUT                                             # page.py, page.json
```

## What came out (Mathlib v4.29.1)

Looked at: the 1278 public theorems that mention the real log, exp, sqrt, sin, cos or pi,
in the files about these functions (the list is in `extract.lean`).

| | with sin, cos, pi added | Lanky 0.11.0 |
| --- | --- | --- |
| fits the language | 446 (34.9%) | 167 (13.1%) |
| proved by Lean | 440 (34.4%) | 167 (13.1%) |
| and not a repeat of another claim | 401 (31.4%) | 164 (12.8%) |
| and has a value in Python wherever it was tried | 343 (26.8%) | 107 (8.4%) |

In all of Mathlib, 2891 theorems mention one of the six; 483 (16.7%) are proved, with sin,
cos and pi added. Sine, cosine and pi are added inside this tool only.

Two samples of 40 proved claims were read by one reader: 22 and 26 were kept. About half of
the rest have a poor name, and half repeat another claim or hold only by a convention.

## What the language lacks

How many of the 1278 theorems need each thing, and how many need nothing else:

| missing | needed by | alone |
| --- | ---: | ---: |
| functions as objects | 187 | 5 |
| abstract spaces | 173 | 2 |
| sets of numbers, suprema | 166 | 15 |
| angles up to full turns | 125 | 82 |
| derivative | 122 | 28 |
| tan, cot | 106 | 70 |
| arcsin, arccos, arctan, angle of a complex number | 107 | 86 |
| differentiable, smooth | 104 | 13 |
| limits, growth rates | 104 | 25 |
| continuous | 39 | 11 |
| floor, whole square root, sign, even | 30 | 11 |
| a decimal or fraction that means what it says | 18 | 18 |

Adding the inverse functions, then tan and cot, would take the share that fits from 35% to
about 47%. Each is one more named function.

## Two traps

- **Conventions.** Mathlib gives `log(0)`, `sqrt(-1)` and `1 / 0` the value 0, so
  `log(0) == 0` is a theorem there. 58 of the 401 claims have no value in Python at an input
  they allow. `importer.py page` leaves them out. It tries a small grid of points, so it can
  miss some.
- **Rounded numbers.** Lanky reads `3.14` and `5 / 9` as the rounded numbers Python computes.
  `3.14 < pi` is then a statement about a number slightly above 3.14, which Mathlib's theorem
  does not prove. The tool counts these as a gap.
