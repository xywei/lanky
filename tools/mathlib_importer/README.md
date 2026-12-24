# From Mathlib to raw claims (an experiment)

A tool for whoever adds facts to `lanky.known`. It writes Lanky claims from Mathlib's
theorems, to choose from, and it counts which words the language lacks. It is not a library
to read or to import.

`raw_claims.py` is its raw output for the functions Lanky has today, 107 claims, with no edit
by hand. Lean proves each claim from the theorem it came from, so a mistake in the translation
is refused and does not become a wrong fact. The names are another matter: a program made
them, and some say less than the claim. With sine and cosine added,
`sin_is_positive_if_x_positive` also needs `x <= 1`, `lower_bound_on_cos_2` says nothing, and
21 of 343 names end in a number that only tells them apart. Only a fact that a person has
chosen and named goes into `lanky.known`.

It is not part of the package, and nothing in `lanky.known` changed.

## Run it

`DIR` is the project that `python -m lanky.mathlib DIR` sets up.

```sh
cd DIR && IMPORTER_OUT=theorems.jsonl lake env lean .../extract.lean    # about 5 minutes
python importer.py write theorems.jsonl OUT [--today] [--all]
cd DIR && lake env lean OUT/check_0.lean > OUT/check_0.log              # each check file
python importer.py read OUT                                             # the counts below
python importer.py raw OUT                                              # raw_claims.py
```

## What came out (Mathlib v4.29.1)

Looked at: the 1278 public theorems that mention the real log, exp, sqrt, sin, cos or pi,
in the files about these functions (the list is in `extract.lean`).

| | with sin, cos, pi added | Lanky 0.11.0 |
| --- | --- | --- |
| fits the language | 446 (34.9%) | 167 (13.1%) |
| proved by Lean | 440 (34.4%) | 167 (13.1%) |
| and no exact repeats | 401 (31.4%) | 164 (12.8%) |
| and no complex version of a real claim | 367 (28.7%) | 164 (12.8%) |
| no exact repeats, and a value in Python wherever it was tried | 343 (26.8%) | 107 (8.4%) |
| and no complex version of a real claim | 309 (24.2%) | 107 (8.4%) |

Sine, cosine and pi are added inside this tool only. A complex version is a claim such as
`cos(x + pi) == -cos(x)`, once for real `x` and once for complex `x`.

The share depends on which files are looked at. The list above was fixed before the first
count. With sin, cos and pi added:

| files | theorems | fits the language |
| --- | ---: | ---: |
| the list above | 1278 | 446 (34.9%) |
| and `Pow.Real`, `Complex.Log`, `Complex.Arg` | 1417 | 472 (33.3%) |
| and all of the folders `Pow` and `Complex` | 1519 | 473 (31.1%) |
| and all of `SpecialFunctions` | 1737 | 477 (27.5%) |
| all of Mathlib | 2891 | 491 (17.0%) |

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
  they allow. `importer.py raw` leaves them out. It tries a small grid of points, so it can
  miss some.
- **Rounded numbers.** Lanky reads `3.14` and `5 / 9` as the rounded numbers Python computes.
  `3.14 < pi` is then a statement about a number slightly above 3.14, which Mathlib's theorem
  does not prove. The tool counts these as a gap.
