# Examples, from the easiest on

Run any of them from a checkout, set up as the
[quickstart](../docs/quickstart.md#clone-the-examples) shows:

```sh
uv run python examples/upwind.py         # run it as a program, where it prints something
uv run lanky check examples/upwind.py    # ask Lanky what holds, and how it knows
```

New here? Read `upwind.py`, then `gauss.py`, then `nicomachus.py`.

## Start here

| File | What it is about |
| --- | --- |
| [upwind.py](upwind.py) | The CFL condition, named once, and what one step of the upwind scheme does under it. |
| [gauss.py](gauss.py) | The sum of the first n integers, and why the row offsets of a sparse matrix never decrease. |
| [alternating_current.py](alternating_current.py) | Voltage and current a quarter turn apart: two true claims about the power, and a wrong one about the cosine. |
| [fast_exp.py](fast_exp.py) | A fast exp for small numbers, and how far off it can be. |
| [primes_and_zeros.py](primes_and_zeros.py) | Why a bound on one sum over primes gives the Riemann hypothesis. The bound is cited, and the rest is Python you can run. |
| [citation.py](citation.py) | A theorem taken from a book, and how a claim built on it says so. |

## Read a proof

| File | What it is about |
| --- | --- |
| [nicomachus.py](nicomachus.py) | The sum of the first cubes is the square of the sum of the first numbers, by a textbook induction. |
| [log_of_the_modulus.py](log_of_the_modulus.py) | The log of a complex modulus without a square root, by two facts that ship with Lanky. |
| [every_box.py](every_box.py) | Taylor coefficients rebuilt from the few that are stored. The proof is a loop that fills in a table. |

## From numerical codes

| File | What it is about | Also needs |
| --- | --- | --- |
| [sum_factorization.py](sum_factorization.py) | A tensor-product operator on a hexahedron, applied as three one-axis passes. | |
| [octant_transform.py](octant_transform.py) | The three passes of the 8 x 8 sign transform, and turning an axis, in a fast multipole code. Holds on a plain install. | |
| [spherical_bessel.py](spherical_bessel.py) | How many terms of its series a spherical Bessel function needs near 0, for every order at once. | |
| [online_softmax.py](online_softmax.py) | FlashAttention's softmax, computed block by block, is exact over the reals. | |
| [line_taylor.py](line_taylor.py) | The expansion pytential uses to evaluate a layer potential on its own surface, at every order. | sumpy |
| [sumpy_recurrence.py](sumpy_recurrence.py) | sumpy's compressed Taylor coefficients of the 2-D Laplace kernel, checked against sumpy's own code. | sumpy |

## Specialist

| File | What it is about | Also needs |
| --- | --- | --- |
| [hankel_recurrence.py](hankel_recurrence.py) | Two consequences of the recurrences for Hankel functions, which are taken on a citation. | mpmath |
| [helmholtz_recurrence.py](helmholtz_recurrence.py) | The compressed Taylor coefficients again, for the Helmholtz kernel. | sumpy |
| [pytential_skie.py](pytential_skie.py) | Five integral representations, and whether each gives a second-kind equation. | |

Two files support the others and hold no claims of their own:
[layer_potentials.py](layer_potentials.py) has the rules `pytential_skie.py`
uses, and [harmonic_derivatives.py](harmonic_derivatives.py) has a Lean proof
that `sumpy_recurrence.py` uses.

Most of these read `tested` on a plain install. To see `proved`,
[set up Lean and Mathlib](../docs/setup.md#set-up-lean-and-mathlib).
