# lanky

Write a mathematical claim as a Python function and ask Lanky to check it.
You can run the claim on inputs, collect it with pytest, or ask a proof
backend to establish it. The result records what was tested, decided, or
proved and which assumptions each conclusion uses.

## Install

In a Python 3.12 or newer environment:

```sh
python -m pip install lanky
```

## Run it

The examples live in the repository. From a fresh checkout, try the sum of
the first `n` integers:

```sh
git clone https://github.com/xywei/lanky.git
cd lanky
uv sync --group dev --python 3.13
uv run lanky check examples/gauss.py
```

The claim's parameter gives the domain and its return annotation gives
the statement. Here is the declaration from the example:

```python
@claim
def gauss(n: Nat) -> 2 * sum(i for i in Fin[n + 1]) == n * (n + 1):
    ...
```

The same file contains `scan_monotone`, a claim that prefix sums of
nonnegative counts never decrease. With core Lean installed, its ledger
shows **proved** for the mathematical statement and **tested** for its
effective strength. Lean checked the symbolic term. Lanky also sampled
the original Python annotation to check that it agrees with that term,
and the proof depends on that reading.

<details>
<summary>See the ledger with core Lean installed</summary>

```console
$ lanky check examples/gauss.py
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

</details>

## Explore

| If you want to… | Start here |
| --- | --- |
| Run a claim as a property test, find a counterexample, or inspect a Lean proof | [Worked quickstart](https://github.com/xywei/lanky/blob/main/docs/quickstart.md) |
| Check a finite sum with a proof written in Python | [Sum of cubes](https://github.com/xywei/lanky/blob/main/examples/nicomachus.py) |
| Prove a kernel's streaming loop exact: FlashAttention's online softmax, split-K merge and attention sinks | [Online softmax](https://github.com/xywei/lanky/blob/main/examples/online_softmax.py) |
| See how a rule engine uses cited mathematical assumptions | [Layer-potential example](https://github.com/xywei/lanky/blob/main/examples/pytential_skie.py) |
| Add an oracle or expose evidence from another tool | [Plugin evidence](https://github.com/xywei/lanky/blob/main/docs/plugin-evidence.md) |
| Apply the same ledger to numerical kernels and loop transformations | [Loopty](https://github.com/xywei/loopty) |

The base installation supports property tests. For symbolic algebra, Lean,
and Mathlib setup, see [installation and optional tools](https://github.com/xywei/lanky/blob/main/docs/setup.md).
For changes between versions, see the [changelog](https://github.com/xywei/lanky/blob/main/CHANGELOG.md).

For the earlier long-form walkthrough, architecture notes, and implementation history, see the [archived project overview](https://github.com/xywei/lanky/blob/491a5b6c96af0b3fabda0a95274ee9a7d1a6cb55/README.md).

## AI disclosure

This project is developed with substantial assistance from AI coding agents
(Anthropic's Claude, via Claude Code). Design, direction, and review are by Xiaoyu
Wei. Generated text and code are reviewed before release, but readers should assume
AI involvement throughout.

## License

[MIT](https://github.com/xywei/lanky/blob/main/LICENSE).
