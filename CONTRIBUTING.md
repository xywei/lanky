# Contributing to Lanky

Lanky is for mathematics that you write as Python and can run. Good changes make
a statement, its proof or Lanky's answer easier to read. A new way to say
something needs a strong reason; a clearer message rarely does.

## Where a change belongs

**A fact goes to Lanky, a method goes to
[Loopty](https://github.com/xywei/loopty).**

- A **fact** is a statement about numbers or functions. It is true whether or
  not anyone runs a kernel. Example: a softmax stays the same when you subtract
  one number from all scores (`any_offset` in
  [examples/online_softmax.py](examples/online_softmax.py)).
- A **method** uses facts to turn a kernel into a faster or more accurate one.
  Example: walk the scores block by block and subtract the largest one so far
  ([streaming](https://github.com/xywei/loopty/blob/main/docs/streaming.md)).

Loopty uses Lanky. Lanky never imports Loopty, and its tests pass without it. A
checker for one field, or facts about one compiler or device, can live in a
plug-in: see [plugin evidence](docs/plugin-evidence.md).

## Set up

```sh
git clone https://github.com/xywei/lanky.git
cd lanky
uv sync --group dev
uv run ruff check .
uv run pytest -q
```

Tests that need Lean, Mathlib or sumpy skip where they are not installed.
[Setup](docs/setup.md#set-up-lean-and-mathlib) says how to install them. CI runs
them all.

## Add a fact

A fact that many people can use goes to the library, `lanky.known`. A claim
about one problem is better as a file in `examples/`.

To add a fact to the library:

1. **State it** in `src/lanky/known.py`, and add its name to `__all__`, in
   alphabetical order. Name it in words, as you would say it. The docstring
   states it in a sentence and names the Mathlib lemma it is. For example:

   ```python
   @claim
   def exp_of_a_sum(x: Real, y: Real) -> exp(x + y) == exp(x) * exp(y):
       """The exponential of a sum is the product of the exponentials (Mathlib: Real.exp_add)."""
   ```

2. **Look for a counterexample** before you prove anything:

   ```sh
   uv run lanky check src/lanky/known.py -k exp_of_a_sum --no-lean
   ```

3. **Add its Lean proof** to `PROOFS` in `src/lanky/oracles/known.py`, under the
   same name. It is often one line: `"exact Real.exp_add x y"`. If you do not
   write Lean, open the pull request without it and say so.

4. **Check it** with Lean and Mathlib installed. Every line has to say
   that the fact holds. The last command records the proof for a plain install:

   ```sh
   uv sync --group dev --extra lean
   uv run lanky check src/lanky/known.py -k exp_of_a_sum
   uv run pytest -q tests/test_known.py
   uv run python -m lanky.oracles.make_receipts
   ```

If you cannot prove a result but can cite it, write `@claim(cite="...")` in your
own file. It reads `assumed (cited)`, and so says no more than was checked. The
library holds only facts with a proof.

## Add an example

Keep it short, and start from a problem a scientist or an engineer has. It
should run with `python`, `pytest` and `lanky check`. Add one plain line for it
to the [index](examples/README.md).

## Change the documentation

Copy output from a terminal. The tests compare most of the output in `README.md`
and `docs/` with a real run, so a block that drifts fails. If you add a block,
add its test, in `tests/test_docs.py` or beside the tests of the example.

Write short sentences, in words an engineer uses. A label never says more than
was checked: `tested` is not proved.

## Open a pull request

Say what a user sees change. Add a line under *Unreleased* in
[CHANGELOG.md](CHANGELOG.md).
