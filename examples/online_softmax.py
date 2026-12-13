"""The online softmax of FlashAttention, proved exact over the reals.

Attention for one query weights each key's value by the softmax of the
scores, ``exp(s[j]) / sum(exp(s[k]) for k ...)``. FlashAttention never holds
all the scores at once: it walks the keys a block at a time and keeps a small
state, ``(m, l, O)``, an offset ``m`` (in practice the running maximum of the
scores), the sum ``l`` of ``exp(s[j] - m)`` over the keys seen, and the sum
``O`` of ``exp(s[j] - m) * v[j]``. When a block raises the offset to ``m_new``
the old sums are rescaled by ``exp(m - m_new)`` and the block's own sums are
added. At the end ``O / l`` is the attention output. This file says why that
is exact, in five facts an engineer can read aloud:

(a) **Any offset.** Softmax does not care which number is subtracted from the
    scores: ``any_offset``. So the running maximum, a stale maximum (skip the
    rescale while the maximum grows little) and a fixed shift are all exact
    over the reals; the offset only keeps ``exp`` in floating-point range.
(b) **One step.** Rescaling the state of ``n`` keys and adding the next
    block's sums gives the state of ``n + B`` keys: ``online_step``. The keys
    may start anywhere (``a``): a sliding window starts at the key
    ``i - WINDOW + 1``, not at key 0.
(c) **The loop.** In a loop over ``T`` blocks, after ``t`` blocks the state
    holds every key seen (``every_key_seen``, by induction over the blocks,
    written as the loop it is about), and after the ``T`` blocks ``O / l`` is
    the softmax of the keys seen: ``online_softmax``. A block holds any number
    of keys, so the partial first block of a window, the partial last block
    of a row and a block with no key at all are the same loop: it starts at
    the key ``first``, block ``t`` holds ``width[t]`` keys, and ``seen[t]``
    counts the keys before it.
(d) **Merging.** The state of the first ``p`` keys and the state of the
    ``q`` keys after them merge into the state of all ``p + q`` keys, at any
    offset: ``merge``. That is split-K decoding, and a GPU and a CPU sharing
    one attention. The merge is associative and commutative, and a state of no
    keys changes nothing, so any tree of merges gives the same value.
(e) **Attention sinks.** A per-head sink logit ``z`` joins the normalizer
    only: ``exp(z - m)`` is in ``l`` and nothing is in ``O``. The loop starts
    from it, ``(m, l, O) = (z, 1, 0)``, instead of empty. (a) to (d) hold with
    it: ``sink_any_offset``, ``sink_step``, ``every_key_seen_with_sink``,
    ``sink_softmax`` and ``sink_merge``, where the sink is in the first of
    the two partial states, the one that holds the first keys.

One output column is enough: every column of ``O`` is the same statement with
another value ``v``. The scores and values are families over the key index,
``s[j]`` and ``v[j]``.

Run it three ways::

    python examples/online_softmax.py        # the loop in float64, three offsets
    pytest examples/online_softmax.py        # every claim as a property test
    lanky check examples/online_softmax.py   # the ledger

With Mathlib (see :mod:`lanky.mathlib`) and sympy (lanky's ``cas`` extra, which
finds the multipliers of a step that takes its facts in a linear combination)
every claim reads ``proved``; without sympy the two steps and the two loops
(``online_step``, ``sink_step``, ``every_key_seen``, ``every_key_seen_with_sink``)
stay ``tested``.
Most need no body: lanky distributes the sums, compares the terms, and uses the laws of
the exponential, ``exp(a - b) * exp(s - a) == exp(s - b)``. The loop's
induction is written out, as the loop it is about.
"""

from __future__ import annotations

import math
import random

from lanky import by, claim, condition, exp, sum
from lanky.known import one_more_block
from lanky.prelude import Fin, Fn, Nat, Real

# {{{ what attention computes


def softmax(s, v, n):
    """Attention over the first n keys: the values weighted by the softmax of the scores."""
    return sum(exp(s[j]) * v[j] for j in Fin[n]) / sum(exp(s[j]) for j in Fin[n])


def weights(s, n, m):
    """l of the first n keys: their scores, less the offset m, exponentiated and summed."""
    return sum(exp(s[j] - m) for j in Fin[n])


def outputs(s, v, n, m):
    """O of the first n keys: the same weights times each key's value, summed."""
    return sum(exp(s[j] - m) * v[j] for j in Fin[n])


def softmax_after(s, v, a, n):
    """Attention over the n keys after the first a: keys a, a + 1, ..., a + n - 1."""
    return sum(exp(s[a + j]) * v[a + j] for j in Fin[n]) / sum(exp(s[a + j]) for j in Fin[n])


def weights_after(s, a, n, m):
    """l of the n keys after the first a: keys a, a + 1, ..., a + n - 1."""
    return sum(exp(s[a + j] - m) for j in Fin[n])


def outputs_after(s, v, a, n, m):
    """O of the n keys after the first a."""
    return sum(exp(s[a + j] - m) * v[a + j] for j in Fin[n])


# }}}


# {{{ (a) any offset


@claim
def offset_comes_out(n: Nat, s: Fn[Nat, Real], v: Fn[Nat, Real], c: Real) -> (
    outputs(s, v, n, c) == exp(-c) * sum(exp(s[j]) * v[j] for j in Fin[n])
):
    """The offset c comes out of O as the factor exp(-c)."""


@claim
def offset_comes_out_of_l(n: Nat, s: Fn[Nat, Real], c: Real) -> (
    weights(s, n, c) == exp(-c) * sum(exp(s[j]) for j in Fin[n])
):
    """And out of l, as the same factor."""


@claim
def any_offset(n: Nat, s: Fn[Nat, Real], v: Fn[Nat, Real], c: Real) -> (
    outputs(s, v, n, c) / weights(s, n, c) == softmax(s, v, n)
):
    """Softmax does not care which number is subtracted from the scores."""
    return by(offset_comes_out, offset_comes_out_of_l)


@claim
def move_the_offset(n: Nat, s: Fn[Nat, Real], v: Fn[Nat, Real], m: Real, m_new: Real) -> (
    exp(m - m_new) * outputs(s, v, n, m) == outputs(s, v, n, m_new)
):
    """Moving the offset from m to m_new rescales O by exp(m - m_new): the rescale of a step."""


@claim
def move_the_offset_of_l(n: Nat, s: Fn[Nat, Real], m: Real, m_new: Real) -> (
    exp(m - m_new) * weights(s, n, m) == weights(s, n, m_new)
):
    """And l, by the same factor."""


@claim
def move_the_offset_after(
    a: Nat, n: Nat, s: Fn[Nat, Real], v: Fn[Nat, Real], m: Real, m_new: Real
) -> exp(m - m_new) * outputs_after(s, v, a, n, m) == outputs_after(s, v, a, n, m_new):
    """The same for the n keys after the first a."""


@claim
def move_the_offset_of_l_after(a: Nat, n: Nat, s: Fn[Nat, Real], m: Real, m_new: Real) -> (
    exp(m - m_new) * weights_after(s, a, n, m) == weights_after(s, a, n, m_new)
):
    """And for their l."""


@claim
def offset_comes_out_after(
    a: Nat, n: Nat, s: Fn[Nat, Real], v: Fn[Nat, Real], c: Real
) -> outputs_after(s, v, a, n, c) == exp(-c) * sum(exp(s[a + j]) * v[a + j] for j in Fin[n]):
    """The offset c comes out of O of the n keys after the first a, as the factor exp(-c)."""


@claim
def offset_comes_out_of_l_after(a: Nat, n: Nat, s: Fn[Nat, Real], c: Real) -> (
    weights_after(s, a, n, c) == exp(-c) * sum(exp(s[a + j]) for j in Fin[n])
):
    """And out of their l."""


@claim
def any_offset_after(a: Nat, n: Nat, s: Fn[Nat, Real], v: Fn[Nat, Real], c: Real) -> (
    outputs_after(s, v, a, n, c) / weights_after(s, a, n, c) == softmax_after(s, v, a, n)
):
    """Softmax of the n keys after the first a does not care which number is subtracted either."""
    return by(offset_comes_out_after, offset_comes_out_of_l_after)


# }}}


# {{{ (b) one step over a block of keys


@condition
def state_of_keys(
    n: Nat,
    s: Fn[Nat, Real],
    v: Fn[Nat, Real],
    m: Real,
    l: Real,
    O: Real,
    sum_of_weights: l == weights(s, n, m),
    weighted_values: O == outputs(s, v, n, m),
):
    """(m, l, O) is the online state of the first n keys, at the offset m."""


@condition
def state_of_keys_after(
    a: Nat,
    n: Nat,
    s: Fn[Nat, Real],
    v: Fn[Nat, Real],
    m: Real,
    l: Real,
    O: Real,
    sum_of_weights: l == weights_after(s, a, n, m),
    weighted_values: O == outputs_after(s, v, a, n, m),
):
    """(m, l, O) is the online state of the n keys after the first a."""


@claim
def online_step(
    a: Nat,
    n: Nat,
    B: Nat,
    n_new: Nat,
    s: Fn[Nat, Real],
    v: Fn[Nat, Real],
    m: Real,
    l: Real,
    O: Real,
    m_new: Real,
    l_new: Real,
    O_new: Real,
    grows: n_new == n + B,
    before: state_of_keys_after(a, n, s, v, m, l, O),
    rescale_l: l_new == exp(m - m_new) * l + weights_after(s, a + n, B, m_new),
    rescale_O: O_new == exp(m - m_new) * O + outputs_after(s, v, a + n, B, m_new),
) -> state_of_keys_after(a, n_new, s, v, m_new, l_new, O_new):
    """Rescale the state of n keys to the new offset and add the next B keys: the result is
    the state of n_new = n + B keys. The keys start after the first a (a = 0 for the first
    n_new)."""
    assert (
        l_new
        == exp(m - m_new) * weights_after(s, a, n, m) + weights_after(s, a + n, B, m_new)
        == weights_after(s, a, n, m_new) + weights_after(s, a + n, B, m_new)
        == weights_after(s, a, n + B, m_new)
        == weights_after(s, a, n_new, m_new)
    ), by(
        rescale_l,
        before,
        move_the_offset_of_l_after(a, n, s, m, m_new),
        one_more_block(lambda j: exp(s[a + j] - m_new), n, B),
        grows,
    )
    assert (
        O_new
        == exp(m - m_new) * outputs_after(s, v, a, n, m) + outputs_after(s, v, a + n, B, m_new)
        == outputs_after(s, v, a, n, m_new) + outputs_after(s, v, a + n, B, m_new)
        == outputs_after(s, v, a, n + B, m_new)
        == outputs_after(s, v, a, n_new, m_new)
    ), by(
        rescale_O,
        before,
        move_the_offset_after(a, n, s, v, m, m_new),
        one_more_block(lambda j: exp(s[a + j] - m_new) * v[a + j], n, B),
        grows,
    )
    return by()


# }}}


# {{{ (c) the loop over blocks, by induction


@condition
def online_loop(
    T: Nat,
    first: Nat,
    s: Fn[Nat, Real],
    v: Fn[Nat, Real],
    width: Fn[Fin[T], Nat],
    seen: Fn[Fin[T + 1], Nat],
    m: Fn[Fin[T + 1], Real],
    l: Fn[Fin[T + 1], Real],
    O: Fn[Fin[T + 1], Real],
    start_empty: (seen[0] == 0) & (l[0] == 0) & (O[0] == 0),
    keys_seen: all(seen[t + 1] == seen[t] + width[t] for t in Fin[T]),
    rescale_l: all(
        l[t + 1]
        == exp(m[t] - m[t + 1]) * l[t] + weights_after(s, first + seen[t], width[t], m[t + 1])
        for t in Fin[T]
    ),
    rescale_O: all(
        O[t + 1]
        == exp(m[t] - m[t + 1]) * O[t] + outputs_after(s, v, first + seen[t], width[t], m[t + 1])
        for t in Fin[T]
    ),
):
    """The online softmax loop over T blocks of keys, its state (m[t], l[t], O[t]) after each
    block t = 0 .. T: start empty, at the key ``first``, and at block t move to the offset
    m[t + 1] (any number: the running maximum, a stale one, a fixed shift) and add the block's
    width[t] keys, the ones after the first ``first + seen[t]``. A block may hold any number
    of keys: seen[t] counts the keys before it, so seen[t + 1] = seen[t] + width[t]."""


with online_loop as (
    T, first, s, v, width, seen, m, l, O, start_empty, keys_seen, rescale_l, rescale_O
):

    @claim
    def every_key_seen() -> all(
        state_of_keys_after(first, seen[t], s, v, m[t], l[t], O[t]) for t in Fin[T + 1]
    ):
        """After t blocks, (m[t], l[t], O[t]) is the state of the seen[t] keys from ``first``."""
        for t in every_key_seen.conclusion.domain:
            if t == 0:
                yield by(start_empty)
            else:
                assert seen[t] == seen[t - 1] + width[t - 1], by(keys_seen[t - 1])
                yield by(
                    every_key_seen.conclusion[t - 1],
                    rescale_l[t - 1],
                    rescale_O[t - 1],
                    online_step(
                        first,
                        seen[t - 1],
                        width[t - 1],
                        seen[t],
                        s,
                        v,
                        m[t - 1],
                        l[t - 1],
                        O[t - 1],
                        m[t],
                        l[t],
                        O[t],
                    ),
                )

    @claim
    def online_softmax() -> O[T] / l[T] == softmax_after(s, v, first, seen[T]):
        """After the T blocks, O / l is attention over every key the blocks held."""
        assert O[T] / l[T] == outputs_after(s, v, first, seen[T], m[T]) / weights_after(
            s, first, seen[T], m[T]
        ), by(every_key_seen.conclusion[T])
        return by(any_offset_after)


# }}}


# {{{ (d) merging two partial states


@claim
def merge(
    p: Nat,
    q: Nat,
    s: Fn[Nat, Real],
    v: Fn[Nat, Real],
    m1: Real,
    l1: Real,
    O1: Real,
    m2: Real,
    l2: Real,
    O2: Real,
    m: Real,
    l: Real,
    O: Real,
    first_part: state_of_keys(p, s, v, m1, l1, O1),
    second_part: state_of_keys_after(p, q, s, v, m2, l2, O2),
    merged_l: l == exp(m1 - m) * l1 + exp(m2 - m) * l2,
    merged_O: O == exp(m1 - m) * O1 + exp(m2 - m) * O2,
) -> state_of_keys(p + q, s, v, m, l, O):
    """The state of the first p keys and the state of the q keys after them merge, at any
    offset m, into the state of all p + q keys: split-K, or a GPU and a CPU sharing the keys."""
    assert (
        l
        == exp(m1 - m) * weights(s, p, m1) + exp(m2 - m) * weights_after(s, p, q, m2)
        == weights(s, p, m) + exp(m2 - m) * weights_after(s, p, q, m2)
        == weights(s, p, m) + weights_after(s, p, q, m)
        == weights(s, p + q, m)
    ), by(
        merged_l,
        first_part,
        second_part,
        move_the_offset_of_l(p, s, m1, m),
        move_the_offset_of_l_after(p, q, s, m2, m),
        one_more_block(lambda j: exp(s[j] - m), p, q),
    )
    assert (
        O
        == exp(m1 - m) * outputs(s, v, p, m1) + exp(m2 - m) * outputs_after(s, v, p, q, m2)
        == outputs(s, v, p, m) + exp(m2 - m) * outputs_after(s, v, p, q, m2)
        == outputs(s, v, p, m) + outputs_after(s, v, p, q, m)
        == outputs(s, v, p + q, m)
    ), by(
        merged_O,
        first_part,
        second_part,
        move_the_offset(p, s, v, m1, m),
        move_the_offset_after(p, q, s, v, m2, m),
        one_more_block(lambda j: exp(s[j] - m) * v[j], p, q),
    )
    return by()


def merged(x, y, m):
    """Two partial states x = (m1, l1, O1) and y = (m2, l2, O2), merged at the offset m."""
    m1, l1, O1 = x
    m2, l2, O2 = y
    return (m, exp(m1 - m) * l1 + exp(m2 - m) * l2, exp(m1 - m) * O1 + exp(m2 - m) * O2)


def same_state(x, y):
    """Two states are the same: offset, l and O."""
    return (x[0] == y[0]) & (x[1] == y[1]) & (x[2] == y[2])


@claim
def merge_is_associative(
    m1: Real,
    l1: Real,
    O1: Real,
    m2: Real,
    l2: Real,
    O2: Real,
    m3: Real,
    l3: Real,
    O3: Real,
    m12: Real,
    m23: Real,
    m: Real,
) -> same_state(
    merged(merged((m1, l1, O1), (m2, l2, O2), m12), (m3, l3, O3), m),
    merged((m1, l1, O1), merged((m2, l2, O2), (m3, l3, O3), m23), m),
):
    """Merging three states in either grouping, with any offsets in between, gives one state."""


@claim
def merge_is_commutative(
    m1: Real, l1: Real, O1: Real, m2: Real, l2: Real, O2: Real, m: Real
) -> same_state(merged((m1, l1, O1), (m2, l2, O2), m), merged((m2, l2, O2), (m1, l1, O1), m)):
    """Merging two states in either order gives the same state."""


@claim
def merge_with_nothing(m1: Real, l1: Real, O1: Real, m0: Real) -> same_state(
    merged((m1, l1, O1), (m0, 0, 0), m1), (m1, l1, O1)
):
    """A state of no keys, l = O = 0, at any offset m0 (minus infinity in floating point),
    changes nothing."""


# }}}


# {{{ (e) attention sinks


def softmax_with_sink(s, v, n, z):
    """Attention over the first n keys with a sink: exp(z) joins the normalizer only."""
    return sum(exp(s[j]) * v[j] for j in Fin[n]) / (exp(z) + sum(exp(s[j]) for j in Fin[n]))


def softmax_with_sink_after(s, v, a, n, z):
    """Attention over the n keys after the first a, with a sink: exp(z) joins the normalizer
    only."""
    return sum(exp(s[a + j]) * v[a + j] for j in Fin[n]) / (
        exp(z) + sum(exp(s[a + j]) for j in Fin[n])
    )


@claim
def sink_any_offset(n: Nat, s: Fn[Nat, Real], v: Fn[Nat, Real], z: Real, c: Real) -> (
    outputs(s, v, n, c) / (exp(z - c) + weights(s, n, c)) == softmax_with_sink(s, v, n, z)
):
    """With a sink, softmax still does not care which number is subtracted from the scores."""
    assert (
        outputs(s, v, n, c) / (exp(z - c) + weights(s, n, c))
        == exp(-c)
        * sum(exp(s[j]) * v[j] for j in Fin[n])
        / (exp(z - c) + exp(-c) * sum(exp(s[j]) for j in Fin[n]))
        == softmax_with_sink(s, v, n, z)
    ), by(offset_comes_out, offset_comes_out_of_l)
    return by()


@claim
def sink_any_offset_after(
    a: Nat, n: Nat, s: Fn[Nat, Real], v: Fn[Nat, Real], z: Real, c: Real
) -> (
    outputs_after(s, v, a, n, c) / (exp(z - c) + weights_after(s, a, n, c))
    == softmax_with_sink_after(s, v, a, n, z)
):
    """The same for the n keys after the first a."""
    assert (
        outputs_after(s, v, a, n, c) / (exp(z - c) + weights_after(s, a, n, c))
        == exp(-c)
        * sum(exp(s[a + j]) * v[a + j] for j in Fin[n])
        / (exp(z - c) + exp(-c) * sum(exp(s[a + j]) for j in Fin[n]))
        == softmax_with_sink_after(s, v, a, n, z)
    ), by(offset_comes_out_after, offset_comes_out_of_l_after)
    return by()


@condition
def state_with_sink(
    n: Nat,
    s: Fn[Nat, Real],
    v: Fn[Nat, Real],
    z: Real,
    m: Real,
    l: Real,
    O: Real,
    sum_of_weights: l == exp(z - m) + weights(s, n, m),
    weighted_values: O == outputs(s, v, n, m),
):
    """(m, l, O) is the state of the sink z and the first n keys: the sink is in l, not in O."""


@condition
def state_with_sink_after(
    a: Nat,
    n: Nat,
    s: Fn[Nat, Real],
    v: Fn[Nat, Real],
    z: Real,
    m: Real,
    l: Real,
    O: Real,
    sum_of_weights: l == exp(z - m) + weights_after(s, a, n, m),
    weighted_values: O == outputs_after(s, v, a, n, m),
):
    """(m, l, O) is the state of the sink z and the n keys after the first a."""


@claim
def sink_step(
    a: Nat,
    n: Nat,
    B: Nat,
    n_new: Nat,
    s: Fn[Nat, Real],
    v: Fn[Nat, Real],
    z: Real,
    m: Real,
    l: Real,
    O: Real,
    m_new: Real,
    l_new: Real,
    O_new: Real,
    grows: n_new == n + B,
    before: state_with_sink_after(a, n, s, v, z, m, l, O),
    rescale_l: l_new == exp(m - m_new) * l + weights_after(s, a + n, B, m_new),
    rescale_O: O_new == exp(m - m_new) * O + outputs_after(s, v, a + n, B, m_new),
) -> state_with_sink_after(a, n_new, s, v, z, m_new, l_new, O_new):
    """The same step with the sink in the state: it is rescaled with l and never added again."""
    assert (
        l_new
        == exp(m - m_new) * (exp(z - m) + weights_after(s, a, n, m))
        + weights_after(s, a + n, B, m_new)
        == exp(z - m_new)
        + exp(m - m_new) * weights_after(s, a, n, m)
        + weights_after(s, a + n, B, m_new)
        == exp(z - m_new) + weights_after(s, a, n, m_new) + weights_after(s, a + n, B, m_new)
        == exp(z - m_new) + weights_after(s, a, n + B, m_new)
        == exp(z - m_new) + weights_after(s, a, n_new, m_new)
    ), by(
        rescale_l,
        before,
        move_the_offset_of_l_after(a, n, s, m, m_new),
        one_more_block(lambda j: exp(s[a + j] - m_new), n, B),
        grows,
    )
    assert (
        O_new
        == exp(m - m_new) * outputs_after(s, v, a, n, m) + outputs_after(s, v, a + n, B, m_new)
        == outputs_after(s, v, a, n, m_new) + outputs_after(s, v, a + n, B, m_new)
        == outputs_after(s, v, a, n + B, m_new)
        == outputs_after(s, v, a, n_new, m_new)
    ), by(
        rescale_O,
        before,
        move_the_offset_after(a, n, s, v, m, m_new),
        one_more_block(lambda j: exp(s[a + j] - m_new) * v[a + j], n, B),
        grows,
    )
    return by()


@condition
def online_loop_with_sink(
    T: Nat,
    first: Nat,
    s: Fn[Nat, Real],
    v: Fn[Nat, Real],
    z: Real,
    width: Fn[Fin[T], Nat],
    seen: Fn[Fin[T + 1], Nat],
    m: Fn[Fin[T + 1], Real],
    l: Fn[Fin[T + 1], Real],
    O: Fn[Fin[T + 1], Real],
    start_with_the_sink: (seen[0] == 0) & (l[0] == exp(z - m[0])) & (O[0] == 0),
    keys_seen: all(seen[t + 1] == seen[t] + width[t] for t in Fin[T]),
    rescale_l: all(
        l[t + 1]
        == exp(m[t] - m[t + 1]) * l[t] + weights_after(s, first + seen[t], width[t], m[t + 1])
        for t in Fin[T]
    ),
    rescale_O: all(
        O[t + 1]
        == exp(m[t] - m[t + 1]) * O[t] + outputs_after(s, v, first + seen[t], width[t], m[t + 1])
        for t in Fin[T]
    ),
):
    """The online loop, started with the sink in l instead of empty: at the offset m[0] = z
    that is the kernel's start (m, l, O) = (z, 1, 0)."""


with online_loop_with_sink as (
    T, first, s, v, z, width, seen, m, l, O, start_with_the_sink, keys_seen, rescale_l, rescale_O
):

    @claim
    def every_key_seen_with_sink() -> all(
        state_with_sink_after(first, seen[t], s, v, z, m[t], l[t], O[t]) for t in Fin[T + 1]
    ):
        """After t blocks, the state holds the sink and the seen[t] keys from ``first``."""
        for t in every_key_seen_with_sink.conclusion.domain:
            if t == 0:
                yield by(start_with_the_sink)
            else:
                assert seen[t] == seen[t - 1] + width[t - 1], by(keys_seen[t - 1])
                yield by(
                    every_key_seen_with_sink.conclusion[t - 1],
                    rescale_l[t - 1],
                    rescale_O[t - 1],
                    sink_step(
                        first,
                        seen[t - 1],
                        width[t - 1],
                        seen[t],
                        s,
                        v,
                        z,
                        m[t - 1],
                        l[t - 1],
                        O[t - 1],
                        m[t],
                        l[t],
                        O[t],
                    ),
                )

    @claim
    def sink_softmax() -> O[T] / l[T] == softmax_with_sink_after(s, v, first, seen[T], z):
        """After the T blocks, O / l is attention with the sink over every key the blocks held."""
        assert O[T] / l[T] == outputs_after(s, v, first, seen[T], m[T]) / (
            exp(z - m[T]) + weights_after(s, first, seen[T], m[T])
        ), by(every_key_seen_with_sink.conclusion[T])
        return by(sink_any_offset_after)


@claim
def sink_merge(
    p: Nat,
    q: Nat,
    s: Fn[Nat, Real],
    v: Fn[Nat, Real],
    z: Real,
    m1: Real,
    l1: Real,
    O1: Real,
    m2: Real,
    l2: Real,
    O2: Real,
    m: Real,
    l: Real,
    O: Real,
    with_the_sink: state_with_sink(p, s, v, z, m1, l1, O1),
    without_it: state_of_keys_after(p, q, s, v, m2, l2, O2),
    merged_l: l == exp(m1 - m) * l1 + exp(m2 - m) * l2,
    merged_O: O == exp(m1 - m) * O1 + exp(m2 - m) * O2,
) -> state_with_sink(p + q, s, v, z, m, l, O):
    """A partial state that carries the sink merges with one that does not into the state of
    the sink and all p + q keys: the sink is counted once."""
    assert (
        l
        == exp(m1 - m) * (exp(z - m1) + weights(s, p, m1))
        + exp(m2 - m) * weights_after(s, p, q, m2)
        == exp(z - m) + exp(m1 - m) * weights(s, p, m1) + exp(m2 - m) * weights_after(s, p, q, m2)
        == exp(z - m) + weights(s, p, m) + exp(m2 - m) * weights_after(s, p, q, m2)
        == exp(z - m) + weights(s, p, m) + weights_after(s, p, q, m)
        == exp(z - m) + weights(s, p + q, m)
    ), by(
        merged_l,
        with_the_sink,
        without_it,
        move_the_offset_of_l(p, s, m1, m),
        move_the_offset_of_l_after(p, q, s, m2, m),
        one_more_block(lambda j: exp(s[j] - m), p, q),
    )
    assert (
        O
        == exp(m1 - m) * outputs(s, v, p, m1) + exp(m2 - m) * outputs_after(s, v, p, q, m2)
        == outputs(s, v, p, m) + exp(m2 - m) * outputs_after(s, v, p, q, m2)
        == outputs(s, v, p, m) + outputs_after(s, v, p, q, m)
        == outputs(s, v, p + q, m)
    ), by(
        merged_O,
        with_the_sink,
        without_it,
        move_the_offset(p, s, v, m1, m),
        move_the_offset_after(p, q, s, v, m2, m),
        one_more_block(lambda j: exp(s[j] - m) * v[j], p, q),
    )
    return by()


# }}}


# {{{ the loop in floating point


def _attention(scores, values, sink=-math.inf):
    """Attention over all the keys at once, in float64, as a reference, with ``sink``
    in the normalizer."""
    top = max(*scores, sink)
    w = [math.exp(x - top) for x in scores]
    return sum(wi * vi for wi, vi in zip(w, values, strict=True)) / (math.exp(sink - top) + sum(w))


def _scale(m, m_new):
    """exp(m - m_new), with the empty state's offset, minus infinity, giving 0."""
    return 0.0 if m == -math.inf else math.exp(m - m_new)


def _edges(first, stop, block):
    """The block boundaries of the keys first .. stop - 1 cut at multiples of ``block``: the
    first and the last block are partial when the range does not start or end at one."""
    return [first, *range((first // block + 1) * block, stop, block), stop]


def _online(scores, values, block, offset, start=(-math.inf, 0.0, 0.0), keys=None):
    """The online loop over blocks from the state ``start``; ``offset(m, block_scores)`` picks
    the next offset. ``keys`` is the range of keys to read, all of them by default, cut at
    multiples of ``block``. Returns the state (m, l, O)."""
    m, l, O = start
    first, stop = keys or (0, len(scores))
    edges = _edges(first, stop, block)
    for begin, end in zip(edges, edges[1:], strict=False):
        s_block, v_block = scores[begin:end], values[begin:end]
        m_new = offset(m, s_block)
        l = _scale(m, m_new) * l + sum(math.exp(x - m_new) for x in s_block)
        O = _scale(m, m_new) * O + sum(
            math.exp(x - m_new) * y for x, y in zip(s_block, v_block, strict=True)
        )
        m = m_new
    return m, l, O


def _merged(x, y):
    """Two partial states merged at the larger of their offsets, as a split-K kernel does."""
    m = max(x[0], y[0])
    return (
        m,
        _scale(x[0], m) * x[1] + _scale(y[0], m) * y[1],
        _scale(x[0], m) * x[2] + _scale(y[0], m) * y[2],
    )


def _running_max(m, s_block):
    return max(m, *s_block)


def _stale_max(m, s_block):
    """Move the offset only when the block's maximum is more than 8 above it."""
    top = max(s_block)
    return top if m == -math.inf or top - m > 8 else m


def _fixed_shift(m, s_block):
    return 4.0


def _report(what, state, reference):
    found = state[2] / state[1]
    print(f"{what}: {found:.15f}  differs by {abs(found - reference):.1e}")


if __name__ == "__main__":
    rng = random.Random(0)
    scores = [rng.uniform(-6, 6) for _ in range(1000)]
    values = [rng.uniform(-1, 1) for _ in range(1000)]
    reference = _attention(scores, values)
    print(f"attention over 1000 keys, all at once:       {reference:.15f}")
    for name, offset in (
        ("running maximum", _running_max),
        ("stale maximum  ", _stale_max),
        ("fixed shift 4  ", _fixed_shift),
    ):
        _report(f"online, blocks of 64, {name}", _online(scores, values, 64, offset), reference)
    first, second = scores[:600], scores[600:]
    split = _merged(
        _online(first, values[:600], 64, _running_max),
        _online(second, values[600:], 64, _running_max),
    )
    _report("split in two (600 + 400), merged    ", split, reference)

    z = 3.0
    reference = _attention(scores, values, sink=z)
    print(f"with a sink z = 3, all at once:              {reference:.15f}")
    _report(
        "online from (z, 1, 0), running max  ",
        _online(scores, values, 64, _running_max, (z, 1.0, 0.0)),
        reference,
    )
    split = _merged(
        _online(first, values[:600], 64, _running_max, (z, 1.0, 0.0)),
        _online(second, values[600:], 64, _running_max),
    )
    _report("split in two, the sink in the first ", split, reference)
    # a sliding window: the keys 37 .. 636, blocks cut at multiples of 64, so the first
    # block holds 27 keys and the last 61
    window = (37, 637)
    reference = _attention(scores[slice(*window)], values[slice(*window)], sink=z)
    _report(
        "window 37 .. 636, partial blocks, sink",
        _online(scores, values, 64, _running_max, (z, 1.0, 0.0), keys=window),
        reference,
    )
    print()
    print("Exact over the reals for any offset (any_offset); the offset only keeps exp in range.")
