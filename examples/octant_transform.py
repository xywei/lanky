"""Sign and permutation tricks from fast multipole codes, each checked as an identity.

A fast multipole method splits a cube into eight octants, and the reflections of the
cube turn many 8 x 8 tables of signs into three short passes. Turning the axes makes a
translation along x out of the one along z. These steps are algebra with exact
numbers. Lanky decides them by expanding both sides, without Lean:

    uv run lanky check examples/octant_transform.py

The loops run over a fixed ``range``, so each claim is about the size written here. A
claim for every size, or for every expansion order, is not covered this way.
"""

from __future__ import annotations

from lanky import Fin, Fn, Real, claim, real


def sign(i, j):
    """The entry of the 8 x 8 Walsh-Hadamard matrix: ``-1`` for an odd number of common bits."""
    return (-1) ** (i & j).bit_count()


def butterfly(q):
    """Three passes of four sums and four differences: 24 additions, not 56."""
    for bit in (1, 2, 4):
        q = [q[i - bit] - q[i] if i & bit else q[i] + q[i + bit] for i in range(8)]
    return q


@claim
def three_passes(q: Fn[Fin[8], Real]) -> all(
    butterfly(q)[i] == sum(sign(i, j) * q[j] for j in range(8)) for i in range(8)
):
    """The three passes are the full 8 x 8 transform."""


@claim
def twice_is_eight_times(q: Fn[Fin[8], Real]) -> all(
    butterfly(butterfly(q))[i] == 8 * q[i] for i in range(8)
):
    """The transform undoes itself, up to the factor 8."""


#: A quarter turn about the y axis, which takes z to x. All its entries are 0, 1 or -1.
TURN = ((0, 0, 1), (0, 1, 0), (-1, 0, 0))


def turned(T):
    """``TURN T TURN^T``: the table of a translation along z, turned into one along x."""
    axes = range(3)
    return [
        [sum(TURN[i][k] * T[k][m] * TURN[j][m] for k in axes for m in axes) for j in axes]
        for i in axes
    ]


@claim
def a_turn_only_moves_entries(T: Fn[Fin[3], Fin[3], Real]) -> all(
    turned(T)[i][j] == (-1) ** (i // 2 + j // 2) * T[2 - i][2 - j]
    for i in range(3)
    for j in range(3)
):
    """A turned table is the old one with entries moved and signs changed: no arithmetic."""


@claim
def half_a_turn_only_changes_signs(T: Fn[Fin[3], Fin[3], Real]) -> all(
    turned(turned(T))[i][j] == (-1) ** (i + j) * T[i][j] for i in range(3) for j in range(3)
):
    """Two quarter turns leave every entry in its place."""


@claim
def sectoral_harmonic(x: Real, y: Real) -> real((x + 1j * y) ** 3) == x * (x**2 - 3 * y**2):
    """The factor in x and y of the solid harmonics of order three."""
