"""Exact polynomial-ring algebra, differential identities, finite symmetry groups, and evidence.

Everything here uses exact arithmetic in ``Q(i)[X]`` via :mod:`lanky.polynomials` — zero
compiler dependencies, zero SymPy, zero floating-point approximation:

- **Differential operators** (:func:`diff`, :func:`grad`, :func:`div`, :func:`curl`,
  :func:`laplacian`): exact formal differentiation on polynomials and Python callables,
  working identically inside ``@claim`` symbolic tracing and concrete evaluation.
- **Finite symmetry groups & parity blocks** (:data:`B2`, :data:`B3`, :data:`Z2_2`,
  :data:`Z2_3`, :func:`sign_group`, :func:`hyperoctahedral_group`,
  :func:`walsh_hadamard_matrix`, :func:`walsh_hadamard_butterfly`, :func:`parity_blocks`,
  :func:`axial_rotation_x`, :func:`axial_rotation_y`, :func:`b3_quarter_sectors`).
- **Plugin evidence contract** (:class:`AlgebraRewrite`, :class:`AlgebraEvidence`,
  :class:`AlgebraOracle`, :func:`verify_rewrite`, :func:`export_evidence`) conforming to
  ``docs/plugin-evidence.md`` so downstream rewriters such as ``loopty.derive`` can
  discharge algebraic steps with independent decision-procedure evidence.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import pymbolic.primitives as prim

from lanky.ledger import Fact, Status
from lanky.polynomials import Gauss, Poly, scalar
from lanky.terms import Add, Comparison, Forall, LogicalAnd, Var, render

__all__ = [
    "ALGEBRA_CHECKER_VERSION",
    "ALGEBRA_SCHEMA",
    "B2",
    "B3",
    "Z2_2",
    "Z2_3",
    "AlgebraEvidence",
    "AlgebraOracle",
    "AlgebraRewrite",
    "FiniteGroup",
    "SignedPermutation",
    "axial_rotation_x",
    "axial_rotation_y",
    "b3_quarter_sectors",
    "curl",
    "diff",
    "div",
    "export_evidence",
    "grad",
    "hyperoctahedral_group",
    "is_parity_decoupled",
    "laplacian",
    "octant_points",
    "parity_blocks",
    "parity_character",
    "sign_group",
    "verify_rewrite",
    "walsh_hadamard_butterfly",
    "walsh_hadamard_matrix",
]

ALGEBRA_SCHEMA = 1
ALGEBRA_CHECKER_VERSION = 1


# {{{ exact evaluation & symbolic differential operators


def _eval_poly(poly: Poly, values: Mapping[str, Any]) -> Any:
    """Evaluate ``poly`` at ``values`` (either symbolic ``Var``/exprs or exact numbers)."""
    if not poly.terms:
        return 0
    is_symbolic = any(isinstance(v, prim.ExpressionNode) for v in values.values())
    if is_symbolic:
        return poly.to_expr(values)
    total: Any = 0
    for monomial, coeff in poly.terms:
        if not coeff.im:
            c_val: Any = coeff.re.numerator if coeff.re.denominator == 1 else coeff.re
        elif not coeff.re:
            c_val = complex(0, float(coeff.im))
        else:
            c_val = complex(float(coeff.re), float(coeff.im))
        term = c_val
        for name, power in monomial:
            term = term * (values[name] ** power)
        total = total + term
    return total


def _var_name(var: str | prim.Variable) -> str:
    if isinstance(var, str):
        return var
    if isinstance(var, prim.Variable):
        return var.name
    raise TypeError(f"expected variable name or Var, got {var!r}")


def _trace_callable(fn: Callable[..., Any], dim: int) -> tuple[tuple[str, ...], Any]:
    names = tuple(f"_lanky_d{i}" for i in range(dim))
    sym_vars = tuple(Var(name) for name in names)
    return names, fn(*sym_vars)


def _unpack_coords(coords: tuple[Any, ...]) -> tuple[Any, ...]:
    if len(coords) == 1 and isinstance(coords[0], tuple | list):
        return tuple(coords[0])
    return coords


def _sum_terms(parts: Sequence[Any], *, symbolic: bool) -> Any:
    """Sum ``parts`` keeping a lanky ``Add`` node whenever coordinates are symbolic."""
    if symbolic:
        return Add(tuple(parts))
    total = parts[0]
    for part in parts[1:]:
        total = total + part
    return total


def _diff_term(poly: Poly, binding: Mapping[str, Any], *, symbolic: bool) -> Any:
    """Evaluate ``poly`` keeping a lanky expression node when ``symbolic`` is True."""
    value = _eval_poly(poly, binding)
    if symbolic and not isinstance(value, prim.ExpressionNode):
        return Add((value,))
    return value
def _diff_poly_or_expr(expr: Any, var: str | prim.Variable, order: int) -> Any:
    name = _var_name(var)
    if isinstance(expr, Poly):
        return expr.diff(name, order)
    poly = scalar(expr)
    derived = poly.diff(name, order)
    var_map: dict[str, Any] = {}
    if isinstance(var, Var):
        var_map[name] = var
    for free in derived.names():
        var_map.setdefault(free, Var(free))
    return derived.to_expr(var_map)


def diff(target: Any, var_or_axis: str | int | prim.Variable, order: int = 1) -> Any:
    """Exact formal partial derivative of a polynomial, expression, or Python callable.

    - ``diff(poly_or_expr, x, order=1)`` differentiates a :class:`Poly` or symbolic
      expression with respect to ``x``.
    - ``diff(fn, axis, order=1)`` returns a callable computing ``∂^order fn / ∂x_axis^order``
      that works identically on symbolic ``Var`` arguments (inside ``@claim``) and
      concrete numbers (during property testing and faithful-reading checks).
    """
    if order < 0:
        raise ValueError(f"derivative order must be nonnegative, not {order}")
    if callable(target) and not isinstance(target, Poly | prim.ExpressionNode):
        if not isinstance(var_or_axis, int) or isinstance(var_or_axis, bool):
            raise TypeError(
                f"diff(fn, axis, ...) expects an integer axis for a callable, got {var_or_axis!r}"
            )
        axis = var_or_axis

        def derived(*args: Any) -> Any:
            coords = _unpack_coords(args)
            if not 0 <= axis < len(coords):
                raise IndexError(f"axis {axis} out of range for {len(coords)} coordinates")
            names, raw = _trace_callable(target, len(coords))
            binding = dict(zip(names, coords, strict=True))
            if isinstance(raw, tuple | list):
                out = [_eval_poly(scalar(comp).diff(names[axis], order), binding) for comp in raw]
                return tuple(out) if isinstance(raw, tuple) else out
            return _eval_poly(scalar(raw).diff(names[axis], order), binding)

        return derived
    if isinstance(var_or_axis, int):
        raise TypeError("diff(expr, var, ...) expects a variable name or Var")
    return _diff_poly_or_expr(target, var_or_axis, order)


def grad(target: Any, *coords: Any) -> Any:
    """Exact polynomial gradient ``(∂f/∂x_0, ..., ∂f/∂x_{d-1})``.

    Works on a callable ``f(x_0, ..., x_{d-1})`` (returning a callable if no coordinates
    are supplied, or evaluating at ``coords``) and on a ``Poly``/symbolic expression
    ``grad(expr, x, y, z)`` or ``grad(expr, (x, y, z))``.
    """
    if callable(target) and not isinstance(target, Poly | prim.ExpressionNode):
        if not coords:
            return lambda *xs: grad(target, *xs)
        pts = _unpack_coords(coords)
        names, raw = _trace_callable(target, len(pts))
        poly = scalar(raw)
        binding = dict(zip(names, pts, strict=True))
        return tuple(_eval_poly(poly.diff(name, 1), binding) for name in names)
    variables = _unpack_coords(coords)
    if not variables:
        raise ValueError("grad requires at least one coordinate variable")
    return tuple(_diff_poly_or_expr(target, var, 1) for var in variables)


def div(target: Any, *coords: Any) -> Any:
    """Exact polynomial divergence ``sum(∂u_i/∂x_i)`` of a vector field."""
    if callable(target) and not isinstance(target, Poly | prim.ExpressionNode):
        if not coords:
            return lambda *xs: div(target, *xs)
        pts = _unpack_coords(coords)
        names, raw = _trace_callable(target, len(pts))
        if not isinstance(raw, tuple | list) or len(raw) != len(pts):
            raise ValueError(
                f"div expects a vector field of length {len(pts)}, got {type(raw).__name__}"
            )
        binding = dict(zip(names, pts, strict=True))
        symbolic = any(isinstance(v, prim.ExpressionNode) for v in pts)
        parts = [
            _eval_poly(scalar(comp).diff(name, 1), binding)
            for comp, name in zip(raw, names, strict=True)
        ]
        return _sum_terms(parts, symbolic=symbolic)
    variables = _unpack_coords(coords)
    if not isinstance(target, tuple | list) or len(target) != len(variables):
        raise ValueError("div expects a vector of expressions matching the coordinate variables")
    if all(isinstance(c, Poly) for c in target):
        return Poly.total(
            c.diff(_var_name(v), 1) for c, v in zip(target, variables, strict=True)
        )
    parts = [
        _diff_poly_or_expr(comp, var, 1) for comp, var in zip(target, variables, strict=True)
    ]
    total = parts[0]
    for part in parts[1:]:
        total = total + part
    return total


def curl(target: Any, *coords: Any) -> Any:
    """Exact 3D polynomial curl ``(∂u_z/∂y - ∂u_y/∂z, ∂u_x/∂z - ∂u_z/∂x, ∂u_y/∂x - ∂u_x/∂y)``."""
    if callable(target) and not isinstance(target, Poly | prim.ExpressionNode):
        if not coords:
            return lambda *xs: curl(target, *xs)
        pts = _unpack_coords(coords)
        if len(pts) != 3:
            raise ValueError(f"curl is defined in 3D, got {len(pts)} coordinates")
        names, raw = _trace_callable(target, 3)
        if not isinstance(raw, tuple | list) or len(raw) != 3:
            raise ValueError("curl expects a 3-component vector field")
        ux, uy, uz = (scalar(c) for c in raw)
        nx, ny, nz = names
        binding = dict(zip(names, pts, strict=True))
        symbolic = any(isinstance(v, prim.ExpressionNode) for v in pts)
        return (
            _diff_term(uz.diff(ny, 1) - uy.diff(nz, 1), binding, symbolic=symbolic),
            _diff_term(ux.diff(nz, 1) - uz.diff(nx, 1), binding, symbolic=symbolic),
            _diff_term(uy.diff(nx, 1) - ux.diff(ny, 1), binding, symbolic=symbolic),
        )
    variables = _unpack_coords(coords)
    if len(variables) != 3 or not isinstance(target, tuple | list) or len(target) != 3:
        raise ValueError("curl expects a 3-component vector and 3 coordinate variables")
    vx, vy, vz = variables
    ux, uy, uz = target
    return (
        _diff_poly_or_expr(uz, vy, 1) - _diff_poly_or_expr(uy, vz, 1),
        _diff_poly_or_expr(ux, vz, 1) - _diff_poly_or_expr(uz, vx, 1),
        _diff_poly_or_expr(uy, vx, 1) - _diff_poly_or_expr(ux, vy, 1),
    )


def laplacian(target: Any, *coords: Any) -> Any:
    """Exact polynomial Laplacian ``sum(∂²f/∂x_i²)`` on a scalar or vector field."""
    if callable(target) and not isinstance(target, Poly | prim.ExpressionNode):
        if not coords:
            return lambda *xs: laplacian(target, *xs)
        pts = _unpack_coords(coords)
        names, raw = _trace_callable(target, len(pts))
        binding = dict(zip(names, pts, strict=True))
        symbolic = any(isinstance(v, prim.ExpressionNode) for v in pts)

        def lap_one(expr: Any) -> Any:
            poly = scalar(expr)
            parts = [_eval_poly(poly.diff(name, 2), binding) for name in names]
            return _sum_terms(parts, symbolic=symbolic)

        if isinstance(raw, tuple | list):
            out = [lap_one(comp) for comp in raw]
            return tuple(out) if isinstance(raw, tuple) else out
        return lap_one(raw)
    variables = _unpack_coords(coords)
    if not variables:
        raise ValueError("laplacian requires at least one coordinate variable")
    if isinstance(target, tuple | list):
        out = [laplacian(comp, *variables) for comp in target]
        return tuple(out) if isinstance(target, tuple) else out
    if isinstance(target, Poly):
        return Poly.total(target.diff(_var_name(v), 2) for v in variables)
    parts = [_diff_poly_or_expr(target, var, 2) for var in variables]
    total = parts[0]
    for part in parts[1:]:
        total = total + part
    return total


# }}}


# {{{ named finite groups (B_2, B_3, Z_2^d), orbits, and parity blocks


@dataclass(frozen=True)
class SignedPermutation:
    """An element of the hyperoctahedral group ``B_d``: ``(g · x)[i] = signs[i] * x[perm[i]]``."""

    perm: tuple[int, ...]
    signs: tuple[int, ...]

    def __post_init__(self) -> None:
        d = len(self.perm)
        if len(self.signs) != d or sorted(self.perm) != list(range(d)):
            raise ValueError(f"invalid signed permutation: perm={self.perm}, signs={self.signs}")
        if any(s not in (-1, 1) for s in self.signs):
            raise ValueError(f"signs must be +1 or -1, got {self.signs}")

    @property
    def dim(self) -> int:
        return len(self.perm)

    def is_identity(self) -> bool:
        return self.perm == tuple(range(self.dim)) and all(s == 1 for s in self.signs)

    def apply(self, vec: Sequence[Any]) -> tuple[Any, ...]:
        """Action ``g · vec`` on a coordinate tuple or symbolic vector."""
        if len(vec) != self.dim:
            raise ValueError(f"expected vector of length {self.dim}, got {len(vec)}")
        return tuple(
            vec[p] if s == 1 else -vec[p] for p, s in zip(self.perm, self.signs, strict=True)
        )

    def to_matrix(self) -> tuple[tuple[int, ...], ...]:
        """Exact ``d x d`` signed-permutation matrix ``M`` with ``M @ x == self.apply(x)``."""
        d = self.dim
        return tuple(
            tuple(self.signs[i] if j == self.perm[i] else 0 for j in range(d))
            for i in range(d)
        )

    def inverse(self) -> SignedPermutation:
        """Exact group inverse ``g^{-1} = g^T``."""
        d = self.dim
        inv_perm = [0] * d
        inv_signs = [0] * d
        for i, (p, s) in enumerate(zip(self.perm, self.signs, strict=True)):
            inv_perm[p] = i
            inv_signs[p] = s
        return SignedPermutation(tuple(inv_perm), tuple(inv_signs))

    def __matmul__(self, other: SignedPermutation) -> SignedPermutation:
        """Group composition ``(self @ other).apply(x) == self.apply(other.apply(x))``."""
        if self.dim != other.dim:
            raise ValueError(f"cannot compose dimensions {self.dim} and {other.dim}")
        return SignedPermutation(
            perm=tuple(other.perm[p] for p in self.perm),
            signs=tuple(s * other.signs[p] for p, s in zip(self.perm, self.signs, strict=True)),
        )

    def apply_poly(self, poly: Poly, var_names: Sequence[str | prim.Variable]) -> Poly:
        """Pullback action ``(g · f)(x) = f(g · x)`` on a polynomial."""
        names = [_var_name(v) for v in var_names]
        if len(names) != self.dim:
            raise ValueError(f"expected {self.dim} variable names, got {len(names)}")
        vars_poly = [Poly.variable(n) for n in names]
        mapped = self.apply(vars_poly)
        return poly.substitute_many(dict(zip(names, mapped, strict=True)))


@dataclass(frozen=True)
class FiniteGroup:
    """A finite group of signed permutations acting on ``R^dim``."""

    name: str
    dim: int
    elements: tuple[SignedPermutation, ...]

    @property
    def order(self) -> int:
        return len(self.elements)

    def orbit(self, point: Sequence[Any]) -> tuple[tuple[Any, ...], ...]:
        """The distinct points ``{g · point : g in G}``, canonically sorted."""
        pts = {g.apply(point) for g in self.elements}
        return tuple(sorted(pts))

    def orbits(self, points: Iterable[Sequence[Any]]) -> tuple[tuple[tuple[Any, ...], ...], ...]:
        """Partition ``points`` into disjoint orbits under this group."""
        remaining = {tuple(p) for p in points}
        found: list[tuple[tuple[Any, ...], ...]] = []
        while remaining:
            seed = min(remaining)
            orb = tuple(sorted(p for p in self.orbit(seed) if p in remaining))
            found.append(orb)
            remaining.difference_update(orb)
        return tuple(sorted(found))

    def stabilizer(self, point: Sequence[Any]) -> tuple[SignedPermutation, ...]:
        """Elements ``g in G`` with ``g · point == point``."""
        target = tuple(point)
        return tuple(g for g in self.elements if g.apply(target) == target)

    def is_invariant(self, target: Any, *var_names: str | prim.Variable) -> bool:
        """Whether ``target`` (a ``Poly``, expression, or callable) is invariant under ``G``."""
        poly, names = _as_poly_and_names(target, var_names, self.dim)
        return all(g.apply_poly(poly, names) == poly for g in self.elements)

    def orbit_average(self, target: Any, *var_names: str | prim.Variable) -> Poly:
        """Exact Reynolds projection ``(1 / |G|) * sum(g · f for g in G)``."""
        poly, names = _as_poly_and_names(target, var_names, self.dim)
        total = Poly.total(g.apply_poly(poly, names) for g in self.elements)
        return total * Poly.constant(Gauss(Fraction(1, self.order)))


def _as_poly_and_names(
    target: Any, var_names: tuple[str | prim.Variable, ...], dim: int
) -> tuple[Poly, tuple[str, ...]]:
    if callable(target) and not isinstance(target, Poly | prim.ExpressionNode):
        names = tuple(_var_name(v) for v in var_names) if var_names else tuple(
            f"x{i}" for i in range(dim)
        )
        if len(names) != dim:
            raise ValueError(f"expected {dim} variable names, got {len(names)}")
        expr = target(*(Var(n) for n in names))
        return scalar(expr), names
    names = tuple(_var_name(v) for v in var_names)
    if len(names) != dim:
        raise ValueError(f"expected {dim} variable names, got {len(names)}")
    return scalar(target), names


def sign_group(dim: int) -> FiniteGroup:
    """The sign-flip group ``Z_2^dim`` of order ``2**dim``."""
    if dim < 1:
        raise ValueError(f"dimension must be >= 1, got {dim}")
    identity = tuple(range(dim))
    elems = tuple(
        SignedPermutation(identity, signs)
        for signs in itertools.product((1, -1), repeat=dim)
    )
    return FiniteGroup(name=f"Z_2^{dim}", dim=dim, elements=elems)


def hyperoctahedral_group(dim: int) -> FiniteGroup:
    """The hyperoctahedral (signed-permutation) group ``B_dim`` of order ``2**dim * dim!``."""
    if dim < 1:
        raise ValueError(f"dimension must be >= 1, got {dim}")
    elems = tuple(
        SignedPermutation(perm, signs)
        for perm in itertools.permutations(range(dim))
        for signs in itertools.product((1, -1), repeat=dim)
    )
    return FiniteGroup(name=f"B_{dim}", dim=dim, elements=elems)


Z2_2 = sign_group(2)
Z2_3 = sign_group(3)
B2 = hyperoctahedral_group(2)
B3 = hyperoctahedral_group(3)


def parity_character(mask: int, index: int) -> int:
    """Walsh–Hadamard character ``(-1)**popcount(mask & index)`` of ``Z_2^d``."""
    return -1 if (mask & index).bit_count() & 1 else 1


def walsh_hadamard_matrix(dim: int) -> tuple[tuple[int, ...], ...]:
    """Exact ``2**dim x 2**dim`` Walsh–Hadamard matrix ``H_d`` with ``H_d H_d^T = 2**dim I``."""
    if dim < 1:
        raise ValueError(f"dimension must be >= 1, got {dim}")
    size = 1 << dim
    return tuple(
        tuple(parity_character(i, j) for j in range(size))
        for i in range(size)
    )


def walsh_hadamard_butterfly(q: Sequence[Any], dim: int) -> list[Any]:
    """``dim``-pass Walsh–Hadamard butterfly transform on a vector of length ``2**dim``."""
    size = 1 << dim
    if len(q) != size:
        raise ValueError(f"expected vector of length {size}, got {len(q)}")
    current = list(q)
    for stage in range(dim):
        bit = 1 << stage
        current = [
            current[i - bit] - current[i] if i & bit else current[i] + current[i + bit]
            for i in range(size)
        ]
    return current


def parity_blocks(target: Any, *var_names: str | prim.Variable) -> dict[tuple[int, ...], Poly]:
    """Decompose a polynomial in ``d`` variables into its exact ``Z_2^d`` parity blocks.

    Each block ``sigma in {0, 1}^d`` collects all monomials whose exponent parity along
    axis ``k`` equals ``sigma[k]``, so ``p_sigma(g · x) = chi_sigma(g) * p_sigma(x)``
    for every sign flip ``g in Z_2^d`` and ``sum(blocks.values()) == p``.
    """
    names = tuple(_var_name(v) for v in var_names)
    if not names:
        raise ValueError("parity_blocks requires at least one variable name")
    if callable(target) and not isinstance(target, Poly | prim.ExpressionNode):
        poly = scalar(target(*(Var(n) for n in names)))
    else:
        poly = scalar(target)
    buckets: dict[tuple[int, ...], list[tuple[tuple[tuple[str, int], ...], Gauss]]] = {
        sigma: [] for sigma in itertools.product((0, 1), repeat=len(names))
    }
    for monomial, coeff in poly.terms:
        powers = dict(monomial)
        sigma = tuple(powers.get(name, 0) & 1 for name in names)
        buckets[sigma].append((monomial, coeff))
    return {sigma: Poly.of(items) for sigma, items in buckets.items()}


def is_parity_decoupled(matrix: Sequence[Sequence[Any]], dim: int) -> bool:
    """Whether ``H_d M H_d^T`` is exact diagonal (zero off-diagonal parity blocks)."""
    size = 1 << dim
    if len(matrix) != size or any(len(row) != size for row in matrix):
        raise ValueError(f"expected a {size}x{size} matrix")
    H = walsh_hadamard_matrix(dim)
    M = [[scalar(entry) for entry in row] for row in matrix]
    # Compute transformed = H @ M @ H^T (H is symmetric)
    for a in range(size):
        for b in range(size):
            if a == b:
                continue
            entry = Poly.total(
                M[i][j] * Poly.constant(Gauss(Fraction(H[a][i] * H[b][j])))
                for i in range(size)
                for j in range(size)
            )
            if entry:
                return False
    return True


def axial_rotation_x() -> SignedPermutation:
    """Quarter turn in ``B_3`` about the y-axis taking ``z`` to ``x`` (``T_x = C T_z C^T``)."""
    return SignedPermutation(perm=(2, 1, 0), signs=(1, 1, -1))


def axial_rotation_y() -> SignedPermutation:
    """Quarter turn in ``B_3`` about the x-axis taking ``z`` to ``y`` (``T_y = C_y T_z C_y^T``)."""
    return SignedPermutation(perm=(0, 2, 1), signs=(1, 1, -1))


def octant_points(dim: int = 3) -> tuple[tuple[int, ...], ...]:
    """All ``2**dim`` sign-octant corners ``{+1, -1}^dim``."""
    return tuple(itertools.product((-1, 1), repeat=dim))


def b3_quarter_sectors() -> tuple[tuple[tuple[int, int, int], ...], ...]:
    """The four ``B_2``-symmetric quarter-sectors partitioning the eight 3D octants."""
    # Group octants by horizontal (x, y) quadrant, pairing z = +1 and z = -1.
    return (
        ((1, 1, -1), (1, 1, 1)),
        ((-1, 1, -1), (-1, 1, 1)),
        ((-1, -1, -1), (-1, -1, 1)),
        ((1, -1, -1), (1, -1, 1)),
    )


# }}}


# {{{ plugin evidence contract for downstream rewriters (e.g. loopty.derive)


def _and_terms(items: Sequence[Any]) -> Any:
    if len(items) == 1:
        return items[0]
    return LogicalAnd(tuple(items))


@dataclass(frozen=True)
class AlgebraRewrite:
    """An algebraic equivalence obligation suitable for :class:`AlgebraOracle`.

    Conforms to ``docs/plugin-evidence.md``: carries the exact symbolic ``lhs`` and
    ``rhs``, variable ``sorts``, equational/nonzero ``assumptions``, input/output
    identities to prevent stale replay, ``schema``, ``scope``, and prerequisite
    ``rests_on`` fact IDs.
    """

    lhs: Any
    rhs: Any
    sorts: Mapping[str, Any]
    assumptions: tuple[Any, ...] = ()
    input_id: str = ""
    output_id: str = ""
    schema: int = ALGEBRA_SCHEMA
    scope: str = "polynomial-ring"
    rests_on: tuple[str, ...] = ()

    def to_term(self) -> Any:
        """Build the canonical ``lanky`` universal equation term for this rewrite."""
        if isinstance(self.lhs, tuple | list) and isinstance(self.rhs, tuple | list):
            if len(self.lhs) != len(self.rhs):
                raise ValueError(
                    f"lhs length {len(self.lhs)} does not match rhs length {len(self.rhs)}"
                )
            if not self.lhs:
                raise ValueError("lhs and rhs tuples must be non-empty")
            body = _and_terms(
                [Comparison(a, "==", b) for a, b in zip(self.lhs, self.rhs, strict=True)]
            )
        else:
            body = Comparison(self.lhs, "==", self.rhs)
        guard = _and_terms(self.assumptions) if self.assumptions else None
        binders = tuple((Var(name), sort) for name, sort in self.sorts.items())
        return Forall(binders, body, guard) if binders else body


@dataclass(frozen=True)
class AlgebraEvidence:
    """JSON-serializable decision-procedure evidence record conforming to ``plugin-evidence.md``."""

    schema: int
    checker: str
    checker_version: int
    trust_class: str
    status: str
    numeric_semantics: str
    input_id: str
    output_id: str
    evidence_scope: str
    polynomial_equations: int
    polynomial_hypotheses: int
    counterexample: dict[str, Any] | None
    declined: str | None
    rests_on: tuple[str, ...]
    fact_id: str

    def to_dict(self) -> dict[str, Any]:
        """Plain JSON-serializable dictionary for downstream tool consumption."""
        return {
            "schema": self.schema,
            "checker": self.checker,
            "checker_version": self.checker_version,
            "trust_class": self.trust_class,
            "status": self.status,
            "numeric_semantics": self.numeric_semantics,
            "input_id": self.input_id,
            "output_id": self.output_id,
            "evidence_scope": self.evidence_scope,
            "polynomial_equations": self.polynomial_equations,
            "polynomial_hypotheses": self.polynomial_hypotheses,
            "counterexample": self.counterexample,
            "declined": self.declined,
            "rests_on": list(self.rests_on),
            "fact_id": self.fact_id,
        }


class AlgebraOracle:
    """Decision-procedure oracle checking :class:`AlgebraRewrite` plugin obligations."""

    name = "algebra"

    def __init__(self, steps: int | None = None) -> None:
        self.steps = steps

    def trust_class(self) -> str:
        return "decision-procedure"

    def can_establish(self, fact: Fact, /) -> bool:
        return isinstance(fact.term, AlgebraRewrite)

    def establish(self, fact: Fact, /) -> Fact:
        from lanky.oracles.polynomials import STEPS, PolynomialOracle

        record = fact.term
        if not isinstance(record, AlgebraRewrite):
            return fact.with_status(fact.status, declined="algebra: not an AlgebraRewrite")
        if record.schema != ALGEBRA_SCHEMA:
            return fact.with_status(
                fact.status,
                declined=(
                    f"algebra: unsupported evidence schema {record.schema} "
                    f"(expected {ALGEBRA_SCHEMA})"
                ),
            )
        try:
            term = record.to_term()
        except ValueError as exc:
            return fact.with_status(fact.status, declined=f"algebra: {exc}")
        inner_fact = Fact(
            id=fact.id,
            kind=fact.kind,
            statement=render(term),
            term=term,
            owner=fact.owner,
            rests_on=fact.rests_on,
        )
        oracle = PolynomialOracle(STEPS if self.steps is None else self.steps)
        result = oracle.establish(inner_fact) if oracle.can_establish(inner_fact) else None
        common = {
            "evidence_scope": record.scope,
            "checker_version": ALGEBRA_CHECKER_VERSION,
            "numeric_semantics": "exact",
            "input_id": record.input_id,
            "output_id": record.output_id,
            "trust_class": self.trust_class(),
        }
        if result is None:
            return fact.with_status(
                fact.status,
                declined="algebra: expression is outside the exact polynomial fragment",
                **common,
            )
        extra = {
            k: v
            for k, v in result.provenance.items()
            if k
            in (
                "polynomial_equations",
                "polynomial_hypotheses",
                "counterexample",
                "reason",
                "declined",
                "too_long",
            )
        }
        if result.status is Status.DECIDED:
            return fact.with_status(Status.DECIDED, self.name, **common, **extra)
        if result.status is Status.REFUTED:
            return fact.with_status(Status.REFUTED, self.name, **common, **extra)
        return fact.with_status(fact.status, **common, **extra)


def export_evidence(
    fact: Fact,
    *,
    input_id: str = "",
    output_id: str = "",
    scope: str = "polynomial-ring",
) -> AlgebraEvidence:
    """Export an established polynomial/algebra ``Fact`` as :class:`AlgebraEvidence`."""
    prov = fact.provenance
    return AlgebraEvidence(
        schema=ALGEBRA_SCHEMA,
        checker=fact.decided_by or "algebra",
        checker_version=int(prov.get("checker_version", ALGEBRA_CHECKER_VERSION)),
        trust_class=str(prov.get("trust_class", "decision-procedure")),
        status=fact.status.value,
        numeric_semantics=str(prov.get("numeric_semantics", "exact")),
        input_id=str(prov.get("input_id", input_id)),
        output_id=str(prov.get("output_id", output_id)),
        evidence_scope=str(prov.get("evidence_scope", scope)),
        polynomial_equations=int(prov.get("polynomial_equations", 0)),
        polynomial_hypotheses=int(prov.get("polynomial_hypotheses", 0)),
        counterexample=prov.get("counterexample"),
        declined=prov.get("declined"),
        rests_on=fact.rests_on,
        fact_id=fact.id,
    )


def verify_rewrite(
    rewrite: AlgebraRewrite,
    *,
    fact_id: str = "algebra:rewrite",
    owner: str = "algebra_rewrite",
    steps: int | None = None,
) -> tuple[Fact, AlgebraEvidence]:
    """Check ``rewrite`` independently and return ``(established_fact, evidence)``."""
    statement = render(rewrite.to_term()) if rewrite.schema == ALGEBRA_SCHEMA else "algebra rewrite"
    fact = Fact(
        id=fact_id,
        kind="algebra",
        statement=statement,
        term=rewrite,
        owner=owner,
        rests_on=rewrite.rests_on,
    )
    established = AlgebraOracle(steps=steps).establish(fact)
    evidence = export_evidence(
        established,
        input_id=rewrite.input_id,
        output_id=rewrite.output_id,
        scope=rewrite.scope,
    )
    return established, evidence


# }}}
