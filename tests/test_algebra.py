"""Polynomial-ring equational hypotheses, differential identities, finite groups & evidence."""

from __future__ import annotations

import json
from fractions import Fraction

import lanky
from conftest import claims
from lanky import Complex, Fin, Fn, Real, claim, conj, imag, real
from lanky.algebra import (
    ALGEBRA_CHECKER_VERSION,
    ALGEBRA_SCHEMA,
    B2,
    B3,
    Z2_2,
    Z2_3,
    AlgebraOracle,
    AlgebraRewrite,
    axial_rotation_x,
    axial_rotation_y,
    b3_quarter_sectors,
    curl,
    diff,
    div,
    export_evidence,
    grad,
    is_parity_decoupled,
    laplacian,
    octant_points,
    parity_blocks,
    parity_character,
    sign_group,
    verify_rewrite,
    walsh_hadamard_butterfly,
    walsh_hadamard_matrix,
)
from lanky.check import establish
from lanky.ledger import Fact, Ledger, Status
from lanky.oracles.polynomials import PolynomialOracle
from lanky.polynomials import Poly, ideal_basis, reduce_modulo, scalar
from lanky.terms import Forall, Var, render

a, b, c, s, x, y, z, w, r2 = map(Var, ("a", "b", "c", "s", "x", "y", "z", "w", "r2"))


def ask(goal, guard=None, **sorts) -> Fact | None:
    binders = tuple((Var(name), sort) for name, sort in sorts.items())
    term = Forall(binders, goal, guard) if binders else goal
    fact = Fact(id="claim:asked", kind="claim", statement=render(term), term=term, owner="asked")
    oracle = PolynomialOracle()
    return oracle.establish(fact) if oracle.can_establish(fact) else None


# {{{ 1. Equational hypotheses & polynomial ideal reduction


def test_equational_hypotheses_linear_and_chained() -> None:
    res = ask(x**2 == y**2, x == y, x=Real, y=Real)
    assert res is not None and res.status is Status.DECIDED
    assert res.provenance["polynomial_hypotheses"] == 1

    # Chained substitution: factored solid harmonic A_3^1(z, r^2) * x
    res2 = ask(
        (5 * z**2 - r2) * x == 4 * x * z**2 - x**3 - x * y**2,
        r2 == x**2 + y**2 + z**2,
        x=Real,
        y=Real,
        z=Real,
        r2=Real,
    )
    assert res2 is not None and res2.status is Status.DECIDED


def test_equational_hypotheses_nonlinear_ideal_reduction() -> None:
    # Trigonometric unit circle c^2 + s^2 == 1
    res = ask(
        (c**2 - s**2) ** 2 + (2 * c * s) ** 2 == 1,
        c**2 + s**2 == 1,
        c=Real,
        s=Real,
    )
    assert res is not None and res.status is Status.DECIDED

    res2 = ask(c**4 - s**4 == c**2 - s**2, c**2 + s**2 == 1, c=Real, s=Real)
    assert res2 is not None and res2.status is Status.DECIDED


def test_equational_hypotheses_prove_divisors_nonzero() -> None:
    res = ask((a + 1) / x - 1 / x == a / x, x == 1, a=Real, x=Real)
    assert res is not None and res.status is Status.DECIDED

    res2 = ask(
        (x**2 + y**2) / (x**2 + y**2) == 1,
        x**2 + y**2 == 1,
        x=Real,
        y=Real,
    )
    assert res2 is not None and res2.status is Status.DECIDED


def test_equational_hypotheses_complex_split() -> None:
    res = ask(conj(z) == conj(w), z == w, z=Complex, w=Complex)
    assert res is not None and res.status is Status.DECIDED
    res2 = ask(real(z) ** 2 + imag(z) ** 2 == real(w * conj(w)), z == w, z=Complex, w=Complex)
    assert res2 is not None and res2.status is Status.DECIDED


def test_equational_hypotheses_soundness_and_vacuity_guard() -> None:
    # Insufficient equation: x + y == 1 does NOT imply x^2 == y^2
    insufficient = ask(x**2 == y**2, x + y == 1, x=Real, y=Real)
    assert insufficient is not None and insufficient.status is Status.ASSUMED
    assert "differ by" in insufficient.provenance["declined"]

    # Inconsistent equational hypotheses (x == 0 & x == 1) must NOT silently decide false goals
    inconsistent = ask(y == y + 1, (x == 0) & (x == 1), x=Real, y=Real)
    assert inconsistent is not None and inconsistent.status is Status.ASSUMED


def test_poly_ideal_basis_and_reduction_direct() -> None:
    subs, basis, inconsistent = ideal_basis(
        [scalar(c**2 + s**2 - 1), scalar(r2 - (c**2 + s**2))]
    )
    assert not inconsistent
    assert reduce_modulo(scalar(r2 - 1), subs, basis) == Poly()
    assert reduce_modulo(scalar(c**4 - s**4 - (c**2 - s**2)), subs, basis) == Poly()


# }}}


# {{{ 2. Symbolic differential identities (Stokes / Lamb & solid harmonics)


def _lamb_p2(x, y, z):
    return x**2 - y**2


def _lamb_u2(x, y, z):
    # Lamb's 3D Stokes velocity for degree-n solid harmonic p_n (n = 2):
    # u = (n + 3)/(2(n+1)(2n+3)) r^2 grad(p_n) - n/((n+1)(2n+3)) x p_n
    # For n = 2: c1 = 5/42, c2 = 2/21 = 4/42.
    r_sq = x**2 + y**2 + z**2
    p = _lamb_p2(x, y, z)
    gx, gy, gz = grad(_lamb_p2, x, y, z)
    c1 = Fraction(5, 42)
    c2 = Fraction(2, 21)
    return (c1 * r_sq * gx - c2 * x * p, c1 * r_sq * gy - c2 * y * p, c1 * r_sq * gz - c2 * z * p)


def _lamb_p3(x, y, z):
    return x * y * z


def _lamb_u3(x, y, z):
    # n = 3: c1 = 6/(2*4*9) = 1/12, c2 = 3/(4*9) = 1/12
    r_sq = x**2 + y**2 + z**2
    p = _lamb_p3(x, y, z)
    gx, gy, gz = grad(_lamb_p3, x, y, z)
    c1 = Fraction(1, 12)
    c2 = Fraction(1, 12)
    return (c1 * r_sq * gx - c2 * x * p, c1 * r_sq * gy - c2 * y * p, c1 * r_sq * gz - c2 * z * p)


def test_lamb_3d_stokes_and_harmonic_identities_decided() -> None:
    @claim
    def p2_harmonic(x: Real, y: Real, z: Real) -> laplacian(_lamb_p2, x, y, z) == 0:
        """Degree-2 solid harmonic is harmonic."""

    @claim
    def stokes_n2_incompressible(x: Real, y: Real, z: Real) -> div(_lamb_u2, x, y, z) == 0:
        """Lamb's 3D Stokes velocity (n=2) is divergence-free."""

    @claim
    def stokes_n2_momentum(x: Real, y: Real, z: Real) -> all(
        laplacian(_lamb_u2, x, y, z)[i] == grad(_lamb_p2, x, y, z)[i] for i in range(3)
    ):
        """Lamb's 3D Stokes velocity (n=2) satisfies Laplacian(u) == grad(p)."""

    @claim
    def stokes_n3_incompressible(x: Real, y: Real, z: Real) -> div(_lamb_u3, x, y, z) == 0:
        """Lamb's 3D Stokes velocity (n=3) is divergence-free."""

    @claim
    def stokes_n3_momentum(x: Real, y: Real, z: Real) -> all(
        laplacian(_lamb_u3, x, y, z)[i] == grad(_lamb_p3, x, y, z)[i] for i in range(3)
    ):
        """Lamb's 3D Stokes velocity (n=3) satisfies Laplacian(u) == grad(p)."""

    @claim
    def curl_of_grad_is_zero(x: Real, y: Real, z: Real) -> all(
        curl(grad(_lamb_p3), x, y, z)[i] == 0 for i in range(3)
    ):
        """curl(grad(p)) == 0."""

    @claim
    def div_of_curl_is_zero(x: Real, y: Real, z: Real) -> div(curl(_lamb_u2), x, y, z) == 0:
        """div(curl(u)) == 0."""

    ledger = lanky.check(
        [
            p2_harmonic,
            stokes_n2_incompressible,
            stokes_n2_momentum,
            stokes_n3_incompressible,
            stokes_n3_momentum,
            curl_of_grad_is_zero,
            div_of_curl_is_zero,
        ],
        no_lean=True,
        no_cas=True,
    )
    for fact in claims(ledger):
        assert fact.status is Status.DECIDED, (fact.owner, fact.status, fact.provenance)
        assert fact.decided_by == "polynomials"
    for fact in ledger:
        if fact.is_reading:
            assert fact.status is Status.TESTED


def _bad_lamb_u2(x, y, z):
    ux, uy, uz = _lamb_u2(x, y, z)
    return (ux, -uy, uz)


_H2 = walsh_hadamard_matrix(2)
_H3 = walsh_hadamard_matrix(3)


def test_wrong_stokes_sign_is_refuted_with_counterexample() -> None:
    @claim
    def bad_div_free(x: Real, y: Real, z: Real) -> div(_bad_lamb_u2, x, y, z) == 0:
        """Wrong sign on uy breaks incompressibility."""

    ledger = lanky.check(bad_div_free, no_lean=True, no_cas=True)
    (fact,) = claims(ledger)
    assert fact.status is Status.REFUTED
    assert fact.decided_by == "polynomials"
    assert fact.provenance["counterexample"] is not None


def test_diff_direct_on_poly_and_expressions() -> None:
    expr = x**3 * y + 2 * x * y**2
    assert scalar(diff(expr, x)) == scalar(3 * x**2 * y + 2 * y**2)
    assert scalar(diff(expr, x, order=2)) == scalar(6 * x * y)
    assert diff(scalar(expr), "y") == scalar(x**3 + 4 * x * y)
    assert diff(lambda u, v: u**2 * v, 0)(3, 5) == 30


# }}}


# {{{ 3. Named finite groups (B_2, B_3, Z_2^d), orbits, and parity blocks


def test_finite_group_orders_and_group_axioms() -> None:
    assert Z2_2.order == 4
    assert Z2_3.order == 8
    assert B2.order == 8
    assert B3.order == 48
    assert sign_group(4).order == 16

    for group in (Z2_2, Z2_3, B2, B3):
        elem_set = set(group.elements)
        for g in group.elements:
            inv = g.inverse()
            assert inv in elem_set
            assert (g @ inv).is_identity()
            assert (inv @ g).is_identity()
            M = g.to_matrix()
            d = group.dim
            # M^T M == I
            for i in range(d):
                for j in range(d):
                    dot = sum(M[k][i] * M[k][j] for k in range(d))
                    assert dot == (1 if i == j else 0)


def test_orbits_quarter_sectors_and_invariance() -> None:
    octants = octant_points(3)
    assert len(octants) == 8
    assert Z2_3.orbit((1, 1, 1)) == octants
    assert B3.orbit((1, 1, 1)) == octants
    assert len(B3.stabilizer((1, 1, 1))) == 6  # 48 / 8 = 6 (S_3 permutations)

    # 6 face centers form one B_3 orbit
    faces = B3.orbit((1, 0, 0))
    assert len(faces) == 6
    assert len(B3.stabilizer((1, 0, 0))) == 8  # B_2 stabilizer

    # 4 quarter sectors partition the 8 octants cleanly
    sectors = b3_quarter_sectors()
    assert len(sectors) == 4
    assert sorted(p for sec in sectors for p in sec) == list(octants)

    # Invariance and Reynolds projection
    assert B3.is_invariant(x**2 + y**2 + z**2, x, y, z)
    assert B3.is_invariant(x**4 + y**4 + z**4, x, y, z)
    assert not B3.is_invariant(x**2 - y**2, x, y, z)
    assert Z2_3.is_invariant(x**2 - y**2, x, y, z)
    avg = B3.orbit_average(x**2, x, y, z)
    assert avg == scalar((x**2 + y**2 + z**2) / 3)
    assert B3.is_invariant(avg, x, y, z)


def test_walsh_hadamard_orthogonality_and_parity_block_decoupling() -> None:
    for d in (1, 2, 3):
        H = walsh_hadamard_matrix(d)
        size = 1 << d
        for i in range(size):
            for j in range(size):
                dot = sum(H[i][k] * H[j][k] for k in range(size))
                assert dot == (size if i == j else 0)

    # Butterfly matches full H_3 matrix symbolically via @claim
    @claim
    def wh_butterfly_3d(q: Fn[Fin[8], Real]) -> all(
        walsh_hadamard_butterfly([q[k] for k in range(8)], 3)[i]
        == sum(_H3[i][j] * q[j] for j in range(8))
        for i in range(8)
    ):
        """3-stage butterfly equals 8x8 Walsh-Hadamard transform."""

    # Parity-block decoupling: a Z_2^2-equivariant 4x4 matrix (M[i, j] == c[i ^ j])
    # is exact diagonal in the Walsh-Hadamard basis (H M H^T)[a, b] == 0 for a != b!
    @claim
    def z2_2_parity_decoupling(c: Fn[Fin[4], Real]) -> all(
        sum(_H2[a][i] * c[i ^ j] * _H2[b][j] for i in range(4) for j in range(4)) == 0
        for a in range(4)
        for b in range(4)
        if a != b
    ):
        """Any Z_2^2-equivariant interaction matrix decouples into 4 independent parity blocks."""

    ledger = lanky.check([wh_butterfly_3d, z2_2_parity_decoupling], no_lean=True, no_cas=True)
    for fact in claims(ledger):
        assert fact.status is Status.DECIDED, fact.provenance

    # And Z_2^3 (8x8) parity-block decoupling verified directly via is_parity_decoupled
    ks8 = tuple(Var(f"k{i}") for i in range(8))
    equiv_mat8 = [[ks8[i ^ j] for j in range(8)] for i in range(8)]
    assert is_parity_decoupled(equiv_mat8, 3)

    # Direct polynomial parity-block decomposition
    poly = scalar((x + y + z) ** 3 + 2 * x * y + 5)
    blocks = parity_blocks(poly, x, y, z)
    assert len(blocks) == 8
    assert Poly.total(blocks.values()) == poly
    # Check each block transforms by its Z_2^3 character
    for sigma, block in blocks.items():
        mask = sum(bit << idx for idx, bit in enumerate(sigma))
        for g in Z2_3.elements:
            # sign tuple (+1 -> 0, -1 -> 1)
            bits = sum((1 << idx) for idx, sgn in enumerate(g.signs) if sgn == -1)
            chi = parity_character(mask, bits)
            expected = block if chi == 1 else -block
            assert g.apply_poly(block, (x, y, z)) == expected

    # is_parity_decoupled helper on symbolic Z_2^2 equivariant matrix
    k0, k1, k2, k3 = map(Var, ("k0", "k1", "k2", "k3"))
    ks = (k0, k1, k2, k3)
    equiv_mat = [[ks[i ^ j] for j in range(4)] for i in range(4)]
    assert is_parity_decoupled(equiv_mat, 2)
    broken_mat = [list(row) for row in equiv_mat]
    broken_mat[0][1] = k0 + k1
    assert not is_parity_decoupled(broken_mat, 2)


def test_axial_rotations_in_b3() -> None:
    cx = axial_rotation_x()
    cy = axial_rotation_y()
    assert cx in B3.elements
    assert cy in B3.elements
    # Applying cx maps (0, 0, 1) -> (1, 0, 0) (z-axis to x-axis)
    assert cx.apply((0, 0, 1)) == (1, 0, 0)
    assert cy.apply((0, 0, 1)) == (0, 1, 0)


# }}}


# {{{ 4. Plugin evidence contract (loopty.derive integration surface)


def test_algebra_rewrite_verify_and_evidence_contract() -> None:
    rw = AlgebraRewrite(
        lhs=(a + b) ** 2 - (a - b) ** 2,
        rhs=4 * a * b,
        sorts={"a": Real, "b": Real},
        input_id="expr:v1",
        output_id="expr:v2",
        scope="fold_symmetric",
        rests_on=("reading:expr", "contract:types"),
    )
    fact, evidence = verify_rewrite(rw, fact_id="loopty:rewrite:1", owner="fold_symmetric")
    assert fact.status is Status.DECIDED
    assert fact.decided_by == "algebra"
    assert fact.provenance["trust_class"] == "decision-procedure"
    assert fact.provenance["evidence_scope"] == "fold_symmetric"
    assert fact.provenance["checker_version"] == ALGEBRA_CHECKER_VERSION
    assert fact.provenance["numeric_semantics"] == "exact"

    payload = evidence.to_dict()
    assert json.loads(json.dumps(payload)) == payload
    assert payload["schema"] == ALGEBRA_SCHEMA
    assert payload["status"] == "decided"
    assert payload["input_id"] == "expr:v1"
    assert payload["output_id"] == "expr:v2"
    assert payload["polynomial_equations"] == 1
    assert payload["rests_on"] == ["reading:expr", "contract:types"]

    # Effective support obeys plugin-evidence.md (missing prerequisites stay assumed)
    ledger = Ledger([fact, Fact("contract:types", "contract", "ok", status=Status.DECIDED)])
    assert ledger.support(fact).effective is Status.ASSUMED
    ledger2 = Ledger(
        [
            fact,
            Fact("contract:types", "contract", "ok", status=Status.DECIDED),
            Fact("reading:expr", "faithful", "ok", status=Status.TESTED),
        ]
    )
    assert ledger2.support(fact).effective is Status.TESTED


def test_algebra_oracle_refutation_and_unsupported_schema() -> None:
    # False rewrite is REFUTED with counterexample
    bad = AlgebraRewrite(
        lhs=(a + b) ** 2,
        rhs=a**2 + b**2,
        sorts={"a": Real, "b": Real},
        input_id="in:bad",
        output_id="out:bad",
    )
    fact, ev = verify_rewrite(bad)
    assert fact.status is Status.REFUTED
    assert ev.status == "refuted"
    assert ev.counterexample is not None

    # Unsupported schema is ASSUMED with declined (never refuted)
    old_schema = AlgebraRewrite(
        lhs=a,
        rhs=a,
        sorts={"a": Real},
        schema=99,
    )
    fact2, ev2 = verify_rewrite(old_schema)
    assert fact2.status is Status.ASSUMED
    assert ev2.declined is not None and "unsupported evidence schema" in ev2.declined

    # Works through lanky.check.establish via built-in registered AlgebraOracle
    assert any(isinstance(o, AlgebraOracle) for o in lanky.registry.oracles)
    eq_fact = Fact(
        id="algebra:direct",
        kind="algebra",
        statement="c^4 - s^4 == c^2 - s^2 under c^2 + s^2 == 1",
        term=AlgebraRewrite(
            lhs=c**4 - s**4,
            rhs=c**2 - s**2,
            sorts={"c": Real, "s": Real},
            assumptions=(c**2 + s**2 == 1,),
            input_id="in:trig",
            output_id="out:trig",
        ),
    )
    checked = establish(eq_fact)
    assert checked.status is Status.DECIDED
    assert checked.decided_by == "algebra"
    exported = export_evidence(checked)
    assert exported.polynomial_hypotheses == 1
    assert exported.status == "decided"


# }}}
