# Verified symbolic calculus & multivariate Taylor expansion (`lanky.calculus`)

`lanky.calculus` provides pure-Python exact symbolic differentiation and
multivariate Taylor expansion directly over native `lanky.ir` terms, with zero
eager `sympy`, `numpy`, `pymbolic`, or Lean imports.

## Symbolic differentiation

- `diff(term, var, order=1, *, simplify=False, cost_model=None)`: exact partial
  derivative with chain, product, and quotient rules plus automatic
  constant/zero simplification.
  - Supports arithmetic (`+`, `-`, `*`, `/`, `**` including general `u(x)**v(x)`),
    `sqrt`, `exp`, `expm1`, `log`, `log1p`, `sin`, `cos`, `tan`, `sinh`, `cosh`,
    `tanh`, inverse trig/hyperbolic (`asin`, `acos`, `atan`, `asinh`, `acosh`,
    `atanh`), `atan2`, `hypot`, `fma`, `abs` (smooth away from zero:
    `(u / abs(u)) * du`), `real`/`imag`/`conj`, and finite `Sum` reductions.
  - Pass `simplify=True` to run proof-carrying E-graph extraction via
    `CseCostModel` (default) or `CancellationCostModel`.
- `grad(term, vars)`: symbolic gradient tuple `(df/dx_1, ..., df/dx_n)`.
- `jacobian(terms, vars)`: symbolic Jacobian matrix `[[df_i/dx_j]]`.
- `hessian(term, vars)`: symbolic Hessian matrix `[[d^2 f / (dx_i dx_j)]]`.
- `laplacian(term, vars)`: symbolic Laplacian `sum_i d^2 f / dx_i^2`.

```python
from lanky import Var, diff, exp, grad, laplacian

x, y = Var("x"), Var("y")
df = diff(exp(x * y), x)             # y * exp(x * y)
g = grad(x**2 + y**2, (x, y))        # (2 * x, 2 * y)
assert laplacian(x**2 - y**2, (x, y)) == 0
```

## Univariate & multivariate Taylor expansion

- `taylor_expand(term, point, order, *, simplify=False)`: exact Taylor
  polynomial around a numeric or symbolic point (`{x: x0, y: y0}` or `(x, x0)`)
  using exact rational multi-index coefficients `1 / alpha!` and incremental
  derivative caching.
- `taylor_series(term, point, order)` -> `TaylorExpansion` exposing
  `.polynomial`, `.coefficients`, and `.derivatives`.
- `taylor_coefficients(term, point, order)` -> `{alpha: (1 / alpha!) * D^alpha f(point)}`.
- `verify_taylor_identity(term, point, order, *, expected=None, backend="auto", oracle=None)`
  returns a `TaylorIdentityResult` bundling the ProofIR `Obligation` and
  `Certificate` checked by `EGraphOracle` (`egraph-proved`),
  `PolynomialOracle` (`cas-checked` / `refuted`), or any ProofIR `oracle`.

```python
from lanky import Var, exp, taylor_expand, verify_taylor_identity
from lanky.backends.lean import replay_proof_ir

x, y, a, b = Var("x"), Var("y"), Var("a"), Var("b")

# Maclaurin series with exact rational coefficients
p = taylor_expand(exp(x + y), {x: 0, y: 0}, order=2)

# Exact multivariate polynomial Taylor-shift identity
res = verify_taylor_identity((x + y) ** 3, {x: a, y: b}, order=3)
assert res.is_proved

# Upgrade to kernel-checked Lean 4 certificate (zero sorry, #print axioms audited)
lean_cert = replay_proof_ir(res, check_in_lean=False)  # check_in_lean=True when Lean is installed
```

## Cancellation & recurrence rewrite rules

`lanky.egraph` pairs with `lanky.calculus` via verified cancellation and
recurrence rule packs (see [egraph.md](egraph.md)):

- Hyperbolic half-angle & Pythagorean identities:
  `cosh(x) - 1 <-> 2 * sinh(x / 2)**2`, `cosh(x)**2 - 1 -> sinh(x)**2`,
  `cosh(x)**2 - sinh(x)**2 -> 1`, `1 - cos(x)**2 -> sin(x)**2`.
- Euclidean norm & angle identities: `sqrt(a**2 + b**2) <-> hypot(a, b)`,
  `sqrt(a**2) -> abs(a)`, and domain-guarded `atan(y / x) -> atan2(y, x)` /
  `atan2(c * y, c * x) -> atan2(y, x)` / `atan2(0, x) -> 0` (guarded by `x > 0`
  or `c > 0`).
- Domain-guarded square-root rationalization:
  `sqrt(a) - sqrt(b) <-> (a - b) / (sqrt(a) + sqrt(b))` guarded by `a >= 0, b >= 0`.
- `RECURRENCE_RULES`: double-angle trigonometric/hyperbolic and polynomial/rational
  telescoping recurrences.
