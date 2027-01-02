# Proof-carrying E-graph engine (`lanky.egraph`)

`lanky.egraph` provides a hash-consed flat-arena equality saturation engine
with pluggable cost-model extraction and automatic proof-certificate
generation.

Importing `lanky.egraph` pulls in pure Python stdlib only — zero eager
`numpy`, `pymbolic`, `sympy`, or Lean imports — while offering lazy interop
with `lanky.terms` and exact polynomial verification through
`lanky.oracles.polynomials.PolynomialOracle` (see
[computer-algebra.md](computer-algebra.md)).

## Core design

- **Hash-consed E-graph (`EGraph`, `ENode`, `Expr`)**: Dense integer
  `EClassId`s backed by a path-compressing union-find, canonical hashcons map
  `ENode -> EClassId`, and worklist congruence closure (`rebuild()`).
- **Mandatory lemma provenance (`RewriteRule`)**: Every pattern rewrite rule
  (`PatVar`, `PatNode`, optional `guard`, optional `bidirectional`) carries a
  non-empty `lemma_ref` identifying the mathematical identity behind the step.
- **Proof-producing congruence closure (`explain`)**: Every merge records a
  rewrite or congruence edge in a separate acyclic proof forest (without path
  compression). `explain(e1, e2)` walks the unique forest path without mutating
  the E-graph, expands congruence edges by timestamp order, prunes cyclic
  detours, and returns a replayable `EquivalenceProof`.
- **Bounded saturation (`saturate`)**: Enforces both `max_iters` and
  `max_nodes` budgets so associative/commutative and distributive rule packs
  always terminate cleanly.
- **Cost-model extraction (`extract`, `AstSizeCost`, `OpCostModel`, `CseCostModel`, `CancellationCostModel`)**:
  Priority-queue bottom-up extraction selects the minimum-cost acyclic tree (or
  shared-subexpression DAG cost with `CseCostModel`) and emits its
  `EquivalenceProof` from the original root expression.

## Built-in verified rule packs

| Pack | Purpose | Example `lemma_ref`s |
| --- | --- | --- |
| `RING_RULES` | Commutative ring identities, associativity, commutativity, negation, and distributivity | `ring.add_comm`, `ring.mul_assoc`, `ring.mul_distrib_left`, `ring.sub_self` |
| `HORNER_RULES` | Polynomial Horner factoring and small-integer power lowering | `poly.horner_step`, `poly.pow_two`, `poly.pow_three` |
| `FMA_RULES` | Fused multiply-add grouping and expansion (`a * b + c <-> fma(a, b, c)`) | `ring.fma_group`, `ring.fma_group_comm` |
| `CANCELLATION_RULES` | Cancellation-avoiding identities (`a^2 - b^2 <-> (a-b)*(a+b)`, `expm1`, `log1p`, guarded `sqrt(a) - sqrt(b) <-> (a-b)/(sqrt(a)+sqrt(b))`, `1 - cos(x) <-> 2*sin(x/2)^2`, `cosh(x) - 1 <-> 2*sinh(x/2)^2`, `1 - cos(x)^2 -> sin(x)^2`, `hypot`, `atan2`, `|x-y|^2`, reciprocal differences) | `ring.diff_of_squares`, `real.expm1_def`, `trig.one_minus_cos_half_angle`, `hyp.cosh_minus_one_half_angle`, `real.hypot_def`, `real.sqrt_diff_rationalize` |
| `RECURRENCE_RULES` | Trigonometric/hyperbolic double-angle and polynomial/telescoping step recurrences | `trig.cos_double_angle`, `hyp.cosh_double_angle`, `poly.diff_sq_step`, `field.telescoping_inv` |

## Example

```python
from lanky.egraph import (
    EGraph,
    FMA_RULES,
    HORNER_RULES,
    OpCostModel,
    replay_proof,
    var,
    verify_proof_with_lanky,
)

a, b, c, x = map(var, "abcx")
eg = EGraph()
root = eg.add_expr(a * x * x + b * x + c)

eg.saturate(HORNER_RULES + FMA_RULES, max_iters=8, max_nodes=3000)
best, cost, proof = eg.extract(root, OpCostModel(mul_cost=4.0, add_cost=1.0, fma_cost=4.0))

assert str(best) == "fma(fma(a, x, b), x, c)"
assert replay_proof(proof, HORNER_RULES + FMA_RULES)
assert verify_proof_with_lanky(proof, rules=HORNER_RULES + FMA_RULES)
```

## Interop with `lanky.terms`, `simplify_with_proof`, and Lean 4 replay

Use `add_term(expr)` and `extract_term(cid)` (or `extract_term_with_proof(cid)`)
to optimize `lanky.terms` expressions directly, `lanky.simplify_with_proof(expr)`
for one-call rewrite + replayable proof certificate, or
`lanky.synthesize_safe_piecewise` (see [diagnose.md](diagnose.md)) to synthesize
guarded cancellation-free piecewise branches with `CANCELLATION_RULES` and
custom `extra_rules`. Every `EquivalenceProof` / `AlgebraicRewrite` certificate
can be upgraded to `lean-proved` via `lanky.backends.lean.replay_proof_ir` (or
batched over a shared session with `replay_certificates_in_lean`; see
[trust-boundary.md](trust-boundary.md)).
