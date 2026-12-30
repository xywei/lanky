# Counterexample diagnosis and arithmetic-safety checks (`lanky.diagnose`)

`lanky.diagnose` provides algorithmic counterexample finding, minimal delta shrinking,
subexpression failure attribution, and automatic arithmetic-safety obligation synthesis
for any `@claim`.

## Boundary fuzzing and delta shrinking

`diagnose_claim(claim_fn, *, max_trials=200)` probes structured adversarial boundary inputs
(`0`, `1`, `-1`, `lo == hi`, empty `Fin[0]` / singleton `n = 1` tables, AST constant
neighbors, and `int32` overflow limits like `2**31 - 1`), then delta-shrinks any failing
witness toward zero and minimal table lengths while preserving all hypotheses and the goal
violation.

```python
from __future__ import annotations

from lanky import Nat, claim, diagnose_claim


@claim
def bad_underflow(m: Nat) -> 2 * m - 1 >= 0:
    """Fails at m = 0."""


diag = diagnose_claim(bad_underflow)
assert diag.status == "COUNTEREXAMPLE_FOUND"
assert diag.minimal_witness == {"m": 0}
assert diag.violated_subexpr is not None
assert diag.violated_subexpr.lhs_value == -1
```

Given any existing failing witness, `shrink_counterexample(claim_fn, witness)` directly
delta-shrinks it to a minimal counterexample.

## Arithmetic-safety obligation synthesis

`arith_safety_obligations(claim_fn)` walks a claim's parsed IR term and synthesizes
explicit child `SafetyObligation` records inheriting the parent claim's hypotheses:

| Kind | Trigger | Synthesized condition |
| --- | --- | --- |
| `nat_underflow` | `a - b` on `Nat` expressions (or signed index into `Fn[Nat, ...]`) | `a >= b` (or `idx >= 0`) |
| `div_by_zero` | `a // b`, `a % b`, or `a / b` with non-literal or zero divisor | `b != 0` |
| `index_oob` | `f(idx)` where `f` expects `Fin[n]` | `0 <= idx < n` |

`check_arith_safety(claim_fn, *, verify_lean=False)` checks every synthesized obligation
via boundary fuzzing and shrinking, and when `verify_lean=True`, submits safe obligations
to the registered kernel Lean oracle via `lanky.plugins.registry`.

## Catastrophic cancellation auditing (`CancellationAudit` & `CondBoundCert`)

`CancellationAudit(max_cond=...)` / `audit_cancellation(expr, domain_boxes)`
evaluates exact outward-rounded rational intervals with adaptive box bisection
to detect catastrophic subtraction/sum cancellation (`|a| + |b| >> |a + b|`),
emitting a `CondBoundCert` (`interval-proved` when cancellation-free, or
`refuted` with concrete hotspot witnesses and estimated digits lost).

## Certified cancellation-free piecewise synthesis (`synthesize_safe_piecewise`)

When a single closed-form expression suffers cancellation on part of its domain
(for example `a**2 - b**2` near `a ≈ b`, `1 - cos(x)` near `x = 0`, or
barycentric interpolation derivatives near nodes `t ≈ x_j`),
`synthesize_safe_piecewise(expr, domain_boxes, max_cond=..., extra_rules=...)`
isolates the ill-conditioned sub-regions, saturates in `lanky.egraph` using
`CANCELLATION_RULES` plus any domain-specific `extra_rules`, and coalesces
adjacent branches into a minimal guarded tree (`GuardedIf` / `GuardedBranch`):

```python
from fractions import Fraction
from lanky import GuardedBranch, GuardedIf, synthesize_safe_piecewise
from lanky.backends.lean import replay_proof_ir
from lanky.ir import Var

a, b = Var("a"), Var("b")
res = synthesize_safe_piecewise(a**2 - b**2, {"a": (1, 3), "b": Fraction(1)})
assert res.status == "synthesized"
assert res.evidence_tier == "egraph-proved"
assert isinstance(res.guard_tree, (GuardedIf, GuardedBranch))

# Preview or kernel-replay every branch obligation in Lean 4 (core-rat or mathlib-real)
preview = replay_proof_ir(res, check_in_lean=False, mathlib=False)
assert preview.metadata["lean_dialect"] == "core-rat"
```

- Already-safe inputs short-circuit to `status="already-safe"` with a single
  `interval-proved` `CondBoundCert`.
- Synthesized results return a `PiecewiseSynthesisResult` carrying per-branch
  `CondBoundCert` (`interval-proved`), per-branch `EGraphEquivCert`
  (`egraph-proved`), a serializable `PiecewiseProofBundle`, and direct dispatch
  to `replay_proof_ir(..., check_in_lean=True)` for Lean 4 kernel upgrade.

See [API cheatsheet](cheatsheet.md) for a custom near-node `extra_rules` recipe
and [Trust boundary](trust-boundary.md) for replay dialects and evidence tiers.
