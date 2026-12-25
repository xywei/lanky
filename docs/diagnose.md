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
