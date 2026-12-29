# Lanky API Cheatsheet & Runnable Recipes

High-density quick reference for humans and coding agents: pick the exact API for
your task, copy a self-contained recipe, and read the exact trust label it emits.

---

## Quick Decision Table

| What problem are you solving? | Exact `lanky` API | Emitted `evidence_tier` |
| --- | --- | --- |
| Write & check math claims in Python | `@claim`, `@condition`, `lanky check` | `numerically-tested` / `decided` / `lean-proved` |
| Build lossless symbolic ASTs (zero silent folding) | `lanky.ir` (`Var`, `Quotient`, `Comparison`, `TermKey`, `structurally_equal`) | Untrusted IR (outside TCB) |
| Index bounded loops/sums concretely or symbolically | `lanky.prelude.Fin` (`Fin[4]` concrete vs `Fin[n]` symbolic) | Domain guard (`0 <= i < n`) into `Obligation`/Lean |
| Compute outward-rounded rational bounds | `lanky.intervals.Interval`, `compare` | `interval-proved` |
| Simplify / rewrite with a step-by-step proof | `lanky.egraph.EGraph`, `simplify_with_proof`, `RING_RULES` / `CANCELLATION_RULES` | `egraph-proved` |
| Detect catastrophic cancellation & get witnesses | `CancellationAudit` / `audit_cancellation` $\to$ `CondBoundCert` | `interval-proved` (safe) or `refuted` (hotspot) |
| Auto-synthesize guarded cancellation-free branches | `synthesize_safe_piecewise(term, domain, extra_rules=...)` | `interval-proved` (`already-safe`) or `egraph-proved` (`synthesized`) |
| Certify IEEE-754 `f16`/`bf16`/`f32`/`f64` range & FTZ safety | `certify_float_format` $\to$ `FloatFormatCert`, `.ftz_safe_for_tol(tol)` | `interval-proved` (normal-safe) or `refuted` |
| Certify quadrature / Chebyshev / FMM truncation error | `trapezoidal_strip_bound`, `bernstein_ellipse_bound`, `multipole_truncation_bound` $\to$ `ErrorBudgetCert` | `interval-proved` (or `unproved` if bound `> tol`) |
| Fuzz & shrink counterexamples or check `Nat`/div/index safety | `diagnose_claim`, `shrink_counterexample`, `check_arith_safety` | `refuted` / `numerically-tested` / `lean-proved` |
| Certify CSR disjoint parallel writes / HPC index lemmas | `lanky.libraries.hpc.certify_csr_disjoint_writes`, `lanky.hpc` | `lean-proved` (core Lean 4, no Mathlib) |
| Upgrade any ProofIR cert to Lean 4 kernel proof | `lanky.backends.lean.replay_proof_ir` / `export_lean_certificate` | `lean-proved` (only when `check_in_lean=True` succeeds) |
| Translate to/from `pymbolic` or `Maxima` lazily | `lanky.interop.pymbolic`, `lanky.interop.maxima` | Pure translation; Maxima oracle emits `cas-checked` |

---

## Minimal Runnable Recipes

Every snippet below is self-contained and executed by `tests/test_cheatsheet_snippets.py`.

### (a) Symbolic `TermIR` + lossless guarantees & `Fin[n]`

`TermIR` never folds `0 * (1 / x)`, `x - x`, or `x + 0`, so poles and domain
guards are never hidden. Use `structurally_equal` or `TermKey` for Python `bool`
equality (because `==` builds a `Comparison` node).

```python
from fractions import Fraction
from lanky.ir import Comparison, Quotient, TermKey, Var, structurally_equal
from lanky.prelude import Fin

x = Var("x")
expr = 0 * Quotient(1, x) + Fraction(1, 3)

assert not structurally_equal(expr, Fraction(1, 3))  # zero silent folding!
assert not structurally_equal(x - x, 0)              # self-cancellation preserved
assert isinstance(x == 0, Comparison)                # == builds a Comparison AST
seen = {TermKey(expr): "kept"}
assert TermKey(0 * Quotient(1, x) + Fraction(1, 3)) in seen

# Concrete Fin[4] walks range(4); symbolic Fin[n] is for quantifiers/sums only.
assert Fin[4].is_concrete and list(Fin[4]) == [0, 1, 2, 3]
assert not Fin[Var("n")].is_concrete
```

### (b) `Interval` outward-rounded bounds

`Interval(lo, hi)` stores exact `Fraction` endpoints (`lo < hi`) and rounds every
operation outward to 128 significant bits. Use `compare(op, a, b)` for 3-valued
`True` / `False` / `None` ordering (raising `Undecided` on ambiguous `<` or
zero-crossing division).

```python
from fractions import Fraction
from lanky.intervals import Interval, compare
from lanky.ir import Undecided

x = Interval(Fraction(1, 2), Fraction(3, 2))
y = Interval(Fraction(2), Fraction(3))

z = x * y + Fraction(1, 4)
assert z.lo <= Fraction(5, 4) and z.hi >= Fraction(19, 4)
assert compare("<", x, y) is True       # disjoint intervals: settled True
assert compare("<", x, x + Fraction(1, 2)) is None  # overlapping: undecided

try:
    _ = Fraction(1) / Interval(Fraction(-1), Fraction(1))
except Undecided:
    pass  # zero-crossing divisor is honestly undecided, never totalized to 0
```

### (c) `CancellationAudit` + `synthesize_safe_piecewise` (including custom near-node rules)

Audit cancellation condition numbers over exact rational boxes, then synthesize
a guarded cancellation-free piecewise expression — including domain-specific
near-node rewrites via `extra_rules`.

```python
from fractions import Fraction
from lanky import CancellationAudit, synthesize_safe_piecewise
from lanky.egraph import PatNode, PatVar, RewriteRule
from lanky.ir import Quotient, Var

t, x_j = Var("t"), Var("x_j")
d = t - x_j
bary_deriv = Quotient(-1, d) - Quotient(Quotient(-1, d * d), Quotient(1, d) + 1)
boxes = {"t": (Fraction(1, 2) + Fraction(1, 10**10), Fraction(1)), "x_j": Fraction(1, 2)}

audit = CancellationAudit(max_cond=Fraction(100)).audit(bary_deriv, boxes)
assert not audit.cancellation_free and audit.max_digits_lost >= 8.0

pt, pxj = PatVar("t"), PatVar("x_j")
pd = pt - pxj
bary_rule = RewriteRule(
    "bary_near_node",
    (PatNode("const", (), -1) / pd)
    - ((PatNode("const", (), -1) / (pd * pd)) / ((PatNode("const", (), 1) / pd) + 1)),
    PatNode("call", (pt, pxj), "l_dot_D"),
    lemma_ref="interp.barycentric_deriv_diffmat",
)
res = synthesize_safe_piecewise(bary_deriv, boxes, max_cond=Fraction(100), extra_rules=(bary_rule,))
assert res.status == "synthesized" and res.evidence_tier == "egraph-proved"
assert res.digits_recovered > 8.0 and len(res.branches) == 2
```

### (d) `FloatFormatCert` & `ftz_safe_for_tol`

Certify whether an expression stays inside IEEE-754 `f16` / `bf16` / `f32` / `f64`
normal range, detect FP32 subnormal traps (`|x| < 1.175e-38`), and gate
flush-to-zero (FTZ) flags against an exact tolerance.

```python
from fractions import Fraction
from lanky import certify_float_format
from lanky.ir import Var

x, y = Var("x"), Var("y")

# 1. Normal-safe in f32 -> interval-proved
safe = certify_float_format(x * y, {"x": (1, 2), "y": (3, 4)}, "f32")
assert safe.overflow_free and safe.subnormal_free
assert safe.evidence_tier == "interval-proved"

# 2. Subnormal trap (~1e-40 in f32) -> flagged, yet FTZ-safe for tol=1e-35
tiny = Fraction(1, 10**20)
sub = certify_float_format(x * y, {"x": (tiny, 2 * tiny), "y": (tiny, 2 * tiny)}, "f32")
assert sub.overflow_free and not sub.subnormal_free
assert sub.risk_kind == "subnormal_risk"
assert sub.ftz_safe_for_tol(Fraction(1, 10**35)) is True
assert sub.ftz_safe_for_tol(Fraction(1, 10**45)) is False
```

### (e) `ErrorBudgetCert` (trapezoidal / Bernstein / multipole)

Certify classical analytical truncation envelopes using exact outward-rounded
rational arithmetic. Exceeding `tol` emits an honest `status="unproved"`
certificate (never falsely `"refuted"`).

```python
from fractions import Fraction
from lanky.proof_ir import (
    bernstein_ellipse_bound,
    multipole_truncation_bound,
    trapezoidal_strip_bound,
)

trap = trapezoidal_strip_bound(strip_halfwidth=Fraction(1, 2), n_nodes=16, M_bound=1)
bern = bernstein_ellipse_bound(rho=Fraction(2), degree=20, M_bound=1)
mult = multipole_truncation_bound(ratio=Fraction(1, 2), order=12, M_bound=1)

assert trap.meets_tolerance(Fraction(1, 10**12))
assert bern.meets_tolerance(Fraction(1, 10**5))
assert mult.meets_tolerance(Fraction(1, 10**3))

ok_cert = mult.to_certificate(tol=Fraction(1, 10**3))
assert ok_cert.status == "proved" and ok_cert.evidence_tier == "interval-proved"
strict_cert = mult.to_certificate(tol=Fraction(1, 10**9))
assert strict_cert.status == "unproved" and strict_cert.evidence_tier is None
```

### (f) Optional Lean 4 proof replay (`replay_proof_ir`)

`replay_proof_ir` dispatches any `Certificate` (+ `obligation`),
`ErrorBudgetCert`, `CondBoundCert` (+ `expr`), `FloatFormatCert` (+ `expr`), or
`PiecewiseSynthesisResult`. Preview standalone `.lean` code with
`check_in_lean=False` (never inflates `evidence_tier`), or pass
`check_in_lean=True` to kernel-check and upgrade to `"lean-proved"`.

```python
from fractions import Fraction
from lanky import synthesize_safe_piecewise
from lanky.backends.lean import replay_proof_ir
from lanky.ir import Var
from lanky.proof_ir import multipole_truncation_bound

# 1. Preview ErrorBudgetCert replay without spawning Lean (stays interval-proved)
eb = multipole_truncation_bound(ratio=Fraction(1, 2), order=8, M_bound=1)
preview = replay_proof_ir(eb, check_in_lean=False, mathlib=False)
assert preview.evidence_tier == "interval-proved"
assert "#print axioms _root_.Lanky." in preview.metadata["lean_source"]

# 2. Preview PiecewiseSynthesisResult replay in zero-Mathlib core-rat dialect
a, b = Var("a"), Var("b")
pw = synthesize_safe_piecewise(a**2 - b**2, {"a": (1, 3), "b": Fraction(1)})
pw_preview = replay_proof_ir(pw, check_in_lean=False, mathlib=False)
assert pw_preview.metadata["lean_dialect"] == "core-rat"
assert "sorry" not in pw_preview.metadata["lean_source"]
# Pass check_in_lean=True with Lean 4 installed to upgrade to evidence_tier="lean-proved".
```

### (g) Optional interop (`pymbolic`, `maxima`)

`lanky.interop` is strictly lazy: importing `lanky.interop` never loads optional
dependencies. `to_maxima` / `from_maxima` work in pure Python (no Maxima binary
needed); `lanky.interop.pymbolic` activates only when `pymbolic` is installed.

```python
from lanky.interop import maxima, pymbolic
from lanky.ir import Var, structurally_equal

x, y = Var("x"), Var("y")
expr = (x + y) ** 2 - 2 * x * y

# Pure-Python Maxima syntax round-trip (no maxima binary required)
m_str = maxima.to_maxima(expr)
assert structurally_equal(maxima.from_maxima(m_str), expr)

# Strictly-lazy pymbolic bridge (pip install "lanky[pymbolic]")
if pymbolic.is_available():
    p_expr = pymbolic.to_pymbolic(expr)
    assert structurally_equal(pymbolic.from_pymbolic(p_expr), expr)
```

---

## Trust Boundary at a Glance

Lanky follows the **de Bruijn / LCF criterion** and enforces exact
`EvidenceTier` labels at `Certificate` construction time (blanket `"verified"`
raises `ValueError`). Zero silent simplification happens in `TermIR`.

| `evidence_tier` | Producer | What is trusted (TCB) | Upgradeable to `lean-proved`? |
| --- | --- | --- | --- |
| `lean-proved` | Lean 4 kernel (`LeanOracle`, `replay_proof_ir(..., check_in_lean=True)`) | Lean 4 kernel + auditable statement printer + `#print axioms` (`propext`, `Classical.choice`, `Quot.sound` only; zero `sorry`/`admit`/`native_decide`) | Already kernel-proved |
| `egraph-proved` | `EGraph` / `EGraphOracle` / `synthesize_safe_piecewise` | Pure-Python E-graph saturation + step-by-step `lemma_ref` replay | Yes (`replay_proof_ir`) |
| `interval-proved` | `Interval` / `IntervalOracle` / `CancellationAudit` / `FloatFormatCert` / `ErrorBudgetCert` | Pure-Python 128-bit outward-rounded rational arithmetic & bisection | Yes (`replay_proof_ir`) |
| `isl-decided` | Polyhedral / ISL plugins | External integer-set decision procedure | Backend-dependent |
| `cas-checked` | `CASOracle` (SymPy) / `MaximaOracle` | Heuristic computer-algebra simplification | No (re-prove via E-graph/Lean) |
| `numerically-tested` | Property tester / `diagnose_claim` | Finite sample draws only (**evidence, never a proof**) | Write a proof or invoke an oracle |
| `refuted` | Counterexample witness / hotspot | Concrete falsifying point evaluated exactly | N/A (statement is false / unsafe) |
| `None` (`unproved` / `declined`) | Timeout, missing Mathlib, or `bound > tol` | Honest non-verdict (never inflated) | Retry with stronger oracle / looser `tol` |

### Key Gotchas Checklist

- **Never assume `==` returns `bool` on `TermIR`:** `x == y` builds a `Comparison`; use `structurally_equal(a, b)` or `TermKey(a)`.
- **Never assume `check_in_lean=False` proves anything in Lean:** it renders and audits `.lean` source while honestly keeping the source `evidence_tier`.
- **Use `Fraction` (not `float`) for boundary boxes:** `0.1` is binary `3602879701896397 / 2**55`, whereas `Fraction(1, 10)` is exact.
- **Concrete vs symbolic `Fin`:** `Fin[4]` is iterable (`range(4)`); `Fin[n]` is symbolic and only iterates inside `all(...)`, `any(...)`, or `lanky.sum(...)`.
- **Cold-import hygiene:** `import lanky`, `import lanky.ir`, and `import lanky.proof_ir` stay `< 5 ms` with zero eager `sympy`/`numpy`/`pymbolic`/Lean imports.

See [Trust Boundary & Proof Replay](trust-boundary.md),
[Counterexample Diagnosis](diagnose.md), [Proof-Carrying E-Graph](egraph.md),
[HPC Lemmas](hpc.md), and [Quickstart](quickstart.md) for deep dives.
