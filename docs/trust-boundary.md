# Trust Boundary & Kernel-Checked Proof Replay

Lanky is built around the **de Bruijn / LCF criterion**: certificate producers
and proof-search engines may be arbitrarily clever, fast, or heuristic, **provided
the final proof is checked by a small, independent kernel**.

In Lanky:

- **`TermIR` (`lanky.ir`) and `ProofIR` (`lanky.proof_ir`) are untrusted
  certificate producers and proof-exchange formats.** They are *not* a trusted
  logic system.
- **Lean 4's kernel is the trusted logic kernel.** Every proof claiming
  `evidence_tier="lean-proved"` is elaborated with `set_option autoImplicit false`,
  screened against `sorry`, `admit`, `axiom`, `native_decide`, and
  meta-commands (`lanky.audit`), and audited with `#print axioms` permitting at
  most Lean's three standard foundations: `propext`, `Classical.choice`, and
  `Quot.sound`.

This document specifies the **four trust-boundary layers** that separate what
you write in Python from what Lean's kernel certifies.

---

## Layer 1: Lossless `TermIR` (Zero Silent Simplification)

If a symbolic frontend silently simplifies an expression before Lean sees it,
it can turn an ill-defined or false statement into a true one—for example,
folding `0 * (1 / x)` to `0` hides the division-by-zero pole at `x = 0`, and
folding `(x / y) * y` to `x` hides `y = 0`.

Lanky's native `TermIR` (`src/lanky/ir/ops.py`, `src/lanky/ir/nodes.py`) is
**lossless by construction**:

| Category | Examples | `TermIR` behavior |
| --- | --- | --- |
| **Permitted syntactic normalization** | `(a + b) + c`, `(a * b) * c`, `(a ^ b) ^ c`, `-x` | Associative flattening of `Add`, non-negated `Product`, and `BitwiseXor`; unary negation stored as `Product((-1, x))`. |
| **Exact rational preservation** | `Fraction(1, 3) * x + Fraction(2, 5)` | Preserved natively as exact `Fraction` nodes without floating-point rounding. |
| **Forbidden zero annihilation** | `0 * x`, `0 * (1 / x)` | **Never folded**; stays `Product((0, Quotient(1, Var('x'))))`. |
| **Forbidden self-cancellation** | `x - x`, `x / x`, `(x / y) * y`, `-(-x)` | **Never cancelled**; stays explicit `Add`/`Quotient`/`Product` AST nodes. |
| **Forbidden identity / power folding** | `x + 0`, `1 * x`, `x ** 0`, `abs(x) ** 2` | **Never folded** until proved explicitly in `ProofIR` or Lean. |
| **Forbidden float-to-exact coercion** | `0.1 + x` | Keeps `0.1` as a `float` literal rather than silently guessing `Fraction(1, 10)`. |
| **Forbidden silent Python coercion** | `bool(x == y)`, `hash(x)`, `str(x)`, `float(x)` inside annotations | Refused immediately with `SymbolicBoolError` or `TypeError`. |

In addition, every `@claim` carries a separate reading-fidelity check
(`lanky.faithful`) that re-runs the Python annotation at concrete values and
compares it against `TermIR` evaluation, ensuring the ledger's `EFFECTIVE`
column never overstates agreement between Python and the symbolic AST.

---

## Layer 2: Minimal Auditable Lean Statement Printer & Standalone `.lean` Export

When an obligation reaches Lean, the **statement printer**
(`lanky.backends.lean.printer`: `statement_of`, `print_lean`) sits on the trust
boundary: you must be able to read the emitted Lean theorem statement directly
and confirm that it states the mathematics you meant.

To keep this boundary small and independently inspectable:

- Every theorem disables implicit binder invention (`set_option autoImplicit false in`)
  and refuses any free variable not bound by a parameter or quantifier.
- Every theorem finishes with `#print axioms _root_.Lanky.<name>`, and Lanky
  accepts a proof only when Lean answers every audit line with axioms in
  `{propext, Classical.choice, Quot.sound}`.
- Any E-graph, interval, or Lean certificate can be exported as a
  **self-contained `.lean` file** verifiable directly with `lean` or
  `lake build`, with **zero Python and zero Lanky runtime**:

```python
from fractions import Fraction
from lanky.backends.lean import export_lean_certificate, replay_certificate_in_lean
from lanky.ir import Comparison, Var
from lanky.oracles.egraph import EGraphOracle
from lanky.prelude import Int
from lanky.proof_ir import Obligation

x, y = Var("x"), Var("y")
ob = Obligation(
    id="diff_of_squares",
    params=(("x", Int), ("y", Int)),
    goal=Comparison((x + y) * (x - y), "==", x**2 - y**2),
)
eg_cert = EGraphOracle().prove_obligation(ob)           # evidence_tier="egraph-proved"
lean_cert = replay_certificate_in_lean(eg_cert, ob)     # evidence_tier="lean-proved"
source = export_lean_certificate(eg_cert, ob, "diff_of_squares.lean", check_in_lean=True)
```

From the command line, `lanky export-lean` performs the same export from
serialized `ProofIR` JSON files:

```console
$ lanky export-lean cert.json --obligation obligation.json --check -o cert.lean
$ lean cert.lean
```

---

## Layer 3: Exact Evidence Tiers & Kernel-Checked Proof Replay

Lanky never collapses different strengths of assurance into a blanket
`"verified"` label. `Certificate` enforces the exact `EvidenceTier` enum at
construction time and rejects `"verified"` with `ValueError`:

| `evidence_tier` | Producer | What is trusted |
| --- | --- | --- |
| `lean-proved` | Lean 4 kernel (`LeanOracle` or `replay_certificate_in_lean`) | Lean 4 kernel + minimal statement printer (zero Python search engines in TCB). |
| `egraph-proved` | `EGraphOracle` (`lanky.egraph`) | Pure-Python E-graph saturation + step-by-step rewrite replay over `DEFAULT_RULES` / `SEMIRING_RULES`. |
| `interval-proved` | `IntervalOracle` (`lanky.intervals`) | Pure-Python exact outward-rounded rational interval arithmetic & box bisection. |
| `isl-decided` | Polyhedral / ISL plugins | External integer-set decision procedure. |
| `cas-checked` | `CASOracle` (SymPy) / `lanky.interop.maxima` (Maxima) | Heuristic computer-algebra simplification. |
| `numerically-tested` | Property tester / fuzzing | Finite sample evaluation (evidence only, never a proof). |
| `refuted` | Counterexample witness | Concrete falsifying assignment. |

### Absorbing-`REFUTED` `ProofStatus` Lattice & Unforgeable `LeanProofWitness`

Since `v0.18.0`, Lanky enforces two soundness-by-construction invariants directly
in `lanky.proof_ir.lattice` and `lanky.backends.lean.witness`:

1. **Absorbing-`REFUTED` lattice (`ProofStatus`, `SoundnessError`)**:
   `ProofStatus.REFUTED` is the absorbing bottom (`⊥`) of the evidence lattice.
   - `can_waive(status_or_cert)` returns `False` for `REFUTED`.
   - `waive_obligation(ob_or_cert, reason, ...)` records an explicit
     `status="waived"` (`evidence_tier=None`) certificate for unsettled
     obligations, and raises `SoundnessError` (a `ValueError` subclass) if any
     input, prior certificate, or status is `REFUTED`.
   - `assert_not_refuted(value, action=...)` guards every transition and upgrade.
   - `merge_evidence_tiers(*tiers)` computes the weakest-link meet across
     certificates or tiers, always returning `EvidenceTier.REFUTED` whenever any
     input is `REFUTED` (even alongside `EvidenceTier.LEAN_PROVED`).
2. **Sealed, unforgeable `LeanProofWitness` capability token**:
   - `LeanProofWitness` (`lanky.backends.lean.witness`) has a module-private
     seal, blocks subclassing (`__init_subclass__`), registers live instances in
     a private `WeakSet`, and is statically guarded by an AST ratchet so it can
     only be minted inside `src/lanky/backends/lean/` upon live Lean 4 kernel
     verification (`exit_code == 0`, `has_sorry is False`, clean `#print axioms`
     within `TRUSTED_LEAN_AXIOMS`).
   - Constructing `Certificate(..., evidence_tier="lean-proved")` directly
     without a live witness raises `SoundnessError`; callers must upgrade via
     `upgrade_to_lean_proved(cert, witness)` (verified by
     `is_valid_lean_witness(witness)`).
   - Persisted JSON `lean-proved` certificates deserialized via
     `Certificate.from_dict()` have their embedded `lean_witness` metadata
     validated for axiom/exit/sorry integrity and are explicitly marked
     `cert.is_deserialized == True` (`cert.has_live_lean_witness == False`) so
     persisted artifacts can never masquerade as live in-process witnesses.

### Removing `lanky.egraph`, `lanky.intervals`, and Finite Refuters from the TCB

Because `EGraphOracle`, `IntervalOracle`, numerical-safety certificates, and
schedule/MPI obligations emit structured `ProofIR` nodes, unified
`lanky.backends.lean.replay_proof_ir` replays all of them into standalone Lean 4
proofs and verifies them in the real Lean 4 kernel:

1. **E-graph `AlgebraicRewrite` $\to$ Lean 4 `calc` replay:**
   Takes the ordered `EquivalenceProof.steps` from `AlgebraicRewrite` and emits
   a step-by-step Lean 4 `calc` chain (annotated with each rule name and
   `lemma_ref`, using core Lean 4 `grind`/`rfl` or Mathlib `ring`/`norm_num`/`rw`,
   with zero `sorry` and zero `axiom`). When Lean's kernel accepts the theorem
   and passes `#print axioms`, `replay_certificate_in_lean` mints a live
   `LeanProofWitness` and upgrades to `evidence_tier="lean-proved"` with
   `metadata["replayed_from"] = "egraph-proved"`.
2. **Interval `IntervalCert` $\to$ Lean 4 subdivision & bilinear-bound replay:**
   Takes the exact `Fraction` input `bounds` and leaf `subdivisions` from
   `IntervalCert`, reconstructs the axis-aligned bisection decision tree as
   nested Lean 4 `by_cases` splits, and on each leaf sub-box emits bottom-up
   enclosure witnesses:
   - exact four-corner bilinear nonnegativity identities
     `((b - a) * (d - c)) * (u * v - lo) = ∑ w_ij * (corner_ij - lo)` via
     `mul_nonneg` (for arbitrary signed products),
   - sign-split square and even-power bounds,
   - denominator nonvanishing (`v ≠ 0`, `div_mul_cancel`) and order witnesses
     for rational quotients, and
   - sign-split bounds for `abs(u)`.
   When Lean's kernel accepts the theorem and passes `#print axioms`,
   `replay_certificate_in_lean` upgrades the certificate to
   `evidence_tier="lean-proved"` with `metadata["replayed_from"] = "interval-proved"`.
3. **Numerical-safety & piecewise-synthesis replay (`core-rat` + `mathlib-real`):**
   `replay_proof_ir` directly replays `CondBoundCert`, `FloatFormatCert`
   (including FTZ error bounds), `ErrorBudgetCert` (`multipole_truncation`,
   `bernstein_ellipse`, `trapezoidal_strip`), and `PiecewiseSynthesisResult` /
   `PiecewiseProofBundle` (`GuardedIf`/`GuardedBranch` equivalence + per-branch
   condition bounds) in either zero-Mathlib `core-rat` or `mathlib-real`.
4. **Loop schedule & stateful MPI rank-invariance replay (`core-int` + `core-rat`):**
   - `ScheduleOrderObligation` runs a fast finite-model refuter for RAW/WAR/WAW
     lexicographic order preservation (immediately refuting carried-WAR fission
     or illegal fusion as `REFUTED`), then replays valid transforms in
     zero-Mathlib `core-int` Lean 4 (`omega`).
   - `RankInvarianceObligation` runs a fast 1-rank vs 2-rank concrete refuter
     with non-zero initial output sentinels (`[7, 13, 19, ...]`) covering pure
     pointwise overwrites, in-place accumulation (`write_kind="accumulate"`),
     and partial reductions with `untouched_elements`
     (`write_kind="partial_reduce"`). Naive `reduction_strategy="full_allreduce"`
     is immediately refuted when untouched elements or initial accumulators are
     summed `P` times, while valid `rank0_init`, `delta_reduce`, and disjoint
     slice writes replay in zero-Mathlib `core-rat` Lean 4 (`grind`) for all
     rational initial output values `y0 : Rat` and rank counts.

### Replay dialects and honest non-upgrade

- **Core Lean 4 (no Mathlib required):**
  - Pure integer/natural obligations replay in the `core-int` dialect (`Int`
    with `0 ≤ n` guards).
  - Rational/bounded-interval obligations replay in the `core-rat` dialect
    using core Lean 4's built-in exact ordered field `Rat` (`ℚ`), so standalone
    `.lean` certificates compile with bare `lean` and zero Mathlib download.
- **Mathlib mode (`LANKY_LEAN_MATHLIB` or `mathlib=True`):**
  - Real and complex obligations replay in the `mathlib-real` dialect over `ℝ`
    and `ℂ` (`import Mathlib`).
- **No silent tier inflation:** calling `replay_certificate_in_lean(..., check_in_lean=False)`
  renders and screens the `.lean` source but **never** upgrades
  `evidence_tier` to `"lean-proved"`. If Lean is unavailable or rejects a
  replayed proof, the returned certificate is `declined` or `unproved` with
  `evidence_tier=None`. Certificate–obligation mismatches (`obligation_digest`)
  are rejected with `ValueError`.

---

## Layer 4: Deterministic Sort Checking & First-Class Partiality / Domain Guards

Python's partial operations (`/`, `//`, `%`, `sqrt`, `log`) raise on invalid
inputs, whereas Lean's core and Mathlib operations are total (`x / 0 = 0`,
`Real.sqrt (-1) = 0`, `Real.log 0 = 0`). Ignoring that gap would allow a proof
in Lean that relies on totalized junk values.

Lanky enforces deterministic sort and partiality accounting across the stack:

1. **Binder domain guards are never dropped:**
   `Nat` binds `0 ≤ n`, `Fin[n]` binds `0 ≤ i` and `i < n`, and `Refined` sorts
   carry every refinement predicate into `Obligation.params` and into Lean
   theorem hypotheses (`domain_guards`). Family applications `f[idx]` are
   checked against their declared `Fin[n]` / `Nat` domains before Lean prints
   a theorem (`printer_checks.py`).
2. **Explicit partial-operation domain-guard obligations:**
   `lanky.proof_ir.domain_guard_obligations(obligation)` extracts first-class
   `Obligation` records for every partial operation in an obligation's
   parameters, hypotheses, and goal:
   - `y != 0` (`div-by-zero`) for `Quotient`, `FloorDiv`, and `Remainder`,
   - `x >= 0` (`sqrt-domain`) for real `sqrt(x)`,
   - `x > 0` (`log-domain`) for real `log(x)`,
   preserving all enclosing binders, refinements, and hypotheses.
3. **Complex branch-cut side conditions & semantic notes:**
   In Mathlib mode, `statement_of` attaches branch-cut side conditions for
   complex `log` and `sqrt` that Lean must discharge alongside the main claim,
   `lanky.semantics.notes` records any unguarded totalization gap on every
   ledger fact, and `lanky.diagnose.arith_safety_obligations` synthesizes
   arithmetic-safety obligations for fuzzing and kernel verification.

---

## Kept answers and edited files

Lean is slow, so Lanky keeps its answers on disk and reads them back. A kept answer
stands only for the question it was given to.

| What changes | What happens |
| --- | --- |
| The statement, a hypothesis, a binder, the proof or an option of the theorem | The answer is filed under the whole Lean source, and the source is compared again when it is read. Another source is another question. |
| The Lean toolchain | Its version is part of the key. In Mathlib mode its origin is too, unless it is the standard one. |
| Mathlib | Its revision is part of the key, and so is the trace its build left. A lemma changed in place and built again gives another trace. |
| Lanky's own audit of Lean's answer | The code that judges an answer is part of the key. A correction to it asks Lean again. |
| A file, while it is being checked | `lanky check` reads the file again at the end, and the modules imported from beside it. If one differs there is no answer, and the exit code is 1. |
| A module a file imports, between two checks in one process | Python imports a module once, so the second check would use the old one. Lanky says so and does not check. |

`lanky check` compiles your files from their text each time. Python would take the
compiled copy in `__pycache__` when an edit keeps the length of a file and comes within a
second of the last one.

What this does not cover:

- A module that your own program imported before it called `lanky.check`. Lanky did not
  load it and cannot say which text it was.
- A data file that your module reads. Lanky does not know about it.
- A file edited and put back while it is checked. The text read at the end is the text
  checked, but an import in between may have seen the other one.
- A Mathlib whose compiled files were changed without a build, or built in part. Its
  trace is then the old one.
- Someone who can write to the cache directory. They can write an answer that Lean never
  gave. Set `LANKY_LEAN_PROOF_CACHE` to a directory only you can write to, or remove the
  directory to ask Lean again.

---

## Summary: What Is (and Is Not) in the TCB

| Component | In the TCB for `lean-proved`? | Role |
| --- | --- | --- |
| Lean 4 kernel & standard axioms (`propext`, `Classical.choice`, `Quot.sound`) | **Yes** | Checks every proof term and answers `#print axioms`. |
| `LeanProofWitness` capability gate (`lanky.backends.lean.witness`, `lanky.proof_ir.lattice`) | **Auditable boundary** | Ensures `"lean-proved"` is minted only after live Lean verification and `REFUTED` (`⊥`) is never waived or upgraded. |
| Lean statement printer (`lanky.backends.lean.printer`, replay headers) | **Auditable boundary** | Prints the theorem statement you inspect in standalone `.lean` output. |
| `lanky.audit` (`screen`, `audit_failure`) | **Auditable boundary** | Ensures zero `sorry`, zero custom `axiom`, no `native_decide`, and exact axiom-audit parsing. |
| `lanky.ir` (`TermIR`), `lanky.proof_ir` (`ProofIR`) | **No** (for `lean-proved`) | Untrusted lossless AST and proof-exchange IR; bugs can fail to find a proof, never forge one past Lean. |
| `lanky.egraph`, `lanky.intervals`, `lanky.diagnose`, `lanky.cas`, `lanky.induction`, `lanky.sums` | **No** (once replayed in Lean) | Untrusted certificate producers whose proofs are re-checked by Lean's kernel. |

See [Proofs checked by Lean](lean.md) for Lean/Mathlib setup and
[Where things are](source-map.md) for the module map.
