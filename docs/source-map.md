# Where things are

A map of the repository for someone about to change it. See
[CONTRIBUTING.md](../CONTRIBUTING.md) for how to add a fact, and
[plugin evidence](plugin-evidence.md) for how to add a checker.

| what | where |
|---|---|
| terms, `Dim`/`dims`, the scope, annotation evaluation, binder tracing and what a plugin that traces asks of it (`current_trace`, `asked_by_if_clause`) | `src/lanky/terms.py` |
| sorts, `Fin`, `Fn`, refinement | `src/lanky/prelude.py` |
| `Status`, `Fact`, `Ledger`, and what a fact rests on | `src/lanky/ledger.py` |
| the seven plugin protocols (`Theory`, `Oracle`, `Executor`, `Verb`, `LemmaLibrary`, `TacticStrategy`, `ProvenanceClassifier`) and the registry | `src/lanky/plugins.py` |
| `@claim`, `@claim(cite=...)`, `@claim(under=...)`, `Claim` and `CitedClaim`, and the refusals of lanky 0.5's `@theorem` and `@axiom` | `src/lanky/theory.py` |
| `@condition`, `with` in its three forms, `name.conditions` and `ConditionNotMet` | `src/lanky/conditions.py` |
| `by(...)`, the claim's tree (`name.conclusion`, `.domain`, a point) and the refusals of lanky 0.5's proof forms | `src/lanky/surface.py` |
| `@rewrite`, `Rewrite`, `RewriteTerm` and `rewrite_fact` | `src/lanky/rewrites.py` |
| samplers and the property tester | `src/lanky/testing.py` |
| a claim's reading, checked by running its annotations again at drawn values | `src/lanky/faithful/` |
| where the readings still differ: division by zero, `log`, `sqrt` | `src/lanky/semantics.py` |
| lossless native symbolic AST (`TermIR`), evaluation, and pretty-printing | `src/lanky/ir/` |
| pure-Python symbolic differentiation (`diff`, `grad`, `jacobian`, `hessian`, `laplacian`) and multivariate Taylor expansion (`taylor_expand`, `verify_taylor_identity`) | `src/lanky/calculus/` |
| outward-rounded rational interval arithmetic and IEEE-754 `FloatFormatCert` (`f16`/`bf16`/`f32`/`f64`, FTZ) | `src/lanky/intervals/` |
| proof-carrying E-graph saturation (`RING_RULES`, `HORNER_RULES`, `FMA_RULES`, `CANCELLATION_RULES`, `RECURRENCE_RULES`, domain guards) | `src/lanky/egraph/` |
| lazy bidirectional interop with `pymbolic` and pure-Python `Maxima` | `src/lanky/interop/` |
| lazy domain-pack namespace (`lanky.libraries.hpc`, `.known`, `.algebra`, `.series_bounds`) | `src/lanky/libraries/` |
| the Lean printer, core Lean's dialect and Mathlib's | `src/lanky/lean.py`, `src/lanky/backends/lean/` |
| unified backend-agnostic `ProofIR` & `ObligationIR`: `Obligation`, `Certificate`, `ErrorBudgetCert`, absorbing-`REFUTED` `ProofStatus` lattice (`lattice.py`), `ScheduleOrderObligation` (`schedule.py`), and stateful `RankInvarianceObligation` (`rank_invariance.py`, `_rank_invariance_stateful.py`) | `src/lanky/proof_ir/` |
| sealed unforgeable `LeanProofWitness` capability token, unified `replay_proof_ir` / `replay_certificates_in_lean` (`core-int` / `core-rat` / `mathlib-real`), and standalone `.lean` export (`lanky export-lean`) | `src/lanky/backends/lean/witness.py`, `replay.py`, `_replay_render.py`, `_replay_num_certs.py`, `_replay_tcb.py` |
| de Bruijn / LCF trust boundary specification | `docs/trust-boundary.md` |
| high-density API cheatsheet & verified runnable recipes | `docs/cheatsheet.md` |
| Mathlib mode: the pinned project and its setup | `src/lanky/mathlib/`, `src/lanky/mathlib-project/` |
| induction over families: the search for a certificate, and the script Lean checks | `src/lanky/induction.py`, `src/lanky/oracles/lean.py` |
| exchanging finite sums: the order Python finds, and the script Lean checks | `src/lanky/sums.py`, `src/lanky/oracles/lean.py` |
| the proof lanky found, said back in Python: `--proofs` and `--steps` | `src/lanky/outline.py` |
| the oracles | `src/lanky/oracles/` |
| The steps a proof leaves open, and what each needs | `src/lanky/proofs/holes.py` |
| How much one claim may use of Lean | `src/lanky/backends/lean/limits.py` |
| The cost report (`--report json`) and the label of what a clock stopped | `src/lanky/costs.py`, `src/lanky/deadline.py` |
| `lanky.check`, `check_path`, the CLI, and child-process streaming | `src/lanky/check.py`, `src/lanky/cli.py`, `src/lanky/_subproc.py` |
| `lanky check --teeth`: small changes to the functions a claim is about, and the child process that checks the claims under each | `src/lanky/teeth/` |
| the files a check reads, compiled from their text and refused if they change | `src/lanky/sources.py` |
| reverse-mapped proof-failure diagnostics, missing-hypothesis suggestions, and `lanky explain` | `src/lanky/diagnostics.py`, `src/lanky/explain.py` |
| boundary fuzzing, delta shrinking, arithmetic-safety synthesis, `CancellationAudit` (`CondBoundCert`), and certified piecewise synthesis (`synthesize_safe_piecewise`, `GuardedIf`/`GuardedBranch`) | `src/lanky/diagnose/` |
| written proofs: the trace, the native run, the Lean they compile to, and the report at the Python line | `src/lanky/proofs/` |
| a family over the naturals filled in from its hypotheses, for the native run | `src/lanky/proofs/filled.py` |
| a written proof, lanky #140's `every_box` | `examples/every_box.py` |
| the CFL condition, named once, and what holds under it | `examples/upwind.py` |
| the pytential demonstration, and its rule engine | `examples/pytential_skie.py`, `examples/layer_potentials.py` |
| equations of polynomials, equational ideal reduction, differential identities, finite groups (`B_2`, `B_3`, `Z_2^d`), and plugin evidence export | `src/lanky/polynomials.py`, `src/lanky/oracles/polynomials.py`, `src/lanky/algebra.py`, `examples/octant_transform.py` |
| the bridge to sympy, and the CAS oracle | `src/lanky/cas.py`, `src/lanky/oracles/cas.py` |
| the sumpy demonstration, and its `mpmath` oracle | `examples/sumpy_recurrence.py` |
| sum factorization on hexahedra, grudge's tensor-product operators | `examples/sum_factorization.py` |
| the line-Taylor expansion pytential's QBX evaluates with | `examples/line_taylor.py` |
| FlashAttention's online softmax, split-K merge, and attention sinks | `examples/online_softmax.py` |
| bounds on `exp`, `cos` and `sin` beside a polynomial: the search, the check on whole numbers, and the script Lean checks | `src/lanky/series_bounds.py`, `src/lanky/oracles/series.py` |
| what lanky knows: library facts under plain names, and their Lean proofs | `src/lanky/known.py`, `src/lanky/oracles/known.py` |
| HPC indexing, Karras radix trees, octree `colleague[27]` / List-2, and dual-tree DFS stack bounds (core Lean 4 proofs, no Mathlib) | `src/lanky/hpc.py`, `src/lanky/oracles/hpc.py` |
| their proofs checked at release, for a machine without Lean | `src/lanky/oracles/release.py`, `src/lanky/oracles/make_receipts.py` |
| the axiom audit, and the screen for Lean text lanky did not write | `src/lanky/audit.py` |
| the known facts that fit a claim, by shape | `src/lanky/suggest.py` |
| `log|alpha|` with no square root, by two known facts | `examples/log_of_the_modulus.py` |
| Nicomachus's theorem, by a known fact over a family, and the same taken on a citation | `examples/nicomachus.py`, `examples/citation.py` |
