# Take a result on a citation

Some results lanky cannot establish. A sum needs Mathlib in Lean, and a theorem
from a textbook may need a great deal more. Such a result enters the ledger on
the word of a reference, as a claim taken on a source, and what is derived
from it says so. `examples/citation.py` holds Gauss's sum again, Nicomachus's
theorem taken on a citation, and the closed form of the sum of cubes, which
follows from the two. (`examples/nicomachus.py` proves Nicomachus's theorem,
by a chain through a fact lanky knows; see
[A fact over a family](known.md#a-fact-over-a-family).)

```python
@claim(cite="Nicomachus of Gerasa, Introduction to Arithmetic")
def nicomachus(n: Nat) -> sum(i**3 for i in Fin[n + 1]) == sum(i for i in Fin[n + 1]) ** 2:
    """The sum of the first cubes is the square of the sum of the first numbers."""


@claim(uses=[nicomachus, gauss])
def cubes(n: Nat) -> 4 * sum(i**3 for i in Fin[n + 1]) == (n * (n + 1)) ** 2:
    """Four times the sum of the cubes of ``0 .. n`` is ``(n * (n + 1)) ** 2``."""
```

A cited claim is written like any claim, with `cite=` naming the source. An
empty source raises `TypeError` where it is written, because a claim with
nothing behind it is what an `assumed` claim already is. `uses=` takes
claims, cited claims, facts or fact ids, and becomes the `rests_on` of the
claim's fact. (lanky 0.5 wrote `@axiom(cite=...)`, which is refused now with
the line to write.)

```console
$ uv run lanky check --table examples/citation.py
STATUS                   EFFECTIVE  BY             WHERE           OWNER       STATEMENT
-----------------------  ---------  -------------  --------------  ----------  -------------------------------------------------------------------------
tested                   tested     property-test  citation.py:34  gauss       n : Nat |- 2*sum(i for i in Fin(n + 1)) == n*(n + 1)
tested                   tested     python         citation.py:34  gauss       the term computes what the annotations compute
assumed (cited)          assumed    -              citation.py:39  nicomachus  n : Nat |- sum(i**3 for i in Fin(n + 1)) == sum(i for i in Fin(n + 1))**2
tested                   tested     python         citation.py:39  nicomachus  the term computes what the annotations compute
tested under nicomachus  assumed    property-test  citation.py:44  cubes       n : Nat |- 4*sum(i**3 for i in Fin(n + 1)) == (n*(n + 1))**2
tested                   tested     python         citation.py:44  cubes       the term computes what the annotations compute

6 facts: 1 assumed, 5 tested

WITHOUT MATHLIB: gauss and cubes are not proved, since only Lean with Mathlib can state them. To have Lean prove them: python -m lanky.mathlib ~/mathlib (about 7 GB), then export LANKY_LEAN_MATHLIB=~/mathlib.

CITED nicomachus at citation.py:39: Nicomachus of Gerasa, Introduction to Arithmetic
```

The same with Lean and without it, since every statement has a sum in it
([Mathlib mode](lean.md#prove-it-with-mathlib) proves `gauss` and `cubes`), but for the `WITHOUT
MATHLIB` line, which core Lean prints and a machine without Lean does not.
Four things in that output are new.

- `assumed (cited)`. The claim is taken on its citation, which the `CITED`
  line under the table shows and `--json` carries as `cite` in its provenance,
  and no oracle is asked to establish it. It is still sampled for a
  counterexample, because a citation copied down wrong states something the
  reference does not.
- `tested under nicomachus`. `cubes` survived its draws, and the status names
  the assumptions it rests on: whatever it rests on, directly or through other
  facts, that nothing here established. That is a cited claim, another `assumed`
  fact, a `refuted` one, a fact on a circle of facts that rest on each other,
  or an id this ledger does not hold: a claim of another file, since each
  file checked has a ledger of its own, or an id written wrong. `lanky check`
  names such an id in an `UNRESOLVED` line under the table, since in the row it
  reads like any other assumption. `gauss` is not among them, because it is
  tested.
- The `EFFECTIVE` column. What each fact is worth once what it rests on is
  counted: the weakest status over the fact and everything below it, so a
  proof from an assumption is worth the assumption. The column is there only
  when some fact is worth less than its own status says: in `gauss.py`'s
  ledger where Lean proves `scan_monotone`, whose proof is worth the
  `tested` reading it rests on, and not where it does not.
- The `CITED` line. Each cited claim is named under the table with the
  citation it is taken on, one line per claim in the table's order, since that is what
  stands behind its row and behind every `under` that names it.

A cited claim has a reading too, `tested` here. Nothing about the cited
claim rests on it, since the claim is `assumed` on its citation whatever its
reading is worth, but a refuted one would fail the check, and leave
everything that rests on the claim worth `refuted`.

The status column is still each fact's own. `tested` says how strongly `cubes`
is established given what it uses; the oracles decide it as they decide any
claim, and are not handed the statements it uses. `--json` carries
`rests_on`, `effective`, `effective_heuristic` and `under` for every fact, and
the exit code depends on none of them: it is 0 here, since nothing is refuted.

Copy the cited claim down wrong, with `i**2` for `i**3` on the left, and the
property tester refutes it at `n = 3`. The row reads `refuted (cited)`,
`cubes` is worth `refuted` in the `EFFECTIVE` column, the counterexample is
printed under the table, and `lanky check` exits 1. So does a cited claim whose hypotheses were copied
down so that nothing satisfies them, once Lean shows them inconsistent: it
reads `assumed (cited) (vacuous)`, as a proved claim would read `proved
(vacuous)`. `pytest examples/citation.py` samples the cited claim as a test
item too.

A plugin's facts rest on facts the same way: it sets `rests_on` on the facts
it builds, naming other facts by id.

An id names a definition: `claim:citation.gauss@34` is the kind, the
module, the qualified name and the line. The module is the name the file's
path gives it under its source root, `citation` for `examples/citation.py`
and `pkg.helpers` for `root/pkg/helpers.py`, and not the name it was imported
under. So a claim that `main.py` imports with `from helpers import lemma`
and names in `uses=` has the id there that it has in `helpers.py`'s own
ledger, `claim:helpers.lemma@12` in both. `lanky check main.py helpers.py`
still gives each file its own ledger, so `main.py`'s names the id in an
`UNRESOLVED` line, and it is the id of the row in `helpers.py`'s ledger and in
the `--json` list. A plugin builds its ids with `lanky.ledger.fact_id(kind,
owner, module, line)`, and `lanky.check.module_name(path)` gives it the module
of the file a definition's code was compiled from; loopty keys every fact of a
kernel that way.

## Check a derivation against what it rests on

Much of what a consumer of lanky wants checked is a transformation rather than
a formula: an integral representation taken to the boundary, a loop nest
rescheduled. That is a *rewrite*. Some tool turns a source into a target, and
an obligation between the two says when that was sound. `@rewrite` states one:
it decorates a function of no arguments that returns `(source, target)`, with
`obligation="..."` naming what has to hold (`"equal"` by default). Its fact
has kind `rewrite`, a `lanky.RewriteTerm` as its term and the statement
`source ~> target (obligation)`, and an oracle that knows the obligation
decides it; nothing else takes it, so an undecided rewrite stays `assumed`. A
plugin that builds its facts itself calls `lanky.rewrites.rewrite_fact`.

`examples/pytential_skie.py` is the worked case. It asks, for five integral
representations of the kind a pytential user writes, whether each gives a
boundary integral equation of the second kind on a closed boundary of class
C²: `c*I` plus a compact operator, with `c` not zero. Its rule engine, an
algebra of the operators `I`, `S`, `D`, `S'` and `D'` with polynomial
coefficients, is in `examples/layer_potentials.py`, where a plugin's would be;
lanky itself knows nothing about layer potentials.

```console
$ uv run python examples/pytential_skie.py
On a closed boundary of class C2, each representation gives, from the side shown:

problem                                         representation            boundary equation                        verdict
----------------------------------------------  ------------------------  ---------------------------------------  --------------------------------
Laplace, interior Dirichlet                     u = D sigma               (-1/2*I + D) sigma = f                   second kind
Laplace, interior Dirichlet                     u = S sigma               S sigma = f                              refused: no identity term
Laplace, interior Neumann                       u = S sigma               (1/2*I + S') sigma = g                   second kind
Helmholtz, exterior Dirichlet (combined field)  u = (D - 1j*eta*S) sigma  (1/2*I + D - 1j*eta*S) sigma = f         second kind
Helmholtz, exterior Neumann (Burton-Miller)     u = (D - 1j*eta*S) sigma  (1j/2*eta*I + D' - 1j*eta*S') sigma = g  refused: D' is not c*I + compact

laplace_dirichlet_dlp: the identity coefficient is -1/2, not 0, and the rest is compact (D by compact_D). Under jump_D, compact_D.
laplace_dirichlet_slp: the identity coefficient is 0 and the rest is compact (S by compact_S): the operator is compact. Under jump_S, compact_S.
laplace_neumann_slp: the identity coefficient is 1/2, not 0, and the rest is compact (S' by compact_Sp). Under jump_Sp, compact_Sp.
helmholtz_combined_field: the identity coefficient is 1/2, not 0, and the rest is compact (D by compact_D, S by compact_S). Under jump_D, jump_S, compact_D, compact_S.
helmholtz_burton_miller: D' is not c*I + compact (hypersingular_Dp) and its coefficient is 1, not 0, while the rest is compact (S' by compact_Sp): the operator is not c*I + compact either. Under jump_Dp, jump_Sp, compact_Sp, hypersingular_Dp.

pytential is not importable here, so the rows were built with this file's operators alone.

The axioms are taken on a citation: `lanky check examples/pytential_skie.py` lists them, and what each verdict is decided under.
```

Each claim is a rewrite from the trace of a representation to the operator it
is said to give, under the obligation `jump relations`, together with a
verdict about that operator. The rules are eight claims taken on a
citation: the four jump relations, `compact(S)`, `compact(D)`, `compact(S')`,
and `~scalar_plus_compact(D')`, which says that `D'`, being hypersingular, is
no multiple of the identity plus a compact operator. The engine reads its
rules off their statements and applies nothing else about layer potentials;
of operators in general it uses only that compact ones form a linear space and
that the identity is not one of them.

```console
$ uv run lanky check --table examples/pytential_skie.py
STATUS                                                        EFFECTIVE  BY             WHERE                  OWNER                     STATEMENT
------------------------------------------------------------  ---------  -------------  ---------------------  ------------------------  -----------------------------------------------------------------------------------------
assumed (cited)                                               assumed    -              pytential_skie.py:100  jump_S                    gamma : C2Boundary, s : Side |- trace(S, s) == S
assumed                                                       assumed    -              pytential_skie.py:100  jump_S                    the term computes what the annotations compute
assumed (cited)                                               assumed    -              pytential_skie.py:105  jump_D                    gamma : C2Boundary, s : Side |- trace(D, s) == 1/2*s*I + D
assumed                                                       assumed    -              pytential_skie.py:105  jump_D                    the term computes what the annotations compute
assumed (cited)                                               assumed    -              pytential_skie.py:110  jump_Sp                   gamma : C2Boundary, s : Side |- normal_derivative(S, s) == -1/2*s*I + S'
assumed                                                       assumed    -              pytential_skie.py:110  jump_Sp                   the term computes what the annotations compute
assumed (cited)                                               assumed    -              pytential_skie.py:115  jump_Dp                   gamma : C2Boundary, s : Side |- normal_derivative(D, s) == D'
assumed                                                       assumed    -              pytential_skie.py:115  jump_Dp                   the term computes what the annotations compute
assumed (cited)                                               assumed    -              pytential_skie.py:124  compact_S                 gamma : C2Boundary |- compact(S)
assumed                                                       assumed    -              pytential_skie.py:124  compact_S                 the term computes what the annotations compute
assumed (cited)                                               assumed    -              pytential_skie.py:129  compact_D                 gamma : C2Boundary |- compact(D)
assumed                                                       assumed    -              pytential_skie.py:129  compact_D                 the term computes what the annotations compute
assumed (cited)                                               assumed    -              pytential_skie.py:134  compact_Sp                gamma : C2Boundary |- compact(S')
assumed                                                       assumed    -              pytential_skie.py:134  compact_Sp                the term computes what the annotations compute
assumed (cited)                                               assumed    -              pytential_skie.py:139  hypersingular_Dp          gamma : C2Boundary |- ~scalar_plus_compact(D')
assumed                                                       assumed    -              pytential_skie.py:139  hypersingular_Dp          the term computes what the annotations compute
decided under jump_D                                          assumed    layer-rules    pytential_skie.py:163  laplace_dirichlet_dlp     trace(D, INTERIOR) ~> -1/2*I + D (jump relations)
tested                                                        tested     property-test  pytential_skie.py:163  laplace_dirichlet_dlp     coefficient of I: -1/2 != 0
decided under jump_D, compact_D                               assumed    layer-rules    pytential_skie.py:163  laplace_dirichlet_dlp     -1/2*I + D is second kind
decided under jump_S                                          assumed    layer-rules    pytential_skie.py:169  laplace_dirichlet_slp     trace(S, INTERIOR) ~> S (jump relations)
decided under jump_S, compact_S                               assumed    layer-rules    pytential_skie.py:169  laplace_dirichlet_slp     S is first kind: no identity term
decided under jump_Sp                                         assumed    layer-rules    pytential_skie.py:175  laplace_neumann_slp       normal_derivative(S, INTERIOR) ~> 1/2*I + S' (jump relations)
tested                                                        tested     property-test  pytential_skie.py:175  laplace_neumann_slp       coefficient of I: 1/2 != 0
decided under jump_Sp, compact_Sp                             assumed    layer-rules    pytential_skie.py:175  laplace_neumann_slp       1/2*I + S' is second kind
decided under jump_D, jump_S                                  assumed    layer-rules    pytential_skie.py:181  helmholtz_combined_field  trace(D - 1j*eta*S, EXTERIOR) ~> 1/2*I + D - 1j*eta*S (jump relations)
tested                                                        tested     property-test  pytential_skie.py:181  helmholtz_combined_field  coefficient of I: 1/2 != 0
decided under jump_D, jump_S, compact_D, compact_S            assumed    layer-rules    pytential_skie.py:181  helmholtz_combined_field  1/2*I + D - 1j*eta*S is second kind
decided under jump_Dp, jump_Sp                                assumed    layer-rules    pytential_skie.py:187  helmholtz_burton_miller   normal_derivative(D - 1j*eta*S, EXTERIOR) ~> 1j/2*eta*I + D' - 1j*eta*S' (jump relations)
decided under jump_Dp, jump_Sp, compact_Sp, hypersingular_Dp  assumed    layer-rules    pytential_skie.py:187  helmholtz_burton_miller   1j/2*eta*I + D' - 1j*eta*S' is not second kind: D' is not c*I + compact

29 facts: 16 assumed, 10 decided, 3 tested

WITHOUT LEAN: laplace_dirichlet_dlp, laplace_neumann_slp and helmholtz_combined_field are not proved. To have Lean prove what it can: pip install "lanky[lean]", and Lean v4.29.1 from elan (elan default leanprover/lean4:v4.29.1).

CITED jump_S at pytential_skie.py:100: For Laplace, R. Kress, Linear Integral Equations, 3rd ed., Springer, 2014, Thm. 6.15, (6.24). For Helmholtz, D. Colton and R. Kress, Inverse Acoustic and Electromagnetic Scattering Theory, 4th ed., Springer, 2019, Thm. 3.1, (3.1), §3.5 after (3.107).
CITED jump_D at pytential_skie.py:105: For Laplace, R. Kress, Linear Integral Equations, 3rd ed., Springer, 2014, Thm. 6.18, (6.28). For Helmholtz, D. Colton and R. Kress, Inverse Acoustic and Electromagnetic Scattering Theory, 4th ed., Springer, 2019, Thm. 3.1, (3.3), §3.5 after (3.107).
CITED jump_Sp at pytential_skie.py:110: For Laplace, R. Kress, Linear Integral Equations, 3rd ed., Springer, 2014, Thm. 6.19, (6.33). For Helmholtz, D. Colton and R. Kress, Inverse Acoustic and Electromagnetic Scattering Theory, 4th ed., Springer, 2019, Thm. 3.1, (3.2), §3.5 after (3.107).
CITED jump_Dp at pytential_skie.py:115: For Laplace, R. Kress, Linear Integral Equations, 3rd ed., Springer, 2014, Thms. 6.20, 7.32, (7.43). For Helmholtz, D. Colton and R. Kress, Inverse Acoustic and Electromagnetic Scattering Theory, 4th ed., Springer, 2019, Thms. 3.1, 3.3, (3.4), §3.5 after (3.107).
CITED compact_S at pytential_skie.py:124: For Laplace, R. Kress, Linear Integral Equations, 3rd ed., Springer, 2014, (6.24), Thm. 2.30 (C), Problem 4.5 and text after (6.52) (L²). For Helmholtz, D. Colton and R. Kress, Inverse Acoustic and Electromagnetic Scattering Theory, 4th ed., Springer, 2019, Thms. 3.4, 3.6, §3.5 after (3.107).
CITED compact_D at pytential_skie.py:129: For Laplace, R. Kress, Linear Integral Equations, 3rd ed., Springer, 2014, (6.29), (6.35), Thm. 2.30 (C), Problem 4.5 and text after (6.52) (L²). For Helmholtz, D. Colton and R. Kress, Inverse Acoustic and Electromagnetic Scattering Theory, 4th ed., Springer, 2019, Thm. 3.4 (C), §3.5 (3.97)–(3.98), (3.107) and Kress Problem 4.5 (L²).
CITED compact_Sp at pytential_skie.py:134: For Laplace, R. Kress, Linear Integral Equations, 3rd ed., Springer, 2014, (6.29), (6.36), Thm. 2.30 (C), Problem 4.5 and text after (6.52) (L²). For Helmholtz, D. Colton and R. Kress, Inverse Acoustic and Electromagnetic Scattering Theory, 4th ed., Springer, 2019, Thm. 3.4 (C), §3.5 (3.97)–(3.98), (3.107) and Kress Problem 4.5 (L²).
CITED hypersingular_Dp at pytential_skie.py:139: For Laplace, R. Kress, Linear Integral Equations, 3rd ed., Springer, 2014, §7.6, (7.48). For Helmholtz, D. Colton and R. Kress, Inverse Acoustic and Electromagnetic Scattering Theory, 4th ed., Springer, 2019, §3.1, (3.11), (3.13), §3.5 after (3.107).
```

That is the output without Lean. Each cited claim's reading is `assumed`: no
boundary can be drawn, so its annotations cannot be run again at a point, and
nothing rests on it, so no `DECLINED` line says so. With the `lean` extra
the three coefficient rows read `proved  lean`: `coefficient of I: -1/2 != 0` goes to Lean as
`(-1 : Int) ≠ 0`, the numerator's being nonzero, since core Lean has no
rationals, and that arithmetic is the one part of the argument Lean touches.
Nothing about compactness is claimed proved. Those are the `assumed (cited)`
rows, each verdict is `decided under` the ones it used, and in the `EFFECTIVE`
column it is worth what they are.

- **The decider says how far to trust it.** `layer-rules` has the trust class
  `decision-procedure`, as isl does. It accepts one-sided traces of
  combinations of `S` and `D` of one kernel, boundary operators made of `I`,
  `S`, `D`, `S'`, `D'` and such traces, and polynomial coefficients; within
  that fragment it answers every claim by exact polynomial arithmetic, and it
  declines everything outside it with the reason (a verdict that depends on a
  parameter's value, two operators that are not a multiple of the identity
  plus a compact one, two kernels, a trace no cited claim gives). A decider that can
  fail to answer inside its own fragment, or whose answers are not
  guaranteed, such as a computer-algebra simplifier, declares the class
  `heuristic`, which ranks between `test` and `decision-procedure`. The table
  marks a fact one decided as `decided (heuristic)`, a counterexample the
  property tester finds overrules it, and only a decision procedure or a
  kernel can make a fact vacuous.
- **A decline says why.** A claim outside the fragment is declined with the
  reason. Claim the second kind for the interior trace of `eta*D`:

  ```python
  @rules.second_kind
  def depends_on_eta():
      """Second kind only when eta is not 0."""
      return trace(eta * D, INTERIOR), -eta / 2 * I + eta * D
  ```

  The rewrite is decided, and the verdict, `-1/2*eta*I + eta*D is second
  kind`, reads `assumed`, as a claim no oracle knows does. Under the table
  `lanky check` prints `DECLINED depends_on_eta at` its place, with the reason
  the rules gave indented under it: `layer-rules: the identity coefficient
  -1/2*eta mentions eta, so the verdict depends on its value`. `declined` is
  a standard provenance key, read the same way whatever the plugin, and it
  does not change the exit code.
- **A refusal is a verdict, and names its term.** The single layer is claimed
  of the first kind (no identity term), and the Neumann trace of the combined
  field is claimed not of the second kind because of `D'`; both are decided.
  Claim the second kind for either and the verdict is refuted, with the term
  that prevents it in the reason.
- **A wrong derivation fails the check.** Write `1/2*I + D` for the interior
  trace of `D` and the rewrite is refuted, with the difference, `-I`, in the
  reason. Copy a jump relation down with its sign flipped and every rewrite
  that applies it is refuted, and the verdicts resting on those are worth
  `refuted` in the `EFFECTIVE` column.
- **pytential is optional.** Where it imports, the demonstration builds the
  five again with `pytential.sym` and translates them with
  `layer_potentials.from_pytential`, which reads `qbx_forced_limit` as the
  side, and checks two of pytential's own `DirichletOperator` pairs against
  the same rules. pytential is imported inside the demonstration only; it is
  not a dependency of lanky, and `import lanky` does not import it.
