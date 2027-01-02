# Proofs checked by Lean

Lean is the strongest of Lanky's checkers. You do not write Lean to use it.
Lanky prints your claim as a Lean statement, looks for a proof, and reports
`proved` only when Lean accepts it. This page shows what is recorded of such
a proof, how to set up Mathlib for sums and real numbers, and three worked
cases. To write the proof yourself, in Python, see
[Write a proof](proofs.md). To install Lean, see [setup](setup.md).

## Read the provenance

```console
$ uv run lanky check --table examples/gauss.py --json out.json
```

The proved fact carries the Lean version, the tactic script and the whole
declaration that closed it (line-wrapped here; the stored source puts the
statement on one line):

```text
lean_version: v4.29.1

set_option autoImplicit false in
theorem Lanky.scan_monotone (n : Int) (h0_1 : 0 ≤ n) (cnt : Int → Nat) (off : Int → Nat)
    (h0 : (off 0 : Int) = 0)
    (hs : ∀ r : Int, 0 ≤ r → r < n → (off (r + 1) : Int) = (off r : Int) + (cnt r : Int)) :
    ∀ a : Int, 0 ≤ a → a < n + 1 → ∀ b : Int, 0 ≤ b → b < n + 1 → a ≤ b →
      (off a : Int) ≤ (off b : Int) := by
  intro a hd hd_1 b hd_2 hd_3 hg
  obtain ⟨b, rfl⟩ := Int.eq_ofNat_of_zero_le hd_2
  induction b with
  | zero =>
    first | omega | (have hzero : a = ((0 : Nat) : Int) := (by omega); subst hzero; ...) | ...
  | succ k ih =>
    have hcast : ((k + 1 : Nat) : Int) = (k : Int) + 1 := (by omega)
    try simp only [hcast] at *
    first | (have hstep := hs k (by omega) (by omega)) | skip
    by_cases hlt : (k : Int) < a
    ...

set_option autoImplicit false in
theorem Lanky.scan_monotone.as_cited :
    ∀ n : Int, 0 ≤ n → ∀ cnt : Int → Nat, ∀ off : Int → Nat, (off 0 : Int) = 0 →
      (∀ r : Int, 0 ≤ r → r < n → ...) → ∀ a : Int, ... → (off a : Int) ≤ (off b : Int) :=
  Lanky.scan_monotone

#print axioms _root_.Lanky.scan_monotone
#print axioms _root_.Lanky.scan_monotone.as_cited
```

The first line keeps Lean from binding a name the theorem does not, at a
type it would pick: lanky declines a statement with such a name before Lean
sees it, and with `autoImplicit` off Lean would refuse one too, as an unknown
identifier.

The hypotheses have the names the file gives them, `h0` and `hs`, so the
script cites `hs k` where the file says `hs`. The ones lanky adds, the `0 ≤
n` that makes `n` a natural, take a name no parameter has, here `h0_1`. A
hypothesis written `p & q` is two, `name_1` and `name_2`.

The command proves two more things. `Lanky.scan_monotone.as_cited` is the
claim as one proposition, proved from the theorem: a proof or a kernel that
cites `scan_monotone` restates exactly that text, which Lean has proved, and
never prints the claim again. And the last lines are an axiom audit. A claim
reads proved only when Lean answers it, once for each theorem and about that
theorem, with nothing beyond `propext`, `Classical.choice` and `Quot.sound`:
a proof resting on `sorry`, or on `native_decide`, which trusts the compiler,
is not a proof, and neither is a command that stopped Lean before the audit,
or declared the theorem somewhere else (`lanky.audit`).

Three representation choices are visible there. A natural is an `Int` with
`0 ≤ n` as a hypothesis, which is the integer reading every oracle shares (see
[One reading of arithmetic](check.md#one-reading-of-arithmetic)). A bounded
quantifier prints as a guarded `Int` quantifier, `∀ a : Int, 0 ≤ a → a < n + 1
→ ...`, rather than `∀ a : Fin (n + 1)`, because `omega` reasons about linear
integer arithmetic and the `Fin` form would bring coercions the lanky statement
does not mean. And `Fn[Fin[n], Nat]` prints as the total function `Int → Nat`,
whose values are cast, `(off a : Int)`, where they are used as numbers, with
boundedness living in the guards, which is sound as long as the statement
never mentions a point outside them. That last clause is a
check and not a hope: before printing anything, lanky shows that every
application of a family stays inside its domain, reading the argument as an
affine expression in the enclosing binders, so `off(r + 1)` against an
`off : Fn[Fin[n + 1], Nat]` with `r` in `Fin[n]` goes through and `off(n + 1)`
is declined with `UnsupportedTerm`. A declined statement falls to the property
tester, which has nothing to compare at such a point either and says so.

The script was not written by hand. The ladder tries `omega`, `decide`, `simp`,
`simp_all`, `simp_all <;> omega` and two intro-plus-closer scripts, and then an
induction strategy that reads its induction variable, its split variable and
every fresh name off the term. A guard `a <= b` says `b` is reached from `a` by
steps, so `b` is what gets induced on. It is an `Int`, so the script first
trades it for the natural it is, through its `0 ≤ b` hypothesis, and inducts on
that. When the ladder runs out, the fact comes back unchanged with
`lean_tried` in its provenance and the property tester takes it.

`lanky.oracles.lean.use_tactic(scan_monotone, "...")` pins a script by hand when
the ladder cannot find one, and the ledger records a pinned script exactly the
way it records a found one. The script is the proof that follows `:= by`, and
lanky writes every command around it, so a script with a `#` command such as
`#exit`, `set_option`, `native_decide`, a `namespace` or a declaration is never
sent to Lean. Importing the file still works, as `python` needs it to;
`lanky check` reads the claim as the other oracles leave it, names the script
under the table with what was found and what to write instead, and fails:

```text
REFUSED scan_monotone at gauss.py:39: the script use_tactic gives it is not sent to Lean, since it has #exit, a Lean command.
  Fix: take #exit out; lanky writes every command around the script, and lanky check --show-lean prints them.
```

The same source is one flag away without the JSON: `lanky check
examples/gauss.py --show-lean` prints, after everything else, the Lean of every
row that has some, the file that replays a proof and the statement of a claim
Lean did not prove, and `--show-lean scan_monotone` only the rows whose owner,
id or statement contains `scan_monotone`. The table itself never shows Lean.

A plugin's claims go through the same oracle. loopty states each fact isl
decides about a kernel as lanky terms, in parts (one per dependence class of a
loop transformation, say), with what isl found as hints, which Lean checks and
does not trust; a fact whose parts Lean proves reads `proved lean`, a line
under the table says how many of isl's facts Lean proved and how, and one Lean
did not prove keeps `decided`, with a `NOT PROVED` line naming the part and
why. `lanky.obligations` has the details.

## Prove it with Mathlib

Core Lean cannot state `gauss`: a sum is Mathlib's `Finset.sum`. Mathlib mode is
opt-in. It needs the `lean` extra and a toolchain, as core Lean does, plus a
Lake project with Mathlib fetched, and an environment variable naming that
project. lanky ships the project, pinned: Mathlib v4.29.1 on Lean v4.29.1, with
every dependency at a commit in its `lake-manifest.json`. One command sets it
up:

```console
$ uv run python -m lanky.mathlib ~/mathlib
wrote the pinned Mathlib project (v4.29.1) to /home/you/mathlib
...
Completed successfully!
Mathlib's packed downloads (410 MB) are in /home/you/mathlib/.lake/mathlib-cache, inside the project: deleting the project deletes them
ready: export LANKY_LEAN_MATHLIB=/home/you/mathlib
```

(abridged: the middle is Lake cloning Mathlib and the cache tool fetching it.)
It writes three files and runs `lake exe cache get`, which clones Mathlib and
its dependencies at the pinned commits and fetches the compiled files Mathlib
publishes: about 7 GB on disk and a few minutes. It never builds Mathlib from
source, which would take hours. The project is wherever you put it, and holds
everything the command fetched: the cache tool keeps what it downloads (about
400 MB, packed) in the project's `.lake/mathlib-cache`, so deleting `~/mathlib`
deletes all of it, unless `MATHLIB_CACHE_DIR` names another place, and the
line before `ready` says where they are. The REPL lanky builds goes where
`LANKY_LEAN_CACHE_DIR` says, as in core mode. Then:

```console
$ LANKY_LEAN_MATHLIB=~/mathlib uv run lanky check --table examples/gauss.py
STATUS  EFFECTIVE  BY      WHERE        OWNER          STATEMENT
------  ---------  ------  -----------  -------------  -------------------------------------------------------------------------
proved  tested     lean    gauss.py:31  gauss          n : Nat |- 2*sum(i for i in Fin(n + 1)) == n*(n + 1)
tested  tested     python  gauss.py:31  gauss          the term computes what the annotations compute
proved  tested     lean    gauss.py:39  scan_monotone  n : Nat, cnt : Fn[Fin(n), Nat], off : Fn[Fin(n + 1), Nat]
                                                       | h0: off(0) == 0
                                                       | hs: forall r in Fin(n). off(r + 1) == off(r) + cnt(r)
                                                       |- forall a in Fin(n + 1), b in Fin(n + 1) where a <= b. off(a) <= off(b)
tested  tested     python  gauss.py:39  scan_monotone  the term computes what the annotations compute

4 facts: 2 proved, 2 tested
```

Both claims are proved now, each worth the `tested` reading it rests on. The
oracle started its REPL in the project, imported
Mathlib once (seconds, and about 1.5 GB of memory), and elaborated each Mathlib
attempt in the environment the import left. `scan_monotone` is a claim of
integer arithmetic, so it is tried in core Lean first, in core Lean's dialect
and version, and is proved there as before, by the same induction. Only a claim
core Lean does not prove goes up Mathlib's ladder, where a statement core Lean
could print is printed the same way, and the core attempts run first, with
Mathlib's closing tactics added to theirs.
`gauss` is printed in the Mathlib dialect,

```text
theorem Lanky.gauss (n : Int) (h0 : 0 ≤ n) :
    2 * (∑ i ∈ Finset.Ico (0 : ℤ) (n + 1), i) = n * (n + 1)
```

where `Fin[n + 1]` is `Finset.Ico (0 : ℤ) (n + 1)`, so the binder is an
integer as a quantifier's is: the ascription keeps it one even when the bound
is a literal, which Lean would otherwise read as a `Nat`, where `i - 1`
truncates. Every Mathlib statement is declared in the `Lanky` namespace,
because Mathlib declares lemmas such as `mul_comm` at the root and a claim of
that name would otherwise be refused as already declared. The core attempts
fail, and so do Mathlib's whole-goal ones (`norm_num`, `positivity`, `ring`,
`field_simp`, `linarith`, `nlinarith`, `ring` after `push_cast` and after
`field_simp`, and two with `simp`), and the last script is an induction on `n`, which the
ladder chose because `n` is a natural parameter that the bound of a sum
mentions: trade `n` for the natural it is, and in each case take the last term
off the sum, which leaves the induction hypothesis and a polynomial identity
for `linarith`. The provenance records the script, the Mathlib revision as
`lean_mathlib`, and the source as a file that replays it, starting with
`import Mathlib`. `--verbose` prints the project on the Lean oracle's line.

The same variable makes `examples/citation.py` read `proved` for `gauss` and
`proved under nicomachus` for `cubes`, which the induction proves on its own.
It is still worth `assumed`, because `uses=` says what it rests on. In
`examples/nicomachus.py`, whose `nicomachus` is a claim with a proof (see
[A fact over a family](known.md#a-fact-over-a-family)), all three read `proved`.

What the Mathlib dialect adds, in brief (`src/lanky/lean.py` has the whole
account):

- `Real` and `Complex` are `ℝ` and `ℂ`, and `lanky.exp`, `lanky.log` and
  `lanky.sqrt` are `Real.exp`, `Real.log` and `Real.sqrt`, and
  `Complex.exp`, `Complex.log` and `Complex.sqrt` of a complex argument. The
  complex `log` and `sqrt` are `cmath`'s principal branches off the branch
  cut, the non-positive real axis, and not on it: `cmath` picks a side of the
  cut by the sign of a zero imaginary part, and Lean's `ℂ` has no signed
  zero. The replay file contains the conditions under which the readings
  agree. A raw logarithm needs an off-cut argument. A direct `exp(log(z))`
  needs only `z != 0` because the two logarithm branches have the same
  exponential. A preceding conjunct can supply a guard, and an existential
  can exhibit a point where both the conditions and the full predicate hold.
  `use_tactic(claim, script, side_condition=0)` pins the first condition's proof.
  With `y != 0`, `sqrt(x + y * 1j) ** 2 == x + y * 1j` is proved. The
  tester reads them as `cmath`'s principal branches too, enclosed off the cut
  and undecided on it. At a number they are Python's `math` and `cmath`
  functions, so the file still runs.
- A float literal is the rational number Python holds, `(1 / 2 : ℝ)` for
  `0.5`, and true division is division in a field, `(x : ℝ) / y`, because
  Python's `/` does not divide integers as integers either.
- `abs(x)` is `|x|`, and `‖z‖` for a complex `z`, which is the modulus Python
  computes.
- An integer floor division next to a real is ascribed, `x + (n / 2 : ℤ)`:
  Lean casts every leaf of an arithmetic tree to the widest type in it, and
  without the ascription `n / 2` would divide the cast `n` in `ℝ`.

The property tester reads a real statement as Lean does, over `ℝ`. It draws
`Real` and `Complex` as fractions, whatever their exactness class, and
encloses `exp`, `log` and `sqrt` in intervals with rational endpoints where
their values are not rational, so `(x + 1) - 1 == x` holds exactly and
`exp(x + y) == exp(x) * exp(y)` holds to within enclosures that agree to far
more bits than a float has. Both are `tested` without Mathlib and `proved`
with it, and a real claim is `refuted` only at a draw where the enclosures
exclude it. An equality whose sides agree counts as holding only where the
statement asserts it; under a negation or in a hypothesis the agreement
decides nothing, and neither does an order the enclosures straddle. So
`exp(x) * exp(-x) <= 1` is decided only at `x = 0`, where the value is
rational, and the tester draws again in place of every draw it drops, so all
200 valid draws are there, out of some three thousand. The row reads
`tested`, and a `WARNING` under the table says that the pass rests on thin
evidence: how many draws decided nothing, that the valid ones are all at
`{'x': Fraction(0, 1)}`, and, on a line of its own, why one draw decided
nothing. A pass gets that warning whenever the draws it dropped outnumber
the ones it decided, or its decided draws take fewer than three distinct
assignments when the draws, decided or not, took more; the JSON has it as
the fact's `reason`. Where Lean's functions are total and Python's raise, the
fact carries a note in Mathlib mode, as `div_zero` does in
[One reading of arithmetic](check.md#one-reading-of-arithmetic): a true
division by something that may be zero, and a logarithm or square root of
something that may leave its Python domain.
`def neg(x: Real & (x < 0)) -> sqrt(x) == 0` is proved with Mathlib, whose
square root of a negative number is `0`, and no draw can evaluate it in Python.

### A claim for every order

With Mathlib, Lean verifies the two steps of the harmonicity proof, the PDE
for every mixed derivative, and both induction proofs for reconstruction.

```console
$ LANKY_LEAN_MATHLIB=~/mathlib uv run lanky check --table examples/sumpy_recurrence.py
STATUS               EFFECTIVE            BY      WHERE                     OWNER              STATEMENT
-------------------  -------------------  ------  ------------------------  -----------------  ---------------------------------------------------------------------------------------------------
proved               tested               lean    sumpy_recurrence.py:154   harmonic           x : Real, y : Real
                                                                                               | away: x**2 + y**2 > 0
                                                                                               |- (1 - 2*x**2 / (x**2 + y**2)) / (x**2 + y**2) + (1 - 2*y**2 / (x**2 + y**2)) / (x**2 + y**2) == 0
                                                                                               by its proof, sumpy_recurrence.py:161-163: 2 steps
tested               tested               python  sumpy_recurrence.py:154   harmonic           the term computes what the annotations compute
tested               tested               mpmath  sumpy_recurrence.py:1039  compressed_taylor  at 20 points: reconstructed(a, b) == diff(log(sqrt(x**2 + y**2)), x, a, y, b) for a + b <= 6
decided (heuristic)  decided (heuristic)  cas     sumpy_recurrence.py:1039  compressed_taylor  x : Real, y : Real | x**2 + y**2 > 0 |- reconstructed(a, b)
                                                                                                 == diff(log(sqrt(x**2 + y**2)), x, a, y, b) for a + b <= 6
proved               proved               lean    sumpy_recurrence.py:1039  compressed_taylor  x : Real, y : Real | x**2 + y**2 > 0 |- every order:
                                                                                                 diff(G, x, a + 2, y, b) + diff(G, x, a, y, b + 2) == 0 for every a, b,
                                                                                                 with G = log(sqrt(x**2 + y**2)): harmonic differentiated a times in x and b times in y
proved               proved               lean    sumpy_recurrence.py:1039  compressed_taylor  every order: reconstructed(a, b) == diff(log(sqrt(x**2 + y**2)), x, a, y, b) for every a, b,
                                                                                                 by reconstructed(a + 2, b) == -reconstructed(a, b + 2)
proved               proved               lean    sumpy_recurrence.py:1039  compressed_taylor  every order p: reconstructed(a, b) == diff(log(sqrt(x**2 + y**2)), x, a, y, b) for a + b <= p,
                                                                                                 by reconstructed(a + 2, b) == -reconstructed(a, b + 2) inside it

7 facts: 1 decided, 4 proved, 2 tested

SEMANTICS compressed_taylor at sumpy_recurrence.py:1039: no draw could decide the statement: mixed derivatives require a derivative certificate
  a logarithm or square root of an argument that is not a positive literal: Mathlib's Real.log and Real.sqrt are total (Real.log 0 is 0, Real.log (-x) is Real.log x, and the square root of a negative number is 0) while Python's math.log and math.sqrt raise, so the sampled reading cannot answer where Lean can

WARNING compressed_taylor at sumpy_recurrence.py:1039: hypotheses never satisfied in 4000 draws
  no oracle could show them inconsistent, so the claim may be vacuous

WARNING compressed_taylor at sumpy_recurrence.py:1039: hypotheses never satisfied in 4000 draws
  no oracle could show them inconsistent, so the claim may be vacuous
```

The claim is over two tables, `D` and `R` (see the
[demonstration](computer-algebra.md)), and Lean
proves it by strong induction on `a`, with `b` free in the induction
hypothesis:

```text
theorem Lanky.compressed_taylor (D : Int → Int → ℝ) (R : Int → Int → ℝ)
    (h0 : ∀ a : Int, 0 ≤ a → ∀ b : Int, 0 ≤ b → D (a + 2) b + D a (b + 2) = 0)
    (h1 : ∀ a : Int, 0 ≤ a → ∀ b : Int, 0 ≤ b → a < 2 → R a b = D a b)
    (h2 : ∀ a : Int, 0 ≤ a → ∀ b : Int, 0 ≤ b → R (a + 2) b = (-1) * R a (b + 2)) :
    ∀ a : Int, 0 ≤ a → ∀ b : Int, 0 ≤ b → R a b = D a b := by
  intro a hd
  obtain ⟨a, rfl⟩ := Int.eq_ofNat_of_zero_le hd
  clear hd
  induction a using Nat.strong_induction_on with
  | _ a ih =>
    intro b hd_1
    by_cases hbase : a < 2
    · linear_combination (norm := ...) h1 a (by omega) b (by omega) (by omega)
    · obtain ⟨k, rfl⟩ : ∃ k : Nat, a = k + 2 := ⟨a - 2, by omega⟩
      linear_combination (norm := ...) h2 k (by omega) b (by omega)
        - h0 k (by omega) b (by omega) - ih k (by omega) (b + 2) (by omega)
```

(the `norm` is `ring`, after the casts are pushed down to the variables, with
`ring_nf` and `field_simp` to fall back on; it is spelled out as
`lanky.oracles.lean.COMBINATION_NORM`). Below the step, `a < 2`, the stored
coefficient is the derivative, by `h1`. At `a = k + 2`, the goal `R (k + 2) b
= D (k + 2) b` is the recurrence at `(k, b)`, less the PDE at `(k, b)`, less
the induction hypothesis at `(k, b + 2)`: `linear_combination` moves
everything to one side and `ring` checks that what is left is `0`. Lean does
not find that combination, and lanky does not ask it to. Python does
(`lanky.induction`): the applications of the families in the goal are atoms,
each hypothesis is instantiated where one of its applications is an atom, the
instances bring in atoms of their own, and once the goal is a combination of
the instances the multipliers solve a linear system over the rational
functions of the statement's other variables, with sympy (the `cas` extra).
Each use has to satisfy its hypothesis's guards, which the search reads as
affine inequalities, so the induction hypothesis is only ever used below the
order it is proving. The goal's own guards count too: the claim on the
triangle asks the recurrence only where `a + b + 2 <= p`, and its step at
`a = k + 2` takes it at `(k, b)` because the goal's guard there is `k + 2 + b
<= p`, which `omega` reads off the hypotheses the case introduced. Python
searches, Lean checks: a wrong certificate is one failed attempt, never a
wrong proof.

The search is lanky's default certificate hook. A plugin that knows its
multipliers, from the coefficients of a PDE say, can hand them over with
`lanky.oracles.lean.use_certificate(claim, finder)`, where `finder` takes a
`lanky.induction.Case` and returns the uses of its lemmas. A multiplier can be
an expression: for Helmholtz's PDE, `D(a + 2)(b) + D(a)(b + 2) + k**2 *
D(a)(b) == 0`, the step also takes the induction hypothesis at `(k, b)`,
times `-k**2`; and a step that is a rational-function identity, such as
`f(n + 1) == f(n) + 1 / ((n + 1) * (n + 2))` with `f(n) == n / (n + 1)`, is
closed by `field_simp` and `ring`. The strategy is Mathlib's, since
`linear_combination` is, and it takes a goal that is a universal over
naturals whose body is an equation between applications of the statement's
families.

The CAS's row is the claim through order 6, and Lean is not asked about it:
the demonstration declines it for Lean
(`lanky.oracles.lean.decline(claim, reason)`), since Lean's row is the one
for every order, and the ladder spent minutes on 28 equations at once before
the CAS oracle decided them in a second. The check takes about a minute, most
of it importing Mathlib and asking Lean whether the last two rows'
hypotheses are inconsistent and their goals' domains empty, which they are
not. Each
ladder ends after sixteen attempts that used up their heartbeats, and has a guard of
seconds besides, `LANKY_LEAN_BUDGET` (600 s) for a claim and
`LANKY_LEAN_VACUITY_BUDGET` (150 s) for each of those two questions, which
also leave out the attempts that cannot show `False`, such as the
inductions; the search for the induction's multipliers counts against the
claim's.

### Exchange finite sums

A tensor-product operator on a hexahedral element is built from three
one-dimensional ones, `F` along the first axis, `G` along the second and `H`
along the third: its entry at the row `(a, b, c)` and the column `(p, q, r)` is
`H[c, r] * G[b, q] * F[a, p]`, the Kronecker product `H (x) G (x) F`. Sum
factorization applies it in three one-axis passes rather than as the dense
`n**3 x n**3` matrix, which is what grudge does (inducer/grudge PR #418).
`examples/sum_factorization.py` states why that is right, at every size `n`:

```python
@claim
def sum_factorization(
    n: Nat,
    F: Fn[Fin[n], Fin[n], Real],
    G: Fn[Fin[n], Fin[n], Real],
    H: Fn[Fin[n], Fin[n], Real],
    u: Fn[Fin[n], Fin[n], Fin[n], Real],
    a: Fin[n],
    b: Fin[n],
    c: Fin[n],
) -> sum(
    kron(H, G, F)(a, b, c, p, q, r) * u[p, q, r] for p in Fin[n] for q in Fin[n] for r in Fin[n]
) == sum(
    H[c, r] * sum(G[b, q] * sum(F[a, p] * u[p, q, r] for p in Fin[n]) for q in Fin[n])
    for r in Fin[n]
):
```

A matrix is a family with two indices, `Fn[Fin[n], Fin[n], Real]`, which is
`Fn[Fin[n], Fn[Fin[n], Real]]`, and its entry is `F[a, p]`, as numpy writes
it; `F(a, p)` and `F(a)(p)` are the same entry, to the tester, to the check of
the reading and to Lean, which writes `F a p`. Called as a function, a claim
takes a nested list, a numpy array or a function for such a family
(`F=lambda a, p: ...`), and a value of another shape is refused with the shape
it takes. A hypothesis may define a matrix entry by entry, `all(F[i, j] == ...
for i in Fin[n] for j in Fin[n])`, and the tester then fills in its entries
rather than waiting for a random draw to meet it. `kron` is a helper in the
file that returns the entry of `H (x) G (x) F`, and the reading of the
annotation expands it. The row `(a, b, c)` is a parameter rather than a
quantifier in the goal: the statement is the same, a claim's parameters are
universal, and the tester draws a row rather than walking all `n**3` of them,
each a sum of `n**3` terms (#125). Run as a program, the file applies grudge's weak
derivative both ways at orders 1 to 7 (`python examples/sum_factorization.py`);
checked with Mathlib:

```console
$ LANKY_LEAN_MATHLIB=~/mathlib uv run lanky check --table examples/sum_factorization.py
STATUS  EFFECTIVE  BY             WHERE                     OWNER              STATEMENT
------  ---------  -------------  ------------------------  -----------------  --------------------------------------------------------------------------------------------------
proved  tested     lean           sum_factorization.py:64   exchange           n : Nat, m : Nat, f : Fn[Fin(n), Fin(m), Real]
                                                                               |- sum(sum(f[i, j] for j in Fin(m)) for i in Fin(n))
                                                                                   == sum(sum(f[i, j] for i in Fin(n)) for j in Fin(m))
tested  tested     python         sum_factorization.py:64   exchange           the term computes what the annotations compute
proved  tested     lean           sum_factorization.py:85   sum_factorization  n : Nat, F : Fn[Fin(n), Fin(n), Real], G : Fn[Fin(n), Fin(n), Real], H : Fn[Fin(n), Fin(n), Real],
                                                                                 u : Fn[Fin(n), Fin(n), Fin(n), Real], a : Fin(n), b : Fin(n), c : Fin(n)
                                                                               |- sum(H[c, r]*G[b, q]*F[a, p]*u[p, q, r] for p in Fin(n), q in Fin(n), r in Fin(n))
                                                                                   == sum(H[c, r]*sum(G[b, q]*sum(F[a, p]*u[p, q, r] for p in Fin(n)) for q in Fin(n))
                                                                                     for r in Fin(n))
tested  tested     python         sum_factorization.py:85   sum_factorization  the term computes what the annotations compute
proved  tested     lean           sum_factorization.py:109  mixed_product      n : Nat, A : Fn[Fin(n), Fin(n), Real], B : Fn[Fin(n), Fin(n), Real], C : Fn[Fin(n), Fin(n), Real],
                                                                                 D : Fn[Fin(n), Fin(n), Real], i : Fin(n), k : Fin(n), p : Fin(n), q : Fin(n)
                                                                               |- sum(A[i, j]*B[k, s]*(C[j, p]*D[s, q]) for j in Fin(n), s in Fin(n))
                                                                                   == sum(A[i, j]*C[j, p] for j in Fin(n))*sum(B[k, s]*D[s, q] for s in Fin(n))
tested  tested     python         sum_factorization.py:109  mixed_product      the term computes what the annotations compute
proved  tested     lean           sum_factorization.py:139  flattening         n : Nat, F : Fn[Fin(n), Fin(n), Real], G : Fn[Fin(n), Fin(n), Real], H : Fn[Fin(n), Fin(n), Real],
                                                                                 a : Fin(n), b : Fin(n), c : Fin(n), p : Fin(n), q : Fin(n), r : Fin(n)
                                                                               |- H[(a + n*b + n**2*c) // n**2, (p + n*q + n**2*r) // n**2]*G[(a + n*b + n**2*c) // n % n,
                                                                                     (p + n*q + n**2*r) // n % n]*F[(a + n*b + n**2*c) % n, (p + n*q + n**2*r) % n]
                                                                                   == H[c, r]*G[b, q]*F[a, p]
tested  tested     python         sum_factorization.py:139  flattening         the term computes what the annotations compute

8 facts: 4 proved, 4 tested
```

Lean proves the factorization in three steps, and lanky finds the one that
is a search. Distribute each factor into the sums inside it
(`Finset.mul_sum`, `Finset.sum_mul`, `Finset.sum_div`): the right side is
then a sum over `r`, `q` and `p`, in that order, and the left side a sum over
`p`, `q` and `r`. Exchange adjacent sums of the left side until the orders
agree (`Finset.sum_comm`, one exchange at a time), and compare the summands
under all three sums at once (`Finset.sum_congr`), which `ring` does. Which
sums to exchange is what Python finds (`lanky.sums`): it reads both sides as
`simp` leaves them and tries the orders of the left side's sums whose domains
agree with the right side's, comparing the summands with sympy (the `cas`
extra) where it is installed, and the script it writes exchanges them:

```text
  try simp only [Finset.mul_sum, Finset.sum_mul, Finset.sum_div]
  all_goals (conv_lhs => enter [2, x]; rw [Finset.sum_comm])
  all_goals (conv_lhs => rw [Finset.sum_comm])
  all_goals (conv_lhs => enter [2, x]; rw [Finset.sum_comm])
  all_goals refine Finset.sum_congr rfl fun x _ => Finset.sum_congr rfl fun x_1 _ =>
    Finset.sum_congr rfl fun x_2 _ => ?_
  all_goals first | ring1 | ...
```

Lean checks it: an order that is wrong is an attempt that fails, never a
proof. `mixed_product` is the Kronecker product's mixed product property,
`(A (x) B)(C (x) D) = AC (x) BD` entry by entry, which is the same two steps
with a product of two sums on the right. For a triangle or an `if` guard,
Lean checks that swapping the two axes preserves membership of every index
pair. Filtered sums can also merge over addition and split by a predicate
and its complement.

`flattening` proves that modepy's first axis varies fastest, so the
dense matrix is `kron(H, kron(G, F))`. Lean checks the bound
`0 <= a + n*b + n**2*c < n**3` and the three division and remainder
identities that recover the coordinates. A sum over the flat cube can also
be reindexed using this bijection (#126).

### A claim from an order on

`examples/line_taylor.py` checks the expansion pytential evaluates a layer
potential on its own surface with: sumpy's line-Taylor expansion of the 2-D
Laplace kernel, `log |alpha + tau * beta|` expanded in `tau` along the line
from a center through a target. Read as complex numbers, its coefficients are
the real parts of those of `log(alpha + tau * beta)`, and the claim for every
order is below. The file reads sumpy's own expansion, so it needs sumpy, as
`examples/sumpy_recurrence.py` does: `uv pip install sumpy` in a checkout,
`pip install sumpy` beside an install from PyPI.

```python
@claim
def line_taylor(
    alpha: Complex,
    beta: Complex,
    a: Fn[Nat, Complex],
    nonzero: alpha != 0,
    first_term: alpha * a[1] == beta,
    ode: all((n + 1) * alpha * a[n + 1] + n * beta * a[n] == 0 for n in Nat if n >= 1),
) -> all(a[n] == -((-beta / alpha) ** n) / n for n in Nat if n >= 1):
    """The line-Taylor coefficients of ``log(alpha + tau * beta)``, at every order."""
    for n in line_taylor.conclusion.domain:
        if n == 1:
            yield by(first_term)
        else:
            assert a[n] == (n - 1) / n * (-beta / alpha) * a[n - 1], by(ode[n - 1])
            yield by(line_taylor.conclusion[n - 1])
```

`first_term` and `ode` are the differential equation the logarithm solves
along the line, `(alpha + tau * beta) * f'(tau) == beta`, read on its
coefficients at `tau ** 0` and at `tau ** n`. The equation is the claim
`line_ode`: sympy differentiates the logarithm, `beta / (alpha + tau *
beta)`, and what is left is algebra, which lanky proves alone. The new
`line_kernel_series` theorem states convergence for the actual kernel. Its
terms are the real parts of the closed-form coefficients times the
corresponding powers of `tau`. Lean checks the equality of the sum and
`log|alpha + tau * beta| - log|alpha|` on the disk `|tau * beta / alpha| < 1`.
Using the real part of the normalized logarithm includes negative real
centers. The theorem `line_coefficient_recurrence` uses the same coefficient
function and proves both `first_term` and `ode`. The CAS row checks sumpy's
coefficients through the requested order.

The body is the proof, as a reader says it: "For each n, in order. At n = 1,
by the first term. Otherwise the ODE at n − 1 gives a[n] from a[n − 1], and
it holds by line_taylor at n − 1." The claim's own name is spelled out, and
its parts are addressed through it: `line_taylor.conclusion.domain` is the
points the conclusion's `for` ranges over, in increasing order, and
`line_taylor.conclusion[n - 1]` is the conclusion at the point before, which
the loop has filled in: the induction. `assert ..., by(ode[n - 1])` is a step
with its reason, the ODE at the point `n - 1`, and the step is known for the
rest of its case; `yield by(...)` closes the case. Brackets give a point of a
domain, and parentheses give another claim its inputs, as `gauss(n - 1)`
does in [A fact over a family](known.md#a-fact-over-a-family). Each step becomes a line of Lean, which checks it; `python` never
runs a proof. A step left open is written `by(...)`, and the claim then reads
assumed, with the line named.

The file prints sumpy's coefficients beside the closed form:

```console
$ uv run python examples/line_taylor.py
k  closed form                sympy: sumpy's / k! - closed form  sumpy's / k! at a point
-  -------------------------  ---------------------------------  -----------------------
0  log|alpha|                 0                                  0.458145
1  re(-(-beta/alpha)**1 / 1)  0                                  -0.05
2  re(-(-beta/alpha)**2 / 2)  0                                  0.21
3  re(-(-beta/alpha)**3 / 3)  0                                  0.0210833
4  re(-(-beta/alpha)**4 / 4)  0                                  -0.0430437
5  re(-(-beta/alpha)**5 / 5)  0                                  -0.00881975
6  re(-(-beta/alpha)**6 / 6)  0                                  0.0114608

With alpha = a0 + a1*1j the center less the source and beta = b0 + b1*1j the target
less the center, sumpy's line-Taylor coefficients of log|x| are the real parts of
the series of log(alpha + tau*beta) through order 6; the point is
alpha = 3/2 - 1/2*1j, beta = 1/4 + 1j.

`lanky check examples/line_taylor.py` puts it in the ledger: decided through the
order by the CAS oracle, and the closed form proved for every order by Lean where
Mathlib is installed, as is the differential equation the kernel solves.
```

and with Mathlib:

```console
$ LANKY_LEAN_MATHLIB=~/mathlib uv run lanky check --table examples/line_taylor.py
STATUS                                    EFFECTIVE            BY      WHERE               OWNER                        STATEMENT
----------------------------------------  -------------------  ------  ------------------  ---------------------------  --------------------------------------------------------------------------------------------------
proved                                    tested               lean    line_taylor.py:122  line_ode                     alpha : Complex, beta : Complex, tau : Real
                                                                                                                        | off: alpha + tau*beta != 0
                                                                                                                        |- (alpha + tau*beta)*(beta / (alpha + beta*tau)) == beta
tested                                    tested               python  line_taylor.py:122  line_ode                     the term computes what the annotations compute
proved                                    tested               lean    line_taylor.py:138  line_taylor                  alpha : Complex, beta : Complex, a : Fn[Nat, Complex]
                                                                                                                        | nonzero: alpha != 0
                                                                                                                        | first_term: alpha*a[1] == beta
                                                                                                                        | ode: forall n in Nat where n >= 1. (n + 1)*alpha*a[n + 1] + n*beta*a[n] == 0
                                                                                                                        |- forall n in Nat where n >= 1. a[n] == -(-beta / alpha)**n / n
                                                                                                                        by its proof, line_taylor.py:152-157: induction on n, 2 cases, 3 steps
tested                                    tested               python  line_taylor.py:138  line_taylor                  the term computes what the annotations compute
decided (heuristic)                       decided (heuristic)  cas     line_taylor.py:306  qbx_expansion                a0, a1, b0, b1 : Real | a0**2 + a1**2 > 0 |- with alpha = a0 + a1*1j
                                                                                                                          and beta = b0 + b1*1j, sumpy's coefficient(0) == log(abs(alpha))
                                                                                                                          and coefficient(k) / k! == re(-(-beta / alpha)**k / k) for 1 <= k <= 6
proved under faithful:line_kernel_series  assumed              lean    line_taylor.py:323  line_kernel_series           alpha : Complex, beta : Complex, tau : Real
                                                                                                                        | nonzero: alpha != 0
                                                                                                                        | disk: abs(-beta / alpha*tau) < 1
                                                                                                                        |- has_sum(sum(real(-(-beta / alpha)**(n + 1) / (n + 1)*tau**(n + 1)) for n in Nat),
                                                                                                                              log(abs(alpha + tau*beta)) - log(abs(alpha)))
assumed                                   assumed              -       line_taylor.py:323  line_kernel_series           the term computes what the annotations compute
proved                                    tested               lean    line_taylor.py:367  line_coefficient_recurrence  alpha : Complex, beta : Complex
                                                                                                                        | nonzero: alpha != 0
                                                                                                                        |- alpha*(-(-beta / alpha)**1 / 1) == beta
                                                                                                                            and (forall n in Nat where n >= 1.
                                                                                                                              (n + 1)*alpha*(-(-beta / alpha)**(n + 1) / (n + 1)) + n*beta*(-(-beta / alpha)**n / n) == 0)
tested                                    tested               python  line_taylor.py:367  line_coefficient_recurrence  the term computes what the annotations compute

9 facts: 1 assumed, 1 decided, 4 proved, 3 tested

DECLINED line_kernel_series at line_taylor.py:323: the term computes what the annotations compute
  python: the goal had no draw comparing a value at a point, even read as Lean reads it (as Python it raises ZeroDivisionError: complex division by zero, and its term raises Undecided: a finite sample cannot determine convergence of a series)

SEMANTICS line_kernel_series at line_taylor.py:323: no draw could decide the statement: a finite sample cannot determine convergence of a series
  true division by a divisor that is not a nonzero literal: division in a Mathlib field is total (x / 0 is 0) while Python raises ZeroDivisionError, so the sampled reading cannot answer where Lean can
  a logarithm or square root of an argument that is not a positive literal: Mathlib's Real.log and Real.sqrt are total (Real.log 0 is 0, Real.log (-x) is Real.log x, and the square root of a negative number is 0) while Python's math.log and math.sqrt raise, so the sampled reading cannot answer where Lean can

WARNING line_taylor at line_taylor.py:138: hypotheses never satisfied in 4000 draws
  no oracle could show them inconsistent, so the claim may be vacuous
```

The row's last line says the body proved it too: `by its proof`, with where
the proof is and what it is. lanky's own search proves the claim as well,
and the paragraph below is how; a broken body would still fail the check.

The claim starts at order 1, and the induction takes that into account. Its
guard, `n >= 1`, leaves order 0 without an equation, and the induction
hypothesis holds only from order 1, so the step is tried two orders at a time
as well as one: order 0 is a base case the guard rules out, which `omega`
closes from the guard, order 1 is `first_term` times `1 / alpha`, and the step at
`k + 2` is the recurrence at `k + 1` and the induction hypothesis at `k + 1`,
with multipliers that divide by `(k + 2) * alpha`. The step shows first that
`k + 1` and `k + 2` are not zero in `ℂ`, which `field_simp` cannot see for
itself, and the combination splits the power `(-beta / alpha) ** (k + 2)`
before it clears the denominators. Python finds the multipliers, as it does
for every order of the sumpy recurrence, and Lean checks them. The CAS row is
sumpy's own expansion through order 6, compared with the closed form, which
ties the claim to the code pytential runs. Without Mathlib the claim for
every order reads `assumed`. The property tester draws a value at each index it
visits. None of its sampled families met the coefficient recurrence in this run.
`line_ode` reads `decided`, by exact algebra.

### The proof lanky found

What the search found can be read back in Python. After the ledger,
`--proofs` prints the proof of each proved claim as a body, in the
claim's own names, ready to paste under its docstring. For `line_taylor`,
whose body is a chain, it is the proof lanky's search found on its own, in
the shorter form a proof takes when every step is routine algebra:

```console
$ LANKY_LEAN_MATHLIB=~/mathlib uv run lanky check --table examples/line_taylor.py --proofs line_taylor
...
PROOF line_taylor at line_taylor.py:138, by induction on n, two at a time:

    for n in line_taylor.conclusion.domain:
        if n == 1:
            yield by(first_term)
        else:
            yield by(ode[n - 1], line_taylor.conclusion[n - 1])
```

Read aloud: for each `n`; if `n` is 1, by `first_term`; otherwise by `ode` at
`n - 1` and the conclusion at `n - 1`. The conclusion at a smaller order is
the induction, and a fact is written at a point only where the point says
something: `first_term` has none, and `ode` fits the claim at `n - 1` and at
`n`, so its point is written. The multipliers are not: lanky finds them.
`--proofs` prints a loop only where its order fits the induction lanky
found, the conclusion at an earlier point coming earlier in the loop; where
an induction on the second variable of `for a in Nat for n in Nat` cites the
conclusion at `(a + 1, n - 1)`, no loop over `(a, n)` fits, and it names the
strategy in words, with the order of the conclusion's `for` that a loop would
fit.

`--steps` prints the outline of a proof in lanky's notation: of the proof as
written, where the claim has one, a row per step at its Python line, with
the case it is in and the facts it follows from at the points lanky found;
and otherwise of the proof the search found, each case a chain of equations
from the claim's left side to its right, with the fact, the point and the
multiplier of every link. Each case is named as the body reads, in its
order: after `if a + b == 0:`, the next case of `every_box` is `if a < 2:`,
and the last `otherwise:`; a split under one that held says its condition
the other way round, `if a < 2 and b >= 2:`.

```console
$ LANKY_LEAN_MATHLIB=~/mathlib uv run lanky check --table examples/line_taylor.py --steps line_taylor
...
STEPS line_taylor at line_taylor.py:138, as its proof says them:
  the claim, induction on n, 2 cases, 3 steps
  line_taylor.py:154  if n == 1:  a[1] == -(-beta / alpha)**1 / 1               by first_term
  line_taylor.py:156  otherwise:  a[n] == (n - 1) / n*(-beta / alpha)*a[n - 1]  by ode, at (n - 1)
  line_taylor.py:157              a[n] == -(-beta / alpha)**n / n               by the claim at (n - 1)
```

lanky builds both from the proof, and reads nothing back from Lean. An
exchange of sums, `exchange` in `examples/sum_factorization.py`, is printed as
a chain from its left side, through the left side with its sums in the order
found, to its right side. A proof by any other rung of the ladder names the
rung, as in `by integer arithmetic` or `by induction on n, taking the last
term off the sum`.
