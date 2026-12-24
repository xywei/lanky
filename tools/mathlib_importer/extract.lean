/-
Write every Mathlib theorem that mentions one of a few functions as one line of JSON.

Run inside the pinned Mathlib project:
`IMPORTER_OUT=theorems.jsonl lake env lean extract.lean`.
Nothing here is trusted. Lean checks the generated statement again, from its own text.
-/
import Mathlib

open Lean Meta

namespace Importer

/-- The functions whose theorems are looked at. -/
def subjects : List Name :=
  [``Real.log, ``Real.exp, ``Real.sqrt, ``Real.sin, ``Real.cos, ``Real.pi]

/-- The files whose own subject is one of these functions, fixed before the first count. -/
def home : List Name :=
  [`Mathlib.Analysis.Complex.Exponential, `Mathlib.Analysis.Complex.ExponentialBounds,
   `Mathlib.Analysis.Complex.Trigonometric, `Mathlib.Analysis.Real.Pi,
   `Mathlib.Analysis.SpecialFunctions.Exp, `Mathlib.Analysis.SpecialFunctions.ExpDeriv,
   `Mathlib.Analysis.SpecialFunctions.Exponential, `Mathlib.Analysis.SpecialFunctions.CompareExp,
   `Mathlib.Analysis.SpecialFunctions.Sqrt, `Mathlib.Analysis.SpecialFunctions.Log,
   `Mathlib.Analysis.SpecialFunctions.Trigonometric, `Mathlib.Data.Real.Sqrt]

/-- Words that only abbreviate a sentence Lanky can already say, so they are spelled out. -/
def spelledOut : List Name :=
  [``Monotone, ``Antitone, ``StrictMono, ``StrictAnti, ``MonotoneOn, ``AntitoneOn,
   ``StrictMonoOn, ``StrictAntiOn, ``Function.Injective, ``Function.Surjective, ``Set.InjOn,
   ``Set.MapsTo, ``Function.Periodic, ``Function.Antiperiodic, ``Function.Even, ``Function.Odd]

def headName (e : Expr) : String :=
  match e.getAppFn with
  | .const n _ => toString n
  | .fvar _ => "variable"
  | .sort _ => "Type"
  | .forallE .. => "function"
  | _ => "other"

/-- The type of a term by its head, and of a function by its two ends. -/
partial def typeText (t : Expr) : MetaM String := do
  let t ← instantiateMVars t
  match t with
  | .forallE _ d b _ =>
    if b.hasLooseBVars then return "function"
    return s!"{← typeText d}->{← typeText b}"
  | _ => return headName t

partial def encode (e : Expr) : MetaM Json := do
  let e := e.consumeMData.headBeta
  let ty ← try typeText (← inferType e) catch _ => pure "unknown"
  match e with
  | .fvar id => return .mkObj [("v", toString (← id.getUserName)), ("t", ty)]
  | .lit (.natVal n) => return .mkObj [("n", n)]
  | .lam n d b _ =>
    withLocalDeclD n d fun x => do
      return .mkObj [("lam", toString n), ("d", ← typeText d), ("b", ← encode (b.instantiate1 x))]
  | .forallE n d b _ =>
    if (← isProp d) && !b.hasLooseBVars then
      return .mkObj [("if", ← encode d), ("then", ← encode b)]
    withLocalDeclD n d fun x => do
      return .mkObj [("all", toString n), ("d", ← typeText d), ("p", (← isProp d)),
        ("dt", ← encode d), ("b", ← encode (b.instantiate1 x))]
  | .sort _ => return .mkObj [("c", "Type"), ("a", .arr #[]), ("t", ty)]
  | _ =>
    let fn := e.getAppFn
    let args := e.getAppArgs
    if fn.isConstOf ``OfNat.ofNat && args.size ≥ 2 then
      if let .lit (.natVal n) := args[1]!.consumeMData then
        return .mkObj [("n", n), ("t", ty)]
    let mut shown : Array Json := #[]
    let mut fty ← inferType fn
    for a in args do
      fty ← whnf fty
      match fty with
      | .forallE _ _ b bi =>
        if bi.isExplicit then shown := shown.push (← encode a)
        fty := b.instantiate1 a
      | _ => shown := shown.push (← encode a)
    match fn with
    | .const n _ => return .mkObj [("c", toString n), ("a", .arr shown), ("t", ty)]
    | .fvar id =>
      return .mkObj [("f", toString (← id.getUserName)), ("a", .arr shown), ("t", ty)]
    | _ => return .mkObj [("c", "other"), ("a", .arr shown), ("t", ty)]

/-- Open every `∀` of a statement, and of the words in `spelledOut`, down to its conclusion. -/
partial def opened (e : Expr) (acc : Array Json) (k : Array Json → Expr → MetaM Json) :
    MetaM Json := do
  let e := e.consumeMData.headBeta
  match e with
  | .forallE n d b bi =>
    withLocalDecl n bi d fun x => do
      let prop ← isProp d
      let spoken ← if prop then encode d else pure Json.null
      let entry := Json.mkObj [("name", toString n), ("type", ← typeText d), ("prop", prop),
        ("instance", bi.isInstImplicit),
        ("says", spoken)]
      opened (b.instantiate1 x) (acc.push entry) k
  | _ =>
    if let .const c _ := e.getAppFn then
      if spelledOut.contains c then
        if let some e' ← delta? e then
          if e' != e then return ← opened e' acc k
      if c == ``Eq then
        let t ← whnfR e.getAppArgs[0]!
        if let .forallE n d b _ := t then
          if !b.hasLooseBVars && (d.isConstOf ``Real || d.isConstOf ``Nat) then
            let n := if n.isInternal || n.hasMacroScopes || n == `a then `x else n
            return ← withLocalDeclD n d fun x => do
              let l := (e.getAppArgs[1]!.app x).headBeta
              let r := (e.getAppArgs[2]!.app x).headBeta
              let entry := Json.mkObj [("name", toString n), ("type", ← typeText d),
                ("prop", false), ("instance", false), ("at", true), ("says", .null)]
              opened (← mkEq l r) (acc.push entry) k
    k acc e

def skipped (env : Environment) (n : Name) : CoreM Bool := do
  if n.isInternal || n.isInternalDetail || isPrivateName n then return true
  if Linter.isDeprecated env n then return true
  if (← findDeclarationRanges? n).isNone then return true
  Batteries.Tactic.Lint.isAutoDecl n

def run : MetaM Unit := do
  let out := (← IO.getEnv "IMPORTER_OUT").getD "theorems.jsonl"
  let h ← IO.FS.Handle.mk out .write
  let env ← getEnv
  let mut count := 0
  for (n, info) in env.constants.map₁.toList do
    let .thmInfo _ := info | continue
    let some i := env.getModuleIdxFor? n | continue
    let modName := env.header.moduleNames[i.toNat]!
    unless (`Mathlib).isPrefixOf modName do continue
    let used := info.type.getUsedConstants
    let about := subjects.filter used.contains
    if about.isEmpty then continue
    if ← skipped env n then continue
    let line ← try
        opened info.type #[] fun binders goal => do
          return .mkObj [("theorem", toString n), ("module", toString modName),
            ("home", home.any (·.isPrefixOf modName)),
            ("about", toJson (about.map toString)),
            ("doc", toJson (← findDocString? env n)),
            ("text", toString (← ppExpr info.type)),
            ("binders", .arr binders), ("goal", ← encode goal)]
      catch err => pure <| .mkObj [("theorem", toString n), ("module", toString modName),
        ("home", home.any (·.isPrefixOf modName)), ("error", ← err.toMessageData.toString)]
    h.putStrLn line.compress
    count := count + 1
  IO.println s!"{count} theorems"

end Importer

set_option maxHeartbeats 0 in
run_meta Importer.run
