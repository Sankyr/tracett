/-
  TraceTT v11 Zero-Axiom Proof-Producing Oracle Bridge (`TraceTT.OracleBridge`).
  Phase 7.4 upgrade: Replaces `TraceTT.smtAxiom` emission in `execAcceptOracle` /
  `execAcceptOracleLemma` with Lean 4's native proof-producing decision procedures:
    1. `omega` (Presburger linear `Nat`/`Int` arithmetic — Example 6.3, `StateSpace.Inv`)
    2. `grind` (congruence + linear/nonlinear ring arithmetic — `miniF2F.Algebra` & boolean combinations)
    3. `bv_decide` (CaDiCaL LRAT-checked bitvector proofs — fixed-width `BitVec` goals)
  Falls back to `TraceTT.smtAxiom` (incrementing `trackedAxioms`) ONLY if all native
  proof-producing tactics fail, ensuring `trackedAxioms == 0` for every natively certified `QED`.
-/

import Lean
import Lean.Elab.Tactic.BVDecide
import TraceTT.Prelude
import TraceTT.Codec
import TraceTT.Elaborate
import TraceTT.Tactics

open Lean Meta

namespace TraceTT.Server

/-- Single isolated fallback seam for oracle-discharged proposition proofs when native
    proof-producing tactics (`omega` / `grind` / `bv_decide`) cannot discharge a goal. -/
def mkOracleProofTerm (propE : Expr) : Expr :=
  mkApp (Expr.const ``TraceTT.smtAxiom []) propE

/-- Check if an expression transitively contains `sorryAx` or `TraceTT.smtAxiom`. -/
def exprUsesUntrustedAxiom (e : Expr) : MetaM Bool := do
  let e ← instantiateMVars e
  if e.hasSorry then return true
  let used := e.getUsedConstants
  if used.contains ``TraceTT.smtAxiom || used.contains ``sorryAx then
    return true
  return false

/-- Build a `Simp.Context` normalizing TraceTT Prelude wrappers and session `L*` definitions
    into standard Lean `Nat`/`Int`/`Bool`/`BitVec` terms before running `omega`/`grind`/`bv_decide`. -/
def mkOracleSimpContext (sess : SessionState) : MetaM Simp.Context := do
  let mut simpThms : SimpTheorems := {}
  let eqThms : Array Name := #[
    ``TraceTT.natAdd_eq_add,
    ``TraceTT.natSub_eq_sub,
    ``TraceTT.natMul_eq_mul,
    ``TraceTT.natDiv_eq_div,
    ``TraceTT.natMod_eq_mod,
    ``TraceTT.natLe_eq,
    ``TraceTT.natLt_eq,
    ``TraceTT.natZero_eq,
    ``TraceTT.intAdd_eq,
    ``TraceTT.intSub_eq,
    ``TraceTT.intMul_eq,
    ``TraceTT.intLe_eq,
    ``TraceTT.intLt_eq,
    ``TraceTT.intOfNat_eq,
    ``TraceTT.intNegSucc_eq,
    ``TraceTT.intDiv_eq_ediv,
    ``TraceTT.intMod_eq_emod,
    ``TraceTT.boolNot_eq,
    ``TraceTT.boolAnd_eq,
    ``TraceTT.boolOr_eq,
    ``TraceTT.boolXor_eq,
    ``TraceTT.boolEqb_eq,
    ``TraceTT.natEqb_eq,
    ``TraceTT.natLtb_eq,
    ``TraceTT.natLeb_eq,
    ``TraceTT.boolIte_eq,
    ``TraceTT.natDivAddMod
  ]
  for thm in eqThms do
    try
      simpThms ← simpThms.addConst thm
    catch _ => pure ()
  let unfoldDecls : Array Name := #[
    ``TraceTT.StepRel,
    ``TraceTT.Reach,
    ``TraceTT.Inv,
    ``TraceTT.Eqv,
    ``TraceTT.iffProp,
    ``TraceTT.ipos,
    ``TraceTT.ineg,
    ``TraceTT.bvDiv,
    ``TraceTT.bvMod
  ]
  for d in unfoldDecls do
    try
      simpThms ← simpThms.addDeclToUnfold d
    catch _ => pure ()
  for lid in sess.lemmaOrder do
    if let some lem := sess.lemmas.get? lid then
      if lem.val?.isSome then
        try
          simpThms ← simpThms.addDeclToUnfold lem.constName
        catch _ => pure ()
  Simp.mkContext (config := { zetaDelta := true, failIfUnchanged := false }) (simpTheorems := #[simpThms])

/-- Try to close `mvarId` using `omega` after introducing all binders and gathering local facts. -/
def tryOmegaGoal (mvarId : MVarId) : MetaM Bool := do
  let saved ← saveState
  try
    let (_, g) ← mvarId.intros
    g.withContext do
      let lctx ← getLCtx
      let mut facts : List Expr := []
      for decl in lctx do
        if !decl.isImplementationDetail then
          facts := (Expr.fvar decl.fvarId) :: facts
      Lean.Elab.Tactic.Omega.omega facts.reverse g
    if ← mvarId.isAssigned then
      let pf ← instantiateMVars (Expr.mvar mvarId)
      if !(← exprUsesUntrustedAxiom pf) then
        return true
    restoreState saved
    return false
  catch _ =>
    restoreState saved
    return false

/-- Try to close `mvarId` using `grind` (with optional nonlinear helper hypotheses for `Int` squares / AM-GM). -/
def tryGrindGoal (mvarId : MVarId) : MetaM Bool := do
  let saved ← saveState
  try
    let (_, g) ← mvarId.intros
    let params ← Lean.Meta.Grind.mkDefaultParams {}
    let res ← Lean.Meta.Grind.main g params
    if res.failure?.isNone && (← mvarId.isAssigned) then
      let pf ← instantiateMVars (Expr.mvar mvarId)
      if !(← exprUsesUntrustedAxiom pf) then
        return true
    restoreState saved
    return false
  catch _ =>
    restoreState saved
    return false

/-- Fallback algebraic specialization for nonlinear `Int` positivity / AM-GM inequalities
    (`0 ≤ a * a`, `2 * (x * y) ≤ x * x + y * y`) using pure zero-axiom `TraceTT.Prelude` lemmas. -/
def tryIntQuadLemmas (mvarId : MVarId) : MetaM Bool := do
  let saved ← saveState
  try
    let (_, g) ← mvarId.intros
    let intFVs ← g.withContext do
      let lctx ← getLCtx
      let mut acc : Array Expr := #[]
      for decl in lctx do
        if !decl.isImplementationDetail then
          let ty ← inferType (Expr.fvar decl.fvarId)
          if ty.isConstOf ``Int then
            acc := acc.push (Expr.fvar decl.fvarId)
      return acc
    if intFVs.isEmpty then
      restoreState saved
      return false
    -- Assert `0 ≤ x * x` for each Int var and `2*(x*y) ≤ x*x + y*y` for pairs (up to 4 vars)
    let mut curG := g
    let capped := intFVs.extract 0 4
    for x in capped do
      let sqPf := mkApp (Expr.const ``TraceTT.intMulSelfNonneg []) x
      let sqTy ← curG.withContext (inferType sqPf)
      let (_, nextG) ← curG.note `h_sq sqPf sqTy
      curG := nextG
    for i in [0:capped.size] do
      for j in [i + 1 : capped.size] do
        let amPf := mkApp2 (Expr.const ``TraceTT.intAmGm2xy []) capped[i]! capped[j]!
        let amTy ← curG.withContext (inferType amPf)
        let (_, nextG) ← curG.note `h_amgm amPf amTy
        curG := nextG
    let params ← Lean.Meta.Grind.mkDefaultParams {}
    let res ← Lean.Meta.Grind.main curG params
    if res.failure?.isNone && (← mvarId.isAssigned) then
      let pf ← instantiateMVars (Expr.mvar mvarId)
      if !(← exprUsesUntrustedAxiom pf) then
        return true
    restoreState saved
    return false
  catch _ =>
    restoreState saved
    return false

/-- Try to close `mvarId` using Lean 4's LRAT-checked `bv_decide` (CaDiCaL + verified LRAT checker). -/
def tryBvDecideGoal (mvarId : MVarId) : MetaM Bool := do
  let env ← getEnv
  if (env.getModuleIdx? `Std.Tactic.BVDecide).isNone then
    return false
  let saved ← saveState
  try
    let (_, g) ← mvarId.intros
    let solverPath : System.FilePath ← do
      if let some sysroot ← IO.getEnv "LEAN_SYSROOT" then
        let cand : System.FilePath := System.FilePath.mk sysroot / "bin" / "cadical"
        if ← cand.pathExists then pure cand else pure "cadical"
      else
        pure "cadical"
    let ok ← IO.FS.withTempFile fun _ lratFile => do
      let exprDef ← Lean.mkAuxDeclName `_tracett_bv_expr
      let certDef ← Lean.mkAuxDeclName `_tracett_bv_cert
      let reflectionDef ← Lean.mkAuxDeclName `_tracett_bv_refl
      let ctx : Lean.Meta.Tactic.BVDecide.TacticContext := {
        exprDef, certDef, reflectionDef,
        solver := solverPath,
        lratPath := lratFile,
        config := {}
      }
      let params ← Lean.Meta.Grind.mkDefaultParams {}
      match ← Lean.Meta.Grind.GrindM.run (params := params) <|
          Lean.Meta.Tactic.BVDecide.bvDecide' (.mvarIdTarget g) ctx with
      | .ok _ => return true
      | .error _ => return false
    if ok && (← mvarId.isAssigned) then
      let pf ← instantiateMVars (Expr.mvar mvarId)
      if !(← exprUsesUntrustedAxiom pf) then
        return true
    restoreState saved
    return false
  catch _ =>
    restoreState saved
    return false

/-- Delta-unfold all session `defnDecl` lemmas (`L0..Lk`) and TraceTT prelude macros
    in the goal target and every local hypothesis, beta-reducing the result. -/
def unfoldSessionDefsInGoal (sess : SessionState) (mvarId : MVarId) : MetaM MVarId := do
  let mut unfoldSet : Std.HashSet Name := {}
  for d in #[``TraceTT.StepRel, ``TraceTT.Reach, ``TraceTT.Inv, ``TraceTT.Eqv, ``TraceTT.iffProp, ``TraceTT.ipos, ``TraceTT.ineg] do
    unfoldSet := unfoldSet.insert d
  for lid in sess.lemmaOrder do
    if let some lem := sess.lemmas.get? lid then
      if lem.val?.isSome then
        unfoldSet := unfoldSet.insert lem.constName
  let isTarget (n : Name) : Bool := unfoldSet.contains n
  let mut curG := mvarId
  -- 1. Unfold in target
  let ty ← curG.withContext (curG.getType)
  let ty' ← curG.withContext do
    let d ← deltaExpand ty isTarget
    betaNorm d
  if ty' != ty then
    curG ← curG.change ty'
  -- 2. Unfold in every local hypothesis
  let fvs ← curG.withContext do
    let lctx ← getLCtx
    let mut out : Array FVarId := #[]
    for decl in lctx do
      if !decl.isImplementationDetail then
        out := out.push decl.fvarId
    return out
  for fv in fvs do
    let hTy ← curG.withContext (inferType (Expr.fvar fv))
    let hTy' ← curG.withContext do
      let d ← deltaExpand hTy isTarget
      betaNorm d
    if hTy' != hTy then
      curG ← curG.changeLocalDecl fv hTy'
  return curG

/-- Attempt to prove `mvarId` with ZERO `TraceTT.smtAxiom` using Lean 4's native proof-producing
    solvers (`deltaExpand` + `simp` normalization + `omega` -> `grind` -> `Int` quadratic + `grind` -> `bv_decide`). -/
def tryProveZeroAxiom (sess : SessionState) (mvarId : MVarId) : MetaM Bool := do
  let saved ← saveState
  try
    let simpCtx ← mkOracleSimpContext sess
    let (_, gIntro) ← mvarId.intros
    let gUnf ← unfoldSessionDefsInGoal sess gIntro
    let fvs ← gUnf.withContext do
      let lctx ← getLCtx
      let mut out : Array FVarId := #[]
      for decl in lctx do
        if !decl.isImplementationDetail then
          out := out.push decl.fvarId
      return out
    let (res?, _) ← simpGoal gUnf simpCtx (fvarIdsToSimp := fvs) (simplifyTarget := true)
    match res? with
    | none =>
      if ← mvarId.isAssigned then
        let pf ← instantiateMVars (Expr.mvar mvarId)
        if !(← exprUsesUntrustedAxiom pf) then
          return true
      restoreState saved
      return false
    | some (_, g2) =>
      if ← tryOmegaGoal g2 then return true
      if ← tryGrindGoal g2 then return true
      if ← tryIntQuadLemmas g2 then return true
      if ← tryBvDecideGoal g2 then return true
      restoreState saved
      return false
  catch _ =>
    restoreState saved
    return false

-- ============================================================================
-- 9. Hybrid Oracle RPC Helpers (`QUERY_GOAL`, `ACCEPT_ORACLE`, `ACCEPT_ORACLE_LEMMA`, `EXPORT_PROOF`)
-- ============================================================================

/-- Export active hole's lemmas, context types, and goal type in canonical v11 text
    so Rust's fuzzed `smt.rs` / `fuzz.rs` can solve Track-A-encodable Prop obligations directly. -/
def execQueryGoal (sess : SessionState) : MetaM String := do
  let some curId := sess.focus | return "ERR no_focus"
  let cur := sess.holes.get! curId
  cur.mvarId.withContext do
    let gTy ← cur.mvarId.getType
    let isPropGoal ← isProp gTy
    let pcBase : PrintCtx := { lemmaRev := sess.lemmaRev, ctxFVars := cur.ctxFVars, expandStepRel := true }
    let mut lemParts : Array String := #[]
    for lid in sess.lemmaOrder do
      if let some lem := sess.lemmas.get? lid then
        let pcClosed : PrintCtx := { lemmaRev := sess.lemmaRev, ctxFVars := #[], expandStepRel := true }
        let tyS ← printExprV11 pcClosed lem.ty
        let valS ← match lem.val? with
          | some v => printExprV11 pcClosed v
          | none => pure "_"
        lemParts := lemParts.push s!"{lid}|{tyS}|{valS}"
    let mut ctxParts : Array String := #[]
    for ty in cur.ctxTypes do
      ctxParts := ctxParts.push (← printExprV11 pcBase ty)
    let goalS ← printExprV11 pcBase gTy
    let propFlag := if isPropGoal then "1" else "0"
    let mut fields : Array String := #["GOALDATA", s!"{curId}", propFlag, s!"{lemParts.size}"]
    fields := fields ++ lemParts
    fields := fields.push s!"{ctxParts.size}"
    fields := fields ++ ctxParts
    fields := fields.push goalS
    return String.intercalate "\t" fields.toList

def execAcceptOracle (sess : SessionState) (holeId : Nat) : MetaM (SessionState × String) := do
  let some curId := sess.focus | return (sess, "FAIL E_TERM")
  if holeId != curId then return (sess, "FAIL E_TERM")
  let cur := sess.holes.get! curId
  let res ← cur.mvarId.withContext do
    let gTy ← cur.mvarId.getType
    if !(← isProp gTy) then return (false, false)
    -- Phase 7.4: Try proof-producing zero-axiom Lean tactics first!
    if ← tryProveZeroAxiom sess cur.mvarId then
      return (true, true)
    -- Fallback to tracked `TraceTT.smtAxiom` ONLY if native certification failed
    let pf := mkOracleProofTerm gTy
    cur.mvarId.assign pf
    return (true, false)
  let (ok, zeroAxiom) := res
  if !ok then return (sess, "FAIL E_TYPE")
  let sess1 :=
    if zeroAxiom then sess
    else { sess with trackedAxioms := sess.trackedAxioms + 1 }
  closeHoleAndAdvance sess1 curId

def execAcceptOracleLemma (sess : SessionState) (lid : Nat) (propStr : String) : MetaM (SessionState × String) := do
  if sess.lemmas.contains lid then return (sess, "FAIL E_TERM")
  let toks := lexV11 propStr
  let .ok (propSt, p1) := parseSTermAt toks 0 | return (sess, "FAIL E_TERM")
  if p1 != toks.size then return (sess, "FAIL E_TERM")
  let ec : ElabCtx := { sid := sess.sid, lemmas := sess.lemmas, ctxFVars := #[] }
  let .ok propE ← elabSTerm ec propSt | return (sess, "FAIL E_TYPE")
  if !(← isProp propE) then return (sess, "FAIL E_TYPE")
  let cname := lemmaName sess.sid lid
  -- Phase 7.4: Attempt zero-axiom native proof for oracle lemma before falling back to `smtAxiom`
  let mvar ← mkFreshExprMVar (some propE)
  let zeroAxiom ← tryProveZeroAxiom sess mvar.mvarId!
  let pfVal ←
    if zeroAxiom then instantiateMVars mvar
    else pure (mkOracleProofTerm propE)
  let decl := Declaration.thmDecl {
    name := cname
    levelParams := []
    type := propE
    value := pfVal
  }
  try
    addDecl decl
  catch _ =>
    return (sess, "FAIL E_TYPE")
  let lem : LemmaEntry := { constName := cname, ty := propE, val? := none, decl := decl }
  let sess' := {
    sess with
    lemmas := sess.lemmas.insert lid lem
    lemmaOrder := sess.lemmaOrder.push lid
    lemmaRev := sess.lemmaRev.insert cname lid
    trackedAxioms := if zeroAxiom then sess.trackedAxioms else sess.trackedAxioms + 1
  }
  return (sess', "OK")

/-- Collect axioms transitively referenced by an expression (for `EXPORT_PROOF` verification). -/
def collectExprAxioms (e : Expr) : MetaM (Array Name) := do
  let e ← instantiateMVars e
  let env ← getEnv
  let mut visited : Std.HashSet Name := {}
  let mut axioms : Array Name := #[]
  let mut stack : Array Name := e.getUsedConstants
  while !stack.isEmpty do
    let c := stack.back!
    stack := stack.pop
    if visited.contains c then continue
    visited := visited.insert c
    match env.find? c with
    | some (.axiomInfo _) => axioms := axioms.push c
    | some info =>
      if let some val := info.value? then
        for u in val.getUsedConstants do
          if !visited.contains u then
            stack := stack.push u
    | none => pure ()
  return axioms

/-- Bounded node counter to avoid pretty-printing huge `omega`/`grind` proof terms. -/
partial def exprSizeBounded (e : Expr) (limit : Nat) : Nat :=
  let rec go (e : Expr) (acc : Nat) : Nat :=
    if acc >= limit then acc
    else
      let acc := acc + 1
      match e with
      | .app f a => go a (go f acc)
      | .lam _ d b _ => go b (go d acc)
      | .forallE _ d b _ => go b (go d acc)
      | .letE _ t v b _ => go b (go v (go t acc))
      | .mdata _ b => go b acc
      | .proj _ _ b => go b acc
      | _ => acc
  go e 0

/-- Export the solved session's Lean 4 theorem statement, kernel-checked proof term (when compact),
    and exact transitive axiom list (`collectExprAxioms` over the actual kernel proof term).
    Returns `PROOF\t<axioms_csv>\t<escaped_lean_module>` (newlines encoded as `\n`). -/
def execExportProof (sess : SessionState) : MetaM String := do
  if !sess.qedDone then return "ERR not_qed"
  let some rootMv := sess.rootMVar | return "ERR no_root"
  let some rootTy := sess.rootGoalTy | return "ERR no_root"
  let pf ← instantiateMVars (Expr.mvar rootMv)
  if pf.hasExprMVar || pf.hasSorry then
    return "ERR incomplete_proof"
  let axioms ← collectExprAxioms pf
  let axCsv := String.intercalate "," (axioms.toList.map toString)
  let ppTyOpts := Options.empty
    |>.setBool `pp.explicit false
    |>.setBool `pp.universes false
  let tyStr ← withOptions (fun _ => ppTyOpts) do
    return (← PrettyPrinter.ppExpr rootTy).pretty 120
  let mut lines : Array String := #["import TraceTT.Prelude", "set_option linter.unusedSimpArgs false", "open TraceTT", ""]
  -- Emit session lemmas (definitions & compact theorems) using their exact constant names
  for lid in sess.lemmaOrder do
    if let some lem := sess.lemmas.get? lid then
      let lTyStr ← withOptions (fun _ => ppTyOpts) do
        return (← PrettyPrinter.ppExpr lem.ty).pretty 120
      match lem.decl with
      | .defnDecl d =>
        let lValStr ← withOptions (fun _ => ppTyOpts) do
          return (← PrettyPrinter.ppExpr d.value).pretty 120
        lines := lines.push s!"def {lem.constName} : {lTyStr} :=\n  {lValStr}\n"
      | .thmDecl d =>
        if exprSizeBounded d.value 300 < 300 then
          let ppPfOpts := Options.empty |>.setBool `pp.explicit true |>.setBool `pp.universes false
          let lValStr ← withOptions (fun _ => ppPfOpts) do
            return (← PrettyPrinter.ppExpr d.value).pretty 120
          lines := lines.push s!"theorem {lem.constName} : {lTyStr} :=\n  {lValStr}\n"
        else
          lines := lines.push s!"theorem {lem.constName} : {lTyStr} := by\n  intros; simp_all [TraceTT.natAdd_eq_add, TraceTT.natSub_eq_sub, TraceTT.natMul_eq_mul, TraceTT.natDiv_eq_div, TraceTT.natMod_eq_mod, TraceTT.intDiv_eq_ediv, TraceTT.intMod_eq_emod, TraceTT.intAdd_eq, TraceTT.intSub_eq, TraceTT.intMul_eq, TraceTT.intLe_eq, TraceTT.intLt_eq, TraceTT.natLe_eq, TraceTT.natLt_eq, TraceTT.natZero_eq, TraceTT.intOfNat_eq, TraceTT.intNegSucc_eq, TraceTT.natDivAddMod]; first | omega | grind\n"
      | _ => pure ()
  if exprSizeBounded pf 300 < 300 then
    let ppPfOpts := Options.empty |>.setBool `pp.explicit true |>.setBool `pp.universes false
    let pfStr ← withOptions (fun _ => ppPfOpts) do
      return (← PrettyPrinter.ppExpr pf).pretty 120
    lines := lines.push s!"theorem tracett_exported_qed : {tyStr} :=\n  {pfStr}\n"
  else
    -- Proof term contains a large proof-producing decision certificate (`omega`/`grind`).
    -- Emit a clean self-contained tactic proof script that re-verifies with 0 external axioms.
    let mut unfoldNames : Array String := #[
      "TraceTT.StepRel", "TraceTT.Reach", "TraceTT.Inv", "TraceTT.Eqv",
      "TraceTT.iffProp", "TraceTT.ipos", "TraceTT.ineg",
      "TraceTT.natAdd_eq_add", "TraceTT.natSub_eq_sub", "TraceTT.natMul_eq_mul",
      "TraceTT.natDiv_eq_div", "TraceTT.natMod_eq_mod",
      "TraceTT.intDiv_eq_ediv", "TraceTT.intMod_eq_emod",
      "TraceTT.intAdd_eq", "TraceTT.intSub_eq", "TraceTT.intMul_eq",
      "TraceTT.intLe_eq", "TraceTT.intLt_eq", "TraceTT.natLe_eq", "TraceTT.natLt_eq",
      "TraceTT.natZero_eq", "TraceTT.intOfNat_eq", "TraceTT.intNegSucc_eq",
      "TraceTT.natDivAddMod"
    ]
    for lid in sess.lemmaOrder do
      if let some lem := sess.lemmas.get? lid then
        if lem.val?.isSome then
          unfoldNames := unfoldNames.push (toString lem.constName)
    let simpList := String.intercalate ", " unfoldNames.toList
    if rootTy.isAppOfArity ``TraceTT.Inv 4 then
      let predStr ← withOptions (fun _ => ppTyOpts) do
        return (← PrettyPrinter.ppExpr rootTy.getAppArgs[3]!).pretty 120
      lines := lines.push s!"theorem tracett_exported_qed : {tyStr} := by\n  intro s h\n  refine h ({predStr}) ?_ ?_\n  · simp [{simpList}]; try (first | decide | omega | grind)\n  · intros; simp_all [{simpList}]; try (first | omega | grind)\n"
    else
      lines := lines.push s!"theorem tracett_exported_qed : {tyStr} := by\n  intros\n  simp_all [{simpList}]\n  try (first | omega | grind | exact TraceTT.intMulSelfNonneg _ | exact TraceTT.intAmGm2xy _ _)\n"
  lines := lines.push "#print axioms tracett_exported_qed"
  let rawCode := String.intercalate "\n" lines.toList
  let escaped := (rawCode.replace "\\" "\\\\").replace "\n" "\\n" |>.replace "\t" "\\t"
  return s!"PROOF\t{axCsv}\t{escaped}"

end TraceTT.Server
