/-
  TraceTT v11 Hybrid Oracle Bridge (`TraceTT.OracleBridge`).
  Isolates `TraceTT.smtAxiom` emission in `mkOracleProofTerm` so Phase 7.4 can swap in
  proof-producing Lean tactics (`omega` / `bv_decide`) without touching `Tactics.lean` or `Server.lean`.
-/

import Lean
import TraceTT.Prelude
import TraceTT.Codec
import TraceTT.Elaborate
import TraceTT.Tactics

open Lean Meta

namespace TraceTT.Server

/-- Single isolated seam for oracle-discharged proposition proofs (Phase 7.4 hook). -/
def mkOracleProofTerm (propE : Expr) : Expr :=
  mkApp (Expr.const ``TraceTT.smtAxiom []) propE

-- ============================================================================
-- 9. Hybrid Oracle RPC Helpers (`QUERY_GOAL`, `ACCEPT_ORACLE`, `ACCEPT_ORACLE_LEMMA`)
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
  let ok ← cur.mvarId.withContext do
    let gTy ← cur.mvarId.getType
    if !(← isProp gTy) then return false
    let pf := mkOracleProofTerm gTy
    cur.mvarId.assign pf
    return true
  if !ok then return (sess, "FAIL E_TYPE")
  let sess1 := { sess with trackedAxioms := sess.trackedAxioms + 1 }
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
  let decl := Declaration.thmDecl {
    name := cname
    levelParams := []
    type := propE
    value := mkOracleProofTerm propE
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
    trackedAxioms := sess.trackedAxioms + 1
  }
  return (sess', "OK")


end TraceTT.Server
