/-
  TraceTT v11 Kernel Tactic Execution (`TraceTT.Tactics`).
-/

import Lean
import TraceTT.Prelude
import TraceTT.Codec
import TraceTT.Elaborate

open Lean Meta

namespace TraceTT.Server

-- ============================================================================
-- 6. Syntactic Unfold & Visible-Occurrence Rewrite Helpers
-- ============================================================================

/-- Syntactically replace all occurrences of constant `target` with `replacement`. Returns `(newExpr, count)`. -/
partial def replaceConstSyntactic (e : Expr) (target : Name) (replacement : Expr) : Expr × Nat :=
  match e with
  | .const n _ =>
    if n == target then (replacement, 1) else (e, 0)
  | .app f a =>
    let (f', c1) := replaceConstSyntactic f target replacement
    let (a', c2) := replaceConstSyntactic a target replacement
    (mkApp f' a', c1 + c2)
  | .lam n d b bi =>
    let (d', c1) := replaceConstSyntactic d target replacement
    let (b', c2) := replaceConstSyntactic b target replacement
    (.lam n d' b' bi, c1 + c2)
  | .forallE n d b bi =>
    let (d', c1) := replaceConstSyntactic d target replacement
    let (b', c2) := replaceConstSyntactic b target replacement
    (.forallE n d' b' bi, c1 + c2)
  | _ => (e, 0)

/-- Abstract visible occurrences of `pat` in `e` with `Expr.fvar holeFv`.
    Skips elided type slots (arg 0) of `Eq`, `Reach`, `Inv`. -/
partial def abstractPatternVisible
    (e pat : Expr) (holeFv : FVarId) (occIdx? : Option Nat) : StateM Nat Expr := do
  if e.isAppOfArity ``Eq 3 then
    let args := e.getAppArgs
    let lhs' ← abstractPatternVisible args[1]! pat holeFv occIdx?
    let rhs' ← abstractPatternVisible args[2]! pat holeFv occIdx?
    return mkApp3 e.getAppFn args[0]! lhs' rhs'
  if e.isAppOfArity ``TraceTT.Reach 4 || e.isAppOfArity ``TraceTT.Inv 4 then
    let args := e.getAppArgs
    let a1 ← abstractPatternVisible args[1]! pat holeFv occIdx?
    let a2 ← abstractPatternVisible args[2]! pat holeFv occIdx?
    let a3 ← abstractPatternVisible args[3]! pat holeFv occIdx?
    return mkApp4 e.getAppFn args[0]! a1 a2 a3
  if e == pat then
    let seen ← get
    let next := seen + 1
    set next
    match occIdx? with
    | none => return Expr.fvar holeFv
    | some k => if next == k then return Expr.fvar holeFv else return e
  match e with
  | .app f a =>
    let f' ← abstractPatternVisible f pat holeFv occIdx?
    let a' ← abstractPatternVisible a pat holeFv occIdx?
    return mkApp f' a'
  | .lam n d b bi =>
    let d' ← abstractPatternVisible d pat holeFv occIdx?
    let b' ← abstractPatternVisible b pat holeFv occIdx?
    return .lam n d' b' bi
  | .forallE n d b bi =>
    let d' ← abstractPatternVisible d pat holeFv occIdx?
    let b' ← abstractPatternVisible b pat holeFv occIdx?
    return .forallE n d' b' bi
  | _ => return e

-- ============================================================================
-- 7. Goal Tree Navigation, Dependent Generalization, & GoalItem Formatting
-- ============================================================================

partial def findOpenDFS (holes : Std.HashMap Nat HoleEntry) (hid : Nat) : Option Nat :=
  match holes.get? hid with
  | none => none
  | some h =>
    if h.isOpen then some hid
    else
      h.children.findSome? (findOpenDFS holes)

def formatGoalItem (sess : SessionState) (hid : Nat) (deltaStart : Nat) : MetaM String := do
  let h := sess.holes.get! hid
  h.mvarId.withContext do
    let pc : PrintCtx := { lemmaRev := sess.lemmaRev, ctxFVars := h.ctxFVars }
    let mut ctxParts : Array String := #[]
    for j in [deltaStart:h.ctxFVars.size] do
      let tyS ← printExprV11 pc h.ctxTypes[j]!
      ctxParts := ctxParts.push s!"{fmtAddrV11 "$" j} : {tyS} ;"
    let ctxStr :=
      if ctxParts.isEmpty then "[ ]"
      else "[ " ++ String.intercalate " " ctxParts.toList ++ " ]"
    let goalTy ← h.mvarId.getType
    let goalS ← printExprV11 pc goalTy
    return s!"{ctxStr} {fmtAddrV11 "?" hid} : {goalS} ;"

def closeHoleAndAdvance (sess : SessionState) (hid : Nat) : MetaM (SessionState × String) := do
  let h := sess.holes.get! hid
  let holes' := sess.holes.insert hid { h with isOpen := false, touched := true }
  let sess' := { sess with holes := holes' }
  match findOpenDFS holes' 0 with
  | some nextId =>
    let sess'' := { sess' with focus := some nextId }
    let hdr ← formatGoalItem sess'' nextId 0
    return (sess'', s!"OK [ {hdr} ]")
  | none =>
    return ({ sess' with focus := none }, "OK")

/-- Compute ascending indices `j > k` in `cur.ctxFVars` whose types transitively depend on `$k`. -/
def computeDepIndices (cur : HoleEntry) (k : Nat) : Array Nat := Id.run do
  let mut depFVs : Array FVarId := #[cur.ctxFVars[k]!]
  let mut depIdxs : Array Nat := #[]
  for j in [k + 1 : cur.ctxFVars.size] do
    if containsAnyFVar cur.ctxTypes[j]! depFVs then
      depFVs := depFVs.push cur.ctxFVars[j]!
      depIdxs := depIdxs.push j
  return depIdxs

/-- Intro `n` binders via `intro1P`, collecting `(fvar, type)` pairs in order. -/
def introManyP (mv : MVarId) (n : Nat) : MetaM (Array (FVarId × Expr) × MVarId) := do
  let mut curMv := mv
  let mut out : Array (FVarId × Expr) := #[]
  for _ in [0:n] do
    let ty ← curMv.withContext do whnf (← curMv.getType)
    let dom := match ty with
      | .forallE _ d _ _ => d
      | _ => Expr.sort Level.zero
    let (fv, nextMv) ← curMv.intro1P
    out := out.push (fv, dom)
    curMv := nextMv
  return (out, curMv)

/-- Normalize a Nat expression so `Expr.lit (.natVal (k+1))` exposes `Nat.succ` when inspecting constructors. -/
def exposeNatCtor (e : Expr) : Option (Option Expr) :=
  -- returns `some none` for zero, `some (some pred)` for succ, `none` for neutral
  if e.isConstOf ``Nat.zero then some none
  else if e.isAppOfArity ``Nat.succ 1 then some (some e.appArg!)
  else match closedNatVal? e with
    | some 0 => some none
    | some (k + 1) =>
      some (some (if k == 0 then Expr.const ``Nat.zero [] else Expr.lit (.natVal k)))
    | none => none

-- ============================================================================
-- 8. Command Executor (MetaM)
-- ============================================================================

def execStep (sess : SessionState) (cmdStr : String) : MetaM (SessionState × String) := do
  let toks := lexV11 cmdStr
  if toks.isEmpty then return (sess, "FAIL E_TERM")
  let op := toks[0]!

  -- LEARN Lk : T := def
  if op == "LEARN" then
    if toks.size < 6 then return (sess, "FAIL E_TERM")
    let some lid := parsePrefixedIdx "L" toks[1]! | return (sess, "FAIL E_TERM")
    if sess.lemmas.contains lid then return (sess, "FAIL E_TERM")
    if toks[2]! != ":" then return (sess, "FAIL E_TERM")
    let .ok (tySt, p1) := parseSTermAt toks 3 | return (sess, "FAIL E_TERM")
    if p1 >= toks.size || toks[p1]! != ":=" then return (sess, "FAIL E_TERM")
    let .ok (defSt, p2) := parseSTermAt toks (p1 + 1) | return (sess, "FAIL E_TERM")
    if p2 != toks.size then return (sess, "FAIL E_TERM")
    let ec : ElabCtx := { sid := sess.sid, lemmas := sess.lemmas, ctxFVars := #[] }
    let .ok tyE ← elabSTerm ec tySt | return (sess, "FAIL E_TYPE")
    let .ok defE ← elabSTerm ec defSt (some tyE) | return (sess, "FAIL E_TYPE")
    try
      Lean.Meta.check defE
    catch _ =>
      return (sess, "FAIL E_TYPE")
    let defTy ← inferType defE
    if !(← isDefEq defTy tyE) then return (sess, "FAIL E_TYPE")
    if defE.hasSorry then return (sess, "FAIL E_TYPE")
    let cname := lemmaName sess.sid lid
    let propFlag ← isProp tyE
    let decl :=
      if propFlag then
        Declaration.thmDecl {
          name := cname
          levelParams := []
          type := tyE
          value := defE
        }
      else
        Declaration.defnDecl {
          name := cname
          levelParams := []
          type := tyE
          value := defE
          hints := ReducibilityHints.regular 1
          safety := DefinitionSafety.safe
        }
    try
      addDecl decl
    catch _ =>
      return (sess, "FAIL E_TYPE")
    let lem : LemmaEntry := {
      constName := cname
      ty := tyE
      val? := if propFlag then none else some defE
      decl := decl
    }
    let sess' := {
      sess with
      lemmas := sess.lemmas.insert lid lem
      lemmaOrder := sess.lemmaOrder.push lid
      lemmaRev := sess.lemmaRev.insert cname lid
    }
    return (sess', "OK")

  -- GOAL ?0 : T
  if op == "GOAL" then
    if sess.goalStarted || toks.size < 4 then return (sess, "FAIL E_TERM")
    let some 0 := parsePrefixedIdx "?" toks[1]! | return (sess, "FAIL E_TERM")
    if toks[2]! != ":" then return (sess, "FAIL E_TERM")
    let .ok (tySt, p1) := parseSTermAt toks 3 | return (sess, "FAIL E_TERM")
    if p1 != toks.size then return (sess, "FAIL E_TERM")
    let ec : ElabCtx := { sid := sess.sid, lemmas := sess.lemmas, ctxFVars := #[] }
    let .ok tyE ← elabSTerm ec tySt | return (sess, "FAIL E_TYPE")
    let mvar ← mkFreshExprMVar (some tyE)
    let h0 : HoleEntry := { mvarId := mvar.mvarId!, parent := none, ctxFVars := #[], ctxTypes := #[] }
    let sess' := {
      sess with
      goalStarted := true
      rootMVar := some mvar.mvarId!
      rootGoalTy := some tyE
      focus := some 0
      nextHole := 1
      holes := sess.holes.insert 0 h0
    }
    return (sess', "OK")

  -- FOCUS ?h
  if op == "FOCUS" then
    if toks.size != 2 then return (sess, "FAIL E_TERM")
    let some targetId := parsePrefixedIdx "?" toks[1]! | return (sess, "FAIL E_TERM")
    let some curId := sess.focus | return (sess, "FAIL E_TERM")
    if targetId == curId then return (sess, "FAIL E_TERM")
    let cur := sess.holes.get! curId
    if cur.touched then return (sess, "FAIL E_TERM")
    let some pid := cur.parent | return (sess, "FAIL E_TERM")
    let parent := sess.holes.get! pid
    let some target := sess.holes.get? targetId | return (sess, "FAIL E_TERM")
    if !target.isOpen || target.parent != some pid || !parent.children.contains targetId then
      return (sess, "FAIL E_TERM")
    let sess' := { sess with focus := some targetId }
    let hdr ← formatGoalItem sess' targetId 0
    return (sess', s!"OK [ {hdr} ]")

  -- INTRO
  if op == "INTRO" then
    if toks.size != 1 then return (sess, "FAIL E_TERM")
    let some curId := sess.focus | return (sess, "FAIL E_TERM")
    let cur := sess.holes.get! curId
    let res ← cur.mvarId.withContext do
      let gTy ← whnf (← cur.mvarId.getType)
      match gTy with
      | .forallE _ dom _ _ =>
        let (fv, childMv) ← cur.mvarId.intro1P
        let finalMv ← childMv.withContext do
          let rawTy ← childMv.getType
          let normTy ← betaNorm rawTy
          if normTy != rawTy then
            let normMv ← mkFreshExprMVar (some normTy)
            if ← isDefEq normTy rawTy then
              childMv.assign normMv
              return normMv.mvarId!
            else
              return childMv
          else
            return childMv
        return Except.ok (finalMv, fv, dom)
      | _ => return Except.error "E_UNIF"
    match res with
    | .error e => return (sess, s!"FAIL {e}")
    | .ok (newMVarId, newFv, domTy) =>
      let childId := sess.nextHole
      let deltaStart := cur.ctxFVars.size
      let childEntry : HoleEntry := {
        mvarId := newMVarId
        parent := some curId
        ctxFVars := cur.ctxFVars.push newFv
        ctxTypes := cur.ctxTypes.push domTy
      }
      let holes' := (sess.holes.insert curId { cur with isOpen := false, touched := true, children := #[childId] })
        |>.insert childId childEntry
      let sess' := { sess with holes := holes', focus := some childId, nextHole := childId + 1 }
      let hdr ← formatGoalItem sess' childId deltaStart
      return (sess', s!"OK [ {hdr} ]")

  -- IND $k (Bot, Bool, Nat, List, Or, And, Exists, PSigma, Eq discrimination & injectivity)
  if op == "IND" then
    if toks.size != 2 then return (sess, "FAIL E_TERM")
    let some k := parsePrefixedIdx "$" toks[1]! | return (sess, "FAIL E_TERM")
    let some curId := sess.focus | return (sess, "FAIL E_TERM")
    let cur := sess.holes.get! curId
    if k >= cur.ctxFVars.size then return (sess, "FAIL E_TYPE")
    let targetFv := cur.ctxFVars[k]!
    let targetTy ← cur.mvarId.withContext do whnf (← inferType (Expr.fvar targetFv))

    -- 1. Bot shortcut (`False.elim`)
    if targetTy.isConstOf ``False then
      let ok ← cur.mvarId.withContext do
        let gTy ← cur.mvarId.getType
        let pf ← mkAppOptM ``False.elim #[some gTy, some (Expr.fvar targetFv)]
        cur.mvarId.assign pf
        return true
      if ok then return ← closeHoleAndAdvance sess curId

    -- 2. Or P Q (Prop elimination only; large elim into Type rejected with E_TYPE)
    if targetTy.isAppOfArity ``Or 2 then
      let p := targetTy.appFn!.appArg!
      let q := targetTy.appArg!
      let res ← cur.mvarId.withContext do
        let gTy ← cur.mvarId.getType
        if !(← isProp gTy) then return Except.error "E_TYPE"
        let leftPiTy ← mkArrow p gTy
        let rightPiTy ← mkArrow q gTy
        let leftPiMVar ← mkFreshExprMVar (some leftPiTy)
        let rightPiMVar ← mkFreshExprMVar (some rightPiTy)
        let pf := mkApp6 (Expr.const ``Or.elim []) p q gTy (Expr.fvar targetFv) leftPiMVar rightPiMVar
        cur.mvarId.assign pf
        let (lFv, lMv) ← leftPiMVar.mvarId!.intro1P
        let (rFv, rMv) ← rightPiMVar.mvarId!.intro1P
        return Except.ok (lFv, lMv, rFv, rMv)
      match res with
      | .error e => return (sess, s!"FAIL {e}")
      | .ok (lFv, lMv, rFv, rMv) =>
        let lId := sess.nextHole
        let rId := sess.nextHole + 1
        let deltaStart := cur.ctxFVars.size
        let lEntry : HoleEntry := {
          mvarId := lMv, parent := some curId
          ctxFVars := cur.ctxFVars.push lFv, ctxTypes := cur.ctxTypes.push p
        }
        let rEntry : HoleEntry := {
          mvarId := rMv, parent := some curId
          ctxFVars := cur.ctxFVars.push rFv, ctxTypes := cur.ctxTypes.push q
        }
        let holes' := (sess.holes.insert curId { cur with isOpen := false, touched := true, children := #[lId, rId] })
          |>.insert lId lEntry |>.insert rId rEntry
        let sess' := { sess with holes := holes', focus := some lId, nextHole := rId + 1 }
        let hdrL ← formatGoalItem sess' lId deltaStart
        let hdrR ← formatGoalItem sess' rId deltaStart
        return (sess', s!"OK [ {hdrL} {hdrR} ]")

    -- 3. And P Q
    if targetTy.isAppOfArity ``And 2 then
      let p := targetTy.appFn!.appArg!
      let q := targetTy.appArg!
      let res ← cur.mvarId.withContext do
        let gTy ← cur.mvarId.getType
        if !(← isProp gTy) then return Except.error "E_TYPE"
        let bodyPiTy ← mkArrow p (← mkArrow q gTy)
        let bodyPiMVar ← mkFreshExprMVar (some bodyPiTy)
        let pf ← mkAppOptM ``And.elim #[some p, some q, some gTy, some bodyPiMVar, some (Expr.fvar targetFv)]
        cur.mvarId.assign pf
        let (pFv, mv1) ← bodyPiMVar.mvarId!.intro1P
        let (qFv, mv2) ← mv1.intro1P
        return Except.ok (pFv, qFv, mv2)
      match res with
      | .error e => return (sess, s!"FAIL {e}")
      | .ok (pFv, qFv, childMv) =>
        let cid := sess.nextHole
        let deltaStart := cur.ctxFVars.size
        let cEntry : HoleEntry := {
          mvarId := childMv, parent := some curId
          ctxFVars := (cur.ctxFVars.push pFv).push qFv
          ctxTypes := (cur.ctxTypes.push p).push q
        }
        let holes' := (sess.holes.insert curId { cur with isOpen := false, touched := true, children := #[cid] })
          |>.insert cid cEntry
        let sess' := { sess with holes := holes', focus := some cid, nextHole := cid + 1 }
        let hdr ← formatGoalItem sess' cid deltaStart
        return (sess', s!"OK [ {hdr} ]")

    -- 4. Exists (`ex A P`) — Prop elimination only (large elim into Type rejected with E_TYPE)
    if targetTy.isAppOfArity ``Exists 2 then
      let aTy := targetTy.appFn!.appArg!
      let pred := targetTy.appArg!
      let res ← cur.mvarId.withContext do
        let gTy ← cur.mvarId.getType
        if !(← isProp gTy) then return Except.error "E_TYPE"
        let bodyPiTy ← withLocalDeclD `x aTy fun xExpr => do
          let px ← betaIotaNorm (mkApp pred xExpr)
          let arr ← mkArrow px gTy
          mkForallFVars #[xExpr] arr
        let bodyPiMVar ← mkFreshExprMVar (some bodyPiTy)
        let pf ← mkAppOptM ``Exists.elim #[some aTy, some pred, some gTy, some (Expr.fvar targetFv), some bodyPiMVar]
        cur.mvarId.assign pf
        let (xFv, mv1) ← bodyPiMVar.mvarId!.intro1P
        let pxTy ← betaIotaNorm (mkApp pred (Expr.fvar xFv))
        let (pxFv, mv2) ← mv1.intro1P
        return Except.ok (xFv, pxFv, pxTy, mv2)
      match res with
      | .error e => return (sess, s!"FAIL {e}")
      | .ok (xFv, pxFv, pxTy, childMv) =>
        let cid := sess.nextHole
        let deltaStart := cur.ctxFVars.size
        let cEntry : HoleEntry := {
          mvarId := childMv, parent := some curId
          ctxFVars := (cur.ctxFVars.push xFv).push pxFv
          ctxTypes := (cur.ctxTypes.push aTy).push pxTy
        }
        let holes' := (sess.holes.insert curId { cur with isOpen := false, touched := true, children := #[cid] })
          |>.insert cid cEntry
        let sess' := { sess with holes := holes', focus := some cid, nextHole := cid + 1 }
        let hdr ← formatGoalItem sess' cid deltaStart
        return (sess', s!"OK [ {hdr} ]")

    -- 5. Eq A lhs rhs — Discrimination (`noConfusion`) & Injectivity (Spec Section 4.3, Example 6.9)
    if let some (alpha, lhs, rhs) := targetTy.eq? then
      let res ← cur.mvarId.withContext do
        let gTy ← cur.mvarId.getType
        let lhs' ← betaIotaNorm lhs
        let rhs' ← betaIotaNorm rhs
        -- Priority 1: vacuous `lhs' ≡ rhs'` -> E_UNIF
        if ← isDefEq lhs' rhs' then
          return Except.error "E_UNIF"
        let alphaW ← whnf alpha
        -- Priority 2: Ground `EqType` literal discrimination closes immediately with 0 subgoals!
        let eqNorm ← mkEq lhs' rhs'
        if !containsAnyFVar eqNorm cur.ctxFVars then
          if let some inst ← synthInstance? (mkApp (Expr.const ``Decidable []) eqNorm) then
            let decVal ← whnf (mkApp2 (Expr.const ``Decidable.decide []) eqNorm inst)
            if decVal.isConstOf ``Bool.false then
              let notEq ← mkAppOptM ``of_decide_eq_false #[some eqNorm, some inst, some (← mkEqRefl (Expr.const ``Bool.false []))]
              let falsePf := mkApp notEq (Expr.fvar targetFv)
              let pf ← mkAppOptM ``False.elim #[some gTy, some falsePf]
              cur.mvarId.assign pf
              return Except.ok (none : Option (Array (FVarId × Expr) × MVarId))
        -- Priority 3 & 4: Constructor discrimination & injectivity
        -- (a) List A discrimination & injectivity
        if alphaW.isAppOfArity ``List 1 then
          let elemTy := alphaW.appArg!
          let lNil := lhs'.isAppOfArity ``List.nil 1
          let rNil := rhs'.isAppOfArity ``List.nil 1
          let lCons := lhs'.isAppOfArity ``List.cons 3
          let rCons := rhs'.isAppOfArity ``List.cons 3
          if lNil && rCons then
            let rArgs := rhs'.getAppArgs
            let pf ← mkAppOptM ``TraceTT.listNilConsElim #[some elemTy, some gTy, some rArgs[1]!, some rArgs[2]!, some (Expr.fvar targetFv)]
            cur.mvarId.assign pf
            return Except.ok (none : Option (Array (FVarId × Expr) × MVarId))
          if lCons && rNil then
            let lArgs := lhs'.getAppArgs
            let pf ← mkAppOptM ``TraceTT.listConsNilElim #[some elemTy, some gTy, some lArgs[1]!, some lArgs[2]!, some (Expr.fvar targetFv)]
            cur.mvarId.assign pf
            return Except.ok none
          if lCons && rCons then
            let lArgs := lhs'.getAppArgs
            let rArgs := rhs'.getAppArgs
            let eqH ← mkEq lArgs[1]! rArgs[1]!
            let eqT ← mkEq lArgs[2]! rArgs[2]!
            let injPiTy ← mkArrow eqH (← mkArrow eqT gTy)
            let injPiMVar ← mkFreshExprMVar (some injPiTy)
            let pf ← mkAppOptM ``TraceTT.listConsInj #[some elemTy, some gTy, some lArgs[1]!, some rArgs[1]!, some lArgs[2]!, some rArgs[2]!, some (Expr.fvar targetFv), some injPiMVar]
            cur.mvarId.assign pf
            let (fvs, mv) ← introManyP injPiMVar.mvarId! 2
            return Except.ok (some (fvs, mv))
        -- (b) Nat discrimination & injectivity
        if alphaW.isConstOf ``Nat then
          match exposeNatCtor lhs', exposeNatCtor rhs' with
          | some none, some (some n) =>
            let pf ← mkAppOptM ``TraceTT.natZeroSuccElim #[some gTy, some n, some (Expr.fvar targetFv)]
            cur.mvarId.assign pf
            return Except.ok none
          | some (some n), some none =>
            let pf ← mkAppOptM ``TraceTT.natSuccZeroElim #[some gTy, some n, some (Expr.fvar targetFv)]
            cur.mvarId.assign pf
            return Except.ok none
          | some (some a), some (some b) =>
            let eqAB ← mkEq a b
            let injPiTy ← mkArrow eqAB gTy
            let injPiMVar ← mkFreshExprMVar (some injPiTy)
            let pf ← mkAppOptM ``TraceTT.natSuccInj #[some gTy, some a, some b, some (Expr.fvar targetFv), some injPiMVar]
            cur.mvarId.assign pf
            let (fvs, mv) ← introManyP injPiMVar.mvarId! 1
            return Except.ok (some (fvs, mv))
          | _, _ => pure ()
        -- (c) Bool discrimination
        if alphaW.isConstOf ``Bool then
          if lhs'.isConstOf ``Bool.true && rhs'.isConstOf ``Bool.false then
            let pf ← mkAppOptM ``TraceTT.boolTrueFalseElim #[some gTy, some (Expr.fvar targetFv)]
            cur.mvarId.assign pf
            return Except.ok none
          if lhs'.isConstOf ``Bool.false && rhs'.isConstOf ``Bool.true then
            let pf ← mkAppOptM ``TraceTT.boolFalseTrueElim #[some gTy, some (Expr.fvar targetFv)]
            cur.mvarId.assign pf
            return Except.ok none
        -- (d) Int discrimination & injectivity
        if alphaW.isConstOf ``Int then
          let lPos := lhs'.isAppOfArity ``Int.ofNat 1
          let rPos := rhs'.isAppOfArity ``Int.ofNat 1
          let lNeg := lhs'.isAppOfArity ``Int.negSucc 1
          let rNeg := rhs'.isAppOfArity ``Int.negSucc 1
          if lPos && rNeg then
            let pf ← mkAppOptM ``TraceTT.intPosNegElim #[some gTy, some lhs'.appArg!, some rhs'.appArg!, some (Expr.fvar targetFv)]
            cur.mvarId.assign pf
            return Except.ok none
          if lNeg && rPos then
            let pf ← mkAppOptM ``TraceTT.intNegPosElim #[some gTy, some lhs'.appArg!, some rhs'.appArg!, some (Expr.fvar targetFv)]
            cur.mvarId.assign pf
            return Except.ok none
          if lPos && rPos then
            let eqAB ← mkEq lhs'.appArg! rhs'.appArg!
            let injPiTy ← mkArrow eqAB gTy
            let injPiMVar ← mkFreshExprMVar (some injPiTy)
            let pf ← mkAppOptM ``TraceTT.intPosInj #[some gTy, some lhs'.appArg!, some rhs'.appArg!, some (Expr.fvar targetFv), some injPiMVar]
            cur.mvarId.assign pf
            let (fvs, mv) ← introManyP injPiMVar.mvarId! 1
            return Except.ok (some (fvs, mv))
          if lNeg && rNeg then
            let eqAB ← mkEq lhs'.appArg! rhs'.appArg!
            let injPiTy ← mkArrow eqAB gTy
            let injPiMVar ← mkFreshExprMVar (some injPiTy)
            let pf ← mkAppOptM ``TraceTT.intNegInj #[some gTy, some lhs'.appArg!, some rhs'.appArg!, some (Expr.fvar targetFv), some injPiMVar]
            cur.mvarId.assign pf
            let (fvs, mv) ← introManyP injPiMVar.mvarId! 1
            return Except.ok (some (fvs, mv))
        -- (e) `sig` (`PSigma`) pair injectivity (non-dependent -> 2 eqs; dependent -> fst eq iff a1 ≢ a2)
        if alphaW.isAppOfArity ``PSigma 2 then
          if lhs'.isAppOfArity ``PSigma.mk 4 && rhs'.isAppOfArity ``PSigma.mk 4 then
            let sigArgs := alphaW.getAppArgs
            let aTy := sigArgs[0]!
            let pred := sigArgs[1]!
            let lArgs := lhs'.getAppArgs
            let rArgs := rhs'.getAppArgs
            let a1 := lArgs[2]!
            let b1 := lArgs[3]!
            let a2 := rArgs[2]!
            let b2 := rArgs[3]!
            match pred with
            | .lam _ _ body _ =>
              if !body.hasLooseBVars then
                let eqA ← mkEq a1 a2
                let eqB ← mkEq b1 b2
                let injPiTy ← mkArrow eqA (← mkArrow eqB gTy)
                let injPiMVar ← mkFreshExprMVar (some injPiTy)
                let pf ← mkAppOptM ``TraceTT.psigmaNonDepInj
                  #[some aTy, some body, some gTy, some a1, some a2, some b1, some b2, some (Expr.fvar targetFv), some injPiMVar]
                cur.mvarId.assign pf
                let (fvs, mv) ← introManyP injPiMVar.mvarId! 2
                return Except.ok (some (fvs, mv))
              else
                if ← isDefEq a1 a2 then
                  return Except.error "E_UNSUP"
                let eqA ← mkEq a1 a2
                let injPiTy ← mkArrow eqA gTy
                let injPiMVar ← mkFreshExprMVar (some injPiTy)
                let pf ← mkAppOptM ``TraceTT.psigmaDepFstInj
                  #[some aTy, some pred, some gTy, some a1, some a2, some b1, some b2, some (Expr.fvar targetFv), some injPiMVar]
                cur.mvarId.assign pf
                let (fvs, mv) ← introManyP injPiMVar.mvarId! 1
                return Except.ok (some (fvs, mv))
            | _ =>
              if ← isDefEq a1 a2 then
                return Except.error "E_UNSUP"
              let eqA ← mkEq a1 a2
              let injPiTy ← mkArrow eqA gTy
              let injPiMVar ← mkFreshExprMVar (some injPiTy)
              let pf ← mkAppOptM ``TraceTT.psigmaDepFstInj
                #[some aTy, some pred, some gTy, some a1, some a2, some b1, some b2, some (Expr.fvar targetFv), some injPiMVar]
              cur.mvarId.assign pf
              let (fvs, mv) ← introManyP injPiMVar.mvarId! 1
              return Except.ok (some (fvs, mv))
        return Except.error "E_UNSUP"
      match res with
      | .error e => return (sess, s!"FAIL {e}")
      | .ok none => return ← closeHoleAndAdvance sess curId
      | .ok (some (added, childMv)) =>
        let cid := sess.nextHole
        let deltaStart := cur.ctxFVars.size
        let mut newFVs := cur.ctxFVars
        let mut newTys := cur.ctxTypes
        for (fv, ty) in added do
          newFVs := newFVs.push fv
          newTys := newTys.push ty
        let cEntry : HoleEntry := {
          mvarId := childMv, parent := some curId
          ctxFVars := newFVs, ctxTypes := newTys
        }
        let holes' := (sess.holes.insert curId { cur with isOpen := false, touched := true, children := #[cid] })
          |>.insert cid cEntry
        let sess' := { sess with holes := holes', focus := some cid, nextHole := cid + 1 }
        let hdr ← formatGoalItem sess' cid deltaStart
        return (sess', s!"OK [ {hdr} ]")

    -- 6. Nat induction with unconditional dependent generalization
    if targetTy.isConstOf ``Nat then
      let depIdxs := computeDepIndices cur k
      let depFVs := depIdxs.map fun j => cur.ctxFVars[j]!
      let (baseId, stepId, baseEntry, stepEntry) ← cur.mvarId.withContext do
        let gTy ← cur.mvarId.getType
        let genGoal ← mkForallFVars (depFVs.map Expr.fvar) gTy
        let gLevel ← getLevel genGoal
        let motive ← mkLambdaFVars #[Expr.fvar targetFv] genGoal
        let basePiTy := motive.beta #[Expr.const ``Nat.zero []]
        let basePiMVar ← mkFreshExprMVar (some basePiTy)
        let stepPiTy ← withLocalDeclD `n (Expr.const ``Nat []) fun nExpr => do
          let ihTy := motive.beta #[nExpr]
          let succTy := motive.beta #[mkApp (Expr.const ``Nat.succ []) nExpr]
          let arr ← mkArrow ihTy succTy
          mkForallFVars #[nExpr] arr
        let stepPiMVar ← mkFreshExprMVar (some stepPiTy)
        let recApp := mkApp4 (Expr.const ``Nat.rec [gLevel]) motive basePiMVar stepPiMVar (Expr.fvar targetFv)
        cur.mvarId.assign (mkAppN recApp (depFVs.map Expr.fvar))
        -- Base branch: intro generalized dependent hypotheses
        let (baseAdded, baseMv) ← introManyP basePiMVar.mvarId! depFVs.size
        let mut bFVs := cur.ctxFVars
        let mut bTys := cur.ctxTypes
        for (fv, ty) in baseAdded do
          bFVs := bFVs.push fv
          bTys := bTys.push ty
        let baseEntry : HoleEntry := {
          mvarId := baseMv, parent := some curId
          ctxFVars := bFVs, ctxTypes := bTys
        }
        -- Step branch: intro n, IH, and generalized dependent hypotheses
        let (nFv, mv1) ← stepPiMVar.mvarId!.intro1P
        let ihTy := motive.beta #[Expr.fvar nFv]
        let (ihFv, mv2) ← mv1.intro1P
        let (stepAdded, stepMv) ← introManyP mv2 depFVs.size
        let mut sFVs := (cur.ctxFVars.push nFv).push ihFv
        let mut sTys := (cur.ctxTypes.push (Expr.const ``Nat [])).push ihTy
        for (fv, ty) in stepAdded do
          sFVs := sFVs.push fv
          sTys := sTys.push ty
        let stepEntry : HoleEntry := {
          mvarId := stepMv, parent := some curId
          ctxFVars := sFVs, ctxTypes := sTys
        }
        return (sess.nextHole, sess.nextHole + 1, baseEntry, stepEntry)
      let deltaStart := cur.ctxFVars.size
      let holes' := (sess.holes.insert curId { cur with isOpen := false, touched := true, children := #[baseId, stepId] })
        |>.insert baseId baseEntry |>.insert stepId stepEntry
      let sess' := { sess with holes := holes', focus := some baseId, nextHole := stepId + 1 }
      let hdrBase ← formatGoalItem sess' baseId deltaStart
      let hdrStep ← formatGoalItem sess' stepId deltaStart
      return (sess', s!"OK [ {hdrBase} {hdrStep} ]")

    -- 7. List A induction with unconditional dependent generalization (Example 6.9!)
    if targetTy.isAppOfArity ``List 1 then
      let elemTy := targetTy.appArg!
      let depIdxs := computeDepIndices cur k
      let depFVs := depIdxs.map fun j => cur.ctxFVars[j]!
      let (baseId, stepId, baseEntry, stepEntry) ← cur.mvarId.withContext do
        let gTy ← cur.mvarId.getType
        let genGoal ← mkForallFVars (depFVs.map Expr.fvar) gTy
        let motive ← mkLambdaFVars #[Expr.fvar targetFv] genGoal
        let nilE ← mkAppOptM ``List.nil #[some elemTy]
        let basePiTy := motive.beta #[nilE]
        let basePiMVar ← mkFreshExprMVar (some basePiTy)
        let listTy ← mkAppM ``List #[elemTy]
        let stepPiTy ← withLocalDeclD `h elemTy fun hExpr => do
          withLocalDeclD `t listTy fun tExpr => do
            let ihTy := motive.beta #[tExpr]
            let consE ← mkAppM ``List.cons #[hExpr, tExpr]
            let consTy := motive.beta #[consE]
            let arr ← mkArrow ihTy consTy
            mkForallFVars #[hExpr, tExpr] arr
        let stepPiMVar ← mkFreshExprMVar (some stepPiTy)
        let recApp ← mkAppOptM ``List.rec #[some elemTy, some motive, some basePiMVar, some stepPiMVar, some (Expr.fvar targetFv)]
        cur.mvarId.assign (mkAppN recApp (depFVs.map Expr.fvar))
        -- Base (nil) branch: intro generalized dependent hypotheses
        let (baseAdded, baseMv) ← introManyP basePiMVar.mvarId! depFVs.size
        let mut bFVs := cur.ctxFVars
        let mut bTys := cur.ctxTypes
        for (fv, ty) in baseAdded do
          bFVs := bFVs.push fv
          bTys := bTys.push ty
        let baseEntry : HoleEntry := {
          mvarId := baseMv, parent := some curId
          ctxFVars := bFVs, ctxTypes := bTys
        }
        -- Step (cons) branch: intro head, tail, IH, and generalized dependent hypotheses
        let (hFv, mv1) ← stepPiMVar.mvarId!.intro1P
        let (tFv, mv2) ← mv1.intro1P
        let ihTy := motive.beta #[Expr.fvar tFv]
        let (ihFv, mv3) ← mv2.intro1P
        let (stepAdded, stepMv) ← introManyP mv3 depFVs.size
        let mut sFVs := ((cur.ctxFVars.push hFv).push tFv).push ihFv
        let mut sTys := ((cur.ctxTypes.push elemTy).push listTy).push ihTy
        for (fv, ty) in stepAdded do
          sFVs := sFVs.push fv
          sTys := sTys.push ty
        let stepEntry : HoleEntry := {
          mvarId := stepMv, parent := some curId
          ctxFVars := sFVs, ctxTypes := sTys
        }
        return (sess.nextHole, sess.nextHole + 1, baseEntry, stepEntry)
      let deltaStart := cur.ctxFVars.size
      let holes' := (sess.holes.insert curId { cur with isOpen := false, touched := true, children := #[baseId, stepId] })
        |>.insert baseId baseEntry |>.insert stepId stepEntry
      let sess' := { sess with holes := holes', focus := some baseId, nextHole := stepId + 1 }
      let hdrBase ← formatGoalItem sess' baseId deltaStart
      let hdrStep ← formatGoalItem sess' stepId deltaStart
      return (sess', s!"OK [ {hdrBase} {hdrStep} ]")

    -- 8. Bool case split with unconditional dependent generalization
    if targetTy.isConstOf ``Bool then
      let depIdxs := computeDepIndices cur k
      let depFVs := depIdxs.map fun j => cur.ctxFVars[j]!
      let (tId, fId, tEntry, fEntry) ← cur.mvarId.withContext do
        let gTy ← cur.mvarId.getType
        let genGoal ← mkForallFVars (depFVs.map Expr.fvar) gTy
        let gLevel ← getLevel genGoal
        let motive ← mkLambdaFVars #[Expr.fvar targetFv] genGoal
        let falsePiTy := motive.beta #[Expr.const ``Bool.false []]
        let truePiTy := motive.beta #[Expr.const ``Bool.true []]
        let falsePiMVar ← mkFreshExprMVar (some falsePiTy)
        let truePiMVar ← mkFreshExprMVar (some truePiTy)
        let recApp := mkApp4 (Expr.const ``Bool.rec [gLevel]) motive falsePiMVar truePiMVar (Expr.fvar targetFv)
        cur.mvarId.assign (mkAppN recApp (depFVs.map Expr.fvar))
        let (tAdded, tMv) ← introManyP truePiMVar.mvarId! depFVs.size
        let mut tFVs := cur.ctxFVars
        let mut tTys := cur.ctxTypes
        for (fv, ty) in tAdded do
          tFVs := tFVs.push fv
          tTys := tTys.push ty
        let (fAdded, fMv) ← introManyP falsePiMVar.mvarId! depFVs.size
        let mut fFVs := cur.ctxFVars
        let mut fTys := cur.ctxTypes
        for (fv, ty) in fAdded do
          fFVs := fFVs.push fv
          fTys := fTys.push ty
        return (
          sess.nextHole,
          sess.nextHole + 1,
          { mvarId := tMv, parent := some curId, ctxFVars := tFVs, ctxTypes := tTys : HoleEntry },
          { mvarId := fMv, parent := some curId, ctxFVars := fFVs, ctxTypes := fTys : HoleEntry }
        )
      let deltaStart := cur.ctxFVars.size
      let holes' := (sess.holes.insert curId { cur with isOpen := false, touched := true, children := #[tId, fId] })
        |>.insert tId tEntry |>.insert fId fEntry
      let sess' := { sess with holes := holes', focus := some tId, nextHole := fId + 1 }
      let hdrT ← formatGoalItem sess' tId deltaStart
      let hdrF ← formatGoalItem sess' fId deltaStart
      return (sess', s!"OK [ {hdrT} {hdrF} ]")

    return (sess, "FAIL E_UNSUP")

  -- TRY ?cur := term (supports linear fresh holes `?h`, `refl`, `decide`, etc.)
  if op == "TRY" then
    if toks.size < 4 then return (sess, "FAIL E_TERM")
    let some hid := parsePrefixedIdx "?" toks[1]! | return (sess, "FAIL E_TERM")
    let some curId := sess.focus | return (sess, "FAIL E_TERM")
    if hid != curId then return (sess, "FAIL E_TERM")
    if toks[2]! != ":=" then return (sess, "FAIL E_TERM")
    let .ok (rhsSt, p1) := parseSTermAt toks 3 | return (sess, "FAIL E_TERM")
    if p1 != toks.size then return (sess, "FAIL E_TERM")
    -- Forbid bare-hole identity `TRY ?cur := ?k`
    if let .atom rs := rhsSt then
      if (parsePrefixedIdx "?" rs).isSome then
        return (sess, "FAIL E_TERM")
    let cur := sess.holes.get! curId
    let spawnRef ← IO.mkRef ({ nextHole := sess.nextHole, spawned := #[] } : HoleSpawnState)
    let ec : ElabCtx := {
      sid := sess.sid
      lemmas := sess.lemmas
      ctxFVars := cur.ctxFVars
      ctxTypes := cur.ctxTypes
      holeRef? := some spawnRef
    }
    let ok ← cur.mvarId.withContext do
      let gTy ← cur.mvarId.getType
      match ← elabSTerm ec rhsSt (some gTy) with
      | .error e => return Except.error e
      | .ok pf =>
        try
          Lean.Meta.check pf
        catch _ =>
          return Except.error "E_TYPE"
        let pfTy ← inferType pf
        if !(← isDefEq pfTy gTy) then return Except.error "E_UNIF"
        cur.mvarId.assign pf
        return Except.ok ()
    match ok with
    | .error e => return (sess, s!"FAIL {e}")
    | .ok () =>
      let spawnSt ← spawnRef.get
      if spawnSt.spawned.isEmpty then
        return ← closeHoleAndAdvance sess curId
      else
        let mut childIds : Array Nat := #[]
        let mut holes' := sess.holes
        for sp in spawnSt.spawned do
          childIds := childIds.push sp.id
          holes' := holes'.insert sp.id {
            mvarId := sp.mvarId
            parent := some curId
            ctxFVars := sp.ctxFVars
            ctxTypes := sp.ctxTypes
          }
        holes' := holes'.insert curId { cur with isOpen := false, touched := true, children := childIds }
        let sess' := { sess with holes := holes', focus := some childIds[0]!, nextHole := spawnSt.nextHole }
        let mut hdrs : Array String := #[]
        for sp in spawnSt.spawned do
          hdrs := hdrs.push (← formatGoalItem sess' sp.id sp.deltaStart)
        return (sess', "OK [ " ++ String.intercalate " " hdrs.toList ++ " ]")

  -- UNFOLD Lk [$j]
  if op == "UNFOLD" then
    if toks.size != 2 && toks.size != 3 then return (sess, "FAIL E_TERM")
    let some lid := parsePrefixedIdx "L" toks[1]! | return (sess, "FAIL E_TERM")
    let some lem := sess.lemmas.get? lid | return (sess, "FAIL E_TERM")
    let some lemVal := lem.val? | return (sess, "FAIL E_UNSUP")
    let some curId := sess.focus | return (sess, "FAIL E_TERM")
    let cur := sess.holes.get! curId
    if toks.size == 2 then
      -- Goal form (β-normalizes without eager ι-reduction so Example 6.7 prints `(add (succ $1) N0)`)
      let res ← cur.mvarId.withContext do
        let gTy ← cur.mvarId.getType
        let (unfolded, count) := replaceConstSyntactic gTy lem.constName lemVal
        if count == 0 then return Except.error "E_UNIF"
        let normTy ← betaNorm unfolded
        let nextMVar ← mkFreshExprMVar (some normTy)
        if !(← isDefEq normTy gTy) then return Except.error "E_TYPE"
        cur.mvarId.assign nextMVar
        return Except.ok nextMVar.mvarId!
      match res with
      | .error e => return (sess, s!"FAIL {e}")
      | .ok nextMv =>
        let childId := sess.nextHole
        let childEntry : HoleEntry := {
          mvarId := nextMv
          parent := some curId
          ctxFVars := cur.ctxFVars
          ctxTypes := cur.ctxTypes
        }
        let holes' := (sess.holes.insert curId { cur with isOpen := false, touched := true, children := #[childId] })
          |>.insert childId childEntry
        let sess' := { sess with holes := holes', focus := some childId, nextHole := childId + 1 }
        let hdr ← formatGoalItem sess' childId cur.ctxFVars.size
        return (sess', s!"OK [ {hdr} ]")
    else
      -- Hypothesis form: UNFOLD Lk $j (Example 6.7)
      let some j := parsePrefixedIdx "$" toks[2]! | return (sess, "FAIL E_TERM")
      if j >= cur.ctxFVars.size then return (sess, "FAIL E_TYPE")
      let hypFv := cur.ctxFVars[j]!
      let hypTy := cur.ctxTypes[j]!
      let res ← cur.mvarId.withContext do
        let (unfolded, count) := replaceConstSyntactic hypTy lem.constName lemVal
        if count == 0 then return Except.error "E_UNIF"
        let normHypTy ← betaNorm unfolded
        if !(← isDefEq normHypTy hypTy) then return Except.error "E_TYPE"
        let gTy ← cur.mvarId.getType
        let arrTy ← mkArrow normHypTy gTy
        let arrMVar ← mkFreshExprMVar (some arrTy)
        cur.mvarId.assign (mkApp arrMVar (Expr.fvar hypFv))
        let (newFv, nextMv) ← arrMVar.mvarId!.intro1P
        return Except.ok (nextMv, newFv, normHypTy)
      match res with
      | .error e => return (sess, s!"FAIL {e}")
      | .ok (nextMv, newFv, normHypTy) =>
        let childId := sess.nextHole
        let deltaStart := cur.ctxFVars.size
        let childEntry : HoleEntry := {
          mvarId := nextMv
          parent := some curId
          ctxFVars := cur.ctxFVars.push newFv
          ctxTypes := cur.ctxTypes.push normHypTy
        }
        let holes' := (sess.holes.insert curId { cur with isOpen := false, touched := true, children := #[childId] })
          |>.insert childId childEntry
        let sess' := { sess with holes := holes', focus := some childId, nextHole := childId + 1 }
        let hdr ← formatGoalItem sess' childId deltaStart
        return (sess', s!"OK [ {hdr} ]")

  -- RW eq [PosLit]
  if op == "RW" then
    if toks.size < 2 then return (sess, "FAIL E_TERM")
    let some curId := sess.focus | return (sess, "FAIL E_TERM")
    let cur := sess.holes.get! curId
    let .ok (eqSt, p1) := parseSTermAt toks 1 | return (sess, "FAIL E_TERM")
    let occIdx? ←
      if p1 == toks.size then pure none
      else if p1 + 1 == toks.size then
        match parseNatAtom toks[p1]! with
        | some k => if k >= 1 then pure (some k) else return (sess, "FAIL E_TERM")
        | none => return (sess, "FAIL E_TERM")
      else return (sess, "FAIL E_TERM")
    let ec : ElabCtx := { sid := sess.sid, lemmas := sess.lemmas, ctxFVars := cur.ctxFVars, ctxTypes := cur.ctxTypes }
    let res ← cur.mvarId.withContext do
      let .ok eqE ← elabSTerm ec eqSt | return Except.error "E_TYPE"
      let eqTy ← whnf (← inferType eqE)
      let some (alpha, lhs, rhs) := eqTy.eq? | return Except.error "E_TYPE"
      let gTy ← cur.mvarId.getType
      let gNorm ← betaIotaNorm gTy
      let lhsNorm ← betaIotaNorm lhs
      let rhsNorm ← betaIotaNorm rhs
      let resMotive ← withLocalDeclD `rw_v alpha fun vFv => do
        let (bodyWithHole, count) := (abstractPatternVisible gNorm lhsNorm vFv.fvarId! occIdx?).run 0
        let okCount := match occIdx? with
          | none => count >= 1
          | some k => count >= k
        if !okCount then return Except.error "E_UNIF"
        let motive ← mkLambdaFVars #[vFv] bodyWithHole
        let newGoalTy ← betaIotaNorm (motive.beta #[rhsNorm])
        return Except.ok (motive, newGoalTy)
      match resMotive with
      | .error e => return Except.error e
      | .ok (motive, newGoalTy) =>
        let nextMVar ← mkFreshExprMVar (some newGoalTy)
        let eqSym ← mkEqSymm eqE
        let pf ← mkEqNDRec motive nextMVar eqSym
        let pfTy ← inferType pf
        if !(← isDefEq pfTy gTy) then return Except.error "E_TYPE"
        cur.mvarId.assign pf
        return Except.ok nextMVar.mvarId!
    match res with
    | .error e => return (sess, s!"FAIL {e}")
    | .ok nextMv =>
      let childId := sess.nextHole
      let childEntry : HoleEntry := {
        mvarId := nextMv
        parent := some curId
        ctxFVars := cur.ctxFVars
        ctxTypes := cur.ctxTypes
      }
      let holes' := (sess.holes.insert curId { cur with isOpen := false, touched := true, children := #[childId] })
        |>.insert childId childEntry
      let sess' := { sess with holes := holes', focus := some childId, nextHole := childId + 1 }
      let hdr ← formatGoalItem sess' childId cur.ctxFVars.size
      return (sess', s!"OK [ {hdr} ]")

  -- QED — Real Lean 4 Kernel Certification (zero `sorry`)!
  if op == "QED" then
    if toks.size != 1 then return (sess, "FAIL E_TERM")
    if sess.focus.isSome || (findOpenDFS sess.holes 0).isSome then
      return (sess, "FAIL E_TERM")
    let some rootMv := sess.rootMVar | return (sess, "FAIL E_TERM")
    let some rootTy := sess.rootGoalTy | return (sess, "FAIL E_TERM")
    let pf ← instantiateMVars (Expr.mvar rootMv)
    if pf.hasExprMVar || pf.hasSorry then
      return (sess, "FAIL E_TERM")
    try
      let thmName := Name.mkStr3 "TraceTTUser" s!"s{sess.sid}" "QED"
      let decl := Declaration.thmDecl {
        name := thmName
        levelParams := []
        type := rootTy
        value := pf
      }
      withoutModifyingEnv (addDecl decl)
      return ({ sess with qedDone := true }, "OK")
    catch _ =>
      return (sess, "FAIL E_TYPE")

  return (sess, "FAIL E_UNSUP")


end TraceTT.Server
