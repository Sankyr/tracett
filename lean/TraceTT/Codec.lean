/-
  TraceTT v11 Canonical S-Expression Codec & Lean Expr Printer (`TraceTT.Codec`).
-/

import Lean
import TraceTT.Prelude

open Lean Meta

namespace TraceTT.Server

-- ============================================================================
-- 1. Minimal Canonical v11 Surface AST & S-Expression Parser
-- ============================================================================

inductive STerm where
  | atom (s : String)
  | list (items : Array STerm)
  deriving Inhabited, Repr

partial def lexV11 (s : String) : Array String := Id.run do
  let chars := s.toList
  let mut out : Array String := #[]
  let mut cur : List Char := []
  let mut inAngle := false
  let mut i := 0
  let arr := chars.toArray
  let flush (c : List Char) (o : Array String) : Array String :=
    if c.isEmpty then o else o.push (String.ofList c.reverse)
  while i < arr.size do
    let ch := arr[i]!
    if inAngle then
      cur := ch :: cur
      if ch == '>' then
        out := flush cur out
        cur := []
        inAngle := false
      i := i + 1
    else if ch == '<' then
      out := flush cur out
      cur := [ch]
      inAngle := true
      i := i + 1
    else if ch.isWhitespace then
      out := flush cur out
      cur := []
      i := i + 1
    else if ch == '(' || ch == ')' || ch == '[' || ch == ']' || ch == ';' then
      out := flush cur out
      cur := []
      out := out.push (String.singleton ch)
      i := i + 1
    else if ch == ':' && i + 1 < arr.size && arr[i + 1]! == '=' then
      out := flush cur out
      cur := []
      out := out.push ":="
      i := i + 2
    else if ch == ':' then
      out := flush cur out
      cur := []
      out := out.push ":"
      i := i + 1
    else
      cur := ch :: cur
      i := i + 1
  out := flush cur out
  return out

partial def parseSTermAt (toks : Array String) (pos : Nat) : Except String (STerm × Nat) := do
  if pos >= toks.size then
    throw "E_TERM"
  let t := toks[pos]!
  if t == "(" then
    let mut items : Array STerm := #[]
    let mut p := pos + 1
    while p < toks.size && toks[p]! != ")" do
      let (item, p') ← parseSTermAt toks p
      items := items.push item
      p := p'
    if p >= toks.size || toks[p]! != ")" then
      throw "E_TERM"
    return (.list items, p + 1)
  else if t == ")" then
    throw "E_TERM"
  else
    return (.atom t, pos + 1)

def parseHexDigits (hex : String) : Option Nat :=
  if hex.isEmpty then none
  else
    hex.foldl (fun acc ch => do
      let a ← acc
      let d ←
        if '0' ≤ ch && ch ≤ '9' then some (ch.toNat - '0'.toNat)
        else if 'A' ≤ ch && ch ≤ 'F' then some (10 + ch.toNat - 'A'.toNat)
        else none
      some (a * 16 + d)) (some 0)

def parseNatAtom (s : String) : Option Nat :=
  if s.startsWith "N" then
    (s.drop 1).toString.toNat?
  else if s.startsWith "<" && s.endsWith ">" then
    let hex := ((s.drop 1).dropEnd 1).toString
    parseHexDigits hex
  else
    none

def parseSignedAtom (s : String) : Option Int :=
  if s.startsWith "<-" && s.endsWith ">" then
    let hex := ((s.drop 2).dropEnd 1).toString
    (parseHexDigits hex).bind fun mag =>
      if mag == 0 then none else some (Int.negSucc (mag - 1))
  else
    (parseNatAtom s).map Int.ofNat

def parsePrefixedIdx (pfx : String) (s : String) : Option Nat :=
  if s.startsWith (pfx ++ "+") then
    parseNatAtom (s.drop (pfx.length + 1)).toString
  else if s.startsWith pfx then
    (s.drop pfx.length).toString.toNat?
  else
    none

def fmtHexUpper (n : Nat) : String := Id.run do
  let digits := "0123456789ABCDEF".toList.toArray
  let mut k := n
  let mut acc : List Char := []
  if k == 0 then return "0"
  while k > 0 do
    acc := digits[k % 16]! :: acc
    k := k / 16
  return String.ofList acc

def fmtNatV11 (n : Nat) : String :=
  if n ≤ 15 then s!"N{n}"
  else "<" ++ fmtHexUpper n ++ ">"

def fmtIntV11 (z : Int) : String :=
  match z with
  | Int.ofNat n => s!"(int {fmtNatV11 n})"
  | Int.negSucc k => s!"(int <-{fmtHexUpper (k + 1)}>)"

def fmtAddrV11 (pfx : String) (idx : Nat) : String :=
  if idx ≤ 15 then s!"{pfx}{idx}"
  else s!"{pfx}+{fmtNatV11 idx}"

def fmtLocV11 (idx : Nat) : String :=
  if idx ≤ 7 then s!"^{idx}"
  else s!"^+{fmtNatV11 idx}"


partial def closedNatVal? (e : Expr) : Option Nat :=
  match e with
  | .lit (.natVal n) => some n
  | .const ``Nat.zero _ => some 0
  | .app (.const ``Nat.succ _) arg => (closedNatVal? arg).map (· + 1)
  | .app (.app (.app (.const ``OfNat.ofNat _) _) lit) _ => closedNatVal? lit
  | _ => none

/-- Pure β-normalization (preserves `L*`, stdlib macros, and unreduced `add`/`concat` calls for `UNFOLD` & `INTRO`). -/

-- ============================================================================
-- 5. Canonical Printer: Lean Expr → Canonical v11 Surface Text
-- ============================================================================

structure PrintCtx where
  lemmaRev : Std.HashMap Name Nat
  ctxFVars : Array FVarId
  locFVars : Array FVarId := #[]
  expandStepRel : Bool := false

partial def isSimpleInferredType (e : Expr) : Bool :=
  e.isConstOf ``Nat || e.isConstOf ``Int || e.isConstOf ``Bool || e == Expr.sort Level.zero
    || e.isFVar || (e.isAppOfArity ``List 1 && isSimpleInferredType e.appArg!)

partial def printExprV11 (pc : PrintCtx) (e : Expr) : MetaM String := do
  let e ← instantiateMVars e
  if let some n := closedNatVal? e then
    return fmtNatV11 n
  match e with
  | .sort .zero => return "Prop"
  | .sort (.succ u) =>
    let rec lvlNum : Level → Nat
      | .zero => 0
      | .succ l => lvlNum l + 1
      | _ => 0
    return s!"(Type {fmtNatV11 (lvlNum u)})"
  | .const n _ =>
    if let some lid := pc.lemmaRev.get? n then
      return fmtAddrV11 "L" lid
    if n == ``Nat then return "Nat"
    if n == ``Int then return "Int"
    if n == ``Bool then return "Bool"
    if n == ``Bool.true then return "true"
    if n == ``Bool.false then return "false"
    if n == ``False then return "Bot"
    if n == ``True then return "Top"
    if n == ``True.intro then return "unit"
    return n.toString
  | .fvar fv =>
    for revIdx in [0:pc.locFVars.size] do
      let idx := pc.locFVars.size - 1 - revIdx
      if pc.locFVars[idx]! == fv then
        return fmtLocV11 revIdx
    for j in [0:pc.ctxFVars.size] do
      if pc.ctxFVars[j]! == fv then
        return fmtAddrV11 "$" j
    return "$?"
  | .forallE name dom body bi =>
    let domS ← printExprV11 pc dom
    if !body.hasLooseBVars then
      let codS ← printExprV11 pc body
      return s!"(-> {domS} {codS})"
    else
      withLocalDecl name bi dom fun fv => do
        let bodyInst := body.instantiate1 fv
        let codS ← printExprV11 { pc with locFVars := pc.locFVars.push fv.fvarId! } bodyInst
        return s!"(pi {domS} {codS})"
  | .lam name dom body bi =>
    let domS ← printExprV11 pc dom
    withLocalDecl name bi dom fun fv => do
      let bodyInst := body.instantiate1 fv
      let bodyS ← printExprV11 { pc with locFVars := pc.locFVars.push fv.fvarId! } bodyInst
      return s!"(lam {domS} {bodyS})"
  | .app .. =>
    -- Int literals & constructors
    if e.isAppOfArity ``Int.ofNat 1 then
      if let some n := closedNatVal? e.appArg! then
        return fmtIntV11 (Int.ofNat n)
      return s!"(ipos {← printExprV11 pc e.appArg!})"
    if e.isAppOfArity ``Int.negSucc 1 then
      if let some k := closedNatVal? e.appArg! then
        return fmtIntV11 (Int.negSucc k)
      return s!"(ineg {← printExprV11 pc e.appArg!})"
    -- Equality
    if e.isAppOfArity ``Eq 3 then
      let args := e.getAppArgs
      let ty := args[0]!
      let lhs := args[1]!
      let rhs := args[2]!
      let tyS ← if isSimpleInferredType ty then pure "_" else printExprV11 pc ty
      return s!"(Eq {tyS} {← printExprV11 pc lhs} {← printExprV11 pc rhs})"
    -- State-space macros (Spec Section 5.4, Example 6.3)
    if e.isAppOfArity ``TraceTT.StepRel 1 then
      let sS ← printExprV11 pc e.appArg!
      if pc.expandStepRel then
        return s!"(-> {sS} (-> {sS} Prop))"
      return s!"(StepRel {sS})"
    if e.isAppOfArity ``TraceTT.Reach 4 then
      let args := e.getAppArgs
      let tyS ← if isSimpleInferredType args[0]! then pure "_" else printExprV11 pc args[0]!
      return s!"(Reach {tyS} {← printExprV11 pc args[1]!} {← printExprV11 pc args[2]!} {← printExprV11 pc args[3]!})"
    if e.isAppOfArity ``TraceTT.Inv 4 then
      let args := e.getAppArgs
      let tyS ← if isSimpleInferredType args[0]! then pure "_" else printExprV11 pc args[0]!
      return s!"(Inv {tyS} {← printExprV11 pc args[1]!} {← printExprV11 pc args[2]!} {← printExprV11 pc args[3]!})"
    -- Orders
    if e.isAppOfArity ``Int.le 2 || e.isAppOfArity ``Nat.le 2 then
      let args := e.getAppArgs
      return s!"(Le {← printExprV11 pc args[0]!} {← printExprV11 pc args[1]!})"
    if e.isAppOfArity ``Int.lt 2 || e.isAppOfArity ``Nat.lt 2 then
      let args := e.getAppArgs
      return s!"(Lt {← printExprV11 pc args[0]!} {← printExprV11 pc args[1]!})"
    if e.isAppOfArity ``LE.le 4 then
      let args := e.getAppArgs
      return s!"(Le {← printExprV11 pc args[2]!} {← printExprV11 pc args[3]!})"
    if e.isAppOfArity ``LT.lt 4 then
      let args := e.getAppArgs
      return s!"(Lt {← printExprV11 pc args[2]!} {← printExprV11 pc args[3]!})"
    -- Arithmetic & List ops
    if e.isAppOfArity ``Nat.succ 1 then
      return s!"(succ {← printExprV11 pc e.appArg!})"
    if e.isAppOfArity ``TraceTT.natAdd 2 || e.isAppOfArity ``Int.add 2 then
      let args := e.getAppArgs
      return s!"(add {← printExprV11 pc args[0]!} {← printExprV11 pc args[1]!})"
    if e.isAppOfArity ``TraceTT.natSub 2 || e.isAppOfArity ``Int.sub 2 then
      let args := e.getAppArgs
      return s!"(sub {← printExprV11 pc args[0]!} {← printExprV11 pc args[1]!})"
    if e.isAppOfArity ``TraceTT.natMul 2 || e.isAppOfArity ``Int.mul 2 then
      let args := e.getAppArgs
      return s!"(mul {← printExprV11 pc args[0]!} {← printExprV11 pc args[1]!})"
    if e.isAppOfArity ``TraceTT.listConcat 3 then
      let args := e.getAppArgs
      return s!"(concat {← printExprV11 pc args[1]!} {← printExprV11 pc args[2]!})"
    if e.isAppOfArity ``TraceTT.listLen 2 then
      let args := e.getAppArgs
      return s!"(len {← printExprV11 pc args[1]!})"
    if e.isAppOfArity ``TraceTT.listMap 4 then
      let args := e.getAppArgs
      return s!"(map {← printExprV11 pc args[2]!} {← printExprV11 pc args[3]!})"
    if e.isAppOfArity ``TraceTT.listFold 5 then
      let args := e.getAppArgs
      return s!"(fold {← printExprV11 pc args[2]!} {← printExprV11 pc args[3]!} {← printExprV11 pc args[4]!})"
    if e.isAppOfArity ``TraceTT.listGet 4 then
      let args := e.getAppArgs
      return s!"(get {← printExprV11 pc args[1]!} {← printExprV11 pc args[2]!} {← printExprV11 pc args[3]!})"
    if e.isAppOfArity ``TraceTT.listSet 4 then
      let args := e.getAppArgs
      return s!"(set {← printExprV11 pc args[1]!} {← printExprV11 pc args[2]!} {← printExprV11 pc args[3]!})"
    if e.isAppOfArity ``TraceTT.listZip 4 then
      let args := e.getAppArgs
      return s!"(zip {← printExprV11 pc args[2]!} {← printExprV11 pc args[3]!})"
    if e.isAppOfArity ``TraceTT.listSlice 4 then
      let args := e.getAppArgs
      return s!"(slice {← printExprV11 pc args[1]!} {← printExprV11 pc args[2]!} {← printExprV11 pc args[3]!})"
    if e.isAppOfArity ``TraceTT.Eqv 4 then
      let args := e.getAppArgs
      let aS ← if isSimpleInferredType args[0]! then pure "_" else printExprV11 pc args[0]!
      let bS ← if isSimpleInferredType args[1]! then pure "_" else printExprV11 pc args[1]!
      return s!"(Eqv {aS} {bS} {← printExprV11 pc args[2]!} {← printExprV11 pc args[3]!})"
    if e.isAppOfArity ``TraceTT.boolIte 4 then
      let args := e.getAppArgs
      return s!"(ite {← printExprV11 pc args[1]!} {← printExprV11 pc args[2]!} {← printExprV11 pc args[3]!})"
    if e.isAppOfArity ``TraceTT.boolNot 1 then
      return s!"(bnot {← printExprV11 pc e.appArg!})"
    if e.isAppOfArity ``TraceTT.boolAnd 2 then
      let args := e.getAppArgs
      return s!"(band {← printExprV11 pc args[0]!} {← printExprV11 pc args[1]!})"
    if e.isAppOfArity ``TraceTT.boolOr 2 then
      let args := e.getAppArgs
      return s!"(bor {← printExprV11 pc args[0]!} {← printExprV11 pc args[1]!})"
    if e.isAppOfArity ``TraceTT.boolXor 2 then
      let args := e.getAppArgs
      return s!"(bxor {← printExprV11 pc args[0]!} {← printExprV11 pc args[1]!})"
    if e.isAppOfArity ``TraceTT.natDiv 2 || e.isAppOfArity ``TraceTT.intDiv 2 then
      let args := e.getAppArgs
      return s!"(div {← printExprV11 pc args[0]!} {← printExprV11 pc args[1]!})"
    if e.isAppOfArity ``TraceTT.natMod 2 || e.isAppOfArity ``TraceTT.intMod 2 then
      let args := e.getAppArgs
      return s!"(mod {← printExprV11 pc args[0]!} {← printExprV11 pc args[1]!})"
    if e.isAppOfArity ``TraceTT.natLtb 2 then
      let args := e.getAppArgs
      return s!"(ltb {← printExprV11 pc args[0]!} {← printExprV11 pc args[1]!})"
    if e.isAppOfArity ``TraceTT.natLeb 2 then
      let args := e.getAppArgs
      return s!"(leb {← printExprV11 pc args[0]!} {← printExprV11 pc args[1]!})"
    if e.isAppOfArity ``TraceTT.natEqb 2 || e.isAppOfArity ``TraceTT.boolEqb 2 then
      let args := e.getAppArgs
      return s!"(eqb {← printExprV11 pc args[0]!} {← printExprV11 pc args[1]!})"
    if e.isAppOfArity ``List 1 then
      return s!"(List {← printExprV11 pc e.appArg!})"
    if e.isAppOfArity ``List.nil 1 then
      return s!"(nil {← printExprV11 pc e.appArg!})"
    if e.isAppOfArity ``List.cons 3 then
      let args := e.getAppArgs
      return s!"(cons {← printExprV11 pc args[1]!} {← printExprV11 pc args[2]!})"
    -- Logic & Pairs
    if e.isAppOfArity ``Or 2 then
      let args := e.getAppArgs
      return s!"(Or {← printExprV11 pc args[0]!} {← printExprV11 pc args[1]!})"
    if e.isAppOfArity ``And 2 then
      let args := e.getAppArgs
      return s!"(And {← printExprV11 pc args[0]!} {← printExprV11 pc args[1]!})"
    if e.isAppOfArity ``Not 1 then
      return s!"(Not {← printExprV11 pc e.appArg!})"
    if e.isAppOfArity ``Iff 2 || e.isAppOfArity ``TraceTT.iffProp 2 then
      let args := e.getAppArgs
      return s!"(Iff {← printExprV11 pc args[0]!} {← printExprV11 pc args[1]!})"
    if e.isAppOfArity ``Exists 2 then
      let args := e.getAppArgs
      let domS ← printExprV11 pc args[0]!
      let bodyS ← match args[1]! with
        | .lam n d b bi =>
          withLocalDecl n bi d fun fv =>
            printExprV11 { pc with locFVars := pc.locFVars.push fv.fvarId! } (b.instantiate1 fv)
        | pred =>
          withLocalDeclD `x args[0]! fun fv =>
            printExprV11 { pc with locFVars := pc.locFVars.push fv.fvarId! } (mkApp pred fv)
      return s!"(ex {domS} {bodyS})"
    if e.isAppOfArity ``PSigma 2 then
      let args := e.getAppArgs
      let domS ← printExprV11 pc args[0]!
      let bodyS ← match args[1]! with
        | .lam n d b bi =>
          withLocalDecl n bi d fun fv =>
            printExprV11 { pc with locFVars := pc.locFVars.push fv.fvarId! } (b.instantiate1 fv)
        | pred =>
          withLocalDeclD `x args[0]! fun fv =>
            printExprV11 { pc with locFVars := pc.locFVars.push fv.fvarId! } (mkApp pred fv)
      return s!"(sig {domS} {bodyS})"
    if e.isAppOfArity ``PSigma.mk 4 || e.isAppOfArity ``And.intro 4 then
      let args := e.getAppArgs
      return s!"(pair {← printExprV11 pc args[2]!} {← printExprV11 pc args[3]!})"
    if e.isAppOfArity ``PSigma.fst 3 || e.isAppOfArity ``And.left 3 then
      let args := e.getAppArgs
      return s!"(fst {← printExprV11 pc args[2]!})"
    if e.isAppOfArity ``PSigma.snd 3 || e.isAppOfArity ``And.right 3 then
      let args := e.getAppArgs
      return s!"(snd {← printExprV11 pc args[2]!})"
    let fn := e.getAppFn
    let args := e.getAppArgs
    let fnS ← printExprV11 pc fn
    let mut parts := #[fnS]
    for a in args do
      parts := parts.push (← printExprV11 pc a)
    return "(" ++ String.intercalate " " parts.toList ++ ")"
  | _ => return "_"


end TraceTT.Server
