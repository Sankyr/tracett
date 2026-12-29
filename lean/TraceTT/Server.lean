/-
  TraceTT v11 Persistent Lean 4 `MetaM` Worker Server (`TraceTT.Server`).
  Speaks a line-oriented stdio RPC protocol driven by `crates/tracett-core` (`KernelBackend`):
    NEW <sid>
    DROP <sid>
    SAVE <sid> <mark_id>
    RESTORE <sid> <mark_id>
    STEP <sid> <canonical v11 command>
    QUERY_GOAL <sid>
    ACCEPT_ORACLE <sid> <hole_id>
    ACCEPT_ORACLE_LEMMA <sid> <lemma_id> <prop_v11>
  Replies for STEP / RESTORE / ACCEPT_ORACLE*:
    META <focus|none> <next_hole> <ctx_len> <succeeded_01> <axioms>\t<canonical v11 reply>

  Phase 5.2 Full Track-B Coverage:
  - Spec Examples 6.2 (Or), 6.3 (Int Inv/Reach + decide + hybrid Rust Z3 O_SMT),
    6.6 (Nat induction + BACK/BAN E_UNIF + UNFOLD), 6.7 (UNFOLD L0 $2),
    and 6.9 (List Nat conditional induction + Eq noConfusion discrimination)
  - Exact monotonic `$0..$(d-1)` FVarId levels + `Meta.SavedState` O(1) rollback
  - Real Lean 4 kernel certification (`withoutModifyingEnv (addDecl decl)`) on `QED` (zero `sorry`)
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

-- ============================================================================
-- 2. Session State & Saved Rollback Snapshots
-- ============================================================================

structure HoleEntry where
  mvarId : MVarId
  parent : Option Nat
  children : Array Nat := #[]
  ctxFVars : Array FVarId := #[]
  ctxTypes : Array Expr := #[]
  isOpen : Bool := true
  touched : Bool := false
  deriving Inhabited

structure LemmaEntry where
  constName : Name
  ty : Expr
  val? : Option Expr
  decl : Declaration

structure SessionSnap where
  mctx : MetavarContext
  goalStarted : Bool
  qedDone : Bool
  rootMVar : Option MVarId
  rootGoalTy : Option Expr
  focus : Option Nat
  nextHole : Nat
  holes : Std.HashMap Nat HoleEntry
  trackedAxioms : Nat

structure SessionState where
  sid : Nat
  mctx : MetavarContext := {}
  goalStarted : Bool := false
  qedDone : Bool := false
  rootMVar : Option MVarId := none
  rootGoalTy : Option Expr := none
  focus : Option Nat := none
  nextHole : Nat := 0
  holes : Std.HashMap Nat HoleEntry := {}
  lemmas : Std.HashMap Nat LemmaEntry := {}
  lemmaOrder : Array Nat := #[]
  lemmaRev : Std.HashMap Name Nat := {}
  saved : Std.HashMap Nat SessionSnap := {}
  trackedAxioms : Nat := 0

def lemmaName (sid idx : Nat) : Name :=
  Name.mkStr3 "TraceTTUser" s!"s{sid}" s!"L{idx}"

-- ============================================================================
-- 3. Beta-Iota Normalization (Preserving User `L*` & Stdlib Macros!)
-- ============================================================================

partial def closedNatVal? (e : Expr) : Option Nat :=
  match e with
  | .lit (.natVal n) => some n
  | .const ``Nat.zero _ => some 0
  | .app (.const ``Nat.succ _) arg => (closedNatVal? arg).map (· + 1)
  | .app (.app (.app (.const ``OfNat.ofNat _) _) lit) _ => closedNatVal? lit
  | _ => none

/-- Pure β-normalization (preserves `L*`, stdlib macros, and unreduced `add`/`concat` calls for `UNFOLD` & `INTRO`). -/
partial def betaNorm (e : Expr) : MetaM Expr := do
  let e ← instantiateMVars e
  match e with
  | .app .. =>
    let fn ← betaNorm e.getAppFn
    let mut args := #[]
    for a in e.getAppArgs do
      args := args.push (← betaNorm a)
    if fn.isLambda && args.size > 0 then
      return ← betaNorm (fn.beta args)
    return mkAppN fn args
  | .lam n d b bi =>
    let d' ← betaNorm d
    withLocalDecl n bi d' fun fv => do
      let b' ← betaNorm (b.instantiate1 fv)
      mkLambdaFVars #[fv] b'
  | .forallE n d b bi =>
    let d' ← betaNorm d
    withLocalDecl n bi d' fun fv => do
      let b' ← betaNorm (b.instantiate1 fv)
      mkForallFVars #[fv] b'
  | _ => return e

/-- Reduce β-redexes and exact Section 4.7 ι-rules WITHOUT δ-unfolding user `L*`
    constants or stdlib macros (`StepRel`, `Reach`, `Inv`, `Eqv`, `Not`, `Iff`). -/
partial def betaIotaNorm (e : Expr) : MetaM Expr := do
  let e ← instantiateMVars e
  match e with
  | .app .. =>
    let fn ← betaIotaNorm e.getAppFn
    let mut args := #[]
    for a in e.getAppArgs do
      args := args.push (← betaIotaNorm a)
    let rebuilt := mkAppN fn args
    -- β-reduction
    if fn.isLambda && args.size > 0 then
      let reduced := fn.beta args
      return ← betaIotaNorm reduced
    -- Nat.add left-constructor ι-rules (Spec Section 4.7)
    if rebuilt.isAppOfArity ``TraceTT.natAdd 2 then
      let a := args[0]!
      let b := args[1]!
      if let (some ka, some kb) := (closedNatVal? a, closedNatVal? b) then
        return if ka + kb == 0 then Expr.const ``Nat.zero [] else mkNatLit (ka + kb)
      if let some 0 := closedNatVal? a then
        return b
      if a.isAppOfArity ``Nat.succ 1 then
        let inner ← betaIotaNorm (mkApp2 (Expr.const ``TraceTT.natAdd []) a.appArg! b)
        return mkApp (Expr.const ``Nat.succ []) inner
      if let some k := closedNatVal? a then
        if k > 0 then
          let mut cur := b
          for _ in [0:k] do
            cur := mkApp (Expr.const ``Nat.succ []) cur
          return cur
    -- Nat.mul left-constructor ι-rules
    if rebuilt.isAppOfArity ``TraceTT.natMul 2 then
      let a := args[0]!
      let b := args[1]!
      if let (some ka, some kb) := (closedNatVal? a, closedNatVal? b) then
        return if ka * kb == 0 then Expr.const ``Nat.zero [] else mkNatLit (ka * kb)
      if let some 0 := closedNatVal? a then
        return Expr.const ``Nat.zero []
      if a.isAppOfArity ``Nat.succ 1 then
        let inner ← betaIotaNorm (mkApp2 (Expr.const ``TraceTT.natMul []) a.appArg! b)
        return ← betaIotaNorm (mkApp2 (Expr.const ``TraceTT.natAdd []) b inner)
      if let some k := closedNatVal? a then
        if k > 0 && k <= 8 then
          let mut cur := Expr.const ``Nat.zero []
          for _ in [0:k] do
            cur := ← betaIotaNorm (mkApp2 (Expr.const ``TraceTT.natAdd []) b cur)
          return cur
    -- List.concat left-constructor ι-rules (Spec Section 4.7)
    if rebuilt.isAppOfArity ``TraceTT.listConcat 3 then
      let ty := args[0]!
      let xs := args[1]!
      let ys := args[2]!
      let lvls := fn.constLevels!
      if xs.isAppOfArity ``List.nil 1 then
        return ys
      if xs.isAppOfArity ``List.cons 3 then
        let cArgs := xs.getAppArgs
        let h := cArgs[1]!
        let t := cArgs[2]!
        let tail ← betaIotaNorm (mkApp3 (Expr.const ``TraceTT.listConcat lvls) ty t ys)
        return mkApp3 (Expr.const ``List.cons lvls) ty h tail
    -- List.len left-constructor ι-rules
    if rebuilt.isAppOfArity ``TraceTT.listLen 2 then
      let xs := args[1]!
      if xs.isAppOfArity ``List.nil 1 then
        return Expr.const ``Nat.zero []
      if xs.isAppOfArity ``List.cons 3 then
        let tail ← betaIotaNorm (mkApp2 fn args[0]! xs.getAppArgs[2]!)
        return mkApp (Expr.const ``Nat.succ []) tail
    -- List.map left-constructor ι-rules (Spec Section 4.7)
    if rebuilt.isAppOfArity ``TraceTT.listMap 4 then
      let tyA := args[0]!
      let tyB := args[1]!
      let f := args[2]!
      let xs := args[3]!
      let lvls := fn.constLevels!
      let uA := lvls[0]!
      let uB := lvls[1]!
      if xs.isAppOfArity ``List.nil 1 then
        return mkApp (Expr.const ``List.nil [uB]) tyB
      if xs.isAppOfArity ``List.cons 3 then
        let cArgs := xs.getAppArgs
        let h := cArgs[1]!
        let t := cArgs[2]!
        let fh ← betaIotaNorm (mkApp f h)
        let tail ← betaIotaNorm (mkApp4 (Expr.const ``TraceTT.listMap [uA, uB]) tyA tyB f t)
        return mkApp3 (Expr.const ``List.cons [uB]) tyB fh tail
    -- List.fold left-constructor ι-rules (Spec Section 4.7)
    if rebuilt.isAppOfArity ``TraceTT.listFold 5 then
      let tyA := args[0]!
      let tyB := args[1]!
      let f := args[2]!
      let acc := args[3]!
      let xs := args[4]!
      let lvls := fn.constLevels!
      if xs.isAppOfArity ``List.nil 1 then
        return acc
      if xs.isAppOfArity ``List.cons 3 then
        let cArgs := xs.getAppArgs
        let h := cArgs[1]!
        let t := cArgs[2]!
        let nextAcc ← betaIotaNorm (mkApp2 f acc h)
        return ← betaIotaNorm (mkApp5 (Expr.const ``TraceTT.listFold lvls) tyA tyB f nextAcc t)
    -- Bool ite ι-rules
    if rebuilt.isAppOfArity ``TraceTT.boolIte 4 then
      let c := args[1]!
      if c.isConstOf ``Bool.true then return args[2]!
      if c.isConstOf ``Bool.false then return args[3]!
    -- Bool ops ι-rules
    if rebuilt.isAppOfArity ``TraceTT.boolNot 1 then
      if args[0]!.isConstOf ``Bool.true then return Expr.const ``Bool.false []
      if args[0]!.isConstOf ``Bool.false then return Expr.const ``Bool.true []
    if rebuilt.isAppOfArity ``TraceTT.boolAnd 2 then
      if args[0]!.isConstOf ``Bool.true then return args[1]!
      if args[0]!.isConstOf ``Bool.false then return Expr.const ``Bool.false []
    if rebuilt.isAppOfArity ``TraceTT.boolOr 2 then
      if args[0]!.isConstOf ``Bool.true then return Expr.const ``Bool.true []
      if args[0]!.isConstOf ``Bool.false then return args[1]!
    -- Nat.sub ι-rules
    if rebuilt.isAppOfArity ``TraceTT.natSub 2 then
      let a := args[0]!
      let b := args[1]!
      if let (some ka, some kb) := (closedNatVal? a, closedNatVal? b) then
        let d := ka - kb
        return if d == 0 then Expr.const ``Nat.zero [] else mkNatLit d
      if let some 0 := closedNatVal? a then return Expr.const ``Nat.zero []
      if let some 0 := closedNatVal? b then return a
      if a.isAppOfArity ``Nat.succ 1 && b.isAppOfArity ``Nat.succ 1 then
        return ← betaIotaNorm (mkApp2 (Expr.const ``TraceTT.natSub []) a.appArg! b.appArg!)
    return rebuilt
  | .lam n d b bi =>
    let d' ← betaIotaNorm d
    withLocalDecl n bi d' fun fv => do
      let b' ← betaIotaNorm (b.instantiate1 fv)
      mkLambdaFVars #[fv] b'
  | .forallE n d b bi =>
    let d' ← betaIotaNorm d
    withLocalDecl n bi d' fun fv => do
      let b' ← betaIotaNorm (b.instantiate1 fv)
      mkForallFVars #[fv] b'
  | _ => return e

-- ============================================================================
-- 4. Elaborator: Canonical v11 STerm → Lean Expr (MetaM)
-- ============================================================================

structure SpawnedHole where
  id : Nat
  mvarId : MVarId
  ctxFVars : Array FVarId
  ctxTypes : Array Expr
  deltaStart : Nat

structure HoleSpawnState where
  nextHole : Nat
  spawned : Array SpawnedHole := #[]

structure ElabCtx where
  sid : Nat
  lemmas : Std.HashMap Nat LemmaEntry
  ctxFVars : Array FVarId
  ctxTypes : Array Expr := #[]
  locFVars : Array FVarId := #[] -- index 0 = outermost, last = ^0
  locTypes : Array Expr := #[]
  holeRef? : Option (IO.Ref HoleSpawnState) := none

def getLocFVar (ec : ElabCtx) (idx : Nat) : Except String FVarId :=
  if idx < ec.locFVars.size then
    .ok ec.locFVars[ec.locFVars.size - 1 - idx]!
  else
    .error "E_TYPE"

/-- Check whether `e` contains any free variable from `fvs`. -/
def containsAnyFVar (e : Expr) (fvs : Array FVarId) : Bool :=
  (e.find? fun sub =>
    match sub with
    | .fvar fv => fvs.contains fv
    | _ => false).isSome

partial def elabSTerm (ec : ElabCtx) (st : STerm) (expected? : Option Expr := none) : MetaM (Except String Expr) := do
  match st with
  | .atom s =>
    if s == "Prop" then return .ok (Expr.sort Level.zero)
    if s == "Nat" then return .ok (Expr.const ``Nat [])
    if s == "Int" then return .ok (Expr.const ``Int [])
    if s == "Bool" then return .ok (Expr.const ``Bool [])
    if s == "true" then return .ok (Expr.const ``Bool.true [])
    if s == "false" then return .ok (Expr.const ``Bool.false [])
    if s == "Bot" then return .ok (Expr.const ``False [])
    if s == "Top" then return .ok (Expr.const ``True [])
    if s == "Unit" then return .ok (Expr.const ``PUnit [Level.succ Level.zero])
    if s == "unit" then return .ok (Expr.const ``True.intro [])
    if s == "refl" then
      let some exp := expected? | return .error "E_TYPE"
      let expW ← whnf exp
      match expW.eq? with
      | some (_, lhs, rhs) =>
        if ← isDefEq lhs rhs then
          let pf ← mkEqRefl lhs
          return .ok pf
        else
          return .error "E_UNIF"
      | none => return .error "E_TYPE"
    if s == "decide" then
      let some exp := expected? | return .error "E_TYPE"
      let expNorm ← betaIotaNorm exp
      -- `decide` is independent of context hypotheses: reject free context vars
      if containsAnyFVar expNorm (ec.ctxFVars ++ ec.locFVars) then
        return .error "E_UNSUP"
      let decTy := mkApp (Expr.const ``Decidable []) expNorm
      match ← synthInstance? decTy with
      | none => return .error "E_UNSUP"
      | some inst =>
        let decVal := mkApp2 (Expr.const ``Decidable.decide []) expNorm inst
        let red ← whnf decVal
        if red.isConstOf ``Bool.true then
          let pf ← mkAppOptM ``of_decide_eq_true #[some expNorm, some inst, some (← mkEqRefl (Expr.const ``Bool.true []))]
          return .ok pf
        else if red.isConstOf ``Bool.false then
          return .error "E_CONF"
        else
          return .error "E_UNSUP"
    if let some hid := parsePrefixedIdx "?" s then
      let some ref := ec.holeRef? | return .error "E_TERM"
      let some exp := expected? | return .error "E_UNIF"
      let st ← ref.get
      if hid != st.nextHole then
        return .error "E_TERM"
      let expNorm ← betaIotaNorm exp
      let mv ← mkFreshExprMVar (some expNorm)
      let sp : SpawnedHole := {
        id := hid
        mvarId := mv.mvarId!
        ctxFVars := ec.ctxFVars ++ ec.locFVars
        ctxTypes := ec.ctxTypes ++ ec.locTypes
        deltaStart := ec.ctxFVars.size
      }
      ref.set { nextHole := hid + 1, spawned := st.spawned.push sp }
      return .ok mv
    if let some n := parseNatAtom s then
      return .ok (if n == 0 then Expr.const ``Nat.zero [] else Expr.lit (.natVal n))
    if let some k := parsePrefixedIdx "^" s then
      match getLocFVar ec k with
      | .ok fv => return .ok (Expr.fvar fv)
      | .error e => return .error e
    if let some j := parsePrefixedIdx "$" s then
      if j < ec.ctxFVars.size then
        return .ok (Expr.fvar ec.ctxFVars[j]!)
      else
        return .error "E_TYPE"
    if let some l := parsePrefixedIdx "L" s then
      match ec.lemmas.get? l with
      | some lem => return .ok (Expr.const lem.constName [])
      | none => return .error "E_TYPE"
    return .error "E_TERM"

  | .list items =>
    if items.isEmpty then return .error "E_TERM"
    let head := items[0]!
    match head with
    | .atom h =>
      -- (Type u)
      if h == "Type" && items.size == 2 then
        match items[1]! with
        | .atom uStr =>
          match parseNatAtom uStr with
          | some u =>
            if u > 14 then return .error "E_UNSUP"
            return .ok (Expr.sort (Level.succ (Level.ofNat u)))
          | none => return .error "E_TERM"
        | _ => return .error "E_TERM"

      -- (int n) / (int <-hex>)
      if h == "int" && items.size == 2 then
        match items[1]! with
        | .atom zStr =>
          match parseSignedAtom zStr with
          | some (Int.ofNat n) =>
            let natE := if n == 0 then Expr.const ``Nat.zero [] else Expr.lit (.natVal n)
            return .ok (mkApp (Expr.const ``Int.ofNat []) natE)
          | some (Int.negSucc k) =>
            let natE := if k == 0 then Expr.const ``Nat.zero [] else Expr.lit (.natVal k)
            return .ok (mkApp (Expr.const ``Int.negSucc []) natE)
          | none => return .error "E_TERM"
        | _ => return .error "E_TERM"

      -- (ipos n), (ineg n)
      if h == "ipos" && items.size == 2 then
        let .ok n ← elabSTerm ec items[1]! (some (Expr.const ``Nat [])) | return .error "E_TYPE"
        return .ok (mkApp (Expr.const ``Int.ofNat []) n)
      if h == "ineg" && items.size == 2 then
        let .ok n ← elabSTerm ec items[1]! (some (Expr.const ``Nat [])) | return .error "E_TYPE"
        return .ok (mkApp (Expr.const ``Int.negSucc []) n)

      -- (-> A B) non-binding arrow (does NOT push onto locFVars!)
      if h == "->" && items.size == 3 then
        let .ok dom ← elabSTerm ec items[1]! | return .error "E_TYPE"
        let .ok cod ← elabSTerm ec items[2]! | return .error "E_TYPE"
        return .ok (← mkArrow dom cod)

      -- (pi A B) dependent binder
      if h == "pi" && items.size == 3 then
        let .ok dom ← elabSTerm ec items[1]! | return .error "E_TYPE"
        let res ← withLocalDeclD `x dom fun fv => do
          let ec' := { ec with locFVars := ec.locFVars.push fv.fvarId!, locTypes := ec.locTypes.push dom }
          let .ok cod ← elabSTerm ec' items[2]! | return Except.error "E_TYPE"
          return Except.ok (← mkForallFVars #[fv] cod)
        return res

      -- (lam A body)
      if h == "lam" && items.size == 3 then
        let .ok dom ← elabSTerm ec items[1]! | return .error "E_TYPE"
        let expBody? ← match expected? with
          | some exp =>
            let expW ← whnf exp
            match expW with
            | .forallE _ _ b _ => pure (some b)
            | _ => pure none
          | none => pure none
        let res ← withLocalDeclD `x dom fun fv => do
          let ec' := { ec with locFVars := ec.locFVars.push fv.fvarId!, locTypes := ec.locTypes.push dom }
          let bodyExp? := expBody?.map fun b => b.instantiate1 fv
          let .ok body ← elabSTerm ec' items[2]! bodyExp? | return Except.error "E_TYPE"
          return Except.ok (← mkLambdaFVars #[fv] body)
        return res

      -- (ex A P)
      if h == "ex" && items.size == 3 then
        let .ok dom ← elabSTerm ec items[1]! | return .error "E_TYPE"
        let res ← withLocalDeclD `x dom fun fv => do
          let ec' := { ec with locFVars := ec.locFVars.push fv.fvarId!, locTypes := ec.locTypes.push dom }
          let .ok body ← elabSTerm ec' items[2]! (some (Expr.sort Level.zero)) | return Except.error "E_TYPE"
          let pred ← mkLambdaFVars #[fv] body
          return Except.ok (← mkAppM ``Exists #[pred])
        return res

      -- (sig A B)
      if h == "sig" && items.size == 3 then
        let .ok dom ← elabSTerm ec items[1]! | return .error "E_TYPE"
        let res ← withLocalDeclD `x dom fun fv => do
          let ec' := { ec with locFVars := ec.locFVars.push fv.fvarId!, locTypes := ec.locTypes.push dom }
          let .ok body ← elabSTerm ec' items[2]! | return Except.error "E_TYPE"
          let pred ← mkLambdaFVars #[fv] body
          return Except.ok (← mkAppM ``PSigma #[pred])
        return res

      -- (succ x)
      if h == "succ" && items.size == 2 then
        let .ok x ← elabSTerm ec items[1]! (some (Expr.const ``Nat [])) | return .error "E_TYPE"
        return .ok (mkApp (Expr.const ``Nat.succ []) x)

      -- (List A)
      if h == "List" && items.size == 2 then
        let .ok a ← elabSTerm ec items[1]! | return .error "E_TYPE"
        return .ok (← mkAppM ``List #[a])

      -- (nil A)
      if h == "nil" && items.size == 2 then
        match items[1]! with
        | .atom "_" =>
          let some exp := expected? | return .error "E_TYPE"
          let expW ← whnf exp
          if expW.isAppOfArity ``List 1 then
            return .ok (← mkAppOptM ``List.nil #[some expW.appArg!])
          else return .error "E_TYPE"
        | aSt =>
          let .ok a ← elabSTerm ec aSt | return .error "E_TYPE"
          return .ok (← mkAppOptM ``List.nil #[some a])

      -- (cons x xs)
      if h == "cons" && items.size == 3 then
        let .ok x ← elabSTerm ec items[1]! | return .error "E_TYPE"
        let .ok xs ← elabSTerm ec items[2]! | return .error "E_TYPE"
        return .ok (← mkAppM ``List.cons #[x, xs])

      -- (len xs)
      if h == "len" && items.size == 2 then
        let .ok xs ← elabSTerm ec items[1]! | return .error "E_TYPE"
        return .ok (← mkAppM ``TraceTT.listLen #[xs])

      -- (Eq T lhs rhs)
      if h == "Eq" && items.size == 4 then
        match items[1]! with
        | .atom "_" =>
          match ← elabSTerm ec items[2]! with
          | .ok lhs =>
            let lhsTy ← inferType lhs
            let .ok rhs ← elabSTerm ec items[3]! (some lhsTy) | return .error "E_TYPE"
            return .ok (← mkEq lhs rhs)
          | .error _ =>
            let .ok rhs ← elabSTerm ec items[3]! | return .error "E_TYPE"
            let rhsTy ← inferType rhs
            let .ok lhs ← elabSTerm ec items[2]! (some rhsTy) | return .error "E_TYPE"
            return .ok (← mkEq lhs rhs)
        | tSt =>
          let .ok t ← elabSTerm ec tSt | return .error "E_TYPE"
          let .ok lhs ← elabSTerm ec items[2]! (some t) | return .error "E_TYPE"
          let lhsTy ← inferType lhs
          if !(← isDefEq lhsTy t) then return .error "E_TYPE"
          let .ok rhs ← elabSTerm ec items[3]! (some t) | return .error "E_TYPE"
          let rhsTy ← inferType rhs
          if !(← isDefEq rhsTy t) then return .error "E_TYPE"
          return .ok (← mkEq lhs rhs)

      -- (sym eq), (trans eq1 eq2), (cong f eq)
      if h == "sym" && items.size == 2 then
        let .ok eq ← elabSTerm ec items[1]! | return .error "E_TYPE"
        return .ok (← mkEqSymm eq)
      if h == "trans" && items.size == 3 then
        let .ok eq1 ← elabSTerm ec items[1]! | return .error "E_TYPE"
        let .ok eq2 ← elabSTerm ec items[2]! | return .error "E_TYPE"
        return .ok (← mkEqTrans eq1 eq2)
      if h == "cong" && items.size == 3 then
        let .ok f ← elabSTerm ec items[1]! | return .error "E_TYPE"
        let .ok eq ← elabSTerm ec items[2]! | return .error "E_TYPE"
        return .ok (← mkCongrArg f eq)

      -- (StepRel S)
      if h == "StepRel" && items.size == 2 then
        let .ok sTy ← elabSTerm ec items[1]! | return .error "E_TYPE"
        return .ok (← mkAppM ``TraceTT.StepRel #[sTy])

      -- (Reach S R s0 s)
      if h == "Reach" && items.size == 5 then
        let .ok rE ← elabSTerm ec items[2]! | return .error "E_TYPE"
        let rTy ← whnf (← inferType rE)
        let sTy ← match items[1]! with
          | .atom "_" =>
            match rTy with
            | .forallE _ dom _ _ => pure dom
            | _ => return .error "E_TYPE"
          | sSt =>
            let .ok s ← elabSTerm ec sSt | return .error "E_TYPE"
            pure s
        let .ok s0E ← elabSTerm ec items[3]! (some sTy) | return .error "E_TYPE"
        let .ok sE ← elabSTerm ec items[4]! (some sTy) | return .error "E_TYPE"
        return .ok (← mkAppOptM ``TraceTT.Reach #[some sTy, some rE, some s0E, some sE])

      -- (Inv S R s0 P)
      if h == "Inv" && items.size == 5 then
        let .ok rE ← elabSTerm ec items[2]! | return .error "E_TYPE"
        let rTy ← whnf (← inferType rE)
        let sTy ← match items[1]! with
          | .atom "_" =>
            match rTy with
            | .forallE _ dom _ _ => pure dom
            | _ => return .error "E_TYPE"
          | sSt =>
            let .ok s ← elabSTerm ec sSt | return .error "E_TYPE"
            pure s
        let .ok s0E ← elabSTerm ec items[3]! (some sTy) | return .error "E_TYPE"
        let pExp ← mkArrow sTy (Expr.sort Level.zero)
        let .ok pE ← elabSTerm ec items[4]! (some pExp) | return .error "E_TYPE"
        return .ok (← mkAppOptM ``TraceTT.Inv #[some sTy, some rE, some s0E, some pE])

      -- (Le a b), (Lt a b)
      if h == "Le" && items.size == 3 then
        let .ok a ← elabSTerm ec items[1]! | return .error "E_TYPE"
        let tyA ← whnf (← inferType a)
        let .ok b ← elabSTerm ec items[2]! (some tyA) | return .error "E_TYPE"
        if tyA.isConstOf ``Int then
          return .ok (mkApp2 (Expr.const ``Int.le []) a b)
        else if tyA.isConstOf ``Nat then
          return .ok (mkApp2 (Expr.const ``Nat.le []) a b)
        else return .error "E_TYPE"

      if h == "Lt" && items.size == 3 then
        let .ok a ← elabSTerm ec items[1]! | return .error "E_TYPE"
        let tyA ← whnf (← inferType a)
        let .ok b ← elabSTerm ec items[2]! (some tyA) | return .error "E_TYPE"
        if tyA.isConstOf ``Int then
          return .ok (mkApp2 (Expr.const ``Int.lt []) a b)
        else if tyA.isConstOf ``Nat then
          return .ok (mkApp2 (Expr.const ``Nat.lt []) a b)
        else return .error "E_TYPE"

      -- (Or P Q), (And P Q), (Not P), (Iff P Q), (inl x), (inr x), (pair a b), (absurd A h), (dne h)
      if h == "Or" && items.size == 3 then
        let .ok p ← elabSTerm ec items[1]! | return .error "E_TYPE"
        let .ok q ← elabSTerm ec items[2]! | return .error "E_TYPE"
        return .ok (mkApp2 (Expr.const ``Or []) p q)
      if h == "And" && items.size == 3 then
        let .ok p ← elabSTerm ec items[1]! | return .error "E_TYPE"
        let .ok q ← elabSTerm ec items[2]! | return .error "E_TYPE"
        return .ok (mkApp2 (Expr.const ``And []) p q)
      if h == "Not" && items.size == 2 then
        let .ok p ← elabSTerm ec items[1]! | return .error "E_TYPE"
        return .ok (mkApp (Expr.const ``Not []) p)
      if h == "Iff" && items.size == 3 then
        let .ok p ← elabSTerm ec items[1]! | return .error "E_TYPE"
        let .ok q ← elabSTerm ec items[2]! | return .error "E_TYPE"
        return .ok (mkApp2 (Expr.const ``TraceTT.iffProp []) p q)
      if h == "inl" && items.size == 2 then
        let some exp := expected? | return .error "E_TYPE"
        let expW ← whnf exp
        if expW.isAppOfArity ``Or 2 then
          let p := expW.appFn!.appArg!
          let q := expW.appArg!
          let .ok hp ← elabSTerm ec items[1]! (some p) | return .error "E_TYPE"
          return .ok (mkApp3 (Expr.const ``Or.inl []) p q hp)
        else return .error "E_TYPE"
      if h == "inr" && items.size == 2 then
        let some exp := expected? | return .error "E_TYPE"
        let expW ← whnf exp
        if expW.isAppOfArity ``Or 2 then
          let p := expW.appFn!.appArg!
          let q := expW.appArg!
          let .ok hq ← elabSTerm ec items[1]! (some q) | return .error "E_TYPE"
          return .ok (mkApp3 (Expr.const ``Or.inr []) p q hq)
        else return .error "E_TYPE"
      if h == "pair" && items.size == 3 then
        let some exp := expected? | return .error "E_TYPE"
        let expW ← whnf exp
        if expW.isAppOfArity ``And 2 then
          let p := expW.appFn!.appArg!
          let q := expW.appArg!
          let .ok hp ← elabSTerm ec items[1]! (some p) | return .error "E_TYPE"
          let .ok hq ← elabSTerm ec items[2]! (some q) | return .error "E_TYPE"
          return .ok (mkApp4 (Expr.const ``And.intro []) p q hp hq)
        else if expW.isAppOfArity ``Exists 2 then
          let aTy := expW.appFn!.appArg!
          let pred := expW.appArg!
          let .ok w ← elabSTerm ec items[1]! (some aTy) | return .error "E_TYPE"
          let pW ← betaIotaNorm (mkApp pred w)
          let .ok hw ← elabSTerm ec items[2]! (some pW) | return .error "E_TYPE"
          return .ok (← mkAppOptM ``Exists.intro #[some aTy, some pred, some w, some hw])
        else if expW.isAppOfArity ``PSigma 2 then
          let aTy := expW.appFn!.appArg!
          let pred := expW.appArg!
          let .ok w ← elabSTerm ec items[1]! (some aTy) | return .error "E_TYPE"
          let pW ← betaIotaNorm (mkApp pred w)
          let .ok hw ← elabSTerm ec items[2]! (some pW) | return .error "E_TYPE"
          return .ok (← mkAppOptM ``PSigma.mk #[some aTy, some pred, some w, some hw])
        else return .error "E_TYPE"
      if h == "fst" && items.size == 2 then
        let .ok p ← elabSTerm ec items[1]! | return .error "E_TYPE"
        let pTy ← whnf (← inferType p)
        if pTy.isAppOfArity ``And 2 then
          return .ok (← mkAppM ``And.left #[p])
        else if pTy.isAppOfArity ``PSigma 2 then
          return .ok (← mkAppM ``PSigma.fst #[p])
        else return .error "E_TYPE"
      if h == "snd" && items.size == 2 then
        let .ok p ← elabSTerm ec items[1]! | return .error "E_TYPE"
        let pTy ← whnf (← inferType p)
        if pTy.isAppOfArity ``And 2 then
          return .ok (← mkAppM ``And.right #[p])
        else if pTy.isAppOfArity ``PSigma 2 then
          return .ok (← mkAppM ``PSigma.snd #[p])
        else return .error "E_TYPE"
      if h == "absurd" && items.size == 3 then
        let .ok hf ← elabSTerm ec items[2]! (some (Expr.const ``False [])) | return .error "E_TYPE"
        let targetTy ← match items[1]! with
          | .atom "_" =>
            let some exp := expected? | return .error "E_TYPE"
            pure exp
          | aSt =>
            let .ok a ← elabSTerm ec aSt | return .error "E_TYPE"
            pure a
        return .ok (← mkAppOptM ``False.elim #[some targetTy, some hf])
      if h == "dne" && items.size == 2 then
        let some exp := expected? | return .error "E_TYPE"
        if !(← isProp exp) then return .error "E_TYPE"
        let nnExp ← mkArrow (← mkArrow exp (Expr.const ``False [])) (Expr.const ``False [])
        let .ok hnn ← elabSTerm ec items[1]! (some nnExp) | return .error "E_TYPE"
        return .ok (mkApp2 (Expr.const ``TraceTT.dne []) exp hnn)

      -- Overloaded binary arithmetic / list ops
      if h == "add" && items.size == 3 then
        let .ok a ← elabSTerm ec items[1]! | return .error "E_TYPE"
        let tyA ← whnf (← inferType a)
        let .ok b ← elabSTerm ec items[2]! (some tyA) | return .error "E_TYPE"
        if tyA.isConstOf ``Nat then
          return .ok (mkApp2 (Expr.const ``TraceTT.natAdd []) a b)
        else if tyA.isConstOf ``Int then
          return .ok (mkApp2 (Expr.const ``Int.add []) a b)
        else return .error "E_TYPE"

      if h == "sub" && items.size == 3 then
        let .ok a ← elabSTerm ec items[1]! | return .error "E_TYPE"
        let tyA ← whnf (← inferType a)
        let .ok b ← elabSTerm ec items[2]! (some tyA) | return .error "E_TYPE"
        if tyA.isConstOf ``Nat then
          return .ok (mkApp2 (Expr.const ``TraceTT.natSub []) a b)
        else if tyA.isConstOf ``Int then
          return .ok (mkApp2 (Expr.const ``Int.sub []) a b)
        else return .error "E_TYPE"

      if h == "mul" && items.size == 3 then
        let .ok a ← elabSTerm ec items[1]! | return .error "E_TYPE"
        let tyA ← whnf (← inferType a)
        let .ok b ← elabSTerm ec items[2]! (some tyA) | return .error "E_TYPE"
        if tyA.isConstOf ``Nat then
          return .ok (mkApp2 (Expr.const ``TraceTT.natMul []) a b)
        else if tyA.isConstOf ``Int then
          return .ok (mkApp2 (Expr.const ``Int.mul []) a b)
        else return .error "E_TYPE"

      if h == "concat" && items.size == 3 then
        let .ok a ← elabSTerm ec items[1]! | return .error "E_TYPE"
        let tyA ← whnf (← inferType a)
        let .ok b ← elabSTerm ec items[2]! (some tyA) | return .error "E_TYPE"
        if tyA.isAppOfArity ``List 1 then
          return .ok (← mkAppM ``TraceTT.listConcat #[a, b])
        else return .error "E_TYPE"

      -- List higher-order & collection ops: map, fold, get, set, zip, slice
      if h == "map" && items.size == 3 then
        let .ok f ← elabSTerm ec items[1]! | return .error "E_TYPE"
        let .ok xs ← elabSTerm ec items[2]! | return .error "E_TYPE"
        return .ok (← mkAppM ``TraceTT.listMap #[f, xs])
      if h == "fold" && items.size == 4 then
        let .ok f ← elabSTerm ec items[1]! | return .error "E_TYPE"
        let .ok init ← elabSTerm ec items[2]! | return .error "E_TYPE"
        let .ok xs ← elabSTerm ec items[3]! | return .error "E_TYPE"
        return .ok (← mkAppM ``TraceTT.listFold #[f, init, xs])
      if h == "get" && items.size == 4 then
        let .ok xs ← elabSTerm ec items[1]! | return .error "E_TYPE"
        let .ok idx ← elabSTerm ec items[2]! (some (Expr.const ``Nat [])) | return .error "E_TYPE"
        let .ok dflt ← elabSTerm ec items[3]! | return .error "E_TYPE"
        return .ok (← mkAppM ``TraceTT.listGet #[xs, idx, dflt])
      if h == "set" && items.size == 4 then
        let .ok xs ← elabSTerm ec items[1]! | return .error "E_TYPE"
        let .ok idx ← elabSTerm ec items[2]! (some (Expr.const ``Nat [])) | return .error "E_TYPE"
        let .ok val ← elabSTerm ec items[3]! | return .error "E_TYPE"
        return .ok (← mkAppM ``TraceTT.listSet #[xs, idx, val])
      if h == "zip" && items.size == 3 then
        let .ok xs ← elabSTerm ec items[1]! | return .error "E_TYPE"
        let .ok ys ← elabSTerm ec items[2]! | return .error "E_TYPE"
        return .ok (← mkAppM ``TraceTT.listZip #[xs, ys])
      if h == "slice" && items.size == 4 then
        let .ok xs ← elabSTerm ec items[1]! | return .error "E_TYPE"
        let .ok lo ← elabSTerm ec items[2]! (some (Expr.const ``Nat [])) | return .error "E_TYPE"
        let .ok hi ← elabSTerm ec items[3]! (some (Expr.const ``Nat [])) | return .error "E_TYPE"
        return .ok (← mkAppM ``TraceTT.listSlice #[xs, lo, hi])

      -- (Eqv A B f g)
      if h == "Eqv" && items.size == 5 then
        let .ok f ← elabSTerm ec items[3]! | return .error "E_TYPE"
        let fTy ← whnf (← inferType f)
        let .forallE _ aTy bTy _ := fTy | return .error "E_TYPE"
        let .ok g ← elabSTerm ec items[4]! (some fTy) | return .error "E_TYPE"
        return .ok (← mkAppOptM ``TraceTT.Eqv #[some aTy, some bTy, some f, some g])

      -- (ite c t e)
      if h == "ite" && items.size == 4 then
        let .ok c ← elabSTerm ec items[1]! (some (Expr.const ``Bool [])) | return .error "E_TYPE"
        let .ok t ← elabSTerm ec items[2]! expected? | return .error "E_TYPE"
        let tTy ← inferType t
        let .ok e ← elabSTerm ec items[3]! (some tTy) | return .error "E_TYPE"
        return .ok (← mkAppOptM ``TraceTT.boolIte #[some tTy, some c, some t, some e])

      -- (let T val body)
      if h == "let" && items.size == 4 then
        let .ok ty ← elabSTerm ec items[1]! | return .error "E_TYPE"
        let .ok val ← elabSTerm ec items[2]! (some ty) | return .error "E_TYPE"
        let res ← withLetDecl `x ty val fun fv => do
          let ec' := { ec with locFVars := ec.locFVars.push fv.fvarId!, locTypes := ec.locTypes.push ty }
          let .ok body ← elabSTerm ec' items[3]! expected? | return Except.error "E_TYPE"
          return Except.ok (← mkLetFVars #[fv] body)
        return res

      -- Bool ops, Nat/Int div/mod, ltb/leb/eqb
      if h == "bnot" && items.size == 2 then
        let .ok x ← elabSTerm ec items[1]! (some (Expr.const ``Bool [])) | return .error "E_TYPE"
        return .ok (mkApp (Expr.const ``TraceTT.boolNot []) x)
      if h == "band" && items.size == 3 then
        let .ok a ← elabSTerm ec items[1]! (some (Expr.const ``Bool [])) | return .error "E_TYPE"
        let .ok b ← elabSTerm ec items[2]! (some (Expr.const ``Bool [])) | return .error "E_TYPE"
        return .ok (mkApp2 (Expr.const ``TraceTT.boolAnd []) a b)
      if h == "bor" && items.size == 3 then
        let .ok a ← elabSTerm ec items[1]! (some (Expr.const ``Bool [])) | return .error "E_TYPE"
        let .ok b ← elabSTerm ec items[2]! (some (Expr.const ``Bool [])) | return .error "E_TYPE"
        return .ok (mkApp2 (Expr.const ``TraceTT.boolOr []) a b)
      if h == "bxor" && items.size == 3 then
        let .ok a ← elabSTerm ec items[1]! (some (Expr.const ``Bool [])) | return .error "E_TYPE"
        let .ok b ← elabSTerm ec items[2]! (some (Expr.const ``Bool [])) | return .error "E_TYPE"
        return .ok (mkApp2 (Expr.const ``TraceTT.boolXor []) a b)
      if h == "div" && items.size == 3 then
        let .ok a ← elabSTerm ec items[1]! | return .error "E_TYPE"
        let tyA ← whnf (← inferType a)
        let .ok b ← elabSTerm ec items[2]! (some tyA) | return .error "E_TYPE"
        if tyA.isConstOf ``Nat then return .ok (mkApp2 (Expr.const ``TraceTT.natDiv []) a b)
        else if tyA.isConstOf ``Int then return .ok (mkApp2 (Expr.const ``TraceTT.intDiv []) a b)
        else return .error "E_TYPE"
      if h == "mod" && items.size == 3 then
        let .ok a ← elabSTerm ec items[1]! | return .error "E_TYPE"
        let tyA ← whnf (← inferType a)
        let .ok b ← elabSTerm ec items[2]! (some tyA) | return .error "E_TYPE"
        if tyA.isConstOf ``Nat then return .ok (mkApp2 (Expr.const ``TraceTT.natMod []) a b)
        else if tyA.isConstOf ``Int then return .ok (mkApp2 (Expr.const ``TraceTT.intMod []) a b)
        else return .error "E_TYPE"
      if h == "ltb" && items.size == 3 then
        let .ok a ← elabSTerm ec items[1]! (some (Expr.const ``Nat [])) | return .error "E_TYPE"
        let .ok b ← elabSTerm ec items[2]! (some (Expr.const ``Nat [])) | return .error "E_TYPE"
        return .ok (mkApp2 (Expr.const ``TraceTT.natLtb []) a b)
      if h == "leb" && items.size == 3 then
        let .ok a ← elabSTerm ec items[1]! (some (Expr.const ``Nat [])) | return .error "E_TYPE"
        let .ok b ← elabSTerm ec items[2]! (some (Expr.const ``Nat [])) | return .error "E_TYPE"
        return .ok (mkApp2 (Expr.const ``TraceTT.natLeb []) a b)
      if h == "eqb" && items.size == 3 then
        let .ok a ← elabSTerm ec items[1]! | return .error "E_TYPE"
        let tyA ← whnf (← inferType a)
        let .ok b ← elabSTerm ec items[2]! (some tyA) | return .error "E_TYPE"
        if tyA.isConstOf ``Nat then return .ok (mkApp2 (Expr.const ``TraceTT.natEqb []) a b)
        else if tyA.isConstOf ``Bool then return .ok (mkApp2 (Expr.const ``TraceTT.boolEqb []) a b)
        else return .error "E_TYPE"

      -- (subst P eq pf): left-to-right Eq transport (Spec Section 4.6)
      if h == "subst" && items.size == 4 then
        let .ok p ← elabSTerm ec items[1]! | return .error "E_TYPE"
        let .ok eqE ← elabSTerm ec items[2]! | return .error "E_TYPE"
        let eqTy ← whnf (← inferType eqE)
        let some (_, lhs, _) := eqTy.eq? | return .error "E_TYPE"
        let pfExp ← betaIotaNorm (p.beta #[lhs])
        let .ok pf ← elabSTerm ec items[3]! (some pfExp) | return .error "E_TYPE"
        return .ok (← mkEqNDRec p pf eqE)

      -- (elim motive scrutinee cases...) — Spec Section 4.6 exact signatures
      if h == "elim" && items.size >= 4 then
        let .ok motive ← elabSTerm ec items[1]! | return .error "E_TYPE"
        let .ok scrut ← elabSTerm ec items[2]! | return .error "E_TYPE"
        let scrutTy ← whnf (← inferType scrut)
        -- Nat (2 cases: c_zero, c_succ)
        if scrutTy.isConstOf ``Nat && items.size == 5 then
          let gLevel ← getLevel (motive.beta #[scrut])
          let cZeroExp ← betaIotaNorm (motive.beta #[Expr.const ``Nat.zero []])
          let cSuccExp ← withLocalDeclD `n (Expr.const ``Nat []) fun nE => do
            let ihTy := motive.beta #[nE]
            let sTy := motive.beta #[mkApp (Expr.const ``Nat.succ []) nE]
            mkForallFVars #[nE] (← mkArrow ihTy sTy)
          let .ok cZero ← elabSTerm ec items[3]! (some cZeroExp) | return .error "E_TYPE"
          let .ok cSucc ← elabSTerm ec items[4]! (some cSuccExp) | return .error "E_TYPE"
          return .ok (mkApp4 (Expr.const ``Nat.rec [gLevel]) motive cZero cSucc scrut)
        -- List A (2 cases: c_nil, c_cons)
        if scrutTy.isAppOfArity ``List 1 && items.size == 5 then
          let elemTy := scrutTy.appArg!
          let nilE ← mkAppOptM ``List.nil #[some elemTy]
          let cNilExp ← betaIotaNorm (motive.beta #[nilE])
          let listTy ← mkAppM ``List #[elemTy]
          let cConsExp ← withLocalDeclD `hd elemTy fun hE => do
            withLocalDeclD `tl listTy fun tE => do
              let ihTy := motive.beta #[tE]
              let consE ← mkAppM ``List.cons #[hE, tE]
              let sTy := motive.beta #[consE]
              mkForallFVars #[hE, tE] (← mkArrow ihTy sTy)
          let .ok cNil ← elabSTerm ec items[3]! (some cNilExp) | return .error "E_TYPE"
          let .ok cCons ← elabSTerm ec items[4]! (some cConsExp) | return .error "E_TYPE"
          return .ok (← mkAppOptM ``List.rec #[some elemTy, some motive, some cNil, some cCons, some scrut])
        -- Bool (2 cases: Spec order is c_true FIRST, c_false SECOND; Lean Bool.rec is false, true)
        if scrutTy.isConstOf ``Bool && items.size == 5 then
          let gLevel ← getLevel (motive.beta #[scrut])
          let cTrueExp ← betaIotaNorm (motive.beta #[Expr.const ``Bool.true []])
          let cFalseExp ← betaIotaNorm (motive.beta #[Expr.const ``Bool.false []])
          let .ok cTrue ← elabSTerm ec items[3]! (some cTrueExp) | return .error "E_TYPE"
          let .ok cFalse ← elabSTerm ec items[4]! (some cFalseExp) | return .error "E_TYPE"
          return .ok (mkApp4 (Expr.const ``Bool.rec [gLevel]) motive cFalse cTrue scrut)
        -- Int (2 cases: c_pos, c_neg)
        if scrutTy.isConstOf ``Int && items.size == 5 then
          let gLevel ← getLevel (motive.beta #[scrut])
          let cPosExp ← withLocalDeclD `n (Expr.const ``Nat []) fun nE => do
            mkForallFVars #[nE] (motive.beta #[mkApp (Expr.const ``Int.ofNat []) nE])
          let cNegExp ← withLocalDeclD `n (Expr.const ``Nat []) fun nE => do
            mkForallFVars #[nE] (motive.beta #[mkApp (Expr.const ``Int.negSucc []) nE])
          let .ok cPos ← elabSTerm ec items[3]! (some cPosExp) | return .error "E_TYPE"
          let .ok cNeg ← elabSTerm ec items[4]! (some cNegExp) | return .error "E_TYPE"
          return .ok (mkApp4 (Expr.const ``Int.rec [gLevel]) motive cPos cNeg scrut)
        -- Or P Q (Prop-only, 2 cases: c_inl, c_inr)
        if scrutTy.isAppOfArity ``Or 2 && items.size == 5 then
          let retTy := motive.beta #[scrut]
          if !(← isProp retTy) then return .error "E_TYPE"
          let p := scrutTy.appFn!.appArg!
          let q := scrutTy.appArg!
          let cInlExp ← withLocalDeclD `hp p fun hp => do
            mkForallFVars #[hp] (motive.beta #[mkApp3 (Expr.const ``Or.inl []) p q hp])
          let cInrExp ← withLocalDeclD `hq q fun hq => do
            mkForallFVars #[hq] (motive.beta #[mkApp3 (Expr.const ``Or.inr []) p q hq])
          let .ok cInl ← elabSTerm ec items[3]! (some cInlExp) | return .error "E_TYPE"
          let .ok cInr ← elabSTerm ec items[4]! (some cInrExp) | return .error "E_TYPE"
          return .ok (mkApp6 (Expr.const ``Or.rec []) p q motive cInl cInr scrut)
        -- Exists A P (Prop-only, 1 case: c_ex)
        if scrutTy.isAppOfArity ``Exists 2 && items.size == 4 then
          let retTy := motive.beta #[scrut]
          if !(← isProp retTy) then return .error "E_TYPE"
          let aTy := scrutTy.appFn!.appArg!
          let pred := scrutTy.appArg!
          let cExExp ← withLocalDeclD `w aTy fun wE => do
            let pw ← betaIotaNorm (mkApp pred wE)
            withLocalDeclD `hw pw fun hwE => do
              let pairE ← mkAppOptM ``Exists.intro #[some aTy, some pred, some wE, some hwE]
              mkForallFVars #[wE, hwE] (motive.beta #[pairE])
          let .ok cEx ← elabSTerm ec items[3]! (some cExExp) | return .error "E_TYPE"
          return .ok (← mkAppOptM ``Exists.rec #[some aTy, some pred, some motive, some cEx, some scrut])
        return .error "E_TYPE"

      -- General function application `(f a1 ... ak)` with bidirectional expected-type propagation & strict arg typecheck!
      let .ok fn ← elabSTerm ec head | return .error "E_TYPE"
      let mut cur := fn
      let mut fnTy ← inferType fn
      for idx in [1:items.size] do
        let fnTyW ← whnf fnTy
        let .forallE _ dom body _ := fnTyW | return .error "E_TYPE"
        let argRes ← elabSTerm ec items[idx]! (some dom)
        match argRes with
        | .error e => return .error e
        | .ok arg =>
          let argTy ← inferType arg
          if !(← isDefEq argTy dom) then return .error "E_TYPE"
          cur := mkApp cur arg
          fnTy := body.instantiate1 arg
      return .ok cur

    | _ =>
      let .ok fn ← elabSTerm ec head | return .error "E_TYPE"
      let mut cur := fn
      let mut fnTy ← inferType fn
      for idx in [1:items.size] do
        let fnTyW ← whnf fnTy
        let .forallE _ dom body _ := fnTyW | return .error "E_TYPE"
        let argRes ← elabSTerm ec items[idx]! (some dom)
        match argRes with
        | .error e => return .error e
        | .ok arg =>
          let argTy ← inferType arg
          if !(← isDefEq argTy dom) then return .error "E_TYPE"
          cur := mkApp cur arg
          fnTy := body.instantiate1 arg
      return .ok cur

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
    let pf := mkApp (Expr.const ``TraceTT.smtAxiom []) gTy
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
    value := mkApp (Expr.const ``TraceTT.smtAxiom []) propE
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

-- ============================================================================
-- 10. Persistent Multi-Session Stdio RPC Loop
-- ============================================================================

def fmtMetaReply (sess : SessionState) (reply : String) : String :=
  let fStr := match sess.focus with
    | some f => s!"{f}"
    | none => "none"
  let ctxLen := match sess.focus with
    | some f => (sess.holes.get? f).map (fun (h : HoleEntry) => h.ctxFVars.size) |>.getD 0
    | none => 0
  let succ := if sess.qedDone then 1 else 0
  s!"META {fStr} {sess.nextHole} {ctxLen} {succ} {sess.trackedAxioms}\t{reply}"

def runServer : MetaM Unit := do
  let stdin ← IO.getStdin
  let stdout ← IO.getStdout
  let mut sessions : Std.HashMap Nat SessionState := {}
  while true do
    let line ← stdin.getLine
    if line.isEmpty then
      break
    let trimmed := line.trimAscii.toString
    if trimmed.isEmpty then
      continue
    let parts := trimmed.splitOn " "
    let verb := parts[0]!
    if verb == "NEW" && parts.length >= 2 then
      let sid := parts[1]!.toNat!
      sessions := sessions.insert sid { sid := sid, mctx := {} }
      stdout.putStrLn "OK"
      stdout.flush
    else if verb == "DROP" && parts.length >= 2 then
      let sid := parts[1]!.toNat!
      sessions := sessions.erase sid
      stdout.putStrLn "OK"
      stdout.flush
    else if verb == "SAVE" && parts.length >= 3 then
      let sid := parts[1]!.toNat!
      let mid := parts[2]!.toNat!
      match sessions.get? sid with
      | some sess =>
        let snap : SessionSnap := {
          mctx := sess.mctx
          goalStarted := sess.goalStarted
          qedDone := sess.qedDone
          rootMVar := sess.rootMVar
          rootGoalTy := sess.rootGoalTy
          focus := sess.focus
          nextHole := sess.nextHole
          holes := sess.holes
          trackedAxioms := sess.trackedAxioms
        }
        sessions := sessions.insert sid { sess with saved := sess.saved.insert mid snap }
        stdout.putStrLn "OK"
        stdout.flush
      | none =>
        stdout.putStrLn "ERR unknown_session"
        stdout.flush
    else if verb == "RESTORE" && parts.length >= 3 then
      let sid := parts[1]!.toNat!
      let mid := parts[2]!.toNat!
      match sessions.get? sid with
      | some sess =>
        match sess.saved.get? mid with
        | some snap =>
          let sess' := {
            sess with
            mctx := snap.mctx
            goalStarted := snap.goalStarted
            qedDone := snap.qedDone
            rootMVar := snap.rootMVar
            rootGoalTy := snap.rootGoalTy
            focus := snap.focus
            nextHole := snap.nextHole
            holes := snap.holes
            trackedAxioms := snap.trackedAxioms
          }
          sessions := sessions.insert sid sess'
          stdout.putStrLn (fmtMetaReply sess' "OK")
          stdout.flush
        | none =>
          stdout.putStrLn "ERR unknown_mark"
          stdout.flush
      | none =>
        stdout.putStrLn "ERR unknown_session"
        stdout.flush
    else if verb == "QUERY_GOAL" && parts.length >= 2 then
      let sid := parts[1]!.toNat!
      match sessions.get? sid with
      | some sess =>
        setMCtx sess.mctx
        let out ← withCurrHeartbeats do try execQueryGoal sess catch _ => pure "ERR query_failed"
        stdout.putStrLn out
        stdout.flush
      | none =>
        stdout.putStrLn "ERR unknown_session"
        stdout.flush
    else if verb == "ACCEPT_ORACLE" && parts.length >= 3 then
      let sid := parts[1]!.toNat!
      let hid := parts[2]!.toNat!
      match sessions.get? sid with
      | some sess =>
        setMCtx sess.mctx
        let (sess', reply) ← withCurrHeartbeats do try execAcceptOracle sess hid catch _ => pure (sess, "FAIL E_TYPE")
        let sess'' := { sess' with mctx := ← getMCtx }
        sessions := sessions.insert sid sess''
        stdout.putStrLn (fmtMetaReply sess'' reply)
        stdout.flush
      | none =>
        stdout.putStrLn "ERR unknown_session"
        stdout.flush
    else if verb == "ACCEPT_ORACLE_LEMMA" && parts.length >= 4 then
      let sid := parts[1]!.toNat!
      let lid := parts[2]!.toNat!
      let propStr := String.intercalate " " (parts.drop 3)
      match sessions.get? sid with
      | some sess =>
        setMCtx sess.mctx
        let (sess', reply) ← withCurrHeartbeats do try execAcceptOracleLemma sess lid propStr catch _ => pure (sess, "FAIL E_TYPE")
        let sess'' := { sess' with mctx := ← getMCtx }
        sessions := sessions.insert sid sess''
        stdout.putStrLn (fmtMetaReply sess'' reply)
        stdout.flush
      | none =>
        stdout.putStrLn "ERR unknown_session"
        stdout.flush
    else if verb == "STEP" && parts.length >= 3 then
      let sid := parts[1]!.toNat!
      let cmdStr := String.intercalate " " (parts.drop 2)
      match sessions.get? sid with
      | some sess =>
        setMCtx sess.mctx
        let (sess', reply) ← withCurrHeartbeats do try execStep sess cmdStr catch _ => pure (sess, "FAIL E_TYPE")
        let sess'' := { sess' with mctx := ← getMCtx }
        sessions := sessions.insert sid sess''
        stdout.putStrLn (fmtMetaReply sess'' reply)
        stdout.flush
      | none =>
        stdout.putStrLn "ERR unknown_session"
        stdout.flush
    else
      stdout.putStrLn "ERR bad_rpc"
      stdout.flush

end TraceTT.Server

unsafe def main : IO Unit := do
  enableInitializersExecution
  initSearchPath (← findSysroot)
  let env ← importModules #[{ module := `TraceTT.Prelude }] {} (loadExts := true)
  let coreCtx : Core.Context := {
    fileName := "<tracett-lean>"
    fileMap := default
    maxRecDepth := 10000
    maxHeartbeats := 2000000
  }
  let coreState : Core.State := { env := env }
  let _ ← (TraceTT.Server.runServer.run' {} {}).toIO coreCtx coreState
