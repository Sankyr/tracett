/-
  TraceTT v11 Surface-to-Lean Elaborator & Beta-Iota Normalization (`TraceTT.Elaborate`).
-/

import Lean
import TraceTT.Prelude
import TraceTT.Codec

open Lean Meta

namespace TraceTT.Server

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

/-- Verify `inferType e` is definitionally equal to `expected`, returning `.error "E_TYPE"` on mismatch. -/
def verifyExprType (e expected : Expr) : MetaM (Except String Expr) := do
  let ty ← inferType e
  if ← isDefEq ty expected then
    return .ok e
  else
    return .error "E_TYPE"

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
        let .ok n ← verifyExprType n (Expr.const ``Nat []) | return .error "E_TYPE"
        return .ok (mkApp (Expr.const ``Int.ofNat []) n)
      if h == "ineg" && items.size == 2 then
        let .ok n ← elabSTerm ec items[1]! (some (Expr.const ``Nat [])) | return .error "E_TYPE"
        let .ok n ← verifyExprType n (Expr.const ``Nat []) | return .error "E_TYPE"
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
        let .ok x ← verifyExprType x (Expr.const ``Nat []) | return .error "E_TYPE"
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
        let xTy ← inferType x
        let listTy ← mkAppM ``List #[xTy]
        let .ok xs ← elabSTerm ec items[2]! (some listTy) | return .error "E_TYPE"
        let .ok xs ← verifyExprType xs listTy | return .error "E_TYPE"
        return .ok (← mkAppOptM ``List.cons #[some xTy, some x, some xs])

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
            let .ok rhs ← verifyExprType rhs lhsTy | return .error "E_TYPE"
            return .ok (← mkEq lhs rhs)
          | .error _ =>
            let .ok rhs ← elabSTerm ec items[3]! | return .error "E_TYPE"
            let rhsTy ← inferType rhs
            let .ok lhs ← elabSTerm ec items[2]! (some rhsTy) | return .error "E_TYPE"
            let .ok lhs ← verifyExprType lhs rhsTy | return .error "E_TYPE"
            return .ok (← mkEq lhs rhs)
        | tSt =>
          let .ok t ← elabSTerm ec tSt | return .error "E_TYPE"
          let .ok lhs ← elabSTerm ec items[2]! (some t) | return .error "E_TYPE"
          let .ok lhs ← verifyExprType lhs t | return .error "E_TYPE"
          let .ok rhs ← elabSTerm ec items[3]! (some t) | return .error "E_TYPE"
          let .ok rhs ← verifyExprType rhs t | return .error "E_TYPE"
          return .ok (← mkEq lhs rhs)

      -- (sym eq), (trans eq1 eq2), (cong f eq)
      if h == "sym" && items.size == 2 then
        let .ok eq ← elabSTerm ec items[1]! | return .error "E_TYPE"
        try return .ok (← mkEqSymm eq) catch _ => return .error "E_TYPE"
      if h == "trans" && items.size == 3 then
        let .ok eq1 ← elabSTerm ec items[1]! | return .error "E_TYPE"
        let .ok eq2 ← elabSTerm ec items[2]! | return .error "E_TYPE"
        try return .ok (← mkEqTrans eq1 eq2) catch _ => return .error "E_TYPE"
      if h == "cong" && items.size == 3 then
        let .ok f ← elabSTerm ec items[1]! | return .error "E_TYPE"
        let .ok eq ← elabSTerm ec items[2]! | return .error "E_TYPE"
        try return .ok (← mkCongrArg f eq) catch _ => return .error "E_TYPE"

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
          let .ok hp ← verifyExprType hp p | return .error "E_TYPE"
          return .ok (mkApp3 (Expr.const ``Or.inl []) p q hp)
        else return .error "E_TYPE"
      if h == "inr" && items.size == 2 then
        let some exp := expected? | return .error "E_TYPE"
        let expW ← whnf exp
        if expW.isAppOfArity ``Or 2 then
          let p := expW.appFn!.appArg!
          let q := expW.appArg!
          let .ok hq ← elabSTerm ec items[1]! (some q) | return .error "E_TYPE"
          let .ok hq ← verifyExprType hq q | return .error "E_TYPE"
          return .ok (mkApp3 (Expr.const ``Or.inr []) p q hq)
        else return .error "E_TYPE"
      if h == "pair" && items.size == 3 then
        let some exp := expected? | return .error "E_TYPE"
        let expW ← whnf exp
        if expW.isAppOfArity ``And 2 then
          let p := expW.appFn!.appArg!
          let q := expW.appArg!
          let .ok hp ← elabSTerm ec items[1]! (some p) | return .error "E_TYPE"
          let .ok hp ← verifyExprType hp p | return .error "E_TYPE"
          let .ok hq ← elabSTerm ec items[2]! (some q) | return .error "E_TYPE"
          let .ok hq ← verifyExprType hq q | return .error "E_TYPE"
          return .ok (mkApp4 (Expr.const ``And.intro []) p q hp hq)
        else if expW.isAppOfArity ``Exists 2 then
          let aTy := expW.appFn!.appArg!
          let pred := expW.appArg!
          let .ok w ← elabSTerm ec items[1]! (some aTy) | return .error "E_TYPE"
          let .ok w ← verifyExprType w aTy | return .error "E_TYPE"
          let pW ← betaIotaNorm (mkApp pred w)
          let .ok hw ← elabSTerm ec items[2]! (some pW) | return .error "E_TYPE"
          let .ok hw ← verifyExprType hw pW | return .error "E_TYPE"
          return .ok (← mkAppOptM ``Exists.intro #[some aTy, some pred, some w, some hw])
        else if expW.isAppOfArity ``PSigma 2 then
          let aTy := expW.appFn!.appArg!
          let pred := expW.appArg!
          let .ok w ← elabSTerm ec items[1]! (some aTy) | return .error "E_TYPE"
          let .ok w ← verifyExprType w aTy | return .error "E_TYPE"
          let pW ← betaIotaNorm (mkApp pred w)
          let .ok hw ← elabSTerm ec items[2]! (some pW) | return .error "E_TYPE"
          let .ok hw ← verifyExprType hw pW | return .error "E_TYPE"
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
        let .ok hf ← verifyExprType hf (Expr.const ``False []) | return .error "E_TYPE"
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
        let .ok hnn ← verifyExprType hnn nnExp | return .error "E_TYPE"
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
        let .ok pf ← verifyExprType pf pfExp | return .error "E_TYPE"
        try return .ok (← mkEqNDRec p pf eqE) catch _ => return .error "E_TYPE"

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
          let .ok cZero ← verifyExprType cZero cZeroExp | return .error "E_TYPE"
          let .ok cSucc ← elabSTerm ec items[4]! (some cSuccExp) | return .error "E_TYPE"
          let .ok cSucc ← verifyExprType cSucc cSuccExp | return .error "E_TYPE"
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
          let .ok cNil ← verifyExprType cNil cNilExp | return .error "E_TYPE"
          let .ok cCons ← elabSTerm ec items[4]! (some cConsExp) | return .error "E_TYPE"
          let .ok cCons ← verifyExprType cCons cConsExp | return .error "E_TYPE"
          return .ok (← mkAppOptM ``List.rec #[some elemTy, some motive, some cNil, some cCons, some scrut])
        -- Bool (2 cases: Spec order is c_true FIRST, c_false SECOND; Lean Bool.rec is false, true)
        if scrutTy.isConstOf ``Bool && items.size == 5 then
          let gLevel ← getLevel (motive.beta #[scrut])
          let cTrueExp ← betaIotaNorm (motive.beta #[Expr.const ``Bool.true []])
          let cFalseExp ← betaIotaNorm (motive.beta #[Expr.const ``Bool.false []])
          let .ok cTrue ← elabSTerm ec items[3]! (some cTrueExp) | return .error "E_TYPE"
          let .ok cTrue ← verifyExprType cTrue cTrueExp | return .error "E_TYPE"
          let .ok cFalse ← elabSTerm ec items[4]! (some cFalseExp) | return .error "E_TYPE"
          let .ok cFalse ← verifyExprType cFalse cFalseExp | return .error "E_TYPE"
          return .ok (mkApp4 (Expr.const ``Bool.rec [gLevel]) motive cFalse cTrue scrut)
        -- Int (2 cases: c_pos, c_neg)
        if scrutTy.isConstOf ``Int && items.size == 5 then
          let gLevel ← getLevel (motive.beta #[scrut])
          let cPosExp ← withLocalDeclD `n (Expr.const ``Nat []) fun nE => do
            mkForallFVars #[nE] (motive.beta #[mkApp (Expr.const ``Int.ofNat []) nE])
          let cNegExp ← withLocalDeclD `n (Expr.const ``Nat []) fun nE => do
            mkForallFVars #[nE] (motive.beta #[mkApp (Expr.const ``Int.negSucc []) nE])
          let .ok cPos ← elabSTerm ec items[3]! (some cPosExp) | return .error "E_TYPE"
          let .ok cPos ← verifyExprType cPos cPosExp | return .error "E_TYPE"
          let .ok cNeg ← elabSTerm ec items[4]! (some cNegExp) | return .error "E_TYPE"
          let .ok cNeg ← verifyExprType cNeg cNegExp | return .error "E_TYPE"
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
          let .ok cInl ← verifyExprType cInl cInlExp | return .error "E_TYPE"
          let .ok cInr ← elabSTerm ec items[4]! (some cInrExp) | return .error "E_TYPE"
          let .ok cInr ← verifyExprType cInr cInrExp | return .error "E_TYPE"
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
          let .ok cEx ← verifyExprType cEx cExExp | return .error "E_TYPE"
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


end TraceTT.Server
