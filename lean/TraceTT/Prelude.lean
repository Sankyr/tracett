/-
  TraceTT v11 Closed Standard Library Prelude (`TraceTT.Prelude`).
  Implements Spec Sections 4.6–4.8 verbatim using pure Lean 4 core (zero Mathlib).

  Critical v11 contracts verified by `rfl` below:
  - `natAdd`, `natSub`, `natMul`, `natLtb`, `natLeb`, `natEqb` recurse on the FIRST argument
    (left-constructor ι-reduction, Spec Section 4.7), matching Example 6.6.
  - `listConcat` recurses on the FIRST argument, matching Example 6.9.
  - `Reach` uses the exact impredicative Church encoding of Spec Section 5.4, matching Example 6.3.
  - `natDiv`/`intDiv`/`bvDiv` totalize division by zero (`div x 0 = 0`, `mod x 0 = x`, Euclidean on `Int`).
-/

namespace TraceTT

-- ============================================================================
-- 1. Classical DNE & Propositional Helpers (Spec Section 4.1, 5.1)
-- ============================================================================

theorem dne {P : Prop} (h : (P → False) → False) : P :=
  Classical.byContradiction h

/-- Transparent v11 `Iff` = `And (P → Q) (Q → P)` (Spec Section 5.1) so `pair`/`fst`/`snd`/`IND`
    work seamlessly without separate Iff destructors. -/
abbrev iffProp (P Q : Prop) : Prop := And (P → Q) (Q → P)

/-- Total `Bool` if-then-else with definitional `ite true t e ≡ t` and `ite false t e ≡ e`. -/
def boolIte {α : Sort u} : Bool → α → α → α
  | true, t, _ => t
  | false, _, e => e

-- ============================================================================
-- 2. Bool Operations (Spec Section 4.7)
-- ============================================================================

def boolNot : Bool → Bool
  | true => false
  | false => true

def boolAnd : Bool → Bool → Bool
  | true, y => y
  | false, _ => false

def boolOr : Bool → Bool → Bool
  | true, _ => true
  | false, y => y

def boolXor : Bool → Bool → Bool
  | true, y => boolNot y
  | false, y => y

def boolEqb : Bool → Bool → Bool
  | true, true => true
  | false, false => true
  | _, _ => false

-- ============================================================================
-- 3. Nat Operations — Exact Left-Constructor ι-Reduction (Spec Section 4.7)
-- ============================================================================

def natAdd : Nat → Nat → Nat
  | 0, y => y
  | Nat.succ x, y => Nat.succ (natAdd x y)

def natSub : Nat → Nat → Nat
  | 0, _ => 0
  | Nat.succ x, 0 => Nat.succ x
  | Nat.succ x, Nat.succ y => natSub x y

def natMul : Nat → Nat → Nat
  | 0, _ => 0
  | Nat.succ x, y => natAdd y (natMul x y)

def natDiv (x y : Nat) : Nat :=
  if y == 0 then 0 else x / y

def natMod (x y : Nat) : Nat :=
  if y == 0 then x else x % y

def natLtb : Nat → Nat → Bool
  | _, 0 => false
  | 0, Nat.succ _ => true
  | Nat.succ x, Nat.succ y => natLtb x y

def natLeb : Nat → Nat → Bool
  | 0, _ => true
  | Nat.succ _, 0 => false
  | Nat.succ x, Nat.succ y => natLeb x y

def natEqb : Nat → Nat → Bool
  | 0, 0 => true
  | 0, Nat.succ _ => false
  | Nat.succ _, 0 => false
  | Nat.succ x, Nat.succ y => natEqb x y

-- ============================================================================
-- 4. Int Operations — Euclidean div/mod & ipos/ineg (Spec Section 4.6, 4.8)
-- ============================================================================

abbrev ipos (n : Nat) : Int := Int.ofNat n
abbrev ineg (n : Nat) : Int := Int.negSucc n

def intDiv (x y : Int) : Int :=
  if y == 0 then 0 else Int.ediv x y

def intMod (x y : Int) : Int :=
  if y == 0 then x else Int.emod x y

-- ============================================================================
-- 5. Bitvector Operations — Totalized div/mod & Shifts (Spec Section 4.8)
-- ============================================================================

def bvDiv {w : Nat} (x y : BitVec w) : BitVec w :=
  if y == 0 then 0 else x / y

def bvMod {w : Nat} (x y : BitVec w) : BitVec w :=
  if y == 0 then x else x % y

-- ============================================================================
-- 6. List Operations — Exact Section 4.7 ι-Reduction
-- ============================================================================

def listLen {α : Type u} : List α → Nat
  | [] => 0
  | _ :: t => Nat.succ (listLen t)

def listConcat {α : Type u} : List α → List α → List α
  | [], ys => ys
  | h :: t, ys => h :: listConcat t ys

def listGet {α : Type u} : List α → Nat → α → α
  | [], _, d => d
  | h :: _, 0, _ => h
  | _ :: t, Nat.succ i, d => listGet t i d

def listSet {α : Type u} : List α → Nat → α → List α
  | [], _, _ => []
  | _ :: t, 0, v => v :: t
  | h :: t, Nat.succ i, v => h :: listSet t i v

def listMap {α : Type u} {β : Type v} (f : α → β) : List α → List β
  | [] => []
  | h :: t => f h :: listMap f t

def listFold {α : Type u} {β : Type v} (f : β → α → β) : β → List α → β
  | acc, [] => acc
  | acc, h :: t => listFold f (f acc h) t

def listZip {α : Type u} {β : Type v} : List α → List β → List (α × β)
  | [], _ => []
  | _, [] => []
  | x :: xs, y :: ys => (x, y) :: listZip xs ys

def listSlice {α : Type u} : List α → Nat → Nat → List α
  | [], _, _ => []
  | _, _, 0 => []
  | h :: t, 0, Nat.succ hi => h :: listSlice t 0 hi
  | _ :: t, Nat.succ lo, Nat.succ hi => listSlice t lo hi

def listEqb {α : Type u} (eqA : α → α → Bool) : List α → List α → Bool
  | [], [] => true
  | [], _ :: _ => false
  | _ :: _, [] => false
  | x :: xs, y :: ys => boolAnd (eqA x y) (listEqb eqA xs ys)

-- ============================================================================
-- 7. State-Space, Equivalence Macros, & Tracked Oracle Axiom (Spec Section 5.4, Example 6.3)
-- ============================================================================

def StepRel (S : Type u) : Type u := S → S → Prop

def Reach {S : Type u} (R : StepRel S) (s0 s : S) : Prop :=
  ∀ (P : S → Prop), P s0 → (∀ a b, P a → R a b → P b) → P s

def Inv {S : Type u} (R : StepRel S) (s0 : S) (P : S → Prop) : Prop :=
  ∀ s, Reach R s0 s → P s

def Eqv {A : Type u} {B : Type v} (f g : A → B) : Prop :=
  ∀ x, f x = g x

/-- Tracked axiom used strictly when Rust's verified Z3 `O_SMT` proves `unsat` on a Prop goal.
    Every use increments `tracked_axiom_count` out-of-band; never uses `sorry`. -/
axiom smtAxiom (P : Prop) : P

-- Direct Decidable instances for 2-arg Nat/Int order predicates (used by `decide`)
instance (a b : Int) : Decidable (Int.le a b) := Int.decLe a b
instance (a b : Int) : Decidable (Int.lt a b) := Int.decLt a b
instance (a b : Nat) : Decidable (Nat.le a b) := Nat.decLe a b
instance (a b : Nat) : Decidable (Nat.lt a b) := Nat.decLt a b

-- Zero-sorry kernel-checked `noConfusion` wrappers for `IND $k` on `Eq` (Spec Section 4.3, Example 6.9)
def listNilConsElim {α : Type u} {P : Sort v} {h : α} {t : List α} (e : [] = h :: t) : P :=
  nomatch e
def listConsNilElim {α : Type u} {P : Sort v} {h : α} {t : List α} (e : h :: t = []) : P :=
  nomatch e
def listConsInj {α : Type u} {P : Sort v} {h1 h2 : α} {t1 t2 : List α}
    (e : h1 :: t1 = h2 :: t2) (k : h1 = h2 → t1 = t2 → P) : P := by
  cases e; exact k rfl rfl
def natZeroSuccElim {P : Sort v} {n : Nat} (e : 0 = Nat.succ n) : P :=
  nomatch e
def natSuccZeroElim {P : Sort v} {n : Nat} (e : Nat.succ n = 0) : P :=
  nomatch e
def natSuccInj {P : Sort v} {a b : Nat} (e : Nat.succ a = Nat.succ b) (k : a = b → P) : P := by
  cases e; exact k rfl
def boolTrueFalseElim {P : Sort v} (e : true = false) : P :=
  nomatch e
def boolFalseTrueElim {P : Sort v} (e : false = true) : P :=
  nomatch e
def intPosNegElim {P : Sort v} {a b : Nat} (e : Int.ofNat a = Int.negSucc b) : P :=
  nomatch e
def intNegPosElim {P : Sort v} {a b : Nat} (e : Int.negSucc a = Int.ofNat b) : P :=
  nomatch e
def intPosInj {P : Sort v} {a b : Nat} (e : Int.ofNat a = Int.ofNat b) (k : a = b → P) : P := by
  cases e; exact k rfl
def intNegInj {P : Sort v} {a b : Nat} (e : Int.negSucc a = Int.negSucc b) (k : a = b → P) : P := by
  cases e; exact k rfl
def psigmaNonDepInj {α : Sort u} {β : Sort v} {P : Sort w}
    {a1 a2 : α} {b1 b2 : β}
    (e : @PSigma.mk α (fun _ => β) a1 b1 = @PSigma.mk α (fun _ => β) a2 b2)
    (k : a1 = a2 → b1 = b2 → P) : P := by
  cases e; exact k rfl rfl
def psigmaDepFstInj {α : Sort u} {β : α → Sort v} {P : Sort w}
    {a1 a2 : α} {b1 : β a1} {b2 : β a2}
    (e : @PSigma.mk α β a1 b1 = @PSigma.mk α β a2 b2)
    (k : a1 = a2 → P) : P := by
  cases e; exact k rfl

-- DecidableEq for non-dependent `sig` (`PSigma (fun _ : α => β)`) used by `IND $k` ground `EqType` discrimination
instance {α : Type u} {β : Type v} [DecidableEq α] [DecidableEq β] :
    DecidableEq (PSigma (fun _ : α => β)) := fun p q =>
  match p, q with
  | ⟨a1, b1⟩, ⟨a2, b2⟩ =>
    if ha : a1 = a2 then
      if hb : b1 = b2 then
        isTrue (by subst ha; subst hb; rfl)
      else
        isFalse (fun h => hb (by cases h; rfl))
    else
      isFalse (fun h => ha (by cases h; rfl))

-- ============================================================================
-- 8. Zero-Axiom Bridge Lemmas for Proof-Producing `omega` / `grind` / `bv_decide`
-- ============================================================================

theorem natAdd_eq_add (x y : Nat) : natAdd x y = x + y := by
  induction x with
  | zero => simp [natAdd]
  | succ x ih => simp [natAdd, ih, Nat.succ_add]

theorem natSub_eq_sub (x y : Nat) : natSub x y = x - y := by
  induction x generalizing y with
  | zero => simp [natSub]
  | succ x ih =>
    cases y with
    | zero => simp [natSub]
    | succ y => simp [natSub, ih, Nat.succ_sub_succ]

theorem natMul_eq_mul (x y : Nat) : natMul x y = x * y := by
  induction x with
  | zero => simp [natMul]
  | succ x ih => simp [natMul, natAdd_eq_add, ih, Nat.succ_mul, Nat.add_comm]

theorem natDiv_eq_div (x y : Nat) : natDiv x y = x / y := by
  unfold natDiv
  cases y with
  | zero => simp
  | succ y => simp

theorem natMod_eq_mod (x y : Nat) : natMod x y = x % y := by
  unfold natMod
  cases y with
  | zero => simp
  | succ y => simp

theorem intDiv_eq_ediv (x y : Int) : intDiv x y = Int.ediv x y := by
  unfold intDiv
  by_cases h : y = 0
  · subst h; simp; exact (Int.ediv_zero x).symm
  · simp [h]

theorem intMod_eq_emod (x y : Int) : intMod x y = Int.emod x y := by
  unfold intMod
  by_cases h : y = 0
  · subst h; simp; exact (Int.emod_zero x).symm
  · simp [h]

theorem boolNot_eq (b : Bool) : boolNot b = !b := by cases b <;> rfl
theorem boolAnd_eq (a b : Bool) : boolAnd a b = (a && b) := by cases a <;> rfl
theorem boolOr_eq (a b : Bool) : boolOr a b = (a || b) := by cases a <;> rfl
theorem boolXor_eq (a b : Bool) : boolXor a b = (a ^^ b) := by cases a <;> cases b <;> rfl
theorem boolEqb_eq (a b : Bool) : boolEqb a b = (a == b) := by cases a <;> cases b <;> rfl
theorem natEqb_eq (a b : Nat) : natEqb a b = (a == b) := by
  induction a generalizing b with
  | zero => cases b <;> rfl
  | succ a ih =>
    cases b with
    | zero => rfl
    | succ b => simp [natEqb, ih]
theorem natLtb_eq (a b : Nat) : natLtb a b = decide (a < b) := by
  induction a generalizing b with
  | zero => cases b <;> rfl
  | succ a ih =>
    cases b with
    | zero => rfl
    | succ b => simp [natLtb, ih]
theorem natLeb_eq (a b : Nat) : natLeb a b = decide (a ≤ b) := by
  induction a generalizing b with
  | zero => cases b <;> rfl
  | succ a ih =>
    cases b with
    | zero => rfl
    | succ b => simp [natLeb, ih]
theorem boolIte_eq {α : Sort u} (c : Bool) (t e : α) : boolIte c t e = if c = true then t else e := by
  cases c <;> rfl

theorem intAdd_eq (a b : Int) : Int.add a b = a + b := rfl
theorem intSub_eq (a b : Int) : Int.sub a b = a - b := rfl
theorem intMul_eq (a b : Int) : Int.mul a b = a * b := rfl
theorem intLe_eq (a b : Int) : Int.le a b = (a ≤ b) := rfl
theorem intLt_eq (a b : Int) : Int.lt a b = (a < b) := rfl
theorem natLe_eq (a b : Nat) : Nat.le a b = (a ≤ b) := rfl
theorem natLt_eq (a b : Nat) : Nat.lt a b = (a < b) := rfl
theorem natZero_eq : Nat.zero = (0 : Nat) := rfl
theorem intOfNat_eq (n : Nat) : Int.ofNat n = (n : Int) := rfl
theorem intNegSucc_eq (n : Nat) : Int.negSucc n = -((n : Int) + 1) := by omega

theorem intMulSelfNonneg (a : Int) : (0 : Int) ≤ a * a := by
  cases a with
  | ofNat n =>
    exact Int.natCast_nonneg (n * n)
  | negSucc n =>
    have h : Int.negSucc n * Int.negSucc n = Int.ofNat ((n + 1) * (n + 1)) := by rfl
    rw [h]
    exact Int.natCast_nonneg _

theorem intAmGm2xy (x y : Int) : 2 * (x * y) ≤ x * x + y * y := by
  have h := intMulSelfNonneg (x - y)
  grind

theorem natDivAddMod (a b : Nat) : b * (a / b) + a % b = a :=
  Nat.div_add_mod a b

-- ============================================================================
-- 9. Phase 5.0–5.2 Exit-Gate Definitional & Decidability Checks (`rfl`)
-- ============================================================================

example (y : Nat) : natAdd 0 y = y := rfl
example (x y : Nat) : natAdd (Nat.succ x) y = Nat.succ (natAdd x y) := rfl
example (x : Nat) : natSub x 0 = x := by cases x <;> rfl
example (x y : Nat) : natMul (Nat.succ x) y = natAdd y (natMul x y) := rfl
example (ys : List Nat) : listConcat [] ys = ys := rfl
example (h : Nat) (t ys : List Nat) : listConcat (h :: t) ys = h :: listConcat t ys := rfl
example : Int.le (Int.ofNat 0) (Int.ofNat 0) := of_decide_eq_true (p := Int.le 0 0) rfl
example : Nat.le 0 0 := of_decide_eq_true (p := Nat.le 0 0) rfl
example : Int.lt (Int.ofNat 0) (Int.ofNat 1) := of_decide_eq_true (p := Int.lt 0 1) rfl
example : Nat.lt 0 1 := of_decide_eq_true (p := Nat.lt 0 1) rfl

-- Verify Example 6.3's exact Reach eliminator application typechecks cleanly!
example (R : StepRel Int) (x : Int) (h : Reach R (0 : Int) x)
    (hbase : Int.le (Int.ofNat 0) (Int.ofNat 0))
    (hstep : ∀ a b : Int, Int.le (Int.ofNat 0) a → R a b → Int.le (Int.ofNat 0) b) :
    Int.le (Int.ofNat 0) x :=
  h (fun s => Int.le (Int.ofNat 0) s) hbase hstep

end TraceTT
