# TraceTT v4 — Compact Reasoning Language Spec (v1 Kernel & 10M-Parameter Edition)

> **Target regime:** A **~10M-parameter** pure-reasoning transformer (12 layers, `d_model = 256–320`, 256-token 1-byte vocabulary) trained from scratch on synthetic search traces + verifiable RL, paired with a small deterministic Rust/OCaml verification kernel and fast local classical oracles.
>
> **v1 Implementation Scope:**
> - **Built-in inductive & primitive suite** (`Bool`, `Nat`, `Int`, `BV`, `List`, `Vec`, `Code`, `Or`, `Eq`) with canonical 1-form constructors (`true`/`false`, `succ`, `ipos`/`ineg`, `nil`/`cons`, `inl`/`inr`, `refl`) — `DATA` and generic `ctor` are deferred to v2 so the kernel avoids general strict-positivity and GADT index-unification machinery.
> - **`O_SMT` in tracked-axiom mode** — trusts Z3/cvc5 `unsat` replies (strictly mapping `sat` → `E_CONF` and `unknown`/timeout → `E_FUEL`) over a tightly bounded first-order `FType` fragment (`Bool`, `Nat`, `Int`, concrete-width `BV w` with `w >= 1`, and non-dependent `FType` `sig` products; `Eq` restricted to `FType`), logging every SMT axiom used per proof, and gated by differential fuzzing against kernel `EVAL`.
>
> **Key fixes from v3:**
> 1. **Closed `List` `get` soundness hole:** `get` on `List A` now requires an explicit default element `(get xs i default)`, eliminating `get (nil Bot) N0 : Bot`; `Vec A n` gets its own proof-guarded `(vget v i pf)`.
> 2. **Eliminated `Nat` vs. `Int` overloading ambiguity & `(BV N0)` edge cases:** Bare `NatLit` (`N0..N15`, `<HexPos>`) always synthesizes `Nat`; `Int` uses explicit `(int SignedLit)` (canonical sugar for `ipos`/`ineg`); `(BV PosLit)` and `(bv PosLit NatLit)` enforce concrete positive width `w >= 1` and `val < 2^w` at parse/typecheck time; `(nil A)` carries its element type so every base literal synthesizes a unique type.
> 3. **Sound, unbounded `Code` DAG typing:** `CodeExpr` is a dedicated syntactic sub-grammar checked under a local let-environment `Δ` (fixing `c_let` typing and linear SMT-LIB2 `let`-encoding), `c_var` accepts unbounded `NatLit`, and `pair` is added to `CodeOp` for multi-output kernels.
> 4. **Complete type/universe/eliminator/stdlib specification:** Explicitly specifies impredicative `Prop` & `pi`/`sig`/`ex` universe rules, exact `elim` signatures (including `ex`), `subst` direction, transparent definitions for `StepRel`/`Reach`/`Inv`/`Eqv`, `List`/`Vec` combinator signatures, `fix`/`EVAL`/`O_SYNTH` & Tier-A oracle contracts, `ErrCode` meanings, and removes the uninhabited ghost token `Dec`.
> 5. **Chronological stack-mark `BACK` + parent-frame-scoped `BAN`:** Eliminates Zone-2 hole-ID collisions, dangling `$i` binders, leaked pre-`TRY` `@`-slots, and unrelated `WIT` poisoning while keeping Zone-3 truncation 100% KV-cache prefix-safe.
> 6. **Tree-scoped `@`-slots + hole-targeted oracles (`CALL ?h := O_SMT`, `CALL _ := O_FUZZ ?h`):** Cuts AST duplication by ~3×–5× in synthesis traces, slashes 10M-model copy-paste errors, and documents 3-zone pretraining/KV-cache alignment.

---

## 1. Two-Layer Paradigm

1. **Object Layer — Sound Dependently Typed Functional Core (Flat SSA Form):**
   - A minimal Calculus of Inductive Constructions (`Prop : (Type N0) : (Type N1) : ...`) with **impredicative `Prop`**, definitional proof irrelevance in `Prop`, and **singleton elimination** from `Prop` into `Type`.
   - General recursion (`fix`) is quarantined inside the `Partial` monad so Turing-complete programs coexist with logically sound proofs.
   - Synthesizable/cost-bounded programs are represented as first-class quoted DAG ASTs (`Code A B`) with pure curried kernel-defined `run` (semantics) and `cost` (operation count).
2. **Meta/Trace Layer — Transactional Dialogic Search Machine:**
   - The LLM emits atomic commands (`GOAL`, `FOCUS`, `STEP`, `TRY`, `EVAL`, `CALL`, `LEARN`, `BACK`, `QED`) and receives immediate deterministic kernel feedback (`OK`, `RES`, `FAIL`, `WIT`, `BAN`).
   - Every trace is simultaneously a compressed Chain-of-Thought, an interactive solver session, and a replayable proof script.

---

## 2. Token Inventory (244 tokens — fits in 1 byte / 256 slots)

With a 256-token vocabulary, the tied embedding matrix of a 10M-parameter model (`d_model = 256–320`) costs only **~65K–82K parameters (<0.9% of total)**.

| Category | Count | Exact Tokens |
| :--- | :---: | :--- |
| **Delimiters** | 10 | `(` `)` `[` `]` `<` `>` `:` `:=` `;` `\n` |
| **LLM Trace Opcodes** | 10 | `GOAL` `FOCUS` `STEP` `TRY` `EVAL` `CALL` `LEARN` `BACK` `QED` `_` |
| **Kernel Replies & Errors** | 12 | `OK` `RES` `FAIL` `WIT` `BAN` `E_TYPE` `E_UNIF` `E_TERM` `E_TEST` `E_CONF` `E_FUEL` `E_UNSUP` |
| **Core Type & Term Primitives** | 25 | `Prop` `Type` `Partial` `ret` `bind` `fix` `lam` `pi` `sig` `ex` `pair` `fst` `snd` `elim` `Eq` `refl` `subst` `Bot` `absurd` `Top` `unit` `Bool` `true` `false` `ite` |
| **Fast 1-Token Addresses** | 80 | `@0..@31` (SSA slots), `$0..$15` (binder levels), `?0..?15` (holes), `L0..L15` (closed lemmas) |
| **Small Ints & Escapes** | 37 | `N0..N15` (1-token `Nat` `0..15`), `0..9` `A..F` `-` (strictly inside `<...>`), `@+` `$+` `?+` `L+` |
| **Core Subtotal** | **174** | |
| **Stdlib & Oracles** | **70** | *(Specified in Section 5 below)* |
| **Total** | **244** | *(Leaves **12 spare slots** in 1 byte for v2 `DATA`, `ctor`, `Option`, `Rat`, `Map`, `Graph`, or domain packs)* |

---

## 3. Strictly LL(2) Formal Grammar

Command, reply, and `CallTail` parsing is LL(1); parenthesized `Term` forms require 2-token lookahead (`'('` + unique head token). Multi-digit literals are enclosed in `<...>`. No whitespace token or precedence table is required.

```ebnf
Trace         ::= Turn+
Turn          ::= Cmd '\n' Reply '\n'

(* --- LLM-emitted commands --- *)
Cmd           ::= 'GOAL'  Hole ':' Term                        (* initial goal ?0 ONLY; once per trace *)
                | 'FOCUS' Hole                                 (* set active hole for STEP/EVAL/CALL @k *)
                | 'STEP'  Slot ':' Term ':=' Term              (* typed local let-binding in active hole *)
                | 'TRY'   Hole ':=' Term                       (* refine hole; push rollback frame *)
                | 'EVAL'  Term [ NatLit ]                      (* normalize/run in active hole ctx + fuel *)
                | 'CALL'  CallTail                             (* invoke classical oracle *)
                | 'LEARN' Lemma ':' Term ':=' Term             (* MUST be closed: no @i, $i, or ?h *)
                | 'BACK'  Hole                                 (* rollback stack to mark(Hole) *)
                | 'QED'                                        (* succeeds iff 0 open holes remain *)

CallTail      ::= Hole ':=' ProofOracle                        (* solve open hole ?h directly via oracle *)
                | (Slot | Lemma) ':=' NonFuzzOracle Term       (* bind oracle result to @k or closed Lk *)
                | '_' ':=' ( 'O_FUZZ' Term                     (* bare Hole ?h fuzzes ?h's goal Prop *)
                           | NonFuzzOracle Term )              (* discard result; check/print only *)

(* --- Kernel-emitted replies --- *)
Reply         ::= 'OK'   [ '[' GoalItem+ ']' ]                 (* spawned subgoals, each starting at $0 *)
                | 'RES'  Term
                | 'FAIL' ErrCode [ 'WIT' Term ]
                | 'BAN'  Hole ':=' Term [ 'WIT' Term ]         (* unfolded failed TRY + optional witness *)

GoalItem      ::= '[' (Binder ':' Term ';')* ']' Hole ':' Term ';'
ErrCode       ::= 'E_TYPE' | 'E_UNIF' | 'E_TERM' | 'E_TEST' | 'E_CONF' | 'E_FUEL' | 'E_UNSUP'

(* --- Core terms (prefix, strictly LL(2)) --- *)
Term          ::= Atom
                | '(' 'Type' NatLit ')'                        (* universe Type_n *)
                | '(' 'BV'   PosLit ')'                        (* fixed-width bitvector type, w >= 1 *)
                | '(' 'bv'   PosLit NatLit ')'                 (* bitvector literal, 0 <= val < 2^w *)
                | '(' 'int'  SignedLit ')'                     (* explicit Int literal *)
                | '(' 'nil'  Term ')'                          (* explicitly typed empty list (nil A) *)
                | '(' 'lam'  Term Term ')'                     (* binds next level $d : A in body *)
                | '(' 'pi'   Term Term ')'                     (* Π ($d : A). B *)
                | '(' 'sig'  Term Term ')'                     (* Σ ($d : A). B  in Type *)
                | '(' 'ex'   Term Term ')'                     (* ∃ ($d : A). P  in Prop *)
                | '(' 'pair' Term Term ')'                     (* checked against sig / And / ex *)
                | '(' 'fst'  Term ')' | '(' 'snd' Term ')'     (* sig & And ONLY; forbidden on ex *)
                | '(' 'inl'  Term ')' | '(' 'inr' Term ')'     (* Or intro (checking mode) *)
                | '(' 'ite'  Term Term Term ')'                (* if cond then t else e *)
                | '(' 'Eq'   Term Term Term ')'                (* Eq A lhs rhs *)
                | '(' 'subst' Term Term Term ')'               (* rewrite P x -> P y using eq : Eq A x y *)
                | '(' 'absurd' Term Term ')'                   (* absurd TargetType proof_of_Bot *)
                | '(' 'elim' Term Term Term+ ')'               (* motive, scrutinee, 1 case per ctor *)
                | '(' 'Partial' Term ')'
                | '(' 'ret'  Term ')' | '(' 'bind' Term Term ')'
                | '(' 'fix'  Term Term Term ')'                (* (fix A B f) : pi A (Partial B) *)
                | CodeExpr                                     (* checked against (Code A B) *)
                | '(' Term Term+ ')'                           (* function application *)

(* --- Quoted first-order DAG AST sub-grammar (valid ONLY where checked against Code A B) --- *)
CodeExpr      ::= '(' 'c_var'   NatLit ')'                     (* reads Δ[k]: N0 = input, N1+ = c_let *)
                | '(' 'c_const' Term ')'                       (* ground FType constant literal *)
                | '(' 'c_let'   CodeExpr CodeExpr ')'          (* pushes e1 onto Δ for e2 *)
                | '(' 'c_op'    CodeOp CodeExpr+ ')'           (* first-order primitive or pair/fst/snd *)

Atom          ::= Slot | Binder | Hole | Lemma | NatLit | StdSym
                | 'Prop' | 'Bot' | 'Top' | 'unit' | 'Bool' | 'true' | 'false'
                | 'refl' | 'decide'                            (* 0-arg checking atoms *)

(* Canonical integer literals: N0..N15 for 0..15; minimal uppercase hex >= 16 otherwise *)
NatLit        ::= 'N0' | PosLit
PosLit        ::= 'N1'..'N15' | '<' HexPos '>'                 (* strictly >= 1; <1>..<F> rejected *)
SignedLit     ::= NatLit | '<' '-' HexAnyPos '>'               (* negative ints: <-1>..<-F>, <-10>.. *)
HexPos        ::= HexNonZero HexDigit+                         (* >= 0x10 (at least 2 hex digits) *)
HexAnyPos     ::= HexNonZero HexDigit*                         (* >= 0x1  (used ONLY after '-') *)
HexNonZero    ::= '1'..'9' | 'A'..'F'
HexDigit      ::= '0'..'9' | 'A'..'F'

Slot          ::= '@0'..'@31' | '@+' '<' HexPos '>'            (* canonical: >= <20> after @+ *)
Binder        ::= '$0'..'$15' | '$+' '<' HexPos '>'            (* canonical: >= <10> after $+ *)
Hole          ::= '?0'..'?15' | '?+' '<' HexPos '>'            (* canonical: >= <10> after ?+ *)
Lemma         ::= 'L0'..'L15' | 'L+' '<' HexPos '>'            (* canonical: >= <10> after L+ *)

ProofOracle   ::= 'O_RING' | 'O_LIA' | 'O_SAT' | 'O_SMT' | 'O_AUTO'
NonFuzzOracle ::= ProofOracle | 'O_SIMP' | 'O_SYNTH'
Oracle        ::= NonFuzzOracle | 'O_FUZZ'

CodeOp        ::= 'add'  | 'sub'  | 'mul'  | 'div'  | 'mod'
                | 'ltb'  | 'leb'  | 'sltb' | 'sleb' | 'eqb'
                | 'band' | 'bor'  | 'bxor' | 'bnot' | 'shl' | 'lshr' | 'ashr'
                | 'ite'  | 'pair' | 'fst'  | 'snd'

StdSym        ::= 'add'  | 'sub'  | 'mul'  | 'div'  | 'mod'
                | 'ltb'  | 'leb'  | 'sltb' | 'sleb' | 'eqb'
                | 'band' | 'bor'  | 'bxor' | 'bnot' | 'shl' | 'lshr' | 'ashr'
                | 'And' | 'Or' | 'Not' | 'Iff' | 'cong' | 'sym' | 'trans'
                | 'Nat' | 'succ' | 'Int' | 'ipos' | 'ineg' | 'Lt' | 'Le' | 'sLt' | 'sLe'
                | 'List' | 'Vec' | 'cons' | 'len' | 'get' | 'vget' | 'set' | 'map' | 'fold' | 'zip' | 'slice'
                | 'Code' | 'run' | 'cost' | 'StepRel' | 'Reach' | 'Inv' | 'Eqv'
```

*(Canonical literal & escape rules enforced by parser: `0..15` MUST use `N0..N15` and `<0>`..`<F>` are rejected; negative integers use `<-1>`..`<-F>`, `<-10>`..; no leading zeros anywhere; `@+` requires `>= <20>`, while `$+`, `?+`, `L+` require `>= <10>`.)*

**Exact `ErrCode` Contract:**
- `E_TYPE`: Type mismatch, ill-typed term, forbidden `Prop`→`Type` elimination, or invalid literal (`bv` overflow).
- `E_UNIF`: Conversion/definitional equality failure (`refl` LHS ≢ RHS, or `TRY` term type fails to match hole goal).
- `E_TERM`: Meta/trace protocol error (parse error, duplicate `GOAL`, unknown/closed hole, invalid `BACK`, non-closed `LEARN`/`CALL Lk`, `QED` with open holes).
- `E_TEST`: Untrusted counterexample from `O_FUZZ` (accompanied by `WIT`).
- `E_CONF`: Formal refutation/counterexample (`O_SMT` `sat`, `O_SAT` satisfiable negation, `decide` evaluating to `false`).
- `E_FUEL`: Step/time budget exhausted (`EVAL`, `O_SIMP`, `O_AUTO`, `O_SYNTH`) or Z3 `unknown`.
- `E_UNSUP`: Term outside the called oracle's supported fragment (e.g., `List`/`Partial`/`Prop`-`Eq` passed to `O_SMT`, open `Partial` passed to `EVAL`).

---

## 4. Core Semantics & Soundness Invariants

### 4.1 Universe Rules, Impredicative `Prop`, and Singleton Elimination
- **Sort hierarchy:** `Prop : (Type N0)`, `(Type i) : (Type (i+1))` (no implicit cumulativity in v1 to keep the kernel minimal).
- **Formation rules:**
  - `(pi A B)`:
    - If `A : s` (any sort `Prop` or `Type_i`) and `B : Prop` → `(pi A B) : Prop` (**impredicative `Prop`**).
    - If `A : Prop` and `B : (Type j)` → `(pi A B) : (Type j)`.
    - If `A : (Type i)` and `B : (Type j)` → `(pi A B) : (Type max(i, j))`.
  - `(sig A B)`:
    - Requires `A : (Type i)`. If `B : Prop` → `(sig A B) : (Type i)` (refinement/`Subtype`); if `B : (Type j)` → `(sig A B) : (Type max(i, j))`.
  - `(ex A P)`:
    - Requires `A : s` (`Prop` or `Type_i`) and `P : Prop` → `(ex A P) : Prop`.
  - `(Partial A)`:
    - Requires `A : (Type i)` → `(Partial A) : (Type i)`.
  - **Propositional primitives:** `Bot : Prop`, `Top : Prop`, `(Eq A x y) : Prop` (for any `A : s`, `x : A`, `y : A`), and `(And P Q) : Prop`, `(Or P Q) : Prop` (for `P, Q : Prop`).
- **Proof irrelevance & singleton elimination:**
  - `Prop` has definitional proof irrelevance (`p1 ≡ p2 : P` whenever `P : Prop`).
  - Eliminating a `Prop` value into `Type` is permitted **only** for singleton/subsingleton types (`Bot` via `absurd`, `Top`, `And` via `fst`/`snd`, and `Eq` via `subst`/`elim`).
  - `fst`/`snd` are **forbidden on `ex`** (`E_TYPE`). Both `ex` and `Or` may be eliminated via `elim` **only when the motive returns `Prop`**.

### 4.2 De Bruijn Levels & Goal Normalization
- Inside any term in a depth-`d` local binder context (`$0..$(d-1)`), each newly introduced binder (`lam`, `pi`, `sig`, `ex`) allocates the next level `$d`, `$(d+1)`, etc. Levels **never shift on weakening** (entering inner binders or filling holes under binders).
- When `TRY` eliminates a binder (e.g., instantiating a `sig`), the kernel normalizes each spawned `GoalItem` so its local binder context starts cleanly at `$0` and prints the full `[ $0 : T0 ; ... ] ?h : Goal ;` header.
- Closed lemmas (`L*`) start at depth `0` and are shifted internally by the kernel whenever unfolded inside a depth-`d` context.

### 4.3 Unambiguous Bidirectional Typing & Checking Atoms
- **Zero literal/overloading ambiguity:**
  - Every base literal synthesizes a unique type: `NatLit : Nat`, `(int SignedLit) : Int`, `(bv w v) : (BV w)`, `(nil A) : (List A)`, `true`/`false : Bool`, `unit : Top`.
  - For overloaded ops (`add..mod`, `Lt..leb`, `band..ashr`, `eqb`, `len`, `set`, `map`, `fold`, `zip`), the **first operand** synthesizes its type and remaining operands are checked against matching types. For `map`/`fold`, the collection (and `init` for `fold`) synthesizes first so higher-order overloaded functions like `(fold add N0 xs)` or `(map bnot xs)` resolve cleanly in checking mode. Thus `(Lt (sub N1 N2) N0)` is unambiguously `Nat` (`False`), while `(Lt (sub (int N1) (int N2)) (int N0))` is unambiguously `Int` (`True`).
- **Explicitly checking-mode forms:** `pair`, `inl`, `inr`, `refl`, `decide`, and `CodeExpr` operate in checking mode (receiving their expected type from `TRY`, `STEP`, `LEARN`, or an enclosing function parameter type). `(ite c t e)` checks `c : Bool`, propagates any expected type into both branches (or synthesizes from `t` and checks `e` in inference mode).
- **`STEP Slot ':' Term ':=' Term`:** Checks RHS against the explicit type and registers `Slot` as a **transparent (delta-reducible) local let-binding** (SSA: rebinding an already-live `Slot` in scope returns `FAIL E_TERM`).
- **`refl`:** Checks against `(Eq A lhs rhs)` and succeeds iff `lhs ≡ rhs` definitionally (via NbE normalization).
- **`decide`:** Checks against `P : Prop` and succeeds iff `P` lies in the **decidable ground `Prop` fragment** — quantifier-free combinations (`And`, `Or`, `Not`, `Iff`, `Top`, `Bot`) of ground comparisons (`Eq`, `Lt`, `Le`, `sLt`, `sLe`) over `Bool`, `Nat`, `Int`, `BV`, `List`, `Vec`, non-dependent `sig` pairs of decidable types, and `Code` (`run`/`cost`) — and evaluates to `true` (evaluating to `false` returns `FAIL E_CONF`).

### 4.4 Trace Lifecycle, Tree-Scoped `@`-Slots, and Frame-Scoped `BACK`/`BAN`
- **Single root `GOAL`:** Optional problem-spec `LEARN` definitions may precede a single `GOAL ?0 : T` in Zone 1. Issuing a second `GOAL` returns `FAIL E_TERM`.
- **Active focus:** After `GOAL ?0` or `TRY`, focus defaults to the first newly spawned open hole (or the next remaining open hole in DFS pre-order when a hole closes). `FOCUS ?h` switches focus to any open hole `?h`.
- **Tree-scoped `@`-slots (eliminates AST duplication):**
  - A `STEP @k` or `CALL @k` runs in the focused hole `?h`'s context and stays **visible to `?h` and all descendant subgoals spawned by `TRY ?h`** until the entire subtree rooted at `?h` closes (all descendants solved) or rolls back.
  - Because child subgoals inherit `@k`, kernel `OK [ ... ]` goal headers print `@k` instead of unfolding large terms repeatedly.
- **Strict closedness of `LEARN` & `CALL Lk`:** Both `LEARN Lk : T := pf` and `CALL Lk := Oracle P` MUST contain **zero `$i`, zero `@i`, and zero `?h` holes** (checked in empty context `∅`; otherwise `FAIL E_TERM`) and append permanently to Zone 2.
- **Chronological stack-mark `BACK`, linear holes, and parent-frame-scoped `BAN`:**
  - **Linear fresh holes & witness-first discipline:** Every `?k` introduced in `TRY ?h := t` MUST be fresh, appear **at most once** in `t` (no nonlinear metavariables like `(pair ?1 ?1)`), and follow monotonic allocation (`?next`, `?next+1`, ...). A `TRY` may NOT place a new hole `?k` in a position upon which a sibling hole's type depends (e.g., the first component of `sig`/`ex` or a type parameter used by another hole; otherwise `FAIL E_UNIF`). This eliminates higher-order metavariable unification and sibling-goal mutation from the v1 kernel.
  - Each open hole `?h` records `mark(?h)`: the Zone-3 stack position of the **first turn touching `?h`** (`STEP`/`CALL @k` while focused on `?h`, or `TRY ?h` itself) since `?h` was spawned or last rolled back.
  - Each `TRY ?h := t` records `unfolded(t)` (expanding active `@`-slots so the fingerprint is self-contained) and tracks a witness `WIT w` **only** when a `FAIL E_TEST`/`E_CONF` occurs on a hole-targeted check of `?h` or a direct descendant of `?h` (never from unrelated side-lemma checks).
  - Executing `BACK ?h` requires `mark(?h)` to be active on the Zone-3 stack (else `FAIL E_TERM`). It **truncates Zone 3 back to `mark(?h)`**—cleanly discarding `?h`'s scratch pre-`TRY` `@`-slots, `TRY ?h`, any child holes/turns chronologically after `mark(?h)`, and any child `BAN`s scoped inside `?h`'s subtree. If `TRY ?h := t` was in the truncated suffix, the kernel replies with and appends `BAN ?h := unfolded(t) [WIT w]` to **`?h`'s parent frame** (Zone 2 for root `?0`; `?p`'s Zone-3 frame for a child `?h` spawned by `?p`). If only scratch `STEP`s were truncated (no `TRY ?h` yet), it replies `OK` with no `BAN`.
  - **Soundness guarantee:** Because child `BAN`s pop whenever their parent frame rolls back and Zone 3 always truncates as a strict stack prefix, `BAN`s **never** collide with reused hole IDs, **never** leak dangling `$i` binders into Zone 2, and keep Zone-3 KV-caching prefix-safe.
- **3-Zone Context Layout & Pretraining Alignment:**
  - **Zone 1 (Static Prefix, permanently KV-cached):** Problem specs (`L0..`) and initial `GOAL ?0`.
  - **Zone 2 (Monotonic Memory, append-only):** Closed `LEARN`/`CALL Lk` lemmas + root `BAN ?0` fingerprints.
  - **Zone 3 (Active Search Stack, prefix-truncated on `BACK`):** Live `TRY`/`FOCUS`/`STEP`/`CALL` turns + child `BAN`s on the active branch.
  - *Implementation note:* Emitting `LEARN`/`CALL Lk` mid-branch relocates that closed turn into Zone 2 (triggering a cheap Zone-3 re-prefill at 10M params). Stage-1 pretraining MUST train on the **exact post-rewrite 3-zone context snapshots** so there is zero train/inference distribution shift.

### 4.5 Sound, Unbounded `Code`, `run`, and `cost`
- **First-order value types (`FType`):** `Bool`, `Nat`, `Int`, `(BV w)` (`w >= 1`), and non-dependent product `(sig A B)` where `A, B ∈ FType` (`B` does not mention `$0`).
- **`Code A B` typing judgment (`Γ; Δ ⊢ e ⇒ T`):**
  - Checking a `CodeExpr` `e` against `(Code A B)` requires `A, B ∈ FType`, initializes `Δ = [A]`, synthesizes `Γ; Δ ⊢ e ⇒ T`, and checks `T ≡ B`:
    - `(c_var k)`: requires `k < len(Δ)` (unbounded `NatLit`); synthesizes `Δ[k]`.
    - `(c_const v)`: requires `v` to be a **scalar** ground `FType` literal (`Bool`, `Nat`, `Int`, `(BV w)`); synthesizes its type (build constant pairs via `(c_op pair ...)`).
    - `(c_let e1 e2)`: synthesizes `e1 ⇒ T1`, extends `Δ' = Δ ++ [T1]`, synthesizes `e2 ⇒ T2` under `Δ'`.
    - `CodeOp` arities: **unary** (`bnot`, `fst`, `snd`), **binary** (`add`, `sub`, `mul`, `div`, `mod`, `ltb`, `leb`, `sltb`, `sleb`, `eqb`, `band`, `bor`, `bxor`, `shl`, `lshr`, `ashr`, `pair`), **ternary** (`ite`).
    - `(c_op pair e1 e2)` synthesizes `(sig T1 T2)`; `(c_op fst e)` / `(c_op snd e)` project `T1` / `T2` from `(sig T1 T2)`; `(c_op ite c t f)` checks `c : Bool`, synthesizes `t ⇒ T`, checks `f : T`; arithmetic/bitwise/comparison ops follow Section 4.3 operand synthesis on `FType`.
- **Curried `run` and syntactic `cost`:**
  - `run : Π {A B : FType}, (Code A B) -> A -> B` evaluates `e` in `env = [x]`. Because `run` is curried, `(run c)` has type `(pi A B)` and plugs directly into `Eqv`.
  - `cost : Π {A B : FType}, (Code A B) -> Nat` structurally counts `c_op` nodes (excluding zero-cost `pair`/`fst`/`snd` tuple plumbing and `c_let` bindings). Because `cost` inspects the syntactic `Code` AST, two extensionally equal ASTs with different costs never break `cong` or beta-reduction.

### 4.6 Built-in Inductives, Exact `elim` Rules, `Partial`, and `EVAL`
- **Exact `(elim motive scrutinee cases...)` signatures:**
  - `Bool` (`motive : Bool -> s`, 2 cases): `c_true : motive true`, `c_false : motive false`.
  - `Nat` (`motive : Nat -> s`, 2 cases): `c_zero : motive N0`, `c_succ : Π n:Nat, motive n -> motive (succ n)` (structural recursion).
  - `Int` (`motive : Int -> s`, 2 cases): `c_pos : Π n:Nat, motive (ipos n)`, `c_neg : Π n:Nat, motive (ineg n)`. Internally, `Int` is backed by a single `BigInt` representation where `(int n)` (`n >= 0`) parses to `(ipos n)` and `(int <-k>)` (`k >= 1`) parses to `(ineg (k - 1))`.
  - `List A` (`motive : List A -> s`, 2 cases): `c_nil : motive (nil A)`, `c_cons : Π h:A, Π t:List A, motive t -> motive (cons h t)` (structural recursion).
  - `Or P Q` (**`motive : Or P Q -> Prop` ONLY**, 2 cases): `c_inl : Π p:P, motive (inl p)`, `c_inr : Π q:Q, motive (inr q)`.
  - `ex A P` (**`motive : ex A P -> Prop` ONLY**, 1 case): `c_ex : Π a:A, Π p:P a, motive (pair a p)`.
  - `Eq A x y` (`motive : Π y:A, Eq A x y -> s`, 1 case, allowed into `Prop` or `Type`): `c_refl : motive x refl`. Shorthand `(subst P eq pf)` takes `P : A -> s`, `eq : (Eq A x y)`, `pf : (P x)` and returns `(P y)` (left-to-right).
- **Refinement `Vec` & opaque `BV`:**
  - `BV w` (`w >= 1`) is backed by `BigUint mod 2^w`, opaque to `elim` (reasoned about via `decide`, `O_RING`, `O_SMT`).
  - `Vec A n` is transparently defined as `(sig (List A) (Eq Nat (len $0) n))` (preserving length safety with zero GADT index-unification code).
- **`Partial`, NbE termination, & `EVAL`:**
  - `(ret x)` wraps `x : A` into `(Partial A)`; `(bind m f)` sequences `m : Partial A` with `f : A -> Partial B`; `(fix A B f)` takes `f : (A -> Partial B) -> (A -> Partial B)` and synthesizes `A -> Partial B`. There is **no** `runPartial` inside the object logic.
  - **Strong normalization of typechecking:** Definitional equality (`≡`) in NbE performs β/δ/η/ι reduction and `Prop` proof irrelevance, while **`fix` remains strictly opaque/neutral during NbE** (never unfolds during typechecking, guaranteeing the typechecker always terminates). `fix` executes **only** inside fuel-bounded `EVAL`.
  - `EVAL t [fuel]` (default fuel `10000`) normalizes pure terms via NbE in the active hole's context, or executes **closed ground `(Partial A)`** terms up to `fuel`, returning `RES <val>` or `FAIL E_FUEL` / `E_UNSUP`.

### 4.7 Exact Arithmetic & `O_SMT` Tracked-Axiom Contract (Anti-Reward-Hacking)
Because v1 runs `O_SMT` in **tracked-axiom mode** (trusting Z3/cvc5 `unsat` on the negated goal while logging every invoked axiom on `QED`), any mismatch between kernel `EVAL`/`decide` and the SMT-LIB2 encoder lets Stage-2 RL prove `Bot`. Both MUST obey:

| Operation | Exact TraceTT Semantics | Required SMT-LIB2 Encoding |
| :--- | :--- | :--- |
| `Nat` var / quantifier | `n : Nat` (`n >= 0`) | `(assert (>= n 0))` for Skolemized `Nat`; `(forall ((n Int)) (=> (>= n 0) ...))` / `(exists ((n Int)) (and (>= n 0) ...))` for nested `pi`/`ex` |
| `Nat` `succ n` | `n + 1` | `(+ n 1)` |
| `Nat` `sub x y` | Truncating: `max(0, x - y)` | `(ite (< x y) 0 (- x y))` |
| `Int` `ipos n`, `ineg n` | `+n` and `-(n + 1)` (`n : Nat`) | `n` and `(- (- 1) n)` |
| `Int` `div`, `mod` | **Euclidean** (`0 <= mod x y < |y|` for `y ≠ 0`); `div x 0 = 0`, `mod x 0 = x` | `(ite (= y 0) 0 (div x y))` / `(ite (= y 0) x (mod x y))` |
| `Nat` `div`, `mod` | `div x 0 = 0`, `mod x 0 = x` | Same explicit zero-guard over `Int >= 0` |
| `BV w` (`w >= 1`) `div`, `mod` | Unsigned; `div x 0 = 0`, `mod x 0 = x` | Explicit zero-guard (SMT `bvudiv x 0` is `~0`, **NOT** `0`!) |
| `BV w` `shl`/`lshr`/`ashr` | `(op x k)` with **`k : (BV w)`**; `k >= w` yields `0` (`shl`/`lshr`) or sign-fill (`ashr`) | Direct `bvshl` / `bvlshr` / `bvashr` (native SMT-LIB2!) |
| `BV w` comparisons | `Lt`/`Le`/`ltb`/`leb` = **unsigned**; `sLt`/`sLe`/`sltb`/`sleb` = **signed** (two's complement) | `bvult`/`bvule` and `bvslt`/`bvsle` |
| `FType` non-dep `sig` | `(sig T1 T2)` (`T1, T2 ∈ FType`) | Flatten/uncurry into scalar SMT variables; `fst`/`snd` reduce at encode time; `Eq` splits componentwise |
| `Code` `c_let e1 e2` | Local DAG binding | Direct SMT-LIB2 `(let ((v_k <enc e1>)) <enc e2>)` (no exponential unfolding!) |

- **Strict SMT-encodable fragment (v1):** Before calling Z3/cvc5, the kernel unfolds transparent `@`-slots, closed `L*` definitions, `Eqv`, and concrete `run`/`cost` applications. The resulting formula MUST use **only** first-order `FType` values (`Bool`, `Nat`, `Int`, concrete-width `BV w` with `w >= 1`, and non-dependent `FType` `sig` products flattened to scalars), with `Eq` permitted **ONLY** at `FType` (NEVER `Eq` on `Prop`, `Type`, `pi`, dependent `sig`, `List`, `Vec`, or `Code`—preventing backdoor extensionality axioms). Top-level universal `pi` variables are Skolemized upon negation (with `(>= n 0)` asserted for every `Nat`); unused higher-order hypotheses in a hole's local context (such as `Reach ...`) are filtered out, while any *referenced* unsupported term (`List`, `Vec`, `Partial`, higher-order `pi`, unreduced `Code` variable) MUST immediately return `FAIL E_UNSUP`—never approximate.
- **Strict solver-status & transitive axiom logging:** `O_SMT` returns `OK` **iff** the negated goal yields `unsat`. `sat` returns `FAIL E_CONF WIT <model>` (for ground counterexamples); `unknown` or timeout returns `FAIL E_FUEL`. On `QED`, the kernel emits the full set of tracked `O_SMT` axioms invoked directly or transitively via any referenced `L*`.
- **Mandatory pre-RL gate:** Run a continuous **differential fuzzer** on 100K+ random ground formulas (heavily weighted toward `0`, `1`, `INT_MIN`, `INT_MAX`, `k >= w`, negative `Int`, `ipos`/`ineg`, and `div`/`mod` by `0`) asserting `EVAL(f) == Z3(f)` before enabling Stage-2 RL.

---

## 5. Standard Library & Oracles (70 tokens)

### 5.1 Logic & Equality (11 tokens)
| Token | Signature / Form | Semantics |
| :--- | :--- | :--- |
| `And` | `(And P Q) : Prop` | Conjunction ($P \land Q$); intro `(pair p q)`, elim `fst`/`snd`. |
| `Or`, `inl`, `inr` | `(Or P Q) : Prop` | Disjunction ($P \lor Q$); canonical intros `(inl p)` / `(inr q)`, `Prop`-only `elim`. |
| `Not` | `(Not P) : Prop` | Transparently `(pi P Bot)`. |
| `Iff` | `(Iff P Q) : Prop` | Transparently `(And (pi P Q) (pi Q P))`. |
| `cong` | `(cong f eq)` | Non-dependent `f : A -> B`, `eq : Eq A x y` → `Eq B (f x) (f y)`. |
| `sym` | `(sym eq)` | `eq : Eq A x y` → `Eq A y x`. |
| `trans` | `(trans e1 e2)` | `e1 : Eq A x y`, `e2 : Eq A y z` → `Eq A x z`. |
| `decide` | `decide` *(0-arg atom)* | Kernel reflection over the decidable ground `Prop` fragment (Section 4.3). |
| `eqb` | `(eqb x y) : Bool` | Decidable computational equality on `Bool`, `Nat`, `Int`, `BV`, `List`, `Vec`, and non-dependent `sig` pairs thereof. |

### 5.2 Numbers & Bitvectors (28 tokens)
| Token | Signature / Form | Semantics |
| :--- | :--- | :--- |
| `Nat`, `succ` | `: (Type N0)`, `Nat -> Nat` | Arbitrary-precision $\mathbb{N}$ (`BigUint`) and canonical successor. |
| `Int`, `int`, `ipos`, `ineg` | `: (Type N0)` | Arbitrary-precision $\mathbb{Z}$ (`BigInt`), explicit literal `(int SignedLit)`, and `elim` constructors `+n` / `-(n+1)`. |
| `BV`, `bv` | `(BV PosLit)`, `(bv PosLit NatLit)` | Concrete positive-width `w`-bit word (`w >= 1`) and literal (`0 <= val < 2^w`). |
| `add`, `sub`, `mul` | `(op x y)` | Wrapping mod $2^w$ on `BV`; truncating `sub` on `Nat`; exact on `Int`. |
| `div`, `mod` | `(op x y)` | Totalized (`div x 0 = 0`, `mod x 0 = x`); Euclidean on `Int`; unsigned on `BV`. |
| `Lt`, `Le` | `(Lt x y) : Prop` | `Prop`-valued order on `Nat`, `Int`, and unsigned `BV`. |
| `sLt`, `sLe` | `(sLt x y) : Prop` | `Prop`-valued **signed** two's-complement order on `BV`. |
| `ltb`, `leb` | `(ltb x y) : Bool` | `Bool`-valued order on `Nat`, `Int`, and unsigned `BV`. |
| `sltb`, `sleb` | `(sltb x y) : Bool` | `Bool`-valued **signed** two's-complement order on `BV`. |
| `band`, `bor`, `bxor`, `bnot` | `(op x y)` / `(bnot x)` | Bitwise ops on `BV` and logical ops on `Bool`. |
| `shl`, `lshr`, `ashr` | `(op x k)` | Shift left, logical zero-fill right, arithmetic sign-extending right (`k : BV w`). |

### 5.3 Collections (12 tokens)
| Token | Exact Form & Types | Semantics |
| :--- | :--- | :--- |
| `List`, `Vec` | `(List A)`, `(Vec A n)` | Linked list; `Vec A n` = transparent refinement `(sig (List A) (Eq Nat (len $0) n))`. |
| `nil`, `cons`, `len` | `(nil A)`, `(cons h t)`, `(len xs)` | Explicitly typed empty list, prepend, and length (`: Nat`; unwraps `fst` on `Vec`). |
| `get` | `(get xs i default) : A` | Total, sound `List` lookup returning `default : A` when `i >= len xs`. |
| `vget` | `(vget v i pf) : A` | Proof-guarded in-bounds `Vec` lookup requiring `pf : (Lt i n)` (no default needed). |
| `set` | `(set coll i val)` | Length-preserving update on `List A` or `Vec A n` (no-op when `i >= len coll`). |
| `map` | `(map f coll)` | `f : A -> B`, `coll : List A` or `Vec A n` → `List B` or `Vec B n`. |
| `fold` | `(fold f init coll)` | Left fold: `f : B -> A -> B`, `init : B`, `coll : List A` or `Vec A n` → `B`. |
| `zip` | `(zip xs ys)` | `List A` × `List B` → `List (sig A B)` (truncates to shorter); `Vec A n` × `Vec B n` → `Vec (sig A B) n` (same `n` required). |
| `slice` | `(slice xs lo hi)` | `xs : List A`, `lo, hi : Nat` → elements `lo <= i < min(hi, len xs)` (`(nil A)` if `lo >= hi`). |

### 5.4 Quoted Synthesis AST & State-Space Verification (11 tokens)
| Token | Signature / Form | Semantics |
| :--- | :--- | :--- |
| `Code` | `(Code A B) : (Type N0)` | Deeply embedded first-order DAG AST (`A, B ∈ FType`). |
| `c_var`, `c_const`, `c_let`, `c_op` | `CodeExpr` constructors | Unbounded `(c_var NatLit)`, ground literal, DAG let, and `CodeOp` (including `pair`/`fst`/`snd`). |
| `run` | `(run c)` / `(run c x)` | Curried kernel interpreter: `Code A B -> A -> B`. |
| `cost` | `(cost c) : Nat` | Structural count of non-plumbing `c_op` nodes in `c` (100% sound in `Prop`). |
| `StepRel` | `(StepRel S)` | Transparently `(pi S (pi S Prop))`. |
| `Reach` | `(Reach S R s0 s) : Prop` | Transparent impredicative reflexive-transitive closure: `∀ P:S->Prop, P s0 -> (∀ a b, P a -> R a b -> P b) -> P s`. |
| `Inv` | `(Inv S R s0 P) : Prop` | Transparently `(pi S (pi (Reach S R s0 $0) (P $0)))` (proved directly by supplying base + step). |
| `Eqv` | `(Eqv A B f g) : Prop` | Transparently `(pi A (Eq B (f $0) (g $0)))` (pointwise functional equivalence). |

### 5.5 Classical Oracles (`CALL`, 8 tokens)

| Tier | Oracles | Supported Fragment & Legal `CALL` Forms | Reply & Binding Semantics |
| :--- | :--- | :--- | :--- |
| **A (Kernel-Checked Proof)** | `O_RING`, `O_LIA`, `O_SAT`, `O_AUTO` | `O_RING`: polynomial equalities (`Int`/`BV`). `O_LIA`: linear `Nat`/`Int` arithmetic. `O_SAT`: propositional/Bool CNF (DRAT/LRAT-checked). `O_AUTO`: fuel-bounded FO congruence + local hypotheses/`L*`. Forms: `CALL ?h := O`, `CALL @k/Lk/_ := O P`. | Verifies certificate in kernel (filtering unused higher-order local hypotheses on `?h`); closes `?h` or binds `@k/Lk : P`, else `FAIL E_CONF [WIT ...]` / `E_UNSUP` / `E_FUEL`. |
| **A (Kernel-Checked Rewrite)** | `O_SIMP` | Fuel-bounded algebraic simplification using stdlib rules + `L*`. Form: `CALL @k/Lk/_ := O_SIMP t`. | Returns `RES t'` and binds target `: (Eq A t t')` (or `FAIL E_FUEL`). |
| **B (Tracked SMT Axiom)** | `O_SMT` | Section 4.7 first-order `FType` fragment (`Bool`/`Nat`/`Int`/`BV w` + flattened non-dependent `FType` `sig` products). Forms: `CALL ?h := O_SMT`, `CALL @k/Lk/_ := O_SMT P`. | Closes `?h` or binds target `: P` + logs tracked axiom iff negated goal is `unsat` (else `FAIL E_CONF`/`E_FUEL`/`E_UNSUP`). |
| **C (Untrusted Fuzz)** | `O_FUZZ` | Ground/quantified property fuzzer. Form: `CALL _ := O_FUZZ Term` (bare `?h` targets `?h`'s goal). | Returns `OK` (no bug found—**proves nothing**) or `FAIL E_TEST WIT <val>`. |
| **C (Untrusted Synth)** | `O_SYNTH` | Micro-synthesizer (`<= 6` AST nodes) over `(lam (Code A B) P)` where `P` is a conjunction of ground I/O `Eq`s + optional `cost` bound. Form: `CALL @k/_ := O_SYNTH spec`. | Returns `RES <Code>` binding `@k : (Code A B)` (never inhabits `Prop`), else `FAIL E_FUEL`/`E_UNSUP`. |

---

## 6. Verified Worked Examples

### 6.1 Signed 32-Bit Branchless ReLU Synthesis (~3× Shorter via Tree-Scoped `@`, Clean `BACK`, & Hole-Targeted Oracles)

Every command below parses under Section 3's exact EBNF and type-checks with zero overloading ambiguity, zero AST duplication across `OK`/`CALL`, and clean `@0` reuse after `BACK ?0`:

```text
# Define reference spec L0 (signed 32-bit ReLU: if x <s 0 then 0 else x)
LEARN L0 : (pi (BV <20>) (BV <20>)) := (lam (BV <20>) (ite (sltb $0 (bv <20> N0)) (bv <20> N0) $0))
OK

GOAL  ?0 : (sig (Code (BV <20>) (BV <20>)) (And (Eqv (BV <20>) (BV <20>) (run $0) L0) (Lt (cost $0) N4)))
OK

# --- Attempt 1: plausible bug (logical lshr instead of arithmetic ashr) ---
STEP  @0 : (Code (BV <20>) (BV <20>)) := (c_op band (c_var N0) (c_op bnot (c_op lshr (c_var N0) (c_const (bv <20> <1F>)))))
OK
TRY   ?0 := (pair @0 (pair ?1 ?2))
OK    [ [ ] ?1 : (Eqv (BV <20>) (BV <20>) (run @0) L0) ; [ ] ?2 : (Lt (cost @0) N4) ; ]
CALL  _ := O_FUZZ ?1
FAIL  E_TEST WIT (bv <20> <80000000>)
BACK  ?0
BAN   ?0 := (pair (c_op band (c_var N0) (c_op bnot (c_op lshr (c_var N0) (c_const (bv <20> <1F>))))) (pair ?1 ?2)) WIT (bv <20> <80000000>)

# --- Attempt 2: Zone 3 rolled back cleanly to mark(?0), reusing @0 ---
STEP  @0 : (Code (BV <20>) (BV <20>)) := (c_op band (c_var N0) (c_op bnot (c_op ashr (c_var N0) (c_const (bv <20> <1F>)))))
OK
TRY   ?0 := (pair @0 (pair ?1 ?2))
OK    [ [ ] ?1 : (Eqv (BV <20>) (BV <20>) (run @0) L0) ; [ ] ?2 : (Lt (cost @0) N4) ; ]
CALL  ?1 := O_SMT
OK
TRY   ?2 := decide
OK
QED
OK
```

### 6.2 Pure Kernel Deduction (`Or` Commutativity — Canonical `inl`/`inr` & Singleton Elimination)

```text
GOAL  ?0 : (pi Prop (pi Prop (pi (Or $0 $1) (Or $1 $0))))
OK
TRY   ?0 := (lam Prop (lam Prop (lam (Or $0 $1) ?1)))
OK    [ [ $0 : Prop ; $1 : Prop ; $2 : (Or $0 $1) ; ] ?1 : (Or $1 $0) ; ]
TRY   ?1 := (elim (lam (Or $0 $1) (Or $1 $0)) $2 (lam $0 (inr $3)) (lam $1 (inl $3)))
OK
QED
OK
```

### 6.3 State-Machine Invariant Proof via Impredicative `Reach`/`Inv`

Proves that a counter starting at `N0` and stepping by `s -> succ s` preserves `Le N0 s`. Note that inside `TRY ?0` (depth 2: `$0 : Nat`, `$1 : Reach ...`), the invariant lambda `(lam Nat (Le N0 $2))` binds level `$2`, and `O_LIA` automatically ignores the unused higher-order context hypothesis `$1 : Reach ...`:

```text
LEARN L0 : (StepRel Nat) := (lam Nat (lam Nat (Eq Nat $1 (succ $0))))
OK
GOAL  ?0 : (Inv Nat L0 N0 (lam Nat (Le N0 $0)))
OK
TRY   ?0 := (lam Nat (lam (Reach Nat L0 N0 $0) ($1 (lam Nat (Le N0 $2)) ?1 ?2)))
OK    [ [ $0 : Nat ; $1 : (Reach Nat L0 N0 $0) ; ] ?1 : (Le N0 N0) ; [ $0 : Nat ; $1 : (Reach Nat L0 N0 $0) ; ] ?2 : (pi Nat (pi Nat (pi (Le N0 $2) (pi (L0 $2 $3) (Le N0 $3))))) ; ]
TRY   ?1 := decide
OK
CALL  ?2 := O_LIA
OK
QED
OK
```

### 6.4 Multi-Argument `Code` DAG with `c_let` Sharing (`(x + y)^2` in Cost 2)

Exercises non-dependent `FType` product unpacking (`fst`/`snd`), `c_let` binding to `(c_var N1)`, `O_SMT` product flattening + `let`-encoding, and zero-cost `c_let`/`fst`/`snd` accounting (`cost = N2 < N3`):

```text
LEARN L0 : (pi (sig (BV <20>) (BV <20>)) (BV <20>)) := (lam (sig (BV <20>) (BV <20>)) (mul (add (fst $0) (snd $0)) (add (fst $0) (snd $0))))
OK
GOAL  ?0 : (sig (Code (sig (BV <20>) (BV <20>)) (BV <20>)) (And (Eqv (sig (BV <20>) (BV <20>)) (BV <20>) (run $0) L0) (Lt (cost $0) N3)))
OK
STEP  @0 : (Code (sig (BV <20>) (BV <20>)) (BV <20>)) := (c_let (c_op add (c_op fst (c_var N0)) (c_op snd (c_var N0))) (c_op mul (c_var N1) (c_var N1)))
OK
TRY   ?0 := (pair @0 (pair ?1 ?2))
OK    [ [ ] ?1 : (Eqv (sig (BV <20>) (BV <20>)) (BV <20>) (run @0) L0) ; [ ] ?2 : (Lt (cost @0) N3) ; ]
CALL  ?1 := O_SMT
OK
TRY   ?2 := decide
OK
QED
OK
```

---

## 7. Practical v1 Blueprint (10M-Parameter Model + Rust Kernel)

| Component | Recommended v1 Spec | Rationale |
| :--- | :--- | :--- |
| **Architecture** | 12-layer Llama-style decoder (RoPE, RMSNorm, SwiGLU), `d_model = 256`, `n_heads = 8`, `d_ff = 704`, tied 256-token embeddings (**~9.7M params**) | Deeper-and-narrower outperforms shallow-and-wide on multi-step symbolic search; >99% of weights stay in transformer layers. |
| **Context Window** | **4K–8K tokens** with 3-zone harness (`Prefix` / `LEARN+BAN` / `Active Stack`) | Keeps context linear in search depth + lemmas and prevents attention collapse on dense pointers. |
| **Kernel (Rust)** | ~2,500 LoC: bidirectional checker + NbE evaluator + canonical built-in suite (`Bool`, `Nat`, `Int`, `BV`, `List`, refinement `Vec`, `Code`, `Or`, `Eq`) + Z3/CaDiCaL FFI | Skipping `DATA`/GADT `Vec` and using impredicative `Reach` keeps kernel code compact and auditable. |
| **Pre-RL Verification Gate** | Differential fuzzer (`EVAL` vs. `O_SMT` on 100K+ edge-case expressions) + negative soundness suite (`ex`/`Or` large elim rejected, `get` requires default, `BV N0` rejected, `Prop`-`Eq` rejected in `O_SMT`, non-closed `LEARN` rejected) | Mandatory before Stage-2 RL so tracked-axiom `O_SMT` cannot be exploited for reward hacking. |
| **Stage 1: Synthetic Pretraining** | ~200M–500M tokens of procedural **3-zone post-rewrite snapshots** (`TRY`/`FAIL`/`BACK`/`BAN`/`LEARN`): CNF SAT, `Code` DAG bitvector synthesis, `Nat`/`List`/`Or` proofs, `StepRel`/`Inv` safety | Aligns pretraining distribution with inference-time Zone-3 truncation and Zone-2 promotion. |
| **Stage 2: Self-Play RL** | GRPO / AZR-style Proposer–Solver self-play verified by the kernel (`QED` + brevity/lemma-reuse bonus, penalizing unnecessary tracked SMT axioms if desired) | Pushes the 10M model beyond generator heuristics while preserving hard kernel verification. |
