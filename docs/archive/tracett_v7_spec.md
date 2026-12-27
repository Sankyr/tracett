# TraceTT v7 — Compact Reasoning Language Spec (v1.0 Kernel & 10M-Parameter Edition)

> **Target regime:** A **~10M-parameter** pure-reasoning transformer (12 layers, `d_model = 256–320`, 256-token 1-byte vocabulary including framing tokens) trained from scratch on synthetic search traces + verifiable RL, paired with a small deterministic Rust verification kernel and fast local classical oracles.
>
> **v1.0 Implementation Scope:**
> - **Total sound core + fuel-indexed computability:** Built-in inductive & primitive suite (`Bool`, `Nat`, `Int`, `BV`, `List`, `Code`, `Or`, `Eq`) with canonical 1-form constructors (`true`/`false`, `succ`, `ipos`/`ineg`, `nil`/`cons`, `inl`/`inr`, `refl`), cross-width bitvector ops (`zext`, `sext`, `extract`, `concat`), and 3 kernel-checked structural tactics (`INTRO`, `IND`, `RW`) that elaborate to core `lam`/`elim`/`subst`. `DATA`/generic `ctor`, `Vec`/`vget`, and general-recursion `Partial`/`fix` are deferred to v2 (keeping v1.0 100% total and avoiding dependent-`sig` overloading hacks; length-indexed lists remain expressible via `(sig (List A) (Eq _ (len ^0) n))`, and Turing-complete algorithms via fuel-indexed `Nat` `elim`).
> - **Phased Oracle Roadmap (Frozen 1-Byte Vocabulary):** All 8 oracle tokens are frozen in v1.0 so checkpoints stay forward-compatible. v1.0 ships with kernel-checked `decide` and pure-`Prop` `O_SAT` (LRAT-checked CaDiCaL grounded in explicit `Prop` `dne`, ~300 LoC), tracked-axiom `O_SMT` (Z3/cvc5 over `FType` + first-order `Prop` connectives, gated by differential fuzzing against `EVAL`), and untrusted `O_FUZZ`/`O_SYNTH`; `O_RING`, `O_LIA`, `O_AUTO`, and `O_SIMP` return `E_UNSUP` in strict v1.0 or run in tracked-axiom fallback mode until v1.1+ proof-producing certifiers land.
>
> **Key fixes from v6:**
> 1. **K-reduction for `Eq`/`subst` in NbE:** Restores full confluence and transitivity of definitional equality `≡` under definitional `Prop` proof irrelevance + `dne`/`O_SMT` (reducing `Eq` `elim`/`subst` whenever `lhs ≡ rhs` definitionally, regardless of whether the proof is `refl`, `dne`, or `O_SMT`).
> 2. **Airtight `BACK`/`BAN` & non-silent branch jumps:** Fixes the `STEP`/`BACK` amnesia loop by adding `BAN @k : T := <term> [WIT w]` for rolled-back scratch `STEP`s and local cuts (with two-stage `BACK ?h` for cuts), sanitizing opaque oracle `@k` slots to `_` inside `compact(t)`, and echoing `[ <active $ ctx> ] ?next : Goal ;` whenever closing a hole jumps focus to a different branch (eliminating `$0` shadowing confusion in Zone 3).
> 3. **3 kernel-checked structural tactics (`INTRO`, `IND`, `RW`):** Bridges the 10M-parameter RL "difficulty cliff" on non-`FType` tasks (`Nat`/`List`/`Or`/`ex`/`Reach`) without adding any trusted primitives—elaborating directly into core `lam`/`elim`/`subst` with automatic motive construction and dependent-hypothesis generalization while keeping `$` levels strictly invariant.
> 4. **Cross-width `BV` ops (`zext`, `sext`, `extract`, `concat`) & deferred `Vec`:** Breaks bitwidth isolation across `BV8`/`BV16`/`BV32`/`BV64`/`(BV w)` (both in `Term` and `CodeExpr`, natively mapping to `QF_BV` in `O_SMT`) while deferring `Vec`/`vget` to v2 to eliminate brittle dependent-`sig` overloading (250/256 tokens used, 6 spare).
> 5. **Tightened `O_SMT`, `O_SAT`, `O_FUZZ`, `CodeExpr`, & Stage-2 GRPO contracts:** Explicitly specifies `Prop`-connective encoding (`pi`-over-`Prop` → `=>`, forbidding `pi Prop ...`) and `let`-captured `^k` lambda-lifting in `O_SMT`; restricts v1.0 `O_SAT` to pure `Prop`; requires hypothesis-filtered sampling in `O_FUZZ`; restores `(c_app <CodeExpr> e)` synthesis parity; and documents mutation-boundary segment replay for Stage-2 GRPO rollouts.

---

## 1. Two-Layer Paradigm

1. **Object Layer — Sound Dependently Typed Functional Core (Flat SSA Form):**
   - A minimal total Calculus of Inductive Constructions (`Prop : (Type N0) : (Type N1) : ...`) with **impredicative `Prop`**, definitional proof irrelevance in `Prop`, **singleton elimination** from `Prop` into `Type` with **K-reduction** on `Eq`, and classical **double-negation elimination (`dne`)** strictly inside `Prop`.
   - Every object-layer function is total (`elim` structural recursion); Turing-complete computation is expressed via fuel-indexed `Nat` recursion (`f : Nat -> A -> B`, executable for any concrete fuel in `EVAL` and provable via `ex Nat ...`).
   - Synthesizable/cost-bounded combinational programs are represented as first-class quoted DAG ASTs (`Code A B`) with pure curried kernel-defined `run` (semantics), `cost` (operation count), and modular composition (`c_app`).
2. **Meta/Trace Layer — Transactional Dialogic Search Machine:**
   - The LLM emits atomic commands (`GOAL`, `FOCUS`, `INTRO`, `IND`, `RW`, `STEP`, `TRY`, `EVAL`, `CALL`, `LEARN`, `BACK`, `QED`) and receives immediate deterministic kernel feedback (`OK`, `RES`, `FAIL`, `WIT`, `BAN`).
   - Every trace is simultaneously a compressed Chain-of-Thought, an interactive solver session, and a replayable proof script.

---

## 2. Token Inventory (250 tokens — fits in 1 byte / 256 slots)

With a 256-token vocabulary (including model framing & zone tokens), the tied embedding matrix of a 10M-parameter model (`d_model = 256–320`) costs only **~65K–82K parameters (<0.9% of total)**.

| Category | Count | Exact Tokens |
| :--- | :---: | :--- |
| **Model Framing & Zones** | 5 | `<PAD>` `<BOS>` `<EOS>` `<Z2>` `<Z3>` |
| **Delimiters** | 10 | `(` `)` `[` `]` `<` `>` `:` `:=` `;` `\n` |
| **LLM Trace Opcodes** | 13 | `GOAL` `FOCUS` `INTRO` `IND` `RW` `STEP` `TRY` `EVAL` `CALL` `LEARN` `BACK` `QED` `_` |
| **Kernel Replies & Errors** | 12 | `OK` `RES` `FAIL` `WIT` `BAN` `E_TYPE` `E_UNIF` `E_TERM` `E_TEST` `E_CONF` `E_FUEL` `E_UNSUP` |
| **Core Type & Term Primitives** | 23 | `Prop` `Type` `lam` `pi` `let` `sig` `ex` `pair` `fst` `snd` `elim` `Eq` `refl` `subst` `Bot` `absurd` `dne` `Top` `unit` `Bool` `true` `false` `ite` |
| **Fast 1-Token Addresses** | 72 | `@0..@15` (SSA slots), `$0..$15` (context levels), `^0..^7` (term-local levels), `?0..?15` (holes), `L0..L15` (closed lemmas) |
| **Small Ints & Escapes** | 38 | `N0..N15` (1-token `Nat` `0..15`), `0..9` `A..F` `-` (strictly inside `<...>`), `@+` `$+` `^+` `?+` `L+` |
| **Core Subtotal** | **173** | |
| **Stdlib & Oracles** | **77** | *(Specified in Section 5 below)* |
| **Total** | **250** | *(Leaves **6 spare slots** in 1 byte for v2 `DATA`, `ctor`, `Vec`, `Partial`, `Option`, or domain packs)* |

*(Framing tokens `<PAD>`, `<BOS>`, `<EOS>`, `<Z2>`, `<Z3>` are harness-level sequence markers outside `Cmd`/`Reply` EBNF: a 3-zone input snapshot is formatted `<BOS> Zone1 <Z2> Zone2 <Z3> Zone3`, ending with `<EOS>` after `QED\nOK\n`.)*

---

## 3. Strictly LL(2) Formal Grammar

Command, reply, `CallTail`, and `BAN` parsing is LL(1); parenthesized `Term` forms, `CodeExpr` forms, and `SignedLit` require 2-token lookahead. Multi-digit literals are enclosed in `<...>`. No whitespace token or precedence table is required.

```ebnf
Trace         ::= Turn+
Turn          ::= Cmd '\n' Reply '\n'

(* --- LLM-emitted commands --- *)
Cmd           ::= 'GOAL'  Hole ':' Term                        (* initial goal ?0 ONLY; once per trace *)
                | 'FOCUS' Hole                                 (* switch to untouched sibling of same parent *)
                | 'INTRO'                                      (* peel 1 leading pi binder on ?cur -> lam *)
                | 'IND'   CtxVar                               (* induct/destruct $k on ?cur -> elim/sig *)
                | 'RW'    Term                                 (* rewrite lhs->rhs in ?cur using eq -> subst *)
                | 'STEP'  Slot ':' Term ':=' Term              (* local let-binding OR local cut ':= ?h' *)
                | 'TRY'   Hole ':=' Term                       (* refine hole; push rollback frame *)
                | 'EVAL'  Term [ NatLit ]                      (* normalize pure term in active hole ctx + fuel *)
                | 'CALL'  CallTail                             (* invoke classical oracle *)
                | 'LEARN' Lemma ':' Term ':=' Term             (* MUST be closed: no @i, $i, or ?h *)
                | 'BACK'  Hole                                 (* rollback Zone 3 stack to mark/cut of Hole *)
                | 'QED'                                        (* succeeds iff 0 open holes remain *)

CallTail      ::= Hole ':=' ProofOracle                        (* solve open hole ?h directly via oracle *)
                | (Slot | Lemma) ':=' NonFuzzOracle Term       (* bind oracle result to @k or closed Lk *)
                | '_' ':=' ( 'O_FUZZ' Term                     (* bare Hole ?h fuzzes ?h's goal Prop *)
                           | NonFuzzOracle Term )              (* discard result; check/print only *)

(* --- Kernel-emitted replies --- *)
Reply         ::= 'OK'   [ '[' GoalItem+ ']' ]                 (* spawned subgoals OR branch-jump focus header *)
                | 'RES'  Term
                | 'FAIL' ErrCode [ 'WIT' Term ]
                | 'BAN'  BanBody [ 'WIT' Term ]                (* let-shared failed TRY/STEP/cut + optional witness *)

BanBody       ::= Hole ':=' Term                               (* rolled-back TRY / INTRO / IND / RW on ?h *)
                | Slot ':' Term ':=' Term                      (* rolled-back scratch STEP / local cut / CALL @k *)

GoalItem      ::= '[' (CtxVar ':' Term ';')* ']' Hole ':' Term ';'
ErrCode       ::= 'E_TYPE' | 'E_UNIF' | 'E_TERM' | 'E_TEST' | 'E_CONF' | 'E_FUEL' | 'E_UNSUP'

(* --- Core terms (prefix, strictly LL(2)) --- *)
Term          ::= Atom
                | '(' 'Type'    NatLit ')'                     (* universe Type_n *)
                | '(' 'BV'      PosLit ')'                     (* non-standard width w in [1..4096] \ {8,16,32,64} *)
                | '(' 'bv'      BVWidth NatLit ')'             (* bitvector literal, 0 <= val < 2^w *)
                | '(' 'zext'    BVWidth Term ')'               (* zero-extend BV w_in -> BV w (w >= w_in) *)
                | '(' 'sext'    BVWidth Term ')'               (* sign-extend BV w_in -> BV w (w >= w_in) *)
                | '(' 'extract' NatLit NatLit Term ')'         (* slice bits [hi:lo] (0 <= lo <= hi < w_in) *)
                | '(' 'int'     SignedLit ')'                  (* explicit Int literal *)
                | '(' 'nil'     Term ')'                       (* empty list (nil A) or checking-mode (nil _) *)
                | '(' 'lam'     Term Term ')'                  (* binds next term-local level ^k : A *)
                | '(' 'pi'      Term Term ')'                  (* Π (^k : A). B *)
                | '(' 'let'     Term Term Term ')'             (* (let T def body): binds ^k : T := def *)
                | '(' 'sig'     Term Term ')'                  (* Σ (^k : A). B  in Type *)
                | '(' 'ex'      Term Term ')'                  (* ∃ (^k : A). P  in Prop *)
                | '(' 'pair'    Term Term ')'                  (* checked against sig / And / ex *)
                | '(' 'fst'     Term ')' | '(' 'snd' Term ')'  (* sig & And ONLY; forbidden on ex *)
                | '(' 'inl'     Term ')' | '(' 'inr' Term ')'  (* Or intro (checking mode) *)
                | '(' 'ite'     Term Term Term ')'             (* if cond then t else e *)
                | '(' 'Eq'      Term Term Term ')'             (* Eq A lhs rhs (A may be '_' if inferable) *)
                | '(' 'subst'   Term Term Term ')'             (* rewrite P x -> P y using eq : Eq A x y *)
                | '(' 'absurd'  Term Term ')'                  (* absurd TargetType proof_of_Bot *)
                | '(' 'dne'     Term ')'                       (* checking mode against P : Prop; checks ¬¬P *)
                | '(' 'elim'    Term Term Term+ ')'            (* motive, scrutinee, 1 case per ctor *)
                | CodeExpr                                     (* checked against (Code A B) *)
                | '(' Term Term+ ')'                           (* function application *)

(* --- Quoted first-order DAG AST sub-grammar (valid ONLY where checked against Code A B) --- *)
CodeExpr      ::= '(' 'c_var'   NatLit ')'                     (* reads Δ[k]: N0 = input, N1+ = c_let *)
                | '(' 'c_const' ScalarLit ')'                  (* scalar ground FType literal *)
                | '(' 'c_let'   CodeExpr CodeExpr ')'          (* pushes e1 onto Δ for e2 *)
                | '(' 'c_op'    CodeOpTail ')'                 (* first-order primitive, BV cast, or pair/fst/snd *)
                | '(' 'c_app'   Term CodeExpr ')'              (* compose Term:(Code T1 T2) on e:T1 *)

CodeOpTail    ::= ('zext' | 'sext') BVWidth CodeExpr           (* width-extending BV cast inside Code *)
                | 'extract' NatLit NatLit CodeExpr             (* bit-slice inside Code *)
                | CodeOp CodeExpr+                             (* unary/binary/ternary first-order op *)

ScalarLit     ::= 'true' | 'false' | NatLit
                | '(' 'int' SignedLit ')' | '(' 'bv' BVWidth NatLit ')'

BVStdWidth    ::= 'BV8' | 'BV16' | 'BV32' | 'BV64'
BVWidth       ::= BVStdWidth | PosLit                          (* canonical: MUST use BVStdWidth for 8/16/32/64 *)

Atom          ::= Slot | CtxVar | LocVar | Hole | Lemma | NatLit | BVStdWidth | StdSym
                | 'Prop' | 'Bot' | 'Top' | 'unit' | 'Bool' | 'true' | 'false'
                | 'refl' | 'decide' | '_'                      (* '_' valid ONLY in inferable type positions or BAN *)

(* Canonical integer literals: N0..N15 for 0..15; minimal uppercase hex >= 16 otherwise *)
NatLit        ::= 'N0' | PosLit
PosLit        ::= 'N1'..'N15' | '<' HexPos '>'                 (* strictly >= 1; <1>..<F> rejected *)
SignedLit     ::= NatLit | '<' '-' HexAnyPos '>'               (* negative ints: <-1>..<-F>, <-10>.. *)
HexPos        ::= HexNonZero HexDigit+                         (* >= 0x10 (at least 2 hex digits) *)
HexGe8        ::= ('1'..'7') HexDigit+
                | ('8' | '9' | 'A'..'F') HexDigit*             (* >= 0x8, LL(1), used strictly after '^+' *)
HexAnyPos     ::= HexNonZero HexDigit*                         (* >= 0x1  (used strictly after '-') *)
HexNonZero    ::= '1'..'9' | 'A'..'F'
HexDigit      ::= '0'..'9' | 'A'..'F'

Slot          ::= '@0'..'@15' | '@+' '<' HexPos '>'            (* canonical: >= <10> after @+ *)
CtxVar        ::= '$0'..'$15' | '$+' '<' HexPos '>'            (* canonical: >= <10> after $+ *)
LocVar        ::= '^0'..'^7'  | '^+' '<' HexGe8 '>'            (* canonical: >= <8>  after ^+ *)
Hole          ::= '?0'..'?15' | '?+' '<' HexPos '>'            (* canonical: >= <10> after ?+ *)
Lemma         ::= 'L0'..'L15' | 'L+' '<' HexPos '>'            (* canonical: >= <10> after L+ *)

ProofOracle   ::= 'O_RING' | 'O_LIA' | 'O_SAT' | 'O_SMT' | 'O_AUTO'
NonFuzzOracle ::= ProofOracle | 'O_SIMP' | 'O_SYNTH'
Oracle        ::= NonFuzzOracle | 'O_FUZZ'

CodeOp        ::= 'add'  | 'sub'  | 'mul'  | 'div'  | 'mod'
                | 'ltb'  | 'leb'  | 'sltb' | 'sleb' | 'eqb'
                | 'band' | 'bor'  | 'bxor' | 'bnot' | 'shl' | 'lshr' | 'ashr'
                | 'concat' | 'ite' | 'pair' | 'fst' | 'snd'

StdSym        ::= 'add'  | 'sub'  | 'mul'  | 'div'  | 'mod'
                | 'ltb'  | 'leb'  | 'sltb' | 'sleb' | 'eqb'
                | 'band' | 'bor'  | 'bxor' | 'bnot' | 'shl' | 'lshr' | 'ashr' | 'concat'
                | 'And' | 'Or' | 'Not' | 'Iff' | 'cong' | 'sym' | 'trans'
                | 'Nat' | 'succ' | 'Int' | 'ipos' | 'ineg' | 'Lt' | 'Le' | 'sLt' | 'sLe'
                | 'List' | 'cons' | 'len' | 'get' | 'set' | 'map' | 'fold' | 'zip' | 'slice'
                | 'Code' | 'run' | 'cost' | 'StepRel' | 'Reach' | 'Inv' | 'Eqv'
```

*(Canonical literal, escape, & DoS-cap rules enforced by parser: `0..15` MUST use `N0..N15`; negative integers use `<-1>`..`<-F>`, `<-10>`..; no leading zeros anywhere; bitwidths 8, 16, 32, 64 MUST use `BV8`/`BV16`/`BV32`/`BV64` rather than `(BV N8)`/`(BV <10>)`/`(BV <20>)`/`(BV <40>)` both as types and inside `bv`/`zext`/`sext`; `@+`, `$+`, `?+`, `L+` require `>= <10>` and `^+` requires `>= <8>`. To prevent RL OOM attacks, v1.0 caps `BV` width at `1 <= w <= 4096` and hex literals at `<= 1024` hex digits, returning `FAIL E_UNSUP` if exceeded.)*

**Exact `ErrCode` Contract:**
- `E_TYPE`: Type mismatch, ill-typed term, dangling `^k`/`$j`, forbidden `Prop`→`Type` elimination, illegal `_` wildcard position or uninferable `_`, invalid `bv`/`zext`/`sext`/`extract` width/bounds, or `RW` producing an ill-typed dependent motive.
- `E_UNIF`: Conversion/definitional equality failure (`refl` LHS ≢ RHS, `TRY` term type fails to match hole goal, nonlinear/dependent hole violation, `INTRO` on non-`pi` goal, or `RW` LHS not found in goal).
- `E_TERM`: Meta/trace protocol error (parse error, non-canonical literal/width, duplicate `GOAL`, illegal `?h` placement, `FOCUS` violation, unknown/closed hole, invalid `BACK`, rebinding live `@k`, non-closed `LEARN`/`CALL Lk`, `QED` with open holes).
- `E_TEST`: Untrusted counterexample from `O_FUZZ` (accompanied by `WIT`).
- `E_CONF`: Formal refutation/counterexample (`O_SMT` `sat`, `O_SAT` satisfiable negation, `decide` evaluating to `false`).
- `E_FUEL`: Step/time budget exhausted (NbE typechecking in `TRY`/`STEP`/`LEARN`/`GOAL`/`INTRO`/`IND`/`RW`, `EVAL`, `O_SIMP`, `O_AUTO`, `O_SYNTH`) or Z3 `unknown`.
- `E_UNSUP`: Term outside the supported decidable/oracle/tactic fragment (non-ground/unsupported `Prop` passed to `decide`, `IND` on non-inductive `$k`, non-`Prop` term passed to `O_SAT`/`O_FUZZ`, undecidable context hypotheses in `O_FUZZ`, `List`/`Code`/higher-order terms passed to `O_SMT`, `BV > 4096` or `concat` width `> 4096`, or v1.1+ oracle disabled in strict v1.0 mode).

---

## 4. Core Semantics & Soundness Invariants

### 4.1 Universe Rules, Impredicative `Prop`, Singleton Elimination + K-Reduction, & Classical `dne`
- **Sort hierarchy:** `Prop : (Type N0)`, `(Type i) : (Type (i+1))` (no implicit cumulativity in v1; built-in combinators `Eq`, `cong`, `sym`, `trans`, `List`, `StepRel`, `Reach`, `Inv`, `Eqv` are **universe-polymorphic** in the kernel and instantiate their sort level automatically from type arguments. User `LEARN` lemmas do not have universe variables in v1.0; because `Prop` is impredicative, `Prop`-returning lemmas over `(Type N0)` still live in `Prop`, while generic `Type`-returning helpers are instantiated at concrete universe levels).
- **Formation rules:**
  - `(pi A B)`:
    - If `A : s` (any sort `Prop` or `Type_i`) and `B : Prop` → `(pi A B) : Prop` (**impredicative `Prop`**).
    - If `A : Prop` and `B : (Type j)` → `(pi A B) : (Type j)`.
    - If `A : (Type i)` and `B : (Type j)` → `(pi A B) : (Type max(i, j))`.
  - `(sig A B)`:
    - Requires `A : (Type i)`. If `B : Prop` → `(sig A B) : (Type i)` (refinement/`Subtype`); if `B : (Type j)` → `(sig A B) : (Type max(i, j))`.
  - `(ex A P)`:
    - Requires `A : s` (`Prop` or `Type_i`) and `P : Prop` → `(ex A P) : Prop`.
  - **Propositional primitives:** `Bot : Prop`, `Top : Prop`, `(Eq A x y) : Prop` (for any `A : s`, `x : A`, `y : A`), and `(And P Q) : Prop`, `(Or P Q) : Prop` (for `P, Q : Prop`).
- **Proof irrelevance, singleton elimination + K-reduction, & classical `dne`:**
  - `Prop` has definitional proof irrelevance (`p1 ≡ p2 : P` whenever `P : Prop`).
  - Eliminating a `Prop` value into `Type` is permitted **only** for subsingleton types (`Bot` via `absurd`, `Top`, `And` via `fst`/`snd` into `Prop`, and `Eq` via `subst`/`elim`).
  - `fst`/`snd` are **forbidden on `ex`** (`E_TYPE`). Both `ex` and `Or` may be eliminated via `elim` **only when the motive returns `Prop`**.
  - **K-reduction on `Eq` (confluence with proof irrelevance + `dne`/`O_SMT`):** During NbE, `(elim motive eq c_refl)` (for `eq : Eq A lhs rhs`) and `(subst P eq pf)` **reduce to `c_refl` / `pf` whenever `lhs ≡ rhs` definitionally** (regardless of whether `eq` is `refl`, `dne`, `O_SMT`, or a hypothesis), and stay neutral whenever `lhs ≢ rhs`. This guarantees congruence and transitivity of `≡` under definitional proof irrelevance while remaining 100% consistent with `dne` (and panic-safe under `h : Eq Nat N0 N1`, since `N0 ≢ N1`).
  - **Explicit classical `dne`:** `(dne pf)` operates in checking mode against any `P : Prop` and checks `pf ⇐ (Not (Not P))` (i.e., `(pi (pi P Bot) Bot)`). Because `Or` and `ex` cannot eliminate into `Type`, `dne` (and `O_SAT` LRAT refutations grounded in `dne`) is 100% consistent with impredicative `Prop`, definitional proof irrelevance, and K-reduction.

### 4.2 Context Levels (`$`) + Term-Local Levels (`^`)
TraceTT v7 strictly separates **goal-context hypotheses** from **term-local binders**:
- **Context hypotheses (`$0..$(d-1)`):** Free variables from the focused hole's ancestor context chain. They are **strictly monotonic and never compacted or shifted** down a branch or when entering `lam`/`pi`/`let`/`sig`/`ex`.
- **Term-local binders (`^0, ^1, ...`):** Every top-level `Term` in a command or `GoalItem` starts at `local_depth = 0`. Entering a `lam`/`pi`/`let`/`sig`/`ex` binds `^local_depth` and increments `local_depth` for its body (leaving earlier `^0..^(local_depth-1)` unchanged). Referencing `^k` with `k >= local_depth` returns `FAIL E_TYPE`.
- **Lossless internal bijection:** Internally in Rust, bound variables are stored as standard De Bruijn indices (`idx = local_depth - 1 - k` on parse; `k = local_depth - 1 - idx` on print). Sibling branches start cleanly at `^0`, and closed lemmas `L*` use only `^k` and require zero shifting on unfolding.
- **Delta subgoal headers & non-silent branch-jump headers:**
  - When `TRY`, `INTRO`, `IND`, or `RW` refines `?p` (at context depth `d`) and spawns child hole(s) `?h` under `m` new binders, the `OK [ ... ]` reply prints **only the newly added delta** `[ $d : T_d ; ... ; $(d+m-1) : T_(d+m-1) ; ] ?h : Goal ;` (or `[ ] ?h : Goal ;` when `m = 0`), because `$0..$(d-1)` are already visible in `?p`'s ancestor frames and never shift.
  - **Non-silent branch-jump header:** Whenever closing a hole (via `TRY`, `CALL`, etc.) leaves open holes remaining and **shifts focus to a different open branch `?next`** (an open sibling, uncle, or parent resuming after a closed local cut), the kernel replies `OK [ [ $0 : T_0 ; ... ; $(d'-1) : T_(d'-1) ; ] ?next : Goal_next ; ]` (restating `?next`'s full active `$` context and goal). This prevents silent focus snaps and `$0`-shadowing confusion after multi-turn sibling proofs, with zero KV-cache invalidation. (Closing the *final* open hole of the trace replies plain `OK`.)

### 4.3 Unambiguous Bidirectional Typing, `(let T def body)`, Wildcard `_`, & Checking Atoms
- **Zero literal/overloading ambiguity:**
  - Every base literal synthesizes a unique type: `NatLit : Nat`, `(int SignedLit) : Int`, `(bv w v) : w` (`BV8`/`BV16`/`BV32`/`BV64` or `(BV w)`), `(nil A) : (List A)`, `true`/`false : Bool`, `unit : Top`.
- **Transparent local `(let T def body)`:**
  - Checks `T` is a valid type (`T : s`) and checks `def ⇐ T` (propagating checking mode into `def`, so `CodeExpr`, `pair`, `inl`, `inr`, `refl`, `decide`, `dne`, `(nil _)` are all valid `def`s).
  - Binds `^local_depth : T := def` transparently (ζ-reducible to `def` during conversion, supporting dependent types).
  - **Checking mode against `U`:** checks `body ⇐ U`.
  - **Synthesis mode:** synthesizes `body ⇒ U` and returns `U[def / ^local_depth]` so `^local_depth` never escapes scope.
- **Inferred type wildcard `_`:**
  - `_` is legal inside `Term` **ONLY** in the following type-argument positions (or inside kernel-printed `BAN` placeholders; else `FAIL E_TYPE`):
    - `(Eq _ x y)`: synthesizes `A` from `x` (fallback `y` if `x` is checking-only; `FAIL E_TYPE` if neither synthesizes).
    - `(Eqv A? B? f g)` where either or both of `A?`, `B?` may be `_`: synthesizes `(pi A B)` from `f` (fallback `g`; `FAIL E_TYPE` if neither synthesizes a non-dependent arrow `A -> B`), checking any explicit non-`_` slot against `A` or `B`.
    - `(Reach _ R s0 s)` and `(Inv _ R s0 P)`: synthesizes `S` from `s0` (fallback `s` for `Reach`, or domain of `R`/`P`).
    - `(nil _)`: valid **only in checking mode** against `(List A)`.
  - **Canonical printer policy:** When printing `OK [ ... ]` or `RES`, the kernel emits `_` for inferable type arguments in `Eq`/`Eqv`/`Reach`/`Inv` whenever bidirectional elaboration deterministically re-infers the exact same type, and prints explicit types otherwise.
- **Special forms vs. first-class `StdSym`s:**
  - Parenthesized special forms (`let`, `fst`, `snd`, `inl`, `inr`, `pair`, `ite`, `nil`, `zext`, `sext`, `extract`, `Eq`, `subst`, `absurd`, `dne`, `elim`) are **not** `Atom`s; to pass one to a higher-order function like `map`, eta-wrap it (e.g., `(map (lam BV8 (zext BV32 ^0)) xs)`).
  - Overloaded/polymorphic `StdSym`s (`add..mod`, `ltb..eqb`, `band..ashr`, `concat`, `cons`, `len`, `get`, `set`, `map`, `fold`, `zip`, `slice`, `cong`, `sym`, `trans`, `run`, `cost`) elaborate cleanly in two modes:
    1. **Applied `(op a1 ... ak)`:** The carrier-bearing operand synthesizes first—`a1` (with fallback to `a2` if `a1` is checking-only) for binary same-carrier ops (`add..mod`, `ltb..eqb`, `band..bxor`, `Lt..sLe`) and `cons` (where fallback synthesizes `a2 ⇒ (List A)` and checks `a1 ⇐ A`); `a1` for `bnot`/`shl`/`lshr`/`ashr`/`get`/`set`/`slice`; both `a1, a2` for `concat` and `zip` (in checking mode against `(List (sig A B))`, `zip` propagates `(List A)` and `(List B)` into `a1, a2`); `coll` (and `init` for `fold`) for `map`/`fold`; `eq` for `sym`/`trans`/`cong`. In checking mode against expected carrier `T`, `add..mod` and `band..ashr` propagate `T` into all operands. For `Code`: 1-arg `(run c)` and `(cost c)` synthesize `c ⇒ (Code A B)` (returning `pi A B` and `Nat` respectively); 2-arg `(run c x)` synthesizes `c` when `c` synthesizes, or synthesizes `x ⇒ A` then `Γ; [A] ⊢ c ⇒ B` when `c` is a `CodeExpr`. Partial application of a binary/ternary op (e.g., `(add N1)`) synthesizes `Nat -> Nat` once `a1` synthesizes `Nat`.
    2. **Bare `StdSym` in checking mode** (e.g., `(fold add N0 xs)` or `(map len xss)`): resolves directly from the expected function type. A bare overloaded `StdSym` in pure synthesis mode returns `FAIL E_TYPE`.
- **Explicitly checking-mode forms:** `pair`, `inl`, `inr`, `refl`, `decide`, `dne`, `(nil _)`, and `CodeExpr` operate in checking mode. `(ite c t e)` checks `c : Bool`, propagates any expected type into both branches (or synthesizes `t` and checks `e` in inference mode). For `(elim motive scrutinee cases...)`, `scrutinee` synthesizes first to select the inductive type, `motive` synthesizes its target sort, and each case is checked against the instantiated `motive`.
- **Explicitly allowed `?h` hole positions:** A `Hole` `?h` is legal **ONLY** in: (1) command targets (`GOAL ?0`, `FOCUS ?h`, `BACK ?h`, `CALL ?h := ProofOracle`), (2) bare argument to `CALL _ := O_FUZZ ?h`, (3) the RHS of `TRY ?h := t`, or (4) the bare RHS of a local cut `STEP @k : T := ?h`. Any `?h` anywhere else (`EVAL`, `LEARN`, `CALL @k/Lk`, `RW`, `GOAL` type, non-bare `STEP`) returns `FAIL E_TERM`.
- **`STEP Slot ':' Term ':=' Term` (transparent local binding & local cut):**
  - Rebinding an already-live `Slot` in scope returns `FAIL E_TERM`.
  - **Direct binding:** If RHS is hole-free, checks RHS against `T`, binds `Slot` as a transparent (δ-reducible) local let-binding in the active hole `?p`'s scope (recording `mark(?p)` if unset), and replies `OK`.
  - **Local cut (`STEP @k : T := ?h`):** If RHS is a single fresh monotonic hole `?h`, registers a pending cut in the active hole `?p`, records `mark_cut(?h)` at this `STEP` turn's Zone-3 stack index (leaving `mark(?h)` unset until work occurs inside `?h`, and recording `mark(?p)` if unset), spawns and focuses `?h : T` (inheriting `?p`'s `$` context and live `@`-slots), and replies `OK [ [ ] ?h : T ; ]`. While `?h`'s subtree is unsolved, `@k` is locked (unusable and cannot be rebound inside `?h`'s subtree) and `FOCUS` cannot leave `?h`'s subtree (`BACK ?h` aborts the cut cleanly; `BACK ?p` rolls back `?p`). Once `?h`'s subtree closes, `@k` binds transparently to `?h`'s solved term in `?p` (and its future descendants) and focus returns to `?p` (emitting `?p`'s active focus header).
- **Structural tactics (`INTRO`, `IND $k`, `RW eq`) — zero trusted kernel surface:**
  All three target `?cur` (failing transactionally on error), set `mark(?cur)` if unset, and elaborate to verified core terms:
  - **`INTRO`:** Requires `?cur`'s WHNF goal to be `(pi A B)` (else `FAIL E_UNIF`). Elaborates to `TRY ?cur := (lam A ?next)` and replies `OK [ [ $d : A ; ] ?next : B[$d/^0] ; ]`.
  - **`IND $k`:** Requires `$k` to be in `?cur`'s active context with WHNF type `Bool`, `Nat`, `Int`, `(List A)`, `(Or P Q)`, `(ex A P)`, `(And P Q)`, or `(sig A B)` (else `FAIL E_UNSUP`; for `Or`/`ex`, requires `?cur`'s goal sort to be `Prop`, else `FAIL E_TYPE`):
    - Unfolds only those local `@`-slots in `?cur`'s goal whose definitions transitively mention `$k` (keeping unrelated `@`-slots compact), collects any later context variables `$j1 < ... < $jr` (`j_i > k`) whose types transitively mention `$k`, abstracts them into a generalized motive `M := (lam T (pi T_j1 ... (pi T_jr Goal) ...))` without shifting any existing `$0..$(d-1)`, and applies the core eliminator to `$k` and `$j1..$jr` (for `Bool`/`Nat`/`Int`/`List`/`Or`/`ex`), OR elaborates `((lam A (lam (B ^0) <generalized body>)) (fst $k) (snd $k))` (for `sig`/`And`, justified by `sig` η-equality and `Prop` proof irrelevance).
    - Spawns one fresh linear hole per constructor/case (with fresh `$d, $(d+1), ...` for constructor arguments, inductive hypotheses, and specialized dependent hypotheses) and replies `OK [ ... ]` with only the newly added `$` deltas.
  - **`RW eq`:** Synthesizes `eq ⇒ (Eq A lhs rhs)` in `?cur`'s context (else `FAIL E_TYPE`; use `RW (sym eq)` to rewrite right-to-left). First performs **βι-normalization** (reducing β/ι redexes within NbE fuel while preserving opaque `@`/`L*` names) on both `?cur`'s goal `G -> G'` and `lhs -> lhs'` (so constructor-head redexes like `(add (succ $1) N0)` reduce to `(succ (add $1 N0))` automatically). Finds all non-overlapping top-down object-layer `Term` occurrences of `lhs'` (syntactically matching on internal De Bruijn ASTs after canonical literal normalization, never descending into `CodeExpr` except `c_app`'s `Term` child) in `G'`. If 0 occurrences are found, returns `FAIL E_UNIF`. Constructs motive `P := (lam A G'[^0 / lhs'])` (capture-avoidingly), checks `(subst P (sym eq) ?next) ⇐ G` (failing `E_TYPE` if `P` is ill-typed; sound because `G' ≡ G`), and replies `OK [ [ ] ?next : G'[rhs / lhs'] ; ]`.
- **`refl` & `decide`:**
  - `refl` checks against `(Eq A lhs rhs)` and succeeds iff `lhs ≡ rhs` definitionally (within NbE fuel).
  - **`decide` & `EqType`:** Define `EqType` inductively as `Bool`, `Nat`, `Int`, `(BV w)` (including `BVStdWidth`), `(List A)` for `A ∈ EqType`, and non-dependent `(sig A B)` for `A, B ∈ EqType` (excluding `Prop`, `Type`, `pi`, and `Code`). Both `eqb` and `decide` are restricted to `EqType`: `decide` checks against `P : Prop` and succeeds iff `P` is a quantifier-free combination (`And`, `Or`, `Not`, `Iff`, `Top`, `Bot`, and non-dependent `pi` over `Prop`) of ground comparisons (`Eq`, `Lt`, `Le`, `sLt`, `sLe`) over `EqType` (with concrete `run`/`cost` applications reducing to `FType`/`Nat`) that evaluates to `true`. Ground evaluation to `false` returns `FAIL E_CONF`; non-ground or unsupported `Prop` returns `FAIL E_UNSUP`.

### 4.4 Trace Lifecycle, Tree-Scoped `@`-Slots, Strict DFS `FOCUS`/`BACK`, & Sound `let`-Shared `BAN`
- **Single root `GOAL` & pre-`GOAL` phase:** Before `GOAL ?0 : T`, only closed `LEARN` and `CALL Lk` definitions are allowed (living permanently in Zone 1; any other command before `GOAL ?0` returns `FAIL E_TERM`). Issuing a second `GOAL` or rebinding an already-defined `Lk` returns `FAIL E_TERM`.
- **Tree-scoped `@`-slots:** A `STEP @k` or `CALL @k` runs in the focused hole `?h`'s context and stays visible to `?h` and all descendant subgoals spawned by refining `?h` until `?h`'s entire subtree closes or rolls back. Kernel `OK [ ... ]` goal headers print `@k` instead of unfolding large terms.
- **Strict closedness of `LEARN` & `CALL Lk`:** Both `LEARN Lk : T := pf` and `CALL Lk := Oracle P` MUST contain **zero `$i`, zero `@i`, and zero `?h`** (checked in empty context `∅`; only `^k` local binders allowed; else `FAIL E_TERM`). They append permanently to Zone 2 (or Zone 1 if before `GOAL ?0`), never roll back on `BACK`, do **not** mark `?cur` as touched, and do **not** set `mark(?cur)`.
- **Linear fresh holes & witness-first discipline:** Every `?k` introduced in `TRY ?h := t` (or `STEP @k : T := ?h`, `INTRO`, `IND`, `RW`) MUST be fresh, appear **at most once** in `t`, and follow monotonic allocation (`?next`, `?next+1`, ...). On `BACK`, `?next` rolls back with the Zone-3 stack so reused hole IDs stay in fast 1-token `?0..?15` (hole tokens printed inside `BAN` are inert skeleton placeholders, not live holes). A `TRY` may NOT place a new hole `?k` in a position upon which a sibling hole's type depends (e.g., first component of `sig`/`ex` or a type argument used by another hole; else `FAIL E_UNIF`).
- **Strict DFS sibling `FOCUS` & chronological stack-mark `BACK`:**
  - After `GOAL ?0`, `TRY`, `INTRO`, `IND`, `RW`, or `STEP @k : T := ?h`, focus defaults to the first newly spawned open hole (or, when a hole closes, the next remaining open hole in DFS pre-order—emitting the non-silent branch-jump header per Section 4.2).
  - **Active-focus enforcement:** `TRY ?h`, `CALL ?h := ProofOracle`, and `CALL _ := O_FUZZ ?h` MUST target the currently focused hole `?cur` (else `FAIL E_TERM`).
  - **`FOCUS ?h` sibling guard:** Switching focus from `?cur` to `?h` is permitted **ONLY if**: (a) `?h != ?cur` (no self-focus loops), (b) `?cur` is **untouched** (no committed state-mutating turns on `?cur`), AND (c) `?h` is an **open sibling spawned by the exact same immediate parent refinement (`TRY`/`IND`)** as `?cur` (never jumping out of an open subtree or local cut to an uncle; else `FAIL E_TERM`). When `FOCUS ?h` succeeds, it replies `OK [ [ <active $ ctx of ?h> ] ?h : Goal_h ; ]`.
  - **Transactional `FAIL` & `mark(?h)` / `mark_cut(?h)` lifecycle:** Failed turns (`FAIL ...`) and read-only turns (`EVAL`, `CALL _ := ...`, `FOCUS`) do **not** mutate kernel state, do **not** mark `?cur` as touched, and do **not** set `mark(?h)` (though a `FAIL E_TEST`/`E_CONF` caches its `WIT` on `?cur` for an ancestor's `BAN`). Every hole `?h` records `mark(?h)` as the Zone-3 stack index of the **first committed state-mutating turn inside `?h`** (successful `STEP`/`CALL @k` while focused on `?h`, or successful `TRY`/`INTRO`/`IND`/`RW`/`CALL ?h` itself) since `?h` was spawned or last rolled back. Additionally, a local cut `STEP @k : T := ?h` records `mark_cut(?h)` at that `STEP` turn's stack index.
  - **Two-stage `BACK ?h` semantics:**
    1. **If `mark(?h)` is active on Zone 3:** Truncates Zone 3 strictly back to `mark(?h)`, restoring exact kernel state at that stack index (rolling back `?h`'s scratch `@`-slots, `?h`'s refinement, child holes/cuts/descendant `BAN`s, and any chronologically later turns—including re-locking `@k` and reopening `?h` if `?h` was a solved local cut followed by later turns on `?p`).
    2. **Else if `mark_cut(?h)` is active on Zone 3** (i.e., `?h` is an open local cut `STEP @k : T := ?h` with no remaining committed work inside `?h`): Truncates Zone 3 back to `mark_cut(?h)`, aborts the cut, unlocks `@k`, returns focus to `?p`, and emits `BAN @k : T := ?h [WIT w]` into `?p`'s frame.
    3. **Otherwise:** Returns `FAIL E_TERM`.
  - **Sound, linear-size, oracle-safe `BAN` construction:**
    - When `BACK ?h` truncates back to `mark(?h)`:
      - Let `compact(expr)` collect all discarded scratch `@`-slots transitively referenced by `expr` in topological dependency order (ancestor `@`-slots remain live and unexpanded):
        - Any discarded scratch `@`-slot bound by an **opaque `ProofOracle`** (`O_SMT`, `O_SAT`, etc.) is replaced with `_` (never emitting unparseable axioms or giant LRAT proof terms into `BAN`).
        - Any other discarded scratch `@`-slot referenced **once** is inlined directly; any referenced **≥2 times** is bound once via an enclosing core `(let T <def> <body>)` in topological order (capture-avoidingly via internal De Bruijn indices).
      - **If a refinement (`TRY`/`INTRO`/`IND`/`RW`) on `?h` was in the truncated suffix** (with elaborated core term `t`): replies with and appends `BAN ?h := compact(t) [WIT w]`.
      - **Else if `CALL ?h := ProofOracle` was in the truncated suffix:** replies with and appends `BAN ?h := _ [WIT w]` (opaque proof placeholder).
      - **Else if only scratch turns (`STEP @k : T := def` / `CALL @k := ...`) were truncated (no refinement on `?h`):** takes the last discarded scratch binding `@k : T := def` and replies with/appends `BAN @k : T := compact(def) [WIT w]` (or `_` for opaque proof-oracle `@k`)—preventing scratch-rollback amnesia loops.
      - *(Placement & witness attachment: `BACK ?0` always truncates Zone 3 to empty and appends its `BAN` to Zone 2; any child `BACK ?h` with `h > 0`—including child local cuts—appends its `BAN` to the tail of Zone 3 right at the truncation point, never mutating Zone 2. `[WIT w]` is attached from the most recent cached `FAIL E_TEST`/`E_CONF` occurring chronologically inside the truncated Zone-3 suffix—including downstream failures after a closed local cut—or directly on `?h` when aborting an untouched cut.)*
- **3-Zone Context Layout:**
  - **Zone 1 (`<BOS> ...`, static, permanently KV-cached):** Problem specs (`L0..`) and initial `GOAL ?0`.
  - **Zone 2 (`<Z2> ...`, monotonic, append-only):** Closed `LEARN`/`CALL Lk` lemmas + root `BAN ?0` / root-scratch `BAN @k` fingerprints.
  - **Zone 3 (`<Z3> ...`, stack, prefix-truncated on `BACK`):** Live turns + child `BAN`s on the active proof tree.
  - *KV-cache note:* Root `BAN` appends to Zone 2 only when Zone 3 is already empty (zero extra invalidation). Mid-branch `LEARN`/`CALL Lk` appends to Zone 2 and shifts Zone 3's RoPE positions (requiring a Zone-3 KV recompute, which is rare).

### 4.5 Sound, Modular `Code`, `run`, `cost`, and `c_app`
- **First-order value types (`FType`):** `Bool`, `Nat`, `Int`, `(BV w)` (`1 <= w <= 4096`, including `BV8`/`BV16`/`BV32`/`BV64`), and non-dependent product `(sig A B)` where `A, B ∈ FType` (`B` does not mention `^0`).
- **`Code A B` typing judgment (`Γ; Δ ⊢ e ⇒ T` / `Γ; Δ ⊢ e ⇐ T`):**
  - Checking a `CodeExpr` `e` against `(Code A B)` requires `A, B ∈ FType`, initializes `Δ = [A]`, and checks `Γ; Δ ⊢ e ⇐ B`:
    - `(c_var k)`: requires `k < len(Δ)` (unbounded `NatLit`); synthesizes `Δ[k]`.
    - `(c_const v)`: requires `v` to be a **scalar** ground `FType` literal (`Bool`, `Nat`, `Int`, `(bv w val)`); synthesizes its type (build constant pairs via `(c_op pair ...)`).
    - `(c_let e1 e2)`: synthesizes `e1 ⇒ T1`, extends `Δ' = Δ ++ [T1]`, checks/synthesizes `e2` under `Δ'` (to refine a shared sub-circuit with a hole, introduce it via `STEP @k : (Code A T1) := ?h` and invoke `(c_app @k ...)`).
    - `(c_app f e)`: modular composition of an object-layer `Term` `f : (Code T1 T2)` (which may be `@k`, `Lk`, an inline `CodeExpr`, or a fresh hole `?h` in checking mode!) applied to `e : T1`:
      - **Synthesis mode:** if `f` synthesizes `(Code T1 T2)`, checks `e ⇐ T1` and synthesizes `T2`; if `f` is an inline `CodeExpr`, synthesizes `e ⇒ T1` first, then synthesizes `Γ; [T1] ⊢ f ⇒ T2` (matching `(run c x)`).
      - **Checking mode** (when `f` is a hole `?h` or checking-only term against expected `T2`): synthesizes `e ⇒ T1` and checks `f ⇐ (Code T1 T2)`.
    - `CodeOp` arities & carriers:
      - **Unary:** `bnot`, `fst`, `snd`; plus width-parameterized `(c_op zext BVWidth e)`, `(c_op sext BVWidth e)`, `(c_op extract NatLit NatLit e)`.
      - **Binary:** `add`, `sub`, `mul`, `div`, `mod`, `ltb`, `leb`, `sltb`, `sleb`, `eqb`, `band`, `bor`, `bxor`, `shl`, `lshr`, `ashr`, `concat`, `pair`.
      - **Ternary:** `ite`.
      - Each `CodeOp` inherits Section 5.2's exact carrier/width restrictions (`zext`/`sext` require `e ⇒ BV w_in` with `w >= w_in`; `extract` requires `e ⇒ BV w_in` with `0 <= lo <= hi < w_in`; `concat` synthesizes `e1 ⇒ BV w1`, `e2 ⇒ BV w2` with `w1 + w2 <= 4096` and returns canonical `BV (w1 + w2)`).
    - `(c_op pair e1 e2)`: in checking mode against `(sig T1 T2)`, checks `e1 ⇐ T1` and `e2 ⇐ T2`; in synthesis mode, synthesizes `e1 ⇒ T1`, `e2 ⇒ T2`, and `(sig T1 T2)`.
    - `(c_op fst e)` / `(c_op snd e)`: synthesize `e ⇒ (sig T1 T2)` and project `T1` / `T2`.
    - `(c_op ite c t f)`: checks `c ⇐ Bool`; in checking mode against `T`, checks `t ⇐ T` and `f ⇐ T`; in synthesis mode, synthesizes `t ⇒ T` and checks `f ⇐ T`.
    - **Same-carrier `CodeOp`s (`add..mod`, `band..ashr`):** In checking mode against `T ∈ FType`, propagate `T` into all operands (so checking-only `(c_app ?h ...)` works in *any* operand position!). In synthesis mode, synthesize carrier `T` from the first synthesizing operand (left-to-right) and check remaining operands against `T`.
    - **Comparison `CodeOp`s (`ltb`, `leb`, `sltb`, `sleb`, `eqb`):** Result is `Bool`; synthesize carrier `T` from `e1` (fallback `e2` if `e1` is checking-only) and check the other operand against `T`.
- **Curried `run` and syntactic `cost`:**
  - `run : Π {A B : FType}, (Code A B) -> A -> B` evaluates `e` in `env = [x]`, with `run (c_app f e) x ≡ run f (eval_code e [x])`.
  - `cost : Π {A B : FType}, (Code A B) -> Nat` structurally counts non-plumbing `c_op` nodes: `N0` on `c_var`, `c_const`, and `pair`/`fst`/`snd`; `N1` on all other `c_op`s (including `zext`/`sext`/`extract`/`concat`/`ite`); and additive across `c_let`, `c_app` (`cost f + cost e`), and sub-expressions.

### 4.6 Built-in Inductives, Exact `elim` Rules, Fuel-Bounded NbE, & `EVAL`
- **Exact `(elim motive scrutinee cases...)` signatures:**
  - `Bool` (`motive : Bool -> s`, 2 cases): `c_true : motive true`, `c_false : motive false`.
  - `Nat` (`motive : Nat -> s`, 2 cases): `c_zero : motive N0`, `c_succ : Π n:Nat, motive n -> motive (succ n)`.
  - `Int` (`motive : Int -> s`, 2 cases): `c_pos : Π n:Nat, motive (ipos n)`, `c_neg : Π n:Nat, motive (ineg n)`. Backed by `BigInt`: `(int n)` (`n >= 0`) parses to `(ipos n)` and `(int <-k>)` (`k >= 1`) parses to `(ineg (k - 1))`.
  - `List A` (`motive : List A -> s`, 2 cases): `c_nil : motive (nil A)`, `c_cons : Π h:A, Π t:List A, motive t -> motive (cons h t)`.
  - `Or P Q` (**`motive : Or P Q -> Prop` ONLY**, 2 cases): `c_inl : Π p:P, motive (inl p)`, `c_inr : Π q:Q, motive (inr q)`.
  - `ex A P` (**`motive : ex A P -> Prop` ONLY**, 1 case): `c_ex : Π a:A, Π p:P a, motive (pair a p)`.
  - `Eq A x y` (`motive : Π y:A, Eq A x y -> s`, 1 case, into `Prop` or `Type`): `c_refl : motive x refl`. Shorthand `(subst P eq pf)` takes `P : A -> s`, `eq : (Eq A x y)`, `pf : (P x)` → `(P y)` (left-to-right).
- **Opaque `BV`:** `BV w` (`1 <= w <= 4096`) is backed by `BigUint mod 2^w`, opaque to `elim` (reasoned about via `decide`, `O_RING`, `O_SMT`, and cross-width `zext`/`sext`/`extract`/`concat`; `BV`↔`Nat`/`Int` casts are intentionally omitted in v1.0 to keep `O_SMT` inside decidable `QF_BV`).
- **Fuel-bounded NbE & `EVAL`:**
  - Definitional equality (`≡`) performs β, δ (`@`/`L*`), ζ (`let`), ι (constructors/stdlib), **K-reduction** on `Eq`/`subst` (`lhs ≡ rhs` → reduce to `c_refl`/`pf`), **η (for `lam`, `sig` surjective pairing `p ≡ pair (fst p) (snd p)`, and `Top` `u ≡ unit`)**, and `Prop` proof irrelevance (`p1 ≡ p2 : P`).
  - To prevent `BigUint`/`Nat`-`elim` DoS during RL, NbE enforces a step cap during typechecking (default `50,000` reductions), returning `FAIL E_FUEL` if exceeded.
  - `EVAL t [fuel]` (default fuel `10,000`) normalizes pure terms via NbE in the active hole's context and returns `RES <val>` (or `FAIL E_FUEL` if the budget is exhausted).
- **Canonical ground literal printing:** When printing `OK`, `RES`, or `WIT`, the kernel always prints closed ground `Nat` values as canonical `NatLit` (`N0..N15` or `<HexPos>`, never nested `succ`), closed ground `(ipos n)` as `(int n)` and `(ineg n)` as `(int <-(n+1)>)` (keeping `ipos`/`ineg` only for symbolic arguments), and bitvectors of widths 8/16/32/64 using `BV8`/`BV16`/`BV32`/`BV64`.

### 4.7 Exact Symbolic ι-Reduction Rules (NbE Contract)
Any positive `PosLit k >= 1` matches `succ (k - 1)` during ι-reduction and `Nat` `elim`, and `(int n)` / `(int <-k>)` are canonical sugar for `(ipos n)` / `(ineg (k - 1))` so `(Eq _ (int <-1>) (ineg N0))` holds by `refl`:
- **`Bool`:** `ite true t e ≡ t`; `ite false t e ≡ e`; `bnot true ≡ false`; `bnot false ≡ true`; `band true y ≡ y`; `band false y ≡ false`; `bor true y ≡ true`; `bor false y ≡ y`; `bxor true y ≡ bnot y`; `bxor false y ≡ y`; `eqb` reduces on ground `Bool` pairs.
- **`Nat` (left-constructor ι-reduction + `BigUint` ground fast-path):**
  - `add N0 y ≡ y`; `add (succ x) y ≡ succ (add x y)`.
  - `sub N0 y ≡ N0`; `sub x N0 ≡ x`; `sub (succ x) (succ y) ≡ sub x y`.
  - `mul N0 y ≡ N0`; `mul (succ x) y ≡ add y (mul x y)`.
  - `div x N0 ≡ N0`; `mod x N0 ≡ x` (non-zero ground pairs reduce via `BigUint`).
  - `ltb x N0 ≡ false`; `ltb N0 (succ y) ≡ true`; `ltb (succ x) (succ y) ≡ ltb x y`.
  - `leb N0 y ≡ true`; `leb (succ x) N0 ≡ false`; `leb (succ x) (succ y) ≡ leb x y`.
  - `eqb N0 N0 ≡ true`; `eqb N0 (succ y) ≡ false`; `eqb (succ x) N0 ≡ false`; `eqb (succ x) (succ y) ≡ eqb x y`.
- **`Int` & `BV w`:** Ground literals reduce via `BigInt` / `BigUint mod 2^w` (matching Section 4.8, including ground `zext`/`sext`/`extract`/`concat`); `Int` `elim` reduces on `ipos`/`ineg`; symbolic `Int`/`BV` arithmetic stays neutral (reasoned via `O_LIA`/`O_RING`/`O_SMT`).
- **`List A`:**
  - `len (nil A) ≡ N0`; `len (cons h t) ≡ succ (len t)`.
  - `get (nil A) i d ≡ d`; `get (cons h t) N0 d ≡ h`; `get (cons h t) (succ i) d ≡ get t i d`.
  - `set (nil A) i v ≡ nil A`; `set (cons h t) N0 v ≡ cons v t`; `set (cons h t) (succ i) v ≡ cons h (set t i v)`.
  - `map f (nil A) ≡ nil B`; `map f (cons h t) ≡ cons (f h) (map f t)`.
  - `fold f init (nil A) ≡ init`; `fold f init (cons h t) ≡ fold f (f init h) t`.
  - `zip (nil A) ys ≡ nil (sig A B)`; `zip xs (nil B) ≡ nil (sig A B)`; `zip (cons x xs) (cons y ys) ≡ cons (pair x y) (zip xs ys)`.
  - `slice (nil A) lo hi ≡ nil A`; `slice xs lo N0 ≡ nil A`; `slice xs lo hi ≡ nil A` when `lo >= hi` (ground); `slice (cons h t) N0 (succ hi) ≡ cons h (slice t N0 hi)`; `slice (cons h t) (succ lo) (succ hi) ≡ slice t lo hi`.
  - `eqb (nil A) (nil A) ≡ true`; `eqb (nil A) (cons _ _) ≡ false`; `eqb (cons _ _) (nil A) ≡ false`; `eqb (cons x xs) (cons y ys) ≡ band (eqb x y) (eqb xs ys)`.
- **`Code`:** `run` and `cost` reduce structurally on concrete `c_var`/`c_const`/`c_let`/`c_op`/`c_app` nodes (`cost` is `N0` on `c_var`/`c_const` and `pair`/`fst`/`snd`, `N1` on all other `c_op`s, and additive across `c_let`/`c_app`/sub-expressions).

### 4.8 Exact Arithmetic & `O_SMT` Tracked-Axiom Contract (Anti-Reward-Hacking)
Because v1.0 runs `O_SMT` in **tracked-axiom mode**, any mismatch between kernel `EVAL`/`decide` and the SMT-LIB2 encoder lets Stage-2 RL prove `Bot`. Both MUST obey:

| Operation / Form | Exact TraceTT Semantics | Required SMT-LIB2 Encoding |
| :--- | :--- | :--- |
| `Prop` connectives | `Top`, `Bot`, `And`, `Or`, `Not`, `Iff`, non-dependent `(pi P Q)` (`P, Q : Prop`) | `true`, `false`, `(and ...)`, `(or ...)`, `(not ...)`, `(= ...)`, `(=> <enc P> <enc Q>)` |
| `Bool` ops & `eqb` | `true`, `false`, `band`/`bor`/`bxor`/`bnot`, `ite`, `eqb` (on `FType`) | `true`, `false`, `and`/`or`/`xor`/`not`, `ite`, `=` (componentwise for `FType` `sig`) |
| `FType` quantifiers | `(pi A P)` / `(ex A P)` (`A ∈ FType`, `P : Prop`; **`pi Prop ...` rejected `E_UNSUP`**) | `(forall ...)` / `(exists ...)` over flattened `FType` sorts (`Nat` guarded as `(forall ((n Int)) (=> (>= n 0) ...))` and `(exists ((n Int)) (and (>= n 0) ...))`) |
| `Nat` var / `succ` | `n : Nat` (`n >= 0`), `succ n = n + 1` | `(assert (>= n 0))` for Skolemized `Nat`; `(+ n 1)` |
| `Nat` `sub x y` | Truncating: `max(0, x - y)` | `(ite (< x y) 0 (- x y))` |
| `Int` `ipos n`, `ineg n` | `+n` and `-(n + 1)` (`n : Nat`) | `n` and `(- (- 1) n)` |
| `Int` `div`, `mod` | **Euclidean** (`0 <= mod x y < |y|` for `y ≠ 0`; use `num_traits::Euclid` `div_euclid`/`rem_euclid` in Rust, NOT truncating `/` or `%`); `div x 0 = 0`, `mod x 0 = x` | `(ite (= y 0) 0 (div x y))` / `(ite (= y 0) x (mod x y))` |
| `Nat` `div`, `mod` | `div x 0 = 0`, `mod x 0 = x` | Same explicit zero-guard over `Int >= 0` |
| `BV w` (`w >= 1`) `div`, `mod` | Unsigned; `div x 0 = 0`, `mod x 0 = x` | Explicit zero-guard (SMT `bvudiv x 0` is `~0`, **NOT** `0`!) |
| `BV w` `shl`/`lshr`/`ashr` | `(op x k)` with **`k : (BV w)`**; `k >= w` yields `0` (`shl`/`lshr`) or sign-fill (`ashr`) | Direct `bvshl` / `bvlshr` / `bvashr` (native SMT-LIB2) |
| `BV w` casts & slicing | `(zext w x)`, `(sext w x)` (`w >= w_in`), `(extract hi lo x)` (`0 <= lo <= hi < w_in`), `(concat x y)` (`w1+w2 <= 4096`) | `((_ zero_extend (w - w_in)) x)` (identity if `w = w_in`), `((_ sign_extend (w - w_in)) x)`, `((_ extract hi lo) x)`, `(concat x y)` |
| `BV w` comparisons | `Lt`/`Le`/`ltb`/`leb` = **unsigned**; `sLt`/`sLe`/`sltb`/`sleb` = **signed** (two's complement; for `w=1`, `1` is `-1`) | `bvult`/`bvule` and `bvslt`/`bvsle` |
| `FType` non-dep `sig` | `(sig T1 T2)` (`T1, T2 ∈ FType`, with kernel `sig` η-equality) | Flatten/uncurry into scalar SMT variables; `fst`/`snd` reduce at encode time; `Eq` splits componentwise |
| Core `let` & `Code` `c_let` / `c_app` | Local DAG binding / sub-`Code` call | Direct SMT-LIB2 `(let ((v_k <enc e1>)) <enc e2>)` for `let`/`c_let`; non-recursive `(define-fun ...)` per shared `c_app` target (**lambda-lifting any captured `pi`/`ex`/`let`-bound `^k` into extra `define-fun` parameters** so encoding stays linear and valid under quantifiers) |

- **Strict SMT-encodable fragment (non-empty `FType` invariant):** Before invoking Z3/cvc5, the kernel checks that the target has type `Prop` (else `FAIL E_TYPE`) and performs **sharing-preserving partial evaluation** (unfolding transparent `@`-slots, closed `L*` definitions, `Eqv`, concrete `run`/`cost`/`len`/ι-redexes while preserving `let`/`c_let`/`c_app` DAG sharing). The resulting formula MUST be built purely from the `Prop` connectives above and `FType` comparisons/values (`Bool`, `Nat`, `Int`, concrete-width `BV w` with `1 <= w <= 4096`, and flattened non-dependent `FType` `sig` products)—every `FType` is strictly inhabited, preserving SMT-LIB2's non-empty-sort soundness invariant. `Eq` is permitted **ONLY** at `FType` (NEVER `Eq` on `Prop`, `Type`, `pi`, dependent `sig`, `List`, or `Code`). Any *referenced* unsupported term (including `pi Prop ...` or dependent `pi` over `Prop`) returns `FAIL E_UNSUP`—never approximate. Unused higher-order local hypotheses (e.g., `Reach ...`) are omitted from the SMT assertion set; if Z3 returns `sat` when any local hypothesis mentioning a free `$j` was omitted, `O_SMT` returns `FAIL E_UNSUP` rather than a potentially spurious `FAIL E_CONF WIT`.
- **Strict status, canonical `WIT` encoding, & out-of-band axiom certificate:** `O_SMT` returns `OK` **iff** the negated goal yields `unsat` (`sat` with no omitted `$j`-hypotheses → `FAIL E_CONF [WIT <term>]`; `unknown`/timeout → `FAIL E_FUEL`). Whenever `O_SMT`, `O_SAT`, or `O_FUZZ` emits a counterexample `WIT`, the witness values `(v_1, ..., v_k)` are ordered by (i) ascending referenced free context variables `$j` followed by (ii) outer `pi`-bound variables stripped from the target `Prop` (mapping `Prop` atoms in `O_SAT` to `Top`/`Bot` and `FType` values to canonical ground literals): omit `WIT` if `k = 0`, emit `WIT v_1` if `k = 1`, or emit right-nested `WIT (pair v_1 (pair v_2 ... v_k))` if `k >= 2`. On `QED`, the token reply is plain `OK`, while the kernel emits the full transitive set of tracked `O_SMT` axioms **out-of-band** in the host verification certificate/log for RL reward shaping and auditability.
- **Mandatory pre-RL gate:** Run a continuous **differential fuzzer** on 100K+ random ground formulas (heavily weighted toward `w = 1`, `0`, `1`, `INT_MIN`, `INT_MAX`, `k >= w`, `zext`/`sext`/`extract`/`concat` boundaries, negative `Int`, `ipos`/`ineg`, `let`, `c_app` under quantifiers, and `div`/`mod` by `0`) asserting `EVAL(f) == Z3(f)` before enabling Stage-2 RL.

---

## 5. Standard Library & Oracles (77 tokens)

### 5.1 Logic & Equality (11 tokens)
| Token | Signature / Form | Semantics |
| :--- | :--- | :--- |
| `And` | `(And P Q) : Prop` | Conjunction ($P \land Q$); intro `(pair p q)`, elim `fst`/`snd` or `IND`. |
| `Or`, `inl`, `inr` | `(Or P Q) : Prop` | Disjunction ($P \lor Q$); canonical intros `(inl p)` / `(inr q)`, `Prop`-only `elim`/`IND`. |
| `Not` | `(Not P) : Prop` | Transparently `(pi P Bot)`. |
| `Iff` | `(Iff P Q) : Prop` | Transparently `(And (pi P Q) (pi Q P))`. |
| `cong` | `(cong f eq)` | Universe-polymorphic: `f : A -> B`, `eq : Eq A x y` → `Eq B (f x) (f y)`. |
| `sym` | `(sym eq)` | Universe-polymorphic: `eq : Eq A x y` → `Eq A y x`. |
| `trans` | `(trans e1 e2)` | Universe-polymorphic: `e1 : Eq A x y`, `e2 : Eq A y z` → `Eq A x z`. |
| `decide` | `decide` *(0-arg atom)* | Kernel reflection over the decidable ground `Prop` fragment (Section 4.3). |
| `eqb` | `(eqb x y) : Bool` | Decidable computational equality restricted to `EqType` (Section 4.3). |

### 5.2 Numbers & Bitvectors (36 tokens)
| Token | Signature / Form | Semantics |
| :--- | :--- | :--- |
| `Nat`, `succ` | `: (Type N0)`, `Nat -> Nat` | Arbitrary-precision $\mathbb{N}$ (`BigUint`) and canonical successor. |
| `Int`, `int`, `ipos`, `ineg` | `: (Type N0)` | Arbitrary-precision $\mathbb{Z}$ (`BigInt`), explicit literal `(int SignedLit)`, and `elim` constructors `+n` / `-(n+1)`. |
| `BV8`, `BV16`, `BV32`, `BV64` | `: (Type N0)` | Canonical 1-token bitvector types for widths 8, 16, 32, 64 (also used as `BVWidth` inside `bv`/`zext`/`sext`). |
| `BV`, `bv` | `(BV PosLit)`, `(bv BVWidth NatLit)` | Non-standard positive-width `w`-bit word (`w ∈ [1..4096] \ {8,16,32,64}`) and literal (`0 <= val < 2^w`). |
| `zext`, `sext` | `(zext BVWidth x)`, `(sext BVWidth x)` | Zero-extend / sign-extend `x : BV w_in` to canonical `BV w` (`w >= w_in`). |
| `extract`, `concat` | `(extract hi lo x)`, `(concat x y)` | Bit-slice `[hi:lo]` (`0 <= lo <= hi < w_in`) → `BV (hi - lo + 1)`; MSB‖LSB concatenation (`w1 + w2 <= 4096`). |
| `add`, `sub`, `mul` | `(op x y)` | Wrapping mod $2^w$ on `BV`; truncating `sub` on `Nat`; exact on `Int`. |
| `div`, `mod` | `(op x y)` | Totalized (`div x 0 = 0`, `mod x 0 = x`); Euclidean on `Int`; unsigned on `BV`. |
| `Lt`, `Le` | `(Lt x y) : Prop` | `Prop`-valued order on `Nat`, `Int`, and unsigned `BV`. |
| `sLt`, `sLe` | `(sLt x y) : Prop` | `Prop`-valued **signed** two's-complement order on `BV`. |
| `ltb`, `leb` | `(ltb x y) : Bool` | `Bool`-valued order on `Nat`, `Int`, and unsigned `BV`. |
| `sltb`, `sleb` | `(sltb x y) : Bool` | `Bool`-valued **signed** two's-complement order on `BV`. |
| `band`, `bor`, `bxor`, `bnot` | `(op x y)` / `(bnot x)` | Bitwise ops on `BV` and logical ops on `Bool`. |
| `shl`, `lshr`, `ashr` | `(op x k)` | Shift left, logical zero-fill right, arithmetic sign-extending right (`k : BV w`). |

### 5.3 Collections (10 tokens)
| Token | Exact Form & Types | Semantics |
| :--- | :--- | :--- |
| `List` | `(List A)` | Universe-polymorphic linked list (`Vec` deferred to v2; express length-indexed lists via `sig` + `len`). |
| `nil`, `cons`, `len` | `(nil A)` / `(nil _)`, `(cons h t)`, `(len xs)` | Empty list (explicit or checking-mode `_`), prepend, and length (`: Nat`). |
| `get` | `(get xs i default) : A` | Total, sound `List` lookup returning `default : A` when `i >= len xs`. |
| `set` | `(set xs i val)` | Length-preserving update on `List A` (no-op when `i >= len xs`). |
| `map` | `(map f xs)` | `f : A -> B`, `xs : List A` → `List B`. |
| `fold` | `(fold f init xs)` | Left fold: `f : B -> A -> B`, `init : B`, `xs : List A` → `B`. |
| `zip` | `(zip xs ys)` | `List A` × `List B` → `List (sig A B)` (truncates to shorter). |
| `slice` | `(slice xs lo hi)` | `xs : List A`, `lo, hi : Nat` → elements `lo <= i < min(hi, len xs)` (`(nil A)` if `lo >= hi`). |

### 5.4 Quoted Synthesis AST & State-Space Verification (12 tokens)
| Token | Signature / Form | Semantics |
| :--- | :--- | :--- |
| `Code` | `(Code A B) : (Type N0)` | Deeply embedded first-order DAG AST (`A, B ∈ FType`). |
| `c_var`, `c_const`, `c_let`, `c_op`, `c_app` | `CodeExpr` constructors | Unbounded `(c_var NatLit)`, scalar literal, DAG let, `CodeOpTail`, and modular composition `(c_app f e)`. |
| `run` | `(run c)` / `(run c x)` | Curried kernel interpreter: `Code A B -> A -> B`. |
| `cost` | `(cost c) : Nat` | Structural count of non-plumbing `c_op` nodes in `c` (additive over `c_let`/`c_app`). |
| `StepRel` | `(StepRel S)` | Transparently `(pi S (pi S Prop))`. |
| `Reach` | `(Reach S R s0 s) : Prop` | Transparent impredicative closure (`S` may be `_`): `(pi (pi S Prop) (pi (^0 s0) (pi (pi S (pi S (pi (^0 ^2) (pi (R ^2 ^3) (^0 ^3))))) (^0 s))))`. |
| `Inv` | `(Inv S R s0 P) : Prop` | Transparently `(pi S (pi (Reach S R s0 ^0) (P ^0)))` (`S` may be `_`). |
| `Eqv` | `(Eqv A B f g) : Prop` | Transparently `(pi A (Eq B (f ^0) (g ^0)))` (`A`, `B` may be `_`). |

*(Transparent macros `StepRel`, `Reach`, `Inv`, and `Eqv` above are shown at `local_depth = 0`; when expanded under enclosing binders, the kernel shifts bound De Bruijn indices capture-avoidingly.)*

### 5.5 Classical Oracles (`CALL`, 8 tokens — Phased v1.0 / v1.1+ Roadmap)

| Tier | Oracles | v1.0 Status & Fragment | Reply & Binding Semantics |
| :--- | :--- | :--- | :--- |
| **A (v1.0 Kernel-Checked)** | `O_SAT` | **v1.0 native (~300 LoC):** Pure-`Prop` CNF (`And`, `Or`, `Not`, `Iff`, `Top`, `Bot`, non-dependent `pi` over `Prop`) via CaDiCaL + in-kernel LRAT proof verifier grounded in explicit `Prop` `dne` (Section 4.1). Forms: `CALL ?h := O_SAT`, `CALL @k/Lk/_ := O_SAT P` (target MUST have type `Prop`, else `FAIL E_TYPE`). *(Boolean `Bool` equations use `O_SMT` in v1.0.)* | Verifies LRAT proof in kernel; closes `?h` or binds `@k/Lk : P`. On CaDiCaL `sat`: returns `FAIL E_CONF [WIT ...]` **ONLY** when all CNF atoms are distinct free `Prop` vars/constants (true countermodel); if Tseitin abstracted opaque atoms (e.g., `Eq`/`Le`), returns `FAIL E_UNSUP` (no `WIT`, never a false refutation). |
| **A (v1.1+ Certifiers)** | `O_RING`, `O_LIA`, `O_AUTO`, `O_SIMP` | **Token-frozen for v1.0:** `O_RING` (poly eqs on `Int`/`BV`), `O_LIA` (linear `Nat`/`Int`), `O_AUTO` (FO congruence + `L*`)—all require target `: Prop`; `O_SIMP` (`CALL @k/Lk/_ := O_SIMP t` → `RES t'`, binds `@k/Lk : Eq A t t'`, directly usable with `RW`). In v1.0, either return `E_UNSUP` (strict mode) or delegate `O_RING`/`O_LIA` to tracked-axiom `O_SMT` until v1.1+ proof-producing certifiers land. | Kernel-checked certificate in v1.1+ (or tracked-axiom fallback in v1.0); never silently trusted without logging. |
| **B (v1.0 Tracked SMT)** | `O_SMT` | **v1.0 native:** Section 4.8 `FType` + `Prop`-connective fragment via Z3/cvc5. Forms: `CALL ?h := O_SMT`, `CALL @k/Lk/_ := O_SMT P` (target MUST have type `Prop`, else `FAIL E_TYPE`). | Closes `?h` or binds target `: P` + logs tracked axiom out-of-band iff negated goal is `unsat` (else `E_CONF [WIT ...]` / `E_FUEL` / `E_UNSUP`). |
| **C (v1.0 Untrusted)** | `O_FUZZ`, `O_SYNTH` | **v1.0 native:** `CALL _ := O_FUZZ Term` (bare `?h` fuzzes `?h`'s `Prop` goal; otherwise `Term ⇐ Prop`, else `E_TYPE`/`E_UNSUP`; filters samples against decidable context hypotheses `$j` and returns `E_UNSUP` if hypotheses are undecidable); `CALL @k/Lk/_ := O_SYNTH spec` (`<= 6` AST nodes over `(lam (Code A B) P)` where `P` unfolds to a conjunction of `(Eq B (run ^0 in_i) out_i)` with ground `FType` literals `in_i`, `out_i`, plus optional `(Lt/Le (cost ^0) bound)` with ground `NatLit` `bound`; malformed spec → `E_UNSUP`). | `O_FUZZ`: `OK` (proves nothing) or `FAIL E_TEST WIT <val>` (passing all context hypotheses). `O_SYNTH`: `RES <Code>` binding `@k` or closed `Lk : (Code A B)` (never inhabits `Prop`), or `FAIL E_FUEL` if no `<= 6`-node solution exists. |

---

## 6. Verified Worked Examples

*(All 7 examples below parse under Section 3's exact LL(2) EBNF, obey all canonical literal/width/escape rules, and type-check under Section 4's invariant `$` + term-local `^` semantics.)*

### 6.1 Signed 32-Bit Branchless ReLU Synthesis (`BV32`, `_`, `O_FUZZ`, `BACK`/`BAN`, & `O_SMT`)

```text
LEARN L0 : (pi BV32 BV32) := (lam BV32 (ite (sltb ^0 (bv BV32 N0)) (bv BV32 N0) ^0))
OK
GOAL  ?0 : (sig (Code BV32 BV32) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N4)))
OK
STEP  @0 : (Code BV32 BV32) := (c_op band (c_var N0) (c_op bnot (c_op lshr (c_var N0) (c_const (bv BV32 <1F>)))))
OK
TRY   ?0 := (pair @0 (pair ?1 ?2))
OK    [ [ ] ?1 : (Eqv _ _ (run @0) L0) ; [ ] ?2 : (Lt (cost @0) N4) ; ]
CALL  _ := O_FUZZ ?1
FAIL  E_TEST WIT (bv BV32 <80000000>)
BACK  ?0
BAN   ?0 := (pair (c_op band (c_var N0) (c_op bnot (c_op lshr (c_var N0) (c_const (bv BV32 <1F>))))) (pair ?1 ?2)) WIT (bv BV32 <80000000>)
STEP  @0 : (Code BV32 BV32) := (c_op band (c_var N0) (c_op bnot (c_op ashr (c_var N0) (c_const (bv BV32 <1F>)))))
OK
TRY   ?0 := (pair @0 (pair ?1 ?2))
OK    [ [ ] ?1 : (Eqv _ _ (run @0) L0) ; [ ] ?2 : (Lt (cost @0) N4) ; ]
CALL  ?1 := O_SMT
OK    [ [ ] ?2 : (Lt (cost @0) N4) ; ]
TRY   ?2 := decide
OK
QED
OK
```

### 6.2 Pure Kernel Deduction (`Or` Commutativity via `INTRO` & `IND` — Zero Manual `elim` Motives)

```text
GOAL  ?0 : (pi Prop (pi Prop (pi (Or ^0 ^1) (Or ^1 ^0))))
OK
INTRO
OK    [ [ $0 : Prop ; ] ?1 : (pi Prop (pi (Or $0 ^0) (Or ^0 $0))) ; ]
INTRO
OK    [ [ $1 : Prop ; ] ?2 : (pi (Or $0 $1) (Or $1 $0)) ; ]
INTRO
OK    [ [ $2 : (Or $0 $1) ; ] ?3 : (Or $1 $0) ; ]
IND   $2
OK    [ [ $3 : $0 ; ] ?4 : (Or $1 $0) ; [ $3 : $1 ; ] ?5 : (Or $1 $0) ; ]
TRY   ?4 := (inr $3)
OK    [ [ $0 : Prop ; $1 : Prop ; $2 : (Or $0 $1) ; $3 : $1 ; ] ?5 : (Or $1 $0) ; ]
TRY   ?5 := (inl $3)
OK
QED
OK
```

*(Notice how closing `?4` emits `?5`'s full active `$` context—explicitly reminding a 10M model that `$3` now has type `$1` rather than `$0`!)*

### 6.3 Non-Vacuous `Int` State-Machine Invariant Proof (`INTRO`, Delta `OK`, Non-Silent Jump, & `_`)

```text
LEARN L0 : (StepRel Int) := (lam Int (lam Int (Eq _ ^1 (add ^0 (int N1)))))
OK
GOAL  ?0 : (Inv _ L0 (int N0) (lam Int (Le (int N0) ^0)))
OK
INTRO
OK    [ [ $0 : Int ; ] ?1 : (pi (Reach _ L0 (int N0) $0) (Le (int N0) $0)) ; ]
INTRO
OK    [ [ $1 : (Reach _ L0 (int N0) $0) ; ] ?2 : (Le (int N0) $0) ; ]
TRY   ?2 := ($1 (lam Int (Le (int N0) ^0)) ?3 ?4)
OK    [ [ ] ?3 : (Le (int N0) (int N0)) ; [ ] ?4 : (pi Int (pi Int (pi (Le (int N0) ^0) (pi (L0 ^0 ^1) (Le (int N0) ^1))))) ; ]
TRY   ?3 := decide
OK    [ [ $0 : Int ; $1 : (Reach _ L0 (int N0) $0) ; ] ?4 : (pi Int (pi Int (pi (Le (int N0) ^0) (pi (L0 ^0 ^1) (Le (int N0) ^1))))) ; ]
CALL  ?4 := O_SMT
OK
QED
OK
```

### 6.4 Multi-Argument `Code` DAG with `c_let` Sharing (`(x + y)^2` in Cost 2)

```text
LEARN L0 : (pi (sig BV32 BV32) BV32) := (lam (sig BV32 BV32) (mul (add (fst ^0) (snd ^0)) (add (fst ^0) (snd ^0))))
OK
GOAL  ?0 : (sig (Code (sig BV32 BV32) BV32) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N3)))
OK
STEP  @0 : (Code (sig BV32 BV32) BV32) := (c_let (c_op add (c_op fst (c_var N0)) (c_op snd (c_var N0))) (c_op mul (c_var N1) (c_var N1)))
OK
TRY   ?0 := (pair @0 (pair ?1 ?2))
OK    [ [ ] ?1 : (Eqv _ _ (run @0) L0) ; [ ] ?2 : (Lt (cost @0) N3) ; ]
CALL  ?1 := O_SMT
OK    [ [ ] ?2 : (Lt (cost @0) N3) ; ]
TRY   ?2 := decide
OK
QED
OK
```

### 6.5 Local Cut (`STEP @k : T := ?h`), Cut-Abort `BAN`, & Incremental `Code` Refinement (`c_app`)

```text
LEARN L0 : (pi BV32 BV32) := (lam BV32 (add (mul ^0 (bv BV32 N2)) (bv BV32 N1)))
OK
GOAL  ?0 : (sig (Code BV32 BV32) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N3)))
OK
STEP  @0 : (pi BV32 (Eq _ (L0 ^0) (bv BV32 N0))) := ?1
OK    [ [ ] ?1 : (pi BV32 (Eq _ (L0 ^0) (bv BV32 N0))) ; ]
CALL  _ := O_FUZZ ?1
FAIL  E_TEST WIT (bv BV32 N0)
BACK  ?1
BAN   @0 : (pi BV32 (Eq _ (L0 ^0) (bv BV32 N0))) := ?1 WIT (bv BV32 N0)
STEP  @0 : (Code BV32 BV32) := ?1
OK    [ [ ] ?1 : (Code BV32 BV32) ; ]
TRY   ?1 := (c_op add (c_app ?2 (c_var N0)) (c_const (bv BV32 N1)))
OK    [ [ ] ?2 : (Code BV32 BV32) ; ]
TRY   ?2 := (c_op shl (c_var N0) (c_const (bv BV32 N1)))
OK    [ [ ] ?0 : (sig (Code BV32 BV32) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N3))) ; ]
TRY   ?0 := (pair @0 (pair ?3 ?4))
OK    [ [ ] ?3 : (Eqv _ _ (run @0) L0) ; [ ] ?4 : (Lt (cost @0) N3) ; ]
CALL  ?3 := O_SMT
OK    [ [ ] ?4 : (Lt (cost @0) N3) ; ]
TRY   ?4 := decide
OK
QED
OK
```

### 6.6 Pure Kernel `Nat` Induction (`add x N0 = x` via `INTRO`, `IND`, `RW`, & `refl`)

Proves right-identity of `Nat` addition with **zero oracles and zero hand-written `elim` motives**—comparing directly to v6's verbose 1-shot `elim`:

```text
GOAL  ?0 : (pi Nat (Eq _ (add ^0 N0) ^0))
OK
INTRO
OK    [ [ $0 : Nat ; ] ?1 : (Eq _ (add $0 N0) $0) ; ]
IND   $0
OK    [ [ ] ?2 : (Eq _ (add N0 N0) N0) ; [ $1 : Nat ; $2 : (Eq _ (add $1 N0) $1) ; ] ?3 : (Eq _ (add (succ $1) N0) (succ $1)) ; ]
TRY   ?2 := refl
OK    [ [ $0 : Nat ; $1 : Nat ; $2 : (Eq _ (add $1 N0) $1) ; ] ?3 : (Eq _ (add (succ $1) N0) (succ $1)) ; ]
RW    $2
OK    [ [ ] ?4 : (Eq _ (succ $1) (succ $1)) ; ]
TRY   ?4 := refl
OK
QED
OK
```

*(Note: on `?3`, `(add (succ $1) N0)` ι-reduces to `(succ (add $1 N0))`, so `RW $2` rewrites `(add $1 N0) -> $1` cleanly, leaving `(Eq _ (succ $1) (succ $1))` for `refl`!)*

### 6.7 Cross-Width Bitvector Synthesis (`BV16` Byte-Swap + `BV32` Zero-Extend via `extract`, `concat`, `zext`)

```text
LEARN L0 : (pi BV16 BV32) := (lam BV16 (zext BV32 (concat (extract N7 N0 ^0) (extract N15 N8 ^0))))
OK
GOAL  ?0 : (sig (Code BV16 BV32) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N5)))
OK
STEP  @0 : (Code BV16 BV32) := (c_op zext BV32 (c_op concat (c_op extract N7 N0 (c_var N0)) (c_op extract N15 N8 (c_var N0))))
OK
TRY   ?0 := (pair @0 (pair ?1 ?2))
OK    [ [ ] ?1 : (Eqv _ _ (run @0) L0) ; [ ] ?2 : (Lt (cost @0) N5) ; ]
CALL  ?1 := O_SMT
OK    [ [ ] ?2 : (Lt (cost @0) N5) ; ]
TRY   ?2 := decide
OK
QED
OK
```

---

## 7. Practical v1.0 Blueprint (10M-Parameter Model + Rust Kernel)

| Component | Recommended v1.0 Spec | Rationale |
| :--- | :--- | :--- |
| **Architecture** | 12-layer Llama-style decoder (RoPE, RMSNorm, SwiGLU), `d_model = 256`, `n_heads = 8`, `d_ff = 704`, tied 256-token embeddings (**~9.7M params**) | Deeper-and-narrower outperforms shallow-and-wide on multi-step symbolic search; >99% of weights stay in transformer layers. |
| **Inference Harness** | **4K–8K context** with 3-zone manager (`<BOS> Z1 <Z2> Z2 <Z3> Z3`) + **LL(2) + lightweight scope/arity mask** (~120 LoC masking out-of-range `$k`/`^k`, unbound `@k`, non-next `?h`, non-canonical widths, and wrong `c_op`/`elim` arities) | Keeps context linear in search depth + lemmas; scope+arity masking eliminates almost all `E_TERM` waste at inference & RL time for near-zero cost. |
| **v1.0 Kernel (Rust)** | **~2,800–3,800 LoC:** bidirectional checker + fuel-bounded NbE (with `let` ζ, `lam`/`sig`/`Top` η, and `Eq` K-reduction) + `INTRO`/`IND`/`RW` elaborators (~250 LoC) + canonical built-ins (incl. `zext`/`sext`/`extract`/`concat`) + `decide` + pure-`Prop` CaDiCaL/LRAT `O_SAT` (~300 LoC) + Z3/cvc5 `O_SMT` FFI + `O_FUZZ`/`O_SYNTH` | Realistic v1.0 scope; deferring `Vec` removes brittle dependent-`sig` overloading, while `INTRO`/`IND`/`RW` stay outside the trusted kernel. |
| **Pre-RL Verification Gate** | Differential fuzzer (`EVAL` vs. `O_SMT` on 100K+ edge-case expressions including `w=1`, `zext`/`sext`/`extract`/`concat`, `let`, `c_app` under quantifiers, `div`/`mod` by 0) + negative soundness suite (`ex`/`Or` large elim rejected, `Eq` K-reduction stays neutral on `N0 = N1` under `Bot`, NbE fuel cap triggers `E_FUEL`, `BV N0` / non-canonical `(BV <20>)` / `BV > 4096` rejected, `Prop`-`Eq` and `pi Prop ...` rejected in `O_SMT`, omitted-hypothesis `O_SMT` `sat` returns `E_UNSUP`, uncle-jumping `FOCUS` rejected, non-closed `LEARN` and illegal `?h`/`_` positions rejected) | Mandatory before Stage-2 RL so tracked-axiom `O_SMT` and kernel edge cases cannot be exploited for reward hacking. |
| **Stage 1: Synthetic Pretraining** | ~200M–500M tokens of procedural **mutation-boundary 3-zone segments**: split each trace into contiguous teacher-forced segments *only* when `BACK` or mid-branch `LEARN` mutates an earlier zone, computing loss on `Cmd` tokens within each segment (`O(#mutations × L)` ≈ 3–5× instead of `O(T × L)` ≈ 40×) | Preserves exact inference-time 3-zone alignment (including Zone-3 RoPE shifts after mid-branch `LEARN`) at ~10× lower FLOP cost. |
| **Stage 2: Self-Play RL (GRPO)** | Turn-level GRPO / AZR-style Proposer–Solver self-play verified by the kernel (`QED` + brevity/lemma-reuse bonus, small penalty per out-of-band tracked `O_SMT` axiom, and a balanced curriculum mixing `Nat`/`List`/`Reach` tactic proofs via `INTRO`/`IND`/`RW` with `BV`/`Code` synthesis so the model cannot collapse into a Z3 wrapper). **Rollout buffer stores per-segment `(3-zone snapshot, sampled_cmd_tokens)` tuples** across every `BACK`/mid-branch `LEARN` mutation so rolled-back `TRY`/`STEP` actions still receive exact policy-gradient credit assignment. | Pushes the 10M model beyond generator heuristics while keeping GRPO log-probs 100% on-policy across Zone-3 truncations. |
