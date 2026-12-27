# TraceTT v6 — Compact Reasoning Language Spec (v1.0 Kernel & 10M-Parameter Edition)

> **Target regime:** A **~10M-parameter** pure-reasoning transformer (12 layers, `d_model = 256–320`, 256-token 1-byte vocabulary including framing tokens) trained from scratch on synthetic search traces + verifiable RL, paired with a small deterministic Rust verification kernel and fast local classical oracles.
>
> **v1.0 Implementation Scope:**
> - **Total sound core + fuel-indexed computability:** Built-in inductive & primitive suite (`Bool`, `Nat`, `Int`, `BV`, `List`, `Vec`, `Code`, `Or`, `Eq`) with canonical 1-form constructors (`true`/`false`, `succ`, `ipos`/`ineg`, `nil`/`cons`, `inl`/`inr`, `refl`). `DATA`/generic `ctor` and general-recursion `Partial`/`fix` are deferred to v2 (avoiding general positivity/GADT machinery and keeping v1.0 100% total; Turing-complete algorithms are cleanly represented and *provable* in v1.0 via fuel-indexed `Nat` `elim`, where halting/partial correctness are ordinary `Prop` statements).
> - **Phased Oracle Roadmap (Frozen 1-Byte Vocabulary):** All 8 oracle tokens are frozen in v1.0 so checkpoints stay forward-compatible. v1.0 ships with kernel-checked `decide` and `O_SAT` (LRAT-checked CaDiCaL grounded in explicit `Prop` `dne`, ~300 LoC), tracked-axiom `O_SMT` (Z3/cvc5 over `FType`, gated by differential fuzzing against `EVAL`), and untrusted `O_FUZZ`/`O_SYNTH`; `O_RING`, `O_LIA`, `O_AUTO`, and `O_SIMP` return `E_UNSUP` in strict v1.0 or run in tracked-axiom fallback mode until v1.1+ proof-producing certifiers land.
>
> **Key fixes from v5:**
> 1. **Explicit classical `dne` in `Prop` & sound core `(let T def body)`:** Grounds Tier-A LRAT `O_SAT` proofs over arbitrary `Prop` in an explicit, consistent classical rule (`dne`, sound with `Prop`-only `Or`/`ex` elimination), and replaces `BAN`'s broken `((lam T body) def)` beta-redexes with bidirectional, dependent-type-safe `(let T def body)` (topologically ordered across transitive scratch `@`-slots).
> 2. **Airtight `FOCUS` sibling guard, invariant `$` levels, & delta `OK` headers:** Restricts `FOCUS` to untouched siblings of the *same immediate parent* (preventing uncle-jumping and subtree interleaving), eliminates `$` context compaction so `$k` never shifts down any branch, and prints only newly added `$` deltas in `OK [ ... ]` headers to slash context bloat.
> 3. **High-leverage token compression (`BV8`/`BV16`/`BV32`/`BV64` + inferred `_` wildcards):** Cuts trace length by **~25% overall (up to 35% on `BV32`/`Code` tasks)** via 1-token canonical bitwidths, `_` type inference in `Eq`/`Eqv`/`Reach`/`Inv`/checking-mode `nil`, and delta `OK` headers, while deferring the unused/unprovable `Partial`/`ret`/`bind`/`fix` island to v2 (245/256 tokens used, 11 spare).
> 4. **Tightened `O_SMT`, NbE, & EBNF contracts:** Explicitly adds `sig`/`Top` η-reduction to NbE (matching `O_SMT` product flattening), requires lambda-lifting when `c_app` captures quantified `^k` in `O_SMT`, specifies `decide`'s `E_UNSUP` error and `BV N1` fuzzing, fixes `HexGe8` in `LocVar` EBNF, and clarifies `STEP @k : T := ?h` mark/rollback invariants.
> 5. **Segment-level `O(#mutations × L)` pretraining & scope+arity decoding mask:** Replaces `O(T × L)` per-turn snapshot training with exact mutation-boundary segments (~10× cheaper), documents Zone-2 `LEARN` RoPE invalidation, and upgrades the LL(2) inference mask with ~100 LoC of scope/arity tracking.

---

## 1. Two-Layer Paradigm

1. **Object Layer — Sound Dependently Typed Functional Core (Flat SSA Form):**
   - A minimal total Calculus of Inductive Constructions (`Prop : (Type N0) : (Type N1) : ...`) with **impredicative `Prop`**, definitional proof irrelevance in `Prop`, **singleton elimination** from `Prop` into `Type`, and classical **double-negation elimination (`dne`)** strictly inside `Prop`.
   - Every object-layer function is total (`elim` structural recursion); Turing-complete computation is expressed via fuel-indexed `Nat` recursion (`f : Nat -> A -> B`, executable for any concrete fuel in `EVAL` and provable via `ex Nat ...`).
   - Synthesizable/cost-bounded combinational programs are represented as first-class quoted DAG ASTs (`Code A B`) with pure curried kernel-defined `run` (semantics), `cost` (operation count), and modular composition (`c_app`).
2. **Meta/Trace Layer — Transactional Dialogic Search Machine:**
   - The LLM emits atomic commands (`GOAL`, `FOCUS`, `STEP`, `TRY`, `EVAL`, `CALL`, `LEARN`, `BACK`, `QED`) and receives immediate deterministic kernel feedback (`OK`, `RES`, `FAIL`, `WIT`, `BAN`).
   - Every trace is simultaneously a compressed Chain-of-Thought, an interactive solver session, and a replayable proof script.

---

## 2. Token Inventory (245 tokens — fits in 1 byte / 256 slots)

With a 256-token vocabulary (including model framing & zone tokens), the tied embedding matrix of a 10M-parameter model (`d_model = 256–320`) costs only **~65K–82K parameters (<0.9% of total)**.

| Category | Count | Exact Tokens |
| :--- | :---: | :--- |
| **Model Framing & Zones** | 5 | `<PAD>` `<BOS>` `<EOS>` `<Z2>` `<Z3>` |
| **Delimiters** | 10 | `(` `)` `[` `]` `<` `>` `:` `:=` `;` `\n` |
| **LLM Trace Opcodes** | 10 | `GOAL` `FOCUS` `STEP` `TRY` `EVAL` `CALL` `LEARN` `BACK` `QED` `_` |
| **Kernel Replies & Errors** | 12 | `OK` `RES` `FAIL` `WIT` `BAN` `E_TYPE` `E_UNIF` `E_TERM` `E_TEST` `E_CONF` `E_FUEL` `E_UNSUP` |
| **Core Type & Term Primitives** | 23 | `Prop` `Type` `lam` `pi` `let` `sig` `ex` `pair` `fst` `snd` `elim` `Eq` `refl` `subst` `Bot` `absurd` `dne` `Top` `unit` `Bool` `true` `false` `ite` |
| **Fast 1-Token Addresses** | 72 | `@0..@15` (SSA slots), `$0..$15` (context levels), `^0..^7` (term-local levels), `?0..?15` (holes), `L0..L15` (closed lemmas) |
| **Small Ints & Escapes** | 38 | `N0..N15` (1-token `Nat` `0..15`), `0..9` `A..F` `-` (strictly inside `<...>`), `@+` `$+` `^+` `?+` `L+` |
| **Core Subtotal** | **170** | |
| **Stdlib & Oracles** | **75** | *(Specified in Section 5 below)* |
| **Total** | **245** | *(Leaves **11 spare slots** in 1 byte for v2 `DATA`, `ctor`, `Partial`, `Option`, `Rat`, `Map`, or domain packs)* |

*(Framing tokens `<PAD>`, `<BOS>`, `<EOS>`, `<Z2>`, `<Z3>` are harness-level sequence markers outside `Cmd`/`Reply` EBNF: a 3-zone input snapshot is formatted `<BOS> Zone1 <Z2> Zone2 <Z3> Zone3`, ending with `<EOS>` after `QED\nOK\n`.)*

---

## 3. Strictly LL(2) Formal Grammar

Command, reply, and `CallTail` parsing is LL(1); parenthesized `Term` forms and `SignedLit` require 2-token lookahead. Multi-digit literals are enclosed in `<...>`. No whitespace token or precedence table is required.

```ebnf
Trace         ::= Turn+
Turn          ::= Cmd '\n' Reply '\n'

(* --- LLM-emitted commands --- *)
Cmd           ::= 'GOAL'  Hole ':' Term                        (* initial goal ?0 ONLY; once per trace *)
                | 'FOCUS' Hole                                 (* switch to untouched sibling of same parent *)
                | 'STEP'  Slot ':' Term ':=' Term              (* local let-binding OR local cut ':= ?h' *)
                | 'TRY'   Hole ':=' Term                       (* refine hole; push rollback frame *)
                | 'EVAL'  Term [ NatLit ]                      (* normalize pure term in active hole ctx + fuel *)
                | 'CALL'  CallTail                             (* invoke classical oracle *)
                | 'LEARN' Lemma ':' Term ':=' Term             (* MUST be closed: no @i, $i, or ?h *)
                | 'BACK'  Hole                                 (* rollback Zone 3 stack to mark(Hole) *)
                | 'QED'                                        (* succeeds iff 0 open holes remain *)

CallTail      ::= Hole ':=' ProofOracle                        (* solve open hole ?h directly via oracle *)
                | (Slot | Lemma) ':=' NonFuzzOracle Term       (* bind oracle result to @k or closed Lk *)
                | '_' ':=' ( 'O_FUZZ' Term                     (* bare Hole ?h fuzzes ?h's goal Prop *)
                           | NonFuzzOracle Term )              (* discard result; check/print only *)

(* --- Kernel-emitted replies --- *)
Reply         ::= 'OK'   [ '[' GoalItem+ ']' ]                 (* spawned subgoals with newly added $ deltas *)
                | 'RES'  Term
                | 'FAIL' ErrCode [ 'WIT' Term ]
                | 'BAN'  Hole ':=' Term [ 'WIT' Term ]         (* let-shared failed TRY + optional witness *)

GoalItem      ::= '[' (CtxVar ':' Term ';')* ']' Hole ':' Term ';'
ErrCode       ::= 'E_TYPE' | 'E_UNIF' | 'E_TERM' | 'E_TEST' | 'E_CONF' | 'E_FUEL' | 'E_UNSUP'

(* --- Core terms (prefix, strictly LL(2)) --- *)
Term          ::= Atom
                | '(' 'Type' NatLit ')'                        (* universe Type_n *)
                | '(' 'BV'   PosLit ')'                        (* non-standard width w in [1..4096] \ {8,16,32,64} *)
                | '(' 'bv'   BVWidth NatLit ')'                (* bitvector literal, 0 <= val < 2^w *)
                | '(' 'int'  SignedLit ')'                     (* explicit Int literal *)
                | '(' 'nil'  Term ')'                          (* empty list (nil A) or checking-mode (nil _) *)
                | '(' 'lam'  Term Term ')'                     (* binds next term-local level ^k : A *)
                | '(' 'pi'   Term Term ')'                     (* Π (^k : A). B *)
                | '(' 'let'  Term Term Term ')'                (* (let T def body): binds ^k : T := def *)
                | '(' 'sig'  Term Term ')'                     (* Σ (^k : A). B  in Type *)
                | '(' 'ex'   Term Term ')'                     (* ∃ (^k : A). P  in Prop *)
                | '(' 'pair' Term Term ')'                     (* checked against sig / And / ex *)
                | '(' 'fst'  Term ')' | '(' 'snd' Term ')'     (* sig & And ONLY; forbidden on ex *)
                | '(' 'inl'  Term ')' | '(' 'inr' Term ')'     (* Or intro (checking mode) *)
                | '(' 'ite'  Term Term Term ')'                (* if cond then t else e *)
                | '(' 'Eq'   Term Term Term ')'                (* Eq A lhs rhs (A may be '_' if inferable) *)
                | '(' 'subst' Term Term Term ')'               (* rewrite P x -> P y using eq : Eq A x y *)
                | '(' 'absurd' Term Term ')'                   (* absurd TargetType proof_of_Bot *)
                | '(' 'dne'  Term ')'                          (* checking mode against P : Prop; checks ¬¬P *)
                | '(' 'elim' Term Term Term+ ')'               (* motive, scrutinee, 1 case per ctor *)
                | CodeExpr                                     (* checked against (Code A B) *)
                | '(' Term Term+ ')'                           (* function application *)

(* --- Quoted first-order DAG AST sub-grammar (valid ONLY where checked against Code A B) --- *)
CodeExpr      ::= '(' 'c_var'   NatLit ')'                     (* reads Δ[k]: N0 = input, N1+ = c_let *)
                | '(' 'c_const' ScalarLit ')'                  (* scalar ground FType literal *)
                | '(' 'c_let'   CodeExpr CodeExpr ')'          (* pushes e1 onto Δ for e2 *)
                | '(' 'c_op'    CodeOp CodeExpr+ ')'           (* first-order primitive or pair/fst/snd *)
                | '(' 'c_app'   Term CodeExpr ')'              (* compose Term:(Code T1 T2) on e:T1 *)

ScalarLit     ::= 'true' | 'false' | NatLit
                | '(' 'int' SignedLit ')' | '(' 'bv' BVWidth NatLit ')'

BVStdWidth    ::= 'BV8' | 'BV16' | 'BV32' | 'BV64'
BVWidth       ::= BVStdWidth | PosLit                          (* canonical: MUST use BVStdWidth for 8/16/32/64 *)

Atom          ::= Slot | CtxVar | LocVar | Hole | Lemma | NatLit | BVStdWidth | StdSym
                | 'Prop' | 'Bot' | 'Top' | 'unit' | 'Bool' | 'true' | 'false'
                | 'refl' | 'decide' | '_'                      (* '_' valid ONLY in inferable type positions *)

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
                | 'ite'  | 'pair' | 'fst'  | 'snd'

StdSym        ::= 'add'  | 'sub'  | 'mul'  | 'div'  | 'mod'
                | 'ltb'  | 'leb'  | 'sltb' | 'sleb' | 'eqb'
                | 'band' | 'bor'  | 'bxor' | 'bnot' | 'shl' | 'lshr' | 'ashr'
                | 'And' | 'Or' | 'Not' | 'Iff' | 'cong' | 'sym' | 'trans'
                | 'Nat' | 'succ' | 'Int' | 'ipos' | 'ineg' | 'Lt' | 'Le' | 'sLt' | 'sLe'
                | 'List' | 'Vec' | 'cons' | 'len' | 'get' | 'vget' | 'set' | 'map' | 'fold' | 'zip' | 'slice'
                | 'Code' | 'run' | 'cost' | 'StepRel' | 'Reach' | 'Inv' | 'Eqv'
```

*(Canonical literal, escape, & DoS-cap rules enforced by parser: `0..15` MUST use `N0..N15`; negative integers use `<-1>`..`<-F>`, `<-10>`..; no leading zeros anywhere; bitwidths 8, 16, 32, 64 MUST use `BV8`/`BV16`/`BV32`/`BV64` rather than `(BV N8)`/`(BV <10>)`/`(BV <20>)`/`(BV <40>)` both as types and inside `(bv w val)`; `@+`, `$+`, `?+`, `L+` require `>= <10>` and `^+` requires `>= <8>`. To prevent RL OOM attacks, v1.0 caps `BV` width at `1 <= w <= 4096` and hex literals at `<= 1024` hex digits, returning `FAIL E_UNSUP` if exceeded.)*

**Exact `ErrCode` Contract:**
- `E_TYPE`: Type mismatch, ill-typed term, dangling `^k`/`$j`, forbidden `Prop`→`Type` elimination, illegal `_` wildcard position or uninferable `_`, or invalid literal (`bv` overflow).
- `E_UNIF`: Conversion/definitional equality failure (`refl` LHS ≢ RHS, `TRY` term type fails to match hole goal, or nonlinear/dependent hole violation).
- `E_TERM`: Meta/trace protocol error (parse error, non-canonical literal/width, duplicate `GOAL`, illegal `?h` placement, `FOCUS` violation, unknown/closed hole, invalid `BACK`, rebinding live `@k`, non-closed `LEARN`/`CALL Lk`, `QED` with open holes).
- `E_TEST`: Untrusted counterexample from `O_FUZZ` (accompanied by `WIT`).
- `E_CONF`: Formal refutation/counterexample (`O_SMT` `sat`, `O_SAT` satisfiable negation, `decide` evaluating to `false`).
- `E_FUEL`: Step/time budget exhausted (NbE typechecking in `TRY`/`STEP`/`LEARN`/`GOAL`, `EVAL`, `O_SIMP`, `O_AUTO`, `O_SYNTH`) or Z3 `unknown`.
- `E_UNSUP`: Term outside the supported decidable/oracle fragment (non-ground/unsupported `Prop` passed to `decide`, `List`/`Prop`-`Eq` passed to `O_SMT`, non-`Prop` hole passed to `O_FUZZ`, `BV > 4096`, or v1.1+ oracle disabled in strict v1.0 mode).

---

## 4. Core Semantics & Soundness Invariants

### 4.1 Universe Rules, Impredicative `Prop`, Singleton Elimination, & Classical `dne`
- **Sort hierarchy:** `Prop : (Type N0)`, `(Type i) : (Type (i+1))` (no implicit cumulativity in v1; built-in combinators `Eq`, `cong`, `sym`, `trans`, `List`, `Vec`, `StepRel`, `Reach`, `Inv`, `Eqv` are **universe-polymorphic** in the kernel and instantiate their sort level automatically from type arguments. User `LEARN` lemmas do not have universe variables in v1.0; because `Prop` is impredicative, `Prop`-returning lemmas over `(Type N0)` still live in `Prop`, while generic `Type`-returning helpers are instantiated at concrete universe levels).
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
- **Proof irrelevance, singleton elimination, & classical `dne`:**
  - `Prop` has definitional proof irrelevance (`p1 ≡ p2 : P` whenever `P : Prop`).
  - Eliminating a `Prop` value into `Type` is permitted **only** for subsingleton types (`Bot` via `absurd`, `Top`, `And` via `fst`/`snd`, and `Eq` via `subst`/`elim`).
  - `fst`/`snd` are **forbidden on `ex`** (`E_TYPE`). Both `ex` and `Or` may be eliminated via `elim` **only when the motive returns `Prop`**.
  - **Explicit classical `dne`:** `(dne pf)` operates in checking mode against any `P : Prop` and checks `pf ⇐ (Not (Not P))` (i.e., `(pi (pi P Bot) Bot)`). Because `Or` and `ex` cannot eliminate into `Type`, `dne` (and `O_SAT` LRAT refutations grounded in `dne`) is 100% consistent with impredicative `Prop` and definitional proof irrelevance (matching Lean 4's `Classical.byContradiction`). Note that eliminating a `dne`/`O_SMT`-proved `Eq` into `Type` stays neutral (opaque) during NbE reduction, which preserves logical consistency.

### 4.2 Context Levels (`$`) + Term-Local Levels (`^`)
TraceTT v6 strictly separates **goal-context hypotheses** from **term-local binders**:
- **Context hypotheses (`$0..$(d-1)`):** Free variables from the focused hole's ancestor context chain. They are **strictly monotonic and never compacted or shifted** down a branch or when entering `lam`/`pi`/`let`/`sig`/`ex`.
- **Term-local binders (`^0, ^1, ...`):** Every top-level `Term` in a command or `GoalItem` starts at `local_depth = 0`. Entering a `lam`/`pi`/`let`/`sig`/`ex` binds `^local_depth` and increments `local_depth` for its body (leaving earlier `^0..^(local_depth-1)` unchanged). Referencing `^k` with `k >= local_depth` returns `FAIL E_TYPE`.
- **Lossless internal bijection:** Internally in Rust, bound variables are stored as standard De Bruijn indices (`idx = local_depth - 1 - k` on parse; `k = local_depth - 1 - idx` on print). Sibling branches such as `(elim ... (lam $0 (inr ^0)) (lam $1 (inl ^0)))` both start cleanly at `^0`, and closed lemmas `L*` use only `^k` and require zero shifting on unfolding.
- **Delta subgoal opening:** When `TRY` places a fresh hole `?h` under `m` local binders `^0..^(m-1)` inside a parent hole `?p` whose context depth is `d`, those `m` binders are opened as `$d..$(d+m-1)`. The kernel's `OK [ ... ]` reply prints **only the newly added delta** `[ $d : T_d ; ... ; $(d+m-1) : T_(d+m-1) ; ]` (or `[ ]` when `m = 0`), because `$0..$(d-1)` are already visible in `?p`'s ancestor `OK` frames on Zone 3 and never shift.

### 4.3 Unambiguous Bidirectional Typing, `(let T def body)`, Wildcard `_`, & Checking Atoms
- **Zero literal/overloading ambiguity:**
  - Every base literal synthesizes a unique type: `NatLit : Nat`, `(int SignedLit) : Int`, `(bv w v) : w` (`BV8`/`BV16`/`BV32`/`BV64` or `(BV w)`), `(nil A) : (List A)`, `true`/`false : Bool`, `unit : Top`.
- **Transparent local `(let T def body)`:**
  - Checks `T` is a valid type (`T : s`) and checks `def ⇐ T` (propagating checking mode into `def`, so `CodeExpr`, `pair`, `inl`, `inr`, `refl`, `decide`, `dne` are all valid `def`s).
  - Binds `^local_depth : T := def` transparently (ζ-reducible to `def` during conversion, supporting dependent types).
  - **Checking mode against `U`:** checks `body ⇐ U`.
  - **Synthesis mode:** synthesizes `body ⇒ U` and returns `U[def / ^local_depth]` so `^local_depth` never escapes scope.
- **Inferred type wildcard `_`:**
  - `_` is legal inside `Term` **ONLY** in the following type-argument positions (else `FAIL E_TYPE`):
    - `(Eq _ x y)`: synthesizes `A` from `x` (fallback `y` if `x` is checking-only; `FAIL E_TYPE` if neither synthesizes).
    - `(Eqv A? B? f g)` where either or both of `A?`, `B?` may be `_`: synthesizes `(pi A B)` from `f` (fallback `g`; `FAIL E_TYPE` if neither synthesizes a non-dependent arrow `A -> B`), checking any explicit non-`_` slot against `A` or `B`.
    - `(Reach _ R s0 s)` and `(Inv _ R s0 P)`: synthesizes `S` from `s0` (fallback `s` for `Reach`, or domain of `R`/`P`).
    - `(nil _)`: valid **only in checking mode** against `(List A)`.
  - **Canonical printer policy:** When printing `OK [ ... ]` or `RES`, the kernel emits `_` for inferable type arguments in `Eq`/`Eqv`/`Reach`/`Inv` whenever bidirectional elaboration deterministically re-infers the exact same type, and prints explicit types otherwise.
- **Special forms vs. first-class `StdSym`s:**
  - Parenthesized special forms (`let`, `fst`, `snd`, `inl`, `inr`, `pair`, `ite`, `nil`, `Eq`, `subst`, `absurd`, `dne`, `elim`) are **not** `Atom`s; to pass one to a higher-order function like `map`, eta-wrap it (e.g., `(map (lam (sig Nat Nat) (fst ^0)) xs)`).
  - Overloaded/polymorphic `StdSym`s (`add..mod`, `ltb..eqb`, `band..ashr`, `cons`, `len`, `get`, `vget`, `set`, `map`, `fold`, `zip`, `slice`, `cong`, `sym`, `trans`, `run`, `cost`) elaborate cleanly in two modes:
    1. **Applied `(op a1 ... ak)`:** The carrier-bearing operand synthesizes first—`a1` for arithmetic/bitwise/order/`cons`/`get`/`vget`/`set`/`zip`/`slice`, `coll` (and `init` for `fold`) for `map`/`fold`, `eq` for `sym`/`trans`/`cong`. For `Code`: 1-arg `(run c)` and `(cost c)` synthesize `c ⇒ (Code A B)` (returning `pi A B` and `Nat` respectively); 2-arg `(run c x)` synthesizes `c` when `c` synthesizes, or synthesizes `x ⇒ A` then `Γ; [A] ⊢ c ⇒ B` when `c` is a `CodeExpr`. Partial application of a binary/ternary op (e.g., `(add N1)`) synthesizes `Nat -> Nat` once `a1` synthesizes `Nat`.
    2. **Bare `StdSym` in checking mode** (e.g., `(fold add N0 xs)` or `(map len xss)`): resolves directly from the expected function type. A bare overloaded `StdSym` in pure synthesis mode returns `FAIL E_TYPE`.
- **Explicitly checking-mode forms:** `pair`, `inl`, `inr`, `refl`, `decide`, `dne`, `(nil _)`, and `CodeExpr` operate in checking mode. `(ite c t e)` checks `c : Bool`, propagates any expected type into both branches (or synthesizes `t` and checks `e` in inference mode). For `(elim motive scrutinee cases...)`, `scrutinee` synthesizes first to select the inductive type, `motive` synthesizes its target sort, and each case is checked against the instantiated `motive`.
- **Explicitly allowed `?h` hole positions:** A `Hole` `?h` is legal **ONLY** in: (1) command targets (`GOAL ?0`, `FOCUS ?h`, `BACK ?h`, `CALL ?h := ProofOracle`), (2) bare argument to `CALL _ := O_FUZZ ?h`, (3) the RHS of `TRY ?h := t`, or (4) the bare RHS of a local cut `STEP @k : T := ?h`. Any `?h` anywhere else (`EVAL`, `LEARN`, `CALL @k/Lk`, `GOAL` type, non-bare `STEP`) returns `FAIL E_TERM`.
- **`STEP Slot ':' Term ':=' Term` (transparent local binding & local cut):**
  - Rebinding an already-live `Slot` in scope returns `FAIL E_TERM`.
  - **Direct binding:** If RHS is hole-free, checks RHS against `T`, binds `Slot` as a transparent (δ-reducible) local let-binding in the active hole `?p`'s scope (recording `mark(?p)` if unset), and replies `OK`.
  - **Local cut (`STEP @k : T := ?h`):** If RHS is a single fresh monotonic hole `?h`, registers a pending cut in the active hole `?p` (**setting `mark(?p)` if unset, NOT `mark(?h)`**), spawns and focuses `?h : T` (inheriting `?p`'s `$` context and live `@`-slots), and replies `OK [ [ ] ?h : T ; ]`. While `?h` is unsolved, `@k` is locked (unusable) and `FOCUS` cannot leave `?h`'s subtree (`BACK ?p` remains legal at any time to abort the cut). Once `?h`'s subtree closes, `@k` binds transparently to `?h`'s solved term in `?p` (and its future descendants) and focus returns to `?p`.
- **`refl` & `decide`:**
  - `refl` checks against `(Eq A lhs rhs)` and succeeds iff `lhs ≡ rhs` definitionally (within NbE fuel).
  - **`decide` & `EqType`:** Define `EqType` inductively as `Bool`, `Nat`, `Int`, `(BV w)` (including `BVStdWidth`), `(List A)` and `(Vec A n)` for `A ∈ EqType`, and non-dependent `(sig A B)` for `A, B ∈ EqType` (excluding `Prop`, `Type`, `pi`, and `Code`). Both `eqb` and `decide` are restricted to `EqType`: `decide` checks against `P : Prop` and succeeds iff `P` is a quantifier-free combination (`And`, `Or`, `Not`, `Iff`, `Top`, `Bot`) of ground comparisons (`Eq`, `Lt`, `Le`, `sLt`, `sLe`) over `EqType` (where `Eq (Vec A n) u v` compares `fst` via proof irrelevance, and concrete `run`/`cost` applications reduce to `FType`/`Nat`) that evaluates to `true`. Ground evaluation to `false` returns `FAIL E_CONF`; non-ground or unsupported `Prop` returns `FAIL E_UNSUP`.

### 4.4 Trace Lifecycle, Tree-Scoped `@`-Slots, Strict DFS `FOCUS`/`BACK`, & Sound `let`-Shared `BAN`
- **Single root `GOAL` & pre-`GOAL` phase:** Before `GOAL ?0 : T`, only closed `LEARN` and `CALL Lk` definitions are allowed (living permanently in Zone 1; any other command before `GOAL ?0` returns `FAIL E_TERM`). Issuing a second `GOAL` or rebinding an already-defined `Lk` returns `FAIL E_TERM`.
- **Tree-scoped `@`-slots:** A `STEP @k` or `CALL @k` runs in the focused hole `?h`'s context and stays visible to `?h` and all descendant subgoals spawned by `TRY ?h` until `?h`'s entire subtree closes or rolls back. Kernel `OK [ ... ]` goal headers print `@k` instead of unfolding large terms.
- **Strict closedness of `LEARN` & `CALL Lk`:** Both `LEARN Lk : T := pf` and `CALL Lk := Oracle P` MUST contain **zero `$i`, zero `@i`, and zero `?h`** (checked in empty context `∅`; only `^k` local binders allowed; else `FAIL E_TERM`) and append permanently to Zone 2 (or Zone 1 if before `GOAL ?0`).
- **Linear fresh holes & witness-first discipline:** Every `?k` introduced in `TRY ?h := t` (or `STEP @k : T := ?h`) MUST be fresh, appear **at most once** in `t`, and follow monotonic allocation (`?next`, `?next+1`, ...). On `BACK`, `?next` rolls back with the Zone-3 stack so reused hole IDs stay in fast 1-token `?0..?15` (hole tokens printed inside `BAN` are inert skeleton placeholders, not live holes). A `TRY` may NOT place a new hole `?k` in a position upon which a sibling hole's type depends (e.g., first component of `sig`/`ex` or a type argument used by another hole; else `FAIL E_UNIF`).
- **Strict DFS sibling `FOCUS` & chronological stack-mark `BACK`:**
  - After `GOAL ?0`, `TRY`, or `STEP @k : T := ?h`, focus defaults to the first newly spawned open hole (or the next remaining open hole in DFS pre-order when a hole closes).
  - **Active-focus enforcement:** `TRY ?h`, `CALL ?h := ProofOracle`, and `CALL _ := O_FUZZ ?h` MUST target the currently focused hole `?cur` (else `FAIL E_TERM`).
  - **`FOCUS ?h` sibling guard:** Switching focus from `?cur` to `?h` is permitted **ONLY if**: (a) `?h != ?cur` (no self-focus loops), (b) `?cur` is **untouched** (no committed state-mutating turns on `?cur`), AND (c) `?h` is an **open sibling spawned by the exact same immediate parent `TRY`** as `?cur` (never jumping out of an open subtree or local cut to an uncle; else `FAIL E_TERM`). This guarantees strict DFS non-interleaving on Zone 3.
  - **Transactional `FAIL` & `mark(?h)` lifecycle:** Failed turns (`FAIL ...`) and read-only turns (`EVAL`, `CALL _ := ...`, `FOCUS`) do **not** mutate kernel state, do **not** mark `?cur` as touched, and do **not** set `mark(?h)` (though a `FAIL E_TEST`/`E_CONF` caches its `WIT` on `?cur` for an ancestor's `BAN`). Every hole `?h` records `mark(?h)` as the Zone-3 stack index of the **first committed state-mutating turn touching `?h`** (successful `STEP`/`CALL @k` while focused on `?h`, or successful `TRY ?h` / `CALL ?h` itself; note that `STEP @k : T := ?h` touches the *parent* `?p`, not `?h`) since `?h` was spawned or last rolled back.
  - **`BACK ?h` semantics:** Requires `mark(?h)` to be active on Zone 3 (else `FAIL E_TERM`). Truncates Zone 3 **strictly back to `mark(?h)`**, restoring exact kernel state at that stack index—rolling back all turns chronologically after `mark(?h)` (including `?h`'s pre-`TRY` scratch `@`-slots, `TRY ?h`, any child holes/cuts, any descendant `BAN`s, any chronologically later sibling turns, and—if `?h` was a solved local cut `STEP @k : T := ?h` followed by later turns on `?p`—re-locking `@k`, un-refining `?p`, and reopening `?h`).
  - **Sound, linear-size, `let`-shared `BAN`:** If `TRY ?h := t` was in the truncated suffix, the kernel constructs `compact(t)` by collecting all discarded scratch `@`-slots transitively referenced by `t` in topological dependency order (ancestor `@`-slots from `?p` remain live in `?p`'s frame and stay unexpanded):
    - Any discarded scratch `@`-slot referenced **once** across the remaining term is inlined directly.
    - Any discarded scratch `@`-slot referenced **≥2 times** is bound once via an enclosing core `(let T <def> <body>)` in topological order (outermost = earliest dependency, shifting existing `^k` capture-avoidingly via internal De Bruijn indices).
    - Because `let` propagates checking mode and ζ-reduces in dependent types, `compact(t)` is always **well-typed and linear-size** (strictly DAG-preserving).
    - The kernel replies with and appends `BAN ?h := compact(t) [WIT w]` (attaching `WIT w` only from a `FAIL E_TEST`/`E_CONF` targeting `?h` or a direct descendant) to `?h`'s parent frame (Zone 2 for root `?0`; `?p`'s Zone-3 frame for a child `?h` spawned by `?p` or a local cut inside `?p`). If only scratch turns were truncated (no `TRY ?h`), it replies `OK` with no `BAN`.
- **3-Zone Context Layout:**
  - **Zone 1 (`<BOS> ...`, static, permanently KV-cached):** Problem specs (`L0..`) and initial `GOAL ?0`.
  - **Zone 2 (`<Z2> ...`, monotonic, append-only):** Closed `LEARN`/`CALL Lk` lemmas + root `BAN ?0` fingerprints.
  - **Zone 3 (`<Z3> ...`, stack, prefix-truncated on `BACK`):** Live `TRY`/`FOCUS`/`STEP`/`CALL` turns + child `BAN`s on the active branch.
  - *KV-cache note:* Root `BAN ?0` appends to Zone 2 only when Zone 3 is already empty (zero extra invalidation). Mid-branch `LEARN`/`CALL Lk` appends to Zone 2 and shifts Zone 3's RoPE positions (requiring a Zone-3 KV recompute, which is rare).

### 4.5 Sound, Modular `Code`, `run`, `cost`, and `c_app`
- **First-order value types (`FType`):** `Bool`, `Nat`, `Int`, `(BV w)` (`1 <= w <= 4096`, including `BV8`/`BV16`/`BV32`/`BV64`), and non-dependent product `(sig A B)` where `A, B ∈ FType` (`B` does not mention `^0`).
- **`Code A B` typing judgment (`Γ; Δ ⊢ e ⇒ T` / `Γ; Δ ⊢ e ⇐ T`):**
  - Checking a `CodeExpr` `e` against `(Code A B)` requires `A, B ∈ FType`, initializes `Δ = [A]`, and checks `Γ; Δ ⊢ e ⇐ B`:
    - `(c_var k)`: requires `k < len(Δ)` (unbounded `NatLit`); synthesizes `Δ[k]`.
    - `(c_const v)`: requires `v` to be a **scalar** ground `FType` literal (`Bool`, `Nat`, `Int`, `(bv w val)`); synthesizes its type (build constant pairs via `(c_op pair ...)`).
    - `(c_let e1 e2)`: synthesizes `e1 ⇒ T1`, extends `Δ' = Δ ++ [T1]`, checks/synthesizes `e2` under `Δ'`.
    - `(c_app f e)`: modular composition of an object-layer `Term` `f : (Code T1 T2)` (which may be `@k`, `Lk`, a `CodeExpr`, or a fresh hole `?h` in checking mode!) applied to `e : T1`:
      - **Synthesis mode** (when `f` synthesizes `(Code T1 T2)`): checks `e ⇐ T1` and synthesizes `T2`.
      - **Checking mode** (when `f` is a hole `?h` or checking-only term against expected `T2`): synthesizes `e ⇒ T1` and checks `f ⇐ (Code T1 T2)`.
    - `CodeOp` arities & carriers: **unary** (`bnot`, `fst`, `snd`), **binary** (`add`, `sub`, `mul`, `div`, `mod`, `ltb`, `leb`, `sltb`, `sleb`, `eqb`, `band`, `bor`, `bxor`, `shl`, `lshr`, `ashr`, `pair`), **ternary** (`ite`). Each `CodeOp` inherits Section 5.2's exact carrier restrictions (e.g., `band..bnot` on `BV`/`Bool` only; `shl..ashr` and `sltb`/`sleb` on `BV` only; `add..mod` and `ltb`/`leb` on `Nat`/`Int`/`BV` only; `eqb` on any `FType`).
    - `(c_op pair e1 e2)`: in checking mode against `(sig T1 T2)`, checks `e1 ⇐ T1` and `e2 ⇐ T2` (allowing holes in both halves); in synthesis mode, synthesizes `e1 ⇒ T1`, `e2 ⇒ T2`, and `(sig T1 T2)`.
    - `(c_op fst e)` / `(c_op snd e)`: synthesize `e ⇒ (sig T1 T2)` and project `T1` / `T2`.
    - `(c_op ite c t f)`: checks `c ⇐ Bool`; in checking mode against `T`, checks `t ⇐ T` and `f ⇐ T`; in synthesis mode, synthesizes `t ⇒ T` and checks `f ⇐ T`.
    - **Same-carrier `CodeOp`s (`add..mod`, `band..ashr`):** In checking mode against `T ∈ FType`, propagate `T` into all operands (so checking-only `(c_app ?h ...)` works in *any* operand position!). In synthesis mode, synthesize carrier `T` from the first synthesizing operand (left-to-right) and check remaining operands against `T`.
    - **Comparison `CodeOp`s (`ltb`, `leb`, `sltb`, `sleb`, `eqb`):** Result is `Bool`; synthesize carrier `T` from `e1` (or fallback `e2` if `e1` is checking-only) and check the other operand against `T`.
- **Curried `run` and syntactic `cost`:**
  - `run : Π {A B : FType}, (Code A B) -> A -> B` evaluates `e` in `env = [x]`, with `run (c_app f e) x ≡ run f (eval_code e [x])`.
  - `cost : Π {A B : FType}, (Code A B) -> Nat` structurally counts non-plumbing `c_op` nodes (excluding zero-cost `pair`/`fst`/`snd`, `c_let`, and `c_app` plumbing, while recursively summing `cost f + cost e` on `c_app`).

### 4.6 Built-in Inductives, Exact `elim` Rules, Fuel-Bounded NbE, & `EVAL`
- **Exact `(elim motive scrutinee cases...)` signatures:**
  - `Bool` (`motive : Bool -> s`, 2 cases): `c_true : motive true`, `c_false : motive false`.
  - `Nat` (`motive : Nat -> s`, 2 cases): `c_zero : motive N0`, `c_succ : Π n:Nat, motive n -> motive (succ n)`.
  - `Int` (`motive : Int -> s`, 2 cases): `c_pos : Π n:Nat, motive (ipos n)`, `c_neg : Π n:Nat, motive (ineg n)`. Backed by `BigInt`: `(int n)` (`n >= 0`) parses to `(ipos n)` and `(int <-k>)` (`k >= 1`) parses to `(ineg (k - 1))`.
  - `List A` (`motive : List A -> s`, 2 cases): `c_nil : motive (nil A)`, `c_cons : Π h:A, Π t:List A, motive t -> motive (cons h t)`.
  - `Or P Q` (**`motive : Or P Q -> Prop` ONLY**, 2 cases): `c_inl : Π p:P, motive (inl p)`, `c_inr : Π q:Q, motive (inr q)`.
  - `ex A P` (**`motive : ex A P -> Prop` ONLY**, 1 case): `c_ex : Π a:A, Π p:P a, motive (pair a p)`.
  - `Eq A x y` (`motive : Π y:A, Eq A x y -> s`, 1 case, into `Prop` or `Type`): `c_refl : motive x refl`. Shorthand `(subst P eq pf)` takes `P : A -> s`, `eq : (Eq A x y)`, `pf : (P x)` → `(P y)` (left-to-right).
- **Refinement `Vec` & opaque `BV`:**
  - `BV w` (`1 <= w <= 4096`) is backed by `BigUint mod 2^w`, opaque to `elim` (reasoned about via `decide`, `O_RING`, `O_SMT`).
  - `Vec A n` is transparently defined as `(sig (List A) (Eq Nat (len ^0) n))`.
- **Fuel-bounded NbE & `EVAL`:**
  - Definitional equality (`≡`) performs β, δ (`@`/`L*`), ζ (`let`), ι (constructors/stdlib), **η (for `lam`, `sig` surjective pairing `p ≡ pair (fst p) (snd p)`, and `Top` `u ≡ unit`)**, and `Prop` proof irrelevance (`p1 ≡ p2 : P`).
  - To prevent `BigUint`/`Nat`-`elim` DoS during RL, NbE enforces a step cap during typechecking (default `50,000` reductions), returning `FAIL E_FUEL` if exceeded.
  - `EVAL t [fuel]` (default fuel `10,000`) normalizes pure terms via NbE in the active hole's context and returns `RES <val>` (or `FAIL E_FUEL` if the budget is exhausted).
- **Canonical ground literal printing:** When printing `OK`, `RES`, or `WIT`, the kernel always prints closed ground `Nat` values as canonical `NatLit` (`N0..N15` or `<HexPos>`, never nested `succ`), closed ground `(ipos n)` as `(int n)` and `(ineg n)` as `(int <-(n+1)>)` (keeping `ipos`/`ineg` only for symbolic arguments), and bitvectors of widths 8/16/32/64 using `BV8`/`BV16`/`BV32`/`BV64`.

### 4.7 Exact Symbolic ι-Reduction Rules (NbE Contract)
To guarantee inductive proofs over `Nat`/`List`/`Vec` never get stuck and the Rust kernel never panics in inconsistent contexts (note: any positive `PosLit k >= 1` matches `succ (k - 1)` during ι-reduction and `Nat` `elim`, and `(int n)` / `(int <-k>)` are canonical sugar for `(ipos n)` / `(ineg (k - 1))` so `(Eq _ (int <-1>) (ineg N0))` holds by `refl`):
- **`Bool`:** `ite true t e ≡ t`; `ite false t e ≡ e`; `bnot true ≡ false`; `bnot false ≡ true`; `band true y ≡ y`; `band false y ≡ false`; `bor true y ≡ true`; `bor false y ≡ y`; `bxor true y ≡ bnot y`; `bxor false y ≡ y`; `eqb` reduces on ground `Bool` pairs.
- **`Nat` (left-constructor ι-reduction + `BigUint` ground fast-path):**
  - `add N0 y ≡ y`; `add (succ x) y ≡ succ (add x y)`.
  - `sub N0 y ≡ N0`; `sub x N0 ≡ x`; `sub (succ x) (succ y) ≡ sub x y`.
  - `mul N0 y ≡ N0`; `mul (succ x) y ≡ add y (mul x y)`.
  - `div x N0 ≡ N0`; `mod x N0 ≡ x` (non-zero ground pairs reduce via `BigUint`).
  - `ltb x N0 ≡ false`; `ltb N0 (succ y) ≡ true`; `ltb (succ x) (succ y) ≡ ltb x y`.
  - `leb N0 y ≡ true`; `leb (succ x) N0 ≡ false`; `leb (succ x) (succ y) ≡ leb x y`.
  - `eqb N0 N0 ≡ true`; `eqb N0 (succ y) ≡ false`; `eqb (succ x) N0 ≡ false`; `eqb (succ x) (succ y) ≡ eqb x y`.
- **`Int` & `BV w`:** Ground literals reduce via `BigInt` / `BigUint mod 2^w` (matching Section 4.8); `Int` `elim` reduces on `ipos`/`ineg`; symbolic `Int`/`BV` arithmetic stays neutral (reasoned via `O_LIA`/`O_RING`/`O_SMT`).
- **`List A`:**
  - `len (nil A) ≡ N0`; `len (cons h t) ≡ succ (len t)`.
  - `get (nil A) i d ≡ d`; `get (cons h t) N0 d ≡ h`; `get (cons h t) (succ i) d ≡ get t i d`.
  - `set (nil A) i v ≡ nil A`; `set (cons h t) N0 v ≡ cons v t`; `set (cons h t) (succ i) v ≡ cons h (set t i v)`.
  - `map f (nil A) ≡ nil B`; `map f (cons h t) ≡ cons (f h) (map f t)`.
  - `fold f init (nil A) ≡ init`; `fold f init (cons h t) ≡ fold f (f init h) t`.
  - `zip (nil A) ys ≡ nil (sig A B)`; `zip xs (nil B) ≡ nil (sig A B)`; `zip (cons x xs) (cons y ys) ≡ cons (pair x y) (zip xs ys)`.
  - `slice (nil A) lo hi ≡ nil A`; `slice xs lo N0 ≡ nil A`; `slice xs lo hi ≡ nil A` when `lo >= hi` (ground); `slice (cons h t) N0 (succ hi) ≡ cons h (slice t N0 hi)`; `slice (cons h t) (succ lo) (succ hi) ≡ slice t lo hi`.
  - `eqb (nil A) (nil A) ≡ true`; `eqb (nil A) (cons _ _) ≡ false`; `eqb (cons _ _) (nil A) ≡ false`; `eqb (cons x xs) (cons y ys) ≡ band (eqb x y) (eqb xs ys)`.
- **`Vec A n` (panic-safe under `h : Bot`):**
  - `len v ≡ len (fst v)`; `fold f init v ≡ fold f init (fst v)`; `eqb u v ≡ eqb (fst u) (fst v)`.
  - `fst (set v i val) ≡ set (fst v) i val`; `fst (map f v) ≡ map f (fst v)`; `fst (zip u v) ≡ zip (fst u) (fst v)`.
  - **`vget v i pf`:** Reduces to the `i`-th element **ONLY** when `fst v` reduces to a `cons`-chain of length `> i` (with ground `i`). If `fst v` is `nil` or shorter than `i + 1` (reachable only under an inconsistent context `h : Bot`), `vget` **remains neutral**—the kernel never panics.
- **`Code`:** `run` and `cost` reduce structurally on concrete `c_var`/`c_const`/`c_let`/`c_op`/`c_app` nodes (`cost` is `N0` on `c_var`/`c_const` and `pair`/`fst`/`snd`, `N1` on other `c_op`s, and additive across `c_let`/`c_app`/sub-expressions).

### 4.8 Exact Arithmetic & `O_SMT` Tracked-Axiom Contract (Anti-Reward-Hacking)
Because v1.0 runs `O_SMT` in **tracked-axiom mode**, any mismatch between kernel `EVAL`/`decide` and the SMT-LIB2 encoder lets Stage-2 RL prove `Bot`. Both MUST obey:

| Operation | Exact TraceTT Semantics | Required SMT-LIB2 Encoding |
| :--- | :--- | :--- |
| `Nat` var / quantifier | `n : Nat` (`n >= 0`) | `(assert (>= n 0))` for Skolemized `Nat`; `(forall ((n Int)) (=> (>= n 0) ...))` / `(exists ((n Int)) (and (>= n 0) ...))` for nested `pi`/`ex` |
| `Nat` `succ n` | `n + 1` | `(+ n 1)` |
| `Nat` `sub x y` | Truncating: `max(0, x - y)` | `(ite (< x y) 0 (- x y))` |
| `Int` `ipos n`, `ineg n` | `+n` and `-(n + 1)` (`n : Nat`) | `n` and `(- (- 1) n)` |
| `Int` `div`, `mod` | **Euclidean** (`0 <= mod x y < |y|` for `y ≠ 0`; use `num_traits::Euclid` `div_euclid`/`rem_euclid` in Rust, NOT truncating `/` or `%`); `div x 0 = 0`, `mod x 0 = x` | `(ite (= y 0) 0 (div x y))` / `(ite (= y 0) x (mod x y))` |
| `Nat` `div`, `mod` | `div x 0 = 0`, `mod x 0 = x` | Same explicit zero-guard over `Int >= 0` |
| `BV w` (`w >= 1`) `div`, `mod` | Unsigned; `div x 0 = 0`, `mod x 0 = x` | Explicit zero-guard (SMT `bvudiv x 0` is `~0`, **NOT** `0`!) |
| `BV w` `shl`/`lshr`/`ashr` | `(op x k)` with **`k : (BV w)`**; `k >= w` yields `0` (`shl`/`lshr`) or sign-fill (`ashr`) | Direct `bvshl` / `bvlshr` / `bvashr` (native SMT-LIB2) |
| `BV w` comparisons | `Lt`/`Le`/`ltb`/`leb` = **unsigned**; `sLt`/`sLe`/`sltb`/`sleb` = **signed** (two's complement; for `w=1`, `1` is `-1`) | `bvult`/`bvule` and `bvslt`/`bvsle` |
| `FType` non-dep `sig` | `(sig T1 T2)` (`T1, T2 ∈ FType`, with kernel `sig` η-equality) | Flatten/uncurry into scalar SMT variables; `fst`/`snd` reduce at encode time; `Eq` splits componentwise |
| Core `let` & `Code` `c_let` / `c_app` | Local DAG binding / sub-`Code` call | Direct SMT-LIB2 `(let ((v_k <enc e1>)) <enc e2>)` for `let`/`c_let`; non-recursive `(define-fun ...)` per shared `c_app` target (**lambda-lifting any captured `pi`/`ex`-quantified `^k` into extra `define-fun` parameters** so encoding stays linear and valid under quantifiers) |

- **Strict SMT-encodable fragment (non-empty `FType` invariant):** Before invoking Z3/cvc5, the kernel checks that the target proposition has type `Prop` (else `FAIL E_TYPE`) and performs **sharing-preserving partial evaluation** (unfolding transparent `@`-slots, closed `L*` definitions, `Eqv`, `Vec`, concrete `run`/`cost`/`len`/ι-redexes while preserving `let`/`c_let`/`c_app` DAG sharing). The resulting formula MUST use **only** first-order `FType` values (`Bool`, `Nat`, `Int`, concrete-width `BV w` with `1 <= w <= 4096`, and flattened non-dependent `FType` `sig` products)—every `FType` is strictly inhabited, preserving SMT-LIB2's non-empty-sort soundness invariant. `Eq` is permitted **ONLY** at `FType` (NEVER `Eq` on `Prop`, `Type`, `pi`, dependent `sig`, `List`, `Vec`, or `Code`). Unused higher-order local hypotheses (such as `Reach ...`) are filtered out; any *referenced* unsupported term returns `FAIL E_UNSUP`—never approximate.
- **Strict status, canonical `WIT` encoding, & out-of-band axiom certificate:** `O_SMT` returns `OK` **iff** the negated goal yields `unsat` (`sat` → `FAIL E_CONF [WIT <term>]`; `unknown`/timeout → `FAIL E_FUEL`). Whenever `O_SMT`, `O_SAT`, or `O_FUZZ` emits a counterexample `WIT`, the witness values `(v_1, ..., v_k)` are ordered by (i) ascending referenced free context variables `$j` followed by (ii) outer `pi`-bound variables stripped from the target `Prop` (mapping `Prop` atoms in `O_SAT` to `Top`/`Bot` and `FType` values to canonical ground literals): omit `WIT` if `k = 0`, emit `WIT v_1` if `k = 1`, or emit right-nested `WIT (pair v_1 (pair v_2 ... v_k))` if `k >= 2`. On `QED`, the token reply is plain `OK` (keeping Section 3's `Reply` grammar minimal), while the kernel emits the full transitive set of tracked `O_SMT` axioms **out-of-band** in the host verification certificate/log for RL reward shaping and auditability.
- **Mandatory pre-RL gate:** Run a continuous **differential fuzzer** on 100K+ random ground formulas (heavily weighted toward `w = 1`, `0`, `1`, `INT_MIN`, `INT_MAX`, `k >= w`, negative `Int`, `ipos`/`ineg`, `let`, `c_app` under quantifiers, and `div`/`mod` by `0`) asserting `EVAL(f) == Z3(f)` before enabling Stage-2 RL.

---

## 5. Standard Library & Oracles (75 tokens)

### 5.1 Logic & Equality (11 tokens)
| Token | Signature / Form | Semantics |
| :--- | :--- | :--- |
| `And` | `(And P Q) : Prop` | Conjunction ($P \land Q$); intro `(pair p q)`, elim `fst`/`snd`. |
| `Or`, `inl`, `inr` | `(Or P Q) : Prop` | Disjunction ($P \lor Q$); canonical intros `(inl p)` / `(inr q)`, `Prop`-only `elim`. |
| `Not` | `(Not P) : Prop` | Transparently `(pi P Bot)`. |
| `Iff` | `(Iff P Q) : Prop` | Transparently `(And (pi P Q) (pi Q P))`. |
| `cong` | `(cong f eq)` | Universe-polymorphic: `f : A -> B`, `eq : Eq A x y` → `Eq B (f x) (f y)`. |
| `sym` | `(sym eq)` | Universe-polymorphic: `eq : Eq A x y` → `Eq A y x`. |
| `trans` | `(trans e1 e2)` | Universe-polymorphic: `e1 : Eq A x y`, `e2 : Eq A y z` → `Eq A x z`. |
| `decide` | `decide` *(0-arg atom)* | Kernel reflection over the decidable ground `Prop` fragment (Section 4.3). |
| `eqb` | `(eqb x y) : Bool` | Decidable computational equality restricted to `EqType` (Section 4.3). |

### 5.2 Numbers & Bitvectors (32 tokens)
| Token | Signature / Form | Semantics |
| :--- | :--- | :--- |
| `Nat`, `succ` | `: (Type N0)`, `Nat -> Nat` | Arbitrary-precision $\mathbb{N}$ (`BigUint`) and canonical successor. |
| `Int`, `int`, `ipos`, `ineg` | `: (Type N0)` | Arbitrary-precision $\mathbb{Z}$ (`BigInt`), explicit literal `(int SignedLit)`, and `elim` constructors `+n` / `-(n+1)`. |
| `BV8`, `BV16`, `BV32`, `BV64` | `: (Type N0)` | Canonical 1-token bitvector types for widths 8, 16, 32, 64 (also used as `BVWidth` inside `(bv w val)`). |
| `BV`, `bv` | `(BV PosLit)`, `(bv BVWidth NatLit)` | Non-standard positive-width `w`-bit word (`w ∈ [1..4096] \ {8,16,32,64}`) and literal (`0 <= val < 2^w`). |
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
| `List`, `Vec` | `(List A)`, `(Vec A n)` | Universe-polymorphic list; `Vec A n` = transparent refinement `(sig (List A) (Eq Nat (len ^0) n))`. |
| `nil`, `cons`, `len` | `(nil A)` / `(nil _)`, `(cons h t)`, `(len xs)` | Empty list (explicit or checking-mode `_`), prepend, and length (`: Nat`; unwraps `fst` on `Vec`). |
| `get` | `(get xs i default) : A` | Total, sound `List` lookup returning `default : A` when `i >= len xs`. |
| `vget` | `(vget v i pf) : A` | Proof-guarded in-bounds `Vec` lookup requiring `pf : (Lt i n)` (stays neutral if out-of-bounds under `h : Bot`). |
| `set` | `(set coll i val)` | Length-preserving update on `List A` or `Vec A n` (no-op when `i >= len coll`). |
| `map` | `(map f coll)` | `f : A -> B`, `coll : List A` or `Vec A n` → `List B` or `Vec B n`. |
| `fold` | `(fold f init coll)` | Left fold: `f : B -> A -> B`, `init : B`, `coll : List A` or `Vec A n` → `B`. |
| `zip` | `(zip xs ys)` | `List A` × `List B` → `List (sig A B)` (truncates to shorter); `Vec A n` × `Vec B n` → `Vec (sig A B) n`. |
| `slice` | `(slice xs lo hi)` | `xs : List A`, `lo, hi : Nat` → elements `lo <= i < min(hi, len xs)` (`(nil A)` if `lo >= hi`). |

### 5.4 Quoted Synthesis AST & State-Space Verification (12 tokens)
| Token | Signature / Form | Semantics |
| :--- | :--- | :--- |
| `Code` | `(Code A B) : (Type N0)` | Deeply embedded first-order DAG AST (`A, B ∈ FType`). |
| `c_var`, `c_const`, `c_let`, `c_op`, `c_app` | `CodeExpr` constructors | Unbounded `(c_var NatLit)`, scalar literal, DAG let, `CodeOp`, and modular composition `(c_app f e)`. |
| `run` | `(run c)` / `(run c x)` | Curried kernel interpreter: `Code A B -> A -> B`. |
| `cost` | `(cost c) : Nat` | Structural count of non-plumbing `c_op` nodes in `c` (additive over `c_let`/`c_app`). |
| `StepRel` | `(StepRel S)` | Transparently `(pi S (pi S Prop))`. |
| `Reach` | `(Reach S R s0 s) : Prop` | Transparent impredicative closure (`S` may be `_`): `(pi (pi S Prop) (pi (^0 s0) (pi (pi S (pi S (pi (^0 ^2) (pi (R ^2 ^3) (^0 ^3))))) (^0 s))))`. |
| `Inv` | `(Inv S R s0 P) : Prop` | Transparently `(pi S (pi (Reach S R s0 ^0) (P ^0)))` (`S` may be `_`). |
| `Eqv` | `(Eqv A B f g) : Prop` | Transparently `(pi A (Eq B (f ^0) (g ^0)))` (`A`, `B` may be `_`). |

*(Transparent macros `StepRel`, `Reach`, `Inv`, `Eqv`, and `Vec` above are shown at `local_depth = 0`; when expanded under enclosing binders, the kernel shifts bound De Bruijn indices capture-avoidingly.)*

### 5.5 Classical Oracles (`CALL`, 8 tokens — Phased v1.0 / v1.1+ Roadmap)

| Tier | Oracles | v1.0 Status & Fragment | Reply & Binding Semantics |
| :--- | :--- | :--- | :--- |
| **A (v1.0 Kernel-Checked)** | `O_SAT` | **v1.0 native (~300 LoC):** Propositional/`Bool` CNF via CaDiCaL + in-kernel LRAT proof verifier grounded in explicit `Prop` `dne` (Section 4.1). Forms: `CALL ?h := O_SAT`, `CALL @k/Lk/_ := O_SAT P` (target MUST have type `Prop`, else `FAIL E_TYPE`). | Verifies LRAT proof in kernel; closes `?h` or binds `@k/Lk : P`. On CaDiCaL `sat`: returns `FAIL E_CONF [WIT ...]` **ONLY** when all CNF atoms are distinct free `Bool`/`Prop` vars/constants (true countermodel); if Tseitin abstracted opaque atoms (e.g. `Eq`/`Le`), returns `FAIL E_UNSUP` (no `WIT`, never a false refutation). |
| **A (v1.1+ Certifiers)** | `O_RING`, `O_LIA`, `O_AUTO`, `O_SIMP` | **Token-frozen for v1.0:** `O_RING` (poly eqs on `Int`/`BV`), `O_LIA` (linear `Nat`/`Int`), `O_AUTO` (FO congruence + `L*`)—all require target `: Prop`; `O_SIMP` (`CALL @k/Lk/_ := O_SIMP t` → `RES t'`, binds `Eq A t t'`). In v1.0, either return `E_UNSUP` (strict mode) or delegate `O_RING`/`O_LIA` to tracked-axiom `O_SMT` until v1.1+ proof-producing certifiers land. | Kernel-checked certificate in v1.1+ (or tracked-axiom fallback in v1.0); never silently trusted without logging. |
| **B (v1.0 Tracked SMT)** | `O_SMT` | **v1.0 native:** Section 4.8 `FType` fragment via Z3/cvc5. Forms: `CALL ?h := O_SMT`, `CALL @k/Lk/_ := O_SMT P` (target MUST have type `Prop`, else `FAIL E_TYPE`). | Closes `?h` or binds target `: P` + logs tracked axiom out-of-band iff negated goal is `unsat` (else `E_CONF [WIT ...]` / `E_FUEL` / `E_UNSUP`). |
| **C (v1.0 Untrusted)** | `O_FUZZ`, `O_SYNTH` | **v1.0 native:** `CALL _ := O_FUZZ Term` (bare `?h` fuzzes `?h`'s `Prop` goal; otherwise `Term ⇐ Prop`, else `E_TYPE`/`E_UNSUP`); `CALL @k/Lk/_ := O_SYNTH spec` (`<= 6` AST nodes over `(lam (Code A B) P)` where `P` unfolds to a conjunction of ground `(Eq B (run ^0 in_i) out_i)` plus optional `(Lt/Le (cost ^0) bound)`; malformed spec → `E_UNSUP`). | `O_FUZZ`: `OK` (proves nothing) or `FAIL E_TEST WIT <val>`. `O_SYNTH`: `RES <Code>` binding `@k` or closed `Lk : (Code A B)` (never inhabits `Prop`), or `FAIL E_FUEL` if no `<= 6`-node solution exists. |

---

## 6. Verified Worked Examples

*(All 6 examples below parse under Section 3's exact LL(2) EBNF, obey all canonical literal/width/escape rules, and type-check under Section 4's invariant `$` + term-local `^` semantics. Mechanically verified token savings vs. v5 across Examples 6.1–6.5: **1,458 → 1,101 tokens (-24.5% overall; -32% to -35% on `BV32`/`Code` tasks)**.)*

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
OK
TRY   ?2 := decide
OK
QED
OK
```

### 6.2 Pure Kernel Deduction (`Or` Commutativity — Context `$` vs. Term-Local `^0`)

```text
GOAL  ?0 : (pi Prop (pi Prop (pi (Or ^0 ^1) (Or ^1 ^0))))
OK
TRY   ?0 := (lam Prop (lam Prop (lam (Or ^0 ^1) ?1)))
OK    [ [ $0 : Prop ; $1 : Prop ; $2 : (Or $0 $1) ; ] ?1 : (Or $1 $0) ; ]
TRY   ?1 := (elim (lam (Or $0 $1) (Or $1 $0)) $2 (lam $0 (inr ^0)) (lam $1 (inl ^0)))
OK
QED
OK
```

### 6.3 Non-Vacuous `Int` State-Machine Invariant Proof (Delta `OK` Headers & `_`)

Notice how `TRY ?1`'s `OK` reply emits empty `[ ]` deltas instead of echoing `$0` and `$1` twice, while `$0` and `$1` remain permanently in scope without shifting:

```text
LEARN L0 : (StepRel Int) := (lam Int (lam Int (Eq _ ^1 (add ^0 (int N1)))))
OK
GOAL  ?0 : (Inv _ L0 (int N0) (lam Int (Le (int N0) ^0)))
OK
TRY   ?0 := (lam Int (lam (Reach _ L0 (int N0) ^0) ?1))
OK    [ [ $0 : Int ; $1 : (Reach _ L0 (int N0) $0) ; ] ?1 : (Le (int N0) $0) ; ]
TRY   ?1 := ($1 (lam Int (Le (int N0) ^0)) ?2 ?3)
OK    [ [ ] ?2 : (Le (int N0) (int N0)) ; [ ] ?3 : (pi Int (pi Int (pi (Le (int N0) ^0) (pi (L0 ^0 ^1) (Le (int N0) ^1))))) ; ]
TRY   ?2 := decide
OK
CALL  ?3 := O_SMT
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
OK
TRY   ?2 := decide
OK
QED
OK
```

### 6.5 Local Cut (`STEP @k : T := ?h`) & Incremental `Code` Refinement (`c_app`)

```text
LEARN L0 : (pi BV32 BV32) := (lam BV32 (add (mul ^0 (bv BV32 N2)) (bv BV32 N1)))
OK
GOAL  ?0 : (sig (Code BV32 BV32) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N3)))
OK
STEP  @0 : (Code BV32 BV32) := ?1
OK    [ [ ] ?1 : (Code BV32 BV32) ; ]
TRY   ?1 := (c_op add (c_app ?2 (c_var N0)) (c_const (bv BV32 N1)))
OK    [ [ ] ?2 : (Code BV32 BV32) ; ]
TRY   ?2 := (c_op shl (c_var N0) (c_const (bv BV32 N1)))
OK
TRY   ?0 := (pair @0 (pair ?3 ?4))
OK    [ [ ] ?3 : (Eqv _ _ (run @0) L0) ; [ ] ?4 : (Lt (cost @0) N3) ; ]
CALL  ?3 := O_SMT
OK
TRY   ?4 := decide
OK
QED
OK
```

### 6.6 Pure Kernel `Nat` Induction (`add x N0 = x` via `elim`, ι-Reduction, `refl`, & `cong`)

Proves right-identity of `Nat` addition with zero oracles. Introducing `$0 : Nat` first keeps all term-local binders inside `elim` starting cleanly at `^0`:

```text
GOAL  ?0 : (pi Nat (Eq _ (add ^0 N0) ^0))
OK
TRY   ?0 := (lam Nat ?1)
OK    [ [ $0 : Nat ; ] ?1 : (Eq _ (add $0 N0) $0) ; ]
TRY   ?1 := (elim (lam Nat (Eq _ (add ^0 N0) ^0)) $0 refl (lam Nat (lam (Eq _ (add ^0 N0) ^0) (cong succ ^1))))
OK
QED
OK
```

---

## 7. Practical v1.0 Blueprint (10M-Parameter Model + Rust Kernel)

| Component | Recommended v1.0 Spec | Rationale |
| :--- | :--- | :--- |
| **Architecture** | 12-layer Llama-style decoder (RoPE, RMSNorm, SwiGLU), `d_model = 256`, `n_heads = 8`, `d_ff = 704`, tied 256-token embeddings (**~9.7M params**) | Deeper-and-narrower outperforms shallow-and-wide on multi-step symbolic search; >99% of weights stay in transformer layers. |
| **Inference Harness** | **4K–8K context** with 3-zone manager (`<BOS> Z1 <Z2> Z2 <Z3> Z3`) + **LL(2) + lightweight scope/arity mask** (~100 LoC masking out-of-range `$k`/`^k`, unbound `@k`, non-next `?h`, non-canonical widths, and wrong `c_op`/`elim` arities) | Keeps context linear in search depth + lemmas; scope+arity masking eliminates almost all `E_TERM` waste at inference & RL time for near-zero cost. |
| **v1.0 Kernel (Rust)** | **~2,500–3,500 LoC:** bidirectional checker + fuel-bounded NbE (with `let` ζ and `lam`/`sig`/`Top` η) + canonical built-ins + `decide` + CaDiCaL/LRAT `O_SAT` (~300 LoC) + Z3/cvc5 `O_SMT` FFI + `O_FUZZ`/`O_SYNTH` | Realistic v1.0 scope; v1.1+ adds kernel-checked `O_LIA`/`O_RING`/`O_AUTO`/`O_SIMP` (+6K–10K LoC) with zero language or tokenizer changes. |
| **Pre-RL Verification Gate** | Differential fuzzer (`EVAL` vs. `O_SMT` on 100K+ edge-case expressions including `w=1`, `let`, `c_app` under quantifiers, `div`/`mod` by 0) + negative soundness suite (`ex`/`Or` large elim rejected, `vget` neutral under `h : Bot`, NbE fuel cap triggers `E_FUEL`, `BV N0` / non-canonical `(BV <20>)` / `BV > 4096` rejected, `Prop`-`Eq` rejected in `O_SMT`, uncle-jumping `FOCUS` rejected, non-closed `LEARN` and illegal `?h`/`_` positions rejected) | Mandatory before Stage-2 RL so tracked-axiom `O_SMT` and kernel edge cases cannot be exploited for reward hacking. |
| **Stage 1: Synthetic Pretraining** | ~200M–500M tokens of procedural **mutation-boundary 3-zone segments**: split each trace into contiguous teacher-forced segments *only* when `BACK` or mid-branch `LEARN` mutates an earlier zone, computing loss on `Cmd` tokens within each segment (`O(#mutations × L)` ≈ 3–5× instead of `O(T × L)` ≈ 40×) | Preserves exact inference-time 3-zone alignment (including Zone-3 RoPE shifts after mid-branch `LEARN`) at ~10× lower FLOP cost. |
| **Stage 2: Self-Play RL** | Turn-level GRPO / AZR-style Proposer–Solver self-play verified by the kernel (`QED` + brevity/lemma-reuse bonus, **small penalty per out-of-band tracked `O_SMT` axiom**, and mandatory non-`FType` tasks like `List`/`Nat` induction + `Code` synthesis so the model cannot lazily spam `O_SMT`). | Pushes the 10M model beyond generator heuristics while preventing `O_SMT` laziness and preserving hard kernel soundness. |
