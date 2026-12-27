# TraceTT v9 — Compact Reasoning Language Spec (v1.0 Kernel & 10M-Parameter Edition)

> **Target regime:** A **~10M-parameter** pure-reasoning transformer (12 layers, `d_model = 256–320`, 256-token 1-byte vocabulary including framing tokens) trained from scratch on synthetic search traces + verifiable RL, paired with a small deterministic Rust verification kernel and fast local classical oracles.
>
> **v1.0 Implementation Scope:**
> - **Total sound core + fuel-indexed computability:** Built-in inductive & primitive suite (`Bool`, `Nat`, `Int`, `BV`, `List`, `Code`, `Or`, `Eq`) with canonical 1-form constructors (`true`/`false`, `succ`, `ipos`/`ineg`, `nil`/`cons`, `inl`/`inr`, `refl`), non-binding arrow `->`, cross-width bitvector ops (`zext`, `sext`, `extract`, `concat`), and 4 kernel-checked structural tactics (`INTRO`, `IND`, `RW`, `UNFOLD`) that elaborate to core `lam`/`elim`/`subst`/`absurd`/conversion. `DATA`/generic `ctor`, `Vec`/`vget`, and general-recursion `Partial`/`fix` are deferred to v2 (keeping v1.0 100% total; length-indexed lists remain expressible via `(sig (List A) (Eq _ (len ^0) n))`, and Turing-complete algorithms via fuel-indexed `Nat` `elim`).
> - **Phased Oracle Roadmap (Frozen 1-Byte Vocabulary):** All 8 oracle tokens are frozen in v1.0 so checkpoints stay forward-compatible. v1.0 ships with kernel-checked `decide` and pure-`Prop` `O_SAT` (LRAT-checked CaDiCaL grounded in explicit `Prop` `dne`, ~300 LoC), tracked-axiom `O_SMT` (Z3/cvc5 over `FType` + first-order `Prop` connectives + quantifier-free `UF` abstraction, gated by differential fuzzing against `EVAL`), and untrusted `O_FUZZ`/`O_SYNTH`; `O_RING`, `O_LIA`, `O_AUTO`, and `O_SIMP` return `E_UNSUP` in strict v1.0 or run in tracked-axiom fallback mode until v1.1+ proof-producing certifiers land.
>
> **Key fixes from v8:**
> 1. **Grammar-valid `BAN` pruning (`CodeArg`) & full RL DoS/OOM hardening:** Introduces `CodeArg ::= CodeExpr | '_'` (with `'_'` valid strictly in `BAN`) so `cap(..., 64)` never emits unparseable `CodeExpr`s; caps flattened `FType` scalar leaf arity (`arity(T) <= 64`), runtime `BigUint`/`BigInt` magnitude (`<= 8,192` bits, blocking repeated-squaring OOM in 30 NbE steps), `EVAL` `RES` length (`<= 2,048` tokens), and `O_SMT` encoded AST nodes (`<= 50,000`).
> 2. **Granular `BACK (Hole | Slot)` & three-phase `BACK ?h`:** Splits `mark_step(?h)` from `mark_try(?h)` and allows `BACK @k` directly—so rolling back a bad `TRY ?h` preserves good prior `STEP`s/local cuts on `?h`, while `BACK @k` blames and discards a buggy binding in one step; `BAN` preserves `cap(compact(def))` for solved cuts and prints `:= _` strictly for unsolved cuts or opaque proof oracles (eliminating recycled `?h` aliasing).
> 3. **Labeled, scope-safe `WIT [ ... ]`:** Replaces unlabeled positional `WIT (pair ...)` tuples with explicit LL(1) `WIT [ $j := v ; ^k := v ; ]` lists, aligns non-dependent `(-> A ...)` peeling across `O_SMT`/`O_SAT`/`O_FUZZ`, and prevents orphaned child-scope `WIT`s from leaking onto ancestor `BAN`s across `BACK`.
> 4. **Fixed-point `IND $k` dependency closure, `IND $k` on `Bot`, `(absurd _ pf)`, & printer-aligned `RW eq k`:** `IND $k` computes full transitive dependency closure across `$k`, `$j > k`, transparent `@`-slots (both definitions and types), and opaque proof-oracle `@`-slots (generalizing dependent opaque `@`-slots alongside `$j_i`), and now handles `$k : Bot`; `(absurd _ pf)` is allowed in checking mode; and `RW eq k` skips printer-elided `_` type slots (eliminating hidden-AST off-by-one counts).
> 5. **Type-directed conversion, oracle edge-case alignment, & rollback-masked Stage-1 SFT:** Explicitly specifies type-directed conversion + elaborator-annotated `Eq`-eliminators for `Prop` proof irrelevance, `Top`/`sig` η, and K-reduction; ζ-unfolds non-`FType` `let`s in `O_SMT`, aligns `O_SAT` unfolding/peeling and `O_SMT` empty-context `CALL Lk` + nested-`sig` `Nat` guards, adds exhaustive small-domain/free-`$j` handling to `O_FUZZ` and NbE-normalized values to `O_SYNTH`; adds rollback-aware loss masking to Stage-1 SFT, domain-aware `O_SMT` reward shaping to Stage-2 GRPO, and max-episode turn caps (`252/256` tokens unchanged, 4 spare).

---

## 1. Two-Layer Paradigm

1. **Object Layer — Sound Dependently Typed Functional Core (Flat SSA Form):**
   - A minimal total Calculus of Inductive Constructions (`Prop : (Type N0) : (Type N1) : ...`) with **impredicative `Prop`**, definitional proof irrelevance in `Prop`, **singleton elimination** from `Prop` into `Type` with **K-reduction** on `Eq`, and classical **double-negation elimination (`dne`)** strictly inside `Prop`.
   - Every object-layer function is total (`elim` structural recursion); Turing-complete computation is expressed via fuel-indexed `Nat` recursion (`f : (-> Nat (-> A B))`, executable for any concrete fuel in `EVAL` and provable via `ex Nat ...`).
   - Synthesizable/cost-bounded combinational programs are represented as first-class quoted DAG ASTs (`Code A B`) with pure curried kernel-defined `run` (semantics), `cost` (operation count), and modular composition (`c_app`).
2. **Meta/Trace Layer — Transactional Dialogic Search Machine:**
   - The LLM emits atomic commands (`GOAL`, `FOCUS`, `INTRO`, `IND`, `RW`, `UNFOLD`, `STEP`, `TRY`, `EVAL`, `CALL`, `LEARN`, `BACK`, `QED`) and receives immediate deterministic kernel feedback (`OK`, `RES`, `FAIL`, `WIT`, `BAN`).
   - Every chronological episode log is a replayable interactive solver session, while the live 3-zone snapshot is a compacted Chain-of-Thought + tombstone ledger (`Zone 1` specs, `Zone 2` permanent lemmas/root `BAN`s, `Zone 3` active proof stack).

---

## 2. Token Inventory (252 tokens — fits in 1 byte / 256 slots)

With a 256-token vocabulary (including model framing & zone tokens), the tied embedding matrix of a 10M-parameter model (`d_model = 256–320`) costs only **~65K–82K parameters (<0.9% of total)**.

| Category | Count | Exact Tokens |
| :--- | :---: | :--- |
| **Model Framing & Zones** | 5 | `<PAD>` `<BOS>` `<EOS>` `<Z2>` `<Z3>` |
| **Delimiters** | 10 | `(` `)` `[` `]` `<` `>` `:` `:=` `;` `\n` |
| **LLM Trace Opcodes** | 14 | `GOAL` `FOCUS` `INTRO` `IND` `RW` `UNFOLD` `STEP` `TRY` `EVAL` `CALL` `LEARN` `BACK` `QED` `_` |
| **Kernel Replies & Errors** | 12 | `OK` `RES` `FAIL` `WIT` `BAN` `E_TYPE` `E_UNIF` `E_TERM` `E_TEST` `E_CONF` `E_FUEL` `E_UNSUP` |
| **Core Type & Term Primitives** | 24 | `Prop` `Type` `lam` `pi` `->` `let` `sig` `ex` `pair` `fst` `snd` `elim` `Eq` `refl` `subst` `Bot` `absurd` `dne` `Top` `unit` `Bool` `true` `false` `ite` |
| **Fast 1-Token Addresses** | 72 | `@0..@15` (SSA slots), `$0..$15` (context levels), `^0..^7` (term-local levels), `?0..?15` (holes), `L0..L15` (closed lemmas) |
| **Small Ints & Escapes** | 38 | `N0..N15` (1-token `Nat` `0..15`), `0..9` `A..F` `-` (strictly inside `<...>`), `@+` `$+` `^+` `?+` `L+` |
| **Core Subtotal** | **175** | |
| **Stdlib & Oracles** | **77** | *(Specified in Section 5 below)* |
| **Total** | **252** | *(Leaves **4 spare slots** in 1 byte for v2 `DATA`, `ctor`, `Vec`, `Partial`)* |

*(Framing tokens `<PAD>`, `<BOS>`, `<EOS>`, `<Z2>`, `<Z3>` are harness-level sequence markers outside `Cmd`/`Reply` EBNF: a 3-zone input snapshot is formatted `<BOS> Zone1 <Z2> Zone2 <Z3> Zone3`, ending with `<EOS>` after `QED\nOK\n`.)*

---

## 3. Strictly LL(2) Formal Grammar

Command, reply, `CallTail`, `BAN`, `BanRhs`, `WitList`, and `CodeArg` parsing is LL(1); parenthesized `Term` forms, `CodeExpr` forms, and `SignedLit` require 2-token lookahead. Multi-digit literals are enclosed in `<...>`. No whitespace token or precedence table is required.

```ebnf
Trace         ::= Turn+
Turn          ::= Cmd '\n' Reply '\n'

(* --- LLM-emitted commands --- *)
Cmd           ::= 'GOAL'   Hole ':' Term                       (* initial goal ?0 ONLY; once per trace *)
                | 'FOCUS'  Hole                                (* switch to untouched sibling of same parent *)
                | 'INTRO'                                      (* peel 1 leading pi or -> binder on ?cur -> lam *)
                | 'IND'    CtxVar                              (* induct/destruct $k on ?cur -> elim/sig/absurd *)
                | 'RW'     Term [ PosLit ]                     (* rewrite all (or k-th visible, 1-indexed) lhs->rhs in ?cur *)
                | 'UNFOLD' (Slot | Lemma)                      (* delta+beta-iota unfold transparent @k/Lk in ?cur *)
                | 'STEP'   Slot ':' Term ':=' Term             (* local let-binding OR local cut ':= ?h' *)
                | 'TRY'    Hole ':=' Term                      (* refine hole; push rollback frame *)
                | 'EVAL'   Term [ NatLit ]                     (* normalize pure term in active hole ctx + fuel *)
                | 'CALL'   CallTail                            (* invoke classical oracle *)
                | 'LEARN'  Lemma ':' Term ':=' Term            (* MUST be closed: no @i, $i, or ?h *)
                | 'BACK'   (Hole | Slot)                       (* rollback Zone 3 stack to mark of Hole or Slot *)
                | 'QED'                                        (* succeeds iff 0 open holes remain *)

CallTail      ::= Hole ':=' ProofOracle                        (* solve open hole ?h directly via oracle *)
                | (Slot | Lemma) ':=' NonFuzzOracle Term       (* bind oracle result to @k or closed Lk *)
                | '_' ':=' ( 'O_FUZZ' Term                     (* bare Hole ?h fuzzes ?h's goal Prop *)
                           | NonFuzzOracle Term )              (* discard result; check/print only *)

(* --- Kernel-emitted replies --- *)
Reply         ::= 'OK'   [ '[' GoalItem+ ']' ]                 (* spawned subgoals OR branch-jump focus header *)
                | 'RES'  Term
                | 'FAIL' ErrCode [ 'WIT' WitList ]
                | 'BAN'  BanBody [ 'WIT' WitList ]             (* compact failed TRY/tactic/STEP/cut + optional witness *)

BanBody       ::= Hole ':=' BanRhs                             (* rolled-back TRY / tactic / CALL ?h on ?h *)
                | Slot ':' Term ':=' Term                      (* rolled-back scratch STEP / local cut / CALL @k *)

BanRhs        ::= Term                                         (* size-capped compact(t) or '_' for opaque oracle *)
                | 'INTRO'
                | 'IND'    CtxVar
                | 'RW'     Term [ PosLit ]
                | 'UNFOLD' (Slot | Lemma)

WitList       ::= '[' WitItem+ ']'
WitItem       ::= (CtxVar | LocVar) ':=' Term ';'              (* labeled counterexample assignment *)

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
                | '(' 'pi'      Term Term ')'                  (* dependent Π (^k : A). B — increments local_depth *)
                | '(' '->'      Term Term ')'                  (* non-dependent A -> B — does NOT increment local_depth *)
                | '(' 'let'     Term Term Term ')'             (* (let T def body): binds ^k : T := def *)
                | '(' 'sig'     Term Term ')'                  (* Σ (^k : A). B in Type — increments local_depth *)
                | '(' 'ex'      Term Term ')'                  (* ∃ (^k : A). P in Prop — increments local_depth *)
                | '(' 'pair'    Term Term ')'                  (* checked against sig / And / ex *)
                | '(' 'fst'     Term ')' | '(' 'snd' Term ')'  (* sig & And ONLY; forbidden on ex *)
                | '(' 'inl'     Term ')' | '(' 'inr' Term ')'  (* Or intro (checking mode) *)
                | '(' 'ite'     Term Term Term ')'             (* if cond then t else e *)
                | '(' 'Eq'      Term Term Term ')'             (* Eq A lhs rhs (A may be '_' if inferable) *)
                | '(' 'subst'   Term Term Term ')'             (* rewrite P x -> P y using eq : Eq A x y *)
                | '(' 'absurd'  Term Term ')'                  (* absurd TargetType proof_of_Bot (TargetType may be '_' in checking mode) *)
                | '(' 'dne'     Term ')'                       (* checking mode against P : Prop; checks ¬¬P *)
                | '(' 'elim'    Term Term Term+ ')'            (* motive, scrutinee, 1 case per ctor *)
                | CodeExpr                                     (* checked against (Code A B) *)
                | '(' Term Term+ ')'                           (* function application *)

(* --- Quoted first-order DAG AST sub-grammar (valid ONLY where checked against Code A B) --- *)
CodeExpr      ::= '(' 'c_var'   NatLit ')'                     (* reads Δ[k]: N0 = input, N1+ = c_let *)
                | '(' 'c_const' ScalarLit ')'                  (* scalar ground FType literal *)
                | '(' 'c_let'   CodeArg CodeArg ')'            (* pushes e1 onto Δ for e2 *)
                | '(' 'c_op'    CodeOpTail ')'                 (* first-order primitive, BV cast, or pair/fst/snd *)
                | '(' 'c_app'   Term CodeArg ')'               (* compose Term:(Code T1 T2) on e:T1 *)

CodeArg       ::= CodeExpr
                | '_'                                          (* valid STRICTLY inside kernel-printed BAN *)

CodeOpTail    ::= ('zext' | 'sext') BVWidth CodeArg            (* width-extending BV cast inside Code *)
                | 'extract' NatLit NatLit CodeArg              (* bit-slice inside Code *)
                | CodeOp CodeArg+                              (* unary/binary/ternary first-order op *)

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

*(Canonical literal, escape, & DoS-cap rules enforced by parser/elaborator: `0..15` MUST use `N0..N15`; negative integers use `<-1>`..`<-F>`, `<-10>`..; no leading zeros anywhere; bitwidths 8, 16, 32, 64 MUST use `BV8`/`BV16`/`BV32`/`BV64` rather than `(BV N8)`/`(BV <10>)`/`(BV <20>)`/`(BV <40>)` both as types and inside `bv`/`zext`/`sext`; `@+`, `$+`, `?+`, `L+` require `>= <10>` and `^+` requires `>= <8>`. To prevent RL OOM/DoS attacks, v1.0 caps `BV` width at `1 <= w <= 4096`, hex literals at `<= 1024` hex digits, flattened `FType` scalar leaf arity inside `Code`/`O_SMT`/`O_FUZZ`/`O_SYNTH` at `arity(T) <= 64`, runtime `Nat`/`Int` (`BigUint`/`BigInt`) magnitudes during reduction at `<= 8,192` bits, printed `EVAL` `RES` output at `<= 2,048` tokens, and `O_SMT` encoded AST nodes at `<= 50,000`, returning `FAIL E_UNSUP` for structural caps or `FAIL E_FUEL` for reduction/bit-width/output/AST/time budgets.)*

**Exact `ErrCode` Contract:**
- `E_TYPE`: Type mismatch, ill-typed term, dangling `^k`/`$j`, bare unapplied overloaded/universe-polymorphic `StdSym`, forbidden `Prop`→`Type` elimination, illegal `_` wildcard position or uninferable `_`, invalid `bv`/`zext`/`sext`/`extract` width/bounds, or `RW` producing an ill-typed dependent motive.
- `E_UNIF`: Conversion/definitional equality failure (`refl` LHS ≢ RHS, `TRY` term type fails to match hole goal, nonlinear/dependent hole violation, `INTRO` on non-`pi`/`->` goal, `RW` finding 0 visible occurrences or `< k` visible occurrences for `RW eq k`, or `UNFOLD` target not occurring in goal).
- `E_TERM`: Meta/trace protocol error (parse error, non-canonical literal/width, duplicate `GOAL`, illegal `?h` placement, bare-hole identity `TRY ?h := ?k`, `FOCUS` violation, unknown/closed hole, invalid `BACK`, rebinding live `@k`, non-closed `LEARN`/`CALL Lk`, `QED` with open holes).
- `E_TEST`: Untrusted counterexample from `O_FUZZ` (accompanied by `WIT`).
- `E_CONF`: Formal refutation/counterexample (`O_SMT` `sat` with zero unencoded context/UF abstractions, `O_SAT` satisfiable negation with zero unencoded context/opaque atoms, or `decide` evaluating to `false`).
- `E_FUEL`: Step/memory/time budget exhausted (NbE typechecking/conversion step cap or `> 8,192`-bit `Nat`/`Int` magnitude cap in commands/tactics/`EVAL`/`decide`, `> 2,048`-token `RES` cap, `O_SAT`/`O_SMT` preprocessing or SMT AST-node/solver budget, `O_SIMP`, `O_AUTO`, `O_SYNTH`), Z3 `unknown`, or `O_FUZZ` failing to find enough precondition-satisfying samples (`< M_min` or `0` in exhaustive mode).
- `E_UNSUP`: Term outside the supported decidable/oracle/tactic fragment (non-ground/unsupported `Prop` passed to `decide`, `IND` on non-inductive `$k`, `UNFOLD` on opaque proof-oracle `@k`/`Lk`, non-`Prop` term passed to `O_SAT`/`O_FUZZ`, undecidable context hypotheses in `O_FUZZ`, non-encodable terms or guarded `sat` in `O_SMT`/`O_SAT`, `BV > 4096` or `concat` width `> 4096`, flattened `FType` `arity(T) > 64`, or v1.1+ oracle disabled in strict v1.0 mode).

---

## 4. Core Semantics & Soundness Invariants

### 4.1 Universe Rules, Impredicative `Prop`, Singleton Elimination + K-Reduction, & Classical `dne`
- **Sort hierarchy:** `Prop : (Type N0)`, `(Type i) : (Type (i+1))` (no implicit cumulativity in v1; built-in combinators `Eq`, `cong`, `sym`, `trans`, `List`, `StepRel`, `Reach`, `Inv`, `Eqv` are **universe-polymorphic** in the kernel and instantiate their sort level automatically from type arguments. User `LEARN` lemmas do not have universe variables in v1.0; because `Prop` is impredicative, `Prop`-returning lemmas over `(Type N0)` still live in `Prop`, while generic `Type`-returning helpers are instantiated at concrete universe levels).
- **Formation rules:**
  - `(pi A B)` and `(-> A B)` (internally both `Pi`, with `(-> A B)` shifting `B` up by 1 De Bruijn index):
    - If `A : s` (any sort `Prop` or `Type_i`) and `B : Prop` → `: Prop` (**impredicative `Prop`**).
    - If `A : Prop` and `B : (Type j)` → `: (Type j)`.
    - If `A : (Type i)` and `B : (Type j)` → `: (Type max(i, j))`.
  - `(sig A B)`:
    - Requires `A : (Type i)`. If `B : Prop` → `(sig A B) : (Type i)` (refinement/`Subtype`); if `B : (Type j)` → `(sig A B) : (Type max(i, j))`.
  - `(ex A P)`:
    - Requires `A : s` (`Prop` or `Type_i`) and `P : Prop` → `(ex A P) : Prop`.
  - **Propositional primitives:** `Bot : Prop`, `Top : Prop`, `(Eq A x y) : Prop` (for any `A : s`, `x : A`, `y : A`), and `(And P Q) : Prop`, `(Or P Q) : Prop` (for `P, Q : Prop`).
- **Proof irrelevance, singleton elimination + K-reduction, & classical `dne`:**
  - `Prop` has definitional proof irrelevance (`p1 ≡ p2 : P` whenever `P : Prop`).
  - Eliminating a `Prop` value into `Type` is permitted **only** for subsingleton types (`Bot` via `absurd`, `Top`, `And` via `fst`/`snd` into `Prop`, and `Eq` via `subst`/`elim`).
  - `fst`/`snd` are **forbidden on `ex`** (`E_TYPE`). Both `ex` and `Or` may be eliminated via `elim` **only when the motive returns `Prop`**.
  - **K-reduction on `Eq` (type-directed & confluent with proof irrelevance + `dne`/`O_SMT`):** During elaboration, `(elim motive eq c_refl)` (on `eq : Eq A lhs rhs`) and `(subst P eq pf)` are elaborated to **type-annotated core nodes** carrying `(A, lhs, rhs)`. During NbE, these nodes **reduce to `c_refl` / `pf` whenever `lhs ≡ rhs` definitionally** under type-directed conversion at type `A` (sharing the global NbE fuel budget; regardless of whether `eq` is `refl`, `dne`, `O_SMT`, or a hypothesis), and stay neutral whenever `lhs ≢ rhs`. This guarantees congruence and transitivity of `≡` under definitional proof irrelevance while remaining 100% consistent with `dne` (and panic-safe under `h : Eq Nat N0 N1`, since `N0 ≢ N1`).
  - **Explicit classical `dne`:** `(dne pf)` operates in checking mode against any `P : Prop` and checks `pf ⇐ (Not (Not P))` (i.e., `(-> (-> P Bot) Bot)`). Because `Or` and `ex` cannot eliminate into `Type`, `dne` (and `O_SAT` LRAT refutations grounded in `dne`) is 100% consistent with impredicative `Prop`, definitional proof irrelevance, and K-reduction.

### 4.2 Context Levels (`$`) + Term-Local Levels (`^`) + Non-Binding `->`
TraceTT v9 strictly separates **goal-context hypotheses** from **term-local binders**, and prevents non-dependent implications from shifting `^k`:
- **Context hypotheses (`$0..$(d-1)`):** Free variables from the focused hole's ancestor context chain. They are **strictly monotonic and never compacted or shifted** down a branch or when entering `lam`/`pi`/`let`/`sig`/`ex`.
- **Term-local binders (`^0, ^1, ...`):** Every top-level `Term` in a command or `GoalItem` starts at `local_depth = 0`.
  - Entering `lam`, `pi`, `let`, `sig`, or `ex` binds `^local_depth` and increments `local_depth` by 1 for its body (leaving earlier `^0..^(local_depth-1)` unchanged).
  - Entering **`(-> A B)` does NOT increment `local_depth`**—so non-dependent implications and function arrows never burn `^k` slots!
  - Referencing `^k` with `k >= local_depth` returns `FAIL E_TYPE`.
  - *(Design trade-off note: term-local De Bruijn levels keep outer references stable while generating left-to-right, at the cost that identical closed subterms like `(lam Nat ^0)` print as `(lam Nat ^1)` under one outer binder. Internally the kernel uses De Bruijn indices so structural matching in `RW` and conversion stays depth-invariant.)*
- **Lossless internal bijection & canonical `->` printing:** Internally in Rust, bound variables use standard De Bruijn indices (`idx = local_depth - 1 - k` on parse; `(-> A B)` elaborates to `Pi(A, shift_up(B, 1))`, while `pi`/`lam`/`let`/`sig`/`ex` bind index `0` directly). When printing any internal `Pi(A, B)`:
  - If index `0` is **not free** in `B`, print `(-> A unshift(B, 1))` (without incrementing `local_depth`).
  - If index `0` **is free** in `B`, print `(pi A B)` (incrementing `local_depth` for `B`).
  *(Inside `lam`, `let`, `sig`, `ex`, `local_depth` always increments on both parse and print—including non-dependent `(sig A B)` where `B` simply does not reference `^local_depth`—so `FType` products like `(sig BV32 BV32)` remain unambiguous.)*
- **Delta subgoal headers & non-silent branch-jump headers:**
  - When `TRY`, `INTRO`, `IND`, `RW`, or `UNFOLD` refines `?p` (at context depth `d`) and spawns child hole(s) `?h` under `m` new binders, the `OK [ ... ]` reply prints **only the newly added delta** `[ $d : T_d ; ... ; $(d+m-1) : T_(d+m-1) ; ] ?h : Goal ;` (or `[ ] ?h : Goal ;` when `m = 0`), because `$0..$(d-1)` are already visible in `?p`'s ancestor frames and never shift.
  - **Non-silent branch-jump header:** Whenever closing a hole leaves open holes remaining and **shifts focus to a different open branch `?next`** (an open sibling, uncle, or parent resuming after a closed local cut), the kernel replies `OK [ [ $0 : T_0 ; ... ; $(d'-1) : T_(d'-1) ; ] ?next : Goal_next ; ]` (restating `?next`'s full active `$` context and goal). Closing the *final* open hole of the trace replies plain `OK`.

### 4.3 Unambiguous Bidirectional Typing, `(let T def body)`, Wildcard `_`, & Tactics
- **Zero literal/overloading ambiguity:**
  - Every base literal synthesizes a unique type: `NatLit : Nat`, `(int SignedLit) : Int`, `(bv w v) : w` (`BV8`/`BV16`/`BV32`/`BV64` or `(BV w)`), `(nil A) : (List A)`, `true`/`false : Bool`, `unit : Top`.
- **Transparent local `(let T def body)`:**
  - Checks `T` is a valid type (`T : s`) and checks `def ⇐ T` (propagating checking mode into `def`, so `CodeExpr`, `pair`, `inl`, `inr`, `refl`, `decide`, `dne`, `(nil _)`, `(absurd _ pf)` are all valid `def`s).
  - Binds `^local_depth : T := def` transparently (ζ-reducible to `def` during conversion, supporting dependent types).
  - **Checking mode against `U`:** checks `body ⇐ U`.
  - **Synthesis mode:** synthesizes `body ⇒ U` and returns `U[def / ^local_depth]` so `^local_depth` never escapes scope.
- **Inferred type wildcard `_`:**
  - `_` is legal inside `Term` **ONLY** in the following type-argument positions (or as a pruned/opaque placeholder inside kernel-printed `BAN`; else `FAIL E_TYPE`):
    - `(Eq _ x y)`: synthesizes `A` from `x` (fallback `y` if `x` is checking-only; `FAIL E_TYPE` if neither synthesizes).
    - `(Eqv A? B? f g)` where either or both of `A?`, `B?` may be `_`: synthesizes `(-> A B)` from `f` (fallback `g`; `FAIL E_TYPE` if neither synthesizes a non-dependent function `A -> B`), checking any explicit non-`_` slot against `A` or `B`.
    - `(Reach _ R s0 s)` and `(Inv _ R s0 P)`: synthesizes `S` from `s0` (fallback `s` for `Reach`, or domain of `R`/`P`).
    - `(nil _)`: valid **only in checking mode** against `(List A)`.
    - `(absurd _ pf)`: valid **only in checking mode** against expected target type `T`, checking `pf ⇐ Bot` and elaborating to `(absurd T pf)`.
  - **Canonical printer policy (aligned with `RW`):** When printing `OK [ ... ]` or `RES`, the kernel emits `_` for inferable type arguments in `Eq`/`Eqv`/`Reach`/`Inv` whenever bidirectional elaboration deterministically re-infers the exact same type **and** the type argument is free of compound term-level value expressions (e.g., `Nat`, `Int`, `BV32`, `$j`, `(List A)`, `(sig A B)` with non-dependent `B`); otherwise it prints the explicit type.
- **Special forms vs. first-class `StdSym`s:**
  - Parenthesized special forms (`Type`, `BV`, `bv`, `zext`, `sext`, `extract`, `int`, `nil`, `lam`, `pi`, `->`, `let`, `sig`, `ex`, `pair`, `fst`, `snd`, `inl`, `inr`, `ite`, `Eq`, `subst`, `absurd`, `dne`, `elim`) are **not** `Atom`s; to pass one to a higher-order function like `map`, eta-wrap it (e.g., `(map (lam BV8 (zext BV32 ^0)) xs)`).
  - **Universe-polymorphic type/Prop constructors (`List`, `StepRel`, `Reach`, `Inv`, `Eqv`, `Code`)** and **propositional/relational combinators (`And`, `Or`, `Not`, `Iff`, `Lt`, `Le`, `sLt`, `sLe`)**:
    - `List`, `StepRel`, `Reach`, `Inv`, `Eqv`, and `Code` MUST appear applied to their type arguments (bare unapplied occurrences return `FAIL E_TYPE` so universe levels are always deterministically instantiated).
    - `And`, `Or`, `Not`, `Iff` have monomorphic `Prop` signatures (`(-> Prop (-> Prop Prop))` / `(-> Prop Prop)`) and may be used applied or first-class.
  - **Overloaded/polymorphic term `StdSym`s** (`add..mod`, `ltb..eqb`, `band..ashr`, `concat`, `cons`, `len`, `get`, `set`, `map`, `fold`, `zip`, `slice`, `cong`, `sym`, `trans`, `run`, `cost`) elaborate cleanly in two modes:
    1. **Applied `(op a1 ... ak)`:** The carrier-bearing operand synthesizes first—`a1` (with fallback to `a2` if `a1` is checking-only) for binary same-carrier ops (`add..mod`, `ltb..eqb`, `band..bxor`, `Lt..sLe`) and `cons` (where fallback synthesizes `a2 ⇒ (List A)` and checks `a1 ⇐ A`); `a1` for `bnot`/`shl`/`lshr`/`ashr`/`get`/`set`/`slice`; both `a1, a2` for `concat` and `zip` (in checking mode against `(List (sig A B))`, `zip` propagates `(List A)` and `(List B)` into `a1, a2`); `coll` (and `init` for `fold`) for `map`/`fold`; `eq` for `sym`/`trans`/`cong`. In checking mode against expected carrier `T`, `add..mod` and `band..ashr` propagate `T` into all operands. For `Code`: 1-arg `(run c)` and `(cost c)` synthesize `c ⇒ (Code A B)` (returning `(-> A B)` and `Nat` respectively); 2-arg `(run c x)` synthesizes `c` when `c` synthesizes, or synthesizes `x ⇒ A` then `Γ; [A] ⊢ c ⇒ B` when `c` is a `CodeExpr`. Partial application of a binary/ternary op (e.g., `(add N1)`) synthesizes `(-> Nat Nat)` once `a1` synthesizes `Nat`.
    2. **Bare `StdSym` in checking mode** (e.g., `(fold add N0 xs)` or `(map len xss)`): resolves directly from the expected function type. A bare overloaded `StdSym` in pure synthesis mode returns `FAIL E_TYPE`.
- **Explicitly checking-mode forms:** `pair`, `inl`, `inr`, `refl`, `decide`, `dne`, `(nil _)`, `(absurd _ pf)`, and `CodeExpr` operate in checking mode. `(ite c t e)` checks `c : Bool`, propagates any expected type into both branches (or synthesizes `t` and checks `e` in inference mode). For `(elim motive scrutinee cases...)`, `scrutinee` synthesizes first to select the inductive type, `motive` synthesizes its target sort, and each case is checked against the instantiated `motive`.
- **Explicitly allowed `?h` hole positions:** A `Hole` `?h` is legal **ONLY** in: (1) command targets (`GOAL ?0`, `FOCUS ?h`, `BACK ?h`, `CALL ?h := ProofOracle`), (2) bare argument to `CALL _ := O_FUZZ ?h`, (3) the RHS of `TRY ?h := t`, or (4) the bare RHS of a local cut `STEP @k : T := ?h`. Any `?h` anywhere else (`EVAL`, `LEARN`, `CALL @k/Lk`, `RW`, `UNFOLD`, `GOAL` type, non-bare `STEP`) returns `FAIL E_TERM`.
- **`STEP Slot ':' Term ':=' Term` (transparent local binding & local cut):**
  - Rebinding an already-live `Slot` in scope returns `FAIL E_TERM`.
  - **Direct binding:** If RHS is hole-free, checks RHS against `T`, binds `Slot` as a transparent (δ-reducible) local let-binding in the active hole `?p`'s scope, records `mark_slot(@k)` (and `mark_step(?p)` if unset), and replies `OK`.
  - **Local cut (`STEP @k : T := ?h`):** If RHS is a single fresh monotonic hole `?h`, registers a pending cut in the active hole `?p`, records `mark_slot(@k)` and `mark_cut(?h)` at this `STEP` turn's Zone-3 stack index (and `mark_step(?p)` if unset, leaving `mark_step(?h)`/`mark_try(?h)` unset until work occurs inside `?h`), spawns and focuses `?h : T` (inheriting `?p`'s `$` context and live `@`-slots), and replies `OK [ [ ] ?h : T ; ]`. While `?h`'s subtree is unsolved, `@k` is locked (unusable and cannot be rebound inside `?h`'s subtree) and `FOCUS` cannot leave `?h`'s subtree (`BACK @k` or `BACK ?h` aborts the cut cleanly). Once `?h`'s subtree closes, `@k` binds transparently to `?h`'s solved term in `?p` (and its future descendants) and focus returns to `?p` (emitting `?p`'s active focus header).
- **4 Structural Tactics (`INTRO`, `IND $k`, `RW eq [k]`, `UNFOLD (@k | Lk)`) — zero trusted kernel surface:**
  All four target `?cur` (failing transactionally on error), set `mark_try(?cur)` on success, and elaborate to verified core terms:
  - **`INTRO`:** Requires `?cur`'s WHNF goal to be `Pi(A, B)` (printed as `(pi A B)` or `(-> A B)`; else `FAIL E_UNIF`). Elaborates to `TRY ?cur := (lam A ?next)` and replies `OK [ [ $d : A ; ] ?next : B[$d/idx0] ; ]`.
  - **`IND $k`:** Requires `$k` to be in `?cur`'s active context with WHNF type `Bot`, `Bool`, `Nat`, `Int`, `(List A)`, `(Or P Q)`, `(ex A P)`, `(And P Q)`, or `(sig A B)` (else `FAIL E_UNSUP`; for `Or`/`ex`, requires `?cur`'s goal sort to be `Prop`, else `FAIL E_TYPE`):
    - **`Bot` shortcut:** If `$k : Bot`, elaborates directly to `(absurd Goal $k)`, closing `?cur` with `0` subgoals (replying `OK` or the next branch-jump header).
    - **Full fixed-point dependency closure:** Computes minimal sets `S_vars` (starting with `{$k}`), `S_trans` (transparent live `@`-slots), and `S_opaque` (opaque proof-oracle live `@`-slots) to fixed point:
      - Any transparent `@m` whose **definition or type** mentions a member of `S_vars ∪ S_trans ∪ S_opaque` joins `S_trans`.
      - Any opaque `@m` whose **type** mentions a member of `S_vars ∪ S_trans ∪ S_opaque` joins `S_opaque`.
      - Any later context variable `$j > k` whose type mentions a member of `S_vars ∪ S_trans ∪ S_opaque` joins `S_vars`.
    - Unfolds all `@m ∈ S_trans` inside `?cur`'s `Goal` and inside the types of all `$j ∈ S_vars \ {$k}` and `@m ∈ S_opaque` (keeping unrelated `@`-slots compact).
    - Collects all generalized hypotheses `H_1, ..., H_r` consisting of every `$j ∈ S_vars \ {$k}` AND every opaque `@m ∈ S_opaque` that remains referenced in the unfolded `Goal` or in another collected `H_i`'s type (in topological order, without shifting existing `$0..$(d-1)`), builds the generalized motive `M := (lam T (pi T_1 ... (pi T_r Goal) ...))`, and applies the core eliminator to `$k` and `H_1..H_r` (for `Bool`/`Nat`/`Int`/`List`/`Or`/`ex`), OR elaborates `((lam A (lam (B ^0) <generalized body>)) (fst $k) (snd $k))` (for `sig`/`And`, justified by `sig` η-equality and `Prop` proof irrelevance).
    - Spawns one fresh linear hole per constructor/case (with fresh `$d, $(d+1), ...` for constructor arguments, inductive hypotheses, and specialized dependent hypotheses) and replies `OK [ ... ]` with only the newly added `$` deltas.
  - **`RW eq [ PosLit ]`:** Synthesizes `eq ⇒ (Eq A lhs rhs)` in `?cur`'s context (else `FAIL E_TYPE`; use `RW (sym eq)` to rewrite right-to-left). First performs **βι-normalization** (reducing β/ι redexes within NbE fuel while preserving opaque `@`/`L*` names) on both `?cur`'s goal `G -> G'` and `lhs -> lhs'`. Finds all non-overlapping left-to-right top-down **visible** object-layer `Term` occurrences of `lhs'` in `G'` (syntactically matching internal De Bruijn ASTs after canonical literal normalization, **skipping printer-elided `_` type-argument slots of `Eq`/`Eqv`/`Reach`/`Inv`, never descending into `CodeExpr` except `c_app`'s `Term` child, and never visiting non-`Term` `NatLit`/`PosLit`/`BVWidth` metadata slots such as `Type`/`BV`/`bv`/`zext`/`sext`/`extract`**). If `PosLit k` is omitted, rewrites all visible occurrences (requiring `>= 1`); if `PosLit k` is given, rewrites strictly the `k`-th visible occurrence (1-indexed, requiring `>= k`; else `FAIL E_UNIF`). Constructs motive `P := (lam A G'[^0 / selected_lhs'])` (capture-avoidingly), checks `(subst P (sym eq) ?next) ⇐ G` (failing `E_TYPE` if `P` is ill-typed; sound because `G' ≡ G`), and replies `OK [ [ ] ?next : G'[rhs / selected_lhs'] ; ]`.
  - **`UNFOLD (@k | Lk)`:** Requires `@k` (live in `?cur`'s scope) or `Lk` (defined in Zone 1/2) to be a **transparent** definition (opaque `ProofOracle`-bound `@k`/`Lk` returns `FAIL E_UNSUP`) that syntactically occurs at least once in `?cur`'s goal `G` (else `FAIL E_UNIF`). Replaces all occurrences of `@k`/`Lk` in `G` with its body, performs βι-normalization within NbE fuel to obtain `G'` (`G' ≡ G` by δβι), elaborates cleanly to identity refinement `?cur := ?next` with goal `G'`, and replies `OK [ [ ] ?next : G' ; ]`.
- **`refl` & `decide`:**
  - `refl` checks against `(Eq A lhs rhs)` and succeeds iff `lhs ≡ rhs` definitionally (within NbE fuel).
  - **`decide` & `EqType`:** Define `EqType` inductively as `Bool`, `Nat`, `Int`, `(BV w)` (including `BVStdWidth`), `(List A)` for `A ∈ EqType`, and non-dependent `(sig A B)` for `A, B ∈ EqType` (excluding `Prop`, `Type`, `pi`/`->`, and `Code`). Both `eqb` and `decide` are restricted to `EqType`: `decide` checks against `P : Prop`, first βδιζ-normalizing `P` within NbE fuel (`FAIL E_FUEL` if exhausted; independent of context hypotheses `$j`, returning `FAIL E_UNSUP` if any free `$j` remains after unfolding `@`-slots), and succeeds iff the normalized `P` is a quantifier-free combination (`And`, `Or`, `Not`, `Iff`, `Top`, `Bot`, and `(-> P1 P2)` over `Prop`) of ground comparisons (`Eq`, `Lt`, `Le`, `sLt`, `sLe`) over `EqType` (with concrete `run`/`cost` applications reducing to `FType`/`Nat`) that evaluates to `true`. Ground evaluation to `false` returns `FAIL E_CONF`; non-ground or unsupported `Prop` returns `FAIL E_UNSUP`.

### 4.4 Trace Lifecycle, Tree-Scoped `@`-Slots, Strict DFS `FOCUS`, Granular `BACK`, & Compact `BAN`
- **Single root `GOAL` & pre-`GOAL` phase:** Before `GOAL ?0 : T`, only closed `LEARN` and `CALL Lk` definitions are allowed (living permanently in Zone 1; any other command before `GOAL ?0` returns `FAIL E_TERM`). Issuing a second `GOAL` or rebinding an already-defined `Lk` returns `FAIL E_TERM`.
- **Tree-scoped `@`-slots:** A `STEP @k` or `CALL @k` runs in the focused hole `?h`'s context and stays visible to `?h` and all descendant subgoals spawned by refining `?h` until `?h`'s entire subtree closes or rolls back. Kernel `OK [ ... ]` goal headers print `@k` instead of unfolding large terms.
- **Strict closedness of `LEARN` & `CALL Lk`:** Both `LEARN Lk : T := pf` and `CALL Lk := Oracle P` MUST contain **zero `$i`, zero `@i`, and zero `?h`** (checked in empty context `∅`; only `^k` local binders allowed; else `FAIL E_TERM`). They append permanently to Zone 2 (or Zone 1 if before `GOAL ?0`), never roll back on `BACK`, do **not** mark `?cur` as touched, and do **not** set `mark_step(?cur)`/`mark_try(?cur)`.
- **Linear fresh holes & witness-first discipline:** Every `?k` introduced in `TRY ?h := t` (or `STEP @k : T := ?h`, `INTRO`, `IND`, `RW`, `UNFOLD`) MUST be fresh, appear **at most once** in `t`, and follow monotonic allocation (`?next`, `?next+1`, ...). Bare-hole identity `TRY ?h := ?k` is forbidden (`FAIL E_TERM`; use `UNFOLD` for δ-conversion or `STEP @k : T := ?h` for local cuts) so RL agents cannot pad episodes with no-op hole chains. On `BACK`, `?next` rolls back with the Zone-3 stack so reused hole IDs stay in fast 1-token `?0..?15` (hole tokens printed inside `BAN` are inert skeleton placeholders, not live holes). A `TRY` may NOT place a new hole `?k` in a position upon which a sibling hole's type depends (e.g., first component of `sig`/`ex` or a type argument used by another hole; else `FAIL E_UNIF`).
- **Strict DFS sibling `FOCUS` & granular stack-mark `BACK`:**
  - After `GOAL ?0`, `TRY`, `INTRO`, `IND`, `RW`, `UNFOLD`, or `STEP @k : T := ?h`, focus defaults to the first newly spawned open hole (or, when a hole closes, the next remaining open hole in DFS pre-order—emitting the non-silent branch-jump header per Section 4.2).
  - **Active-focus enforcement:** `TRY ?h`, `CALL ?h := ProofOracle`, and `CALL _ := O_FUZZ ?h` MUST target the currently focused hole `?cur` (else `FAIL E_TERM`).
  - **`FOCUS ?h` sibling guard:** Switching focus from `?cur` to `?h` is permitted **ONLY if**: (a) `?h != ?cur` (no self-focus loops), (b) `?cur` is **untouched** (no committed state-mutating turns on `?cur`), AND (c) `?h` is an **open sibling spawned by the exact same immediate parent refinement (`TRY`/`IND`)** as `?cur` (never jumping out of an open subtree or local cut to an uncle; else `FAIL E_TERM`). When `FOCUS ?h` succeeds, it replies `OK [ [ <active $ ctx of ?h> ] ?h : Goal_h ; ]`.
  - **Transactional `FAIL`, read-only Zone-3 policy, & stack marks:**
    - Read-only turns (`EVAL`, `CALL _ := ...`, `FOCUS`) and failed turns (`FAIL ...`) append to Zone 3 (so the model observes `RES`/`WIT`/errors) but do **not** mutate kernel state, do **not** mark `?cur` as touched, and do **not** set any stack marks (though a `FAIL E_TEST`/`E_CONF` caches its `(WitList, d_wit)` on `?cur` for a compatible `BAN`). To prevent pre-mark spam loops in RL, the harness enforces a consecutive non-mutating turn cap (default `8` consecutive `FAIL`/`EVAL`/`FOCUS` turns → episode terminated as failed).
    - Committed state-mutating turns record stack indices in Zone 3:
      - `mark_slot(@k)`: index of `STEP @k ...` or `CALL @k ...` (active while `@k` is on Zone 3, including while a local cut `@k := ?h` is pending).
      - `mark_step(?h)`: stack of indices of committed `STEP`/`CALL @k` turns directly owned by `?h`.
      - `mark_try(?h)`: index of the committed refinement (`TRY`/`INTRO`/`IND`/`RW`/`UNFOLD`/`CALL ?h`) on `?h`.
      - `mark_cut(?h)`: index of `STEP @k : T := ?h` (active while `?h` is that cut's hole).
  - **Exact `BACK (Hole | Slot)` semantics:**
    1. **`BACK @k`:** Valid iff `mark_slot(@k)` is active on Zone 3 (else `FAIL E_TERM`). Truncates Zone 3 back to `mark_slot(@k)` (undoing `@k` and all chronologically later turns—including any pending cut `?h` or subsequent `TRY`—while **preserving** all earlier `STEP`s on `@k`'s owner hole `?owner`), restores focus to `?owner`, and emits `BAN @k : cap(compact(T)) := <rhs> [WIT ...]` (where `<rhs>` is `cap(compact(def))` for direct `STEP`, `O_SYNTH`, `O_SIMP`, or a **solved** transparent local cut whose term was completed before rollback, and `_` strictly for an opaque `ProofOracle` binding or an **unsolved/pending** local cut).
    2. **`BACK ?h` (three-phase):**
       - **Phase 1 — If `mark_try(?h)` is active:** Truncates Zone 3 back to `mark_try(?h)` (**preserving** any prior `STEP`/`CALL @k` bindings on `?h`!), restores focus to `?h`, and emits `BAN ?h := <BanRhs> [WIT ...]`.
       - **Phase 2 — Else if `mark_step(?h)` is non-empty:** Pops the **most recent** scratch `STEP`/`CALL @k` owned by `?h` (truncating Zone 3 back to `mark_slot(@k)` while preserving earlier `STEP`s on `?h`), restores focus to `?h`, and emits `BAN @k : cap(compact(T)) := <rhs> [WIT ...]`.
       - **Phase 3 — Else if `mark_cut(?h)` is active** (untouched local cut `STEP @k : T := ?h`): Truncates Zone 3 back to `mark_cut(?h)`, aborts the cut, unlocks `@k`, returns focus to `?p`, and emits `BAN @k : cap(compact(T)) := _ [WIT ...]`.
       - **Otherwise:** Returns `FAIL E_TERM`.
    - **Root-emptying rule:** Whenever any `BACK` truncates to a stack index that has **zero preceding committed state-mutating turns in Zone 3** (i.e., rolling back the very first committed turn on `?0`), truncate **all** of Zone 3 to empty (clearing any leading pre-mark read-only/`FAIL` turns as well).
  - **Compact, tactic-aware, grammar-valid `BAN` construction & scope-safe `WIT`:**
    - Define `cap(expr, budget = 64 tokens)`: deterministic top-down printer applied per printed `Term` in `BAN` that replaces deepest compound `Term` or `CodeArg` subtrees with `_` if `expr` exceeds `budget` tokens (never pruning inside `ScalarLit`, `BVWidth`, or `NatLit`), guaranteeing every `BAN` is bounded and 100% valid under Section 3's LL(2) grammar.
    - Let `compact(expr)` collect all discarded scratch `@`-slots (from the truncated suffix) transitively referenced by `expr` in topological dependency order (surviving ancestor `@`-slots remain live and unexpanded):
      - Any discarded opaque `ProofOracle` `@`-slot is replaced with `_`.
      - Any other discarded `@`-slot referenced **once** is inlined directly; any referenced **≥2 times** is bound once via an enclosing core `(let T <def> <body>)` in topological order (capture-avoidingly via internal De Bruijn indices).
    - For Phase-1 `BACK ?h`:
      - If a structural tactic (`INTRO`, `IND $k`, `RW eq [k]`, `UNFOLD (@k | Lk)`) refined `?h`, emit compact tactic-form `BAN ?h := INTRO` / `BAN ?h := IND $k` / `BAN ?h := RW cap(compact(eq)) [k]` / `BAN ?h := UNFOLD target` (`[WIT ...]`)—never dumping raw elaborated `elim`/`subst` terms!
      - If `TRY ?h := t` refined `?h`, emit `BAN ?h := cap(compact(t)) [WIT ...]`.
      - If `CALL ?h := ProofOracle` refined `?h`, emit `BAN ?h := _ [WIT ...]`.
    - **Zone placement:**
      - If the rollback leaves **Zone 3 empty** (root `BACK ?0` or root-level `BACK @k` / root cut-abort), append `BAN` permanently to **Zone 2** (zero Zone-3 RoPE shift, zero dangling `@`-slots, zero root-cut amnesia).
      - Otherwise (Zone 3 is non-empty after truncation), append `BAN` to the tail of **Zone 3** at the truncation point (never mutating Zone 2).
    - **Scope-safe `WIT` attachment:** Take the most recent cached `(WitList, d_wit)` from a `FAIL E_TEST`/`E_CONF` occurring chronologically inside the truncated Zone-3 suffix (or directly on `?h` when aborting an untouched cut). Let `d_target` be the active context depth at the rollback target (`?owner` for `BACK @k`, `?h` for Phase 1/2 `BACK ?h`, `?p` for Phase 3 cut-abort). Attach `WIT WitList` to `BAN` **iff** (a) every `CtxVar $j` in `WitList` satisfies `j < d_target`, **AND** (b) if `WitList` contains any `LocVar ^k`, then `d_wit == d_target` (where `^k` refers to the peeled universal binder(s) of the failing subgoal at depth `d_target`, never a deeper destroyed branch). Otherwise omit `WIT` from `BAN` so orphaned witnesses never leak across scopes.
- **3-Zone Context Layout:**
  - **Zone 1 (`<BOS> ...`, static, permanently KV-cached):** Problem specs (`L0..`) and initial `GOAL ?0`.
  - **Zone 2 (`<Z2> ...`, monotonic, append-only):** Closed `LEARN`/`CALL Lk` lemmas + root `BAN` fingerprints (capped at 64 tokens each).
  - **Zone 3 (`<Z3> ...`, stack, prefix-truncated on `BACK`):** Live turns + child `BAN`s on the active proof tree.
  - *KV-cache note:* Root `BAN` appends to Zone 2 only when Zone 3 is already empty (zero extra invalidation). Mid-branch `LEARN`/`CALL Lk` appends to Zone 2 and shifts Zone 3's RoPE positions (requiring a Zone-3 KV recompute, which is rare).

### 4.5 Sound, Modular `Code`, `run`, `cost`, and `c_app`
- **First-order value types (`FType`) & scalar arity cap:**
  - `FType` consists of `Bool`, `Nat`, `Int`, `(BV w)` (`1 <= w <= 4096`, including `BV8`/`BV16`/`BV32`/`BV64`), and non-dependent product `(sig A B)` where `A, B ∈ FType` (`B` does not mention `^0`).
  - Define scalar leaf count `arity(Bool) = arity(Nat) = arity(Int) = arity(BV w) = 1`, `arity(sig A B) = arity(A) + arity(B)`. Every `FType` appearing in `(Code A B)`, any intermediate `CodeExpr` type, or any `O_SMT`/`O_FUZZ`/`O_SYNTH` type MUST satisfy **`arity(T) <= 64`** (else `FAIL E_UNSUP`).
- **`Code A B` typing judgment (`Γ; Δ ⊢ e ⇒ T` / `Γ; Δ ⊢ e ⇐ T`):**
  - Checking a `CodeExpr` `e` against `(Code A B)` requires `A, B ∈ FType` (`arity(A), arity(B) <= 64`), initializes `Δ = [A]`, and checks `Γ; Δ ⊢ e ⇐ B` (rejecting `_` in `CodeArg` with `FAIL E_TYPE` outside `BAN`):
    - `(c_var k)`: requires `k < len(Δ)` (unbounded `NatLit`); synthesizes `Δ[k]`.
    - `(c_const v)`: requires `v` to be a **scalar** ground `FType` literal (`Bool`, `Nat`, `Int`, `(bv w val)`); synthesizes its type (build constant pairs via `(c_op pair ...)`).
    - `(c_let e1 e2)`: synthesizes `e1 ⇒ T1` (`arity(T1) <= 64`), extends `Δ' = Δ ++ [T1]`, checks/synthesizes `e2` under `Δ'` (to refine a shared sub-circuit with a hole, introduce it via `STEP @k : (Code A T1) := ?h` and invoke `(c_app @k ...)`).
    - `(c_app f e)`: modular composition of an object-layer `Term` `f : (Code T1 T2)` (which may be `@k`, `Lk`, an inline `CodeExpr`, or a fresh hole `?h` in checking mode) applied to `e : T1`:
      - **Synthesis mode:** if `f` synthesizes `(Code T1 T2)`, checks `e ⇐ T1` and synthesizes `T2`; if `f` is an inline `CodeExpr`, synthesizes `e ⇒ T1` first, then synthesizes `Γ; [T1] ⊢ f ⇒ T2` (matching `(run c x)`).
      - **Checking mode** (when `f` is a hole `?h` or checking-only term against expected `T2`): synthesizes `e ⇒ T1` and checks `f ⇐ (Code T1 T2)`.
    - `CodeOp` arities & carriers:
      - **Unary:** `bnot`, `fst`, `snd`; plus width-parameterized `(c_op zext BVWidth e)`, `(c_op sext BVWidth e)`, `(c_op extract NatLit NatLit e)`.
      - **Binary:** `add`, `sub`, `mul`, `div`, `mod`, `ltb`, `leb`, `sltb`, `sleb`, `eqb`, `band`, `bor`, `bxor`, `shl`, `lshr`, `ashr`, `concat`, `pair`.
      - **Ternary:** `ite`.
      - Each `CodeOp` inherits Section 5.2's exact carrier/width restrictions (`zext`/`sext` require `e ⇒ BV w_in` with `w >= w_in`; `extract` requires `e ⇒ BV w_in` with `0 <= lo <= hi < w_in`; `concat` synthesizes `e1 ⇒ BV w1`, `e2 ⇒ BV w2` with `w1 + w2 <= 4096` and returns canonical `BV (w1 + w2)`).
    - `(c_op pair e1 e2)`: in checking mode against `(sig T1 T2)`, checks `e1 ⇐ T1` and `e2 ⇐ T2`; in synthesis mode, synthesizes `e1 ⇒ T1`, `e2 ⇒ T2`, and `(sig T1 T2)` (checking `arity(T1) + arity(T2) <= 64`, else `FAIL E_UNSUP`).
    - `(c_op fst e)` / `(c_op snd e)`: synthesize `e ⇒ (sig T1 T2)` and project `T1` / `T2`.
    - `(c_op ite c t f)`: checks `c ⇐ Bool`; in checking mode against `T`, checks `t ⇐ T` and `f ⇐ T`; in synthesis mode, synthesizes `t ⇒ T` and checks `f ⇐ T`.
    - **Same-carrier `CodeOp`s (`add..mod`, `band..ashr`):** In checking mode against `T ∈ FType`, propagate `T` into all operands (so checking-only `(c_app ?h ...)` works in *any* operand position). In synthesis mode, synthesize carrier `T` from the first synthesizing operand (left-to-right) and check remaining operands against `T`.
    - **Comparison `CodeOp`s (`ltb`, `leb`, `sltb`, `sleb`, `eqb`):** Result is `Bool`; synthesize carrier `T` from `e1` (fallback `e2` if `e1` is checking-only) and check the other operand against `T`.
- **Curried `run` and syntactic `cost`:**
  - `run : Π {A B : FType}, (-> (Code A B) (-> A B))` evaluates `e` in `env = [x]`, with `run (c_app f e) x ≡ run f (eval_code e [x])`.
  - `cost : Π {A B : FType}, (-> (Code A B) Nat)` structurally counts non-plumbing `c_op` nodes: `N0` on `c_var`, `c_const`, and `pair`/`fst`/`snd`; `N1` on all other `c_op`s (including `zext`/`sext`/`extract`/`concat`/`ite`); and additive across `c_let`, `c_app` (`cost f + cost e`), and sub-expressions.

### 4.6 Built-in Inductives, Exact `elim` Rules, Type-Directed NbE, & `EVAL`
- **Exact `(elim motive scrutinee cases...)` signatures:**
  - `Bool` (`motive : (-> Bool s)`, 2 cases): `c_true : motive true`, `c_false : motive false`.
  - `Nat` (`motive : (-> Nat s)`, 2 cases): `c_zero : motive N0`, `c_succ : (pi Nat (-> (motive ^0) (motive (succ ^0))))`.
  - `Int` (`motive : (-> Int s)`, 2 cases): `c_pos : (pi Nat (motive (ipos ^0)))`, `c_neg : (pi Nat (motive (ineg ^0)))`. Backed by `BigInt`: `(int n)` (`n >= 0`) parses to `(ipos n)` and `(int <-k>)` (`k >= 1`) parses to `(ineg (k - 1))`. (`ipos`/`ineg` serve both as `Nat -> Int` embeddings and as sign-case splitters for `Nat`-indexed reasoning over `Int`.)
  - `List A` (`motive : (-> (List A) s)`, 2 cases): `c_nil : motive (nil A)`, `c_cons : (pi A (pi (List A) (-> (motive ^1) (motive (cons ^0 ^1)))))`.
  - `Or P Q` (**`motive : (-> (Or P Q) Prop)` ONLY**, 2 cases): `c_inl : (pi P (motive (inl ^0)))`, `c_inr : (pi Q (motive (inr ^0)))`.
  - `ex A P` (**`motive : (-> (ex A P) Prop)` ONLY**, 1 case): `c_ex : (pi A (pi (P ^0) (motive (pair ^0 ^1))))`.
  - `Eq A x y` (`motive : (pi A (-> (Eq A x ^0) s))`, 1 case, into `Prop` or `Type`): `c_refl : motive x refl`. Shorthand `(subst P eq pf)` takes `P : (-> A s)`, `eq : (Eq A x y)`, `pf : (P x)` → `(P y)` (left-to-right).
- **Opaque `BV`:** `BV w` (`1 <= w <= 4096`) is backed by `BigUint mod 2^w`, opaque to `elim` (reasoned about via `decide`, `O_RING`, `O_SMT`, and cross-width `zext`/`sext`/`extract`/`concat`; `BV`↔`Nat`/`Int` casts are intentionally omitted in v1.0 to keep `O_SMT` inside decidable `QF_BV`).
- **Fuel-bounded type-directed NbE & `EVAL`:**
  - Definitional equality (`≡`) is checked via **type-directed conversion** performing β, δ (`@`/`L*`), ζ (`let`), ι (constructors/stdlib), **K-reduction** on type-annotated `Eq`-eliminator/`subst` nodes (`lhs ≡ rhs` at type `A` → reduce to `c_refl`/`pf`), **η (for `lam`, `sig` surjective pairing `p ≡ pair (fst p) (snd p)`, and `Top` `u ≡ unit`)**, and `Prop` proof irrelevance (`p1 ≡ p2 : P`).
  - To prevent `BigUint`/`BigInt` repeated-squaring, `Nat`-`elim`, DAG-printing, or recursive-K-reduction DoS during RL, NbE and conversion share a single step cap per command (default `50,000` reductions) AND a runtime `BigUint`/`BigInt` magnitude cap (`<= 8,192` bits), returning `FAIL E_FUEL` if either is exceeded.
  - `EVAL t [fuel]` (default fuel `10,000`) normalizes pure terms via NbE in the active hole's context and returns `RES <val>` (or `FAIL E_FUEL` if the step, `8,192`-bit magnitude, or `2,048`-token output budget is exhausted).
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
| `Prop` connectives | `Top`, `Bot`, `And`, `Or`, `Not`, `Iff`, `(-> P Q)` (`P, Q : Prop`) | `true`, `false`, `(and ...)`, `(or ...)`, `(not ...)`, `(= ...)`, `(=> <enc P> <enc Q>)` |
| `Bool` ops & `eqb` | `true`, `false`, `band`/`bor`/`bxor`/`bnot`, `ite` (at `Prop` or `FType`), `eqb` (on `FType`) | `true`, `false`, `and`/`or`/`xor`/`not`, `ite` (distributed componentwise for `FType` `sig`), `=` (componentwise for `FType` `sig`) |
| `FType` quantifiers | `(pi A P)` / `(-> A P)` / `(ex A P)` (`A ∈ FType`, `arity(A) <= 64`, `P : Prop`; **quantifying over the sort `A ≡ Prop` or non-`FType` `A` rejected `E_UNSUP`**) | `(forall ...)` / `(exists ...)` over flattened `FType` scalar sorts, guarding **every** `Nat` scalar leaf `n_i` (including inside nested `sig`) with `(and (>= n_1 0) ...)` as `(=> <guards> ...)` for `forall` and `(and <guards> ...)` for `exists` |
| `Nat` var / `succ` | `n : Nat` (`n >= 0`), `succ n = n + 1` | `(assert (>= n 0))` for every flattened `Nat` leaf of Skolemized `FType` vars; `(+ n 1)` |
| `Nat` `sub x y` | Truncating: `max(0, x - y)` | `(ite (< x y) 0 (- x y))` |
| `Int` `ipos n`, `ineg n` | `+n` and `-(n + 1)` (`n : Nat`) | `n` and `(- (- 1) n)` |
| `Int` `div`, `mod` | **Euclidean** (`0 <= mod x y < |y|` for `y ≠ 0`; use `num_traits::Euclid` `div_euclid`/`rem_euclid` in Rust, NOT truncating `/` or `%`); `div x 0 = 0`, `mod x 0 = x` | `(ite (= y 0) 0 (div x y))` / `(ite (= y 0) x (mod x y))` |
| `Nat` `div`, `mod` | `div x 0 = 0`, `mod x 0 = x` | Same explicit zero-guard over `Int >= 0` |
| `BV w` (`w >= 1`) `div`, `mod` | Unsigned; `div x 0 = 0`, `mod x 0 = x` | Explicit zero-guard (SMT `bvudiv x 0` is `~0`, **NOT** `0`!) |
| `BV w` `shl`/`lshr`/`ashr` | `(op x k)` with **`k : (BV w)`**; `k >= w` yields `0` (`shl`/`lshr`) or sign-fill (`ashr`) | Direct `bvshl` / `bvlshr` / `bvashr` (native SMT-LIB2) |
| `BV w` casts & slicing | `(zext w x)`, `(sext w x)` (`w >= w_in`), `(extract hi lo x)` (`0 <= lo <= hi < w_in`), `(concat x y)` (`w1+w2 <= 4096`) | `((_ zero_extend (w - w_in)) x)` (identity if `w = w_in`), `((_ sign_extend (w - w_in)) x)`, `((_ extract hi lo) x)`, `(concat x y)` |
| `BV w` comparisons | `Lt`/`Le`/`ltb`/`leb` = **unsigned**; `sLt`/`sLe`/`sltb`/`sleb` = **signed** (two's complement; for `w=1`, `1` is `-1`) | `bvult`/`bvule` and `bvslt`/`bvsle` |
| `FType` non-dep `sig` | `(sig T1 T2)` (`T1, T2 ∈ FType`, `arity <= 64`, with kernel `sig` η-equality) | Flatten/uncurry into scalar SMT variables (no SMT datatype sorts); distribute `fst`/`snd` over `ite`, `let`, and `c_let` (binding scalar components in parallel `let`s); split `Eq` componentwise |
| Core `let` & `Code` `c_let` / `c_app` | Local DAG binding / sub-`Code` call; `(run (ite c c1 c2) x)` distributes during partial eval | Preserve as SMT-LIB2 `(let ((v_k <enc e1>)) <enc e2>)` for `c_let` and for core `let` when `T ∈ FType` (`arity <= 64`) or encodable `Prop` (parallel scalar bindings when `e1 : sig`), and **ζ-unfold** core `let` during partial eval when `T` is non-`FType`/non-`Prop` (e.g., `Code`, `List`, functions); emit non-recursive `(define-fun ...)` per shared `c_app` target (one `(define-fun f_i ...)` per scalar output leaf when `T2` is a `sig`, **lambda-lifting any captured `pi`/`ex`/`let`-bound `^k` into extra `define-fun` parameters**, and aborting with `FAIL E_FUEL` if encoded SMT AST exceeds `50,000` nodes) |
| Opaque `FType` subterms (`UF`) | Non-encodable quantifier-free subterm `u : T` (`T ∈ FType`, `arity(T) <= 64`, e.g., `(len xs)`, `(get xs i d)`) with no captured `pi`/`ex`/`let`-bound `^k` | Deduplicated fresh SMT scalar constant(s) `uf_i` for flattened `enc(T)` (with `(assert (>= uf_i 0))` for every `Nat` leaf); sets `used_uf_abstraction = true` |

- **Strict SMT-encodable fragment (non-empty `FType` + `UF` invariant):** Before invoking Z3/cvc5, the kernel checks that the target has type `Prop` (else `FAIL E_TYPE`)—in **empty context `∅`** for closed `CALL Lk := O_SMT P`, or in `?cur`'s context otherwise—and performs **sharing-preserving partial evaluation** within NbE fuel (`FAIL E_FUEL` if exhausted: unfolding transparent `@`-slots, closed `L*` definitions, `Eqv`, concrete `run`/`cost`/`len`/ι-redexes, and distributing `run`/`cost` over `ite` while preserving `let`/`c_let`/`c_app` DAG sharing). The resulting formula MUST be built purely from the `Prop` connectives above, `FType` comparisons/values (`Bool`, `Nat`, `Int`, concrete-width `BV w` with `1 <= w <= 4096`, flattened non-dependent `FType` `sig` products with `arity <= 64`), and quantifier-free `UF`-abstracted `FType` subterms—every `FType` is strictly inhabited, preserving SMT-LIB2's non-empty-sort soundness invariant. `Eq` is permitted **ONLY** at `FType` (NEVER `Eq` on `Prop`, `Type`, `pi`/`->`, dependent `sig`, `List`, or `Code`). Any *referenced* unsupported term (including `pi Prop ...`, dependent `pi` over `Prop`, or an opaque `FType` subterm capturing a quantifier-bound `^k`) returns `FAIL E_UNSUP`—never approximate.
- **Airtight `sat` → `E_CONF` guard & context-variable tracking:**
  - Every context variable `$j` in active scope (empty for `CALL Lk`) is classified as either: (a) an `FType` variable with `arity <= 64` (declared in SMT), (b) an encodable `Prop` hypothesis (asserted in SMT), or (c) **unencoded** (any other type—unencodable `Prop` hypothesis like `Reach`, dependent `sig`, `List`, `pi`, `Type`, etc.). If *any* context variable falls in (c), set `has_unencoded_ctx = true`.
  - `O_SMT` returns `OK` **iff** the negated goal yields `unsat` (sound regardless of `has_unencoded_ctx` or `used_uf_abstraction`, because dropping hypotheses and abstracting subterms strictly weakens the solver).
  - `O_SMT` returns `FAIL E_CONF [WIT WitList]` **iff** Z3 returns `sat` **AND** `has_unencoded_ctx == false` **AND** `used_uf_abstraction == false`. If Z3 returns `sat` when either flag is `true`, `O_SMT` returns **`FAIL E_UNSUP`** (no `WIT`, preventing spurious refutations in contradictory or abstracted contexts).
  - Z3 `unknown`/timeout or SMT AST node cap (`> 50,000`) returns `FAIL E_FUEL`.
- **Canonical labeled `WIT` encoding & out-of-band axiom certificate:** Whenever `O_SMT`, `O_SAT`, or `O_FUZZ` emits a counterexample `WIT`, it collects labeled assignments `(var := val ;)` ordered by (i) ascending referenced free context variables `$j` (`$j := v_j ;`) followed by (ii) universally quantified binders `^0, ^1, ...` stripped by peeling alternating outer `pi` binders (`A ∈ FType` in `O_SMT`/`O_FUZZ`, or `A ≡ Prop` in `O_SAT`), `->` `Prop` premises, and unused inhabited non-dependent `(-> A ...)` (`A ∈ FType` in `O_SMT`/`O_FUZZ`, or `A ≡ Prop` in `O_SAT`, which add no `^k` witness slot so `^k` indices match the printed `Term` exactly) from the target `Prop` (mapping `Prop` atoms in `O_SAT` to `Top`/`Bot` and `FType` values to canonical ground literals): omit `WIT` if 0 assignments exist; otherwise emit `WIT [ $j := v_j ; ... ^k := v_k ; ]`. On `QED`, the token reply is plain `OK`, while the kernel emits the full transitive set of tracked `O_SMT` axioms **out-of-band** in the host verification certificate/log for RL reward shaping and auditability.
- **Mandatory pre-RL gate:** Run a continuous **differential fuzzer** on 100K+ random ground formulas (heavily weighted toward `w = 1`, `0`, `1`, `INT_MIN`, `INT_MAX`, `k >= w`, `zext`/`sext`/`extract`/`concat` boundaries, negative `Int`, `ipos`/`ineg`, nested `sig` `Nat` quantifiers, `let`, `c_app` under quantifiers, `run (ite ...)`, and `div`/`mod` by `0`) asserting `EVAL(f) == Z3(f)` before enabling Stage-2 RL.

---

## 5. Standard Library & Oracles (77 tokens)

### 5.1 Logic & Equality (11 tokens)
| Token | Signature / Form | Semantics |
| :--- | :--- | :--- |
| `And` | `(And P Q) : Prop` | Conjunction ($P \land Q$); intro `(pair p q)`, elim `fst`/`snd` or `IND`. |
| `Or`, `inl`, `inr` | `(Or P Q) : Prop` | Disjunction ($P \lor Q$); canonical intros `(inl p)` / `(inr q)`, `Prop`-only `elim`/`IND`. |
| `Not` | `(Not P) : Prop` | Transparently `(-> P Bot)`. |
| `Iff` | `(Iff P Q) : Prop` | Transparently `(And (-> P Q) (-> Q P))`. |
| `cong` | `(cong f eq)` | Universe-polymorphic: `f : (-> A B)`, `eq : Eq A x y` → `Eq B (f x) (f y)`. |
| `sym` | `(sym eq)` | Universe-polymorphic: `eq : Eq A x y` → `Eq A y x`. |
| `trans` | `(trans e1 e2)` | Universe-polymorphic: `e1 : Eq A x y`, `e2 : Eq A y z` → `Eq A x z`. |
| `decide` | `decide` *(0-arg atom)* | Kernel reflection over the decidable ground `Prop` fragment (Section 4.3). |
| `eqb` | `(eqb x y) : Bool` | Decidable computational equality restricted to `EqType` (Section 4.3). |

### 5.2 Numbers & Bitvectors (36 tokens)
| Token | Signature / Form | Semantics |
| :--- | :--- | :--- |
| `Nat`, `succ` | `: (Type N0)`, `(-> Nat Nat)` | Arbitrary-precision $\mathbb{N}$ (`BigUint`) and canonical successor. |
| `Int`, `int`, `ipos`, `ineg` | `: (Type N0)` | Arbitrary-precision $\mathbb{Z}$ (`BigInt`), explicit literal `(int SignedLit)`, and `Nat -> Int` constructors `+n` / `-(n+1)`. |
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
| `map` | `(map f xs)` | `f : (-> A B)`, `xs : List A` → `List B`. |
| `fold` | `(fold f init xs)` | Left fold: `f : (-> B (-> A B))`, `init : B`, `xs : List A` → `B`. |
| `zip` | `(zip xs ys)` | `List A` × `List B` → `List (sig A B)` (truncates to shorter). |
| `slice` | `(slice xs lo hi)` | `xs : List A`, `lo, hi : Nat` → elements `lo <= i < min(hi, len xs)` (`(nil A)` if `lo >= hi`). |

### 5.4 Quoted Synthesis AST & State-Space Verification (12 tokens)
| Token | Signature / Form | Semantics |
| :--- | :--- | :--- |
| `Code` | `(Code A B) : (Type N0)` | Deeply embedded first-order DAG AST (`A, B ∈ FType`, `arity <= 64`). |
| `c_var`, `c_const`, `c_let`, `c_op`, `c_app` | `CodeExpr` constructors | Unbounded `(c_var NatLit)`, scalar literal, DAG let, `CodeOpTail`, and modular composition `(c_app f e)`. |
| `run` | `(run c)` / `(run c x)` | Curried kernel interpreter: `(-> (Code A B) (-> A B))`. |
| `cost` | `(cost c) : Nat` | Structural count of non-plumbing `c_op` nodes in `c` (additive over `c_let`/`c_app`). |
| `StepRel` | `(StepRel S)` | Transparently `(-> S (-> S Prop))`. |
| `Reach` | `(Reach S R s0 s) : Prop` | Transparent impredicative closure (`S` may be `_`): `(pi (-> S Prop) (-> (^0 s0) (-> (pi S (pi S (-> (^0 ^1) (-> (R ^1 ^2) (^0 ^2))))) (^0 s))))`. |
| `Inv` | `(Inv S R s0 P) : Prop` | Transparently `(pi S (-> (Reach S R s0 ^0) (P ^0)))` (`S` may be `_`). |
| `Eqv` | `(Eqv A B f g) : Prop` | Transparently `(pi A (Eq B (f ^0) (g ^0)))` (`A`, `B` may be `_`). |

*(Transparent macros `StepRel`, `Reach`, `Inv`, and `Eqv` above are shown at `local_depth = 0`; when expanded under enclosing binders, the kernel shifts bound De Bruijn indices capture-avoidingly.)*

### 5.5 Classical Oracles (`CALL`, 8 tokens — Phased v1.0 / v1.1+ Roadmap)

| Tier | Oracles | v1.0 Status & Fragment | Reply & Binding Semantics |
| :--- | :--- | :--- | :--- |
| **A (v1.0 Kernel-Checked)** | `O_SAT` | **v1.0 native (~300 LoC):** Pure-`Prop` CNF (`And`, `Or`, `Not`, `Iff`, `Top`, `Bot`, `(-> P Q)` over `Prop`, plus alternating outer `(pi Prop ...)` quantifiers, `->` `Prop` premises, and unused non-dependent `(-> Prop ...)` peeled/Skolemized to fresh CNF atoms and re-abstracted via `lam`) via CaDiCaL + in-kernel LRAT proof verifier grounded in explicit `Prop` `dne` (Section 4.1). Forms: `CALL ?h := O_SAT`, `CALL @k/Lk/_ := O_SAT P` (target MUST have type `Prop`, else `FAIL E_TYPE`). Before Tseitin encoding, performs fuel-bounded βδιζ-unfolding of transparent `@`-slots, `L*`, `Not`, and `Iff` (`FAIL E_FUEL` if exhausted), and ingests all active context hypotheses `$j : H_j` where `H_j : Prop` (empty context `∅` for closed `CALL Lk`), abstracting any remaining non-connective `Prop` sub-formulas (`Eq`, `Le`, `Reach`, etc.) as opaque Tseitin atoms. *(Boolean `Bool` equations use `O_SMT` in v1.0.)* | Verifies LRAT proof in kernel; closes `?h` or binds `@k/Lk : P`. On CaDiCaL `sat`: returns `FAIL E_CONF [WIT WitList]` **ONLY** when (a) every CNF atom is a distinct free `$j : Prop` or peeled outer `pi`-bound `Prop` variable (zero opaque Tseitin atoms), AND (b) every context variable in scope is either `$j : Prop` or an encoded propositional hypothesis (zero unencoded context variables); otherwise returns `FAIL E_UNSUP` (no `WIT`, never a spurious refutation). |
| **A (v1.1+ Certifiers)** | `O_RING`, `O_LIA`, `O_AUTO`, `O_SIMP` | **Token-frozen for v1.0:** `O_RING` (poly eqs on `Int`/`BV`), `O_LIA` (linear `Nat`/`Int`), `O_AUTO` (FO congruence + `L*`)—all require target `: Prop`; `O_SIMP` (`CALL @k/Lk/_ := O_SIMP t` → `RES t'`, binds `@k/Lk : Eq A t t'`, directly usable with `RW`). In v1.0, either return `E_UNSUP` (strict mode) or delegate `O_RING`/`O_LIA` to tracked-axiom `O_SMT` until v1.1+ proof-producing certifiers land. | Kernel-checked certificate in v1.1+ (or tracked-axiom fallback in v1.0); never silently trusted without logging. |
| **B (v1.0 Tracked SMT)** | `O_SMT` | **v1.0 native:** Section 4.8 `FType` (`arity <= 64`) + `Prop`-connective + quantifier-free `UF` fragment via Z3/cvc5 (empty context `∅` for closed `CALL Lk`). Forms: `CALL ?h := O_SMT`, `CALL @k/Lk/_ := O_SMT P` (target MUST have type `Prop`, else `FAIL E_TYPE`). | Closes `?h` or binds target `: P` + logs tracked axiom out-of-band iff negated goal is `unsat`; returns `E_CONF [WIT WitList]` iff `sat` with zero unencoded context/UF abstractions (else `E_UNSUP` on `sat`, `E_FUEL` on `unknown`/AST cap). |
| **C (v1.0 Untrusted)** | `O_FUZZ`, `O_SYNTH` | **v1.0 native:** `CALL _ := O_FUZZ Term` (bare `?h` fuzzes `?h`'s `Prop` goal; otherwise `Term ⇐ Prop`, else `E_TYPE`/`E_UNSUP`): unfolds transparent `@`/`L*` within NbE fuel, collects all referenced free context variables `$j` (requiring every referenced `$j` to be `FType` with `arity <= 64`, else `E_UNSUP`), peels alternating outer `pi` `FType` (`arity <= 64`) binders, decidable `->` `Prop` premises, and unused non-dependent `(-> A ...)` (`A ∈ FType`, `arity <= 64`), and requires a quantifier-free decidable `EqType`/`FType` body (rejecting `ex` and nested quantifiers with `E_UNSUP`). Filters candidate assignments against all peeled `->` premises AND all active context hypotheses `$i : H_i` (`H_i : Prop`) referencing any sampled `$j` (returning `E_UNSUP` if any such premise/hypothesis is undecidable). For finite product domains with total cardinality `<= M_max` (`2,048`, including 0-variable ground formulas of size 1 and small `Bool`/`BV` domains), enumerates exhaustively; otherwise draws `M_max = 2,048` boundary-weighted + random `FType` samples with replacement. `CALL @k/Lk/_ := O_SYNTH spec` (`<= 6` AST nodes over elaborated `(lam (Code A B) P)` with `arity(A), arity(B) <= 64`, where `P` unfolds to a conjunction of `(Eq B (run ^0 in_i) out_i)` whose `in_i`, `out_i` normalize via NbE to ground `FType` values, plus optional `(Lt/Le (cost ^0) bound)` with ground `NatLit` `bound`; malformed spec → `E_UNSUP`). | `O_FUZZ`: `FAIL E_TEST [WIT WitList]` on first falsifying valid assignment (omitting `WIT` for 0-variable ground goals); `OK` iff all valid assignments pass AND either exhaustive enumeration found `>= 1` valid assignment or random sampling found `>= M_min` (`16`) valid assignments (never proves); `FAIL E_FUEL` if too few valid assignments satisfy preconditions (preventing vacuous `OK`). `O_SYNTH`: `RES <Code>` binding `@k` or closed `Lk : (Code A B)` (never inhabits `Prop`), or `FAIL E_FUEL` if no `<= 6`-node solution exists. |

---

## 6. Verified Worked Examples

*(All 7 examples below parse under Section 3's exact LL(2) EBNF, obey all canonical literal/width/escape rules, and type-check under Section 4's invariant `$`, term-local `^`, non-binding `->`, granular `BACK`, and labeled `WIT` semantics.)*

### 6.1 Signed 32-Bit Branchless ReLU Synthesis (`BV32`, `->`, `_`, `O_FUZZ`, `BACK @0`, & `O_SMT`)

```text
LEARN L0 : (-> BV32 BV32) := (lam BV32 (ite (sltb ^0 (bv BV32 N0)) (bv BV32 N0) ^0))
OK
GOAL  ?0 : (sig (Code BV32 BV32) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N4)))
OK
STEP  @0 : (Code BV32 BV32) := (c_op band (c_var N0) (c_op bnot (c_op lshr (c_var N0) (c_const (bv BV32 <1F>)))))
OK
TRY   ?0 := (pair @0 (pair ?1 ?2))
OK    [ [ ] ?1 : (Eqv _ _ (run @0) L0) ; [ ] ?2 : (Lt (cost @0) N4) ; ]
CALL  _ := O_FUZZ ?1
FAIL  E_TEST WIT [ ^0 := (bv BV32 <80000000>) ; ]
BACK  @0
BAN   @0 : (Code BV32 BV32) := (c_op band (c_var N0) (c_op bnot (c_op lshr (c_var N0) (c_const (bv BV32 <1F>))))) WIT [ ^0 := (bv BV32 <80000000>) ; ]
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

*(Note: `BACK @0` rolls back the buggy `@0` and its downstream `TRY ?0` in one step, directly blaming `@0` in a Zone-2 `BAN` without bloating the `BAN` with `(pair ... (pair ?1 ?2))`.)*

### 6.2 Pure Kernel Deduction (`Or` Commutativity via `->`, `INTRO`, & `IND`)

```text
GOAL  ?0 : (pi Prop (pi Prop (-> (Or ^0 ^1) (Or ^1 ^0))))
OK
INTRO
OK    [ [ $0 : Prop ; ] ?1 : (pi Prop (-> (Or $0 ^0) (Or ^0 $0))) ; ]
INTRO
OK    [ [ $1 : Prop ; ] ?2 : (-> (Or $0 $1) (Or $1 $0)) ; ]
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

### 6.3 Non-Vacuous `Int` State-Machine Invariant Proof (`->`, `INTRO`, Non-Silent Jump, & `O_SMT`)

```text
LEARN L0 : (StepRel Int) := (lam Int (lam Int (Eq _ ^1 (add ^0 (int N1)))))
OK
GOAL  ?0 : (Inv _ L0 (int N0) (lam Int (Le (int N0) ^0)))
OK
INTRO
OK    [ [ $0 : Int ; ] ?1 : (-> (Reach _ L0 (int N0) $0) (Le (int N0) $0)) ; ]
INTRO
OK    [ [ $1 : (Reach _ L0 (int N0) $0) ; ] ?2 : (Le (int N0) $0) ; ]
TRY   ?2 := ($1 (lam Int (Le (int N0) ^0)) ?3 ?4)
OK    [ [ ] ?3 : (Le (int N0) (int N0)) ; [ ] ?4 : (pi Int (pi Int (-> (Le (int N0) ^0) (-> (L0 ^0 ^1) (Le (int N0) ^1))))) ; ]
TRY   ?3 := decide
OK    [ [ $0 : Int ; $1 : (Reach _ L0 (int N0) $0) ; ] ?4 : (pi Int (pi Int (-> (Le (int N0) ^0) (-> (L0 ^0 ^1) (Le (int N0) ^1))))) ; ]
CALL  ?4 := O_SMT
OK
QED
OK
```

### 6.4 Multi-Argument `Code` DAG with `c_let` Sharing (`(x + y)^2` in Cost 2)

```text
LEARN L0 : (-> (sig BV32 BV32) BV32) := (lam (sig BV32 BV32) (mul (add (fst ^0) (snd ^0)) (add (fst ^0) (snd ^0))))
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

### 6.5 Local Cut (`STEP @k : T := ?h`), Clean Cut-Abort `BAN := _`, & Incremental `Code` Refinement (`c_app`)

```text
LEARN L0 : (-> BV32 BV32) := (lam BV32 (add (mul ^0 (bv BV32 N2)) (bv BV32 N1)))
OK
GOAL  ?0 : (sig (Code BV32 BV32) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N3)))
OK
STEP  @0 : (pi BV32 (Eq _ (L0 ^0) (bv BV32 N0))) := ?1
OK    [ [ ] ?1 : (pi BV32 (Eq _ (L0 ^0) (bv BV32 N0))) ; ]
CALL  _ := O_FUZZ ?1
FAIL  E_TEST WIT [ ^0 := (bv BV32 N0) ; ]
BACK  ?1
BAN   @0 : (pi BV32 (Eq _ (L0 ^0) (bv BV32 N0))) := _ WIT [ ^0 := (bv BV32 N0) ; ]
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

*(Note: because `BACK ?1` aborts a root-level cut leaving Zone 3 empty, its `BAN` is appended permanently to Zone 2 using `:= _` so the recycled `?1` ID never aliases with the dead cut. And if `TRY ?0` later failed while `@0` was good, `BACK ?0` would preserve the solved `@0` cut and only undo `TRY ?0`.)*

### 6.6 Pure Kernel `Nat` Induction + Tactic Rollback (`INTRO`, `IND`, `RW`, `UNFOLD`, & Tactic-Form `BAN`)

```text
LEARN L0 : (-> Nat Nat) := (lam Nat (add ^0 N0))
OK
GOAL  ?0 : (pi Nat (Eq _ (L0 ^0) ^0))
OK
INTRO
OK    [ [ $0 : Nat ; ] ?1 : (Eq _ (L0 $0) $0) ; ]
IND   $0
OK    [ [ ] ?2 : (Eq _ (L0 N0) N0) ; [ $1 : Nat ; $2 : (Eq _ (L0 $1) $1) ; ] ?3 : (Eq _ (L0 (succ $1)) (succ $1)) ; ]
TRY   ?2 := refl
OK    [ [ $0 : Nat ; $1 : Nat ; $2 : (Eq _ (L0 $1) $1) ; ] ?3 : (Eq _ (L0 (succ $1)) (succ $1)) ; ]
RW    $2
FAIL  E_UNIF
BACK  ?1
BAN   ?1 := IND $0
UNFOLD L0
OK    [ [ ] ?2 : (Eq _ (add $0 N0) $0) ; ]
IND   $0
OK    [ [ ] ?3 : (Eq _ (add N0 N0) N0) ; [ $1 : Nat ; $2 : (Eq _ (add $1 N0) $1) ; ] ?4 : (Eq _ (add (succ $1) N0) (succ $1)) ; ]
TRY   ?3 := refl
OK    [ [ $0 : Nat ; $1 : Nat ; $2 : (Eq _ (add $1 N0) $1) ; ] ?4 : (Eq _ (add (succ $1) N0) (succ $1)) ; ]
RW    $2
OK    [ [ ] ?5 : (Eq _ (succ $1) (succ $1)) ; ]
TRY   ?5 := refl
OK
QED
OK
```

### 6.7 Cross-Width Bitvector Synthesis (`BV16` Byte-Swap + `BV32` Zero-Extend via `extract`, `concat`, `zext`)

```text
LEARN L0 : (-> BV16 BV32) := (lam BV16 (zext BV32 (concat (extract N7 N0 ^0) (extract N15 N8 ^0))))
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
| **Inference Harness** | **4K–8K context** with 3-zone manager (`<BOS> Z1 <Z2> Z2 <Z3> Z3`) + **LL(2) + lightweight scope/arity mask** (~120 LoC masking out-of-range `$k`/`^k`, invalid fresh vs. active `@k` and command-target vs. fresh-RHS `?h` per command position, non-canonical widths, and wrong `c_op`/`elim` arities) + consecutive non-mutating turn cap (`8`) & max episode turn cap (`64–128`) | Keeps context linear in search depth + lemmas; scope+arity masking eliminates almost all `E_TERM` waste; dual turn caps prevent both pre-mark spam loops and infinite `TRY`↔`BACK` thrashing. |
| **v1.0 Kernel (Rust)** | **~3,500–4,500 LoC:** bidirectional checker + fuel-bounded **type-directed conversion & NbE** (with `let` ζ, `lam`/`sig`/`Top` η, `Prop` proof irrelevance, annotated `Eq` K-reduction, and canonical `->` printing) + `INTRO`/`IND`/`RW`/`UNFOLD` elaborators (~350 LoC) + canonical built-ins + `decide` + pure-`Prop` CaDiCaL/LRAT `O_SAT` (~300 LoC) + Z3/cvc5 `O_SMT` FFI (with quantifier-free `UF` abstraction + `arity <= 64` & 50K-node caps) + non-vacuous `O_FUZZ` + `O_SYNTH` | Realistic v1.0 scope; all 4 structural tactics stay outside the trusted kernel, and `->` compiles directly to internal `Pi`. |
| **Pre-RL Verification Gate** | Differential fuzzer (`EVAL` vs. `O_SMT` on 100K+ edge-case expressions including `w=1`, `zext`/`sext`/`extract`/`concat`, nested `sig` `Nat` quantifiers, `let` at `FType`/non-`FType`, `c_app` under quantifiers, `run (ite ...)`, and `div`/`mod` by 0) + negative soundness/DoS suite (`ex`/`Or` large elim rejected, `Eq` K-reduction neutral on `N0 = N1` under `Bot`, NbE step cap / `> 8,192`-bit repeated-squaring cap / `> 2,048`-token `RES` cap trigger `E_FUEL`, non-canonical widths/`BV > 4096`/`arity > 64`/50K SMT nodes rejected, `Prop`-`Eq` and `pi Prop ...` rejected in `O_SMT`, closed contradictory/uninhabited context causes `O_SMT`/`O_SAT` `sat` → `E_UNSUP`, `CALL Lk := O_SMT` uses empty context, vacuous `O_FUZZ` → `E_FUEL` while exhaustive small finite domains pass, `RW` skips elided `_` and metadata slots, `IND $k` unfolds indirect `$j`-dependent `@`-slots and generalizes dependent opaque `@`-slots, `cap` produces LL(2)-valid `CodeArg` `BAN`s, solved vs. unsolved cut `BACK` emits `def` vs. `_`, child-scope `WIT`s never leak onto ancestor `BAN`s, uncle-jumping `FOCUS` and non-closed `LEARN` rejected) | Mandatory before Stage-2 RL so tracked-axiom `O_SMT`, DoS vectors, and kernel edge cases cannot be exploited for reward hacking. |
| **Stage 1: Synthetic Pretraining** | ~200M–500M tokens of procedural **mutation-boundary 3-zone segments**: split each trace into contiguous teacher-forced segments *only* when `BACK` or mid-branch `LEARN` mutates an earlier zone (`O(#mutations × L)` ≈ 3–5× instead of `O(T × L)` ≈ 40×). **Rollback-aware SFT loss masking:** mask (`weight = 0`) or heavily downweight (`0.05`) CE loss on rolled-back `TRY`/`STEP`/tactic commands while keeping full loss (`1.0`) on diagnostic turns (`O_FUZZ`/`EVAL`), `BACK`, and surviving commands. Recommended phased validation: benchmark Track A (`BV`/`Code` synthesis + `O_FUZZ`/`O_SMT`) and Track B (`Nat`/`List`/`Reach` tactic proofs via `INTRO`/`IND`/`RW`/`UNFOLD` + `O_SAT`/`UF`-`O_SMT`) independently before joint multi-domain training to verify 9.7M capacity isn't starved. | Preserves exact inference-time 3-zone alignment at ~10× lower FLOP cost while avoiding training the model to generate unforced mistakes before `BACK`. |
| **Stage 2: Self-Play RL (GRPO)** | Turn-level GRPO / AZR-style Proposer–Solver self-play verified by the kernel (`QED` + brevity/lemma-reuse bonus). **Domain-aware `O_SMT` reward shaping:** zero `O_SMT` penalty on opaque-`BV` leaf goals (where `O_SMT` is the sole v1.0 prover) and `UF` arithmetic side conditions, while penalizing or gating `O_SMT` on pure-`Nat`/`Prop` inductive splits so the model learns genuine induction instead of punting. **Rollback-aware credit assignment:** rollout buffer stores `(3-zone snapshot, sampled_cmd_tokens, survival_mask)` tuples across every `BACK`/mid-branch `LEARN` mutation; on `QED` trajectories, apply positive advantage to surviving commands, useful diagnostics (`O_FUZZ`/`EVAL`), and recovery `BACK` commands, while **masking (`weight = 0`) or mildly penalizing rolled-back `TRY`/`STEP`/tactic actions** so successful recovery never reinforces the original mistake. | Keeps GRPO log-probs 100% on-policy across Zone-3 truncations while preventing both self-correction credit-assignment bugs and `BV` penalty catch-22s. |
