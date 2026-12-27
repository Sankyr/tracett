# TraceTT v11 — Compact Reasoning Language Spec (v1.0 Kernel & 10M-Parameter Edition)

> **Target regime:** A **~10M-parameter** pure-reasoning transformer (12 layers, `d_model = 256–320`, 256-token 1-byte vocabulary including framing tokens) trained from scratch on synthetic search traces + verifiable RL, paired with a deterministic Rust verification kernel and fast local classical oracles.
>
> **v1.0 Implementation Scope (Two-Phase Build):**
> - **v1.0-alpha (Track A Vertical Slice, ~2.5K–3.5K LoC):** Validates the 10M-parameter + 3-zone `BACK`/`BAN`/`WIT` + GRPO loop fast on combinational `BV8`/`BV16`/`BV32`/`BV64` + `Code` superoptimization using `decide`, `O_FUZZ`, and tracked-axiom `O_SMT` before building full CIC tactics and LRAT reflection.
> - **v1.0-full (Track A + Track B, ~9K–13K LoC):** Full total sound core + fuel-indexed computability: built-in inductive & primitive suite (`Bool`, `Nat`, `Int`, `BV`, `List`, `Code`, `Or`, `Eq`) with canonical 1-form constructors (`true`/`false`, `succ`, `ipos`/`ineg`, `nil`/`cons`, `inl`/`inr`, `refl`), non-binding arrow `->`, cross-width bitvector ops (`zext`, `sext`, `extract`, `concat`), overloaded `List` `concat` (`append`), and 4 kernel-checked structural tactics (`INTRO`, `IND` including `Eq` discrimination/injectivity, `RW`, `UNFOLD` on goal or hypothesis `$j`) that elaborate to core `lam`/`elim`/`subst`/`cong`/`absurd`/conversion. `DATA`/generic `ctor`, `Vec`/`vget`, and general-recursion `Partial`/`fix` are deferred to v2 (keeping v1.0 100% total; length-indexed lists remain expressible via `(sig (List A) (Eq _ (len ^0) n))`, and Turing-complete algorithms via fuel-indexed `Nat` `elim`).
> - **Phased Oracle Roadmap (Frozen 1-Byte Vocabulary):** All 8 oracle tokens are frozen in v1.0 so checkpoints stay forward-compatible. v1.0-full ships with kernel-checked `decide` and pure-`Prop` `O_SAT` (trusted kernel proof-by-reflection: Tseitin encoder + LRAT-checked CaDiCaL, metatheoretically justified by explicit `Prop` `dne`), tracked-axiom `O_SMT` (Z3/cvc5 over `FType` + first-order `Prop` connectives + minimal-subterm quantifier-free `UF` abstraction, gated by ground AND bounded-domain quantified differential fuzzing), and untrusted `O_FUZZ` (with flattened `sig` defining-equality elimination) / `O_SYNTH` (DAG-preserving observational-equivalence synthesis with explicit constant pools); `O_RING`, `O_LIA`, `O_AUTO`, and `O_SIMP` return `E_UNSUP` in strict v1.0 or run in tracked-axiom fallback mode until v1.1+ proof-producing certifiers land.
>
> **Key fixes from v10:**
> 1. **Fixed `IND $k` hypothesis generalization & added `Eq` discrimination/injectivity:** `IND $k` now generalizes **all** `$j ∈ S_vars \ {$k}` and `@m ∈ S_opaque` (not only those syntactically referenced in `Goal`), fixing broken conditional induction/case-splits on `Prop` premises and `sig`/`And` destruction. Extended `IND $k` (with zero new tokens and zero TCB) to handle `$k : (Eq A lhs rhs)` for disjoint constructors, unequal ground `EqType` literals (via pure `subst`+`refl`+`ite`+`absurd`), and matching-constructor injectivity (`succ`, `ipos`/`ineg`, `cons`, `pair`).
> 2. **Eliminated ghost-context `WIT` blindness in `O_SMT`/`O_SAT`:** Unreferenced provably-inhabited context variables (`FType`, `Top`, `List A`) no longer poison `has_unencoded_ctx`; and when Z3 (`O_SMT`) or CaDiCaL (`O_SAT`) returns `sat` under `has_unencoded_ctx || used_uf_abstraction` (or opaque Tseitin atoms), it now returns **`FAIL E_TEST [WIT WitList]`** (untrusted counterexample) whenever `WitList` is non-empty instead of silently discarding the model as `E_UNSUP`.
> 3. **Overloaded `concat` on `List A` (`append`, 0 new tokens):** Extends `concat` to `List A -> List A -> List A` with structural ι-reduction (`concat (nil A) ys ≡ ys`, `concat (cons h t) ys ≡ cons h (concat t ys)`), keeping the vocabulary frozen at `252/256` tokens (4 spare slots preserved).
> 4. **Fixed `ex` `elim` signature, Example 6.5 typo, `EVAL` fuel grammar, & oracle precision:** Fixed `ex A P` `elim` from `(P ^0)` to `P` (since `ex` binds `^0` in body `P`), fixed Example 6.5's `?0` branch-jump header (`@0` → `^0`), tightened `EVAL Term [ PosLit ]` (rejecting `N0` fuel), mandated minimal-subterm `UF` abstraction and CPS/scoped `(let ...)` `c_app` hoisting under quantifiers in `O_SMT`, flattened `sig` leaves before `O_FUZZ` equality elimination, mandated `c_let` sharing in `O_SYNTH` output, preserved stdlib macros during `RW` βι-normalization, clarified Zone-3 stack-mark liveness on `BACK`, and generalized Case (b) `WIT` attachment to curried multi-arg functions.
> 5. **Fixed SFT prefix over-weighting & GRPO sign-aware rollback masking + phased v1.0-alpha blueprint:** Added mandatory prefix-deduplicated loss masking across Stage-1 mutation-boundary segments, replaced symmetric GRPO rollback masking with sign-aware credit assignment (so failing episodes still penalize rolled-back bad guesses without penalizing valid `BACK`s), and updated Rust LoC estimates with a phased v1.0-alpha Track-A vertical slice.

---

## 1. Two-Layer Paradigm

1. **Object Layer — Sound Dependently Typed Functional Core (Flat SSA Form):**
   - A minimal total Calculus of Inductive Constructions (`Prop : (Type N0) : (Type N1) : ... : (Type N15)`) with **impredicative `Prop`**, definitional proof irrelevance in `Prop`, **singleton elimination** from `Prop` into `Type` with **K-reduction** on `Eq`, and classical **double-negation elimination (`dne`)** strictly inside `Prop`.
   - Every object-layer function is total (`elim` structural recursion); Turing-complete computation is expressed via fuel-indexed `Nat` recursion (`f : (-> Nat (-> A B))`, executable for any concrete fuel in `EVAL` and provable via `ex Nat ...`).
   - Synthesizable/cost-bounded combinational circuits are represented as first-class quoted DAG ASTs (`Code A B`) with pure curried kernel-defined `run` (semantics), `cost` (operation count), and modular composition (`c_app`). *(Note: `Code` is deliberately loop-free for bitvector/expression superoptimization; general recursive algorithms live in the object layer via `elim`.)*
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
| **Fast 1-Token Addresses** | 72 | `@0..@15` (SSA slots), `$0..$15` (context levels), `^0..^7` (term-local indices), `?0..?15` (holes), `L0..L15` (closed lemmas) |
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
                | 'IND'    CtxVar                              (* induct/destruct $k on ?cur -> elim/sig/absurd/Eq *)
                | 'RW'     Term [ PosLit ]                     (* rewrite all (or k-th visible, 1-indexed) lhs->rhs in ?cur *)
                | 'UNFOLD' (Slot | Lemma) [ CtxVar ]           (* delta+beta-iota unfold transparent @k/Lk in ?cur or $j *)
                | 'STEP'   Slot ':' Term ':=' Term             (* local let-binding OR local cut ':= ?h' *)
                | 'TRY'    Hole ':=' Term                      (* refine hole; push rollback frame *)
                | 'EVAL'   Term [ PosLit ]                     (* normalize pure term in active hole ctx + fuel >= 1 *)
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
                | 'BAN'  BanBody [ 'FAIL' ErrCode ] [ 'WIT' WitList ]
                                                               (* compact failed TRY/tactic/STEP/cut + diagnosis/witness *)

BanBody       ::= Hole ':=' BanRhs                             (* rolled-back TRY / tactic / CALL ?h on ?h *)
                | Slot ':' Term ':=' Term                      (* rolled-back scratch STEP / local cut / CALL @k *)

BanRhs        ::= Term                                         (* size-capped compact(t) or '_' for opaque oracle *)
                | 'INTRO'
                | 'IND'    CtxVar
                | 'RW'     Term [ PosLit ]
                | 'UNFOLD' (Slot | Lemma) [ CtxVar ]

WitList       ::= '[' WitItem+ ']'
WitItem       ::= (CtxVar | LocVar) ':=' Term ';'              (* labeled counterexample assignment *)

GoalItem      ::= '[' (CtxVar ':' Term ';')* ']' Hole ':' Term ';'
ErrCode       ::= 'E_TYPE' | 'E_UNIF' | 'E_TERM' | 'E_TEST' | 'E_CONF' | 'E_FUEL' | 'E_UNSUP'

(* --- Core terms (prefix, strictly LL(2)) --- *)
Term          ::= Atom
                | '(' 'Type'    SmallNatLit ')'                (* universe Type_0..Type_15 *)
                | '(' 'BV'      PosLit ')'                     (* non-standard width w in [1..4096] \ {8,16,32,64} *)
                | '(' 'bv'      BVWidth NatLit ')'             (* bitvector literal, 0 <= val < 2^w *)
                | '(' 'zext'    BVWidth Term ')'               (* zero-extend BV w_in -> BV w (w >= w_in) *)
                | '(' 'sext'    BVWidth Term ')'               (* sign-extend BV w_in -> BV w (w >= w_in) *)
                | '(' 'extract' NatLit NatLit Term ')'         (* slice bits [hi:lo] (0 <= lo <= hi < w_in) *)
                | '(' 'int'     SignedLit ')'                  (* explicit Int literal *)
                | '(' 'nil'     Term ')'                       (* empty list (nil A) or checking-mode (nil _) *)
                | '(' 'lam'     Term Term ')'                  (* binds innermost ^0 : A; shifts outer ^k -> ^(k+1) *)
                | '(' 'pi'      Term Term ')'                  (* dependent Π (^0 : A). B — binds ^0 *)
                | '(' '->'      Term Term ')'                  (* non-dependent A -> B — does NOT bind or shift ^k *)
                | '(' 'let'     Term Term Term ')'             (* (let T def body): binds ^0 : T := def in body *)
                | '(' 'sig'     Term Term ')'                  (* Σ (^0 : A). B in Type — binds ^0 in B *)
                | '(' 'ex'      Term Term ')'                  (* ∃ (^0 : A). P in Prop — binds ^0 in P *)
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
SmallNatLit   ::= 'N0'..'N15'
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

*(Canonical literal, escape, & DoS-cap rules enforced by parser/elaborator: `0..15` MUST use `N0..N15`; `(Type u)` requires `u ∈ N0..N15` (`Type_15` has no `Type_16` super-sort, rejecting `(Type N15)` in type-of-type position with `E_UNSUP`); negative integers use `<-1>`..`<-F>`, `<-10>`..; no leading zeros anywhere; bitwidths 8, 16, 32, 64 MUST use `BV8`/`BV16`/`BV32`/`BV64` rather than `(BV N8)`/`(BV <10>)`/`(BV <20>)`/`(BV <40>)` both as types and inside `bv`/`zext`/`sext`; `@+`, `$+`, `?+`, `L+` require `>= <10>` and `^+` requires `>= <8>`. To prevent RL OOM/DoS attacks, v1.0 caps `BV` width at `1 <= w <= 4096`, hex literals at `<= 1024` hex digits, flattened `FType` scalar leaf arity inside `Code`/`O_SMT`/`O_FUZZ`/`O_SYNTH` at `arity(T) <= 64`, runtime `Nat`/`Int` (`BigUint`/`BigInt`) magnitudes during reduction at `<= 8,192` bits, printed `EVAL` `RES` output at `<= 2,048` tokens, and `O_SMT` encoded AST nodes at `<= 50,000`, returning `FAIL E_UNSUP` for structural caps or `FAIL E_FUEL` for reduction/bit-width/output/AST/time budgets.)*

**Exact `ErrCode` Contract:**
- `E_TYPE`: Type mismatch, ill-typed term, dangling `^k`/`$j`, bare unapplied overloaded/universe-polymorphic `StdSym`, forbidden `Prop`→`Type` elimination, illegal `_` wildcard position or uninferable `_`, invalid `bv`/`zext`/`sext`/`extract` width/bounds, non-`Prop` target passed to `O_SAT`/`O_SMT`/`O_FUZZ` (including `O_FUZZ ?h` on a non-`Prop` hole), or `RW` producing an ill-typed dependent motive.
- `E_UNIF`: Conversion/definitional equality failure (`refl` LHS ≢ RHS, `TRY` term type fails to match hole goal, nonlinear/dependent hole violation, `INTRO` on non-`pi`/`->` goal, `IND` on vacuous `Eq` with `lhs ≡ rhs`, `RW` finding 0 visible occurrences or `< k` visible occurrences for `RW eq k`, or `UNFOLD` target not occurring in goal/`$j`).
- `E_TERM`: Meta/trace protocol error (parse error, non-canonical literal/width, duplicate `GOAL`, illegal `?h` placement, bare-hole identity `TRY ?h := ?k`, `FOCUS` violation, unknown/closed hole, invalid `BACK`, rebinding live `@k`, non-closed `LEARN`/`CALL Lk`, `QED` with open holes).
- `E_TEST`: Untrusted counterexample from `O_FUZZ`, OR a `sat` model from `O_SMT`/`O_SAT` under `has_unencoded_ctx || used_uf_abstraction` / opaque Tseitin atoms (accompanied by non-empty `WIT`).
- `E_CONF`: Formal refutation/counterexample (`O_SMT` `sat` with zero unencoded context/UF abstractions, `O_SAT` satisfiable negation with zero unencoded context/opaque atoms, or `decide` evaluating to `false`).
- `E_FUEL`: Step/memory/time budget exhausted (NbE typechecking/conversion step cap or `> 8,192`-bit `Nat`/`Int` magnitude cap in commands/tactics/`EVAL`/`decide`, `> 2,048`-token `RES` cap, `O_SAT`/`O_SMT` preprocessing or SMT AST-node/solver budget, `O_SIMP`, `O_AUTO`, `O_SYNTH`), Z3 `unknown`, or `O_FUZZ` failing to find enough precondition-satisfying samples (`< M_min` or `0` in exhaustive mode).
- `E_UNSUP`: Term outside the supported decidable/oracle/tactic fragment (non-ground/unsupported `Prop` passed to `decide`, `IND` on non-inductive/`Eq`-unsupported `$k`, `UNFOLD` on opaque proof-oracle `@k`/`Lk`, unsupported `Prop` or undecidable context hypotheses in `O_FUZZ`, non-encodable terms or empty-`WIT` guarded `sat` in `O_SMT`/`O_SAT`, `(Type N15)` sort overflow, `BV > 4096` or `BV` `concat` width `> 4096`, flattened `FType` `arity(T) > 64`, or v1.1+ oracle disabled in strict v1.0 mode).

---

## 4. Core Semantics & Soundness Invariants

### 4.1 Universe Rules, Impredicative `Prop`, Singleton Elimination + K-Reduction, & Classical `dne`
- **Sort hierarchy:** `Prop : (Type N0)`, `(Type i) : (Type (i+1))` for `0 <= i <= 14` (taking the type of `(Type N15)` returns `FAIL E_UNSUP`; no implicit cumulativity in v1; built-in combinators `Eq`, `cong`, `sym`, `trans`, `List`, `StepRel`, `Reach`, `Inv`, `Eqv` are **universe-polymorphic** in the kernel and instantiate their sort level automatically from type arguments. User `LEARN` lemmas do not have universe variables in v1.0; because `Prop` is impredicative, `Prop`-returning lemmas over `(Type N0)` still live in `Prop`, while generic `Type`-returning helpers are instantiated at concrete universe levels).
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
  - **Metatheory note (Lean 4 trade-off):** Impredicative `Prop` + definitional proof irrelevance + `Eq` K-reduction into `Type` is logically consistent (standard set-theoretic model), but admits adversarial closed terms that fail strong normalization (Abel & Coquand, 2020). As in Lean 4's kernel, TraceTT bounds conversion and NbE strictly with a deterministic step budget (`50,000` reductions → `FAIL E_FUEL`), keeping the kernel panic-free and total at runtime.
  - **Explicit classical `dne`:** `(dne pf)` operates in checking mode against any `P : Prop` and checks `pf ⇐ (Not (Not P))` (i.e., `(-> (-> P Bot) Bot)`). Because `Or` and `ex` cannot eliminate into `Type`, `dne` (and `O_SAT` reflection grounded in `dne`) is 100% consistent with impredicative `Prop`, definitional proof irrelevance, and K-reduction.

### 4.2 Context Levels (`$`) + Term-Local De Bruijn Indices (`^`) + Non-Binding `->`
TraceTT strictly separates **goal-context levels (`$`)** from **term-local De Bruijn indices (`^`)**, and prevents non-dependent arrows from shifting `^k`:
- **Context hypotheses (`$0..$(d-1)`):** Free variables from the focused hole's ancestor context chain. They are **De Bruijn levels**—strictly monotonic and **never compacted or shifted** down a branch or when entering `lam`/`pi`/`let`/`sig`/`ex`.
- **Term-local binders (`^0, ^1, ...`):** Standard **De Bruijn indices** where `^0` refers to the **innermost** enclosing `lam`/`pi`/`let`/`sig`/`ex`, `^1` to the next enclosing, and so on. Every top-level `Term` in a command or `GoalItem` starts at `local_depth = 0`.
  - Entering `lam`, `pi`, `let`, `sig`, or `ex` binds `^0` in its body (incrementing `local_depth` by 1 and shifting outer bound references from `^k` to `^(k+1)`).
  - Entering **`(-> A B)` does NOT bind or shift `^k`**—non-dependent implications and function arrows never burn or shift `^k` slots.
  - Referencing `^k` with `k >= local_depth` returns `FAIL E_TYPE`.
  - **Why indices for `^` + levels for `$`:** (1) Closed local idioms like `(lam Nat (add ^0 N1))` are **token-for-token identical at every nesting depth**, (2) `INTRO` peeling an outer `pi` into `$d` **never renumbers any remaining inner `^k`**, and (3) surface `^k` maps 1-to-1 to the Rust kernel's internal De Bruijn indices with zero translation overhead.
- **Canonical `->` vs. `pi` printing:** Internally, `(-> A B)` elaborates to `Pi(A, shift_up(B, 1))` while `(pi A B)` elaborates to `Pi(A, B)`. When printing any internal `Pi(A, B)`:
  - If index `0` is **not free** in `B`, print `(-> A unshift(B, 1))` (without shifting inner indices).
  - If index `0` **is free** in `B`, print `(pi A B)`.
  *(Inside `lam`, `let`, `sig`, `ex`, the binder always counts as a binding scope on both parse and print—including non-dependent `(sig A B)` where `^0` simply does not appear in `B`—so `FType` products like `(sig BV32 BV32)` remain unambiguous.)*
- **Delta subgoal headers, β-normalized goal printing, & non-silent branch-jump headers:**
  - Whenever a command spawns subgoals, the kernel **β-normalizes** spawned subgoal types (reducing β-redexes from higher-order eliminations like `Reach` while preserving `@`-slots, `L*` names, and un-unfolded macros `StepRel`/`Reach`/`Inv`/`Eqv`/`Not`/`Iff`) before printing.
  - When `TRY`, `INTRO`, `IND`, `RW`, or `UNFOLD` refines `?p` (at context depth `d`) and spawns child hole(s) `?h` under `m` new binders, the `OK [ ... ]` reply prints **only the newly added delta** `[ $d : T_d ; ... ; $(d+m-1) : T_(d+m-1) ; ] ?h : Goal ;` (or `[ ] ?h : Goal ;` when `m = 0`), because `$0..$(d-1)` are already visible in `?p`'s ancestor frames and never shift.
  - **Non-silent branch-jump header:** Whenever closing a hole leaves open holes remaining and **shifts focus to a different open branch `?next`** (an open sibling, uncle, or parent resuming after a closed local cut), the kernel replies `OK [ [ $0 : T_0 ; ... ; $(d'-1) : T_(d'-1) ; ] ?next : Goal_next ; ]` (restating `?next`'s full active `$` context and goal). Closing the *final* open hole of the trace replies plain `OK`.

### 4.3 Unambiguous Bidirectional Typing, `(let T def body)`, Wildcard `_`, & Tactics
- **Zero literal/overloading ambiguity:**
  - Every base literal synthesizes a unique type: `NatLit : Nat`, `(int SignedLit) : Int`, `(bv w v) : w` (`BV8`/`BV16`/`BV32`/`BV64` or `(BV w)`), `(nil A) : (List A)`, `true`/`false : Bool`, `unit : Top`.
- **Transparent local `(let T def body)`:**
  - Checks `T` is a valid type (`T : s`) and checks `def ⇐ T` (propagating checking mode into `def`, so `CodeExpr`, `pair`, `inl`, `inr`, `refl`, `decide`, `dne`, `(nil _)`, `(absurd _ pf)` are all valid `def`s).
  - Binds `^0 : T := def` transparently in `body` (ζ-reducible to `def` during conversion, supporting dependent types).
  - **Checking mode against `U`:** checks `body ⇐ shift_up(U, 1)` (with `^0 := def` in local context).
  - **Synthesis mode:** synthesizes `body ⇒ U` and returns `subst_0(U, def)` so `^0` never escapes scope.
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
    1. **Applied `(op a1 ... ak)`:** The carrier-bearing operand synthesizes first—`a1` (with fallback to `a2` if `a1` is checking-only) for binary same-carrier ops (`add..mod`, `ltb..eqb`, `band..bxor`, `Lt..sLe`), `cons` (where fallback synthesizes `a2 ⇒ (List A)` and checks `a1 ⇐ A`), and **`concat`** (if `a1` synthesizes `(BV w1)`, synthesizes `a2 ⇒ (BV w2)` with `w1 + w2 <= 4096` and returns `BV (w1 + w2)`; if `a1` synthesizes `(List A)`—or `a1` is checking-only `(nil _)` and `a2` synthesizes `(List A)`—checks the other operand against `(List A)` and returns `(List A)`); `a1` for `bnot`/`shl`/`lshr`/`ashr`/`get`/`set`/`slice`; both `a1, a2` for `zip` (in checking mode against `(List (sig A B))`, `zip` propagates `(List A)` and `(List B)` into `a1, a2`); `coll` (and `init` for `fold`) for `map`/`fold`; `eq` for `sym`/`trans`/`cong`. In checking mode against expected carrier `T`, `add..mod` and `band..ashr` propagate `T` into all operands, and `concat` propagates `(List A)` into `a1, a2` when `T = (List A)`. For `Code`: 1-arg `(run c)` and `(cost c)` synthesize `c ⇒ (Code A B)` (returning `(-> A B)` and `Nat` respectively); 2-arg `(run c x)` synthesizes `c` when `c` synthesizes, or synthesizes `x ⇒ A` then `Γ; [A] ⊢ c ⇒ B` when `c` is a `CodeExpr`. Partial application of a binary/ternary op (e.g., `(add N1)` or `List` `(concat xs)`) synthesizes `(-> T T)` once `a1` synthesizes its carrier (`Nat` or `(List A)`); partial `BV` `(concat a1)` requires checking mode against `(-> (BV w2) (BV (w1 + w2)))` (returning `FAIL E_TYPE` in pure synthesis mode because `w2` is undetermined).
    2. **Bare `StdSym` in checking mode** (e.g., `(fold add N0 xs)`, `(fold concat (nil Nat) xss)`, or `(map len xss)`): resolves directly from the expected function type. A bare overloaded `StdSym` in pure synthesis mode returns `FAIL E_TYPE`.
- **Explicitly checking-mode forms:** `pair`, `inl`, `inr`, `refl`, `decide`, `dne`, `(nil _)`, `(absurd _ pf)`, and `CodeExpr` operate in checking mode. `(ite c t e)` checks `c : Bool`, propagates any expected type into both branches (or synthesizes `t` and checks `e` in inference mode). For `(elim motive scrutinee cases...)`, `scrutinee` synthesizes first to select the inductive type, `motive` synthesizes its target sort, and each case is checked against the instantiated `motive`.
- **Explicitly allowed `?h` hole positions:** A `Hole` `?h` is legal **ONLY** in: (1) command targets (`GOAL ?0`, `FOCUS ?h`, `BACK ?h`, `CALL ?h := ProofOracle`), (2) bare argument to `CALL _ := O_FUZZ ?h`, (3) the RHS of `TRY ?h := t`, or (4) the bare RHS of a local cut `STEP @k : T := ?h`. Any `?h` anywhere else (`EVAL`, `LEARN`, `CALL @k/Lk`, `RW`, `UNFOLD`, `GOAL` type, non-bare `STEP`) returns `FAIL E_TERM`.
- **`STEP Slot ':' Term ':=' Term` (transparent local binding & local cut):**
  - Rebinding an already-live `Slot` in scope returns `FAIL E_TERM`.
  - **Direct binding:** If RHS is hole-free, checks RHS against `T`, binds `Slot` as a transparent (δ-reducible) local let-binding in the active hole `?p`'s scope, records `mark_slot(@k)` (and pushes onto `mark_step(?p)`), and replies `OK`.
  - **Local cut (`STEP @k : T := ?h`):** If RHS is a single fresh monotonic hole `?h`, registers a pending cut in the active hole `?p`, records `mark_slot(@k)` and `mark_cut(?h)` at this `STEP` turn's Zone-3 stack index (and pushes onto `mark_step(?p)`, leaving `mark_step(?h)`/`mark_try(?h)` unset until work occurs inside `?h`), spawns and focuses `?h : T` (inheriting `?p`'s `$` context and live `@`-slots), and replies `OK [ [ ] ?h : T ; ]`. While `?h`'s subtree is unsolved, `@k` is locked (unusable and cannot be rebound inside `?h`'s subtree) and `FOCUS` cannot leave `?h`'s subtree (`BACK @k` or `BACK ?h` aborts the cut cleanly). Once `?h`'s subtree closes, `@k` binds transparently to `?h`'s solved term in `?p` (and its future descendants) and focus returns to `?p` (emitting `?p`'s active focus header).
- **4 Structural Tactics (`INTRO`, `IND $k`, `RW eq [k]`, `UNFOLD (@k | Lk) [$j]`) — zero trusted kernel surface:**
  All four target `?cur` (failing transactionally on error), set `mark_try(?cur)` on success, and elaborate to verified core terms:
  - **`INTRO`:** Requires `?cur`'s WHNF goal to be `Pi(A, B)` (printed as `(pi A B)` or `(-> A B)`; else `FAIL E_UNIF`). Elaborates to `TRY ?cur := (lam A ?next)` and replies `OK [ [ $d : A ; ] ?next : subst_0(B, $d) ; ]` (preserving all inner `^k` indices unchanged).
  - **`IND $k`:** Requires `$k` to be in `?cur`'s active context with WHNF type `Bot`, `Bool`, `Nat`, `Int`, `(List A)`, `(Or P Q)`, `(ex A P)`, `(And P Q)`, `(sig A B)`, or `(Eq A lhs rhs)` (else `FAIL E_UNSUP`; for `Or`/`ex`, requires `?cur`'s goal sort to be `Prop`, else `FAIL E_TYPE`):
    - **`Bot` shortcut:** If `$k : Bot`, elaborates directly to `(absurd Goal $k)`, closing `?cur` with `0` subgoals (replying `OK` or the next branch-jump header).
    - **`Eq` discrimination & injectivity (zero TCB):** If `$k : (Eq A lhs rhs)` (WHNF-normalizing `lhs -> lhs'` and `rhs -> rhs'` within NbE fuel):
      1. If `lhs' ≡ rhs'` definitionally → returns `FAIL E_UNIF` (vacuous `refl` hypothesis).
      2. **Ground `EqType` discrimination:** If `A ∈ EqType` and both `lhs', rhs'` are closed ground values with `eval(eqb lhs' rhs') == false` → elaborates directly to `(absurd Goal (subst (lam Bool (ite ^0 Bot Top)) (subst (lam A (Eq Bool (eqb lhs' ^0) true)) $k refl) unit))`, closing `?cur` with `0` subgoals!
      3. **Disjoint-constructor discrimination (`noConfusion`):** If `(lhs', rhs')` are opposite canonical constructors of `Bool` (`true`/`false`), `Nat` (`N0`/`succ`, matching any `PosLit k >= 1` as `succ (k - 1)`), `Int` (`ipos`/`ineg`, matching `(int n)`/`(int <-k>)` as `ipos n`/`ineg (k - 1)`), or `List A` (`nil`/`cons`) → elaborates directly via `(absurd Goal (subst (lam T <Prop-tag-elim>) $k unit))` (with `sym $k` if reversed), closing `?cur` with `0` subgoals!
      4. **Matching-constructor injectivity (`injection`):**
         - `Nat` `(succ x, succ y)` (matching `PosLit k >= 1` as `succ (k - 1)`): elaborates `((lam (Eq Nat x y) ?next) (cong (lam Nat (sub ^0 N1)) $k))`, spawning `[ $d : (Eq Nat x y) ; ] ?next : Goal ;`.
         - `Int` `(ipos x, ipos y)` or `(ineg x, ineg y)` (matching `(int n)`/`(int <-k>)` canonically): elaborates via `cong` with `Int`-`elim` projector (`(lam Int (elim (lam Int Nat) ^0 (lam Nat ^0) (lam Nat N0)))` or flipped), spawning `[ $d : (Eq Nat x y) ; ] ?next : Goal ;`.
         - `List A` `(cons x xs, cons y ys)`: elaborates via `cong (lam (List A) (get ^0 N0 x)) $k` and `cong (lam (List A) (elim (lam (List A) (List A)) ^0 (nil A) (lam A (lam (List A) (lam (List A) ^1))))) $k`, spawning `[ $d : (Eq A x y) ; $(d+1) : (Eq (List A) xs ys) ; ] ?next : Goal ;`.
         - `sig A B` `(pair a1 b1, pair a2 b2)`: when `sig A B` is non-dependent, elaborates via `(cong (lam (sig A B) (fst ^0)) $k)` and `(cong (lam (sig A B) (snd ^0)) $k)`, spawning `$d : (Eq A a1 a2)` and `$(d+1) : (Eq B b1 b2)`; when `sig A B` is dependent, requires `a1 ≢ a2` (else `FAIL E_UNSUP`, preventing vacuous `refl` hypotheses) and elaborates via `(cong (lam (sig A B) (fst ^0)) $k)`, spawning `$d : (Eq A a1 a2)`.
      5. Any other `Eq` shape (e.g., variable-vs-term `$0 = t`) → returns `FAIL E_UNSUP` (use `RW $k` or `O_SMT`).
    - **Full fixed-point dependency closure & unconditional dependent generalization (inductives/`sig`/`And`):** Computes minimal sets `S_vars` (starting with `{$k}`), `S_trans` (transparent live `@`-slots), and `S_opaque` (opaque proof-oracle live `@`-slots) to fixed point—descending into all `Term` subtrees including `(c_app f e)`'s `Term` child `f` and recursively inside `c_let`/`c_op`:
      - Any transparent `@m` whose **definition or type** mentions a member of `S_vars ∪ S_trans ∪ S_opaque` joins `S_trans`.
      - Any opaque `@m` whose **type** mentions a member of `S_vars ∪ S_trans ∪ S_opaque` joins `S_opaque`.
      - Any later context variable `$j > k` whose type mentions a member of `S_vars ∪ S_trans ∪ S_opaque` joins `S_vars`.
    - Unfolds all `@m ∈ S_trans` inside `?cur`'s `Goal` and inside the types of all `$j ∈ S_vars \ {$k}` and `@m ∈ S_opaque` (keeping unrelated `@`-slots compact).
    - Collects **ALL** dependent hypotheses `H_1, ..., H_r` consisting of **every** `$j ∈ S_vars \ {$k}` AND **every** opaque `@m ∈ S_opaque` in topological order (never dropping `Prop` premises merely because they are absent syntactically from `Goal`!), builds the generalized motive `M := (lam T (pi T_1 ... (pi T_r Goal) ...))` (with `$k` and `H_1..H_r` abstracted cleanly to De Bruijn indices, without shifting existing `$0..$(d-1)`), and applies the core eliminator to `$k` and `H_1..H_r` (for `Bool`/`Nat`/`Int`/`List`/`Or`/`ex`), OR elaborates `((lam A (lam B (lam T_1' ... (lam T_r' ?case) ...))) (fst $k) (snd $k) H_1 ... H_r)` (for `sig`/`And`, shifting non-dependent `And`'s second component up by 1 and capture-avoidingly substituting `(pair ^1 ^0)`—shifted to `(pair ^(1+i) ^i)` under each enclosing `lam T_1' ... lam T_i'`—for `$k` inside `T_1'..T_r'` and `Goal`, justified by `sig` η-equality and `Prop` proof irrelevance).
    - Spawns one fresh linear hole per constructor/case (with fresh `$d, $(d+1), ...` for constructor arguments, inductive hypotheses, and specialized dependent hypotheses `H_1..H_r`) and replies `OK [ ... ]` with only the newly added `$` deltas.
  - **`RW eq [ PosLit ]`:** Synthesizes `eq ⇒ (Eq A lhs rhs)` in `?cur`'s context (else `FAIL E_TYPE`; use `RW (sym eq)` to rewrite right-to-left). First performs **βι-normalization** (reducing β/ι redexes within NbE fuel while preserving opaque `@`/`L*` names and transparent stdlib macros `StepRel`/`Reach`/`Inv`/`Eqv`/`Not`/`Iff`) on both `?cur`'s goal `G -> G'` and `lhs -> lhs'`. Finds all non-overlapping left-to-right top-down **visible** object-layer `Term` occurrences of `lhs'` in `G'` (syntactically matching internal De Bruijn ASTs after canonical literal normalization, **skipping printer-elided `_` type-argument slots of `Eq`/`Eqv`/`Reach`/`Inv`, never descending into `CodeExpr` except `c_app`'s `Term` child, and never visiting non-`Term` `NatLit`/`PosLit`/`BVWidth` metadata slots such as `Type`/`BV`/`bv`/`zext`/`sext`/`extract`**). If `PosLit k` is omitted, rewrites all visible occurrences (requiring `>= 1`); if `PosLit k` is given, rewrites strictly the `k`-th visible occurrence (1-indexed, requiring `>= k`; else `FAIL E_UNIF`). Constructs motive `P := (lam A G'[^b / selected_lhs' at local binder depth b])` (replacing each selected occurrence at binder depth `b` under `lam`/`pi`/`let`/`sig`/`ex` with `^b`, leaving all existing bound indices `< b` unchanged), checks `(subst P (sym eq) ?next) ⇐ G` (failing `E_TYPE` if `P` is ill-typed; sound because `G' ≡ G`), and replies `OK [ [ ] ?next : G'[rhs / selected_lhs'] ; ]`.
  - **`UNFOLD (@k | Lk) [ CtxVar ]`:** Requires `@k` (live in `?cur`'s scope) or `Lk` (defined in Zone 1/2) to be a **transparent** definition (opaque `ProofOracle`-bound `@k`/`Lk` returns `FAIL E_UNSUP`).
    - **Goal form (`UNFOLD target`):** Requires `target` to syntactically occur at least once in `?cur`'s goal `G` (else `FAIL E_UNIF`). Replaces all occurrences of `target` in `G` with its body, performs βι-normalization within NbE fuel to obtain `G'` (`G' ≡ G` by δβι), elaborates to identity refinement `?cur := ?next` with goal `G'`, and replies `OK [ [ ] ?next : G' ; ]`.
    - **Hypothesis form (`UNFOLD target $j`):** Requires `$j` to be in `?cur`'s active context (`j < d`; else `FAIL E_TYPE`) and `target` to syntactically occur at least once in `$j`'s type `T_j` (else `FAIL E_UNIF`). Replaces all occurrences of `target` in `T_j` with its body and βι-normalizes within NbE fuel to obtain `T_j'` (`T_j' ≡ T_j` by δβι). Elaborates to `((lam T_j' ?next) $j)` (100% kernel-checked by δβι without mutating or shifting `$0..$(d-1)`), binding fresh `$d : T_j'` in `?next`, and replies `OK [ [ $d : T_j' ; ] ?next : G ; ]`.
- **`refl` & `decide`:**
  - `refl` checks against `(Eq A lhs rhs)` and succeeds iff `lhs ≡ rhs` definitionally (within NbE fuel).
  - **`decide` & `EqType`:** Define `EqType` inductively as `Bool`, `Nat`, `Int`, `(BV w)` (including `BVStdWidth`), `(List A)` for `A ∈ EqType`, and non-dependent `(sig A B)` for `A, B ∈ EqType` (excluding `Prop`, `Type`, `pi`/`->`, and `Code`). Both `eqb` and `decide` are restricted to `EqType`: `decide` checks against `P : Prop`, first βδιζ-normalizing `P` within NbE fuel (`FAIL E_FUEL` if exhausted; independent of context hypotheses `$j`, returning `FAIL E_UNSUP` if any free `$j` remains after unfolding `@`-slots), and succeeds iff the normalized `P` is a quantifier-free combination (`And`, `Or`, `Not`, `Iff`, `Top`, `Bot`, and `(-> P1 P2)` over `Prop`) of ground comparisons (`Eq`, `Lt`, `Le`, `sLt`, `sLe`) over `EqType` (with concrete `run`/`cost` applications reducing to `FType`/`Nat`) that evaluates to `true`. Ground evaluation to `false` returns `FAIL E_CONF`; non-ground or unsupported `Prop` returns `FAIL E_UNSUP`.

### 4.4 Trace Lifecycle, Tree-Scoped `@`-Slots, Strict DFS `FOCUS`, Granular `BACK`, & Diagnostic `BAN`
- **Single root `GOAL` & pre-`GOAL` phase:** Before `GOAL ?0 : T`, only closed `LEARN` and `CALL Lk` definitions are allowed (living permanently in Zone 1; any other command before `GOAL ?0` returns `FAIL E_TERM`). Issuing a second `GOAL` or rebinding an already-defined `Lk` returns `FAIL E_TERM`.
- **Tree-scoped `@`-slots:** A `STEP @k` or `CALL @k` runs in the focused hole `?h`'s context and stays visible to `?h` and all descendant subgoals spawned by refining `?h` until `?h`'s entire subtree closes or rolls back. Kernel `OK [ ... ]` goal headers print `@k` instead of unfolding large terms.
- **Strict closedness of `LEARN` & `CALL Lk`:** Both `LEARN Lk : T := pf` and `CALL Lk := Oracle P` MUST contain **zero `$i`, zero `@i`, and zero `?h`** (checked in empty context `∅`; only `^k` local binders allowed; else `FAIL E_TERM`). They append permanently to Zone 2 (or Zone 1 if before `GOAL ?0`), never roll back on `BACK`, do **not** mark `?cur` as touched, and do **not** set `mark_step(?cur)`/`mark_try(?cur)`.
- **Linear fresh holes & witness-first discipline:** Every `?k` introduced in `TRY ?h := t` (or `STEP @k : T := ?h`, `INTRO`, `IND`, `RW`, `UNFOLD`) MUST be fresh, appear **at most once** in `t`, and follow monotonic allocation (`?next`, `?next+1`, ...). Bare-hole identity `TRY ?h := ?k` is forbidden (`FAIL E_TERM`; use `UNFOLD` for δ-conversion or `STEP @k : T := ?h` for local cuts) so RL agents cannot pad episodes with no-op hole chains. On `BACK`, `?next` rolls back with the Zone-3 stack so reused hole IDs stay in fast 1-token `?0..?15` (hole tokens printed inside `BAN` are inert skeleton placeholders, not live holes). A `TRY` may NOT place a new hole `?k` in a position upon which a sibling hole's type depends (e.g., first component of `sig`/`ex` or a type argument used by another hole; else `FAIL E_UNIF`).
- **Strict DFS sibling `FOCUS` & granular stack-mark `BACK`:**
  - After `GOAL ?0`, `TRY`, `INTRO`, `IND`, `RW`, `UNFOLD`, or `STEP @k : T := ?h`, focus defaults to the first newly spawned open hole (or, when a hole closes, the next remaining open hole in DFS pre-order—emitting the non-silent branch-jump header per Section 4.2).
  - **Active-focus enforcement:** `TRY ?h`, `CALL ?h := ProofOracle`, and `CALL _ := O_FUZZ ?h` MUST target the currently focused hole `?cur` (else `FAIL E_TERM`).
  - **`FOCUS ?h` sibling guard:** Switching focus from `?cur` to `?h` is permitted **ONLY if**: (a) `?h != ?cur` (no self-focus loops), (b) `?cur` is **untouched** (no committed state-mutating turns on `?cur`), AND (c) `?h` is an **open sibling spawned by the exact same immediate parent refinement (`TRY`/`IND`)** as `?cur` (never jumping out of an open subtree or local cut to an uncle; else `FAIL E_TERM`). When `FOCUS ?h` succeeds, it replies `OK [ [ <active $ ctx of ?h> ] ?h : Goal_h ; ]`.
  - **Transactional `FAIL`, read-only Zone-3 policy, & stack marks:**
    - Read-only turns (`EVAL`, `CALL _ := ...`, `FOCUS`) and failed turns (`FAIL ...`) append to Zone 3 (so the model observes `RES`/`WIT`/errors) but do **not** mutate kernel state, do **not** mark `?cur` as touched, and do **not** set any stack marks (though a `FAIL` records its `(ErrCode, Option<WitDiag>)` on the Zone-3 turn for diagnostic `BAN` attachment). To prevent pre-mark spam loops in RL, the harness enforces a consecutive non-mutating turn cap (default `8` consecutive `FAIL`/`EVAL`/`FOCUS` turns → episode terminated as failed).
    - Committed state-mutating turns record stack indices in Zone 3. A stack mark is **active** iff its recorded turn index is still present on the current Zone-3 stack (not yet truncated by an earlier `BACK`, including marks of already-closed ancestor or cut holes whose turns remain on Zone 3):
      - `mark_slot(@k)`: index of `STEP @k ...` or `CALL @k ...` (active while `@k`'s defining turn is on Zone 3, including while a local cut `@k := ?h` is pending).
      - `mark_step(?h)`: stack of indices of committed `STEP`/`CALL @k` turns directly owned by `?h`.
      - `mark_try(?h)`: index of the committed refinement (`TRY`/`INTRO`/`IND`/`RW`/`UNFOLD`/`CALL ?h`) on `?h`.
      - `mark_cut(?h)`: index of `STEP @k : T := ?h` (active while that cut's turn is on Zone 3).
  - **Exact `BACK (Hole | Slot)` semantics:**
    1. **`BACK @k`:** Valid iff `mark_slot(@k)` is active on Zone 3 (else `FAIL E_TERM`). Truncates Zone 3 back to `mark_slot(@k)` (undoing `@k` and all chronologically later turns—including any pending cut `?h` or subsequent `TRY`—while **preserving** all earlier `STEP`s on `@k`'s owner hole `?owner`), restores focus to `?owner`, and emits `BAN @k : cap(compact(T)) := <rhs> [FAIL ErrCode] [WIT ...]` (where `<rhs>` is `cap(compact(def))` for direct `STEP`, transparent `O_SYNTH`, or a **solved** transparent local cut whose term was completed before rollback, and `_` strictly for an opaque `ProofOracle`/`O_SIMP` binding, an **unsolved/pending** local cut, or an oversized leaf pruned by `cap`).
    2. **`BACK ?h` (three-phase):**
       - **Phase 1 — If `mark_try(?h)` is active:** Truncates Zone 3 back to `mark_try(?h)` (**preserving** any prior `STEP`/`CALL @k` bindings on `?h`!), restores focus to `?h` (re-opening `?h` and re-locking any enclosing cut if `?h` had already closed), and emits `BAN ?h := <BanRhs> [FAIL ErrCode] [WIT ...]`.
       - **Phase 2 — Else if `mark_step(?h)` is non-empty:** Pops the **most recent** scratch `STEP`/`CALL @k` owned by `?h` (truncating Zone 3 back to `mark_slot(@k)` while preserving earlier `STEP`s on `?h`), restores focus to `?h`, and emits `BAN @k : cap(compact(T)) := <rhs> [FAIL ErrCode] [WIT ...]`.
       - **Phase 3 — Else if `mark_cut(?h)` is active** (untouched local cut `STEP @k : T := ?h`): Truncates Zone 3 back to `mark_cut(?h)`, aborts the cut, unlocks `@k`, returns focus to `?p`, and emits `BAN @k : cap(compact(T)) := _ [FAIL ErrCode] [WIT ...]`.
       - **Otherwise:** Returns `FAIL E_TERM`.
    - **Root-emptying rule:** Whenever any `BACK` truncates to a stack index that has **zero preceding committed state-mutating turns in Zone 3** (i.e., rolling back the very first committed turn on `?0`), truncate **all** of Zone 3 to empty (clearing any leading pre-mark read-only/`FAIL` turns as well).
  - **Compact, tactic-aware, grammar-valid `BAN` construction & diagnostic/witness scoping:**
    - Define `cap(expr, budget = 64 tokens)`: deterministic printer applied per printed `Term` in `BAN` that replaces deepest compound `Term` or `CodeArg` subtrees **and any single oversized leaf `Term` or `CodeArg` (such as a huge `<...>` `NatLit`, `(int ...)`, `(bv ...)`, or `(c_const ...)`) exceeding remaining budget** with `_`, never pruning *inside* `ScalarLit`, `BVWidth`, or `NatLit`—guaranteeing every printed `Term` in `BAN` is strictly `<= 64` tokens and 100% valid under Section 3's LL(2) grammar.
    - Let `compact(expr)` collect all discarded scratch `@`-slots (from the truncated suffix) transitively referenced by `expr` in topological dependency order (surviving ancestor `@`-slots remain live and unexpanded):
      - Any discarded opaque `ProofOracle` `@`-slot or opaque `ProofOracle` proof node (e.g., inside a local cut closed via `CALL ?h := ProofOracle`) is replaced with `_`.
      - Any other discarded `@`-slot referenced **once** is inlined directly; any referenced **≥2 times** is bound once via an enclosing core `(let T <def> <body>)` in topological order (capture-avoidingly via internal De Bruijn indices).
    - For Phase-1 `BACK ?h`:
      - If a structural tactic (`INTRO`, `IND $k`, `RW eq [k]`, `UNFOLD (@k | Lk) [$j]`) refined `?h`, emit compact tactic-form `BAN ?h := INTRO` / `BAN ?h := IND $k` / `BAN ?h := RW cap(compact(eq)) [k]` / `BAN ?h := UNFOLD target [$j]` (`[FAIL ErrCode] [WIT ...]`)—never dumping raw elaborated `elim`/`subst` terms!
      - If `TRY ?h := t` refined `?h`, emit `BAN ?h := cap(compact(t)) [FAIL ErrCode] [WIT ...]`.
      - If `CALL ?h := ProofOracle` refined `?h`, emit `BAN ?h := _ [FAIL ErrCode] [WIT ...]`.
    - **Coherent diagnostic `[FAIL ErrCode]` & scope/type-safe `[WIT WitList]` attachment:** Select a single winning `FAIL` turn chronologically inside the truncated Zone-3 suffix (or directly on `?h` when aborting an untouched cut in Phase 3) using strict priority so `ErrCode` and `WIT` can never come from mismatched failures:
      1. Most recent `FAIL E_CONF` or `FAIL E_TEST` (retaining its `ErrCode` and paired `WitDiag = (WitList, d_wit, src_hole, src_goal, peeled_pi_types)`), else
      2. Most recent other non-`E_TERM` `FAIL` (`E_UNIF`, `E_TYPE`, `E_FUEL`, `E_UNSUP`, no `WIT`), else
      3. Most recent `FAIL E_TERM` (no `WIT`).
      If no `FAIL` occurred in the truncated suffix, omit both `FAIL` and `WIT`. Otherwise attach `FAIL <ErrCode>`, and if the winning turn carried a `WitDiag`, let `d_target` be the active context depth at the rollback target (`?owner` for `BACK @k`, `?h` for Phase 1/2 `BACK ?h`, `?p` for Phase 3 cut-abort) and filter `WitList` item-by-item:
      1. Keep every `CtxVar $j := v` item iff `j < d_target`.
      2. Keep `LocVar ^k := v` items iff **either**:
         - **(a) Direct goal ownership:** `src_hole == target_hole` (Phase-1 `BACK ?h` on a failed `O_FUZZ`/`O_SMT`/`O_SAT` of `?h` itself, or Phase-3 untouched cut-abort of `?h` where `src_hole == ?h`), **OR**
         - **(b) Exact `Code`/function blame on `BACK @k` (or Phase-2 pop of `@k`):** `d_wit == d_target`, AND either:
           - `@k` has WHNF type `(Code A B)`, `peeled_pi_types == [A]`, and `src_goal` directly references `@k` (e.g., `(Eqv _ _ (run @k) L0)` or `(pi A (Eq _ (run @k ^0) ...))`), **OR**
           - `@k` has curried WHNF type `(-> A_1 ... (-> A_m B))` (`m >= 1`, all `A_i ∈ FType`), `peeled_pi_types == [A_1, ..., A_m]`, and `src_goal` directly applies `@k` to the `m` peeled binders (including `(Eqv _ _ @k ...)` for `m = 1`).
      3. If at least one item survives filtering, attach `WIT [ ... ]`; otherwise omit `WIT`. (Never leak an unrelated child-scope `^k` onto an ancestor or transformed-input `BAN`, and never pair a `WIT` with an unrelated `ErrCode`.)
    - **Zone placement:**
      - If the rollback leaves **Zone 3 empty** (root `BACK ?0` or root-level `BACK @k` / root cut-abort), append `BAN` permanently to **Zone 2** (zero Zone-3 RoPE shift, zero dangling `@`-slots, zero root-cut amnesia).
      - Otherwise (Zone 3 is non-empty after truncation), append `BAN` to the tail of **Zone 3** at the truncation point (never mutating Zone 2).
- **3-Zone Context Layout:**
  - **Zone 1 (`<BOS> ...`, static, permanently KV-cached):** Problem specs (`L0..`) and initial `GOAL ?0`.
  - **Zone 2 (`<Z2> ...`, monotonic, append-only):** Closed `LEARN`/`CALL Lk` lemmas + root `BAN` fingerprints (capped at 64 tokens per printed `Term`).
  - **Zone 3 (`<Z3> ...`, stack, prefix-truncated on `BACK`):** Live turns + child `BAN`s on the active proof tree.
  - *KV-cache note:* Root `BAN` appends to Zone 2 only when Zone 3 is already empty (zero extra invalidation). Mid-branch `LEARN`/`CALL Lk` appends to Zone 2 and shifts Zone 3's RoPE positions (requiring a Zone-3 KV recompute, which is rare).

### 4.5 Sound, Modular `Code`, `run`, `cost`, and `c_app`
- **First-order value types (`FType`) & scalar arity cap:**
  - `FType` consists of `Bool`, `Nat`, `Int`, `(BV w)` (`1 <= w <= 4096`, including `BV8`/`BV16`/`BV32`/`BV64`), and non-dependent product `(sig A B)` where `A, B ∈ FType` (`^0` is not free in `B`).
  - Define scalar leaf count `arity(Bool) = arity(Nat) = arity(Int) = arity(BV w) = 1`, `arity(sig A B) = arity(A) + arity(B)`. Every `FType` appearing in `(Code A B)`, any intermediate `CodeExpr` type, or any `O_SMT`/`O_FUZZ`/`O_SYNTH` type MUST satisfy **`arity(T) <= 64`** (else `FAIL E_UNSUP`).
- **`Code A B` typing judgment (`Γ; Δ ⊢ e ⇒ T` / `Γ; Δ ⊢ e ⇐ T`):**
  - Checking a `CodeExpr` `e` against `(Code A B)` requires `A, B ∈ FType` (`arity(A), arity(B) <= 64`), initializes `Δ = [A]`, and checks `Γ; Δ ⊢ e ⇐ B` (rejecting `_` in `CodeArg` with `FAIL E_TYPE` outside `BAN`):
    - `(c_var k)`: requires `k < len(Δ)` (unbounded `NatLit`); synthesizes `Δ[k]`. *(Note: `Δ` uses 0-based `c_let` levels so `(c_var N0)` is always the top-level circuit input regardless of `c_let` nesting.)*
    - `(c_const v)`: requires `v` to be a **scalar** ground `FType` literal (`Bool`, `Nat`, `Int`, `(bv w val)`); synthesizes its type (build constant pairs via `(c_op pair ...)`).
    - `(c_let e1 e2)`: synthesizes `e1 ⇒ T1` (`arity(T1) <= 64`), extends `Δ' = Δ ++ [T1]`, checks/synthesizes `e2` under `Δ'` (to refine a shared sub-circuit with a hole, introduce it via `STEP @k : (Code A T1) := ?h` and invoke `(c_app @k ...)`).
    - `(c_app f e)`: modular composition of an object-layer `Term` `f : (Code T1 T2)` (which may be `@k`, `Lk`, an inline `CodeExpr`, or a fresh hole `?h` in checking mode) applied to `e : T1`:
      - **Synthesis mode:** if `f` synthesizes `(Code T1 T2)`, checks `e ⇐ T1` and synthesizes `T2`; if `f` is an inline `CodeExpr`, synthesizes `e ⇒ T1` first, then synthesizes `Γ; [T1] ⊢ f ⇒ T2` (matching `(run c x)`).
      - **Checking mode** (when `f` is a hole `?h` or checking-only term against expected `T2`): synthesizes `e ⇒ T1` and checks `f ⇐ (Code T1 T2)`.
    - `CodeOp` arities & carriers:
      - **Unary:** `bnot`, `fst`, `snd`; plus width-parameterized `(c_op zext BVWidth e)`, `(c_op sext BVWidth e)`, `(c_op extract NatLit NatLit e)`.
      - **Binary:** `add`, `sub`, `mul`, `div`, `mod`, `ltb`, `leb`, `sltb`, `sleb`, `eqb`, `band`, `bor`, `bxor`, `shl`, `lshr`, `ashr`, `concat` (`BV`-only inside `Code`), `pair`.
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
- **Exact `(elim motive scrutinee cases...)` signatures (under De Bruijn indices `^0` = innermost):**
  - `Bool` (`motive : (-> Bool s)`, 2 cases): `c_true : motive true`, `c_false : motive false`.
  - `Nat` (`motive : (-> Nat s)`, 2 cases): `c_zero : motive N0`, `c_succ : (pi Nat (-> (motive ^0) (motive (succ ^0))))`.
  - `Int` (`motive : (-> Int s)`, 2 cases): `c_pos : (pi Nat (motive (ipos ^0)))`, `c_neg : (pi Nat (motive (ineg ^0)))`. Backed by `BigInt`: `(int n)` (`n >= 0`) parses to `(ipos n)` and `(int <-k>)` (`k >= 1`) parses to `(ineg (k - 1))`. (`ipos`/`ineg` serve both as `Nat -> Int` embeddings and as sign-case splitters for `Nat`-indexed reasoning over `Int`.)
  - `List A` (`motive : (-> (List A) s)`, 2 cases): `c_nil : motive (nil A)`, `c_cons : (pi A (pi (List A) (-> (motive ^0) (motive (cons ^1 ^0)))))`.
  - `Or P Q` (**`motive : (-> (Or P Q) Prop)` ONLY**, 2 cases): `c_inl : (pi P (motive (inl ^0)))`, `c_inr : (pi Q (motive (inr ^0)))`.
  - `ex A P` (**`motive : (-> (ex A P) Prop)` ONLY**, 1 case): `c_ex : (pi A (pi P (motive (pair ^1 ^0))))` *(where body `P` already expects `^0 : A` from the outer `pi A`, and `motive` is shifted up by 2 internally)*.
  - `Eq A x y` (`motive : (pi A (-> (Eq A x ^0) s))`, 1 case, into `Prop` or `Type`): `c_refl : motive x refl`. Shorthand `(subst P eq pf)` takes `P : (-> A s)`, `eq : (Eq A x y)`, `pf : (P x)` → `(P y)` (left-to-right).
- **Opaque `BV`:** `BV w` (`1 <= w <= 4096`) is backed by `BigUint mod 2^w`, opaque to `elim` (reasoned about via `decide`, `O_RING`, `O_SMT`, and cross-width `zext`/`sext`/`extract`/`concat`; `BV`↔`Nat`/`Int` casts are intentionally omitted in v1.0 to keep `O_SMT` inside decidable `QF_BV`).
- **Fuel-bounded type-directed NbE & `EVAL`:**
  - Definitional equality (`≡`) is checked via **type-directed conversion** performing β, δ (`@`/`L*`), ζ (`let`), ι (constructors/stdlib), **K-reduction** on type-annotated `Eq`-eliminator/`subst` nodes (`lhs ≡ rhs` at type `A` → reduce to `c_refl`/`pf`), **η (for `lam`, `sig` surjective pairing `p ≡ pair (fst p) (snd p)`, and `Top` `u ≡ unit`)**, and `Prop` proof irrelevance (`p1 ≡ p2 : P`).
  - To prevent `BigUint`/`BigInt` repeated-squaring, `Nat`-`elim`, DAG-printing, or recursive-K-reduction DoS during RL, NbE and conversion share a single step cap per command (default `50,000` reductions) AND a runtime `BigUint`/`BigInt` magnitude cap (`<= 8,192` bits), returning `FAIL E_FUEL` if either is exceeded.
  - `EVAL t [fuel]` (`fuel` is `PosLit >= 1`, default `10,000`) normalizes pure terms via NbE in the active hole's context and returns `RES <val>` (or `FAIL E_FUEL` if the step, `8,192`-bit magnitude, or `2,048`-token output budget is exhausted).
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
- **`Int` & `BV w`:** Ground literals reduce via `BigInt` / `BigUint mod 2^w` (matching Section 4.8, including ground `zext`/`sext`/`extract`/`concat`, and explicitly checking `k >= w` for shifts rather than Rust's wrapping `<<`/`>>`); `Int` `elim` reduces on `ipos`/`ineg`; symbolic `Int`/`BV` arithmetic stays neutral (reasoned via `O_LIA`/`O_RING`/`O_SMT`).
- **`List A`:**
  - `len (nil A) ≡ N0`; `len (cons h t) ≡ succ (len t)`.
  - `concat (nil A) ys ≡ ys`; `concat (cons h t) ys ≡ cons h (concat t ys)`.
  - `get (nil A) i d ≡ d`; `get (cons h t) N0 d ≡ h`; `get (cons h t) (succ i) d ≡ get t i d`.
  - `set (nil A) i v ≡ nil A`; `set (cons h t) N0 v ≡ cons v t`; `set (cons h t) (succ i) v ≡ cons h (set t i v)`.
  - `map f (nil A) ≡ nil B`; `map f (cons h t) ≡ cons (f h) (map f t)`.
  - `fold f init (nil A) ≡ init`; `fold f init (cons h t) ≡ fold f (f init h) t`.
  - `zip (nil A) ys ≡ nil (sig A B)`; `zip xs (nil B) ≡ nil (sig A B)`; `zip (cons x xs) (cons y ys) ≡ cons (pair x y) (zip xs ys)`.
  - `slice (nil A) lo hi ≡ nil A`; `slice xs lo N0 ≡ nil A`; `slice xs lo hi ≡ nil A` when `lo >= hi` (ground); `slice (cons h t) N0 (succ hi) ≡ cons h (slice t N0 hi)`; `slice (cons h t) (succ lo) (succ hi) ≡ slice t lo hi`.
  - `eqb (nil A) (nil A) ≡ true`; `eqb (nil A) (cons _ _) ≡ false`; `eqb (cons _ _) (nil A) ≡ false`; `eqb (cons x xs) (cons y ys) ≡ band (eqb x y) (eqb xs ys)`.
- **`sig A B` (non-dependent `EqType`):** `eqb (pair a1 b1) (pair a2 b2) ≡ band (eqb a1 a2) (eqb b1 b2)` (neutral on non-`pair` scrutinees so symbolic `sig` vars never diverge).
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
| `Int` `div`, `mod` | **Euclidean** (`0 <= mod x y < |y|` for `y ≠ 0`; use Euclidean `div`/`rem` in Rust, NOT truncating `/` or floored `div_mod_floor`!); `div x 0 = 0`, `mod x 0 = x` | `(ite (= y 0) 0 (div x y))` / `(ite (= y 0) x (mod x y))` |
| `Nat` `div`, `mod` | `div x 0 = 0`, `mod x 0 = x` | Same explicit zero-guard over `Int >= 0` |
| `BV w` (`w >= 1`) `div`, `mod` | Unsigned; `div x 0 = 0`, `mod x 0 = x` | Explicit zero-guard (SMT `bvudiv x 0` is `~0`, **NOT** `0`!) |
| `BV w` `shl`/`lshr`/`ashr` | `(op x k)` with **`k : (BV w)`**; `k >= w` yields `0` (`shl`/`lshr`) or sign-fill (`ashr`) | Direct `bvshl` / `bvlshr` / `bvashr` (native SMT-LIB2) |
| `BV w` casts & slicing | `(zext w x)`, `(sext w x)` (`w >= w_in`), `(extract hi lo x)` (`0 <= lo <= hi < w_in`), `(concat x y)` (`w1+w2 <= 4096`) | `((_ zero_extend (w - w_in)) x)` (identity if `w = w_in`), `((_ sign_extend (w - w_in)) x)`, `((_ extract hi lo) x)`, `(concat x y)` |
| `BV w` comparisons | `Lt`/`Le`/`ltb`/`leb` = **unsigned**; `sLt`/`sLe`/`sltb`/`sleb` = **signed** (two's complement; for `w=1`, `1` is `-1`) | `bvult`/`bvule` and `bvslt`/`bvsle` |
| `FType` non-dep `sig` | `(sig T1 T2)` (`T1, T2 ∈ FType`, `arity <= 64`, with kernel `sig` η-equality) | Flatten/uncurry into scalar SMT variables (no SMT datatype sorts); distribute `fst`/`snd` over `ite`, `let`, and `c_let` (binding scalar components in parallel `let`s); split `Eq` componentwise |
| Core `let` & `Code` `c_let` / `c_app` | Local DAG binding / sub-`Code` call; `(run (ite c c1 c2) x)` distributes during partial eval | Preserve as SMT-LIB2 `(let ((v_k <enc e1>)) <enc e2>)` for `c_let` and for core `let` when `T ∈ FType` (`arity <= 64`) or encodable `Prop` (parallel scalar bindings when `e1 : sig`), and **ζ-unfold** core `let` during partial eval when `T` is non-`FType`/non-`Prop` (e.g., `Code`, `List`, functions). For `(c_app f e)` (where `f` reduces to a concrete `CodeExpr`): evaluate `f(e)` **once in a single pass** via **CPS / scoped topological SMT `(let ...)` bindings** (valid inside both quantifier-free AND quantified `forall`/`exists` formulas because `Code` is total; optionally hoisting to top-level `declare-const` + defining `assert`s when outside quantifiers), binding all scalar output leaves of `T2` simultaneously without per-leaf `define-fun` duplication. Abort with `FAIL E_FUEL` if encoded SMT AST exceeds `50,000` nodes. |
| Minimal opaque `FType` subterms (`UF`) | **Minimal** non-encodable quantifier-free subterm `u : T` (`T ∈ FType`, `arity(T) <= 64`, e.g., `(len xs)`, `(get xs i d)`, or `(run $0 x)` for abstract `$0 : Code`) with no captured `pi`/`ex`/`let`-bound `^k` | Abstract **minimal** non-encodable `FType` leaves (so surrounding `fst`/`snd`/`add`/`ite`/`Eq` remain transparent, preserving `sig` η and congruence), deduplicated by exact normalized typed internal AST `(term_ast, T)` into fresh SMT scalar constant(s) `uf_i` for flattened `enc(T)` (with `(assert (>= uf_i 0))` for every `Nat` leaf); sets `used_uf_abstraction = true` |

- **Strict SMT-encodable fragment (non-empty `FType` + `UF` invariant):** Before invoking Z3/cvc5, the kernel checks that the target has type `Prop` (else `FAIL E_TYPE`)—in **empty context `∅`** for closed `CALL Lk := O_SMT P`, or in `?cur`'s context otherwise—performs **sharing-preserving partial evaluation** within NbE fuel (`FAIL E_FUEL` if exhausted: unfolding transparent `@`-slots, closed `L*` definitions, `Eqv`, concrete `run`/`cost`/`len`/ι-redexes, and distributing `run`/`cost` over `ite` while preserving `let`/`c_let`/`c_app` DAG sharing), and **Skolemizes outer alternating `pi`/`->` binders** (matching `WIT` peeling below: declaring top-level SMT constants for peeled `FType` binders with `(>= n 0)` on `Nat` leaves, asserting peeled `->` `Prop` premises, and negating the remaining body). The resulting formula MUST be built purely from the `Prop` connectives above, `FType` comparisons/values (`Bool`, `Nat`, `Int`, concrete-width `BV w` with `1 <= w <= 4096`, flattened non-dependent `FType` `sig` products with `arity <= 64`), and minimal quantifier-free `UF`-abstracted `FType` subterms (having no captured inner `pi`/`ex`/`let`-bound `^k`)—every `FType` is strictly inhabited, preserving SMT-LIB2's non-empty-sort soundness invariant. `Eq` is permitted **ONLY** at `FType` (NEVER `Eq` on `Prop`, `Type`, `pi`/`->`, dependent `sig`, `List`, or `Code`). Any *referenced* unsupported term (including `pi Prop ...`, dependent `pi` over `Prop`, or an opaque `FType` subterm capturing an inner quantifier-bound `^k`) returns `FAIL E_UNSUP`—never approximate.
- **Airtight `sat` → `E_CONF` vs. `E_TEST` guard & context-variable tracking:**
  - Define **provably inhabited benign types** as `FType`, `Top`, `(List A)` (for any `A`, inhabited by `(nil A)`), and non-dependent `(sig A B)` of provably inhabited types.
  - Every context variable `$j : T_j` in active scope (empty for `CALL Lk`) is classified as:
    - (a) an `FType` variable with `arity <= 64` (declared in SMT),
    - (b) an encodable `Prop` hypothesis (asserted in SMT),
    - (c) **benign unreferenced:** not referenced in the target or any encoded hypothesis AND `T_j` is a provably inhabited benign type (ignored; does **not** set `has_unencoded_ctx`), OR
    - (d) **unencoded:** any other context variable (e.g., unencodable `Prop` hypothesis like `Reach`, referenced `List`, dependent `sig`, `pi`, `Type`). If *any* context variable falls in (d), set `has_unencoded_ctx = true`.
  - `O_SMT` returns `OK` **iff** the negated goal yields `unsat` (sound regardless of `has_unencoded_ctx` or `used_uf_abstraction`, because dropping hypotheses and abstracting subterms strictly weakens the solver).
  - On Z3 `sat`:
    - If `has_unencoded_ctx == false` AND `used_uf_abstraction == false` → returns **`FAIL E_CONF [WIT WitList]`** (formal refutation).
    - Else if the extracted `WitList` is non-empty → returns **`FAIL E_TEST [WIT WitList]`** (untrusted counterexample, preserving diagnostic feedback during `Reach`/`List` proofs without claiming formal refutation).
    - Else (`WitList` empty under unencoded/UF abstraction) → returns **`FAIL E_UNSUP`**.
  - Z3 `unknown`/timeout or SMT AST node cap (`> 50,000`) returns `FAIL E_FUEL`.
- **Canonical labeled `WIT` encoding (aligned with De Bruijn indices) & out-of-band axiom certificate:** Whenever `O_SMT`, `O_SAT`, or `O_FUZZ` emits a counterexample `WIT`, it peels alternating outer canonical `pi` binders (`Pi(A, B)` where `^0` **is free** in `B`, with `A ∈ FType` in `O_SMT`/`O_FUZZ` or `A ≡ Prop` in `O_SAT`), `->` `Prop` premises, and non-dependent `(-> A ...)` (`Pi(A, B)` where `^0` is **not free** in `B`, with `A ∈ FType` in `O_SMT`/`O_FUZZ` or `A ≡ Prop` in `O_SAT`, adding no `^k` witness slot). Suppose `m` dependent `pi` binders are peeled (`x_0` outermost, ..., `x_{m-1}` innermost). `WIT` collects labeled assignments ordered by: (i) ascending referenced free context variables `$j` (`$j := v_j ;`) followed by (ii) the `m` peeled binders in outer-to-inner declaration order, labeled by their **exact De Bruijn index in the peeled body**: `^(m-1) := v_0 ; ... ; ^0 := v_{m-1} ;` (so for `m = 1` it prints `^0 := v ;`, and for `(pi A (pi B (Lt ^1 ^0)))` it prints `^1 := v_0 ; ^0 := v_1 ;`, matching `^1` and `^0` in the body literally; `O_SAT` maps `Prop` atoms to `Top`/`Bot`, and `FType` values print as canonical ground literals). Omit `WIT` iff 0 assignments exist; otherwise emit `WIT [ ... ]`. On `QED`, the token reply is plain `OK`, while the kernel emits the full transitive set of tracked `O_SMT` axioms **out-of-band** in the host verification certificate/log for RL reward shaping and auditability.
- **Mandatory two-tier pre-RL gate:**
  1. **Ground differential fuzzer (100K+ formulas):** Heavily weighted toward `w = 1`, `0`, `1`, `INT_MIN`, `INT_MAX`, `k >= w`, `zext`/`sext`/`extract`/`concat` boundaries, negative `Int` Euclidean `div`/`mod`, `ipos`/`ineg`, `let`, multi-output `c_app`, `run (ite ...)`, and `div`/`mod` by `0`, asserting `EVAL(f) == Z3(f)`.
  2. **Bounded-domain exhaustive quantifier fuzzer (20K+ formulas):** Generates nested `pi`/`ex` formulas over `Bool`, `BV2`/`BV3`, `Nat` bounded to `{0..3}`, `Int` bounded to `{-2..2}`, nested `sig`s, `let`s, and CPS-hoisted `c_app`s under both positive and negative polarities, asserting an independent Rust brute-force evaluator matches Z3's `O_SMT` encoder (with matching finite bounds added only in the test harness) on every formula—catching quantifier-guard, polarity, and DAG-sharing bugs before Stage-2 RL.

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
| `eqb` | `(eqb x y) : Bool` | Decidable computational equality restricted to `EqType` (Section 4.3; `O_SMT` bridges `eqb`/`ltb` ↔ `Eq`/`Lt` for all `FType`s, and `IND` proves `List` reflection cleanly). |

### 5.2 Numbers & Bitvectors (36 tokens)
| Token | Signature / Form | Semantics |
| :--- | :--- | :--- |
| `Nat`, `succ` | `: (Type N0)`, `(-> Nat Nat)` | Arbitrary-precision $\mathbb{N}$ (`BigUint`) and canonical successor. |
| `Int`, `int`, `ipos`, `ineg` | `: (Type N0)` | Arbitrary-precision $\mathbb{Z}$ (`BigInt`), explicit literal `(int SignedLit)`, and `Nat -> Int` constructors `+n` / `-(n+1)`. |
| `BV8`, `BV16`, `BV32`, `BV64` | `: (Type N0)` | Canonical 1-token bitvector types for widths 8, 16, 32, 64 (also used as `BVWidth` inside `bv`/`zext`/`sext`). |
| `BV`, `bv` | `(BV PosLit)`, `(bv BVWidth NatLit)` | Non-standard positive-width `w`-bit word (`w ∈ [1..4096] \ {8,16,32,64}`) and literal (`0 <= val < 2^w`). |
| `zext`, `sext` | `(zext BVWidth x)`, `(sext BVWidth x)` | Zero-extend / sign-extend `x : BV w_in` to canonical `BV w` (`w >= w_in`). |
| `extract`, `concat` | `(extract hi lo x)`, `(concat x y)` | Bit-slice `[hi:lo]` (`0 <= lo <= hi < w_in`) → `BV (hi - lo + 1)`; MSB‖LSB concatenation on `BV` (`w1 + w2 <= 4096`), and overloaded list append on `List A` (Section 5.3). |
| `add`, `sub`, `mul` | `(op x y)` | Wrapping mod $2^w$ on `BV`; truncating `sub` on `Nat`; exact on `Int`. |
| `div`, `mod` | `(op x y)` | Totalized (`div x 0 = 0`, `mod x 0 = x`); Euclidean on `Int`; unsigned on `BV`. |
| `Lt`, `Le` | `(Lt x y) : Prop` | `Prop`-valued order on `Nat`, `Int`, and unsigned `BV`. |
| `sLt`, `sLe` | `(sLt x y) : Prop` | `Prop`-valued **signed** two's-complement order on `BV`. |
| `ltb`, `leb` | `(ltb x y) : Bool` | `Bool`-valued order on `Nat`, `Int`, and unsigned `BV`. |
| `sltb`, `sleb` | `(sltb x y) : Bool` | `Bool`-valued **signed** two's-complement order on `BV`. |
| `band`, `bor`, `bxor`, `bnot` | `(op x y)` / `(bnot x)` | Bitwise ops on `BV` and logical ops on `Bool`. |
| `shl`, `lshr`, `ashr` | `(op x k)` | Shift left, logical zero-fill right, arithmetic sign-extending right (`k : BV w`). |

### 5.3 Collections (10 tokens + overloaded `concat`)
| Token | Exact Form & Types | Semantics |
| :--- | :--- | :--- |
| `List` | `(List A)` | Universe-polymorphic linked list (`Vec` deferred to v2; express length-indexed lists via `sig` + `len`). |
| `nil`, `cons`, `len` | `(nil A)` / `(nil _)`, `(cons h t)`, `(len xs)` | Empty list (explicit or checking-mode `_`), prepend, and length (`: Nat`). |
| *(overloaded `concat`)* | `(concat xs ys) : (List A)` | Structural list append (`concat (nil A) ys ≡ ys`, `concat (cons h t) ys ≡ cons h (concat t ys)`); shares token with `BV` `concat` (0 extra tokens). |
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
| `Reach` | `(Reach S R s0 s) : Prop` | Transparent impredicative closure (`S` may be `_`): `(pi (-> S Prop) (-> (^0 s0) (-> (pi S (pi S (-> (^2 ^1) (-> (R ^1 ^0) (^2 ^0))))) (^0 s))))`. |
| `Inv` | `(Inv S R s0 P) : Prop` | Transparently `(pi S (-> (Reach S R s0 ^0) (P ^0)))` (`S` may be `_`). |
| `Eqv` | `(Eqv A B f g) : Prop` | Transparently `(pi A (Eq B (f ^0) (g ^0)))` (`A`, `B` may be `_`). |

*(Transparent macros `StepRel`, `Reach`, `Inv`, and `Eqv` above use De Bruijn indices directly; when expanded under enclosing binders, free terms `S`, `R`, `s0`, `s`, `P`, `A`, `B`, `f`, `g` are shifted capture-avoidingly.)*

### 5.5 Classical Oracles (`CALL`, 8 tokens — Phased v1.0 / v1.1+ Roadmap)

| Tier | Oracles | v1.0 Status & Fragment | Reply & Binding Semantics |
| :--- | :--- | :--- | :--- |
| **A (v1.0-full Kernel Reflection)** | `O_SAT` | **v1.0-full native (trusted kernel reflection):** Pure-`Prop` CNF (`And`, `Or`, `Not`, `Iff`, `Top`, `Bot`, `(-> P Q)` over `Prop`, plus alternating outer `(pi Prop ...)` quantifiers, `->` `Prop` premises, and unused non-dependent `(-> Prop ...)` peeled/Skolemized to fresh CNF atoms) solved by CaDiCaL and verified by an in-kernel **Tseitin encoder + LRAT proof checker** (metatheoretically justified by explicit `Prop` `dne`, avoiding exponential proof-term blowup). Forms: `CALL ?h := O_SAT`, `CALL @k/Lk/_ := O_SAT P` (target MUST have type `Prop`, else `FAIL E_TYPE`). Before Tseitin encoding, performs fuel-bounded βδιζ-unfolding of transparent `@`-slots, `L*`, `Not`, and `Iff` (`FAIL E_FUEL` if exhausted), and ingests all active context hypotheses `$j : H_j` where `H_j : Prop` (empty context `∅` for closed `CALL Lk`), abstracting any remaining non-connective `Prop` sub-formulas (`Eq`, `Le`, `Reach`, etc.) as opaque Tseitin atoms. *(Boolean `Bool` equations use `O_SMT` in v1.0.)* | Verifies LRAT proof via kernel reflection; closes `?h` (replying `OK` or branch-jump `OK [ ... ]`) or binds opaque `@k/Lk : P` (replying `OK`). On CaDiCaL `sat`: returns `FAIL E_CONF [WIT WitList]` **ONLY** when (a) every CNF atom is a distinct free `$j : Prop` or peeled outer `pi`-bound `Prop` variable (zero opaque Tseitin atoms), AND (b) every non-benign context variable in scope is either `$j : Prop` or an encoded propositional hypothesis (zero unencoded context variables); else if `WitList` is non-empty, returns `FAIL E_TEST [WIT WitList]`; else returns `FAIL E_UNSUP`. |
| **A (v1.1+ Certifiers)** | `O_RING`, `O_LIA`, `O_AUTO`, `O_SIMP` | **Token-frozen for v1.0:** `O_RING` (poly eqs on `Int`/`BV`), `O_LIA` (linear `Nat`/`Int`), `O_AUTO` (FO congruence + `L*`)—all require target `: Prop`; `O_SIMP` (`CALL @k/Lk/_ := O_SIMP t` → `RES t'`, binds opaque `@k/Lk : Eq A t t'`, directly usable with `RW`). In v1.0, either return `E_UNSUP` (strict mode) or delegate `O_RING`/`O_LIA` to tracked-axiom `O_SMT` until v1.1+ proof-producing certifiers land. | Kernel-checked certificate in v1.1+ (or tracked-axiom fallback in v1.0); never silently trusted without logging. |
| **B (v1.0-alpha Tracked SMT)** | `O_SMT` | **v1.0-alpha native:** Section 4.8 `FType` (`arity <= 64`) + `Prop`-connective + minimal-subterm quantifier-free `UF` fragment via Z3/cvc5 (empty context `∅` for closed `CALL Lk`). Forms: `CALL ?h := O_SMT`, `CALL @k/Lk/_ := O_SMT P` (target MUST have type `Prop`, else `FAIL E_TYPE`). | Closes `?h` (replying `OK` or branch-jump `OK [ ... ]`) or binds opaque `@k/Lk : P` (replying `OK`) + logs tracked axiom out-of-band iff negated goal is `unsat`; on `sat`: returns `E_CONF [WIT WitList]` iff zero unencoded context & zero `UF` abstractions, else `E_TEST [WIT WitList]` if `WitList` is non-empty, else `E_UNSUP`; returns `E_FUEL` on `unknown`/AST cap. |
| **C (v1.0 Untrusted)** | `O_FUZZ`, `O_SYNTH` | **v1.0-alpha (`O_FUZZ`) / v1.0-full (`O_SYNTH`):** `CALL _ := O_FUZZ Term` (bare `?h` fuzzes `?h`'s `Prop` goal; target MUST have type `Prop`, else `FAIL E_TYPE`): unfolds transparent `@`/`L*` within NbE fuel, computes the **fixed-point transitive closure** `(S_vars, S_hyps)` starting from free `$j` referenced in the target `Prop` (adding any active context hypothesis `$i : H_i` where `H_i : Prop` mentions a `$j ∈ S_vars`, and adding all free `$k` referenced in `H_i` to `S_vars`; requiring every `$j ∈ S_vars` to be `FType` with `arity <= 64` and every `H_i ∈ S_hyps` to be quantifier-free decidable over `EqType`/`FType`, else `E_UNSUP`), peels alternating outer canonical `pi` `FType` (`arity <= 64`) binders, decidable `->` `Prop` premises, and non-dependent `(-> A ...)` (`A ∈ FType`, `arity <= 64`), and requires a quantifier-free decidable `EqType`/`FType` body (rejecting `ex` and nested quantifiers with `E_UNSUP`). **Flattened `sig` equality-premise elimination:** flattens top-level `And` trees across peeled `->` premises and `S_hyps`, flattens `sig` variables to scalar leaves (distributing `fst`/`snd` and splitting `Eq` on `sig`), then iteratively eliminates defining equality premises `(Eq _ v expr)` / `(Eq _ expr v)` (where `v` is a scalar leaf of a peeled `^k` or `$j ∈ S_vars` not occurring in `expr`, substituting `expr` for `v` and retaining `v`'s computed value so `WIT` reconstructs and reports all original `$j ∈ S_vars` and peeled `^k`). Filters candidate assignments against all remaining peeled premises AND `S_hyps`. For finite product domains of remaining variables with cardinality `<= M_max` (`2,048`, including 0-variable formulas), enumerates exhaustively; otherwise draws `M_max = 2,048` boundary-weighted + random `FType` samples, with an optional `20 ms` Z3 model-sampling fallback (via blocking clauses on premises only, never proving) if random sampling finds `< M_min` (`16`) valid assignments. **`CALL @k/Lk/_ := O_SYNTH spec`:** Bottom-up **observational-equivalence (OE)** DAG enumerator (`<= 6` unique OE `Code` nodes across `c_var`/`c_const`/`c_op`, hard cap `100,000` OE evaluations or `50 ms`, emitting any shared non-leaf `c_op` OE node referenced `>= 2` times via `c_let` in topological order to preserve DAG `cost`, keeping `0`-cost `c_var`/`c_const` inline) over elaborated `spec : (-> (Code A B) Prop)` whose WHNF is `(lam (Code A B) P)` (`arity(A), arity(B) <= 64`), where `P` unfolds to an arbitrarily associated `And`-tree of `>= 1` `(Eq B (run ^0 in_i) out_i)` clauses (with NbE-ground `FType` `in_i`/`out_i`) plus `0` or `1` optional `(Lt/Le (cost ^0) bound)` clause with ground `NatLit` `bound` (malformed spec → `E_UNSUP`). **Operator & constant pool:** enumerates same-width carrier ops (`add..mod`, `band..ashr`, `ltb..eqb`, `ite`, `pair`/`fst`/`snd`), enabling byte/half-word-aligned `extract`/`concat`/`zext`/`sext` strictly when `A` and `B` contain distinct `BV` widths; deterministic constant pool (capped at 16 literals per carrier): `Bool`: `{true, false}`; `Nat`: `{0, 1, 2}` ∪ ground constants scraped from `in_i`/`out_i`/Zone-1 `L*`; `Int`: `{-1, 0, 1, 2}` ∪ scraped; `BV w`: `{0, 1, w-1, 2^(w-1), 2^w - 1}` (mod $2^w$) ∪ scraped. | `O_FUZZ`: `FAIL E_TEST [WIT WitList]` on first falsifying valid assignment (omitting `WIT` strictly when `S_vars` is empty and 0 `pi` binders were peeled); `OK` iff all valid assignments pass AND either exhaustive enumeration found `>= 1` valid assignment or sampling found `>= M_min` (`16`) valid assignments (never proves); `FAIL E_FUEL` if too few valid assignments satisfy preconditions (preventing vacuous `OK`). `O_SYNTH`: `RES <Code>` binding a **transparent** `@k` or closed `Lk : (Code A B)` (never inhabits `Prop`), or `FAIL E_FUEL` if no `<= 6`-node OE DAG solution is found within budget. |

---

## 6. Verified Worked Examples

*(All 9 examples below parse under Section 3's exact LL(2) EBNF, obey all canonical literal/width/escape rules, and type-check under Section 4's invariant `$` levels, term-local `^` De Bruijn indices, non-binding `->`, unconditional `IND` generalization, `Eq` discrimination/injectivity, granular `BACK`, diagnostic `BAN`, and type-matched `WIT` semantics.)*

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
BAN   @0 : (Code BV32 BV32) := (c_op band (c_var N0) (c_op bnot (c_op lshr (c_var N0) (c_const (bv BV32 <1F>))))) FAIL E_TEST WIT [ ^0 := (bv BV32 <80000000>) ; ]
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

### 6.2 Pure Kernel Deduction (`Or` Commutativity — Zero `^k` Shifting on `INTRO`)

```text
GOAL  ?0 : (pi Prop (pi Prop (-> (Or ^1 ^0) (Or ^0 ^1))))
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

### 6.3 Non-Vacuous `Int` State-Machine Invariant Proof (`->`, `INTRO`, De Bruijn Indices, & `O_SMT`)

```text
LEARN L0 : (StepRel Int) := (lam Int (lam Int (Eq _ ^0 (add ^1 (int N1)))))
OK
GOAL  ?0 : (Inv _ L0 (int N0) (lam Int (Le (int N0) ^0)))
OK
INTRO
OK    [ [ $0 : Int ; ] ?1 : (-> (Reach _ L0 (int N0) $0) (Le (int N0) $0)) ; ]
INTRO
OK    [ [ $1 : (Reach _ L0 (int N0) $0) ; ] ?2 : (Le (int N0) $0) ; ]
TRY   ?2 := ($1 (lam Int (Le (int N0) ^0)) ?3 ?4)
OK    [ [ ] ?3 : (Le (int N0) (int N0)) ; [ ] ?4 : (pi Int (pi Int (-> (Le (int N0) ^1) (-> (L0 ^1 ^0) (Le (int N0) ^0))))) ; ]
TRY   ?3 := decide
OK    [ [ $0 : Int ; $1 : (Reach _ L0 (int N0) $0) ; ] ?4 : (pi Int (pi Int (-> (Le (int N0) ^1) (-> (L0 ^1 ^0) (Le (int N0) ^0))))) ; ]
CALL  ?4 := O_SMT
OK
QED
OK
```

*(Note: Under v11, if the model proposed a buggy invariant in `?2` and called `O_SMT` on `?4`, Z3's `sat` model is emitted as `FAIL E_TEST WIT [ ^1 := ... ; ^0 := ... ; ]` despite `$1 : Reach ...` in context—never discarded as blind `E_UNSUP`.)*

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

### 6.5 Local Cut (`STEP @k : T := ?h`), Diagnostic Cut-Abort `BAN := _`, & Incremental `c_app`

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
BAN   @0 : (pi BV32 (Eq _ (L0 ^0) (bv BV32 N0))) := _ FAIL E_TEST WIT [ ^0 := (bv BV32 N0) ; ]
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

### 6.6 Pure Kernel `Nat` Induction + Diagnostic Tactic Rollback (`BAN ... FAIL E_UNIF`)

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
BAN   ?1 := IND $0 FAIL E_UNIF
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

### 6.7 Hypothesis Unfolding (`UNFOLD L0 $2` — Solving Example 6.6 Without Rollback)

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
UNFOLD L0
OK    [ [ ] ?4 : (Eq _ (add (succ $1) N0) (succ $1)) ; ]
UNFOLD L0 $2
OK    [ [ $3 : (Eq _ (add $1 N0) $1) ; ] ?5 : (Eq _ (add (succ $1) N0) (succ $1)) ; ]
RW    $3
OK    [ [ ] ?6 : (Eq _ (succ $1) (succ $1)) ; ]
TRY   ?6 := refl
OK
QED
OK
```

### 6.8 Cross-Width Bitvector Synthesis (`BV16` Byte-Swap + `BV32` Zero-Extend via `extract`, `concat`, `zext`)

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

### 6.9 Conditional Induction + `Eq` Discrimination & `List` `concat` Proof (v11 New Capabilities)

```text
GOAL  ?0 : (pi (List Nat) (pi (List Nat) (-> (Eq _ (concat ^1 ^0) (nil Nat)) (Eq _ ^1 (nil Nat)))))
OK
INTRO
OK    [ [ $0 : (List Nat) ; ] ?1 : (pi (List Nat) (-> (Eq _ (concat $0 ^0) (nil Nat)) (Eq _ $0 (nil Nat)))) ; ]
INTRO
OK    [ [ $1 : (List Nat) ; ] ?2 : (-> (Eq _ (concat $0 $1) (nil Nat)) (Eq _ $0 (nil Nat))) ; ]
INTRO
OK    [ [ $2 : (Eq _ (concat $0 $1) (nil Nat)) ; ] ?3 : (Eq _ $0 (nil Nat)) ; ]
IND   $0
OK    [ [ $3 : (Eq _ (concat (nil Nat) $1) (nil Nat)) ; ] ?4 : (Eq _ (nil Nat) (nil Nat)) ; [ $3 : Nat ; $4 : (List Nat) ; $5 : (-> (Eq _ (concat $4 $1) (nil Nat)) (Eq _ $4 (nil Nat))) ; $6 : (Eq _ (concat (cons $3 $4) $1) (nil Nat)) ; ] ?5 : (Eq _ (cons $3 $4) (nil Nat)) ; ]
TRY   ?4 := refl
OK    [ [ $0 : (List Nat) ; $1 : (List Nat) ; $2 : (Eq _ (concat $0 $1) (nil Nat)) ; $3 : Nat ; $4 : (List Nat) ; $5 : (-> (Eq _ (concat $4 $1) (nil Nat)) (Eq _ $4 (nil Nat))) ; $6 : (Eq _ (concat (cons $3 $4) $1) (nil Nat)) ; ] ?5 : (Eq _ (cons $3 $4) (nil Nat)) ; ]
IND   $6
OK
QED
OK
```

*(Trace note: `IND $0` generalizes `$2 : (Eq _ (concat $0 $1) (nil Nat))` unconditionally even though `$2` is absent from `Goal`, spawning `$6 : (Eq _ (concat (cons $3 $4) $1) (nil Nat))`. Then `IND $6` WHNF-normalizes `(concat (cons $3 $4) $1)` to `(cons $3 (concat $4 $1))`, detects the disjoint constructors `cons` vs. `nil`, and closes `?5` via pure kernel `subst`+`elim`+`absurd` in 1 step!)*

---

## 7. Practical v1.0 Blueprint (10M-Parameter Model + Rust Kernel)

| Component | Recommended Spec | Rationale |
| :--- | :--- | :--- |
| **Architecture** | 12-layer Llama-style decoder (RoPE, RMSNorm, SwiGLU), `d_model = 256`, `n_heads = 8`, `d_ff = 704`, tied 256-token embeddings (**~9.7M params**); optional ablation: 8L/`d_model = 320` (~10M) if wider residual stream improves symbolic pointer-chasing | Deeper-and-narrower outperforms shallow-and-wide on multi-step search; >99% of weights stay in transformer layers. |
| **Inference Harness** | **4K–8K context** with 3-zone manager (`<BOS> Z1 <Z2> Z2 <Z3> Z3`) + **LL(2) + lightweight scope/arity mask** (~120 LoC masking out-of-range `$k`/`^k`, invalid fresh vs. active `@k` and command-target vs. fresh-RHS `?h` per command position, non-canonical widths, `Type > N15`, and wrong `c_op`/`elim` arities) + consecutive non-mutating turn cap (`8`) & max episode turn cap (`64–128`) | Keeps context linear in search depth + lemmas; scope+arity masking eliminates almost all `E_TERM` waste; dual turn caps prevent both pre-mark spam loops and infinite `TRY`↔`BACK` thrashing. |
| **Phased Rust Kernel** | **Phase 1 — v1.0-alpha (~2,500–3,500 LoC, Track A vertical slice):** LL(2) parser/printer + bidirectional checker/NbE for `BV8`/`BV16`/`BV32`/`BV64` + `Code` + 3-zone `BACK`/`BAN`/`WIT` + `decide` + `O_FUZZ` + `O_SMT` FFI. Validate end-to-end 10M SFT + GRPO loop here first.<br>**Phase 2 — v1.0-full (~9,000–13,000 LoC incl. tests & fuzzer):** Adds arbitrary `BV 1..4096`, `Int` `ipos`/`ineg`, `List` (incl. `concat`), full CIC universes (`N0..N15`), `Eq` K-reduction, all 4 structural tactics (`INTRO`/`IND` incl. `Eq`/`RW`/`UNFOLD`), pure-`Prop` CaDiCaL/LRAT `O_SAT` reflection, minimal-subterm `UF` + CPS-hoisted quantified `O_SMT`, and DAG-preserving OE `O_SYNTH`. | Realistic LoC budget; de-risks the 10M RL + 3-zone search hypothesis in weeks on Track A before committing to full CIC tactics, LRAT reflection, and OE synthesis. |
| **Pre-RL Verification Gate** | **Two-tier differential fuzzer:** (1) 100K+ ground `EVAL == Z3` formulas (`w=1`, `zext`/`sext`/`extract`/`concat`, `let`, multi-output `c_app`, `run (ite ...)`, negative Euclidean `Int` `div`/`mod`, and `div`/`mod` by 0), AND (2) 20K+ **bounded-domain exhaustive quantified** formulas (`Bool`, `BV2`/`BV3`, `Nat ∈ {0..3}`, `Int ∈ {-2..2}`, nested `sig`, CPS-hoisted `c_app`, positive/negative polarities) asserting brute-force Rust truth evaluation matches Z3's `O_SMT` encoder + negative soundness/DoS suite (`ex`/`Or` large elim rejected, `Eq` K-reduction neutral on `N0 = N1` under `Bot`, NbE step cap / `> 8,192`-bit repeated-squaring cap / `> 2,048`-token `RES` cap trigger `E_FUEL`, `(Type N15)` sort overflow & non-canonical widths/`BV > 4096`/`arity > 64`/50K SMT nodes rejected, `Prop`-`Eq` and `pi Prop ...` rejected in `O_SMT`, contradictory unencoded context causes `O_SMT`/`O_SAT` `sat` → `E_TEST` (never `E_CONF`), benign unreferenced `List` does not block `E_CONF`, `CALL Lk := O_SMT` uses empty context, vacuous `O_FUZZ` → `E_FUEL` while flattened-`sig` equality-eliminated & exhaustive small finite domains pass, `RW` skips elided `_` and metadata slots, `IND $k` unconditionally generalizes dependent `Prop` hypotheses & handles `Eq` discrimination/injectivity, `cap` prunes oversized 1,024-hex leaves to `<= 64` tokens, solved vs. unsolved cut `BACK` emits `def` vs. `_`, mismatched-domain `WIT`s never leak across `BACK`, curried Case (b) `WIT`s attach cleanly, uncle-jumping `FOCUS` and non-closed `LEARN` rejected) | Mandatory before Stage-2 RL so tracked-axiom `O_SMT` (especially quantifier guards), DoS vectors, and kernel edge cases cannot be exploited for reward hacking. |
| **Stage 1: Synthetic Pretraining** | ~200M–500M tokens of procedural **mutation-boundary 3-zone segments**: split each trace into contiguous teacher-forced segments *only* when `BACK` or mid-branch `LEARN` mutates an earlier zone (`O(#mutations × L)` ≈ 3–5× instead of `O(T × L)` ≈ 40×). **Strict prefix-deduplicated loss masking:** apply `weight = 0` to (a) **all kernel-reply tokens (`OK`, `RES`, `FAIL`, `WIT`, `BAN`, `GoalItem`s) and framing tokens (`<BOS>`, `<Z2>`, `<Z3>`, `<PAD>`)**, (b) **all surviving pre-mutation Zone-3 command tokens already trained in an earlier segment** (preventing `(k+1)×` over-weighting of early boilerplate turns), AND (c) rolled-back `TRY`/`STEP`/tactic commands (`weight = 0` or `0.05`), keeping full loss (`1.0`) strictly on newly-seen surviving LLM commands, diagnostic calls (`O_FUZZ`/`EVAL`), recovery `BACK`s, and `QED`/`<EOS>`. Validate Track A and Track B independently before joint multi-domain training. | Preserves exact inference-time 3-zone alignment at ~10× lower FLOP cost, avoids wasting 9.7M capacity predicting oracle outputs, prevents early-turn gradient bias, and avoids reinforcing unforced mistakes before `BACK`. |
| **Stage 2: Self-Play RL (GRPO)** | Turn-level GRPO / AZR-style Proposer–Solver self-play verified by the kernel (`QED` + brevity/lemma-reuse bonus). **Domain-aware `O_SMT` reward shaping:** zero `O_SMT` penalty on opaque-`BV` leaf goals (where `O_SMT` is the sole v1.0 prover) and `UF` arithmetic side conditions, while penalizing or gating `O_SMT` on pure-`Nat`/`Prop` inductive splits so the model learns genuine induction instead of punting. **Sign-aware rollback credit assignment:** rollout buffer stores `(3-zone snapshot, sampled_cmd_tokens, action_role)` tuples across every `BACK`/mid-branch `LEARN` mutation; apply policy gradients **strictly to LLM command tokens** (never kernel replies):<br>• When **`advantage > 0`** (winning rollout): `weight = 1.0` on surviving commands, useful diagnostics (`O_FUZZ`/`EVAL`), and recovery `BACK`s (whose truncated suffix contains a `FAIL`); **`weight = 0`** on rolled-back `TRY`/`STEP`/tactic actions and unforced `BACK`s (never reinforcing initial mistakes or pointless rollbacks).<br>• When **`advantage < 0`** (failing rollout): `weight = 1.0` on rolled-back bad `TRY`/`STEP`/tactic actions, unforced `BACK`s, and failing tails (penalizing thrashing/bad guesses), while **`weight = 0`** on valid recovery `BACK`s whose truncated suffix contains a `FAIL` (so the model isn't discouraged from backtracking). | Keeps GRPO log-probs 100% on-policy across Zone-3 truncations while fixing both positive-advantage mistake reinforcement AND negative-advantage thrashing immunity. |
