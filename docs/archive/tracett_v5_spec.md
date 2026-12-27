# TraceTT v5 — Compact Reasoning Language Spec (v1.0 Kernel & 10M-Parameter Edition)

> **Target regime:** A **~10M-parameter** pure-reasoning transformer (12 layers, `d_model = 256–320`, 256-token 1-byte vocabulary including framing tokens) trained from scratch on synthetic search traces + verifiable RL, paired with a small deterministic Rust verification kernel and fast local classical oracles.
>
> **v1.0 Implementation Scope:**
> - **Built-in inductive & primitive suite** (`Bool`, `Nat`, `Int`, `BV`, `List`, `Vec`, `Code`, `Or`, `Eq`) with canonical 1-form constructors (`true`/`false`, `succ`, `ipos`/`ineg`, `nil`/`cons`, `inl`/`inr`, `refl`) — `DATA` and generic `ctor` are deferred to v2 so the kernel avoids general strict-positivity and GADT index-unification machinery.
> - **Phased Oracle Roadmap (Frozen 1-Byte Vocabulary):** All 8 oracle tokens are frozen in v1.0 so checkpoints stay forward-compatible. v1.0 ships with kernel-checked `decide` and `O_SAT` (LRAT-checked CaDiCaL, ~300 LoC), tracked-axiom `O_SMT` (Z3/cvc5 over `FType`, gated by differential fuzzing against `EVAL`), and untrusted `O_FUZZ`/`O_SYNTH`; `O_RING`, `O_LIA`, `O_AUTO`, and `O_SIMP` return `E_UNSUP` in strict v1.0 or run in tracked-axiom fallback mode until v1.1+ proof-producing certifiers land.
>
> **Key fixes from v4:**
> 1. **Context-levels (`$0..$15`) + term-local levels (`^0..^7`) + 5 framing tokens (`<PAD>` `<BOS>` `<EOS>` `<Z2>` `<Z3>`):** Eliminates binder-depth shifting against goal hypotheses, keeps closed subterms & `L*` lemmas shift-free, avoids De Bruijn index shifting across non-dependent `pi` arrows, and reserves framing/zone-boundary tokens explicitly inside the 256-token byte budget (243/256 used, 13 spare).
> 2. **Strict DFS `FOCUS`/`BACK` semantics + guaranteed linear-size `BAN`:** Prevents sibling-interleaving corruption (`FOCUS` may only leave an untouched hole), explicitly defines `mark(?h)` on refined holes and chronological stack truncation, and preserves DAG sharing inside `BAN` via `((lam T body) def)` beta-redexes to prevent exponential `@`-unfolding blowups.
> 3. **Complete symbolic ι-reduction rules, `vget` safety under `h : Bot`, & fuel-bounded NbE:** Specifies exact constructor reduction rules for every stdlib primitive (`add`..`eqb`, `len`..`slice`, `Vec`, `Code`), prevents Rust panics when `vget` runs in an impossible context (`h : Bot`), and enforces an NbE step budget during typechecking (`TRY`/`STEP`/`LEARN` → `E_FUEL`).
> 4. **Local cuts (`STEP @k : T := ?h`) & modular/incremental `Code` synthesis (`c_app`):** Adds local sub-lemma cuts inside open contexts without relaxing `LEARN` closedness, and introduces `(c_app f e)` so `Code` DAGs support top-down `?h` hole refinement and `@k`/`Lk` sub-program composition.
> 5. **Closed grammar/typing/spec loose ends:** Explicitly restricts legal `?h` positions, specifies higher-order/partial-application elaboration and `(run c x)` argument ordering, declares universe polymorphism for stdlib combinators, resolves `QED` axiom logging (out-of-band certificate metadata), replaces Example 6.3's vacuous `Nat` invariant with a real `Int` invariant, and documents LL(2) constrained decoding + `O(T × L)` 3-zone training costs.

---

## 1. Two-Layer Paradigm

1. **Object Layer — Sound Dependently Typed Functional Core (Flat SSA Form):**
   - A minimal Calculus of Inductive Constructions (`Prop : (Type N0) : (Type N1) : ...`) with **impredicative `Prop`**, definitional proof irrelevance in `Prop`, and **singleton elimination** from `Prop` into `Type`.
   - General recursion (`fix`) is quarantined inside the `Partial` monad so Turing-complete programs coexist with logically sound proofs.
   - Synthesizable/cost-bounded programs are represented as first-class quoted DAG ASTs (`Code A B`) with pure curried kernel-defined `run` (semantics), `cost` (operation count), and modular composition (`c_app`).
2. **Meta/Trace Layer — Transactional Dialogic Search Machine:**
   - The LLM emits atomic commands (`GOAL`, `FOCUS`, `STEP`, `TRY`, `EVAL`, `CALL`, `LEARN`, `BACK`, `QED`) and receives immediate deterministic kernel feedback (`OK`, `RES`, `FAIL`, `WIT`, `BAN`).
   - Every trace is simultaneously a compressed Chain-of-Thought, an interactive solver session, and a replayable proof script.

---

## 2. Token Inventory (243 tokens — fits in 1 byte / 256 slots)

With a 256-token vocabulary (including model framing & zone tokens), the tied embedding matrix of a 10M-parameter model (`d_model = 256–320`) costs only **~65K–82K parameters (<0.9% of total)**.

| Category | Count | Exact Tokens |
| :--- | :---: | :--- |
| **Model Framing & Zones** | 5 | `<PAD>` `<BOS>` `<EOS>` `<Z2>` `<Z3>` |
| **Delimiters** | 10 | `(` `)` `[` `]` `<` `>` `:` `:=` `;` `\n` |
| **LLM Trace Opcodes** | 10 | `GOAL` `FOCUS` `STEP` `TRY` `EVAL` `CALL` `LEARN` `BACK` `QED` `_` |
| **Kernel Replies & Errors** | 12 | `OK` `RES` `FAIL` `WIT` `BAN` `E_TYPE` `E_UNIF` `E_TERM` `E_TEST` `E_CONF` `E_FUEL` `E_UNSUP` |
| **Core Type & Term Primitives** | 25 | `Prop` `Type` `Partial` `ret` `bind` `fix` `lam` `pi` `sig` `ex` `pair` `fst` `snd` `elim` `Eq` `refl` `subst` `Bot` `absurd` `Top` `unit` `Bool` `true` `false` `ite` |
| **Fast 1-Token Addresses** | 72 | `@0..@15` (SSA slots), `$0..$15` (context levels), `^0..^7` (term-local levels), `?0..?15` (holes), `L0..L15` (closed lemmas) |
| **Small Ints & Escapes** | 38 | `N0..N15` (1-token `Nat` `0..15`), `0..9` `A..F` `-` (strictly inside `<...>`), `@+` `$+` `^+` `?+` `L+` |
| **Core Subtotal** | **172** | |
| **Stdlib & Oracles** | **71** | *(Specified in Section 5 below)* |
| **Total** | **243** | *(Leaves **13 spare slots** in 1 byte for v2 `DATA`, `ctor`, `Option`, `Rat`, `Map`, `Graph`, or domain packs)* |

*(Framing tokens `<PAD>`, `<BOS>`, `<EOS>`, `<Z2>`, `<Z3>` are harness-level sequence markers outside `Cmd`/`Reply` EBNF: a 3-zone input snapshot is formatted `<BOS> Zone1 <Z2> Zone2 <Z3> Zone3`, ending with `<EOS>` after `QED\nOK\n`.)*

---

## 3. Strictly LL(2) Formal Grammar

Command, reply, and `CallTail` parsing is LL(1); parenthesized `Term` forms require 2-token lookahead (`'('` + unique head token). Multi-digit literals are enclosed in `<...>`. No whitespace token or precedence table is required.

```ebnf
Trace         ::= Turn+
Turn          ::= Cmd '\n' Reply '\n'

(* --- LLM-emitted commands --- *)
Cmd           ::= 'GOAL'  Hole ':' Term                        (* initial goal ?0 ONLY; once per trace *)
                | 'FOCUS' Hole                                 (* switch focus to open hole (untouched only) *)
                | 'STEP'  Slot ':' Term ':=' Term              (* local let-binding OR local cut ':= ?h' *)
                | 'TRY'   Hole ':=' Term                       (* refine hole; push rollback frame *)
                | 'EVAL'  Term [ NatLit ]                      (* normalize/run in active hole ctx + fuel *)
                | 'CALL'  CallTail                             (* invoke classical oracle *)
                | 'LEARN' Lemma ':' Term ':=' Term             (* MUST be closed: no @i, $i, or ?h *)
                | 'BACK'  Hole                                 (* rollback Zone 3 stack to mark(Hole) *)
                | 'QED'                                        (* succeeds iff 0 open holes remain *)

CallTail      ::= Hole ':=' ProofOracle                        (* solve open hole ?h directly via oracle *)
                | (Slot | Lemma) ':=' NonFuzzOracle Term       (* bind oracle result to @k or closed Lk *)
                | '_' ':=' ( 'O_FUZZ' Term                     (* bare Hole ?h fuzzes ?h's goal Prop *)
                           | NonFuzzOracle Term )              (* discard result; check/print only *)

(* --- Kernel-emitted replies --- *)
Reply         ::= 'OK'   [ '[' GoalItem+ ']' ]                 (* spawned subgoals, each starting at $0 *)
                | 'RES'  Term
                | 'FAIL' ErrCode [ 'WIT' Term ]
                | 'BAN'  Hole ':=' Term [ 'WIT' Term ]         (* DAG-shared failed TRY + optional witness *)

GoalItem      ::= '[' (CtxVar ':' Term ';')* ']' Hole ':' Term ';'
ErrCode       ::= 'E_TYPE' | 'E_UNIF' | 'E_TERM' | 'E_TEST' | 'E_CONF' | 'E_FUEL' | 'E_UNSUP'

(* --- Core terms (prefix, strictly LL(2)) --- *)
Term          ::= Atom
                | '(' 'Type' NatLit ')'                        (* universe Type_n *)
                | '(' 'BV'   PosLit ')'                        (* fixed-width bitvector type, w >= 1 *)
                | '(' 'bv'   PosLit NatLit ')'                 (* bitvector literal, 0 <= val < 2^w *)
                | '(' 'int'  SignedLit ')'                     (* explicit Int literal *)
                | '(' 'nil'  Term ')'                          (* explicitly typed empty list (nil A) *)
                | '(' 'lam'  Term Term ')'                     (* binds next term-local level ^k : A *)
                | '(' 'pi'   Term Term ')'                     (* Π (^k : A). B *)
                | '(' 'sig'  Term Term ')'                     (* Σ (^k : A). B  in Type *)
                | '(' 'ex'   Term Term ')'                     (* ∃ (^k : A). P  in Prop *)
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
                | '(' 'c_const' ScalarLit ')'                  (* scalar ground FType literal *)
                | '(' 'c_let'   CodeExpr CodeExpr ')'          (* pushes e1 onto Δ for e2 *)
                | '(' 'c_op'    CodeOp CodeExpr+ ')'           (* first-order primitive or pair/fst/snd *)
                | '(' 'c_app'   Term CodeExpr ')'              (* compose Term:(Code T1 T2) on e:T1 *)

ScalarLit     ::= 'true' | 'false' | NatLit
                | '(' 'int' SignedLit ')' | '(' 'bv' PosLit NatLit ')'

Atom          ::= Slot | CtxVar | LocVar | Hole | Lemma | NatLit | StdSym
                | 'Prop' | 'Bot' | 'Top' | 'unit' | 'Bool' | 'true' | 'false'
                | 'refl' | 'decide'                            (* 0-arg checking atoms *)

(* Canonical integer literals: N0..N15 for 0..15; minimal uppercase hex >= 16 otherwise *)
NatLit        ::= 'N0' | PosLit
PosLit        ::= 'N1'..'N15' | '<' HexPos '>'                 (* strictly >= 1; <1>..<F> rejected *)
SignedLit     ::= NatLit | '<' '-' HexAnyPos '>'               (* negative ints: <-1>..<-F>, <-10>.. *)
HexPos        ::= HexNonZero HexDigit+                         (* >= 0x10 (at least 2 hex digits) *)
HexAnyPos     ::= HexNonZero HexDigit*                         (* >= 0x1  (used after '-' and '^+') *)
HexNonZero    ::= '1'..'9' | 'A'..'F'
HexDigit      ::= '0'..'9' | 'A'..'F'

Slot          ::= '@0'..'@15' | '@+' '<' HexPos '>'            (* canonical: >= <10> after @+ *)
CtxVar        ::= '$0'..'$15' | '$+' '<' HexPos '>'            (* canonical: >= <10> after $+ *)
LocVar        ::= '^0'..'^7'  | '^+' '<' HexAnyPos '>'         (* canonical: >= <8>  after ^+ *)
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

*(Canonical literal, escape, & DoS-cap rules enforced by parser: `0..15` MUST use `N0..N15` and `<0>`..`<F>` are rejected for `NatLit`; negative integers use `<-1>`..`<-F>`, `<-10>`..; no leading zeros anywhere; `@+`, `$+`, `?+`, `L+` require `>= <10>`, while `^+` requires `>= <8>`. To prevent RL OOM attacks, v1.0 caps `BV` width at `1 <= w <= 4096` and `HexPos`/`HexAnyPos` at `<= 1024` hex digits, returning `FAIL E_UNSUP` if exceeded.)*

**Exact `ErrCode` Contract:**
- `E_TYPE`: Type mismatch, ill-typed term, dangling `^k`/`$j`, forbidden `Prop`→`Type` elimination, or invalid literal (`bv` overflow).
- `E_UNIF`: Conversion/definitional equality failure (`refl` LHS ≢ RHS, or `TRY` term type fails to match hole goal, or nonlinear/dependent hole violation).
- `E_TERM`: Meta/trace protocol error (parse error, duplicate `GOAL`, illegal `?h` placement, `FOCUS` from touched hole, unknown/closed hole, invalid `BACK`, rebinding live `@k`, non-closed `LEARN`/`CALL Lk`, `QED` with open holes).
- `E_TEST`: Untrusted counterexample from `O_FUZZ` (accompanied by `WIT`).
- `E_CONF`: Formal refutation/counterexample (`O_SMT` `sat`, `O_SAT` satisfiable negation, `decide` evaluating to `false`).
- `E_FUEL`: Step/time budget exhausted (NbE typechecking in `TRY`/`STEP`/`LEARN`/`GOAL`, `EVAL`, `O_SIMP`, `O_AUTO`, `O_SYNTH`) or Z3 `unknown`.
- `E_UNSUP`: Term outside the called oracle's supported fragment (e.g., `List`/`Partial`/`Prop`-`Eq` passed to `O_SMT`, open `Partial` passed to `EVAL`, non-`Prop` hole passed to `O_FUZZ`, or v1.1+ oracle disabled in strict v1.0 mode).

---

## 4. Core Semantics & Soundness Invariants

### 4.1 Universe Rules, Impredicative `Prop`, and Singleton Elimination
- **Sort hierarchy:** `Prop : (Type N0)`, `(Type i) : (Type (i+1))` (no implicit cumulativity in v1; built-in combinators `Eq`, `cong`, `sym`, `trans`, `List`, `Vec`, `StepRel`, `Reach`, `Inv`, `Eqv` are **universe-polymorphic** in the kernel and instantiate their sort level automatically from type arguments).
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
- **Proof irrelevance, singleton elimination, & classical `Prop`:**
  - `Prop` has definitional proof irrelevance (`p1 ≡ p2 : P` whenever `P : Prop`).
  - Eliminating a `Prop` value into `Type` is permitted **only** for singleton/subsingleton types (`Bot` via `absurd`, `Top`, `And` via `fst`/`snd`, and `Eq` via `subst`/`elim`).
  - `fst`/`snd` are **forbidden on `ex`** (`E_TYPE`). Both `ex` and `Or` may be eliminated via `elim` **only when the motive returns `Prop`**. Because `Or` and `ex` cannot eliminate into `Type`, classical reasoning inside `Prop` (e.g., via `O_SAT` LRAT refutation or `O_SMT`) is 100% consistent with impredicative `Prop` and proof irrelevance (matching Lean 4).

### 4.2 Context Levels (`$`) + Term-Local Levels (`^`)
TraceTT v5 separates **goal-context hypotheses** from **term-local binders** (eliminating both De Bruijn-index shifting across non-dependent `pi` arrows and goal-depth coupling):
- **Context hypotheses (`$0..$(d-1)`):** Free variables from the focused hole's context header `[ $0 : T0 ; ... ; $(d-1) : T_(d-1) ; ]`. They **never shift** when entering `lam`/`pi`/`sig`/`ex` inside a term.
- **Term-local binders (`^0, ^1, ...`):** Every top-level `Term` in a command or `GoalItem` starts at `local_depth = 0`. Entering a `lam`/`pi`/`sig`/`ex` binds `^local_depth` and increments `local_depth` for its body (leaving earlier `^0..^(local_depth-1)` unchanged). Referencing `^k` with `k >= local_depth` returns `FAIL E_TYPE`.
- **Lossless internal bijection:** Internally in Rust, bound variables are stored as standard De Bruijn indices (`idx = local_depth - 1 - k` on parse; `k = local_depth - 1 - idx` on print). Sibling branches such as `(elim ... (lam $0 (inr ^0)) (lam $1 (inl ^0)))` both start cleanly at `^0`, and closed lemmas `L*` use only `^k` and require zero shifting on unfolding.
- **Subgoal opening:** When `TRY` places a fresh hole `?h` under `m` local binders `^0..^(m-1)`, those `m` binders are opened into the spawned `GoalItem`'s context as `$d..$(d+m-1)` (or compacted starting at `$0` if any outer hypotheses were eliminated), and `?h`'s goal type prints starting at `^0`.

### 4.3 Unambiguous Bidirectional Typing, Polymorphic `StdSym`, & Checking Atoms
- **Zero literal/overloading ambiguity:**
  - Every base literal synthesizes a unique type: `NatLit : Nat`, `(int SignedLit) : Int`, `(bv w v) : (BV w)`, `(nil A) : (List A)`, `true`/`false : Bool`, `unit : Top`.
- **Special forms vs. first-class `StdSym`s:**
  - Parenthesized special forms (`fst`, `snd`, `inl`, `inr`, `pair`, `ite`, `ret`, `bind`, `fix`, `nil`, `Eq`, `subst`, `absurd`, `elim`) are **not** `Atom`s; to pass one to a higher-order function like `map`, eta-wrap it (e.g., `(map (lam (sig Nat Nat) (fst ^0)) xs)`).
  - Overloaded/polymorphic `StdSym`s (`add..mod`, `ltb..eqb`, `band..ashr`, `cons`, `len`, `get`, `vget`, `set`, `map`, `fold`, `zip`, `slice`, `cong`, `sym`, `trans`, `run`, `cost`) elaborate cleanly in two modes:
    1. **Applied `(op a1 ... ak)`:** The carrier-bearing operand synthesizes first—`a1` for arithmetic/bitwise/order/`cons`/`get`/`vget`/`set`/`zip`/`slice`, `coll` (and `init` for `fold`) for `map`/`fold`, `eq` for `sym`/`trans`/`cong`, and `x` before `c` in 2-arg `(run c x)` synthesis mode when `c` is a `CodeExpr`. Partial application of a binary/ternary op (e.g., `(add N1)`) synthesizes `Nat -> Nat` once `a1` synthesizes `Nat`.
    2. **Bare `StdSym` in checking mode** (e.g., `(fold add N0 xs)` or `(map len xss)`): resolves directly from the expected function type. A bare overloaded `StdSym` in pure synthesis mode returns `FAIL E_TYPE`.
- **Explicitly checking-mode forms:** `pair`, `inl`, `inr`, `refl`, `decide`, and `CodeExpr` operate in checking mode. `(ite c t e)` checks `c : Bool`, propagates any expected type into both branches (or synthesizes `t` and checks `e` in inference mode). For `(elim motive scrutinee cases...)`, `scrutinee` synthesizes first to select the inductive type, `motive` synthesizes its target sort, and each case is checked against the instantiated `motive`.
- **Explicitly allowed `?h` hole positions:** A `Hole` `?h` is legal **ONLY** in: (1) command targets (`GOAL ?0`, `FOCUS ?h`, `BACK ?h`, `CALL ?h := ProofOracle`), (2) bare argument to `CALL _ := O_FUZZ ?h`, (3) the RHS of `TRY ?h := t`, or (4) the bare RHS of a local cut `STEP @k : T := ?h`. Any `?h` anywhere else (`EVAL`, `LEARN`, `CALL @k/Lk`, `GOAL` type, non-bare `STEP`) returns `FAIL E_TERM`.
- **`STEP Slot ':' Term ':=' Term` (transparent local binding & local cut):**
  - Rebinding an already-live `Slot` in scope returns `FAIL E_TERM`.
  - **Direct binding:** If RHS is hole-free, checks RHS against `T`, binds `Slot` as a transparent (δ-reducible) local let-binding in the active hole's scope, and replies `OK`.
  - **Local cut (`STEP @k : T := ?h`):** If RHS is a single fresh monotonic hole `?h`, registers a pending cut in the active hole `?p`, spawns and focuses `?h : T` (inheriting `?p`'s `$` context and live `@`-slots), and replies `OK [ [ ... ] ?h : T ; ]`. While `?h` is unsolved, `@k` is locked (unusable) and `FOCUS` cannot leave `?h`'s subtree (`BACK ?p` remains legal at any time to abort the cut). Once `?h`'s subtree closes, `@k` binds transparently to `?h`'s solved term in `?p` (and its future descendants) and focus returns to `?p`.
- **`refl` & `decide`:**
  - `refl` checks against `(Eq A lhs rhs)` and succeeds iff `lhs ≡ rhs` definitionally (within NbE fuel).
  - **`decide` & `EqType`:** Define `EqType` inductively as `Bool`, `Nat`, `Int`, `(BV w)`, `(List A)` and `(Vec A n)` for `A ∈ EqType`, and non-dependent `(sig A B)` for `A, B ∈ EqType` (excluding `Prop`, `Type`, `pi`, `Partial`, and `Code`). Both `eqb` and `decide` are restricted to `EqType`: `decide` checks against `P : Prop` and succeeds iff `P` is a quantifier-free combination (`And`, `Or`, `Not`, `Iff`, `Top`, `Bot`) of ground comparisons (`Eq`, `Lt`, `Le`, `sLt`, `sLe`) over `EqType` (where `Eq (Vec A n) u v` compares `fst` via proof irrelevance, and concrete `run`/`cost` applications reduce to `FType`/`Nat`) that evaluates to `true` (`false` returns `FAIL E_CONF`).

### 4.4 Trace Lifecycle, Tree-Scoped `@`-Slots, Strict DFS `BACK`, & Linear-Size `BAN`
- **Single root `GOAL`:** Optional closed `LEARN` problem definitions may precede a single `GOAL ?0 : T` in Zone 1. Issuing a second `GOAL` returns `FAIL E_TERM`.
- **Tree-scoped `@`-slots:** A `STEP @k` or `CALL @k` runs in the focused hole `?h`'s context and stays visible to `?h` and all descendant subgoals spawned by `TRY ?h` until `?h`'s entire subtree closes or rolls back. Kernel `OK [ ... ]` goal headers print `@k` instead of unfolding large terms.
- **Strict closedness of `LEARN` & `CALL Lk`:** Both `LEARN Lk : T := pf` and `CALL Lk := Oracle P` MUST contain **zero `$i`, zero `@i`, and zero `?h`** (checked in empty context `∅`; only `^k` local binders allowed; else `FAIL E_TERM`) and append permanently to Zone 2.
- **Linear fresh holes & witness-first discipline:** Every `?k` introduced in `TRY ?h := t` (or `STEP @k : T := ?h`) MUST be fresh, appear **at most once** in `t`, and follow monotonic allocation (`?next`, `?next+1`, ...). A `TRY` may NOT place a new hole `?k` in a position upon which a sibling hole's type depends (e.g., first component of `sig`/`ex` or a type argument used by another hole; else `FAIL E_UNIF`).
- **Strict DFS `FOCUS` & chronological stack-mark `BACK`:**
  - After `GOAL ?0`, `TRY`, or `STEP @k : T := ?h`, focus defaults to the first newly spawned open hole (or the next remaining open hole in DFS pre-order when a hole closes).
  - **`FOCUS ?h` guard:** Switching focus away from the current hole `?cur` is permitted **ONLY if `?cur` is untouched** (no uncommitted scratch turns on `?cur` yet; else `FAIL E_TERM`). This guarantees sibling branches never interleave uncommitted scratch turns on Zone 3.
  - **`mark(?h)` lifecycle:** Every hole `?h` (whether open with scratch turns, refined with descendants, or solved while still on the active Zone-3 stack) records `mark(?h)`: the Zone-3 stack index of the **first turn touching `?h`** (`STEP`/`CALL @k` while focused on `?h`, or `TRY ?h` / `CALL ?h` itself) since `?h` was spawned or last rolled back.
  - **`BACK ?h` semantics:** Requires `mark(?h)` to be active on Zone 3 (else `FAIL E_TERM`). Truncates Zone 3 **strictly back to `mark(?h)`**, rolling back all turns chronologically after `mark(?h)`—including `?h`'s pre-`TRY` scratch `@`-slots, `TRY ?h`, any child holes/cuts, any descendant `BAN`s, and any chronologically later sibling turns.
  - **Linear-size, DAG-shared `BAN`:** If `TRY ?h := t` was in the truncated suffix, the kernel constructs `compact(t)` by resolving `@`-slots from `?h`'s discarded pre-`TRY` scratch (ancestor `@`-slots from `?p` remain live in `?p`'s frame and stay unexpanded) **without exponential tree unfolding**: any scratch `@`-slot referenced once is inlined; any scratch `@`-slot referenced ≥2 times (of any type `T`, including `Code A B`) is bound once via an outer beta-redex `((lam T <body>) <def>)` (shifting any existing `^k` inside `<body>` capture-avoidingly via internal De Bruijn indices). It then replies with and appends `BAN ?h := compact(t) [WIT w]` (attaching `WIT w` only from a `FAIL E_TEST`/`E_CONF` targeting `?h` or a direct descendant) to `?h`'s parent frame (Zone 2 for root `?0`; `?p`'s Zone-3 frame for a child `?h` spawned by `?p`). If only scratch turns were truncated (no `TRY ?h`), it replies `OK` with no `BAN`.
- **3-Zone Context Layout:**
  - **Zone 1 (`<BOS> ...`, static, permanently KV-cached):** Problem specs (`L0..`) and initial `GOAL ?0`.
  - **Zone 2 (`<Z2> ...`, monotonic, append-only):** Closed `LEARN`/`CALL Lk` lemmas + root `BAN ?0` fingerprints.
  - **Zone 3 (`<Z3> ...`, stack, prefix-truncated on `BACK`):** Live `TRY`/`FOCUS`/`STEP`/`CALL` turns + child `BAN`s on the active branch.
  - *Pretraining alignment:* Mid-branch `LEARN`/`CALL Lk` relocates into Zone 2; Stage-1 pretraining & Stage-2 RL MUST condition each `Cmd` on the exact post-rewrite 3-zone snapshot.

### 4.5 Sound, Modular `Code`, `run`, `cost`, and `c_app`
- **First-order value types (`FType`):** `Bool`, `Nat`, `Int`, `(BV w)` (`w >= 1`), and non-dependent product `(sig A B)` where `A, B ∈ FType` (`B` does not mention `^0`).
- **`Code A B` typing judgment (`Γ; Δ ⊢ e ⇒ T` / `Γ; Δ ⊢ e ⇐ T`):**
  - Checking a `CodeExpr` `e` against `(Code A B)` requires `A, B ∈ FType`, initializes `Δ = [A]`, and checks `Γ; Δ ⊢ e ⇐ B`:
    - `(c_var k)`: requires `k < len(Δ)` (unbounded `NatLit`); synthesizes `Δ[k]`.
    - `(c_const v)`: requires `v` to be a **scalar** ground `FType` literal (`Bool`, `Nat`, `Int`, `(BV w)`); synthesizes its type (build constant pairs via `(c_op pair ...)`).
    - `(c_let e1 e2)`: synthesizes `e1 ⇒ T1`, extends `Δ' = Δ ++ [T1]`, checks/synthesizes `e2` under `Δ'`.
    - `(c_app f e)`: modular composition of an object-layer `Term` `f : (Code T1 T2)` (which may be `@k`, `Lk`, a `CodeExpr`, or a fresh hole `?h` in checking mode!) applied to `e : T1`:
      - **Synthesis mode** (when `f` synthesizes `(Code T1 T2)`): checks `e ⇐ T1` and synthesizes `T2`.
      - **Checking mode** (when `f` is a hole `?h` or checking-only term against expected `T2`): synthesizes `e ⇒ T1` and checks `f ⇐ (Code T1 T2)`.
    - `CodeOp` arities: **unary** (`bnot`, `fst`, `snd`), **binary** (`add`, `sub`, `mul`, `div`, `mod`, `ltb`, `leb`, `sltb`, `sleb`, `eqb`, `band`, `bor`, `bxor`, `shl`, `lshr`, `ashr`, `pair`), **ternary** (`ite`).
    - `(c_op pair e1 e2)`: in checking mode against `(sig T1 T2)`, checks `e1 ⇐ T1` and `e2 ⇐ T2` (allowing holes in both halves); in synthesis mode, synthesizes `e1 ⇒ T1`, `e2 ⇒ T2`, and `(sig T1 T2)`.
    - `(c_op fst e)` / `(c_op snd e)`: synthesize `e ⇒ (sig T1 T2)` and project `T1` / `T2`.
    - `(c_op ite c t f)`: checks `c ⇐ Bool`; in checking mode against `T`, checks `t ⇐ T` and `f ⇐ T`; in synthesis mode, synthesizes `t ⇒ T` and checks `f ⇐ T`.
    - **Same-carrier `CodeOp`s (`add..mod`, `band..ashr`):** In checking mode against `T ∈ FType`, propagate `T` into all operands (so checking-only `(c_app ?h ...)` works in *any* operand position!). In synthesis mode, synthesize carrier `T` from the first synthesizing operand (left-to-right) and check remaining operands against `T`.
    - **Comparison `CodeOp`s (`ltb`, `leb`, `sltb`, `sleb`, `eqb`):** Result is `Bool`; synthesize carrier `T` from `e1` (or fallback `e2` if `e1` is checking-only) and check the other operand against `T`.
- **Curried `run` and syntactic `cost`:**
  - `run : Π {A B : FType}, (Code A B) -> A -> B` evaluates `e` in `env = [x]`, with `run (c_app f e) x ≡ run f (eval_code e [x])`.
  - `cost : Π {A B : FType}, (Code A B) -> Nat` structurally counts non-plumbing `c_op` nodes (excluding zero-cost `pair`/`fst`/`snd`, `c_let`, and `c_app` plumbing, while recursively summing `cost f + cost e` on `c_app`).

### 4.6 Built-in Inductives, Exact `elim` Rules, `Partial`, and `EVAL`
- **Exact `(elim motive scrutinee cases...)` signatures:**
  - `Bool` (`motive : Bool -> s`, 2 cases): `c_true : motive true`, `c_false : motive false`.
  - `Nat` (`motive : Nat -> s`, 2 cases): `c_zero : motive N0`, `c_succ : Π n:Nat, motive n -> motive (succ n)`.
  - `Int` (`motive : Int -> s`, 2 cases): `c_pos : Π n:Nat, motive (ipos n)`, `c_neg : Π n:Nat, motive (ineg n)`. Backed by `BigInt`: `(int n)` (`n >= 0`) parses to `(ipos n)` and `(int <-k>)` (`k >= 1`) parses to `(ineg (k - 1))`.
  - `List A` (`motive : List A -> s`, 2 cases): `c_nil : motive (nil A)`, `c_cons : Π h:A, Π t:List A, motive t -> motive (cons h t)`.
  - `Or P Q` (**`motive : Or P Q -> Prop` ONLY**, 2 cases): `c_inl : Π p:P, motive (inl p)`, `c_inr : Π q:Q, motive (inr q)`.
  - `ex A P` (**`motive : ex A P -> Prop` ONLY**, 1 case): `c_ex : Π a:A, Π p:P a, motive (pair a p)`.
  - `Eq A x y` (`motive : Π y:A, Eq A x y -> s`, 1 case, into `Prop` or `Type`): `c_refl : motive x refl`. Shorthand `(subst P eq pf)` takes `P : A -> s`, `eq : (Eq A x y)`, `pf : (P x)` → `(P y)` (left-to-right).
- **Refinement `Vec` & opaque `BV`:**
  - `BV w` (`w >= 1`) is backed by `BigUint mod 2^w`, opaque to `elim` (reasoned about via `decide`, `O_RING`, `O_SMT`).
  - `Vec A n` is transparently defined as `(sig (List A) (Eq Nat (len ^0) n))`.
- **`Partial`, fuel-bounded NbE, & `EVAL`:**
  - `(ret x) : (Partial A)`, `(bind m f) : (Partial B)`, `(fix A B f) : (pi A (Partial B))`. There is **no** `runPartial` in the object logic.
  - **Fuel-bounded NbE in typechecking:** Definitional equality (`≡`) performs β/δ/η/ι reduction and `Prop` proof irrelevance while keeping **`fix` strictly opaque/neutral**. To prevent `BigUint`/`Nat`-`elim` DoS during RL, NbE enforces a step cap (default `50,000` reductions), returning `FAIL E_FUEL` if exceeded.
  - `EVAL t [fuel]` (default fuel `10,000`) normalizes pure terms via NbE in the active hole's context (`RES <val>`), or executes **closed ground `(Partial A)`** terms up to `fuel` returning type-preserving `RES (ret <val>)` (else `FAIL E_FUEL` / `E_UNSUP`).

### 4.7 Exact Symbolic ι-Reduction Rules (NbE Contract)
To guarantee inductive proofs over `Nat`/`List`/`Vec` never get stuck and the Rust kernel never panics in inconsistent contexts (note: any positive `PosLit k >= 1` matches `succ (k - 1)` during ι-reduction and `Nat` `elim`, and `(int n)` / `(int <-k>)` are canonical sugar for `(ipos n)` / `(ineg (k - 1))` so `(Eq Int (int <-1>) (ineg N0))` holds by `refl`):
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
| `Int` `div`, `mod` | **Euclidean** (`0 <= mod x y < |y|` for `y ≠ 0`); `div x 0 = 0`, `mod x 0 = x` | `(ite (= y 0) 0 (div x y))` / `(ite (= y 0) x (mod x y))` |
| `Nat` `div`, `mod` | `div x 0 = 0`, `mod x 0 = x` | Same explicit zero-guard over `Int >= 0` |
| `BV w` (`w >= 1`) `div`, `mod` | Unsigned; `div x 0 = 0`, `mod x 0 = x` | Explicit zero-guard (SMT `bvudiv x 0` is `~0`, **NOT** `0`!) |
| `BV w` `shl`/`lshr`/`ashr` | `(op x k)` with **`k : (BV w)`**; `k >= w` yields `0` (`shl`/`lshr`) or sign-fill (`ashr`) | Direct `bvshl` / `bvlshr` / `bvashr` (native SMT-LIB2) |
| `BV w` comparisons | `Lt`/`Le`/`ltb`/`leb` = **unsigned**; `sLt`/`sLe`/`sltb`/`sleb` = **signed** (two's complement) | `bvult`/`bvule` and `bvslt`/`bvsle` |
| `FType` non-dep `sig` | `(sig T1 T2)` (`T1, T2 ∈ FType`) | Flatten/uncurry into scalar SMT variables; `fst`/`snd` reduce at encode time; `Eq` splits componentwise |
| `Code` `c_let` & `c_app` | Local DAG binding / sub-`Code` call | Direct SMT-LIB2 `(let ((v_k <enc e1>)) <enc e2>)` for `c_let` and non-recursive `(define-fun ...)` per shared `c_app` target (strictly linear encoding even for nested `c_app` DAGs) |

- **Strict SMT-encodable fragment (non-empty `FType` invariant):** Before invoking Z3/cvc5, the kernel unfolds transparent `@`-slots, closed `L*` definitions, `Eqv`, and concrete `run`/`cost`/`c_app` applications. The resulting formula MUST use **only** first-order `FType` values (`Bool`, `Nat`, `Int`, concrete-width `BV w` with `1 <= w <= 4096`, and flattened non-dependent `FType` `sig` products)—every `FType` is strictly inhabited, preserving SMT-LIB2's non-empty-sort soundness invariant. `Eq` is permitted **ONLY** at `FType` (NEVER `Eq` on `Prop`, `Type`, `pi`, dependent `sig`, `List`, `Vec`, or `Code`). Unused higher-order local hypotheses (such as `Reach ...`) are filtered out; any *referenced* unsupported term returns `FAIL E_UNSUP`—never approximate.
- **Strict status & out-of-band axiom certificate:** `O_SMT` returns `OK` **iff** the negated goal yields `unsat` (`sat` → `FAIL E_CONF WIT <model>`; `unknown`/timeout → `FAIL E_FUEL`). On `QED`, the token reply is plain `OK` (keeping Section 3's `Reply` grammar minimal), while the kernel emits the full transitive set of tracked `O_SMT` axioms **out-of-band** in the host verification certificate/log for RL reward shaping and auditability.
- **Mandatory pre-RL gate:** Run a continuous **differential fuzzer** on 100K+ random ground formulas (heavily weighted toward `0`, `1`, `INT_MIN`, `INT_MAX`, `k >= w`, negative `Int`, `ipos`/`ineg`, `c_app`, and `div`/`mod` by `0`) asserting `EVAL(f) == Z3(f)` before enabling Stage-2 RL.

---

## 5. Standard Library & Oracles (71 tokens)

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

### 5.2 Numbers & Bitvectors (28 tokens)
| Token | Signature / Form | Semantics |
| :--- | :--- | :--- |
| `Nat`, `succ` | `: (Type N0)`, `Nat -> Nat` | Arbitrary-precision $\mathbb{N}$ (`BigUint`) and canonical successor. |
| `Int`, `int`, `ipos`, `ineg` | `: (Type N0)` | Arbitrary-precision $\mathbb{Z}$ (`BigInt`), explicit literal `(int SignedLit)`, and `elim` constructors `+n` / `-(n+1)`. |
| `BV`, `bv` | `(BV PosLit)`, `(bv PosLit NatLit)` | Concrete positive-width `w`-bit word (`1 <= w <= 4096`) and literal (`0 <= val < 2^w`). |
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
| `nil`, `cons`, `len` | `(nil A)`, `(cons h t)`, `(len xs)` | Explicitly typed empty list, prepend, and length (`: Nat`; unwraps `fst` on `Vec`). |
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
| `Reach` | `(Reach S R s0 s) : Prop` | Transparent impredicative closure: `(pi (pi S Prop) (pi (^0 s0) (pi (pi S (pi S (pi (^0 ^2) (pi (R ^2 ^3) (^0 ^3))))) (^0 s))))`. |
| `Inv` | `(Inv S R s0 P) : Prop` | Transparently `(pi S (pi (Reach S R s0 ^0) (P ^0)))`. |
| `Eqv` | `(Eqv A B f g) : Prop` | Transparently `(pi A (Eq B (f ^0) (g ^0)))` (pointwise functional equivalence). |

*(Transparent macros `StepRel`, `Reach`, `Inv`, `Eqv`, and `Vec` above are shown at `local_depth = 0`; when expanded under enclosing binders, the kernel shifts bound De Bruijn indices capture-avoidingly.)*

### 5.5 Classical Oracles (`CALL`, 8 tokens — Phased v1.0 / v1.1+ Roadmap)

| Tier | Oracles | v1.0 Status & Fragment | Reply & Binding Semantics |
| :--- | :--- | :--- | :--- |
| **A (v1.0 Kernel-Checked)** | `O_SAT` | **v1.0 native (~300 LoC):** Propositional/`Bool` CNF via CaDiCaL + in-kernel LRAT proof verifier. Forms: `CALL ?h := O_SAT`, `CALL @k/Lk/_ := O_SAT P`. | Verifies LRAT proof in kernel; closes `?h` or binds `@k/Lk : P`, else `FAIL E_CONF WIT ...` / `E_UNSUP` / `E_FUEL`. |
| **A (v1.1+ Certifiers)** | `O_RING`, `O_LIA`, `O_AUTO`, `O_SIMP` | **Token-frozen for v1.0:** `O_RING` (poly eqs on `Int`/`BV`), `O_LIA` (linear `Nat`/`Int`), `O_AUTO` (FO congruence + `L*`), `O_SIMP` (`CALL @k/Lk/_ := O_SIMP t` → `RES t'`, binds `Eq A t t'`). In v1.0, either return `E_UNSUP` (strict mode) or delegate `O_RING`/`O_LIA` to tracked-axiom `O_SMT` until v1.1+ proof-producing certifiers land. | Kernel-checked certificate in v1.1+ (or tracked-axiom fallback in v1.0); never silently trusted without logging. |
| **B (v1.0 Tracked SMT)** | `O_SMT` | **v1.0 native:** Section 4.8 `FType` fragment via Z3/cvc5. Forms: `CALL ?h := O_SMT`, `CALL @k/Lk/_ := O_SMT P`. | Closes `?h` or binds target `: P` + logs tracked axiom out-of-band iff negated goal is `unsat` (else `E_CONF`/`E_FUEL`/`E_UNSUP`). |
| **C (v1.0 Untrusted)** | `O_FUZZ`, `O_SYNTH` | **v1.0 native:** `CALL _ := O_FUZZ Term` (bare `?h` fuzzes `?h`'s `Prop` goal); `CALL @k/Lk/_ := O_SYNTH spec` (`<= 6` AST nodes over `(lam (Code A B) P)` where `P` unfolds to a conjunction of ground `(Eq B (run ^0 in_i) out_i)` plus optional `(Lt/Le (cost ^0) bound)`). | `O_FUZZ`: `OK` (proves nothing) or `FAIL E_TEST WIT <val>`. `O_SYNTH`: `RES <Code>` binding `@k` or closed `Lk : (Code A B)` (never inhabits `Prop`). |

---

## 6. Verified Worked Examples

*(All 5 examples below parse under Section 3's exact LL(2) EBNF, obey all canonical literal/escape rules, and type-check under Section 4's context-level `$` + term-local-level `^` semantics.)*

### 6.1 Signed 32-Bit Branchless ReLU Synthesis (Tree-Scoped `@`, `O_FUZZ`, `BACK`/`BAN`, & `O_SMT`)

```text
LEARN L0 : (pi (BV <20>) (BV <20>)) := (lam (BV <20>) (ite (sltb ^0 (bv <20> N0)) (bv <20> N0) ^0))
OK
GOAL  ?0 : (sig (Code (BV <20>) (BV <20>)) (And (Eqv (BV <20>) (BV <20>) (run ^0) L0) (Lt (cost ^0) N4)))
OK
STEP  @0 : (Code (BV <20>) (BV <20>)) := (c_op band (c_var N0) (c_op bnot (c_op lshr (c_var N0) (c_const (bv <20> <1F>)))))
OK
TRY   ?0 := (pair @0 (pair ?1 ?2))
OK    [ [ ] ?1 : (Eqv (BV <20>) (BV <20>) (run @0) L0) ; [ ] ?2 : (Lt (cost @0) N4) ; ]
CALL  _ := O_FUZZ ?1
FAIL  E_TEST WIT (bv <20> <80000000>)
BACK  ?0
BAN   ?0 := (pair (c_op band (c_var N0) (c_op bnot (c_op lshr (c_var N0) (c_const (bv <20> <1F>))))) (pair ?1 ?2)) WIT (bv <20> <80000000>)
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

### 6.2 Pure Kernel Deduction (`Or` Commutativity — Context `$` vs. Term-Local `^0`)

Notice both `elim` branches use `^0` cleanly regardless of outer context depth (`$0, $1, $2`):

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

### 6.3 Non-Vacuous `Int` State-Machine Invariant Proof via Impredicative `Reach`/`Inv`

Proves that an `Int` counter starting at `0` and stepping by `s -> s + 1` stays non-negative (`Le (int N0) s`). Unlike `Nat`, this genuinely depends on the transition relation `L0`. Introducing the context binders in `?0` first lets the invariant `(lam Int (Le (int N0) ^0))` stay **token-for-token identical** in `GOAL` and `TRY ?1` (zero depth shifting against `$0, $1`):

```text
LEARN L0 : (StepRel Int) := (lam Int (lam Int (Eq Int ^1 (add ^0 (int N1)))))
OK
GOAL  ?0 : (Inv Int L0 (int N0) (lam Int (Le (int N0) ^0)))
OK
TRY   ?0 := (lam Int (lam (Reach Int L0 (int N0) ^0) ?1))
OK    [ [ $0 : Int ; $1 : (Reach Int L0 (int N0) $0) ; ] ?1 : (Le (int N0) $0) ; ]
TRY   ?1 := ($1 (lam Int (Le (int N0) ^0)) ?2 ?3)
OK    [ [ $0 : Int ; $1 : (Reach Int L0 (int N0) $0) ; ] ?2 : (Le (int N0) (int N0)) ; [ $0 : Int ; $1 : (Reach Int L0 (int N0) $0) ; ] ?3 : (pi Int (pi Int (pi (Le (int N0) ^0) (pi (L0 ^0 ^1) (Le (int N0) ^1))))) ; ]
TRY   ?2 := decide
OK
CALL  ?3 := O_SMT
OK
QED
OK
```

### 6.4 Multi-Argument `Code` DAG with `c_let` Sharing (`(x + y)^2` in Cost 2)

```text
LEARN L0 : (pi (sig (BV <20>) (BV <20>)) (BV <20>)) := (lam (sig (BV <20>) (BV <20>)) (mul (add (fst ^0) (snd ^0)) (add (fst ^0) (snd ^0))))
OK
GOAL  ?0 : (sig (Code (sig (BV <20>) (BV <20>)) (BV <20>)) (And (Eqv (sig (BV <20>) (BV <20>)) (BV <20>) (run ^0) L0) (Lt (cost ^0) N3)))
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

### 6.5 Local Cut (`STEP @k : T := ?h`) & Incremental `Code` Refinement (`c_app`)

Synthesizes a 32-bit `Code` program incrementally via `c_app` inside a local cut `STEP @0 : ... := ?1`, building `@0` piece-by-piece before refining `?0`:

```text
LEARN L0 : (pi (BV <20>) (BV <20>)) := (lam (BV <20>) (add (mul ^0 (bv <20> N2)) (bv <20> N1)))
OK
GOAL  ?0 : (sig (Code (BV <20>) (BV <20>)) (And (Eqv (BV <20>) (BV <20>) (run ^0) L0) (Lt (cost ^0) N3)))
OK
STEP  @0 : (Code (BV <20>) (BV <20>)) := ?1
OK    [ [ ] ?1 : (Code (BV <20>) (BV <20>)) ; ]
TRY   ?1 := (c_op add (c_app ?2 (c_var N0)) (c_const (bv <20> N1)))
OK    [ [ ] ?2 : (Code (BV <20>) (BV <20>)) ; ]
TRY   ?2 := (c_op shl (c_var N0) (c_const (bv <20> N1)))
OK
TRY   ?0 := (pair @0 (pair ?3 ?4))
OK    [ [ ] ?3 : (Eqv (BV <20>) (BV <20>) (run @0) L0) ; [ ] ?4 : (Lt (cost @0) N3) ; ]
CALL  ?3 := O_SMT
OK
TRY   ?4 := decide
OK
QED
OK
```

---

## 7. Practical v1.0 Blueprint (10M-Parameter Model + Rust Kernel)

| Component | Recommended v1.0 Spec | Rationale |
| :--- | :--- | :--- |
| **Architecture** | 12-layer Llama-style decoder (RoPE, RMSNorm, SwiGLU), `d_model = 256`, `n_heads = 8`, `d_ff = 704`, tied 256-token embeddings (**~9.7M params**) | Deeper-and-narrower outperforms shallow-and-wide on multi-step symbolic search; >99% of weights stay in transformer layers. |
| **Inference Harness** | **4K–8K context** with 3-zone manager (`<BOS> Z1 <Z2> Z2 <Z3> Z3`) + **LL(2) grammar-masked constrained decoding** | Keeps context linear in search depth + lemmas; LL(2) token masking eliminates `E_TERM` syntax/paren errors at inference & RL time for near-zero cost. |
| **v1.0 Kernel (Rust)** | **~2,500–3,500 LoC:** bidirectional checker + fuel-bounded NbE + canonical built-ins + `decide` + CaDiCaL/LRAT `O_SAT` (~300 LoC) + Z3/cvc5 `O_SMT` FFI + `O_FUZZ`/`O_SYNTH` | Realistic v1.0 scope; v1.1+ adds kernel-checked `O_LIA`/`O_RING`/`O_AUTO`/`O_SIMP` (+6K–10K LoC) with zero language or tokenizer changes. |
| **Pre-RL Verification Gate** | Differential fuzzer (`EVAL` vs. `O_SMT` on 100K+ edge-case expressions) + negative soundness suite (`ex`/`Or` large elim rejected, `vget` neutral under `h : Bot`, NbE fuel cap triggers `E_FUEL`, `BV N0` / `BV > 4096` rejected, `Prop`-`Eq` rejected in `O_SMT`, non-closed `LEARN` and illegal `?h` positions rejected) | Mandatory before Stage-2 RL so tracked-axiom `O_SMT` and kernel edge cases cannot be exploited for reward hacking. |
| **Stage 1: Synthetic Pretraining** | ~200M–500M tokens of procedural **3-zone post-rewrite snapshots** (`TRY`/`FAIL`/`BACK`/`BAN`/`LEARN`/`STEP := ?h`/`c_app`). Note: because `BACK`/`LEARN` mutate earlier zones, turn-level snapshot training is `O(T × L)` vs. `O(L)` unless using prefix-tree / shared-KV batching—budget FLOPs accordingly. | Aligns pretraining distribution with inference-time Zone-3 truncation and Zone-2 promotion. |
| **Stage 2: Self-Play RL** | Turn-level GRPO / AZR-style Proposer–Solver self-play verified by the kernel (`QED` + brevity/lemma-reuse bonus, **small penalty per out-of-band tracked `O_SMT` axiom**, and mandatory non-`FType` tasks like `List`/`Nat` induction + `Code` synthesis so the model cannot lazily spam `O_SMT`). | Pushes the 10M model beyond generator heuristics while preventing `O_SMT` laziness and preserving hard kernel soundness. |
