# TraceTT v3 — Compact Reasoning Language Spec (v1 Kernel & 10M-Parameter Edition)

> **Target regime:** A **~10M-parameter** pure-reasoning transformer (12 layers, `d_model = 256–320`, 256-token 1-byte vocabulary) trained from scratch on synthetic search traces + verifiable RL, paired with a small deterministic Rust/OCaml verification kernel and fast local classical oracles.
>
> **v1 Implementation Scope:**
> - **Built-in inductive & primitive suite** (`Bool`, `Nat`, `Int`, `BV`, `List`, `Vec`, `Code`, `Or`, `Eq`) — `DATA` declarations are deferred to v2 so the kernel avoids general strict-positivity / GADT index-unification machinery.
> - **`O_SMT` in tracked-axiom mode** — trusts Z3/cvc5 `unsat` replies while keeping the rest of the kernel strict, logging every SMT axiom used per proof, and enforcing a strict SMT-LIB2 translation contract (plus differential fuzzing against kernel `EVAL`).
>
> **Key fixes from v2:**
> 1. **Sound `Prop` elimination (singleton elimination):** Forbids large elimination of `ex` and `Or` into `Type` (removing `fst`/`snd` on `ex`), preventing proof-irrelevance inconsistency.
> 2. **Explicit hole focus (`FOCUS`) + scoped `@`-slots:** Eliminates ambiguity when multiple subgoals have different local binder contexts; closing or rolling back a hole pops its local `@`-slots cleanly and resets slot indices.
> 3. **Honest De Bruijn level semantics:** Documents that levels are shift-free on *weakening*, while spawned `GoalItem` contexts normalize to `$0` and closed `L*` terms shift internally on unfolding.
> 4. **Explicitly typed `STEP` + 0-arg `decide`/`refl`:** Eliminates bidirectional type-synthesis ambiguity (`c_var`, `nil`, `pair`, overloaded arithmetic) and cuts redundant proposition repetition in half.
> 5. **Complete v1 token set & `Code` upgrades:** Adds `true`, `false`, `ite`, signed bitvector comparisons (`sLt`, `sLe`, `sltb`, `sleb`), `c_let` (DAG sharing), indexed `(c_var SmallInt)`, `E_UNSUP`, drops redundant `match`/`DATA`, and fixes `ctor` to target built-in inductives.
> 6. **Promotable oracle lemmas (`CALL Lk := ...`) & exact `BACK`/`BAN` semantics:** Lets closed oracle proofs persist into Zone 2 without dangling `@`-slots, and gives `BAN` a deterministic transactional rule.
> 7. **Pinned arithmetic/SMT edge cases + refinement `Vec`:** Specifies `Int` Euclidean `div`/`mod`, `div`/`mod` by `0`, `Nat` truncating `sub`, and `BV` shift-by-`>= w` semantics so tracked-axiom `O_SMT` cannot be reward-hacked during RL; defines `Vec A n` as a refinement type over `List` to avoid GADT kernel bloat.

---

## 1. Two-Layer Paradigm

1. **Object Layer — Sound Dependently Typed Functional Core (Flat SSA Form):**
   - A minimal Calculus of Inductive Constructions (`Prop : (Type N0) : (Type N1) : ...`) with proof irrelevance in `Prop` and **singleton elimination** from `Prop` into `Type`.
   - General recursion (`fix`) is quarantined inside the `Partial` monad so Turing-complete programs coexist with logically sound proofs.
   - Synthesizable/cost-bounded programs are represented as first-class quoted DAG ASTs (`Code A B`) with pure kernel-defined `run` (semantics) and `cost` (operation count).
2. **Meta/Trace Layer — Transactional Dialogic Search Machine:**
   - The LLM emits atomic commands (`GOAL`, `FOCUS`, `STEP`, `TRY`, `EVAL`, `CALL`, `LEARN`, `BACK`, `QED`) and receives immediate deterministic kernel feedback (`OK`, `RES`, `FAIL`, `WIT`, `BAN`).
   - Every trace is simultaneously a compressed Chain-of-Thought, an interactive solver session, and a replayable proof script.

---

## 2. Token Inventory (239 tokens — fits in 1 byte / 256 slots)

With a 256-token vocabulary, the tied embedding matrix of a 10M-parameter model (`d_model = 256–320`) costs only **~65K–82K parameters (<0.9% of total)**.

| Category | Count | Exact Tokens |
| :--- | :---: | :--- |
| **Delimiters** | 10 | `(` `)` `[` `]` `<` `>` `:` `:=` `;` `\n` |
| **LLM Trace Opcodes** | 10 | `GOAL` `FOCUS` `STEP` `TRY` `EVAL` `CALL` `LEARN` `BACK` `QED` `_` |
| **Kernel Replies & Errors** | 12 | `OK` `RES` `FAIL` `WIT` `BAN` `E_TYPE` `E_UNIF` `E_TERM` `E_TEST` `E_CONF` `E_FUEL` `E_UNSUP` |
| **Core Type & Term Primitives** | 26 | `Prop` `Type` `Partial` `ret` `bind` `fix` `lam` `pi` `sig` `ex` `pair` `fst` `snd` `ctor` `elim` `Eq` `refl` `subst` `Bot` `absurd` `Top` `unit` `Bool` `true` `false` `ite` |
| **Fast 1-Token Addresses** | 80 | `@0..@31` (SSA slots), `$0..$15` (binder levels), `?0..?15` (holes), `L0..L15` (closed lemmas) |
| **Small Ints & Escapes** | 37 | `N0..N15` (1-token ints `0..15`), `0..9` `A..F` `-` (strictly inside `<...>`), `@+` `$+` `?+` `L+` |
| **Core Subtotal** | **175** | |
| **Stdlib & Oracles** | **64** | *(Specified in Section 5 below)* |
| **Total** | **239** | *(Leaves **17 spare slots** in 1 byte for v2 `DATA`, `Rat`, `Map`, `Graph`, or domain packs)* |

---

## 3. Strictly LL(1) Formal Grammar

Every compound form begins with a reserved leading token; every multi-digit literal is enclosed in `<...>`. No whitespace token or precedence table is required.

```ebnf
Trace    ::= Turn+
Turn     ::= Cmd '\n' Reply '\n'

(* --- LLM-emitted commands --- *)
Cmd      ::= 'GOAL'  Hole ':' Term
           | 'FOCUS' Hole                                  (* set active hole for STEP/CALL/EVAL *)
           | 'STEP'  Slot ':' Term ':=' Term               (* typed local let-binding in active hole *)
           | 'TRY'   Hole ':=' Term                        (* refine hole; push rollback frame *)
           | 'EVAL'  Term [ IntLit ]                       (* normalize/run in active hole context *)
           | 'CALL'  (Slot | Lemma | '_') ':=' Oracle Term (* invoke classical oracle *)
           | 'LEARN' Lemma ':' Term ':=' Term              (* MUST be closed: empty ctx, no @i/$i *)
           | 'BACK'  Hole                                  (* rollback active stack to before TRY Hole *)
           | 'QED'                                         (* succeeds iff 0 open holes remain *)

(* --- Kernel-emitted replies --- *)
Reply    ::= 'OK'   [ '[' GoalItem+ ']' ]                  (* spawned subgoals, each starting at $0 *)
           | 'RES'  Term
           | 'FAIL' ErrCode [ 'WIT' Term ]
           | 'BAN'  Hole ':=' Term [ 'WIT' Term ]          (* exact failed TRY term + optional witness *)

GoalItem ::= '[' (Binder ':' Term ';')* ']' Hole ':' Term ';'
ErrCode  ::= 'E_TYPE' | 'E_UNIF' | 'E_TERM' | 'E_TEST' | 'E_CONF' | 'E_FUEL' | 'E_UNSUP'

(* --- Core terms (prefix, strictly LL(1)) --- *)
Term     ::= Atom
           | '(' 'Type' IntLit ')'                         (* universe Type_n *)
           | '(' 'lam'   Term Term ')'                     (* binds next level $d : A in body *)
           | '(' 'pi'    Term Term ')'                     (* Π ($d : A). B *)
           | '(' 'sig'   Term Term ')'                     (* Σ ($d : A). B  in Type *)
           | '(' 'ex'    Term Term ')'                     (* ∃ ($d : A). P  in Prop *)
           | '(' 'pair'  Term Term ')'                     (* checked against sig / And / ex *)
           | '(' 'fst'   Term ')' | '(' 'snd' Term ')'     (* sig & And ONLY; forbidden on ex *)
           | '(' 'ite'   Term Term Term ')'                (* if cond then t else e *)
           | '(' 'Eq'    Term Term Term ')'                (* Eq A lhs rhs *)
           | '(' 'subst' Term Term Term ')'                (* rewrite (lam A P) eq proof *)
           | '(' 'absurd' Term Term ')'                    (* absurd TargetType proof_of_Bot *)
           | '(' 'ctor'  BuiltInInd IntLit Term* ')'       (* built-in inductive ctor (checked) *)
           | '(' 'elim'  Term Term Term+ ')'               (* motive, scrutinee, 1 case per ctor *)
           | '(' 'Partial' Term ')'
           | '(' 'ret'   Term ')' | '(' 'bind' Term Term ')'
           | '(' 'fix'   Term Term ')'                     (* general recursion in Partial only *)
           | '(' 'c_var' SmallInt ')'                      (* quoted AST input/let level *)
           | '(' 'c_const' Term ')'                        (* quoted AST constant literal *)
           | '(' 'c_let' Term Term ')'                     (* quoted AST DAG let-binding *)
           | '(' 'c_op'  CodeOp Term+ ')'                  (* quoted AST first-order operator *)
           | '(' Term Term+ ')'                            (* function application *)

Atom     ::= Slot | Binder | Hole | Lemma | IntLit | StdSym
           | 'Prop' | 'Bot' | 'Top' | 'unit' | 'Bool' | 'true' | 'false'
           | 'refl' | 'decide'                             (* 0-arg checking atoms *)

BuiltInInd ::= 'Bool' | 'Nat' | 'Int' | 'List' | 'Or' | 'Eq'

(* Canonical integer literals: N0..N15 for 0..15; minimal hex otherwise (no leading zeros) *)
SmallInt   ::= 'N0'..'N15'
IntLit     ::= SmallInt | '<' ['-'] HexPos '>'
HexPos     ::= HexNonZero HexDigit*
HexNonZero ::= '1'..'9' | 'A'..'F'
HexDigit   ::= '0'..'9' | 'A'..'F'

Slot     ::= '@0'..'@31' | '@+' '<' HexPos '>'             (* canonical: >= <20> after @+ *)
Binder   ::= '$0'..'$15' | '$+' '<' HexPos '>'             (* canonical: >= <10> after $+ *)
Hole     ::= '?0'..'?15' | '?+' '<' HexPos '>'             (* canonical: >= <10> after ?+ *)
Lemma    ::= 'L0'..'L15' | 'L+' '<' HexPos '>'             (* canonical: >= <10> after L+ *)

Oracle   ::= 'O_SIMP' | 'O_RING' | 'O_LIA' | 'O_SAT'
           | 'O_SMT'  | 'O_AUTO' | 'O_FUZZ' | 'O_SYNTH'

CodeOp   ::= 'add'  | 'sub'  | 'mul'  | 'div'  | 'mod'
           | 'ltb'  | 'leb'  | 'sltb' | 'sleb' | 'eqb'
           | 'band' | 'bor'  | 'bxor' | 'bnot' | 'shl' | 'lshr' | 'ashr'
           | 'ite'  | 'fst'  | 'snd'

StdSym   ::= 'add'  | 'sub'  | 'mul'  | 'div'  | 'mod'
           | 'ltb'  | 'leb'  | 'sltb' | 'sleb' | 'eqb'
           | 'band' | 'bor'  | 'bxor' | 'bnot' | 'shl' | 'lshr' | 'ashr'
           | 'And' | 'Or' | 'Not' | 'Iff' | 'Dec' | 'cong' | 'sym' | 'trans'
           | 'Nat' | 'Int' | 'BV' | 'bv' | 'Lt' | 'Le' | 'sLt' | 'sLe'
           | 'List' | 'Vec' | 'nil' | 'cons' | 'len' | 'get' | 'set' | 'map' | 'fold' | 'zip' | 'slice'
           | 'Code' | 'run' | 'cost' | 'StepRel' | 'Reach' | 'Inv' | 'Eqv'
```

*(Canonical literal rule enforced by parser: positive integers `0..15` MUST use `N0..N15` and `<0>`..`<F>` are rejected; negative integers `-1..-15` use `<-1>`..`<-F>`; no leading zeros anywhere.)*

---

## 4. Core Semantics & Soundness Invariants

### 4.1 De Bruijn Levels & Normalization
- Inside any term, each binder (`lam`, `pi`, `sig`, `ex`) allocates the next depth level (`$0` = outermost, `$1` = next nested, etc.). Levels **never shift on weakening** (entering inner binders or filling holes under binders).
- When a `TRY` eliminates a binder (e.g., instantiating a `sig`), the kernel normalizes every spawned `GoalItem` so its local binder context starts cleanly at `$0` and prints the full `[ $0 : T0 ; ... ] ?h : Goal ;` header.
- Closed lemmas (`L*`) start at depth `0` and are shifted internally by the kernel whenever unfolded inside a depth-`d` context.

### 4.2 Singleton Elimination & Proof Irrelevance (`Prop`)
- `Prop` has definitional proof irrelevance (`p1 ≡ p2 : P` whenever `P : Prop`).
- **Hard soundness invariant:** Eliminating a `Prop` value into `Type` is permitted **only** for singleton/subsingleton types (`Bot`, `Top`, `And`, `Eq`).
- `fst`/`snd` are **forbidden on `ex`** (type error `E_TYPE`). Both `ex` and `Or` may be eliminated via `elim` **only when the motive returns `Prop`**.

### 4.3 Bidirectional Typing & Checking Atoms
- `STEP Slot ':' Term ':=' Term` always checks the RHS against the explicit `: Term` type and registers `Slot` as a **transparent (delta-reducible) local let-binding**.
- `pair`, `ctor`, `nil`, `IntLit`, `refl`, and `decide` operate in **checking mode** (inferring omitted type parameters/expected types from the enclosing `TRY`, `STEP`, `LEARN`, or function parameter type).
- `refl` checks against `(Eq A lhs rhs)` and succeeds iff `lhs ≡ rhs` definitionally.
- `decide` checks against `P : Prop` and succeeds iff the kernel's decidability instance `Dec P` reduces to `true`.

### 4.4 Hole-Scoped Focus, `LEARN`, and Transactional `BACK`/`BAN`
- **Active focus:** After `GOAL ?0` or `TRY`, focus defaults to the first newly spawned open hole. `FOCUS ?h` switches focus to any open hole `?h`.
- **Scoped `@`-slots:** Every `STEP` and local `CALL @k` runs in the **focused hole's local binder context** (`$0..$d`) and belongs to that hole's frame. Closing a hole pops its local `@`-slots automatically; rolling back with `BACK ?h` pops all frames created at or after `TRY ?h` and **resets local `@`-slot numbering** so the model stays in fast 1-token `@0..@31` slots.
- **Closedness of `LEARN` & `CALL Lk`:** Both `LEARN Lk : T := pf` and `CALL Lk := Oracle P` are checked in the **empty local context** (`∅`, no `@i` or `$i` free) and append permanently to Zone 2.
- **Exact `BAN` rule:** Each `TRY ?h := t` opens a rollback frame that records `t` (with any active local `@`-slots unfolded) and tracks the latest `WIT w` from any `FAIL` inside that frame. Executing `BACK ?h` truncates Zone 3 to just before `TRY ?h` and appends `BAN ?h := t [WIT w]` to Zone 2.
- **3-Zone Context Layout:**
  - **Zone 1 (Static Prefix, permanently KV-cached):** Problem specs (`L0..`) and initial `GOAL`.
  - **Zone 2 (Monotonic Memory, append-only):** Closed `LEARN`/`CALL Lk` lemmas + `BAN` fingerprints.
  - **Zone 3 (Active Search Stack, truncated on `BACK`):** Live `TRY`/`FOCUS`/`STEP`/`CALL` turns on the active branch.

### 4.5 Sound `Code`, `run`, and `cost`
- `Code A B` is a deeply embedded **first-order DAG AST** mapping input `x : A` to output `B`:
  - `(c_var N0)` reads the input `x : A`.
  - `(c_let e1 e2)` evaluates `e1` and pushes its result at the next `c_var` level (`N1`, `N2`, ...), allowing DAG sharing without recomputation.
  - `(c_const v)` embeds a concrete ground value `v` (of type `Bool`, `Nat`, `Int`, or `(BV w)`).
  - `(c_op op args...)` applies a first-order `CodeOp` (`add..ashr`, `ite`, `fst`, `snd`). Multi-argument functions take `A = (sig T1 T2)` and unpack via `(c_op fst (c_var N0))` / `(c_op snd (c_var N0))`.
- `(run c x) : B` evaluates `c` in `env = [x]`.
- `(cost c) : Nat` structurally counts `c_op` nodes (excluding zero-cost `fst`/`snd` tuple projections and `c_let` bindings). Because `cost` operates on the syntactic `Code` AST, two extensionally equal ASTs with different costs never conflict with `cong` or beta-reduction.

### 4.6 Built-in Inductive & Primitive Suite (v1 — No `DATA`)
- **Inductives with `elim` & `ctor`:**
  - `Bool` (`true`/`false`, or `ctor Bool N0`/`N1`)
  - `Nat` (`N0`, `ctor Nat N1 n` for `succ`, backed by `BigUint` in Rust for fast `EVAL`/`decide`)
  - `Int` (`ctor Int N0 n` for `+n`, `ctor Int N1 n` for `-(n+1)`, backed by `BigInt`)
  - `List A` (`nil`, `cons h t`, or `ctor List N0` / `ctor List N1 h t`)
  - `Or P Q` (`ctor Or N0 p` for `inl`, `ctor Or N1 q` for `inr` — `Prop`-only elimination)
  - `Eq A x y` (`refl` / `ctor Eq N0`, full dependent `elim` + `subst`)
- **Primitives without GADT `elim`:**
  - `BV w`: fixed-width unsigned `w`-bit word (`BigUint mod 2^w`), opaque to `elim` (reasoned about via `decide`, `O_RING`, `O_SMT`).
  - `Vec A n`: **defined as the refinement type** `(sig (List A) (Eq Nat (len $0) n))` in v1—preserving full length-indexed safety (`get`, `map`, `zip`) with zero GADT index-unification code in the kernel.
  - `Code A B`: syntactic AST whose semantics are exposed strictly via kernel `run` and `cost`.

### 4.7 Exact Arithmetic & `O_SMT` Tracked-Axiom Contract (Anti-Reward-Hacking)
Because v1 runs `O_SMT` in **tracked-axiom mode** (trusting Z3/cvc5 `unsat` while logging each invoked axiom on `QED`), any semantic discrepancy between kernel `EVAL`/`decide` and the SMT-LIB2 encoder would let Stage-2 RL prove `Bot` and trivially solve every goal. The kernel and SMT encoder MUST obey these exact rules:

| Operation | Exact TraceTT Semantics | Required SMT-LIB2 Encoding |
| :--- | :--- | :--- |
| `Nat` `sub x y` | Truncating: `max(0, x - y)` | `(ite (< x y) 0 (- x y))` |
| `Int` `div`, `mod` | **Euclidean** (`0 <= mod x y < |y|` for `y ≠ 0`); `div x 0 = 0`, `mod x 0 = x` | `(ite (= y 0) 0 (div x y))` / `(ite (= y 0) x (mod x y))` |
| `Nat` `div`, `mod` | `div x 0 = 0`, `mod x 0 = x` | Same explicit zero-guard over `Int >= 0` |
| `BV w` `div`, `mod` | Unsigned; `div x 0 = 0`, `mod x 0 = x` | Explicit zero-guard (SMT `bvudiv x 0` is all-ones `~0`, **NOT** `0`!) |
| `BV w` `shl`/`lshr`/`ashr` | `(op x k)` with **`k : (BV w)`**; `k >= w` yields `0` (`shl`/`lshr`) or sign-fill (`ashr`) | Direct `bvshl` / `bvlshr` / `bvashr` (matches SMT-LIB2 natively!) |
| `BV w` comparisons | `Lt`/`Le`/`ltb`/`leb` = **unsigned**; `sLt`/`sLe`/`sltb`/`sleb` = **signed** (two's complement) | `bvult`/`bvule` and `bvslt`/`bvsle` |

- **SMT-encodable fragment:** Before calling Z3/cvc5, the kernel unfolds transparent `@`-slots, closed `L*` definitions, and concrete `run`/`cost` applications. If the resulting formula is outside first-order `Bool`/`Nat`/`Int`/`BV`/`List` (e.g., higher-order `pi`, `Partial`, unreduced `Code` variables), `O_SMT` MUST immediately return `FAIL E_UNSUP`—never approximate.
- **Mandatory pre-RL gate:** Run a continuous **differential fuzzer** testing 100K+ random ground formulas (heavily weighted toward `0`, `1`, `INT_MIN`, `INT_MAX`, `k >= w`, and negative `Int`) to assert `EVAL(f) == Z3(f)` before enabling Stage-2 RL.

---

## 5. Standard Library & Oracles (64 tokens)

### 5.1 Logic & Equality (10 tokens)
| Token | Signature / Form | Semantics |
| :--- | :--- | :--- |
| `And` | `(And P Q) : Prop` | Conjunction ($P \land Q$); intro `(pair p q)`, elim `fst`/`snd`. |
| `Or` | `(Or P Q) : Prop` | Disjunction ($P \lor Q$); `ctor Or N0`/`N1`, `Prop`-only `elim`. |
| `Not` | `(Not P) : Prop` | Negation `(pi P Bot)`. |
| `Iff` | `(Iff P Q) : Prop` | Bi-implication `(And (pi P Q) (pi Q P))`. |
| `Dec` | `(Dec P) : (Type N0)` | Decidability witness (`P` or `Not P`). |
| `cong` | `(cong f eq)` | From `(Eq A x y)`, yields `(Eq B (f x) (f y))`. |
| `sym` | `(sym eq)` | From `(Eq A x y)`, yields `(Eq A y x)`. |
| `trans` | `(trans e1 e2)` | Transitivity of `Eq`. |
| `decide` | `decide` *(0-arg atom)* | Kernel reflection: checks against expected `P : Prop` via `Dec P`. |
| `eqb` | `(eqb x y) : Bool` | Decidable computational equality on `Bool`, `Nat`, `Int`, `BV`, `List`, `Vec`. |

### 5.2 Numbers & Bitvectors (24 tokens)
| Token | Signature / Form | Semantics |
| :--- | :--- | :--- |
| `Nat`, `Int` | `: (Type N0)` | Arbitrary-precision $\mathbb{N}$, $\mathbb{Z}$. |
| `BV`, `bv` | `(BV w)`, `(bv w lit)` | Fixed-width `w`-bit vector ($\mathbb{Z}/2^w\mathbb{Z}$) and explicit typed literal. |
| `add`, `sub`, `mul` | `(op x y)` | Wrapping mod $2^w$ on `BV`; truncating `sub` on `Nat`; exact on `Int`. |
| `div`, `mod` | `(op x y)` | Totalized (`div x 0 = 0`, `mod x 0 = x`); Euclidean on `Int`; unsigned on `BV`. |
| `Lt`, `Le` | `(Lt x y) : Prop` | `Prop`-valued order (unsigned on `BV`). |
| `sLt`, `sLe` | `(sLt x y) : Prop` | `Prop`-valued **signed** two's-complement order on `BV`. |
| `ltb`, `leb` | `(ltb x y) : Bool` | `Bool`-valued order (unsigned on `BV`). |
| `sltb`, `sleb` | `(sltb x y) : Bool` | `Bool`-valued **signed** two's-complement order on `BV`. |
| `band`, `bor`, `bxor`, `bnot` | `(op ...)` | Bitwise ops on `BV` and logical ops on `Bool`. |
| `shl`, `lshr`, `ashr` | `(op x k)` | Shift left, logical zero-fill right, arithmetic sign-extending right (`k : BV w`). |

### 5.3 Collections (11 tokens)
| Token | Signature / Form | Semantics |
| :--- | :--- | :--- |
| `List`, `Vec` | `(List A)`, `(Vec A n)` | Linked list; `Vec A n` = refinement `(sig (List A) (Eq Nat (len $0) n))`. |
| `nil`, `cons`, `len` | Container basics | Empty list, prepend, and length (`: Nat`). |
| `get`, `set` | Lookup / update | Proof-guarded in-bounds `get` on `Vec`; totalized/defaulted on `List`. |
| `map`, `fold`, `zip`, `slice` | Higher-order ops | Standard structural combinators (length-preserving on `Vec`). |

### 5.4 Quoted Synthesis AST & State-Space Verification (11 tokens)
| Token | Signature / Form | Semantics |
| :--- | :--- | :--- |
| `Code` | `(Code A B) : (Type N0)` | Deeply embedded first-order DAG AST of functions `A -> B`. |
| `c_var`, `c_const`, `c_let`, `c_op` | `Code` constructors | Indexed input/let var `(c_var SmallInt)`, literal, DAG let, and first-order `CodeOp`. |
| `run` | `(run c x) : B` | Pure kernel interpreter evaluating AST `c` on input `x`. |
| `cost` | `(cost c) : Nat` | Structural count of non-projection `c_op` nodes in `c` (100% sound in `Prop`). |
| `StepRel`, `Reach`, `Inv` | State-machine safety | Transition relation `(pi S (pi S Prop))`, reachability $R^*$, safety `∀ s, Reach R s0 s -> P s`. |
| `Eqv` | `(Eqv f g) : Prop` | Behavioral equivalence between two programs or state machines. |

### 5.5 Classical Oracles (`CALL Target := Oracle Term`, 8 tokens)

| Tier | Oracles | Legal Target | Input `Term` | Reply & Binding Semantics |
| :--- | :--- | :--- | :--- | :--- |
| **A (Kernel-Checked Proof)** | `O_RING`, `O_LIA`, `O_SAT`, `O_AUTO` | `@k`, `Lk` *(if closed)*, `_` | `P : Prop` | Returns `OK` and binds target `: P` (kernel-verified certificate), or `FAIL E_CONF [WIT ...]` / `E_UNSUP` / `E_FUEL`. |
| **A (Kernel-Checked Rewrite)** | `O_SIMP` | `@k`, `Lk` *(if closed)*, `_` | `t : A` | Simplifies `t` to `t'` using algebraic rules + `L*`; returns `RES t'` and binds target `: (Eq A t t')`. |
| **B (Tracked SMT Axiom)** | `O_SMT` | `@k`, `Lk` *(if closed)*, `_` | `P : Prop` | Calls Z3/cvc5 under Section 4.7 contract; returns `OK`, binds target `: P`, and logs tracked axiom (or `FAIL E_CONF WIT ...` / `E_UNSUP`). |
| **C (Untrusted Value/Fuzz)** | `O_FUZZ` | `_` **only** | `P : Prop` | Property fuzzer; returns `OK` (no bug found—**proves nothing**) or `FAIL E_TEST WIT <val>`. |
| **C (Untrusted Value/Synth)** | `O_SYNTH` | `@k`, `_` | Spec `Term` | Micro-synthesizer (≤ 6 AST nodes); returns `RES <Code>` and binds `@k : (Code A B) := <Code>` (never inhabits `Prop`). |

---

## 6. Verified Worked Examples

### 6.1 Signed 32-Bit Branchless ReLU Synthesis (100% Valid v3 Trace)

Every command below parses under Section 3's exact EBNF and type-checks bidirectionally with zero hidden shifts or ad-hoc `BAN` heuristics:
- `L0` is defined cleanly using `sltb` + `ite`.
- Attempt 1 puts the candidate directly in `TRY ?0`, gets caught by `O_FUZZ` on `0x80000000` (`INT_MIN`), and rolls back cleanly with an exact `BAN`.
- Attempt 2 promotes a reusable closed sign-mask lemma `L1` directly to Zone 2 via `CALL L1 := O_SMT ...`, uses explicitly typed `STEP @0`, closes `?1` via `O_SMT` (tracked-axiom mode), and closes `?2` in **1 token** via bare `decide`.

```text
# Define reference spec L0 (signed 32-bit ReLU: if x <s 0 then 0 else x)
LEARN L0 : (pi (BV <20>) (BV <20>)) := (lam (BV <20>) (ite (sltb $0 (bv <20> N0)) (bv <20> N0) $0))
OK

GOAL  ?0 : (sig (Code (BV <20>) (BV <20>)) (And (pi (BV <20>) (Eq (BV <20>) (run $0 $1) (L0 $1))) (Lt (cost $0) N4)))
OK

# --- Attempt 1: plausible bug (logical lshr instead of arithmetic ashr) ---
TRY   ?0 := (pair (c_op band (c_var N0) (c_op bnot (c_op lshr (c_var N0) (c_const (bv <20> <1F>))))) ?1)
OK    [ [ ] ?1 : (And (pi (BV <20>) (Eq (BV <20>) (run (c_op band (c_var N0) (c_op bnot (c_op lshr (c_var N0) (c_const (bv <20> <1F>))))) $0) (L0 $0))) (Lt (cost (c_op band (c_var N0) (c_op bnot (c_op lshr (c_var N0) (c_const (bv <20> <1F>))))) N4)) ; ]

CALL  _ := O_FUZZ (pi (BV <20>) (Eq (BV <20>) (run (c_op band (c_var N0) (c_op bnot (c_op lshr (c_var N0) (c_const (bv <20> <1F>))))) $0) (L0 $0)))
FAIL  E_TEST WIT (bv <20> <80000000>)

# Roll back ?0 -> Zone 3 truncates cleanly, exact failed TRY + WIT recorded in Zone 2:
BACK  ?0
BAN   ?0 := (pair (c_op band (c_var N0) (c_op bnot (c_op lshr (c_var N0) (c_const (bv <20> <1F>))))) ?1) WIT (bv <20> <80000000>)

# --- Attempt 2: switch lshr -> ashr (provably correct on all 2^32 inputs, cost = 3 < 4) ---
# Promote a reusable closed sign-mask lemma L1 directly into Zone 2:
CALL  L1 := O_SMT (pi (BV <20>) (Eq (BV <20>) (ashr $0 (bv <20> <1F>)) (ite (sltb $0 (bv <20> N0)) (bv <20> <FFFFFFFF>) (bv <20> N0))))
OK

TRY   ?0 := (pair (c_op band (c_var N0) (c_op bnot (c_op ashr (c_var N0) (c_const (bv <20> <1F>))))) (pair ?1 ?2))
OK    [ [ ] ?1 : (pi (BV <20>) (Eq (BV <20>) (run (c_op band (c_var N0) (c_op bnot (c_op ashr (c_var N0) (c_const (bv <20> <1F>))))) $0) (L0 $0))) ; [ ] ?2 : (Lt (cost (c_op band (c_var N0) (c_op bnot (c_op ashr (c_var N0) (c_const (bv <20> <1F>))))) N4) ; ]

# Focus ?1, bind candidate as transparent local STEP @0, discharge via O_SMT:
FOCUS ?1
OK
STEP  @0 : (Code (BV <20>) (BV <20>)) := (c_op band (c_var N0) (c_op bnot (c_op ashr (c_var N0) (c_const (bv <20> <1F>)))))
OK
CALL  @1 := O_SMT (pi (BV <20>) (Eq (BV <20>) (run @0 $0) (L0 $0)))
OK
TRY   ?1 := @1
OK

# ?1 closed -> local slots (@0, @1) pop automatically; close ?2 via 0-arg kernel decide:
FOCUS ?2
OK
TRY   ?2 := decide
OK

QED
OK
```

**Verification of the math:**
- On `0x80000000` (`INT_MIN`): `L0` returns `0`; Attempt 1 computes `band 0x80000000 (bnot 0x00000001) = 0x80000000 ≠ 0` (`O_FUZZ` catches it).
- Attempt 2: for `x >=s 0`, `ashr x 31 = 0x00000000`, `bnot = 0xFFFFFFFF`, `band x 0xFFFFFFFF = x`. For `x <s 0`, `ashr x 31 = 0xFFFFFFFF`, `bnot = 0x00000000`, `band x 0 = 0`. `cost = N3 < N4`, verified purely in-kernel by `decide`.

### 6.2 Pure Kernel Deduction (`Or` Commutativity — Local Binders & Singleton Elimination)

Demonstrates local De Bruijn levels (`$0..$3`), checked built-in `ctor`, and `Prop`-valued `elim` on `Or` with zero oracle calls:

```text
GOAL  ?0 : (pi Prop (pi Prop (pi (Or $0 $1) (Or $1 $0))))
OK
TRY   ?0 := (lam Prop (lam Prop (lam (Or $0 $1) ?1)))
OK    [ [ $0 : Prop ; $1 : Prop ; $2 : (Or $0 $1) ; ] ?1 : (Or $1 $0) ; ]
TRY   ?1 := (elim (lam (Or $0 $1) (Or $1 $0)) $2 (lam $0 (ctor Or N1 $3)) (lam $1 (ctor Or N0 $3)))
OK
QED
OK
```

*(Here `$0 = P`, `$1 = Q`, `$2 : Or P Q`, and inside each `elim` case lambda the newly bound hypothesis gets level `$3`; the motive returns `Prop`, satisfying singleton elimination.)*

---

## 7. Practical v1 Blueprint (10M-Parameter Model + Rust Kernel)

| Component | Recommended v1 Spec | Rationale |
| :--- | :--- | :--- |
| **Architecture** | 12-layer Llama-style decoder (RoPE, RMSNorm, SwiGLU), `d_model = 256`, `n_heads = 8`, `d_ff = 704`, tied 256-token embeddings (**~9.7M params**) | Deeper-and-narrower outperforms shallow-and-wide on multi-step symbolic search; >99% of weights stay in transformer layers. |
| **Context Window** | **4K–8K tokens** with 3-zone harness (`Prefix` / `LEARN+BAN` / `Active Stack`) | Keeps context linear in search depth + lemmas and prevents attention collapse on dense pointers. |
| **Kernel (Rust)** | ~2,000–3,000 LoC: bidirectional checker + NbE evaluator + built-in suite (`Bool`, `Nat`, `Int`, `BV`, `List`, refinement `Vec`, `Code`, `Or`, `Eq`) + Z3/CaDiCaL FFI | Skipping `DATA` and GADT `Vec` cuts kernel complexity roughly in half while keeping soundness tight. |
| **Pre-RL Verification Gate** | Differential fuzzer (`EVAL` vs. `O_SMT` on 100K+ edge-case expressions) + negative soundness tests (`ex`/`Or` large elim rejected, non-closed `LEARN` rejected) | Mandatory before Stage-2 RL so tracked-axiom `O_SMT` cannot be exploited for reward hacking. |
| **Stage 1: Synthetic Pretraining** | ~200M–500M tokens of procedural full-search traces (`TRY`/`FAIL`/`BACK`/`BAN`/`LEARN`): CNF SAT, `Code` bitvector synthesis, `Nat`/`List`/`Or` proofs, finite `StepRel`/`Inv` | Teaches backtracking, `FOCUS` discipline, and oracle delegation from token 1. |
| **Stage 2: Self-Play RL** | GRPO / AZR-style Proposer–Solver self-play verified by the kernel (`QED` + brevity/lemma-reuse bonus, penalizing unnecessary tracked SMT axioms if desired) | Pushes the 10M model beyond generator heuristics while preserving hard kernel verification. |
