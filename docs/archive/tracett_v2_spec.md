# TraceTT v2 — Compact Reasoning Language Spec (10M-Parameter Edition)

> **Target regime:** A **~10M-parameter** pure-reasoning transformer (e.g., 12 layers, `d_model = 256–320`, 256-token 1-byte vocabulary) trained from scratch on synthetic search traces + verifiable RL, paired with a small deterministic verification kernel and fast local classical oracles.
>
> **Key fixes from v1:**
> 1. **Sound `cost` via quoted ASTs (`Code`):** Eliminates congruence/`Bot` unsoundness by measuring cost on syntactic `Code` terms rather than semantic functions.
> 2. **Closed `LEARN` + 3-zone context layout:** Prevents dangling `@i` references across `BACK`, stops amnesia loops via `BAN` fingerprints, and preserves KV-cache prefixes.
> 3. **De Bruijn *levels* (`$0..$15`) everywhere:** Eliminates off-by-one binder shifting inside nested `pi`/`sig`/`lam`/`match` terms.
> 4. **Strictly LL(1) grammar:** Separates 1-token small ints (`N0..N15`) from delimited hex literals (`<...>`) so no whitespace separator is ever needed.
> 5. **Consistent core & typing:** Fixes `CALL` command binding, explicit `STEP` slots, `elim`/`match` motives, `DATA` declarations, separate `Bool`/`Prop` comparisons, and `lshr` vs. `ashr`.
> 6. **Scoped TCB for 10M scale:** Removes heavyweight OS/GPU hardware-JIT assumptions from the core kernel so the verifier stays implementable in a few thousand lines of Rust/OCaml.

---

## 1. Two-Layer Paradigm

1. **Object Layer — Sound Dependently Typed Functional Core (in Flat SSA Form):**
   - A small Calculus of Inductive Constructions (`Prop : (Type N0) : (Type N1) : ...`) with proof irrelevance in `Prop` and strict positivity on inductive types.
   - General recursion (`fix`) is quarantined inside the `Partial` monad so Turing-complete programs coexist with logically sound proofs.
   - Synthesizable/cost-bounded programs are represented as first-class quoted ASTs (`Code A B`) with pure kernel-defined `run` (semantics) and `cost` (operation count).
2. **Meta/Trace Layer — Transactional Dialogic Search Machine:**
   - The LLM emits atomic commands (`GOAL`, `DATA`, `STEP`, `TRY`, `EVAL`, `CALL`, `LEARN`, `BACK`, `QED`) and receives immediate deterministic kernel feedback (`OK`, `RES`, `FAIL`, `WIT`, `BAN`).
   - Every trace is simultaneously a compressed Chain-of-Thought, an interactive solver session, and a replayable proof script.

---

## 2. Token Inventory (234 tokens — fits in 1 byte / 256 slots)

With a 256-token vocabulary, the embedding matrix of a 10M-parameter model (`d_model = 320`, tied weights) costs only **~82K parameters (<0.9% of total)**.

| Category | Count | Exact Tokens |
| :--- | :---: | :--- |
| **Delimiters** | 10 | `(` `)` `[` `]` `<` `>` `:` `:=` `;` `\n` |
| **LLM Trace Opcodes** | 10 | `GOAL` `DATA` `STEP` `TRY` `EVAL` `CALL` `LEARN` `BACK` `QED` `_` |
| **Kernel Replies & Errors** | 11 | `OK` `RES` `FAIL` `WIT` `BAN` `E_TYPE` `E_UNIF` `E_TERM` `E_TEST` `E_CONF` `E_FUEL` |
| **Core Type & Term Primitives** | 24 | `Prop` `Type` `Partial` `ret` `bind` `lam` `pi` `sig` `ex` `pair` `fst` `snd` `ctor` `match` `elim` `fix` `Eq` `refl` `subst` `Bot` `absurd` `Top` `unit` `Bool` |
| **Fast 1-Token Addresses** | 80 | `@0..@31` (SSA levels), `$0..$15` (binder levels), `?0..?15` (holes), `L0..L15` (closed lemmas) |
| **Small Ints & Escapes** | 37 | `N0..N15` (1-token ints `0..15`), `0..9` `A..F` `-` (strictly inside `<...>`), `@+` `$+` `?+` `L+` |
| **Core Subtotal** | **172** | |
| **Stdlib & Oracles** | **62** | *(Specified in Section 5 below)* |
| **Total** | **234** | *(Leaves **22 spare slots** in 1 byte for optional domain packs)* |

---

## 3. Strictly LL(1) Formal Grammar

Every compound form begins with a reserved leading token; every multi-digit literal is enclosed in `<...>`. No whitespace token or precedence table is required.

```ebnf
Trace    ::= Turn+
Turn     ::= Cmd '\n' Reply '\n'

(* --- LLM-emitted commands --- *)
Cmd      ::= 'GOAL'  Hole ':' Term
           | 'DATA'  Lemma SmallInt SmallInt '[' Term+ ']' (* name, #params, #indices, ctor types *)
           | 'STEP'  Slot ':=' Term                        (* binds local SSA level *)
           | 'TRY'   Hole ':=' Term                        (* refines hole; creates rollback point *)
           | 'EVAL'  Term [ IntLit ]                       (* normalize/run with optional fuel *)
           | 'CALL'  (Slot | '_') ':=' Oracle Term         (* invoke classical oracle *)
           | 'LEARN' Lemma ':' Term ':=' Term              (* MUST be closed: no @i or $i free *)
           | 'BACK'  Hole                                  (* rollback active stack to TRY Hole *)
           | 'QED'                                         (* succeeds iff 0 open holes remain *)

(* --- Kernel-emitted replies --- *)
Reply    ::= 'OK'   [ '[' GoalItem+ ']' ]                  (* spawned subgoals with local contexts *)
           | 'RES'  Term
           | 'FAIL' ErrCode [ 'WIT' Term ]
           | 'BAN'  Term 'WIT' Term                        (* emitted on BACK to prevent loops *)

GoalItem ::= '[' (Binder ':' Term ';')* ']' Hole ':' Term ';'
ErrCode  ::= 'E_TYPE' | 'E_UNIF' | 'E_TERM' | 'E_TEST' | 'E_CONF' | 'E_FUEL'

(* --- Core terms (prefix, unambiguous, zero index shifting) --- *)
Term     ::= Atom
           | '(' 'Type' IntLit ')'                         (* universe Type_n *)
           | '(' 'lam'   Term Term ')'                     (* binds next level $d : A in body *)
           | '(' 'pi'    Term Term ')'                     (* Π ($d : A). B *)
           | '(' 'sig'   Term Term ')'                     (* Σ ($d : A). B *)
           | '(' 'ex'    Term Term ')'                     (* ∃ ($d : A). P  in Prop *)
           | '(' 'pair'  Term Term ')'
           | '(' 'fst'   Term ')' | '(' 'snd' Term ')'
           | '(' 'Eq'    Term Term Term ')'                (* Eq A lhs rhs *)
           | '(' 'refl'  Term ')'
           | '(' 'subst' Term Term Term ')'                (* rewrite motive eq proof *)
           | '(' 'absurd' Term Term ')'
           | '(' 'ctor'  Lemma IntLit Term* ')'            (* inductive name, ctor tag, args *)
           | '(' 'match' Term Term Branch+ ')'             (* motive, scrutinee, branches *)
           | '(' 'elim'  Term Term Term+ ')'               (* motive, scrutinee, 1 case per ctor *)
           | '(' 'Partial' Term ')'
           | '(' 'ret'   Term ')' | '(' 'bind' Term Term ')'
           | '(' 'fix'   Term Term ')'                     (* general recursion in Partial only *)
           | '(' 'c_op'  OpSym Term+ ')'                   (* quoted AST operator node *)
           | '(' 'c_const' Term ')'                        (* quoted AST constant literal *)
           | '(' Term Term+ ')'                            (* function application *)

Branch   ::= '[' IntLit IntLit Term ']'                    (* [ctor_tag arity body] *)

Atom     ::= Slot | Binder | Hole | Lemma | IntLit | StdSym
           | 'Prop' | 'Bot' | 'Top' | 'unit' | 'Bool' | 'c_var'

SmallInt ::= 'N0'..'N15'
IntLit   ::= SmallInt | '<' ['-'] HexDigit+ '>'            (* completely unambiguous *)
Slot     ::= '@0'..'@31' | '@+' '<' HexDigit+ '>'
Binder   ::= '$0'..'$15' | '$+' '<' HexDigit+ '>'
Hole     ::= '?0'..'?15' | '?+' '<' HexDigit+ '>'
Lemma    ::= 'L0'..'L15' | 'L+' '<' HexDigit+ '>'
HexDigit ::= '0'..'9' | 'A'..'F'

Oracle   ::= 'O_SIMP' | 'O_RING' | 'O_LIA' | 'O_SAT'
           | 'O_SMT'  | 'O_AUTO' | 'O_FUZZ' | 'O_SYNTH'

OpSym    ::= 'add'  | 'sub'  | 'mul'  | 'div'  | 'mod'
           | 'ltb'  | 'leb'  | 'eqb'
           | 'band' | 'bor'  | 'bxor' | 'bnot' | 'shl' | 'lshr' | 'ashr'
           | 'cons' | 'len'  | 'get'  | 'set'  | 'map' | 'fold' | 'zip' | 'slice'

StdSym   ::= OpSym
           | 'And' | 'Or' | 'Not' | 'Iff' | 'Dec' | 'cong' | 'sym' | 'trans' | 'decide'
           | 'Nat' | 'Int' | 'Rat' | 'BV' | 'bv' | 'Lt' | 'Le'
           | 'List' | 'Vec' | 'Map' | 'Graph' | 'nil'
           | 'Code' | 'run' | 'cost' | 'StepRel' | 'Reach' | 'Inv' | 'Eqv'
```

---

## 4. Core Semantics & Soundness Invariants

1. **De Bruijn Levels (`$0..$15`) Instead of Shifting Indices:**
   - Every binder (`lam`, `pi`, `sig`, `ex`, `match` fields) allocates the **next depth level** (`$0` = outermost, `$1` = next nested, etc.).
   - A variable's token **never shifts** when entering sub-binders or filling nested holes.
   - Because every `LEARN`ed lemma is closed (starts at depth `0`), closed lemmas remain 100% alpha-canonical while eliminating off-by-one indexing errors.
2. **Closedness Rule for `LEARN` Across `BACK`:**
   - `LEARN Lk : T := pf` is type-checked in the **empty local context** (`∅ ⊢ pf : T`). Referencing any branch-local SSA slot `@i` or local binder `$i` is rejected with `FAIL E_TYPE`.
   - Therefore, rolling back with `BACK ?h` can never leave dangling pointers or unsound lemmas.
3. **3-Zone Context Layout (Anti-Amnesia + KV-Cache Friendly):**
   To avoid both mid-context KV-cache thrashing and infinite retry loops after `BACK`, the harness splits the 10M model's prompt into three contiguous zones:
   - **Zone 1 — Problem Prefix (static, permanently KV-cached):** Initial `DATA` definitions, reference specs (`L0..`), and top-level `GOAL`.
   - **Zone 2 — Monotonic Memory (append-only):** Verified closed `LEARN` lemmas + compact `BAN <failed_term> WIT <counterexample>` fingerprints collected across backtracks so the model never repeats an already-refuted `TRY`.
   - **Zone 3 — Active Search Stack (truncated on `BACK`):** Live `TRY`/`STEP`/`CALL` turns on the current branch. On `BACK ?h`, Zone 3 truncates cleanly to `?h`, keeping context size linear in *search depth + learned lemmas* rather than total nodes explored.
4. **Soundness of `Code`, `run`, and `cost`:**
   - `Code A B` is an inductive syntactic AST representing computations from `A` to `B`.
   - `(run c x) : B` evaluates AST `c` on input `x`; `(cost c) : Nat` structurally counts `c_op` nodes in `c`.
   - Two distinct ASTs `c1 ≠ c2` can satisfy `(pi A (Eq B (run c1 $0) (run c2 $0)))` while having `(cost c1) = N3` and `(cost c2) = N7` without any conflict with `cong` or beta-reduction.
   - Cost inequalities like `(Lt (cost c1) N4)` reduce purely inside the kernel and close in 1 step via `decide`.
5. **Strict Typing Without Ambiguous Overloading:**
   - `Bool` comparisons (`ltb`, `leb`, `eqb`) are distinct tokens from `Prop` relations (`Lt`, `Le`, `Eq`).
   - Right shifts are explicitly split into logical (`lshr`) and arithmetic (`ashr`).
   - Numeric literals type-check bidirectionally against expected types (`Nat`, `Int`, `(BV w)`), defaulting bare `IntLit` to `Nat` in synthesis mode, or explicitly wrapped via `(bv w lit)` when needed.
6. **Strict Oracle Trust Tiers:**
   - `CALL` is always a top-level command binding a `Slot` (never embedded inside `Term`).
   - Only **Tier A/B proof-producing oracles** (`O_SIMP`, `O_RING`, `O_LIA`, `O_SAT`, `O_SMT`, `O_AUTO`) may bind a `Prop` proof slot, and the kernel verifies their returned certificate (e.g., LRAT for SAT, Alethe/LFSC reconstruction for SMT) or tracks explicit SMT axioms if reconstruction is disabled during early RL.
   - **Tier C oracles** (`O_FUZZ`, `O_SYNTH`) can **never** inhabit `Prop`. To turn a fuzzing counterexample `WIT c` into a `LEARN`ed disproof, the model invokes kernel-checked `decide` on the concrete ground instance `c`.

---

## 5. Standard Library & Oracles (62 tokens)

### 5.1 Logic & Equality (10 tokens)
| Token | Signature / Form | Semantics |
| :--- | :--- | :--- |
| `And` | `(And P Q) : Prop` | Conjunction ($P \land Q$); intro `(pair p q)`, elim `fst`/`snd`. |
| `Or` | `(Or P Q) : Prop` | Disjunction ($P \lor Q$); tags `N0` (left), `N1` (right). |
| `Not` | `(Not P) : Prop` | Negation `(pi P Bot)`. |
| `Iff` | `(Iff P Q) : Prop` | Bi-implication `(And (pi P Q) (pi Q P))`. |
| `Dec` | `(Dec P) : (Type N0)` | Decidability witness (`P` or `Not P`). |
| `cong` | `(cong f eq)` | From `(Eq A x y)`, yields `(Eq B (f x) (f y))`. |
| `sym` | `(sym eq)` | From `(Eq A x y)`, yields `(Eq A y x)`. |
| `trans` | `(trans e1 e2)` | Transitivity of `Eq`. |
| `decide` | `(decide P)` | Kernel reflection: evaluates `Dec P` to produce a verified proof of `P`. |
| `eqb` | `(eqb x y) : Bool` | Decidable computational equality on `Nat`, `Int`, `Rat`, `BV`, `Bool`, `List`, `Vec`. |

### 5.2 Numbers & Bitvectors (21 tokens)
| Token | Signature / Form | Semantics |
| :--- | :--- | :--- |
| `Nat`, `Int`, `Rat` | `: (Type N0)` | Arbitrary-precision $\mathbb{N}$, $\mathbb{Z}$, exact $\mathbb{Q}$. |
| `BV` | `(BV w) : (Type N0)` | Fixed-width `w`-bit vector ($\mathbb{Z}/2^w\mathbb{Z}$). |
| `bv` | `(bv w x) : (BV w)` | Explicit typed bitvector literal (removes literal ambiguity). |
| `add`, `sub`, `mul` | `(op x y)` | Standard arithmetic (wrapping mod $2^w$ on `BV`; truncating `sub` on `Nat`). |
| `div`, `mod` | `(op x y)` | Totalized division/remainder (`div x N0 = N0`, `mod x N0 = x`). |
| `Lt`, `Le` | `(Lt x y) : Prop` | `Prop`-valued strict/non-strict order (unsigned on `BV`). |
| `ltb`, `leb` | `(ltb x y) : Bool` | `Bool`-valued computational order (no `Bool`/`Prop` ambiguity). |
| `band`, `bor`, `bxor`, `bnot` | `(op ...)` | Bitwise AND/OR/XOR/NOT on `BV` and logical ops on `Bool`. |
| `shl`, `lshr`, `ashr` | `(op x k)` | Left shift, **logical** zero-fill right shift, and **arithmetic** sign-extending right shift on `BV`. |

### 5.3 Collections & Graphs (13 tokens)
| Token | Signature / Form | Semantics |
| :--- | :--- | :--- |
| `List`, `Vec`, `Map`, `Graph` | `: (Type N0)` | Lists `(List A)`, length-indexed `(Vec A n)`, finite `(Map K V)`, directed `(Graph V E)`. |
| `nil`, `cons`, `len` | Container basics | Empty container, prepend, and element/vertex count. |
| `get`, `set` | Lookup / functional update | Proof-guarded in-bounds `get` on `Vec`; totalized/defaulted on `List`/`Map`. |
| `map`, `fold`, `zip`, `slice` | Higher-order ops | Standard structural transformations (length-preserving on `Vec`). |

### 5.4 Quoted Synthesis AST & State-Space Verification (10 tokens)
| Token | Signature / Form | Semantics |
| :--- | :--- | :--- |
| `Code` | `(Code A B) : (Type N0)` | Deeply embedded syntactic AST of functions `A -> B`. |
| `c_var`, `c_const`, `c_op` | `Code` constructors | Input leaf, literal leaf, and operator node `(c_op op args...)`. |
| `run` | `(run c x) : B` | Pure kernel interpreter evaluating AST `c` on input `x`. |
| `cost` | `(cost c) : Nat` | Structural count of `c_op` nodes in `c` (100% sound in `Prop`). |
| `StepRel`, `Reach`, `Inv` | State-machine safety | Transition relation `(pi S (pi S Prop))`, reachability $R^*$, and safety invariant `∀ s, Reach R s0 s -> P s`. |
| `Eqv` | `(Eqv f g) : Prop` | Extensional/behavioral equivalence between two programs or state machines. |

### 5.5 Classical Oracles (`CALL Slot := Oracle Term`, 8 tokens)
| Tier | Token | Role & Kernel Trust Behavior |
| :--- | :--- | :--- |
| **A (Kernel-Checked)** | `O_SIMP` | Rewrites using algebraic rules + all closed `L*` lemmas; returns kernel-verified `Eq` proof or simplified `RES`. |
| **A (Kernel-Checked)** | `O_RING` | Polynomial/ring normalizer over `Int`, `Rat`, `BV w`. |
| **A (Kernel-Checked)** | `O_LIA` | Linear integer/natural arithmetic solver (Presburger / bounds / `cost` inequalities). |
| **A (Kernel-Checked)** | `O_SAT` | CDCL SAT solver returning LRAT-checked UNSAT proof (`OK`) or counterexample (`FAIL E_CONF WIT ...`). |
| **A (Kernel-Checked)** | `O_AUTO` | Depth-bounded congruence closure + intro/apply over local `@*` and `L*` (closes glue steps). |
| **B (SMT Cert/Axiom)** | `O_SMT` | Bitvector/array/EUF SMT solver (cvc5/Z3) with Alethe/LFSC proof reconstruction (or tracked axiom mode). |
| **C (Untrusted Hint)** | `O_FUZZ` | Sub-millisecond property fuzzer on executable specs. Never proves `Prop`; returns `WIT <counterexample>`. |
| **C (Untrusted Hint)** | `O_SYNTH` | Tiny enumerative micro-synthesizer (≤ 6 AST nodes) returning candidate `RES <Code>` to `TRY`. |

---

## 6. Verified Worked Example (100% Sound Bit-Hack Synthesis)

**Problem:** Given reference spec `L0 : (pi (BV <20>) (BV <20>))` implementing signed 32-bit ReLU (`if x <s 0 then 0 else x`), synthesize a branchless `Code (BV <20>) (BV <20>)` AST that:
1. Matches `L0` on all $2^{32}$ inputs, **and**
2. Uses **fewer than 4 operations** (`Lt (cost c) N4`).

Notice how:
- `$0` stays `$0` everywhere (no De Bruijn shifting!).
- Candidate 1 makes a real bug (`lshr` instead of `ashr`), passing all $2^{31}$ non-negative inputs before `O_FUZZ` catches `0x80000000` (`INT_MIN`).
- `LEARN L1` is **strictly closed** (no `@0`) and proved via kernel-checked **`decide`** (never untrusted `O_FUZZ`).
- Candidate 2 fixes `lshr` → `ashr`, proves full equivalence via `O_SMT`, and proves `Lt (cost @0) N4` purely inside the kernel via `decide` (`cost @0` reduces definitionally to `N3`).

```text
GOAL  ?0 : (sig (Code (BV <20>) (BV <20>)) (And (pi (BV <20>) (Eq (BV <20>) (run $0 $1) (L0 $1))) (Lt (cost $0) N4)))
OK

# --- Attempt 1: plausible bug (logical right shift lshr instead of arithmetic ashr) ---
STEP  @0 := (c_op band c_var (c_op bnot (c_op lshr c_var (c_const (bv <20> <1F>)))))
OK
TRY   ?0 := (pair @0 ?1)
OK    [ [ ] ?1 : (And (pi (BV <20>) (Eq (BV <20>) (run @0 $0) (L0 $0))) (Lt (cost @0) N4)) ; ]
CALL  _ := O_FUZZ (pi (BV <20>) (Eq (BV <20>) (run @0 $0) (L0 $0)))
FAIL  E_TEST WIT (bv <20> <80000000>)

# Closed disproof verified by kernel reflection (decide), zero dangling @0:
LEARN L1 : (Not (Eq (BV <20>) (run (c_op band c_var (c_op bnot (c_op lshr c_var (c_const (bv <20> <1F>))))) (bv <20> <80000000>)) (L0 (bv <20> <80000000>)))) := (decide (Not (Eq (BV <20>) (run (c_op band c_var (c_op bnot (c_op lshr c_var (c_const (bv <20> <1F>))))) (bv <20> <80000000>)) (L0 (bv <20> <80000000>)))))
OK
BACK  ?0
BAN   (c_op band c_var (c_op bnot (c_op lshr c_var (c_const (bv <20> <1F>))))) WIT (bv <20> <80000000>)

# --- Attempt 2: switch lshr -> ashr (provably correct on all 2^32 inputs, cost = 3 < 4) ---
STEP  @1 := (c_op band c_var (c_op bnot (c_op ashr c_var (c_const (bv <20> <1F>)))))
OK
CALL  @2 := O_SMT (pi (BV <20>) (Eq (BV <20>) (run @1 $0) (L0 $0)))
OK
STEP  @3 := (decide (Lt (cost @1) N4))
OK
TRY   ?0 := (pair @1 (pair @2 @3))
OK
QED
OK
```

**Verification of the math in Attempt 2:**
- For any non-negative signed 32-bit `x` (MSB `0`): `ashr x 31 = 0x00000000`, `bnot = 0xFFFFFFFF`, `band x 0xFFFFFFFF = x`.
- For any negative signed 32-bit `x` (MSB `1`, including `0x80000000`): `ashr x 31 = 0xFFFFFFFF`, `bnot = 0x00000000`, `band x 0 = 0`.
- `cost @1` counts `{band, bnot, ashr}` = `N3`, and `Lt N3 N4` evaluates to true inside the kernel.

---

## 7. Practical Blueprint for a 10M-Parameter Training Run

| Component | Recommended Spec for 10M Params | Rationale |
| :--- | :--- | :--- |
| **Architecture** | 12-layer Llama-style decoder (RoPE, RMSNorm, SwiGLU), `d_model = 256`, `n_heads = 8`, `d_ff = 704`, tied 256-token embeddings (**~9.7M params**) | Deeper-and-narrower outperforms shallow-and-wide on multi-step symbolic planning; power-of-2 width maximizes GPU throughput, and the tiny vocab keeps >99% of weights in reasoning layers. |
| **Context Window** | **4K–8K tokens** with 3-zone harness (`Prefix` / `LEARN+BAN` / `Active Stack`) | Enough for hundreds of compressed proof/synthesis turns without attention collapse on dense pointers. |
| **Kernel Implementation** | ~2,500–4,000 LoC in **Rust** (fast incremental type-checker + evaluator + FFI to CaDiCaL/Z3) | Needs microsecond-scale `STEP`/`EVAL`/`O_FUZZ` turnaround to support high-throughput RL rollouts. |
| **Stage 1: Synthetic Pretraining (~200M–500M tokens)** | Curriculum-ordered procedural generators emitting **full search traces** (`TRY`/`FAIL`/`LEARN`/`BACK`): propositional/CNF SAT, bitvector synthesis (`Code`), `Nat`/`List`/`Vec` inductive proofs, and finite `StepRel`/`Inv` puzzles | Avoids the cold-start problem completely; exposes the model to realistic failure/recovery dynamics from token 1. |
| **Stage 2: Verifiable Self-Play RL (GRPO / AZR-style)** | Proposer–Solver self-play verified strictly by the TraceTT kernel (`QED` reward + brevity/lemma-reuse bonus) | Pushes the 10M model past its synthetic generator's heuristics—discovering shorter search paths and deeper generalization on held-out problem depths. |
