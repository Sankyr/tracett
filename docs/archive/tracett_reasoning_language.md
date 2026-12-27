# Conversation Export: TraceTT — A Compact Reasoning Language for LLMs

> Exported side-question notes ready to edit and paste into a new chat as context.
>
> **Parent context:** Branched from a discussion on minimal, high-reasoning-per-token languages for LLMs combining formal proof search, inductive program synthesis, and constraint satisfaction—aimed at solving large formal problems (formally verified OS kernels/crypto/chips, faster-than-human algorithm & GPU kernel discovery, open pure math formalization, and industrial EDA/combinatorial optimization) by pairing LLM creative branching (`TRY`/`LEARN`) with classical solvers/verifiers (`EVAL`/`CALL`).

---

Let's call this sketch **TraceTT** (*Trace-Oriented Type Theory*)—a compact, machine-checkable language designed specifically so an LLM spends its tokens on **creative branching and abstraction**, while a deterministic kernel handles verification, execution, and classical solving.

---

### 1. Language Paradigm

TraceTT uses a **two-layer paradigm**:

1. **Object Layer — Pure Dependently Typed Functional Core (in Flat SSA Form):**
   A minimal Calculus of Inductive Constructions (like Lean's kernel), where **types = propositions/specs** and **terms = proofs/programs**, augmented with a `Partial` monad so general-recursive (Turing-complete) programs coexist safely with logically sound proofs.
2. **Meta/Trace Layer — Dialogic, Transactional Search-State Machine:**
   Instead of writing finished source files, the LLM emits imperative search/refinement commands (`GOAL`, `TRY`, `STEP`, `LEARN`, `BACK`, `CALL`, `QED`) against an **external deterministic kernel** that replies after every line (`OK`, `RES`, `FAIL`, `WIT`). Every trace is simultaneously a Chain-of-Thought *and* a replayable proof/synthesis script.

---

### 2. Token Inventory (~151 core tokens + ~64 stdlib = ~215 tokens total)

Everything fits comfortably inside a **1-byte (256-token) vocabulary**, with single-token fast registers and multi-token escapes so memory/addressing remains **unbounded**:

| Category | Count | Exact Tokens |
| :--- | :---: | :--- |
| **Delimiters** | 8 | `(` `)` `[` `]` `:` `:=` `;` `\n` |
| **LLM Trace Opcodes** | 8 | `GOAL` `TRY` `STEP` `EVAL` `CALL` `LEARN` `BACK` `QED` |
| **Kernel Replies & Errors** | 10 | `OK` `RES` `FAIL` `WIT` `E_TYPE` `E_UNIF` `E_TERM` `E_TEST` `E_CONF` `E_FUEL` |
| **Core Type & Term Primitives** | 24 | `Prop` `Type` `Partial` `ret` `bind` `lam` `pi` `sig` `pair` `fst` `snd` `data` `ctor` `match` `rec` `fix` `Eq` `refl` `subst` `Bot` `absurd` `Top` `unit` `Bool` |
| **Fast 1-Token Addresses** | 80 | `@0..@31` (SSA levels), `#0..#15` (De Bruijn indices), `?0..?15` (holes), `L0..L15` (lemmas) |
| **Unbounded Escapes & Hex** | 21 | `@+` `#+` `?+` `L+` `0..9` `A..F` `-` *(e.g. `@+ 2 A` = `@42`, arbitrary-width ints)* |
| **Core Subtotal** | **151** | *(+ ~64 Stdlib/Oracle tokens below → **~215 total**, leaving ~41 spare slots in 1 byte)* |

---

### 3. Formal Grammar (LL(1) Prefix EBNF)

Because all compound terms use prefix S-expressions with reserved leading keywords, parsing needs **zero precedence rules and 1-token lookahead**:

```ebnf
Trace    ::= Turn+
Turn     ::= Cmd '\n' Reply '\n'

(* --- LLM-emitted commands --- *)
Cmd      ::= 'GOAL'  Hole ':' Term
           | 'STEP'  Slot ':=' Term
           | 'TRY'   Hole ':=' Term                    (* creates rollback checkpoint *)
           | 'EVAL'  Term [ HexInt ]                   (* optional fuel budget *)
           | 'CALL'  Oracle Term                       (* invoke classical solver/profiler *)
           | 'LEARN' Lemma ':' Term ':=' Term          (* persists across BACK *)
           | 'BACK'  Hole                              (* rollback to TRY Hole *)
           | 'QED'

(* --- Kernel-emitted replies --- *)
Reply    ::= 'OK' [ '[' (Hole ':' Term ';')* ']' ]     (* newly spawned subgoals *)
           | 'RES' Term
           | 'FAIL' ErrCode [ 'WIT' Term ]             (* reason + counterexample *)

ErrCode  ::= 'E_TYPE' | 'E_UNIF' | 'E_TERM' | 'E_TEST' | 'E_CONF' | 'E_FUEL'

(* --- Core terms (prefix, unambiguous) --- *)
Term     ::= Atom
           | '(' 'Type' HexInt ')'                     (* stratified universe Type_n *)
           | '(' 'lam'   Term Term ')'                 (* λ (_ : A). body *)
           | '(' 'pi'    Term Term ')'                 (* Π (_ : A). B *)
           | '(' 'sig'   Term Term ')'                 (* Σ (_ : A). B *)
           | '(' 'pair'  Term Term ')'
           | '(' 'fst'   Term ')' | '(' 'snd' Term ')'
           | '(' 'Eq'    Term Term Term ')'            (* Eq A lhs rhs *)
           | '(' 'refl'  Term ')'
           | '(' 'subst' Term Term Term ')'            (* rewrite motive eq proof *)
           | '(' 'absurd' Term Term ')'
           | '(' 'data'  HexInt Term+ ')'              (* inductive type + ctor types *)
           | '(' 'ctor'  HexInt Term* ')'              (* constructor application *)
           | '(' 'match' Term Branch+ ')'
           | '(' 'rec'   Term Term Term ')'            (* total structural recursor *)
           | '(' 'Partial' Term ')'
           | '(' 'ret'   Term ')' | '(' 'bind' Term Term ')'
           | '(' 'fix'   Term Term ')'                 (* general recursion in Partial *)
           | '(' Term Term+ ')'                        (* function application *)

Branch   ::= '[' HexInt HexInt Term ']'                (* [ctor_tag arity body] *)

Atom     ::= Slot | Index | Hole | Lemma | HexInt | StdSym
           | 'Prop' | 'Bot' | 'Top' | 'unit' | 'Bool'

Slot     ::= '@0'..'@31' | '@+' HexInt
Index    ::= '#0'..'#15' | '#+' HexInt
Hole     ::= '?0'..'?15' | '?+' HexInt
Lemma    ::= 'L0'..'L15' | 'L+' HexInt
HexInt   ::= ['-'] ('0'..'9' | 'A'..'F')+
```

---

### 4. Key Nuances in Name Resolution & the Type System

Getting this to actually work without breaking soundness *or* ruining LLM attention requires six non-obvious design choices:

1. **Hybrid Naming: De Bruijn *Indices* (`#`) + De Bruijn *Levels* (`@`, `L`)**
   - Inside binders (`lam`, `pi`, `sig`, `match`), variables use **De Bruijn indices** (`#0` = innermost binder) so structurally identical functions/proofs are token-for-token identical (free alpha-equivalence).
   - Flat SSA steps (`@k`) and lemmas (`Lk`) **must NOT use indices**—otherwise adding a new `STEP` line would shift every previous line's address by +1 and destroy attention stability. Instead, they use **De Bruijn levels** (`@3` always means step 3 from the start of the active branch).
2. **Scoped Rollback Semantics on `BACK`**
   - `BACK ?k` rolls back all SSA slots `@i` and hole instantiations created *after* `TRY ?k` (and the harness evicts those dead tokens from the LLM's context window).
   - `LEARN`ed lemmas (`L0, L1, ...`) live in a **monotonic persistent namespace** that survives `BACK`—exactly how CDCL SAT solvers keep learned conflict clauses after backtracking.
3. **Soundness vs. Turing Completeness (`Partial` Monadic Quarantine)**
   - In Curry-Howard type theories, an infinite loop inhabits `Bot` (`False`) and breaks the logic. Therefore:
     - `fix` (general recursion) is **only** legal inside `Partial A`, and can never construct a proof of `Prop` or run during type-checking.
     - Pure proofs and type-level computation only use structurally terminating `rec`.
   - You can still synthesize arbitrary fast programs (e.g., tricky loops in `Partial`) and prove total termination/equivalence to a clean spec using fuel or a termination measure!
4. **Contextual Metavariables (Hole Scoping)**
   - A hole `?k` isn't global; the kernel stores its **local binder context** (`Γ ⊢ ?k : T`) from where it was spawned. Trying to fill `?k` with a variable outside `Γ` triggers `FAIL E_TYPE` (preventing scope extrusion).
5. **Universe Hierarchy + Proof Irrelevance + Strict Positivity**
   - `Prop : (Type 0) : (Type 1) : ...` prevents Girard's paradox (`Type : Type`).
   - **Proof irrelevance** in `Prop` (any two proofs of `p : Prop` are definitionally equal) drastically cuts down equality-chasing noise in dependent types.
   - `data` declarations must pass a **strict positivity check** so non-terminating types can't smuggle in paradoxes.
6. **Restricted Unification + Type-Check Fuel**
   - Full higher-order unification is undecidable. The kernel only solves **first-order + Miller pattern unification** automatically; anything harder stays an explicit open hole `?k` for the LLM. Type-level reduction has a strict step budget (`E_FUEL`) so bad candidate terms can't hang the kernel.

---

### 5. High-Leverage Standard Library (~64 tokens)

Spending 1 token each on ~64 stdlib primitives avoids forcing the model to re-derive Church numerals or arrays from scratch, while directly unlocking the four real-world domains (verified systems, algorithm discovery, pure math, and EDA/optimization):

| Module | Tokens (~64 total) | Why it pays for itself |
| :--- | :--- | :--- |
| **Logic & Equality (10)** | `And` `Or` `Not` `Iff` `Exists` `Dec` `cong` `sym` `trans` `decide` | Eliminates repetitive boilerplate in every proof |
| **Numbers & Bitvectors (16)** | `Nat` `Int` `Rat` `BV` `add` `sub` `mul` `div` `mod` `lt` `le` `band` `bor` `bxor` `shl` `shr` | `BV` (fixed-width bitvectors) is essential for crypto, compilers, RTL hardware, and GPU kernels |
| **Collections & Graphs (15)** | `List` `Vec` `Array` `Map` `Set` `Graph` `nil` `cons` `len` `get` `set` `map` `fold` `zip` `slice` | `Vec` (length-indexed) catches out-of-bounds bugs in the type system; `Graph`/`Map` cover CS & combinatorics |
| **Verification & Cost (11)** | `Mem` `State` `StepRel` `Reach` `Inv` `Pre` `Post` `Perm` `Cost` `Cycles` `Eqv` | Lets you express memory safety, concurrency invariants, state-machine planning, and *runtime cost bounds* (`Cost`/`Cycles`) |
| **Classical Oracles (`CALL`, 10)** | `O_SIMP` `O_RING` `O_LIA` `O_SAT` `O_SMT` `O_AUTO` `O_TEST` `O_FUZZ` `O_BENCH` `O_SYNTH` | **The force multiplier:** delegates algebraic grinding (`O_RING`/`O_LIA`), SAT/SMT (`O_SMT`), fast counterexample fuzzing (`O_FUZZ`), and real hardware timing (`O_BENCH`) to classical tools |

---

### What a real-world trace looks like (synthesizing & proving a branchless bit-hack)

Here is the exact language discovering a faster bitvector routine, getting rejected by a counterexample witness, backtracking, and formally proving equivalence via SMT:

```text
GOAL  ?0 : (sig (pi (BV 32) (BV 32)) (lam (pi (BV 32) (BV 32)) (And (pi (BV 32) (Eq (BV 32) (#1 #0) (L0 #0))) (lt (Cost #1) 4))))
OK
TRY   ?0 := (pair (lam (BV 32) (sub (bxor #0 (shr #0 1F)) (shr #0 1F))) ?1)
OK    [ ?1 : (And (pi (BV 32) (Eq (BV 32) (@0 #0) (L0 #0))) (lt (Cost @0) 4)) ; ]
CALL  O_FUZZ (pi (BV 32) (Eq (BV 32) (@0 #0) (L0 #0)))
FAIL  E_TEST WIT 80000000
LEARN L1 : (Not (Eq (BV 32) (@0 80000000) (L0 80000000))) := (CALL O_TEST @0)
BACK  ?0
TRY   ?0 := (pair (lam (BV 32) (bxor (add #0 (shr #0 1F)) (shr #0 1F))) ?1)
OK    [ ?1 : ... ; ]
CALL  O_SMT (pi (BV 32) (Eq (BV 32) (@0 #0) (L0 #0)))
OK
CALL  O_BENCH @0
RES   3
STEP  @1 := (pair (CALL O_SMT ...) (CALL O_LIA (lt 3 4)))
TRY   ?1 := @1
OK
QED
OK
```

Notice what happened in ~120 tokens: the LLM proposed a candidate bitvector formula, `O_FUZZ` instantly found the signed-min edge case (`0x80000000`), the LLM `LEARN`ed the failure, rolled back (`BACK`), tried a fixed formula, proved it for all $2^{32}$ inputs via `O_SMT`, verified its cost via `O_BENCH`, and closed the proof with `QED`.

---

Here is the complete specification for all **62 standard library tokens** across the 5 modules, including their type signatures, semantics, and kernel behavior.

---

### 1. Logic & Equality (10 tokens)

Most of these are definable from core `pi`/`sig`/`Eq`/`Bot`, but giving them 1 token each saves huge proof boilerplate.

| Token | Signature / Form | Meaning & Details |
| :--- | :--- | :--- |
| `And` | `(And P Q) : Prop` | Logical conjunction ($P \land Q$). Introduced via `(pair p q)`, eliminated via `fst`/`snd`. |
| `Or` | `(Or P Q) : Prop` | Logical disjunction ($P \lor Q$). Inductive with two constructors (`ctor 0` = left, `ctor 1` = right); eliminated via `match`. |
| `Not` | `(Not P) : Prop` | Logical negation ($\neg P$), defined as `(pi P Bot)`. |
| `Iff` | `(Iff P Q) : Prop` | Bi-implication ($P \leftrightarrow Q$), defined as `(And (pi P Q) (pi Q P))`. |
| `Exists` | `(Exists A P) : Prop` | Existential quantifier ($\exists x : A,\, P\,x$) living in `Prop` (proof-irrelevant witness, unlike computational `sig`). |
| `Dec` | `(Dec P) : (Type 0)` | Decidability witness for `P : Prop` — an inductive type carrying either a proof of `P` or a proof of `(Not P)`. Bridges `Bool` computation and `Prop` logic. |
| `cong` | `(cong f eq)` | Congruence of equality: from `(Eq A x y)`, produces `(Eq B (f x) (f y))`. |
| `sym` | `(sym eq)` | Symmetry of equality: from `(Eq A x y)`, produces `(Eq A y x)`. |
| `trans` | `(trans eq1 eq2)` | Transitivity of equality: from `(Eq A x y)` and `(Eq A y z)`, produces `(Eq A x z)`. |
| `decide` | `(decide P)` | Reflection rule: if `P : Prop` has a kernel-synthesized `Dec P` instance that evaluates to true, produces a proof of `P` directly (lets finite checks close goals in 1 step). |

---

### 2. Numbers & Bitvectors (16 tokens)

Operators are **type-indexed** (the kernel infers the numeric domain from expected type or first argument, avoiding separate `nat_add`/`int_add`/`bv_add` tokens).

| Token | Signature / Form | Meaning & Details |
| :--- | :--- | :--- |
| `Nat` | `Nat : (Type 0)` | Arbitrary-precision natural numbers ($0, 1, 2, \dots$). Kernel represents literals in binary/GMP internally while exposing Peano induction via `rec`. |
| `Int` | `Int : (Type 0)` | Arbitrary-precision signed integers ($\mathbb{Z}$). |
| `Rat` | `Rat : (Type 0)` | Exact rational numbers ($\mathbb{Q}$), stored in reduced numerator/denominator form. |
| `BV` | `(BV w) : (Type 0)` | Fixed-width `w`-bit vector ($\mathbb{Z}/2^w\mathbb{Z}$), where `w : Nat`. Core type for crypto, compilers, RTL hardware, and GPU kernels. |
| `add` | `(add x y)` | Addition on `Nat`, `Int`, `Rat`, or wrapping modulo-$2^w$ addition on `(BV w)`. |
| `sub` | `(sub x y)` | Subtraction: truncating (`max(0, x-y)`) on `Nat`, exact on `Int`/`Rat`, wrapping mod-$2^w$ on `(BV w)`. |
| `mul` | `(mul x y)` | Multiplication on `Nat`, `Int`, `Rat`, or wrapping mod-$2^w$ on `(BV w)`. |
| `div` | `(div x y)` | Division (floor/unsigned on `Nat`/`BV`, truncated toward zero on `Int`, exact on `Rat`). Totalized with `div x 0 = 0` so expressions never require side-proofs just to type-check (standard Lean/Coq convention). |
| `mod` | `(mod x y)` | Remainder/modulo paired with `div` on `Nat`, `Int`, `(BV w)`; totalized with `mod x 0 = x`. |
| `lt` | `(lt x y)` | Strict order ($x < y$); returns `Bool` in computational contexts or `Prop` in proposition contexts (unsigned on `BV`; signed comparisons expressible via MSB flip or `Int` cast). |
| `le` | `(le x y)` | Non-strict order ($x \le y$), same `Bool`/`Prop` overloading as `lt`. |
| `band` | `(band x y)` | Bitwise AND on `(BV w)` (or `Nat` bitmasks) and logical AND on `Bool`. |
| `bor` | `(bor x y)` | Bitwise OR on `(BV w)` / logical OR on `Bool`. |
| `bxor` | `(bxor x y)` | Bitwise XOR on `(BV w)` / logical XOR on `Bool`. |
| `shl` | `(shl x k)` | Left bit-shift of `(BV w)` (or `Nat`) by `k` bits (zero-filled on the right). |
| `shr` | `(shr x k)` | Right bit-shift of `(BV w)` (logical zero-fill when `x` is unsigned `BV`; arithmetic sign-extending when applied via signed `Int` or explicit sign mask—or parameterized by a flag/type). |

---

### 3. Collections & Graphs (15 tokens)

Operations (`len`, `get`, `set`, `map`, `fold`, `slice`) are polymorphic over the container type via kernel type-inference.

| Token | Signature / Form | Meaning & Details |
| :--- | :--- | :--- |
| `List` | `(List A) : (Type 0)` | Standard singly-linked inductive list of elements of type `A`. |
| `Vec` | `(Vec A n) : (Type 0)` | Length-indexed vector of `n : Nat` elements of type `A`. Enables compile-time bounds safety in dependent types. |
| `Array` | `(Array A) : (Type 0)` | Random-access flat sequence (logically isomorphic to `(sig Nat (Vec A))`, implemented as contiguous array in `EVAL`/`O_BENCH`). |
| `Map` | `(Map K V) : (Type 0)` | Finite partial map from keys `K` to values `V` (used for symbol tables, memory heaps, SMT array models). |
| `Set` | `(Set A) : (Type 0)` | Mathematical set / predicate `(pi A Prop)` (or finite decidable set when `A` is finite/decidable). |
| `Graph` | `(Graph V E) : (Type 0)` | Directed/labeled graph with vertex set `V` and edge relation/adjacency `E` (covers combinatorics, scheduling, circuit netlists, planning). |
| `nil` | `nil` | Empty container (`List`, `Vec _ 0`, `Array`, `Map`, `Set`). |
| `cons` | `(cons x xs)` | Prepend element `x` to a `List` or `Vec` (incrementing `Vec`'s length index `n` to `n+1`). |
| `len` | `(len xs) : Nat` | Number of elements/entries in a `List`, `Vec`, `Array`, `Map`, `Set`, or vertex count of a `Graph`. |
| `get` | `(get xs i [pf])` | Element lookup. On `Vec A n`, takes a proof `pf : (lt i n)` (guaranteed in-bounds); on `Array`/`List`/`Map`, takes a default or returns an optional/totalized value. |
| `set` | `(set xs i v)` | Pure functional update returning a new `Vec`, `Array`, or `Map` with index/key `i` mapped to `v`. |
| `map` | `(map f xs)` | Applies function `f : A -> B` elementwise across `List`, `Vec`, or `Array` (preserving length on `Vec`). |
| `fold` | `(fold f init xs)` | Left structural fold reducing a collection with accumulator `init` and step function `f`. |
| `zip` | `(zip xs ys)` | Pairs elements of two `List`/`Vec`/`Array`s into a collection of `(pair a b)` (enforces equal length on `Vec`). |
| `slice` | `(slice xs lo hi)` | Sub-sequence from index `lo` (inclusive) to `hi` (exclusive); essential for tensor tiling, GPU kernels, and divide-and-conquer proofs. |

---

### 4. Verification, Concurrency & Cost Semantics (11 tokens)

These tokens let TraceTT directly state **systems verification**, **distributed protocol safety**, **planning**, and **algorithm performance** goals.

| Token | Signature / Form | Meaning & Details |
| :--- | :--- | :--- |
| `Mem` | `Mem : (Type 0)` | Abstract byte- or word-addressed heap/memory model (`Map Addr Word` + allocation/ownership metadata for OS kernels & C/Rust-like code). |
| `State` | `(State S A) : (Type 0)` | Stateful computation `S -> (pair A S)` (models registers, cache, heap, or puzzle board states). |
| `StepRel` | `(StepRel S) : (Type 1)` | Small-step transition relation `(pi S (pi S Prop))` defining valid atomic moves (CPU instructions, network messages, Sokoban moves, protocol steps). |
| `Reach` | `(Reach R s0 s1) : Prop` | Reflexive-transitive closure ($R^*\,s_0\,s_1$): `s1` is reachable from `s0` in 0 or more steps of `StepRel` `R`. |
| `Inv` | `(Inv R s0 P) : Prop` | Safety invariant: `∀ s, (Reach R s0 s) -> (P s)`. The central obligation in OS, concurrency, and protocol verification. |
| `Pre` | `(Pre P prog Q) : Prop` | Hoare-triple precondition wrapper (or `Pre`/`Post` pair specifying `{P} prog {Q}` partial/total correctness). |
| `Post` | `(Post prog Q) : Prop` | Postcondition predicate asserting that every terminating result/final state of `prog` satisfies `Q`. |
| `Perm` | `(Perm xs ys) : Prop` | Multiset permutation relation: `xs` and `ys` contain the exact same elements with the same multiplicities (essential for sorting & memory/resource conservation proofs). |
| `Cost` | `(Cost term) : Nat` | Abstract static/symbolic operation count (e.g., AST/instruction/FLOP count) of a term under the kernel's cost model—provable inside `Prop`! |
| `Cycles` | `(Cycles term) : Nat` | Empirical/hardware cycle count (or latency metric) populated/queried via `O_BENCH` for real-world CUDA/CPU kernel optimization. |
| `Eqv` | `(Eqv f g) : Prop` | Behavioral/observational equivalence between two programs or state machines (e.g., extensional function equality or bisimulation—used to prove a fast optimized kernel matches a simple reference spec). |

---

### 5. Classical Oracles (`CALL <Oracle> <Term>`, 10 tokens)

These are **not** ordinary functions—they are invoked via `CALL` so the LLM delegates mechanical grinding to classical tools. They fall into three distinct **trust tiers**:

#### Tier A — Kernel-Verified Oracles *(zero added trust base; kernel checks their proof certificate)*
| Token | Input | Reply & Details |
| :--- | :--- | :--- |
| `O_SIMP` | Term or `Eq` goal | Rewrites/simplifies using standard algebraic identities and all currently `LEARN`ed equational lemmas (`L*`). Returns `RES <simplified>` or closes an `Eq` goal with `OK`. |
| `O_RING` | Equality over a ring | Commutative-ring / polynomial normalizer (handles arbitrary polynomial algebra on `Int`, `Rat`, `BV w` mod $2^w$). |
| `O_LIA` | Presburger formula | Linear integer/natural arithmetic decision procedure (like Lean's `omega`). Solves bounds, array-index proofs, and `Cost` inequalities in milliseconds. |
| `O_SAT` | Propositional CNF/formula | Industrial CDCL SAT solver (e.g., Kissat/CaDiCaL). Returns `OK` (with kernel-checked LRAT UNSAT proof) or `FAIL E_CONF WIT <assignment>` (satisfying counterexample). |
| `O_AUTO` | Simple `Prop` goal | Depth-bounded classical proof search (congruence closure + intro/apply over local `@*` and `L*`). Closes trivial 2–5 step obligations so the LLM doesn't burn tokens on glue code. |

#### Tier B — SMT / Hardware Oracles *(proof-reconstructed where supported, or explicitly tracked axioms)*
| Token | Input | Reply & Details |
| :--- | :--- | :--- |
| `O_SMT` | First-order + theory formula | SMT solver (Z3 / cvc5) covering bitvectors (`BV`), arrays (`Map`), EUF, and arithmetic. Returns `OK` (ideally reconstructing an Alethe/LFSC certificate for the kernel) or `FAIL E_CONF WIT <model>`. |
| `O_BENCH` | Closed executable term | Compiles and benchmarks the term on target hardware (CPU/GPU/simulator) on representative inputs. Returns `RES <Cycles>` (cannot fabricate `Prop` proofs of functional correctness—only supplies empirical performance numbers). |

#### Tier C — Untrusted Search & Refutation Oracles *(never trusted for proofs; only produce witnesses or candidates)*
| Token | Input | Reply & Details |
| :--- | :--- | :--- |
| `O_TEST` | Executable predicate + concrete input | Runs a deterministic unit test / assertion outside the context window. Returns `OK` or `FAIL E_TEST WIT <actual_vs_expected>`. |
| `O_FUZZ` | Universally quantified executable spec | High-speed property-based fuzzer (QuickCheck / AFL-style, testing thousands of edge/random inputs like `0`, `-1`, `INT_MIN`, empty lists). Returns `OK` (passed budget—*not* a proof!) or `FAIL E_TEST WIT <minimal_counterexample>` (which *is* a kernel-verifiable disproof!). |
| `O_SYNTH` | Small spec + tiny AST bound | Classical enumerative/SyGuS micro-synthesizer for tiny sub-expressions (≤ 6 AST nodes, e.g., finding a missing bitmask or linear loop bound). Returns `RES <candidate>` which the LLM must still `TRY` and verify. |

---

### Two Subtle Design Notes Across the Stdlib
1. **Why `O_FUZZ` + `O_SMT` together matter so much:** In real synthesis traces, `O_SMT` can take seconds or time out on a broken candidate, whereas `O_FUZZ` kills 95% of wrong `TRY` proposals in <1 millisecond with a shrunk counterexample (`WIT`) that the LLM immediately `LEARN`s and avoids on the next `TRY`.
2. **Type-class dispatch without extra tokens:** Polymorphic ops (`add`, `lt`, `get`, `len`, `map`) don't need explicit type-class dictionary terms in the LLM's token stream—the kernel inserts the canonical instance for built-in types (`Nat`, `Int`, `Rat`, `BV`, `List`, `Vec`, `Array`, `Map`) automatically during type-checking, keeping the trace minimal.
