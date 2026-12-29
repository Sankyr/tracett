# TraceTT — Codebase Walkthrough & Milestone Guide

**TraceTT** tests whether a **~10M-parameter pure-reasoning transformer** trained from scratch can perform deep formal search, self-correction, and verified synthesis when paired with a **1-byte (256-token) symbolic language**, a **3-zone transactional search machine**, and **fast deterministic local verifiers/oracles**.

> **Who this README is for:** You have read the frozen specification ([`docs/tracett_v11_spec.md`](docs/tracett_v11_spec.md)), understand *what* TraceTT's language and 3-zone protocol do, and want to understand *how* the code actually implements a programming language, typechecker, evaluator, oracle bridge, and search machine—even if you have **never built a programming language or compiler before**.

The walkthrough is organized around the project's **6 milestones** so you can track both what exists today and what comes next.

---

## Quickstart & Repository Map

### Running the Test Suites

```bash
# 0. Build the Lean 4 Track-B backend server (Milestone 5, pure Lean 4 core, no Mathlib)
(cd lean && lake build)

# 1. Run all Rust kernel, worked-example (Track A + Track B), & soundness/DoS tests (30 tests, ~0.5s)
cargo test --offline -p tracett-core

# 2. Run the full Milestone 2 differential fuzzing gate (100K ground + 20K quantified)
cargo run --release --offline -p tracett-core --bin diff_fuzz -- --ground 100000 --quant 20000

# 3. Rebuild & install the Python extension into .venv (after editing Rust)
.venv/bin/maturin develop --offline --manifest-path crates/tracett-py/Cargo.toml

# 4. Run the full Python test suite on CPU (106 tests: 65 Track-A/Joint + 41 Track-B/Joint/Search/Controls/Phase6.3, ~28s)
CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -v

# 5. Stage-1 SFT pipeline (Milestone 3 Track A & Milestone 5.3 Track B)
.venv/bin/python -m tracett_lm.datagen --out-dir data/sft_v1 --n-train 20000 --n-val 1000 --n-eval 500 --seed 42
.venv/bin/python -m tracett_lm.datagen_track_b --out-dir data/track_b_v1 --n-train 12000 --n-val 600 --n-eval 500 --n-ood-eval 180 --seed 503 --workers 4
.venv/bin/python -m tracett_lm.sft --data-dir data/track_b_v1 --out checkpoints/sft_track_b_plain_12l_256d.pt \
  --arch 12l_256d --no-mudd --no-xsa --epochs 8 --batch-size 8 --grad-accum 2 --block-size 2048 --warmup-steps 150 --compile --device cuda
.venv/bin/python -m tracett_lm.eval_track_b --checkpoint checkpoints/sft_track_b_plain_12l_256d.pt \
  --data-dir data/track_b_v1 --out-json checkpoints/exp09_track_b_sft.json --device cuda

# 6. Stage-2 Sign-Aware GRPO & Scientific Ablations (Milestone 4 Track A & Milestone 5.4 Track B)
.venv/bin/python -m tracett_lm.grpo --sft-checkpoint checkpoints/sft_12l_256d.pt \
  --out checkpoints/grpo_sign_aware.pt --eval-exclude data/sft_v1/eval_problems.jsonl \
  --rollback-mode sign_aware --steps 40 --problems-per-step 4 --group-size 4 --device cuda
.venv/bin/python -m tracett_lm.grpo --sft-checkpoint checkpoints/sft_track_b_plain_12l_256d.pt \
  --out checkpoints/grpo_track_b_plain_12l_256d.pt --backend lean --wit-policy latest_1 \
  --rollback-mode sign_aware --curriculum track_b_ood --eval-exclude data/track_b_v1/eval_problems.jsonl \
  --eval-exclude data/track_b_v1/ood_eval_problems.jsonl --steps 50 --problems-per-step 3 --group-size 16 \
  --lr 4e-5 --kl-beta 0.015 --entropy-coef 0.005 --rollout-temps 0.9,1.25 --post-ban-temp 1.3 --device cuda
.venv/bin/python -m tracett_lm.eval_phase54 --device cuda

# 7. Launch the Interactive Local TraceTT Language Workbench (Track A Rust + Track B Lean 4, http://127.0.0.1:8765)
.venv/bin/python -m tracett_lm.workbench --host 127.0.0.1 --port 8765
```

### Directory Layout

```text
TraceTT/
├── README.md                           # You are here
├── PROJECT_HANDOFF.md                  # Architecture decisions & non-negotiable invariants
├── Cargo.toml                          # Rust workspace root (tracett-core + tracett-py)
├── pyproject.toml                      # Python package + maturin Rust extension config
├── docs/
│   ├── tracett_v11_spec.md             # Frozen v11 specification
│   ├── MILESTONE5_HANDOFF.md           # Milestone 5 Track-B Lean 4 implementation plan
│   ├── MILESTONE6_HANDOFF.md           # Milestone 6 Joint RLVR, test-time search, lemma invention, & scaling plan
│   ├── BACKLOG.md                      # Deferred design ideas & future ablations (with trigger conditions)
│   ├── experiments/                    # Experiment & ablation reports (01–14)
│   └── archive/                        # Historical v2–v10 specs & reference model_template.py (read-only)
├── lean/                               # Pure Lean 4 core Track-B MetaM server (zero Mathlib)
│   ├── lean-toolchain                  # Pinned Lean 4 toolchain (`leanprover/lean4:v4.37.1`)
│   ├── lakefile.toml                   # Lake build config (`tracett-lean` executable)
│   ├── TraceTT.lean                    # Library root
│   └── TraceTT/
│       ├── Prelude.lean                # Closed v11 stdlib (Nat/Int/BV/List/Reach/Inv/Eqv + rfl gates)
│       └── Server.lean                 # Persistent multi-session Lean 4 MetaM stdio RPC server
├── crates/
│   ├── tracett-core/                   # Rust Track-A kernel, Track-B Lean client, & 3-zone search machine
│   │   ├── src/
│   │   │   ├── vocab.rs                # 252-token 1-byte vocabulary & tokenizer
│   │   │   ├── ast.rs                  # Surface AST (what the parser produces)
│   │   │   ├── backend.rs              # `KernelBackend` trait + warm sharded `LeanWorkerPool` client
│   │   │   ├── parser.rs               # Strictly LL(2) parser + canonical/cap checks
│   │   │   ├── printer.rs              # Canonical token printer + cap(expr, 64) for BAN
│   │   │   ├── core_term.rs            # Internal Core IR + De Bruijn shift/subst
│   │   │   ├── check.rs                # Bidirectional typechecker & elaborator
│   │   │   ├── eval.rs                 # Fuel-bounded evaluator, conversion, & decide
│   │   │   ├── fuzz.rs                 # O_FUZZ counterexample fuzzer
│   │   │   ├── smt.rs                  # O_SMT SMT-LIB2 encoder + in-process Z3 FFI
│   │   │   ├── machine.rs              # 3-zone transactional search machine (BACK/BAN/WIT + WitPolicy)
│   │   │   ├── mask.rs                 # 256-token LL(2) + scope/arity logit mask (Track A + Track B)
│   │   │   └── bin/diff_fuzz.rs        # 100K ground + 20K quantified differential fuzzer
│   │   └── tests/
│   │       ├── milestone1.rs           # Rust Track-A worked-example & invariant tests (10 tests)
│   │       ├── soundness_and_dos.rs    # Negative soundness, isolation, & anti-DoS gate (10 tests)
│   │       └── milestone5_track_b.rs   # Rust Track-B Lean 4 gate (6.2/6.3/6.6/6.7/6.9, mid-branch LEARN, soundness, WitPolicy, bench; 10 tests)
│   └── tracett-py/
│       └── src/lib.rs                  # PyO3 Python bindings (`Session(backend="track_a"|"lean", wit_policy=...)`, GIL-released)
├── python/
│   └── tracett_lm/                     # ~10M PyTorch/Triton LM, SFT, GRPO, & ablations (Milestones 3–4)
│       ├── model.py                    # TraceTTLM (MUDD, XSA, QK-Norm, RoPE, SwiGLU, KV-cache)
│       ├── optim.py                    # FastMuon (Newton-Schulz) + AdamW split + WSD schedule
│       ├── datagen.py                  # Procedural BV superopt traces + prefix-dedup SFT shards (Track A + B)
│       ├── datagen_track_b.py          # Procedural Track-B Lean 4 proof families, OOD templates, & forced-recovery builder
│       ├── sft.py                      # Packed masked Stage-1 SFT trainer (fp16/CUDA/compile)
│       ├── eval_bench.py               # KV-cached logit-masked rollout solver & benchmark
│       ├── eval_track_b.py             # Experiment 09 Track-B full-set ID/OOD & Hybrid WIT ablation runner
│       ├── lean_bench_transfer.py      # 30 core + 105 extended real Lean 4 Init/miniF2F/Inv transfer theorems (0-axiom audited)
│       ├── souper_transfer.py          # 52 external LLVM InstCombine / Souper BV superoptimization targets
│       ├── eval_phase54.py             # Experiment 10 Track-B GRPO head-to-head & Lean 4 transfer evaluator
│       ├── joint_ab.py                 # Experiment 11 Joint Track A+B balanced shard builder & unified evaluator
│       ├── eval_phase61.py             # Experiment 12 Joint Track A+B GRPO, zero-axiom, & k_fail=4 evaluator
│       ├── eval_phase62b.py            # Experiment 13b Reviewer Controls (Unmasked decoding + Step-Matched Track-B SFT)
│       ├── eval_phase63.py             # Experiment 14 Powered Transfer + v2 LEARN/EVAL/External-Transfer evaluator
│       ├── search.py                   # Phase 6.2 GPU-batched test-time search (Best-of-N, BAN Escalation, Verifier BFS-Tree)
│       ├── grpo.py                     # Stage-2 Sign-Aware Rollback GRPO + Track A/B/Joint curricula & forced-fail seeding
│       ├── ablations.py                # Unified 4-ablation harness, Wilson CIs, & exact McNemar's tests
│       ├── fullset_eval.py             # Full-set tight-CI native greedy evaluation & paired stats CLI
│       ├── workbench.py                # Interactive HTTP workbench backend (Track A + Lean 4 Track B), pretty-printer, & model assistant
│       └── workbench_ui.py             # Self-contained HTML/CSS/JS UI for the TraceTT Language Workbench (Rust Track-A / Lean 4 MetaM)
└── tests/
    ├── worked_examples/                # Python PyO3 replay tests (Track A: 6.1/6.4/6.5/6.8; Track B: 6.2/6.3/6.6/6.7/6.9)
    ├── diff_fuzz/                      # Python regression & diff_fuzz smoke tests
    └── lm/                             # CPU unit tests for model/optim, datagen (A+B), SFT, GRPO (A+B+Joint), Joint A+B, search, controls, Phase 6.3, ablations, & workbench (91 tests)
```

---

## The Big Picture: Life of a Single TraceTT Turn

If you have never built a programming language before, the best mental model is an **assembly line**. Every command the model emits (say, `STEP @0 : (Code BV32 BV32) := ...`) passes through a fixed sequence of small, specialized stages:

```text
  Raw text or 1-byte IDs
          │
          ▼  [1. Tokenizer: vocab.rs]
  Vec<Token>  (flat list of 1-byte enum values 0..251)
          │
          ▼  [2. Parser: parser.rs → ast.rs]
  Cmd / SurfaceTerm  (tree matching exactly what was written)
          │
          ▼  [3. Elaborator / Typechecker: check.rs → core_term.rs]
  CoreTerm / CoreCode  (cleaned-up, explicitly typed internal tree)
          │
          ├──────────────────┬──────────────────┐
          ▼                  ▼                  ▼
   [4a. Evaluator]     [4b. O_FUZZ]       [4c. O_SMT]
      (eval.rs)         (fuzz.rs)          (smt.rs → libz3.so)
          │                  │                  │
          └──────────────────┴──────────────────┘
                             │
                             ▼  [5. Search Machine: machine.rs]
               Updates Zone 1/2/3, proof tree, focus, & rollback marks
                             │
                             ▼  [6. Printer: printer.rs → vocab.rs]
                 Reply tokens (`OK`, `RES`, `FAIL`, `BAN`)
```

And in reverse—*before* the LLM even picks its next byte—[`mask.rs`](crates/tracett-core/src/mask.rs) inspects the current `SearchMachine` state + tokens generated so far and outputs a 256-entry boolean mask blocking syntactically or scope-illegal tokens.

---

## Milestone 0 — Environment & Workspace Bootstrap *(Complete)*

**Goal:** Set up a fast hybrid Rust + Python repository so the verification kernel runs at native Rust speed while model training runs on PyTorch/CUDA/Triton.

### Why Two Languages?
- **Rust (`crates/tracett-core`)** runs the kernel, evaluator, fuzzer, Z3 bridge, and logit mask. During Stage-2 RL (GRPO), we need thousands of rollouts per second with microsecond step latency and tiny RAM per worker—something pure Python is too slow for.
- **Python (`python/tracett_lm`)** runs PyTorch + Triton on the GPU (local RTX 2070 SUPER, 8 GB VRAM) for training the ~10M-parameter transformer.
- **PyO3 + `maturin` (`crates/tracett-py`)** compiles the Rust crate directly into a native Python extension module (`tracett_core.so`). From Python's perspective, calling the Rust kernel is just an in-process function call with zero HTTP/IPC overhead.

### Key Files
- [`Cargo.toml`](Cargo.toml): Declares the Cargo workspace containing `tracett-core` and `tracett-py`.
- [`pyproject.toml`](pyproject.toml): Configures `maturin` as the build backend so `.venv/bin/maturin develop` builds both the Rust extension (`tracett_core`) and the Python package (`tracett_lm`).
- [`.gitignore`](.gitignore): Keeps compiled Rust artifacts (`target/`), `.venv/`, checkpoints, and cache folders out of git.

---

## Milestone 1 — `v1.0-alpha` Rust Track-A Kernel & Python Bindings *(Complete)*

**Goal:** Build the complete vertical slice for Track A (combinational bitvector/arithmetic circuit synthesis over `BV8`/`BV16`/`BV32`/`BV64`, `Bool`, `Nat`, `Int`, non-dependent `sig`, `Code`/`run`/`cost`/`c_let`/`c_app`, `Eqv`, `decide`, `O_FUZZ`, and Z3 `O_SMT`) and verify Spec Examples **6.1, 6.4, 6.5, and 6.8** end-to-end in both Rust and Python.

Below is a file-by-file tour through all 5 stages of Milestone 1.

---

### Stage 1: Front-End — Turning Text into Structured Trees

#### 1. [`crates/tracett-core/src/vocab.rs`](crates/tracett-core/src/vocab.rs) — The Lexer / Tokenizer
In most languages, a **lexer** turns raw characters into tokens (keywords, identifiers, numbers). TraceTT is unusual because its entire vocabulary is **frozen at 252 tokens** (leaving 4 spare IDs in 1 byte for v2).
- **`enum Token` (`#[repr(u8)]`)**: Every TraceTT symbol—`GOAL`, `(`, `lam`, `BV32`, `@0`, `^0`, `N15`, `O_SMT`, etc.—maps 1-to-1 to a single `u8` byte `0..=251`.
- **`tokenize(&str) -> Result<Vec<Token>, LexError>`**: Scans text into `Vec<Token>`, handling delimiters like `(`, `)`, `[`, `]`, `<`, `>`, `:=`, `;`, `\n`, and recognizing uppercase hex digits (`0..9`, `A..F`) and `-` strictly inside `<...>`.
- **`detokenize(&[Token]) -> String`**: Formats tokens back into clean human-readable text (adding spaces between words while keeping `(foo bar)` and `<1F>` tight).

#### 2. [`crates/tracett-core/src/ast.rs`](crates/tracett-core/src/ast.rs) — The Surface AST
An **Abstract Syntax Tree (AST)** is a tree of Rust `enum`s representing the grammatical structure of a program without worrying about parentheses or raw text anymore.
- **`Cmd`**: One variant per TraceTT command (`Goal`, `Focus`, `Intro`, `Step`, `Try`, `Eval`, `Call`, `Learn`, `Back`, `Qed`, plus Track-B placeholders `Ind`, `Rw`, `Unfold`).
- **`SurfaceTerm`** & **`SurfaceCode`**: Represent terms *exactly as written*—for example, `SurfaceTerm::Arrow(a, b)` for `(-> A B)` is kept distinct from `SurfaceTerm::Pi(a, b)` for `(pi A B)`, and `SurfaceTerm::Wildcard` represents `_`.
- **`Reply`**, **`BanBody`**, **`BanRhs`**, **`GoalItem`**, **`WitItem`**: Represent kernel outputs.
- **Anti-DoS constants** at the top of the file (`MAX_BV_WIDTH = 4096`, `MAX_FTYPE_ARITY = 64`, `MAX_NBE_STEPS = 50_000`, `MAX_BIGINT_BITS = 8_192`, `MAX_SMT_NODES = 50_000`, `BAN_TOKEN_BUDGET = 64`).

#### 3. [`crates/tracett-core/src/parser.rs`](crates/tracett-core/src/parser.rs) — The LL(2) Recursive-Descent Parser
A **parser** reads a flat `Vec<Token>` and constructs an AST (`Cmd` or `Reply`).
- **What "recursive descent" means:** Each grammar rule from Section 3 of the v11 spec becomes one Rust method on `Parser`: `parse_cmd()`, `parse_term()`, `parse_code_expr()`, `parse_nat_lit()`, `parse_bv_width()`, etc. Because terms can contain sub-terms, `parse_term()` calls itself recursively.
- **What "LL(2)" means:** At every decision point, the parser only ever needs to peek at most **2 tokens ahead** (`self.peek()` and `self.peek2()`)—no guessing, no backtracking, guaranteed $O(n)$ time! Why 2 tokens instead of 1? Because when `peek()` is `(`, you need `peek2()` to see whether it's `(lam ...)`, `(bv ...)`, `(c_op ...)`, or a general function call `(f x)`.
- **Canonicality enforcement:** The parser immediately rejects non-canonical forms with `ErrCode::Term` (e.g., `<1>` instead of `N1`, `<0F>` with a leading zero, `(BV N8)` instead of `BV8`, `^+<7>` instead of `^7`) and structural overflows like `(BV <1001>)` with `ErrCode::Unsup`.

#### 4. [`crates/tracett-core/src/printer.rs`](crates/tracett-core/src/printer.rs) — Canonical Printer & `cap(expr, 64)`
The reverse of the parser: turns `Cmd`, `Reply`, `SurfaceTerm`, and `SurfaceCode` back into canonical `Vec<Token>` (and strings via `reply_to_string`).
- **`emit_nat` / `emit_bv_width` / `emit_slot` / etc.**: Always emit canonical forms (`0..15` → `N0..N15`, `8/16/32/64` → `BV8`/`BV16`/`BV32`/`BV64`).
- **`cap_term(term, budget = 64)`**: When `BACK` records a failed attempt in a `BAN` tombstone, a giant expression must not blow up the context window. `cap_term` counts tokens and iteratively replaces the deepest compound subtrees—and any single oversized leaf (like an 80-hex-digit literal)—with `_` until the entire printed `Term` fits in `<= 64` tokens while remaining **100% valid under the LL(2) grammar**.

---

### Stage 2: Core IR & Bidirectional Typechecker

#### 5. [`crates/tracett-core/src/core_term.rs`](crates/tracett-core/src/core_term.rs) — The Internal Core IR
Why does a language implementation have **two** ASTs (`SurfaceTerm` and `CoreTerm`)?
Because surface syntax is full of conveniences for humans/LLMs (`_`, overloaded `add`, non-binding `->`, multi-argument `(f a b c)`), whereas the evaluator and oracles want a **small, explicit, unambiguous** representation:
- `(-> A B)` desugars into `CoreTerm::Pi(A, B.shift(1, 0))` (so there is only one function-type constructor internally).
- Overloaded `(add x y)` becomes `CoreTerm::BinOp(BinOpKind::Add, Carrier::Bv(32), x, y)` (carrying its resolved `Carrier` explicitly!).
- Multi-arg `(f a b)` becomes curried `App(App(f, a), b)`.
- Wildcards `_` in `(Eq _ x y)` or `(Eqv _ _ f g)` are replaced by the actual inferred types.
- **`FType`** (`Bool`, `Nat`, `Int`, `Bv(u32)`, `Sig(Box<FType>, Box<FType>)`) represents first-order circuit/SMT value types, with `.arity()` (enforcing `<= 64`) and `.flatten()` (turning nested `sig` pairs into flat scalar lists).
- **`FVal`** represents concrete ground runtime values of an `FType` (used by `EVAL`, `decide`, `O_FUZZ`, and `WIT`).
- **De Bruijn operations (`shift` & `subst_loc_and_pop`)**:
  - Recall from the spec: `^0` (`Loc(0)`) is the innermost binder (`lam`/`pi`/`let`/`sig`/`ex`), `^1` is the next enclosing binder, etc.
  - When you plug an argument `v` into a lambda body `(lam A body)` (β-reduction), `body.subst_loc_and_pop(&v)` replaces every `Loc(0)` in `body` with `v`, and decrements outer references (`Loc(1) -> Loc(0)`, etc.) because one binder just disappeared.
  - Whenever `v` itself is moved *under* another binder during substitution, `v.shift(1, 0)` increments all free `Loc` indices in `v` by 1 so they don't accidentally get captured by the inner binder!
- **`CoreTerm::to_surface()`**: Converts internal `CoreTerm` back to `SurfaceTerm` for printing replies—printing `Pi(A, B)` as `(-> A ...)` whenever `^0` is not free in `B`, and re-eliding simple types in `Eq`/`Eqv` as `_` so kernel goal headers match the spec verbatim.

#### 6. [`crates/tracett-core/src/check.rs`](crates/tracett-core/src/check.rs) — Bidirectional Typechecker & Elaborator
**Elaboration** is the pass that checks types *and* translates `SurfaceTerm` → `CoreTerm` at the same time.

If you have never written a typechecker before, **bidirectional typechecking** is one of the cleanest ideas in PL design. Instead of one giant complicated inference algorithm, you write **two mutually recursive functions**:
1. **`synth(&mut self, term) -> Result<(CoreTerm, CoreTerm), ErrCode>`** (*synthesis / bottom-up*):
   "I don't know what type to expect—look at `term` and figure out its type."
   Examples: `(bv BV32 N0)` synthesizes `BV32`; `$0` looks up `ctx[0]`; `(add x y)` synthesizes `x` to discover the carrier (`Nat`, `Int`, or `BV32`) and then checks `y` against that same type.
2. **`check(&mut self, term, expected) -> Result<CoreTerm, ErrCode>`** (*checking / top-down*):
   "I *already know* `term` must have type `expected`—push that type downward into `term`."
   Examples: `(pair a b)` doesn't know on its own whether it's a `sig`, `And`, or `ex`, so `check` inspects `expected` and splits it into the expected types for `a` and `b`. Similarly, `CodeExpr` (`(c_op ...)`), `refl`, `decide`, and holes `?1` all work in checking mode.
   Fallback rule: if a term isn't a checking-only form, `check` calls `synth(term)` to get `inferred` and asks the evaluator whether `conv(&inferred, expected)` is true!

Also in `check.rs`:
- **`check_code` / `synth_code`**: Implements the separate `CodeExpr` judgment `Γ; Δ ⊢ e ⇐/⇒ T` (Section 4.5), where `Δ[0]` is `(c_var N0)` (the circuit input) and each `(c_let e1 e2)` pushes `T1` onto `Δ`.
- **`HolePolicy`**: In `GOAL`/`LEARN`/`EVAL`/`STEP` (non-cut), `HolePolicy::Forbidden` rejects any `?h` with `E_TERM`. In `TRY`, `HolePolicy::TryMode` enforces that every `?h` is fresh, linear (used once), monotonic (`?next, ?next+1, ...`), and not placed in a position a sibling hole's type depends on.

---

### Stage 3: Evaluator, Conversion, & `decide`

#### 7. [`crates/tracett-core/src/eval.rs`](crates/tracett-core/src/eval.rs) — Fuel-Bounded NbE & Exact Arithmetic
In a dependently typed language, types can contain computations (like `(Lt (cost @0) N4)`). That means the typechecker needs an **evaluator** to reduce terms and decide whether two expressions are equal (`≡`).

- **Fuel (`EvalCtx::tick()`)**: Every reduction step decrements `fuel` (default `50,000`). If it hits `0`—or if any `BigUint`/`BigInt` exceeds `8,192` bits—it cleanly returns `Err(ErrCode::Fuel)` instead of hanging or OOMing.
- **`whnf` (Weak Head Normal Form)**: Reduces *only the outermost head* of a term until it hits a constructor (`Pair`, `BvLit`, `Pi`, `Lam`, ...) or a stuck neutral variable. It unfolds transparent `@k`/`Lk` bindings (δ), applies lambdas (β), substitutes `let`s (ζ), evaluates concrete primitives and `Code` `run`/`cost` (ι), and applies K-reduction on `Subst`. *Why WHNF instead of full reduction?* Speed! If you just need to check whether a type is a `Pi`, you don't need to evaluate deep inside its body.
- **`normalize`**: Recursively reduces *every* subterm (used by `EVAL` and `decide`).
- **`beta_normalize_goal`**: Reduces β-redexes in newly spawned subgoal headers while keeping `@k`, `Lk`, `Not`, `Iff`, and `Eqv` intact so goal headers stay compact and readable.
- **`conv(a, b)`**: Checks definitional equality `a ≡ b` by taking `whnf(a)` and `whnf(b)` and comparing structurally, including η-rules for functions (`lam`), pairs (`sig`), and `Top`.
- **`eval_decide(prop)`**: Implements the kernel's built-in `decide` tactic—normalizes a ground quantifier-free `Prop` over `EqType` comparisons (`Eq`, `Lt`, `Le`, `sLt`, `sLe`) and returns `Ok(())` if `true`, `Err(ErrCode::Conf)` if `false`, or `Err(ErrCode::Unsup)` if symbolic variables remain.
- **Exact Arithmetic Helpers (`eval_binop_val`, `int_euclid_div_mod`, `bv_to_signed`, etc.)**: Written to match SMT-LIB2 bit-for-bit so `EVAL`/`decide` and Z3 never disagree:
  - `BV` `div x 0 = 0`, `mod x 0 = x` (whereas raw SMT `bvudiv x 0` is `~0`!).
  - `BV` `shl`/`lshr`/`ashr` check `k >= w` explicitly (Rust's `<<`/`>>` wraps shift amounts!).
  - `BV` `w = 1` signed comparisons treat `1` as `-1 <s 0`.
  - `Int` `div`/`mod` uses **Euclidean** division (`0 <= r < |y|`), not Rust's truncating `/`.

---

### Stage 4: Classical Oracles (`O_FUZZ` & Z3 `O_SMT`)

#### 8. [`crates/tracett-core/src/fuzz.rs`](crates/tracett-core/src/fuzz.rs) — Counterexample Fuzzer (`O_FUZZ`)
When the model guesses a buggy circuit (like using logical shift `lshr` instead of arithmetic shift `ashr` for branchless ReLU in Example 6.1), `O_FUZZ` finds a concrete counterexample in microseconds without invoking Z3:
1. Unfolds transparent `@`/`L*`/`Eqv` definitions and computes the fixed-point transitive closure `(S_vars, S_hyps)` of context variables and hypotheses.
2. Peels outer `pi` binders (`FType`) and `->` `Prop` premises (matching the exact De Bruijn witness numbering `^(m-1) .. ^0`).
3. Flattens `sig` pair variables into scalar leaves and **iteratively eliminates defining equality premises** `(Eq _ v expr)`—so preconditions like `x = y` don't starve random sampling!
4. If the remaining domain is small (`<= 2,048` points), enumerates **exhaustively**; otherwise runs a deterministic **boundary sweep** (`0`, `1`, `INT_MIN = 2^(w-1)`, `-1`, `INT_MAX`, ...) followed by deterministic seeded random samples (up to `2,048`). That's why Example 6.1 immediately hits `^0 := (bv BV32 <80000000>)` and Example 6.5 hits `^0 := (bv BV32 N0)`.
5. Returns `FAIL E_TEST WIT [...]` on the first falsifying sample, `OK` if all pass with enough valid precondition-satisfying samples (`>= 1` exhaustive or `>= 16` sampled), or `FAIL E_FUEL` if preconditions were vacuous.

#### 9. [`crates/tracett-core/src/smt.rs`](crates/tracett-core/src/smt.rs) — Z3 Backend (`O_SMT`)
`O_SMT` proves (or refutes) first-order `FType` + `Prop` formulas by translating them into **SMT-LIB2** and calling Z3:
- **In-process Z3 FFI (`LibZ3`)**: Uses `libloading` to dynamically open `.venv/.../libz3.so` once and call `Z3_eval_smtlib2_string` directly in-process (~0.1–0.5 ms per BV32 query, thread-safe fresh `Z3_context` per query, with a safe no-op error handler, explicit in-script `(set-option :timeout ...)` + `(set-option :rlimit 1000000)` anti-hang guards, and automatic fallback to the `z3` CLI binary).
- **Sharing-preserving encoding (`SmtEncoder`)**:
  - Translates `let`, `c_let`, and `c_app` into scoped SMT `(let ...)` chains so DAG circuits never suffer exponential blowup.
  - Emits explicit zero-guards on `BV`/`Nat`/`Int` `div`/`mod` and `(>= n 0)` guards on every flattened `Nat` leaf (both Skolemized constants and `forall`/`exists` bound vars).
  - Abstracts minimal quantifier-free non-encodable `FType` subterms into fresh `uf_*` constants (setting `used_uf = true`).
  - Counts every emitted AST node and aborts with `E_FUEL` above `50,000` nodes.
- **Airtight `E_CONF` vs. `E_TEST` guard**: Classifies every context variable `$j` (ignoring benign unreferenced variables). On Z3 `unsat` → `OK` (and logs the tracked axiom out-of-band). On Z3 `sat`: queries `(get-value ...)` only after confirming `sat`, parses the S-expression model back into canonical `WIT` items, and returns `FAIL E_CONF` **only** when zero unencoded context and zero `UF` abstractions were used—otherwise `FAIL E_TEST` (if `WIT` is non-empty) or `FAIL E_UNSUP`.

---

### Stage 5: The 3-Zone Machine, Logit Mask, & Python Bridge

#### 10. [`crates/tracett-core/src/machine.rs`](crates/tracett-core/src/machine.rs) — The 3-Zone Transactional Search Machine
This is the outer driver that ties everything together into an interactive proof/synthesis session (`SearchMachine`):
- **State (`KernelState`)**: Stores the proof tree (`holes: BTreeMap<usize, HoleInfo>`), the currently focused hole (`focus: Option<usize>`), the monotonic hole counter (`next_hole`), and the out-of-band `tracked_axioms` log. Each `HoleInfo` carries its own `$` context, goal type, tree-scoped live `@`-slots, `touched` flag, and optional `parent_cut_slot`.
- **Three Zones (`zone1`, `zone2`, `zone3`)**:
  - `zone1`: Pre-`GOAL` closed `LEARN`/`CALL Lk` + `GOAL ?0`. Static.
  - `zone2`: Post-`GOAL` closed `LEARN`/`CALL Lk` + root `BAN` tombstones. Append-only.
  - `zone3`: Active proof stack (`Vec<Z3Entry>`). Each committed state-mutating entry stores a `pre_state: KernelState` snapshot taken right *before* the command ran!
- **Why storing `pre_state` makes `BACK` rock-solid**:
  - `BACK @k` or 3-phase `BACK ?h` (`mark_try` → `mark_step` → `mark_cut`) simply finds the target `cut_idx` in `zone3`, restores `self.state = pre_state`, and truncates `zone3`.
  - **Root-emptying rule**: If `zone3[..cut_idx]` has zero prior committed turns, `zone3` is cleared completely and the `BAN` appends permanently to **Zone 2**; otherwise `BAN` appends to `zone3`.
  - **Diagnostic `BAN` construction**: Scans the truncated suffix `zone3[cut_idx..]` for the single winning `FAIL` (`E_CONF`/`E_TEST` > other non-`E_TERM` > `E_TERM`), runs `compact_to_surface()` (inlining once-used discarded `@`-slots, `let`-binding multi-used ones, replacing opaque slots/proofs with `_`) + `cap_term(..., 64)`, and runs `filter_wit()` to attach only in-scope `$j` and Case (a)/(b)-justified `^k` witnesses.
- **DFS focus & local cuts**: Closing a hole propagates its solved term upward into parent holes (or unlocks `@k` when a local cut `STEP @k : T := ?h` completes), advances focus in DFS pre-order, and emits the non-silent branch-jump header `OK [ [ ... ] ?next : Goal ; ]` whenever open holes remain.

#### 11. [`crates/tracett-core/src/mask.rs`](crates/tracett-core/src/mask.rs) — LL(2) + Scope/Arity Logit Mask
During neural decoding, `compute_logit_mask(machine, prefix_tokens) -> [bool; 256]` runs before every sampled token. It replays a lightweight frame stack over the current command line to mask out:
- Spare slots `252..255`, framing tokens, and kernel-reply tokens;
- Illegal opcodes for the current phase (pre-`GOAL`, active `focus`, or all-holes-closed);
- Malformed `<...>` hex literals (leading zeros, single-digit `<F>`, `-` outside `(int ...)`), non-canonical widths (`N8`), and `(Type >= N15)`;
- Out-of-scope `$j`, `^k` (tracking `local_depth` across `lam`/`pi`/`let`/`sig`/`ex` without shifting on `->`), exact fixed arities on core/stdlib forms (`sig`, `pair`, `bv`, `lam`, `pi`, `->`, `let`, `ite`, `Eq`, `Eqv`, `zext`/`sext`/`extract`, `c_op`, `c_var`, `c_const`), out-of-range `(c_var k)`, already-live `@k` at binding sites, non-`?cur` holes at command targets, and non-monotonic `?h` inside `TRY`/`STEP`.

#### 12. [`crates/tracett-py/src/lib.rs`](crates/tracett-py/src/lib.rs) — PyO3 Python Bindings
Wraps `SearchMachine` into a Python class `tracett_core.Session` (`step_str`, `step_tokens`, `snapshot_tokens`, `snapshot_text`, `logit_mask`, `succeeded`, `terminated`, `tracked_axiom_count`) plus `py_tokenize` and `py_detokenize`.

#### 13. Verification Tests
- [`crates/tracett-core/tests/milestone1.rs`](crates/tracett-core/tests/milestone1.rs): Replays Spec Examples **6.1, 6.4, 6.5, and 6.8** token-for-token, checks that `compute_logit_mask` permits *every* gold token and terminating newline, and tests canonical parser rejections, `EVAL == Z3` arithmetic edge cases, `O_FUZZ` equality elimination & vacuity, `O_SMT` `E_CONF` witnesses, `cap(64)` oversized-leaf pruning, solved-cut `BACK`, and `FOCUS` sibling guards.
- [`tests/worked_examples/test_track_a_py.py`](tests/worked_examples/test_track_a_py.py): Runs the same worked examples and mask checks through the compiled Python extension (`import tracett_core`).

---

## Milestone 2 — Pre-RL Verification Gate *(Complete)*

**Goal:** Eliminate any semantic discrepancy, soundness hole, or DoS/hang vector between `EVAL`/`decide` and Z3's `O_SMT` encoder *before* running Stage-2 RL.

### Why Differential Fuzzing Is Mandatory Before RL
In `v1.0-alpha`, `O_SMT` runs in **tracked-axiom mode** (we trust Z3's `unsat` verdict rather than checking an LRAT/Alethe proof inside the kernel). If even *one* operator differs between our Rust evaluator and our SMT-LIB2 encoder—say, `div x 0`, negative Euclidean `mod`, or a missing `Nat >= 0` quantifier guard—an RL policy will rapidly discover how to prove `Bot` and reward-hack every problem.

**Differential fuzzing** catches these bugs automatically: generate hundreds of thousands of gnarly random formulas, run them through **two completely independent implementations** (our Rust evaluator / brute-force truth checker vs. our SMT-LIB2 encoder + Z3), and crash immediately if they ever disagree.

### What Was Built & Verified

1. **[`crates/tracett-core/src/bin/diff_fuzz.rs`](crates/tracett-core/src/bin/diff_fuzz.rs) — Multi-Threaded Two-Tier Differential Fuzzer**
   - **Tier 1 — Ground `EVAL == Z3` (`100,000` formulas):** Generates random edge-case-weighted ground propositions across widths `w ∈ {1, 2, 3, 4, 7, 8, 13, 16, 32, 64}`, boundary literals (`0`, `1`, `INT_MIN`, `INT_MAX`, `-1`), `BV` `div`/`mod` by `0`, `k >= w` shifts, `zext`/`sext`/`extract`/`concat`, negative Euclidean `Int` `div`/`mod`, `ipos`/`ineg`, core `let`, non-dependent `sig`, `ite`, `c_let`, multi-output `c_app`, `run (ite ...)`, and `cost`. Asserts `EvalCtx::eval_ground_prop(p) == solve_smt(p)`.
   - **Tier 2 — Bounded-Domain Exhaustive Quantified `BruteForce == Z3` (`20,000` decided formulas):** Generates 2–3 nested `pi`/`ex` formulas over tiny finite domains (`Bool`, `BV2`, `BV3`, `Nat ∈ {0..3}`, `Int ∈ {-2..2}`, nested `sig`s, core `let`s, and CPS-hoisted `c_app`s under both positive and negative polarities). Notice the key design trick: instead of adding test-only hacks to the SMT encoder, the generator bounds `Nat` directly in the formula via `(Le ^0 N3)` (and `Int` via `-2 <= ^0 <= 2`), which tests our real production `O_SMT` encoder's `>= 0` `Nat` guard end-to-end against a zero-shared-code Rust brute-force evaluator.
2. **[`crates/tracett-core/tests/soundness_and_dos.rs`](crates/tracett-core/tests/soundness_and_dos.rs) — Tier-3 Negative Soundness & Anti-DoS Suite (`10` tests)**
   - Verifies every Track-A soundness and DoS invariant from Spec Section 7: `ex` `fst`/`snd` rejection (`E_TYPE`); `Eq` K-reduction staying neutral under false `N0 = N1`; `> 8,192`-bit repeated-squaring cap, `EVAL` fuel cap, `> 2,048`-token `RES` cap, and `> 50,000`-node `O_SMT` AST cap (`E_FUEL`); `BV > 4096`, `concat > 4096`, `arity > 64`, `> 1024`-hex-digit literals, `Eq` on `Prop`/`Code`, and `pi Prop` rejections (`E_UNSUP`); unencoded context `sat` → `E_TEST`/`E_UNSUP` (never `E_CONF`) while benign unreferenced context preserves `E_CONF`; `CALL Lk := O_SMT` empty-context isolation; mismatched-domain `WIT` non-leakage + curried Case (b) `WIT` attachment; uncle/cut-escape/touched `FOCUS` guards, non-closed `LEARN` rejection, `8`-turn non-mutating cap, and `cap(64)` pruning of 1024-hex leaves.
3. **[`tests/diff_fuzz/test_diff_fuzz_smoke.py`](tests/diff_fuzz/test_diff_fuzz_smoke.py) — Python Regression & Smoke Tests**
   - Locks in regressions discovered during Milestone 2 through `tracett_core.Session` and runs a fast `diff_fuzz` smoke slice under `pytest`.

### Real Bugs Caught & Fixed by Milestone 2
Running the 120K+ fuzzer immediately paid for itself by catching three subtle bugs before RL ever touched the kernel:
1. **`smt.rs::infer_val_ftype` missing `Let` and primitive ops:** Projecting `(fst ...)` / `(snd ...)` out of a core `let` returning a `sig` returned `E_UNSUP` instead of inferring the `sig` type. Fixed to handle all value constructors (`Let`, `Succ`, `Ipos`, `Ineg`, `BinOp`, `Eqb`, `Bnot`, `Zext`, `Sext`, `Extract`, `BvConcat`, `Cost`).
2. **`smt.rs::is_prop_syntax` & `fuzz.rs::is_prop_core` not recursing through `Let`/`Ite`:** Implications `(-> (pi ... (let ...)) ...)` were misclassified as non-`Prop` domains and rejected `E_UNSUP`. Fixed to recurse through `Let` and `Ite`.
3. **Z3 MBQI/NLSAT hang on quantified nonlinear `Int` `div`/`mod`:** `Z3_eval_smtlib2_string`'s internal `cmd_context` ignored `Z3_set_param_value(cfg, "rlimit", ...)`, causing a hard quantified NIA formula to hang past its soft timeout. Emitting `(set-option :timeout ...)` and `(set-option :rlimit 1000000)` directly in the SMT-LIB2 script eliminated hangs completely (offending formula now returns `unknown` → `E_FUEL` in `0.24s`).

### Verified Gate Results
- **Tier 1 (Ground `EVAL == Z3`):** `100,000 / 100,000` passed (`49,291` true, `50,709` false, **0 discrepancies**, 158s on 8 threads) + `5,000 / 5,000` post-`:rlimit` verification pass (`0` discrepancies, `0` unknowns).
- **Tier 2 (Bounded-Domain Quantified `BruteForce == Z3`):** `20,000 / 20,000` decided passed (`11,436` true, `8,564` false, **0 discrepancies**, **0 hangs**, 37.3s on 8 threads; 8 undecidable quantified NIA `div`/`mod` formulas cleanly returned `E_FUEL` = 0.04%).
- **Tier 3 + Re-Verification:** `20 / 20` Rust tests (`milestone1` + `soundness_and_dos`) and `5 / 5` Python `pytest` tests passing after rebuilding `tracett_core`.

---

## Milestone 3 — Track-A Synthetic Pretraining / Stage 1 SFT *(Complete)*

**Goal:** Build the complete **~10M-parameter** transformer, optimizer, procedural Track-A BV search-trace generator, Stage-1 mutation-boundary prefix-deduplicated SFT pipeline, and logit-masked evaluation harness—and verify the entire pipeline end-to-end on the local **RTX 2070 SUPER (8 GB)**.

### What Was Built

1. **[`python/tracett_lm/model.py`](python/tracett_lm/model.py) — ~10M `TraceTTLM` Decoder (Reorganized from `docs/archive/model_template.py`)**
   - Adapts the tuned WikiText-103 architecture archived in [`docs/archive/model_template.py`](docs/archive/model_template.py) for TraceTT's 256-token 1-byte vocabulary and 4K context:
     - **`RMSNorm`** (fp32 variance for fp16 stability on Turing GPUs), **per-head QK-Norm**, **RoPE (`RotaryEmbedding`)**, **SwiGLU FFN**, and **tied 256-token embeddings** (`< 0.7%` of parameters).
     - **MUDD Connections (`MUDDConnection`, Xiao et al., 2025)** (`use_mudd=True`, toggleable for ablations): multiway dynamic dense cross-layer connections producing decoupled Q/K/V/R streams across all prior layer states.
     - **Exclusive Self-Attention (`use_xsa=True`, toggleable)**: per-head projection removing self-value leakage.
     - **Document Packing (`build_doc_positions_and_mask(inputs, bos_id=1)`)**: resets `position_ids` at every TraceTT `<BOS>` (`1`) and applies a block-diagonal causal mask so packed SFT segments never leak attention across episodes.
     - **Incremental KV-Cache (`use_cache=True`)**: supports prefill + single-token/multi-token cached decoding (works cleanly with both `use_mudd=True` and `use_mudd=False` since MUDD mixes per-token across layers).
   - **Presets (`ModelConfig.preset(...)`):** `12l_256d` (**9,999,694 params**), `8l_320d` (**10,402,670 params**, wider-residual ablation), and `tiny_test` (`101,206` params for fast CPU unit tests).

2. **[`python/tracett_lm/optim.py`](python/tracett_lm/optim.py) — `FastMuon` + `AdamW` Hybrid Optimizer**
   - **`FastMuon`**: Newton-Schulz orthogonalized momentum optimizer (`adjust_lr_fn="match_rms_adamw"`) with eager fp32 execution on CPU (for fast unit tests) and lazily `torch.compile`d fp16/bf16 execution on CUDA.
   - **`split_muon_and_adamw_params`**: routes 2D hidden weights to `FastMuon`, and embeddings, 1D norms, and `MUDDConnection` weights to `AdamW`.
   - **`wsd_lr_scale`**: Warmup → Stable → Square-Root Decay LR schedule paired with Muon momentum ramp (`0.85 → 0.95`).

3. **[`python/tracett_lm/datagen.py`](python/tracett_lm/datagen.py) — Procedural Track-A BV Superopt Traces & Prefix-Dedup SFT Shards**
   - Generates canonical v11 problems across **4 families** over `BV8`/`BV16`/`BV32`/`BV64`:
     1. **`unary_bithack`**: branchless ReLU/abs, power-of-2 strength reductions (`mul→shl`, `div→lshr`, `mod→band`), masks, De Morgan & XOR identities.
     2. **`multi_arg_dag`**: 2-arg and 3-arg `sig` DAGs with 1- and 2-level `c_let` sharing and algebraic factoring.
     3. **`cross_width`**: byte/half-word/word swaps and `extract`/`concat`/`zext`/`sext` compositions.
     4. **`modular_cut`**: local cuts (`STEP @0 : ... := ?1`) and modular `c_app` sub-circuit synthesis.
   - **Realistic search + backtracking traces (`mistake_prob=0.55`)**: injects 1–2 kernel-verified `O_FUZZ` `FAIL E_TEST` mistakes before the fix (root `BACK @0`, cut-abort `BACK ?1`, and child `BACK` preserving earlier Zone-3 `STEP`s), plus clean solves and occasional `EVAL` checks.
   - **Exact Stage-1 Mutation-Boundary Prefix-Deduplicated Masking (`extract_sft_segments`)**: replays every command through `tracett_core.Session` asserting **100% `logit_mask` validity** and `succeeded == True`, splits contiguous 3-zone segments strictly at `BACK` / mid-branch `LEARN` mutations, and writes exact per-token loss weights (`0.0` on framing, Zone-1 setup, kernel replies, rolled-back attempts, and surviving pre-mutation Zone-3 commands already trained in an earlier segment; `1.0` strictly on newly-seen surviving commands, `O_FUZZ`/`EVAL`, recovery `BACK`s, and `<EOS>`).
   - Writes strictly disjoint `train.pt`, `val.pt`, and held-out `eval_problems.jsonl`.

4. **[`python/tracett_lm/sft.py`](python/tracett_lm/sft.py) & [`python/tracett_lm/eval_bench.py`](python/tracett_lm/eval_bench.py) — Stage-1 SFT Trainer & Rollout Evaluator**
   - **`PackedSegmentDataset`**: Worst-Fit Decreasing bin-packing of `<BOS>`-prefixed segments into `block_size + 1` blocks (~93.4% packing efficiency) with `<PAD>=0` / `weight=0.0` padding.
   - **`masked_cross_entropy` & `train_sft`**: trains strictly on `weight > 0` tokens with `FastMuon` + `AdamW`, fp16 `GradScaler` on CUDA, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, optional `--compile`, and best-validation checkpoint saving.
   - **`solve_problem` & `evaluate_benchmark`**: runs interactive KV-cached `tracett_core.Session` rollouts with `session.logit_mask(...)` constrained decoding, reporting `pass@1`, `pass@k`, `e_term_rate`, `back_count`, `back_recovery_rate`, `avg_turns_solved`, and per-family breakdowns.

5. **Logit-Mask Hardening Caught by Live Rollouts ([`crates/tracett-core/src/mask.rs`](crates/tracett-core/src/mask.rs))**
   - Running the 100-step GPU smoke checkpoint on held-out `eval_0001` revealed that `mask.rs` had been allowing `)` prematurely inside fixed-arity forms like `(sig A B)`, `(pair a b)`, and `(bv w val)`. Tightened `mask.rs` to enforce exact arities on all core/stdlib fixed-arity forms and rebuilt `tracett_core`.

### Verification & Full Stage-1 SFT Results (RTX 2070 SUPER)
- **Unit & Integration Tests:** **20/20 Rust tests** (0.30s) + **41/41 Milestone-3 Python tests** (CPU-only).
- **Full Stage-1 SFT Run (`12l_256d`, 9,999,694 params, `data/sft_v1`: 20,000 train / 1,000 val / 500 strictly disjoint held-out eval, 33,476 segments / 9.19M tokens / 96.7% packing efficiency):**
  - Trained **8 epochs (2,319 steps)** in **29m20s** on the single RTX 2070 SUPER (`--compile`, `block_size=1024`, `batch_size=16`, `grad_accum=2`, flat **3.21 GB / 8 GB VRAM**).
  - Best validation checkpoint at step 2,000: **`val_loss = 0.0252`**, **`val_ppl = 1.03`**.
  - **Held-out 100-problem greedy (`T=0.0`) benchmark:** **`pass@1 = 89.0%` (`89/100`)**, **`E_TERM = 0.00%` (`0/691` turns)** — **`100.0%`** on `cross_width` (`21/21`), **`100.0%`** on `modular_cut` (`27/27`), **`100.0%`** on `multi_arg_dag` (`26/26`), and **`57.7%`** on `unary_bithack` (`15/26`).
  - Sampling `pass@4` (`T=0.6`, `top_p=0.95`) on the 11 failed `unary_bithack` problems solved `6/11` (with 2 live post-`BACK` recoveries), giving **overall `pass@4 >= 95%` (`95/100`)**.
  - Inspecting the remaining `unary_bithack` misses showed the ~10M model predicted the exact right circuit topology (`add`, `band`/`bor`, `lshr`) and failed only on multi-byte mental hex arithmetic (e.g., `0x7F - 3`, `0x3FFF & 0xAC`), calling `BACK @0` cleanly into `<Z2> BAN ... FAIL E_CONF WIT [...]` before looping on the banned constant—making hard `unary_bithack` the ideal target for Stage-2 Sign-Aware GRPO.

---

## Milestone 4 — Stage-2 Sign-Aware GRPO & Scientific Ablations *(Complete)*

**Goal:** Build and verify the Stage-2 on-policy **Sign-Aware Rollback GRPO** engine, AZR-style Proposer–Solver curriculum, and all **4 core scientific ablations** from `PROJECT_HANDOFF.md` Section 6 on the local RTX 2070 SUPER.

### What Was Built

1. **[`python/tracett_lm/grpo.py`](python/tracett_lm/grpo.py) — On-Policy Sign-Aware Rollback GRPO & AZR Curriculum**
   - **Batched Left-Padded KV-Cached Rollouts (`collect_batched_rollouts`)**: Runs `B = problems_per_step × group_size` live multi-turn `tracett_core.Session` episodes concurrently on GPU/CPU with exact 256-token `logit_mask` constraints, recording compact 32-byte packed masks and exact per-token sampling log-probabilities (`old_logprobs`) at every turn before any subsequent Zone-3 mutation (`BACK` / mid-branch `LEARN`).
   - **Zone-3 Mirroring & `ActionRole` Attribution (`_EpisodeTracker`)**: Mirrors `machine.rs`'s Zone-3 stack and 3-phase `BACK` semantics to classify every turn into `SURVIVING`, `DIAGNOSTIC` (`O_FUZZ`/`EVAL`/`FOCUS`), `RECOVERY_BACK` (rollback whose truncated suffix contained a `FAIL`), `UNFORCED_BACK` (rollback with zero prior `FAIL`), `ROLLED_BACK_ATTEMPT`, or `FAILING_TAIL`.
   - **Sign-Aware Credit Assignment (`compute_turn_weight`)**:
     - When `advantage > 0`: weight `1.0` on `SURVIVING`, `DIAGNOSTIC`, and `RECOVERY_BACK`; weight `0.0` on `ROLLED_BACK_ATTEMPT`, `UNFORCED_BACK`, and `FAILING_TAIL`.
     - When `advantage < 0`: weight `1.0` on `ROLLED_BACK_ATTEMPT`, `UNFORCED_BACK`, `FAILING_TAIL`, and `SURVIVING`; weight `0.0` on `RECOVERY_BACK` and `DIAGNOSTIC` (so negative episodes never teach the model to stop calling `BACK` or `O_FUZZ`).
     - Supports `--rollback-mode naive` (`weight = 1.0` everywhere) for controlled Ablation (d).
   - **Clipped GRPO + Schulman k3 KL (`grpo_update_step`)**: Replays the exact packed sampling masks in `compute_turn_policy_logprobs` (unit-tested to `|new_lp - old_lp| < 1e-4` on-policy parity), applies PPO/GRPO clipping (`clip_eps = 0.2`) + non-negative Schulman k3 KL penalty (`kl_beta = 0.02`) against the frozen Stage-1 SFT reference model, and uses domain-aware verifiable reward (`+1.0` + brevity bonus on kernel-verified `QED`, zero `O_SMT` penalty on opaque BV leaf goals, and anti-repeat-`BAN` / anti-unforced-`BACK` shaping on failures).
   - **AZR Frontier Curriculum (`AZRCurriculum`)**: Generates kernel-verified hard constant-folding & composed `unary_bithack` tasks alongside retention problems across all 4 families, strictly excludes `eval_problems.jsonl`, and maintains a frontier replay buffer (`0 < pass_rate < 1`).

2. **[`python/tracett_lm/ablations.py`](python/tracett_lm/ablations.py) — Unified 4-Ablation Evaluation Harness**
   - Implements `evaluate_policy_batched`, `run_ablation_3zone_vs_flat` (Ablation a), `run_ablation_wit` (`strip_wit_from_tokens`, Ablation b), `run_ablation_arch` (`12l_256d` vs. `8l_320d`, Ablation c), and `run_ablation_grpo_sign_vs_naive` (Ablation d).

3. **[`tests/lm/test_grpo_and_ablations.py`](tests/lm/test_grpo_and_ablations.py) — Milestone 4 & 4.5 CPU Unit Tests (`15` tests; `59/59` repo total)**
   - Verifies the full 6-role × 3-sign credit-assignment truth table, `WIT` stripping, `_EpisodeTracker` `RECOVERY_BACK` vs. `UNFORCED_BACK` relabeling on live `tracett_core.Session` traces, reward monotonicity, **exact on-policy log-prob parity (`max_diff < 1e-4`)** across standard, mixed-temperature (`--rollout-temps`), and post-`BAN` boosted (`--post-ban-temp`) turns, `GradualOODCurriculum` 3-rung stage transitions, AZR exclusion/frontier replay, and end-to-end CPU smoke runs of `train_grpo` and `ablations.py`.

### Experiment Reports (RTX 2070 SUPER)

Detailed tables, training curves, and repro commands live under [`docs/experiments/`](docs/experiments/):

- **[Experiment 01 — Stage-1 SFT (`sft_v1`, `12l_256d`)](docs/experiments/01_stage1_sft_12l_256d.md):** `89.0%` greedy `pass@1` (`100%` on 3 families, `57.7%` on `unary_bithack`), `0.00%` `E_TERM`, failure analysis identifying mental hex arithmetic as the sole bottleneck.
- **[Experiment 02 — Milestone 4 Core Scientific Ablations](docs/experiments/02_milestone4_core_ablations.md):** Full results for all 4 ablations — (d) Sign-Aware vs. Naive Rollback GRPO (confirming `BACK` collapse `8 -> 0` under naive GRPO), (a) 3-Zone vs. Flat CoT (`2.1×` fewer `E_TERM` errors), (b) `WIT` enabled vs. stripped (`2.4×` drop in `BACK` triggering without `WIT`), and (c) `12l_256d` vs. `8l_320d` (`+4.0%` `pass@1` with 403K fewer params).
- **[Experiment 03 — Fresh `sft_v2` (`EVAL` Constant-Folding Offload) & Entropy-Regularized `grpo_v2`](docs/experiments/03_sft_v2_eval_offload_and_grpo_v2.md):** Jumps frozen held-out greedy `pass@1` from `89.0%` → **`98.0%`** (`92.3%` on `unary_bithack`, `97.5%` `pass@4`, `0.00%` `E_TERM`), and `grpo_v2_sign_aware` cuts duplicate `BAN` loops by `57%` (ID) / `41%` (OOD) and halves OOD `E_TERM` (`4.65% -> 2.23%`) with zero entropy collapse.
- **[Experiment 04 — Milestone 4.5: Gradual Compositional OOD RLVR & Post-`BAN` Recovery (`grpo_v3`)](docs/experiments/04_ood_rlvr_curriculum.md):** Starting from `sft_v2` (`G=16`, 3-rung `GradualOODCurriculum`, `--rollout-temps 0.9,1.25`, `--post-ban-temp 1.3`, 2,400 live episodes), boosts disjoint Rung-1 OOD compositions **`71.4% -> 79.5%` `pass@1`** (`75.0% -> 82.1%` `pass@4`; `r1_bor_bor_mul_pow2`: `56.2% -> 100.0%`), lifts frozen OOD 60 greedy `pass@1` **`8.3% -> 10.0%`** (`ood_bithack_mask_compose`: `50% -> 60%`) while eliminating OOD greedy `E_TERM` (`4.65% -> 0.00%`), cuts OOD `dup_ban` by **47%** (`333 -> 175`), unlocks `25` live post-`BACK` recoveries during RL (up to `10/10` in a single batch), and holds **`98.0%` greedy `pass@1` (`0.00%` `E_TERM`)** on frozen `sft_v1`.
- **[Experiment 05 — Forced-Recovery Ablation (3-Zone + `WIT` vs. 3-Zone no-`WIT` vs. Flat CoT)](docs/experiments/05_forced_recovery_3zone_wit.md):** Eval-time perturbation study across 100 stratified held-out forced-recovery problems (`51` `E_TEST` + `49` `E_CONF`, both `post_back` and `pre_back` entries, 24 arms / 6,000 episodes): both `sft_v2` and `grpo_v3` emit `BACK` **`100.0%`** autonomously with **`0.0%`** banned-attempt repetition and recover to **`98.0%` greedy `pass@1`** (`grpo_v3` **`98.5%` `pass@1` / `100.0%` `pass@4`**, `0.00%` `E_TERM`).
- **[Experiment 06 — Matched-Training 3-Zone vs. Flat CoT Multi-Failure Depth Ablation (`k_fail ∈ {0..4}`)](docs/experiments/06_matched_3zone_vs_flat_cot.md):** Trains matched fresh `12l_256d` checkpoints natively on `three_zone` (`val_loss=0.0194`), `three_zone_no_wit` (`0.0197`), and `flat_cot` (`0.0196`) over the exact same `20K` train / `1K` val problems and `1,891,743` target tokens. While matched `flat_cot` ties 3-Zone at in-distribution depths (`k_fail = 1, 2`: `99.0%`), by OOD depth **`k_fail = 4`** Flat CoT's `3.0×–4.2×` faster context growth (`1,088` vs. `441–523` tokens) drops greedy `pass@1` to **`83.0%`** (`-12.0%` vs. `three_zone_no_wit` **`95.0%`**, `-8.0%` vs. `three_zone_wit` **`91.0%`**), spikes `E_TERM` (`3.03%` vs. `0.00%–0.69%`), uses **2.57× more VRAM** (`4.80 GB` vs. `1.87 GB` at `k=4`), and runs **3.25× slower** (`276.5s` vs. `85.1s`).
- **[Experiment 07 — Matched Stage-2 Sign-Aware GRPO without `WIT` & Full-Set Tight-CI Pass (`grpo_v3_no_wit` vs. `grpo_v3_ood_curriculum`)](docs/experiments/07_grpo_no_wit_ablation.md):** Trains a matched `50`-step (`2,400`-episode) `--strip-wit` GRPO run from `sft_v2_no_wit_12l_256d.pt` (`-95.5%` RL `E_TERM`, `+72%` live post-`BACK` recoveries: `43` vs. `25`), followed by a `4,080`-episode full-set greedy evaluation pass with 95% Wilson CIs and exact paired McNemar's tests. Full-set statistics lock in a sharp mechanistic split directly motivating recency-bounded `WIT` in [`docs/BACKLOG.md`](docs/BACKLOG.md): **`WIT` significantly wins accuracy** on full Frozen ID `500` (**`98.4%` vs. `96.6%`**, `p = 0.0117`, zero RL regression), Disjoint Rung-1 `140` (**`80.0%` vs. `68.6%`**, `p = 3.05e-5`; `WIT` RL lift `72.1% → 80.0%`, `p = 0.00098`), and Deep ID `k_fail = 6` **`multi_arg_dag`** (**`62.0%` vs. `42.0%`**, `p = 0.0414`) while Full Frozen OOD `180` ties (`11.7%` vs. `12.8%`, `p = 0.50`); **`no_wit` significantly wins long-prefix depth robustness & efficiency**, beating `WIT` on `k_fail = 4` **`modular_cut`** (**`100.0%` vs. `82.0%`**, `p = 0.00391`; overall `96.5%` vs. `91.5%`, `0.00%` `E_TERM`, `+23%` speed, `-19%` VRAM) and delivering **`+40%` throughput** (`1.36` vs. `0.97 ep/s`), **`-27%` VRAM**, and `-44%` `E_TERM` at `k_fail = 6` (overall greedy tie `75.0%` vs. `76.5%`, `p = 0.749`).
- **[Experiment 08 — Gated 2×2 MUDD + XSA Architecture Ablation (`data/sft_v2/`)](docs/experiments/08_mudd_xsa_ablation.md):** Trains and evaluates all 4 factorial variants (`MUDD + XSA`, `Plain`, `MUDD-only`, `XSA-only`) on identical `data/sft_v2/` shards across ID `500`, Rung-1 `140`, OOD `180`, and Deep ID `200` (`k_fail ∈ {4, 6}`): **`Plain` (`--no-mudd --no-xsa`, 9.71M)** beats `MUDD + XSA` on `val_loss` (**`0.0184`** vs. `0.0194`), Rung-1 OOD (**`78.6%` vs. `72.1%`**, `p = 0.0225`), training speed (**`1.62×`** faster: `16m48s` vs. `27m10s`), training VRAM (**`2.7×`** less: `2.33 GB` vs. `6.28 GB`), and KV-cached rollout throughput (**`1.6×–2.2×`** faster), while `MUDD-only` overfits ID (`99.0%`) and collapses OOD (`40.7%` Rung-1, `3.9%` OOD, `53.5%` at `k_fail = 6`). At extreme `k_fail = 6`, a super-additive **`MUDD × XSA` synergy** rescues `multi_arg_dag` (**`60.0%`** vs. `30.0%` Plain / `24.0%` XSA-only / `6.0%` MUDD-only, `p = 0.00149`) and holds overall `k_fail = 6` at **`75.5%`** vs. `63.0%` (`p = 0.00047`, `4.3×` fewer `E_TERM`). Recommends **`Plain` + Recency-Bounded `WIT`** as the Milestone 5 default.

---

## Milestone 5 — Track B Expansion: Lean 4 `MetaM` Backend *(Complete — Phases 5.0–5.4)*

**Goal:** Place a pure Lean 4 `MetaM` verification server behind the exact same frozen 252-token v11 protocol, unified Rust 3-zone `BACK`/`BAN`/`WIT` machine, and 256-token LL(2) logit mask to unlock dependent-type theorem proving (`Nat`, `List`, `Reach`, `Inv`, `INTRO`, `IND` with `Eq` discrimination/injectivity, `RW`, `UNFOLD`—Spec Examples **6.2, 6.3, 6.6, 6.7, and 6.9**) without re-implementing a full CIC kernel from scratch.

### Phase 5.0–5.2 — Full Track-B Spec Verification Gate, Hybrid Z3 `O_SMT`, & Recency-Bounded `WIT` *(Complete)*

1. **Pure Lean 4 Core Project (`lean/`, pinned to `leanprover/lean4:v4.37.1`, zero Mathlib):**
   - [`lean/TraceTT/Prelude.lean`](lean/TraceTT/Prelude.lean): Closed v11 standard library (`dne`, `Bool` ops, left-constructor recursive `Nat` ops `natAdd`..`natEqb`, totalized `div`/`mod` for `Nat`/`Int`/`BV`, `Int` `ipos`/`ineg`, `List` ops, impredicative `StepRel`/`Reach`/`Inv`/`Eqv`, tracked `smtAxiom`, `Decidable` `Nat`/`Int` order instances, and 12 zero-sorry `noConfusion` discrimination/injectivity helpers).
   - [`lean/TraceTT/Server.lean`](lean/TraceTT/Server.lean): Persistent multi-session Lean 4 `MetaM` stdio RPC server with **isolated per-session `MetavarContext` O(1) rollback** (`SAVE`/`RESTORE` never interferes across concurrent sessions or drops Zone-2 lemmas), implementing `LEARN`, `GOAL`, `FOCUS`, `INTRO`, `IND $k` (`Bot`, `Or`, `And`, `ex`, `Bool`, `Nat`, `List` with unconditional dependent hypothesis generalization, and `Eq` discrimination/injectivity), `TRY` (with linear fresh `?h` holes, `refl`, `decide`), `UNFOLD Lk [$j]` (pure β-norm), `RW eq [occ]` (βι-norm + visible-occurrence rewrite), `QUERY_GOAL`/`ACCEPT_ORACLE*` for hybrid Z3 `O_SMT`, and real Lean 4 kernel certification (`withoutModifyingEnv (addDecl decl)`) on `QED` with zero `sorry`.
2. **Warm `LeanWorkerPool`, Hybrid `O_SMT` Bridge, & Recency-Bounded `WIT` (`crates/tracett-core` + `crates/tracett-py`):**
   - [`crates/tracett-core/src/backend.rs`](crates/tracett-core/src/backend.rs): Defines `BackendKind` (`TrackA | Lean`), `KernelBackend`, and a sharded warm `LeanWorkerPool` (default 4 workers, configurable via `TRACETT_LEAN_WORKERS=1..16`, lazy per-shard spawn, zero new Rust dependencies).
   - [`crates/tracett-core/src/machine.rs`](crates/tracett-core/src/machine.rs) & [`crates/tracett-core/src/mask.rs`](crates/tracett-core/src/mask.rs): Routes Lean `CALL ?h/Lk/_ := O_SMT` and `O_FUZZ` through Rust's 120K-fuzzed `smt.rs`/`fuzz.rs` (preserving airtight `E_TEST WIT [...]` counterexamples under unencoded `Reach` context in Example 6.3), adds configurable **`WitPolicy`** (`All` | `Latest(k)` | `None`), and enforces exact Track-B `mask.rs` arities while keeping Track A untouched.
   - [`crates/tracett-py/src/lib.rs`](crates/tracett-py/src/lib.rs): Exposes `tracett_core.Session(backend="track_a"|"lean", wit_policy="all"|"latest_1"|"none")` with **`py.detach(...)` GIL release** so Python `ThreadPoolExecutor` rollouts scale cleanly across warm Lean workers.
3. **Verified Phase 5.2 Exit Gate:**
   - [`crates/tracett-core/tests/milestone5_track_b.rs`](crates/tracett-core/tests/milestone5_track_b.rs) (`9/9` tests, `0.20s`) and [`tests/worked_examples/test_track_b_py.py`](tests/worked_examples/test_track_b_py.py) (`7/7` tests, `0.56s`) replay **ALL 5 Track-B Spec Worked Examples (`6.2`, `6.3` + buggy-invariant `FAIL E_TEST WIT` recovery, `6.6`, `6.7`, `6.9`)** token-for-token with **100% `logit_mask` legality**, pass the Track-B negative soundness suite (`Or`/`ex` large elim → `E_TYPE`, opaque `UNFOLD` → `E_UNSUP`, premature `QED` → `E_TERM`, `Eq` injectivity & vacuous `refl` → `E_UNIF`, `FOCUS` sibling guard), verify `WitPolicy` (`all` vs. `latest_1` vs. `none`), and keep all Track-A tests green (`29/29` Rust + `72/72` Python, including all 9 Spec Worked Examples live in the interactive Workbench).
   - **Warm `LeanWorkerPool` Throughput (Python `ThreadPoolExecutor`, Example 6.6 + 6.9 loops):**
     * `1` worker: **`3,678` tactic steps/sec** (`311 MB` RSS)
     * `4` workers (default): **`13,080` tactic steps/sec** (`1.24 GB` total RSS — **65× above** the 200 steps/sec target within `< 2 GB` RAM)
     * `8` workers: **`15,960` tactic steps/sec** (`2.47 GB` total RSS)

### Phase 5.3 — Track-B Procedural Datagen, Stage-1 SFT (`Plain 12l_256d`), & Hybrid `WIT` Ablation *(Complete)*

- **[`python/tracett_lm/datagen_track_b.py`](python/tracett_lm/datagen_track_b.py) & [`python/tracett_lm/eval_track_b.py`](python/tracett_lm/eval_track_b.py):** Generates 4 Lean-4-verified Track-B proof families (`prop_logic`, `nat_induction`, `list_induction`, `reach_invariants`, `mistake_prob=0.50`) + 6 strictly disjoint OOD compositional templates (`data/track_b_v1/`: `12,000` train / `600` val / `500` ID eval / `180` OOD eval generated & verified across 4 warm Lean workers in **58s**).
- **[Experiment 09 — Track-B Stage-1 SFT (`Plain 12l_256d`, `block_size=2048`) & Hybrid `WIT` Ablation](docs/experiments/09_track_b_sft_and_wit_ablation.md):**
  - Trained `checkpoints/sft_track_b_plain_12l_256d.pt` (`9.71M` params, `block_size=2048`, 98.0% packing efficiency) in **17m 36s** (`2.38 GB` peak VRAM, **`best_val_loss = 0.0078`**, `val_ppl = 1.01`).
  - **All 5 Track-B Spec Worked Examples (`6.2`, `6.3`, `6.6`, `6.7`, `6.9`):** **5 / 5 (100.0%) greedy `pass@1`**, `0.00%` `E_TERM`.
  - **Full Held-Out Track-B ID (`n = 500`, greedy `pass@1`):** **474 / 500 (`94.8%`, 95% CI `[92.5%, 96.4%]`, `E_TERM = 0.43%`, `5.33 ep/s`, `1.09 GB` VRAM)** — **`100.0%` (`125/125`)** each on `nat_induction`, `list_induction`, and `reach_invariants`, and **`79.2%` (`99/125`)** on permuted-premise `prop_logic` (after catching and fixing an eager application-argument typecheck gap in `Server.lean` that lifted `prop_logic` `+5.6%` and cut `E_TERM` `11.6×`).
  - **Full Held-Out Track-B OOD (`n = 180`, zero-shot):** **90 / 180 (`50.0%`, 95% CI `[42.8%, 57.2%]`)** — `30/30` on `ood_nat_nested_add_zero`, `ood_list_len_concat_assoc`, and `ood_reach_three_branch_inv`, leaving `ood_double_unfold_nat`, `ood_list_triple_concat_nil`, and `ood_prop_four_var_cases` as a clean unsaturated frontier for Phase 5.4 RLVR.
  - **Hybrid `WIT` Policy Ablation (`reach_invariants`, `n = 100`, `k_fail ∈ {0..4}`):** Zero-shot **`wit_policy="latest_1"`** matches `wit_policy="all"` identically at `k_fail = 0` (`100/100`), `k_fail = 1` (`86/100`), and `k_fail = 4` (`89/100`, `b=0, c=0, p=1.00`) while cutting peak prompt length `-13.1%` (`479.7 → 416.8` tokens), improving throughput (`2.45 → 2.63 ep/s`), and avoiding the eval-time format-shift drop of `wit_policy="none"` (`29%–62%`, `p < 1e-8`).

### Phase 5.4 — Stage-2 Track-B Sign-Aware GRPO & Real Lean 4 `Init.Core`/`Init.Data` Transfer *(Complete)*

- **Domain-Aware Oracle Gating & 3-Rung Track-B Curriculum ([`python/tracett_lm/grpo.py`](python/tracett_lm/grpo.py)):** Penalizes `O_SMT` shortcuts on pure inductive/propositional families while keeping `O_SMT` free on `reach_invariants`/`StateSpace.Inv`, pairs `--backend lean --wit-policy latest_1` with `TrackBGradualOODCurriculum` (strictly excluding frozen ID `500`, OOD `180`, Spec `5`, and the 30 Lean 4 transfer theorems), and verifies `max_diff < 1e-4` on-policy log-prob parity across mixed-temperature + post-`BAN` Lean 4 rollouts.
- **[`python/tracett_lm/lean_bench_transfer.py`](python/tracett_lm/lean_bench_transfer.py) & [`python/tracett_lm/eval_phase54.py`](python/tracett_lm/eval_phase54.py):** Curates 30 named Lean 4 standard library theorems (`Init.Core.Prop`, `Init.Data.Nat`, `Init.Data.List`, and `StateSpace.Inv`), verified 100% in Lean 4 with 0 tracked axioms on pure kernel proofs.
- **[Experiment 10 — Track-B Sign-Aware GRPO & Real Lean 4 Transfer](docs/experiments/10_track_b_grpo_and_lean_transfer.md):**
  - Trained `checkpoints/grpo_track_b_plain_12l_256d.pt` (`50` steps, `2,400` live Lean 4 episodes, `wit_policy="latest_1"`) in **25m 13s** (`2.10 GB` peak VRAM), achieving **`80` live post-`BACK` recoveries** (`3.2×` Track-A `grpo_v3`).
  - **Real Lean 4 `Init.Core`/`Init.Data` Transfer (`n = 30`, strictly unseen):** Jumped **`46.7% → 70.0%` greedy `pass@1`** (`14/30 → 21/30`, **`+23.3%`**, exact paired McNemar `b=7, c=0, p=0.0156`) and **`53.3% → 76.7%` `pass@4`** (`16/30 → 23/30`, `b=7, c=0, p=0.0156`), with **0 regressions** and **`0` tracked axioms** across all `17/26` solved pure-kernel proofs (`Nat.zero_add`, `Nat.add_zero`, `Nat.mul_one`, `List.nil_append`, `List.append_nil`, `List.cons_inj_head`, `StateSpace.Counter.*`).
  - **Disjoint Track-B R1+R2 Generalization (`n = 130`):** Jumped **`47.7% → 68.5%` greedy `pass@1`** (`62/130 → 89/130`, **`+20.8%`**, `b=35, c=8, p=4.19e-5`), tripling greedy post-`BACK` recovery (`13.2% → 41.2%`).
  - **Zero ID Regression:** Preserved **5/5** Spec Worked Examples (`0.00%` `E_TERM`), **`95.0%` (`475/500`)** Frozen ID `500` (`100%` on `nat_induction`, `list_induction`, `reach_invariants`), and **`50.0%` (`90/180`)** Frozen OOD `180` while eliminating OOD greedy `E_TERM` (`2.21% → 0.00%`).

### Capstone — Joint Track A + Track B Single 9.71M Model *(Complete)*

- **[`python/tracett_lm/joint_ab.py`](python/tracett_lm/joint_ab.py) & [Experiment 11 — Joint Track A + Track B Capstone](docs/experiments/11_joint_track_a_and_b.md):** Merges `data/sft_v2/` + `data/track_b_v1/` (`48,348` interleaved segments, `track_b_weight_scale=2.5`, 98.6% packing efficiency at `block_size=2048`) and trains a **single 9.71M `Plain 12l_256d` checkpoint** (`checkpoints/sft_joint_ab_plain_12l_256d.pt`, 39m08s, `2.38 GB` VRAM) matching both specialists' val losses (`Track-A 0.0187 vs 0.0184`, `Track-B 0.0078 vs 0.0078`).
  - **ALL 9 / 9 Spec Worked Examples (`6.1`–`6.9`) solved greedily by one 9.71M model** (`4/4` Rust Track-A + `5/5` Lean 4 Track-B, `0.00%` `E_TERM`).
  - **Statistically significant bidirectional positive OOD transfer** *(decomposed in Experiment 13b below)*:
    * **Track A → Track B (`Real Lean 4 Init 30`):** Jumps **`46.7% → 83.3%` (`14/30 → 25/30`, `+36.6%`, `b=12, c=1, p = 0.00342`)** vs. the `1,600`-step Track-B specialist (with `0` tracked axioms across all `21/26` pure-kernel proofs; see Experiment 13b for the step-matched `3,920`-step decomposition: `+7/30` optimization budget, `+4/30` directional `4–0` Joint A+B gain).
    * **Track B → Track A (`Frozen OOD 180`):** Jumps **`12.2% → 17.8%` (`22/180 → 32/180`, `+5.6%`, `b=11, c=1, p = 0.00635`; `ood_bithack_mask_compose`: `19/30 → 29/30`)** even with *fewer* total steps than `sft_v2_plain` (`3,920` vs. `5,000`), while holding Track-A ID `500` at **`97.6%` (`488/500`, `0.00%` `E_TERM`)**.

---

## Milestone 6 — Joint RLVR, Test-Time Search, Lemma Invention, & Scaling *(In Progress — Phases 6.1–6.3 Complete)*

### Phase 6.1 — Joint Track A + Track B Stage-2 Sign-Aware GRPO *(Complete)*

- **`--curriculum joint_ab_ood` & `--forced-fail-prob 0.15` ([`python/tracett_lm/grpo.py`](python/tracett_lm/grpo.py), [`python/tracett_lm/eval_phase61.py`](python/tracett_lm/eval_phase61.py)):** Alternates 1:1 Rust Track-A (`GradualOODCurriculum`) and Lean 4 Track-B (`TrackBGradualOODCurriculum`) steps with kernel-verified pre-seeded forced-failure prefixes, `wit_policy="latest_1"`, Spec Section 7 domain-aware oracle gating, and `max_diff < 1e-4` on-policy log-prob parity across both backends ([`tests/lm/test_joint_grpo.py`](tests/lm/test_joint_grpo.py)).
- **[Experiment 12 — Joint Track A + Track B Stage-2 Sign-Aware GRPO](docs/experiments/12_joint_ab_grpo.md):**
  - Trained flagship `checkpoints/grpo_joint_ab_plain_12l_256d.pt` (`60` steps = `2,880` live episodes, `28m 00s`, **`1.97 GB` peak VRAM**) from `sft_joint_ab_plain_12l_256d.pt`.
  - **Surgically healed Track-A Rung-1 `140` to a new project-wide record:** **`70.0% → 80.7%` (`98/140 → 113/140`, `+10.7%`, `b=16, c=1, p = 0.000275`, `0.00%` `E_TERM`)** — healing `r1_bor_bor_mul_pow2` from `5/20 → 18/20` and beating every single-domain Track-A model (`sft_v2_plain` `78.6%`, `grpo_v3` `80.0%`).
  - **Strongest overall single 9.71M flagship checkpoint:** **9/9** Spec Worked Examples (`0.00%` `E_TERM`), **`97.4%`** Track-A ID `500` (`0.00%` `E_TERM`), **`17.8%`** Track-A OOD `180` (`p = 0.00635` vs. specialist), **`97.5%` (`195/200`)** Track-A Deep `k_fail = 4` under `wit_policy="latest_1"` (`modular_cut` `49/50 = 98%`!), **`95.4%`** Track-B ID `500`, **`0.00%` `E_TERM`** on Track-B OOD `180`, **`80.0%` (`24/30`)** on Real Lean 4 `Init` 30 with **`0` tracked axioms across all `20/26` solved pure-kernel proofs**, and zero RL regression on `reach_k4` (`61/100 → 61/100`, `p = 1.00`).

### Phase 6.2 — Test-Time Compute Scaling & Verifier-Guided Search *(Complete)*

- **[`python/tracett_lm/search.py`](python/tracett_lm/search.py) & [Experiment 13 — Test-Time Compute Scaling](docs/experiments/13_test_time_compute_scaling.md):** Compares three GPU-batched search algorithms using flagship `grpo_joint_ab_plain_12l_256d.pt` (`wit_policy="latest_1"`) across **Track-A OOD `180`**, **Track-B OOD `180`**, and **Real Lean 4 `Init` `30`** at matched kernel-step budgets `B ∈ {16, 64, 256}` (plus `k ∈ {1, 4, 16, 64}`):
  - **Real Lean 4 `Init` `30` (`0` tracked axioms on all pure proofs):** Arm A (`Best-of-N`) scales **`80.0% → 90.0%` (`24/30 → 27/30`, `k=1 → 16`, solving `8/8` `Nat`, `8/8` `List`, `4/4` `StateSpace.Inv`, and unlocking `Init.Core.And.comm`!)**, Arm B (`BAN` Escalation) reaches `26/30 (86.7%)`, and Arm C (`BFS-Tree`) hits `25/30 (83.3%)` in just **`9.6s`** (`8.6` avg steps — solving `List.cons_inj_head` in `14` steps vs. `139`).
  - **Track-A Frozen OOD `180`:** **Arm B (`BAN` Escalation)** achieves the best accuracy at `B = 256` (**`36/180 = 20.0%`**, beating Arm A at `B = 256` `34/180`, Arm A at `k = 64` `35/180` in `37%` less time, and Arm C `33/180`).
  - **Track-B Frozen OOD `180`:** **Arm C (`BFS-Tree`)** matches/beats all arms (**`79/180 = 43.9%`**) in **`42.6s` (`9.25` avg steps)** — **`70×` fewer kernel steps and `17.6×` faster** than Arm A `k = 64` (`750.7s`) by pruning zero-support dead-end trees immediately.

### Phase 6.2b — Reviewer Control Experiments *(Complete)*

- **[`python/tracett_lm/eval_phase62b.py`](python/tracett_lm/eval_phase62b.py) & [Experiment 13b — Reviewer Controls](docs/experiments/13b_reviewer_controls.md):** Directly tests the two sharpest methodological critiques from [`docs/REVIEW_CRITIQUES.md`](docs/REVIEW_CRITIQUES.md):
  - **Control 1 (Raw 256-Way Unmasked Greedy Decoding on `grpo_joint_ab_plain_12l_256d.pt`, `use_mask=False`):** Matches masked decoding with **0 discordant pairs across all 1,149 Spec + Track-A ID/Rung-1 + Track-B ID problems** (`9/9` Spec `0.00% E_TERM`, `487/500` Track-A ID `0.00% E_TERM`, `113/140` Track-A Rung-1 `0.18% E_TERM`, `477/500` Track-B ID `2.02% E_TERM`, all `p = 1.000`). On zero-shot **Real Lean 4 `Init` `30`**, unmasked still solves **`22/30 (73.3%)`** vs. masked `24/30 (80.0%)` (`b=0, c=2, p = 0.500`), confirming `mask.rs` is strictly an OOD syntax guardrail (`19.51% → 0.00% E_TERM`), not a crutch.
  - **Control 2 (Step-Matched `3,920`-Step Track-B SFT Control, `checkpoints/sft_track_b_plain_stepmatched.pt`):** Decomposes Experiment 11's `+11/30` (`+36.6%`) Real Lean 4 `Init` `30` jump cleanly:
    * **`+7/30` (`+23.3%`, `14/30 → 21/30`, `b=8, c=1, p = 0.0391`, `0` axioms on `18/26` pure proofs)** is an **optimization-horizon effect** from training `3,920` steps vs. `1,600` steps.
    * **`+4/30` (`+13.3%`, `21/30 → 25/30`, `b=4, c=0, p = 0.125` at `n=30`)** is the **step-matched Joint A+B advantage** (with half as many Track-B epochs, better Track-B `val_loss` `0.0078` vs. `0.0082`, and zero regressions — to be powered decisively on Phase 6.3's `100+` Lean 4 benchmark).

### Phase 6.3 — Mid-Branch `LEARN`, Witness-Driven `EVAL`, & External Benchmarks *(Complete)*

- **Lean 4 `elim`/`subst`/`map`/`fold`/transparent `Iff` + `Prop`-Theorem `LEARN` ([`lean/TraceTT/Server.lean`](lean/TraceTT/Server.lean), [`lean/TraceTT/Prelude.lean`](lean/TraceTT/Prelude.lean)):** Full Spec 4.6–5.3 support verified in Rust + Python integration tests (`mid_branch_learn_zone2_and_back_persistence`, `test_mid_branch_learn_nat_comm_and_list_reverse_py`, `0` axioms, `100%` LL(2) mask-legal).
- **Expanded External Benchmarks ([`lean_bench_transfer.py`](python/tracett_lm/lean_bench_transfer.py), [`souper_transfer.py`](python/tracett_lm/souper_transfer.py)):** `105` verified Lean 4 `Init`/`miniF2F`/`StateSpace.Inv` theorems (`0` axioms across all `89` pure `Init.*` proofs) + `52` LLVM InstCombine / Souper BV targets (`BV8`/`BV16`/`BV32`/`BV64`).
- **[Experiment 14 — Phase 6.3 `v2` Joint SFT + GRPO & External Transfer](docs/experiments/14_phase63_learn_eval_and_external_transfer.md):**
  - **Powered Step-Matched Transfer Check (`105` Lean theorems):** `sft_joint_ab_v1` (`3,920` steps) led `sft_track_b_stepmatched` (`3,920` steps) `49/105` vs. `42/105` (`14–2` on `Nat+List+Int+Inv`, held back only by `Bool` `3/10` vs. `8/10`); once `v2` restored Bool/Iff exposure, **`sft_joint_ab_v2` reached `52/105 (49.5%)`** — statistically beating `sft_track_b_stepmatched` (`b = 13, c = 3, p = 0.0213`, `0` axioms on all `44/89` pure proofs).
  - **Witness-Driven `EVAL` Probing (`EVAL (L0 <wit>)` / `EVAL (L0 0)`) + RLVR Amplification:** Trained `sft_joint_ab_v2_plain_12l_256d.pt` (`4,608` steps, `val_loss=0.0190`) + `grpo_joint_ab_v2_plain_12l_256d.pt` (`60` steps, `1.85 GB` VRAM, `ff = 28` across `21/30` Lean steps, `262` live post-`BACK` recoveries). **Track-A Frozen OOD `180` jumped `17.8% → 26.7% → 43.3%` (`32/180 → 78/180`, `p = 3.54e-9` vs. `v1`, `b=30, c=0, p = 1.86e-9` vs. `sft_v2`)** — unlocking **`30/30` (`100%`)** on `ood_triple_const_fold` and **`28/30` (`93.3%`)** on `ood_shift_add_const_fold` in single-shot greedy `k=1` with zero template contamination (`58` solves via live `EVAL (L0 ...)` probing).
  - **Track-B Frozen OOD `180` & `reach_k4` Recovery:** Unlocked **`ood_double_unfold_nat` (`0/30 → 30/30`)** and healed **`ood_list_len_concat_assoc` (`18/30 → 30/30`)**, lifting Track-B Frozen OOD `180` from `43.3% → 72.2%` (`sft_v2`, `130/180`, `p = 4.44e-16`) / `66.7%` (`grpo_v2`, `120/180`, `1.31% E_TERM`), and recovering **`reach_k4_100` from `61% → 85%` (`sft_v2`) / `83%` (`grpo_v2`, `p = 0.000195`)**.
  - **External Benchmarks & `--no-mask` Spot-Check:** `grpo_joint_ab_v2` solves **`56/105 (53.3%)`** Lean `105` at `k=16` (and live zero-axiom mid-branch `LEARN` solves on `sft_v2`/`grpo_v2`), plus **`10/52 (19.2%)` greedy / `12/52 (23.1%)` `k=16`** on LLVM/Souper `52` — with **`10/52` (`b=0, c=0, p=1.000`)** bit-for-bit identical under raw unmasked decoding (`--no-mask`), while preserving **9/9** Spec (`0.00% E_TERM`), **`97.6%`** Track-A ID `500`, and **`80.0%`** Track-A Rung-1 `140`.
- **[Experiment 14b — `grpo_joint_ab_v2` Deep `k_fail = 4` Guardrail & Compute-Matched Test-Time Search](docs/experiments/14b_v2_search_and_k4.md) ([`eval_phase63b.py`](python/tracett_lm/eval_phase63b.py)):**
  - **Track-A Deep `k_fail = 4` Guardrail (`n = 200`, `wit_policy="latest_1"`, greedy):** Zero regression vs. `v1` — **`194/200 (97.0%)`** vs. `195/200` (`p = 1.000`, `E_TERM` halved `0.94% → 0.46%`) on exact Exp 12 `seed = 42` prefixes, and **`196/200 (98.0%)`** vs. `192/200` (`p = 0.289`, **`0.00% E_TERM`**, **`0/200` `repeat_wrong`**) on fresh paired `seed = 202707` prefixes, with `16%` live `EVAL` usage.
  - **Compute-Matched Search Arms A/B/C (`B ∈ {16, 64, 256}`):**
    * **Track-A Frozen OOD `180`:** **Arm B (`BAN` Escalation)** breaks **`50%` (`91/180 = 50.6%`)** at `B = 256`, **statistically beating BOTH Arm A (`Best-of-N`: `84/180 = 46.7%`, `b = 8, c = 1, p = 0.0391`) and Arm C (`BFS-Tree`: `83/180 = 46.1%`, `b = 9, c = 1, p = 0.0215`)** (and beating `v1` Exp 13's `36/180` at **`p = 2.05e-10`**), cracking `7/30` on `ood_div_pow2_add_sub_fold`, `4/30` on `ood_masked_xor_shift_fold`, and `30/30` on both `ood_shift_add_const_fold` and `ood_triple_const_fold` at `1.01 GB` peak VRAM.
    * **Lean 4 Extended `105` (`0` tracked axioms on every pure `Init.*` proof):** **Arm B (`BAN` Escalation)** reaches **`57/105 (54.3%)`** (`0.70 GB` VRAM, `49/89` pure `0`-axiom proofs, `2` live `LEARN` solves incl. `List.fold_append`), edging Arm A (`56/105 = 53.3%`, `6` live `LEARN` solves; union **`61/105 = 58.1%`**) and beating Arm C (`49/105 = 46.7%`, `p = 0.0215`).
    * **LLVM / Souper `52`:** Arm A and Arm B tie at **`12/52 (23.1%)`** (union **`13/52 = 25.0%`**, Arm B uniquely cracking `Souper.hd.and_plus_or_eq_add_bv32`) vs. Arm C `11/52 (21.2%)`.

**Next (Phase 6.4):** Matched `Plain` parameter scaling law (`3M → 10M → 28M` on `data/joint_ab_v1/`), reproducible figure suite (`scripts/make_figures.py` → `docs/figures/`), unified technical report (`docs/REPORT.md`), and concise executive `README.md` + `docs/ARCHITECTURE.md` split.

> **Deferred Design Ideas & Future Ablations:** See [`docs/BACKLOG.md`](docs/BACKLOG.md) and [`docs/MILESTONE5_HANDOFF.md`](docs/MILESTONE5_HANDOFF.md).

---

## Glossary for First-Time Language Implementers

| Term | Plain-English Meaning in TraceTT | Where in Code |
| :--- | :--- | :--- |
| **Token / Lexer** | Converts raw text (`"BV32"`) into a flat list of integer IDs (`Token::BV32 = 194`). | [`vocab.rs`](crates/tracett-core/src/vocab.rs) |
| **Surface AST** | Tree matching what the user/LLM wrote, including sugar (`->`, `_`, overloaded `add`). | [`ast.rs`](crates/tracett-core/src/ast.rs) |
| **LL(2) Parser** | Reads tokens left-to-right into an AST, peeking at most 2 tokens ahead, never backtracking. | [`parser.rs`](crates/tracett-core/src/parser.rs) |
| **Core IR** | Smaller, explicitly typed internal tree (`CoreTerm`, `CoreCode`) used by evaluation and oracles. | [`core_term.rs`](crates/tracett-core/src/core_term.rs) |
| **Elaboration** | Typechecking `SurfaceTerm` and simultaneously translating it into `CoreTerm`. | [`check.rs`](crates/tracett-core/src/check.rs) |
| **Bidirectional Typing** | Splitting typechecking into bottom-up `synth` (infer type) and top-down `check` (push expected type in). | [`check.rs`](crates/tracett-core/src/check.rs) |
| **De Bruijn Index (`^k`) vs. Level (`$j`)** | `^0` counts *outward* from the innermost local binder (needs `shift` when moving under binders); `$0` counts *inward* from the root goal context (never shifts). | [`core_term.rs`](crates/tracett-core/src/core_term.rs) |
| **WHNF** | *Weak Head Normal Form*: reduce only the outermost head of an expression enough to inspect its top constructor. | [`eval.rs`](crates/tracett-core/src/eval.rs) |
| **NbE / Normalization** | Evaluating terms to canonical normal forms (bounded by a step **fuel** counter to guarantee termination). | [`eval.rs`](crates/tracett-core/src/eval.rs) |
| **Conversion (`≡`)** | Checking whether two terms reduce to the same value (definitional equality). | [`eval.rs`](crates/tracett-core/src/eval.rs) |
| **FFI (`libloading`)** | Calling C functions inside a shared library (`libz3.so`) directly from Rust memory without spawning a subprocess. | [`smt.rs`](crates/tracett-core/src/smt.rs) |
| **Logit Masking** | Setting neural-network probabilities of grammar/scope-illegal next tokens to zero before sampling. | [`mask.rs`](crates/tracett-core/src/mask.rs) |
| **Differential Fuzzing** | Generating thousands of random formulas and asserting two independent evaluators (Rust `EVAL`/brute-force vs. Z3 `O_SMT`) always agree. | [`bin/diff_fuzz.rs`](crates/tracett-core/src/bin/diff_fuzz.rs) |
| **`rlimit` (Resource Limit)** | Deterministic Z3 tick budget (`(set-option :rlimit 1000000)`) that cleanly aborts hard quantified queries with `E_FUEL` so workers never hang. | [`smt.rs`](crates/tracett-core/src/smt.rs) |
| **MUDD Connection** | Multiway Dynamic Dense cross-layer residual connection producing token-dependent Q/K/V/R streams from all prior layer states. | [`model.py`](python/tracett_lm/model.py) |
| **XSA** | *Exclusive Self-Attention*: subtracts the current token's normalized value projection from attention output to reduce self-copying. | [`model.py`](python/tracett_lm/model.py) |
| **FastMuon** | Momentum optimizer that orthogonalizes 2D weight updates via 5 Newton-Schulz iterations (paired with `AdamW` for embeddings/1D norms). | [`optim.py`](python/tracett_lm/optim.py) |
| **Prefix-Dedup Loss Masking** | Zeroing SFT loss on kernel replies, framing tokens, rolled-back attempts, and surviving Zone-3 commands already trained in earlier segments. | [`datagen.py`](python/tracett_lm/datagen.py), [`sft.py`](python/tracett_lm/sft.py) |
| **KV-Cache** | Caching past attention keys/values during autoregressive decoding so each generated byte only computes the new position. | [`model.py`](python/tracett_lm/model.py), [`eval_bench.py`](python/tracett_lm/eval_bench.py) |
| **Sign-Aware Rollback GRPO** | Turn-level RL credit assignment that masks rolled-back mistakes when `advantage > 0` and protects valid `RECOVERY_BACK`/`DIAGNOSTIC` moves when `advantage < 0` so negative episodes never cause `BACK` collapse. | [`grpo.py`](python/tracett_lm/grpo.py) |
| **AZR Frontier Replay** | Proposer–Solver self-play buffer retaining verifiable problems in the learnability sweet spot (`0 < pass_rate < 1`). | [`grpo.py`](python/tracett_lm/grpo.py) |
| **Schulman k3 KL** | Non-negative per-token KL divergence estimator `exp(log_p_ref - log_p) - (log_p_ref - log_p) - 1` anchoring Stage-2 GRPO to the frozen SFT policy. | [`grpo.py`](python/tracett_lm/grpo.py) |
