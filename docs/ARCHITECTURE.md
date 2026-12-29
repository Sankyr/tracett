# TraceTT — Architecture & Codebase Walkthrough

> **Who this guide is for:** You have read the executive overview in [`README.md`](../README.md) (and optionally the frozen v11 specification in [`docs/tracett_v11_spec.md`](tracett_v11_spec.md)) and want to understand *how* the repository implements a programming language, bidirectional typechecker, evaluator, Z3/Lean 4 oracle bridge, 3-zone search machine, LL(2) logit mask, and ~10M–28M pure-reasoning transformer stack—even if you have never built a programming language or compiler before.

---

## 1. Directory Layout

```text
TraceTT/
├── README.md                           # Concise executive overview & flagship results
├── PROJECT_HANDOFF.md                  # Architecture decisions & non-negotiable invariants
├── Cargo.toml                          # Rust workspace root (tracett-core + tracett-py)
├── pyproject.toml                      # Python package + maturin Rust extension config
├── scripts/
│   └── make_figures.py                 # Zero-dependency SVG figure generator (docs/figures/)
├── docs/
│   ├── ARCHITECTURE.md                 # You are here — file-by-file walkthrough & glossary
│   ├── REPORT.md                       # Unified paper-style technical report (Exp 01–15)
│   ├── tracett_v11_spec.md             # Frozen v11 specification (252-token grammar & semantics)
│   ├── MILESTONE5_HANDOFF.md           # Milestone 5 Track-B Lean 4 implementation plan
│   ├── MILESTONE6_HANDOFF.md           # Milestone 6 Joint RLVR, search, LEARN, & scaling plan
│   ├── REVIEW_CRITIQUES.md             # Methodological critiques & experimental responses
│   ├── BACKLOG.md                      # Deferred design ideas & future ablations
│   ├── figures/                        # Publication SVG figures generated from exp05–exp15 JSONs
│   ├── experiments/                    # Individual experiment reports (01–15, 13b, 14b)
│   └── archive/                        # Historical v2–v10 specs & reference model_template.py
├── lean/                               # Pure Lean 4 core Track-B MetaM server (zero Mathlib)
│   ├── lean-toolchain                  # Pinned Lean 4 toolchain (`leanprover/lean4:v4.37.1`)
│   ├── lakefile.toml                   # Lake build config (`tracett-lean` executable)
│   ├── TraceTT.lean                    # Library root
│   └── TraceTT/
│       ├── Prelude.lean                # Closed v11 stdlib (Nat/Int/BV/List/Reach/Inv/Eqv + rfl gates)
│       └── Server.lean                 # Persistent multi-session Lean 4 MetaM stdio RPC server
├── crates/
│   ├── tracett-core/                   # Rust Track-A kernel, Track-B Lean client, & 3-zone machine
│   │   ├── src/
│   │   │   ├── vocab.rs                # 252-token 1-byte vocabulary & tokenizer
│   │   │   ├── ast.rs                  # Surface AST (exact parser output)
│   │   │   ├── backend.rs              # `KernelBackend` trait + warm sharded `LeanWorkerPool`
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
│   │       └── milestone5_track_b.rs   # Rust Track-B Lean 4 gate (6.2/6.3/6.6/6.7/6.9, LEARN, WitPolicy; 10 tests)
│   └── tracett-py/
│       └── src/lib.rs                  # PyO3 Python bindings (`Session(backend=..., wit_policy=...)`, GIL-released)
├── python/
│   └── tracett_lm/                     # Pure-reasoning PyTorch/Triton LM, SFT, GRPO, search, & workbench
│       ├── model.py                    # TraceTTLM (`8l_160d` 3M, `12l_256d` 9.71M, `16l_384d` 28.4M, KV-cache)
│       ├── optim.py                    # FastMuon (Newton-Schulz) + AdamW split + WSD schedule
│       ├── datagen.py                  # Procedural Track-A BV superopt traces + prefix-dedup SFT shards
│       ├── datagen_track_b.py          # Procedural Track-B Lean 4 proof families & OOD templates
│       ├── joint_ab.py                 # Joint Track A+B balanced shard merger & unified evaluator
│       ├── sft.py                      # Packed masked Stage-1 SFT trainer (fp16/CUDA/compile)
│       ├── grpo.py                     # Stage-2 Sign-Aware Rollback GRPO + Track A/B/Joint curricula + multi-BAN seeding
│       ├── search.py                   # GPU-batched test-time search (Best-of-N, BAN Escalation, Verifier BFS-Tree)
│       ├── ablations.py                # Unified ablation harness, Wilson CIs, & exact McNemar's tests
│       ├── eval_bench.py               # KV-cached logit-masked rollout solver & benchmark
│       ├── fullset_eval.py             # Full-set tight-CI native greedy evaluation & paired stats CLI
│       ├── lean_bench_transfer.py      # 30 core + 105 extended real Lean 4 Init/miniF2F/Inv theorems (0-axiom audited)
│       ├── souper_transfer.py          # 52 external LLVM InstCombine / Souper BV targets
│       ├── eval_track_b.py             # Exp 09 Track-B SFT & Hybrid WIT evaluator
│       ├── eval_phase54.py             # Exp 10 Track-B GRPO & Lean 4 transfer evaluator
│       ├── eval_phase61.py             # Exp 12 Joint Track A+B GRPO evaluator
│       ├── eval_phase62b.py            # Exp 13b Reviewer Controls (Unmasked + Step-Matched)
│       ├── eval_phase63.py             # Exp 14 Powered Transfer + v2 LEARN/EVAL/External evaluator
│       ├── eval_phase63b.py            # Exp 14b v2 Deep k4 Guardrail & Test-Time Search evaluator
│       ├── eval_phase64.py             # Exp 15 3M->10M->28M Scaling, 28M GRPO, & 28M Search evaluator
│       ├── workbench.py                # Interactive HTTP workbench backend (Track A + Lean 4 Track B)
│       └── workbench_ui.py             # Self-contained HTML/CSS/JS TraceTT Language Workbench UI
└── tests/
    ├── worked_examples/                # Python PyO3 replay tests (Track A: 6.1/6.4/6.5/6.8; Track B: 6.2/6.3/6.6/6.7/6.9)
    ├── diff_fuzz/                      # Python regression & diff_fuzz smoke tests
    └── lm/                             # CPU unit tests for model, optim, datagen, SFT, GRPO, search, & workbench
```

---

## 2. Life of a Single TraceTT Turn

Every command the model emits (e.g., `STEP @0 : (Code BV32 BV32) := ...` on Track A, or `IND $0` / `LEARN L1 : ...` on Track B) passes through a fixed deterministic assembly line:

```text
  Raw text or 1-byte IDs (0..251)
          │
          ▼  [1. Tokenizer: vocab.rs]
  Vec<Token>  (flat 1-byte enum sequence)
          │
          ▼  [2. Parser: parser.rs → ast.rs]
  Cmd / SurfaceTerm  (LL(2) recursive-descent tree + canonicality checks)
          │
          ▼  [3. Elaborator / Typechecker]
  ┌─────────────────────────┴─────────────────────────┐
  │ Track A (Rust: check.rs → core_term.rs)           │ Track B (Lean 4 MetaM: Server.lean)
  │ Bidirectional synth/check + CodeExpr judgment     │ Persistent MetaM RPC + O(1) MetavarContext save/restore
  ├──────────────┬──────────────┐                     ├──────────────────────┐
  ▼              ▼              ▼                     ▼                      ▼
[4a. Eval]  [4b. O_FUZZ]   [4c. O_SMT]         [4d. Lean Tactics]    [4e. Hybrid Z3 O_SMT]
(eval.rs)   (fuzz.rs)     (smt.rs → libz3.so)  (IND/RW/UNFOLD/TRY)   (smt.rs → libz3.so)
  └──────────────┴──────────────┴─────────────────────┴──────────────────────┘
                             │
                             ▼  [5. 3-Zone Search Machine: machine.rs]
               Updates Zone 1/2/3, proof tree, DFS focus, BACK/BAN/WIT & WitPolicy
                             │
                             ▼  [6. Printer: printer.rs → vocab.rs]
                 Reply tokens (`OK`, `RES`, `FAIL`, `BAN`)
```

In reverse—*before* the transformer samples its next byte—[`mask.rs`](../crates/tracett-core/src/mask.rs) inspects the active `SearchMachine` state and current line prefix to produce a 256-entry boolean mask blocking syntactically, scope-, or arity-illegal tokens.

---

## 3. Rust Track-A Kernel & Verification Bridge (`crates/tracett-core`)

### Why Two Languages?
- **Rust (`crates/tracett-core`)** runs the Track-A kernel, evaluator, fuzzer, Z3 bridge, 3-zone search machine, and logit mask with microsecond latency and tiny memory footprint per worker during batched GRPO rollouts and test-time search.
- **Python (`python/tracett_lm`)** runs PyTorch/CUDA/Triton on the GPU (single RTX 2070 SUPER, 8 GB VRAM).
- **PyO3 + `maturin` (`crates/tracett-py`)** compiles Rust into an in-process Python extension (`tracett_core.so`) with `py.detach(...)` GIL release so multi-worker Lean/Rust stepping parallelizes cleanly.

### Stage 1: Front-End
1. **[`vocab.rs`](../crates/tracett-core/src/vocab.rs):** Frozen 252-token `#[repr(u8)]` vocabulary (`0..=251`, leaving `252..=255` spare for v2) + exact bidirectional `tokenize`/`detokenize`.
2. **[`ast.rs`](../crates/tracett-core/src/ast.rs):** Surface AST (`Cmd`, `SurfaceTerm`, `SurfaceCode`, `Reply`, `BanBody`, `WitItem`) plus anti-DoS structural caps (`MAX_BV_WIDTH = 4096`, `MAX_FTYPE_ARITY = 64`, `MAX_NBE_STEPS = 50_000`, `MAX_BIGINT_BITS = 8_192`, `MAX_SMT_NODES = 50_000`, `BAN_TOKEN_BUDGET = 64`).
3. **[`parser.rs`](../crates/tracett-core/src/parser.rs):** Strictly **LL(2)** recursive-descent parser ($O(n)$, zero backtracking) enforcing canonical syntax (`N0..N15` instead of `<1>`, `BV8/16/32/64` instead of `(BV N8)`, no leading hex zeros).
4. **[`printer.rs`](../crates/tracett-core/src/printer.rs):** Canonical printer + `cap_term(term, 64)`, which iteratively prunes deepest compound subtrees and oversized leaves with `_` so every Zone-2 `BAN` tombstone stays `<= 64` tokens while remaining 100% LL(2)-parseable.

### Stage 2: Core IR & Bidirectional Typechecker
5. **[`core_term.rs`](../crates/tracett-core/src/core_term.rs):** Desugared internal Core IR (`CoreTerm`, `CoreCode`, `FType`, `FVal`) with explicit resolved `Carrier`s, curried applications, and De Bruijn index (`^k`) `shift` / `subst_loc_and_pop` operations.
6. **[`check.rs`](../crates/tracett-core/src/check.rs):** Bidirectional elaborator (`synth` bottom-up + `check` top-down) implementing both core typing and the separate `CodeExpr` judgment `Γ; Δ ⊢ e ⇐/⇒ T`, plus `HolePolicy` enforcing linear, fresh, monotonic `?h` holes in `TRY`/`STEP`.

### Stage 3: Fuel-Bounded Evaluator & `decide`
7. **[`eval.rs`](../crates/tracett-core/src/eval.rs):** Fuel-bounded NbE (`whnf`, `normalize`, `beta_normalize_goal`, `conv`, `eval_decide`) with exact SMT-LIB2-matched arithmetic: totalized BV `div x 0 = 0`, `mod x 0 = x`, checked `k >= w` shifts, signed 1-bit BV comparisons, and Euclidean `Int` `div`/`mod`.

### Stage 4: Classical Oracles (`O_FUZZ` & In-Process Z3 `O_SMT`)
8. **[`fuzz.rs`](../crates/tracett-core/src/fuzz.rs):** Unfolds transparent definitions, eliminates defining equality premises `(Eq _ v expr)`, exhaustively enumerates domains `<= 2,048` or runs boundary-first deterministic sampling, returning `FAIL E_TEST WIT [...]` in microseconds on buggy candidates.
9. **[`smt.rs`](../crates/tracett-core/src/smt.rs):** Sharing-preserving SMT-LIB2 encoder (`let`/`c_let`/`c_app` → SMT `let`, explicit `div`/`mod` zero guards, `Nat >= 0` guards, minimal `uf_*` abstraction) calling `libz3.so` directly in-process via `libloading` with `(set-option :timeout ...)` and `(set-option :rlimit 1000000)` anti-hang guards and airtight `E_CONF` vs. `E_TEST` gating. Verified by **100,000 ground + 20,000 quantified differential fuzz tests** ([`bin/diff_fuzz.rs`](../crates/tracett-core/src/bin/diff_fuzz.rs)) with **0 discrepancies**.

### Stage 5: 3-Zone Machine, Logit Mask, & Python Bindings
10. **[`machine.rs`](../crates/tracett-core/src/machine.rs):** Unified transactional 3-zone search machine (`zone1` static problem spec, `zone2` append-only `LEARN` lemmas + root `BAN` tombstones, `zone3` active rollback stack storing `pre_state` snapshots) implementing `BACK @k` / 3-phase `BACK ?h`, diagnostic `BAN` compaction, `filter_wit()`, DFS hole focus, and configurable **`WitPolicy`** (`All` | `Latest(k)` | `None`).
11. **[`mask.rs`](../crates/tracett-core/src/mask.rs):** Lightweight stack-based LL(2) + scope/arity/slot/hole logit mask (`[bool; 256]`) supporting both Track A and Track B.
12. **[`crates/tracett-py/src/lib.rs`](../crates/tracett-py/src/lib.rs):** Exposes `tracett_core.Session(backend="track_a"|"lean", wit_policy="all"|"latest_1"|"none")` with GIL-released stepping.

---

## 4. Pure Lean 4 Track-B Backend (`lean/` & `backend.rs`)

- **[`lean/TraceTT/Prelude.lean`](../lean/TraceTT/Prelude.lean):** Zero-Mathlib closed v11 standard library (`leanprover/lean4:v4.37.1`) defining `Nat`/`Int`/`BV`/`List`/`Bool`/`Reach`/`Inv`/`Eqv`/`map`/`fold`, `Decidable` order instances, `noConfusion` discrimination/injectivity helpers, and tracked `smtAxiom`.
- **[`lean/TraceTT/Server.lean`](../lean/TraceTT/Server.lean):** Persistent multi-session `MetaM` stdio RPC server with O(1) `MetavarContext` `SAVE`/`RESTORE`, `withCurrHeartbeats` per RPC, full `INTRO`/`IND`/`TRY`/`RW`/`UNFOLD`/`elim`/`subst`/transparent `Iff` support, `Declaration.thmDecl` for zero-axiom mid-branch `LEARN` theorems, hybrid `QUERY_GOAL`/`ACCEPT_ORACLE*` bridge to Rust's `smt.rs`/`fuzz.rs`, and full Lean 4 kernel certification (`withoutModifyingEnv (addDecl decl)`) on `QED`.
- **[`crates/tracett-core/src/backend.rs`](../crates/tracett-core/src/backend.rs):** `KernelBackend` trait + warm sharded `LeanWorkerPool` (default 4 workers, `13,080` tactic steps/sec in `1.24 GB` total RSS).

---

## 5. Pure-Reasoning LM, Training, Search, & Workbench (`python/tracett_lm/`)

1. **Architecture ([`model.py`](../python/tracett_lm/model.py)) & Optimizer ([`optim.py`](../python/tracett_lm/optim.py)):**
   - Pre-norm decoder-only transformer over the 256-token 1-byte vocab (`< 0.7%` embedding params) with fp32-variance `RMSNorm`, per-head `QK-Norm`, `RoPE`, `SwiGLU`, document-packed block-diagonal causal attention (`build_doc_positions_and_mask`), exact incremental KV-caching, and toggleable `MUDD` + `XSA` (ablated in Experiment 08 — `Plain` `--no-mudd --no-xsa` is the flagship default).
   - Scaling presets: `8l_160d` (`2.95M`), `12l_256d` (`9.71M`), `16l_384d` (`28.42M`), plus `8l_320d` (`10.4M`) and `tiny_test` (`101K`).
   - Hybrid **`FastMuon` + `AdamW`** optimizer with WSD LR schedule and Muon momentum warmup (`0.85 → 0.95`).
2. **Procedural Datagen & Stage-1 SFT ([`datagen.py`](../python/tracett_lm/datagen.py), [`datagen_track_b.py`](../python/tracett_lm/datagen_track_b.py), [`joint_ab.py`](../python/tracett_lm/joint_ab.py), [`sft.py`](../python/tracett_lm/sft.py)):**
   - Generates kernel-verified, 100% mask-legal clean + mistake-recovery traces across Track A (`unary_bithack`, `multi_arg_dag`, `cross_width`, `modular_cut` + witness-driven `EVAL (L0 <wit>)` & chained `EVAL`) and Track B (`prop_logic`, `nat_induction`, `list_induction`, `reach_invariants`, `nat_comm_via_lemma`, `list_map_fold_rev` + mid-branch `LEARN`).
   - Applies exact **mutation-boundary prefix-deduplicated loss masking** (`0.0` on framing, Zone 1, replies, rolled-back attempts, and already-trained surviving prefixes) and Worst-Fit Decreasing bin-packing (`98.6%` efficiency at `block_size = 2048`).
3. **Stage-2 Sign-Aware Rollback GRPO ([`grpo.py`](../python/tracett_lm/grpo.py)):**
   - Batched left-padded KV-cached rollouts recording exact per-turn packed 32-byte masks & sampling log-probs (`|new_lp - old_lp| < 1e-4`), Zone-3 mirroring for 6-role `ActionRole` attribution (`SURVIVING`, `DIAGNOSTIC`, `RECOVERY_BACK`, `UNFORCED_BACK`, `ROLLED_BACK_ATTEMPT`, `FAILING_TAIL`), sign-aware credit assignment preventing `BACK` collapse, Schulman k3 KL regularization, domain-aware oracle gating (penalizing `O_SMT` on pure Lean families), alternating 1:1 Track-A/Track-B `JointABGradualOODCurriculum` with AZR frontier replay, and `1–4` tombstone forced-failure seeding (`--forced-fail-prob`, `--max-forced-bans`).
4. **Test-Time Verifier Search ([`search.py`](../python/tracett_lm/search.py)):**
   - Three compute-matched GPU-batched search algorithms (`B ∈ {16, 64, 256}`): **Arm A (`Best-of-N`)**, **Arm B (`BAN` Escalation)** carrying Zone-2 tombstones across attempts under `wit_policy="latest_1"`, and **Arm C (`BFS-Tree`)** verifier-pruned log-prob-guided best-first tree search.
5. **Interactive Workbench ([`workbench.py`](../python/tracett_lm/workbench.py), [`workbench_ui.py`](../python/tracett_lm/workbench_ui.py)):**
   - Zero-dependency local HTTP workbench (`http://127.0.0.1:8765`) supporting both Rust Track-A and Lean 4 Track-B sessions, Split Mode pseudocode pretty-printing, live 252-token LL(2) logit-mask palette, shadow `WIT` evaluator, and live checkpoint assistant + search strategies.

---

## 6. Glossary

| Term | Plain-English Meaning in TraceTT | Where in Code |
| :--- | :--- | :--- |
| **Token / Lexer** | Maps raw text (`"BV32"`) 1-to-1 to a frozen 1-byte ID (`Token::BV32 = 194`, `0..251`). | [`vocab.rs`](../crates/tracett-core/src/vocab.rs) |
| **Surface AST** | Tree matching exact user/LLM syntax, including sugar (`->`, `_`, overloaded `add`). | [`ast.rs`](../crates/tracett-core/src/ast.rs) |
| **LL(2) Parser** | Reads tokens left-to-right peeking at most 2 tokens ahead, $O(n)$, zero backtracking. | [`parser.rs`](../crates/tracett-core/src/parser.rs) |
| **Core IR** | Explicitly typed internal representation (`CoreTerm`, `CoreCode`) for evaluation & oracles. | [`core_term.rs`](../crates/tracett-core/src/core_term.rs) |
| **Bidirectional Typing** | Splits elaboration into bottom-up `synth` (infer) and top-down `check` (verify expected type). | [`check.rs`](../crates/tracett-core/src/check.rs) |
| **De Bruijn Index (`^k`) vs. Level (`$j`)** | `^0` counts outward from innermost local binder; `$0` counts inward from root goal context (never shifts). | [`core_term.rs`](../crates/tracett-core/src/core_term.rs) |
| **WHNF / NbE** | Fuel-bounded Weak Head Normal Form and full normalization for type conversion & `EVAL`. | [`eval.rs`](../crates/tracett-core/src/eval.rs) |
| **Logit Masking** | Zeroes probabilities of grammar/scope/arity-illegal next bytes before sampling. | [`mask.rs`](../crates/tracett-core/src/mask.rs) |
| **`WitPolicy::Latest(1)`** | Keeps only the most recent Zone-2/3 diagnostic `WIT` payload so context stays bounded at depth. | [`machine.rs`](../crates/tracett-core/src/machine.rs) |
| **Differential Fuzzing** | Cross-checks independent evaluators (`EVAL`/brute-force vs. Z3 `O_SMT`) across 120K+ formulas. | [`bin/diff_fuzz.rs`](../crates/tracett-core/src/bin/diff_fuzz.rs) |
| **Prefix-Dedup Loss Masking** | Zeroes SFT loss on framing, Zone 1, kernel replies, rolled-back attempts, & repeated prefixes. | [`datagen.py`](../python/tracett_lm/datagen.py), [`sft.py`](../python/tracett_lm/sft.py) |
| **Sign-Aware Rollback GRPO** | Masks rolled-back attempts when `adv > 0` and protects `RECOVERY_BACK`/`DIAGNOSTIC` when `adv < 0`. | [`grpo.py`](../python/tracett_lm/grpo.py) |
| **AZR Frontier Replay** | Retains verifiable self-play problems in the learnability sweet spot (`0 < pass_rate < 1`). | [`grpo.py`](../python/tracett_lm/grpo.py) |
| **Schulman k3 KL** | Non-negative per-token KL estimator `exp(ref - new) - (ref - new) - 1` anchoring Stage-2 RL. | [`grpo.py`](../python/tracett_lm/grpo.py) |
