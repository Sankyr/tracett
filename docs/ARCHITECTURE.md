# TraceTT — Architecture & Codebase Walkthrough

> **Who this guide is for:** You have read the executive overview in [`README.md`](../README.md) (and optionally the frozen v11 specification in [`docs/tracett_v11_spec.md`](tracett_v11_spec.md)) and want to understand *how* the repository implements a programming language, bidirectional typechecker, evaluator, Z3/Lean 4 oracle bridge, 3-zone search machine, LL(2) logit mask, and ~10M–28M pure-reasoning transformer stack—even if you have never built a programming language or compiler before.

---

## 1. Directory Layout

```text
TraceTT/
├── README.md                           # Concise executive overview & flagship results
├── Cargo.toml                          # Rust workspace root (tracett-core + tracett-py)
├── pyproject.toml                      # Python package + maturin Rust extension config
├── docs/
│   ├── ARCHITECTURE.md                 # You are here — file-by-file walkthrough & glossary
│   ├── REPORT.md                       # Unified paper-style technical report (Exp 01–21c)
│   ├── tracett_v11_spec.md             # Frozen v11 specification (252-token grammar & semantics)
│   ├── BACKLOG.md                      # Deferred design ideas & future ablations
│   ├── figures/                        # Publication SVG figures generated from exp05–exp15 JSONs
│   ├── experiments/                    # Individual experiment reports (01–21, 13b, 14b, 15b)
│   ├── handoffs/                       # Active MILESTONE8/9_HANDOFF.md + archive/ (PROJECT & M5–M7)
│   └── archive/                        # Historical v2–v10 specs, REFACTOR_PLAN.md, REVIEW_CRITIQUES*.md, & model_template.py
├── lean/                               # Pure Lean 4 core Track-B MetaM server (zero Mathlib)
│   ├── lean-toolchain                  # Pinned Lean 4 toolchain (`leanprover/lean4:v4.37.1`)
│   ├── lakefile.toml                   # Lake build config (`tracett-lean`, root = `TraceTT.Server`)
│   ├── TraceTT.lean                    # Library root importing all 6 modules
│   └── TraceTT/
│       ├── Prelude.lean                # Closed v11 stdlib (Nat/Int/BV/List/Reach/Inv/Eqv + rfl gates)
│       ├── Codec.lean                  # S-expr lexer/parser, canonical printer, & hex/Nat/Int codec
│       ├── Elaborate.lean              # SurfaceTerm -> Lean Expr elaborator & beta-iota normalization
│       ├── Tactics.lean                # INTRO / IND / RW / UNFOLD / TRY / LEARN / QED certification
│       ├── OracleBridge.lean           # QUERY_GOAL / ACCEPT_ORACLE* (isolates `mkOracleProofTerm`)
│       └── Server.lean                 # Thin persistent multi-session MetaM table & stdio RPC loop
├── crates/
│   ├── tracett-core/                   # Single Rust crate grouped into 4 internal architectural layers
│   │   ├── src/
│   │   │   ├── lib.rs                  # Layer declarations + top-level compatibility re-exports
│   │   │   ├── syntax/                 # Layer 1: Frozen v11 wire & grammar layer
│   │   │   │   ├── vocab.rs            # 252-token 1-byte vocabulary & tokenizer
│   │   │   │   ├── ast.rs              # Surface AST (exact parser output) + anti-DoS caps
│   │   │   │   ├── parser.rs           # Strictly LL(2) parser + canonical/cap checks
│   │   │   │   ├── printer.rs          # Canonical token printer + cap(expr, 64) for BAN
│   │   │   │   └── mask.rs             # 256-token LL(2) + scope/arity logit mask (Track A + B)
│   │   │   ├── track_a/                # Layer 2: Rust Track-A kernel
│   │   │   │   ├── core_term.rs        # Internal Core IR + De Bruijn shift/subst
│   │   │   │   ├── check.rs            # Bidirectional typechecker & elaborator
│   │   │   │   └── eval.rs             # Fuel-bounded evaluator, conversion, & decide
│   │   │   ├── oracles/                # Layer 3: Shared classical oracles
│   │   │   │   ├── fuzz.rs             # O_FUZZ counterexample fuzzer
│   │   │   │   ├── smt.rs              # O_SMT `encode_smt_query` + in-process Z3 FFI
│   │   │   │   └── smt_cert.rs         # Proof-carrying Lean 4 `bv_decide`/`omega`/`grind` cert exporter
│   │   │   ├── runtime/                # Layer 4: 3-zone search machine & backends
│   │   │   │   ├── backend.rs          # `KernelBackend` trait + warm sharded `LeanWorkerPool`
│   │   │   │   ├── ban.rs              # BACK compaction, `filter_wit`, & `WitPolicy` pruning
│   │   │   │   ├── lean_dispatch.rs    # Track-B Lean 4 MetaM RPC dispatch & hybrid O_SMT/O_FUZZ routing
│   │   │   │   └── machine.rs          # 3-zone transactional search machine
│   │   │   └── bin/diff_fuzz.rs        # 100K ground + 20K quantified differential fuzzer
│   │   └── tests/
│   │       ├── milestone1.rs           # Rust Track-A worked-example & mask invariant tests (13 tests)
│   │       ├── soundness_and_dos.rs    # Negative soundness, isolation, & anti-DoS gate (10 tests)
│   │       └── milestone5_track_b.rs   # Rust Track-B Lean 4 gate (6.2/6.3/6.6/6.7/6.9, LEARN, WitPolicy; 13 tests)
│   └── tracett-py/
│       └── src/lib.rs                  # PyO3 Python bindings (`Session(backend, wit_policy, ban_blocking)`, cert exports)
├── python/
│   └── tracett_lm/                     # Layered reusable ML, training, search, eval, & workbench library
│       ├── tokens.py                   # Canonical v11 token-ID constants, predicates, & palette metadata
│       ├── session.py                  # Shared `make_session` / `replay_session` lifecycle helpers
│       ├── model/
│       │   ├── transformer.py          # TraceTTLM (`8l_160d`, `12l_256d`, `16l_384d`, `looped_1p_4r_1c_384d`, KV-cache)
│       │   ├── decode.py               # Shared KV-cached masked decoding, AMP, & CUDA timing/VRAM helpers
│       │   ├── value_head.py           # Process Value Head `V(snapshot)` (`66.7K` params)
│       │   ├── jepa.py                 # Auxiliary Action-Conditioned Transition-JEPA predictor
│       │   ├── optim.py                # FastMuon (Newton-Schulz) + AdamW split + WSD schedule
│       │   └── checkpoint.py           # Extensible `load_checkpoint` / `save_checkpoint`
│       ├── data/
│       │   ├── segmenter.py            # Domain-agnostic `extract_sft_segments` / `trace_to_segments` & shard I/O
│       │   ├── track_a/                # Procedural Track-A BV superopt generator (`families.py`, `ood.py`, `shard.py`)
│       │   ├── track_b/                # Procedural Track-B Lean 4 proof generator (`families.py`, `ood.py`, `shard.py`)
│       │   ├── joint.py                # Balanced Track A+B shard merger
│       │   ├── lemma_bank.py           # Persistent 0-axiom cross-episode `VerifiedLemmaBank` & AST retriever
│       │   └── harvest.py              # Pure from-scratch verified trajectory harvester (`v3_self` flywheel)
│       ├── train/
│       │   ├── sft.py                  # Packed masked Stage-1 SFT trainer (fp16/CUDA/compile/grad-ckpt)
│       │   ├── rollouts.py             # KV-cached batched rollout engine & `ActionRole` attribution
│       │   ├── curricula.py            # AZR / GradualOOD / TrackB / JointAB + multi-BAN forced-fail seeding
│       │   ├── grpo.py                 # Stage-2 Sign-Aware Rollback GRPO update & CLI
│       │   └── value_trainer.py        # BCE & Transition-JEPA Process Value Head trainer
│       ├── search/
│       │   ├── types.py                # Shared `SearchReport`, budget metrics, & surviving Zone-2 `LEARN` check
│       │   ├── decode.py               # Shared batched logit-masked single-turn decoder
│       │   ├── best_of_n.py            # Arm A: Parallel Best-of-N
│       │   ├── ban_escalation.py       # Arm B: Cross-Attempt Zone-2 BAN Escalation
│       │   ├── bfs_tree.py             # Arm C: Verifier-Pruned Best-First Tree Search
│       │   └── ban_mcts.py             # Arm D: Stationary Multi-Restart BAN-PUCT (zero stale cache reads)
│       ├── eval/
│       │   ├── metrics.py              # Exact Wilson CIs, paired McNemar's tests, & JSON helpers
│       │   ├── audit.py                # Reusable post-eval failing-trace auditor (`audit_failing_traces`)
│       │   ├── forced_recovery.py      # Forced-recovery problem construction & multi-failure depth scaling
│       │   ├── runner.py               # Unified greedy/pass@k, 0-axiom, witness-EVAL, & latency audits
│       │   └── benchmarks/
│       │       ├── firewall.py         # Single canonical `load_all_eval_exclusion_keys()` zero-contamination firewall
│       │       ├── spec.py             # All 9 Spec Worked Examples (`6.1`–`6.9`)
│       │       ├── lean_transfer.py    # 30 core + 105 extended real Lean 4 Init/miniF2F/Inv theorems
│       │       ├── souper.py           # 52 external LLVM InstCombine / Souper BV targets
│       │       └── souper_520.py       # 520 stratified Souper `.opt` / LLVM IR benchmark & SSA frontend
│       ├── baselines/
│       │   ├── classical.py            # Bottom-up Track-A OE+CEGIS, Track-B rule BFS, & uniform mask random
│       │   └── llm_harness.py          # Local OpenAI-compatible LLM interactive harness (Qwen3.5-4B/9B)
│       ├── bridges/
│       │   ├── llvm_souper.py          # LLVM IR <-> TraceTT bridge, Z3/Lean `bv_decide` validator, & hybrid router
│       │   └── lean_io.py              # Live `.lean` file elaborator, fallback bank, & standalone `lean` CLI export
│       └── workbench/
│           ├── __main__.py             # CLI entrypoint (`python -m tracett_lm.workbench`)
│           ├── pretty.py               # General v11 S-expr pretty-printer & 3-zone snapshot parser
│           ├── catalog.py              # Preset/dataset registry (`souper_520`..`lean_extended_105`), strategies, & procedural resolvers
│           ├── state.py                # `WorkbenchState`, `ModelManager`, `ValueHeadManager`, lemma bank, certs, & search/undo ops
│           ├── server.py               # Thin stdlib HTTP handler (`/api/{problem,session,model,lemmas}/*`) & CLI entrypoint
│           └── static/                 # Extracted HTML/CSS/JS workbench UI (`index.html`, `app.js`, `styles.css`)
├── experiments/                        # Runnable experiment drivers (outside library package)
│   ├── exp05_08_ablations.py           # Core ablations & Exp 07 full-set tight-CI pass
│   ├── exp09_10_track_b.py             # Track-B SFT, hybrid WIT, & Stage-2 GRPO evaluation
│   ├── exp11_13_joint_and_search.py    # Joint A+B SFT/GRPO & Phase 6.2 search (Exp 11–13)
│   ├── exp13b_reviewer_controls.py     # Unmasked decoding & step-matched transfer controls
│   ├── exp14_phase63_transfer.py       # Powered transfer, Joint v2 eval, & Exp 14b search/k4
│   ├── exp15_scaling_sweep.py          # 3M->9.71M->28.4M scaling, 28M GRPO, & 28M search
│   ├── exp15b_mask_hardening.py        # Mask hardening & Lean 105 baseline refresh
│   ├── exp16_classical_baselines.py    # Classical OE+CEGIS, Track-B rule BFS, & random mask
│   ├── exp17_llm_upper_bound.py        # Local Qwen3.5-4B/9B Pareto & 3-Zone vs. Flat-CoT
│   ├── exp18_looped_depth.py           # 10.87M looped_1p_4r_1c_384d & adaptive R=2->8
│   ├── exp19_value_ban_mcts.py         # ProcessValueHead, Transition-JEPA, & Arm D BAN-PUCT
│   ├── exp20_v3_flywheel.py            # Pure from-scratch v3_self flywheel & lemma bank
│   ├── exp21_v1_systems_and_zero_axiom.py # Souper 520 hybrid router, live .lean, & 0-ax certs
│   ├── exp21b_kernel_and_mask_fixes.py # Lean TRY/constructor fix & Exact-BAN trie eval
│   ├── exp21c_kv_cache_arm_b_audit.py  # Paired per_loop vs. shared_last Arm B ceiling audit
│   └── make_figures.py                 # Zero-dependency SVG figure generator (`docs/figures/`)
└── tests/
    ├── worked_examples/                # Python PyO3 replay tests (Track A: 6.1/6.4/6.5/6.8; Track B: 6.2/6.3/6.6/6.7/6.9)
    ├── diff_fuzz/                      # Python regression & diff_fuzz smoke tests
    └── lm/                             # Mirrored subpackage tests (`model/`, `data/`, `train/`, `search/`, `eval/`, `workbench/`) + DAG test
```

---

## 2. Life of a Single TraceTT Turn

Every command the model emits (e.g., `STEP @0 : (Code BV32 BV32) := ...` on Track A, or `IND $0` / `LEARN L1 : ...` on Track B) passes through a fixed deterministic assembly line:

```text
  Raw text or 1-byte IDs (0..251)
          │
          ▼  [1. Tokenizer: syntax/vocab.rs]
  Vec<Token>  (flat 1-byte enum sequence)
          │
          ▼  [2. Parser: syntax/parser.rs → syntax/ast.rs]
  Cmd / SurfaceTerm  (LL(2) recursive-descent tree + canonicality checks)
          │
          ▼  [3. Elaborator / Typechecker]
  ┌─────────────────────────┴─────────────────────────┐
  │ Track A (Rust: track_a/check.rs → core_term.rs)   │ Track B (Lean 4 MetaM: Elaborate/Tactics/Server.lean)
  │ Bidirectional synth/check + CodeExpr judgment     │ Persistent MetaM RPC + O(1) MetavarContext save/restore
  ├──────────────┬──────────────┐                     ├──────────────────────┐
  ▼              ▼              ▼                     ▼                      ▼
[4a. Eval]  [4b. O_FUZZ]   [4c. O_SMT]         [4d. Lean Tactics]    [4e. Hybrid Z3 O_SMT]
(eval.rs)   (fuzz.rs)     (smt.rs → libz3.so)  (Tactics.lean)        (OracleBridge.lean → smt.rs)
  └──────────────┴──────────────┴─────────────────────┴──────────────────────┘
                             │
                             ▼  [5. 3-Zone Search Machine: runtime/machine.rs + ban.rs]
               Updates Zone 1/2/3, proof tree, DFS focus, BACK/BAN/WIT & WitPolicy
                             │
                             ▼  [6. Printer: syntax/printer.rs → syntax/vocab.rs]
                 Reply tokens (`OK`, `RES`, `FAIL`, `BAN`)
```

In reverse—*before* the transformer samples its next byte—[`syntax/mask.rs`](../crates/tracett-core/src/syntax/mask.rs) inspects the active `SearchMachine` state and current line prefix to produce a 256-entry boolean mask blocking syntactically, scope-, or arity-illegal tokens.

---

## 3. Rust Track-A Kernel & Verification Bridge (`crates/tracett-core`)

### Why Two Languages?
- **Rust (`crates/tracett-core`)** runs the Track-A kernel, evaluator, fuzzer, Z3 bridge, 3-zone search machine, and logit mask with microsecond latency and tiny memory footprint per worker during batched GRPO rollouts and test-time search.
- **Python (`python/tracett_lm`)** runs PyTorch/CUDA/Triton on the GPU (single RTX 2070 SUPER, 8 GB VRAM).
- **PyO3 + `maturin` (`crates/tracett-py`)** compiles Rust into an in-process Python extension (`tracett_core.so`) with `py.detach(...)` GIL release so multi-worker Lean/Rust stepping parallelizes cleanly.

### Layer 1: Syntax & Wire Codec (`syntax/`)
1. **[`syntax/vocab.rs`](../crates/tracett-core/src/syntax/vocab.rs):** Frozen 252-token `#[repr(u8)]` vocabulary (`0..=251`, leaving `252..=255` spare for v2) + exact bidirectional `tokenize`/`detokenize`.
2. **[`syntax/ast.rs`](../crates/tracett-core/src/syntax/ast.rs):** Surface AST (`Cmd`, `SurfaceTerm`, `SurfaceCode`, `Reply`, `BanBody`, `WitItem`) plus anti-DoS structural caps (`MAX_BV_WIDTH = 4096`, `MAX_FTYPE_ARITY = 64`, `MAX_NBE_STEPS = 50_000`, `MAX_BIGINT_BITS = 8_192`, `MAX_SMT_NODES = 50_000`, `BAN_TOKEN_BUDGET = 64`).
3. **[`syntax/parser.rs`](../crates/tracett-core/src/syntax/parser.rs):** Strictly **LL(2)** recursive-descent parser ($O(n)$, zero backtracking) enforcing canonical syntax (`N0..N15` instead of `<1>`, `BV8/16/32/64` instead of `(BV N8)`, no leading hex zeros).
4. **[`syntax/printer.rs`](../crates/tracett-core/src/syntax/printer.rs):** Canonical printer + `cap_term(term, 64)`, which iteratively prunes deepest compound subtrees and oversized leaves with `_` so every Zone-2 `BAN` tombstone stays `<= 64` tokens while remaining 100% LL(2)-parseable.
5. **[`syntax/mask.rs`](../crates/tracett-core/src/syntax/mask.rs):** Lightweight stack-based LL(2) + scope/arity/slot/hole logit mask (`[bool; 256]`) supporting both Track A and Track B.

### Layer 2: Rust Track-A Kernel (`track_a/`)
6. **[`track_a/core_term.rs`](../crates/tracett-core/src/track_a/core_term.rs):** Desugared internal Core IR (`CoreTerm`, `CoreCode`, `FType`, `FVal`) with explicit resolved `Carrier`s, curried applications, and De Bruijn index (`^k`) `shift` / `subst_loc_and_pop` operations.
7. **[`track_a/check.rs`](../crates/tracett-core/src/track_a/check.rs):** Bidirectional elaborator (`synth` bottom-up + `check` top-down) implementing both core typing and the separate `CodeExpr` judgment `Γ; Δ ⊢ e ⇐/⇒ T`, plus `HolePolicy` enforcing linear, fresh, monotonic `?h` holes in `TRY`/`STEP`.
8. **[`track_a/eval.rs`](../crates/tracett-core/src/track_a/eval.rs):** Fuel-bounded NbE (`whnf`, `normalize`, `beta_normalize_goal`, `conv`, `eval_decide`) with exact SMT-LIB2-matched arithmetic: totalized BV `div x 0 = 0`, `mod x 0 = x`, checked `k >= w` shifts, signed 1-bit BV comparisons, and Euclidean `Int` `div`/`mod`.

### Layer 3: Classical Oracles (`oracles/`)
9. **[`oracles/fuzz.rs`](../crates/tracett-core/src/oracles/fuzz.rs):** Unfolds transparent definitions, eliminates defining equality premises `(Eq _ v expr)`, exhaustively enumerates domains `<= 2,048` or runs boundary-first deterministic sampling, returning `FAIL E_TEST WIT [...]` in microseconds on buggy candidates.
10. **[`oracles/smt.rs`](../crates/tracett-core/src/oracles/smt.rs) & [`oracles/smt_cert.rs`](../crates/tracett-core/src/oracles/smt_cert.rs):** Sharing-preserving SMT-LIB2 encoder (`encode_smt_query`) calling `libz3.so` directly in-process via `libloading` with `(set-option :timeout ...)` and `(set-option :rlimit 1000000)` anti-hang guards and airtight `E_CONF` vs. `E_TEST` gating, paired with proof-carrying Lean 4 `bv_decide`/`omega`/`grind` certificate export (`smt_cert.rs`) for `0`-axiom LRAT verification. Verified by **100,000 ground + 20,000 quantified differential fuzz tests** ([`bin/diff_fuzz.rs`](../crates/tracett-core/src/bin/diff_fuzz.rs)) with **0 discrepancies**.

### Layer 4: 3-Zone Runtime & Python Bindings (`runtime/` & `tracett-py`)
11. **[`runtime/machine.rs`](../crates/tracett-core/src/runtime/machine.rs), [`runtime/lean_dispatch.rs`](../crates/tracett-core/src/runtime/lean_dispatch.rs), & [`runtime/ban.rs`](../crates/tracett-core/src/runtime/ban.rs):** Unified transactional 3-zone search machine (`zone1` static problem spec, `zone2` append-only `LEARN` lemmas + root `BAN` tombstones, `zone3` active rollback stack storing `pre_state` snapshots) with `BACK @k` / 3-phase `BACK ?h`, diagnostic `BAN` compaction (`compact_to_surface`), `filter_wit()`, DFS hole focus, configurable **`WitPolicy`** (`All` | `Latest(k)` | `None`), and toggleable Exact-`BAN` prefix-trie blocking (`ban_blocking`).
12. **[`runtime/backend.rs`](../crates/tracett-core/src/runtime/backend.rs):** `KernelBackend` trait + warm sharded `LeanWorkerPool` (default 4 workers, `13,080` tactic steps/sec in `1.24 GB` total RSS).
13. **[`crates/tracett-py/src/lib.rs`](../crates/tracett-py/src/lib.rs):** Exposes `tracett_core.Session(backend="track_a"|"lean", wit_policy="all"|"latest_1"|"none", ban_blocking=True)` with GIL-released stepping and `export_lean_proof()` / `export_smt_scripts()` / `export_lean_bv_certificates()`.

---

## 4. Pure Lean 4 Track-B Backend (`lean/TraceTT/`)

- **[`lean/TraceTT/Prelude.lean`](../lean/TraceTT/Prelude.lean):** Zero-Mathlib closed v11 standard library (`leanprover/lean4:v4.37.1`) defining `Nat`/`Int`/`BV`/`List`/`Bool`/`Reach`/`Inv`/`Eqv`/`map`/`fold`, `Decidable` order instances, `noConfusion` discrimination/injectivity helpers, and tracked `smtAxiom`.
- **[`lean/TraceTT/Codec.lean`](../lean/TraceTT/Codec.lean):** S-expression tokenizer/parser (`STerm`, `lexV11`, `parseSTermAt`) and canonical Lean `Expr → v11` printer (`printExprV11`).
- **[`lean/TraceTT/Elaborate.lean`](../lean/TraceTT/Elaborate.lean):** `SessionState`/`HoleEntry`/`LemmaEntry`, beta-iota normalization preserving user `L*` & stdlib macros, and sound surface-to-Lean elaboration (`elabSTerm` + `verifyExprType` on constructors/eliminators).
- **[`lean/TraceTT/Tactics.lean`](../lean/TraceTT/Tactics.lean):** Full Track-B tactic execution (`INTRO`/`IND`/`TRY`/`RW`/`UNFOLD`/`elim`/`subst`/transparent `Iff`) with `Lean.Meta.check` validation on `TRY`/`LEARN`, zero-axiom `Declaration.thmDecl` mid-branch `LEARN` theorems, and full Lean 4 kernel certification (`withoutModifyingEnv (addDecl decl)`) on `QED`.
- **[`lean/TraceTT/OracleBridge.lean`](../lean/TraceTT/OracleBridge.lean):** Proof-producing Track-B `O_SMT` & `EXPORT_PROOF` bridge (`QUERY_GOAL`/`ACCEPT_ORACLE*`), discharging oracle-verified goals through Lean 4's native `omega` / `grind` / `bv_decide` tactics so Track-B `QED` proofs carry strictly **`0` external axioms** across all families.
- **[`lean/TraceTT/Server.lean`](../lean/TraceTT/Server.lean):** Thin persistent multi-session `MetaM` stdio RPC server (`root = "TraceTT.Server"`) with O(1) `MetavarContext` `SAVE`/`RESTORE` and `withCurrHeartbeats`.

---

## 5. Pure-Reasoning LM, Training, Search, & Workbench (`python/tracett_lm/`)

Python modules enforce a strict **downward-only dependency DAG** (verified by [`tests/lm/test_import_dag.py`](../tests/lm/test_import_dag.py)): `model/`, `data/`, `train/`, and `eval/benchmarks/` never import from `workbench/`, `bridges/`, `baselines/`, or `experiments/`.

1. **Tokens, Session, & Model ([`tokens.py`](../python/tracett_lm/tokens.py), [`session.py`](../python/tracett_lm/session.py), [`model/transformer.py`](../python/tracett_lm/model/transformer.py), [`model/decode.py`](../python/tracett_lm/model/decode.py), [`model/value_head.py`](../python/tracett_lm/model/value_head.py), [`model/jepa.py`](../python/tracett_lm/model/jepa.py), [`model/optim.py`](../python/tracett_lm/model/optim.py), [`model/checkpoint.py`](../python/tracett_lm/model/checkpoint.py)):**
   - Pre-norm decoder-only transformer over the 256-token 1-byte vocab (`< 0.7%` embedding params) with fp32-variance `RMSNorm`, per-head `QK-Norm`, `RoPE`, `SwiGLU`, `forward_hidden(...)` seam, `forward_loop_trajectory(...)` mechanistic probe hook, document-packed block-diagonal causal attention (`build_doc_positions_and_mask`), exact incremental KV-caching (`per_loop` / `shared_last`, routed via `default_kv_cache_mode`), and toggleable `MUDD` + `XSA` (`Plain` `--no-mudd --no-xsa` is the flagship default).
   - Presets: flagship weight-tied recurrent-depth **`looped_1p_4r_1c_384d` (`10.87M`)**, `Plain` scaling presets `8l_160d` (`2.95M`), `12l_256d` (`9.71M`), `16l_384d` (`28.42M`), plus `8l_320d` (`10.4M`), `looped_tiny_test`, and `tiny_test` (`101K`).
   - Auxiliary **`ProcessValueHead`** (`66.7K` params) for `V(snapshot)` scoring, optional `ActionConditionedJEPA`, and hybrid **`FastMuon` + `AdamW`** optimizer with WSD LR schedule and Muon momentum warmup (`0.85 → 0.95`).
2. **Procedural Datagen, Lemma Bank, & Stage-1 SFT ([`data/segmenter.py`](../python/tracett_lm/data/segmenter.py), [`data/track_a/`](../python/tracett_lm/data/track_a/), [`data/track_b/`](../python/tracett_lm/data/track_b/), [`data/joint.py`](../python/tracett_lm/data/joint.py), [`data/lemma_bank.py`](../python/tracett_lm/data/lemma_bank.py), [`data/harvest.py`](../python/tracett_lm/data/harvest.py), [`train/sft.py`](../python/tracett_lm/train/sft.py)):**
   - Generates kernel-verified, 100% mask-legal clean + mistake-recovery traces across Track A and Track B, harvests pure from-scratch verified `v3_self` trajectories, maintains the persistent `0`-axiom `VerifiedLemmaBank`, and guards every generator via [`eval/benchmarks/firewall.py`](../python/tracett_lm/eval/benchmarks/firewall.py) (`load_all_eval_exclusion_keys()`, including `Souper 520`).
   - Applies exact **mutation-boundary prefix-deduplicated loss masking** (`0.0` on framing, Zone 1, replies, rolled-back attempts, and already-trained surviving prefixes) and Worst-Fit Decreasing bin-packing (`98.6%` efficiency at `block_size = 2048`).
3. **Stage-2 Sign-Aware Rollback GRPO ([`train/rollouts.py`](../python/tracett_lm/train/rollouts.py), [`train/curricula.py`](../python/tracett_lm/train/curricula.py), [`train/grpo.py`](../python/tracett_lm/train/grpo.py), [`train/value_trainer.py`](../python/tracett_lm/train/value_trainer.py)):**
   - Batched left-padded KV-cached rollouts recording exact per-turn packed 32-byte masks & sampling log-probs (`|new_lp - old_lp| < 1e-4`), 6-role `ActionRole` attribution, sign-aware credit assignment preventing `BACK` collapse, explicit `dup_ban_penalty`, Schulman k3 KL regularization, domain-aware oracle gating, alternating 1:1 Track-A/Track-B `JointABGradualOODCurriculum` with AZR frontier replay, and `1–4` tombstone forced-failure seeding.
4. **Test-Time Verifier Search ([`search/types.py`](../python/tracett_lm/search/types.py), [`search/decode.py`](../python/tracett_lm/search/decode.py), [`search/best_of_n.py`](../python/tracett_lm/search/best_of_n.py), [`search/ban_escalation.py`](../python/tracett_lm/search/ban_escalation.py), [`search/bfs_tree.py`](../python/tracett_lm/search/bfs_tree.py), [`search/ban_mcts.py`](../python/tracett_lm/search/ban_mcts.py)):**
   - Four compute-matched GPU-batched search algorithms (`B ∈ {16, 64, 256}`): **Arm A (`Best-of-N`)**, **Arm B (`BAN` Escalation)** carrying Zone-2 tombstones across attempts under `wit_policy="latest_1"` with adaptive `R = 2→6`, **Arm C (`BFS-Tree`)** verifier-pruned log-prob-guided best-first tree search, and **Arm D (`ban_mcts.py`)** Stationary Multi-Restart Value-Guided `BAN`-PUCT (`0` stale cache reads), with strict surviving Zone-2 `LEARN` accounting (`has_surviving_zone2_learn`).
5. **Evaluation, Baselines, Bridges, & Interactive Workbench ([`eval/`](../python/tracett_lm/eval/), [`baselines/`](../python/tracett_lm/baselines/), [`bridges/`](../python/tracett_lm/bridges/), [`workbench/`](../python/tracett_lm/workbench/), [`experiments/`](../experiments/)):**
   - Unified statistical metrics (`wilson_ci`, `mcnemar_exact`), failing-trace auditor (`eval/audit.py`), evaluation runners, frozen external benchmarks (`spec.py`, `lean_transfer.py`, `souper.py`, `souper_520.py`), classical & local LLM baselines (`classical.py`, `llm_harness.py`), real-world Souper/LLVM IR & live `.lean` CLI bridges (`llvm_souper.py`, `lean_io.py`), zero-dependency local HTTP workbench (`http://127.0.0.1:8765`, static HTML/CSS/JS assets with looped `R`/KV-cache controls, `ProcessValueHead` + Arm D, classical & hybrid router baselines, Souper/LLVM IR & raw `.lean` import, `VerifiedLemmaBank` drawer, and zero-axiom Lean 4 / `bv_decide` / SMT-LIB2 certificate export + `lean` CLI check), and top-level runnable experiment drivers (`experiments/exp05..exp21c*.py`, `experiments/make_figures.py`).

---

## 6. Glossary

| Term | Plain-English Meaning in TraceTT | Where in Code |
| :--- | :--- | :--- |
| **Token / Lexer** | Maps raw text (`"BV32"`) 1-to-1 to a frozen 1-byte ID (`Token::BV32 = 194`, `0..251`). | [`syntax/vocab.rs`](../crates/tracett-core/src/syntax/vocab.rs) |
| **Surface AST** | Tree matching exact user/LLM syntax, including sugar (`->`, `_`, overloaded `add`). | [`syntax/ast.rs`](../crates/tracett-core/src/syntax/ast.rs) |
| **LL(2) Parser** | Reads tokens left-to-right peeking at most 2 tokens ahead, $O(n)$, zero backtracking. | [`syntax/parser.rs`](../crates/tracett-core/src/syntax/parser.rs) |
| **Core IR** | Explicitly typed internal representation (`CoreTerm`, `CoreCode`) for evaluation & oracles. | [`track_a/core_term.rs`](../crates/tracett-core/src/track_a/core_term.rs) |
| **Bidirectional Typing** | Splits elaboration into bottom-up `synth` (infer) and top-down `check` (verify expected type). | [`track_a/check.rs`](../crates/tracett-core/src/track_a/check.rs) |
| **De Bruijn Index (`^k`) vs. Level (`$j`)** | `^0` counts outward from innermost local binder; `$0` counts inward from root goal context (never shifts). | [`track_a/core_term.rs`](../crates/tracett-core/src/track_a/core_term.rs) |
| **WHNF / NbE** | Fuel-bounded Weak Head Normal Form and full normalization for type conversion & `EVAL`. | [`track_a/eval.rs`](../crates/tracett-core/src/track_a/eval.rs) |
| **Logit Masking** | Zeroes probabilities of grammar/scope/arity-illegal next bytes before sampling. | [`syntax/mask.rs`](../crates/tracett-core/src/syntax/mask.rs) |
| **`WitPolicy::Latest(1)`** | Keeps only the most recent Zone-2/3 diagnostic `WIT` payload so context stays bounded at depth. | [`runtime/ban.rs`](../crates/tracett-core/src/runtime/ban.rs) |
| **Differential Fuzzing** | Cross-checks independent evaluators (`EVAL`/brute-force vs. Z3 `O_SMT`) across 120K+ formulas. | [`bin/diff_fuzz.rs`](../crates/tracett-core/src/bin/diff_fuzz.rs) |
| **Prefix-Dedup Loss Masking** | Zeroes SFT loss on framing, Zone 1, kernel replies, rolled-back attempts, & repeated prefixes. | [`data/segmenter.py`](../python/tracett_lm/data/segmenter.py), [`train/sft.py`](../python/tracett_lm/train/sft.py) |
| **Sign-Aware Rollback GRPO** | Masks rolled-back attempts when `adv > 0` and protects `RECOVERY_BACK`/`DIAGNOSTIC` when `adv < 0`. | [`train/grpo.py`](../python/tracett_lm/train/grpo.py) |
| **AZR Frontier Replay** | Retains verifiable self-play problems in the learnability sweet spot (`0 < pass_rate < 1`). | [`train/curricula.py`](../python/tracett_lm/train/curricula.py) |
| **Schulman k3 KL** | Non-negative per-token KL estimator `exp(ref - new) - (ref - new) - 1` anchoring Stage-2 RL. | [`train/grpo.py`](../python/tracett_lm/train/grpo.py) |
