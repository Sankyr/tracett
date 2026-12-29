# TraceTT Codebase Reorganization & Refactor Plan

**Status:** Proposal (post-Milestone 6 / Phase 6.4, baseline commit `543146a`)  
**Scope:** Structural reorganization only — **zero behavioral, protocol, checkpoint-format, or benchmark changes**. Every existing `checkpoints/*.pt` file, `data/*` shard, and all `140/140` tests (`30` Rust + `110` CPU Python) must remain 100% compatible after every single step.

---

## 1. Why Refactor Now?

Across Milestones 0–6 the repository grew to **~43.8K LOC** without changing its initial flat file layout. Static analysis of current file sizes and internal imports reveals four concrete structural bottlenecks:

| Area | Current State | Main Pain Points |
|---|---|---|
| **`python/tracett_lm/`** | `23` flat files (`~21K` LOC) | Mixes core library code, 2.5K-line monoliths (`datagen.py` `2,721`, `grpo.py` `2,557`, `datagen_track_b.py` `1,889`), external benchmarks (`lean_bench_transfer.py` `960`, `souper_transfer.py` `385`), a `3.7K`-LOC web app (`workbench.py` + `workbench_ui.py`), and `9` chronological phase runners (`eval_phase54..64.py`, `eval_track_b.py`, `fullset_eval.py`). |
| **Inverted Python imports** | Cross-layer spaghetti | `SPEC_WORKED_EXAMPLES` lives in `workbench.py` and is imported by `9` modules (`grpo.py`, `datagen_track_b.py`, `souper_transfer.py`, `eval_phase61..64.py`). `load_checkpoint` lives in `sft.py`. `collect_batched_rollouts` and token ID constants live in `grpo.py`. Phase scripts import private helpers from earlier phase scripts (`eval_phase64` → `eval_phase63`, `eval_phase62b` → `eval_phase61`). |
| **`lean/TraceTT/Server.lean`** | `1` file (`2,491` LOC) | Combines S-expr codec, surface-to-Lean elaboration, tactic execution (`IND`/`RW`/`UNFOLD`/`TRY`/`LEARN`), hybrid Z3 oracle queries, and the stateful stdio RPC loop in one file. |
| **`crates/tracett-core/src/`** | `12` flat files (`~13.7K` LOC) | Generally healthy, except `machine.rs` (`2,339` LOC) mixes core 3-zone transitions with `BACK`/`BAN` compaction and `WIT` filtering, and the 4 architectural layers (syntax, Track-A kernel, oracles, runtime) are visually flat. |

---

## 2. Target Directory Structure

```text
TraceTT/
├── Cargo.toml
├── pyproject.toml
├── README.md
│
├── crates/
│   ├── tracett-core/src/                # Keep 1 Rust crate; group into 4 internal layers
│   │   ├── lib.rs
│   │   ├── syntax/                      # Layer 1: Frozen v11 wire & grammar layer
│   │   │   ├── mod.rs
│   │   │   ├── vocab.rs                 # 252-token bijection
│   │   │   ├── ast.rs                   # Surface AST + anti-DoS caps
│   │   │   ├── parser.rs                # Strictly LL(2) parser
│   │   │   ├── printer.rs               # Canonical printer + cap(expr, 64)
│   │   │   └── mask.rs                  # 256-token LL(2) + scope/arity mask
│   │   ├── track_a/                     # Layer 2: Rust Track-A kernel
│   │   │   ├── mod.rs
│   │   │   ├── core_term.rs             # Core IR + De Bruijn shift/subst
│   │   │   ├── check.rs                 # Bidirectional elaborator
│   │   │   └── eval.rs                  # Fuel-bounded NbE + decide
│   │   ├── oracles/                     # Layer 3: Shared classical oracles
│   │   │   ├── mod.rs
│   │   │   ├── fuzz.rs                  # O_FUZZ counterexample fuzzer
│   │   │   └── smt.rs                   # O_SMT encoder + libz3.so FFI
│   │   ├── runtime/                     # Layer 4: 3-zone machine & backends
│   │   │   ├── mod.rs
│   │   │   ├── backend.rs               # KernelBackend trait + LeanWorkerPool
│   │   │   ├── machine.rs               # SearchMachine state & turn execution
│   │   │   └── ban.rs                   # Split from machine.rs: BACK compaction, filter_wit, WitPolicy
│   │   └── bin/diff_fuzz.rs
│   └── tracett-py/src/lib.rs            # Unchanged PyO3 bridge
│
├── lean/TraceTT/
│   ├── Prelude.lean                     # Closed v11 stdlib (unchanged)
│   ├── Codec.lean                       # S-expr tokenizer, parser, canonical printer
│   ├── Elaborate.lean                   # SurfaceTerm -> Lean Expr elaborator
│   ├── Tactics.lean                     # INTRO / IND / RW / UNFOLD / TRY / LEARN / QED cert
│   ├── OracleBridge.lean                # QUERY_GOAL / ACCEPT_ORACLE* hybrid Z3 bridge
│   └── Server.lean                      # Thin per-session MetaM table + stdio RPC loop
│
├── python/tracett_lm/                   # Clean reusable library (no phase-specific scripts)
│   ├── __init__.py
│   ├── tokens.py                        # Canonical token-ID constants (PAD/BOS/EOS/BAN/EVAL/LEARN/...)
│   ├── model/
│   │   ├── __init__.py
│   │   ├── transformer.py               # TraceTTLM + ModelConfig presets
│   │   ├── optim.py                     # FastMuon + AdamW split + WSD schedule
│   │   └── checkpoint.py                # load_checkpoint / save_checkpoint (decoupled from sft.py)
│   ├── data/
│   │   ├── __init__.py
│   │   ├── segmenter.py                 # Shared prefix-dedup segmenter + .pt shard I/O
│   │   ├── track_a.py                   # Track-A procedural generators & trace synthesis
│   │   ├── track_b.py                   # Track-B Lean 4 procedural generators & OOD templates
│   │   └── joint.py                     # Balanced Track A+B shard merger
│   ├── train/
│   │   ├── __init__.py
│   │   ├── sft.py                       # PackedSegmentDataset + Stage-1 SFT trainer
│   │   ├── rollouts.py                  # KV-cached batched rollout engine + EpisodeRollout
│   │   ├── curricula.py                 # AZR / GradualOOD / TrackB / JointAB + multi-BAN forced-fail seeding
│   │   └── grpo.py                      # Sign-Aware Rollback GRPO update + CLI
│   ├── search/
│   │   ├── __init__.py
│   │   ├── decode.py                    # Shared batched masked single-turn decoder
│   │   ├── best_of_n.py                 # Arm A
│   │   ├── ban_escalation.py            # Arm B
│   │   └── bfs_tree.py                  # Arm C
│   ├── eval/
│   │   ├── __init__.py
│   │   ├── metrics.py                   # Wilson CI, exact McNemar, paired comparison, JSON I/O
│   │   ├── runner.py                    # Unified greedy, pass@k, forced-recovery, 0-axiom, EVAL/LEARN audits
│   │   └── benchmarks/
│   │       ├── __init__.py
│   │       ├── spec.py                  # 9 Spec Worked Examples (moved out of workbench.py)
│   │       ├── lean_transfer.py         # 30 core + 105 extended Lean 4 theorems
│   │       └── souper.py                # 52 LLVM InstCombine / Souper BV targets
│   └── workbench/
│       ├── __init__.py
│       ├── __main__.py                  # Supports `python -m tracett_lm.workbench`
│       ├── pretty.py                    # S-expr -> Split Mode pseudocode pretty-printer
│       ├── server.py                    # HTTP API + WorkbenchState + assistant/search routes
│       └── static/                      # Extracted from workbench_ui.py
│           ├── index.html
│           ├── app.js
│           └── styles.css
│
├── experiments/                         # Runnable experiment drivers (outside library package)
│   ├── exp05_08_ablations.py            # Ablations & full-set tight-CI evals
│   ├── exp09_10_track_b.py              # Track-B SFT, hybrid WIT, & GRPO
│   ├── exp11_13_joint_and_search.py     # Joint A+B SFT/GRPO & Phase 6.2 search
│   ├── exp13b_reviewer_controls.py      # Unmasked & step-matched controls
│   ├── exp14_phase63_transfer.py        # Phase 6.3 powered transfer, v2 eval, & Exp 14b search
│   ├── exp15_scaling_sweep.py           # Phase 6.4 3M->10M->28M scaling, 28M GRPO, & search
│   └── make_figures.py                  # Moved from scripts/make_figures.py
│
├── tests/
│   ├── worked_examples/
│   ├── diff_fuzz/
│   └── lm/                              # Mirror python/tracett_lm/{model,data,train,search,eval,workbench}
│
└── docs/
    ├── REPORT.md
    ├── ARCHITECTURE.md
    ├── REFACTOR_PLAN.md                 # This document
    ├── tracett_v11_spec.md
    ├── BACKLOG.md
    ├── REVIEW_CRITIQUES.md
    ├── figures/
    ├── experiments/
    ├── handoffs/                        # Move PROJECT_HANDOFF.md & MILESTONE*_HANDOFF.md here
    └── archive/
```

---

## 3. Dependency Rules (Target DAG)

Every subpackage must only import **downward**:

```text
experiments/  &  tracett_lm.workbench
            │
            ▼
      tracett_lm.eval   ◄────  tracett_lm.search
            │                        │
            ▼                        ▼
            └──► tracett_lm.train ◄──┘
                       │
                       ▼
                 tracett_lm.data
                       │
                       ▼
          tracett_lm.model  +  tracett_lm.tokens
                       │
                       ▼
                 tracett_core  (Rust / Lean 4)
```

Key invariant: **`model/`, `data/`, `train/`, and `eval/benchmarks/` must NEVER import from `workbench/` or `experiments/`.**

---

## 4. Non-Goals (What NOT to Over-Engineer)

- **Do NOT split `crates/tracett-core` into multiple Cargo crates.** Keeping one crate with 4 internal submodules preserves fast incremental compilation, single-crate `pub(crate)` ergonomics, and zero changes to `crates/tracett-py/Cargo.toml`.
- **Do NOT change `.pt` checkpoint keys or `.pt` dataset shard schemas.** `ModelConfig` serialization and `state_dict` keys stay untouched so every existing checkpoint in `checkpoints/*.pt` loads identically.
- **Do NOT change `tracett-lean`'s CLI/stdio protocol or `lean/lakefile.toml`'s `root = "TraceTT.Server"`.**

---

## 5. Step-by-Step Execution Plan

Execute strictly **one step per commit** on a feature branch (e.g., `refactor/repo-structure`), running the verification gate after every step before moving on.

### Step 0 — Baseline Lock & Safety Branch
1. Create a clean branch from `main`:
   ```bash
   git checkout -b refactor/repo-structure
   ```
2. Run the full baseline test suite to confirm a clean `140/140` starting point:
   ```bash
   cargo test --offline -p tracett-core
   CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -v
   ```

---

### Step 1 — Extract Python Foundations (`tokens.py`, `model/`, `eval/benchmarks/`)
Breaks the worst inverted dependencies first (`SPEC_WORKED_EXAMPLES` out of `workbench.py`, `load_checkpoint` out of `sft.py`, token IDs out of `grpo.py`).

1. Create `python/tracett_lm/tokens.py` holding `PAD_ID`, `BOS_ID`, `EOS_ID`, `Z1_ID`, `Z2_ID`, `Z3_ID`, `BAN_ID`, `BACK_ID`, `FAIL_ID`, `FOCUS_ID`, `EVAL_ID`, `LEARN_ID`, `NEWLINE_ID`, etc.
2. Create `python/tracett_lm/model/` (`transformer.py`, `optim.py`, `checkpoint.py`):
   - Move `ModelConfig`, `TraceTTLM`, `MUDDConnection`, `build_doc_positions_and_mask` from `model.py` → `model/transformer.py`.
   - Move `optim.py` → `model/optim.py`.
   - Move `load_checkpoint` (and a thin `save_checkpoint` helper) from `sft.py` → `model/checkpoint.py`.
3. Create `python/tracett_lm/eval/benchmarks/`:
   - Move `SPEC_WORKED_EXAMPLES` from `workbench.py` → `eval/benchmarks/spec.py`.
   - Move `lean_bench_transfer.py` → `eval/benchmarks/lean_transfer.py`.
   - Move `souper_transfer.py` → `eval/benchmarks/souper.py`.
4. Leave temporary 3-line compatibility re-exports at old module paths (or update imports across `tracett_lm/` and `tests/` immediately).
5. **Gate:** `CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -v` (`110/110` passing) + smoke-load one existing checkpoint (`checkpoints/grpo_joint_ab_v2_plain_12l_256d.pt`).

---

### Step 2 — Split Python Data & Training (`data/`, `train/`)
Decomposes the two largest Python monoliths (`datagen.py` `2,721` LOC and `grpo.py` `2,557` LOC).

1. Create `python/tracett_lm/data/`:
   - Extract shared segmenter / loss-masking / `.pt` shard writer (`extract_sft_segments`, `write_shard`, `strip_wit_from_tokens`) into `data/segmenter.py`.
   - Move Track-A generators (`datagen.py`) → `data/track_a.py`, Track-B generators (`datagen_track_b.py`) → `data/track_b.py`, and shard merger (`joint_ab.py`) → `data/joint.py`.
2. Create `python/tracett_lm/train/`:
   - Move `sft.py` → `train/sft.py` (add `train/sft.py` CLI entrypoint or keep `python -m tracett_lm.train.sft`).
   - Split `grpo.py` cleanly into:
     * `train/rollouts.py`: `TurnRecord`, `EpisodeRollout`, `ActionRole`, `_EpisodeTracker`, `_sample_from_masked_logits`, `collect_batched_rollouts`.
     * `train/curricula.py`: `RUNG1_TEMPLATES`, `AZRCurriculum`, `GradualOODCurriculum`, `TrackBGradualOODCurriculum`, `JointABGradualOODCurriculum`, `_build_forced_failure_prefix`.
     * `train/grpo.py`: `compute_turn_weight`, `compute_episode_reward`, `compute_turn_policy_logprobs`, `grpo_update_step`, `train_grpo`, CLI.
3. **Gate:** `CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -v` (verifies exact on-policy log-prob parity `max_diff < 1e-4` across Track A, Track B, Joint, and multi-`BAN`!).

---

### Step 3 — Split Search & Consolidate Evaluation (`search/`, `eval/`, `experiments/`)
Eliminates cross-phase import chains and duplicated stats/audit code.

1. Create `python/tracett_lm/search/`:
   - Split `search.py` (`1,252` LOC) into `decode.py` (`_batched_decode_one_turn`, `_summarize_budget_outcomes`, `_is_pure_lean_problem`), `best_of_n.py`, `ban_escalation.py`, and `bfs_tree.py`.
2. Create `python/tracett_lm/eval/`:
   - `eval/metrics.py`: centralize `wilson_ci`, `mcnemar_exact`, `compare_outcomes_paired`, `_add_wilson_fields`, `_outcomes_at_budget`, JSON save/load.
   - `eval/runner.py`: centralize `load_eval_problems`, `evaluate_policy_batched`, `build_forced_recovery_problems`, `evaluate_forced_recovery_condition`, `build_disjoint_rung1_eval`, `eval_lean_k1_with_audit`, `audit_track_a_wit_eval`, and `measure_rollout_latency_and_vram`.
3. Create top-level `experiments/` and move the phase-specific CLI scripts out of `python/tracett_lm/`:
   - Move `ablations.py` + `fullset_eval.py` runners → `experiments/exp05_08_ablations.py`.
   - Move `eval_track_b.py` + `eval_phase54.py` → `experiments/exp09_10_track_b.py`.
   - Move `eval_phase61.py` + `search.py` Exp 13 CLI → `experiments/exp11_13_joint_and_search.py`.
   - Move `eval_phase62b.py` → `experiments/exp13b_reviewer_controls.py`.
   - Move `eval_phase63.py` + `eval_phase63b.py` → `experiments/exp14_phase63_transfer.py`.
   - Move `eval_phase64.py` → `experiments/exp15_scaling_sweep.py`.
   - Move `scripts/make_figures.py` → `experiments/make_figures.py` (update `ROOT` path if needed).
4. Delete any leftover flat compatibility shims once all imports in `python/`, `experiments/`, and `tests/` point to the new subpackages.
5. **Gate:** `CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -v` + `.venv/bin/python experiments/make_figures.py` (confirm generated SVGs are byte-identical!).

---

### Step 4 — Convert Workbench into a Proper Subpackage (`tracett_lm/workbench/`)
Removes the `1,391`-line Python HTML string from `workbench_ui.py` and makes UI edits ergonomic.

1. Split `workbench.py` (`2,359` LOC) + `workbench_ui.py` (`1,391` LOC) into:
   - `workbench/pretty.py`: general v11 S-expr pretty-printer & 3-zone snapshot parser.
   - `workbench/server.py`: `WorkbenchState`, HTTP handler, model/search assistant, `run_server()`.
   - `workbench/__main__.py`: preserves `.venv/bin/python -m tracett_lm.workbench --host 127.0.0.1 --port 8765`.
   - `workbench/static/{index.html, app.js, styles.css}` loaded via `importlib.resources.files("tracett_lm.workbench").joinpath("static", ...)`.
2. Update `pyproject.toml` `[tool.maturin]` (if needed for wheel builds) to include `python/tracett_lm/workbench/static/*`.
3. **Gate:** `CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -v tests/lm/test_workbench.py` + quick manual check that `GET /` serves HTML/JS/CSS cleanly.

---

### Step 5 — Split `lean/TraceTT/Server.lean` into 5 Lean Modules
Breaks the `2,491`-line Lean monolith without altering `tracett-lean`'s RPC wire format.

1. Split `lean/TraceTT/Server.lean` top-down along natural section boundaries:
   - `lean/TraceTT/Codec.lean`: `SExpr`, parser, canonical printer, token/hex formatting.
   - `lean/TraceTT/Elaborate.lean`: `SurfaceTerm` → Lean `Expr`, binder resolution, stdlib name tables, `betaIotaNorm`.
   - `lean/TraceTT/Tactics.lean`: `INTRO`, `IND` (incl. `Eq` discrimination/injectivity), `TRY`, `RW`, `UNFOLD`, `LEARN` (`thmDecl`), and `QED` kernel check.
   - `lean/TraceTT/OracleBridge.lean`: `QUERY_GOAL`, `ACCEPT_ORACLE`, `ACCEPT_ORACLE_AXIOM`.
   - `lean/TraceTT/Server.lean`: `SessionState`, `SAVE`/`RESTORE`, `main` stdio RPC loop (keeps `root = "TraceTT.Server"` in `lean/lakefile.toml` unchanged!).
2. Update `lean/TraceTT.lean` to import all 6 modules (`Prelude`, `Codec`, `Elaborate`, `Tactics`, `OracleBridge`, `Server`).
3. **Gate:**
   ```bash
   (cd lean && lake build)
   cargo test --offline -p tracett-core --test milestone5_track_b
   CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -v tests/worked_examples/test_track_b_py.py
   ```

---

### Step 6 — Group `crates/tracett-core/src/` into 4 Internal Submodules
Pure Rust module-tree cleanup inside the single `tracett-core` crate.

1. Move files via `git mv` into `syntax/`, `track_a/`, `oracles/`, and `runtime/`, adding `mod.rs` per folder.
2. Extract `BACK` compaction, `compact_to_surface`, `filter_wit`, and `WitPolicy` pruning from `machine.rs` (`2,339` LOC) into `runtime/ban.rs`.
3. Keep `crates/tracett-core/src/lib.rs` re-exporting public types cleanly so `crates/tracett-py/src/lib.rs`, `tests/*.rs`, and `bin/diff_fuzz.rs` need minimal or zero import churn.
4. **Gate:**
   ```bash
   cargo test --offline -p tracett-core
   cargo run --release --offline -p tracett-core --bin diff_fuzz -- --ground 1000 --quant 500
   .venv/bin/maturin develop --offline --manifest-path crates/tracett-py/Cargo.toml
   CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -v
   ```

---

### Step 7 — Mirror `tests/lm/`, Organize `docs/handoffs/`, & Update Docs
1. Mirror `python/tracett_lm/` subpackages under `tests/lm/` (e.g., `tests/lm/model/`, `tests/lm/data/`, `tests/lm/train/`, `tests/lm/search/`, `tests/lm/eval/`, `tests/lm/workbench/`).
2. Move `PROJECT_HANDOFF.md`, `docs/MILESTONE5_HANDOFF.md`, and `docs/MILESTONE6_HANDOFF.md` into `docs/handoffs/` (updating inbound links in `README.md`, `docs/ARCHITECTURE.md`, and `docs/REPORT.md`).
3. Update file paths and CLI commands in `README.md` and `docs/ARCHITECTURE.md`.
4. **Final Verification Gate:**
   ```bash
   (cd lean && lake build)
   cargo test --offline -p tracett-core
   .venv/bin/maturin develop --offline --manifest-path crates/tracett-py/Cargo.toml
   CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -v
   .venv/bin/python experiments/make_figures.py
   git diff --stat main
   ```

---

## 6. Quick Checklist

- [ ] **Step 0:** Branch `refactor/repo-structure` + baseline `140/140` green
- [ ] **Step 1:** `tokens.py`, `model/`, `eval/benchmarks/` (`SPEC_WORKED_EXAMPLES` & `load_checkpoint` decoupled)
- [ ] **Step 2:** `data/` + `train/` (`datagen.py` & `grpo.py` decomposed)
- [ ] **Step 3:** `search/`, `eval/{metrics,runner}.py`, & `experiments/` runners consolidated
- [ ] **Step 4:** `workbench/` subpackage + `static/{index.html,app.js,styles.css}`
- [ ] **Step 5:** `lean/TraceTT/` split (`Codec`, `Elaborate`, `Tactics`, `OracleBridge`, `Server`) + `lake build`
- [ ] **Step 6:** `crates/tracett-core/src/` 4-layer submodules + `runtime/ban.rs` + `maturin develop`
- [ ] **Step 7:** `tests/lm/` mirror, `docs/handoffs/`, doc link updates, full `140/140` green & merge to `main`
