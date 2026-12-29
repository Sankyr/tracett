# TraceTT — Milestone 7 Implementation Handoff (External Anchors, Looped Depth & Value MCTS, `v3` Verified Flywheel, & `v1.0` Zero-Axiom Systems)

> **Purpose:** Self-contained engineering & research blueprint so an agent (or developer) can pick up **Milestone 7** cleanly after Milestones 0–6 (Experiments `01–15`, `13b`, `14b`) without re-deriving settled empirical laws, benchmark schemas, statistical protocols, or kernel invariants.
>
> **Authoritative Frozen Spec:** [`docs/tracett_v11_spec.md`](../tracett_v11_spec.md) — **do NOT iterate to v12 unless explicitly triggered in Phase 7.2 (optional spare-slot scratchpad check)**. Keep the 252-token 1-byte vocabulary, LL(2) grammar, and 3-zone transactional semantics frozen across all core Milestone 7 work.
>
> **Full Prior Context:** See [`docs/REPORT.md`](../REPORT.md) (unified Experiments `01–15` technical report), [`docs/ARCHITECTURE.md`](../ARCHITECTURE.md) (codebase walkthrough), [`docs/BACKLOG.md`](../BACKLOG.md) (source research notes synthesized below), and [`docs/REVIEW_CRITIQUES7.md`](../REVIEW_CRITIQUES7.md) (pre-execution review critiques integrated across Phases `7.1–7.5` below).

---

## 1. Current Repository State & Settled Empirical Decisions (Do Not Re-Litigate)

- **Workspace:** `/home/samek/projects/TraceTT` (Milestone 6 complete + post-M6 repository refactor, shared runtime extraction, M5–6 Workbench upgrade, and `Experiment 15b` `mask.rs` hardening complete, all **148 tests green**: `32` Rust + `116` CPU Python; Milestone 2 Track-A differential fuzzing gate `100K` ground + `20K` quantified passed with `0` discrepancies).
- **Hardware & Environment:** Single local **NVIDIA RTX 2070 SUPER (8 GB VRAM)** on WSL2 Ubuntu 26.04, `.venv` (PyTorch CUDA + Triton + PyO3/`maturin` + `pytest`), Rust toolchain (`~/.cargo/bin`), Z3 FFI (`libz3.so`), and pure Lean 4 core (`leanprover/lean4:v4.37.1`, zero Mathlib, `lean/.lake/build/bin/tracett-lean`, `13,080` tactic steps/sec across 4 warm workers in `1.24 GB` RSS).

### Settled Empirical Laws from Experiments 01–15

1. **Backbone Default (`Experiment 08`):** **`Plain` (`--no-mudd --no-xsa`, RoPE + QK-Norm + SwiGLU + tied 256-token embeddings)** at `block_size = 2048`. Beats `MUDD + XSA` on Rung-1 OOD (`+6.5 pp`, `p = 0.0225`), trains `1.62×` faster (`2.33 GB` vs. `6.28 GB` VRAM), and decodes `1.6×–2.2×` faster. Never enable `MUDD` without `XSA`.
2. **3-Zone Truncation & Recency-Bounded `WIT` (`Experiments 06, 07, 09`):** Matched 3-Zone beats matched Flat CoT by `+12.0 pp` at `k_fail = 4` (`95%` vs. `83%`, `2.47×` fewer tokens, `2.9×` faster). **`WitPolicy::Latest(1)` (`wit_policy="latest_1"`)** is the universal default—matching `all` identically on Track-B `reach_k4` (`89%`, `p = 1.00`) while cutting prompt length `-13.1%` and avoiding `none` collapse (`57%`).
3. **Sign-Aware Rollback GRPO + Tool-Use Primitives (`Experiments 02–04, 10, 12, 14`):** Protecting `RECOVERY_BACK` and `DIAGNOSTIC` turns on negative-advantage episodes prevents naive-RL `BACK` collapse. Seeding domain-general `EVAL (L0 <wit>)` / `EVAL (L0 0)` strictly on ID traces enabled GRPO to more than double Track-A Frozen OOD `180` (`17.8% → 43.3%`, `p = 3.54e-9`).
4. **Native `BAN` Escalation Beats Independent `Best-of-N` & Log-Prob `BFS-Tree` (`Experiments 13, 14b, 15`):** At matched `B = 256` kernel steps (`wit_policy="latest_1"`), **Arm B (`BAN` Escalation)** reached **`91/180 (50.6%)`** on Track-A OOD `180` at `9.71M` (beating Arm A `84/180`, `p = 0.0391`, and Arm C `83/180`, `p = 0.0215`, at `1.01 GB` VRAM), and swept `4/4` suites at `28.4M`—setting an all-time single-arm record of **`58/105 (55.2%)`** on Lean `105` (`0` pure axioms, `12` live pure `LEARN` solves + first `2/8` `miniF2F.Algebra` solves) at `1.59 GB` VRAM.
5. **Verified Symbolic Mastery & Causal Joint Transfer (`Experiments 11, 13b, 14`):** Raw 256-way unmasked decoding (`use_mask=False`) produces **`0/1,149` discordant pairs** across Spec 9 + Track-A ID/R1 + Track-B ID (`10/52` identical on Souper `52`). Step-matched `v2` Joint SFT statistically beats a `3,920`-step Track-B specialist on Lean `105` (`52/105` vs. `42/105`, `p = 0.0213`, `0` pure axioms).
6. **Parameter Scaling vs. Data-to-Parameter Regime (`Experiment 15`, `2.95M → 9.71M → 28.4M` on `18.60M` tokens):**
   - `28.4M` + multi-`BAN` (`1–4` tombstones) GRPO sets all-time highs on **Track-A ID (`98.6%`)**, **Track-B ID (`96.2%`)**, **Track-A Rung-1 SFT (`76.4%`, `p = 0.0023`)**, **Deep `k_fail = 4` (`99.0%` & `98.5%`, `0/400` repeated mistakes)**, autonomous `LEARN` solves (`3 → 10` SFT; `12` pure under Arm B), and Lean `105` Arm B (`58/105`).
   - However, at `0.65` unique tokens/param (`18.6M / 28.4M`), `28.4M` originally dipped on greedy zero-shot Lean `105` (`42/105` SFT, `34/105` GRPO) vs. `9.71M` (`52/105` SFT, `48/105` GRPO). **`Experiment 15b` ([`15b_failure_audit_and_mask_hardening.md`](../experiments/15b_failure_audit_and_mask_hardening.md))** proved that most of `28.4M`'s greedy Lean `105` dip was actually cross-track `STEP`/`Code` bleed and inactive-target `BACK` loops hitting `non_mutating_cap`: tightening `mask.rs` with zero retraining lifted `28.4M` greedy Lean `105` from **`34/105 → 47/105` (`+15/-2`, `p = 0.00235`, `0` pure axioms; `Init.Data.Bool 0/10 → 8/10`)**, cut `non_mutating_cap` early deaths `35 → 2`, and drove Track-A `Souper 52` `E_TERM` to **`0.00%`** (`21.75% → 0.00%` on `9.71M`, `9.59% → 0.00%` on `28.4M`). **Both curing `28.4M`'s remaining data wall (`18.6M → 60–100M` verified tokens) + `dup_ban` repetition loops and testing weight-tied recurrent depth (`~10.7M` Looped) directly target the remaining ceiling.**

### Key Flagship Checkpoints & Cached Baselines Already on Disk (Reuse — Do Not Retrain)

| Artifact | Role |
| :--- | :--- |
| `checkpoints/grpo_joint_ab_v2_plain_12l_256d.pt` | **9.71M `v2` Joint Flagship** — 9/9 Spec, 97.6% TA ID, 80.0% TA R1, 43.3% / **50.6% Arm B** TA OOD, 45.7% / 54.3% Arm B Lean 105 (`0` pure ax), 19.2% / 23.1% Arm B Souper 52 |
| `checkpoints/grpo_joint_ab_v2_plain_16l_384d.pt` | **28.4M `v2` Multi-`BAN` Flagship** — 9/9 Spec, **98.6% TA ID**, **96.2% TB ID**, **99.0% Deep `k_fail=4` (`0/400` repeats)**, 48.9% Arm B TA OOD, **55.2% (`58/105`) Arm B Lean 105** (`0` pure ax, `2/8` `miniF2F`), 23.1% Arm B Souper 52 |
| `checkpoints/sft_joint_ab_v2_plain_{8l_160d,12l_256d,16l_384d}.pt` | Matched `2.95M / 9.71M / 28.4M` SFT scaling anchors on `data/joint_ab_v2/` (`4,608` steps) |
| `checkpoints/exp14b_v2_search_and_k4.json` & `checkpoints/exp15_scaling_and_search.json` | Full per-problem search outcomes (`B ∈ {16, 64, 256}` Arms A/B/C) & Deep `k_fail=4` outcomes for exact paired McNemar's tests |
| `data/sft_v1/eval_problems.jsonl` (500) & `data/sft_v2/ood_eval_problems.jsonl` (180) | Frozen Track-A ID & OOD benchmarks (**strictly exclude from all training/RL/distillation**) |
| `data/track_b_v1/eval_problems.jsonl` (500) & `data/track_b_v1/ood_eval_problems.jsonl` (180) | Frozen Track-B ID & OOD benchmarks (**strictly exclude from all training/RL/distillation**) |
| `LEAN_EXTENDED_TRANSFER_BENCHMARK` (`105`) & `SOUPER_TRANSFER_BENCHMARK` (`52`) | Frozen external benchmarks (**strictly exclude from all training/RL/distillation**) |

---

## 2. Core Infrastructure Map

| File | Role |
| :--- | :--- |
| [`crates/tracett-core/src/runtime/{machine.rs,ban.rs}`](../../crates/tracett-core/src/runtime/machine.rs) & [`syntax/mask.rs`](../../crates/tracett-core/src/syntax/mask.rs) | Unified 3-zone search machine (`BACK`/`BAN`/`WIT`, `WitPolicy::Latest(1)`) & 256-token LL(2) + scope/arity logit mask |
| [`crates/tracett-core/src/oracles/smt.rs`](../../crates/tracett-core/src/oracles/smt.rs) & [`runtime/backend.rs`](../../crates/tracett-core/src/runtime/backend.rs) | In-process Z3 FFI (`O_SMT`, `encode_smt_query` seam), `KernelBackend` trait, & warm 4-worker `LeanWorkerPool` |
| [`lean/TraceTT/{Prelude,Codec,Elaborate,Tactics,OracleBridge,Server}.lean`](../../lean/TraceTT/Server.lean) | Closed v11 Lean 4 stdlib, tactics, isolated `mkOracleProofTerm` seam, & persistent multi-session `MetaM` RPC server |
| [`python/tracett_lm/model/{transformer.py,optim.py,checkpoint.py}`](../../python/tracett_lm/model/transformer.py) & [`train/sft.py`](../../python/tracett_lm/train/sft.py) | `TraceTTLM` (`8l_160d`, `12l_256d`, `16l_384d`, `forward_hidden` seam), KV-cache, document-packed masked SFT (`FastMuon` + `AdamW`) |
| [`python/tracett_lm/train/{rollouts.py,curricula.py,grpo.py}`](../../python/tracett_lm/train/grpo.py) & [`data/segmenter.py`](../../python/tracett_lm/data/segmenter.py) | Sign-Aware Rollback GRPO, `JointABGradualOODCurriculum`, domain-aware oracle gating, `1–4` tombstone multi-`BAN` seeding, & domain-agnostic SFT segmenter |
| [`python/tracett_lm/search/`](../../python/tracett_lm/search/) & [`eval/{metrics.py,runner.py,benchmarks/firewall.py}`](../../python/tracett_lm/eval/runner.py) | GPU-batched Arms A (`Best-of-N`), B (`BAN` Escalation), C (`BFS-Tree`) with shared `SearchReport` / surviving-`LEARN` accounting & zero-contamination firewall |
| [`experiments/exp15_scaling_sweep.py`](../../experiments/exp15_scaling_sweep.py) & [`experiments/make_figures.py`](../../experiments/make_figures.py) | Incremental scaling/search evaluator & zero-dependency publication SVG generator (`checkpoints/exp05..exp15*.json` → `docs/figures/`) |

---

## 3. Phased Milestone 7 Plan & Exit Gates

Milestone 7 is structured into **two clean, explicitly sequenced arcs** covering 4 core phases (`7.1 → 7.4`) plus 1 optional domain-expansion stress test (`7.5`), preventing multi-track scope sprawl:

- **Arc 7A — Research & Paper Completion *(Recommended Primary Path: `7.1 → 7.2 → 7.3`)*:** Lock non-neural & LLM external Pareto anchors (`7.1`), land architecture & value-guided search upgrades (`7.2`), and run the strictly from-scratch `v3_self` verified data flywheel + persistent lemma bank (`7.3`).
- **Arc 7B — Real-World `v1.0` Systems & Showcase *(`7.4` + Optional `7.5`)*:** Graduate to real LLVM/Souper `.opt` + Alive2 + zero-axiom `omega`/`bv_decide`/LRAT certification (`7.4`, also runnable immediately after `7.1` if systems deployment takes priority) and optional deep-branching puzzle benchmarking vs. `7M` TRM (`7.5`).

---

### Phase 7.1 — External Credibility Anchors *(Zero New Training — Experiments 16 & 17)*
**Goal:** Establish rigorous non-neural lower bounds and large-LLM upper bounds on the **exact same `tracett_core.Session` verifier budgets (`B ∈ {16, 64, 256}`)** *and* **matched wall-clock time** before mutating models or data—quantifying both *neural guidance lift per oracle call* and the *accuracy vs. params/VRAM/latency/cost Pareto frontier*.

1. **Classical Non-Neural & Random-Search Oracle Baselines (`Experiment 16`, CPU-only — Backlog §6, Critique §1):**
   - Implement `python/tracett_lm/baselines/classical.py` (emitting the shared `SearchReport` schema from `tracett_lm.search.types`, + fast CPU unit tests in `tests/lm/baselines/test_classical_baselines.py`):
     * **Track A (`Track-A OOD 180` & `Souper 52`):**
       1. *Cost-Ordered Bottom-Up Enumerative Synthesizer (Souper / SyGuS-style) — Matched Kernel Steps (`B ∈ {16, 64, 256}`):* Enumerates type-correct `CodeExpr` ASTs in increasing `(cost e)` order (`cost = 0, 1, 2, ...`, deduplicating observationally equivalent subtrees on small input test vectors) via `STEP @0 := <cand> → TRY → O_FUZZ → O_SMT` (with `BACK @0` on rejection), strictly capped at `B ∈ {16, 64, 256}` kernel steps.
       2. *Matched Wall-Clock Time Arm (`T ∈ {0.5s, 2.0s, 10.0s}` CPU vs. Neural Arm B GPU Latency):* Runs the bottom-up OE enumerator unconstrained in RAM (invoking Z3 only on candidates that pass local I/O test vectors) so reviewers see both sample efficiency per oracle call and realistic wall-clock parity.
       3. *Uniform Mask-Legal Random Search:* Samples tokens uniformly from `session.logit_mask(...)`, isolating `mask.rs` + Z3 alone.
     * **Track B (`Lean Extended 105` & `Track-B OOD 180`):**
       1. *Deterministic Rule-Based Tactic BFS:* Standard non-neural tactic heuristics (`INTRO` peeling → `TRY refl` / `decide` → `IND $k` across inductive binders → `RW` / `UNFOLD` sweep; strictly `0` axioms on all `89` pure `Init.*` theorems, `O_SMT` permitted only on `StateSpace.Inv` / `miniF2F.Algebra`), capped at both `B ∈ {16, 64, 256}` kernel steps and matched wall-clock time (`T ∈ {0.5s, 2.0s, 10.0s}`).
       2. *Uniform Mask-Legal Random Tactic Search* on Lean sessions.
   - **AST Cost-Tier Crossover Breakdown:** Break down Track-A solve rates by **solution AST cost (`cost <= 2` vs. `cost == 3` vs. `cost >= 4` / `c_let` / `c_app` / cross-width)** to plot the exact combinatorial crossover curve (classical OE may tie/beat neural on trivial `cost <= 2` circuits at matched wall-clock, while neural Arm B should decisively beat it past the exponential cliff at `cost >= 4` / `c_let` / `c_app`).
   - Pair every baseline against `9.71M` (`exp14b`) and `28.4M` (`exp15`) **Arm B (`BAN` Escalation)** at `B ∈ {16, 64, 256}` and matched wall-clock with 95% Wilson CIs, exact paired McNemar's tests, `steps-per-solve`, and wall-clock time.
   - Save to `checkpoints/exp16_classical_baselines.json` and document in `docs/experiments/16_classical_baselines.md`.

2. **Open-Weight & Frontier LLM Pareto Benchmark (`Experiment 17` — Backlog §5.1):**
   - Implement `python/tracett_lm/baselines/llm_harness.py` wrapping `tracett_core.Session(wit_policy="latest_1")` with [`docs/tracett_v11_spec.md`](../tracett_v11_spec.md) + 2–3 worked examples in the system prompt and live 3-zone snapshots each turn, supporting both **local quantized open models** (e.g., `0.5B–7B` Qwen2.5-Coder/Math or DeepSeek-Prover fitting in 8 GB VRAM) and **frontier API backends**.
   - Evaluate on **`Souper 52`**, **`Lean 105`** (strict `0`-axiom audit on all `89` pure `Init.*` proofs), and **`Track-A / Track-B OOD 180`** (greedy `k = 1` + matched `B ∈ {16, 64}` or `{16, 64, 256}` where budget permits).
   - **3-Zone vs. Flat-CoT Large-LLM Ablation:** On a `30–50` problem subset of multi-turn searches (`10–30` turns), compare 3-zone `BACK` truncation + Zone-2 `BAN` tombstones against flat chronological chat history to test whether mechanical `BACK` resets cut branch anchoring and input-token cost even for large LLMs.
   - Report solve rate (`95%` Wilson CIs, paired McNemar's vs. `9.71M`/`28.4M` Arm B), per-turn `E_TERM`/`E_TYPE` rate without `mask.rs`, live `EVAL`/`LEARN` usage, `ms/solve`, VRAM, and token/dollar cost per solve in `checkpoints/exp17_llm_upper_bound.json` & `docs/experiments/17_llm_upper_bound.md`.

**Exit Gate 7.1:** Complete non-neural lower-bound and external LLM upper-bound tables paired directly against our frozen Milestone 6 checkpoints, cleanly quantifying TraceTT's parameter/VRAM/latency efficiency frontier.

---

### Phase 7.2 — Architecture & Search Breakthrough: Looped-Depth `~10.7M` & Stationary Value-Guided `BAN`-MCTS (`Experiments 18 & 19`)
**Goal:** Decouple serial reasoning depth from unique parameter count (`~10.7M` weight-tied recurrent depth) to overcome `28.4M`'s fixed-data overfitting, and replace Arm C's raw log-prob ranking with a **learned Process Value Head `V(snapshot)` + stationary multi-restart Zone-2 `BAN` PUCT (`Arm D`)**.

1. **`~10.7M` Looped / Recurrent-Depth Transformer Ablation (`Experiment 18` — Backlog §7b, Critique §3):**
   - Add `looped_1p_4r_1c_384d` preset to [`python/tracett_lm/model/transformer.py`](../../python/tracett_lm/model/transformer.py):
     * `1` prelude `Plain` block + `4` weight-shared core `Plain` blocks looped `R` times + `1` coda `Plain` block at `d_model = 384, n_heads = 6, d_ff = 1024` (**`~10.7M` unique params**, `18` effective layers at `R = 4`, `26` at `R = 6`, `34` at `R = 8`).
     * Include per-iteration input injection (`h_t <- rmsnorm(h_t + W_inj(x_0))` or residual adapter `x_0 + h_t`) and optional loop-step embedding while preserving packed-document masking and exact incremental KV-cache parity (`max_diff < 1e-4` CPU unit test in `tests/lm/model/test_model_and_optim.py`).
     * **Activation Checkpointing & KV-Cache Pre-Flight Benchmark *(required before full sweeps)*:** Weight tying saves parameter/optimizer RAM, *not* training activations (`18` effective layers at `R = 4`) or naive per-loop KV-cache VRAM/latency (`26–34` layers at `R = 6..8`). Add **per-loop activation checkpointing** (`torch.utils.checkpoint`) in `transformer.py`/`sft.py` so `block_size = 2048` SFT and `G = 16` GRPO stay comfortably under `3.5 GB` VRAM on the RTX 2070 SUPER, and benchmark **per-iteration KV-cache vs. shared/last-loop KV-cache** (`ms/tok` and peak VRAM at `R ∈ {2, 4, 6, 8}`) *before* launching `B = 256` Arm B / Arm D sweeps.
   - **Matched SFT + Multi-`BAN` GRPO on `data/joint_ab_v2/`:**
     * Train `checkpoints/sft_joint_ab_v2_looped_10m.pt` (`4,608` steps, `block_size = 2048`, `seed = 42`), comparing fixed `R = 4` vs. randomized training loop depth `R ∈ {2, 3, 4}` (to enable inference-time depth extrapolation to `R = 6, 8`).
     * Train `checkpoints/grpo_joint_ab_v2_looped_10m.pt` (`60` steps, identical `--curriculum joint_ab_ood --wit-policy latest_1 --forced-fail-prob 0.20 --max-forced-bans 4`), verifying peak VRAM stays below `28.4M`'s `3.87 GB`.
   - **Head-to-Head Matrix & Adaptive Depth Scaling (`R = 2 → 4 → 6 → 8`):**
     * Pair against `9.71M` and `28.4M` `Plain` (`exp14`, `exp14b`, `exp15`) across all greedy benchmarks + `Deep k_fail = 4` + Arm B (`B ∈ {16, 64, 256}`), and test **adaptive test-time loop depth** (low `R = 2` on clean turns, high `R = 6, 8` on post-`BAN` / OOD turns) at **matched parameters, matched kernel steps, AND matched wall-clock latency**.
   - Save to `checkpoints/exp18_looped_depth.json` and document in `docs/experiments/18_looped_depth_ablation.md`.

2. **Shared-Backbone Process Value Head `V(snapshot)` + Stationary Multi-Restart `BAN`-PUCT (`Arm D`, `Experiment 19` — Backlog §7a, Critique §2):**
   - **Process Value Head (`python/tracett_lm/model/value_head.py`):** Attach a lightweight scalar head (`d_model → 1`, `< 0.01%` extra params) to `forward_hidden(...)`'s final token of any `<Z1><Z2><Z3>` snapshot predicting `P(QED | snapshot)` (and optionally normalized steps-remaining), trained via BCE on verifier-labeled trajectories harvested from GRPO rollouts + Arm A/B/C search logs (strictly excluding frozen eval sets via `tracett_lm.eval.benchmarks.firewall`).
   - **`Arm D` (`run_arm_d_ban_mcts` in `python/tracett_lm/search/ban_mcts.py` + deterministic state-replay CPU unit tests in `tests/lm/search/`):**
     * **Stationary Tree Semantics (Recommended Default — Zero Stale-Zone-2 Drift):** Standard PUCT assumes stationary node states; mutating Zone 2 mid-tree invalidates cached `P(a|s)` and `V(s)` on already-expanded sibling subtrees. Therefore keep each PUCT tree **strictly stationary under a fixed root Zone-2 `BAN` set** (enabling clean KV-cache reuse inside each tree); when a tree hits a verified root failure (or exhausts a local stagnation budget), promote the winning `BAN` tombstone to Zone 2 under `wit_policy="latest_1"` and launch the next value-guided tree on the updated root snapshot. *(If optionally ablating mid-tree sibling `BAN` propagation, explicitly invalidate & re-score affected open frontier nodes and include those forward passes in wall-clock/compute accounting.)*
     * Add deterministic state-replay unit tests in `tests/lm/search/` verifying every cached `P(a|s)` and `V(s)` used in PUCT matches the exact current `<Z1><Z2><Z3>` snapshot (zero stale-Zone-2 reads).
     * *(Optional v2 spare-slot check, only if value calibration plateaus on multi-lemma Lean proofs)*: test 1–2 spare vocab tokens (`252..255`) for subgoal-plan markers.
   - Evaluate `Arm D` head-to-head against Arm A (`Best-of-N`), Arm B (`BAN` Escalation), and Arm C (`BFS-Tree`) at matched `B ∈ {16, 64, 256}` (and wall-clock time) on `Track-A OOD 180`, `Lean 105` (strict `0` pure axioms), and `Souper 52` (paired McNemar's, `avg_steps_solved`, peak VRAM, wall-clock).
   - Save to `checkpoints/exp19_value_ban_mcts.json` and document in `docs/experiments/19_value_ban_mcts.md`.

**Exit Gate 7.2:** Clear verdict on `~10.7M` Looped vs. `9.71M`/`28.4M` `Plain` (fixed-depth and adaptive `R = 2..8` at matched steps *and* matched wall-clock, with `< 3.5 GB` VRAM via per-loop checkpointing), and **`Arm D` (Stationary Multi-Restart `BAN`-PUCT)** passes zero-stale-cache replay tests, definitively fixes Arm C's Lean `105` collapse (`38/105 → >= 60/105`), and matches or beats Arm B at equal `B = 256` with lower `avg_steps_solved`.

---

### Phase 7.3 — The Verified `v3_self` Self-Improving Data Flywheel & Persistent Lemma Bank (`Experiment 20`)
**Goal:** Break `28.4M`'s `0.65` tokens/param data wall (`18.6M → 60–100M` verified tokens), close the remaining zero-support training gaps, and turn ephemeral Zone-2 `LEARN` into a **compounding cross-episode verified lemma bank**—preserving TraceTT's **100% from-scratch, zero-frontier-distillation** claim on the primary `v3_self` flagship while isolating any optional frontier-teacher comparison (`v3_distill`) as a separate paired arm.

Combines **Backlog §3** (Expert Iteration, Longer RL, Zero-Support Gaps) + **Backlog §8.3 / Cross-Episode Persistent Lemma Library** + **Critique §4** (Strict `v3_self` vs. `v3_distill` Separation; Backlog §5.2 isolated).

1. **Close Remaining Domain-General Zero-Support & Recovery Gaps (Zero Benchmark Contamination — Informed by [`Experiment 15b`](../experiments/15b_failure_audit_and_mask_hardening.md)):**
   - **`cost == 0` Track-A Identities (`Lt (cost ^0) N1`) + `wrong_exprs` Audit:** Seed algebraic-cancellation synthesis specs covering **both `(c_var N0)` AND `(c_const (bv W N0))` / `(c_const ...)`** (`x + 0`, `x ^ x = 0`, `x - x = 0`, `x & 0 = 0`, `~~x`) to unlock the `souper_identity_algebra` (`0/12`) regime. Explicitly audit `wrong_exprs` in [`python/tracett_lm/train/curricula.py`](../../python/tracett_lm/train/curricula.py) (and Track-A mistake generators) so `(c_var N0)` and `(c_const ...)` are not trained exclusively as negative rolled-back candidates.
   - **Track-B `Not (Eq ...)` Discrimination:** Seed `Not (Eq ...)` peeling (`INTRO` to introduce the negated equality hypothesis before `IND $h`) covering `zero_ne_succ` / `ofNat_ne_negSucc`-class theorems across `Nat`, `Int`, `Bool`, and `List`.
   - **Track-B Post-`IND` Context-Index Diversity, `And`-Elimination, & `RW` IH Habits:** Add training diversity covering arbitrary post-`IND` hypothesis indices (eliminating off-by-one `$d-1` bias on `cons_inj_head`-class goals), eliminating `And` goals via `IND` without emitting invalid `fst`/`snd` habits afterward, and applying `RW` directly on inductive hypotheses for `add_zero`-class goals.
   - **Track-A Multi-Slot `BACK @0` Recovery & Explicit `dup_ban` Anti-Repetition:** Seed 2-step `STEP @0` / `STEP @1` mistake-recovery traces that roll back the **root slot `@0`** (`BACK @0`) rather than cycling on `BACK @1`, and add an **explicit `dup_ban` reward penalty / anti-repetition mechanism** in Stage-2 GRPO and decoding to break the #1 post-hardening failure mode (`dup_ban_repetition_loop`: `50%–76%` of unsolved episodes in `Exp 15b`).
   - **Pure `Int` Arithmetic `O_SMT` Goals on Track B:** Seed quantifier-free/linear `Int` arithmetic goals dispatched cleanly to `O_SMT` (expands beyond `28.4M` Arm B's first `2/8` `miniF2F.Algebra` solves).
   - **Deeper Propositional Case Splits (`4`-var `prop_logic`) & `ite` + Fold Compositions:** Expand generator arity/composition depth slightly to cover the `ood_prop_four_var_cases` (`0/30`) and `ood_relu_plus_fold` (`0/30`) structure classes without cloning any frozen OOD template.
2. **Persistent Cross-Episode Verified Lemma Bank (`python/tracett_lm/data/lemma_bank.py`):**
   - Persist kernel-verified **`0`-axiom** Lean 4 theorems (and optionally Z3-verified reusable `Code` macros on Track A) into a compact indexed library on disk.
   - Implement a fast lightweight retriever (AST/symbol-overlap + optional tiny embedding reranker) that injects the top-$k$ (`k = 2..4`) relevant previously proven lemmas into Zone 1 (`LEARN L0..L3`) for harder target theorems—keeping the frozen 252-token syntax and `< 2 GB` Lean worker pool intact—and test compounding theorem chains (`Nat.add_zero` + `Nat.add_succ` → `Nat.add_comm` → `Nat.mul_comm` → `Nat.right_distrib`; `List.reverse_append` → `List.reverse_reverse`).
3. **Pure From-Scratch Expert Iteration (`data/joint_ab_v3_self/`, `60–100M` Verified Tokens) + Longer Multi-`BAN` GRPO (`150–250` Steps):**
   - Run `Arm D` / `Arm B` on strictly disjoint curriculum/frontier generators (strictly excluding `eval_problems.jsonl`, `ood_eval_problems.jsonl`, `LEAN_EXTENDED_TRANSFER_BENCHMARK`, and `SOUPER_TRANSFER_BENCHMARK` via `tracett_lm.eval.benchmarks.firewall`).
   - Filter to clean minimal winning trajectories (preserving productive `BACK`/`BAN`/`EVAL`/`LEARN` recoveries), serialize in native 252-token 3-zone format, and build **`data/joint_ab_v3_self/`** (`~60–100M` tokens, `2–3+` unique tokens/param for `28.4M`—**strictly 100% from-scratch, zero frontier-LLM trajectories**).
   - Train primary flagship **`v3_self`** Stage-1 SFT (`block_size = 2048`) + **longer retention-balanced Stage-2 Multi-`BAN` GRPO (`150–250` steps, `wit_policy="latest_1"`, `--forced-fail-prob 0.20 --max-forced-bans 4`)** on `28.4M Plain` and/or `~10.7M Looped` (whichever won Phase 7.2), evaluating head-to-head across the entire greedy + `Deep k_fail = 4` + `Arm D`/`Arm B` `B = 256` matrix.
   - **Optional Isolated Distillation Arm (`v3_distill`, Backlog §5.2 — Never Blended into `v3_self`):** If evaluating kernel-verified (`QED`, `0` pure axioms) frontier-teacher trajectories from Phase 7.1's harness on strictly disjoint generators, train and log **`v3_distill`** as a completely separate comparison checkpoint paired against `v3_self` via exact McNemar's tests so from-scratch self-play lift and frontier-distillation lift remain cleanly attributable.
   - Save to `checkpoints/exp20_v3_flywheel_and_lemmas.json` and document in `docs/experiments/20_v3_flywheel_and_lemmas.md`.

**Exit Gate 7.3:** Pure from-scratch **`v3_self`** eliminates `28.4M`'s greedy Lean `105` dip (exceeding `9.71M`'s `52/105` greedily and `>= 65/105` under search with `0` pure axioms), lifts Track-A Frozen OOD `180` (`>= 55%` greedy / `>= 65%` `B = 256`), lifts Souper `52` (`>= 35%` greedy / `>= 45%` `B = 256` by unlocking `souper_identity_algebra`), closes `Nat.add_comm`-class theorems via the persistent lemma bank, and preserves `9/9` Spec + `>= 98.5%` ID + `>= 98.5%` Deep `k_fail = 4` (with any optional `v3_distill` arm reported separately).

---

### Phase 7.4 — Real-World `v1.0` Compiler Integration & Zero-Axiom Proof-Carrying Kernel (`Experiment 21` — Backlog §8)
**Goal:** Graduate TraceTT from a self-contained research testbed to a **real-world compiler superoptimizer and strictly zero-axiom (`0` trusted oracle axioms across both tracks) verification engine**.

1. **Direct LLVM IR / Souper `.opt` Frontend & Alive2 Validation (`python/tracett_lm/bridges/llvm_souper.py`):**
   - Parse real mined **Souper `.opt` / LLVM IR bitvector DAGs** directly into TraceTT Track-A `GOAL` specifications (arbitrary bitwidths, `c_let` sharing, and explicit cost bounds) and emit verified LLVM IR rewrites back.
   - Double-check synthesized rewrites with **Alive2** (or Z3 + LLVM `opt` equivalence check), scaling external compiler evaluation from `52` hand-encoded targets to **`500+` real LLVM/Souper peepholes**.
2. **True Zero-Axiom Proof-Carrying `O_SMT` Certificates:**
   - **Track B (`lean/TraceTT/OracleBridge.lean`):** Replace `mkOracleProofTerm`'s trusted `smtAxiom` with Lean 4's built-in proof-producing decision procedures (`omega` for linear `Nat`/`Int` arithmetic, `bv_decide` for bitvectors) so even `StateSpace.Inv` and `miniF2F.Algebra` proofs certify inside Lean's kernel with **strictly `0` axioms**.
   - **Track A (`crates/tracett-core/src/oracles/smt.rs`):** Integrate checkable proof certificates off the `encode_smt_query` seam—either exporting verified Track-A `Eqv` obligations to Lean `bv_decide` or checking Z3 Alethe/LRAT proofs inside Rust—so every `QED` across both Track A and Track B is end-to-end proof-carrying (`0` trusted external axioms).
3. **Live Lean 4 `.lean` File Round-Trip (`python/tracett_lm/bridges/lean_io.py` — `lean_to_tracett` / `tracett_to_lean`):**
   - Auto-translate standard Mathlib-free `.lean` theorem statements into TraceTT v11 `GOAL`s + retrieved Zone-1 lemmas (`Init`/`Std`/user files) and export winning TraceTT traces back into standalone, independently checkable `.lean` files.
   - Save benchmark & certification metrics to `checkpoints/exp21_v1_systems_and_zero_axiom.json` and document in `docs/experiments/21_v1_systems_and_zero_axiom.md`.

**Exit Gate 7.4:** `500+` real mined LLVM/Souper IR peepholes evaluated end-to-end with verified LLVM IR emission, standalone `.lean` round-trip verified by `lean` CLI, and **`0` trusted external axioms** across both Track-A and Track-B `O_SMT`-assisted proofs.

---

### Optional Phase 7.5 — Deep-Branching Combinatorial Puzzle Stress Test: Sudoku-Extreme & Maze-Hard vs. `7M` TRM (`Experiment 22` — Backlog §4, Critique §5)
**Goal:** *(Optional side-branch / standalone paper showcase — best run right after Phase 7.2 or Phase 7.3)* Directly compare TraceTT's **explicit 3-zone symbolic backtracking (`STEP`/`FAIL`/`BACK`/`BAN`) + Looped Depth + `Arm D`** against latent-recursive tiny models (**TRM `~7M`**, [arXiv:2510.04871](https://arxiv.org/abs/2510.04871): `87.4%` Sudoku-Extreme, `85.3%` Maze-Hard) on a public non-math leaderboard requiring **`10–50+` branching turns** (zero spec/vocab changes!).

0. **Mandatory NbE Fuel & `BAN`-Budget Pre-Check *(before generating shards)*:**
   - Profile the `LEARN L0` `decide` checker on representative 9×9 Sudoku and 30×30 Maze instances to confirm normalization is strictly linear (`O(81)` / `O(path_len)`) and **comfortably below `MAX_NBE_STEPS = 50,000`** (`crates/tracett-core/src/track_a/eval.rs`).
   - Verify every Maze-Hard `STEP` waypoint/segment proposal stays **`<= BAN_TOKEN_BUDGET = 64` tokens** so `cap_term` never prunes away the discriminating move in Zone-2 `BAN` tombstones.
1. **Zero-Spec-Change Encodings (`python/tracett_lm/data/puzzles.py`):**
   - **Sudoku-Extreme (9×9):** Pack board into a single 324-bit `(BV <144>)` (~86 tokens) with a `LEARN L0` validity checker and `GOAL ?0 : (sig Board (Eq Bool (L0 ^0) true))` verified deterministically by `decide` (strictly forbidding `O_SMT` cheating). Generate incremental constraint-propagation + branching-guess traces with real `FAIL → BACK → BAN` dead-end pruning (standard digit/row/col/band augmentations on train split only).
   - **Maze-Hard (30×30):** Pack wall grid into a 900-bit `(BV <384>)` (~230 tokens) with incremental waypoint/segment `STEP` traces (each `<= BAN_TOKEN_BUDGET = 64` tokens so dead-end corridors record intact `BAN` tombstones) verified by `decide` against the optimal path-length bound.
   - *(ARC-AGI-1/2 remains intentionally excluded for v1.0 due to lack of Track-B `cost`/MDL bounds and 30×30 grid token budgets.)*
2. **Training & Head-to-Head Evaluation (`3M` / `~10M` Plain & Looped + Flat CoT control):**
   - Train dedicated (and optionally joint) SFT + Sign-Aware GRPO checkpoints (`wit_policy="latest_1"`, no `O_SMT`) and benchmark `pass@1`, `pass@k`, `Arm B` / `Arm D`, dead-end `BACK` recovery, peak tokens, and latency directly against TRM (`7M`) and matched Flat CoT on the frozen Sudoku-Extreme and Maze-Hard test splits.
   - Save to `checkpoints/exp22_puzzles_vs_trm.json` and document in `docs/experiments/22_puzzles_vs_trm.md`.

---

## 4. Top Watchouts & Known Pitfalls (Updated Through Experiment 15 + Pre-M7 Review)

1. **Strict Zero-Contamination Firewall:** Every synthetic generator, Expert Iteration harvester, frontier teacher, and lemma-bank builder MUST strictly exclude `data/sft_v1/eval_problems.jsonl`, `data/sft_v2/ood_eval_problems.jsonl`, `data/track_b_v1/eval_problems.jsonl`, `data/track_b_v1/ood_eval_problems.jsonl`, all 9 Spec Worked Examples, all 105 `LEAN_EXTENDED_TRANSFER_BENCHMARK` theorems, and all 52 `SOUPER_TRANSFER_BENCHMARK` targets.
2. **Token-Budget Parity & `max_cmd_tokens = 140`:** Always keep `max_cmd_tokens >= 140` on Track B so mid-branch `LEARN L0/L1` commands are never truncated at `96` tokens, and use fine-grained Arm A waves `(1, 4, 8, 16, 24, 32, 48, 64)` with `stop_at_budget=True` so problems stop right at `B = 256` without wasting 40+ rollouts past budget.
3. **Pure vs. Hybrid Zero-Axiom Audit:** On Lean `105`, always enforce `tracked_axiom_count == 0` on all `89` `PURE_LEAN_TRANSFER_FAMILIES` (`Init.Core.Prop`, `Init.Data.Nat`, `Init.Data.List`, `Init.Data.Bool`, `Init.Data.Int`) while permitting `O_SMT` (until replaced by `omega`/`bv_decide` in Phase 7.4) on `StateSpace.Inv` (`8`) and `miniF2F.Algebra` (`8`). Also verify `LEARN` solves by inspecting winning command traces so rolled-back `LEARN` attempts are never miscounted as active lemma solves.
4. **Data-to-Parameter Discipline, Post-`BAN` Repetition, & From-Scratch Hygiene (`v3_self` vs. `v3_distill`):** Even after `Experiment 15b`'s `mask.rs` hardening closed most of `28.4M`'s greedy Lean `105` dip (`34 → 47/105`, `p = 0.00235`), `dup_ban` repetition loops still account for `50%–76%` of unsolved episodes and `28.4M` needs `~50–60M+` unique verified tokens (`>= 2.0` tok/param) or weight-tied looping (`~10.7M` unique params) to surpass `9.71M` cleanly across all greedy OOD/external suites. Never mix frontier-LLM trajectories into `data/joint_ab_v3_self/`; isolate any optional frontier distillation in a separate `v3_distill` comparison arm.
5. **Stationary PUCT & Wall-Clock Parity (`Arm D`, Classical OE, Looped Depth):** Never mutate Zone 2 inside an active PUCT tree without full sibling invalidation/re-scoring (default to Stationary Multi-Restart `BAN`-PUCT with deterministic state-replay tests). Always report **matched wall-clock latency** alongside matched `B` kernel steps for classical OE enumeration (`Exp 16`) and high-loop `R = 6, 8` inference (`Exp 18`).
6. **Sequential RTX 2070 SUPER (8 GB VRAM) Discipline:** Never run concurrent CUDA jobs; keep unit tests CPU-only (`CUDA_VISIBLE_DEVICES=""`); pass `TRITON_CACHE_DIR=/tmp/triton_cache TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_cache` for `--compile`; use `--batch-size 4 --grad-accum 4` for `28M` SFT (`2.52 GB` VRAM), per-loop activation checkpointing for `looped_1p_4r_1c_384d` (`< 3.5 GB`), and `torch.cuda.empty_cache()` between search arms; run Lean commands (`lake build` / `backend="lean"`) with `BypassSandbox: true`.
7. **Incremental JSON Checkpointing & Figures:** Save every multi-arm evaluation incrementally after each benchmark/arm, and extend [`experiments/make_figures.py`](../../experiments/make_figures.py) + [`docs/REPORT.md`](../REPORT.md) cleanly as `exp16..exp22` land. Always run the full Rust (`cargo test --offline -p tracett-core`) + CPU Python (`CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -v`) suites before committing (`-c user.name="TraceTT Developer" -c user.email="dev@tracett.local"`).

---

## 5. Suggested Kickoff Prompts for a Fresh Agent

### Phase 7.1 — Classical & Open/Frontier LLM External Anchors
> *"Read `docs/handoffs/MILESTONE7_HANDOFF.md` (Phase 7.1), `docs/REVIEW_CRITIQUES7.md` (§1), and `docs/REPORT.md`. Do not iterate on `docs/tracett_v11_spec.md`. Start with Phase 7.1 Step 1 (`Experiment 16`): implement `python/tracett_lm/baselines/classical.py` (cost-ordered bottom-up Track-A AST enumerator at BOTH exact `B ∈ {16, 64, 256}` kernel steps and unconstrained in-memory OE matched wall-clock `T ∈ {0.5s, 2.0s, 10.0s}`, rule-based Track-B tactic BFS, and uniform `syntax/mask.rs` random search, emitting `tracett_lm.search.types.SearchReport`) with fast CPU unit tests, run it across `Track-A OOD 180`, `Souper 52`, `Track-B OOD 180`, and `Lean 105` (strict `0` pure axioms), break down Track-A solve rates by AST cost tier (`cost <= 2`, `cost == 3`, `cost >= 4` / `c_let` / `c_app`), pair against `9.71M` (`exp14b`) and `28.4M` (`exp15`) Arm B with Wilson CIs and exact McNemar's tests, save `checkpoints/exp16_classical_baselines.json`, document in `docs/experiments/16_classical_baselines.md`, run full tests, and commit."*

### Phase 7.2 — `~10.7M` Looped-Depth Transformer & Stationary Value-Guided `BAN`-MCTS (`Arm D`)
> *"Read `docs/handoffs/MILESTONE7_HANDOFF.md` (Phase 7.2), `docs/REVIEW_CRITIQUES7.md` (§2–§3), and `docs/experiments/15_scaling_sweep.md`. Implement the `~10.7M` `looped_1p_4r_1c_384d` recurrent-depth preset with per-loop activation checkpointing in `python/tracett_lm/model/transformer.py` (with exact CPU forward/backward/KV-cache parity unit tests in `tests/lm/model/test_model_and_optim.py`), benchmark per-iteration vs. shared/last-loop KV-cache latency/VRAM at `R ∈ {2, 4, 6, 8}` on the RTX 2070 SUPER before sweeps, train matched `4,608`-step SFT (`tracett_lm.train.sft`) + `60`-step multi-`BAN` GRPO (`tracett_lm.train.grpo`) on `data/joint_ab_v2/`, and evaluate `R ∈ {2, 4, 6, 8}` adaptive test-time depth head-to-head against `9.71M` and `28.4M` `Plain` (`exp14`/`exp14b`/`exp15`) at matched kernel steps and matched wall-clock. Then build the Process Value Head `V(snapshot)` in `python/tracett_lm/model/value_head.py` and `Arm D` (Stationary Multi-Restart `BAN`-PUCT with zero-stale-cache state-replay tests) in `python/tracett_lm/search/ban_mcts.py` and benchmark Arms A/B/C/D at `B ∈ {16, 64, 256}`."*

### Phase 7.3 — `v3_self` Verified Data Flywheel & Persistent Lemma Bank
> *"Read `docs/handoffs/MILESTONE7_HANDOFF.md` (Phase 7.3), `docs/experiments/15b_failure_audit_and_mask_hardening.md`, and `docs/REVIEW_CRITIQUES7.md` (§4). Close the zero-support & recovery gaps (`cost == 0` Track-A `(c_var N0)` + `(c_const ...)` identities + `curricula.py` `wrong_exprs` audit, Track-B `Not (Eq ...)` peeling + post-`IND` context-index/`And`/`RW` IH diversity, multi-slot `BACK @0` root recovery + explicit `dup_ban` penalty, pure `Int` `O_SMT` goals, `4`-var `prop_logic`, `ite`+fold), build the persistent `0`-axiom cross-episode `python/tracett_lm/data/lemma_bank.py` retriever into Zone 1 (`L0..L3`), harvest strictly from-scratch verified `Arm D`/`Arm B` trajectories via `python/tracett_lm/data/harvest.py` on strictly disjoint generators (enforced by `tracett_lm.eval.benchmarks.firewall`) to build `data/joint_ab_v3_self/` (`60–100M` tokens, zero frontier-LLM trajectories), and train `v3_self` SFT + `150–250`-step multi-`BAN` Stage-2 GRPO (keeping any optional `v3_distill` frontier-teacher experiment as a completely separate paired arm)."*

### Phase 7.4 — Real-World LLVM/Souper Bridge & Zero-Axiom Proof-Carrying Kernel
> *"Read `docs/handoffs/MILESTONE7_HANDOFF.md` (Phase 7.4). Build the direct Souper `.opt` / LLVM IR ↔ TraceTT bridge (`python/tracett_lm/bridges/llvm_souper.py`, `500+` real peepholes with Alive2 validation) and `python/tracett_lm/bridges/lean_io.py`, and upgrade Track-B `O_SMT` in `lean/TraceTT/OracleBridge.lean` (`mkOracleProofTerm`) to Lean 4's proof-producing `omega`/`bv_decide` (plus Track-A proof-carrying export/LRAT verification off `crates/tracett-core/src/oracles/smt.rs`'s `encode_smt_query` seam) so every `QED` across both tracks carries strictly `0` trusted external axioms."*

### Optional Phase 7.5 — Sudoku-Extreme & Maze-Hard vs. `7M` TRM
> *"Read `docs/handoffs/MILESTONE7_HANDOFF.md` (Optional Phase 7.5) and `docs/REVIEW_CRITIQUES7.md` (§5). First profile `L0` Sudoku (`(BV <144>)`) and Maze (`(BV <384>)`) `decide` checkers to verify strictly linear NbE step counts well below `MAX_NBE_STEPS = 50,000` and Maze `STEP` lengths `<= BAN_TOKEN_BUDGET = 64` tokens. Then implement `python/tracett_lm/data/puzzles.py` (plugging into `tracett_lm.data.segmenter`, strictly zero `O_SMT`), train matched `~3M–10M` 3-zone vs. Flat CoT models (and Looped + `Arm D`), and benchmark head-to-head against `7M` TRM on the frozen test splits."*
