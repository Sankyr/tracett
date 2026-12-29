# TraceTT — Milestone 7 Pre-Execution Review Critiques (`MILESTONE7_HANDOFF.md`)

> **Context:** External review of `main` post-Milestone 6 + refactor (`142` green tests, `docs/REPORT.md`, `docs/handoffs/MILESTONE7_HANDOFF.md`). These 5 items address subtle methodological, algorithmic, and engineering traps in Phases `7.1–7.5` before implementation begins.

---

## 1. Phase 7.1 (`Exp 16` Classical Baselines): Add Matched *Wall-Clock* Alongside Matched `B = 256` Kernel Steps

- **Critique:** Benchmarking a classical Souper/OE bottom-up enumerator against `9.71M`/`28.4M` neural **Arm B** strictly at `B ∈ {16, 64, 256}` kernel steps accurately measures *sample efficiency per oracle call*, but invites an immediate reviewer objection: classical enumerative synthesizers evaluate tens of thousands of candidate ASTs per second in RAM (calling Z3 only on test-vector survivors), whereas neural GPU rollouts cost tens to hundreds of milliseconds per attempt.
- **Concrete Adjustment (`python/tracett_lm/baselines/classical.py`):**
  1. Keep the exact **`B ∈ {16, 64, 256}` kernel-step** comparison (using `SearchReport`) for apples-to-apples verifier efficiency.
  2. Add a **matched wall-clock time** arm (e.g., `T ∈ {0.5s, 2.0s, 10.0s}` per problem on CPU vs. neural Arm B's actual wall-clock latency on GPU) where the bottom-up enumerator runs unconstrained in-memory OE pruning and invokes Z3 only when a candidate passes local I/O vectors.
  3. Break down solve rates by **solution AST cost (`cost <= 2` vs. `cost == 3` vs. `cost >= 4` / `c_let` / `c_app`)** to plot the exact combinatorial crossover curve.
- **Pass / Interpretation Criteria:** Classical enumeration may tie or beat neural Arm B on trivial `cost <= 2` circuits at equal wall-clock, while neural Arm B should decisively beat it on deeper `cost >= 4` / `c_let` / `c_app` / cross-width targets where bottom-up enumeration hits the exponential cliff.

---

## 2. Phase 7.2 (`Exp 19` `Arm D` `BAN`-MCTS): Resolve Non-Stationary Tree States Under Cross-Branch `BAN` Propagation

- **Critique:** `MILESTONE7_HANDOFF.md` proposes combining PUCT/MCTS backups (`V(snapshot)`, `P(a|s)`) with cross-branch Zone-2 `BAN` tombstone propagation across sibling branches. Standard PUCT assumes node states are **stationary**: if Branch 1 fails and mutates Zone 2 with a new `BAN` tombstone, sibling Branch 2's prompt snapshot changes, making cached `P(a|s)` and `V(s)` values on already-expanded sibling subtrees **stale** and biasing PUCT backups.
- **Concrete Adjustment (`python/tracett_lm/search/ban_mcts.py`):** Choose one explicit, clean semantics upfront and unit-test it in `tests/lm/search/`:
  - **Option A (Recommended — Stationary Multi-Restart `BAN`-PUCT):** Keep each MCTS tree strictly stationary under a fixed root Zone-2 `BAN` set; when a tree hits a verified root failure (or local stagnation budget), promote the winning `BAN` tombstone to Zone 2 and launch the next value-guided tree under the updated Zone 2 (`wit_policy="latest_1"`). Zero stale-cache drift, clean KV reuse inside each tree.
  - **Option B (Explicit Sibling Re-Evaluation):** If propagating `BAN` tombstones mid-tree to live siblings, explicitly **invalidate and re-score** `P(a|s)` and `V(s)` on affected open frontier nodes whenever Zone 2 mutates, and include those re-scoring forward passes in reported wall-clock / compute accounting.
- **Pass / Interpretation Criteria:** Exact deterministic state-replay tests verify that every cached `P(a|s)` and `V(s)` used in PUCT corresponds to the *exact* current `<Z1><Z2><Z3>` snapshot (zero stale-Zone-2 reads), while fixing Arm C's Lean `105` drop (`38/105 → >= 60/105`) and matching/beating Arm B at `B = 256`.

---

## 3. Phase 7.2 (`Exp 18` `~10.7M` Looped Transformer): Plan for Activation & KV-Cache VRAM at `R = 4..8`

- **Critique:** `looped_1p_4r_1c_384d` (`1 + 4×R + 1` blocks at `d_model = 384`) saves *parameter and optimizer* memory vs. `28.4M` (`16` layers), **not** training activation memory (`18` effective layers at `R = 4`, slightly more than `28.4M`'s `16`) and **not** per-loop KV-cache VRAM/latency (`26` layers at `R = 6`, `34` layers at `R = 8`). On an 8 GB RTX 2070 SUPER, naive per-loop KV caching and uncheckpointed BPTT through `R = 4` loops can silently negate the memory/speed advantage over `28.4M`.
- **Concrete Adjustment (`python/tracett_lm/model/transformer.py` & `train/sft.py`):**
  1. Support **per-loop activation checkpointing** (`torch.utils.checkpoint`) in `looped_1p_4r_1c_384d` so `block_size = 2048` SFT and `G = 16` GRPO stay comfortably under `3.5 GB` VRAM.
  2. Benchmark **per-iteration KV-cache vs. shared/last-loop KV-cache** on CPU parity tests and RTX 2070 SUPER (`ms/tok` and peak VRAM at `R ∈ {2, 4, 6, 8}`) *before* running full `B = 256` Arm B / Arm D sweeps.
  3. Always compare `R = 6, 8` adaptive depth against `9.71M` and `28.4M` at **matched wall-clock latency** as well as matched kernel steps.

---

## 4. Phase 7.3 (`Exp 20` `v3` Flywheel): Isolate Pure From-Scratch Self-Play from Frontier Distillation

- **Critique:** Currently, one of TraceTT's strongest scientific claims is that a `9.71M–28.4M` transformer trained **100% from scratch with zero frontier-LLM distillation** achieves `50.6%` on Track-A OOD `180` and `55.2%` (`58/105`) on Real Lean 4 `105`. Mixing even a small fraction (`5%`) of frontier-LLM teacher trajectories (Backlog §5.2) into `data/joint_ab_v3/` will cause reviewers to discount `v3` gains as frontier distillation rather than pure self-improving RLVR.
- **Concrete Adjustment (`python/tracett_lm/data/harvest.py` & `Exp 20`):**
  1. Keep **`data/joint_ab_v3_self/`** strictly **100% from-scratch** (procedural generators + self-harvested `Arm B`/`Arm D` trajectories + persistent `0`-axiom lemma bank, zero frontier teacher) as the primary Milestone 7 flagship.
  2. If testing Backlog §5.2 (frontier-verified teacher trajectories on strictly disjoint generators), train and log it as a **completely separate comparison arm (`v3_distill`)** paired against `v3_self` via exact McNemar's tests—never blend frontier traces into the main from-scratch checkpoint.

---

## 5. Scope Sequencing (`7A` vs. `7B`) & Phase 7.5 NbE Fuel Check

- **Critique (Scope):** Milestone 7 bundles two full independent arcs:
  - **Arc 7A (Research / Paper Completion):** `7.1` (Classical + LLM Pareto anchors) → `7.2` (Looped `10.7M` + `Arm D` Value-`BAN` MCTS) → `7.3` (`v3_self` `60–100M`-token flywheel + persistent lemma bank).
  - **Arc 7B (Real-World Systems / Demo):** `7.4` (real LLVM/Souper `.opt` + Alive2 + zero-axiom `omega`/`bv_decide`/LRAT) and Optional `7.5` (Sudoku-Extreme & Maze-Hard vs. `7M` TRM).
  Pick the primary target explicitly (`7.1 → 7.2 → 7.3` for maximum scientific/paper impact, or `7.1 → 7.4` for real-world compiler/Lean deployment) rather than letting scope sprawl across all 5 phases simultaneously.
- **Technical Pre-Check for Optional Phase 7.5 (`python/tracett_lm/data/puzzles.py`):**
  - Packing 9×9 Sudoku into `(BV <144>)` (`324` bits, ~86 tokens) and 30×30 Maze into `(BV <384>)` (`900` bits, ~230 tokens) requires verifying early that the `LEARN L0` `decide` checker stays **strictly linear (`O(81)` / `O(path_len)`) and well below the `50,000`-step NbE fuel cap (`MAX_NBE_STEPS`)** before generating training shards.
  - Also verify that `STEP` proposals in Maze-Hard stay `<= BAN_TOKEN_BUDGET = 64` tokens so `cap_term` never prunes away the discriminating move in Zone-2 `BAN` tombstones.

---

## Quick Integration Checklist

| Phase | Action Item | Primary File(s) |
| :---: | :--- | :--- |
| **7.1** | Add matched wall-clock (`0.5s / 2s / 10s`) + cost-tier breakdown to classical baselines | `python/tracett_lm/baselines/classical.py` |
| **7.2** | Enforce stationary Zone-2 trees (or explicit sibling invalidation) in `Arm D` `BAN`-MCTS | `python/tracett_lm/search/ban_mcts.py` |
| **7.2** | Add per-loop activation checkpointing + shared vs. per-loop KV benchmark on `~10.7M` Looped | `python/tracett_lm/model/transformer.py` |
| **7.3** | Keep `v3_self` (100% from-scratch) strictly separate from any optional `v3_distill` arm | `python/tracett_lm/data/harvest.py` |
| **7.5** | Profile `L0` Sudoku/Maze `decide` NbE step count (`<< 50,000`) & `STEP` length (`<= 64` tok) first | `python/tracett_lm/data/puzzles.py` |