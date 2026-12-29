# TraceTT — Milestone 6 Implementation Handoff (Joint RLVR, Test-Time Search, Lemma Invention, & Real-World Scaling)

> **Purpose:** Self-contained engineering & research blueprint so an agent (or developer) can pick up **Milestone 6** cleanly after Milestones 0–5 + Experiments 01–11 without re-deriving architectural decisions, empirical lessons, benchmark schemas, or kernel invariants.
>
> **Authoritative Frozen Spec:** [`docs/tracett_v11_spec.md`](tracett_v11_spec.md) — **do NOT iterate to v12**. Keep the 252-token vocabulary, LL(2) grammar, and 3-zone transactional semantics frozen across all Milestone 6 work.

---

## 1. Current Repository State & Settled Empirical Decisions (Do Not Re-Litigate)

- **Workspace:** `/home/samek/projects/TraceTT` (`main` at `9ea1db2`, Phase 6.1 complete, all **127 tests green**: `29` Rust + `98` CPU Python; Track-A differential fuzzing gate `100K` ground + `20K` quantified passed with `0` discrepancies).
- **External Review Audit:** [`docs/REVIEW_CRITIQUES.md`](REVIEW_CRITIQUES.md) — all 4 reviewer critiques are integrated into Phases 6.2b, 6.3, and 6.4 below.
- **Hardware & Environment:** Single local **NVIDIA RTX 2070 SUPER (8 GB VRAM)** on WSL2 Ubuntu 26.04, `.venv` (PyTorch CUDA + Triton + PyO3/`maturin` + `pytest`), Rust toolchain (`~/.cargo/bin`), Z3 FFI (`libz3.so`), and pure Lean 4 core (`leanprover/lean4:v4.37.1`, zero Mathlib, `lean/.lake/build/bin/tracett-lean`).

### Key Empirical Laws Established by Experiments 01–11

1. **Default Backbone (`Experiment 08`):** Use **`Plain` (`12l_256d`, `--no-mudd --no-xsa`, `9,706,496` params: RoPE + QK-Norm + SwiGLU + tied 256-token embeddings)** at `block_size = 2048`.
   - Beats `MUDD + XSA` on `val_loss` (`0.0184` vs. `0.0194`), Rung-1 OOD (`78.6%` vs. `72.1%`, `p = 0.0225`), training speed (`1.62×`), training VRAM (**`2.38 GB`** at `block_size = 2048`), and KV-cached rollout speed (`1.6×–2.2×`).
   - **Never enable `MUDD` without `XSA` (`--no-xsa`)** — it overfits ID and collapses OOD (`40.7%` Rung-1, `3.9%` Frozen OOD).
2. **3-Zone Truncation & Recency-Bounded `WIT` (`Experiments 06, 07, 09`):**
   - Matched 3-Zone beats matched Flat CoT cleanly past training depth (`+8%–12%` at `k_fail = 4`, `3.25×` faster, `2.57×` less VRAM).
   - **Use `wit_policy="latest_1"` as the default for deep search & RL:** In Experiment 09, `latest_1` matched `all` identically on `reach_invariants` at `k_fail = 0, 1, 4` (`b=0, c=0, p=1.00`) while cutting peak prompt length `-13.1%` (`479.7 → 416.8` tokens) and avoiding the eval-time format-shift collapse of `wit_policy="none"` (`29%–62%`).
3. **Joint Single-Model Positive Transfer (`Experiment 11`, `checkpoints/sft_joint_ab_plain_12l_256d.pt`):**
   - One **9.71M `Plain`** checkpoint trained on `data/joint_ab_v1/` (`track_b_weight_scale = 2.5`, 98.6% packing efficiency, 39m08s, `2.38 GB` VRAM) matched both specialists' validation losses (`Track-A 0.0187 vs. 0.0184`, `Track-B 0.0078 vs. 0.0078`), solved **all 9/9 Spec Worked Examples (`6.1`–`6.9`) greedily**, and achieved **bidirectional statistically significant OOD transfer**:
     * **Track A → Track B (`Lean Init 30`, zero RL):** `14/30 (46.7%)` → **`25/30 (83.3%)`** (`b=12, c=1, p = 0.00342`), with **`0` tracked `O_SMT` axioms across all `21/26` solved pure-kernel proofs** (beating even the Stage-2 Track-B GRPO specialist `21/30`!).
     * **Track B → Track A (`Frozen OOD 180`):** `22/180 (12.2%)` → **`32/180 (17.8%)`** (`b=11, c=1, p = 0.00635`; `ood_bithack_mask_compose`: `19/30 → 29/30`).
     * **ID Benchmarks:** Track-A ID `500` **`97.6%`** (`0.00%` `E_TERM`), Track-B ID `500` **`95.6%`** (`prop_logic` `103/125`, all 3 induction/invariant families `125/125`).
   - **Remaining gaps left open for Milestone 6:**
     1. Two localized single-template dips under joint SFT (`r1_bor_bor_mul_pow2` `18/20 → 5/20` on Track A; `ood_list_len_concat_assoc` `30/30 → 18/30` on Track B).
     2. Deep forced-failure regression under RL (`reach_k4`: `89% → 78%` in Exp 10 because online GRPO episodes didn't include pre-seeded multi-failure diagnostic prefixes).
     3. Zero-prior unseen tokens/structures (`L1` for `ood_double_unfold_nat`, `And`-only `IND` for `And.comm`/`And.assoc`, and true mid-branch `LEARN` lemma invention).
     4. Test-time compute scaling (`pass@k` and verifier-guided tree search) and broader real-world benchmarks (`100+` Lean `Init`/`miniF2F` theorems + real LLVM/Souper BV peephole targets) have not yet been measured.

### Key Artifacts Already on Disk (Reuse — Do Not Regenerate Unless Needed)

| Artifact | Purpose |
| :--- | :--- |
| `checkpoints/grpo_joint_ab_plain_12l_256d.pt` | **Flagship 9.71M Joint A+B GRPO checkpoint (Phase 6.1 / Exp 12)** — 9/9 Spec (`0%` `E_TERM`), 97.4% Track-A ID, 80.7% Track-A Rung-1 record, 17.8% Track-A OOD, 97.5% Track-A `k_fail=4`, 95.4% Track-B ID, 80.0% Lean Init 30 (`0` axioms on pure proofs) |
| `checkpoints/sft_joint_ab_plain_12l_256d.pt` | Stage-1 Joint A+B SFT baseline (Exp 11, 9/9 Spec, 83.3% Lean Init 30) |
| `checkpoints/sft_v2_plain_12l_256d.pt` | Matched Track-A `Plain` specialist SFT baseline (Exp 08) |
| `checkpoints/sft_track_b_plain_12l_256d.pt` | Matched Track-B `Plain` specialist SFT baseline (`1,600` steps, Exp 09) |
| `checkpoints/sft_track_b_plain_stepmatched.pt` | **Step-matched Track-B `Plain` SFT control (`3,920` steps, Exp 13b)** — `21/30` Lean `Init` 30 (`0` axioms), `95.8%` Track-B ID, `50.0%` Track-B OOD; reuse as baseline on Phase 6.3 `100+` Lean benchmark |
| `checkpoints/grpo_v3_ood_curriculum.pt` | Track-A Stage-2 GRPO reference (`MUDD+XSA`, Exp 04/07) |
| `checkpoints/grpo_track_b_plain_12l_256d.pt` | Track-B Stage-2 GRPO `Plain` specialist (Exp 10) |
| `checkpoints/exp05..exp11*.json` | Cached per-problem boolean outcomes, Wilson CIs, & paired McNemar stats for direct apples-to-apples reuse |
| `data/sft_v1/eval_problems.jsonl` (500) & `data/sft_v2/ood_eval_problems.jsonl` (180) | Frozen Track-A ID & OOD eval benchmarks (**always exclude from training/RL**) |
| `data/track_b_v1/eval_problems.jsonl` (500) & `data/track_b_v1/ood_eval_problems.jsonl` (180) | Frozen Track-B ID & OOD eval benchmarks (**always exclude from training/RL**) |
| `data/joint_ab_v1/{train,val}.pt` | Pre-built balanced Joint A+B SFT shards (`48,348` train / `2,463` val segs, `15.81M` tokens) |

---

## 2. Core Infrastructure Map

| File | Role |
| :--- | :--- |
| [`crates/tracett-core/src/machine.rs`](../crates/tracett-core/src/machine.rs) | 3-zone transactional search machine, `BACK`/`BAN`/`WIT`, `WitPolicy` (`All \| Latest(k) \| None`) |
| [`crates/tracett-core/src/backend.rs`](../crates/tracett-core/src/backend.rs) | `KernelBackend` trait + warm 4-worker `LeanWorkerPool` (`13,080` tactic steps/sec in `1.24 GB` RSS) |
| [`crates/tracett-core/src/mask.rs`](../crates/tracett-core/src/mask.rs) | 256-token LL(2) + scope/arity logit mask (Track A + Track B) |
| [`lean/TraceTT/Prelude.lean`](../lean/TraceTT/Prelude.lean) & [`Server.lean`](../lean/TraceTT/Server.lean) | Closed v11 Lean 4 stdlib & persistent multi-session `MetaM` RPC server (strict app typecheck, `withCurrHeartbeats`, O(1) rollback) |
| [`python/tracett_lm/grpo.py`](../python/tracett_lm/grpo.py) | Sign-Aware GRPO, `collect_batched_rollouts` (Track A + parallel Lean pool), domain-aware oracle gating, `GradualOODCurriculum` & `TrackBGradualOODCurriculum` |
| [`python/tracett_lm/joint_ab.py`](../python/tracett_lm/joint_ab.py) | Joint A+B shard merger & unified 9-Spec + Track-A + Track-B evaluator (`exp11`) |
| [`python/tracett_lm/lean_bench_transfer.py`](../python/tracett_lm/lean_bench_transfer.py) | 30 curated real Lean 4 `Init.Core`/`Init.Data`/`StateSpace.Inv` theorems (100% mask-verified, 0 tracked axioms on pure proofs) |
| [`python/tracett_lm/fullset_eval.py`](../python/tracett_lm/fullset_eval.py) & [`ablations.py`](../python/tracett_lm/ablations.py) | 95% Wilson CIs, exact two-sided paired McNemar's tests (`mcnemar_exact`), batched eval, forced-recovery builders |
| [`python/tracett_lm/workbench.py`](../python/tracett_lm/workbench.py) & [`workbench_ui.py`](../python/tracett_lm/workbench_ui.py) | Live interactive local Workbench supporting both Rust Track-A and Lean 4 Track-B + auto-discovered checkpoints |

---

## 3. Phased Milestone 6 Plan & Exit Gates

### Phase 6.1 — Joint Track-A + Track-B Stage-2 Sign-Aware GRPO (`Experiment 12`) *(Complete — `9ea1db2`)*
**Goal:** Produce one undisputed **9.71M flagship checkpoint (`checkpoints/grpo_joint_ab_plain_12l_256d.pt`)** that heals Experiment 11's two localized template dips, preserves `k_fail = 4` forced-failure robustness, and lifts both Track-A OOD and Track-B Lean 4 transfer simultaneously.

1. **Add Joint Alternating/Mixed GRPO Mode to `python/tracett_lm/grpo.py` (`--curriculum joint_ab_ood`):**
   - On each step, either alternate Track-A steps (`backend="track_a"`, `wit_policy="latest_1"`, `GradualOODCurriculum`) and Track-B steps (`backend="lean"`, `wit_policy="latest_1"`, `TrackBGradualOODCurriculum`) **1:1**, or run a 2-subbatch gradient accumulation step (1 Track-A problem × `G=16` + 1–2 Track-B problems × `G=16`) so every optimizer update gets balanced gradients from BOTH backends with zero cross-backend batching complexity!
   - **Pre-Seeded Forced-Failure Injection (`--forced-fail-prob 0.15`):** With probability `0.15` on eligible problems, attach `1–3` kernel-verified `forced_prefix_cmds` (e.g., wrong BV `STEP -> TRY -> FAIL -> BACK` on Track A, or buggy `CALL _ := O_SMT <bad_prop>` / wrong `IND` + `BACK` on Track B) before rolling out. Directly prevents the Experiment 10 `reach_k4` distribution-shift dip (`89% → 78%`).
   - **Strict Exclusions:** Exclude BOTH Track-A frozen eval/OOD (`eval_problems.jsonl`, `ood_eval_problems.jsonl`), Track-B frozen eval/OOD, all 9 Spec Worked Examples, AND all 30 `LEAN_INIT_TRANSFER_BENCHMARK` theorems.
   - **Domain-Aware Oracle Gating:** Already implemented per-backend in `compute_episode_reward`: keep zero `O_SMT` penalty on Track A and Track-B `reach_invariants`/`StateSpace.Inv`, and enforce strict penalty (`<= 0.15`) on any `tracked_axiom_count > 0` in pure Track-B inductive/propositional families.
   - **CPU Unit Tests (`tests/lm/test_joint_grpo.py`):** Verify alternating/dual-backend GRPO step, exact on-policy log-prob parity (`max_diff < 1e-4`) on pre-seeded `forced_prefix_cmds` episodes for both Track A and Lean 4, zero overlap with all frozen benchmarks, and a 2-step CPU smoke run with `tiny_test`.
2. **GPU Training Run (~35–45 min on RTX 2070 SUPER, ~2.1–2.5 GB VRAM):**
   - Start from `checkpoints/sft_joint_ab_plain_12l_256d.pt`, `60` steps (`30` Track-A + `30` Track-B steps, `3 problems × G=16` = `2,880` live episodes), `--lr 3.5e-5 --kl-beta 0.015 --entropy-coef 0.005 --rollout-temps 0.9,1.25 --post-ban-temp 1.3 --top-p 0.98 --wit-policy latest_1 --forced-fail-prob 0.15`.
3. **Evaluation (`checkpoints/exp12_joint_grpo.json` & `docs/experiments/12_joint_ab_grpo.md`):**
   - Run full `joint_ab.py eval` + Track-A Deep ID `200` (`k_fail = 4`) + Track-B `reach_k4_100` (`wit_policy="latest_1"`) + zero-axiom audit on Lean Init 30, with 95% Wilson CIs and exact paired McNemar's tests against `sft_joint_ab_plain_12l_256d.pt` and both specialists.

**Exit Gate 6.1:** Single 9.71M checkpoint achieves **9/9** Spec examples (`0%` `E_TERM`), `>= 97.5%` Track-A ID `500`, `>= 95.5%` Track-B ID `500`, statistically significant lift over `sft_joint_ab` on Track-A Rung-1 `140` (`70% → >= 78%`), maintains/improves Track-A OOD `180` (`>= 18%`) and Lean Init `30` (`>= 25/30` with `0` tracked axioms on pure proofs), and holds `reach_k4 >= 86%`.

---

### Phase 6.2 — Test-Time Compute Scaling & Verifier-Guided Search (`Experiment 13`) *(Complete — `0df6ef5`)*
**Goal:** Quantify how far **test-time compute + formal verifier search** pushes our ~9.71M flagship model on the hardest unsaturated OOD benchmarks—and directly test whether **cross-branch `BAN` tombstone sharing** outperforms independent parallel Best-of-N at matched compute budgets.

1. **Build `python/tracett_lm/search.py` (with fast CPU unit tests in `tests/lm/test_search.py`):**
   - **Arm A — Parallel Best-of-N (`pass@k` for `k ∈ {1, 4, 16, 64}`):** Independent KV-cached episodes at mixed temperatures (`T ∈ {0.6, 0.9, 1.2}`), stopping immediately on first kernel-verified `QED` and logging exact total tokens, total kernel steps, and wall-clock time.
   - **Arm B — Iterative Cross-Attempt `BAN` Escalation (Single-Session Multi-`BACK` Search):** Instead of discarding failed episodes, force/allow the policy to keep searching inside ONE 3-zone session (or carry failed root `BAN` tombstones from attempt `t` into attempt `t+1` under `wit_policy="latest_1"`), directly testing whether Zone-2 `BAN` tombstones improve solve rate per kernel step over independent restarts!
   - **Arm C — Log-Prob-Guided Best-First Search (BFS / Beam Tree Search):** Maintain a priority queue of partial `tracett_core.Session` command prefixes (replayable cleanly via `setup_cmds + cmd_history` on Track A and Lean 4!), expand top-`b` candidate commands per node ranked by normalized sequence log-prob (with `O_FUZZ`/`O_SMT`/Lean `FAIL` pruning dead branches immediately and recording `BAN` tombstones on siblings), capped by exact total kernel-step budget `B ∈ {16, 64, 256}`.
2. **Unsaturated OOD Evaluation Suite (`checkpoints/exp13_test_time_search.json` & `docs/experiments/13_test_time_compute_scaling.md`):**
   - Run Arms A, B, and C on:
     * **Track-A Frozen OOD `180`** (greedy baseline `17.8%` — wide headroom!)
     * **Track-B Frozen OOD `180`** (greedy baseline `43%–50%` — wide headroom!)
     * **Real Lean 4 `Init` 30** (plus any new Phase 6.3 theorems if run after 6.3).
   - Plot/tabulate **Solve Rate vs. Total Kernel Steps** and **Solve Rate vs. Wall-Clock Seconds** with 95% Wilson CIs and paired McNemar tests at matched compute budgets.

**Exit Gate 6.2:** Clear monotonic test-time compute scaling curves on both Track A and Track B OOD `180`, plus a clean statistical verdict on whether `BAN`-sharing search (Arm B / C) beats independent Best-of-N (Arm A) at equal kernel-step budget.

---

### Phase 6.2b — Reviewer Control Experiments (`Experiment 13b`, per `docs/REVIEW_CRITIQUES.md` #1 & #2) *(Complete — `c306a27`)*
**Goal:** Close the two sharpest methodological objections before scaling to Phase 6.3–6.4 (does **not** invalidate Phase 6.2 search results; runs cleanly right after `exp13_test_time_search.json`).

1. **Unmasked-Decoding Sanity Check (~3–5 min eval-only, Critique #2):**
   - Expose `--no-mask` (`use_mask=False`) in `eval_bench.py` / `eval_phase61.py` (blocking only unused spare IDs `252..255` and `<PAD>`/`<BOS>`, or raw 256-way argmax).
   - Run a single greedy (`k=1, T=0.0`) unmasked pass of `checkpoints/grpo_joint_ab_plain_12l_256d.pt` across **Spec 9**, **Track-A ID `500` & Rung-1 `140`**, and **Track-B ID `500` & Real Lean 4 `Init` 30**.
   - Save to `checkpoints/exp13b_reviewer_controls.json` and tabulate **Masked vs. Unmasked `pass@1` and `E_TERM` rate** side-by-side to quantify how much of the 252-token grammar and De Bruijn scoping lives in the 9.71M weights vs. `mask.rs`.
2. **Step-Matched Track-B-Only Transfer Control (~35 min train + ~3 min eval, Critique #1):**
   - Train `checkpoints/sft_track_b_plain_stepmatched.pt` on `data/track_b_v1/` matching `sft_joint_ab`'s exact **`3,920` optimizer steps** and WSD LR schedule (`--warmup-steps 300 --max-steps 3920 --epochs 20 --batch-size 8 --grad-accum 2 --block-size 2048 --arch 12l_256d --no-mudd --no-xsa --compile --device cuda --seed 42`), plus optionally a higher-weight-decay regularization control if needed.
   - Evaluate head-to-head on **Real Lean 4 `Init` 30**, **Track-B Frozen ID `500`**, and **Track-B Frozen OOD `180`** with 95% Wilson CIs and exact paired McNemar's tests against both `sft_track_b_plain` (`14/30`) and `sft_joint_ab` (`25/30`).
   - **Verdict rule:** Staying near `~47%–55%` on Lean `Init` 30 causally confirms cross-domain symbolic transfer; jumping near `~80%` isolates under-training/regularization as the driver and calibrates Phase 6.4's step budget.

**Exit Gate 6.2b:** Published Masked vs. Unmasked table + causal verdict on the `+36.6%` Track A → Lean `Init` 30 jump in [`docs/experiments/13b_reviewer_controls.md`](experiments/13b_reviewer_controls.md) *(Completed: `0/1,149` unmasked discordant pairs on Spec+ID+Rung-1, `22/30` vs `24/30` on Lean `Init` 30; step-matched `3,920`-step Track-B hit `21/30` vs `14/30` at `1,600` steps `p=0.0391`, leaving a directional `4–0` `+13.3%` Joint A+B advantage `25/30` vs `21/30`, `p=0.125` at `n=30` to test at higher power in Phase 6.3)*.

---

### Phase 6.3 — Mid-Branch `LEARN` Lemma Invention, Track-B Forced-Failure Fix, & Expanded Real-World Benchmarks (`Experiment 14`) *(Complete — `25fb760`)*
**Goal:** Unlock the final untested capability of TraceTT v11 — **autonomous mid-branch `LEARN` helper-lemma invention in Zone 2** — fix Track-B forced-failure seeding (`ff_seeded > 0` on Lean GRPO steps), and scale unmodified external evaluation to `100+` Lean 4 theorems and `50+` LLVM/Souper bitvector superoptimization targets.

1. **Fix Track-B Forced-Failure Seeding (`python/tracett_lm/grpo.py`, Critique #3.2):**
   - Extend `_build_forced_failure_prefix` to cover unwrapped `Nat`/`List`/`prop_logic` Track-B templates (e.g., premature `IND`/`RW` → `FAIL` → `BACK`) and ensure `reach_invariants` / `tb_r1_reach_*` receive reliable `1–3`-failure `FAIL E_TEST WIT` prefixes so `ff_seeded > 0` on Lean GRPO steps (unit-tested in `tests/lm/test_joint_grpo.py`) and `reach_k4` recovers from `61% → >= 85%` in the `v2` Joint GRPO run.
2. **Track-B Mid-Branch `LEARN` & Richer Stdlib (`lean/TraceTT/Prelude.lean`, `Server.lean`, `datagen_track_b.py`):**
   - Verify `LEARN L1 : <Prop> := <proof>` (or mid-branch `LEARN L1 : ...` inside an open goal) commits cleanly into Zone 2 in `Server.lean` and `machine.rs` (add a Rust + Python integration test first!).
   - Add **`list_map_fold_rev`** and **`nat_comm_via_lemma`** procedural families to `datagen_track_b.py`:
     * Classic multi-lemma proofs where direct induction gets stuck without a helper lemma: e.g., `Nat.add_comm` (`LEARN L1 : add_zero`, `LEARN L2 : add_succ`, then `IND $0` + `RW L1` / `RW L2`), `List.reverse_reverse` (via `reverse_concat` helper `L1`), `List.map_concat`, `List.len_map`, and chained 2-lemma `UNFOLD L1` → `UNFOLD L0` (unlocking `L1`/`L2` tokens and `ood_double_unfold_nat`!).
     * Include realistic traces where the model tries direct `IND` first → hits `FAIL E_UNIF` → `BACK` → emits `LEARN L1` → succeeds!
3. **Track-A Witness-Driven `EVAL` Probing & Multi-Step `EVAL` Folding (`python/tracett_lm/datagen.py`, for `v2` Joint SFT):**
   - Add two domain-general Track-A tool-use skills strictly on existing **ID** families (`unary_bithack`, `multi_arg_dag`, `cross_width`) — **do NOT clone any of the 6 frozen `data/sft_v2/ood_eval_problems.jsonl` templates** so frozen OOD stays 100% uncontaminated:
     * **Witness-driven probing:** On mistake-recovery traces where `O_FUZZ`/`O_SMT` emits `FAIL ... WIT [ ^0 := v ; ]`, include traces that run `EVAL (L0 v)` (and optionally `EVAL (run @0 v)`) before `BACK @0` → fix, turning `WIT` into an active counterexample-evaluation loop (e.g., immediately recovering the true folded constant on `x + c` discrepancies instead of looping on `BAN`).
     * **Chained / nested `EVAL` idioms:** Seed a small fraction of 2-step chained or nested `EVAL` computations on ID expressions so the model isn't locked to single binary `EVAL (op c1 c2)` folds when confronting unseen multi-constant OOD / LLVM-Souper expressions.
4. **Expanded Unmodified External Benchmarks (Strictly Disjoint from Training, Critique #3.3):**
   - **Track B (`python/tracett_lm/lean_bench_transfer.py` → `100+` theorems):** Expand from `30` → **`100+` real theorems** across `Init.Core.Prop` (incl. `Iff`, `And`/`Or` assoc/comm/distrib), `Init.Data.Nat` (`add_comm`, `mul_comm`, `left_distrib`, `add_left_cancel`, order lemmas), `Init.Data.List` (`append_assoc`, `length_map`, `map_append`, `reverse_append`, `reverse_reverse`), `Init.Data.Int`, and a curated **`miniF2F` algebra/inequality slice** (verified 100% by `verify_lean_transfer_benchmark()`, with strict zero-axiom audit on all pure-kernel proofs).
   - **Immediate Powered Step-Matched Transfer Check (Exp 13b Follow-Up, ~2 min GPU eval):** As soon as `lean_bench_transfer.py` (`100+`) is verified (before training `v2`), evaluate existing `checkpoints/sft_track_b_plain_stepmatched.pt` (`3,920` steps) head-to-head against `checkpoints/sft_joint_ab_plain_12l_256d.pt` (`3,920` steps) on the full `100+` Lean benchmark (with 95% Wilson CIs, exact paired McNemar's test, and zero-axiom audit) to settle Experiment 13b's residual `+13.3%` (`4–0`, `p=0.125` at `n=30`) step-matched Joint A+B transfer signal with full statistical power.
   - **Track A (`python/tracett_lm/souper_transfer.py` → `50+` real compiler targets):** Curate `50+` real **LLVM InstCombine / Souper bitvector superoptimization** identities (`BV8`/`BV16`/`BV32`/`BV64`: Hacker's Delight identities, sign/zero-extension merges, shift-mask collapses, overflow-free average `(x & y) + ((x ^ y) >> 1)`, popcount/bit-isolation tricks, saturating clamps) with strict `(Lt (cost @0) Nk)` bounds verified by `tracett_core.Session(backend="track_a")`.
5. **Train `v2` Joint A+B Checkpoint (`sft_joint_ab_v2_plain_12l_256d.pt` + GRPO) & Evaluate (`Experiment 14`):**
   - **Step-budget & capacity discipline (from Exp 13b Control 2):** Because Control 2 proved zero-shot Lean transfer continues climbing sharply (`14/30 → 21/30`, `p=0.0391`) well past ID `val_loss` saturation, budget **at least `~4,000–5,000` optimizer steps** (`~10` balanced epochs on the expanded `v2` joint corpus, `warmup_steps = 300–400`) rather than stopping early at `1,600–2,000` steps. Keep the new `v2` additions compact and monitor **Track-B Frozen OOD `180`** (especially `ood_list_len_concat_assoc`, where `9.71M` Joint `v1` dipped `30/30 → 18/30` vs. step-matched Track-B `30/30`) to track shared `9.71M` capacity headroom ahead of Phase 6.4's `28M` scaling sweep.
   - **Evaluation matrix:** Measure live mid-branch `LEARN` invention rate, live witness-driven `EVAL (L0 <wit>)` recovery rate, `ood_double_unfold_nat` unlock (`0/30 → ?`), `ood_triple_const_fold` zero-shot transfer, Track-B Frozen OOD `180`, `reach_k4` recovery (`61% → >= 85%`), `100+` Lean `Init`/`miniF2F` `pass@1`/`pass@16` (zero-axiom audited, including `sft_track_b_plain_stepmatched.pt` baseline), and `50+` LLVM/Souper transfer `pass@1`/`pass@16`.
   - **Unmasked (`--no-mask`) external spot-check (~1–2 min, from Exp 13b Control 1):** Run one greedy `use_mask=False` pass of the `v2` flagship on the `100+` Lean and `50+` Souper suites to verify `LEARN` and external BV syntax mastery without `mask.rs`.

**Exit Gate 6.3:** Model autonomously invents and reuses `LEARN L1` helper lemmas in Zone 2 to close `Nat.add_comm`-class theorems, unlocks `ood_double_unfold_nat`, achieves `ff_seeded > 0` on Lean GRPO steps with `reach_k4 >= 85%`, and reports audited transfer metrics (including step-matched Track-B baseline + `--no-mask` spot-check) on `100+` Lean 4 theorems and `50+` LLVM/Souper targets.

---

### Phase 6.4 — Parameter Scaling Law (`3M → 10M → 28M` on `joint_ab_v2`) & Publication / Release Package (`Experiment 15`)
**Goal:** Map the exact parameter-efficiency scaling curve for pure-reasoning 1-byte transformers on the unsaturated `v2` joint corpus (directly testing whether Experiment 14's remaining autonomous `LEARN`, Lean `105`, and Souper `52` gaps are capacity-bound) and synthesize Experiments 01–15 into a publication-ready technical report and visual figure suite.

1. **Matched `Plain` Parameter Scaling Sweep on `data/joint_ab_v2/` (`4,608` Steps / `8` Epochs, `seed = 42`):**
   - Add `8l_160d` (**~3.0M params**) and `16l_384d` (**~28M params**, use `--batch-size 4 --grad-accum 4` to preserve effective batch `16` while staying safely `< 6 GB` VRAM on the 8 GB RTX 2070 SUPER!) presets to `python/tracett_lm/model.py` (with a fast CPU forward/backward/KV-cache parity unit test).
   - **Reuse existing `9.71M` anchor:** `checkpoints/sft_joint_ab_v2_plain_12l_256d.pt` (`12l_256d`, `4,608` steps, `warmup_steps=350`, `best_val_loss=0.0190`, cached in `checkpoints/exp14_phase63_results.json`) — zero wasted retraining!
   - Train `checkpoints/sft_joint_ab_v2_plain_8l_160d.pt` (~3M) and `checkpoints/sft_joint_ab_v2_plain_16l_384d.pt` (~28M) on `data/joint_ab_v2/` with identical `--no-mudd --no-xsa --epochs 8 --block-size 2048 --warmup-steps 350 --eval-interval 250 --compile --device cuda --seed 42`.
   - Evaluate **3M vs. 9.71M vs. ~28M** head-to-head (`wit_policy="latest_1"`, greedy `k=1` + paired McNemar's tests & 95% Wilson CIs) across **Spec 9**, **Track-A ID `500` / Rung-1 `140` / Frozen OOD `180` / Souper `52`**, **Track-B ID `500` / Frozen OOD `180` / `reach_k4` `100` / Lean `105`** (with zero-axiom audit, live mid-branch `LEARN` invention rate on `Nat.add_comm`-class theorems, and live witness-driven `EVAL` rate), plus **per-token rollout latency and peak train/eval VRAM**.
   - *(Optional, if `28M` SFT shows a clear jump on Lean `105` / `LEARN` / OOD `180`:)* run a 60-step Stage-2 Joint GRPO pass on `28M` (`grpo_joint_ab_v2_plain_16l_384d.pt`) with `--wit-policy latest_1` and deeper multi-`BAN` forced-failure seeding (`1–4` tombstones via `--forced-fail-prob 0.20`) so RL directly optimizes recovery inside multi-`BAN` chains as well as OOD synthesis.
   - **Test-Time Search Scaling Check at `28M` (`Arm A` vs. `Arm B` vs. `Arm C`):** Re-run `python/tracett_lm/search.py` (matched kernel-step budgets `B ∈ {16, 64, 256}`, `wit_policy="latest_1"`) on the `28M` checkpoint (`sft_joint_ab_v2_plain_16l_384d.pt`, or `grpo_joint_ab_v2_plain_16l_384d.pt` if trained) across **Track-A Frozen OOD `180`**, **Track-B Frozen OOD `180`**, and **Souper `52` / Lean `105`** (with 95% Wilson CIs and exact paired McNemar's tests at matched budgets) to directly test whether `28M` capacity + `v2` witness-driven `EVAL` / multi-`BAN` recovery closes the gap between native TraceTT **Arm B (`ban_escalation`)** and **Arm C (`bfs_tree`)**.
2. **Reproducible Figure Generator & Unified Technical Report (`scripts/make_figures.py` → `docs/figures/`, `docs/REPORT.md`):**
   - Generate crisp SVG/PNG plots directly from `checkpoints/exp05..exp15*.json` (plus `exp13b_reviewer_controls.json` and `exp14_*.json`):
     1. 3-Zone vs. Flat CoT multi-failure depth scaling (`k_fail = 0..6`: accuracy, peak tokens, VRAM, throughput).
     2. Recency-Bounded `WIT` (`all` vs. `latest_1` vs. `none`) Pareto frontier across Track A & Track B.
     3. 2×2 `MUDD × XSA` factorial interaction (OOD generalization vs. extreme-depth recovery).
     4. Joint Track A + Track B cross-domain transfer + step-matched control decomposition (`Exp 11` / `13b` / `14`) & unmasked vs. masked mastery (`0/1,149` ID+R1+Spec discordant pairs).
     5. Test-time compute scaling curves (`Best-of-N` vs. `BAN`-sharing search vs. `BFS-Tree`, comparing `9.7M` vs. `28M`) and `3M → 9.7M → 28M` parameter scaling curve (including autonomous `LEARN` & witness-driven `EVAL` emergence).
   - **Repository & Documentation Polish (Critique #4):** Move the detailed codebase walkthrough from [`README.md`](../README.md) (~71 KB) to `docs/ARCHITECTURE.md`, and turn the root [`README.md`](../README.md) into a crisp 1–2 page executive overview (1-paragraph thesis + 252-token 3-zone diagram, flagship Joint A+B results table + 2–3 key plots, quickstart commands, and links to [`docs/REPORT.md`](REPORT.md), `docs/ARCHITECTURE.md`, and [`docs/tracett_v11_spec.md`](tracett_v11_spec.md)). Write [`docs/REPORT.md`](REPORT.md) as a unified paper-style summary linking every experiment (`01`–`15` + `13b`), JSON artifact, and reproduction command.

---

## 4. Top Watchouts & Known Pitfalls (From Experiments 01–11)

1. **Lean 4 Sandbox Requirement:** `~/.elan` lives outside the standard command sandbox, so commands invoking `lake build` or `tracett_core.Session(backend="lean")` require `BypassSandbox: true`. Keep Rust `cargo test` (Track A), `maturin develop`, `sft.py`, and Track-A-only pytest runs sandboxed first.
2. **Sequential GPU Discipline (8 GB RTX 2070 SUPER):** Never run two CUDA processes concurrently. Always run unit tests with `CUDA_VISIBLE_DEVICES=""` and pass `TRITON_CACHE_DIR=/tmp/triton_cache TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_cache` when `--compile` is enabled.
3. **Never Trust `pass@1` Without a Zero-Axiom Audit on Track B:** Whenever a Joint A+B model solves a Track-B theorem, explicitly assert `tracked_axiom_count == 0` on all non-`reach_invariants` families (as done in Experiments 10 & 11) so Track-A `O_SMT` habits never silently reward-hack Lean proofs.
4. **Zero-Support Token Trap in RLVR:** GRPO amplifies any behavior with `pass@16 > 0` dramatically (e.g., `1/16 → 80%–100%` in 50 steps), but cannot discover a token whose SFT logit is `-15` (like `L1` in `ood_double_unfold_nat`). Seed even tiny exposure (`~2%` of SFT traces) before expecting RL to compose a brand-new token!
5. **Pre-Seed Forced Failures in RL if Deep Recovery Matters:** Online RL's brevity bonus teaches the policy to solve clean problems in 1 shot, which slightly shifts it away from SFT's `k_fail = 4` forced-failure prefixes (`reach_k4`: `89% → 78%` in Exp 10). Mixing `--forced-fail-prob 0.15` into Phase 6.1 fixes this cleanly.
6. **Lean `Server.lean` Performance & Soundness Rules:**
   - Keep `withCurrHeartbeats` around every RPC so persistent workers never exhaust cumulative heartbeats across 10K+ episodes.
   - Keep `TraceTT.natAdd`/`natMul` left-side Peano literals small (`<= 31`) when generating procedural traces (or rely on the O(1) closed-literal path in `betaIotaNorm`).
   - Do **not** pull Mathlib into `lean/lakefile.toml` — pure Lean 4 core keeps worker startup `< 1s` and 4 workers in `1.24 GB` total RSS.
7. **Git Commits & Exact Attribution:** Always run the full Rust (`cargo test --offline -p tracett-core`) + CPU Python (`CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -v`) suites before committing, keep `data/` and `checkpoints/` gitignored, and commit with `-c user.name="TraceTT Developer" -c user.email="dev@tracett.local"`.

---

## 5. Suggested Kickoff Prompts for a Fresh Agent

### Option A — Full Milestone 6 Sequential Kickoff (Recommended: Start at Phase 6.1)
> *"Read `docs/MILESTONE6_HANDOFF.md` and `docs/experiments/11_joint_track_a_and_b.md`. Do not iterate on `docs/tracett_v11_spec.md`. Start with Phase 6.1: implement `--curriculum joint_ab_ood` and `--forced-fail-prob 0.15` in `python/tracett_lm/grpo.py`, verify exact on-policy log-prob parity (`max_diff < 1e-4`) across both Track A and Lean 4 (`wit_policy='latest_1'`) in `tests/lm/test_joint_grpo.py` on CPU first, then run the 60-step Joint Stage-2 Sign-Aware GRPO run starting from `checkpoints/sft_joint_ab_plain_12l_256d.pt` on the RTX 2070 SUPER, evaluate head-to-head against `sft_joint_ab` and both specialists (with zero-axiom audit, Wilson CIs, and paired McNemar's tests), document in `docs/experiments/12_joint_ab_grpo.md`, update `README.md`, and commit."*

### Option B — Jump Straight to Phase 6.2 (Test-Time Compute Scaling & Verifier Tree Search)
> *"Read `docs/MILESTONE6_HANDOFF.md` (Phase 6.2). Implement `python/tracett_lm/search.py` comparing (A) parallel Best-of-N (`k ∈ {1, 4, 16, 64}`), (B) cross-attempt `BAN`-carrying search (`wit_policy='latest_1'`), and (C) log-prob-guided Best-First Tree Search over `tracett_core.Session` using `checkpoints/sft_joint_ab_plain_12l_256d.pt`. Add CPU unit tests first, then benchmark on Track-A OOD 180, Track-B OOD 180, and Lean Init 30 on the RTX 2070 SUPER, and write `docs/experiments/13_test_time_compute_scaling.md`."*

### Option C — Jump Straight to Phase 6.3 (Mid-Branch `LEARN` Lemma Invention + `100+` Lean / `50+` Souper Benchmarks)
> *"Read `docs/MILESTONE6_HANDOFF.md` (Phase 6.3). First verify mid-branch `LEARN L1` in `lean/TraceTT/Server.lean` + `crates/tracett-core/src/machine.rs` with a unit test, then add `nat_comm_via_lemma` (`Nat.add_comm` via Zone-2 `L1`/`L2`) and `list_map_fold_rev` families to `datagen_track_b.py`, expand `lean_bench_transfer.py` to 100+ verified Lean 4 theorems, and add 50+ real LLVM/Souper BV targets in `python/tracett_lm/souper_transfer.py`."*
