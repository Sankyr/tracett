# TraceTT — Research Backlog & Design Decisions

Append-only log of protocol, architecture, training, and benchmark ideas—recording both **resolved decisions** adopted across Milestones 5–6 and **active post-Milestone 6 backlog items** queued for future work.

> **Milestone Roadmaps:** See [`docs/MILESTONE5_HANDOFF.md`](MILESTONE5_HANDOFF.md) (Track-B Lean 4 `MetaM` backend, complete) and [`docs/MILESTONE6_HANDOFF.md`](MILESTONE6_HANDOFF.md) (Joint RLVR, test-time search, mid-branch `LEARN`/witness `EVAL`, and parameter scaling).

---

## 1. Hybrid `WIT` Policies (Recency-Bounded / Ephemeral / On-Demand Counterexamples)

- **Status:** **Implemented (`wit_policy="latest_1"`)** in Milestone 5 ([Experiment 09](experiments/09_track_b_sft_and_wit_ablation.md)) and adopted as the flagship default across Experiments 10–14b. *(Ephemeral Zone-3 and model-requested v2 `WIT` remain optional future ablations.)*
- **Trigger to revisit:**
  1. When starting **Milestone 5 (Track B / Lean 4 `MetaM` backend)** where counterexamples / tactic failure diagnostics carry non-redundant edge-case information, **or**
  2. When running deeper multi-failure search (`k_fail >= 4`) on harder OOD Track-A synthesis tasks.
- **Motivation ([Experiment 06](experiments/06_matched_3zone_vs_flat_cot.md) & [Experiment 07](experiments/07_grpo_no_wit_ablation.md)):**
  - In Stage-1 SFT multi-failure depth evals (`k_fail ∈ {0..4}`, Experiment 06), `three_zone_no_wit` beat `three_zone_wit` at `k_fail = 4` (`95.0%` vs. `91.0%` greedy `pass@1`, `0.00%` vs. `0.69%` `E_TERM`, `1.8×` faster) because persisting a ~20-token hex `WIT [...]` inside *every* historical Zone-2 `BAN` tombstone added `+82` high-entropy tokens (`523` vs. `441`).
  - **Experiment 07 (Stage-2 Sign-Aware GRPO `grpo_v3_no_wit` vs. `grpo_v3_ood_curriculum` + Full-Set Tight-CI Pass, `4,080` greedy episodes)** locked in both sides of the tradeoff with exact paired McNemar's tests:
    - **Where `WIT` significantly wins accuracy:** Frozen ID `500` (**`98.4%` vs. `96.6%`**, `b=10, c=1, p = 0.0117`), Disjoint Rung-1 OOD `140` (**`80.0%` vs. `68.6%`**, `b=16, c=0, p = 3.05e-5`; `WIT` RL lift `72.1% → 80.0%`, `p = 0.00098`), and Deep ID `k_fail = 6` **`multi_arg_dag`** (**`62.0%` vs. `42.0%`**, `b=15, c=5, p = 0.0414`). (Full Frozen OOD `180` is a statistical tie: `11.7%` vs. `12.8%`, `p = 0.50`.)
    - **Where `no_wit` significantly wins deep-prefix robustness & efficiency:** Deep ID `k_fail = 4` **`modular_cut`** (**`100.0%` vs. `82.0%`**, `b=0, c=9, p = 0.00391`; overall `96.5%` vs. `91.5%`, `p = 0.0639`, `0.00%` `E_TERM`, `+23%` throughput, `-19%` VRAM), and at `k_fail = 6` **`+40%` higher throughput** (`1.36` vs. `0.97 ep/s`), **`-27%` VRAM** (`1.18` vs. `1.63 GB`), `-101` tokens, `-44%` `E_TERM`, and `92.0%` vs. `82.0%` on `unary_bithack` (`p = 0.180`; overall greedy tie `75.0%` vs. `76.5%`, `p = 0.749`).
  - **Takeaway:** Full-set paired statistics confirm that the cost of `WIT` comes specifically from **unbounded `O(k_fail)` accumulation** of stale witnesses in Zone 2, whereas a fresh counterexample delivers statistically significant accuracy gains. This promotes **Recency-only `WIT` (latest `1` `BAN` in Zone 2)** to the clear #1 candidate for Milestone 5 / deep OOD search.

### Candidate Hybrid Designs to Ablate

1. **Recency-only `WIT` in Zone 2 *(Recommended first ablation)***
   - Keep `WIT [...]` on **only the most recent `1` (or `2`) `BAN` tombstone(s)** in Zone 2, and strip `WIT` from older `BAN`s as new failures accumulate.
   - **Pros:** Bounds witness context overhead to `O(1)` (~20 tokens total regardless of `k_fail`) instead of `O(k_fail)`; preserves the freshest counterexample right after `BACK`; requires **zero new vocab tokens**, **zero extra turns**, and only a small formatting policy in [`crates/tracett-core/src/machine.rs`](../crates/tracett-core/src/machine.rs).

2. **Ephemeral Zone-3 `WIT` (show on `FAIL`, omit from `BAN`)**
   - `O_FUZZ` / `O_SMT` still emit `FAIL ... WIT [...]` in Zone 3 while the candidate is live (so the model can inspect it or run `EVAL` on it before rolling back), then `BACK` records only the compact `BAN @k := <expr> FAIL <err>` in Zone 2.
   - **Tradeoff:** Zero witness tokens in Zone 2, but once `BACK` truncates Zone 3, the counterexample is no longer visible while generating the replacement attempt.

3. **Model-requested / on-demand `WIT`**
   - **Live candidate (already possible in v11, zero spec changes):** `CALL _ := O_FUZZ ?h` is already a model-invoked oracle call (and `EVAL (L0 <val>)` lets the model probe specific inputs). If `O_SMT` / `BAN` omitted `WIT` by default, the model could still invoke `O_FUZZ` selectively when it wants a failing witness before `BACK`.
   - **Past `BAN` (v2 extension):** Requesting a witness for an already-banned candidate would use one of the 4 spare vocab IDs (`252..255`).
   - **Tradeoff vs. Option 1:** Adds an extra generation + kernel round-trip turn and an RL credit-assignment decision (learning *when* asking for a witness is worth spending a turn), whereas recency-only `WIT` delivers the context savings automatically at zero turn cost.

### Planned Comparison Matrix (when triggered)
Compare matched-training models across `k_fail ∈ {0..4+}`:
- Full `WIT` (current v11 default)
- `no_wit` (compact `BAN` only)
- **Recency-only `WIT` (latest `1` `BAN` in Zone 2)**
- *(Optional)* Ephemeral Zone-3 `WIT`

---

## 2. Default Architecture for Milestones 5–6 (`Plain` vs. `MUDD + XSA`)

- **Status:** **Adopted (`Plain`)** across all Milestone 5–6 models ([Experiments 09–15](experiments/08_mudd_xsa_ablation.md)).
- **Recommendation ([Experiment 08](experiments/08_mudd_xsa_ablation.md)):** Use **`Plain` (`--no-mudd --no-xsa`, RoPE + QK-Norm + SwiGLU)** paired with **Recency-only `WIT` (`latest_1`)**.
- **Rationale:** Keeping Zone-2 witness overhead bounded (`O(1)`) keeps inference inside the regime where `Plain` beats `MUDD + XSA` on `val_loss` (`0.0184` vs. `0.0194`), Rung-1 OOD (`78.6%` vs. `72.1%`, `p = 0.0225`), and `k_fail = 4` (`92.0%` vs. `88.5%`), while freeing **`2.7×` training VRAM** (`2.33 GB` vs. `6.28 GB`) and running **`1.6×–2.2×` faster** during KV-cached RL rollouts. Only re-enable **`MUDD + XSA` together** (never `MUDD` without `XSA`, which collapses OOD) if unbounded `3×+` depth extrapolation becomes necessary without recency pruning.

---

## 3. Pushing the 9.71M `Plain` Model Further (Expert Iteration, Longer RL, & Zero-Support Gaps)

- **Status:** Queued after Phase 6.4 (`3M → 10M → 28M` matched scaling sweep)
- **Trigger to revisit:** Once Phase 6.4 separates parameter-capacity effects (`d_model` widening) from data/RL bottlenecks on fixed `data/joint_ab_v1/` (or `v2`).
- **Motivation ([Experiment 14](experiments/14_phase63_learn_eval_and_external_transfer.md) & [Experiment 14b](experiments/14b_v2_search_and_k4.md)):**
  - The 9.71M `Plain 12l_256d` flagship (`grpo_joint_ab_v2_plain_12l_256d.pt`) is **not** saturated on grammar/language modeling (`0/1,149` unmasked discordant pairs on Spec+ID+Rung-1, `val_ppl ≈ 1.019`), and still holds substantial greedy headroom above `k=1`:
    - **Track-A Frozen OOD `180`:** `43.3%` (`78/180`) greedy → **`50.6%` (`91/180`)** Arm B `BAN` Escalation (`93/180` union across arms), unlocking `7/30` on `ood_div_pow2_add_sub_fold` and `4/30` on `ood_masked_xor_shift_fold` from `0/30` greedy.
    - **Lean 4 Extended `105`:** `45.7%` (`48/105`) greedy → **`54.3%` (`57/105`)** Arm B (`61/105` union across arms, strict `0` axioms on pure `Init.*` proofs, with `2–6` live mid-branch `LEARN` solves per arm).
    - **GRPO horizon:** `grpo_v2` ran only `60` steps (`2,880` episodes), ending with low KL (`0.0006–0.024`) and healthy entropy (`0.024–0.046`).
  - At the same time, packing 10 joint families into `d_model = 256` showed early multi-task interference (`val_loss` `0.0166 → 0.0190`; `ood_bithack_mask_compose` `29/30 → 20/30`; `ood_list_triple_concat_nil` `10/30 → 0/30` under GRPO; low `LEARN` conversion rate on unpadded multi-lemma proofs like `Nat.add_comm`, `Nat.right_distrib`, and `List.reverse_reverse`).

### Candidate High-Leverage Experiments (at 10M and/or 28M)

1. **Expert Iteration (STaR / ReST) from Verifier-Verified Search Traces *(Highest leverage)***
   - Run Arm B (`BAN` Escalation) and Arm A (`Best-of-N`) on disjoint curriculum/frontier problems (strictly excluding frozen eval/OOD/external benchmarks), collect kernel-verified `QED` trajectories (especially `EVAL`-probing folds and zero-axiom mid-branch `LEARN` proofs), deduplicate/serialize in 3-zone format, and distill back into Stage-1 SFT + Stage-2 GRPO.
2. **Longer Balanced Stage-2 GRPO (`150–250` steps)**
   - Extend beyond `60` steps with periodic retention replay on `ood_list_triple_concat_nil`-adjacent and `bithack`-adjacent ID/R1 families (plus slightly higher KL anchor if cross-family drift appears) to convert search-only probability mass into `k=1` greedy solves without regressing sibling families.
3. **Close Remaining Zero-Support Training Gaps (Domain-General, Zero Benchmark Contamination)**
   - **`cost == 0` Track-A identities (`Lt (cost ^0) N1`):** Seed trivial algebraic-cancellation synthesis specs returning `(c_var N0)` (directly unlocks the `souper_identity_algebra` `0/12` regime).
   - **Pure `Int` arithmetic `O_SMT` goals on Track B:** Seed quantifier-free/linear `Int` arithmetic goals dispatched to `O_SMT` (directly unlocks the `miniF2F.Algebra` `0/8` regime).
   - **Deeper propositional case splits (`4`-variable `prop_logic`) & `ite` + fold compositions:** Expand generator arity/composition depth slightly to cover `ood_prop_four_var_cases` (`0/30`) and `ood_relu_plus_fold` (`0/30`).

---

## 4. Combinatorial Puzzle Benchmarks: Sudoku-Extreme & Maze-Hard ([arXiv:2510.04871](https://arxiv.org/abs/2510.04871) / TRM)

- **Status:** Deferred (post-Milestone 6 domain-expansion benchmark; zero spec/vocab changes required)
- **Trigger to revisit:** After Milestone 6 Phase 6.4 closes, to test TraceTT's explicit 3-zone symbolic backtracking (`STEP` / `FAIL` / `BACK` / `BAN`) head-to-head against latent-recursive tiny models like TRM (`~7M` params: `87.4%` on Sudoku-Extreme, `85.3%` on Maze-Hard) at matched `~3M–10M` parameter scale.
- **Motivation:**
  - Both puzzles fit cleanly inside TraceTT v11's frozen 252-token vocabulary and anti-DoS caps (`MAX_BV_WIDTH = 4096`, `max_seq_len = 4096`):
    - **Sudoku-Extreme (9×9):** A board packs into a single **324-bit `(BV <144>)`** (81 × 4-bit cells, ~86 tokens) or 81-element `(List Nat)`, with a `LEARN L0` validity checker and `GOAL ?0 : (sig Board (Eq Bool (L0 ^0) true))` verified deterministically by `decide` (with no `O_SMT` cheating).
    - **Maze-Hard (30×30):** A binary wall grid packs into a single **900-bit `(BV <384>)`** (~230 tokens), paired with a move-sequence `(List Nat)` or packed-`BV` path checked by `decide` against a validity predicate and length bound `(Le (len ^0) <opt_len>)`.
  - Unlike our current Track-A/B corpora (4–15 turn episodes), hard CSP/pathfinding stress-tests **deep branching backtracking (`10–50+` turns)** where Zone-2 `BAN` tombstones + Zone-3 stack truncation should shine over flat CoT.

### Planned Build & Evaluation Protocol
1. **Domain Trace Generators (`datagen_puzzles.py`):**
   - **Sudoku-Extreme:** Generate incremental constraint-propagation + branching-guess search traces (e.g., row-by-row or cell-assignment `STEP @k := ...` + `EVAL` consistency checks + genuine `FAIL` → `BACK` → `BAN` dead-end pruning) on the standard Sudoku-Extreme train split (with standard digit/row/col/band symmetry augmentations, strictly excluding the test split).
   - **Maze-Hard (30×30):** Generate incremental waypoint/segment `STEP` path-construction traces (keeping individual `STEP` payloads well within `BAN_TOKEN_BUDGET = 64` so dead-end corridors record intact `BAN` tombstones) verified by `decide` against the optimal path-length bound.
2. **Training & Head-to-Head Eval (`3M` / `9.71M` `Plain` + Test-Time Search):**
   - Train dedicated (and optionally joint) `Plain` checkpoints with Stage-1 SFT (`rolled_back_weight=0.0`) + Stage-2 Sign-Aware GRPO (`wit_policy="latest_1"`, strictly disallowing `O_SMT` witness shortcuts).
   - Evaluate exact solve rate (`pass@1`, `pass@k`, and Arm B `BAN` Escalation), dead-end `BACK` recovery rate, duplicate-`BAN` rate, peak prompt tokens, and wall-clock latency on the frozen **Sudoku-Extreme** and **Maze-Hard** test splits, comparing directly against TRM (`7M`) and Flat CoT baselines.
   - *(Note: **ARC-AGI-1/2** from the same paper is intentionally excluded for v1.0 because Track-B general terms lack a `cost`/MDL judgment to prevent `ite` lookup-table reward hacking on 2–5 training pairs, and multi-grid 30×30 S-expressions exceed v1.0 context/reduction budgets.)*

---

## 5. Frontier & Open-Weight LLM Upper-Bound Benchmark + Kernel-Verified Distillation (`v3`)

- **Status:** Queued (post-Milestone 6 benchmark & data-bootstrapping track; zero spec/vocab changes required)
- **Trigger to revisit:** Now that Phase 6.4 ([Experiment 15](experiments/15_scaling_sweep.md)) has locked in our local `3M / 9.71M / 28.4M` ceilings (`91/180` Track-A OOD, `58/105` Lean 105 with `2/8` `miniF2F.Algebra`, `12/52` Souper 52; unions `103/180`, `64/105`, `16/52`), both to establish a realistic large-LLM ceiling on TraceTT's external suites and to bootstrap harder verified training corpora (`v3`) for local `10M–28M` models.
- **Motivation:**
  - An untrained frontier or open-weight general LLM (`7B–70B+` / frontier API) prompted with [`docs/tracett_v11_spec.md`](tracett_v11_spec.md) and hooked up to the live `tracett_core.Session` 3-zone loop brings deep pretraining priors for Hacker's Delight bit-hacks, LLVM InstCombine identities, Lean 4 `Init` proof decompositions, and counterexample (`WIT` / `EVAL`) reasoning — without having native 252-byte tokenization or `mask.rs` logit masking.
  - Measuring general LLMs on the exact same kernel loop and matched kernel-step budgets (`B ∈ {16, 64, 256}`) directly benchmarks TraceTT's native local `10M–28M` models (`20–40` kernel steps/sec in `0.7–1.8 GB` VRAM, `$0` marginal cost, `0%` `E_TERM` under `mask.rs`) against `300×–10,000×` larger models on the accuracy vs. cost/latency/VRAM Pareto frontier.
  - Even better, because every TraceTT transcript is **mechanically verified** by Rust + Z3 / Lean 4 (`QED` + strict `tracked_axiom_count == 0` on pure proofs), a frontier model can serve as a zero-contamination offline teacher to distill hard multi-lemma `LEARN` and superoptimization skills directly into small local models.

### Planned Experiments

1. **Few-Shot Frontier & Open-LLM Evaluation (Live Kernel Loop at Matched Budgets)**
   - Wire a lightweight API / local-vLLM driver around `tracett_core.Session` (`wit_policy="latest_1"`, passing `docs/tracett_v11_spec.md` + 2–3 worked examples in the system prompt and live 3-zone snapshots each turn) and evaluate on **`Souper 52`**, **`Lean 105`** (with strict `0`-axiom audit on all `89` pure `Init.*` proofs), and **`Track-A / Track-B Frozen OOD 180`** at matched budgets `B ∈ {16, 64, 256}` (plus greedy `k = 1`).
   - **Metrics to report:** Solve rate with 95% Wilson CIs and exact paired McNemar's tests vs. `9.71M` & `28.4M` Arm B (`checkpoints/exp14b_v2_search_and_k4.json`, `checkpoints/exp15_scaling_and_search.json`), first-turn & per-turn `E_TERM`/`E_TYPE` rate (auditing De Bruijn `^k`/`$j`/`c_var` and canonicality errors without `mask.rs`), live `EVAL`/`LEARN` utilization, turns-per-solve, wall-clock latency, and dollar/token cost per solved problem.
   - **3-Zone vs. Flat-CoT API Ablation:** Compare 3-zone `BACK` truncation + Zone-2 `BAN` tombstones against flat chronological chat history on deep frontier search (`10–30` turns) to measure whether mechanical `BACK` resets reduce branch anchoring and API input-token costs even for frontier models.

2. **Kernel-Verified Frontier Distillation (Bootstrapping `v3` Training Data)**
   - Run the frontier teacher strictly on **disjoint training generators / synthetic theorem & bitvector pools** (strictly excluding `eval_problems.jsonl`, `ood_eval_problems.jsonl`, `LEAN_EXTENDED_TRANSFER_BENCHMARK`, and `SOUPER_TRANSFER_BENCHMARK`).
   - Retain **only kernel-verified `QED` transcripts** (enforcing `tracked_axiom_count == 0` on pure Lean proofs and verifying nontrivial `LEARN` / `EVAL` / `BACK` recovery trajectories), serialize in native 252-token 3-zone format, and distill into `9.71M` / `28M` `Plain` SFT + Stage-2 Sign-Aware GRPO checkpoints.
   - **Goal:** Combine frontier-level mathematical/bit-hack library discovery with local sub-second `mask.rs` execution and `B = 256` `BAN`-Escalation search on a single consumer GPU.

---

## 6. Classical Enumerative & Random-Search Oracle Baselines at Matched Budget (`B ∈ {16, 64, 256}`)

- **Status:** Queued (post-Milestone 6 external-anchor baseline; zero GPU training required)
- **Trigger to revisit:** Before external publication / paper submission (or alongside Section 5) to establish a non-neural lower/classical anchor on the exact same `tracett_core.Session` verifier budgets (`B ∈ {16, 64, 256}`) used in Experiments 13, 14b, and 15.
- **Motivation:**
  - In neuro-symbolic synthesis and theorem proving, a key reviewer question is: *how much of the `B = 256` solve rate comes from the trained `10M–28M` neural policy + `EVAL`/`LEARN`/`BAN` escalation vs. blind enumerative search or random sampling constrained by `mask.rs` and filtered by Z3 / Lean 4?*
  - Running classical non-neural baselines inside the identical `tracett_core.Session` step-counting harness yields an exact, apples-to-apples **neural-guidance lift per oracle call** on `Track-A Frozen OOD 180`, `Souper 52`, `Track-B Frozen OOD 180`, and `Lean Extended 105`.

### Planned Non-Neural Baselines (Matched `B ∈ {16, 64, 256}` Kernel Steps)

1. **Track A (`Track-A Frozen OOD 180` & `Souper 52`):**
   - **Cost-Ordered Bottom-Up Enumerative Synthesizer (Souper / SyGuS-style):** Enumerates type-correct `CodeExpr` ASTs in increasing `(cost e)` order (`cost = 0, 1, 2, ...`, deduplicating observationally equivalent subtrees on small input vectors), proposing `STEP @0 := <cand>` → `TRY` → `O_FUZZ` → `O_SMT` (with `BACK @0` on rejection), strictly capped at `B ∈ {16, 64, 256}` kernel steps. *(Directly reveals which low-cost `souper_identity_algebra` `cost == 0` targets are trivial for blind enumeration vs. which multi-constant / shift-mask / Hacker's Delight targets require neural guidance + `EVAL` folding.)*
   - **Uniform Mask-Legal Random Search:** Samples tokens uniformly from `session.logit_mask(...)` (with identical `max_turns` / `max_cmd_tokens`), isolating the contribution of `mask.rs` + Z3 alone.

2. **Track B (`Lean Extended 105` & `Track-B Frozen OOD 180`):**
   - **Deterministic Rule-Based Tactic BFS:** Applies standard non-neural Lean tactic heuristics (`INTRO` peeling → `TRY refl` / `decide` → `IND $k` across inductive binders → `RW` / `UNFOLD` sweep, enforcing `tracked_axiom_count == 0` on all `89` pure `Init.*` theorems and allowing `O_SMT` only on `StateSpace.Inv` / `miniF2F.Algebra`), capped strictly at `B ∈ {16, 64, 256}` Lean kernel steps.
   - **Uniform Mask-Legal Random Tactic Search:** Samples uniformly from `session.logit_mask(...)` on Lean sessions.

### Evaluation & Reporting
- Pair every baseline directly against `9.71M` (`checkpoints/exp14b_v2_search_and_k4.json`) and `28.4M` (`checkpoints/exp15_scaling_and_search.json`) **Arm B (`BAN` Escalation)** at `B ∈ {16, 64, 256}` with 95% Wilson CIs, exact paired McNemar's tests, `steps-per-solve`, and wall-clock time.
- Save outcomes to `checkpoints/exp16_classical_baselines.json` and document in `docs/experiments/16_classical_baselines.md`.

---

## 7. ~10M Looped / Recurrent-Depth Transformer Ablation (Matching or Beating `28.4M` Plain at `~10M` Params)

- **Status:** Queued (post-Milestone 6 architecture ablation; zero spec/vocab changes required)
- **Trigger to revisit:** After [Experiment 15](experiments/15_scaling_sweep.md) (`3M → 9.71M → 28.4M` parameter scaling), to test whether decoupling **serial reasoning depth** from **unique parameter count** via weight-tied recurrent layers captures `28.4M`'s compositional & search-ceiling gains without paying `28.4M`'s over-parameterization penalty on fixed corpora.
- **Motivation ([Experiment 15](experiments/15_scaling_sweep.md)):**
  - Experiment 15 revealed a sharp split between **data-to-parameter regularization** and **serial computational depth** on `data/joint_ab_v2/` (`18.60M` unique tokens):
    - **`9.71M` (`1.92` unique tokens/param) beat `28.4M` (`0.65` tokens/param) on greedy zero-shot transfer** (Lean `105` SFT `52/105` vs. `42/105`, `p = 0.0129`; Track-B OOD `130/180` vs. `120/180`, `p = 0.0020`; GRPO Track-A OOD `78` vs. `69`), because `28.4M` over-specialized onto training idioms (firing `LEARN` prematurely on `47/105` Lean theorems vs. `18/105`) while `val_loss` was nearly flat (`0.0190 → 0.0188`).
    - **Everywhere `28.4M` (`16l_384d`) *did* beat `9.71M` (`12l_256d`) pointed to deeper serial reasoning / wider hidden state**, not raw memorization: Track-A Disjoint Rung-1 `140` (`67.1% → 76.4%`, `p = 0.0023`), autonomous mid-branch `LEARN` solves (`3 → 10` SFT; `12` pure-`Init.*` under Arm B), Deep `k_fail = 4` anti-copying (`198/200 = 99.0%` and `197/200 = 98.5%`, `0/400` `repeat_wrong`), and `B = 256` Arm B search on Lean `105` (`58/105`, cracking `miniF2F.Algebra` `2/8`) and `ood_bithack_mask_compose` (`27/30` vs. `20/30`).
  - A **~10M looped / recurrent-depth transformer** (inspired by Universal Transformers, Giannou et al., Geiping et al. *Huginn*, and Saunshi et al. 2025) stays in the `~1.7–1.9` unique tokens/param regularization sweet spot via weight sharing while matching or exceeding `16l_384d`'s width (`d = 384`) and effective depth (`18–26` layers).

### Planned Architecture & Controlled Protocol

1. **Candidate `~10.7M` Recurrent-Depth Preset (`looped_1p_4r_1c_384d` in `python/tracett_lm/model.py`):**
   - `1` prelude `Plain` block + `4` weight-shared core `Plain` blocks looped `R` times + `1` coda `Plain` block at `d_model = 384, n_heads = 6, d_ff = 1024` (~`10.7M` unique params; `18` effective layers at `R = 4`, `26` at `R = 6`).
   - Add per-iteration input injection (`h_t <- rmsnorm(h_t + W_inj(x_0))` or simple residual adapter `x_0 + h_t`) and optional loop-step embedding so the recurrent core knows its iteration index without breaking packed-document masking or exact KV-cache parity (`max_diff < 1e-4` CPU unit test).
   - **KV-Cache Tradeoff Check:** Measure both per-iteration KV cache (exact, `effective_layers` KV entries) and shared-KV / last-loop-KV variants for rollout throughput (`ms/tok`) and VRAM on the 8 GB RTX 2070 SUPER.

2. **Matched SFT + GRPO + Adaptive Test-Time Depth Evaluation:**
   - **Stage-1 SFT:** Train on identical `data/joint_ab_v2/` (`4,608` steps, `seed = 42`, `block_size = 2048`), comparing fixed `R = 4` vs. randomized loop depth `R ∈ {2, 3, 4}` during training (to unlock test-time depth extrapolation to `R = 6` / `R = 8` on hard post-`BAN` and OOD turns).
   - **Stage-2 Multi-`BAN` Joint GRPO:** Run the identical `60`-step `joint_ab_ood` GRPO pass (`--forced-fail-prob 0.20 --max-forced-bans 4 --wit-policy latest_1`), noting whether `~10.7M` weights/optimizer states cut GRPO peak VRAM cleanly below `28.4M`'s `3.87 GB`.
   - **Head-to-Head Matrix (Paired vs. `9.71M` & `28.4M` Plain from Exp 14/14b/15):**
     * Greedy `k = 1` across Spec 9, Track-A ID `500` / Rung-1 `140` / OOD `180` / Deep `k_fail = 4` (`200`) / Souper `52`, and Track-B ID `500` / OOD `180` / `reach_k4` `100` / Lean `105` (strict `0`-axiom audit + live `LEARN` & `EVAL` rates).
     * **Inference-Time Depth Scaling (`R = 2 → 4 → 6 → 8`):** Test adaptive depth allocation (low `R` on clean turns, higher `R` on post-`BAN` / OOD turns) alongside compute-matched **Arm B (`BAN` Escalation)** at `B ∈ {16, 64, 256}` — comparing accuracy at matched *parameters* (`~10M`), matched *kernel steps* (`B`), and matched *wall-clock / FLOPs* (`ms/tok`).
   - *(Note: Pair with Section 3's corpus diversity upgrades — `cost == 0` identities, `Int` `O_SMT` algebra, richer multi-lemma proofs — if testing absolute ceiling lifts beyond the `data/joint_ab_v2/` corpus plateau.)*
