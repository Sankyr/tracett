# TraceTT — Research Backlog & Design Decisions

Append-only log of protocol, architecture, training, and benchmark ideas—recording both **resolved decisions** adopted across Milestones 5–6 and **active post-Milestone 6 backlog items** queued for future work.

> **Milestone Roadmaps:** See [`docs/handoffs/archive/MILESTONE5_HANDOFF.md`](handoffs/archive/MILESTONE5_HANDOFF.md) (Track-B Lean 4 `MetaM` backend, complete), [`docs/handoffs/archive/MILESTONE6_HANDOFF.md`](handoffs/archive/MILESTONE6_HANDOFF.md) (Joint RLVR, search, mid-branch `LEARN`/witness `EVAL`, & `3M→28M` scaling, complete), [`docs/handoffs/archive/MILESTONE7_HANDOFF.md`](handoffs/archive/MILESTONE7_HANDOFF.md) (Phases 7.1–7.4 + Exp 21b/21c complete), [`docs/handoffs/MILESTONE8_HANDOFF.md`](handoffs/MILESTONE8_HANDOFF.md) (**Active Next Milestone:** Frozen-`v11` Ceiling Push — Phases `8.1–8.4`), [`docs/handoffs/MILESTONE9_HANDOFF.md`](handoffs/MILESTONE9_HANDOFF.md) (Placeholder: `TraceTT v12` spec & beyond-`v11` extensions), and [`docs/REPORT.md`](REPORT.md) (unified Experiments `01`–`21c` technical report).
>
> **Milestone 7 (COMPLETE) → Milestone 8 (Queued, Frozen `v11`) Summary:**
> - **M7 Track A (`v3_self` Data Flywheel):** [§3](#3-self-improving-data-flywheel-for-10m28m-expert-iteration-longer-rl--corpus-scaling) *(done: Exp 20; §5.2 frontier distillation deferred)*
> - **M7 Track B (External Credibility Anchors):** [§5.1](#5-frontier--open-weight-llm-upper-bound-benchmark--kernel-verified-distillation-v3) *(done: Exp 17)* + [§6](#6-classical-enumerative--random-search-oracle-baselines-at-matched-budget-b--16-64-256) *(done: Exp 16)*
> - **M7 Track C (Looped Depth & `Arm D` Value-MCTS):** [§7](#7-learned-value-guided-tree-search-fixing-arm-c--ban-sharing-verifier-mcts) *(done: Exp 19)* + Looped core *(done: Exp 18, flagship in Exp 20–21c)*
> - **M7 Track D (Real-World Compiler & Zero-Axiom Kernel):** [§8](#8-real-world-compiler-integration--zero-axiom-proof-carrying-kernel-v10-systems-track) *(done: Exp 21 + Exp 21b/21c)*
> - **M8 Phases `8.1–8.4` (`MILESTONE8_HANDOFF.md`):** `8.1` Loop Probe + `DiscoLoop`/`InfiLoop` ([§8b.4–5](#8b-10m-looped--recurrent-depth-transformer-ablation-matching-or-beating-284m-plain-at-10m-params), [§9.2](#9-high-leverage-research-queue-20252026-papers-ranked-by-effort-to-payoff)) → `8.2` `Pass@k` + PBA RLVR ([§9.1](#9-high-leverage-research-queue-20252026-papers-ranked-by-effort-to-payoff)) → `8.3` `v4_self` Cliffs & Frozen Oracles ([§11](#11-closing-remaining-v11-native-synthesis-proof--oracle-gaps-zero-spec-changes), opt. [§9.3](#9-high-leverage-research-queue-20252026-papers-ranked-by-effort-to-payoff) / [§10](#10-optional-3m--28m-scaling-revisit-with-all-cumulative-upgrades-active-at-execution-time)) → `8.4` Sudoku-Extreme & Maze-Hard vs. `7M` TRM ([§4](#4-combinatorial-puzzle-benchmarks-sudoku-extreme--maze-hard-arxiv251004871--trm), promoted from Optional Phase 7.5)
> - **M9 Placeholder (`MILESTONE9_HANDOFF.md`):** `TraceTT v12` Spec & Beyond-`v11` Expressiveness ([§12](#12-expanding-real-world-coverage-via-v11-compatible-encodings-zero-spec-changes), [§13](#13-v12--v2-spec--kernel-extensions-v11-pain-points--beyond-v11-expressiveness))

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
   - **Pros:** Bounds witness context overhead to `O(1)` (~20 tokens total regardless of `k_fail`) instead of `O(k_fail)`; preserves the freshest counterexample right after `BACK`; requires **zero new vocab tokens**, **zero extra turns**, and only a small formatting policy in [`crates/tracett-core/src/runtime/machine.rs`](../crates/tracett-core/src/runtime/machine.rs).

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

## 3. Self-Improving Data Flywheel for `10M–28M` (Expert Iteration, Longer RL, & Corpus Scaling)

- **Status:** **Completed (`v3_self`, `10.87M` Looped)** in Milestone 7 Phase 7.3 ([Experiment 20](experiments/20_v3_flywheel_and_lemmas.md), `checkpoints/exp20_v3_flywheel_and_lemmas.json`).
  - **Key Results:** Closed all 4 originally targeted zero-support gaps (`cost == 0` Track-A identities, `Int` `O_SMT`, `4`-var `prop_logic`, `ite+fold`), built `data/joint_ab_v3_self/` (`60.53M` train tokens, `331` verified `0`-axiom frontier harvests, `zero_llm_distillation: true`), and ran `180`-step Multi-`BAN` GRPO with `dup_ban_penalty = 0.12` on `10.87M` Looped (`checkpoints/grpo_joint_ab_v3_self_looped_10m.pt`). Combined with Exp 21b/21c kernel/mask hardening & `per_loop` Track-A KV caching, this single `10.87M` checkpoint now reaches **`99.0%`** Track-A ID, **`90.0%`** Rung-1, **`168/180` (`93.3%`)** Track-A OOD, **`29–30/52`** Souper `52`, **`238/520` (`45.8%`)** implied Souper `520` hybrid, and **`80/105` (`76.2%`, `0` axioms)** Lean `105` (`+9` over Classical Rule BFS). *(Optional `3M`/`28M` retraining on `v3_self+` is tracked in [§10](#10-optional-3m--28m-scaling-revisit-with-all-cumulative-upgrades-active-at-execution-time); remaining v11-native `v4` gaps are tracked in [§11](#11-closing-remaining-v11-native-synthesis-proof--oracle-gaps-zero-spec-changes).)*
- **Trigger to revisit:** When optimizing local `9.71M–28.4M` models for maximum single-checkpoint accuracy across Track-A OOD `180`, Lean `105`, and Souper `52`.
- **Motivation ([Experiment 14](experiments/14_phase63_learn_eval_and_external_transfer.md), [Experiment 14b](experiments/14b_v2_search_and_k4.md), & [Experiment 15](experiments/15_scaling_sweep.md)):**
  - **Both `9.71M` and `28.4M` have wide greedy-to-search headroom** (and only ran `60` GRPO steps = `2,880` episodes):
    - **Track-A Frozen OOD `180`:** `9.71M` jumps `43.3% → 50.6%` (`91/180` Arm B), `28.4M` jumps `38.3% → 48.9%` (`88/180` Arm B; union **`103/180 = 57.2%`**).
    - **Lean 4 Extended `105` (`0` pure axioms):** `9.71M` jumps `45.7% → 54.3%` (`57/105` Arm B), and `28.4M` surges `+23` theorems from `35/105 → 58/105 (55.2%)` Arm B (`12` pure `LEARN` solves + first `2/8` `miniF2F.Algebra` solves; union **`64/105 = 61.0%`**).
    - **Souper `52`:** `19.2% → 23.1%` (`12/52` single model; union **`16/52 = 30.8%`**).
  - **Data-starvation diagnosis at `28.4M` (Experiment 15):** While `28.4M` set all-time records on Track-A ID (`98.6%`), Track-B ID (`96.2%`), Track-A Rung-1 SFT (`76.4%`, `p = 0.0023`), Deep `k_fail = 4` (`99.0%`, `0/400` repeated mistakes), and Lean `105` Arm B (`58/105`), its fixed `18.6M`-token corpus gave only **`0.65` unique tokens/param** (vs. `1.92` for `9.71M`), causing sharper SFT specialization and greedy `LEARN` over-triggering (`47` attempts on Lean `105`). Scaling the verified corpus from `18.6M → ~60–100M` tokens (`2–3+` tokens/param) is the highest-leverage lever for `28.4M`.

### Candidate High-Leverage Experiments (at `9.71M` and `28.4M`)

1. **Expert Iteration (STaR / ReST) & Corpus Scaling (`18.6M → 60–100M` tokens) *(Highest leverage, 100% pure from-scratch `v3_self`)***
   - Run Arm D / Arm B (`BAN` Escalation) and our own non-neural `python/tracett_lm/baselines/classical.py` solvers on disjoint curriculum/frontier generators (strictly excluding frozen eval/OOD/external benchmarks via `firewall.py`), harvest kernel-verified `QED` trajectories (especially `EVAL`-probing folds and zero-axiom mid-branch `LEARN` proofs), deduplicate/serialize in 3-zone format, and retrain `9.71M` / `~10.7M` / `28.4M` Stage-1 SFT + Stage-2 GRPO with zero LLM distillation.
2. **Longer Balanced Stage-2 GRPO (`150–250` steps)**
   - Extend beyond `60` steps with periodic retention replay on `ood_list_triple_concat_nil`-adjacent and `bithack`-adjacent ID/R1 families (plus multi-`BAN` `1–4` seeding) to convert `B = 256` search mass into `k = 1` greedy solves without regressing sibling families.
3. **Close Remaining Zero-Support Training Gaps (Domain-General, Zero Benchmark Contamination)**
   - **`cost == 0` Track-A identities (`Lt (cost ^0) N1`):** Seed trivial algebraic-cancellation synthesis specs returning `(c_var N0)` (directly unlocks the `souper_identity_algebra` `0/12` regime).
   - **Pure `Int` arithmetic `O_SMT` goals on Track B:** Seed quantifier-free/linear `Int` arithmetic goals dispatched to `O_SMT` (expands beyond the `2/8` `miniF2F.Algebra` solves unlocked by `28.4M` Arm B in Exp 15).
   - **Deeper propositional case splits (`4`-variable `prop_logic`) & `ite` + fold compositions:** Expand generator arity/composition depth slightly to cover `ood_prop_four_var_cases` (`0/30`) and `ood_relu_plus_fold` (`0/30`).

---

## 4. Combinatorial Puzzle Benchmarks: Sudoku-Extreme & Maze-Hard ([arXiv:2510.04871](https://arxiv.org/abs/2510.04871) / TRM)

- **Status:** Queued — **Milestone 8 Phase 8.4** ([`docs/handoffs/MILESTONE8_HANDOFF.md`](handoffs/MILESTONE8_HANDOFF.md), promoted from Optional Phase 7.5; zero spec/vocab changes required)
- **Trigger to revisit:** Standalone neural-reasoning architecture benchmark comparing TraceTT's explicit 3-zone symbolic backtracking (`STEP` / `FAIL` / `BACK` / `BAN`) + weight-tied Looped Depth against latent-recursive `~7M` TRM (`87.4%` Sudoku-Extreme, `85.3%` Maze-Hard) and matched Flat CoT — strictly zero `O_SMT` and zero classical CSP solver inside the agent (framing per Exp 16: neural architecture comparison, not competing with millisecond classical backtracking).
- **Key Guardrails from Prior Experiments (`Exp 02, 06–07, 13b, 18–21c`):**
  - *Prevent `O(turns)` Zone-2 `BAN` context blowup (`Exp 06/07`):* `wit_policy="latest_1"` bounds `WIT` to `O(1)`, not `BAN` tombstones themselves; keep incremental Sudoku/Maze `STEP` payloads ultra-compact (`<= 16–24` tokens, well under `BAN_TOKEN_BUDGET = 64`) so `50` dead-ends stay cleanly under `block_size = 2048` and Exact-`BAN` blocking stays 100% verbatim.
  - *Parameter-match `7M` TRM with a `~7M` Looped preset (optionally paired with `InfiLoop` `§9.2`):* Use `kv_cache_mode="per_loop"` (proven mandatory for long autoregressive `STEP` payloads by Exp 21c) and profile `per_loop` VRAM at `R = 6` on a `~2,000`-token Maze snapshot in Step 0.
  - *Proven RL/Search & Ablation Controls (`Exp 02/13b/19/20`):* Train with Sign-Aware Multi-`BAN` GRPO (`rolled_back_weight=0.0`, `dup_ban_penalty=0.12`, `post_ban_temperature`), use BCE-only `ProcessValueHead` (no `Transition-JEPA`) if running `Arm D`, and report `3-Zone (with Exact-BAN mask)` vs. `3-Zone (no Exact-BAN blocking)` vs. `Flat CoT` so learned 3-zone memory and kernel-enforced duplicate pruning are cleanly separated.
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

- **Status:**
  - **§5.1 (Local Open-Weight `Qwen 3.5` Benchmark): Completed** in Milestone 7 Phase 7.1 ([Experiment 17](experiments/17_llm_upper_bound.md), `checkpoints/exp17_llm_upper_bound.json`). On the exact same single RTX 2070 SUPER, `9.71M` TraceTT beat `927×`-larger `Qwen3.5-9B` across `Lean 105` (`49` greedy / `55` Arm B vs. `25/105`, `p <= 7.17e-4`), `Track-A OOD 60` (`25–31` vs. `0/60`, `p <= 5.96e-8`), `Track-B OOD 60` (`41` vs. `0/60`, `p = 9.10e-13`), and `Souper 52` (`9–12` vs. `4/52`) at `5×–48×` lower latency and `16×` less VRAM, with `3-Zone` beating `Flat-CoT` even on `9B` (`7/20` vs. `1/20` Lean, `p = 0.03125`, `1.23×` fewer prompt tokens). *(Optional future §5.1 follow-up: grammar-constrained `mask.rs` decoding for `Qwen3.5-9B` or benchmarking a frontier API model.)*
  - **§5.2 (Kernel-Verified Frontier Distillation / `v3_distill`): Dropped from Milestone 7 — Deferred to Revisit Later.**
- **Why §5.2 was dropped for Milestone 7 & trigger to revisit:**
  - Experiment 17 proved local `4B–9B` open-weight LLMs (`0/60` on Track-A/B OOD, `1–4/52` on Souper, `21–25/105` on Lean `105`, `0` live `EVAL`/`LEARN` calls) are too weak to serve as a useful teacher, while the few theorems `9B` uniquely solved (`5/8` `miniF2F.Algebra` via `O_SMT`, `And.left/right/comm`, `Iff.mpr`) are cleanly covered by Phase 7.3's procedural generators + non-neural `classical.py` bootstrapping without compromising TraceTT's **100% from-scratch, zero-LLM-distillation** claim.
  - **Revisit §5.2 only after `v3_self` saturates**, if evaluating a substantially stronger frontier API model (e.g., Claude / Gemini / GPT-class) or a grammar-constrained teacher as a standalone isolated comparison arm (`v3_distill`, never blended into `v3_self`).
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

- **Status:** **Completed** in Milestone 7 Phase 7.1 ([Experiment 16](experiments/16_classical_baselines.md), `checkpoints/exp16_classical_baselines.json`).
  - **Key Takeaways Carried Forward:** Uniform mask-legal random search scored `0/52` Souper, `0/180` Track-A OOD, `7/105` Lean `105`. Neural `9.71M` Arm B crushed Classical OE+CEGIS `10s` (`8.21M` ASTs) on compositional `Track-A OOD 180` (`91` vs. `55`, `p = 7.01e-5`) and solved `1/1` complex `c_let` (`Souper.cw.branchless_abs_bv32`, `0/1` classical), while Classical OE swept shallow `cost <= 2` `Souper 52` (`47/52` in `1.18s`) and Classical Rule BFS reached `71/105` (`33.5s`, `0` pure axioms) on `Lean 105` with `19` neural-only theorems (`90/105 = 85.7%` neuro-symbolic union). This motivates (a) using `classical.py` on disjoint train generators in Phase 7.3 `v3_self`, (b) stratifying Phase 7.4's `500+` real Souper benchmark toward `cost >= 3` / `c_let` targets, and (c) adding a 2-stage classical-first hybrid router in Phase 7.4.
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

## 7. Learned Value-Guided Tree Search (Fixing Arm C / `BAN`-Sharing Verifier MCTS)

- **Status:** **Completed** in Milestone 7 Phase 7.2 ([Experiment 19](experiments/19_value_ban_mcts.md), `checkpoints/exp19_value_ban_mcts.json`).
  - **Key Results & Follow-Up Scope:** `ProcessValueHead` (`66.7K`, BCE-only) + Stationary Multi-Restart `BAN`-PUCT (`Arm D`, `0/932,230` stale reads across `5,459` restarts) fixed `Arm C` on Track-A OOD (`90 vs. 83/180, p = 0.0391`) and Lean `105` (`54 vs. 49/105, p = 0.0625`, `1.61×` faster than Arm B), while proving frozen-backbone `Transition-JEPA` gave null OOD AUROC lift and latent pre-ranking hurt Track-A OOD (`p = 0.0391`, **dropped**). Because value-free `Arm B` + Exact-`BAN` blocking now reaches `80/105` Lean and `168/180` Track-A OOD (`Exp 21c`), reserve future `Arm D` revisits (using BCE-only `ProcessValueHead` + stagnation-triggered restarts, no `Transition-JEPA`) for high-branching-factor regimes like Optional Phase 7.5 puzzles.
- **Trigger to revisit:** When aiming to push test-time compute scaling past Arm B (`BAN` Escalation) or cut steps-to-solve on multi-step Lean proofs and deep Track-A syntheses.
- **Motivation ([Experiment 14b](experiments/14b_v2_search_and_k4.md) & [Experiment 15](experiments/15_scaling_sweep.md)):**
  - Across both `9.71M` and `28.4M`, **Arm C (`BFS-Tree`)** lagged **Arm B (`BAN` Escalation)** significantly on **Track-A OOD `180`** (`83` vs. `91`, `p = 0.0215` at `9.71M`) and collapsed sharply on **Lean `105`** (`49` vs. `57`, `p = 0.0215` at `9.71M`; **`38` vs. `58`, `p < 1e-5` at `28.4M`**).
  - **Root cause:** Arm C currently ranks frontier nodes by raw length-normalized sequence log-probability (`sum_lp / tok_cnt`) and isolates sibling branches from each other. Syntactically high-probability dead ends (such as repeated `IND`/`LEARN` loops that fail unification) starve lower-probability winning proofs, and unlike Arm B, dead sibling attempts do not propagate `BAN` tombstones across the tree.

### Planned Architecture & Search Protocol
1. **Shared-Backbone Process Value Head (`V(snapshot) → [0, 1]`):**
   - Attach a tiny scalar value head (`d_model → 1`, `< 0.01%` extra params) to the frozen/jointly-tuned `Plain` transformer predicting the probability of reaching kernel-verified `QED` from any `<Z1><Z2><Z3>` snapshot (trained directly on verifier outcomes from GRPO rollouts and search trees with binary cross-entropy).
2. **`BAN`-Sharing Verifier PUCT / MCTS (`Arm D`):**
   - Combine policy priors, learned `V(snapshot)` backups, and **cross-branch Zone-2 `BAN` tombstone sharing** (so when one tree branch hits a verified `FAIL E_TEST` / `FAIL E_CONF` / `FAIL E_UNIF`, its compact `BAN` tombstone can prune or condition sibling expansions under `wit_policy="latest_1"`).
   - *(Optional v2 protocol check)* Evaluate whether allocating 1–2 of the 4 spare vocab slots (`252..255`) for explicit subgoal-plan / scratchpad markers further improves value calibration on multi-lemma Lean proofs.
3. **Evaluation:**
   - Benchmark `Arm D` head-to-head against Arm A (`Best-of-N`), Arm B (`BAN` Escalation), and Arm C (`BFS-Tree`) at matched `B ∈ {16, 64, 256}` on `Track-A OOD 180`, `Lean 105`, and `Souper 52` (paired McNemar's tests, `avg_steps_solved`, peak VRAM, and wall-clock latency).

---

## 8. Real-World Compiler Integration & Zero-Axiom Proof-Carrying Kernel (`v1.0` Systems Track)

- **Status:** **Completed** in Milestone 7 Phase 7.4 ([Experiment 21](experiments/21_v1_systems_and_zero_axiom.md), `checkpoints/exp21_v1_systems_and_zero_axiom.json`).
  - **Key Results:** Direct Souper `.opt` / LLVM IR bridge ([`llvm_souper.py`](../python/tracett_lm/bridges/llvm_souper.py)) + `<100ms` classical-first hybrid router hit **`218/520` (`41.9%`, `p = 5.88e-6` vs. Classical `0.5s`, `218/218` independent Z3 verified, `21/21` Lean `bv_decide` LRAT certified)**; Track-B `O_SMT` (`OracleBridge.lean`) upgraded to native `omega`/`grind`/`bv_decide` certifying **`105/105`** Lean gold proofs and **`65/105`** `v3_self` Arm B solves (`8/8` `StateSpace.Inv`) with **`0` trusted external axioms** (`9/9` CLI verified); live `.lean` bridge ([`lean_io.py`](../python/tracett_lm/bridges/lean_io.py)) solved **`14/16` (`87.5%`)** cleanly in Stage 1 with **`14/14` (`100%`)** verified via `lean` CLI (`0` axioms). *(Optional follow-up: run Alive2/`opt` equivalence checks once installed locally, and extend `lean_io.py` premise indexing to broader `Std`/user repos.)*
- **Trigger to revisit:** When evolving TraceTT from a self-contained research testbed into a real-world compiler superoptimizer and zero-axiom proof-carrying verification engine.
- **Motivation:**
  - In `v1.0-alpha`, `O_SMT` operates in **tracked-axiom mode** (`libz3.so` is trusted without checking an LRAT/Alethe proof object inside the kernel), `Souper 52` consists of hand-transcribed LLVM/Hacker's Delight targets rather than live LLVM IR ingestion, and `Server.lean` intentionally runs zero-Mathlib over a closed stdlib.

### Planned Systems Milestones
1. **Direct LLVM IR / Souper `.opt` Frontend & Alive2 Validation:**
   - Parse real mined Souper `.opt` / LLVM IR bitvector DAGs directly into TraceTT Track-A `GOAL` specifications (handling bitwidths, `c_let` sharing, and explicit cost bounds) and emit verified LLVM rewrites double-checked with **Alive2** — scaling external compiler evaluation from `52` hand-encoded targets to `500+` real LLVM peepholes.
2. **Zero-Axiom Proof-Carrying `O_SMT` Certificates:**
   - Replace tracked-axiom `O_SMT` acceptance with checkable kernel certificates: on Track B, dispatch decidable BV / `Int` subgoals to Lean 4's native proof-producing tactics (`bv_decide` / `omega` / `grind`, zero `smtAxiom`); on Track A, integrate Alethe / DRAT / LRAT certificate checking so every `QED` across both tracks carries strictly **`0` trusted external axioms**.
3. **External Lean 4 Premise Retrieval (`Std` / Real Repositories):**
   - Extend `lean/TraceTT/Server.lean` with a lightweight premise-retrieval index over external Lean 4 libraries (`Init`/`Std`/user repos) that injects top-$k$ relevant declarations into Zone 1 (`LEARN L0..Lk`) while keeping the frozen 252-token syntax and persistent worker pool (`< 2 GB` RSS) intact.

---

## 8b. ~10M Looped / Recurrent-Depth Transformer Ablation (Matching or Beating `28.4M` Plain at `~10M` Params)

- **Status:** **Core Architecture Completed & Adopted as Flagship** in Milestone 7 Phase 7.2–7.4 ([Experiment 18](experiments/18_looped_depth_ablation.md), [Experiment 20](experiments/20_v3_flywheel_and_lemmas.md), `Exp 21b/21c`; `10.87M` `looped_1p_4r_1c_384d` beats `28.4M Plain` on every OOD/external suite at `1.84 GB` SFT VRAM). Sub-items **3 (Halting)**, **4 (Mechanistic Probe)**, and **5 (DiscoLoop)** remain queued below.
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

3. **Conditional Follow-On — Adaptive Halting Head (Turn-Level vs. Per-Token PonderNet/ACT):**
   - **Status:** Lower Priority / Gated Behind `InfiLoop` (`§9.2`) & `DiscoLoop` (item 5 below)
   - **Trigger to revisit:** **Exp 20** showed `grpo_v3_self_looped_10m` plateaued from `R = 4 → 6` (`63 → 63/105`) and dipped at `R = 8` (`62/105`, *latent overthinking*), while our zero-param heuristic (`R = 2` clean → `R = 6` post-`BAN`) already hits `80/105` Lean and `168/180` Track-A OOD (`Exp 21c`). Revisit learned halting only after `InfiLoop` / `DiscoLoop` unlock clean `R = 6 → 8 → 16` depth gains so adaptive allocation yields a real wall-clock Pareto win over `R = 2 → 6`.
   - **Why it may be beneficial in TraceTT:**
     * *Skewed token/turn difficulty:* Most tokens in a TraceTT command are deterministic syntax/types (many forced to a single legal token by `syntax/mask.rs`), while only a few decision points (command head, core `c_op`, constant, induction variable, hard turn-0 OOD specs) benefit from extra serial iterations (`R = 6, 8`).
     * *Beyond `BAN`-only heuristics:* Turn-level `BAN` escalation (`R_clean = 2, R_post_ban = 6/8`) cannot allocate extra depth on hard turn-0 OOD problems before the first failure.
   - **Staged Designs to Ablate (cheapest first):**
     1. *Zero-param convergence / `mask.rs` early exit (baseline before adding parameters):* Skip extra core loops on `mask.rs` forced-1-token steps, or halt once consecutive loop logit divergence $\mathrm{KL}(p^{(r)} \| p^{(r-1)}) < \epsilon$ (Huginn-style) or once the Experiment 19 Process Value Head `V(snapshot)` / turn-0 entropy indicates an easy vs. uncertain state.
     2. *Turn-level learned halting / depth-router head (`h_turn → R` or geometric halt prob):* Predicts loop count once per turn from the snapshot's final token representation (trained via PonderNet / RL compute-penalized reward), preserving exact `per_loop` KV-cache parity and clean GPU batching (`B = 16..64`).
     3. *Per-token learned halting head (PonderNet / ACT):* Requires `shared_last` KV caching (to avoid missing higher-loop KV entries for early-halted tokens). **Post-Exp 21b/21c verdict:** `shared_last` is lossless on short Track-B tactic commands (`Lean 105` `B=256`: exact `80/105` vs. `80/105` tie at `2.6×` less VRAM, `0.44` vs. `1.14 GB`), **but hurts long autoregressive Track-A BV/AST commands sharply** (`ta_ood_180` greedy `155 → 121`, `B=64` `161 → 150`, `p = 0.0347`; `Souper 520` `cost_ge3_bithacks_ite` `B=64` `77/120 → 42/120`, `+35/-0`, `p = 5.82e-11`, and `14%–20%` slower wall-clock!). Keep Track-A halting **turn-level** (item 2, preserving exact `per_loop` KV parity) unless replaced by TALA (§9.6); `shared_last` remains safe only for Track B or tight-VRAM regimes.

4. **Mechanistic Loop-Convergence & Fixed-Point Probe (`r = 1..8`, Zero Training):**
   - **Status:** Queued (fast eval-only diagnostic on `sft_joint_ab_v3_self_looped_10m.pt` & `grpo_joint_ab_v3_self_looped_10m.pt`)
   - **Motivation:** Experiment 18/20 showed `looped_1p_4r_1c_384d` gains from `R = 2 → 4` (`59 → 63/105` Lean) then plateaus/dips at `R = 6 → 8` (`63 → 62/105`), while **Exp 21c** revealed a sharp KV-cache asymmetry: `shared_last` is 100% lossless on short Track-B tactics (`80/105 == 80/105`) but drifts badly on long autoregressive Track-A `STEP` expressions (`77 → 42/120`, `p = 5.82e-11`). Probing both Track A and Track B across `r = 1..8` without retraining will directly localize *which* loop iteration introduces Track-A `shared_last` drift and `R = 8` latent overthinking—guiding `InfiLoop` (`§9.2`), `DiscoLoop` (item 5), and `TALA` (`§9.6`).
   - **Probe Protocol (CPU or <1 min GPU):**
     * Hook intermediate post-core hidden states $H^{(r)}$ and coda/LM-head readout distributions $p^{(r)}$ at every iteration $r \in \{1, \dots, 8\}$ on stratified slices: **(a) easy problems already solved at `R = 2`** vs. **(b) hard problems only unlocked at `R = 4, 6, 8`** (plus forced-1-token mask steps vs. free decision tokens like command head, `c_op`, constant, or `IND` binder).
     * Measure per-loop residual step norm $\|H^{(r)} - H^{(r-1)}\|_2 / \|H^{(r-1)}\|_2$, cosine similarity $\cos(H^{(r)}, H^{(r-1)})$, readout divergence $\mathrm{KL}(p^{(r)} \| p^{(r-1)})$, and masked `argmax` flip rate at each `r`.
     * **Diagnostic Payoff:** Directly separates fixed-point convergence (easy turns plateau near `r = 2` with $\Delta H \to 0$ while hard decision tokens keep shifting through `r = 6..8`) from oscillatory re-solving, and empirically calibrates the $\epsilon$ threshold for Item 3's zero-param $\mathrm{KL}(p^{(r)} \| p^{(r-1)}) < \epsilon$ early-exit halting rule.

5. **DiscoLoop — Dual Discrete-Embedding + Continuous Hidden-State Recurrence ([arXiv:2607.00341](https://arxiv.org/abs/2607.00341), Fu et al. 2026):**
   - **Status:** Queued (post-Phase 7.3 matched looped-backbone A/B ablation on `data/joint_ab_v3_self/`; zero spec/vocab changes required)
   - **Trigger to revisit:** Right after Phase 7.3 (`Experiment 20`) establishes the `v3_self` `10.87M` `looped_1p_4r_1c_384d` baseline (or alongside Item 4's `r = 1..8` mechanistic probe) to test whether eliminating inter-loop representational mismatch widens OOD multi-hop synthesis/proving gains and `R = 2 → 4 → 6 → 8` depth extrapolation.
   - **Motivation & TraceTT Structural Advantage:**
     * Fu et al. diagnose why standard looped transformers underperform OOD on multi-hop reasoning: intermediate hops are often decodable after loop $r$, but the continuous hidden vector carrying them is noisy and geometrically misaligned with the clean token-embedding manifold expected by loop $r+1$. DiscoLoop fixes this by injecting a soft decode-then-re-embed discrete channel alongside the continuous residual stream:
       $$\Phi(h) = \sum_{v=1}^{|V|} \mathrm{softmax}\!\left(\frac{W h}{\tau}\right)_v W[v], \qquad \tilde{H}^{(r)} = H^{(r)} + \alpha \odot \mathrm{RMSNorm}\!\big(\Phi(H^{(r)})\big)$$
     * **Unusually cheap in TraceTT (`|V| = 256`, `USED_VOCAB_SIZE = 252`):** Unlike 100k-vocab LLMs, `w_embed.weight` is only `(256, 384)` (`98K` floats), so $\Phi(H)$ at every loop boundary adds `< 1%` FLOPs and negligible VRAM while directly targeting discrete multi-hop symbolic hops (Track-A chained rewrites/folds, Track-B `$j` binder / Zone-1 `L0..L3` lemma routing).
   - **TraceTT-Specific Modifications (`python/tracett_lm/model/transformer.py` — `_run_core_iteration`):**
     * *Loop-agnostic gate $\alpha$ (preserves $R \in \{2, 4, 6, 8\}$ extrapolation):* Do **not** index $\alpha^{(r)}$ per loop step; use a shared vector gate $\alpha \in \mathbb{R}^{d}$ (small/zero init) or lightweight token-conditioned gate $\alpha(H) = \sigma(W_g\,\mathrm{RMSNorm}(H))$ so the model can snap to discrete symbols on routing/rewrite positions while staying continuous on arithmetic/planning positions at any $R \ge 2$.
     * *Embedding-scale & `final_norm` alignment:* Apply `final_norm` (or a dedicated `disco_in_norm`) before projecting against `w_embed.weight`, mask only `<PAD>` and the 4 spare IDs (`252..255`), and use a learnable log-temperature $\tau$ (init `1.0`). Also check `1p_4r_1c` vs. `1p_4r_0c` coda alignment if core hidden states drift from `lm_head`'s basis.
     * *Keep $\Phi(H)$ unmasked by `syntax/mask.rs`:* Intermediate loops on prompt/context tokens resolve internal latent symbols (ops, binders, hex nibbles) and must remain parallel across all positions during SFT; keeping $\Phi$ deterministic and token-wise preserves per-loop activation checkpointing (`~1.85 GB` train VRAM), `kv_cache_mode="shared_last"` (`~1.04 GB` eval VRAM at $R = 8$), and exact GRPO on-policy log-prob parity (`max_diff < 1e-4`).
   - **2-Stage Verification Protocol:**
     1. *Training-free mechanistic probe (extending Item 4):* Decode `lm_head(final_norm(H^(r)))` across $r = 1..8$ on `v2`/`v3_self` looped checkpoints on `Track-A OOD 180` & `Lean 105`, and test whether a small training-free $\Phi$ re-alignment shifts OOD logits/accuracy.
     2. *Matched 1-flag A/B ablation (`--use-discoloop`, `~1K` extra params):* Train matched `looped_1p_4r_1c_384d` SFT + multi-`BAN` GRPO on `data/joint_ab_v3_self/` and pair head-to-head via exact McNemar's tests against the standard `v3_self` looped baseline on `Track-A OOD 180`, `Souper 52`, `Lean 105` (`0` pure axioms), and `R = 2 → 4 → 6 → 8` extrapolation.

---

## 9. High-Leverage Research Queue (2025–2026 Papers, Ranked by Effort-to-Payoff)

- **Status:** Queued — **Milestone 8 Phases `8.1–8.3`** ([`docs/handoffs/MILESTONE8_HANDOFF.md`](handoffs/MILESTONE8_HANDOFF.md); targeting TraceTT's empirically diagnosed bottlenecks; zero spec/vocab changes required; ordered strictly from highest effort-to-payoff downward). *(See also **DiscoLoop**, [arXiv:2607.00341](https://arxiv.org/abs/2607.00341), in Looped §5 above.)*

1. **`Pass@k` GRPO Advantage ([arXiv:2508.10751](https://arxiv.org/abs/2508.10751)) + Per-Problem Base Anchoring / PBA ([arXiv:2607.20543](https://arxiv.org/abs/2607.20543)) *(Highest leverage — ~30 lines in `train/rollouts.py` & `train/grpo.py`)***
   - **Core ideas:**
     * *Pass@k Training* (`arXiv:2508.10751`): Replaces standard Pass@1 group advantage in GRPO with an exact closed-form analytical `Pass@k` advantage function, preserving multi-sample exploration while transferring exploration gains back into higher `Pass@1`.
     * *When RLVR Shrinks the Reasoning Boundary* (`arXiv:2607.20543`, Zhou 2026): Diagnoses *Pass@k inversion* (RLVR lifts `Pass@1` while erasing rare correct modes on low-density "boundary prompts" that get all-zero rewards in finite `G`-rollout groups) and fixes it with **Per-Problem Base Anchoring (PBA)** — tightening KL anchoring back to the frozen SFT `ref_model` specifically on low-evidence boundary prompts while sharpening high-evidence prompts.
   - **TraceTT fit:** With `Exp 21b`'s `mask.rs` Exact-`BAN` prefix-trie blocking already eliminating `87%–100%` of inference `dup_ban` loops (`tb_id_500: 49→0`, `ta_ood_180: 17→0`, `lean_105: 133→13`), `Pass@k` + PBA now cleanly targets its core strength: preventing RLVR mode collapse / `B = 256` boundary shrinkage (`ood_list_triple_concat_nil`, multi-sample search diversity) using our existing `G = 16` rollout groups and loaded `ref_model`.

2. **InfiLoop — Loop-Native Attention Residuals ([arXiv:2610.11570](https://arxiv.org/abs/2610.11570), Li et al., 2026) *(Pairs with DiscoLoop `arXiv:2607.00341` in `model/transformer.py`)***
   - **Core idea:** Diagnoses *"latent overthinking"* in looped transformers where noisy state updates at high loop counts overwrite earlier correct intermediate deductions. Replaces last-state recurrence with a constant-memory loop-native attention residual (content-based weighting + learned temporal decay) that scales stably to deep test-time iteration counts (with strong gains on **Sudoku-Extreme**).
   - **TraceTT fit:** Drop-in upgrade to `loop_inj_proj` inside `_run_core_iteration` (`python/tracett_lm/model/transformer.py`), targeting clean `R = 2 → 4 → 6 → 8 → 16` depth extrapolation on hard OOD synthesis/proofs and Optional Phase 7.5's Sudoku-Extreme / Maze-Hard benchmark vs. `7M` TRM.

3. **STP — Self-Play Theorem Proving with Iterative Conjecturing & Proving ([arXiv:2502.00212](https://arxiv.org/abs/2502.00212), Dong & Ma, 2025) *(Next-gen `v4` pure from-scratch curriculum)***
   - **Core idea:** Pairs a neural **Conjecturer** with a **Prover** in Lean 4 self-play, training the Conjecturer to generate novel theorem statements calibrated to be *"barely provable"* (`0 < pass_rate < 1`) by the current Prover.
   - **TraceTT fit:** Natural post-`v3_self` evolution beyond hand-written procedural templates in `curricula.py`: run the same `10.87M` model under a `GOAL`-generation prefix mask to propose novel Lean theorems and Track-A BV specs calibrated to our AZR frontier condition (`0 < pass_rate < 1`), verified with strict `0` pure axioms into `VerifiedLemmaBank` — maintaining 100% pure from-scratch, zero-LLM-distillation hygiene.

4. **Context-Folding / FoldGRPO Dense Process Rewards ([arXiv:2510.11967](https://arxiv.org/abs/2510.11967), Sun et al., 2025) *(Process-reward shaping for 3-Zone cuts & `LEARN`)***
   - **Core idea:** Trains agents to branch into localized sub-trajectories and *"fold"* them into compact summaries via **FoldGRPO** (dense token/step-level process rewards specifically rewarding productive branch-and-fold decisions).
   - **TraceTT fit:** Agentic twin of TraceTT's `<Z1><Z2><Z3>` working memory (`STEP @0 := ?1` local cuts, mid-branch `LEARN` helper lemmas, and early `BACK` truncation). Dense FoldGRPO-style process rewards can teach the policy *when* to open a cut, *when* to factor out a lemma, and *when* to `BACK` early rather than thrashing — with zero vocab changes.

5. **BFS-Prover Compiler-Error DPO ([arXiv:2502.03438](https://arxiv.org/abs/2502.03438), Xin et al., 2025) *(Lightweight preference sharpening for `Arm B` / `Arm D`)***
   - **Core idea:** Pairs simple best-first tree search with **Direct Preference Optimization (DPO)** over Lean compiler-error feedback pairs and length normalization for deep proofs.
   - **TraceTT fit:** Complements `Exp 19` (`Arm B` vs. `Arm D`): construct exact `(winner_cmd, kernel_rejected_cmd)` DPO pairs directly from logged `FAIL E_UNIF` / `FAIL E_TYPE` / `FAIL E_CONF` rollouts to sharpen single-step policy priors and search ranking at negligible GPU cost.

6. **TALA — Token-Anchored Latent Attention for Looped KV Caches ([arXiv:2611.39694](https://arxiv.org/abs/2611.39694), 2026) *(Exact compressed KV cache for deep `R >= 8` / `4096`-token context)***
   - **Core idea:** Replaces per-loop KV caches with a single shared token-derived base latent across all layers/recursions plus compact stage-specific delta latents (`~12×` KV compression while matching or beating vanilla looped transformers).
   - **TraceTT fit *(Verdict Locked by Exp 21c, `checkpoints/exp21c_kv_cache_arm_b_audit.json`)*:** Paired `per_loop` vs. `shared_last` Arm B (`R = 2→6`) auditing confirmed a sharp track asymmetry:
     * **Track B (Lean 4):** `shared_last` is **100% lossless** (`Lean 105` `B=256`: `80/105` vs. `80/105`, `+0/-0`, `p = 1.0`, `0` axioms across all `80` solves, `+11` over `Exp 20`, `+9` over Classical Rule BFS) while cutting VRAM `2.6×` (`0.44` vs. `1.14 GB`).
     * **Track A (BV/AST synthesis):** `per_loop` decisively beats `shared_last` while running `14%–20%` *faster* (due to earlier solves): `ta_ood_180` greedy `155` vs. `121`, `B=64` `161` vs. `150` (`p = 0.0347`), `B=256` new record `168/180 (93.3%)` (`0.61 GB`); `Souper 52` `B=64` `28` vs. `26` (`B=256` tie `29` vs. `30/52`, `p = 1.0`); and **`Souper 520` `cost_ge3_bithacks_ite` `B=64` `77/120 (64.2%)` vs. `42/120 (35.0%)` (`+35/-0`, `p = 5.82e-11`; `B=16`: `91` vs. `39/320`, `p = 4.44e-16`, lifting implied hybrid Souper 520 to `238/520 = 45.8%`)**.
     * **Policy:** Default to `per_loop` on Track A (`0.61–2.97 GB` at `R = 2→6`) and `shared_last` on Track B (`0.44 GB`), and adopt TALA if future Track-A scaling pushes `R >= 8` or `max_seq_len = 4096` on 8 GB VRAM.

---

## 10. Optional `3M` & `28M` Scaling Revisit (With All Cumulative Upgrades Active at Execution Time)

- **Status:** Optional / Opportunistic (no explicit trigger — run whenever spare GPU cycles are available)
- **Motivation ([Experiment 15](experiments/15_scaling_sweep.md), [Experiment 15b](experiments/15b_failure_audit_and_mask_hardening.md), & [Experiment 20](experiments/20_v3_flywheel_and_lemmas.md)):**
  - Since Experiment 15's original `3M → 9.71M → 28.4M` Plain scaling sweep (`18.6M`-token `v2` corpus, pre-hardening `mask.rs`, `60`-step GRPO), our mid-size `~10M` flagship has accumulated major orthogonal upgrades (e.g., `60.53M+`-token `v3_self` verified flywheel, `Exp 15b` + `Exp 21b` hardened `mask.rs` with Exact-`BAN` blocking, sound `TRY` elaborator + updated direct-recovery `track_b.py` traces, `wit_policy="latest_1"`, weight-tied recurrent depth with exact `per_loop` KV caching, and `180`-step Multi-`BAN` GRPO with `dup_ban_penalty = 0.12`), and future phases/backlog items may add further architecture, RL, corpus, and search improvements.
  - Neither the **`~3M`** ultra-compact edge tier nor the **`~28M`** large tier has been retrained on this upgraded stack—and once the verified corpus exceeds `60M+` tokens (`>= 2.1` unique train tokens/param at `28M`), the `28M` tier finally escapes Experiment 15's `0.65` tok/param data wall.
- **Planned Runs (whenever executed):**
  - Train fresh matched **`~3M`** and **`~28M`** checkpoints (Plain and/or Looped, incorporating **every** data, kernel/mask, architecture, RL objective, and search upgrade that has landed in `main` as of execution time—such as the latest verified corpus, any adopted §7/§9 architecture/RL/KV upgrades like DiscoLoop, InfiLoop, Pass@k+PBA, or zero-axiom bridges).
  - Re-run the full `~3M → ~10M → ~28M` head-to-head scaling matrix across all frozen ID, OOD, external (`Lean 105`, `Souper 52` / real LLVM IR), and compute-matched search benchmarks to measure (a) the true edge ceiling of a `3M` solver with the full modern stack, and (b) whether `28M` pulls cleanly ahead of the `~10M` flagship once data-starvation and earlier bottlenecks are gone.

---

## 11. Closing Remaining v11-Native Synthesis, Proof, & Oracle Gaps (Zero Spec Changes)

- **Status:** Queued — **Milestone 8 Phase 8.3** ([`docs/handoffs/MILESTONE8_HANDOFF.md`](handoffs/MILESTONE8_HANDOFF.md); 100% representable in frozen [`docs/tracett_v11_spec.md`](tracett_v11_spec.md))
- **Motivation ([Experiment 20](experiments/20_v3_flywheel_and_lemmas.md), [Experiment 21](experiments/21_v1_systems_and_zero_axiom.md), Exp 21b, & Exp 21c):**
  - After Exp 21b + Exp 21c's zero-retraining kernel/mask hardening and paired `per_loop` KV-cache audit pushed `grpo_joint_ab_v3_self_looped_10m.pt` to **`80/105` (`76.2%`, `0` axioms; `+9` above Classical BFS)** on `Lean 105` (`B=256`), **`168/180` (`93.3%`)** on `Track-A OOD 180` (`0 dup_ban`, `0.02% E_TERM`), **`29–30/52`** on `Souper 52`, and **`77/120` (`64.2%`, `+35/-0, p = 5.82e-11` vs. `shared_last`)** on `Souper 520` `cost_ge3_bithacks_ite` (implied hybrid **`238/520 = 45.8%`**), the remaining v11-native gaps are sharply isolated: **`0/100`** on `cross_width_zext_sext_trunc` and **`20/100` (flat `B=16→64`)** on `c_let_dag_sharing` (Track A), plus **`25/105`** unsolved on `Lean 105` where **19/25 (`76%`)** sit in `Init.Core.Prop` (`9/28`) alongside `5` `Init.Data.List` (`18/23`) and `1` `Init.Data.Nat` (`23/24`) theorem (`Bool 10/10`, `Int 4/4`, `StateSpace.Inv 8/8`, `miniF2F.Algebra 8/8`). Closing these requires targeted disjoint data/flywheel coverage (retrained against the sound `Exp 21b` `TRY` elaborator) and wiring the remaining v11-frozen oracle certifiers—not changing the spec.

### Planned Items

1. **Compound Cross-Width Cast Folds (`0/100`), Multi-Use `c_let` DAG Sharing (`20/100` Flat `B=16→64`), & Remaining 2-Arg Souper Gaps (`22–23/52`):**
   - Expand disjoint Track-A procedural generators and verified `classical.py` / `Arm B` (`per_loop`) harvesting (strictly firewalled from `SOUPER_TRANSFER_BENCHMARK` and Exp 21's `520`-target suite) focused squarely on the two Exp 21c-confirmed zero/flat-scaling data bottlenecks (note: `cost_ge3_bithacks_ite` already reaches `77/120 = 64.2%` and `ood_relu_plus_fold` hits `30/30` under `per_loop`):
     * **Multi-step cross-width `zext` / `sext` / `trunc` (`extract`) / `concat` + constant-fold & shift/mask chains (`0/100` in both `per_loop` & `shared_last`):** `i8`/`i16`/`i32`/`i64` compound cast chains, `concat 0 (extract 7 0 x) → x & 0x00FF` byte-masking, and single-slot `STEP @0 → TRY ?0` discipline on multi-op `concat+extract` specs like `spec_6_8` so `modular_cut`'s `STEP @1` reflex doesn't fire prematurely,
     * **Deeper shared-subexpression `c_let` DAGs (`20/100`, flat `B=16→64`):** Multi-use common subexpression factoring and chained `c_let` reuse across 2–3 arguments,
     * **Remaining 2-arg Souper `52` & `ood_bithack_mask_compose` (`22/30`) tail:** Double-shift composition (`EVAL (add s1 s2)`), mixed-op 64-bit constant selection, and 2-arg Hacker's Delight identities (`(x | y) - (x & y) = x ^ y`, `isolate_lsb`, masked consensus/carry, branchless `min`/`max`/saturating idioms).
2. **`Init.Core.Prop` (`9/28` — `76%` of Remaining Lean `105` Misses) & `Init.Data.List` (`18/23`) Tail (`25/105` Unsolved at `B=256`):**
   - With `Bool` (`10/10`), `Int` (`4/4`), `StateSpace.Inv` (`8/8`), `miniF2F.Algebra` (`8/8`), and `Nat` (`23/24`) effectively saturated at `0` axioms post-Exp 21c, target Track-B generators and sound-elaborator SFT/GRPO refresh tightly on the remaining two bottlenecks:
     * **Sound-elaborator direct post-`FAIL E_TYPE` recovery & multi-case prop algebra (`Init.Core.Prop` `9/28`, `prop_logic` `92/125`, `spec_6_2`):** Retrain/GRPO against Exp 21b's strict `TRY` elaborator (and updated `track_b.py` traces) so `Or`/`And`/`Iff` policies switch directly to `IND` / the alternate constructor after immediate `FAIL E_TYPE` instead of over-rolling-back `BACK` onto `INTRO`, plus `Iff` constructor proofs (`pair (lam ...) (lam ...)`), `Or.assoc`/`And.assoc`, De Morgan, `em`, and nested `Or` splitting in `prop_4var`,
     * **Remaining `Init.Data.List` (`5/23`) & `1` `Init.Data.Nat` theorem (`23/24`):** 0-binder / higher-order `refl` goals (`List.length_nil`, `List.map_nil`), post-`IND` generalized `Eq`-contradiction discrimination (`IND $h_eq` inside `cons` branches for `triple_concat_nil`), and multi-lemma inductive chains (`List.reverse_reverse`, `Nat.mul_comm`/`mul_assoc`). *(Harder nonlinear/polynomial `miniF2F` problems beyond the solved `8/8` slice remain valid future targets.)*
3. **Proof-Producing `O_LIA`, `O_RING`, `O_SAT`, & `O_SIMP` Certifiers (Tokens Already Frozen in v11):**
   - Wire the remaining v11-frozen oracle tokens to proof-producing Lean 4 / Rust certifiers (`omega` for `O_LIA`, `ring` for `O_RING`, `bv_decide`/LRAT for `O_SAT`, bounded `simp` for `O_SIMP`) so decidable algebraic and propositional subgoals close in 1 kernel step with strictly **`0` trusted external axioms**.
   - *(Cross-reference [§8](#8-real-world-compiler-integration--zero-axiom-proof-carrying-kernel-v10-systems-track) / Phase 7.4 for direct LLVM IR / Souper `.opt` + Alive2 ingestion, raw `.lean` file I/O bridges, and zero-axiom proof-carrying `O_SMT`.)*
4. **Runtime Exact-`BAN` Prefix-Trie Duplicate Blocking & Remaining Lean `mask.rs` Guards *(Completed — Exp 21b)*:**
   - Implemented in `crates/tracett-core/src/syntax/mask.rs` + `crates/tracett-core/src/runtime/machine.rs` alongside strict `verifyExprType` + `Lean.Meta.check` on `TRY`/`LEARN` in `lean/TraceTT/{Elaborate,Tactics}.lean` (`checkpoints/exp21b_kernel_and_mask_fixes.json`):
     * **Exact-`BAN` prefix-trie duplicate blocking** over active Zone-2/Zone-3 `BAN` tombstones (`STEP @k`, `TRY ?h`, tactic `BAN`s) with a guaranteed non-empty mask fallback.
     * **Gated `Token::Eval` off on `BackendKind::Lean`** + gated position-0 dead-end opcodes (`FOCUS` with `0` untouched siblings, `IND` with `0` ctx vars, `UNFOLD` with `0` lemmas/slots).
     * **Zero-retraining Exp 21b impact on `grpo_joint_ab_v3_self_looped_10m.pt` (`per_loop`, `R=4` greedy `k=1`):** lifted **`Lean Extended 105` from `63/105 (60.0%) → 74/105 (70.5%)` (`+10.48 pp`, `+14/-3`, exact paired McNemar `p = 0.01273`, `0` tracked axioms across all `74` solves; `miniF2F.Algebra 1→8/8`, `Init.Data.Nat 15→21/24`, `Init.Data.Bool 8→9/10`, `dup_ban 133→13`)**, lifted `Track-A Frozen OOD 180` (`154→155/180`, `dup_ban 17→0`, `0.00% E_TERM`), held `Souper 52` (`21/52`, `dup_ban 23→3`), and drove `tb_id_500` `dup_ban` to `0` (`49→0`). *(Remaining optional follow-up: gate `IND $k` off when `$k` has a non-inductive type such as `Int` or `Prop`, and retrain/GRPO against the sound `TRY` elaborator so `Or`/`And`/`Iff` policies react directly to immediate `FAIL E_TYPE` without relying on the old late-`QED` `BACK` path.)*

---

## 12. Expanding Real-World Coverage via v11-Compatible Encodings (Zero Spec Changes)

- **Status:** Queued (encoding helpers, synthetic generators, and training coverage; zero changes to frozen [`docs/tracett_v11_spec.md`](tracett_v11_spec.md))
- **Motivation:** Several real-world compiler and verification patterns are not first-class primitives in v11, yet can be represented cleanly today inside v11's type system (`(sig A B)` products up to scalar leaf arity `<= 64`, arbitrary `(BV w)` for `1 <= w <= 4096`, `Nat` structural `elim`, and `StepRel`/`Reach`/`Inv`).

### Planned Encoding Tracks

1. **LLVM `nsw` / `nuw` Overflow Preconditions & `poison` / `undef` Value-Flag Semantics:**
   - Encode LLVM `nsw` / `nuw` no-wrap assumptions directly as Track-A preconditions (`(-> (Not <overflow_pred>) ...)`), and encode `poison` / `undef` propagation via non-dependent product pairs `(sig BVw Bool)` (already flattened and supported in both `Code` and `O_SMT` up to `arity <= 64`).
   - Add encoder/decoder helpers alongside Phase 7.4's LLVM/Souper bridge plus disjoint Track-A training generators so real LLVM InstCombine / Alive2 rewrites with `nsw`/`nuw`/poison semantics train and verify cleanly inside v11.
2. **Object-Layer Loops & General Algorithms via Fuel-Indexed `Nat` `elim` Recursion:**
   - Represent bounded iterative algorithms, loops, and transition loops in the v11 object layer via fuel-indexed structural recursion `f : (-> Nat (-> A B))` using `elim` (paired with `StepRel` / `Reach` / `Inv` for invariant/reachability obligations).
   - Build disjoint generators for loop-invariant preservation, fuel-monotone refinement, and verified iterative algorithm kernels.
3. **Encoded Length-Indexed Vectors, Finite Structs/Enums, & Non-Standard Bitwidths `(BV w)`:**
   - **Pre-v2 Length-Indexed `Vec`:** Encode length-indexed vectors as `(sig (List A) (Eq _ (len ^0) n))` with reusable `LEARN` lemmas for length-preserving `cons`/`append`/`map`.
   - **Finite Structs, Records, & Enums:** Encode product records and finite sum/enum tags using nested `(sig ...)`, `Bool`/`BV`/`Nat` discriminants, and `LEARN` accessors/constructors.
   - **Non-Standard Compiler/Hardware Bitwidths `(BV w)` (`1 <= w <= 4096`):** Extend Track-A generators, `O_FUZZ`, and `O_SMT` training beyond `BV8`/`BV16`/`BV32`/`BV64` to arbitrary LLVM/hardware widths (e.g., `i1`, `i3`, `i7`, `i12`, `i24`, `i48`, `i128`, `i256`), which are already legal in v11 via `(BV <hex>)`.

---

## 13. v12 / v2 Spec & Kernel Extensions (v11 Pain Points & Beyond-v11 Expressiveness)

- **Status:** Future Spec Track — **Milestone 9 Placeholder** ([`docs/handoffs/MILESTONE9_HANDOFF.md`](handoffs/MILESTONE9_HANDOFF.md); requires a new `v12`/`v2` specification, vocab/mask update, and kernel/Lean backend revision; **never** mutate frozen [`docs/tracett_v11_spec.md`](tracett_v11_spec.md))
- **Motivation:** Consolidates both (A) the concrete **v11 protocol, context, indexing, and mask pain points** surfaced empirically across Experiments `01–21c`, and (B) the real-world **language and domain expressiveness extensions** genuinely unrepresentable or deliberately excluded in v11—leveraging v11's 4 reserved spare byte slots (`252..255`) and a follow-on v12/v2 vocabulary revision.

### A. Protocol, Context, Indexing, & Mask Ergonomics (v11 Empirical Pain Points)

1. **Compact Type-Only Zone-1/2 Lemma Headers (`LEARN_SIG` / Proof-Elided Verified Imports) *(#1 Highest-Leverage v12 Item)*:**
   - *Diagnosis ([Experiment 15](experiments/15_scaling_sweep.md), [Experiment 20](experiments/20_v3_flywheel_and_lemmas.md), [Experiment 21](experiments/21_v1_systems_and_zero_axiom.md)):* In v11, every `LEARN Lk : <Prop> := <proof_term>` keeps the entire `80–150`-token raw lambda/eliminator proof term in Zone 1/Zone 2 forever, even though downstream tactics (`RW (Lk ...)`, `TRY`) only need the signature `Lk : <Prop>`. Unconditionally pre-loading 4 retrieved `VerifiedLemmaBank` lemmas (`~400–500` extra Zone-1 tokens) crashed `10.87M` `Lean 105` greedy accuracy from **`63/105 (60.0%) → 23/105 (21.9%)`** (`+0/-40`, `p < 1e-12`), forced fallback-only Stage-2 retrieval in `lean_io.py` (`Exp 21`), and forced raising `max_cmd_tokens` from `96 → 140`.
   - *v12 Extension:* Once kernel-verified, elide the proof body from the model snapshot (`LEMMA Lk : <type>`, ~15–25 tokens, referencing a hash-verified internal kernel proof store) while preserving strict `0`-axiom soundness.
2. **Canonical Recency-Bounded `WIT` (`WitPolicy::Latest(1)`) & Delta Context Rendering in Zone 3:**
   - *Diagnosis ([Experiment 06](experiments/06_matched_3zone_vs_flat_cot.md), [Experiment 07](experiments/07_grpo_no_wit_ablation.md), [Experiment 09](experiments/09_track_b_sft_and_wit_ablation.md)):* v11 defaults to retaining `WIT [...]` on *every* Zone-2 `BAN` (`O(k_fail)` high-entropy hex growth), which degraded `modular_cut` at `k_fail = 4` (`82%` vs. `100%`, `p = 0.0039`), added `+101` tokens and cut throughput `-40%` at `k_fail = 6`, and forced adopting out-of-spec `WitPolicy::Latest(1)` as the default from Milestone 5 onward. Similarly, Track-B `TRY`/`IND` replies reprint the entire local context `[$0 : ...; ... $11 : ...]` on every Zone-3 turn, bloating multi-branch Lean snapshots.
   - *v12 Extension:* Make `WitPolicy::Latest(1)` part of the canonical Zone-2 transition rule and render the full local context only on the *current* focused goal (compact deltas on earlier Zone-3 turns).
3. **Unified Binder Indexing (`^k` / `$j` / `c_var Nk`) & Wider Direct `?h`/`$j` Tables:**
   - *Diagnosis ([Experiment 15b](experiments/15b_failure_audit_and_mask_hardening.md), [Experiment 17](experiments/17_llm_upper_bound.md), [Experiment 20](experiments/20_v3_flywheel_and_lemmas.md)):* A single v11 session juggles three distinct binder-numbering schemes—reverse De Bruijn `^0..^7` inside `lam`/`pi`, forward context indices `$0..$15` after `INTRO`/`IND`, and `c_var N0..` inside `Code` `c_let`—plus a harsh `?0..?15 → ?+<10>` overflow cliff. This drove systematic off-by-one post-`IND` `$j` errors (`cons_inj_head` in `Exp 15b`), `21%–42%` `E_TERM` on `Qwen3.5-9B` (`Exp 17`), and `?16` overflow friction on 5-var `prop_logic` goals (`Exp 20`).
   - *v12 Extension:* Unify binder indexing across object terms and `Code` `c_let` where practical and widen direct `?h`/`$j` address tables (e.g., `0..31`) to avoid overflow sigils on realistic multi-branch proofs.
4. **Formalizing Semantic Mask Invariants in the v12 Spec:**
   - *Diagnosis ([Experiment 15b](experiments/15b_failure_audit_and_mask_hardening.md), [Experiment 20](experiments/20_v3_flywheel_and_lemmas.md)):* v11's purely syntactic LL(2) mask spec left critical semantic invariants unspecified, initially allowing `BACK` with no active rollback mark (`FAIL E_TERM` loops), Track-A `c_op`/`bv` tokens bleeding into Lean 4 sessions (causing `28.4M` greedy `Lean 105` to drop `47 → 34/105`, `p = 0.00235`), and unbounded `<FFFFFF...>` hex literals up to `1,024` digits inside `(bv BV32 <...>)`.
   - *v12 Extension:* Formally codify `Exp 15b`'s active-mark `BACK` gating, backend-aware opcode gating, width-bounded BV hex caps, and `Exp 21b`'s Lean `EVAL` / pos-0 dead-end gating + exact-`BAN` duplicate blocking (already implemented and verified in v11 runtime in [§11.4](#11-closing-remaining-v11-native-synthesis-proof--oracle-gaps-zero-spec-changes)) as normative mask requirements in the v12 specification.
5. **Multi-Binder `INTROS` & Tactic-Proved `LEMMA` Subgoals:**
   - *Diagnosis ([Experiment 14](experiments/14_phase63_learn_eval_and_external_transfer.md), [Experiment 15](experiments/15_scaling_sweep.md), [Experiment 20](experiments/20_v3_flywheel_and_lemmas.md)):* Peeling 6–10 binders on Track B burns 6–10 full LLM decode + Lean IPC turns of `INTRO`, consuming half of a `B = 16` search budget before the first real proof step. Likewise, mid-branch `LEARN` forces one-shot synthesis of raw, fully-elaborated `(lam ... (elim ...))` terms instead of interactive tactic proving.
   - *v12 Extension:* Add `INTROS` (or `INTRO N<k>`) to peel binders in 1 turn, and allow interactive tactic-proved `LEMMA Lk : <Prop>` subgoals that compile down to a signature-only Zone-2 header on `QED`.
6. **Weighted Hardware / LLVM `Code` Cost Tables & General Track-B MDL `cost` Judgments:**
   - *Diagnosis ([Experiment 16](experiments/16_classical_baselines.md), [Experiment 20](experiments/20_v3_flywheel_and_lemmas.md)):* Track-A's uniform `cost = 1` per `c_op` treats cheap bitwise/add instructions identically to expensive `mul`/`div`/`rem`, limiting hardware-realistic superoptimization. Meanwhile, Track B lacks a general `cost`/MDL judgment outside `Code`, blocking compression-constrained synthesis domains (e.g., lookup-table-prone benchmarks like ARC-AGI).
   - *v12 Extension:* Add weighted LLVM/hardware op cost tables for Track A and introduce a general term-size/MDL `cost` judgment for Track B. *(Zero-axiom proof-carrying `O_SMT` across both tracks requires zero spec changes and is tracked in [§8](#8-real-world-compiler-integration--zero-axiom-proof-carrying-kernel-v10-systems-track) / [§11.3](#11-closing-remaining-v11-native-synthesis-proof--oracle-gaps-zero-spec-changes).)*

### B. Language & Domain Expressiveness Extensions (Genuinely Beyond v11)

7. **Track-A `Code` v2 — Loops, IEEE-754 Floating-Point, Heap Memory/Arrays, & Cross-Theory Casts:**
   - **Bounded / Structured Loops in `Code`:** Extend Track-A `Code` beyond loop-free combinational DAGs with a structured counted-loop combinator (`c_for`) + explicit cost/iteration-bound judgment and SMT unrolling or loop-invariant checking, enabling synthesis of real multi-iteration kernels (CRC, SIMD reductions, popcount/buffer loops).
   - **IEEE-754 Floating-Point (`FP32` / `FP64` via `QF_FP`):** Add IEEE-754 float sorts, rounding-mode primitives, `O_SMT` (`QF_FP`) verification, and `O_FUZZ` corner-case sampling (`±0`, subnormals, `±Inf`, `NaN`).
   - **Heap Memory & Array `load` / `store` (`QF_ABV`):** Add functional array / memory-state primitives to `Code` so pointer/buffer peepholes, redundant load/store elimination, and bounds-check optimizations can be synthesized and verified end-to-end.
   - **`BV`↔`Nat`/`Int` Conversion Casts & Relaxed Width/Arity Caps:** Add explicit zero-/sign-extending casts bridging `BV` and `Nat`/`Int` (for mixed compiler/math proofs like `Nat` indices ↔ `BV64` offsets) and raise v11's `MAX_BV_WIDTH = 4096` / scalar leaf `arity <= 64` limits for wide SIMD and cryptographic primitives.
8. **Track-B Core Language v2 (4 Spare Slots `252..255` + v2 Vocab):**
   - **Native User-Defined Inductive Data Types (`DATA` / `ctor`):** First-class inductive definitions (trees, ASTs, `Option`, `Result`, compiler IRs) with kernel-generated eliminators, replacing ad-hoc `sig`/`Nat` encodings.
   - **Native Length-Indexed Vectors (`Vec A n`):** First-class dependent vectors with definitional length indexing instead of `(sig (List A) (Eq _ (len ^0) n))` proof wrappers.
   - **General / Potentially Non-Terminating Recursion (`Partial` / `fix`):** Guarded/monadic general recursion for modeling arbitrary real-world recursive programs beyond structural `elim`.
   - **External Library Imports & Continuous Math (`Real` / `Complex` / Mathlib):** Namespaced external module imports in `Server.lean` plus `Real` / `Complex` analysis primitives so TraceTT can target Mathlib, continuous-analysis `miniF2F` inequalities, and Putnam-class theorems beyond discrete `Init.*`.





