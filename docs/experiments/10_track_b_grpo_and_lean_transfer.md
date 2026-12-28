# Experiment 10 — Milestone 5 Phase 5.4: Track-B Stage-2 Sign-Aware GRPO & Real Lean 4 `Init.Core`/`Init.Data` Transfer

**Date:** 2026-12-28  
**Hardware:** Single NVIDIA RTX 2070 SUPER (8 GB VRAM, WSL2 Ubuntu 26.04)  
**Backend:** Pure Lean 4 `v4.37.1` `MetaM` server + warm 4-worker `LeanWorkerPool` + hybrid Rust Z3 `O_SMT`, **`wit_policy="latest_1"`**  
**Base Checkpoint:** `checkpoints/sft_track_b_plain_12l_256d.pt` (`Plain 12l_256d`, **9.71M params**)  
**RLVR Checkpoint:** `checkpoints/grpo_track_b_plain_12l_256d.pt`  
**Training Log / Eval JSON:** `checkpoints/grpo_track_b_plain_log.json`, `checkpoints/exp10_track_b_grpo.json`

---

## 1. Motivation & Experimental Setup

Phase 5.4 tests whether **Stage-2 Sign-Aware Rollback GRPO** on live Lean 4 `MetaM` rollouts (`wit_policy="latest_1"`, Spec Section 7 domain-aware oracle gating, and a 3-rung Track-B Gradual Compositional OOD curriculum) can unlock:
1. Genuine **unwrapped theorem generalization** (proving standalone Lean 4 `Init.Data.Nat`, `Init.Data.List`, and `Init.Core` theorems without the `LEARN L0` wrappers seen in Stage-1 SFT, plus direct `refl` recognition and guarded state-machine invariants);
2. **Real live post-`BACK` self-correction** inside Lean 4 proof trees;
3. **Zero regression** on all 5 Track-B Spec Worked Examples (`6.2`, `6.3`, `6.6`, `6.7`, `6.9`) and frozen Track-B ID (`500`) / OOD (`180`) benchmarks;
4. **Zero oracle reward-hacking** (all pure inductive/propositional proofs strictly verified with `tracked_axiom_count == 0` in Lean 4's kernel).

### Domain-Aware Oracle Gating & 3-Rung Track-B Curriculum (`python/tracett_lm/grpo.py`)

- **Domain-Aware Reward (`compute_episode_reward(..., backend="lean")`):**
  - Pure Lean 4 kernel solves (`tracked_axiom_count == 0`) earn full `1.0 + brevity` reward.
  - On non-invariant Track-B families (`prop_logic`, `nat_induction`, `list_induction`, `tb_r1_*`, `tb_r2_*`, `tb_r3_*`), any `O_SMT` shortcut (`tracked_axiom_count > 0`) is heavily penalized (`<= 0.15`), ensuring RL reinforces real `IND`/`RW`/`UNFOLD`/`TRY` proofs.
  - On state-space invariants (`reach_invariants`, `tb_r1_reach_*`, `StateSpace.Inv`), `O_SMT` remains free on inductive step obligations (Spec Example 6.3).
- **`TrackBGradualOODCurriculum` (`--curriculum track_b_ood`):**
  - **Rung 1 (7 templates):** Hard permuted-premise `prop_logic` (`tb_r1_imp_chain_and`, `tb_r1_or_imp_map`, `tb_r1_or_cases_elim`, `tb_r1_dne_contrapositive`), unwrapped `Nat`/`List` bridges (`tb_r1_unwrapped_nat_add_zero`, `tb_r1_unwrapped_list_concat_nil`), and guarded/3-mode invariants (`tb_r1_reach_guarded_clamp`).
  - **Rung 2 (6 templates):** Direct `refl` identities (`tb_r2_nat_refl_zero_left`, `tb_r2_list_nil_left_refl`), unwrapped `Nat` `mul` identities (`tb_r2_unwrapped_nat_mul_id`), `cons` injectivity (`tb_r2_list_cons_inj_padded`), and structural `And`/`Or` (`tb_r2_prop_and_comm_padded`, `tb_r2_prop_or_assoc_padded`).
  - **Rung 3 (3 templates):** `tb_r3_prop_or_assoc_rl`, `tb_r3_prop_and_assoc`, and `tb_r3_ood_mix`.
  - **Strict Disjointness:** Excludes `data/track_b_v1/eval_problems.jsonl` (500 ID), `data/track_b_v1/ood_eval_problems.jsonl` (180 OOD), all 5 Track-B Spec Worked Examples, AND all 30 curated theorems in `python/tracett_lm/lean_bench_transfer.py`.

### Stage-2 GRPO Run Command & Training Dynamics

```bash
.venv/bin/python -m tracett_lm.grpo \
  --sft-checkpoint checkpoints/sft_track_b_plain_12l_256d.pt \
  --out checkpoints/grpo_track_b_plain_12l_256d.pt \
  --out-json checkpoints/grpo_track_b_plain_log.json \
  --eval-exclude data/track_b_v1/eval_problems.jsonl \
  --eval-exclude data/track_b_v1/ood_eval_problems.jsonl \
  --backend lean --wit-policy latest_1 --rollback-mode sign_aware \
  --curriculum track_b_ood --steps 50 --problems-per-step 3 --group-size 16 \
  --lr 4e-5 --kl-beta 0.015 --entropy-coef 0.005 \
  --rollout-temps 0.9,1.25 --post-ban-temp 1.3 --top-p 0.98 \
  --max-turns 18 --max-cmd-tokens 96 --device cuda --seed 42
```

- **Wall-clock time:** **25m 13s** (`50` steps × `3` problems × `16` rollouts = **2,400 live Lean 4 episodes**)
- **Peak VRAM:** **2.10 GB / 8 GB** (full online KV-cached rollouts + policy/reference backward pass!)
- **Curriculum dynamics:** Crossed Stage 0 → Stage 1 on **step 3** and Stage 1 → Stage 2 on **step 4**; mean solve rate **`50.3%`** across all 2,400 episodes (`R1` EMA peaked at **`81%`**, `R2` EMA at **`82%`**, `R3` EMA at **`44%`**).
- **Live post-`BACK` self-correction:** **`80` live post-`BACK` recoveries** across `572` episodes with `BACK` (**`14.0%`** overall; peaking at **`66.7%` (6/9)** on step 16 and **`62.5%` (10/16)** on step 10 — **3.2× more live recoveries** than Track-A `grpo_v3`'s `25`!), with only **`220`** total `dup_ban`s (`0.09/ep`; `dup_ban = 0` on 33/50 steps).

---

## 2. Head-to-Head Evaluation (`sft_track_b` vs. `grpo_track_b`, `wit_policy="latest_1"`)

### 2.1 Overall Benchmark Summary (95% Wilson CIs & Exact Paired McNemar's Tests)

| Benchmark | `sft_track_b` (Stage-1 SFT) | `grpo_track_b` (Stage-2 GRPO) | Delta | Paired McNemar (`b, c, p`) |
| :--- | :---: | :---: | :---: | :--- |
| **Track-B Spec 5 (`6.2`–`6.9`, greedy)** | **5 / 5 (100.0%)** | **5 / 5 (100.0%)** | `0.0%` | exact tie (`0.00%` `E_TERM`) |
| **Frozen Track-B ID `500` (greedy)** | 474 / 500 (`94.8%`, `[92.5%, 96.4%]`) | **475 / 500 (`95.0%`, `[92.7%, 96.6%]`)** | `+0.2%` | `b=6, c=5, p=1.00` (zero regression) |
| **Frozen Track-B OOD `180` (greedy)** | 90 / 180 (`50.0%`, `[42.8%, 57.2%]`) | **90 / 180 (`50.0%`, `[42.8%, 57.2%]`)** | `0.0%` | `b=0, c=0, p=1.00`; **`E_TERM` `2.21% → 0.00%`** |
| **Disjoint R1+R2 `130` (greedy)** | 62 / 130 (`47.7%`, `[39.3%, 56.2%]`) | **89 / 130 (`68.5%`, `[60.0%, 75.8%]`)** | **`+20.8%`** | **`b=35, c=8, p=4.19e-5`** (highly sig.) |
| **Real Lean 4 `Init` 30 (greedy `k=1`)** | 14 / 30 (`46.7%`, `[30.2%, 63.9%]`) | **21 / 30 (`70.0%`, `[52.1%, 83.3%]`)** | **`+23.3%`** | **`b=7, c=0, p=0.0156`** (sig., 0 lost) |
| **Real Lean 4 `Init` 30 (`k=4, T=0.6`)** | 16 / 30 (`53.3%`, `[36.1%, 69.8%]`) | **23 / 30 (`76.7%`, `[59.1%, 88.2%]`)** | **`+23.4%`** | **`b=7, c=0, p=0.0156`** (sig., 0 lost) |
| **Deep `reach_invariants` `k_fail=4` (`n=100`)** | **89 / 100 (`89.0%`)** | 78 / 100 (`78.0%`) | `-11.0%` | `b=6, c=17, p=0.0347` (see §3) |

- **Live greedy post-`BACK` recovery jumped 3.1× on Disjoint R1+R2:** `13.2%` (`5/38` eps) → **`41.2%` (`7/17` eps)** while cutting `BACK` episodes more than in half (`38 → 17`), and lifted on ID `500` (`0.0% → 14.3%`).
- **Frozen ID `500` per-family:** `grpo_track_b` preserves **`125/125 (100.0%)`** on `nat_induction`, `list_induction`, and `reach_invariants`, and edges `prop_logic` up `99/125 → 100/125 (80.0%)`.

### 2.2 Real Lean 4 `Init.Core` / `Init.Data.Nat` / `Init.Data.List` & `StateSpace.Inv` Transfer (`n = 30`)

Every theorem in `python/tracett_lm/lean_bench_transfer.py` was strictly excluded from both SFT and GRPO training. A post-eval audit confirmed **all `17/26` pure-kernel theorems solved greedily by `grpo_track_b` used `0` tracked `O_SMT` axioms** (`tracked_axiom_count == 0`, 100% pure Lean 4 kernel proofs!).

| Category | `sft_track_b` (`k=1` / `k=4`) | `grpo_track_b` (`k=1` / `k=4`) | Newly Solved Theorems (0 Lost!) |
| :--- | :---: | :---: | :--- |
| `Init.Core.Prop` (10) | `5/10` / `6/10` | `5/10` / `6/10` | *(preserved all 5/6)* |
| `Init.Data.Nat` (8) | `3/8` / `3/8` | **`5/8` / `6/8`** | `Nat.zero_add`, `Nat.add_zero`, + `Nat.mul_one` (`k=4`) |
| `Init.Data.List` (8) | `4/8` / `4/8` | **`7/8` / `7/8`** | `List.nil_append`, `List.append_nil`, `List.cons_inj_head` |
| `StateSpace.Inv` (4) | `2/4` / `3/4` | **`4/4` / `4/4`** | `Counter.nonneg_inc_reset`, `Counter.bounded_dec_clamp` |
| **Total (`n = 30`)** | `14/30 (46.7%)` / `16/30 (53.3%)` | **`21/30 (70.0%)` / `23/30 (76.7%)`** | **+7 greedy & +7 `pass@4` (`p = 0.0156`, 0 regressions)** |

### 2.3 Disjoint Track-B Rung-1 + Rung-2 Breakdown (`n = 130`, `10`/template, Greedy `k=1`)

| Template | `sft_track_b` | `grpo_track_b` | Delta |
| :--- | :---: | :---: | :---: |
| `tb_r1_reach_guarded_clamp` | 2 / 10 (20%) | **10 / 10 (100%)** | **`+80%`** |
| `tb_r2_nat_refl_zero_left` | 3 / 10 (30%) | **10 / 10 (100%)** | **`+70%`** |
| `tb_r2_list_cons_inj_padded` | 0 / 10 (0%) | **7 / 10 (70%)** | **`+70%`** |
| `tb_r1_unwrapped_nat_add_zero` | 7 / 10 (70%) | **10 / 10 (100%)** | **`+30%`** |
| `tb_r1_unwrapped_list_concat_nil` | 8 / 10 (80%) | **10 / 10 (100%)** | **`+20%`** |
| `tb_r1_imp_chain_and` | 5 / 10 (50%) | **6 / 10 (60%)** | `+10%` |
| `tb_r2_prop_and_comm_padded` | 0 / 10 (0%) | **1 / 10 (10%)** | `+10%` |
| `tb_r1_dne_contrapositive` | 8 / 10 (80%) | 8 / 10 (80%) | `0%` |
| `tb_r2_list_nil_left_refl` | 8 / 10 (80%) | 8 / 10 (80%) | `0%` |
| `tb_r2_unwrapped_nat_mul_id` | 7 / 10 (70%) | 7 / 10 (70%) | `0%` |
| `tb_r2_prop_or_assoc_padded` | 0 / 10 (0%) | 0 / 10 (0%) | `0%` |
| `tb_r1_or_cases_elim` | 9 / 10 (90%) | 8 / 10 (80%) | `-10%` |
| `tb_r1_or_imp_map` | 5 / 10 (50%) | 4 / 10 (40%) | `-10%` |
| **Overall R1+R2 (`n = 130`)** | **62 / 130 (47.7%)** | **89 / 130 (68.5%)** | **`+20.8%` (`p = 4.19e-5`)** |

---

## 3. Key Findings & Takeaways

1. **Stage-2 Sign-Aware GRPO delivers large, statistically significant Lean 4 transfer gains on a single 8 GB GPU:** In 25 minutes and `2.10 GB` VRAM, pure verifiable RLVR lifted our 9.71M `Plain` model by **`+23.3%` (`p = 0.0156`)** on unseen real Lean 4 `Init.Core`/`Init.Data` theorems (`46.7% → 70.0%` greedy, `53.3% → 76.7%` `pass@4`, **0 regressions, 0 oracle axioms on pure proofs**) and **`+20.8%` (`p = 4.19e-5`)** on disjoint Rung-1+2 generalization (`47.7% → 68.5%`), while eliminating OOD `180` greedy `E_TERM` (`2.21% → 0.00%`) and preserving `95.0%` ID `500` and `5/5` Spec Worked Examples.
2. **Real-world `BACK` recovery scales cleanly to dependent-type proof trees:** `grpo_track_b` produced **`80` live post-`BACK` recoveries** during training (3.2× Track-A `grpo_v3`) and tripled greedy post-`BACK` recovery on Disjoint R1+R2 (`13.2% → 41.2%`).
3. **Why deep `reach_invariants` `k_fail = 4` dipped (`89% → 78%`, `p = 0.0347`):** Because `grpo_track_b`'s `brevity` reward taught the model to solve `reach_invariants` cleanly in 1 shot without SFT's `mistake_prob=0.50` diagnostic `CALL _ := O_SMT <bad_prop>` turns, the RL policy saw very few 4-failure diagnostic prefixes during online RL. Including occasional pre-seeded forced-failure episodes inside the GRPO curriculum is a straightforward fix if deep multi-failure robustness under RL is prioritized.
4. **Remaining structural frontiers (next step / Milestone 6):** The remaining unsolved theorems (`And.comm`, `And.assoc`, `Or.assoc`, and `ood_double_unfold_nat` requiring `UNFOLD L1`) reflect zero-support SFT priors (never seeing `L1` or `And`-only `IND` without `Or` in SFT), confirming the same RLVR principle observed on Track A: GRPO rapidly amplifies any behavior with non-zero `pass@16` support, while brand-new vocabulary tokens (`L1`) require minimal seed exposure in Stage-1 SFT or a joint Track A+B curriculum.
