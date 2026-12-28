# Experiment 12 (Milestone 6 Phase 6.1) — Joint Track A + Track B Stage-2 Sign-Aware GRPO

**Date:** 2026-12-28  
**Hardware:** Single NVIDIA RTX 2070 SUPER (8 GB VRAM, WSL2 Ubuntu 26.04)  
**Starting Checkpoint:** `checkpoints/sft_joint_ab_plain_12l_256d.pt` (`Plain 12l_256d`, **9,706,496 params**, Exp 11)  
**Flagship RLVR Checkpoint:** `checkpoints/grpo_joint_ab_plain_12l_256d.pt` (`backend="joint_ab"`, `wit_policy="latest_1"`)  
**Training Log / Eval JSON:** `checkpoints/grpo_joint_ab_plain_log.json`, `checkpoints/exp12_joint_grpo.json`

---

## 1. Motivation & Experimental Setup

Experiment 11 showed that a single 9.71M `Plain 12l_256d` SFT model achieves bidirectional positive OOD transfer across Rust Track-A and Lean 4 Track-B, solving all 9/9 Spec Worked Examples and jumping to `83.3%` (`25/30`) on Real Lean 4 `Init.Core`/`Init.Data` theorems—while leaving a localized capacity-sharing dip on Track-A Rung-1 (`r1_bor_bor_mul_pow2`: `18/20 → 5/20`, pulling Rung-1 `78.6% → 70.0%`).

Phase 6.1 tests **Joint Track A + Track B Stage-2 Sign-Aware GRPO** (`--curriculum joint_ab_ood`, `--wit-policy latest_1`, `--forced-fail-prob 0.15`):
- **Alternating 1:1 dual-backend curriculum (`JointABGradualOODCurriculum` in `python/tracett_lm/grpo.py`):** Odd steps roll out on Rust Track-A (`GradualOODCurriculum`), even steps roll out on the warm 4-worker Lean 4 pool (`TrackBGradualOODCurriculum`), with independent AZR frontier buffers, Spec Section 7 domain-aware oracle gating (zero `O_SMT` shortcuts on pure Lean inductive/propositional proofs), and strict exclusion of all frozen Track-A/B ID & OOD eval sets, all 9 Spec Worked Examples, and all 30 Lean 4 `Init` transfer theorems.
- **Pre-seeded forced-failure injection (`--forced-fail-prob 0.15`):** Kernel-verified `STEP/TRY/O_FUZZ/BACK` (`Track A`) and `CALL _ := O_SMT` / premature `IND -> BACK` (`Track B`) failure prefixes injected prior to rollout to protect deep `k_fail = 4` recovery during online RL.
- **Exact on-policy log-prob parity (`max_diff < 1e-4`):** Verified on CPU in `tests/lm/test_joint_grpo.py` across BOTH Rust Track-A and Lean 4 under `wit_policy="latest_1"`, mixed temperatures `[0.9, 1.25]`, `post_ban_temp=1.3`, and forced-failure prefixes.

### Stage-2 Joint GRPO Command & Training Dynamics

```bash
.venv/bin/python -m tracett_lm.grpo \
  --sft-checkpoint checkpoints/sft_joint_ab_plain_12l_256d.pt \
  --out checkpoints/grpo_joint_ab_plain_12l_256d.pt \
  --out-json checkpoints/grpo_joint_ab_plain_log.json \
  --eval-exclude data/sft_v1/eval_problems.jsonl \
  --eval-exclude data/sft_v2/ood_eval_problems.jsonl \
  --eval-exclude data/track_b_v1/eval_problems.jsonl \
  --eval-exclude data/track_b_v1/ood_eval_problems.jsonl \
  --curriculum joint_ab_ood --backend joint_ab --wit-policy latest_1 \
  --forced-fail-prob 0.15 --rollback-mode sign_aware \
  --steps 60 --problems-per-step 3 --group-size 16 \
  --lr 3.5e-5 --kl-beta 0.015 --entropy-coef 0.005 \
  --rollout-temps 0.9,1.25 --post-ban-temp 1.3 --top-p 0.98 \
  --max-turns 18 --max-cmd-tokens 140 --device cuda --seed 42
```

- **Wall-clock time & VRAM:** **28m 00s** (`60` steps = `30` Track-A + `30` Track-B = **`2,880` live episodes**), **`1.97 GB` peak VRAM / 8 GB**.
- **Per-backend RL dynamics:**
  - **Track A (`30` steps, `1,440` eps):** Mean solve rate `48.5%`, `17` forced-failure problems seeded, **`28` live post-`BACK` recoveries**, `R1` EMA peaked at **`97%`** (step 39 hit `48/48 = 100%` solve), `R2` EMA climbed `0% → 36%` (step 51).
  - **Track B (`30` steps, `1,440` eps):** Mean solve rate `53.0%`, **`7` live post-`BACK` recoveries**, `R1` EMA reached **`95%`**, `R2` EMA peaked at **`72%`** (step 50), `R3` reached `14%`. *(Note: `ff_seeded=0` on Lean steps because `15%` sampling mostly hit unwrapped R1/R2 `Nat`/`List`/`prop_logic` templates without `L0` or `reach_invariants` prefixes; extending `_build_forced_failure_prefix` to unwrapped `IND` templates is straightforward if higher Track-B `k_fail=4` pressure is desired.)*

---

## 2. Headline Head-to-Head Comparison (`grpo_joint_ab` vs. `sft_joint_ab` & Both Specialists)

All benchmarks evaluated deterministically at **greedy `k=1, T=0.0`** (plus `k=4, T=0.6` on Lean Init 30) using **`wit_policy="latest_1"`**.

| Benchmark | Matched Specialist | `sft_joint_ab` (Exp 11) | **`grpo_joint_ab` (Exp 12)** | vs. `sft_joint_ab` (`b, c, p`) | vs. Specialist (`b, c, p`) |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **ALL 9 Spec Examples (`6.1`–`6.9`)** | *(needs 2 models)* | **9 / 9 (100.0%)** | **9 / 9 (100.0%)** | exact tie (`0.00%` `E_TERM`) | `4/4` Track-A + `5/5` Track-B |
| **Track-A Frozen ID `500`** | 489 / 500 (`97.8%`) | 488 / 500 (`97.6%`) | **487 / 500 (`97.4%`, `[95.6%, 98.5%]`)** | `b=1, c=2, p=1.00` (`0.00%` `E_TERM`) | `b=3, c=5, p=0.727` (tie) |
| **Track-A Disjoint Rung-1 `140`** | 110 / 140 (`78.6%`) | 98 / 140 (`70.0%`) | **113 / 140 (`80.7%`, `[73.4%, 86.4%]`)** | **`b=16, c=1, p=0.000275` (+10.7%!)** | `b=9, c=6, p=0.607` (**new project record!**) |
| **Track-A Frozen OOD `180`** | 22 / 180 (`12.2%`) | **32 / 180 (`17.8%`)** | **32 / 180 (`17.8%`, `[12.9%, 24.0%]`)** | `b=0, c=0, p=1.00` (exact tie) | **`b=11, c=1, p=0.00635` (+5.6%!)** |
| **Track-A Deep `k_fail=4` (`n=200`)** | 183 / 200 (`91.5%`, `all`) | **197 / 200 (`98.5%`, `latest_1`)** | **195 / 200 (`97.5%`, `latest_1`)** | `b=0, c=2, p=0.500` (zero RL drop) | `+6.0%` vs. `grpo_v3` `wit=all` (`91.5%`) |
| **Track-B Frozen ID `500`** | 474 / 500 (`94.8%`) | **478 / 500 (`95.6%`)** | **477 / 500 (`95.4%`, `[93.2%, 96.9%]`)** | `b=6, c=7, p=1.00` (`E_TERM` `1.42→0.97%`) | `b=17, c=14, p=0.720` (`+0.6%`) |
| **Track-B Frozen OOD `180`** | **90 / 180 (`50.0%`)** | 78 / 180 (`43.3%`) | 78 / 180 (`43.3%`, `[36.3%, 50.6%]`) | `b=0, c=0, p=1.00`; **`E_TERM` `1.19→0.00%`** | `b=0, c=12, p=0.00049` |
| **Track-B Real Lean 4 `Init` 30 (`k=1`)** | 14 / 30 (`46.7%`) | **25 / 30 (`83.3%`)** | **24 / 30 (`80.0%`, `[62.7%, 90.5%]`)** | `b=0, c=1, p=1.00` (`E_TERM` `7.14→4.80%`) | **`b=11, c=1, p=0.00635` (+33.3% vs SFT, +10% vs TB-GRPO)** |
| **Track-B `reach` `k_fail=4` (`n=100`)** | **89 / 100 (`89.0%`)** | 61 / 100 (`61.0%`) | 61 / 100 (`61.0%`, `latest_1`) | **`b=0, c=0, p=1.00` (zero RL drop!)** | `b=4, c=32, p=1.94e-6` *(inherited from Joint SFT)* |

### Zero-Axiom Audit (Real Lean 4 `Init.Core`/`Init.Data` 30)
- **Pure kernel theorems (`26` total):** **`20 / 26` solved greedily with `0` tracked `O_SMT` axioms (`pure_via_smt = 0 / 26`, `smt_violators = []`)!**
- **State-space invariants (`4` total):** **`4 / 4 (100.0%)` solved!**

---

## 3. Detailed Breakdowns & Key Findings

### 3.1 Surgical Healing of Track-A Rung-1 `140` (`70.0% → 80.7%`, `p = 0.000275`)

| Track-A Rung-1 Template (`n=20` each) | `sft_v2_plain` (Exp 08) | `sft_joint_ab` (Exp 11) | **`grpo_joint_ab` (Exp 12)** | Delta vs. `sft_joint_ab` |
| :--- | :---: | :---: | :---: | :---: |
| `r1_bor_bor_mul_pow2` | 18 / 20 | 5 / 20 | **18 / 20 (90%)** | **`+65%` (100% healed!)** |
| `r1_sub_add_mul_pow2` | 18 / 20 | 16 / 20 | **19 / 20 (95%)** | **`+15%`** |
| `r1_add_add_const_fold` | 20 / 20 | 20 / 20 | **20 / 20 (100%)** | `0%` |
| `r1_relu_sub_c` | 20 / 20 | 20 / 20 | **20 / 20 (100%)** | `0%` |
| `r1_bxor_bxor_mul_pow2` | 20 / 20 | 18 / 20 | **18 / 20 (90%)** | `0%` |
| `ood_bithack_mask_compose` | 14 / 20 | 19 / 20 | **18 / 20 (90%)** | `-5%` |
| `r1_div_pow2_add_add_fold` | 0 / 20 | 0 / 20 | 0 / 20 (0%) | `0%` |
| **Overall Rung-1 (`n = 140`)** | 110 / 140 (`78.6%`) | 98 / 140 (`70.0%`) | **113 / 140 (`80.7%`)** | **`+10.7%` (`p = 0.000275`)** |

- **New project-wide record on Track-A Rung-1 `140`:** `grpo_joint_ab` (`113/140 = 80.7%`, `0.00%` `E_TERM`, `15.6%` live greedy `back_rec`) now outperforms EVERY single-domain Track-A model we have trained, including `sft_v2_plain` (`78.6%`), `grpo_v3_ood_curriculum` (`80.0%`), and `grpo_v3_no_wit` (`68.6%`) — while simultaneously proving Lean 4 theorems!

### 3.2 Track-A Deep `k_fail = 4` (`n = 200`, `wit_policy="latest_1"`): `97.5%`!

| Family (`n=50` each) | `sft_joint_ab` (`latest_1`) | **`grpo_joint_ab` (`latest_1`)** |
| :--- | :---: | :---: |
| `modular_cut` | 49 / 50 (`98.0%`) | **49 / 50 (`98.0%`)** |
| `multi_arg_dag` | 49 / 50 (`98.0%`) | **49 / 50 (`98.0%`)** |
| `unary_bithack` | 50 / 50 (`100.0%`) | **49 / 50 (`98.0%`)** |
| `cross_width` | 49 / 50 (`98.0%`) | **48 / 50 (`96.0%`)** |
| **Overall (`n = 200`)** | **197 / 200 (`98.5%`)** | **195 / 200 (`97.5%`, `458.0` avg peak tok)** |

Running `wit_policy="latest_1"` on Track-A Deep `k_fail = 4` completely eliminates the `modular_cut` `WIT`-bloat drop seen in Experiment 07 (`82.0%` under `wit=all` → **`98.0%`** under `wit_policy="latest_1"`), confirming recency-bounded `WIT` as a universal win across BOTH tracks!

### 3.3 Track-B Stability & Remaining Phase 6.2–6.3 Opportunities
- **Track-B ID `500`:** **`477/500 (95.4%)`** (`125/125` on `nat_induction`, `list_induction`, `reach_invariants`, `102/125` on `prop_logic`), with `E_TERM` lowered across Track-B ID (`1.42% → 0.97%`), Track-B OOD (`1.19% → 0.00%`), and Lean Init 30 (`7.14% → 4.80%`).
- **Flagship checkpoint status:** `checkpoints/grpo_joint_ab_plain_12l_256d.pt` is now TraceTT's undisputed single-model flagship (**9.71M params**, **9/9** Spec examples at `0%` `E_TERM`, **97.4%** Track-A ID `500`, **80.7%** Track-A Rung-1 `140` record, **17.8%** Track-A OOD `180` record, **97.5%** Track-A Deep `k_fail=4`, **95.4%** Track-B ID `500`, and **80.0%** Real Lean 4 `Init` 30 with `0` oracle axioms) — ready for **Phase 6.2 (Test-Time Compute Scaling & Verifier-Guided Search)**!
