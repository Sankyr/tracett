# Experiment 07 — Matched Stage-2 Sign-Aware GRPO without `WIT` (`grpo_v3_no_wit` vs. `grpo_v3_ood_curriculum`) on Unsaturated OOD & Deep-Failure Regimes

- **Date:** 2026-12-27
- **Hardware:** NVIDIA GeForce RTX 2070 SUPER (8 GB VRAM, WSL2 Ubuntu 26.04, PyTorch `2.16.0+cu132`, Triton `3.9.0`)
- **Checkpoints Compared (100% Native Formats):**
  - `WIT` pair (`strip_wit=False`): `checkpoints/sft_v2_12l_256d.pt` → `checkpoints/grpo_v3_ood_curriculum.pt`
  - `no_wit` pair (`strip_wit=True`): `checkpoints/sft_v2_no_wit_12l_256d.pt` → `checkpoints/grpo_v3_no_wit.pt`
- **Training Logs & Eval Artifact:** `checkpoints/grpo_v3_ood_curriculum_log.json`, `checkpoints/grpo_v3_no_wit_log.json`, `checkpoints/exp07_grpo_no_wit.json`

---

## 1. Motivation & Hypotheses

Experiment 06 showed that under **Stage-1 SFT** on in-distribution forced recovery (`k_fail ∈ {0..4}`), `three_zone_no_wit` beat `three_zone_wit` at `k_fail = 4` (`95.0%` vs. `91.0%` greedy, `0.00%` vs. `0.69%` `E_TERM`, `1.8×` faster) because accumulating `WIT [...]` clauses inside every historical Zone-2 `BAN` added `+82` high-entropy hex tokens.

Experiment 07 tests whether **Stage-2 on-policy RLVR** (Gradual Compositional OOD curriculum + `G=16` mixed-temperature exploration + `post_ban_temp=1.3`) changes that tradeoff across **unsaturated** regimes:
- **Hypothesis A (`WIT` pays off under RL):** On unseen OOD problems where the fix isn't memorized, `WIT` counterexamples guide live post-`BACK` exploration and yield larger OOD RL gains than `no_wit`.
- **Hypothesis B (`no_wit` still matches or beats `WIT` under RL):** Even under RL reward pressure, the 10M policy does not exploit raw hex witnesses, so `no_wit` achieves equal/better OOD gains, runs faster, and scales better to deep failure chains (`k_fail = 4–6`).

---

## 2. Pre-Flight Verification & Matched GRPO Training

### Pre-Flight On-Policy Parity Verification
Added `test_strip_wit_mixed_temp_post_ban_on_policy_parity` in [`tests/lm/test_grpo_and_ablations.py`](../../tests/lm/test_grpo_and_ablations.py), confirming that with `strip_wit=True`:
1. `WIT_ID` is strictly absent from every rollout prompt while `BAN_ID` is preserved and triggers `post_ban_temperature=1.3`.
2. `compute_turn_policy_logprobs(model, turn, temperature=None)` matches `turn.old_logprobs` within `max_diff < 1e-4` across mixed-temperature (`[0.9, 1.25]`) and post-`BAN` boosted (`1.3`) turns.

### Matched Stage-2 Sign-Aware GRPO Command
Trained `checkpoints/grpo_v3_no_wit.pt` from `checkpoints/sft_v2_no_wit_12l_256d.pt` with the **exact same** hyperparameters, seed (`42`), exclusions, and `GradualOODCurriculum` problem sequence as `grpo_v3_ood_curriculum.pt`:

```bash
.venv/bin/python -m tracett_lm.grpo \
  --sft-checkpoint checkpoints/sft_v2_no_wit_12l_256d.pt \
  --out checkpoints/grpo_v3_no_wit.pt \
  --out-json checkpoints/grpo_v3_no_wit_log.json \
  --eval-exclude data/sft_v1/eval_problems.jsonl \
  --eval-exclude data/sft_v2/ood_eval_problems.jsonl \
  --rollback-mode sign_aware --curriculum gradual_ood --strip-wit \
  --steps 50 --problems-per-step 3 --group-size 16 \
  --lr 4e-5 --kl-beta 0.015 --entropy-coef 0.005 \
  --rollout-temps 0.9,1.25 --post-ban-temp 1.3 --top-p 0.98 \
  --max-turns 14 --device cuda --seed 42
```

### Training Dynamics Comparison (`2,400` Live Episodes Each)

| Training Metric | `grpo_v3_ood_curriculum` (`WIT`) | `grpo_v3_no_wit` (`strip_wit=True`) | Delta (`no_wit` vs. `WIT`) |
|---|---:|---:|---:|
| Wall-clock time (`avg_step_s`) | **3,509.6s** (`58m30s`, `70.2s/step`) | 3,813.6s (`63m34s`, `76.3s/step`) | `+8.7%` (more live `BACK` turns) |
| Peak VRAM | 1.69 GB | **1.66 GB** | `-0.03 GB` |
| Stage `0 → 1` / `1 → 2` transitions | Step `3` / **Step `10`** | Step `3` / Step `16` | `+6` steps later to Stage 2 |
| Peak `R1` / `R2` EMA | `100.0%` / `69.9%` | `100.0%` / **`71.7%`** | `+1.8%` peak `R2` |
| Mean / Final batch solve rate | **`41.4%`** / `33.3%` | `39.4%` / **`66.7%`** | `-2.0%` mean |
| **Total `E_TERM` syntax errors** | 269 | **12** | **`-95.5%` fewer syntax errors** |
| Total `BACK` episodes | 1,207 | 1,370 | `+13.5%` |
| **Total live post-`BACK` recoveries** | 25 (`2.07%` across 6 steps) | **43** (**`3.14%`** across 10 steps) | **`+72%` more live recoveries** |
| Total `dup_ban` | **668** | 728 | `+9.0%` |

- `grpo_v3_no_wit` logged major live recovery bursts at **Step 21 (`12/45`)**, **Step 27 (`14/46`)**, and **Step 28 (`9/36`)**, plus back-to-back **`100.0%` (`48/48`)** batches at Steps 31–32 (`0` `dup_ban`).
- Stripping `WIT` also slashed on-policy syntax errors during RL by **`95.5%`** (`269 → 12` total `E_TERM` across 2,400 episodes).

---

## 3. Head-to-Head Native Evaluation Results

All `WIT` checkpoints ran with `strip_wit=False`; all `no_wit` checkpoints ran natively with `strip_wit=True`.

### A. ID Regression Guardrail — Frozen `data/sft_v1/eval_problems.jsonl` (Greedy 100)

| Checkpoint (Native Format) | `pass@1` | `E_TERM` | Avg Peak Prompt Tokens | Wall-Clock |
|---|---:|---:|---:|---:|
| `sft_v2` (`WIT`) | **98.0%** (`98/100`) | **0.00%** | 257.1 | 70.0s |
| `grpo_v3_ood_curriculum` (`WIT`) | **98.0%** (`98/100`) | **0.00%** | **244.1** | 65.0s |
| `sft_v2_no_wit` (`no_wit`) | **98.0%** (`98/100`) | **0.00%** | 253.2 | 69.7s |
| `grpo_v3_no_wit` (`no_wit`) | **98.0%** (`98/100`) | **0.00%** | 248.5 | 71.2s |

Zero ID regression under either RL run.

### B. Unsaturated OOD Synthesis — Disjoint Rung-1 (`28`), Disjoint Rung-2 (`24`), & Frozen OOD (`60`)

| Benchmark | Metric | `sft_v2` (`WIT`) | `grpo_v3` (`WIT`) | `sft_v2_no_wit` | `grpo_v3_no_wit` |
|---|---|---:|---:|---:|---:|
| **Disjoint Rung-1 (`28`)** | Greedy `pass@1` (`E_TERM`) | 67.9% (1.70%) | **82.1%** (**0.00%**) | 67.9% (0.00%) | 67.9% (0.00%) |
| *(4 per template × 7)* | `k=4, post_ban_T=1.3` `pass@1` / `pass@4` | 69.6% / 71.4% | **78.6% / 82.1%** | 67.0% / 71.4% | 68.8% / 71.4% |
| | `k=4` `dup_ban` | 18 | 18 | 25 | **18** |
| **Disjoint Rung-2 (`24`)** | Greedy `pass@1` (`E_TERM`) | 12.5% (3.82%) | 12.5% (**0.00%**) | 12.5% (0.63%) | 12.5% (0.67%) |
| *(4 per template × 6)* | `k=4, post_ban_T=1.3` `pass@1` / `pass@4` | 12.5% / 12.5% | 12.5% / 12.5% | 12.5% / 12.5% | 12.5% / 12.5% |
| | `k=4` `dup_ban` | 70 | 49 (-30%) | 56 | **30 (-46%)** |
| **Frozen OOD (`60`)** | **Greedy `pass@1`** (`E_TERM`, `dup_ban`) | 8.3% (4.16%, 62) | 10.0% (**0.00%**, 47) | 10.0% (0.63%, 59) | **11.7%** (0.26%, **36**) |
| *(`ood_eval_problems.jsonl`)* | **`k=4, T=0.6` `pass@1` / `pass@4`** | 8.8% / 10.0% | 10.0% / 10.0% | 10.0% / **11.7%** | **11.7% / 11.7%** |
| | `k=4` `dup_ban` / `back_eps` | 226 / 185 | 111 / 185 (-51%) | 210 / 194 | **79 / 184 (-62%)** |
| | `k=4, post_ban_T=1.3` `pass@1` / `pass@4` (`dup_ban`) | 8.8% / 10.0% (176) | 10.0% / 10.0% (105) | 10.4% / 11.7% (167) | **11.7% / 11.7% (85)** |

#### Per-Template Breakdown on Disjoint Rung-1 (`28`) & Frozen OOD (`60`)

| Template (Benchmark) | `sft_v2` (greedy / `pass@4`) | `grpo_v3` (`WIT`) (greedy / `pass@4`) | `sft_v2_no_wit` (greedy / `pass@4`) | `grpo_v3_no_wit` (greedy / `pass@4`) |
|---|---:|---:|---:|---:|
| `ood_bithack_mask_compose` (Rung-1) | 50.0% / 75.0% | **75.0% / 75.0%** | 75.0% / 75.0% | **75.0% / 75.0%** |
| **`r1_bor_bor_mul_pow2` (Rung-1)** | 25.0% / 25.0% | **100.0% / 100.0%** | 25.0% / 50.0% | 25.0% / 25.0% |
| `r1_sub_add_mul_pow2` (Rung-1) | 100.0% / 100.0% | 100.0% / 100.0% | 75.0% / 75.0% | 75.0% / **100.0%** |
| `r1_add_add_const_fold`, `r1_bxor_bxor_mul_pow2`, `r1_relu_sub_c` | 100% / 100% | 100% / 100% | 100% / 100% | 100% / 100% |
| `r1_div_pow2_add_add_fold` (Rung-1) | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% |
| `ood_bithack_mask_compose` (Frozen OOD 60) | 50.0% / 60.0% | **60.0% / 60.0%** | 50.0% / 60.0% | **60.0% / 60.0%** |
| **`ood_shift_add_const_fold` (Frozen OOD 60)** | 0.0% / 0.0% | 0.0% / 0.0% | **9.1% / 9.1%** | **9.1% / 9.1%** |
| Remaining 4 frozen OOD templates | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% |

**Key OOD Synthesis Insight:**
- On **Frozen OOD 60**, `grpo_v3_no_wit` achieves the **highest overall solve rate (`11.7%` greedy & `pass@4`, matching `WIT`'s `+10%` RL lift on `ood_bithack_mask_compose` while retaining `9.1%` on `ood_shift_add_const_fold`)** and slashes `dup_ban` by **`-62%`** (`210 → 79`, vs. `111` for `WIT`).
- On **Disjoint Rung-1**, however, **`WIT` RL delivered a huge `+14.2%` greedy / `+10.7%` `pass@4` jump (`67.9% → 82.1%`)** driven by pushing `r1_bor_bor_mul_pow2` from `25% → 100%`, whereas `no_wit` RL improved `r1_sub_add_mul_pow2` `pass@4` (`75% → 100%`) but never broke through on `r1_bor_bor_mul_pow2` (`25%`).

---

### C. Unsaturated OOD Forced Recovery (`k_fail ∈ {1, 2}` on 28 Disjoint Rung-1 Problems, `post_back`)

| Failure Depth | Checkpoint (Native) | Greedy `pass@1` | `k=4` `pass@1` / `pass@4` | `repeat_wrong` (G / `k=4`) | Avg Peak Tokens |
|---|---|---:|---:|---:|---:|
| **`k_fail = 1`** | `grpo_v3_ood_curriculum` (`WIT`) | **78.6%** | **78.6% / 78.6%** | **0.0% / 0.0%** | 321 |
| | `grpo_v3_no_wit` (`no_wit`) | 67.9% | 67.0% / 71.4% | **0.0% / 0.0%** | 322 |
| **`k_fail = 2`** | `grpo_v3_ood_curriculum` (`WIT`) | **75.0%** | **74.1%** / **75.0%** | **0.0% / 0.0%** | 391 |
| | `grpo_v3_no_wit` (`no_wit`) | **75.0%** | 71.4% / **75.0%** | **0.0% / 0.0%** | **358** |

- Both RL checkpoints achieve **`0.0%` `repeat_wrong`** across all 28 unseen OOD problems at `k_fail = 1` and `k_fail = 2`.
- Strikingly, for `grpo_v3_no_wit`, adding a second `BAN` tombstone (`k_fail = 1 → 2`) actually **lifted** greedy Rung-1 accuracy from `67.9% → 75.0%` (tying `WIT`!), because banning two wrong variants steered `r1_bor_bor_mul_pow2` from `25% → 75%` and `r1_sub_add_mul_pow2` to `100%` `pass@4`.
- On `ood_bithack_mask_compose` specifically, `WIT` stayed at `75.0%` at `k_fail = 1, 2` while `no_wit` slipped to `50.0%` — indicating that on subtle bitmask compositions, having the concrete counterexample helps pick the right replacement on the first try.

---

### D. Deep ID Failure-Depth Stress Test (`k_fail ∈ {3, 4, 5, 6}` on 100 Stratified ID Problems, `post_back`)

This is the full unsaturated decay curve past the 95% ceiling:

| Depth (`k_fail`) | Checkpoint (Native) | Greedy `pass@1` | `k=4` `pass@1` / **`pass@4`** | `E_TERM` (G / `k=4`) | `repeat_wrong` (G / `k=4`) | Avg Peak Tokens | `k=4` Wall-Clock | `k=4` Peak VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`k_fail = 3`** | `grpo_v3` (`WIT`) | **100.0%** | **99.8% / 100.0%** | 0.00% / 0.00% | 0.0% / 0.0% | 439 | **77.7s** | 1.94 GB |
| | `grpo_v3_no_wit` | 98.0% | 98.2% / 99.0% | 0.00% / 0.00% | 0.0% / 0.0% | **388** | 87.0s | **1.70 GB** |
| **`k_fail = 4`** | `grpo_v3` (`WIT`) | 95.0% | 93.8% / 95.0% | 0.18% / 0.25% | **0.0% / 0.2%** | 513 | 138.3s | 2.37 GB |
| | `grpo_v3_no_wit` | 95.0% | **94.8% / 96.0%** | **0.00% / 0.04%** | 1.0% / 1.2% | **442** | **119.0s** | **1.93 GB** |
| **`k_fail = 5`** | `grpo_v3` (`WIT`) | 86.0% | 86.2% / 89.0% | 0.51% / 0.50% | **1.0% / 1.5%** | 586 | 159.7s | 2.67 GB |
| | `grpo_v3_no_wit` | **87.0%** | **88.0% / 91.0%** | **0.00% / 0.11%** | 3.0% / 2.5% | **501** | **143.7s** | **2.05 GB** |
| **`k_fail = 6`** | `grpo_v3` (`WIT`) | 79.0% | 78.0% / 81.0% | 1.22% / 1.60% | 2.0% / 2.2% | 669 | 223.1s | 2.96 GB |
| | `grpo_v3_no_wit` | 79.0% | **79.8% / 85.0%** | **0.00% / 0.28%** | 2.0% / **2.0%** | **567** | **190.9s** | **2.49 GB** |

*(Note: Compared to Stage-1 `sft_v2` in Experiment 06, Stage-2 GRPO lifted `WIT` at `k_fail = 4` from `91.0% / 93.0%` → **`95.0% / 95.0%`** and lifted `no_wit` `pass@4` from `95.0%` → **`96.0%`**!)*

#### Per-Family Deep-Decay Split (`k_fail = 5` & `k_fail = 6`, Greedy / `pass@4`)

| Family (Count) | `k_fail = 5`: `WIT` | `k_fail = 5`: `no_wit` | `k_fail = 6`: `WIT` | `k_fail = 6`: `no_wit` | Who Wins & Why |
|---|---:|---:|---:|---:|---|
| `cross_width` (25) | 96.0% / 96.0% | **100.0% / 100.0%** | 96.0% / 96.0% | **96.0% / 100.0%** | **`no_wit`** (`+4.0%` `pass@4`) |
| `unary_bithack` (40) | 87.5% / 90.0% | **92.5% / 100.0%** | 82.5% / 85.0% | **90.0% / 97.5%** | **`no_wit`** (**`+12.5%` `pass@4`** — long hex `WIT`s hurt) |
| `modular_cut` (10) | 60.0% / 60.0% | **90.0% / 90.0%** | 70.0% / 70.0% | 70.0% / 70.0% | **`no_wit`** (`+30%` at `k=4, 5` — shortest context) |
| **`multi_arg_dag` (25)** | **84.0% / 92.0%** | 64.0% / 68.0% | **60.0% / 64.0%** | 48.0% / 56.0% | **`WIT`** (**`+24%` `pass@4` at `k=5`, `+8%` at `k=6`**!) |

---

## 4. Scientific Verdict: Neither Pure Hypothesis A Nor Pure Hypothesis B — A Mechanistic Split Validating Hybrid Recency-Bounded `WIT`

Experiment 07 resolves the `WIT` vs. `no_wit` question cleanly and unexpectedly: **both effects are real, and they dominate different failure regimes**:

1. **Where `no_wit` clearly wins (supporting Hypothesis B):**
   - **Deep failure scaling (`k_fail = 4 → 6`):** `grpo_v3_no_wit` holds **`0.00%` greedy `E_TERM` all the way through `k_fail = 6`** (vs. `WIT`'s `1.22%` greedy / `1.60%` `k=4`), beats `WIT` by **`+4.0%` overall `pass@4`** (`85.0%` vs. `81.0%`) and **`+12.5%` on `unary_bithack`** (`97.5%` vs. `85.0%`), saves **`-102` prompt tokens** (`567` vs. `669`), runs **`14%` faster** (`190.9s` vs. `223.1s`), and uses **`16%–23%` less VRAM** (`2.49 GB` vs. `2.96 GB` at `k_fail = 6`).
   - **Live RL exploration stability & Frozen OOD:** Stripping `WIT` cut RL `E_TERM` syntax errors by **`95.5%`** (`269 → 12`), unlocked **`+72%` more live post-`BACK` recoveries** (`43` vs. `25`), achieved the best Frozen OOD 60 score (**`11.7%` greedy & `pass@4`**), and cut Frozen OOD `dup_ban` by **`-62%`**.

2. **Where `WIT` genuinely pays off (supporting Hypothesis A):**
   - **Shallow/moderate-depth compositional disambiguation (`k_fail = 1–3` & multi-input DAGs):** `WIT` gave `grpo_v3` its **`+14.2%` greedy / `+10.7%` `pass@4` Rung-1 OOD jump** (`r1_bor_bor_mul_pow2`: `25% → 100%`), held `75.0%` vs. `50.0%` on `ood_bithack_mask_compose` under forced recovery, hit **`100.0%` at `k_fail = 3`** (vs. `98.0%`), kept lower `repeat_wrong` at `k_fail = 4–5` (`0.0%–1.0%` vs. `1.0%–3.0%`), and dramatically outperformed `no_wit` on **`multi_arg_dag` at `k_fail = 5–6` (`+24%` / `+8%` `pass@4`)** where concrete multi-argument `(x, y)` counterexamples distinguish structurally similar wrong DAGs.

3. **Architectural Implication (Refining [`docs/BACKLOG.md`](../BACKLOG.md)):**
   - The true bottleneck of full v11 `WIT` is **not** showing a counterexample on the latest mistake — it is **unbounded `O(k_fail)` accumulation** of stale hex `WIT [...]` clauses across 4–6 historical `BAN` tombstones.
   - This directly promotes **Recency-Bounded `WIT` (keep `WIT [...]` only on the latest `1` `BAN` in Zone 2, strip `WIT` from older `BAN`s)** from a speculative idea to the **top-priority protocol upgrade** for Milestone 5 (Track B / Lean 4 `MetaM`) and deeper OOD search: it preserves fresh counterexample disambiguation for `multi_arg_dag` / `k_fail = 1–3` / RL discovery while bounding witness context to `O(1)` (`~20` tokens) so `k_fail = 4–6` retains `no_wit`'s `0.00%` `E_TERM`, speed, and VRAM scaling.

---

## 5. Full-Set Tight-CI Verification Pass (Greedy `k=1, T=0.0`, Exact Paired McNemar's Tests)

To eliminate small-`n` sampling noise from Sections 3B–3D (where Disjoint Rung-1 had `n=4/template`, Frozen OOD had `n=10/template`, and Deep ID `modular_cut` had `n=10`), we ran a dedicated full-set native greedy (`k=1, T=0.0`) evaluation pass (`4,080` episodes, `41m13s` on the RTX 2070 SUPER) via [`python/tracett_lm/fullset_eval.py`](../../python/tracett_lm/fullset_eval.py), saving per-problem pass/fail booleans to `checkpoints/exp07_fullset_eval.json` and computing **95% Wilson score confidence intervals** and **exact two-sided paired McNemar's tests** (discordant counts `b` = A passes / B fails vs. `c` = A fails / B passes).

```bash
.venv/bin/python -m tracett_lm.fullset_eval \
  --out-json checkpoints/exp07_fullset_eval.json \
  --batch-problems 20 --device cuda
```

### A. Full-Benchmark Headline Accuracies & 95% Wilson Confidence Intervals

| Benchmark (Full Set) | `sft_v2` (`WIT`) | `grpo_v3` (`WIT`) | `sft_v2_no_wit` | `grpo_v3_no_wit` |
|---|---|---|---|---|
| **Frozen ID `500`** (`125×4`) | `491/500` **98.2%** `[96.6, 99.1]` *(0.17% E_TERM, 256.2 tok)* | `492/500` **98.4%** `[96.9, 99.2]` *(0.03% E_TERM, 244.8 tok)* | `483/500` **96.6%** `[94.6, 97.9]` *(0.00% E_TERM, 252.2 tok)* | `483/500` **96.6%** `[94.6, 97.9]` *(0.00% E_TERM, 250.6 tok)* |
| **Disjoint Rung-1 `140`** (`20×7`) | `101/140` **72.1%** `[64.2, 78.9]` *(0.35% E_TERM, 51 dup)* | `112/140` **80.0%** `[72.6, 85.8]` *(**0.00%** E_TERM, 43 dup)* | `92/140` **65.7%** `[57.5, 73.1]` *(0.00% E_TERM, 47 dup)* | `96/140` **68.6%** `[60.5, 75.7]` *(0.08% E_TERM, **32** dup)* |
| **Full Frozen OOD `180`** (`30×6`) | `18/180` **10.0%** `[6.4, 15.3]` *(4.85% E_TERM, 177 dup, 130 back)* | `21/180` **11.7%** `[7.8, 17.2]` *(0.09% E_TERM, 124 dup, 131 back)* | `20/180` **11.1%** `[7.3, 16.5]` *(0.35% E_TERM, 171 dup, 150 back)* | `23/180` **12.8%** `[8.7, 18.4]` *(0.09% E_TERM, **111** dup, 140 back)* |
| **Deep ID `200` (`k_fail=4`, `50×4`)** | — | `183/200` **91.5%** `[86.8, 94.6]` *(0.27% E_TERM, 0.0% rep, 515.3 tok, 2.11 ep/s, 1.18 GB)* | — | `193/200` **96.5%** `[93.0, 98.3]` *(**0.00%** E_TERM, 1.0% rep, **443.6** tok, **2.59 ep/s**, **0.96 GB**)* |
| **Deep ID `200` (`k_fail=6`, `50×4`)** | — | `153/200` **76.5%** `[70.2, 81.8]` *(1.01% E_TERM, **1.0%** rep, 674.6 tok, 0.97 ep/s, 1.63 GB)* | — | `150/200` **75.0%** `[68.6, 80.5]` *(**0.57%** E_TERM, 3.5% rep, **573.3** tok, **1.36 ep/s**, **1.18 GB**)* |

### B. Exact Two-Sided Paired McNemar's Tests (Headline Comparisons)

| Benchmark | Comparison (A vs. B) | Rate A vs. Rate B | Delta (A − B) | Discordant (`b` / `c`) | Exact `p`-value | Verdict |
|---|---|---:|---:|---:|---:|---|
| **Frozen ID `500`** | `grpo_v3` vs. `sft_v2` (`WIT` RL) | 98.4% vs. 98.2% | +0.2% | `2 / 1` | `1.000` | Zero ID regression |
| | `grpo_v3_no_wit` vs. `sft_v2_no_wit` (`no_wit` RL) | 96.6% vs. 96.6% | 0.0% | `1 / 1` | `1.000` | Zero ID regression |
| | **`grpo_v3` (`WIT`) vs. `grpo_v3_no_wit`** | **98.4% vs. 96.6%** | **+1.8%** | **`10 / 1`** | **`0.0117`** | **Significant `WIT` win (`p < 0.05`)** |
| | `sft_v2` (`WIT`) vs. `sft_v2_no_wit` | 98.2% vs. 96.6% | +1.6% | `9 / 1` | **`0.0215`** | **Significant `WIT` win (`p < 0.05`)** |
| **Disjoint Rung-1 `140`** | **`grpo_v3` vs. `sft_v2` (`WIT` RL lift)** | **80.0% vs. 72.1%** | **+7.9%** | **`11 / 0`** | **`0.00098`** | **Highly significant RL lift (`p < 0.001`)** |
| | `grpo_v3_no_wit` vs. `sft_v2_no_wit` (`no_wit` RL lift) | 68.6% vs. 65.7% | +2.9% | `4 / 0` | `0.125` | Positive (`4/0`), not significant |
| | **`grpo_v3` (`WIT`) vs. `grpo_v3_no_wit`** | **80.0% vs. 68.6%** | **+11.4%** | **`16 / 0`** | **`3.05e-5`** | **Overwhelming `WIT` win (`p < 1e-4`)** |
| | `sft_v2` (`WIT`) vs. `sft_v2_no_wit` | 72.1% vs. 65.7% | +6.4% | `11 / 2` | **`0.0225`** | **Significant `WIT` win (`p < 0.05`)** |
| **Frozen OOD `180`** | `grpo_v3` vs. `sft_v2` (`WIT` RL lift) | 11.7% vs. 10.0% | +1.7% | `4 / 1` | `0.375` | Not significant (`E_TERM` `4.85% → 0.09%`) |
| | `grpo_v3_no_wit` vs. `sft_v2_no_wit` (`no_wit` RL lift) | 12.8% vs. 11.1% | +1.7% | `3 / 0` | `0.250` | Not significant (`dup_ban` `-35%`) |
| | `grpo_v3` (`WIT`) vs. `grpo_v3_no_wit` | 11.7% vs. 12.8% | -1.1% | `0 / 2` | `0.500` | **Statistical tie** |
| **Deep ID `200` (`k=4`)** | `grpo_v3` (`WIT`) vs. `grpo_v3_no_wit` | 91.5% vs. **96.5%** | -5.0% | `7 / 17` | `0.0639` | Borderline overall; **`modular_cut` `p = 0.0039`** |
| **Deep ID `200` (`k=6`)** | `grpo_v3` (`WIT`) vs. `grpo_v3_no_wit` | 76.5% vs. 75.0% | +1.5% | `21 / 18` | `0.749` | Overall tie (opposite family effects cancel) |

### C. Full-Set Per-Family / Per-Template Breakdowns & Paired `p`-Values

#### 1. Frozen ID `500` (`n = 125` per family)
| Family (`n=125`) | `sft_v2` | `grpo_v3` (`WIT`) | `sft_v2_no_wit` | `grpo_v3_no_wit` | `WIT` vs. `no_wit` RL (`b/c`, `p`) |
|---|---:|---:|---:|---:|---|
| `cross_width` | 125/125 (100.0%) | 125/125 (100.0%) | 125/125 (100.0%) | 125/125 (100.0%) | `0/0`, `p=1.0` |
| `modular_cut` | 121/125 (96.8%) | **121/125 (96.8%)** | 117/125 (93.6%) | 116/125 (92.8%) | `5/0`, `p=0.0625` |
| `multi_arg_dag` | 125/125 (100.0%) | 125/125 (100.0%) | 124/125 (99.2%) | 124/125 (99.2%) | `1/0`, `p=1.0` |
| `unary_bithack` | 120/125 (96.0%) | **121/125 (96.8%)** | 117/125 (93.6%) | 118/125 (94.4%) | `4/1`, `p=0.375` |

#### 2. Disjoint Rung-1 `140` (`n = 20` per template) & Full Frozen OOD `180` (`n = 30` per template)
| Template | `sft_v2` | `grpo_v3` (`WIT`) | `sft_v2_no_wit` | `grpo_v3_no_wit` | `WIT` RL (`b/c`, `p`) | `WIT` vs. `no_wit` RL (`b/c`, `p`) |
|---|---:|---:|---:|---:|---|---|
| `ood_bithack_mask_compose` (R1 `n=20`) | 11/20 (55.0%) | **14/20 (70.0%)** | 12/20 (60.0%) | 13/20 (65.0%) | `3/0`, `p=0.25` | `1/0`, `p=1.0` |
| **`r1_bor_bor_mul_pow2` (R1 `n=20`)** | 10/20 (50.0%) | **18/20 (90.0%)** | 4/20 (20.0%) | 6/20 (30.0%) | **`8/0`, `p=0.0078`** | **`12/0`, `p=0.00049`** |
| `r1_bxor_bxor_mul_pow2` (R1 `n=20`) | 20/20 (100.0%) | **20/20 (100.0%)** | 18/20 (90.0%) | 18/20 (90.0%) | `0/0`, `p=1.0` | `2/0`, `p=0.50` |
| `r1_sub_add_mul_pow2` (R1 `n=20`) | 20/20 (100.0%) | **20/20 (100.0%)** | 18/20 (90.0%) | 19/20 (95.0%) | `0/0`, `p=1.0` | `1/0`, `p=1.0` |
| `r1_add_add_const_fold`, `r1_relu_sub_c` (`n=20`) | 20/20 (100.0%) | 20/20 (100.0%) | 20/20 (100.0%) | 20/20 (100.0%) | `0/0`, `p=1.0` | `0/0`, `p=1.0` |
| `r1_div_pow2_add_add_fold` (R1 `n=20`) | 0/20 (0.0%) | 0/20 (0.0%) | 0/20 (0.0%) | 0/20 (0.0%) | `0/0`, `p=1.0` | `0/0`, `p=1.0` |
| `ood_bithack_mask_compose` (OOD `n=30`) | 16/30 (53.3%) | **20/30 (66.7%)** | 17/30 (56.7%) | **20/30 (66.7%)** | `4/0`, `p=0.125` | `0/0`, `p=1.0` (exact tie) |
| `ood_shift_add_const_fold` (OOD `n=30`) | 0/30 (0.0%) | 0/30 (0.0%) | 1/30 (3.3%) | 1/30 (3.3%) | `0/0`, `p=1.0` | `0/1`, `p=1.0` |
| `ood_triple_const_fold` (OOD `n=30`) | 2/30 (6.7%) | 1/30 (3.3%) | 2/30 (6.7%) | 2/30 (6.7%) | `0/1`, `p=1.0` | `0/1`, `p=1.0` |
| Remaining 3 Frozen OOD templates (`n=30`) | 0/30 (0.0%) | 0/30 (0.0%) | 0/30 (0.0%) | 0/30 (0.0%) | `0/0`, `p=1.0` | `0/0`, `p=1.0` |

#### 3. Expanded Deep ID Forced Recovery (`n = 200`, `50` per family × `4`, `post_back`)
| Depth & Family (`n=50`) | `grpo_v3` (`WIT`) (95% CI) | `grpo_v3_no_wit` (95% CI) | Delta (`WIT − no_wit`) | Discordant (`b/c`) | Exact `p`-value |
|---|---:|---:|---:|---:|---:|
| **`k_fail = 4` — Overall (`n=200`)** | 183/200 (91.5%) `[86.8, 94.6]` | **193/200 (96.5%)** `[93.0, 98.3]` | -5.0% | `7 / 17` | `0.0639` |
| — `cross_width` | 46/50 (92.0%) `[81.2, 96.8]` | **50/50 (100.0%)** `[92.9, 100.0]` | -8.0% | `0 / 4` | `0.125` |
| — **`modular_cut`** | 41/50 (82.0%) `[69.2, 90.2]` | **50/50 (100.0%)** `[92.9, 100.0]` | **-18.0%** | **`0 / 9`** | **`0.00391`** |
| — `multi_arg_dag` | 46/50 (92.0%) `[81.2, 96.8]` | 45/50 (90.0%) `[78.6, 95.7]` | +2.0% | `5 / 4` | `1.000` |
| — `unary_bithack` | **50/50 (100.0%)** `[92.9, 100.0]` | 48/50 (96.0%) `[86.5, 98.9]` | +4.0% | `2 / 0` | `0.500` |
| **`k_fail = 6` — Overall (`n=200`)** | 153/200 (76.5%) `[70.2, 81.8]` | 150/200 (75.0%) `[68.6, 80.5]` | +1.5% | `21 / 18` | `0.749` |
| — `cross_width` | 44/50 (88.0%) `[76.2, 94.4]` | **46/50 (92.0%)** `[81.2, 96.8]` | -4.0% | `3 / 5` | `0.727` |
| — `modular_cut` | 37/50 (74.0%) `[60.4, 84.1]` | 37/50 (74.0%) `[60.4, 84.1]` | 0.0% | `1 / 1` | `1.000` |
| — **`multi_arg_dag`** | **31/50 (62.0%)** `[48.2, 74.1]` | 21/50 (42.0%) `[29.4, 55.8]` | **+20.0%** | **`15 / 5`** | **`0.0414`** |
| — `unary_bithack` | 41/50 (82.0%) `[69.2, 90.2]` | **46/50 (92.0%)** `[81.2, 96.8]` | -10.0% | `2 / 7` | `0.180` |

### D. What Changed vs. What Strengthened at Full `n`

1. **`WIT`'s advantage on clean ID & Rung-1 OOD is statistically rock-solid:**
   - What looked like a `98.0%` tie on `ID100` separated cleanly on **Frozen ID `500`**: `grpo_v3` (`WIT`) reached **`98.4%` (`492/500`)** vs. `grpo_v3_no_wit`'s `96.6%` (`483/500`, **`b=10, c=1, p = 0.0117`**), with zero RL regression in either arm (`p = 1.0`).
   - On **Disjoint Rung-1 `140`**, `WIT` RL delivered a highly significant **`+7.9%` lift (`72.1% → 80.0%`, `b=11, c=0, p = 0.00098`)** — driven by `r1_bor_bor_mul_pow2` (`50% → 90%`, `b=8, c=0, p = 0.0078`) — and outperformed `grpo_v3_no_wit` by **`+11.4%` (`80.0%` vs. `68.6%`, `b=16, c=0, p = 3.05e-5`)**.
2. **The small-`n` `OOD60` lead for `no_wit` was noise:** On **Full Frozen OOD `180`**, `grpo_v3` (`11.7%`) and `grpo_v3_no_wit` (`12.8%`) are a **statistical tie (`b=0, c=2, p = 0.50`)** — both hit the exact same `20/30` (`66.7%`) on `ood_bithack_mask_compose`, and `ood_shift_add_const_fold`'s earlier `9.1%` (`1/11`) shrank to a single problem (`1/30 = 3.3%`).
3. **Both halves of the Deep-ID mechanistic split reached statistical significance (`n = 50/family`):**
   - At **`k_fail = 4`**, `no_wit` significantly outperformed `WIT` on **`modular_cut` (`100.0%` vs. `82.0%`, `b=0, c=9, p = 0.00391`)**, driving a `+5.0%` overall advantage (`96.5%` vs. `91.5%`, `p = 0.0639`) with `0.00%` `E_TERM`, **`+23%` higher throughput** (`2.59` vs. `2.11 ep/s`), and **`-19%` VRAM**.
   - At **`k_fail = 6`**, **`WIT` significantly outperformed `no_wit` on `multi_arg_dag` (`62.0%` vs. `42.0%`, `b=15, c=5, p = 0.0414`)**, cancelling `no_wit`'s `+10%` `unary_bithack` edge (`92%` vs. `82%`, `p = 0.180`) into an overall greedy tie (`76.5%` vs. `75.0%`, `p = 0.749`) — while `no_wit` still ran **`+40%` faster** (`1.36` vs. `0.97 ep/s`), saved **`-101` tokens**, cut `E_TERM` by **`-44%`**, and used **`-27%` less VRAM** (`1.18` vs. `1.63 GB`).
4. **Bottom line:** Full-set paired statistics decisively confirm that **keeping `WIT` matters for accuracy** (`p = 0.0117` ID, `p = 3.05e-5` Rung-1 OOD, `p = 0.0414` deep `multi_arg_dag`), while **pruning stale historical `WIT`s matters for long-prefix / deep-search robustness and efficiency** (`p = 0.0039` `modular_cut` at `k_fail=4`, `+40%` speed & `-27%` VRAM at `k_fail=6`) — making **Recency-Bounded `WIT` (latest 1 `BAN` in Zone 2)** the clear winning synthesis.
