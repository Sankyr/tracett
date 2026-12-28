# Experiment 08 — Gated 2×2 MUDD + XSA Architecture Ablation on `data/sft_v2/`

- **Date:** 2026-12-27
- **Hardware:** NVIDIA GeForce RTX 2070 SUPER (8 GB VRAM, WSL2 Ubuntu 26.04, PyTorch `2.16.0+cu132`, Triton `3.9.0`)
- **Dataset:** Identical `data/sft_v2/` (`20,000` train / `1,000` val, `9,477` packed `1024`-token blocks at `96.8%` efficiency = `77,635,584` packed tokens over `8` epochs / `2,376` steps, `seed=42`)
- **2×2 Factorial Checkpoints Trained & Evaluated (100% Native 3-Zone + `WIT`, Greedy `k=1, T=0.0`):**
  - `MUDD + XSA` (`checkpoints/sft_v2_12l_256d.pt`, `9,999,694` params)
  - `Plain` (`checkpoints/sft_v2_plain_12l_256d.pt`, `--no-mudd --no-xsa`, `9,706,496` params)
  - `MUDD-only` (`checkpoints/sft_v2_mudd_only_12l_256d.pt`, `--no-xsa`, `9,999,694` params)
  - `XSA-only` (`checkpoints/sft_v2_xsa_only_12l_256d.pt`, `--no-mudd`, `9,706,496` params)
- **Full JSON Artifact (training curves, per-problem outcomes, Wilson CIs, paired McNemar's tests):** `checkpoints/exp08_mudd_xsa_ablation.json`

---

## 1. Motivation & 2-Stage Gated Protocol

TraceTT's `12l_256d` model inherited two WikiText-103 architectural additions from `docs/archive/model_template.py`:
1. **MUDD Connections (`use_mudd=True`, `+293,198` params):** Multiway dynamic dense cross-layer residual connections producing decoupled Q/K/V/R streams from all prior layer states.
2. **Exclusive Self-Attention (`use_xsa=True`, `0` extra params):** Per-head orthogonal projection removing self-value leakage.

Experiment 08 tested whether MUDD and XSA genuinely help formal symbolic synthesis, OOD generalization, deep-failure robustness, and anti-`BAN`-copying (`repeat_wrong`) — or whether a plain RoPE + QK-Norm + SwiGLU transformer (`--no-mudd --no-xsa`) matches accuracy while running faster and leaner during KV-cached rollouts.

### Stage-1 Gate Result (`MUDD + XSA` vs. `Plain`) → **TRIGGERED Stage 2 (7 Criteria Fired)**
Stage 1 revealed a dramatic, statistically significant **regime reversal** between clean/shallow synthesis and extreme depth extrapolation (`k_fail = 6`), firing 7 separate Stage-2 triggers:
- `rung1_140`: **`Plain` beat `MUDD + XSA` by `+6.4%`** (`78.6%` vs. `72.1%`, `b=2, c=11, p = 0.0225`).
- `deep_id_200 (k_fail=4)`: `Plain` led by `+3.5%` (`92.0%` vs. `88.5%`, `p = 0.144`).
- `deep_id_200 (k_fail=6)`: **`MUDD + XSA` beat `Plain` by `+12.5%`** (`75.5%` vs. `63.0%`, `b=37, c=12, p = 0.00047`), driven by **`multi_arg_dag` (`+30.0%`, `p = 0.00149`)** and **`cross_width` (`+24.0%`, `p = 0.00183`)**, with `4.3×` fewer `E_TERM` syntax errors (`2.41%` vs. `10.48%`).

Accordingly, we ran Stage 2 (`mudd_only` and `xsa_only`) to cleanly isolate the main effects and interaction term of MUDD and XSA.

---

## 2. Training Convergence, Throughput, & VRAM (2×2 Factorial)

All 4 checkpoints used identical SFT hyperparameters (`--arch 12l_256d --epochs 8 --batch-size 16 --grad-accum 2 --block-size 1024 --eval-interval 250 --compile --device cuda --seed 42`):

| Variant | Params | Wall-Clock | Throughput (`tok/s`) | Peak Train VRAM | Step 250 | Step 500 | Step 1000 | Step 1750 | Step 2000 | **Final `val_loss`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`MUDD + XSA`** | 9,999,694 | 27m10s | 47,629 | 6.28 GB | 0.1108 | 0.0346 | 0.0247 | 0.0217 | 0.0201 | 0.0194 |
| **`MUDD-only`** (`--no-xsa`) | 9,999,694 | 30m05s | 43,011 | 5.97 GB | **0.0893** | 0.0346 | **0.0245** | 0.0230 | 0.0201 | 0.0195 |
| **`XSA-only`** (`--no-mudd`) | **9,706,496** | 17m10s | 75,374 | 2.65 GB | 0.1572 | 0.0382 | 0.0253 | **0.0212** | **0.0195** | **0.0184** |
| **`Plain`** (`--no-mudd --no-xsa`) | **9,706,496** | **16m48s** | **77,019** | **2.33 GB** | 0.1288 | 0.0358 | 0.0246 | 0.0215 | 0.0198 | **0.0184** |

- **Exact additive training VRAM breakdown:** `Plain` (`2.33 GB`) + `XSA` (`+0.32 GB`) + `MUDD` (`+3.64 GB`) = `6.29 GB` (measured `6.28 GB`). Storing all prior layer states for MUDD's dense cross-layer connections causes **`2.7×` higher training VRAM** and **`1.62×` slower SFT training**.
- **Convergence crossover:** MUDD warms up noticeably faster through Step 250 (`0.0893` / `0.1108` vs. `0.1288` / `0.1572`), but both non-MUDD variants (`Plain` and `XSA-only`) overtake MUDD after Step 1,750 and finish **`-0.0010` (`-5.2%` relative) lower in final `val_loss`** (`0.0184` vs. `0.0194`–`0.0195`).

---

## 3. Full-Set Greedy Accuracy, 95% Wilson CIs, & Rollout Systems Metrics

Evaluated natively (`3-Zone + WIT`, greedy `k=1, T=0.0`, `batch_problems=20`) using [`python/tracett_lm/fullset_eval.py`](../../python/tracett_lm/fullset_eval.py) (`seed=202707`), reusing `sft_v2`'s cached full-set outcomes for ID `500`, Rung-1 `140`, and OOD `180`:

### A. Headline Accuracies & 95% Wilson CIs

| Benchmark | `MUDD + XSA` (`sft_v2`) | `MUDD-only` (`--no-xsa`) | `XSA-only` (`--no-mudd`) | `Plain` (`--no-mudd --no-xsa`) |
|---|---|---|---|---|
| **Frozen ID `500`** (`125×4`) | `491/500` **98.2%** `[96.6, 99.1]` *(0.17% E_TERM)* | `495/500` **99.0%** `[97.7, 99.6]` *(0.10% E_TERM)* | `492/500` **98.4%** `[96.9, 99.2]` *(**0.00%** E_TERM)* | `489/500` **97.8%** `[96.1, 98.8]` *(**0.00%** E_TERM)* |
| **Disjoint Rung-1 `140`** (`20×7`) | `101/140` **72.1%** `[64.2, 78.9]` *(0.35% E_TERM)* | `57/140` **40.7%** `[32.9, 49.0]` *(0.96% E_TERM)* | `79/140` **56.4%** `[48.2, 64.4]` *(0.07% E_TERM)* | `110/140` **78.6%** `[71.1, 84.6]` *(**0.00%** E_TERM)* |
| **Full Frozen OOD `180`** (`30×6`) | `18/180` **10.0%** `[6.4, 15.3]` *(4.85% E_TERM)* | `7/180` **3.9%** `[1.9, 7.8]` *(0.97% E_TERM)* | `23/180` **12.8%** `[8.7, 18.4]` *(**0.00%** E_TERM)* | `22/180` **12.2%** `[8.2, 17.8]` *(0.40% E_TERM)* |
| **Deep ID `200` (`k_fail=4`, `50×4`)** | `177/200` **88.5%** `[83.3, 92.2]` *(**1.77%** E_TERM, **0.0%** rep)* | `175/200` **87.5%** `[82.2, 91.4]` *(1.95% E_TERM, **0.0%** rep)* | `183/200` **91.5%** `[86.8, 94.6]` *(5.43% E_TERM, 1.5% rep)* | `184/200` **92.0%** `[87.4, 95.0]` *(3.42% E_TERM, 0.5% rep)* |
| **Deep ID `200` (`k_fail=6`, `50×4`)** | `151/200` **75.5%** `[69.1, 80.9]` *(**2.41%** E_TERM, 2.5% rep)* | `107/200` **53.5%** `[46.6, 60.3]` *(10.80% E_TERM, 2.0% rep)* | `131/200` **65.5%** `[58.7, 71.7]` *(7.32% E_TERM, 3.0% rep)* | `126/200` **63.0%** `[56.1, 69.4]` *(10.48% E_TERM, **1.0%** rep)* |

### B. KV-Cached Rollout Throughput (`ep/s`) & Peak Inference VRAM (`batch_problems=20`)

| Metric | `MUDD + XSA` | `MUDD-only` | `XSA-only` | `Plain` | `Plain` vs. `MUDD + XSA` |
|---|---:|---:|---:|---:|---:|
| **Frozen ID `500` throughput** | 2.17 ep/s (`230.5s`) | 2.32 ep/s (`215.8s`) | 4.09 ep/s (`122.2s`) | **4.75 ep/s** (`105.2s`) | **`2.19×` faster** |
| **Disjoint Rung-1 `140` throughput** | 2.55 ep/s (`54.9s`) | 1.70 ep/s (`82.1s`) | 2.64 ep/s (`53.0s`) | **5.07 ep/s** (`27.6s`) | **`1.99×` faster** |
| **Frozen OOD `180` throughput** | 1.16 ep/s (`155.2s`) | 1.00 ep/s (`180.7s`) | 1.90 ep/s (`94.9s`) | **2.20 ep/s** (`82.0s`) | **`1.89×` faster** |
| **Deep ID `k_fail=4` throughput / VRAM** | 1.86 ep/s / 1.22 GB | 1.35 ep/s / 1.38 GB | **3.09 ep/s / 0.89 GB** | 2.98 ep/s / 0.90 GB | **`1.60×` faster, `-27%` VRAM** |
| **Deep ID `k_fail=6` throughput / VRAM** | 0.88 ep/s / 1.73 GB | 0.75 ep/s / 1.84 GB | **1.25 ep/s / 1.36 GB** | 1.12 ep/s / 1.36 GB | **`1.27×` faster, `-21%` VRAM** |

---

## 4. Exact Paired McNemar's Tests & Per-Family Mechanistic Attribution

### A. Overall Paired Comparisons (`b` / `c`, Exact Two-Sided `p`)

| Benchmark | `MUDD+XSA` vs. `Plain` | `MUDD+XSA` vs. `MUDD-only` | `MUDD+XSA` vs. `XSA-only` | `Plain` vs. `MUDD-only` | `Plain` vs. `XSA-only` |
|---|---|---|---|---|---|
| **Frozen ID `500`** | `+0.4%` (`6/4`, `p=0.754`) | `-0.8%` (`3/7`, `p=0.344`) | `-0.2%` (`4/5`, `p=1.000`) | `-1.2%` (`3/9`, `p=0.146`) | `-0.6%` (`3/6`, `p=0.508`) |
| **Disjoint Rung-1 `140`** | **`-6.4%` (`2/11`, `p=0.0225`)** | **`+31.4%` (`45/1`, `p=1.3e-12`)** | **`+15.7%` (`26/4`, `p=5.9e-5`)** | **`+37.9%` (`53/0`, `p=2.2e-16`)** | **`+22.1%` (`32/1`, `p=7.9e-9`)** |
| **Frozen OOD `180`** | `-2.2%` (`1/5`, `p=0.219`) | **`+6.1%` (`15/4`, `p=0.0192`)** | `-2.8%` (`3/8`, `p=0.227`) | **`+8.3%` (`17/2`, `p=0.00073`)** | `-0.6%` (`3/4`, `p=1.000`) |
| **Deep ID `200` (`k=4`)** | `-3.5%` (`5/12`, `p=0.144`) | `+1.0%` (`12/10`, `p=0.832`) | `-3.0%` (`6/12`, `p=0.238`) | `+4.5%` (`15/6`, `p=0.078`) | `+0.5%` (`8/7`, `p=1.000`) |
| **Deep ID `200` (`k=6`)** | **`+12.5%` (`37/12`, `p=0.00047`)** | **`+22.0%` (`51/7`, `p=2.4e-9`)** | **`+10.0%` (`32/12`, `p=0.00366`)** | **`+9.5%` (`26/7`, `p=0.00132`)** | `-2.5%` (`18/23`, `p=0.533`) |

### B. Deep ID `k_fail = 6` Per-Family Attribution (`n = 50` per Family)

| Family (`n=50`) | `MUDD + XSA` | `MUDD-only` | `XSA-only` | `Plain` | Attribution Mechanism |
|---|---:|---:|---:|---:|---|
| **`cross_width`** | **45/50 (90.0%)** | 31/50 (62.0%) | **42/50 (84.0%)** | 33/50 (66.0%) | **Pure XSA effect:** `XSA-only > Plain` (`+18%`, `b=4/c=13`, **`p = 0.049`**); `MUDD+XSA ≈ XSA-only` (`p = 0.508`) |
| **`multi_arg_dag`** | **30/50 (60.0%)** | 3/50 (6.0%) | 12/50 (24.0%) | 15/50 (30.0%) | **Super-additive `MUDD × XSA` synergy:** `MUDD+XSA` doubles `Plain` (**`p = 0.00149`**), `2.5×` `XSA-only` (**`p = 4.0e-5`**), `10×` `MUDD-only` (**`p = 1.5e-8`**) |
| `modular_cut` | 35/50 (70.0%) | 39/50 (78.0%) | 39/50 (78.0%) | 37/50 (74.0%) | Statistical tie (all `p >= 0.125`) |
| `unary_bithack` | 41/50 (82.0%) | 34/50 (68.0%) | 38/50 (76.0%) | 41/50 (82.0%) | `MUDD+XSA` = `Plain` (`82%`), `MUDD-only` lags (`p = 0.065`) |

### C. Key Per-Template Rung-1 `140` Breakdown (`n = 20` per Template)

| Template (`n=20`) | `MUDD + XSA` | `MUDD-only` | `XSA-only` | `Plain` |
|---|---:|---:|---:|---:|
| `ood_bithack_mask_compose` | 11/20 (55.0%) | 3/20 (15.0%) | **14/20 (70.0%)** | **14/20 (70.0%)** |
| `r1_bor_bor_mul_pow2` | 10/20 (50.0%) | 3/20 (15.0%) | 7/20 (35.0%) | **18/20 (90.0%)** |
| `r1_sub_add_mul_pow2` | **20/20 (100.0%)** | 2/20 (10.0%) | 0/20 (0.0%) | 18/20 (90.0%) |
| `r1_relu_sub_c` | 20/20 (100.0%) | 10/20 (50.0%) | 20/20 (100.0%) | 20/20 (100.0%) |
| `r1_bxor_bxor_mul_pow2` | **20/20 (100.0%)** | 19/20 (95.0%) | 18/20 (90.0%) | **20/20 (100.0%)** |
| `r1_add_add_const_fold` | 20/20 (100.0%) | 20/20 (100.0%) | 20/20 (100.0%) | 20/20 (100.0%) |
| `r1_div_pow2_add_add_fold` | 0/20 (0.0%) | 0/20 (0.0%) | 0/20 (0.0%) | 0/20 (0.0%) |

---

## 5. Scientific Takeaways & Milestone 5 Architectural Recommendation

1. **MUDD without XSA is a severe overfitting trap — never use `--no-xsa` with MUDD:**
   - `MUDD-only` achieved the highest in-distribution score (`495/500 = 99.0%`) and fastest warmup (`0.0893` at step 250), but collapsed catastrophically out-of-distribution (`Rung-1`: `40.7%`, `p = 2.2e-16` vs. `Plain`; `Frozen OOD`: `3.9%`, `p = 0.00073`) and at `k_fail = 6` (`53.5%`, `multi_arg_dag` `6.0%`, `10.80%` `E_TERM`). Dense cross-layer skip connections without self-value suppression aggressively memorize ID syntax patterns and echo stale tokens under distribution shift.
2. **Real, statistically significant `MUDD × XSA` synergy exists specifically at extreme length extrapolation (`k_fail = 6`, `~684` tokens = `3×` training depth):**
   - On `cross_width` at `k_fail = 6`, **XSA alone** accounts for `+18%` of the `+24%` rescue (`66% → 84% → 90%`, `p = 0.049`).
   - On `multi_arg_dag` at `k_fail = 6`, **neither MUDD alone (`6%`) nor XSA alone (`24%`) beats `Plain` (`30%`)**, yet **together `MUDD + XSA` doubles accuracy to `60.0%` (`p = 0.00149`)** and cuts `E_TERM` by **`4.3×` (`10.48% → 2.41%`)**. Stripping self-value leakage via XSA appears to convert MUDD's dense cross-layer paths into a clean long-range retrieval channel back to Zone-1 `L0` past 6 full `BAN + WIT` tombstones.
3. **Anti-`BAN`-copying (`repeat_wrong`) does NOT require XSA or MUDD:**
   - `Plain` actually had the **lowest** `repeat_wrong` at `k_fail = 6` (**`1.0%`** vs. `2.5%` `MUDD+XSA`, `3.0%` `XSA-only`, `2.0%` `MUDD-only`) and `0.5%` at `k_fail = 4`. Anti-repetition comes from the 3-zone transactional `BAN` protocol itself.
4. **Recommendation for Milestone 5 (Track B / Lean 4 `MetaM`):**
   - **Adopt `Plain` (`--no-mudd --no-xsa`, RoPE + QK-Norm + SwiGLU) paired with Experiment 07's Recency-Bounded `WIT` as the Milestone 5 default:**
     - Recency-Bounded `WIT` keeps Zone-2 context bounded (`O(1)` witness tokens, inside the `<= 500`-token regime where `Plain` leads `MUDD + XSA` on `val_loss` `0.0184 vs. 0.0194`, Rung-1 OOD `78.6% vs. 72.1%` `p = 0.0225`, Frozen OOD `12.2% vs. 10.0%`, and `k_fail = 4` `92.0% vs. 88.5%`).
     - Meanwhile, `Plain` delivers **`2.7×` less training VRAM** (`2.33 GB` vs. `6.28 GB`, freeing ~4 GB on the 8 GB RTX 2070 SUPER for longer `2048`-token Lean 4 tactic traces or larger batches), **`1.62×` faster SFT**, and **`1.6×–2.2×` faster KV-cached RL rollouts** (roughly doubling GRPO throughput per GPU-hour).
   - **Re-enable `MUDD + XSA` together (never `MUDD` alone)** only if a future setting requires extreme `3×+` unbounded length extrapolation over dense multi-failure Zone-2 histories where recency pruning is disabled.
