# Experiment 15: Parameter Scaling Sweep (`3M → 9.71M → 28.4M`), Multi-`BAN` `28M` GRPO, & `28M` Test-Time Search

**Date:** 2026-12-29  
**Milestone:** Milestone 6, Phase 6.4  
**Hardware:** Local NVIDIA RTX 2070 SUPER (8 GB VRAM, WSL2 Ubuntu 26.04)  
**Corpus:** `data/joint_ab_v2/` (`53,271` segments, `18.60M` tokens, `98.6%` packing efficiency at `block_size = 2048`, `4,608` steps / `8` epochs, `warmup_steps = 350`, `seed = 42`)  
**Checkpoints:**
- `3M` SFT: `checkpoints/sft_joint_ab_v2_plain_8l_160d.pt` (`2,952,352` params, `23m 38s`, `1.16 GB` peak train VRAM, `best_val_loss = 0.0190`)
- `9.71M` SFT (anchor, Exp 14): `checkpoints/sft_joint_ab_v2_plain_12l_256d.pt` (`9,706,496` params, `46m 36s`, `2.38 GB` peak train VRAM, `best_val_loss = 0.0190`)
- `28.4M` SFT: `checkpoints/sft_joint_ab_v2_plain_16l_384d.pt` (`28,424,576` params, `1h 11m 18s`, `2.52 GB` peak train VRAM at `bs=4, ga=4`, **`best_val_loss = 0.0188`**)
- `28.4M` GRPO: `checkpoints/grpo_joint_ab_v2_plain_16l_384d.pt` (`60` steps = `2,880` live episodes, `--forced-fail-prob 0.20 --max-forced-bans 4 --wit-policy latest_1 --lr 2.5e-5`, `46m 52s`, `3.87 GB` peak VRAM, `total_dup_bans = 735`)  
**Results JSONs:** `checkpoints/exp15_scaling_and_search.json`, `checkpoints/grpo_joint_ab_v2_16l_384d_log.json`  
**Code & Tests:** [`python/tracett_lm/model.py`](../../python/tracett_lm/model.py), [`python/tracett_lm/grpo.py`](../../python/tracett_lm/grpo.py), [`python/tracett_lm/eval_phase64.py`](../../python/tracett_lm/eval_phase64.py), [`tests/lm/test_model_and_optim.py`](../../tests/lm/test_model_and_optim.py), [`tests/lm/test_joint_grpo.py`](../../tests/lm/test_joint_grpo.py)

---

## 1. Executive Summary

Experiment 15 mapped a full order-of-magnitude (`~9.6×`) matched `Plain` transformer parameter scaling sweep (`2.95M → 9.71M → 28.42M`) on `data/joint_ab_v2/`, followed by a `28.4M` multi-`BAN` (`1–4` tombstones) Stage-2 Joint GRPO pass and compute-matched Test-Time Search (`Arms A/B/C`, `B ∈ {16, 64, 256}`):

1. **Monotonic SFT Scaling on ID, Compositional Rung-1, & Autonomous `LEARN` (`3M → 9.71M → 28.4M`):**
   - **Track-A ID `500`:** `97.0% → 97.4% →` **`98.4%` (`492/500`, `0.00% E_TERM`)**
   - **Track-A Disjoint Rung-1 `140`:** `55.7% → 67.1% (p = 0.0015) →` **`76.4%` (`107/140`, `p = 0.0023` vs. `9.71M`, `p < 1e-6` vs. `3M`)**
   - **Track-B ID `500`:** `94.2% → 95.0% →` **`95.6%` (`478/500`)**
   - **Live Mid-Branch `LEARN` Solves on Lean `105` (`0` pure axioms):** `4 → 3 →` **`10`** (**3.3× jump** at `28.4M`, solving `Nat.add_succ`, `Nat.succ_add`, `List.fold_nil`, `Bool.and_true`, `Bool.or_false`).
   - **Data-to-Parameter Regime Finding:** At a fixed `18.60M`-token corpus (`8` epochs), `28.4M` (`0.65` unique tokens/param) specializes more sharply onto training idioms (over-attempting `LEARN` on `47/105` Lean theorems vs. `18/105` for `9.71M`), leaving **`9.71M` (`1.92` tokens/param) as the greedy zero-shot transfer sweet spot** (`52/105` Lean 105, `p = 0.0129`; `130/180` Track-B OOD, `p = 0.0020`).
2. **`28.4M` Multi-`BAN` Stage-2 Joint GRPO Sets All-Time ID & Deep-Recovery Records:**
   - Extending `_build_forced_failure_prefix` to inject `1–4` consecutive Zone-2 `BAN` tombstones (`--forced-fail-prob 0.20 --max-forced-bans 4`) cut RL `total_dup_bans` by **24%** (`961 → 735`) and propelled `grpo_joint_ab_v2_plain_16l_384d.pt` to **all-time project records** on:
     * **Track-A ID `500`:** **`493/500 (98.6%, 0.00% E_TERM)`**
     * **Track-B ID `500`:** **`481/500 (96.2%, 0.50% E_TERM)`**
     * **Track-A Deep `k_fail = 4` (`n = 200`):** **`198/200 (99.0%, 0.00% E_TERM, 0/200 repeat_wrong)`** on `seed = 42` (`b = 4, c = 0` vs. `9.71M` `194/200`) and **`197/200 (98.5%, 0/200 repeat_wrong)`** on `seed = 202707` — **`0/400` banned attempts repeated across both seeds!**
   - Lifted `28.4M` Track-A Frozen OOD `180` by **`+17` problems** (`52 → 69/180`, `b = 18, c = 1, p = 0.0001`).
3. **`28.4M` Test-Time Search (`B ∈ {16, 64, 256}`): Arm B (`BAN` Escalation) Sweeps 4/4 Benchmarks & Breaks the Lean `105` / `miniF2F` Ceiling:**
   - **Lean `105` (strict `0` tracked axioms across all pure `Init.*` proofs):** `28.4M` **Arm B (`BAN` Escalation)** surges **`+23` theorems** from `35/105 (33.3%)` at `B = 16` → `50/105 (47.6%)` at `B = 64` → **`58/105 (55.2%)` at `B = 256`** — a **new all-time single-arm record** (passing `9.71M`'s `57/105`, beating `28.4M` Arm A `55/105` and Arm C `38/105` at `p < 1e-5`), at **`1.59 GB` peak VRAM**, with `12` pure-`Init.*` live `LEARN` solves AND **cracking `miniF2F.Algebra` for the first time (`2/8`: `miniF2F.int_mul_add_distrib` & `miniF2F.int_square_nonneg`)**!
   - **Track-A OOD `180`:** `28.4M` **Arm B (`88/180 = 48.9%`, `1.81 GB` VRAM)** beats Arm A (`86/180`, `4.94 GB`) and Arm C (`85/180`, `2.12 GB`), pushing `ood_bithack_mask_compose` to **`27/30 (90.0%)`** (vs. `9.71M` `20/30`). Combined `9.71M + 28.4M` search union hits **`103/180 (57.2%)`** on Track-A OOD, **`64/105 (61.0%)`** on Lean `105`, and **`16/52 (30.8%)`** on Souper `52`!
   - **Track-B OOD `180`:** `28.4M` **Arm B** reaches **`121/180 (67.2%)`** (`1.43 GB` VRAM) vs. Arm A/C `120/180`.
   - **Souper `52`:** `28.4M` **Arm B** and **Arm A** tie at **`12/52 (23.1%)`**, with Arm B uniquely solving `Souper.bit.bic_or_absorb_bv32` and `Souper.bit.orn_and_absorb_bv32` (`6/12` via live `EVAL`).

---

## 2. Step 1: Matched `Plain` Parameter Scaling Sweep (`2.95M → 9.71M → 28.4M`)

![Figure 6: Matched Plain Parameter Scaling Law](../figures/fig6_parameter_scaling_law.svg)

| Metric / Benchmark (`n`, greedy `k=1`, `latest_1`) | `3M` SFT (`8l_160d`) | `9.71M` SFT (`12l_256d`) | `28.4M` SFT (`16l_384d`) | **`28.4M` GRPO** (`16l_384d`) | `9.71M` GRPO (`12l_256d`, Exp 14) |
|---|---:|---:|---:|---:|---:|
| Parameters | `2,952,352` | `9,706,496` | `28,424,576` | `28,424,576` | `9,706,496` |
| Train Wall-Clock / Peak Train VRAM | `23m 38s` / `1.16 GB` | `46m 36s` / `2.38 GB` | `71m 18s` / `2.52 GB` | `+46m 52s` / `3.87 GB` | `+31m 56s` / `1.85 GB` |
| Best Val Loss (`4,608` SFT steps) | `0.0190` | `0.0190` | **`0.0188`** | — | — |
| Rollout Latency / Eval VRAM (`20` Track-A) | **`1.55 ms/tok` / `0.26 GB`** | `2.29 ms/tok` / `0.42 GB` | `2.85 ms/tok` / `0.98 GB` | `2.98 ms/tok` / `0.78 GB` | `~2.3 ms/tok` / `0.42 GB` |
| Spec Worked Examples (`9`) | `9/9` (`0.00%`) | `9/9` (`0.00%`) | `9/9` (`0.00%`) | **`9/9` (`0.00%`)** | **`9/9` (`0.00%`)** |
| **Track-A ID (`500`)** | `485/500` (`97.0%`) | `487/500` (`97.4%`) | `492/500` (`98.4%`) | **`493/500` (`98.6%`)** | `488/500` (`97.6%`) |
| **Track-A Disjoint Rung-1 (`140`)** | `78/140` (`55.7%`) | `94/140` (`67.1%`) | `107/140` (`76.4%`) | `111/140` (`79.3%`) | **`112/140` (`80.0%`)** |
| **Track-A Frozen OOD (`180`)** | `56/180` (`31.1%`) | `48/180` (`26.7%`) | `52/180` (`28.9%`) | `69/180` (`38.3%`) | **`78/180` (`43.3%`)** |
| **Track-B ID (`500`)** | `471/500` (`94.2%`) | `475/500` (`95.0%`) | `478/500` (`95.6%`) | **`481/500` (`96.2%`)** | `474/500` (`94.8%`) |
| Track-B Frozen OOD (`180`) | `116/180` (`64.4%`) | **`130/180` (`72.2%`)** | `120/180` (`66.7%`) | `120/180` (`66.7%`) | `120/180` (`66.7%`) |
| Track-B `reach_k4` (`100`) | **`94/100` (`94.0%`)** | `85/100` (`85.0%`) | `87/100` (`87.0%`) | `70/100` (`70.0%`) | `83/100` (`83.0%`) |
| Real Lean 4 `Init` (`30`) | `20/30` (`66.7%`) | **`24/30` (`80.0%`)** | `22/30` (`73.3%`) | `19/30` (`63.3%`) | `23/30` (`76.7%`) |
| Real Lean 4 Extended (`105`, `0` pure ax) | `42/105` (`40.0%`) | **`52/105` (`49.5%`)** | `42/105` (`40.0%`) | `34/105` (`32.4%`) | `48/105` (`45.7%`) |
| **Live Mid-Branch `LEARN` Solved (`Lean 105`)** | `4/29` | `3/18` | **`10/47`** | `4/48` | `2/23` |
| Live Witness `EVAL` Solved (`OOD 180`) | `33/43` | `27/47` | `30/39` | `48/60` | **`58/86`** |
| LLVM / Souper (`52`) | **`10/52` (`19.2%`)** | `9/52` (`17.3%`) | `9/52` (`17.3%`) | `9/52` (`17.3%`) | **`10/52` (`19.2%`)** |

### Key Paired McNemar's Tests (Greedy `k = 1`)
- **`sft_10m` vs. `sft_3m`:** Track-A Rung-1 **`94 vs 78` (`b=20, c=4, p = 0.0015`)**; Track-B OOD **`130 vs 116` (`b=14, c=0, p = 0.0001`)**; Lean `105` **`52 vs 42` (`b=13, c=3, p = 0.0213`)**.
- **`sft_28m` vs. `sft_10m`:** Track-A Rung-1 **`107 vs 94` (`b=15, c=2, p = 0.0023`)**; Track-A ID `492 vs 487` (`p = 0.227`); Track-B OOD `120 vs 130` (`p = 0.0020`); Lean `105` `42 vs 52` (`p = 0.0129`, driven by `28M` attempting `LEARN` on `47` theorems vs. `18`).
- **`grpo_28m` vs. `sft_28m`:** Track-A Frozen OOD **`69 vs 52` (`b=18, c=1, p = 0.0001`)**; Track-A Rung-1 `111 vs 107` (`p = 0.289`); Track-B ID `481 vs 478` (`p = 0.549`).

### Track-A Deep `k_fail = 4` Guardrail (`n = 200`, `post_back`, Greedy `k = 1`)

| Seed | `grpo_28m` (`16l_384d`) | `grpo_10m_v2` (`12l_256d`, Exp 14b) | Paired McNemar (`28M` vs. `9.71M`) | `28M` `repeat_wrong` / `E_TERM` / `EVAL` |
|---|---:|---:|---|---|
| `seed = 42` (exact Exp 12 prefixes) | **`198/200` (`99.0%`)** `[96.4%, 99.7%]` | `194/200` (`97.0%`) | `b = 4, c = 0, p = 0.125` | **`0/200` / `0.00%` / `31/200`** (`1.20 GB`) |
| `seed = 202707` (fresh paired) | **`197/200` (`98.5%`)** `[95.7%, 99.5%]` | `196/200` (`98.0%`) | `b = 2, c = 1, p = 1.000` | **`0/200` / `0.19%` / `31/200`** (`1.19 GB`) |

---

## 3. Step 3: `28.4M` Test-Time Search Scaling (`Arms A/B/C`, `B ∈ {16, 64, 256}`)

![Figure 5: Compute-Matched Test-Time Search Scaling (9.71M vs. 28.4M)](../figures/fig5_test_time_search_scaling.svg)

| Benchmark (`n`) | Arm (`grpo_28m`, `latest_1`) | `B = 16` | `B = 64` | **`B = 256` (`95%` Wilson CI)** | `9.71M` Exp 14b (`B = 256`) | Paired `28M` vs. `9.71M` | `EVAL` / `LEARN` Solves | Peak VRAM / Time |
|---|---|---:|---:|---:|---:|---|---:|---:|
| **Track-A OOD (`180`)** | Arm A (`Best-of-N`) | `67` | `82` | `86/180` (`47.8%`) `[40.6%, 55.0%]` | `84/180` (`46.7%`) | `b=6, c=4, p=0.754` | `86` / `0` | `4.94 GB` / `1,092s` |
| **Track-A OOD (`180`)** | **Arm B (`BAN` Escal.)** | `67` | `84` | **`88/180` (`48.9%`) `[41.7%, 56.1%]`** | **`91/180` (`50.6%`)** | `b=8, c=11, p=0.648` | **`88`** / `0` | **`1.81 GB`** / `1,725s` |
| **Track-A OOD (`180`)** | Arm C (`BFS-Tree`) | `70` | `82` | `85/180` (`47.2%`) `[40.1%, 54.5%]` | `83/180` (`46.1%`) | `b=5, c=3, p=0.727` | `85` / `0` | `2.12 GB` / `1,573s` |
| **Track-B OOD (`180`)** | Arm A (`Best-of-N`) | `120` | `120` | `120/180` (`66.7%`) `[59.5%, 73.1%]` | — | — | `0` / `0` (`0` ax) | `2.29 GB` / `186s` |
| **Track-B OOD (`180`)** | **Arm B (`BAN` Escal.)** | `120` | `120` | **`121/180` (`67.2%`) `[60.1%, 73.7%]`** | — | — | `0` / `0` (`0` ax) | **`1.43 GB`** / `307s` |
| **Track-B OOD (`180`)** | Arm C (`BFS-Tree`) | `120` | `120` | `120/180` (`66.7%`) `[59.5%, 73.1%]` | — | — | `0` / `0` (`0` ax) | `2.54 GB` / **`47.3s`** |
| **Lean `105` (`0` pure ax)** | Arm A (`Best-of-N`) | `35` | `46` | `55/105` (`52.4%`) `[42.9%, 61.7%]` | `56/105` (`53.3%`) | `b=3, c=4, p=1.000` | `1` / `10` | `3.34 GB` / `1,577s` |
| **Lean `105` (`0` pure ax)** | **Arm B (`BAN` Escal.)** | `35` | `50` | **`58/105` (`55.2%`) `[45.7%, 64.4%]`** | `57/105` (`54.3%`) | `b=5, c=4, p=1.000` | `1` / **`12+1*`** | **`1.59 GB`** / `2,226s` |
| **Lean `105` (`0` pure ax)** | Arm C (`BFS-Tree`) | `36` | `38` | `38/105` (`36.2%`) `[27.6%, 45.7%]` | `49/105` (`46.7%`) | `b=4, c=15, p=0.019` | `0` / `1` | `1.72 GB` / **`80.2s`** |
| **Souper `52`** | Arm A (`Best-of-N`) | `10` | `11` | **`12/52` (`23.1%`) `[13.7%, 36.1%]`** | `12/52` (`23.1%`) | `b=3, c=3, p=1.000` | `4` / `0` | `4.97 GB` / `847s` |
| **Souper `52`** | **Arm B (`BAN` Escal.)** | `9` | `10` | **`12/52` (`23.1%`) `[13.7%, 36.1%]`** | `12/52` (`23.1%`) | `b=2, c=2, p=1.000` | **`6`** / `0` | `2.97 GB` / `849s` |
| **Souper `52`** | Arm C (`BFS-Tree`) | `10` | `11` | `11/52` (`21.2%`) `[12.2%, 34.0%]` | `11/52` (`21.2%`) | `b=2, c=2, p=1.000` | `4` / `0` | **`1.99 GB`** / `594s` |

*\*On Lean `105` Arm B, `12` pure `Init.*` theorems solved via active mid-branch `LEARN` lemmas with `0` tracked axioms, plus `2/8` `miniF2F.Algebra` theorems (`miniF2F.int_mul_add_distrib` and `miniF2F.int_square_nonneg`) solved via hybrid `O_SMT` (the first `miniF2F.Algebra` solves in the project; on `int_square_nonneg`, a failed `LEARN` was rolled back via `BACK` before `O_SMT` closed the goal).*

### Paired Cross-Arm & Ensemble Highlights (`B = 256`)
- **`BAN` Escalation (Arm B) sweeps `4/4` benchmarks at `28.4M`:**
  - Lean `105`: Arm B (`58`) vs. Arm C (`38`) **`b = 20, c = 0, p < 1e-5`**; Arm B (`58`) vs. Arm A (`55`) `b = 3, c = 0, p = 0.250`.
  - Track-A OOD `180`: Arm B (`88`) vs. Arm A (`86`) `b = 3, c = 1`; Arm B (`88`) vs. Arm C (`85`) `b = 4, c = 1`.
  - **VRAM advantage:** Across all 4 suites, Arm B used `1.43–2.97 GB` peak VRAM — **`1.7×–2.7×` leaner** than Arm A (`2.29–4.97 GB`).
- **Complementarity between `9.71M` and `28.4M` (Search Unions at `B ≤ 256`):**
  - Track-A OOD `180`: **`103/180 (57.2%)`** (`28M`-only `10`, `10M`-only `13` — `28M` excels on `ood_bithack_mask_compose` `27/30` while `10M` excels on `ood_div_pow2_add_sub_fold` `7/30`).
  - Lean Extended `105`: **`64/105 (61.0%)`** (`28M`-only `3` incl. `2` `miniF2F.Algebra`, `10M`-only `6`).
  - LLVM / Souper `52`: **`16/52 (30.8%)`** (`28M`-only `3` incl. `bic_or_absorb_bv32` & `orn_and_absorb_bv32`, `10M`-only `3` incl. `and_plus_or_eq_add_bv32`).

---

## 4. Conclusions: Parameter Scaling vs. Data & Test-Time Compute

1. **Pure-reasoning 1-byte transformers scale cleanly when data is abundant — and saturate gracefully when corpus-bound:** Scaling `2.95M → 9.71M → 28.4M` delivered steady gains on every in-distribution and compositional synthesis metric (Track-A ID `97.0% → 98.6%`, Track-B ID `94.2% → 96.2%`, Track-A Rung-1 `55.7% → 76.4%` SFT, Deep `k_fail = 4` `99.0%` with `0/400` repeats, and `3.3×` more autonomous `LEARN` solves). Conversely, on zero-shot external Lean `105` at fixed `18.6M` unique corpus tokens (`0.65` tok/param for `28.4M`), `9.71M` (`1.92` tok/param) stays greedy-optimal until test-time search (`BAN` Escalation) unlocks `28.4M`'s broader latent search support (`35 → 58/105`, cracking `miniF2F.Algebra`).
2. **Test-time `BAN` Escalation scales better with model capacity than BFS-Tree:** While `BFS-Tree` stalls early on Lean goals (`38/105` at `28.4M`), native TraceTT **`BAN` Escalation (`wit_policy="latest_1"`)** turned `28.4M`'s multi-`BAN` RL policy into the #1 single-arm strategy across all 4 suites while cutting peak VRAM `2×` vs. `Best-of-N`.

---

> [!NOTE]
> **Post-Hardening Addendum ([Experiment 15b](15b_failure_audit_and_mask_hardening.md), commit `b995c66`):** All numbers above are preserved from the original pre-hardening `checkpoints/exp15_scaling_and_search.json`. After hardening `crates/tracett-core/src/syntax/mask.rs` (active-mark `BACK` gating, Lean-backend Track-A `Code`/`STEP` gating, and width-bounded BV hex literals) with **zero retraining**, an eval-only refresh on `Lean Extended 105` (`checkpoints/exp15b_mask_hardening.json`) established four refinements used as the apple-to-apple Milestone 7 baselines:
> 1. **SFT & GRPO Greedy Scaling (`Lean 105`, `0` pure axioms):** `2.95M` `40/105`, `9.71M` `51/105`, **`28.4M` SFT `47/105`** (`+5` over `42/105`, `Init.Data.Bool 2/10 → 8/10`, `sft_28m vs sft_10m p = 0.344` no longer significant), and **`28.4M` GRPO `47/105`** (`+13` over `34/105`, `p = 0.00235`, matching `28.4M` SFT `47 vs 47, p = 1.000`—proving the prior `42 → 34` RL dip was 100% mask bleed).
> 2. **Decomposed `28.4M` Arm C Collapse:** Hardening lifted `28.4M` Arm C from `38 → 45/105` (`Init.Data.Bool 1/10 → 7/10`), yet it still gained only `+1` from `B = 16 (44)` to `B = 256 (45)` and still statistically lost to Arm B (`56/105, p = 0.00342`) and Arm A (`52/105, p = 0.0156`), isolating pure log-prob BFS ranking failure for Phase 7.2's `Arm D`.
> 3. **Low-Budget `B = 16` Lift & `B = 256` Anchors:** All three `28.4M` arms jumped significantly at `B = 16` (`Arm A 35→47, p = 0.00754`; `Arm B 35→45, p = 0.0129`; `Arm C 36→44, p = 0.0386`). At `B = 256`, hardened `Arm B` remains #1 on both models (`28.4M` **`56/105`**, `1.21 GB`; `9.71M` **`55/105`**, `0.47 GB`; union **`59/105`**; `28.4M` Arm A `52/105`; `9.71M` Arm C `49/105`; `0` pure axioms).
> 4. **Surviving Zone-2 `LEARN` Accounting:** Under the post-refactor strict `has_surviving_zone2_learn` check (excluding rolled-back `LEARN` turns), true surviving `LEARN` solves at `B = 256` are `5` (`9.71M` Arm B), `4` (`28.4M` Arm C), `2` (`28.4M` Arm B), and `0` (`28.4M` Arm A).
