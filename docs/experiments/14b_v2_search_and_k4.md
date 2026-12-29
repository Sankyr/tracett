# Experiment 14b: `grpo_joint_ab_v2` Deep `k_fail = 4` Guardrail & Compute-Matched Test-Time Search (`B ∈ {16, 64, 256}`)

**Date:** 2026-12-29  
**Milestone:** Milestone 6, Phase 6.3b (Eval-Only Verification Pass Before Phase 6.4 — zero new training)  
**Hardware:** Local NVIDIA RTX 2070 SUPER (8 GB VRAM, WSL2 Ubuntu 26.04)  
**Flagship Evaluated:** `checkpoints/grpo_joint_ab_v2_plain_12l_256d.pt` (`Plain 12l_256d`, `9.71M` params, `wit_policy="latest_1"`)  
**Paired Baselines:** `checkpoints/grpo_joint_ab_plain_12l_256d.pt` (`v1`, Exp 12 / Exp 13 caches in `checkpoints/exp12_joint_grpo.json` & `checkpoints/exp13_test_time_search.json`)  
**Results JSON:** `checkpoints/exp14b_v2_search_and_k4.json`  
**Runner & Search Code:** [`python/tracett_lm/eval_phase63b.py`](../../python/tracett_lm/eval_phase63b.py), [`python/tracett_lm/search.py`](../../python/tracett_lm/search.py), [`tests/lm/test_search.py`](../../tests/lm/test_search.py)

---

## 1. Executive Summary

Before launching Phase 6.4 (`3M → 10M → 28M` scaling), Experiment 14b ran two verification suites on our Phase 6.3 flagship `grpo_joint_ab_v2_plain_12l_256d.pt` (`wit_policy="latest_1"`):

1. **Track-A Deep `k_fail = 4` Guardrail (`n = 200`, 50/family, `post_back`, greedy `k=1, T=0.0`) — Zero Regression & Lower `E_TERM`:**
   - **Exact Exp 12 prefix match (`seed = 42`):** `v2` achieves **`194/200` (`97.0%`, 95% CI `[93.6%, 98.6%]`)** vs. cached `v1`'s **`195/200` (`97.5%`)** — exact paired McNemar **`b = 3, c = 4, p = 1.000`** (dead heat), while halving `E_TERM` (`0.94% → 0.46%`), keeping `repeat_wrong` at `1/200 (0.5%)`, hitting **`50/50 (100%)`** on `cross_width`, and running live `EVAL` on `33/200 (16.5%)` episodes (`0.724 GB` peak VRAM).
   - **Fresh paired `seed = 202707` verification:** `v2` achieves **`196/200` (`98.0%`, 95% CI `[95.0%, 99.2%]`)** vs. `v1`'s **`192/200` (`96.0%`)** (`b = 6, c = 2, p = 0.289`), with **`0.00%` `E_TERM`**, **`0/200` (`0.0%`) `repeat_wrong`**, `50/50` on both `cross_width` and `modular_cut`, and `32/200 (16.0%)` live `EVAL` usage.
2. **Track-A Frozen OOD `180` Test-Time Search — `BAN` Escalation Breaks `50%` & Statistically Beats Both `Best-of-N` and `BFS-Tree`:**
   - At matched kernel-step budget **`B = 256`**, **Arm B (`BAN` Escalation)** reaches **`91/180` (`50.6%`, 95% CI `[43.3%, 57.8%]`)**, statistically outperforming **Arm A (`Best-of-N`: `84/180 = 46.7%`, `b = 8, c = 1, p = 0.0391`)** AND **Arm C (`BFS-Tree`: `83/180 = 46.1%`, `b = 9, c = 1, p = 0.0215`)** — while using the **lowest peak VRAM (`1.009 GB` vs. `1.448 GB` / `1.277 GB`)**.
   - Versus `v1` Phase 6.2 search (`checkpoints/exp13_test_time_search.json`), `v2` wins by **+27.8 to +30.6 percentage points** across every arm (`Arm B: 91 vs 36, b = 67, c = 12, p = 2.05e-10`), unlocking **`7/30`** on `ood_div_pow2_add_sub_fold` (from `0/30` at `B = 16`), **`4/30`** on `ood_masked_xor_shift_fold` (from `0/30`), and **`30/30` (`100%`)** on both `ood_shift_add_const_fold` and `ood_triple_const_fold`. Every single Track-A OOD solve across all 3 arms (`84/84`, `91/91`, `83/83`) used live `EVAL`, with **`69/91` (`75.8%`)** of Arm B solves using explicit witness-driven `EVAL (L0 ...)` probes.
3. **Lean 4 Extended `105` Test-Time Search — `57/105 (54.3%)` with Strict `0` Tracked Axioms & Live `LEARN`:**
   - **Arm B (`BAN` Escalation)** edges out Arm A at `B = 256` (**`57/105 = 54.3%`** vs. **`56/105 = 53.3%`**, `b = 5, c = 4, p = 1.000`, peak VRAM **`0.695 GB`**), and both statistically beat **Arm C (`BFS-Tree`: `49/105 = 46.7%`, `p = 0.0215` vs. Arm B, `p = 0.0156` vs. Arm A)**.
   - **Zero-axiom audit:** **`0` tracked axioms** across every pure `Init.*` proof (`49/89` Arm B, `48/89` Arm A, `41/89` Arm C). Live mid-branch `LEARN` lemmas solved **`6`** theorems in Arm A (`Nat.add_zero`, `Nat.add_succ`, `Nat.succ_add`, `Nat.succ_sub_succ`, `List.fold_nil`, `Bool.not_not`) and **`2`** distinct theorems in Arm B (`Nat.mul_zero`, `List.fold_append`). Union across Arms A/B/C reaches **`61/105 (58.1%)`**.
4. **LLVM / Souper `52` Test-Time Search — `12/52 (23.1%)` (Union `13/52 = 25.0%`):**
   - Arm A (`Best-of-N`) and Arm B (`BAN` Escalation) tie at **`12/52 (23.1%)`** at `B = 256` (`b = 1, c = 1, p = 1.000`), with Arm C (`BFS-Tree`) at `11/52 (21.2%)` in `455.6s` (`1.393 GB` VRAM, only `16` `dup_ban`). Arm B uniquely unlocked Hacker's Delight `Souper.hd.and_plus_or_eq_add_bv32`, while Arm A uniquely solved `Souper.shift.umod_pow2_bv32`.

---

## 2. Track-A Deep `k_fail = 4` Guardrail (`n = 200`, `post_back`, Greedy `k=1`)

> **Seed note:** Experiment 12 (`checkpoints/exp12_joint_grpo.json`, `v1 = 195/200`) constructed the 200 `k_fail = 4` forced-failure prefixes with `seed = 42`. To preserve exact forced-prefix pairing against cached `exp12` AND also verify `seed = 202707` (used in Exp 07/08), we ran both seeds head-to-head.

| Protocol (`n = 200`, 50/family) | Model | Pass@1 (`95%` Wilson CI) | `E_TERM` | `repeat_wrong` | Live `EVAL` (`wit_eval`) | Avg Peak Toks | Throughput / VRAM | Paired McNemar (`v2` vs. `v1`) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `seed = 42` (exact Exp 12 prefixes) | `grpo_joint_ab_v1` (cached) | `195/200` (`97.5%`) `[94.3%, 98.9%]` | `0.94%` | `0/200` (`0.0%`) | — | `458.0` | `6.48 ep/s` / `0.94 GB` | — |
| `seed = 42` (exact Exp 12 prefixes) | **`grpo_joint_ab_v2`** | **`194/200` (`97.0%`) `[93.6%, 98.6%]`** | **`0.46%`** | `1/200` (`0.5%`) | **`33/200` (`16.5%`, `5` wit)** | `459.9` | `4.14 ep/s` / **`0.72 GB`** | `b = 3, c = 4, p = 1.000` |
| `seed = 202707` (fresh paired) | `grpo_joint_ab_v1` | `192/200` (`96.0%`) `[92.3%, 98.0%]` | `1.27%` | `2/200` (`1.0%`) | `31/200` (`15.5%`) | `459.5` | `4.30 ep/s` / `0.82 GB` | — |
| `seed = 202707` (fresh paired) | **`grpo_joint_ab_v2`** | **`196/200` (`98.0%`) `[95.0%, 99.2%]`** | **`0.00%`** | **`0/200` (`0.0%`)** | **`32/200` (`16.0%`, `4` wit)** | `459.5` | `4.30 ep/s` / **`0.72 GB`** | `b = 6, c = 2, p = 0.289` |

### Per-Family Breakdown (`n = 50` per family)

| Family (`n = 50`) | `seed = 42`: `v2` vs. `v1` (`b / c`, `p`) | `seed = 202707`: `v2` vs. `v1` (`b / c`, `p`) |
|---|---|---|
| `cross_width` | **`50/50`** vs. `48/50` (`2 / 0`, `p = 0.500`) | **`50/50`** vs. `48/50` (`2 / 0`, `p = 0.500`) |
| `modular_cut` | `49/50` vs. `49/50` (`1 / 1`, `p = 1.000`) | **`50/50`** vs. `49/50` (`1 / 0`, `p = 1.000`) |
| `multi_arg_dag` | `46/50` vs. `49/50` (`0 / 3`, `p = 0.250`) | `48/50` vs. `48/50` (`1 / 1`, `p = 1.000`) |
| `unary_bithack` | `49/50` vs. `49/50` (`0 / 0`, `p = 1.000`) | `48/50` vs. `47/50` (`2 / 1`, `p = 1.000`) |

---

## 3. Compute-Matched Test-Time Search (`B ∈ {16, 64, 256}`, `wit_policy="latest_1"`)

> **Methodology note:** Arm A (`Best-of-N`) ran with `stop_at_budget=True` and fine-grained waves `k ∈ (1, 4, 8, 16, 24, 32, 48, 64)` so every problem receives exact matched budgets `B ∈ {16, 64, 256}` without wasting rollouts past `B = 256`. Arm B (`BAN` Escalation) carries up to `6` Zone-2 `BAN` tombstones across attempts before cleanly cycling; Arm C (`BFS-Tree`) expands `branch_factor = 4` masked children per frontier node and prunes non-diagnostic `FAIL`s and duplicate 3-zone snapshots.

### 3.1 Track-A Frozen OOD (`data/sft_v2/ood_eval_problems.jsonl`, `n = 180`)

| Search Arm (`grpo_joint_ab_v2`) | `B = 16` | `B = 64` | **`B = 256` (`95%` Wilson CI)** | `EVAL` Solved (`WIT` probe) | `dup_ban` (probs) | Total Steps (`avg_sol`) | Wall-Clock / Throughput / VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Arm A (`Best-of-N`)** | `78/180` (`43.3%`) | `80/180` (`44.4%`) | `84/180` (`46.7%`) `[39.5%, 53.9%]` | `84/84` (`63` wit) | `1,377` (`76`) | `26,645` (`15.6`) | `680.0s` / `39.2 step/s` / `1.45 GB` |
| **Arm B (`BAN` Escalation)** | `77/180` (`42.8%`) | `83/180` (`46.1%`) | **`91/180` (`50.6%`) `[43.3%, 57.8%]`** | **`91/91` (`69` wit)** | `1,195` (`82`) | `24,669` (`20.7`) | `1,030.3s` / `23.9 step/s` / **`1.01 GB`** |
| **Arm C (`BFS-Tree`)** | `76/180` (`42.2%`) | `81/180` (`45.0%`) | `83/180` (`46.1%`) `[39.0%, 53.4%]` | `83/83` (`63` wit) | **`173` (`42`)** | **`12,354` (`13.2`)** | `977.5s` / `12.6 step/s` / `1.28 GB` |
| *Union across Arms A/B/C* | — | — | **`93/180` (`51.7%`)** | — | — | — | — |

**Per-Template Breakdown at `B = 256` (`n = 30` per template):**

| Frozen OOD Template | `v1` Exp 13 Arm B | `v2` Arm A (`Best-of-N`) | **`v2` Arm B (`BAN` Escalation)** | `v2` Arm C (`BFS-Tree`) |
|---|---:|---:|---:|---:|
| `ood_bithack_mask_compose` | `29/30` | `20/30` | `20/30` | `20/30` |
| `ood_shift_add_const_fold` | `2/30` | **`30/30`** | **`30/30`** | **`30/30`** |
| `ood_triple_const_fold` | `2/30` | **`30/30`** | **`30/30`** | **`30/30`** |
| `ood_div_pow2_add_sub_fold` | `0/30` | `1/30` | **`7/30`** (`0 → 2 → 7`) | `2/30` |
| `ood_masked_xor_shift_fold` | `3/30` | `3/30` | **`4/30`** (`0 → 3 → 4`) | `1/30` |
| `ood_relu_plus_fold` | `0/30` | `0/30` | `0/30` | `0/30` |
| **Total (`180`)** | `36/180` (`20.0%`) | `84/180` (`46.7%`) | **`91/180` (`50.6%`)** | `83/180` (`46.1%`) |

**Exact Paired McNemar's Tests on Track-A OOD `180` (`B = 256`):**
- **Arm B (`BAN` Escalation) vs. Arm A (`Best-of-N`):** `91` vs. `84` — **`b = 8, c = 1, p = 0.0391`** *(statistically significant win for `BAN` Escalation!)*
- **Arm B (`BAN` Escalation) vs. Arm C (`BFS-Tree`):** `91` vs. `83` — **`b = 9, c = 1, p = 0.0215`** *(statistically significant win for `BAN` Escalation!)*
- **Arm C (`BFS-Tree`) vs. Arm A (`Best-of-N`):** `83` vs. `84` — `b = 2, c = 3, p = 1.000`
- **`v2` vs. `v1` Exp 13 (`B = 256`):**
  - Arm A: `84` vs. `34` (`b = 61, c = 11`, **`p = 1.55e-9`**)
  - Arm B: **`91` vs. `36`** (`b = 67, c = 12`, **`p = 2.05e-10`**)
  - Arm C: `83` vs. `33` (`b = 60, c = 10`, **`p = 8.00e-10`**)

---

### 3.2 Lean 4 Extended Theorems (`LEAN_EXTENDED_TRANSFER_BENCHMARK`, `n = 105`)

| Search Arm (`grpo_joint_ab_v2`) | `B = 16` | `B = 64` | **`B = 256` (`95%` Wilson CI)** | Pure `Init.*` (`0` ax) | Live `LEARN` (`any / sol`) | `dup_ban` (probs) | Wall-Clock / Throughput / VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Arm A (`Best-of-N`)** | `47/105` (`44.8%`) | `51/105` (`48.6%`) | `56/105` (`53.3%`) `[43.8%, 62.6%]` | `48/89` (`0` ax) | `33 (31.4%)` / **`6`** | `530` (`40`) | `692.1s` / `20.4 step/s` / `1.78 GB` |
| **Arm B (`BAN` Escalation)** | `45/105` (`42.9%`) | `49/105` (`46.7%`) | **`57/105` (`54.3%`) `[44.8%, 63.5%]`** | **`49/89` (`0` ax)** | `34 (32.4%)` / `2` | `856` (`49`) | `1,117.1s` / `12.6 step/s` / **`0.70 GB`** |
| **Arm C (`BFS-Tree`)** | `46/105` (`43.8%`) | `49/105` (`46.7%`) | `49/105` (`46.7%`) `[37.4%, 56.2%]` | `41/89` (`0` ax) | `14 (13.3%)` / `1` | **`18` (`8`)** | **`80.4s`** / `11.5 step/s` / `1.04 GB` |
| *Union across Arms A/B/C* | — | — | **`61/105` (`58.1%`)** | **`53/89` (`0` ax)** | — | — | — |

**Per-Category Breakdown at `B = 256`:**

| Lean Category (`n`) | Arm A (`Best-of-N`) | **Arm B (`BAN` Escalation)** | Arm C (`BFS-Tree`) |
|---|---:|---:|---:|
| `Init.Core.Prop` (`28`) | `8` | **`9`** | `6` |
| `Init.Data.Nat` (`24`) | **`14`** | `13` | `11` |
| `Init.Data.List` (`23`) | `16` | **`17`** | `15` |
| `Init.Data.Bool` (`10`) | **`8`** | **`8`** | `7` |
| `Init.Data.Int` (`4`) | **`2`** | **`2`** | **`2`** |
| `StateSpace.Inv` (`8`, `O_SMT`) | **`8`** | **`8`** | **`8`** |
| `miniF2F.Algebra` (`8`, `O_SMT`) | `0` | `0` | `0` |
| **Total (`105`)** | `56/105` (`53.3%`) | **`57/105` (`54.3%`)** | `49/105` (`46.7%`) |

**Exact Paired McNemar's Tests on Lean `105` (`B = 256`):**
- **Arm B vs. Arm A:** `57` vs. `56` — `b = 5, c = 4, p = 1.000` *(highly complementary: Arm B uniquely solved `Init.Core.Or.elim_id`, `List.cons_inj_head`, `List.fold_append`, `Nat.eqb_refl`, `Nat.mul_zero`; Arm A uniquely solved `List.nil_ne_cons`, `Nat.add_succ`, `Nat.succ_add`, `Nat.succ_sub_succ`)*
- **Arm A vs. Arm C:** `56` vs. `49` — **`b = 7, c = 0, p = 0.0156`**
- **Arm B vs. Arm C:** `57` vs. `49` — **`b = 9, c = 1, p = 0.0215`**
- **Why Arm C stalled early on Lean `105` (`80.4s`, `avg = 8.8 steps`):** Arm C's strict verifier pruning (`total_pruned_fails = 171`) and duplicate-snapshot deduplication exhaust the priority queue rapidly on Lean goals where early tactic diversity collapses into repeated `E_UNIF`/`E_TERM` rejections.

---

### 3.3 LLVM / Souper Real-World BV Targets (`SOUPER_TRANSFER_BENCHMARK`, `n = 52`)

| Search Arm (`grpo_joint_ab_v2`) | `B = 16` | `B = 64` | **`B = 256` (`95%` Wilson CI)** | Live `EVAL` (`any / sol`) | `dup_ban` (probs) | Total Steps (`avg_sol`) | Wall-Clock / Throughput / VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Arm A (`Best-of-N`)** | `10/52` (`19.2%`) | **`12/52` (`23.1%`)** | **`12/52` (`23.1%`) `[13.7%, 36.1%]`** | `44 (84.6%)` / `3` | `291` (`38`) | `10,665` (`12.1`) | `656.2s` / `16.3 step/s` / `3.56 GB` |
| **Arm B (`BAN` Escalation)** | `10/52` (`19.2%`) | `11/52` (`21.2%`) | **`12/52` (`23.1%`) `[13.7%, 36.1%]`** | `43 (82.7%)` / `2` | `624` (`42`) | `10,440` (`16.7`) | `816.9s` / `12.8 step/s` / `2.48 GB` |
| **Arm C (`BFS-Tree`)** | `9/52` (`17.3%`) | `10/52` (`19.2%`) | `11/52` (`21.2%`) `[12.2%, 34.0%]` | `48 (92.3%)` / `3` | **`16` (`6`)** | **`6,209` (`17.5`)** | **`455.6s`** / `13.6 step/s` / **`1.39 GB`** |
| *Union across Arms A/B/C* | — | — | **`13/52` (`25.0%`)** | — | — | — | — |

**Per-Category Breakdown at `B = 256`:**
- `souper_shift_mask_div` (`10`): Arm A **`5/10`**, Arm B `4/10`, Arm C **`5/10`**
- `souper_demorgan_bitwise` (`12`): Arm A **`3/12`**, Arm B **`3/12`**, Arm C `2/12`
- `souper_arith_bithacks` (`10`): Arm A `2/10`, Arm B **`3/10`** *(uniquely unlocked `Souper.hd.and_plus_or_eq_add_bv32`!)*, Arm C `2/10`
- `souper_cross_width_clamp` (`8`): Arm A `2/8`, Arm B `2/8`, Arm C `2/8`
- `souper_identity_algebra` (`12`): `0/12` across all arms (requires `cost < 1` i.e. `cost == 0`, out-of-support in Track-A training).
- **Exact Paired McNemar's Tests (`B = 256`):** Arm B vs. Arm A `12` vs. `12` (`b = 1, c = 1, p = 1.000`); Arm C vs. Arm A `11` vs. `12` (`b = 0, c = 1, p = 1.000`); Arm C vs. Arm B `11` vs. `12` (`b = 1, c = 2, p = 1.000`).

---

## 4. Key Takeaways for Phase 6.4

1. **The flagship `v2` checkpoint passes every regression guardrail cleanly:** Track-A Deep `k_fail = 4` holds **`97.0%–98.0%`** (`p = 1.00` on Exp 12 `seed = 42`, `p = 0.289` on `seed = 202707`) with `0.00%–0.46%` `E_TERM` and `0.0%–0.5%` `repeat_wrong`, while preserving strict **`0` tracked axioms** across every pure Lean 4 proof under full `B = 256` search.
2. **Synergy between Witness-Driven `EVAL` and Cross-Attempt `BAN` Escalation:** In Experiment 13 (`v1`), `BAN` Escalation was only a non-significant `+2` (`36` vs. `34`, `p = 0.688`) on Track-A OOD `180`. Once `v2` acquired live `EVAL (L0 ...)` witness probing, **Arm B (`BAN` Escalation) jumped to `91/180 (50.6%)` and statistically beat BOTH independent `Best-of-N` (`p = 0.0391`) and `BFS-Tree` (`p = 0.0215`) at matched compute**, while also taking the highest single-arm score on Lean `105` (`57/105 = 54.3%`) at **`0.70–1.01 GB` peak VRAM**.
3. **Clear Phase 6.4 Scaling Target:** Combining `v2` search arms already reaches `93/180` on Track-A OOD, `61/105` on Lean Extended, and `13/52` on Souper, with remaining misses concentrated in zero-support / capacity-bound regimes (`ood_relu_plus_fold`, `miniF2F.Algebra`, multi-lemma `Nat.add_comm` / `List.reverse_reverse`, and `cost == 0` Souper identities) — motivating our `3M → 10M → 28M` scaling law next.
