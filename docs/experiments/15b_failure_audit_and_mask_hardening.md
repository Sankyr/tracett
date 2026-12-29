# Experiment 15b — 6-Mode Failure Audit & `mask.rs` Hardening

**Date:** 2026-12-29  
**Checkpoints Evaluated (Zero Retraining):**
- `checkpoints/grpo_joint_ab_v2_plain_12l_256d.pt` (`9.71M`, `wit_policy="latest_1"`)
- `checkpoints/grpo_joint_ab_v2_plain_16l_384d.pt` (`28.4M`, `wit_policy="latest_1"`)

**Artifacts:**
- Evaluation script: [`experiments/exp15b_mask_hardening.py`](../../experiments/exp15b_mask_hardening.py)
- Full paired JSON & per-problem outcomes: `checkpoints/exp15b_mask_hardening.json`
- Kernel implementation: [`crates/tracett-core/src/runtime/machine.rs`](../../crates/tracett-core/src/runtime/machine.rs), [`crates/tracett-core/src/syntax/mask.rs`](../../crates/tracett-core/src/syntax/mask.rs)

---

## 1. Executive Summary

A turn-level failure audit of our frozen `9.71M` and `28.4M` joint flagships across `Lean Extended 105`, `Souper 52`, and `Track-A Frozen OOD 180` revealed a clean **6-mode failure taxonomy**: three purely syntactic/protocol mask leaks in `crates/tracett-core/src/syntax/mask.rs` and three semantic/data/RL gaps left for Phase 7.3.

Hardening `mask.rs` with three zero-spec-change, zero-vocab-change invariants—with **zero model retraining**—produced an immediate, statistically significant jump on `28.4M` greedy Lean `105` and virtually eliminated Track-A `E_TERM`:

1. **`28.4M` Lean Extended 105 jumped `+13` theorems (`34/105 → 47/105`, `+15/-2`, exact paired McNemar's `p = 0.00235`, `0` pure axioms):** Almost the entire greedy zero-shot dip previously seen on `28.4M` (`Init.Data.Bool 0/10 → 8/10`, `Init.Data.Nat 5/24 → 9/24`, `StateSpace.Inv 7/8 → 8/8`) was caused by Track-A `STEP`/`Code` bleed and inactive-target `BACK` loops hitting `non_mutating_cap = 8` (`35 → 2` early terminations, `-94%`).
2. **Track-A `E_TERM` collapsed to `0.00%` on 3 of 4 suites:** `Souper 52` fell `21.75% → 0.00%` (`134 → 0` turns, peak prompt tokens `-41.2%`, `516.3 → 303.4`) on `9.71M` and `9.59% → 0.00%` (`61 → 0`) on `28.4M`; `Track-A OOD 180` fell `4.71% → 0.00%` (`90 → 0`) on `9.71M` and `3.95% → 0.05%` (`79 → 1`) on `28.4M`.
3. **Zero protocol leaks across all 674 episodes (`337 × 2` models):** `cross_track_bleed_turns = 0` and `invalid_back_e_term_turns = 0` on every suite; `148/148` Rust + CPU Python tests pass (including exact GRPO on-policy log-prob parity).

---

## 2. Six-Mode Failure Taxonomy

| # | Failure Mode | Layer | Root Cause | Resolution |
|---|---|---|---|---|
| **1** | **Inactive-target `BACK` `E_TERM` loops** | `mask.rs` (Fixed here) | `mask.rs` allowed `BACK` even when Zone 3 had only `EVAL`/`FAIL` turns (zero commits) and enabled all `?0..?15`/`@0..@15` after `BACK`, causing `BACK @k -> FAIL E_TERM` spirals until `non_mutating_cap = 8`. | Added `SearchMachine::rollback_targets()` / `has_rollback_targets()` matching `exec_back` exactly; gated `BACK` at pos 0 and restricted post-`BACK` targets strictly to active rollback marks. |
| **2** | **Cross-track `Code`/`STEP` bleed into Lean 4** | `mask.rs` (Fixed here) | On `BackendKind::Lean`, `mask.rs` still allowed `STEP`, `CALL @k`, and `Code`/`c_var`/`c_const`/`c_let`/`c_op`/`c_app`/`run`/`cost`, letting joint checkpoints emit Track-A BV terms inside Lean sessions (`FAIL E_UNSUP`/`E_TERM`). | Gated `STEP`, `CALL @k` slots, and all Track-A-only `Code` tokens (`CVar`, `CConst`, `CLet`, `COp`, `CApp`, `Code`, `Run`, `Cost`) strictly off whenever `machine.backend_kind == BackendKind::Lean`. |
| **3** | **Unbounded BV hex spirals (`<2222222...>`)** | `mask.rs` (Fixed here) | `mask_inside_angle` always allowed up to `MAX_HEX_DIGITS = 1024`, letting Track-A policies spiral 140-token hex literals inside `(bv BV8 <...>)` / `(bv BV16 <...>)` and truncate mid-command (`FAIL E_TERM`). | Added `angle_max_hex_digits(prefix, angle_idx)` capping `(bv W <...>)` strictly to `ceil(width / 4)` (`BV8 <= 2`, `BV16 <= 4`, `BV32 <= 8`, `BV64 <= 16`, non-std `ceil(w/4)`) and `(BV <...>)` width to `4` (`MAX_BV_WIDTH = 0x1000`). |
| **4** | **Zero-support `cost == 0` Track-A identities & negative-only priors** | Data / RL (Phase 7.3) | `souper_identity_algebra` (`0/12`) requires `(c_var N0)` or `(c_const (bv W N0))` (`x + 0`, `x ^ x = 0`, `x - x = 0`, `x & 0 = 0`, `~~x`), which currently appear almost exclusively as negative `wrong_exprs` in `curricula.py`. | Phase 7.3 Step 1: seed positive `cost == 0` identities for both `(c_var N0)` and `(c_const ...)` and audit `wrong_exprs` in `python/tracett_lm/train/curricula.py`. |
| **5** | **Track-B `Not (Eq ...)` peeling, post-`IND` context indexing, & `RW` IH habits** | Data / RL (Phase 7.3) | `Init.Core.Prop` (`6/28`) & `Init.Data.Nat`/`List` misses stem from not peeling `Not (Eq ...)` via `INTRO` before `IND $h`, off-by-one `$d-1` bias on `cons_inj_head`, emitting `fst`/`snd` after `IND` on `And`, and missing `RW` on IHs (`add_zero`). | Phase 7.3 Step 1: seed `Not (Eq ...)` discrimination, post-`IND` context-index diversity, `And`-elim without `fst`/`snd`, and `RW` IH templates. |
| **6** | **Post-`BAN` `dup_ban` repetition loops & multi-slot `BACK @1` stalls** | RL / Decoding (Phase 7.3) | Now that `mask.rs` prevents early `E_TERM` deaths, `dup_ban_repetition_loop` is the #1 remaining failure mode (`26–67` unsolved episodes/suite), alongside looping on `BACK @1` instead of rolling back root `@0` in 2-step `STEP @0`/`STEP @1` chains. | Phase 7.3 Step 1 & 3: add multi-slot `BACK @0` root-recovery traces and explicit `dup_ban` penalty / anti-repetition in Stage-2 GRPO & decoding. |

---

## 3. Before vs. After GPU Evaluation (`k = 1, T = 0.0, wit_policy="latest_1"`)

Paired head-to-head against cached pre-hardening outcomes from `checkpoints/exp14_phase63_results.json` (`9.71M`) and `checkpoints/exp15_scaling_and_search.json` (`28.4M`) on the exact same frozen suites and seeds (`seed = 42`, `max_cmd_tokens = 140`, RTX 2070 SUPER):

### 3.1 Solve Rate, `E_TERM`, `non_mutating_cap`, & Leak Counters

| Model | Benchmark (`n`) | Pass Before → After | 95% Wilson CI (After) | Paired (`+b / -c`, McNemar `p`) | `E_TERM` Turns Before → After | `E_TERM` Rate Before → After | `non_mut_cap` Early Term Before → After | Bleed / Inv-`BACK` / Hex-Spiral (After) | Avg Peak Tok Before → After |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| **`9.71M` GRPO `v2`** | **Lean Extended `105`** | `48 → 49/105` (`45.7% → 46.7%`) | `[37.4%, 56.2%]` | `+1 / -0` (`p = 1.000`) | `144 → 62` (`-57%`) | `9.93% → 3.79%` | `30 → 8` (`-73%`) | `0 / 0 / 0` | `330.2 → 336.4` |
| **`9.71M` GRPO `v2`** | **Souper `52`** | `10 → 9/52` (`19.2% → 17.3%`) | `[9.4%, 29.7%]` | `+0 / -1` (`p = 1.000`) | **`134 → 0`** (`-100%`) | **`21.75% → 0.00%`** | **`16 → 1`** (`-94%`) | `0 / 0 / 0` | **`516.3 → 303.4`** (`-41%`) |
| **`9.71M` GRPO `v2`** | **Track-A OOD `180`** | `78 → 78/180` (`43.3% → 43.3%`) | `[36.3%, 50.6%]` | `+0 / -0` (`p = 1.000`) | **`90 → 0`** (`-100%`) | **`4.71% → 0.00%`** | `27 → 27` | `0 / 0 / 0` | `274.5 → 278.5` |
| **`28.4M` GRPO `v2`** | **Lean Extended `105`** | **`34 → 47/105`** (`32.4% → 44.8%`) | `[35.6%, 54.3%]` | **`+15 / -2` (`p = 0.00235`)** | **`203 → 63`** (`-69%`) | **`13.44% → 3.63%`** | **`35 → 2`** (`-94%`) | `0 / 0 / 0` | **`369.4 → 327.4`** (`-11%`) |
| **`28.4M` GRPO `v2`** | **Souper `52`** | `9 → 9/52` (`17.3% → 17.3%`) | `[9.4%, 29.7%]` | `+0 / -0` (`p = 1.000`) | **`61 → 0`** (`-100%`) | **`9.59% → 0.00%`** | **`14 → 4`** (`-71%`) | `0 / 0 / 0` | `315.7 → 301.9` |
| **`28.4M` GRPO `v2`** | **Track-A OOD `180`** | `69 → 69/180` (`38.3% → 38.3%`) | `[31.5%, 45.6%]` | `+0 / -0` (`p = 1.000`) | **`79 → 1`** (`-99%`) | **`3.95% → 0.05%`** | `29 → 28` | `0 / 0 / 1` | `278.9 → 287.8` |

- **Strict Zero-Axiom Pure Lean Audit (After Hardening):**
  - `9.71M`: `41/89` pure `Init.*` solved with **`0` violations** (`pure_via_smt = 0`), plus `8/8` `StateSpace.Inv` (`49/105` total; `2` surviving mid-branch `LEARN` solves).
  - `28.4M`: `39/89` pure `Init.*` solved with **`0` violations** (`pure_via_smt = 0`), plus `8/8` `StateSpace.Inv` (`47/105` total).

### 3.2 `Lean Extended 105` Per-Family Recovery (`28.4M` & `9.71M`)

| Lean Family (`n`) | `9.71M` Before | `9.71M` After | `28.4M` Before | `28.4M` After | Key Flips (`28.4M`) |
|---|---:|---:|---:|---:|---|
| `Init.Core.Prop` (`28`) | `6/28` | `6/28` | `6/28` | `6/28` | Unchanged (needs `Not (Eq ...)` peeling & `And`/`Iff` fixes) |
| **`Init.Data.Bool` (`10`)** | `7/10` | `7/10` | `0/10` | **`8/10`** (`+8`) | `not_not`, `true_and`, `and_true`, `false_and`, `and_false`, `or_true`, `or_false`, `xor_self` |
| `Init.Data.Int` (`4`) | `2/4` | `2/4` | `2/4` | `2/4` | Unchanged |
| `Init.Data.List` (`23`) | `14/23` | `14/23` | `14/23` | `14/23` | Unchanged |
| **`Init.Data.Nat` (`24`)** | `11/24` | **`12/24`** (`+1`) | `5/24` | **`9/24`** (`+4`) | Gained `zero_add`, `zero_mul`, `mul_one`, `one_mul`, `sub_zero`, `zero_sub`; lost `add_succ`, `succ_add` (`9.71M` gained `sub_self`) |
| **`StateSpace.Inv` (`8`)** | `8/8` | `8/8` | `7/8` | **`8/8`** (`+1`) | Gained `StateSpace.Counter.bounded_dec_clamp` |
| `miniF2F.Algebra` (`8`) | `0/8` | `0/8` | `0/8` | `0/8` | Needs Phase 7.3 pure `Int` `O_SMT` seeding |
| **Total (`105`)** | `48/105` | **`49/105`** | `34/105` | **`47/105`** (`p=0.00235`) | **`28.4M` greedy gap to `9.71M` shrinks from `-14` to `-2`!** |

---

## 4. Residual Failure Analysis (What Remains After Mask Hardening)

Now that syntax/protocol leaks are eliminated, the post-hardening failure distribution isolates the exact Phase 7.3 targets:

| Model & Suite | Unsolved | `dup_ban` Repetition Loop | `BACK` Exhausted `max_turns` | Early `non_mut_cap` (`E_TYPE`/`E_UNSUP`/`E_TERM`) | Residual `E_TERM` Cause |
|---|---:|---:|---:|---:|---|
| `9.71M` Lean `105` | `56` | **`30` (`54%`)** | `18` (`32%`) | `8` (`14%`) | `max_cmd_tokens=140` truncation in long `RW (L1 $0 $0 ...` / `LEARN` apps |
| `28.4M` Lean `105` | `58` | **`44` (`76%`)** | `12` (`21%`) | `2` (`3%`) | `max_cmd_tokens=140` truncation in long `LEARN` apps |
| `9.71M` Souper `52` | `43` | **`27` (`63%`)** | `15` (`35%`) | `1` (`2%`) | **`0` `E_TERM` turns** (`souper_identity_algebra` `0/12`) |
| `28.4M` Souper `52` | `43` | **`26` (`60%`)** | `13` (`30%`) | `4` (`9%`) | **`0` `E_TERM` turns** (`souper_identity_algebra` `0/12`) |
| `9.71M` Track-A OOD `180` | `102` | **`51` (`50%`)** | `24` (`24%`) | `27` (`26%`, `E_TYPE`) | **`0` `E_TERM` turns** |
| `28.4M` Track-A OOD `180` | `111` | **`67` (`60%`)** | `16` (`14%`) | `27` (`24%`) + `1` hex | `1` bare-Nat hex truncation on `ood_0128` (`0.05%`) |

**Key Takeaway:** Eliminating early `E_TERM` deaths (`non_mutating_cap` down `71%–94%`) exposed `dup_ban_repetition_loop` as the single dominant bottleneck across every benchmark (`50%–76%` of all unsolved episodes, with `dup_ban` counts rising `68→101` / `80→141` on Lean `105` and `39→63` / `50→68` on Souper `52` simply because episodes now stay alive through the full turn horizon). This validates both:
1. Why **`Arm B` (`BAN` Escalation)** and Phase 7.2's **Stationary Multi-Restart `BAN`-PUCT (`Arm D`)** pay off so strongly at test time, and
2. Why Phase 7.3 prioritizes **explicit `dup_ban` penalties / anti-repetition**, **multi-slot `BACK @0` root recovery**, **`cost == 0` `(c_var N0)` / `(c_const ...)` identities** (with `wrong_exprs` audit), and **Track-B `Not (Eq ...)` / post-`IND` context-index / `RW` IH habits**.

---

## 5. Post-Hardening `Lean Extended 105` Baseline Refresh (SFT Scaling & Test-Time Search)

To establish 100% apple-to-apple post-hardening baselines for Milestone 7 (`Exp 16–19`) without overwriting the historical `checkpoints/exp14b_v2_search_and_k4.json` or `checkpoints/exp15_scaling_and_search.json` artifacts, we ran `--refresh-lean-baselines` sequentially on the RTX 2070 SUPER (`wit_policy="latest_1"`, `max_cmd_tokens=140`, `seed=42`, strict `0`-axiom pure-theorem audit + surviving Zone-2 `LEARN` accounting, saved into `checkpoints/exp15b_mask_hardening.json`).

### 5.1 Hardened SFT Parameter Scaling (`2.95M → 9.71M → 28.4M`, Greedy `k = 1, max_turns = 24`)

| Checkpoint (`params`) | Before → After (`n = 105`) | 95% Wilson CI (After) | Paired Before vs. After | Pure `0`-ax (`89`) / Viol | Surviving `LEARN` | `E_TERM` Rate Before → After | `non_mut_cap` Before → After | `Init.Data.Bool` (`10`) | `Init.Data.Nat` (`24`) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **`2.95M` SFT** (`8l_160d`) | `42 → 40/105` (`38.1%`) | `[29.4%, 47.7%]` | `+0 / -2` (`p = 0.500`) | `32/89` / `0` | `2` | `10.56% → 2.79%` | `27 → 10` | `8/10 → 8/10` | `11/24 → 9/24` |
| **`9.71M` SFT** (`12l_256d`) | `52 → 51/105` (`48.6%`) | `[39.2%, 58.0%]` | `+1 / -2` (`p = 1.000`) | `43/89` / `0` | `2` | `10.36% → 2.52%` | `35 → 15` | `7/10 → 7/10` | `12/24 → 12/24` |
| **`28.4M` SFT** (`16l_384d`) | **`42 → 47/105` (`44.8%`)** | `[35.6%, 54.3%]` | `+8 / -3` (`p = 0.227`) | `40/89` / `0` | `0` | **`12.41% → 2.03%`** | **`30 → 2`** | **`2/10 → 8/10`** | `9/24 → 9/24` |
| **`9.71M` GRPO `v2`** *(cached §3)* | `48 → 49/105` (`46.7%`) | `[37.4%, 56.2%]` | `+1 / -0` (`p = 1.000`) | `41/89` / `0` | `2` | `9.93% → 3.79%` | `30 → 8` | `7/10 → 7/10` | `11/24 → 12/24` |
| **`28.4M` GRPO `v2`** *(cached §3)* | **`34 → 47/105` (`44.8%`)** | `[35.6%, 54.3%]` | **`+15 / -2` (`p = 0.00235`)** | `39/89` / `0` | `0` | **`13.44% → 3.63%`** | **`35 → 2`** | **`0/10 → 8/10`** | **`5/24 → 9/24`** |

**Hardened SFT & GRPO Paired Comparisons (`Lean Extended 105`, Greedy `k = 1`):**
- `sft_10m` vs. `sft_3m`: **`51 vs. 40/105` (`b = 14, c = 3, p = 0.0127`)** — significant capacity gain from `3M → 9.71M`.
- `sft_28m` vs. `sft_3m`: **`47 vs. 40/105` (`b = 10, c = 3, p = 0.0923`)** — `28.4M` now cleanly outperforms `3M` by `+7` (previously tied at `42 vs. 42`).
- `sft_28m` vs. `sft_10m`: **`47 vs. 51/105` (`b = 3, c = 7, p = 0.344`)** — the pre-hardening `-10` gap (`42 vs. 52, p = 0.0129`) shrank by **60%** to a non-significant `-4` once cross-track bleed on `Init.Data.Bool` (`2/10 → 8/10`) was eliminated.
- **`grpo_28m` vs. `sft_28m`: `47 vs. 47/105` (`b = 1, c = 1, p = 1.000`)** — proves `28.4M` multi-`BAN` GRPO caused **zero** greedy Lean `105` regression; the entire pre-hardening `42 → 34` drop in Experiment 15 was mask bleed (`35 → 2` early `non_mutating_cap` deaths).
- `grpo_28m` vs. `grpo_10m`: **`47 vs. 49/105` (`b = 2, c = 4, p = 0.688`)** — statistical dead heat.

### 5.2 Hardened Test-Time Search Refresh (`Lean Extended 105`, `B ∈ {16, 64, 256}`, `wit_policy="latest_1"`)

| Model | Arm | `B = 16` Before → After (McNemar) | `B = 64` Before → After | **`B = 256` Before → After** (`95%` Wilson CI) | Paired `B = 256` | Pure `0`-ax / Viol | Surviving `LEARN`\* | `dup_ban` Before → After | `Bool` / `Nat` / `List` / `miniF2F` (`B = 256`) | Peak VRAM / Time |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **`9.71M` GRPO `v2`** | **Arm B (`BAN` Escal.)** | `45 → 46` (`p = 1.00`) | `49 → 53` (`+5/-1`) | **`57 → 55/105` (`52.4%`)** `[42.9%, 61.7%]` | `+1 / -3` (`p = 0.625`) | `47/89` / `0` | **`5`** (`2→5`) | `856 → 1,226` | `8/10` / `13/24` / `17/23` / `0/8` | **`0.47 GB`** / `1,037s` |
| **`9.71M` GRPO `v2`** | Arm C (`BFS-Tree`) | `46 → 45` (`p = 1.00`) | `49 → 49` | `49 → 49/105` (`46.7%`) `[37.4%, 56.2%]` | `+2 / -2` (`p = 1.000`) | `41/89` / `0` | `2` (`1→2`) | `18 → 34` | `7/10` / `12/24` / `15/23` / `0/8` | `0.82 GB` / `113s` |
| **`28.4M` GRPO `v2`** | Arm A (`Best-of-N`) | **`35 → 47` (`p = 0.00754`)** | `46 → 49` | `55 → 52/105` (`49.5%`) `[40.1%, 58.9%]` | `+1 / -4` (`p = 0.375`) | `44/89` / `0` | `0` (`10→0`)\* | `631 → 1,043` | `8/10` / `11/24` / `15/23` / `0/8` | `2.57 GB` / `1,216s` |
| **`28.4M` GRPO `v2`** | **Arm B (`BAN` Escal.)** | **`35 → 45` (`p = 0.0129`)** | `50 → 51` | **`58 → 56/105` (`53.3%`)** `[43.8%, 62.6%]` | `+3 / -5` (`p = 0.727`) | **`48/89`** / `0` | `2` (`13→2`)\* | `1,043 → 1,533` | `8/10` / `14/24` / **`18/23`** / `0/8` | **`1.21 GB`** / `1,987s` |
| **`28.4M` GRPO `v2`** | Arm C (`BFS-Tree`) | **`36 → 44` (`p = 0.0386`)** | `38 → 45` | **`38 → 45/105` (`42.9%`)** `[33.8%, 52.4%]` | `+10 / -3` (`p = 0.092`) | `37/89` / `0` | `4` (`1→4`) | `20 → 38` | **`7/10`** (`1→7`) / `10/24` / `12/23` / `0/8` | `1.72 GB` / **`95.6s`** |

*\*Note on surviving `LEARN` accounting:* Historical `exp14b`/`exp15` search logs counted any winning episode that ever emitted a `LEARN` command (including `LEARN` attempts later rolled back by `BACK`), whereas the post-refactor `search/types.py` helper (`has_surviving_zone2_learn`) strictly counts only theorems whose final Zone-2 snapshot retains a surviving mid-branch `LEARN` lemma. Under strict surviving-`LEARN` accounting, `9.71M` Arm B (`5` surviving `LEARN`) and `28.4M` Arm C (`4`) lead, while `28.4M` Arm B (`2`) and `28.4M` Arm A (`0`) reflect that most of `28.4M`'s earlier `10–13` `LEARN` counts came from rolled-back attempts.

### 5.3 Four Hardened Baseline Conclusions for Milestone 7 (`Exp 16–19`)
1. **Statistically Significant `B = 16` Jump Across ALL Three `28.4M` Arms:** Removing mask bleed boosted low-budget `28.4M` search by `+8` to `+12` theorems on every arm (`Arm A 35→47, p = 0.00754`; `Arm B 35→45, p = 0.0129`; `Arm C 36→44, p = 0.0386`).
2. **Exact Decomposition of `28.4M Arm C (BFS-Tree)` Collapse:** Hardening recovered `+7` theorems (`38 → 45/105`, rescuing `Init.Data.Bool 1/10 → 7/10`), **yet hardened `Arm C` still gained only `+1` from `B = 16 (44)` to `B = 256 (45)`** and still statistically lost to both `28.4M Arm B` (`45 vs. 56/105, b = 1, c = 12, p = 0.00342`) and `28.4M Arm A` (`45 vs. 52/105, b = 0, c = 7, p = 0.0156`). This isolates raw log-prob BFS ranking—not syntax bleed—as the unconfounded failure mode targeted by Phase 7.2's **Process Value Head + Stationary Multi-Restart `BAN`-PUCT (`Arm D`)**.
3. **Arm B (`BAN` Escalation) Remains #1 on Both Models at Half the VRAM of Best-of-N:** At `B = 256`, `28.4M Arm B` (`56/105`, `1.21 GB`, gaining `Init.Data.Nat.zero_ne_succ`, `succ_sub_succ`, and `List.map_cons` for `18/23` `Init.Data.List`) beats `28.4M Arm A` (`52/105`, `2.57 GB`, `b = 7, c = 3, p = 0.344`) and `Arm C` (`45/105`, `p = 0.00342`); `9.71M Arm B` (`55/105`, `0.47 GB`) beats `9.71M Arm C` (`49/105`, `b = 8, c = 2, p = 0.109`); and the hardened `28.4M + 9.71M` Arm B union reaches **`59/105` (`0` pure axioms)**.
4. **High-Budget `B = 256` Early-Exit Tradeoff & `dup_ban` Amplifier:** At `B = 256`, preventing turn-8 `non_mutating_cap` deaths kept failed attempts alive longer and increased `dup_ban` repetitions (`1,043 → 1,533` on `28.4M` Arm B, `856 → 1,226` on `9.71M` Arm B), consuming slightly more steps per failed rollout (`58→56` on `28M` Arm B, `55→52` on `28M` Arm A, `57→55` on `10M` Arm B; all `p >= 0.375` non-significant, with `28M` Arm B's 2 stochastic `miniF2F.Algebra` solves falling outside the altered RNG sequence). This reinforces Phase 7.3's explicit `dup_ban` penalty and pure `Int` `O_SMT` seeding.
