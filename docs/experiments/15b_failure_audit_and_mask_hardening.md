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
