# Experiment 14: Mid-Branch `LEARN` Lemma Invention, Witness-Driven `EVAL` Probing, & External Benchmarks (`105` Lean 4 + `52` LLVM/Souper)

**Date:** 2026-12-29  
**Milestone:** Milestone 6, Phase 6.3 (addressing Critique #3 in [`docs/archive/REVIEW_CRITIQUES.md`](../archive/REVIEW_CRITIQUES.md) + Exp 13b powered follow-up)  
**Hardware:** Local NVIDIA RTX 2070 SUPER (8 GB VRAM, WSL2 Ubuntu 26.04)  
**Checkpoints:**
- `v2` Joint SFT: `checkpoints/sft_joint_ab_v2_plain_12l_256d.pt` (`Plain 12l_256d`, `9.71M` params, `4,608` steps / `8` epochs on `data/joint_ab_v2/`, `best_val_loss = 0.0190`, `46m 36s`, `2.38 GB` VRAM)
- `v2` Joint GRPO Flagship: `checkpoints/grpo_joint_ab_v2_plain_12l_256d.pt` (`60` steps = `2,880` live episodes, `--curriculum joint_ab_ood --wit-policy latest_1 --forced-fail-prob 0.25`, `31m 56s`, `1.85 GB` peak VRAM)  
**Results JSONs:** `checkpoints/exp14_powered_transfer.json`, `checkpoints/exp14_phase63_results.json`, `checkpoints/grpo_joint_ab_v2_log.json`  
**Follow-Up Verification:** See [Experiment 14b — `grpo_joint_ab_v2` Deep `k_fail = 4` Guardrail & Compute-Matched Test-Time Search](14b_v2_search_and_k4.md) (`97.0%–98.0%` Track-A Deep `k_fail = 4`, **`91/180 = 50.6%`** Track-A OOD Arm B beating `Best-of-N` at `p = 0.0391`, **`57/105 = 54.3%`** Lean `105` with `0` pure axioms, **`12/52 = 23.1%`** Souper `52`).  
**Key Code & Tests:** [`lean/TraceTT/Server.lean`](../../lean/TraceTT/Server.lean), [`python/tracett_lm/lean_bench_transfer.py`](../../python/tracett_lm/lean_bench_transfer.py), [`python/tracett_lm/souper_transfer.py`](../../python/tracett_lm/souper_transfer.py), [`python/tracett_lm/eval_phase63.py`](../../python/tracett_lm/eval_phase63.py), [`tests/lm/test_phase63_datagen_and_benchmarks.py`](../../tests/lm/test_phase63_datagen_and_benchmarks.py)

---

## 1. What Was Built & Verified in Phase 6.3

1. **Lean 4 Track-B Kernel Upgrades (`lean/TraceTT/Prelude.lean`, `Server.lean` — zero Mathlib, frozen v11 vocab):**
   - Wired full Spec Section 4.6–5.3 support into `Server.lean`: `(elim motive scrut cases...)` (`Nat`/`List`/`Bool`/`Int`/`Or`/`Exists`), `(subst P eq pf)`, `(map f xs)`, `(fold f acc xs)` (with exact left-constructor ι-reduction), transparent `(Iff P Q)` (`And (P → Q) (Q → P)`), `(Eqv ...)`, `(ite ...)`, `(let ...)`, `Bool` ops (`bnot`/`band`/`bor`/`bxor`/`eqb`), `Nat.mul` small-literal ι-reduction, and `Declaration.thmDecl` for closed `Prop` theorems in `LEARN Lk : T := pf` (preventing `UNFOLD` on opaque proofs while allowing `RW (Lk ...)` and `TRY := (Lk ...)` with `0` tracked axioms and `0` `sorry`).
   - Verified end-to-end mid-branch `LEARN` Zone-2 persistence across `BACK` rollbacks with `100%` LL(2) logit-mask legality in both Rust (`mid_branch_learn_zone2_and_back_persistence`) and Python (`test_mid_branch_learn_nat_comm_and_list_reverse_py`).
2. **Track-B Forced-Failure Seeding Fix (`python/tracett_lm/grpo.py`, Critique #3.2):**
   - Extended `_build_forced_failure_prefix` beyond wrapped `L0` and `reach` labels to cover `(Inv ...)`/`(StepRel ...)` directly (`1..4` `FAIL E_TEST/E_CONF WIT` cycles) AND unwrapped `Nat`, `List`, and `prop_logic` Track-B templates (`IND`/`TRY` → `FAIL` → `BACK` producing genuine `BAN`s).
   - Verified `ff_seeded` fired **`28` times across `21/30` Lean GRPO steps** (and `25` times across `19/30` Track-A steps), up from **`0/30`** Lean steps in Experiment 12!
3. **Expanded Unmodified External Transfer Benchmarks (100% mask-legal, zero-axiom audited, strictly excluded from all training/RL):**
   - **Lean 4 Extended (`105` theorems, [`lean_bench_transfer.py`](../../python/tracett_lm/lean_bench_transfer.py)):** `28` `Init.Core.Prop` (incl. `Iff`, De Morgan, `Classical.em`), `24` `Init.Data.Nat` (incl. `add_comm`, `right_distrib`, `add_left_cancel`, `sub`), `23` `Init.Data.List` (incl. `map`, `fold`, `reverse_reverse`), `10` `Init.Data.Bool`, `4` `Init.Data.Int` (pure kernel, `0` axioms across all `89` `Init.*` theorems), `8` `miniF2F.Algebra` (`O_SMT`), and `8` `StateSpace.Inv`.
   - **LLVM InstCombine / Souper BV (`52` targets, [`souper_transfer.py`](../../python/tracett_lm/souper_transfer.py)):** `12` algebraic cancellations, `12` De Morgan/bitwise absorption, `10` Hacker's Delight arithmetic-bitwise identities, `10` shift/mask/div/mod strength reductions, and `8` cross-width/branchless sign & abs tricks across `BV8`/`BV16`/`BV32`/`BV64`.
4. **Domain-General `v2` Joint Corpus (`data/joint_ab_v2/`, `53,271` segments, `18.60M` tokens, `98.6%` packing eff., `47.5%` Track-B / `52.5%` Track-A gradient balance):**
   - **Track A (`data/sft_v2_p63`, `20,000` train / `1,000` val, strictly ID — zero cloning of any frozen OOD template):** Added witness-driven probing (`--wit-eval-prob 0.40`: `EVAL (L0 <wit>)` [+ `EVAL (run @0 <wit>)`] before `BACK @0`) and chained/zero-probe constant evaluation (`--chained-eval-prob 0.30`: 2-step chained `EVAL` + `EVAL (L0 (bv W N0))` on existing ID folds).
   - **Track B (`data/track_b_v2`, `14,400` train / `720` val):** Preserved `3,000` problems for each of the 4 core families + compact `1,200` `nat_comm_via_lemma` (mid-branch `LEARN L0`/`L1`/`L2`, 2-lemma `UNFOLD L1 → UNFOLD L0`, strictly disjoint from `ood_double_unfold_nat`) + `1,200` `list_map_fold_rev` (`map`, `fold`, `revAux` + mid-branch `LEARN L1`, padded `Iff`/`Bool`).

---

## 2. Powered Step-Matched Transfer Check (Exp 13b Follow-Up on `105` Lean Theorems)

Before training `v2`, we evaluated existing `sft_track_b_plain_stepmatched.pt` (`3,920` steps) head-to-head against `sft_joint_ab_plain_12l_256d.pt` (`3,920` steps) and `v1`/`v2` checkpoints on the full **`105`-theorem Lean 4 extended suite** (`k=1` greedy, `wit_policy="latest_1"`):

| Category (`n`) | `sft_track_b_stepmatched` (`3,920` steps) | `sft_joint_ab_v1` (`3,920` steps) | `grpo_joint_ab_v1` | **`sft_joint_ab_v2`** (`4,608` steps) | `grpo_joint_ab_v2` (`k=1`) | **`grpo_joint_ab_v2` (`k=16`)** | `grpo_v2` `--no-mask` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Init.Core.Prop` (`28`) | `6` | `6` | `7` | `7` | `6` | **`8`** | `6` |
| `Init.Data.Nat` (`24`) | `9` | `13` | `12` | `12` | `11` | **`15`** | `7` |
| `Init.Data.List` (`23`) | `13` | **`17`** | **`17`** | `16` | `14` | `15` | `12` |
| `Init.Data.Bool` (`10`) | **`8`** | `3` | `3` | `7` | `7` | **`8`** | `0` |
| `Init.Data.Int` (`4`) | `0` | **`2`** | **`2`** | **`2`** | **`2`** | **`2`** | `2` |
| `StateSpace.Inv` (`8`) | `6` | **`8`** | **`8`** | **`8`** | **`8`** | **`8`** | `8` |
| `miniF2F.Algebra` (`8`) | `0` | `0` | `0` | `0` | `0` | `0` | `0` |
| **Total (`105`)** | `42/105` (`40.0%`) | `49/105` (`46.7%`) | `49/105` (`46.7%`) | **`52/105` (`49.5%`)** | `48/105` (`45.7%`) | **`56/105` (`53.3%`)** | `35/105` (`33.3%`) |
| **Pure `Init.*` (`89`, `0` axioms)** | `36/89` (`0` viol.) | `41/89` (`0` viol.) | `41/89` (`0` viol.) | **`44/89` (`0` viol.)** | `40/89` (`0` viol.) | — | — |
| **Live Mid-Branch `LEARN` Solved** | `0/0` | `0/3` | `0/2` | **`3/18`** | **`2/23`** | — | — |

### Powered Causal Transfer Verdict
- **`sft_joint_ab_v1` vs. `sft_track_b_stepmatched` (exact step-matched `3,920` steps):**
  - Overall `105`: `49/105` vs. `42/105` (`+6.7%`, paired McNemar `b = 14, c = 7, p = 0.189`; pure `89`: `b = 12, c = 7, p = 0.359`).
  - **Per-category mechanism:** On all structural inductive/invariant categories (`Nat + List + Int + Inv`, `n = 59`), `sft_joint_ab_v1` led decisively (**`40/59` vs. `28/59`, `14–2` discordant win!**), while `v1` temporarily lost `-5` on `Init.Data.Bool` (`3/10` vs. `8/10`, `p = 0.0625`) because Track A primed `bnot`/`band`/`bor`/`bxor` solely as BV tokens.
- **Once `v2` restored Bool/Iff exposure (`sft_joint_ab_v2` vs. `sft_track_b_stepmatched`):**
  - `sft_joint_ab_v2` reaches **`52/105` (`49.5%`)** — **statistically outperforming `sft_track_b_stepmatched` (`42/105`) at `b = 13, c = 3, p = 0.0213`** with `0` tracked axioms across all `44/89` solved pure proofs (`Init.Data.Bool` recovered `3/10 → 7/10`; newly solved `Iff.symm`, `List.map_id`, `List.map_cons`, `Int.ofNat_inj`, `Int.negSucc_inj`).

---

## 3. Headline `v2` Results: Witness-Driven `EVAL`, Track-B OOD Unlock, & `reach_k4` Recovery

| Benchmark (`n`, greedy `k=1`, `latest_1`) | `grpo_joint_ab_v1` (Exp 12) | **`sft_joint_ab_v2`** | **`grpo_joint_ab_v2`** | Paired McNemar (`grpo_v2` vs. `grpo_v1`) |
|---|---:|---:|---:|---|
| All 9 Spec Worked Examples (`6.1`–`6.9`) | `9/9` (`0.00% E_TERM`) | **`9/9` (`0.00% E_TERM`)** | **`9/9` (`0.00% E_TERM`)** | `0 / 0`, `p = 1.000` |
| Track-A Frozen ID (`500`) | `487/500` (`97.4%`) | `487/500` (`97.4%`) | **`488/500` (`97.6%`, `0.00% E_TERM`)** | — |
| Track-A Disjoint Rung-1 (`140`) | **`113/140` (`80.7%`)** | `94/140` (`67.1%`) | **`112/140` (`80.0%`)** | `+18/140` RL lift over `sft_v2` |
| **Track-A Frozen OOD (`180`)** | `32/180` (`17.8%`) | `48/180` (`26.7%`) | **`78/180` (`43.3%`)** `[36.3%, 50.6%]` | `b = 55, c = 9`, **`p = 3.54e-9`** |
| **LLVM / Souper BV (`52`, `k=1` / `k=16`)** | `7/52` (`13.5%`) / — | `9/52` (`17.3%`) / — | **`10/52` (`19.2%`) / `12/52` (`23.1%`)** | `b = 4, c = 1`, `p = 0.375` |
| Track-B Frozen ID (`500`) | **`477/500` (`95.4%`)** | `475/500` (`95.0%`) | `474/500` (`94.8%`) | — |
| **Track-B Frozen OOD (`180`)** | `78/180` (`43.3%`) | **`130/180` (`72.2%`)** | **`120/180` (`66.7%`, `1.31% E_TERM`)** | `b = 42, c = 0`, **`p = 4.55e-13`** |
| **Track-B `reach_k4` (`100`, `latest_1`)** | `61/100` (`61.0%`) | **`85/100` (`85.0%`)** | **`83/100` (`83.0%`)** | `b = 28, c = 6`, **`p = 0.000195`** |
| Real Lean 4 `Init` (`30`, `k=1`) | **`24/30` (`80.0%`)** | **`24/30` (`80.0%`)** | `23/30` (`76.7%`) | — |
| Real Lean 4 Extended (`105`, `k=1` / `k=16`) | `49/105` (`46.7%`) / — | **`52/105` (`49.5%`)** / — | `48/105` (`45.7%`) / **`56/105` (`53.3%`)** | — |

### 3.1 Track-A Frozen OOD `180` Per-Template Breakthrough (Zero Template Contamination!)

| Frozen OOD Template (`n = 30`) | `grpo_joint_ab_v1` | `sft_joint_ab_v2` | **`grpo_joint_ab_v2`** |
|---|---:|---:|---:|
| `ood_bithack_mask_compose` | **`29/30`** | `19/30` | `20/30` |
| `ood_shift_add_const_fold` | `1/30` | `24/30` | **`28/30` (`93.3%`)** |
| `ood_triple_const_fold` | `2/30` | `5/30` | **`30/30` (`100.0%`)** |
| `ood_div_pow2_add_sub_fold` | `0/30` | `0/30` | `0/30` |
| `ood_masked_xor_shift_fold` | `0/30` | `0/30` | `0/30` |
| `ood_relu_plus_fold` | `0/30` | `0/30` | `0/30` |
| **Total (`180`)** | `32/180` (`17.8%`) | `48/180` (`26.7%`) | **`78/180` (`43.3%`)** |

- **Why this happened:** Adding domain-general `EVAL (L0 (bv W N0))` and witness-driven `EVAL (L0 <wit>)` strictly on existing ID templates gave `sft_joint_ab_v2` a live kernel-probing skill (`wit_probe = 47`, `27` solved on OOD 180). Stage-2 Sign-Aware GRPO then **amplified that probing policy 30–0 (`b = 30, c = 0, p = 1.86e-9`)**: `grpo_joint_ab_v2` ran live `EVAL (L0 ...)` probes on **`86/180`** OOD problems and solved **`58`** of them — driving `ood_triple_const_fold` from **`2/30 → 30/30 (100.0%)`** and `ood_shift_add_const_fold` from **`1/30 → 28/30 (93.3%)`** in single-shot greedy `k=1` (more than **2×** even `v1`'s `B=256` test-time search `36/180`!).

### 3.2 Track-B Frozen OOD `180` Per-Template Breakthrough

| Frozen Track-B OOD Template (`n = 30`) | `grpo_joint_ab_v1` | **`sft_joint_ab_v2`** | **`grpo_joint_ab_v2`** |
|---|---:|---:|---:|
| `ood_double_unfold_nat` | `0/30` | **`30/30` (`100.0%`)** | **`30/30` (`100.0%`)** |
| `ood_list_len_concat_assoc` | `18/30` | **`30/30` (`100.0%`)** | **`30/30` (`100.0%`)** |
| `ood_list_triple_concat_nil` | `0/30` | **`10/30` (`33.3%`)** | `0/30` |
| `ood_nat_nested_add_zero` | `30/30` | **`30/30`** | **`30/30`** |
| `ood_prop_four_var_cases` | `0/30` | `0/30` | `0/30` |
| `ood_reach_three_branch_inv` | `30/30` | **`30/30`** | **`30/30`** |
| **Total (`180`)** | `78/180` (`43.3%`) | **`130/180` (`72.2%`)** | **`120/180` (`66.7%`)** |

- Both `ood_double_unfold_nat` (`0/30 → 30/30`) and the Experiment 11 capacity dip `ood_list_len_concat_assoc` (`18/30 → 30/30`) reached **100%** cleanly!

### 3.3 External LLVM / Souper `52` Breakdown & `--no-mask` Spot-Check

| Souper Category (`n`) | `grpo_v1` (`k=1`) | `sft_v2` (`k=1`) | **`grpo_v2` (`k=1`)** | **`grpo_v2` (`k=16`)** | `grpo_v2` `--no-mask` |
|---|---:|---:|---:|---:|---:|
| `souper_identity_algebra` (`12`) | `0` | `0` | `0` | `0` | `0` |
| `souper_demorgan_bitwise` (`12`) | `3` | `2` | `3` | `3` | `3` |
| `souper_arith_bithacks` (`10`) | `0` | `2` | **`2`** | **`2`** | `2` |
| `souper_shift_mask_div` (`10`) | `3` | `4` | **`4`** | **`5`** | `4` |
| `souper_cross_width_clamp` (`8`) | `1` | `1` | `1` | **`2`** | `1` |
| **Total (`52`)** | `7/52` (`13.5%`) | `9/52` (`17.3%`) | **`10/52` (`19.2%`)** | **`12/52` (`23.1%`)** | **`10/52` (`19.2%`, `b=0, c=0, p=1.0`)** |

- **Zero-shot Souper solves (`grpo_v2 k=16`):** `demorgan_and_bv32`, `demorgan_or_bv32`, `xor_via_or_nand_bv32`, `xor_plus_2and_eq_add_bv16`, `add_bnot_plus1_eq_sub_bv32`, `and_mask_collapse_bv32`, `or_mask_collapse_bv16`, `umod_pow2_bv32`, `mul_pow2_bv32`, `lsb_ite_elim_bv32`, `sign_bit_branchless_bv32`, `branchless_abs_bv32`.
- **Diagnostic insight:** `souper_identity_algebra` (`0/12`) requires `cost == 0` (`Lt (cost ^0) N1`), a cost bound never seen in Track-A training (`bound >= N2`). Meanwhile, raw unmasked decoding (`--no-mask`) matched masked decoding **bit-for-bit (`10/52`, `b = 0, c = 0, p = 1.000`)** on Souper `52`, whereas on Lean `105` unmasked scored `35/105` vs. `48/105` masked (`b = 1, c = 14, p = 0.000977`), with `0/10` on `Init.Data.Bool` unmasked (`7/10` masked) — highlighting `mask.rs`'s high leverage on newer/rarer OOD Lean token distributions.

---

## 4. Key Takeaways & Handoff to Phase 6.4 (`3M → 10M → 28M` Scaling)

1. **Tool-use skills beat brute-force memorization on OOD synthesis:** Seeding general `EVAL (L0 0)` and witness-driven `EVAL (L0 <wit>)` strictly on ID templates enabled Stage-2 GRPO to more than **double** Track-A Frozen OOD `180` (`17.8% → 43.3%`, `p = 3.54e-9`, `30/30` on `ood_triple_const_fold`, `28/30` on `ood_shift_add_const_fold`).
2. **Track-B forced-failure seeding fixed `reach_k4`:** Achieving `ff = 28` across `21/30` Lean GRPO steps (`262` total live post-`BACK` recoveries) lifted `reach_k4_100` from `61% → 83%–85%` (`p = 0.000195`) with zero significant RL drop (`85% → 83%`, `p = 0.774`).
3. **Capacity ceiling at `9.71M` across 10 joint families motivates Phase 6.4:** While `v2` unlocked `ood_double_unfold_nat` (`30/30`), healed `ood_list_len_concat_assoc` (`30/30`), achieved live zero-axiom mid-branch `LEARN` (`3/18` on `sft_v2`, `2/23` on `grpo_v2`, plus `Nat.two_mul` at `k=16`), and lifted `Lean 105` to `52/105` (`56/105` at `k=16`), full multi-lemma unpadded proofs (`Nat.add_comm`, `List.reverse_reverse`, `Nat.right_distrib`) and `miniF2F.Algebra` (`0/8`, never seeded with direct `CALL ?0 := O_SMT` on pure `Int`) show clear headroom for **Phase 6.4's `3M → 10M → 28M` parameter scaling sweep**.
