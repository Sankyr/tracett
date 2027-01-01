# Experiment 13b: Reviewer Control Experiments (Unmasked Decoding & Step-Matched Track-B Transfer)

**Date:** 2026-12-28  
**Milestone:** Milestone 6, Phase 6.2b (addressing Critiques #1 and #2 in [`docs/archive/REVIEW_CRITIQUES.md`](../archive/REVIEW_CRITIQUES.md))  
**Hardware:** Local NVIDIA RTX 2070 SUPER (8 GB VRAM, WSL2 Ubuntu 26.04)  
**Checkpoints:**
- Control 1 (Unmasked Decoding): `checkpoints/grpo_joint_ab_plain_12l_256d.pt` (`Plain 12l_256d`, `9.71M` params, `wit_policy="latest_1"`)
- Control 2 (Step-Matched Track-B Control): `checkpoints/sft_track_b_plain_stepmatched.pt` (`Plain 12l_256d`, `9.71M` params, `3,920` steps on `data/track_b_v1/`, `wit_policy="latest_1"`)  
**Results JSON:** `checkpoints/exp13b_reviewer_controls.json`  
**Evaluator & Unit Test:** [`python/tracett_lm/eval_phase62b.py`](../../python/tracett_lm/eval_phase62b.py), [`tests/lm/test_reviewer_controls.py`](../../tests/lm/test_reviewer_controls.py)

---

## 1. Motivation

Before proceeding to Phase 6.3 (mid-branch `LEARN` lemma invention & expanded external benchmarks), we executed two reviewer-driven control experiments designed to audit the two sharpest methodological questions from Experiments 01–12:

1. **Control 1 — Unmasked-Decoding Sanity Check (Critique #2):** Across Experiments 01–12, `0.00% E_TERM` was measured under the ~120-LoC LL(2) + scope/arity logit mask (`crates/tracett-core/src/mask.rs`). Does the `9.71M` policy actually internalize the 252-token syntax, canonical literals, and De Bruijn `^k`/`$j` scoping in its weights, or is `mask.rs` doing the heavy lifting?
2. **Control 2 — Step-Matched Track-B-Only Transfer Control (Critique #1):** In [Experiment 11](11_joint_track_a_and_b.md), co-training Track A + Track B jumped zero-shot **Real Lean 4 `Init` 30** greedy `pass@1` from **`46.7%` (`14/30`) → `83.3%` (`25/30`, `p = 0.00342`)** without RL. Because `sft_joint_ab` trained for `3,920` total optimizer steps (vs. `1,600` steps for the `8`-epoch Track-B specialist `sft_track_b_plain_12l_256d.pt`), how much of that `+36.6%` (`+11/30`) jump was an **optimization-budget effect** vs. **genuine cross-domain Track-A → Track-B symbolic transfer**?

---

## 2. Control 1 — Raw 256-Way Unmasked Greedy Decoding (`use_mask=False`)

We disabled `session.logit_mask(...)` completely (`use_mask=False`, raw 256-way argmax with zero masking of any token; any out-of-vocab byte `>= 252` is cleanly routed to `FAIL E_TERM`) and evaluated flagship `checkpoints/grpo_joint_ab_plain_12l_256d.pt` greedily (`k=1, T=0.0`, `wit_policy="latest_1"`) across **1,179 problems** spanning both Rust Track-A and Lean 4 Track-B, paired exactly against Experiment 12's masked outcomes:

| Benchmark (`n`) | Masked `pass@1` (Exp 12) | **Unmasked `pass@1`** (`95%` Wilson CI) | Unmasked `E_TERM` | Avg Peak Tok | Paired McNemar (`b` unm-only / `c` mask-only, `p`) |
|---|---:|---:|---:|---:|---|
| Spec Track-A (`4`: `6.1, 6.4, 6.5, 6.8`) | `4/4` (`100.0%`) | **`4/4` (`100.0%`)** `[51.0%, 100.0%]` | `0.00%` | `203.8` | `0 / 0`, `p = 1.000` |
| Spec Track-B (`5`: `6.2, 6.3, 6.6, 6.7, 6.9`) | `5/5` (`100.0%`) | **`5/5` (`100.0%`)** `[56.6%, 100.0%]` | `0.00%` | `273.0` | `0 / 0`, `p = 1.000` |
| Track-A Frozen ID (`500`) | `487/500` (`97.4%`) | **`487/500` (`97.4%`)** `[95.6%, 98.5%]` | `0.00%` | `241.0` | `0 / 0`, `p = 1.000` |
| Track-A Disjoint Rung-1 OOD (`140`) | `113/140` (`80.7%`) | **`113/140` (`80.7%`)** `[73.4%, 86.4%]` | `0.18%` | `258.7` | `0 / 0`, `p = 1.000` |
| Track-B Frozen ID (`500`) | `477/500` (`95.4%`) | **`477/500` (`95.4%`)** `[93.2%, 96.9%]` | `2.02%` | `446.6` | `0 / 0`, `p = 1.000` |
| **Subtotal (Spec + ID + Rung-1, `n = 1,149`)** | **`1,086/1,149` (`94.5%`)** | **`1,086/1,149` (`94.5%`)** | **`0.00–2.02%`** | — | **`0 / 0` discordant pairs!** |
| **Real Lean 4 `Init` (`30`, unseen OOD)** | `24/30` (`80.0%`) | **`22/30` (`73.3%`)** `[55.6%, 85.8%]` | `19.51%` | `304.8` | `0 / 2`, `p = 0.500` |

### Control 1 Breakdown & Verdict
- **Zero discordant pairs across `1,149` problems (`b = 0, c = 0`):** On all 9 Spec worked examples, Track-A ID `500` (`0.00% E_TERM`), Track-A Disjoint Rung-1 `140` (`0.18% E_TERM`), and Track-B ID `500` (`2.02% E_TERM`, `125/125` on `nat_induction`, `list_induction`, `reach_invariants` and `102/125` on `prop_logic`), raw 256-way unmasked decoding produces **bit-for-bit identical pass/fail outcomes** to masked decoding.
- **Exact role of `mask.rs` on zero-shot OOD (`Lean Init 30`):** Unmasked decoding still solves **`22/30 (73.3%)`** cleanly (`Init.Core.Prop` `6/10`, `Init.Data.List` `7/8`, `StateSpace.Inv` `4/4`, `Init.Data.Nat` `5/8`). The only 2 regressions are `Init.Data.Nat.zero_add` and `Init.Data.Nat.add_zero`, where unmasked sampling drifted into syntactic `E_TERM` loops (`6` and `8` `E_TERM` turns respectively, pushing overall `Lean Init 30` `E_TERM` to `19.51%`).
- **Verdict (Critique #2 Resolved):** The `9.71M` transformer weights have genuinely mastered TraceTT's 252-token grammar, canonical encoding, and De Bruijn scoping (`0/1,149` discordant pairs across ID + Spec + Rung-1). The LL(2) logit mask acts strictly as a **zero-overhead OOD safety rail** (+`2/30` on zero-shot Lean `Init`, eliminating `19.51% → 0.00%` OOD `E_TERM`), not a crutch.

---

## 3. Control 2 — Step-Matched Track-B-Only SFT Control (`3,920` Steps)

### Training Setup & Dynamics
We trained `checkpoints/sft_track_b_plain_stepmatched.pt` on `data/track_b_v1/` (`3,190` packed blocks at `block_size=2048`, `98.0%` packing efficiency) matching `sft_joint_ab_plain_12l_256d.pt`'s **exact optimizer budget and WSD LR schedule**:
- `--arch 12l_256d --no-mudd --no-xsa` (`9,706,496` params)
- `--epochs 20 --max-steps 3920 --batch-size 8 --grad-accum 2 --block-size 2048 --warmup-steps 300 --compile --seed 42`
- WSD cooldown started at `step 2940` (`0.75 × 3920`), bit-for-bit matching `sft_joint_ab`.
- **Wall-clock & VRAM:** `43m 00s`, `2.38 GB` peak VRAM.
- **Convergence curve:** `val_loss` improved through `step 3500` (`best_val_loss = 0.0082`, `best_val_ppl = 1.01`; `final val_loss = 0.0083` at `step 3920`), while `train_loss` dropped to `0.0008` by epoch 18 — slightly higher validation loss than both `1,600`-step `sft_track_b_plain` (`0.0078`) and `3,920`-step `sft_joint_ab`'s Track-B validation split (`0.0078`, which saw only `10` Track-B epochs instead of `20`).

### Head-to-Head Results (Masked Greedy `k=1` + `Lean Init 30` `k=4`, `wit_policy="latest_1"`)

| Benchmark (`n`) | `sft_track_b_plain` (`1,600` steps, 8 ep) | **`sft_track_b_stepmatched`** (`3,920` steps, 20 ep) | `sft_joint_ab_plain` (`3,920` steps, 10 A + 10 B) | McNemar: `TB_3920` vs `TB_1600` (`b/c, p`) | McNemar: `Joint_3920` vs `TB_3920` (`b/c, p`) |
|---|---:|---:|---:|---|---|
| Track-B `val_loss` | `0.0078` | `0.0082` (step `3,500`) | **`0.0078`** | — | — |
| Spec Track-B (`5`) | `5/5` (`100.0%`) | **`5/5` (`100.0%`)** | **`5/5` (`100.0%`)** | `0 / 0`, `p = 1.000` | `0 / 0`, `p = 1.000` |
| Track-B Frozen ID (`500`) | `474/500` (`94.8%`) | **`479/500` (`95.8%`)** `[93.7%, 97.2%]` | `478/500` (`95.6%`) | `15 / 10`, `p = 0.424` | `10 / 11`, `p = 1.000` |
| Track-B Frozen OOD (`180`) | `90/180` (`50.0%`) | **`90/180` (`50.0%`)** `[42.8%, 57.2%]` | `78/180` (`43.3%`) | `0 / 0`, `p = 1.000` | `0 / 12`, **`p = 0.000488`** |
| **Real Lean 4 `Init` `30` (`k=1`)** | `14/30` (`46.7%`) | **`21/30` (`70.0%`)** `[52.1%, 83.3%]` | **`25/30` (`83.3%`)** | `8 / 1`, **`p = 0.0391`** | `4 / 0`, `p = 0.125` |
| **Real Lean 4 `Init` `30` (`k=4, T=0.6`)** | `16/30` (`53.3%`) | **`22/30` (`73.3%`)** `[55.6%, 85.8%]` | **`25/30` (`83.3%`)** | `8 / 2`, `p = 0.109` | `3 / 0`, `p = 0.250` |
| Lean `Init` Pure-Proof Zero-Axiom Audit | `12/26` (`0` axioms) | **`18/26` (`0` axioms)** + `3/4` Inv | **`21/26` (`0` axioms)** + `4/4` Inv | `0` SMT violators | `0` SMT violators |

### Per-Category & Theorem-Level Decomposition on Real Lean 4 `Init` 30 (`k=1`)

| Category (`n`) | `TB_1600` (`14/30`) | `TB_3920` (`21/30`) | `Joint_3920` (`25/30`) |
|---|---:|---:|---:|
| `Init.Core.Prop` (`10`) | `5/10` | `6/10` | `6/10` |
| `Init.Data.List` (`8`) | `4/8` | `6/8` | **`8/8`** |
| `Init.Data.Nat` (`8`) | `3/8` | `6/8` | **`7/8`** |
| `StateSpace.Inv` (`4`) | `2/4` | `3/4` | **`4/4`** |

- **Gained by extra optimization steps (`TB_3920` vs `TB_1600`, `+8 / -1`, `p = 0.0391`):**
  - Gained (`8`): `Init.Core.Or.resolve_left`, `Init.Data.Nat.zero_add`, `Init.Data.Nat.add_zero`, `Init.Data.Nat.zero_mul`, `Init.Data.Nat.mul_zero`, `Init.Data.List.nil_append`, `Init.Data.List.append_nil`, `StateSpace.Counter.nonneg_inc_reset`.
  - Lost (`1`): `Init.Data.Nat.succ_inj`.
- **Gained by Joint A+B co-training at matched `3,920` steps (`Joint_3920` vs `TB_3920`, `+4 / -0`, `p = 0.125`):**
  - Gained (`4`): `Init.Data.Nat.mul_one`, `Init.Data.List.cons_inj_head`, `Init.Data.List.cons_ne_nil`, `StateSpace.Counter.bounded_dec_clamp`.
  - Lost (`0`): **zero regressions** across all 30 theorems.
- **Track-B ID `500` & OOD `180` nuance:**
  - On **Track-B ID `500`**, both `3,920`-step runs lift `prop_logic` (`99/125 → 104/125` for `TB_3920`, `103/125` for `Joint_3920`) while staying `125/125` on the other 3 families.
  - On **Track-B OOD `180`**, `TB_3920` matches `TB_1600` bit-for-bit (`90/180`, `b=0, c=0`), whereas `Joint_3920` drops `12/30` on `ood_list_len_concat_assoc` (`30/30 → 18/30`, `p = 0.000488`) under shared `9.71M` capacity.

---

## 4. Honest Scientific Verdict & Impact on Milestone 6

1. **Critique #2 (Logit Mask) — Decisively Resolved:** Raw 256-way unmasked decoding matches masked decoding on **1,149 / 1,149** Spec, Track-A ID/Rung-1, and Track-B ID problems with **0 discordant pairs**, and still achieves `73.3%` (`22/30`) on zero-shot Real Lean 4 `Init` 30. The `9.71M` policy genuinely learned the language in its weights.
2. **Critique #1 (Exp 11 Transfer Attribution) — Properly Decomposed & Refined:** Running the step-matched control was essential — it caught a real confounder in Experiment 11's raw `+36.6%` (`+11/30`) comparison against the `1,600`-step Track-B specialist:
   - **`+23.3%` (`+7/30`, `p = 0.0391`)** of the jump is an **optimization-horizon effect**: the original `8`-epoch (`1,600`-step) Track-B SFT specialist was under-trained for zero-shot Lean `Init` transfer (even though its ID `val_loss` had already reached `0.0078`).
   - **`+13.3%` (`+4/30`, `b = 4, c = 0`, `p = 0.125`)** is the **step-matched Joint A+B advantage** at `3,920` steps (achieved with **half** as many Track-B epochs — `10` vs. `20` — and a **better** Track-B validation loss of `0.0078` vs. `0.0082`, with zero regressions and `k=4` also favoring Joint `25/30` vs `22/30`).
   - **Claim discipline:** We do **not** claim `p < 0.05` step-matched Track-A → Track-B transfer at `n = 30` (where two-sided McNemar requires at least `6–0` for `p = 0.031`). Instead, we report the exact decomposed numbers (`14/30 → 21/30` from `3,920` steps, `21/30 → 25/30` directional `4–0` gain from Joint A+B regularization/transfer) and carry `sft_track_b_plain_stepmatched.pt` forward into **Phase 6.3's expanded `100+` Lean 4 benchmark**, which has the statistical power to test the residual `+13%` Joint A+B transfer effect decisively.
   - Note that the reverse-direction transfer in Experiment 11 (**Track B → Track A Frozen OOD `180`: `+5.6%`, `22/180 → 32/180`, `p = 0.00635`**) remains unaffected because `sft_v2_plain` (`5,000` steps) actually trained for *more* steps than `sft_joint_ab` (`3,920` steps)!
