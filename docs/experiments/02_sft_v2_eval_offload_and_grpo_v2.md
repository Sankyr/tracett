# Experiment 02 — Fresh Stage-1 `sft_v2` (`EVAL` Constant-Folding Offload + `O_SMT` `E_CONF` Recovery) & Stage-2 Sign-Aware GRPO (`v2`)

- **Date:** 2026-12-27
- **Hardware:** NVIDIA GeForce RTX 2070 SUPER (8 GB VRAM, WSL2 Ubuntu 26.04, PyTorch `2.16.0+cu132`, Triton `3.9.0`)
- **Checkpoints:**
  - `checkpoints/sft_v2_12l_256d.pt` (fresh Stage-1 SFT, best saved at step `2,376`, `val_loss = 0.0194`, `val_ppl = 1.02`)
  - `checkpoints/grpo_v2_sign_aware.pt` (50 steps / 1,200 live RL episodes from `sft_v2_12l_256d.pt`)
- **Eval JSONs:** `checkpoints/sft_v2_eval_baseline.json`, `checkpoints/grpo_v2_eval_results.json`

---

## 1. Hypothesis & Experimental Changes vs. Experiment 01 (`sft_v1`)

Experiment 01 (`sft_v1`) achieved `89.0%` greedy `pass@1` (`100%` on `cross_width`, `modular_cut`, `multi_arg_dag`), with all 11 misses concentrated in `unary_bithack` (`57.7%`). Trace inspection revealed two clean bottlenecks:
1. **Mental hex arithmetic bottleneck:** The 10M model predicted the exact right circuit topology (`add`, `band`/`bor`, `lshr`) but miscomputed multi-byte hex folds (e.g., `0x7F - 3`, `0x3FFF & 0xAC`) in a single forward pass.
2. **Unseen `O_SMT` `FAIL E_CONF` recovery regime:** `sft_v1` mistake traces only used `O_FUZZ` (`FAIL E_TEST`), so when live rollouts hit `O_SMT` (`FAIL E_CONF WIT [...]`), the model emitted `BACK @0` cleanly and then looped on the banned constant.

**Changes implemented in `sft_v2` (`datagen.py` & `grpo.py`):**
- **Deterministic `EVAL` constant-folding offloading (`fold_eval_cmds`):** Across all 14 constant-folding / power-of-2 templates in `unary_bithack`, traces emit `EVAL (<op> c1 c2)` (pure syntactic copy from `L0`), read the exact Rust evaluator reply `RES <folded>`, and copy `<folded>` into `STEP @0`.
- **`O_SMT` `FAIL E_CONF` recovery traces (`--smt-mistake-prob 0.50`):** 50% of mistake branches run `CALL ?1 := O_SMT` → `FAIL E_CONF WIT [...]` → `BACK @0` → `<Z2> BAN ... FAIL E_CONF WIT [...]` → `EVAL` / corrected `STEP @0`.
- **Frozen shared benchmark (`--exclude-eval data/sft_v1/eval_problems.jsonl`):** Strictly excludes all 500 `sft_v1` eval problems from `sft_v2` train/val for exact apples-to-apples comparisons.
- **New OOD composed-circuit benchmark (`data/sft_v2/ood_eval_problems.jsonl`, 180 problems):** 6 unseen composed templates (`ood_triple_const_fold`, `ood_shift_add_const_fold`, `ood_div_pow2_add_sub_fold`, `ood_masked_xor_shift_fold`, `ood_relu_plus_fold`, `ood_bithack_mask_compose`).
- **Entropy regularization in Stage-2 GRPO (`--entropy-coef 0.005`):** Added to `grpo_update_step` to prevent the `pass@4` sampling entropy collapse seen in Milestone 4's `v1` GRPO run.

---

## 2. Dataset (`data/sft_v2`) & Fresh Stage-1 SFT Curve

Generated in `5m17s` with 100% kernel & `logit_mask` verification (`seed=102`, `500` frozen `sft_v1` eval specs excluded):
- **Train:** `20,000` problems (`33,740` segments, `11,011` mistake traces, `9,405,355` tokens, `1,891,743` positive-weight tokens, `9,477` packed `1024`-token blocks at **96.8%** efficiency).
- **Val:** `1,000` problems (`1,732` segments, `484,303` tokens, `94,488` positive-weight tokens).
- **OOD eval:** `180` problems (`30` per each of the 6 unseen composed templates).

Trained fresh `12l_256d` (`9,999,694` params) for `8` epochs (`2,376` steps) in `27m10s` (`--compile`, `batch_size=16`, `grad_accum=2`, `block_size=1024`, flat `6.28 GB` VRAM):

| Step | Val Loss (`sft_v2`) | Val PPL (`sft_v2`) | Note |
| ---: | ---: | ---: | :--- |
| 250 | `0.1108` | `1.12` | warmup |
| 500 | `0.0346` | `1.04` | plateau |
| 750 | `0.0264` | `1.03` | plateau |
| 1,000 | `0.0247` | `1.02` | beats `sft_v1` final best (`0.0252`) before halfway |
| 1,250 | `0.0229` | `1.02` | plateau |
| 1,750 | `0.0217` | `1.02` | pre-decay |
| 2,000 | `0.0201` | `1.02` | WSD decay |
| 2,250 | `0.0195` | `1.02` | WSD decay |
| 2,376 | **`0.0194`** | **`1.02`** | **final best (-23% lower loss vs. `sft_v1`)** |

---

## 3. Head-to-Head Evaluation Results (`sft_v1` → `sft_v2` → `grpo_v2_sign_aware`)

### A. Frozen `sft_v1` Held-Out Benchmark (0% leakage across all runs)

| Metric | Stage-1 `sft_v1` | Stage-1 `sft_v2` (fresh) | Stage-2 `grpo_v2_sign_aware` |
|---|---:|---:|---:|
| **Greedy 100 `pass@1` (all 4 families)** | 89.0% (`89/100`) | **98.0% (`98/100`)** | **98.0% (`98/100`)** |
| — `cross_width` | 100.0% (`21/21`) | **100.0% (`21/21`)** | **100.0% (`21/21`)** |
| — `modular_cut` | 100.0% (`27/27`) | **100.0% (`27/27`)** | **100.0% (`27/27`)** |
| — `multi_arg_dag` | 100.0% (`26/26`) | **100.0% (`26/26`)** | **100.0% (`26/26`)** |
| — `unary_bithack` | 57.7% (`15/26`) | **92.3% (`24/26`, +34.6%)** | **92.3% (`24/26`)** |
| **Greedy 100 `E_TERM` rate** | 0.00% | **0.00%** | **0.00%** |
| **`unary40 (k=4, T=0.6)` `pass@1` / `pass@4`** | 56.9% / 72.5% | 95.6% / **97.5%** (`39/40`) | **96.2%** / **97.5%** (`39/40`) |
| **`unary40 (k=4)` `dup_ban`** | 34 | 14 | **6 (-57%)** |

### B. Unseen OOD Composed-Circuit Benchmark (`data/sft_v2/ood_eval_problems.jsonl`, 60 problems)

| Metric | Stage-1 `sft_v2` | Stage-2 `grpo_v2_sign_aware` | Delta |
|---|---:|---:|---:|
| **OOD 60 Greedy `pass@1`** | 8.3% (`5/60`) | 8.3% (`5/60`) | 0.0% |
| **OOD 60 Greedy `E_TERM` rate** | 4.65% | **2.23%** | **-52% syntax errors** |
| **OOD 60 Greedy `BACK` eps** | 46 | **47** | preserved |
| **OOD 60 (`k=4, T=0.6`) `pass@1` / `pass@4`** | 9.2% / 10.0% | 8.8% / 10.0% | preserved |
| **OOD 60 (`k=4`) `BACK` eps / `back_rec`** | 184 / 0.0% | **188 / 0.5%** | +4 eps / +0.5% |
| **OOD 60 (`k=4`) `dup_ban`** | 333 | **197** | **-41% duplicate `BAN`s** |

---

## 4. Key Takeaways

1. **Tool offloading (`EVAL`) transforms small-LM symbolic reasoning:** Offloading multi-byte hex arithmetic to the deterministic Rust kernel lifted a 10M-parameter model from `57.7% → 92.3%` on `unary_bithack` (`89.0% → 98.0%` overall greedy `pass@1`, `97.5%` `pass@4`, `0.00%` `E_TERM`) with zero architectural changes and the exact same 20K-problem budget.
2. **Entropy regularization (`--entropy-coef 0.005`) eliminated `pass@4` collapse:** Unlike `v1` GRPO (which sharpened `pass@4` from `72.5% → 62.5%`), `grpo_v2_sign_aware` preserved `97.5%` `pass@4`, nudged `unary40` `pass@1` up (`95.6% → 96.2%`), cut duplicate `BAN` loops by **57%** on ID and **41%** on OOD, and cut OOD `E_TERM` syntax errors by **52%** (`4.65% → 2.23%`) while keeping `BACK` fully intact.
3. **RLVR support boundary on zero-shot OOD compositions:** On unseen OOD templates where `sft_v2`'s `val_ppl = 1.02` prior already gives non-zero support (`ood_bithack_mask_compose`: `50–60%`), GRPO has immediate signal. On templates with `0/6` discovery rate (e.g., `ood_shift_add_const_fold`, where `sft_v2` was a single token `c_op add` vs. `c_op sub` away from 100% solved, or `ood_relu_plus_fold`, where `sft_v2` autonomously invented a modular local cut), RLVR requires non-zero `pass@G` support (`G = 16–32` rollouts or gradual compositional curriculum) to unlock positive advantages.
