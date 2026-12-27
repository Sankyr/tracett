# Experiment 06 — Matched-Training 3-Zone + `WIT` vs. 3-Zone no-`WIT` vs. Flat CoT Multi-Failure Depth Ablation

- **Date:** 2026-12-27
- **Hardware:** NVIDIA GeForce RTX 2070 SUPER (8 GB VRAM, WSL2 Ubuntu 26.04, PyTorch `2.16.0+cu132`, Triton `3.9.0`)
- **Matched Fresh `12l_256d` Checkpoints (9,999,694 params each, identical `seed=102` 20K train / 1K val problems, identical `1,891,743` train & `94,488` val positive-weight target tokens, identical SFT hyperparams):**
  - `checkpoints/sft_v2_12l_256d.pt` — trained natively on `data/sft_v2/` (`three_zone` + `WIT`)
  - `checkpoints/sft_v2_no_wit_12l_256d.pt` — trained natively on `data/sft_v2_no_wit/` (`three_zone_no_wit`)
  - `checkpoints/sft_v2_flat_cot_12l_256d.pt` — trained natively on `data/sft_v2_flat_cot/` (`flat_cot`)
- **Results JSON:** `checkpoints/exp06_matched_depth_ablation.json` (`30` arms / `7,500` live episodes, `37m24s` total)

---

## 1. Motivation & Matched-Training Parity

Experiment 05 tested `strip_wit=True` and `flat_cot=True` on models trained strictly on 3-Zone + `WIT`, leaving a train/test format-shift confounder. Experiment 06 eliminates that confounder completely by training three matched fresh `12l_256d` models natively on each trace format using the exact same `20,000` train / `1,000` val traces (`--seed 102`, `--mistake-prob 0.55`, `--smt-mistake-prob 0.50`, `--exclude-eval data/sft_v1/eval_problems.jsonl`, `rolled_back_weight = 0.0`, `8` epochs, `batch_size = 16`, `grad_accum = 2`, `block_size = 1024`, `--compile`, `seed = 42`):

| Model / Native Format | Train Segments | Total Train Tokens | Train Pos-Weight Tokens | Val Pos-Weight Tokens | Packed `1024`-Blocks (eff.) | Steps / Time | Best `val_loss` / `val_ppl` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`three_zone_wit`** (`sft_v2_12l_256d.pt`) | 33,740 | 9,405,355 | **1,891,743** | **94,488** | 9,477 (96.8%) | 2,376 / 27m10s | **0.0194** / **1.02** |
| **`three_zone_no_wit`** (`sft_v2_no_wit_12l_256d.pt`) | 33,740 | 8,869,354 | **1,891,743** | **94,488** | 8,929 (96.9%) | 2,240 / 24m58s | **0.0197** / **1.02** |
| **`flat_cot`** (`sft_v2_flat_cot_12l_256d.pt`) | 20,000 | 7,773,055 | **1,891,743** | **94,488** | 7,821 (97.0%) | 1,960 / 22m27s | **0.0196** / **1.02** |

All three checkpoints converged to virtually identical token-level validation loss (`0.0194–0.0197`, `val_ppl = 1.02`) on the exact same `94,488` masked command tokens.

---

## 2. Multi-Failure Depth Scaling Results (`k_fail ∈ {0, 1, 2, 3, 4}`)

Evaluated on the exact same `100` stratified held-out problems from `data/sft_v1/eval_problems.jsonl` (`40` `unary_bithack`, `25` `multi_arg_dag`, `25` `cross_width`, `10` `modular_cut`), where `k_fail = 0` is clean 1-shot solving and `k_fail = 1..4` injects `k_fail` consecutive distinct kernel-verified wrong attempts (`STEP -> TRY -> FAIL -> BACK`) before the model's recovery turn. Every model is evaluated strictly in its **native** format. Note that SFT training only ever included `0–2` mistakes (`k_fail = 3, 4` are OOD search depths).

### A. Greedy Decoding (`k = 1, T = 0.0`, `batch_problems = 20`)

| Depth `k_fail` | Format | `pass@1` | `E_TERM` | `repeat_wrong` | Avg Peak Tokens | Time (Throughput) | Peak VRAM |
|---:|---|---:|---:|---:|---:|---:|---:|
| **`0`** | `three_zone_wit` | **98.0%** | 0.00% | 0.0% | 244.3 | 36.6s (2.73 ep/s) | 0.57 GB |
| **`0`** | `three_zone_no_wit` | 97.0% | 0.00% | 0.0% | **241.8** | 43.2s (2.32 ep/s) | 0.57 GB |
| **`0`** | `flat_cot` | 97.0% | 0.00% | 0.0% | 248.3 | 45.6s (2.19 ep/s) | 0.57 GB |
| **`1`** | `three_zone_wit` | **99.0%** | 0.00% | 1.0% | 302.0 | 30.2s (3.32 ep/s) | 0.71 GB |
| **`1`** | `three_zone_no_wit` | **99.0%** | 0.00% | 1.0% | **283.8** | **29.9s (3.34 ep/s)** | **0.66 GB** |
| **`1`** | `flat_cot` | **99.0%** | 0.00% | 1.0% | 430.8 (+52%) | 32.2s (3.11 ep/s) | 1.00 GB |
| **`2`** | `three_zone_wit` | **99.0%** | 0.00% | 1.0% | 370.7 | 31.1s (3.22 ep/s) | 0.87 GB |
| **`2`** | `three_zone_no_wit` | 98.0% | 0.00% | 1.0% | **334.5** | **30.9s (3.24 ep/s)** | **0.77 GB** |
| **`2`** | `flat_cot` | **99.0%** | 0.00% | 1.0% | 625.4 (+87%) | 33.3s (3.00 ep/s) | 1.38 GB |
| **`3`** *(OOD)* | `three_zone_wit` | 97.0% | 0.18% | 1.0% | 443.1 | 43.9s (2.28 ep/s) | 1.04 GB |
| **`3`** *(OOD)* | `three_zone_no_wit` | **98.0%** | **0.00%** | 1.0% | **386.0** | **35.0s (2.85 ep/s)** | **0.89 GB** |
| **`3`** *(OOD)* | `flat_cot` | 96.0% | 0.71% | **0.0%** | 839.1 (+117%) | 65.1s (1.54 ep/s) | 2.03 GB |
| **`4`** *(2× max)* | `three_zone_wit` | 91.0% | 0.69% | **1.0%** | 523.1 | 86.7s (1.15 ep/s) | 1.23 GB |
| **`4`** *(2× max)* | `three_zone_no_wit` | **95.0%** | **0.00%** | 2.0% | **441.0** | **42.5s (2.35 ep/s)** | **1.00 GB** |
| **`4`** *(2× max)* | `flat_cot` | **83.0%** | **3.03%** | 2.0% | **1,087.5 (+147%)** | **123.7s (0.81 ep/s)** | **2.31 GB** |

### B. Sampled Decoding (`k = 4, T = 0.6`, `batch_problems = 10` → `B = 40`)

| Depth `k_fail` | Format | `pass@1` | `pass@4` | `E_TERM` | `repeat_wrong` | Avg Peak Tokens | Time (Throughput) | Peak VRAM |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **`0`** | `three_zone_wit` | **98.0%** | **98.0%** | 0.00% | 0.0% | 244.4 | **87.8s (4.55 ep/s)** | 1.07 GB |
| **`0`** | `three_zone_no_wit` | 96.8% | **98.0%** | 0.00% | 0.0% | **242.6** | 101.1s (3.96 ep/s) | 1.05 GB |
| **`0`** | `flat_cot` | 97.5% | **98.0%** | 0.00% | 0.0% | 253.0 | 98.1s (4.08 ep/s) | **1.03 GB** |
| **`1`** | `three_zone_wit` | **99.0%** | **99.0%** | 0.00% | 1.0% | 302.9 | **61.9s (6.47 ep/s)** | 1.29 GB |
| **`1`** | `three_zone_no_wit` | **99.0%** | **99.0%** | 0.00% | 1.0% | **284.7** | 63.3s (6.32 ep/s) | **1.18 GB** |
| **`1`** | `flat_cot` | **99.0%** | **99.0%** | 0.00% | 1.0% | 431.9 (+52%) | 66.7s (6.00 ep/s) | 1.86 GB |
| **`2`** | `three_zone_wit` | 98.8% | **99.0%** | 0.00% | 1.0% | 371.4 | **70.0s (5.72 ep/s)** | 1.60 GB |
| **`2`** | `three_zone_no_wit` | 98.0% | 98.0% | 0.00% | **0.8%** | **334.9** | 70.9s (5.64 ep/s) | **1.41 GB** |
| **`2`** | `flat_cot` | **99.0%** | **99.0%** | 0.00% | 1.0% | 625.9 (+87%) | 71.8s (5.57 ep/s) | 2.63 GB |
| **`3`** *(OOD)* | `three_zone_wit` | 97.2% | **98.0%** | 0.09% | 1.0% | 442.5 | 86.2s (4.64 ep/s) | 1.95 GB |
| **`3`** *(OOD)* | `three_zone_no_wit` | **98.0%** | **98.0%** | **0.00%** | 1.0% | **386.3** | **76.1s (5.26 ep/s)** | **1.64 GB** |
| **`3`** *(OOD)* | `flat_cot` | 95.5% | **98.0%** | 0.84% | **0.2%** | 838.6 (+117%) | 155.6s (2.57 ep/s) | 3.96 GB |
| **`4`** *(2× max)* | `three_zone_wit` | 91.5% | 93.0% | 1.21% | **1.2%** | 522.6 | 155.1s (2.58 ep/s) | 2.32 GB |
| **`4`** *(2× max)* | `three_zone_no_wit` | **95.0%** | **95.0%** | **0.04%** | 1.8% | **440.3** | **85.1s (4.70 ep/s)** | **1.87 GB** |
| **`4`** *(2× max)* | `flat_cot` | **85.2%** | **88.0%** | **2.69%** | **1.2%** | **1,075.3 (+144%)** | **276.5s (1.45 ep/s)** | **4.80 GB** |

---

## 3. Key Scientific Takeaways

1. **Separating Format Shift (Exp 05) from True Depth-Scaling Gains (Exp 06):** When trained natively, `flat_cot` matches 3-Zone at in-distribution depths (`k_fail = 1, 2`: `99.0%` greedy and `k=4`), proving that Experiment 05's `98% → 51%` collapse at `k_fail = 1` was predominantly a train/test format-shift artifact.
2. **3-Zone Transactional Truncation Wins Decisively on Accuracy, Speed, and Memory at Deep Search Depths (`k_fail = 3, 4`):**
   - **Context growth per failure:** `three_zone_no_wit` adds **`+50` tok/fail** (`242 → 441`) and `three_zone_wit` adds **`+70` tok/fail** (`244 → 523`), whereas `flat_cot` adds **`+210` tok/fail (3.0×–4.2× faster growth!)**, blowing past the `1,024`-token SFT context boundary at just `k_fail = 4` (`1,088` tokens).
   - **Accuracy at `k_fail = 4`:** `three_zone_no_wit` (**`95.0%`** greedy / **`95.0%`** `pass@4`) beats `flat_cot` (**`83.0%`** greedy / **`88.0%`** `pass@4`) by **+12.0% greedy / +9.8% `k=4` `pass@1` / +7.0% `pass@4`**, while `three_zone_wit` (**`91.0%`** greedy / **`93.0%`** `pass@4`) beats `flat_cot` by **+8.0% greedy / +6.3% `k=4` `pass@1` / +5.0% `pass@4`**.
   - **Syntax reliability (`E_TERM`) at `k_fail = 4`:** **`0.00%`** (`no_wit`) and **`0.69%`** (`+wit`) vs. **`3.03%`** (`flat_cot`) greedy; **`0.04%`** (`no_wit`) and **`1.21%`** (`+wit`) vs. **`2.69%`** (`flat_cot`) at `k=4`.
   - **Inference compute & VRAM at `k_fail = 4` (`k=4`, `B=40`):** `three_zone_no_wit` runs **3.25× faster** (`85.1s` vs. `276.5s`, `4.70` vs. `1.45 ep/s`) and uses **2.57× less VRAM** (`1.87 GB` vs. `4.80 GB`, where Flat CoT already consumes 60% of an 8 GB GPU at depth 4).
3. **Nuanced `WIT` Tradeoff on Track-A BV Synthesis:** Once trained natively without `WIT`, `three_zone_no_wit` slightly trails `three_zone_wit` at shallow depths (`-1.0%` at `k_fail = 0, 2`) but **outperforms `three_zone_wit` at `k_fail = 4` (`95.0%` vs. `91.0%`, `0.00%` vs. `0.69%` `E_TERM`, `2.0×` faster)** because stripping `WIT` saves `82` tokens of context at depth 4 (`441` vs. `523`). On Track-A problems where `L0` already specifies the function completely, compact `BAN` tombstones generalize farthest in depth—whereas on under-specified / inductive / Track-B theorem-proving tasks, `WIT` counterexamples remain a valuable diagnostic lever to re-ablate natively in Milestone 5.
