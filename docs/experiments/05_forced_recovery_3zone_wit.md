# Experiment 05 — Forced-Recovery Ablation (3-Zone + `WIT` vs. 3-Zone no-`WIT` vs. Flat CoT)

- **Date:** 2026-12-27
- **Hardware:** NVIDIA GeForce RTX 2070 SUPER (8 GB VRAM, WSL2 Ubuntu 26.04, PyTorch `2.16.0+cu132`, Triton `3.9.0`)
- **Evaluated Checkpoints (no new training):**
  - `checkpoints/sft_v2_12l_256d.pt` (fresh Stage-1 SFT, `val_loss = 0.0194`, `98.0%` clean greedy `pass@1`)
  - `checkpoints/grpo_v3_ood_curriculum.pt` (Milestone 4.5 Stage-2 Sign-Aware GRPO, `G=16`, 3-rung curriculum)
- **Results JSON:** `checkpoints/exp05_forced_recovery.json` (`24` arms / `6,000` live episodes, `27m14s` total)

---

## 1. Motivation & Experimental Protocol

> **Scope Note (Format-Shift vs. Matched Training):** Experiment 05 evaluates **eval-time prompt perturbations** (`strip_wit=True` and `flat_cot=True`) on models trained natively on 3-Zone + `WIT`, measuring how strongly 3-zone-trained models rely on Zone-3 truncation and `WIT` at inference time. For the **matched-training comparison** (training fresh `12l_256d` checkpoints natively on `flat_cot` and `three_zone_no_wit` and scaling failure depth across `k_fail ∈ {0..4}`), see [Experiment 06](06_matched_3zone_vs_flat_cot.md).

Clean 1-shot evaluations of `sft_v2` and `grpo_v3` solve `98%` of held-out problems on attempt 1, masking the causal contribution of TraceTT's **3-Zone transactional truncation (`BACK`/`BAN`)** and **counterexample witnesses (`WIT [...]`)**. Experiment 05 forces both 10M models off a realistic, kernel-verified wrong first attempt and measures self-correction directly:

- **Benchmark (`100` stratified held-out problems from `data/sft_v1/eval_problems.jsonl`):**
  - Families: `40` `unary_bithack`, `25` `multi_arg_dag`, `25` `cross_width`, `10` `modular_cut` (child-`BACK @1` after a surviving `STEP @0`).
  - Failure modes: `51` `O_FUZZ` (`FAIL E_TEST WIT [...]`) + `49` `O_SMT` (`FAIL E_CONF WIT [...]`), constructed via single semantic mutations (`ashr ↔ lshr`, `band ↔ bor`, `add ↔ sub`, swapped `extract` slices, off-by-1 shift/constant) verified in `tracett_core.Session`.
- **Two Entry Points:**
  - **`post_back`:** `STEP @0 := <wrong>` → `TRY` → `FAIL ... WIT [...]` → `BACK @0` (model starts from `<Z2> BAN @0 := <wrong> FAIL ... WIT [...] <Z3>`, or Zone-3 child `BAN @1` on `modular_cut`).
  - **`pre_back`:** `STEP @0 := <wrong>` → `TRY` → `FAIL ... WIT [...]` (model must autonomously emit `BACK @0`/`BACK @1` first, then recover).
- **Three Prompt Conditions (fair kernel semantics — `allow_back_in_flat=True` so Flat CoT can legally reset slots in the kernel while keeping its prompt strictly chronological/untruncated):**
  1. **3-Zone + `WIT`** (default TraceTT v11 protocol)
  2. **3-Zone no-`WIT`** (`strip_wit=True` removes `WIT [...]` clauses from `FAIL` and `BAN`)
  3. **Flat CoT** (`flat_cot=True` keeps the full chronological failed transcript in context with no Zone-3 truncation)

---

## 2. Full 24-Arm Results (`100` Forced-Recovery Problems × `2` Models × `2` Entries × `3` Conditions × `2` Modes)

### A. `post_back` Entry (Model Starts Directly After `BACK` / `BAN`)

| Model | Condition | Greedy `pass@1` | `k=4` `pass@1` / `pass@4` | `E_TERM` (greedy / `k=4`) | `repeat_wrong` (greedy / `k=4`) | `dup_ban` (greedy / `k=4`) | Peak Prompt Tokens (greedy) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`sft_v2`** | **3-Zone + `WIT`** | **98.0%** | **98.2% / 99.0%** | **0.00% / 0.00%** | **0.0% / 0.0%** | 2 / 7 | **303.3** |
| **`sft_v2`** | **3-Zone no-`WIT`** | 90.0% (-8.0%) | 89.2% / 93.0% | 4.40% / 5.83% | 0.0% / 0.0% | 2 / 7 | 280.8 |
| **`sft_v2`** | **Flat CoT** | 51.0% (-47.0%) | 53.8% / 69.0% | 42.84% / 40.86% | 1.0% / 1.2% | 2 / 14 | 433.4 (+43%) |
| **`grpo_v3`** | **3-Zone + `WIT`** | **98.0%** | **98.5% / 100.0%** | **0.00% / 0.00%** | **0.0% / 0.0%** | **2 / 2 (-71%)** | **307.4** |
| **`grpo_v3`** | **3-Zone no-`WIT`** | 91.0% (-7.0%) | 90.5% / 96.0% | 2.09% / 1.71% | 0.0% / 0.0% | 2 / 2 | 286.0 |
| **`grpo_v3`** | **Flat CoT** | 44.0% (-54.0%) | 46.8% / 62.0% | 38.76% / 37.05% | 1.0% / 1.2% | 3 / 8 | 421.1 (+37%) |

### B. `pre_back` Entry (Model Must Emit `BACK` Autonomously After `FAIL ... WIT [...]`, Then Recover)

| Model | Condition | `back_emit` (greedy / `k=4`) | Greedy `pass@1` | `k=4` `pass@1` / `pass@4` | `E_TERM` (greedy / `k=4`) | `repeat_wrong` (greedy / `k=4`) | Peak Prompt Tokens (greedy) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`sft_v2`** | **3-Zone + `WIT`** | **100.0% / 100.0%** | **98.0%** | **98.0% / 98.0%** | **0.00% / 0.00%** | **0.0% / 0.0%** | **302.8** |
| **`sft_v2`** | **3-Zone no-`WIT`** | 100.0% / 100.0% | 90.0% (-8.0%) | 90.0% / 92.0% | 3.25% / 3.62% | 0.0% / 0.0% | 281.4 |
| **`sft_v2`** | **Flat CoT** | 100.0% / 100.0% | 51.0% (-47.0%) | 51.2% / 71.0% | 37.56% / 37.08% | 1.0% / 1.5% | 432.0 (+43%) |
| **`grpo_v3`** | **3-Zone + `WIT`** | **100.0% / 100.0%** | **98.0%** | **98.5% / 99.0%** | **0.00% / 0.00%** | **0.0% / 0.0%** | **306.9** |
| **`grpo_v3`** | **3-Zone no-`WIT`** | 100.0% / 100.0% | 91.0% (-7.0%) | 89.2% / 92.0% | 1.31% / 1.62% | 0.0% / 0.0% | 286.7 |
| **`grpo_v3`** | **Flat CoT** | 100.0% / 100.0% | 44.0% (-54.0%) | 50.0% / 67.0% | 34.23% / 32.26% | 1.0% / 1.8% | 419.7 (+37%) |

### C. Per-Family Breakdown (`post_back`, Greedy `k=1`)

| Model | Condition | `unary_bithack` (40) | `multi_arg_dag` (25) | `cross_width` (25) | `modular_cut` (10) |
|---|---|---:|---:|---:|---:|
| **`sft_v2`** | **3-Zone + `WIT`** | **95.0%** | **100.0%** | **100.0%** | **100.0%** |
| **`sft_v2`** | **3-Zone no-`WIT`** | 95.0% | 100.0% | 100.0% | **20.0% (-80%)** |
| **`sft_v2`** | **Flat CoT** | **30.0% (-65%)** | **64.0% (-36%)** | **52.0% (-48%)** | 100.0% |
| **`grpo_v3`** | **3-Zone + `WIT`** | **95.0%** | **100.0%** | **100.0%** | **100.0%** |
| **`grpo_v3`** | **3-Zone no-`WIT`** | 95.0% | 100.0% | 100.0% | **30.0% (-70%)** |
| **`grpo_v3`** | **Flat CoT** | **25.0% (-70%)** | **60.0% (-40%)** | **36.0% (-64%)** | 100.0% |

---

## 3. Key Scientific Takeaways

1. **3-Zone Transactional Truncation Is Worth +47% to +54% on Forced Recovery:** Even though Flat CoT emitted `BACK` **`100.0%`** of the time in `pre_back` (resetting the kernel slots cleanly), leaving the dead failed attempt in context inflated peak prompt length by **+37%–43%** (`303 → 433` tokens), blew up `E_TERM` syntax errors from **`0.00% → 32%–43%`**, and collapsed greedy recovery from **`98.0% → 51.0%`** (`sft_v2`) / **`44.0%`** (`grpo_v3`), hitting `unary_bithack` (`-65%` to `-70%`), `cross_width` (`-48%` to `-64%`), and `multi_arg_dag` (`-36%` to `-40%`) hardest.
2. **Counterexample `WIT [...]` Is Worth +7% to +9% Overall and +70% to +80% on Child-`BACK` (`modular_cut`):** On `modular_cut` (where child `BAN @1` sits in-line inside Zone 3 right after a surviving `STEP @0`), stripping `WIT [...]` crashed greedy recovery from **`100.0% → 20.0%`** (`sft_v2`) / **`30.0%`** (`grpo_v3`) and increased `E_TERM` from `0.00%` to `1.31%–5.83%`.
3. **100% Autonomous `BACK` Triggering & 0.0% Banned-Attempt Repetition:** Both 10M models emitted `BACK` on **`100/100`** `pre_back` problems across all 51 `O_FUZZ` (`E_TEST`) and 49 `O_SMT` (`E_CONF`) failures, **never** re-proposed the exact banned candidate under 3-Zone (`repeat_wrong = 0.0%`), and recovered cleanly to **`98.0%` greedy `pass@1` (`0.00%` `E_TERM`)**.
4. **Stage-2 Sign-Aware GRPO (`grpo_v3`) Strengthened Recovery Over `sft_v2`:** `grpo_v3` reached **`98.5%` `pass@1` / `100.0%` `pass@4` (`100/100` forced recoveries)** on `post_back` 3-Zone + `WIT`, cut `dup_ban` by **71%** (`7 → 2`), and outperformed `sft_v2` on `three_zone_no_wit` (`90.0% → 91.0%` greedy, `93.0% → 96.0%` `pass@4`, cutting `E_TERM` by **52%–71%**).
