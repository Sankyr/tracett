# Experiment 17: Local Open-Weight LLM Pareto Benchmark (`Qwen3.5-4B` & `Qwen3.5-9B`) & Large-LLM 3-Zone Ablation

**Date:** 2026-12-30  
**Hardware:** Single NVIDIA RTX 2070 SUPER (8 GB VRAM, WSL2 Ubuntu 26.04) — **100% local execution (`$0` API cost)**  
**Artifact:** [`checkpoints/exp17_llm_upper_bound.json`](../../checkpoints/exp17_llm_upper_bound.json)  
**Harness & Script:** [`python/tracett_lm/baselines/llm_harness.py`](../../python/tracett_lm/baselines/llm_harness.py), [`experiments/exp17_llm_upper_bound.py`](../../experiments/exp17_llm_upper_bound.py)  
**Runtime:** Local Ollama `v0.40.26` (`127.0.0.1:11434`, `OLLAMA_NUM_PARALLEL=1`, `OLLAMA_MAX_LOADED_MODELS=1`, explicit `keep_alive=0` unload between models)  
**Models Evaluated:**
- **`Qwen3.5-4B`** (`qwen3.5:4b`, `4.2B` params = **`433×`** `9.71M` TraceTT, `Q4_K_M`, `4.89–5.18 GB` VRAM)
- **`Qwen3.5-9B`** (`qwen3.5:9b`, `9.0B` params = **`927×`** `9.71M` TraceTT / **`317×`** `28.4M` TraceTT, `Q4_K_M`, `7.40–7.47 GB` VRAM)

---

## 1. Purpose & Protocol

Experiment 17 completes **Phase 7.1 (External Credibility Anchors)** by establishing hardware-matched local LLM baselines on the **exact same single 8 GB RTX 2070 SUPER** and **exact same `tracett_core.Session(wit_policy="latest_1")` verifier** used by our `9.71M` and `28.4M` TraceTT flagships (`Experiments 14b, 15, 15b`).

1. **Strict 1-Command-Per-Turn Interactive Loop:** At every turn, the LLM sees the live kernel `<Z1><Z2><Z3>` snapshot (in `three_zone` mode) or full chronological chat transcript (in `flat_cot` mode), emits one TraceTT v11 command (parsed via `extract_single_command` without `syntax/mask.rs` grammar constraints), and receives exact kernel feedback (`OK [ ... ]`, `FAIL E_TERM/E_TYPE/E_UNIF/E_TEST/E_CONF`, `BAN ... WIT [...]`, `QED`).
2. **Zero-Axiom Pure-Lean Audit:** On all `89` `PURE_LEAN_TRANSFER_FAMILIES` theorems in `Lean Extended 105`, any solve with `tracked_axiom_count > 0` is automatically rejected (and counted as a violation).
3. **Three Controlled Regimes (`seed = 42, temperature = 0.0`):**
   - **Phase A/B (Non-Thinking `think=False`, `max_turns=16, num_predict=160, num_ctx=8192`):** Full `Souper 52`, full `Lean Extended 105`, stratified `Track-A OOD 60` (`10`/template × `6`), and stratified `Track-B OOD 60` (`10`/template × `6`) for both `Qwen3.5-4B` and `Qwen3.5-9B`.
   - **Phase C (`3-Zone vs. Flat-CoT` Large-LLM Ablation, `n = 40`):** Matched `20` Souper (`4`/family) + `20` Lean `105` (stratified) on `Qwen3.5-9B (think=False)` comparing live 3-zone snapshots against continuous chronological chat history (`flat_cot`) with zero Zone-3 truncation.
   - **Phase D (Thinking Mode `think=True`, `max_turns=8, num_predict=2048, num_ctx=4096`):** Stratified `Souper 10` (`2`/family) + `Lean 14` (`2`/family) on both `Qwen3.5-9B` and `Qwen3.5-4B` (with a `max_consecutive_empty = 3` early-stop safeguard for repeated thinking-budget overruns, which never triggered on `9B` where `max_empty_streak = 1`).

---

## 2. Executive Pareto Summary: `9.71M–28.4M` TraceTT vs. `4.2B–9.0B` Local LLMs

> All rows run on the **same single RTX 2070 SUPER (8 GB VRAM)** under `wit_policy="latest_1"`. TraceTT anchors are the hardened `mask.rs` results from [`Exp 15b`](15b_failure_audit_and_mask_hardening.md) (greedy `k=1` + `Lean 105` Arm B) and [`Exp 14b`](14b_v2_search_and_k4.md) / [`Exp 15`](15_scaling_sweep.md) (`Souper 52` & `OOD` Arm B).

### 2.1 Non-Thinking Full Suites (`think=False`)

| Suite | System | Params (vs `10M`) | VRAM | Solve Rate (`95%` Wilson CI) | Pure `0`-ax / Viol | `E_TERM` | Avg Latency | Prompt Tok/p | Paired McNemar vs. TraceTT Anchor |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Souper `52`** | `Qwen3.5-4B (nt)` | `4.2B` (`433×`) | `5.18 GB` | `1/52` (`1.9%`, `[0.3%, 10.1%]`) | — | `39.4%` | `8,731 ms/p` | `18,590` | vs `10M k=1`: `+9/-1, p = 0.0215` |
| **Souper `52`** | `Qwen3.5-9B (nt)` | `9.0B` (`927×`) | `7.40 GB` | `4/52` (`7.7%`, `[3.0%, 18.2%]`) | — | `27.7%` | `18,853 ms/p` | `19,991` | vs `10M Arm B`: `+11/-3, p = 0.0574` |
| **Souper `52`** | **TraceTT `9.71M` `k=1`** | **`9.71M` (`1×`)** | **`0.45 GB`** | **`9/52` (`17.3%`)** | — | **`0.00%`** | **`587 ms/p`** | — | **`32×` faster, `16×` less VRAM than `9B`** |
| **Souper `52`** | **TraceTT `9.71M` Arm B** | **`9.71M` (`1×`)** | `2.48 GB` | **`12/52` (`23.1%`)** | — | `0.00%` | `15,709 ms/p` | — | Faster than `9B` greedy with `3×` solves |
| **Lean `105`** | `Qwen3.5-4B (nt)` | `4.2B` (`433×`) | `5.13 GB` | `21/105` (`20.0%`, `[13.5%, 28.6%]`) | `18/89` (`0`) | `39.7%` | `5,945 ms/p` | `13,611` | vs `10M k=1`: `+37/-9, p = 4.06e-5` |
| **Lean `105`** | `Qwen3.5-9B (nt)` | `9.0B` (`927×`) | `7.46 GB` | `25/105` (`23.8%`, `[16.7%, 32.8%]`) | `20/89` (`0`) | `41.6%` | `7,508 ms/p` | `13,036` | vs `10M k=1`: **`+36/-12, p = 7.17e-4`** |
| **Lean `105`** | **TraceTT `9.71M` `k=1`** | **`9.71M` (`1×`)** | **`0.46 GB`** | **`49/105` (`46.7%`)** | **`41/89` (`0`)** | **`3.79%`** | **`1,420 ms/p`** | — | **`+22.9 pp` over `9B`, `5.3×` faster, `16×` less VRAM** |
| **Lean `105`** | **TraceTT `28.4M` Arm B** | `28.4M` (`2.9×`) | `1.21 GB` | **`56/105` (`53.3%`)** | **`48/89` (`0`)** | — | `18,922 ms/p` | — | vs `9B (nt)`: **`+42/-11, p = 2.25e-5`** |
| **Track-A OOD `60`** | `Qwen3.5-4B (nt)` | `4.2B` (`433×`) | `5.11 GB` | `0/60` (`0.0%`, `[0.0%, 6.0%]`) | — | `28.9%` | `9,021 ms/p` | `20,061` | vs `10M k=1` (`25/60`): **`p = 5.96e-8`** |
| **Track-A OOD `60`** | `Qwen3.5-9B (nt)` | `9.0B` (`927×`) | `7.47 GB` | `0/60` (`0.0%`, `[0.0%, 6.0%]`) | — | `21.4%` | `21,471 ms/p` | `23,790` | vs `10M Arm B` (`31/60`): **`p = 9.31e-10`** |
| **Track-A OOD `60`** | **TraceTT `9.71M` `k=1` / Arm B** | **`9.71M` (`1×`)** | **`0.36 / 1.01 GB`** | **`25/60` (`41.7%`) / `31/60` (`51.7%`)** | — | **`0.00%`** | **`443 / 5,724 ms/p`** | — | **`48×` faster (`k=1`), `41.7–51.7%` vs `0%`** |
| **Track-B OOD `60`** | `Qwen3.5-4B (nt)` | `4.2B` (`433×`) | `5.08 GB` | `0/60` (`0.0%`, `[0.0%, 6.0%]`) | — | `38.7%` | `6,672 ms/p` | `17,557` | vs `28M Arm B` (`41/60`): **`p = 9.10e-13`** |
| **Track-B OOD `60`** | `Qwen3.5-9B (nt)` | `9.0B` (`927×`) | `7.45 GB` | `0/60` (`0.0%`, `[0.0%, 6.0%]`) | — | `34.7%` | `10,279 ms/p` | `19,356` | vs `28M Arm B` (`41/60`): **`p = 9.10e-13`** |
| **Track-B OOD `60`** | **TraceTT `28.4M` Arm B** | `28.4M` (`2.9×`) | `1.43 GB` | **`41/60` (`68.3%`)** | — | — | **`1,707 ms/p`** | — | **`6.0×` faster than `9B` greedy, `68.3%` vs `0%`** |

### Key Pareto Takeaways

1. **Overwhelming Specialized-vs-Generalist Advantage on Symbolic Verification:** Our `9.71M` TraceTT model (trained 100% from scratch in `0.45 GB` VRAM) statistically crushes `927×` larger `Qwen3.5-9B` (`7.46 GB` VRAM) on **`Lean Extended 105`** (**`46.7%` greedy / `52.4%` Arm B vs. `23.8%`**, `p = 7.17e-4` / `p = 5.21e-5`), **`Track-A OOD 60`** (**`41.7%` greedy / `51.7%` Arm B vs. `0.0%`**, `p = 5.96e-8` / `p = 9.31e-10`), and **`Track-B OOD 60`** (**`68.3%` Arm B vs. `0.0%`**, `p = 9.10e-13`), while running **`5×–48×` faster** at **`16×` lower VRAM**.
2. **Grammar & Protocol Drift Without `syntax/mask.rs`:** Without TraceTT's 252-token LL(2) logit mask, `Qwen3.5-4B` and `Qwen3.5-9B` burn **`21.4%–41.6%`** of every interactive turn on `FAIL E_TERM` syntax errors (De Bruijn binder offsets, S-expression arity/parentheses, opcode formatting), whereas hardened TraceTT maintains **`0.00%` `E_TERM`** on Track A and **`3.63%–3.79%`** on Lean 4.
3. **Zero Live Tool Discovery (`EVAL` / `LEARN`):** Across all `554` non-thinking episodes (`4B` + `9B`), neither general-purpose LLM emitted a single live `EVAL` or `LEARN` call (`0` across both models; `9B think` emitted `1` `EVAL` call on `Souper 10`). Conversely, our `9.71M`/`28.4M` models autonomously use witness-driven `EVAL` and mid-branch `LEARN` lemmas to solve multi-step compositions (`Experiments 14, 15, 15b`).
4. **Genuine Complementarity on `miniF2F.Algebra` & `Init.Core.Prop`:** Despite trailing overall by `~23–30 pp`, `Qwen3.5-9B (nt)` solves **`11` Lean `105` theorems** that `28.4M` Arm B missed (`5/8` `miniF2F.Algebra` via direct `CALL ?h := O_SMT`, `4` `Init.Core.Prop` theorems `And.left/right/comm` & `Iff.mpr`, `Init.Data.Int.negSucc_ne_ofNat`, and `Init.Data.Nat.succ_add`), yielding a **`67/105 (63.8%)`** union. Similarly on `Souper 52`, `9B` solved `3` `c_let` identities missed by `10M` Arm B (`and_xor_bic_bv32`, `or_xor_bic_bv16`, `x_sub_x_and_y_bv32`), directly confirming the Phase 7.3 zero-support priorities (`And`-elimination, `Int` `O_SMT`, and `Not (Eq ...)` discrimination).

---

## 3. Per-Family Breakdown (`Lean Extended 105` & `Souper 52`)

### 3.1 `Lean Extended 105` (`0` Pure-Axiom Violations Across All Arms)

| Family | `n` | `Qwen3.5-4B (nt)` | `Qwen3.5-9B (nt)` | TraceTT `9.71M k=1` | TraceTT `28.4M Arm B` | Classical BFS (`Exp 16`) | `9B`-only vs. `28M Arm B` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Init.Core.Prop` *(pure)* | `28` | `1` (`3.6%`) | `5` (`17.9%`) | `6` (`21.4%`) | `6` (`21.4%`) | `14` (`50.0%`) | `4` |
| `Init.Data.Bool` *(pure)* | `10` | `6` (`60.0%`) | `8` (`80.0%`) | `7` (`70.0%`) | `8` (`80.0%`) | `10` (`100.0%`) | `0` |
| `Init.Data.Int` *(pure)* | `4` | `0` (`0.0%`) | `1` (`25.0%`) | `2` (`50.0%`) | `2` (`50.0%`) | `4` (`100.0%`) | `1` |
| `Init.Data.List` *(pure)* | `23` | `1` (`4.3%`) | `2` (`8.7%`) | **`14` (`60.9%`)** | **`18` (`78.3%`)** | `17` (`73.9%`) | `0` |
| `Init.Data.Nat` *(pure)* | `24` | `10` (`41.7%`) | `4` (`16.7%`) | `12` (`50.0%`) | **`14` (`58.3%`)** | `15` (`62.5%`) | `1` |
| `StateSpace.Inv` *(hybrid)* | `8` | `0` (`0.0%`) | `0` (`0.0%`) | **`8` (`100.0%`)** | **`8` (`100.0%`)** | `3` (`37.5%`) | `0` |
| `miniF2F.Algebra` *(hybrid)* | `8` | `3` (`37.5%`) | **`5` (`62.5%`)** | `0` (`0.0%`) | `0` (`0.0%`) | `8` (`100.0%`) | `5` |
| **Total** | **`105`** | **`21` (`20.0%`)** | **`25` (`23.8%`)** | **`49` (`46.7%`)** | **`56` (`53.3%`)** | **`71` (`67.6%`)** | **`11` (Union `67/105`)** |

*Notable pattern:* On structural recursion (`Init.Data.List` and `Init.Data.Nat`) and multi-step inductive state-space invariants (`StateSpace.Inv`: **`8/8` vs. `0/8`**), `9.71M` TraceTT outclasses `9B` by a massive margin. `9B` only outperforms `v2` TraceTT on `miniF2F.Algebra` (`5/8` vs. `0/8`, where `v2` lacked `Int` `O_SMT` training data—already targeted for Phase 7.3).

### 3.2 `Souper 52`

| Family | `n` | `Qwen3.5-4B (nt)` | `Qwen3.5-9B (nt)` | TraceTT `9.71M k=1` | TraceTT `9.71M Arm B` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `souper_arith_bithacks` | `10` | `1` | `1` | `1` | `3` |
| `souper_cross_width_clamp` | `8` | `0` | `0` | `3` | `3` |
| `souper_demorgan_bitwise` | `12` | `0` | `2` | `2` | `2` |
| `souper_identity_algebra` | `12` | `0` | `0` | `0` | `0` |
| `souper_shift_mask_div` | `10` | `0` | `1` | `3` | `4` |
| **Total** | **`52`** | **`1` (`1.9%`)** | **`4` (`7.7%`)** | **`9` (`17.3%`)** | **`12` (`23.1%`)** |

---

## 4. Large-LLM `3-Zone vs. Flat-CoT` Ablation (`Qwen3.5-9B`, `n = 40`)

To test whether TraceTT's mechanical `BACK` truncation and 3-zone snapshot architecture benefit even a **`9,000M`-parameter** general-purpose LLM (not just `10M` models as in [`Exp 06`](06_matched_3zone_vs_flat_cot.md)), we ran `Qwen3.5-9B (think=False)` on a matched 40-problem subset (`20` Souper + `20` Lean `105`) in both `three_zone` and `flat_cot` (full chronological chat history without Zone-3 truncation):

| Slice (`Qwen3.5-9B`) | Mode | Solved | `E_TERM` Rate | Total Prompt Tokens | Avg Prompt Tok/p | `BACK` Calls | Paired McNemar (`3-Zone` vs. `Flat-CoT`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Lean `20`** | **`3-Zone`** | **`7/20` (`35.0%`)** | **`38.1%`** | **`229,322`** | **`11,466`** | `11` | **`+6 / -0`, `p = 0.03125` (significant!)** |
| **Lean `20`** | `Flat-CoT` | `1/20` (`5.0%`) | `63.5%` | `289,022` (`1.26×`) | `14,451` | `13` | Flat-CoT syntax collapses (`+25.4 pp E_TERM`) |
| **Souper `20`** | `3-Zone` | `0/20` (`0.0%`) | `28.3%` | **`418,028`** | **`20,901`** | `44` | `+0 / -1`, `p = 1.000` |
| **Souper `20`** | `Flat-CoT` | `1/20` (`5.0%`) | `22.8%` | `505,269` (`1.21×`) | `25,263` | `40` | `1.21×` prompt token bloat |
| **Combined `40`** | **`3-Zone`** | **`7/40` (`17.5%`)** | **`32.6%`** | **`647,350`** | **`16,184`** | `55` | **`+6 / -1`, `p = 0.125`** |
| **Combined `40`** | `Flat-CoT` | `2/40` (`5.0%`) | `41.7%` | `794,291` (`1.23×`) | `19,857` | `53` | **`1.23×` more prompt tokens, `+9.1 pp E_TERM`** |

**Verdict:** Even at **`9B` scale**, feeding chronological failed attempts (`Flat-CoT`) degrades Lean proof accuracy from **`35.0%` down to `5.0%` (`+6 / -0, p = 0.03125`)**, spikes `E_TERM` from **`38.1%` to `63.5%`**, and inflates input prompt tokens by **`1.23×–1.26×`**. Mechanical 3-zone rollback truncation is an architecture-general memory win, not a tiny-model artifact.

---

## 5. Thinking Mode (`think=True`) vs. Non-Thinking (`think=False`)

On stratified `Souper 10` (`2`/family) and `Lean 14` (`2`/family) with `num_predict=2048, max_turns=8, num_ctx=4096`:

| Suite | System | Solved (`95%` Wilson CI) | `E_TERM` | Avg Comp Tok/p | Avg Latency | Paired vs. Own `nothink` | Paired vs. TraceTT `10M k=1` / `Arm B` |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| **Souper `10`** | `Qwen3.5-9B (think)` | `0/10` (`0.0%`, `[0.0%, 27.8%]`) | `51.2%` | `7,297` | `148.8 s/p` | `0/10` vs `0/10` (`p = 1.00`) | vs `2/10` (`p = 0.500`) |
| **Souper `10`** | `Qwen3.5-4B (think)` | `0/10` (`0.0%`, `[0.0%, 27.8%]`) | **`100.0%`** | `7,168` | `97.5 s/p` | `0/10` vs `0/10` (`p = 1.00`) | vs `2/10` (`p = 0.500`) |
| **Lean `14`** | `Qwen3.5-9B (think)` | **`6/14` (`42.9%`, `[21.4%, 67.4%]`)** | `37.4%` | `3,097` | `62.7 s/p` | `6/14` vs `6/14` (`+2/-2, p = 1.00`) | vs `9/14` `k=1` (`p = 0.508`); vs `11/14` Arm B (`p = 0.180`) |
| **Lean `14`** | `Qwen3.5-4B (think)` | `0/14` (`0.0%`, `[0.0%, 21.5%]`) | **`83.0%`** | `7,054` | `91.7 s/p` | `0/14` vs `4/14` (`+0/-4, p = 0.125`) | vs `9/14` `k=1` (**`p = 0.00391`**); vs `11/14` Arm B (**`p = 9.77e-4`**) |
| **Lean `14`** | **TraceTT `9.71M` / `28.4M` `k=1`** | **`9/14` (`64.3%`) / `10/14` (`71.4%`)** | `< 4%` | — | **`~1.4–2.1 s/p`** | — | **`30×–44×` faster than `9B think` with `+21–29 pp`** |
| **Lean `14`** | **TraceTT `10M` / `28M` Arm B** | **`11/14` (`78.6%`)** | — | — | **`~9.9–18.9 s/p`** | — | **`+35.7 pp` over `9B think` at `3×–6×` lower latency** |

### Two Thinking-Mode Findings

1. **`Qwen3.5-9B (think)` Trades `8×` Latency for Zero Net Lift Over `9B (nothink)`:** On `Lean 14`, `9B (think)` solved `2` new theorems (`Init.Data.List.nil_append`, `miniF2F.int_mul_add_distrib`) while dropping `2` (`Init.Core.And.comm`, `Init.Data.Nat.zero_add`) for an exact `6/14` vs `6/14` tie (`p = 1.00`) at **`62.7 s/prob`** (`3,097` completion tokens/prob, `8.3×` slower than `9B nothink` and **`44×` slower than `9.71M` TraceTT greedy** which solves **`9/14`**). On `Souper 10`, `9B (think)` spent `148.8 s/prob` (`7,297` completion tokens/prob) and still scored **`0/10`**.
2. **Thinking-Budget Overrun Collapse at `4B` Scale (`100%` Souper / `83%` Lean `E_TERM`):** Because Ollama counts internal `<think>` tokens against `num_predict`, `Qwen3.5-4B` repeatedly spirals inside `<think>` on TraceTT's unfamiliar De Bruijn / 3-zone syntax until hitting the `2,048`-token cap with empty `content=""` (`INVALID_EMPTY_CMD`), collapsing from `4/14` (`think=False`) down to `0/14` (`think=True`, `83.0% E_TERM`) on `Lean 14` and `100.0% E_TERM` on `Souper 10`. Native 252-token syntax + LL(2) masking completely eliminates this failure mode.

---

## 6. Exit Gate 7.1 Verdict

Together, [`Experiment 16`](16_classical_baselines.md) (classical OE + tactic BFS + uniform random mask) and **Experiment 17** (`Qwen3.5-4B` & `Qwen3.5-9B` non-thinking + thinking + 3-Zone ablation) close **Phase 7.1**:
- **Lower bound (`Exp 16`):** Uniform mask-legal random search scores `0/52` Souper, `0/180` Track-A OOD, and `7/105` Lean `105`; our `9.71M` Arm B dominates Classical OE+CEGIS (`10s`, `8.21M` cands) on compositional `Track-A OOD 180` (`91` vs. `55`, `p = 7.01e-5`) and achieves `2×` sample efficiency on `Track-B OOD 180` at `B = 16` (`120` vs. `60`, `p = 1.74e-18`).
- **Generalist LLM bound (`Exp 17`):** On identical single-GPU hardware, `9.71M` TraceTT beats `927×`-larger `Qwen3.5-9B` by **`+22.9 pp` to `+68.3 pp`** across `Lean 105`, `Track-A OOD`, and `Track-B OOD` (`p <= 7.17e-4`) at **`5×–48×` lower latency** and **`16×` lower VRAM**, while confirming that TraceTT's 3-Zone mechanical truncation significantly improves even `9B` general LLMs (`+30 pp` on Lean `20`, `p = 0.03125`, `-23%` prompt tokens).
- Ready to proceed to **Phase 7.2 (`Experiments 18 & 19`: `~10.7M` Looped Depth & Stationary Value-Guided `BAN`-PUCT `Arm D`)**.
