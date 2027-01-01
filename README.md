# TraceTT — Pure-Reasoning 1-Byte Symbolic Transformers with 3-Zone Verifier Search

**TraceTT** demonstrates that a **compact `9.71M–28.4M`-parameter pure-reasoning transformer** trained from scratch on a **frozen `252`-token 1-byte symbolic language** can perform deep formal search, autonomous backtracking (`BACK`/`BAN`), witness-driven evaluation (`EVAL`), mid-branch lemma invention (`LEARN`), and verified synthesis across **both Rust bitvector superoptimization (Track A, Z3)** and **pure Lean 4 dependent-type theorem proving (Track B, `MetaM` + zero Mathlib)**—all trained and evaluated on a **single 8 GB RTX 2070 SUPER**.

```text
  <Z1> Problem Spec (Static)        <Z2> Persistent Memory (Append-Only)       <Z3> Active Branch Stack (Transactional)
 ┌────────────────────────────┐    ┌──────────────────────────────────────┐   ┌──────────────────────────────────────────┐
 │ LEARN L0 : (-> BV32 BV32)  │───▶│ BAN @0 := ... FAIL E_TEST WIT [...]  │──▶│ STEP @0 := ... / IND $0 / EVAL / RW      │
 │ GOAL ?0 : ...              │    │ LEARN L1 : <Prop> := <0-axiom proof> │◀──│ BACK @0 / BACK ?h  (truncates dead path) │
 └────────────────────────────┘    └──────────────────────────────────────┘   └──────────────────────────────────────────┘
                                           WitPolicy::Latest(1) keeps context bounded across deep failure chains
```

> **Deep Dives:**
> - **Full Technical Report (Experiments 01–21c):** [`docs/REPORT.md`](docs/REPORT.md)
> - **Codebase Walkthrough & Compiler/ML Glossary:** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
> - **Frozen Language & Protocol Specification (v11):** [`docs/tracett_v11_spec.md`](docs/tracett_v11_spec.md)
> - **Individual Experiment Reports:** [`docs/experiments/`](docs/experiments/) | **Future Ideas:** [`docs/BACKLOG.md`](docs/BACKLOG.md)

---

## Flagship Results (Single RTX 2070 SUPER, `wit_policy="latest_1"`)

| Benchmark (`n`) | `9.71M` Plain `v2` GRPO (`B=256` Arm B) | `28.4M` Plain `v2` GRPO (`B=256` Arm B) | `10.87M` Looped `v2` GRPO (`B=256` Arm B) | **`10.87M` Looped `v3_self` GRPO (`B=256` Arm B, post-21b/c)** | Key Verification / Statistical Highlight |
|---|---:|---:|---:|---:|---|
| **Track-A Frozen ID (`500`, greedy)** | `97.6%` (`488`) | `98.6%` (`493`) | `97.0%` (`485`) | **`99.0%` (`495/500`)** ★ | All-time record (`+13/-3`, `p = 0.0213` vs. `v2` Looped; `0.00% E_TERM`) |
| **Track-A Disjoint Rung-1 (`140`, greedy)** | `80.0%` (`112`) | `79.3%` (`111`) | `75.0%` (`105`) | **`90.0%` (`126/140`)** ★ | `+22/-1` (`p = 5.72e-06`) vs. `v2` Looped; `+33/-0` vs. `v3` SFT |
| **Track-A Frozen OOD (`180`)** | `43.3%` (`50.6%`) | `38.3%` (`48.9%`) | `43.9%` (`47.2%`) | **`86.1%` greedy / `93.3%` Arm B (`168/180`)** ★ | `per_loop` (`0 dup_ban`, `0.61 GB`); crushes `28M v2` & Classical OE (`p < 1e-16`) |
| **LLVM / Souper BV (`52`)** | `19.2%` (`23.1%`) | `17.3%` (`23.1%`) | `21.2%` (`23.1%`) | **`40.4%` greedy / `57.7%` Arm B (`29–30/52`)** ★ | `souper_identity_algebra` `0/12 → 11/12`; `2.5×` over `v2`; `43/52` hybrid union |
| **Track-A Deep `k_fail = 4` (`200`, greedy)** | `97.5%` | **`99.0%` (`198`)** | — | **`97.0%` (`194/200`)** | `SFT→GRPO`: `172 → 194` (`+22/-0`, `p = 4.77e-07`, `0.0%` banned repeats) |
| **Track-B Frozen ID (`500`, greedy)** | `94.8%` | **`96.2%` (`481`)** | — | `94.0%` (`470/500`) | `5/5` (`100%`) on Lean 4 Spec Worked Examples |
| **Track-B Frozen OOD (`180`, greedy)** | `66.7%` | `66.7%` (`67.2%`) | **`73.9%` (`133`)** | `66.7%` (`120/180`) | `30/30` on `double_unfold_nat`, `len_concat_assoc`, `nested_add_zero`, `reach_3branch` |
| **Real Lean 4 Extended (`105`, `0` axioms)** | `46.7%` (`52.4%`) | `44.8%` (`53.3%`) | `47.6%` (`55.2%`) | **`70.5%` greedy (`74/105`) / `76.2%` Arm B (`80/105`)** ★ | **`0` external axioms across all 80 solves** (`64/89` pure + `16/16` Inv/miniF2F); **`+9` above Classical BFS (`71/105`)** |
| **Peak Eval VRAM (`Arm B`, `B=256`)** | `0.70–1.39 GB` | `1.59–2.97 GB` | `0.39–0.58 GB` | **`0.44 GB` (`shared_last` Lean) / `0.61 GB` (`per_loop` TA OOD)** ★ | Weight-tied `looped_1p_4r_1c_384d` (`3×–4×` leaner than `28M`) |
| **520 Souper/LLVM IR Peepholes ([Exp 21](docs/experiments/21_v1_systems_and_zero_axiom.md), [21c](docs/REPORT.md#46-post-exp-21-kernelmask-hardening--paired-kv-cache-audit-exp-21b--exp-21c-zero-retraining))** | — | — | — | **`41.9%` (`218/520`) / `45.8%` (`238/520` `per_loop`) Hybrid** ★ | `<100ms` OE → `v3_self` Arm B (`B=64`): `cost_ge3_bithacks_ite` `77/120` (`64.2%`, `p=5.8e-11`), **`218/218` Z3** + **`21/21` Lean `bv_decide` LRAT** |
| **Zero-Axiom Kernel & Live `.lean` CLI ([Exp 21](docs/experiments/21_v1_systems_and_zero_axiom.md))** | — | — | — | **`0` external axioms (Track A & B)** ★ | `105/105` Lean gold + `80/105` `v3_self` (`8/8` `StateSpace.Inv`, `8/8` `miniF2F`) + `14/16` live `.lean` files verified by `lean` CLI |

### Key Visual Findings

![3-Zone vs. Flat CoT Multi-Failure Depth Scaling](docs/figures/fig1_depth_scaling_3zone_vs_flat.svg)

![Compute-Matched Test-Time Search Scaling](docs/figures/fig5_test_time_search_scaling.svg)

![External Baselines: 10.87M Looped v3_self vs. Classical Solvers & LLMs](docs/figures/fig7_external_pareto_classical_vs_llm.svg)

![Looped KV-Cache Asymmetry & Pure From-Scratch Flywheel](docs/figures/fig8_kv_cache_asymmetry_and_flywheel.svg)

*(Additional figures in [`docs/figures/`](docs/figures/): [`fig2_wit_pareto_frontier.svg`](docs/figures/fig2_wit_pareto_frontier.svg), [`fig3_mudd_xsa_factorial.svg`](docs/figures/fig3_mudd_xsa_factorial.svg), [`fig4_joint_transfer_and_controls.svg`](docs/figures/fig4_joint_transfer_and_controls.svg), [`fig6_parameter_scaling_law.svg`](docs/figures/fig6_parameter_scaling_law.svg).)*

---

## Core Scientific Takeaways

1. **3-Zone transactional pruning beats matched Flat CoT at depth ([Exp 06](docs/experiments/06_matched_3zone_vs_flat_cot.md)):** `+12.0 pp` greedy recovery at `k_fail = 4` (`95%` vs. `83%`), `2.47×` fewer prompt tokens, `2.31×` less VRAM, and `2.9×` higher throughput.
2. **Recency-bounded `WIT` (`WitPolicy::Latest(1)`) is Pareto-optimal ([Exp 07](docs/experiments/07_grpo_no_wit_ablation.md), [Exp 09](docs/experiments/09_track_b_sft_and_wit_ablation.md)):** Preserves full witness-guided accuracy (`89%` on `reach_k4`, `p = 1.00` vs. `all`) while bounding prompt growth (`-13.1%` tokens).
3. **`Plain` RoPE + QK-Norm + SwiGLU beats `MUDD + XSA` ([Exp 08](docs/experiments/08_mudd_xsa_ablation.md)):** Higher Rung-1 OOD (`+6.5 pp`, `p = 0.023`), `1.62×` faster training, and `2.7×` lower training VRAM (`2.33 GB` vs. `6.28 GB`).
4. **Sign-Aware Rollback GRPO + Witness `EVAL` + Native `BAN` Escalation compound ([Exp 02](docs/experiments/02_milestone4_core_ablations.md), [Exp 14](docs/experiments/14_phase63_learn_eval_and_external_transfer.md), [Exp 14b](docs/experiments/14b_v2_search_and_k4.md)):** Prevents naive-RL `BACK` collapse, more than doubles Track-A OOD greedy accuracy (`17.8% → 43.3%`, `p = 3.54e-9`), and lets `BAN` Escalation statistically beat `Best-of-N` (`p = 0.0391`) and `BFS-Tree` (`p = 0.0215`) at matched `B = 256` compute.
5. **Verified symbolic mastery without mask dependency ([Exp 13b](docs/experiments/13b_reviewer_controls.md)):** Raw 256-way unmasked decoding yields **`0/1,149` discordant pairs** across Spec 9 + ID + Rung-1 (`10/52` identical on Souper), while step-matched `v2` Joint SFT beats a `3,920`-step Track-B specialist on Lean `105` (`52/105` vs. `42/105`, `p = 0.0213`, `0` pure axioms).
6. **Pure from-scratch verified flywheel + weight-tied recurrent depth (`looped_1p_4r_1c_384d`) delivers a step-change at `10.87M` ([Exp 18](docs/experiments/18_looped_depth_ablation.md), [Exp 20](docs/experiments/20_v3_flywheel_and_lemmas.md), [Exp 21b/21c](docs/REPORT.md#46-post-exp-21-kernelmask-hardening--paired-kv-cache-audit-exp-21b--exp-21c-zero-retraining)):** Scaling `data/joint_ab_v3_self/` to `60.53M` verified tokens (`0` external LLM distillation) + `180`-step Multi-`BAN` GRPO + post-audit sound `TRY` elaboration and Exact-`BAN` trie blocking lifts a single `10.87M` checkpoint (`0.44–0.61 GB` eval VRAM) to **99.0% Track-A ID (`495/500`)**, **93.3% Track-A OOD (`168/180` Arm B `per_loop`, `0 dup_ban`)**, **55.8%–57.7% LLVM/Souper (`29–30/52` Arm B)**, and **76.2% Lean `105` (`80/105`, `0` external axioms across all solves — `+9` above Classical Rule BFS `71/105` and beating `828×`-larger `Qwen3.5-9B` `25/105`)**.
7. **Zero trusted external axioms + real-world compiler/Lean bridges ([Exp 21](docs/experiments/21_v1_systems_and_zero_axiom.md), [Exp 21c](docs/REPORT.md#46-post-exp-21-kernelmask-hardening--paired-kv-cache-audit-exp-21b--exp-21c-zero-retraining)):** Upgrading Track-B `O_SMT` (`lean/TraceTT/OracleBridge.lean`) to Lean 4's native `omega`/`grind`/`bv_decide` certifies all `105/105` `Lean Extended` theorems (including `StateSpace.Inv` and `miniF2F.Algebra`) with **`0` external axioms**, while Track-A exports checkable Lean 4 `bv_decide` LRAT certificates (`21/21` verified). On `520` stratified Souper `.opt` / LLVM IR peepholes, a `<100ms` classical-first hybrid router (`OE 0.1s → v3_self Arm B`) reaches **`218/520` (`41.9%` `shared_last`, `p = 5.9e-6` vs. `0.5s` classical, `218/218` Z3 verified)** and **`238/520` (`45.8%` `per_loop`, `cost_ge3_bithacks_ite` `77/120`, `p = 5.8e-11`)**, and `14/16` (`87.5%`) live Mathlib-free `.lean` files round-trip cleanly through `lean` CLI with `0` untrusted axioms.

---

## Quickstart

```bash
# 1. Build the pure Lean 4 Track-B server (zero Mathlib) & Python Rust extension
(cd lean && lake build)
.venv/bin/maturin develop --offline --manifest-path crates/tracett-py/Cargo.toml

# 2. Run the full verification suites (37 Rust kernel/soundness/Lean tests + 169 CPU Python tests)
cargo test --offline -p tracett-core
CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -v

# 3. Run the Milestone 2 differential fuzzing gate (100K ground + 20K quantified, 0 discrepancies)
cargo run --release --offline -p tracett-core --bin diff_fuzz -- --ground 100000 --quant 20000

# 4. Launch the Interactive Local TraceTT Language Workbench (Rust Track-A + Lean 4 MetaM)
.venv/bin/python -m tracett_lm.workbench --host 127.0.0.1 --port 8765

# 5. Regenerate all 8 publication SVG figures from checkpoints/exp05..exp21c*.json
.venv/bin/python experiments/make_figures.py
```

### Training & Evaluation Entrypoints

```bash
# Stage-1 Joint Track A+B SFT (flagship: looped_1p_4r_1c_384d [10.87M]; Plain presets: 8l_160d [3M], 12l_256d [9.71M], 16l_384d [28.4M])
.venv/bin/python -m tracett_lm.train.sft --data-dir data/joint_ab_v3_self --out checkpoints/sft_joint_ab_v3_self_looped_10m.pt \
  --arch looped_1p_4r_1c_384d --no-mudd --no-xsa --grad-checkpoint --loop-choices 2,3,4 --loop-probs 0.2,0.2,0.6 \
  --epochs 4 --batch-size 8 --grad-accum 2 --block-size 2048 --warmup-steps 350 --compile --device cuda

# Stage-2 Joint Sign-Aware Rollback GRPO with Multi-BAN (1..4) Forced-Failure Seeding & dup_ban Penalty
.venv/bin/python -m tracett_lm.train.grpo --sft-checkpoint checkpoints/sft_joint_ab_v3_self_looped_10m.pt \
  --out checkpoints/grpo_joint_ab_v3_self_looped_10m.pt --rollback-mode sign_aware --curriculum joint_ab_ood \
  --backend joint_ab --wit-policy latest_1 --forced-fail-prob 0.20 --max-forced-bans 4 --dup-ban-penalty 0.12 --steps 180 --device cuda

# Compute-Matched Test-Time Search (Best-of-N vs. BAN Escalation vs. BFS-Tree) & Scaling Matrix
.venv/bin/python experiments/exp15_scaling_sweep.py eval_scaling --device cuda
.venv/bin/python experiments/exp15_scaling_sweep.py eval_search_28m --checkpoint checkpoints/grpo_joint_ab_v2_plain_16l_384d.pt --device cuda
```
