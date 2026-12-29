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
> - **Full Technical Report (Experiments 01–15, 13b, 14b):** [`docs/REPORT.md`](docs/REPORT.md)
> - **Codebase Walkthrough & Compiler/ML Glossary:** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
> - **Frozen Language & Protocol Specification (v11):** [`docs/tracett_v11_spec.md`](docs/tracett_v11_spec.md)
> - **Individual Experiment Reports:** [`docs/experiments/`](docs/experiments/) | **Future Ideas:** [`docs/BACKLOG.md`](docs/BACKLOG.md)

---

## Flagship Results (Single RTX 2070 SUPER, `wit_policy="latest_1"`)

| Benchmark (`n`) | `3M` SFT (`8l_160d`) | `9.71M` Joint `v2` SFT | **`9.71M` Joint `v2` GRPO** (`B=256` Arm B) | **`28.4M` Joint `v2` GRPO** (`B=256` Arm B) | Key Verification / Statistical Highlight |
|---|---:|---:|---:|---:|---|
| **All 9 Spec Worked Examples (`6.1`–`6.9`)** | `9/9` | `9/9` | **`9/9` (`0.00% E_TERM`)** | **`9/9` (`0.00% E_TERM`)** | Single model solves 4 Rust Track-A + 5 Lean 4 Track-B specs |
| **Track-A Frozen ID (`500`, greedy)** | `97.0%` | `97.4%` | `97.6%` (`0.00% E_TERM`) | **`98.6%` (`493/500`, `0.00%`)** | All-time project record; `0/500` unmasked discordant pairs |
| **Track-A Disjoint Rung-1 (`140`, greedy)** | `55.7%` | `67.1%` | **`80.0%` (`112/140`)** | `79.3%` (`111/140`) | Monotonic SFT scaling `55.7% → 67.1% → 76.4%` (`p = 0.0023`) |
| **Track-A Frozen OOD (`180`)** | `31.1%` | `26.7%` | `43.3%` (**`50.6%` Arm B**) | `38.3%` (`48.9%` Arm B) | Arm B beats Best-of-N (`p = 0.0391`) & BFS-Tree (`p = 0.0215`); union **`57.2%`** |
| **Track-A Deep `k_fail = 4` (`200`, greedy)** | — | — | `97.0%–98.0%` | **`99.0%` (`198/200`)** | **`0/400` repeated banned attempts** across both seeds (`0.00% E_TERM`) |
| **Track-B Frozen ID (`500`, greedy)** | `94.2%` | `95.0%` | `94.8%` | **`96.2%` (`481/500`)** | All-time project record (`0.50% E_TERM`) |
| **Track-B Frozen OOD (`180`)** | `64.4%` | **`72.2%`** | `66.7%` | `66.7%` (**`67.2%` Arm B**) | `30/30` on `ood_double_unfold_nat` & `ood_list_len_concat_assoc` |
| **Real Lean 4 Extended (`105`, `0` pure ax)** | `40.0%` | `49.5%` | `45.7%` (`54.3%` Arm B) | `32.4%` (**`55.2%` Arm B**) | **`58/105`** Arm B record (`0` pure axioms, `12` `LEARN` + `2/8` `miniF2F`); union **`61.0%`** |
| **LLVM / Souper BV (`52`)** | `19.2%` | `17.3%` | `19.2%` (**`23.1%` Arm B**) | `17.3%` (**`23.1%` Arm B**) | `10/52` bit-for-bit identical unmasked (`p = 1.00`); union **`30.8%`** |
| **Peak Eval VRAM / Rollout Latency** | `0.26 GB` / `1.55 ms/tok` | `0.42 GB` / `2.29 ms/tok` | `0.42 GB` (`1.01 GB` Arm B) | `0.78 GB` (`1.81 GB` Arm B) | Arm B runs `1.7×–2.7×` leaner than Best-of-N at `B = 256` |

### Key Visual Findings

![3-Zone vs. Flat CoT Multi-Failure Depth Scaling](docs/figures/fig1_depth_scaling_3zone_vs_flat.svg)

![Compute-Matched Test-Time Search Scaling](docs/figures/fig5_test_time_search_scaling.svg)

![Matched Plain Parameter Scaling Law](docs/figures/fig6_parameter_scaling_law.svg)

*(Additional figures in [`docs/figures/`](docs/figures/): [`fig2_wit_pareto_frontier.svg`](docs/figures/fig2_wit_pareto_frontier.svg), [`fig3_mudd_xsa_factorial.svg`](docs/figures/fig3_mudd_xsa_factorial.svg), [`fig4_joint_transfer_and_controls.svg`](docs/figures/fig4_joint_transfer_and_controls.svg).)*

---

## Core Scientific Takeaways

1. **3-Zone transactional pruning beats matched Flat CoT at depth ([Exp 06](docs/experiments/06_matched_3zone_vs_flat_cot.md)):** `+12.0 pp` greedy recovery at `k_fail = 4` (`95%` vs. `83%`), `2.47×` fewer prompt tokens, `2.31×` less VRAM, and `2.9×` higher throughput.
2. **Recency-bounded `WIT` (`WitPolicy::Latest(1)`) is Pareto-optimal ([Exp 07](docs/experiments/07_grpo_no_wit_ablation.md), [Exp 09](docs/experiments/09_track_b_sft_and_wit_ablation.md)):** Preserves full witness-guided accuracy (`89%` on `reach_k4`, `p = 1.00` vs. `all`) while bounding prompt growth (`-13.1%` tokens).
3. **`Plain` RoPE + QK-Norm + SwiGLU beats `MUDD + XSA` ([Exp 08](docs/experiments/08_mudd_xsa_ablation.md)):** Higher Rung-1 OOD (`+6.5 pp`, `p = 0.023`), `1.62×` faster training, and `2.7×` lower training VRAM (`2.33 GB` vs. `6.28 GB`).
4. **Sign-Aware Rollback GRPO + Witness `EVAL` + Native `BAN` Escalation compound ([Exp 02](docs/experiments/02_milestone4_core_ablations.md), [Exp 14](docs/experiments/14_phase63_learn_eval_and_external_transfer.md), [Exp 14b](docs/experiments/14b_v2_search_and_k4.md)):** Prevents naive-RL `BACK` collapse, more than doubles Track-A OOD greedy accuracy (`17.8% → 43.3%`, `p = 3.54e-9`), and lets `BAN` Escalation statistically beat `Best-of-N` (`p = 0.0391`) and `BFS-Tree` (`p = 0.0215`) at matched `B = 256` compute.
5. **Verified symbolic mastery without mask dependency ([Exp 13b](docs/experiments/13b_reviewer_controls.md)):** Raw 256-way unmasked decoding yields **`0/1,149` discordant pairs** across Spec 9 + ID + Rung-1 (`10/52` identical on Souper), while step-matched `v2` Joint SFT beats a `3,920`-step Track-B specialist on Lean `105` (`52/105` vs. `42/105`, `p = 0.0213`, `0` pure axioms).

---

## Quickstart

```bash
# 1. Build the pure Lean 4 Track-B server (zero Mathlib) & Python Rust extension
(cd lean && lake build)
.venv/bin/maturin develop --offline --manifest-path crates/tracett-py/Cargo.toml

# 2. Run the full verification suites (30 Rust kernel/soundness/Lean tests + 112 CPU Python tests)
cargo test --offline -p tracett-core
CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -v

# 3. Run the Milestone 2 differential fuzzing gate (100K ground + 20K quantified, 0 discrepancies)
cargo run --release --offline -p tracett-core --bin diff_fuzz -- --ground 100000 --quant 20000

# 4. Launch the Interactive Local TraceTT Language Workbench (Rust Track-A + Lean 4 MetaM)
.venv/bin/python -m tracett_lm.workbench --host 127.0.0.1 --port 8765

# 5. Regenerate all 6 publication SVG figures from checkpoints/exp05..exp15*.json
.venv/bin/python experiments/make_figures.py
```

### Training & Evaluation Entrypoints

```bash
# Stage-1 Joint Track A+B SFT (presets: 8l_160d [3M], 12l_256d [9.71M], 16l_384d [28.4M])
.venv/bin/python -m tracett_lm.train.sft --data-dir data/joint_ab_v2 --out checkpoints/sft_joint_ab_v2_plain_12l_256d.pt \
  --arch 12l_256d --no-mudd --no-xsa --epochs 8 --batch-size 8 --grad-accum 2 --block-size 2048 --warmup-steps 350 --compile --device cuda

# Stage-2 Joint Sign-Aware Rollback GRPO with Multi-BAN (1..4) Forced-Failure Seeding
.venv/bin/python -m tracett_lm.train.grpo --sft-checkpoint checkpoints/sft_joint_ab_v2_plain_16l_384d.pt \
  --out checkpoints/grpo_joint_ab_v2_plain_16l_384d.pt --rollback-mode sign_aware --curriculum joint_ab_ood \
  --backend joint_ab --wit-policy latest_1 --forced-fail-prob 0.20 --max-forced-bans 4 --steps 60 --device cuda

# Compute-Matched Test-Time Search (Best-of-N vs. BAN Escalation vs. BFS-Tree) & Scaling Matrix
.venv/bin/python experiments/exp15_scaling_sweep.py eval_scaling --device cuda
.venv/bin/python experiments/exp15_scaling_sweep.py eval_search_28m --checkpoint checkpoints/grpo_joint_ab_v2_plain_16l_384d.pt --device cuda
```
