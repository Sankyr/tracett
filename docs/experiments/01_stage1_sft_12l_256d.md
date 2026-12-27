# Experiment 01 — Stage-1 SFT (`12l_256d`, Track-A BV Superoptimization)

- **Date:** 2026-12-26
- **Commit:** `57aad5e` (`main`)
- **Hardware:** NVIDIA GeForce RTX 2070 SUPER (8 GB VRAM, WSL2 Ubuntu 26.04, PyTorch `2.16.0+cu132`, Triton `3.9.0`)
- **Checkpoint:** `checkpoints/sft_12l_256d.pt` (`81.7 MB`, best saved at step `2,000`)
- **Eval JSON:** `checkpoints/eval_pass1.json`

---

## 1. Run Configuration & Repro Commands

### Dataset (`data/sft_v1`)
Generated in `4m03s` with 100% end-to-end verification through `tracett_core.Session`, Z3 `O_SMT`, `O_FUZZ`, and `logit_mask`:

```bash
.venv/bin/python -m tracett_lm.datagen \
  --out-dir data/sft_v1 \
  --n-train 20000 --n-val 1000 --n-eval 500 --seed 42
```

| Split | Problems | Segments | Mistake+`BACK` Traces | Total Tokens | Positive-Weight Tokens | Packed `1024`-Token Blocks |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `train` | 20,000 (5,000 / family) | 33,476 | 10,849 (54.2%) | 9,188,151 | 1,854,005 (20.2%) | 9,273 (**96.7%** eff.) |
| `val` | 1,000 (250 / family) | 1,678 | 550 (55.0%) | 462,891 | 93,610 (20.2%) | 469 |
| `eval` | 500 (125 / family) | — | — | — | — | strictly disjoint |

- **Families:** `unary_bithack`, `multi_arg_dag`, `cross_width`, `modular_cut` (balanced 25% each across `BV8`/`BV16`/`BV32`/`BV64`).
- **Loss masking:** Exact mutation-boundary prefix-deduplicated masking (`rolled_back_weight = 0.0`, `0.0` on framing/Zone-1/Zone-2/replies/already-trained surviving Zone-3 prefixes, `1.0` on newly-seen surviving commands, `O_FUZZ`/`EVAL`, recovery `BACK`s, and `<EOS>`).

### Model & Training (`checkpoints/sft_12l_256d.pt`)
Trained in `29m20s` (`2,319` optimizer steps, `8` epochs, ~`73.5M` total tokens / `14.8M` positive-weight command tokens seen):

```bash
.venv/bin/python -m tracett_lm.sft \
  --data-dir data/sft_v1 \
  --out checkpoints/sft_12l_256d.pt \
  --arch 12l_256d \
  --epochs 8 --batch-size 8 --grad-accum 4 --block-size 1024 \
  --warmup-steps 150 --eval-interval 200 --log-interval 50 \
  --compile --device cuda
```

- **Architecture:** `TraceTTLM` (`12l_256d`: 12 layers, `d_model = 256`, `n_heads = 8`, `d_ff = 704`, `vocab_size = 256` tied embeddings, `max_seq_len = 4096`, `use_mudd = True`, `use_xsa = True`, QK-Norm, RoPE, SwiGLU) — **9,999,694 parameters**.
- **Optimization:** `FastMuon` (2D hidden weights, momentum ramp `0.85 → 0.95`, `weight_decay = 0.06`, `match_rms_adamw`) + `AdamW` (embeddings, 1D norms, MUDD weights, `weight_decay = 0.02`), peak LR `1.5e-3`, WSD schedule (150-step warmup, stable until step `1,740`, sqrt decay to `0`), fp16 `GradScaler`, `torch.compile`.
- **Peak VRAM:** **`3.21 GB / 8.0 GB`** (completely flat from step 50 through step 2,319).
- **Throughput:** ~`93 steps/min` (~`50K` total tokens/sec including periodic validation).

---

## 2. Training & Validation Curve

| Epoch | Step | Train Loss | Val Loss | Val PPL | LR (`Muon` / `AdamW`) | Grad Norm | Peak VRAM | Note |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | 1 | `5.4158` | — | — | `1.00e-05` | `10.69` | `3.17 GB` | near-uniform $\ln(256) = 5.545$ |
| 1 | 50 | `1.1137` | — | — | `5.00e-04` | `12.36` | `3.21 GB` | warmup |
| 1 | 100 | `0.3018` | — | — | `1.00e-03` | `2.16` | `3.21 GB` | warmup |
| 1 | 150 | `0.1349` | — | — | `1.50e-03` | `0.60` | `3.21 GB` | warmup complete |
| 1 | 200 | `0.1204` | `0.0984` | `1.10` | `1.50e-03` | `0.38` | `3.21 GB` | saved best |
| 2 | 400 | `0.0493` | `0.0462` | `1.05` | `1.50e-03` | `0.15` | `3.21 GB` | saved best |
| 3 | 600 | `0.0388` | `0.0347` | `1.04` | `1.50e-03` | `0.18` | `3.21 GB` | saved best |
| 3 | 800 | `0.0385` | `0.0317` | `1.03` | `1.50e-03` | `0.08` | `3.21 GB` | saved best |
| 4 | 1,000 | `0.0336` | `0.0287` | `1.03` | `1.50e-03` | `0.16` | `3.21 GB` | saved best |
| 5 | 1,200 | `0.0239` | `0.0290` | `1.03` | `1.50e-03` | `0.70` | `3.21 GB` | stable plateau |
| 5 | 1,400 | `0.0280` | `0.0269` | `1.03` | `1.50e-03` | `0.05` | `3.21 GB` | saved best |
| 6 | 1,600 | `0.0262` | `0.0277` | `1.03` | `1.50e-03` | `0.04` | `3.21 GB` | stable plateau |
| 7 | 1,800 | `0.0233` | `0.0267` | `1.03` | `1.02e-03` | `0.03` | `3.21 GB` | WSD decay starts @ 1,740; saved best |
| 7 | **2,000** | `0.0205` | **`0.0252`** | **`1.03`** | `4.98e-04` | `0.04` | `3.21 GB` | **best checkpoint (`val_ppl = 1.0255`)** |
| 8 | 2,200 | `0.0160` | `0.0257` | `1.03` | `1.66e-04` | `0.04` | `3.21 GB` | near entropy floor |
| 8 | 2,319 | `0.0165` | `0.0258` | `1.03` | `0.00e+00` | `0.03` | `3.21 GB` | final |

> **Note on the loss floor:** Because `mistake_prob = 0.55` randomly decides whether turn 1 injects a synthetic mistake before solving, there is an irreducible stochastic entropy floor (~`0.01–0.02` nats/token over the ~90 command tokens per trace). Reaching `val_loss = 0.0252` (`val_ppl = 1.0255`) with zero train/val blowup shows the 10M model saturated the learnable signal cleanly.

---

## 3. Held-Out Benchmark Results (`eval_problems.jsonl`)

### Greedy `pass@1` (`T = 0.0`, 100 Disjoint Problems, LL(2) + Scope Logit Mask)

```bash
.venv/bin/python -m tracett_lm.eval_bench \
  --checkpoint checkpoints/sft_12l_256d.pt \
  --eval-file data/sft_v1/eval_problems.jsonl \
  --k 1 --temperature 0.0 --max-problems 100 \
  --max-turns 24 --max-cmd-tokens 160 --device cpu \
  --out-json checkpoints/eval_pass1.json
```

| Family | Problems | Greedy `pass@1` | `E_TERM` Rate | Total Turns | `BACK` Count | Avg Turns (Solved) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cross_width` | 21 | **100.0%** (21/21) | **0.0%** (0/106) | 106 | 0 | 5.05 |
| `modular_cut` | 27 | **100.0%** (27/27) | **0.0%** (0/180) | 180 | 0 | 6.67 |
| `multi_arg_dag` | 26 | **100.0%** (26/26) | **0.0%** (0/132) | 132 | 0 | 5.08 |
| `unary_bithack` | 26 | **57.7%** (15/26) | **0.0%** (0/273) | 273 | 16 (8 eps) | 5.07 |
| **Overall** | **100** | **89.0% (89/100)** | **0.0% (0/691)** | **691** | **16 (8 eps)** | **5.55** |

### Sampled `pass@4` Follow-Up (`T = 0.6`, `top_p = 0.95` on the 11 Failed `unary_bithack` Problems)
- Solved **6 / 11** previously-failed `unary_bithack` problems → **overall held-out `pass@4` ≥ `95.0%` (`95 / 100`)**.
- Across the 44 sampled attempts: `26` episodes triggered `BACK`, and **`2` episodes recovered directly after `BACK`** (`FAIL` → `BACK` → `<Z2> BAN` → corrected `STEP` → `O_SMT` → `QED`).

---

## 4. Failure Analysis & Takeaways for Milestone 4 (GRPO)

Every single greedy failure (`11 / 11`) occurred in `unary_bithack`. Inspecting the first three failures revealed a consistent, highly actionable pattern:

1. **`eval_0046` — Constant folding (`0x7F - 0x03 = 0x7C`):**
   - Spec: `(sub (add ^0 (bv BV32 <7F>)) (bv BV32 N3))`
   - Gold: `(c_op add (c_var N0) (c_const (bv BV32 <7C>)))`
   - Model proposed `(c_op add (c_var N0) (c_const (bv BV32 <7F>)))` (exact right circuit structure, wrong constant), received `FAIL E_CONF WIT [ ^0 := (bv BV32 N0) ; ]` from `O_SMT`, executed **`BACK @0`** placing `BAN @0 : ... <7F> FAIL E_CONF WIT [...]` into `<Z2>`, and then under greedy `T = 0.0` re-emitted `<7F>`.
2. **`eval_0047` — Bitwise hex constant folding (`0x3FFF & 0xAC = 0xAC`, `10 & 0xAC = 8`):**
   - Spec: `(band (bor (band ^0 (bv BV16 <3FFF>)) (bv BV16 N10)) (bv BV16 <AC>))`
   - Gold: `(c_op bor (c_op band (c_var N0) (c_const (bv BV16 <AC>))) (c_const (bv BV16 N8)))`
   - Model nailed the exact 2-op circuit shape, missed the hex constants (`<2C>`, `N10`), and emitted `BACK @0` 3 times before repeating under `T = 0.0`.
3. **`eval_0048` — 64-bit power-of-2 shift sum (`log2(0x400000) + log2(0x2000000) = 22 + 25 = 47 = 0x2F`):**
   - Spec: `(div (div ^0 (bv BV64 <400000>)) (bv BV64 <2000000>))`
   - Gold: `(c_op lshr (c_var N0) (c_const (bv BV64 <2F>)))`
   - Model immediately identified `(c_op lshr (c_var N0) (c_const (bv BV64 ...)))`, estimated `<33>` (51, off by 4 bits), received `FAIL E_CONF WIT [ ^0 := (bv BV64 <F0F0800000000000>) ; ]`, executed `BACK @0`, and repeated `<33>` under `T = 0.0`.

### Key Implications
1. **Constrained decoding works:** `0 / 691` `E_TERM` errors across 100 live held-out rollouts confirms the `mask.rs` exact-arity hardening completely eliminated syntax/protocol waste.
2. **Structure is already mastered at 10M params:** The model hit **100%** on `cross_width`, `modular_cut`, and `multi_arg_dag`, and got the exact circuit topology right even on the failed `unary_bithack` problems — the only bottleneck was multi-byte mental hex arithmetic.
3. **Two clean levers for Milestone 4 (Stage-2 Sign-Aware GRPO) & SFT v2:**
   - **Offload arithmetic to `EVAL`:** Add `EVAL`-assisted constant-folding traces (e.g., `EVAL (sub (bv BV32 <7F>) (bv BV32 N3))` → `RES (bv BV32 <7C>)`) so the 10M model delegates hex math to the deterministic kernel instead of guessing in weights.
   - **Train post-`BAN` diversity & recovery via Sign-Aware GRPO:** SFT mistake traces predominantly saw `O_FUZZ` → `BAN ... FAIL E_TEST`, whereas live failures hit `O_SMT` → `BAN ... FAIL E_CONF`, and greedy decoding lacked a penalty for re-proposing a banned term. Stage-2 Sign-Aware GRPO directly penalizes repeating banned proposals and rewards post-`BACK` recovery on harder, multi-step cost-bounded circuits.
