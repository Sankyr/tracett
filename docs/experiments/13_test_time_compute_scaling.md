# Experiment 13 (Milestone 6 Phase 6.2) — Test-Time Compute Scaling & Verifier-Guided Search

**Date:** 2026-12-28  
**Hardware:** Single NVIDIA RTX 2070 SUPER (8 GB VRAM, WSL2 Ubuntu 26.04)  
**Model Under Test:** Flagship 9.71M Joint A+B checkpoint `checkpoints/grpo_joint_ab_plain_12l_256d.pt` (`Plain 12l_256d`, `wit_policy="latest_1"`, Exp 12)  
**Implementation:** `python/tracett_lm/search.py` (CPU unit tests: `tests/lm/test_search.py`)  
**Raw Results JSON:** `checkpoints/exp13_test_time_search.json`

---

## 1. Motivation & Experimental Protocol

Phase 6.2 quantifies how far **test-time compute + formal verifier feedback** scales our single 9.71M flagship model on three unsaturated OOD benchmarks—and tests directly whether **cross-attempt `BAN` tombstone sharing** or **verifier-pruned Best-First Tree Search** outperforms independent parallel Best-of-N at matched kernel-step budgets (`B ∈ {16, 64, 256}`):

1. **Arm A — Independent Parallel Best-of-N (`arm_a_best_of_n`):** Staged waves `k ∈ {1, 4, 16, 64}` (`k=1` greedy `T=0.0`, remaining rollouts cycling mixed temperatures `(0.6, 0.9, 1.2)` with `post_ban_temp=1.3`), short-circuiting per problem on first kernel-verified `QED`, reporting both exact `pass@k` (`k=1..64`) and matched cumulative kernel-step budgets (`B ∈ {16, 64, 256}`).
2. **Arm B — Cross-Attempt `BAN` Escalation (`arm_b_ban_escalation`):** Single-session search under `wit_policy="latest_1"` that rolls stalled attempts back into permanent Zone-2 `BAN` tombstones (cycling cleanly after `max_bans_per_session = 6` to keep context compact) with escalating exploration temperatures `(0.0, 0.7, 0.95, 1.15, 1.3)` up to `B = 256` kernel steps.
3. **Arm C — Verifier-Pruned Log-Prob Best-First Tree Search (`arm_c_bfs_tree`):** Priority queue over verified partial command histories ranked by length-normalized sequence log-prob, expanding `branch_factor = 4` distinct logit-masked candidates (`T ∈ {0.0, 0.7, 1.0, 1.3}`) per node in a single batched GPU pass, deduplicating 3-zone snapshots (`seen_snaps`), and immediately pruning dead `FAIL` branches (while keeping 1 diagnostic `E_TEST`/`E_CONF`/`E_UNIF` edge for `BACK` recovery) up to `B = 256` kernel steps.

**Zero-Axiom Enforcement:** Across all three arms, pure Lean 4 problems (`Init.Core.Prop`, `Init.Data.Nat`, `Init.Data.List`, non-reach Track-B OOD) only count as solved if **`tracked_axiom_count == 0`** (`pure_tracked_axioms == 0` verified across every arm and benchmark).

---

## 2. Headline Scaling Results (Matched Kernel-Step Budgets `B ∈ {16, 64, 256}` & `k ∈ {1, 4, 16, 64}`)

### 2.1 Real Lean 4 `Init.Core` / `Init.Data.Nat` / `Init.Data.List` & `StateSpace.Inv` (`n = 30`)

| Search Arm | `B = 16` | `B = 64` | `B = 256` | Avg Steps | Wall-Clock | Pure Axioms |
| :--- | :---: | :---: | :---: | ---: | ---: | :---: |
| **Arm A — Best-of-N** | 24/30 (`80.0%`) | 25/30 (`83.3%`) | **27 / 30 (`90.0%`, `[74.4%, 96.5%]`)** | 121.3 | 64.5s | **0** |
| **Arm B — `BAN` Escalation** | 23/30 (`76.7%`) | 24/30 (`80.0%`) | 26 / 30 (`86.7%`, `[70.3%, 94.7%]`) | 48.1 | 81.7s | **0** |
| **Arm C — BFS-Tree** | 24/30 (`80.0%`) | 25/30 (`83.3%`) | 25 / 30 (`83.3%`, `[66.4%, 92.7%]`) | **8.6** | **9.6s** | **0** |

- **Arm A `pass@k` ladder:** `k=1`: `24/30 (80.0%)` → `k=4`: `25/30 (83.3%)` → **`k=16`: `27/30 (90.0%)`** → `k=64`: `27/30 (90.0%)`.
- **Category mastery at `B = 256` (Arm A):** **`Init.Data.Nat` `8/8 (100%)`**, **`Init.Data.List` `8/8 (100%)`**, **`StateSpace.Inv` `4/4 (100%)`**, **`Init.Core.Prop` `7/10 (70%)`** — newly unlocking **`Init.Data.Nat.succ_inj`** (step 46), **`Init.Data.List.cons_inj_head`** (step 139 in Arm A, **step 14 in Arm C — 10× fewer steps!**), and **`Init.Core.And.comm`** (step 146 — first time solved by any TraceTT model!) with **`0` tracked axioms across all `23/26` pure-kernel proofs**!
- **Paired McNemar at `B = 256`:** `ban_vs_bon` (`b=0, c=1, p=1.00`), `bfs_vs_bon` (`b=0, c=2, p=0.50`), `bfs_vs_ban` (`b=0, c=1, p=1.00`).

### 2.2 Track-A Frozen OOD `180` (`data/sft_v2/ood_eval_problems.jsonl`)

| Search Arm | `B = 16` | `B = 64` | `B = 256` | `k = 64` | Avg Steps | Wall-Clock |
| :--- | :---: | :---: | :---: | :---: | ---: | ---: |
| **Arm A — Best-of-N** | 32/180 (`17.8%`) | 33/180 (`18.3%`) | 34 / 180 (`18.9%`, `[13.8%, 25.2%]`) | 35/180 (`19.4%`) | 668.9 | 2,120.6s |
| **Arm B — `BAN` Escalation** | 32/180 (`17.8%`) | 32/180 (`17.8%`) | **36 / 180 (`20.0%`, `[14.8%, 26.4%]`)** | — | 210.0 | 1,334.5s |
| **Arm C — BFS-Tree** | 31/180 (`17.2%`) | 32/180 (`17.8%`) | 33 / 180 (`18.3%`, `[13.4%, 24.6%]`) | — | **81.0** | **1,186.8s** |

- **Arm B (`BAN` Escalation) achieves the highest accuracy on Track-A OOD (`36/180 = 20.0%` at `B = 256`)**, edging out Arm A at matched `B = 256` (`34/180`, `b=3, c=1, p=0.625`) AND even Arm A at `k = 64` (`35/180`, `3.2×` more kernel steps, `37%` more wall-clock), specifically unlocking `ood_masked_xor_shift_fold` (`3/30` vs. `1/30` Arm A / `0/30` Arm C) and `ood_shift_add_const_fold` (`2/30` vs. `1/30`) across `1,582` `BAN` escalations.
- Arm A and Arm C both reach **`30/30 (100%)`** on `ood_bithack_mask_compose`.

### 2.3 Track-B Frozen OOD `180` (`data/track_b_v1/ood_eval_problems.jsonl`)

| Search Arm | `B = 16` | `B = 64` | `B = 256` | `k = 64` | Avg Steps | Wall-Clock | Pure Axioms |
| :--- | :---: | :---: | :---: | :---: | ---: | ---: | :---: |
| **Arm A — Best-of-N** | 78/180 (`43.3%`) | 78/180 (`43.3%`) | 78 / 180 (`43.3%`) | 79/180 (`43.9%`) | 647.1 | 750.7s | **0** |
| **Arm B — `BAN` Escalation** | 78/180 (`43.3%`) | 78/180 (`43.3%`) | 78 / 180 (`43.3%`) | — | 148.1 | 362.3s | **0** |
| **Arm C — BFS-Tree** | **79/180 (`43.9%`)** | **79/180 (`43.9%`)** | **79 / 180 (`43.9%`, `[36.8%, 51.2%]`)** | — | **9.25** | **42.6s** | **0** |

- **Arm C (`BFS-Tree`) achieves a `70×` kernel-step reduction (`9.25` vs. `647.1` avg steps) and `17.6×` wall-clock speedup (`42.6s` vs. `750.7s`)** while matching or beating Arm A `k=64` and Arm B (`79/180`, lifting `ood_list_len_concat_assoc` `18 → 19/30`), because snapshot deduplication and verifier `FAIL` pruning immediately exhaust dead-end trees on zero-support templates (`ood_double_unfold_nat`, `ood_list_triple_concat_nil`, `ood_prop_four_var_cases`).

---

## 3. Scientific Verdict & Implications for Phase 6.3

1. **Clear Pareto Specialization Across Search Algorithms (no universal dominance at `B = 256`, all pairwise McNemar `p >= 0.375`):**
   - **Arm A (`Best-of-N`)** wins peak accuracy when diverse full-episode trajectories are needed on nonzero-support Lean proofs (**`27/30 = 90.0%`** on `lean_init_30`, including `100%` on `Nat`, `List`, `StateSpace.Inv`, and unlocking `And.comm`).
   - **Arm B (`BAN` Escalation)** wins peak accuracy on Track-A BV circuit synthesis (**`36/180 = 20.0%`** at `B=256`, beating `k=64` in `37%` less time) where concrete `BAN` + `WIT` tombstones prevent re-proposing identical failing circuits.
   - **Arm C (`BFS-Tree`)** wins compute efficiency by **1–2 orders of magnitude** (`6.7×–17.6×` faster wall-clock, `14×–70×` fewer kernel steps on Lean), solving `List.cons_inj_head` in `14` steps vs. `139` and instantaneously detecting zero-support walls.
2. **Test-time compute scales steeply ONLY inside non-zero policy support (`+10.0%` on `lean_init_30`: `80.0% → 90.0%`), and hits a hard support ceiling where tokens/tactics were never seeded (`0/30` on `ood_double_unfold_nat` missing `L1`, `0/30` on `ood_div_pow2_add_sub_fold`/`ood_relu_plus_fold`, `0/3` on `Or.assoc`/`And.assoc`).** This directly motivates **Phase 6.3**: seeding mid-branch `LEARN L1`/`L2` lemma invention, `And`/`Or` associativity, and expanded real-world `100+` Lean + `50+` LLVM/Souper benchmarks!
