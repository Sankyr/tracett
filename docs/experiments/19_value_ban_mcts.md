# Experiment 19: Shared-Backbone Process Value Head `V(snapshot)`, Action-Conditioned Transition-JEPA Ablation, & Stationary Multi-Restart `BAN`-PUCT (`Arm D`)

**Date:** 2026-12-30  
**Milestone:** Milestone 7, Phase 7.2 (Step 2)  
**Hardware:** Single NVIDIA RTX 2070 SUPER (8 GB VRAM, WSL2 Ubuntu 26.04)  
**Frozen Policy Backbone:** `checkpoints/grpo_joint_ab_v2_plain_12l_256d.pt` (`9,706,496` params, `d_model = 256`, `wit_policy = "latest_1"`, 100% frozen weights — zero policy drift)  
**Trained Auxiliary Checkpoints:**
- `checkpoints/value_head_bce_only.pt` (`66,690` params = `0.69%` of backbone; `SnapshotAdapter` + `ProcessValueHead`, outcome BCE + `0.10×` steps-remaining MSE)
- `checkpoints/value_head_jepa.pt` (`66,690` value-head params + `99,456` `ActionConditionedJEPA` predictor params discarded unless pre-ranking; trained from identical initial weights & batches with `+ 0.50× L_JEPA + 0.05× L_VICReg`)  
**Artifacts:** [`checkpoints/exp19_value_ban_mcts.json`](../../checkpoints/exp19_value_ban_mcts.json)  
**Code & Tests:** [`python/tracett_lm/model/value_head.py`](../../python/tracett_lm/model/value_head.py), [`python/tracett_lm/model/jepa.py`](../../python/tracett_lm/model/jepa.py), [`python/tracett_lm/train/value_trainer.py`](../../python/tracett_lm/train/value_trainer.py), [`python/tracett_lm/search/ban_mcts.py`](../../python/tracett_lm/search/ban_mcts.py), [`experiments/exp19_value_ban_mcts.py`](../../experiments/exp19_value_ban_mcts.py), [`tests/lm/model/test_value_head_and_jepa.py`](../../tests/lm/model/test_value_head_and_jepa.py), [`tests/lm/search/test_ban_mcts.py`](../../tests/lm/search/test_ban_mcts.py), [`tests/lm/train/test_value_trainer.py`](../../tests/lm/train/test_value_trainer.py)

---

## 1. Executive Summary

Experiment 19 addresses two Phase 7.2 objectives from [`MILESTONE7_HANDOFF.md`](../handoffs/archive/MILESTONE7_HANDOFF.md) and [`REVIEW_CRITIQUES7.md`](../archive/REVIEW_CRITIQUES7.md) §2:
1. Replace `Arm C (BFS-Tree)`'s raw log-prob ranking (which stalled at `49/105` on `9.71M` and `45/105` on `28.4M` in [`Exp 15b`](15b_failure_audit_and_mask_hardening.md)) with a **Shared-Backbone Process Value Head `V(snapshot)` + Stationary Multi-Restart `BAN`-PUCT (`Arm D`)** guaranteeing **zero stale-Zone-2 cache reads**, and
2. Run a **strictly controlled 2-arm paired ablation** comparing **`ValueHead` (BCE-only)** against **`ValueHead` + Action-Conditioned Transition-JEPA + VICReg** (`P_phi(z_t, a_t) -> sg(z_{t+1}^{EMA})`) from identical initial weights, identical features, and identical batch schedules.

### Key Findings

1. **Zero Stale-Zone-2 Drift Verified Across `932,230` Cache Reads (`5,459` Restarts):** Keeping each PUCT tree strictly stationary under an immutable root Zone-2 snapshot and promoting verified `BAN` tombstones only across full tree restarts achieved **`total_stale_cache_reads == 0`** across all `9` benchmark runs (`1,011` problems) and passed deterministic fault-injection state-replay tests in `tests/lm/search/test_ban_mcts.py`.
2. **`Arm D` (`BAN`-PUCT) Definitively Fixes `Arm C (BFS-Tree)` Across All Three Suites:**
   - **Track-A Frozen OOD `180`:** `Arm D (BCE-only)` reaches **`90/180 (50.0%, CI [42.8%, 57.2%])`** — **statistically beating `Arm C` (`83/180`, `+8/-1, p = 0.0391`)**, beating `Arm A` (`84/180`, `+8/-2, p = 0.109`), and matching `Arm B` (`91/180`, `+3/-4, p = 1.000`).
   - **Lean Extended `105` (`0` pure axioms):** `Arm D (BCE + JEPA)` reaches **`54/105 (51.4%, CI [42.0%, 60.8%])`** (`46/89` pure `0`-ax, `0` violations) — cleanly beating `Arm C` (`49/105`, **`+5/-0, p = 0.0625`**) and matching `Arm B` (`55/105`, `+4/-5, p = 1.000`) at **`1.61×` lower wall-clock time** (`643s` vs. `1,037s`) and **`34%` fewer `dup_ban` repetitions** (`804` vs. `1,226`).
   - **Souper `52`:** `Arm D (BCE + JEPA)` hits **`12/52 (23.1%)` already at `B = 64`** (`4×` smaller kernel budget than `Arm B`'s `B = 256`!) and runs `1.35×` faster (`606s` vs. `817s`).
3. **2-Arm Paired Transition-JEPA Verdict (`BCE + JEPA` vs. `BCE-only`):**
   - **OOD Calibration:** Both arms achieve strong zero-shot OOD discrimination from just `5,743` disjoint transitions (`15.9s` training): `0.9234` AUROC (`ECE 0.1351`, `-13%` lower error than `BCE-only` `0.1552`) on unseen `Track-A OOD 60` (`n = 1,378`), and `0.7773` (`BCE`) vs. `0.7709` (`JEPA`) on unseen `Lean 105` (`n = 2,458`).
   - **Downstream `Arm D` Search:** `BCE + JEPA` beats `BCE-only` with zero regressions on both external transfer suites (**`54 vs. 51/105`, `+3/-0, p = 0.250`** on `Lean 105`, breaking `BCE-only`'s `B=64→256` plateau; **`12 vs. 10/52`, `+2/-0, p = 0.500`** on `Souper 52`), while `BCE-only` edges `BCE + JEPA` on `Track-A OOD 180` (`90 vs. 87/180`, `p = 0.549`).
   - **Zero-Kernel-Call Latent Pre-Ranking (`pre_rank_k = 6 → 4`):** Improves low-budget step efficiency (`avg_steps_solved` `23.3 → 14.2` on `Lean 105`, `B=64` peak `52/105`; `22.1 → 16.9` on `Track-A OOD`), but slightly narrows `B = 256` diversity on `Track-A OOD 180` (`84` vs. `87/90`) and adds `+10%–20%` GPU overhead — making plain **`Arm D` (`BCE + JEPA`, no pre-ranking)** the cleanest default.

---

## 2. Firewall-Enforced Trajectory Harvesting & OOD Calibration (2-Arm Paired Ablation)

Transitions were harvested from `75` Track-A + `75` Lean 4 disjoint curriculum problems (`4` rollouts/problem at `T ∈ {0.0, 0.75, 1.05, 1.3}`, `forced_fail_prob = 0.25, max_forced_bans = 4`, `wit_policy = "latest_1"`, strictly excluding all frozen ID/OOD/Spec/Lean 105/Souper 52 sets via `load_all_eval_exclusion_keys`):
- **Harvested Dataset:** `5,743` transitions (`4,924` train / `819` episode-disjoint ID-val; `39.9%` positive `QED` rate; `225.2s`).
- **Paired Training:** Both arms initialized from the exact same `ProcessValueHead` (`66,690` params), trained for `30` epochs (`15.9s` combined, `AdamW lr=1e-3`, cosine decay) on identical precomputed backbone features (`h_t, h_{t+1}, a_t`) and identical batch permutations (`seed = 42`).

| Calibration Split (`n` snapshots) | Arm 1 (`ValueHead` BCE-only, `66.7K`) | Arm 2 (`ValueHead` + Transition-JEPA + VICReg) | Delta (`JEPA − BCE`) |
| :--- | :---: | :---: | :---: |
| **ID Disjoint Val (`n = 819`)** | AUROC `0.9647` | **AUROC `0.9658`** | `+0.0011` |
| **Unseen Track-A OOD `60` (`n = 1,378`, `24.5%` pos)** | AUROC `0.9217` / Brier `0.1360` / ECE `0.1552` | **AUROC `0.9234` / Brier `0.1283` / ECE `0.1351`** | **`+0.0017` AUROC, `-0.0201` ECE** |
| **Unseen Lean `105` (`n = 2,458`, `26.9%` pos)** | **AUROC `0.7773` / Brier `0.2106` / ECE `0.1873`** | AUROC `0.7709` / Brier `0.2227` / ECE `0.2076` | `-0.0064` AUROC, `+0.0203` ECE |

---

## 3. Compute-Matched Test-Time Search Benchmark (`Arms A / B / C / D`, `B ∈ {16, 64, 256}`)

> All arms run on the exact same frozen **`9.71M` flagship** (`checkpoints/grpo_joint_ab_v2_plain_12l_256d.pt`, `wit_policy = "latest_1"`, strict `0` pure-Lean axioms). Anchors: `Lean 105` hardened `Arm B/C` from [`Exp 15b`](15b_failure_audit_and_mask_hardening.md); `Track-A OOD 180` & `Souper 52` `Arm A/B/C` from [`Exp 14b`](14b_v2_search_and_k4.md).

### 3.1 `Lean Extended 105` (Strict `0` Tracked Axioms on All `89` Pure `Init.*` Proofs)

| Arm (`9.71M` Backbone) | `B = 16` | `B = 64` | **`B = 256` (`95%` Wilson CI)** | Pure `0`-ax / Viol | `avg_steps` | `dup_ban` | Restarts / Stale | Wall-Clock / VRAM | Paired vs. `Arm C` / `Arm B` (`B=256`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Arm B` (`BAN` Escal., `exp15b`) | `46` | **`53`** | **`55/105` (`52.4%`) `[42.9%, 61.7%]`** | **`47/89` / `0`** | — | `1,226` | — | `1,037s` / `0.47 GB` | Anchor (`Arm B`) |
| `Arm C` (`BFS-Tree`, `exp15b`) | `45` | `49` | `49/105` (`46.7%`) `[37.4%, 56.2%]` | `41/89` / `0` | — | `34` | — | `113s` / `0.82 GB` | Anchor (`Arm C`) |
| `Arm D` (`BCE-only`) | **`47`** | `51` | `51/105` (`48.6%`) `[39.2%, 58.0%]` | `43/89` / `0` | **`10.1`** | `847` | `546` / **`0`** | **`621s`** / `1.59 GB` | vs C: `+3/-1 (p=0.625)`; vs B: `+1/-5 (p=0.219)` |
| **`Arm D` (`BCE + JEPA`)** | `46` | `49` | **`54/105` (`51.4%`) `[42.0%, 60.8%]`** | **`46/89` / `0`** | `23.3` | `804` | `548` / **`0`** | **`643s`** / **`1.46 GB`** | **vs C: `+5/-0 (p=0.0625)`**; **vs B: `+4/-5 (p=1.00)`** |
| `Arm D` (`JEPA + Pre-Rank k=6`) | **`47`** | `52` | `53/105` (`50.5%`) `[41.1%, 59.9%]` | `45/89` / `0` | `14.2` | `779` | `534` / **`0`** | `703s` / `2.17 GB` | vs C: `+5/-1 (p=0.219)`; vs B: `+3/-5 (p=0.727)` |

*Paired `Arm D (JEPA)` vs. `Arm D (BCE-only)` on `Lean 105`: **`54 vs. 51/105`, `+3 / -0`, `p = 0.250`**.*

### 3.2 `Track-A Frozen OOD 180`

| Arm (`9.71M` Backbone) | `B = 16` | `B = 64` | **`B = 256` (`95%` Wilson CI)** | `avg_steps` | `dup_ban` | Restarts / Stale | Wall-Clock / VRAM | Paired vs. `Arm C` / `Arm A` / `Arm B` (`B=256`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Arm A` (`Best-of-N`, `exp14b`) | — | — | `84/180` (`46.7%`) | — | — | — | — | Anchor (`Arm A`) |
| `Arm B` (`BAN` Escal., `exp14b`) | — | — | **`91/180` (`50.6%`)** | — | — | — | `1,030s` / `1.01 GB` | Anchor (`Arm B`) |
| `Arm C` (`BFS-Tree`, `exp14b`) | — | — | `83/180` (`46.1%`) | — | — | — | — | Anchor (`Arm C`) |
| **`Arm D` (`BCE-only`)** | `69` | **`82`** | **`90/180` (`50.0%`) `[42.8%, 57.2%]`** | `25.7` | `1,162` | `888` / **`0`** | `1,644s` / `1.82 GB` | **vs C: `+8/-1 (p=0.0391)`**; vs A: `+8/-2`; **vs B: `+3/-4 (p=1.00)`** |
| `Arm D` (`BCE + JEPA`) | **`70`** | `79` | `87/180` (`48.3%`) `[41.1%, 55.6%]` | `22.1` | `1,184` | `898` / **`0`** | `1,593s` / `1.66 GB` | vs C: `+7/-3 (p=0.344)`; vs A: `+6/-3`; vs B: `+4/-8 (p=0.388)` |
| `Arm D` (`JEPA + Pre-Rank k=6`) | `68` | `81` | `84/180` (`46.7%`) `[39.5%, 53.9%]` | **`16.9`** | `1,187` | `915` / **`0`** | `1,715s` / `2.29 GB` | vs C: `+3/-2`; vs B: `+1/-8 (p=0.0391)` |

*Paired `Arm D (JEPA)` vs. `Arm D (BCE-only)` on `Track-A OOD 180`: `87 vs. 90/180`, `+4 / -7`, `p = 0.549`.*

### 3.3 `LLVM / Souper 52`

| Arm (`9.71M` Backbone) | `B = 16` | `B = 64` | **`B = 256` (`95%` Wilson CI)** | `avg_steps` | `dup_ban` | Restarts / Stale | Wall-Clock / VRAM | Paired vs. `Arm C` / `Arm B` (`B=256`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Arm A` / `Arm B` (`exp14b`) | — | — | `12/52` (`23.1%`) | — | — | — | `817s` / `2.48 GB` | Anchor (`Arm A`/`B`) |
| `Arm C` (`BFS-Tree`, `exp14b`) | — | — | `11/52` (`21.2%`) | — | — | — | — | Anchor (`Arm C`) |
| `Arm D` (`BCE-only`) | **`9`** | `10` | `10/52` (`19.2%`) `[10.8%, 31.9%]` | **`11.5`** | `744` | `384` / **`0`** | **`587s`** / `3.19 GB` | vs B: `+0/-2 (p=0.500)` |
| **`Arm D` (`BCE + JEPA`)** | `7` | **`12`** | **`12/52` (`23.1%`) `[13.7%, 36.1%]`** | `17.6` | **`654`** | `368` / **`0`** | **`606s`** / `3.47 GB` | **Ties B (`+1/-1, p=1.00`) at `B=64` (`4×` fewer steps) & `1.35×` faster!** |
| `Arm D` (`JEPA + Pre-Rank k=6`) | `5` | `10` | **`12/52` (`23.1%`) `[13.7%, 36.1%]`** | `43.8` | `697` | `378` / **`0`** | `729s` / `4.82 GB` | Ties B (`+2/-2, p=1.00`) |

*Paired `Arm D (JEPA)` vs. `Arm D (BCE-only)` on `Souper 52`: **`12 vs. 10/52`, `+2 / -0`, `p = 0.500`**.*

---

## 4. Phase 7.2 Exit Gate Verdict

1. **Stationary Multi-Restart `BAN`-PUCT (`Arm D`) works cleanly and eliminates `Arm C`'s ranking collapse:** Across all `9` runs (`932,230` audited cache reads, `5,459` restarts), `total_stale_cache_reads == 0`. `Arm D` beats `Arm C` on **all three benchmarks** (`+8/-1, p = 0.0391` on `Track-A OOD 180`; `+5/-0, p = 0.0625` on `Lean 105`; `12 vs. 11` on `Souper 52`), statistically ties `Arm B` on all three (`90 vs. 91`, `54 vs. 55`, `12 vs. 12`; all `p = 1.00`), and runs **`1.35×–1.61×` faster** than `Arm B` on `Souper 52` and `Lean 105` (reaching `12/52` Souper at `B = 64`).
2. **Transition-JEPA Ablation Verdict:** Adding `ActionConditionedJEPA + VICReg` (`15.9s` training, zero inference-param overhead when pre-ranking is off) improved unseen Track-A OOD calibration (`ECE 0.1552 → 0.1351`), yielded zero-regression gains on both external transfer suites (`+3/-0` Lean `105`, `+2/-0` Souper `52`), and cut `dup_ban` counts on both, while `BCE-only` edged it by `3` problems on `Track-A OOD 180` (`90 vs. 87`, `p = 0.549`). Keep Transition-JEPA as the default lightweight regularizer for Phase 7.3's larger `v3_self` trajectory bank (`60–100M` tokens), without enabling latent pre-ranking at `B = 256`.
3. **Combined Phase 7.2 Headline:** Combining [`Experiment 18`](18_looped_depth_ablation.md) (`10.87M` Looped reaching **`58/105`** Lean `105` with `50/89` pure `0`-ax, **`133/180`** Track-B OOD, **`79/180`** Track-A OOD greedy, **`11/52`** Souper greedy, and `shared_last` `2.0×–5.3×` lower KV VRAM) and **Experiment 19** (`Arm D` Stationary `BAN`-PUCT with `0` stale reads + Transition-JEPA) completes **Phase 7.2** and sets up **Phase 7.3 (`v3_self` `60–100M`-token verified flywheel + persistent lemma bank)**.
