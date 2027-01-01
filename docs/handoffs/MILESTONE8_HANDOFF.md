# TraceTT — Milestone 8 Implementation Handoff (Pushing the Frozen `v11` Ceiling: Next-Gen Looped Architecture, Diversity-Preserving RLVR, `v4_self` Gap Closure, & Deep-Branching Puzzles vs. `7M` TRM)

> **Purpose:** Self-contained engineering & research blueprint for **Milestone 8**, picking up cleanly after **Milestone 7 (`Experiments 16–21c`, COMPLETE)**. Every phase in Milestone 8 stays **100% inside frozen `v11`** — pushing architectural, RLVR, data-flywheel, oracle, and deep-backtracking ceilings to saturation before breaking the frozen specification in [`MILESTONE9_HANDOFF.md`](MILESTONE9_HANDOFF.md) (`TraceTT v12`).
>
> **Authoritative Frozen Spec:** [`docs/tracett_v11_spec.md`](../tracett_v11_spec.md) — **do NOT modify the 252-token 1-byte vocabulary, LL(2) grammar, or 3-zone protocol semantics in Milestone 8.**
>
> **Full Prior Context:** See [`docs/REPORT.md`](../REPORT.md) (unified Experiments `01–21c`), [`docs/ARCHITECTURE.md`](../ARCHITECTURE.md) (codebase map), [`docs/BACKLOG.md`](../BACKLOG.md) (research queue), and [`docs/handoffs/archive/MILESTONE7_HANDOFF.md`](archive/MILESTONE7_HANDOFF.md) (closed M7 record).

---

## 1. Current Repository State & Settled Laws (Post-Exp 21c Anchor)

- **Workspace & Verification State:** `/home/samek/projects/TraceTT` (`main` at `6712698`+, post-refactor + pre-M8 infra prep + Workbench Stages 1–2 + post-audit hardening), **206/206 tests green** (`37` Rust + `169` CPU Python including `test_import_dag.py` and GRPO on-policy log-prob parity), zero-axiom Lean 4 server (`leanprover/lean4:v4.37.1`, `lean/.lake/build/bin/tracett-lean`, 4-worker pool at `13,080` steps/sec in `1.24 GB` RSS; including zero-axiom `natEqb_eq` `O_SMT` support), strict zero-contamination firewall (`python/tracett_lm/eval/benchmarks/firewall.py`, including all `520` `Souper 520` targets by default), reusable failing-trace auditor (`python/tracett_lm/eval/audit.py`), backend-aware `default_kv_cache_mode` (`model/decode.py`), `ban_blocking` toggle (`Session` / `make_session`), post-audit `mask.rs` bare-op & Lean BV gating + `max_cmd_tokens` ceiling (`200`/`256`), and mechanistic `TraceTTLM.forward_loop_trajectory(...)` probe hook (`model/transformer.py`).
- **Hardware & Environment:** Single local **NVIDIA RTX 2070 SUPER (8 GB VRAM)** on WSL2 Ubuntu 26.04, `.venv` (PyTorch CUDA + Triton + PyO3/`maturin` + `pytest`), Rust (`~/.cargo/bin`), Z3 FFI (`libz3.so`).

### Settled Laws & Post-Exp 21c Flagship Baselines (Do Not Re-Litigate)

1. **Flagship Model (`checkpoints/grpo_joint_ab_v3_self_looped_10m.pt`):** Single `10.87M` weight-tied `looped_1p_4r_1c_384d` (`Plain` RoPE + QK-Norm + SwiGLU, no MUDD/XSA, `wit_policy="latest_1"`, 100% pure from-scratch `data/joint_ab_v3_self/` `60.53M` train tokens, zero LLM distillation).
2. **Post-Exp 21b/21c Kernel & Mask Invariants:**
   - **Sound Lean `TRY`/`LEARN` Elaborator (`Exp 21b`):** `Elaborate.lean` (`verifyExprType`) + `Tactics.lean` (`Lean.Meta.check`) reject ill-typed `inl`/`inr`/`pair`/eliminators immediately with `FAIL E_TYPE` (never deferring failure to `QED`).
   - **Hardened `syntax/mask.rs` (`Exp 15b + 21b`):** Active-mark `BACK` gating, Lean `Code`/`EVAL` gating, width-bounded BV hex caps, position-0 dead-end opcode guards (`FOCUS`/`IND`/`UNFOLD`), and **Exact-`BAN` Prefix-Trie Duplicate Blocking** (with `mid_branch_learn_epoch` invalidation in `machine.rs`), cutting inference `dup_ban` by `87%–100%`.
   - **True Zero-Axiom Certification (`Exp 21`):** Both Track B (`OracleBridge.lean` native `omega`/`grind`/`bv_decide`) and Track A (`smt.rs` Lean `bv_decide` LRAT export) certify `QED` with **`0` trusted external axioms**.
3. **Looped `kv_cache_mode` Track Asymmetry (`Exp 21c` — Mandatory Rule):**
   - **Track B (Lean 4):** Short tactic commands (`1–6` tokens) are **100% lossless** under `kv_cache_mode="shared_last"` (`Lean 105` `B=256`: `80/105` vs. `80/105`, `+0/-0`, `p = 1.0`, `2.6×` less VRAM: `0.44` vs. `1.14 GB`).
   - **Track A (BV/AST Synthesis) & Deep Puzzles:** Long autoregressive `STEP` commands drift severely under `shared_last` (`ta_ood_180` greedy `155` vs. `121`, `B=64` `161` vs. `150`, `p = 0.0347`; `Souper 520` `cost_ge3_bithacks_ite` `77/120` vs. `42/120`, `+35/-0`, `p = 5.82e-11`, while `per_loop` runs `14%–20%` faster). **Always default to `per_loop` on Track A and puzzles, and `shared_last` on Track B.**
4. **Search & Auxiliary Head Defaults (`Exp 14b, 19`):**
   - **Arm B (`BAN` Escalation, `R = 2→6`)** is the primary search baseline; if running **Arm D (`BAN`-PUCT)**, use **BCE-only `ProcessValueHead`** with larger/stagnation-triggered Lean restart budgets (`48–64`) and **no `Transition-JEPA` or latent pre-ranking** (`Exp 19`).
   - Never unconditionally pre-load raw proof-term `LEARN` lemmas into Zone 1 (`Exp 20`: drops greedy Lean `105` `63 → 23/105`); use **clean Zone-1 Stage 1 + fallback-gated Stage 2 `VerifiedLemmaBank`** (`Exp 21`).

### Frozen Milestone 8 Baseline Anchors to Beat (`grpo_joint_ab_v3_self_looped_10m.pt`, `10.87M`)

| Benchmark (`n`) | Greedy (`k=1, R=4`) | Arm B (`B=256, R=2→6`) | Cached JSON Anchor |
|---|---:|---:|---|
| **Lean Extended (`105`, `0` ax all solves)** | `74/105` (`70.5%`, `58/89` pure) | **`80/105` (`76.2%`, `64/89` pure, `+9` vs. BFS)** | `exp21b` / `exp21c` (`per_loop` == `shared_last`) |
| **Track-A Frozen OOD (`180`)** | `155/180` (`86.1%`, `0 dup_ban`) | **`168/180` (`93.3%`, `0 dup_ban`, `0.61 GB`)** | `exp21b` / `exp21c` (`per_loop`) |
| **LLVM / Souper (`52`)** | `21/52` (`40.4%`) | **`29–30/52` (`55.8%–57.7%`)** | `exp21b` / `exp21c` |
| **Souper `520` Hard Slices (`320`, `B=64`)** | — | **`97/320` (`30.3%`; `cost_ge3` `77/120`, `c_let` `20/100`, `cross_width` `0/100`)** | `exp21c` (`per_loop`; implied hybrid **`238/520 = 45.8%`**) |
| **Track-A Frozen ID (`500`) / Rung-1 (`140`)** | **`495/500` (`99.0%`)** / **`126/140` (`90.0%`)** | — | `exp20` |
| **Track-B Frozen ID (`500`) / OOD (`180`)** | `467/500` (`93.4%`) / `120/180` (`66.7%`) | — | `exp21b` / `exp20` |
| **Track-A Deep `k_fail = 4` (`200`)** | **`194/200` (`97.0%`)** | — | `exp20` |

---

## 2. Phased Milestone 8 Plan & Exit Gates

Milestone 8 is organized into **4 tightly sequenced phases (`8.1 → 8.4`)**, upgrading architecture (`8.1`) → RLVR objective (`8.2`) → corpus/oracles/scale (`8.3`) → deep-branching combinatorial puzzles (`8.4`, promoted from Optional Phase 7.5):

---

### Phase 8.1 — Mechanistic Loop Probe & Next-Gen Looped Backbone (`Experiment 22` — Backlog §8b.4–5, §9.2, §9.6)
**Goal:** Understand *how* `looped_1p_4r_1c_384d` refines representations across iterations `r = 1..8`, eliminate `R = 6 → 8` latent overthinking (`Exp 20`: `63 → 62/105`), and test whether **DiscoLoop** and **InfiLoop** widen OOD synthesis/proving and deep `R = 2 → 4 → 6 → 8 → 16` extrapolation at the same `~10.9M` parameter budget.

1. **Zero-Training Mechanistic Fixed-Point Probe (`< 1 min` GPU, `experiments/exp22_looped_v2_arch.py --stage probe`):**
   - Hook post-core hidden states $H^{(r)}$ and coda/LM-head readout distributions $p^{(r)}$ at `r ∈ {1..8}` on `grpo_joint_ab_v3_self_looped_10m.pt` across stratified slices (easy `R=2`-solved vs. hard `R=4/6`-unlocked problems; forced-1-token mask steps vs. free decision tokens).
   - Measure step norm $\|H^{(r)} - H^{(r-1)}\|_2 / \|H^{(r-1)}\|_2$, cosine similarity, readout divergence $\mathrm{KL}(p^{(r)} \| p^{(r-1)})$, and masked `argmax` flip rate.
   - Test a **zero-param KL early-exit / forced-mask early-exit rule** (`Backlog §8b.3.1`) for wall-clock savings without accuracy loss, plus a training-free discrete-re-embedding (`DiscoLoop` $\Phi$) diagnostic check.
2. **Matched `~10.9M` Backbone A/B Ablations on Existing `data/joint_ab_v3_self/` (`python/tracett_lm/model/transformer.py`):**
   - **`DiscoLoop` (`--use-discoloop`, [arXiv:2607.00341](https://arxiv.org/abs/2607.00341)):** Inject a loop-agnostic soft decode-then-re-embed channel $\tilde{H}^{(r)} = H^{(r)} + \alpha \odot \mathrm{RMSNorm}(\Phi(H^{(r)}))$ using `w_embed.weight` (`256 × 384`, `< 1%` FLOPs, masking `<PAD>` + spare `252..255`, learnable $\tau$). **Zero-initialize `alpha = 0`** at step 0 so training starts as an exact identity perturbation over the baseline looped layer, and **log learned per-loop `|alpha|` magnitudes across `r = 1..R`** to verify whether the discrete channel actively engages. Verify per-loop activation checkpointing, exact `per_loop` / `shared_last` KV-cache parity, and GRPO log-prob parity (`max_diff < 1e-4`) on CPU first.
   - **`InfiLoop` (`--use-infiloop`, [arXiv:2610.11570](https://arxiv.org/abs/2610.11570)):** Replace last-state injection (`loop_inj_proj`) with constant-memory loop-native attention residuals (content-based weighting + learned temporal decay) so noisy high-`r` updates cannot overwrite earlier correct deductions.
   - Train matched `7,487`-step SFT checkpoints on existing `data/joint_ab_v3_self/` (`--loop-choices 2,3,4 --loop-probs 0.2,0.2,0.6 --grad-checkpoint --compile --seed 42`) for `DiscoLoop`, `InfiLoop`, and (if both help) `DiscoLoop + InfiLoop`, pairing against `sft_joint_ab_v3_self_looped_10m.pt` across `R ∈ {2, 4, 6, 8, 12}` on `Track-A OOD 180` (`per_loop`), `Souper 52` (`per_loop`), `Lean 105` (`shared_last`, `0` ax), and `Track-B OOD 180`.
   - *(Conditional KV Compression — Backlog §9.6):* Trigger a **TALA ([arXiv:2611.39694](https://arxiv.org/abs/2611.39694))** KV-cache ablation *only* if `InfiLoop`/`DiscoLoop` shows clear Track-A gains at `R >= 8` where `per_loop` VRAM approaches the 8 GB ceiling.

**Exit Gate 8.1:** Complete mechanistic `r = 1..8` convergence profile + matched SFT comparison + **post-eval failing-trace audit** (`checkpoints/exp22_looped_v2_arch.json`, `docs/experiments/22_looped_v2_arch.md`) locking in the winning `~10.9M` looped backbone for Phases `8.2–8.4`.

---

### Phase 8.2 — Diversity-Preserving RLVR & Sound-Elaborator Retrain (`Experiment 23` — Backlog §9.1, §9.4–9.5)
**Goal:** Replace standard `Pass@1` group advantage with **`Pass@k` GRPO + Per-Problem Base Anchoring (PBA)** while retraining natively against Exp 21b's sound Lean `TRY` elaborator and Exact-`BAN` `mask.rs` — eliminating RLVR boundary shrinkage (`ood_list_triple_concat_nil`, `ood_prop_four_var_cases`), recovering direct `FAIL E_TYPE → IND` switching on `prop_logic`/`spec_6_2`/`Init.Core.Prop`, and lifting `B = 256` search ceilings.

1. **`Pass@k` Advantage + Per-Problem Base Anchoring (`python/tracett_lm/train/{rollouts.py,grpo.py}` — Backlog §9.1):**
   - Implement exact closed-form analytical **`Pass@k` group advantage** ([arXiv:2508.10751](https://arxiv.org/abs/2508.10751), `--advantage-mode pass_at_k --pass-k 4`) alongside **PBA** ([arXiv:2607.20543](https://arxiv.org/abs/2607.20543), `--pba-low-evidence-kl-mult`), tightening KL anchoring back to `ref_model` on low-solve-density boundary prompts while sharpening high-evidence prompts.
   - Add fast CPU unit tests verifying advantage math, boundary-prompt KL scaling, and strict GRPO on-policy log-prob parity (`max_diff < 1e-4`) across both Track A and Lean 4 under the hardened `mask.rs`.
2. **Matched `180`-Step Stage-2 Multi-`BAN` Joint GRPO Ablation:**
   - Run a clean paired ablation starting from the winning Phase 8.1 SFT checkpoint (or `sft_joint_ab_v3_self_looped_10m.pt` if baseline ties): standard Sign-Aware GRPO vs. **`Pass@k` + PBA Sign-Aware GRPO** (both under hardened `mask.rs` + sound `TRY` elaborator, `forced_fail_prob = 0.20`, `max_forced_bans = 4`, `dup_ban_penalty = 0.12`, and **`ban_blocking=False` during GRPO training** so `dup_ban_penalty = 0.12` actively shapes policy weights rather than offloading `BAN` avoidance onto the prefix-trie mask).
   - *(Optional lightweight add-ons if time permits)*: Test **BFS-Prover compiler-error DPO** (`§9.5`, `(winner_cmd, kernel_rejected_cmd)` pairs from logged `FAIL E_UNIF/E_TYPE/E_CONF` rollouts) or **FoldGRPO dense rewards** (`§9.4`) rewarding productive `STEP @0 := ?1` cuts / mid-branch `LEARN` / early `BACK`.
3. **Head-to-Head Evaluation (`per_loop` Track A / `shared_last` Track B):**
   - Pair against `exp21b`/`exp21c` anchors across greedy `Spec 9` (checking `spec_6_2` recovery to `9/9`!), `Track-A ID 500 / R1 140 / OOD 180 / k_fail=4 200 / Souper 52`, `Track-B ID 500 / OOD 180 / Lean 105` (`0` ax), AND `Arm B` (`B ∈ {16, 64, 256}`) to verify **both** `Pass@1` retention and wider `B = 256` boundary coverage (`ood_prop_four_var_cases`, `Init.Core.Prop`, `Souper 52`).
   - Report **both `ban_blocking=False` and `ban_blocking=True`** at evaluation time (separating weight-level `BAN` avoidance from trie-mask suppression), plus an **unmasked (`use_mask=False`) sanity check** on `Spec 9 + ID + Souper 52` confirming zero mask-dependency regression.

**Exit Gate 8.2:** `checkpoints/exp23_passk_pba_rlvr.json` + `docs/experiments/23_passk_pba_rlvr.md` confirming clean recovery on sound-elaborator `prop_logic`/`Spec 9`, paired `Pass@1` + `B = 256` lift over `exp21c`, and a **post-eval failing-trace audit** feeding directly into Phase 8.3's gap list.

---

### Phase 8.3 — Closing the Last `v11`-Native Cliffs: `v4_self` Flywheel, Frozen Oracles, & Optional `3M`/`28M` Scale (`Experiment 24` — Backlog §11.1–11.3, §9.3, §10)
**Goal:** Close every remaining zero-support cliff that fits cleanly inside frozen `v11` (explicitly proven as data/oracle gaps in `Exp 21–21c`), wire the remaining v11-frozen zero-axiom oracle tokens, and optionally measure the true `3M` edge and `28M` large-tier ceilings once the verified corpus reaches `80–120M+` tokens.

0. **Step 0 — Freeze a Strictly Blind OOD Lockbox *(Before Authoring Any `v4_self` Generator)*:**
   - Mine and freeze a brand-new, untouched blind test lockbox (`~150–200` freshly disjoint Souper/LLVM IR peepholes + `~50` untouched Lean 4 `Init`/`Std`/`miniF2F-test` theorems) and register all of its keys in `python/tracett_lm/eval/benchmarks/firewall.py` **before** authoring any new `v4_self` generator or gap-closing family.
   - **Strict anti-leak protocol:** Never run `audit.py`, inspect failing traces, or tune generators on the blind lockbox (use `Lean 105`, `Souper 52`, and `Souper 520` as longitudinal dev/benchmark suites, and evaluate the blind lockbox **one-shot at the end of Phase 8.3** as the true zero-leak OOD benchmark).
1. **Close Remaining `v11`-Native Track-A & Track-B Gaps (`Backlog §11.1–11.2`, strictly firewalled via `firewall.py`):**
   - **Track A (`§11.1`):**
     * **Multi-step cross-width `zext`/`sext`/`trunc` (`extract`)/`concat` + constant-fold & shift/mask chains** (`i8`/`i16`/`i32`/`i64`, directly targeting Exp 21/21c's `0/100` `cross_width_zext_sext_trunc` cliff + `spec_6_8` single-slot discipline).
     * **Deeper `c_let` DAG sharing (`20/100` in Exp 21c)**, **2-arg Hacker's Delight identities** (`(x | y) - (x & y) = x ^ y`, `isolate_lsb`, branchless `min`/`max`/saturating), and **shift-sum / multi-operand `EVAL` precision**.
   - **Track B (`§11.2`):**
     * **`Init.Core.Prop` (`9/28` — the sole Lean `105` family still under `78%`!):** Nested `Or`/`And`/`Iff` algebra (`Or.assoc`, `And.assoc`, De Morgan, `em`, `Iff.refl` constructor proofs, direct post-`FAIL E_TYPE` recovery traces).
     * **0-binder & higher-order `refl` goals** (`List.length_nil`, `List.map_nil`), nested 2-var `IND`, generalized `Eq`-contradiction discrimination (`triple_concat_nil`), and multi-lemma `Init.Data.List`/`Nat` chains.
2. **Wire Remaining v11-Frozen Zero-Axiom Oracles (`Backlog §11.3`):**
   - Connect v11's already-frozen `O_LIA`, `O_RING`, `O_SAT`, and `O_SIMP` tokens to proof-producing Lean 4 / Rust certifiers (`omega`, `ring`/`grind`, `bv_decide`/LRAT, bounded `simp`) with strictly **`0` tracked external axioms** (zero vocab or spec changes).
3. **`v4_self` Pure From-Scratch Harvest (`~80–120M` tokens) + Optional STP Conjecturer (`Backlog §9.3`):**
   - Harvest disjoint verified trajectories using our upgraded Phase 8.2 flagship (`Arm B` `per_loop` Track A / `shared_last` Track B) + `classical.py` (strictly `zero_llm_distillation = true`, firewall-verified, `0` pure axioms).
   - *(Optional high-upside stretch — STP Self-Play Conjecturer, [arXiv:2502.00212](https://arxiv.org/abs/2502.00212))*: Sample novel Track-A/B `GOAL`s from the policy under a `GOAL`-generation prefix mask calibrated to the AZR frontier (`0 < pass_rate < 1`), adding solved `0`-axiom theorems to `VerifiedLemmaBank`.
   - Train `v4_self` SFT + `Pass@k`/PBA Multi-`BAN` GRPO on the winning `~10.9M` looped backbone and evaluate on **both** the full longitudinal matrix (including `Souper 520` full hybrid router and `Lean 105`) **and** the one-shot **Blind OOD Lockbox** (strictly un-audited, reporting exact zero-leak Track-A + Track-B scores).
4. **Optional `3M` & `28M` Scaling Revisit (`Backlog §10`, once `data/joint_ab_v4_self/` >= `80M` tokens):**
   - Train matched **`~3M`** edge and **`~28M`** large models (Plain and/or Looped) with the full Milestone 8 stack (`>= 2.8` unique tokens/param for `28M`, escaping Exp 15's `0.65` tok/param wall) to establish the final frozen-`v11` `3M → 11M → 28M` scaling law.

**Exit Gate 8.3:** `checkpoints/exp24_v4_self_and_oracles.json` + `docs/experiments/24_v4_self_and_oracles.md` breaking the `cross_width` `0/100` cliff, lifting `Init.Core.Prop` substantially past `9/28`, lifting `Lean 105` past `80/105` (`0` ax) and `Souper 520` hybrid past `238/520` (`45.8%`), reporting the clean one-shot **Blind OOD Lockbox** score, certifying `O_LIA`/`O_RING`/`O_SAT`/`O_SIMP` with `0` axioms, and filing a **post-eval failing-trace audit** (strictly on the longitudinal suites, never on the blind lockbox) verifying zero remaining trivial mask/kernel leaks.

---

### Phase 8.4 — Deep-Branching Combinatorial Puzzle Stress Test: Sudoku-Extreme & Maze-Hard vs. `7M` TRM / InfiLoop (`Experiment 25` — Promoted from Optional Phase 7.5, Backlog §4)
**Goal:** Standalone neural-reasoning architecture benchmark comparing TraceTT's explicit 3-zone symbolic backtracking (`STEP` / `FAIL` / `BACK` / `BAN`) + Phase 8.1/8.2 upgraded **`~7M` Looped backbone (`InfiLoop`/`DiscoLoop` + `Pass@k`/PBA)** against latent-recursive **`~7M` TRM** ([arXiv:2510.04871](https://arxiv.org/abs/2510.04871): `87.4%` Sudoku-Extreme, `85.3%` Maze-Hard), **`~7M` InfiLoop** ([arXiv:2610.11570](https://arxiv.org/abs/2610.11570): `97.9%` Sudoku-Extreme at extreme test-time depth), and matched `Flat CoT` — strictly forbidding `O_SMT` and any classical CSP solver inside the agent (zero spec/vocab changes!).

0. **Mandatory Pre-Flight Profile *(before generating shards)*:**
   - Profile both full-board `LEARN L0` `decide` checkers **and an incremental partial-consistency checker (`valid_partial`)** via `EVAL`/`decide` on 9×9 Sudoku (`324`-bit `(BV <144>)`) and 30×30 Maze (`900`-bit `(BV <384>)`) to confirm strictly linear NbE normalization well below `MAX_NBE_STEPS = 50,000` — ensuring dead-end partial guesses trigger mid-search `FAIL → BACK → BAN` rather than only failing on complete boards.
   - Keep incremental `STEP` payloads ultra-compact (`<= 16–24` tokens, strictly `< BAN_TOKEN_BUDGET = 64`) so `50` dead-end turns stay inside `block_size = 2048` and intact for Exact-`BAN` blocking (`wit_policy="latest_1"` bounds `WIT` to `O(1)`, not `BAN` count).
   - Profile `kv_cache_mode="per_loop"` VRAM at `R = 6` on a `~2,000`-token Maze snapshot to size `batch_problems` safely under 8 GB VRAM.
1. **Zero-Spec-Change Encodings (`python/tracett_lm/data/puzzles.py`):**
   - Match `7M` TRM's exact **`~1,000`-puzzle (+ standard train-only symmetry augmentations)** training split (strictly excluding frozen test splits, strictly forbidding `O_SMT` and classical CSP solvers), plugging into `tracett_lm.data.segmenter` (`rolled_back_weight=0.0`, `wit_policy="latest_1"`).
2. **Parameter-Matched Training (`~7M` Looped vs. `7M` TRM / InfiLoop) & Three Strictly Separated Evaluation Tiers:**
   - Add a `~7M` preset using the winning Phase 8.1 looped architecture (e.g., `1p_4r_1c_320d` or `1p_3r_1c_384d` with `InfiLoop`/`DiscoLoop`), trained with Phase 8.2's Sign-Aware Multi-`BAN` (`Pass@k` + PBA, `ban_blocking=False` during GRPO) alongside matched `Plain` and `Flat CoT` controls.
   - Evaluate strictly under **`kv_cache_mode="per_loop"`** (BCE-only `ProcessValueHead`, no `Transition-JEPA` if running `Arm D`), reporting **three strictly separated test tiers** on the frozen Sudoku-Extreme and Maze-Hard test splits so verifier-assisted search is never conflated with oracle-free latent reasoning:
     * **(a) Oracle-free single-pass `k=1` (zero `BACK` / zero verifier retries)** — strict apples-to-apples comparison against `7M` TRM (`87.4%` / `85.3%`) and `7M` InfiLoop (`97.9%`),
     * **(b) Single-session interactive `3-Zone` (`ban_blocking=False` vs. `ban_blocking=True`) vs. `Flat CoT`** (`disable_back=True` vs. `allow_back_in_flat=True`), measuring dead-end `BACK` recovery, peak tokens, and latency, and
     * **(c) Multi-attempt search (`Arm B` / `Arm D`)** at matched kernel-step budgets.

**Exit Gate 8.4:** `checkpoints/exp25_puzzles_vs_trm.json` + `docs/experiments/25_puzzles_vs_trm.md` (with **post-eval failing-trace audit** on Sudoku/Maze failure modes) + updated `experiments/make_figures.py` & `docs/REPORT.md` closing out the frozen `v11` research arc cleanly before [`MILESTONE9_HANDOFF.md`](MILESTONE9_HANDOFF.md) (`v12`).

---

## 3. Core Watchouts & Standing Audit Gate

1. **Mandatory Post-Eval Failing-Trace Audit (Every Phase `8.1–8.4`):** After every milestone evaluation, call `tracett_lm.eval.audit.audit_failing_traces(...)` (and `format_failure_audit_markdown(...)`, already built in `7be4849`) to sample **`5–10` failing traces per benchmark family** (stratified across unsolved slices), cluster their root causes (`dup_ban` loops, `E_TERM`, cross-track bleed, `per_loop` vs. `shared_last` KV drift, off-by-one `$j`/`^k`, elaborator/kernel rejects, NbE/SMT timeouts, or zero-support data gaps), and append a concise **Structured Failure Audit** table + representative traces to the experiment report (and JSON). **Act immediately** before advancing to the next phase whenever the audit exposes a zero-retraining kernel, elaborator, `mask.rs`, or eval-harness bug that could confound downstream training or search (following the `Exp 15b` and `Exp 21b/21c` precedent); log genuine data/RL gaps directly into the next phase or [`docs/BACKLOG.md`](../BACKLOG.md).
2. **Zero-Contamination Firewall:** Route every new generator, harvester, and optional STP conjecturer through `tracett_lm.eval.benchmarks.firewall.load_all_eval_exclusion_keys(include_default_jsonls=True)` (which already caches & includes all `520` `Souper 520` keys by default via `include_souper_520=True`).
3. **KV-Cache Mode Discipline (`Exp 21c`):** Always use `kv_cache_mode="per_loop"` for Track A and Phase 8.4 puzzles, and `kv_cache_mode="shared_last"` for Track B (wired as default via `tracett_lm.model.decode.default_kv_cache_mode`, unless explicitly ablating TALA in Phase 8.1).
4. **Reusable Pre-M8 Hooks (Already Built in `7be4849`):** Use `TraceTTLM.forward_loop_trajectory(...)` in `model/transformer.py` for Phase 8.1's `r = 1..8` fixed-point probe, and `ban_blocking=False` on `tracett_core.Session` / `make_session` for Phase 8.4's `3-Zone (with Exact-BAN mask)` vs. `3-Zone (no Exact-BAN blocking)` ablation.
5. **Exact GRPO On-Policy Parity (`max_diff < 1e-4`):** Every new architecture flag (`--use-discoloop`, `--use-infiloop`) and RL objective flag (`--advantage-mode pass_at_k`, PBA) must pass CPU on-policy log-prob parity tests across both Track A and Lean 4 before touching GPU.
6. **Sequential RTX 2070 SUPER (8 GB VRAM) Discipline:** One CUDA job at a time; CPU-only pytest (`CUDA_VISIBLE_DEVICES=""`); `BypassSandbox: true` for Lean/Cargo/Maturin/Git; incremental JSON checkpointing after every major stage/arm; never overwrite historical `exp05..exp21c` JSONs.
7. **Strict `v11` Freeze:** Never mutate `docs/tracett_v11_spec.md` or vocab IDs `0..255` in Milestone 8; defer all protocol/syntax/type-system changes to [`MILESTONE9_HANDOFF.md`](MILESTONE9_HANDOFF.md).

---

## 4. Suggested Kickoff Prompts for a Fresh Agent

### Phase 8.1 — Mechanistic Loop Probe + `DiscoLoop` / `InfiLoop` (`Experiment 22`)
> *"Read `docs/handoffs/MILESTONE8_HANDOFF.md` (Phase 8.1 & §3 Standing Audit Gate) and `docs/BACKLOG.md` (Looped §4–5 & §9.2). Do not edit `docs/tracett_v11_spec.md`. First run the fast zero-training `r = 1..8` mechanistic fixed-point & early-exit probe on `checkpoints/grpo_joint_ab_v3_self_looped_10m.pt`. Then implement `--use-discoloop` (`arXiv:2607.00341`, zero-initializing `alpha = 0` and logging per-loop `|alpha|` magnitudes across `r = 1..R`) and `--use-infiloop` (`arXiv:2610.11570`) in `python/tracett_lm/model/transformer.py` with CPU forward/backward/KV-cache/GRPO-parity unit tests, train matched `7,487`-step SFT checkpoints on `data/joint_ab_v3_self/` sequentially on the RTX 2070 SUPER, evaluate `R ∈ {2, 4, 6, 8, 12}` (`per_loop` Track A / `shared_last` Track B) paired against `sft_joint_ab_v3_self_looped_10m.pt`, save `checkpoints/exp22_looped_v2_arch.json`, automatically sample 5–10 failing traces per benchmark family to cluster root causes (`dup_ban`, `E_TERM`, cross-track bleed, `per_loop` vs. `shared_last` drift, off-by-one `$j`, high-`R` overthinking) and file a structured failure audit in `docs/experiments/22_looped_v2_arch.md` (fixing any kernel/mask/harness bug immediately if it affects Phase 8.2), verify full tests, and commit."*

### Phase 8.2 — `Pass@k` GRPO + PBA & Sound-Elaborator Retrain (`Experiment 23`)
> *"Read `docs/handoffs/MILESTONE8_HANDOFF.md` (Phase 8.2 & §3 Standing Audit Gate), `docs/experiments/22_looped_v2_arch.md`, and `docs/BACKLOG.md` (§9.1). Do not edit `docs/tracett_v11_spec.md`. Implement analytical `Pass@k` group advantage (`arXiv:2508.10751`) and Per-Problem Base Anchoring (`arXiv:2607.20543`) in `python/tracett_lm/train/{rollouts.py,grpo.py}` with CPU unit + on-policy parity tests (`max_diff < 1e-4`), run a matched `180`-step Multi-`BAN` Joint GRPO ablation against standard Sign-Aware GRPO on the winning Phase 8.1 SFT checkpoint under hardened `mask.rs` + sound Lean `TRY` (keeping `ban_blocking=False` during GRPO training so `dup_ban_penalty = 0.12` shapes weights directly), evaluate greedy (`Spec 9` incl. `spec_6_2`, ID/OOD/Lean `105`/Souper `52`) + `Arm B` (`B ∈ {16, 64, 256}`, `per_loop` Track A / `shared_last` Track B) reporting both `ban_blocking=False` and `ban_blocking=True` plus an unmasked (`use_mask=False`) sanity check on `Spec 9 + ID + Souper 52` paired against `exp21b`/`exp21c`, save `checkpoints/exp23_passk_pba_rlvr.json`, automatically sample 5–10 failing traces per benchmark family to cluster root causes (`dup_ban`, `E_TERM`, cross-track bleed, KV drift, off-by-one `$j`, elaborator rejects) and file a structured failure audit in `docs/experiments/23_passk_pba_rlvr.md` (fixing any immediate kernel/mask/harness bugs and feeding remaining data gaps into Phase 8.3), and commit."*

### Phase 8.3 — `v4_self` Cliff Closure, Blind Lockbox, Frozen Oracles, & Optional `3M`/`28M` Scale (`Experiment 24`)
> *"Read `docs/handoffs/MILESTONE8_HANDOFF.md` (Phase 8.3 & §3 Standing Audit Gate) and `docs/BACKLOG.md` (§11.1–11.3, §9.3, §10). Do not edit `docs/tracett_v11_spec.md`. First (Step 0), mine and freeze a strictly blind OOD lockbox (`~150–200` freshly disjoint Souper/LLVM IR peepholes + `~50` untouched Lean 4 `Init`/`Std`/`miniF2F-test` theorems) and register it in `firewall.py` BEFORE writing any new generator (never run `audit.py` or inspect failures on the blind lockbox). Then close the remaining `v11`-native zero-support cliffs (`cross_width_zext_sext_trunc`, deeper `c_let`, 2-arg bit-hacks, shift-sum `EVAL`, `Init.Core.Prop` `Or`/`And`/`Iff` algebra, 0-binder/HO `refl`, nested `IND`, strictly firewalled from all frozen evals including `Souper 520` and the blind lockbox), wire v11's frozen `O_LIA`/`O_RING`/`O_SAT`/`O_SIMP` tokens to `0`-axiom proof-producing certifiers, build `data/joint_ab_v4_self/` (`~80–120M` tokens, strictly zero LLM distillation), train `v4_self` SFT + `Pass@k`/PBA Multi-`BAN` GRPO (plus optional `3M`/`28M` scaling check), evaluate across both the full longitudinal greedy + `Arm B` + `Souper 520` hybrid matrix AND the one-shot Blind OOD Lockbox, save `checkpoints/exp24_v4_self_and_oracles.json`, automatically sample 5–10 failing traces per longitudinal benchmark family (never on the blind lockbox) to cluster root causes and file a structured failure audit in `docs/experiments/24_v4_self_and_oracles.md` (fixing any kernel/mask/oracle bugs immediately before Phase 8.4), and commit."*

### Phase 8.4 — Sudoku-Extreme & Maze-Hard vs. `7M` TRM / InfiLoop (`Experiment 25`)
> *"Read `docs/handoffs/MILESTONE8_HANDOFF.md` (Phase 8.4 & §3 Standing Audit Gate) and `docs/archive/REVIEW_CRITIQUES7.md` (§5). Do not edit `docs/tracett_v11_spec.md`. First profile both full `L0` Sudoku (`(BV <144>)`) / Maze (`(BV <384>)`) `decide` checkers AND incremental partial-consistency (`valid_partial`) `EVAL`/`decide` checks (linear NbE steps `<< 50,000` so dead-end partial guesses trigger mid-search `FAIL → BACK → BAN`), compact `<= 16–24`-token incremental `STEP` payloads (`<= BAN_TOKEN_BUDGET = 64`), and `per_loop` VRAM at `R = 6` on a `~2,000`-token Maze snapshot. Implement `python/tracett_lm/data/puzzles.py` matching TRM's `~1,000`-puzzle (+ augmentations) train split (zero `O_SMT` / classical CSP), train parameter-matched `~7M` upgraded Looped (Phase 8.1/8.2 stack, `ban_blocking=False` during GRPO) vs. `Plain` / `Flat CoT` controls, evaluate strictly under `kv_cache_mode="per_loop"` reporting three strictly separated tiers—(a) oracle-free single-pass `k=1` (zero `BACK`/retries, apples-to-apples vs. `7M` TRM `87.4%`/`85.3%` and `7M` InfiLoop `97.9%`), (b) single-session `3-Zone` (`ban_blocking=False` vs. `True`) vs. `Flat CoT`, and (c) multi-attempt `Arm B`/`Arm D`—save `checkpoints/exp25_puzzles_vs_trm.json`, automatically sample 5–10 failing traces per puzzle benchmark to cluster root causes (`dup_ban`, `E_TERM`, `BAN` context overflow, NbE fuel, KV drift, dead-end recovery failures) and file a structured failure audit in `docs/experiments/25_puzzles_vs_trm.md` (acting immediately on any checker/mask/harness bug), and commit."*
