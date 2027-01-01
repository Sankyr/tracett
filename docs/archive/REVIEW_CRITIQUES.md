# TraceTT — External Review Critiques & Action Items (Post-Experiment 12)

> **Context:** Follow-up audit of `main` through Milestone 6 Phase 6.1 (`checkpoints/grpo_joint_ab_plain_12l_256d.pt`, Experiments 01–12). These 4 items address the sharpest objections a critical ML/PL reviewer will raise and integrate cleanly into Phases 6.2–6.4.

---

## 1. Control Experiment for the `+36.6%` Track A → Lean `Init` 30 Transfer Jump (`Exp 11`)

- **Critique:** In Experiment 11, co-training Track A + Track B jumped Real Lean 4 `Init` 30 greedy `pass@1` from **`46.7%` (`14/30`) → `83.3%` (`25/30`, `p = 0.00342`)** with zero RL and zero oracle axioms. Because `sft_joint_ab` trained for more total optimizer steps (`3,920` steps on `data/joint_ab_v1/` with `track_b_weight_scale = 2.5`) and experienced cross-domain gradient noise/regularization compared to the Track-B-only specialist (`sft_track_b_plain_12l_256d.pt`), a reviewer could argue the gain is an **optimization/regularization artifact** rather than genuine cross-domain symbolic transfer.
- **Concrete Check (~20–35 min on RTX 2070 SUPER):**
  1. Train a **step-matched Track-B-only control** (`checkpoints/sft_track_b_plain_stepmatched.pt`) on `data/track_b_v1/` matching `sft_joint_ab`'s exact total optimizer steps (`3,920`) and LR schedule (plus optionally a second matched run with slightly higher weight decay / dropout as a pure regularization control).
  2. Evaluate head-to-head on `Real Lean 4 Init 30`, `Track-B Frozen ID 500`, and `Track-B Frozen OOD 180` with 95% Wilson CIs and exact paired McNemar's tests against both `sft_track_b_plain` and `sft_joint_ab`.
- **Interpretation:**
  - If the step-matched Track-B-only control stays near `~47%–55%` on Lean `Init` 30 while `sft_joint_ab` hits `83.3%`, cross-domain symbolic transfer is **causally confirmed**.
  - If the step-matched control jumps close to `~80%`, the Track-B specialist was simply under-trained/under-regularized—a super useful finding for both baselines and Phase 6.4 scaling.

---

## 2. Unmasked-Decoding Sanity Check (Separating Weight Mastery from `mask.rs`)

- **Critique:** Across Experiments 01–12, `0.00% E_TERM` is reported under the ~120-LoC LL(2) + scope/arity logit mask (`crates/tracett-core/src/mask.rs`), which guarantees syntactic and scope legality by construction. Without an unmasked reference point, a reviewer cannot tell how much of the grammar, canonical literals, and De Bruijn `^k`/`$j` scoping the 9.71M weights actually internalized vs. relied on the mask to enforce.
- **Concrete Check (~2–5 min eval-only on RTX 2070 SUPER):**
  1. Add a `--no-mask` flag (or eval arm) to `eval_bench.py` / `eval_phase61.py` that disables `session.logit_mask(...)` (blocking only spare tokens `252..255` and `<PAD>`/`<BOS>` if needed, or fully raw 256-way argmax).
  2. Run a single greedy (`k=1, T=0.0`) unmasked pass of `checkpoints/grpo_joint_ab_plain_12l_256d.pt` on:
     - All **9 Spec Worked Examples (`6.1`–`6.9`)**,
     - **Track-A Frozen ID `500`** & **Rung-1 `140`**,
     - **Track-B Frozen ID `500`** & **Real Lean 4 `Init` 30**.
  3. Report **Masked vs. Unmasked `pass@1` and `E_TERM` rate** side-by-side in `docs/REPORT.md`.
- **Interpretation:** Low unmasked `E_TERM` (`< 1%–3%`) and near-parity `pass@1` prove the 9.71M model genuinely learned the 252-token grammar and De Bruijn indexing in its weights, with `mask.rs` acting as a safety rail rather than a crutch.

---

## 3. Closing the Template-OOD & Track-B Forced-Failure Gaps (Phases 6.2 & 6.3)

- **Critique:** Three empirical gaps remain in Experiment 12:
  1. **Bimodal OOD template generalization:** Frozen OOD `180` sits at `17.8%` (Track A) and `43.3%` (Track B), with sharp `30/30` vs. `0/30` splits across templates (`r1_div_pow2_add_add_fold`, `ood_double_unfold_nat`).
  2. **Track-B `reach_k4` regression (`89%` specialist → `61%` Joint SFT / Joint GRPO):** In Experiment 12, `ff_seeded = 0` on all 30 Lean GRPO steps because `--forced-fail-prob 0.15` only matched `L0`/`reach_invariants` prefixes and missed unwrapped R1/R2 `Nat`/`List`/`prop_logic` templates.
  3. **External benchmark breadth & `LEARN` lemma invention:** `Lean Init 30` is strong (`80%–83%`), but reviewers will check structural overlap with `datagen_track_b.py`. True mid-branch `LEARN` lemma invention and unmodified external targets (LLVM/Souper + `100+` Lean `Init`/`miniF2F`) are not yet measured.
- **Concrete Actions (aligned with `docs/MILESTONE6_HANDOFF.md`):**
  1. **Phase 6.2 (`search.py`):** Measure `Best-of-N` vs. cross-attempt `BAN` escalation (`wit_policy="latest_1"`) vs. log-prob Best-First Tree Search at matched kernel-step budgets (`B ∈ {16, 64, 256}`) on Track-A OOD `180`, Track-B OOD `180`, and Lean `Init` 30.
  2. **Fix Track-B forced-failure seeding (`grpo.py`):** Extend `_build_forced_failure_prefix` to unwrapped `Nat`/`List`/`prop_logic` templates (e.g., premature `IND`/`RW` → `FAIL` → `BACK`) and verify `ff_seeded > 0` on Lean steps + recovery of `reach_k4` (`61% → >= 85%`) in the next Joint GRPO run.
  3. **Phase 6.3 (External Transfer + `LEARN`):** Prioritize unmodified external benchmarks (**`50+` LLVM InstCombine / Souper BV targets** + **`100+` Lean 4 `Init`/`miniF2F` theorems**) and autonomous mid-branch **`LEARN L1`** lemma invention (`Nat.add_comm`, `List.reverse_reverse`), keeping the strict zero-axiom audit on all pure-kernel proofs.

---

## 4. Minor Repository & Documentation Polish (Pre-Release / Phase 6.4)

- **Fix hardcoded local path:** In `docs/MILESTONE6_HANDOFF.md` (Section 3, Phase 6.4), replace `[README.md](file:///home/samek/projects/TraceTT/README.md)` with a repo-relative link `[README.md](../README.md)`.
- **Split top-level `README.md` for scannability (Phase 6.4):** `README.md` (~71 KB) is a great deep walkthrough for implementers, but buries the headline experimental results. When Phase 6.4 wraps, move the detailed codebase walkthrough to `docs/ARCHITECTURE.md` and make the root `README.md` a crisp 1–2 page overview featuring:
  1. The 1-paragraph thesis & 252-token 3-zone protocol diagram,
  2. The flagship **9.71M Joint A+B** headline results table + 2–3 key plots (`3-Zone vs. Flat CoT`, `latest_1 WIT`, `Cross-Domain Transfer` / `Test-Time Scaling`),
  3. Quickstart commands + links to `docs/REPORT.md`, `docs/ARCHITECTURE.md`, and `docs/tracett_v11_spec.md`.

---

## Suggested Execution Order

1. **Item 2 (Unmasked eval):** ~5 min — immediate signal, zero training cost.
2. **Item 1 (Step-matched Track-B control):** ~25 min — locks down (or clarifies) the headline `+36.6%` transfer claim before running Phase 6.4 scaling.
3. **Item 3 (Phase 6.2 search → Track-B `ff_seeded` fix → Phase 6.3 Souper/100+ Lean/`LEARN`):** Core Milestone 6 research deliverables.
4. **Item 4 (Link fix & README split):** Quick polish alongside `docs/REPORT.md` in Phase 6.4.