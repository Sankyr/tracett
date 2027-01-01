# TraceTT — Milestone 8 Pre-Execution Review Critiques (`MILESTONE8_HANDOFF.md`)

> **Context:** External review of `main` post-Milestone 7 (`Experiments 16–21c`, `205` green tests, `docs/REPORT.md`, `docs/handoffs/MILESTONE8_HANDOFF.md`). These 5 items address benchmark-hygiene, RL-masking, architectural, puzzle-fairness, and documentation traps before executing Phases `8.1–8.4`.

---

## 1. Phase 8.3 (`v4_self` Cliff Closure): Lock a Truly Blind Test Set Before Designing `v4_self`

- **Critique:** Although `python/tracett_lm/eval/benchmarks/firewall.py` prevents exact problem contamination, repeatedly running `eval/audit.py` on the same fixed eval suites (`Lean 105`, `Souper 52`, `Souper 520`) across `v1 → v2 → v3 → v4` and hand-authoring synthetic generators for every `0%` sub-family (`cross_width_zext_sext_trunc`, `Init.Core.Prop`, 2-arg Hacker's Delight) constitutes **human-in-the-loop test-set adaptation**. By `v4`, those suites function as longitudinal validation sets rather than unseen tests.
- **Concrete Action (before building `data/joint_ab_v4_self/`):**
  1. Construct and freeze a **strictly blind lockbox** (e.g., `200+` freshly mined Souper `.opt` / LLVM IR peepholes from a disjoint pass/commit + `50–100` untouched Lean 4 `Init`/`Std`/`miniF2F-test` theorems) and register its keys in `firewall.py`.
  2. **Never run `audit.py` or inspect failures on the lockbox** during Phase 8.3 generator design.
  3. Report both the longitudinal suites (`Lean 105`, `Souper 52/520`) **and** the one-shot blind lockbox score as the true zero-leak OOD benchmark in `docs/experiments/24_v4_self_and_oracles.md`.

---

## 2. Phase 8.2 (`Exp 23` `Pass@k` + PBA GRPO): Avoid Offloading `BAN` Avoidance Onto `ban_blocking=True` During RL

- **Critique:** `MILESTONE8_HANDOFF.md` proposes running `180`-step Stage-2 GRPO under the newly hardened `syntax/mask.rs` (including Exact-`BAN` prefix-trie blocking). Because `ban_blocking=True` makes duplicate banned attempts impossible during rollouts, `dup_ban_penalty = 0.12` rarely fires—risking a policy whose weights stop learning to respect Zone-2 `BAN`s natively and silently rely on the trie mask at inference time (undermining `Exp 13b`'s `0/1,149` unmasked mastery).
- **Concrete Adjustment (`python/tracett_lm/train/{rollouts.py,grpo.py}` & `Exp 23`):**
  1. Keep **`ban_blocking=False` during Stage-2 GRPO training** (so `dup_ban_penalty = 0.12` actively shapes the weights to internalize `BAN` avoidance), OR run a quick paired check comparing `ban_blocking=False` vs. `ban_blocking=True` training.
  2. At evaluation time in `Exp 23`, report **both `ban_blocking=False` and `ban_blocking=True`** (plus one unmasked `use_mask=False` sanity check on Spec 9 + ID + Souper `52`) to verify `BAN` avoidance and grammar remain internalized in the weights.

---

## 3. Phase 8.1 (`Exp 22` `DiscoLoop` / `InfiLoop`): Verify Citations & Zero-Initialize `DiscoLoop`'s `alpha` Gate

- **Critique:**
  1. **Citation check:** Several 2026 arXiv IDs in `MILESTONE8_HANDOFF.md` (`arXiv:2607.00341`, `arXiv:2610.11570`, `arXiv:2607.20543`, and especially `arXiv:2611.39694`, whose 5-digit suffix exceeds typical monthly arXiv volumes) should be verified against primary sources before being cited in `docs/REPORT.md` or implemented from memory.
  2. **`DiscoLoop` latent bottleneck risk:** Projecting intermediate loop states $H^{(r)}$ through `w_embed.weight` (`256 × 384`) is very cheap on TraceTT's 252-token vocab, but forces intermediate latent states toward surface-token geometry even during multi-step internal algebra/planning steps that have no single-token counterpart.
- **Concrete Adjustment (`python/tracett_lm/model/transformer.py` & `Exp 22`):**
  1. Verify all cited arXiv IDs and formulas before writing `docs/experiments/22_looped_v2_arch.md` / `23_passk_pba_rlvr.md`.
  2. **Zero-initialize `alpha`** (residual gate starting at `0`) in `--use-discoloop` so it starts identical to the proven baseline and cannot destabilize early SFT.
  3. Log learned `alpha` magnitudes across loop iterations `r = 1..R` in `Exp 22` to confirm whether the model actually uses the discrete re-embedding channel or suppresses it.

---

## 4. Phase 8.4 (`Exp 25` Sudoku-Extreme & Maze-Hard vs. `7M` TRM): Incremental Conflict Checks & Apples-to-Apples Fairness

- **Critique:** Two experimental traps could invalidate the headline comparison against `7M` TRM (`arXiv:2510.04871`):
  1. **End-of-episode-only `decide` check:** If `LEARN L0` only checks a *complete* 81-cell Sudoku board or complete 30×30 Maze path, `decide` cannot trigger mid-search `FAIL → BACK → BAN` pruning after incremental guesses—defeating the purpose of testing deep 3-zone symbolic backtracking.
  2. **Verifier & data-budget asymmetry vs. `7M` TRM:** TRM trains on ~`1,000` puzzles (plus symmetry augmentations) and predicts in a **pure neural forward pass with zero external conflict checker at test time**, whereas TraceTT's `decide` provides a deterministic symbolic conflict oracle during `Arm B`/`Arm D`.
- **Concrete Adjustment (`python/tracett_lm/data/puzzles.py` & `Exp 25`):**
  1. Encode an **incremental partial-consistency check** (e.g., `valid_partial` checking row/col/box duplicates on filled cells or wall/bounds legality on partial path segments via `EVAL`/`decide`) so dead-end branches trigger `FAIL → BACK → BAN` immediately at the contradiction point—while profiling that both partial and full `decide` checks stay `<< MAX_NBE_STEPS = 50,000`.
  2. Match TRM's exact **~`1,000`-puzzle (+ augmentations)** training split and report three strictly separated test metrics:
     - **(a) Single-pass greedy `k = 1` with zero `BACK`/verifier retries** (strictly apples-to-apples with TRM's oracle-free forward pass),
     - **(b) Single-session `3-Zone` with `decide` conflict feedback** (`ban_blocking=False` vs. `ban_blocking=True` vs. `Flat CoT`),
     - **(c) Multi-attempt `Arm B` / `Arm D`** at matched step/wall-clock budgets.

---

## 5. Quick Repo Hygiene Fixes (`README.md` & `docs/figures/`)

- **Reconcile `README.md` Takeaways #6–#7 with the Flagship Table:**
  - The Flagship Table reports the newer post-21b/21c numbers (`93.3%` = `168/180` Track-A OOD Arm B, `57.7%` = `29–30/52` Souper, `76.2%` = `80/105` Lean `105` = `+9` above Classical BFS, `238/520 = 45.8%` `per_loop` Souper `520` Hybrid).
  - Core Scientific Takeaways #6 and #7 right below still cite the older pre-21b/21c numbers (`90.0%` = `162/180`, `53.8%` = `28/52`, `65.7%` = `69/105` "tying Classical Rule BFS `71/105`", and `218/520 = 41.9%`). Align both to the post-21b/21c numbers (or clearly label pre- vs. post-21b/21c).
- **Add Milestone 7 SVGs to `experiments/make_figures.py` & `docs/figures/`:**
  - `docs/figures/` currently stops at Milestone 6 (`exp05..exp15`). Add 2–3 Milestone 7 figures (e.g., `fig7_external_pareto_classical_vs_llm.svg` comparing `10.87M` Looped vs. Classical BFS/OE vs. `Qwen3.5-9B`, `fig8_kv_cache_asymmetry_and_flywheel.svg` showing `per_loop` vs. `shared_last` and `v1 → v2 → v3_self`) and update Quickstart #5 in `README.md`.

---

## Quick Integration Checklist

| Phase | Action Item | Primary File(s) |
| :---: | :--- | :--- |
| **Pre-8.1** | Align `README.md` Takeaways #6–#7 with post-21b/21c table; add M7 SVGs | `README.md`, `experiments/make_figures.py` |
| **8.1** | Verify 2026 arXiv IDs; zero-init `DiscoLoop` `alpha` and log per-loop `alpha` norms | `python/tracett_lm/model/transformer.py`, `experiments/exp22_looped_v2_arch.py` |
| **8.2** | Keep `ban_blocking=False` in GRPO training; eval both `False`/`True` + unmasked check | `python/tracett_lm/train/grpo.py`, `experiments/exp23_passk_pba_rlvr.py` |
| **8.3** | Freeze a brand-new blind Souper + Lean lockbox *before* designing `v4_self` generators | `python/tracett_lm/eval/benchmarks/firewall.py`, `experiments/exp24_v4_self_and_oracles.py` |
| **8.4** | Add partial-board/path `decide` check; match TRM's `~1K` puzzles + report oracle-free `k=1` | `python/tracett_lm/data/puzzles.py`, `experiments/exp25_puzzles_vs_trm.py` |