# TraceTT — Deferred Design Ideas & Future Ablations Backlog

Structured reminders for protocol, model, and ablation ideas that should **not** disturb the frozen v11 Track-A baseline yet, but should be revisited when their trigger conditions are reached.

---

## 1. Hybrid `WIT` Policies (Recency-Bounded / Ephemeral / On-Demand Counterexamples)

- **Status:** Deferred (keep frozen v11 `WIT` behavior unchanged for now)
- **Trigger to revisit:**
  1. When starting **Milestone 5 (Track B / Lean 4 `MetaM` backend)** where counterexamples / tactic failure diagnostics carry non-redundant edge-case information, **or**
  2. When running deeper multi-failure search (`k_fail >= 4`) on harder OOD Track-A synthesis tasks.
- **Motivation ([Experiment 06](experiments/06_matched_3zone_vs_flat_cot.md) & [Experiment 07](experiments/07_grpo_no_wit_ablation.md)):**
  - In Stage-1 SFT multi-failure depth evals (`k_fail ∈ {0..4}`, Experiment 06), `three_zone_no_wit` beat `three_zone_wit` at `k_fail = 4` (`95.0%` vs. `91.0%` greedy `pass@1`, `0.00%` vs. `0.69%` `E_TERM`, `1.8×` faster) because persisting a ~20-token hex `WIT [...]` inside *every* historical Zone-2 `BAN` tombstone added `+82` high-entropy tokens (`523` vs. `441`).
  - **Experiment 07 (Stage-2 Sign-Aware GRPO `grpo_v3_no_wit` vs. `grpo_v3_ood_curriculum` across unsaturated OOD & `k_fail ∈ {3..6}`)** directly validated why a *hybrid* policy beats either extreme:
    - **`no_wit` won deep-failure scaling & RL syntax stability:** held **`0.00%` greedy `E_TERM` through `k_fail = 6`** (vs. `1.22%` / `1.60%` with `WIT`), beat `WIT` by **`+4.0%` `pass@4`** overall (`85.0%` vs. `81.0%`, and **`+12.5%`** on `unary_bithack`: `97.5%` vs. `85.0%`), saved `-102` tokens, `-14%` wall-clock, and `-16%–23%` VRAM, cut RL `E_TERM` by `-95.5%` (`269 → 12`), unlocked `+72%` more live RL recoveries (`43` vs. `25`), and hit the best Frozen OOD 60 score (`11.7%` greedy & `pass@4`).
    - **`WIT` still paid off on compositional disambiguation & multi-input DAGs:** drove a `+14.2%` greedy Rung-1 OOD RL lift (`67.9% → 82.1%`, `r1_bor_bor_mul_pow2`: `25% → 100%`), held `75%` vs. `50%` on forced `ood_bithack_mask_compose`, hit `100.0%` at `k_fail = 3`, and beat `no_wit` on **`multi_arg_dag` by `+24%` `pass@4` at `k_fail = 5` (`92%` vs. `68%`) and `+8%` at `k_fail = 6` (`64%` vs. `56%`)**.
  - **Takeaway:** The cost of `WIT` comes specifically from **unbounded `O(k_fail)` accumulation** of stale witnesses in Zone 2, whereas a fresh counterexample genuinely aids disambiguation. This promotes **Recency-only `WIT` (latest `1` `BAN` in Zone 2)** to the clear #1 candidate for Milestone 5 / deep OOD search.

### Candidate Hybrid Designs to Ablate

1. **Recency-only `WIT` in Zone 2 *(Recommended first ablation)***
   - Keep `WIT [...]` on **only the most recent `1` (or `2`) `BAN` tombstone(s)** in Zone 2, and strip `WIT` from older `BAN`s as new failures accumulate.
   - **Pros:** Bounds witness context overhead to `O(1)` (~20 tokens total regardless of `k_fail`) instead of `O(k_fail)`; preserves the freshest counterexample right after `BACK`; requires **zero new vocab tokens**, **zero extra turns**, and only a small formatting policy in [`crates/tracett-core/src/machine.rs`](../crates/tracett-core/src/machine.rs).

2. **Ephemeral Zone-3 `WIT` (show on `FAIL`, omit from `BAN`)**
   - `O_FUZZ` / `O_SMT` still emit `FAIL ... WIT [...]` in Zone 3 while the candidate is live (so the model can inspect it or run `EVAL` on it before rolling back), then `BACK` records only the compact `BAN @k := <expr> FAIL <err>` in Zone 2.
   - **Tradeoff:** Zero witness tokens in Zone 2, but once `BACK` truncates Zone 3, the counterexample is no longer visible while generating the replacement attempt.

3. **Model-requested / on-demand `WIT`**
   - **Live candidate (already possible in v11, zero spec changes):** `CALL _ := O_FUZZ ?h` is already a model-invoked oracle call (and `EVAL (L0 <val>)` lets the model probe specific inputs). If `O_SMT` / `BAN` omitted `WIT` by default, the model could still invoke `O_FUZZ` selectively when it wants a failing witness before `BACK`.
   - **Past `BAN` (v2 extension):** Requesting a witness for an already-banned candidate would use one of the 4 spare vocab IDs (`252..255`).
   - **Tradeoff vs. Option 1:** Adds an extra generation + kernel round-trip turn and an RL credit-assignment decision (learning *when* asking for a witness is worth spending a turn), whereas recency-only `WIT` delivers the context savings automatically at zero turn cost.

### Planned Comparison Matrix (when triggered)
Compare matched-training models across `k_fail ∈ {0..4+}`:
- Full `WIT` (current v11 default)
- `no_wit` (compact `BAN` only)
- **Recency-only `WIT` (latest `1` `BAN` in Zone 2)**
- *(Optional)* Ephemeral Zone-3 `WIT`
