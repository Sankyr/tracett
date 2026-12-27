# TraceTT — Deferred Design Ideas & Future Ablations Backlog

Structured reminders for protocol, model, and ablation ideas that should **not** disturb the frozen v11 Track-A baseline yet, but should be revisited when their trigger conditions are reached.

---

## 1. Hybrid `WIT` Policies (Recency-Bounded / Ephemeral / On-Demand Counterexamples)

- **Status:** Deferred (keep frozen v11 `WIT` behavior unchanged for now)
- **Trigger to revisit:**
  1. When starting **Milestone 5 (Track B / Lean 4 `MetaM` backend)** where counterexamples / tactic failure diagnostics carry non-redundant edge-case information, **or**
  2. When running deeper multi-failure search (`k_fail >= 4`) on harder OOD Track-A synthesis tasks.
- **Motivation ([Experiment 06](experiments/06_matched_3zone_vs_flat_cot.md)):**
  - In matched-training multi-failure depth evals (`k_fail ∈ {0..4}`), `three_zone_no_wit` beat `three_zone_wit` at `k_fail = 4` (`95.0%` vs. `91.0%` greedy `pass@1`, `0.00%` vs. `0.69%` `E_TERM`, `2.0×` faster) because persisting a ~20-token hex `WIT [...]` inside *every* historical Zone-2 `BAN` tombstone added `+82` high-entropy tokens (`523` vs. `441`).
  - However, Track A's bitvector `L0` specs are short and almost fully solvable in 1 shot (`97–98%`), so stripping `WIT` completely risks throwing away valuable diagnostic signal on harder OOD / Track-B problems.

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
