# TraceTT — Deferred Design Ideas & Future Ablations Backlog

Structured reminders for protocol, model, and ablation ideas that should **not** disturb the frozen v11 Track-A baseline yet, but should be revisited when their trigger conditions are reached.

> **Milestone 5 Implementation Blueprint:** See [`docs/MILESTONE5_HANDOFF.md`](MILESTONE5_HANDOFF.md) for the full agent-ready Track-B (Lean 4 `MetaM` backend) architecture, phased roadmap (`5.0–5.4`), exit gates, and known pitfalls.

---

## 1. Hybrid `WIT` Policies (Recency-Bounded / Ephemeral / On-Demand Counterexamples)

- **Status:** Deferred (keep frozen v11 `WIT` behavior unchanged for now)
- **Trigger to revisit:**
  1. When starting **Milestone 5 (Track B / Lean 4 `MetaM` backend)** where counterexamples / tactic failure diagnostics carry non-redundant edge-case information, **or**
  2. When running deeper multi-failure search (`k_fail >= 4`) on harder OOD Track-A synthesis tasks.
- **Motivation ([Experiment 06](experiments/06_matched_3zone_vs_flat_cot.md) & [Experiment 07](experiments/07_grpo_no_wit_ablation.md)):**
  - In Stage-1 SFT multi-failure depth evals (`k_fail ∈ {0..4}`, Experiment 06), `three_zone_no_wit` beat `three_zone_wit` at `k_fail = 4` (`95.0%` vs. `91.0%` greedy `pass@1`, `0.00%` vs. `0.69%` `E_TERM`, `1.8×` faster) because persisting a ~20-token hex `WIT [...]` inside *every* historical Zone-2 `BAN` tombstone added `+82` high-entropy tokens (`523` vs. `441`).
  - **Experiment 07 (Stage-2 Sign-Aware GRPO `grpo_v3_no_wit` vs. `grpo_v3_ood_curriculum` + Full-Set Tight-CI Pass, `4,080` greedy episodes)** locked in both sides of the tradeoff with exact paired McNemar's tests:
    - **Where `WIT` significantly wins accuracy:** Frozen ID `500` (**`98.4%` vs. `96.6%`**, `b=10, c=1, p = 0.0117`), Disjoint Rung-1 OOD `140` (**`80.0%` vs. `68.6%`**, `b=16, c=0, p = 3.05e-5`; `WIT` RL lift `72.1% → 80.0%`, `p = 0.00098`), and Deep ID `k_fail = 6` **`multi_arg_dag`** (**`62.0%` vs. `42.0%`**, `b=15, c=5, p = 0.0414`). (Full Frozen OOD `180` is a statistical tie: `11.7%` vs. `12.8%`, `p = 0.50`.)
    - **Where `no_wit` significantly wins deep-prefix robustness & efficiency:** Deep ID `k_fail = 4` **`modular_cut`** (**`100.0%` vs. `82.0%`**, `b=0, c=9, p = 0.00391`; overall `96.5%` vs. `91.5%`, `p = 0.0639`, `0.00%` `E_TERM`, `+23%` throughput, `-19%` VRAM), and at `k_fail = 6` **`+40%` higher throughput** (`1.36` vs. `0.97 ep/s`), **`-27%` VRAM** (`1.18` vs. `1.63 GB`), `-101` tokens, `-44%` `E_TERM`, and `92.0%` vs. `82.0%` on `unary_bithack` (`p = 0.180`; overall greedy tie `75.0%` vs. `76.5%`, `p = 0.749`).
  - **Takeaway:** Full-set paired statistics confirm that the cost of `WIT` comes specifically from **unbounded `O(k_fail)` accumulation** of stale witnesses in Zone 2, whereas a fresh counterexample delivers statistically significant accuracy gains. This promotes **Recency-only `WIT` (latest `1` `BAN` in Zone 2)** to the clear #1 candidate for Milestone 5 / deep OOD search.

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

---

## 2. Default Architecture for Milestone 5 (`Plain` vs. `MUDD + XSA`)

- **Recommendation ([Experiment 08](experiments/08_mudd_xsa_ablation.md)):** Start Milestone 5 (Track B / Lean 4 `MetaM`) with **`Plain` (`--no-mudd --no-xsa`, RoPE + QK-Norm + SwiGLU)** paired with **Recency-only `WIT`**.
- **Rationale:** Keeping Zone-2 witness overhead bounded (`O(1)`) keeps inference inside the regime where `Plain` beats `MUDD + XSA` on `val_loss` (`0.0184` vs. `0.0194`), Rung-1 OOD (`78.6%` vs. `72.1%`, `p = 0.0225`), and `k_fail = 4` (`92.0%` vs. `88.5%`), while freeing **`2.7×` training VRAM** (`2.33 GB` vs. `6.28 GB`) and running **`1.6×–2.2×` faster** during KV-cached RL rollouts. Only re-enable **`MUDD + XSA` together** (never `MUDD` without `XSA`, which collapses OOD) if unbounded `3×+` depth extrapolation becomes necessary without recency pruning.
