# TraceTT — Milestone 9 Placeholder (`TraceTT v12` Spec, Protocol Ergonomics, & Beyond-`v11` Expressiveness)

> **Status:** **Placeholder / Future Spec Track** — Do **not** begin Milestone 9 until **Milestone 8** ([`MILESTONE8_HANDOFF.md`](MILESTONE8_HANDOFF.md)) has saturated the frozen [`docs/tracett_v11_spec.md`](../tracett_v11_spec.md) ceiling.
>
> **Core Rule:** Never mutate frozen `docs/tracett_v11_spec.md` in place. Milestone 9 will author a new versioned specification (`docs/tracett_v12_spec.md`) while keeping `v11` benchmarks, checkpoints, and spec artifacts cleanly reproducible.

---

## Scope Preview (Synthesized from [`docs/BACKLOG.md`](../BACKLOG.md) §12 & §13)

### Track 9A — Protocol, Context, Indexing, & Mask Ergonomics (Solving `v11` Empirical Pain Points)
1. **Type-Only Zone-1/2 `LEMMA` Headers (`LEARN_SIG` / Proof-Elided Verified Imports):** Elide raw `80–150`-token proof bodies from model snapshots once kernel-verified, fixing Exp 20's `63 → 23/105` unconditional Zone-1 lemma-bloat cliff while preserving strict `0`-axiom soundness.
2. **Canonical `WitPolicy::Latest(1)` & Delta Context Rendering:** Codify recency-bounded witnesses and render full local contexts only on the focused goal in Zone 3.
3. **Unified Binder Indexing & Wider Direct Address Tables:** Reduce friction between `^k`, `$j`, and `c_var Nk` and widen `?h`/`$j` direct tables beyond `0..15`.
4. **Normative Semantic Mask Invariants:** Formally codify Exp 15b + Exp 21b invariants (active-mark `BACK`, backend-aware opcode gating, width-bounded BV hex caps, position-0 dead-end guards, Exact-`BAN` prefix-trie blocking, and type-aware `IND` gating) inside `v12`.
5. **Multi-Binder `INTROS` & Tactic-Proved `LEMMA` Subgoals:** Eliminate 6–10-turn `INTRO` peeling overhead and replace one-shot raw `LEARN` term synthesis with interactive tactic-proved helper lemmas.
6. **Weighted Hardware / LLVM Cost Tables & General Track-B MDL `cost` Judgment:** Replace uniform `cost = 1` per `c_op` on Track A and introduce general term-size/MDL bounds on Track B (enabling compression-constrained synthesis domains).

### Track 9B — Beyond-`v11` Language & Real-World Compiler/Math Expressiveness
1. **Track-A `Code` `v2`:** Structured bounded loops (`c_for`), IEEE-754 floating-point (`FP32`/`FP64` via `QF_FP`), heap/array `load`/`store` (`QF_ABV`), `BV`↔`Nat`/`Int` casts, and LLVM `nsw`/`nuw`/`poison` semantics (`BACKLOG §12.1`).
2. **Track-B Core Language `v2`:** Native user-defined inductive data types (`DATA`/`ctor`), length-indexed `Vec A n`, guarded general recursion, and external Lean 4 `Std`/Mathlib premise retrieval + `Real`/`Complex` analysis targets.
