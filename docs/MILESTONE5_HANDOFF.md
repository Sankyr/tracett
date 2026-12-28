# TraceTT — Milestone 5 Implementation Handoff (Track B: Lean 4 `MetaM` Backend)

> **Purpose:** Self-contained engineering blueprint so an agent (or developer) can pick up **Milestone 5 (Track B: Dependent-Type Theorem Proving)** cleanly after Track A (Milestones 0–4 + Experiments 01–08) without re-deriving architectural decisions, empirical lessons, or spec subtleties.
>
> **Authoritative Frozen Spec:** [`docs/tracett_v11_spec.md`](tracett_v11_spec.md) — **do NOT iterate to v12**. All 252 tokens, LL(2) grammar rules, 3-zone semantics, and Track-B Worked Examples (`6.2`, `6.3`, `6.6`, `6.7`, `6.9`) are already frozen there.

---

## 1. Track-A Baseline & Empirical Decisions Already Settled (Do Not Re-Litigate)

Milestones 0–4 (`docs/experiments/01`–`08`) validated the core TraceTT thesis on the local **RTX 2070 SUPER (8 GB VRAM, WSL2 Ubuntu 26.04)** and locked in four engineering decisions that directly govern Milestone 5:

1. **Default Model Architecture (`Experiment 08`):** Start Milestone 5 with **`Plain` (`12l_256d`, `--no-mudd --no-xsa`, `9,706,496` params: RoPE + QK-Norm + SwiGLU + tied 256-token embeddings)**.
   - Beats `MUDD + XSA` on `val_loss` (`0.0184` vs. `0.0194`), zero-shot OOD (`78.6%` vs. `72.1%`, `p = 0.0225`), training speed (`1.62×` faster), training VRAM (**`2.33 GB`** vs. `6.28 GB`, freeing ~4 GB for longer `2048`-token Track-B proof traces), and KV-cached rollout speed (**`1.6×–2.2×` faster**, directly doubling GRPO throughput).
   - **Never enable `MUDD` without `XSA` (`--no-xsa`)** — it severely overfits ID (`99.0%`) and collapses OOD (`40.7%` Rung-1, `3.9%` Frozen OOD). Only re-enable `MUDD + XSA` *together* if unbounded `3×+` depth extrapolation without recency pruning is later required.
2. **Default Context & Witness Policy (`Experiments 06 & 07`, [`docs/BACKLOG.md`](BACKLOG.md)):**
   - 3-Zone truncation beats matched-training Flat CoT cleanly past training depth (`+8%–12%` at `k_fail = 4`, `3.25×` faster, `2.57×` less VRAM).
   - Fresh `WIT` counterexamples provide statistically significant accuracy gains (`p = 0.0117` ID `500`, `p = 3.05e-5` Rung-1 `140`, `p = 0.0414` deep `multi_arg_dag`), while *accumulating* stale `WIT`s across `k_fail >= 4` degrades long-prefix families (`modular_cut` `p = 0.00391`) and throughput (`-40%`).
   - **Action for Milestone 5:** Add a configurable **Recency-Bounded `WIT`** policy in `crates/tracett-core/src/machine.rs` (`all` | `latest(k)` | `none`), defaulting to `latest(1)` for Track-B ablations (`all` vs. `latest(1)` vs. `none`).
3. **Training & RL Recipes (`Experiments 02–07`):**
   - **Stage-1 SFT:** `FastMuon` + `AdamW` + WSD schedule, mutation-boundary prefix-deduplicated loss masking (`rolled_back_weight = 0.0`), `block_size = 2048` (affordable with `Plain`'s `2.33 GB` VRAM!).
   - **Stage-2 RLVR:** Sign-Aware Rollback GRPO (`--rollback-mode sign_aware`), Schulman k3 KL (`kl_beta = 0.015`), entropy bonus (`entropy_coef = 0.005`), mixed-temperature group ladder (`--rollout-temps 0.9,1.25`), post-`BAN` temperature floor (`--post-ban-temp 1.3`, `top_p = 0.98`), and 3-rung `GradualOODCurriculum`.
4. **Hardware & Sandbox Conventions:**
   - Run GPU training/eval strictly **sequentially** on the single 8 GB RTX 2070 SUPER; keep unit tests CPU-only (`CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -v`).
   - Always pass `TRITON_CACHE_DIR=/tmp/triton_cache TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_cache` when using `--compile`.

---

## 2. Core System Architecture: Rust Outer Shell + Warm Lean 4 `MetaM` Worker Pool

**Critical design rule:** Do **NOT** re-implement tokenization, LL(2) parsing, canonical printing, 3-zone `BACK`/`BAN`/`WIT` management, or the 256-token logit mask inside Lean 4. Keep `crates/tracett-core` as the fast outer shell and delegate only typechecking/tactic execution/proof-state transitions to a pool of persistent Lean 4 `MetaM` workers:

```text
Python (9.7M Plain LM · datagen.py · sft.py · grpo.py · fullset_eval.py · workbench.py)
   │  PyO3 (`tracett_core.Session(backend="lean")`, zero per-token IPC!)
   ▼
Rust Outer Shell (`crates/tracett-core`):
  • Frozen 252-token vocab (`vocab.rs`), LL(2) parser (`parser.rs`), canonical printer + `cap(64)` (`printer.rs`)
  • Shared 3-Zone Transactional Machine (`machine.rs`): Zone 1 / 2 / 3, stack marks,
    root-emptying `BAN` placement, `compact()`, Recency-Bounded `WIT`, consecutive non-mutating cap (8)
  • 256-token LL(2) + scope/arity Logit Mask (`mask.rs`, ~1 μs per generated token!)
  • `KernelBackend` trait:
      ├── TrackANative (existing Rust Track-A kernel — untouched!)
      └── LeanWorkerPool (4–8 warm `lake exe tracett-lean` processes over length-prefixed JSON/sexp stdio)
   │  1 RPC per complete command line (NOT per token!)
   ▼
Lean 4 `MetaM` Worker (`lean/TraceTTBackend/`):
  • Closed `TraceTT.Prelude` defining exact v11 semantics (no arbitrary Lean syntax leaks)
  • Per-session state: `MVarId` map (`?0..?h`), monotonic `Array FVarId` (`$0..$k`),
    `@0..@k` local defs, `L0..Lk` closed defs, `Array Meta.SavedState` (O(1) rollback on `BACK`)
  • Executes `GOAL`, `LEARN`, `STEP`, `TRY`, `INTRO`, `IND`, `RW`, `UNFOLD`, `EVAL`, `CALL`, `QED`
  • Translates open `MVarId`s back to canonical v11 `SurfaceTerm` / `GoalItem`s
```

### Why This Split Works
- **Per-token logit masking stays ~1 μs in Rust** (no round-trip to Lean for every byte).
- **100% Python API compatibility:** `Session.step_tokens`, `Session.snapshot_tokens`, `Session.logit_mask`, `Session.focus`, `Session.succeeded` remain identical across Track A and Track B.
- **Zero-bug CIC kernel soundness:** `QED` invokes Lean's real kernel typechecker (`no sorry`, genuine universe & positivity checks) without writing a 10K-LoC CIC kernel + LRAT checker in Rust.
- **Amortized startup cost:** Keeping 4–8 persistent `lake exe tracett-lean` worker processes alive eliminates the ~1–2s Lean cold-start overhead and supports batched GRPO rollouts concurrently across episodes.

---

## 3. Proposed Workspace Additions

```text
TraceTT/
├── lean/
│   ├── lean-toolchain                  # Pinned Lean 4.x release (via elan)
│   ├── lakefile.lean                   # Builds TraceTT.Prelude + `tracett-lean` executable
│   └── TraceTT/
│       ├── Prelude.lean                # Closed v11 stdlib with exact Section 4.7/4.8 semantics
│       ├── Ast.lean                    # Mirror of v11 SurfaceTerm / Cmd / Reply JSON codec
│       ├── Codec.lean                  # Bidirectional v11 SurfaceTerm ↔ Lean Expr (total on Prelude)
│       ├── Tactics.lean                # INTRO, IND (incl. Eq noConfusion/injection), RW, UNFOLD
│       ├── Oracles.lean                # decide, O_SMT / O_LIA / O_SIMP / O_FUZZ + WIT extraction
│       └── Server.lean                 # Persistent multi-session stdio RPC loop + Meta.SavedState stack
├── crates/
│   └── tracett-core/
│       ├── src/
│       │   ├── backend.rs              # `KernelBackend` trait + `LeanWorkerPool` client
│       │   ├── machine.rs              # Refactored to delegate kernel ops to `KernelBackend` + `recency_wit`
│       │   └── mask.rs                 # Track-B mode enabling INTRO/IND/RW/UNFOLD/List/Or/Reach/Inv
│       └── tests/
│           └── milestone5_track_b.rs   # Replays Spec Examples 6.2, 6.3, 6.6, 6.7, 6.9 + soundness tests
├── python/
│   └── tracett_lm/
│       └── datagen_track_b.py          # Procedural Prop / Nat / List / Reach-Inv problem & trace generator
└── tests/
    └── worked_examples/
        └── test_track_b_py.py          # PyO3 replay + logit_mask verification for Examples 6.2/6.3/6.6/6.7/6.9
```

---

## 4. Phased Implementation Plan & Exit Gates

### Phase 5.0 — Lean 4 Toolchain & Closed `TraceTT.Prelude`
**Goal:** Establish reproducible Lean 4 builds and a closed, semantically exact v11 prelude.

1. Install `elan` and pin a single Lean 4.x toolchain in `lean/lean-toolchain` (check whether `lean`/`elan` is installed; avoid pulling huge Mathlib dependencies—use pure Lean 4 core + `Init`/`Std` so startup is `< 1s` and RAM per worker stays `< 250 MB`!).
2. Implement `lean/TraceTT/Prelude.lean` matching Spec Sections 4.6–4.8 verbatim:
   - **Types & Logic:** `Prop`, `Type u` (levels `0..14`), `And`, `Or`, `Not`, `Iff`, `False` (`Bot`), `True` (`Top`), `Unit`, `Bool`, `PSigma`/`Sigma` (`sig`), `Exists` (`ex`), `Eq`, classical `dne` (`Classical.byContradiction`).
   - **Numbers (`Nat`, `Int`, `BV w`):**
     * Exact v11 `Nat` left-constructor ι-reduction rules (`add N0 y ≡ y`, `add (succ x) y ≡ succ (add x y)`, `sub`, `mul`, `ltb`, `leb`, `eqb`) — **CRITICAL WATCHOUT:** Lean's built-in `Nat.add` recurses on the *second* argument (`a + 0 = a`, `a + succ b = succ (a + b)`), whereas **TraceTT v11 Section 4.7 recurses on the *first* argument (`add N0 y ≡ y`, `add (succ x) y ≡ succ (add x y)`)**! Look at **Example 6.6**: `(Eq _ (add (succ $1) N0) (succ $1))` reduces by ι to `(Eq _ (succ (add $1 N0)) (succ $1))` so `RW $2` (`$2 : add $1 N0 = $1`) produces `(Eq _ (succ $1) (succ $1))`! Therefore, define `TraceTT.natAdd`, `TraceTT.natSub`, `TraceTT.natMul`, `TraceTT.intDiv` (Euclidean, `div x 0 = 0`), `TraceTT.bvDiv` (`div x 0 = 0`), `TraceTT.bvShl/Lshr/Ashr` (`k >= w` guarded) explicitly in `TraceTT.Prelude`!
   - **Collections (`List A`):** `nil`, `cons`, `len`, `concat` (recursing on 1st arg, matching Ex. 6.9!), `get`, `set`, `map`, `fold`, `zip`, `slice`, `eqb`.
   - **State Space (Example 6.3):**
     ```lean
     abbrev StepRel (S : Type u) := S → S → Prop
     -- Exact impredicative/inductive Reach eliminator matching Example 6.3:
     -- TRY ?2 := ($1 (lam Int (Le (int N0) ^0)) ?3 ?4)
     def Reach {S : Type u} (R : StepRel S) (s0 s : S) : Prop :=
       ∀ (P : S → Prop), P s0 → (∀ a b, P a → R a b → P b) → P s
     def Inv {S : Type u} (R : StepRel S) (s0 : S) (P : S → Prop) : Prop :=
       ∀ s, Reach R s0 s → P s
     ```
     *(Notice how defining `Reach` as its exact impredicative Church encoding makes `TRY ?2 := ($1 (lam Int (Le (int N0) ^0)) ?3 ?4)` in Example 6.3 typecheck directly with ZERO special-case tactic glue!)*

**Exit Gate 5.0:** `lake build` succeeds cleanly in `< 5s`; unit theorems inside `Prelude.lean` verify `natAdd (succ x) y = succ (natAdd x y)` by `rfl` and Example 6.3's `Reach` application by `rfl`.

---

### Phase 5.1 — Persistent `MetaM` Server, Codec, & Vertical Slice on Example 6.6
**Goal:** De-risk the entire `Python → Rust → Lean MetaM → QED` loop on **one** complete Track-B example (**Example 6.6**: `Nat` induction + `RW` `FAIL E_UNIF` → `BACK` → `UNFOLD` → `QED`) before implementing all remaining tactics.

1. **RPC Protocol (`Server.lean` ↔ `backend.rs`):**
   - Length-prefixed JSON lines over stdin/stdout (1 command → 1 structured reply).
   - Commands: `new_session`, `drop_session`, `step { session_id, cmd_ast, save_mark }`, `rollback { session_id, mark_id }`, `check_qed { session_id }`.
   - Maintain a `HashMap SessionId SessionState` storing:
     * `env` / closed `L0..Lk` declarations (`Name`s added via `addDecl` or local `let`s in root context),
     * `holes : RBMap Nat MVarId`, `focus : Option Nat`, `nextHole : Nat`,
     * `fvarLevels : Array FVarId` (monotonic `$0..$k` mapping; **never shift** existing `$j` indices on `INTRO`/`IND`/`UNFOLD`!),
     * `slots : RBMap Nat (FVarId × Bool)` (`@k` transparent vs. opaque),
     * `savedStates : RBMap Nat (Meta.SavedState × SessionMeta)` for O(1) rollback on `BACK`.
2. **Bidirectional Codec (`Codec.lean`):**
   - `surfaceToExpr (ctx : SessionCtx) (t : SurfaceTerm) (expected? : Option Expr) : MetaM Expr`
     * Translates `^k` (local `bvar`), `$j` (`fvarLevels[j]`), `@k`, `Lk`, `_` (fresh `mkFreshExprMVar` only in spec-allowed positions: `Eq`/`Eqv`/`Reach`/`Inv`/`nil`/`absurd`), `?h` (fresh linear monotonic `MVarId` in `TRY`/`STEP` cut), and `->` (non-binding `forallE` shifting inner `^k` cleanly).
   - `exprToSurface (ctx : SessionCtx) (e : Expr) : MetaM SurfaceTerm`
     * Prints canonical v11 forms (`N0..N15` vs. `<HexPos>`, `BV8/16/32/64`, `(int n)` / `(int <-k>)`, `->` when `^0` is not free in codomain, `_` in inferable `Eq`/`Eqv`/`Reach`/`Inv` type slots per Spec Section 4.3).
   - **Critical `->` / `^k` rule (Example 6.2):** Verify that `INTRO` replaces only the outermost binder with `$d` without shifting inner `^k` indices (matching Lean's `Expr.instantiate1`).
3. **4 Track-B Tactics (`Tactics.lean`) — exact Spec Section 4.3 contracts:**
   - **`INTRO`:** WHNF goal to `forallE`; `MVarId.intro1P`; append new `FVarId` to `fvarLevels`; return delta `[ $d : A ; ] ?next : B ;`.
   - **`IND $k`:**
     * `Bot` → `absurd` closes `?cur` (0 subgoals).
     * `Eq A lhs rhs` → WHNF both sides:
       - `lhs' ≡ rhs'` → `FAIL E_UNIF`.
       - Ground `EqType` false → close via `eqb` contradiction (0 subgoals).
       - Disjoint constructors (`true`/`false`, `0`/`succ`, `ipos`/`ineg`, `nil`/`cons`) → close via `cases` (`noConfusion`, Example 6.9, 0 subgoals).
       - Matching constructors (`succ`/`succ`, `ipos`/`ipos`, `ineg`/`ineg`, `cons`/`cons`, `pair`/`pair`) → `injection` spawning equality hypothesis(es).
     * Inductives (`Bool`, `Nat`, `Int`, `List A`, `Or`, `ex`) & `sig`/`And`:
       - Compute fixed-point dependency closure `(S_vars, S_trans, S_opaque)` starting at `{$k}`, unfold `S_trans`, **unconditionally generalize ALL dependent `$j > k` and opaque `@m`** (including `Prop` hypotheses absent from `Goal`, critical for Example 6.9!), apply `MVarId.induction` (rejecting large elim on `Or`/`ex` into `Type` with `FAIL E_TYPE`), and register newly introduced constructor args / IHs / specialized hyps as monotonic `$d, $(d+1), ...` with **delta-only** `GoalItem`s.
   - **`RW eq [k]`:** βι-normalize goal and `lhs`, locate visible occurrences (skipping elided `_` type slots and metadata slots), rewrite all or `k`-th occurrence; return `FAIL E_UNIF` if 0 matches (Example 6.6).
   - **`UNFOLD target [$j]`:** Goal form unfolds `target` in goal + βι-normalizes (`FAIL E_UNIF` if absent); Hypothesis form (`UNFOLD target $j`, Example 6.7) unfolds in `$j`'s type and binds a **fresh** `$d : T_j'` without mutating `$j`.
4. **Oracles & `QED` (`Oracles.lean`):**
   - `decide`: βδιζ-normalize ground `EqType` `Prop` (no free `$j`), return `OK` / `FAIL E_CONF` / `FAIL E_UNSUP`.
   - `O_SMT`: Either reuse Rust's already-verified `smt.rs` (via `Z3` FFI — zero duplicate SMT-LIB2 encoder, guarantees 100% parity with Milestone 2's 120K differential fuzzer AND automatic `FAIL E_TEST WIT [...]` extraction for Example 6.3!) OR bridge to Lean's `omega`/`bv_decide`. **Recommended:** Let Rust's existing `smt.rs` + `fuzz.rs` handle `O_SMT`/`O_FUZZ` directly whenever the current Lean goal prints into the Track-A `FType` + `UF` fragment, and fall back to Lean `omega`/`simp` for `O_LIA`/`O_SIMP`! That immediately gives Example 6.3 airtight `E_TEST WIT [...]` counterexamples for free.
   - `QED`: Instantiate root `MVarId`, run `Lean.Kernel.check` / `Meta.check` verifying zero remaining metavariables and zero `sorryAx`!

**Exit Gate 5.1:** Example 6.6 replays token-for-token from Rust through `tracett-lean` to kernel-verified `QED`.

---

### Phase 5.2 — Full Track-B Spec Verification Gate & Mask Expansion
**Goal:** Lock in all 5 Track-B worked examples, logit mask legality, Recency-Bounded `WIT`, and worker throughput before generating training data.

1. **Expand `crates/tracett-core/src/mask.rs` for Track-B mode:**
   - Permit `INTRO`, `IND`, `RW`, `UNFOLD`, `List` (`nil`, `cons`, `len`, `get`, `set`, `map`, `fold`, `zip`, `slice`), `Or`/`inl`/`inr`/`elim`, `ex`, `Not`/`Iff`/`Bot`/`absurd`/`dne`, `StepRel`/`Reach`/`Inv`, and exact arities.
   - Preserve existing Track-A mask behavior unchanged when `backend == "track_a"`.
2. **Implement configurable `recency_wit` in `crates/tracett-core/src/machine.rs`:**
   - `WitPolicy::All` (v11 default), `WitPolicy::Latest(usize)` (keep `WIT [...]` only on the latest `k` Zone-2 `BAN` tombstones; strip `WIT` from older `BAN`s), `WitPolicy::None`.
   - Expose `wit_policy="all" | "latest_1" | "none"` in `tracett_core.Session(...)` and `datagen.py` / `grpo.py`.
3. **Mandatory Verification Suite (`milestone5_track_b.rs` & `test_track_b_py.py`):**
   - Token-for-token replay + 100% `logit_mask` verification on **all 5 Track-B Spec Worked Examples**:
     * **6.2:** `Or` commutativity (`INTRO` zero `^k`-shifting, `IND $2`, `inr`/`inl`).
     * **6.3:** Non-vacuous `Int` state-machine `Inv`/`Reach` proof + `O_SMT` (`WIT` counterexample test on a buggy invariant!).
     * **6.6:** Pure kernel `Nat` induction + `RW $2` → `FAIL E_UNIF` → `BACK ?1` → `BAN ?1 := IND $0 FAIL E_UNIF` → `UNFOLD L0` → `QED`.
     * **6.7:** Hypothesis unfolding (`UNFOLD L0 $2`) solving 6.6 without rollback.
     * **6.9:** Conditional `List Nat` induction (`IND $0` unconditionally generalizing `$2 : Eq (concat $0 $1) (nil Nat)`) + `IND $6` (`cons` vs. `nil` discrimination closing `?5` in 1 step).
   - Negative soundness suite: `Or`/`ex` large elim into `Type` rejected (`E_TYPE`), `RW` mismatch → `E_UNIF`, `UNFOLD` opaque lemma → `E_UNSUP`, `QED` rejects `sorry`/unassigned metavars, Track-A 20/20 Rust + 59/59 Python tests remain 100% green.
   - **Throughput microbenchmark:** Measure `steps/sec` and RAM for `1, 4, 8` warm Lean workers on Example 6.6/6.9 loops (target `>= 200` tactic steps/sec across 4–8 workers within `< 2 GB` host RAM).

---

### Phase 5.3 — Procedural Track-B Data Generator & Stage-1 SFT (`Plain` + `recency_wit`)
**Goal:** Train and evaluate a ~9.7M `Plain` model on genuine multi-branch Track-B proof search (independent of Track A first, per Spec Section 7).

1. **4 Procedural Track-B Problem Families (`python/tracett_lm/datagen_track_b.py`):**
   - **`prop_logic`:** Intuitionistic & classical `Prop` tautologies (`And`/`Or`/`Not`/`Iff`/`->`/`dne`), generalizing Ex. 6.2.
   - **`nat_induction`:** `Nat` arithmetic & custom recursive `L0` identities (`add`/`mul` assoc/comm/distrib, `add x 0 = x`, `mul x 1 = x`, custom `L0` wrappers) with realistic mistakes: calling `IND` before `UNFOLD` (`FAIL E_UNIF` → `BACK`), wrong `IND` variable choice (`FAIL E_UNIF` → `BACK`), wrong `RW` direction (`RW $k` vs. `RW (sym $k)`).
   - **`list_induction`:** `List` `concat` associativity, `concat xs nil = xs`, `len (concat xs ys) = add (len xs) (len ys)`, `map` fusion, `concat`-equals-`nil` discrimination & `cons`-injectivity (generalizing Ex. 6.9), with realistic wrong-variable `IND` / premature `TRY refl` recovery traces.
   - **`reach_invariants`:** State-machine invariants (`StepRel`/`Reach`/`Inv` over `Int`/`Nat`, e.g., counters, linear step bounds, parity/monotonicity) including **genuine invariant strengthening**: propose weak invariant → `O_SMT` returns `FAIL E_TEST WIT [...]` → `BACK` → strengthen invariant → `O_SMT` proves induction step → `QED` (generalizing Ex. 6.3).
   - **Strict disjointness & held-out OOD compositions:** Hold out `500` ID eval problems (`125`/family) AND `180` unseen OOD compositional theorems (e.g., 2-lemma `LEARN` chains, deeper 2-variable `List` induction, combined `map` + `len` + `concat`, multi-clause invariant strengthening).
2. **Stage-1 SFT (`Plain`, `block_size = 2048`):**
   - Train `checkpoints/sft_track_b_plain_12l_256d.pt` (`--arch 12l_256d --no-mudd --no-xsa --block-size 2048 --compile --device cuda`).
   - Run the **Experiment 09 / Track-B Hybrid `WIT` Ablation** on real multi-branch proof trees (and forced `k_fail ∈ {0..6}`):
     * Full `WIT` (`wit_policy="all"`)
     * **Recency-Bounded `WIT` (`wit_policy="latest_1"`)**
     * No `WIT` (`wit_policy="none"`)
     * *(Optional control)* Matched `Flat CoT` on multi-branch induction (where Zone-3 rollback should show an even larger win than Track A!).

---

### Phase 5.4 — Stage-2 Sign-Aware GRPO & Real Lean Benchmark Transfer
**Goal:** Unlock self-play proof discovery, lemma abstraction (`LEARN`), and invariant strengthening under verifiable RLVR.

1. **Batched Rollouts on Warm Lean Worker Pool:**
   - Plug `Session(backend="lean", wit_policy=...)` into `collect_batched_rollouts` (parallelizing the synchronous `session.step_tokens(...)` calls across a `ThreadPoolExecutor` over the 4–8 Rust/Lean workers so GPU batching stays saturated!).
2. **Domain-Aware Oracle Gating (Spec Section 7 — CRITICAL):**
   - On `nat_induction` and `list_induction` goals, **forbid or heavily penalize `CALL ?h := O_SMT` / `O_LIA` on top-level inductive goals** (only allow `O_SMT`/`decide` on closed base/arithmetic leaf side conditions), ensuring the 10M model learns real `IND` + `RW` + `LEARN` rather than punting everything to `omega`.
   - On `reach_invariants`, allow `O_SMT` freely on the inductive step obligation (`?4` in Ex. 6.3) while rewarding minimal, non-trivial invariant discovery after `FAIL E_TEST WIT [...]` rollbacks.
3. **3-Rung Gradual OOD Curriculum + Sign-Aware GRPO:**
   - Reuse `grpo.py` (`--rollback-mode sign_aware --curriculum gradual_ood --rollout-temps 0.9,1.25 --post-ban-temp 1.3 --top-p 0.98 --kl-beta 0.015 --entropy-coef 0.005`) with `Plain` (~1.8× faster rollouts).
   - Track live `back_recovery_rate` on real `E_UNIF` (tactic rollback) and `E_TEST WIT` (invariant strengthening) recoveries!
4. **Real-World Benchmark Transfer & Joint Track A+B Evaluation:**
   - Translate a curated subset of real **Lean 4 `Init.Data.Nat`/`List` & miniF2F** theorems into TraceTT v11 syntax and evaluate greedy + `pass@k` with 95% Wilson CIs and exact paired McNemar's tests (`fullset_eval.py`).
   - *(Optional capstone)* Train a single joint ~9.7M `Plain` checkpoint on **Track A + Track B** together to test whether cross-domain formal reasoning transfers positively inside one 252-token pure-reasoning backbone.

---

## 5. Top Watchouts / Known Pitfalls for the Implementing Agent

1. **`Nat.add` recursion order mismatch:** Lean's `Nat.add` recurses on arg 2; TraceTT v11 Section 4.7 recurses on arg 1. Always use `TraceTT.Prelude.natAdd` (not `Nat.add`) so Example 6.6 reduces identically.
2. **Monotonic `$j` levels vs. Lean `LocalContext`:** Lean's `induction` / `intro` can reorder or shadow local hypotheses. Maintain an explicit `Array FVarId` (`fvarLevels`) per session so `$0..$(d-1)` NEVER shift and every newly introduced variable gets strictly `$d, $(d+1), ...`.
3. **Unconditional dependent generalization in `IND $k`:** Lean's `MVarId.induction` only reverts hypotheses that *explicitly* depend on the target's `FVarId`; verify that dependent `Prop` hypotheses like `$2 : Eq (concat $0 $1) (nil Nat)` in Example 6.9 are explicitly reverted before induction and re-introduced cleanly as `$3`/`$6`.
4. **Keep `O_SMT` on Rust's fuzzed `smt.rs` where applicable:** Don't throw away Milestone 2's 120K differential-fuzzed Z3 encoder — route Track-A-encodable `Prop` goals (including Example 6.3's `?4`!) through `smt.rs` so `E_CONF` vs. `E_TEST WIT [...]` semantics stay 100% consistent.
5. **Do not pull Mathlib into `lean/lakefile.lean`:** Pure Lean 4 core keeps worker startup `< 1s` and memory `< 250 MB` per worker, which is essential for running 4–8 parallel workers alongside an 8 GB RTX 2070 SUPER during GRPO.

---

## 6. Suggested Kickoff Prompt for a Fresh Agent

> *"Read `docs/MILESTONE5_HANDOFF.md` and `docs/tracett_v11_spec.md` (Sections 4.3, 4.6–4.8, and Examples 6.2, 6.3, 6.6, 6.7, 6.9). Do not iterate on the spec. Start with Phase 5.0–5.1: check/install `elan` + Lean 4, scaffold `lean/TraceTT/Prelude.lean` + `Server.lean`, add the `KernelBackend` trait in `crates/tracett-core`, and get Example 6.6 round-tripping end-to-end through `tracett_core.Session(backend='lean')` with 100% `logit_mask` legality before expanding to Examples 6.2, 6.3, 6.7, and 6.9."*
