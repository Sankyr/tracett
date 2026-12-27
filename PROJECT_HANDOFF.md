# TraceTT — Project Handoff & Kickoff Guide

> **How to use this file:** Open `d:\Projects\Antigravity\TraceTT` as your active Antigravity workspace in a new conversation and point the agent to this file (`PROJECT_HANDOFF.md`) plus the frozen spec (`tracett_v11_spec.md`). Everything needed to immediately begin implementation is captured below.

---

## 1. Project Mission & Core Research Thesis

**TraceTT** tests whether a **~10M-parameter pure-reasoning transformer**, trained from scratch with zero natural-language fluff, can perform deep formal search, self-correction, and verified synthesis when paired with:
1. A **1-byte (256-token) symbolic reasoning language** (so tied embeddings cost `< 0.9%` of model parameters),
2. A **3-zone transactional search machine** (`Zone 1` static spec, `Zone 2` monotonic lemmas + root `BAN` tombstones, `Zone 3` prefix-truncated active proof stack with `BACK`/`BAN`/`WIT`), keeping context usage linear in *search depth + lemmas* rather than total nodes explored,
3. **Fast deterministic local verifiers/oracles** (`EVAL`, `decide`, `O_FUZZ`, `O_SMT`), offloading mechanical execution and formal verification so the 10M model spends 100% of its capacity on creative branching (`TRY`), hypothesis/circuit proposals (`STEP`), and abstraction (`LEARN`),
4. **Synthetic search-trace pretraining (Stage 1 SFT) + verifiable self-play RL (Stage 2 GRPO)**.

### Theoretical Grounding
- **Why tiny models can't be standalone frontier LLMs:** Information theory (Shannon / Kolmogorov complexity; empirically ~2 bits/param in Allen-Zhu & Li) strictly caps memorized world facts.
- **Why tiny pure-reasoning weights *are* theoretically viable:** Logic and search algorithms have tiny Kolmogorov complexity, and fixed-size transformers with test-time compute (CoT / iterative search) are Turing complete.
- **Closest prior work:** *Stream of Search* (Gandhi et al., 2024), *Searchformer* (Lehnert et al., 2024), *Physics of Language Models: iGSM* (Allen-Zhu & Li, 2024), *SAT-Solving Transformers* (Pan et al., 2024), *Absolute Zero Reasoner* (2025), and *HRM* / *TRM* (2025).

---

## 2. Current Repository State & Authoritative Docs

Location: `d:\Projects\Antigravity\TraceTT\`

- **`tracett_v11_spec.md`** — **FROZEN authoritative specification (v11).**
  - Exact 252/256-token 1-byte vocabulary (4 spare slots reserved for v2).
  - Strictly LL(2) grammar, canonical literals/widths, De Bruijn indices (`^k`) + monotonic context levels (`$j`) + non-binding `->`.
  - 9 worked examples (`6.1–6.9`), all mechanically verified by a strict LL(2) parser + De Bruijn/scope/`c_var`/`LEARN`-closedness checker.
- **`tracett_v2_spec.md` – `tracett_v10_spec.md`**, **`tracett_reasoning_language.md`** — Historical design iterations. Treat as read-only archive (recommend moving into `docs/archive/` during repo bootstrap).

> **CRITICAL DIRECTIVE FOR THE NEXT AGENT:**
> **Do NOT iterate to `tracett_v12_spec.md`.** Eleven spec passes have already resolved the paper-level soundness, grammar, and RL-credit-assignment traps. Move straight to code, differential fuzzing, and empirical 10M training runs.

---

## 3. Strategic Architecture Decisions (Already Settled)

The core innovation of TraceTT is the **256-token, 3-zone transactional search protocol (`BACK`/`BAN`/`WIT`)**, not reinventing Lean 4 from scratch. Accordingly, implementation is split into two phases behind the same frozen protocol:

1. **Phase 1 — `v1.0-alpha` (Rust Track-A Vertical Slice, ~1.5K–3K LoC) ← BUILD THIS FIRST**
   - **Domain:** Combinational bitvector/arithmetic circuit superoptimization & synthesis (`BV8`, `BV16`, `BV32`, `BV64`, `Bool`, non-dep `sig`, `Code`/`run`/`cost`/`c_let`/`c_app`, `Eqv`, `Lt`/`Le`/`sLt`/`sLe`).
   - **Verifiers/Oracles:** `EVAL`, `decide`, `O_FUZZ` (counterexample fuzzing with flattened-`sig` equality elimination), and tracked-axiom `O_SMT` (Z3/cvc5).
   - **Why Rust first (not Lean 4):** GRPO requires thousands of rollouts/sec at microsecond step latency and tiny RAM per worker; Track A needs *zero* CIC universes, `elim`, `IND`, `RW`, or LRAT checking, letting us validate the entire 10M + 3-zone + GRPO thesis in weeks.
2. **Phase 2 — Track B (Dependent-Type Theorem Proving: `Nat`/`List`/`Reach`/`INTRO`/`IND`/`RW`/`UNFOLD`)**
   - **Default plan:** Once Track A validates the 10M search/RL hypothesis, put a **Lean 4 `MetaM` backend** behind the frozen 256-token TraceTT protocol (reusing Lean's battle-tested CIC kernel, `induction`, `rw`, `simp`, `omega`, `bv_decide`) instead of hand-building a 10K+ LoC custom CIC kernel + LRAT checker in Rust—unless RL step latency later proves a native Rust Track-B kernel is necessary.

---

## 4. Non-Negotiable Technical Invariants (Don't Regress These)

All details live in `tracett_v11_spec.md`; these are the highest-risk pitfalls already solved in v11:

### Protocol & Kernel
- **Exact 252-token vocabulary** (Section 2 & 5): frozen so `v1.0-alpha` checkpoints remain compatible with `v1.0-full`.
- **Canonical literals & widths** (Section 3): `0..15` must use `N0..N15`; `>= 16` uses uppercase `<HexPos>` with no leading zeros; widths `8/16/32/64` must use `BV8`/`BV16`/`BV32`/`BV64`.
- **3-Zone Layout** (Section 4.4): `<BOS> Zone1 <Z2> Zone2 <Z3> Zone3` + `<EOS>` after `QED\nOK\n`.
  - Root `BAN` appends permanently to Zone 2 **only** when rollback empties Zone 3 (zero extra KV invalidation).
  - Child `BAN` appends to Zone 3 at the truncation point.
  - `cap(expr, 64)` prunes deepest subtrees **and** any single oversized leaf to `_`, staying 100% LL(2)-valid.
  - Consecutive non-mutating turn cap (`8`) + max episode turn cap (`64–128`) prevent pre-mark spam and `TRY`↔`BACK` thrashing.
- **Coherent `(ErrCode, WIT)` attachment** (Section 4.4): Pick one winning `FAIL` in the truncated suffix (`E_CONF`/`E_TEST` > other non-`E_TERM` > `E_TERM`); filter `$j` by `j < d_target` and attach `^k` only under Case (a) direct hole ownership or Case (b) exact `Code`/curried-function blame.
- **Anti-DoS caps** (Sections 3, 4.5, 4.6, 4.8): `BV <= 4096`, `arity(FType) <= 64`, NbE reductions `<= 50,000`, `BigUint`/`BigInt <= 8,192` bits, `EVAL` `RES <= 2,048` tokens, `O_SMT` AST `<= 50,000` nodes.

### `O_SMT` Anti-Reward-Hacking Gate (Mandatory Before Stage-2 RL)
- **Exact `EVAL == Z3` parity** (Section 4.8):
  - `BV` `div x 0 = 0`, `mod x 0 = x` (explicit zero-guard; SMT `bvudiv x 0` is `~0`, **NOT** `0`!).
  - `BV` `shl`/`lshr`/`ashr` with `k >= w` yields `0` or sign-fill (never Rust wrapping shifts!).
  - `Int` `div`/`mod` is **Euclidean** (`0 <= r < |y|`, NOT Rust `/` or floored `div_mod_floor`).
  - `c_let` / `c_app` encoded with DAG-preserving scoped SMT `(let ...)` (blocking $2^k$ blowup).
  - On Z3 `sat`: return `FAIL E_CONF [WIT ...]` iff zero unencoded context & zero `UF` abstraction; else `FAIL E_TEST [WIT ...]` if `WitList` non-empty (never throw away counterexamples as blind `E_UNSUP`); else `FAIL E_UNSUP`.
- **Pre-RL Verification Gate** (Section 7): Must pass **100K+ ground `EVAL == Z3` differential fuzzing** + **20K+ bounded-domain exhaustive quantified fuzzing** + negative DoS/soundness suite before running Stage-2 GRPO.

### 10M Model, SFT & GRPO Training
- **Model:** 12-layer Llama-style decoder (RoPE, RMSNorm, SwiGLU), `d_model = 256`, `n_heads = 8`, `d_ff = 704`, tied 256-token embeddings (**~9.7M params**); optional `8L / d_model = 320` (~10M) ablation.
- **Inference Harness:** 4K–8K context + lightweight **LL(2) + scope/arity logits mask** (~120 LoC) to eliminate syntax/`E_TERM` waste.
- **Stage 1 SFT (Mutation-Boundary Prefix-Deduplicated Masking):**
  - Split traces into contiguous 3-zone segments only at `BACK` / mid-branch `LEARN` mutations.
  - Apply `weight = 0` to: (a) all kernel-reply and framing tokens, (b) **all surviving pre-mutation Zone-3 commands already trained in an earlier segment** (prevents `(k+1)×` early-turn over-weighting), and (c) rolled-back `TRY`/`STEP`/tactic commands (`weight = 0` or `0.05`).
- **Stage 2 GRPO (Sign-Aware Rollback Credit Assignment):**
  - Store `(3-zone snapshot, sampled_cmd_tokens, action_role)` tuples across every mutation so log-probs stay 100% on-policy.
  - `advantage > 0`: `weight = 1.0` on surviving commands, diagnostics (`O_FUZZ`/`EVAL`), and recovery `BACK`s (truncated suffix contains a `FAIL`); `weight = 0` on rolled-back mistakes & unforced `BACK`s.
  - `advantage < 0`: `weight = 1.0` on rolled-back bad tries, unforced `BACK`s, and failing tails; `weight = 0` on valid recovery `BACK`s following a `FAIL`.
  - **Domain-aware `O_SMT` reward shaping:** zero `O_SMT` penalty on opaque `BV` leaf goals (where `O_SMT` is the sole v1.0 prover).

---

## 5. Proposed Workspace Structure

```text
d:\Projects\Antigravity\TraceTT\
├── PROJECT_HANDOFF.md              # This file
├── docs/
│   ├── tracett_v11_spec.md         # Frozen authoritative spec
│   └── archive/                    # Historical v2..v10 specs + initial brainstorm
├── crates/
│   ├── tracett-core/               # Rust v1.0-alpha Track-A kernel: vocab, LL(2) parser/printer,
│   │                               # types, Code/BV eval, 3-zone machine, decide, O_FUZZ, Z3 O_SMT,
│   │                               # LL(2) + scope/arity logit mask
│   └── tracett-py/                 # PyO3 / maturin Python bindings for batched RL rollouts & masking
├── python/
│   ├── tracett_lm/
│   │   ├── model.py                # ~9.7M Llama-style decoder (RoPE, RMSNorm, SwiGLU, tied 256 vocab)
│   │   ├── datagen.py              # Procedural BV superopt problems + search/fail/BACK trace generator
│   │   ├── sft.py                  # Stage-1 mutation-boundary SFT with prefix-dedup loss masking
│   │   ├── grpo.py                 # Stage-2 sign-aware GRPO + AZR Proposer-Solver self-play
│   │   └── eval_bench.py           # Held-out BV superopt eval + ablations (3-zone vs flat CoT, WIT, depth)
└── tests/
    ├── diff_fuzz/                  # 100K+ ground EVAL==Z3 & 20K+ bounded-domain quantified fuzzer
    └── worked_examples/            # Replay tests for Spec Examples 6.1, 6.4, 6.5, 6.8 (and 6.2/6.3/6.6/6.7/6.9 in Phase 2)
```

---

## 6. Milestone Roadmap

1. **Milestone 0 — Environment Audit & Repo Bootstrap**
   - Verify installed toolchain (`rustc`/`cargo`, `python`/PyTorch/CUDA GPU, `z3` binary or Rust crate, `maturin`).
   - Organize `docs/` + `docs/archive/`, initialize Cargo workspace (`tracett-core`, `tracett-py`) and Python package (`pyproject.toml`).
2. **Milestone 1 — `v1.0-alpha` Rust Track-A Kernel**
   - Implement exact 252-token table, LL(2) parser/canonical printer/`cap(64)`, Track-A bidirectional checker & evaluator (`BV8/16/32/64`, `Bool`, non-dep `sig`, `Code`/`run`/`cost`/`c_let`/`c_app`, `Eqv`), 3-zone transactional machine (`GOAL`/`STEP`/`TRY`/`EVAL`/`CALL`/`LEARN`/`BACK`/`QED`), `decide`, `O_FUZZ`, Z3 `O_SMT` FFI, and the LL(2) + scope/arity logit mask.
   - Replay and verify Spec Examples **6.1, 6.4, 6.5, and 6.8** end-to-end.
3. **Milestone 2 — Pre-RL Verification Gate**
   - Run 100K+ ground `EVAL == Z3` differential fuzzing + 20K+ bounded-domain quantified fuzzing + negative soundness/DoS tests. Fix any discrepancy before touching RL.
4. **Milestone 3 — Track-A Synthetic Pretraining (Stage 1 SFT)**
   - Build procedural `BV` superoptimization problem generator (branchless arithmetic, bit hacks, multi-arg `sig` DAGs, cross-width `BV16`/`BV32` byte ops, local cuts via `c_app`) + synthetic search traces with realistic mistakes → `O_FUZZ` → `WIT` → `BACK` → `BAN` → fix → `O_SMT` → `QED`.
   - Train ~9.7M transformer with mutation-boundary prefix-deduplicated loss masking; verify syntax validity, `BACK` recovery rate, and held-out pass@k.
5. **Milestone 4 — Stage-2 Sign-Aware GRPO & Core Scientific Ablations**
   - Run GRPO + AZR-style Proposer–Solver self-play on held-out and harder cost-bounded `BV` synthesis tasks.
   - Measure key ablations: **(a)** 3-zone `BACK`/`BAN`/`WIT` vs. flat CoT, **(b)** `WIT` enabled vs. stripped, **(c)** `12L/256d` vs. `8L/320d`, **(d)** sign-aware vs. naive rollback GRPO.
6. **Milestone 5 — Track B Expansion (Lean 4 `MetaM` Backend)**
   - Once Milestones 1–4 validate the 10M search/RL loop, implement a Lean 4 `MetaM` server speaking the frozen v11 protocol to unlock `Nat`/`List`/`Reach` proofs (Examples **6.2, 6.3, 6.6, 6.7, 6.9**) and real math benchmarks.

---

## 7. Open Questions to Confirm at Project Kickoff

When starting the new conversation, confirm these 3 quick items with the user before writing Milestone 0/1 code:
1. **Local compute hardware:** What GPU(s)/VRAM and OS setup will run SFT + GRPO (e.g., local NVIDIA GPU vs. cloud)?
2. **Rust↔Python binding:** Confirm `PyO3`/`maturin` in-process extension (fastest for batched GRPO + logit masking) vs. standalone CLI/IPC server.
3. **Phase-1 scope confirmation:** Confirm starting strictly with **Milestone 1 (`v1.0-alpha` Rust Track-A)** rather than jumping directly to Lean 4 / Track B.

---

## 8. Suggested Opening Prompt for the New Conversation

> Open `d:\Projects\Antigravity\TraceTT` as your active workspace, then send:
>
> *"Read `PROJECT_HANDOFF.md` and `tracett_v11_spec.md`. Do not iterate further on the spec—let's kick off Milestone 0 (check my local Rust, Python/PyTorch/GPU, and Z3 toolchain and scaffold the repo) and plan Milestone 1 (`v1.0-alpha` Track-A Rust kernel). Ask me any kickoff questions from Section 7 first if needed."*
