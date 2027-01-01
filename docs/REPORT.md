# TraceTT: Pure-Reasoning 1-Byte Symbolic Transformers with 3-Zone Transactional Verifier Search

**Unified Technical Report — Milestones 0–7.4 (Experiments 01–21c, including 13b, 14b, 15b, 21b, 21c)**  
**Hardware:** Single consumer NVIDIA RTX 2070 SUPER (8 GB VRAM, WSL2 Ubuntu 26.04)  
**Specification:** Frozen [`docs/tracett_v11_spec.md`](tracett_v11_spec.md) (`252`-token 1-byte vocabulary, LL(2) grammar, 3-zone protocol)  
**Architecture Walkthrough:** [`docs/ARCHITECTURE.md`](ARCHITECTURE.md)

---

## Abstract

We investigate whether **tiny pure-reasoning transformers (`3M–28M` parameters, trained completely from scratch on a frozen `252`-token 1-byte symbolic vocabulary)** can perform deep formal search, live self-correction, autonomous lemma invention, and verified cross-domain reasoning when coupled to a **3-zone transactional search machine (`BACK`/`BAN`/`WIT`)** and fast deterministic local verifiers (**Rust Track-A bitvector/Z3 kernel** and **zero-Mathlib Lean 4 `MetaM` Track-B server**).

Across 26 controlled experiments (`Experiments 01–21c`, including `13b`, `14b`, `15b`, `21b`, and `21c`) totaling over 120,000 differential fuzz tests and tens of thousands of kernel-verified rollouts on a single 8 GB GPU, we establish eight core empirical results:

1. **Transactional 3-Zone Pruning Beats Matched Flat CoT at Depth (`Exp 05–06`):** Under matched SFT training over identical problems and target tokens, 3-Zone truncation outperforms Flat CoT by **`+12.0 pp` (`95%` vs. `83%`)** at OOD failure depth `k_fail = 4` while using **`2.47×` fewer prompt tokens**, **`2.31×` less VRAM**, and running **`2.9×` faster**.
2. **Recency-Bounded `WIT` (`WitPolicy::Latest(1)`) Forms the Pareto Frontier (`Exp 07, 09`):** Retaining full witnesses (`all`) boosts synthesis accuracy on Track A (`98.4%` vs. `96.6%` ID, `p = 0.012`; `80.0%` vs. `68.6%` Rung-1, `p = 3.05e-5`), whereas stripping witnesses (`none`) excels at deep chains (`100%` vs. `82%` `k_fail=4` `modular_cut`, `p = 0.004`) but collapses Track-B invariant repair (`89% → 57%`). Keeping only the latest witness (`WitPolicy::Latest(1)`) matches `all`'s `89%` accuracy (`p = 1.00`) while shrinking prompt length `-13.1%`.
3. **Architecture Simplicity Wins (`Exp 08`):** A 2×2 factorial ablation of MUDD cross-layer connections and Exclusive Self-Attention (`XSA`) proves a **`Plain` RoPE + QK-Norm + SwiGLU transformer (`9.71M`)** beats `MUDD + XSA` on Rung-1 OOD (`78.6%` vs. `72.1%`, `p = 0.023`), trains `1.62×` faster, uses `2.7×` less training VRAM (`2.33 GB` vs. `6.28 GB`), and decodes `1.6×–2.2×` faster.
4. **Unified Joint Track A + Track B Mastery & Verified Transfer (`Exp 11–14`, `13b`):** A single **`9.71M` Plain transformer** solves **all 9/9 Spec Worked Examples (`6.1`–`6.9`, `0.00% E_TERM`)** across Rust BV synthesis and Lean 4 theorem proving. Step-matched controls (`Exp 13b` + `Exp 14`) decompose cross-domain transfer cleanly, showing Joint A+B SFT (`v2`) statistically outperforms a step-matched Track-B specialist on `105` real Lean 4 theorems (**`52/105` vs. `42/105`, `p = 0.0213`**, strict `0` tracked axioms across all pure proofs), while raw 256-way **unmasked decoding** (`use_mask=False`) produces **`0/1,149` discordant pairs** across Spec 9 + Track-A ID/R1 + Track-B ID (and bit-for-bit identical `10/52` on LLVM/Souper).
5. **Tool-Use Primitives + Sign-Aware GRPO + Native `BAN` Escalation Unlock OOD Search (`Exp 02–04, 10, 12–14b`):** Sign-Aware Rollback GRPO prevents the `BACK` collapse (`8 → 0`) caused by naive GRPO (`Exp 02`). Adding domain-general `EVAL (L0 <wit>)` probing strictly on ID traces enables GRPO to more than double Track-A Frozen OOD `180` (`17.8% → 43.3%`, `p = 3.54e-9`). Under compute-matched test-time search (`B = 256`), native **Cross-Attempt `BAN` Escalation (Arm B)** breaks `50%` on Track-A OOD (`91/180 = 50.6%`), statistically beating both independent **`Best-of-N` (`84/180`, `p = 0.0391`)** and **`BFS-Tree` (`83/180`, `p = 0.0215`)** at `1.01 GB` VRAM.
6. **Parameter Scaling (`2.95M → 9.71M → 28.4M`) & Test-Time Search Synergy (`Exp 15, 15b`):** Scaling to `28.4M` with multi-`BAN` (`1–4` tombstones) GRPO sets all-time records on Track-A ID (**`98.6%`**), Track-B ID (**`96.2%`**), Track-A Deep `k_fail = 4` (**`99.0%`**, `0/400` repeated mistakes), and Lean `105` Arm B search (**`58/105`** pre-hardening / **`56/105`** hardened anchor, `0` pure axioms), while `9.71M` remains the greedy zero-shot Pareto optimum at `18.6M` unique corpus tokens.
7. **External Credibility Anchors — Classical Crossover & `927×`-Larger Local LLM Pareto Win (`Exp 16–17`):** Uniform mask-legal random search solves `0/52` Souper, `0/180` Track-A OOD, and `7/105` Lean `105`. On compositional `Track-A OOD 180`, `9.71M` Arm B (`91/180`) beats unconstrained in-memory Classical OE+CEGIS (`10s`, `8.21M` ASTs, `55/180`, `p = 7.01e-5`), while Classical OE dominates shallow `cost <= 2` `Souper 52` (`47/52` in `1.18s`) and Classical Rule BFS reaches `71/105` on `Lean 105` (forming a **`90/105 = 85.7%`** neuro-symbolic union with `19` neural-only solves). Against `4.2B–9.0B` local open-weight LLMs (`Qwen3.5-4B/9B`, `Q4_K_M`, exact same RTX 2070 SUPER), `9.71M` TraceTT beats `927×`-larger `Qwen3.5-9B` across `Lean 105` (**`49` greedy / `55` Arm B vs. `25/105`**, `p <= 7.17e-4`), `Track-A OOD 60` (**`25–31` vs. `0/60`**, `p <= 5.96e-8`), and `Track-B OOD 60` (**`41` vs. `0/60`**, `p = 9.10e-13`) at `5×–48×` lower latency and `16×` lower VRAM—and TraceTT's **3-Zone rollback truncation significantly improves even `Qwen3.5-9B`** over Flat-CoT (**`7/20` vs. `1/20` Lean, `p = 0.03125`**, `1.23×` fewer prompt tokens).
8. **Weight-Tied Recurrent Depth (`10.87M` Looped), Pure From-Scratch `v3_self` Flywheel, & True Zero-Axiom Bridges (`Exp 18–21c`):** Replacing 12–16 static layers with a weight-tied `looped_1p_4r_1c_384d` backbone (`10.87M`), scaling verified pure from-scratch traces to `60.53M` tokens (`0` LLM distillation), upgrading Track-B `O_SMT` to proof-producing Lean 4 `omega`/`grind`/`bv_decide` (plus Track-A `bv_decide` LRAT export), and tightening Lean `TRY` type-checking + Exact-`BAN` prefix-trie masking lifts a single `10.87M` checkpoint to **`99.0%` Track-A ID**, **`93.3%` (`168/180`) Track-A OOD** (`per_loop`, `0 dup_ban`), **`57.7%` (`30/52`) Souper**, **`76.2%` (`80/105`, `+9` over Classical BFS) Lean 4 Extended with strictly `0` external axioms**, and **`45.8%` (`238/520` implied `per_loop`)** hybrid routing on stratified LLVM/Souper `.opt` peepholes.

---

## 1. System Design & Verification Gate (Milestones 0–2, 5.0–5.2)

TraceTT replaces free-form English Chain-of-Thought with a **closed 252-token 1-byte protocol** split into three explicit memory zones:
- **Zone 1 (`<Z1>`):** Static problem specification (`LEARN` definitions + `GOAL ?0`).
- **Zone 2 (`<Z2>`):** Append-only persistent memory holding verified mid-branch `LEARN` lemmas and bounded (`<= 64` token) root `BAN` tombstones + `WitPolicy::Latest(1)` counterexamples.
- **Zone 3 (`<Z3>`):** Active proof/synthesis branch stack. Calling `BACK @k` or `BACK ?h` atomically truncates dead attempts from Zone 3, restores pre-attempt kernel state, and writes a single diagnostic `BAN` tombstone into Zone 2.

Two independent deterministic backends share the exact same 3-zone Rust `SearchMachine` (`crates/tracett-core/src/runtime/machine.rs`) and 256-token LL(2) + scope/arity logit mask (`crates/tracett-core/src/syntax/mask.rs`):
- **Track A (`backend="track_a"`):** Rust bidirectional elaborator (`track_a/`), fuel-bounded NbE evaluator (`EVAL`/`decide`), counterexample fuzzer (`oracles/fuzz.rs`), and in-process `libz3.so` SMT-LIB2 encoder (`oracles/smt.rs`). **Pre-RL Gate (Milestone 2):** `100,000 / 100,000` ground `EVAL == Z3` tests + `20,000 / 20,000` bounded-domain quantified `BruteForce == Z3` tests with **0 discrepancies** and **0 hangs**, catching 3 real encoder/rlimit bugs before RL ever ran.
- **Track B (`backend="lean"`):** Pure Lean 4 `v4.37.1` `MetaM` persistent stdio RPC server (`lean/TraceTT/{Codec,Elaborate,Tactics,OracleBridge,Server}.lean`, zero Mathlib) behind a sharded 4-worker Rust pool (**`13,080` tactic steps/sec** in `1.24 GB` total RSS), supporting `INTRO`, `IND` (`Nat`/`List`/`Bool`/`Or`/`And`/`ex`/`Eq`), `RW`, `UNFOLD`, `elim`, `subst`, zero-axiom `Prop`-theorem `LEARN`, and hybrid Z3 `O_SMT` routing for reachability invariants (`StateSpace.Inv`) and integer algebra (`miniF2F.Algebra`).

---

## 2. Core Architectural & Protocol Ablations (Experiments 01–09)

### 2.1 3-Zone Transactional Pruning vs. Matched Flat CoT (`Exp 05–06`)

![Figure 1: Matched-Training 3-Zone vs. Flat CoT Multi-Failure Depth Scaling](figures/fig1_depth_scaling_3zone_vs_flat.svg)

To eliminate train/test format-shift confounders from `Exp 05`, `Exp 06` trained three fresh matched `12l_256d` SFT models natively on `three_zone`, `three_zone_no_wit`, and continuous chronological `flat_cot` over the exact same `20,000` problems and `1,891,743` supervised target tokens. All three tie at in-distribution depths `k_fail ∈ {0, 1, 2}` (`97%–99%`), but by OOD depth **`k_fail = 4`**:
- `flat_cot` context explodes `2.47×` (`1,088` vs. `441` tokens), accuracy falls to **`83.0%`** (`-12.0 pp` vs. `three_zone_no_wit` `95.0%`), peak VRAM rises `2.31×` (`2.31 GB` vs. `1.00 GB`), and throughput drops `2.9×` (`0.81` vs. `2.35 ep/s`).

### 2.2 Recency-Bounded `WIT` Pareto Frontier (`Exp 07, 09`)

![Figure 2: Recency-Bounded WIT Policy Pareto Frontier](figures/fig2_wit_pareto_frontier.svg)

Full-set tight-CI evaluation (`Exp 07`, `4,080` episodes) exposed a crisp mechanistic split on Track A:
- **`WIT` (`all`) wins synthesis accuracy:** Frozen ID `500` (`98.4%` vs. `96.6%`, `p = 0.0117`), Disjoint Rung-1 `140` (`80.0%` vs. `68.6%`, `p = 3.05e-5`), and `k_fail = 6` `multi_arg_dag` (`62.0%` vs. `42.0%`, `p = 0.0414`).
- **`no_wit` wins deep-prefix efficiency:** `k_fail = 4` `modular_cut` (`100.0%` vs. `82.0%`, `p = 0.00391`) and `k_fail = 6` throughput (`+40%`) & VRAM (`-27%`).
- On Track B (`Exp 09`, `reach_invariants`, `n = 100`), stripping witnesses collapses recovery (`89% → 57%` at `k_fail = 4`), while **`WitPolicy::Latest(1)`** hits the exact **`89%`** accuracy of `all` (`b = 0, c = 0, p = 1.000`) with `-13.1%` shorter prompts — establishing `latest_1` as the unified default across all Milestone 6 models.

### 2.3 `2×2` `MUDD × XSA` Architecture Factorial (`Exp 08`)

![Figure 3: 2x2 MUDD x XSA Factorial Architecture Ablation](figures/fig3_mudd_xsa_factorial.svg)

Across all four factorial variants (`Plain`, `XSA-only`, `MUDD-only`, `MUDD + XSA`) trained identically on `data/sft_v2/`:
- **`Plain` (`--no-mudd --no-xsa`, `9.71M`)** achieved the best `val_loss` (`0.0184` vs. `0.0194`), beat `MUDD + XSA` on Rung-1 OOD (`78.6%` vs. `72.1%`, `p = 0.0225`), trained **`1.62×` faster** (`16m 48s` vs. `27m 10s`), used **`2.7×` less train VRAM** (`2.33 GB` vs. `6.28 GB`), and decoded `1.6×–2.2×` faster.
- `MUDD-only` severely overfit ID (`99.0%`) and collapsed OOD (`40.7%` Rung-1, `3.9%` OOD), while `MUDD × XSA` exhibited a narrow super-additive rescue strictly at extreme `k_fail = 6` `multi_arg_dag` (`60%` vs. `30%`, `p = 0.00149`).

### 2.4 Sign-Aware Rollback GRPO vs. Naive GRPO (`Exp 02–04, 10, 12`)

Assigning flat negative gradients to every turn in failed episodes (`--rollback-mode naive`) caused immediate **`BACK` collapse (`8 → 0` rollbacks)** in `Exp 02`. Protecting `RECOVERY_BACK` and `DIAGNOSTIC` (`O_FUZZ`/`EVAL`) turns when `advantage < 0` and masking `ROLLED_BACK_ATTEMPT` turns when `advantage > 0` (`--rollback-mode sign_aware`) preserved autonomous recovery across every subsequent RL run (`Exp 03, 04, 10, 12, 14, 15`), lifting Track-B Lean `Init 30` `+23.3 pp` (`46.7% → 70.0%`, `p = 0.0156`, `Exp 10`) and Track-A OOD `180` `+25.5 pp` (`17.8% → 43.3%`, `p = 3.54e-9`, `Exp 14`).

---

## 3. Joint Track A + Track B Transfer & Reviewer Controls (Experiments 11, 13b, 14)

![Figure 4: Joint A+B Transfer, Step-Matched Control, & Unmasked Decoding](figures/fig4_joint_transfer_and_controls.svg)

Merging Track-A BV superoptimization traces and Track-B Lean 4 proof traces into a single `Plain` transformer solved **all 9/9 Spec Worked Examples (`6.1`–`6.9`, `0.00% E_TERM`)** and produced two critical control findings:
1. **Step-Matched Transfer Decomposition (`Exp 13b` & `Exp 14`):** Training a `3,920`-step Track-B-only control (`sft_track_b_plain_stepmatched.pt`) separated Experiment 11's `+11/30` jump on Lean `Init 30` into `+7/30` optimization horizon (`14 → 21/30`, `p = 0.0391`) plus `+4/30` (`4–0`) Joint A+B gain (`21 → 25/30`). Powering the test on our `105`-theorem Lean 4 extended suite (`Exp 14`) confirmed that `v1` Joint led `14–2` on structural families (`Nat+List+Int+Inv`) while dipping `-5` on `Bool`; once `v2` restored Bool/Iff exposure, **`sft_joint_ab_v2` statistically beat the step-matched Track-B specialist (`52/105` vs. `42/105`, `b = 13, c = 3, p = 0.0213`, `0` axioms on all `44/89` pure proofs)**.
2. **Raw 256-Way Unmasked Mastery (`Exp 13b` Control 1 & `Exp 14`):** Disabling `mask.rs` completely (`use_mask=False`) produced **`0 / 1,149` discordant pairs** across Spec 9 (`9/9`), Track-A ID `500` (`487/500`), Track-A Rung-1 `140` (`113/140`), and Track-B ID `500` (`477/500`), matched **bit-for-bit (`10/52`, `p = 1.000`)** on external LLVM/Souper `52`, and retained `22/30` (vs. `24/30`, `p = 0.500`) on Lean `Init 30` — proving `mask.rs` is strictly an OOD syntax guardrail (`19.5% → 0.0% E_TERM`), not a hidden solver.

---

## 4. Test-Time Compute Scaling & Parameter Scaling Law (Experiments 13, 14b, 15)

### 4.1 Compute-Matched Test-Time Search (`B ∈ {16, 64, 256}`, `9.71M` vs. `28.4M`)

![Figure 5: Compute-Matched Test-Time Search Scaling](figures/fig5_test_time_search_scaling.svg)

| Benchmark (`n`) | Model | Arm A (`Best-of-N`) | **Arm B (`BAN` Escal.)** | Arm C (`BFS-Tree`) | Best Arm VRAM | Paired Highlight (`B = 256`) |
|---|---|---:|---:|---:|---:|---|
| Track-A OOD (`180`) | `9.71M` `v1` (Exp 13) | `34/180` (`18.9%`) | `36/180` (`20.0%`) | `33/180` (`18.3%`) | `~1.0 GB` | Baseline before `EVAL` probing |
| Track-A OOD (`180`) | **`9.71M` `v2` (Exp 14b)** | `84/180` (`46.7%`) | **`91/180` (`50.6%`)** | `83/180` (`46.1%`) | **`1.01 GB`** | **Arm B > Arm A (`p = 0.0391`) & > Arm C (`p = 0.0215`)** |
| Track-A OOD (`180`) | `28.4M` `v2` (Exp 15) | `86/180` (`47.8%`) | **`88/180` (`48.9%`)** | `85/180` (`47.2%`) | `1.81 GB` | Union `10M + 28M` = **`103/180 (57.2%)`** |
| Track-B OOD (`180`) | `28.4M` `v2` (Exp 15) | `120/180` (`66.7%`) | **`121/180` (`67.2%`)** | `120/180` (`66.7%`) | **`1.43 GB`** | Arm C completes in `47.3s` (`0` `dup_ban`) |
| Lean Extended (`105`) | `9.71M` `v2` (Exp 14b) | `56/105` (`53.3%`) | **`57/105` (`54.3%`)** | `49/105` (`46.7%`) | **`0.70 GB`** | `0` pure axioms (`49/89`); Arm B > C (`p = 0.0215`) |
| Lean Extended (`105`) | **`28.4M` `v2` (Exp 15)** | `55/105` (`52.4%`) | **`58/105` (`55.2%`)** | `38/105` (`36.2%`) | `1.59 GB` | **Project record; `12` pure `LEARN` + `2/8` `miniF2F`**; union **`64/105`** |
| LLVM / Souper (`52`) | `9.71M` / `28.4M` `v2` | **`12/52` (`23.1%`)** | **`12/52` (`23.1%`)** | `11/52` (`21.2%`) | `1.39–2.97 GB` | Union `10M + 28M` = **`16/52 (30.8%)`** |

### 4.2 Matched `Plain` Parameter Scaling Law (`2.95M → 9.71M → 28.4M`, `Exp 15`)

![Figure 6: Matched Plain Parameter Scaling Law](figures/fig6_parameter_scaling_law.svg)

- **Monotonic capacity gains:** Across `4,608`-step matched SFT on `data/joint_ab_v2/`, scaling `2.95M → 9.71M → 28.4M` climbs steadily on Track-A ID (`97.0% → 97.4% → 98.4%`, `98.6%` post-GRPO), Track-B ID (`94.2% → 95.0% → 95.6%`, `96.2%` post-GRPO), Track-A Rung-1 (`55.7% → 67.1% → 76.4%`, `p = 0.0023`), Deep `k_fail = 4` (`99.0%` post-GRPO with `0/400` repeated mistakes), and live mid-branch `LEARN` solves (`4 → 3 → 10` SFT, `12` pure solves under Arm B search).
- **Fixed-data sweet spot vs. test-time search (updated by [`Exp 15b`](experiments/15b_failure_audit_and_mask_hardening.md)):** Historical pre-hardening `Exp 15` showed `28.4M` dipping on greedy zero-shot Lean `105` (`42/105` SFT, `34/105` GRPO) while jumping to `58/105` under Arm B search. Post-hardening `Exp 15b` (commit `b995c66`, zero retraining) showed that `mask.rs` bleed caused the entire `28.4M` RL drop (`34 → 47/105, p = 0.00235`, matching `28.4M` SFT `47/105, p = 1.000` vs. `9.71M` `51/105` SFT / `49/105` GRPO), lifted `28.4M` `B = 16` search significantly across all 3 arms (`35–36 → 44–47/105, p <= 0.039`), and locked in the apple-to-apple Milestone 7 `Lean 105` search baselines at `B = 256` (`28.4M`: Arm B **`56/105`** > Arm A `52/105` > Arm C `45/105`, `p = 0.00342`; `9.71M`: Arm B **`55/105`** > Arm C `49/105`; `0` pure axioms).

### 4.3 External Credibility Anchors: Classical Lower Bounds & Local `4B–9B` LLM Pareto Frontier (`Exp 16–17`)

- **Classical & Random Lower Bounds ([`Exp 16`](experiments/16_classical_baselines.md)):** Uniform mask-legal random search solves `0/52` Souper, `0/180` Track-A OOD, `7/105` Lean `105`, and `23/180` Track-B OOD (`p <= 4.9e-4` to `6.3e-30`), proving `mask.rs` + verifiers do zero solving alone. Cost-tier analysis maps an exact combinatorial crossover: unconstrained RAM Classical OE+CEGIS dominates shallow `cost <= 2` peepholes (`Souper 52`: **`47/52` in `1.18s`**), while neural `9.71M` Arm B crushes OE `10s` (`8.21M` ASTs) on compositional multi-constant `Track-A OOD 180` (**`91 vs. 55`**, `p = 7.01e-5`) and uniquely solves `1/1` complex `c_let` (`Souper.cw.branchless_abs_bv32`, `0/1` classical). On Track B, neural Arm B delivers `2×` low-budget sample efficiency on `Track-B OOD 180` (`120 vs. 60` at `B = 16`, `p = 1.74e-18`), while Classical Rule BFS reaches `71/105` (`33.5s`, `0` pure axioms) on `Lean 105` alongside `19` neural-only solves (`StateSpace.Inv 8/8` vs. `3/8`) for a **`90/105 (85.7%)` neuro-symbolic union**.
- **Local `Qwen3.5-4B` & `Qwen3.5-9B` Pareto Benchmark ([`Exp 17`](experiments/17_llm_upper_bound.md)):** Running 100% locally on the exact same 8 GB RTX 2070 SUPER (`Q4_K_M`, strict 1-command-per-turn interactive loop without `mask.rs`), `9.71M` TraceTT (`~0.45 GB` VRAM) statistically outperforms `927×`-larger `Qwen3.5-9B` (`~7.45 GB` VRAM) on `Lean 105` (**`49/105` greedy / `55/105` Arm B vs. `25/105`**, `p = 7.17e-4` / `5.21e-5`, `0` pure-axiom violations), `Track-A OOD 60` (**`25–31/60` vs. `0/60`**, `p <= 5.96e-8`), `Track-B OOD 60` (**`41/60` vs. `0/60`**, `p = 9.10e-13`), and `Souper 52` (`9–12/52` vs. `4/52`) at **`5×–48×` lower latency** and **`16×` less VRAM**, with `4B`/`9B` suffering `21%–42%` `E_TERM` and emitting `0` live `EVAL`/`LEARN` calls (`think=True` tied `9B` `nothink` on `Lean 14` at `8.3×` latency and collapsed `4B` to `0/24` via `2,048`-token thinking overruns). Crucially, on a matched 40-problem ablation on `Qwen3.5-9B`, **3-Zone mechanical truncation beat chronological Flat-CoT even at `9B` scale** (`7/20` vs. `1/20` Lean, **`p = 0.03125`**, `38.1%` vs. `63.5%` `E_TERM`, `1.23×` fewer prompt tokens).
- **Roadmap Decisions Locked In for Phases 7.2–7.4:** (1) Drop local-LLM distillation (`v3_distill`, deferred in [`docs/BACKLOG.md`](BACKLOG.md) §5.2) and keep Phase 7.3 strictly **100% from-scratch `v3_self`** (leveraging our non-neural `classical.py` solvers + neural `Arm B`/`Arm D` on disjoint training generators); (2) benchmark Phase 7.2 `Arm D` against both hardened Arm B (`56/105`) and Classical BFS's `60/89` pure-Lean (`71/105` total) bar; and (3) stratify Phase 7.4's `500+` real LLVM/Souper `.opt` suite heavily toward `cost >= 3` / `c_let` DAGs paired with a 2-stage classical-first hybrid router.

### 4.3b Weight-Tied Recurrent Depth & Stationary Value-Guided `BAN`-PUCT (`Exp 18–19`)

- **Looped Recurrent Depth (`10.87M` `looped_1p_4r_1c_384d`, [`Exp 18`](experiments/18_looped_depth_ablation.md)):** Sharing a 4-layer core (`1` prelude + `4` looped core × `R` + `1` coda at `d_model = 384`, per-loop gradient checkpointing) trained in `1.84 GB` SFT / `3.29 GB` GRPO VRAM on `data/joint_ab_v2/`, jumped SFT OOD over matched `9.71M` `Plain` (`72 vs. 48/180`, `p = 1.8e-4` Track-A OOD; `133/180`, `p = 2.4e-4` Track-B OOD), extrapolated monotonically from `R = 2 → 8` on Lean `105` (`48 → 52/105`), and set a `v2` record of **`58/105` (`50/89` pure `0`-ax)** under adaptive `R = 2→6` Arm B.
- **Process Value Head & Arm D Stationary `BAN`-PUCT ([`Exp 19`](experiments/19_value_ban_mcts.md)):** Attaching a `66.7K`-param `ProcessValueHead` (`V(snapshot)`) to frozen `forward_hidden` latents and running strictly stationary multi-restart PUCT (`0 / 932,230` stale Zone-2 cache reads across `5,459` restarts) repaired `Arm C`'s tree collapse on Track-A OOD (`90 vs. 83/180`, `p = 0.0391`) and Lean `105` (`54 vs. 49/105`, `1.61×` faster than Arm B), while showing BCE-only value heads match or beat `Transition-JEPA` without latent pre-ranking overhead.

### 4.4 Pure From-Scratch `v3_self` Verified Flywheel & Persistent `0`-Axiom Lemma Bank (`Exp 20`)

- **Step-change at fixed `10.87M` parameters ([`Exp 20`](experiments/20_v3_flywheel_and_lemmas.md)):** Closing the exact zero-support gaps diagnosed in `Exp 15b`/`16` (`cost == 0` Track-A identities + `curricula.py` `wrong_exprs` audit, `ite+fold`, root `BACK @0`, Track-B `Not(Eq)` peeling, varied-depth `cons_inj`, `int_algebra_smt`), scaling a **100% pure from-scratch verified dataset** (`data/joint_ab_v3_self/`, `60.53M` train tokens = `3.25×` `v2`, `331` firewall-clean `0`-axiom frontier solves harvested from our own `Arm B`/`Arm D`/`classical.py`, zero LLM distillation), and running **`180`-step Multi-`BAN` Joint GRPO** with explicit `dup_ban_penalty = 0.12` on `10.87M` `looped_1p_4r_1c_384d` (`best_val_loss = 0.0186`, `1.84 GB` SFT / `4.23 GB` GRPO VRAM) shattered every prior record at greedy `k=1` AND `Arm B` (`B=256`, `R=2→6 shared_last`, **`0.35–0.48 GB` VRAM**):
  - **Track-A ID `500`:** **`495/500` (`99.0%`)** (`p = 0.0213` vs. `v2` Looped; `+15/-0`, `p = 6.10e-5` vs. `v3` SFT).
  - **Track-A Rung-1 `140`:** **`126/140` (`90.0%`)** (`+22/-1`, `p = 5.72e-6` vs. `v2` Looped).
  - **Track-A Frozen OOD `180`:** **`154/180` (`85.6%`)** greedy (`+77/-2`, `p = 1.05e-20`) → **`162/180` (`90.0%`)** `Arm B` (`162/162` live `EVAL`, `18.9%` `dup_ban`, `+142/-0`, `p = 3.59e-43` vs. Classical OE `B=256`).
  - **LLVM / Souper BV `52`:** **`21/52` (`40.4%`)** greedy (`SFT: 22/52`) → **`28/52` (`53.8%`)** `Arm B` (`souper_identity_algebra` `0/12 → 11/12`, `2.33×` over every `v2` model, `p = 0.000403`; `43/52 = 82.7%` hybrid union with Classical OE).
  - **Real Lean 4 Extended `105` (`0` pure axioms):** **`63/105` (`60.0%`, `54/89` pure)** greedy (`+15/-2`, `p = 0.00235` vs. `v2` `R=4`; beats `9B` `25/105`, `p = 6.97e-8`) → **`69/105` (`65.7%`, `58/89` pure)** `Arm B` (`70/105 = 66.7%` with fallback-gated Lemma Bank; statistical tie with Classical Rule BFS `71/105`, `+18/-20`, `p = 0.8714`, **`89/105 = 84.8%` neuro-symbolic union**).
  - **Persistent `0`-Axiom Lemma Bank (`data/lemma_bank_v3.jsonl`):** AST-overlap **Recall@4 = `87.5%`** (clearing the `80%` `LLM-JEPA` skip gate) and unlocked `comp_list_map_concat_len` (`0` axioms), while proving that **unconditional** full-proof-term Zone-1 injection hurts at `10M` scale (`63 → 23/105`, `p < 1e-12`) due to `~400–500` tokens of Zone-1 bloat — motivating fallback-gated invocation + type-only Zone-1 lemma headers in a future v12 spec.

### 4.5 Real-World LLVM/Souper Bridge, Live `.lean` Round-Trip, & True Zero-Axiom Kernel (`Exp 21`)

- **True Zero-Axiom Proof-Carrying Kernel Across Both Tracks ([`Exp 21`](experiments/21_v1_systems_and_zero_axiom.md)):** Upgraded `lean/TraceTT/OracleBridge.lean` (`execAcceptOracle` / `execAcceptOracleLemma`) from `TraceTT.smtAxiom` to Lean 4.37.1's native proof-producing decision procedures (`deltaExpand` + `simp` → `omega` → `grind` → `Int` quadratic lemmas → `bv_decide`) plus an `EXPORT_PROOF` RPC verb, and added `encode_lean_bv_certificate` off `crates/tracett-core/src/oracles/smt.rs`'s `encode_smt_query` seam (`session.export_lean_bv_certificates()`). All `105/105` `Lean Extended` gold proofs (all `89` `Init.*` + `8/8` `StateSpace.Inv` + `8/8` `miniF2F.Algebra`) and `v3_self`'s `Lean 105` solves (`62/105` greedy, `65/105` `Arm B B=64`, `0.35–0.41 GB` VRAM) now certify with **`0` tracked external axioms** (`9/9` `O_SMT`-assisted solves independently verified via `~/.elan/bin/lean` CLI with `[propext, Classical.choice, Quot.sound]` only), and **`21/21` (`100%`)** audited Track-A Souper certificates pass Lean 4 `bv_decide` CaDiCaL LRAT verification (`0` `sorryAx` / `smtAxiom`).
- **Direct Souper `.opt` / LLVM IR Bridge & `<100ms` Classical-First Hybrid Router (`python/tracett_lm/bridges/llvm_souper.py`):** Across `520` firewall-disjoint Souper `.opt` / LLVM IR peepholes (`290` at `cost >= 3`, `150` at `cost == 2`, `80` at `cost <= 1`), the **`<100ms` Hybrid Router (`OE 0.1s → v3_self Arm B B=64`, `R=2→6`)** solves **`218/520` (`41.9%`, 95% CI `[37.8%, 46.2%]`)**—beating Pure Classical OE `0.5s` (`166/520` = `31.9%`, `+91/-39`, `p = 5.88e-6`) and Pure Neural `v3_self` Arm B (`150/520` = `28.8%`, `+68/-0`, `p = 6.78e-21`)—driven by near-total orthogonality on `cost >= 3` (only `2/290` overlap between Neural Arm B `62/290` and Classical `0.5s` `59/290`; Neural wins `c_let_dag_sharing` `20.0%` vs. `0–1%` and `cost_ge3_bithacks_ite` `35.0%` vs. `15–20%`, Hybrid `49.2%`), with **`218/218` (`100%`)** rewrites independently verified by Python Z3.
- **Live Mathlib-Free `.lean` Round-Trip (`python/tracett_lm/bridges/lean_io.py`):** Enforcing clean Zone-1 Stage-1 solving with fallback-gated Stage-2 `VerifiedLemmaBank`, `v3_self` solved **`14/16` (`87.5%`)** standalone `.lean` files in `22.8s`, with **`14/14` (`100%`)** exported `.lean` proofs independently passing `~/.elan/bin/lean` CLI verification with **`0` untrusted external axioms**.

### 4.6 Post-Exp 21 Kernel/Mask Hardening & Paired KV-Cache Audit (`Exp 21b` & `Exp 21c`, Zero Retraining)

- **Lean `TRY` Type-Check Fix + Exact-`BAN` Prefix-Trie Mask Hardening (`Exp 21b`, `checkpoints/exp21b_kernel_and_mask_fixes.json`):** Fixing `inl`/`inr`/`pair`/eliminator child type-checking + `Lean.Meta.check` on `TRY`/`LEARN` (`Elaborate.lean`, `Tactics.lean`), gating `Token::Eval` off on Lean plus position-0 dead-end opcodes (`FOCUS`/`IND`/`UNFOLD`), and adding exact-`BAN` prefix-trie duplicate blocking (`mask.rs` + `machine.rs`) lifted `v3_self` greedy `k=1` on **`Lean Extended 105` from `63/105 (60.0%) → 74/105 (70.5%)` (`+14/-3`, `p = 0.01273`, `0` tracked axioms across all `74` solves; `miniF2F.Algebra 1→8/8`, `Init.Data.Nat 15→21/24`, `dup_ban 133→13`)** and `Track-A OOD 180` to `155/180` (`dup_ban 17→0`, `0.00% E_TERM`) with zero retraining.
- **Paired `per_loop` vs. `shared_last` Arm B Ceiling Audit (`Exp 21c`, `checkpoints/exp21c_kv_cache_arm_b_audit.json`, `B ∈ {16, 64, 256}`, `R = 2→6`):** Re-evaluating `grpo_joint_ab_v3_self_looped_10m.pt` (`10.87M`, `wit_policy="latest_1"`) after `Exp 21b` established new all-time ceilings across every suite AND revealed a sharp track-level KV-cache asymmetry:
  - **Lean Extended `105` (`0` tracked axioms across ALL `80` solves):** Both `per_loop` (`1.14 GB`) and `shared_last` (`0.44 GB`) hit **`80/105` (`76.2%`, 95% CI `[67.2%, 83.3%]`, `64/89` pure `Init.*` + `8/8` `StateSpace.Inv` + `8/8` `miniF2F.Algebra` + `10/10` `Bool` + `23/24` `Nat`, `0` axioms)** — an exact dead heat (`+0/-0, p = 1.0`), **`+11` over `Exp 20` (`69/105`, `+15/-4`, `p = 0.01921`)**, and **`+9` above Classical Rule BFS (`71/105`)**.
  - **Track-A Frozen OOD `180`:** `per_loop` beats `shared_last` at every budget (`B=16: 148 vs. 141`, **`B=64: 161 vs. 150`, `+17/-6, p = 0.03469`**, **`B=256: 168/180 = 93.3%` [CI `88.7%–96.1%`] vs. `164/180`**, `+6` over `Exp 20`'s `162/180`) while finishing **`20%` faster** (`1,336.5s` vs. `1,655.9s`, `0.61 GB`, `0 dup_ban`, `0.02% E_TERM`).
  - **LLVM / Souper `52`:** `per_loop` leads at `B=16` (`24 vs. 22`) and `B=64` (`28 vs. 26`, `14%` faster, `1.37 GB`), while `B=256` ties statistically (`29/52 = 55.8%` `per_loop` vs. **`30/52 = 57.7%`** `shared_last`, `+2/-3, p = 1.0`; both beat `Exp 20`'s `28/52`).
  - **Souper `520` Hard Slices (`cost >= 3` + `cross_width`, `n = 320`, `B = 64`):** `per_loop` (`2.97 GB`, `17%` faster, `0.39%` vs. `1.23% E_TERM`) crushes `shared_last` (`97/320 = 30.3%` vs. `62/320 = 19.4%`, **`+35/-0`, `p = 5.82e-11`**; `B=16`: `91 vs. 39/320`, **`+52/-0`, `p = 4.44e-16`**) — lifting `cost_ge3_bithacks_ite` from **`42/120 (35.0%) → 77/120 (64.2%)`**, pushing the implied `<100ms` Hybrid Router ceiling on Souper `520` to **`238/520 (45.8%)`** (vs. Classical OE `0.5s` `183/520`), and proving `cross_width_zext_sext_trunc` (`0/100` in both) is purely a training-data gap (`BACKLOG §11.1`).

---

## 5. Complete Experiment Index & Reproduction Commands

| Exp | Report | JSON Artifact | Key Finding |
|---|---|---|---|
| **01** | [`01_stage1_sft_12l_256d.md`](experiments/01_stage1_sft_12l_256d.md) | — | Baseline `sft_v1` `89.0%` greedy (`0.00% E_TERM`); mental hex arithmetic bottleneck |
| **02** | [`02_milestone4_core_ablations.md`](experiments/02_milestone4_core_ablations.md) | — | 4 core ablations; naive GRPO causes `BACK` collapse (`8 → 0`), Sign-Aware preserves it |
| **03** | [`03_sft_v2_eval_offload_and_grpo_v2.md`](experiments/03_sft_v2_eval_offload_and_grpo_v2.md) | — | `EVAL` constant-folding offload jumps ID greedy `89% → 98%` |
| **04** | [`04_ood_rlvr_curriculum.md`](experiments/04_ood_rlvr_curriculum.md) | — | 3-rung gradual OOD RLVR lifts Rung-1 `71.4% → 79.5%`, cuts OOD `dup_ban` `-47%` |
| **05** | [`05_forced_recovery_3zone_wit.md`](experiments/05_forced_recovery_3zone_wit.md) | `exp05_forced_recovery.json` | 100% autonomous `BACK` + `98.5%` recovery (`0%` banned repeats) |
| **06** | [`06_matched_3zone_vs_flat_cot.md`](experiments/06_matched_3zone_vs_flat_cot.md) | `exp06_matched_depth_ablation.json` | Matched 3-Zone beats Flat CoT `+12 pp` at `k_fail = 4` (`2.47×` fewer toks, `2.9×` faster) |
| **07** | [`07_grpo_no_wit_ablation.md`](experiments/07_grpo_no_wit_ablation.md) | `exp07_fullset_eval.json` | Tight-CI split: `WIT` wins synthesis (`p=3e-5`), `no_wit` wins deep-prefix efficiency (`p=0.004`) |
| **08** | [`08_mudd_xsa_ablation.md`](experiments/08_mudd_xsa_ablation.md) | `exp08_mudd_xsa_ablation.json` | 2×2 factorial: `Plain 9.71M` beats `MUDD+XSA` on R1 (`p=0.023`), `1.62×` faster, `2.7×` less VRAM |
| **09** | [`09_track_b_sft_and_wit_ablation.md`](experiments/09_track_b_sft_and_wit_ablation.md) | `exp09_track_b_sft.json` | Track-B Lean 4 SFT: `5/5` Spec, `94.8%` ID, `WitPolicy::Latest(1)` Pareto win (`89%`, `-13%` toks) |
| **10** | [`10_track_b_grpo_and_lean_transfer.md`](experiments/10_track_b_grpo_and_lean_transfer.md) | `exp10_track_b_grpo.json` | Track-B GRPO lifts unseen Lean `Init 30` `46.7% → 70.0%` (`p=0.0156`, `0` pure axioms) |
| **11** | [`11_joint_track_a_and_b.md`](experiments/11_joint_track_a_and_b.md) | `exp11_joint_ab.json` | Single `9.71M` Joint A+B solves **9/9 Spec** + bidirectional OOD transfer (`p=0.00635`) |
| **12** | [`12_joint_ab_grpo.md`](experiments/12_joint_ab_grpo.md) | `exp12_joint_grpo.json` | Joint GRPO `v1` heals Rung-1 `70% → 80.7%` (`p=0.000275`) & holds `97.5%` Deep `k_fail=4` |
| **13** | [`13_test_time_compute_scaling.md`](experiments/13_test_time_compute_scaling.md) | `exp13_test_time_search.json` | `v1` search: Lean `Init 30` `80% → 90%`, `BFS-Tree` `17.6×` faster on Track-B OOD |
| **13b** | [`13b_reviewer_controls.md`](experiments/13b_reviewer_controls.md) | `exp13b_reviewer_controls.json` | Unmasked `0/1,149` discordant pairs; step-matched `3,920`-step Track-B decomposition |
| **14** | [`14_phase63_learn_eval_and_external_transfer.md`](experiments/14_phase63_learn_eval_and_external_transfer.md) | `exp14_phase63_results.json` | Witness `EVAL` doubles Track-A OOD (`17.8% → 43.3%`, `p=3.54e-9`); `52/105` Lean (`p=0.0213`) |
| **14b** | [`14b_v2_search_and_k4.md`](experiments/14b_v2_search_and_k4.md) | `exp14b_v2_search_and_k4.json` | `v2` Arm B breaks `50%` Track-A OOD (`91/180`, `p=0.0391` vs. Best-of-N) & `57/105` Lean |
| **15** | [`15_scaling_sweep.md`](experiments/15_scaling_sweep.md) | `exp15_scaling_and_search.json` | `3M→9.71M→28.4M` scaling, `28.4M` GRPO `98.6%/96.2%/99.0%` records, `58/105` Lean + `miniF2F` |
| **15b** | [`15b_failure_audit_and_mask_hardening.md`](experiments/15b_failure_audit_and_mask_hardening.md) | `exp15b_mask_hardening.json` | 6-mode audit, `mask.rs` hardening, & `Lean 105` refresh: `28.4M` greedy `34→47/105` (`p=0.00235`), `0.00%` Souper `E_TERM`, hardened Arm B `56/105` (`28M`) / `55/105` (`10M`) > Arm C `45/105` (`p=0.00342`) |
| **16** | [`16_classical_baselines.md`](experiments/16_classical_baselines.md) | `exp16_classical_baselines.json` | Classical & random baselines: Random `0/52`, `0/180`, `7/105`; neural Arm B beats OE `10s` on Track-A OOD (`91 vs 55, p=7e-5`) & `2×` at `B=16` on TB OOD (`120 vs 60`); OE dominates shallow Souper (`47/52`); `90/105` Lean union |
| **17** | [`17_llm_upper_bound.md`](experiments/17_llm_upper_bound.md) | `exp17_llm_upper_bound.json` | Local `Qwen3.5-4B/9B` Pareto benchmark: `9.71M` TraceTT beats `927×`-larger `9B` on Lean `105` (`49 vs 25, p=7.2e-4`), TA OOD (`25 vs 0, p=6e-8`), TB OOD (`41 vs 0, p=9e-13`) at `5–48×` lower latency & `16×` less VRAM; 3-Zone beats Flat-CoT even on `9B` (`7 vs 1/20` Lean, `p=0.03125`, `-23%` prompt toks) |
| **18** | [`18_looped_depth_ablation.md`](experiments/18_looped_depth_ablation.md) | `exp18_looped_depth.json` | `10.87M` Looped (`looped_1p_4r_1c_384d`): `1.84 GB` SFT / `3.29 GB` GRPO VRAM; SFT OOD leap (`72 vs 48/180, p=1.8e-4` TA OOD; `133/180` TB OOD record, `p=2.4e-4`); monotonic `R=2→8` Lean extrapolation (`48→52/105`); adaptive `R=2→6` Arm B sets **`58/105` (`50/89` pure `0`-ax)** record; `shared_last` KV cuts VRAM `2.0×–5.3×` with `0` loss |
| **19** | [`19_value_ban_mcts.md`](experiments/19_value_ban_mcts.md) | `exp19_value_ban_mcts.json` | `ProcessValueHead` (`66.7K`) + Transition-JEPA ablation + `Arm D` Stationary `BAN`-PUCT (`0/932,230` stale reads across `5,459` restarts): fixes `Arm C` on Track-A OOD (`90 vs 83/180, p=0.0391`) & Lean `105` (`54 vs 49/105, p=0.0625`, `1.61×` faster than Arm B); JEPA beats BCE-only on Lean (`+3/-0`) & Souper (`12/52` at `B=64`) |
| **20** | [`20_v3_flywheel_and_lemmas.md`](experiments/20_v3_flywheel_and_lemmas.md) | `exp20_v3_flywheel_and_lemmas.json` | `v3_self` pure from-scratch flywheel (`60.53M` tok, `0` LLM distill) + `180`-step Multi-`BAN` GRPO on `10.87M` Looped: new all-time records **99.0%** TA ID, **90.0%** R1, **85.6% greedy / 90.0% Arm B** TA OOD (`p=5e-19`), **40.4% greedy / 53.8% Arm B** Souper (`p=4e-4`), **60.0% greedy / 65.7% Arm B (`70/105` fallback bank)** Lean `105` (`0` pure ax, `0.35 GB` VRAM, ties Classical BFS `71/105`, `89/105` union); AST-overlap Recall@4 = `87.5%` skips `LLM-JEPA` |
| **21** | [`21_v1_systems_and_zero_axiom.md`](experiments/21_v1_systems_and_zero_axiom.md) | `exp21_v1_systems_and_zero_axiom.json` | Phase 7.4 real-world bridges & zero-axiom kernel: `520` Souper/LLVM IR peepholes `<100ms` Hybrid Router **`218/520` (`41.9%`, `p=5.9e-6` vs. OE `0.5s`, `218/218` Z3, `21/21` Lean `bv_decide` LRAT)**; Track-B `omega`/`grind`/`bv_decide` certifies `105/105` Lean gold + `65/105` `v3_self` (`8/8` `StateSpace.Inv`) with **`0` external axioms** (`9/9` CLI); `14/16` live `.lean` files verified by `lean` CLI (`0` axioms) |
| **21b** | — (see §4.6) | `exp21b_kernel_and_mask_fixes.json` | Zero-retraining kernel/mask hardening: Lean `TRY`/constructor `verifyExprType` + `Lean.Meta.check`, Lean `EVAL`/pos-0 gating, & exact-`BAN` prefix-trie blocking lift greedy `Lean 105` **`63→74/105` (`70.5%`, `+14/-3, p=0.0127`, `0` axioms, `dup_ban 133→13`)** & `TA OOD 180` `154→155/180` (`0 dup_ban`) |
| **21c** | — (see §4.6) | `exp21c_kv_cache_arm_b_audit.json` | Paired `per_loop` vs. `shared_last` Arm B (`R=2→6`) audit: new records **`80/105` (`76.2%`, `0` axioms, `+9` over Classical BFS)** Lean `105` (`per_loop`==`shared_last` exact tie, `0.44` vs. `1.14 GB`), **`168/180` (`93.3%`)** TA OOD (`per_loop > sl` at `B=64` `161 vs. 150, p=0.0347`, `20%` faster), **`29–30/52`** Souper `52`, and **`77 vs. 42/120` (`+35/-0, p=5.82e-11`)** `Souper 520` `cost_ge3_bithacks_ite` (implied hybrid **`238/520 = 45.8%`**) |

### Quick Reproduction

```bash
# Build Lean 4 server + verify all Rust (36) & CPU Python (169) unit/integration tests
(cd lean && lake build)
cargo test --offline -p tracett-core
CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -v

# Regenerate all 6 publication SVG figures directly from checkpoints/exp05..exp15*.json
.venv/bin/python experiments/make_figures.py

# Launch interactive Track-A + Lean 4 Language Workbench (http://127.0.0.1:8765)
.venv/bin/python -m tracett_lm.workbench --host 127.0.0.1 --port 8765
```
