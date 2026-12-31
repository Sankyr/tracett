"""Experiment 20 (Phase 7.3): `v3_self` Pure From-Scratch Verified Flywheel & Persistent 0-Axiom Lemma Bank.

Stages (all incremental & resumable into `checkpoints/exp20_v3_flywheel_and_lemmas.json`):
  1. `--stage harvest`:
       - Build expanded `data/track_a_v3/` (75k train, `cost == 0`, `ite+fold`, root `BACK @0`, `wit_policy="latest_1"`)
       - Build expanded `data/track_b_v3/` (36k train, `Not(Eq)` peeling, `4`-var prop, `cons_inj` diversity,
         `int_algebra_smt`, Zone-1 bank lemma selection, `wit_policy="latest_1"`)
       - Harvest strictly disjoint from-scratch frontier solves via our own `10.87M Looped v2` Arm B,
         `9.71M Plain v2` Arm D (`restart_budget=56` on Lean, no JEPA pre-ranking), and non-neural
         `classical.py` solvers (ZERO external/frontier LLM distillation; strict firewall enforcement)
       - Persist `data/lemma_bank_v3.jsonl` and merge into `data/joint_ab_v3_self/` (~65-80M tokens)
  2. `--stage eval`:
       - Full greedy scaling matrix for `v3_self` `10.87M Looped` SFT & GRPO (`R=4/6/8`, `shared_last`)
         paired against `v2` anchors (`exp15b`, `exp18`, `exp14b`, `exp15`)
       - Persistent 0-Axiom Lemma Bank compounding eval (without vs. with Zone-1 retrieved `L0..L3`)
         on the 10-theorem Compounding Suite and full `Lean Extended 105` (strict 0 pure axioms)
       - Compute-matched Test-Time Search (`Arm B` `R=2->6 shared_last` & `Arm D` `restart_budget=56`)
         at `B in {16, 64, 256}` across `Lean 105`, `Track-A OOD 180`, and `Souper 52`
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import random
import time
from typing import Any

import torch

from tracett_lm.baselines.classical import (
    run_classical_track_a_oe_wallclock,
    run_classical_track_b_bfs,
)
from tracett_lm.data.harvest import (
    HarvestedTrace,
    merge_v3_self_dataset,
    save_harvested_jsonl,
    verify_and_filter_traces,
    write_harvest_shard,
)
from tracett_lm.data.lemma_bank import (
    COMPOUNDING_RETRIEVAL_QUERIES,
    VerifiedLemmaBank,
    evaluate_retriever_recall_at_k,
)
from tracett_lm.data.track_a import generate_dataset as generate_track_a_dataset
from tracett_lm.data.track_b import (
    TRACK_B_V3_FAMILIES,
    generate_track_b_dataset,
    sample_track_b_problem,
)
from tracett_lm.eval.benchmarks.firewall import load_all_eval_exclusion_keys
from tracett_lm.eval.benchmarks.lean_transfer import (
    LEAN_EXTENDED_TRANSFER_BENCHMARK,
    PURE_LEAN_TRANSFER_FAMILIES,
)
from tracett_lm.eval.benchmarks.souper import SOUPER_TRANSFER_BENCHMARK
from tracett_lm.eval.benchmarks.spec import get_spec_problems
from tracett_lm.eval.runner import (
    build_disjoint_rung1_eval,
    build_forced_recovery_problems,
    evaluate_forced_recovery_condition,
    evaluate_policy_batched,
    load_eval_problems,
)
from tracett_lm.eval.metrics import mcnemar_exact, wilson_ci
from tracett_lm.model.checkpoint import load_checkpoint
from tracett_lm.model.value_head import ProcessValueHead, load_value_head
from tracett_lm.search.ban_escalation import run_arm_b_ban_escalation
from tracett_lm.search.ban_mcts import run_arm_d_ban_mcts
from tracett_lm.train.curricula import (
    _sample_train_cost0_identity,
    sample_rung1_problem,
    sample_rung2_problem,
    sample_rung3_problem,
    sample_tb_rung1_problem,
    sample_tb_rung2_problem,
    sample_tb_rung3_problem,
)

RESULTS_PATH = Path("checkpoints/exp20_v3_flywheel_and_lemmas.json")
EVAL_SEED = 202707


def _load_results(path: Path) -> dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"experiment": "exp20_v3_flywheel_and_lemmas", "zero_llm_distillation": True}


def _save_results(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _sample_disjoint_ta_frontier(n_total: int, seed: int, exclude_keys: set[str]) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    seen = set(exclude_keys)
    out: list[dict[str, Any]] = []
    idx = 0
    while len(out) < n_total and idx < n_total * 20:
        idx += 1
        u = rng.random()
        if u < 0.25:
            p = _sample_train_cost0_identity(rng, idx)
        elif u < 0.55:
            p = sample_rung1_problem(rng, idx)
        elif u < 0.85:
            p = sample_rung2_problem(rng, idx)
        else:
            p = sample_rung3_problem(rng, idx)
        k = "\n".join(p["setup_cmds"])
        if k in seen:
            continue
        seen.add(k)
        out.append({
            "id": f"hv_ta_{len(out):04d}_{p['family']}",
            "family": p["family"],
            "setup_cmds": list(p["setup_cmds"]),
        })
    return out


def _sample_disjoint_tb_frontier(n_total: int, seed: int, exclude_keys: set[str]) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    seen = set(exclude_keys)
    out: list[dict[str, Any]] = []
    idx = 0
    while len(out) < n_total and idx < n_total * 20:
        idx += 1
        u = rng.random()
        if u < 0.30:
            p = sample_tb_rung1_problem(rng, idx)
        elif u < 0.60:
            p = sample_tb_rung2_problem(rng, idx)
        elif u < 0.75:
            p = sample_tb_rung3_problem(rng, idx)
        else:
            fam = rng.choice(["nat_comm_via_lemma", "list_map_fold_rev", "int_algebra_smt", "prop_logic"])
            sp = sample_track_b_problem(fam, rng)
            p = {"id": f"tb_v3_{fam}_{idx:04d}", "family": fam, "setup_cmds": list(sp.setup_cmds)}
        k = "\n".join(p["setup_cmds"])
        if k in seen:
            continue
        seen.add(k)
        out.append({
            "id": f"hv_tb_{len(out):04d}_{p['family']}",
            "family": p["family"],
            "setup_cmds": list(p["setup_cmds"]),
        })
    return out


def _extract_traces_from_report(
    report: Any,
    problems: list[dict[str, Any]],
    *,
    backend: str,
    source: str,
) -> list[HarvestedTrace]:
    rep_d = report.to_dict() if hasattr(report, "to_dict") else report
    by_id = {p["id"]: p for p in problems}
    traces: list[HarvestedTrace] = []
    outcomes = rep_d.get("problem_outcomes") or rep_d.get("outcomes") or []
    for o in outcomes:
        if not o.get("passed"):
            continue
        wcmds = o.get("winning_cmds")
        if not wcmds:
            continue
        p = by_id.get(o["id"])
        if p is None:
            continue
        traces.append(
            HarvestedTrace(
                problem_id=p["id"],
                family=p["family"],
                backend=backend,
                source=source,
                setup_cmds=list(p["setup_cmds"]),
                solver_cmds=list(wcmds),
                tracked_axiom_count=int(o.get("pure_tracked_axioms", 0)),
            )
        )
    return traces


def run_harvest_stage(results: dict[str, Any], *, device: str = "cuda", skip_procedural: bool = False) -> None:
    t0_all = time.time()
    print("=== Phase 7.3 Harvest Stage (100% Pure From-Scratch, Zero LLM Distillation) ===", flush=True)

    # 1. Expanded Track-A v3 procedural shard (~75k problems -> ~46M tokens)
    ta_dir = Path("data/track_a_v3")
    if not skip_procedural or not (ta_dir / "train.pt").exists():
        print("[1/5] Generating data/track_a_v3 (75,000 train, 1,500 val, wit_policy=latest_1)...", flush=True)
        t0 = time.time()
        ta_meta = generate_track_a_dataset(
            out_dir=ta_dir,
            n_train=75000,
            n_val=1500,
            n_eval=0,
            seed=7301,
            mistake_prob=0.55,
            smt_mistake_prob=0.50,
            use_fold_eval=True,
            exclude_eval_paths=[
                "data/sft_v1/eval_problems.jsonl",
                "data/sft_v2/ood_eval_problems.jsonl",
            ],
            trace_format="three_zone",
            wit_policy="latest_1",
            wit_eval_prob=0.35,
            chained_eval_prob=0.35,
            workers=6,
        )
        (ta_dir / "meta.json").write_text(json.dumps(ta_meta, indent=2), encoding="utf-8")
        print(
            f"  track_a_v3 done in {time.time()-t0:.1f}s: "
            f"{ta_meta['train']['num_tokens']:,} train tokens ({ta_meta['train']['num_segments']:,} segs)",
            flush=True,
        )
        results["track_a_v3_meta"] = ta_meta
        _save_results(RESULTS_PATH, results)

    # 2. Expanded Track-B v3 procedural shard (~36k problems -> ~19-22M tokens)
    tb_dir = Path("data/track_b_v3")
    if not skip_procedural or not (tb_dir / "train.pt").exists():
        print("[2/5] Generating data/track_b_v3 (36,000 train, 900 val, v3 families, wit_policy=latest_1)...", flush=True)
        t0 = time.time()
        tb_meta = generate_track_b_dataset(
            out_dir=tb_dir,
            n_train=36000,
            n_val=900,
            n_eval=0,
            n_ood_eval=0,
            seed=7302,
            mistake_prob=0.50,
            trace_format="three_zone",
            wit_policy="latest_1",
            workers=8,
            include_v3_families=True,
            exclude_eval_paths=[
                "data/track_b_v1/eval_problems.jsonl",
                "data/track_b_v1/ood_eval_problems.jsonl",
            ],
        )
        (tb_dir / "meta.json").write_text(json.dumps(tb_meta, indent=2), encoding="utf-8")
        print(
            f"  track_b_v3 done in {time.time()-t0:.1f}s: "
            f"{tb_meta['train']['num_tokens']:,} train tokens ({tb_meta['train']['num_segments']:,} segs)",
            flush=True,
        )
        results["track_b_v3_meta"] = tb_meta
        _save_results(RESULTS_PATH, results)

    # 3. Pure From-Scratch Verified Frontier Self-Harvesting (Arm B + Arm D + Classical, ZERO LLM!)
    print("[3/5] Running pure from-scratch frontier harvesting (Arm B + Arm D + Classical)...", flush=True)
    exclude_keys = load_all_eval_exclusion_keys(include_default_jsonls=True)
    ta_frontier = _sample_disjoint_ta_frontier(240, seed=73101, exclude_keys=exclude_keys)
    tb_frontier = _sample_disjoint_tb_frontier(200, seed=73102, exclude_keys=exclude_keys)
    print(
        f"  Sampled {len(ta_frontier)} disjoint Track-A & {len(tb_frontier)} disjoint Track-B frontier problems "
        f"(firewall keys: {len(exclude_keys)})",
        flush=True,
    )

    candidates: list[HarvestedTrace] = []
    harvest_solver_summary: dict[str, Any] = {}

    # 3a. 10.87M Looped v2 Arm B (R=4, shared_last, B=32)
    print(f"  [3a] 10.87M Looped v2 Arm B (R=4, shared_last, B=32) on TA {len(ta_frontier)} + TB {len(tb_frontier)}...", flush=True)
    looped_m, _ = load_checkpoint("checkpoints/grpo_joint_ab_v2_looped_10m.pt", device=device)
    rep_ta_b = run_arm_b_ban_escalation(
        looped_m,
        ta_frontier,
        backend="track_a",
        wit_policy="latest_1",
        budgets=(32,),
        max_cmd_tokens=140,
        device=device,
        seed=73201,
        num_loops=4,
        kv_cache_mode="shared_last",
        batch_problems=32,
    )
    tr_ta_b = _extract_traces_from_report(rep_ta_b, ta_frontier, backend="track_a", source="arm_b_looped")
    candidates.extend(tr_ta_b)
    harvest_solver_summary["ta_arm_b_looped"] = {"solved": len(tr_ta_b), "total": len(ta_frontier), "dt_s": round(rep_ta_b["elapsed_s"], 1)}
    print(f"    TA Arm B Looped: {len(tr_ta_b)}/{len(ta_frontier)} solved in {rep_ta_b['elapsed_s']:.1f}s", flush=True)

    rep_tb_b = run_arm_b_ban_escalation(
        looped_m,
        tb_frontier,
        backend="lean",
        wit_policy="latest_1",
        budgets=(32,),
        max_cmd_tokens=140,
        device=device,
        seed=73202,
        num_loops=4,
        kv_cache_mode="shared_last",
        batch_problems=24,
    )
    tr_tb_b = _extract_traces_from_report(rep_tb_b, tb_frontier, backend="lean", source="arm_b_looped")
    candidates.extend(tr_tb_b)
    harvest_solver_summary["tb_arm_b_looped"] = {"solved": len(tr_tb_b), "total": len(tb_frontier), "dt_s": round(rep_tb_b["elapsed_s"], 1)}
    print(f"    TB Arm B Looped: {len(tr_tb_b)}/{len(tb_frontier)} solved in {rep_tb_b['elapsed_s']:.1f}s", flush=True)
    del looped_m
    _clear_cuda()

    # 3b. 9.71M Plain v2 + ValueHead Arm D (B=32/48, Lean restart_budget=48, NO JEPA pre-ranking!)
    print("  [3b] 9.71M Plain v2 Arm D (no JEPA pre-rank, Lean restart_budget=48)...", flush=True)
    plain_m, _ = load_checkpoint("checkpoints/grpo_joint_ab_v2_plain_12l_256d.pt", device=device)
    vh, _ = load_value_head("checkpoints/value_head_jepa.pt", device=device)
    rep_ta_d = run_arm_d_ban_mcts(
        plain_m,
        vh,
        ta_frontier[:160],
        backend="track_a",
        jepa=None,
        wit_policy="latest_1",
        budgets=(32,),
        restart_budget=24,
        batch_problems=24,
        device=device,
        seed=73203,
    )
    tr_ta_d = _extract_traces_from_report(rep_ta_d, ta_frontier[:160], backend="track_a", source="arm_d")
    candidates.extend(tr_ta_d)
    harvest_solver_summary["ta_arm_d"] = {"solved": len(tr_ta_d), "total": 160, "dt_s": round(rep_ta_d["elapsed_s"], 1)}
    print(f"    TA Arm D: {len(tr_ta_d)}/160 solved in {rep_ta_d['elapsed_s']:.1f}s", flush=True)

    rep_tb_d = run_arm_d_ban_mcts(
        plain_m,
        vh,
        tb_frontier[:140],
        backend="lean",
        jepa=None,
        wit_policy="latest_1",
        budgets=(48,),
        restart_budget=48,
        batch_problems=16,
        device=device,
        seed=73204,
    )
    tr_tb_d = _extract_traces_from_report(rep_tb_d, tb_frontier[:140], backend="lean", source="arm_d")
    candidates.extend(tr_tb_d)
    harvest_solver_summary["tb_arm_d"] = {"solved": len(tr_tb_d), "total": 140, "dt_s": round(rep_tb_d["elapsed_s"], 1)}
    print(f"    TB Arm D: {len(tr_tb_d)}/140 solved in {rep_tb_d['elapsed_s']:.1f}s", flush=True)
    del plain_m, vh
    _clear_cuda()

    # 3c. Non-neural classical.py solvers on disjoint frontier slices (CPU)
    print("  [3c] Non-neural classical.py solvers on disjoint frontier slices...", flush=True)
    rep_ta_cl = run_classical_track_a_oe_wallclock(
        ta_frontier[:200],
        time_limits_s=(0.25,),
        wit_policy="latest_1",
    )
    rep_ta_cl_d = rep_ta_cl.to_dict() if hasattr(rep_ta_cl, "to_dict") else rep_ta_cl
    tr_ta_cl = _extract_traces_from_report(rep_ta_cl_d, ta_frontier[:200], backend="track_a", source="classical_ta")
    candidates.extend(tr_ta_cl)
    harvest_solver_summary["ta_classical"] = {"solved": len(tr_ta_cl), "total": 200, "dt_s": round(rep_ta_cl_d["elapsed_s"], 1)}
    print(f"    TA Classical OE: {len(tr_ta_cl)}/200 solved in {rep_ta_cl_d['elapsed_s']:.1f}s", flush=True)

    rep_tb_cl = run_classical_track_b_bfs(
        tb_frontier[:140],
        budgets=(48,),
        time_limits_s=(0.35,),
        wit_policy="latest_1",
    )
    rep_tb_cl_d = rep_tb_cl.to_dict() if hasattr(rep_tb_cl, "to_dict") else rep_tb_cl
    tr_tb_cl = _extract_traces_from_report(rep_tb_cl_d, tb_frontier[:140], backend="lean", source="classical_tb")
    candidates.extend(tr_tb_cl)
    harvest_solver_summary["tb_classical"] = {"solved": len(tr_tb_cl), "total": 140, "dt_s": round(rep_tb_cl_d["elapsed_s"], 1)}
    print(f"    TB Classical BFS: {len(tr_tb_cl)}/140 solved in {rep_tb_cl_d['elapsed_s']:.1f}s", flush=True)

    # 4. Strict kernel verification, firewall filtering, 0-axiom audit, & persistent Lemma Bank update
    print(f"[4/5] Verifying & filtering {len(candidates)} harvested candidate traces...", flush=True)
    bank = VerifiedLemmaBank.with_core_seeds(verify=True)
    accepted, hv_stats = verify_and_filter_traces(
        candidates,
        wit_policy="latest_1",
        rolled_back_weight=0.0,
        max_traces_per_problem=2,
        lemma_bank=bank,
        workers=4,
    )
    bank_path = Path("data/lemma_bank_v3.jsonl")
    bank.save(bank_path)
    retriever_gate = evaluate_retriever_recall_at_k(bank, top_k=4)

    hv_dir = Path("data/harvest_v3_self")
    save_harvested_jsonl([tr for tr, _ in accepted], hv_dir / "harvested_verified.jsonl")
    hv_shard_meta = write_harvest_shard(accepted, hv_dir / "train.pt", stats=hv_stats, wit_policy="latest_1")
    print(
        f"  Verified harvest: {hv_stats['accepted']}/{hv_stats['total_candidates']} accepted "
        f"(firewall_rej={hv_stats['firewall_rejected']}, axiom_rej={hv_stats['axiom_rejected']}, "
        f"recovery={hv_stats['accepted_recovery']}, eval={hv_stats['accepted_eval']}, "
        f"learn={hv_stats['accepted_learn']}, new_bank_lemmas={hv_stats['harvested_lemmas']})",
        flush=True,
    )
    print(
        f"  Lemma Bank ({len(bank)} verified 0-axiom lemmas) AST-overlap Recall@4 = "
        f"{retriever_gate['micro_recall_at_k']*100:.1f}% (passes 80% LLM-JEPA skip gate: {retriever_gate['passes_80pct_gate']})",
        flush=True,
    )

    # 5. Merge into `data/joint_ab_v3_self/` (~65-80M tokens)
    print("[5/5] Merging data/joint_ab_v3_self/...", flush=True)
    merged_meta = merge_v3_self_dataset(
        track_a_dir=ta_dir,
        track_b_dir=tb_dir,
        out_dir="data/joint_ab_v3_self",
        harvest_shard_path=hv_dir / "train.pt",
        track_b_weight_scale=2.2,
        harvest_weight_scale=1.5,
        harvest_repeat=8,
        seed=42,
    )
    print(
        f"  joint_ab_v3_self ready: {merged_meta['train']['num_tokens']:,} train tokens "
        f"({merged_meta['train']['num_segments']:,} segs, TB mass={merged_meta['train']['track_b_mass_fraction']*100:.1f}%), "
        f"{merged_meta['val']['num_tokens']:,} val tokens | total harvest time {time.time()-t0_all:.1f}s",
        flush=True,
    )

    results["harvest"] = {
        "solver_summary": harvest_solver_summary,
        "verify_stats": hv_stats,
        "harvest_shard_meta": hv_shard_meta,
        "lemma_bank_path": str(bank_path),
        "lemma_bank_size": len(bank),
        "retriever_recall_gate": retriever_gate,
        "joint_ab_v3_self_meta": merged_meta,
        "elapsed_s": round(time.time() - t0_all, 1),
    }
    _save_results(RESULTS_PATH, results)


def _load_stratified(jsonl_path: str | Path, per_family: int) -> list[dict[str, Any]]:
    rows = load_eval_problems(jsonl_path)
    counts: dict[str, int] = {}
    out: list[dict[str, Any]] = []
    for r in rows:
        fam = r["family"]
        if counts.get(fam, 0) < per_family:
            out.append(r)
            counts[fam] = counts.get(fam, 0) + 1
    return out


def _eval_greedy_suite(
    model: Any,
    problems: list[dict[str, Any]],
    *,
    backend: str,
    device: str,
    max_turns: int,
    num_loops: int | None = None,
    kv_cache_mode: str | None = None,
) -> dict[str, Any]:
    raw = getattr(model, "_orig_mod", model)
    orig_loops = getattr(raw.config, "num_loops", 1)
    orig_kv = getattr(raw.config, "kv_cache_mode", "per_loop")
    if num_loops is not None:
        raw.config.num_loops = int(num_loops)
    if kv_cache_mode is not None:
        raw.config.kv_cache_mode = str(kv_cache_mode)
    t0 = time.time()
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    try:
        res = evaluate_policy_batched(
            raw,
            problems,
            k=1,
            temperature=0.0,
            device=device,
            max_turns=max_turns,
            max_cmd_tokens=140,
            batch_problems=25 if backend == "track_a" else 16,
            return_outcomes=True,
            backend=backend,
            wit_policy="latest_1",
            seed=EVAL_SEED,
        )
    finally:
        raw.config.num_loops = orig_loops
        raw.config.kv_cache_mode = orig_kv

    elapsed_s = round(time.time() - t0, 2)
    peak_vram = (
        round(torch.cuda.max_memory_allocated() / 1e9, 3)
        if torch.cuda.is_available() and str(device).startswith("cuda")
        else 0.0
    )
    outcomes = res.get("problem_outcomes") or res.get("outcomes") or []
    pure_total = 0
    pure_solved = 0
    pure_axioms = 0
    for o in outcomes:
        fam = o["family"]
        is_pure = backend == "lean" and (fam in PURE_LEAN_TRANSFER_FAMILIES)
        if is_pure:
            pure_total += 1
            ax = int(o.get("tracked_axiom_count", 0))
            if o["passed"] and ax > 0:
                o["passed"] = False
                pure_axioms += ax
            if o["passed"]:
                pure_solved += 1
    solved = sum(1 for o in outcomes if o["passed"])
    n = len(outcomes)
    lo, hi = wilson_ci(solved, n)
    res["solved"] = solved
    res["total"] = n
    res["pass_at_1"] = round(solved / float(max(1, n)), 4)
    res["wilson_95"] = [round(lo, 4), round(hi, 4)]
    res["pure_total"] = pure_total
    res["pure_solved"] = pure_solved
    res["pure_axioms"] = pure_axioms
    res["elapsed_s"] = elapsed_s
    res["peak_vram_gb"] = peak_vram
    return res


def run_eval_stage(
    results: dict[str, Any],
    *,
    ckpt_path: str,
    tag: str,
    device: str = "cuda",
    run_search: bool = True,
    value_head_path: str | None = None,
) -> None:
    print(f"=== Phase 7.3 Eval Stage: {tag} ({ckpt_path}) ===", flush=True)
    evals = results.setdefault("evals", {})
    entry = evals.setdefault(tag, {"checkpoint": ckpt_path})

    # Load frozen benchmark suites (exact same seeds/slices as Exp 14b/15/15b/18/19)
    spec_ta = get_spec_problems(backend="track_a")
    spec_tb = get_spec_problems(backend="lean")
    ta_id500 = _load_stratified("data/sft_v1/eval_problems.jsonl", 125)
    ta_r1_exclude = load_all_eval_exclusion_keys(
        extra_jsonl_paths=["data/sft_v1/eval_problems.jsonl", "data/sft_v2/ood_eval_problems.jsonl"],
        include_default_jsonls=False,
    )
    ta_r1_140 = build_disjoint_rung1_eval(
        per_template=20,
        exclude_keys=ta_r1_exclude,
        seed=EVAL_SEED,
    )
    ta_ood180 = load_eval_problems("data/sft_v2/ood_eval_problems.jsonl")
    souper52 = list(SOUPER_TRANSFER_BENCHMARK)
    ta_k4_200 = build_forced_recovery_problems(
        "data/sft_v1/eval_problems.jsonl",
        n_problems=200,
        n_failures=4,
        family_targets={
            "unary_bithack": 50,
            "multi_arg_dag": 50,
            "cross_width": 50,
            "modular_cut": 50,
        },
        seed=EVAL_SEED,
    )
    tb_id500 = _load_stratified("data/track_b_v1/eval_problems.jsonl", 125)
    tb_ood180 = load_eval_problems("data/track_b_v1/ood_eval_problems.jsonl")
    lean105 = list(LEAN_EXTENDED_TRANSFER_BENCHMARK)

    model, _ = load_checkpoint(ckpt_path, device=device)
    is_looped = bool(getattr(model, "is_looped", False))
    default_loops = int(getattr(model.config, "num_loops", 4)) if is_looped else None
    kv_mode = "shared_last" if is_looped else None

    # 1. Full Greedy Matrix (R=4 shared_last for looped, default for plain)
    greedy_jobs = [
        ("spec_ta_4", spec_ta, "track_a", 16),
        ("spec_tb_5", spec_tb, "lean", 24),
        ("ta_id_500", ta_id500, "track_a", 14),
        ("ta_r1_140", ta_r1_140, "track_a", 14),
        ("ta_ood_180", ta_ood180, "track_a", 14),
        ("souper_52", souper52, "track_a", 14),
        ("tb_id_500", tb_id500, "lean", 24),
        ("tb_ood_180", tb_ood180, "lean", 24),
        ("lean_105", lean105, "lean", 24),
    ]
    greedy_res = entry.setdefault("greedy", {})
    for key, probs, back, mt in greedy_jobs:
        if key in greedy_res:
            print(f"  [skip cached] greedy {key}: {greedy_res[key]['solved']}/{greedy_res[key]['total']}", flush=True)
            continue
        r = _eval_greedy_suite(
            model, probs, backend=back, device=device, max_turns=mt, num_loops=default_loops, kv_cache_mode=kv_mode
        )
        greedy_res[key] = r
        extra = f" (pure {r['pure_solved']}/{r['pure_total']}, ax={r['pure_axioms']})" if back == "lean" and r["pure_total"] else ""
        print(
            f"  [greedy] {key:12s}: {r['solved']:3d}/{r['total']:3d} ({r['pass_at_1']*100:5.1f}%){extra} "
            f"| {r['elapsed_s']:.1f}s | {r['peak_vram_gb']:.2f}GB",
            flush=True,
        )
        _save_results(RESULTS_PATH, results)

    # Track-A Deep k_fail = 4 (n=200) guardrail
    if "ta_k4_200" not in greedy_res:
        raw_m = getattr(model, "_orig_mod", model)
        orig_l = getattr(raw_m.config, "num_loops", 1)
        orig_kv = getattr(raw_m.config, "kv_cache_mode", "per_loop")
        if default_loops is not None:
            raw_m.config.num_loops = int(default_loops)
        if kv_mode is not None:
            raw_m.config.kv_cache_mode = str(kv_mode)
        t_k4 = time.time()
        try:
            r_k4 = evaluate_forced_recovery_condition(
                raw_m,
                ta_k4_200,
                entry="post_back",
                condition="three_zone_wit",
                k=1,
                temperature=0.0,
                device=device,
                max_turns=14,
                max_cmd_tokens=140,
                batch_problems=25,
                return_outcomes=True,
                backend="track_a",
                wit_policy="latest_1",
                seed=EVAL_SEED,
            )
        finally:
            raw_m.config.num_loops = orig_l
            raw_m.config.kv_cache_mode = orig_kv
        r_k4["elapsed_s"] = round(time.time() - t_k4, 2)
        k4_out = r_k4.get("problem_outcomes") or r_k4.get("outcomes") or []
        solved_k4 = sum(1 for o in k4_out if o["passed"])
        tot_k4 = len(k4_out)
        r_k4["solved"] = solved_k4
        r_k4["total"] = tot_k4
        r_k4["pass_at_1"] = round(solved_k4 / float(max(1, tot_k4)), 4)
        lo, hi = wilson_ci(solved_k4, tot_k4)
        r_k4["wilson_95"] = [round(lo, 4), round(hi, 4)]
        greedy_res["ta_k4_200"] = r_k4
        print(
            f"  [greedy] {'ta_k4_200':12s}: {solved_k4:3d}/{tot_k4:3d} ({r_k4['pass_at_1']*100:5.1f}%) "
            f"| repeat_wrong={r_k4.get('repeat_wrong_rate', 0)*100:.1f}% | {r_k4['elapsed_s']:.1f}s",
            flush=True,
        )
        _save_results(RESULTS_PATH, results)

    # 2. Looped Zero-Shot Depth Extrapolation on Lean 105 & TA OOD 180 (R in {2, 4, 6, 8})
    if is_looped:
        depth_res = entry.setdefault("depth_extrap", {})
        for r_loops in (2, 6, 8):
            dkey = f"lean_105_R{r_loops}"
            if dkey not in depth_res:
                r = _eval_greedy_suite(
                    model, lean105, backend="lean", device=device, max_turns=24, num_loops=r_loops, kv_cache_mode="shared_last"
                )
                depth_res[dkey] = r
                print(
                    f"  [depth R={r_loops}] lean_105: {r['solved']}/{r['total']} "
                    f"(pure {r['pure_solved']}/{r['pure_total']}, ax={r['pure_axioms']}) | {r['elapsed_s']:.1f}s",
                    flush=True,
                )
                _save_results(RESULTS_PATH, results)

    # 3. Persistent 0-Axiom Lemma Bank Compounding Eval (without vs. with Zone-1 retrieved L0..L3)
    bank_path = Path("data/lemma_bank_v3.jsonl")
    bank = VerifiedLemmaBank.load(bank_path) if bank_path.exists() else VerifiedLemmaBank.with_core_seeds(verify=False)
    bank_res = entry.setdefault("lemma_bank_eval", {})

    # 3a. 10-theorem Compounding Suite (greedy + Arm B B=64)
    comp_base = [
        {"id": q["id"], "family": "Init.Data.Nat" if "nat" in q["id"] else ("Init.Data.List" if "list" in q["id"] else ("Init.Data.Bool" if "bool" in q["id"] else "Init.Core.Prop")), "setup_cmds": list(q["setup_cmds"])}
        for q in COMPOUNDING_RETRIEVAL_QUERIES
    ]
    comp_aug = []
    for p in comp_base:
        aug_setup, binds = bank.inject_lemmas_into_setup(p["setup_cmds"], top_k=4, verify=True)
        comp_aug.append({**p, "setup_cmds": aug_setup, "injected_lemmas": [b[1].name for b in binds]})

    if "comp10_greedy_no_bank" not in bank_res:
        bank_res["comp10_greedy_no_bank"] = _eval_greedy_suite(
            model, comp_base, backend="lean", device=device, max_turns=24, num_loops=default_loops, kv_cache_mode=kv_mode
        )
        bank_res["comp10_greedy_with_bank"] = _eval_greedy_suite(
            model, comp_aug, backend="lean", device=device, max_turns=24, num_loops=default_loops, kv_cache_mode=kv_mode
        )
        print(
            f"  [Lemma Bank Comp10 Greedy] no_bank={bank_res['comp10_greedy_no_bank']['solved']}/10 "
            f"vs with_bank={bank_res['comp10_greedy_with_bank']['solved']}/10 "
            f"(ax={bank_res['comp10_greedy_with_bank']['pure_axioms']})",
            flush=True,
        )
        _save_results(RESULTS_PATH, results)

    if "comp10_arm_b64_with_bank" not in bank_res:
        bank_res["comp10_arm_b64_no_bank"] = run_arm_b_ban_escalation(
            model, comp_base, backend="lean", wit_policy="latest_1", budgets=(16, 64),
            max_cmd_tokens=140, device=device, seed=EVAL_SEED,
            num_loops=2 if is_looped else None, num_loops_post_ban=6 if is_looped else None,
            kv_cache_mode=kv_mode, batch_problems=10,
        )
        bank_res["comp10_arm_b64_with_bank"] = run_arm_b_ban_escalation(
            model, comp_aug, backend="lean", wit_policy="latest_1", budgets=(16, 64),
            max_cmd_tokens=140, device=device, seed=EVAL_SEED,
            num_loops=2 if is_looped else None, num_loops_post_ban=6 if is_looped else None,
            kv_cache_mode=kv_mode, batch_problems=10,
        )
        print(
            f"  [Lemma Bank Comp10 Arm B B=64] no_bank={bank_res['comp10_arm_b64_no_bank']['at_budget']['64']['pass_count']}/10 "
            f"vs with_bank={bank_res['comp10_arm_b64_with_bank']['at_budget']['64']['pass_count']}/10",
            flush=True,
        )
        _save_results(RESULTS_PATH, results)

    # 3b. Full Lean Extended 105 with Zone-1 retrieved 0-axiom lemmas (strict self-match exclusion!)
    lean105_aug = []
    n_injected_lean = 0
    for p in lean105:
        if p["family"] in PURE_LEAN_TRANSFER_FAMILIES:
            aug_setup, binds = bank.inject_lemmas_into_setup(p["setup_cmds"], top_k=4, verify=True)
            if binds:
                n_injected_lean += 1
            lean105_aug.append({**p, "setup_cmds": aug_setup, "injected_lemmas": [b[1].name for b in binds]})
        else:
            lean105_aug.append(dict(p))

    if "lean105_greedy_with_bank" not in bank_res:
        r_lb = _eval_greedy_suite(
            model, lean105_aug, backend="lean", device=device, max_turns=24, num_loops=default_loops, kv_cache_mode=kv_mode
        )
        r_lb["num_problems_injected"] = n_injected_lean
        bank_res["lean105_greedy_with_bank"] = r_lb
        base_po = greedy_res["lean_105"].get("problem_outcomes") or greedy_res["lean_105"].get("outcomes") or []
        bank_po = r_lb.get("problem_outcomes") or r_lb.get("outcomes") or []
        base_pass = [bool(o["passed"]) for o in base_po]
        bank_pass = [bool(o["passed"]) for o in bank_po]
        b_imp = sum(1 for a, b in zip(base_pass, bank_pass) if (not a) and b)
        a_reg = sum(1 for a, b in zip(base_pass, bank_pass) if a and (not b))
        mcn_raw = mcnemar_exact(base_pass, bank_pass)
        mcn = {
            "b_only_improved": b_imp,
            "a_only_regressed": a_reg,
            "p_value": round(float(mcn_raw["p_value"] if isinstance(mcn_raw, dict) else mcn_raw), 6),
        }
        bank_res["lean105_greedy_mcnemar"] = mcn
        base_s = sum(base_pass)
        print(
            f"  [Lemma Bank Lean105 Greedy] {base_s}/105 -> {r_lb['solved']}/105 "
            f"(pure {r_lb['pure_solved']}/{r_lb['pure_total']}, ax={r_lb['pure_axioms']}, "
            f"injected={n_injected_lean}, McNemar +{mcn['b_only_improved']}/-{mcn['a_only_regressed']} p={mcn['p_value']:.4f})",
            flush=True,
        )
        _save_results(RESULTS_PATH, results)

    # 4. Compute-Matched Test-Time Search (B in {16, 64, 256})
    if run_search:
        search_res = entry.setdefault("search", {})
        search_jobs = [
            ("arm_b_lean_105", lean105, "lean", 24),
            ("arm_b_ta_ood_180", ta_ood180, "track_a", 32),
            ("arm_b_souper_52", souper52, "track_a", 32),
        ]
        for skey, probs, back, bs in search_jobs:
            if skey in search_res:
                print(f"  [skip cached] {skey}: B256={search_res[skey]['at_budget']['256']['pass_count']}/{len(probs)}", flush=True)
                continue
            rep = run_arm_b_ban_escalation(
                model,
                probs,
                backend=back,
                wit_policy="latest_1",
                budgets=(16, 64, 256),
                max_cmd_tokens=140,
                device=device,
                seed=EVAL_SEED,
                num_loops=2 if is_looped else None,
                num_loops_post_ban=6 if is_looped else None,
                kv_cache_mode=kv_mode,
                batch_problems=bs,
            )
            search_res[skey] = rep
            b16 = rep["at_budget"]["16"]["pass_count"]
            b64 = rep["at_budget"]["64"]["pass_count"]
            b256 = rep["at_budget"]["256"]["pass_count"]
            print(
                f"  [search] {skey:22s}: B16={b16:3d} B64={b64:3d} B256={b256:3d}/{len(probs)} "
                f"| {rep['elapsed_s']:.1f}s | {rep['peak_vram_gb']:.2f}GB",
                flush=True,
            )
            _save_results(RESULTS_PATH, results)

        # Fallback-gated Zone-1 Lemma Bank search: inject retrieved 0-axiom lemmas ONLY on
        # pure Lean 105 theorems that clean `arm_b_lean_105` failed to solve!
        if "arm_b_lean_105_fallback_bank" not in search_res and "arm_b_lean_105" in search_res:
            solved_clean_ids = {
                o["id"]
                for o in search_res["arm_b_lean_105"].get("problem_outcomes", [])
                if o.get("passed")
            }
            fallback_probs = [
                p for p in lean105_aug
                if (p["id"] not in solved_clean_ids) and p.get("injected_lemmas")
            ]
            if fallback_probs:
                rep_fb = run_arm_b_ban_escalation(
                    model,
                    fallback_probs,
                    backend="lean",
                    wit_policy="latest_1",
                    budgets=(16, 64, 256),
                    max_cmd_tokens=140,
                    device=device,
                    seed=EVAL_SEED + 7,
                    num_loops=2 if is_looped else None,
                    num_loops_post_ban=6 if is_looped else None,
                    kv_cache_mode=kv_mode,
                    batch_problems=24,
                )
                search_res["arm_b_lean_105_fallback_bank"] = rep_fb
                fb_solved = rep_fb["at_budget"]["256"]["pass_count"]
                print(
                    f"  [search] {'arm_b_lean_105_fallback':22s}: +{fb_solved}/{len(fallback_probs)} extra solves "
                    f"(combined {len(solved_clean_ids) + fb_solved}/105) | {rep_fb['elapsed_s']:.1f}s",
                    flush=True,
                )
                _save_results(RESULTS_PATH, results)

        # Optional Arm D with Lean restart_budget=56 (no JEPA pre-ranking) if matching ValueHead provided
        if value_head_path and Path(value_head_path).exists():
            vh, _ = load_value_head(value_head_path, device=device)
            arm_d_jobs = [
                ("arm_d_lean_105", lean105, "lean", 56, 16),
                ("arm_d_ta_ood_180", ta_ood180, "track_a", 24, 24),
                ("arm_d_souper_52", souper52, "track_a", 24, 24),
            ]
            for skey, probs, back, rb, bs in arm_d_jobs:
                if skey in search_res:
                    continue
                rep = run_arm_d_ban_mcts(
                    model,
                    vh,
                    probs,
                    backend=back,
                    jepa=None,
                    wit_policy="latest_1",
                    budgets=(16, 64, 256),
                    restart_budget=rb,
                    batch_problems=bs,
                    device=device,
                    seed=EVAL_SEED,
                    num_loops=default_loops,
                    kv_cache_mode=kv_mode,
                )
                search_res[skey] = rep
                b16 = rep["at_budget"]["16"]["pass_count"]
                b64 = rep["at_budget"]["64"]["pass_count"]
                b256 = rep["at_budget"]["256"]["pass_count"]
                print(
                    f"  [search] {skey:22s}: B16={b16:3d} B64={b64:3d} B256={b256:3d}/{len(probs)} "
                    f"| stale={rep['total_stale_cache_reads']}/{rep['total_cache_reads']} | {rep['elapsed_s']:.1f}s",
                    flush=True,
                )
                _save_results(RESULTS_PATH, results)
            del vh

    del model
    _clear_cuda()


def main() -> None:
    p = argparse.ArgumentParser(description="Experiment 20: v3_self Flywheel & Persistent 0-Axiom Lemma Bank")
    p.add_argument("--stage", type=str, required=True, choices=["harvest", "eval"])
    p.add_argument("--checkpoint", type=str, default="checkpoints/grpo_joint_ab_v3_self_looped_10m.pt")
    p.add_argument("--tag", type=str, default="grpo_v3_self_looped_10m")
    p.add_argument("--value-head", type=str, default=None)
    p.add_argument("--skip-procedural", action="store_true")
    p.add_argument("--no-search", action="store_true")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    results = _load_results(RESULTS_PATH)
    if args.stage == "harvest":
        run_harvest_stage(results, device=args.device, skip_procedural=args.skip_procedural)
    else:
        run_eval_stage(
            results,
            ckpt_path=args.checkpoint,
            tag=args.tag,
            device=args.device,
            run_search=not args.no_search,
            value_head_path=args.value_head,
        )


if __name__ == "__main__":
    main()
