"""Experiment 17: Local Open-Weight LLM Pareto Benchmark (Qwen3.5-4B & Qwen3.5-9B Q4_K_M).

Evaluates 100% locally on the RTX 2070 SUPER (8 GB VRAM) via Ollama `/api/chat`:
  - `qwen3.5:4b` (Q4_K_M, ~3.4 GB VRAM) — non-thinking (`think=False`) + thinking (`think=True`)
  - `qwen3.5:9b` (Q4_K_M, ~6.6 GB VRAM) — non-thinking (`think=False`) + thinking (`think=True`)
strictly 1-command-per-turn against `tracett_core.Session(wit_policy="latest_1")` across:
  1. `Souper 52` (full 52 targets, Track A)
  2. `Lean Extended 105` (full 105 theorems, strict 0 pure axioms, Track B)
  3. `Track-A OOD` & `Track-B OOD` (stratified or full 180)
  4. **3-Zone vs. Flat-CoT Large-LLM Ablation** on a 40-problem multi-turn subset
     (20 Souper + 20 Lean 105) testing whether mechanical `BACK` truncation cuts
     input tokens & branch anchoring even for 9B models.

Checkpoints incrementally to `checkpoints/exp17_llm_upper_bound.json` after every problem,
unloads each Ollama model cleanly (`keep_alive=0`) before switching, and pairs every arm
against our hardened `9.71M` & `28.4M` TraceTT flagships with 95% Wilson CIs & McNemar tests.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
from typing import Any
from urllib.request import Request, urlopen

from tracett_lm.baselines.llm_harness import OllamaChatClient, evaluate_llm_suite
from tracett_lm.eval.benchmarks.lean_transfer import LEAN_EXTENDED_TRANSFER_BENCHMARK
from tracett_lm.eval.benchmarks.souper import SOUPER_TRANSFER_BENCHMARK
from tracett_lm.eval.metrics import (
    compare_outcomes_paired,
    load_json,
    outcomes_at_budget,
    save_json,
)
from tracett_lm.eval.runner import load_eval_problems


OUT_JSON = Path("checkpoints/exp17_llm_upper_bound.json")
SEED = 42


def _stratified_subset(problems: list[dict[str, Any]], per_family: int) -> list[dict[str, Any]]:
    by_fam: dict[str, list[dict[str, Any]]] = {}
    for p in problems:
        by_fam.setdefault(p["family"], []).append(p)
    out: list[dict[str, Any]] = []
    for fam in sorted(by_fam.keys()):
        out.extend(by_fam[fam][:per_family])
    return out


def _unload_ollama_model(model: str, base_url: str = "http://127.0.0.1:11434") -> None:
    try:
        req = Request(
            f"{base_url.rstrip('/')}/api/chat",
            data=json.dumps({"model": model, "messages": [], "keep_alive": 0}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=15) as r:
            r.read()
    except Exception:
        pass


def _query_gpu_vram_gb() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return round(float(out.splitlines()[0]) / 1024.0, 3)
    except Exception:
        return 0.0


def _query_ollama_model_info(model: str, base_url: str = "http://127.0.0.1:11434") -> dict[str, Any]:
    try:
        req = Request(
            f"{base_url.rstrip('/')}/api/show",
            data=json.dumps({"model": model}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=15) as r:
            d = json.loads(r.read().decode("utf-8"))
        details = d.get("details") or {}
        return {
            "family": details.get("family"),
            "parameter_size": details.get("parameter_size"),
            "quantization_level": details.get("quantization_level"),
        }
    except Exception:
        return {}


def _run_arm(
    results: dict[str, Any],
    *,
    arm_key: str,
    suite_name: str,
    problems: list[dict[str, Any]],
    model: str,
    think: bool,
    backend: str,
    memory_mode: str = "three_zone",
    max_turns: int = 16,
    num_predict: int = 160,
    num_ctx: int = 8192,
    log_every: int = 10,
    max_consecutive_empty: int = 0,
    base_url: str = "http://127.0.0.1:11434",
) -> dict[str, Any]:
    arms = results.setdefault("runs", {})
    suite_runs = arms.setdefault(suite_name, {})
    existing = suite_runs.get(arm_key)
    existing_outcomes = existing.get("problem_outcomes", []) if isinstance(existing, dict) else []

    if len(existing_outcomes) >= len(problems) and existing and existing.get("completed"):
        print(
            f"  [CACHED {suite_name:18s} | {arm_key:26s}] "
            f"{existing['pass_count']}/{existing['num_problems']} ({existing['pass_rate']*100:.1f}%) "
            f"E_TERM={existing['e_term_rate']*100:.1f}% ({existing['elapsed_s']}s)",
            flush=True,
        )
        return existing

    print(
        f"\n>>> Running [{suite_name}] {arm_key} (model={model}, think={think}, mem={memory_mode}, n={len(problems)}, resume={len(existing_outcomes)})",
        flush=True,
    )
    client = OllamaChatClient(
        model=model,
        base_url=base_url,
        think=think,
        temperature=0.0,
        num_ctx=num_ctx,
        num_predict=num_predict,
        seed=SEED,
        timeout_s=240.0,
        keep_alive="15m",
    )

    peak_vram = 0.0

    def _on_done(outcomes_so_far: list[dict[str, Any]]) -> None:
        nonlocal peak_vram
        cur_v = _query_gpu_vram_gb()
        if cur_v > peak_vram:
            peak_vram = cur_v
        suite_runs[arm_key] = {
            "arm": arm_key,
            "model": model,
            "think": think,
            "memory_mode": memory_mode,
            "completed": False,
            "num_problems_done": len(outcomes_so_far),
            "peak_vram_gb": peak_vram,
            "problem_outcomes": outcomes_so_far,
        }
        save_json(OUT_JSON, results)

    rep = evaluate_llm_suite(
        client,
        problems,
        arm_name=f"{suite_name}:{arm_key}",
        backend=backend,
        memory_mode=memory_mode,
        wit_policy="latest_1",
        max_turns=max_turns,
        budgets=(max_turns,),
        existing_outcomes=existing_outcomes,
        on_problem_done=_on_done,
        log_every=log_every,
        max_consecutive_empty=max_consecutive_empty,
    )
    cur_v = _query_gpu_vram_gb()
    if cur_v > peak_vram:
        peak_vram = cur_v
    rep["model"] = model
    rep["think"] = think
    rep["peak_vram_gb"] = round(peak_vram, 3)
    rep["completed"] = True
    suite_runs[arm_key] = rep
    save_json(OUT_JSON, results)
    print(
        f"  [DONE   {suite_name:18s} | {arm_key:26s}] "
        f"{rep['pass_count']}/{rep['num_problems']} ({rep['pass_rate']*100:.1f}%, "
        f"CI [{rep['wilson_95'][0]*100:.1f}%, {rep['wilson_95'][1]*100:.1f}%]) | "
        f"E_TERM={rep['e_term_rate']*100:.1f}% E_TYPE={rep['e_type_rate']*100:.1f}% | "
        f"pure0ax={rep['pure_lean_passed_0ax']}/{rep['pure_lean_total']} viol={rep['pure_tracked_axioms']} | "
        f"prompt_tok/p={rep['avg_prompt_tokens_per_problem']} comp_tok/p={rep['avg_completion_tokens_per_problem']} | "
        f"vram={rep['peak_vram_gb']}GB ({rep['elapsed_s']}s)",
        flush=True,
    )
    return rep


def _compute_paired_tables(results: dict[str, Any]) -> None:
    """Pair all completed Exp 17 arms against hardened 9.71M & 28.4M TraceTT flagships."""
    e14b = json.loads(Path("checkpoints/exp14b_v2_search_and_k4.json").read_text(encoding="utf-8"))
    e15 = json.loads(Path("checkpoints/exp15_scaling_and_search.json").read_text(encoding="utf-8"))
    e15b = json.loads(Path("checkpoints/exp15b_mask_hardening.json").read_text(encoding="utf-8"))

    # Reference outcome maps by problem ID
    refs: dict[str, dict[str, dict[str, bool]]] = {
        "souper_52": {
            "tracett_10m_k1": {o["id"]: bool(o["passed"]) for o in e15b["models"]["grpo_10m_v2"]["after"]["souper_52"]["problem_outcomes"]},
            "tracett_28m_k1": {o["id"]: bool(o["passed"]) for o in e15b["models"]["grpo_28m_v2"]["after"]["souper_52"]["problem_outcomes"]},
            "tracett_10m_arm_b_256": {o["id"]: bool(o["passed"]) for o in outcomes_at_budget(e14b["search_benchmarks"]["souper_52"]["arm_b_ban_escalation"]["problem_outcomes"], 256)},
            "tracett_28m_arm_b_256": {o["id"]: bool(o["passed"]) for o in outcomes_at_budget(e15["search_28m"]["souper_52"]["arm_b_ban_escalation"]["problem_outcomes"], 256)},
        },
        "lean_extended_105": {
            "tracett_10m_k1": {o["id"]: bool(o["passed"]) for o in e15b["models"]["grpo_10m_v2"]["after"]["lean_extended_105"]["problem_outcomes"]},
            "tracett_28m_k1": {o["id"]: bool(o["passed"]) for o in e15b["models"]["grpo_28m_v2"]["after"]["lean_extended_105"]["problem_outcomes"]},
            "tracett_10m_arm_b_256": {o["id"]: bool(o["passed"]) for o in outcomes_at_budget(e15b["search_lean_105"]["grpo_10m_v2"]["arm_b_ban_escalation"]["problem_outcomes"], 256)},
            "tracett_28m_arm_b_256": {o["id"]: bool(o["passed"]) for o in outcomes_at_budget(e15b["search_lean_105"]["grpo_28m_v2"]["arm_b_ban_escalation"]["problem_outcomes"], 256)},
        },
        "souper_10_think": {
            "tracett_10m_k1": {o["id"]: bool(o["passed"]) for o in e15b["models"]["grpo_10m_v2"]["after"]["souper_52"]["problem_outcomes"]},
            "tracett_28m_k1": {o["id"]: bool(o["passed"]) for o in e15b["models"]["grpo_28m_v2"]["after"]["souper_52"]["problem_outcomes"]},
            "tracett_10m_arm_b_256": {o["id"]: bool(o["passed"]) for o in outcomes_at_budget(e14b["search_benchmarks"]["souper_52"]["arm_b_ban_escalation"]["problem_outcomes"], 256)},
            "tracett_28m_arm_b_256": {o["id"]: bool(o["passed"]) for o in outcomes_at_budget(e15["search_28m"]["souper_52"]["arm_b_ban_escalation"]["problem_outcomes"], 256)},
        },
        "lean_14_think": {
            "tracett_10m_k1": {o["id"]: bool(o["passed"]) for o in e15b["models"]["grpo_10m_v2"]["after"]["lean_extended_105"]["problem_outcomes"]},
            "tracett_28m_k1": {o["id"]: bool(o["passed"]) for o in e15b["models"]["grpo_28m_v2"]["after"]["lean_extended_105"]["problem_outcomes"]},
            "tracett_10m_arm_b_256": {o["id"]: bool(o["passed"]) for o in outcomes_at_budget(e15b["search_lean_105"]["grpo_10m_v2"]["arm_b_ban_escalation"]["problem_outcomes"], 256)},
            "tracett_28m_arm_b_256": {o["id"]: bool(o["passed"]) for o in outcomes_at_budget(e15b["search_lean_105"]["grpo_28m_v2"]["arm_b_ban_escalation"]["problem_outcomes"], 256)},
        },
        "track_a_ood_60": {
            "tracett_10m_k1": {o["id"]: bool(o["passed"]) for o in e15b["models"]["grpo_10m_v2"]["after"]["track_a_ood_180"]["problem_outcomes"]},
            "tracett_28m_k1": {o["id"]: bool(o["passed"]) for o in e15b["models"]["grpo_28m_v2"]["after"]["track_a_ood_180"]["problem_outcomes"]},
            "tracett_10m_arm_b_256": {o["id"]: bool(o["passed"]) for o in outcomes_at_budget(e14b["search_benchmarks"]["track_a_ood_180"]["arm_b_ban_escalation"]["problem_outcomes"], 256)},
            "tracett_28m_arm_b_256": {o["id"]: bool(o["passed"]) for o in outcomes_at_budget(e15["search_28m"]["track_a_ood_180"]["arm_b_ban_escalation"]["problem_outcomes"], 256)},
        },
        "track_b_ood_60": {
            "tracett_28m_arm_b_256": {o["id"]: bool(o["passed"]) for o in outcomes_at_budget(e15["search_28m"]["track_b_ood_180"]["arm_b_ban_escalation"]["problem_outcomes"], 256)},
        },
    }

    paired_all: dict[str, Any] = {}
    for sname, sruns in results.get("runs", {}).items():
        if sname not in refs:
            continue
        paired_all[sname] = {}
        for arm_key, rep in sruns.items():
            if not rep.get("completed"):
                continue
            llm_out = [{"id": o["id"], "family": o["family"], "passed": bool(o["passed"])} for o in rep["problem_outcomes"]]
            paired_all[sname][arm_key] = {}
            for ref_name, ref_map in refs[sname].items():
                ref_out = [
                    {"id": o["id"], "family": o["family"], "passed": bool(ref_map[o["id"]])}
                    for o in llm_out
                    if o["id"] in ref_map
                ]
                aligned_llm = [o for o in llm_out if o["id"] in ref_map]
                if aligned_llm:
                    paired_all[sname][arm_key][ref_name] = compare_outcomes_paired(
                        ref_out, aligned_llm, label_a=ref_name, label_b=arm_key
                    )

    # 3-Zone vs Flat-CoT paired comparison if both exist
    ab_runs = results.get("runs", {}).get("ablation_3zone_vs_flat_40", {})
    if ab_runs.get("qwen35_9b_nothink_3zone", {}).get("completed") and ab_runs.get("qwen35_9b_nothink_flat", {}).get("completed"):
        r3 = ab_runs["qwen35_9b_nothink_3zone"]
        rf = ab_runs["qwen35_9b_nothink_flat"]
        o3 = [{"id": o["id"], "family": o["family"], "passed": bool(o["passed"])} for o in r3["problem_outcomes"]]
        of = [{"id": o["id"], "family": o["family"], "passed": bool(o["passed"])} for o in rf["problem_outcomes"]]
        paired_all["ablation_3zone_vs_flat_40"] = {
            "paired_accuracy": compare_outcomes_paired(o3, of, label_a="three_zone", label_b="flat_cot"),
            "three_zone_prompt_tokens": r3["total_prompt_tokens"],
            "flat_cot_prompt_tokens": rf["total_prompt_tokens"],
            "prompt_token_ratio_flat_over_3z": round(
                rf["total_prompt_tokens"] / max(1, r3["total_prompt_tokens"]), 3
            ),
            "three_zone_e_term_rate": r3["e_term_rate"],
            "flat_cot_e_term_rate": rf["e_term_rate"],
            "three_zone_back_count": sum(int(o["back_count"]) for o in r3["problem_outcomes"]),
            "flat_cot_back_count": sum(int(o["back_count"]) for o in rf["problem_outcomes"]),
        }

    # Paired think vs nothink on exact same stratified slices (Souper 10 & Lean 14)
    for model_tag in ("qwen35_4b", "qwen35_9b"):
        for think_suite, full_suite in (("souper_10_think", "souper_52"), ("lean_14_think", "lean_extended_105")):
            r_th = results.get("runs", {}).get(think_suite, {}).get(f"{model_tag}_think")
            r_nt = results.get("runs", {}).get(full_suite, {}).get(f"{model_tag}_nothink")
            if r_th and r_th.get("completed") and r_nt and r_nt.get("completed"):
                nt_map = {o["id"]: bool(o["passed"]) for o in r_nt["problem_outcomes"]}
                o_th = [{"id": o["id"], "family": o["family"], "passed": bool(o["passed"])} for o in r_th["problem_outcomes"]]
                o_nt = [{"id": o["id"], "family": o["family"], "passed": bool(nt_map[o["id"]])} for o in o_th if o["id"] in nt_map]
                if len(o_nt) == len(o_th):
                    paired_all.setdefault("think_vs_nothink", {})[f"{model_tag}_{think_suite}"] = compare_outcomes_paired(
                        o_th, o_nt, label_a=f"{model_tag}_think", label_b=f"{model_tag}_nothink"
                    )

    results["paired_comparisons"] = paired_all
    save_json(OUT_JSON, results)


def main() -> None:
    p = argparse.ArgumentParser(description="Experiment 17: Local Qwen3.5-4B & 9B TraceTT Benchmark")
    p.add_argument("--base-url", type=str, default="http://127.0.0.1:11434")
    p.add_argument("--model-4b", type=str, default="qwen3.5:4b")
    p.add_argument("--model-9b", type=str, default="qwen3.5:9b")
    p.add_argument("--preflight", action="store_true", help="Run a fast 3-problem timing smoke check only.")
    args = p.parse_args()

    souper_52 = list(SOUPER_TRANSFER_BENCHMARK)
    lean_105 = list(LEAN_EXTENDED_TRANSFER_BENCHMARK)
    ta_ood_60 = _stratified_subset(load_eval_problems("data/sft_v2/ood_eval_problems.jsonl"), per_family=10)
    tb_ood_60 = _stratified_subset(load_eval_problems("data/track_b_v1/ood_eval_problems.jsonl"), per_family=10)

    # 40-problem multi-turn 3-Zone vs Flat-CoT ablation subset: 20 Souper (4/fam) + 20 Lean 105 (stratified)
    ab_souper_20 = _stratified_subset(souper_52, per_family=4)
    ab_lean_20 = _stratified_subset(lean_105, per_family=3)[:20]

    if args.preflight:
        for mdl in (args.model_4b, args.model_9b):
            info = _query_ollama_model_info(mdl, args.base_url)
            print(f"\n[Preflight] {mdl}: {info}", flush=True)
            for think_flag, npred in ((False, 160), (True, 768)):
                cli = OllamaChatClient(
                    model=mdl, base_url=args.base_url, think=think_flag,
                    temperature=0.0, num_ctx=4096, num_predict=npred, seed=SEED,
                )
                rep = evaluate_llm_suite(
                    cli, souper_52[:2], arm_name=f"pre_{mdl}_t{int(think_flag)}",
                    backend="track_a", max_turns=10, budgets=(10,),
                )
                print(
                    f"  think={think_flag}: pass={rep['pass_count']}/2, E_TERM={rep['e_term_rate']*100:.1f}%, "
                    f"elapsed={rep['elapsed_s']}s, vram={_query_gpu_vram_gb()}GB, "
                    f"think_chars={rep['total_thinking_chars']}",
                    flush=True,
                )
            _unload_ollama_model(mdl, args.base_url)
        return

    results = load_json(OUT_JSON)
    results["meta"] = {
        "base_url": args.base_url,
        "model_4b": args.model_4b,
        "model_9b": args.model_9b,
        "model_4b_info": _query_ollama_model_info(args.model_4b, args.base_url),
        "model_9b_info": _query_ollama_model_info(args.model_9b, args.base_url),
        "wit_policy": "latest_1",
        "max_turns": 16,
        "seed": SEED,
    }
    save_json(OUT_JSON, results)

    # Clean up any abandoned partial think slices
    results.get("runs", {}).pop("souper_20_think", None)
    results.get("runs", {}).pop("souper_15_think", None)
    save_json(OUT_JSON, results)

    souper_10 = _stratified_subset(souper_52, per_family=2)
    lean_14 = _stratified_subset(lean_105, per_family=2)

    # ---- Phase A1: Qwen3.5-4B Non-Thinking (all 4 suites; already cached if completed) ----
    print("\n================ [Exp 17 Phase A1] Qwen3.5-4B Non-Thinking (Q4_K_M) ================", flush=True)
    _run_arm(results, arm_key="qwen35_4b_nothink", suite_name="souper_52", problems=souper_52,
             model=args.model_4b, think=False, backend="track_a", max_turns=16, num_predict=160, base_url=args.base_url)
    _run_arm(results, arm_key="qwen35_4b_nothink", suite_name="lean_extended_105", problems=lean_105,
             model=args.model_4b, think=False, backend="lean", max_turns=16, num_predict=160, base_url=args.base_url)
    _run_arm(results, arm_key="qwen35_4b_nothink", suite_name="track_a_ood_60", problems=ta_ood_60,
             model=args.model_4b, think=False, backend="track_a", max_turns=16, num_predict=160, base_url=args.base_url)
    _run_arm(results, arm_key="qwen35_4b_nothink", suite_name="track_b_ood_60", problems=tb_ood_60,
             model=args.model_4b, think=False, backend="lean", max_turns=16, num_predict=160, base_url=args.base_url)
    _unload_ollama_model(args.model_4b, args.base_url)

    # ---- Phase B: Qwen3.5-9B Non-Thinking + 3-Zone vs Flat-CoT Ablation + Thinking ----
    print("\n================ [Exp 17 Phase B] Qwen3.5-9B (Q4_K_M) ================", flush=True)
    r9_s52 = _run_arm(results, arm_key="qwen35_9b_nothink", suite_name="souper_52", problems=souper_52,
                      model=args.model_9b, think=False, backend="track_a", max_turns=16, num_predict=160, base_url=args.base_url)
    r9_l105 = _run_arm(results, arm_key="qwen35_9b_nothink", suite_name="lean_extended_105", problems=lean_105,
                       model=args.model_9b, think=False, backend="lean", max_turns=16, num_predict=160, base_url=args.base_url)
    _run_arm(results, arm_key="qwen35_9b_nothink", suite_name="track_a_ood_60", problems=ta_ood_60,
             model=args.model_9b, think=False, backend="track_a", max_turns=16, num_predict=160, base_url=args.base_url)
    _run_arm(results, arm_key="qwen35_9b_nothink", suite_name="track_b_ood_60", problems=tb_ood_60,
             model=args.model_9b, think=False, backend="lean", max_turns=16, num_predict=160, base_url=args.base_url)

    # ---- Phase C: 3-Zone vs. Flat-CoT Large-LLM Ablation (n = 40: 20 Souper + 20 Lean 105) ----
    print("\n================ [Exp 17 Phase C] 3-Zone vs Flat-CoT Ablation (Qwen3.5-9B, n=40) ================", flush=True)
    s52_3z_by_id = {o["id"]: o for o in r9_s52["problem_outcomes"]}
    l105_3z_by_id = {o["id"]: o for o in r9_l105["problem_outcomes"]}
    ab_outcomes_3z: list[dict[str, Any]] = (
        [s52_3z_by_id[p["id"]] for p in ab_souper_20]
        + [l105_3z_by_id[p["id"]] for p in ab_lean_20]
    )
    rf_s = _run_arm(results, arm_key="qwen35_9b_nothink_flat_ab_souper_20", suite_name="ablation_parts",
                    problems=ab_souper_20, model=args.model_9b, think=False, backend="track_a",
                    memory_mode="flat_cot", max_turns=16, num_predict=160, base_url=args.base_url)
    rf_l = _run_arm(results, arm_key="qwen35_9b_nothink_flat_ab_lean_20", suite_name="ablation_parts",
                    problems=ab_lean_20, model=args.model_9b, think=False, backend="lean",
                    memory_mode="flat_cot", max_turns=16, num_predict=160, base_url=args.base_url)
    ab_outcomes_flat = list(rf_s["problem_outcomes"]) + list(rf_l["problem_outcomes"])

    # Combine combined 40-problem ablation summaries immediately
    def _combine_ab(outcomes: list[dict[str, Any]], mem: str) -> dict[str, Any]:
        tot_s = sum(int(o["total_steps"]) for o in outcomes)
        e_t = sum(int(o["e_term_count"]) for o in outcomes)
        p_n = sum(1 for o in outcomes if o["passed"])
        return {
            "completed": True,
            "memory_mode": mem,
            "num_problems": len(outcomes),
            "pass_count": p_n,
            "pass_rate": round(p_n / max(1, len(outcomes)), 6),
            "total_steps": tot_s,
            "total_prompt_tokens": sum(int(o["prompt_tokens_total"]) for o in outcomes),
            "total_completion_tokens": sum(int(o["completion_tokens_total"]) for o in outcomes),
            "e_term_rate": round(e_t / max(1, tot_s), 6),
            "problem_outcomes": outcomes,
        }

    results["runs"]["ablation_3zone_vs_flat_40"] = {
        "qwen35_9b_nothink_3zone": _combine_ab(ab_outcomes_3z, "three_zone"),
        "qwen35_9b_nothink_flat": _combine_ab(ab_outcomes_flat, "flat_cot"),
    }
    save_json(OUT_JSON, results)

    # ---- Phase D: Thinking Mode (num_ctx=4096, num_predict=2048, max_turns=8) on Souper 10 + Lean 14 ----
    print("\n================ [Exp 17 Phase D] Thinking Mode (9B then 4B, num_predict=2048, max_turns=8) ================", flush=True)
    _run_arm(results, arm_key="qwen35_9b_think", suite_name="souper_10_think", problems=souper_10,
             model=args.model_9b, think=True, backend="track_a", max_turns=8, num_predict=2048, num_ctx=4096, log_every=1, base_url=args.base_url)
    _run_arm(results, arm_key="qwen35_9b_think", suite_name="lean_14_think", problems=lean_14,
             model=args.model_9b, think=True, backend="lean", max_turns=8, num_predict=2048, num_ctx=4096, log_every=1, base_url=args.base_url)
    _unload_ollama_model(args.model_9b, args.base_url)

    _run_arm(results, arm_key="qwen35_4b_think", suite_name="souper_10_think", problems=souper_10,
             model=args.model_4b, think=True, backend="track_a", max_turns=8, num_predict=2048, num_ctx=4096, log_every=1, max_consecutive_empty=3, base_url=args.base_url)
    _run_arm(results, arm_key="qwen35_4b_think", suite_name="lean_14_think", problems=lean_14,
             model=args.model_4b, think=True, backend="lean", max_turns=8, num_predict=2048, num_ctx=4096, log_every=1, max_consecutive_empty=3, base_url=args.base_url)
    _unload_ollama_model(args.model_4b, args.base_url)

    _compute_paired_tables(results)
    print(f"\n[Exp 17] Complete! Saved all results and paired stats to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
