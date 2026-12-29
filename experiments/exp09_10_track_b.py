"""Experiments 09-10: Track-B (Lean 4) SFT, Hybrid WIT Ablation, & Stage-2 GRPO Evaluation.

Usage:
  .venv/bin/python experiments/exp09_10_track_b.py exp09 --checkpoint checkpoints/sft_track_b_plain_12l_256d.pt
  .venv/bin/python experiments/exp09_10_track_b.py exp10 --grpo-checkpoint checkpoints/grpo_track_b_plain_12l_256d.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import time
from typing import Any

import torch

from tracett_lm.data.track_b import build_track_b_forced_recovery_problems
from tracett_lm.eval.benchmarks.lean_transfer import LEAN_INIT_TRANSFER_BENCHMARK
from tracett_lm.eval.metrics import attach_wilson_cis, compare_outcomes_paired, save_json as _save_json
from tracett_lm.eval.runner import (
    evaluate_forced_recovery_condition,
    evaluate_policy_batched,
    get_track_b_spec_problems,
    load_eval_problems,
)
from tracett_lm.model.checkpoint import load_checkpoint
from tracett_lm.train.curricula import (
    TB_RUNG1_TEMPLATES,
    TB_RUNG2_TEMPLATES,
    sample_tb_rung1_problem,
    sample_tb_rung2_problem,
)


def run_exp09_track_b_eval(
    *,
    checkpoint: str | Path = "checkpoints/sft_track_b_plain_12l_256d.pt",
    data_dir: str | Path = "data/track_b_v1",
    out_json: str | Path = "checkpoints/exp09_track_b_sft.json",
    batch_problems: int = 25,
    max_turns: int = 18,
    max_cmd_tokens: int = 96,
    reach_depth_n: int = 100,
    all_fam_k1_per_fam: int = 25,
    device: str = "cuda",
    seed: int = 42,
) -> dict[str, Any]:
    """Run the full Experiment 09 Track-B SFT & Hybrid WIT evaluation suite."""
    t_all = time.time()
    ckpt_path = Path(checkpoint)
    data_path = Path(data_dir)
    out_path = Path(out_json)

    id_probs = load_eval_problems(data_path / "eval_problems.jsonl")
    ood_probs = load_eval_problems(data_path / "ood_eval_problems.jsonl")
    spec_probs = get_track_b_spec_problems()

    print(
        f"Loading Track-B checkpoint {ckpt_path} on {device} | "
        f"Spec={len(spec_probs)}, ID={len(id_probs)}, OOD={len(ood_probs)}",
        flush=True,
    )
    model, ckpt_meta = load_checkpoint(ckpt_path, device=device)
    device_obj = torch.device(device)

    results: dict[str, Any] = {
        "meta": {
            "checkpoint": str(ckpt_path),
            "data_dir": str(data_path),
            "backend": "lean",
            "params": model.count_parameters(),
            "model_config": ckpt_meta.get("model_config", {}),
            "step": ckpt_meta.get("step"),
            "best_val_loss": ckpt_meta.get("val_loss"),
            "n_spec": len(spec_probs),
            "n_id": len(id_probs),
            "n_ood": len(ood_probs),
            "max_turns": max_turns,
            "batch_problems": batch_problems,
            "seed": seed,
        },
        "spec_examples": {},
        "id_500": {},
        "ood_180": {},
        "forced_k1_all_families": {},
        "reach_wit_depth": {},
        "paired_tests": {},
    }
    _save_json(out_path, results)

    # ------------------------------------------------------------------
    # 1. All 5 Track-B Spec Worked Examples (k=1 greedy & k=4 T=0.6)
    # ------------------------------------------------------------------
    for tag, k, temp in (("greedy_k1", 1, 0.0), ("sample_k4_t06", 4, 0.6)):
        t0 = time.time()
        rep = evaluate_policy_batched(
            model,
            spec_probs,
            k=k,
            temperature=temp,
            max_turns=max_turns,
            max_cmd_tokens=max_cmd_tokens,
            batch_problems=len(spec_probs),
            device=device,
            seed=seed,
            return_outcomes=True,
            backend="lean",
            wit_policy="all",
        )
        rep["elapsed_s"] = round(time.time() - t0, 2)
        attach_wilson_cis(rep)
        results["spec_examples"][tag] = rep
        solved_ids = [o["id"] for o in rep["problem_outcomes"] if o["passed"]]
        print(
            f"  [Spec 5 {tag}] {rep['pass_count']}/{rep['num_problems']} "
            f"solved={solved_ids} E_TERM={rep['e_term_rate']*100:.2f}% ({rep['elapsed_s']}s)",
            flush=True,
        )
    _save_json(out_path, results)

    # ------------------------------------------------------------------
    # 2. Full Held-Out Track-B ID (n = 500, greedy k=1)
    # ------------------------------------------------------------------
    if device_obj.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device_obj)
    t0 = time.time()
    id_rep = evaluate_policy_batched(
        model,
        id_probs,
        k=1,
        temperature=0.0,
        max_turns=max_turns,
        max_cmd_tokens=max_cmd_tokens,
        batch_problems=batch_problems,
        device=device,
        seed=seed,
        return_outcomes=True,
        backend="lean",
        wit_policy="all",
    )
    id_elapsed = time.time() - t0
    id_rep["elapsed_s"] = round(id_elapsed, 2)
    id_rep["episodes_per_sec"] = round(len(id_probs) / max(1e-6, id_elapsed), 2)
    id_rep["peak_vram_gb"] = (
        round(torch.cuda.max_memory_allocated(device_obj) / 1e9, 3)
        if device_obj.type == "cuda"
        else 0.0
    )
    attach_wilson_cis(id_rep)
    results["id_500"] = id_rep
    _save_json(out_path, results)
    print(
        f"  [ID 500 greedy] {id_rep['pass_count']}/{id_rep['num_problems']} "
        f"({id_rep['pass@1']*100:.1f}%, 95% CI [{id_rep['wilson_95'][0]*100:.1f}%, "
        f"{id_rep['wilson_95'][1]*100:.1f}%]) E_TERM={id_rep['e_term_rate']*100:.2f}% "
        f"back_eps={id_rep['episodes_with_back']} avg_turns_solved={id_rep['avg_turns_solved']:.2f} "
        f"avg_peak_tok={id_rep['avg_peak_prompt_tokens']:.1f} "
        f"({id_rep['episodes_per_sec']} ep/s, {id_rep['peak_vram_gb']} GB)",
        flush=True,
    )
    for fam, fstats in id_rep["per_family"].items():
        print(
            f"    - {fam:18s}: {fstats['pass_count']}/{fstats['num_problems']} "
            f"({fstats['pass@1']*100:.1f}%, CI [{fstats['wilson_95'][0]*100:.1f}%, "
            f"{fstats['wilson_95'][1]*100:.1f}%])",
            flush=True,
        )
    _save_json(out_path, results)

    # ------------------------------------------------------------------
    # 3. Full Held-Out Track-B OOD (n = 180, greedy k=1 & sample k=4)
    # ------------------------------------------------------------------
    for tag, k, temp, bp in (("greedy_k1", 1, 0.0, batch_problems), ("sample_k4_t06", 4, 0.6, max(4, batch_problems // 4))):
        if device_obj.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device_obj)
        t0 = time.time()
        ood_rep = evaluate_policy_batched(
            model,
            ood_probs,
            k=k,
            temperature=temp,
            max_turns=max_turns,
            max_cmd_tokens=max_cmd_tokens,
            batch_problems=bp,
            device=device,
            seed=seed,
            return_outcomes=True,
            backend="lean",
            wit_policy="all",
        )
        el = time.time() - t0
        ood_rep["elapsed_s"] = round(el, 2)
        ood_rep["episodes_per_sec"] = round((len(ood_probs) * k) / max(1e-6, el), 2)
        ood_rep["peak_vram_gb"] = (
            round(torch.cuda.max_memory_allocated(device_obj) / 1e9, 3)
            if device_obj.type == "cuda"
            else 0.0
        )
        attach_wilson_cis(ood_rep)
        results["ood_180"][tag] = ood_rep
        rate = ood_rep["pass_count"] / max(1, ood_rep["num_problems"])
        print(
            f"  [OOD 180 {tag}] {ood_rep['pass_count']}/{ood_rep['num_problems']} "
            f"({rate*100:.1f}%, 95% CI [{ood_rep['wilson_95'][0]*100:.1f}%, "
            f"{ood_rep['wilson_95'][1]*100:.1f}%]) E_TERM={ood_rep['e_term_rate']*100:.2f}% "
            f"({ood_rep['episodes_per_sec']} ep/s)",
            flush=True,
        )
        for fam, fstats in ood_rep["per_family"].items():
            fr = fstats["pass_count"] / max(1, fstats["num_problems"])
            print(
                f"    - {fam:28s}: {fstats['pass_count']}/{fstats['num_problems']} ({fr*100:.1f}%)",
                flush=True,
            )
    _save_json(out_path, results)

    # ------------------------------------------------------------------
    # 4A. All-Family Forced Recovery at k_fail = 1 (`all` vs `latest_1` vs `none`)
    # ------------------------------------------------------------------
    print(f"\nBuilding Track-B k_fail=1 forced-recovery items (max_per_family={all_fam_k1_per_fam})...", flush=True)
    k1_items = build_track_b_forced_recovery_problems(
        id_probs, n_failures=1, max_per_family=all_fam_k1_per_fam
    )
    print(f"  Built k_fail=1 items: {len(k1_items)}", flush=True)
    for pol, cond in (
        ("all", "three_zone_wit"),
        ("latest_1", "three_zone_latest_1"),
        ("none", "three_zone_no_wit"),
    ):
        rep = evaluate_forced_recovery_condition(
            model,
            k1_items,
            entry="post_back",
            condition=cond,
            k=1,
            temperature=0.0,
            max_turns=max_turns,
            max_cmd_tokens=max_cmd_tokens,
            batch_problems=batch_problems,
            device=device,
            seed=seed,
            return_outcomes=True,
            backend="lean",
            wit_policy=pol,
        )
        attach_wilson_cis(rep)
        results["forced_k1_all_families"][pol] = rep
        print(
            f"  [k_fail=1 all-fam wit={pol:8s}] {rep['pass_count']}/{rep['num_problems']} "
            f"({rep['pass@1']*100:.1f}%) E_TERM={rep['e_term_rate']*100:.2f}% "
            f"avg_peak_tok={rep['avg_peak_prompt_tokens']:.1f} ({rep['episodes_per_sec']} ep/s)",
            flush=True,
        )
    _save_json(out_path, results)

    # ------------------------------------------------------------------
    # 4B. `reach_invariants` Multi-Failure WIT Depth Scaling (k_fail in 0..4, n=reach_depth_n)
    # ------------------------------------------------------------------
    reach_eval = [p for p in id_probs if p["family"] == "reach_invariants"][:reach_depth_n]
    print(
        f"\nRunning reach_invariants Hybrid WIT depth scaling (n={len(reach_eval)}, k_fail in 0..4)...",
        flush=True,
    )
    for k_fail in (0, 1, 2, 3, 4):
        if k_fail == 0:
            items_k = [
                {
                    "id": f"{p['id']}_k0",
                    "family": p["family"],
                    "backend": "lean",
                    "setup_cmds": p["setup_cmds"],
                    "forced_prefix_cmds": [],
                    "n_failures": 0,
                }
                for p in reach_eval
            ]
        else:
            items_k = build_track_b_forced_recovery_problems(
                reach_eval, n_failures=k_fail, max_per_family=len(reach_eval)
            )
        depth_key = f"k{k_fail}"
        results["reach_wit_depth"][depth_key] = {}
        for pol, cond in (
            ("all", "three_zone_wit"),
            ("latest_1", "three_zone_latest_1"),
            ("none", "three_zone_no_wit"),
        ):
            rep = evaluate_forced_recovery_condition(
                model,
                items_k,
                entry="post_back",
                condition=cond,
                k=1,
                temperature=0.0,
                max_turns=max_turns,
                max_cmd_tokens=max_cmd_tokens,
                batch_problems=batch_problems,
                device=device,
                seed=seed,
                return_outcomes=True,
                backend="lean",
                wit_policy=pol,
            )
            attach_wilson_cis(rep)
            results["reach_wit_depth"][depth_key][pol] = rep
            print(
                f"  [reach k_fail={k_fail} wit={pol:8s}] {rep['pass_count']}/{rep['num_problems']} "
                f"({rep['pass@1']*100:.1f}%, CI [{rep['wilson_95'][0]*100:.1f}%, "
                f"{rep['wilson_95'][1]*100:.1f}%]) E_TERM={rep['e_term_rate']*100:.2f}% "
                f"avg_peak_tok={rep['avg_peak_prompt_tokens']:.1f} ({rep['episodes_per_sec']} ep/s, "
                f"{rep['peak_vram_gb']} GB)",
                flush=True,
            )

        # Paired McNemar tests at this depth
        for a, b in (("all", "latest_1"), ("all", "none"), ("latest_1", "none")):
            oa = results["reach_wit_depth"][depth_key][a]["problem_outcomes"]
            ob = results["reach_wit_depth"][depth_key][b]["problem_outcomes"]
            results["paired_tests"][f"reach_{depth_key}_{a}_vs_{b}"] = compare_outcomes_paired(
                oa, ob, label_a=f"reach_{depth_key}_{a}", label_b=f"reach_{depth_key}_{b}"
            )
        _save_json(out_path, results)

    # Paired tests on k_fail=1 all-family
    for a, b in (("all", "latest_1"), ("all", "none"), ("latest_1", "none")):
        oa = results["forced_k1_all_families"][a]["problem_outcomes"]
        ob = results["forced_k1_all_families"][b]["problem_outcomes"]
        results["paired_tests"][f"k1_allfam_{a}_vs_{b}"] = compare_outcomes_paired(
            oa, ob, label_a=f"k1_{a}", label_b=f"k1_{b}"
        )

    results["meta"]["total_elapsed_s"] = round(time.time() - t_all, 2)
    _save_json(out_path, results)
    print(f"\nSaved Experiment 09 results to {out_path} ({results['meta']['total_elapsed_s']}s)", flush=True)
    return results


def build_disjoint_tb_r12_eval(
    *,
    per_template: int = 10,
    exclude_keys: set[str] | None = None,
    seed: int = 202754,
) -> list[dict[str, Any]]:
    """Generate `per_template * 13` disjoint Track-B Rung-1 & Rung-2 generalization problems."""
    seen = set(exclude_keys or ())
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    idx = 0
    for fn, tpls in (
        (sample_tb_rung1_problem, TB_RUNG1_TEMPLATES),
        (sample_tb_rung2_problem, TB_RUNG2_TEMPLATES),
    ):
        for tpl in tpls:
            got = 0
            attempts = 0
            while got < per_template and attempts < 2000:
                attempts += 1
                idx += 1
                p = fn(rng, idx, tpl)
                key = "\n".join(p["setup_cmds"])
                if key in seen:
                    continue
                seen.add(key)
                out.append(p)
                got += 1
    return out


def run_exp10_phase54_eval(
    *,
    sft_checkpoint: str | Path = "checkpoints/sft_track_b_plain_12l_256d.pt",
    grpo_checkpoint: str | Path = "checkpoints/grpo_track_b_plain_12l_256d.pt",
    exp09_cache_json: str | Path | None = "checkpoints/exp09_track_b_sft.json",
    data_dir: str | Path = "data/track_b_v1",
    out_json: str | Path = "checkpoints/exp10_track_b_grpo.json",
    batch_problems: int = 25,
    max_turns: int = 18,
    max_cmd_tokens: int = 96,
    device: str = "cuda",
    seed: int = 42,
) -> dict[str, Any]:
    t_all = time.time()
    out_path = Path(out_json)
    data_path = Path(data_dir)

    id_probs = load_eval_problems(data_path / "eval_problems.jsonl")
    ood_probs = load_eval_problems(data_path / "ood_eval_problems.jsonl")
    spec_probs = get_track_b_spec_problems()
    transfer_probs = list(LEAN_INIT_TRANSFER_BENCHMARK)

    exclude_keys: set[str] = set()
    for rows in (id_probs, ood_probs, spec_probs, transfer_probs):
        for r in rows:
            exclude_keys.add("\n".join(r["setup_cmds"]))
    r12_probs = build_disjoint_tb_r12_eval(per_template=10, exclude_keys=exclude_keys, seed=202754)

    exp09_cache: dict[str, Any] = {}
    if exp09_cache_json is not None and Path(exp09_cache_json).exists():
        exp09_cache = json.loads(Path(exp09_cache_json).read_text(encoding="utf-8"))

    results: dict[str, Any] = {
        "meta": {
            "sft_checkpoint": str(sft_checkpoint),
            "grpo_checkpoint": str(grpo_checkpoint),
            "backend": "lean",
            "wit_policy": "latest_1",
            "n_spec": len(spec_probs),
            "n_id": len(id_probs),
            "n_ood": len(ood_probs),
            "n_r12": len(r12_probs),
            "n_lean_transfer": len(transfer_probs),
            "seed": seed,
        },
        "spec_5": {},
        "id_500": {},
        "ood_180": {},
        "r12_disjoint": {},
        "lean_init_transfer_30": {},
        "reach_k4_100": {},
        "paired_tests": {},
    }
    _save_json(out_path, results)

    # Load SFT cached results for Spec 5, ID 500, OOD 180, reach k4 if available
    if exp09_cache.get("meta", {}).get("strict_app_typecheck_refreshed"):
        results["spec_5"]["sft_track_b"] = exp09_cache["spec_examples"]["greedy_k1"]
        results["id_500"]["sft_track_b"] = exp09_cache["id_500"]
        results["ood_180"]["sft_track_b"] = exp09_cache["ood_180"]["greedy_k1"]
        if "k4" in exp09_cache.get("reach_wit_depth", {}):
            results["reach_k4_100"]["sft_track_b"] = exp09_cache["reach_wit_depth"]["k4"]["latest_1"]
        print("Reusing refreshed Experiment 09 SFT baselines for Spec 5, ID 500, OOD 180, reach k4.", flush=True)

    device_obj = torch.device(device)
    reach_eval = [p for p in id_probs if p["family"] == "reach_invariants"][:100]
    reach_k4_items = build_track_b_forced_recovery_problems(reach_eval, n_failures=4, max_per_family=100)

    for label, ckpt_path in (("sft_track_b", Path(sft_checkpoint)), ("grpo_track_b", Path(grpo_checkpoint))):
        print(f"\n================ {label} ({ckpt_path.name}) ================", flush=True)
        model, _ = load_checkpoint(ckpt_path, device=device)

        # 1. Spec 5
        if label not in results["spec_5"]:
            rep = evaluate_policy_batched(
                model, spec_probs, k=1, temperature=0.0, max_turns=max_turns,
                max_cmd_tokens=max_cmd_tokens, batch_problems=5, device=device,
                seed=seed, return_outcomes=True, backend="lean", wit_policy="latest_1",
            )
            attach_wilson_cis(rep)
            results["spec_5"][label] = rep
            _save_json(out_path, results)
        r = results["spec_5"][label]
        print(f"  [Spec 5 greedy] {r['pass_count']}/5 E_TERM={r['e_term_rate']*100:.2f}%", flush=True)

        # 2. ID 500
        if label not in results["id_500"]:
            if device_obj.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device_obj)
            t0 = time.time()
            rep = evaluate_policy_batched(
                model, id_probs, k=1, temperature=0.0, max_turns=max_turns,
                max_cmd_tokens=max_cmd_tokens, batch_problems=batch_problems, device=device,
                seed=seed, return_outcomes=True, backend="lean", wit_policy="latest_1",
            )
            el = time.time() - t0
            rep["elapsed_s"] = round(el, 2)
            rep["episodes_per_sec"] = round(len(id_probs) / max(1e-6, el), 2)
            rep["peak_vram_gb"] = round(torch.cuda.max_memory_allocated(device_obj) / 1e9, 3) if device_obj.type == "cuda" else 0.0
            attach_wilson_cis(rep)
            results["id_500"][label] = rep
            _save_json(out_path, results)
        r = results["id_500"][label]
        print(
            f"  [ID 500 greedy] {r['pass_count']}/500 ({r['pass@1']*100:.1f}%, CI "
            f"[{r['wilson_95'][0]*100:.1f}%, {r['wilson_95'][1]*100:.1f}%]) "
            f"E_TERM={r['e_term_rate']*100:.2f}% back_eps={r['episodes_with_back']} "
            f"back_rec={r['back_recovery_rate']*100:.1f}%",
            flush=True,
        )
        for fam, fv in sorted(r["per_family"].items()):
            print(f"    - {fam:18s}: {fv['pass_count']}/{fv['num_problems']} ({fv['pass@1']*100:.1f}%)", flush=True)

        # 3. OOD 180
        if label not in results["ood_180"]:
            t0 = time.time()
            rep = evaluate_policy_batched(
                model, ood_probs, k=1, temperature=0.0, max_turns=max_turns,
                max_cmd_tokens=max_cmd_tokens, batch_problems=batch_problems, device=device,
                seed=seed, return_outcomes=True, backend="lean", wit_policy="latest_1",
            )
            rep["elapsed_s"] = round(time.time() - t0, 2)
            attach_wilson_cis(rep)
            results["ood_180"][label] = rep
            _save_json(out_path, results)
        r = results["ood_180"][label]
        print(
            f"  [OOD 180 greedy] {r['pass_count']}/180 ({r['pass@1']*100:.1f}%, CI "
            f"[{r['wilson_95'][0]*100:.1f}%, {r['wilson_95'][1]*100:.1f}%]) E_TERM={r['e_term_rate']*100:.2f}%",
            flush=True,
        )

        # 4. Disjoint Rung-1 + Rung-2 Generalization Benchmark
        t0 = time.time()
        rep = evaluate_policy_batched(
            model, r12_probs, k=1, temperature=0.0, max_turns=max_turns,
            max_cmd_tokens=max_cmd_tokens, batch_problems=batch_problems, device=device,
            seed=seed, return_outcomes=True, backend="lean", wit_policy="latest_1",
        )
        rep["elapsed_s"] = round(time.time() - t0, 2)
        attach_wilson_cis(rep)
        results["r12_disjoint"][label] = rep
        _save_json(out_path, results)
        print(
            f"  [R1+R2 Disjoint {len(r12_probs)}] {rep['pass_count']}/{len(r12_probs)} "
            f"({rep['pass@1']*100:.1f}%, CI [{rep['wilson_95'][0]*100:.1f}%, {rep['wilson_95'][1]*100:.1f}%]) "
            f"E_TERM={rep['e_term_rate']*100:.2f}% back_eps={rep['episodes_with_back']} "
            f"back_rec={rep['back_recovery_rate']*100:.1f}% ({rep['elapsed_s']}s)",
            flush=True,
        )
        for fam, fv in sorted(rep["per_family"].items()):
            print(f"    - {fam:32s}: {fv['pass_count']}/{fv['num_problems']} ({fv['pass@1']*100:.1f}%)", flush=True)

        # 5. Real Lean 4 Init.Core / Init.Data Transfer Benchmark (30 theorems, greedy k=1 & k=4)
        results["lean_init_transfer_30"][label] = {}
        for tag, k, temp, bp in (("greedy_k1", 1, 0.0, 15), ("sample_k4_t06", 4, 0.6, 8)):
            t0 = time.time()
            rep = evaluate_policy_batched(
                model, transfer_probs, k=k, temperature=temp, max_turns=max_turns,
                max_cmd_tokens=max_cmd_tokens, batch_problems=bp, device=device,
                seed=seed, return_outcomes=True, backend="lean", wit_policy="latest_1",
            )
            rep["elapsed_s"] = round(time.time() - t0, 2)
            attach_wilson_cis(rep)
            results["lean_init_transfer_30"][label][tag] = rep
            _save_json(out_path, results)
            rate = rep["pass_count"] / max(1, rep["num_problems"])
            print(
                f"  [Lean Init 30 {tag}] {rep['pass_count']}/30 ({rate*100:.1f}%, CI "
                f"[{rep['wilson_95'][0]*100:.1f}%, {rep['wilson_95'][1]*100:.1f}%]) "
                f"E_TERM={rep['e_term_rate']*100:.2f}% ({rep['elapsed_s']}s)",
                flush=True,
            )

        # 6. Deep reach_invariants k_fail = 4 (n = 100, wit_policy="latest_1")
        if label not in results["reach_k4_100"]:
            rep = evaluate_forced_recovery_condition(
                model, reach_k4_items, entry="post_back", condition="three_zone_latest_1",
                k=1, temperature=0.0, max_turns=max_turns, max_cmd_tokens=max_cmd_tokens,
                batch_problems=batch_problems, device=device, seed=seed,
                return_outcomes=True, backend="lean", wit_policy="latest_1",
            )
            attach_wilson_cis(rep)
            results["reach_k4_100"][label] = rep
            _save_json(out_path, results)
        r = results["reach_k4_100"][label]
        print(
            f"  [Reach k_fail=4 latest_1] {r['pass_count']}/100 ({r['pass@1']*100:.1f}%) "
            f"peak_tok={r['avg_peak_prompt_tokens']:.1f}",
            flush=True,
        )

        del model
        if device_obj.type == "cuda":
            torch.cuda.empty_cache()

    # Exact paired McNemar tests (GRPO vs SFT) across every benchmark!
    for bench in ("id_500", "ood_180", "r12_disjoint", "reach_k4_100"):
        results["paired_tests"][bench] = compare_outcomes_paired(
            results[bench]["grpo_track_b"]["problem_outcomes"],
            results[bench]["sft_track_b"]["problem_outcomes"],
            label_a="grpo_track_b",
            label_b="sft_track_b",
        )
    for tag in ("greedy_k1", "sample_k4_t06"):
        results["paired_tests"][f"lean_init_30_{tag}"] = compare_outcomes_paired(
            results["lean_init_transfer_30"]["grpo_track_b"][tag]["problem_outcomes"],
            results["lean_init_transfer_30"]["sft_track_b"][tag]["problem_outcomes"],
            label_a="grpo_track_b",
            label_b="sft_track_b",
        )

    results["meta"]["total_elapsed_s"] = round(time.time() - t_all, 2)
    _save_json(out_path, results)
    print("\n=== PAIRED MCNEMAR SUMMARY (grpo_track_b vs sft_track_b) ===", flush=True)
    for name, res in results["paired_tests"].items():
        ov = res["overall"]
        print(f"  {name:26s}: n={ov['n']:3d} both_p={ov['both_pass']:3d} grpo_only(b)={ov['b']:2d} sft_only(c)={ov['c']:2d} p={ov['p_value']:.4g}", flush=True)
    print(f"Saved Experiment 10 results to {out_path} ({results['meta']['total_elapsed_s']}s)", flush=True)
    return results


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Experiments 09-10 Track-B Lean 4 Evaluation Drivers")
    sub = p.add_subparsers(dest="cmd", required=True)

    p9 = sub.add_parser("exp09", help="Experiment 09: Track-B SFT & Hybrid WIT Policy Ablation")
    p9.add_argument("--checkpoint", type=str, default="checkpoints/sft_track_b_plain_12l_256d.pt")
    p9.add_argument("--data-dir", type=str, default="data/track_b_v1")
    p9.add_argument("--out-json", type=str, default="checkpoints/exp09_track_b_sft.json")
    p9.add_argument("--batch-problems", type=int, default=25)
    p9.add_argument("--max-turns", type=int, default=18)
    p9.add_argument("--max-cmd-tokens", type=int, default=96)
    p9.add_argument("--reach-depth-n", type=int, default=100)
    p9.add_argument("--all-fam-k1-per-fam", type=int, default=25)
    p9.add_argument("--device", type=str, default="cuda")
    p9.add_argument("--seed", type=int, default=42)

    p10 = sub.add_parser("exp10", help="Experiment 10: Track-B GRPO vs SFT & Real Lean 4 Transfer")
    p10.add_argument("--sft-checkpoint", type=str, default="checkpoints/sft_track_b_plain_12l_256d.pt")
    p10.add_argument("--grpo-checkpoint", type=str, default="checkpoints/grpo_track_b_plain_12l_256d.pt")
    p10.add_argument("--exp09-cache", type=str, default="checkpoints/exp09_track_b_sft.json")
    p10.add_argument("--data-dir", type=str, default="data/track_b_v1")
    p10.add_argument("--out-json", type=str, default="checkpoints/exp10_track_b_grpo.json")
    p10.add_argument("--batch-problems", type=int, default=25)
    p10.add_argument("--max-turns", type=int, default=18)
    p10.add_argument("--max-cmd-tokens", type=int, default=96)
    p10.add_argument("--device", type=str, default="cuda")
    p10.add_argument("--seed", type=int, default=42)

    args = p.parse_args(argv)
    if args.cmd == "exp09":
        run_exp09_track_b_eval(
            checkpoint=args.checkpoint,
            data_dir=args.data_dir,
            out_json=args.out_json,
            batch_problems=args.batch_problems,
            max_turns=args.max_turns,
            max_cmd_tokens=args.max_cmd_tokens,
            reach_depth_n=args.reach_depth_n,
            all_fam_k1_per_fam=args.all_fam_k1_per_fam,
            device=args.device,
            seed=args.seed,
        )
    else:
        run_exp10_phase54_eval(
            sft_checkpoint=args.sft_checkpoint,
            grpo_checkpoint=args.grpo_checkpoint,
            exp09_cache_json=args.exp09_cache,
            data_dir=args.data_dir,
            out_json=args.out_json,
            batch_problems=args.batch_problems,
            max_turns=args.max_turns,
            max_cmd_tokens=args.max_cmd_tokens,
            device=args.device,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
