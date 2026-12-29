"""Experiments 11-13: Joint A+B SFT (Exp 11), Joint GRPO (Exp 12), & Phase 6.2 Search (Exp 13).

Usage:
  .venv/bin/python experiments/exp11_13_joint_and_search.py exp11 --checkpoint checkpoints/sft_joint_ab_plain_12l_256d.pt
  .venv/bin/python experiments/exp11_13_joint_and_search.py exp12 --grpo-checkpoint checkpoints/grpo_joint_ab_plain_12l_256d.pt
  .venv/bin/python experiments/exp11_13_joint_and_search.py exp13 --checkpoint checkpoints/grpo_joint_ab_plain_12l_256d.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import torch
from torch.utils.data import DataLoader

from tracett_lm.data.track_b import build_track_b_forced_recovery_problems
from tracett_lm.eval.benchmarks.lean_transfer import LEAN_INIT_TRANSFER_BENCHMARK
from tracett_lm.eval.benchmarks.spec import SPEC_WORKED_EXAMPLES
from tracett_lm.eval.metrics import (
    attach_wilson_cis,
    compare_outcomes_paired,
    outcomes_at_budget as _outcomes_at_budget,
    save_json as _save_json,
)
from tracett_lm.eval.runner import (
    audit_lean_init_zero_axioms,
    build_disjoint_rung1_eval,
    build_forced_recovery_problems,
    evaluate_forced_recovery_condition,
    evaluate_policy_batched,
    load_eval_problems,
)
from tracett_lm.model.checkpoint import load_checkpoint
from tracett_lm.search import (
    DEFAULT_BUDGETS,
    DEFAULT_K_LADDER,
    run_arm_a_best_of_n,
    run_arm_b_ban_escalation,
    run_arm_c_bfs_tree,
)
from tracett_lm.train.sft import PackedSegmentDataset, evaluate_sft


def run_exp11_joint_ab_eval(
    *,
    checkpoint: str | Path = "checkpoints/sft_joint_ab_plain_12l_256d.pt",
    out_json: str | Path = "checkpoints/exp11_joint_ab.json",
    exp08_cache_json: str | Path = "checkpoints/exp08_mudd_xsa_ablation.json",
    exp09_cache_json: str | Path = "checkpoints/exp09_track_b_sft.json",
    exp10_cache_json: str | Path = "checkpoints/exp10_track_b_grpo.json",
    batch_problems: int = 25,
    device: str = "cuda",
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate a Joint Track A+B checkpoint across ALL 9 Spec examples and all Track A & B benchmarks."""
    t_all = time.time()
    ckpt_path = Path(checkpoint)
    out_path = Path(out_json)
    device_obj = torch.device(device)

    model, ckpt_meta = load_checkpoint(ckpt_path, device=device)

    # Load Track-A and Track-B benchmark suites
    ta_id = load_eval_problems("data/sft_v1/eval_problems.jsonl")
    ta_ood = load_eval_problems("data/sft_v2/ood_eval_problems.jsonl")
    ta_excl = {"\n".join(r["setup_cmds"]) for r in ta_id + ta_ood}
    ta_r1 = build_disjoint_rung1_eval(per_template=20, exclude_keys=ta_excl, seed=202707)

    tb_id = load_eval_problems("data/track_b_v1/eval_problems.jsonl")
    tb_ood = load_eval_problems("data/track_b_v1/ood_eval_problems.jsonl")
    tb_transfer = list(LEAN_INIT_TRANSFER_BENCHMARK)

    spec_ta = [
        {"id": ex["id"], "family": ex["id"], "setup_cmds": list(ex["setup_cmds"])}
        for ex in SPEC_WORKED_EXAMPLES
        if ex.get("backend", "track_a") == "track_a"
    ]
    spec_tb = [
        {"id": ex["id"], "family": ex["id"], "setup_cmds": list(ex["setup_cmds"])}
        for ex in SPEC_WORKED_EXAMPLES
        if ex.get("backend") == "lean"
    ]

    results: dict[str, Any] = {
        "meta": {
            "checkpoint": str(ckpt_path),
            "params": model.count_parameters(),
            "model_config": ckpt_meta.get("model_config", {}),
            "step": ckpt_meta.get("step"),
            "best_val_loss": ckpt_meta.get("val_loss"),
            "seed": seed,
        },
        "val_losses": {},
        "spec_all_9": {},
        "track_a": {},
        "track_b": {},
        "paired_vs_specialists": {},
    }
    _save_json(out_path, results)

    # 1. Separate Track-A and Track-B validation losses (same block_size=2048 & 1024)
    use_amp = device_obj.type == "cuda"
    amp_dtype = torch.float16 if use_amp else torch.float32
    for tag, val_shard, bs in (
        ("track_a_val", "data/sft_v2/val.pt", 1024),
        ("track_b_val", "data/track_b_v1/val.pt", 2048),
        ("joint_val", "data/joint_ab_v1/val.pt", 2048),
    ):
        ds = PackedSegmentDataset(val_shard, block_size=bs)
        dl = DataLoader(ds, batch_size=8, shuffle=False)
        ev_res = evaluate_sft(model, dl, device=device_obj, amp_dtype=amp_dtype, use_amp=use_amp)
        results["val_losses"][tag] = ev_res
        print(f"  [val {tag:12s}] val_loss={ev_res['val_loss']:.4f} val_ppl={ev_res['val_ppl']:.3f}", flush=True)
    _save_json(out_path, results)

    # 2. ALL 9 Spec Worked Examples (4 Track A + 5 Track B, greedy k=1)
    rep_spec_a = evaluate_policy_batched(
        model, spec_ta, k=1, temperature=0.0, max_turns=16, max_cmd_tokens=140,
        batch_problems=len(spec_ta), device=device, seed=seed, return_outcomes=True,
        backend="track_a", wit_policy="all",
    )
    attach_wilson_cis(rep_spec_a)
    rep_spec_b = evaluate_policy_batched(
        model, spec_tb, k=1, temperature=0.0, max_turns=18, max_cmd_tokens=96,
        batch_problems=len(spec_tb), device=device, seed=seed, return_outcomes=True,
        backend="lean", wit_policy="latest_1",
    )
    attach_wilson_cis(rep_spec_b)
    results["spec_all_9"] = {
        "track_a_4": rep_spec_a,
        "track_b_5": rep_spec_b,
        "total_passed": rep_spec_a["pass_count"] + rep_spec_b["pass_count"],
        "total_examples": len(spec_ta) + len(spec_tb),
    }
    print(
        f"  [Spec 9 greedy] Track-A {rep_spec_a['pass_count']}/4 + Track-B {rep_spec_b['pass_count']}/5 = "
        f"{results['spec_all_9']['total_passed']}/9",
        flush=True,
    )
    _save_json(out_path, results)

    # 3. Track-A Full Benchmarks (ID 500, Rung-1 140, Frozen OOD 180)
    for key, probs, mt in (
        ("id_500", ta_id, 14),
        ("rung1_140", ta_r1, 14),
        ("ood_180", ta_ood, 14),
    ):
        t0 = time.time()
        rep = evaluate_policy_batched(
            model, probs, k=1, temperature=0.0, max_turns=mt, max_cmd_tokens=140,
            batch_problems=batch_problems, device=device, seed=seed, return_outcomes=True,
            backend="track_a", wit_policy="all",
        )
        rep["elapsed_s"] = round(time.time() - t0, 2)
        attach_wilson_cis(rep)
        results["track_a"][key] = rep
        _save_json(out_path, results)
        print(
            f"  [Track-A {key:10s}] {rep['pass_count']}/{rep['num_problems']} "
            f"({rep['pass@1']*100:.1f}%, CI [{rep['wilson_95'][0]*100:.1f}%, {rep['wilson_95'][1]*100:.1f}%]) "
            f"E_TERM={rep['e_term_rate']*100:.2f}% ({rep['elapsed_s']}s)",
            flush=True,
        )

    # 4. Track-B Full Benchmarks (ID 500, OOD 180, Lean Init 30 greedy & k=4)
    for key, probs, k, temp, bp in (
        ("id_500", tb_id, 1, 0.0, batch_problems),
        ("ood_180", tb_ood, 1, 0.0, batch_problems),
        ("lean_init_30_k1", tb_transfer, 1, 0.0, 15),
        ("lean_init_30_k4", tb_transfer, 4, 0.6, 8),
    ):
        t0 = time.time()
        rep = evaluate_policy_batched(
            model, probs, k=k, temperature=temp, max_turns=18, max_cmd_tokens=96,
            batch_problems=bp, device=device, seed=seed, return_outcomes=True,
            backend="lean", wit_policy="latest_1",
        )
        rep["elapsed_s"] = round(time.time() - t0, 2)
        attach_wilson_cis(rep)
        results["track_b"][key] = rep
        _save_json(out_path, results)
        rate = rep["pass_count"] / max(1, rep["num_problems"])
        print(
            f"  [Track-B {key:15s}] {rep['pass_count']}/{rep['num_problems']} "
            f"({rate*100:.1f}%, CI [{rep['wilson_95'][0]*100:.1f}%, {rep['wilson_95'][1]*100:.1f}%]) "
            f"E_TERM={rep['e_term_rate']*100:.2f}% ({rep['elapsed_s']}s)",
            flush=True,
        )

    # 5. Exact Paired McNemar Comparisons vs. Matched Plain Specialists!
    if Path(exp08_cache_json).exists():
        e8 = json.loads(Path(exp08_cache_json).read_text(encoding="utf-8"))
        for ta_key, e8_key in (("id_500", "id_frozen_500"), ("rung1_140", "rung1_140"), ("ood_180", "ood_frozen_180")):
            if "sft_v2_plain" in e8.get(e8_key, {}):
                spec_out = e8[e8_key]["sft_v2_plain"]["problem_outcomes"]
                results["paired_vs_specialists"][f"track_a_{ta_key}"] = compare_outcomes_paired(
                    results["track_a"][ta_key]["problem_outcomes"],
                    spec_out,
                    label_a="joint_ab_plain",
                    label_b="specialist_track_a_plain",
                )
    if Path(exp09_cache_json).exists():
        e9 = json.loads(Path(exp09_cache_json).read_text(encoding="utf-8"))
        if "problem_outcomes" in e9.get("id_500", {}):
            results["paired_vs_specialists"]["track_b_id_500"] = compare_outcomes_paired(
                results["track_b"]["id_500"]["problem_outcomes"],
                e9["id_500"]["problem_outcomes"],
                label_a="joint_ab_plain",
                label_b="specialist_track_b_plain",
            )
        if "problem_outcomes" in e9.get("ood_180", {}).get("greedy_k1", {}):
            results["paired_vs_specialists"]["track_b_ood_180"] = compare_outcomes_paired(
                results["track_b"]["ood_180"]["problem_outcomes"],
                e9["ood_180"]["greedy_k1"]["problem_outcomes"],
                label_a="joint_ab_plain",
                label_b="specialist_track_b_plain",
            )
    if Path(exp10_cache_json).exists():
        e10 = json.loads(Path(exp10_cache_json).read_text(encoding="utf-8"))
        for jkey, e10_tag in (("lean_init_30_k1", "greedy_k1"), ("lean_init_30_k4", "sample_k4_t06")):
            spec_o = e10.get("lean_init_transfer_30", {}).get("sft_track_b", {}).get(e10_tag, {}).get("problem_outcomes")
            if spec_o:
                results["paired_vs_specialists"][f"track_b_{jkey}"] = compare_outcomes_paired(
                    results["track_b"][jkey]["problem_outcomes"],
                    spec_o,
                    label_a="joint_ab_plain",
                    label_b="specialist_track_b_plain",
                )

    results["meta"]["total_elapsed_s"] = round(time.time() - t_all, 2)
    _save_json(out_path, results)
    print("\n=== PAIRED MCNEMAR: JOINT A+B PLAIN vs. MATCHED PLAIN SPECIALISTS ===", flush=True)
    for k, v in results["paired_vs_specialists"].items():
        ov = v["overall"]
        print(
            f"  {k:26s}: n={ov['n']:3d} both_p={ov['both_pass']:3d} "
            f"joint_only(b)={ov['b']:2d} spec_only(c)={ov['c']:2d} p={ov['p_value']:.4g}",
            flush=True,
        )
    print(f"Saved Experiment 11 results to {out_path} ({results['meta']['total_elapsed_s']}s)", flush=True)
    return results


def run_exp12_phase61_eval(
    *,
    grpo_checkpoint: str | Path = "checkpoints/grpo_joint_ab_plain_12l_256d.pt",
    sft_joint_checkpoint: str | Path = "checkpoints/sft_joint_ab_plain_12l_256d.pt",
    exp08_cache_json: str | Path = "checkpoints/exp08_mudd_xsa_ablation.json",
    exp09_cache_json: str | Path = "checkpoints/exp09_track_b_sft.json",
    exp10_cache_json: str | Path = "checkpoints/exp10_track_b_grpo.json",
    exp11_cache_json: str | Path = "checkpoints/exp11_joint_ab.json",
    out_json: str | Path = "checkpoints/exp12_joint_grpo.json",
    wit_policy: str = "latest_1",
    batch_problems: int = 25,
    device: str = "cuda",
    seed: int = 42,
) -> dict[str, Any]:
    t_all = time.time()
    out_path = Path(out_json)
    device_obj = torch.device(device)

    ta_id = load_eval_problems("data/sft_v1/eval_problems.jsonl")
    ta_ood = load_eval_problems("data/sft_v2/ood_eval_problems.jsonl")
    ta_excl = {"\n".join(r["setup_cmds"]) for r in ta_id + ta_ood}
    ta_r1 = build_disjoint_rung1_eval(per_template=20, exclude_keys=ta_excl, seed=202707)

    tb_id = load_eval_problems("data/track_b_v1/eval_problems.jsonl")
    tb_ood = load_eval_problems("data/track_b_v1/ood_eval_problems.jsonl")
    tb_transfer = list(LEAN_INIT_TRANSFER_BENCHMARK)

    spec_ta = [
        {"id": ex["id"], "family": ex["id"], "setup_cmds": list(ex["setup_cmds"])}
        for ex in SPEC_WORKED_EXAMPLES
        if ex.get("backend", "track_a") == "track_a"
    ]
    spec_tb = [
        {"id": ex["id"], "family": ex["id"], "setup_cmds": list(ex["setup_cmds"])}
        for ex in SPEC_WORKED_EXAMPLES
        if ex.get("backend") == "lean"
    ]

    print("Building Track-A Deep ID 200 (k_fail=4) and Track-B reach k_fail=4 (n=100)...", flush=True)
    ta_deep_k4 = build_forced_recovery_problems(
        "data/sft_v1/eval_problems.jsonl",
        n_problems=200,
        n_failures=4,
        family_targets={
            "unary_bithack": 50,
            "multi_arg_dag": 50,
            "cross_width": 50,
            "modular_cut": 50,
        },
        seed=seed,
    )
    tb_reach_100 = [p for p in tb_id if p["family"] == "reach_invariants"][:100]
    tb_reach_k4 = build_track_b_forced_recovery_problems(tb_reach_100, n_failures=4, max_per_family=100)
    print(f"  Built Track-A Deep k4: {len(ta_deep_k4)} | Track-B reach k4: {len(tb_reach_k4)}", flush=True)

    results: dict[str, Any] = {
        "meta": {
            "grpo_checkpoint": str(grpo_checkpoint),
            "sft_joint_checkpoint": str(sft_joint_checkpoint),
            "wit_policy": wit_policy,
            "seed": seed,
        },
        "spec_all_9": {},
        "track_a": {},
        "track_b": {},
        "deep_forced_k4": {},
        "lean_zero_axiom_audit": {},
        "paired_vs_sft_joint": {},
        "paired_vs_specialists": {},
    }
    _save_json(out_path, results)

    # ------------------------------------------------------------------
    # 1. Evaluate `grpo_joint_ab` across ALL benchmarks
    # ------------------------------------------------------------------
    print(f"\n================ grpo_joint_ab ({Path(grpo_checkpoint).name}) ================", flush=True)
    model, ckpt_meta = load_checkpoint(grpo_checkpoint, device=device)
    results["meta"]["params"] = model.count_parameters()
    results["meta"]["grpo_step"] = ckpt_meta.get("grpo_step")

    # 1A. Spec 9
    rep_spec_a = evaluate_policy_batched(
        model, spec_ta, k=1, temperature=0.0, max_turns=16, max_cmd_tokens=140,
        batch_problems=len(spec_ta), device=device, seed=seed, return_outcomes=True,
        backend="track_a", wit_policy=wit_policy,
    )
    attach_wilson_cis(rep_spec_a)
    rep_spec_b = evaluate_policy_batched(
        model, spec_tb, k=1, temperature=0.0, max_turns=18, max_cmd_tokens=96,
        batch_problems=len(spec_tb), device=device, seed=seed, return_outcomes=True,
        backend="lean", wit_policy=wit_policy,
    )
    attach_wilson_cis(rep_spec_b)
    results["spec_all_9"] = {
        "track_a_4": rep_spec_a,
        "track_b_5": rep_spec_b,
        "total_passed": rep_spec_a["pass_count"] + rep_spec_b["pass_count"],
        "total_examples": len(spec_ta) + len(spec_tb),
    }
    print(
        f"  [Spec 9 greedy] Track-A {rep_spec_a['pass_count']}/4 (E_TERM={rep_spec_a['e_term_rate']*100:.2f}%) + "
        f"Track-B {rep_spec_b['pass_count']}/5 (E_TERM={rep_spec_b['e_term_rate']*100:.2f}%) = "
        f"{results['spec_all_9']['total_passed']}/9",
        flush=True,
    )
    _save_json(out_path, results)

    # 1B. Track-A benchmarks (ID 500, Rung-1 140, Frozen OOD 180)
    for key, probs in (("id_500", ta_id), ("rung1_140", ta_r1), ("ood_180", ta_ood)):
        t0 = time.time()
        rep = evaluate_policy_batched(
            model, probs, k=1, temperature=0.0, max_turns=14, max_cmd_tokens=140,
            batch_problems=batch_problems, device=device, seed=seed, return_outcomes=True,
            backend="track_a", wit_policy=wit_policy,
        )
        rep["elapsed_s"] = round(time.time() - t0, 2)
        attach_wilson_cis(rep)
        results["track_a"][key] = rep
        _save_json(out_path, results)
        print(
            f"  [Track-A {key:10s}] {rep['pass_count']}/{rep['num_problems']} "
            f"({rep['pass@1']*100:.1f}%, CI [{rep['wilson_95'][0]*100:.1f}%, {rep['wilson_95'][1]*100:.1f}%]) "
            f"E_TERM={rep['e_term_rate']*100:.2f}% back_eps={rep['episodes_with_back']} "
            f"back_rec={rep['back_recovery_rate']*100:.1f}% ({rep['elapsed_s']}s)",
            flush=True,
        )

    # 1C. Track-B benchmarks (ID 500, OOD 180, Lean Init 30 greedy & k=4)
    for key, probs, k, temp, bp in (
        ("id_500", tb_id, 1, 0.0, batch_problems),
        ("ood_180", tb_ood, 1, 0.0, batch_problems),
        ("lean_init_30_k1", tb_transfer, 1, 0.0, 15),
        ("lean_init_30_k4", tb_transfer, 4, 0.6, 8),
    ):
        t0 = time.time()
        rep = evaluate_policy_batched(
            model, probs, k=k, temperature=temp, max_turns=18, max_cmd_tokens=96,
            batch_problems=bp, device=device, seed=seed, return_outcomes=True,
            backend="lean", wit_policy=wit_policy,
        )
        rep["elapsed_s"] = round(time.time() - t0, 2)
        attach_wilson_cis(rep)
        results["track_b"][key] = rep
        _save_json(out_path, results)
        rate = rep["pass_count"] / max(1, rep["num_problems"])
        print(
            f"  [Track-B {key:15s}] {rep['pass_count']}/{rep['num_problems']} "
            f"({rate*100:.1f}%, CI [{rep['wilson_95'][0]*100:.1f}%, {rep['wilson_95'][1]*100:.1f}%]) "
            f"E_TERM={rep['e_term_rate']*100:.2f}% ({rep['elapsed_s']}s)",
            flush=True,
        )

    # 1D. Zero-axiom audit on Lean Init 30
    audit = audit_lean_init_zero_axioms(model, device=device, wit_policy=wit_policy, seed=seed)
    results["lean_zero_axiom_audit"]["grpo_joint_ab"] = audit
    print(
        f"  [Zero-Axiom Audit] pure_0ax={audit['pure_0ax']}/26, pure_via_smt={audit['pure_via_smt']}/26, "
        f"inv_ok={audit['inv_ok']}/4 (violators={audit['smt_violators']})",
        flush=True,
    )

    # 1E. Deep forced-failure k_fail=4 on grpo_joint_ab (Track A 200 + Track B reach 100)
    ta_k4_grpo = evaluate_forced_recovery_condition(
        model, ta_deep_k4, entry="post_back", condition="three_zone_latest_1",
        k=1, temperature=0.0, max_turns=14, max_cmd_tokens=140,
        batch_problems=batch_problems, device=device, seed=seed,
        return_outcomes=True, backend="track_a", wit_policy="latest_1",
    )
    attach_wilson_cis(ta_k4_grpo)
    tb_k4_grpo = evaluate_forced_recovery_condition(
        model, tb_reach_k4, entry="post_back", condition="three_zone_latest_1",
        k=1, temperature=0.0, max_turns=18, max_cmd_tokens=96,
        batch_problems=batch_problems, device=device, seed=seed,
        return_outcomes=True, backend="lean", wit_policy="latest_1",
    )
    attach_wilson_cis(tb_k4_grpo)
    results["deep_forced_k4"]["grpo_joint_ab"] = {
        "track_a_deep_200_k4": ta_k4_grpo,
        "track_b_reach_100_k4": tb_k4_grpo,
    }
    print(
        f"  [Deep k4 grpo_joint_ab] Track-A 200: {ta_k4_grpo['pass_count']}/200 ({ta_k4_grpo['pass@1']*100:.1f}%, "
        f"E_TERM={ta_k4_grpo['e_term_rate']*100:.2f}%, peak={ta_k4_grpo['avg_peak_prompt_tokens']:.1f}) | "
        f"Track-B reach 100: {tb_k4_grpo['pass_count']}/100 ({tb_k4_grpo['pass@1']*100:.1f}%, "
        f"peak={tb_k4_grpo['avg_peak_prompt_tokens']:.1f})",
        flush=True,
    )
    _save_json(out_path, results)

    del model
    if device_obj.type == "cuda":
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 2. Deep forced-failure k_fail=4 baseline on `sft_joint_ab` (so paired McNemar is exact!)
    # ------------------------------------------------------------------
    print(f"\n================ sft_joint_ab deep k4 baseline ================", flush=True)
    sft_model, _ = load_checkpoint(sft_joint_checkpoint, device=device)
    ta_k4_sft = evaluate_forced_recovery_condition(
        sft_model, ta_deep_k4, entry="post_back", condition="three_zone_latest_1",
        k=1, temperature=0.0, max_turns=14, max_cmd_tokens=140,
        batch_problems=batch_problems, device=device, seed=seed,
        return_outcomes=True, backend="track_a", wit_policy="latest_1",
    )
    attach_wilson_cis(ta_k4_sft)
    tb_k4_sft = evaluate_forced_recovery_condition(
        sft_model, tb_reach_k4, entry="post_back", condition="three_zone_latest_1",
        k=1, temperature=0.0, max_turns=18, max_cmd_tokens=96,
        batch_problems=batch_problems, device=device, seed=seed,
        return_outcomes=True, backend="lean", wit_policy="latest_1",
    )
    attach_wilson_cis(tb_k4_sft)
    results["deep_forced_k4"]["sft_joint_ab"] = {
        "track_a_deep_200_k4": ta_k4_sft,
        "track_b_reach_100_k4": tb_k4_sft,
    }
    print(
        f"  [Deep k4 sft_joint_ab ] Track-A 200: {ta_k4_sft['pass_count']}/200 ({ta_k4_sft['pass@1']*100:.1f}%) | "
        f"Track-B reach 100: {tb_k4_sft['pass_count']}/100 ({tb_k4_sft['pass@1']*100:.1f}%)",
        flush=True,
    )
    del sft_model
    if device_obj.type == "cuda":
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 3. Exact Paired McNemar Tests vs. `sft_joint_ab` and Both Specialists
    # ------------------------------------------------------------------
    results["paired_vs_sft_joint"]["track_a_deep_200_k4"] = compare_outcomes_paired(
        ta_k4_grpo["problem_outcomes"], ta_k4_sft["problem_outcomes"],
        label_a="grpo_joint_ab", label_b="sft_joint_ab",
    )
    results["paired_vs_sft_joint"]["track_b_reach_100_k4"] = compare_outcomes_paired(
        tb_k4_grpo["problem_outcomes"], tb_k4_sft["problem_outcomes"],
        label_a="grpo_joint_ab", label_b="sft_joint_ab",
    )

    if Path(exp11_cache_json).exists():
        e11 = json.loads(Path(exp11_cache_json).read_text(encoding="utf-8"))
        for k in ("id_500", "rung1_140", "ood_180"):
            results["paired_vs_sft_joint"][f"track_a_{k}"] = compare_outcomes_paired(
                results["track_a"][k]["problem_outcomes"],
                e11["track_a"][k]["problem_outcomes"],
                label_a="grpo_joint_ab", label_b="sft_joint_ab",
            )
        for k in ("id_500", "ood_180", "lean_init_30_k1", "lean_init_30_k4"):
            results["paired_vs_sft_joint"][f"track_b_{k}"] = compare_outcomes_paired(
                results["track_b"][k]["problem_outcomes"],
                e11["track_b"][k]["problem_outcomes"],
                label_a="grpo_joint_ab", label_b="sft_joint_ab",
            )

    if Path(exp08_cache_json).exists():
        e8 = json.loads(Path(exp08_cache_json).read_text(encoding="utf-8"))
        for ta_k, e8_k in (("id_500", "id_frozen_500"), ("rung1_140", "rung1_140"), ("ood_180", "ood_frozen_180")):
            results["paired_vs_specialists"][f"track_a_{ta_k}_vs_sft_v2_plain"] = compare_outcomes_paired(
                results["track_a"][ta_k]["problem_outcomes"],
                e8[e8_k]["sft_v2_plain"]["problem_outcomes"],
                label_a="grpo_joint_ab", label_b="sft_v2_plain",
            )
    if Path(exp09_cache_json).exists():
        e9 = json.loads(Path(exp09_cache_json).read_text(encoding="utf-8"))
        results["paired_vs_specialists"]["track_b_id_500_vs_sft_tb"] = compare_outcomes_paired(
            results["track_b"]["id_500"]["problem_outcomes"],
            e9["id_500"]["problem_outcomes"],
            label_a="grpo_joint_ab", label_b="sft_track_b_plain",
        )
        results["paired_vs_specialists"]["track_b_ood_180_vs_sft_tb"] = compare_outcomes_paired(
            results["track_b"]["ood_180"]["problem_outcomes"],
            e9["ood_180"]["greedy_k1"]["problem_outcomes"],
            label_a="grpo_joint_ab", label_b="sft_track_b_plain",
        )
        results["paired_vs_specialists"]["track_b_reach_k4_vs_sft_tb"] = compare_outcomes_paired(
            tb_k4_grpo["problem_outcomes"],
            e9["reach_wit_depth"]["k4"]["latest_1"]["problem_outcomes"],
            label_a="grpo_joint_ab", label_b="sft_track_b_plain",
        )
    if Path(exp10_cache_json).exists():
        e10 = json.loads(Path(exp10_cache_json).read_text(encoding="utf-8"))
        results["paired_vs_specialists"]["lean_init_30_k1_vs_sft_tb"] = compare_outcomes_paired(
            results["track_b"]["lean_init_30_k1"]["problem_outcomes"],
            e10["lean_init_transfer_30"]["sft_track_b"]["greedy_k1"]["problem_outcomes"],
            label_a="grpo_joint_ab", label_b="sft_track_b_plain",
        )
        results["paired_vs_specialists"]["lean_init_30_k1_vs_grpo_tb"] = compare_outcomes_paired(
            results["track_b"]["lean_init_30_k1"]["problem_outcomes"],
            e10["lean_init_transfer_30"]["grpo_track_b"]["greedy_k1"]["problem_outcomes"],
            label_a="grpo_joint_ab", label_b="grpo_track_b_plain",
        )
        results["paired_vs_specialists"]["track_b_reach_k4_vs_grpo_tb"] = compare_outcomes_paired(
            tb_k4_grpo["problem_outcomes"],
            e10["reach_k4_100"]["grpo_track_b"]["problem_outcomes"],
            label_a="grpo_joint_ab", label_b="grpo_track_b_plain",
        )

    results["meta"]["total_elapsed_s"] = round(time.time() - t_all, 2)
    _save_json(out_path, results)

    print("\n=== PAIRED MCNEMAR: grpo_joint_ab vs sft_joint_ab ===", flush=True)
    for k, v in results["paired_vs_sft_joint"].items():
        ov = v["overall"]
        print(f"  {k:28s}: n={ov['n']:3d} both={ov['both_pass']:3d} b={ov['b']:2d} c={ov['c']:2d} p={ov['p_value']:.4g}", flush=True)
    print("\n=== PAIRED MCNEMAR: grpo_joint_ab vs SPECIALISTS ===", flush=True)
    for k, v in results["paired_vs_specialists"].items():
        ov = v["overall"]
        print(f"  {k:34s}: n={ov['n']:3d} both={ov['both_pass']:3d} b={ov['b']:2d} c={ov['c']:2d} p={ov['p_value']:.4g}", flush=True)
    print(f"Saved Experiment 12 results to {out_path} ({results['meta']['total_elapsed_s']}s)", flush=True)
    return results


def run_exp13_test_time_search(
    *,
    checkpoint: str | Path = "checkpoints/grpo_joint_ab_plain_12l_256d.pt",
    out_json: str | Path = "checkpoints/exp13_test_time_search.json",
    budgets: tuple[int, ...] = DEFAULT_BUDGETS,
    k_ladder: tuple[int, ...] = DEFAULT_K_LADDER,
    wit_policy: str = "latest_1",
    device: str = "cuda",
    seed: int = 42,
) -> dict[str, Any]:
    """Run Arms A, B, and C across Track-A OOD 180, Track-B OOD 180, and Real Lean 4 Init 30."""
    t_all = time.time()
    out_path = Path(out_json)
    model, _ = load_checkpoint(checkpoint, device=device)

    benchmarks: list[tuple[str, str, list[dict[str, Any]], int, int]] = [
        ("track_a_ood_180", "track_a", load_eval_problems("data/sft_v2/ood_eval_problems.jsonl"), 14, 140),
        ("track_b_ood_180", "lean", load_eval_problems("data/track_b_v1/ood_eval_problems.jsonl"), 18, 96),
        ("lean_init_30", "lean", list(LEAN_INIT_TRANSFER_BENCHMARK), 18, 96),
    ]

    if out_path.exists():
        try:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    else:
        existing = {}

    results: dict[str, Any] = {
        "meta": {
            "checkpoint": str(checkpoint),
            "params": model.count_parameters(),
            "wit_policy": wit_policy,
            "budgets": list(budgets),
            "k_ladder": list(k_ladder),
            "seed": seed,
        },
        "benchmarks": existing.get("benchmarks", {}),
        "paired_at_budget": existing.get("paired_at_budget", {}),
    }
    _save_json(out_path, results)

    for bname, backend, probs, max_turns, max_cmd in benchmarks:
        print(f"\n================ {bname} (n={len(probs)}, backend={backend}) ================", flush=True)
        results["benchmarks"].setdefault(bname, {})

        # Arm A: Parallel Best-of-N
        if "arm_a_best_of_n" in results["benchmarks"][bname]:
            rep_a = results["benchmarks"][bname]["arm_a_best_of_n"]
            print(f"  [Arm A Best-of-N] (cached) B=256:{rep_a['at_budget']['256']['pass_count']}/{len(probs)} | k=64:{rep_a['at_k']['64']['pass_count']}/{len(probs)}", flush=True)
        else:
            rep_a = run_arm_a_best_of_n(
                model,
                probs,
                backend=backend,
                wit_policy=wit_policy,
                k_ladder=k_ladder,
                budgets=budgets,
                max_turns=max_turns,
                max_cmd_tokens=max_cmd,
                batch_episodes=48,
                device=device,
                seed=seed,
            )
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
            results["benchmarks"][bname]["arm_a_best_of_n"] = rep_a
            _save_json(out_path, results)
            b_str = " | ".join(
                f"B={B}:{rep_a['at_budget'][str(B)]['pass_count']}/{len(probs)} ({rep_a['at_budget'][str(B)]['pass_rate']*100:.1f}%)"
                for B in budgets
            )
            k_str = " | ".join(
                f"k={k}:{rep_a['at_k'][str(k)]['pass_count']}/{len(probs)}"
                for k in k_ladder
            )
            print(f"  [Arm A Best-of-N] {b_str} || {k_str} | ax={rep_a['pure_tracked_axioms']} ({rep_a['elapsed_s']}s)", flush=True)

        # Arm B: Cross-Attempt BAN Escalation
        if "arm_b_ban_escalation" in results["benchmarks"][bname]:
            rep_b = results["benchmarks"][bname]["arm_b_ban_escalation"]
            print(f"  [Arm B BAN-Escal] (cached) B=256:{rep_b['at_budget']['256']['pass_count']}/{len(probs)}", flush=True)
        else:
            rep_b = run_arm_b_ban_escalation(
                model,
                probs,
                backend=backend,
                wit_policy=wit_policy,
                budgets=budgets,
                attempt_turns=min(12, max_turns),
                max_bans_per_session=6,
                max_cmd_tokens=max_cmd,
                batch_problems=24,
                device=device,
                seed=seed,
            )
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
            results["benchmarks"][bname]["arm_b_ban_escalation"] = rep_b
            _save_json(out_path, results)
            b_str = " | ".join(
                f"B={B}:{rep_b['at_budget'][str(B)]['pass_count']}/{len(probs)} ({rep_b['at_budget'][str(B)]['pass_rate']*100:.1f}%)"
                for B in budgets
            )
            print(f"  [Arm B BAN-Escal] {b_str} | bans={rep_b['total_ban_escalations']} | ax={rep_b['pure_tracked_axioms']} ({rep_b['elapsed_s']}s)", flush=True)

        # Arm C: Verifier-Pruned Best-First Tree Search
        if "arm_c_bfs_tree" in results["benchmarks"][bname]:
            rep_c = results["benchmarks"][bname]["arm_c_bfs_tree"]
            print(f"  [Arm C BFS-Tree ] (cached) B=256:{rep_c['at_budget']['256']['pass_count']}/{len(probs)}", flush=True)
        else:
            rep_c = run_arm_c_bfs_tree(
                model,
                probs,
                backend=backend,
                wit_policy=wit_policy,
                budgets=budgets,
                branch_factor=4,
                max_depth=max_turns,
                max_cmd_tokens=max_cmd,
                batch_problems=16,
                device=device,
                seed=seed,
            )
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
            results["benchmarks"][bname]["arm_c_bfs_tree"] = rep_c
            _save_json(out_path, results)
            b_str = " | ".join(
                f"B={B}:{rep_c['at_budget'][str(B)]['pass_count']}/{len(probs)} ({rep_c['at_budget'][str(B)]['pass_rate']*100:.1f}%)"
                for B in budgets
            )
            print(f"  [Arm C BFS-Tree ] {b_str} | pruned={rep_c['total_pruned_fails']} | ax={rep_c['pure_tracked_axioms']} ({rep_c['elapsed_s']}s)", flush=True)

        # Paired McNemar tests at every matched budget B (B vs A, C vs A, C vs B)
        results["paired_at_budget"][bname] = {}
        for B in budgets:
            oa = _outcomes_at_budget(rep_a["problem_outcomes"], B)
            ob = _outcomes_at_budget(rep_b["problem_outcomes"], B)
            oc = _outcomes_at_budget(rep_c["problem_outcomes"], B)
            results["paired_at_budget"][bname][str(B)] = {
                "ban_vs_bon": compare_outcomes_paired(ob, oa, label_a="arm_b_ban", label_b="arm_a_bon"),
                "bfs_vs_bon": compare_outcomes_paired(oc, oa, label_a="arm_c_bfs", label_b="arm_a_bon"),
                "bfs_vs_ban": compare_outcomes_paired(oc, ob, label_a="arm_c_bfs", label_b="arm_b_ban"),
            }
        _save_json(out_path, results)

    results["meta"]["total_elapsed_s"] = round(time.time() - t_all, 2)
    _save_json(out_path, results)
    print(f"\nSaved Experiment 13 results to {out_path} ({results['meta']['total_elapsed_s']}s)", flush=True)
    return results


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Experiments 11-13 Joint A+B & Test-Time Search Drivers")
    sub = p.add_subparsers(dest="cmd", required=True)

    p11 = sub.add_parser("exp11", help="Experiment 11: Joint A+B SFT vs Specialists")
    p11.add_argument("--checkpoint", type=str, default="checkpoints/sft_joint_ab_plain_12l_256d.pt")
    p11.add_argument("--out-json", type=str, default="checkpoints/exp11_joint_ab.json")
    p11.add_argument("--batch-problems", type=int, default=25)
    p11.add_argument("--device", type=str, default="cuda")
    p11.add_argument("--seed", type=int, default=42)

    p12 = sub.add_parser("exp12", help="Experiment 12: Joint A+B Stage-2 GRPO Evaluation")
    p12.add_argument("--grpo-checkpoint", type=str, default="checkpoints/grpo_joint_ab_plain_12l_256d.pt")
    p12.add_argument("--sft-joint-checkpoint", type=str, default="checkpoints/sft_joint_ab_plain_12l_256d.pt")
    p12.add_argument("--out-json", type=str, default="checkpoints/exp12_joint_grpo.json")
    p12.add_argument("--wit-policy", type=str, default="latest_1")
    p12.add_argument("--batch-problems", type=int, default=25)
    p12.add_argument("--device", type=str, default="cuda")
    p12.add_argument("--seed", type=int, default=42)

    p13 = sub.add_parser("exp13", help="Experiment 13: Phase 6.2 Test-Time Search (Arms A/B/C)")
    p13.add_argument("--checkpoint", type=str, default="checkpoints/grpo_joint_ab_plain_12l_256d.pt")
    p13.add_argument("--out-json", type=str, default="checkpoints/exp13_test_time_search.json")
    p13.add_argument("--wit-policy", type=str, default="latest_1")
    p13.add_argument("--device", type=str, default="cuda")
    p13.add_argument("--seed", type=int, default=42)

    args = p.parse_args(argv)
    if args.cmd == "exp11":
        run_exp11_joint_ab_eval(
            checkpoint=args.checkpoint,
            out_json=args.out_json,
            batch_problems=args.batch_problems,
            device=args.device,
            seed=args.seed,
        )
    elif args.cmd == "exp12":
        run_exp12_phase61_eval(
            grpo_checkpoint=args.grpo_checkpoint,
            sft_joint_checkpoint=args.sft_joint_checkpoint,
            out_json=args.out_json,
            wit_policy=args.wit_policy,
            batch_problems=args.batch_problems,
            device=args.device,
            seed=args.seed,
        )
    else:
        run_exp13_test_time_search(
            checkpoint=args.checkpoint,
            out_json=args.out_json,
            wit_policy=args.wit_policy,
            device=args.device,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
