"""Experiment 12 (Milestone 6 Phase 6.1): Joint Track A + Track B Stage-2 Sign-Aware GRPO Evaluation.

Evaluates `checkpoints/grpo_joint_ab_plain_12l_256d.pt` head-to-head against:
- `checkpoints/sft_joint_ab_plain_12l_256d.pt` (Exp 11 Joint SFT baseline)
- `checkpoints/sft_v2_plain_12l_256d.pt` (Exp 08 Track-A Plain specialist)
- `checkpoints/sft_track_b_plain_12l_256d.pt` & `grpo_track_b_plain_12l_256d.pt` (Exp 09/10 Track-B specialists)

Covers:
1. All 9 Spec Worked Examples (`6.1`–`6.9`, greedy `k=1`).
2. Track-A Frozen ID `500`, Disjoint Rung-1 `140`, Frozen OOD `180` (greedy `k=1`, `wit_policy="latest_1"`).
3. Track-B Frozen ID `500`, Frozen OOD `180`, Real Lean 4 `Init` 30 (`k=1` & `k=4`, with explicit zero-axiom audit).
4. Deep Forced-Failure Robustness (`k_fail = 4`, `wit_policy="latest_1"`):
   - Track-A Deep ID `200` (`50`/family, `post_back`) for `sft_joint_ab` & `grpo_joint_ab`.
   - Track-B `reach_invariants` `k_fail = 4` (`n = 100`) for `sft_joint_ab` & `grpo_joint_ab`.
5. 95% Wilson CIs & exact two-sided paired McNemar's tests across every head-to-head comparison.

CLI entrypoint:
  python -m tracett_lm.eval_phase61 \
    --grpo-checkpoint checkpoints/grpo_joint_ab_plain_12l_256d.pt \
    --sft-joint-checkpoint checkpoints/sft_joint_ab_plain_12l_256d.pt \
    --out-json checkpoints/exp12_joint_grpo.json --device cuda
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import torch

from tracett_lm.ablations import (
    build_forced_recovery_problems,
    evaluate_forced_recovery_condition,
    evaluate_policy_batched,
    load_eval_problems,
)
from tracett_lm.data.track_b import build_track_b_forced_recovery_problems
from tracett_lm.fullset_eval import (
    attach_wilson_cis,
    build_disjoint_rung1_eval,
    compare_outcomes_paired,
)
from tracett_lm.train.rollouts import collect_batched_rollouts
from tracett_lm.eval.benchmarks.lean_transfer import LEAN_INIT_TRANSFER_BENCHMARK
from tracett_lm.eval.benchmarks.spec import SPEC_WORKED_EXAMPLES
from tracett_lm.model.checkpoint import load_checkpoint


def _save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def audit_lean_init_zero_axioms(
    model: Any,
    *,
    device: str = "cuda",
    wit_policy: str = "latest_1",
    seed: int = 42,
) -> dict[str, Any]:
    """Audit `tracked_axiom_count` on every solved Lean 4 `Init.Core`/`Init.Data` theorem."""
    gs = collect_batched_rollouts(
        model,
        list(LEAN_INIT_TRANSFER_BENCHMARK),
        group_size=1,
        device=device,
        max_turns=18,
        max_cmd_tokens=96,
        temperature=0.0,
        use_mask=True,
        backend="lean",
        wit_policy=wit_policy,
        seed=seed,
    )
    pure_0ax = 0
    pure_via_smt = 0
    inv_ok = 0
    smt_violators: list[str] = []
    for prob, g in zip(LEAN_INIT_TRANSFER_BENCHMARK, gs):
        ep = g[0]
        if ep.succeeded:
            if prob["family"] == "StateSpace.Inv":
                inv_ok += 1
            elif ep.tracked_axiom_count == 0:
                pure_0ax += 1
            else:
                pure_via_smt += 1
                smt_violators.append(prob["id"])
    return {
        "pure_0ax": pure_0ax,
        "pure_total": 26,
        "pure_via_smt": pure_via_smt,
        "inv_ok": inv_ok,
        "inv_total": 4,
        "total_solved": pure_0ax + pure_via_smt + inv_ok,
        "smt_violators": smt_violators,
    }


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


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Experiment 12 Phase 6.1 Joint GRPO Evaluator")
    p.add_argument("--grpo-checkpoint", type=str, default="checkpoints/grpo_joint_ab_plain_12l_256d.pt")
    p.add_argument("--sft-joint-checkpoint", type=str, default="checkpoints/sft_joint_ab_plain_12l_256d.pt")
    p.add_argument("--out-json", type=str, default="checkpoints/exp12_joint_grpo.json")
    p.add_argument("--wit-policy", type=str, default="latest_1")
    p.add_argument("--batch-problems", type=int, default=25)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)
    run_exp12_phase61_eval(
        grpo_checkpoint=args.grpo_checkpoint,
        sft_joint_checkpoint=args.sft_joint_checkpoint,
        out_json=args.out_json,
        wit_policy=args.wit_policy,
        batch_problems=args.batch_problems,
        device=args.device,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
