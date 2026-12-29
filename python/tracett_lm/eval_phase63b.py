"""Experiment 14b (Phase 6.3b): Eval-Only Verification Pass for `grpo_joint_ab_v2_plain_12l_256d.pt`.

Runs zero new training — evaluates our Phase 6.3 flagship (`wit_policy="latest_1"`) on:
1. Track-A Deep `k_fail = 4` Guardrail (`n = 200`, 50/family from `data/sft_v1/eval_problems.jsonl`,
   `post_back` entry, greedy `k=1, T=0.0`):
   - `seed=42`: exact forced-prefix match against `v1` cached in `checkpoints/exp12_joint_grpo.json` (`195/200`).
   - `seed=202707`: fresh paired evaluation of both `v2` and `v1` on the Exp 07/08 seed.
2. Compute-Matched Test-Time Search Arms A/B/C (`B in {16, 64, 256}`, `wit_policy="latest_1"`):
   - Track-A Frozen OOD (`data/sft_v2/ood_eval_problems.jsonl`, `n = 180`), paired across arms
     and directly against `v1` Phase 6.2 search cached in `checkpoints/exp13_test_time_search.json`.
   - Lean 4 Extended Theorems (`LEAN_EXTENDED_TRANSFER_BENCHMARK`, `n = 105`, strict zero-axiom
     audit on all 89 pure `Init.*` theorems + live `LEARN` tracking).
   - LLVM/Souper Real-World BV Targets (`SOUPER_TRANSFER_BENCHMARK`, `n = 52`, live `EVAL` tracking).

CLI entrypoint:
  .venv/bin/python -m tracett_lm.eval_phase63b \
    --checkpoint checkpoints/grpo_joint_ab_v2_plain_12l_256d.pt \
    --out-json checkpoints/exp14b_v2_search_and_k4.json \
    --device cuda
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
    load_eval_problems,
    wilson_ci,
)
from tracett_lm.fullset_eval import compare_outcomes_paired
from tracett_lm.eval.benchmarks.lean_transfer import LEAN_EXTENDED_TRANSFER_BENCHMARK
from tracett_lm.eval.benchmarks.souper import SOUPER_TRANSFER_BENCHMARK
from tracett_lm.model.checkpoint import load_checkpoint
from tracett_lm.search import (
    DEFAULT_BUDGETS,
    DEFAULT_K_LADDER,
    _outcomes_at_budget,
    run_arm_a_best_of_n,
    run_arm_b_ban_escalation,
    run_arm_c_bfs_tree,
)


FAMILY_TARGETS_200 = {
    "unary_bithack": 50,
    "multi_arg_dag": 50,
    "cross_width": 50,
    "modular_cut": 50,
}


def _save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _attach_wilson_cis(rep: dict[str, Any]) -> dict[str, Any]:
    outcomes = rep.get("problem_outcomes", [])
    n = len(outcomes) if outcomes else int(rep.get("num_problems", 0))
    if outcomes:
        p_cnt = sum(1 for o in outcomes if o["passed"])
    else:
        p_cnt = int(round(float(rep.get("pass@1", 0.0)) * n))
    lo, hi = wilson_ci(p_cnt, n)
    rep["pass_count"] = p_cnt
    rep["wilson_95"] = [round(lo, 6), round(hi, 6)]
    for fam, fr in rep.get("per_family", {}).items():
        fn = int(fr["num_problems"])
        if outcomes:
            fp = sum(1 for o in outcomes if o["family"] == fam and o["passed"])
        else:
            fp = int(round(float(fr.get("pass@1", 0.0)) * fn))
        flo, fhi = wilson_ci(fp, fn)
        fr["pass_count"] = fp
        fr["wilson_95"] = [round(flo, 6), round(fhi, 6)]
    return rep


def _compact_outcomes_for_mcnemar(outcomes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {"id": o["id"], "family": o["family"], "passed": bool(o["passed"])}
        for o in outcomes
    ]


def run_exp14b(
    *,
    v2_checkpoint: str | Path = "checkpoints/grpo_joint_ab_v2_plain_12l_256d.pt",
    v1_checkpoint: str | Path = "checkpoints/grpo_joint_ab_plain_12l_256d.pt",
    exp12_json: str | Path = "checkpoints/exp12_joint_grpo.json",
    exp13_json: str | Path = "checkpoints/exp13_test_time_search.json",
    out_json: str | Path = "checkpoints/exp14b_v2_search_and_k4.json",
    wit_policy: str = "latest_1",
    budgets: tuple[int, ...] = DEFAULT_BUDGETS,
    k_ladder: tuple[int, ...] = (1, 4, 8, 16, 24, 32, 48, 64),
    device: str = "cuda",
    search_seed: int = 42,
) -> dict[str, Any]:
    t_all = time.time()
    out_path = Path(out_json)

    existing: dict[str, Any] = {}
    if out_path.exists():
        try:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}

    v2_model, v2_meta = load_checkpoint(v2_checkpoint, device=device)

    results: dict[str, Any] = {
        "meta": {
            "v2_checkpoint": str(v2_checkpoint),
            "v1_checkpoint": str(v1_checkpoint),
            "params": v2_model.count_parameters(),
            "v2_grpo_step": v2_meta.get("grpo_step"),
            "wit_policy": wit_policy,
            "budgets": list(budgets),
            "k_ladder": list(k_ladder),
            "search_seed": search_seed,
        },
        "deep_forced_k4": existing.get("deep_forced_k4", {}),
        "search_benchmarks": existing.get("search_benchmarks", {}),
        "search_paired_arms": existing.get("search_paired_arms", {}),
        "search_paired_vs_v1_exp13": existing.get("search_paired_vs_v1_exp13", {}),
    }
    _save_json(out_path, results)

    # =========================================================================
    # 1. Track-A Deep k_fail = 4 Guardrail (n = 200, 50/family, post_back)
    # =========================================================================
    print("\n================ [1/4] Track-A Deep k_fail=4 Guardrail (n=200) ================", flush=True)

    # 1A. Exact Exp 12 seed=42 match against cached v1 (195/200)
    if "seed_42_exp12_match" not in results["deep_forced_k4"]:
        exp12_data = json.loads(Path(exp12_json).read_text(encoding="utf-8"))
        v1_k4_cached = exp12_data["deep_forced_k4"]["grpo_joint_ab"]["track_a_deep_200_k4"]
        items_42 = build_forced_recovery_problems(
            "data/sft_v1/eval_problems.jsonl",
            n_problems=200,
            n_failures=4,
            family_targets=FAMILY_TARGETS_200,
            seed=42,
        )
        rep_v2_42 = evaluate_forced_recovery_condition(
            v2_model,
            items_42,
            entry="post_back",
            condition="three_zone_latest_1",
            k=1,
            temperature=0.0,
            max_turns=14,
            max_cmd_tokens=140,
            batch_problems=20,
            device=device,
            seed=42,
            return_outcomes=True,
            backend="track_a",
            wit_policy=wit_policy,
        )
        _attach_wilson_cis(rep_v2_42)
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()

        paired_42 = compare_outcomes_paired(
            _compact_outcomes_for_mcnemar(rep_v2_42["problem_outcomes"]),
            _compact_outcomes_for_mcnemar(v1_k4_cached["problem_outcomes"]),
            label_a="grpo_joint_ab_v2",
            label_b="grpo_joint_ab_v1_exp12",
        )
        results["deep_forced_k4"]["seed_42_exp12_match"] = {
            "seed": 42,
            "v2": rep_v2_42,
            "v1_cached_summary": {k: v for k, v in v1_k4_cached.items() if k != "problem_outcomes"},
            "paired_v2_vs_v1": paired_42,
        }
        _save_json(out_path, results)
        print(
            f"  [Deep k4 seed=42 (Exp12 match)] v2={rep_v2_42['pass_count']}/200 "
            f"({rep_v2_42['pass@1']*100:.1f}%) vs v1={v1_k4_cached['pass_count']}/200 "
            f"({v1_k4_cached['pass@1']*100:.1f}%) | "
            f"McNemar b={paired_42['overall']['b']} c={paired_42['overall']['c']} "
            f"p={paired_42['overall']['p_value']:.4f} | "
            f"rep_wrong={rep_v2_42['reproposed_wrong_eps']} | E_TERM={rep_v2_42['e_term_rate']*100:.2f}% | "
            f"EVAL={rep_v2_42['eval_eps']}/200 | peak_tok={rep_v2_42['avg_peak_prompt_tokens']:.1f} | "
            f"vram={rep_v2_42['peak_vram_gb']}GB ({rep_v2_42['elapsed_s']}s)",
            flush=True,
        )
    else:
        r42 = results["deep_forced_k4"]["seed_42_exp12_match"]["v2"]
        print(f"  [Deep k4 seed=42] (cached) v2={r42['pass_count']}/200", flush=True)

    # 1B. Prompt seed=202707 fresh head-to-head (v2 vs v1 on identical 202707 prefixes)
    if "seed_202707_paired" not in results["deep_forced_k4"]:
        items_202707 = build_forced_recovery_problems(
            "data/sft_v1/eval_problems.jsonl",
            n_problems=200,
            n_failures=4,
            family_targets=FAMILY_TARGETS_200,
            seed=202707,
        )
        rep_v2_202707 = evaluate_forced_recovery_condition(
            v2_model,
            items_202707,
            entry="post_back",
            condition="three_zone_latest_1",
            k=1,
            temperature=0.0,
            max_turns=14,
            max_cmd_tokens=140,
            batch_problems=20,
            device=device,
            seed=202707,
            return_outcomes=True,
            backend="track_a",
            wit_policy=wit_policy,
        )
        _attach_wilson_cis(rep_v2_202707)

        # Temporarily load v1 on GPU for the 25s paired seed=202707 check, then free
        v1_model, _ = load_checkpoint(v1_checkpoint, device=device)
        rep_v1_202707 = evaluate_forced_recovery_condition(
            v1_model,
            items_202707,
            entry="post_back",
            condition="three_zone_latest_1",
            k=1,
            temperature=0.0,
            max_turns=14,
            max_cmd_tokens=140,
            batch_problems=20,
            device=device,
            seed=202707,
            return_outcomes=True,
            backend="track_a",
            wit_policy=wit_policy,
        )
        _attach_wilson_cis(rep_v1_202707)
        del v1_model
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()

        paired_202707 = compare_outcomes_paired(
            _compact_outcomes_for_mcnemar(rep_v2_202707["problem_outcomes"]),
            _compact_outcomes_for_mcnemar(rep_v1_202707["problem_outcomes"]),
            label_a="grpo_joint_ab_v2",
            label_b="grpo_joint_ab_v1",
        )
        results["deep_forced_k4"]["seed_202707_paired"] = {
            "seed": 202707,
            "v2": rep_v2_202707,
            "v1": rep_v1_202707,
            "paired_v2_vs_v1": paired_202707,
        }
        _save_json(out_path, results)
        print(
            f"  [Deep k4 seed=202707] v2={rep_v2_202707['pass_count']}/200 "
            f"({rep_v2_202707['pass@1']*100:.1f}%) vs v1={rep_v1_202707['pass_count']}/200 "
            f"({rep_v1_202707['pass@1']*100:.1f}%) | "
            f"McNemar b={paired_202707['overall']['b']} c={paired_202707['overall']['c']} "
            f"p={paired_202707['overall']['p_value']:.4f} | "
            f"rep_wrong={rep_v2_202707['reproposed_wrong_eps']} | EVAL={rep_v2_202707['eval_eps']}/200",
            flush=True,
        )
    else:
        r20 = results["deep_forced_k4"]["seed_202707_paired"]["v2"]
        print(f"  [Deep k4 seed=202707] (cached) v2={r20['pass_count']}/200", flush=True)

    # =========================================================================
    # 2. Compute-Matched Test-Time Search Arms A/B/C (B in {16, 64, 256})
    # =========================================================================
    search_suites: list[tuple[str, str, list[dict[str, Any]], int, int, int, int, int]] = [
        # (name, backend, probs, max_turns, max_cmd, arm_a_batch_ep, arm_b_batch_p, arm_c_batch_p)
        (
            "track_a_ood_180",
            "track_a",
            load_eval_problems("data/sft_v2/ood_eval_problems.jsonl"),
            14,
            140,
            64,
            48,
            24,
        ),
        (
            "lean_extended_105",
            "lean",
            list(LEAN_EXTENDED_TRANSFER_BENCHMARK),
            20,
            140,
            48,
            24,
            16,
        ),
        (
            "souper_52",
            "track_a",
            list(SOUPER_TRANSFER_BENCHMARK),
            14,
            140,
            64,
            48,
            24,
        ),
    ]

    for s_idx, (bname, backend, probs, max_turns, max_cmd, ba_ep, bb_p, bc_p) in enumerate(
        search_suites, start=2
    ):
        print(
            f"\n================ [{s_idx}/4] Search: {bname} (n={len(probs)}, backend={backend}) ================",
            flush=True,
        )
        results["search_benchmarks"].setdefault(bname, {})

        # Arm A: Parallel Best-of-N (exact compute-matched up to max(budgets)=256)
        if "arm_a_best_of_n" in results["search_benchmarks"][bname]:
            rep_a = results["search_benchmarks"][bname]["arm_a_best_of_n"]
            print(
                f"  [Arm A Best-of-N] (cached) B=256:{rep_a['at_budget']['256']['pass_count']}/{len(probs)}",
                flush=True,
            )
        else:
            rep_a = run_arm_a_best_of_n(
                v2_model,
                probs,
                backend=backend,
                wit_policy=wit_policy,
                k_ladder=k_ladder,
                budgets=budgets,
                max_turns=max_turns,
                max_cmd_tokens=max_cmd,
                batch_episodes=ba_ep,
                stop_at_budget=True,
                device=device,
                seed=search_seed,
            )
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
            results["search_benchmarks"][bname]["arm_a_best_of_n"] = rep_a
            _save_json(out_path, results)
            b_str = " | ".join(
                f"B={B}:{rep_a['at_budget'][str(B)]['pass_count']}/{len(probs)} "
                f"({rep_a['at_budget'][str(B)]['pass_rate']*100:.1f}%)"
                for B in budgets
            )
            print(
                f"  [Arm A Best-of-N] {b_str} | EVAL_sol={rep_a['solved_with_eval']} "
                f"LEARN_sol={rep_a['solved_with_learn']} dup_ban={rep_a['total_dup_ban_count']} "
                f"ax={rep_a['pure_tracked_axioms']} vram={rep_a['peak_vram_gb']}GB ({rep_a['elapsed_s']}s)",
                flush=True,
            )

        # Arm B: Cross-Attempt BAN Escalation
        if "arm_b_ban_escalation" in results["search_benchmarks"][bname]:
            rep_b = results["search_benchmarks"][bname]["arm_b_ban_escalation"]
            print(
                f"  [Arm B BAN-Escal] (cached) B=256:{rep_b['at_budget']['256']['pass_count']}/{len(probs)}",
                flush=True,
            )
        else:
            rep_b = run_arm_b_ban_escalation(
                v2_model,
                probs,
                backend=backend,
                wit_policy=wit_policy,
                budgets=budgets,
                attempt_turns=min(12, max_turns),
                max_bans_per_session=6,
                max_cmd_tokens=max_cmd,
                batch_problems=bb_p,
                device=device,
                seed=search_seed,
            )
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
            results["search_benchmarks"][bname]["arm_b_ban_escalation"] = rep_b
            _save_json(out_path, results)
            b_str = " | ".join(
                f"B={B}:{rep_b['at_budget'][str(B)]['pass_count']}/{len(probs)} "
                f"({rep_b['at_budget'][str(B)]['pass_rate']*100:.1f}%)"
                for B in budgets
            )
            print(
                f"  [Arm B BAN-Escal] {b_str} | bans={rep_b['total_ban_escalations']} "
                f"EVAL_sol={rep_b['solved_with_eval']} LEARN_sol={rep_b['solved_with_learn']} "
                f"dup_ban={rep_b['total_dup_ban_count']} ax={rep_b['pure_tracked_axioms']} "
                f"vram={rep_b['peak_vram_gb']}GB ({rep_b['elapsed_s']}s)",
                flush=True,
            )

        # Arm C: Verifier-Pruned Best-First Tree Search
        if "arm_c_bfs_tree" in results["search_benchmarks"][bname]:
            rep_c = results["search_benchmarks"][bname]["arm_c_bfs_tree"]
            print(
                f"  [Arm C BFS-Tree ] (cached) B=256:{rep_c['at_budget']['256']['pass_count']}/{len(probs)}",
                flush=True,
            )
        else:
            rep_c = run_arm_c_bfs_tree(
                v2_model,
                probs,
                backend=backend,
                wit_policy=wit_policy,
                budgets=budgets,
                branch_factor=4,
                max_depth=max_turns,
                max_cmd_tokens=max_cmd,
                batch_problems=bc_p,
                device=device,
                seed=search_seed,
            )
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
            results["search_benchmarks"][bname]["arm_c_bfs_tree"] = rep_c
            _save_json(out_path, results)
            b_str = " | ".join(
                f"B={B}:{rep_c['at_budget'][str(B)]['pass_count']}/{len(probs)} "
                f"({rep_c['at_budget'][str(B)]['pass_rate']*100:.1f}%)"
                for B in budgets
            )
            print(
                f"  [Arm C BFS-Tree ] {b_str} | pruned={rep_c['total_pruned_fails']} "
                f"EVAL_sol={rep_c['solved_with_eval']} LEARN_sol={rep_c['solved_with_learn']} "
                f"dup_ban={rep_c['total_dup_ban_count']} ax={rep_c['pure_tracked_axioms']} "
                f"vram={rep_c['peak_vram_gb']}GB ({rep_c['elapsed_s']}s)",
                flush=True,
            )

        # Paired McNemar across Arms A/B/C at every budget B
        results["search_paired_arms"][bname] = {}
        for B in budgets:
            oa = _outcomes_at_budget(rep_a["problem_outcomes"], B)
            ob = _outcomes_at_budget(rep_b["problem_outcomes"], B)
            oc = _outcomes_at_budget(rep_c["problem_outcomes"], B)
            results["search_paired_arms"][bname][str(B)] = {
                "ban_vs_bon": compare_outcomes_paired(ob, oa, label_a="arm_b_ban", label_b="arm_a_bon"),
                "bfs_vs_bon": compare_outcomes_paired(oc, oa, label_a="arm_c_bfs", label_b="arm_a_bon"),
                "bfs_vs_ban": compare_outcomes_paired(oc, ob, label_a="arm_c_bfs", label_b="arm_b_ban"),
            }

        # Pair Track-A OOD 180 directly against v1 Exp 13 across every arm & budget
        if bname == "track_a_ood_180" and Path(exp13_json).exists():
            exp13_data = json.loads(Path(exp13_json).read_text(encoding="utf-8"))
            v1_ood = exp13_data.get("benchmarks", {}).get("track_a_ood_180", {})
            results["search_paired_vs_v1_exp13"]["track_a_ood_180"] = {}
            for arm_key in ("arm_a_best_of_n", "arm_b_ban_escalation", "arm_c_bfs_tree"):
                if arm_key in v1_ood:
                    results["search_paired_vs_v1_exp13"]["track_a_ood_180"][arm_key] = {}
                    for B in budgets:
                        o_v2 = _outcomes_at_budget(results["search_benchmarks"][bname][arm_key]["problem_outcomes"], B)
                        o_v1 = _outcomes_at_budget(v1_ood[arm_key]["problem_outcomes"], B)
                        results["search_paired_vs_v1_exp13"]["track_a_ood_180"][arm_key][str(B)] = (
                            compare_outcomes_paired(o_v2, o_v1, label_a="v2", label_b="v1_exp13")
                        )

        _save_json(out_path, results)

    results["meta"]["total_elapsed_s"] = round(time.time() - t_all, 2)
    _save_json(out_path, results)
    print(f"\nSaved Experiment 14b results to {out_path} ({results['meta']['total_elapsed_s']}s)", flush=True)
    return results


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Experiment 14b: v2 Deep k4 Guardrail + Search Arms A/B/C")
    p.add_argument("--checkpoint", type=str, default="checkpoints/grpo_joint_ab_v2_plain_12l_256d.pt")
    p.add_argument("--v1-checkpoint", type=str, default="checkpoints/grpo_joint_ab_plain_12l_256d.pt")
    p.add_argument("--exp12-json", type=str, default="checkpoints/exp12_joint_grpo.json")
    p.add_argument("--exp13-json", type=str, default="checkpoints/exp13_test_time_search.json")
    p.add_argument("--out-json", type=str, default="checkpoints/exp14b_v2_search_and_k4.json")
    p.add_argument("--wit-policy", type=str, default="latest_1")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)
    run_exp14b(
        v2_checkpoint=args.checkpoint,
        v1_checkpoint=args.v1_checkpoint,
        exp12_json=args.exp12_json,
        exp13_json=args.exp13_json,
        out_json=args.out_json,
        wit_policy=args.wit_policy,
        device=args.device,
        search_seed=args.seed,
    )


if __name__ == "__main__":
    main()
