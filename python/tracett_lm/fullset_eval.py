"""Full-Set Tight-CI Greedy Evaluation Pass & Paired McNemar's Statistical Suite.

Runs deterministic greedy (k=1, T=0.0) evaluations across full Track-A benchmarks in each
checkpoint's native inference format, saves per-problem boolean outcomes, computes 95%
Wilson score confidence intervals, and computes exact two-sided paired McNemar's tests
(discordant pair counts b vs. c) for head-to-head RL lift and WIT vs. no-WIT comparisons.

CLI entrypoint:
  python -m tracett_lm.fullset_eval --out-json checkpoints/exp07_fullset_eval.json --device cuda
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import time
from typing import Any

import torch

from tracett_lm.ablations import (
    build_forced_recovery_problems,
    evaluate_forced_recovery_condition,
    evaluate_policy_batched,
    load_eval_problems,
    mcnemar_exact,
    slice_forced_recovery_depth,
    wilson_ci,
)
from tracett_lm.train.curricula import RUNG1_TEMPLATES, sample_rung1_problem
from tracett_lm.model.checkpoint import load_checkpoint


def build_disjoint_rung1_eval(
    *,
    per_template: int = 20,
    exclude_keys: set[str] | None = None,
    seed: int = 202707,
) -> list[dict[str, Any]]:
    """Generate `per_template * len(RUNG1_TEMPLATES)` disjoint Rung-1 OOD problems."""
    seen = set(exclude_keys or ())
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    idx = 0
    for tmpl in RUNG1_TEMPLATES:
        got = 0
        while got < per_template:
            idx += 1
            p = sample_rung1_problem(rng, idx, tmpl)
            key = "\n".join(p["setup_cmds"])
            if key not in seen:
                seen.add(key)
                out.append(p)
                got += 1
    return out


def attach_wilson_cis(report: dict[str, Any]) -> dict[str, Any]:
    """Attach exact 95% Wilson CIs to top-level and per-family greedy pass@1 metrics."""
    outcomes = report.get("problem_outcomes")
    if outcomes is not None:
        n = len(outcomes)
        k_pass = sum(1 for o in outcomes if o["passed"])
        lo, hi = wilson_ci(k_pass, n)
        report["pass_count"] = k_pass
        report["wilson_95"] = [round(lo, 6), round(hi, 6)]

        by_fam: dict[str, list[dict[str, Any]]] = {}
        for o in outcomes:
            by_fam.setdefault(o["family"], []).append(o)
        for fam, fam_rows in by_fam.items():
            if fam in report.get("per_family", {}):
                fn = len(fam_rows)
                fk = sum(1 for o in fam_rows if o["passed"])
                flo, fhi = wilson_ci(fk, fn)
                report["per_family"][fam]["pass_count"] = fk
                report["per_family"][fam]["wilson_95"] = [round(flo, 6), round(fhi, 6)]
    else:
        n = int(report.get("num_problems", 0))
        k_pass = round(float(report.get("pass@1", 0.0)) * n)
        lo, hi = wilson_ci(k_pass, n)
        report["pass_count"] = k_pass
        report["wilson_95"] = [round(lo, 6), round(hi, 6)]
    return report


def compare_outcomes_paired(
    outcomes_a: list[dict[str, Any]],
    outcomes_b: list[dict[str, Any]],
    *,
    label_a: str,
    label_b: str,
) -> dict[str, Any]:
    """Run exact two-sided paired McNemar's test overall and per family (asserting exact ID alignment)."""
    if len(outcomes_a) != len(outcomes_b):
        raise ValueError(f"Outcome length mismatch: {len(outcomes_a)} vs {len(outcomes_b)}")
    for oa, ob in zip(outcomes_a, outcomes_b):
        if oa["id"] != ob["id"]:
            raise ValueError(f"Misaligned problem IDs: {oa['id']!r} vs {ob['id']!r}")

    overall = mcnemar_exact(
        [bool(o["passed"]) for o in outcomes_a],
        [bool(o["passed"]) for o in outcomes_b],
    )
    fams = sorted({o["family"] for o in outcomes_a})
    per_family: dict[str, Any] = {}
    for fam in fams:
        fa = [bool(o["passed"]) for o in outcomes_a if o["family"] == fam]
        fb = [bool(o["passed"]) for o in outcomes_b if o["family"] == fam]
        per_family[fam] = mcnemar_exact(fa, fb)
    return {
        "a": label_a,
        "b": label_b,
        "overall": overall,
        "per_family": per_family,
    }


def _save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def run_fullset_exp07(
    *,
    out_json: str | Path = "checkpoints/exp07_fullset_eval.json",
    id_eval_path: str | Path = "data/sft_v1/eval_problems.jsonl",
    ood_eval_path: str | Path = "data/sft_v2/ood_eval_problems.jsonl",
    rung1_per_template: int = 20,
    deep_per_family: int = 50,
    batch_problems: int = 20,
    device: str = "cuda",
    seed: int = 42,
) -> dict[str, Any]:
    """Execute the full-set greedy evaluation pass and paired McNemar statistical analysis."""
    t_all = time.time()
    out_path = Path(out_json)

    id_eval_all = load_eval_problems(id_eval_path)
    ood_eval_all = load_eval_problems(ood_eval_path)
    exclude_keys = {"\n".join(r["setup_cmds"]) for r in id_eval_all + ood_eval_all}
    rung1_probs = build_disjoint_rung1_eval(
        per_template=rung1_per_template,
        exclude_keys=exclude_keys,
        seed=202707,
    )

    deep_targets = {
        "unary_bithack": deep_per_family,
        "multi_arg_dag": deep_per_family,
        "cross_width": deep_per_family,
        "modular_cut": deep_per_family,
    }
    print(
        f"Loaded full benchmarks: ID={len(id_eval_all)}, Frozen OOD={len(ood_eval_all)}, "
        f"Disjoint Rung-1={len(rung1_probs)}",
        flush=True,
    )
    print(
        f"Building expanded Deep ID forced-recovery items (n={4 * deep_per_family}, n_failures=6)...",
        flush=True,
    )
    deep_items6 = build_forced_recovery_problems(
        id_eval_path,
        n_problems=4 * deep_per_family,
        n_failures=6,
        family_targets=deep_targets,
        seed=seed,
    )
    print(f"  Built Deep ID items: {len(deep_items6)}/{4 * deep_per_family}", flush=True)

    results: dict[str, Any] = {
        "meta": {
            "protocol": "greedy k=1 T=0.0 native formats",
            "n_id": len(id_eval_all),
            "n_ood": len(ood_eval_all),
            "n_rung1": len(rung1_probs),
            "n_deep_id": len(deep_items6),
            "rung1_seed": 202707,
            "deep_seed": seed,
            "batch_problems": batch_problems,
        },
        "rung1_140": {},
        "ood_frozen_180": {},
        "id_frozen_500": {},
        "deep_id_200": {},
        "paired_tests": {},
    }
    _save_json(out_path, results)

    models_spec = [
        ("sft_v2", Path("checkpoints/sft_v2_12l_256d.pt"), False, "three_zone_wit", False),
        ("grpo_v3_ood_curriculum", Path("checkpoints/grpo_v3_ood_curriculum.pt"), False, "three_zone_wit", True),
        ("sft_v2_no_wit", Path("checkpoints/sft_v2_no_wit_12l_256d.pt"), True, "three_zone_no_wit", False),
        ("grpo_v3_no_wit", Path("checkpoints/grpo_v3_no_wit.pt"), True, "three_zone_no_wit", True),
    ]

    for name, ckpt_path, strip_wit, cond_name, is_rl in models_spec:
        print(f"\n================ {name} (strip_wit={strip_wit}) ================", flush=True)
        model, _ = load_checkpoint(ckpt_path, device=device)

        # 1. Disjoint Rung-1 OOD (n = 140)
        t0 = time.time()
        r1 = evaluate_policy_batched(
            model,
            rung1_probs,
            k=1,
            temperature=0.0,
            strip_wit=strip_wit,
            max_turns=14,
            batch_problems=batch_problems,
            device=device,
            seed=seed,
            return_outcomes=True,
        )
        r1["elapsed_s"] = round(time.time() - t0, 2)
        attach_wilson_cis(r1)
        results["rung1_140"][name] = r1
        print(
            f"  [Rung-1 140] {r1['pass_count']}/{r1['num_problems']} ({r1['pass@1']*100:.1f}%, "
            f"95% CI [{r1['wilson_95'][0]*100:.1f}%, {r1['wilson_95'][1]*100:.1f}%]) "
            f"E_TERM={r1['e_term_rate']*100:.2f}% dup_ban={r1['dup_ban_count']} ({r1['elapsed_s']}s)",
            flush=True,
        )

        # 2. Full Frozen sft_v2 OOD (n = 180)
        t0 = time.time()
        ood = evaluate_policy_batched(
            model,
            ood_eval_all,
            k=1,
            temperature=0.0,
            strip_wit=strip_wit,
            max_turns=14,
            batch_problems=batch_problems,
            device=device,
            seed=seed,
            return_outcomes=True,
        )
        ood["elapsed_s"] = round(time.time() - t0, 2)
        attach_wilson_cis(ood)
        results["ood_frozen_180"][name] = ood
        print(
            f"  [Frozen OOD 180] {ood['pass_count']}/{ood['num_problems']} ({ood['pass@1']*100:.1f}%, "
            f"95% CI [{ood['wilson_95'][0]*100:.1f}%, {ood['wilson_95'][1]*100:.1f}%]) "
            f"E_TERM={ood['e_term_rate']*100:.2f}% dup_ban={ood['dup_ban_count']} "
            f"back_eps={ood['episodes_with_back']} ({ood['elapsed_s']}s)",
            flush=True,
        )

        # 3. Full Frozen sft_v1 ID (n = 500)
        t0 = time.time()
        id_res = evaluate_policy_batched(
            model,
            id_eval_all,
            k=1,
            temperature=0.0,
            strip_wit=strip_wit,
            max_turns=16,
            batch_problems=batch_problems,
            device=device,
            seed=seed,
            return_outcomes=True,
        )
        id_res["elapsed_s"] = round(time.time() - t0, 2)
        attach_wilson_cis(id_res)
        results["id_frozen_500"][name] = id_res
        print(
            f"  [Frozen ID 500] {id_res['pass_count']}/{id_res['num_problems']} ({id_res['pass@1']*100:.1f}%, "
            f"95% CI [{id_res['wilson_95'][0]*100:.1f}%, {id_res['wilson_95'][1]*100:.1f}%]) "
            f"E_TERM={id_res['e_term_rate']*100:.2f}% peak_tok={id_res['avg_peak_prompt_tokens']:.1f} ({id_res['elapsed_s']}s)",
            flush=True,
        )

        # 4. Expanded Deep ID Forced Recovery (n = 200, k_fail in {4, 6}, RL checkpoints)
        if is_rl:
            results["deep_id_200"][name] = {}
            for kf in (4, 6):
                sl = slice_forced_recovery_depth(deep_items6, kf)
                rep = evaluate_forced_recovery_condition(
                    model,
                    sl,
                    entry="post_back",
                    condition=cond_name,
                    k=1,
                    temperature=0.0,
                    max_turns=14,
                    batch_problems=batch_problems,
                    device=device,
                    seed=seed,
                    return_outcomes=True,
                )
                attach_wilson_cis(rep)
                results["deep_id_200"][name][f"k_fail_{kf}"] = rep
                print(
                    f"  [Deep ID 200 k_fail={kf}] {rep['pass_count']}/{rep['num_problems']} ({rep['pass@1']*100:.1f}%, "
                    f"95% CI [{rep['wilson_95'][0]*100:.1f}%, {rep['wilson_95'][1]*100:.1f}%]) "
                    f"E_TERM={rep['e_term_rate']*100:.2f}% rep={rep['reproposed_wrong_rate']*100:.1f}% "
                    f"tok={rep['avg_peak_prompt_tokens']:.1f} {rep['elapsed_s']}s ({rep['episodes_per_sec']} ep/s) "
                    f"vram={rep['peak_vram_gb']}GB",
                    flush=True,
                )

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _save_json(out_path, results)

    # Exact paired McNemar's tests across all key comparisons
    paired: dict[str, Any] = {}
    for bench_key in ("rung1_140", "ood_frozen_180", "id_frozen_500"):
        bdict = results[bench_key]
        paired[bench_key] = {
            "grpo_v3_vs_sft_v2": compare_outcomes_paired(
                bdict["grpo_v3_ood_curriculum"]["problem_outcomes"],
                bdict["sft_v2"]["problem_outcomes"],
                label_a="grpo_v3_ood_curriculum",
                label_b="sft_v2",
            ),
            "grpo_v3_no_wit_vs_sft_v2_no_wit": compare_outcomes_paired(
                bdict["grpo_v3_no_wit"]["problem_outcomes"],
                bdict["sft_v2_no_wit"]["problem_outcomes"],
                label_a="grpo_v3_no_wit",
                label_b="sft_v2_no_wit",
            ),
            "grpo_v3_wit_vs_no_wit": compare_outcomes_paired(
                bdict["grpo_v3_ood_curriculum"]["problem_outcomes"],
                bdict["grpo_v3_no_wit"]["problem_outcomes"],
                label_a="grpo_v3_ood_curriculum",
                label_b="grpo_v3_no_wit",
            ),
            "sft_v2_wit_vs_no_wit": compare_outcomes_paired(
                bdict["sft_v2"]["problem_outcomes"],
                bdict["sft_v2_no_wit"]["problem_outcomes"],
                label_a="sft_v2",
                label_b="sft_v2_no_wit",
            ),
        }

    paired["deep_id_200"] = {}
    for kf in (4, 6):
        kkey = f"k_fail_{kf}"
        paired["deep_id_200"][kkey] = compare_outcomes_paired(
            results["deep_id_200"]["grpo_v3_ood_curriculum"][kkey]["problem_outcomes"],
            results["deep_id_200"]["grpo_v3_no_wit"][kkey]["problem_outcomes"],
            label_a="grpo_v3_ood_curriculum",
            label_b="grpo_v3_no_wit",
        )

    results["paired_tests"] = paired
    results["total_elapsed_s"] = round(time.time() - t_all, 2)
    _save_json(out_path, results)
    print(f"\nALL DONE in {results['total_elapsed_s']}s -> {out_path}", flush=True)
    return results


def main() -> None:
    p = argparse.ArgumentParser(description="Full-Set Tight-CI Greedy Evaluation Pass for Experiment 07")
    p.add_argument("--out-json", type=str, default="checkpoints/exp07_fullset_eval.json")
    p.add_argument("--id-eval", type=str, default="data/sft_v1/eval_problems.jsonl")
    p.add_argument("--ood-eval", type=str, default="data/sft_v2/ood_eval_problems.jsonl")
    p.add_argument("--rung1-per-template", type=int, default=20)
    p.add_argument("--deep-per-family", type=int, default=50)
    p.add_argument("--batch-problems", type=int, default=20)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    run_fullset_exp07(
        out_json=args.out_json,
        id_eval_path=args.id_eval,
        ood_eval_path=args.ood_eval,
        rung1_per_template=args.rung1_per_template,
        deep_per_family=args.deep_per_family,
        batch_problems=args.batch_problems,
        device=args.device,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
