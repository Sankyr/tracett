"""Experiment 09: Track-B (Lean 4) Full-Set Evaluation & Hybrid WIT Ablation.

Evaluates a Track-B checkpoint across:
1. All 5 Track-B Spec Worked Examples (6.2, 6.3, 6.6, 6.7, 6.9) at k=1 (greedy) and k=4.
2. Full held-out Track-B ID benchmark (n = 500, 125/family) at k=1 (greedy).
3. Full held-out Track-B OOD compositional benchmark (n = 180, 30 x 6 templates) at k=1 and k=4.
4. Track-B Forced-Recovery & Hybrid WIT Policy Ablation (`all` vs. `latest_1` vs. `none`):
   - Multi-family forced recovery at k_fail = 1 (all 4 families).
   - `reach_invariants` multi-failure WIT depth scaling at k_fail in {0, 1, 2, 3, 4} (n = 100),
     where each failure emits a real Z3 `FAIL E_TEST WIT [ ... ]` counterexample.

Reports 95% Wilson score CIs and exact two-sided paired McNemar's tests (b vs. c)
for every head-to-head WIT policy comparison.

CLI entrypoint:
  python -m tracett_lm.eval_track_b \
    --checkpoint checkpoints/sft_track_b_plain_12l_256d.pt \
    --data-dir data/track_b_v1 \
    --out-json checkpoints/exp09_track_b_sft.json \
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
    evaluate_forced_recovery_condition,
    evaluate_policy_batched,
    load_eval_problems,
)
from tracett_lm.datagen_track_b import build_track_b_forced_recovery_problems
from tracett_lm.fullset_eval import attach_wilson_cis, compare_outcomes_paired
from tracett_lm.eval.benchmarks.spec import SPEC_WORKED_EXAMPLES
from tracett_lm.model.checkpoint import load_checkpoint


def _save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def get_track_b_spec_problems() -> list[dict[str, Any]]:
    """Return the 5 Track-B Spec Worked Examples formatted for `evaluate_policy_batched`."""
    out: list[dict[str, Any]] = []
    for ex in SPEC_WORKED_EXAMPLES:
        if ex.get("backend") == "lean":
            out.append(
                {
                    "id": ex["id"],
                    "family": ex["id"],
                    "title": ex["title"],
                    "backend": "lean",
                    "setup_cmds": list(ex["setup_cmds"]),
                }
            )
    return out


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


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Experiment 09 Track-B SFT & Hybrid WIT Evaluation")
    p.add_argument("--checkpoint", type=str, default="checkpoints/sft_track_b_plain_12l_256d.pt")
    p.add_argument("--data-dir", type=str, default="data/track_b_v1")
    p.add_argument("--out-json", type=str, default="checkpoints/exp09_track_b_sft.json")
    p.add_argument("--batch-problems", type=int, default=25)
    p.add_argument("--max-turns", type=int, default=18)
    p.add_argument("--max-cmd-tokens", type=int, default=96)
    p.add_argument("--reach-depth-n", type=int, default=100)
    p.add_argument("--all-fam-k1-per-fam", type=int, default=25)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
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


if __name__ == "__main__":
    main()
