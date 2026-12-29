"""Experiment 13b (Phase 6.2b) — Reviewer Control Experiments (`docs/REVIEW_CRITIQUES.md` #1 & #2).

Subcommands:
  1. Control 1 — Unmasked-Decoding Sanity Check (raw 256-way greedy argmax, `use_mask=False`):
     python -m tracett_lm.eval_phase62b unmasked \
       --checkpoint checkpoints/grpo_joint_ab_plain_12l_256d.pt \
       --out-json checkpoints/exp13b_reviewer_controls.json --device cuda

  2. Control 2 — Step-Matched Track-B-Only Transfer Control (`3,920` steps on `data/track_b_v1/`):
     python -m tracett_lm.eval_phase62b stepmatched \
       --checkpoint checkpoints/sft_track_b_plain_stepmatched.pt \
       --out-json checkpoints/exp13b_reviewer_controls.json --device cuda
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import torch

from tracett_lm.ablations import evaluate_policy_batched, load_eval_problems
from tracett_lm.eval_phase61 import audit_lean_init_zero_axioms
from tracett_lm.fullset_eval import (
    attach_wilson_cis,
    build_disjoint_rung1_eval,
    compare_outcomes_paired,
)
from tracett_lm.eval.benchmarks.lean_transfer import LEAN_INIT_TRANSFER_BENCHMARK
from tracett_lm.eval.benchmarks.spec import SPEC_WORKED_EXAMPLES
from tracett_lm.model.checkpoint import load_checkpoint


def _load_or_init_json(path: Path) -> dict[str, Any]:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"meta": {}, "control1_unmasked": {}, "control2_stepmatched": {}}


def _save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def run_control1_unmasked(
    *,
    checkpoint: str | Path = "checkpoints/grpo_joint_ab_plain_12l_256d.pt",
    exp12_cache_json: str | Path = "checkpoints/exp12_joint_grpo.json",
    out_json: str | Path = "checkpoints/exp13b_reviewer_controls.json",
    wit_policy: str = "latest_1",
    batch_problems: int = 25,
    device: str = "cuda",
    seed: int = 42,
) -> dict[str, Any]:
    """Run raw 256-way unmasked greedy decoding (`use_mask=False`) and compare vs. masked Exp 12."""
    t0 = time.time()
    out_path = Path(out_json)
    results = _load_or_init_json(out_path)
    model, _ = load_checkpoint(checkpoint, device=device)

    ta_id = load_eval_problems("data/sft_v1/eval_problems.jsonl")
    ta_ood = load_eval_problems("data/sft_v2/ood_eval_problems.jsonl")
    ta_excl = {"\n".join(r["setup_cmds"]) for r in ta_id + ta_ood}
    ta_r1 = build_disjoint_rung1_eval(per_template=20, exclude_keys=ta_excl, seed=202707)

    tb_id = load_eval_problems("data/track_b_v1/eval_problems.jsonl")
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

    c1: dict[str, Any] = {
        "checkpoint": str(checkpoint),
        "use_mask": False,
        "wit_policy": wit_policy,
        "benchmarks": {},
        "paired_unmasked_vs_masked": {},
    }

    print(f"\n=== CONTROL 1: RAW 256-WAY UNMASKED GREEDY (`use_mask=False`) on {Path(checkpoint).name} ===", flush=True)
    specs = [
        ("spec_track_a_4", "track_a", spec_ta, 16, 140, 4),
        ("spec_track_b_5", "lean", spec_tb, 18, 96, 5),
        ("track_a_id_500", "track_a", ta_id, 14, 140, batch_problems),
        ("track_a_rung1_140", "track_a", ta_r1, 14, 140, batch_problems),
        ("track_b_id_500", "lean", tb_id, 18, 96, batch_problems),
        ("lean_init_30", "lean", tb_transfer, 18, 96, 15),
    ]
    for name, backend, probs, mt, mc, bp in specs:
        ts = time.time()
        rep = evaluate_policy_batched(
            model,
            probs,
            k=1,
            temperature=0.0,
            use_mask=False,
            max_turns=mt,
            max_cmd_tokens=mc,
            batch_problems=bp,
            device=device,
            seed=seed,
            return_outcomes=True,
            backend=backend,
            wit_policy=wit_policy,
        )
        rep["elapsed_s"] = round(time.time() - ts, 2)
        attach_wilson_cis(rep)
        c1["benchmarks"][name] = rep
        print(
            f"  [UNMASKED {name:18s}] {rep['pass_count']}/{rep['num_problems']} "
            f"({rep['pass@1']*100:.1f}%, CI [{rep['wilson_95'][0]*100:.1f}%, {rep['wilson_95'][1]*100:.1f}%]) "
            f"E_TERM={rep['e_term_rate']*100:.2f}% ({rep['elapsed_s']}s)",
            flush=True,
        )

    # Compare paired vs. masked Exp 12 outcomes!
    if Path(exp12_cache_json).exists():
        e12 = json.loads(Path(exp12_cache_json).read_text(encoding="utf-8"))
        masked_map = {
            "spec_track_a_4": e12["spec_all_9"]["track_a_4"]["problem_outcomes"],
            "spec_track_b_5": e12["spec_all_9"]["track_b_5"]["problem_outcomes"],
            "track_a_id_500": e12["track_a"]["id_500"]["problem_outcomes"],
            "track_a_rung1_140": e12["track_a"]["rung1_140"]["problem_outcomes"],
            "track_b_id_500": e12["track_b"]["id_500"]["problem_outcomes"],
            "lean_init_30": e12["track_b"]["lean_init_30_k1"]["problem_outcomes"],
        }
        print("\n  --- Paired McNemar: Unmasked vs. Masked (`grpo_joint_ab`) ---", flush=True)
        for name, m_out in masked_map.items():
            mc = compare_outcomes_paired(
                c1["benchmarks"][name]["problem_outcomes"],
                m_out,
                label_a="unmasked",
                label_b="masked",
            )
            c1["paired_unmasked_vs_masked"][name] = mc
            ov = mc["overall"]
            print(
                f"    {name:18s}: masked={ov['b_pass']}/{ov['n']} vs unmasked={ov['a_pass']}/{ov['n']} "
                f"| b(unm_only)={ov['b']} c(mask_only)={ov['c']} p={ov['p_value']:.4g}",
                flush=True,
            )

    c1["elapsed_s"] = round(time.time() - t0, 2)
    results["control1_unmasked"] = c1
    _save_json(out_path, results)
    print(f"Saved Control 1 (unmasked) to {out_path} ({c1['elapsed_s']}s)", flush=True)
    return results


def run_control2_stepmatched(
    *,
    checkpoint: str | Path = "checkpoints/sft_track_b_plain_stepmatched.pt",
    exp09_cache_json: str | Path = "checkpoints/exp09_track_b_sft.json",
    exp10_cache_json: str | Path = "checkpoints/exp10_track_b_grpo.json",
    exp11_cache_json: str | Path = "checkpoints/exp11_joint_ab.json",
    out_json: str | Path = "checkpoints/exp13b_reviewer_controls.json",
    wit_policy: str = "latest_1",
    batch_problems: int = 25,
    device: str = "cuda",
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate step-matched (`3,920` steps) Track-B-only control vs. 1,600-step TB SFT and Joint A+B SFT."""
    t0 = time.time()
    out_path = Path(out_json)
    results = _load_or_init_json(out_path)
    model, ckpt_meta = load_checkpoint(checkpoint, device=device)

    tb_id = load_eval_problems("data/track_b_v1/eval_problems.jsonl")
    tb_ood = load_eval_problems("data/track_b_v1/ood_eval_problems.jsonl")
    tb_transfer = list(LEAN_INIT_TRANSFER_BENCHMARK)
    spec_tb = [
        {"id": ex["id"], "family": ex["id"], "setup_cmds": list(ex["setup_cmds"])}
        for ex in SPEC_WORKED_EXAMPLES
        if ex.get("backend") == "lean"
    ]

    c2: dict[str, Any] = {
        "checkpoint": str(checkpoint),
        "best_step": ckpt_meta.get("step"),
        "best_val_loss": ckpt_meta.get("val_loss"),
        "wit_policy": wit_policy,
        "benchmarks": {},
        "lean_zero_axiom_audit": {},
        "paired_vs_tb_sft_1600": {},
        "paired_vs_joint_ab_sft": {},
    }

    print(f"\n=== CONTROL 2: STEP-MATCHED TRACK-B CONTROL (3,920 steps) on {Path(checkpoint).name} ===", flush=True)
    for name, probs, k, temp, bp in (
        ("spec_track_b_5", spec_tb, 1, 0.0, 5),
        ("track_b_id_500", tb_id, 1, 0.0, batch_problems),
        ("track_b_ood_180", tb_ood, 1, 0.0, batch_problems),
        ("lean_init_30_k1", tb_transfer, 1, 0.0, 15),
        ("lean_init_30_k4", tb_transfer, 4, 0.6, 8),
    ):
        ts = time.time()
        rep = evaluate_policy_batched(
            model,
            probs,
            k=k,
            temperature=temp,
            use_mask=True,
            max_turns=18,
            max_cmd_tokens=96,
            batch_problems=bp,
            device=device,
            seed=seed,
            return_outcomes=True,
            backend="lean",
            wit_policy=wit_policy,
        )
        rep["elapsed_s"] = round(time.time() - ts, 2)
        attach_wilson_cis(rep)
        c2["benchmarks"][name] = rep
        rate = rep["pass_count"] / max(1, rep["num_problems"])
        print(
            f"  [STEP-MATCHED {name:16s}] {rep['pass_count']}/{rep['num_problems']} "
            f"({rate*100:.1f}%, CI [{rep['wilson_95'][0]*100:.1f}%, {rep['wilson_95'][1]*100:.1f}%]) "
            f"E_TERM={rep['e_term_rate']*100:.2f}% ({rep['elapsed_s']}s)",
            flush=True,
        )

    audit = audit_lean_init_zero_axioms(model, device=device, wit_policy=wit_policy, seed=seed)
    c2["lean_zero_axiom_audit"] = audit
    print(
        f"  [Zero-Axiom Audit] pure_0ax={audit['pure_0ax']}/26, pure_via_smt={audit['pure_via_smt']}/26, "
        f"inv_ok={audit['inv_ok']}/4",
        flush=True,
    )

    # Paired McNemar vs. 1,600-step Track-B SFT specialist (Exp 09 / Exp 10)
    if Path(exp09_cache_json).exists():
        e9 = json.loads(Path(exp09_cache_json).read_text(encoding="utf-8"))
        c2["paired_vs_tb_sft_1600"]["track_b_id_500"] = compare_outcomes_paired(
            c2["benchmarks"]["track_b_id_500"]["problem_outcomes"],
            e9["id_500"]["problem_outcomes"],
            label_a="tb_stepmatched_3920",
            label_b="tb_specialist_1600",
        )
        c2["paired_vs_tb_sft_1600"]["track_b_ood_180"] = compare_outcomes_paired(
            c2["benchmarks"]["track_b_ood_180"]["problem_outcomes"],
            e9["ood_180"]["greedy_k1"]["problem_outcomes"],
            label_a="tb_stepmatched_3920",
            label_b="tb_specialist_1600",
        )
    if Path(exp10_cache_json).exists():
        e10 = json.loads(Path(exp10_cache_json).read_text(encoding="utf-8"))
        for jkey, tag in (("lean_init_30_k1", "greedy_k1"), ("lean_init_30_k4", "sample_k4_t06")):
            c2["paired_vs_tb_sft_1600"][jkey] = compare_outcomes_paired(
                c2["benchmarks"][jkey]["problem_outcomes"],
                e10["lean_init_transfer_30"]["sft_track_b"][tag]["problem_outcomes"],
                label_a="tb_stepmatched_3920",
                label_b="tb_specialist_1600",
            )

    # Paired McNemar vs. Joint A+B SFT (`3,920` steps, Exp 11)
    if Path(exp11_cache_json).exists():
        e11 = json.loads(Path(exp11_cache_json).read_text(encoding="utf-8"))
        for jkey, e11_key in (
            ("track_b_id_500", "id_500"),
            ("track_b_ood_180", "ood_180"),
            ("lean_init_30_k1", "lean_init_30_k1"),
            ("lean_init_30_k4", "lean_init_30_k4"),
        ):
            c2["paired_vs_joint_ab_sft"][jkey] = compare_outcomes_paired(
                e11["track_b"][e11_key]["problem_outcomes"],
                c2["benchmarks"][jkey]["problem_outcomes"],
                label_a="joint_ab_sft_3920",
                label_b="tb_stepmatched_3920",
            )

    print("\n  --- Paired McNemar: Step-Matched (3,920) vs. TB Specialist (1,600) ---", flush=True)
    for k, v in c2["paired_vs_tb_sft_1600"].items():
        ov = v["overall"]
        print(f"    {k:18s}: 1600={ov['b_pass']}/{ov['n']} -> 3920={ov['a_pass']}/{ov['n']} | b={ov['b']} c={ov['c']} p={ov['p_value']:.4g}", flush=True)

    print("\n  --- Paired McNemar: Joint A+B SFT (3,920) vs. Step-Matched TB (3,920) ---", flush=True)
    for k, v in c2["paired_vs_joint_ab_sft"].items():
        ov = v["overall"]
        print(f"    {k:18s}: tb_3920={ov['b_pass']}/{ov['n']} -> joint_3920={ov['a_pass']}/{ov['n']} | b(joint_only)={ov['b']} c(tb_only)={ov['c']} p={ov['p_value']:.4g}", flush=True)

    c2["elapsed_s"] = round(time.time() - t0, 2)
    results["control2_stepmatched"] = c2
    _save_json(out_path, results)
    print(f"Saved Control 2 (step-matched) to {out_path} ({c2['elapsed_s']}s)", flush=True)
    return results


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Experiment 13b Reviewer Controls")
    sub = p.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("unmasked", help="Run Control 1: raw 256-way unmasked greedy decoding")
    p1.add_argument("--checkpoint", type=str, default="checkpoints/grpo_joint_ab_plain_12l_256d.pt")
    p1.add_argument("--out-json", type=str, default="checkpoints/exp13b_reviewer_controls.json")
    p1.add_argument("--wit-policy", type=str, default="latest_1")
    p1.add_argument("--batch-problems", type=int, default=25)
    p1.add_argument("--device", type=str, default="cuda")
    p1.add_argument("--seed", type=int, default=42)

    p2 = sub.add_parser("stepmatched", help="Run Control 2: evaluate 3,920-step Track-B-only control")
    p2.add_argument("--checkpoint", type=str, default="checkpoints/sft_track_b_plain_stepmatched.pt")
    p2.add_argument("--out-json", type=str, default="checkpoints/exp13b_reviewer_controls.json")
    p2.add_argument("--wit-policy", type=str, default="latest_1")
    p2.add_argument("--batch-problems", type=int, default=25)
    p2.add_argument("--device", type=str, default="cuda")
    p2.add_argument("--seed", type=int, default=42)

    args = p.parse_args(argv)
    if args.cmd == "unmasked":
        run_control1_unmasked(
            checkpoint=args.checkpoint,
            out_json=args.out_json,
            wit_policy=args.wit_policy,
            batch_problems=args.batch_problems,
            device=args.device,
            seed=args.seed,
        )
    else:
        run_control2_stepmatched(
            checkpoint=args.checkpoint,
            out_json=args.out_json,
            wit_policy=args.wit_policy,
            batch_problems=args.batch_problems,
            device=args.device,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
