"""Milestone 5 Capstone (Experiment 11): Joint Track A + Track B Single-Model Pipeline.

Combines verified Track-A (`data/sft_v2/`) and Track-B (`data/track_b_v1/`) SFT shards
into a single gradient-balanced dataset (`data/joint_ab_v1/`) so one ~9.71M `Plain 12l_256d`
transformer learns BOTH Rust Track-A BV circuit superoptimization and Lean 4 Track-B
dependent-type theorem proving over the exact same frozen 252-token 1-byte vocabulary.

CLI subcommands:
  1. Build merged shards:
     python -m tracett_lm.joint_ab build \
       --track-a-dir data/sft_v2 --track-b-dir data/track_b_v1 \
       --out-dir data/joint_ab_v1 --track-b-weight-scale 2.5

  2. Evaluate Joint checkpoint head-to-head against both specialists (9 Spec examples,
     Track-A ID 500 / Rung-1 140 / OOD 180, Track-B ID 500 / OOD 180 / Lean Init 30):
     python -m tracett_lm.joint_ab eval \
       --checkpoint checkpoints/sft_joint_ab_plain_12l_256d.pt \
       --out-json checkpoints/exp11_joint_ab.json --device cuda
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import time
from typing import Any

import torch
from torch.utils.data import DataLoader

from tracett_lm.ablations import evaluate_policy_batched, load_eval_problems
from tracett_lm.fullset_eval import (
    attach_wilson_cis,
    build_disjoint_rung1_eval,
    compare_outcomes_paired,
)
from tracett_lm.eval.benchmarks.lean_transfer import LEAN_INIT_TRANSFER_BENCHMARK
from tracett_lm.eval.benchmarks.spec import SPEC_WORKED_EXAMPLES
from tracett_lm.model.checkpoint import load_checkpoint
from tracett_lm.sft import PackedSegmentDataset, evaluate_sft


def merge_shards_balanced(
    shard_a_path: str | Path,
    shard_b_path: str | Path,
    out_path: str | Path,
    *,
    track_b_weight_scale: float = 2.5,
    seed: int = 42,
) -> dict[str, Any]:
    """Merge a Track-A shard and a Track-B shard preserving exact `<BOS>` segment boundaries.

    Segments from both domains are deterministically shuffled together; positive loss
    weights (`weights > 0`) on Track-B segments are multiplied by `track_b_weight_scale`
    so shorter Track-B tactic commands contribute balanced gradient mass alongside longer
    Track-A `c_let` DAG commands.
    """
    da = torch.load(Path(shard_a_path), map_location="cpu", weights_only=False)
    db = torch.load(Path(shard_b_path), map_location="cpu", weights_only=False)

    segments: list[tuple[torch.Tensor, torch.Tensor, str]] = []
    for label, d, scale in (("track_a", da, 1.0), ("track_b", db, float(track_b_weight_scale))):
        toks = d["tokens"].to(dtype=torch.uint8).contiguous()
        wts = d["weights"].to(dtype=torch.float32).contiguous()
        offs = d["segment_offsets"].to(dtype=torch.int64).contiguous()
        n_segs = offs.numel() - 1
        for i in range(n_segs):
            s = int(offs[i].item())
            e = int(offs[i + 1].item())
            if e <= s:
                continue
            seg_t = toks[s:e]
            seg_w = wts[s:e] * scale if scale != 1.0 else wts[s:e]
            segments.append((seg_t, seg_w, label))

    rng = random.Random(seed)
    rng.shuffle(segments)

    tok_chunks: list[torch.Tensor] = []
    wt_chunks: list[torch.Tensor] = []
    offsets: list[int] = [0]
    cur = 0
    a_segs = 0
    b_segs = 0
    a_wt_sum = 0.0
    b_wt_sum = 0.0

    for seg_t, seg_w, label in segments:
        tok_chunks.append(seg_t)
        wt_chunks.append(seg_w)
        cur += seg_t.numel()
        offsets.append(cur)
        wsum = float(seg_w.sum().item())
        if label == "track_a":
            a_segs += 1
            a_wt_sum += wsum
        else:
            b_segs += 1
            b_wt_sum += wsum

    all_toks = torch.cat(tok_chunks, dim=0) if tok_chunks else torch.empty(0, dtype=torch.uint8)
    all_wts = torch.cat(wt_chunks, dim=0) if wt_chunks else torch.empty(0, dtype=torch.float32)
    seg_offs = torch.tensor(offsets, dtype=torch.int64)

    meta = {
        "backend": "joint_ab",
        "track_a_source": str(shard_a_path),
        "track_b_source": str(shard_b_path),
        "track_a_segments": a_segs,
        "track_b_segments": b_segs,
        "num_segments": len(segments),
        "num_tokens": int(all_toks.numel()),
        "positive_weight_tokens": int((all_wts > 0).sum().item()),
        "track_b_weight_scale": float(track_b_weight_scale),
        "track_a_weight_mass": round(a_wt_sum, 2),
        "track_b_weight_mass": round(b_wt_sum, 2),
        "track_b_mass_fraction": round(b_wt_sum / max(1e-9, a_wt_sum + b_wt_sum), 4),
        "seed": seed,
        "vocab_size": 256,
        "used_vocab_size": 252,
    }

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "tokens": all_toks,
            "weights": all_wts,
            "segment_offsets": seg_offs,
            "meta": meta,
        },
        out_p,
    )
    return meta


def build_joint_ab_dataset(
    *,
    track_a_dir: str | Path = "data/sft_v2",
    track_b_dir: str | Path = "data/track_b_v1",
    out_dir: str | Path = "data/joint_ab_v1",
    track_b_weight_scale: float = 2.5,
    seed: int = 42,
) -> dict[str, Any]:
    ta = Path(track_a_dir)
    tb = Path(track_b_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    train_meta = merge_shards_balanced(
        ta / "train.pt",
        tb / "train.pt",
        out / "train.pt",
        track_b_weight_scale=track_b_weight_scale,
        seed=seed,
    )
    val_meta = merge_shards_balanced(
        ta / "val.pt",
        tb / "val.pt",
        out / "val.pt",
        track_b_weight_scale=1.0,  # unweighted val loss for fair apples-to-apples comparison
        seed=seed + 1,
    )
    summary = {"out_dir": str(out), "train": train_meta, "val": val_meta}
    (out / "meta.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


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


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Joint Track A + Track B SFT Builder & Evaluator")
    sub = p.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("build", help="Merge Track-A and Track-B shards into balanced Joint A+B shards")
    pb.add_argument("--track-a-dir", type=str, default="data/sft_v2")
    pb.add_argument("--track-b-dir", type=str, default="data/track_b_v1")
    pb.add_argument("--out-dir", type=str, default="data/joint_ab_v1")
    pb.add_argument("--track-b-weight-scale", type=float, default=2.5)
    pb.add_argument("--seed", type=int, default=42)

    pe = sub.add_parser("eval", help="Evaluate Joint Track A+B checkpoint vs both specialists")
    pe.add_argument("--checkpoint", type=str, default="checkpoints/sft_joint_ab_plain_12l_256d.pt")
    pe.add_argument("--out-json", type=str, default="checkpoints/exp11_joint_ab.json")
    pe.add_argument("--batch-problems", type=int, default=25)
    pe.add_argument("--device", type=str, default="cuda")
    pe.add_argument("--seed", type=int, default=42)

    args = p.parse_args(argv)
    if args.cmd == "build":
        res = build_joint_ab_dataset(
            track_a_dir=args.track_a_dir,
            track_b_dir=args.track_b_dir,
            out_dir=args.out_dir,
            track_b_weight_scale=args.track_b_weight_scale,
            seed=args.seed,
        )
        print(json.dumps(res, indent=2))
    else:
        run_exp11_joint_ab_eval(
            checkpoint=args.checkpoint,
            out_json=args.out_json,
            batch_problems=args.batch_problems,
            device=args.device,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
