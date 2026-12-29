"""Balanced Joint Track A + Track B `.pt` shard merger (`data/joint.py`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
from typing import Any

import torch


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




def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Build gradient-balanced Joint Track A + Track B SFT shards")
    p.add_argument("--track-a-dir", type=str, default="data/sft_v2")
    p.add_argument("--track-b-dir", type=str, default="data/track_b_v1")
    p.add_argument("--out-dir", type=str, default="data/joint_ab_v2")
    p.add_argument("--track-b-weight-scale", type=float, default=2.5)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)
    summary = build_joint_ab_dataset(
        track_a_dir=args.track_a_dir,
        track_b_dir=args.track_b_dir,
        out_dir=args.out_dir,
        track_b_weight_scale=args.track_b_weight_scale,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
