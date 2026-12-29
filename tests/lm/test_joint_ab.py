"""CPU unit tests for Joint Track A + Track B shard merging and packed dataset compatibility."""

from __future__ import annotations

from pathlib import Path
import torch

from tracett_lm.data.joint import build_joint_ab_dataset
from tracett_lm.tokens import BOS_ID
from tracett_lm.train.sft import PackedSegmentDataset


def _make_dummy_shard(path: Path, seg_lens: list[int], fill_tok: int) -> None:
    toks: list[int] = []
    wts: list[float] = []
    offs = [0]
    for L in seg_lens:
        toks.append(BOS_ID)
        wts.append(0.0)
        for _ in range(L - 1):
            toks.append(fill_tok)
            wts.append(1.0)
        offs.append(len(toks))
    torch.save(
        {
            "tokens": torch.tensor(toks, dtype=torch.uint8),
            "weights": torch.tensor(wts, dtype=torch.float32),
            "segment_offsets": torch.tensor(offs, dtype=torch.int64),
            "meta": {"dummy": True},
        },
        path,
    )


def test_build_joint_ab_dataset_preserves_bos_and_scales_track_b(tmp_path: Path) -> None:
    ta = tmp_path / "ta"
    tb = tmp_path / "tb"
    out = tmp_path / "joint"
    ta.mkdir()
    tb.mkdir()

    _make_dummy_shard(ta / "train.pt", [12, 16, 20], fill_tok=30)
    _make_dummy_shard(ta / "val.pt", [10, 14], fill_tok=30)
    _make_dummy_shard(tb / "train.pt", [8, 10], fill_tok=40)
    _make_dummy_shard(tb / "val.pt", [9], fill_tok=40)

    summary = build_joint_ab_dataset(
        track_a_dir=ta,
        track_b_dir=tb,
        out_dir=out,
        track_b_weight_scale=2.5,
        seed=42,
    )
    assert summary["train"]["track_a_segments"] == 3
    assert summary["train"]["track_b_segments"] == 2
    assert summary["train"]["num_segments"] == 5
    # Track A positive weight sum = 11 + 15 + 19 = 45; Track B scaled = 2.5 * (7 + 9) = 40
    assert abs(summary["train"]["track_a_weight_mass"] - 45.0) < 1e-5
    assert abs(summary["train"]["track_b_weight_mass"] - 40.0) < 1e-5
    # Val stays unweighted (scale = 1.0)
    assert summary["val"]["track_b_weight_scale"] == 1.0

    # Verify PackedSegmentDataset packs merged shard cleanly and every segment starts with BOS
    merged = torch.load(out / "train.pt", map_location="cpu", weights_only=False)
    offs = merged["segment_offsets"]
    for i in range(offs.numel() - 1):
        assert int(merged["tokens"][int(offs[i])].item()) == BOS_ID
    ds = PackedSegmentDataset(out / "train.pt", block_size=64)
    assert len(ds) >= 1
    assert ds.num_segments == 5
