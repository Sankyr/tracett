"""Fast CPU unit tests for Phase 7.2 ValueHead & Transition-JEPA paired trainer."""

from __future__ import annotations

import torch

from tracett_lm.eval.benchmarks.souper import SOUPER_TRANSFER_BENCHMARK
from tracett_lm.model import ModelConfig, TraceTTLM
from tracett_lm.train.value_trainer import (
    compute_binary_auroc,
    compute_calibration_metrics,
    harvest_transitions_from_problems,
    precompute_transition_features,
    train_value_head_paired_arms,
)


def test_auroc_and_calibration_metrics_exact() -> None:
    assert compute_binary_auroc([0.1, 0.4, 0.6, 0.9], [0, 0, 1, 1]) == 1.0
    assert compute_binary_auroc([0.9, 0.6, 0.4, 0.1], [0, 0, 1, 1]) == 0.0
    assert compute_binary_auroc([0.5, 0.5, 0.5, 0.5], [0, 1, 0, 1]) == 0.5
    cal = compute_calibration_metrics([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1])
    assert cal["auroc"] == 1.0
    assert cal["brier"] < 0.05


def test_paired_value_head_and_jepa_trainer_smoke_cpu() -> None:
    torch.manual_seed(55)
    cfg = ModelConfig.preset("tiny_test")
    cfg.use_mudd = False
    cfg.use_xsa = False
    backbone = TraceTTLM(cfg)

    recs = harvest_transitions_from_problems(
        backbone,
        SOUPER_TRANSFER_BENCHMARK[:2],
        backend="track_a",
        rollouts_per_problem=2,
        temps=(0.0, 0.8),
        max_turns=4,
        max_cmd_tokens=20,
        batch_episodes=4,
        device="cpu",
        seed=42,
    )
    assert len(recs) >= 4
    feats = precompute_transition_features(backbone, recs, device="cpu", batch_size=8)
    assert feats["h_t"].shape == (len(recs), cfg.d_model)
    assert feats["h_next"].shape == (len(recs), cfg.d_model)
    assert feats["a_t"].shape == (len(recs), cfg.d_model)

    # Synthetic separable binary target check on paired trainer
    n = 40
    h_pos = torch.randn(n // 2, cfg.d_model) + 1.0
    h_neg = torch.randn(n // 2, cfg.d_model) - 1.0
    syn = {
        "h_t": torch.cat([h_pos, h_neg], dim=0),
        "h_next": torch.cat([h_pos + 0.1, h_neg - 0.1], dim=0),
        "a_t": torch.randn(n, cfg.d_model),
        "y_qed": torch.cat([torch.ones(n // 2), torch.zeros(n // 2)], dim=0),
        "y_steps": torch.rand(n),
    }
    out = train_value_head_paired_arms(
        syn, syn, d_model=cfg.d_model, adapter_hidden=32, epochs=10, batch_size=16, device="cpu", seed=42
    )
    assert out["stats_bce"]["best_val_auroc"] > 0.90
    assert out["stats_jepa"]["best_val_auroc"] > 0.90
    assert out["jepa"] is not None
