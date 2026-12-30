"""CPU unit tests for Phase 7.2 ProcessValueHead and ActionConditionedJEPA."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from tracett_lm.model import (
    ActionConditionedJEPA,
    EMATargetAdapter,
    JEPAConfig,
    ModelConfig,
    ProcessValueHead,
    TraceTTLM,
    ValueHeadConfig,
    extract_backbone_final_hidden,
    jepa_transition_loss,
    load_value_head,
    pool_command_embeddings,
    save_value_head,
    vicreg_loss,
)


def test_value_head_batched_extraction_parity_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(11)
    cfg = ModelConfig.preset("tiny_test")
    cfg.use_mudd = False
    cfg.use_xsa = False
    backbone = TraceTTLM(cfg)
    backbone.eval()

    vh = ProcessValueHead(ValueHeadConfig(d_model=cfg.d_model, adapter_hidden=32))
    vh.eval()

    seqs = [
        [1, 10, 20, 30, 40],
        [1, 5, 6, 7, 8, 9, 11, 12, 13],
        [1, 99, 100],
    ]
    h_batch = extract_backbone_final_hidden(backbone, seqs, device="cpu")
    assert h_batch.shape == (3, cfg.d_model)
    for i, s in enumerate(seqs):
        h_single = extract_backbone_final_hidden(backbone, [s], device="cpu")
        assert (h_batch[i : i + 1] - h_single).abs().max().item() < 1e-5

    probs, latents = vh.score_snapshots(backbone, seqs, device="cpu", return_latents=True)
    assert len(probs) == 3
    assert all(0.0 < p < 1.0 for p in probs)
    assert latents.shape == (3, cfg.d_model)

    # Save + reload roundtrip
    out = save_value_head(tmp_path / "vh.pt", vh, extra={"tag": "unit_test"})
    vh2, meta = load_value_head(out, device="cpu")
    assert meta["tag"] == "unit_test"
    probs2 = vh2.score_snapshots(backbone, seqs, device="cpu")
    assert probs == probs2


def test_action_conditioned_jepa_ema_vicreg_and_prerank() -> None:
    torch.manual_seed(23)
    cfg = ModelConfig.preset("tiny_test")
    cfg.use_mudd = False
    cfg.use_xsa = False
    backbone = TraceTTLM(cfg)
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad_(False)

    vh = ProcessValueHead(ValueHeadConfig(d_model=cfg.d_model, adapter_hidden=32))
    jepa = ActionConditionedJEPA(JEPAConfig(d_model=cfg.d_model, predictor_hidden=32, ema_tau=0.9))
    ema = EMATargetAdapter(vh.adapter, tau=0.9)

    h_t = torch.randn(8, cfg.d_model)
    h_next = torch.randn(8, cfg.d_model)
    cmds = [[10, 11, 12], [20, 21], [30, 31, 32, 33], [40], [50, 51], [60], [70, 71], [80, 81]]
    labels = torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0])

    a_t = pool_command_embeddings(cmds, backbone.w_embed, device="cpu")
    assert a_t.shape == (8, cfg.d_model)

    v_logit, s_pred, z_t = vh(h_t)
    assert s_pred is not None
    z_target = ema(h_next)
    z_pred = jepa(z_t, a_t)

    loss_bce = F.binary_cross_entropy_with_logits(v_logit, labels)
    loss_jepa = jepa_transition_loss(z_pred, z_target)
    loss_reg, var_l, cov_l = vicreg_loss(z_t)
    total = loss_bce + 0.5 * loss_jepa + 0.1 * loss_reg
    total.backward()

    assert torch.isfinite(total) and var_l >= 0.0 and cov_l >= 0.0
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in vh.adapter.parameters())
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in jepa.parameters())
    assert all(p.grad is None for p in ema.parameters())

    # EMA update moves target weights smoothly toward updated online weights
    with torch.no_grad():
        vh.adapter.w2.weight.add_(0.1)
    before = ema.adapter.w2.weight.clone()
    ema.update(vh.adapter)
    assert not torch.equal(before, ema.adapter.w2.weight)

    # Zero-kernel-call latent pre-ranking & epistemic novelty
    vh.eval()
    jepa.eval()
    scores = jepa.pre_rank_candidates(z_t[0], cmds[:4], backbone.w_embed, vh)
    assert len(scores) == 4 and all(0.0 < s < 1.0 for s in scores)
    nov = jepa.epistemic_novelty(z_t, a_t, z_target)
    assert nov.shape == (8,) and torch.isfinite(nov).all()
