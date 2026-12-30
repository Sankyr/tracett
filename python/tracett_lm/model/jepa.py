"""Auxiliary Action-Conditioned Transition-JEPA predictor for Phase 7.2 (`Exp 19`).

Given a current snapshot latent `z_t = adapter(h_t)` and a pooled command embedding
`a_t = pool(w_embed(cmd_tokens))`, predicts the post-kernel next-snapshot latent
`z_hat_{t+1} = P_phi(z_t, a_t) -> sg(z_{t+1}^{EMA})` across every transition (`OK`,
`FAIL ... WIT`, `BACK -> BAN`, `QED`) — including failed/OOD trajectories where
outcome `QED = 0`.

Includes:
- `EMATargetAdapter`: stop-gradient exponential moving average target encoder (discarded at inference).
- `vicreg_loss`: variance + off-diagonal covariance regularization preventing latent collapse.
- `jepa_transition_loss`: normalized latent prediction objective.
- `pre_rank_candidates`: optional zero-kernel-call latent candidate scoring `V(P_phi(z_t, a_t))`
  and epistemic novelty `||P_phi(z_t, a_t) - z_{t+1}||_2`.
"""

from __future__ import annotations

import copy
import dataclasses
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from tracett_lm.model.transformer import RMSNorm
from tracett_lm.model.value_head import ProcessValueHead, SnapshotAdapter


@dataclasses.dataclass
class JEPAConfig:
    """Configuration for :class:`ActionConditionedJEPA`."""

    d_model: int = 256
    predictor_hidden: int | None = None
    ema_tau: float = 0.99
    var_weight: float = 1.0
    cov_weight: float = 0.04
    var_gamma: float = 1.0

    def resolved_hidden(self) -> int:
        return (
            int(self.predictor_hidden)
            if self.predictor_hidden is not None
            else max(64, self.d_model // 2)
        )


def pool_command_embeddings(
    cmd_token_seqs: Sequence[Sequence[int]],
    w_embed: nn.Embedding,
    *,
    device: str | torch.device,
) -> torch.Tensor:
    """Mean-pool backbone token embeddings for each variable-length command -> `(B, d_model)`."""
    dev = torch.device(device)
    d_model = int(w_embed.embedding_dim)
    if not cmd_token_seqs:
        return torch.empty((0, d_model), dtype=torch.float32, device=dev)

    emb_w = w_embed.weight.detach().to(device=dev, dtype=torch.float32)
    out = torch.zeros((len(cmd_token_seqs), d_model), dtype=torch.float32, device=dev)
    for i, seq in enumerate(cmd_token_seqs):
        if not seq:
            continue
        idx = torch.tensor(seq, dtype=torch.long, device=dev)
        out[i] = emb_w.index_select(0, idx).mean(dim=0)
    return out


class ActionConditionedJEPA(nn.Module):
    """Lightweight action-conditioned latent transition predictor `P_phi(z_t, a_t) -> z_{t+1}`."""

    def __init__(self, config: JEPAConfig) -> None:
        super().__init__()
        self.config = config
        hidden = config.resolved_hidden()
        self.action_norm = RMSNorm(config.d_model)
        self.state_norm = RMSNorm(config.d_model)
        self.fc1 = nn.Linear(2 * config.d_model, hidden, bias=True)
        self.fc2 = nn.Linear(hidden, config.d_model, bias=True)
        self.out_norm = RMSNorm(config.d_model)

        nn.init.normal_(self.fc1.weight, mean=0.0, std=(2 * config.d_model) ** -0.5)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, z_t: torch.Tensor, a_t: torch.Tensor) -> torch.Tensor:
        """Predict next-snapshot latent `z_hat_{t+1}` as a residual update from `z_t`."""
        inp = torch.cat([self.state_norm(z_t.float()), self.action_norm(a_t.float())], dim=-1)
        delta = self.fc2(F.silu(self.fc1(inp)))
        return self.out_norm(z_t.float() + delta)

    @torch.inference_mode()
    def pre_rank_candidates(
        self,
        z_t: torch.Tensor,
        cmd_token_seqs: Sequence[Sequence[int]],
        w_embed: nn.Embedding,
        value_head: ProcessValueHead,
    ) -> list[float]:
        """Zero-kernel-call latent candidate scoring `V(P_phi(z_t, a_t))` for one parent state `z_t`."""
        if not cmd_token_seqs:
            return []
        dev = next(self.parameters()).device
        z_single = z_t.to(device=dev, dtype=torch.float32)
        if z_single.ndim == 1:
            z_single = z_single.unsqueeze(0)
        z_batch = z_single.expand(len(cmd_token_seqs), -1)
        a_batch = pool_command_embeddings(cmd_token_seqs, w_embed, device=dev)
        z_next_pred = self(z_batch, a_batch)
        v_logit, _ = value_head.predict_from_latent(z_next_pred)
        return [float(p) for p in torch.sigmoid(v_logit).cpu().tolist()]

    @torch.inference_mode()
    def epistemic_novelty(
        self,
        z_t: torch.Tensor,
        a_t: torch.Tensor,
        z_next_actual: torch.Tensor,
    ) -> torch.Tensor:
        """Return per-sample latent prediction surprise `||P_phi(z_t, a_t) - z_{t+1}||_2`."""
        z_pred = self(z_t, a_t)
        return (z_pred - z_next_actual.float()).norm(p=2, dim=-1)


class EMATargetAdapter(nn.Module):
    """Stop-gradient EMA copy of `SnapshotAdapter` providing stable JEPA targets."""

    def __init__(self, online_adapter: SnapshotAdapter, tau: float = 0.99) -> None:
        super().__init__()
        self.tau = float(tau)
        self.adapter = copy.deepcopy(online_adapter)
        for p in self.adapter.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, online_adapter: SnapshotAdapter) -> None:
        t = self.tau
        for p_tgt, p_src in zip(self.adapter.parameters(), online_adapter.parameters(), strict=True):
            p_tgt.data.mul_(t).add_(p_src.data, alpha=1.0 - t)

    @torch.no_grad()
    def forward(self, raw_hidden: torch.Tensor) -> torch.Tensor:
        return self.adapter(raw_hidden.float())


def vicreg_loss(
    z: torch.Tensor,
    *,
    var_weight: float = 1.0,
    cov_weight: float = 0.04,
    gamma: float = 1.0,
    eps: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute VICReg variance + off-diagonal covariance regularization on `(B, D)` latents."""
    zf = z.float()
    if zf.ndim != 2 or zf.shape[0] < 2:
        zero = zf.new_zeros(())
        return zero, zero, zero

    B, D = zf.shape
    z_centered = zf - zf.mean(dim=0, keepdim=True)
    std = torch.sqrt(z_centered.var(dim=0, unbiased=False) + eps)
    var_l = F.relu(gamma - std).mean()

    cov = (z_centered.T @ z_centered) / float(max(1, B - 1))
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_l = off_diag.pow(2).sum() / float(D)
    total = float(var_weight) * var_l + float(cov_weight) * cov_l
    return total, var_l, cov_l


def jepa_transition_loss(
    z_pred: torch.Tensor,
    z_target: torch.Tensor,
) -> torch.Tensor:
    """Scale-stable latent transition MSE + cosine distance loss against stop-grad EMA targets."""
    zp = F.normalize(z_pred.float(), p=2, dim=-1, eps=1e-6)
    zt = F.normalize(z_target.detach().float(), p=2, dim=-1, eps=1e-6)
    return F.mse_loss(zp, zt)
