"""Shared-backbone Process Value Head `V(snapshot)` for Phase 7.2 (`Arm D` `BAN`-PUCT).

Attaches a lightweight residual `SnapshotAdapter` + scalar value head to
`TraceTTLM.forward_hidden(...)`'s final token of a `<Z1><Z2><Z3>` snapshot to predict
`P(QED | snapshot)` (and optional normalized steps remaining), leaving the base policy
transformer weights 100% untouched.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from tracett_lm.model.decode import amp_context
from tracett_lm.model.transformer import RMSNorm, TraceTTLM
from tracett_lm.tokens import BOS_ID, PAD_ID


@dataclasses.dataclass
class ValueHeadConfig:
    """Configuration for :class:`ProcessValueHead`."""

    d_model: int = 256
    adapter_hidden: int | None = None
    dropout: float = 0.0
    predict_steps: bool = True

    def resolved_hidden(self) -> int:
        return int(self.adapter_hidden) if self.adapter_hidden is not None else max(64, self.d_model // 2)


class SnapshotAdapter(nn.Module):
    """Lightweight near-identity residual adapter over frozen `forward_hidden` latents.

    Zero-initializing `w2` guarantees that at step 0 `adapter(h) == RMSNorm(h)`, allowing
    both BCE-only and Transition-JEPA value-head arms to start from identical representations
    without mutating the base `TraceTTLM` policy weights.
    """

    def __init__(self, d_model: int, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm_in = RMSNorm(d_model)
        self.w1 = nn.Linear(d_model, hidden_dim, bias=True)
        self.w2 = nn.Linear(hidden_dim, d_model, bias=False)
        self.drop = nn.Dropout(dropout)
        self.norm_out = RMSNorm(d_model)

        nn.init.normal_(self.w1.weight, mean=0.0, std=d_model**-0.5)
        nn.init.zeros_(self.w1.bias)
        nn.init.zeros_(self.w2.weight)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        delta = self.w2(self.drop(F.silu(self.w1(self.norm_in(h)))))
        return self.norm_out(h + delta)


class ProcessValueHead(nn.Module):
    """Shared-backbone Process Value Head `V(snapshot) -> P(QED | snapshot)`."""

    def __init__(self, config: ValueHeadConfig) -> None:
        super().__init__()
        self.config = config
        self.adapter = SnapshotAdapter(
            d_model=config.d_model,
            hidden_dim=config.resolved_hidden(),
            dropout=config.dropout,
        )
        self.value_proj = nn.Linear(config.d_model, 1, bias=True)
        nn.init.normal_(self.value_proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.value_proj.bias)

        self.steps_proj: nn.Linear | None = (
            nn.Linear(config.d_model, 1, bias=True) if config.predict_steps else None
        )
        if self.steps_proj is not None:
            nn.init.normal_(self.steps_proj.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.steps_proj.bias)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def encode_latent(self, raw_hidden: torch.Tensor) -> torch.Tensor:
        """Map backbone final-token hidden state `(B, d_model)` into adapted latent `z_t`."""
        return self.adapter(raw_hidden.float())

    def predict_from_latent(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Predict `(value_logit, steps_pred)` directly from adapted latent `z` `(B, d_model)`."""
        v_logit = self.value_proj(z).squeeze(-1)
        s_pred = torch.sigmoid(self.steps_proj(z).squeeze(-1)) if self.steps_proj is not None else None
        return v_logit, s_pred

    def forward(self, raw_hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Return `(value_logit, steps_pred, adapted_latent)` from backbone final-token hidden state."""
        z = self.encode_latent(raw_hidden)
        v_logit, s_pred = self.predict_from_latent(z)
        return v_logit, s_pred, z

    @torch.inference_mode()
    def score_snapshots(
        self,
        backbone: TraceTTLM,
        snapshots: Sequence[Sequence[int]],
        *,
        device: str | torch.device = "cuda",
        batch_size: int = 32,
        num_loops: int | None = None,
        return_latents: bool = False,
    ) -> list[float] | tuple[list[float], torch.Tensor]:
        """Batched GPU scoring of variable-length snapshot token sequences -> `P(QED) in [0, 1]`."""
        if not snapshots:
            empty_z = torch.empty((0, self.config.d_model), dtype=torch.float32)
            return ([], empty_z) if return_latents else []

        dev = torch.device(device)
        raw_backbone: TraceTTLM = getattr(backbone, "_orig_mod", backbone)
        max_seq_len = int(raw_backbone.config.max_seq_len)
        was_b_train = raw_backbone.training
        was_v_train = self.training
        raw_backbone.eval()
        self.eval()

        probs_out: list[float] = []
        latents_out: list[torch.Tensor] = []
        try:
            for start in range(0, len(snapshots), batch_size):
                chunk = snapshots[start : start + batch_size]
                h_last = extract_backbone_final_hidden(
                    raw_backbone,
                    chunk,
                    device=dev,
                    max_seq_len=max_seq_len,
                    num_loops=num_loops,
                )
                v_logit, _, z = self(h_last)
                probs = torch.sigmoid(v_logit).float().cpu().tolist()
                probs_out.extend(float(p) for p in probs)
                if return_latents:
                    latents_out.append(z.detach().cpu())
        finally:
            raw_backbone.train(was_b_train)
            self.train(was_v_train)

        if return_latents:
            return probs_out, torch.cat(latents_out, dim=0)
        return probs_out


def extract_backbone_final_hidden(
    backbone: TraceTTLM,
    token_seqs: Sequence[Sequence[int]],
    *,
    device: str | torch.device,
    max_seq_len: int | None = None,
    num_loops: int | None = None,
) -> torch.Tensor:
    """Extract the final non-pad token's normalized hidden state `(B, d_model)` from `backbone`."""
    dev = torch.device(device)
    raw_backbone: TraceTTLM = getattr(backbone, "_orig_mod", backbone)
    cap = int(raw_backbone.config.max_seq_len if max_seq_len is None else max_seq_len)

    trimmed: list[list[int]] = []
    for seq in token_seqs:
        s = list(seq)
        if not s:
            s = [BOS_ID]
        elif len(s) > cap:
            s = [BOS_ID] + s[-(cap - 1) :]
        trimmed.append(s)

    B = len(trimmed)
    lens = [len(s) for s in trimmed]
    max_len = max(lens)
    pad_lens = [max_len - l for l in lens]

    # Left-pad so the final token of every sequence sits cleanly at index -1
    input_ids = torch.full((B, max_len), PAD_ID, dtype=torch.long, device=dev)
    pos_ids = torch.zeros((B, max_len), dtype=torch.long, device=dev)
    attn_mask = torch.zeros((B, 1, max_len, max_len), dtype=torch.bool, device=dev)
    causal = torch.tril(torch.ones((max_len, max_len), dtype=torch.bool, device=dev))

    for bi, s in enumerate(trimmed):
        pl = pad_lens[bi]
        l = lens[bi]
        input_ids[bi, pl:] = torch.tensor(s, dtype=torch.long, device=dev)
        pos_ids[bi, pl:] = torch.arange(l, dtype=torch.long, device=dev)
        valid_k = torch.arange(max_len, device=dev) >= pl
        row_mask = causal & valid_k.unsqueeze(0)
        if pl > 0:
            eye = torch.arange(pl, device=dev)
            row_mask[eye, eye] = True
        attn_mask[bi, 0] = row_mask

    with amp_context(dev):
        hidden = raw_backbone.forward_hidden(
            input_ids,
            position_ids=pos_ids,
            attn_mask=attn_mask,
            use_cache=False,
            num_loops=num_loops,
        )
    assert isinstance(hidden, torch.Tensor)
    return hidden[:, -1, :].float()


def save_value_head(
    path: str | Path,
    value_head: ProcessValueHead,
    *,
    jepa_state_dict: dict[str, Any] | None = None,
    jepa_config: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Save a :class:`ProcessValueHead` (and optional Transition-JEPA predictor) cleanly to disk."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "value_head_config": dataclasses.asdict(value_head.config),
        "value_head_state_dict": value_head.state_dict(),
    }
    if jepa_state_dict is not None:
        payload["jepa_state_dict"] = jepa_state_dict
    if jepa_config is not None:
        payload["jepa_config"] = jepa_config
    if extra:
        payload.update(extra)
    torch.save(payload, out)
    return out


def load_value_head(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[ProcessValueHead, dict[str, Any]]:
    """Load a :class:`ProcessValueHead` and its checkpoint dict from disk."""
    ckpt = torch.load(Path(path), map_location=device, weights_only=False)
    cfg = ValueHeadConfig(**ckpt["value_head_config"])
    vh = ProcessValueHead(cfg)
    vh.load_state_dict(ckpt["value_head_state_dict"])
    vh.to(device)
    return vh, ckpt
