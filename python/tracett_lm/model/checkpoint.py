"""Checkpoint loading and saving helpers for ``TraceTTLM``.

Preserves 100% compatibility with existing ``checkpoints/*.pt`` files while
allowing optional auxiliary state dicts (e.g., future Phase 7.2 value heads).
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import torch

from tracett_lm.model.transformer import ModelConfig, TraceTTLM


def load_checkpoint(
    checkpoint_path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[TraceTTLM, dict[str, Any]]:
    """Load a ``TraceTTLM`` and its checkpoint metadata dict from disk."""
    ckpt = torch.load(Path(checkpoint_path), map_location=device, weights_only=False)
    config_dict = ckpt["model_config"]
    config = ModelConfig(**config_dict)
    model = TraceTTLM(config)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    return model, ckpt


def save_checkpoint(
    checkpoint_path: str | Path,
    model: TraceTTLM,
    *,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Save ``model`` (unwrapping ``torch.compile`` if needed) plus optional metadata/auxiliary states."""
    raw_model: TraceTTLM = getattr(model, "_orig_mod", model)
    out_path = Path(checkpoint_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model_config": dataclasses.asdict(raw_model.config),
        "model_state_dict": raw_model.state_dict(),
    }
    if extra:
        payload.update(extra)
    torch.save(payload, out_path)
    return out_path
