"""Optimizers, parameter splitting, and WSD LR schedule for TraceTTLM."""

from __future__ import annotations

from collections.abc import Callable, Iterable
import math

import torch
import torch.nn as nn
from torch.optim import Optimizer

from tracett_lm.model.transformer import MUDDConnection

_CUDA_NS_COMPILED: Callable[
    [torch.Tensor, tuple[float, float, float], int, float, torch.dtype],
    torch.Tensor,
] | None = None
_CUDA_NS_DTYPE: torch.dtype | None = None


def _ns_core(
    G: torch.Tensor,
    ns_coefficients: tuple[float, float, float],
    ns_steps: int,
    eps: float,
    compute_dtype: torch.dtype,
) -> torch.Tensor:
    a, b, c = ns_coefficients
    X = G.float()
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + eps)
    if compute_dtype != torch.float32:
        X = X.to(compute_dtype)

    tall = X.size(-2) > X.size(-1)
    if tall:
        X = X.mT

    for _ in range(ns_steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X

    if tall:
        X = X.mT
    return X.to(G.dtype)


def _get_cuda_ns_dtype() -> torch.dtype:
    global _CUDA_NS_DTYPE
    if _CUDA_NS_DTYPE is None:
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported(
            including_emulation=False
        ):
            _CUDA_NS_DTYPE = torch.bfloat16
        else:
            _CUDA_NS_DTYPE = torch.float16
    return _CUDA_NS_DTYPE


def _get_cuda_ns_fn() -> Callable[
    [torch.Tensor, tuple[float, float, float], int, float, torch.dtype],
    torch.Tensor,
]:
    global _CUDA_NS_COMPILED
    if _CUDA_NS_COMPILED is None:
        _CUDA_NS_COMPILED = torch.compile(_ns_core)
    return _CUDA_NS_COMPILED


def _zeropower_via_newtonschulz(
    G: torch.Tensor,
    ns_coefficients: tuple[float, float, float] = (3.4445, -4.7750, 2.0315),
    ns_steps: int = 5,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Orthogonalize 2D matrix ``G`` via quintic Newton-Schulz iterations.

    Runs eager fp32 on CPU (avoiding ``torch.compile`` and fp16 CPU matmul
    limitations) and lazily compiled bf16/fp16 on CUDA.
    """
    if G.device.type == "cuda":
        return _get_cuda_ns_fn()(G, ns_coefficients, ns_steps, eps, _get_cuda_ns_dtype())
    return _ns_core(G, ns_coefficients, ns_steps, eps, torch.float32)


class FastMuon(Optimizer):
    """Muon optimizer for 2D hidden weight matrices using Newton-Schulz orthogonalization."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter] | Iterable[dict],
        lr: float = 1e-3,
        weight_decay: float = 0.1,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_coefficients: tuple[float, float, float] = (3.4445, -4.7750, 2.0315),
        eps: float = 1e-7,
        ns_steps: int = 5,
        adjust_lr_fn: str | None = None,
    ) -> None:
        if adjust_lr_fn not in (None, "original", "match_rms_adamw", "spectral_unclamped"):
            raise ValueError(f"Unsupported adjust_lr_fn: {adjust_lr_fn!r}")
        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
            ns_coefficients=ns_coefficients,
            eps=eps,
            ns_steps=ns_steps,
            adjust_lr_fn=adjust_lr_fn,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Callable[[], torch.Tensor] | None = None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr: float = group["lr"]
            wd: float = group["weight_decay"]
            mu: float = group["momentum"]
            nesterov: bool = group["nesterov"]
            coeffs: tuple[float, float, float] = group["ns_coefficients"]
            eps: float = group["eps"]
            ns_steps: int = group["ns_steps"]
            adjust_fn: str | None = group["adjust_lr_fn"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.ndim != 2:
                    raise ValueError(
                        f"FastMuon only supports 2D parameters, got shape {tuple(p.shape)}"
                    )
                g = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)

                buf = state["momentum_buffer"]
                buf.lerp_(g, 1.0 - mu)
                update = g.lerp(buf, mu) if nesterov else buf

                ortho = _zeropower_via_newtonschulz(update, coeffs, ns_steps, eps)

                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)

                a, b = p.shape[0], p.shape[1]
                if adjust_fn == "match_rms_adamw":
                    scale = 0.2 * math.sqrt(max(a, b))
                elif adjust_fn == "spectral_unclamped":
                    scale = math.sqrt(a / b)
                else:  # None or "original"
                    scale = math.sqrt(max(1.0, a / b))

                p.add_(ortho, alpha=-lr * scale)
        return loss


def split_muon_and_adamw_params(
    model: nn.Module,
) -> tuple[list[nn.Parameter], list[nn.Parameter], list[nn.Parameter]]:
    """Partition model parameters into ``(muon_params, adamw_decay_params, adamw_nodecay_params)``.

    - ``muon_params``: 2D hidden projection weights (attention & FFN linears).
    - ``adamw_decay_params``: 2D MUDD dynamic MLP weights (``w1``, ``w2``).
    - ``adamw_nodecay_params``: Embeddings, MUDD ``static_weights``, and all 1D gains/biases.
    """
    non_muon_decay_ids: set[int] = set()
    non_muon_nodecay_ids: set[int] = set()
    for module in model.modules():
        if isinstance(module, nn.Embedding):
            non_muon_nodecay_ids.add(id(module.weight))
        if isinstance(module, MUDDConnection):
            non_muon_nodecay_ids.add(id(module.static_weights))
            non_muon_decay_ids.add(id(module.w1.weight))
            non_muon_decay_ids.add(id(module.w2.weight))

    muon_params: list[nn.Parameter] = []
    adamw_decay_params: list[nn.Parameter] = []
    adamw_nodecay_params: list[nn.Parameter] = []

    for p in model.parameters():
        if not p.requires_grad:
            continue
        pid = id(p)
        if pid in non_muon_nodecay_ids or p.ndim < 2:
            adamw_nodecay_params.append(p)
        elif pid in non_muon_decay_ids:
            adamw_decay_params.append(p)
        else:
            muon_params.append(p)

    return muon_params, adamw_decay_params, adamw_nodecay_params


def wsd_lr_scale(
    step: int,
    total_steps: int,
    warmup_steps: int,
    decay_start_frac: float = 0.75,
) -> float:
    """Warmup-Stable-Decay (WSD) learning-rate multiplier with ``1 - sqrt`` cooldown."""
    if total_steps <= 0:
        return 0.0
    if step < warmup_steps:
        return max(0.0, (step + 1) / max(1, warmup_steps))
    decay_start = int(decay_start_frac * total_steps)
    if step < decay_start:
        return 1.0
    progress = (step - decay_start) / max(1, total_steps - decay_start)
    progress = min(max(progress, 0.0), 1.0)
    return max(0.0, 1.0 - math.sqrt(progress))
