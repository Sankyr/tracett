import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        # Learned per-channel gain vector g, shape (d_model,)
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (..., d_model), e.g. (batch, seq_len, 4096)
        # Upcast to float32 so squaring/summing doesn't overflow or lose precision in bf16/fp16
        x_fp32 = x.float()

        # 1 / RMS(x) = rsqrt(mean(x^2) + eps), shape: (..., 1)
        inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)

        # Normalize, cast back to original dtype, and scale by learned gain g
        x_hat = (x_fp32 * inv_rms).type_as(x)
        return x_hat * self.weight

class MUDDConnection(nn.Module):
    """
    Multiway Dynamic Dense (MUDD) connection (Xiao et al., 2025).

    Given `num_prev` historical states [X_0, ..., X_{k-1}], each (B, T, d_model),
    produces `num_ways` decoupled streams of shape (B, T, d_model):
        H^{(s)} = sum_{i=0}^{k-1} alpha_{i}^{(s)} * X_i
    where:
        alpha = static_weights + W_2(GELU(W_1(RMSNorm(X_{k-1}))))
    """
    def __init__(self, d_model: int, num_prev: int, num_ways: int, constrain_residual: bool = True):
        super().__init__()
        self.num_prev = num_prev
        self.num_ways = num_ways
        self.constrain_residual = constrain_residual

        # Static base weights: [0, ..., 0, 1] per stream -> exact standard residual at step 0
        static = torch.zeros(num_ways, num_prev)
        static[:, -1] = 1.0
        self.static_weights = nn.Parameter(static)

        # Lightweight per-token dynamic weight generator
        hidden_dim = num_ways * num_prev
        self.norm = RMSNorm(d_model)
        self.w1 = nn.Linear(d_model, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, hidden_dim, bias=False)

        nn.init.normal_(self.w1.weight, mean=0.0, std=d_model ** -0.5)
        nn.init.zeros_(self.w2.weight)  # dynamic offset starts at 0

    def forward(self, xs: list[torch.Tensor]) -> tuple[torch.Tensor, ...]:
        assert len(xs) == self.num_prev, f"Expected {self.num_prev} states, got {len(xs)}"
        x_last = xs[-1]
        B, T, _ = x_last.shape

        # Dynamic mixing weights: (B, T, num_ways, num_prev)
        # Let norm -> w1 -> gelu -> w2 run cleanly under the outer autocast
        dyn = self.w2(F.gelu(self.w1(self.norm(x_last)))).view(
            B, T, self.num_ways, self.num_prev
        )
        # Keep the tiny affine sum-to-1 constraint in fp32 for precision
        alpha = self.static_weights.float().view(1, 1, self.num_ways, self.num_prev) + dyn.float()

        # Apply affine sum-to-1 ONLY to the last way (the residual stream R)
        if self.constrain_residual:
            alpha_other = alpha[:, :, :-1, :]
            alpha_r = alpha[:, :, -1:, :]
            # Preserves signed subtraction (e.g. [+1.0, -0.5] -> L1=1.5 untouched) while preventing >1.5x blowup
            l1 = alpha_r.abs().sum(dim=-1, keepdim=True)
            alpha_r = alpha_r * (1.5 / l1.clamp(min=1.5))
            alpha = torch.cat([alpha_other, alpha_r], dim=2)

        # Weighted cross-layer sum:
        # (B, T, num_ways, num_prev) @ (B, T, num_prev, d_model) -> (B, T, num_ways, d_model)
        # Cast xs[0] (embedding, often fp32) to x_last.dtype so stack doesn't silently promote to fp32
        target_dtype = x_last.dtype
        stacked = torch.stack([x.to(target_dtype) for x in xs], dim=2)
        out = torch.matmul(alpha.to(target_dtype), stacked)

        return out.unbind(dim=2)

def build_doc_positions_and_mask(
    inputs: torch.Tensor,  # (B, T)
    bos_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, T = inputs.shape
    device = inputs.device

    is_bos = inputs == bos_id                                            # (B, T)
    doc_id = is_bos.cumsum(dim=1)                                        # (B, T)

    # Reset position_ids to 0 at every <bos> without Python loops
    idx = torch.arange(T, device=device).unsqueeze(0).expand(B, T)       # (B, T)
    last_bos_idx = torch.where(is_bos, idx, 0).cummax(dim=1).values      # (B, T)
    position_ids = idx - last_bos_idx                                    # (B, T)

    # Block-diagonal causal mask: True = attend, False = mask out
    causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=device))
    same_doc = doc_id.unsqueeze(2) == doc_id.unsqueeze(1)                # (B, T, T)
    attn_mask = (same_doc & causal).unsqueeze(1)                         # (B, 1, T, T)

    return position_ids, attn_mask

class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int = 4096, theta: float = 10_000.0):
        super().__init__()
        assert head_dim % 2 == 0
        self.head_dim = head_dim

        # recommendation such that 10-25% of elements stay within 90 degrees of their original position (90 degrees relative to a close token)
        print(
            f"Recommended theta range: "
            f"({(math.pi / (2 * max_seq_len)) ** (-1 / 0.9)}, "
            f"{(math.pi / (2 * max_seq_len)) ** (-1 / 0.75)})"
        )

        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)          # (max_seq_len, head_dim // 2)
        emb = torch.cat((freqs, freqs), dim=-1)   # (max_seq_len, head_dim)

        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(
        self,
        q: torch.Tensor,  # (..., T, head_dim)
        k: torch.Tensor,  # (..., T, head_dim)
        position_ids: torch.Tensor | None = None,  # (T,) or (B, T)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if position_ids is None:
            T = q.shape[-2]
            if T > self.cos_cached.shape[0]:
                raise ValueError(f"Sequence length {T} exceeds max_seq_len {self.cos_cached.shape[0]}")
            cos = self.cos_cached[:T]             # (T, head_dim)
            sin = self.sin_cached[:T]
        else:
            cos = self.cos_cached[position_ids]   # (T, head_dim) or (B, T, head_dim)
            sin = self.sin_cached[position_ids]
            if q.ndim == 4 and position_ids.ndim == 2:
                cos = cos.unsqueeze(1)            # (B, 1, T, head_dim)
                sin = sin.unsqueeze(1)

        # Rotate in fp32 for stability in bf16/fp16, then cast back
        q_rot = (q.float() * cos + self._rotate_half(q.float()) * sin).to(q.dtype)
        k_rot = (k.float() * cos + self._rotate_half(k.float()) * sin).to(k.dtype)
        return q_rot, k_rot

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)

class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 4,
        head_dim: int | None = None,
        rotary_emb: RotaryEmbedding | None = None,
        n_layers: int = 1,
        use_xsa: bool = True,
        chunk_matrices: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        if head_dim is None:
            assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
            self.head_dim = d_model // n_heads
        else:
            self.head_dim = head_dim

        self.inner_dim = self.n_heads * self.head_dim
        self.rotary_emb = (
            rotary_emb if rotary_emb is not None else RotaryEmbedding(self.head_dim)
        )
        self.use_xsa = use_xsa
        assert self.rotary_emb.head_dim == self.head_dim

        # Per-head QK-Norm (shared gain of shape (head_dim,) across heads, Qwen3/Gemma-2 style)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

        self.chunk_matrices = chunk_matrices
        if self.chunk_matrices:
            self.w_qkv = nn.Linear(d_model, 3 * self.inner_dim, bias=False)
        else:
            self.w_q = nn.Linear(d_model, self.inner_dim, bias=False)
            self.w_k = nn.Linear(d_model, self.inner_dim, bias=False)
            self.w_v = nn.Linear(d_model, self.inner_dim, bias=False)
        self.w_o = nn.Linear(self.inner_dim, d_model, bias=False)

        std = d_model ** -0.5
        if self.chunk_matrices:
            nn.init.normal_(self.w_qkv.weight, mean=0.0, std=std)
        else:
            nn.init.normal_(self.w_q.weight, mean=0.0, std=std)
            nn.init.normal_(self.w_k.weight, mean=0.0, std=std)
            nn.init.normal_(self.w_v.weight, mean=0.0, std=std)

        # Fan-in of w_o is inner_dim (n_heads * head_dim)
        nn.init.normal_(
            self.w_o.weight,
            mean=0.0,
            std=1.0 / math.sqrt(2 * n_layers * self.inner_dim),
        )

    def forward(
        self,
        H_q: torch.Tensor,                            # (B, T, d_model)
        H_k: torch.Tensor | None = None,              # (B, T, d_model), defaults to H_q
        H_v: torch.Tensor | None = None,              # (B, T, d_model), defaults to H_q
        position_ids: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T, _ = H_q.shape
        shared_input = H_k is None and H_v is None
        H_k = H_q if H_k is None else H_k
        H_v = H_q if H_v is None else H_v

        # 1. Project Q, K, V from their (possibly decoupled MUDD) streams
        if self.chunk_matrices:
            if shared_input:
                q, k, v = self.w_qkv(H_q).chunk(3, dim=-1)
            else:
                w_q, w_k, w_v = self.w_qkv.weight.chunk(3, dim=0)
                q = F.linear(H_q, w_q)
                k = F.linear(H_k, w_k)
                v = F.linear(H_v, w_v)
        else:
            q = self.w_q(H_q)
            k = self.w_k(H_k)
            v = self.w_v(H_v)

        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # 2. QK-Norm + RoPE
        q, k = self.rotary_emb(self.q_norm(q), self.k_norm(k), position_ids=position_ids)

        # 3. Scaled dot-product causal attention
        Z = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=(attn_mask is None),)

        # 4. XSA per head
        if self.use_xsa:
            v_hat = F.normalize(v.float(), p=2, dim=-1, eps=1e-6)
            Z_f = Z.float()
            Z = (Z_f - (Z_f * v_hat).sum(dim=-1, keepdim=True) * v_hat).to(H_q.dtype)

        # 5. Merge heads and project back to d_model
        Z = Z.transpose(1, 2).reshape(B, T, self.inner_dim)
        return self.w_o(Z)

class SwiGLUFFNBlock(nn.Module):
    def __init__(self, d_model: int = 4096, d_ff: int = 11008, n_layers: int = 1, chunk_matrices: bool = False):
        super().__init__()
        self.chunk_matrices = chunk_matrices
        if self.chunk_matrices:
            self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        else:
            self.w_gate = nn.Linear(d_model, d_ff, bias=False)
            self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

        std = d_model ** -0.5
        if self.chunk_matrices:
            nn.init.normal_(self.w_gate_up.weight, mean=0.0, std=std)
        else:
            nn.init.normal_(self.w_gate.weight, mean=0.0, std=std)
            nn.init.normal_(self.w_up.weight, mean=0.0, std=std)
        nn.init.normal_(self.w_down.weight, mean=0.0, std=1.0 / math.sqrt(2 * n_layers * d_ff))

    def forward(self, h_prime: torch.Tensor) -> torch.Tensor:
        # h_prime: (B, T, d_model)
        if self.chunk_matrices:
            gate, up = self.w_gate_up(h_prime).chunk(2, dim=-1)
        else:
            gate = self.w_gate(h_prime)
            up = self.w_up(h_prime)
        return self.w_down(F.silu(gate) * up)

class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 4,
        head_dim: int | None = None,
        d_ff: int | None = None,
        rotary_emb: RotaryEmbedding | None = None,
        n_layers: int = 1,
        layer_idx: int = 0,
        use_xsa: bool = True,
        use_mudd: bool = True,
    ):
        super().__init__()
        self.use_mudd = use_mudd

        # Attention MUDD: 4 decoupled streams (Q, K, V, R) over all (2 * layer_idx + 1) prior states
        if use_mudd and layer_idx > 0:
            self.attn_mudd = MUDDConnection(d_model, num_prev=2 * layer_idx + 1, num_ways=4)
            self.attn_norm_q = RMSNorm(d_model)
            self.attn_norm_k = RMSNorm(d_model)
            self.attn_norm_v = RMSNorm(d_model)
            self.attn_norm = None
        else:
            self.attn_mudd = None
            self.attn_norm = RMSNorm(d_model)

        self.attn = MultiHeadAttention(
            d_model,
            n_heads=n_heads,
            head_dim=head_dim,
            rotary_emb=rotary_emb,
            n_layers=n_layers,
            use_xsa=use_xsa,
        )

        # FFN MUDD: 2 decoupled streams (FFN_in, R_ffn) over all (2 * layer_idx + 2) prior states
        self.ffn_mudd = (
            MUDDConnection(d_model, num_prev=2 * layer_idx + 2, num_ways=2)
            if use_mudd
            else None
        )

        self.ffn_norm = RMSNorm(d_model)
        d_ff = d_ff if d_ff is not None else math.ceil(d_model * 8 / (3 * 256)) * 256
        self.ffn = SwiGLUFFNBlock(d_model, d_ff=d_ff, n_layers=n_layers)

    def forward(
        self,
        xs: list[torch.Tensor],
        position_ids: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        # 1. Attention sub-layer with 4-way MUDD (Q, K, V, R)
        if self.attn_mudd is not None:
            H_q, H_k, H_v, H_r = self.attn_mudd(xs)
            attn_out = self.attn(
                self.attn_norm_q(H_q),
                self.attn_norm_k(H_k),
                self.attn_norm_v(H_v),
                position_ids=position_ids,
                attn_mask=attn_mask
            )
        else:
            H_r = xs[-1]
            attn_out = self.attn(self.attn_norm(H_r), position_ids=position_ids, attn_mask=attn_mask)

        H = H_r + attn_out
        xs = xs + [H] if self.use_mudd else [H]

        # 2. FFN sub-layer with 2-way MUDD (FFN_in, R_ffn)
        if self.ffn_mudd is not None:
            H_ffn, H_r_ffn = self.ffn_mudd(xs)
        else:
            H_ffn = H_r_ffn = xs[-1]

        H = H_r_ffn + self.ffn(self.ffn_norm(H_ffn))
        xs = xs + [H] if self.use_mudd else [H]

        return xs


class TinyLLM(nn.Module):
    def __init__(
        self,
        vocab_size: int = 8192,
        d_model: int = 256,
        n_heads: int = 4,
        head_dim: int | None = None,
        d_ff: int | None = None,
        max_seq_len: int = 512,
        theta: float = 2000,
        n_layers: int = 2,
        use_xsa: bool = True,
        use_mudd: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.use_mudd = use_mudd

        rotary_emb = RotaryEmbedding(
            head_dim if head_dim is not None else d_model // n_heads,
            max_seq_len,
            theta=theta,
        )

        self.transformer_blocks = nn.ModuleList(
            TransformerBlock(
                d_model,
                n_heads=n_heads,
                head_dim=head_dim,
                rotary_emb=rotary_emb,
                d_ff=d_ff,
                n_layers=n_layers,
                layer_idx=i,
                use_xsa=use_xsa,
                use_mudd=use_mudd,
            )
            for i in range(n_layers)
        )

        # Final 1-way MUDD readout across [H_embed, H_attn_0, H_ffn_0, ..., H_ffn_{L-1}]
        self.final_mudd = (
            MUDDConnection(d_model, num_prev=2 * n_layers + 1, num_ways=1, constrain_residual=False)
            if use_mudd
            else None
        )

        self.final_norm = RMSNorm(d_model)
        self.w_embed = nn.Embedding(vocab_size, d_model)

        std = 0.4 / d_model ** 0.5
        nn.init.normal_(self.w_embed.weight, mean=0.0, std=std)

    def forward(
        self,
        tokens: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        tokens: (B, T) integer token IDs in [0, vocab_size)
        returns: (B, T, vocab_size) next-token logits
        """
        H = self.w_embed(tokens) * math.sqrt(self.d_model)
        xs = [H]

        for transformer_block in self.transformer_blocks:
            xs = transformer_block(xs, position_ids=position_ids, attn_mask=attn_mask)

        if self.final_mudd is not None:
            (H,) = self.final_mudd(xs)
        else:
            H = xs[-1]

        logits = F.linear(self.final_norm(H), self.w_embed.weight)
        return logits


import math
import torch
from torch.optim import Optimizer

_NS_DTYPE = (
    torch.bfloat16
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)
    else torch.float16
)

@torch.compile
def _zeropower_via_newtonschulz(G: torch.Tensor, ns_coefficients=(3.4445, -4.7750, 2.0315), ns_steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    a, b, c = ns_coefficients
    X = G.float()
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + eps)
    X = X.to(_NS_DTYPE)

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

class FastMuon(Optimizer):
    def __init__(
        self,
        params,
        lr: float = 1e-3,
        weight_decay: float = 0.1,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_coefficients=(3.4445, -4.7750, 2.0315),
        eps: float = 1e-7,
        ns_steps: int = 5,
        adjust_lr_fn: str | None = None,
    ):
        defaults = dict(
            lr=lr, weight_decay=weight_decay, momentum=momentum,
            nesterov=nesterov, ns_coefficients=ns_coefficients,
            eps=eps, ns_steps=ns_steps, adjust_lr_fn=adjust_lr_fn,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            mu = group["momentum"]
            nesterov = group["nesterov"]
            coeffs = group["ns_coefficients"]
            eps = group["eps"]
            ns_steps = group["ns_steps"]
            adjust_fn = group["adjust_lr_fn"]

            for p in group["params"]:
                if p.grad is None:
                    continue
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

import math
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

@torch.inference_mode()
def evaluate_perplexity(model, val_loader, device, amp_dtype, use_amp):
    torch.cuda.empty_cache()
    raw_model = getattr(model, "_orig_mod", model)
    raw_model.eval()
    device_type = "cuda" if device.startswith("cuda") else "cpu"
    total_loss = 0.0
    total_tokens = 0

    for tokens in val_loader:
        tokens = tokens.to(device, non_blocking=True)
        inputs, targets = tokens[:, :-1], tokens[:, 1:]

        with torch.amp.autocast(device_type=device_type, dtype=amp_dtype, enabled=use_amp):
            position_ids, attn_mask = build_doc_positions_and_mask(inputs, bos_id=1)
            logits = raw_model(inputs, position_ids, attn_mask)
            loss = F.cross_entropy(
                logits.float().reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                reduction="sum",
            )

        total_loss += loss.item()
        total_tokens += targets.numel()

    avg_loss = total_loss / total_tokens
    val_ppl = math.exp(min(avg_loss, 100.0))
    torch.cuda.empty_cache()
    return avg_loss, val_ppl

def split_muon_and_adamw_params(model: nn.Module):
    # Exclude embedding tables and output head from Muon (even though they are 2D)
    non_muon_decay_ids = set()
    non_muon_nodecay_ids = set()
    for name, module in model.named_modules():
        if isinstance(module, nn.Embedding):
            non_muon_nodecay_ids.add(id(module.weight))
        # if name.endswith(("lm_head", "head", "output")) and hasattr(module, "weight"):
        #     non_muon_decay_ids.add(id(module.weight))
        if isinstance(module, MUDDConnection):
            non_muon_nodecay_ids.add(id(module.static_weights))
            non_muon_decay_ids.add(id(module.w1.weight))
            non_muon_decay_ids.add(id(module.w2.weight))

    muon_params = []
    adamw_decay_params = []
    adamw_nodecay_params = []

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


def train(
    model,
    train_loader,
    val_loader,
    *,
    epochs: int = 3,
    grad_accum_steps: int = 4,
    max_lr: float = 1.5e-3,          # AdamW peak LR (embeddings, lm_head, 1D norms)
    muon_lr: float = 1.5e-3,         # Muon peak LR (same scale when using match_rms_adamw)
    min_lr_ratio: float = 0.1,       # Cosine decay floor as a fraction of peak LR
    warmup_steps: int = 300,
    weight_decay: float = 0.02,
    grad_clip: float = 1.0,
    eval_interval: int = 500,
    global_step = 0,
    checkpoint_path: str = "models/best_model.pt",
    device: str = "cuda",
):
    model.to(device)
    device_type = "cuda" if device.startswith("cuda") else "cpu"

    if device_type == "cuda":
        # amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        amp_dtype = torch.float16
    else:
        amp_dtype = torch.float32
    print(amp_dtype)
    use_amp = amp_dtype in (torch.bfloat16, torch.float16)
    scaler = torch.amp.GradScaler(device_type, enabled=(amp_dtype == torch.float16))

    # Split parameters cleanly between Muon (2D hidden) and AdamW (embeddings, lm_head, 1D)
    muon_params, adamw_decay_params, adamw_nodecay_params = split_muon_and_adamw_params(model)
    print(
        f"Muon params: {sum(p.numel() for p in muon_params):,} | "
        f"AdamW params: {sum(p.numel() for p in adamw_decay_params + adamw_nodecay_params):,}"
    )

    # optimizer_muon = torch.optim.Muon(
    #     muon_params,
    #     lr=muon_lr,
    #     weight_decay=0.07,
    #     momentum=0.85,
    #     nesterov=True,
    #     adjust_lr_fn="match_rms_adamw",
    # )

    optimizer_muon = FastMuon(
        muon_params,
        lr=muon_lr,
        weight_decay=0.06,
        momentum=0.85,
        nesterov=True,
        adjust_lr_fn="match_rms_adamw",
    )

    adamw_groups = [
        g for g in [
            {"params": adamw_decay_params, "weight_decay": weight_decay},
            {"params": adamw_nodecay_params, "weight_decay": 0.0},
        ]
        if g["params"]
    ]
    optimizer_adamw = torch.optim.AdamW(
        adamw_groups,
        lr=max_lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=(device_type == "cuda"),
    )
    optimizers = (optimizer_muon, optimizer_adamw)

    steps_per_epoch = len(train_loader) // grad_accum_steps
    total_steps = steps_per_epoch * epochs

    def get_lr_scale(step: int) -> float:
        decay_start = int(0.75 * total_steps)
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        if step < decay_start:
            return 1.0
        progress = (step - decay_start) / max(1, total_steps - decay_start)
        return max(0.0, 1.0 - math.sqrt(progress))  # sqrt decay to 0.0

    best_val_ppl = float("inf")
    Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)

    def run_eval_and_save(epoch: int, step: int):
        nonlocal best_val_ppl
        val_loss, val_ppl = evaluate_perplexity(model, val_loader, device, amp_dtype, use_amp)
        model.train()

        improved = val_ppl < best_val_ppl
        if improved:
            best_val_ppl = val_ppl
            raw_model = getattr(model, "_orig_mod", model)
            torch.save(
                {
                    "model_state_dict": raw_model.state_dict(),
                    "muon_optimizer_state_dict": optimizer_muon.state_dict(),
                    "adamw_optimizer_state_dict": optimizer_adamw.state_dict(),
                    "epoch": epoch,
                    "step": step,
                    "val_loss": val_loss,
                    "val_ppl": val_ppl,
                },
                checkpoint_path,
            )

        tag = " [saved best]" if improved else ""
        print(f"step {step:>6}/{total_steps} | val_loss {val_loss:.4f} | val_ppl {val_ppl:.2f}{tag}")
        return val_loss

    model.train()
    for epoch in range(1, epochs + 1):
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        accum_loss = 0.0
        micro_step = 0

        train_loader.dataset.set_offset((epoch - 1) * (train_loader.dataset.block_size // epochs))  # 0, 170, 341 for 3 epochs
        for tokens in train_loader:
            if micro_step >= steps_per_epoch * grad_accum_steps:
                break

            tokens = tokens.to(device, non_blocking=True)
            inputs, targets = tokens[:, :-1], tokens[:, 1:]

            with torch.amp.autocast(device_type=device_type, dtype=amp_dtype, enabled=use_amp):
                position_ids, attn_mask = build_doc_positions_and_mask(inputs, bos_id=1)
                logits = model(inputs, position_ids, attn_mask)
                loss = F.cross_entropy(
                    logits.float().reshape(-1, logits.size(-1)),
                    targets.reshape(-1),
                )
                scaled_loss = loss / grad_accum_steps

            scaler.scale(scaled_loss).backward()
            accum_loss += loss.item() / grad_accum_steps
            micro_step += 1

            if micro_step % grad_accum_steps == 0:
                scale = get_lr_scale(global_step)
                cur_muon_lr = muon_lr * scale
                cur_adamw_lr = max_lr * scale

                # Linearly ramp Muon momentum from 0.85 -> 0.95 over warmup_steps
                mom_frac = min(global_step / max(1, warmup_steps), 1.0)
                cur_momentum = 0.85 + (0.95 - 0.85) * mom_frac

                for group in optimizer_muon.param_groups:
                    group["lr"] = cur_muon_lr
                    group["momentum"] = cur_momentum
                for group in optimizer_adamw.param_groups:
                    group["lr"] = cur_adamw_lr

                # Unscale BOTH optimizers before clipping, step BOTH, then update scaler ONCE
                for opt in optimizers:
                    scaler.unscale_(opt)
                total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                stepped = torch.isfinite(total_norm).item()
                if stepped:
                  for opt in optimizers:
                      scaler.step(opt)
                  global_step += 1
                scaler.update()
                for opt in optimizers:
                    opt.zero_grad(set_to_none=True)

                if stepped:
                    if global_step % 100 == 0 or global_step == 1 or global_step == total_steps:
                        print(
                            f"epoch {epoch} | step {global_step:>6}/{total_steps} "
                            f"| train_loss {accum_loss:.4f} | muon_lr {cur_muon_lr:.2e} "
                            f"| adamw_lr {cur_adamw_lr:.2e} | total_norm {total_norm:.2f} | VRAM allocated {torch.cuda.max_memory_allocated() / 1e9:.2f}GB",
                            flush=True,
                        )

                    if global_step % eval_interval == 0:
                        val_loss = run_eval_and_save(epoch, global_step)
                        if not math.isfinite(val_loss):
                            print("Stopping early due to non-finite val_loss.", flush=True)
                            return best_val_ppl

                accum_loss = 0.0

    if global_step % eval_interval != 0:
        run_eval_and_save(epochs, global_step)

    print(f"Done. Best validation perplexity: {best_val_ppl:.2f} (saved to {checkpoint_path})")
    return best_val_ppl

print('Using PyTorch version:', torch.__version__)
if torch.cuda.is_available():
    print('Using GPU, device name:', torch.cuda.get_device_name(0))
    device = torch.device('cuda')
else:
    print('No GPU found, using CPU instead.')
    device = torch.device('cpu')

model = TinyLLM(d_model=256, n_heads=4, n_layers=10, use_mudd=True).to(device)
print(model)
print(f'total_params: {sum(p.numel() for p in model.parameters() if p.requires_grad)}')
model = torch.compile(model)