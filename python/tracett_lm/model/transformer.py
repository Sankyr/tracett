"""TraceTT ~10M-parameter decoder-only transformer architecture.

Adapted from ``docs/archive/model_template.py`` with RMSNorm, MUDD cross-layer dynamic
connections, per-head QK-Norm, RoPE, XSA, SwiGLU, tied 256-token embeddings,
document-packed causal masking, and exact incremental KV-caching.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_checkpoint

KVCacheLayer = tuple[torch.Tensor, torch.Tensor]
KVCache = list[KVCacheLayer]


@dataclass
class ModelConfig:
    """Configuration for :class:`TraceTTLM`."""

    vocab_size: int = 256
    d_model: int = 256
    n_layers: int = 12
    n_heads: int = 8
    head_dim: int | None = None
    d_ff: int | None = 704
    max_seq_len: int = 4096
    theta: float = 10_000.0
    use_mudd: bool = True
    use_xsa: bool = True
    chunk_matrices: bool = False
    # Recurrent-depth (Looped) transformer configuration (n_core_layers == 0 -> standard non-looped)
    n_prelude_layers: int = 0
    n_core_layers: int = 0
    n_coda_layers: int = 0
    num_loops: int = 1
    kv_cache_mode: str = "per_loop"

    @classmethod
    def preset(cls, name: str) -> ModelConfig:
        """Return a named architecture preset."""
        presets: dict[str, ModelConfig] = {
            "8l_160d": cls(
                vocab_size=256,
                d_model=160,
                n_layers=8,
                n_heads=5,
                head_dim=None,
                d_ff=544,
                max_seq_len=4096,
            ),
            "12l_256d": cls(
                vocab_size=256,
                d_model=256,
                n_layers=12,
                n_heads=8,
                head_dim=None,
                d_ff=704,
                max_seq_len=4096,
            ),
            "16l_384d": cls(
                vocab_size=256,
                d_model=384,
                n_layers=16,
                n_heads=6,
                head_dim=None,
                d_ff=1024,
                max_seq_len=4096,
            ),
            "looped_1p_4r_1c_384d": cls(
                vocab_size=256,
                d_model=384,
                n_layers=6,
                n_heads=6,
                head_dim=None,
                d_ff=1024,
                max_seq_len=4096,
                use_mudd=False,
                use_xsa=False,
                n_prelude_layers=1,
                n_core_layers=4,
                n_coda_layers=1,
                num_loops=4,
                kv_cache_mode="per_loop",
            ),
            "looped_tiny_test": cls(
                vocab_size=256,
                d_model=64,
                n_layers=4,
                n_heads=4,
                head_dim=None,
                d_ff=128,
                max_seq_len=512,
                use_mudd=False,
                use_xsa=False,
                n_prelude_layers=1,
                n_core_layers=2,
                n_coda_layers=1,
                num_loops=2,
                kv_cache_mode="per_loop",
            ),
            "8l_320d": cls(
                vocab_size=256,
                d_model=320,
                n_layers=8,
                n_heads=8,
                head_dim=None,
                d_ff=896,
                max_seq_len=4096,
            ),
            "tiny_test": cls(
                vocab_size=256,
                d_model=64,
                n_layers=2,
                n_heads=4,
                head_dim=None,
                d_ff=128,
                max_seq_len=512,
            ),
        }
        if name not in presets:
            raise ValueError(
                f"Unknown ModelConfig preset {name!r}; expected one of {sorted(presets)}"
            )
        return presets[name]


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization with fp32 variance accumulation."""

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        x_hat = (x_fp32 * inv_rms).type_as(x)
        return x_hat * self.weight


class MUDDConnection(nn.Module):
    """Multiway Dynamic Dense (MUDD) cross-layer connection (Xiao et al., 2025).

    Given ``num_prev`` historical per-token states ``[X_0, ..., X_{k-1}]``, each
    of shape ``(B, T, d_model)``, produces ``num_ways`` decoupled streams:
        H^{(s)} = sum_{i=0}^{k-1} alpha_{i}^{(s)} * X_i
    where:
        alpha = static_weights + W_2(GELU(W_1(RMSNorm(X_{k-1}))))

    Because mixing is strictly per-token across layers, MUDD composes cleanly
    with incremental KV caching.
    """

    def __init__(
        self,
        d_model: int,
        num_prev: int,
        num_ways: int,
        constrain_residual: bool = True,
    ) -> None:
        super().__init__()
        self.num_prev = num_prev
        self.num_ways = num_ways
        self.constrain_residual = constrain_residual

        # Static base weights: [0, ..., 0, 1] per stream -> exact standard residual at step 0
        static = torch.zeros(num_ways, num_prev)
        static[:, -1] = 1.0
        self.static_weights = nn.Parameter(static)

        hidden_dim = num_ways * num_prev
        self.norm = RMSNorm(d_model)
        self.w1 = nn.Linear(d_model, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, hidden_dim, bias=False)

        nn.init.normal_(self.w1.weight, mean=0.0, std=d_model**-0.5)
        nn.init.zeros_(self.w2.weight)

    def forward(self, xs: list[torch.Tensor]) -> tuple[torch.Tensor, ...]:
        if len(xs) != self.num_prev:
            raise ValueError(f"Expected {self.num_prev} states, got {len(xs)}")
        x_last = xs[-1]
        B, T, _ = x_last.shape

        dyn = self.w2(F.gelu(self.w1(self.norm(x_last)))).view(
            B, T, self.num_ways, self.num_prev
        )
        alpha = (
            self.static_weights.float().view(1, 1, self.num_ways, self.num_prev)
            + dyn.float()
        )

        # Constrain L1 norm of only the last way (residual stream R) to <= 1.5
        if self.constrain_residual:
            alpha_other = alpha[:, :, :-1, :]
            alpha_r = alpha[:, :, -1:, :]
            l1 = alpha_r.abs().sum(dim=-1, keepdim=True)
            alpha_r = alpha_r * (1.5 / l1.clamp(min=1.5))
            alpha = torch.cat([alpha_other, alpha_r], dim=2)

        target_dtype = x_last.dtype
        stacked = torch.stack([x.to(target_dtype) for x in xs], dim=2)
        out = torch.matmul(alpha.to(target_dtype), stacked)
        return out.unbind(dim=2)


def build_doc_positions_and_mask(
    inputs: torch.Tensor,
    bos_id: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build per-document RoPE position IDs and block-diagonal causal mask.

    Args:
        inputs: Integer token IDs of shape ``(B, T)``.
        bos_id: Token ID marking the start of a new packed document (default ``<BOS>=1``).

    Returns:
        ``(position_ids, attn_mask)`` where ``position_ids`` has shape ``(B, T)``
        (resetting to 0 at every ``bos_id``) and ``attn_mask`` is a boolean tensor
        of shape ``(B, 1, T, T)`` with ``True`` for allowed attention positions.
    """
    B, T = inputs.shape
    device = inputs.device

    is_bos = inputs == bos_id
    doc_id = is_bos.cumsum(dim=1)

    idx = torch.arange(T, device=device).unsqueeze(0).expand(B, T)
    last_bos_idx = torch.where(is_bos, idx, 0).cummax(dim=1).values
    position_ids = idx - last_bos_idx

    causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=device))
    same_doc = doc_id.unsqueeze(2) == doc_id.unsqueeze(1)
    attn_mask = (same_doc & causal).unsqueeze(1)
    return position_ids, attn_mask


class RotaryEmbedding(nn.Module):
    """Rotary Positional Embedding (RoPE) with fp32 rotation for mixed-precision stability."""

    cos_cached: torch.Tensor
    sin_cached: torch.Tensor

    def __init__(
        self,
        head_dim: int,
        max_seq_len: int = 4096,
        theta: float = 10_000.0,
    ) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len

        inv_freq = 1.0 / (
            theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)

        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if position_ids is None:
            T = q.shape[-2]
            if T > self.cos_cached.shape[0]:
                raise ValueError(
                    f"Sequence length {T} exceeds max_seq_len {self.cos_cached.shape[0]}"
                )
            cos = self.cos_cached[:T]
            sin = self.sin_cached[:T]
        else:
            cos = self.cos_cached[position_ids]
            sin = self.sin_cached[position_ids]
            if q.ndim == 4 and position_ids.ndim == 2:
                cos = cos.unsqueeze(1)
                sin = sin.unsqueeze(1)

        q_rot = (q.float() * cos + self._rotate_half(q.float()) * sin).to(q.dtype)
        k_rot = (k.float() * cos + self._rotate_half(k.float()) * sin).to(k.dtype)
        return q_rot, k_rot

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)


class MultiHeadAttention(nn.Module):
    """Multi-head causal self-attention with QK-Norm, RoPE, XSA, and KV caching."""

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 8,
        head_dim: int | None = None,
        rotary_emb: RotaryEmbedding | None = None,
        n_layers: int = 1,
        use_xsa: bool = True,
        chunk_matrices: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        if head_dim is None:
            if d_model % n_heads != 0:
                raise ValueError(
                    f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
                )
            self.head_dim = d_model // n_heads
        else:
            self.head_dim = head_dim

        self.inner_dim = self.n_heads * self.head_dim
        self.rotary_emb = (
            rotary_emb if rotary_emb is not None else RotaryEmbedding(self.head_dim)
        )
        if self.rotary_emb.head_dim != self.head_dim:
            raise ValueError(
                f"rotary_emb.head_dim ({self.rotary_emb.head_dim}) != head_dim ({self.head_dim})"
            )
        self.use_xsa = use_xsa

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

        std = d_model**-0.5
        if self.chunk_matrices:
            nn.init.normal_(self.w_qkv.weight, mean=0.0, std=std)
        else:
            nn.init.normal_(self.w_q.weight, mean=0.0, std=std)
            nn.init.normal_(self.w_k.weight, mean=0.0, std=std)
            nn.init.normal_(self.w_v.weight, mean=0.0, std=std)

        nn.init.normal_(
            self.w_o.weight,
            mean=0.0,
            std=1.0 / math.sqrt(2 * n_layers * self.inner_dim),
        )

    def forward(
        self,
        H_q: torch.Tensor,
        H_k: torch.Tensor | None = None,
        H_v: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        past_kv: KVCacheLayer | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, KVCacheLayer]:
        B, T_new, _ = H_q.shape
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

        q = q.view(B, T_new, self.n_heads, self.head_dim).transpose(1, 2)
        k_new = k.view(B, T_new, self.n_heads, self.head_dim).transpose(1, 2)
        v_new = v.view(B, T_new, self.n_heads, self.head_dim).transpose(1, 2)

        # 2. QK-Norm + RoPE (applied strictly to current positions)
        q, k_new = self.rotary_emb(
            self.q_norm(q), self.k_norm(k_new), position_ids=position_ids
        )

        # 3. Concatenate KV cache if present and select causal mask
        if past_kv is not None:
            past_k, past_v = past_kv
            T_past = past_k.shape[2]
            k_full = torch.cat([past_k, k_new], dim=2)
            v_full = torch.cat([past_v, v_new], dim=2)
            T_total = T_past + T_new

            if attn_mask is not None:
                sdpa_mask = attn_mask
                is_causal = False
            elif T_new == 1:
                sdpa_mask = None
                is_causal = False
            else:
                q_idx = torch.arange(T_past, T_total, device=q.device).unsqueeze(1)
                k_idx = torch.arange(T_total, device=q.device).unsqueeze(0)
                sdpa_mask = k_idx <= q_idx
                is_causal = False
        else:
            k_full = k_new
            v_full = v_new
            sdpa_mask = attn_mask
            is_causal = attn_mask is None

        # 4. Scaled dot-product attention
        Z = F.scaled_dot_product_attention(
            q,
            k_full,
            v_full,
            attn_mask=sdpa_mask,
            is_causal=is_causal,
        )

        # 5. XSA per head (orthogonalize against current token's own v_new)
        if self.use_xsa:
            v_hat = F.normalize(v_new.float(), p=2, dim=-1, eps=1e-6)
            Z_f = Z.float()
            Z = (Z_f - (Z_f * v_hat).sum(dim=-1, keepdim=True) * v_hat).to(H_q.dtype)

        # 6. Merge heads and project back to d_model
        Z = Z.transpose(1, 2).reshape(B, T_new, self.inner_dim)
        out = self.w_o(Z)

        if use_cache:
            return out, (k_full, v_full)
        return out


class SwiGLUFFNBlock(nn.Module):
    """SwiGLU feed-forward network block."""

    def __init__(
        self,
        d_model: int = 256,
        d_ff: int = 704,
        n_layers: int = 1,
        chunk_matrices: bool = False,
    ) -> None:
        super().__init__()
        self.chunk_matrices = chunk_matrices
        if self.chunk_matrices:
            self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        else:
            self.w_gate = nn.Linear(d_model, d_ff, bias=False)
            self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

        std = d_model**-0.5
        if self.chunk_matrices:
            nn.init.normal_(self.w_gate_up.weight, mean=0.0, std=std)
        else:
            nn.init.normal_(self.w_gate.weight, mean=0.0, std=std)
            nn.init.normal_(self.w_up.weight, mean=0.0, std=std)
        nn.init.normal_(
            self.w_down.weight, mean=0.0, std=1.0 / math.sqrt(2 * n_layers * d_ff)
        )

    def forward(self, h_prime: torch.Tensor) -> torch.Tensor:
        if self.chunk_matrices:
            gate, up = self.w_gate_up(h_prime).chunk(2, dim=-1)
        else:
            gate = self.w_gate(h_prime)
            up = self.w_up(h_prime)
        return self.w_down(F.silu(gate) * up)


class TransformerBlock(nn.Module):
    """Single decoder block with optional MUDD connections, XSA attention, and SwiGLU FFN."""

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 8,
        head_dim: int | None = None,
        d_ff: int | None = None,
        rotary_emb: RotaryEmbedding | None = None,
        n_layers: int = 1,
        layer_idx: int = 0,
        use_xsa: bool = True,
        use_mudd: bool = True,
        chunk_matrices: bool = False,
    ) -> None:
        super().__init__()
        self.use_mudd = use_mudd

        if use_mudd and layer_idx > 0:
            self.attn_mudd: MUDDConnection | None = MUDDConnection(
                d_model, num_prev=2 * layer_idx + 1, num_ways=4
            )
            self.attn_norm_q: RMSNorm | None = RMSNorm(d_model)
            self.attn_norm_k: RMSNorm | None = RMSNorm(d_model)
            self.attn_norm_v: RMSNorm | None = RMSNorm(d_model)
            self.attn_norm: RMSNorm | None = None
        else:
            self.attn_mudd = None
            self.attn_norm_q = None
            self.attn_norm_k = None
            self.attn_norm_v = None
            self.attn_norm = RMSNorm(d_model)

        self.attn = MultiHeadAttention(
            d_model,
            n_heads=n_heads,
            head_dim=head_dim,
            rotary_emb=rotary_emb,
            n_layers=n_layers,
            use_xsa=use_xsa,
            chunk_matrices=chunk_matrices,
        )

        self.ffn_mudd: MUDDConnection | None = (
            MUDDConnection(d_model, num_prev=2 * layer_idx + 2, num_ways=2)
            if use_mudd
            else None
        )

        self.ffn_norm = RMSNorm(d_model)
        resolved_d_ff = (
            d_ff if d_ff is not None else math.ceil(d_model * 8 / (3 * 256)) * 256
        )
        self.ffn = SwiGLUFFNBlock(
            d_model,
            d_ff=resolved_d_ff,
            n_layers=n_layers,
            chunk_matrices=chunk_matrices,
        )

    def forward(
        self,
        xs: list[torch.Tensor],
        position_ids: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        past_kv: KVCacheLayer | None = None,
        use_cache: bool = False,
    ) -> list[torch.Tensor] | tuple[list[torch.Tensor], KVCacheLayer]:
        # 1. Attention sub-layer with 4-way MUDD (Q, K, V, R)
        if self.attn_mudd is not None:
            assert (
                self.attn_norm_q is not None
                and self.attn_norm_k is not None
                and self.attn_norm_v is not None
            )
            H_q, H_k, H_v, H_r = self.attn_mudd(xs)
            attn_res = self.attn(
                self.attn_norm_q(H_q),
                self.attn_norm_k(H_k),
                self.attn_norm_v(H_v),
                position_ids=position_ids,
                attn_mask=attn_mask,
                past_kv=past_kv,
                use_cache=use_cache,
            )
        else:
            assert self.attn_norm is not None
            H_r = xs[-1]
            attn_res = self.attn(
                self.attn_norm(H_r),
                position_ids=position_ids,
                attn_mask=attn_mask,
                past_kv=past_kv,
                use_cache=use_cache,
            )

        if use_cache:
            attn_out, present_kv = attn_res  # type: ignore[misc]
        else:
            attn_out = attn_res  # type: ignore[assignment]
            present_kv = None

        H = H_r + attn_out
        xs = xs + [H] if self.use_mudd else [H]

        # 2. FFN sub-layer with 2-way MUDD (FFN_in, R_ffn)
        if self.ffn_mudd is not None:
            H_ffn, H_r_ffn = self.ffn_mudd(xs)
        else:
            H_ffn = H_r_ffn = xs[-1]

        H = H_r_ffn + self.ffn(self.ffn_norm(H_ffn))
        xs = xs + [H] if self.use_mudd else [H]

        if use_cache:
            assert present_kv is not None
            return xs, present_kv
        return xs


class TraceTTLM(nn.Module):
    """TraceTT ~10M-parameter decoder-only language model with tied embeddings."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.d_model = config.d_model
        self.use_mudd = config.use_mudd
        self.gradient_checkpointing: bool = False

        head_dim = (
            config.head_dim
            if config.head_dim is not None
            else config.d_model // config.n_heads
        )
        self.rotary_emb = RotaryEmbedding(
            head_dim=head_dim,
            max_seq_len=config.max_seq_len,
            theta=config.theta,
        )

        if config.n_core_layers > 0:
            if config.use_mudd:
                raise ValueError(
                    "Looped recurrent-depth TraceTTLM requires use_mudd=False (Plain blocks)"
                )
            if config.num_loops < 1:
                raise ValueError(f"num_loops must be >= 1, got {config.num_loops}")
            if config.kv_cache_mode not in ("per_loop", "shared_last"):
                raise ValueError(
                    f"Unsupported kv_cache_mode: {config.kv_cache_mode!r}"
                )
            eff_layers = (
                config.n_prelude_layers
                + config.n_core_layers * config.num_loops
                + config.n_coda_layers
            )
            self.transformer_blocks = nn.ModuleList()
            self.prelude_blocks = nn.ModuleList(
                TransformerBlock(
                    d_model=config.d_model,
                    n_heads=config.n_heads,
                    head_dim=config.head_dim,
                    d_ff=config.d_ff,
                    rotary_emb=self.rotary_emb,
                    n_layers=eff_layers,
                    layer_idx=i,
                    use_xsa=config.use_xsa,
                    use_mudd=False,
                    chunk_matrices=config.chunk_matrices,
                )
                for i in range(config.n_prelude_layers)
            )
            self.core_blocks = nn.ModuleList(
                TransformerBlock(
                    d_model=config.d_model,
                    n_heads=config.n_heads,
                    head_dim=config.head_dim,
                    d_ff=config.d_ff,
                    rotary_emb=self.rotary_emb,
                    n_layers=eff_layers,
                    layer_idx=i,
                    use_xsa=config.use_xsa,
                    use_mudd=False,
                    chunk_matrices=config.chunk_matrices,
                )
                for i in range(config.n_core_layers)
            )
            self.coda_blocks = nn.ModuleList(
                TransformerBlock(
                    d_model=config.d_model,
                    n_heads=config.n_heads,
                    head_dim=config.head_dim,
                    d_ff=config.d_ff,
                    rotary_emb=self.rotary_emb,
                    n_layers=eff_layers,
                    layer_idx=i,
                    use_xsa=config.use_xsa,
                    use_mudd=False,
                    chunk_matrices=config.chunk_matrices,
                )
                for i in range(config.n_coda_layers)
            )
            self.loop_inj_proj: nn.Linear | None = nn.Linear(
                config.d_model, config.d_model, bias=False
            )
            nn.init.normal_(
                self.loop_inj_proj.weight,
                mean=0.0,
                std=0.5 / math.sqrt(config.d_model),
            )
            self.loop_inj_norm: RMSNorm | None = RMSNorm(config.d_model)
            self.final_mudd = None
        else:
            self.transformer_blocks = nn.ModuleList(
                TransformerBlock(
                    d_model=config.d_model,
                    n_heads=config.n_heads,
                    head_dim=config.head_dim,
                    d_ff=config.d_ff,
                    rotary_emb=self.rotary_emb,
                    n_layers=config.n_layers,
                    layer_idx=i,
                    use_xsa=config.use_xsa,
                    use_mudd=config.use_mudd,
                    chunk_matrices=config.chunk_matrices,
                )
                for i in range(config.n_layers)
            )
            self.prelude_blocks = nn.ModuleList()
            self.core_blocks = nn.ModuleList()
            self.coda_blocks = nn.ModuleList()
            self.loop_inj_proj = None
            self.loop_inj_norm = None

            self.final_mudd: MUDDConnection | None = (
                MUDDConnection(
                    config.d_model,
                    num_prev=2 * config.n_layers + 1,
                    num_ways=1,
                    constrain_residual=False,
                )
                if config.use_mudd
                else None
            )

        self.final_norm = RMSNorm(config.d_model)
        self.w_embed = nn.Embedding(config.vocab_size, config.d_model)

        std = 0.4 / (config.d_model**0.5)
        nn.init.normal_(self.w_embed.weight, mean=0.0, std=std)

    @property
    def is_looped(self) -> bool:
        """Return True iff this model uses a weight-shared recurrent core."""
        return self.config.n_core_layers > 0

    def effective_layers(self, num_loops: int | None = None) -> int:
        """Return effective forward depth (accounting for core loop count ``R``)."""
        if not self.is_looped:
            return len(self.transformer_blocks)
        r = self.config.num_loops if num_loops is None else int(num_loops)
        return self.config.n_prelude_layers + self.config.n_core_layers * r + self.config.n_coda_layers

    def set_gradient_checkpointing(self, enabled: bool = True) -> None:
        """Toggle per-loop activation checkpointing for recurrent-depth training."""
        self.gradient_checkpointing = bool(enabled)

    def count_parameters(self) -> int:
        """Return total number of unique parameters (tied embeddings counted once)."""
        return sum(p.numel() for p in self.parameters())

    def _run_core_iteration(
        self,
        H: torch.Tensor,
        x0: torch.Tensor,
        inject: bool,
        position_ids: torch.Tensor | None,
        attn_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        if inject:
            assert self.loop_inj_proj is not None and self.loop_inj_norm is not None
            H = self.loop_inj_norm(H + self.loop_inj_proj(x0))
        c_xs: list[torch.Tensor] = [H]
        for blk in self.core_blocks:
            c_xs = blk(
                c_xs,
                position_ids=position_ids,
                attn_mask=attn_mask,
                past_kv=None,
                use_cache=False,
            )  # type: ignore[assignment]
        return c_xs[-1]

    def _forward_hidden_looped(
        self,
        tokens: torch.Tensor,
        position_ids: torch.Tensor | None,
        attn_mask: torch.Tensor | None,
        kv_cache: KVCache | None,
        use_cache: bool,
        num_loops: int | None,
        kv_cache_mode: str | None,
    ) -> torch.Tensor | tuple[torch.Tensor, KVCache]:
        R = self.config.num_loops if num_loops is None else int(num_loops)
        if R < 1:
            raise ValueError(f"num_loops must be >= 1, got {R}")
        mode = self.config.kv_cache_mode if kv_cache_mode is None else kv_cache_mode
        if mode not in ("per_loop", "shared_last"):
            raise ValueError(f"Unsupported kv_cache_mode: {mode!r}")

        n_p = len(self.prelude_blocks)
        n_c = len(self.core_blocks)
        n_d = len(self.coda_blocks)
        expected_cache_len = n_p + (R * n_c if mode == "per_loop" else n_c) + n_d

        if kv_cache is not None:
            if len(kv_cache) != expected_cache_len:
                raise ValueError(
                    f"kv_cache length ({len(kv_cache)}) != expected ({expected_cache_len}) "
                    f"for mode={mode!r}, R={R}"
                )
            T_past = kv_cache[0][0].shape[2] if len(kv_cache) > 0 else 0
            T_new = tokens.shape[1]
            if position_ids is None:
                if T_past + T_new > self.rotary_emb.max_seq_len:
                    raise ValueError(
                        f"Total sequence length {T_past + T_new} exceeds "
                        f"max_seq_len {self.rotary_emb.max_seq_len}"
                    )
                position_ids = torch.arange(T_past, T_past + T_new, device=tokens.device)

        H = self.w_embed(tokens) * math.sqrt(self.d_model)
        new_cache: KVCache | None = [] if use_cache else None

        # 1. Prelude blocks
        p_xs: list[torch.Tensor] = [H]
        for i, blk in enumerate(self.prelude_blocks):
            past_kv = kv_cache[i] if kv_cache is not None else None
            if use_cache:
                p_xs, pkv = blk(
                    p_xs,
                    position_ids=position_ids,
                    attn_mask=attn_mask,
                    past_kv=past_kv,
                    use_cache=True,
                )  # type: ignore[misc]
                assert new_cache is not None
                new_cache.append(pkv)
            else:
                p_xs = blk(
                    p_xs,
                    position_ids=position_ids,
                    attn_mask=attn_mask,
                    past_kv=None,
                    use_cache=False,
                )  # type: ignore[assignment]
        x0 = p_xs[-1]
        H = x0

        # 2. Recurrent weight-shared core (R iterations with input injection on r >= 1)
        if not use_cache:
            use_ckpt = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
            for r in range(R):
                inject = r > 0
                if use_ckpt:
                    H = _grad_checkpoint(
                        self._run_core_iteration,
                        H,
                        x0,
                        inject,
                        position_ids,
                        attn_mask,
                        use_reentrant=False,
                    )
                else:
                    H = self._run_core_iteration(H, x0, inject, position_ids, attn_mask)
        else:
            assert new_cache is not None
            for r in range(R):
                if r > 0:
                    assert self.loop_inj_proj is not None and self.loop_inj_norm is not None
                    H = self.loop_inj_norm(H + self.loop_inj_proj(x0))
                c_xs: list[torch.Tensor] = [H]
                for j, blk in enumerate(self.core_blocks):
                    if mode == "per_loop":
                        past_kv = kv_cache[n_p + r * n_c + j] if kv_cache is not None else None
                        c_xs, pkv = blk(
                            c_xs,
                            position_ids=position_ids,
                            attn_mask=attn_mask,
                            past_kv=past_kv,
                            use_cache=True,
                        )  # type: ignore[misc]
                        new_cache.append(pkv)
                    else:  # shared_last
                        past_kv = kv_cache[n_p + j] if kv_cache is not None else None
                        c_xs, pkv = blk(
                            c_xs,
                            position_ids=position_ids,
                            attn_mask=attn_mask,
                            past_kv=past_kv,
                            use_cache=True,
                        )  # type: ignore[misc]
                        if r == R - 1:
                            new_cache.append(pkv)
                H = c_xs[-1]

        # 3. Coda blocks
        coda_offset = n_p + (R * n_c if mode == "per_loop" else n_c)
        d_xs: list[torch.Tensor] = [H]
        for j, blk in enumerate(self.coda_blocks):
            past_kv = kv_cache[coda_offset + j] if kv_cache is not None else None
            if use_cache:
                d_xs, pkv = blk(
                    d_xs,
                    position_ids=position_ids,
                    attn_mask=attn_mask,
                    past_kv=past_kv,
                    use_cache=True,
                )  # type: ignore[misc]
                assert new_cache is not None
                new_cache.append(pkv)
            else:
                d_xs = blk(
                    d_xs,
                    position_ids=position_ids,
                    attn_mask=attn_mask,
                    past_kv=None,
                    use_cache=False,
                )  # type: ignore[assignment]

        hidden = self.final_norm(d_xs[-1])
        if use_cache:
            assert new_cache is not None
            return hidden, new_cache
        return hidden

    def forward_hidden(
        self,
        tokens: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
        use_cache: bool = False,
        num_loops: int | None = None,
        kv_cache_mode: str | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, KVCache]:
        """Run the transformer backbone and return final normalized hidden states ``(B, T, d_model)``.

        Separating backbone hidden states from the tied ``lm_head`` projection allows
        auxiliary heads (e.g., Phase 7.2 Process Value Head ``V(snapshot)``) to share
        the exact same backbone representations without changing checkpoint weights.
        """
        if self.is_looped:
            return self._forward_hidden_looped(
                tokens,
                position_ids=position_ids,
                attn_mask=attn_mask,
                kv_cache=kv_cache,
                use_cache=use_cache,
                num_loops=num_loops,
                kv_cache_mode=kv_cache_mode,
            )

        if kv_cache is not None:
            if len(kv_cache) != len(self.transformer_blocks):
                raise ValueError(
                    f"kv_cache length ({len(kv_cache)}) != n_layers ({len(self.transformer_blocks)})"
                )
            T_past = kv_cache[0][0].shape[2] if len(kv_cache) > 0 else 0
            T_new = tokens.shape[1]
            if position_ids is None:
                if T_past + T_new > self.rotary_emb.max_seq_len:
                    raise ValueError(
                        f"Total sequence length {T_past + T_new} exceeds "
                        f"max_seq_len {self.rotary_emb.max_seq_len}"
                    )
                position_ids = torch.arange(
                    T_past, T_past + T_new, device=tokens.device
                )

        H = self.w_embed(tokens) * math.sqrt(self.d_model)
        xs: list[torch.Tensor] = [H]
        new_cache: KVCache | None = [] if use_cache else None

        for i, transformer_block in enumerate(self.transformer_blocks):
            past_kv = kv_cache[i] if kv_cache is not None else None
            if use_cache:
                xs, present_kv = transformer_block(
                    xs,
                    position_ids=position_ids,
                    attn_mask=attn_mask,
                    past_kv=past_kv,
                    use_cache=True,
                )
                assert new_cache is not None
                new_cache.append(present_kv)
            else:
                xs = transformer_block(
                    xs,
                    position_ids=position_ids,
                    attn_mask=attn_mask,
                    past_kv=past_kv,
                    use_cache=False,
                )

        if self.final_mudd is not None:
            (H,) = self.final_mudd(xs)
        else:
            H = xs[-1]

        hidden = self.final_norm(H)
        if use_cache:
            assert new_cache is not None
            return hidden, new_cache
        return hidden

    def forward(
        self,
        tokens: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
        use_cache: bool = False,
        return_hidden: bool = False,
        num_loops: int | None = None,
        kv_cache_mode: str | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """Run a forward pass over token IDs.

        Args:
            tokens: Integer token IDs of shape ``(B, T)`` in ``[0, vocab_size)``.
            position_ids: Optional RoPE position indices of shape ``(T,)`` or ``(B, T)``.
            attn_mask: Optional attention mask broadcastable to ``(B, 1, T, T_total)``.
            kv_cache: Optional per-layer list of ``(k, v)`` tensors from prior steps.
            use_cache: If ``True``, returns ``(logits, new_kv_cache)`` (or ``(logits, new_kv_cache, hidden)``
                when ``return_hidden=True``).
            return_hidden: If ``True``, also returns final normalized hidden states ``(B, T, d_model)``.
            num_loops: Optional runtime override for recurrent-depth loop count ``R`` (looped models only).
            kv_cache_mode: Optional runtime override ``"per_loop"`` or ``"shared_last"`` (looped models only).
        """
        if use_cache:
            hidden, new_cache = self.forward_hidden(
                tokens,
                position_ids=position_ids,
                attn_mask=attn_mask,
                kv_cache=kv_cache,
                use_cache=True,
                num_loops=num_loops,
                kv_cache_mode=kv_cache_mode,
            )  # type: ignore[misc]
            logits = F.linear(hidden, self.w_embed.weight)
            if return_hidden:
                return logits, new_cache, hidden
            return logits, new_cache

        hidden = self.forward_hidden(
            tokens,
            position_ids=position_ids,
            attn_mask=attn_mask,
            kv_cache=kv_cache,
            use_cache=False,
            num_loops=num_loops,
            kv_cache_mode=kv_cache_mode,
        )
        assert isinstance(hidden, torch.Tensor)
        logits = F.linear(hidden, self.w_embed.weight)
        if return_hidden:
            return logits, hidden
        return logits

    @torch.inference_mode()
    def forward_loop_trajectory(
        self,
        tokens: torch.Tensor,
        *,
        num_loops: int | None = None,
        position_ids: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> list[dict[str, Any]]:
        """Inference-only mechanistic probe returning per-loop post-core states & coda logits.

        Runs the exact same prelude, recurrent core (with input injection on `r >= 1`),
        coda, `final_norm`, and tied LM head as `forward(..., num_loops=R)` without mutating
        any training or KV-cached forward paths.

        Returns a list of `R` dicts for `r = 1..R`, each containing:
          - `"loop"`: 1-based iteration index (`1..R`)
          - `"hidden"`: post-core hidden state `H^(r)` of shape `(B, T, d_model)`
          - `"coda_hidden"`: post-coda normalized hidden state of shape `(B, T, d_model)`
          - `"logits"`: LM-head logits from applying coda + `final_norm` + `w_embed` to `H^(r)`,
            shape `(B, T, vocab_size)`
        """
        if not self.is_looped:
            raise ValueError("forward_loop_trajectory is only supported on looped TraceTTLM models.")
        R = self.config.num_loops if num_loops is None else int(num_loops)
        if R < 1:
            raise ValueError(f"num_loops must be >= 1, got {R}")

        H = self.w_embed(tokens) * math.sqrt(self.d_model)
        p_xs: list[torch.Tensor] = [H]
        for blk in self.prelude_blocks:
            p_xs = blk(
                p_xs,
                position_ids=position_ids,
                attn_mask=attn_mask,
                past_kv=None,
                use_cache=False,
            )  # type: ignore[assignment]
        x0 = p_xs[-1]
        H = x0

        trajectory: list[dict[str, Any]] = []
        for r in range(R):
            H = self._run_core_iteration(H, x0, r > 0, position_ids, attn_mask)
            d_xs: list[torch.Tensor] = [H]
            for blk in self.coda_blocks:
                d_xs = blk(
                    d_xs,
                    position_ids=position_ids,
                    attn_mask=attn_mask,
                    past_kv=None,
                    use_cache=False,
                )  # type: ignore[assignment]
            coda_hidden = self.final_norm(d_xs[-1])
            logits = F.linear(coda_hidden, self.w_embed.weight)
            trajectory.append(
                {
                    "loop": r + 1,
                    "hidden": H.clone(),
                    "coda_hidden": coda_hidden,
                    "logits": logits,
                }
            )
        return trajectory
