"""Stage-1 Supervised Fine-Tuning (SFT) for TraceTT-LM.

Implements:
- ``PackedSegmentDataset``: greedy bin-packing of ``<BOS>``-prefixed mutation-boundary
  segments into fixed-length ``block_size + 1`` sequences with ``<PAD>=0`` padding
  and ``0.0`` loss weight on pad tokens.
- ``masked_cross_entropy``: token-weighted cross-entropy with exact zero gradients
  where ``weights == 0.0``.
- ``evaluate_sft``: validation loop returning ``val_loss``, ``val_ppl``, and
  ``masked_tokens``.
- ``train_sft``: FastMuon + AdamW training loop with WSD LR schedule, Muon momentum
  warmup (0.85 -> 0.95), optional CUDA fp16 GradScaler and ``torch.compile``, and
  best-checkpoint saving.
- ``load_checkpoint``: helper to reconstruct ``TraceTTLM`` from a saved checkpoint.
- CLI entrypoint: ``python -m tracett_lm.sft ...``.
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import dataclasses
import heapq
import math
from pathlib import Path
import random
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from tracett_lm.model import ModelConfig, TraceTTLM, build_doc_positions_and_mask
from tracett_lm.model.checkpoint import load_checkpoint, save_checkpoint
from tracett_lm.model.optim import FastMuon, split_muon_and_adamw_params, wsd_lr_scale
from tracett_lm.tokens import BOS_ID, EOS_ID, PAD_ID


class PackedSegmentDataset(Dataset):
    """Packs variable-length ``<BOS>``-prefixed segments into ``block_size + 1`` blocks.

    Each shard ``.pt`` has the format::

        {
            "tokens": uint8_1d,
            "weights": float32_1d,
            "segment_offsets": int64_1d,  # length num_segments + 1
            "meta": dict,
        }

    Segments are packed intact (preserving their leading ``<BOS>=1`` token so
    ``build_doc_positions_and_mask`` isolates each document's attention and resets
    RoPE positions to 0) using Worst-Fit Decreasing bin-packing in ``O(N log N)``.
    Any rare segment longer than ``block_size + 1`` is cleanly truncated to
    ``block_size + 1``. Unused tail slots are padded with ``<PAD>=0`` and
    ``weight=0.0``.
    """

    def __init__(
        self,
        shard: str | Path | dict[str, Any],
        block_size: int = 1024,
        *,
        pad_id: int = PAD_ID,
        bos_id: int = BOS_ID,
    ) -> None:
        if block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {block_size}")
        self.block_size = int(block_size)
        self.seq_len = self.block_size + 1
        self.pad_id = int(pad_id)
        self.bos_id = int(bos_id)

        if isinstance(shard, dict):
            data = shard
        else:
            data = torch.load(Path(shard), map_location="cpu", weights_only=False)

        raw_tokens: torch.Tensor = data["tokens"].to(dtype=torch.uint8).contiguous()
        raw_weights: torch.Tensor = data["weights"].to(dtype=torch.float32).contiguous()
        offsets: torch.Tensor = data["segment_offsets"].to(dtype=torch.int64).contiguous()
        self.meta: dict[str, Any] = dict(data.get("meta", {}))

        if raw_tokens.ndim != 1 or raw_weights.ndim != 1:
            raise ValueError("Shard 'tokens' and 'weights' must be 1D tensors")
        if raw_tokens.numel() != raw_weights.numel():
            raise ValueError(
                f"Mismatched shard lengths: tokens={raw_tokens.numel()} vs weights={raw_weights.numel()}"
            )
        if offsets.ndim != 1 or offsets.numel() < 1:
            raise ValueError("Shard 'segment_offsets' must be a non-empty 1D tensor")

        # Extract (start, eff_len) for every non-empty segment (truncating > seq_len)
        segments: list[tuple[int, int]] = []
        n_segs = offsets.numel() - 1
        for i in range(n_segs):
            start = int(offsets[i].item())
            end = int(offsets[i + 1].item())
            length = end - start
            if length <= 0:
                continue
            eff_len = min(length, self.seq_len)
            segments.append((start, eff_len))

        self.num_segments = len(segments)
        if not segments:
            self.packed_tokens = torch.empty((0, self.seq_len), dtype=torch.uint8)
            self.packed_weights = torch.empty((0, self.seq_len), dtype=torch.float32)
            self.packing_efficiency = 0.0
            self.supervised_tokens = 0.0
            return

        # Worst-Fit Decreasing (WFD) greedy bin-packing in O(N log N)
        order = sorted(range(len(segments)), key=lambda idx: (-segments[idx][1], idx))
        bins: list[list[tuple[int, int]]] = []
        # Max-heap of (-remaining_capacity, bin_idx)
        heap: list[tuple[int, int]] = []

        for seg_idx in order:
            start, eff_len = segments[seg_idx]
            if heap and -heap[0][0] >= eff_len:
                neg_rem, bin_idx = heapq.heappop(heap)
                bins[bin_idx].append((start, eff_len))
                new_rem = (-neg_rem) - eff_len
                heapq.heappush(heap, (-new_rem, bin_idx))
            else:
                bin_idx = len(bins)
                bins.append([(start, eff_len)])
                heapq.heappush(heap, (-(self.seq_len - eff_len), bin_idx))

        num_bins = len(bins)
        packed_tokens = torch.full((num_bins, self.seq_len), self.pad_id, dtype=torch.uint8)
        packed_weights = torch.zeros((num_bins, self.seq_len), dtype=torch.float32)

        total_real_tokens = 0
        for b, seg_list in enumerate(bins):
            cursor = 0
            for start, eff_len in seg_list:
                tok_slice = raw_tokens[start : start + eff_len]
                wt_slice = raw_weights[start : start + eff_len]
                packed_tokens[b, cursor : cursor + eff_len] = tok_slice
                packed_weights[b, cursor : cursor + eff_len] = wt_slice
                # Never supervise predicting a segment's leading <BOS> from the previous segment
                if int(tok_slice[0].item()) == self.bos_id:
                    packed_weights[b, cursor] = 0.0
                cursor += eff_len
                total_real_tokens += eff_len

        self.packed_tokens = packed_tokens
        self.packed_weights = packed_weights
        self.packing_efficiency = total_real_tokens / float(num_bins * self.seq_len)
        self.supervised_tokens = float(packed_weights[:, 1:].sum().item())

    def __len__(self) -> int:
        return int(self.packed_tokens.size(0))

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.packed_tokens[idx].to(dtype=torch.long), self.packed_weights[idx]


def masked_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute token-weighted cross-entropy loss with exact zero grad where ``weights == 0``.

    Args:
        logits: Tensor of shape ``(..., V)``.
        targets: Integer target token IDs of shape ``(...)``.
        weights: Non-negative float weights of shape ``(...)``.

    Returns:
        ``(loss, weighted_sum, weight_total)`` where
        ``loss = weighted_sum / weight_total.clamp(min=1e-8)``.
    """
    vocab_size = logits.size(-1)
    per_tok = F.cross_entropy(
        logits.float().reshape(-1, vocab_size),
        targets.reshape(-1).long(),
        reduction="none",
    )
    w = weights.reshape(-1).float()
    weighted_sum = (per_tok * w).sum()
    weight_total = w.sum()
    loss = weighted_sum / weight_total.clamp(min=1e-8)
    return loss, weighted_sum, weight_total


@torch.inference_mode()
def evaluate_sft(
    model: TraceTTLM,
    val_loader: DataLoader,
    device: str | torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
    *,
    bos_id: int = BOS_ID,
) -> dict[str, float]:
    """Evaluate masked cross-entropy loss and perplexity over ``val_loader``."""
    device_str = str(device)
    device_type = "cuda" if device_str.startswith("cuda") else "cpu"
    if device_type == "cuda":
        torch.cuda.empty_cache()

    raw_model = getattr(model, "_orig_mod", model)
    was_training = raw_model.training
    raw_model.eval()

    total_weighted_loss = 0.0
    total_weight = 0.0

    try:
        for tokens, weights in val_loader:
            tokens = tokens.to(device, non_blocking=(device_type == "cuda"))
            weights = weights.to(device, non_blocking=(device_type == "cuda"))
            inputs = tokens[:, :-1]
            targets = tokens[:, 1:]
            target_weights = weights[:, 1:]

            with torch.amp.autocast(device_type=device_type, dtype=amp_dtype, enabled=use_amp):
                position_ids, attn_mask = build_doc_positions_and_mask(inputs, bos_id=bos_id)
                logits = raw_model(inputs, position_ids=position_ids, attn_mask=attn_mask)
                _, weighted_sum, weight_total = masked_cross_entropy(
                    logits, targets, target_weights
                )

            total_weighted_loss += float(weighted_sum.item())
            total_weight += float(weight_total.item())
    finally:
        raw_model.train(was_training)
        if device_type == "cuda":
            torch.cuda.empty_cache()

    val_loss = total_weighted_loss / max(total_weight, 1e-8)
    val_ppl = math.exp(min(val_loss, 100.0))
    return {
        "val_loss": val_loss,
        "val_ppl": val_ppl,
        "masked_tokens": total_weight,
    }


def train_sft(
    model: TraceTTLM,
    train_loader: DataLoader,
    val_loader: DataLoader | None = None,
    *,
    epochs: int = 3,
    grad_accum_steps: int = 4,
    max_lr: float = 1.5e-3,
    muon_lr: float = 1.5e-3,
    muon_weight_decay: float = 0.06,
    weight_decay: float = 0.02,
    warmup_steps: int = 300,
    decay_start_frac: float = 0.75,
    grad_clip: float = 1.0,
    eval_interval: int = 500,
    log_interval: int = 100,
    max_steps: int | None = None,
    checkpoint_path: str | Path = "models/best_sft.pt",
    device: str | torch.device = "cuda",
    use_compile: bool = False,
    amp_dtype: torch.dtype | None = None,
    bos_id: int = BOS_ID,
    loop_choices: tuple[int, ...] | None = None,
    loop_probs: tuple[float, ...] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Train ``TraceTTLM`` with Stage-1 masked SFT using FastMuon + AdamW + WSD schedule."""
    if len(train_loader) == 0:
        raise ValueError("train_loader is empty")
    if grad_accum_steps < 1:
        raise ValueError(f"grad_accum_steps must be >= 1, got {grad_accum_steps}")

    device_str = str(device)
    device_type = "cuda" if device_str.startswith("cuda") else "cpu"

    model.to(device)
    raw_model: TraceTTLM = getattr(model, "_orig_mod", model)

    if amp_dtype is None:
        amp_dtype = torch.float16 if device_type == "cuda" else torch.float32
    use_amp = (device_type == "cuda") and (amp_dtype in (torch.float16, torch.bfloat16))
    use_scaler = (device_type == "cuda") and (amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler(device_type, enabled=use_scaler)

    # Split parameters on raw_model BEFORE optional torch.compile
    muon_params, adamw_decay_params, adamw_nodecay_params = split_muon_and_adamw_params(raw_model)

    optimizer_muon: FastMuon | None = None
    if muon_params:
        optimizer_muon = FastMuon(
            muon_params,
            lr=muon_lr,
            weight_decay=muon_weight_decay,
            momentum=0.85,
            nesterov=True,
            adjust_lr_fn="match_rms_adamw",
        )

    adamw_groups = [
        g
        for g in [
            {"params": adamw_decay_params, "weight_decay": weight_decay},
            {"params": adamw_nodecay_params, "weight_decay": 0.0},
        ]
        if g["params"]
    ]
    optimizer_adamw: torch.optim.AdamW | None = None
    if adamw_groups:
        optimizer_adamw = torch.optim.AdamW(
            adamw_groups,
            lr=max_lr,
            betas=(0.9, 0.95),
            eps=1e-8,
            fused=(device_type == "cuda"),
        )

    optimizers = tuple(opt for opt in (optimizer_muon, optimizer_adamw) if opt is not None)

    train_model: torch.nn.Module = torch.compile(raw_model) if use_compile else raw_model

    batches_per_epoch = len(train_loader)
    steps_per_epoch = math.ceil(batches_per_epoch / grad_accum_steps)
    total_steps = steps_per_epoch * epochs
    if max_steps is not None:
        total_steps = min(total_steps, int(max_steps))

    ckpt_path = Path(checkpoint_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    best_val_ppl = float("inf")
    saved_any_checkpoint = False
    eval_history: list[dict[str, float | int]] = []
    global_step = 0
    last_train_loss = float("nan")

    def _save_ckpt(epoch: int, step: int, val_loss: float, val_ppl: float) -> None:
        nonlocal saved_any_checkpoint
        torch.save(
            {
                "model_config": dataclasses.asdict(raw_model.config),
                "model_state_dict": raw_model.state_dict(),
                "muon_optimizer_state_dict": (
                    optimizer_muon.state_dict() if optimizer_muon is not None else None
                ),
                "adamw_optimizer_state_dict": (
                    optimizer_adamw.state_dict() if optimizer_adamw is not None else None
                ),
                "epoch": epoch,
                "step": step,
                "val_loss": val_loss,
                "val_ppl": val_ppl,
            },
            ckpt_path,
        )
        saved_any_checkpoint = True

    def _run_eval_and_save(epoch: int, step: int) -> float:
        nonlocal best_val_loss, best_val_ppl
        if val_loader is None:
            val_loss = last_train_loss if math.isfinite(last_train_loss) else 0.0
            val_ppl = math.exp(min(val_loss, 100.0))
            if val_ppl < best_val_ppl or not saved_any_checkpoint:
                best_val_loss = val_loss
                best_val_ppl = val_ppl
                _save_ckpt(epoch, step, val_loss, val_ppl)
            return val_loss

        metrics = evaluate_sft(
            train_model, val_loader, device, amp_dtype, use_amp, bos_id=bos_id
        )
        val_loss = metrics["val_loss"]
        val_ppl = metrics["val_ppl"]
        eval_history.append(
            {
                "epoch": epoch,
                "step": step,
                "val_loss": val_loss,
                "val_ppl": val_ppl,
                "masked_tokens": metrics["masked_tokens"],
            }
        )

        improved = val_ppl < best_val_ppl
        if improved or not saved_any_checkpoint:
            if improved:
                best_val_loss = val_loss
                best_val_ppl = val_ppl
            _save_ckpt(epoch, step, val_loss, val_ppl)

        tag = " [saved best]" if improved else ""
        print(
            f"step {step:>6}/{total_steps} | val_loss {val_loss:.4f} "
            f"| val_ppl {val_ppl:.2f} | masked_toks {int(metrics['masked_tokens'])}{tag}",
            flush=True,
        )
        train_model.train()
        return val_loss

    train_model.train()
    stop_early = False
    loop_rng = random.Random(seed + 1337)
    cur_step_loops: int | None = None

    for epoch in range(1, epochs + 1):
        if stop_early or global_step >= total_steps:
            break

        for opt in optimizers:
            opt.zero_grad(set_to_none=True)

        micro_in_window = 0
        accum_loss = 0.0

        for batch_idx, (tokens, weights) in enumerate(train_loader):
            if global_step >= total_steps:
                break

            if micro_in_window == 0:
                remaining_batches = batches_per_epoch - batch_idx
                window_size = min(grad_accum_steps, remaining_batches)
                if loop_choices and raw_model.is_looped:
                    cur_step_loops = int(
                        loop_rng.choices(loop_choices, weights=loop_probs, k=1)[0]
                    )
                else:
                    cur_step_loops = None

            tokens = tokens.to(device, non_blocking=(device_type == "cuda"))
            weights = weights.to(device, non_blocking=(device_type == "cuda"))
            inputs = tokens[:, :-1]
            targets = tokens[:, 1:]
            target_weights = weights[:, 1:]

            with torch.amp.autocast(device_type=device_type, dtype=amp_dtype, enabled=use_amp):
                position_ids, attn_mask = build_doc_positions_and_mask(inputs, bos_id=bos_id)
                if cur_step_loops is not None:
                    logits = train_model(
                        inputs,
                        position_ids=position_ids,
                        attn_mask=attn_mask,
                        num_loops=cur_step_loops,
                    )
                else:
                    logits = train_model(inputs, position_ids=position_ids, attn_mask=attn_mask)
                loss, _, _ = masked_cross_entropy(logits, targets, target_weights)
                scaled_loss = loss / window_size

            if use_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            accum_loss += float(loss.item()) / window_size
            micro_in_window += 1

            if micro_in_window == window_size:
                scale = wsd_lr_scale(
                    global_step,
                    total_steps,
                    warmup_steps,
                    decay_start_frac=decay_start_frac,
                )
                cur_muon_lr = muon_lr * scale
                cur_adamw_lr = max_lr * scale

                # Linearly ramp Muon momentum from 0.85 -> 0.95 over warmup_steps
                mom_frac = min(global_step / max(1, warmup_steps), 1.0)
                cur_momentum = 0.85 + (0.95 - 0.85) * mom_frac

                if optimizer_muon is not None:
                    for group in optimizer_muon.param_groups:
                        group["lr"] = cur_muon_lr
                        group["momentum"] = cur_momentum
                if optimizer_adamw is not None:
                    for group in optimizer_adamw.param_groups:
                        group["lr"] = cur_adamw_lr

                if use_scaler:
                    for opt in optimizers:
                        scaler.unscale_(opt)
                total_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), grad_clip)
                stepped = bool(torch.isfinite(total_norm).item())

                if stepped:
                    if use_scaler:
                        for opt in optimizers:
                            scaler.step(opt)
                    else:
                        for opt in optimizers:
                            opt.step()
                    global_step += 1
                    last_train_loss = accum_loss

                if use_scaler:
                    scaler.update()

                for opt in optimizers:
                    opt.zero_grad(set_to_none=True)

                if stepped:
                    if (
                        log_interval > 0
                        and (
                            global_step == 1
                            or global_step % log_interval == 0
                            or global_step == total_steps
                        )
                    ):
                        vram_str = ""
                        if device_type == "cuda":
                            vram_gb = torch.cuda.max_memory_allocated() / 1e9
                            vram_str = f" | vram {vram_gb:.2f}GB"
                        print(
                            f"epoch {epoch} | step {global_step:>6}/{total_steps} "
                            f"| train_loss {accum_loss:.4f} | muon_lr {cur_muon_lr:.2e} "
                            f"| adamw_lr {cur_adamw_lr:.2e} | grad_norm {float(total_norm):.2f}"
                            f"{vram_str}",
                            flush=True,
                        )

                    if eval_interval > 0 and global_step % eval_interval == 0:
                        val_loss = _run_eval_and_save(epoch, global_step)
                        if not math.isfinite(val_loss):
                            print("Stopping early due to non-finite val_loss.", flush=True)
                            stop_early = True
                            break

                micro_in_window = 0
                accum_loss = 0.0

    if not stop_early and (eval_interval <= 0 or global_step % eval_interval != 0 or not saved_any_checkpoint):
        _run_eval_and_save(epochs, global_step)

    return {
        "best_val_loss": best_val_loss,
        "best_val_ppl": best_val_ppl,
        "final_step": global_step,
        "last_train_loss": last_train_loss,
        "checkpoint_path": str(ckpt_path),
        "history": eval_history,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage-1 SFT training for TraceTT-LM")
    parser.add_argument("--data-dir", type=Path, default=None, help="Directory with train.pt and val.pt")
    parser.add_argument("--train-shard", type=Path, default=None, help="Override path to train.pt")
    parser.add_argument("--val-shard", type=Path, default=None, help="Override path to val.pt")
    parser.add_argument("--out", type=Path, required=True, help="Output checkpoint path (.pt)")
    parser.add_argument(
        "--arch",
        type=str,
        default="12l_256d",
        choices=(
            "8l_160d",
            "12l_256d",
            "16l_384d",
            "looped_1p_4r_1c_384d",
            "looped_tiny_test",
            "8l_320d",
            "tiny_test",
        ),
        help="ModelConfig preset name",
    )
    parser.add_argument("--grad-checkpoint", action="store_true", help="Enable per-loop activation checkpointing")
    parser.add_argument("--num-loops", type=int, default=None, help="Override default num_loops for looped presets")
    parser.add_argument(
        "--loop-choices",
        type=str,
        default=None,
        help="Comma-separated training loop counts for randomized recurrent depth (e.g. '2,3,4')",
    )
    parser.add_argument(
        "--loop-probs",
        type=str,
        default=None,
        help="Comma-separated sampling weights for --loop-choices (e.g. '0.2,0.2,0.6')",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--block-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1.5e-3, help="AdamW peak LR")
    parser.add_argument("--muon-lr", type=float, default=1.5e-3, help="FastMuon peak LR")
    parser.add_argument("--weight-decay", type=float, default=0.02)
    parser.add_argument("--muon-weight-decay", type=float, default=0.06)
    parser.add_argument("--warmup-steps", type=int, default=300)
    parser.add_argument("--decay-start-frac", type=float, default=0.75)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-interval", type=int, default=500)
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile")
    parser.add_argument("--no-mudd", action="store_true", help="Disable MUDD connections")
    parser.add_argument("--no-xsa", action="store_true", help="Disable XSA")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    torch.manual_seed(args.seed)

    train_shard = args.train_shard or (args.data_dir / "train.pt" if args.data_dir else None)
    val_shard = args.val_shard or (args.data_dir / "val.pt" if args.data_dir else None)
    if train_shard is None:
        raise ValueError("Provide --data-dir or --train-shard")

    train_ds = PackedSegmentDataset(train_shard, block_size=args.block_size)
    val_ds = (
        PackedSegmentDataset(val_shard, block_size=args.block_size)
        if val_shard is not None and val_shard.exists()
        else None
    )

    pin_mem = str(args.device).startswith("cuda")
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_mem,
    )
    val_loader = (
        DataLoader(
            val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=pin_mem,
        )
        if val_ds is not None and len(val_ds) > 0
        else None
    )

    cfg = ModelConfig.preset(args.arch)
    if args.no_mudd:
        cfg.use_mudd = False
    if args.no_xsa:
        cfg.use_xsa = False
    if args.num_loops is not None:
        cfg.num_loops = int(args.num_loops)
    if cfg.max_seq_len < args.block_size:
        cfg.max_seq_len = args.block_size

    model = TraceTTLM(cfg)
    if args.grad_checkpoint:
        model.set_gradient_checkpointing(True)
    loop_choices = (
        tuple(int(x.strip()) for x in args.loop_choices.split(",") if x.strip())
        if args.loop_choices
        else None
    )
    loop_probs = (
        tuple(float(x.strip()) for x in args.loop_probs.split(",") if x.strip())
        if args.loop_probs
        else None
    )
    print(
        f"Model {args.arch}: {model.count_parameters():,} params "
        f"(eff_layers={model.effective_layers()}, grad_ckpt={model.gradient_checkpointing}, "
        f"loop_choices={loop_choices}) | "
        f"train blocks={len(train_ds)} (eff={train_ds.packing_efficiency:.1%}) | "
        f"val blocks={len(val_ds) if val_ds is not None else 0}",
        flush=True,
    )

    summary = train_sft(
        model,
        train_loader,
        val_loader,
        epochs=args.epochs,
        grad_accum_steps=args.grad_accum,
        max_lr=args.lr,
        muon_lr=args.muon_lr,
        muon_weight_decay=args.muon_weight_decay,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        decay_start_frac=args.decay_start_frac,
        grad_clip=args.grad_clip,
        eval_interval=args.eval_interval,
        log_interval=args.log_interval,
        max_steps=args.max_steps,
        checkpoint_path=args.out,
        device=args.device,
        use_compile=args.compile,
        loop_choices=loop_choices,
        loop_probs=loop_probs,
        seed=args.seed,
    )
    print(
        f"Training complete: step={summary['final_step']} "
        f"best_val_loss={summary['best_val_loss']:.4f} "
        f"best_val_ppl={summary['best_val_ppl']:.2f} "
        f"ckpt={summary['checkpoint_path']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
