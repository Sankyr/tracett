"""Shared KV-cached masked decoding, AMP context, and CUDA timing/VRAM helpers.

Lives inside `tracett_lm.model` (importing only `torch`, `tracett_lm.tokens`, and
`tracett_lm.model.transformer`) so `train/`, `search/`, `eval/`, and `workbench/`
share a single verified decoding and measurement implementation without violating the DAG.
"""

from __future__ import annotations

from contextlib import contextmanager
import time
from typing import Any, Iterator, Sequence

import torch
import torch.nn.functional as F

from tracett_lm.model.transformer import TraceTTLM
from tracett_lm.tokens import (
    BACK_ID,
    BOS_ID,
    FOCUS_ID,
    NEWLINE_ID,
    PAD_ID,
    Z3_ID,
)


def default_kv_cache_mode(backend: str, *, is_looped: bool = True) -> str | None:
    """Return the Experiment-21c default KV-cache mode for `(backend, is_looped)`.

    - Non-looped (`Plain`) models: `None`
    - Looped models on `"lean"`: `"shared_last"` (exact tie with `per_loop`, 1.4x faster & lower VRAM)
    - Looped models on `"track_a"` (or any other non-Lean backend): `"per_loop"` (preserves deep BV synthesis)
    """
    if not is_looped:
        return None
    return "shared_last" if backend == "lean" else "per_loop"


def amp_context(device: str | torch.device) -> torch.amp.autocast:
    """Return the canonical fp16 CUDA / disabled CPU autocast context for `device`."""
    dev = torch.device(device)
    use_amp = dev.type == "cuda"
    return torch.amp.autocast(
        device_type="cuda" if use_amp else "cpu",
        dtype=torch.float16 if use_amp else torch.float32,
        enabled=use_amp,
    )


@contextmanager
def measure_cuda_run(
    device: str | torch.device,
    *,
    sync: bool = False,
) -> Iterator[dict[str, float]]:
    """Measure wall-clock `elapsed_s` and `peak_vram_gb` across a block on `device`."""
    dev = torch.device(device)
    stats: dict[str, float] = {"elapsed_s": 0.0, "peak_vram_gb": 0.0}
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
        if sync:
            torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    try:
        yield stats
    finally:
        if dev.type == "cuda":
            if sync:
                torch.cuda.synchronize(dev)
            stats["peak_vram_gb"] = torch.cuda.max_memory_allocated(dev) / 1e9
        stats["elapsed_s"] = time.perf_counter() - t0


def pack_bool_mask(mask: Sequence[bool]) -> bytes:
    """Pack a 256-entry boolean logit mask into 32 compact bytes."""
    buf = bytearray(32)
    for idx, allowed in enumerate(mask):
        if allowed:
            buf[idx >> 3] |= 1 << (idx & 7)
    return bytes(buf)


def apply_turn0_mask_guards(
    session: Any,
    mask: list[bool],
    *,
    zone3_empty: bool,
    disable_back: bool = False,
) -> list[bool]:
    """Apply canonical turn-0 dead-end guards to a mutable 256-entry logit mask.

    - Blocks `FOCUS` when no untouched sibling hole exists (`logit_mask([FOCUS])` all False).
    - Blocks `BACK` when Zone 3 is empty or explicitly disabled (`disable_back=True`).
    """
    if mask[FOCUS_ID] and not any(session.logit_mask([FOCUS_ID])):
        mask[FOCUS_ID] = False
    if mask[BACK_ID] and (zone3_empty or disable_back):
        mask[BACK_ID] = False
    return mask


def sample_masked_token(
    logits_1d: torch.Tensor,
    *,
    mask: Sequence[bool] | None,
    temperature: float,
    top_p: float,
    generator: torch.Generator,
) -> tuple[int, float]:
    """Sample one token from masked logits and return `(token_id, exact_masked_logprob)`.

    For `temperature > 0` with `0 < top_p < 1`, samples from the nucleus-filtered distribution
    while returning the un-truncated temperature-scaled masked log-prob so on-policy GRPO
    importance ratios match strictly (`|new_lp - old_lp| < 1e-4`).
    """
    work = logits_1d.float().clone()
    if mask is not None:
        mask_t = torch.tensor(mask, dtype=torch.bool, device=work.device)
        work = work.masked_fill(~mask_t, float("-inf"))

    if temperature <= 0.0:
        log_probs = F.log_softmax(work, dim=-1)
        tok = int(torch.argmax(work).item())
        return tok, float(log_probs[tok].item())

    scaled = work / float(temperature)
    log_probs = F.log_softmax(scaled, dim=-1)
    probs = log_probs.exp()

    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cum = torch.cumsum(sorted_probs, dim=-1)
        keep = (cum - sorted_probs) < top_p
        keep[0] = True
        filtered = sorted_probs.masked_fill(~keep, 0.0)
        denom = float(filtered.sum().item())
        if denom > 0.0:
            filtered = filtered / denom
        pos = int(torch.multinomial(filtered, num_samples=1, generator=generator).item())
        tok = int(sorted_idx[pos].item())
        return tok, float(log_probs[tok].item())

    tok = int(torch.multinomial(probs, num_samples=1, generator=generator).item())
    return tok, float(log_probs[tok].item())


@torch.inference_mode()
def batched_decode_one_turn(
    model: TraceTTLM,
    sessions: Sequence[Any],
    prompts: Sequence[Sequence[int]],
    temps: Sequence[float],
    *,
    top_p: float,
    max_cmd_tokens: int,
    device_obj: torch.device | str,
    cpu_gen: torch.Generator,
    use_mask: bool = True,
    disable_back: bool = False,
    disable_back_per_item: Sequence[bool] | None = None,
    zone3_empties: Sequence[bool] | None = None,
    already_trimmed: bool = False,
    return_packed_masks: bool = False,
    num_loops: int | None = None,
    kv_cache_mode: str | None = None,
) -> (
    tuple[list[list[int]], list[list[float]], list[bool]]
    | tuple[list[list[int]], list[list[float]], list[bool], list[list[bytes | None]]]
):
    """Decode one command per active `(session, prompt)` in a single left-padded KV-cached pass.

    Returns `(cmd_prefixes, cmd_logprobs, emitted_nl)` by default, or
    `(cmd_prefixes, cmd_logprobs, emitted_nl, cmd_masks)` when `return_packed_masks=True`.
    """
    dev = torch.device(device_obj)
    raw_model: TraceTTLM = getattr(model, "_orig_mod", model)
    max_seq_len = int(raw_model.config.max_seq_len)

    B = len(prompts)
    max_prompt_cap = max(1, max_seq_len - min(max_cmd_tokens, max_seq_len - 1) - 1)

    trimmed: list[list[int]] = []
    if zone3_empties is not None:
        z3_empties = list(zone3_empties)
    else:
        z3_empties = []
        for sess in sessions:
            raw_snap = sess.snapshot_tokens()
            z3_empties.append(bool(raw_snap and raw_snap[-1] == Z3_ID))

    for p_toks in prompts:
        p_list = list(p_toks)
        if not already_trimmed and len(p_list) > max_prompt_cap:
            p_list = [BOS_ID] + p_list[-(max_prompt_cap - 1) :]
        trimmed.append(p_list)

    lens = [len(p) for p in trimmed]
    max_len = max(lens)
    pad_lens = [max_len - l for l in lens]
    step_budget = min(max_cmd_tokens, max_seq_len - max_len - 1)

    input_ids = torch.full((B, max_len), PAD_ID, dtype=torch.long, device=dev)
    pos_ids = torch.zeros((B, max_len), dtype=torch.long, device=dev)
    prefill_mask = torch.zeros((B, 1, max_len, max_len), dtype=torch.bool, device=dev)
    causal = torch.tril(torch.ones((max_len, max_len), dtype=torch.bool, device=dev))

    for bi, p_toks in enumerate(trimmed):
        pl = pad_lens[bi]
        l = lens[bi]
        input_ids[bi, pl:] = torch.tensor(p_toks, dtype=torch.long, device=dev)
        pos_ids[bi, pl:] = torch.arange(l, dtype=torch.long, device=dev)
        valid_k = torch.arange(max_len, device=dev) >= pl
        row_mask = causal & valid_k.unsqueeze(0)
        if pl > 0:
            eye_idx = torch.arange(pl, device=dev)
            row_mask[eye_idx, eye_idx] = True
        prefill_mask[bi, 0] = row_mask

    with amp_context(dev):
        logits, kv_cache = raw_model(
            input_ids,
            position_ids=pos_ids,
            attn_mask=prefill_mask,
            use_cache=True,
            num_loops=num_loops,
            kv_cache_mode=kv_cache_mode,
        )
    next_logits_cpu = logits[:, -1, :].float().cpu()

    cmd_prefixes: list[list[int]] = [[] for _ in range(B)]
    cmd_logprobs: list[list[float]] = [[] for _ in range(B)]
    cmd_masks: list[list[bytes | None]] = [[] for _ in range(B)]
    finished = [False] * B
    emitted_nl = [False] * B

    for step_idx in range(step_budget):
        next_toks_batch = [PAD_ID] * B
        any_open = False
        for bi in range(B):
            if finished[bi]:
                continue
            t_eff = temps[bi]
            mask: list[bool] | None = None
            if use_mask:
                mask = list(sessions[bi].logit_mask(cmd_prefixes[bi]))
                if step_idx == 0:
                    item_disable_back = (
                        bool(disable_back_per_item[bi])
                        if disable_back_per_item is not None
                        else disable_back
                    )
                    apply_turn0_mask_guards(
                        sessions[bi],
                        mask,
                        zone3_empty=z3_empties[bi],
                        disable_back=item_disable_back,
                    )
                if not any(mask):
                    finished[bi] = True
                    continue
                if step_idx == step_budget - 1 and mask[NEWLINE_ID]:
                    nl_logits = next_logits_cpu[bi].masked_fill(
                        ~torch.tensor(mask, dtype=torch.bool), float("-inf")
                    )
                    if t_eff > 0.0:
                        nl_logits = nl_logits / float(t_eff)
                    nl_lp = float(F.log_softmax(nl_logits, dim=-1)[NEWLINE_ID].item())
                    cmd_logprobs[bi].append(nl_lp)
                    if return_packed_masks:
                        cmd_masks[bi].append(pack_bool_mask(mask))
                    finished[bi] = True
                    emitted_nl[bi] = True
                    continue

            tok, lp = sample_masked_token(
                next_logits_cpu[bi],
                mask=mask,
                temperature=t_eff,
                top_p=top_p,
                generator=cpu_gen,
            )
            cmd_logprobs[bi].append(lp)
            if return_packed_masks:
                cmd_masks[bi].append(pack_bool_mask(mask) if mask is not None else None)
            if tok == NEWLINE_ID:
                finished[bi] = True
                emitted_nl[bi] = True
            else:
                cmd_prefixes[bi].append(tok)
                next_toks_batch[bi] = tok
                any_open = True

        if not any_open or step_idx + 1 >= step_budget:
            break

        tok_t = torch.tensor(next_toks_batch, dtype=torch.long, device=dev).unsqueeze(1)
        cur_pos = torch.tensor(
            [lens[bi] + step_idx for bi in range(B)], dtype=torch.long, device=dev
        ).unsqueeze(1)
        total_k = max_len + step_idx + 1
        k_arange = torch.arange(total_k, device=dev).unsqueeze(0)
        pad_t = torch.tensor(pad_lens, dtype=torch.long, device=dev).unsqueeze(1)
        step_mask = (k_arange >= pad_t).unsqueeze(1).unsqueeze(2)
        with amp_context(dev):
            step_logits, kv_cache = raw_model(
                tok_t,
                position_ids=cur_pos,
                attn_mask=step_mask,
                kv_cache=kv_cache,
                use_cache=True,
                num_loops=num_loops,
                kv_cache_mode=kv_cache_mode,
            )
        next_logits_cpu = step_logits[:, -1, :].float().cpu()

    if return_packed_masks:
        return cmd_prefixes, cmd_logprobs, emitted_nl, cmd_masks
    return cmd_prefixes, cmd_logprobs, emitted_nl
