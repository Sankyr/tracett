"""Shared batched logit-masked single-turn decoder and session helpers for search arms."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
import tracett_core

from tracett_lm.eval.benchmarks.lean_transfer import PURE_LEAN_TRANSFER_FAMILIES
from tracett_lm.model import TraceTTLM
from tracett_lm.tokens import (
    BACK_ID,
    BOS_ID,
    FOCUS_ID,
    NEWLINE_ID,
    PAD_ID,
    Z3_ID,
)
from tracett_lm.train.rollouts import _sample_from_masked_logits


def is_pure_lean_problem(prob: dict[str, Any], backend: str) -> bool:
    """Return True if `prob` is a pure Lean 4 theorem that must close with zero tracked axioms."""
    if backend != "lean":
        return False
    fam = str(prob.get("family", ""))
    if fam in PURE_LEAN_TRANSFER_FAMILIES:
        return True
    fam_l = fam.lower()
    return not (
        "reach" in fam_l
        or "statespace" in fam_l
        or "inv" in fam_l
        or "minif2f" in fam_l
        or "algebra" in fam_l
    )


_is_pure_lean_problem = is_pure_lean_problem


def make_session(
    setup_cmds: list[str],
    *,
    backend: str,
    wit_policy: str,
    max_turns: int,
    smt_timeout_ms: int = 3000,
) -> Any:
    """Initialize a `tracett_core.Session` and replay `setup_cmds`."""
    sess = tracett_core.Session(
        max_turns=max_turns,
        smt_timeout_ms=smt_timeout_ms,
        backend=backend,
        wit_policy=wit_policy,
    )
    for c in setup_cmds:
        rep = sess.step_str(c)
        if rep.startswith("FAIL"):
            raise ValueError(f"Setup failed: {c!r} -> {rep!r}")
    return sess


_make_session = make_session


@torch.inference_mode()
def batched_decode_one_turn(
    model: TraceTTLM,
    sessions: list[Any],
    prompts: list[list[int]],
    temps: list[float],
    *,
    top_p: float,
    max_cmd_tokens: int,
    device_obj: torch.device,
    cpu_gen: torch.Generator,
    disable_back: bool = False,
) -> tuple[list[list[int]], list[list[float]], list[bool]]:
    """Decode one logit-masked command per active `(session, prompt)` in a single batched GPU pass."""
    raw_model: TraceTTLM = getattr(model, "_orig_mod", model)
    device_type = "cuda" if device_obj.type == "cuda" else "cpu"
    use_amp = device_type == "cuda"
    amp_dtype = torch.float16 if use_amp else torch.float32
    max_seq_len = int(raw_model.config.max_seq_len)

    B = len(prompts)
    max_prompt_cap = max(1, max_seq_len - min(max_cmd_tokens, max_seq_len - 1) - 1)
    trimmed: list[list[int]] = []
    zone3_empties: list[bool] = []
    for sess, p_toks in zip(sessions, prompts):
        raw_snap = sess.snapshot_tokens()
        zone3_empties.append(bool(raw_snap and raw_snap[-1] == Z3_ID))
        if len(p_toks) > max_prompt_cap:
            p_toks = [BOS_ID] + p_toks[-(max_prompt_cap - 1) :]
        trimmed.append(p_toks)

    lens = [len(p) for p in trimmed]
    max_len = max(lens)
    pad_lens = [max_len - l for l in lens]
    step_budget = min(max_cmd_tokens, max_seq_len - max_len - 1)

    input_ids = torch.full((B, max_len), PAD_ID, dtype=torch.long, device=device_obj)
    pos_ids = torch.zeros((B, max_len), dtype=torch.long, device=device_obj)
    prefill_mask = torch.zeros((B, 1, max_len, max_len), dtype=torch.bool, device=device_obj)
    causal = torch.tril(torch.ones((max_len, max_len), dtype=torch.bool, device=device_obj))

    for bi, p_toks in enumerate(trimmed):
        pl = pad_lens[bi]
        l = lens[bi]
        input_ids[bi, pl:] = torch.tensor(p_toks, dtype=torch.long, device=device_obj)
        pos_ids[bi, pl:] = torch.arange(l, dtype=torch.long, device=device_obj)
        valid_k = torch.arange(max_len, device=device_obj) >= pl
        row_mask = causal & valid_k.unsqueeze(0)
        if pl > 0:
            eye_idx = torch.arange(pl, device=device_obj)
            row_mask[eye_idx, eye_idx] = True
        prefill_mask[bi, 0] = row_mask

    with torch.amp.autocast(device_type=device_type, dtype=amp_dtype, enabled=use_amp):
        logits, kv_cache = raw_model(
            input_ids,
            position_ids=pos_ids,
            attn_mask=prefill_mask,
            use_cache=True,
        )
    next_logits_cpu = logits[:, -1, :].float().cpu()

    cmd_prefixes: list[list[int]] = [[] for _ in range(B)]
    cmd_logprobs: list[list[float]] = [[] for _ in range(B)]
    finished = [False] * B
    emitted_nl = [False] * B

    for step_idx in range(step_budget):
        next_toks_batch = [PAD_ID] * B
        any_open = False
        for bi in range(B):
            if finished[bi]:
                continue
            mask = list(sessions[bi].logit_mask(cmd_prefixes[bi]))
            if step_idx == 0:
                if mask[FOCUS_ID] and not any(sessions[bi].logit_mask([FOCUS_ID])):
                    mask[FOCUS_ID] = False
                if mask[BACK_ID] and (zone3_empties[bi] or disable_back):
                    mask[BACK_ID] = False
            if not any(mask):
                finished[bi] = True
                continue
            t_eff = temps[bi]
            if step_idx == step_budget - 1 and mask[NEWLINE_ID]:
                nl_logits = next_logits_cpu[bi].masked_fill(
                    ~torch.tensor(mask, dtype=torch.bool), float("-inf")
                )
                if t_eff > 0.0:
                    nl_logits = nl_logits / float(t_eff)
                nl_lp = float(F.log_softmax(nl_logits, dim=-1)[NEWLINE_ID].item())
                cmd_logprobs[bi].append(nl_lp)
                finished[bi] = True
                emitted_nl[bi] = True
                continue
            tok, lp = _sample_from_masked_logits(
                next_logits_cpu[bi],
                mask=mask,
                temperature=t_eff,
                top_p=top_p,
                generator=cpu_gen,
            )
            cmd_logprobs[bi].append(lp)
            if tok == NEWLINE_ID:
                finished[bi] = True
                emitted_nl[bi] = True
            else:
                cmd_prefixes[bi].append(tok)
                next_toks_batch[bi] = tok
                any_open = True

        if not any_open or step_idx + 1 >= step_budget:
            break

        tok_t = torch.tensor(next_toks_batch, dtype=torch.long, device=device_obj).unsqueeze(1)
        cur_pos = torch.tensor(
            [lens[bi] + step_idx for bi in range(B)], dtype=torch.long, device=device_obj
        ).unsqueeze(1)
        total_k = max_len + step_idx + 1
        k_arange = torch.arange(total_k, device=device_obj).unsqueeze(0)
        pad_t = torch.tensor(pad_lens, dtype=torch.long, device=device_obj).unsqueeze(1)
        step_mask = (k_arange >= pad_t).unsqueeze(1).unsqueeze(2)
        with torch.amp.autocast(device_type=device_type, dtype=amp_dtype, enabled=use_amp):
            step_logits, kv_cache = raw_model(
                tok_t,
                position_ids=cur_pos,
                attn_mask=step_mask,
                kv_cache=kv_cache,
                use_cache=True,
            )
        next_logits_cpu = step_logits[:, -1, :].float().cpu()

    return cmd_prefixes, cmd_logprobs, emitted_nl


_batched_decode_one_turn = batched_decode_one_turn
