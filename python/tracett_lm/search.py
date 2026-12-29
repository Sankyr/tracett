"""Phase 6.2 — Test-Time Compute Scaling & Verifier-Guided Search (Experiment 13).

Implements three GPU-batched test-time search algorithms over `tracett_core.Session`
(supporting both Rust Track-A and Lean 4 Track-B under `wit_policy="latest_1"`):

- **Arm A (`best_of_n`):** Independent parallel Best-of-N (`k in {1, 4, 16, 64}`),
  attempt 0 greedy (`T=0.0`) + attempts `1..k-1` cycling mixed temperatures
  `(0.6, 0.9, 1.2)` with `post_ban_temperature=1.3`. Short-circuits per problem on
  first kernel-verified `QED` and tracks exact solve rates at both `k in {1, 4, 16, 64}`
  and matched kernel-step budgets `B in {16, 64, 256}`.
- **Arm B (`ban_escalation`):** Single-session / cross-attempt `BAN`-carrying search.
  Instead of discarding failed attempts, rolls back stalled attempts into permanent
  Zone-2 `BAN` tombstones (pruned by `wit_policy="latest_1"` so context stays bounded)
  and keeps searching with escalated exploration temperatures up to budget `B`.
- **Arm C (`bfs_tree`):** Verifier-pruned log-prob-guided Best-First Tree Search.
  Maintains a priority queue of verified partial command prefixes ranked by length-normalized
  sequence log-prob, expands `branch_factor` distinct logit-masked candidates per popped node
  in a single batched KV-cached GPU call, prunes dead `FAIL` branches and duplicate 3-zone
  snapshots immediately, and allows clean `BACK` recovery branches on diagnostic `FAIL`s.

CLI entrypoint:
  python -m tracett_lm.search \
    --checkpoint checkpoints/grpo_joint_ab_plain_12l_256d.pt \
    --out-json checkpoints/exp13_test_time_search.json \
    --device cuda
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import heapq
import json
from pathlib import Path
import time
from typing import Any

import torch
import torch.nn.functional as F
import tracett_core

from tracett_lm.ablations import load_eval_problems
from tracett_lm.fullset_eval import compare_outcomes_paired
from tracett_lm.eval.benchmarks.lean_transfer import (
    LEAN_INIT_TRANSFER_BENCHMARK,
    PURE_LEAN_TRANSFER_FAMILIES,
)
from tracett_lm.train.rollouts import (
    _sample_from_masked_logits,
    collect_batched_rollouts,
)
from tracett_lm.model import TraceTTLM
from tracett_lm.model.checkpoint import load_checkpoint
from tracett_lm.tokens import (
    BACK_ID,
    BAN_ID,
    BOS_ID,
    EVAL_ID,
    FAIL_ID,
    FOCUS_ID,
    LEARN_ID,
    NEWLINE_ID,
    PAD_ID,
    Z3_ID,
)
from tracett_lm.ablations import wilson_ci


DEFAULT_BUDGETS: tuple[int, ...] = (16, 64, 256)
DEFAULT_K_LADDER: tuple[int, ...] = (1, 4, 16, 64)


def _is_pure_lean_problem(prob: dict[str, Any], backend: str) -> bool:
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


def _winning_cmd_flags(winning_cmds: list[str] | None) -> tuple[bool, bool, bool]:
    """Return `(used_eval, used_wit_probe, used_learn)` for a winning command sequence."""
    if not winning_cmds:
        return False, False, False
    used_eval = False
    used_wit_probe = False
    used_learn = False
    for c in winning_cmds:
        cs = c.strip()
        if cs.startswith("EVAL "):
            used_eval = True
            if cs.startswith("EVAL (L0") or cs.startswith("EVAL (run"):
                used_wit_probe = True
        elif cs.startswith("LEARN "):
            used_learn = True
    return used_eval, used_wit_probe, used_learn


def _summarize_budget_outcomes(
    outcomes: list[dict[str, Any]],
    *,
    budgets: tuple[int, ...] = DEFAULT_BUDGETS,
    elapsed_s: float = 0.0,
    peak_vram_gb: float = 0.0,
) -> dict[str, Any]:
    """Summarize exact solve rates, 95% Wilson CIs, and compute efficiency at every budget `B`."""
    n = len(outcomes)
    at_budget: dict[str, Any] = {}
    for B in budgets:
        k_pass = sum(
            1 for o in outcomes if o["passed"] and int(o["steps_to_solve"]) <= B
        )
        lo, hi = wilson_ci(k_pass, n)
        at_budget[str(B)] = {
            "budget": B,
            "pass_count": k_pass,
            "num_problems": n,
            "pass_rate": round(k_pass / max(1, n), 6),
            "wilson_95": [round(lo, 6), round(hi, 6)],
        }
    total_steps = sum(int(o["total_steps"]) for o in outcomes)
    total_gen_tokens = sum(int(o["total_gen_tokens"]) for o in outcomes)
    solved_steps = [int(o["steps_to_solve"]) for o in outcomes if o["passed"]]
    pure_axioms = sum(int(o.get("pure_tracked_axioms", 0)) for o in outcomes if o["passed"])
    pure_total = sum(1 for o in outcomes if o.get("pure_lean", False))
    pure_passed_0ax = sum(
        1
        for o in outcomes
        if o.get("pure_lean", False) and o["passed"] and int(o.get("pure_tracked_axioms", 0)) == 0
    )

    eval_any_problems = sum(1 for o in outcomes if int(o.get("eval_calls", 0)) > 0)
    learn_any_problems = sum(1 for o in outcomes if int(o.get("learn_calls", 0)) > 0)
    total_eval_calls = sum(int(o.get("eval_calls", 0)) for o in outcomes)
    total_learn_calls = sum(int(o.get("learn_calls", 0)) for o in outcomes)
    total_dup_ban_count = sum(int(o.get("dup_ban_count", 0)) for o in outcomes)
    dup_ban_problems = sum(1 for o in outcomes if int(o.get("dup_ban_count", 0)) > 0)

    solved_with_eval = 0
    solved_with_wit_probe = 0
    solved_with_learn = 0
    for o in outcomes:
        if o["passed"]:
            ue, uwp, ul = _winning_cmd_flags(o.get("winning_cmds"))
            o["solved_used_eval"] = ue
            o["solved_used_wit_probe"] = uwp
            o["solved_used_learn"] = ul
            if ue:
                solved_with_eval += 1
            if uwp:
                solved_with_wit_probe += 1
            if ul:
                solved_with_learn += 1
        else:
            o["solved_used_eval"] = False
            o["solved_used_wit_probe"] = False
            o["solved_used_learn"] = False

    by_fam: dict[str, list[dict[str, Any]]] = {}
    for o in outcomes:
        by_fam.setdefault(o["family"], []).append(o)
    per_family: dict[str, Any] = {}
    for fam, rows in sorted(by_fam.items()):
        fn = len(rows)
        per_family[fam] = {
            str(B): sum(1 for r in rows if r["passed"] and int(r["steps_to_solve"]) <= B)
            for B in budgets
        }
        per_family[fam]["num_problems"] = fn

    return {
        "num_problems": n,
        "at_budget": at_budget,
        "per_family": per_family,
        "total_kernel_steps": total_steps,
        "avg_kernel_steps": round(total_steps / max(1, n), 2),
        "avg_steps_solved": round(sum(solved_steps) / max(1, len(solved_steps)), 2) if solved_steps else 0.0,
        "total_gen_tokens": total_gen_tokens,
        "pure_tracked_axioms": pure_axioms,
        "pure_lean_total": pure_total,
        "pure_lean_passed_0ax": pure_passed_0ax,
        "eval_any_problems": eval_any_problems,
        "eval_any_rate": round(eval_any_problems / max(1, n), 6),
        "total_eval_calls": total_eval_calls,
        "solved_with_eval": solved_with_eval,
        "solved_with_wit_probe": solved_with_wit_probe,
        "learn_any_problems": learn_any_problems,
        "learn_any_rate": round(learn_any_problems / max(1, n), 6),
        "total_learn_calls": total_learn_calls,
        "solved_with_learn": solved_with_learn,
        "total_dup_ban_count": total_dup_ban_count,
        "dup_ban_problems": dup_ban_problems,
        "dup_ban_rate": round(dup_ban_problems / max(1, n), 6),
        "elapsed_s": round(elapsed_s, 2),
        "problems_per_sec": round(n / max(1e-6, elapsed_s), 3),
        "steps_per_sec": round(total_steps / max(1e-6, elapsed_s), 2),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "problem_outcomes": outcomes,
    }


@torch.inference_mode()
def _batched_decode_one_turn(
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


# ============================================================================
# Arm A: Parallel Best-of-N (`pass@k` + exact cumulative kernel-step budget)
# ============================================================================

def run_arm_a_best_of_n(
    model: TraceTTLM,
    problems: list[dict[str, Any]],
    *,
    backend: str,
    wit_policy: str = "latest_1",
    k_ladder: tuple[int, ...] = DEFAULT_K_LADDER,
    budgets: tuple[int, ...] = DEFAULT_BUDGETS,
    temps: tuple[float, ...] = (0.6, 0.9, 1.2),
    post_ban_temp: float = 1.3,
    top_p: float = 0.98,
    max_turns: int = 16,
    max_cmd_tokens: int = 120,
    batch_episodes: int = 48,
    stop_at_budget: bool = False,
    device: str | torch.device = "cuda",
    seed: int = 42,
) -> dict[str, Any]:
    """Run staged Parallel Best-of-N (`k in k_ladder`), short-circuiting per problem on QED."""
    device_obj = torch.device(device)
    if device_obj.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device_obj)
    t0 = time.time()
    max_k = max(k_ladder)
    max_budget = max(budgets)

    state: list[dict[str, Any]] = [
        {
            "id": p["id"],
            "family": p["family"],
            "pure_lean": _is_pure_lean_problem(p, backend),
            "passed": False,
            "attempt_solved": None,
            "steps_to_solve": None,
            "total_steps": 0,
            "total_gen_tokens": 0,
            "eval_calls": 0,
            "learn_calls": 0,
            "dup_ban_count": 0,
            "pure_tracked_axioms": 0,
            "winning_cmd_tokens": None,
            "winning_cmds": None,
        }
        for p in problems
    ]

    # Run incremental waves matching k_ladder: wave 0 = 1 greedy attempt, then 3, 12, 48...
    prev_k = 0
    for wave_idx, target_k in enumerate(sorted(set(k_ladder))):
        delta_k = target_k - prev_k
        if delta_k <= 0:
            continue
        pending_indices = [
            i
            for i, st in enumerate(state)
            if not st["passed"] and (not stop_at_budget or st["total_steps"] < max_budget)
        ]
        if not pending_indices:
            prev_k = target_k
            continue
        print(f"    [Arm A wave k={target_k}] pending={len(pending_indices)}/{len(problems)} (delta_k={delta_k})", flush=True)

        if prev_k == 0 and delta_k == 1:
            wave_temps = [0.0]
            wave_post_ban = None
        else:
            wave_temps = [temps[(prev_k + j) % len(temps)] for j in range(delta_k)]
            wave_post_ban = post_ban_temp

        probs_per_chunk = max(1, batch_episodes // max(1, delta_k))
        for start in range(0, len(pending_indices), probs_per_chunk):
            idx_chunk = pending_indices[start : start + probs_per_chunk]
            prob_chunk = [problems[i] for i in idx_chunk]
            groups = collect_batched_rollouts(
                model,
                prob_chunk,
                group_size=delta_k,
                device=device,
                max_turns=max_turns,
                max_cmd_tokens=max_cmd_tokens,
                temperature=wave_temps[0],
                rollout_temperatures=wave_temps if delta_k > 1 else None,
                post_ban_temperature=wave_post_ban,
                top_p=top_p,
                use_mask=True,
                backend=backend,
                wit_policy=wit_policy,
                seed=seed + wave_idx * 10007 + start * 31,
            )
            for p_idx, group in zip(idx_chunk, groups):
                st = state[p_idx]
                pure_lean = _is_pure_lean_problem(problems[p_idx], backend)
                for local_j, ep in enumerate(group):
                    if st["passed"] or (stop_at_budget and st["total_steps"] >= max_budget):
                        break
                    ep_steps = len(ep.turns)
                    ep_toks = sum(len(t.cmd_tokens) for t in ep.turns)
                    st["total_steps"] += ep_steps
                    st["total_gen_tokens"] += ep_toks
                    st["eval_calls"] += sum(
                        1 for t in ep.turns if t.cmd_tokens and t.cmd_tokens[0] == EVAL_ID
                    )
                    st["learn_calls"] += sum(
                        1 for t in ep.turns if t.cmd_tokens and t.cmd_tokens[0] == LEARN_ID
                    )
                    st["dup_ban_count"] += int(ep.dup_ban_count)
                    valid_solve = ep.succeeded and (not pure_lean or ep.tracked_axiom_count == 0)
                    if valid_solve and (not stop_at_budget or st["total_steps"] <= max_budget):
                        st["passed"] = True
                        st["attempt_solved"] = prev_k + local_j + 1
                        st["steps_to_solve"] = st["total_steps"]
                        st["pure_tracked_axioms"] = int(ep.tracked_axiom_count) if pure_lean else 0
                        win_toks = [
                            list(
                                t.cmd_tokens[:-1]
                                if t.cmd_tokens and t.cmd_tokens[-1] == NEWLINE_ID
                                else t.cmd_tokens
                            )
                            for t in ep.turns
                        ]
                        st["winning_cmd_tokens"] = win_toks
                        st["winning_cmds"] = [tracett_core.py_detokenize(toks) for toks in win_toks]
                        break
        prev_k = target_k

    # Compute exact pass@k stats alongside budget stats
    elapsed_s = time.time() - t0
    peak_vram_gb = (
        torch.cuda.max_memory_allocated(device_obj) / 1e9 if device_obj.type == "cuda" else 0.0
    )
    rep = _summarize_budget_outcomes(
        state, budgets=budgets, elapsed_s=elapsed_s, peak_vram_gb=peak_vram_gb
    )
    n = len(state)
    at_k: dict[str, Any] = {}
    for k in sorted(set(k_ladder)):
        kp = sum(1 for o in state if o["passed"] and o["attempt_solved"] is not None and o["attempt_solved"] <= k)
        lo, hi = wilson_ci(kp, n)
        at_k[str(k)] = {
            "k": k,
            "pass_count": kp,
            "num_problems": n,
            "pass_rate": round(kp / max(1, n), 6),
            "wilson_95": [round(lo, 6), round(hi, 6)],
        }
    rep["arm"] = "best_of_n"
    rep["at_k"] = at_k
    rep["max_k"] = max_k
    return rep


# ============================================================================
# Arm B: Cross-Attempt BAN Escalation (Single-Session / Root-BAN-Carrying)
# ============================================================================

def _make_session(
    setup_cmds: list[str],
    *,
    backend: str,
    wit_policy: str,
    max_turns: int,
    smt_timeout_ms: int = 3000,
) -> Any:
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


def _try_escalate_root_ban(sess: Any, *, backend: str) -> tuple[bool, int, list[list[int]], str | None]:
    """Attempt a clean root `BACK` to compress a stalled Zone-3 branch into a Zone-2 `BAN` tombstone.

    Returns `(produced_ban, extra_kernel_steps_used, executed_cmd_tokens, ban_reply_text)`.
    """
    if sess.terminated or sess.succeeded:
        return False, 0, [], None
    raw = sess.snapshot_tokens()
    if raw and raw[-1] == Z3_ID:
        return False, 0, [], None
    candidates = ("BACK @0", "BACK ?0") if backend == "track_a" else ("BACK ?1", "BACK ?0", "BACK ?2")
    steps_used = 0
    executed_cmds: list[list[int]] = []
    for cmd in candidates:
        toks = list(tracett_core.py_tokenize(cmd))
        # Verify prefix is legal before stepping so we never waste a turn on E_TERM
        ok = True
        pref: list[int] = []
        for t in toks:
            if not sess.logit_mask(pref)[t]:
                ok = False
                break
            pref.append(t)
        if not ok or not sess.logit_mask(pref)[NEWLINE_ID]:
            continue
        _, rep_txt = sess.step_tokens(toks)
        steps_used += 1
        executed_cmds.append(toks)
        if rep_txt.startswith("BAN"):
            return True, steps_used, executed_cmds, rep_txt
    return False, steps_used, executed_cmds, None


def run_arm_b_ban_escalation(
    model: TraceTTLM,
    problems: list[dict[str, Any]],
    *,
    backend: str,
    wit_policy: str = "latest_1",
    budgets: tuple[int, ...] = DEFAULT_BUDGETS,
    attempt_turns: int = 12,
    max_bans_per_session: int = 6,
    temp_schedule: tuple[float, ...] = (0.0, 0.7, 0.95, 1.15, 1.3),
    post_ban_temp: float = 1.3,
    top_p: float = 0.98,
    max_cmd_tokens: int = 120,
    batch_problems: int = 24,
    device: str | torch.device = "cuda",
    seed: int = 42,
) -> dict[str, Any]:
    """Run batched Cross-Attempt `BAN` Escalation search up to `max(budgets)` kernel steps."""
    device_obj = torch.device(device)
    if device_obj.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device_obj)
    t0 = time.time()
    max_budget = max(budgets)
    cpu_gen = torch.Generator(device="cpu")
    cpu_gen.manual_seed(int(seed))

    raw_model: TraceTTLM = getattr(model, "_orig_mod", model)
    was_training = raw_model.training
    raw_model.eval()

    all_outcomes: list[dict[str, Any]] = []
    try:
        for start in range(0, len(problems), batch_problems):
            chunk = problems[start : start + batch_problems]
            trackers: list[dict[str, Any]] = []
            for p in chunk:
                sess = _make_session(
                    p["setup_cmds"],
                    backend=backend,
                    wit_policy=wit_policy,
                    max_turns=max_budget + 64,
                )
                trackers.append(
                    {
                        "prob": p,
                        "pure_lean": _is_pure_lean_problem(p, backend),
                        "sess": sess,
                        "session_cmds": [],
                        "attempt_idx": 0,
                        "turns_in_attempt": 0,
                        "bans_in_session": 0,
                        "total_steps": 0,
                        "total_gen_tokens": 0,
                        "ban_escalations": 0,
                        "eval_calls": 0,
                        "learn_calls": 0,
                        "dup_ban_count": 0,
                        "seen_bans": set(),
                        "passed": False,
                        "steps_to_solve": None,
                        "pure_tracked_axioms": 0,
                        "winning_cmd_tokens": None,
                        "winning_cmds": None,
                        "done": False,
                    }
                )

            while True:
                active = [tr for tr in trackers if not tr["done"]]
                if not active:
                    break

                sessions = [tr["sess"] for tr in active]
                prompts = [list(tr["sess"].snapshot_tokens()) for tr in active]
                step_temps: list[float] = []
                for tr, p_toks in zip(active, prompts):
                    base_t = temp_schedule[min(tr["attempt_idx"], len(temp_schedule) - 1)]
                    if BAN_ID in p_toks and base_t > 0.0:
                        t_eff = max(base_t, post_ban_temp)
                    elif BAN_ID in p_toks and tr["attempt_idx"] > 0:
                        t_eff = post_ban_temp
                    else:
                        t_eff = base_t
                    step_temps.append(t_eff)

                cmds, _, _ = _batched_decode_one_turn(
                    model,
                    sessions,
                    prompts,
                    step_temps,
                    top_p=top_p,
                    max_cmd_tokens=max_cmd_tokens,
                    device_obj=device_obj,
                    cpu_gen=cpu_gen,
                )

                # Execute sampled commands (parallelized across warm Lean pool if Lean)
                def _step_tr(pair: tuple[dict[str, Any], list[int]]) -> None:
                    tr, cmd_toks = pair
                    sess = tr["sess"]
                    tr["total_gen_tokens"] += len(cmd_toks) + 1
                    if cmd_toks and cmd_toks[0] == EVAL_ID:
                        tr["eval_calls"] += 1
                    elif cmd_toks and cmd_toks[0] == LEARN_ID:
                        tr["learn_calls"] += 1
                    _, rep_txt = sess.step_tokens(cmd_toks)
                    if rep_txt.startswith("BAN"):
                        if rep_txt in tr["seen_bans"]:
                            tr["dup_ban_count"] += 1
                        else:
                            tr["seen_bans"].add(rep_txt)
                    tr["session_cmds"].append(list(cmd_toks))
                    tr["total_steps"] += 1
                    tr["turns_in_attempt"] += 1

                    valid_solve = sess.succeeded and (
                        not tr["pure_lean"] or sess.tracked_axiom_count == 0
                    )
                    if valid_solve and tr["total_steps"] <= max_budget:
                        tr["passed"] = True
                        tr["steps_to_solve"] = tr["total_steps"]
                        tr["pure_tracked_axioms"] = int(sess.tracked_axiom_count) if tr["pure_lean"] else 0
                        tr["winning_cmd_tokens"] = [list(c) for c in tr["session_cmds"]]
                        tr["winning_cmds"] = [
                            tracett_core.py_detokenize(c) for c in tr["session_cmds"]
                        ]
                        tr["done"] = True
                        return

                    if tr["total_steps"] >= max_budget:
                        tr["done"] = True
                        return

                    # Check whether current attempt stalled/terminated -> escalate via Zone-2 BAN!
                    need_escalate = (
                        sess.terminated
                        or (sess.succeeded and not valid_solve)
                        or tr["turns_in_attempt"] >= attempt_turns
                    )
                    if need_escalate:
                        tr["attempt_idx"] += 1
                        tr["turns_in_attempt"] = 0
                        if not sess.terminated and not sess.succeeded:
                            got_ban, extra, esc_cmds, ban_txt = _try_escalate_root_ban(sess, backend=backend)
                            tr["total_steps"] += extra
                            tr["session_cmds"].extend(esc_cmds)
                            if got_ban:
                                tr["ban_escalations"] += 1
                                tr["bans_in_session"] += 1
                                if ban_txt is not None:
                                    if ban_txt in tr["seen_bans"]:
                                        tr["dup_ban_count"] += 1
                                    else:
                                        tr["seen_bans"].add(ban_txt)
                        cur_bans = list(sess.snapshot_tokens()).count(BAN_ID)
                        if (
                            sess.terminated
                            or sess.succeeded
                            or tr["total_steps"] >= max_budget
                            or cur_bans >= max_bans_per_session
                            or tr["bans_in_session"] >= max_bans_per_session
                        ):
                            if tr["total_steps"] >= max_budget:
                                tr["done"] = True
                            else:
                                # Cleanly cycle session after `max_bans_per_session` tombstones or kernel termination
                                tr["sess"] = _make_session(
                                    tr["prob"]["setup_cmds"],
                                    backend=backend,
                                    wit_policy=wit_policy,
                                    max_turns=max_budget + 64,
                                )
                                tr["session_cmds"] = []
                                tr["bans_in_session"] = 0
                                tr["seen_bans"] = set()

                if backend == "lean" and len(active) > 1:
                    with ThreadPoolExecutor(max_workers=min(4, len(active))) as pool:
                        list(pool.map(_step_tr, zip(active, cmds)))
                else:
                    for pair in zip(active, cmds):
                        _step_tr(pair)

            for tr in trackers:
                all_outcomes.append(
                    {
                        "id": tr["prob"]["id"],
                        "family": tr["prob"]["family"],
                        "pure_lean": tr["pure_lean"],
                        "passed": tr["passed"],
                        "steps_to_solve": tr["steps_to_solve"],
                        "total_steps": tr["total_steps"],
                        "total_gen_tokens": tr["total_gen_tokens"],
                        "ban_escalations": tr["ban_escalations"],
                        "eval_calls": tr["eval_calls"],
                        "learn_calls": tr["learn_calls"],
                        "dup_ban_count": tr["dup_ban_count"],
                        "pure_tracked_axioms": tr["pure_tracked_axioms"],
                        "winning_cmd_tokens": tr["winning_cmd_tokens"],
                        "winning_cmds": tr["winning_cmds"],
                    }
                )
    finally:
        raw_model.train(was_training)

    peak_vram_gb = (
        torch.cuda.max_memory_allocated(device_obj) / 1e9 if device_obj.type == "cuda" else 0.0
    )
    rep = _summarize_budget_outcomes(
        all_outcomes, budgets=budgets, elapsed_s=time.time() - t0, peak_vram_gb=peak_vram_gb
    )
    rep["arm"] = "ban_escalation"
    rep["total_ban_escalations"] = sum(int(o["ban_escalations"]) for o in all_outcomes)
    return rep


# ============================================================================
# Arm C: Verifier-Pruned Log-Prob-Guided Best-First Tree Search (`bfs_tree`)
# ============================================================================

def _replay_session(
    setup_cmds: list[str],
    cmd_history: list[list[int]],
    *,
    backend: str,
    wit_policy: str,
    max_turns: int,
) -> Any:
    sess = _make_session(setup_cmds, backend=backend, wit_policy=wit_policy, max_turns=max_turns)
    for toks in cmd_history:
        sess.step_tokens(toks)
    return sess


def run_arm_c_bfs_tree(
    model: TraceTTLM,
    problems: list[dict[str, Any]],
    *,
    backend: str,
    wit_policy: str = "latest_1",
    budgets: tuple[int, ...] = DEFAULT_BUDGETS,
    branch_factor: int = 4,
    branch_temps: tuple[float, ...] = (0.0, 0.7, 1.0, 1.3),
    top_p: float = 0.98,
    max_depth: int = 16,
    max_cmd_tokens: int = 120,
    batch_problems: int = 16,
    device: str | torch.device = "cuda",
    seed: int = 42,
) -> dict[str, Any]:
    """Run GPU-batched Verifier-Pruned Log-Prob-Guided Best-First Tree Search up to `max(budgets)`."""
    device_obj = torch.device(device)
    if device_obj.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device_obj)
    t0 = time.time()
    max_budget = max(budgets)
    cpu_gen = torch.Generator(device="cpu")
    cpu_gen.manual_seed(int(seed))

    raw_model: TraceTTLM = getattr(model, "_orig_mod", model)
    was_training = raw_model.training
    raw_model.eval()

    eff_temps = [branch_temps[i % len(branch_temps)] for i in range(branch_factor)]
    all_outcomes: list[dict[str, Any]] = []

    try:
        for start in range(0, len(problems), batch_problems):
            chunk = problems[start : start + batch_problems]
            trees: list[dict[str, Any]] = []
            for p in chunk:
                root_sess = _make_session(
                    p["setup_cmds"],
                    backend=backend,
                    wit_policy=wit_policy,
                    max_turns=max_depth + 32,
                )
                root_snap = list(root_sess.snapshot_tokens())
                # Heap entries: (-priority, tie_id, cmd_history, snap_tokens, sum_lp, tok_cnt, depth, had_fail)
                heap: list[tuple[float, int, list[list[int]], list[int], float, int, int, bool]] = [
                    (0.0, 0, [], root_snap, 0.0, 0, 0, False)
                ]
                trees.append(
                    {
                        "prob": p,
                        "pure_lean": _is_pure_lean_problem(p, backend),
                        "heap": heap,
                        "next_nid": 1,
                        "seen_snaps": {bytes(root_snap)},
                        "total_steps": 0,
                        "total_gen_tokens": 0,
                        "nodes_expanded": 0,
                        "pruned_fails": 0,
                        "eval_calls": 0,
                        "learn_calls": 0,
                        "dup_ban_count": 0,
                        "passed": False,
                        "steps_to_solve": None,
                        "pure_tracked_axioms": 0,
                        "winning_cmd_tokens": None,
                        "winning_cmds": None,
                        "done": False,
                    }
                )

            while True:
                # Pop 1 frontier node from every active tree that still has budget & open nodes
                popped: list[tuple[dict[str, Any], tuple[Any, ...]]] = []
                for tr in trees:
                    if tr["done"]:
                        continue
                    if tr["total_steps"] >= max_budget or not tr["heap"]:
                        tr["done"] = True
                        continue
                    node = heapq.heappop(tr["heap"])
                    popped.append((tr, node))

                if not popped:
                    break

                # Build batched decode inputs: `branch_factor` candidate expansions per popped node!
                # Replay one session per popped node (fast: <= 16 turns, parallelized on Lean)
                def _mk_node_sess(item: tuple[dict[str, Any], tuple[Any, ...]]) -> Any:
                    tr, node = item
                    return _replay_session(
                        tr["prob"]["setup_cmds"],
                        node[2],
                        backend=backend,
                        wit_policy=wit_policy,
                        max_turns=max_depth + 32,
                    )

                if backend == "lean" and len(popped) > 1:
                    with ThreadPoolExecutor(max_workers=min(4, len(popped))) as pool:
                        node_sessions = list(pool.map(_mk_node_sess, popped))
                else:
                    node_sessions = [_mk_node_sess(it) for it in popped]

                batch_sessions: list[Any] = []
                batch_prompts: list[list[int]] = []
                batch_temps: list[float] = []
                for (tr, node), nsess in zip(popped, node_sessions):
                    snap = node[3]
                    has_ban = BAN_ID in snap
                    for bi in range(branch_factor):
                        batch_sessions.append(nsess)
                        batch_prompts.append(snap)
                        bt = eff_temps[bi]
                        if has_ban and bt > 0.0:
                            bt = max(bt, 1.2)
                        batch_temps.append(bt)

                cmds, lps, _ = _batched_decode_one_turn(
                    model,
                    batch_sessions,
                    batch_prompts,
                    batch_temps,
                    top_p=top_p,
                    max_cmd_tokens=max_cmd_tokens,
                    device_obj=device_obj,
                    cpu_gen=cpu_gen,
                )

                # Evaluate unique candidate commands per popped node against the verifier
                def _expand_tree(idx: int) -> None:
                    tr, node = popped[idx]
                    _, _, hist, _, sum_lp, tok_cnt, depth, prev_fail = node
                    tr["nodes_expanded"] += 1
                    base_off = idx * branch_factor
                    seen_local_cmds: set[tuple[int, ...]] = set()

                    for bi in range(branch_factor):
                        if tr["passed"] or tr["total_steps"] >= max_budget:
                            break
                        c_toks = cmds[base_off + bi]
                        c_lps = lps[base_off + bi]
                        tr["total_gen_tokens"] += len(c_toks) + 1
                        key = tuple(c_toks)
                        if not key or key in seen_local_cmds:
                            continue
                        seen_local_cmds.add(key)

                        csess = _replay_session(
                            tr["prob"]["setup_cmds"],
                            hist,
                            backend=backend,
                            wit_policy=wit_policy,
                            max_turns=max_depth + 32,
                        )
                        if c_toks and c_toks[0] == EVAL_ID:
                            tr["eval_calls"] += 1
                        elif c_toks and c_toks[0] == LEARN_ID:
                            tr["learn_calls"] += 1
                        pre_snap_txt = csess.snapshot_text()
                        rep_raw, rep_txt = csess.step_tokens(c_toks)
                        if rep_txt.startswith("BAN") and rep_txt in pre_snap_txt:
                            tr["dup_ban_count"] += 1
                        tr["total_steps"] += 1

                        valid_solve = csess.succeeded and (
                            not tr["pure_lean"] or csess.tracked_axiom_count == 0
                        )
                        if valid_solve and tr["total_steps"] <= max_budget:
                            tr["passed"] = True
                            tr["steps_to_solve"] = tr["total_steps"]
                            tr["pure_tracked_axioms"] = (
                                int(csess.tracked_axiom_count) if tr["pure_lean"] else 0
                            )
                            win_toks = [list(c) for c in hist] + [list(c_toks)]
                            tr["winning_cmd_tokens"] = win_toks
                            tr["winning_cmds"] = [
                                tracett_core.py_detokenize(c) for c in win_toks
                            ]
                            tr["done"] = True
                            return

                        if csess.terminated or csess.succeeded or depth + 1 >= max_depth:
                            tr["pruned_fails"] += 1
                            continue

                        is_fail = bool(rep_raw and rep_raw[0] == FAIL_ID)
                        # Verifier pruning: prune E_TERM/E_TYPE/E_UNSUP/E_FUEL & back-to-back FAILs immediately;
                        # keep diagnostic FAIL (E_TEST/E_CONF/E_UNIF) once so BFS can emit BACK!
                        if is_fail:
                            keep_diag = (
                                not prev_fail
                                and (
                                    rep_txt.startswith("FAIL E_TEST")
                                    or rep_txt.startswith("FAIL E_CONF")
                                    or rep_txt.startswith("FAIL E_UNIF")
                                )
                            )
                            if not keep_diag:
                                tr["pruned_fails"] += 1
                                continue

                        child_snap = list(csess.snapshot_tokens())
                        snap_bytes = bytes(child_snap)
                        if snap_bytes in tr["seen_snaps"]:
                            continue
                        tr["seen_snaps"].add(snap_bytes)

                        new_sum_lp = sum_lp + sum(c_lps)
                        new_tok_cnt = tok_cnt + max(1, len(c_lps))
                        norm_lp = new_sum_lp / float(new_tok_cnt)
                        # Small penalty for diagnostic fail nodes so clean OK/BAN branches expand first
                        score = norm_lp - 0.02 * (depth + 1) - (0.25 if is_fail else 0.0)
                        nid = tr["next_nid"]
                        tr["next_nid"] += 1
                        heapq.heappush(
                            tr["heap"],
                            (
                                -score,
                                nid,
                                hist + [list(c_toks)],
                                child_snap,
                                new_sum_lp,
                                new_tok_cnt,
                                depth + 1,
                                is_fail,
                            ),
                        )

                if backend == "lean" and len(popped) > 1:
                    with ThreadPoolExecutor(max_workers=min(4, len(popped))) as pool:
                        list(pool.map(_expand_tree, range(len(popped))))
                else:
                    for idx in range(len(popped)):
                        _expand_tree(idx)

            for tr in trees:
                all_outcomes.append(
                    {
                        "id": tr["prob"]["id"],
                        "family": tr["prob"]["family"],
                        "pure_lean": tr["pure_lean"],
                        "passed": tr["passed"],
                        "steps_to_solve": tr["steps_to_solve"],
                        "total_steps": tr["total_steps"],
                        "total_gen_tokens": tr["total_gen_tokens"],
                        "nodes_expanded": tr["nodes_expanded"],
                        "pruned_fails": tr["pruned_fails"],
                        "eval_calls": tr["eval_calls"],
                        "learn_calls": tr["learn_calls"],
                        "dup_ban_count": tr["dup_ban_count"],
                        "pure_tracked_axioms": tr["pure_tracked_axioms"],
                        "winning_cmd_tokens": tr["winning_cmd_tokens"],
                        "winning_cmds": tr["winning_cmds"],
                    }
                )
    finally:
        raw_model.train(was_training)

    peak_vram_gb = (
        torch.cuda.max_memory_allocated(device_obj) / 1e9 if device_obj.type == "cuda" else 0.0
    )
    rep = _summarize_budget_outcomes(
        all_outcomes, budgets=budgets, elapsed_s=time.time() - t0, peak_vram_gb=peak_vram_gb
    )
    rep["arm"] = "bfs_tree"
    rep["branch_factor"] = branch_factor
    rep["total_pruned_fails"] = sum(int(o["pruned_fails"]) for o in all_outcomes)
    return rep


# ============================================================================
# Experiment 13 Full Runner (Track-A OOD 180 + Track-B OOD 180 + Lean Init 30)
# ============================================================================

def _save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _outcomes_at_budget(outcomes: list[dict[str, Any]], budget: int) -> list[dict[str, Any]]:
    return [
        {
            "id": o["id"],
            "family": o["family"],
            "passed": bool(o["passed"] and int(o["steps_to_solve"]) <= budget),
        }
        for o in outcomes
    ]


def run_exp13_test_time_search(
    *,
    checkpoint: str | Path = "checkpoints/grpo_joint_ab_plain_12l_256d.pt",
    out_json: str | Path = "checkpoints/exp13_test_time_search.json",
    budgets: tuple[int, ...] = DEFAULT_BUDGETS,
    k_ladder: tuple[int, ...] = DEFAULT_K_LADDER,
    wit_policy: str = "latest_1",
    device: str = "cuda",
    seed: int = 42,
) -> dict[str, Any]:
    """Run Arms A, B, and C across Track-A OOD 180, Track-B OOD 180, and Real Lean 4 Init 30."""
    t_all = time.time()
    out_path = Path(out_json)
    model, _ = load_checkpoint(checkpoint, device=device)

    benchmarks: list[tuple[str, str, list[dict[str, Any]], int, int]] = [
        ("track_a_ood_180", "track_a", load_eval_problems("data/sft_v2/ood_eval_problems.jsonl"), 14, 140),
        ("track_b_ood_180", "lean", load_eval_problems("data/track_b_v1/ood_eval_problems.jsonl"), 18, 96),
        ("lean_init_30", "lean", list(LEAN_INIT_TRANSFER_BENCHMARK), 18, 96),
    ]

    if out_path.exists():
        try:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    else:
        existing = {}

    results: dict[str, Any] = {
        "meta": {
            "checkpoint": str(checkpoint),
            "params": model.count_parameters(),
            "wit_policy": wit_policy,
            "budgets": list(budgets),
            "k_ladder": list(k_ladder),
            "seed": seed,
        },
        "benchmarks": existing.get("benchmarks", {}),
        "paired_at_budget": existing.get("paired_at_budget", {}),
    }
    _save_json(out_path, results)

    for bname, backend, probs, max_turns, max_cmd in benchmarks:
        print(f"\n================ {bname} (n={len(probs)}, backend={backend}) ================", flush=True)
        results["benchmarks"].setdefault(bname, {})

        # Arm A: Parallel Best-of-N
        if "arm_a_best_of_n" in results["benchmarks"][bname]:
            rep_a = results["benchmarks"][bname]["arm_a_best_of_n"]
            print(f"  [Arm A Best-of-N] (cached) B=256:{rep_a['at_budget']['256']['pass_count']}/{len(probs)} | k=64:{rep_a['at_k']['64']['pass_count']}/{len(probs)}", flush=True)
        else:
            rep_a = run_arm_a_best_of_n(
                model,
                probs,
                backend=backend,
                wit_policy=wit_policy,
                k_ladder=k_ladder,
                budgets=budgets,
                max_turns=max_turns,
                max_cmd_tokens=max_cmd,
                batch_episodes=48,
                device=device,
                seed=seed,
            )
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
            results["benchmarks"][bname]["arm_a_best_of_n"] = rep_a
            _save_json(out_path, results)
            b_str = " | ".join(
                f"B={B}:{rep_a['at_budget'][str(B)]['pass_count']}/{len(probs)} ({rep_a['at_budget'][str(B)]['pass_rate']*100:.1f}%)"
                for B in budgets
            )
            k_str = " | ".join(
                f"k={k}:{rep_a['at_k'][str(k)]['pass_count']}/{len(probs)}"
                for k in k_ladder
            )
            print(f"  [Arm A Best-of-N] {b_str} || {k_str} | ax={rep_a['pure_tracked_axioms']} ({rep_a['elapsed_s']}s)", flush=True)

        # Arm B: Cross-Attempt BAN Escalation
        if "arm_b_ban_escalation" in results["benchmarks"][bname]:
            rep_b = results["benchmarks"][bname]["arm_b_ban_escalation"]
            print(f"  [Arm B BAN-Escal] (cached) B=256:{rep_b['at_budget']['256']['pass_count']}/{len(probs)}", flush=True)
        else:
            rep_b = run_arm_b_ban_escalation(
                model,
                probs,
                backend=backend,
                wit_policy=wit_policy,
                budgets=budgets,
                attempt_turns=min(12, max_turns),
                max_bans_per_session=6,
                max_cmd_tokens=max_cmd,
                batch_problems=24,
                device=device,
                seed=seed,
            )
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
            results["benchmarks"][bname]["arm_b_ban_escalation"] = rep_b
            _save_json(out_path, results)
            b_str = " | ".join(
                f"B={B}:{rep_b['at_budget'][str(B)]['pass_count']}/{len(probs)} ({rep_b['at_budget'][str(B)]['pass_rate']*100:.1f}%)"
                for B in budgets
            )
            print(f"  [Arm B BAN-Escal] {b_str} | bans={rep_b['total_ban_escalations']} | ax={rep_b['pure_tracked_axioms']} ({rep_b['elapsed_s']}s)", flush=True)

        # Arm C: Verifier-Pruned Best-First Tree Search
        if "arm_c_bfs_tree" in results["benchmarks"][bname]:
            rep_c = results["benchmarks"][bname]["arm_c_bfs_tree"]
            print(f"  [Arm C BFS-Tree ] (cached) B=256:{rep_c['at_budget']['256']['pass_count']}/{len(probs)}", flush=True)
        else:
            rep_c = run_arm_c_bfs_tree(
                model,
                probs,
                backend=backend,
                wit_policy=wit_policy,
                budgets=budgets,
                branch_factor=4,
                max_depth=max_turns,
                max_cmd_tokens=max_cmd,
                batch_problems=16,
                device=device,
                seed=seed,
            )
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
            results["benchmarks"][bname]["arm_c_bfs_tree"] = rep_c
            _save_json(out_path, results)
            b_str = " | ".join(
                f"B={B}:{rep_c['at_budget'][str(B)]['pass_count']}/{len(probs)} ({rep_c['at_budget'][str(B)]['pass_rate']*100:.1f}%)"
                for B in budgets
            )
            print(f"  [Arm C BFS-Tree ] {b_str} | pruned={rep_c['total_pruned_fails']} | ax={rep_c['pure_tracked_axioms']} ({rep_c['elapsed_s']}s)", flush=True)

        # Paired McNemar tests at every matched budget B (B vs A, C vs A, C vs B)
        results["paired_at_budget"][bname] = {}
        for B in budgets:
            oa = _outcomes_at_budget(rep_a["problem_outcomes"], B)
            ob = _outcomes_at_budget(rep_b["problem_outcomes"], B)
            oc = _outcomes_at_budget(rep_c["problem_outcomes"], B)
            results["paired_at_budget"][bname][str(B)] = {
                "ban_vs_bon": compare_outcomes_paired(ob, oa, label_a="arm_b_ban", label_b="arm_a_bon"),
                "bfs_vs_bon": compare_outcomes_paired(oc, oa, label_a="arm_c_bfs", label_b="arm_a_bon"),
                "bfs_vs_ban": compare_outcomes_paired(oc, ob, label_a="arm_c_bfs", label_b="arm_b_ban"),
            }
        _save_json(out_path, results)

    results["meta"]["total_elapsed_s"] = round(time.time() - t_all, 2)
    _save_json(out_path, results)
    print(f"\nSaved Experiment 13 results to {out_path} ({results['meta']['total_elapsed_s']}s)", flush=True)
    return results


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Phase 6.2 Test-Time Compute Scaling & Verifier Search")
    p.add_argument("--checkpoint", type=str, default="checkpoints/grpo_joint_ab_plain_12l_256d.pt")
    p.add_argument("--out-json", type=str, default="checkpoints/exp13_test_time_search.json")
    p.add_argument("--wit-policy", type=str, default="latest_1")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)
    run_exp13_test_time_search(
        checkpoint=args.checkpoint,
        out_json=args.out_json,
        wit_policy=args.wit_policy,
        device=args.device,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
