"""Arm A: Parallel Best-of-N (`pass@k` + exact cumulative kernel-step budget)."""

from __future__ import annotations

from typing import Any

import torch
import tracett_core

from tracett_lm.eval.metrics import wilson_ci
from tracett_lm.model import TraceTTLM
from tracett_lm.model.decode import default_kv_cache_mode, measure_cuda_run
from tracett_lm.search.decode import is_pure_lean_problem
from tracett_lm.search.types import (
    DEFAULT_BUDGETS,
    DEFAULT_K_LADDER,
    summarize_budget_outcomes,
)
from tracett_lm.tokens import EVAL_ID, LEARN_ID, NEWLINE_ID
from tracett_lm.train.rollouts import collect_batched_rollouts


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
    num_loops: int | None = None,
    kv_cache_mode: str | None = None,
) -> dict[str, Any]:
    """Run staged Parallel Best-of-N (`k in k_ladder`), short-circuiting per problem on QED."""
    max_k = max(k_ladder)
    max_budget = max(budgets)
    raw_model: TraceTTLM = getattr(model, "_orig_mod", model)
    eff_kv_cache_mode = (
        kv_cache_mode
        if kv_cache_mode is not None
        else default_kv_cache_mode(backend, is_looped=raw_model.is_looped)
    )

    state: list[dict[str, Any]] = [
        {
            "id": p["id"],
            "family": p["family"],
            "pure_lean": is_pure_lean_problem(p, backend),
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
            "winning_snapshot": None,
        }
        for p in problems
    ]

    with measure_cuda_run(device) as perf:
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
            print(
                f"    [Arm A wave k={target_k}] pending={len(pending_indices)}/{len(problems)} (delta_k={delta_k})",
                flush=True,
            )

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
                    num_loops=num_loops if raw_model.is_looped else None,
                    kv_cache_mode=eff_kv_cache_mode if raw_model.is_looped else None,
                )
                for p_idx, group in zip(idx_chunk, groups):
                    st = state[p_idx]
                    pure_lean = is_pure_lean_problem(problems[p_idx], backend)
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
                            st["winning_snapshot"] = ep.final_snapshot
                            break
            prev_k = target_k

    # Compute exact pass@k stats alongside budget stats
    rep = summarize_budget_outcomes(
        state, budgets=budgets, elapsed_s=perf["elapsed_s"], peak_vram_gb=perf["peak_vram_gb"]
    )
    n = len(state)
    at_k: dict[str, Any] = {}
    for k in sorted(set(k_ladder)):
        kp = sum(
            1
            for o in state
            if o["passed"] and o["attempt_solved"] is not None and o["attempt_solved"] <= k
        )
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
