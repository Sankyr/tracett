"""Arm B: Cross-Attempt BAN Escalation (Single-Session / Root-BAN-Carrying Search)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import time
from typing import Any

import torch
import tracett_core

from tracett_lm.model import TraceTTLM
from tracett_lm.model.decode import batched_decode_one_turn, default_kv_cache_mode
from tracett_lm.search.decode import is_pure_lean_problem
from tracett_lm.search.types import DEFAULT_BUDGETS, summarize_budget_outcomes
from tracett_lm.session import make_session
from tracett_lm.tokens import BAN_ID, EVAL_ID, LEARN_ID, NEWLINE_ID, Z3_ID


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
    num_loops: int | None = None,
    num_loops_post_ban: int | None = None,
    kv_cache_mode: str | None = None,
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
    eff_kv_cache_mode = (
        kv_cache_mode
        if kv_cache_mode is not None
        else default_kv_cache_mode(backend, is_looped=raw_model.is_looped)
    )

    all_outcomes: list[dict[str, Any]] = []
    try:
        for start in range(0, len(problems), batch_problems):
            chunk = problems[start : start + batch_problems]
            trackers: list[dict[str, Any]] = []
            for p in chunk:
                sess = make_session(
                    p["setup_cmds"],
                    backend=backend,
                    wit_policy=wit_policy,
                    max_turns=max_budget + 64,
                    smt_timeout_ms=3000,
                )
                trackers.append(
                    {
                        "prob": p,
                        "pure_lean": is_pure_lean_problem(p, backend),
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
                        "e_term_count": 0,
                        "seen_bans": set(),
                        "passed": False,
                        "steps_to_solve": None,
                        "pure_tracked_axioms": 0,
                        "tracked_axiom_count": 0,
                        "winning_cmd_tokens": None,
                        "winning_cmds": None,
                        "winning_snapshot": None,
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

                if (
                    raw_model.is_looped
                    and num_loops is not None
                    and num_loops_post_ban is not None
                    and num_loops_post_ban != num_loops
                ):
                    cmds = [[] for _ in active]
                    by_r: dict[int, list[int]] = {}
                    for i, p_toks in enumerate(prompts):
                        r_use = num_loops_post_ban if BAN_ID in p_toks else num_loops
                        by_r.setdefault(r_use, []).append(i)
                    for r_use, idxs in by_r.items():
                        sub_cmds, _, _ = batched_decode_one_turn(
                            model,
                            [sessions[i] for i in idxs],
                            [prompts[i] for i in idxs],
                            [step_temps[i] for i in idxs],
                            top_p=top_p,
                            max_cmd_tokens=max_cmd_tokens,
                            device_obj=device_obj,
                            cpu_gen=cpu_gen,
                            num_loops=r_use,
                            kv_cache_mode=eff_kv_cache_mode,
                        )
                        for i, c in zip(idxs, sub_cmds):
                            cmds[i] = c
                else:
                    cmds, _, _ = batched_decode_one_turn(
                        model,
                        sessions,
                        prompts,
                        step_temps,
                        top_p=top_p,
                        max_cmd_tokens=max_cmd_tokens,
                        device_obj=device_obj,
                        cpu_gen=cpu_gen,
                        num_loops=num_loops if raw_model.is_looped else None,
                        kv_cache_mode=eff_kv_cache_mode if raw_model.is_looped else None,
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
                    if rep_txt.startswith("FAIL E_TERM"):
                        tr["e_term_count"] += 1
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
                        tr["tracked_axiom_count"] = int(sess.tracked_axiom_count)
                        tr["pure_tracked_axioms"] = int(sess.tracked_axiom_count) if tr["pure_lean"] else 0
                        tr["winning_cmd_tokens"] = [list(c) for c in tr["session_cmds"]]
                        tr["winning_cmds"] = [
                            tracett_core.py_detokenize(c) for c in tr["session_cmds"]
                        ]
                        tr["winning_snapshot"] = sess.snapshot_text()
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
                                tr["sess"] = make_session(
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
                        "e_term_count": tr["e_term_count"],
                        "tracked_axiom_count": tr["tracked_axiom_count"],
                        "pure_tracked_axioms": tr["pure_tracked_axioms"],
                        "winning_cmd_tokens": tr["winning_cmd_tokens"],
                        "winning_cmds": tr["winning_cmds"],
                        "winning_snapshot": tr["winning_snapshot"],
                    }
                )
    finally:
        raw_model.train(was_training)

    peak_vram_gb = (
        torch.cuda.max_memory_allocated(device_obj) / 1e9 if device_obj.type == "cuda" else 0.0
    )
    rep = summarize_budget_outcomes(
        all_outcomes, budgets=budgets, elapsed_s=time.time() - t0, peak_vram_gb=peak_vram_gb
    )
    rep["arm"] = "ban_escalation"
    rep["total_ban_escalations"] = sum(int(o["ban_escalations"]) for o in all_outcomes)
    return rep
