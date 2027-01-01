"""Arm C: Verifier-Pruned Log-Prob-Guided Best-First Tree Search (`bfs_tree`)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import heapq
import time
from typing import Any

import torch
import tracett_core

from tracett_lm.model import TraceTTLM
from tracett_lm.model.decode import batched_decode_one_turn, default_kv_cache_mode
from tracett_lm.search.decode import is_pure_lean_problem
from tracett_lm.search.types import DEFAULT_BUDGETS, summarize_budget_outcomes
from tracett_lm.session import replay_session
from tracett_lm.tokens import BAN_ID, EVAL_ID, FAIL_ID, LEARN_ID


def _replay_session(
    setup_cmds: list[str],
    cmd_history: list[list[int]],
    *,
    backend: str,
    wit_policy: str,
    max_turns: int,
) -> Any:
    return replay_session(
        setup_cmds,
        cmd_history,
        backend=backend,
        wit_policy=wit_policy,
        max_turns=max_turns,
        smt_timeout_ms=3000,
    )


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
    num_loops: int | None = None,
    kv_cache_mode: str | None = None,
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
    eff_kv_cache_mode = (
        kv_cache_mode
        if kv_cache_mode is not None
        else default_kv_cache_mode(backend, is_looped=raw_model.is_looped)
    )

    eff_temps = [branch_temps[i % len(branch_temps)] for i in range(branch_factor)]
    all_outcomes: list[dict[str, Any]] = []

    try:
        for start in range(0, len(problems), batch_problems):
            chunk = problems[start : start + batch_problems]
            trees: list[dict[str, Any]] = []
            for p in chunk:
                root_sess = _replay_session(
                    p["setup_cmds"],
                    [],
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
                        "pure_lean": is_pure_lean_problem(p, backend),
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
                        "winning_snapshot": None,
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

                cmds, lps, _ = batched_decode_one_turn(
                    model,
                    batch_sessions,
                    batch_prompts,
                    batch_temps,
                    top_p=top_p,
                    max_cmd_tokens=max_cmd_tokens,
                    device_obj=device_obj,
                    cpu_gen=cpu_gen,
                    num_loops=num_loops if raw_model.is_looped else None,
                    kv_cache_mode=eff_kv_cache_mode if raw_model.is_looped else None,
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
                            tr["winning_snapshot"] = csess.snapshot_text()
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
    rep["arm"] = "bfs_tree"
    rep["branch_factor"] = branch_factor
    rep["total_pruned_fails"] = sum(int(o["pruned_fails"]) for o in all_outcomes)
    return rep
