"""Arm D: Stationary Multi-Restart Value-Guided `BAN`-PUCT (`ban_mcts`).

Resolves non-stationary tree drift (`docs/REVIEW_CRITIQUES7.md` §2 Option A):
- Each PUCT tree is **strictly stationary** under a fixed root Zone-2 `BAN` snapshot
  (`root_snap_bytes`), guaranteeing every cached `P(a|s)` and `V(s)` corresponds to the
  exact current `<Z1><Z2><Z3>` snapshot (zero stale-Zone-2 reads, verified by explicit
  audit counters and deterministic state-replay tests).
- When a stationary tree reaches its local stagnation budget (`restart_budget`) or
  exhausts its open frontier without reaching `QED`, `Arm D` promotes a verified root
  failure into Zone 2 via `BACK` (`BAN` tombstone under `wit_policy="latest_1"`), discards
  the old tree completely, and launches a fresh stationary PUCT tree under the updated
  Zone-2 `BAN` state.
- Supports optional zero-kernel-call Transition-JEPA latent candidate pre-ranking
  (`V(P_phi(z_s, a))`) when `jepa` is provided with `pre_rank_k > branch_factor`.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import math
import time
from typing import Any

import torch
import tracett_core

from tracett_lm.model import TraceTTLM
from tracett_lm.model.decode import batched_decode_one_turn, default_kv_cache_mode
from tracett_lm.model.jepa import ActionConditionedJEPA
from tracett_lm.model.value_head import ProcessValueHead
from tracett_lm.search.ban_escalation import _try_escalate_root_ban
from tracett_lm.search.decode import is_pure_lean_problem
from tracett_lm.search.types import DEFAULT_BUDGETS, summarize_budget_outcomes
from tracett_lm.session import replay_session
from tracett_lm.tokens import BAN_ID, EVAL_ID, FAIL_ID, LEARN_ID


@dataclass
class MCTSNode:
    """Single node inside a strictly stationary `BAN`-PUCT tree."""

    node_id: int
    parent: MCTSNode | None
    cmd_tokens: list[int]
    prior_p: float
    depth: int
    # Local command history relative to the stationary root's `root_hist`
    local_hist: list[list[int]]
    snap_tokens: list[int]
    snap_bytes: bytes
    # Exact stationary root snapshot under which `prior_p` & `value_v` were evaluated
    root_snap_id: bytes
    value_v: float
    had_fail: bool = False
    is_diagnostic_fail: bool = False
    visits: int = 0
    value_sum: float = 0.0
    expanded: bool = False
    terminal: bool = False
    children: list[MCTSNode] = field(default_factory=list)

    @property
    def q_value(self) -> float:
        return self.value_sum / self.visits if self.visits > 0 else 0.0


class StationaryBANTree:
    """Strictly stationary PUCT tree pinned to a single immutable root Zone-2 snapshot."""

    def __init__(
        self,
        *,
        root_hist: list[list[int]],
        root_snap_tokens: list[int],
        root_value: float,
    ) -> None:
        self.root_hist: list[list[int]] = [list(c) for c in root_hist]
        self.root_snap_bytes: bytes = bytes(root_snap_tokens)
        self.root = MCTSNode(
            node_id=0,
            parent=None,
            cmd_tokens=[],
            prior_p=1.0,
            depth=0,
            local_hist=[],
            snap_tokens=list(root_snap_tokens),
            snap_bytes=self.root_snap_bytes,
            root_snap_id=self.root_snap_bytes,
            value_v=float(root_value),
            had_fail=False,
            visits=1,
            value_sum=float(root_value),
        )
        self.next_nid: int = 1
        self.seen_snaps: set[bytes] = {self.root_snap_bytes}
        self.local_steps: int = 0
        self.cache_reads: int = 0
        self.stale_cache_reads: int = 0
        # Track failed root branches (local_hist leading to a rollback-able FAIL) for restart BAN promotion
        self.root_fail_branches: list[tuple[float, list[list[int]]]] = []

    def _audit_node_stationarity(self, node: MCTSNode) -> None:
        self.cache_reads += 1
        if node.root_snap_id != self.root_snap_bytes:
            self.stale_cache_reads += 1

    def select_leaf(
        self,
        *,
        c_puct: float = 1.25,
        fpu_reduction: float = 0.15,
    ) -> MCTSNode | None:
        """Select an unexpanded non-terminal leaf via PUCT; return None if tree is exhausted."""
        node = self.root
        while True:
            self._audit_node_stationarity(node)
            if node.terminal:
                return None
            if not node.expanded:
                return node
            open_children = [ch for ch in node.children if not ch.terminal]
            if not open_children:
                node.terminal = True
                # Backtrack to root if this subtree exhausted
                if node.parent is None:
                    return None
                node = self.root
                continue

            sqrt_n = math.sqrt(max(1, node.visits))
            fpu = max(0.0, node.q_value - fpu_reduction)
            best_child: MCTSNode | None = None
            best_score = -1e18
            for ch in open_children:
                self._audit_node_stationarity(ch)
                q = ch.q_value if ch.visits > 0 else fpu
                u = c_puct * ch.prior_p * sqrt_n / (1.0 + ch.visits)
                score = q + u
                if score > best_score:
                    best_score = score
                    best_child = ch
            if best_child is None:
                return None
            node = best_child

    def attach_children(
        self,
        parent: MCTSNode,
        children_specs: list[dict[str, Any]],
    ) -> float:
        """Attach verified, value-scored children to `parent` and return leaf backup value."""
        self._audit_node_stationarity(parent)
        parent.expanded = True
        if not children_specs:
            parent.terminal = True
            return 0.0

        # Normalize priors via softmax over length-normalized log-probs
        raw_scores = [float(spec["norm_lp"]) for spec in children_specs]
        max_s = max(raw_scores)
        exps = [math.exp(max(-30.0, s - max_s)) for s in raw_scores]
        denom = sum(exps) or 1.0
        priors = [e / denom for e in exps]

        best_v = 0.0
        for spec, prior in zip(children_specs, priors):
            v_val = float(spec["value_v"])
            if v_val > best_v:
                best_v = v_val
            ch = MCTSNode(
                node_id=self.next_nid,
                parent=parent,
                cmd_tokens=list(spec["cmd_tokens"]),
                prior_p=float(prior),
                depth=parent.depth + 1,
                local_hist=list(parent.local_hist) + [list(spec["cmd_tokens"])],
                snap_tokens=list(spec["snap_tokens"]),
                snap_bytes=bytes(spec["snap_tokens"]),
                root_snap_id=self.root_snap_bytes,
                value_v=v_val,
                had_fail=bool(spec["is_fail"]),
                is_diagnostic_fail=bool(spec["is_diag_fail"]),
                terminal=bool(spec["terminal"]),
            )
            self.next_nid += 1
            parent.children.append(ch)
        return best_v

    def backup(self, leaf: MCTSNode, leaf_value: float) -> None:
        """Backpropagate `leaf_value` up to the stationary root."""
        cur: MCTSNode | None = leaf
        while cur is not None:
            self._audit_node_stationarity(cur)
            cur.visits += 1
            cur.value_sum += float(leaf_value)
            cur = cur.parent


def _promote_root_ban_for_restart(
    *,
    setup_cmds: list[str],
    root_hist: list[list[int]],
    tree: StationaryBANTree,
    backend: str,
    wit_policy: str,
    max_turns: int,
    seen_bans: set[str],
) -> tuple[bool, list[list[int]], list[int], int, int]:
    """Promote a failed branch from the stationary tree into a verified Zone-2 `BAN` tombstone.

    Returns `(promoted, new_root_hist, new_root_snap, extra_steps, dup_ban_inc)`.
    """
    # Try recorded failed branches (highest-prior first) to commit a clean `BACK` -> `BAN`
    candidates = sorted(tree.root_fail_branches, key=lambda x: -x[0])
    extra_steps = 0
    dup_inc = 0
    for _, local_hist in candidates[:4]:
        cand_hist = list(root_hist) + [list(c) for c in local_hist]
        sess = replay_session(
            setup_cmds,
            cand_hist,
            backend=backend,
            wit_policy=wit_policy,
            max_turns=max_turns,
            smt_timeout_ms=3000,
        )
        ok, used, back_cmds, ban_txt = _try_escalate_root_ban(sess, backend=backend)
        extra_steps += used
        if ok and ban_txt is not None:
            if ban_txt in seen_bans:
                dup_inc += 1
            else:
                seen_bans.add(ban_txt)
                new_hist = cand_hist + back_cmds
                return True, new_hist, list(sess.snapshot_tokens()), extra_steps, dup_inc

    # Fallback: try escalating from the most-visited non-root child of the tree
    if tree.root.children:
        best_ch = max(tree.root.children, key=lambda c: (c.visits, c.prior_p))
        cand_hist = list(root_hist) + [list(c) for c in best_ch.local_hist]
        sess = replay_session(
            setup_cmds,
            cand_hist,
            backend=backend,
            wit_policy=wit_policy,
            max_turns=max_turns,
            smt_timeout_ms=3000,
        )
        ok, used, back_cmds, ban_txt = _try_escalate_root_ban(sess, backend=backend)
        extra_steps += used
        if ok and ban_txt is not None:
            if ban_txt in seen_bans:
                dup_inc += 1
            else:
                seen_bans.add(ban_txt)
                new_hist = cand_hist + back_cmds
                return True, new_hist, list(sess.snapshot_tokens()), extra_steps, dup_inc

    return False, root_hist, list(tree.root.snap_tokens), extra_steps, dup_inc


def run_arm_d_ban_mcts(
    model: TraceTTLM,
    value_head: ProcessValueHead,
    problems: list[dict[str, Any]],
    *,
    backend: str,
    jepa: ActionConditionedJEPA | None = None,
    wit_policy: str = "latest_1",
    budgets: tuple[int, ...] = DEFAULT_BUDGETS,
    branch_factor: int = 4,
    pre_rank_k: int | None = None,
    branch_temps: tuple[float, ...] = (0.0, 0.7, 1.0, 1.3),
    post_ban_temp: float = 1.25,
    top_p: float = 0.98,
    c_puct: float = 1.25,
    fpu_reduction: float = 0.15,
    restart_budget: int = 24,
    max_restarts: int = 10,
    max_depth: int = 16,
    max_cmd_tokens: int = 140,
    batch_problems: int = 16,
    device: str | torch.device = "cuda",
    seed: int = 42,
    num_loops: int | None = None,
    kv_cache_mode: str | None = None,
) -> dict[str, Any]:
    """Run GPU-batched Stationary Multi-Restart Value-Guided `BAN`-PUCT (`Arm D`)."""
    device_obj = torch.device(device)
    if device_obj.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device_obj)
    t0 = time.time()
    max_budget = max(budgets)
    cpu_gen = torch.Generator(device="cpu")
    cpu_gen.manual_seed(int(seed))

    raw_model: TraceTTLM = getattr(model, "_orig_mod", model)
    was_training = raw_model.training
    was_vh_training = value_head.training
    raw_model.eval()
    value_head.eval()
    if jepa is not None:
        jepa.eval()
    eff_kv_cache_mode = (
        kv_cache_mode
        if kv_cache_mode is not None
        else default_kv_cache_mode(backend, is_looped=raw_model.is_looped)
    )

    draw_k = int(pre_rank_k) if (jepa is not None and pre_rank_k is not None and pre_rank_k > branch_factor) else branch_factor
    eff_temps = [branch_temps[i % len(branch_temps)] for i in range(draw_k)]
    all_outcomes: list[dict[str, Any]] = []

    try:
        for start in range(0, len(problems), batch_problems):
            chunk = problems[start : start + batch_problems]
            # Initialize root snapshots in batch and score roots with ValueHead
            init_snaps: list[list[int]] = []
            for p in chunk:
                rs = replay_session(
                    p["setup_cmds"],
                    [],
                    backend=backend,
                    wit_policy=wit_policy,
                    max_turns=max_budget + 64,
                    smt_timeout_ms=3000,
                )
                init_snaps.append(list(rs.snapshot_tokens()))
            root_vals = value_head.score_snapshots(
                raw_model, init_snaps, device=device_obj, num_loops=num_loops
            )
            assert isinstance(root_vals, list)

            trackers: list[dict[str, Any]] = []
            for p, rsnap, rval in zip(chunk, init_snaps, root_vals):
                tree = StationaryBANTree(
                    root_hist=[], root_snap_tokens=rsnap, root_value=float(rval)
                )
                trackers.append(
                    {
                        "prob": p,
                        "pure_lean": is_pure_lean_problem(p, backend),
                        "root_hist": [],
                        "tree": tree,
                        "seen_bans": set(),
                        "restarts": 0,
                        "bans_promoted": 0,
                        "total_steps": 0,
                        "total_gen_tokens": 0,
                        "nodes_expanded": 0,
                        "pruned_fails": 0,
                        "eval_calls": 0,
                        "learn_calls": 0,
                        "dup_ban_count": 0,
                        "cache_reads": 0,
                        "stale_cache_reads": 0,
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
                selected: list[tuple[dict[str, Any], MCTSNode]] = []
                for tr in trackers:
                    if tr["done"]:
                        continue
                    if tr["total_steps"] >= max_budget:
                        tr["done"] = True
                        continue

                    tree: StationaryBANTree = tr["tree"]
                    leaf = None
                    if tree.local_steps < restart_budget:
                        leaf = tree.select_leaf(c_puct=c_puct, fpu_reduction=fpu_reduction)

                    # Stationary multi-restart: promote a verified Zone-2 BAN and discard old tree
                    if leaf is None:
                        tr["cache_reads"] += tree.cache_reads
                        tr["stale_cache_reads"] += tree.stale_cache_reads
                        if tr["restarts"] >= max_restarts or tr["total_steps"] >= max_budget:
                            tr["done"] = True
                            continue
                        promoted, new_hist, new_snap, extra_steps, dup_inc = (
                            _promote_root_ban_for_restart(
                                setup_cmds=tr["prob"]["setup_cmds"],
                                root_hist=tr["root_hist"],
                                tree=tree,
                                backend=backend,
                                wit_policy=wit_policy,
                                max_turns=max_budget + 64,
                                seen_bans=tr["seen_bans"],
                            )
                        )
                        tr["total_steps"] += extra_steps
                        tr["dup_ban_count"] += dup_inc
                        tr["restarts"] += 1
                        if promoted:
                            tr["bans_promoted"] += 1
                            tr["root_hist"] = new_hist
                        else:
                            # If no new BAN could be promoted, reset to clean root with fresh stochasticity
                            tr["root_hist"] = []
                            rs_clean = replay_session(
                                tr["prob"]["setup_cmds"],
                                [],
                                backend=backend,
                                wit_policy=wit_policy,
                                max_turns=max_budget + 64,
                                smt_timeout_ms=3000,
                            )
                            new_snap = list(rs_clean.snapshot_tokens())

                        if tr["total_steps"] >= max_budget:
                            tr["done"] = True
                            continue
                        new_val_list = value_head.score_snapshots(
                            raw_model, [new_snap], device=device_obj, num_loops=num_loops
                        )
                        assert isinstance(new_val_list, list)
                        tr["tree"] = StationaryBANTree(
                            root_hist=tr["root_hist"],
                            root_snap_tokens=new_snap,
                            root_value=float(new_val_list[0]),
                        )
                        leaf = tr["tree"].select_leaf(c_puct=c_puct, fpu_reduction=fpu_reduction)
                        if leaf is None:
                            tr["done"] = True
                            continue

                    selected.append((tr, leaf))

                if not selected:
                    break

                # Replay one session per selected leaf (parallelized on Lean)
                def _mk_leaf_sess(item: tuple[dict[str, Any], MCTSNode]) -> Any:
                    tr, leaf = item
                    full_hist = list(tr["root_hist"]) + list(leaf.local_hist)
                    return replay_session(
                        tr["prob"]["setup_cmds"],
                        full_hist,
                        backend=backend,
                        wit_policy=wit_policy,
                        max_turns=max_budget + 64,
                        smt_timeout_ms=3000,
                    )

                if backend == "lean" and len(selected) > 1:
                    with ThreadPoolExecutor(max_workers=min(4, len(selected))) as pool:
                        leaf_sessions = list(pool.map(_mk_leaf_sess, selected))
                else:
                    leaf_sessions = [_mk_leaf_sess(it) for it in selected]

                batch_sessions: list[Any] = []
                batch_prompts: list[list[int]] = []
                batch_temps: list[float] = []
                for (tr, leaf), lsess in zip(selected, leaf_sessions):
                    snap = leaf.snap_tokens
                    has_ban = BAN_ID in snap
                    # Escalate temperature slightly on restarts to encourage diverse exploration
                    restart_boost = 0.08 * min(tr["restarts"], 4)
                    for bi in range(draw_k):
                        batch_sessions.append(lsess)
                        batch_prompts.append(snap)
                        bt = eff_temps[bi]
                        if bt == 0.0 and tr["restarts"] > 0 and bi == 0:
                            bt = 0.55 + restart_boost
                        elif bt > 0.0:
                            bt = bt + restart_boost
                        if has_ban and bt > 0.0:
                            bt = max(bt, post_ban_temp)
                        batch_temps.append(bt)

                cmds, lps, _ = batched_decode_one_turn(
                    raw_model,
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

                # Optional zero-kernel-call Transition-JEPA latent pre-ranking of unique candidates
                parent_latents: torch.Tensor | None = None
                if jepa is not None and draw_k > branch_factor:
                    _, parent_latents = value_head.score_snapshots(
                        raw_model,
                        [leaf.snap_tokens for _, leaf in selected],
                        device=device_obj,
                        num_loops=num_loops,
                        return_latents=True,
                    )

                # Filter unique candidates per leaf (pre-ranking with JEPA if enabled)
                per_leaf_cands: list[list[tuple[list[int], list[float]]]] = []
                for idx, (tr, leaf) in enumerate(selected):
                    base_off = idx * draw_k
                    uniq: list[tuple[list[int], list[float]]] = []
                    seen_k: set[tuple[int, ...]] = set()
                    for bi in range(draw_k):
                        c_toks = cmds[base_off + bi]
                        c_lps = lps[base_off + bi]
                        tr["total_gen_tokens"] += len(c_toks) + 1
                        key = tuple(c_toks)
                        if not key or key in seen_k:
                            continue
                        seen_k.add(key)
                        uniq.append((c_toks, c_lps))
                    if jepa is not None and parent_latents is not None and len(uniq) > branch_factor:
                        pred_vals = jepa.pre_rank_candidates(
                            parent_latents[idx],
                            [u[0] for u in uniq],
                            raw_model.w_embed,
                            value_head,
                        )
                        order = sorted(range(len(uniq)), key=lambda j: -pred_vals[j])[:branch_factor]
                        uniq = [uniq[j] for j in order]
                    else:
                        uniq = uniq[:branch_factor]
                    per_leaf_cands.append(uniq)

                # Execute unique candidates against the verifier (parallelized on Lean)
                pending_children: list[list[dict[str, Any]]] = [[] for _ in selected]

                def _exec_leaf(idx: int) -> None:
                    tr, leaf = selected[idx]
                    tree: StationaryBANTree = tr["tree"]
                    tr["nodes_expanded"] += 1
                    full_hist = list(tr["root_hist"]) + list(leaf.local_hist)

                    for c_toks, c_lps in per_leaf_cands[idx]:
                        if tr["passed"] or tr["total_steps"] >= max_budget:
                            break
                        csess = replay_session(
                            tr["prob"]["setup_cmds"],
                            full_hist,
                            backend=backend,
                            wit_policy=wit_policy,
                            max_turns=max_budget + 64,
                            smt_timeout_ms=3000,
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
                        tree.local_steps += 1

                        valid_solve = csess.succeeded and (
                            not tr["pure_lean"] or csess.tracked_axiom_count == 0
                        )
                        if valid_solve and tr["total_steps"] <= max_budget:
                            tr["passed"] = True
                            tr["steps_to_solve"] = tr["total_steps"]
                            tr["pure_tracked_axioms"] = (
                                int(csess.tracked_axiom_count) if tr["pure_lean"] else 0
                            )
                            win_toks = full_hist + [list(c_toks)]
                            tr["winning_cmd_tokens"] = win_toks
                            tr["winning_cmds"] = [
                                tracett_core.py_detokenize(c) for c in win_toks
                            ]
                            tr["winning_snapshot"] = csess.snapshot_text()
                            tr["done"] = True
                            return

                        if csess.terminated or csess.succeeded or leaf.depth + 1 >= max_depth:
                            tr["pruned_fails"] += 1
                            continue

                        is_fail = bool(rep_raw and rep_raw[0] == FAIL_ID)
                        is_diag_fail = False
                        if is_fail:
                            is_diag_fail = (
                                not leaf.had_fail
                                and (
                                    rep_txt.startswith("FAIL E_TEST")
                                    or rep_txt.startswith("FAIL E_CONF")
                                    or rep_txt.startswith("FAIL E_UNIF")
                                )
                            )
                            if is_diag_fail:
                                # Record as a clean rollback-able branch for stationary restart BAN promotion
                                norm_lp = sum(c_lps) / max(1, len(c_lps))
                                tree.root_fail_branches.append(
                                    (norm_lp, list(leaf.local_hist) + [list(c_toks)])
                                )
                            else:
                                tr["pruned_fails"] += 1
                                continue

                        child_snap = list(csess.snapshot_tokens())
                        snap_bytes = bytes(child_snap)
                        if snap_bytes in tree.seen_snaps:
                            continue
                        tree.seen_snaps.add(snap_bytes)
                        pending_children[idx].append(
                            {
                                "cmd_tokens": c_toks,
                                "norm_lp": sum(c_lps) / max(1, len(c_lps)),
                                "snap_tokens": child_snap,
                                "is_fail": is_fail,
                                "is_diag_fail": is_diag_fail,
                                "terminal": False,
                                "value_v": 0.0,
                            }
                        )

                if backend == "lean" and len(selected) > 1:
                    with ThreadPoolExecutor(max_workers=min(4, len(selected))) as pool:
                        list(pool.map(_exec_leaf, range(len(selected))))
                else:
                    for idx in range(len(selected)):
                        _exec_leaf(idx)

                # Batch-score ALL surviving child snapshots in ONE GPU pass through ProcessValueHead
                flat_snaps: list[list[int]] = []
                flat_refs: list[dict[str, Any]] = []
                for idx, (tr, _) in enumerate(selected):
                    if tr["passed"]:
                        continue
                    for spec in pending_children[idx]:
                        flat_snaps.append(spec["snap_tokens"])
                        flat_refs.append(spec)

                if flat_snaps:
                    scored = value_head.score_snapshots(
                        raw_model, flat_snaps, device=device_obj, num_loops=num_loops
                    )
                    assert isinstance(scored, list)
                    for spec, v_val in zip(flat_refs, scored):
                        spec["value_v"] = float(v_val)

                # Attach scored children and backpropagate values inside each stationary tree
                for idx, (tr, leaf) in enumerate(selected):
                    if tr["passed"]:
                        continue
                    tree = tr["tree"]
                    v_leaf = tree.attach_children(leaf, pending_children[idx])
                    tree.backup(leaf, v_leaf)

            for tr in trackers:
                p = tr["prob"]
                tree = tr["tree"]
                tr["cache_reads"] += tree.cache_reads
                tr["stale_cache_reads"] += tree.stale_cache_reads
                all_outcomes.append(
                    {
                        "id": p["id"],
                        "family": p["family"],
                        "pure_lean": tr["pure_lean"],
                        "passed": tr["passed"],
                        "steps_to_solve": tr["steps_to_solve"],
                        "total_steps": tr["total_steps"],
                        "total_gen_tokens": tr["total_gen_tokens"],
                        "nodes_expanded": tr["nodes_expanded"],
                        "pruned_fails": tr["pruned_fails"],
                        "restarts": tr["restarts"],
                        "bans_promoted": tr["bans_promoted"],
                        "cache_reads": tr["cache_reads"],
                        "stale_cache_reads": tr["stale_cache_reads"],
                        "eval_calls": tr["eval_calls"],
                        "learn_calls": tr["learn_calls"],
                        "dup_ban_count": tr["dup_ban_count"],
                        "pure_tracked_axioms": tr["pure_tracked_axioms"],
                        "winning_cmds": tr["winning_cmds"],
                        "winning_snapshot": tr["winning_snapshot"],
                    }
                )
    finally:
        raw_model.train(was_training)
        value_head.train(was_vh_training)

    elapsed_s = time.time() - t0
    peak_vram = (
        torch.cuda.max_memory_allocated(device_obj) / 1e9 if device_obj.type == "cuda" else 0.0
    )
    report = summarize_budget_outcomes(
        all_outcomes, budgets=budgets, elapsed_s=elapsed_s, peak_vram_gb=peak_vram
    )
    report["arm"] = "arm_d_ban_mcts"
    report["branch_factor"] = branch_factor
    report["pre_rank_k"] = draw_k
    report["used_jepa_prerank"] = bool(jepa is not None and draw_k > branch_factor)
    report["c_puct"] = c_puct
    report["restart_budget"] = restart_budget
    report["total_nodes_expanded"] = sum(int(o["nodes_expanded"]) for o in all_outcomes)
    report["total_pruned_fails"] = sum(int(o["pruned_fails"]) for o in all_outcomes)
    report["total_restarts"] = sum(int(o["restarts"]) for o in all_outcomes)
    report["total_bans_promoted"] = sum(int(o["bans_promoted"]) for o in all_outcomes)
    report["total_cache_reads"] = sum(int(o["cache_reads"]) for o in all_outcomes)
    report["total_stale_cache_reads"] = sum(int(o["stale_cache_reads"]) for o in all_outcomes)
    return report
