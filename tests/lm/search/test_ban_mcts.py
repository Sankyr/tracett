"""Deterministic CPU unit tests for Arm D (Stationary Multi-Restart BAN-PUCT)."""

from __future__ import annotations

import torch

from tracett_lm.eval.benchmarks.lean_transfer import LEAN_EXTENDED_TRANSFER_BENCHMARK
from tracett_lm.eval.benchmarks.souper import SOUPER_TRANSFER_BENCHMARK
from tracett_lm.model import (
    ActionConditionedJEPA,
    JEPAConfig,
    ModelConfig,
    ProcessValueHead,
    TraceTTLM,
    ValueHeadConfig,
)
from tracett_lm.search import StationaryBANTree, run_arm_d_ban_mcts


def test_stationary_ban_tree_detects_stale_zone2_cache_reads() -> None:
    """Verify StationaryBANTree enforces exact root_snap_id parity and flags any stale node."""
    tree = StationaryBANTree(root_hist=[], root_snap_tokens=[1, 2, 3], root_value=0.5)
    leaf = tree.select_leaf()
    assert leaf is tree.root
    v = tree.attach_children(
        leaf,
        [
            {
                "cmd_tokens": [10, 11],
                "norm_lp": -0.2,
                "snap_tokens": [1, 2, 3, 10],
                "is_fail": False,
                "is_diag_fail": False,
                "terminal": False,
                "value_v": 0.8,
            },
            {
                "cmd_tokens": [12, 13],
                "norm_lp": -1.5,
                "snap_tokens": [1, 2, 3, 12],
                "is_fail": False,
                "is_diag_fail": False,
                "terminal": False,
                "value_v": 0.2,
            },
        ],
    )
    assert v == 0.8
    tree.backup(leaf, v)
    assert tree.stale_cache_reads == 0
    assert tree.cache_reads > 0

    # Normal PUCT selection picks high-prior unvisited child first with 0 stale reads
    nxt = tree.select_leaf()
    assert nxt is not None and nxt.cmd_tokens == [10, 11]
    assert tree.stale_cache_reads == 0

    # Injecting a stale Zone-2 root_snap_id MUST be caught immediately by stationarity audit
    tree.root.children[0].root_snap_id = b"stale_zone2_snapshot"
    _ = tree.select_leaf()
    assert tree.stale_cache_reads >= 1


def test_arm_d_ban_mcts_track_a_and_lean_zero_stale_reads_and_jepa_prerank_cpu() -> None:
    """Smoke-test Arm D on Track A and Lean 4 verifying zero stale Zone-2 reads & SearchReport schema."""
    torch.manual_seed(77)
    cfg = ModelConfig.preset("tiny_test")
    cfg.use_mudd = False
    cfg.use_xsa = False
    model = TraceTTLM(cfg)
    vh = ProcessValueHead(ValueHeadConfig(d_model=cfg.d_model, adapter_hidden=32))
    jepa = ActionConditionedJEPA(JEPAConfig(d_model=cfg.d_model, predictor_hidden=32))

    # 1. Track A with forced restarts (restart_budget=4, max_budget=12) + JEPA pre-ranking
    prob_a = SOUPER_TRANSFER_BENCHMARK[0]
    rep_a = run_arm_d_ban_mcts(
        model,
        vh,
        [prob_a],
        backend="track_a",
        jepa=jepa,
        wit_policy="latest_1",
        budgets=(6, 12),
        branch_factor=2,
        pre_rank_k=3,
        restart_budget=4,
        max_restarts=4,
        max_depth=6,
        max_cmd_tokens=24,
        batch_problems=1,
        device="cpu",
        seed=42,
    )
    assert rep_a["arm"] == "arm_d_ban_mcts"
    assert rep_a["used_jepa_prerank"] is True
    assert rep_a["total_stale_cache_reads"] == 0
    assert rep_a["total_cache_reads"] > 0
    assert rep_a["total_restarts"] >= 1
    assert "6" in rep_a["at_budget"] and "12" in rep_a["at_budget"]

    # 2. Track B Lean 4 pure theorem (zero stale reads, strict 0-axiom accounting)
    prob_b = next(r for r in LEAN_EXTENDED_TRANSFER_BENCHMARK if r["id"] == "Init.Data.Nat.zero_add")
    rep_b = run_arm_d_ban_mcts(
        model,
        vh,
        [prob_b],
        backend="lean",
        jepa=None,
        wit_policy="latest_1",
        budgets=(6, 12),
        branch_factor=2,
        restart_budget=4,
        max_restarts=3,
        max_depth=6,
        max_cmd_tokens=24,
        batch_problems=1,
        device="cpu",
        seed=42,
    )
    assert rep_b["arm"] == "arm_d_ban_mcts"
    assert rep_b["used_jepa_prerank"] is False
    assert rep_b["total_stale_cache_reads"] == 0
    assert rep_b["pure_tracked_axioms"] == 0
    assert len(rep_b["problem_outcomes"]) == 1
