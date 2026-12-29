"""CPU unit tests for Phase 6.2 test-time compute scaling & verifier-guided search (Arms A, B, C)."""

from __future__ import annotations

import torch

from tracett_lm.model import ModelConfig, TraceTTLM
from tracett_lm.search import (
    _is_pure_lean_problem,
    run_arm_a_best_of_n,
    run_arm_b_ban_escalation,
    run_arm_c_bfs_tree,
)


def _tiny_plain_model() -> TraceTTLM:
    torch.manual_seed(62)
    cfg = ModelConfig.preset("tiny_test")
    cfg.use_mudd = False
    cfg.use_xsa = False
    return TraceTTLM(cfg)


def test_search_arms_a_b_c_track_a_cpu() -> None:
    model = _tiny_plain_model()
    probs = [
        {
            "id": "ta_smoke_0",
            "family": "unary_bithack",
            "setup_cmds": [
                "LEARN L0 : (-> BV8 BV8) := (lam BV8 (add ^0 (bv BV8 N0)))",
                "GOAL ?0 : (sig (Code BV8 BV8) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N3)))",
            ],
        },
        {
            "id": "ta_smoke_1",
            "family": "unary_bithack",
            "setup_cmds": [
                "LEARN L0 : (-> BV8 BV8) := (lam BV8 (band ^0 (bv BV8 <FF>)))",
                "GOAL ?0 : (sig (Code BV8 BV8) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N3)))",
            ],
        },
    ]

    rep_a = run_arm_a_best_of_n(
        model,
        probs,
        backend="track_a",
        wit_policy="latest_1",
        k_ladder=(1, 2),
        budgets=(4, 8),
        max_turns=3,
        max_cmd_tokens=20,
        batch_episodes=4,
        stop_at_budget=True,
        device="cpu",
        seed=42,
    )
    assert rep_a["arm"] == "best_of_n"
    assert rep_a["num_problems"] == 2
    assert set(rep_a["at_k"].keys()) == {"1", "2"}
    assert set(rep_a["at_budget"].keys()) == {"4", "8"}
    for key in ("eval_any_rate", "learn_any_rate", "total_dup_ban_count", "problems_per_sec", "peak_vram_gb"):
        assert key in rep_a
    for o in rep_a["problem_outcomes"]:
        assert "winning_cmd_tokens" in o and "winning_cmds" in o

    rep_b = run_arm_b_ban_escalation(
        model,
        probs,
        backend="track_a",
        wit_policy="latest_1",
        budgets=(4, 8),
        attempt_turns=3,
        max_cmd_tokens=20,
        batch_problems=2,
        device="cpu",
        seed=42,
    )
    assert rep_b["arm"] == "ban_escalation"
    assert rep_b["num_problems"] == 2
    for key in ("eval_any_rate", "learn_any_rate", "total_dup_ban_count", "problems_per_sec", "peak_vram_gb"):
        assert key in rep_b
    for o in rep_b["problem_outcomes"]:
        assert o["total_steps"] <= 10  # <= max_budget + at most 1 escalation BACK
        assert "winning_cmd_tokens" in o and "winning_cmds" in o

    rep_c = run_arm_c_bfs_tree(
        model,
        probs,
        backend="track_a",
        wit_policy="latest_1",
        budgets=(4, 8),
        branch_factor=2,
        max_depth=4,
        max_cmd_tokens=20,
        batch_problems=2,
        device="cpu",
        seed=42,
    )
    assert rep_c["arm"] == "bfs_tree"
    assert rep_c["num_problems"] == 2
    for key in ("eval_any_rate", "learn_any_rate", "total_dup_ban_count", "problems_per_sec", "peak_vram_gb"):
        assert key in rep_c
    assert all(o["total_steps"] <= 8 for o in rep_c["problem_outcomes"])
    for o in rep_c["problem_outcomes"]:
        assert "winning_cmd_tokens" in o and "winning_cmds" in o


def test_pure_lean_problem_classification() -> None:
    assert _is_pure_lean_problem({"family": "Init.Data.Nat"}, "lean") is True
    assert _is_pure_lean_problem({"family": "Init.Core.Prop"}, "lean") is True
    assert _is_pure_lean_problem({"family": "Init.Data.Int"}, "lean") is True
    assert _is_pure_lean_problem({"family": "miniF2F.Algebra"}, "lean") is False
    assert _is_pure_lean_problem({"family": "StateSpace.Inv"}, "lean") is False
    assert _is_pure_lean_problem({"family": "reach_invariants"}, "lean") is False
    assert _is_pure_lean_problem({"family": "Init.Data.Nat"}, "track_a") is False


def test_search_arms_a_b_c_lean_cpu() -> None:
    model = _tiny_plain_model()
    probs = [
        {
            "id": "tb_smoke_0",
            "family": "Init.Data.Nat",
            "setup_cmds": ["GOAL ?0 : (pi Nat (Eq _ (add N0 ^0) ^0))"],
        },
        {
            "id": "tb_smoke_1",
            "family": "Init.Core.Prop",
            "setup_cmds": ["GOAL ?0 : (pi Prop (pi Prop (-> (Or ^1 ^0) (Or ^0 ^1))))"],
        },
    ]

    rep_a = run_arm_a_best_of_n(
        model,
        probs,
        backend="lean",
        wit_policy="latest_1",
        k_ladder=(1, 2),
        budgets=(4, 8),
        max_turns=3,
        max_cmd_tokens=20,
        batch_episodes=4,
        device="cpu",
        seed=42,
    )
    assert rep_a["num_problems"] == 2
    assert rep_a["pure_tracked_axioms"] == 0

    rep_b = run_arm_b_ban_escalation(
        model,
        probs,
        backend="lean",
        wit_policy="latest_1",
        budgets=(4, 8),
        attempt_turns=3,
        max_cmd_tokens=20,
        batch_problems=2,
        device="cpu",
        seed=42,
    )
    assert rep_b["num_problems"] == 2
    assert rep_b["pure_tracked_axioms"] == 0

    rep_c = run_arm_c_bfs_tree(
        model,
        probs,
        backend="lean",
        wit_policy="latest_1",
        budgets=(4, 8),
        branch_factor=2,
        max_depth=4,
        max_cmd_tokens=20,
        batch_problems=2,
        device="cpu",
        seed=42,
    )
    assert rep_c["num_problems"] == 2
    assert rep_c["pure_tracked_axioms"] == 0
