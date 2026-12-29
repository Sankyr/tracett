"""CPU unit tests for Milestone 5 Phase 5.4: Track-B Sign-Aware GRPO, oracle gating,
3-rung Track-B curriculum, on-policy log-prob parity on Lean 4, and the 30-theorem
Lean 4 `Init.Core`/`Init.Data` transfer benchmark.
"""

from __future__ import annotations

from pathlib import Path
import random

import torch
import tracett_core

from tracett_lm.train.curricula import (
    TB_RUNG1_TEMPLATES,
    TB_RUNG2_TEMPLATES,
    TB_RUNG3_TEMPLATES,
    TrackBGradualOODCurriculum,
    sample_tb_rung1_problem,
    sample_tb_rung2_problem,
    sample_tb_rung3_problem,
)
from tracett_lm.train.grpo import (
    compute_turn_policy_logprobs,
    train_grpo,
)
from tracett_lm.train.rollouts import (
    EpisodeRollout,
    collect_batched_rollouts,
    compute_episode_reward,
)
from tracett_lm.eval.benchmarks.lean_transfer import (
    LEAN_INIT_TRANSFER_BENCHMARK,
    verify_lean_transfer_benchmark,
)
from tracett_lm.model import ModelConfig, TraceTTLM


def test_lean_init_transfer_30_theorems_verify() -> None:
    counts = verify_lean_transfer_benchmark()
    assert sum(counts.values()) == 30
    assert counts == {
        "Init.Core.Prop": 10,
        "Init.Data.Nat": 8,
        "Init.Data.List": 8,
        "StateSpace.Inv": 4,
    }


def test_track_b_domain_aware_oracle_gating() -> None:
    def _mk_ep(family: str, tracked: int, succeeded: bool = True) -> EpisodeRollout:
        return EpisodeRollout(
            problem_id="p0",
            family=family,
            turns=[],
            succeeded=succeeded,
            terminated=True,
            had_fail=False,
            had_back=False,
            back_count=0,
            recovery_back_count=0,
            unforced_back_count=0,
            recovered_after_back=False,
            e_term_count=0,
            dup_ban_count=0,
            peak_prompt_tokens=100,
            tracked_axiom_count=tracked,
        )

    # Pure Lean kernel solve on nat_induction earns full reward (>= 1.0)
    r_nat_clean = compute_episode_reward(_mk_ep("nat_induction", tracked=0), backend="lean")
    # O_SMT shortcut on nat_induction is heavily penalized
    r_nat_smt = compute_episode_reward(_mk_ep("nat_induction", tracked=1), backend="lean")
    assert r_nat_clean >= 1.0
    assert r_nat_smt <= 0.15
    assert r_nat_clean > r_nat_smt + 0.8

    # Reachability invariants allow O_SMT freely on inductive step obligations
    r_reach_smt = compute_episode_reward(_mk_ep("reach_invariants", tracked=1), backend="lean")
    r_r1_reach = compute_episode_reward(_mk_ep("tb_r1_reach_guarded_clamp", tracked=1), backend="lean")
    assert r_reach_smt >= 1.0
    assert r_r1_reach >= 1.0

    # Track A keeps zero O_SMT penalty
    r_ta_smt = compute_episode_reward(_mk_ep("unary_bithack", tracked=1), backend="track_a")
    assert r_ta_smt >= 1.0


def test_track_b_curriculum_templates_valid_and_disjoint() -> None:
    rng = random.Random(54)
    # Every Rung 1, 2, 3 template must elaborate cleanly in Lean 4
    for idx, tpl in enumerate(TB_RUNG1_TEMPLATES):
        p = sample_tb_rung1_problem(rng, idx, tpl)
        sess = tracett_core.Session(backend="lean", max_turns=32)
        for c in p["setup_cmds"]:
            assert not sess.step_str(c).startswith("FAIL"), f"{tpl}: {c}"
    for idx, tpl in enumerate(TB_RUNG2_TEMPLATES):
        p = sample_tb_rung2_problem(rng, idx, tpl)
        sess = tracett_core.Session(backend="lean", max_turns=32)
        for c in p["setup_cmds"]:
            assert not sess.step_str(c).startswith("FAIL"), f"{tpl}: {c}"
    for idx, tpl in enumerate(TB_RUNG3_TEMPLATES):
        p = sample_tb_rung3_problem(rng, idx, tpl)
        sess = tracett_core.Session(backend="lean", max_turns=32)
        for c in p["setup_cmds"]:
            assert not sess.step_str(c).startswith("FAIL"), f"{tpl}: {c}"

    # Curriculum excludes all 30 Lean Init transfer benchmark theorems automatically
    transfer_keys = {"\n".join(r["setup_cmds"]) for r in LEAN_INIT_TRANSFER_BENCHMARK}
    cur = TrackBGradualOODCurriculum(seed=101)
    batch = cur.sample_batch(40)
    assert len(batch) == 40
    for prob in batch:
        assert "\n".join(prob["setup_cmds"]) not in transfer_keys


def test_track_b_lean_on_policy_logprob_parity_mixed_temp_and_post_ban() -> None:
    """Verify exact on-policy log-prob parity (max_diff < 1e-4) on Lean 4 + latest_1 + mixed-T + post-BAN."""
    torch.manual_seed(7)
    cfg = ModelConfig.preset("tiny_test")
    cfg.use_mudd = False
    cfg.use_xsa = False
    model = TraceTTLM(cfg)
    model.eval()

    # Pre-seed a BAN tombstone via forced_prefix_cmds so post_ban_temperature triggers immediately!
    prob = {
        "id": "parity_tb_0",
        "family": "nat_induction",
        "setup_cmds": [
            "LEARN L0 : (-> Nat Nat) := (lam Nat (add ^0 N0))",
            "GOAL ?0 : (pi Nat (Eq _ (L0 ^0) ^0))",
        ],
        "forced_prefix_cmds": ["INTRO", "IND $0", "TRY ?2 := refl", "RW $2", "BACK ?1"],
    }
    groups = collect_batched_rollouts(
        model,
        [prob],
        group_size=4,
        device="cpu",
        max_turns=3,
        max_cmd_tokens=32,
        rollout_temperatures=[0.9, 1.25],
        post_ban_temperature=1.3,
        top_p=1.0,
        use_mask=True,
        backend="lean",
        wit_policy="latest_1",
        seed=42,
    )
    max_diff = 0.0
    checked_turns = 0
    saw_post_ban_temp = False
    with torch.inference_mode():
        for ep in groups[0]:
            for turn in ep.turns:
                if abs(turn.temperature - 1.3) < 1e-6:
                    saw_post_ban_temp = True
                recomputed = compute_turn_policy_logprobs(
                    model,
                    turn,
                    device=torch.device("cpu"),
                    temperature=None,
                    amp_dtype=torch.float32,
                    use_amp=False,
                )
                assert isinstance(recomputed, torch.Tensor)
                old_t = torch.tensor(turn.old_logprobs[: len(turn.cmd_tokens)], dtype=torch.float32)
                diff = float((recomputed - old_t).abs().max().item())
                max_diff = max(max_diff, diff)
                checked_turns += 1

    assert checked_turns >= 4
    assert saw_post_ban_temp, "Expected post_ban_temperature=1.3 to trigger after BAN"
    assert max_diff < 1e-4, f"On-policy logprob mismatch on Lean backend: max_diff={max_diff}"


def test_track_b_train_grpo_smoke_cpu(tmp_path: Path) -> None:
    torch.manual_seed(11)
    cfg = ModelConfig.preset("tiny_test")
    cfg.use_mudd = False
    cfg.use_xsa = False
    model = TraceTTLM(cfg)
    out_ckpt = tmp_path / "grpo_tb_smoke.pt"
    summary = train_grpo(
        model,
        num_steps=2,
        problems_per_step=2,
        group_size=2,
        max_turns=3,
        max_cmd_tokens=24,
        rollout_temperatures=[0.9, 1.25],
        post_ban_temperature=1.3,
        rollback_mode="sign_aware",
        curriculum_mode="track_b_ood",
        backend="lean",
        wit_policy="latest_1",
        checkpoint_out=out_ckpt,
        device="cpu",
        seed=42,
    )
    assert summary["backend"] == "lean"
    assert summary["wit_policy"] == "latest_1"
    assert out_ckpt.exists()
    ckpt = torch.load(out_ckpt, map_location="cpu", weights_only=False)
    assert ckpt["backend"] == "lean"
    assert ckpt["wit_policy"] == "latest_1"
