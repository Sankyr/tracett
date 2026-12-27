"""CPU unit tests for Milestone 4: Sign-Aware Rollback GRPO, AZR Curriculum & Ablations."""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
import random

import pytest
import torch
import tracett_core

from tracett_lm.ablations import (
    evaluate_policy_batched,
    run_ablation_3zone_vs_flat,
    run_ablation_grpo_sign_vs_naive,
    run_ablation_wit,
    summarize_groups,
)
from tracett_lm.grpo import (
    AZRCurriculum,
    ActionRole,
    EpisodeRollout,
    TurnRecord,
    _EpisodeTracker,
    _propose_hard_hex_problem,
    collect_batched_rollouts,
    compute_episode_reward,
    compute_turn_policy_logprobs,
    compute_turn_weight,
    grpo_update_step,
    strip_wit_from_tokens,
    train_grpo,
)
from tracett_lm.model import ModelConfig, TraceTTLM


def _make_tiny_model(seed: int = 7) -> TraceTTLM:
    torch.manual_seed(seed)
    return TraceTTLM(ModelConfig.preset("tiny_test"))


def _sample_simple_problems(n: int = 2) -> list[dict]:
    rng = random.Random(123)
    return [_propose_hard_hex_problem(rng, i) for i in range(n)]


# ============================================================================
# 1. Sign-aware vs. naive rollback credit assignment truth table
# ============================================================================


def test_compute_turn_weight_sign_aware_truth_table() -> None:
    # Advantage > 0: reinforce SURVIVING, DIAGNOSTIC, RECOVERY_BACK; mask out mistakes/unforced
    assert compute_turn_weight(ActionRole.SURVIVING, +1.2, "sign_aware") == 1.0
    assert compute_turn_weight(ActionRole.DIAGNOSTIC, +1.2, "sign_aware") == 1.0
    assert compute_turn_weight(ActionRole.RECOVERY_BACK, +1.2, "sign_aware") == 1.0
    assert compute_turn_weight(ActionRole.ROLLED_BACK_ATTEMPT, +1.2, "sign_aware") == 0.0
    assert compute_turn_weight(ActionRole.UNFORCED_BACK, +1.2, "sign_aware") == 0.0
    assert compute_turn_weight(ActionRole.FAILING_TAIL, +1.2, "sign_aware") == 0.0

    # Advantage < 0: suppress ROLLED_BACK_ATTEMPT, UNFORCED_BACK, FAILING_TAIL, SURVIVING;
    # NEVER suppress RECOVERY_BACK or DIAGNOSTIC!
    assert compute_turn_weight(ActionRole.ROLLED_BACK_ATTEMPT, -0.8, "sign_aware") == 1.0
    assert compute_turn_weight(ActionRole.UNFORCED_BACK, -0.8, "sign_aware") == 1.0
    assert compute_turn_weight(ActionRole.FAILING_TAIL, -0.8, "sign_aware") == 1.0
    assert compute_turn_weight(ActionRole.SURVIVING, -0.8, "sign_aware") == 1.0
    assert compute_turn_weight(ActionRole.RECOVERY_BACK, -0.8, "sign_aware") == 0.0
    assert compute_turn_weight(ActionRole.DIAGNOSTIC, -0.8, "sign_aware") == 0.0

    # Advantage == 0: always 0
    for role in ActionRole:
        assert compute_turn_weight(role, 0.0, "sign_aware") == 0.0
        assert compute_turn_weight(role, 0.0, "naive") == 0.0


def test_compute_turn_weight_naive_mode() -> None:
    for role in ActionRole:
        assert compute_turn_weight(role, +1.0, "naive") == 1.0
        assert compute_turn_weight(role, -1.0, "naive") == 1.0

    with pytest.raises(ValueError):
        compute_turn_weight(ActionRole.SURVIVING, 1.0, "bogus")


# ============================================================================
# 2. WIT stripping preserves surrounding structure
# ============================================================================


def test_strip_wit_from_tokens() -> None:
    text = "BAN @0 := (bv BV8 N5) FAIL E_TEST WIT [ (bv BV8 N1) (bv BV8 N2) ]\nOK\n"
    toks = list(tracett_core.py_tokenize(text))
    stripped = strip_wit_from_tokens(toks)
    decoded = tracett_core.py_detokenize(stripped)
    assert "WIT" not in decoded
    assert "BAN @0" in decoded
    assert "FAIL E_TEST" in decoded
    assert "OK" in decoded


# ============================================================================
# 3. _EpisodeTracker mirrors Zone-3 stack & relabels BACK roles accurately
# ============================================================================


def test_episode_tracker_recovery_vs_unforced_back() -> None:
    sess = tracett_core.Session()
    assert sess.step_str("LEARN L0 : (-> BV8 BV8) := (lam BV8 (add ^0 (bv BV8 N3)))") == "OK"
    assert (
        sess.step_str("GOAL ?0 : (sig (Code BV8 BV8) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N2)))")
        == "OK"
    )
    tracker = _EpisodeTracker(
        problem_id="unit_back",
        family="unary_bithack",
        session=sess,
        flat_history=list(sess.snapshot_tokens()),
    )

    def _run(cmd_str: str) -> None:
        prompt = tracker.get_prompt_tokens()
        cmd_toks = list(tracett_core.py_tokenize(cmd_str))
        tracker.record_turn(
            prompt_tokens=prompt,
            cmd_prefix=cmd_toks,
            old_logprobs=[-0.5] * (len(cmd_toks) + 1),
            packed_masks=[None] * (len(cmd_toks) + 1),
            emitted_nl=True,
            max_turns=20,
        )

    # 1. Wrong proposal + O_FUZZ FAIL E_TEST + BACK @0 -> RECOVERY_BACK & ROLLED_BACK_ATTEMPT
    _run("STEP @0 : (Code BV8 BV8) := (c_op add (c_var N0) (c_const (bv BV8 N2)))")
    _run("CALL _ := O_FUZZ (Eqv BV8 BV8 (run @0) L0)")
    _run("BACK @0")
    assert tracker.turns[0].role == ActionRole.ROLLED_BACK_ATTEMPT
    assert tracker.turns[1].role == ActionRole.DIAGNOSTIC
    assert tracker.turns[2].role == ActionRole.RECOVERY_BACK

    # 2. Correct proposal + immediate UNFORCED BACK @0 (no FAIL!) -> UNFORCED_BACK
    _run("STEP @0 : (Code BV8 BV8) := (c_op add (c_var N0) (c_const (bv BV8 N3)))")
    _run("BACK @0")
    assert tracker.turns[3].role == ActionRole.ROLLED_BACK_ATTEMPT
    assert tracker.turns[4].role == ActionRole.UNFORCED_BACK

    # 3. Real fix + O_SMT + decide + QED -> SURVIVING
    _run("STEP @0 : (Code BV8 BV8) := (c_op add (c_var N0) (c_const (bv BV8 N3)))")
    _run("TRY ?0 := (pair @0 (pair ?1 ?2))")
    _run("CALL ?1 := O_SMT")
    _run("TRY ?2 := decide")
    _run("QED")

    ep = tracker.finalize(max_turns=20)
    assert ep.succeeded is True
    assert ep.had_back is True
    assert ep.recovered_after_back is True
    assert ep.recovery_back_count == 1
    assert ep.unforced_back_count == 1
    assert ep.dup_ban_count == 0
    assert tracker.turns[5].role == ActionRole.SURVIVING
    assert tracker.turns[-1].role == ActionRole.SURVIVING
    assert ep.reward > 1.0


def test_reward_shaping_clean_beats_recovered_and_penalizes_dup_ban() -> None:
    clean = EpisodeRollout(
        problem_id="p", family="f", turns=[TurnRecord([], [], [], [], ActionRole.SURVIVING, [], "")] * 5,
        succeeded=True, terminated=True, had_fail=False, had_back=False, back_count=0,
        recovery_back_count=0, unforced_back_count=0, recovered_after_back=False,
        e_term_count=0, dup_ban_count=0, peak_prompt_tokens=100, tracked_axiom_count=1,
    )
    recovered = EpisodeRollout(
        problem_id="p", family="f", turns=[TurnRecord([], [], [], [], ActionRole.SURVIVING, [], "")] * 10,
        succeeded=True, terminated=True, had_fail=True, had_back=True, back_count=1,
        recovery_back_count=1, unforced_back_count=0, recovered_after_back=True,
        e_term_count=0, dup_ban_count=0, peak_prompt_tokens=120, tracked_axiom_count=1,
    )
    fail_clean = EpisodeRollout(
        problem_id="p", family="f", turns=[], succeeded=False, terminated=False,
        had_fail=True, had_back=True, back_count=1, recovery_back_count=1,
        unforced_back_count=0, recovered_after_back=False, e_term_count=0,
        dup_ban_count=0, peak_prompt_tokens=100, tracked_axiom_count=0,
    )
    fail_loop = EpisodeRollout(
        problem_id="p", family="f", turns=[], succeeded=False, terminated=False,
        had_fail=True, had_back=True, back_count=3, recovery_back_count=2,
        unforced_back_count=1, recovered_after_back=False, e_term_count=0,
        dup_ban_count=2, peak_prompt_tokens=100, tracked_axiom_count=0,
    )
    assert compute_episode_reward(clean) > compute_episode_reward(recovered) >= 1.0
    assert compute_episode_reward(fail_clean) == 0.0
    assert compute_episode_reward(fail_loop) < compute_episode_reward(fail_clean)


# ============================================================================
# 4. Exact on-policy ratio check: batched KV-cached rollout == full forward
# ============================================================================


def test_batched_rollout_exact_on_policy_logprob_match() -> None:
    """Verify exp(new_lp - old_lp) == 1.000 before any gradient step (catches padding/mask bugs)."""
    model = _make_tiny_model(seed=11)
    probs = _sample_simple_problems(2)
    groups = collect_batched_rollouts(
        model,
        probs,
        group_size=2,
        device="cpu",
        max_turns=2,
        max_cmd_tokens=20,
        temperature=0.8,
        top_p=0.95,
        use_mask=True,
        seed=99,
    )
    assert len(groups) == 2
    assert all(len(g) == 2 for g in groups)

    checked_tokens = 0
    model.eval()
    with torch.inference_mode():
        for g in groups:
            for ep in g:
                for turn in ep.turns:
                    assert len(turn.cmd_tokens) == len(turn.old_logprobs) == len(turn.packed_masks)
                    if not turn.cmd_tokens:
                        continue
                    new_lp = compute_turn_policy_logprobs(
                        model,
                        turn,
                        device=torch.device("cpu"),
                        temperature=0.8,
                        amp_dtype=torch.float32,
                        use_amp=False,
                    )
                    old_lp = torch.tensor(turn.old_logprobs, dtype=torch.float32)
                    max_diff = float((new_lp - old_lp).abs().max().item())
                    assert max_diff < 1e-4, f"On-policy logprob mismatch: max_diff={max_diff}"
                    checked_tokens += len(turn.cmd_tokens)
    assert checked_tokens > 0


# ============================================================================
# 5. GRPO update step, train_grpo, AZR curriculum & ablations smoke tests
# ============================================================================


def test_azr_curriculum_disjoint_and_frontier_replay() -> None:
    rng = random.Random(5)
    p0 = _propose_hard_hex_problem(rng, 1)
    exclude = {"\n".join(p0["setup_cmds"])}
    cur = AZRCurriculum(seed=5, hard_prob=0.6, replay_prob=1.0, eval_exclude_keys=exclude)
    batch = cur.sample_batch(6)
    assert len(batch) == 6
    for p in batch:
        assert "\n".join(p["setup_cmds"]) not in exclude

    # Frontier replay accepts only 0 < pass_rate < 1
    ep_ok = EpisodeRollout("a", "f", [], True, True, False, False, 0, 0, 0, False, 0, 0, 10, 0)
    ep_no = EpisodeRollout("a", "f", [], False, False, False, False, 0, 0, 0, False, 0, 0, 10, 0)
    cur.update_frontier(batch[:3], [[ep_ok, ep_ok], [ep_ok, ep_no], [ep_no, ep_no]])
    assert len(cur.frontier_buffer) == 1
    assert cur.frontier_buffer[0]["setup_cmds"] == batch[1]["setup_cmds"]
    # With replay_prob=1.0, next sampled batch draws from frontier
    replayed = cur.sample_batch(2)
    assert all(r["setup_cmds"] == batch[1]["setup_cmds"] for r in replayed)


def test_grpo_update_and_train_smoke_cpu(tmp_path: Path) -> None:
    model = _make_tiny_model(seed=17)
    ckpt = tmp_path / "grpo_tiny.pt"
    summary = train_grpo(
        model,
        num_steps=2,
        problems_per_step=1,
        group_size=2,
        lr=1e-4,
        kl_beta=0.02,
        entropy_coef=0.005,
        ood_prob=0.5,
        max_turns=2,
        max_cmd_tokens=16,
        rollback_mode="sign_aware",
        checkpoint_out=ckpt,
        device="cpu",
        seed=17,
    )
    assert summary["num_steps"] == 2
    assert ckpt.exists()


def test_ablations_harness_smoke_cpu(tmp_path: Path) -> None:
    model = _make_tiny_model(seed=23)
    probs = _sample_simple_problems(2)

    # Save a tiny SFT checkpoint for ablation (d)
    sft_ckpt = tmp_path / "sft_tiny.pt"
    torch.save(
        {
            "model_config": dataclasses.asdict(model.config),
            "model_state_dict": model.state_dict(),
        },
        sft_ckpt,
    )

    r_3z = run_ablation_3zone_vs_flat(model, probs, k=1, temperature=0.0, device="cpu", seed=1)
    assert "three_zone" in r_3z and "flat_cot" in r_3z
    assert r_3z["three_zone"]["num_problems"] == 2

    r_wit = run_ablation_wit(model, probs, k=1, temperature=0.0, device="cpu", seed=1)
    assert "wit_enabled" in r_wit and "wit_stripped" in r_wit

    r_sign = run_ablation_grpo_sign_vs_naive(
        sft_ckpt,
        probs,
        tmp_path / "ablation_grpo",
        grpo_steps=1,
        problems_per_step=1,
        group_size=2,
        eval_k=1,
        eval_temp=0.0,
        device="cpu",
        seed=1,
    )
    assert set(r_sign.keys()) == {"sft_baseline", "sign_aware", "naive"}
