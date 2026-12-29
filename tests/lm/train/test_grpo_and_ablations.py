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

from tracett_lm.eval.metrics import (
    attach_wilson_cis,
    compare_outcomes_paired,
    mcnemar_exact,
    wilson_ci,
)
from tracett_lm.eval.runner import (
    build_disjoint_rung1_eval,
    build_forced_recovery_problems,
    evaluate_forced_recovery_condition,
    evaluate_policy_batched,
    run_ablation_3zone_vs_flat,
    run_ablation_grpo_sign_vs_naive,
    run_ablation_wit,
    slice_forced_recovery_depth,
    summarize_groups,
)
from tracett_lm.data.segmenter import strip_wit_from_tokens
from tracett_lm.tokens import BAN_ID, WIT_ID
from tracett_lm.train.curricula import (
    AZRCurriculum,
    GradualOODCurriculum,
    RUNG1_TEMPLATES,
    RUNG2_TEMPLATES,
    RUNG3_TEMPLATES,
    _propose_hard_hex_problem,
    sample_rung1_problem,
    sample_rung2_problem,
    sample_rung3_problem,
)
from tracett_lm.train.grpo import (
    compute_turn_policy_logprobs,
    grpo_update_step,
    train_grpo,
)
from tracett_lm.train.rollouts import (
    ActionRole,
    EpisodeRollout,
    TurnRecord,
    _EpisodeTracker,
    collect_batched_rollouts,
    compute_episode_reward,
    compute_turn_weight,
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


# ============================================================================
# 6. Milestone 4.5: Mixed-T, post-BAN boost on-policy parity & 3-rung curriculum
# ============================================================================


def test_mixed_temperature_and_post_ban_on_policy_parity() -> None:
    """Verify exact on-policy logprob parity (max_diff < 1e-4) under mixed-T and post-BAN boost."""
    model = _make_tiny_model(seed=31)
    # Create a problem whose setup already includes a real BACK -> BAN tombstone in Zone 2!
    prob_with_ban = {
        "id": "ban_parity",
        "family": "unary_bithack",
        "setup_cmds": [
            "LEARN L0 : (-> BV8 BV8) := (lam BV8 (add ^0 (bv BV8 N3)))",
            "GOAL ?0 : (sig (Code BV8 BV8) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N2)))",
            "STEP @0 : (Code BV8 BV8) := (c_op add (c_var N0) (c_const (bv BV8 N2)))",
            "BACK @0",
        ],
    }
    prob_clean = _sample_simple_problems(1)[0]

    groups = collect_batched_rollouts(
        model,
        [prob_clean, prob_with_ban],
        group_size=4,
        device="cpu",
        max_turns=2,
        max_cmd_tokens=18,
        rollout_temperatures=[0.85, 1.20],
        post_ban_temperature=1.35,
        top_p=0.95,
        use_mask=True,
        seed=77,
    )
    assert len(groups) == 2

    # Clean problem: first 2 rollouts at T=0.85, last 2 rollouts at T=1.20
    clean_temps_turn0 = [ep.turns[0].temperature for ep in groups[0]]
    assert clean_temps_turn0 == [0.85, 0.85, 1.20, 1.20]

    # Pre-BAN problem: every rollout has BAN_ID in prompt -> boosted to 1.35!
    for ep in groups[1]:
        assert BAN_ID in ep.turns[0].prompt_tokens
        assert ep.turns[0].temperature == pytest.approx(1.35)

    # Exact on-policy parity across ALL turns (both mixed-T and post-BAN boosted turns!)
    checked = 0
    model.eval()
    with torch.inference_mode():
        for g in groups:
            for ep in g:
                for turn in ep.turns:
                    if not turn.cmd_tokens:
                        continue
                    new_lp = compute_turn_policy_logprobs(
                        model,
                        turn,
                        device=torch.device("cpu"),
                        temperature=None,  # must use turn.temperature automatically
                        amp_dtype=torch.float32,
                        use_amp=False,
                    )
                    assert isinstance(new_lp, torch.Tensor)
                    old_lp = torch.tensor(turn.old_logprobs, dtype=torch.float32)
                    max_diff = float((new_lp - old_lp).abs().max().item())
                    assert max_diff < 1e-4, f"Mixed-T / post-BAN parity mismatch: {max_diff}"
                    checked += len(turn.cmd_tokens)
    assert checked > 0


def test_gradual_ood_curriculum_rungs_and_dynamic_advancement(tmp_path: Path) -> None:
    """Verify all 3 rung generators, strict eval exclusion, stage transitions, and CPU GRPO smoke."""
    rng = random.Random(42)
    for k in RUNG1_TEMPLATES:
        p = sample_rung1_problem(rng, 1, k)
        assert p["rung"] == 1 and len(p["setup_cmds"]) == 2
    for k in RUNG2_TEMPLATES:
        p = sample_rung2_problem(rng, 2, k)
        assert p["rung"] == 2 and len(p["setup_cmds"]) == 2
    for k in RUNG3_TEMPLATES:
        p = sample_rung3_problem(rng, 3, k)
        assert p["rung"] == 3 and len(p["setup_cmds"]) == 2

    # Verify exclusion & stage advancement 0 -> 1 -> 2
    excluded_p = sample_rung1_problem(random.Random(10), 0, "r1_add_add_const_fold")
    excl_key = "\n".join(excluded_p["setup_cmds"])
    cur = GradualOODCurriculum(seed=10, replay_prob=0.0, eval_exclude_keys={excl_key})
    assert cur.stage == 0
    batch = cur.sample_batch(8)
    assert all("\n".join(p["setup_cmds"]) != excl_key for p in batch)

    ep_ok = EpisodeRollout("a", "f", [], True, True, False, False, 0, 0, 0, False, 0, 0, 10, 0)
    ep_no = EpisodeRollout("a", "f", [], False, False, False, False, 0, 0, 0, False, 0, 0, 10, 0)

    # Feed 4 Rung-1 problems with 75% pass rate -> advances to stage 1 & populates frontier
    r1_probs = [sample_rung1_problem(rng, i) for i in range(4)]
    cur.update_frontier(r1_probs, [[ep_ok, ep_ok, ep_ok, ep_no] for _ in range(4)])
    assert cur.stage == 1
    assert len(cur.frontier_buffer) == 4

    # Feed 4 Rung-2 problems with 50% pass rate -> advances to stage 2
    r2_probs = [sample_rung2_problem(rng, i) for i in range(4)]
    cur.update_frontier(r2_probs, [[ep_ok, ep_ok, ep_no, ep_no] for _ in range(4)])
    assert cur.stage == 2

    # End-to-end CPU smoke of train_grpo with gradual_ood + mixed-T + post-BAN boost
    model = _make_tiny_model(seed=41)
    res = train_grpo(
        model,
        num_steps=1,
        problems_per_step=1,
        group_size=2,
        lr=1e-4,
        kl_beta=0.01,
        entropy_coef=0.005,
        rollout_temperatures=[0.9, 1.25],
        post_ban_temperature=1.3,
        curriculum_mode="gradual_ood",
        max_turns=2,
        max_cmd_tokens=16,
        checkpoint_out=tmp_path / "grpo_v3_tiny.pt",
        device="cpu",
        seed=41,
    )
    assert res["num_steps"] == 1
    assert "curriculum_stage" in res["history"][0]


def test_forced_recovery_ablation_cpu(tmp_path: Path) -> None:
    """Verify Experiment 05 forced-recovery builder & all 3 conditions (3-zone+WIT, no-WIT, Flat CoT)."""
    eval_file = tmp_path / "mini_eval.jsonl"
    rows = [
        {
            "id": "u0",
            "family": "unary_bithack",
            "setup_cmds": [
                "LEARN L0 : (-> BV8 BV8) := (lam BV8 (ite (sltb ^0 (bv BV8 N0)) (bv BV8 N0) ^0))",
                "GOAL ?0 : (sig (Code BV8 BV8) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N4)))",
            ],
            "gold_cmds": [
                "STEP @0 : (Code BV8 BV8) := (c_op band (c_var N0) (c_op bnot (c_op ashr (c_var N0) (c_const (bv BV8 N7)))))",
                "TRY ?0 := (pair @0 (pair ?1 ?2))",
                "CALL ?1 := O_SMT",
                "TRY ?2 := decide",
                "QED",
            ],
        },
        {
            "id": "u1",
            "family": "unary_bithack",
            "setup_cmds": [
                "LEARN L0 : (-> BV8 BV8) := (lam BV8 (add ^0 (bv BV8 N3)))",
                "GOAL ?0 : (sig (Code BV8 BV8) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N2)))",
            ],
            "gold_cmds": [
                "STEP @0 : (Code BV8 BV8) := (c_op add (c_var N0) (c_const (bv BV8 N3)))",
                "TRY ?0 := (pair @0 (pair ?1 ?2))",
                "CALL ?1 := O_SMT",
                "TRY ?2 := decide",
                "QED",
            ],
        },
    ]
    eval_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    items = build_forced_recovery_problems(
        eval_file, n_problems=2, family_targets={"unary_bithack": 2}, seed=42
    )
    assert len(items) == 2
    assert {it["fail_kind"] for it in items} == {"E_TEST", "E_CONF"}

    model = _make_tiny_model(seed=51)
    r_3z = evaluate_forced_recovery_condition(
        model, items, entry="post_back", condition="three_zone_wit", k=1, temperature=0.0, max_turns=2, device="cpu"
    )
    r_nw = evaluate_forced_recovery_condition(
        model, items, entry="post_back", condition="three_zone_no_wit", k=1, temperature=0.0, max_turns=2, device="cpu"
    )
    r_fl = evaluate_forced_recovery_condition(
        model, items, entry="post_back", condition="flat_cot", k=1, temperature=0.0, max_turns=2, device="cpu"
    )
    # Prompt length ordering on post_back: flat_cot > three_zone_wit > three_zone_no_wit
    assert r_fl["avg_peak_prompt_tokens"] > r_3z["avg_peak_prompt_tokens"] > r_nw["avg_peak_prompt_tokens"]
    assert "reproposed_wrong_rate" in r_3z and "emitted_back_rate" in r_3z

    # Also verify pre_back entry runs cleanly across conditions
    r_pre = evaluate_forced_recovery_condition(
        model, items, entry="pre_back", condition="flat_cot", k=1, temperature=0.0, max_turns=2, device="cpu"
    )
    assert r_pre["num_problems"] == 2

    # Multi-failure depth (n_failures=4) & slicing across k_fail in {0, 1, 2, 4}
    items4 = build_forced_recovery_problems(
        eval_file, n_problems=2, n_failures=4, family_targets={"unary_bithack": 2}, seed=42
    )
    assert len(items4) == 2
    assert all(len(it["wrong_step_cmds"]) == 4 and len(set(it["wrong_step_cmds"])) == 4 for it in items4)
    peaks = []
    for depth in (0, 1, 2, 4):
        sl = slice_forced_recovery_depth(items4, depth)
        rep = evaluate_forced_recovery_condition(
            model, sl, entry="post_back", condition="flat_cot", k=1, temperature=0.0, max_turns=1, device="cpu"
        )
        peaks.append(rep["avg_peak_prompt_tokens"])
    assert peaks[0] < peaks[1] < peaks[2] < peaks[3]


def test_strip_wit_mixed_temp_post_ban_on_policy_parity() -> None:
    """Verify exact on-policy logprob parity (max_diff < 1e-4) with strip_wit=True + mixed-T + post-BAN boost."""
    model = _make_tiny_model(seed=73)
    # Pre-seed a real kernel-verified FAIL + WIT + BACK -> BAN (with WIT) tombstone in Zone 2!
    prob_with_ban_wit = {
        "id": "ban_wit_strip_parity",
        "family": "unary_bithack",
        "setup_cmds": [
            "LEARN L0 : (-> BV8 BV8) := (lam BV8 (add ^0 (bv BV8 N3)))",
            "GOAL ?0 : (sig (Code BV8 BV8) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N2)))",
        ],
        "forced_prefix_cmds": [
            "STEP @0 : (Code BV8 BV8) := (c_op add (c_var N0) (c_const (bv BV8 N2)))",
            "TRY ?0 := (pair @0 (pair ?1 ?2))",
            "CALL ?1 := O_SMT",
            "BACK @0",
        ],
    }
    prob_clean = _sample_simple_problems(1)[0]

    groups = collect_batched_rollouts(
        model,
        [prob_clean, prob_with_ban_wit],
        group_size=4,
        device="cpu",
        max_turns=2,
        max_cmd_tokens=18,
        rollout_temperatures=[0.9, 1.25],
        post_ban_temperature=1.3,
        top_p=0.98,
        use_mask=True,
        strip_wit=True,
        seed=88,
    )
    assert len(groups) == 2

    # Clean problem: mixed temperature ladder [0.9, 0.9, 1.25, 1.25], no WIT
    clean_temps_turn0 = [ep.turns[0].temperature for ep in groups[0]]
    assert clean_temps_turn0 == [0.9, 0.9, 1.25, 1.25]

    # Pre-BAN problem with strip_wit=True: BAN_ID is preserved (triggers T=1.3), WIT_ID is stripped!
    for ep in groups[1]:
        assert BAN_ID in ep.turns[0].prompt_tokens
        assert WIT_ID not in ep.turns[0].prompt_tokens
        assert ep.turns[0].temperature == pytest.approx(1.3)

    # Exact on-policy parity across ALL turns when strip_wit=True
    checked = 0
    model.eval()
    with torch.inference_mode():
        for g in groups:
            for ep in g:
                for turn in ep.turns:
                    assert WIT_ID not in turn.prompt_tokens
                    if not turn.cmd_tokens:
                        continue
                    new_lp = compute_turn_policy_logprobs(
                        model,
                        turn,
                        device=torch.device("cpu"),
                        temperature=None,
                        amp_dtype=torch.float32,
                        use_amp=False,
                    )
                    assert isinstance(new_lp, torch.Tensor)
                    old_lp = torch.tensor(turn.old_logprobs, dtype=torch.float32)
                    max_diff = float((new_lp - old_lp).abs().max().item())
                    assert max_diff < 1e-4, f"strip_wit mixed-T / post-BAN parity mismatch: {max_diff}"
                    checked += len(turn.cmd_tokens)
    assert checked > 0


def test_rung1_gold_cmds_and_forced_recovery_depth6() -> None:
    """Verify Rung-1 gold_cmds solve cleanly in tracett_core and support forced recovery (k_fail=2 & 6)."""
    rng = random.Random(314)
    r1_probs = [sample_rung1_problem(rng, i, tmpl) for i, tmpl in enumerate(RUNG1_TEMPLATES)]
    for p in r1_probs:
        sess = tracett_core.Session(max_turns=32)
        for cmd in p["setup_cmds"] + p["gold_cmds"]:
            rep = sess.step_str(cmd)
            assert not rep.startswith("FAIL"), f"{p['id']} failed on {cmd!r}: {rep!r}"
        assert sess.succeeded, f"{p['id']} gold_cmds did not reach QED"

    # Forced recovery on in-memory Rung-1 problems (n_failures=2)
    r1_items = build_forced_recovery_problems(
        problems_override=r1_probs,
        n_problems=len(r1_probs),
        n_failures=2,
        seed=42,
    )
    assert len(r1_items) == len(r1_probs)
    assert all(len(it["wrong_step_cmds"]) == 2 and len(set(it["wrong_step_cmds"])) == 2 for it in r1_items)

    # Depth-6 forced recovery on a sample problem
    d6_items = build_forced_recovery_problems(
        problems_override=r1_probs[:2],
        n_problems=2,
        n_failures=6,
        seed=42,
    )
    assert len(d6_items) == 2
    assert all(len(it["wrong_step_cmds"]) == 6 and len(set(it["wrong_step_cmds"])) == 6 for it in d6_items)


def test_wilson_ci_mcnemar_exact_and_paired_outcomes() -> None:
    """Verify exact 95% Wilson CI, exact two-sided McNemar test, and paired outcome tracking."""
    # Wilson CI edge cases and known reference value (50/100 -> ~[0.4038, 0.5962])
    assert wilson_ci(0, 0) == (0.0, 0.0)
    lo0, hi0 = wilson_ci(0, 100)
    assert lo0 == 0.0 and 0.03 < hi0 < 0.04
    lo100, hi100 = wilson_ci(100, 100)
    assert hi100 == 1.0 and 0.96 < lo100 < 0.97
    lo50, hi50 = wilson_ci(50, 100)
    assert lo50 == pytest.approx(0.4038, abs=1e-3)
    assert hi50 == pytest.approx(0.5962, abs=1e-3)

    # Exact McNemar's test: b=8, c=0 -> 2 * (1/2)^8 = 2/256 = 0.0078125
    a = [True] * 10 + [True] * 8 + [False] * 2
    b = [True] * 10 + [False] * 8 + [False] * 2
    mc = mcnemar_exact(a, b)
    assert mc["b"] == 8 and mc["c"] == 0
    assert mc["both_pass"] == 10 and mc["both_fail"] == 2
    assert mc["p_value"] == pytest.approx(2.0 / 256.0, rel=1e-12)
    assert mcnemar_exact([True, False], [True, False])["p_value"] == 1.0

    # Paired outcomes + Wilson attachment + disjoint Rung-1 eval builder
    r1 = build_disjoint_rung1_eval(per_template=2, seed=99)
    assert len(r1) == 2 * len(RUNG1_TEMPLATES)
    assert len({"\n".join(p["setup_cmds"]) for p in r1}) == len(r1)

    model = _make_tiny_model(seed=91)
    rep_a = evaluate_policy_batched(
        model, r1[:4], k=1, temperature=0.0, max_turns=1, device="cpu", return_outcomes=True
    )
    rep_b = evaluate_policy_batched(
        model, r1[:4], k=1, temperature=0.0, max_turns=1, strip_wit=True, device="cpu", return_outcomes=True
    )
    attach_wilson_cis(rep_a)
    attach_wilson_cis(rep_b)
    assert len(rep_a["problem_outcomes"]) == 4
    assert "wilson_95" in rep_a and len(rep_a["wilson_95"]) == 2
    cmp_res = compare_outcomes_paired(
        rep_a["problem_outcomes"], rep_b["problem_outcomes"], label_a="a", label_b="b"
    )
    assert cmp_res["overall"]["n"] == 4
    assert set(cmp_res["per_family"].keys()) == {o["family"] for o in rep_a["problem_outcomes"]}





