"""CPU unit tests for Milestone 6 Phase 6.1: Joint Track A + Track B Stage-2 Sign-Aware GRPO,
forced-failure prefix injection, strict exclusions, and exact on-policy log-prob parity across
both Rust Track-A and Lean 4 (`wit_policy="latest_1"`).
"""

from __future__ import annotations

import json
from pathlib import Path
import random

import torch

from tracett_lm.train.curricula import (
    JointABGradualOODCurriculum,
    _build_forced_failure_prefix,
    sample_rung1_problem,
    sample_tb_rung1_problem,
)
from tracett_lm.train.grpo import (
    compute_turn_policy_logprobs,
    train_grpo,
)
from tracett_lm.train.rollouts import collect_batched_rollouts
from tracett_lm.eval.benchmarks.lean_transfer import LEAN_INIT_TRANSFER_BENCHMARK
from tracett_lm.eval.benchmarks.spec import SPEC_WORKED_EXAMPLES
from tracett_lm.model import ModelConfig, TraceTTLM


def test_joint_ab_curriculum_alternation_exclusions_and_forced_fail() -> None:
    excl: set[str] = set()
    for p_str in (
        "data/sft_v1/eval_problems.jsonl",
        "data/sft_v2/ood_eval_problems.jsonl",
        "data/track_b_v1/eval_problems.jsonl",
        "data/track_b_v1/ood_eval_problems.jsonl",
    ):
        p = Path(p_str)
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    excl.add("\n".join(json.loads(line)["setup_cmds"]))

    cur = JointABGradualOODCurriculum(
        seed=61,
        eval_exclude_keys=excl,
        forced_fail_prob=1.0,
        wit_policy="latest_1",
    )
    all_forbidden = set(excl)
    for ex in SPEC_WORKED_EXAMPLES:
        all_forbidden.add("\n".join(ex["setup_cmds"]))
    for row in LEAN_INIT_TRANSFER_BENCHMARK:
        all_forbidden.add("\n".join(row["setup_cmds"]))

    b1, probs_a = cur.sample_batch_for_step(1, 6)
    b2, probs_b = cur.sample_batch_for_step(2, 6)
    assert b1 == "track_a"
    assert b2 == "lean"
    assert len(probs_a) == 6
    assert len(probs_b) == 6

    for prob in probs_a + probs_b:
        assert "\n".join(prob["setup_cmds"]) not in all_forbidden

    # Verify forced-failure prefixes were successfully seeded on Track A (unary BV) & Track B (reach)
    rng = random.Random(123)
    ta_unary = sample_rung1_problem(rng, 1, "r1_add_add_const_fold")
    ta_pref = _build_forced_failure_prefix(ta_unary, backend="track_a", rng=rng, wit_policy="latest_1")
    assert len(ta_pref) >= 4 and "BACK @0" in ta_pref

    tb_reach = sample_tb_rung1_problem(rng, 2, "tb_r1_reach_guarded_clamp")
    tb_pref = _build_forced_failure_prefix(tb_reach, backend="lean", rng=rng, wit_policy="latest_1")
    assert len(tb_pref) >= 3 and tb_pref[0] == "INTRO" and tb_pref[1] == "INTRO"
    assert any(c.startswith("CALL _ := O_SMT") for c in tb_pref)

    # Phase 6.3: Verify forced-failure seeding also fires on unwrapped Nat, List, and Prop Track-B templates!
    tb_nat = sample_tb_rung1_problem(rng, 3, "tb_r1_unwrapped_nat_add_zero")
    tb_nat_pref = _build_forced_failure_prefix(tb_nat, backend="lean", rng=rng, wit_policy="latest_1")
    assert len(tb_nat_pref) >= 2, f"Expected forced-fail prefix on unwrapped Nat, got {tb_nat_pref}"

    tb_list = sample_tb_rung1_problem(rng, 4, "tb_r1_unwrapped_list_concat_nil")
    tb_list_pref = _build_forced_failure_prefix(tb_list, backend="lean", rng=rng, wit_policy="latest_1")
    assert len(tb_list_pref) >= 2, f"Expected forced-fail prefix on unwrapped List, got {tb_list_pref}"

    tb_prop = sample_tb_rung1_problem(rng, 5, "tb_r1_or_cases_elim")
    tb_prop_pref = _build_forced_failure_prefix(tb_prop, backend="lean", rng=rng, wit_policy="latest_1")
    assert len(tb_prop_pref) >= 3 and any(c.startswith("BACK") for c in tb_prop_pref), (
        f"Expected BAN-producing forced-fail prefix on prop_logic, got {tb_prop_pref}"
    )

    # Verify Lean step batch actually achieves ff_seeded > 0 across sampled Track-B problems
    lean_seeded = sum(1 for p in probs_b if p.get("seeded_forced_fail"))
    assert lean_seeded >= 4, f"Expected >= 4/6 Lean problems seeded at forced_fail_prob=1.0, got {lean_seeded}"


def test_multi_ban_forced_failure_up_to_4_tombstones_and_parity() -> None:
    """Phase 6.4: Verify `_build_forced_failure_prefix(..., max_forced_bans=4)` injects up to 4
    distinct Zone-2 BAN tombstones on Track A and preserves exact on-policy log-prob parity.
    """
    rng = random.Random(640)
    ta_prob = sample_rung1_problem(rng, 10, "r1_add_add_const_fold")
    max_seen_bans = 0
    best_pref: list[str] = []
    for trial in range(12):
        pref = _build_forced_failure_prefix(
            ta_prob,
            backend="track_a",
            rng=random.Random(1000 + trial),
            wit_policy="latest_1",
            max_forced_bans=4,
        )
        n_bans = sum(1 for c in pref if c == "BACK @0")
        if n_bans > max_seen_bans:
            max_seen_bans = n_bans
            best_pref = pref
    assert max_seen_bans >= 3, f"Expected 3..4 BAN tombstones across trials, max_seen={max_seen_bans}"

    # Verify exact on-policy log-prob parity on the multi-BAN prompt
    torch.manual_seed(641)
    cfg = ModelConfig.preset("tiny_test")
    cfg.use_mudd = False
    cfg.use_xsa = False
    model = TraceTTLM(cfg)
    model.eval()
    ta_multi = dict(ta_prob)
    ta_multi["forced_prefix_cmds"] = best_pref
    groups = collect_batched_rollouts(
        model,
        [ta_multi],
        group_size=4,
        device="cpu",
        max_turns=2,
        max_cmd_tokens=28,
        rollout_temperatures=[0.9, 1.25],
        post_ban_temperature=1.3,
        top_p=1.0,
        use_mask=True,
        backend="track_a",
        wit_policy="latest_1",
        seed=64,
    )
    max_diff = 0.0
    checked = 0
    with torch.inference_mode():
        for ep in groups[0]:
            for turn in ep.turns:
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
                max_diff = max(max_diff, float((recomputed - old_t).abs().max().item()))
                checked += 1
    assert checked >= 4
    assert max_diff < 1e-4, f"Multi-BAN log-prob parity failed: max_diff={max_diff}"


def test_joint_grpo_exact_on_policy_logprob_parity_both_backends_forced_fail() -> None:
    """Verify exact on-policy log-prob parity (max_diff < 1e-4) across BOTH Track A and Lean 4
    with `wit_policy='latest_1'`, mixed temperatures, `post_ban_temperature=1.3`, and forced failures.
    """
    torch.manual_seed(17)
    cfg = ModelConfig.preset("tiny_test")
    cfg.use_mudd = False
    cfg.use_xsa = False
    model = TraceTTLM(cfg)
    model.eval()

    rng = random.Random(99)
    ta_prob = sample_rung1_problem(rng, 1, "r1_add_add_const_fold")
    ta_prob["forced_prefix_cmds"] = _build_forced_failure_prefix(
        ta_prob, backend="track_a", rng=rng, wit_policy="latest_1"
    )
    assert ta_prob["forced_prefix_cmds"]

    tb_prob = {
        "id": "parity_tb_forced",
        "family": "nat_induction",
        "setup_cmds": [
            "LEARN L0 : (-> Nat Nat) := (lam Nat (add ^0 N0))",
            "GOAL ?0 : (pi Nat (Eq _ (L0 ^0) ^0))",
        ],
        "forced_prefix_cmds": ["INTRO", "IND $0", "TRY ?2 := refl", "RW $2", "BACK ?1"],
    }

    for backend, prob in (("track_a", ta_prob), ("lean", tb_prob)):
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
            backend=backend,
            wit_policy="latest_1",
            seed=42,
        )
        max_diff = 0.0
        checked = 0
        saw_post_ban = False
        with torch.inference_mode():
            for ep in groups[0]:
                for turn in ep.turns:
                    if abs(turn.temperature - 1.3) < 1e-6:
                        saw_post_ban = True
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
                    checked += 1
        assert checked >= 4, f"{backend}: expected >= 4 turns checked"
        assert saw_post_ban, f"{backend}: expected post_ban_temperature=1.3 on BAN prompt"
        assert max_diff < 1e-4, f"{backend}: on-policy logprob mismatch max_diff={max_diff}"


def test_joint_ab_train_grpo_smoke_cpu(tmp_path: Path) -> None:
    torch.manual_seed(23)
    cfg = ModelConfig.preset("tiny_test")
    cfg.use_mudd = False
    cfg.use_xsa = False
    model = TraceTTLM(cfg)
    out_ckpt = tmp_path / "grpo_joint_smoke.pt"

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
        curriculum_mode="joint_ab_ood",
        wit_policy="latest_1",
        forced_fail_prob=0.5,
        checkpoint_out=out_ckpt,
        device="cpu",
        seed=42,
    )
    assert summary["backend"] == "joint_ab"
    assert summary["wit_policy"] == "latest_1"
    assert summary["forced_fail_prob"] == 0.5
    assert [h["step_backend"] for h in summary["history"]] == ["track_a", "lean"]
    assert out_ckpt.exists()
    ckpt = torch.load(out_ckpt, map_location="cpu", weights_only=False)
    assert ckpt["backend"] == "joint_ab"
    assert ckpt["wit_policy"] == "latest_1"
    assert ckpt["forced_fail_prob"] == 0.5
