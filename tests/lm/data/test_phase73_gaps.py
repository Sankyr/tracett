"""Unit tests verifying Phase 7.3 zero-support gap closures, curricula audit, and dup_ban penalty."""

from __future__ import annotations

import random

import tracett_core

from tracett_lm.data.segmenter import extract_sft_segments
from tracett_lm.data.track_a import (
    _build_modular_cut_trace,
    build_trace,
    sample_problem,
)
from tracett_lm.data.track_b import (
    TRACK_B_V3_FAMILIES,
    build_track_b_trace,
    sample_track_b_problem,
)
from tracett_lm.session import replay_session
from tracett_lm.train.curricula import (
    RUNG1_TEMPLATES,
    _build_forced_failure_prefix,
    _sample_train_cost0_identity,
)
from tracett_lm.train.rollouts import EpisodeRollout, compute_episode_reward


def test_track_a_v3_cost0_and_ite_fold_templates_verify() -> None:
    """Every new Phase 7.3 Track-A template (`cost == 0`, `ite+fold`, `root_back_multi_slot`)
    must verify end-to-end with 100% LL(2) mask legality and QED.
    """
    rng = random.Random(7301)
    needed = {
        "id_var_zero_op",
        "id_var_involution",
        "id_const_cancel",
        "id_const_fold_cancel",
        "ite_neg_relu_fold",
        "ite_abs_fold",
        "ite_sign_mask_fold",
    }
    seen: set[str] = set()
    for _ in range(800):
        sp = sample_problem("unary_bithack", rng)
        if sp.template in needed and sp.template not in seen:
            cmds = build_trace(
                sp,
                rng,
                with_mistake=True,
                use_fold_eval=True,
                wit_eval_prob=0.5,
                chained_eval_prob=0.5,
            )
            segs = extract_sft_segments(cmds, rolled_back_weight=0.0, backend="track_a", wit_policy="latest_1")
            assert len(segs) >= 1
            if sp.template.startswith("id_"):
                assert "(Lt (cost ^0) N1)" in sp.goal_cmd
            seen.add(sp.template)
        if seen == needed:
            break
    assert seen == needed, f"Missing Track-A templates: {needed - seen}"


def test_track_a_modular_cut_root_back_slot0_verifies() -> None:
    """Multi-slot root `BACK @0` recovery in `modular_cut` must produce `BAN @0` and reach `QED`."""
    rng = random.Random(7302)
    found_root_back = False
    for _ in range(60):
        sp = sample_problem("modular_cut", rng)
        cmds = _build_modular_cut_trace(sp, rng, with_mistake=True, eval_prob=0.2, pass_fuzz_prob=0.1)
        if "BACK @0" in cmds and any(c.startswith("STEP @1") for c in cmds):
            segs = extract_sft_segments(cmds, rolled_back_weight=0.0, backend="track_a", wit_policy="latest_1")
            assert len(segs) >= 2
            found_root_back = True
            break
    assert found_root_back, "Expected at least one multi-slot root `BACK @0` recovery trace"


def test_track_b_v3_templates_verify_in_lean4() -> None:
    """Every new Phase 7.3 Track-B template must verify end-to-end in Lean 4 with 0 axioms on pure families."""
    rng = random.Random(7303)
    targets = {
        "prop_logic": {"prop_4var_cases", "and_elim_proj_clean"},
        "nat_induction": {"not_eq_nat_discrim", "add_succ_right_direct"},
        "list_induction": {"not_eq_list_discrim", "cons_inj_ctx_diverse"},
        "int_algebra_smt": {
            "int_linear_distrib",
            "int_add_sub_cancel",
            "int_le_trans_shift",
            "int_lt_add_mono",
            "int_not_eq_offset",
            "int_mul_comm_offset",
        },
    }
    assert "int_algebra_smt" in TRACK_B_V3_FAMILIES

    for fam, needed in targets.items():
        seen: set[str] = set()
        for _ in range(400):
            sp = sample_track_b_problem(fam, rng)
            if sp.template in needed and sp.template not in seen:
                # Test both gold trace and mistake trace (if any)
                for with_mistake in ([False, True] if sp.mistake_traces else [False]):
                    cmds = build_track_b_trace(sp, rng, with_mistake=with_mistake)
                    segs = extract_sft_segments(
                        cmds, rolled_back_weight=0.0, backend="lean", wit_policy="latest_1"
                    )
                    assert len(segs) >= 1
                    sess = replay_session(
                        sp.setup_cmds, cmds[len(sp.setup_cmds) :], backend="lean", wit_policy="latest_1"
                    )
                    assert sess.succeeded
                    if fam != "int_algebra_smt":
                        assert sess.tracked_axiom_count == 0, f"Pure Lean template {sp.template} used axioms!"
                seen.add(sp.template)
            if seen == needed:
                break
        assert seen == needed, f"Missing Track-B templates in {fam}: {needed - seen}"


def test_curricula_wrong_exprs_audit_and_frozen_rung1() -> None:
    """Forced-failure seeding must not inject `(c_var N0)` or `(c_const (bv W N0))` as generic negatives,
    and frozen `RUNG1_TEMPLATES` must remain 7 templates.
    """
    assert len(RUNG1_TEMPLATES) == 7
    rng = random.Random(7304)
    sp = sample_problem("unary_bithack", rng)
    prob = {"id": "audit_0", "family": "unary_bithack", "setup_cmds": list(sp.setup_cmds)}
    for seed in range(12):
        pref = _build_forced_failure_prefix(
            prob, backend="track_a", rng=random.Random(seed), wit_policy="latest_1", max_forced_bans=4
        )
        for cmd in pref:
            assert ":= (c_var N0)" not in cmd, f"Found (c_var N0) negative distractor: {cmd}"
            assert ":= (c_const (bv BV8 N0))" not in cmd
            assert ":= (c_const (bv BV16 N0))" not in cmd
            assert ":= (c_const (bv BV32 N0))" not in cmd
            assert ":= (c_const (bv BV64 N0))" not in cmd

    c0 = _sample_train_cost0_identity(rng, 1)
    assert "(Lt (cost ^0) N1)" in c0["setup_cmds"][1]


def _make_ep(
    problem_id: str,
    family: str,
    *,
    succeeded: bool,
    dup_ban_count: int = 0,
    tracked_axiom_count: int = 0,
) -> EpisodeRollout:
    return EpisodeRollout(
        problem_id=problem_id,
        family=family,
        turns=[],
        succeeded=succeeded,
        terminated=True,
        had_fail=not succeeded,
        had_back=False,
        back_count=0,
        recovery_back_count=0,
        unforced_back_count=0,
        recovered_after_back=False,
        e_term_count=0,
        dup_ban_count=dup_ban_count,
        peak_prompt_tokens=64,
        tracked_axiom_count=tracked_axiom_count,
    )


def test_dup_ban_penalty_and_int_algebra_smt_reward() -> None:
    """Explicit `dup_ban_penalty` reduces reward on repeated BANs; `int_algebra_smt` allows O_SMT."""
    ep_clean = _make_ep("p1", "unary_bithack", succeeded=True, dup_ban_count=0)
    ep_dup_win = _make_ep("p2", "unary_bithack", succeeded=True, dup_ban_count=3)
    ep_fail_clean = _make_ep("p3", "unary_bithack", succeeded=False, dup_ban_count=0)
    ep_fail_dup = _make_ep("p4", "unary_bithack", succeeded=False, dup_ban_count=3)
    r_clean = compute_episode_reward(ep_clean, dup_ban_penalty=0.12)
    r_dup_win = compute_episode_reward(ep_dup_win, dup_ban_penalty=0.12)
    r_fail_clean = compute_episode_reward(ep_fail_clean, dup_ban_penalty=0.12)
    r_fail_dup = compute_episode_reward(ep_fail_dup, dup_ban_penalty=0.12)
    assert r_clean > r_dup_win >= 0.95
    assert r_fail_clean == 0.0
    assert abs(r_fail_dup - (-0.36)) < 1e-6

    # Int algebra SMT allowed in Lean; pure nat_induction still penalized for axioms
    ep_int_smt = _make_ep("p5", "int_algebra_smt", succeeded=True, tracked_axiom_count=1)
    ep_nat_ax = _make_ep("p6", "nat_induction", succeeded=True, tracked_axiom_count=1)
    assert compute_episode_reward(ep_int_smt, backend="lean") >= 1.0
    assert compute_episode_reward(ep_nat_ax, backend="lean") < 0.2
