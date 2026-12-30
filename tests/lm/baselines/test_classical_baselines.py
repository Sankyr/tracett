"""Fast CPU unit tests for Phase 7.1 classical & uniform random baselines (Experiment 16)."""

from __future__ import annotations

from tracett_lm.baselines.classical import (
    classify_track_a_cost_tier,
    parse_track_a_spec,
    run_classical_track_a_budgeted,
    run_classical_track_a_oe_wallclock,
    run_classical_track_b_bfs,
    run_random_mask_search,
)
from tracett_lm.eval.benchmarks.lean_transfer import LEAN_EXTENDED_TRANSFER_BENCHMARK
from tracett_lm.eval.benchmarks.souper import SOUPER_TRANSFER_BENCHMARK


def test_parse_track_a_spec_and_cost_tier_classification() -> None:
    # Cost-0 identity from Souper 52
    add_zero = next(r for r in SOUPER_TRANSFER_BENCHMARK if r["id"] == "Souper.alg.add_zero_bv32")
    spec = parse_track_a_spec(add_zero["setup_cmds"])
    assert spec is not None
    assert spec.in_widths == (32,) and spec.out_width == 32 and spec.cost_bound == 1
    tier = classify_track_a_cost_tier(add_zero)
    assert tier["exact_cost"] == 0 and tier["tier"] == "cost<=2"

    # Binary pair problem from Souper 52 (De Morgan)
    dm = next(r for r in SOUPER_TRANSFER_BENCHMARK if r["family"] == "souper_demorgan_bitwise")
    spec_dm = parse_track_a_spec(dm["setup_cmds"])
    assert spec_dm is not None
    assert len(spec_dm.in_widths) == 2


def test_classical_track_a_budgeted_and_oe_wallclock_solve_souper_identities() -> None:
    # Test on 3 fast Souper targets: cost-0 identity, cost-0 pair projection, cost-1 shift/or
    subset = [
        next(r for r in SOUPER_TRANSFER_BENCHMARK if r["family"] == "souper_identity_algebra"),
        next(r for r in SOUPER_TRANSFER_BENCHMARK if r["family"] == "souper_demorgan_bitwise"),
        next(r for r in SOUPER_TRANSFER_BENCHMARK if r["family"] == "souper_shift_mask_div"),
    ]
    rep_b = run_classical_track_a_budgeted(subset, budgets=(16, 64))
    assert rep_b["arm"] == "classical_track_a_budgeted"
    assert rep_b["num_problems"] == 3
    assert rep_b["at_budget"]["16"]["pass_count"] >= 1  # add_zero solves on very first candidate!
    assert "per_cost_tier" in rep_b

    rep_w = run_classical_track_a_oe_wallclock(subset, time_limits_s=(0.5, 2.0))
    assert rep_w["arm"] == "classical_track_a_oe_wallclock"
    assert rep_w["at_wallclock"]["2.0s"]["pass_count"] == 3  # OE + CEGIS solves all 3 cleanly!
    assert rep_w["total_candidates_evaluated"] >= 3
    assert "per_cost_tier_wallclock" in rep_w


def test_classical_track_b_bfs_solves_pure_lean_with_zero_axioms() -> None:
    subset = [
        next(r for r in LEAN_EXTENDED_TRANSFER_BENCHMARK if r["id"] == "Init.Core.Or.comm"),
        next(r for r in LEAN_EXTENDED_TRANSFER_BENCHMARK if r["id"] == "Init.Data.Nat.zero_add"),
        next(r for r in LEAN_EXTENDED_TRANSFER_BENCHMARK if r["id"] == "Init.Data.Bool.not_not"),
    ]
    rep = run_classical_track_b_bfs(subset, budgets=(16, 64), time_limits_s=(0.5, 2.0))
    assert rep["arm"] == "classical_track_b_bfs"
    assert rep["pure_tracked_axioms"] == 0
    assert rep["at_budget"]["64"]["pass_count"] >= 2
    assert "at_wallclock" in rep


def test_uniform_random_mask_search_both_backends_smoke() -> None:
    ta_sub = [SOUPER_TRANSFER_BENCHMARK[0]]
    rep_a = run_random_mask_search(ta_sub, backend="track_a", budgets=(8, 16), seed=7)
    assert rep_a["arm"] == "random_mask_track_a"
    assert rep_a["total_kernel_steps"] >= 1

    tb_sub = [LEAN_EXTENDED_TRANSFER_BENCHMARK[0]]
    rep_b = run_random_mask_search(tb_sub, backend="lean", budgets=(8, 16), seed=7)
    assert rep_b["arm"] == "random_mask_lean"
    assert rep_b["pure_tracked_axioms"] == 0
    assert rep_b["total_kernel_steps"] >= 1
