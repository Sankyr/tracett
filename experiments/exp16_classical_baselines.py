"""Experiment 16: Classical Non-Neural & Uniform Random-Search Oracle Baselines (Phase 7.1 Step 1).

Runs CPU-only non-neural baselines across:
  - Track-A Frozen OOD 180 (`data/sft_v2/ood_eval_problems.jsonl`)
  - LLVM / Souper 52 (`SOUPER_TRANSFER_BENCHMARK`)
  - Track-B Frozen OOD 180 (`data/track_b_v1/ood_eval_problems.jsonl`)
  - Lean Extended 105 (`LEAN_EXTENDED_TRANSFER_BENCHMARK`, strict 0 pure axioms)

Pairs every baseline against hardened `9.71M` & `28.4M` Arm B (`exp15b` on Lean 105;
`exp14b`/`exp15` on Track-A OOD, Track-B OOD, and Souper 52) at BOTH exact kernel-step
budgets (`B ∈ {16, 64, 256}`) and matched wall-clock time (`T ∈ {0.5s, 2.0s, 10.0s}`),
with AST cost-tier crossover breakdowns (`cost<=2`, `cost==3`, `cost>=4/let/app/cw`),
95% Wilson CIs, and exact paired McNemar's tests.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tracett_lm.baselines.classical import (
    DEFAULT_WALLCLOCK_LIMITS,
    classify_track_a_cost_tier,
    run_classical_track_a_budgeted,
    run_classical_track_a_oe_wallclock,
    run_classical_track_b_bfs,
    run_random_mask_search,
)
from tracett_lm.eval.benchmarks.lean_transfer import LEAN_EXTENDED_TRANSFER_BENCHMARK
from tracett_lm.eval.benchmarks.souper import SOUPER_TRANSFER_BENCHMARK
from tracett_lm.eval.metrics import (
    compare_outcomes_paired,
    load_json,
    outcomes_at_budget,
    save_json,
    wilson_ci,
)
from tracett_lm.eval.runner import load_eval_problems
from tracett_lm.search.types import DEFAULT_BUDGETS


OUT_JSON = Path("checkpoints/exp16_classical_baselines.json")
SEED = 42


def _outcomes_at_wallclock(outcomes: list[dict[str, Any]], tl_s: float) -> list[dict[str, Any]]:
    return [
        {
            "id": o["id"],
            "family": o["family"],
            "passed": bool(
                o["passed"]
                and o.get("time_to_solve_s") is not None
                and float(o["time_to_solve_s"]) <= tl_s
            ),
        }
        for o in outcomes
    ]


def _neural_cost_tier_breakdown(
    problems: list[dict[str, Any]],
    neural_rep: dict[str, Any],
    *,
    budgets: tuple[int, ...] = DEFAULT_BUDGETS,
) -> dict[str, Any]:
    tier_map = {p["id"]: classify_track_a_cost_tier(p)["tier"] for p in problems}
    tiers = ("cost<=2", "cost==3", "cost>=4/let/app/cw")
    out: dict[str, Any] = {}
    for tier in tiers:
        t_rows = [o for o in neural_rep["problem_outcomes"] if tier_map.get(o["id"]) == tier]
        if not t_rows:
            continue
        entry: dict[str, Any] = {"num_problems": len(t_rows)}
        for B in budgets:
            k = sum(
                1 for o in t_rows if o["passed"] and o.get("steps_to_solve") is not None and int(o["steps_to_solve"]) <= B
            )
            lo, hi = wilson_ci(k, len(t_rows))
            entry[str(B)] = {
                "pass_count": k,
                "pass_rate": round(k / len(t_rows), 6),
                "wilson_95": [round(lo, 4), round(hi, 4)],
            }
        out[tier] = entry
    return out


def _pair_vs_neural_arm_b(
    classical_rep: dict[str, Any],
    neural_rep: dict[str, Any],
    *,
    classical_label: str,
    neural_label: str,
    budgets: tuple[int, ...] = DEFAULT_BUDGETS,
    wallclock_limits: tuple[float, ...] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {"at_budget": {}}
    for B in budgets:
        oc = outcomes_at_budget(classical_rep["problem_outcomes"], B)
        on = outcomes_at_budget(neural_rep["problem_outcomes"], B)
        out["at_budget"][str(B)] = compare_outcomes_paired(
            on, oc, label_a=neural_label, label_b=classical_label
        )
    if wallclock_limits is not None:
        out["at_wallclock_vs_neural_b256"] = {}
        on256 = outcomes_at_budget(neural_rep["problem_outcomes"], 256)
        neural_avg_s = round(float(neural_rep.get("elapsed_s", 0.0)) / max(1, neural_rep["num_problems"]), 3)
        out["neural_avg_s_per_problem"] = neural_avg_s
        for tl in wallclock_limits:
            oc_t = _outcomes_at_wallclock(classical_rep["problem_outcomes"], tl)
            out["at_wallclock_vs_neural_b256"][f"{tl}s"] = compare_outcomes_paired(
                on256, oc_t, label_a=f"{neural_label}_b256", label_b=f"{classical_label}_{tl}s"
            )
    return out


def main() -> None:
    results = load_json(OUT_JSON)
    results.setdefault(
        "meta",
        {
            "budgets": list(DEFAULT_BUDGETS),
            "wallclock_limits_s": list(DEFAULT_WALLCLOCK_LIMITS),
            "wit_policy": "latest_1",
            "seed": SEED,
        },
    )
    results.setdefault("benchmarks", {})
    results.setdefault("neural_cost_tiers", {})
    results.setdefault("paired_vs_arm_b", {})

    ta_ood_180 = load_eval_problems("data/sft_v2/ood_eval_problems.jsonl")
    souper_52 = list(SOUPER_TRANSFER_BENCHMARK)
    tb_ood_180 = load_eval_problems("data/track_b_v1/ood_eval_problems.jsonl")
    lean_105 = list(LEAN_EXTENDED_TRANSFER_BENCHMARK)

    # 1. Souper 52 (Track A)
    s52_sec = results["benchmarks"].setdefault("souper_52", {})
    print("\n================ [Exp 16 1/4] Souper 52 (Track A) ================", flush=True)
    if "classical_budgeted" not in s52_sec:
        rep = run_classical_track_a_budgeted(souper_52, budgets=DEFAULT_BUDGETS)
        s52_sec["classical_budgeted"] = rep
        save_json(OUT_JSON, results)
    rep = s52_sec["classical_budgeted"]
    print(
        f"  [Souper 52 Budgeted ] B=16:{rep['at_budget']['16']['pass_count']} "
        f"B=64:{rep['at_budget']['64']['pass_count']} B=256:{rep['at_budget']['256']['pass_count']}/52 "
        f"({rep['elapsed_s']}s)",
        flush=True,
    )

    if "classical_oe_wallclock" not in s52_sec:
        rep = run_classical_track_a_oe_wallclock(souper_52, time_limits_s=DEFAULT_WALLCLOCK_LIMITS)
        s52_sec["classical_oe_wallclock"] = rep
        save_json(OUT_JSON, results)
    rep = s52_sec["classical_oe_wallclock"]
    print(
        f"  [Souper 52 OE WallCl] 0.5s:{rep['at_wallclock']['0.5s']['pass_count']} "
        f"2.0s:{rep['at_wallclock']['2.0s']['pass_count']} 10.0s:{rep['at_wallclock']['10.0s']['pass_count']}/52 "
        f"(cands={rep['total_candidates_evaluated']:,}, z3={rep['total_z3_checks']}, {rep['elapsed_s']}s)",
        flush=True,
    )

    if "random_mask" not in s52_sec:
        rep = run_random_mask_search(souper_52, backend="track_a", budgets=DEFAULT_BUDGETS, seed=SEED)
        s52_sec["random_mask"] = rep
        save_json(OUT_JSON, results)
    rep = s52_sec["random_mask"]
    print(
        f"  [Souper 52 RandMask ] B=16:{rep['at_budget']['16']['pass_count']} "
        f"B=64:{rep['at_budget']['64']['pass_count']} B=256:{rep['at_budget']['256']['pass_count']}/52 "
        f"({rep['elapsed_s']}s)",
        flush=True,
    )

    # 2. Track-A OOD 180
    ta_sec = results["benchmarks"].setdefault("track_a_ood_180", {})
    print("\n================ [Exp 16 2/4] Track-A OOD 180 (Track A) ================", flush=True)
    if "classical_budgeted" not in ta_sec:
        rep = run_classical_track_a_budgeted(ta_ood_180, budgets=DEFAULT_BUDGETS)
        ta_sec["classical_budgeted"] = rep
        save_json(OUT_JSON, results)
    rep = ta_sec["classical_budgeted"]
    print(
        f"  [TA OOD 180 Budgeted] B=16:{rep['at_budget']['16']['pass_count']} "
        f"B=64:{rep['at_budget']['64']['pass_count']} B=256:{rep['at_budget']['256']['pass_count']}/180 "
        f"({rep['elapsed_s']}s)",
        flush=True,
    )

    if "classical_oe_wallclock" not in ta_sec:
        rep = run_classical_track_a_oe_wallclock(ta_ood_180, time_limits_s=DEFAULT_WALLCLOCK_LIMITS)
        ta_sec["classical_oe_wallclock"] = rep
        save_json(OUT_JSON, results)
    rep = ta_sec["classical_oe_wallclock"]
    print(
        f"  [TA OOD 180 OE WallC] 0.5s:{rep['at_wallclock']['0.5s']['pass_count']} "
        f"2.0s:{rep['at_wallclock']['2.0s']['pass_count']} 10.0s:{rep['at_wallclock']['10.0s']['pass_count']}/180 "
        f"(cands={rep['total_candidates_evaluated']:,}, z3={rep['total_z3_checks']}, {rep['elapsed_s']}s)",
        flush=True,
    )

    if "random_mask" not in ta_sec:
        rep = run_random_mask_search(ta_ood_180, backend="track_a", budgets=DEFAULT_BUDGETS, seed=SEED)
        ta_sec["random_mask"] = rep
        save_json(OUT_JSON, results)
    rep = ta_sec["random_mask"]
    print(
        f"  [TA OOD 180 RandMask] B=16:{rep['at_budget']['16']['pass_count']} "
        f"B=64:{rep['at_budget']['64']['pass_count']} B=256:{rep['at_budget']['256']['pass_count']}/180 "
        f"({rep['elapsed_s']}s)",
        flush=True,
    )

    # 3. Lean Extended 105 (Track B, strict 0 pure axioms)
    l105_sec = results["benchmarks"].setdefault("lean_extended_105", {})
    print("\n================ [Exp 16 3/4] Lean Extended 105 (Track B, 0 pure ax) ================", flush=True)
    if "classical_bfs" not in l105_sec:
        rep = run_classical_track_b_bfs(lean_105, budgets=DEFAULT_BUDGETS, time_limits_s=DEFAULT_WALLCLOCK_LIMITS)
        l105_sec["classical_bfs"] = rep
        save_json(OUT_JSON, results)
    rep = l105_sec["classical_bfs"]
    print(
        f"  [Lean 105 Rule BFS  ] B=16:{rep['at_budget']['16']['pass_count']} "
        f"B=64:{rep['at_budget']['64']['pass_count']} B=256:{rep['at_budget']['256']['pass_count']}/105 "
        f"| 0.5s:{rep['at_wallclock']['0.5s']['pass_count']} 2.0s:{rep['at_wallclock']['2.0s']['pass_count']} "
        f"10.0s:{rep['at_wallclock']['10.0s']['pass_count']} | pure_0ax={rep['pure_lean_passed_0ax']}/89 "
        f"viol={rep['pure_tracked_axioms']} ({rep['elapsed_s']}s)",
        flush=True,
    )

    if "random_mask" not in l105_sec:
        rep = run_random_mask_search(lean_105, backend="lean", budgets=DEFAULT_BUDGETS, seed=SEED)
        l105_sec["random_mask"] = rep
        save_json(OUT_JSON, results)
    rep = l105_sec["random_mask"]
    print(
        f"  [Lean 105 RandMask  ] B=16:{rep['at_budget']['16']['pass_count']} "
        f"B=64:{rep['at_budget']['64']['pass_count']} B=256:{rep['at_budget']['256']['pass_count']}/105 "
        f"| viol={rep['pure_tracked_axioms']} ({rep['elapsed_s']}s)",
        flush=True,
    )

    # 4. Track-B OOD 180 (Track B)
    tb_sec = results["benchmarks"].setdefault("track_b_ood_180", {})
    print("\n================ [Exp 16 4/4] Track-B OOD 180 (Track B) ================", flush=True)
    if "classical_bfs" not in tb_sec:
        rep = run_classical_track_b_bfs(tb_ood_180, budgets=DEFAULT_BUDGETS, time_limits_s=DEFAULT_WALLCLOCK_LIMITS)
        tb_sec["classical_bfs"] = rep
        save_json(OUT_JSON, results)
    rep = tb_sec["classical_bfs"]
    print(
        f"  [TB OOD 180 Rule BFS] B=16:{rep['at_budget']['16']['pass_count']} "
        f"B=64:{rep['at_budget']['64']['pass_count']} B=256:{rep['at_budget']['256']['pass_count']}/180 "
        f"| 0.5s:{rep['at_wallclock']['0.5s']['pass_count']} 2.0s:{rep['at_wallclock']['2.0s']['pass_count']} "
        f"10.0s:{rep['at_wallclock']['10.0s']['pass_count']} ({rep['elapsed_s']}s)",
        flush=True,
    )

    if "random_mask" not in tb_sec:
        rep = run_random_mask_search(tb_ood_180, backend="lean", budgets=DEFAULT_BUDGETS, seed=SEED)
        tb_sec["random_mask"] = rep
        save_json(OUT_JSON, results)
    rep = tb_sec["random_mask"]
    print(
        f"  [TB OOD 180 RandMask] B=16:{rep['at_budget']['16']['pass_count']} "
        f"B=64:{rep['at_budget']['64']['pass_count']} B=256:{rep['at_budget']['256']['pass_count']}/180 "
        f"({rep['elapsed_s']}s)",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Paired Comparisons vs. Hardened 9.71M & 28.4M Arm B + Cost-Tier Crossover
    # ------------------------------------------------------------------
    e14b = json.loads(Path("checkpoints/exp14b_v2_search_and_k4.json").read_text(encoding="utf-8"))
    e15 = json.loads(Path("checkpoints/exp15_scaling_and_search.json").read_text(encoding="utf-8"))
    e15b = json.loads(Path("checkpoints/exp15b_mask_hardening.json").read_text(encoding="utf-8"))

    arm_b_10m_ta = e14b["search_benchmarks"]["track_a_ood_180"]["arm_b_ban_escalation"]
    arm_b_28m_ta = e15["search_28m"]["track_a_ood_180"]["arm_b_ban_escalation"]
    arm_b_10m_s52 = e14b["search_benchmarks"]["souper_52"]["arm_b_ban_escalation"]
    arm_b_28m_s52 = e15["search_28m"]["souper_52"]["arm_b_ban_escalation"]
    arm_b_28m_tb = e15["search_28m"]["track_b_ood_180"]["arm_b_ban_escalation"]
    # Use hardened exp15b anchors for Lean Extended 105!
    arm_b_10m_l105 = e15b["search_lean_105"]["grpo_10m_v2"]["arm_b_ban_escalation"]
    arm_b_28m_l105 = e15b["search_lean_105"]["grpo_28m_v2"]["arm_b_ban_escalation"]

    results["neural_cost_tiers"] = {
        "track_a_ood_180": {
            "arm_b_10m": _neural_cost_tier_breakdown(ta_ood_180, arm_b_10m_ta),
            "arm_b_28m": _neural_cost_tier_breakdown(ta_ood_180, arm_b_28m_ta),
        },
        "souper_52": {
            "arm_b_10m": _neural_cost_tier_breakdown(souper_52, arm_b_10m_s52),
            "arm_b_28m": _neural_cost_tier_breakdown(souper_52, arm_b_28m_s52),
        },
    }

    results["paired_vs_arm_b"] = {
        "souper_52": {
            "10m_vs_budgeted": _pair_vs_neural_arm_b(s52_sec["classical_budgeted"], arm_b_10m_s52, classical_label="classical_budgeted", neural_label="10m_arm_b"),
            "28m_vs_budgeted": _pair_vs_neural_arm_b(s52_sec["classical_budgeted"], arm_b_28m_s52, classical_label="classical_budgeted", neural_label="28m_arm_b"),
            "10m_vs_oe_wallclock": _pair_vs_neural_arm_b(s52_sec["classical_oe_wallclock"], arm_b_10m_s52, classical_label="classical_oe", neural_label="10m_arm_b", wallclock_limits=DEFAULT_WALLCLOCK_LIMITS),
            "28m_vs_oe_wallclock": _pair_vs_neural_arm_b(s52_sec["classical_oe_wallclock"], arm_b_28m_s52, classical_label="classical_oe", neural_label="28m_arm_b", wallclock_limits=DEFAULT_WALLCLOCK_LIMITS),
            "10m_vs_random": _pair_vs_neural_arm_b(s52_sec["random_mask"], arm_b_10m_s52, classical_label="random_mask", neural_label="10m_arm_b"),
        },
        "track_a_ood_180": {
            "10m_vs_budgeted": _pair_vs_neural_arm_b(ta_sec["classical_budgeted"], arm_b_10m_ta, classical_label="classical_budgeted", neural_label="10m_arm_b"),
            "28m_vs_budgeted": _pair_vs_neural_arm_b(ta_sec["classical_budgeted"], arm_b_28m_ta, classical_label="classical_budgeted", neural_label="28m_arm_b"),
            "10m_vs_oe_wallclock": _pair_vs_neural_arm_b(ta_sec["classical_oe_wallclock"], arm_b_10m_ta, classical_label="classical_oe", neural_label="10m_arm_b", wallclock_limits=DEFAULT_WALLCLOCK_LIMITS),
            "28m_vs_oe_wallclock": _pair_vs_neural_arm_b(ta_sec["classical_oe_wallclock"], arm_b_28m_ta, classical_label="classical_oe", neural_label="28m_arm_b", wallclock_limits=DEFAULT_WALLCLOCK_LIMITS),
            "10m_vs_random": _pair_vs_neural_arm_b(ta_sec["random_mask"], arm_b_10m_ta, classical_label="random_mask", neural_label="10m_arm_b"),
        },
        "lean_extended_105": {
            "10m_hardened_vs_bfs": _pair_vs_neural_arm_b(l105_sec["classical_bfs"], arm_b_10m_l105, classical_label="classical_bfs", neural_label="10m_hardened_arm_b", wallclock_limits=DEFAULT_WALLCLOCK_LIMITS),
            "28m_hardened_vs_bfs": _pair_vs_neural_arm_b(l105_sec["classical_bfs"], arm_b_28m_l105, classical_label="classical_bfs", neural_label="28m_hardened_arm_b", wallclock_limits=DEFAULT_WALLCLOCK_LIMITS),
            "28m_hardened_vs_random": _pair_vs_neural_arm_b(l105_sec["random_mask"], arm_b_28m_l105, classical_label="random_mask", neural_label="28m_hardened_arm_b"),
        },
        "track_b_ood_180": {
            "28m_vs_bfs": _pair_vs_neural_arm_b(tb_sec["classical_bfs"], arm_b_28m_tb, classical_label="classical_bfs", neural_label="28m_arm_b", wallclock_limits=DEFAULT_WALLCLOCK_LIMITS),
            "28m_vs_random": _pair_vs_neural_arm_b(tb_sec["random_mask"], arm_b_28m_tb, classical_label="random_mask", neural_label="28m_arm_b"),
        },
    }
    save_json(OUT_JSON, results)
    print(f"\nSaved complete Experiment 16 results to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
