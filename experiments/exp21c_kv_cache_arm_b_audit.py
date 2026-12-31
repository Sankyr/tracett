"""Experiment 21c: Paired `kv_cache_mode="per_loop"` vs. `"shared_last"` Arm B Audit.

Eval-only check (zero retraining, zero Rust/Lean changes) on our sole 10.87M flagship
`checkpoints/grpo_joint_ab_v3_self_looped_10m.pt` (`wit_policy="latest_1"`, hardened `mask.rs`
+ sound Lean elaborator) sequentially on the RTX 2070 SUPER:

1. `--stage screen`:
   Fast `B = 16` screen (`per_loop` vs. `shared_last`, `R = 2->6`, `max_cmd_tokens = 140`)
   on `souper_52` and `ta_ood_180` to verify VRAM, throughput, and initial signal.

2. `--stage full`:
   Paired Arm B (`BAN` Escalation, `B in {16, 64, 256}`, `R = 2->6`, `max_cmd_tokens = 140`,
   exact `exp20` seed `202707`) comparing `kv_cache_mode="per_loop"` vs. `"shared_last"` across:
     - `souper_52` (`SOUPER_TRANSFER_BENCHMARK`, `n = 52`)
     - `ta_ood_180` (`data/sft_v2/ood_eval_problems.jsonl`, `n = 180`)
     - `lean_105` (`LEAN_EXTENDED_TRANSFER_BENCHMARK`, `n = 105`, strict `0` tracked axioms across ALL solves)
   Computes 95% Wilson CIs and exact paired McNemar's tests (`+b/-c, p`) at every budget `B` for:
     - `per_loop` vs. `shared_last` (both post-Exp 21b)
     - `per_loop` (post-Exp 21b) vs. cached `exp20` Arm B (`checkpoints/exp20_v3_flywheel_and_lemmas.json`)
     - `shared_last` (post-Exp 21b) vs. cached `exp20` Arm B (isolates pure Exp 21b kernel/mask lift!)

3. `--stage souper520_hard`:
   Conditional `B in {16, 64}` paired check on the `320` hard targets (`cost >= 3` / `cross_width`:
   `c_let_dag_sharing` 100 + `cost_ge3_bithacks_ite` 120 + `cross_width_zext_sext_trunc` 100)
   of Exp 21's 520-target Souper suite (`per_loop` vs. `shared_last` AND vs. cached `exp21` `shared_last`).

Incrementally checkpoints all results to `checkpoints/exp21c_kv_cache_arm_b_audit.json`
(never modifying `exp20` or `exp21` JSONs).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from tracett_lm.bridges.llvm_souper import build_llvm_souper_520_benchmark
from tracett_lm.eval.benchmarks.lean_transfer import LEAN_EXTENDED_TRANSFER_BENCHMARK
from tracett_lm.eval.benchmarks.souper import SOUPER_TRANSFER_BENCHMARK
from tracett_lm.eval.metrics import mcnemar_exact, wilson_ci
from tracett_lm.eval.runner import load_eval_problems
from tracett_lm.model.checkpoint import load_checkpoint
from tracett_lm.search.ban_escalation import run_arm_b_ban_escalation

EVAL_SEED = 202707
CKPT_PATH = Path("checkpoints/grpo_joint_ab_v3_self_looped_10m.pt")
EXP20_PATH = Path("checkpoints/exp20_v3_flywheel_and_lemmas.json")
EXP21_PATH = Path("checkpoints/exp21_v1_systems_and_zero_axiom.json")
OUT_JSON = Path("checkpoints/exp21c_kv_cache_arm_b_audit.json")


def _load_state() -> dict[str, Any]:
    if OUT_JSON.exists():
        return json.loads(OUT_JSON.read_text(encoding="utf-8"))
    return {
        "experiment": "exp21c_kv_cache_arm_b_audit",
        "checkpoint": str(CKPT_PATH),
        "wit_policy": "latest_1",
        "num_loops": 2,
        "num_loops_post_ban": 6,
        "max_cmd_tokens": 140,
        "screen_b16": {},
        "arm_b_full": {},
        "paired_full": {},
        "souper520_hard": {},
    }


def _save_state(state: dict[str, Any]) -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(state, indent=2), encoding="utf-8")


def _compact_report(rep: dict[str, Any]) -> dict[str, Any]:
    """Strip large raw token/snapshot strings while preserving every outcome metric."""
    out = dict(rep)
    compact_outcomes: list[dict[str, Any]] = []
    for o in rep.get("problem_outcomes") or []:
        compact_outcomes.append(
            {
                "id": o["id"],
                "family": o["family"],
                "pure_lean": bool(o.get("pure_lean", False)),
                "passed": bool(o["passed"]),
                "steps_to_solve": o.get("steps_to_solve"),
                "total_steps": int(o.get("total_steps", 0)),
                "total_gen_tokens": int(o.get("total_gen_tokens", 0)),
                "ban_escalations": int(o.get("ban_escalations", 0)),
                "eval_calls": int(o.get("eval_calls", 0)),
                "learn_calls": int(o.get("learn_calls", 0)),
                "dup_ban_count": int(o.get("dup_ban_count", 0)),
                "e_term_count": int(o.get("e_term_count", 0)),
                "tracked_axiom_count": int(o.get("tracked_axiom_count", o.get("pure_tracked_axioms", 0))),
                "pure_tracked_axioms": int(o.get("pure_tracked_axioms", 0)),
                "solved_used_eval": bool(o.get("solved_used_eval", False)),
                "solved_used_wit_probe": bool(o.get("solved_used_wit_probe", False)),
                "solved_used_learn": bool(o.get("solved_used_learn", False)),
            }
        )
    out["problem_outcomes"] = compact_outcomes
    return out


def _flags_at_budget(outcomes: list[dict[str, Any]], budget: int, *, strict_zero_axioms: bool = False) -> dict[str, bool]:
    flags: dict[str, bool] = {}
    for o in outcomes:
        ok = bool(o["passed"]) and (o.get("steps_to_solve") is not None) and int(o["steps_to_solve"]) <= budget
        if ok and strict_zero_axioms:
            ax = int(o.get("tracked_axiom_count", o.get("pure_tracked_axioms", 0)))
            if ax > 0:
                ok = False
        flags[o["id"]] = ok
    return flags


def _pair_reports(
    rep_a: dict[str, Any],
    rep_b: dict[str, Any],
    budgets: tuple[int, ...],
    *,
    strict_zero_axioms: bool = False,
) -> dict[str, Any]:
    """Pair `rep_a` (treatment) vs. `rep_b` (baseline) at every budget `B`."""
    ids = [o["id"] for o in rep_a["problem_outcomes"]]
    n = len(ids)
    by_b: dict[str, Any] = {}
    for B in budgets:
        fa = _flags_at_budget(rep_a["problem_outcomes"], B, strict_zero_axioms=strict_zero_axioms)
        fb = _flags_at_budget(rep_b["problem_outcomes"], B, strict_zero_axioms=strict_zero_axioms)
        va = [fa[i] for i in ids]
        vb = [fb[i] for i in ids]
        mc = mcnemar_exact(va, vb)
        ka, kb = sum(va), sum(vb)
        by_b[str(B)] = {
            "budget": B,
            "n": n,
            "a_solved": ka,
            "a_rate": round(ka / max(1, n), 4),
            "a_wilson_95": [round(x, 4) for x in wilson_ci(ka, n)],
            "b_solved": kb,
            "b_rate": round(kb / max(1, n), 4),
            "b_wilson_95": [round(x, 4) for x in wilson_ci(kb, n)],
            "delta_pp": round((ka - kb) / max(1, n) * 100.0, 2),
            "mcnemar_b_gained": mc["b"],
            "mcnemar_c_lost": mc["c"],
            "mcnemar_p": mc["p_value"],
        }
    return {
        "at_budget": by_b,
        "a_dup_ban": int(rep_a.get("total_dup_ban_count", 0)),
        "b_dup_ban": int(rep_b.get("total_dup_ban_count", 0)),
        "a_e_term_rate": float(rep_a.get("e_term_rate", 0.0)),
        "b_e_term_rate": float(rep_b.get("e_term_rate", 0.0)),
        "a_elapsed_s": float(rep_a.get("elapsed_s", 0.0)),
        "b_elapsed_s": float(rep_b.get("elapsed_s", 0.0)),
        "a_steps_per_sec": float(rep_a.get("steps_per_sec", 0.0)),
        "b_steps_per_sec": float(rep_b.get("steps_per_sec", 0.0)),
        "a_peak_vram_gb": float(rep_a.get("peak_vram_gb", 0.0)),
        "b_peak_vram_gb": float(rep_b.get("peak_vram_gb", 0.0)),
    }


def _print_arm_line(tag: str, rep: dict[str, Any], budgets: tuple[int, ...]) -> None:
    n = rep["num_problems"]
    b_str = " ".join(
        f"B{B}={rep['at_budget'][str(B)]['pass_count']:3d}/{n}" for B in budgets
    )
    print(
        f"  [{tag:28s}] {b_str} | dup_ban={rep.get('total_dup_ban_count', 0):3d} "
        f"| E_TERM={rep.get('e_term_rate', 0.0)*100:.2f}% "
        f"| ax={rep.get('total_tracked_axioms', 0)} (pure_ax={rep.get('pure_tracked_axioms', 0)}) "
        f"| {rep['elapsed_s']:.1f}s ({rep['steps_per_sec']:.1f} st/s) | {rep['peak_vram_gb']:.2f}GB",
        flush=True,
    )


def _print_pair_line(label: str, paired: dict[str, Any], budgets: tuple[int, ...]) -> None:
    parts = []
    for B in budgets:
        x = paired["at_budget"][str(B)]
        parts.append(
            f"B{B}: {x['b_solved']}->{x['a_solved']}/{x['n']} ({x['delta_pp']:+.2f}pp, +{x['mcnemar_b_gained']}/-{x['mcnemar_c_lost']}, p={x['mcnemar_p']:.4g})"
        )
    print(f"  [PAIR {label:32s}] " + " | ".join(parts), flush=True)


def run_screen(model: Any, state: dict[str, Any], device: str) -> None:
    print("\n=== Exp 21c Stage 1: Fast B=16 Screen (per_loop vs. shared_last) ===", flush=True)
    jobs = [
        ("souper_52", list(SOUPER_TRANSFER_BENCHMARK), "track_a", 32),
        ("ta_ood_180", load_eval_problems("data/sft_v2/ood_eval_problems.jsonl"), "track_a", 32),
    ]
    screen = state.setdefault("screen_b16", {})
    for suite_key, probs, back, bs in jobs:
        s_entry = screen.setdefault(suite_key, {})
        for kv in ("shared_last", "per_loop"):
            if kv in s_entry:
                _print_arm_line(f"screen {suite_key} {kv} (cached)", s_entry[kv], (16,))
                continue
            rep = run_arm_b_ban_escalation(
                model,
                probs,
                backend=back,
                wit_policy="latest_1",
                budgets=(16,),
                max_cmd_tokens=140,
                device=device,
                seed=EVAL_SEED,
                num_loops=2,
                num_loops_post_ban=6,
                kv_cache_mode=kv,
                batch_problems=bs,
            )
            s_entry[kv] = _compact_report(rep)
            _print_arm_line(f"screen {suite_key} {kv}", s_entry[kv], (16,))
            _save_state(state)
        pair = _pair_reports(s_entry["per_loop"], s_entry["shared_last"], (16,))
        s_entry["paired_per_loop_vs_shared_last"] = pair
        _print_pair_line(f"screen {suite_key} per_loop vs sl", pair, (16,))
        _save_state(state)


def run_full(model: Any, state: dict[str, Any], device: str) -> None:
    print("\n=== Exp 21c Stage 2: Full Paired Arm B (B in {16, 64, 256}, R=2->6) ===", flush=True)
    exp20 = json.loads(EXP20_PATH.read_text(encoding="utf-8"))
    exp20_search = exp20["evals"]["grpo_v3_self_looped_10m"]["search"]

    jobs = [
        ("souper_52", "arm_b_souper_52", list(SOUPER_TRANSFER_BENCHMARK), "track_a", 32, False),
        ("ta_ood_180", "arm_b_ta_ood_180", load_eval_problems("data/sft_v2/ood_eval_problems.jsonl"), "track_a", 32, False),
        ("lean_105", "arm_b_lean_105", list(LEAN_EXTENDED_TRANSFER_BENCHMARK), "lean", 24, True),
    ]
    budgets = (16, 64, 256)
    arm_b_full = state.setdefault("arm_b_full", {})
    paired_full = state.setdefault("paired_full", {})

    for suite_key, exp20_key, probs, back, bs, strict_ax in jobs:
        s_entry = arm_b_full.setdefault(suite_key, {})
        for kv in ("per_loop", "shared_last"):
            if kv in s_entry:
                _print_arm_line(f"{suite_key} {kv} (cached)", s_entry[kv], budgets)
                continue
            rep = run_arm_b_ban_escalation(
                model,
                probs,
                backend=back,
                wit_policy="latest_1",
                budgets=budgets,
                max_cmd_tokens=140,
                device=device,
                seed=EVAL_SEED,
                num_loops=2,
                num_loops_post_ban=6,
                kv_cache_mode=kv,
                batch_problems=bs,
            )
            if strict_ax:
                assert int(rep.get("total_tracked_axioms", 0)) == 0, (
                    f"Strict 0-axiom violation on {suite_key} ({kv}): {rep.get('total_tracked_axioms')}"
                )
            s_entry[kv] = _compact_report(rep)
            _print_arm_line(f"{suite_key} {kv}", s_entry[kv], budgets)
            _save_state(state)

        p_entry = paired_full.setdefault(suite_key, {})
        p_pl_vs_sl = _pair_reports(
            s_entry["per_loop"], s_entry["shared_last"], budgets, strict_zero_axioms=strict_ax
        )
        p_pl_vs_e20 = _pair_reports(
            s_entry["per_loop"], exp20_search[exp20_key], budgets, strict_zero_axioms=strict_ax
        )
        p_sl_vs_e20 = _pair_reports(
            s_entry["shared_last"], exp20_search[exp20_key], budgets, strict_zero_axioms=strict_ax
        )
        p_entry["per_loop_vs_shared_last"] = p_pl_vs_sl
        p_entry["per_loop_vs_exp20"] = p_pl_vs_e20
        p_entry["shared_last_vs_exp20"] = p_sl_vs_e20
        _print_pair_line(f"{suite_key} per_loop vs shared_last", p_pl_vs_sl, budgets)
        _print_pair_line(f"{suite_key} per_loop vs exp20", p_pl_vs_e20, budgets)
        _print_pair_line(f"{suite_key} shared_last vs exp20", p_sl_vs_e20, budgets)
        _save_state(state)


def run_souper520_hard(model: Any, state: dict[str, Any], device: str) -> None:
    print("\n=== Exp 21c Stage 3: Souper 520 Hard Slices (cost>=3 + cross_width, n=320, B=16,64) ===", flush=True)
    all_520 = build_llvm_souper_520_benchmark()
    hard_items = [
        it for it in all_520
        if int(it["gold_cost"]) >= 3 or it["tier"] == "cross_width_zext_sext_trunc"
    ]
    print(f"  Selected {len(hard_items)} hard targets across tiers: c_let_dag_sharing (100), cost_ge3_bithacks_ite (120), cross_width_zext_sext_trunc (100)", flush=True)

    exp21 = json.loads(EXP21_PATH.read_text(encoding="utf-8"))
    exp21_b_out = exp21["souper520_neural_arm_b"]["outcomes"]
    exp21_compat = {
        "num_problems": len(hard_items),
        "problem_outcomes": [
            {
                "id": it["id"],
                "family": it["family"],
                "passed": bool(exp21_b_out[it["id"]]["passed"]),
                "steps_to_solve": exp21_b_out[it["id"]].get("steps_to_solve"),
            }
            for it in hard_items
        ],
    }

    s520 = state.setdefault("souper520_hard", {})
    budgets = (16, 64)
    for kv in ("per_loop", "shared_last"):
        if kv in s520:
            _print_arm_line(f"souper520_hard {kv} (cached)", s520[kv], budgets)
            continue
        rep = run_arm_b_ban_escalation(
            model,
            hard_items,
            backend="track_a",
            wit_policy="latest_1",
            budgets=budgets,
            attempt_turns=12,
            max_bans_per_session=6,
            max_cmd_tokens=140,
            batch_problems=32,
            device=device,
            seed=42,
            num_loops=2,
            num_loops_post_ban=6,
            kv_cache_mode=kv,
        )
        s520[kv] = _compact_report(rep)
        _print_arm_line(f"souper520_hard {kv}", s520[kv], budgets)
        _save_state(state)

    p_pl_vs_sl = _pair_reports(s520["per_loop"], s520["shared_last"], budgets)
    p_pl_vs_e21 = _pair_reports(s520["per_loop"], exp21_compat, budgets)
    s520["paired_per_loop_vs_shared_last"] = p_pl_vs_sl
    s520["paired_per_loop_vs_exp21_shared_last"] = p_pl_vs_e21

    # Per-tier breakdown at B=64
    per_tier: dict[str, Any] = {}
    for tier in ("c_let_dag_sharing", "cost_ge3_bithacks_ite", "cross_width_zext_sext_trunc"):
        t_ids = [it["id"] for it in hard_items if it["tier"] == tier]
        pl_map = _flags_at_budget(s520["per_loop"]["problem_outcomes"], 64)
        sl_map = _flags_at_budget(s520["shared_last"]["problem_outcomes"], 64)
        e21_map = _flags_at_budget(exp21_compat["problem_outcomes"], 64)
        va = [pl_map[i] for i in t_ids]
        vb = [sl_map[i] for i in t_ids]
        ve = [e21_map[i] for i in t_ids]
        mc_sl = mcnemar_exact(va, vb)
        mc_e21 = mcnemar_exact(va, ve)
        per_tier[tier] = {
            "n": len(t_ids),
            "per_loop_b64": sum(va),
            "shared_last_b64": sum(vb),
            "exp21_shared_last_b64": sum(ve),
            "pl_vs_sl_mcnemar": {"b": mc_sl["b"], "c": mc_sl["c"], "p": mc_sl["p_value"]},
            "pl_vs_exp21_mcnemar": {"b": mc_e21["b"], "c": mc_e21["c"], "p": mc_e21["p_value"]},
        }
    s520["per_tier_b64"] = per_tier
    _print_pair_line("souper520_hard per_loop vs sl", p_pl_vs_sl, budgets)
    _print_pair_line("souper520_hard per_loop vs e21", p_pl_vs_e21, budgets)
    for tier, td in per_tier.items():
        print(
            f"    tier {tier:28s}: exp21={td['exp21_shared_last_b64']:2d} | sl={td['shared_last_b64']:2d} "
            f"| per_loop={td['per_loop_b64']:2d}/{td['n']} "
            f"(vs sl +{td['pl_vs_sl_mcnemar']['b']}/-{td['pl_vs_sl_mcnemar']['c']} p={td['pl_vs_sl_mcnemar']['p']:.4g})",
            flush=True,
        )
    _save_state(state)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--stage",
        choices=("screen", "full", "souper520_hard", "all"),
        default="screen",
    )
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    state = _load_state()
    print(f"[Exp 21c] Loading {CKPT_PATH} on {device} (stage={args.stage})...", flush=True)
    model, _ = load_checkpoint(CKPT_PATH, device=device)
    model.eval()

    if args.stage in ("screen", "all"):
        run_screen(model, state, device)
    if args.stage in ("full", "all"):
        run_full(model, state, device)
    if args.stage in ("souper520_hard", "all"):
        run_souper520_hard(model, state, device)
    print(f"\n[Exp 21c] Saved checkpointed results to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
