"""Experiment 15b: Before/After Mask Hardening GPU Evaluation & 6-Mode Failure Audit.

Evaluates the existing frozen flagships (zero new training):
  - checkpoints/grpo_joint_ab_v2_plain_12l_256d.pt  (9.71M)
  - checkpoints/grpo_joint_ab_v2_plain_16l_384d.pt  (28.4M)
greedily (k=1, T=0.0, wit_policy="latest_1") on:
  - Lean Extended 105 (strict 0 pure axioms on PURE_LEAN_TRANSFER_FAMILIES)
  - Souper 52
  - Track-A Frozen OOD 180

Compares head-to-head against cached pre-hardening outcomes from
checkpoints/exp14_phase63_results.json and checkpoints/exp15_scaling_and_search.json
with 95% Wilson CIs, exact paired McNemar's tests, E_TERM / non_mutating_cap /
cross-track bleed / hex-spiral / invalid-BACK deltas, and failure-mode counts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import torch
import tracett_core

from tracett_lm.eval.benchmarks.lean_transfer import (
    LEAN_EXTENDED_TRANSFER_BENCHMARK,
    PURE_LEAN_TRANSFER_FAMILIES,
)
from tracett_lm.eval.benchmarks.souper import SOUPER_TRANSFER_BENCHMARK
from tracett_lm.eval.metrics import (
    compare_outcomes_paired,
    mcnemar_exact,
    outcomes_at_budget,
    save_json,
    wilson_ci,
)
from tracett_lm.eval.runner import load_eval_problems
from tracett_lm.model import load_checkpoint
from tracett_lm.search import (
    run_arm_a_best_of_n,
    run_arm_b_ban_escalation,
    run_arm_c_bfs_tree,
)
from tracett_lm.search.types import has_surviving_zone2_learn
from tracett_lm.tokens import BACK_ID, EVAL_ID, LEARN_ID, NEWLINE_ID, STEP_ID
from tracett_lm.train.rollouts import EpisodeRollout, collect_batched_rollouts


OUT_JSON = Path("checkpoints/exp15b_mask_hardening.json")
SEED = 42  # Matches exp14 / exp15 greedy eval default seed

TRACK_A_ONLY_TOKS = {
    tracett_core.py_tokenize(s)[0]
    for s in ("STEP", "c_var", "c_const", "c_let", "c_op", "c_app", "Code", "run", "cost")
}
LANGLE_ID = tracett_core.py_tokenize("<10>")[0]
RANGLE_ID = tracett_core.py_tokenize("<10>")[-1]


def _has_unclosed_angle(toks: list[int]) -> bool:
    opened = False
    for t in toks:
        if t == LANGLE_ID:
            opened = True
        elif t == RANGLE_ID:
            opened = False
    return opened


def _eval_suite_with_diagnostics(
    model: Any,
    problems: list[dict[str, Any]],
    *,
    backend: str,
    max_turns: int,
    max_cmd_tokens: int = 140,
    batch_problems: int = 16,
    device: str = "cuda",
    wit_policy: str = "latest_1",
    seed: int = SEED,
) -> dict[str, Any]:
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.perf_counter()

    all_eps: list[EpisodeRollout] = []
    for start in range(0, len(problems), batch_problems):
        chunk = problems[start : start + batch_problems]
        groups = collect_batched_rollouts(
            model,
            chunk,
            group_size=1,
            temperature=0.0,
            top_p=1.0,
            max_turns=max_turns,
            max_cmd_tokens=max_cmd_tokens,
            device=device,
            seed=seed + start,
            use_mask=True,
            backend=backend,
            wit_policy=wit_policy,
        )
        for g in groups:
            all_eps.append(g[0])

    elapsed_s = round(time.perf_counter() - t0, 2)
    peak_vram_gb = round(torch.cuda.max_memory_allocated(dev) / 1e9, 3) if dev.type == "cuda" else 0.0
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    outcomes: list[dict[str, Any]] = []
    by_family: dict[str, list[bool]] = {}
    total_turns = 0
    total_e_term = 0
    episodes_with_e_term = 0
    non_mutating_cap_terms = 0
    cross_track_bleed_turns = 0
    cross_track_bleed_eps = 0
    invalid_back_e_term_turns = 0
    hex_spiral_turns = 0
    total_dup_ban = 0
    total_back = 0
    eps_with_back = 0
    back_recovered = 0
    peak_toks_sum = 0
    solved_turns_sum = 0

    # Lean-specific audit counters
    pure_total = 0
    pure_0ax = 0
    pure_via_smt = 0
    hybrid_total = 0
    hybrid_solved = 0
    mid_branch_learn_eps = 0
    mid_branch_learn_solved = 0

    # Track-A EVAL telemetry
    eval_eps = 0
    eval_solved_eps = 0

    # Unsolved failure categorization
    failure_reasons: dict[str, int] = {}
    sample_failures: list[dict[str, Any]] = []

    for prob, ep in zip(problems, all_eps):
        fam = ep.family
        is_pure = backend == "lean" and fam in PURE_LEAN_TRANSFER_FAMILIES
        strict_passed = bool(ep.succeeded and (not is_pure or ep.tracked_axiom_count == 0))

        if backend == "lean":
            if is_pure:
                pure_total += 1
                if ep.succeeded:
                    if ep.tracked_axiom_count == 0:
                        pure_0ax += 1
                    else:
                        pure_via_smt += 1
            else:
                hybrid_total += 1
                if ep.succeeded:
                    hybrid_solved += 1

        used_learn = any(t.cmd_tokens and t.cmd_tokens[0] == LEARN_ID for t in ep.turns)
        surviving_learn = bool(strict_passed and has_surviving_zone2_learn(ep.final_snapshot))
        if used_learn:
            mid_branch_learn_eps += 1
        if surviving_learn:
            mid_branch_learn_solved += 1

        used_eval = any(t.cmd_tokens and t.cmd_tokens[0] == EVAL_ID for t in ep.turns)
        if used_eval:
            eval_eps += 1
            if strict_passed:
                eval_solved_eps += 1

        ep_turns = len(ep.turns)
        total_turns += ep_turns
        total_e_term += ep.e_term_count
        if ep.e_term_count > 0:
            episodes_with_e_term += 1
        early_non_mut = bool((not ep.succeeded) and ep.terminated and ep_turns < max_turns)
        if early_non_mut:
            non_mutating_cap_terms += 1

        ep_bleed = 0
        ep_invalid_back = 0
        ep_hex_spiral = 0
        ep_fails_by_code: dict[str, int] = {}
        for tr in ep.turns:
            cmd_no_nl = [t for t in tr.cmd_tokens if t != NEWLINE_ID]
            if backend == "lean" and any(t in TRACK_A_ONLY_TOKS for t in cmd_no_nl):
                ep_bleed += 1
            if cmd_no_nl and cmd_no_nl[0] == BACK_ID and tr.reply_text.startswith("FAIL E_TERM"):
                ep_invalid_back += 1
            if backend == "track_a" and len(cmd_no_nl) >= max_cmd_tokens - 1 and _has_unclosed_angle(cmd_no_nl):
                ep_hex_spiral += 1
            if tr.reply_text.startswith("FAIL "):
                parts = tr.reply_text.split()
                code = parts[1] if len(parts) >= 2 else "FAIL"
                ep_fails_by_code[code] = ep_fails_by_code.get(code, 0) + 1

        cross_track_bleed_turns += ep_bleed
        if ep_bleed > 0:
            cross_track_bleed_eps += 1
        invalid_back_e_term_turns += ep_invalid_back
        hex_spiral_turns += ep_hex_spiral

        total_dup_ban += ep.dup_ban_count
        total_back += ep.back_count
        if ep.had_back:
            eps_with_back += 1
            if strict_passed:
                back_recovered += 1
        peak_toks_sum += ep.peak_prompt_tokens
        if strict_passed:
            solved_turns_sum += ep_turns

        by_family.setdefault(fam, []).append(strict_passed)

        # Categorize remaining failures
        fail_cat = None
        if not strict_passed:
            if ep_bleed > 0:
                fail_cat = "cross_track_bleed"
            elif ep_hex_spiral > 0:
                fail_cat = "hex_spiral"
            elif ep_invalid_back > 0:
                fail_cat = "invalid_back_e_term"
            elif ep.dup_ban_count >= 2:
                fail_cat = "dup_ban_repetition_loop"
            elif early_non_mut:
                dom_err = max(ep_fails_by_code.items(), key=lambda kv: kv[1])[0] if ep_fails_by_code else "NON_MUT"
                fail_cat = f"early_non_mut_cap_{dom_err}"
            elif ep.had_back:
                fail_cat = "back_exhausted_max_turns"
            else:
                dom_err = max(ep_fails_by_code.items(), key=lambda kv: kv[1])[0] if ep_fails_by_code else "NO_QED"
                fail_cat = f"unsolved_{dom_err}"
            failure_reasons[fail_cat] = failure_reasons.get(fail_cat, 0) + 1
            if len(sample_failures) < 12:
                sample_failures.append(
                    {
                        "id": ep.problem_id,
                        "family": fam,
                        "category": fail_cat,
                        "turns": ep_turns,
                        "terminated": ep.terminated,
                        "e_term_count": ep.e_term_count,
                        "dup_ban_count": ep.dup_ban_count,
                        "had_back": ep.had_back,
                        "fails_by_code": ep_fails_by_code,
                        "last_cmd": tracett_core.py_detokenize(
                            [t for t in ep.turns[-1].cmd_tokens if t != NEWLINE_ID]
                        ) if ep.turns else "",
                        "last_reply": ep.turns[-1].reply_text if ep.turns else "",
                    }
                )

        outcomes.append(
            {
                "id": ep.problem_id,
                "family": fam,
                "passed": strict_passed,
                "pass_count": 1 if strict_passed else 0,
                "k": 1,
                "e_term_count": ep.e_term_count,
                "dup_ban_count": ep.dup_ban_count,
                "had_back": ep.had_back,
                "back_count": ep.back_count,
                "peak_prompt_tokens": ep.peak_prompt_tokens,
                "turns_ep0": ep_turns,
                "terminated": ep.terminated,
                "early_non_mutating_cap": early_non_mut,
                "tracked_axiom_count": ep.tracked_axiom_count,
                "used_mid_branch_learn": surviving_learn,
                "cross_track_bleed_turns": ep_bleed,
                "invalid_back_e_term_turns": ep_invalid_back,
                "hex_spiral_turns": ep_hex_spiral,
                "failure_category": fail_cat,
            }
        )

    n = len(outcomes)
    p_cnt = sum(1 for o in outcomes if o["passed"])
    lo, hi = wilson_ci(p_cnt, n)
    per_fam_summary = {}
    for fam, flags in sorted(by_family.items()):
        fc = sum(flags)
        fn = len(flags)
        flo, fhi = wilson_ci(fc, fn)
        per_fam_summary[fam] = {
            "pass_count": fc,
            "num_problems": fn,
            "pass@1": fc / max(1, fn),
            "wilson_95": [round(flo, 4), round(fhi, 4)],
        }

    out: dict[str, Any] = {
        "num_problems": n,
        "pass_count": p_cnt,
        "pass@1": p_cnt / max(1, n),
        "wilson_95": [round(lo, 4), round(hi, 4)],
        "total_turns": total_turns,
        "e_term_turns": total_e_term,
        "e_term_rate": total_e_term / max(1, total_turns),
        "episodes_with_e_term": episodes_with_e_term,
        "non_mutating_cap_terminations": non_mutating_cap_terms,
        "cross_track_bleed_turns": cross_track_bleed_turns,
        "cross_track_bleed_eps": cross_track_bleed_eps,
        "invalid_back_e_term_turns": invalid_back_e_term_turns,
        "hex_spiral_turns": hex_spiral_turns,
        "dup_ban_count": total_dup_ban,
        "back_count": total_back,
        "episodes_with_back": eps_with_back,
        "back_recovery_rate": back_recovered / max(1, eps_with_back),
        "avg_peak_prompt_tokens": peak_toks_sum / max(1, n),
        "avg_turns_solved": solved_turns_sum / max(1, p_cnt),
        "elapsed_s": elapsed_s,
        "peak_vram_gb": peak_vram_gb,
        "per_family": per_fam_summary,
        "failure_reasons": dict(sorted(failure_reasons.items(), key=lambda kv: -kv[1])),
        "sample_failures": sample_failures,
        "problem_outcomes": outcomes,
    }
    if backend == "lean":
        out["zero_axiom_audit"] = {
            "pure_total": pure_total,
            "pure_0ax": pure_0ax,
            "pure_via_smt": pure_via_smt,
            "hybrid_total": hybrid_total,
            "hybrid_solved": hybrid_solved,
            "mid_branch_learn_eps": mid_branch_learn_eps,
            "mid_branch_learn_solved": mid_branch_learn_solved,
        }
    else:
        out["eval_telemetry"] = {
            "eval_eps": eval_eps,
            "eval_solved_eps": eval_solved_eps,
        }
    return out


def _summarize_before_cached(cached_block: dict[str, Any], max_turns: int) -> dict[str, Any]:
    outcomes = cached_block["problem_outcomes"]
    n = len(outcomes)
    p_cnt = sum(1 for o in outcomes if o["passed"])
    e_term_turns = sum(int(o.get("e_term_count", 0)) for o in outcomes)
    total_turns = sum(int(o.get("turns_ep0", 0)) for o in outcomes)
    eps_with_e_term = sum(1 for o in outcomes if int(o.get("e_term_count", 0)) > 0)
    early_non_mut = sum(
        1 for o in outcomes if (not o["passed"]) and int(o.get("turns_ep0", max_turns)) < max_turns
    )
    dup_ban = sum(int(o.get("dup_ban_count", 0)) for o in outcomes)
    avg_peak = sum(float(o.get("peak_prompt_tokens", 0)) for o in outcomes) / max(1, n)
    lo, hi = wilson_ci(p_cnt, n)
    return {
        "num_problems": n,
        "pass_count": p_cnt,
        "pass@1": p_cnt / max(1, n),
        "wilson_95": [round(lo, 4), round(hi, 4)],
        "total_turns": total_turns,
        "e_term_turns": e_term_turns,
        "e_term_rate": float(cached_block.get("e_term_rate", e_term_turns / max(1, total_turns))),
        "episodes_with_e_term": eps_with_e_term,
        "non_mutating_cap_terminations": early_non_mut,
        "dup_ban_count": dup_ban,
        "avg_peak_prompt_tokens": avg_peak,
        "problem_outcomes": outcomes,
    }


def _pair_before_after(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    b_map = {o["id"]: bool(o["passed"]) for o in before["problem_outcomes"]}
    a_map = {o["id"]: bool(o["passed"]) for o in after["problem_outcomes"]}
    ids = [o["id"] for o in after["problem_outcomes"] if o["id"] in b_map]
    # mcnemar_exact(after, before): b = gained (after=1, before=0), c = lost (after=0, before=1)
    paired = mcnemar_exact([a_map[pid] for pid in ids], [b_map[pid] for pid in ids])
    gained_ids = [pid for pid in ids if a_map[pid] and not b_map[pid]]
    lost_ids = [pid for pid in ids if (not a_map[pid]) and b_map[pid]]
    return {
        "n": len(ids),
        "before_pass": before["pass_count"],
        "after_pass": after["pass_count"],
        "delta_pass": after["pass_count"] - before["pass_count"],
        "gained_b": paired["b"],
        "lost_c": paired["c"],
        "mcnemar_p": paired["p_value"],
        "gained_ids": gained_ids,
        "lost_ids": lost_ids,
        "before_e_term_turns": before["e_term_turns"],
        "after_e_term_turns": after["e_term_turns"],
        "before_e_term_rate": round(before["e_term_rate"], 6),
        "after_e_term_rate": round(after["e_term_rate"], 6),
        "before_episodes_with_e_term": before["episodes_with_e_term"],
        "after_episodes_with_e_term": after["episodes_with_e_term"],
        "before_non_mutating_cap": before["non_mutating_cap_terminations"],
        "after_non_mutating_cap": after["non_mutating_cap_terminations"],
        "before_dup_ban": before["dup_ban_count"],
        "after_dup_ban": after["dup_ban_count"],
        "before_avg_peak_tokens": round(before["avg_peak_prompt_tokens"], 1),
        "after_avg_peak_tokens": round(after["avg_peak_prompt_tokens"], 1),
        "after_cross_track_bleed_turns": after["cross_track_bleed_turns"],
        "after_invalid_back_e_term_turns": after["invalid_back_e_term_turns"],
        "after_hex_spiral_turns": after["hex_spiral_turns"],
    }


def _pair_search_reports(
    after_rep: dict[str, Any],
    before_rep: dict[str, Any],
    *,
    budgets: tuple[int, ...] = (16, 64, 256),
    label_a: str = "after",
    label_b: str = "before",
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for B in budgets:
        oa = outcomes_at_budget(after_rep["problem_outcomes"], B)
        ob = outcomes_at_budget(before_rep["problem_outcomes"], B)
        paired = compare_outcomes_paired(oa, ob, label_a=label_a, label_b=label_b)
        a_map = {o["id"]: bool(o["passed"]) for o in oa}
        b_map = {o["id"]: bool(o["passed"]) for o in ob}
        gained = [o["id"] for o in oa if a_map[o["id"]] and not b_map.get(o["id"], False)]
        lost = [o["id"] for o in oa if (not a_map[o["id"]]) and b_map.get(o["id"], False)]
        out[str(B)] = {
            **paired,
            "gained_ids": gained,
            "lost_ids": lost,
            "before_learn": int(before_rep.get("solved_with_learn", 0)),
            "after_learn": int(after_rep.get("solved_with_learn", 0)),
            "before_pure_0ax": int(before_rep.get("pure_lean_passed_0ax", 0)),
            "after_pure_0ax": int(after_rep.get("pure_lean_passed_0ax", 0)),
            "before_pure_axioms": int(before_rep.get("pure_tracked_axioms", 0)),
            "after_pure_axioms": int(after_rep.get("pure_tracked_axioms", 0)),
            "before_dup_ban": int(before_rep.get("total_dup_ban_count", 0)),
            "after_dup_ban": int(after_rep.get("total_dup_ban_count", 0)),
        }
    return out


def _per_family_search_b256(rep: dict[str, Any], budget: int = 256) -> dict[str, dict[str, Any]]:
    oa = outcomes_at_budget(rep["problem_outcomes"], budget)
    by_fam: dict[str, list[bool]] = {}
    for o in oa:
        by_fam.setdefault(o["family"], []).append(bool(o["passed"]))
    out: dict[str, dict[str, Any]] = {}
    for fam, flags in sorted(by_fam.items()):
        c = sum(flags)
        n = len(flags)
        lo, hi = wilson_ci(c, n)
        out[fam] = {"pass_count": c, "num_problems": n, "pass_rate": c / max(1, n), "wilson_95": [round(lo, 4), round(hi, 4)]}
    return out


def run_refresh_lean_baselines(*, device: str = "cuda") -> None:
    """Eval-only post-hardening refresh of Lean 105 SFT scaling + 10M/28M search anchors."""
    print(f"[Exp 15b Refresh] Running Post-Hardening Lean 105 SFT Scaling & Search Refresh on {device}", flush=True)
    if not OUT_JSON.exists():
        raise FileNotFoundError(f"{OUT_JSON} not found; run base Exp 15b greedy check first.")
    results = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    e14b = json.loads(Path("checkpoints/exp14b_v2_search_and_k4.json").read_text(encoding="utf-8"))
    e15 = json.loads(Path("checkpoints/exp15_scaling_and_search.json").read_text(encoding="utf-8"))
    lean_105 = list(LEAN_EXTENDED_TRANSFER_BENCHMARK)

    budgets: tuple[int, ...] = (16, 64, 256)
    k_ladder: tuple[int, ...] = (1, 4, 8, 16, 24, 32, 48, 64)

    # ------------------------------------------------------------------
    # Stage 1: Matched SFT Scaling Greedy (Lean 105, k=1, T=0.0, max_turns=24, seed=42)
    # ------------------------------------------------------------------
    sft_sec = results.setdefault("sft_scaling_lean_105", {})
    sft_specs = [
        ("sft_3m", "checkpoints/sft_joint_ab_v2_plain_8l_160d.pt", 20),
        ("sft_10m", "checkpoints/sft_joint_ab_v2_plain_12l_256d.pt", 20),
        ("sft_28m", "checkpoints/sft_joint_ab_v2_plain_16l_384d.pt", 16),
    ]
    print("\n================ [Stage 1/3] Matched SFT Scaling on Lean 105 (Hardened Mask) ================", flush=True)
    for label, ckpt_path, batch_sz in sft_specs:
        if label in sft_sec and "after" in sft_sec[label]:
            a = sft_sec[label]["after"]
            print(f"  [{label:8s}] (cached) {a['pass_count']}/105 ({a['pass@1']*100:.1f}%)", flush=True)
            continue
        model, _ = load_checkpoint(ckpt_path, device=device)
        model.eval()
        n_params = model.count_parameters()
        after_rep = _eval_suite_with_diagnostics(
            model,
            lean_105,
            backend="lean",
            max_turns=24,
            max_cmd_tokens=140,
            batch_problems=min(batch_sz, 16),
            device=device,
            wit_policy="latest_1",
            seed=SEED,
        )
        del model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

        before_sum = _summarize_before_cached(e15["scaling_sft"][label]["lean_105_k1"], max_turns=24)
        delta = _pair_before_after(before_sum, after_rep)
        sft_sec[label] = {
            "checkpoint": ckpt_path,
            "params": n_params,
            "after": after_rep,
            "before_summary": {k: v for k, v in before_sum.items() if k != "problem_outcomes"},
            "paired_before_after": delta,
        }
        save_json(OUT_JSON, results)
        za = after_rep["zero_axiom_audit"]
        print(
            f"  [{label:8s}] pass: {delta['before_pass']} -> {delta['after_pass']}/105 "
            f"(+{delta['gained_b']}/-{delta['lost_c']}, p={delta['mcnemar_p']:.4g}) | "
            f"pure_0ax={za['pure_0ax']}/{za['pure_total']} viol={za['pure_via_smt']} "
            f"LEARN_sol={za['mid_branch_learn_solved']} | "
            f"E_TERM: {delta['before_e_term_rate']*100:.2f}% -> {delta['after_e_term_rate']*100:.2f}% | "
            f"non_mut_cap: {delta['before_non_mutating_cap']} -> {delta['after_non_mutating_cap']} "
            f"bleed={delta['after_cross_track_bleed_turns']} ({after_rep['elapsed_s']}s)",
            flush=True,
        )
        if delta["gained_ids"] or delta["lost_ids"]:
            print(f"      gained={delta['gained_ids']} lost={delta['lost_ids']}", flush=True)

    # Pairwise hardened SFT scaling + GRPO vs SFT comparisons (reusing cached GRPO 10M & 28M)
    o_s3 = sft_sec["sft_3m"]["after"]["problem_outcomes"]
    o_s10 = sft_sec["sft_10m"]["after"]["problem_outcomes"]
    o_s28 = sft_sec["sft_28m"]["after"]["problem_outcomes"]
    o_g10 = results["models"]["grpo_10m_v2"]["after"]["lean_extended_105"]["problem_outcomes"]
    o_g28 = results["models"]["grpo_28m_v2"]["after"]["lean_extended_105"]["problem_outcomes"]
    sft_sec["paired_scaling"] = {
        "sft_28m_vs_10m": compare_outcomes_paired(o_s28, o_s10, label_a="sft_28m", label_b="sft_10m"),
        "sft_10m_vs_3m": compare_outcomes_paired(o_s10, o_s3, label_a="sft_10m", label_b="sft_3m"),
        "sft_28m_vs_3m": compare_outcomes_paired(o_s28, o_s3, label_a="sft_28m", label_b="sft_3m"),
        "grpo_10m_vs_sft_10m": compare_outcomes_paired(o_g10, o_s10, label_a="grpo_10m", label_b="sft_10m"),
        "grpo_28m_vs_sft_28m": compare_outcomes_paired(o_g28, o_s28, label_a="grpo_28m", label_b="sft_28m"),
        "grpo_28m_vs_grpo_10m": compare_outcomes_paired(o_g28, o_g10, label_a="grpo_28m", label_b="grpo_10m"),
    }
    save_json(OUT_JSON, results)
    for k, v in sft_sec["paired_scaling"].items():
        ov = v["overall"]
        print(
            f"  [Paired {k:22s}] {ov['a_pass']} vs {ov['b_pass']}/105 (b={ov['b']}, c={ov['c']}, p={ov['p_value']:.4g})",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Stage 2: 9.71M Search Refresh on Lean 105 (Arm C -> Arm B)
    # ------------------------------------------------------------------
    search_sec = results.setdefault("search_lean_105", {})
    search_sec["meta"] = {
        "budgets": list(budgets),
        "k_ladder": list(k_ladder),
        "wit_policy": "latest_1",
        "max_turns": 20,
        "max_cmd_tokens": 140,
        "seed": SEED,
    }
    m10_sec = search_sec.setdefault("grpo_10m_v2", {})
    m10_before = e14b["search_benchmarks"]["lean_extended_105"]
    print("\n================ [Stage 2/3] 9.71M GRPO Search Refresh on Lean 105 (Arm C, Arm B) ================", flush=True)
    need_10m = any(k not in m10_sec for k in ("arm_c_bfs_tree", "arm_b_ban_escalation"))
    if need_10m:
        model_10m, _ = load_checkpoint("checkpoints/grpo_joint_ab_v2_plain_12l_256d.pt", device=device)
        model_10m.eval()
        if "arm_c_bfs_tree" not in m10_sec:
            rep_c10 = run_arm_c_bfs_tree(
                model_10m, lean_105, backend="lean", wit_policy="latest_1",
                budgets=budgets, branch_factor=4, max_depth=20, max_cmd_tokens=140,
                batch_problems=12, device=device, seed=SEED,
            )
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
            rep_c10["per_family_b256"] = _per_family_search_b256(rep_c10, 256)
            m10_sec["arm_c_bfs_tree"] = rep_c10
            m10_sec.setdefault("paired_before_after", {})["arm_c_bfs_tree"] = _pair_search_reports(
                rep_c10, m10_before["arm_c_bfs_tree"], budgets=budgets
            )
            save_json(OUT_JSON, results)
            p256 = m10_sec["paired_before_after"]["arm_c_bfs_tree"]["256"]["overall"]
            print(
                f"  [10M Arm C BFS-Tree ] B=16:{rep_c10['at_budget']['16']['pass_count']} "
                f"B=64:{rep_c10['at_budget']['64']['pass_count']} B=256:{rep_c10['at_budget']['256']['pass_count']}/105 "
                f"(before {p256['b_pass']} -> {p256['a_pass']}, +{p256['b']}/-{p256['c']}, p={p256['p_value']:.4g}) "
                f"| LEARN_sol={rep_c10['solved_with_learn']} ax={rep_c10['pure_tracked_axioms']} "
                f"vram={rep_c10['peak_vram_gb']}GB ({rep_c10['elapsed_s']}s)",
                flush=True,
            )
        if "arm_b_ban_escalation" not in m10_sec:
            rep_b10 = run_arm_b_ban_escalation(
                model_10m, lean_105, backend="lean", wit_policy="latest_1",
                budgets=budgets, attempt_turns=12, max_bans_per_session=6, max_cmd_tokens=140,
                batch_problems=16, device=device, seed=SEED,
            )
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
            rep_b10["per_family_b256"] = _per_family_search_b256(rep_b10, 256)
            m10_sec["arm_b_ban_escalation"] = rep_b10
            m10_sec.setdefault("paired_before_after", {})["arm_b_ban_escalation"] = _pair_search_reports(
                rep_b10, m10_before["arm_b_ban_escalation"], budgets=budgets
            )
            save_json(OUT_JSON, results)
            p256 = m10_sec["paired_before_after"]["arm_b_ban_escalation"]["256"]["overall"]
            print(
                f"  [10M Arm B BAN-Escal] B=16:{rep_b10['at_budget']['16']['pass_count']} "
                f"B=64:{rep_b10['at_budget']['64']['pass_count']} B=256:{rep_b10['at_budget']['256']['pass_count']}/105 "
                f"(before {p256['b_pass']} -> {p256['a_pass']}, +{p256['b']}/-{p256['c']}, p={p256['p_value']:.4g}) "
                f"| LEARN_sol={rep_b10['solved_with_learn']} ax={rep_b10['pure_tracked_axioms']} "
                f"vram={rep_b10['peak_vram_gb']}GB ({rep_b10['elapsed_s']}s)",
                flush=True,
            )
        del model_10m
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Stage 3: 28.4M Search Refresh on Lean 105 (Arm C -> Arm A -> Arm B)
    # ------------------------------------------------------------------
    m28_sec = search_sec.setdefault("grpo_28m_v2", {})
    m28_before = e15["search_28m"]["lean_extended_105"]
    print("\n================ [Stage 3/3] 28.4M GRPO Search Refresh on Lean 105 (Arm C, Arm A, Arm B) ================", flush=True)
    need_28m = any(k not in m28_sec for k in ("arm_c_bfs_tree", "arm_a_best_of_n", "arm_b_ban_escalation"))
    if need_28m:
        model_28m, _ = load_checkpoint("checkpoints/grpo_joint_ab_v2_plain_16l_384d.pt", device=device)
        model_28m.eval()
        if "arm_c_bfs_tree" not in m28_sec:
            rep_c28 = run_arm_c_bfs_tree(
                model_28m, lean_105, backend="lean", wit_policy="latest_1",
                budgets=budgets, branch_factor=4, max_depth=20, max_cmd_tokens=140,
                batch_problems=12, device=device, seed=SEED,
            )
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
            rep_c28["per_family_b256"] = _per_family_search_b256(rep_c28, 256)
            m28_sec["arm_c_bfs_tree"] = rep_c28
            m28_sec.setdefault("paired_before_after", {})["arm_c_bfs_tree"] = _pair_search_reports(
                rep_c28, m28_before["arm_c_bfs_tree"], budgets=budgets
            )
            save_json(OUT_JSON, results)
            p256 = m28_sec["paired_before_after"]["arm_c_bfs_tree"]["256"]["overall"]
            print(
                f"  [28M Arm C BFS-Tree ] B=16:{rep_c28['at_budget']['16']['pass_count']} "
                f"B=64:{rep_c28['at_budget']['64']['pass_count']} B=256:{rep_c28['at_budget']['256']['pass_count']}/105 "
                f"(before {p256['b_pass']} -> {p256['a_pass']}, +{p256['b']}/-{p256['c']}, p={p256['p_value']:.4g}) "
                f"| LEARN_sol={rep_c28['solved_with_learn']} ax={rep_c28['pure_tracked_axioms']} "
                f"vram={rep_c28['peak_vram_gb']}GB ({rep_c28['elapsed_s']}s)",
                flush=True,
            )
        if "arm_a_best_of_n" not in m28_sec:
            rep_a28 = run_arm_a_best_of_n(
                model_28m, lean_105, backend="lean", wit_policy="latest_1",
                k_ladder=k_ladder, budgets=budgets, max_turns=20, max_cmd_tokens=140,
                batch_episodes=32, stop_at_budget=True, device=device, seed=SEED,
            )
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
            rep_a28["per_family_b256"] = _per_family_search_b256(rep_a28, 256)
            m28_sec["arm_a_best_of_n"] = rep_a28
            m28_sec.setdefault("paired_before_after", {})["arm_a_best_of_n"] = _pair_search_reports(
                rep_a28, m28_before["arm_a_best_of_n"], budgets=budgets
            )
            save_json(OUT_JSON, results)
            p256 = m28_sec["paired_before_after"]["arm_a_best_of_n"]["256"]["overall"]
            print(
                f"  [28M Arm A Best-of-N] B=16:{rep_a28['at_budget']['16']['pass_count']} "
                f"B=64:{rep_a28['at_budget']['64']['pass_count']} B=256:{rep_a28['at_budget']['256']['pass_count']}/105 "
                f"(before {p256['b_pass']} -> {p256['a_pass']}, +{p256['b']}/-{p256['c']}, p={p256['p_value']:.4g}) "
                f"| LEARN_sol={rep_a28['solved_with_learn']} ax={rep_a28['pure_tracked_axioms']} "
                f"vram={rep_a28['peak_vram_gb']}GB ({rep_a28['elapsed_s']}s)",
                flush=True,
            )
        if "arm_b_ban_escalation" not in m28_sec:
            rep_b28 = run_arm_b_ban_escalation(
                model_28m, lean_105, backend="lean", wit_policy="latest_1",
                budgets=budgets, attempt_turns=12, max_bans_per_session=6, max_cmd_tokens=140,
                batch_problems=16, device=device, seed=SEED,
            )
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
            rep_b28["per_family_b256"] = _per_family_search_b256(rep_b28, 256)
            m28_sec["arm_b_ban_escalation"] = rep_b28
            m28_sec.setdefault("paired_before_after", {})["arm_b_ban_escalation"] = _pair_search_reports(
                rep_b28, m28_before["arm_b_ban_escalation"], budgets=budgets
            )
            save_json(OUT_JSON, results)
            p256 = m28_sec["paired_before_after"]["arm_b_ban_escalation"]["256"]["overall"]
            print(
                f"  [28M Arm B BAN-Escal] B=16:{rep_b28['at_budget']['16']['pass_count']} "
                f"B=64:{rep_b28['at_budget']['64']['pass_count']} B=256:{rep_b28['at_budget']['256']['pass_count']}/105 "
                f"(before {p256['b_pass']} -> {p256['a_pass']}, +{p256['b']}/-{p256['c']}, p={p256['p_value']:.4g}) "
                f"| LEARN_sol={rep_b28['solved_with_learn']} ax={rep_b28['pure_tracked_axioms']} "
                f"vram={rep_b28['peak_vram_gb']}GB ({rep_b28['elapsed_s']}s)",
                flush=True,
            )
        del model_28m
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    # Cross-arm & cross-model paired McNemar stats on hardened search
    rep_a28 = m28_sec["arm_a_best_of_n"]
    rep_b28 = m28_sec["arm_b_ban_escalation"]
    rep_c28 = m28_sec["arm_c_bfs_tree"]
    rep_b10 = m10_sec["arm_b_ban_escalation"]
    rep_c10 = m10_sec["arm_c_bfs_tree"]

    search_sec["paired_28m_arms"] = {}
    search_sec["paired_10m_arms"] = {}
    search_sec["paired_28m_vs_10m_hardened"] = {}
    for B in budgets:
        oa28 = outcomes_at_budget(rep_a28["problem_outcomes"], B)
        ob28 = outcomes_at_budget(rep_b28["problem_outcomes"], B)
        oc28 = outcomes_at_budget(rep_c28["problem_outcomes"], B)
        ob10 = outcomes_at_budget(rep_b10["problem_outcomes"], B)
        oc10 = outcomes_at_budget(rep_c10["problem_outcomes"], B)
        search_sec["paired_28m_arms"][str(B)] = {
            "ban_vs_bon": compare_outcomes_paired(ob28, oa28, label_a="28m_arm_b_ban", label_b="28m_arm_a_bon"),
            "bfs_vs_bon": compare_outcomes_paired(oc28, oa28, label_a="28m_arm_c_bfs", label_b="28m_arm_a_bon"),
            "bfs_vs_ban": compare_outcomes_paired(oc28, ob28, label_a="28m_arm_c_bfs", label_b="28m_arm_b_ban"),
        }
        search_sec["paired_10m_arms"][str(B)] = {
            "bfs_vs_ban": compare_outcomes_paired(oc10, ob10, label_a="10m_arm_c_bfs", label_b="10m_arm_b_ban"),
        }
        search_sec["paired_28m_vs_10m_hardened"][str(B)] = {
            "arm_b_28m_vs_10m": compare_outcomes_paired(ob28, ob10, label_a="28m_arm_b", label_b="10m_arm_b"),
            "arm_c_28m_vs_10m": compare_outcomes_paired(oc28, oc10, label_a="28m_arm_c", label_b="10m_arm_c"),
            "arm_b_union_pass": sum(
                1 for x, y in zip(ob28, ob10) if x["passed"] or y["passed"]
            ),
        }

    save_json(OUT_JSON, results)
    print("\n=== Hardened Search Paired Summary (B=256) ===", flush=True)
    for k, v in search_sec["paired_28m_arms"]["256"].items():
        ov = v["overall"]
        print(f"  [28M {k:10s}] {ov['a_pass']} vs {ov['b_pass']}/105 (b={ov['b']}, c={ov['c']}, p={ov['p_value']:.4g})", flush=True)
    for k, v in search_sec["paired_28m_vs_10m_hardened"]["256"].items():
        if isinstance(v, dict):
            ov = v["overall"]
            print(f"  [28v10 {k:16s}] {ov['a_pass']} vs {ov['b_pass']}/105 (b={ov['b']}, c={ov['c']}, p={ov['p_value']:.4g})", flush=True)
        else:
            print(f"  [28v10 {k:16s}] {v}/105", flush=True)
    print(f"Saved complete refreshed results to {OUT_JSON}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 15b Mask Hardening & Lean 105 Baseline Refresh")
    parser.add_argument(
        "--refresh-lean-baselines",
        action="store_true",
        help="Run post-hardening SFT scaling (3M/10M/28M) and 10M/28M test-time search refresh on Lean 105.",
    )
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.refresh_lean_baselines:
        run_refresh_lean_baselines(device=device)
        return
    print(f"[Exp 15b] Running Before/After Mask Hardening GPU Eval on {device}", flush=True)

    e14 = json.loads(Path("checkpoints/exp14_phase63_results.json").read_text(encoding="utf-8"))
    e15 = json.loads(Path("checkpoints/exp15_scaling_and_search.json").read_text(encoding="utf-8"))
    ta_ood_180 = load_eval_problems("data/sft_v2/ood_eval_problems.jsonl")
    lean_105 = list(LEAN_EXTENDED_TRANSFER_BENCHMARK)
    souper_52 = list(SOUPER_TRANSFER_BENCHMARK)

    suites = {
        "lean_extended_105": (lean_105, "lean", 24),
        "souper_52": (souper_52, "track_a", 16),
        "track_a_ood_180": (ta_ood_180, "track_a", 16),
    }

    models_spec = [
        (
            "grpo_10m_v2",
            "checkpoints/grpo_joint_ab_v2_plain_12l_256d.pt",
            {
                "lean_extended_105": e14["models"]["grpo_joint_ab_v2"]["lean_105_k1"],
                "souper_52": e14["models"]["grpo_joint_ab_v2"]["souper_52_k1"],
                "track_a_ood_180": e14["models"]["grpo_joint_ab_v2"]["benchmarks"]["track_a_ood_180"],
            },
            20,
        ),
        (
            "grpo_28m_v2",
            "checkpoints/grpo_joint_ab_v2_plain_16l_384d.pt",
            {
                "lean_extended_105": e15["grpo_28m"]["lean_105_k1"],
                "souper_52": e15["grpo_28m"]["souper_52_k1"],
                "track_a_ood_180": e15["grpo_28m"]["benchmarks"]["track_a_ood_180"],
            },
            16,
        ),
    ]

    results: dict[str, Any] = {
        "meta": {
            "wit_policy": "latest_1",
            "temperature": 0.0,
            "k": 1,
            "max_cmd_tokens": 140,
            "seed": SEED,
            "device": device,
        },
        "models": {},
        "paired_before_after": {},
    }

    for label, ckpt_path, cached_map, batch_sz in models_spec:
        print(f"\n=== Evaluating {label} ({ckpt_path}) ===", flush=True)
        model, _ = load_checkpoint(ckpt_path, device=device)
        model.eval()
        results["models"][label] = {"checkpoint": ckpt_path, "after": {}, "before_summary": {}}
        results["paired_before_after"][label] = {}

        for sname, (probs, backend, max_turns) in suites.items():
            bp = min(batch_sz, 16) if backend == "lean" else batch_sz
            after_rep = _eval_suite_with_diagnostics(
                model,
                probs,
                backend=backend,
                max_turns=max_turns,
                max_cmd_tokens=140,
                batch_problems=bp,
                device=device,
                wit_policy="latest_1",
                seed=SEED,
            )
            before_sum = _summarize_before_cached(cached_map[sname], max_turns=max_turns)
            delta = _pair_before_after(before_sum, after_rep)

            results["models"][label]["after"][sname] = after_rep
            results["models"][label]["before_summary"][sname] = {
                k: v for k, v in before_sum.items() if k != "problem_outcomes"
            }
            results["paired_before_after"][label][sname] = delta

            print(
                f"  [{label:11s} {sname:17s}] "
                f"pass: {delta['before_pass']} -> {delta['after_pass']}/{delta['n']} "
                f"(+{delta['gained_b']}/-{delta['lost_c']}, p={delta['mcnemar_p']:.4g}) | "
                f"E_TERM: {delta['before_e_term_turns']} ({delta['before_e_term_rate']*100:.2f}%) -> "
                f"{delta['after_e_term_turns']} ({delta['after_e_term_rate']*100:.2f}%) | "
                f"non_mut_cap: {delta['before_non_mutating_cap']} -> {delta['after_non_mutating_cap']} | "
                f"bleed={delta['after_cross_track_bleed_turns']} inv_back={delta['after_invalid_back_e_term_turns']} "
                f"hex_spiral={delta['after_hex_spiral_turns']} ({after_rep['elapsed_s']}s)",
                flush=True,
            )
            if delta["gained_ids"] or delta["lost_ids"]:
                print(
                    f"      gained={delta['gained_ids']} lost={delta['lost_ids']}",
                    flush=True,
                )

        del model
        if device == "cuda":
            torch.cuda.empty_cache()

        OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"  -> checkpointed {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
