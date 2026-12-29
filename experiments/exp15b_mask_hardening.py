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
from tracett_lm.eval.metrics import mcnemar_exact, wilson_ci
from tracett_lm.eval.runner import load_eval_problems
from tracett_lm.model import load_checkpoint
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


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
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
