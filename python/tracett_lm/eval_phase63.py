"""Milestone 6 Phase 6.3 (Experiment 14) Evaluator:
- Subcommand `powered_transfer`: Immediate powered Exp 13b follow-up comparing step-matched
  `sft_track_b_plain_stepmatched.pt` (3,920 steps) vs. `sft_joint_ab_plain_12l_256d.pt` (3,920 steps)
  plus `v1` flagship `grpo_joint_ab_plain_12l_256d.pt` on the 105-theorem Lean 4 extended benchmark
  (and `v1` flagship on the 52-target LLVM/Souper benchmark), with Wilson CIs, exact paired
  McNemar's tests, and strict zero-axiom audit.
- Subcommand `eval_v2`: Full Experiment 14 evaluation matrix for `v2` Joint SFT & Joint GRPO
  checkpoints (Spec 9, Track-A ID 500 / R1 140 / OOD 180 / Souper 52 k=1 & k=16, Track-B ID 500 /
  OOD 180 / reach_k4 100 / Lean Extended 105 k=1 & k=16, live mid-branch `LEARN` invention rate,
  live witness-driven `EVAL` recovery rate, zero-axiom audit, and `--no-mask` external spot-check).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import torch
import tracett_core

from tracett_lm.ablations import evaluate_policy_batched, load_eval_problems, mcnemar_exact, wilson_ci
from tracett_lm.data.track_b import build_track_b_forced_recovery_problems
from tracett_lm.fullset_eval import build_disjoint_rung1_eval, compare_outcomes_paired
from tracett_lm.eval.benchmarks.lean_transfer import (
    LEAN_EXTENDED_TRANSFER_BENCHMARK,
    LEAN_INIT_TRANSFER_BENCHMARK,
    PURE_LEAN_TRANSFER_FAMILIES,
)
from tracett_lm.eval.benchmarks.souper import SOUPER_TRANSFER_BENCHMARK
from tracett_lm.eval.benchmarks.spec import SPEC_WORKED_EXAMPLES
from tracett_lm.train.rollouts import collect_batched_rollouts
from tracett_lm.model.checkpoint import load_checkpoint
from tracett_lm.tokens import EVAL_ID, LEARN_ID


def _add_wilson_fields(rep: dict[str, Any]) -> dict[str, Any]:
    n = int(rep["num_problems"])
    p_cnt = sum(1 for o in rep["problem_outcomes"] if o["passed"])
    lo, hi = wilson_ci(p_cnt, n)
    rep["pass_count"] = p_cnt
    rep["wilson_95"] = [round(lo, 6), round(hi, 6)]
    for fam, fr in rep.get("per_family", {}).items():
        fn = int(fr["num_problems"])
        fp = sum(1 for o in rep["problem_outcomes"] if o["family"] == fam and o["passed"])
        flo, fhi = wilson_ci(fp, fn)
        fr["pass_count"] = fp
        fr["wilson_95"] = [round(flo, 6), round(fhi, 6)]
    return rep


def _eval_lean_k1_with_audit(
    model: torch.nn.Module,
    problems: list[dict[str, Any]],
    *,
    device: str,
    wit_policy: str = "latest_1",
    max_turns: int = 24,
    batch_problems: int = 25,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Single batched greedy pass returning BOTH the standard report (with Wilson CIs + outcomes)
    AND the exact zero-axiom / mid-branch `LEARN` audit from the identical rollouts.
    """
    t0 = time.perf_counter()
    pure_0ax = 0
    pure_total = 0
    pure_via_smt = 0
    oracle_solved = 0
    oracle_total = 0
    total_solved = 0
    mid_branch_learn_eps = 0
    mid_branch_learn_solved = 0
    smt_violators: list[str] = []
    learn_solved_ids: list[str] = []
    per_thm: list[dict[str, Any]] = []
    outcomes: list[dict[str, Any]] = []
    total_turns = 0
    total_e_term = 0
    total_back = 0
    eps_with_back = 0
    back_recovered = 0
    total_dup_ban = 0
    peak_toks_sum = 0.0
    solved_turns_sum = 0
    per_fam_acc: dict[str, dict[str, Any]] = {}

    for start in range(0, len(problems), batch_problems):
        chunk = problems[start : start + batch_problems]
        groups = collect_batched_rollouts(
            model,
            chunk,
            group_size=1,
            device=device,
            max_turns=max_turns,
            temperature=0.0,
            use_mask=True,
            backend="lean",
            wit_policy=wit_policy,
            seed=seed + start,
        )
        for prob, grp in zip(chunk, groups):
            ep = grp[0]
            fam = str(prob["family"])
            is_pure = fam in PURE_LEAN_TRANSFER_FAMILIES
            if is_pure:
                pure_total += 1
            else:
                oracle_total += 1
            solved = bool(ep.succeeded)
            ax = int(ep.tracked_axiom_count)
            used_learn = any(bool(t.cmd_tokens) and t.cmd_tokens[0] == LEARN_ID for t in ep.turns)
            if used_learn:
                mid_branch_learn_eps += 1
                if solved:
                    mid_branch_learn_solved += 1
                    learn_solved_ids.append(prob["id"])
            if solved:
                total_solved += 1
                solved_turns_sum += len(ep.turns)
                if is_pure:
                    if ax == 0:
                        pure_0ax += 1
                    else:
                        pure_via_smt += 1
                        smt_violators.append(prob["id"])
                else:
                    oracle_solved += 1

            total_turns += len(ep.turns)
            total_e_term += int(ep.e_term_count)
            total_back += int(ep.back_count)
            if ep.had_back:
                eps_with_back += 1
                if solved:
                    back_recovered += 1
            total_dup_ban += int(ep.dup_ban_count)
            peak_toks_sum += float(ep.peak_prompt_tokens)

            fa = per_fam_acc.setdefault(fam, {"n": 0, "pass": 0, "turns": 0, "e_term": 0})
            fa["n"] += 1
            fa["pass"] += int(solved)
            fa["turns"] += len(ep.turns)
            fa["e_term"] += int(ep.e_term_count)

            outcomes.append(
                {
                    "id": prob["id"],
                    "family": fam,
                    "passed": solved,
                    "pass_count": int(solved),
                    "k": 1,
                    "e_term_count": int(ep.e_term_count),
                    "dup_ban_count": int(ep.dup_ban_count),
                    "had_back": bool(ep.had_back),
                    "peak_prompt_tokens": int(ep.peak_prompt_tokens),
                    "turns_ep0": len(ep.turns),
                    "tracked_axiom_count": ax,
                    "used_mid_branch_learn": used_learn,
                }
            )
            per_thm.append(
                {
                    "id": prob["id"],
                    "family": fam,
                    "solved": solved,
                    "tracked_axiom_count": ax,
                    "used_mid_branch_learn": used_learn,
                    "turns": len(ep.turns),
                }
            )

    n = len(problems)
    per_family: dict[str, Any] = {}
    for fam, fa in sorted(per_fam_acc.items()):
        fn = fa["n"]
        fp = fa["pass"]
        per_family[fam] = {
            "num_problems": fn,
            "pass@1": fp / float(max(1, fn)),
            "pass@k": fp / float(max(1, fn)),
            "e_term_rate": fa["e_term"] / float(max(1, fa["turns"])),
        }

    rep = _add_wilson_fields(
        {
            "num_problems": n,
            "pass@1": total_solved / float(max(1, n)),
            "pass@k": total_solved / float(max(1, n)),
            "e_term_rate": total_e_term / float(max(1, total_turns)),
            "back_count": total_back,
            "episodes_with_back": eps_with_back,
            "back_recovery_rate": back_recovered / float(max(1, eps_with_back)),
            "dup_ban_count": total_dup_ban,
            "avg_peak_prompt_tokens": peak_toks_sum / float(max(1, n)),
            "avg_turns_solved": solved_turns_sum / float(max(1, total_solved)),
            "k": 1,
            "per_family": per_family,
            "problem_outcomes": outcomes,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
    )
    audit = {
        "pure_0ax": pure_0ax,
        "pure_total": pure_total,
        "pure_via_smt": pure_via_smt,
        "oracle_solved": oracle_solved,
        "oracle_total": oracle_total,
        "total_solved": total_solved,
        "mid_branch_learn_eps": mid_branch_learn_eps,
        "mid_branch_learn_solved": mid_branch_learn_solved,
        "learn_solved_ids": learn_solved_ids,
        "smt_violators": smt_violators,
        "per_theorem": per_thm,
    }
    return rep, audit


def _audit_track_a_wit_eval(
    model: torch.nn.Module,
    problems: list[dict[str, Any]],
    *,
    device: str,
    wit_policy: str = "latest_1",
    max_turns: int = 16,
    batch_problems: int = 25,
) -> dict[str, Any]:
    """Audit live `EVAL` (including witness-driven `EVAL (L0 ...)` after `WIT`) usage on Track-A problems."""
    eval_eps = 0
    eval_solved = 0
    wit_eval_eps = 0
    wit_eval_solved = 0
    total_solved = 0
    for start in range(0, len(problems), batch_problems):
        chunk = problems[start : start + batch_problems]
        groups = collect_batched_rollouts(
            model,
            chunk,
            group_size=1,
            device=device,
            max_turns=max_turns,
            temperature=0.0,
            use_mask=True,
            backend="track_a",
            wit_policy=wit_policy,
            seed=42 + start,
        )
        for grp in groups:
            ep = grp[0]
            solved = bool(ep.succeeded)
            cmd_strs = [tracett_core.py_detokenize(t.cmd_tokens) for t in ep.turns if t.cmd_tokens]
            used_eval = any(bool(t.cmd_tokens) and t.cmd_tokens[0] == EVAL_ID for t in ep.turns)
            used_wit_probe = any(c.startswith("EVAL (L0 ") or c.startswith("EVAL (run ") for c in cmd_strs)
            if solved:
                total_solved += 1
            if used_eval:
                eval_eps += 1
                if solved:
                    eval_solved += 1
            if used_wit_probe:
                wit_eval_eps += 1
                if solved:
                    wit_eval_solved += 1
    return {
        "n": len(problems),
        "total_solved": total_solved,
        "eval_eps": eval_eps,
        "eval_solved": eval_solved,
        "wit_eval_eps": wit_eval_eps,
        "wit_eval_solved": wit_eval_solved,
    }


def _eval_lean_and_souper(
    ckpt_path: str,
    *,
    device: str,
    wit_policy: str = "latest_1",
    batch_problems: int = 25,
    seed: int = 42,
    run_souper: bool = True,
    run_k16: bool = False,
    run_unmasked: bool = False,
) -> dict[str, Any]:
    model, ckpt = load_checkpoint(ckpt_path, device=device)
    model.eval()
    out: dict[str, Any] = {
        "checkpoint": ckpt_path,
        "best_step": ckpt.get("best_step") or ckpt.get("step"),
        "best_val_loss": ckpt.get("best_val_loss"),
        "wit_policy": wit_policy,
    }

    rep_l1, audit = _eval_lean_k1_with_audit(
        model,
        LEAN_EXTENDED_TRANSFER_BENCHMARK,
        device=device,
        wit_policy=wit_policy,
        max_turns=24,
        batch_problems=batch_problems,
        seed=seed,
    )
    out["lean_105_k1"] = rep_l1
    out["lean_105_zero_axiom_audit"] = audit
    print(
        f"  [{Path(ckpt_path).stem:34s} lean_105_k1  ] {rep_l1['pass_count']}/{rep_l1['num_problems']} "
        f"({rep_l1['pass@1']*100:.1f}%, CI [{rep_l1['wilson_95'][0]*100:.1f}%, {rep_l1['wilson_95'][1]*100:.1f}%]) "
        f"E_TERM={rep_l1['e_term_rate']*100:.2f}% ({rep_l1['elapsed_s']}s)",
        flush=True,
    )
    print(
        f"    [Zero-Axiom Audit] pure_0ax={audit['pure_0ax']}/{audit['pure_total']}, "
        f"pure_via_smt={audit['pure_via_smt']}, oracle={audit['oracle_solved']}/{audit['oracle_total']}, "
        f"mid_branch_LEARN_solved={audit['mid_branch_learn_solved']}/{audit['mid_branch_learn_eps']}",
        flush=True,
    )

    if run_k16:
        t1 = time.perf_counter()
        rep_l16 = _add_wilson_fields(
            evaluate_policy_batched(
                model,
                LEAN_EXTENDED_TRANSFER_BENCHMARK,
                k=16,
                temperature=0.8,
                max_turns=24,
                device=device,
                backend="lean",
                wit_policy=wit_policy,
                use_mask=True,
                batch_problems=6,
                seed=seed + 100,
                return_outcomes=True,
            )
        )
        rep_l16["elapsed_s"] = round(time.perf_counter() - t1, 2)
        out["lean_105_k16"] = rep_l16
        print(
            f"  [{Path(ckpt_path).stem:34s} lean_105_k16 ] {rep_l16['pass_count']}/{rep_l16['num_problems']} "
            f"({rep_l16['pass@k']*100:.1f}%, CI [{rep_l16['wilson_95'][0]*100:.1f}%, {rep_l16['wilson_95'][1]*100:.1f}%]) "
            f"({rep_l16['elapsed_s']}s)",
            flush=True,
        )

    if run_souper:
        t2 = time.perf_counter()
        rep_s1 = _add_wilson_fields(
            evaluate_policy_batched(
                model,
                SOUPER_TRANSFER_BENCHMARK,
                k=1,
                temperature=0.0,
                max_turns=16,
                device=device,
                backend="track_a",
                wit_policy=wit_policy,
                use_mask=True,
                batch_problems=batch_problems,
                seed=seed,
                return_outcomes=True,
            )
        )
        rep_s1["elapsed_s"] = round(time.perf_counter() - t2, 2)
        out["souper_52_k1"] = rep_s1
        print(
            f"  [{Path(ckpt_path).stem:34s} souper_52_k1 ] {rep_s1['pass_count']}/{rep_s1['num_problems']} "
            f"({rep_s1['pass@1']*100:.1f}%, CI [{rep_s1['wilson_95'][0]*100:.1f}%, {rep_s1['wilson_95'][1]*100:.1f}%]) "
            f"E_TERM={rep_s1['e_term_rate']*100:.2f}% ({rep_s1['elapsed_s']}s)",
            flush=True,
        )
        if run_k16:
            t3 = time.perf_counter()
            rep_s16 = _add_wilson_fields(
                evaluate_policy_batched(
                    model,
                    SOUPER_TRANSFER_BENCHMARK,
                    k=16,
                    temperature=0.8,
                    max_turns=16,
                    device=device,
                    backend="track_a",
                    wit_policy=wit_policy,
                    use_mask=True,
                    batch_problems=6,
                    seed=seed + 200,
                    return_outcomes=True,
                )
            )
            rep_s16["elapsed_s"] = round(time.perf_counter() - t3, 2)
            out["souper_52_k16"] = rep_s16
            print(
                f"  [{Path(ckpt_path).stem:34s} souper_52_k16] {rep_s16['pass_count']}/{rep_s16['num_problems']} "
                f"({rep_s16['pass@k']*100:.1f}%, CI [{rep_s16['wilson_95'][0]*100:.1f}%, {rep_s16['wilson_95'][1]*100:.1f}%]) "
                f"({rep_s16['elapsed_s']}s)",
                flush=True,
            )

    if run_unmasked:
        t4 = time.perf_counter()
        rep_lu = _add_wilson_fields(
            evaluate_policy_batched(
                model,
                LEAN_EXTENDED_TRANSFER_BENCHMARK,
                k=1,
                temperature=0.0,
                max_turns=24,
                device=device,
                backend="lean",
                wit_policy=wit_policy,
                use_mask=False,
                batch_problems=batch_problems,
                seed=seed,
                return_outcomes=True,
            )
        )
        rep_lu["elapsed_s"] = round(time.perf_counter() - t4, 2)
        out["lean_105_unmasked_k1"] = rep_lu
        print(
            f"  [{Path(ckpt_path).stem:34s} lean_105_UNM ] {rep_lu['pass_count']}/{rep_lu['num_problems']} "
            f"({rep_lu['pass@1']*100:.1f}%) E_TERM={rep_lu['e_term_rate']*100:.2f}% ({rep_lu['elapsed_s']}s)",
            flush=True,
        )
        if run_souper:
            t5 = time.perf_counter()
            rep_su = _add_wilson_fields(
                evaluate_policy_batched(
                    model,
                    SOUPER_TRANSFER_BENCHMARK,
                    k=1,
                    temperature=0.0,
                    max_turns=16,
                    device=device,
                    backend="track_a",
                    wit_policy=wit_policy,
                    use_mask=False,
                    batch_problems=batch_problems,
                    seed=seed,
                    return_outcomes=True,
                )
            )
            rep_su["elapsed_s"] = round(time.perf_counter() - t5, 2)
            out["souper_52_unmasked_k1"] = rep_su
            print(
                f"  [{Path(ckpt_path).stem:34s} souper_52_UNM] {rep_su['pass_count']}/{rep_su['num_problems']} "
                f"({rep_su['pass@1']*100:.1f}%) E_TERM={rep_su['e_term_rate']*100:.2f}% ({rep_su['elapsed_s']}s)",
                flush=True,
            )

    del model
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def run_powered_transfer(
    *,
    out_json: str,
    device: str = "cuda",
    wit_policy: str = "latest_1",
    batch_problems: int = 25,
    seed: int = 42,
) -> dict[str, Any]:
    """Exp 13b follow-up: powered head-to-head comparison of step-matched Track-B SFT (3,920 steps)
    vs. Joint A+B SFT (3,920 steps) + v1 flagship GRPO on the 105-theorem Lean 4 extended benchmark
    (and v1 flagship on the 52-target Souper benchmark).
    """
    t0 = time.perf_counter()
    print("\n=== PHASE 6.3 STEP 4: POWERED STEP-MATCHED TRANSFER CHECK (105 Lean + 52 Souper) ===", flush=True)
    res_tb39 = _eval_lean_and_souper(
        "checkpoints/sft_track_b_plain_stepmatched.pt",
        device=device,
        wit_policy=wit_policy,
        batch_problems=batch_problems,
        seed=seed,
        run_souper=False,
    )
    res_jt39 = _eval_lean_and_souper(
        "checkpoints/sft_joint_ab_plain_12l_256d.pt",
        device=device,
        wit_policy=wit_policy,
        batch_problems=batch_problems,
        seed=seed,
        run_souper=True,
    )
    res_v1_grpo = _eval_lean_and_souper(
        "checkpoints/grpo_joint_ab_plain_12l_256d.pt",
        device=device,
        wit_policy=wit_policy,
        batch_problems=batch_problems,
        seed=seed,
        run_souper=True,
    )

    paired_jt_vs_tb = compare_outcomes_paired(
        res_jt39["lean_105_k1"]["problem_outcomes"],
        res_tb39["lean_105_k1"]["problem_outcomes"],
        label_a="sft_joint_ab_3920",
        label_b="sft_track_b_stepmatched_3920",
    )
    # Also compute pure-only (89 Init.* theorems) paired McNemar!
    tb_map = {o["id"]: bool(o["passed"]) for o in res_tb39["lean_105_k1"]["problem_outcomes"]}
    jt_map = {o["id"]: bool(o["passed"]) for o in res_jt39["lean_105_k1"]["problem_outcomes"]}
    pure_ids = [r["id"] for r in LEAN_EXTENDED_TRANSFER_BENCHMARK if r["family"] in PURE_LEAN_TRANSFER_FAMILIES]
    pure_mc = mcnemar_exact([jt_map[tid] for tid in pure_ids], [tb_map[tid] for tid in pure_ids])
    paired_pure = {
        "n": len(pure_ids),
        "joint_pass": pure_mc["a_pass"],
        "tb_stepmatched_pass": pure_mc["b_pass"],
        "b_joint_only": pure_mc["b"],
        "c_tb_only": pure_mc["c"],
        "p_value": round(float(pure_mc["p_value"]), 6),
    }

    print("\n--- Powered Paired McNemar: sft_joint_ab (3,920) vs. sft_track_b_stepmatched (3,920) ---", flush=True)
    ov = paired_jt_vs_tb["overall"]
    print(
        f"  ALL 105 theorems: TB_3920={ov['b_pass']}/105 ({ov['rate_b']*100:.1f}%) -> "
        f"Joint_3920={ov['a_pass']}/105 ({ov['rate_a']*100:.1f}%) | "
        f"b(joint_only)={ov['b']} c(tb_only)={ov['c']} p={ov['p_value']:.6g}",
        flush=True,
    )
    print(
        f"  PURE 89 Init.*  : TB_3920={paired_pure['tb_stepmatched_pass']}/89 ({paired_pure['tb_stepmatched_pass']/89*100:.1f}%) -> "
        f"Joint_3920={paired_pure['joint_pass']}/89 ({paired_pure['joint_pass']/89*100:.1f}%) | "
        f"b(joint_only)={paired_pure['b_joint_only']} c(tb_only)={paired_pure['c_tb_only']} p={paired_pure['p_value']:.6g}",
        flush=True,
    )
    for fam, fm in sorted(paired_jt_vs_tb["per_family"].items()):
        print(
            f"    {fam:18s}: TB_3920={fm['b_pass']}/{fm['n']} -> Joint_3920={fm['a_pass']}/{fm['n']} "
            f"| b={fm['b']} c={fm['c']} p={fm['p_value']:.4g}",
            flush=True,
        )

    payload = {
        "meta": {
            "wit_policy": wit_policy,
            "seed": seed,
            "n_lean_extended": len(LEAN_EXTENDED_TRANSFER_BENCHMARK),
            "n_souper": len(SOUPER_TRANSFER_BENCHMARK),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        },
        "sft_track_b_stepmatched": res_tb39,
        "sft_joint_ab_v1": res_jt39,
        "grpo_joint_ab_v1": res_v1_grpo,
        "paired_joint_vs_tb_stepmatched_105": paired_jt_vs_tb,
        "paired_joint_vs_tb_stepmatched_pure_89": paired_pure,
    }
    p = Path(out_json)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved powered transfer results to {out_json} ({payload['meta']['elapsed_s']}s)", flush=True)
    return payload


def run_eval_v2(
    *,
    checkpoint: str,
    label: str,
    out_json: str,
    device: str = "cuda",
    wit_policy: str = "latest_1",
    batch_problems: int = 25,
    seed: int = 42,
    run_k16: bool = True,
    run_unmasked: bool = True,
) -> dict[str, Any]:
    """Full Experiment 14 evaluation matrix for a `v2` Joint SFT or Joint GRPO checkpoint."""
    t0 = time.perf_counter()
    print(f"\n=== EXPERIMENT 14 EVAL ({label}): {checkpoint} ===", flush=True)
    model, ckpt = load_checkpoint(checkpoint, device=device)
    model.eval()

    spec_a = [
        {"id": ex["id"], "family": ex["id"], "setup_cmds": list(ex["setup_cmds"])}
        for ex in SPEC_WORKED_EXAMPLES
        if ex.get("backend", "track_a") == "track_a"
    ]
    spec_b = [
        {"id": ex["id"], "family": ex["id"], "setup_cmds": list(ex["setup_cmds"])}
        for ex in SPEC_WORKED_EXAMPLES
        if ex.get("backend") == "lean"
    ]
    ta_id_500 = load_eval_problems("data/sft_v1/eval_problems.jsonl")
    ta_ood_180 = load_eval_problems("data/sft_v2/ood_eval_problems.jsonl")
    ta_excl = {"\n".join(r["setup_cmds"]) for r in ta_id_500 + ta_ood_180}
    ta_r1_140 = build_disjoint_rung1_eval(
        per_template=20,
        exclude_keys=ta_excl,
        seed=202707,
    )
    tb_id_500 = load_eval_problems("data/track_b_v1/eval_problems.jsonl")
    tb_ood_180 = load_eval_problems("data/track_b_v1/ood_eval_problems.jsonl")
    reach_all = [p for p in tb_id_500 if p["family"] == "reach_invariants"]
    tb_reach_k4 = build_track_b_forced_recovery_problems(reach_all, n_failures=4, max_per_family=100)

    res: dict[str, Any] = {
        "checkpoint": checkpoint,
        "label": label,
        "best_step": ckpt.get("best_step") or ckpt.get("step"),
        "best_val_loss": ckpt.get("best_val_loss"),
        "wit_policy": wit_policy,
        "benchmarks": {},
    }

    suite = [
        ("spec_track_a_4", spec_a, "track_a", 16),
        ("spec_track_b_5", spec_b, "lean", 20),
        ("track_a_id_500", ta_id_500, "track_a", 16),
        ("track_a_rung1_140", ta_r1_140, "track_a", 16),
        ("track_a_ood_180", ta_ood_180, "track_a", 16),
        ("track_b_id_500", tb_id_500, "lean", 20),
        ("track_b_ood_180", tb_ood_180, "lean", 20),
        ("track_b_reach_k4_100", tb_reach_k4, "lean", 20),
        ("lean_init_30_k1", LEAN_INIT_TRANSFER_BENCHMARK, "lean", 24),
    ]
    for name, probs, backend, mt in suite:
        ts = time.perf_counter()
        rep = _add_wilson_fields(
            evaluate_policy_batched(
                model,
                probs,
                k=1,
                temperature=0.0,
                max_turns=mt,
                device=device,
                backend=backend,
                wit_policy=wit_policy,
                use_mask=True,
                batch_problems=batch_problems,
                seed=seed,
                return_outcomes=True,
            )
        )
        rep["elapsed_s"] = round(time.perf_counter() - ts, 2)
        res["benchmarks"][name] = rep
        print(
            f"  [{label:14s} {name:20s}] {rep['pass_count']}/{rep['num_problems']} "
            f"({rep['pass@1']*100:.1f}%, CI [{rep['wilson_95'][0]*100:.1f}%, {rep['wilson_95'][1]*100:.1f}%]) "
            f"E_TERM={rep['e_term_rate']*100:.2f}% ({rep['elapsed_s']}s)",
            flush=True,
        )

    # Witness-driven EVAL audit on Track-A OOD 180 + Souper 52
    res["track_a_ood_eval_audit"] = _audit_track_a_wit_eval(
        model, ta_ood_180, device=device, wit_policy=wit_policy, max_turns=16
    )
    res["souper_eval_audit"] = _audit_track_a_wit_eval(
        model, SOUPER_TRANSFER_BENCHMARK, device=device, wit_policy=wit_policy, max_turns=16
    )
    print(
        f"  [{label:14s} EVAL audit          ] OOD180 eval_eps={res['track_a_ood_eval_audit']['eval_eps']} "
        f"(wit_probe={res['track_a_ood_eval_audit']['wit_eval_eps']}, solved={res['track_a_ood_eval_audit']['wit_eval_solved']}); "
        f"Souper52 eval_eps={res['souper_eval_audit']['eval_eps']} "
        f"(wit_probe={res['souper_eval_audit']['wit_eval_eps']}, solved={res['souper_eval_audit']['wit_eval_solved']})",
        flush=True,
    )

    del model
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()

    ext = _eval_lean_and_souper(
        checkpoint,
        device=device,
        wit_policy=wit_policy,
        batch_problems=batch_problems,
        seed=seed,
        run_souper=True,
        run_k16=run_k16,
        run_unmasked=run_unmasked,
    )
    for k in (
        "lean_105_k1",
        "lean_105_k16",
        "lean_105_zero_axiom_audit",
        "souper_52_k1",
        "souper_52_k16",
        "lean_105_unmasked_k1",
        "souper_52_unmasked_k1",
    ):
        if k in ext:
            res[k] = ext[k]
    res["elapsed_s"] = round(time.perf_counter() - t0, 2)

    p = Path(out_json)
    payload: dict[str, Any] = {}
    if p.exists():
        payload = json.loads(p.read_text(encoding="utf-8"))
    payload.setdefault("models", {})[label] = res
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {label} evaluation to {out_json} ({res['elapsed_s']}s)", flush=True)
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 6.3 (Experiment 14) Evaluation CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("powered_transfer", help="Run powered Exp 13b step-matched check on 105 Lean + 52 Souper")
    p1.add_argument("--out-json", default="checkpoints/exp14_powered_transfer.json")
    p1.add_argument("--wit-policy", default="latest_1")
    p1.add_argument("--batch-problems", type=int, default=25)
    p1.add_argument("--device", default="cuda")
    p1.add_argument("--seed", type=int, default=42)

    p2 = sub.add_parser("eval_v2", help="Run full Experiment 14 evaluation matrix on a v2 checkpoint")
    p2.add_argument("--checkpoint", required=True)
    p2.add_argument("--label", required=True)
    p2.add_argument("--out-json", default="checkpoints/exp14_phase63_results.json")
    p2.add_argument("--wit-policy", default="latest_1")
    p2.add_argument("--batch-problems", type=int, default=25)
    p2.add_argument("--device", default="cuda")
    p2.add_argument("--seed", type=int, default=42)
    p2.add_argument("--no-k16", action="store_true")
    p2.add_argument("--no-unmasked", action="store_true")

    args = parser.parse_args()
    if args.cmd == "powered_transfer":
        run_powered_transfer(
            out_json=args.out_json,
            device=args.device,
            wit_policy=args.wit_policy,
            batch_problems=args.batch_problems,
            seed=args.seed,
        )
    else:
        run_eval_v2(
            checkpoint=args.checkpoint,
            label=args.label,
            out_json=args.out_json,
            device=args.device,
            wit_policy=args.wit_policy,
            batch_problems=args.batch_problems,
            seed=args.seed,
            run_k16=not args.no_k16,
            run_unmasked=not args.no_unmasked,
        )


if __name__ == "__main__":
    main()
