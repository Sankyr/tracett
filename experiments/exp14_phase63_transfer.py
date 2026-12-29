"""Experiments 14 & 14b (Phase 6.3 / 6.3b): Powered Transfer, Joint v2 Eval, & v2 Search/k4 Pass.

Usage:
  .venv/bin/python experiments/exp14_phase63_transfer.py powered_transfer --out-json checkpoints/exp14_phase63_results.json
  .venv/bin/python experiments/exp14_phase63_transfer.py eval_v2 --sft-ckpt ... --grpo-ckpt ...
  .venv/bin/python experiments/exp14_phase63_transfer.py exp14b --checkpoint checkpoints/grpo_joint_ab_v2_plain_12l_256d.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import torch
import tracett_core

from tracett_lm.data.track_b import build_track_b_forced_recovery_problems
from tracett_lm.eval.benchmarks.lean_transfer import (
    LEAN_EXTENDED_TRANSFER_BENCHMARK,
    LEAN_INIT_TRANSFER_BENCHMARK,
    PURE_LEAN_TRANSFER_FAMILIES,
)
from tracett_lm.eval.benchmarks.souper import SOUPER_TRANSFER_BENCHMARK
from tracett_lm.eval.benchmarks.spec import SPEC_WORKED_EXAMPLES
from tracett_lm.eval.metrics import (
    attach_wilson_cis as _add_wilson_fields,
    attach_wilson_cis as _attach_wilson_cis,
    compact_outcomes as _compact_outcomes_for_mcnemar,
    compare_outcomes_paired,
    mcnemar_exact,
    outcomes_at_budget as _outcomes_at_budget,
    save_json as _save_json,
    wilson_ci,
)
from tracett_lm.eval.runner import (
    audit_track_a_wit_eval as _audit_track_a_wit_eval,
    build_disjoint_rung1_eval,
    build_forced_recovery_problems,
    eval_lean_k1_with_audit as _eval_lean_k1_with_audit,
    evaluate_forced_recovery_condition,
    evaluate_policy_batched,
    load_eval_problems,
)
from tracett_lm.model.checkpoint import load_checkpoint
from tracett_lm.search import (
    DEFAULT_BUDGETS,
    DEFAULT_K_LADDER,
    run_arm_a_best_of_n,
    run_arm_b_ban_escalation,
    run_arm_c_bfs_tree,
)


FAMILY_TARGETS_200 = {
    "unary_bithack": 50,
    "multi_arg_dag": 50,
    "cross_width": 50,
    "modular_cut": 50,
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


def run_exp14b(
    *,
    v2_checkpoint: str | Path = "checkpoints/grpo_joint_ab_v2_plain_12l_256d.pt",
    v1_checkpoint: str | Path = "checkpoints/grpo_joint_ab_plain_12l_256d.pt",
    exp12_json: str | Path = "checkpoints/exp12_joint_grpo.json",
    exp13_json: str | Path = "checkpoints/exp13_test_time_search.json",
    out_json: str | Path = "checkpoints/exp14b_v2_search_and_k4.json",
    wit_policy: str = "latest_1",
    budgets: tuple[int, ...] = DEFAULT_BUDGETS,
    k_ladder: tuple[int, ...] = (1, 4, 8, 16, 24, 32, 48, 64),
    device: str = "cuda",
    search_seed: int = 42,
) -> dict[str, Any]:
    t_all = time.time()
    out_path = Path(out_json)

    existing: dict[str, Any] = {}
    if out_path.exists():
        try:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}

    v2_model, v2_meta = load_checkpoint(v2_checkpoint, device=device)

    results: dict[str, Any] = {
        "meta": {
            "v2_checkpoint": str(v2_checkpoint),
            "v1_checkpoint": str(v1_checkpoint),
            "params": v2_model.count_parameters(),
            "v2_grpo_step": v2_meta.get("grpo_step"),
            "wit_policy": wit_policy,
            "budgets": list(budgets),
            "k_ladder": list(k_ladder),
            "search_seed": search_seed,
        },
        "deep_forced_k4": existing.get("deep_forced_k4", {}),
        "search_benchmarks": existing.get("search_benchmarks", {}),
        "search_paired_arms": existing.get("search_paired_arms", {}),
        "search_paired_vs_v1_exp13": existing.get("search_paired_vs_v1_exp13", {}),
    }
    _save_json(out_path, results)

    # =========================================================================
    # 1. Track-A Deep k_fail = 4 Guardrail (n = 200, 50/family, post_back)
    # =========================================================================
    print("\n================ [1/4] Track-A Deep k_fail=4 Guardrail (n=200) ================", flush=True)

    # 1A. Exact Exp 12 seed=42 match against cached v1 (195/200)
    if "seed_42_exp12_match" not in results["deep_forced_k4"]:
        exp12_data = json.loads(Path(exp12_json).read_text(encoding="utf-8"))
        v1_k4_cached = exp12_data["deep_forced_k4"]["grpo_joint_ab"]["track_a_deep_200_k4"]
        items_42 = build_forced_recovery_problems(
            "data/sft_v1/eval_problems.jsonl",
            n_problems=200,
            n_failures=4,
            family_targets=FAMILY_TARGETS_200,
            seed=42,
        )
        rep_v2_42 = evaluate_forced_recovery_condition(
            v2_model,
            items_42,
            entry="post_back",
            condition="three_zone_latest_1",
            k=1,
            temperature=0.0,
            max_turns=14,
            max_cmd_tokens=140,
            batch_problems=20,
            device=device,
            seed=42,
            return_outcomes=True,
            backend="track_a",
            wit_policy=wit_policy,
        )
        _attach_wilson_cis(rep_v2_42)
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()

        paired_42 = compare_outcomes_paired(
            _compact_outcomes_for_mcnemar(rep_v2_42["problem_outcomes"]),
            _compact_outcomes_for_mcnemar(v1_k4_cached["problem_outcomes"]),
            label_a="grpo_joint_ab_v2",
            label_b="grpo_joint_ab_v1_exp12",
        )
        results["deep_forced_k4"]["seed_42_exp12_match"] = {
            "seed": 42,
            "v2": rep_v2_42,
            "v1_cached_summary": {k: v for k, v in v1_k4_cached.items() if k != "problem_outcomes"},
            "paired_v2_vs_v1": paired_42,
        }
        _save_json(out_path, results)
        print(
            f"  [Deep k4 seed=42 (Exp12 match)] v2={rep_v2_42['pass_count']}/200 "
            f"({rep_v2_42['pass@1']*100:.1f}%) vs v1={v1_k4_cached['pass_count']}/200 "
            f"({v1_k4_cached['pass@1']*100:.1f}%) | "
            f"McNemar b={paired_42['overall']['b']} c={paired_42['overall']['c']} "
            f"p={paired_42['overall']['p_value']:.4f} | "
            f"rep_wrong={rep_v2_42['reproposed_wrong_eps']} | E_TERM={rep_v2_42['e_term_rate']*100:.2f}% | "
            f"EVAL={rep_v2_42['eval_eps']}/200 | peak_tok={rep_v2_42['avg_peak_prompt_tokens']:.1f} | "
            f"vram={rep_v2_42['peak_vram_gb']}GB ({rep_v2_42['elapsed_s']}s)",
            flush=True,
        )
    else:
        r42 = results["deep_forced_k4"]["seed_42_exp12_match"]["v2"]
        print(f"  [Deep k4 seed=42] (cached) v2={r42['pass_count']}/200", flush=True)

    # 1B. Prompt seed=202707 fresh head-to-head (v2 vs v1 on identical 202707 prefixes)
    if "seed_202707_paired" not in results["deep_forced_k4"]:
        items_202707 = build_forced_recovery_problems(
            "data/sft_v1/eval_problems.jsonl",
            n_problems=200,
            n_failures=4,
            family_targets=FAMILY_TARGETS_200,
            seed=202707,
        )
        rep_v2_202707 = evaluate_forced_recovery_condition(
            v2_model,
            items_202707,
            entry="post_back",
            condition="three_zone_latest_1",
            k=1,
            temperature=0.0,
            max_turns=14,
            max_cmd_tokens=140,
            batch_problems=20,
            device=device,
            seed=202707,
            return_outcomes=True,
            backend="track_a",
            wit_policy=wit_policy,
        )
        _attach_wilson_cis(rep_v2_202707)

        # Temporarily load v1 on GPU for the 25s paired seed=202707 check, then free
        v1_model, _ = load_checkpoint(v1_checkpoint, device=device)
        rep_v1_202707 = evaluate_forced_recovery_condition(
            v1_model,
            items_202707,
            entry="post_back",
            condition="three_zone_latest_1",
            k=1,
            temperature=0.0,
            max_turns=14,
            max_cmd_tokens=140,
            batch_problems=20,
            device=device,
            seed=202707,
            return_outcomes=True,
            backend="track_a",
            wit_policy=wit_policy,
        )
        _attach_wilson_cis(rep_v1_202707)
        del v1_model
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()

        paired_202707 = compare_outcomes_paired(
            _compact_outcomes_for_mcnemar(rep_v2_202707["problem_outcomes"]),
            _compact_outcomes_for_mcnemar(rep_v1_202707["problem_outcomes"]),
            label_a="grpo_joint_ab_v2",
            label_b="grpo_joint_ab_v1",
        )
        results["deep_forced_k4"]["seed_202707_paired"] = {
            "seed": 202707,
            "v2": rep_v2_202707,
            "v1": rep_v1_202707,
            "paired_v2_vs_v1": paired_202707,
        }
        _save_json(out_path, results)
        print(
            f"  [Deep k4 seed=202707] v2={rep_v2_202707['pass_count']}/200 "
            f"({rep_v2_202707['pass@1']*100:.1f}%) vs v1={rep_v1_202707['pass_count']}/200 "
            f"({rep_v1_202707['pass@1']*100:.1f}%) | "
            f"McNemar b={paired_202707['overall']['b']} c={paired_202707['overall']['c']} "
            f"p={paired_202707['overall']['p_value']:.4f} | "
            f"rep_wrong={rep_v2_202707['reproposed_wrong_eps']} | EVAL={rep_v2_202707['eval_eps']}/200",
            flush=True,
        )
    else:
        r20 = results["deep_forced_k4"]["seed_202707_paired"]["v2"]
        print(f"  [Deep k4 seed=202707] (cached) v2={r20['pass_count']}/200", flush=True)

    # =========================================================================
    # 2. Compute-Matched Test-Time Search Arms A/B/C (B in {16, 64, 256})
    # =========================================================================
    search_suites: list[tuple[str, str, list[dict[str, Any]], int, int, int, int, int]] = [
        # (name, backend, probs, max_turns, max_cmd, arm_a_batch_ep, arm_b_batch_p, arm_c_batch_p)
        (
            "track_a_ood_180",
            "track_a",
            load_eval_problems("data/sft_v2/ood_eval_problems.jsonl"),
            14,
            140,
            64,
            48,
            24,
        ),
        (
            "lean_extended_105",
            "lean",
            list(LEAN_EXTENDED_TRANSFER_BENCHMARK),
            20,
            140,
            48,
            24,
            16,
        ),
        (
            "souper_52",
            "track_a",
            list(SOUPER_TRANSFER_BENCHMARK),
            14,
            140,
            64,
            48,
            24,
        ),
    ]

    for s_idx, (bname, backend, probs, max_turns, max_cmd, ba_ep, bb_p, bc_p) in enumerate(
        search_suites, start=2
    ):
        print(
            f"\n================ [{s_idx}/4] Search: {bname} (n={len(probs)}, backend={backend}) ================",
            flush=True,
        )
        results["search_benchmarks"].setdefault(bname, {})

        # Arm A: Parallel Best-of-N (exact compute-matched up to max(budgets)=256)
        if "arm_a_best_of_n" in results["search_benchmarks"][bname]:
            rep_a = results["search_benchmarks"][bname]["arm_a_best_of_n"]
            print(
                f"  [Arm A Best-of-N] (cached) B=256:{rep_a['at_budget']['256']['pass_count']}/{len(probs)}",
                flush=True,
            )
        else:
            rep_a = run_arm_a_best_of_n(
                v2_model,
                probs,
                backend=backend,
                wit_policy=wit_policy,
                k_ladder=k_ladder,
                budgets=budgets,
                max_turns=max_turns,
                max_cmd_tokens=max_cmd,
                batch_episodes=ba_ep,
                stop_at_budget=True,
                device=device,
                seed=search_seed,
            )
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
            results["search_benchmarks"][bname]["arm_a_best_of_n"] = rep_a
            _save_json(out_path, results)
            b_str = " | ".join(
                f"B={B}:{rep_a['at_budget'][str(B)]['pass_count']}/{len(probs)} "
                f"({rep_a['at_budget'][str(B)]['pass_rate']*100:.1f}%)"
                for B in budgets
            )
            print(
                f"  [Arm A Best-of-N] {b_str} | EVAL_sol={rep_a['solved_with_eval']} "
                f"LEARN_sol={rep_a['solved_with_learn']} dup_ban={rep_a['total_dup_ban_count']} "
                f"ax={rep_a['pure_tracked_axioms']} vram={rep_a['peak_vram_gb']}GB ({rep_a['elapsed_s']}s)",
                flush=True,
            )

        # Arm B: Cross-Attempt BAN Escalation
        if "arm_b_ban_escalation" in results["search_benchmarks"][bname]:
            rep_b = results["search_benchmarks"][bname]["arm_b_ban_escalation"]
            print(
                f"  [Arm B BAN-Escal] (cached) B=256:{rep_b['at_budget']['256']['pass_count']}/{len(probs)}",
                flush=True,
            )
        else:
            rep_b = run_arm_b_ban_escalation(
                v2_model,
                probs,
                backend=backend,
                wit_policy=wit_policy,
                budgets=budgets,
                attempt_turns=min(12, max_turns),
                max_bans_per_session=6,
                max_cmd_tokens=max_cmd,
                batch_problems=bb_p,
                device=device,
                seed=search_seed,
            )
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
            results["search_benchmarks"][bname]["arm_b_ban_escalation"] = rep_b
            _save_json(out_path, results)
            b_str = " | ".join(
                f"B={B}:{rep_b['at_budget'][str(B)]['pass_count']}/{len(probs)} "
                f"({rep_b['at_budget'][str(B)]['pass_rate']*100:.1f}%)"
                for B in budgets
            )
            print(
                f"  [Arm B BAN-Escal] {b_str} | bans={rep_b['total_ban_escalations']} "
                f"EVAL_sol={rep_b['solved_with_eval']} LEARN_sol={rep_b['solved_with_learn']} "
                f"dup_ban={rep_b['total_dup_ban_count']} ax={rep_b['pure_tracked_axioms']} "
                f"vram={rep_b['peak_vram_gb']}GB ({rep_b['elapsed_s']}s)",
                flush=True,
            )

        # Arm C: Verifier-Pruned Best-First Tree Search
        if "arm_c_bfs_tree" in results["search_benchmarks"][bname]:
            rep_c = results["search_benchmarks"][bname]["arm_c_bfs_tree"]
            print(
                f"  [Arm C BFS-Tree ] (cached) B=256:{rep_c['at_budget']['256']['pass_count']}/{len(probs)}",
                flush=True,
            )
        else:
            rep_c = run_arm_c_bfs_tree(
                v2_model,
                probs,
                backend=backend,
                wit_policy=wit_policy,
                budgets=budgets,
                branch_factor=4,
                max_depth=max_turns,
                max_cmd_tokens=max_cmd,
                batch_problems=bc_p,
                device=device,
                seed=search_seed,
            )
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
            results["search_benchmarks"][bname]["arm_c_bfs_tree"] = rep_c
            _save_json(out_path, results)
            b_str = " | ".join(
                f"B={B}:{rep_c['at_budget'][str(B)]['pass_count']}/{len(probs)} "
                f"({rep_c['at_budget'][str(B)]['pass_rate']*100:.1f}%)"
                for B in budgets
            )
            print(
                f"  [Arm C BFS-Tree ] {b_str} | pruned={rep_c['total_pruned_fails']} "
                f"EVAL_sol={rep_c['solved_with_eval']} LEARN_sol={rep_c['solved_with_learn']} "
                f"dup_ban={rep_c['total_dup_ban_count']} ax={rep_c['pure_tracked_axioms']} "
                f"vram={rep_c['peak_vram_gb']}GB ({rep_c['elapsed_s']}s)",
                flush=True,
            )

        # Paired McNemar across Arms A/B/C at every budget B
        results["search_paired_arms"][bname] = {}
        for B in budgets:
            oa = _outcomes_at_budget(rep_a["problem_outcomes"], B)
            ob = _outcomes_at_budget(rep_b["problem_outcomes"], B)
            oc = _outcomes_at_budget(rep_c["problem_outcomes"], B)
            results["search_paired_arms"][bname][str(B)] = {
                "ban_vs_bon": compare_outcomes_paired(ob, oa, label_a="arm_b_ban", label_b="arm_a_bon"),
                "bfs_vs_bon": compare_outcomes_paired(oc, oa, label_a="arm_c_bfs", label_b="arm_a_bon"),
                "bfs_vs_ban": compare_outcomes_paired(oc, ob, label_a="arm_c_bfs", label_b="arm_b_ban"),
            }

        # Pair Track-A OOD 180 directly against v1 Exp 13 across every arm & budget
        if bname == "track_a_ood_180" and Path(exp13_json).exists():
            exp13_data = json.loads(Path(exp13_json).read_text(encoding="utf-8"))
            v1_ood = exp13_data.get("benchmarks", {}).get("track_a_ood_180", {})
            results["search_paired_vs_v1_exp13"]["track_a_ood_180"] = {}
            for arm_key in ("arm_a_best_of_n", "arm_b_ban_escalation", "arm_c_bfs_tree"):
                if arm_key in v1_ood:
                    results["search_paired_vs_v1_exp13"]["track_a_ood_180"][arm_key] = {}
                    for B in budgets:
                        o_v2 = _outcomes_at_budget(results["search_benchmarks"][bname][arm_key]["problem_outcomes"], B)
                        o_v1 = _outcomes_at_budget(v1_ood[arm_key]["problem_outcomes"], B)
                        results["search_paired_vs_v1_exp13"]["track_a_ood_180"][arm_key][str(B)] = (
                            compare_outcomes_paired(o_v2, o_v1, label_a="v2", label_b="v1_exp13")
                        )

        _save_json(out_path, results)

    results["meta"]["total_elapsed_s"] = round(time.time() - t_all, 2)
    _save_json(out_path, results)
    print(f"\nSaved Experiment 14b results to {out_path} ({results['meta']['total_elapsed_s']}s)", flush=True)
    return results


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Experiments 14 & 14b Phase 6.3 Evaluation Drivers")
    sub = p.add_subparsers(dest="cmd", required=True)

    pt = sub.add_parser("powered_transfer", help="Powered 105-theorem Lean + 52-target Souper transfer eval")
    pt.add_argument("--out-json", type=str, default="checkpoints/exp14_phase63_results.json")
    pt.add_argument("--device", type=str, default="cuda")
    pt.add_argument("--batch-problems", type=int, default=25)
    pt.add_argument("--seed", type=int, default=42)

    ev = sub.add_parser("eval_v2", help="Full Experiment 14 evaluation matrix for Joint v2 checkpoints")
    ev.add_argument("--sft-ckpt", type=str, default="checkpoints/sft_joint_ab_v2_plain_12l_256d.pt")
    ev.add_argument("--grpo-ckpt", type=str, default="checkpoints/grpo_joint_ab_v2_plain_12l_256d.pt")
    ev.add_argument("--out-json", type=str, default="checkpoints/exp14_phase63_results.json")
    ev.add_argument("--device", type=str, default="cuda")
    ev.add_argument("--batch-problems", type=int, default=25)
    ev.add_argument("--seed", type=int, default=42)

    e14b = sub.add_parser("exp14b", help="Experiment 14b: v2 Deep k_fail=4 guardrail & Arms A/B/C search")
    e14b.add_argument("--checkpoint", type=str, default="checkpoints/grpo_joint_ab_v2_plain_12l_256d.pt")
    e14b.add_argument("--v1-checkpoint", type=str, default="checkpoints/grpo_joint_ab_plain_12l_256d.pt")
    e14b.add_argument("--exp12-json", type=str, default="checkpoints/exp12_joint_grpo.json")
    e14b.add_argument("--exp13-json", type=str, default="checkpoints/exp13_test_time_search.json")
    e14b.add_argument("--out-json", type=str, default="checkpoints/exp14b_v2_search_and_k4.json")
    e14b.add_argument("--wit-policy", type=str, default="latest_1")
    e14b.add_argument("--device", type=str, default="cuda")
    e14b.add_argument("--seed", type=int, default=42)

    args = p.parse_args(argv)
    if args.cmd == "powered_transfer":
        run_powered_transfer(
            out_json=args.out_json,
            device=args.device,
            batch_problems=args.batch_problems,
            seed=args.seed,
        )
    elif args.cmd == "eval_v2":
        run_eval_v2(
            sft_ckpt=args.sft_ckpt,
            grpo_ckpt=args.grpo_ckpt,
            out_json=args.out_json,
            device=args.device,
            batch_problems=args.batch_problems,
            seed=args.seed,
        )
    else:
        run_exp14b(
            v2_checkpoint=args.checkpoint,
            v1_checkpoint=args.v1_checkpoint,
            exp12_json=args.exp12_json,
            exp13_json=args.exp13_json,
            out_json=args.out_json,
            wit_policy=args.wit_policy,
            device=args.device,
            search_seed=args.seed,
        )


if __name__ == "__main__":
    main()
