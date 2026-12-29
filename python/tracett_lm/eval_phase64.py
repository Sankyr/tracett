"""Milestone 6 Phase 6.4 (Experiment 15): Parameter Scaling Sweep (`3M -> 9.71M -> 28M`),
Conditional `28M` Multi-BAN GRPO Evaluation, and `28M` Test-Time Search Scaling Check.

Incremental JSON checkpointing to `checkpoints/exp15_scaling_and_search.json` after every
major model evaluation and search arm.

Subcommands:
  eval_scaling   : Evaluate 3M SFT (`8l_160d`) + 28M SFT (`16l_384d`), pair against cached
                   9.71M SFT (`exp14_phase63_results.json`), and measure matched latency/VRAM.
  eval_grpo_28m  : Evaluate 28M GRPO (`grpo_joint_ab_v2_plain_16l_384d.pt`) on the full greedy
                   scaling matrix + Track-A Deep `k_fail = 4` (`n = 200`), paired against 9.71M
                   `grpo_joint_ab_v2` and 28M SFT.
  eval_search_28m: Run Compute-Matched Search Arms A/B/C (`B in {16, 64, 256}`, `wit_policy="latest_1"`)
                   on the best 28M checkpoint across Track-A OOD 180, Track-B OOD 180, Lean 105
                   (zero-axiom audited), and Souper 52, paired against 9.71M Exp 14b search.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import torch

from tracett_lm.ablations import (
    build_forced_recovery_problems,
    evaluate_forced_recovery_condition,
    evaluate_policy_batched,
    load_eval_problems,
    wilson_ci,
)
from tracett_lm.data.track_b import build_track_b_forced_recovery_problems
from tracett_lm.eval_phase63 import _add_wilson_fields, _audit_track_a_wit_eval, _eval_lean_k1_with_audit
from tracett_lm.fullset_eval import build_disjoint_rung1_eval, compare_outcomes_paired
from tracett_lm.train.rollouts import collect_batched_rollouts
from tracett_lm.eval.benchmarks.lean_transfer import LEAN_EXTENDED_TRANSFER_BENCHMARK, LEAN_INIT_TRANSFER_BENCHMARK
from tracett_lm.eval.benchmarks.souper import SOUPER_TRANSFER_BENCHMARK
from tracett_lm.eval.benchmarks.spec import SPEC_WORKED_EXAMPLES
from tracett_lm.model.checkpoint import load_checkpoint
from tracett_lm.search import (
    DEFAULT_BUDGETS,
    _outcomes_at_budget,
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

BENCHMARK_KEYS = (
    "spec_track_a_4",
    "spec_track_b_5",
    "track_a_id_500",
    "track_a_rung1_140",
    "track_a_ood_180",
    "track_b_id_500",
    "track_b_ood_180",
    "track_b_reach_k4_100",
    "lean_init_30_k1",
)


def _save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _load_json(path: Path) -> dict[str, Any]:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _compact(outcomes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"id": o["id"], "family": o["family"], "passed": bool(o["passed"])} for o in outcomes]


def _load_all_eval_suites() -> dict[str, tuple[list[dict[str, Any]], str, int]]:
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
    ta_r1_140 = build_disjoint_rung1_eval(per_template=20, exclude_keys=ta_excl, seed=202707)
    tb_id_500 = load_eval_problems("data/track_b_v1/eval_problems.jsonl")
    tb_ood_180 = load_eval_problems("data/track_b_v1/ood_eval_problems.jsonl")
    reach_all = [p for p in tb_id_500 if p["family"] == "reach_invariants"]
    tb_reach_k4 = build_track_b_forced_recovery_problems(reach_all, n_failures=4, max_per_family=100)
    return {
        "spec_track_a_4": (spec_a, "track_a", 16),
        "spec_track_b_5": (spec_b, "lean", 20),
        "track_a_id_500": (ta_id_500, "track_a", 16),
        "track_a_rung1_140": (ta_r1_140, "track_a", 16),
        "track_a_ood_180": (ta_ood_180, "track_a", 16),
        "track_b_id_500": (tb_id_500, "lean", 20),
        "track_b_ood_180": (tb_ood_180, "lean", 20),
        "track_b_reach_k4_100": (tb_reach_k4, "lean", 20),
        "lean_init_30_k1": (list(LEAN_INIT_TRANSFER_BENCHMARK), "lean", 24),
    }


def _measure_rollout_latency_and_vram(
    model: torch.nn.Module,
    problems: list[dict[str, Any]],
    *,
    device: str = "cuda",
    wit_policy: str = "latest_1",
) -> dict[str, Any]:
    """Measure matched greedy KV-cached rollout latency (ms/token) and peak eval VRAM on 20 Track-A problems."""
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        torch.cuda.synchronize(dev)
    # 1 warmup call (2 problems) so CUDA allocator/kernels are warm
    _ = collect_batched_rollouts(
        model, problems[:2], group_size=1, device=device, max_turns=12, temperature=0.0,
        use_mask=True, backend="track_a", wit_policy=wit_policy, seed=42,
    )
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    groups = collect_batched_rollouts(
        model, problems[:20], group_size=1, device=device, max_turns=14, temperature=0.0,
        use_mask=True, backend="track_a", wit_policy=wit_policy, seed=42,
    )
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        peak_vram_gb = torch.cuda.max_memory_allocated(dev) / 1e9
    else:
        peak_vram_gb = 0.0
    elapsed_s = time.perf_counter() - t0
    gen_tokens = sum(sum(len(t.cmd_tokens) for t in g[0].turns) for g in groups)
    return {
        "n_problems": len(problems[:20]),
        "total_gen_tokens": gen_tokens,
        "elapsed_s": round(elapsed_s, 3),
        "ms_per_token": round(1000.0 * elapsed_s / max(1, gen_tokens), 3),
        "tokens_per_sec": round(gen_tokens / max(1e-6, elapsed_s), 2),
        "peak_eval_vram_gb": round(peak_vram_gb, 3),
    }


def _eval_full_greedy_matrix(
    checkpoint: str | Path,
    *,
    label: str,
    suites: dict[str, tuple[list[dict[str, Any]], str, int]],
    device: str = "cuda",
    wit_policy: str = "latest_1",
    batch_problems: int = 20,
    seed: int = 42,
    existing_entry: dict[str, Any] | None = None,
    save_cb: Any = None,
) -> dict[str, Any]:
    """Evaluate a checkpoint across the entire Phase 6.4 greedy matrix with incremental saving."""
    t0 = time.perf_counter()
    model, ckpt = load_checkpoint(checkpoint, device=device)
    model.eval()
    dev = torch.device(device)

    entry = dict(existing_entry or {})
    entry.update(
        {
            "checkpoint": str(checkpoint),
            "label": label,
            "params": model.count_parameters(),
            "best_step": ckpt.get("best_step") or ckpt.get("step") or ckpt.get("grpo_step"),
            "val_loss": ckpt.get("val_loss") or ckpt.get("best_val_loss"),
            "val_ppl": ckpt.get("val_ppl"),
            "wit_policy": wit_policy,
        }
    )
    entry.setdefault("benchmarks", {})

    if "latency_vram" not in entry:
        entry["latency_vram"] = _measure_rollout_latency_and_vram(
            model, suites["track_a_id_500"][0], device=device, wit_policy=wit_policy
        )
        print(
            f"  [{label:14s} latency/VRAM ] {entry['latency_vram']['ms_per_token']} ms/tok "
            f"({entry['latency_vram']['tokens_per_sec']} tok/s) | peak_eval_vram={entry['latency_vram']['peak_eval_vram_gb']}GB",
            flush=True,
        )
        if save_cb:
            save_cb(entry)

    for bname in BENCHMARK_KEYS:
        if bname in entry["benchmarks"]:
            r = entry["benchmarks"][bname]
            print(f"  [{label:14s} {bname:20s}] (cached) {r['pass_count']}/{r['num_problems']}", flush=True)
            continue
        probs, backend, mt = suites[bname]
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        ts = time.perf_counter()
        bp = min(batch_problems, 16) if (backend == "lean" and entry["params"] > 20_000_000) else batch_problems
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
                batch_problems=bp,
                seed=seed,
                return_outcomes=True,
            )
        )
        rep["elapsed_s"] = round(time.perf_counter() - ts, 2)
        rep["peak_vram_gb"] = round(torch.cuda.max_memory_allocated(dev) / 1e9, 3) if dev.type == "cuda" else 0.0
        entry["benchmarks"][bname] = rep
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        print(
            f"  [{label:14s} {bname:20s}] {rep['pass_count']}/{rep['num_problems']} "
            f"({rep['pass@1']*100:.1f}%, CI [{rep['wilson_95'][0]*100:.1f}%, {rep['wilson_95'][1]*100:.1f}%]) "
            f"E_TERM={rep['e_term_rate']*100:.2f}% vram={rep['peak_vram_gb']}GB ({rep['elapsed_s']}s)",
            flush=True,
        )
        if save_cb:
            save_cb(entry)

    # Lean 105 + strict zero-axiom & mid-branch LEARN audit
    if "lean_105_k1" not in entry:
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        bp_l = min(batch_problems, 16) if entry["params"] > 20_000_000 else batch_problems
        rep_l1, audit = _eval_lean_k1_with_audit(
            model,
            list(LEAN_EXTENDED_TRANSFER_BENCHMARK),
            device=device,
            wit_policy=wit_policy,
            max_turns=24,
            batch_problems=bp_l,
            seed=seed,
        )
        rep_l1["peak_vram_gb"] = round(torch.cuda.max_memory_allocated(dev) / 1e9, 3) if dev.type == "cuda" else 0.0
        entry["lean_105_k1"] = rep_l1
        entry["lean_105_zero_axiom_audit"] = audit
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        print(
            f"  [{label:14s} lean_105_k1         ] {rep_l1['pass_count']}/105 ({rep_l1['pass@1']*100:.1f}%) "
            f"| pure_0ax={audit['pure_0ax']}/{audit['pure_total']} viol={audit['pure_via_smt']} "
            f"| LEARN_sol={audit['mid_branch_learn_solved']}/{audit['mid_branch_learn_eps']} ({rep_l1['elapsed_s']}s)",
            flush=True,
        )
        if save_cb:
            save_cb(entry)

    # Souper 52 k=1
    if "souper_52_k1" not in entry:
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        ts = time.perf_counter()
        rep_s1 = _add_wilson_fields(
            evaluate_policy_batched(
                model,
                list(SOUPER_TRANSFER_BENCHMARK),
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
        rep_s1["elapsed_s"] = round(time.perf_counter() - ts, 2)
        rep_s1["peak_vram_gb"] = round(torch.cuda.max_memory_allocated(dev) / 1e9, 3) if dev.type == "cuda" else 0.0
        entry["souper_52_k1"] = rep_s1
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        print(
            f"  [{label:14s} souper_52_k1        ] {rep_s1['pass_count']}/52 ({rep_s1['pass@1']*100:.1f}%) "
            f"E_TERM={rep_s1['e_term_rate']*100:.2f}% ({rep_s1['elapsed_s']}s)",
            flush=True,
        )
        if save_cb:
            save_cb(entry)

    # Witness-driven EVAL audits on Track-A OOD 180 and Souper 52
    if "track_a_ood_eval_audit" not in entry:
        entry["track_a_ood_eval_audit"] = _audit_track_a_wit_eval(
            model, suites["track_a_ood_180"][0], device=device, wit_policy=wit_policy, max_turns=16,
            batch_problems=batch_problems,
        )
        entry["souper_eval_audit"] = _audit_track_a_wit_eval(
            model, list(SOUPER_TRANSFER_BENCHMARK), device=device, wit_policy=wit_policy, max_turns=16,
            batch_problems=batch_problems,
        )
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        print(
            f"  [{label:14s} EVAL audits         ] OOD180 EVAL={entry['track_a_ood_eval_audit']['eval_eps']}/180 "
            f"(wit={entry['track_a_ood_eval_audit']['wit_eval_eps']}, wit_sol={entry['track_a_ood_eval_audit']['wit_eval_solved']}) | "
            f"Souper52 EVAL={entry['souper_eval_audit']['eval_eps']}/52",
            flush=True,
        )
        if save_cb:
            save_cb(entry)

    entry["eval_total_elapsed_s"] = round(time.perf_counter() - t0, 2)
    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return entry


def _pair_model_entries(entry_a: dict[str, Any], entry_b: dict[str, Any], label_a: str, label_b: str) -> dict[str, Any]:
    paired: dict[str, Any] = {}
    for bname in BENCHMARK_KEYS:
        if bname in entry_a.get("benchmarks", {}) and bname in entry_b.get("benchmarks", {}):
            paired[bname] = compare_outcomes_paired(
                _compact(entry_a["benchmarks"][bname]["problem_outcomes"]),
                _compact(entry_b["benchmarks"][bname]["problem_outcomes"]),
                label_a=label_a,
                label_b=label_b,
            )
    for extra in ("lean_105_k1", "souper_52_k1"):
        if extra in entry_a and extra in entry_b:
            paired[extra] = compare_outcomes_paired(
                _compact(entry_a[extra]["problem_outcomes"]),
                _compact(entry_b[extra]["problem_outcomes"]),
                label_a=label_a,
                label_b=label_b,
            )
    return paired


def run_eval_scaling(
    *,
    ckpt_3m: str = "checkpoints/sft_joint_ab_v2_plain_8l_160d.pt",
    ckpt_10m: str = "checkpoints/sft_joint_ab_v2_plain_12l_256d.pt",
    ckpt_28m: str = "checkpoints/sft_joint_ab_v2_plain_16l_384d.pt",
    exp14_json: str = "checkpoints/exp14_phase63_results.json",
    out_json: str = "checkpoints/exp15_scaling_and_search.json",
    device: str = "cuda",
    wit_policy: str = "latest_1",
    seed: int = 42,
) -> dict[str, Any]:
    out_path = Path(out_json)
    results = _load_json(out_path)
    results.setdefault("meta", {})
    results["meta"]["wit_policy"] = wit_policy
    results["meta"]["seed"] = seed
    results.setdefault("scaling_sft", {})
    results.setdefault("scaling_paired", {})

    suites = _load_all_eval_suites()

    # Reuse cached 9.71M SFT outcomes from exp14_phase63_results.json + measure matched latency/VRAM
    if "sft_10m" not in results["scaling_sft"]:
        exp14 = json.loads(Path(exp14_json).read_text(encoding="utf-8"))
        cached_10m = dict(exp14["models"]["sft_joint_ab_v2"])
        m10, ck10 = load_checkpoint(ckpt_10m, device=device)
        m10.eval()
        cached_10m["params"] = m10.count_parameters()
        cached_10m["val_loss"] = ck10.get("val_loss") or ck10.get("best_val_loss")
        cached_10m["val_ppl"] = ck10.get("val_ppl")
        cached_10m["latency_vram"] = _measure_rollout_latency_and_vram(
            m10, suites["track_a_id_500"][0], device=device, wit_policy=wit_policy
        )
        del m10
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        results["scaling_sft"]["sft_10m"] = cached_10m
        _save_json(out_path, results)
        print(
            f"  [sft_10m cached] params={cached_10m['params']:,} | latency={cached_10m['latency_vram']['ms_per_token']} ms/tok "
            f"| peak_eval_vram={cached_10m['latency_vram']['peak_eval_vram_gb']}GB",
            flush=True,
        )

    # Evaluate 3M SFT
    print("\n================ [Scaling SFT 1/2] 3M (8l_160d) ================", flush=True)
    def _save_3m(e: dict[str, Any]) -> None:
        results["scaling_sft"]["sft_3m"] = e
        _save_json(out_path, results)
    results["scaling_sft"]["sft_3m"] = _eval_full_greedy_matrix(
        ckpt_3m,
        label="sft_3m",
        suites=suites,
        device=device,
        wit_policy=wit_policy,
        batch_problems=25,
        seed=seed,
        existing_entry=results["scaling_sft"].get("sft_3m"),
        save_cb=_save_3m,
    )
    _save_json(out_path, results)

    # Evaluate 28M SFT
    print("\n================ [Scaling SFT 2/2] 28M (16l_384d) ================", flush=True)
    def _save_28m(e: dict[str, Any]) -> None:
        results["scaling_sft"]["sft_28m"] = e
        _save_json(out_path, results)
    results["scaling_sft"]["sft_28m"] = _eval_full_greedy_matrix(
        ckpt_28m,
        label="sft_28m",
        suites=suites,
        device=device,
        wit_policy=wit_policy,
        batch_problems=16,
        seed=seed,
        existing_entry=results["scaling_sft"].get("sft_28m"),
        save_cb=_save_28m,
    )
    _save_json(out_path, results)

    # Exact paired McNemar's tests across 3M, 9.71M, 28M
    results["scaling_paired"]["sft_28m_vs_10m"] = _pair_model_entries(
        results["scaling_sft"]["sft_28m"], results["scaling_sft"]["sft_10m"], "sft_28m", "sft_10m"
    )
    results["scaling_paired"]["sft_10m_vs_3m"] = _pair_model_entries(
        results["scaling_sft"]["sft_10m"], results["scaling_sft"]["sft_3m"], "sft_10m", "sft_3m"
    )
    results["scaling_paired"]["sft_28m_vs_3m"] = _pair_model_entries(
        results["scaling_sft"]["sft_28m"], results["scaling_sft"]["sft_3m"], "sft_28m", "sft_3m"
    )
    _save_json(out_path, results)
    print(f"\nSaved 3M -> 9.71M -> 28M SFT scaling matrix to {out_path}", flush=True)
    return results


def run_eval_grpo_28m(
    *,
    ckpt_grpo_28m: str = "checkpoints/grpo_joint_ab_v2_plain_16l_384d.pt",
    exp14_json: str = "checkpoints/exp14_phase63_results.json",
    exp14b_json: str = "checkpoints/exp14b_v2_search_and_k4.json",
    out_json: str = "checkpoints/exp15_scaling_and_search.json",
    device: str = "cuda",
    wit_policy: str = "latest_1",
    seed: int = 42,
) -> dict[str, Any]:
    out_path = Path(out_json)
    results = _load_json(out_path)
    suites = _load_all_eval_suites()

    print("\n================ [28M GRPO] Full Greedy Matrix + Deep k_fail=4 ================", flush=True)
    def _save_g28(e: dict[str, Any]) -> None:
        results["grpo_28m"] = e
        _save_json(out_path, results)

    g28 = _eval_full_greedy_matrix(
        ckpt_grpo_28m,
        label="grpo_28m",
        suites=suites,
        device=device,
        wit_policy=wit_policy,
        batch_problems=16,
        seed=seed,
        existing_entry=results.get("grpo_28m"),
        save_cb=_save_g28,
    )

    # Track-A Deep k_fail = 4 Guardrail (n=200, both seed=42 and seed=202707)
    g28.setdefault("deep_forced_k4", {})
    exp14b = json.loads(Path(exp14b_json).read_text(encoding="utf-8"))
    model, _ = load_checkpoint(ckpt_grpo_28m, device=device)
    model.eval()
    for tag, sd, exp14b_key in (
        ("seed_42", 42, "seed_42_exp12_match"),
        ("seed_202707", 202707, "seed_202707_paired"),
    ):
        if tag not in g28["deep_forced_k4"]:
            items = build_forced_recovery_problems(
                "data/sft_v1/eval_problems.jsonl",
                n_problems=200,
                n_failures=4,
                family_targets=FAMILY_TARGETS_200,
                seed=sd,
            )
            rep = evaluate_forced_recovery_condition(
                model,
                items,
                entry="post_back",
                condition="three_zone_latest_1",
                k=1,
                temperature=0.0,
                max_turns=14,
                max_cmd_tokens=140,
                batch_problems=16,
                device=device,
                seed=sd,
                return_outcomes=True,
                backend="track_a",
                wit_policy=wit_policy,
            )
            _add_wilson_fields(rep)
            v2_10m_outcomes = exp14b["deep_forced_k4"][exp14b_key]["v2"]["problem_outcomes"]
            paired_k4 = compare_outcomes_paired(
                _compact(rep["problem_outcomes"]),
                _compact(v2_10m_outcomes),
                label_a="grpo_28m",
                label_b="grpo_10m_v2",
            )
            g28["deep_forced_k4"][tag] = {"report": rep, "paired_vs_10m_grpo_v2": paired_k4}
            results["grpo_28m"] = g28
            _save_json(out_path, results)
            ov = paired_k4["overall"]
            print(
                f"  [grpo_28m Deep k4 {tag}] {rep['pass_count']}/200 ({rep['pass@1']*100:.1f}%) vs "
                f"10M {ov['b_pass']}/200 | b={ov['b']} c={ov['c']} p={ov['p_value']:.4f} | "
                f"rep_wrong={rep['reproposed_wrong_eps']} E_TERM={rep['e_term_rate']*100:.2f}% "
                f"EVAL={rep['eval_eps']}/200 vram={rep['peak_vram_gb']}GB",
                flush=True,
            )
    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    # Pair grpo_28m against 9.71M grpo_joint_ab_v2 and against sft_28m
    exp14 = json.loads(Path(exp14_json).read_text(encoding="utf-8"))
    results.setdefault("grpo_28m_paired", {})
    results["grpo_28m_paired"]["grpo_28m_vs_grpo_10m_v2"] = _pair_model_entries(
        g28, exp14["models"]["grpo_joint_ab_v2"], "grpo_28m", "grpo_10m_v2"
    )
    if "sft_28m" in results.get("scaling_sft", {}):
        results["grpo_28m_paired"]["grpo_28m_vs_sft_28m"] = _pair_model_entries(
            g28, results["scaling_sft"]["sft_28m"], "grpo_28m", "sft_28m"
        )
    _save_json(out_path, results)
    print(f"\nSaved 28M GRPO evaluation + pairings to {out_path}", flush=True)
    return results


def run_eval_search_28m(
    *,
    checkpoint: str,
    exp14b_json: str = "checkpoints/exp14b_v2_search_and_k4.json",
    out_json: str = "checkpoints/exp15_scaling_and_search.json",
    budgets: tuple[int, ...] = DEFAULT_BUDGETS,
    k_ladder: tuple[int, ...] = (1, 4, 8, 16, 24, 32, 48, 64),
    wit_policy: str = "latest_1",
    device: str = "cuda",
    seed: int = 42,
) -> dict[str, Any]:
    out_path = Path(out_json)
    results = _load_json(out_path)
    results.setdefault("search_28m_meta", {})
    results["search_28m_meta"].update(
        {
            "checkpoint": str(checkpoint),
            "wit_policy": wit_policy,
            "budgets": list(budgets),
            "k_ladder": list(k_ladder),
            "seed": seed,
        }
    )
    results.setdefault("search_28m", {})
    results.setdefault("search_28m_paired_arms", {})
    results.setdefault("search_28m_paired_vs_10m_exp14b", {})
    _save_json(out_path, results)

    model, _ = load_checkpoint(checkpoint, device=device)
    model.eval()
    exp14b = json.loads(Path(exp14b_json).read_text(encoding="utf-8")) if Path(exp14b_json).exists() else {}

    search_suites: list[tuple[str, str, list[dict[str, Any]], int, int, int, int, int]] = [
        ("track_a_ood_180", "track_a", load_eval_problems("data/sft_v2/ood_eval_problems.jsonl"), 14, 140, 48, 32, 16),
        ("track_b_ood_180", "lean", load_eval_problems("data/track_b_v1/ood_eval_problems.jsonl"), 20, 140, 32, 16, 12),
        ("lean_extended_105", "lean", list(LEAN_EXTENDED_TRANSFER_BENCHMARK), 20, 140, 32, 16, 12),
        ("souper_52", "track_a", list(SOUPER_TRANSFER_BENCHMARK), 14, 140, 48, 32, 16),
    ]

    for s_idx, (bname, backend, probs, max_turns, max_cmd, ba_ep, bb_p, bc_p) in enumerate(search_suites, start=1):
        print(
            f"\n================ [28M Search {s_idx}/4] {bname} (n={len(probs)}, backend={backend}) ================",
            flush=True,
        )
        results["search_28m"].setdefault(bname, {})

        # Arm A: Best-of-N
        if "arm_a_best_of_n" in results["search_28m"][bname]:
            rep_a = results["search_28m"][bname]["arm_a_best_of_n"]
            print(f"  [Arm A Best-of-N] (cached) B=256:{rep_a['at_budget']['256']['pass_count']}/{len(probs)}", flush=True)
        else:
            rep_a = run_arm_a_best_of_n(
                model, probs, backend=backend, wit_policy=wit_policy,
                k_ladder=k_ladder, budgets=budgets, max_turns=max_turns, max_cmd_tokens=max_cmd,
                batch_episodes=ba_ep, stop_at_budget=True, device=device, seed=seed,
            )
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
            results["search_28m"][bname]["arm_a_best_of_n"] = rep_a
            _save_json(out_path, results)
            b_str = " | ".join(
                f"B={B}:{rep_a['at_budget'][str(B)]['pass_count']}/{len(probs)} ({rep_a['at_budget'][str(B)]['pass_rate']*100:.1f}%)"
                for B in budgets
            )
            print(
                f"  [Arm A Best-of-N] {b_str} | EVAL_sol={rep_a['solved_with_eval']} "
                f"LEARN_sol={rep_a['solved_with_learn']} dup_ban={rep_a['total_dup_ban_count']} "
                f"ax={rep_a['pure_tracked_axioms']} vram={rep_a['peak_vram_gb']}GB ({rep_a['elapsed_s']}s)",
                flush=True,
            )

        # Arm B: BAN Escalation
        if "arm_b_ban_escalation" in results["search_28m"][bname]:
            rep_b = results["search_28m"][bname]["arm_b_ban_escalation"]
            print(f"  [Arm B BAN-Escal] (cached) B=256:{rep_b['at_budget']['256']['pass_count']}/{len(probs)}", flush=True)
        else:
            rep_b = run_arm_b_ban_escalation(
                model, probs, backend=backend, wit_policy=wit_policy,
                budgets=budgets, attempt_turns=min(12, max_turns), max_bans_per_session=6,
                max_cmd_tokens=max_cmd, batch_problems=bb_p, device=device, seed=seed,
            )
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
            results["search_28m"][bname]["arm_b_ban_escalation"] = rep_b
            _save_json(out_path, results)
            b_str = " | ".join(
                f"B={B}:{rep_b['at_budget'][str(B)]['pass_count']}/{len(probs)} ({rep_b['at_budget'][str(B)]['pass_rate']*100:.1f}%)"
                for B in budgets
            )
            print(
                f"  [Arm B BAN-Escal] {b_str} | bans={rep_b['total_ban_escalations']} "
                f"EVAL_sol={rep_b['solved_with_eval']} LEARN_sol={rep_b['solved_with_learn']} "
                f"dup_ban={rep_b['total_dup_ban_count']} ax={rep_b['pure_tracked_axioms']} "
                f"vram={rep_b['peak_vram_gb']}GB ({rep_b['elapsed_s']}s)",
                flush=True,
            )

        # Arm C: BFS-Tree
        if "arm_c_bfs_tree" in results["search_28m"][bname]:
            rep_c = results["search_28m"][bname]["arm_c_bfs_tree"]
            print(f"  [Arm C BFS-Tree ] (cached) B=256:{rep_c['at_budget']['256']['pass_count']}/{len(probs)}", flush=True)
        else:
            rep_c = run_arm_c_bfs_tree(
                model, probs, backend=backend, wit_policy=wit_policy,
                budgets=budgets, branch_factor=4, max_depth=max_turns,
                max_cmd_tokens=max_cmd, batch_problems=bc_p, device=device, seed=seed,
            )
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
            results["search_28m"][bname]["arm_c_bfs_tree"] = rep_c
            _save_json(out_path, results)
            b_str = " | ".join(
                f"B={B}:{rep_c['at_budget'][str(B)]['pass_count']}/{len(probs)} ({rep_c['at_budget'][str(B)]['pass_rate']*100:.1f}%)"
                for B in budgets
            )
            print(
                f"  [Arm C BFS-Tree ] {b_str} | pruned={rep_c['total_pruned_fails']} "
                f"EVAL_sol={rep_c['solved_with_eval']} LEARN_sol={rep_c['solved_with_learn']} "
                f"dup_ban={rep_c['total_dup_ban_count']} ax={rep_c['pure_tracked_axioms']} "
                f"vram={rep_c['peak_vram_gb']}GB ({rep_c['elapsed_s']}s)",
                flush=True,
            )

        # Paired McNemar across 28M arms
        results["search_28m_paired_arms"][bname] = {}
        for B in budgets:
            oa = _outcomes_at_budget(rep_a["problem_outcomes"], B)
            ob = _outcomes_at_budget(rep_b["problem_outcomes"], B)
            oc = _outcomes_at_budget(rep_c["problem_outcomes"], B)
            results["search_28m_paired_arms"][bname][str(B)] = {
                "ban_vs_bon": compare_outcomes_paired(ob, oa, label_a="arm_b_ban", label_b="arm_a_bon"),
                "bfs_vs_bon": compare_outcomes_paired(oc, oa, label_a="arm_c_bfs", label_b="arm_a_bon"),
                "bfs_vs_ban": compare_outcomes_paired(oc, ob, label_a="arm_c_bfs", label_b="arm_b_ban"),
            }

        # Pair against cached 9.71M Exp 14b search where available
        m10_bench = exp14b.get("search_benchmarks", {}).get(bname)
        if m10_bench:
            results["search_28m_paired_vs_10m_exp14b"][bname] = {}
            for arm_key in ("arm_a_best_of_n", "arm_b_ban_escalation", "arm_c_bfs_tree"):
                if arm_key in m10_bench:
                    results["search_28m_paired_vs_10m_exp14b"][bname][arm_key] = {}
                    for B in budgets:
                        o28 = _outcomes_at_budget(results["search_28m"][bname][arm_key]["problem_outcomes"], B)
                        o10 = _outcomes_at_budget(m10_bench[arm_key]["problem_outcomes"], B)
                        results["search_28m_paired_vs_10m_exp14b"][bname][arm_key][str(B)] = (
                            compare_outcomes_paired(o28, o10, label_a="28m", label_b="10m_exp14b")
                        )

        _save_json(out_path, results)

    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    print(f"\nSaved 28M test-time search scaling results to {out_path}", flush=True)
    return results


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Phase 6.4 (Experiment 15): Scaling Sweep & 28M Search")
    sub = p.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("eval_scaling")
    p1.add_argument("--ckpt-3m", default="checkpoints/sft_joint_ab_v2_plain_8l_160d.pt")
    p1.add_argument("--ckpt-10m", default="checkpoints/sft_joint_ab_v2_plain_12l_256d.pt")
    p1.add_argument("--ckpt-28m", default="checkpoints/sft_joint_ab_v2_plain_16l_384d.pt")
    p1.add_argument("--exp14-json", default="checkpoints/exp14_phase63_results.json")
    p1.add_argument("--out-json", default="checkpoints/exp15_scaling_and_search.json")
    p1.add_argument("--device", default="cuda")
    p1.add_argument("--seed", type=int, default=42)

    p2 = sub.add_parser("eval_grpo_28m")
    p2.add_argument("--checkpoint", default="checkpoints/grpo_joint_ab_v2_plain_16l_384d.pt")
    p2.add_argument("--exp14-json", default="checkpoints/exp14_phase63_results.json")
    p2.add_argument("--exp14b-json", default="checkpoints/exp14b_v2_search_and_k4.json")
    p2.add_argument("--out-json", default="checkpoints/exp15_scaling_and_search.json")
    p2.add_argument("--device", default="cuda")
    p2.add_argument("--seed", type=int, default=42)

    p3 = sub.add_parser("eval_search_28m")
    p3.add_argument("--checkpoint", required=True)
    p3.add_argument("--exp14b-json", default="checkpoints/exp14b_v2_search_and_k4.json")
    p3.add_argument("--out-json", default="checkpoints/exp15_scaling_and_search.json")
    p3.add_argument("--device", default="cuda")
    p3.add_argument("--seed", type=int, default=42)

    args = p.parse_args(argv)
    if args.cmd == "eval_scaling":
        run_eval_scaling(
            ckpt_3m=args.ckpt_3m,
            ckpt_10m=args.ckpt_10m,
            ckpt_28m=args.ckpt_28m,
            exp14_json=args.exp14_json,
            out_json=args.out_json,
            device=args.device,
            seed=args.seed,
        )
    elif args.cmd == "eval_grpo_28m":
        run_eval_grpo_28m(
            ckpt_grpo_28m=args.checkpoint,
            exp14_json=args.exp14_json,
            exp14b_json=args.exp14b_json,
            out_json=args.out_json,
            device=args.device,
            seed=args.seed,
        )
    elif args.cmd == "eval_search_28m":
        run_eval_search_28m(
            checkpoint=args.checkpoint,
            exp14b_json=args.exp14b_json,
            out_json=args.out_json,
            device=args.device,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
