"""Experiment 19: Process Value Head `V(snapshot)`, Action-Conditioned Transition-JEPA
2-Arm Paired Ablation, & Stationary Multi-Restart `BAN`-PUCT (`Arm D`).

Protocol (sequential on RTX 2070 SUPER, incremental JSON checkpointing):
  1. Harvest balanced verifier-labeled transitions (`(s_t, a_t, s_{t+1}, QED)`) strictly
     from disjoint curriculum generators (excluding ALL frozen ID/OOD/Lean/Souper evals
     via `tracett_lm.eval.benchmarks.firewall`).
  2. Harvest unseen OOD calibration probe trajectories on `Lean Extended 105` &
     `Track-A Frozen OOD 180` (ground-truth rollout outcomes) for OOD AUROC / ECE testing.
  3. Train Arm 1 (`ValueHead` BCE-only) and Arm 2 (`ValueHead` + Transition-JEPA + VICReg)
     from identical initial weights, identical features, and identical batch schedule,
     saving `checkpoints/value_head_bce_only.pt` and `checkpoints/value_head_jepa.pt`.
  4. Compare OOD AUROC / Brier / ECE (Arm 1 vs Arm 2) on unseen `Lean 105` & `Track-A OOD 180`.
  5. Benchmark `Arm D` (`BCE-only`), `Arm D` (`BCE + JEPA`), and `Arm D` (`BCE + JEPA` +
     zero-kernel-call latent pre-ranking) head-to-head against cached hardened `Arm A`,
     `Arm B`, and `Arm C` at `B in {16, 64, 256}` on:
       - `Lean Extended 105` (strict `0` pure axioms, `wit_policy="latest_1"`),
       - `Track-A Frozen OOD 180`,
       - `Souper 52`.
     Reports 95% Wilson CIs, exact paired McNemar's tests, `avg_steps_solved`, wall-clock,
     peak VRAM, and verifies `total_stale_cache_reads == 0` everywhere.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
import time
from typing import Any

import torch

from tracett_lm.eval.benchmarks.lean_transfer import LEAN_EXTENDED_TRANSFER_BENCHMARK
from tracett_lm.eval.benchmarks.souper import SOUPER_TRANSFER_BENCHMARK
from tracett_lm.eval.metrics import (
    compare_outcomes_paired,
    load_json,
    outcomes_at_budget,
    save_json,
)
from tracett_lm.eval.runner import load_eval_problems
from tracett_lm.model import (
    ActionConditionedJEPA,
    JEPAConfig,
    load_checkpoint,
    load_value_head,
    save_value_head,
)
from tracett_lm.search import DEFAULT_BUDGETS, run_arm_d_ban_mcts
from tracett_lm.train.value_trainer import (
    compute_calibration_metrics,
    harvest_disjoint_curriculum_transitions,
    harvest_transitions_from_problems,
    precompute_transition_features,
    train_value_head_paired_arms,
)

OUT_JSON = Path("checkpoints/exp19_value_ban_mcts.json")
VH_BCE_PATH = Path("checkpoints/value_head_bce_only.pt")
VH_JEPA_PATH = Path("checkpoints/value_head_jepa.pt")


def _stratified(probs: list[dict[str, Any]], per_fam: int) -> list[dict[str, Any]]:
    by_f: dict[str, list[dict[str, Any]]] = {}
    for p in probs:
        by_f.setdefault(p["family"], []).append(p)
    out: list[dict[str, Any]] = []
    for f in sorted(by_f):
        out.extend(by_f[f][:per_fam])
    return out


def _eval_ood_auroc(
    vh: Any,
    feats: dict[str, torch.Tensor],
    *,
    device: torch.device,
) -> dict[str, float]:
    vh.eval()
    with torch.inference_mode():
        logits, _, _ = vh(feats["h_t"].to(device))
        probs = torch.sigmoid(logits).cpu().tolist()
    labels = feats["y_qed"].cpu().tolist()
    return compute_calibration_metrics(probs, labels)


def run_train_and_ood_auroc(
    results: dict[str, Any],
    *,
    backbone_ckpt: str,
    device_str: str = "cuda",
    seed: int = 42,
) -> None:
    dev = torch.device(device_str)
    model, _ = load_checkpoint(backbone_ckpt, device=dev)
    model.eval()
    d_model = int(model.d_model)
    print(f"\n[Exp 19 Stage 1] Loaded frozen backbone {backbone_ckpt} (d_model={d_model}, {model.count_parameters():,} params)", flush=True)

    # 1. Harvest strictly disjoint curriculum transitions (Track A + Lean 4, mixed temps + forced multi-BAN)
    t0 = time.perf_counter()
    recs = harvest_disjoint_curriculum_transitions(
        model,
        num_track_a_problems=75,
        num_lean_problems=75,
        rollouts_per_problem=4,
        forced_fail_prob=0.25,
        max_forced_bans=4,
        wit_policy="latest_1",
        max_turns=14,
        batch_episodes=24,
        device=dev,
        seed=19072,
    )
    t_harv = time.perf_counter() - t0
    n_pos = sum(1 for r in recs if r.outcome_qed >= 0.5)
    print(
        f"  Harvested {len(recs)} disjoint transitions ({n_pos} pos / {len(recs)-n_pos} neg, "
        f"pos_rate={100*n_pos/max(1,len(recs)):.1f}%) in {t_harv:.1f}s",
        flush=True,
    )

    # Split by episode_id (85% train / 15% ID-val) so no episode leaks across splits
    ep_ids = sorted({r.episode_id for r in recs})
    val_eps = set(ep_ids[::7])
    tr_recs = [r for r in recs if r.episode_id not in val_eps]
    va_recs = [r for r in recs if r.episode_id in val_eps]

    tr_feats = precompute_transition_features(model, tr_recs, device=dev, batch_size=32)
    va_feats = precompute_transition_features(model, va_recs, device=dev, batch_size=32)

    # 2. Train paired Arm 1 (BCE-only) vs Arm 2 (BCE + Transition-JEPA + VICReg)
    print("\n[Exp 19 Stage 2] Training paired arms: BCE-only vs. BCE + Transition-JEPA ...", flush=True)
    t1 = time.perf_counter()
    trained = train_value_head_paired_arms(
        tr_feats,
        va_feats,
        d_model=d_model,
        adapter_hidden=max(128, d_model // 2),
        epochs=30,
        batch_size=128,
        lr=1e-3,
        weight_decay=1e-2,
        steps_loss_weight=0.10,
        jepa_loss_weight=0.50,
        vicreg_loss_weight=0.05,
        ema_tau=0.985,
        device=dev,
        seed=seed,
    )
    t_train = time.perf_counter() - t1
    vh_bce = trained["vh_bce"]
    vh_jepa = trained["vh_jepa"]
    jepa_mod = trained["jepa"]

    save_value_head(
        VH_BCE_PATH,
        vh_bce,
        extra={"backbone_checkpoint": backbone_ckpt, "arm": "bce_only", "stats": trained["stats_bce"]},
    )
    save_value_head(
        VH_JEPA_PATH,
        vh_jepa,
        jepa_state_dict=jepa_mod.state_dict(),
        jepa_config=dataclasses.asdict(jepa_mod.config),
        extra={"backbone_checkpoint": backbone_ckpt, "arm": "bce_plus_jepa", "stats": trained["stats_jepa"]},
    )
    print(
        f"  Trained both arms in {t_train:.1f}s | ID-Val AUROC: "
        f"BCE-only={trained['stats_bce']['best_val_auroc']:.4f} vs "
        f"BCE+JEPA={trained['stats_jepa']['best_val_auroc']:.4f}",
        flush=True,
    )

    # 3. Unseen OOD Calibration Benchmark: Lean Extended 105 + Track-A OOD 60 (stratified)
    print("\n[Exp 19 Stage 3] Evaluating unseen OOD AUROC on Lean 105 & Track-A OOD ...", flush=True)
    lean_105 = list(LEAN_EXTENDED_TRANSFER_BENCHMARK)
    ta_ood_60 = _stratified(load_eval_problems("data/sft_v2/ood_eval_problems.jsonl"), per_fam=10)

    ood_lean_recs = harvest_transitions_from_problems(
        model, lean_105, backend="lean", rollouts_per_problem=2, temps=(0.0, 0.9),
        max_turns=16, batch_episodes=24, device=dev, seed=seed + 501,
    )
    ood_ta_recs = harvest_transitions_from_problems(
        model, ta_ood_60, backend="track_a", rollouts_per_problem=2, temps=(0.0, 0.9),
        max_turns=16, batch_episodes=24, device=dev, seed=seed + 502,
    )
    ood_lean_feats = precompute_transition_features(model, ood_lean_recs, device=dev, batch_size=32)
    ood_ta_feats = precompute_transition_features(model, ood_ta_recs, device=dev, batch_size=32)

    cal_lean_bce = _eval_ood_auroc(vh_bce, ood_lean_feats, device=dev)
    cal_lean_jepa = _eval_ood_auroc(vh_jepa, ood_lean_feats, device=dev)
    cal_ta_bce = _eval_ood_auroc(vh_bce, ood_ta_feats, device=dev)
    cal_ta_jepa = _eval_ood_auroc(vh_jepa, ood_ta_feats, device=dev)

    print(
        f"  OOD Lean 105 AUROC:   BCE={cal_lean_bce['auroc']:.4f} (ECE={cal_lean_bce['ece']:.4f}) vs "
        f"JEPA={cal_lean_jepa['auroc']:.4f} (ECE={cal_lean_jepa['ece']:.4f}) [n={cal_lean_bce['n']}]",
        flush=True,
    )
    print(
        f"  OOD Track-A AUROC:    BCE={cal_ta_bce['auroc']:.4f} (ECE={cal_ta_bce['ece']:.4f}) vs "
        f"JEPA={cal_ta_jepa['auroc']:.4f} (ECE={cal_ta_jepa['ece']:.4f}) [n={cal_ta_bce['n']}]",
        flush=True,
    )

    results["meta"] = {
        "backbone_checkpoint": backbone_ckpt,
        "d_model": d_model,
        "backbone_params": model.count_parameters(),
        "wit_policy": "latest_1",
        "seed": seed,
    }
    results["value_training"] = {
        "harvest_elapsed_s": round(t_harv, 2),
        "train_elapsed_s": round(t_train, 2),
        "total_transitions": len(recs),
        "train_transitions": len(tr_recs),
        "val_transitions": len(va_recs),
        "train_pos_rate": round(n_pos / max(1, len(recs)), 6),
        "bce_only": trained["stats_bce"],
        "bce_plus_jepa": trained["stats_jepa"],
        "ood_calibration": {
            "lean_extended_105": {"bce_only": cal_lean_bce, "bce_plus_jepa": cal_lean_jepa},
            "track_a_ood_60": {"bce_only": cal_ta_bce, "bce_plus_jepa": cal_ta_jepa},
        },
    }
    save_json(OUT_JSON, results)


def run_arm_d_benchmarks(
    results: dict[str, Any],
    *,
    backbone_ckpt: str,
    device_str: str = "cuda",
    seed: int = 42,
) -> None:
    dev = torch.device(device_str)
    model, _ = load_checkpoint(backbone_ckpt, device=dev)
    model.eval()
    vh_bce, _ = load_value_head(VH_BCE_PATH, device=dev)
    vh_jepa, jepa_meta = load_value_head(VH_JEPA_PATH, device=dev)
    jepa_mod = ActionConditionedJEPA(JEPAConfig(**jepa_meta["jepa_config"])).to(dev)
    jepa_mod.load_state_dict(jepa_meta["jepa_state_dict"])
    jepa_mod.eval()

    suites: list[tuple[str, str, list[dict[str, Any]], int]] = [
        ("lean_extended_105", "lean", list(LEAN_EXTENDED_TRANSFER_BENCHMARK), 140),
        ("track_a_ood_180", "track_a", load_eval_problems("data/sft_v2/ood_eval_problems.jsonl"), 120),
        ("souper_52", "track_a", list(SOUPER_TRANSFER_BENCHMARK), 120),
    ]

    arm_d_runs = results.setdefault("arm_d_search", {})
    for sname, backend, probs, max_cmd_tok in suites:
        sdict = arm_d_runs.setdefault(sname, {})
        arm_specs: list[tuple[str, Any, Any, int | None]] = [
            ("arm_d_bce_only", vh_bce, None, None),
            ("arm_d_jepa", vh_jepa, None, None),
            ("arm_d_jepa_prerank", vh_jepa, jepa_mod, 6),
        ]
        for arm_key, vh, jepa_obj, pr_k in arm_specs:
            if arm_key in sdict and sdict[arm_key].get("num_problems") == len(probs):
                r = sdict[arm_key]
                b256 = r["at_budget"]["256"]
                print(f"  [CACHED {sname:18s} | {arm_key:18s}] B=256: {b256['pass_count']}/{len(probs)} ({b256['pass_rate']*100:.1f}%)", flush=True)
                continue
            print(f"\n>>> Running Arm D [{sname}] {arm_key} (n={len(probs)}, pre_rank_k={pr_k}) ...", flush=True)
            rep = run_arm_d_ban_mcts(
                model,
                vh,
                probs,
                backend=backend,
                jepa=jepa_obj,
                wit_policy="latest_1",
                budgets=DEFAULT_BUDGETS,
                branch_factor=4,
                pre_rank_k=pr_k,
                restart_budget=24,
                max_restarts=10,
                max_depth=16,
                max_cmd_tokens=max_cmd_tok,
                batch_problems=16 if backend == "lean" else 24,
                device=dev,
                seed=seed,
            )
            rep["arm_variant"] = arm_key
            sdict[arm_key] = rep
            save_json(OUT_JSON, results)
            b16 = rep["at_budget"]["16"]
            b64 = rep["at_budget"]["64"]
            b256 = rep["at_budget"]["256"]
            print(
                f"  [DONE {sname:18s} | {arm_key:18s}] "
                f"B16={b16['pass_count']} B64={b64['pass_count']} B256={b256['pass_count']}/{len(probs)} "
                f"({b256['pass_rate']*100:.1f}%) | avg_steps_solved={rep['avg_steps_solved']:.1f} | "
                f"stale_reads={rep['total_stale_cache_reads']} restarts={rep['total_restarts']} | "
                f"pure0ax={rep['pure_lean_passed_0ax']}/{rep['pure_lean_total']} viol={rep['pure_tracked_axioms']} | "
                f"vram={rep['peak_vram_gb']:.2f}GB ({rep['elapsed_s']:.1f}s)",
                flush=True,
            )

    # Compute exact paired McNemar's tests across Arms A/B/C/D at B=256
    _compute_exp19_paired_tables(results, backbone_ckpt=backbone_ckpt)


def _compute_exp19_paired_tables(results: dict[str, Any], *, backbone_ckpt: str) -> None:
    e14b = json.loads(Path("checkpoints/exp14b_v2_search_and_k4.json").read_text(encoding="utf-8"))
    e15 = json.loads(Path("checkpoints/exp15_scaling_and_search.json").read_text(encoding="utf-8"))
    e15b = json.loads(Path("checkpoints/exp15b_mask_hardening.json").read_text(encoding="utf-8"))

    is_28m = "16l_384d" in backbone_ckpt
    refs: dict[str, dict[str, list[dict[str, Any]]]] = {
        "lean_extended_105": {
            "arm_b_ban_escalation": outcomes_at_budget(
                e15b["search_lean_105"]["grpo_28m_v2" if is_28m else "grpo_10m_v2"]["arm_b_ban_escalation"]["problem_outcomes"],
                256,
            ),
            "arm_c_bfs_tree": outcomes_at_budget(
                e15b["search_lean_105"]["grpo_28m_v2" if is_28m else "grpo_10m_v2"]["arm_c_bfs_tree"]["problem_outcomes"],
                256,
            ),
        },
        "track_a_ood_180": {
            "arm_a_best_of_n": outcomes_at_budget(
                (e15["search_28m"] if is_28m else e14b["search_benchmarks"])["track_a_ood_180"]["arm_a_best_of_n"]["problem_outcomes"],
                256,
            ),
            "arm_b_ban_escalation": outcomes_at_budget(
                (e15["search_28m"] if is_28m else e14b["search_benchmarks"])["track_a_ood_180"]["arm_b_ban_escalation"]["problem_outcomes"],
                256,
            ),
            "arm_c_bfs_tree": outcomes_at_budget(
                (e15["search_28m"] if is_28m else e14b["search_benchmarks"])["track_a_ood_180"]["arm_c_bfs_tree"]["problem_outcomes"],
                256,
            ),
        },
        "souper_52": {
            "arm_a_best_of_n": outcomes_at_budget(
                (e15["search_28m"] if is_28m else e14b["search_benchmarks"])["souper_52"]["arm_a_best_of_n"]["problem_outcomes"],
                256,
            ),
            "arm_b_ban_escalation": outcomes_at_budget(
                (e15["search_28m"] if is_28m else e14b["search_benchmarks"])["souper_52"]["arm_b_ban_escalation"]["problem_outcomes"],
                256,
            ),
            "arm_c_bfs_tree": outcomes_at_budget(
                (e15["search_28m"] if is_28m else e14b["search_benchmarks"])["souper_52"]["arm_c_bfs_tree"]["problem_outcomes"],
                256,
            ),
        },
    }
    if is_28m:
        refs["lean_extended_105"]["arm_a_best_of_n"] = outcomes_at_budget(
            e15b["search_lean_105"]["grpo_28m_v2"]["arm_a_best_of_n"]["problem_outcomes"], 256
        )

    paired: dict[str, Any] = {}
    arm_d_runs = results.get("arm_d_search", {})
    for sname, sdict in arm_d_runs.items():
        paired[sname] = {}
        # Arm D JEPA vs Arm D BCE-only
        if "arm_d_jepa" in sdict and "arm_d_bce_only" in sdict:
            o_j = outcomes_at_budget(sdict["arm_d_jepa"]["problem_outcomes"], 256)
            o_b = outcomes_at_budget(sdict["arm_d_bce_only"]["problem_outcomes"], 256)
            paired[sname]["arm_d_jepa_vs_bce_only"] = compare_outcomes_paired(
                o_j, o_b, label_a="arm_d_jepa", label_b="arm_d_bce_only"
            )
        if "arm_d_jepa_prerank" in sdict and "arm_d_jepa" in sdict:
            o_p = outcomes_at_budget(sdict["arm_d_jepa_prerank"]["problem_outcomes"], 256)
            o_j = outcomes_at_budget(sdict["arm_d_jepa"]["problem_outcomes"], 256)
            paired[sname]["arm_d_prerank_vs_jepa"] = compare_outcomes_paired(
                o_p, o_j, label_a="arm_d_jepa_prerank", label_b="arm_d_jepa"
            )
        for arm_key, rep in sdict.items():
            o_d = outcomes_at_budget(rep["problem_outcomes"], 256)
            for ref_name, o_ref in refs.get(sname, {}).items():
                paired[sname][f"{arm_key}_vs_{ref_name}"] = compare_outcomes_paired(
                    o_d, o_ref, label_a=arm_key, label_b=ref_name
                )
    results["paired_comparisons"] = paired
    save_json(OUT_JSON, results)


def main() -> None:
    p = argparse.ArgumentParser(description="Experiment 19: Process Value Head, Transition-JEPA, & Arm D BAN-PUCT")
    p.add_argument(
        "--backbone",
        type=str,
        default="checkpoints/grpo_joint_ab_v2_plain_12l_256d.pt",
        help="Frozen TraceTTLM policy checkpoint",
    )
    p.add_argument("--train-only", action="store_true")
    p.add_argument("--search-only", action="store_true")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    results = load_json(OUT_JSON)
    if not args.search_only:
        run_train_and_ood_auroc(results, backbone_ckpt=args.backbone, device_str=args.device, seed=args.seed)
    if not args.train_only:
        run_arm_d_benchmarks(results, backbone_ckpt=args.backbone, device_str=args.device, seed=args.seed)
    print(f"\n[Exp 19] Complete! Saved all results to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
