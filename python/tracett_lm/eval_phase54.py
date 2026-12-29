"""Experiment 10: Milestone 5 Phase 5.4 Head-to-Head Evaluation & Real Lean 4 Transfer.

Compares `checkpoints/sft_track_b_plain_12l_256d.pt` (Stage-1 SFT) vs.
`checkpoints/grpo_track_b_plain_12l_256d.pt` (Stage-2 Sign-Aware GRPO, `wit_policy="latest_1"`)
with 95% Wilson CIs and exact two-sided paired McNemar's tests across:
1. All 5 Track-B Spec Worked Examples (`6.2`, `6.3`, `6.6`, `6.7`, `6.9`, greedy `k=1`).
2. Full Frozen Track-B ID (`n = 500`, `125`/family, greedy `k=1`).
3. Full Frozen Track-B OOD (`n = 180`, `30` x `6` templates, greedy `k=1`).
4. Disjoint Track-B Rung-1 + Rung-2 Generalization Benchmark (`n = 130`, `10` x `13` templates,
   strictly disjoint from all frozen eval/OOD/Spec/Lean-Init sets, greedy `k=1`).
5. Curated 30-Theorem Real Lean 4 `Init.Core` / `Init.Data.Nat` / `Init.Data.List` &
   `StateSpace.Inv` Transfer Benchmark (`greedy k=1` and `k=4, T=0.6`), verifying
   0 tracked axioms on pure kernel proofs.
6. Deep `reach_invariants` `k_fail = 4` (`n = 100`, `wit_policy="latest_1"`).

CLI entrypoint:
  python -m tracett_lm.eval_phase54 \
    --sft-checkpoint checkpoints/sft_track_b_plain_12l_256d.pt \
    --grpo-checkpoint checkpoints/grpo_track_b_plain_12l_256d.pt \
    --out-json checkpoints/exp10_track_b_grpo.json \
    --device cuda
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import time
from typing import Any

import torch

from tracett_lm.ablations import (
    evaluate_forced_recovery_condition,
    evaluate_policy_batched,
    load_eval_problems,
)
from tracett_lm.data.track_b import build_track_b_forced_recovery_problems
from tracett_lm.eval_track_b import get_track_b_spec_problems
from tracett_lm.fullset_eval import attach_wilson_cis, compare_outcomes_paired
from tracett_lm.train.curricula import (
    TB_RUNG1_TEMPLATES,
    TB_RUNG2_TEMPLATES,
    sample_tb_rung1_problem,
    sample_tb_rung2_problem,
)
from tracett_lm.eval.benchmarks.lean_transfer import LEAN_INIT_TRANSFER_BENCHMARK
from tracett_lm.model.checkpoint import load_checkpoint


def _save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def build_disjoint_tb_r12_eval(
    *,
    per_template: int = 10,
    exclude_keys: set[str] | None = None,
    seed: int = 202754,
) -> list[dict[str, Any]]:
    """Generate `per_template * 13` disjoint Track-B Rung-1 & Rung-2 generalization problems."""
    seen = set(exclude_keys or ())
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    idx = 0
    for fn, tpls in (
        (sample_tb_rung1_problem, TB_RUNG1_TEMPLATES),
        (sample_tb_rung2_problem, TB_RUNG2_TEMPLATES),
    ):
        for tpl in tpls:
            got = 0
            attempts = 0
            while got < per_template and attempts < 2000:
                attempts += 1
                idx += 1
                p = fn(rng, idx, tpl)
                key = "\n".join(p["setup_cmds"])
                if key in seen:
                    continue
                seen.add(key)
                out.append(p)
                got += 1
    return out


def run_exp10_phase54_eval(
    *,
    sft_checkpoint: str | Path = "checkpoints/sft_track_b_plain_12l_256d.pt",
    grpo_checkpoint: str | Path = "checkpoints/grpo_track_b_plain_12l_256d.pt",
    exp09_cache_json: str | Path | None = "checkpoints/exp09_track_b_sft.json",
    data_dir: str | Path = "data/track_b_v1",
    out_json: str | Path = "checkpoints/exp10_track_b_grpo.json",
    batch_problems: int = 25,
    max_turns: int = 18,
    max_cmd_tokens: int = 96,
    device: str = "cuda",
    seed: int = 42,
) -> dict[str, Any]:
    t_all = time.time()
    out_path = Path(out_json)
    data_path = Path(data_dir)

    id_probs = load_eval_problems(data_path / "eval_problems.jsonl")
    ood_probs = load_eval_problems(data_path / "ood_eval_problems.jsonl")
    spec_probs = get_track_b_spec_problems()
    transfer_probs = list(LEAN_INIT_TRANSFER_BENCHMARK)

    exclude_keys: set[str] = set()
    for rows in (id_probs, ood_probs, spec_probs, transfer_probs):
        for r in rows:
            exclude_keys.add("\n".join(r["setup_cmds"]))
    r12_probs = build_disjoint_tb_r12_eval(per_template=10, exclude_keys=exclude_keys, seed=202754)

    exp09_cache: dict[str, Any] = {}
    if exp09_cache_json is not None and Path(exp09_cache_json).exists():
        exp09_cache = json.loads(Path(exp09_cache_json).read_text(encoding="utf-8"))

    results: dict[str, Any] = {
        "meta": {
            "sft_checkpoint": str(sft_checkpoint),
            "grpo_checkpoint": str(grpo_checkpoint),
            "backend": "lean",
            "wit_policy": "latest_1",
            "n_spec": len(spec_probs),
            "n_id": len(id_probs),
            "n_ood": len(ood_probs),
            "n_r12": len(r12_probs),
            "n_lean_transfer": len(transfer_probs),
            "seed": seed,
        },
        "spec_5": {},
        "id_500": {},
        "ood_180": {},
        "r12_disjoint": {},
        "lean_init_transfer_30": {},
        "reach_k4_100": {},
        "paired_tests": {},
    }
    _save_json(out_path, results)

    # Load SFT cached results for Spec 5, ID 500, OOD 180, reach k4 if available
    if exp09_cache.get("meta", {}).get("strict_app_typecheck_refreshed"):
        results["spec_5"]["sft_track_b"] = exp09_cache["spec_examples"]["greedy_k1"]
        results["id_500"]["sft_track_b"] = exp09_cache["id_500"]
        results["ood_180"]["sft_track_b"] = exp09_cache["ood_180"]["greedy_k1"]
        if "k4" in exp09_cache.get("reach_wit_depth", {}):
            results["reach_k4_100"]["sft_track_b"] = exp09_cache["reach_wit_depth"]["k4"]["latest_1"]
        print("Reusing refreshed Experiment 09 SFT baselines for Spec 5, ID 500, OOD 180, reach k4.", flush=True)

    device_obj = torch.device(device)
    reach_eval = [p for p in id_probs if p["family"] == "reach_invariants"][:100]
    reach_k4_items = build_track_b_forced_recovery_problems(reach_eval, n_failures=4, max_per_family=100)

    for label, ckpt_path in (("sft_track_b", Path(sft_checkpoint)), ("grpo_track_b", Path(grpo_checkpoint))):
        print(f"\n================ {label} ({ckpt_path.name}) ================", flush=True)
        model, _ = load_checkpoint(ckpt_path, device=device)

        # 1. Spec 5
        if label not in results["spec_5"]:
            rep = evaluate_policy_batched(
                model, spec_probs, k=1, temperature=0.0, max_turns=max_turns,
                max_cmd_tokens=max_cmd_tokens, batch_problems=5, device=device,
                seed=seed, return_outcomes=True, backend="lean", wit_policy="latest_1",
            )
            attach_wilson_cis(rep)
            results["spec_5"][label] = rep
            _save_json(out_path, results)
        r = results["spec_5"][label]
        print(f"  [Spec 5 greedy] {r['pass_count']}/5 E_TERM={r['e_term_rate']*100:.2f}%", flush=True)

        # 2. ID 500
        if label not in results["id_500"]:
            if device_obj.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device_obj)
            t0 = time.time()
            rep = evaluate_policy_batched(
                model, id_probs, k=1, temperature=0.0, max_turns=max_turns,
                max_cmd_tokens=max_cmd_tokens, batch_problems=batch_problems, device=device,
                seed=seed, return_outcomes=True, backend="lean", wit_policy="latest_1",
            )
            el = time.time() - t0
            rep["elapsed_s"] = round(el, 2)
            rep["episodes_per_sec"] = round(len(id_probs) / max(1e-6, el), 2)
            rep["peak_vram_gb"] = round(torch.cuda.max_memory_allocated(device_obj) / 1e9, 3) if device_obj.type == "cuda" else 0.0
            attach_wilson_cis(rep)
            results["id_500"][label] = rep
            _save_json(out_path, results)
        r = results["id_500"][label]
        print(
            f"  [ID 500 greedy] {r['pass_count']}/500 ({r['pass@1']*100:.1f}%, CI "
            f"[{r['wilson_95'][0]*100:.1f}%, {r['wilson_95'][1]*100:.1f}%]) "
            f"E_TERM={r['e_term_rate']*100:.2f}% back_eps={r['episodes_with_back']} "
            f"back_rec={r['back_recovery_rate']*100:.1f}%",
            flush=True,
        )
        for fam, fv in sorted(r["per_family"].items()):
            print(f"    - {fam:18s}: {fv['pass_count']}/{fv['num_problems']} ({fv['pass@1']*100:.1f}%)", flush=True)

        # 3. OOD 180
        if label not in results["ood_180"]:
            t0 = time.time()
            rep = evaluate_policy_batched(
                model, ood_probs, k=1, temperature=0.0, max_turns=max_turns,
                max_cmd_tokens=max_cmd_tokens, batch_problems=batch_problems, device=device,
                seed=seed, return_outcomes=True, backend="lean", wit_policy="latest_1",
            )
            rep["elapsed_s"] = round(time.time() - t0, 2)
            attach_wilson_cis(rep)
            results["ood_180"][label] = rep
            _save_json(out_path, results)
        r = results["ood_180"][label]
        print(
            f"  [OOD 180 greedy] {r['pass_count']}/180 ({r['pass@1']*100:.1f}%, CI "
            f"[{r['wilson_95'][0]*100:.1f}%, {r['wilson_95'][1]*100:.1f}%]) E_TERM={r['e_term_rate']*100:.2f}%",
            flush=True,
        )

        # 4. Disjoint Rung-1 + Rung-2 Generalization Benchmark
        t0 = time.time()
        rep = evaluate_policy_batched(
            model, r12_probs, k=1, temperature=0.0, max_turns=max_turns,
            max_cmd_tokens=max_cmd_tokens, batch_problems=batch_problems, device=device,
            seed=seed, return_outcomes=True, backend="lean", wit_policy="latest_1",
        )
        rep["elapsed_s"] = round(time.time() - t0, 2)
        attach_wilson_cis(rep)
        results["r12_disjoint"][label] = rep
        _save_json(out_path, results)
        print(
            f"  [R1+R2 Disjoint {len(r12_probs)}] {rep['pass_count']}/{len(r12_probs)} "
            f"({rep['pass@1']*100:.1f}%, CI [{rep['wilson_95'][0]*100:.1f}%, {rep['wilson_95'][1]*100:.1f}%]) "
            f"E_TERM={rep['e_term_rate']*100:.2f}% back_eps={rep['episodes_with_back']} "
            f"back_rec={rep['back_recovery_rate']*100:.1f}% ({rep['elapsed_s']}s)",
            flush=True,
        )
        for fam, fv in sorted(rep["per_family"].items()):
            print(f"    - {fam:32s}: {fv['pass_count']}/{fv['num_problems']} ({fv['pass@1']*100:.1f}%)", flush=True)

        # 5. Real Lean 4 Init.Core / Init.Data Transfer Benchmark (30 theorems, greedy k=1 & k=4)
        results["lean_init_transfer_30"][label] = {}
        for tag, k, temp, bp in (("greedy_k1", 1, 0.0, 15), ("sample_k4_t06", 4, 0.6, 8)):
            t0 = time.time()
            rep = evaluate_policy_batched(
                model, transfer_probs, k=k, temperature=temp, max_turns=max_turns,
                max_cmd_tokens=max_cmd_tokens, batch_problems=bp, device=device,
                seed=seed, return_outcomes=True, backend="lean", wit_policy="latest_1",
            )
            rep["elapsed_s"] = round(time.time() - t0, 2)
            attach_wilson_cis(rep)
            results["lean_init_transfer_30"][label][tag] = rep
            _save_json(out_path, results)
            rate = rep["pass_count"] / max(1, rep["num_problems"])
            print(
                f"  [Lean Init 30 {tag}] {rep['pass_count']}/30 ({rate*100:.1f}%, CI "
                f"[{rep['wilson_95'][0]*100:.1f}%, {rep['wilson_95'][1]*100:.1f}%]) "
                f"E_TERM={rep['e_term_rate']*100:.2f}% ({rep['elapsed_s']}s)",
                flush=True,
            )

        # 6. Deep reach_invariants k_fail = 4 (n = 100, wit_policy="latest_1")
        if label not in results["reach_k4_100"]:
            rep = evaluate_forced_recovery_condition(
                model, reach_k4_items, entry="post_back", condition="three_zone_latest_1",
                k=1, temperature=0.0, max_turns=max_turns, max_cmd_tokens=max_cmd_tokens,
                batch_problems=batch_problems, device=device, seed=seed,
                return_outcomes=True, backend="lean", wit_policy="latest_1",
            )
            attach_wilson_cis(rep)
            results["reach_k4_100"][label] = rep
            _save_json(out_path, results)
        r = results["reach_k4_100"][label]
        print(
            f"  [Reach k_fail=4 latest_1] {r['pass_count']}/100 ({r['pass@1']*100:.1f}%) "
            f"peak_tok={r['avg_peak_prompt_tokens']:.1f}",
            flush=True,
        )

        del model
        if device_obj.type == "cuda":
            torch.cuda.empty_cache()

    # Exact paired McNemar tests (GRPO vs SFT) across every benchmark!
    for bench in ("id_500", "ood_180", "r12_disjoint", "reach_k4_100"):
        results["paired_tests"][bench] = compare_outcomes_paired(
            results[bench]["grpo_track_b"]["problem_outcomes"],
            results[bench]["sft_track_b"]["problem_outcomes"],
            label_a="grpo_track_b",
            label_b="sft_track_b",
        )
    for tag in ("greedy_k1", "sample_k4_t06"):
        results["paired_tests"][f"lean_init_30_{tag}"] = compare_outcomes_paired(
            results["lean_init_transfer_30"]["grpo_track_b"][tag]["problem_outcomes"],
            results["lean_init_transfer_30"]["sft_track_b"][tag]["problem_outcomes"],
            label_a="grpo_track_b",
            label_b="sft_track_b",
        )

    results["meta"]["total_elapsed_s"] = round(time.time() - t_all, 2)
    _save_json(out_path, results)
    print("\n=== PAIRED MCNEMAR SUMMARY (grpo_track_b vs sft_track_b) ===", flush=True)
    for name, res in results["paired_tests"].items():
        ov = res["overall"]
        print(f"  {name:26s}: n={ov['n']:3d} both_p={ov['both_pass']:3d} grpo_only(b)={ov['b']:2d} sft_only(c)={ov['c']:2d} p={ov['p_value']:.4g}", flush=True)
    print(f"Saved Experiment 10 results to {out_path} ({results['meta']['total_elapsed_s']}s)", flush=True)
    return results


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Experiment 10 Phase 5.4 Head-to-Head Evaluation")
    p.add_argument("--sft-checkpoint", type=str, default="checkpoints/sft_track_b_plain_12l_256d.pt")
    p.add_argument("--grpo-checkpoint", type=str, default="checkpoints/grpo_track_b_plain_12l_256d.pt")
    p.add_argument("--exp09-cache", type=str, default="checkpoints/exp09_track_b_sft.json")
    p.add_argument("--data-dir", type=str, default="data/track_b_v1")
    p.add_argument("--out-json", type=str, default="checkpoints/exp10_track_b_grpo.json")
    p.add_argument("--batch-problems", type=int, default=25)
    p.add_argument("--max-turns", type=int, default=18)
    p.add_argument("--max-cmd-tokens", type=int, default=96)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    run_exp10_phase54_eval(
        sft_checkpoint=args.sft_checkpoint,
        grpo_checkpoint=args.grpo_checkpoint,
        exp09_cache_json=args.exp09_cache,
        data_dir=args.data_dir,
        out_json=args.out_json,
        batch_problems=args.batch_problems,
        max_turns=args.max_turns,
        max_cmd_tokens=args.max_cmd_tokens,
        device=args.device,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
