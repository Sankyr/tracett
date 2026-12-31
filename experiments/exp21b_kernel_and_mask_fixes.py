"""Experiment 21b: Before/After Evaluation of Lean Elaborator Type-Checking & mask.rs Hardening.

Evaluates our sole 10.87M flagship (`checkpoints/grpo_joint_ab_v3_self_looped_10m.pt`,
`wit_policy="latest_1"`, `kv_cache_mode="per_loop"` matching `exp20`, `R=4` greedy `k=1`, zero retraining)
against the cached pre-fix baseline in `checkpoints/exp20_v3_flywheel_and_lemmas.json` across:
  - Spec 9 (`spec_ta_4` + `spec_tb_5`)
  - Track-B Frozen ID `500` (with explicit `prop_logic` `n=125` breakdown)
  - Lean Extended `105` (strict `0` tracked external axioms across all solved theorems)
  - Track-A Frozen OOD `180`
  - Souper `52`

Saves paired Wilson CIs, exact McNemar's tests (`+b/-c, p`), `dup_ban`, and `E_TERM` deltas to
`checkpoints/exp21b_kernel_and_mask_fixes.json` (never modifying `exp20`).
"""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import time
from typing import Any

import torch

from tracett_lm.eval.benchmarks.lean_transfer import (
    LEAN_EXTENDED_TRANSFER_BENCHMARK,
    PURE_LEAN_TRANSFER_FAMILIES,
)
from tracett_lm.eval.benchmarks.souper import SOUPER_TRANSFER_BENCHMARK
from tracett_lm.eval.benchmarks.spec import get_spec_problems
from tracett_lm.eval.metrics import mcnemar_exact, wilson_ci
from tracett_lm.eval.runner import evaluate_policy_batched, load_eval_problems
from tracett_lm.model.checkpoint import load_checkpoint

EVAL_SEED = 202707
CKPT_PATH = Path("checkpoints/grpo_joint_ab_v3_self_looped_10m.pt")
EXP20_PATH = Path("checkpoints/exp20_v3_flywheel_and_lemmas.json")
OUT_JSON = Path("checkpoints/exp21b_kernel_and_mask_fixes.json")


def _load_stratified(path: str, per_family: int) -> list[dict[str, Any]]:
    rows = load_eval_problems(path)
    by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_fam[r["family"]].append(r)
    out: list[dict[str, Any]] = []
    for fam in sorted(by_fam.keys()):
        out.extend(by_fam[fam][:per_family])
    return out


def _eval_greedy(
    model: Any,
    problems: list[dict[str, Any]],
    *,
    backend: str,
    max_turns: int,
    device: str = "cuda",
) -> dict[str, Any]:
    raw = getattr(model, "_orig_mod", model)
    orig_loops = getattr(raw.config, "num_loops", 1)
    orig_kv = getattr(raw.config, "kv_cache_mode", "per_loop")
    raw.config.num_loops = 4
    # Match the checkpoint's native & exp20 greedy KV-cache mode (`per_loop`).
    raw.config.kv_cache_mode = "per_loop"

    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    try:
        res = evaluate_policy_batched(
            model,
            problems,
            k=1,
            temperature=0.0,
            device=device,
            max_turns=max_turns,
            max_cmd_tokens=140,
            batch_problems=25 if backend == "track_a" else 16,
            return_outcomes=True,
            backend=backend,
            wit_policy="latest_1",
            seed=EVAL_SEED,
        )
    finally:
        raw.config.num_loops = orig_loops
        raw.config.kv_cache_mode = orig_kv

    elapsed_s = round(time.time() - t0, 2)
    peak_vram = (
        round(torch.cuda.max_memory_allocated() / 1e9, 3)
        if torch.cuda.is_available() and str(device).startswith("cuda")
        else 0.0
    )
    outcomes = res.get("problem_outcomes") or []
    pure_total = 0
    pure_solved = 0
    pure_axioms = 0
    total_tracked_axioms = 0
    for o in outcomes:
        ax = int(o.get("tracked_axiom_count", 0))
        if o["passed"]:
            total_tracked_axioms += ax
        if backend == "lean" and o["family"] in PURE_LEAN_TRANSFER_FAMILIES:
            pure_total += 1
            if o["passed"] and ax > 0:
                o["passed"] = False
                pure_axioms += ax
            if o["passed"]:
                pure_solved += 1

    solved = sum(1 for o in outcomes if o["passed"])
    n = len(outcomes)
    lo, hi = wilson_ci(solved, n)
    res["solved"] = solved
    res["total"] = n
    res["pass_at_1"] = round(solved / float(max(1, n)), 4)
    res["wilson_95"] = [round(lo, 4), round(hi, 4)]
    res["pure_total"] = pure_total
    res["pure_solved"] = pure_solved
    res["pure_axioms"] = pure_axioms
    res["total_tracked_axioms_all_solved"] = total_tracked_axioms
    res["elapsed_s"] = elapsed_s
    res["peak_vram_gb"] = peak_vram
    return res


def _pair_against_exp20(
    after_res: dict[str, Any],
    before_res: dict[str, Any],
    *,
    family_filter: str | None = None,
) -> dict[str, Any]:
    b_map = {o["id"]: bool(o["passed"]) for o in before_res["problem_outcomes"] if family_filter is None or o["family"] == family_filter}
    a_map = {o["id"]: bool(o["passed"]) for o in after_res["problem_outcomes"] if family_filter is None or o["family"] == family_filter}
    ids = [o["id"] for o in after_res["problem_outcomes"] if family_filter is None or o["family"] == family_filter]
    a_flags = [a_map[i] for i in ids]
    b_flags = [b_map[i] for i in ids]
    mc = mcnemar_exact(a_flags, b_flags)

    def _dup_and_eterm(res_obj: dict[str, Any]) -> tuple[int, float]:
        if family_filter is not None and family_filter in (res_obj.get("per_family") or {}):
            pf = res_obj["per_family"][family_filter]
            return int(pf.get("dup_ban_count", 0)), float(pf.get("e_term_rate", 0.0))
        return int(res_obj.get("dup_ban_count", 0)), float(res_obj.get("e_term_rate", 0.0))

    b_dup, b_et = _dup_and_eterm(before_res)
    a_dup, a_et = _dup_and_eterm(after_res)
    n = len(ids)
    a_k = sum(a_flags)
    b_k = sum(b_flags)
    return {
        "n": n,
        "before_solved": b_k,
        "before_rate": round(b_k / n, 4) if n else 0.0,
        "before_wilson_95": [round(x, 4) for x in wilson_ci(b_k, n)],
        "after_solved": a_k,
        "after_rate": round(a_k / n, 4) if n else 0.0,
        "after_wilson_95": [round(x, 4) for x in wilson_ci(a_k, n)],
        "delta_pp": round((a_k - b_k) / n * 100.0, 2) if n else 0.0,
        "mcnemar_b_gained": mc["b"],
        "mcnemar_c_lost": mc["c"],
        "mcnemar_p": mc["p_value"],
        "before_dup_ban_count": b_dup,
        "after_dup_ban_count": a_dup,
        "before_dup_ban_per_ep": round(b_dup / n, 4) if n else 0.0,
        "after_dup_ban_per_ep": round(a_dup / n, 4) if n else 0.0,
        "before_e_term_rate": round(b_et, 5),
        "after_e_term_rate": round(a_et, 5),
    }


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Exp 21b] Loading {CKPT_PATH} on {device}...", flush=True)
    model, _ = load_checkpoint(CKPT_PATH, device=device)
    model.eval()

    exp20 = json.loads(EXP20_PATH.read_text(encoding="utf-8"))
    b_greedy = exp20["evals"]["grpo_v3_self_looped_10m"]["greedy"]

    jobs = [
        ("spec_ta_4", get_spec_problems(backend="track_a"), "track_a", 16),
        ("spec_tb_5", get_spec_problems(backend="lean"), "lean", 24),
        ("tb_id_500", _load_stratified("data/track_b_v1/eval_problems.jsonl", 125), "lean", 24),
        ("lean_105", list(LEAN_EXTENDED_TRANSFER_BENCHMARK), "lean", 24),
        ("ta_ood_180", load_eval_problems("data/sft_v2/ood_eval_problems.jsonl"), "track_a", 14),
        ("souper_52", list(SOUPER_TRANSFER_BENCHMARK), "track_a", 14),
    ]

    after_greedy: dict[str, Any] = {}
    paired: dict[str, Any] = {}
    for key, probs, back, mt in jobs:
        r = _eval_greedy(model, probs, backend=back, max_turns=mt, device=device)
        after_greedy[key] = r
        p = _pair_against_exp20(r, b_greedy[key])
        paired[key] = p
        print(
            f"  [{key:10s}] {p['before_solved']:3d} -> {p['after_solved']:3d}/{p['n']:3d} "
            f"({p['before_rate']*100:5.1f}% -> {p['after_rate']*100:5.1f}%, Δ={p['delta_pp']:+5.2f}pp, "
            f"+{p['mcnemar_b_gained']}/-{p['mcnemar_c_lost']}, p={p['mcnemar_p']:.4g}) "
            f"| dup_ban: {p['before_dup_ban_count']}->{p['after_dup_ban_count']} "
            f"| E_TERM: {p['before_e_term_rate']*100:.2f}%->{p['after_e_term_rate']*100:.2f}% "
            f"| ax={r['total_tracked_axioms_all_solved']} | {r['elapsed_s']}s | {r['peak_vram_gb']}GB",
            flush=True,
        )

    # Explicit `prop_logic` slice inside `tb_id_500` + combined `spec_9`
    paired["tb_id_500__prop_logic"] = _pair_against_exp20(
        after_greedy["tb_id_500"], b_greedy["tb_id_500"], family_filter="prop_logic"
    )
    pl = paired["tb_id_500__prop_logic"]
    print(
        f"  [prop_logic] {pl['before_solved']:3d} -> {pl['after_solved']:3d}/{pl['n']:3d} "
        f"({pl['before_rate']*100:5.1f}% -> {pl['after_rate']*100:5.1f}%, Δ={pl['delta_pp']:+5.2f}pp, "
        f"+{pl['mcnemar_b_gained']}/-{pl['mcnemar_c_lost']}, p={pl['mcnemar_p']:.4g}) "
        f"| dup_ban: {pl['before_dup_ban_count']}->{pl['after_dup_ban_count']}",
        flush=True,
    )

    spec_before = [bool(o["passed"]) for o in b_greedy["spec_ta_4"]["problem_outcomes"]] + [
        bool(o["passed"]) for o in b_greedy["spec_tb_5"]["problem_outcomes"]
    ]
    spec_after = [bool(o["passed"]) for o in after_greedy["spec_ta_4"]["problem_outcomes"]] + [
        bool(o["passed"]) for o in after_greedy["spec_tb_5"]["problem_outcomes"]
    ]
    mc_s9 = mcnemar_exact(spec_after, spec_before)
    paired["spec_9"] = {
        "n": 9,
        "before_solved": sum(spec_before),
        "after_solved": sum(spec_after),
        "mcnemar_b_gained": mc_s9["b"],
        "mcnemar_c_lost": mc_s9["c"],
        "mcnemar_p": mc_s9["p_value"],
    }

    payload = {
        "experiment": "exp21b_kernel_and_mask_fixes",
        "checkpoint": str(CKPT_PATH),
        "baseline_json": str(EXP20_PATH),
        "fixes": [
            "lean/TraceTT/Elaborate.lean: strict verifyExprType on inl/inr/pair/cons/absurd/dne/ipos/ineg/succ/Eq/subst/elim + try/catch on sym/trans/cong",
            "lean/TraceTT/Tactics.lean: Lean.Meta.check on TRY and LEARN before assignment",
            "crates/tracett-core/src/syntax/mask.rs: gate Token::Eval off on BackendKind::Lean + gate pos-0 dead-end opcodes (FOCUS/IND/UNFOLD)",
            "crates/tracett-core/src/syntax/mask.rs: exact-BAN prefix-trie duplicate blocking (BACKLOG §11.4)",
        ],
        "paired_summary": paired,
        "after_greedy": after_greedy,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[Exp 21b] Saved results to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
