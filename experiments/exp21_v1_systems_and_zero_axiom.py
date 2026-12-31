"""Experiment 21: Real-World LLVM/Souper Bridge, Live Lean 4 Round-Trip, & Zero-Axiom Kernel Audit (Phase 7.4).

Benchmarks our sole neural flagship (`checkpoints/grpo_joint_ab_v3_self_looped_10m.pt`, 10.87M Looped,
`shared_last`, `R=4` greedy / `R=2->6` Arm B, `wit_policy="latest_1"`) sequentially on the RTX 2070 SUPER:
  1. 520 Stratified Real/Mined Souper `.opt` / LLVM IR Peepholes:
     - Pure Classical OE (`T=0.1s` and `T=0.5s`)
     - Pure Neural `v3_self` (`R=4` greedy and `Arm B B=16,64`, `R=2->6`)
     - `<100ms` Classical-First Hybrid Router (`OE 0.1s -> v3_self` greedy and `Arm B B=64`)
     - 100% independent Python Z3 rewrite equivalence check + stratified Lean 4 `bv_decide` LRAT audit
  2. True Zero-Axiom Track-B Certification Audit (`Lean Extended 105` + Spec `6.3`):
     - Re-runs `v3_self` greedy & `Arm B B=64` under upgraded `OracleBridge.lean` (`omega`/`grind`/`bv_decide`),
       verifying `tracked_axiom_count == 0` across ALL solved theorems including `StateSpace.Inv` & `miniF2F.Algebra`.
  3. Live `.lean` File Round-Trip (`lean_io.py`):
     - Clean Zone-1 Stage-1 first -> fallback-gated Stage-2 `VerifiedLemmaBank` (`data/lemma_bank_v3.jsonl`)
       on 16 standalone Mathlib-free `.lean` files, exporting and verifying every solved proof via `lean` CLI.

Incremental JSON checkpointing after every major stage to `checkpoints/exp21_v1_systems_and_zero_axiom.json`.
"""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import time
from typing import Any

import torch
import tracett_core

from tracett_lm.bridges.lean_io import (
    LIVE_LEAN_ROUNDTRIP_SUITE,
    export_and_verify_lean_proof,
    solve_lean_theorems_with_fallback,
)
from tracett_lm.bridges.llvm_souper import (
    build_llvm_souper_520_benchmark,
    certify_lean_bv_certificate,
    extract_winning_code_from_cmds,
    solve_souper_classical_fast,
    validate_solved_souper_target,
)
from tracett_lm.data.lemma_bank import VerifiedLemmaBank
from tracett_lm.eval.benchmarks.lean_transfer import (
    LEAN_EXTENDED_TRANSFER_BENCHMARK,
    PURE_LEAN_TRANSFER_FAMILIES,
)
from tracett_lm.eval.metrics import mcnemar_exact, wilson_ci
from tracett_lm.model.checkpoint import load_checkpoint
from tracett_lm.search.ban_escalation import run_arm_b_ban_escalation
from tracett_lm.session import make_session
from tracett_lm.tokens import NEWLINE_ID
from tracett_lm.train.rollouts import collect_batched_rollouts

CHECKPOINT_PATH = Path("checkpoints/grpo_joint_ab_v3_self_looped_10m.pt")
OUT_JSON = Path("checkpoints/exp21_v1_systems_and_zero_axiom.json")
LEMMA_BANK_PATH = Path("data/lemma_bank_v3.jsonl")


def _save_state(data: dict[str, Any]) -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_JSON.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(OUT_JSON)


def _load_state() -> dict[str, Any]:
    if OUT_JSON.exists():
        return json.loads(OUT_JSON.read_text(encoding="utf-8"))
    return {
        "experiment": "exp21_v1_systems_and_zero_axiom",
        "checkpoint": str(CHECKPOINT_PATH),
    }


def _summarize_tiers(items: list[dict[str, Any]], passed_by_id: dict[str, bool]) -> dict[str, Any]:
    by_tier: dict[str, list[bool]] = defaultdict(list)
    by_cost_bucket: dict[str, list[bool]] = defaultdict(list)
    all_flags: list[bool] = []
    for it in items:
        ok = bool(passed_by_id.get(it["id"], False))
        all_flags.append(ok)
        by_tier[it["tier"]].append(ok)
        c = int(it["gold_cost"])
        bucket = "cost<=1" if c <= 1 else ("cost==2" if c == 2 else "cost>=3")
        by_cost_bucket[bucket].append(ok)

    def _agg(flags: list[bool]) -> dict[str, Any]:
        k = sum(flags)
        n = len(flags)
        lo, hi = wilson_ci(k, n)
        return {
            "pass_count": k,
            "total": n,
            "rate": round(k / n, 4) if n else 0.0,
            "wilson_95": [round(lo, 4), round(hi, 4)],
        }

    return {
        "overall": _agg(all_flags),
        "per_tier": {t: _agg(v) for t, v in sorted(by_tier.items())},
        "per_cost_bucket": {b: _agg(v) for b, v in sorted(by_cost_bucket.items())},
    }


def _detok_cmd(cmd_tokens: list[int]) -> str:
    toks = cmd_tokens[:-1] if (cmd_tokens and cmd_tokens[-1] == NEWLINE_ID) else cmd_tokens
    return tracett_core.py_detokenize(toks)


def _run_neural_greedy_track_a(
    model: Any,
    problems: list[dict[str, Any]],
    *,
    device: str = "cuda",
    batch_size: int = 48,
) -> dict[str, Any]:
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model.config.kv_cache_mode = "shared_last"
    model.config.default_num_loops = 4
    t0 = time.perf_counter()
    outcomes: list[dict[str, Any]] = []
    for start in range(0, len(problems), batch_size):
        chunk = problems[start : start + batch_size]
        groups = collect_batched_rollouts(
            model,
            chunk,
            group_size=1,
            temperature=0.0,
            max_turns=16,
            max_cmd_tokens=140,
            device=device,
            backend="track_a",
            wit_policy="latest_1",
            seed=42 + start,
        )
        for prob, grp in zip(chunk, groups):
            ep = grp[0]
            cmds = [_detok_cmd(t.cmd_tokens) for t in ep.turns]
            code = extract_winning_code_from_cmds(cmds) if ep.succeeded else None
            outcomes.append(
                {
                    "id": prob["id"],
                    "tier": prob.get("tier", prob["family"]),
                    "passed": bool(ep.succeeded),
                    "turns": len(ep.turns),
                    "e_term": int(ep.e_term_count),
                    "winning_cmds": cmds if ep.succeeded else None,
                    "winning_code": code,
                }
            )
    elapsed = time.perf_counter() - t0
    peak_vram = (torch.cuda.max_memory_allocated() / (1024**3)) if device == "cuda" else 0.0
    return {
        "elapsed_s": round(elapsed, 2),
        "peak_vram_gb": round(peak_vram, 3),
        "outcomes": outcomes,
    }


def _run_neural_greedy_lean(
    model: Any,
    problems: list[dict[str, Any]],
    *,
    device: str = "cuda",
    batch_size: int = 24,
) -> dict[str, Any]:
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model.config.kv_cache_mode = "shared_last"
    model.config.default_num_loops = 4
    t0 = time.perf_counter()
    outcomes: list[dict[str, Any]] = []
    for start in range(0, len(problems), batch_size):
        chunk = problems[start : start + batch_size]
        groups = collect_batched_rollouts(
            model,
            chunk,
            group_size=1,
            temperature=0.0,
            max_turns=24,
            max_cmd_tokens=140,
            device=device,
            backend="lean",
            wit_policy="latest_1",
            seed=42 + start,
        )
        for prob, grp in zip(chunk, groups):
            ep = grp[0]
            cmds = [_detok_cmd(t.cmd_tokens) for t in ep.turns]
            outcomes.append(
                {
                    "id": prob["id"],
                    "family": prob["family"],
                    "passed": bool(ep.succeeded),
                    "tracked_axiom_count": int(ep.tracked_axiom_count),
                    "turns": len(ep.turns),
                    "e_term": int(ep.e_term_count),
                    "winning_cmds": cmds if ep.succeeded else None,
                }
            )
    elapsed = time.perf_counter() - t0
    peak_vram = (torch.cuda.max_memory_allocated() / (1024**3)) if device == "cuda" else 0.0
    return {
        "elapsed_s": round(elapsed, 2),
        "peak_vram_gb": round(peak_vram, 3),
        "outcomes": outcomes,
    }


def main() -> None:
    state = _load_state()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Exp 21] Device={device}, loading flagship {CHECKPOINT_PATH}", flush=True)
    model, ckpt_meta = load_checkpoint(CHECKPOINT_PATH, device=device)
    model.eval()
    state["model_meta"] = {
        "arch": getattr(model.config, "arch_name", "looped_1p_4r_1c_384d"),
        "params": int(sum(p.numel() for p in model.parameters())),
        "is_looped": bool(model.is_looped),
        "kv_cache_mode": "shared_last",
        "wit_policy": "latest_1",
    }
    _save_state(state)

    # ========================================================================
    # BENCHMARK 1: 520 Stratified Souper `.opt` / LLVM IR Peepholes
    # ========================================================================
    souper_items = build_llvm_souper_520_benchmark()
    items_by_id = {it["id"]: it for it in souper_items}
    print(f"\n[Exp 21 | B1] Loaded {len(souper_items)} stratified Souper/LLVM IR targets", flush=True)

    # 1A. Classical OE (T=0.1s and T=0.5s)
    if "souper520_classical" not in state:
        print("[B1.1] Running Pure Classical OE (T=0.1s) on 520 targets...", flush=True)
        t0 = time.perf_counter()
        oe100_res: dict[str, dict[str, Any]] = {}
        for i, it in enumerate(souper_items):
            r = solve_souper_classical_fast(it, time_limit_s=0.1, wit_policy="latest_1")
            oe100_res[it["id"]] = r
            if (i + 1) % 130 == 0:
                solved_so_far = sum(1 for x in oe100_res.values() if x["passed"])
                print(f"  OE 0.1s: {i+1}/520, solved={solved_so_far} ({time.perf_counter()-t0:.1f}s)", flush=True)
        oe100_elapsed = time.perf_counter() - t0
        oe100_flags = {k: v["passed"] for k, v in oe100_res.items()}
        oe100_sum = _summarize_tiers(souper_items, oe100_flags)
        print(f"  -> OE 0.1s DONE: {oe100_sum['overall']['pass_count']}/520 ({oe100_sum['overall']['rate']*100:.1f}%) in {oe100_elapsed:.1f}s", flush=True)

        print("[B1.2] Extending Pure Classical OE to T=0.5s on missed targets...", flush=True)
        t1 = time.perf_counter()
        oe500_res: dict[str, dict[str, Any]] = {}
        for it in souper_items:
            r100 = oe100_res[it["id"]]
            if r100["passed"]:
                oe500_res[it["id"]] = r100
            else:
                oe500_res[it["id"]] = solve_souper_classical_fast(it, time_limit_s=0.5, wit_policy="latest_1")
        oe500_elapsed = time.perf_counter() - t1 + sum(v["elapsed_s"] for v in oe100_res.values() if v["passed"])
        oe500_flags = {k: v["passed"] for k, v in oe500_res.items()}
        oe500_sum = _summarize_tiers(souper_items, oe500_flags)
        print(f"  -> OE 0.5s DONE: {oe500_sum['overall']['pass_count']}/520 ({oe500_sum['overall']['rate']*100:.1f}%) in {oe500_elapsed:.1f}s", flush=True)

        state["souper520_classical"] = {
            "oe_0_1s": {
                "elapsed_s": round(oe100_elapsed, 2),
                "summary": oe100_sum,
                "outcomes": {
                    k: {"passed": v["passed"], "elapsed_s": round(v["elapsed_s"], 4), "winning_code": v["winning_code"]}
                    for k, v in oe100_res.items()
                },
            },
            "oe_0_5s": {
                "elapsed_s": round(oe500_elapsed, 2),
                "summary": oe500_sum,
                "outcomes": {
                    k: {"passed": v["passed"], "elapsed_s": round(v["elapsed_s"], 4), "winning_code": v["winning_code"]}
                    for k, v in oe500_res.items()
                },
            },
        }
        _save_state(state)

    # 1B. Pure Neural v3_self Greedy (R=4, shared_last)
    if "souper520_neural_greedy" not in state:
        print("[B1.3] Running Pure Neural v3_self Greedy (R=4, shared_last) on 520 targets...", flush=True)
        ng = _run_neural_greedy_track_a(model, souper_items, device=device, batch_size=52)
        ng_flags = {o["id"]: o["passed"] for o in ng["outcomes"]}
        ng_sum = _summarize_tiers(souper_items, ng_flags)
        print(
            f"  -> Neural Greedy DONE: {ng_sum['overall']['pass_count']}/520 ({ng_sum['overall']['rate']*100:.1f}%) "
            f"in {ng['elapsed_s']}s, VRAM={ng['peak_vram_gb']} GB",
            flush=True,
        )
        state["souper520_neural_greedy"] = {
            "elapsed_s": ng["elapsed_s"],
            "peak_vram_gb": ng["peak_vram_gb"],
            "summary": ng_sum,
            "outcomes": {
                o["id"]: {"passed": o["passed"], "winning_code": o["winning_code"], "turns": o["turns"], "e_term": o["e_term"]}
                for o in ng["outcomes"]
            },
        }
        _save_state(state)

    # 1C. Pure Neural v3_self Arm B (BAN Escalation, B=16,64, R=2->6, shared_last)
    if "souper520_neural_arm_b" not in state:
        print("[B1.4] Running Pure Neural v3_self Arm B (B=16,64, R=2->6, shared_last) on 520 targets...", flush=True)
        t0 = time.perf_counter()
        rep_b = run_arm_b_ban_escalation(
            model,
            souper_items,
            backend="track_a",
            wit_policy="latest_1",
            budgets=(16, 64),
            attempt_turns=12,
            max_bans_per_session=6,
            max_cmd_tokens=140,
            batch_problems=52,
            device=device,
            seed=42,
            num_loops=2,
            num_loops_post_ban=6,
            kv_cache_mode="shared_last",
        )
        elapsed_b = time.perf_counter() - t0
        b16_flags = {o["id"]: (o["passed"] and (o["steps_to_solve"] or 999) <= 16) for o in rep_b["problem_outcomes"]}
        b64_flags = {o["id"]: bool(o["passed"]) for o in rep_b["problem_outcomes"]}
        b16_sum = _summarize_tiers(souper_items, b16_flags)
        b64_sum = _summarize_tiers(souper_items, b64_flags)
        print(
            f"  -> Neural Arm B DONE: B=16 {b16_sum['overall']['pass_count']}/520 ({b16_sum['overall']['rate']*100:.1f}%), "
            f"B=64 {b64_sum['overall']['pass_count']}/520 ({b64_sum['overall']['rate']*100:.1f}%) "
            f"in {elapsed_b:.1f}s, VRAM={rep_b['peak_vram_gb']:.3f} GB",
            flush=True,
        )
        arm_b_outcomes = {}
        for o in rep_b["problem_outcomes"]:
            wcode = extract_winning_code_from_cmds(o.get("winning_cmds")) if o["passed"] else None
            arm_b_outcomes[o["id"]] = {
                "passed": bool(o["passed"]),
                "steps_to_solve": o.get("steps_to_solve"),
                "winning_code": wcode,
                "winning_cmds": o.get("winning_cmds") if o["passed"] else None,
            }
        state["souper520_neural_arm_b"] = {
            "elapsed_s": round(elapsed_b, 2),
            "peak_vram_gb": round(float(rep_b["peak_vram_gb"]), 3),
            "b16_summary": b16_sum,
            "b64_summary": b64_sum,
            "outcomes": arm_b_outcomes,
        }
        _save_state(state)

    # 1D. `<100ms` Classical-First Hybrid Router + Independent Z3 & Lean 4 `bv_decide` Audit
    if "souper520_hybrid_and_audit" not in state:
        print("[B1.5] Computing <100ms Classical-First Hybrid Router + Z3/Lean bv_decide audit...", flush=True)
        oe100_out = state["souper520_classical"]["oe_0_1s"]["outcomes"]
        oe500_out = state["souper520_classical"]["oe_0_5s"]["outcomes"]
        ng_out = state["souper520_neural_greedy"]["outcomes"]
        nb_out = state["souper520_neural_arm_b"]["outcomes"]

        # Measure exact wall-clock of neural Stage 2 ONLY on the `<100ms`-unsolved remainder for greedy
        rem_items = [it for it in souper_items if not oe100_out[it["id"]]["passed"]]
        t_rem = time.perf_counter()
        ng_rem = _run_neural_greedy_track_a(model, rem_items, device=device, batch_size=52)
        rem_greedy_s = time.perf_counter() - t_rem

        hybrid_greedy_flags: dict[str, bool] = {}
        hybrid_arm_b_flags: dict[str, bool] = {}
        hybrid_arm_b_code: dict[str, str] = {}
        hybrid_arm_b_source: dict[str, str] = {}
        for it in souper_items:
            pid = it["id"]
            if oe100_out[pid]["passed"]:
                hybrid_greedy_flags[pid] = True
                hybrid_arm_b_flags[pid] = True
                hybrid_arm_b_code[pid] = oe100_out[pid]["winning_code"]
                hybrid_arm_b_source[pid] = "classical_oe_0.1s"
            else:
                hybrid_greedy_flags[pid] = bool(ng_out[pid]["passed"])
                hybrid_arm_b_flags[pid] = bool(nb_out[pid]["passed"])
                if nb_out[pid]["passed"] and nb_out[pid]["winning_code"]:
                    hybrid_arm_b_code[pid] = nb_out[pid]["winning_code"]
                    hybrid_arm_b_source[pid] = "neural_v3_self_arm_b"

        hg_sum = _summarize_tiers(souper_items, hybrid_greedy_flags)
        hb_sum = _summarize_tiers(souper_items, hybrid_arm_b_flags)

        # Independent Z3 equivalence audit on 100% of solved Hybrid Arm-B rewrites!
        z3_checked = 0
        z3_passed = 0
        z3_failures: list[str] = []
        for pid, wcode in hybrid_arm_b_code.items():
            z3_checked += 1
            val = validate_solved_souper_target(items_by_id[pid], wcode)
            if val["z3_verified"]:
                z3_passed += 1
            else:
                z3_failures.append(pid)

        # Stratified Lean 4 `bv_decide` LRAT proof-carrying audit (5 solved per tier -> up to 25 targets)
        lean_audit_rows: list[dict[str, Any]] = []
        per_tier_audited: dict[str, int] = defaultdict(int)
        for it in souper_items:
            pid = it["id"]
            tier = it["tier"]
            if pid not in hybrid_arm_b_code or per_tier_audited[tier] >= 5:
                continue
            wcode = hybrid_arm_b_code[pid]
            in_ty = it["setup_cmds"][0].split(": (-> ")[1].split(") :=")[0].rsplit(" ", 1)[0]
            out_ty = it["setup_cmds"][0].split(": (-> ")[1].split(") :=")[0].rsplit(" ", 1)[1]
            sess = make_session(it["setup_cmds"], backend="track_a", max_turns=32)
            for c in [
                f"STEP @0 : (Code {in_ty} {out_ty}) := {wcode}",
                "TRY ?0 := (pair @0 (pair ?1 ?2))",
                "CALL ?1 := O_SMT",
                "TRY ?2 := decide",
                "QED",
            ]:
                sess.step_str(c)
            certs = list(sess.export_lean_bv_certificates())
            if certs:
                cres = certify_lean_bv_certificate(certs[0])
                lean_audit_rows.append(
                    {
                        "id": pid,
                        "tier": tier,
                        "source": hybrid_arm_b_source[pid],
                        "certified": cres["certified"],
                        "zero_untrusted_axioms": cres["zero_untrusted_axioms"],
                        "elapsed_s": cres["elapsed_s"],
                        "axioms": cres["axioms"],
                    }
                )
                per_tier_audited[tier] += 1

        # Paired McNemar tests (ordered over all 520 targets)
        ids = [it["id"] for it in souper_items]
        f_oe100 = [oe100_out[i]["passed"] for i in ids]
        f_oe500 = [oe500_out[i]["passed"] for i in ids]
        f_ng = [ng_out[i]["passed"] for i in ids]
        f_nb = [nb_out[i]["passed"] for i in ids]
        f_hg = [hybrid_greedy_flags[i] for i in ids]
        f_hb = [hybrid_arm_b_flags[i] for i in ids]

        # Cost>=3 subset paired McNemar
        ids_ge3 = [it["id"] for it in souper_items if it["gold_cost"] >= 3]
        mcnemar = {
            "neural_greedy_vs_oe_0_1s": mcnemar_exact(f_ng, f_oe100),
            "neural_greedy_vs_oe_0_5s": mcnemar_exact(f_ng, f_oe500),
            "neural_arm_b_vs_oe_0_5s": mcnemar_exact(f_nb, f_oe500),
            "hybrid_greedy_vs_oe_0_5s": mcnemar_exact(f_hg, f_oe500),
            "hybrid_greedy_vs_neural_greedy": mcnemar_exact(f_hg, f_ng),
            "hybrid_arm_b_vs_oe_0_5s": mcnemar_exact(f_hb, f_oe500),
            "hybrid_arm_b_vs_neural_arm_b": mcnemar_exact(f_hb, f_nb),
            "cost_ge3_neural_arm_b_vs_oe_0_5s": mcnemar_exact(
                [nb_out[i]["passed"] for i in ids_ge3],
                [oe500_out[i]["passed"] for i in ids_ge3],
            ),
        }

        state["souper520_hybrid_and_audit"] = {
            "routed_to_classical_count": sum(1 for v in oe100_out.values() if v["passed"]),
            "routed_to_neural_count": len(rem_items),
            "hybrid_greedy_elapsed_s": round(state["souper520_classical"]["oe_0_1s"]["elapsed_s"] + rem_greedy_s, 2),
            "hybrid_greedy_summary": hg_sum,
            "hybrid_arm_b_summary": hb_sum,
            "mcnemar": mcnemar,
            "z3_independent_audit": {
                "checked": z3_checked,
                "verified": z3_passed,
                "rate": round(z3_passed / z3_checked, 4) if z3_checked else 1.0,
                "failures": z3_failures,
            },
            "lean_bv_decide_lrat_audit": {
                "checked": len(lean_audit_rows),
                "certified": sum(1 for r in lean_audit_rows if r["certified"]),
                "zero_untrusted_axioms": sum(1 for r in lean_audit_rows if r["zero_untrusted_axioms"]),
                "rows": lean_audit_rows,
            },
        }
        _save_state(state)
        print(
            f"  -> Hybrid Greedy: {hg_sum['overall']['pass_count']}/520 ({hg_sum['overall']['rate']*100:.1f}%), "
            f"Hybrid Arm B: {hb_sum['overall']['pass_count']}/520 ({hb_sum['overall']['rate']*100:.1f}%), "
            f"Z3={z3_passed}/{z3_checked}, Lean bv_decide={sum(1 for r in lean_audit_rows if r['certified'])}/{len(lean_audit_rows)}",
            flush=True,
        )

    # ========================================================================
    # BENCHMARK 2: True Zero-Axiom Track-B Audit (`Lean Extended 105` + Spec 6.3)
    # ========================================================================
    if "track_b_zero_axiom_audit" not in state:
        print("\n[Exp 21 | B2] Running Zero-Axiom Track-B Audit on Lean Extended 105...", flush=True)
        # 2A. Gold proofs 105/105 audit
        gold_nonzero = 0
        for item in LEAN_EXTENDED_TRANSFER_BENCHMARK:
            s = make_session(item["setup_cmds"], backend="lean", max_turns=64)
            for c in item["gold_cmds"]:
                s.step_str(c)
            assert s.succeeded
            if s.tracked_axiom_count != 0:
                gold_nonzero += 1

        # 2B. v3_self Greedy (R=4, shared_last) on Lean 105
        lg = _run_neural_greedy_lean(model, LEAN_EXTENDED_TRANSFER_BENCHMARK, device=device, batch_size=24)
        lg_solved = [o for o in lg["outcomes"] if o["passed"]]
        lg_nonzero_ax = sum(1 for o in lg_solved if o["tracked_axiom_count"] != 0)
        lg_by_fam: dict[str, list[bool]] = defaultdict(list)
        for o in lg["outcomes"]:
            lg_by_fam[o["family"]].append(o["passed"])

        # 2C. v3_self Arm B (B=64, R=2->6, shared_last) on Lean 105
        t_lb = time.perf_counter()
        lb = run_arm_b_ban_escalation(
            model,
            LEAN_EXTENDED_TRANSFER_BENCHMARK,
            backend="lean",
            wit_policy="latest_1",
            budgets=(16, 64),
            attempt_turns=16,
            max_bans_per_session=6,
            max_cmd_tokens=140,
            batch_problems=24,
            device=device,
            seed=42,
            num_loops=2,
            num_loops_post_ban=6,
            kv_cache_mode="shared_last",
        )
        lb_elapsed = time.perf_counter() - t_lb
        lb_solved = [o for o in lb["problem_outcomes"] if o["passed"]]
        lb_nonzero_ax = sum(1 for o in lb_solved if int(o.get("tracked_axiom_count", 0)) != 0)
        lb_by_fam: dict[str, list[bool]] = defaultdict(list)
        for o in lb["problem_outcomes"]:
            lb_by_fam[o["family"]].append(bool(o["passed"]))

        # Audit standalone `.lean` CLI verification on ALL solved `StateSpace.Inv` + `miniF2F.Algebra` theorems!
        osmt_cli_rows: list[dict[str, Any]] = []
        for o in lb_solved:
            if o["family"] in ("StateSpace.Inv", "miniF2F.Algebra") and o.get("winning_cmds"):
                item = next(x for x in LEAN_EXTENDED_TRANSFER_BENCHMARK if x["id"] == o["id"])
                cli_res = export_and_verify_lean_proof(
                    item["setup_cmds"],
                    o["winning_cmds"],
                    theorem_name=o["id"].replace(".", "_"),
                )
                osmt_cli_rows.append(
                    {
                        "id": o["id"],
                        "family": o["family"],
                        "tracked_axiom_count": cli_res["tracked_axiom_count"],
                        "cli_verified": cli_res["cli_verified"],
                        "zero_untrusted_axioms": cli_res["zero_untrusted_axioms"],
                        "cli_axioms": cli_res.get("cli_axioms", []),
                    }
                )

        state["track_b_zero_axiom_audit"] = {
            "gold_105_nonzero_axioms": gold_nonzero,
            "v3_self_greedy": {
                "pass_count": len(lg_solved),
                "total": len(LEAN_EXTENDED_TRANSFER_BENCHMARK),
                "rate": round(len(lg_solved) / len(LEAN_EXTENDED_TRANSFER_BENCHMARK), 4),
                "wilson_95": [round(x, 4) for x in wilson_ci(len(lg_solved), len(LEAN_EXTENDED_TRANSFER_BENCHMARK))],
                "total_tracked_axioms_all_solved": lg_nonzero_ax,
                "elapsed_s": lg["elapsed_s"],
                "peak_vram_gb": lg["peak_vram_gb"],
                "per_family": {f: {"pass": sum(v), "total": len(v)} for f, v in sorted(lg_by_fam.items())},
            },
            "v3_self_arm_b_b64": {
                "pass_count": len(lb_solved),
                "total": len(LEAN_EXTENDED_TRANSFER_BENCHMARK),
                "rate": round(len(lb_solved) / len(LEAN_EXTENDED_TRANSFER_BENCHMARK), 4),
                "wilson_95": [round(x, 4) for x in wilson_ci(len(lb_solved), len(LEAN_EXTENDED_TRANSFER_BENCHMARK))],
                "total_tracked_axioms_all_solved": lb_nonzero_ax,
                "elapsed_s": round(lb_elapsed, 2),
                "peak_vram_gb": round(float(lb["peak_vram_gb"]), 3),
                "per_family": {f: {"pass": sum(v), "total": len(v)} for f, v in sorted(lb_by_fam.items())},
            },
            "osmt_standalone_cli_audit": {
                "checked": len(osmt_cli_rows),
                "cli_verified": sum(1 for r in osmt_cli_rows if r["cli_verified"]),
                "zero_untrusted_axioms": sum(1 for r in osmt_cli_rows if r["zero_untrusted_axioms"]),
                "rows": osmt_cli_rows,
            },
        }
        _save_state(state)
        print(
            f"  -> Lean 105 DONE: Greedy={len(lg_solved)}/105 (axioms={lg_nonzero_ax}), "
            f"Arm B B=64={len(lb_solved)}/105 (axioms={lb_nonzero_ax}), "
            f"O_SMT standalone CLI={sum(1 for r in osmt_cli_rows if r['cli_verified'])}/{len(osmt_cli_rows)}",
            flush=True,
        )

    # ========================================================================
    # BENCHMARK 3: Live `.lean` File Round-Trip (`lean_io.py`, Clean S1 + Fallback S2 Bank)
    # ========================================================================
    if "live_lean_file_roundtrip" not in state:
        print("\n[Exp 21 | B3] Running Live .lean Round-Trip Suite (16 files, Clean S1 + Fallback S2 Bank)...", flush=True)
        bank = VerifiedLemmaBank.load(LEMMA_BANK_PATH)

        def _arm_b_solver(probs: list[dict[str, Any]]) -> list[dict[str, Any]]:
            rep = run_arm_b_ban_escalation(
                model,
                probs,
                backend="lean",
                wit_policy="latest_1",
                budgets=(16, 64),
                attempt_turns=16,
                max_bans_per_session=6,
                max_cmd_tokens=140,
                batch_problems=16,
                device=device,
                seed=42,
                num_loops=2,
                num_loops_post_ban=6,
                kv_cache_mode="shared_last",
            )
            return [
                {
                    "id": o["id"],
                    "passed": bool(o["passed"]),
                    "winning_cmds": o.get("winning_cmds") or [],
                    "tracked_axiom_count": int(o.get("tracked_axiom_count", 0)),
                }
                for o in rep["problem_outcomes"]
            ]

        t_l3 = time.perf_counter()
        live_res = solve_lean_theorems_with_fallback(
            LIVE_LEAN_ROUNDTRIP_SUITE,
            _arm_b_solver,
            lemma_bank=bank,
            max_lemmas=4,
            verify_cli=True,
        )
        live_res["elapsed_s"] = round(time.perf_counter() - t_l3, 2)
        state["live_lean_file_roundtrip"] = live_res
        _save_state(state)
        print(
            f"  -> Live .lean Round-Trip DONE: {live_res['total_solved']}/{live_res['n_total']} solved "
            f"(Stage-1 clean={live_res['stage1_clean_solved']}, Stage-2 bank gain=+{live_res['stage2_fallback_gain']}), "
            f"lean CLI verified={live_res['cli_verified_solved']}/{live_res['total_solved']} "
            f"(0 untrusted axioms={live_res['zero_untrusted_axiom_solved']}/{live_res['total_solved']})",
            flush=True,
        )

    print(f"\n[Exp 21] ALL BENCHMARKS COMPLETE! Saved to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
