"""Experiment 18: ~10.7M Looped / Recurrent-Depth Transformer (looped_1p_4r_1c_384d).

Stages:
  1. `--bench-kv`: Pre-flight GPU benchmark on RTX 2070 SUPER comparing:
     - `per_loop` vs. `shared_last` KV-cache (`ms/tok` & peak VRAM) at R in {2, 4, 6, 8}
       for B in {1, 16, 64} (T_prefill=512, 32 decode tokens) vs. Plain 9.71M & 28.4M.
     - Training step VRAM & throughput at block_size=2048 with/without per-loop
       activation checkpointing (eager & torch.compile).
  2. `--eval-sft`: Evaluate `sft_joint_ab_v2_looped_10m.pt` across R in {2, 4, 6, 8} +
     adaptive depth (`R_clean=2, R_post_ban=6/8`) on Spec 9, Track-A (ID 500, R1 140,
     OOD 180, Souper 52), and Track-B (ID 500, OOD 180, reach_k4 100, Lean 105 strict 0-ax).
  3. `--eval-grpo`: Evaluate `grpo_joint_ab_v2_looped_10m.pt` across full greedy matrix +
     Deep k_fail=4 (n=200) + adaptive R in {2, 4, 6, 8} + Arm B search (B in {16, 64, 256})
     at matched kernel steps AND matched wall-clock vs. hardened 9.71M & 28.4M Plain.

Incrementally saves all measurements and paired McNemar stats to
`checkpoints/exp18_looped_depth.json`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import torch
import torch.nn.functional as F

from tracett_lm.eval.benchmarks.firewall import load_all_eval_exclusion_keys
from tracett_lm.eval.benchmarks.lean_transfer import (
    LEAN_EXTENDED_TRANSFER_BENCHMARK,
    PURE_LEAN_TRANSFER_FAMILIES,
)
from tracett_lm.eval.benchmarks.souper import SOUPER_TRANSFER_BENCHMARK
from tracett_lm.eval.benchmarks.spec import get_spec_problems
from tracett_lm.eval.metrics import (
    compare_outcomes_paired,
    load_json,
    outcomes_at_budget,
    save_json,
    wilson_ci,
)
from tracett_lm.data.track_b import build_track_b_forced_recovery_problems
from tracett_lm.eval.runner import (
    build_disjoint_rung1_eval,
    build_forced_recovery_problems,
    load_eval_problems,
)
from tracett_lm.model import (
    ModelConfig,
    TraceTTLM,
    amp_context,
    batched_decode_one_turn,
    build_doc_positions_and_mask,
    load_checkpoint,
)
from tracett_lm.search.ban_escalation import run_arm_b_ban_escalation
from tracett_lm.session import make_session
from tracett_lm.tokens import BAN_ID, BOS_ID, EVAL_ID, LEARN_ID, NEWLINE_ID, Z3_ID

OUT_JSON = Path("checkpoints/exp18_looped_depth.json")


def _bench_decode_config(
    model: TraceTTLM,
    *,
    batch_size: int,
    t_prefill: int,
    n_decode: int,
    device: torch.device,
    num_loops: int | None = None,
    kv_cache_mode: str | None = None,
    warmup: int = 2,
    repeats: int = 5,
) -> dict[str, Any]:
    """Measure prefill + incremental decode latency (ms/tok) and peak VRAM on GPU."""
    model.eval()
    tokens = torch.randint(4, 250, (batch_size, t_prefill), dtype=torch.long, device=device)
    next_tok = torch.randint(4, 250, (batch_size, 1), dtype=torch.long, device=device)

    def _run_once() -> tuple[float, float]:
        with torch.inference_mode(), amp_context(device):
            t0 = time.perf_counter()
            _, kv = model(
                tokens,
                use_cache=True,
                num_loops=num_loops,
                kv_cache_mode=kv_cache_mode,
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t_pre = time.perf_counter() - t0

            t1 = time.perf_counter()
            for step in range(n_decode):
                pos = torch.full((batch_size, 1), t_prefill + step, dtype=torch.long, device=device)
                _, kv = model(
                    next_tok,
                    position_ids=pos,
                    kv_cache=kv,
                    use_cache=True,
                    num_loops=num_loops,
                    kv_cache_mode=kv_cache_mode,
                )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t_dec = time.perf_counter() - t1
            return t_pre, t_dec

    for _ in range(warmup):
        _run_once()

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    pre_times: list[float] = []
    dec_times: list[float] = []
    for _ in range(repeats):
        tp, td = _run_once()
        pre_times.append(tp)
        dec_times.append(td)

    peak_vram = (
        torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else 0.0
    )
    avg_pre_ms = 1000.0 * sum(pre_times) / len(pre_times)
    avg_dec_ms = 1000.0 * sum(dec_times) / len(dec_times)
    ms_per_tok = avg_dec_ms / max(1, n_decode)
    tok_per_sec = (batch_size * n_decode) / max(1e-9, avg_dec_ms / 1000.0)
    return {
        "batch_size": batch_size,
        "t_prefill": t_prefill,
        "n_decode": n_decode,
        "prefill_ms": round(avg_pre_ms, 2),
        "decode_ms": round(avg_dec_ms, 2),
        "ms_per_step_tok": round(ms_per_tok, 3),
        "decode_tok_per_sec": round(tok_per_sec, 1),
        "peak_vram_gb": round(peak_vram, 3),
    }


def _bench_train_step(
    *,
    preset: str,
    batch_size: int,
    block_size: int,
    grad_checkpoint: bool,
    use_compile: bool,
    num_loops: int | None,
    device: torch.device,
) -> dict[str, Any]:
    """Measure training forward+backward peak VRAM and step latency at block_size=2048."""
    cfg = ModelConfig.preset(preset)
    cfg.use_mudd = False
    cfg.use_xsa = False
    if num_loops is not None and cfg.n_core_layers > 0:
        cfg.num_loops = num_loops
    model = TraceTTLM(cfg).to(device)
    model.set_gradient_checkpointing(grad_checkpoint)
    model.train()
    run_mod: torch.nn.Module = torch.compile(model) if use_compile else model

    x = torch.randint(4, 250, (batch_size, block_size), dtype=torch.long, device=device)
    x[:, 0] = BOS_ID
    y = torch.randint(4, 250, (batch_size, block_size), dtype=torch.long, device=device)

    def _step() -> None:
        model.zero_grad(set_to_none=True)
        pos, mask = build_doc_positions_and_mask(x, bos_id=BOS_ID)
        with amp_context(device):
            logits = run_mod(x, position_ids=pos, attn_mask=mask)
            loss = F.cross_entropy(logits.float().reshape(-1, cfg.vocab_size), y.reshape(-1))
        loss.backward()
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    # Warmup (includes compile time if enabled)
    t_warm0 = time.perf_counter()
    for _ in range(2):
        _step()
    warm_s = time.perf_counter() - t_warm0

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    n_rep = 5
    for _ in range(n_rep):
        _step()
    dt = (time.perf_counter() - t0) / n_rep
    peak_vram = (
        torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else 0.0
    )
    del run_mod, model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "preset": preset,
        "batch_size": batch_size,
        "block_size": block_size,
        "grad_checkpoint": grad_checkpoint,
        "compile": use_compile,
        "num_loops": num_loops,
        "step_ms": round(dt * 1000.0, 2),
        "tok_per_sec": round((batch_size * block_size) / max(1e-9, dt), 1),
        "peak_vram_gb": round(peak_vram, 3),
        "warmup_s": round(warm_s, 2),
    }


def run_kv_and_train_preflight(results: dict[str, Any], device_str: str = "cuda") -> None:
    device = torch.device(device_str)
    preflight: dict[str, Any] = {"device": str(device), "decode_bench": {}, "train_bench": []}

    # 1. Decode KV-cache benchmark: Plain 9.71M, Plain 28.4M, and Looped 10.87M at R in {2,4,6,8}
    for label, preset in (("plain_10m", "12l_256d"), ("plain_28m", "16l_384d")):
        cfg = ModelConfig.preset(preset)
        cfg.use_mudd = False
        cfg.use_xsa = False
        m = TraceTTLM(cfg).to(device)
        preflight["decode_bench"][label] = {"params": m.count_parameters(), "eff_layers": m.effective_layers(), "batches": {}}
        for bs in (1, 16, 64):
            res = _bench_decode_config(m, batch_size=bs, t_prefill=512, n_decode=32, device=device)
            preflight["decode_bench"][label]["batches"][str(bs)] = res
            print(
                f"  [KV {label:22s} B={bs:2d}] pre={res['prefill_ms']:6.1f}ms "
                f"dec={res['ms_per_step_tok']:5.2f}ms/tok ({res['decode_tok_per_sec']:7.0f} tok/s) "
                f"vram={res['peak_vram_gb']:.3f}GB",
                flush=True,
            )
        del m
        if device.type == "cuda":
            torch.cuda.empty_cache()

    cfg_l = ModelConfig.preset("looped_1p_4r_1c_384d")
    m_loop = TraceTTLM(cfg_l).to(device)
    for mode in ("per_loop", "shared_last"):
        for R in (2, 4, 6, 8):
            key = f"looped_R{R}_{mode}"
            preflight["decode_bench"][key] = {
                "params": m_loop.count_parameters(),
                "eff_layers": m_loop.effective_layers(R),
                "num_loops": R,
                "kv_cache_mode": mode,
                "batches": {},
            }
            for bs in (1, 16, 64):
                res = _bench_decode_config(
                    m_loop,
                    batch_size=bs,
                    t_prefill=512,
                    n_decode=32,
                    device=device,
                    num_loops=R,
                    kv_cache_mode=mode,
                )
                preflight["decode_bench"][key]["batches"][str(bs)] = res
                print(
                    f"  [KV {key:22s} B={bs:2d}] pre={res['prefill_ms']:6.1f}ms "
                    f"dec={res['ms_per_step_tok']:5.2f}ms/tok ({res['decode_tok_per_sec']:7.0f} tok/s) "
                    f"vram={res['peak_vram_gb']:.3f}GB",
                    flush=True,
                )
    del m_loop
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 2. Training step VRAM & throughput benchmark (block_size=2048, bs=4 and bs=8)
    print("\n=== Training Step Activation-Checkpointing Benchmark (block_size=2048) ===", flush=True)
    for bs, ckpt, comp in (
        (4, False, False),
        (4, True, False),
        (4, True, True),
        (8, True, False),
        (8, True, True),
    ):
        t_res = _bench_train_step(
            preset="looped_1p_4r_1c_384d",
            batch_size=bs,
            block_size=2048,
            grad_checkpoint=ckpt,
            use_compile=comp,
            num_loops=4,
            device=device,
        )
        preflight["train_bench"].append(t_res)
        print(
            f"  [Train looped R=4 bs={bs} ckpt={int(ckpt)} compile={int(comp)}] "
            f"{t_res['step_ms']:6.1f}ms/micro ({t_res['tok_per_sec']:7.0f} tok/s) "
            f"vram={t_res['peak_vram_gb']:.3f}GB (warm={t_res['warmup_s']}s)",
            flush=True,
        )

    results["kv_and_train_preflight"] = preflight
    save_json(OUT_JSON, results)
    print(f"\nSaved preflight benchmark to {OUT_JSON}", flush=True)


@torch.inference_mode()
def evaluate_looped_greedy(
    model: TraceTTLM,
    problems: list[dict[str, Any]],
    *,
    backend: str,
    wit_policy: str = "latest_1",
    num_loops_clean: int = 4,
    num_loops_post_ban: int | None = None,
    kv_cache_mode: str = "per_loop",
    max_turns: int = 20,
    max_cmd_tokens: int = 140,
    batch_size: int = 16,
    device: str | torch.device = "cuda",
    seed: int = 42,
) -> dict[str, Any]:
    """Greedy k=1 batched evaluation supporting fixed R or adaptive (R_clean vs R_post_ban) depth."""
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.perf_counter()
    raw_model: TraceTTLM = getattr(model, "_orig_mod", model)
    raw_model.eval()
    cpu_gen = torch.Generator(device="cpu")
    cpu_gen.manual_seed(int(seed))

    r_post = num_loops_clean if num_loops_post_ban is None else int(num_loops_post_ban)
    outcomes: list[dict[str, Any]] = []
    total_turns = 0
    e_term_turns = 0
    total_gen_tokens = 0
    turns_by_r: dict[int, int] = {}

    for start in range(0, len(problems), batch_size):
        chunk = problems[start : start + batch_size]
        states: list[dict[str, Any]] = []
        for p in chunk:
            sess = make_session(
                p["setup_cmds"],
                backend=backend,
                wit_policy=wit_policy,
                max_turns=max_turns + len(p["setup_cmds"]) + 8,
                smt_timeout_ms=3000,
                non_mutating_cap=8,
            )
            # Optional pre-seeded forced-failure prefixes (supports both prefix_cmds and post_back_cmds)
            for cmd in p.get("prefix_cmds", p.get("post_back_cmds", [])):
                sess.step_str(cmd)
            states.append(
                {
                    "prob": p,
                    "sess": sess,
                    "pure_lean": (backend == "lean" and p["family"] in PURE_LEAN_TRANSFER_FAMILIES),
                    "steps": 0,
                    "gen_tokens": 0,
                    "e_term": 0,
                    "eval_calls": 0,
                    "learn_calls": 0,
                    "dup_ban": 0,
                    "repeat_wrong": False,
                    "wrong_set": set(p.get("wrong_cmds", p.get("wrong_step_cmds", []))),
                    "cmds": [],
                }
            )

        for _ in range(max_turns):
            active = [s for s in states if not s["sess"].succeeded and not s["sess"].terminated]
            if not active:
                break

            # Partition active items by target loop count R (so clean turns run R_clean, post-BAN turns run R_post)
            groups_by_r: dict[int, list[tuple[dict[str, Any], list[int]]]] = {}
            for s in active:
                snap = list(s["sess"].snapshot_tokens())
                has_ban = BAN_ID in snap
                r_use = r_post if (has_ban and raw_model.is_looped) else num_loops_clean
                groups_by_r.setdefault(r_use, []).append((s, snap))

            for r_use, grp in groups_by_r.items():
                g_sess = [it[0]["sess"] for it in grp]
                g_snaps = [it[1] for it in grp]
                g_temps = [0.0] * len(grp)
                cmds, _, _ = batched_decode_one_turn(
                    raw_model,
                    g_sess,
                    g_snaps,
                    g_temps,
                    top_p=1.0,
                    max_cmd_tokens=max_cmd_tokens,
                    device_obj=dev,
                    cpu_gen=cpu_gen,
                    use_mask=True,
                    num_loops=r_use if raw_model.is_looped else None,
                    kv_cache_mode=kv_cache_mode if raw_model.is_looped else None,
                )
                turns_by_r[r_use] = turns_by_r.get(r_use, 0) + len(grp)
                for (s, _), c_toks in zip(grp, cmds):
                    s["steps"] += 1
                    total_turns += 1
                    s["gen_tokens"] += len(c_toks) + 1
                    total_gen_tokens += len(c_toks) + 1
                    if c_toks and c_toks[0] == EVAL_ID:
                        s["eval_calls"] += 1
                    elif c_toks and c_toks[0] == LEARN_ID:
                        s["learn_calls"] += 1
                    pre_txt = s["sess"].snapshot_text()
                    _, rep_txt = s["sess"].step_tokens(c_toks)
                    if rep_txt.startswith("FAIL E_TERM"):
                        s["e_term"] += 1
                        e_term_turns += 1
                    if rep_txt.startswith("BAN") and rep_txt in pre_txt:
                        s["dup_ban"] += 1
                    if s["wrong_set"]:
                        import tracett_core
                        c_str = tracett_core.py_detokenize(c_toks)
                        if c_str in s["wrong_set"]:
                            s["repeat_wrong"] = True

        for s in states:
            p = s["prob"]
            ax = int(s["sess"].tracked_axiom_count)
            passed = bool(s["sess"].succeeded and ((not s["pure_lean"]) or ax == 0))
            outcomes.append(
                {
                    "id": p["id"],
                    "family": p["family"],
                    "pure_lean": s["pure_lean"],
                    "passed": passed,
                    "steps": s["steps"],
                    "gen_tokens": s["gen_tokens"],
                    "e_term": s["e_term"],
                    "eval_calls": s["eval_calls"],
                    "learn_calls": s["learn_calls"],
                    "dup_ban": s["dup_ban"],
                    "repeat_wrong": s["repeat_wrong"],
                    "pure_tracked_axioms": ax if s["pure_lean"] else 0,
                }
            )

    elapsed_s = time.perf_counter() - t0
    peak_vram = torch.cuda.max_memory_allocated(dev) / 1e9 if dev.type == "cuda" else 0.0
    n = len(outcomes)
    p_cnt = sum(1 for o in outcomes if o["passed"])
    lo, hi = wilson_ci(p_cnt, n)
    pure_tot = sum(1 for o in outcomes if o["pure_lean"])
    pure_pass = sum(1 for o in outcomes if o["pure_lean"] and o["passed"] and o["pure_tracked_axioms"] == 0)
    pure_viol = sum(o["pure_tracked_axioms"] for o in outcomes if o["pure_lean"] and o["passed"])
    return {
        "num_problems": n,
        "pass_count": p_cnt,
        "pass_rate": round(p_cnt / max(1, n), 6),
        "wilson_95": [round(lo, 6), round(hi, 6)],
        "e_term_turns": e_term_turns,
        "total_turns": total_turns,
        "e_term_rate": round(e_term_turns / max(1, total_turns), 6),
        "total_gen_tokens": total_gen_tokens,
        "ms_per_tok": round(1000.0 * elapsed_s / max(1, total_gen_tokens), 3),
        "elapsed_s": round(elapsed_s, 2),
        "peak_vram_gb": round(peak_vram, 3),
        "num_loops_clean": num_loops_clean,
        "num_loops_post_ban": r_post,
        "kv_cache_mode": kv_cache_mode,
        "turns_by_r": {str(k): v for k, v in sorted(turns_by_r.items())},
        "pure_lean_passed_0ax": pure_pass,
        "pure_lean_total": pure_tot,
        "pure_tracked_axioms": pure_viol,
        "dup_ban_total": sum(o["dup_ban"] for o in outcomes),
        "repeat_wrong_count": sum(1 for o in outcomes if o["repeat_wrong"]),
        "problem_outcomes": outcomes,
    }


def _build_eval_suites() -> dict[str, tuple[str, list[dict[str, Any]], int]]:
    """Canonical frozen benchmark suites matching Exp 14 / 15 / 15b seeds identically."""
    ta_id_500 = load_eval_problems("data/sft_v1/eval_problems.jsonl")
    ta_ood_180 = load_eval_problems("data/sft_v2/ood_eval_problems.jsonl")
    excl_keys = load_all_eval_exclusion_keys(include_default_jsonls=True)
    ta_r1_140 = build_disjoint_rung1_eval(
        per_template=20,
        exclude_keys=excl_keys,
        seed=202707,
    )
    tb_id_500 = load_eval_problems("data/track_b_v1/eval_problems.jsonl")
    tb_ood_180 = load_eval_problems("data/track_b_v1/ood_eval_problems.jsonl")
    spec_a = get_spec_problems("track_a")
    spec_b = get_spec_problems("lean")
    lean_105 = list(LEAN_EXTENDED_TRANSFER_BENCHMARK)
    souper_52 = list(SOUPER_TRANSFER_BENCHMARK)
    # Deep k_fail=4 Track-A guardrail (n=200, 50/family, seed=202707 matching Exp 14b/15)
    fam_targets = {"unary_bithack": 50, "multi_arg_dag": 50, "cross_width": 50, "modular_cut": 50}
    deep_k4_200 = build_forced_recovery_problems(
        "data/sft_v1/eval_problems.jsonl", n_problems=200, n_failures=4, family_targets=fam_targets, seed=202707
    )
    return {
        "spec_track_a": ("track_a", spec_a, 24),
        "spec_lean": ("lean", spec_b, 24),
        "track_a_id_500": ("track_a", ta_id_500, 20),
        "track_a_r1_140": ("track_a", ta_r1_140, 20),
        "track_a_ood_180": ("track_a", ta_ood_180, 20),
        "souper_52": ("track_a", souper_52, 20),
        "track_b_id_500": ("lean", tb_id_500, 24),
        "track_b_ood_180": ("lean", tb_ood_180, 24),
        "lean_extended_105": ("lean", lean_105, 24),
        "deep_k4_200": ("track_a", deep_k4_200, 20),
    }


def _run_greedy_suite_bundle(
    results: dict[str, Any],
    *,
    section_key: str,
    ckpt_path: str,
    suite_names: list[str],
    num_loops_clean: int = 4,
    num_loops_post_ban: int | None = None,
    kv_cache_mode: str = "per_loop",
    device_str: str = "cuda",
    seed: int = 42,
) -> None:
    dev = torch.device(device_str)
    model, ckpt_meta = load_checkpoint(ckpt_path, device=dev)
    model.eval()
    suites = _build_eval_suites()
    sec = results.setdefault(section_key, {})
    sec["checkpoint"] = ckpt_path
    sec["params"] = model.count_parameters()
    sec["val_loss"] = ckpt_meta.get("val_loss")
    sec["val_ppl"] = ckpt_meta.get("val_ppl")
    runs = sec.setdefault("suites", {})

    r_tag = f"R{num_loops_clean}" if (num_loops_post_ban is None or num_loops_post_ban == num_loops_clean) else f"adapt_R{num_loops_clean}_to_R{num_loops_post_ban}"
    if kv_cache_mode != "per_loop":
        r_tag = f"{r_tag}_{kv_cache_mode}"

    for sname in suite_names:
        run_key = f"{sname}__{r_tag}"
        if run_key in runs and runs[run_key].get("num_problems") == len(suites[sname][1]):
            r = runs[run_key]
            print(
                f"  [CACHED {section_key:16s} | {run_key:36s}] "
                f"{r['pass_count']}/{r['num_problems']} ({r['pass_rate']*100:.1f}%) "
                f"E_TERM={r['e_term_rate']*100:.2f}% ({r['elapsed_s']}s)",
                flush=True,
            )
            continue
        backend, probs, max_t = suites[sname]
        print(f"\n>>> [{section_key}] {run_key} (n={len(probs)}, backend={backend}) ...", flush=True)
        rep = evaluate_looped_greedy(
            model,
            probs,
            backend=backend,
            wit_policy="latest_1",
            num_loops_clean=num_loops_clean,
            num_loops_post_ban=num_loops_post_ban,
            kv_cache_mode=kv_cache_mode,
            max_turns=max_t,
            max_cmd_tokens=140,
            batch_size=16 if backend == "lean" else 24,
            device=dev,
            seed=seed,
        )
        runs[run_key] = rep
        save_json(OUT_JSON, results)
        print(
            f"  [DONE   {section_key:16s} | {run_key:36s}] "
            f"{rep['pass_count']}/{rep['num_problems']} ({rep['pass_rate']*100:.1f}%, "
            f"CI [{rep['wilson_95'][0]*100:.1f}%, {rep['wilson_95'][1]*100:.1f}%]) | "
            f"E_TERM={rep['e_term_rate']*100:.2f}% | pure0ax={rep['pure_lean_passed_0ax']}/{rep['pure_lean_total']} "
            f"viol={rep['pure_tracked_axioms']} | {rep['ms_per_tok']}ms/tok vram={rep['peak_vram_gb']}GB ({rep['elapsed_s']}s)",
            flush=True,
        )


def run_looped_search_eval(
    results: dict[str, Any],
    *,
    ckpt_path: str,
    device_str: str = "cuda",
    seed: int = 42,
) -> None:
    """Evaluate Looped GRPO Arm B (B in {16, 64, 256}) at R=4 and adaptive R=2->6."""
    dev = torch.device(device_str)
    model, _ = load_checkpoint(ckpt_path, device=dev)
    model.eval()
    suites = _build_eval_suites()
    sec = results.setdefault("search_looped_arm_b", {})

    configs: list[tuple[str, str, int, int | None, int]] = [
        ("lean_extended_105", "R4", 4, None, 140),
        ("lean_extended_105", "adapt_R2_to_R6", 2, 6, 140),
        ("track_a_ood_180", "R4", 4, None, 120),
        ("track_a_ood_180", "adapt_R2_to_R6", 2, 6, 120),
        ("souper_52", "R4", 4, None, 120),
    ]
    for sname, tag, r_clean, r_post, max_cmd_tok in configs:
        run_key = f"{sname}__{tag}"
        backend, probs, _ = suites[sname]
        if run_key in sec and sec[run_key].get("num_problems") == len(probs):
            b256 = sec[run_key]["at_budget"]["256"]
            print(f"  [CACHED search | {run_key:32s}] B256={b256['pass_count']}/{len(probs)}", flush=True)
            continue
        print(f"\n>>> [Looped Arm B] {run_key} (n={len(probs)}, R={r_clean}->{r_post or r_clean}) ...", flush=True)
        rep = run_arm_b_ban_escalation(
            model,
            probs,
            backend=backend,
            wit_policy="latest_1",
            budgets=(16, 64, 256),
            max_cmd_tokens=max_cmd_tok,
            batch_problems=16 if backend == "lean" else 24,
            device=dev,
            seed=seed,
            num_loops=r_clean,
            num_loops_post_ban=r_post,
            kv_cache_mode="per_loop",
        )
        rep["loop_tag"] = tag
        sec[run_key] = rep
        save_json(OUT_JSON, results)
        b16 = rep["at_budget"]["16"]
        b64 = rep["at_budget"]["64"]
        b256 = rep["at_budget"]["256"]
        print(
            f"  [DONE   search | {run_key:32s}] "
            f"B16={b16['pass_count']} B64={b64['pass_count']} B256={b256['pass_count']}/{len(probs)} "
            f"({b256['pass_rate']*100:.1f}%) | pure0ax={rep['pure_lean_passed_0ax']}/{rep['pure_lean_total']} "
            f"viol={rep['pure_tracked_axioms']} | vram={rep['peak_vram_gb']:.2f}GB ({rep['elapsed_s']:.1f}s)",
            flush=True,
        )


def compute_exp18_paired_tables(results: dict[str, Any]) -> None:
    """Pair Looped SFT & GRPO (fixed R and adaptive R) against hardened 9.71M & 28.4M Plain."""
    e14 = json.loads(Path("checkpoints/exp14_phase63_results.json").read_text(encoding="utf-8"))
    e14b = json.loads(Path("checkpoints/exp14b_v2_search_and_k4.json").read_text(encoding="utf-8"))
    e15 = json.loads(Path("checkpoints/exp15_scaling_and_search.json").read_text(encoding="utf-8"))
    e15b = json.loads(Path("checkpoints/exp15b_mask_hardening.json").read_text(encoding="utf-8"))

    refs_greedy: dict[str, dict[str, list[dict[str, Any]]]] = {
        "lean_extended_105": {
            "sft_10m_hardened": e15b["sft_scaling_lean_105"]["sft_10m"]["after"]["problem_outcomes"],
            "sft_28m_hardened": e15b["sft_scaling_lean_105"]["sft_28m"]["after"]["problem_outcomes"],
            "grpo_10m_hardened": e15b["models"]["grpo_10m_v2"]["after"]["lean_extended_105"]["problem_outcomes"],
            "grpo_28m_hardened": e15b["models"]["grpo_28m_v2"]["after"]["lean_extended_105"]["problem_outcomes"],
        },
        "track_a_ood_180": {
            "sft_10m_v2": e15["scaling_sft"]["sft_10m"]["benchmarks"]["track_a_ood_180"]["problem_outcomes"],
            "sft_28m_v2": e15["scaling_sft"]["sft_28m"]["benchmarks"]["track_a_ood_180"]["problem_outcomes"],
            "grpo_10m_hardened": e15b["models"]["grpo_10m_v2"]["after"]["track_a_ood_180"]["problem_outcomes"],
            "grpo_28m_hardened": e15b["models"]["grpo_28m_v2"]["after"]["track_a_ood_180"]["problem_outcomes"],
        },
        "track_b_ood_180": {
            "sft_10m_v2": e15["scaling_sft"]["sft_10m"]["benchmarks"]["track_b_ood_180"]["problem_outcomes"],
            "sft_28m_v2": e15["scaling_sft"]["sft_28m"]["benchmarks"]["track_b_ood_180"]["problem_outcomes"],
        },
        "souper_52": {
            "sft_10m_v2": e15["scaling_sft"]["sft_10m"]["souper_52_k1"]["problem_outcomes"],
            "sft_28m_v2": e15["scaling_sft"]["sft_28m"]["souper_52_k1"]["problem_outcomes"],
            "grpo_10m_hardened": e15b["models"]["grpo_10m_v2"]["after"]["souper_52"]["problem_outcomes"],
            "grpo_28m_hardened": e15b["models"]["grpo_28m_v2"]["after"]["souper_52"]["problem_outcomes"],
        },
    }
    if "deep_forced_k4" in e14b and "grpo_v2" in e14b["deep_forced_k4"]:
        refs_greedy["deep_k4_200"] = {
            "grpo_10m_v2": e14b["deep_forced_k4"]["grpo_v2"]["problem_outcomes"],
        }

    paired: dict[str, Any] = {}
    for sec_key in ("sft_looped_10m", "grpo_looped_10m"):
        runs = results.get(sec_key, {}).get("suites", {})
        if not runs:
            continue
        paired[sec_key] = {}
        for run_key, rep in runs.items():
            sname = run_key.split("__", 1)[0]
            if sname not in refs_greedy:
                continue
            po = rep["problem_outcomes"]
            paired[sec_key][run_key] = {}
            for rname, r_po in refs_greedy[sname].items():
                if len(r_po) == len(po):
                    paired[sec_key][run_key][rname] = compare_outcomes_paired(
                        po, r_po, label_a=f"{sec_key}:{run_key}", label_b=rname
                    )

    # Search Arm B paired comparisons at B=256
    search_runs = results.get("search_looped_arm_b", {})
    if search_runs:
        paired["search_arm_b_256"] = {}
        ref_search = {
            "lean_extended_105": {
                "grpo_10m_arm_b": outcomes_at_budget(e15b["search_lean_105"]["grpo_10m_v2"]["arm_b_ban_escalation"]["problem_outcomes"], 256),
                "grpo_28m_arm_b": outcomes_at_budget(e15b["search_lean_105"]["grpo_28m_v2"]["arm_b_ban_escalation"]["problem_outcomes"], 256),
            },
            "track_a_ood_180": {
                "grpo_10m_arm_b": outcomes_at_budget(e14b["search_benchmarks"]["track_a_ood_180"]["arm_b_ban_escalation"]["problem_outcomes"], 256),
                "grpo_28m_arm_b": outcomes_at_budget(e15["search_28m"]["track_a_ood_180"]["arm_b_ban_escalation"]["problem_outcomes"], 256),
            },
            "souper_52": {
                "grpo_10m_arm_b": outcomes_at_budget(e14b["search_benchmarks"]["souper_52"]["arm_b_ban_escalation"]["problem_outcomes"], 256),
                "grpo_28m_arm_b": outcomes_at_budget(e15["search_28m"]["souper_52"]["arm_b_ban_escalation"]["problem_outcomes"], 256),
            },
        }
        for run_key, rep in search_runs.items():
            sname = run_key.split("__", 1)[0]
            o_l = outcomes_at_budget(rep["problem_outcomes"], 256)
            paired["search_arm_b_256"][run_key] = {}
            for rname, o_r in ref_search.get(sname, {}).items():
                paired["search_arm_b_256"][run_key][rname] = compare_outcomes_paired(
                    o_l, o_r, label_a=run_key, label_b=rname
                )

    results["paired_comparisons"] = paired
    save_json(OUT_JSON, results)


def main() -> None:
    p = argparse.ArgumentParser(description="Experiment 18: ~10.7M Looped Recurrent-Depth Transformer")
    p.add_argument("--bench-kv", action="store_true", help="Run GPU KV-cache & activation-checkpointing preflight")
    p.add_argument("--eval-sft", type=str, default=None, help="Evaluate SFT looped checkpoint across R in {2,4,6,8} & adaptive")
    p.add_argument("--eval-grpo", type=str, default=None, help="Evaluate GRPO looped checkpoint across full matrix + Deep k_fail=4")
    p.add_argument("--eval-search", type=str, default=None, help="Evaluate Looped Arm B search (B in {16,64,256})")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    results = load_json(OUT_JSON)
    if args.bench_kv:
        run_kv_and_train_preflight(results, device_str=args.device)
    if args.eval_sft:
        # Full benchmark matrix at canonical R=4
        _run_greedy_suite_bundle(
            results,
            section_key="sft_looped_10m",
            ckpt_path=args.eval_sft,
            suite_names=[
                "spec_track_a",
                "spec_lean",
                "track_a_id_500",
                "track_a_r1_140",
                "track_a_ood_180",
                "souper_52",
                "track_b_id_500",
                "track_b_ood_180",
                "lean_extended_105",
            ],
            num_loops_clean=4,
            device_str=args.device,
            seed=args.seed,
        )
        # Depth sweep R in {2, 6, 8} + adaptive R=2->6, R=2->8 + shared_last check on Lean 105 & Track-A OOD 180 & Souper 52
        for r_c, r_p, kv_m in (
            (2, None, "per_loop"),
            (6, None, "per_loop"),
            (8, None, "per_loop"),
            (2, 6, "per_loop"),
            (2, 8, "per_loop"),
            (4, None, "shared_last"),
        ):
            _run_greedy_suite_bundle(
                results,
                section_key="sft_looped_10m",
                ckpt_path=args.eval_sft,
                suite_names=["lean_extended_105", "track_a_ood_180", "souper_52"],
                num_loops_clean=r_c,
                num_loops_post_ban=r_p,
                kv_cache_mode=kv_m,
                device_str=args.device,
                seed=args.seed,
            )
        compute_exp18_paired_tables(results)
    if args.eval_grpo:
        _run_greedy_suite_bundle(
            results,
            section_key="grpo_looped_10m",
            ckpt_path=args.eval_grpo,
            suite_names=[
                "spec_track_a",
                "spec_lean",
                "track_a_id_500",
                "track_a_r1_140",
                "track_a_ood_180",
                "souper_52",
                "track_b_id_500",
                "track_b_ood_180",
                "lean_extended_105",
                "deep_k4_200",
            ],
            num_loops_clean=4,
            device_str=args.device,
            seed=args.seed,
        )
        for r_c, r_p, kv_m in (
            (2, None, "per_loop"),
            (6, None, "per_loop"),
            (8, None, "per_loop"),
            (2, 6, "per_loop"),
            (2, 8, "per_loop"),
            (4, None, "shared_last"),
        ):
            _run_greedy_suite_bundle(
                results,
                section_key="grpo_looped_10m",
                ckpt_path=args.eval_grpo,
                suite_names=["lean_extended_105", "track_a_ood_180", "souper_52"],
                num_loops_clean=r_c,
                num_loops_post_ban=r_p,
                kv_cache_mode=kv_m,
                device_str=args.device,
                seed=args.seed,
            )
        compute_exp18_paired_tables(results)
    if args.eval_search:
        run_looped_search_eval(results, ckpt_path=args.eval_search, device_str=args.device, seed=args.seed)
        compute_exp18_paired_tables(results)


if __name__ == "__main__":
    main()
