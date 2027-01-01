#!/usr/bin/env python3
"""Self-contained resumable TraceTT benchmark runner for external local/API LLMs.

Evaluates any OpenAI-compatible (`/v1/chat/completions`) or Ollama (`/api/chat`) model
in a strict 1-command-per-turn interactive loop against the live TraceTT Rust (Track A)
and Lean 4 MetaM (Track B) verification kernels, with per-problem incremental JSON
checkpointing.

See `docs/EXTERNAL_LLM_BENCHMARK_GUIDE.md` for full setup and usage examples.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from tracett_lm.baselines.llm_harness import (
    OllamaChatClient,
    OpenAICompatChatClient,
    discover_external_models,
    evaluate_llm_suite,
)
from tracett_lm.eval.benchmarks.lean_transfer import LEAN_EXTENDED_TRANSFER_BENCHMARK
from tracett_lm.eval.benchmarks.souper import SOUPER_TRANSFER_BENCHMARK
from tracett_lm.eval.benchmarks.souper_520 import build_llvm_souper_520_benchmark
from tracett_lm.eval.benchmarks.spec import SPEC_WORKED_EXAMPLES
from tracett_lm.eval.metrics import load_json, save_json


ALL_SUITES = ("spec9", "souper52", "lean105", "ablation40", "souper520_hard60")


def stratified_slice(problems: list[dict[str, Any]], per_family: int) -> list[dict[str, Any]]:
    by_fam: dict[str, list[dict[str, Any]]] = {}
    for p in problems:
        by_fam.setdefault(p["family"], []).append(p)
    out: list[dict[str, Any]] = []
    for fam in sorted(by_fam.keys()):
        out.extend(by_fam[fam][:per_family])
    return out


def make_client(args: argparse.Namespace) -> Any:
    api_mode = str(args.api).strip().lower()
    base_url = str(args.base_url).strip()
    if api_mode == "auto":
        api_mode = "ollama" if (":11434" in base_url and not base_url.rstrip("/").endswith("/v1")) else "openai"

    if api_mode == "ollama":
        clean_url = base_url.rstrip("/")
        if clean_url.endswith("/v1"):
            clean_url = clean_url[:-3].rstrip("/")
        return OllamaChatClient(
            model=args.model,
            base_url=clean_url,
            think=args.think,
            temperature=args.temperature,
            num_ctx=args.num_ctx,
            num_predict=args.max_tokens,
            seed=args.seed,
            timeout_s=args.timeout_s,
            keep_alive="15m",
        )

    return OpenAICompatChatClient(
        model=args.model,
        base_url=base_url,
        api_key=args.api_key,
        think=args.think,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        seed=args.seed,
        timeout_s=args.timeout_s,
    )


def run_one_suite(
    results: dict[str, Any],
    out_path: Path,
    client: Any,
    *,
    suite_key: str,
    problems: list[dict[str, Any]],
    backend: str,
    memory_mode: str,
    max_turns: int,
    max_consecutive_empty: int,
) -> dict[str, Any]:
    runs = results.setdefault("runs", {})
    existing = runs.get(suite_key)
    prev_outcomes = existing.get("problem_outcomes", []) if isinstance(existing, dict) else []
    if existing and existing.get("completed") and len(prev_outcomes) >= len(problems):
        print(
            f"[CACHED] {suite_key}: {existing['pass_count']}/{existing['num_problems']} "
            f"({existing['pass_rate']*100:.1f}%) E_TERM={existing['e_term_rate']*100:.1f}%",
            flush=True,
        )
        return existing

    print(
        f"\n>>> Running {suite_key} (n={len(problems)}, backend={backend}, "
        f"mem={memory_mode}, max_turns={max_turns}, resume={len(prev_outcomes)})",
        flush=True,
    )

    def _checkpoint(done_so_far: list[dict[str, Any]]) -> None:
        runs[suite_key] = {
            "arm": suite_key,
            "completed": False,
            "num_problems_done": len(done_so_far),
            "problem_outcomes": done_so_far,
        }
        save_json(out_path, results)

    rep = evaluate_llm_suite(
        client,
        problems,
        arm_name=suite_key,
        backend=backend,
        memory_mode=memory_mode,
        wit_policy="latest_1",
        max_turns=max_turns,
        budgets=(max_turns,),
        existing_outcomes=prev_outcomes,
        on_problem_done=_checkpoint,
        log_every=5,
        max_consecutive_empty=max_consecutive_empty,
    )
    rep["completed"] = True
    runs[suite_key] = rep
    save_json(out_path, results)
    print(
        f"[DONE]   {suite_key}: {rep['pass_count']}/{rep['num_problems']} "
        f"({rep['pass_rate']*100:.1f}%) | E_TERM={rep['e_term_rate']*100:.1f}% | "
        f"avg_prompt_tok={rep['avg_prompt_tokens_per_problem']:.0f} | "
        f"elapsed={rep['elapsed_s']:.1f}s",
        flush=True,
    )
    return rep


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Run TraceTT benchmarks against an external local/API LLM.")
    ap.add_argument("--api", choices=["auto", "openai", "ollama"], default="openai")
    ap.add_argument(
        "--base-url",
        required=True,
        help="e.g. http://127.0.0.1:8080/v1 or http://127.0.0.1:11434",
    )
    ap.add_argument("--list-models", action="store_true", help="Discover and print available models at --base-url, then exit.")
    ap.add_argument("--model", default="", help="Exact model ID served by your endpoint (required unless --list-models)")
    ap.add_argument("--api-key", default="local")
    ap.add_argument("--out", default="", help="Output JSON path (resumable; required unless --list-models)")
    ap.add_argument(
        "--suites",
        default="spec9,souper52,lean105,ablation40",
        help=f"Comma-separated subset of: {','.join(ALL_SUITES)}",
    )
    ap.add_argument("--think", action="store_true", help="Enable thinking mode (raise --max-tokens to 2048+)")
    ap.add_argument(
        "--max-tokens",
        type=int,
        default=256,
        help="Max completion tokens per turn (use 2048-4096 if thinking)",
    )
    ap.add_argument("--num-ctx", type=int, default=8192, help="Ollama context window")
    ap.add_argument("--max-turns", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--timeout-s", type=float, default=240.0)
    ap.add_argument("--max-consecutive-empty", type=int, default=3)
    return ap


def main(argv: list[str] | None = None) -> None:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.list_models:
        found = discover_external_models(
            api=args.api,
            base_url=args.base_url,
            api_key=args.api_key,
            timeout_s=min(float(args.timeout_s), 15.0),
        )
        print(f"Discovered {len(found['models'])} model(s) via {found['api']} ({found['base_url']}):")
        for m in found["models"]:
            print(f"  - {m['id']}  ({m['label']})" if m["label"] != m["id"] else f"  - {m['id']}")
        return

    if not args.model:
        ap.error("--model is required (or pass --list-models to discover available model IDs).")
    if not args.out:
        ap.error("--out is required (e.g. --out results_model.json).")

    wanted = [s.strip() for s in args.suites.split(",") if s.strip()]
    unknown = [s for s in wanted if s not in ALL_SUITES]
    if unknown:
        ap.error(f"Unknown suite(s): {', '.join(unknown)}. Valid choices: {', '.join(ALL_SUITES)}")

    out_path = Path(args.out)
    results = load_json(out_path) if out_path.exists() else {}
    results.setdefault(
        "meta",
        {
            "api": args.api,
            "base_url": args.base_url,
            "model": args.model,
            "think": args.think,
            "max_tokens": args.max_tokens,
            "max_turns": args.max_turns,
            "temperature": args.temperature,
            "seed": args.seed,
        },
    )

    client = make_client(args)
    souper_52 = [dict(r) for r in SOUPER_TRANSFER_BENCHMARK]
    lean_105 = [dict(r) for r in LEAN_EXTENDED_TRANSFER_BENCHMARK]

    if "spec9" in wanted:
        spec_a = [dict(r) for r in SPEC_WORKED_EXAMPLES if r.get("backend", "track_a") == "track_a"]
        spec_b = [dict(r) for r in SPEC_WORKED_EXAMPLES if r.get("backend") == "lean"]
        run_one_suite(
            results,
            out_path,
            client,
            suite_key="spec_track_a_4",
            problems=spec_a,
            backend="track_a",
            memory_mode="three_zone",
            max_turns=args.max_turns,
            max_consecutive_empty=args.max_consecutive_empty,
        )
        run_one_suite(
            results,
            out_path,
            client,
            suite_key="spec_track_b_5",
            problems=spec_b,
            backend="lean",
            memory_mode="three_zone",
            max_turns=args.max_turns,
            max_consecutive_empty=args.max_consecutive_empty,
        )

    if "souper52" in wanted:
        run_one_suite(
            results,
            out_path,
            client,
            suite_key="souper_52_3zone",
            problems=souper_52,
            backend="track_a",
            memory_mode="three_zone",
            max_turns=args.max_turns,
            max_consecutive_empty=args.max_consecutive_empty,
        )

    if "lean105" in wanted:
        run_one_suite(
            results,
            out_path,
            client,
            suite_key="lean_105_3zone",
            problems=lean_105,
            backend="lean",
            memory_mode="three_zone",
            max_turns=args.max_turns,
            max_consecutive_empty=args.max_consecutive_empty,
        )

    if "ablation40" in wanted:
        # Exact Exp 17 Phase C split: 20 Souper (4/family) + 20 Lean (stratified)
        souper_20 = stratified_slice(souper_52, 4)[:20]
        lean_20 = stratified_slice(lean_105, 3)[:20]
        run_one_suite(
            results,
            out_path,
            client,
            suite_key="ablation_souper_20_3zone",
            problems=souper_20,
            backend="track_a",
            memory_mode="three_zone",
            max_turns=args.max_turns,
            max_consecutive_empty=args.max_consecutive_empty,
        )
        run_one_suite(
            results,
            out_path,
            client,
            suite_key="ablation_souper_20_flat",
            problems=souper_20,
            backend="track_a",
            memory_mode="flat_cot",
            max_turns=args.max_turns,
            max_consecutive_empty=args.max_consecutive_empty,
        )
        run_one_suite(
            results,
            out_path,
            client,
            suite_key="ablation_lean_20_3zone",
            problems=lean_20,
            backend="lean",
            memory_mode="three_zone",
            max_turns=args.max_turns,
            max_consecutive_empty=args.max_consecutive_empty,
        )
        run_one_suite(
            results,
            out_path,
            client,
            suite_key="ablation_lean_20_flat",
            problems=lean_20,
            backend="lean",
            memory_mode="flat_cot",
            max_turns=args.max_turns,
            max_consecutive_empty=args.max_consecutive_empty,
        )

    if "souper520_hard60" in wanted:
        all_520 = build_llvm_souper_520_benchmark()
        hard_tiers = {"cost_ge3_bithacks_ite", "c_let_dag_sharing", "cross_width_zext_sext_trunc"}
        hard_60 = stratified_slice([r for r in all_520 if r["family"] in hard_tiers], 20)
        run_one_suite(
            results,
            out_path,
            client,
            suite_key="souper520_hard_60_3zone",
            problems=hard_60,
            backend="track_a",
            memory_mode="three_zone",
            max_turns=args.max_turns,
            max_consecutive_empty=args.max_consecutive_empty,
        )

    print(f"\nAll requested suites finished! Results saved to: {out_path}")


if __name__ == "__main__":
    main()
