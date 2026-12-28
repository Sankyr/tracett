"""Interactive 3-Zone Rollout Solver & Benchmark Evaluator for TraceTT-LM.

Implements:
- ``solve_problem``: runs an interactive ``tracett_core.Session`` rollout using
  KV-cached incremental decoding with optional LL(2) + scope/arity logit masking.
- ``evaluate_benchmark``: evaluates a checkpoint/model on a JSONL benchmark file,
  reporting ``pass@1``, ``pass@k``, ``e_term_rate``, ``back_count``,
  ``back_recovery_rate``, ``avg_turns_solved``, and per-family breakdowns.
- CLI entrypoint: ``python -m tracett_lm.eval_bench ...``.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import tracett_core

from tracett_lm.model import TraceTTLM
from tracett_lm.sft import load_checkpoint

# Frozen TraceTT v11 token IDs (see crates/tracett-core/src/vocab.rs)
PAD_ID: int = 0
BOS_ID: int = 1
EOS_ID: int = 2
Z2_ID: int = 3
Z3_ID: int = 4
NEWLINE_ID: int = 14
FOCUS_ID: int = 16
BACK_ID: int = 26
QED_ID: int = 27
FAIL_ID: int = 31
BAN_ID: int = 33
E_TERM_ID: int = 36


def _sample_next_token(
    logits: torch.Tensor,
    *,
    mask: list[bool] | None,
    temperature: float,
    top_p: float,
    generator: torch.Generator,
) -> int:
    """Apply optional boolean logit mask and decode one token (greedy or top-p)."""
    work = logits.float()
    if mask is not None:
        mask_t = torch.tensor(mask, dtype=torch.bool, device=work.device)
        work = work.masked_fill(~mask_t, float("-inf"))

    if temperature <= 0.0:
        return int(torch.argmax(work).item())

    scaled = work / float(temperature)
    probs = F.softmax(scaled, dim=-1)

    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_indices = torch.sort(probs, descending=True)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        keep = (cum_probs - sorted_probs) < top_p
        keep[0] = True  # always retain at least the highest-probability valid token
        filtered = sorted_probs.masked_fill(~keep, 0.0)
        denom = filtered.sum()
        if float(denom.item()) > 0.0:
            filtered = filtered / denom
        sampled_pos = int(torch.multinomial(filtered, num_samples=1, generator=generator).item())
        return int(sorted_indices[sampled_pos].item())

    return int(torch.multinomial(probs, num_samples=1, generator=generator).item())


@torch.inference_mode()
def solve_problem(
    model: TraceTTLM,
    setup_cmds: list[str],
    *,
    device: str | torch.device = "cpu",
    max_turns: int = 32,
    max_cmd_tokens: int = 160,
    temperature: float = 0.0,
    top_p: float = 1.0,
    use_mask: bool = True,
    seed: int = 0,
    smt_timeout_ms: int = 5000,
    backend: str = "track_a",
    wit_policy: str = "all",
) -> dict[str, Any]:
    """Run one interactive 3-zone rollout against ``tracett_core.Session``.

    Args:
        model: ``TraceTTLM`` instance (already on ``device`` or moved cleanly).
        setup_cmds: Initial ``LEARN`` / ``GOAL`` setup commands to replay.
        device: Inference device (``"cpu"`` or ``"cuda"``).
        max_turns: Maximum solver turns after setup commands.
        max_cmd_tokens: Maximum tokens per generated command (excluding ``\\n``).
        temperature: Sampling temperature (``0.0`` = greedy argmax).
        top_p: Nucleus sampling probability threshold (used when ``temperature > 0``).
        use_mask: Whether to apply ``session.logit_mask(cmd_prefix)`` at each step.
        seed: Random seed for sampling reproducibility.
        smt_timeout_ms: Per-call Z3 timeout passed to ``tracett_core.Session``.

    Returns:
        Episode summary dict with keys: ``succeeded``, ``turns``, ``had_fail``,
        ``had_back``, ``back_count``, ``recovered_after_back``, ``e_term_count``,
        ``terminated``, ``tracked_axiom_count``, ``final_snapshot``.
    """
    device_obj = torch.device(device)
    device_type = "cuda" if device_obj.type == "cuda" else "cpu"
    use_amp = device_type == "cuda"
    amp_dtype = torch.float16 if use_amp else torch.float32

    raw_model: TraceTTLM = getattr(model, "_orig_mod", model)
    was_training = raw_model.training
    raw_model.eval()

    max_seq_len = int(raw_model.config.max_seq_len)
    gen = torch.Generator(device=device_obj)
    gen.manual_seed(int(seed))

    session = tracett_core.Session(
        max_turns=max(128, max_turns + len(setup_cmds) + 4),
        smt_timeout_ms=smt_timeout_ms,
        backend=backend,
        wit_policy=wit_policy,
    )
    for cmd in setup_cmds:
        reply = session.step_str(cmd)
        if reply.startswith("FAIL"):
            raise ValueError(f"Setup command failed: {cmd!r} -> {reply!r}")

    turns = 0
    had_fail = False
    had_back = False
    back_count = 0
    e_term_count = 0

    try:
        while not session.terminated and turns < max_turns:
            prompt_ids = list(session.snapshot_tokens())
            zone3_empty = bool(prompt_ids and prompt_ids[-1] == Z3_ID)

            # Ensure prompt + generated command fits inside model's RoPE max_seq_len
            if max_seq_len <= 1:
                raise ValueError(f"Model max_seq_len must be >= 2, got {max_seq_len}")
            max_prompt_len = max(1, max_seq_len - min(max_cmd_tokens, max_seq_len - 1))
            if len(prompt_ids) > max_prompt_len:
                if max_prompt_len >= 2:
                    prompt_ids = [BOS_ID] + prompt_ids[-(max_prompt_len - 1) :]
                else:
                    prompt_ids = prompt_ids[-1:]

            step_budget = min(max_cmd_tokens, max_seq_len - len(prompt_ids))

            prompt_t = torch.tensor([prompt_ids], dtype=torch.long, device=device_obj)
            with torch.amp.autocast(device_type=device_type, dtype=amp_dtype, enabled=use_amp):
                logits, kv_cache = raw_model(prompt_t, use_cache=True)
            next_logits = logits[0, -1, :].float()

            cmd_prefix: list[int] = []
            for step_idx in range(step_budget):
                mask: list[bool] | None = None
                if use_mask:
                    mask = session.logit_mask(cmd_prefix)
                    if not cmd_prefix:
                        # Avoid dead-end FOCUS when no untouched sibling exists
                        if mask[FOCUS_ID] and not any(session.logit_mask([FOCUS_ID])):
                            mask[FOCUS_ID] = False
                        # Avoid impossible BACK when Zone 3 is completely empty
                        if mask[BACK_ID] and zone3_empty:
                            mask[BACK_ID] = False
                    if not any(mask):
                        break
                    # On the final allowed token, close the command if newline is valid
                    if step_idx == step_budget - 1 and mask[NEWLINE_ID]:
                        break

                next_tok = _sample_next_token(
                    next_logits,
                    mask=mask,
                    temperature=temperature,
                    top_p=top_p,
                    generator=gen,
                )
                if next_tok == NEWLINE_ID:
                    break

                cmd_prefix.append(next_tok)
                if step_idx + 1 < step_budget:
                    tok_t = torch.tensor([[next_tok]], dtype=torch.long, device=device_obj)
                    with torch.amp.autocast(
                        device_type=device_type, dtype=amp_dtype, enabled=use_amp
                    ):
                        step_logits, kv_cache = raw_model(
                            tok_t, kv_cache=kv_cache, use_cache=True
                        )
                    next_logits = step_logits[0, -1, :].float()

            is_back_cmd = bool(cmd_prefix and cmd_prefix[0] == BACK_ID)
            rep_toks, rep_text = session.step_tokens(cmd_prefix)
            turns += 1

            rep_list = list(rep_toks)
            if rep_list and rep_list[0] == FAIL_ID:
                had_fail = True
                if len(rep_list) >= 2 and rep_list[1] == E_TERM_ID:
                    e_term_count += 1
            elif is_back_cmd and rep_list and rep_list[0] == BAN_ID:
                had_back = True
                back_count += 1
            elif rep_text.startswith("FAIL E_TERM"):
                had_fail = True
                e_term_count += 1
    finally:
        raw_model.train(was_training)

    succeeded = bool(session.succeeded)
    return {
        "succeeded": succeeded,
        "turns": turns,
        "had_fail": had_fail,
        "had_back": had_back,
        "back_count": back_count,
        "recovered_after_back": bool(succeeded and had_back),
        "e_term_count": e_term_count,
        "terminated": bool(session.terminated),
        "tracked_axiom_count": int(session.tracked_axiom_count),
        "final_snapshot": session.snapshot_text(),
    }


def _aggregate_family_metrics(
    problem_results: list[list[dict[str, Any]]],
) -> dict[str, Any]:
    """Compute pass@1, pass@k, E_TERM rate, BACK recovery rate, and solved turns."""
    num_problems = len(problem_results)
    if num_problems == 0:
        return {
            "num_problems": 0,
            "pass@1": 0.0,
            "pass@k": 0.0,
            "e_term_rate": 0.0,
            "back_count": 0,
            "episodes_with_back": 0,
            "back_recovery_rate": 0.0,
            "avg_turns_solved": 0.0,
            "total_turns": 0,
            "total_e_term": 0,
        }

    pass1_sum = 0.0
    passk_count = 0
    total_turns = 0
    total_e_term = 0
    total_back_count = 0
    episodes_with_back = 0
    recovered_after_back = 0
    solved_turns: list[int] = []

    for attempts in problem_results:
        k = max(1, len(attempts))
        solved_in_prob = sum(1 for r in attempts if r["succeeded"])
        pass1_sum += solved_in_prob / float(k)
        if solved_in_prob > 0:
            passk_count += 1

        for r in attempts:
            total_turns += int(r["turns"])
            total_e_term += int(r["e_term_count"])
            total_back_count += int(r.get("back_count", 1 if r["had_back"] else 0))
            if r["had_back"]:
                episodes_with_back += 1
            if r["recovered_after_back"]:
                recovered_after_back += 1
            if r["succeeded"]:
                solved_turns.append(int(r["turns"]))

    return {
        "num_problems": num_problems,
        "pass@1": pass1_sum / float(num_problems),
        "pass@k": passk_count / float(num_problems),
        "e_term_rate": total_e_term / float(max(1, total_turns)),
        "back_count": total_back_count,
        "episodes_with_back": episodes_with_back,
        "back_recovery_rate": (
            recovered_after_back / float(episodes_with_back) if episodes_with_back > 0 else 0.0
        ),
        "avg_turns_solved": (
            sum(solved_turns) / float(len(solved_turns)) if solved_turns else 0.0
        ),
        "total_turns": total_turns,
        "total_e_term": total_e_term,
    }


def evaluate_benchmark(
    model: TraceTTLM,
    eval_jsonl_path: str | Path,
    *,
    device: str | torch.device = "cpu",
    k: int = 1,
    temperature: float = 0.0,
    top_p: float = 0.95,
    use_mask: bool = True,
    max_problems: int | None = None,
    max_turns: int = 32,
    max_cmd_tokens: int = 160,
    seed: int = 42,
    smt_timeout_ms: int = 5000,
) -> dict[str, Any]:
    """Evaluate ``model`` across problems in an ``eval_problems.jsonl`` file."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")

    problems: list[dict[str, Any]] = []
    with Path(eval_jsonl_path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            problems.append(json.loads(line))

    if max_problems is not None:
        problems = problems[: int(max_problems)]

    all_problem_results: list[list[dict[str, Any]]] = []
    by_family: dict[str, list[list[dict[str, Any]]]] = defaultdict(list)

    for prob_idx, prob in enumerate(problems):
        setup_cmds: list[str] = list(prob["setup_cmds"])
        family = str(prob.get("family", "unknown"))

        attempts: list[dict[str, Any]] = []
        for attempt_idx in range(k):
            attempt_seed = int(seed) + prob_idx * 1009 + attempt_idx
            res = solve_problem(
                model,
                setup_cmds,
                device=device,
                max_turns=max_turns,
                max_cmd_tokens=max_cmd_tokens,
                temperature=temperature,
                top_p=top_p,
                use_mask=use_mask,
                seed=attempt_seed,
                smt_timeout_ms=smt_timeout_ms,
            )
            attempts.append(res)

        all_problem_results.append(attempts)
        by_family[family].append(attempts)

    overall = _aggregate_family_metrics(all_problem_results)
    overall["k"] = int(k)
    overall["per_family"] = {
        fam: _aggregate_family_metrics(fam_res) for fam, fam_res in sorted(by_family.items())
    }
    return overall


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a TraceTT-LM checkpoint on BV benchmarks")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to saved .pt checkpoint")
    parser.add_argument("--eval-file", type=Path, required=True, help="Path to eval_problems.jsonl")
    parser.add_argument("--k", type=int, default=1, help="Number of attempts per problem (pass@k)")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--no-mask", action="store_true", help="Disable LL(2) + scope logit mask")
    parser.add_argument("--max-problems", type=int, default=None)
    parser.add_argument("--max-turns", type=int, default=32)
    parser.add_argument("--max-cmd-tokens", type=int, default=160)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smt-timeout-ms", type=int, default=5000)
    parser.add_argument("--out-json", type=Path, default=None, help="Optional JSON report output path")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    model, ckpt = load_checkpoint(args.checkpoint, device=args.device)
    print(
        f"Loaded checkpoint {args.checkpoint} (step={ckpt.get('step')}, "
        f"val_ppl={ckpt.get('val_ppl')}, params={model.count_parameters():,})",
        flush=True,
    )

    metrics = evaluate_benchmark(
        model,
        args.eval_file,
        device=args.device,
        k=args.k,
        temperature=args.temperature,
        top_p=args.top_p,
        use_mask=not args.no_mask,
        max_problems=args.max_problems,
        max_turns=args.max_turns,
        max_cmd_tokens=args.max_cmd_tokens,
        seed=args.seed,
        smt_timeout_ms=args.smt_timeout_ms,
    )

    print(json.dumps(metrics, indent=2), flush=True)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
