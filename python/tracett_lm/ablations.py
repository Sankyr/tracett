"""Core Scientific Ablations Suite for TraceTT Milestone 4.

Supports all 4 ablations from PROJECT_HANDOFF Section 6:
  (a) 3-zone BACK/BAN/WIT vs. flat CoT (no Zone-3 truncation / no BACK)
  (b) WIT enabled vs. WIT stripped from FAIL/BAN replies
  (c) Architecture comparison: 12L/256d (~10.0M) vs. 8L/320d (~10.4M)
  (d) Sign-aware rollback GRPO vs. naive rollback GRPO

CLI entrypoint:
  python -m tracett_lm.ablations --checkpoint ... --eval-file ... --ablations 3zone wit ...
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import random
import re
from typing import Any

import torch
import tracett_core

from tracett_lm.grpo import EpisodeRollout, collect_batched_rollouts, train_grpo
from tracett_lm.model import ModelConfig, TraceTTLM
from tracett_lm.sft import load_checkpoint, train_sft


def load_eval_problems(
    eval_jsonl_path: str | Path,
    *,
    family: str | None = None,
    max_problems: int | None = None,
) -> list[dict[str, Any]]:
    problems: list[dict[str, Any]] = []
    with Path(eval_jsonl_path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if family is not None and row.get("family") != family:
                continue
            problems.append(row)
            if max_problems is not None and len(problems) >= max_problems:
                break
    return problems


def summarize_groups(groups: list[list[EpisodeRollout]]) -> dict[str, Any]:
    """Aggregate pass@1, pass@k, E_TERM, BACK recovery, dup BAN, & peak context length."""
    n_probs = len(groups)
    if n_probs == 0:
        return {
            "num_problems": 0,
            "pass@1": 0.0,
            "pass@k": 0.0,
            "e_term_rate": 0.0,
            "back_count": 0,
            "episodes_with_back": 0,
            "back_recovery_rate": 0.0,
            "dup_ban_count": 0,
            "avg_peak_prompt_tokens": 0.0,
            "avg_turns_solved": 0.0,
        }

    pass1_sum = 0.0
    passk_cnt = 0
    total_turns = 0
    total_e_term = 0
    total_back = 0
    back_eps = 0
    back_rec = 0
    dup_bans = 0
    peak_lens: list[int] = []
    solved_turns: list[int] = []

    for g in groups:
        k = max(1, len(g))
        solved = sum(1 for ep in g if ep.succeeded)
        pass1_sum += solved / float(k)
        if solved > 0:
            passk_cnt += 1
        for ep in g:
            total_turns += len(ep.turns)
            total_e_term += ep.e_term_count
            total_back += ep.back_count
            if ep.had_back:
                back_eps += 1
            if ep.recovered_after_back:
                back_rec += 1
            dup_bans += ep.dup_ban_count
            peak_lens.append(ep.peak_prompt_tokens)
            if ep.succeeded:
                solved_turns.append(len(ep.turns))

    return {
        "num_problems": n_probs,
        "pass@1": pass1_sum / float(n_probs),
        "pass@k": passk_cnt / float(n_probs),
        "e_term_rate": total_e_term / float(max(1, total_turns)),
        "back_count": total_back,
        "episodes_with_back": back_eps,
        "back_recovery_rate": back_rec / float(back_eps) if back_eps > 0 else 0.0,
        "dup_ban_count": dup_bans,
        "avg_peak_prompt_tokens": sum(peak_lens) / float(max(1, len(peak_lens))),
        "avg_turns_solved": sum(solved_turns) / float(len(solved_turns)) if solved_turns else 0.0,
    }


def evaluate_policy_batched(
    model: TraceTTLM,
    problems: list[dict[str, Any]],
    *,
    k: int = 1,
    temperature: float = 0.0,
    post_ban_temperature: float | None = None,
    top_p: float = 0.95,
    strip_wit: bool = False,
    flat_cot: bool = False,
    max_turns: int = 16,
    max_cmd_tokens: int = 140,
    batch_problems: int = 8,
    device: str | torch.device = "cuda",
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate a policy across `problems` in GPU/CPU-batched chunks."""
    all_groups: list[list[EpisodeRollout]] = []
    by_family: dict[str, list[list[EpisodeRollout]]] = {}
    for start in range(0, len(problems), batch_problems):
        chunk = problems[start : start + batch_problems]
        groups = collect_batched_rollouts(
            model,
            chunk,
            group_size=k,
            device=device,
            max_turns=max_turns,
            max_cmd_tokens=max_cmd_tokens,
            temperature=temperature,
            post_ban_temperature=post_ban_temperature,
            top_p=top_p,
            use_mask=True,
            strip_wit=strip_wit,
            flat_cot=flat_cot,
            seed=seed + start,
        )
        for p, g in zip(chunk, groups):
            all_groups.append(g)
            by_family.setdefault(p["family"], []).append(g)

    report = summarize_groups(all_groups)
    report["k"] = k
    report["strip_wit"] = strip_wit
    report["flat_cot"] = flat_cot
    report["per_family"] = {fam: summarize_groups(gs) for fam, gs in sorted(by_family.items())}
    return report


# ============================================================================
# Experiment 05: Forced-Recovery Ablation (3-Zone+WIT vs no-WIT vs Flat CoT)
# ============================================================================

_OP_SWAPS: tuple[tuple[str, str], ...] = (
    ("c_op ashr", "c_op lshr"),
    ("c_op lshr", "c_op ashr"),
    ("c_op band", "c_op bor"),
    ("c_op bor", "c_op band"),
    ("c_op add", "c_op sub"),
    ("c_op sub", "c_op add"),
    ("c_op bxor", "c_op bor"),
    ("c_op zext", "c_op sext"),
    ("c_op sext", "c_op zext"),
    ("c_op mul", "c_op add"),
)

_BV_CONST_RE = re.compile(r"\(bv (BV(?:8|16|32|64)) (N\d+|<[0-9A-F]+>)\)")


def _parse_nat_tok(tok: str) -> int:
    if tok.startswith("N"):
        return int(tok[1:])
    return int(tok[1:-1], 16)


def _fmt_nat_tok(n: int) -> str:
    return f"N{n}" if n <= 15 else f"<{n:X}>"


def _generate_candidate_wrong_steps(gold_step_cmd: str) -> list[str]:
    """Produce realistic single-mutation variants of a gold `STEP` command."""
    cands: list[str] = []
    # 1. Semantic operator swaps (e.g., ashr <-> lshr, band <-> bor, add <-> sub)
    for src, dst in _OP_SWAPS:
        if src in gold_step_cmd:
            mutated = gold_step_cmd.replace(src, dst, 1)
            if mutated != gold_step_cmd and mutated not in cands:
                cands.append(mutated)
    # 2. Swap two extract slices (cross_width byte/halfword swap mistakes)
    ext_matches = list(re.finditer(r"\(c_op extract (?:N\d+|<[0-9A-F]+>) (?:N\d+|<[0-9A-F]+>)", gold_step_cmd))
    if len(ext_matches) >= 2:
        a, b = ext_matches[0].group(0), ext_matches[1].group(0)
        if a != b:
            mutated = gold_step_cmd.replace(a, b, 1)
            if mutated not in cands:
                cands.append(mutated)
    # 3. Off-by-1 / bit-flip mutation on a BV constant (shift amount or folded literal)
    bv_widths = {"BV8": 8, "BV16": 16, "BV32": 32, "BV64": 64}
    for m in _BV_CONST_RE.finditer(gold_step_cmd):
        bvt, ntok = m.group(1), m.group(2)
        w = bv_widths[bvt]
        mask = (1 << w) - 1
        val = _parse_nat_tok(ntok)
        for delta in (1, -1, 2):
            nv = (val + delta) & mask
            if nv != val:
                rep = f"(bv {bvt} {_fmt_nat_tok(nv)})"
                mutated = gold_step_cmd[: m.start()] + rep + gold_step_cmd[m.end() :]
                if mutated not in cands:
                    cands.append(mutated)
                    break
    return cands


def build_forced_recovery_problems(
    eval_jsonl_path: str | Path,
    *,
    n_problems: int = 100,
    family_targets: dict[str, int] | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build stratified forced-recovery benchmark items from held-out `eval_problems.jsonl`.

    Each item includes kernel-verified `pre_back_cmds` and `post_back_cmds` prefixes where
    a realistic mutated first attempt triggers `O_FUZZ` (`FAIL E_TEST WIT [...]`, ~50%)
    or `O_SMT` (`FAIL E_CONF WIT [...]`, ~50%).
    """
    if family_targets is None:
        family_targets = {
            "unary_bithack": 40,
            "multi_arg_dag": 25,
            "cross_width": 25,
            "modular_cut": 10,
        }
    all_rows = load_eval_problems(eval_jsonl_path)
    by_fam: dict[str, list[dict[str, Any]]] = {}
    for row in all_rows:
        by_fam.setdefault(row["family"], []).append(row)

    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    fail_mode_idx = 0

    for fam, target_cnt in family_targets.items():
        pool = list(by_fam.get(fam, []))
        got = 0
        for row in pool:
            if got >= target_cnt:
                break
            setup = row["setup_cmds"]
            gold = row["gold_cmds"]

            # Identify target STEP command and TRY command
            if len(gold) >= 3 and gold[0].startswith("STEP @0") and ":= ?1" not in gold[0] and gold[1].startswith("TRY ?0"):
                prefix_before: list[str] = []
                gold_step = gold[0]
                try_cmd = gold[1]
                back_cmd = "BACK @0"
            elif len(gold) >= 4 and gold[0].startswith("STEP @0") and gold[1].startswith("STEP @1") and gold[2].startswith("TRY ?0"):
                prefix_before = [gold[0]]
                gold_step = gold[1]
                try_cmd = gold[2]
                back_cmd = "BACK @1"
            else:
                continue

            wrong_cands = _generate_candidate_wrong_steps(gold_step)
            rng.shuffle(wrong_cands)
            prefer_smt = (fail_mode_idx % 2) == 1

            chosen = None
            for w_step in wrong_cands:
                # Verify against real tracett_core.Session
                for use_smt in ([True, False] if prefer_smt else [False, True]):
                    fail_cmd = "CALL ?1 := O_SMT" if use_smt else "CALL _ := O_FUZZ ?1"
                    expected_err = "FAIL E_CONF" if use_smt else "FAIL E_TEST"
                    sess = tracett_core.Session()
                    ok = True
                    for c in setup + prefix_before + [w_step, try_cmd]:
                        if sess.step_str(c).startswith("FAIL"):
                            ok = False
                            break
                    if not ok:
                        continue
                    rep = sess.step_str(fail_cmd)
                    if rep.startswith(expected_err) and "WIT [" in rep:
                        ban_rep = sess.step_str(back_cmd)
                        if ban_rep.startswith("BAN") and "WIT [" in ban_rep:
                            chosen = {
                                "id": row["id"],
                                "family": fam,
                                "setup_cmds": setup,
                                "wrong_step_cmd": w_step,
                                "gold_step_cmd": gold_step,
                                "back_cmd": back_cmd,
                                "fail_kind": "E_CONF" if use_smt else "E_TEST",
                                "pre_back_cmds": prefix_before + [w_step, try_cmd, fail_cmd],
                                "post_back_cmds": prefix_before + [w_step, try_cmd, fail_cmd, back_cmd],
                            }
                            break
                if chosen is not None:
                    break

            if chosen is not None:
                items.append(chosen)
                fail_mode_idx += 1
                got += 1

    return items[:n_problems]


def evaluate_forced_recovery_condition(
    model: TraceTTLM,
    items: list[dict[str, Any]],
    *,
    entry: str,  # "post_back" | "pre_back"
    condition: str,  # "three_zone_wit" | "three_zone_no_wit" | "flat_cot"
    k: int = 1,
    temperature: float = 0.0,
    top_p: float = 0.95,
    max_turns: int = 14,
    batch_problems: int = 10,
    device: str | torch.device = "cuda",
    seed: int = 42,
) -> dict[str, Any]:
    """Run one (entry × condition) arm of Experiment 05 Forced-Recovery Ablation."""
    assert entry in ("post_back", "pre_back")
    assert condition in ("three_zone_wit", "three_zone_no_wit", "flat_cot")

    strip_wit = condition == "three_zone_no_wit"
    flat_cot = condition == "flat_cot"
    prefix_key = "post_back_cmds" if entry == "post_back" else "pre_back_cmds"

    probs = [
        {
            "id": it["id"],
            "family": it["family"],
            "setup_cmds": it["setup_cmds"],
            "forced_prefix_cmds": it[prefix_key],
        }
        for it in items
    ]

    all_groups: list[list[EpisodeRollout]] = []
    by_family: dict[str, list[list[EpisodeRollout]]] = {}
    reproposed_wrong_eps = 0
    emitted_back_eps = 0
    total_eps = 0

    for start in range(0, len(probs), batch_problems):
        chunk_p = probs[start : start + batch_problems]
        chunk_it = items[start : start + batch_problems]
        groups = collect_batched_rollouts(
            model,
            chunk_p,
            group_size=k,
            device=device,
            max_turns=max_turns,
            max_cmd_tokens=140,
            temperature=temperature,
            top_p=top_p,
            use_mask=True,
            strip_wit=strip_wit,
            flat_cot=flat_cot,
            allow_back_in_flat=True,
            seed=seed + start,
        )
        for it, g in zip(chunk_it, groups):
            all_groups.append(g)
            by_family.setdefault(it["family"], []).append(g)
            wrong_norm = tracett_core.py_detokenize(
                list(tracett_core.py_tokenize(it["wrong_step_cmd"]))
            ).strip()
            for ep in g:
                total_eps += 1
                if ep.had_back:
                    emitted_back_eps += 1
                reproposed = False
                for turn in ep.turns:
                    cmd_txt = tracett_core.py_detokenize(turn.cmd_tokens).strip()
                    if cmd_txt == wrong_norm:
                        reproposed = True
                        break
                if reproposed:
                    reproposed_wrong_eps += 1

    report = summarize_groups(all_groups)
    report["entry"] = entry
    report["condition"] = condition
    report["k"] = k
    report["temperature"] = temperature
    report["total_episodes"] = total_eps
    report["reproposed_wrong_rate"] = reproposed_wrong_eps / float(max(1, total_eps))
    report["reproposed_wrong_eps"] = reproposed_wrong_eps
    report["emitted_back_rate"] = emitted_back_eps / float(max(1, total_eps))
    report["per_family"] = {fam: summarize_groups(gs) for fam, gs in sorted(by_family.items())}
    return report


def run_ablation_3zone_vs_flat(
    model: TraceTTLM,
    problems: list[dict[str, Any]],
    *,
    k: int = 4,
    temperature: float = 0.6,
    device: str | torch.device = "cuda",
    seed: int = 42,
) -> dict[str, Any]:
    """Ablation (a): 3-zone BACK/BAN/WIT vs. flat chronological CoT (no BACK)."""
    res_3zone = evaluate_policy_batched(
        model, problems, k=k, temperature=temperature, flat_cot=False, device=device, seed=seed
    )
    res_flat = evaluate_policy_batched(
        model, problems, k=k, temperature=temperature, flat_cot=True, device=device, seed=seed
    )
    return {"three_zone": res_3zone, "flat_cot": res_flat}


def run_ablation_wit(
    model: TraceTTLM,
    problems: list[dict[str, Any]],
    *,
    k: int = 4,
    temperature: float = 0.6,
    device: str | torch.device = "cuda",
    seed: int = 42,
) -> dict[str, Any]:
    """Ablation (b): Counterexample WIT enabled vs. WIT stripped."""
    res_wit = evaluate_policy_batched(
        model, problems, k=k, temperature=temperature, strip_wit=False, device=device, seed=seed
    )
    res_no_wit = evaluate_policy_batched(
        model, problems, k=k, temperature=temperature, strip_wit=True, device=device, seed=seed
    )
    return {"wit_enabled": res_wit, "wit_stripped": res_no_wit}


def run_ablation_arch(
    data_dir: str | Path,
    out_dir: str | Path,
    *,
    max_steps: int = 100,
    batch_size: int = 8,
    grad_accum: int = 2,
    block_size: int = 512,
    device: str | torch.device = "cuda",
    use_compile: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Ablation (c): 12L/d_model=256 (~10.0M) vs. 8L/d_model=320 (~10.4M) SFT comparison."""
    from torch.utils.data import DataLoader
    from tracett_lm.sft import PackedSegmentDataset

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    train_ds = PackedSegmentDataset(Path(data_dir) / "train.pt", block_size=block_size)
    val_ds = PackedSegmentDataset(Path(data_dir) / "val.pt", block_size=block_size)

    results: dict[str, Any] = {}
    for preset in ("12l_256d", "8l_320d"):
        torch.manual_seed(seed)
        cfg = ModelConfig.preset(preset)
        model = TraceTTLM(cfg)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False)
        ckpt = out_path / f"ablation_{preset}.pt"
        summary = train_sft(
            model,
            train_loader,
            val_loader,
            epochs=max(1, (max_steps * grad_accum) // max(1, len(train_loader)) + 2),
            grad_accum_steps=grad_accum,
            warmup_steps=max(5, max_steps // 10),
            eval_interval=max(10, max_steps // 2),
            log_interval=max(10, max_steps // 4),
            max_steps=max_steps,
            checkpoint_path=ckpt,
            device=str(device),
            use_compile=use_compile,
        )
        results[preset] = {
            "params": model.count_parameters(),
            **summary,
        }
    return results


def run_ablation_grpo_sign_vs_naive(
    sft_checkpoint: str | Path,
    eval_problems: list[dict[str, Any]],
    out_dir: str | Path,
    *,
    grpo_steps: int = 20,
    problems_per_step: int = 4,
    group_size: int = 4,
    lr: float = 3e-5,
    kl_beta: float = 0.02,
    eval_k: int = 4,
    eval_temp: float = 0.6,
    eval_exclude_jsonl: str | Path | None = None,
    device: str | torch.device = "cuda",
    seed: int = 42,
) -> dict[str, Any]:
    """Ablation (d): Sign-aware rollback GRPO vs. Naive rollback GRPO from the exact same SFT init."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    base_model, _ = load_checkpoint(sft_checkpoint, device=device)

    baseline_eval = evaluate_policy_batched(
        base_model, eval_problems, k=eval_k, temperature=eval_temp, device=device, seed=seed
    )
    results: dict[str, Any] = {"sft_baseline": baseline_eval}

    for mode in ("sign_aware", "naive"):
        policy = copy.deepcopy(base_model).to(device)
        ckpt = out_path / f"grpo_{mode}.pt"
        train_res = train_grpo(
            policy,
            num_steps=grpo_steps,
            problems_per_step=problems_per_step,
            group_size=group_size,
            lr=lr,
            kl_beta=kl_beta,
            rollback_mode=mode,
            eval_exclude_jsonl=eval_exclude_jsonl,
            checkpoint_out=ckpt,
            device=device,
            seed=seed,
        )
        eval_res = evaluate_policy_batched(
            policy, eval_problems, k=eval_k, temperature=eval_temp, device=device, seed=seed
        )
        results[mode] = {
            "train": {k: v for k, v in train_res.items() if k != "history"},
            "eval": eval_res,
        }
    return results


def main() -> None:
    p = argparse.ArgumentParser(description="Run TraceTT Milestone 4 Scientific Ablations")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--eval-file", type=str, required=True)
    p.add_argument(
        "--ablations",
        nargs="+",
        default=["3zone", "wit"],
        choices=["3zone", "wit", "grpo_sign", "arch"],
    )
    p.add_argument("--family", type=str, default=None)
    p.add_argument("--max-problems", type=int, default=32)
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--grpo-steps", type=int, default=20)
    p.add_argument("--data-dir", type=str, default="data/sft_v1")
    p.add_argument("--arch-steps", type=int, default=100)
    p.add_argument("--out-dir", type=str, default="checkpoints/ablations")
    p.add_argument("--out-json", type=str, default=None)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    problems = load_eval_problems(args.eval_file, family=args.family, max_problems=args.max_problems)
    model, _ = load_checkpoint(args.checkpoint, device=args.device)
    report: dict[str, Any] = {}

    if "3zone" in args.ablations:
        report["3zone_vs_flat"] = run_ablation_3zone_vs_flat(
            model, problems, k=args.k, temperature=args.temperature, device=args.device, seed=args.seed
        )
    if "wit" in args.ablations:
        report["wit_enabled_vs_stripped"] = run_ablation_wit(
            model, problems, k=args.k, temperature=args.temperature, device=args.device, seed=args.seed
        )
    if "grpo_sign" in args.ablations:
        report["grpo_sign_aware_vs_naive"] = run_ablation_grpo_sign_vs_naive(
            args.checkpoint,
            problems,
            args.out_dir,
            grpo_steps=args.grpo_steps,
            eval_k=args.k,
            eval_temp=args.temperature,
            eval_exclude_jsonl=args.eval_file,
            device=args.device,
            seed=args.seed,
        )
    if "arch" in args.ablations:
        report["arch_12l_vs_8l"] = run_ablation_arch(
            args.data_dir,
            args.out_dir,
            max_steps=args.arch_steps,
            device=args.device,
            seed=args.seed,
        )

    text = json.dumps(report, indent=2)
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
