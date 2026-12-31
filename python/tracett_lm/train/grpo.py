"""Stage-2 Sign-Aware Rollback GRPO update engine & CLI (`python -m tracett_lm.train.grpo`)."""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import torch
import torch.nn.functional as F

from tracett_lm.model import ModelConfig, TraceTTLM
from tracett_lm.model.checkpoint import load_checkpoint
from tracett_lm.tokens import PAD_ID
from tracett_lm.train.curricula import (
    AZRCurriculum,
    GradualOODCurriculum,
    JointABGradualOODCurriculum,
    RUNG1_TEMPLATES,
    RUNG2_TEMPLATES,
    RUNG3_TEMPLATES,
    TB_RUNG1_TEMPLATES,
    TB_RUNG2_TEMPLATES,
    TB_RUNG3_TEMPLATES,
    TrackBGradualOODCurriculum,
    _build_forced_failure_prefix,
    sample_rung1_problem,
    sample_rung2_problem,
    sample_rung3_problem,
    sample_tb_rung1_problem,
    sample_tb_rung2_problem,
    sample_tb_rung3_problem,
)
from tracett_lm.train.rollouts import (
    ActionRole,
    EpisodeRollout,
    TurnRecord,
    _EpisodeTracker,
    _pack_bool_mask,
    _sample_from_masked_logits,
    _unpack_bool_mask,
    collect_batched_rollouts,
    compute_episode_reward,
    compute_turn_weight,
)


def compute_turn_policy_logprobs(
    model: TraceTTLM,
    turn: TurnRecord,
    *,
    device: torch.device,
    temperature: float | None = None,
    amp_dtype: torch.dtype,
    use_amp: bool,
    return_entropy: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Compute exact on-policy per-token log-probabilities (and optional entropy) for `turn.cmd_tokens`.

    When `temperature` is `None`, uses `turn.temperature` (exact per-turn sampling temperature).
    """
    eff_temp = turn.temperature if temperature is None else float(temperature)
    seq = turn.prompt_tokens + turn.cmd_tokens
    max_seq_len = int(getattr(model, "_orig_mod", model).config.max_seq_len)
    cmd_len = len(turn.cmd_tokens)
    if len(seq) > max_seq_len + 1:
        seq = [BOS_ID] + seq[-(max_seq_len):]
    inp = torch.tensor([seq[:-1]], dtype=torch.long, device=device)
    tgt = torch.tensor(seq[-cmd_len:], dtype=torch.long, device=device)

    device_type = "cuda" if device.type == "cuda" else "cpu"
    with torch.amp.autocast(device_type=device_type, dtype=amp_dtype, enabled=use_amp):
        logits = model(inp)
    cmd_logits = logits[0, -cmd_len:, :].float()  # (cmd_len, 256)

    # Apply the exact sampling logit masks so ratio = exp(new_lp - old_lp) is 100% on-policy!
    masked_logits = cmd_logits.clone()
    for t_idx, packed in enumerate(turn.packed_masks[:cmd_len]):
        if packed is not None:
            m = _unpack_bool_mask(packed, device=device)
            masked_logits[t_idx] = masked_logits[t_idx].masked_fill(~m, float("-inf"))

    if eff_temp > 0.0:
        masked_logits = masked_logits / float(eff_temp)
    log_probs = F.log_softmax(masked_logits, dim=-1)
    selected = log_probs.gather(dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1)
    if return_entropy:
        probs = log_probs.exp()
        safe_lp = torch.where(probs > 0.0, log_probs, torch.zeros_like(log_probs))
        entropy = -(probs * safe_lp).sum(dim=-1)
        return selected, entropy
    return selected


def grpo_update_step(
    model: TraceTTLM,
    ref_model: TraceTTLM | None,
    optimizer: torch.optim.Optimizer,
    groups: list[list[EpisodeRollout]],
    *,
    device: torch.device,
    temperature: float = 0.7,
    clip_eps: float = 0.2,
    kl_beta: float = 0.02,
    entropy_coef: float = 0.0,
    rollback_mode: str = "sign_aware",
    grad_clip: float = 1.0,
    ppo_epochs: int = 1,
) -> dict[str, float]:
    """Perform `ppo_epochs` of sign-aware (or naive) clipped GRPO updates on collected groups."""
    device_type = "cuda" if device.type == "cuda" else "cpu"
    use_amp = device_type == "cuda"
    amp_dtype = torch.float16 if use_amp else torch.float32

    # Gather all weighted `(turn, advantage, weight)` items
    weighted_items: list[tuple[TurnRecord, float, float]] = []
    for group in groups:
        for ep in group:
            if ep.advantage == 0.0:
                continue
            for turn in ep.turns:
                w = compute_turn_weight(turn.role, ep.advantage, rollback_mode=rollback_mode)
                if w > 0.0 and len(turn.cmd_tokens) > 0:
                    weighted_items.append((turn, ep.advantage, w))

    if not weighted_items:
        return {"pg_loss": 0.0, "kl": 0.0, "entropy": 0.0, "grad_norm": 0.0, "active_turns": 0, "active_tokens": 0}

    # Precompute frozen reference log-probs once if kl_beta > 0 (using each turn's exact sampling temp)
    ref_lps_list: list[torch.Tensor | None] = []
    if ref_model is not None and kl_beta > 0.0:
        ref_model.eval()
        with torch.inference_mode():
            for turn, _, _ in weighted_items:
                rlp = compute_turn_policy_logprobs(
                    ref_model,
                    turn,
                    device=device,
                    temperature=None,
                    amp_dtype=amp_dtype,
                    use_amp=use_amp,
                )
                assert isinstance(rlp, torch.Tensor)
                ref_lps_list.append(rlp.detach())
    else:
        ref_lps_list = [None] * len(weighted_items)

    total_tokens = sum(len(t.cmd_tokens) for t, _, _ in weighted_items)
    total_pg_loss = 0.0
    total_kl = 0.0
    total_ent = 0.0
    last_grad_norm = 0.0

    model.train()
    for _ in range(ppo_epochs):
        optimizer.zero_grad(set_to_none=True)
        epoch_pg = 0.0
        epoch_kl = 0.0
        epoch_ent = 0.0

        for (turn, adv, w), ref_lp in zip(weighted_items, ref_lps_list):
            if entropy_coef > 0.0:
                out_lp_ent = compute_turn_policy_logprobs(
                    model,
                    turn,
                    device=device,
                    temperature=None,
                    amp_dtype=amp_dtype,
                    use_amp=use_amp,
                    return_entropy=True,
                )
                assert isinstance(out_lp_ent, tuple)
                new_lp, ent_vec = out_lp_ent
            else:
                new_lp_only = compute_turn_policy_logprobs(
                    model,
                    turn,
                    device=device,
                    temperature=None,
                    amp_dtype=amp_dtype,
                    use_amp=use_amp,
                )
                assert isinstance(new_lp_only, torch.Tensor)
                new_lp = new_lp_only
                ent_vec = None
            old_lp = torch.tensor(turn.old_logprobs[: len(turn.cmd_tokens)], dtype=torch.float32, device=device)

            # Clamp log-ratio for fp16/numerical safety
            log_ratio = (new_lp - old_lp).clamp(-10.0, 10.0)
            ratio = log_ratio.exp()
            adv_t = float(adv)
            surr1 = ratio * adv_t
            surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_t
            pg_vec = -torch.minimum(surr1, surr2) * float(w)
            loss_vec = pg_vec

            if ref_lp is not None and kl_beta > 0.0:
                # Non-negative Schulman k3 KL estimator: exp(ref - new) - (ref - new) - 1
                delta = (ref_lp - new_lp).clamp(-10.0, 10.0)
                kl_vec = (delta.exp() - delta - 1.0) * float(w)
                loss_vec = loss_vec + kl_beta * kl_vec
                epoch_kl += float(kl_vec.sum().item())

            if ent_vec is not None and entropy_coef > 0.0:
                loss_vec = loss_vec - entropy_coef * ent_vec * float(w)
                epoch_ent += float((ent_vec * float(w)).sum().item())

            epoch_pg += float(pg_vec.sum().item())
            scaled = loss_vec.sum() / float(max(1, total_tokens))
            scaled.backward()

        grad_norm_t = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        last_grad_norm = float(grad_norm_t.item())
        if math.isfinite(last_grad_norm):
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        total_pg_loss = epoch_pg / float(max(1, total_tokens))
        total_kl = epoch_kl / float(max(1, total_tokens))
        total_ent = epoch_ent / float(max(1, total_tokens))

    return {
        "pg_loss": total_pg_loss,
        "kl": total_kl,
        "entropy": total_ent,
        "grad_norm": last_grad_norm,
        "active_turns": len(weighted_items),
        "active_tokens": total_tokens,
    }



def train_grpo(
    model: TraceTTLM,
    *,
    num_steps: int = 30,
    problems_per_step: int = 4,
    group_size: int = 4,
    lr: float = 3e-5,
    kl_beta: float = 0.02,
    entropy_coef: float = 0.0,
    clip_eps: float = 0.2,
    ppo_epochs: int = 1,
    temperature: float = 0.7,
    rollout_temperatures: list[float] | None = None,
    post_ban_temperature: float | None = None,
    top_p: float = 0.95,
    max_turns: int = 14,
    max_cmd_tokens: int = 140,
    rollback_mode: str = "sign_aware",
    curriculum_mode: str = "azr",
    strip_wit: bool = False,
    flat_cot: bool = False,
    hard_prob: float = 0.70,
    ood_prob: float = 0.0,
    eval_exclude_jsonl: str | Path | list[str | Path] | None = None,
    checkpoint_out: str | Path | None = None,
    device: str | torch.device = "cuda",
    seed: int = 42,
    smt_timeout_ms: int = 3000,
    backend: str = "track_a",
    wit_policy: str = "all",
    forced_fail_prob: float = 0.0,
    max_forced_bans: int = 4,
    dup_ban_penalty: float = 0.12,
) -> dict[str, Any]:
    """Run Stage-2 Sign-Aware (or Naive) GRPO self-play starting from `model`."""
    device_obj = torch.device(device)
    model.to(device_obj)

    ref_model: TraceTTLM | None = None
    if kl_beta > 0.0:
        ref_model = copy.deepcopy(model).to(device_obj)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        betas=(0.9, 0.95),
        weight_decay=0.0,
    )

    exclude_keys: set[str] = set()
    excl_paths = (
        [eval_exclude_jsonl]
        if isinstance(eval_exclude_jsonl, (str, Path))
        else list(eval_exclude_jsonl or [])
    )
    for ep_path in excl_paths:
        p_obj = Path(ep_path)
        if p_obj.exists():
            with p_obj.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        row = json.loads(line)
                        exclude_keys.add("\n".join(row["setup_cmds"]))

    curriculum: AZRCurriculum | GradualOODCurriculum | TrackBGradualOODCurriculum | JointABGradualOODCurriculum
    if curriculum_mode == "joint_ab_ood":
        curriculum = JointABGradualOODCurriculum(
            seed=seed,
            eval_exclude_keys=exclude_keys,
            forced_fail_prob=forced_fail_prob,
            max_forced_bans=max_forced_bans,
            wit_policy=wit_policy,
        )
    elif curriculum_mode == "track_b_ood":
        curriculum = TrackBGradualOODCurriculum(seed=seed, eval_exclude_keys=exclude_keys)
    elif curriculum_mode == "gradual_ood":
        curriculum = GradualOODCurriculum(seed=seed, eval_exclude_keys=exclude_keys)
    elif curriculum_mode == "azr":
        curriculum = AZRCurriculum(
            seed=seed,
            hard_prob=hard_prob,
            ood_prob=ood_prob,
            eval_exclude_keys=exclude_keys,
        )
    else:
        raise ValueError(f"Unknown curriculum_mode: {curriculum_mode!r}")

    forced_rng = random.Random(seed + 7777)
    history: list[dict[str, Any]] = []
    t0 = time.time()

    for step in range(1, num_steps + 1):
        step_t0 = time.time()
        if isinstance(curriculum, JointABGradualOODCurriculum):
            step_backend, batch_probs = curriculum.sample_batch_for_step(step, problems_per_step)
            step_max_turns = min(max_turns, 14) if step_backend == "track_a" else max(max_turns, 18)
            step_max_cmd_tokens = max_cmd_tokens
        else:
            step_backend = backend
            step_max_turns = max_turns
            step_max_cmd_tokens = max_cmd_tokens
            raw_batch = curriculum.sample_batch(problems_per_step)
            batch_probs = []
            for prob in raw_batch:
                p_copy = dict(prob)
                if forced_fail_prob > 0.0 and not p_copy.get("forced_prefix_cmds"):
                    if forced_rng.random() < forced_fail_prob:
                        fpref = _build_forced_failure_prefix(
                            p_copy, backend=step_backend, rng=forced_rng, wit_policy=wit_policy
                        )
                        if fpref:
                            p_copy["forced_prefix_cmds"] = fpref
                            p_copy["seeded_forced_fail"] = True
                batch_probs.append(p_copy)

        seeded_fail_count = sum(1 for p in batch_probs if p.get("seeded_forced_fail"))
        groups = collect_batched_rollouts(
            model,
            batch_probs,
            group_size=group_size,
            device=device_obj,
            max_turns=step_max_turns,
            max_cmd_tokens=step_max_cmd_tokens,
            temperature=temperature,
            rollout_temperatures=rollout_temperatures,
            post_ban_temperature=post_ban_temperature,
            top_p=top_p,
            use_mask=True,
            strip_wit=strip_wit,
            flat_cot=flat_cot,
            seed=seed + step * 1009,
            smt_timeout_ms=smt_timeout_ms,
            backend=step_backend,
            wit_policy=wit_policy,
            dup_ban_penalty=dup_ban_penalty,
        )
        if isinstance(curriculum, JointABGradualOODCurriculum):
            curriculum.update_frontier(batch_probs, groups, backend=step_backend)
        else:
            clean_probs = [
                {k: v for k, v in p.items() if k not in ("forced_prefix_cmds", "seeded_forced_fail")}
                for p in batch_probs
            ]
            curriculum.update_frontier(clean_probs, groups)

        upd = grpo_update_step(
            model,
            ref_model,
            optimizer,
            groups,
            device=device_obj,
            temperature=temperature,
            clip_eps=clip_eps,
            kl_beta=kl_beta,
            entropy_coef=entropy_coef,
            rollback_mode=rollback_mode,
            ppo_epochs=ppo_epochs,
        )

        flat_eps = [ep for g in groups for ep in g]
        n_ep = max(1, len(flat_eps))
        solve_rate = sum(1 for ep in flat_eps if ep.succeeded) / n_ep
        mean_reward = sum(ep.reward for ep in flat_eps) / n_ep
        back_eps = [ep for ep in flat_eps if ep.had_back]
        back_rec = (
            sum(1 for ep in back_eps if ep.recovered_after_back) / len(back_eps)
            if back_eps
            else 0.0
        )
        dup_bans = sum(ep.dup_ban_count for ep in flat_eps)
        e_terms = sum(ep.e_term_count for ep in flat_eps)
        vram_gb = (
            torch.cuda.max_memory_allocated(device_obj) / 1e9 if device_obj.type == "cuda" else 0.0
        )

        rec: dict[str, Any] = {
            "step": step,
            "step_backend": step_backend,
            "seeded_forced_fail": seeded_fail_count,
            "solve_rate": solve_rate,
            "mean_reward": mean_reward,
            "back_episodes": len(back_eps),
            "back_recovery_rate": back_rec,
            "dup_bans": dup_bans,
            "e_terms": e_terms,
            "frontier_size": len(curriculum.frontier_buffer),
            "dt_s": round(time.time() - step_t0, 2),
            "vram_gb": round(vram_gb, 2),
            **upd,
        }
        stage_info = ""
        if isinstance(curriculum, JointABGradualOODCurriculum):
            sub_cur = curriculum.track_a if step_backend == "track_a" else curriculum.track_b
            rec["curriculum_stage"] = sub_cur.stage
            rec["rung_ema"] = {str(k): round(v, 3) for k, v in sub_cur.rung_ema.items()}
            tag = "A" if step_backend == "track_a" else "B"
            stage_info = (
                f" | [{tag}:stg{sub_cur.stage} "
                f"R1={sub_cur.rung_ema[1]*100:.0f}% R2={sub_cur.rung_ema[2]*100:.0f}% "
                f"R3={sub_cur.rung_ema[3]*100:.0f}% ff={seeded_fail_count}]"
            )
        elif isinstance(curriculum, (GradualOODCurriculum, TrackBGradualOODCurriculum)):
            rec["curriculum_stage"] = curriculum.stage
            rec["rung_ema"] = {str(k): round(v, 3) for k, v in curriculum.rung_ema.items()}
            stage_info = (
                f" | stg {curriculum.stage} "
                f"(R1={curriculum.rung_ema[1]*100:.0f}% R2={curriculum.rung_ema[2]*100:.0f}% "
                f"R3={curriculum.rung_ema[3]*100:.0f}%)"
            )
        history.append(rec)
        print(
            f"[GRPO {rollback_mode}] step {step:>3}/{num_steps} | solve {solve_rate*100:5.1f}% "
            f"| R {mean_reward:+.3f} | back_rec {back_rec*100:5.1f}% ({len(back_eps)} eps) "
            f"| dup_ban {dup_bans} | pg {upd['pg_loss']:+.4f} | kl {upd['kl']:.4f} "
            f"| gnorm {upd['grad_norm']:.2f}{stage_info} | {rec['dt_s']:.1f}s | vram {vram_gb:.2f}GB",
            flush=True,
        )

    saved_backend = "joint_ab" if curriculum_mode == "joint_ab_ood" else backend
    if checkpoint_out is not None:
        out_p = Path(checkpoint_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        raw_model = getattr(model, "_orig_mod", model)
        torch.save(
            {
                "model_config": dataclasses.asdict(raw_model.config),
                "model_state_dict": raw_model.state_dict(),
                "grpo_step": num_steps,
                "rollback_mode": rollback_mode,
                "backend": saved_backend,
                "wit_policy": wit_policy,
                "forced_fail_prob": forced_fail_prob,
                "strip_wit": strip_wit,
                "flat_cot": flat_cot,
                "history": history,
            },
            out_p,
        )

    return {
        "rollback_mode": rollback_mode,
        "backend": saved_backend,
        "wit_policy": wit_policy,
        "forced_fail_prob": forced_fail_prob,
        "strip_wit": strip_wit,
        "flat_cot": flat_cot,
        "num_steps": num_steps,
        "elapsed_s": round(time.time() - t0, 2),
        "final_solve_rate": history[-1]["solve_rate"] if history else 0.0,
        "mean_solve_rate": sum(h["solve_rate"] for h in history) / max(1, len(history)),
        "total_dup_bans": sum(h["dup_bans"] for h in history),
        "history": history,
        "checkpoint": str(checkpoint_out) if checkpoint_out else None,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stage-2 Sign-Aware GRPO for TraceTT-LM")
    p.add_argument("--sft-checkpoint", type=str, required=True, help="Starting Stage-1 SFT .pt checkpoint")
    p.add_argument("--out", type=str, required=True, help="Output GRPO .pt checkpoint path")
    p.add_argument("--eval-exclude", action="append", default=[], help="eval JSONL path(s) to exclude from curriculum")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--problems-per-step", type=int, default=4)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--kl-beta", type=float, default=0.02)
    p.add_argument("--entropy-coef", type=float, default=0.0)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--ppo-epochs", type=int, default=1)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument(
        "--rollout-temps",
        type=str,
        default=None,
        help="Comma-separated per-rollout temperature ladder inside each group (e.g. '0.9,1.25').",
    )
    p.add_argument(
        "--post-ban-temp",
        type=float,
        default=None,
        help="Temperature floor applied on turns when a BAN tombstone is present in the prompt.",
    )
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--max-turns", type=int, default=14)
    p.add_argument("--max-cmd-tokens", type=int, default=140)
    p.add_argument("--rollback-mode", type=str, default="sign_aware", choices=["sign_aware", "naive"])
    p.add_argument("--curriculum", type=str, default="azr", choices=["azr", "gradual_ood", "track_b_ood", "joint_ab_ood"])
    p.add_argument("--backend", type=str, default="track_a", choices=["track_a", "lean", "joint_ab"])
    p.add_argument("--wit-policy", type=str, default="all")
    p.add_argument("--forced-fail-prob", type=float, default=0.0, help="Probability of pre-seeding 1..max_forced_bans forced failures per sampled problem.")
    p.add_argument("--max-forced-bans", type=int, default=4, help="Max consecutive Zone-2 BAN tombstones injected by forced-failure seeding.")
    p.add_argument("--dup-ban-penalty", type=float, default=0.12, help="Explicit anti-repetition penalty per duplicate BAN in GRPO episode rewards.")
    p.add_argument("--grad-checkpoint", action="store_true", help="Enable per-loop activation checkpointing on looped models during GRPO updates.")
    p.add_argument("--strip-wit", action="store_true")
    p.add_argument("--flat-cot", action="store_true")
    p.add_argument("--hard-prob", type=float, default=0.70)
    p.add_argument("--ood-prob", type=float, default=0.0)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-json", type=str, default=None)
    return p


def main() -> None:
    args = _build_arg_parser().parse_args()
    rollout_temps = (
        [float(x.strip()) for x in args.rollout_temps.split(",") if x.strip()]
        if args.rollout_temps
        else None
    )
    model, _ = load_checkpoint(args.sft_checkpoint, device=args.device)
    if args.grad_checkpoint:
        model.set_gradient_checkpointing(True)
    summary = train_grpo(
        model,
        num_steps=args.steps,
        problems_per_step=args.problems_per_step,
        group_size=args.group_size,
        lr=args.lr,
        kl_beta=args.kl_beta,
        entropy_coef=args.entropy_coef,
        clip_eps=args.clip_eps,
        ppo_epochs=args.ppo_epochs,
        temperature=args.temperature,
        rollout_temperatures=rollout_temps,
        post_ban_temperature=args.post_ban_temp,
        top_p=args.top_p,
        max_turns=args.max_turns,
        max_cmd_tokens=args.max_cmd_tokens,
        rollback_mode=args.rollback_mode,
        curriculum_mode=args.curriculum,
        strip_wit=args.strip_wit,
        flat_cot=args.flat_cot,
        hard_prob=args.hard_prob,
        ood_prob=args.ood_prob,
        eval_exclude_jsonl=args.eval_exclude or None,
        checkpoint_out=args.out,
        device=args.device,
        seed=args.seed,
        backend=args.backend,
        wit_policy=args.wit_policy,
        forced_fail_prob=args.forced_fail_prob,
        max_forced_bans=args.max_forced_bans,
        dup_ban_penalty=args.dup_ban_penalty,
    )
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
