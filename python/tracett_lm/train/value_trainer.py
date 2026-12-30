"""Firewall-enforced trajectory harvesting and 2-arm paired ValueHead / Transition-JEPA training.

Implements the controlled 2-arm ablation for Phase 7.2 (`Experiment 19`):
  - Arm 1 (`bce_only`): `SnapshotAdapter + ProcessValueHead` trained with outcome BCE
    (+ optional auxiliary steps-remaining MSE) only.
  - Arm 2 (`bce_plus_jepa`): Identical `SnapshotAdapter + ProcessValueHead` initialized from
    the exact same weights and trained on the exact same batches with auxiliary
    Action-Conditioned Transition-JEPA (`P_phi(z_t, a_t) -> sg(z_{t+1}^{EMA})`) + VICReg.

The base `TraceTTLM` policy weights stay 100% frozen throughout, guaranteeing zero policy drift.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import math
import random
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from tracett_lm.eval.benchmarks.firewall import load_all_eval_exclusion_keys
from tracett_lm.eval.benchmarks.lean_transfer import PURE_LEAN_TRANSFER_FAMILIES
from tracett_lm.model import (
    ActionConditionedJEPA,
    EMATargetAdapter,
    JEPAConfig,
    ProcessValueHead,
    TraceTTLM,
    ValueHeadConfig,
    extract_backbone_final_hidden,
    jepa_transition_loss,
    pool_command_embeddings,
    vicreg_loss,
)
from tracett_lm.model.decode import batched_decode_one_turn
from tracett_lm.session import make_session
from tracett_lm.tokens import BAN_ID
from tracett_lm.train.curricula import JointABGradualOODCurriculum


@dataclass
class TransitionRecord:
    """One verifier-labeled `(s_t, a_t, s_{t+1}, QED)` transition from a rollout episode."""

    episode_id: str
    domain: str  # "track_a" or "lean"
    snap_tokens: list[int]
    cmd_tokens: list[int]
    next_snap_tokens: list[int]
    outcome_qed: float  # 1.0 if episode reached strict 0-axiom QED, else 0.0
    steps_remaining_norm: float  # (T - t) / max_turns in [0, 1]


def compute_binary_auroc(scores: Sequence[float], labels: Sequence[float]) -> float:
    """Exact rank-based ROC-AUC (zero numpy/sklearn dependency). Returns 0.5 if single-class."""
    pairs = sorted(zip(scores, labels), key=lambda x: x[0])
    n_pos = sum(1 for _, y in pairs if y >= 0.5)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5

    # Assign average ranks for ties
    rank_sum_pos = 0.0
    i = 0
    n = len(pairs)
    while i < n:
        j = i + 1
        while j < n and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)  # 1-indexed average rank
        for k in range(i, j):
            if pairs[k][1] >= 0.5:
                rank_sum_pos += avg_rank
        i = j
    u = rank_sum_pos - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def compute_calibration_metrics(scores: Sequence[float], labels: Sequence[float], n_bins: int = 10) -> dict[str, float]:
    """Return AUROC, Brier score, and Expected Calibration Error (ECE)."""
    n = len(scores)
    if n == 0:
        return {"auroc": 0.5, "brier": 0.0, "ece": 0.0, "n": 0, "pos_rate": 0.0}
    auroc = compute_binary_auroc(scores, labels)
    brier = sum((p - y) ** 2 for p, y in zip(scores, labels)) / n
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        bucket = [
            (p, y)
            for p, y in zip(scores, labels)
            if (lo <= p < hi) or (b == n_bins - 1 and p == 1.0)
        ]
        if bucket:
            avg_p = sum(p for p, _ in bucket) / len(bucket)
            avg_y = sum(y for _, y in bucket) / len(bucket)
            ece += (len(bucket) / n) * abs(avg_p - avg_y)
    return {
        "auroc": round(auroc, 6),
        "brier": round(brier, 6),
        "ece": round(ece, 6),
        "n": n,
        "pos_rate": round(sum(1 for y in labels if y >= 0.5) / n, 6),
    }


@torch.inference_mode()
def harvest_transitions_from_problems(
    backbone: TraceTTLM,
    problems: Sequence[dict[str, Any]],
    *,
    backend: str,
    rollouts_per_problem: int = 2,
    temps: Sequence[float] = (0.0, 0.9),
    post_ban_temp: float = 1.25,
    wit_policy: str = "latest_1",
    max_turns: int = 14,
    max_cmd_tokens: int = 140,
    batch_episodes: int = 24,
    device: str | torch.device = "cuda",
    seed: int = 42,
    num_loops: int | None = None,
) -> list[TransitionRecord]:
    """Roll out `backbone` on `problems` and record every `(s_t, a_t, s_{t+1}, QED)` transition."""
    dev = torch.device(device)
    raw_model: TraceTTLM = getattr(backbone, "_orig_mod", backbone)
    was_train = raw_model.training
    raw_model.eval()
    cpu_gen = torch.Generator(device="cpu")
    cpu_gen.manual_seed(int(seed))

    # Expand problem x rollout jobs
    jobs: list[tuple[dict[str, Any], float, str]] = []
    for p_idx, prob in enumerate(problems):
        for r_idx in range(rollouts_per_problem):
            t_use = float(temps[r_idx % len(temps)])
            jobs.append((prob, t_use, f"{prob['id']}#r{r_idx}#{p_idx}"))

    records: list[TransitionRecord] = []
    try:
        for start in range(0, len(jobs), batch_episodes):
            chunk = jobs[start : start + batch_episodes]
            eps: list[dict[str, Any]] = []
            for prob, base_t, ep_id in chunk:
                sess = make_session(
                    prob["setup_cmds"],
                    backend=backend,
                    wit_policy=wit_policy,
                    max_turns=max_turns + len(prob["setup_cmds"]) + 8,
                    smt_timeout_ms=3000,
                    non_mutating_cap=8,
                )
                for pcmd in prob.get("prefix_cmds", prob.get("forced_prefix_cmds", [])):
                    sess.step_str(pcmd)
                eps.append(
                    {
                        "id": ep_id,
                        "prob": prob,
                        "base_t": base_t,
                        "pure_lean": (backend == "lean" and prob["family"] in PURE_LEAN_TRANSFER_FAMILIES),
                        "sess": sess,
                        "steps": [],  # list[(snap_toks, cmd_toks, next_snap_toks)]
                    }
                )

            for _ in range(max_turns):
                active = [e for e in eps if not e["sess"].succeeded and not e["sess"].terminated]
                if not active:
                    break
                sessions = [e["sess"] for e in active]
                snaps = [list(e["sess"].snapshot_tokens()) for e in active]
                step_temps = [
                    max(e["base_t"], post_ban_temp) if (BAN_ID in sn and e["base_t"] > 0.0) else e["base_t"]
                    for e, sn in zip(active, snaps)
                ]
                cmds, _, _ = batched_decode_one_turn(
                    raw_model,
                    sessions,
                    snaps,
                    step_temps,
                    top_p=0.98,
                    max_cmd_tokens=max_cmd_tokens,
                    device_obj=dev,
                    cpu_gen=cpu_gen,
                    use_mask=True,
                    num_loops=num_loops if raw_model.is_looped else None,
                )
                for e, sn, c_toks in zip(active, snaps, cmds):
                    e["sess"].step_tokens(c_toks)
                    nxt_sn = list(e["sess"].snapshot_tokens())
                    e["steps"].append((sn, list(c_toks), nxt_sn))

            for e in eps:
                ax = int(e["sess"].tracked_axiom_count)
                strict_qed = bool(e["sess"].succeeded and ((not e["pure_lean"]) or ax == 0))
                outcome = 1.0 if strict_qed else 0.0
                n_st = len(e["steps"])
                for idx_t, (sn, c_toks, nxt_sn) in enumerate(e["steps"]):
                    rem = float(n_st - idx_t) / float(max(1, max_turns)) if strict_qed else 1.0
                    records.append(
                        TransitionRecord(
                            episode_id=e["id"],
                            domain=backend,
                            snap_tokens=sn,
                            cmd_tokens=c_toks,
                            next_snap_tokens=nxt_sn,
                            outcome_qed=outcome,
                            steps_remaining_norm=min(1.0, max(0.0, rem)),
                        )
                    )
    finally:
        raw_model.train(was_train)
    return records


def harvest_disjoint_curriculum_transitions(
    backbone: TraceTTLM,
    *,
    num_track_a_problems: int = 80,
    num_lean_problems: int = 80,
    rollouts_per_problem: int = 4,
    eval_exclude_jsonl: Sequence[str] = (
        "data/sft_v1/eval_problems.jsonl",
        "data/sft_v2/ood_eval_problems.jsonl",
        "data/track_b_v1/eval_problems.jsonl",
        "data/track_b_v1/ood_eval_problems.jsonl",
    ),
    forced_fail_prob: float = 0.25,
    max_forced_bans: int = 4,
    wit_policy: str = "latest_1",
    max_turns: int = 14,
    batch_episodes: int = 24,
    device: str | torch.device = "cuda",
    seed: int = 19072,
    num_loops: int | None = None,
) -> list[TransitionRecord]:
    """Harvest balanced Track-A + Lean 4 transitions from strictly disjoint curriculum problems."""
    excl = load_all_eval_exclusion_keys(
        extra_jsonl_paths=list(eval_exclude_jsonl),
        include_default_jsonls=True,
    )
    curr = JointABGradualOODCurriculum(
        seed=seed,
        eval_exclude_keys=excl,
        forced_fail_prob=forced_fail_prob,
        max_forced_bans=max_forced_bans,
        wit_policy=wit_policy,
    )
    ta_probs: list[dict[str, Any]] = []
    tb_probs: list[dict[str, Any]] = []

    step = 0
    while len(ta_probs) < num_track_a_problems or len(tb_probs) < num_lean_problems:
        step += 1
        # Mix stage 0 and stage 1 so we cover both Rung-1 and Rung-2 OOD compositions
        if len(ta_probs) >= num_track_a_problems // 2:
            curr.track_a.stage = 1
        if len(tb_probs) >= num_lean_problems // 2:
            curr.track_b.stage = 1
        be, batch = curr.sample_batch_for_step(step, 4)
        if be == "track_a" and len(ta_probs) < num_track_a_problems:
            ta_probs.extend(batch[: num_track_a_problems - len(ta_probs)])
        elif be == "lean" and len(tb_probs) < num_lean_problems:
            tb_probs.extend(batch[: num_lean_problems - len(tb_probs)])

    ta_recs = harvest_transitions_from_problems(
        backbone,
        ta_probs,
        backend="track_a",
        rollouts_per_problem=rollouts_per_problem,
        temps=(0.0, 0.75, 1.05, 1.3),
        wit_policy=wit_policy,
        max_turns=max_turns,
        batch_episodes=batch_episodes,
        device=device,
        seed=seed + 1,
        num_loops=num_loops,
    )
    tb_recs = harvest_transitions_from_problems(
        backbone,
        tb_probs,
        backend="lean",
        rollouts_per_problem=rollouts_per_problem,
        temps=(0.0, 0.75, 1.05, 1.3),
        wit_policy=wit_policy,
        max_turns=max_turns,
        batch_episodes=batch_episodes,
        device=device,
        seed=seed + 2,
        num_loops=num_loops,
    )
    return ta_recs + tb_recs


@torch.inference_mode()
def precompute_transition_features(
    backbone: TraceTTLM,
    records: Sequence[TransitionRecord],
    *,
    device: str | torch.device = "cuda",
    batch_size: int = 32,
    num_loops: int | None = None,
) -> dict[str, torch.Tensor]:
    """Extract frozen backbone `(h_t, h_next, a_t, y_qed, y_steps)` tensors once for fast training."""
    dev = torch.device(device)
    raw_model: TraceTTLM = getattr(backbone, "_orig_mod", backbone)
    was_train = raw_model.training
    raw_model.eval()
    d_model = int(raw_model.d_model)
    n = len(records)
    if n == 0:
        return {
            "h_t": torch.empty((0, d_model)),
            "h_next": torch.empty((0, d_model)),
            "a_t": torch.empty((0, d_model)),
            "y_qed": torch.empty((0,)),
            "y_steps": torch.empty((0,)),
        }

    # Deduplicate snapshots so shared prefixes/roots are encoded only once!
    uniq_snaps: list[list[int]] = []
    snap_to_idx: dict[bytes, int] = {}
    t_indices: list[int] = []
    nxt_indices: list[int] = []
    for rec in records:
        k1 = bytes(rec.snap_tokens)
        if k1 not in snap_to_idx:
            snap_to_idx[k1] = len(uniq_snaps)
            uniq_snaps.append(rec.snap_tokens)
        t_indices.append(snap_to_idx[k1])

        k2 = bytes(rec.next_snap_tokens)
        if k2 not in snap_to_idx:
            snap_to_idx[k2] = len(uniq_snaps)
            uniq_snaps.append(rec.next_snap_tokens)
        nxt_indices.append(snap_to_idx[k2])

    uniq_h_chunks: list[torch.Tensor] = []
    try:
        for start in range(0, len(uniq_snaps), batch_size):
            chunk = uniq_snaps[start : start + batch_size]
            h = extract_backbone_final_hidden(
                raw_model, chunk, device=dev, num_loops=num_loops
            )
            uniq_h_chunks.append(h.cpu())
        uniq_h = torch.cat(uniq_h_chunks, dim=0)
        h_t = uniq_h[torch.tensor(t_indices, dtype=torch.long)]
        h_next = uniq_h[torch.tensor(nxt_indices, dtype=torch.long)]
        a_t = pool_command_embeddings(
            [r.cmd_tokens for r in records], raw_model.w_embed, device="cpu"
        )
    finally:
        raw_model.train(was_train)

    y_qed = torch.tensor([r.outcome_qed for r in records], dtype=torch.float32)
    y_steps = torch.tensor([r.steps_remaining_norm for r in records], dtype=torch.float32)
    return {
        "h_t": h_t,
        "h_next": h_next,
        "a_t": a_t,
        "y_qed": y_qed,
        "y_steps": y_steps,
    }


def train_value_head_paired_arms(
    train_feats: dict[str, torch.Tensor],
    val_feats: dict[str, torch.Tensor],
    *,
    d_model: int,
    adapter_hidden: int | None = None,
    epochs: int = 25,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    steps_loss_weight: float = 0.10,
    jepa_loss_weight: float = 0.50,
    vicreg_loss_weight: float = 0.05,
    ema_tau: float = 0.985,
    device: str | torch.device = "cuda",
    seed: int = 42,
) -> dict[str, Any]:
    """Train Arm 1 (`bce_only`) and Arm 2 (`bce_plus_jepa`) from identical init and batches."""
    dev = torch.device(device)
    torch.manual_seed(seed)
    vh_cfg = ValueHeadConfig(d_model=d_model, adapter_hidden=adapter_hidden, dropout=0.10, predict_steps=True)
    base_init = ProcessValueHead(vh_cfg)

    def _run_one(use_jepa: bool) -> tuple[ProcessValueHead, ActionConditionedJEPA | None, dict[str, Any]]:
        torch.manual_seed(seed + 100)
        vh = copy.deepcopy(base_init).to(dev)
        jepa: ActionConditionedJEPA | None = None
        ema: EMATargetAdapter | None = None
        params = list(vh.parameters())
        if use_jepa:
            jepa = ActionConditionedJEPA(
                JEPAConfig(d_model=d_model, predictor_hidden=adapter_hidden, ema_tau=ema_tau)
            ).to(dev)
            ema = EMATargetAdapter(vh.adapter, tau=ema_tau).to(dev)
            params = params + list(jepa.parameters())

        opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
        n_tr = int(train_feats["h_t"].shape[0])
        steps_per_ep = max(1, math.ceil(n_tr / batch_size))
        total_steps = epochs * steps_per_ep
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps))

        tr_h = train_feats["h_t"].to(dev)
        tr_hn = train_feats["h_next"].to(dev)
        tr_a = train_feats["a_t"].to(dev)
        tr_y = train_feats["y_qed"].to(dev)
        tr_s = train_feats["y_steps"].to(dev)

        val_h = val_feats["h_t"].to(dev)
        val_y = val_feats["y_qed"].cpu().tolist()

        # Mild positive class balance weight if imbalanced
        pos_frac = float(tr_y.mean().item()) if n_tr > 0 else 0.5
        pos_weight_val = min(4.0, max(0.25, (1.0 - pos_frac) / max(1e-4, pos_frac)))
        pos_weight = torch.tensor(pos_weight_val, device=dev)

        best_val_auroc = -1.0
        best_vh_state = copy.deepcopy(vh.state_dict())
        best_jepa_state = copy.deepcopy(jepa.state_dict()) if jepa is not None else None
        history: list[dict[str, float]] = []
        gen = torch.Generator(device=dev)
        gen.manual_seed(seed + 777)

        for ep in range(1, epochs + 1):
            vh.train()
            if jepa is not None:
                jepa.train()
            perm = torch.randperm(n_tr, generator=gen, device=dev)
            ep_bce = 0.0
            ep_jepa = 0.0
            ep_reg = 0.0
            n_batches = 0

            for start in range(0, n_tr, batch_size):
                idx = perm[start : start + batch_size]
                if idx.numel() < 2:
                    continue
                bh = tr_h[idx]
                bhn = tr_hn[idx]
                ba = tr_a[idx]
                by = tr_y[idx]
                bs = tr_s[idx]

                v_logit, s_pred, z_t = vh(bh)
                loss_bce = F.binary_cross_entropy_with_logits(v_logit, by, pos_weight=pos_weight)
                loss = loss_bce
                if s_pred is not None and steps_loss_weight > 0.0:
                    loss = loss + steps_loss_weight * F.mse_loss(s_pred, bs)

                l_jepa_val = 0.0
                l_reg_val = 0.0
                if use_jepa and jepa is not None and ema is not None:
                    z_tgt = ema(bhn)
                    z_pred = jepa(z_t, ba)
                    l_jepa = jepa_transition_loss(z_pred, z_tgt)
                    l_reg, _, _ = vicreg_loss(z_t)
                    loss = loss + jepa_loss_weight * l_jepa + vicreg_loss_weight * l_reg
                    l_jepa_val = float(l_jepa.item())
                    l_reg_val = float(l_reg.item())

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                if use_jepa and ema is not None:
                    ema.update(vh.adapter)

                ep_bce += float(loss_bce.item())
                ep_jepa += l_jepa_val
                ep_reg += l_reg_val
                n_batches += 1

            # Validation calibration
            vh.eval()
            with torch.inference_mode():
                val_logits, _, _ = vh(val_h)
                val_probs = torch.sigmoid(val_logits).cpu().tolist()
            cal = compute_calibration_metrics(val_probs, val_y)
            if cal["auroc"] > best_val_auroc:
                best_val_auroc = cal["auroc"]
                best_vh_state = copy.deepcopy(vh.state_dict())
                if jepa is not None:
                    best_jepa_state = copy.deepcopy(jepa.state_dict())

            if ep == 1 or ep % 5 == 0 or ep == epochs:
                history.append(
                    {
                        "epoch": ep,
                        "train_bce": round(ep_bce / max(1, n_batches), 5),
                        "train_jepa": round(ep_jepa / max(1, n_batches), 5),
                        "train_vicreg": round(ep_reg / max(1, n_batches), 5),
                        "val_auroc": cal["auroc"],
                        "val_brier": cal["brier"],
                        "val_ece": cal["ece"],
                    }
                )

        vh.load_state_dict(best_vh_state)
        vh.eval()
        if jepa is not None and best_jepa_state is not None:
            jepa.load_state_dict(best_jepa_state)
            jepa.eval()
        return vh, jepa, {
            "use_jepa": use_jepa,
            "value_head_params": vh.count_parameters(),
            "jepa_params": jepa.count_parameters() if jepa is not None else 0,
            "best_val_auroc": round(best_val_auroc, 6),
            "history": history,
        }

    vh_bce, _, stats_bce = _run_one(use_jepa=False)
    vh_jepa, jepa_mod, stats_jepa = _run_one(use_jepa=True)
    return {
        "vh_bce": vh_bce,
        "vh_jepa": vh_jepa,
        "jepa": jepa_mod,
        "stats_bce": stats_bce,
        "stats_jepa": stats_jepa,
    }
