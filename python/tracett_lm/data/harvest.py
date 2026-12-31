"""Pure From-Scratch Verified Trajectory Harvester & `v3_self` Shard Builder (Phase 7.3).

Validates, deduplicates, firewall-filters, and serializes verified search/solver trajectories
collected strictly from our own from-scratch TraceTT models (`Arm B`, `Arm D`) and non-neural
classical solvers (`classical.py`) on disjoint procedural training generators — zero external
or frontier LLM distillation (`REVIEW_CRITIQUES7.md` §4).

Downward DAG compliant: imports only stdlib, `torch`, `tracett_core`, `tracett_lm.data.*`,
`tracett_lm.session`, and `tracett_lm.eval.benchmarks.firewall`. Live solver execution
is driven by experiment/orchestration scripts that pass verified traces or JSONLs here.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
from typing import Any, Iterable, Sequence

import torch
import tracett_core

from tracett_lm.data.lemma_bank import VerifiedLemmaBank
from tracett_lm.data.segmenter import extract_sft_segments
from tracett_lm.eval.benchmarks.firewall import load_all_eval_exclusion_keys
from tracett_lm.session import make_session

ALLOWED_FROM_SCRATCH_SOURCES: frozenset[str] = frozenset({
    "arm_b",
    "arm_b_looped",
    "arm_d",
    "classical_ta",
    "classical_tb",
    "procedural_ta",
    "procedural_tb",
    "z1_lemma_bank",
})


def _is_smt_allowed_lean_family(family: str) -> bool:
    fam_l = family.lower()
    return any(tok in fam_l for tok in ("reach", "statespace", "inv", "algebra", "int_smt", "minif2f"))


@dataclass
class HarvestedTrace:
    """A single kernel-verified from-scratch problem + solver command trajectory."""

    problem_id: str
    family: str
    backend: str
    source: str
    setup_cmds: list[str]
    solver_cmds: list[str]
    tracked_axiom_count: int = 0
    has_recovery: bool = False
    has_eval: bool = False
    has_learn: bool = False

    @property
    def problem_key(self) -> str:
        return "\n".join(self.setup_cmds)

    @property
    def full_cmds(self) -> list[str]:
        return list(self.setup_cmds) + list(self.solver_cmds)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "HarvestedTrace":
        return cls(
            problem_id=str(raw["problem_id"]),
            family=str(raw["family"]),
            backend=str(raw["backend"]),
            source=str(raw["source"]),
            setup_cmds=list(raw["setup_cmds"]),
            solver_cmds=list(raw["solver_cmds"]),
            tracked_axiom_count=int(raw.get("tracked_axiom_count", 0)),
            has_recovery=bool(raw.get("has_recovery", False)),
            has_eval=bool(raw.get("has_eval", False)),
            has_learn=bool(raw.get("has_learn", False)),
        )


def save_harvested_jsonl(traces: Sequence[HarvestedTrace], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        for tr in traces:
            fh.write(json.dumps(tr.to_dict()) + "\n")


def load_harvested_jsonl(path: str | Path) -> list[HarvestedTrace]:
    p = Path(path)
    out: list[HarvestedTrace] = []
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(HarvestedTrace.from_dict(json.loads(line)))
    return out


def verify_and_filter_traces(
    candidates: Iterable[HarvestedTrace],
    *,
    wit_policy: str = "latest_1",
    rolled_back_weight: float = 0.0,
    max_traces_per_problem: int = 2,
    extra_exclude_jsonls: Sequence[str | Path] | None = None,
    lemma_bank: VerifiedLemmaBank | None = None,
    workers: int = 1,
) -> tuple[list[tuple[HarvestedTrace, list[tuple[list[int], list[float]]]]], dict[str, Any]]:
    """Firewall-filter, deduplicate, and strictly kernel-verify candidate trajectories.

    Enforces:
      1. Pure from-scratch provenance (`source in ALLOWED_FROM_SCRATCH_SOURCES`).
      2. Strict eval firewall (`load_all_eval_exclusion_keys(include_default_jsonls=True)`).
      3. Fresh kernel verification + 100% LL(2) logit-mask legality + `succeeded == True`.
      4. Strict `0`-axiom audit on all pure Lean families.
      5. Deduplication on `(backend, problem_key, solver_cmds)` and per-problem cap.
    """
    exclude_keys = load_all_eval_exclusion_keys(
        extra_jsonl_paths=extra_exclude_jsonls,
        include_default_jsonls=True,
    )

    stats: dict[str, Any] = {
        "total_candidates": 0,
        "source_rejected": 0,
        "firewall_rejected": 0,
        "duplicate_rejected": 0,
        "cap_rejected": 0,
        "kernel_rejected": 0,
        "axiom_rejected": 0,
        "accepted": 0,
        "accepted_by_backend": {},
        "accepted_by_source": {},
        "accepted_recovery": 0,
        "accepted_eval": 0,
        "accepted_learn": 0,
        "harvested_lemmas": 0,
        "zero_llm_distillation": True,
    }

    pre_filtered: list[HarvestedTrace] = []
    seen_exact: set[tuple[str, str, tuple[str, ...]]] = set()
    per_prob_count: dict[tuple[str, str], int] = {}

    for tr in candidates:
        stats["total_candidates"] += 1
        if tr.source not in ALLOWED_FROM_SCRATCH_SOURCES:
            stats["source_rejected"] += 1
            continue
        pkey = tr.problem_key
        if pkey in exclude_keys:
            stats["firewall_rejected"] += 1
            continue
        exact_k = (tr.backend, pkey, tuple(tr.solver_cmds))
        if exact_k in seen_exact:
            stats["duplicate_rejected"] += 1
            continue
        pk = (tr.backend, pkey)
        if per_prob_count.get(pk, 0) >= max_traces_per_problem:
            stats["cap_rejected"] += 1
            continue
        seen_exact.add(exact_k)
        per_prob_count[pk] = per_prob_count.get(pk, 0) + 1
        pre_filtered.append(tr)

    def _verify_one(
        tr: HarvestedTrace,
    ) -> tuple[str, HarvestedTrace, list[tuple[list[int], list[float]]] | None]:
        full = tr.full_cmds
        try:
            sess = make_session(
                tr.setup_cmds,
                backend=tr.backend,
                wit_policy=wit_policy,
                max_turns=max(128, len(full) + 8),
                check_setup=True,
            )
            for c in tr.solver_cmds:
                sess.step_str(c)
            if not sess.succeeded:
                return ("kernel", tr, None)
            ax = int(sess.tracked_axiom_count)
            if tr.backend == "lean" and ax > 0 and not _is_smt_allowed_lean_family(tr.family):
                return ("axiom", tr, None)
            segs = extract_sft_segments(
                full,
                rolled_back_weight=rolled_back_weight,
                trace_format="three_zone",
                backend=tr.backend,
                wit_policy=wit_policy,
            )
        except (ValueError, AssertionError, RuntimeError):
            return ("kernel", tr, None)

        tr.tracked_axiom_count = ax
        tr.has_recovery = any(c.startswith("BACK ") for c in tr.solver_cmds)
        tr.has_eval = any(c.startswith("EVAL ") for c in tr.solver_cmds)
        tr.has_learn = any(c.startswith("LEARN ") for c in tr.solver_cmds)
        return ("ok", tr, segs)

    if workers > 1 and len(pre_filtered) > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            verified_raw = list(pool.map(_verify_one, pre_filtered))
    else:
        verified_raw = [_verify_one(tr) for tr in pre_filtered]

    accepted: list[tuple[HarvestedTrace, list[tuple[list[int], list[float]]]]] = []
    for status, tr, segs in verified_raw:
        if status == "axiom":
            stats["axiom_rejected"] += 1
            continue
        if status != "ok" or not segs:
            stats["kernel_rejected"] += 1
            continue
        accepted.append((tr, segs))
        stats["accepted"] += 1
        stats["accepted_by_backend"][tr.backend] = stats["accepted_by_backend"].get(tr.backend, 0) + 1
        stats["accepted_by_source"][tr.source] = stats["accepted_by_source"].get(tr.source, 0) + 1
        if tr.has_recovery:
            stats["accepted_recovery"] += 1
        if tr.has_eval:
            stats["accepted_eval"] += 1
        if tr.has_learn:
            stats["accepted_learn"] += 1
            if lemma_bank is not None and tr.backend == "lean" and tr.tracked_axiom_count == 0:
                new_lems = lemma_bank.harvest_from_trace(
                    tr.setup_cmds, tr.solver_cmds, prefix_name=f"hv_{tr.family}"
                )
                stats["harvested_lemmas"] += len(new_lems)

    return accepted, stats


def write_harvest_shard(
    verified_items: Sequence[tuple[HarvestedTrace, list[tuple[list[int], list[float]]]]],
    out_path: str | Path,
    *,
    stats: dict[str, Any] | None = None,
    wit_policy: str = "latest_1",
) -> dict[str, Any]:
    """Serialize verified harvested trajectories into a standard `.pt` SFT shard."""
    all_tokens: list[int] = []
    all_weights: list[float] = []
    offsets: list[int] = [0]
    seg_backends: list[str] = []

    for tr, segs in verified_items:
        for seg_toks, seg_wts in segs:
            all_tokens.extend(seg_toks)
            all_weights.extend(seg_wts)
            offsets.append(len(all_tokens))
            seg_backends.append(tr.backend)

    tok_t = torch.tensor(all_tokens, dtype=torch.uint8)
    wt_t = torch.tensor(all_weights, dtype=torch.float32)
    off_t = torch.tensor(offsets, dtype=torch.int64)
    meta = {
        "split": "harvest_train",
        "backend": "joint_ab",
        "trace_format": "three_zone",
        "wit_policy": wit_policy,
        "num_traces": len(verified_items),
        "num_segments": len(offsets) - 1,
        "num_tokens": len(all_tokens),
        "positive_weight_tokens": int((wt_t > 0.0).sum().item()),
        "zero_llm_distillation": True,
        "vocab_size": tracett_core.VOCAB_SIZE,
        "used_vocab_size": tracett_core.USED_VOCAB_SIZE,
        "harvest_stats": stats or {},
    }
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "tokens": tok_t,
            "weights": wt_t,
            "segment_offsets": off_t,
            "segment_backends": seg_backends,
            "meta": meta,
        },
        p,
    )
    return meta


def merge_v3_self_dataset(
    *,
    track_a_dir: str | Path,
    track_b_dir: str | Path,
    out_dir: str | Path,
    harvest_shard_path: str | Path | None = None,
    track_b_weight_scale: float = 2.2,
    harvest_weight_scale: float = 1.5,
    harvest_repeat: int = 2,
    seed: int = 42,
) -> dict[str, Any]:
    """Merge expanded Track-A v3 + Track-B v3 + pure from-scratch harvested shards into `joint_ab_v3_self`."""
    ta_dir = Path(track_a_dir)
    tb_dir = Path(track_b_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    def _merge_split(
        split: str,
        *,
        tb_scale: float,
        include_harvest: bool,
        split_seed: int,
    ) -> dict[str, Any]:
        da = torch.load(ta_dir / f"{split}.pt", map_location="cpu", weights_only=False)
        db = torch.load(tb_dir / f"{split}.pt", map_location="cpu", weights_only=False)

        segments: list[tuple[torch.Tensor, torch.Tensor, str]] = []

        def _append_shard(d: dict[str, Any], label: str, scale: float, repeat: int = 1) -> None:
            toks = d["tokens"].to(dtype=torch.uint8).contiguous()
            wts = d["weights"].to(dtype=torch.float32).contiguous()
            offs = d["segment_offsets"].to(dtype=torch.int64).contiguous()
            n_segs = offs.numel() - 1
            seg_backs = d.get("segment_backends")
            for _ in range(max(1, repeat)):
                for i in range(n_segs):
                    s = int(offs[i].item())
                    e = int(offs[i + 1].item())
                    if e <= s:
                        continue
                    seg_t = toks[s:e]
                    eff_scale = scale
                    if label == "harvest" and seg_backs and i < len(seg_backs):
                        if seg_backs[i] == "lean":
                            eff_scale = scale * tb_scale
                    seg_w = wts[s:e] * eff_scale if eff_scale != 1.0 else wts[s:e]
                    seg_lbl = (
                        f"harvest_{seg_backs[i]}"
                        if (label == "harvest" and seg_backs and i < len(seg_backs))
                        else label
                    )
                    segments.append((seg_t, seg_w, seg_lbl))

        _append_shard(da, "track_a", 1.0, repeat=1)
        _append_shard(db, "track_b", tb_scale, repeat=1)
        if include_harvest and harvest_shard_path is not None and Path(harvest_shard_path).exists():
            dh = torch.load(Path(harvest_shard_path), map_location="cpu", weights_only=False)
            _append_shard(dh, "harvest", harvest_weight_scale, repeat=harvest_repeat)

        rng = random.Random(split_seed)
        rng.shuffle(segments)

        tok_chunks: list[torch.Tensor] = []
        wt_chunks: list[torch.Tensor] = []
        offsets: list[int] = [0]
        cur = 0
        seg_counts: dict[str, int] = {}
        tok_counts: dict[str, int] = {}
        wt_mass: dict[str, float] = {}

        for seg_t, seg_w, lbl in segments:
            tok_chunks.append(seg_t)
            wt_chunks.append(seg_w)
            n = int(seg_t.numel())
            cur += n
            offsets.append(cur)
            seg_counts[lbl] = seg_counts.get(lbl, 0) + 1
            tok_counts[lbl] = tok_counts.get(lbl, 0) + n
            wt_mass[lbl] = wt_mass.get(lbl, 0.0) + float(seg_w.sum().item())

        all_toks = torch.cat(tok_chunks, dim=0) if tok_chunks else torch.empty(0, dtype=torch.uint8)
        all_wts = torch.cat(wt_chunks, dim=0) if wt_chunks else torch.empty(0, dtype=torch.float32)
        seg_offs = torch.tensor(offsets, dtype=torch.int64)

        total_mass = sum(wt_mass.values()) or 1.0
        tb_mass = wt_mass.get("track_b", 0.0) + wt_mass.get("harvest_lean", 0.0)
        meta = {
            "split": split,
            "backend": "joint_ab",
            "wit_policy": "latest_1",
            "zero_llm_distillation": True,
            "num_segments": len(segments),
            "num_tokens": int(all_toks.numel()),
            "positive_weight_tokens": int((all_wts > 0).sum().item()),
            "segment_counts": seg_counts,
            "token_counts": tok_counts,
            "weight_mass": {k: round(v, 2) for k, v in wt_mass.items()},
            "track_b_mass_fraction": round(tb_mass / total_mass, 4),
            "track_b_weight_scale": tb_scale,
            "harvest_weight_scale": harvest_weight_scale if include_harvest else 0.0,
            "harvest_repeat": harvest_repeat if include_harvest else 0,
            "seed": split_seed,
            "vocab_size": tracett_core.VOCAB_SIZE,
            "used_vocab_size": tracett_core.USED_VOCAB_SIZE,
        }
        torch.save(
            {
                "tokens": all_toks,
                "weights": all_wts,
                "segment_offsets": seg_offs,
                "meta": meta,
            },
            out / f"{split}.pt",
        )
        return meta

    train_meta = _merge_split("train", tb_scale=track_b_weight_scale, include_harvest=True, split_seed=seed)
    val_meta = _merge_split("val", tb_scale=1.0, include_harvest=False, split_seed=seed + 1)
    summary = {
        "out_dir": str(out),
        "zero_llm_distillation": True,
        "train": train_meta,
        "val": val_meta,
    }
    (out / "meta.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
