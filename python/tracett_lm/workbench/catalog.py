"""Workbench problem catalog, preset/dataset loaders, and procedural problem resolvers."""

from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Any

import torch

from tracett_lm.eval.benchmarks.lean_transfer import (
    LEAN_EXTENDED_TRANSFER_BENCHMARK,
    LEAN_INIT_TRANSFER_BENCHMARK,
)
from tracett_lm.eval.benchmarks.souper import SOUPER_TRANSFER_BENCHMARK
from tracett_lm.eval.benchmarks.souper_520 import build_llvm_souper_520_benchmark
from tracett_lm.eval.benchmarks.spec import SPEC_WORKED_EXAMPLES
from tracett_lm.tokens import TOKEN_STRS, VOCAB_PALETTE_GROUPS
from tracett_lm.train.curricula import (
    RUNG1_TEMPLATES,
    TB_RUNG1_TEMPLATES,
    TB_RUNG2_TEMPLATES,
    sample_rung1_problem,
    sample_tb_rung1_problem,
    sample_tb_rung2_problem,
)
from tracett_lm.workbench.pretty import pretty_print_cmd

SEARCH_STRATEGIES: list[dict[str, Any]] = [
    {
        "id": "best_of_n",
        "label": "Arm A: Best-of-N (Parallel)",
        "description": "Independent attempts (greedy + mixed temperatures), short-circuiting on QED.",
        "requires_checkpoint": True,
        "requires_value_head": False,
    },
    {
        "id": "ban_escalation",
        "label": "Arm B: BAN Escalation",
        "description": "Single session that rolls back stalled attempts into Zone-2 BAN tombstones.",
        "requires_checkpoint": True,
        "requires_value_head": False,
    },
    {
        "id": "bfs_tree",
        "label": "Arm C: BFS-Tree (Verifier-Pruned)",
        "description": "Log-prob best-first tree search expanding multiple candidates and pruning dead FAILs.",
        "requires_checkpoint": True,
        "requires_value_head": False,
    },
    {
        "id": "ban_mcts",
        "label": "Arm D: Stationary BAN-PUCT (Value-Guided)",
        "description": "Stationary multi-restart PUCT guided by ProcessValueHead V(snapshot) + Zone-2 BAN promotion.",
        "requires_checkpoint": True,
        "requires_value_head": True,
    },
    {
        "id": "classical_solver",
        "label": "Classical Solver (OE / Rule BFS · Non-Neural)",
        "description": "Track-A cost-ordered bottom-up AST enumerator or Track-B deterministic rule BFS (no checkpoint required).",
        "requires_checkpoint": False,
        "requires_value_head": False,
    },
    {
        "id": "hybrid_router",
        "label": "Hybrid Router (<100ms Classical OE → Arm B · Track A)",
        "description": "Runs <100ms classical OE+CEGIS filter first on Track A, falling back to neural Arm B on miss.",
        "requires_checkpoint": False,
        "requires_value_head": False,
    },
    {
        "id": "random_mask",
        "label": "Uniform Mask Random Search (Non-Neural)",
        "description": "Uniform sampling over legal syntax/mask.rs tokens (no checkpoint required).",
        "requires_checkpoint": False,
        "requires_value_head": False,
    },
]



WORKBENCH_DATASET_SPECS: dict[str, dict[str, str | None]] = {
    "sft_v1": {
        "label": "Track A: Frozen ID Eval (sft_v1)",
        "backend": "track_a",
        "rel_path": "data/sft_v1/eval_problems.jsonl",
    },
    "sft_v2_ood": {
        "label": "Track A: Frozen OOD Eval (sft_v2)",
        "backend": "track_a",
        "rel_path": "data/sft_v2/ood_eval_problems.jsonl",
    },
    "souper_52": {
        "label": "Track A: LLVM / Souper BV Targets (52)",
        "backend": "track_a",
        "rel_path": None,
    },
    "souper_520": {
        "label": "Track A: LLVM / Souper Stratified Peepholes (520)",
        "backend": "track_a",
        "rel_path": None,
    },
    "track_b_id": {
        "label": "Track B (Lean 4): Frozen ID Eval (500)",
        "backend": "lean",
        "rel_path": "data/track_b_v1/eval_problems.jsonl",
    },
    "track_b_ood": {
        "label": "Track B (Lean 4): Frozen OOD Eval (180)",
        "backend": "lean",
        "rel_path": "data/track_b_v1/ood_eval_problems.jsonl",
    },
    "lean_init_30": {
        "label": "Track B (Lean 4): Init.Core / Init.Data (30)",
        "backend": "lean",
        "rel_path": None,
    },
    "lean_extended_105": {
        "label": "Track B (Lean 4): Extended Transfer (105)",
        "backend": "lean",
        "rel_path": None,
    },
}

WORKBENCH_PROCEDURAL_SOURCES: dict[str, dict[str, Any]] = {
    "gen_track_a_r1": {
        "label": "Generate: Track-A Rung-1 Compositional",
        "backend": "track_a",
        "families": list(RUNG1_TEMPLATES),
    },
    "gen_track_b_r12": {
        "label": "Generate: Track-B Rung-1/2 Compositional",
        "backend": "lean",
        "families": list(TB_RUNG1_TEMPLATES) + list(TB_RUNG2_TEMPLATES),
    },
}




_SOUPER_520_CACHE: list[dict[str, Any]] | None = None


def _get_souper_520_rows() -> list[dict[str, Any]]:
    global _SOUPER_520_CACHE
    if _SOUPER_520_CACHE is None:
        _SOUPER_520_CACHE = build_llvm_souper_520_benchmark()
    return [dict(r) for r in _SOUPER_520_CACHE]


def load_dataset_source(
    root_dir: Path,
    key: str,
    cache: dict[str, list[dict[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    """Load a named workbench dataset source (in-memory benchmark or JSONL file)."""
    if cache is not None and key in cache:
        return cache[key]
    spec = WORKBENCH_DATASET_SPECS.get(key)
    rows: list[dict[str, Any]] = []
    if key == "lean_init_30":
        rows = [dict(r) for r in LEAN_INIT_TRANSFER_BENCHMARK]
    elif key == "lean_extended_105":
        rows = [dict(r) for r in LEAN_EXTENDED_TRANSFER_BENCHMARK]
    elif key == "souper_52":
        rows = [dict(r) for r in SOUPER_TRANSFER_BENCHMARK]
    elif key == "souper_520":
        rows = _get_souper_520_rows()
    elif spec is not None and spec["rel_path"]:
        path = root_dir / spec["rel_path"]
        if path.exists():
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        rows.append(json.loads(line))
    if cache is not None:
        cache[key] = rows
    return rows


def list_dataset_problems(
    root_dir: Path,
    source: str,
    *,
    family: str | None = None,
    query: str | None = None,
    limit: int = 80,
    cache: dict[str, list[dict[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    """Filter and format dataset rows for the workbench problem picker."""
    rows = load_dataset_source(root_dir, source, cache=cache)
    out: list[dict[str, Any]] = []
    q = (query or "").strip().lower()
    for idx, r in enumerate(rows):
        if family and r.get("family") != family:
            continue
        if q and q not in r.get("id", "").lower() and q not in " ".join(r.get("setup_cmds", [])).lower():
            continue
        setup = r.get("setup_cmds", [])
        preview_cmd = next((c for c in setup if c.startswith("GOAL ")), setup[0] if setup else "")
        out.append(
            {
                "index": idx,
                "id": r["id"],
                "family": r["family"],
                "preview": pretty_print_cmd(preview_cmd),
            }
        )
        if len(out) >= limit:
            break
    return out


def build_catalog_payload(
    root_dir: Path,
    *,
    checkpoints: list[dict[str, Any]],
    value_heads: list[dict[str, Any]] | None = None,
    cache: dict[str, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Assemble the full `/api/catalog` JSON payload."""
    datasets_payload: dict[str, Any] = {}
    for key, spec in WORKBENCH_DATASET_SPECS.items():
        rows = load_dataset_source(root_dir, key, cache=cache)
        datasets_payload[key] = {
            "label": spec["label"],
            "backend": spec["backend"],
            "count": len(rows),
            "families": sorted({r["family"] for r in rows}),
        }
    return {
        "worked_examples": [
            {
                "id": ex["id"],
                "title": ex["title"],
                "family": ex["family"],
                "backend": ex.get("backend", "track_a"),
                "description": ex["description"],
                "num_walkthrough_steps": len(ex["walkthrough"]),
            }
            for ex in SPEC_WORKED_EXAMPLES
        ],
        "backends": [
            {"id": "track_a", "label": "Track A (Rust Kernel)"},
            {"id": "lean", "label": "Track B (Lean 4 MetaM)"},
        ],
        "datasets": datasets_payload,
        "procedural_sources": WORKBENCH_PROCEDURAL_SOURCES,
        "checkpoints": checkpoints,
        "value_heads": list(value_heads) if value_heads is not None else [],
        "search_strategies": SEARCH_STRATEGIES,
        "default_search_strategy": "ban_escalation",
        "default_max_cmd_tokens": 140,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "vocab": [{"id": i, "text": s} for i, s in enumerate(TOKEN_STRS)],
        "palette_groups": VOCAB_PALETTE_GROUPS,
    }


def resolve_procedural_problem(
    source: str,
    counter: int,
    *,
    family: str | None = None,
    seed: int | None = None,
) -> tuple[dict[str, Any], str]:
    """Sample one procedural Track-A or Track-B problem payload and its default backend."""
    rng = random.Random(int(seed) if seed is not None else random.randint(1, 2**31 - 1))
    if source == "gen_track_a_r1":
        tmpl = family if family in RUNG1_TEMPLATES else rng.choice(RUNG1_TEMPLATES)
        row = sample_rung1_problem(rng, counter, tmpl)
        default_backend = "track_a"
    else:
        all_tb = list(TB_RUNG1_TEMPLATES) + list(TB_RUNG2_TEMPLATES)
        tmpl = family if family in all_tb else rng.choice(all_tb)
        if tmpl in TB_RUNG1_TEMPLATES:
            row = sample_tb_rung1_problem(rng, counter, tmpl)
        else:
            row = sample_tb_rung2_problem(rng, counter, tmpl)
        default_backend = "lean"
    src_label = WORKBENCH_PROCEDURAL_SOURCES[source]["label"]
    walkthrough = [{"cmd": c, "hint": f"Gold step {i + 1}"} for i, c in enumerate(row.get("gold_cmds", []))]
    payload = {
        "id": row["id"],
        "title": f"{row["id"]} ({row["family"]})",
        "family": row["family"],
        "backend": default_backend,
        "description": f"Procedurally generated problem ({src_label} / {row["family"]}).",
        "setup_cmds": list(row["setup_cmds"]),
        "walkthrough": walkthrough,
    }
    return payload, default_backend
