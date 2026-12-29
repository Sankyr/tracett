"""Interactive Local TraceTT Language Workbench HTTP Server & State Manager."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import gc
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
import json
import math
from pathlib import Path
import random
import re
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlparse

import torch
import torch.nn.functional as F
import tracett_core

from tracett_lm.data.segmenter import extract_sft_segments, strip_wit_from_tokens
from tracett_lm.data.track_b import build_track_b_forced_recovery_problems
from tracett_lm.eval.benchmarks.lean_transfer import (
    LEAN_EXTENDED_TRANSFER_BENCHMARK,
    LEAN_INIT_TRANSFER_BENCHMARK,
    PURE_LEAN_TRANSFER_FAMILIES,
)
from tracett_lm.eval.benchmarks.souper import SOUPER_TRANSFER_BENCHMARK
from tracett_lm.eval.benchmarks.spec import SPEC_WORKED_EXAMPLES
from tracett_lm.eval.runner import build_forced_recovery_problems
from tracett_lm.model.checkpoint import load_checkpoint
from tracett_lm.model.decode import (
    amp_context,
    apply_turn0_mask_guards,
    batched_decode_one_turn,
)
from tracett_lm.search import (
    has_surviving_zone2_learn,
    is_pure_lean_problem,
    run_arm_a_best_of_n,
    run_arm_b_ban_escalation,
    run_arm_c_bfs_tree,
)
from tracett_lm.session import make_session, replay_session
from tracett_lm.train.curricula import (
    RUNG1_TEMPLATES,
    TB_RUNG1_TEMPLATES,
    TB_RUNG2_TEMPLATES,
    _build_forced_failure_prefix,
    sample_rung1_problem,
    sample_tb_rung1_problem,
    sample_tb_rung2_problem,
)
from tracett_lm.tokens import (
    BACK_ID,
    BAN_ID,
    BOS_ID,
    EOS_ID,
    FAIL_ID,
    FOCUS_ID,
    NEWLINE_ID,
    PAD_ID,
    TOKEN_STRS,
    VOCAB_PALETTE_GROUPS,
    Z2_ID,
    Z3_ID,
)
from tracett_lm.workbench.pretty import (
    _parse_ok_goal_headers,
    _parse_single_expr,
    _split_top_level,
    parse_three_zone_snapshot,
    pretty_print_cmd,
    pretty_print_code,
    pretty_print_reply,
    pretty_print_term,
    pretty_print_wit_clause,
)


SEARCH_STRATEGIES: list[dict[str, str]] = [
    {
        "id": "best_of_n",
        "label": "Arm A: Best-of-N (Parallel)",
        "description": "Independent attempts (greedy + mixed temperatures), short-circuiting on QED.",
    },
    {
        "id": "ban_escalation",
        "label": "Arm B: BAN Escalation",
        "description": "Single session that rolls back stalled attempts into Zone-2 BAN tombstones.",
    },
    {
        "id": "bfs_tree",
        "label": "Arm C: BFS-Tree (Verifier-Pruned)",
        "description": "Log-prob best-first tree search expanding multiple candidates and pruning dead FAILs.",
    },
]


def _extract_first_wit_val(text: str) -> tuple[str, str] | None:
    """Extract `(var_sigil, raw_val_expr)` from `WIT [ ^0 := <expr> ; ]`."""
    m = re.search(r"WIT\s*\[(.*)\]", text)
    if not m:
        return None
    body = m.group(1).strip()
    parts = [p.strip() for p in body.split(";") if p.strip()]
    if not parts:
        return None
    sp = _split_top_level(parts[0], ":=")
    if sp:
        return sp[0].strip(), sp[1].strip()
    return "^0", parts[0].strip()


def evaluate_wit_counterexample(
    zone1_entries: list[dict[str, Any]],
    zone2_entries: list[dict[str, Any]],
    zone3_entries: list[dict[str, Any]],
    wit_source_text: str,
) -> dict[str, Any] | None:
    """Use a shadow `tracett_core.Session` to evaluate `L0(wit)` vs `run(@k)(wit)` live."""
    extracted = _extract_first_wit_val(wit_source_text)
    if extracted is None:
        return None
    wit_var, wit_val = extracted

    # Collect LEARN cmds from Z1/Z2 and latest STEP @k : (Code ...) from Z3 (or BAN expr!)
    learn_cmds: list[str] = []
    for e in zone1_entries + zone2_entries:
        if e["cmd"].startswith("LEARN "):
            learn_cmds.append(e["cmd"])
    if not learn_cmds:
        return None

    cand_slot = "@0"
    cand_step_cmd: str | None = None
    # Check Z3 for latest Code STEP
    for e in reversed(zone3_entries):
        if e["cmd"].startswith("STEP ") and "(Code " in e["cmd"] and ":= ?" not in e["cmd"]:
            m_slot = re.match(r"STEP\s+(@\d+)\s*:", e["cmd"])
            if m_slot:
                cand_slot = m_slot.group(1)
                cand_step_cmd = e["cmd"]
                break
    # Fallback: if wit_source_text itself is a BAN with a Code expression, materialize it as STEP
    if cand_step_cmd is None and wit_source_text.startswith("BAN "):
        fail_idx = wit_source_text.find(" FAIL ")
        head_part = wit_source_text[4:fail_idx].strip() if fail_idx >= 0 else wit_source_text[4:].strip()
        if "(Code " in head_part and ":= _" not in head_part:
            cand_step_cmd = "STEP " + head_part
            m_slot = re.match(r"(@\d+)\s*:", head_part)
            if m_slot:
                cand_slot = m_slot.group(1)

    try:
        shadow = make_session(learn_cmds, max_turns=32, check_setup=True)
    except ValueError:
        return None
    shadow.step_str("GOAL ?0 : Top")

    res_spec = shadow.step_str(f"EVAL (L0 {wit_val})")
    spec_out_raw = res_spec[4:].strip() if res_spec.startswith("RES ") else None

    cand_out_raw: str | None = None
    if cand_step_cmd is not None:
        if not shadow.step_str(cand_step_cmd).startswith("FAIL"):
            res_cand = shadow.step_str(f"EVAL (run {cand_slot} {wit_val})")
            if res_cand.startswith("RES "):
                cand_out_raw = res_cand[4:].strip()

    if spec_out_raw is None and cand_out_raw is None:
        return None

    return {
        "wit_var": wit_var,
        "wit_raw": wit_val,
        "wit_human": pretty_print_term(_parse_single_expr(wit_val), []),
        "spec_raw": spec_out_raw,
        "spec_human": pretty_print_term(_parse_single_expr(spec_out_raw), []) if spec_out_raw else None,
        "cand_slot": cand_slot,
        "cand_raw": cand_out_raw,
        "cand_human": pretty_print_term(_parse_single_expr(cand_out_raw), []) if cand_out_raw else None,
        "mismatch": bool(spec_out_raw and cand_out_raw and spec_out_raw != cand_out_raw),
    }


# ============================================================================
# Checkpoint Auto-Discovery & Live Model Assistant
# ============================================================================

def _format_arch_preset_badge(n_params: int | None, mcfg: dict[str, Any]) -> str | None:
    """Format a compact architecture & parameter-count badge (e.g. `9.71M 12l_256d`)."""
    nl = mcfg.get("n_layers")
    dm = mcfg.get("d_model")
    if nl is None or dm is None:
        return None
    preset = f"{int(nl)}l_{int(dm)}d"
    if n_params is None:
        return preset
    if n_params >= 1_000_000:
        m = n_params / 1_000_000.0
        if preset == "8l_160d" and 2.8 <= m <= 3.2:
            p_str = "3M"
        elif m >= 10.0:
            p_str = f"{m:.1f}M"
        else:
            p_str = f"{m:.2f}M"
        return f"{p_str} {preset}"
    if n_params >= 1_000:
        return f"{n_params / 1_000.0:.0f}K {preset}"
    return f"{n_params} {preset}"


def infer_checkpoint_metadata(ckpt_path: Path) -> dict[str, Any]:
    """Inspect a `.pt` checkpoint on CPU to detect architecture, params, stage, and native flags."""
    name = ckpt_path.stem
    lower = name.lower()
    is_grpo = "grpo" in lower
    default_strip_wit = "no_wit" in lower or "nowit" in lower
    default_flat_cot = "flat_cot" in lower or "flatcot" in lower
    inferred_backend = (
        "joint_ab"
        if ("joint_ab" in lower or "joint" in lower)
        else "lean"
        if ("track_b" in lower or "lean" in lower)
        else "track_a"
    )

    meta: dict[str, Any] = {
        "name": ckpt_path.name,
        "path": str(ckpt_path),
        "size_mb": round(ckpt_path.stat().st_size / (1024 * 1024), 1),
        "stage": "GRPO" if is_grpo else "SFT",
        "backend": inferred_backend,
        "n_params": None,
        "arch_label": None,
        "use_mudd": True,
        "use_xsa": True,
        "default_strip_wit": default_strip_wit,
        "default_flat_cot": default_flat_cot,
        "default_wit_policy": "none" if default_strip_wit else ("latest_1" if inferred_backend in ("joint_ab", "lean") else "all"),
        "val_loss": None,
        "grpo_step": None,
        "tags": [],
    }
    try:
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        mcfg = raw.get("model_config") or {}
        if "use_mudd" in mcfg:
            meta["use_mudd"] = bool(mcfg["use_mudd"])
        if "use_xsa" in mcfg:
            meta["use_xsa"] = bool(mcfg["use_xsa"])
        if raw.get("backend") in ("track_a", "lean", "joint_ab"):
            meta["backend"] = str(raw["backend"])
        if "strip_wit" in raw:
            meta["default_strip_wit"] = bool(raw["strip_wit"])
        if "flat_cot" in raw:
            meta["default_flat_cot"] = bool(raw["flat_cot"])
        if raw.get("wit_policy") in ("all", "latest_1", "none"):
            meta["default_wit_policy"] = str(raw["wit_policy"])
        elif meta["default_strip_wit"]:
            meta["default_wit_policy"] = "none"
        elif meta["backend"] in ("joint_ab", "lean"):
            meta["default_wit_policy"] = "latest_1"
        if raw.get("val_loss") is not None:
            meta["val_loss"] = round(float(raw["val_loss"]), 4)
        if raw.get("grpo_step") is not None:
            meta["grpo_step"] = int(raw["grpo_step"])
            meta["stage"] = "GRPO"
        sd = raw.get("model_state_dict")
        if isinstance(sd, dict):
            meta["n_params"] = int(sum(int(t.numel()) for t in sd.values() if isinstance(t, torch.Tensor)))
        meta["arch_label"] = _format_arch_preset_badge(meta["n_params"], mcfg)
        del raw
    except Exception:
        pass

    tags: list[str] = [meta["stage"]]
    if meta["arch_label"]:
        tags.append(meta["arch_label"])
    if meta["backend"] == "joint_ab":
        tags.append("Joint A+B")
    elif meta["backend"] == "lean":
        tags.append("Track-B")
    if meta["default_flat_cot"]:
        tags.append("flat_cot")
    elif meta["default_strip_wit"] or meta["default_wit_policy"] == "none":
        tags.append("no_wit")
    elif meta["default_wit_policy"] == "latest_1":
        tags.append("latest_1")
    else:
        tags.append("WIT")

    if not meta["use_mudd"] and not meta["use_xsa"]:
        tags.append("plain")
    elif meta["use_mudd"] and not meta["use_xsa"]:
        tags.append("mudd_only")
    elif not meta["use_mudd"] and meta["use_xsa"]:
        tags.append("xsa_only")
    else:
        tags.append("MUDD+XSA")

    meta["tags"] = tags
    return meta


def discover_checkpoints(checkpoints_dir: str | Path) -> list[dict[str, Any]]:
    p = Path(checkpoints_dir)
    if not p.exists():
        return []
    files = sorted(p.glob("*.pt"), key=lambda x: x.name)
    return [infer_checkpoint_metadata(f) for f in files]


def _safe_detokenize(tokens: list[int]) -> str:
    """Detokenize a token sequence, falling back cleanly if unmasked decoding emits IDs >= 252."""
    if not tokens:
        return ""
    try:
        return tracett_core.py_detokenize(tokens)
    except ValueError:
        return " ".join(
            TOKEN_STRS[int(t)] if 0 <= int(t) < len(TOKEN_STRS) else f"<tok:{int(t)}>"
            for t in tokens
        )


@dataclass
class ModelManager:
    """Manages loading/unloading a single `TraceTTLM` checkpoint cleanly across CPU/CUDA."""

    checkpoints_dir: Path
    loaded_path: str | None = None
    loaded_device: str = "cpu"
    model: Any = None
    ckpt_meta: dict[str, Any] | None = None
    _catalog_cache: list[dict[str, Any]] | None = None

    def list_checkpoints(self, *, refresh: bool = False) -> list[dict[str, Any]]:
        if self._catalog_cache is None or refresh:
            self._catalog_cache = discover_checkpoints(self.checkpoints_dir)
        return self._catalog_cache

    def unload(self) -> None:
        if self.model is not None:
            del self.model
            self.model = None
        self.loaded_path = None
        self.ckpt_meta = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def ensure_loaded(self, ckpt_name_or_path: str, device: str = "cpu") -> Any:
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        target = Path(ckpt_name_or_path)
        if not target.is_absolute():
            cand = self.checkpoints_dir / target
            if cand.exists():
                target = cand
        target_str = str(target.resolve())
        if not target.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_name_or_path}")

        if self.model is not None and self.loaded_path == target_str and self.loaded_device == device:
            return self.model

        self.unload()
        model, raw_meta = load_checkpoint(target, device=device)
        model.eval()
        self.model = model
        self.loaded_path = target_str
        self.loaded_device = device
        self.ckpt_meta = raw_meta
        return self.model

    @torch.inference_mode()
    def predict_next_command(
        self,
        session: Any,
        *,
        flat_history: list[int],
        ckpt_name: str,
        device: str = "cpu",
        temperature: float = 0.0,
        top_p: float = 0.95,
        post_ban_temperature: float | None = None,
        use_mask: bool = True,
        strip_wit: bool = False,
        flat_cot: bool = False,
        max_cmd_tokens: int = 140,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Generate one command from the active checkpoint without mutating `session`."""
        t0 = time.time()
        model = self.ensure_loaded(ckpt_name, device=device)
        dev_obj = torch.device(self.loaded_device)
        max_seq_len = int(model.config.max_seq_len)

        raw_snap = list(session.snapshot_tokens())
        zone3_empty = bool(raw_snap and raw_snap[-1] == Z3_ID)
        prompt = list(flat_history) if flat_cot else list(raw_snap)
        if strip_wit:
            prompt = strip_wit_from_tokens(prompt)
        max_prompt_cap = max(1, max_seq_len - min(max_cmd_tokens, max_seq_len - 1) - 1)
        if len(prompt) > max_prompt_cap:
            prompt = [BOS_ID] + prompt[-(max_prompt_cap - 1) :]

        base_t = float(temperature)
        if post_ban_temperature is not None and (BAN_ID in prompt):
            eff_t = max(base_t, float(post_ban_temperature)) if base_t > 0.0 else float(post_ban_temperature)
        else:
            eff_t = base_t

        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed) if seed is not None else random.randint(1, 2**31 - 1))

        cmds, _, _ = batched_decode_one_turn(
            model,
            [session],
            [prompt],
            [eff_t],
            top_p=top_p,
            max_cmd_tokens=max_cmd_tokens,
            device_obj=dev_obj,
            cpu_gen=gen,
            use_mask=use_mask,
            zone3_empties=[zone3_empty],
            already_trimmed=True,
        )
        cmd_tokens = cmds[0]
        cmd_text = _safe_detokenize(cmd_tokens)
        return {
            "cmd": cmd_text,
            "human": pretty_print_cmd(cmd_text) if cmd_text else "",
            "tokens": cmd_tokens,
            "prompt_tokens": len(prompt),
            "elapsed_ms": round((time.time() - t0) * 1000.0, 1),
            "device": self.loaded_device,
            "use_mask": use_mask,
            "temperature": base_t,
            "effective_temperature": eff_t,
            "top_p": float(top_p),
            "strip_wit": strip_wit,
            "flat_cot": flat_cot,
        }

    @torch.inference_mode()
    def predict_next_token_probs(
        self,
        session: Any,
        *,
        flat_history: list[int],
        prefix_tokens: list[int],
        ckpt_name: str | None = None,
        device: str = "cpu",
        temperature: float = 0.0,
        use_mask: bool = True,
        strip_wit: bool = False,
        flat_cot: bool = False,
        top_k: int = 12,
    ) -> dict[str, Any]:
        """Compute next-token probabilities & Shannon entropy at `prefix_tokens`."""
        if self.model is None:
            if not ckpt_name:
                return {"loaded": False, "top_k": [], "probs": {}, "entropy_nats": None, "entropy_bits": None}
            model = self.ensure_loaded(ckpt_name, device=device)
        else:
            if ckpt_name:
                model = self.ensure_loaded(ckpt_name, device=device)
            else:
                model = self.model

        dev_obj = torch.device(self.loaded_device)
        max_seq_len = int(model.config.max_seq_len)

        raw_snap = list(session.snapshot_tokens())
        zone3_empty = bool(raw_snap and raw_snap[-1] == Z3_ID)
        prompt = list(flat_history) if flat_cot else list(raw_snap)
        if strip_wit:
            prompt = strip_wit_from_tokens(prompt)
        full_seq = prompt + [int(t) for t in prefix_tokens if 0 <= int(t) < tracett_core.USED_VOCAB_SIZE]
        if len(full_seq) > max_seq_len:
            full_seq = [BOS_ID] + full_seq[-(max_seq_len - 1) :]

        inp = torch.tensor([full_seq], dtype=torch.long, device=dev_obj)
        with amp_context(dev_obj):
            logits = model(inp, use_cache=False)
        next_logits = logits[0, -1, :].float().cpu()

        if use_mask:
            mask = list(session.logit_mask(prefix_tokens))
            if not prefix_tokens:
                apply_turn0_mask_guards(session, mask, zone3_empty=zone3_empty)
            if any(mask):
                mask_t = torch.tensor(mask, dtype=torch.bool)
                next_logits = next_logits.masked_fill(~mask_t, float("-inf"))
            else:
                return {
                    "loaded": True,
                    "top_k": [],
                    "probs": {},
                    "entropy_nats": 0.0,
                    "entropy_bits": 0.0,
                    "use_mask": use_mask,
                    "temperature": float(temperature),
                }

        temp_scale = float(temperature) if float(temperature) > 0.0 else 1.0
        scaled = next_logits / temp_scale
        log_probs = F.log_softmax(scaled, dim=-1)
        probs_t = log_probs.exp()
        # Clamp strictly to valid vocab 0..USED_VOCAB_SIZE-1 when presenting
        used_n = int(tracett_core.USED_VOCAB_SIZE)
        p_vals = probs_t[:used_n].tolist()
        lp_vals = log_probs[:used_n].tolist()
        entropy_nats = -sum(p * lp for p, lp in zip(p_vals, lp_vals) if p > 1e-12 and math.isfinite(lp))
        entropy_bits = entropy_nats / math.log(2.0)

        ranked = sorted(range(used_n), key=lambda i: p_vals[i], reverse=True)
        k_lim = max(1, min(32, int(top_k)))
        top_entries = [
            {
                "id": tid,
                "text": TOKEN_STRS[tid],
                "prob": round(float(p_vals[tid]), 5),
            }
            for tid in ranked[:k_lim]
            if p_vals[tid] > 1e-6
        ]
        probs_map = {str(tid): round(float(p_vals[tid]), 4) for tid in range(used_n) if p_vals[tid] >= 0.005}
        return {
            "loaded": True,
            "checkpoint": Path(self.loaded_path).name if self.loaded_path else None,
            "device": self.loaded_device,
            "use_mask": use_mask,
            "temperature": float(temperature),
            "entropy_nats": round(entropy_nats, 4),
            "entropy_bits": round(entropy_bits, 4),
            "top_k": top_entries,
            "probs": probs_map,
        }


# ============================================================================
# Live Workbench Session State & Problem Catalog
# ============================================================================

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


@dataclass
class WorkbenchState:
    """Holds the active `tracett_core.Session`, problem metadata, history, and model manager."""

    root_dir: Path
    checkpoints_dir: Path | None = None
    backend: str = "track_a"
    wit_policy: str = "latest_1"
    max_turns: int = 128
    smt_timeout_ms: int = 5000
    non_mutating_cap: int = 8
    session: Any = None
    problem: dict[str, Any] = field(default_factory=dict)
    flat_history: list[int] = field(default_factory=list)
    turn_log: list[dict[str, Any]] = field(default_factory=list)
    last_event: dict[str, Any] = field(default_factory=dict)
    known_holes: dict[str, dict[str, Any]] = field(default_factory=dict)
    model_manager: ModelManager | None = None
    _datasets_cache: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    _gen_counter: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self) -> None:
        ckpt_dir = self.checkpoints_dir or (self.root_dir / "checkpoints")
        self.model_manager = ModelManager(checkpoints_dir=ckpt_dir)
        self.load_problem(SPEC_WORKED_EXAMPLES[0])

    def _load_dataset_source(self, key: str) -> list[dict[str, Any]]:
        if key not in self._datasets_cache:
            spec = WORKBENCH_DATASET_SPECS.get(key)
            rows: list[dict[str, Any]] = []
            if key == "lean_init_30":
                rows = [dict(r) for r in LEAN_INIT_TRANSFER_BENCHMARK]
            elif key == "lean_extended_105":
                rows = [dict(r) for r in LEAN_EXTENDED_TRANSFER_BENCHMARK]
            elif key == "souper_52":
                rows = [dict(r) for r in SOUPER_TRANSFER_BENCHMARK]
            elif spec is not None and spec["rel_path"]:
                path = self.root_dir / spec["rel_path"]
                if path.exists():
                    with path.open("r", encoding="utf-8") as f:
                        for line in f:
                            line = line.strip()
                            if line:
                                rows.append(json.loads(line))
            self._datasets_cache[key] = rows
        return self._datasets_cache[key]

    def get_catalog(self) -> dict[str, Any]:
        datasets_payload: dict[str, Any] = {}
        for key, spec in WORKBENCH_DATASET_SPECS.items():
            rows = self._load_dataset_source(key)
            datasets_payload[key] = {
                "label": spec["label"],
                "backend": spec["backend"],
                "count": len(rows),
                "families": sorted({r["family"] for r in rows}),
            }
        assert self.model_manager is not None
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
            "checkpoints": self.model_manager.list_checkpoints(),
            "search_strategies": SEARCH_STRATEGIES,
            "default_search_strategy": "ban_escalation",
            "default_max_cmd_tokens": 140,
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "vocab": [{"id": i, "text": s} for i, s in enumerate(TOKEN_STRS)],
            "palette_groups": VOCAB_PALETTE_GROUPS,
        }

    def list_dataset_problems(
        self,
        source: str,
        *,
        family: str | None = None,
        query: str | None = None,
        limit: int = 80,
    ) -> list[dict[str, Any]]:
        rows = self._load_dataset_source(source)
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

    def load_problem_by_ref(
        self,
        *,
        source: str,
        problem_id: str | None = None,
        family: str | None = None,
        random_pick: bool = False,
        setup_cmds: list[str] | None = None,
        title: str | None = None,
        backend: str | None = None,
        wit_policy: str | None = None,
        max_turns: int | None = None,
        smt_timeout_ms: int | None = None,
        non_mutating_cap: int | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        sess_kwargs = {
            "wit_policy": wit_policy,
            "max_turns": max_turns,
            "smt_timeout_ms": smt_timeout_ms,
            "non_mutating_cap": non_mutating_cap,
        }
        if source == "spec":
            match = next((ex for ex in SPEC_WORKED_EXAMPLES if ex["id"] == problem_id), SPEC_WORKED_EXAMPLES[0])
            return self.load_problem(match, backend=backend, **sess_kwargs)

        if source == "custom":
            cmds = [c.strip() for c in (setup_cmds or []) if c.strip()]
            if not cmds:
                raise ValueError("Provide at least one setup command (e.g. LEARN L0 ... and GOAL ?0 ...).")
            eff_backend = backend or "track_a"
            return self.load_problem(
                {
                    "id": "custom",
                    "title": title or "Custom Problem",
                    "family": "custom",
                    "backend": eff_backend,
                    "description": f"User-authored TraceTT v11 setup commands ({eff_backend}).",
                    "setup_cmds": cmds,
                    "walkthrough": [],
                },
                backend=eff_backend,
                **sess_kwargs,
            )

        if source in WORKBENCH_PROCEDURAL_SOURCES:
            self._gen_counter += 1
            rng = random.Random(int(seed) if seed is not None else random.randint(1, 2**31 - 1))
            if source == "gen_track_a_r1":
                tmpl = family if family in RUNG1_TEMPLATES else rng.choice(RUNG1_TEMPLATES)
                row = sample_rung1_problem(rng, self._gen_counter, tmpl)
                default_backend = "track_a"
                src_label = WORKBENCH_PROCEDURAL_SOURCES[source]["label"]
            else:
                all_tb = list(TB_RUNG1_TEMPLATES) + list(TB_RUNG2_TEMPLATES)
                tmpl = family if family in all_tb else rng.choice(all_tb)
                if tmpl in TB_RUNG1_TEMPLATES:
                    row = sample_tb_rung1_problem(rng, self._gen_counter, tmpl)
                else:
                    row = sample_tb_rung2_problem(rng, self._gen_counter, tmpl)
                default_backend = "lean"
                src_label = WORKBENCH_PROCEDURAL_SOURCES[source]["label"]
            walkthrough = [{"cmd": c, "hint": f"Gold step {i + 1}"} for i, c in enumerate(row.get("gold_cmds", []))]
            return self.load_problem(
                {
                    "id": row["id"],
                    "title": f"{row['id']} ({row['family']})",
                    "family": row["family"],
                    "backend": default_backend,
                    "description": f"Procedurally generated problem ({src_label} / {row['family']}).",
                    "setup_cmds": list(row["setup_cmds"]),
                    "walkthrough": walkthrough,
                },
                backend=backend or default_backend,
                **sess_kwargs,
            )

        spec = WORKBENCH_DATASET_SPECS.get(source)
        if spec is None:
            raise ValueError(f"Unknown problem source: {source!r}")
        rows = self._load_dataset_source(source)
        pool = [r for r in rows if not family or r.get("family") == family]
        if not pool:
            raise ValueError(f"No problems found in {source} for family={family!r}")
        if random_pick:
            row = random.choice(pool)
        else:
            row = next((r for r in pool if r["id"] == problem_id), pool[0])
        walkthrough = [{"cmd": c, "hint": f"Gold step {i + 1}"} for i, c in enumerate(row.get("gold_cmds", []))]
        default_backend = str(row.get("backend") or spec["backend"] or "track_a")
        return self.load_problem(
            {
                "id": row["id"],
                "title": f"{row['id']} ({row['family']})",
                "family": row["family"],
                "backend": default_backend,
                "description": f"Held-out problem from {spec['label']} / {row['family']}.",
                "setup_cmds": list(row["setup_cmds"]),
                "walkthrough": walkthrough,
            },
            backend=backend or default_backend,
            **sess_kwargs,
        )

    def load_problem(
        self,
        prob: dict[str, Any],
        *,
        backend: str | None = None,
        wit_policy: str | None = None,
        max_turns: int | None = None,
        smt_timeout_ms: int | None = None,
        non_mutating_cap: int | None = None,
    ) -> dict[str, Any]:
        eff_backend = backend or prob.get("backend") or "track_a"
        if eff_backend not in ("track_a", "lean"):
            raise ValueError(f"Unsupported backend {eff_backend!r} (expected 'track_a' or 'lean').")
        eff_wit = wit_policy if wit_policy is not None else self.wit_policy
        if eff_wit not in ("all", "latest_1", "none") and not (eff_wit.startswith("latest_") and eff_wit[7:].isdigit()):
            raise ValueError(f"Unsupported wit_policy {eff_wit!r} (expected 'latest_1', 'all', or 'none').")
        eff_max_turns = max(8, min(1024, int(max_turns if max_turns is not None else self.max_turns)))
        eff_smt_ms = max(250, min(60000, int(smt_timeout_ms if smt_timeout_ms is not None else self.smt_timeout_ms)))
        eff_non_mut = max(1, min(64, int(non_mutating_cap if non_mutating_cap is not None else self.non_mutating_cap)))
        try:
            sess = make_session(
                max_turns=eff_max_turns,
                smt_timeout_ms=eff_smt_ms,
                non_mutating_cap=eff_non_mut,
                backend=eff_backend,
                wit_policy=eff_wit,
            )
        except Exception as exc:
            if eff_backend == "lean":
                raise RuntimeError(
                    f"Failed to initialize Lean 4 backend: {exc} "
                    "(ensure Lean 4 is installed and built via `cd lean && lake build`)."
                ) from exc
            raise
        known_holes: dict[str, dict[str, Any]] = {}
        for cmd in prob["setup_cmds"]:
            rep = sess.step_str(cmd)
            if rep.startswith("FAIL"):
                raise ValueError(f"Setup command failed on backend={eff_backend!r}: {cmd!r} -> {rep!r}")
            if cmd.startswith("GOAL "):
                sp = _split_top_level(cmd[5:].strip(), ":")
                if sp:
                    hid, gty = sp
                    known_holes[hid.strip()] = {
                        "id": hid.strip(),
                        "goal": gty.strip(),
                        "human": pretty_print_term(_parse_single_expr(gty.strip()), []),
                        "ctx": [],
                        "status": "open",
                    }
        self.backend = eff_backend
        self.wit_policy = eff_wit
        self.max_turns = eff_max_turns
        self.smt_timeout_ms = eff_smt_ms
        self.non_mutating_cap = eff_non_mut
        self.session = sess
        self.problem = {**prob, "backend": eff_backend}
        self.flat_history = list(sess.snapshot_tokens())
        self.turn_log = []
        self.known_holes = known_holes
        kernel_label = "Lean 4 MetaM" if eff_backend == "lean" else "Rust Track-A"
        self.last_event = {
            "kind": "init",
            "title": f"Problem loaded into Zone 1 ({kernel_label}, wit={eff_wit})",
            "detail": prob.get("description", "Ready for your first command or a model suggestion."),
            "flash_z3": False,
            "pop_z2": False,
            "wit_eval": None,
        }
        return self.get_state()

    def reset(
        self,
        *,
        wit_policy: str | None = None,
        max_turns: int | None = None,
        smt_timeout_ms: int | None = None,
        non_mutating_cap: int | None = None,
    ) -> dict[str, Any]:
        return self.load_problem(
            self.problem,
            backend=self.backend,
            wit_policy=wit_policy,
            max_turns=max_turns,
            smt_timeout_ms=smt_timeout_ms,
            non_mutating_cap=non_mutating_cap,
        )

    def undo_turn(self) -> dict[str, Any]:
        """UI Undo: replay `turn_log[:-1]` cleanly from setup without emitting a kernel `BACK`."""
        if not self.turn_log:
            return self.get_state()
        prev_cmds = [t["cmd"] for t in self.turn_log[:-1]]
        undone_cmd = self.turn_log[-1]["cmd"]
        # Validate clean replay via `replay_session` and step through `execute_command` to rebuild UI metadata
        _ = replay_session(
            self.problem.get("setup_cmds", []),
            prev_cmds,
            backend=self.backend,
            wit_policy=self.wit_policy,
            max_turns=self.max_turns,
            smt_timeout_ms=self.smt_timeout_ms,
            non_mutating_cap=self.non_mutating_cap,
        )
        self.reset()
        for cmd in prev_cmds:
            self.execute_command(cmd_str=cmd)
        self.last_event = {
            "kind": "warn",
            "title": f"Undid last turn (UI replay to turn {len(prev_cmds)})",
            "cmd": undone_cmd,
            "cmd_human": pretty_print_cmd(undone_cmd),
            "reply": "",
            "reply_human": "",
            "detail": f"Removed `{undone_cmd}` from session history without emitting a kernel BACK.",
            "elapsed_ms": 0.0,
            "flash_z3": False,
            "pop_z2": False,
            "wit_eval": None,
        }
        return self.get_state()

    def seed_failures(self, k_fail: int, *, seed: int = 42) -> dict[str, Any]:
        """Inject `k_fail` kernel-verified `FAIL -> BACK -> BAN` rounds into the active problem."""
        k_int = int(k_fail)
        if k_int < 0 or k_int > 4:
            raise ValueError("k_fail must be in {0, 1, 2, 3, 4}")
        if k_int == 0:
            return {"k_fail_requested": 0, "seeded_cmds": [], "state": self.reset()}

        gold_cmds = [w["cmd"] for w in self.problem.get("walkthrough", []) if w.get("cmd")]
        prob_row = {
            "id": str(self.problem.get("id") or "workbench"),
            "family": str(self.problem.get("family") or "custom"),
            "setup_cmds": list(self.problem.get("setup_cmds") or []),
            "gold_cmds": gold_cmds,
        }
        seeded_cmds: list[str] = []
        if self.backend == "track_a":
            if gold_cmds:
                built = build_forced_recovery_problems(
                    problems_override=[prob_row],
                    n_problems=1,
                    n_failures=k_int,
                    seed=seed,
                )
                if built:
                    seeded_cmds = list(built[0]["post_back_cmds"])
            if not seeded_cmds:
                seeded_cmds = _build_forced_failure_prefix(
                    prob_row,
                    backend="track_a",
                    rng=random.Random(seed),
                    wit_policy=self.wit_policy,
                    max_bans=k_int,
                )
        else:
            if gold_cmds:
                built_tb = build_track_b_forced_recovery_problems(
                    [prob_row], n_failures=k_int, max_per_family=1
                )
                if built_tb:
                    seeded_cmds = list(built_tb[0]["forced_prefix_cmds"])
            if not seeded_cmds:
                seeded_cmds = _build_forced_failure_prefix(
                    prob_row,
                    backend="lean",
                    rng=random.Random(seed),
                    wit_policy=self.wit_policy,
                    max_bans=k_int,
                )

        if not seeded_cmds:
            raise ValueError(
                f"Could not synthesize {k_int} kernel-verified forced failure(s) for {prob_row['id']}."
            )

        self.reset()
        for cmd in seeded_cmds:
            self.execute_command(cmd_str=cmd)
        self.last_event["title"] = f"Seeded {k_int} Forced Failure(s) ({len(seeded_cmds)} turns)"
        self.last_event["detail"] = (
            f"Injected {len(seeded_cmds)} kernel-verified failure/rollback turns (wit_policy={self.wit_policy})."
        )
        return {"k_fail_requested": k_int, "seeded_cmds": seeded_cmds, "state": self.get_state()}

    def export_trace(self) -> dict[str, Any]:
        """Return canonical v11 command list, plain-text transcript, and JSON summary."""
        setup_cmds = list(self.problem.get("setup_cmds") or [])
        solver_cmds = [t["cmd"] for t in self.turn_log]
        all_cmds = setup_cmds + solver_cmds
        return {
            "problem_id": self.problem.get("id", ""),
            "title": self.problem.get("title", ""),
            "family": self.problem.get("family", ""),
            "backend": self.backend,
            "wit_policy": self.wit_policy,
            "succeeded": bool(self.session.succeeded),
            "terminated": bool(self.session.terminated),
            "tracked_axiom_count": int(self.session.tracked_axiom_count),
            "setup_cmds": setup_cmds,
            "solver_cmds": solver_cmds,
            "all_cmds": all_cmds,
            "canonical_text": "\n".join(all_cmds) + ("\n" if all_cmds else ""),
            "snapshot_text": self.session.snapshot_text(),
            "turn_log": list(self.turn_log),
        }

    def get_sft_segments(self) -> dict[str, Any]:
        """Extract Stage-1 SFT segments & per-token loss weights once the session reaches QED."""
        if not self.session.succeeded:
            raise ValueError("Reach QED (succeeded=True) before inspecting SFT segments and loss weights.")
        all_cmds = list(self.problem.get("setup_cmds") or []) + [t["cmd"] for t in self.turn_log]
        segs = extract_sft_segments(
            all_cmds,
            rolled_back_weight=0.0,
            trace_format="three_zone",
            backend=self.backend,
            wit_policy=self.wit_policy,
        )
        formatted_segs: list[dict[str, Any]] = []
        total_toks = 0
        sup_toks = 0
        for idx, (toks, wts) in enumerate(segs):
            seg_sup = sum(1 for w in wts if w > 0.0)
            total_toks += len(toks)
            sup_toks += seg_sup
            formatted_segs.append(
                {
                    "index": idx,
                    "num_tokens": len(toks),
                    "supervised_tokens": seg_sup,
                    "tokens": [
                        {
                            "id": int(t),
                            "text": TOKEN_STRS[int(t)] if 0 <= int(t) < len(TOKEN_STRS) else f"<{t}>",
                            "weight": round(float(w), 3),
                        }
                        for t, w in zip(toks, wts)
                    ],
                }
            )
        return {
            "backend": self.backend,
            "wit_policy": self.wit_policy,
            "num_segments": len(formatted_segs),
            "total_tokens": total_toks,
            "supervised_tokens": sup_toks,
            "segments": formatted_segs,
        }

    def run_model_search(
        self,
        *,
        ckpt_name: str,
        strategy: str = "ban_escalation",
        budget: int = 64,
        device: str = "cpu",
        wit_policy: str | None = None,
        strip_wit: bool = False,
        branch_factor: int = 4,
        max_turns: int = 16,
        max_cmd_tokens: int = 140,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Run one of the Phase 6.2 test-time search arms on the loaded problem and replay if solved."""
        assert self.model_manager is not None
        if strategy not in ("best_of_n", "ban_escalation", "bfs_tree"):
            raise ValueError(
                f"Unknown search strategy {strategy!r} (expected 'best_of_n', 'ban_escalation', or 'bfs_tree')."
            )
        eff_budget = max(4, min(512, int(budget)))
        eff_branch = max(2, min(8, int(branch_factor)))
        eff_max_turns = max(4, min(32, int(max_turns)))
        eff_max_cmd_toks = max(16, min(160, int(max_cmd_tokens)))
        eff_wit = wit_policy if wit_policy in ("all", "latest_1", "none") else ("none" if strip_wit else self.wit_policy)
        eff_seed = int(seed) if seed is not None else random.randint(1, 2**31 - 1)

        model = self.model_manager.ensure_loaded(ckpt_name, device=device)
        eff_device = self.model_manager.loaded_device

        prob = {
            "id": str(self.problem.get("id") or "workbench"),
            "family": str(self.problem.get("family") or "custom"),
            "setup_cmds": list(self.problem.get("setup_cmds") or []),
        }
        if not prob["setup_cmds"]:
            raise ValueError("No problem loaded to search.")

        t0 = time.time()
        if strategy == "best_of_n":
            if eff_budget <= 16:
                k_ladder: tuple[int, ...] = (1, 4)
            elif eff_budget <= 64:
                k_ladder = (1, 4, 16)
            else:
                k_ladder = (1, 4, 16, 64)
            rep = run_arm_a_best_of_n(
                model,
                [prob],
                backend=self.backend,
                wit_policy=eff_wit,
                k_ladder=k_ladder,
                budgets=(eff_budget,),
                max_turns=eff_max_turns,
                max_cmd_tokens=eff_max_cmd_toks,
                batch_episodes=16,
                stop_at_budget=True,
                device=eff_device,
                seed=eff_seed,
            )
        elif strategy == "ban_escalation":
            rep = run_arm_b_ban_escalation(
                model,
                [prob],
                backend=self.backend,
                wit_policy=eff_wit,
                budgets=(eff_budget,),
                attempt_turns=min(12, eff_max_turns),
                max_cmd_tokens=eff_max_cmd_toks,
                batch_problems=1,
                device=eff_device,
                seed=eff_seed,
            )
        else:
            rep = run_arm_c_bfs_tree(
                model,
                [prob],
                backend=self.backend,
                wit_policy=eff_wit,
                budgets=(eff_budget,),
                branch_factor=eff_branch,
                max_depth=eff_max_turns,
                max_cmd_tokens=eff_max_cmd_toks,
                batch_problems=1,
                device=eff_device,
                seed=eff_seed,
            )

        elapsed_s = round(time.time() - t0, 3)
        outcome = rep["problem_outcomes"][0]
        passed = bool(outcome.get("passed"))
        win_toks = outcome.get("winning_cmd_tokens")
        replayed_turns = 0

        if passed and win_toks:
            self.reset(wit_policy=eff_wit)
            for cmd_toks in win_toks:
                self.execute_command(cmd_tokens=cmd_toks)
                replayed_turns += 1
            if self.last_event:
                self.last_event["detail"] = (
                    f"{self.last_event.get('detail', '')} "
                    f"(Found via {strategy} in {outcome.get('steps_to_solve')} kernel steps, {elapsed_s}s; "
                    f"replayed {replayed_turns} turns.)"
                ).strip()

        win_snap = outcome.get("winning_snapshot")
        if win_snap is not None:
            solved_used_learn = has_surviving_zone2_learn(win_snap)
        else:
            solved_used_learn = bool(outcome.get("solved_used_learn", False))

        search_summary = {
            "strategy": strategy,
            "budget": eff_budget,
            "wit_policy": eff_wit,
            "device": eff_device,
            "passed": passed,
            "steps_to_solve": outcome.get("steps_to_solve"),
            "total_steps": int(outcome.get("total_steps", 0)),
            "total_gen_tokens": int(outcome.get("total_gen_tokens", 0)),
            "elapsed_s": elapsed_s,
            "attempt_solved": outcome.get("attempt_solved"),
            "ban_escalations": outcome.get("ban_escalations"),
            "nodes_expanded": outcome.get("nodes_expanded"),
            "pruned_fails": outcome.get("pruned_fails"),
            "pure_tracked_axioms": int(outcome.get("pure_tracked_axioms", 0)),
            "solved_used_learn": bool(solved_used_learn),
            "solved_used_eval": bool(outcome.get("solved_used_eval", False)),
            "solved_used_wit_probe": bool(outcome.get("solved_used_wit_probe", False)),
            "dup_ban_count": int(outcome.get("dup_ban_count", 0)),
            "eval_calls": int(outcome.get("eval_calls", 0)),
            "learn_calls": int(outcome.get("learn_calls", 0)),
            "winning_cmds": outcome.get("winning_cmds"),
            "replayed_turns": replayed_turns,
        }
        return {"search": search_summary, "state": self.get_state()}

    def execute_command(self, cmd_str: str | None = None, cmd_tokens: list[int] | None = None) -> dict[str, Any]:
        t0 = time.time()
        focus_before = self.session.focus
        if cmd_tokens is not None:
            toks = [int(t) for t in cmd_tokens if int(t) != NEWLINE_ID]
            cmd_text = _safe_detokenize(toks)
            rep_raw, rep_text = self.session.step_tokens(toks)
            rep_toks = list(rep_raw)
        else:
            raw = (cmd_str or "").strip()
            if not raw:
                raise ValueError("Empty command")
            cmd_text = raw
            try:
                toks = list(tracett_core.py_tokenize(raw))
                rep_raw, rep_text = self.session.step_tokens(toks)
                rep_toks = list(rep_raw)
            except ValueError:
                # Let kernel return canonical FAIL E_TERM if surface text fails tokenization
                rep_text = self.session.step_str(raw)
                toks = []
                rep_toks = list(tracett_core.py_tokenize(rep_text))

        dt_ms = round((time.time() - t0) * 1000.0, 2)
        if toks:
            self.flat_history.extend(toks)
            self.flat_history.append(NEWLINE_ID)
            self.flat_history.extend(rep_toks)
            self.flat_history.append(NEWLINE_ID)

        snap_parsed = parse_three_zone_snapshot(list(self.session.snapshot_tokens()))
        is_back = bool(rep_text.startswith("BAN "))
        is_fail = bool(rep_text.startswith("FAIL "))
        is_res = bool(rep_text.startswith("RES "))
        is_qed = bool(self.session.succeeded)

        # Update known_holes cleanly
        if is_back:
            # Rebuild known holes from Zone-1 GOAL + surviving Zone-3 OK [...] replies
            self._rebuild_known_holes(snap_parsed)
        else:
            spawned = _parse_ok_goal_headers(rep_text)
            if rep_text.startswith("OK"):
                # Mark hole refined/closed by TRY / CALL ?h / INTRO / IND / RW / UNFOLD
                m_try = re.match(r"(?:TRY|CALL)\s+(\?\d+)\s*:=", cmd_text)
                if m_try and m_try.group(1) in self.known_holes:
                    self.known_holes[m_try.group(1)]["status"] = "solved"
                elif cmd_text == "INTRO" or cmd_text.startswith(("IND ", "RW ", "UNFOLD ")):
                    if focus_before is not None and f"?{focus_before}" in self.known_holes:
                        self.known_holes[f"?{focus_before}"]["status"] = "solved"
            for g in spawned:
                self.known_holes[g["id"]] = {**g, "status": "open"}
            if is_qed:
                for h in self.known_holes.values():
                    h["status"] = "solved"

        wit_eval = None
        if self.backend == "track_a" and "WIT [" in rep_text:
            wit_eval = evaluate_wit_counterexample(
                snap_parsed["zone1"], snap_parsed["zone2"], snap_parsed["zone3"], rep_text
            )

        kind = "ok" if (is_qed or rep_text.startswith("OK") or is_res) else "warn" if is_back else "fail"
        title = (
            f"Session Succeeded — QED ({self.session.tracked_axiom_count} tracked axioms)"
            if is_qed
            else f"BACK Truncation → BAN Recorded ({dt_ms} ms)"
            if is_back
            else f"Kernel / Oracle Refutation ({dt_ms} ms)"
            if is_fail
            else f"EVAL Result ({dt_ms} ms)"
            if is_res
            else f"Command Accepted ({dt_ms} ms)"
        )
        self.last_event = {
            "kind": kind,
            "title": title,
            "cmd": cmd_text,
            "cmd_human": pretty_print_cmd(cmd_text),
            "reply": rep_text,
            "reply_human": pretty_print_reply(rep_text),
            "detail": pretty_print_reply(rep_text),
            "elapsed_ms": dt_ms,
            "flash_z3": is_back,
            "pop_z2": bool(is_back and len(snap_parsed["zone3"]) == 0),
            "wit_eval": wit_eval,
        }
        self.turn_log.append(
            {
                "turn": len(self.turn_log) + 1,
                "cmd": cmd_text,
                "reply": rep_text,
                "elapsed_ms": dt_ms,
            }
        )
        return self.get_state()

    def _rebuild_known_holes(self, snap_parsed: dict[str, Any]) -> None:
        holes: dict[str, dict[str, Any]] = {}
        for e in snap_parsed["zone1"]:
            if e["cmd"].startswith("GOAL "):
                sp = _split_top_level(e["cmd"][5:].strip(), ":")
                if sp:
                    hid, gty = sp
                    holes[hid.strip()] = {
                        "id": hid.strip(),
                        "goal": gty.strip(),
                        "human": pretty_print_term(_parse_single_expr(gty.strip()), []),
                        "ctx": [],
                        "status": "open",
                    }
        for e in snap_parsed["zone3"]:
            if e["kind"] != "turn":
                continue
            spawned = _parse_ok_goal_headers(e["reply"])
            if e["reply"].startswith("OK"):
                m_try = re.match(r"(?:TRY|CALL)\s+(\?\d+)\s*:=", e["cmd"])
                if m_try and m_try.group(1) in holes:
                    holes[m_try.group(1)]["status"] = "solved"
                elif e["cmd"] == "INTRO" or e["cmd"].startswith(("IND ", "RW ", "UNFOLD ")):
                    for hid, h in holes.items():
                        if h["status"] == "open":
                            h["status"] = "solved"
                            break
            for g in spawned:
                holes[g["id"]] = {**g, "status": "open"}
        self.known_holes = holes

    def _build_scope_entries(self, snap_parsed: dict[str, Any]) -> list[dict[str, Any]]:
        scope: list[dict[str, Any]] = []
        # 1. Global / mid-branch L* lemmas from Zone 1 & Zone 2
        for e in snap_parsed["zone1"] + snap_parsed["zone2"]:
            if e["cmd"].startswith("LEARN "):
                sp_a = _split_top_level(e["cmd"][6:].strip(), ":=")
                if sp_a:
                    sp_c = _split_top_level(sp_a[0], ":")
                    sigil = sp_c[0].strip() if sp_c else sp_a[0]
                    ty = pretty_print_term(_parse_single_expr(sp_c[1]), []) if sp_c else ""
                    scope.append({"sigil": sigil, "kind": "Lemma", "type": ty, "desc": e["human"]})
        # 2. Live @k slots in Zone 3
        for e in snap_parsed["zone3"]:
            if e["kind"] == "turn" and e["cmd"].startswith("STEP ") and e["reply"].startswith("OK"):
                sp_a = _split_top_level(e["cmd"][5:].strip(), ":=")
                if sp_a:
                    sp_c = _split_top_level(sp_a[0], ":")
                    sigil = sp_c[0].strip() if sp_c else sp_a[0]
                    ty = pretty_print_term(_parse_single_expr(sp_c[1]), []) if sp_c else ""
                    scope.append({"sigil": sigil, "kind": "Slot", "type": ty, "desc": e["human"]})
        # 3. Context variables $j on focused hole
        focus_id = self.session.focus
        if focus_id is not None:
            fh = self.known_holes.get(f"?{focus_id}")
            if fh:
                for idx, centry in enumerate(fh.get("ctx", [])):
                    sp_c = _split_top_level(centry, ":")
                    if sp_c:
                        sigil = sp_c[0].strip()
                        raw_ty = sp_c[1].strip()
                    else:
                        sigil = f"${idx}"
                        raw_ty = centry
                    scope.append(
                        {
                            "sigil": sigil,
                            "kind": "Ctx Var",
                            "type": raw_ty,
                            "desc": pretty_print_term(_parse_single_expr(raw_ty), []),
                        }
                    )
        # 4. Open holes ?h
        for hid, h in sorted(self.known_holes.items(), key=lambda kv: int(kv[0][1:]) if kv[0][1:].isdigit() else 99):
            if h["status"] == "open":
                is_f = focus_id is not None and hid == f"?{focus_id}"
                scope.append(
                    {
                        "sigil": hid,
                        "kind": "Focus Hole" if is_f else "Open Hole",
                        "type": h["goal"][:44] + ("…" if len(h["goal"]) > 44 else ""),
                        "desc": h["human"],
                    }
                )
        # 5. Latest WIT witness ^0 (if present in last event or latest Zone-2 BAN)
        wit_src = self.last_event.get("reply", "")
        if "WIT [" not in wit_src and snap_parsed["zone2"]:
            wit_src = snap_parsed["zone2"][-1]["cmd"]
        ex_wit = _extract_first_wit_val(wit_src)
        if ex_wit:
            w_var, w_val = ex_wit
            scope.append(
                {
                    "sigil": w_var,
                    "kind": "Witness",
                    "type": w_val,
                    "desc": f"Counterexample value = {pretty_print_term(_parse_single_expr(w_val), [])}",
                }
            )
        return scope

    def get_mask(self, prefix_tokens: list[int] | None = None, prefix_text: str | None = None) -> dict[str, Any]:
        toks: list[int] = []
        lex_error: str | None = None
        if prefix_tokens is not None:
            toks = [int(t) for t in prefix_tokens if 0 <= int(t) < tracett_core.USED_VOCAB_SIZE]
        elif prefix_text:
            try:
                toks = list(tracett_core.py_tokenize(prefix_text))
            except ValueError as exc:
                lex_error = str(exc)
                toks = []

        if lex_error is not None:
            return {
                "prefix_tokens": [],
                "prefix_text": prefix_text or "",
                "legal_ids": [],
                "legal_count": 0,
                "lex_error": lex_error,
            }

        mask = list(self.session.logit_mask(toks))
        legal_ids = [i for i in range(tracett_core.USED_VOCAB_SIZE) if mask[i]]
        return {
            "prefix_tokens": toks,
            "prefix_text": tracett_core.py_detokenize(toks) if toks else "",
            "legal_ids": legal_ids,
            "legal_count": len(legal_ids),
            "lex_error": None,
        }

    def get_state(self) -> dict[str, Any]:
        snap_toks = list(self.session.snapshot_tokens())
        snap_parsed = parse_three_zone_snapshot(snap_toks)
        focus_id = self.session.focus

        holes_list: list[dict[str, Any]] = []
        for hid, h in sorted(self.known_holes.items(), key=lambda kv: int(kv[0][1:]) if kv[0][1:].isdigit() else 99):
            is_f = focus_id is not None and hid == f"?{focus_id}"
            status = "solved" if self.session.succeeded else ("open" if is_f else h["status"])
            holes_list.append({**h, "focus": is_f, "status": status})

        # Next suggested walkthrough hint (if problem has walkthrough steps)
        wt = self.problem.get("walkthrough", [])
        next_hint = None
        if wt and not self.session.succeeded:
            idx = min(len(self.turn_log), len(wt) - 1)
            next_hint = {"index": idx, "total": len(wt), **wt[idx]}

        assert self.model_manager is not None
        pure_lean = is_pure_lean_problem(self.problem, self.backend)
        ax_cnt = int(self.session.tracked_axiom_count)
        if self.backend == "lean":
            if pure_lean:
                if ax_cnt > 0:
                    axiom_audit = "pure_violated"
                elif self.session.succeeded:
                    axiom_audit = "pure_0ax"
                else:
                    axiom_audit = "pure_pending"
            else:
                axiom_audit = "hybrid_allowed"
        else:
            axiom_audit = "track_a"

        return {
            "backend": self.backend,
            "wit_policy": self.wit_policy,
            "session_config": {
                "wit_policy": self.wit_policy,
                "max_turns": self.max_turns,
                "smt_timeout_ms": self.smt_timeout_ms,
                "non_mutating_cap": self.non_mutating_cap,
            },
            "problem": {
                "id": self.problem.get("id", ""),
                "title": self.problem.get("title", ""),
                "family": self.problem.get("family", ""),
                "backend": self.problem.get("backend", self.backend),
                "description": self.problem.get("description", ""),
                "setup_cmds": self.problem.get("setup_cmds", []),
                "walkthrough_len": len(wt),
            },
            "next_hint": next_hint,
            "turn": len(self.turn_log),
            "turn_log": list(self.turn_log),
            "total_kernel_turns": int(self.session.total_turns),
            "focus": focus_id,
            "succeeded": bool(self.session.succeeded),
            "terminated": bool(self.session.terminated),
            "tracked_axiom_count": ax_cnt,
            "pure_lean_problem": pure_lean,
            "axiom_audit": axiom_audit,
            "snapshot": snap_parsed,
            "snapshot_text": self.session.snapshot_text(),
            "holes": holes_list,
            "scope": self._build_scope_entries(snap_parsed),
            "last_event": self.last_event,
            "mask_empty": self.get_mask([]),
            "loaded_model": {
                "path": self.model_manager.loaded_path,
                "name": Path(self.model_manager.loaded_path).name if self.model_manager.loaded_path else None,
                "device": self.model_manager.loaded_device,
            },
        }


# ============================================================================
# Stdlib HTTP Server & JSON API
# ============================================================================

def load_static_asset(filename: str) -> bytes:
    """Load a static UI asset from `tracett_lm.workbench.static`."""
    return resources.files("tracett_lm.workbench").joinpath("static", filename).read_bytes()


def make_workbench_handler(state: WorkbenchState) -> type[BaseHTTPRequestHandler]:
    html_bytes = load_static_asset("index.html")
    css_bytes = load_static_asset("styles.css")
    js_bytes = load_static_asset("app.js")

    class WorkbenchHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            # Keep terminal output clean unless verbose
            return

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)

            try:
                if path in ("/", "/index.html"):
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(html_bytes)))
                    self.end_headers()
                    self.wfile.write(html_bytes)
                    return

                if path == "/static/styles.css":
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/css; charset=utf-8")
                    self.send_header("Content-Length", str(len(css_bytes)))
                    self.end_headers()
                    self.wfile.write(css_bytes)
                    return

                if path == "/static/app.js":
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/javascript; charset=utf-8")
                    self.send_header("Content-Length", str(len(js_bytes)))
                    self.end_headers()
                    self.wfile.write(js_bytes)
                    return

                if path == "/api/catalog":
                    with state._lock:
                        self._send_json(state.get_catalog())
                    return

                if path == "/api/state":
                    with state._lock:
                        self._send_json(state.get_state())
                    return

                if path == "/api/problems":
                    source = qs.get("source", ["sft_v1"])[0]
                    family = qs.get("family", [None])[0] or None
                    query = qs.get("q", [None])[0] or None
                    limit = int(qs.get("limit", ["80"])[0])
                    with state._lock:
                        items = state.list_dataset_problems(source, family=family, query=query, limit=limit)
                    self._send_json({"source": source, "items": items})
                    return

                if path == "/api/session/export":
                    with state._lock:
                        self._send_json(state.export_trace())
                    return

                if path == "/api/session/sft_segments":
                    with state._lock:
                        self._send_json(state.get_sft_segments())
                    return

                self._send_json({"error": f"Not found: {path}"}, status=HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            try:
                body = self._read_json_body()
                with state._lock:
                    if path == "/api/problem/load":
                        res = state.load_problem_by_ref(
                            source=body.get("source", "spec"),
                            problem_id=body.get("id"),
                            family=body.get("family") or None,
                            random_pick=bool(body.get("random", False)),
                            setup_cmds=body.get("setup_cmds"),
                            title=body.get("title"),
                            backend=body.get("backend") or None,
                            wit_policy=body.get("wit_policy") or None,
                            max_turns=body.get("max_turns"),
                            smt_timeout_ms=body.get("smt_timeout_ms"),
                            non_mutating_cap=body.get("non_mutating_cap"),
                            seed=body.get("seed"),
                        )
                        self._send_json(res)
                        return

                    if path == "/api/problem/seed_failures":
                        res = state.seed_failures(
                            k_fail=int(body.get("k_fail", 1)),
                            seed=int(body.get("seed", 42)),
                        )
                        self._send_json(res)
                        return

                    if path == "/api/session/reset":
                        self._send_json(
                            state.reset(
                                wit_policy=body.get("wit_policy") or None,
                                max_turns=body.get("max_turns"),
                                smt_timeout_ms=body.get("smt_timeout_ms"),
                                non_mutating_cap=body.get("non_mutating_cap"),
                            )
                        )
                        return

                    if path == "/api/session/undo":
                        self._send_json(state.undo_turn())
                        return

                    if path == "/api/session/step":
                        res = state.execute_command(
                            cmd_str=body.get("cmd"),
                            cmd_tokens=body.get("tokens"),
                        )
                        self._send_json(res)
                        return

                    if path == "/api/session/mask":
                        res = state.get_mask(
                            prefix_tokens=body.get("tokens"),
                            prefix_text=body.get("text"),
                        )
                        self._send_json(res)
                        return

                    if path == "/api/model/unload":
                        assert state.model_manager is not None
                        state.model_manager.unload()
                        self._send_json(state.get_state())
                        return

                    if path == "/api/model/next_probs":
                        assert state.model_manager is not None
                        pref = body.get("tokens")
                        if pref is None:
                            txt = str(body.get("text") or "")
                            pref = list(tracett_core.py_tokenize(txt)) if txt.strip() else []
                        res = state.model_manager.predict_next_token_probs(
                            state.session,
                            flat_history=state.flat_history,
                            prefix_tokens=[int(t) for t in pref],
                            ckpt_name=body.get("checkpoint") or None,
                            device=str(body.get("device", "cpu")),
                            temperature=float(body.get("temperature", 0.0)),
                            use_mask=bool(body.get("use_mask", True)),
                            strip_wit=bool(body.get("strip_wit", False)),
                            flat_cot=bool(body.get("flat_cot", False)),
                            top_k=int(body.get("top_k", 12)),
                        )
                        self._send_json(res)
                        return

                    if path == "/api/model/suggest":
                        assert state.model_manager is not None
                        ckpt = body.get("checkpoint")
                        if not ckpt:
                            raise ValueError("Select a checkpoint first")
                        pbt = body.get("post_ban_temperature")
                        pred = state.model_manager.predict_next_command(
                            state.session,
                            flat_history=state.flat_history,
                            ckpt_name=ckpt,
                            device=body.get("device", "cpu"),
                            temperature=float(body.get("temperature", 0.0)),
                            top_p=float(body.get("top_p", 0.95)),
                            post_ban_temperature=float(pbt) if pbt not in (None, "") else None,
                            use_mask=bool(body.get("use_mask", True)),
                            strip_wit=bool(body.get("strip_wit", False)),
                            flat_cot=bool(body.get("flat_cot", False)),
                            max_cmd_tokens=int(body.get("max_cmd_tokens", 140)),
                            seed=body.get("seed"),
                        )
                        self._send_json({"suggestion": pred, "state": state.get_state()})
                        return

                    if path == "/api/model/step":
                        assert state.model_manager is not None
                        ckpt = body.get("checkpoint")
                        if not ckpt:
                            raise ValueError("Select a checkpoint first")
                        if state.session.terminated:
                            self._send_json({"suggestion": None, "state": state.get_state()})
                            return
                        pbt = body.get("post_ban_temperature")
                        pred = state.model_manager.predict_next_command(
                            state.session,
                            flat_history=state.flat_history,
                            ckpt_name=ckpt,
                            device=body.get("device", "cpu"),
                            temperature=float(body.get("temperature", 0.0)),
                            top_p=float(body.get("top_p", 0.95)),
                            post_ban_temperature=float(pbt) if pbt not in (None, "") else None,
                            use_mask=bool(body.get("use_mask", True)),
                            strip_wit=bool(body.get("strip_wit", False)),
                            flat_cot=bool(body.get("flat_cot", False)),
                            max_cmd_tokens=int(body.get("max_cmd_tokens", 140)),
                            seed=body.get("seed"),
                        )
                        new_state = state.execute_command(cmd_tokens=pred["tokens"])
                        self._send_json({"suggestion": pred, "state": new_state})
                        return

                    if path == "/api/model/search":
                        ckpt = body.get("checkpoint")
                        if not ckpt:
                            raise ValueError("Select a checkpoint first")
                        res = state.run_model_search(
                            ckpt_name=ckpt,
                            strategy=str(body.get("strategy", "ban_escalation")),
                            budget=int(body.get("budget", 64)),
                            device=str(body.get("device", "cpu")),
                            wit_policy=body.get("wit_policy") or None,
                            strip_wit=bool(body.get("strip_wit", False)),
                            branch_factor=int(body.get("branch_factor", 4)),
                            max_turns=int(body.get("max_turns", 16)),
                            max_cmd_tokens=int(body.get("max_cmd_tokens", 140)),
                            seed=body.get("seed"),
                        )
                        self._send_json(res)
                        return

                    if path == "/api/pretty":
                        txt = str(body.get("cmd", ""))
                        self._send_json({"cmd": txt, "human": pretty_print_cmd(txt)})
                        return

                self._send_json({"error": f"Not found: {path}"}, status=HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

    return WorkbenchHandler


def create_workbench_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    root_dir: str | Path = ".",
    checkpoints_dir: str | Path | None = None,
) -> tuple[ThreadingHTTPServer, WorkbenchState]:
    state = WorkbenchState(
        root_dir=Path(root_dir).resolve(),
        checkpoints_dir=Path(checkpoints_dir).resolve() if checkpoints_dir else None,
    )
    handler = make_workbench_handler(state)
    server = ThreadingHTTPServer((host, port), handler)
    return server, state


def main() -> None:
    p = argparse.ArgumentParser(description="Interactive Local TraceTT Language Workbench")
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--root-dir", type=str, default=".")
    p.add_argument("--checkpoints-dir", type=str, default=None)
    args = p.parse_args()

    server, state = create_workbench_server(
        host=args.host,
        port=args.port,
        root_dir=args.root_dir,
        checkpoints_dir=args.checkpoints_dir,
    )
    assert state.model_manager is not None
    ckpts = state.model_manager.list_checkpoints()
    print(
        f"TraceTT Workbench listening on http://{args.host}:{args.port} "
        f"({len(ckpts)} checkpoints discovered, CUDA={'available' if torch.cuda.is_available() else 'CPU-only'})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down TraceTT Workbench...", flush=True)
    finally:
        server.server_close()
        state.model_manager.unload()


if __name__ == "__main__":
    main()
