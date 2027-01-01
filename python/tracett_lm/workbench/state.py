"""Workbench live session state, model manager, and search/recovery operations."""

from __future__ import annotations

from dataclasses import dataclass, field
import gc
import math
from pathlib import Path
import random
import re
import shutil
import sys
import threading
import time
from typing import Any

import torch
import torch.nn.functional as F
import tracett_core

from tracett_lm.baselines.classical import (
    run_classical_track_a_budgeted,
    run_classical_track_b_bfs,
    run_random_mask_search,
)
from tracett_lm.baselines.llm_harness import (
    OllamaChatClient,
    OpenAICompatChatClient,
    build_llm_turn_messages,
    discover_external_models,
    extract_single_command,
)
from tracett_lm.bridges.lean_io import lean_to_tracett
from tracett_lm.bridges.llvm_souper import (
    certify_lean_bv_certificate,
    parse_llvm_ir_snippet,
    parse_souper_opt,
    solve_souper_classical_fast,
    souper_to_tracett,
)
from tracett_lm.data.lemma_bank import VerifiedLemmaBank
from tracett_lm.data.segmenter import extract_sft_segments, strip_wit_from_tokens
from tracett_lm.data.track_b import build_track_b_forced_recovery_problems
from tracett_lm.eval.forced_recovery import build_forced_recovery_problems
from tracett_lm.model.checkpoint import load_checkpoint
from tracett_lm.model.decode import (
    amp_context,
    apply_turn0_mask_guards,
    batched_decode_one_turn,
    default_kv_cache_mode,
)
from tracett_lm.model.value_head import load_value_head
from tracett_lm.search import (
    has_surviving_zone2_learn,
    is_pure_lean_problem,
    run_arm_a_best_of_n,
    run_arm_b_ban_escalation,
    run_arm_c_bfs_tree,
    run_arm_d_ban_mcts,
)
from tracett_lm.session import make_session, replay_session
from tracett_lm.tokens import (
    BACK_ID,
    BAN_ID,
    BOS_ID,
    FAIL_ID,
    NEWLINE_ID,
    TOKEN_STRS,
    Z3_ID,
)
from tracett_lm.train.curricula import _build_forced_failure_prefix
from tracett_lm.workbench.catalog import (
    SEARCH_STRATEGIES,
    SPEC_WORKED_EXAMPLES,
    WORKBENCH_DATASET_SPECS,
    WORKBENCH_PROCEDURAL_SOURCES,
    build_catalog_payload,
    list_dataset_problems as _catalog_list_dataset_problems,
    load_dataset_source as _catalog_load_dataset_source,
    resolve_procedural_problem as _catalog_resolve_procedural_problem,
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


def _resolve_search_fn(name: str, default_fn: Any) -> Any:
    """Honor monkeypatches targeting `tracett_lm.workbench.server.<name>` for test compatibility."""
    srv_mod = sys.modules.get("tracett_lm.workbench.server")
    if srv_mod is not None and hasattr(srv_mod, name):
        return getattr(srv_mod, name)
    return default_fn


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

def _format_param_count(n_params: int, *, preset: str = "") -> str:
    if n_params >= 1_000_000:
        m = n_params / 1_000_000.0
        if preset == "8l_160d" and 2.8 <= m <= 3.2:
            return "3M"
        if m >= 10.0:
            return f"{m:.1f}M"
        return f"{m:.2f}M"
    if n_params >= 1_000:
        return f"{n_params / 1_000.0:.0f}K"
    return str(n_params)


def _format_arch_preset_badge(n_params: int | None, mcfg: dict[str, Any]) -> str | None:
    """Format a compact architecture & parameter-count badge (e.g. `10.9M looped_1p_4r_1c_384d (R=4)`)."""
    dm = mcfg.get("d_model")
    n_core = int(mcfg.get("n_core_layers") or 0)
    if n_core > 0 and dm is not None:
        n_p = int(mcfg.get("n_prelude_layers") or 0)
        n_c = int(mcfg.get("n_coda_layers") or 0)
        r_val = int(mcfg.get("num_loops") or 1)
        preset = f"looped_{n_p}p_{n_core}r_{n_c}c_{int(dm)}d (R={r_val})"
        if n_params is None:
            return preset
        return f"{_format_param_count(n_params, preset=preset)} {preset}"

    nl = mcfg.get("n_layers")
    if nl is None or dm is None:
        return None
    preset = f"{int(nl)}l_{int(dm)}d"
    if n_params is None:
        return preset
    return f"{_format_param_count(n_params, preset=preset)} {preset}"


def _resolve_kv_cache_mode(
    kv_cache_mode: str | None,
    *,
    backend: str,
    is_looped: bool,
) -> str | None:
    if not is_looped:
        return None
    if kv_cache_mode is None or kv_cache_mode in ("", "auto"):
        return default_kv_cache_mode(backend, is_looped=True)
    if kv_cache_mode not in ("per_loop", "shared_last"):
        raise ValueError(
            f"Unsupported kv_cache_mode {kv_cache_mode!r} (expected 'auto', 'per_loop', or 'shared_last')."
        )
    return kv_cache_mode


def infer_checkpoint_metadata(ckpt_path: Path) -> dict[str, Any]:
    """Inspect a `.pt` checkpoint on CPU to detect architecture, params, stage, looped/value-head info, and flags."""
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
        "is_value_head": False,
        "has_model_state_dict": False,
        "stage": "GRPO" if is_grpo else "SFT",
        "backend": inferred_backend,
        "d_model": None,
        "n_params": None,
        "arch_label": None,
        "is_looped": False,
        "num_loops": None,
        "default_kv_cache_mode": None,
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
        if not isinstance(raw, dict):
            return meta
        has_vh = "value_head_state_dict" in raw or "value_head_config" in raw
        has_lm = isinstance(raw.get("model_state_dict"), dict)
        meta["has_model_state_dict"] = has_lm

        if has_vh and not has_lm:
            vh_cfg = raw.get("value_head_config") or {}
            vh_sd = raw.get("value_head_state_dict") or {}
            has_jepa = isinstance(raw.get("jepa_state_dict"), dict)
            d_model = int(vh_cfg["d_model"]) if vh_cfg.get("d_model") is not None else None
            n_params = (
                int(sum(int(t.numel()) for t in vh_sd.values() if isinstance(t, torch.Tensor)))
                if isinstance(vh_sd, dict)
                else None
            )
            stats = raw.get("stats") or {}
            best_auroc = stats.get("best_val_auroc")
            arm = str(raw.get("arm") or ("bce_plus_jepa" if has_jepa else "bce_only"))
            backbone_ckpt = raw.get("backbone_checkpoint")
            vh_tags: list[str] = ["ValueHead"]
            if d_model is not None:
                vh_tags.append(f"{d_model}d")
            vh_tags.append("BCE+JEPA" if has_jepa else "BCE")
            if best_auroc is not None:
                vh_tags.append(f"AUROC {float(best_auroc):.3f}")
            del raw
            return {
                "name": ckpt_path.name,
                "path": str(ckpt_path),
                "size_mb": meta["size_mb"],
                "is_value_head": True,
                "has_model_state_dict": False,
                "has_jepa": has_jepa,
                "d_model": d_model,
                "n_params": n_params,
                "arm": arm,
                "backbone_checkpoint": str(backbone_ckpt) if backbone_ckpt else None,
                "best_val_auroc": round(float(best_auroc), 4) if best_auroc is not None else None,
                "tags": vh_tags,
            }

        mcfg = raw.get("model_config") or {}
        if mcfg.get("d_model") is not None:
            meta["d_model"] = int(mcfg["d_model"])
        n_core = int(mcfg.get("n_core_layers") or 0)
        if n_core > 0:
            meta["is_looped"] = True
            meta["num_loops"] = int(mcfg.get("num_loops") or 4)
            meta["default_kv_cache_mode"] = str(mcfg.get("kv_cache_mode") or "per_loop")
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


def _scan_checkpoint_dir(checkpoints_dir: str | Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    p = Path(checkpoints_dir)
    if not p.exists():
        return [], []
    policy_ckpts: list[dict[str, Any]] = []
    value_heads: list[dict[str, Any]] = []
    for f in sorted(p.glob("*.pt"), key=lambda x: x.name):
        meta = infer_checkpoint_metadata(f)
        if meta.get("is_value_head"):
            value_heads.append(meta)
        elif meta.get("has_model_state_dict"):
            policy_ckpts.append(meta)
    return policy_ckpts, value_heads


def discover_checkpoints(checkpoints_dir: str | Path) -> list[dict[str, Any]]:
    policy_ckpts, _ = _scan_checkpoint_dir(checkpoints_dir)
    return policy_ckpts


def discover_value_heads(checkpoints_dir: str | Path) -> list[dict[str, Any]]:
    _, value_heads = _scan_checkpoint_dir(checkpoints_dir)
    return value_heads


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
    _value_heads_cache: list[dict[str, Any]] | None = None

    def _refresh_scan(self) -> None:
        self._catalog_cache, self._value_heads_cache = _scan_checkpoint_dir(self.checkpoints_dir)

    def list_checkpoints(self, *, refresh: bool = False) -> list[dict[str, Any]]:
        if self._catalog_cache is None or refresh:
            self._refresh_scan()
        assert self._catalog_cache is not None
        return self._catalog_cache

    def list_value_heads(self, *, refresh: bool = False) -> list[dict[str, Any]]:
        if self._value_heads_cache is None or refresh:
            self._refresh_scan()
        assert self._value_heads_cache is not None
        return self._value_heads_cache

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
        backend: str = "track_a",
        num_loops: int | None = None,
        kv_cache_mode: str | None = None,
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

        eff_loops = (
            max(1, min(16, int(num_loops)))
            if (model.is_looped and num_loops is not None)
            else (int(model.config.num_loops) if model.is_looped else None)
        )
        eff_kv_cache_mode = _resolve_kv_cache_mode(
            kv_cache_mode,
            backend=backend,
            is_looped=model.is_looped,
        )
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
            num_loops=eff_loops if model.is_looped else None,
            kv_cache_mode=eff_kv_cache_mode,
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
            "num_loops": eff_loops,
            "kv_cache_mode": eff_kv_cache_mode,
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
        num_loops: int | None = None,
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

        eff_loops = (
            max(1, min(16, int(num_loops)))
            if (model.is_looped and num_loops is not None)
            else (int(model.config.num_loops) if model.is_looped else None)
        )
        inp = torch.tensor([full_seq], dtype=torch.long, device=dev_obj)
        with amp_context(dev_obj):
            logits = model(inp, use_cache=False, num_loops=eff_loops if model.is_looped else None)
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
            "num_loops": eff_loops,
            "entropy_nats": round(entropy_nats, 4),
            "entropy_bits": round(entropy_bits, 4),
            "top_k": top_entries,
            "probs": probs_map,
        }


@dataclass
class ValueHeadManager:
    """Manages loading/unloading a `ProcessValueHead` checkpoint alongside the active `TraceTTLM`."""

    checkpoints_dir: Path
    loaded_path: str | None = None
    loaded_device: str = "cpu"
    value_head: Any = None
    ckpt_meta: dict[str, Any] | None = None

    def unload(self) -> None:
        if self.value_head is not None:
            del self.value_head
            self.value_head = None
        self.loaded_path = None
        self.ckpt_meta = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def ensure_loaded(self, vh_name_or_path: str, device: str = "cpu") -> Any:
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        target = Path(vh_name_or_path)
        if not target.is_absolute():
            cand = self.checkpoints_dir / target
            if cand.exists():
                target = cand
        target_str = str(target.resolve())
        if not target.exists():
            raise FileNotFoundError(f"ValueHead checkpoint not found: {vh_name_or_path}")

        if self.value_head is not None and self.loaded_path == target_str and self.loaded_device == device:
            return self.value_head

        self.unload()
        vh, raw_meta = load_value_head(target, device=device)
        vh.eval()
        self.value_head = vh
        self.loaded_path = target_str
        self.loaded_device = device
        self.ckpt_meta = raw_meta
        return self.value_head

    @torch.inference_mode()
    def score_snapshot(
        self,
        backbone: Any,
        session: Any,
        *,
        flat_history: list[int],
        vh_name: str,
        device: str = "cpu",
        strip_wit: bool = False,
        flat_cot: bool = False,
        num_loops: int | None = None,
    ) -> dict[str, Any]:
        t0 = time.time()
        vh = self.ensure_loaded(vh_name, device=device)
        raw_backbone = getattr(backbone, "_orig_mod", backbone)
        if int(vh.config.d_model) != int(raw_backbone.config.d_model):
            raise ValueError(
                f"ValueHead `{Path(vh_name).name}` expects d_model={vh.config.d_model}, "
                f"but active checkpoint has d_model={raw_backbone.config.d_model}."
            )
        raw_snap = list(session.snapshot_tokens())
        prompt = list(flat_history) if flat_cot else list(raw_snap)
        if strip_wit:
            prompt = strip_wit_from_tokens(prompt)
        eff_loops = (
            max(1, min(16, int(num_loops)))
            if (raw_backbone.is_looped and num_loops is not None)
            else (int(raw_backbone.config.num_loops) if raw_backbone.is_looped else None)
        )
        probs = vh.score_snapshots(
            raw_backbone,
            [prompt],
            device=self.loaded_device,
            batch_size=1,
            num_loops=eff_loops if raw_backbone.is_looped else None,
        )
        assert isinstance(probs, list)
        val = float(probs[0]) if probs else 0.0
        has_jepa = bool(self.ckpt_meta and isinstance(self.ckpt_meta.get("jepa_state_dict"), dict))
        return {
            "loaded": True,
            "value": round(val, 4),
            "value_head": Path(self.loaded_path).name if self.loaded_path else Path(vh_name).name,
            "d_model": int(vh.config.d_model),
            "has_jepa": has_jepa,
            "device": self.loaded_device,
            "num_loops": eff_loops,
            "prompt_tokens": len(prompt),
            "elapsed_ms": round((time.time() - t0) * 1000.0, 1),
        }


@dataclass
class ExternalModelManager:
    """Discovers and queries external OpenAI-compatible (`/v1/models`) or Ollama (`/api/tags`) LLMs."""

    last_api: str = "openai"
    last_base_url: str = "http://127.0.0.1:8080/v1"
    last_model: str | None = None
    last_models: list[dict[str, Any]] = field(default_factory=list)

    def discover(
        self,
        *,
        api: str = "auto",
        base_url: str = "http://127.0.0.1:8080/v1",
        api_key: str = "local",
        timeout_s: float = 5.0,
    ) -> dict[str, Any]:
        fn = _resolve_search_fn("discover_external_models", discover_external_models)
        res = fn(
            api=api,
            base_url=base_url,
            api_key=api_key,
            timeout_s=float(timeout_s),
        )
        self.last_api = str(res.get("api") or api)
        self.last_base_url = str(res.get("base_url") or base_url)
        self.last_models = list(res.get("models") or [])
        if self.last_models and (
            not self.last_model or not any(m["id"] == self.last_model for m in self.last_models)
        ):
            self.last_model = str(self.last_models[0]["id"])
        return {
            "api": self.last_api,
            "base_url": self.last_base_url,
            "models": self.last_models,
        }

    def make_client(
        self,
        *,
        api: str,
        base_url: str,
        model: str,
        api_key: str = "local",
        think: bool = False,
        temperature: float = 0.0,
        max_tokens: int = 256,
        seed: int = 42,
        timeout_s: float = 180.0,
    ) -> Any:
        mode = str(api or "openai").strip().lower()
        url = str(base_url or "").strip()
        if not url:
            raise ValueError("Provide an external LLM base_url.")
        if not url.startswith(("http://", "https://")):
            url = "http://" + url
        if mode == "auto":
            mode = "ollama" if (":11434" in url and not url.rstrip("/").endswith("/v1")) else "openai"
        if mode == "ollama":
            clean = url.rstrip("/")
            if clean.endswith("/v1"):
                clean = clean[:-3].rstrip("/")
            return OllamaChatClient(
                model=model,
                base_url=clean,
                think=bool(think),
                temperature=float(temperature),
                num_predict=max(16, min(16384, int(max_tokens))),
                seed=int(seed),
                timeout_s=float(timeout_s),
            )
        if mode == "openai":
            return OpenAICompatChatClient(
                model=model,
                base_url=url.rstrip("/"),
                api_key=api_key,
                think=bool(think),
                temperature=float(temperature),
                max_tokens=max(16, min(16384, int(max_tokens))),
                seed=int(seed),
                timeout_s=float(timeout_s),
            )
        raise ValueError(f"Unsupported external LLM api {api!r} (expected 'openai', 'ollama', or 'auto').")

    def predict_next_command(
        self,
        session: Any,
        *,
        problem: dict[str, Any],
        backend: str,
        turn_log: list[dict[str, Any]],
        api: str = "openai",
        base_url: str = "http://127.0.0.1:8080/v1",
        model: str = "",
        api_key: str = "local",
        memory_mode: str = "three_zone",
        think: bool = False,
        temperature: float = 0.0,
        max_tokens: int = 256,
        seed: int | None = None,
        timeout_s: float = 180.0,
        max_turns: int = 16,
    ) -> dict[str, Any]:
        """Request one unmasked TraceTT v11 command from an external LLM chat endpoint."""
        model_id = str(model or "").strip()
        if not model_id:
            raise ValueError("Select or enter an external model ID first (click Fetch Models).")
        eff_seed = int(seed) if seed is not None else 42
        client = self.make_client(
            api=api,
            base_url=base_url,
            model=model_id,
            api_key=api_key,
            think=think,
            temperature=temperature,
            max_tokens=max_tokens,
            seed=eff_seed,
            timeout_s=timeout_s,
        )
        messages = build_llm_turn_messages(
            backend=backend,
            family=str(problem.get("family") or "custom"),
            setup_cmds=list(problem.get("setup_cmds") or []),
            snapshot_text=session.snapshot_text(),
            focus=session.focus,
            turn_log=turn_log,
            memory_mode=memory_mode,
            turn_idx=len(turn_log),
            max_turns=max(1, int(max_turns)),
            think=bool(think),
        )
        resp = client.chat(messages)
        cmd_text = extract_single_command(resp.content)
        cmd_tokens: list[int] = []
        if cmd_text:
            try:
                cmd_tokens = list(tracett_core.py_tokenize(cmd_text))
            except ValueError:
                cmd_tokens = []

        eff_api = "ollama" if isinstance(client, OllamaChatClient) else "openai"
        self.last_api = eff_api
        self.last_base_url = getattr(client, "base_url", base_url)
        self.last_model = model_id
        return {
            "provider": "external",
            "api": eff_api,
            "base_url": self.last_base_url,
            "model": model_id,
            "cmd": cmd_text,
            "human": pretty_print_cmd(cmd_text) if cmd_text else "",
            "tokens": cmd_tokens,
            "raw_content": resp.content,
            "thinking": resp.thinking,
            "prompt_tokens": int(resp.prompt_tokens),
            "completion_tokens": int(resp.completion_tokens),
            "elapsed_ms": float(resp.elapsed_ms),
            "device": f"external:{eff_api}",
            "use_mask": False,
            "memory_mode": memory_mode,
            "think": bool(think),
            "temperature": float(temperature),
            "effective_temperature": float(temperature),
        }


# ============================================================================
# Live Workbench Session State & Problem Catalog
# ============================================================================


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
    ban_blocking: bool = True
    session: Any = None
    problem: dict[str, Any] = field(default_factory=dict)
    flat_history: list[int] = field(default_factory=list)
    turn_log: list[dict[str, Any]] = field(default_factory=list)
    last_event: dict[str, Any] = field(default_factory=dict)
    known_holes: dict[str, dict[str, Any]] = field(default_factory=dict)
    model_manager: ModelManager | None = None
    value_head_manager: ValueHeadManager | None = None
    external_model_manager: ExternalModelManager | None = None
    _datasets_cache: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    _lemma_bank: VerifiedLemmaBank | None = None
    _lemma_bank_source: str = "core_seeds"
    _gen_counter: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self) -> None:
        ckpt_dir = self.checkpoints_dir or (self.root_dir / "checkpoints")
        self.model_manager = ModelManager(checkpoints_dir=ckpt_dir)
        self.value_head_manager = ValueHeadManager(checkpoints_dir=ckpt_dir)
        self.external_model_manager = ExternalModelManager()
        self.load_problem(SPEC_WORKED_EXAMPLES[0])

    def _get_lemma_bank(self) -> tuple[VerifiedLemmaBank, str]:
        if self._lemma_bank is None:
            bank_path = self.root_dir / "data" / "lemma_bank_v3.jsonl"
            if bank_path.exists():
                try:
                    self._lemma_bank = VerifiedLemmaBank.load(bank_path, reverify=False)
                    self._lemma_bank_source = str(bank_path.relative_to(self.root_dir))
                except Exception:
                    self._lemma_bank = VerifiedLemmaBank.with_core_seeds(verify=False)
                    self._lemma_bank_source = "core_seeds"
            else:
                self._lemma_bank = VerifiedLemmaBank.with_core_seeds(verify=False)
                self._lemma_bank_source = "core_seeds"
        return self._lemma_bank, self._lemma_bank_source

    def get_lemma_bank_info(self, *, top_k: int = 4) -> dict[str, Any]:
        """Return persistent 0-axiom lemma bank entries + top-k AST-overlap matches for the active problem."""
        bank, src = self._get_lemma_bank()
        k_lim = max(1, min(16, int(top_k)))
        setup_cmds = list(self.problem.get("setup_cmds") or [])

        def _fmt_lemma(lem: Any, score: float | None = None) -> dict[str, Any]:
            row = {
                "name": lem.name,
                "domain": lem.domain,
                "prop_type": lem.prop_type,
                "prop_human": pretty_print_term(_parse_single_expr(lem.prop_type), []),
                "source": lem.source,
                "tags": list(lem.tags),
                "tracked_axiom_count": int(lem.tracked_axiom_count),
            }
            if score is not None:
                row["score"] = round(float(score), 4)
            return row

        retrieved_rows: list[dict[str, Any]] = []
        if self.backend == "lean" and setup_cmds:
            for lem, sc in bank.retrieve(setup_cmds, top_k=k_lim):
                retrieved_rows.append(_fmt_lemma(lem, score=sc))

        return {
            "source": src,
            "backend": self.backend,
            "total_lemmas": len(bank),
            "retrieved": retrieved_rows,
            "lemmas": [_fmt_lemma(lem) for lem in bank.lemmas],
        }

    def inject_lemmas(
        self,
        lemma_names: list[str] | None = None,
        *,
        top_k: int = 4,
    ) -> dict[str, Any]:
        """Reload the active Lean problem with selected (or top-k retrieved) 0-axiom lemmas in Zone 1."""
        if self.backend != "lean":
            raise ValueError("VerifiedLemmaBank injection is only supported on Track B (Lean 4) sessions.")
        bank, _ = self._get_lemma_bank()
        setup_cmds = list(self.problem.get("setup_cmds") or [])
        if not setup_cmds:
            raise ValueError("No Lean problem loaded.")

        if lemma_names:
            wanted = {str(nm) for nm in lemma_names}
            chosen = [lem for lem in bank.lemmas if lem.name in wanted]
            if not chosen:
                raise ValueError(f"No matching lemmas found in bank for: {sorted(wanted)}")
            used_ids: set[int] = set()
            pre_goal: list[str] = []
            goal_tail: list[str] = []
            saw_goal = False
            for cmd in setup_cmds:
                m = re.match(r"^LEARN\s+L(\d+)\b", cmd.strip())
                if m:
                    used_ids.add(int(m.group(1)))
                if cmd.strip().startswith("GOAL ") or saw_goal:
                    saw_goal = True
                    goal_tail.append(cmd)
                else:
                    pre_goal.append(cmd)
            injected_cmds: list[str] = []
            injected_meta: list[dict[str, Any]] = []
            next_lid = 0
            for lem in chosen:
                while next_lid in used_ids:
                    next_lid += 1
                if next_lid >= 16:
                    break
                lname = f"L{next_lid}"
                used_ids.add(next_lid)
                injected_cmds.append(f"LEARN {lname} : {lem.prop_type} := {lem.proof_term}")
                injected_meta.append({"binding": lname, "name": lem.name, "domain": lem.domain, "score": None})
            aug_setup = pre_goal + injected_cmds + goal_tail
            # Strictly verify augmented setup in Lean with 0 axioms
            check_sess = make_session(aug_setup, backend="lean", check_setup=True)
            if check_sess.tracked_axiom_count != 0:
                raise ValueError("Selected lemmas violated strict 0-axiom verification.")
        else:
            aug_setup, bindings = bank.inject_lemmas_into_setup(
                setup_cmds,
                top_k=max(1, min(8, int(top_k))),
                verify=True,
            )
            injected_meta = [
                {"binding": lname, "name": lem.name, "domain": lem.domain, "score": round(float(sc), 4)}
                for lname, lem, sc in bindings
            ]

        if not injected_meta:
            return {"injected": [], "state": self.get_state()}

        new_prob = {
            **self.problem,
            "setup_cmds": aug_setup,
        }
        new_state = self.load_problem(new_prob, backend="lean")
        names_str = ", ".join(f"{m['binding']}={m['name']}" for m in injected_meta)
        self.last_event["title"] = f"Injected {len(injected_meta)} Verified 0-Axiom Lemma(s) into Zone 1"
        self.last_event["detail"] = f"Added {names_str} via VerifiedLemmaBank (strict 0-axiom verified)."
        return {"injected": injected_meta, "state": self.get_state()}

    def _load_dataset_source(self, key: str) -> list[dict[str, Any]]:
        return _catalog_load_dataset_source(self.root_dir, key, cache=self._datasets_cache)

    def get_catalog(self) -> dict[str, Any]:
        assert self.model_manager is not None
        return build_catalog_payload(
            self.root_dir,
            checkpoints=self.model_manager.list_checkpoints(),
            value_heads=self.model_manager.list_value_heads(),
            cache=self._datasets_cache,
        )

    def list_dataset_problems(
        self,
        source: str,
        *,
        family: str | None = None,
        query: str | None = None,
        limit: int = 80,
    ) -> list[dict[str, Any]]:
        return _catalog_list_dataset_problems(
            self.root_dir,
            source,
            family=family,
            query=query,
            limit=limit,
            cache=self._datasets_cache,
        )

    def load_problem_by_ref(
        self,
        *,
        source: str,
        problem_id: str | None = None,
        family: str | None = None,
        random_pick: bool = False,
        setup_cmds: list[str] | None = None,
        source_text: str | None = None,
        cost_bound: int | None = None,
        title: str | None = None,
        backend: str | None = None,
        wit_policy: str | None = None,
        max_turns: int | None = None,
        smt_timeout_ms: int | None = None,
        non_mutating_cap: int | None = None,
        ban_blocking: bool | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        sess_kwargs = {
            "wit_policy": wit_policy,
            "max_turns": max_turns,
            "smt_timeout_ms": smt_timeout_ms,
            "non_mutating_cap": non_mutating_cap,
            "ban_blocking": ban_blocking,
        }
        if source == "spec":
            match = next((ex for ex in SPEC_WORKED_EXAMPLES if ex["id"] == problem_id), SPEC_WORKED_EXAMPLES[0])
            return self.load_problem(match, backend=backend, **sess_kwargs)

        if source == "import_souper":
            raw_txt = (source_text or "").strip()
            if not raw_txt:
                raise ValueError("Provide a Souper `.opt` block or single-block LLVM IR `define` snippet.")
            if re.search(r"\bdefine\s+i\d+\s+@", raw_txt):
                ir = parse_llvm_ir_snippet(raw_txt)
                kind_label = "LLVM IR"
            else:
                ir = parse_souper_opt(raw_txt)
                kind_label = "Souper .opt"
            eff_cb = max(1, min(12, int(cost_bound))) if cost_bound not in (None, "") else 5
            cmds = souper_to_tracett(ir, cost_bound=eff_cb)
            return self.load_problem(
                {
                    "id": "import_souper",
                    "title": title or f"Imported {kind_label} (cost < {eff_cb})",
                    "family": "imported_souper",
                    "backend": "track_a",
                    "description": f"Translated from {kind_label} ({len(ir.vars)} input(s), out=i{ir.root_width}, cost_bound={eff_cb}).",
                    "setup_cmds": cmds,
                    "walkthrough": [],
                },
                backend="track_a",
                **sess_kwargs,
            )

        if source == "import_lean":
            raw_txt = (source_text or "").strip()
            if not raw_txt:
                raise ValueError("Provide a Mathlib-free Lean 4 `theorem` / `def` snippet.")
            parsed = lean_to_tracett(raw_txt)
            return self.load_problem(
                {
                    "id": f"import_lean_{parsed.name}",
                    "title": title or f"Imported Lean 4: {parsed.name}",
                    "family": "imported_lean",
                    "backend": "lean",
                    "description": f"Translated from raw Lean 4 source (`{parsed.name}`) into clean Zone-1 TraceTT v11.",
                    "setup_cmds": list(parsed.setup_cmds),
                    "walkthrough": [],
                },
                backend="lean",
                **sess_kwargs,
            )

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
            payload, default_backend = _catalog_resolve_procedural_problem(
                source, self._gen_counter, family=family, seed=seed
            )
            return self.load_problem(payload, backend=backend or default_backend, **sess_kwargs)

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
        ban_blocking: bool | None = None,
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
        eff_ban_blocking = bool(self.ban_blocking if ban_blocking is None else ban_blocking)
        try:
            sess = make_session(
                max_turns=eff_max_turns,
                smt_timeout_ms=eff_smt_ms,
                non_mutating_cap=eff_non_mut,
                backend=eff_backend,
                wit_policy=eff_wit,
                ban_blocking=eff_ban_blocking,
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
        self.ban_blocking = eff_ban_blocking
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
        ban_blocking: bool | None = None,
    ) -> dict[str, Any]:
        return self.load_problem(
            self.problem,
            backend=self.backend,
            wit_policy=wit_policy,
            max_turns=max_turns,
            smt_timeout_ms=smt_timeout_ms,
            non_mutating_cap=non_mutating_cap,
            ban_blocking=ban_blocking,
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
            ban_blocking=self.ban_blocking,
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

    def export_certificates(self) -> dict[str, Any]:
        """Export zero-axiom Lean 4 proof / `bv_decide` certificates and SMT-LIB2 scripts after QED."""
        if not self.session.succeeded:
            raise ValueError("Reach QED (succeeded=True) before exporting proof-carrying certificates.")
        axioms, lean_code = self.session.export_lean_proof()
        smt_scripts = list(self.session.export_smt_scripts())
        bv_certs = list(self.session.export_lean_bv_certificates())
        ax_cnt = int(self.session.tracked_axiom_count)
        ax_list = list(axioms)
        if self.backend == "lean":
            zero_untrusted = (
                ax_cnt == 0
                and "sorryAx" not in ax_list
                and "TraceTT.smtAxiom" not in ax_list
            )
        else:
            # On Track A, `tracked_axiom_count` counts Rust Z3 `O_SMT` calls, each discharged into
            # a standalone zero-axiom Lean 4 `bv_decide` LRAT certificate in `bv_certificates`.
            zero_untrusted = (
                (ax_cnt == 0 or len(bv_certs) >= ax_cnt)
                and "sorryAx" not in ax_list
                and "TraceTT.smtAxiom" not in ax_list
            )
        return {
            "problem_id": self.problem.get("id", ""),
            "title": self.problem.get("title", ""),
            "backend": self.backend,
            "tracked_axiom_count": ax_cnt,
            "zero_untrusted_axioms": zero_untrusted,
            "lean_proof": {
                "axioms": ax_list,
                "lean_code": lean_code,
            },
            "smt_scripts": smt_scripts,
            "bv_certificates": bv_certs,
        }

    def verify_exported_lean_cli(self, *, timeout_s: float = 30.0) -> dict[str, Any]:
        """Independently check the exported standalone `.lean` proof/certificate via the `lean` CLI."""
        certs = self.export_certificates()
        elan_lean = Path.home() / ".elan" / "bin" / "lean"
        lean_exe = str(elan_lean) if elan_lean.exists() else shutil.which("lean")
        if not lean_exe:
            return {
                "available": False,
                "certified": False,
                "zero_untrusted_axioms": False,
                "axioms": [],
                "elapsed_s": 0.0,
                "error": "Lean 4 CLI (`lean`) is not installed or not found under ~/.elan/bin/lean.",
            }
        lean_code = certs["lean_proof"]["lean_code"]
        res = certify_lean_bv_certificate(lean_code, timeout_s=float(timeout_s), lean_bin=lean_exe)
        return {
            "available": True,
            "backend": self.backend,
            "tracked_axiom_count": certs["tracked_axiom_count"],
            **res,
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
        ckpt_name: str | None = None,
        strategy: str = "ban_escalation",
        budget: int = 64,
        device: str = "cpu",
        wit_policy: str | None = None,
        strip_wit: bool = False,
        branch_factor: int = 4,
        max_turns: int = 16,
        max_cmd_tokens: int = 140,
        seed: int | None = None,
        num_loops: int | None = None,
        num_loops_post_ban: int | None = None,
        kv_cache_mode: str | None = None,
        value_head: str | None = None,
        restart_budget: int = 48,
        c_puct: float = 1.25,
        fallback_lemma_bank: bool = False,
    ) -> dict[str, Any]:
        """Run a neural (Arms A/B/C/D), hybrid_router, or non-neural (classical / random_mask) search and replay if solved."""
        assert self.model_manager is not None
        assert self.value_head_manager is not None
        valid_strategies = (
            "best_of_n",
            "ban_escalation",
            "bfs_tree",
            "ban_mcts",
            "classical_solver",
            "hybrid_router",
            "random_mask",
        )
        if strategy not in valid_strategies:
            raise ValueError(
                f"Unknown search strategy {strategy!r} (expected one of {', '.join(valid_strategies)})."
            )
        if strategy == "hybrid_router" and self.backend != "track_a":
            raise ValueError("Hybrid Router (<100ms Classical OE -> Arm B) is only supported on Track A sessions.")

        eff_budget = max(4, min(512, int(budget)))
        eff_branch = max(2, min(8, int(branch_factor)))
        eff_max_turns = max(4, min(32, int(max_turns)))
        eff_max_cmd_toks = max(16, min(256, int(max_cmd_tokens)))
        eff_wit = wit_policy if wit_policy in ("all", "latest_1", "none") else ("none" if strip_wit else self.wit_policy)
        eff_seed = int(seed) if seed is not None else random.randint(1, 2**31 - 1)
        eff_restart_budget = max(4, min(256, int(restart_budget)))
        eff_c_puct = max(0.05, min(10.0, float(c_puct)))

        base_prob = {
            "id": str(self.problem.get("id") or "workbench"),
            "family": str(self.problem.get("family") or "custom"),
            "setup_cmds": list(self.problem.get("setup_cmds") or []),
        }
        if not base_prob["setup_cmds"]:
            raise ValueError("No problem loaded to search.")

        is_non_neural = strategy in ("classical_solver", "random_mask")
        model = None
        eff_device = "cpu"
        eff_num_loops: int | None = None
        eff_post_ban_loops: int | None = None
        eff_kv_mode: str | None = None
        vh_used_name: str | None = None
        vh = None

        if not is_non_neural and strategy != "hybrid_router":
            if not ckpt_name:
                raise ValueError("Select a checkpoint first")
            model = self.model_manager.ensure_loaded(ckpt_name, device=device)
            eff_device = self.model_manager.loaded_device
            if model.is_looped:
                if strategy == "ban_escalation" and num_loops is None and num_loops_post_ban is None:
                    eff_num_loops = 2
                    eff_post_ban_loops = 6
                else:
                    eff_num_loops = (
                        max(1, min(16, int(num_loops)))
                        if num_loops is not None
                        else int(model.config.num_loops)
                    )
                    eff_post_ban_loops = (
                        max(1, min(16, int(num_loops_post_ban)))
                        if num_loops_post_ban is not None
                        else None
                    )
                eff_kv_mode = _resolve_kv_cache_mode(
                    kv_cache_mode,
                    backend=self.backend,
                    is_looped=True,
                )
        if strategy == "ban_mcts":
            assert model is not None
            if not value_head:
                raise ValueError("Arm D (BAN-PUCT) requires selecting a ProcessValueHead checkpoint.")
            vh = self.value_head_manager.ensure_loaded(value_head, device=eff_device)
            if int(vh.config.d_model) != int(model.config.d_model):
                raise ValueError(
                    f"ValueHead `{Path(value_head).name}` expects d_model={vh.config.d_model}, "
                    f"but active checkpoint has d_model={model.config.d_model}."
                )
            vh_used_name = Path(self.value_head_manager.loaded_path or value_head).name

        def _dispatch_once(prob_item: dict[str, Any], run_seed: int) -> tuple[dict[str, Any], str | None]:
            nonlocal model, eff_device, eff_num_loops, eff_post_ban_loops, eff_kv_mode
            if strategy == "hybrid_router":
                cl_res = solve_souper_classical_fast(
                    prob_item,
                    time_limit_s=0.1,
                    wit_policy=eff_wit,
                    smt_timeout_ms=min(self.smt_timeout_ms, 1500),
                )
                if cl_res.get("passed"):
                    w_cmds = list(cl_res.get("winning_cmds") or [])
                    return (
                        {
                            "arm": "hybrid_router_classical_oe",
                            "e_term_rate": 0.0,
                            "total_tracked_axioms": 0,
                            "problem_outcomes": [
                                {
                                    "id": prob_item["id"],
                                    "family": prob_item["family"],
                                    "passed": True,
                                    "steps_to_solve": len(w_cmds),
                                    "total_steps": len(w_cmds),
                                    "total_gen_tokens": 0,
                                    "winning_cmds": w_cmds,
                                    "pure_tracked_axioms": 0,
                                }
                            ],
                        },
                        "classical_oe",
                    )
                if not ckpt_name:
                    return (
                        {
                            "arm": "hybrid_router_classical_miss",
                            "e_term_rate": 0.0,
                            "total_tracked_axioms": 0,
                            "problem_outcomes": [
                                {
                                    "id": prob_item["id"],
                                    "family": prob_item["family"],
                                    "passed": False,
                                    "steps_to_solve": None,
                                    "total_steps": 0,
                                    "total_gen_tokens": 0,
                                    "winning_cmds": None,
                                    "pure_tracked_axioms": 0,
                                }
                            ],
                        },
                        "classical_oe_miss_no_ckpt",
                    )
                model = self.model_manager.ensure_loaded(ckpt_name, device=device)
                eff_device = self.model_manager.loaded_device
                if model.is_looped:
                    if num_loops is None and num_loops_post_ban is None:
                        eff_num_loops = 2
                        eff_post_ban_loops = 6
                    else:
                        eff_num_loops = (
                            max(1, min(16, int(num_loops)))
                            if num_loops is not None
                            else int(model.config.num_loops)
                        )
                        eff_post_ban_loops = (
                            max(1, min(16, int(num_loops_post_ban)))
                            if num_loops_post_ban is not None
                            else None
                        )
                    eff_kv_mode = _resolve_kv_cache_mode(
                        kv_cache_mode,
                        backend=self.backend,
                        is_looped=True,
                    )
                rep_fb = _resolve_search_fn("run_arm_b_ban_escalation", run_arm_b_ban_escalation)(
                    model,
                    [prob_item],
                    backend=self.backend,
                    wit_policy=eff_wit,
                    budgets=(eff_budget,),
                    attempt_turns=min(12, eff_max_turns),
                    max_cmd_tokens=eff_max_cmd_toks,
                    batch_problems=1,
                    device=eff_device,
                    seed=run_seed,
                    num_loops=eff_num_loops,
                    num_loops_post_ban=eff_post_ban_loops,
                    kv_cache_mode=eff_kv_mode,
                )
                return rep_fb, "neural_arm_b"

            if strategy == "best_of_n":
                if eff_budget <= 16:
                    k_ladder: tuple[int, ...] = (1, 4)
                elif eff_budget <= 64:
                    k_ladder = (1, 4, 16)
                else:
                    k_ladder = (1, 4, 16, 64)
                return (
                    _resolve_search_fn("run_arm_a_best_of_n", run_arm_a_best_of_n)(
                        model,
                        [prob_item],
                        backend=self.backend,
                        wit_policy=eff_wit,
                        k_ladder=k_ladder,
                        budgets=(eff_budget,),
                        max_turns=eff_max_turns,
                        max_cmd_tokens=eff_max_cmd_toks,
                        batch_episodes=16,
                        stop_at_budget=True,
                        device=eff_device,
                        seed=run_seed,
                        num_loops=eff_num_loops,
                        kv_cache_mode=eff_kv_mode,
                    ),
                    None,
                )
            if strategy == "ban_escalation":
                return (
                    _resolve_search_fn("run_arm_b_ban_escalation", run_arm_b_ban_escalation)(
                        model,
                        [prob_item],
                        backend=self.backend,
                        wit_policy=eff_wit,
                        budgets=(eff_budget,),
                        attempt_turns=min(12, eff_max_turns),
                        max_cmd_tokens=eff_max_cmd_toks,
                        batch_problems=1,
                        device=eff_device,
                        seed=run_seed,
                        num_loops=eff_num_loops,
                        num_loops_post_ban=eff_post_ban_loops,
                        kv_cache_mode=eff_kv_mode,
                    ),
                    None,
                )
            if strategy == "bfs_tree":
                return (
                    _resolve_search_fn("run_arm_c_bfs_tree", run_arm_c_bfs_tree)(
                        model,
                        [prob_item],
                        backend=self.backend,
                        wit_policy=eff_wit,
                        budgets=(eff_budget,),
                        branch_factor=eff_branch,
                        max_depth=eff_max_turns,
                        max_cmd_tokens=eff_max_cmd_toks,
                        batch_problems=1,
                        device=eff_device,
                        seed=run_seed,
                        num_loops=eff_num_loops,
                        kv_cache_mode=eff_kv_mode,
                    ),
                    None,
                )
            if strategy == "ban_mcts":
                return (
                    _resolve_search_fn("run_arm_d_ban_mcts", run_arm_d_ban_mcts)(
                        model,
                        vh,
                        [prob_item],
                        backend=self.backend,
                        wit_policy=eff_wit,
                        budgets=(eff_budget,),
                        branch_factor=eff_branch,
                        c_puct=eff_c_puct,
                        restart_budget=eff_restart_budget,
                        max_depth=eff_max_turns,
                        max_cmd_tokens=eff_max_cmd_toks,
                        batch_problems=1,
                        device=eff_device,
                        seed=run_seed,
                        num_loops=eff_num_loops,
                        kv_cache_mode=eff_kv_mode,
                    ),
                    None,
                )
            if strategy == "classical_solver":
                if self.backend == "lean":
                    return (
                        _resolve_search_fn("run_classical_track_b_bfs", run_classical_track_b_bfs)(
                            [prob_item],
                            budgets=(eff_budget,),
                            wit_policy=eff_wit,
                            max_depth=eff_max_turns,
                            smt_timeout_ms=min(self.smt_timeout_ms, 3000),
                        ),
                        None,
                    )
                return (
                    _resolve_search_fn("run_classical_track_a_budgeted", run_classical_track_a_budgeted)(
                        [prob_item],
                        budgets=(eff_budget,),
                        wit_policy=eff_wit,
                        smt_timeout_ms=min(self.smt_timeout_ms, 3000),
                    ),
                    None,
                )
            return (
                _resolve_search_fn("run_random_mask_search", run_random_mask_search)(
                    [prob_item],
                    backend=self.backend,
                    budgets=(eff_budget,),
                    wit_policy=eff_wit,
                    max_cmd_tokens=min(eff_max_cmd_toks, 64),
                    max_turns_per_restart=eff_max_turns,
                    smt_timeout_ms=min(self.smt_timeout_ms, 2000),
                    seed=run_seed,
                ),
                None,
            )

        t0 = time.time()
        # Stage 1: ALWAYS run clean Zone-1 search first (never unconditional Turn-0 lemma injection)
        rep, routed_stage = _dispatch_once(base_prob, eff_seed)
        outcome = rep["problem_outcomes"][0]
        passed = bool(outcome.get("passed"))
        fallback_stage = "stage1_clean"
        injected_lemma_names: list[str] = []
        winning_setup_cmds: list[str] | None = None

        # Stage 2 (Fallback-Gated): ONLY if Lean + fallback_lemma_bank=True + Stage 1 failed
        if self.backend == "lean" and fallback_lemma_bank and not passed:
            bank, _ = self._get_lemma_bank()
            aug_setup, bindings = bank.inject_lemmas_into_setup(
                base_prob["setup_cmds"],
                top_k=4,
                verify=True,
            )
            if bindings:
                injected_lemma_names = [f"{lname}={lem.name}" for lname, lem, _ in bindings]
                s2_prob = {**base_prob, "setup_cmds": aug_setup}
                rep_s2, routed_s2 = _dispatch_once(s2_prob, eff_seed + 1009)
                out_s2 = rep_s2["problem_outcomes"][0]
                fallback_stage = "stage2_lemma_bank"
                if out_s2.get("passed"):
                    rep = rep_s2
                    outcome = out_s2
                    passed = True
                    routed_stage = routed_s2 or routed_stage
                    winning_setup_cmds = aug_setup

        elapsed_s = round(time.time() - t0, 3)
        win_toks = outcome.get("winning_cmd_tokens")
        win_cmds = outcome.get("winning_cmds")
        replayed_turns = 0

        if passed and (win_toks or win_cmds):
            if winning_setup_cmds is not None:
                self.load_problem({**self.problem, "setup_cmds": winning_setup_cmds}, backend=self.backend, wit_policy=eff_wit)
            else:
                self.reset(wit_policy=eff_wit)
            if win_toks:
                for cmd_toks in win_toks:
                    self.execute_command(cmd_tokens=cmd_toks)
                    replayed_turns += 1
            elif win_cmds:
                for cmd_str in win_cmds:
                    self.execute_command(cmd_str=cmd_str)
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
            "arm": rep.get("arm", strategy),
            "routed_stage": routed_stage,
            "fallback_stage": fallback_stage,
            "injected_lemmas": injected_lemma_names,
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
            "restarts": outcome.get("restarts"),
            "bans_promoted": outcome.get("bans_promoted"),
            "pure_tracked_axioms": int(outcome.get("pure_tracked_axioms", 0)),
            "total_tracked_axioms": int(rep.get("total_tracked_axioms", outcome.get("tracked_axiom_count", outcome.get("pure_tracked_axioms", 0)))),
            "e_term_rate": float(rep.get("e_term_rate", 0.0)),
            "solved_used_learn": bool(solved_used_learn),
            "solved_used_eval": bool(outcome.get("solved_used_eval", False)),
            "solved_used_wit_probe": bool(outcome.get("solved_used_wit_probe", False)),
            "dup_ban_count": int(outcome.get("dup_ban_count", 0)),
            "eval_calls": int(outcome.get("eval_calls", 0)),
            "learn_calls": int(outcome.get("learn_calls", 0)),
            "num_loops": eff_num_loops,
            "num_loops_post_ban": eff_post_ban_loops,
            "kv_cache_mode": eff_kv_mode,
            "value_head": vh_used_name,
            "winning_cmds": win_cmds,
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
            if ax_cnt > 0:
                axiom_audit = "pure_violated" if pure_lean else "axiom_violated"
            elif self.session.succeeded:
                axiom_audit = "pure_0ax" if pure_lean else "zero_axiom_ok"
            else:
                axiom_audit = "pure_pending" if pure_lean else "zero_axiom_pending"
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
                "ban_blocking": self.ban_blocking,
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
                "is_looped": bool(self.model_manager.model.is_looped) if self.model_manager.model is not None else False,
                "d_model": int(self.model_manager.model.config.d_model) if self.model_manager.model is not None else None,
            },
            "loaded_value_head": {
                "path": self.value_head_manager.loaded_path if self.value_head_manager else None,
                "name": (
                    Path(self.value_head_manager.loaded_path).name
                    if (self.value_head_manager and self.value_head_manager.loaded_path)
                    else None
                ),
                "device": self.value_head_manager.loaded_device if self.value_head_manager else "cpu",
            },
            "external_model": {
                "api": self.external_model_manager.last_api if self.external_model_manager else "openai",
                "base_url": (
                    self.external_model_manager.last_base_url
                    if self.external_model_manager
                    else "http://127.0.0.1:8080/v1"
                ),
                "model": self.external_model_manager.last_model if self.external_model_manager else None,
                "discovered_count": (
                    len(self.external_model_manager.last_models) if self.external_model_manager else 0
                ),
            },
        }


