"""Single canonical zero-contamination evaluation firewall for TraceTT.

Every procedural generator, RL curriculum, Expert Iteration harvester, and lemma-bank
builder MUST call ``load_all_eval_exclusion_keys()`` so zero frozen ID/OOD problems,
Spec Worked Examples, Lean 4 extended transfer theorems, or LLVM/Souper targets can
ever leak into training or self-play.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from tracett_lm.eval.benchmarks.lean_transfer import (
    LEAN_EXTENDED_TRANSFER_BENCHMARK,
    LEAN_INIT_TRANSFER_BENCHMARK,
)
from tracett_lm.eval.benchmarks.souper import SOUPER_TRANSFER_BENCHMARK
from tracett_lm.eval.benchmarks.spec import SPEC_WORKED_EXAMPLES

DEFAULT_FROZEN_EVAL_JSONLS: tuple[str, ...] = (
    "data/sft_v1/eval_problems.jsonl",
    "data/sft_v2/ood_eval_problems.jsonl",
    "data/track_b_v1/eval_problems.jsonl",
    "data/track_b_v1/ood_eval_problems.jsonl",
)


_SOUPER_520_KEYS_CACHE: frozenset[str] | None = None


def _problem_key(setup_cmds: Iterable[str]) -> str:
    return "\n".join(setup_cmds)


def _get_souper_520_keys(root_dir: str | Path | None = None) -> frozenset[str]:
    """Lazily compute and cache the 520 LLVM/Souper benchmark setup keys."""
    global _SOUPER_520_KEYS_CACHE
    if root_dir is None and _SOUPER_520_KEYS_CACHE is not None:
        return _SOUPER_520_KEYS_CACHE
    from tracett_lm.eval.benchmarks.souper_520 import build_llvm_souper_520_benchmark

    base_keys = load_all_eval_exclusion_keys(
        include_default_jsonls=True,
        include_souper_520=False,
        root_dir=root_dir,
    )
    items = build_llvm_souper_520_benchmark(exclude_keys=base_keys)
    keys = frozenset(_problem_key(it["setup_cmds"]) for it in items)
    if root_dir is None:
        _SOUPER_520_KEYS_CACHE = keys
    return keys


def load_all_eval_exclusion_keys(
    extra_jsonl_paths: Iterable[str | Path] | None = None,
    *,
    include_default_jsonls: bool = True,
    include_souper_520: bool = True,
    root_dir: str | Path | None = None,
) -> set[str]:
    """Return the canonical set of ``"\\n".join(setup_cmds)`` keys excluded from all training/RL.

    Always includes:
      - All 9 Spec Worked Examples (`6.1`–`6.9`)
      - All 30 core + 105 extended Lean 4 transfer theorems
      - All 52 LLVM InstCombine / Souper BV transfer targets
      - All 520 stratified LLVM/Souper `.opt` benchmark targets (when ``include_souper_520=True``)
      - Any existing frozen eval JSONLs in ``DEFAULT_FROZEN_EVAL_JSONLS`` (when
        ``include_default_jsonls=True``) plus ``extra_jsonl_paths``.
    """
    keys: set[str] = set()
    for ex in SPEC_WORKED_EXAMPLES:
        keys.add(_problem_key(ex["setup_cmds"]))
    for row in LEAN_INIT_TRANSFER_BENCHMARK:
        keys.add(_problem_key(row["setup_cmds"]))
    for row in LEAN_EXTENDED_TRANSFER_BENCHMARK:
        keys.add(_problem_key(row["setup_cmds"]))
    for row in SOUPER_TRANSFER_BENCHMARK:
        keys.add(_problem_key(row["setup_cmds"]))

    base = Path(root_dir) if root_dir is not None else Path(".")
    jsonl_paths: list[Path] = []
    if include_default_jsonls:
        for rel in DEFAULT_FROZEN_EVAL_JSONLS:
            p = Path(rel)
            if not p.is_absolute():
                p = base / p
            jsonl_paths.append(p)
    if extra_jsonl_paths:
        for ep in extra_jsonl_paths:
            jsonl_paths.append(Path(ep))

    for p in jsonl_paths:
        if p.exists():
            with p.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        row = json.loads(line)
                        if "setup_cmds" in row:
                            keys.add(_problem_key(row["setup_cmds"]))

    if include_souper_520:
        keys.update(_get_souper_520_keys(root_dir=root_dir))
    return keys
