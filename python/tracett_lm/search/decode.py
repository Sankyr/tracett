"""Shared search decoding and Lean purity helpers (delegating to `model.decode` & `session`)."""

from __future__ import annotations

from typing import Any

from tracett_lm.eval.benchmarks.lean_transfer import PURE_LEAN_TRANSFER_FAMILIES
from tracett_lm.model.decode import batched_decode_one_turn
from tracett_lm.session import make_session, replay_session


def is_pure_lean_problem(prob: dict[str, Any], backend: str) -> bool:
    """Return True if `prob` is a pure Lean 4 theorem that must close with zero tracked axioms."""
    if backend != "lean":
        return False
    fam = str(prob.get("family", ""))
    if fam in PURE_LEAN_TRANSFER_FAMILIES:
        return True
    fam_l = fam.lower()
    return not (
        "reach" in fam_l
        or "statespace" in fam_l
        or "inv" in fam_l
        or "minif2f" in fam_l
        or "algebra" in fam_l
    )


_is_pure_lean_problem = is_pure_lean_problem
_make_session = make_session
_replay_session = replay_session
_batched_decode_one_turn = batched_decode_one_turn

__all__ = [
    "_batched_decode_one_turn",
    "_is_pure_lean_problem",
    "_make_session",
    "_replay_session",
    "batched_decode_one_turn",
    "is_pure_lean_problem",
    "make_session",
    "replay_session",
]
