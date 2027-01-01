"""Shared `tracett_core.Session` constructors and deterministic command replay helpers.

Lives at the bottom of the Python dependency DAG (depends only on `tracett_core` and stdlib)
so `data/`, `train/`, `search/`, `eval/`, `workbench/`, and `experiments/` can share a single
session-initialization path without duplicating setup-replay loops.
"""

from __future__ import annotations

from typing import Any, Sequence

import tracett_core


def make_session(
    setup_cmds: Sequence[str] | None = None,
    *,
    backend: str = "track_a",
    wit_policy: str = "all",
    max_turns: int = 128,
    smt_timeout_ms: int = 5000,
    non_mutating_cap: int = 8,
    fuzz_seed: int = 0x5452414345545431,
    check_setup: bool = True,
    problem_id: str | None = None,
    ban_blocking: bool = True,
) -> Any:
    """Create a `tracett_core.Session` and optionally replay `setup_cmds`."""
    sess = tracett_core.Session(
        non_mutating_cap=non_mutating_cap,
        max_turns=max_turns,
        smt_timeout_ms=smt_timeout_ms,
        fuzz_seed=fuzz_seed,
        backend=backend,
        wit_policy=wit_policy,
        ban_blocking=ban_blocking,
    )
    if setup_cmds:
        for cmd in setup_cmds:
            rep = sess.step_str(cmd)
            if check_setup and rep.startswith("FAIL"):
                ctx = f" for {problem_id}" if problem_id else ""
                raise ValueError(
                    f"Setup command failed{ctx} (backend={backend!r}): {cmd!r} -> {rep!r}"
                )
    return sess


def replay_session(
    setup_cmds: Sequence[str],
    cmd_history: Sequence[str | Sequence[int]] = (),
    *,
    backend: str = "track_a",
    wit_policy: str = "all",
    max_turns: int = 128,
    smt_timeout_ms: int = 5000,
    non_mutating_cap: int = 8,
    fuzz_seed: int = 0x5452414345545431,
    check_setup: bool = True,
    check_history: bool = False,
    problem_id: str | None = None,
    ban_blocking: bool = True,
) -> Any:
    """Create a `tracett_core.Session`, replay `setup_cmds`, then replay `cmd_history`.

    Each element of `cmd_history` may be either a canonical command `str` or a sequence of
    1-byte token IDs (`Sequence[int]`).
    """
    sess = make_session(
        setup_cmds,
        backend=backend,
        wit_policy=wit_policy,
        max_turns=max_turns,
        smt_timeout_ms=smt_timeout_ms,
        non_mutating_cap=non_mutating_cap,
        fuzz_seed=fuzz_seed,
        check_setup=check_setup,
        problem_id=problem_id,
        ban_blocking=ban_blocking,
    )
    for item in cmd_history:
        if isinstance(item, str):
            rep = sess.step_str(item)
            if check_history and rep.startswith("FAIL"):
                raise ValueError(f"Replay command failed: {item!r} -> {rep!r}")
        else:
            _, rep = sess.step_tokens(list(item))
            if check_history and rep.startswith("FAIL"):
                raise ValueError(f"Replay tokens failed: {list(item)!r} -> {rep!r}")
    return sess
