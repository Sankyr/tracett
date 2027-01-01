"""Local & API LLM Interactive Harness for TraceTT v11 (Milestone 7 Phase 7.1, Exp 17).

Drives any local Ollama (`http://127.0.0.1:11434/api/chat`, native `think: true/false`
for Qwen 3.5) or OpenAI-compatible chat endpoint in a strict 1-command-per-turn interactive
loop against `tracett_core.Session(wit_policy="latest_1")`, supporting:
  - Both `three_zone` (mechanical Zone-3 `BACK` truncation + Zone-2 `BAN`/`WIT`) and
    `flat_cot` (chronological multi-turn history without truncation) memory modes.
  - Non-thinking (`think=False`) and thinking (`think=True`) modes.
  - Per-turn `E_TERM`/`E_TYPE`/`E_UNIF`/`E_TEST`/`E_UNSUP` tracking (without `mask.rs`),
    live `EVAL` & surviving Zone-2 `LEARN` accounting, strict `0`-axiom pure-Lean auditing,
    prompt/completion token accounting, and incremental JSON checkpointing.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
import time
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import tracett_core

from tracett_lm.eval.benchmarks.lean_transfer import PURE_LEAN_TRANSFER_FAMILIES
from tracett_lm.eval.metrics import wilson_ci
from tracett_lm.search.types import (
    DEFAULT_BUDGETS,
    SearchReport,
    has_surviving_zone2_learn,
    summarize_budget_outcomes,
)
from tracett_lm.session import make_session


VALID_OPCODES = (
    "STEP",
    "TRY",
    "CALL",
    "EVAL",
    "BACK",
    "QED",
    "INTRO",
    "IND",
    "RW",
    "UNFOLD",
    "LEARN",
    "FOCUS",
)

_OPCODE_LINE_RE = re.compile(
    r"^\s*(?:STEP|TRY|CALL|EVAL|BACK|QED|INTRO|IND|RW|UNFOLD|LEARN|FOCUS)(?:\s|$)"
)


# ============================================================================
# Concise TraceTT v11 System Prompts (Track A & Track B + Worked Examples)
# ============================================================================

SYSTEM_PROMPT_TRACK_A = """You are an interactive formal bitvector superoptimizer operating inside the TraceTT v11 Rust verification kernel (Track A).

PROTOCOL RULES (STRICT):
- Output EXACTLY ONE canonical TraceTT v11 command per turn on a single line. No markdown fences, no commentary, no explanations.
- Canonical integer literals: `N0`..`N15` for 0..15; UPPERCASE hex `<10>`..`<FFFFFFFF>` (no leading zeros, >= 2 hex digits) for >= 16.
- Bitvector literals: `(bv BV8 <val>)`, `(bv BV16 <val>)`, `(bv BV32 <val>)`, `(bv BV64 <val>)`.
- CodeExpr grammar for `STEP @k : (Code IN OUT) := <expr>`:
  * `(c_var N0)` = input argument (use `(c_op fst (c_var N0))` and `(c_op snd (c_var N0))` for `(sig BVw BVw)` pair inputs; `fst`/`snd` have cost 0).
  * `(c_const (bv BVw <val>))` = constant (cost 0).
  * `(c_op <op> e1 [e2])` where `<op>` ∈ `{add, sub, mul, div, mod, band, bor, bxor, bnot, shl, lshr, ashr, concat, zext BVw, sext BVw, extract hi lo, fst, snd}` (cost 1 except `fst`/`snd`=0).
  * `(c_let e1 e2)` binds `e1` as `(c_var N1)` inside `e2` (cost 0 for the let itself).
- Solving workflow:
  1. Optional: `EVAL (add (bv BV32 <10>) (bv BV32 <20>))` to fold constants or `EVAL (L0 (bv BV32 N0))` to probe L0.
  2. `STEP @0 : (Code IN OUT) := <CodeExpr>`
  3. `TRY ?0 := (pair @0 (pair ?1 ?2))`
  4. `CALL _ := O_FUZZ ?1` (fast counterexample check) OR `CALL ?1 := O_SMT` (full Z3 proof).
  5. If `FAIL E_TEST WIT [...]` or `FAIL E_CONF WIT [...]` occurs, emit `BACK @0` to truncate Zone 3 and record a Zone-2 `BAN` tombstone, then propose a better `STEP @0 ...`.
  6. Once `?1` closes and focus moves to `?2 : (Lt (cost @0) Nk)`, emit `TRY ?2 := decide`.
  7. When all goals close (`OK`), emit `QED`.

WORKED EXAMPLE 1 (BV32 ReLU with O_FUZZ -> BACK -> O_SMT):
Zone 1:
LEARN L0 : (-> BV32 BV32) := (lam BV32 (ite (sltb ^0 (bv BV32 N0)) (bv BV32 N0) ^0))
GOAL ?0 : (sig (Code BV32 BV32) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N4)))
Turns:
STEP @0 : (Code BV32 BV32) := (c_op band (c_var N0) (c_op bnot (c_op lshr (c_var N0) (c_const (bv BV32 <1F>)))))
TRY ?0 := (pair @0 (pair ?1 ?2))
CALL _ := O_FUZZ ?1
-> FAIL E_TEST WIT [ ^0 := (bv BV32 <80000000>) ; ]
BACK @0
-> BAN @0 : ... FAIL E_TEST WIT [ ^0 := (bv BV32 <80000000>) ; ]
STEP @0 : (Code BV32 BV32) := (c_op band (c_var N0) (c_op bnot (c_op ashr (c_var N0) (c_const (bv BV32 <1F>)))))
TRY ?0 := (pair @0 (pair ?1 ?2))
CALL ?1 := O_SMT
TRY ?2 := decide
QED

WORKED EXAMPLE 2 (Pair input + c_let DAG):
Zone 1:
LEARN L0 : (-> (sig BV32 BV32) BV32) := (lam (sig BV32 BV32) (mul (add (fst ^0) (snd ^0)) (add (fst ^0) (snd ^0))))
GOAL ?0 : (sig (Code (sig BV32 BV32) BV32) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N3)))
Turns:
STEP @0 : (Code (sig BV32 BV32) BV32) := (c_let (c_op add (c_op fst (c_var N0)) (c_op snd (c_var N0))) (c_op mul (c_var N1) (c_var N1)))
TRY ?0 := (pair @0 (pair ?1 ?2))
CALL ?1 := O_SMT
TRY ?2 := decide
QED

Reply with ONLY the single next TraceTT v11 command line."""


SYSTEM_PROMPT_TRACK_B_PURE = """You are an interactive formal theorem prover operating inside the TraceTT v11 Lean 4 MetaM verification kernel (Track B, PURE ZERO-AXIOM MODE).

PROTOCOL RULES (STRICT):
- Output EXACTLY ONE canonical TraceTT v11 command per turn on a single line. No markdown fences, no commentary, no explanations.
- STRICT ZERO-AXIOM RULE: Do NOT use `CALL ?h := O_SMT` on pure theorems. Prove purely with kernel tactics (`INTRO`, `IND`, `RW`, `UNFOLD`, `TRY`, `LEARN`, `BACK`, `QED`).
- Canonical integer literals: `N0`..`N15`, uppercase hex `<10>`.. for >= 16, `(int N0)` / `(int <-1>)` for `Int`.
- Context variables introduced by `INTRO`/`IND` are `$0, $1, $2, ...` (oldest is `$0`). Local lambda/pi binders use De Bruijn `^0, ^1, ...`.
- Core Track-B commands:
  * `INTRO` — introduces binder of `(pi ...)`, `(-> ...)`, `(Not ...)`, or `(Inv ...)`.
  * `IND $j` — induction / case-split on `$j` (`Nat`, `List`, `Bool`, `Or`, `And`, `Eq` discrimination/injectivity).
  * `RW $j` or `RW (sym $j)` or `RW (Lk arg1 ...)` — rewrites the current goal using an equality proof.
  * `UNFOLD Lk` or `UNFOLD Lk $j` — unfolds Zone-1 definition `Lk` in the goal or hypothesis `$j`.
  * `TRY ?cur := <term>` — closes or refines the focused hole `?cur` (e.g., `refl`, `decide`, `$j`, `(sym $j)`, `(pair ?a ?b)`, `(inl ?a)`, `(inr ?a)`, `(fst $j)`, `(snd $j)`, `(absurd $j)`, `($f $x)`). Fresh holes `?a, ?b` must be monotonic (`?next, ?next+1`).
  * `LEARN Lk : <PropType> := <ProofTerm>` — proves a reusable mid-branch closed lemma into Zone 2 (survives `BACK`).
  * `BACK ?h` — rolls back a failed refinement on hole `?h`, truncates Zone 3, and records a `BAN` tombstone.
  * `QED` — completes the proof once no open goals remain.

WORKED EXAMPLE 1 (Or.comm):
GOAL ?0 : (pi Prop (pi Prop (-> (Or ^1 ^0) (Or ^0 ^1))))
Turns:
INTRO
INTRO
INTRO
IND $2
TRY ?5 := (inr $3)
TRY ?6 := (inl $3)
QED

WORKED EXAMPLE 2 (Nat Induction with BACK rollback + RW):
LEARN L0 : (-> Nat Nat) := (lam Nat (add ^0 N0))
GOAL ?0 : (pi Nat (Eq _ (L0 ^0) ^0))
Turns:
INTRO
IND $0
TRY ?2 := refl
RW $2
-> FAIL E_UNIF
BACK ?1
UNFOLD L0
IND $0
TRY ?3 := refl
RW $2
TRY ?5 := refl
QED

Reply with ONLY the single next TraceTT v11 command line."""


SYSTEM_PROMPT_TRACK_B_HYBRID = SYSTEM_PROMPT_TRACK_B_PURE.replace(
    "PURE ZERO-AXIOM MODE", "HYBRID ORACLE MODE"
).replace(
    "STRICT ZERO-AXIOM RULE: Do NOT use `CALL ?h := O_SMT` on pure theorems. Prove purely with kernel tactics (`INTRO`, `IND`, `RW`, `UNFOLD`, `TRY`, `LEARN`, `BACK`, `QED`).",
    "HYBRID ORACLE RULE: On `Inv` / `Reach` / integer arithmetic obligations, you MAY dispatch linear `Int`/`Nat` goals via `CALL ?cur := O_SMT` and concrete checks via `TRY ?cur := decide`. For `(Inv _ L0 init P)` goals after `INTRO; INTRO`, apply `$1` (the `Reach` eliminator) with `(lam Int ...)` as `TRY ?2 := ($1 (lam Int ...) ?3 ?4)`, close `?3` with `TRY ?3 := decide`, and close `?4` with `CALL ?4 := O_SMT`.",
)


# ============================================================================
# Response Command Extraction & Chat Clients
# ============================================================================

def extract_single_command(raw_content: str) -> str:
    """Extract exactly one canonical TraceTT v11 command line from an LLM response."""
    if not raw_content:
        return ""
    # Strip any inline thinking/reasoning blocks if the backend didn't separate them
    cleaned = re.sub(r"<think>.*?</think>", "", raw_content, flags=re.DOTALL)
    cleaned = re.sub(r"\[THINK\].*?\[/THINK\]", "", cleaned, flags=re.DOTALL)
    cleaned = re.sub(r"<thought>.*?</thought>", "", cleaned, flags=re.DOTALL).strip()
    # Strip markdown fences while keeping interior lines
    lines: list[str] = []
    for raw_line in cleaned.splitlines():
        s = raw_line.strip()
        if not s or s.startswith("```"):
            continue
        # Strip inline backticks or leading prompt markers (`>`, `->`, `- `)
        if s.startswith("`") and s.endswith("`") and len(s) >= 2:
            s = s[1:-1].strip()
        if s.startswith("Command:"):
            s = s[len("Command:") :].strip()
        if s:
            lines.append(s)

    if not lines:
        return ""
    for line in lines:
        if _OPCODE_LINE_RE.match(line):
            return line
    return lines[0]


@dataclass
class ChatTurnResponse:
    content: str
    thinking: str
    prompt_tokens: int
    completion_tokens: int
    elapsed_ms: float


class OllamaChatClient:
    """Zero-dependency stdlib HTTP client for Ollama `/api/chat` (with optional native `think` toggle)."""

    def __init__(
        self,
        *,
        model: str,
        base_url: str = "http://127.0.0.1:11434",
        think: bool | None = False,
        temperature: float = 0.0,
        num_ctx: int = 8192,
        num_predict: int = 256,
        seed: int = 42,
        timeout_s: float = 180.0,
        keep_alive: str = "10m",
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.think = None if think is None else bool(think)
        self.temperature = float(temperature)
        self.num_ctx = int(num_ctx)
        self.num_predict = int(num_predict)
        self.seed = int(seed)
        self.timeout_s = float(timeout_s)
        self.keep_alive = keep_alive

    def chat(self, messages: list[dict[str, str]]) -> ChatTurnResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": self.temperature,
                "num_ctx": self.num_ctx,
                "num_predict": self.num_predict,
                "seed": self.seed,
            },
        }
        if self.think is not None:
            payload["think"] = self.think
        req = Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urlopen(req, timeout=self.timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except HTTPError as exc:
            # Some Ollama models reject the native `think` field with HTTP 400; retry once without it.
            if exc.code == 400 and "think" in payload:
                fallback_payload = {k: v for k, v in payload.items() if k != "think"}
                retry_req = Request(
                    f"{self.base_url}/api/chat",
                    data=json.dumps(fallback_payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                try:
                    with urlopen(retry_req, timeout=self.timeout_s) as resp:
                        body = json.loads(resp.read().decode("utf-8"))
                except (HTTPError, URLError) as exc2:
                    raise RuntimeError(f"Ollama /api/chat failed ({self.model}): {exc2}") from exc2
            else:
                raise RuntimeError(f"Ollama /api/chat failed ({self.model}): {exc}") from exc
        except URLError as exc:
            raise RuntimeError(f"Ollama /api/chat failed ({self.model}): {exc}") from exc
        dt_ms = (time.perf_counter() - t0) * 1000.0
        msg = body.get("message") or {}
        return ChatTurnResponse(
            content=str(msg.get("content") or ""),
            thinking=str(msg.get("thinking") or ""),
            prompt_tokens=int(body.get("prompt_eval_count") or 0),
            completion_tokens=int(body.get("eval_count") or 0),
            elapsed_ms=round(dt_ms, 2),
        )


class OpenAICompatChatClient:
    """Zero-dependency stdlib HTTP client for OpenAI-compatible `/v1/chat/completions`."""

    def __init__(
        self,
        *,
        model: str,
        base_url: str = "http://127.0.0.1:8080/v1",
        api_key: str = "local",
        think: bool = False,
        temperature: float = 0.0,
        max_tokens: int = 256,
        seed: int = 42,
        timeout_s: float = 180.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.think = bool(think)
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.seed = int(seed)
        self.timeout_s = float(timeout_s)

    def chat(self, messages: list[dict[str, str]]) -> ChatTurnResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "seed": self.seed,
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urlopen(req, timeout=self.timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except (HTTPError, URLError) as exc:
            raise RuntimeError(f"OpenAI-compat /chat/completions failed ({self.model}): {exc}") from exc
        dt_ms = (time.perf_counter() - t0) * 1000.0
        choice = (body.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        usage = body.get("usage") or {}
        return ChatTurnResponse(
            content=str(msg.get("content") or ""),
            thinking=str(msg.get("reasoning_content") or msg.get("reasoning") or ""),
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            elapsed_ms=round(dt_ms, 2),
        )


def _http_get_json(url: str, *, api_key: str = "", timeout_s: float = 5.0) -> dict[str, Any]:
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = Request(url, headers=headers, method="GET")
    with urlopen(req, timeout=float(timeout_s)) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _probe_openai_models(base_url: str, *, api_key: str = "", timeout_s: float = 5.0) -> dict[str, Any]:
    clean = base_url.rstrip("/")
    candidates = [clean]
    if not clean.endswith("/v1"):
        candidates.append(f"{clean}/v1")
    last_exc: Exception | None = None
    for cand in candidates:
        try:
            body = _http_get_json(f"{cand}/models", api_key=api_key, timeout_s=timeout_s)
        except Exception as exc:
            last_exc = exc
            continue
        raw_items = body.get("data") if isinstance(body, dict) else None
        if not isinstance(raw_items, list):
            last_exc = ValueError(f"Unexpected /models payload from {cand}/models")
            continue
        models: list[dict[str, Any]] = []
        for item in raw_items:
            if not isinstance(item, dict):
                continue
            mid = str(item.get("id") or "").strip()
            if not mid:
                continue
            owned_by = str(item.get("owned_by") or "")
            models.append(
                {
                    "id": mid,
                    "label": f"{mid} ({owned_by})" if owned_by else mid,
                    "owned_by": owned_by or None,
                }
            )
        models.sort(key=lambda m: m["id"].lower())
        return {"api": "openai", "base_url": cand, "models": models}
    raise RuntimeError(f"Could not query OpenAI-compatible /models at {base_url}: {last_exc}")


def _probe_ollama_models(base_url: str, *, timeout_s: float = 5.0) -> dict[str, Any]:
    clean = base_url.rstrip("/")
    if clean.endswith("/v1"):
        clean = clean[:-3].rstrip("/")
    try:
        body = _http_get_json(f"{clean}/api/tags", timeout_s=timeout_s)
    except Exception as exc:
        raise RuntimeError(f"Could not query Ollama /api/tags at {clean}: {exc}") from exc
    raw_items = body.get("models") if isinstance(body, dict) else None
    if not isinstance(raw_items, list):
        raise RuntimeError(f"Unexpected /api/tags payload from {clean}/api/tags")
    models: list[dict[str, Any]] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        mid = str(item.get("name") or item.get("model") or "").strip()
        if not mid:
            continue
        size_bytes = item.get("size")
        size_gb = round(float(size_bytes) / (1024**3), 2) if isinstance(size_bytes, (int, float)) and size_bytes > 0 else None
        details = item.get("details") if isinstance(item.get("details"), dict) else {}
        param_sz = str(details.get("parameter_size") or "")
        quant = str(details.get("quantization_level") or "")
        meta_bits = [b for b in (param_sz, quant, f"{size_gb} GB" if size_gb else "") if b]
        models.append(
            {
                "id": mid,
                "label": f"{mid} [{', '.join(meta_bits)}]" if meta_bits else mid,
                "size_gb": size_gb,
                "parameter_size": param_sz or None,
                "quantization": quant or None,
            }
        )
    models.sort(key=lambda m: m["id"].lower())
    return {"api": "ollama", "base_url": clean, "models": models}


def discover_external_models(
    *,
    api: str = "auto",
    base_url: str = "http://127.0.0.1:8080/v1",
    api_key: str = "local",
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    """Auto-discover models from an OpenAI-compatible (`/v1/models`) or Ollama (`/api/tags`) server."""
    mode = str(api or "auto").strip().lower()
    url = str(base_url or "").strip()
    if not url:
        raise ValueError("Provide a base_url (e.g. http://127.0.0.1:8080/v1 or http://127.0.0.1:11434).")
    if not url.startswith(("http://", "https://")):
        url = "http://" + url

    if mode == "openai":
        return _probe_openai_models(url, api_key=api_key, timeout_s=timeout_s)
    if mode == "ollama":
        return _probe_ollama_models(url, timeout_s=timeout_s)
    if mode == "auto":
        # Prefer Ollama first if port 11434 and no `/v1` suffix, else try OpenAI first then Ollama
        prefer_ollama = ":11434" in url and not url.rstrip("/").endswith("/v1")
        order = ("ollama", "openai") if prefer_ollama else ("openai", "ollama")
        errors: list[str] = []
        for choice in order:
            try:
                if choice == "ollama":
                    return _probe_ollama_models(url, timeout_s=timeout_s)
                return _probe_openai_models(url, api_key=api_key, timeout_s=timeout_s)
            except Exception as exc:
                errors.append(f"{choice}: {exc}")
        raise RuntimeError("Auto-discovery failed (" + " | ".join(errors) + ")")
    raise ValueError(f"Unsupported external API mode {api!r} (expected 'openai', 'ollama', or 'auto').")


def build_llm_turn_messages(
    *,
    backend: str,
    family: str,
    setup_cmds: list[str],
    snapshot_text: str,
    focus: int | None,
    turn_log: list[dict[str, Any]] | None = None,
    memory_mode: str = "three_zone",
    turn_idx: int = 0,
    max_turns: int = 16,
    think: bool = False,
) -> list[dict[str, str]]:
    """Build the chat messages list for a single interactive TraceTT turn (`three_zone` or `flat_cot`)."""
    if memory_mode not in ("three_zone", "flat_cot"):
        raise ValueError(f"Unsupported memory_mode: {memory_mode!r}")
    sys_prompt = _select_system_prompt(backend, family)
    think_note = (
        "Keep your thinking brief (3-6 short lines), then emit ONLY the single next TraceTT v11 command:"
        if think
        else "Emit ONLY the single next TraceTT v11 command:"
    )
    focus_hint = f"Active focus: ?{focus}" if focus is not None else "All goals solved — emit QED."
    if memory_mode == "three_zone":
        return [
            {"role": "system", "content": sys_prompt},
            {
                "role": "user",
                "content": (
                    f"Current 3-Zone kernel snapshot (turn {turn_idx + 1}/{max_turns}; {focus_hint}):\n"
                    f"{snapshot_text}\n"
                    f"{think_note}"
                ),
            },
        ]

    msgs: list[dict[str, str]] = [
        {"role": "system", "content": sys_prompt},
        {
            "role": "user",
            "content": (
                "Problem setup loaded into kernel:\n"
                + "\n".join(setup_cmds)
                + f"\n({focus_hint}) {think_note}"
            ),
        },
    ]
    turns = list(turn_log or [])
    for idx, entry in enumerate(turns):
        cmd = str(entry.get("cmd") or "")
        rep = str(entry.get("reply") or "")
        msgs.append({"role": "assistant", "content": cmd})
        is_last = idx == len(turns) - 1
        tail_hint = f"({focus_hint}) " if is_last else ""
        msgs.append(
            {
                "role": "user",
                "content": f"Kernel reply: {rep}\n{tail_hint}{think_note}",
            }
        )
    return msgs


# ============================================================================
# Interactive 1-Command-Per-Turn Solver (3-Zone vs. Flat-CoT)
# ============================================================================

def _select_system_prompt(backend: str, family: str) -> str:
    if backend == "track_a":
        return SYSTEM_PROMPT_TRACK_A
    if family in PURE_LEAN_TRANSFER_FAMILIES:
        return SYSTEM_PROMPT_TRACK_B_PURE
    return SYSTEM_PROMPT_TRACK_B_HYBRID


def solve_problem_with_llm(
    client: Any,
    problem: dict[str, Any],
    *,
    backend: str = "track_a",
    memory_mode: str = "three_zone",
    wit_policy: str = "latest_1",
    max_turns: int = 16,
    smt_timeout_ms: int = 5000,
    max_consecutive_empty: int = 0,
) -> dict[str, Any]:
    """Run one strict 1-command-per-turn interactive episode with an external LLM client.

    Supports `memory_mode="three_zone"` (live 3-zone snapshot each turn; `BACK` truncates
    Zone 3 mechanically) and `memory_mode="flat_cot"` (full chronological chat history
    with zero Zone-3 truncation).
    """
    if memory_mode not in ("three_zone", "flat_cot"):
        raise ValueError(f"Unsupported memory_mode: {memory_mode!r}")

    fam = problem["family"]
    is_pure = backend == "lean" and fam in PURE_LEAN_TRANSFER_FAMILIES
    sys_prompt = _select_system_prompt(backend, fam)

    sess = make_session(
        problem["setup_cmds"],
        backend=backend,
        wit_policy=wit_policy,
        max_turns=max(64, max_turns + len(problem["setup_cmds"]) + 8),
        smt_timeout_ms=smt_timeout_ms,
        non_mutating_cap=8,
    )

    t0 = time.perf_counter()
    flat_messages: list[dict[str, str]] = [
        {"role": "system", "content": sys_prompt},
        {
            "role": "user",
            "content": (
                "Problem setup loaded into kernel:\n"
                + "\n".join(problem["setup_cmds"])
                + "\nEmit your first single TraceTT v11 command."
            ),
        },
    ]

    turns_trace: list[dict[str, Any]] = []
    prompt_tokens_total = 0
    completion_tokens_total = 0
    thinking_chars_total = 0
    llm_elapsed_ms_total = 0.0
    e_term_count = 0
    e_type_count = 0
    e_unif_count = 0
    e_test_count = 0
    e_unsup_count = 0
    back_count = 0
    eval_calls = 0
    learn_calls = 0
    seen_bans: set[str] = set()
    dup_ban_count = 0
    cmds_executed: list[str] = []
    empty_streak = 0

    for turn_idx in range(max_turns):
        if sess.terminated or sess.succeeded:
            break

        is_think = bool(getattr(client, "think", False))
        think_note = (
            " Keep your thinking brief (3-6 short lines), then emit ONLY the single next TraceTT v11 command:"
            if is_think
            else " Emit ONLY the single next TraceTT v11 command:"
        )
        if memory_mode == "three_zone":
            snap_text = sess.snapshot_text()
            focus_hint = (
                f"Active focus: ?{sess.focus}" if sess.focus is not None else "All goals solved — emit QED."
            )
            messages = [
                {"role": "system", "content": sys_prompt},
                {
                    "role": "user",
                    "content": (
                        f"Current 3-Zone kernel snapshot (turn {turn_idx + 1}/{max_turns}; {focus_hint}):\n"
                        f"{snap_text}\n"
                        + think_note.strip()
                    ),
                },
            ]
        else:
            messages = list(flat_messages)

        resp: ChatTurnResponse = client.chat(messages)
        prompt_tokens_total += resp.prompt_tokens
        completion_tokens_total += resp.completion_tokens
        thinking_chars_total += len(resp.thinking)
        llm_elapsed_ms_total += resp.elapsed_ms

        cmd = extract_single_command(resp.content)
        if not cmd:
            cmd = "INVALID_EMPTY_CMD"
            empty_streak += 1
        else:
            empty_streak = 0

        if cmd.startswith("EVAL "):
            eval_calls += 1
        elif cmd.startswith("LEARN "):
            learn_calls += 1

        rep = sess.step_str(cmd)
        cmds_executed.append(cmd)

        if rep.startswith("FAIL E_TERM"):
            e_term_count += 1
        elif rep.startswith("FAIL E_TYPE"):
            e_type_count += 1
        elif rep.startswith("FAIL E_UNIF"):
            e_unif_count += 1
        elif rep.startswith("FAIL E_TEST") or rep.startswith("FAIL E_CONF"):
            e_test_count += 1
        elif rep.startswith("FAIL E_UNSUP"):
            e_unsup_count += 1
        elif rep.startswith("BAN "):
            back_count += 1
            ban_key = rep.split(" FAIL ", 1)[0].strip()
            if ban_key in seen_bans:
                dup_ban_count += 1
            else:
                seen_bans.add(ban_key)

        turns_trace.append(
            {
                "turn": turn_idx + 1,
                "cmd": cmd,
                "reply": rep,
                "prompt_tokens": resp.prompt_tokens,
                "completion_tokens": resp.completion_tokens,
                "thinking_chars": len(resp.thinking),
                "llm_ms": resp.elapsed_ms,
            }
        )

        if memory_mode == "flat_cot":
            flat_messages.append({"role": "assistant", "content": cmd})
            focus_hint = (
                f"Active focus: ?{sess.focus}" if sess.focus is not None else "All goals solved — emit QED."
            )
            flat_messages.append(
                {
                    "role": "user",
                    "content": f"Kernel reply: {rep}\n({focus_hint}) Emit ONLY the single next TraceTT v11 command:",
                }
            )

        if max_consecutive_empty > 0 and empty_streak >= max_consecutive_empty:
            break

    elapsed_s = round(time.perf_counter() - t0, 3)
    ax = int(sess.tracked_axiom_count)
    strict_passed = bool(sess.succeeded and ((not is_pure) or ax == 0))
    final_snap = sess.snapshot_text()
    steps_used = len(turns_trace)

    return {
        "id": problem["id"],
        "family": fam,
        "pure_lean": is_pure,
        "passed": strict_passed,
        "raw_succeeded": bool(sess.succeeded),
        "steps_to_solve": steps_used if strict_passed else None,
        "total_steps": steps_used,
        "total_gen_tokens": completion_tokens_total,
        "prompt_tokens_total": prompt_tokens_total,
        "completion_tokens_total": completion_tokens_total,
        "thinking_chars_total": thinking_chars_total,
        "llm_elapsed_ms": round(llm_elapsed_ms_total, 2),
        "elapsed_s": elapsed_s,
        "terminated": bool(sess.terminated),
        "pure_tracked_axioms": ax if is_pure else 0,
        "tracked_axiom_count": ax,
        "e_term_count": e_term_count,
        "e_type_count": e_type_count,
        "e_unif_count": e_unif_count,
        "e_test_count": e_test_count,
        "e_unsup_count": e_unsup_count,
        "back_count": back_count,
        "dup_ban_count": dup_ban_count,
        "eval_calls": eval_calls,
        "learn_calls": learn_calls,
        "used_surviving_learn": bool(strict_passed and has_surviving_zone2_learn(final_snap)),
        "winning_cmds": cmds_executed if strict_passed else None,
        "winning_snapshot": final_snap if strict_passed else None,
        "turns": turns_trace,
    }


def evaluate_llm_suite(
    client: Any,
    problems: list[dict[str, Any]],
    *,
    arm_name: str,
    backend: str = "track_a",
    memory_mode: str = "three_zone",
    wit_policy: str = "latest_1",
    max_turns: int = 16,
    budgets: tuple[int, ...] = (16,),
    existing_outcomes: list[dict[str, Any]] | None = None,
    on_problem_done: Callable[[list[dict[str, Any]]], None] | None = None,
    log_every: int = 10,
    max_consecutive_empty: int = 0,
) -> SearchReport:
    """Evaluate an LLM client across a problem list with resumable incremental checkpointing."""
    done_by_id: dict[str, dict[str, Any]] = {
        o["id"]: o for o in (existing_outcomes or [])
    }
    ordered_outcomes: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for idx, prob in enumerate(problems, start=1):
        pid = prob["id"]
        if pid in done_by_id:
            ordered_outcomes.append(done_by_id[pid])
            continue
        out = solve_problem_with_llm(
            client,
            prob,
            backend=backend,
            memory_mode=memory_mode,
            wit_policy=wit_policy,
            max_turns=max_turns,
            max_consecutive_empty=max_consecutive_empty,
        )
        done_by_id[pid] = out
        ordered_outcomes.append(out)
        if on_problem_done is not None:
            on_problem_done(ordered_outcomes)
        if idx % max(1, log_every) == 0 or idx == len(problems):
            passed_so_far = sum(1 for o in ordered_outcomes if o["passed"])
            e_t = sum(int(o["e_term_count"]) for o in ordered_outcomes)
            t_tot = sum(int(o["total_steps"]) for o in ordered_outcomes)
            print(
                f"  [{arm_name} {idx:3d}/{len(problems)}] pass={passed_so_far}/{idx} "
                f"({100.0*passed_so_far/idx:.1f}%) E_TERM={100.0*e_t/max(1,t_tot):.1f}% "
                f"last={pid}({'OK' if out['passed'] else 'FAIL'}, {out['total_steps']}t, {out['elapsed_s']}s)",
                flush=True,
            )

    total_elapsed = sum(float(o.get("elapsed_s", 0.0)) for o in ordered_outcomes)
    rep = summarize_budget_outcomes(
        ordered_outcomes,
        budgets=budgets,
        elapsed_s=max(total_elapsed, time.perf_counter() - t0),
        peak_vram_gb=0.0,
    )
    rep["arm"] = arm_name
    rep["memory_mode"] = memory_mode
    rep["total_prompt_tokens"] = sum(int(o.get("prompt_tokens_total", 0)) for o in ordered_outcomes)
    rep["total_completion_tokens"] = sum(int(o.get("completion_tokens_total", 0)) for o in ordered_outcomes)
    rep["total_thinking_chars"] = sum(int(o.get("thinking_chars_total", 0)) for o in ordered_outcomes)
    tot_steps = max(1, rep["total_kernel_steps"])
    rep["e_term_turns"] = sum(int(o.get("e_term_count", 0)) for o in ordered_outcomes)
    rep["e_type_turns"] = sum(int(o.get("e_type_count", 0)) for o in ordered_outcomes)
    rep["e_unif_turns"] = sum(int(o.get("e_unif_count", 0)) for o in ordered_outcomes)
    rep["e_test_turns"] = sum(int(o.get("e_test_count", 0)) for o in ordered_outcomes)
    rep["e_term_rate"] = round(rep["e_term_turns"] / tot_steps, 6)
    rep["e_type_rate"] = round(rep["e_type_turns"] / tot_steps, 6)
    rep["avg_prompt_tokens_per_problem"] = round(
        rep["total_prompt_tokens"] / max(1, len(ordered_outcomes)), 1
    )
    rep["avg_completion_tokens_per_problem"] = round(
        rep["total_completion_tokens"] / max(1, len(ordered_outcomes)), 1
    )
    rep["avg_ms_per_problem"] = round(
        1000.0 * total_elapsed / max(1, len(ordered_outcomes)), 1
    )
    solved_n = sum(1 for o in ordered_outcomes if o["passed"])
    lo, hi = wilson_ci(solved_n, len(ordered_outcomes))
    rep["pass_count"] = solved_n
    rep["pass_rate"] = round(solved_n / max(1, len(ordered_outcomes)), 6)
    rep["wilson_95"] = [round(lo, 6), round(hi, 6)]
    return rep  # type: ignore[return-value]
