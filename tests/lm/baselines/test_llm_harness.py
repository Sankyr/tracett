"""Fast CPU unit tests for the Phase 7.1 external LLM interactive harness (Experiment 17)."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading

from tracett_lm.baselines.llm_harness import (
    ChatTurnResponse,
    OllamaChatClient,
    OpenAICompatChatClient,
    build_llm_turn_messages,
    discover_external_models,
    evaluate_llm_suite,
    extract_single_command,
    solve_problem_with_llm,
)
from tracett_lm.eval.benchmarks.lean_transfer import LEAN_EXTENDED_TRANSFER_BENCHMARK
from tracett_lm.eval.benchmarks.souper import SOUPER_TRANSFER_BENCHMARK


class _ScriptedClient:
    """Deterministic fake chat client testing 1-command-per-turn interactive loops."""

    def __init__(self, responses: list[tuple[str, str]]) -> None:
        self.responses = list(responses)
        self.seen_messages: list[list[dict[str, str]]] = []
        self._idx = 0

    def chat(self, messages: list[dict[str, str]]) -> ChatTurnResponse:
        self.seen_messages.append(messages)
        if self._idx < len(self.responses):
            content, thinking = self.responses[self._idx]
            self._idx += 1
        else:
            content, thinking = ("QED", "")
        return ChatTurnResponse(
            content=content,
            thinking=thinking,
            prompt_tokens=sum(len(m["content"].split()) for m in messages),
            completion_tokens=max(1, len(content.split())),
            elapsed_ms=5.0,
        )


def test_extract_single_command_strips_think_fences_and_commentary() -> None:
    assert extract_single_command("```tracett\nSTEP @0 : (Code BV32 BV32) := (c_var N0)\n```") == (
        "STEP @0 : (Code BV32 BV32) := (c_var N0)"
    )
    assert extract_single_command("<think>let me check x+0=x</think>\nSure:\n`TRY ?2 := decide`") == (
        "TRY ?2 := decide"
    )
    assert extract_single_command("[THINK]mistral reasoning\nline2[/THINK]\nINTRO") == "INTRO"
    assert extract_single_command("<thought>brief note</thought>\nQED") == "QED"
    assert extract_single_command("Command: BACK @0\nextra line ignored") == "BACK @0"


def test_solve_problem_with_llm_three_zone_vs_flat_cot_track_a() -> None:
    prob = next(r for r in SOUPER_TRANSFER_BENCHMARK if r["id"] == "Souper.alg.add_zero_bv32")
    # Scripted trace: make a mistake -> O_FUZZ fail -> BACK @0 -> fix -> O_SMT -> decide -> QED
    script = [
        ("STEP @0 : (Code BV32 BV32) := (c_const (bv BV32 N0))", "try const 0"),
        ("TRY ?0 := (pair @0 (pair ?1 ?2))", ""),
        ("CALL _ := O_FUZZ ?1", ""),
        ("BACK @0", "rollback wrong attempt"),
        ("STEP @0 : (Code BV32 BV32) := (c_var N0)", "identity!"),
        ("TRY ?0 := (pair @0 (pair ?1 ?2))", ""),
        ("CALL ?1 := O_SMT", ""),
        ("TRY ?2 := decide", ""),
        ("QED", ""),
    ]

    c_3z = _ScriptedClient(script)
    r_3z = solve_problem_with_llm(c_3z, prob, backend="track_a", memory_mode="three_zone", max_turns=16)
    assert r_3z["passed"] is True
    assert r_3z["back_count"] == 1
    assert r_3z["e_test_count"] == 1
    assert r_3z["e_term_count"] == 0
    assert r_3z["thinking_chars_total"] > 0
    # In three_zone mode, every turn sends exactly 2 messages (system + live snapshot)
    assert all(len(m) == 2 for m in c_3z.seen_messages)

    c_flat = _ScriptedClient(script)
    r_flat = solve_problem_with_llm(c_flat, prob, backend="track_a", memory_mode="flat_cot", max_turns=16)
    assert r_flat["passed"] is True
    # In flat_cot mode, chat history grows monotonically across turns without Zone-3 truncation
    assert len(c_flat.seen_messages[-1]) > len(c_flat.seen_messages[0])
    assert r_flat["prompt_tokens_total"] > r_3z["prompt_tokens_total"]


def test_solve_problem_with_llm_lean_pure_zero_axiom_enforcement() -> None:
    prob = next(r for r in LEAN_EXTENDED_TRANSFER_BENCHMARK if r["id"] == "Init.Data.Nat.zero_add")
    script = [
        ("INTRO", ""),
        ("TRY ?1 := refl", ""),
        ("QED", ""),
    ]
    rep = evaluate_llm_suite(
        _ScriptedClient(script),
        [prob],
        arm_name="scripted_lean",
        backend="lean",
        memory_mode="three_zone",
        max_turns=16,
        budgets=(16,),
    )
    assert rep["pass_count"] == 1
    assert rep["pure_lean_passed_0ax"] == 1
    assert rep["pure_tracked_axioms"] == 0
    assert rep["e_term_rate"] == 0.0


def test_solve_problem_with_llm_max_consecutive_empty_early_stop() -> None:
    prob = next(r for r in SOUPER_TRANSFER_BENCHMARK if r["id"] == "Souper.alg.add_zero_bv32")
    # Simulate thinking-budget overruns emitting empty content every turn
    script = [("", "long thinking overrun...")] * 10
    res = solve_problem_with_llm(
        _ScriptedClient(script),
        prob,
        backend="track_a",
        memory_mode="three_zone",
        max_turns=8,
        max_consecutive_empty=3,
    )
    assert res["passed"] is False
    assert res["total_steps"] == 3
    assert res["e_term_count"] == 3


def test_discover_external_models_and_ollama_think_fallback() -> None:
    """Verify OpenAI /v1/models, Ollama /api/tags discovery, auto-detect, and Ollama 400 fallback."""
    seen_ollama_payloads: list[dict] = []

    class _MockLLMHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            return

        def _send(self, code: int, payload: dict) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/v1/models":
                self._send(
                    HTTPStatus.OK,
                    {
                        "object": "list",
                        "data": [
                            {"id": "deepseek-v4.1-flash", "owned_by": "local"},
                            {"id": "mistral-nemochonk-nano", "owned_by": "local"},
                        ],
                    },
                )
                return
            if self.path == "/api/tags":
                self._send(
                    HTTPStatus.OK,
                    {
                        "models": [
                            {
                                "name": "muse-glimmer:1.5",
                                "size": 4 * 1024**3,
                                "details": {"parameter_size": "7B", "quantization_level": "Q4_K_M"},
                            }
                        ]
                    },
                )
                return
            self._send(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0") or "0")
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            if self.path == "/api/chat":
                seen_ollama_payloads.append(body)
                if "think" in body:
                    self._send(HTTPStatus.BAD_REQUEST, {"error": "model does not support thinking"})
                    return
                self._send(
                    HTTPStatus.OK,
                    {
                        "message": {"content": "INTRO", "thinking": ""},
                        "prompt_eval_count": 40,
                        "eval_count": 2,
                    },
                )
                return
            if self.path == "/v1/chat/completions":
                self._send(
                    HTTPStatus.OK,
                    {
                        "choices": [{"message": {"content": "QED", "reasoning_content": "done"}}],
                        "usage": {"prompt_tokens": 30, "completion_tokens": 1},
                    },
                )
                return
            self._send(HTTPStatus.NOT_FOUND, {"error": "not found"})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockLLMHandler)
    port = srv.server_address[1]
    base = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        # OpenAI discovery (with automatic /v1 suffix fallback)
        oa = discover_external_models(api="openai", base_url=base)
        assert oa["api"] == "openai"
        assert oa["base_url"] == f"{base}/v1"
        assert [m["id"] for m in oa["models"]] == ["deepseek-v4.1-flash", "mistral-nemochonk-nano"]

        # Ollama discovery
        ol = discover_external_models(api="ollama", base_url=base)
        assert ol["api"] == "ollama"
        assert ol["models"][0]["id"] == "muse-glimmer:1.5"
        assert "Q4_K_M" in ol["models"][0]["label"]

        # Auto-detect picks OpenAI on non-11434 port
        au = discover_external_models(api="auto", base_url=base)
        assert au["api"] == "openai" and len(au["models"]) == 2

        # Ollama HTTP 400 retry without `think`
        c_ol = OllamaChatClient(model="muse-glimmer:1.5", base_url=base, think=False)
        r_ol = c_ol.chat([{"role": "user", "content": "hi"}])
        assert r_ol.content == "INTRO"
        assert len(seen_ollama_payloads) == 2
        assert "think" in seen_ollama_payloads[0] and "think" not in seen_ollama_payloads[1]

        # OpenAI chat smoke
        c_oa = OpenAICompatChatClient(model="deepseek-v4.1-flash", base_url=f"{base}/v1")
        r_oa = c_oa.chat([{"role": "user", "content": "hi"}])
        assert r_oa.content == "QED" and r_oa.thinking == "done"

        # build_llm_turn_messages for 3-zone vs flat_cot
        m_3z = build_llm_turn_messages(
            backend="lean",
            family="Init.Data.Nat",
            setup_cmds=["GOAL ?0 : (pi Nat (Eq _ ^0 ^0))"],
            snapshot_text="<BOS> GOAL ?0 : (pi Nat (Eq _ ^0 ^0)) <Z2> <Z3>",
            focus=0,
            memory_mode="three_zone",
        )
        assert len(m_3z) == 2
        m_flat = build_llm_turn_messages(
            backend="lean",
            family="Init.Data.Nat",
            setup_cmds=["GOAL ?0 : (pi Nat (Eq _ ^0 ^0))"],
            snapshot_text="",
            focus=1,
            turn_log=[{"cmd": "INTRO", "reply": "OK [ ?1 ]"}],
            memory_mode="flat_cot",
        )
        assert len(m_flat) == 4
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=2)

