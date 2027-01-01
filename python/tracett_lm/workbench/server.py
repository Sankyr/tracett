"""Interactive Local TraceTT Language Workbench HTTP Server & CLI Entrypoint."""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
import json
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import torch
import tracett_core

from tracett_lm.baselines.classical import (  # noqa: F401
    run_classical_track_a_budgeted,
    run_classical_track_b_bfs,
    run_random_mask_search,
)
from tracett_lm.baselines.llm_harness import discover_external_models  # noqa: F401
from tracett_lm.search import (  # noqa: F401
    run_arm_a_best_of_n,
    run_arm_b_ban_escalation,
    run_arm_c_bfs_tree,
    run_arm_d_ban_mcts,
)
from tracett_lm.workbench.catalog import (  # noqa: F401
    SEARCH_STRATEGIES,
    SPEC_WORKED_EXAMPLES,
    WORKBENCH_DATASET_SPECS,
    WORKBENCH_PROCEDURAL_SOURCES,
    build_catalog_payload,
    list_dataset_problems,
    load_dataset_source,
)
from tracett_lm.workbench.pretty import pretty_print_cmd
from tracett_lm.workbench.state import (  # noqa: F401
    ExternalModelManager,
    ModelManager,
    ValueHeadManager,
    WorkbenchState,
    _extract_first_wit_val,
    _format_arch_preset_badge,
    _safe_detokenize,
    discover_checkpoints,
    discover_value_heads,
    evaluate_wit_counterexample,
    infer_checkpoint_metadata,
)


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

                if path == "/api/session/certificates":
                    with state._lock:
                        self._send_json(state.export_certificates())
                    return

                if path == "/api/lemmas":
                    top_k = int(qs.get("top_k", ["4"])[0])
                    with state._lock:
                        self._send_json(state.get_lemma_bank_info(top_k=top_k))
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
                            source_text=body.get("source_text") or body.get("souper_text") or body.get("lean_source"),
                            cost_bound=body.get("cost_bound"),
                            title=body.get("title"),
                            backend=body.get("backend") or None,
                            wit_policy=body.get("wit_policy") or None,
                            max_turns=body.get("max_turns"),
                            smt_timeout_ms=body.get("smt_timeout_ms"),
                            non_mutating_cap=body.get("non_mutating_cap"),
                            ban_blocking=body.get("ban_blocking"),
                            seed=body.get("seed"),
                        )
                        self._send_json(res)
                        return

                    if path == "/api/lemmas/inject":
                        res = state.inject_lemmas(
                            lemma_names=body.get("lemmas") or None,
                            top_k=int(body.get("top_k", 4)),
                        )
                        self._send_json(res)
                        return

                    if path == "/api/session/verify_lean_cli":
                        res = state.verify_exported_lean_cli(
                            timeout_s=float(body.get("timeout_s", 30.0)),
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
                                ban_blocking=body.get("ban_blocking"),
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
                        if state.value_head_manager is not None:
                            state.value_head_manager.unload()
                        self._send_json(state.get_state())
                        return

                    if path == "/api/model/value":
                        assert state.model_manager is not None
                        assert state.value_head_manager is not None
                        vh_name = body.get("value_head")
                        if not vh_name:
                            self._send_json({"loaded": False, "value": None})
                            return
                        ckpt = body.get("checkpoint") or None
                        device = str(body.get("device", "cpu"))
                        if ckpt:
                            backbone = state.model_manager.ensure_loaded(ckpt, device=device)
                        elif state.model_manager.model is not None:
                            backbone = state.model_manager.model
                        else:
                            raise ValueError("Select a policy checkpoint to score V(snapshot).")
                        nl_raw = body.get("num_loops")
                        res = state.value_head_manager.score_snapshot(
                            backbone,
                            state.session,
                            flat_history=state.flat_history,
                            vh_name=str(vh_name),
                            device=state.model_manager.loaded_device,
                            strip_wit=bool(body.get("strip_wit", False)),
                            flat_cot=bool(body.get("flat_cot", False)),
                            num_loops=int(nl_raw) if nl_raw not in (None, "") else None,
                        )
                        self._send_json(res)
                        return

                    if path == "/api/model/next_probs":
                        assert state.model_manager is not None
                        pref = body.get("tokens")
                        if pref is None:
                            txt = str(body.get("text") or "")
                            pref = list(tracett_core.py_tokenize(txt)) if txt.strip() else []
                        nl_raw = body.get("num_loops")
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
                            num_loops=int(nl_raw) if nl_raw not in (None, "") else None,
                        )
                        self._send_json(res)
                        return

                    if path == "/api/external/models":
                        assert state.external_model_manager is not None
                        res = state.external_model_manager.discover(
                            api=str(body.get("api", "auto")),
                            base_url=str(body.get("base_url", "http://127.0.0.1:8080/v1")),
                            api_key=str(body.get("api_key", "local")),
                            timeout_s=float(body.get("timeout_s", 5.0)),
                        )
                        self._send_json(res)
                        return

                    if path == "/api/model/suggest":
                        provider = str(body.get("provider", "local")).strip().lower()
                        if provider == "external":
                            assert state.external_model_manager is not None
                            pred = state.external_model_manager.predict_next_command(
                                state.session,
                                problem=state.problem,
                                backend=state.backend,
                                turn_log=state.turn_log,
                                api=str(body.get("api", "openai")),
                                base_url=str(body.get("base_url", "http://127.0.0.1:8080/v1")),
                                model=str(body.get("model", "")),
                                api_key=str(body.get("api_key", "local")),
                                memory_mode=str(body.get("memory_mode", "three_zone")),
                                think=bool(body.get("think", False)),
                                temperature=float(body.get("temperature", 0.0)),
                                max_tokens=int(body.get("max_tokens", 256)),
                                seed=body.get("seed"),
                                timeout_s=float(body.get("timeout_s", 180.0)),
                                max_turns=int(body.get("max_turns", 16)),
                            )
                            self._send_json({"suggestion": pred, "state": state.get_state()})
                            return
                        assert state.model_manager is not None
                        ckpt = body.get("checkpoint")
                        if not ckpt:
                            raise ValueError("Select a checkpoint first")
                        pbt = body.get("post_ban_temperature")
                        nl_raw = body.get("num_loops")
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
                            backend=state.backend,
                            num_loops=int(nl_raw) if nl_raw not in (None, "") else None,
                            kv_cache_mode=body.get("kv_cache_mode"),
                        )
                        self._send_json({"suggestion": pred, "state": state.get_state()})
                        return

                    if path == "/api/model/step":
                        provider = str(body.get("provider", "local")).strip().lower()
                        if provider == "external":
                            assert state.external_model_manager is not None
                            if state.session.terminated:
                                self._send_json({"suggestion": None, "state": state.get_state()})
                                return
                            pred = state.external_model_manager.predict_next_command(
                                state.session,
                                problem=state.problem,
                                backend=state.backend,
                                turn_log=state.turn_log,
                                api=str(body.get("api", "openai")),
                                base_url=str(body.get("base_url", "http://127.0.0.1:8080/v1")),
                                model=str(body.get("model", "")),
                                api_key=str(body.get("api_key", "local")),
                                memory_mode=str(body.get("memory_mode", "three_zone")),
                                think=bool(body.get("think", False)),
                                temperature=float(body.get("temperature", 0.0)),
                                max_tokens=int(body.get("max_tokens", 256)),
                                seed=body.get("seed"),
                                timeout_s=float(body.get("timeout_s", 180.0)),
                                max_turns=int(body.get("max_turns", 16)),
                            )
                            cmd_to_exec = pred["cmd"] or "INVALID_EMPTY_CMD"
                            new_state = state.execute_command(cmd_str=cmd_to_exec)
                            self._send_json({"suggestion": pred, "state": new_state})
                            return
                        assert state.model_manager is not None
                        ckpt = body.get("checkpoint")
                        if not ckpt:
                            raise ValueError("Select a checkpoint first")
                        if state.session.terminated:
                            self._send_json({"suggestion": None, "state": state.get_state()})
                            return
                        pbt = body.get("post_ban_temperature")
                        nl_raw = body.get("num_loops")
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
                            backend=state.backend,
                            num_loops=int(nl_raw) if nl_raw not in (None, "") else None,
                            kv_cache_mode=body.get("kv_cache_mode"),
                        )
                        new_state = state.execute_command(cmd_tokens=pred["tokens"])
                        self._send_json({"suggestion": pred, "state": new_state})
                        return

                    if path == "/api/model/search":
                        strategy = str(body.get("strategy", "ban_escalation"))
                        ckpt = body.get("checkpoint") or None
                        if strategy not in ("classical_solver", "hybrid_router", "random_mask") and not ckpt:
                            raise ValueError("Select a checkpoint first")
                        nl_raw = body.get("num_loops")
                        pbl_raw = body.get("num_loops_post_ban")
                        res = state.run_model_search(
                            ckpt_name=ckpt,
                            strategy=strategy,
                            budget=int(body.get("budget", 64)),
                            device=str(body.get("device", "cpu")),
                            wit_policy=body.get("wit_policy") or None,
                            strip_wit=bool(body.get("strip_wit", False)),
                            branch_factor=int(body.get("branch_factor", 4)),
                            max_turns=int(body.get("max_turns", 16)),
                            max_cmd_tokens=int(body.get("max_cmd_tokens", 140)),
                            seed=body.get("seed"),
                            num_loops=int(nl_raw) if nl_raw not in (None, "") else None,
                            num_loops_post_ban=int(pbl_raw) if pbl_raw not in (None, "") else None,
                            kv_cache_mode=body.get("kv_cache_mode"),
                            value_head=body.get("value_head") or None,
                            restart_budget=int(body.get("restart_budget", 48)),
                            c_puct=float(body.get("c_puct", 1.25)),
                            fallback_lemma_bank=bool(body.get("fallback_lemma_bank", False)),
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
        if state.value_head_manager is not None:
            state.value_head_manager.unload()


if __name__ == "__main__":
    main()
