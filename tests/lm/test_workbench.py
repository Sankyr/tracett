"""Fast CPU unit tests for the TraceTT Interactive Language Workbench."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
import random
import threading
from urllib.request import Request, urlopen

import torch
import tracett_core

from tracett_lm.datagen import sample_ood_problem, sample_problem
from tracett_lm.model import ModelConfig, TraceTTLM
from tracett_lm.workbench import (
    SPEC_WORKED_EXAMPLES,
    TOKEN_STRS,
    VOCAB_PALETTE_GROUPS,
    WorkbenchState,
    create_workbench_server,
    discover_checkpoints,
    parse_three_zone_snapshot,
    pretty_print_cmd,
    pretty_print_reply,
)


def test_vocab_palette_covers_all_252_tokens() -> None:
    assert len(TOKEN_STRS) == tracett_core.USED_VOCAB_SIZE == 252
    covered: list[int] = []
    for g in VOCAB_PALETTE_GROUPS:
        covered.extend(g["ids"])
    assert sorted(covered) == list(range(252)), "Palette groups must cover 0..251 exactly once"


def test_pretty_printer_all_spec_examples_and_random_problems() -> None:
    # 1. All 4 Track-A Spec Worked Examples (6.1, 6.4, 6.5, 6.8)
    for ex in SPEC_WORKED_EXAMPLES:
        for cmd in ex["setup_cmds"]:
            h = pretty_print_cmd(cmd)
            assert h and not h.startswith("("), f"Unexpected raw output for {cmd!r}: {h!r}"
        for step in ex["walkthrough"]:
            h = pretty_print_cmd(step["cmd"])
            assert h, f"Empty pretty output for {step['cmd']!r}"

    # Spot-check key semantic renderings
    ex61_l0 = pretty_print_cmd(SPEC_WORKED_EXAMPLES[0]["setup_cmds"][0])
    assert "fn L0(x: BV32)" in ex61_l0 and "<s" in ex61_l0

    ex64_step = pretty_print_cmd(SPEC_WORKED_EXAMPLES[1]["walkthrough"][0]["cmd"])
    assert "let t0 =" in ex64_step and "(t0 * t0)" in ex64_step

    ex68_step = pretty_print_cmd(SPEC_WORKED_EXAMPLES[3]["walkthrough"][0]["cmd"])
    assert "zext<BV32>" in ex68_step and "x[7:0]" in ex68_step and "x[15:8]" in ex68_step

    ban_h = pretty_print_cmd(
        "BAN @0 : (Code BV32 BV32) := (c_op lshr (c_var N0) (c_const (bv BV32 <1F>))) "
        "FAIL E_TEST WIT [ ^0 := (bv BV32 <80000000>) ; ]"
    )
    assert "BANNED @0" in ban_h and ">>>" in ban_h and "0x80000000" in ban_h
    assert "counterexample" in pretty_print_reply("FAIL E_TEST WIT [ ^0 := (bv BV32 <80000000>) ; ]")

    # 2. Random dataset problems across all 4 ID families + OOD templates
    rng = random.Random(2027)
    for fam in ("unary_bithack", "multi_arg_dag", "cross_width", "modular_cut"):
        for _ in range(5):
            spec = sample_problem(fam, rng)
            for cmd in spec.setup_cmds:
                assert len(pretty_print_cmd(cmd)) > 4
    for _ in range(6):
        ood = sample_ood_problem(rng)
        for cmd in ood.setup_cmds:
            assert len(pretty_print_cmd(cmd)) > 4


def test_three_zone_snapshot_wit_eval_and_back_truncation(tmp_path: Path) -> None:
    st = WorkbenchState(root_dir=tmp_path, checkpoints_dir=tmp_path)
    ex61 = SPEC_WORKED_EXAMPLES[0]
    s0 = st.load_problem(ex61)
    assert len(s0["snapshot"]["zone1"]) == 2
    assert len(s0["snapshot"]["zone2"]) == 0
    assert len(s0["snapshot"]["zone3"]) == 0
    assert s0["focus"] == 0

    # Run buggy STEP, TRY, and O_FUZZ -> live WIT counterexample evaluation!
    st.execute_command(ex61["walkthrough"][0]["cmd"])
    st.execute_command(ex61["walkthrough"][1]["cmd"])
    s_fail = st.execute_command(ex61["walkthrough"][2]["cmd"])
    assert s_fail["last_event"]["kind"] == "fail"
    wit_ev = s_fail["last_event"]["wit_eval"]
    assert wit_ev is not None
    assert wit_ev["wit_human"] == "0x80000000"
    assert wit_ev["spec_human"] == "0"
    assert wit_ev["cand_human"] == "0x80000000"
    assert wit_ev["mismatch"] is True

    # Run BACK @0 -> Zone 3 truncated & flashed, Zone 2 gets BAN tombstone!
    s_back = st.execute_command(ex61["walkthrough"][3]["cmd"])
    assert s_back["last_event"]["flash_z3"] is True
    assert s_back["last_event"]["pop_z2"] is True
    assert len(s_back["snapshot"]["zone3"]) == 0
    assert len(s_back["snapshot"]["zone2"]) == 1
    assert s_back["snapshot"]["zone2"][0]["kind"] == "ban"
    assert s_back["focus"] == 0

    # Complete the fix through QED
    for step in ex61["walkthrough"][4:]:
        s_final = st.execute_command(step["cmd"])
    assert s_final["succeeded"] is True
    assert s_final["terminated"] is True
    assert s_final["tracked_axiom_count"] == 1
    parsed = parse_three_zone_snapshot(list(st.session.snapshot_tokens()))
    assert parsed["has_eos"] is True


def test_http_api_and_cpu_model_suggestion_smoke(tmp_path: Path) -> None:
    # Create 3 tiny checkpoints to test auto-discovery & native flag detection
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()
    for fname, mudd, xsa, extra in (
        ("tiny_sft_wit.pt", True, True, {"val_loss": 0.02}),
        ("tiny_grpo_no_wit.pt", True, True, {"grpo_step": 10, "strip_wit": True}),
        ("tiny_sft_plain.pt", False, False, {"val_loss": 0.018}),
    ):
        cfg = ModelConfig.preset("tiny_test")
        cfg.use_mudd = mudd
        cfg.use_xsa = xsa
        m = TraceTTLM(cfg)
        torch.save({"model_config": dataclasses.asdict(cfg), "model_state_dict": m.state_dict(), **extra}, ckpt_dir / fname)

    found = {c["name"]: c for c in discover_checkpoints(ckpt_dir)}
    assert found["tiny_sft_wit.pt"]["default_strip_wit"] is False
    assert found["tiny_grpo_no_wit.pt"]["default_strip_wit"] is True
    assert "GRPO" in found["tiny_grpo_no_wit.pt"]["tags"]
    assert "plain" in found["tiny_sft_plain.pt"]["tags"]

    # Spin up local stdlib HTTP server on ephemeral port 0
    server, _ = create_workbench_server(host="127.0.0.1", port=0, root_dir=tmp_path, checkpoints_dir=ckpt_dir)
    port = server.server_address[1]
    base = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()

    def _get(path: str) -> bytes:
        with urlopen(f"{base}{path}", timeout=5) as r:
            return r.read()

    def _post(path: str, payload: dict) -> dict:
        req = Request(
            f"{base}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=15) as r:
            return json.loads(r.read().decode("utf-8"))

    try:
        # 1. HTML served cleanly
        html = _get("/").decode("utf-8")
        assert "TraceTT v11" in html and "Logit-Mask Composer" in html

        # 2. Catalog & initial state
        cat = json.loads(_get("/api/catalog"))
        assert len(cat["worked_examples"]) == 4
        assert len(cat["checkpoints"]) == 3

        st = json.loads(_get("/api/state"))
        assert st["problem"]["id"] == "spec_6_1"

        # 3. Live logit mask endpoint
        m0 = _post("/api/session/mask", {"tokens": []})
        assert 21 in m0["legal_ids"]  # STEP legal at empty prefix
        m1 = _post("/api/session/mask", {"text": "STEP"})
        assert 65 in m1["legal_ids"]  # @0 legal after STEP

        # 4. Load custom problem via API
        cust = _post(
            "/api/problem/load",
            {
                "source": "custom",
                "title": "Add Fold",
                "setup_cmds": [
                    "LEARN L0 : (-> BV8 BV8) := (lam BV8 (add ^0 (bv BV8 N3)))",
                    "GOAL ?0 : (sig (Code BV8 BV8) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N2)))",
                ],
            },
        )
        assert cust["problem"]["id"] == "custom"
        assert cust["focus"] == 0

        # 5. Model suggest (does not mutate session) & step (mutates session) on CPU
        sug = _post(
            "/api/model/suggest",
            {
                "checkpoint": "tiny_sft_plain.pt",
                "device": "cpu",
                "temperature": 0.0,
                "strip_wit": False,
                "seed": 7,
            },
        )
        assert isinstance(sug["suggestion"]["cmd"], str)
        assert len(sug["suggestion"]["tokens"]) > 0
        assert sug["state"]["turn"] == 0  # suggest did not mutate session

        stepped = _post(
            "/api/model/step",
            {
                "checkpoint": "tiny_grpo_no_wit.pt",
                "device": "cpu",
                "temperature": 0.0,
                "strip_wit": True,
                "seed": 7,
            },
        )
        assert stepped["state"]["turn"] == 1
        assert stepped["state"]["loaded_model"]["name"] == "tiny_grpo_no_wit.pt"

        # 6. Unload cleanly
        unloaded = _post("/api/model/unload", {})
        assert unloaded["loaded_model"]["name"] is None
    finally:
        server.shutdown()
        server.server_close()
        th.join(timeout=2)
