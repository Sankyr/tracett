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

from tracett_lm.data.track_a import sample_ood_problem, sample_problem
from tracett_lm.eval.benchmarks.spec import SPEC_WORKED_EXAMPLES
from tracett_lm.model import ModelConfig, TraceTTLM
from tracett_lm.tokens import TOKEN_STRS, VOCAB_PALETTE_GROUPS
from tracett_lm.workbench import (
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
        # 1. HTML, CSS, and JS static assets served cleanly
        html = _get("/").decode("utf-8")
        assert "TraceTT v11" in html and "Logit-Mask Composer" in html
        assert "/static/styles.css" in html and "/static/app.js" in html
        css = _get("/static/styles.css").decode("utf-8")
        assert "--background:" in css and len(css) > 1000
        js = _get("/static/app.js").decode("utf-8")
        assert "refreshMaskFromText" in js and len(js) > 5000

        # 2. Catalog & initial state
        cat = json.loads(_get("/api/catalog"))
        assert len(cat["worked_examples"]) == 9
        by_id = {ex["id"]: ex for ex in cat["worked_examples"]}
        assert by_id["spec_6_1"]["backend"] == "track_a"
        assert by_id["spec_6_6"]["backend"] == "lean"
        assert by_id["spec_6_9"]["backend"] == "lean"
        assert len(cat["checkpoints"]) == 3

        st = json.loads(_get("/api/state"))
        assert st["problem"]["id"] == "spec_6_1"
        assert st["backend"] == "track_a"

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


def test_track_b_pretty_printer_and_tactic_bans() -> None:
    track_b_examples = [ex for ex in SPEC_WORKED_EXAMPLES if ex.get("backend") == "lean"]
    assert {ex["id"] for ex in track_b_examples} == {"spec_6_2", "spec_6_3", "spec_6_6", "spec_6_7", "spec_6_9"}

    for ex in track_b_examples:
        for cmd in ex["setup_cmds"]:
            h = pretty_print_cmd(cmd)
            assert h and not h.startswith("("), f"Unexpected raw output for {cmd!r}: {h!r}"
        for step in ex["walkthrough"]:
            h = pretty_print_cmd(step["cmd"])
            assert h, f"Empty pretty output for {step['cmd']!r}"

    # Spot-check Track-B tactic and term pretty renderings
    assert "intro()" in pretty_print_cmd("INTRO")
    assert "induction($0)" in pretty_print_cmd("IND $0")
    assert "rewrite($2)" in pretty_print_cmd("RW $2")
    assert "rewrite($2, occ=1)" in pretty_print_cmd("RW $2 N1")
    assert "unfold(L0)" in pretty_print_cmd("UNFOLD L0")
    assert "unfold(L0 in $2)" in pretty_print_cmd("UNFOLD L0 $2")
    assert "refl" in pretty_print_cmd("TRY ?2 := refl")

    # Tactic-form BAN renderings
    ban_ind = pretty_print_cmd("BAN ?1 := IND $0 FAIL E_UNIF")
    assert "BANNED ?1:" in ban_ind and "induction($0)" in ban_ind and "E_UNIF" in ban_ind
    ban_rw = pretty_print_cmd("BAN ?3 := RW $2 FAIL E_UNIF")
    assert "BANNED ?3:" in ban_rw and "rewrite($2)" in ban_rw
    ban_unf = pretty_print_cmd("BAN ?2 := UNFOLD L0 $1 FAIL E_UNIF")
    assert "BANNED ?2:" in ban_unf and "unfold(L0 in $1)" in ban_unf
    assert "BANNED ?1:" in pretty_print_reply("BAN ?1 := IND $0 FAIL E_UNIF")

    # Track-B terms: List, nil, cons, len, map, fold, Reach, Inv, succ, elim, negative int
    assert "List<Nat>" in pretty_print_cmd("GOAL ?0 : (pi (List Nat) (Eq _ (len ^0) (len (map (lam Nat (succ ^0)) ^0))))")
    assert "[]<Nat>" in pretty_print_cmd("GOAL ?0 : (Eq _ (cons N1 (nil Nat)) (nil Nat))")
    assert "::" in pretty_print_cmd("GOAL ?0 : (Eq _ (cons N1 (nil Nat)) (nil Nat))")
    assert "Inv(" in pretty_print_cmd("GOAL ?0 : (Inv _ L0 (int <-1>) (lam Int (Le (int N0) ^0)))")
    assert "-1" in pretty_print_cmd("GOAL ?0 : (Inv _ L0 (int <-1>) (lam Int (Le (int N0) ^0)))")
    assert "Reach(" in pretty_print_cmd("GOAL ?0 : (-> (Reach _ L0 (int N0) (int N1)) Top)")
    assert "fold(" in pretty_print_cmd("EVAL (fold (lam Nat (lam Nat (add ^1 ^0))) N0 (nil Nat))")
    assert "elim(" in pretty_print_cmd("TRY ?0 := (elim (lam Nat Nat) $0 N0 (lam Nat (lam Nat ^0)))")


def test_track_b_lean_workbench_example_6_6_and_all_presets(tmp_path: Path) -> None:
    st = WorkbenchState(root_dir=tmp_path, checkpoints_dir=tmp_path)

    # 1. Example 6.6 full end-to-end replay via WorkbenchState on backend='lean'
    s0 = st.load_problem_by_ref(source="spec", problem_id="spec_6_6")
    assert s0["backend"] == "lean"
    assert s0["problem"]["backend"] == "lean"
    assert len(s0["snapshot"]["zone1"]) == 2
    assert s0["focus"] == 0

    # Verify Track-B tactics (IND=18, RW=19, UNFOLD=20) are legal in logit_mask on Lean session!
    m_open = st.get_mask([])
    assert 18 in m_open["legal_ids"] and 19 in m_open["legal_ids"] and 20 in m_open["legal_ids"]

    ex66 = next(ex for ex in SPEC_WORKED_EXAMPLES if ex["id"] == "spec_6_6")
    # Step through INTRO -> IND $0 -> TRY ?2 := refl -> RW $2 (FAIL E_UNIF) -> BACK ?1 (BAN)
    st.execute_command(ex66["walkthrough"][0]["cmd"])  # INTRO
    st.execute_command(ex66["walkthrough"][1]["cmd"])  # IND $0
    st.execute_command(ex66["walkthrough"][2]["cmd"])  # TRY ?2 := refl
    s_fail = st.execute_command(ex66["walkthrough"][3]["cmd"])  # RW $2 -> FAIL E_UNIF
    assert s_fail["last_event"]["kind"] == "fail"
    assert s_fail["last_event"]["reply"] == "FAIL E_UNIF"
    assert s_fail["last_event"]["wit_eval"] is None  # Track-A shadow eval disabled on lean!

    # Check scope decoder parsed `$0 : Nat` cleanly
    ctx_sigils = {sc["sigil"]: sc["type"] for sc in s_fail["scope"] if sc["kind"] == "Ctx Var"}
    assert ctx_sigils.get("$0") == "Nat"

    s_back = st.execute_command(ex66["walkthrough"][4]["cmd"])  # BACK ?1
    assert s_back["last_event"]["flash_z3"] is True
    assert s_back["last_event"]["reply"] == "BAN ?1 := IND $0 FAIL E_UNIF"
    assert "BANNED ?1:" in s_back["last_event"]["reply_human"]
    assert s_back["focus"] == 1

    # Finish Example 6.6 -> QED
    for step in ex66["walkthrough"][5:]:
        s_end = st.execute_command(step["cmd"])
    assert s_end["succeeded"] is True
    assert s_end["terminated"] is True
    assert s_end["tracked_axiom_count"] == 0
    assert s_end["backend"] == "lean"

    # 2. Replay Examples 6.2, 6.3, 6.7, and 6.9 end-to-end on backend='lean'
    for pid, expected_axioms in (("spec_6_2", 0), ("spec_6_3", 1), ("spec_6_7", 0), ("spec_6_9", 0)):
        ex = next(e for e in SPEC_WORKED_EXAMPLES if e["id"] == pid)
        st.load_problem_by_ref(source="spec", problem_id=pid)
        for step in ex["walkthrough"]:
            cur_s = st.execute_command(step["cmd"])
        assert cur_s["succeeded"] is True, f"{pid} did not reach QED"
        assert cur_s["tracked_axiom_count"] == expected_axioms
        assert cur_s["last_event"]["wit_eval"] is None

    # 3. Custom Lean problem & HTTP API backend roundtrip
    server, _ = create_workbench_server(host="127.0.0.1", port=0, root_dir=tmp_path, checkpoints_dir=tmp_path)
    port = server.server_address[1]
    base = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()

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
        res_load = _post(
            "/api/problem/load",
            {
                "source": "custom",
                "title": "Lean Refl",
                "backend": "lean",
                "setup_cmds": ["GOAL ?0 : (pi Nat (Eq _ ^0 ^0))"],
            },
        )
        assert res_load["backend"] == "lean"
        assert res_load["focus"] == 0
        m_lean = _post("/api/session/mask", {"tokens": []})
        assert 18 in m_lean["legal_ids"]  # IND legal on Lean backend
        _post("/api/session/step", {"cmd": "INTRO"})
        _post("/api/session/step", {"cmd": "TRY ?1 := refl"})
        res_qed = _post("/api/session/step", {"cmd": "QED"})
        assert res_qed["succeeded"] is True
        assert res_qed["backend"] == "lean"
    finally:
        server.shutdown()
        server.server_close()
        th.join(timeout=2)


def test_workbench_lean_eval_datasets_and_joint_checkpoint_metadata(tmp_path: Path) -> None:
    # Seed tiny Track-B ID and OOD JSONL eval files under tmp_path/data/track_b_v1/
    tb_dir = tmp_path / "data" / "track_b_v1"
    tb_dir.mkdir(parents=True)
    id_row = {
        "id": "tb_eval_0000",
        "family": "nat_induction",
        "backend": "lean",
        "setup_cmds": ["GOAL ?0 : (pi Nat (Eq _ (add N0 ^0) ^0))"],
        "gold_cmds": ["INTRO", "TRY ?1 := refl", "QED"],
    }
    ood_row = {
        "id": "tb_ood_0000",
        "family": "ood_nat_nested_add_zero",
        "backend": "lean",
        "setup_cmds": ["GOAL ?0 : (pi Nat (Eq _ (add N0 (add N0 ^0)) ^0))"],
        "gold_cmds": ["INTRO", "TRY ?1 := refl", "QED"],
    }
    (tb_dir / "eval_problems.jsonl").write_text(json.dumps(id_row) + "\n", encoding="utf-8")
    (tb_dir / "ood_eval_problems.jsonl").write_text(json.dumps(ood_row) + "\n", encoding="utf-8")

    # Seed Track-B & Joint A+B checkpoints to verify metadata & tag inference
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()
    for fname, extra in (
        ("grpo_track_b_plain_12l_256d.pt", {"backend": "lean", "grpo_step": 50}),
        ("sft_joint_ab_plain_12l_256d.pt", {"val_loss": 0.017}),
    ):
        cfg = ModelConfig.preset("tiny_test")
        cfg.use_mudd = False
        cfg.use_xsa = False
        m = TraceTTLM(cfg)
        torch.save({"model_config": dataclasses.asdict(cfg), "model_state_dict": m.state_dict(), **extra}, ckpt_dir / fname)

    st = WorkbenchState(root_dir=tmp_path, checkpoints_dir=ckpt_dir)
    cat = st.get_catalog()
    assert set(cat["datasets"].keys()) >= {"sft_v1", "sft_v2_ood", "track_b_id", "track_b_ood", "lean_init_30"}
    assert cat["datasets"]["track_b_id"]["backend"] == "lean"
    assert cat["datasets"]["track_b_id"]["count"] == 1
    assert cat["datasets"]["track_b_ood"]["backend"] == "lean"
    assert cat["datasets"]["track_b_ood"]["count"] == 1
    assert cat["datasets"]["lean_init_30"]["backend"] == "lean"
    assert cat["datasets"]["lean_init_30"]["count"] == 30

    ckpts = {c["name"]: c for c in cat["checkpoints"]}
    assert ckpts["grpo_track_b_plain_12l_256d.pt"]["backend"] == "lean"
    assert "Track-B" in ckpts["grpo_track_b_plain_12l_256d.pt"]["tags"]
    assert ckpts["sft_joint_ab_plain_12l_256d.pt"]["backend"] == "joint_ab"
    assert "Joint A+B" in ckpts["sft_joint_ab_plain_12l_256d.pt"]["tags"]

    # List & load from track_b_id, track_b_ood, and lean_init_30 (auto-switching to backend="lean")
    items_init = st.list_dataset_problems("lean_init_30", family="Init.Data.Nat")
    assert len(items_init) == 8
    s_init = st.load_problem_by_ref(source="lean_init_30", problem_id="Init.Data.Nat.zero_add")
    assert s_init["backend"] == "lean"
    assert s_init["next_hint"]["cmd"] == "INTRO"
    st.execute_command("INTRO")
    st.execute_command("TRY ?1 := refl")
    s_done = st.execute_command("QED")
    assert s_done["succeeded"] is True

    s_id = st.load_problem_by_ref(source="track_b_id", random_pick=True)
    assert s_id["backend"] == "lean"
    assert s_id["problem"]["id"] == "tb_eval_0000"

    s_ood = st.load_problem_by_ref(source="track_b_ood", problem_id="tb_ood_0000")
    assert s_ood["backend"] == "lean"
    assert s_ood["problem"]["id"] == "tb_ood_0000"


def test_workbench_search_strategies_api_and_winning_replay(tmp_path: Path, monkeypatch) -> None:
    """Verify /api/model/search for Arms A/B/C on CPU + winning-trace replay into live session."""
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()
    cfg = ModelConfig.preset("tiny_test")
    cfg.use_mudd = False
    cfg.use_xsa = False
    model = TraceTTLM(cfg)
    torch.save(
        {"model_config": dataclasses.asdict(cfg), "model_state_dict": model.state_dict(), "val_loss": 0.1},
        ckpt_dir / "tiny_joint_ab_plain.pt",
    )

    server, wb_state = create_workbench_server(
        host="127.0.0.1", port=0, root_dir=tmp_path, checkpoints_dir=ckpt_dir
    )
    port = server.server_address[1]
    base = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()

    def _get(path: str) -> bytes:
        with urlopen(f"{base}{path}", timeout=10) as r:
            return r.read()

    def _post(path: str, payload: dict) -> dict:
        req = Request(
            f"{base}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=20) as r:
            return json.loads(r.read().decode("utf-8"))

    try:
        html = _get("/").decode("utf-8")
        assert 'id="sel-search-strategy"' in html
        assert 'id="sel-search-budget"' in html
        assert 'id="sel-search-wit"' in html
        assert 'id="btn-run-search"' in html

        cat = json.loads(_get("/api/catalog").decode("utf-8"))
        strat_ids = {s["id"] for s in cat["search_strategies"]}
        assert strat_ids == {"best_of_n", "ban_escalation", "bfs_tree"}

        # Load a fast Track-A problem
        _post(
            "/api/problem/load",
            {
                "source": "custom",
                "title": "Add Zero Identity",
                "backend": "track_a",
                "setup_cmds": [
                    "LEARN L0 : (-> BV8 BV8) := (lam BV8 (add ^0 (bv BV8 N0)))",
                    "GOAL ?0 : (sig (Code BV8 BV8) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N3)))",
                ],
            },
        )

        # Exercise all three search arms end-to-end over HTTP on CPU
        for strategy in ("best_of_n", "ban_escalation", "bfs_tree"):
            res = _post(
                "/api/model/search",
                {
                    "checkpoint": "tiny_joint_ab_plain.pt",
                    "strategy": strategy,
                    "budget": 6,
                    "device": "cpu",
                    "wit_policy": "latest_1",
                    "branch_factor": 2,
                    "max_turns": 3,
                    "max_cmd_tokens": 20,
                    "seed": 11,
                },
            )
            sr = res["search"]
            assert sr["strategy"] == strategy
            assert sr["budget"] == 6
            assert sr["wit_policy"] == "latest_1"
            assert sr["device"] == "cpu"
            assert sr["total_steps"] >= 1
            assert isinstance(res["state"]["snapshot"]["total_tokens"], int)

        # Verify winning-trace replay resets the live session and replays every turn to QED
        import tracett_lm.workbench.server as wb_server_mod

        gold_cmds = [
            "STEP @0 : (Code BV8 BV8) := (c_var N0)",
            "TRY ?0 := (pair @0 (pair ?1 ?2))",
            "CALL ?1 := O_SMT",
            "TRY ?2 := decide",
            "QED",
        ]
        gold_toks = [list(tracett_core.py_tokenize(c)) for c in gold_cmds]

        def _fake_bfs(*args, **kwargs):
            return {
                "arm": "bfs_tree",
                "problem_outcomes": [
                    {
                        "id": "custom",
                        "family": "custom",
                        "passed": True,
                        "steps_to_solve": 5,
                        "total_steps": 5,
                        "total_gen_tokens": 42,
                        "nodes_expanded": 3,
                        "pruned_fails": 1,
                        "pure_tracked_axioms": 0,
                        "winning_cmd_tokens": gold_toks,
                        "winning_cmds": gold_cmds,
                    }
                ],
            }

        monkeypatch.setattr(wb_server_mod, "run_arm_c_bfs_tree", _fake_bfs)
        res_win = _post(
            "/api/model/search",
            {
                "checkpoint": "tiny_joint_ab_plain.pt",
                "strategy": "bfs_tree",
                "budget": 16,
                "device": "cpu",
            },
        )
        assert res_win["search"]["passed"] is True
        assert res_win["search"]["replayed_turns"] == 5
        assert res_win["search"]["winning_cmds"] == gold_cmds
        assert res_win["state"]["succeeded"] is True
        assert res_win["state"]["turn"] == 5
        assert "Found via bfs_tree" in res_win["state"]["last_event"]["detail"]
    finally:
        server.shutdown()
        server.server_close()
        th.join(timeout=2)
        wb_state.model_manager.unload()

