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

    # Before INTRO (0 ctx vars, L0 defined): RW=19 & UNFOLD=20 are legal, IND=18 is gated off.
    m_open = st.get_mask([])
    assert 18 not in m_open["legal_ids"] and 19 in m_open["legal_ids"] and 20 in m_open["legal_ids"]

    ex66 = next(ex for ex in SPEC_WORKED_EXAMPLES if ex["id"] == "spec_6_6")
    # Step through INTRO -> IND $0 -> TRY ?2 := refl -> RW $2 (FAIL E_UNIF) -> BACK ?1 (BAN)
    st.execute_command(ex66["walkthrough"][0]["cmd"])  # INTRO
    # After INTRO ($0 : Nat in ctx): IND=18 is now legal alongside RW=19 and UNFOLD=20.
    m_after_intro = st.get_mask([])
    assert 18 in m_after_intro["legal_ids"] and 19 in m_after_intro["legal_ids"] and 20 in m_after_intro["legal_ids"]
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
    # Phase 7.4: Example 6.3 now certifies via Lean 4 `omega` with 0 tracked external axioms!
    for pid, expected_axioms in (("spec_6_2", 0), ("spec_6_3", 0), ("spec_6_7", 0), ("spec_6_9", 0)):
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
        assert 18 not in m_lean["legal_ids"]  # IND gated off before INTRO (0 ctx vars)
        _post("/api/session/step", {"cmd": "INTRO"})
        m_lean_after = _post("/api/session/mask", {"tokens": []})
        assert 18 in m_lean_after["legal_ids"]  # IND legal on Lean backend once $0 is in ctx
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
        assert {"best_of_n", "ban_escalation", "bfs_tree"}.issubset(strat_ids)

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
        assert "solved_used_learn" in res_win["search"]
        assert "solved_used_eval" in res_win["search"]
        assert "solved_used_wit_probe" in res_win["search"]
        assert "dup_ban_count" in res_win["search"]
    finally:
        server.shutdown()
        server.server_close()
        th.join(timeout=2)
        wb_state.model_manager.unload()


def test_workbench_expanded_benchmarks_procedural_and_axiom_audit(tmp_path: Path) -> None:
    """Verify lean_extended_105, souper_52, procedural generation, and Lean axiom_audit flags."""
    st = WorkbenchState(root_dir=tmp_path, checkpoints_dir=tmp_path)
    cat = st.get_catalog()
    assert cat["default_search_strategy"] == "ban_escalation"
    assert cat["default_max_cmd_tokens"] == 140

    # Expanded external benchmarks
    assert cat["datasets"]["lean_extended_105"]["count"] == 105
    assert cat["datasets"]["lean_extended_105"]["backend"] == "lean"
    assert cat["datasets"]["souper_52"]["count"] == 52
    assert cat["datasets"]["souper_52"]["backend"] == "track_a"
    assert set(cat["procedural_sources"].keys()) == {"gen_track_a_r1", "gen_track_b_r12"}

    # Load a Souper 52 problem (Track A)
    souper_items = st.list_dataset_problems("souper_52", limit=10)
    assert len(souper_items) == 10
    s_souper = st.load_problem_by_ref(source="souper_52", problem_id=souper_items[0]["id"])
    assert s_souper["backend"] == "track_a"
    assert s_souper["wit_policy"] == "latest_1"
    assert s_souper["axiom_audit"] == "track_a"

    # Load a pure Lean 105 theorem -> pure_pending -> QED -> pure_0ax
    s_pure = st.load_problem_by_ref(source="lean_extended_105", problem_id="Init.Data.Nat.zero_add")
    assert s_pure["backend"] == "lean"
    assert s_pure["pure_lean_problem"] is True
    assert s_pure["axiom_audit"] == "pure_pending"
    st.execute_command("INTRO")
    st.execute_command("TRY ?1 := refl")
    s_pure_qed = st.execute_command("QED")
    assert s_pure_qed["succeeded"] is True
    assert s_pure_qed["axiom_audit"] == "pure_0ax"

    # Load a StateSpace.Inv theorem from lean_extended_105 -> universal 0-axiom O_SMT (Phase 7.4)
    inv_items = st.list_dataset_problems("lean_extended_105", family="StateSpace.Inv", limit=5)
    assert len(inv_items) >= 1
    s_hybrid = st.load_problem_by_ref(source="lean_extended_105", problem_id=inv_items[0]["id"])
    assert s_hybrid["backend"] == "lean"
    assert s_hybrid["pure_lean_problem"] is False
    assert s_hybrid["axiom_audit"] == "zero_axiom_pending"

    # On-demand procedural problem generation (Track A Rung-1 and Track B Rung-1/2)
    s_gen_a = st.load_problem_by_ref(source="gen_track_a_r1", seed=123)
    assert s_gen_a["backend"] == "track_a"
    assert len(s_gen_a["snapshot"]["zone1"]) >= 2

    s_gen_b = st.load_problem_by_ref(source="gen_track_b_r12", seed=456)
    assert s_gen_b["backend"] == "lean"
    assert len(s_gen_b["snapshot"]["zone1"]) >= 1

    # Forced-failure seeding on Track B (Lean 4) injects a verified tactic BAN tombstone
    # (child-hole BACK ?1 records its BAN in Zone 3; root BACK records its BAN in Zone 2)
    st.load_problem_by_ref(source="spec", problem_id="spec_6_6")
    tb_seed = st.seed_failures(k_fail=1, seed=42)
    assert tb_seed["k_fail_requested"] == 1
    tb_snap = tb_seed["state"]["snapshot"]
    tb_bans = [e for e in (tb_snap["zone2"] + tb_snap["zone3"]) if e["kind"] == "ban"]
    assert len(tb_bans) >= 1


def test_workbench_m56_apis_wit_policy_next_probs_undo_sft_and_seed_failures(tmp_path: Path) -> None:
    """Verify live wit_policy, use_mask=False, next_probs, undo, export, sft_segments, and k_fail seeding."""
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()
    cfg = ModelConfig.preset("tiny_test")
    cfg.use_mudd = False
    cfg.use_xsa = False
    model = TraceTTLM(cfg)
    torch.save(
        {
            "model_config": dataclasses.asdict(cfg),
            "model_state_dict": model.state_dict(),
            "grpo_step": 60,
            "wit_policy": "latest_1",
        },
        ckpt_dir / "grpo_joint_ab_v2_plain_tiny.pt",
    )

    found = {c["name"]: c for c in discover_checkpoints(ckpt_dir)}
    meta = found["grpo_joint_ab_v2_plain_tiny.pt"]
    assert meta["n_params"] is not None and meta["n_params"] > 0
    assert meta["arch_label"] is not None
    assert meta["default_wit_policy"] == "latest_1"
    assert "latest_1" in meta["tags"]
    assert "Joint A+B" in meta["tags"]

    server, wb_state = create_workbench_server(
        host="127.0.0.1", port=0, root_dir=tmp_path, checkpoints_dir=ckpt_dir
    )
    port = server.server_address[1]
    base = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()

    def _get(path: str) -> dict:
        with urlopen(f"{base}{path}", timeout=10) as r:
            return json.loads(r.read().decode("utf-8"))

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
        # 1. Verify HTML includes new controls and ban_escalation default
        with urlopen(f"{base}/", timeout=10) as r:
            html = r.read().decode("utf-8")
        assert 'value="lean_extended_105"' in html
        assert 'value="souper_52"' in html
        assert 'id="sel-wit-policy"' in html
        assert 'id="chk-use-mask"' in html
        assert 'id="btn-undo-turn"' in html
        assert 'id="btn-sft-modal"' in html
        assert 'value="ban_escalation" selected' in html

        # 2. Live wit_policy + kernel knobs via /api/problem/load & /api/session/reset
        s_loaded = _post(
            "/api/problem/load",
            {
                "source": "spec",
                "id": "spec_6_1",
                "wit_policy": "latest_1",
                "max_turns": 64,
                "smt_timeout_ms": 2500,
                "non_mutating_cap": 6,
            },
        )
        assert s_loaded["wit_policy"] == "latest_1"
        assert s_loaded["session_config"] == {
            "wit_policy": "latest_1",
            "max_turns": 64,
            "smt_timeout_ms": 2500,
            "non_mutating_cap": 6,
            "ban_blocking": True,
        }
        s_reset_all = _post("/api/session/reset", {"wit_policy": "all"})
        assert s_reset_all["wit_policy"] == "all"
        _post("/api/session/reset", {"wit_policy": "latest_1"})

        # 3. Forced-failure seeding (k_fail=1) injects a verified Zone-2 BAN tombstone
        seeded = _post("/api/problem/seed_failures", {"k_fail": 1, "seed": 42})
        assert seeded["k_fail_requested"] == 1
        assert len(seeded["seeded_cmds"]) >= 2
        z2_after_seed = seeded["state"]["snapshot"]["zone2"]
        assert len(z2_after_seed) >= 1
        assert z2_after_seed[0]["kind"] == "ban"

        # 4. Model suggest with use_mask=False + top_p + post_ban_temperature + seed
        sug_unmasked = _post(
            "/api/model/suggest",
            {
                "checkpoint": "grpo_joint_ab_v2_plain_tiny.pt",
                "device": "cpu",
                "temperature": 0.6,
                "top_p": 0.9,
                "post_ban_temperature": 1.3,
                "use_mask": False,
                "seed": 19,
            },
        )
        assert sug_unmasked["suggestion"]["use_mask"] is False
        assert sug_unmasked["suggestion"]["effective_temperature"] == 1.3
        assert len(sug_unmasked["suggestion"]["tokens"]) > 0

        # 5. /api/model/next_probs respects use_mask=True vs use_mask=False
        probs_masked = _post(
            "/api/model/next_probs",
            {
                "tokens": [],
                "use_mask": True,
                "temperature": 0.0,
                "top_k": 8,
            },
        )
        assert probs_masked["loaded"] is True
        assert probs_masked["use_mask"] is True
        assert len(probs_masked["top_k"]) > 0
        assert sum(it["prob"] for it in probs_masked["top_k"]) <= 1.0 + 1e-3
        assert probs_masked["entropy_bits"] >= 0.0

        probs_unmasked = _post(
            "/api/model/next_probs",
            {
                "tokens": [],
                "use_mask": False,
                "temperature": 1.0,
                "top_k": 8,
            },
        )
        assert probs_unmasked["loaded"] is True
        assert probs_unmasked["use_mask"] is False
        assert probs_unmasked["entropy_bits"] > 0.0

        # 6. UI Undo (/api/session/undo) replays turn_log[:-1] without emitting kernel BACK
        _post(
            "/api/problem/load",
            {
                "source": "custom",
                "title": "Undo + SFT Test",
                "backend": "track_a",
                "setup_cmds": [
                    "LEARN L0 : (-> BV8 BV8) := (lam BV8 (add ^0 (bv BV8 N0)))",
                    "GOAL ?0 : (sig (Code BV8 BV8) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N3)))",
                ],
            },
        )
        s1 = _post("/api/session/step", {"cmd": "STEP @0 : (Code BV8 BV8) := (c_var N0)"})
        assert s1["turn"] == 1
        s2 = _post("/api/session/step", {"cmd": "TRY ?0 := (pair @0 (pair ?1 ?2))"})
        assert s2["turn"] == 2
        s_undone = _post("/api/session/undo", {})
        assert s_undone["turn"] == 1
        assert len(s_undone["snapshot"]["zone2"]) == 0  # No BAN emitted by UI undo!
        assert s_undone["focus"] == 0

        # 7. Export trace works mid-session; SFT segments requires QED then succeeds after QED
        exp_mid = _get("/api/session/export")
        assert exp_mid["succeeded"] is False
        assert len(exp_mid["solver_cmds"]) == 1

        try:
            _get("/api/session/sft_segments")
            raise AssertionError("Expected HTTP 400 before QED")
        except Exception:
            pass

        # Finish proof to QED
        _post("/api/session/step", {"cmd": "TRY ?0 := (pair @0 (pair ?1 ?2))"})
        _post("/api/session/step", {"cmd": "CALL ?1 := O_SMT"})
        _post("/api/session/step", {"cmd": "TRY ?2 := decide"})
        s_qed = _post("/api/session/step", {"cmd": "QED"})
        assert s_qed["succeeded"] is True

        exp_done = _get("/api/session/export")
        assert exp_done["succeeded"] is True
        assert "QED" in exp_done["canonical_text"]

        sft = _get("/api/session/sft_segments")
        assert sft["num_segments"] >= 1
        assert sft["total_tokens"] > 0
        assert 0 < sft["supervised_tokens"] < sft["total_tokens"]
        assert any(t["weight"] == 1.0 for seg in sft["segments"] for t in seg["tokens"])
        assert any(t["weight"] == 0.0 for seg in sft["segments"] for t in seg["tokens"])
    finally:
        server.shutdown()
        server.server_close()
        th.join(timeout=2)
        wb_state.model_manager.unload()


def test_workbench_stage1_looped_value_head_arm_d_classical_and_ban_blocking(tmp_path: Path) -> None:
    """Verify Stage 1 upgrades: value_head filtering, looped metadata/R/kv_cache, ban_blocking, Arm D, and classical."""
    from tracett_lm.model.value_head import ProcessValueHead, ValueHeadConfig, save_value_head
    from tracett_lm.workbench.server import discover_value_heads

    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()

    # 1. Create a tiny plain checkpoint, a tiny looped checkpoint, and 2 ProcessValueHead checkpoints (BCE & JEPA)
    plain_cfg = ModelConfig.preset("tiny_test")
    plain_cfg.use_mudd = False
    plain_cfg.use_xsa = False
    plain_model = TraceTTLM(plain_cfg)
    torch.save(
        {
            "model_config": dataclasses.asdict(plain_cfg),
            "model_state_dict": plain_model.state_dict(),
            "backend": "joint_ab",
            "wit_policy": "latest_1",
        },
        ckpt_dir / "grpo_joint_ab_plain_tiny.pt",
    )

    looped_cfg = ModelConfig.preset("looped_tiny_test")
    looped_model = TraceTTLM(looped_cfg)
    torch.save(
        {
            "model_config": dataclasses.asdict(looped_cfg),
            "model_state_dict": looped_model.state_dict(),
            "backend": "joint_ab",
            "wit_policy": "latest_1",
            "grpo_step": 180,
        },
        ckpt_dir / "grpo_joint_ab_v3_self_looped_tiny.pt",
    )

    vh_cfg = ValueHeadConfig(d_model=plain_cfg.d_model, adapter_hidden=32, predict_steps=True)
    vh = ProcessValueHead(vh_cfg)
    save_value_head(
        ckpt_dir / "value_head_bce_only.pt",
        vh,
        extra={"arm": "bce_only", "stats": {"best_val_auroc": 0.961}},
    )
    save_value_head(
        ckpt_dir / "value_head_jepa.pt",
        vh,
        jepa_state_dict={"dummy": torch.zeros(4)},
        extra={"arm": "bce_plus_jepa", "stats": {"best_val_auroc": 0.965}},
    )

    # Verify auxiliary value_head_*.pt files are filtered out of policy checkpoints and surfaced separately
    ckpts = {c["name"]: c for c in discover_checkpoints(ckpt_dir)}
    vhs = {v["name"]: v for v in discover_value_heads(ckpt_dir)}
    assert set(ckpts.keys()) == {
        "grpo_joint_ab_plain_tiny.pt",
        "grpo_joint_ab_v3_self_looped_tiny.pt",
    }
    assert set(vhs.keys()) == {"value_head_bce_only.pt", "value_head_jepa.pt"}
    assert vhs["value_head_bce_only.pt"]["has_jepa"] is False
    assert vhs["value_head_bce_only.pt"]["d_model"] == plain_cfg.d_model
    assert vhs["value_head_jepa.pt"]["has_jepa"] is True

    loop_meta = ckpts["grpo_joint_ab_v3_self_looped_tiny.pt"]
    assert loop_meta["is_looped"] is True
    assert loop_meta["num_loops"] == looped_cfg.num_loops
    assert f"looped_{looped_cfg.n_prelude_layers}p_{looped_cfg.n_core_layers}r_{looped_cfg.n_coda_layers}c_{looped_cfg.d_model}d (R={looped_cfg.num_loops})" in (
        loop_meta["arch_label"] or ""
    )

    server, wb_state = create_workbench_server(
        host="127.0.0.1", port=0, root_dir=tmp_path, checkpoints_dir=ckpt_dir
    )
    port = server.server_address[1]
    base = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()

    def _get(path: str) -> dict:
        with urlopen(f"{base}{path}", timeout=10) as r:
            return json.loads(r.read().decode("utf-8"))

    def _post(path: str, payload: dict) -> dict:
        req = Request(
            f"{base}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=30) as r:
            return json.loads(r.read().decode("utf-8"))

    try:
        # 2. Catalog includes value_heads and all 6 strategies (Arms A-D + classical + random)
        cat = _get("/api/catalog")
        assert len(cat["checkpoints"]) == 2
        assert len(cat["value_heads"]) == 2
        strat_ids = [s["id"] for s in cat["search_strategies"]]
        assert {"best_of_n", "ban_escalation", "bfs_tree", "ban_mcts", "classical_solver", "random_mask"}.issubset(
            set(strat_ids)
        )

        # Verify HTML includes Stage 1 controls
        with urlopen(f"{base}/", timeout=10) as r:
            html = r.read().decode("utf-8")
        assert 'id="chk-ban-blocking"' in html
        assert 'id="sel-num-loops"' in html
        assert 'id="sel-kv-cache"' in html
        assert 'id="sel-value-head"' in html
        assert 'value="ban_mcts"' in html
        assert 'value="classical_solver"' in html
        assert 'value="random_mask"' in html

        # 3. Live ban_blocking=True vs ban_blocking=False mask difference
        setup_bb = [
            "LEARN L0 : (-> BV32 BV32) := (lam BV32 (add ^0 (bv BV32 N1)))",
            "GOAL ?0 : (sig (Code BV32 BV32) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N3)))",
        ]
        bad_cmd = "STEP @0 : (Code BV32 BV32) := (c_var N0)"
        pref_txt = "STEP @0 : (Code BV32 BV32) := ("
        cvar_id = tracett_core.py_tokenize("c_var")[0]

        for bb_flag in (True, False):
            st_bb = _post(
                "/api/problem/load",
                {
                    "source": "custom",
                    "title": f"BAN blocking={bb_flag}",
                    "backend": "track_a",
                    "setup_cmds": setup_bb,
                    "ban_blocking": bb_flag,
                },
            )
            assert st_bb["session_config"]["ban_blocking"] is bb_flag
            _post("/api/session/step", {"cmd": bad_cmd})
            _post("/api/session/step", {"cmd": "TRY ?0 := (pair @0 (pair ?1 ?2))"})
            _post("/api/session/step", {"cmd": "CALL ?1 := O_SMT"})
            _post("/api/session/step", {"cmd": "BACK @0"})
            m_res = _post("/api/session/mask", {"text": pref_txt})
            if bb_flag:
                assert cvar_id not in m_res["legal_ids"]
            else:
                assert cvar_id in m_res["legal_ids"]

        # 4. Looped num_loops & kv_cache_mode pass-through (auto -> per_loop on Track A, shared_last on Lean)
        sug_ta = _post(
            "/api/model/suggest",
            {
                "checkpoint": "grpo_joint_ab_v3_self_looped_tiny.pt",
                "device": "cpu",
                "num_loops": 6,
                "kv_cache_mode": "auto",
                "max_cmd_tokens": 20,
                "seed": 7,
            },
        )
        assert sug_ta["suggestion"]["num_loops"] == 6
        assert sug_ta["suggestion"]["kv_cache_mode"] == "per_loop"

        probs_loop = _post(
            "/api/model/next_probs",
            {
                "tokens": [],
                "num_loops": 2,
                "top_k": 5,
            },
        )
        assert probs_loop["loaded"] is True
        assert probs_loop["num_loops"] == 2

        sr_loop_b = _post(
            "/api/model/search",
            {
                "checkpoint": "grpo_joint_ab_v3_self_looped_tiny.pt",
                "strategy": "ban_escalation",
                "budget": 6,
                "device": "cpu",
                "kv_cache_mode": "auto",
                "max_turns": 3,
                "max_cmd_tokens": 20,
                "seed": 13,
            },
        )
        assert sr_loop_b["search"]["num_loops"] == 2
        assert sr_loop_b["search"]["num_loops_post_ban"] == 6
        assert sr_loop_b["search"]["kv_cache_mode"] == "per_loop"
        assert "e_term_rate" in sr_loop_b["search"]
        assert "total_tracked_axioms" in sr_loop_b["search"]

        # 5. Live /api/model/value + Arm D (ban_mcts) smoke with plain tiny_test + matching ProcessValueHead
        val_res = _post(
            "/api/model/value",
            {
                "checkpoint": "grpo_joint_ab_plain_tiny.pt",
                "value_head": "value_head_jepa.pt",
                "device": "cpu",
            },
        )
        assert val_res["loaded"] is True
        assert 0.0 <= val_res["value"] <= 1.0
        assert val_res["has_jepa"] is True
        assert val_res["d_model"] == plain_cfg.d_model

        sr_d = _post(
            "/api/model/search",
            {
                "checkpoint": "grpo_joint_ab_plain_tiny.pt",
                "value_head": "value_head_bce_only.pt",
                "strategy": "ban_mcts",
                "budget": 6,
                "device": "cpu",
                "branch_factor": 2,
                "restart_budget": 4,
                "c_puct": 1.1,
                "max_turns": 3,
                "max_cmd_tokens": 20,
                "seed": 5,
            },
        )
        assert sr_d["search"]["strategy"] == "ban_mcts"
        assert sr_d["search"]["value_head"] == "value_head_bce_only.pt"
        assert sr_d["search"]["total_steps"] >= 1
        assert "e_term_rate" in sr_d["search"]

        # 6. Non-neural classical_solver (no checkpoint required) solves Track A AND Lean end-to-end
        _post(
            "/api/problem/load",
            {
                "source": "custom",
                "title": "Classical Track-A Identity",
                "backend": "track_a",
                "setup_cmds": [
                    "LEARN L0 : (-> BV8 BV8) := (lam BV8 (add ^0 (bv BV8 N0)))",
                    "GOAL ?0 : (sig (Code BV8 BV8) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N3)))",
                ],
            },
        )
        sr_cl_a = _post(
            "/api/model/search",
            {
                "strategy": "classical_solver",
                "budget": 16,
                "wit_policy": "latest_1",
            },
        )
        assert sr_cl_a["search"]["passed"] is True
        assert sr_cl_a["search"]["replayed_turns"] >= 4
        assert sr_cl_a["state"]["succeeded"] is True

        # Switch to Lean 4 and verify classical_solver solves Init.Data.Nat.zero_add with 0 axioms + shared_last auto KV
        _post(
            "/api/problem/load",
            {
                "source": "lean_extended_105",
                "id": "Init.Data.Nat.zero_add",
            },
        )
        sug_lean = _post(
            "/api/model/suggest",
            {
                "checkpoint": "grpo_joint_ab_v3_self_looped_tiny.pt",
                "device": "cpu",
                "kv_cache_mode": "auto",
                "max_cmd_tokens": 16,
                "seed": 9,
            },
        )
        assert sug_lean["suggestion"]["kv_cache_mode"] == "shared_last"

        sr_cl_b = _post(
            "/api/model/search",
            {
                "strategy": "classical_solver",
                "budget": 16,
                "wit_policy": "latest_1",
            },
        )
        assert sr_cl_b["search"]["passed"] is True
        assert sr_cl_b["search"]["total_tracked_axioms"] == 0
        assert sr_cl_b["state"]["succeeded"] is True
        assert sr_cl_b["state"]["axiom_audit"] == "pure_0ax"

        # Non-neural random_mask smoke without checkpoint
        sr_rand = _post(
            "/api/model/search",
            {
                "strategy": "random_mask",
                "budget": 6,
                "seed": 17,
            },
        )
        assert sr_rand["search"]["strategy"] == "random_mask"
        assert sr_rand["search"]["total_steps"] >= 1
    finally:
        server.shutdown()
        server.server_close()
        th.join(timeout=2)
        wb_state.model_manager.unload()
        if wb_state.value_head_manager is not None:
            wb_state.value_head_manager.unload()


def test_workbench_stage2_bridges_lemma_bank_certificates_and_hybrid_router(tmp_path: Path) -> None:
    """Verify Stage 2 upgrades: souper_520, Souper/LLVM/.lean imports, lemma bank, 0-ax certs, and hybrid_router."""
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()
    plain_cfg = ModelConfig.preset("tiny_test")
    plain_cfg.use_mudd = False
    plain_cfg.use_xsa = False
    plain_model = TraceTTLM(plain_cfg)
    torch.save(
        {
            "model_config": dataclasses.asdict(plain_cfg),
            "model_state_dict": plain_model.state_dict(),
            "backend": "joint_ab",
            "wit_policy": "latest_1",
        },
        ckpt_dir / "grpo_joint_ab_plain_tiny.pt",
    )

    server, wb_state = create_workbench_server(
        host="127.0.0.1", port=0, root_dir=tmp_path, checkpoints_dir=ckpt_dir
    )
    port = server.server_address[1]
    base = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()

    def _get(path: str) -> dict:
        with urlopen(f"{base}{path}", timeout=20) as r:
            return json.loads(r.read().decode("utf-8"))

    def _post(path: str, payload: dict) -> dict:
        req = Request(
            f"{base}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=45) as r:
            return json.loads(r.read().decode("utf-8"))

    try:
        # 1. Catalog exposes souper_520 (520 targets, 5 tiers) and hybrid_router
        cat = _get("/api/catalog")
        assert cat["datasets"]["souper_520"]["count"] == 520
        assert cat["datasets"]["souper_520"]["backend"] == "track_a"
        assert len(cat["datasets"]["souper_520"]["families"]) == 5
        strat_ids = {s["id"] for s in cat["search_strategies"]}
        assert "hybrid_router" in strat_ids

        # Verify HTML includes Stage 2 tabs, lemma bank drawer, and fallback toggle
        with urlopen(f"{base}/", timeout=10) as r:
            html = r.read().decode("utf-8")
        assert 'value="souper_520"' in html
        assert 'value="hybrid_router"' in html
        assert 'id="tab-import-souper"' in html
        assert 'id="tab-import-lean"' in html
        assert 'id="lemma-bank-card"' in html
        assert 'id="tab-exp-lean"' in html
        assert 'id="btn-verify-lean-cli"' in html
        assert 'id="chk-fallback-lemma"' in html

        # List & load a souper_520 problem
        s520_items = _get("/api/problems?source=souper_520&limit=5")["items"]
        assert len(s520_items) == 5
        st_s520 = _post("/api/problem/load", {"source": "souper_520", "id": s520_items[0]["id"]})
        assert st_s520["backend"] == "track_a"
        assert st_s520["problem"]["id"] == s520_items[0]["id"]

        # 2. Import Souper `.opt` AND LLVM IR `define` via /api/problem/load
        souper_opt = (
            "%0:i32 = var\n"
            "%1:i1 = slt %0, 0:i32\n"
            "%2:i32 = select %1, 0:i32, %0\n"
            "infer %2\n"
        )
        st_opt = _post(
            "/api/problem/load",
            {"source": "import_souper", "source_text": souper_opt, "cost_bound": 5},
        )
        assert st_opt["backend"] == "track_a"
        assert any("LEARN L0" in e["cmd"] for e in st_opt["snapshot"]["zone1"])
        assert any("GOAL ?0" in e["cmd"] for e in st_opt["snapshot"]["zone1"])

        llvm_ir = (
            "define i8 @add_zero(i8 %0) {\n"
            "  %1 = add i8 %0, 0\n"
            "  ret i8 %1\n"
            "}\n"
        )
        st_ir = _post(
            "/api/problem/load",
            {"source": "import_souper", "source_text": llvm_ir, "cost_bound": 3},
        )
        assert st_ir["backend"] == "track_a"

        # Hybrid Router solves shallow imported LLVM IR via fast <100ms classical_oe (no checkpoint needed)
        hr_fast = _post(
            "/api/model/search",
            {"strategy": "hybrid_router", "budget": 16, "wit_policy": "latest_1"},
        )
        assert hr_fast["search"]["passed"] is True
        assert hr_fast["search"]["routed_stage"] == "classical_oe"
        assert hr_fast["state"]["succeeded"] is True

        # 3. Export Track-A zero-axiom certificates on spec_6_1 after QED
        _post("/api/problem/load", {"source": "spec", "id": "spec_6_1"})
        _post(
            "/api/session/step",
            {
                "cmd": "STEP @0 : (Code BV32 BV32) := (c_op band (c_var N0) (c_op bnot (c_op ashr (c_var N0) (c_const (bv BV32 <1F>)))))"
            },
        )
        _post("/api/session/step", {"cmd": "TRY ?0 := (pair @0 (pair ?1 ?2))"})
        _post("/api/session/step", {"cmd": "CALL ?1 := O_SMT"})
        _post("/api/session/step", {"cmd": "TRY ?2 := decide"})
        st_61_qed = _post("/api/session/step", {"cmd": "QED"})
        assert st_61_qed["succeeded"] is True

        certs_a = _get("/api/session/certificates")
        assert certs_a["backend"] == "track_a"
        assert certs_a["tracked_axiom_count"] == 1
        assert certs_a["zero_untrusted_axioms"] is True
        assert len(certs_a["smt_scripts"]) == 1
        assert len(certs_a["bv_certificates"]) == 1
        assert "bv_decide" in certs_a["lean_proof"]["lean_code"]
        cli_a = _post("/api/session/verify_lean_cli", {"timeout_s": 30.0})
        if cli_a["available"]:
            assert cli_a["certified"] is True
            assert cli_a["zero_untrusted_axioms"] is True

        # 4. Import raw `.lean` theorem -> /api/lemmas retrieval -> /api/lemmas/inject -> fallback search smoke
        raw_lean = "theorem add_zero_imp (n : Nat) : n + 0 = n := by\n  sorry\n"
        st_lean_imp = _post(
            "/api/problem/load",
            {"source": "import_lean", "source_text": raw_lean},
        )
        assert st_lean_imp["backend"] == "lean"
        assert any("GOAL ?0" in e["cmd"] for e in st_lean_imp["snapshot"]["zone1"])

        # Load a harder Nat goal (e.g. mul or add_comm-like) so AST retrieval matches core lemmas
        raw_lean_comm = "theorem add_comm_imp (a b : Nat) : a + b = b + a := by\n  sorry\n"
        _post("/api/problem/load", {"source": "import_lean", "source_text": raw_lean_comm})
        lb_info = _get("/api/lemmas?top_k=4")
        assert lb_info["total_lemmas"] >= 10
        assert len(lb_info["retrieved"]) >= 1
        assert all(l["tracked_axiom_count"] == 0 for l in lb_info["retrieved"])

        inj_res = _post("/api/lemmas/inject", {"top_k": 2})
        assert len(inj_res["injected"]) >= 1
        assert inj_res["state"]["tracked_axiom_count"] == 0
        assert len(inj_res["state"]["snapshot"]["zone1"]) >= 2

        # Fallback-gated Lean search smoke (Stage-1 clean -> Stage-2 lemma bank on miss)
        _post("/api/problem/load", {"source": "import_lean", "source_text": raw_lean_comm})
        fb_res = _post(
            "/api/model/search",
            {
                "checkpoint": "grpo_joint_ab_plain_tiny.pt",
                "strategy": "ban_escalation",
                "budget": 4,
                "device": "cpu",
                "max_turns": 2,
                "max_cmd_tokens": 16,
                "fallback_lemma_bank": True,
                "seed": 3,
            },
        )
        assert fb_res["search"]["fallback_stage"] in ("stage1_clean", "stage2_lemma_bank")

        # 5. Track-B zero-axiom certificates + live lean CLI verification on spec_6_6 & spec_6_3 (O_SMT 0-ax!)
        ex_by_id = {ex["id"]: ex for ex in SPEC_WORKED_EXAMPLES}
        st_66 = _post("/api/problem/load", {"source": "spec", "id": "spec_6_6"})
        assert st_66["backend"] == "lean"
        for w in ex_by_id["spec_6_6"]["walkthrough"]:
            st_66 = _post("/api/session/step", {"cmd": w["cmd"]})
        assert st_66["succeeded"] is True
        assert st_66["tracked_axiom_count"] == 0
        assert st_66["axiom_audit"] == "pure_0ax"

        certs_66 = _get("/api/session/certificates")
        assert certs_66["backend"] == "lean"
        assert certs_66["tracked_axiom_count"] == 0
        assert certs_66["zero_untrusted_axioms"] is True
        assert "theorem" in certs_66["lean_proof"]["lean_code"]

        cli_66 = _post("/api/session/verify_lean_cli", {"timeout_s": 30.0})
        if cli_66["available"]:
            assert cli_66["certified"] is True
            assert cli_66["zero_untrusted_axioms"] is True

        # Also verify spec_6_3 (StateSpace.Inv with proof-producing O_SMT -> 0 tracked axioms!)
        st_63 = _post("/api/problem/load", {"source": "spec", "id": "spec_6_3"})
        assert st_63["axiom_audit"] == "zero_axiom_pending"
        for w in ex_by_id["spec_6_3"]["walkthrough"]:
            st_63 = _post("/api/session/step", {"cmd": w["cmd"]})
        assert st_63["succeeded"] is True
        assert st_63["tracked_axiom_count"] == 0
        assert st_63["axiom_audit"] == "zero_axiom_ok"
        certs_63 = _get("/api/session/certificates")
        assert certs_63["zero_untrusted_axioms"] is True
        assert certs_63["tracked_axiom_count"] == 0
        cli_63 = _post("/api/session/verify_lean_cli", {"timeout_s": 30.0})
        if cli_63["available"]:
            assert cli_63["certified"] is True
            assert cli_63["zero_untrusted_axioms"] is True
    finally:
        server.shutdown()
        server.server_close()
        th.join(timeout=2)
        wb_state.model_manager.unload()
        if wb_state.value_head_manager is not None:
            wb_state.value_head_manager.unload()


def test_workbench_external_llm_discovery_and_interactive_stepping(tmp_path: Path) -> None:
    """Verify /api/external/models auto-discovery and external /api/model/{suggest,step} over HTTP."""
    from http import HTTPStatus
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    scripted_replies = [
        ("[THINK]introduce n[/THINK]\nINTRO", "introduce n"),
        ("TRY ?1 := refl", "reflexivity"),
        ("QED", ""),
        ("NOT_A_VALID_CMD", ""),
    ]
    call_idx = {"i": 0}

    class _FakeExternalLLM(BaseHTTPRequestHandler):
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
                        "data": [
                            {"id": "deepseek-v4.1-flash", "owned_by": "friend"},
                            {"id": "muse-glimmer-1.5", "owned_by": "friend"},
                        ]
                    },
                )
                return
            self._send(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0") or "0")
            _ = json.loads(self.rfile.read(n).decode("utf-8"))
            if self.path == "/v1/chat/completions":
                idx = min(call_idx["i"], len(scripted_replies) - 1)
                content, reasoning = scripted_replies[idx]
                call_idx["i"] += 1
                self._send(
                    HTTPStatus.OK,
                    {
                        "choices": [{"message": {"content": content, "reasoning_content": reasoning}}],
                        "usage": {"prompt_tokens": 120, "completion_tokens": 8},
                    },
                )
                return
            self._send(HTTPStatus.NOT_FOUND, {"error": "not found"})

    llm_srv = ThreadingHTTPServer(("127.0.0.1", 0), _FakeExternalLLM)
    llm_port = llm_srv.server_address[1]
    llm_base = f"http://127.0.0.1:{llm_port}/v1"
    llm_th = threading.Thread(target=llm_srv.serve_forever, daemon=True)
    llm_th.start()

    wb_srv, wb_state = create_workbench_server(
        host="127.0.0.1", port=0, root_dir=tmp_path, checkpoints_dir=tmp_path
    )
    wb_port = wb_srv.server_address[1]
    wb_base = f"http://127.0.0.1:{wb_port}"
    wb_th = threading.Thread(target=wb_srv.serve_forever, daemon=True)
    wb_th.start()

    def _post(path: str, payload: dict) -> dict:
        req = Request(
            f"{wb_base}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=15) as r:
            return json.loads(r.read().decode("utf-8"))

    try:
        # 1. Workbench HTML includes External LLM API controls
        with urlopen(f"{wb_base}/", timeout=10) as r:
            html = r.read().decode("utf-8")
        assert 'id="prov-external"' in html
        assert 'id="btn-ext-fetch"' in html
        assert 'id="sel-ext-model"' in html
        assert 'id="sel-ext-mem"' in html
        assert 'id="chk-ext-think"' in html

        # 2. Auto-discover external models via /api/external/models
        disc = _post("/api/external/models", {"api": "auto", "base_url": f"http://127.0.0.1:{llm_port}"})
        assert disc["api"] == "openai"
        assert disc["base_url"] == llm_base
        assert [m["id"] for m in disc["models"]] == ["deepseek-v4.1-flash", "muse-glimmer-1.5"]

        # 3. Load a Lean theorem and drive Suggest + Step to QED with provider='external'
        _post(
            "/api/problem/load",
            {
                "source": "custom",
                "title": "External Lean Refl",
                "backend": "lean",
                "setup_cmds": ["GOAL ?0 : (pi Nat (Eq _ ^0 ^0))"],
            },
        )
        ext_common = {
            "provider": "external",
            "api": "openai",
            "base_url": llm_base,
            "model": "deepseek-v4.1-flash",
            "memory_mode": "three_zone",
            "think": True,
            "max_tokens": 2048,
        }
        # Suggest does not mutate session and strips [THINK]...[/THINK]
        sug = _post("/api/model/suggest", ext_common)
        assert sug["suggestion"]["provider"] == "external"
        assert sug["suggestion"]["cmd"] == "INTRO"
        assert sug["suggestion"]["thinking"] == "introduce n"
        assert sug["suggestion"]["use_mask"] is False
        assert sug["state"]["turn"] == 0

        # Step through INTRO -> TRY ?1 := refl -> QED
        call_idx["i"] = 0
        s1 = _post("/api/model/step", ext_common)
        assert s1["state"]["turn"] == 1
        s2 = _post("/api/model/step", {**ext_common, "memory_mode": "flat_cot"})
        assert s2["state"]["turn"] == 2
        s3 = _post("/api/model/step", ext_common)
        assert s3["state"]["succeeded"] is True
        assert s3["state"]["tracked_axiom_count"] == 0

        # 4. Malformed unmasked external output surfaces cleanly as FAIL E_TERM
        _post("/api/session/reset", {})
        call_idx["i"] = 3
        s_bad = _post("/api/model/step", ext_common)
        assert s_bad["state"]["last_event"]["kind"] == "fail"
        assert "FAIL E_TERM" in s_bad["state"]["last_event"]["reply"]
    finally:
        wb_srv.shutdown()
        wb_srv.server_close()
        wb_th.join(timeout=2)
        llm_srv.shutdown()
        llm_srv.server_close()
        llm_th.join(timeout=2)
        wb_state.model_manager.unload()


