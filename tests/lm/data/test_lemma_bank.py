"""Unit tests for the persistent 0-axiom Lemma Bank & AST/symbol-overlap retriever (Phase 7.3)."""

from __future__ import annotations

from pathlib import Path

from tracett_lm.data.lemma_bank import (
    VerifiedLemmaBank,
    evaluate_retriever_recall_at_k,
    verify_lean_lemma,
)
from tracett_lm.session import make_session


def test_core_seed_lemmas_all_verify_zero_axiom() -> None:
    bank = VerifiedLemmaBank.with_core_seeds(verify=True)
    assert len(bank) >= 19
    for lem in bank.lemmas:
        assert lem.tracked_axiom_count == 0


def test_rejects_bogus_and_self_match_exclusion(tmp_path: Path) -> None:
    bank = VerifiedLemmaBank.with_core_seeds(verify=False)
    ok, msg = bank.add_verified(
        name="bogus_false_eq",
        prop_type="(pi Nat (Eq _ ^0 N0))",
        proof_term="(lam Nat refl)",
        verify=True,
    )
    assert not ok
    assert "rejected" in msg

    # Querying exact `nat_add_comm` must NOT return `nat_add_comm` itself!
    q_add_comm = "GOAL ?0 : (pi Nat (pi Nat (Eq _ (add ^1 ^0) (add ^0 ^1))))"
    hits = bank.retrieve(q_add_comm, top_k=4)
    hit_names = [lem.name for lem, _ in hits]
    assert "nat_add_comm" not in hit_names
    assert "nat_add_zero" in hit_names
    assert "nat_add_succ" in hit_names

    # Persistence round-trip
    p = tmp_path / "bank.jsonl"
    bank.save(p)
    reloaded = VerifiedLemmaBank.load(p, reverify=False)
    assert len(reloaded) == len(bank)


def test_zone1_injection_and_compounding_zero_axiom_proof() -> None:
    bank = VerifiedLemmaBank.with_core_seeds(verify=False)
    # 1. Clean setup -> injects L0..L3 and enables a 0-axiom proof of Nat.add_comm!
    setup = ["GOAL ?0 : (pi Nat (pi Nat (Eq _ (add ^1 ^0) (add ^0 ^1))))"]
    aug, bindings = bank.inject_lemmas_into_setup(setup, top_k=4, verify=True)
    assert len(bindings) == 4
    name_to_L = {lem.name: lname for lname, lem, _ in bindings}
    assert "nat_add_zero" in name_to_L
    assert "nat_add_succ" in name_to_L
    lz = name_to_L["nat_add_zero"]
    ls = name_to_L["nat_add_succ"]

    sess = make_session(aug, backend="lean", check_setup=True)
    for cmd in [
        "INTRO",
        "INTRO",
        "IND $0",
        f"RW ({lz} $1)",
        "TRY ?5 := refl",
        "RW $3",
        f"RW ({ls} $1 $2)",
        "TRY ?7 := refl",
        "QED",
    ]:
        rep = sess.step_str(cmd)
        assert rep.startswith("OK"), f"{cmd} -> {rep}"
    assert sess.succeeded
    assert sess.tracked_axiom_count == 0

    # 2. Collision-free injection when L0 is already defined in setup_cmds
    wrapped_setup = [
        "LEARN L0 : (-> Nat Nat) := (lam Nat (add ^0 N1))",
        "GOAL ?0 : (pi Nat (pi Nat (Eq _ (L0 (add ^1 ^0)) (L0 (add ^0 ^1)))))",
    ]
    aug2, bindings2 = bank.inject_lemmas_into_setup(wrapped_setup, top_k=3, verify=True)
    assert len(bindings2) >= 2
    assert aug2[0] == wrapped_setup[0]
    assert all(lname != "L0" for lname, _, _ in bindings2)


def test_ast_overlap_retriever_recall_at_4_gate() -> None:
    """Measure AST-overlap Recall@4 against the Phase 7.3 80% gate (LLM-JEPA skip criterion)."""
    res = evaluate_retriever_recall_at_k(top_k=4)
    print("\nAST-overlap Recall@4 gate report:", res)
    assert res["hit_any_rate"] >= 0.90, f"Low hit_any_rate: {res}"
    assert res["micro_recall_at_k"] >= 0.80, f"Below 80% Recall@4 gate: {res}"
    assert res["passes_80pct_gate"] is True


def test_zone1_bank_training_templates_verify_zero_axiom() -> None:
    """Verify the new Zone-1 retrieved-lemma selection training templates in Lean 4 with 0 axioms."""
    import random
    from tracett_lm.data.segmenter import extract_sft_segments
    from tracett_lm.data.track_b import build_track_b_trace, sample_track_b_problem

    rng = random.Random(7309)
    wanted = {
        ("nat_comm_via_lemma", "nat_add_comm_z1_bank"),
        ("nat_comm_via_lemma", "nat_right_distrib_z1_bank"),
        ("list_map_fold_rev", "list_z1_bank_compose"),
    }
    seen: set[tuple[str, str]] = set()
    for fam in ("nat_comm_via_lemma", "list_map_fold_rev"):
        for _ in range(120):
            sp = sample_track_b_problem(fam, rng)
            key = (fam, sp.template)
            if key in wanted:
                cmds = build_track_b_trace(sp, rng, with_mistake=bool(sp.mistake_traces))
                segs = extract_sft_segments(cmds, rolled_back_weight=0.0, backend="lean", wit_policy="latest_1")
                assert len(segs) >= 1
                sess = make_session(sp.setup_cmds, backend="lean")
                for c in cmds[len(sp.setup_cmds) :]:
                    sess.step_str(c)
                assert sess.succeeded and sess.tracked_axiom_count == 0
                seen.add(key)
            if seen == wanted:
                break
    assert seen == wanted, f"Missing Zone-1 bank templates: {wanted - seen}"
