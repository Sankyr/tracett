"""Track-B disjoint dataset split generator, forced-recovery builder, shard writer, and CLI."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
from typing import Any, Sequence

import torch
import tracett_core

from tracett_lm.data.segmenter import (
    TRACE_FORMATS,
    extract_sft_segments,
)
from tracett_lm.data.track_a.families import _split_counts
from tracett_lm.data.track_b.families import (
    TRACK_B_FAMILIES,
    TRACK_B_V2_FAMILIES,
    TRACK_B_V3_FAMILIES,
    TrackBProblemSpec,
    build_track_b_trace,
    fmt_int,
    sample_track_b_problem,
)
from tracett_lm.data.track_b.ood import (
    TRACK_B_OOD_TEMPLATES,
    sample_track_b_ood_problem,
)
from tracett_lm.session import make_session, replay_session

def _weighted_split_counts(total: int, weights: Sequence[float]) -> list[int]:
    if total <= 0:
        return [0] * len(weights)
    w_sum = sum(weights)
    raw = [total * w / w_sum for w in weights]
    out = [int(x) for x in raw]
    rem = total - sum(out)
    order = sorted(range(len(weights)), key=lambda i: raw[i] - out[i], reverse=True)
    for i in order[:rem]:
        out[i] += 1
    return out


def _sample_unique_track_b_specs(
    n_train: int,
    n_val: int,
    n_eval: int,
    rng: random.Random,
    *,
    families: Sequence[str] = TRACK_B_FAMILIES,
    family_weights: Sequence[float] | None = None,
    exclude_keys: set[tuple[str, ...]] | None = None,
) -> tuple[list[TrackBProblemSpec], list[TrackBProblemSpec], list[TrackBProblemSpec]]:
    if family_weights is not None:
        tr_counts = _weighted_split_counts(n_train, family_weights)
        va_counts = _weighted_split_counts(n_val, family_weights)
        ev_counts = _weighted_split_counts(n_eval, family_weights)
    else:
        tr_counts = _split_counts(n_train, len(families))
        va_counts = _split_counts(n_val, len(families))
        ev_counts = _split_counts(n_eval, len(families))

    seen: set[tuple[str, ...]] = set(exclude_keys or ())
    train_specs: list[TrackBProblemSpec] = []
    val_specs: list[TrackBProblemSpec] = []
    eval_specs: list[TrackBProblemSpec] = []

    for fam, n_tr, n_va, n_ev in zip(families, tr_counts, va_counts, ev_counts):
        needed = n_tr + n_va + n_ev
        fam_specs: list[TrackBProblemSpec] = []
        attempts = 0
        max_attempts = max(2000, needed * 60)
        while len(fam_specs) < needed:
            attempts += 1
            if attempts > max_attempts:
                raise RuntimeError(
                    f"Could only sample {len(fam_specs)}/{needed} unique Track-B problems for {fam!r}"
                )
            spec = sample_track_b_problem(fam, rng)
            if spec.problem_key in seen:
                continue
            seen.add(spec.problem_key)
            fam_specs.append(spec)
        rng.shuffle(fam_specs)
        train_specs.extend(fam_specs[:n_tr])
        val_specs.extend(fam_specs[n_tr : n_tr + n_va])
        eval_specs.extend(fam_specs[n_tr + n_va : needed])

    rng.shuffle(train_specs)
    rng.shuffle(val_specs)
    rng.shuffle(eval_specs)
    return train_specs, val_specs, eval_specs


def _write_track_b_shard(
    out_path: Path,
    split_name: str,
    specs: Sequence[TrackBProblemSpec],
    rng: random.Random,
    *,
    seed: int,
    mistake_prob: float,
    rolled_back_weight: float,
    trace_format: str = "three_zone",
    wit_policy: str = "all",
    workers: int = 4,
) -> dict[str, Any]:
    # Pre-sample trace command lists deterministically on main thread
    jobs: list[tuple[TrackBProblemSpec, list[str]]] = []
    for spec in specs:
        with_mistake = rng.random() < mistake_prob
        cmds = build_track_b_trace(spec, rng, with_mistake=with_mistake)
        jobs.append((spec, cmds))

    def _extract_one(item: tuple[TrackBProblemSpec, list[str]]) -> tuple[str, bool, list[tuple[list[int], list[float]]]]:
        spec, cmds = item
        segs = extract_sft_segments(
            cmds,
            rolled_back_weight=rolled_back_weight,
            trace_format=trace_format,
            backend="lean",
            wit_policy=wit_policy,
        )
        has_back_or_fail = any(c.startswith("BACK ") or c.startswith("CALL _ :=") for c in cmds)
        return spec.family, has_back_or_fail, segs

    if workers > 1 and len(jobs) > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_extract_one, jobs))
    else:
        results = [_extract_one(j) for j in jobs]

    all_tokens: list[int] = []
    all_weights: list[float] = []
    offsets: list[int] = [0]
    family_counts: dict[str, int] = {}
    num_mistake_traces = 0

    for fam, has_mistake, segs in results:
        family_counts[fam] = family_counts.get(fam, 0) + 1
        if has_mistake:
            num_mistake_traces += 1
        for seg_toks, seg_wts in segs:
            all_tokens.extend(seg_toks)
            all_weights.extend(seg_wts)
            offsets.append(len(all_tokens))

    tok_t = torch.tensor(all_tokens, dtype=torch.uint8)
    wt_t = torch.tensor(all_weights, dtype=torch.float32)
    off_t = torch.tensor(offsets, dtype=torch.int64)
    meta = {
        "split": split_name,
        "backend": "lean",
        "trace_format": trace_format,
        "wit_policy": wit_policy,
        "num_problems": len(specs),
        "num_segments": len(offsets) - 1,
        "num_mistake_traces": num_mistake_traces,
        "num_tokens": len(all_tokens),
        "positive_weight_tokens": int((wt_t > 0.0).sum().item()),
        "seed": seed,
        "mistake_prob": mistake_prob,
        "rolled_back_weight": rolled_back_weight,
        "family_counts": family_counts,
        "vocab_size": tracett_core.VOCAB_SIZE,
        "used_vocab_size": tracett_core.USED_VOCAB_SIZE,
    }
    torch.save(
        {
            "tokens": tok_t,
            "weights": wt_t,
            "segment_offsets": off_t,
            "meta": meta,
        },
        out_path,
    )
    return meta


def generate_track_b_dataset(
    out_dir: str | Path,
    n_train: int,
    n_val: int,
    n_eval: int,
    *,
    n_ood_eval: int = 180,
    seed: int = 503,
    mistake_prob: float = 0.50,
    rolled_back_weight: float = 0.0,
    trace_format: str = "three_zone",
    wit_policy: str = "all",
    workers: int = 4,
    include_v2_families: bool = False,
    include_v3_families: bool = False,
    exclude_eval_paths: Sequence[str | Path] | None = None,
) -> dict[str, Any]:
    """Generate strictly disjoint Track-B `train.pt`, `val.pt`, `eval_problems.jsonl`, and `ood_eval_problems.jsonl`."""
    if trace_format not in TRACE_FORMATS:
        raise ValueError(f"Unknown trace_format: {trace_format!r}")
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    from tracett_lm.eval.benchmarks.firewall import load_all_eval_exclusion_keys

    exclude_keys: set[tuple[str, ...]] = {
        tuple(k.split("\n"))
        for k in load_all_eval_exclusion_keys(
            extra_jsonl_paths=exclude_eval_paths,
            include_default_jsonls=False,
        )
    }

    if include_v3_families:
        families = TRACK_B_V3_FAMILIES
        fam_weights: tuple[float, ...] | None = (5.0, 5.0, 5.0, 4.0, 2.5, 2.5, 2.0)
    elif include_v2_families:
        families = TRACK_B_V2_FAMILIES
        fam_weights = (5.0, 5.0, 5.0, 5.0, 2.0, 2.0)
    else:
        families = TRACK_B_FAMILIES
        fam_weights = None
    train_specs, val_specs, eval_specs = _sample_unique_track_b_specs(
        n_train, n_val, n_eval, rng, families=families, family_weights=fam_weights, exclude_keys=exclude_keys
    )
    tr_keys = {s.problem_key for s in train_specs}
    va_keys = {s.problem_key for s in val_specs}
    ev_keys = {s.problem_key for s in eval_specs}
    assert tr_keys.isdisjoint(va_keys), "Track-B train/val overlap!"
    assert tr_keys.isdisjoint(ev_keys), "Track-B train/eval overlap!"
    assert va_keys.isdisjoint(ev_keys), "Track-B val/eval overlap!"
    assert tr_keys.isdisjoint(exclude_keys), "Track-B train/excluded overlap!"
    assert va_keys.isdisjoint(exclude_keys), "Track-B val/excluded overlap!"

    train_meta = _write_track_b_shard(
        out_path / "train.pt",
        "train",
        train_specs,
        rng,
        seed=seed,
        mistake_prob=mistake_prob,
        rolled_back_weight=rolled_back_weight,
        trace_format=trace_format,
        wit_policy=wit_policy,
        workers=workers,
    )
    val_meta = _write_track_b_shard(
        out_path / "val.pt",
        "val",
        val_specs,
        rng,
        seed=seed,
        mistake_prob=mistake_prob,
        rolled_back_weight=rolled_back_weight,
        trace_format=trace_format,
        wit_policy=wit_policy,
        workers=workers,
    )

    def _verify_spec(spec: TrackBProblemSpec) -> TrackBProblemSpec:
        extract_sft_segments(spec.setup_cmds + spec.gold_cmds, rolled_back_weight=0.0, backend="lean")
        return spec

    if workers > 1 and len(eval_specs) > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(_verify_spec, eval_specs))
    else:
        for s in eval_specs:
            _verify_spec(s)

    eval_path = out_path / "eval_problems.jsonl"
    eval_counts: dict[str, int] = {f: 0 for f in families}
    with eval_path.open("w", encoding="utf-8") as fh:
        for idx, spec in enumerate(eval_specs):
            row = {
                "id": f"tb_eval_{idx:04d}",
                "family": spec.family,
                "template": spec.template,
                "backend": "lean",
                "setup_cmds": spec.setup_cmds,
                "gold_cmds": spec.gold_cmds,
            }
            fh.write(json.dumps(row) + "\n")
            eval_counts[spec.family] += 1

    result: dict[str, Any] = {
        "out_dir": str(out_path),
        "backend": "lean",
        "train": train_meta,
        "val": val_meta,
        "eval": {"num_problems": len(eval_specs), "family_counts": eval_counts, "path": str(eval_path)},
    }

    if n_ood_eval > 0:
        ood_rng = random.Random(seed + 1000)
        per_tpl = _split_counts(n_ood_eval, len(TRACK_B_OOD_TEMPLATES))
        used_keys = tr_keys | va_keys | ev_keys
        ood_specs: list[TrackBProblemSpec] = []
        for tpl, cnt in zip(TRACK_B_OOD_TEMPLATES, per_tpl):
            got = 0
            attempts = 0
            while got < cnt:
                attempts += 1
                if attempts > max(2000, cnt * 60):
                    raise RuntimeError(f"Could only sample {got}/{cnt} unique OOD problems for {tpl}")
                sp = sample_track_b_ood_problem(ood_rng, tpl)
                if sp.problem_key in used_keys:
                    continue
                used_keys.add(sp.problem_key)
                ood_specs.append(sp)
                got += 1
        ood_rng.shuffle(ood_specs)
        if workers > 1 and len(ood_specs) > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(_verify_spec, ood_specs))
        else:
            for s in ood_specs:
                _verify_spec(s)

        ood_path = out_path / "ood_eval_problems.jsonl"
        ood_counts: dict[str, int] = {k: 0 for k in TRACK_B_OOD_TEMPLATES}
        with ood_path.open("w", encoding="utf-8") as fh:
            for idx, spec in enumerate(ood_specs):
                row = {
                    "id": f"tb_ood_{idx:04d}",
                    "family": spec.family,
                    "template": spec.template,
                    "backend": "lean",
                    "setup_cmds": spec.setup_cmds,
                    "gold_cmds": spec.gold_cmds,
                }
                fh.write(json.dumps(row) + "\n")
                ood_counts[spec.family] += 1
        result["ood_eval"] = {
            "num_problems": len(ood_specs),
            "family_counts": ood_counts,
            "path": str(ood_path),
        }

    return result


# ============================================================================
# Track-B Forced Multi-Failure Recovery Builder (for Hybrid WIT & Depth Ablation)
# ============================================================================

def build_track_b_forced_recovery_problems(
    eval_problems: Sequence[dict[str, Any]],
    *,
    n_failures: int = 1,
    max_per_family: int = 25,
) -> list[dict[str, Any]]:
    """Build Track-B problems pre-loaded with `n_failures` distinct kernel-verified failed
    attempts + `BACK` (or diagnostic `FAIL E_TEST WIT` cycles on `reach_invariants`) so we can
    measure `WitPolicy` (`all` vs. `latest_1` vs. `none`) and depth scaling cleanly.
    """
    out: list[dict[str, Any]] = []
    fam_counts: dict[str, int] = {}

    for prob in eval_problems:
        fam = prob["family"]
        if fam_counts.get(fam, 0) >= max_per_family:
            continue
        setup = list(prob["setup_cmds"])
        gold = list(prob["gold_cmds"])

        # Build `n_failures` kernel-verified mistake cycles appropriate for this problem
        prefix: list[str] = []
        try:
            sess = make_session(setup, backend="lean", max_turns=128)
        except ValueError:
            continue

        # Advance leading INTROs to reach the decision hole
        intro_count = 0
        for c in gold:
            if c == "INTRO":
                if sess.step_str(c).startswith("FAIL"):
                    break
                prefix.append(c)
                intro_count += 1
            else:
                break
        if sess.focus is None:
            continue
        decision_hole = sess.focus

        # Generate up to `n_failures` distinct failing attempts that produce real BAN/WITs
        injected = 0
        if fam == "reach_invariants":
            # Distinct buggy inductive-step SMT checks (each produces FAIL E_TEST WIT [...])
            # plus distinct `BACK`-able wrong `TRY`s? In reach_invariants, `CALL _ := O_SMT <bad>`
            # directly emits `FAIL E_TEST WIT [ ^1 := ... ; ^0 := ... ; ]`!
            # Use `n_failures` distinct wrong lower bounds to accumulate `WIT`s in Zone 3.
            for k_idx in range(n_failures):
                bad_b = 50 + k_idx * 7
                bad_prop = (
                    f"(pi Int (pi Int (-> (Eq _ ^1 {fmt_int(bad_b)}) "
                    f"(-> (L0 ^1 ^0) (Eq _ ^0 {fmt_int(bad_b)})))))"
                )
                cmd = f"CALL _ := O_SMT {bad_prop}"
                rep = sess.step_str(cmd)
                if rep.startswith("FAIL E_TEST WIT"):
                    prefix.append(cmd)
                    injected += 1
        elif fam in ("nat_induction", "list_induction"):
            # Try distinct wrong tactic moves that commit then fail -> BACK ?decision_hole
            # Candidate 1: premature `IND $0` before `UNFOLD L0` (if L0 present), or wrong `$j` IND!
            cand_rounds: list[list[str]] = []
            if any(c.startswith("UNFOLD L0") for c in gold):
                cand_rounds.append(["IND $0", f"TRY ?{decision_hole + 1} := refl", "RW $2", f"BACK ?{decision_hole}"])
            # Wrong-variable IND rounds (any `$j` in `0..intro_count-1` not matching gold IND)
            gold_ind = next((c for c in gold if c.startswith("IND $")), None)
            for j in range(intro_count):
                ind_cmd = f"IND ${j}"
                if ind_cmd != gold_ind:
                    cand_rounds.append([ind_cmd, f"TRY ?{decision_hole + 1} := refl", f"BACK ?{decision_hole}"])
            # Also try `UNFOLD L0` twice or `IND` followed by bad `RW` if we need more depth
            for r_cmds in cand_rounds:
                if injected >= n_failures:
                    break
                # Test round on shadow session
                sh = replay_session(setup, prefix, backend="lean", max_turns=128, check_setup=False)
                r_ok = True
                saw_fail = False
                saw_ban = False
                for rc in r_cmds:
                    rep = sh.step_str(rc)
                    if rep.startswith("FAIL"):
                        saw_fail = True
                    elif rep.startswith("BAN"):
                        saw_ban = True
                    elif not rep.startswith("OK"):
                        r_ok = False
                        break
                if r_ok and saw_fail and saw_ban and sh.focus == decision_hole:
                    for rc in r_cmds:
                        sess.step_str(rc)
                    prefix.extend(r_cmds)
                    injected += 1
        else:
            # prop_logic: try wrong branch injection or wrong `IND` then `BACK ?decision_hole`
            gold_ind = next((c for c in gold if c.startswith("IND $")), None)
            if gold_ind is not None:
                # Commit IND, fail TRY on first child with wrong atom, BACK ?decision_hole
                sh = replay_session(setup, prefix, backend="lean", max_turns=128, check_setup=False)
                if sh.step_str(gold_ind).startswith("OK") and sh.focus is not None:
                    h_ch = sh.focus
                    for bad_try in (f"TRY ?{h_ch} := (inl $0)", f"TRY ?{h_ch} := (inr $0)", f"TRY ?{h_ch} := refl"):
                        if injected >= n_failures:
                            break
                        sh2 = replay_session(setup, prefix, backend="lean", max_turns=128, check_setup=False)
                        r1 = sh2.step_str(gold_ind)
                        r2 = sh2.step_str(bad_try)
                        r3 = sh2.step_str(f"BACK ?{decision_hole}")
                        if r1.startswith("OK") and r2.startswith("FAIL") and r3.startswith("BAN") and sh2.focus == decision_hole:
                            for rc in (gold_ind, bad_try, f"BACK ?{decision_hole}"):
                                sess.step_str(rc)
                            prefix.extend([gold_ind, bad_try, f"BACK ?{decision_hole}"])
                            injected += 1

        if injected == n_failures and not sess.terminated:
            out.append({
                "id": f"{prob['id']}_k{n_failures}",
                "family": fam,
                "backend": "lean",
                "setup_cmds": setup,
                "forced_prefix_cmds": prefix,
                "gold_cmds": gold,
                "n_failures": n_failures,
            })
            fam_counts[fam] = fam_counts.get(fam, 0) + 1

    return out


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        description="Generate TraceTT Milestone 5 Track-B (Lean 4) SFT shards & held-out ID/OOD eval sets."
    )
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--n-train", type=int, default=12000)
    p.add_argument("--n-val", type=int, default=600)
    p.add_argument("--n-eval", type=int, default=500)
    p.add_argument("--n-ood-eval", type=int, default=180)
    p.add_argument("--seed", type=int, default=503)
    p.add_argument("--mistake-prob", type=float, default=0.50)
    p.add_argument("--rolled-back-weight", type=float, default=0.0)
    p.add_argument("--trace-format", type=str, default="three_zone", choices=list(TRACE_FORMATS))
    p.add_argument("--wit-policy", type=str, default="all")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--include-v2-families", action="store_true")
    p.add_argument("--include-v3-families", action="store_true")
    p.add_argument("--exclude-eval", action="append", default=[])
    args = p.parse_args(argv)
    summary = generate_track_b_dataset(
        out_dir=args.out_dir,
        n_train=args.n_train,
        n_val=args.n_val,
        n_eval=args.n_eval,
        n_ood_eval=args.n_ood_eval,
        seed=args.seed,
        mistake_prob=args.mistake_prob,
        rolled_back_weight=args.rolled_back_weight,
        trace_format=args.trace_format,
        wit_policy=args.wit_policy,
        workers=args.workers,
        include_v2_families=args.include_v2_families,
        include_v3_families=args.include_v3_families,
        exclude_eval_paths=args.exclude_eval or None,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
