"""Track-A disjoint dataset split generator, shard writer, and CLI entrypoint."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
from typing import Sequence

import torch
import tracett_core

from tracett_lm.data.segmenter import (
    TRACE_FORMATS,
    extract_sft_segments,
    strip_wit_from_tokens,
    trace_to_segments,
    write_shard,
)
from tracett_lm.data.track_a.families import (
    FAMILIES,
    ProblemSpec,
    _split_counts,
    build_gold_solver_cmds,
    build_trace,
    sample_problem,
)
from tracett_lm.data.track_a.ood import (
    OOD_TEMPLATES,
    _load_exclude_keys,
    generate_ood_eval_problems,
)

def _sample_unique_specs(
    n_train: int,
    n_val: int,
    n_eval: int,
    rng: random.Random,
    *,
    exclude_keys: set[tuple[str, str]] | None = None,
) -> tuple[list[ProblemSpec], list[ProblemSpec], list[ProblemSpec]]:
    """Sample strictly disjoint ProblemSpecs stratified evenly across all 4 families."""
    tr_counts = _split_counts(n_train, len(FAMILIES))
    va_counts = _split_counts(n_val, len(FAMILIES))
    ev_counts = _split_counts(n_eval, len(FAMILIES))

    global_seen: set[tuple[str, str]] = set(exclude_keys or ())
    train_specs: list[ProblemSpec] = []
    val_specs: list[ProblemSpec] = []
    eval_specs: list[ProblemSpec] = []

    for fam, n_tr, n_va, n_ev in zip(FAMILIES, tr_counts, va_counts, ev_counts):
        needed = n_tr + n_va + n_ev
        fam_specs: list[ProblemSpec] = []
        attempts = 0
        max_attempts = max(1000, needed * 50)
        while len(fam_specs) < needed:
            attempts += 1
            if attempts > max_attempts:
                raise RuntimeError(
                    f"Could only sample {len(fam_specs)}/{needed} unique problems for family {fam!r}"
                )
            spec = sample_problem(fam, rng)
            key = spec.problem_key
            if key in global_seen:
                continue
            global_seen.add(key)
            fam_specs.append(spec)

        rng.shuffle(fam_specs)
        train_specs.extend(fam_specs[:n_tr])
        val_specs.extend(fam_specs[n_tr : n_tr + n_va])
        eval_specs.extend(fam_specs[n_tr + n_va : needed])

    rng.shuffle(train_specs)
    rng.shuffle(val_specs)
    rng.shuffle(eval_specs)
    return train_specs, val_specs, eval_specs


def _build_track_a_chunk(
    args: tuple[
        list[ProblemSpec],
        int,
        float,
        float,
        float,
        bool,
        str,
        str,
        float,
        float,
    ]
) -> tuple[bytes, list[float], list[int], dict[str, int], int]:
    """Worker helper for parallel Track-A shard verification & serialization."""
    (
        chunk_specs,
        chunk_seed,
        mistake_prob,
        rolled_back_weight,
        smt_mistake_prob,
        use_fold_eval,
        trace_format,
        wit_policy,
        wit_eval_prob,
        chained_eval_prob,
    ) = args
    rng = random.Random(chunk_seed)
    toks = bytearray()
    wts: list[float] = []
    seg_lens: list[int] = []
    fam_counts: dict[str, int] = {f: 0 for f in FAMILIES}
    n_mist = 0
    for spec in chunk_specs:
        with_mistake = rng.random() < mistake_prob
        cmds = build_trace(
            spec,
            rng,
            with_mistake=with_mistake,
            smt_mistake_prob=smt_mistake_prob,
            use_fold_eval=use_fold_eval,
            wit_eval_prob=wit_eval_prob,
            chained_eval_prob=chained_eval_prob,
        )
        try:
            segs = extract_sft_segments(
                cmds,
                rolled_back_weight=rolled_back_weight,
                trace_format=trace_format,
                wit_policy=wit_policy,
            )
        except (AssertionError, ValueError):
            # Rare transient Z3 timeout under multi-core load: retry clean trace once, else skip
            cmds = build_trace(
                spec,
                rng,
                with_mistake=False,
                smt_mistake_prob=smt_mistake_prob,
                use_fold_eval=use_fold_eval,
                wit_eval_prob=wit_eval_prob,
                chained_eval_prob=chained_eval_prob,
            )
            try:
                segs = extract_sft_segments(
                    cmds,
                    rolled_back_weight=rolled_back_weight,
                    trace_format=trace_format,
                    wit_policy=wit_policy,
                )
            except (AssertionError, ValueError):
                continue
        if any(c.startswith("BACK ") for c in cmds):
            n_mist += 1
        fam_counts[spec.family] += 1
        for seg_toks, seg_wts in segs:
            toks.extend(seg_toks)
            wts.extend(seg_wts)
            seg_lens.append(len(seg_toks))
    return bytes(toks), wts, seg_lens, fam_counts, n_mist


def _write_sft_shard(
    out_path: Path,
    split_name: str,
    specs: Sequence[ProblemSpec],
    rng: random.Random,
    *,
    seed: int,
    mistake_prob: float,
    rolled_back_weight: float,
    smt_mistake_prob: float = 0.50,
    use_fold_eval: bool = True,
    trace_format: str = "three_zone",
    wit_policy: str = "all",
    wit_eval_prob: float = 0.0,
    chained_eval_prob: float = 0.0,
    workers: int = 1,
) -> dict:
    family_counts: dict[str, int] = {f: 0 for f in FAMILIES}
    num_mistake_traces = 0

    if workers > 1 and len(specs) >= workers * 4:
        # Split into 4*workers chunks for smooth progress & balanced Z3 load
        n_chunks = min(len(specs), max(workers * 4, 16))
        chunk_sz = (len(specs) + n_chunks - 1) // n_chunks
        jobs = []
        for ci in range(0, len(specs), chunk_sz):
            sub_specs = list(specs[ci : ci + chunk_sz])
            jobs.append((
                sub_specs,
                rng.randrange(1 << 30),
                mistake_prob,
                rolled_back_weight,
                smt_mistake_prob,
                use_fold_eval,
                trace_format,
                wit_policy,
                wit_eval_prob,
                chained_eval_prob,
            ))
        tok_buf = bytearray()
        wt_chunks: list[torch.Tensor] = []
        offsets: list[int] = [0]
        cur = 0
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for done_i, (b_toks, c_wts, c_lens, c_fams, c_mist) in enumerate(
                pool.map(_build_track_a_chunk, jobs), 1
            ):
                tok_buf.extend(b_toks)
                wt_chunks.append(torch.tensor(c_wts, dtype=torch.float32))
                for sl in c_lens:
                    cur += sl
                    offsets.append(cur)
                for k, v in c_fams.items():
                    family_counts[k] += v
                num_mistake_traces += c_mist
                if done_i % 4 == 0 or done_i == len(jobs):
                    print(
                        f"    [track_a {split_name}] chunk {done_i}/{len(jobs)} | {cur:,} tokens",
                        flush=True,
                    )
        tok_t = torch.frombuffer(tok_buf, dtype=torch.uint8).clone()
        wt_t = torch.cat(wt_chunks, dim=0) if wt_chunks else torch.empty(0, dtype=torch.float32)
        off_t = torch.tensor(offsets, dtype=torch.int64)
        n_toks = len(tok_buf)
    else:
        all_tokens: list[int] = []
        all_weights: list[float] = []
        offsets = [0]
        for spec in specs:
            with_mistake = rng.random() < mistake_prob
            cmds = build_trace(
                spec,
                rng,
                with_mistake=with_mistake,
                smt_mistake_prob=smt_mistake_prob,
                use_fold_eval=use_fold_eval,
                wit_eval_prob=wit_eval_prob,
                chained_eval_prob=chained_eval_prob,
            )
            segs = extract_sft_segments(
                cmds,
                rolled_back_weight=rolled_back_weight,
                trace_format=trace_format,
                wit_policy=wit_policy,
            )
            if any(c.startswith("BACK ") for c in cmds):
                num_mistake_traces += 1
            family_counts[spec.family] += 1
            for seg_toks, seg_wts in segs:
                all_tokens.extend(seg_toks)
                all_weights.extend(seg_wts)
                offsets.append(len(all_tokens))
        tok_t = torch.tensor(all_tokens, dtype=torch.uint8)
        wt_t = torch.tensor(all_weights, dtype=torch.float32)
        off_t = torch.tensor(offsets, dtype=torch.int64)
        n_toks = len(all_tokens)

    meta = {
        "split": split_name,
        "trace_format": trace_format,
        "wit_policy": wit_policy,
        "num_problems": len(specs),
        "num_segments": len(offsets) - 1,
        "num_mistake_traces": num_mistake_traces,
        "num_tokens": n_toks,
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


def generate_dataset(
    out_dir: str | Path,
    n_train: int,
    n_val: int,
    n_eval: int,
    seed: int = 42,
    mistake_prob: float = 0.55,
    rolled_back_weight: float = 0.0,
    smt_mistake_prob: float = 0.50,
    use_fold_eval: bool = True,
    exclude_eval_paths: Sequence[str | Path] | None = None,
    n_ood_eval: int = 0,
    trace_format: str = "three_zone",
    wit_policy: str = "all",
    wit_eval_prob: float = 0.0,
    chained_eval_prob: float = 0.0,
    workers: int = 1,
) -> dict:
    """Generate strictly disjoint `train.pt`, `val.pt`, and `eval_problems.jsonl`."""
    if trace_format not in TRACE_FORMATS:
        raise ValueError(f"Unknown trace_format: {trace_format!r}")
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    file_exclude_keys = _load_exclude_keys(exclude_eval_paths)
    exclude_keys = set(file_exclude_keys)
    # Wire through canonical zero-contamination firewall (Spec 9 + Souper 52 + frozen evals)
    from tracett_lm.eval.benchmarks.firewall import load_all_eval_exclusion_keys

    for fkey in load_all_eval_exclusion_keys(
        extra_jsonl_paths=exclude_eval_paths,
        include_default_jsonls=False,
    ):
        parts = fkey.split("\n")
        if len(parts) == 2:
            exclude_keys.add((parts[0], parts[1]))
    train_specs, val_specs, eval_specs = _sample_unique_specs(
        n_train, n_val, n_eval, rng, exclude_keys=exclude_keys
    )

    # Assert strict disjointness across all splits and any frozen external eval sets
    tr_keys = {s.problem_key for s in train_specs}
    va_keys = {s.problem_key for s in val_specs}
    ev_keys = {s.problem_key for s in eval_specs}
    assert tr_keys.isdisjoint(va_keys), "train/val overlap detected!"
    assert tr_keys.isdisjoint(ev_keys), "train/eval overlap detected!"
    assert va_keys.isdisjoint(ev_keys), "val/eval overlap detected!"
    assert tr_keys.isdisjoint(exclude_keys), "train/excluded-eval overlap detected!"
    assert va_keys.isdisjoint(exclude_keys), "val/excluded-eval overlap detected!"

    train_meta = _write_sft_shard(
        out_path / "train.pt",
        "train",
        train_specs,
        rng,
        seed=seed,
        mistake_prob=mistake_prob,
        rolled_back_weight=rolled_back_weight,
        smt_mistake_prob=smt_mistake_prob,
        use_fold_eval=use_fold_eval,
        trace_format=trace_format,
        wit_policy=wit_policy,
        wit_eval_prob=wit_eval_prob,
        chained_eval_prob=chained_eval_prob,
        workers=workers,
    )
    val_meta = _write_sft_shard(
        out_path / "val.pt",
        "val",
        val_specs,
        rng,
        seed=seed,
        mistake_prob=mistake_prob,
        rolled_back_weight=rolled_back_weight,
        smt_mistake_prob=smt_mistake_prob,
        use_fold_eval=use_fold_eval,
        trace_format=trace_format,
        wit_policy=wit_policy,
        wit_eval_prob=wit_eval_prob,
        chained_eval_prob=chained_eval_prob,
        workers=workers,
    )

    eval_path = out_path / "eval_problems.jsonl"
    eval_family_counts: dict[str, int] = {f: 0 for f in FAMILIES}
    with eval_path.open("w", encoding="utf-8") as fh:
        for idx, spec in enumerate(eval_specs):
            gold_cmds = build_gold_solver_cmds(spec, rng)
            # Verify every eval problem's gold trace cleanly passes the kernel & logit mask
            extract_sft_segments(spec.setup_cmds + gold_cmds, rolled_back_weight=0.0)
            row = {
                "id": f"eval_{idx:04d}",
                "family": spec.family,
                "setup_cmds": spec.setup_cmds,
                "gold_cmds": gold_cmds,
            }
            fh.write(json.dumps(row) + "\n")
            eval_family_counts[spec.family] += 1

    result: dict = {
        "out_dir": str(out_path),
        "excluded_eval_count": len(file_exclude_keys),
        "firewall_excluded_count": len(exclude_keys),
        "train": train_meta,
        "val": val_meta,
        "eval": {
            "num_problems": len(eval_specs),
            "family_counts": eval_family_counts,
            "path": str(eval_path),
        },
    }
    if n_ood_eval > 0:
        all_used = exclude_keys | tr_keys | va_keys | ev_keys
        result["ood_eval"] = generate_ood_eval_problems(
            out_path / "ood_eval_problems.jsonl",
            n_ood_eval,
            seed=seed + 1000,
            exclude_keys=all_used,
        )
    return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Generate TraceTT Track-A BV superoptimization SFT shards & held-out eval benchmark."
    )
    parser.add_argument("--out-dir", type=str, required=True, help="Output directory for shards and JSONL.")
    parser.add_argument("--n-train", type=int, default=2000, help="Number of training problems.")
    parser.add_argument("--n-val", type=int, default=200, help="Number of validation problems.")
    parser.add_argument("--n-eval", type=int, default=200, help="Number of held-out eval problems.")
    parser.add_argument("--n-ood-eval", type=int, default=0, help="Number of OOD composed-circuit eval problems.")
    parser.add_argument(
        "--exclude-eval",
        action="append",
        default=[],
        help="Path(s) to frozen eval_problems.jsonl to exclude from train/val splits.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    parser.add_argument(
        "--mistake-prob",
        type=float,
        default=0.55,
        help="Fraction of train/val traces containing realistic O_FUZZ/O_SMT/BACK mistakes.",
    )
    parser.add_argument(
        "--smt-mistake-prob",
        type=float,
        default=0.50,
        help="Fraction of mistake branches using O_SMT FAIL E_CONF (vs O_FUZZ FAIL E_TEST).",
    )
    parser.add_argument(
        "--no-fold-eval",
        action="store_true",
        help="Disable deterministic EVAL constant-folding offloading before STEP @0.",
    )
    parser.add_argument(
        "--trace-format",
        type=str,
        default="three_zone",
        choices=list(TRACE_FORMATS),
        help="Trace serialization format: three_zone (default), three_zone_no_wit, or flat_cot.",
    )
    parser.add_argument(
        "--rolled-back-weight",
        type=float,
        default=0.0,
        help="Loss weight assigned to rolled-back STEP/TRY commands (default: 0.0).",
    )
    parser.add_argument(
        "--wit-policy",
        type=str,
        default="all",
        help="WIT retention policy during serialization (`all`, `latest_1`, `none`).",
    )
    parser.add_argument(
        "--wit-eval-prob",
        type=float,
        default=0.0,
        help="Fraction of mistake traces emitting witness-driven `EVAL (L0 <wit>)` before BACK @0.",
    )
    parser.add_argument(
        "--chained-eval-prob",
        type=float,
        default=0.0,
        help="Fraction of constant-folding traces using 2-step chained / `EVAL (L0 0)` probes.",
    )
    args = parser.parse_args(argv)
    summary = generate_dataset(
        out_dir=args.out_dir,
        n_train=args.n_train,
        n_val=args.n_val,
        n_eval=args.n_eval,
        seed=args.seed,
        mistake_prob=args.mistake_prob,
        rolled_back_weight=args.rolled_back_weight,
        smt_mistake_prob=args.smt_mistake_prob,
        use_fold_eval=not args.no_fold_eval,
        exclude_eval_paths=args.exclude_eval or None,
        n_ood_eval=args.n_ood_eval,
        trace_format=args.trace_format,
        wit_policy=args.wit_policy,
        wit_eval_prob=args.wit_eval_prob,
        chained_eval_prob=args.chained_eval_prob,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
