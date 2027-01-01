"""Procedural Track-B Lean 4 theorem-proving generator package (families, OOD, shards)."""

from tracett_lm.data.segmenter import (
    TRACE_FORMATS,
    extract_sft_segments,
)
from tracett_lm.data.track_b.families import (
    TRACK_B_FAMILIES,
    TRACK_B_V2_FAMILIES,
    TRACK_B_V3_FAMILIES,
    TrackBProblemSpec,
    _TB_ADD_ASSOC_PF,
    _TB_ADD_SUCC_PF,
    _TB_ADD_ZERO_PF,
    _TB_REV_AUX_DEF,
    _TB_REV_AUX_TY,
    _TB_REV_REV_AUX_PF,
    _TB_REV_REV_AUX_TY,
    _fmt_ctx,
    _fmt_elem_lit,
    _fmt_hole,
    _fmt_list_lit,
    _gen_int_algebra_smt,
    _gen_list_induction,
    _gen_list_map_fold_rev,
    _gen_nat_comm_via_lemma,
    _gen_nat_induction,
    _gen_prop_logic,
    _gen_reach_invariants,
    _wrap_arrows,
    _wrap_pi_props,
    _wrap_succ,
    build_track_b_trace,
    fmt_int,
    fmt_nat,
    sample_track_b_problem,
)
from tracett_lm.data.track_b.ood import (
    TRACK_B_OOD_TEMPLATES,
    sample_track_b_ood_problem,
)
from tracett_lm.data.track_b.shard import (
    _sample_unique_track_b_specs,
    _weighted_split_counts,
    _write_track_b_shard,
    build_track_b_forced_recovery_problems,
    generate_track_b_dataset,
    main,
)

__all__ = [
    "TRACE_FORMATS",
    "TRACK_B_FAMILIES",
    "TRACK_B_OOD_TEMPLATES",
    "TRACK_B_V2_FAMILIES",
    "TRACK_B_V3_FAMILIES",
    "TrackBProblemSpec",
    "build_track_b_forced_recovery_problems",
    "build_track_b_trace",
    "extract_sft_segments",
    "fmt_int",
    "fmt_nat",
    "generate_track_b_dataset",
    "main",
    "sample_track_b_ood_problem",
    "sample_track_b_problem",
]
