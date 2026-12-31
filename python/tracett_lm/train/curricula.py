"""RLVR Curricula (AZR, GradualOOD, Track-B, Joint A+B) & Multi-BAN Forced-Failure Seeding."""

from __future__ import annotations

import random
from typing import Any

import tracett_core

from tracett_lm.data.track_a import (
    BV_WIDTHS,
    OOD_TEMPLATES,
    bv_mask,
    fmt_bv,
    fmt_bv_type,
    sample_ood_problem,
    sample_problem,
)
from tracett_lm.session import make_session, replay_session
from tracett_lm.tokens import fmt_nat_tok as fmt_nat
from tracett_lm.train.rollouts import EpisodeRollout


def load_all_eval_exclusion_keys(*args: Any, **kwargs: Any) -> set[str]:
    """Lazy import wrapper avoiding circular import when running `python -m tracett_lm.train.grpo`."""
    from tracett_lm.eval.benchmarks.firewall import load_all_eval_exclusion_keys as _fn

    return _fn(*args, **kwargs)


# ============================================================================
# AZR-Style Hard Curriculum & Proposer-Solver Problem Generator
# ============================================================================


def _propose_hard_hex_problem(rng: random.Random, idx: int) -> dict[str, Any]:
    """Propose hard constant-folding & composed BV bit-hacks (AZR frontier tasks)."""
    width = rng.choice(BV_WIDTHS)
    bvt = fmt_bv_type(width)
    mask_all = (1 << width) - 1
    kind = rng.choice(["add_sub_fold", "mask_or_mask", "double_div_pow2", "double_mul_pow2", "xor_mask_fold"])

    if kind == "add_sub_fold":
        a = rng.randint(16, min(mask_all, 0xFFFF))
        b = rng.randint(1, min(a - 1, 0xFF))
        l0 = f"LEARN L0 : (-> {bvt} {bvt}) := (lam {bvt} (sub (add ^0 {fmt_bv(width, a)}) {fmt_bv(width, b)}))"
        goal = f"GOAL ?0 : (sig (Code {bvt} {bvt}) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N2)))"
    elif kind == "mask_or_mask":
        m1 = rng.randint(0x10, min(mask_all, 0xFFFF))
        c1 = rng.randint(1, min(mask_all, 0xFF))
        m2 = rng.randint(0x10, min(mask_all, 0xFF))
        l0 = (
            f"LEARN L0 : (-> {bvt} {bvt}) := "
            f"(lam {bvt} (band (bor (band ^0 {fmt_bv(width, m1)}) {fmt_bv(width, c1)}) {fmt_bv(width, m2)}))"
        )
        goal = f"GOAL ?0 : (sig (Code {bvt} {bvt}) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N3)))"
    elif kind == "double_div_pow2":
        s1 = rng.randint(1, max(1, width // 2 - 1))
        s2 = rng.randint(1, max(1, width - s1 - 1))
        l0 = (
            f"LEARN L0 : (-> {bvt} {bvt}) := "
            f"(lam {bvt} (div (div ^0 {fmt_bv(width, 1 << s1)}) {fmt_bv(width, 1 << s2)}))"
        )
        goal = f"GOAL ?0 : (sig (Code {bvt} {bvt}) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N2)))"
    elif kind == "double_mul_pow2":
        s1 = rng.randint(1, max(1, width // 2 - 1))
        s2 = rng.randint(1, max(1, width - s1 - 1))
        l0 = (
            f"LEARN L0 : (-> {bvt} {bvt}) := "
            f"(lam {bvt} (mul (mul ^0 {fmt_bv(width, 1 << s1)}) {fmt_bv(width, 1 << s2)}))"
        )
        goal = f"GOAL ?0 : (sig (Code {bvt} {bvt}) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N2)))"
    else:
        c1 = rng.randint(16, min(mask_all, 0xFF))
        c2 = rng.randint(1, min(mask_all, 0xFF))
        l0 = (
            f"LEARN L0 : (-> {bvt} {bvt}) := "
            f"(lam {bvt} (bxor (bxor ^0 {fmt_bv(width, c1)}) {fmt_bv(width, c2)}))"
        )
        goal = f"GOAL ?0 : (sig (Code {bvt} {bvt}) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N2)))"

    # Kernel-verify setup commands before accepting into AZR curriculum
    make_session([l0, goal], check_setup=True)
    return {
        "id": f"azr_{kind}_{idx:05d}",
        "family": "unary_bithack",
        "setup_cmds": [l0, goal],
    }


RUNG1_TEMPLATES: tuple[str, ...] = (
    "ood_bithack_mask_compose",
    "r1_sub_add_mul_pow2",
    "r1_bor_bor_mul_pow2",
    "r1_bxor_bxor_mul_pow2",
    "r1_add_add_const_fold",
    "r1_relu_sub_c",
    "r1_div_pow2_add_add_fold",
)

RUNG2_TEMPLATES: tuple[str, ...] = OOD_TEMPLATES

RUNG3_TEMPLATES: tuple[str, ...] = (
    "r3_triple_shift_fold",
    "r3_clet_add_fold",
    "r3_mask_shift_xor_fold",
    "r3_abs_plus_fold",
)


def _rand_nonzero_bv(rng: random.Random, w: int) -> int:
    mask = bv_mask(w)
    u = rng.random()
    if u < 0.35:
        return rng.randint(1, min(mask, 0xFF))
    if u < 0.70:
        return rng.randint(1, min(mask, 0xFFFF))
    return rng.randint(1, mask)


def sample_rung1_problem(rng: random.Random, idx: int, kind: str | None = None) -> dict[str, Any]:
    """Rung 1: Bridging / 1-edit OOD variations where sft_v2 has non-zero pass@16 support."""
    if kind is None:
        kind = rng.choice(RUNG1_TEMPLATES)
    if kind == "ood_bithack_mask_compose":
        spec = sample_ood_problem(rng, "ood_bithack_mask_compose")
        gold_cmds = [
            f"STEP @0 : (Code {spec.in_type} {spec.out_type}) := {spec.gold_code}",
            "TRY ?0 := (pair @0 (pair ?1 ?2))",
            "CALL ?1 := O_SMT",
            "TRY ?2 := decide",
            "QED",
        ]
        return {
            "id": f"r1_bithack_mask_{idx:05d}",
            "family": "ood_bithack_mask_compose",
            "rung": 1,
            "setup_cmds": list(spec.setup_cmds),
            "gold_cmds": gold_cmds,
        }

    w = rng.choice(BV_WIDTHS)
    bvt = fmt_bv_type(w)
    mask = bv_mask(w)

    if kind == "r1_sub_add_mul_pow2":
        k = rng.randint(1, w - 1)
        c1, c2 = _rand_nonzero_bv(rng, w), _rand_nonzero_bv(rng, w)
        while ((c1 - c2) & mask) == 0:
            c2 = _rand_nonzero_bv(rng, w)
        spec_expr = f"(sub (add (mul ^0 {fmt_bv(w, 1 << k)}) {fmt_bv(w, c1)}) {fmt_bv(w, c2)})"
        folded = (c1 - c2) & mask
        gold_code = (
            f"(c_op add (c_op shl (c_var N0) (c_const {fmt_bv(w, k)})) "
            f"(c_const {fmt_bv(w, folded)}))"
        )
        bound = 3
    elif kind == "r1_bor_bor_mul_pow2":
        k = rng.randint(1, w - 1)
        c1, c2 = _rand_nonzero_bv(rng, w), _rand_nonzero_bv(rng, w)
        while (c1 | c2) == mask or (c1 | c2) == (c1 & c2):
            c1, c2 = _rand_nonzero_bv(rng, w), _rand_nonzero_bv(rng, w)
        spec_expr = f"(bor (bor (mul ^0 {fmt_bv(w, 1 << k)}) {fmt_bv(w, c1)}) {fmt_bv(w, c2)})"
        folded = c1 | c2
        gold_code = (
            f"(c_op bor (c_op shl (c_var N0) (c_const {fmt_bv(w, k)})) "
            f"(c_const {fmt_bv(w, folded)}))"
        )
        bound = 3
    elif kind == "r1_bxor_bxor_mul_pow2":
        k = rng.randint(1, w - 1)
        c1, c2 = _rand_nonzero_bv(rng, w), _rand_nonzero_bv(rng, w)
        while (c1 ^ c2) == 0:
            c2 = _rand_nonzero_bv(rng, w)
        spec_expr = f"(bxor (bxor (mul ^0 {fmt_bv(w, 1 << k)}) {fmt_bv(w, c1)}) {fmt_bv(w, c2)})"
        folded = c1 ^ c2
        gold_code = (
            f"(c_op bxor (c_op shl (c_var N0) (c_const {fmt_bv(w, k)})) "
            f"(c_const {fmt_bv(w, folded)}))"
        )
        bound = 3
    elif kind == "r1_add_add_const_fold":
        c1, c2 = _rand_nonzero_bv(rng, w), _rand_nonzero_bv(rng, w)
        while ((c1 + c2) & mask) == 0:
            c2 = _rand_nonzero_bv(rng, w)
        spec_expr = f"(add (add ^0 {fmt_bv(w, c1)}) {fmt_bv(w, c2)})"
        folded = (c1 + c2) & mask
        gold_code = f"(c_op add (c_var N0) (c_const {fmt_bv(w, folded)}))"
        bound = 2
    elif kind == "r1_div_pow2_add_add_fold":
        k = rng.randint(1, w - 1)
        c1, c2 = _rand_nonzero_bv(rng, w), _rand_nonzero_bv(rng, w)
        while ((c1 + c2) & mask) == 0:
            c2 = _rand_nonzero_bv(rng, w)
        spec_expr = f"(add (add (div ^0 {fmt_bv(w, 1 << k)}) {fmt_bv(w, c1)}) {fmt_bv(w, c2)})"
        folded = (c1 + c2) & mask
        gold_code = (
            f"(c_op add (c_op lshr (c_var N0) (c_const {fmt_bv(w, k)})) "
            f"(c_const {fmt_bv(w, folded)}))"
        )
        bound = 3
    else:  # r1_relu_sub_c
        c = _rand_nonzero_bv(rng, w)
        spec_expr = f"(sub (ite (sltb ^0 {fmt_bv(w, 0)}) {fmt_bv(w, 0)} ^0) {fmt_bv(w, c)})"
        gold_code = (
            f"(c_op sub (c_op band (c_var N0) (c_op bnot (c_op ashr (c_var N0) (c_const {fmt_bv(w, w - 1)})))) "
            f"(c_const {fmt_bv(w, c)}))"
        )
        bound = 5

    l0 = f"LEARN L0 : (-> {bvt} {bvt}) := (lam {bvt} {spec_expr})"
    goal = f"GOAL ?0 : (sig (Code {bvt} {bvt}) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) {fmt_nat(bound)})))"
    make_session([l0, goal], check_setup=True)
    gold_cmds = [
        f"STEP @0 : (Code {bvt} {bvt}) := {gold_code}",
        "TRY ?0 := (pair @0 (pair ?1 ?2))",
        "CALL ?1 := O_SMT",
        "TRY ?2 := decide",
        "QED",
    ]
    return {
        "id": f"{kind}_{idx:05d}",
        "family": kind,
        "rung": 1,
        "setup_cmds": [l0, goal],
        "gold_cmds": gold_cmds,
    }


def sample_rung2_problem(rng: random.Random, idx: int, kind: str | None = None) -> dict[str, Any]:
    """Rung 2: Target 2-step OOD compositions & chained EVAL folds."""
    spec = sample_ood_problem(rng, kind)
    return {
        "id": f"r2_{spec.family}_{idx:05d}",
        "family": spec.family,
        "rung": 2,
        "setup_cmds": list(spec.setup_cmds),
    }


def sample_rung3_problem(rng: random.Random, idx: int, kind: str | None = None) -> dict[str, Any]:
    """Rung 3: Harder multi-stage compositions (3-op folds & c_let + constant-folding mixes)."""
    if kind is None:
        kind = rng.choice(RUNG3_TEMPLATES)
    w = rng.choice(BV_WIDTHS)
    bvt = fmt_bv_type(w)
    mask = bv_mask(w)

    if kind == "r3_triple_shift_fold":
        k = rng.randint(1, w - 1)
        c1, c2, c3 = _rand_nonzero_bv(rng, w), _rand_nonzero_bv(rng, w), _rand_nonzero_bv(rng, w)
        while ((c1 - c2 + c3) & mask) == 0:
            c3 = _rand_nonzero_bv(rng, w)
        spec_expr = f"(add (sub (add (mul ^0 {fmt_bv(w, 1 << k)}) {fmt_bv(w, c1)}) {fmt_bv(w, c2)}) {fmt_bv(w, c3)})"
        bound = 3
    elif kind == "r3_clet_add_fold":
        c1, c2, c3 = _rand_nonzero_bv(rng, w), _rand_nonzero_bv(rng, w), _rand_nonzero_bv(rng, w)
        while ((c2 - c3) & mask) == 0:
            c3 = _rand_nonzero_bv(rng, w)
        spec_expr = f"(add (mul (add ^0 {fmt_bv(w, c1)}) (add ^0 {fmt_bv(w, c1)})) (sub {fmt_bv(w, c2)} {fmt_bv(w, c3)}))"
        bound = 4
    elif kind == "r3_mask_shift_xor_fold":
        k = rng.randint(1, w - 1)
        m = _rand_nonzero_bv(rng, w)
        c1, c2 = _rand_nonzero_bv(rng, w), _rand_nonzero_bv(rng, w)
        while (c1 ^ c2) == 0:
            c2 = _rand_nonzero_bv(rng, w)
        spec_expr = f"(bxor (bxor (band (lshr ^0 {fmt_bv(w, k)}) {fmt_bv(w, m)}) {fmt_bv(w, c1)}) {fmt_bv(w, c2)})"
        bound = 4
    else:  # r3_abs_plus_fold
        c1, c2 = _rand_nonzero_bv(rng, w), _rand_nonzero_bv(rng, w)
        while ((c1 + c2) & mask) == 0:
            c2 = _rand_nonzero_bv(rng, w)
        spec_expr = f"(add (add (ite (sltb ^0 {fmt_bv(w, 0)}) (sub {fmt_bv(w, 0)} ^0) ^0) {fmt_bv(w, c1)}) {fmt_bv(w, c2)})"
        bound = 5

    l0 = f"LEARN L0 : (-> {bvt} {bvt}) := (lam {bvt} {spec_expr})"
    goal = f"GOAL ?0 : (sig (Code {bvt} {bvt}) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) {fmt_nat(bound)})))"
    make_session([l0, goal], check_setup=True)
    return {"id": f"{kind}_{idx:05d}", "family": kind, "rung": 3, "setup_cmds": [l0, goal]}


def _sample_train_cost0_identity(rng: random.Random, idx: int) -> dict[str, Any]:
    """Train-only Rung-1 `cost == 0` identity problem (`(c_var N0)` or `(c_const (bv W ...))`).
    Kept outside frozen `RUNG1_TEMPLATES` so the 140-problem Disjoint Rung-1 benchmark is untouched.
    """
    w = rng.choice(BV_WIDTHS)
    bvt = fmt_bv_type(w)
    mask = bv_mask(w)
    sub = rng.choice([
        "add0", "bxor0", "sub0", "double_bnot", "add_sub_c",
        "xor_self", "sub_self", "and_zero", "or_all", "sub_add_cancel",
    ])
    if sub == "add0":
        spec_expr = f"(add ^0 {fmt_bv(w, 0)})"
    elif sub == "bxor0":
        spec_expr = f"(bxor ^0 {fmt_bv(w, 0)})"
    elif sub == "sub0":
        spec_expr = f"(sub ^0 {fmt_bv(w, 0)})"
    elif sub == "double_bnot":
        spec_expr = "(bnot (bnot ^0))"
    elif sub == "add_sub_c":
        c = _rand_nonzero_bv(rng, w)
        spec_expr = f"(sub (add ^0 {fmt_bv(w, c)}) {fmt_bv(w, c)})"
    elif sub == "xor_self":
        spec_expr = "(bxor ^0 ^0)"
    elif sub == "sub_self":
        spec_expr = "(sub ^0 ^0)"
    elif sub == "and_zero":
        spec_expr = f"(band ^0 {fmt_bv(w, 0)})"
    elif sub == "or_all":
        spec_expr = f"(bor ^0 {fmt_bv(w, mask)})"
    else:
        c1, c2 = _rand_nonzero_bv(rng, w), _rand_nonzero_bv(rng, w)
        spec_expr = f"(sub (add ^0 {fmt_bv(w, c1)}) (add ^0 {fmt_bv(w, c2)}))"
    l0 = f"LEARN L0 : (-> {bvt} {bvt}) := (lam {bvt} {spec_expr})"
    goal = f"GOAL ?0 : (sig (Code {bvt} {bvt}) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N1)))"
    make_session([l0, goal], check_setup=True)
    return {
        "id": f"r1_cost0_id_{idx:05d}",
        "family": "r1_cost0_identity",
        "rung": 1,
        "setup_cmds": [l0, goal],
    }


class GradualOODCurriculum:
    """3-Rung Gradual Compositional Curriculum with dynamic AZR frontier advancement.

    Tracks per-rung solve EMA and shifts probability mass upward:
      - Stage 0 (init):         R1=0.55, R2=0.25, R3=0.05, ID=0.15
      - Stage 1 (R1 EMA >= 0.55): R1=0.25, R2=0.50, R3=0.10, ID=0.15
      - Stage 2 (R2 EMA >= 0.45): R1=0.15, R2=0.45, R3=0.25, ID=0.15
    Maintains an AZR frontier replay buffer (`0 < pass_rate < 1`) and strictly excludes
    all eval specs in `eval_exclude_keys`.
    """

    def __init__(
        self,
        *,
        seed: int = 42,
        replay_prob: float = 0.30,
        max_buffer: int = 256,
        ema_alpha: float = 0.25,
        r1_advance_thresh: float = 0.55,
        r2_advance_thresh: float = 0.45,
        eval_exclude_keys: set[str] | None = None,
    ) -> None:
        self.rng = random.Random(seed)
        self.replay_prob = replay_prob
        self.max_buffer = max_buffer
        self.ema_alpha = ema_alpha
        self.r1_advance_thresh = r1_advance_thresh
        self.r2_advance_thresh = r2_advance_thresh
        self.eval_exclude_keys = eval_exclude_keys or set()
        self.frontier_buffer: list[dict[str, Any]] = []
        self.rung_ema: dict[int, float] = {1: 0.0, 2: 0.0, 3: 0.0}
        self.rung_seen: dict[int, int] = {1: 0, 2: 0, 3: 0}
        self.stage: int = 0
        self._counter = 0

    @property
    def rung_weights(self) -> tuple[float, float, float, float]:
        """Return `(w_r1, w_r2, w_r3, w_id)` for the active curriculum stage."""
        if self.stage == 0:
            return (0.55, 0.25, 0.05, 0.15)
        if self.stage == 1:
            return (0.25, 0.50, 0.10, 0.15)
        return (0.15, 0.45, 0.25, 0.15)

    def _sample_fresh(self) -> dict[str, Any]:
        w1, w2, w3, _ = self.rung_weights
        for _ in range(32):
            self._counter += 1
            u = self.rng.random()
            if u < w1:
                if self.rng.random() < 0.12:
                    prob = _sample_train_cost0_identity(self.rng, self._counter)
                else:
                    prob = sample_rung1_problem(self.rng, self._counter)
            elif u < w1 + w2:
                prob = sample_rung2_problem(self.rng, self._counter)
            elif u < w1 + w2 + w3:
                prob = sample_rung3_problem(self.rng, self._counter)
            else:
                fam = self.rng.choice(["unary_bithack", "multi_arg_dag", "cross_width", "modular_cut"])
                spec = sample_problem(fam, self.rng)
                prob = {
                    "id": f"id_{fam}_{self._counter:05d}",
                    "family": fam,
                    "rung": 0,
                    "setup_cmds": list(spec.setup_cmds),
                }
            key = "\n".join(prob["setup_cmds"])
            if key not in self.eval_exclude_keys:
                return prob
        raise RuntimeError("GradualOODCurriculum exhausted exclusion attempts")

    def sample_batch(self, batch_size: int) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for _ in range(batch_size):
            if self.frontier_buffer and self.rng.random() < self.replay_prob:
                out.append(self.rng.choice(self.frontier_buffer))
            else:
                out.append(self._sample_fresh())
        return out

    def update_frontier(self, problems: list[dict[str, Any]], groups: list[list[EpisodeRollout]]) -> None:
        for prob, group in zip(problems, groups):
            solved = sum(1 for ep in group if ep.succeeded)
            pass_rate = solved / float(max(1, len(group)))
            rung = int(prob.get("rung", 0))
            if rung in (1, 2, 3):
                if self.rung_seen[rung] == 0:
                    self.rung_ema[rung] = pass_rate
                else:
                    self.rung_ema[rung] = (
                        (1.0 - self.ema_alpha) * self.rung_ema[rung] + self.ema_alpha * pass_rate
                    )
                self.rung_seen[rung] += 1
            if 0 < solved < len(group):
                if all(p["setup_cmds"] != prob["setup_cmds"] for p in self.frontier_buffer):
                    self.frontier_buffer.append(prob)
                    if len(self.frontier_buffer) > self.max_buffer:
                        self.frontier_buffer.pop(0)

        # Dynamic stage advancement with gentle hysteresis
        if self.stage == 0 and self.rung_seen[1] >= 4 and self.rung_ema[1] >= self.r1_advance_thresh:
            self.stage = 1
        elif self.stage == 1 and self.rung_seen[2] >= 4 and self.rung_ema[2] >= self.r2_advance_thresh:
            self.stage = 2
        elif self.stage == 1 and self.rung_seen[1] >= 6 and self.rung_ema[1] < self.r1_advance_thresh - 0.20:
            self.stage = 0


# ============================================================================
# Milestone 5 Phase 5.4: Track-B 3-Rung Gradual Compositional OOD Curriculum
# ============================================================================

TB_RUNG1_TEMPLATES: tuple[str, ...] = (
    "tb_r1_imp_chain_and",
    "tb_r1_or_imp_map",
    "tb_r1_or_cases_elim",
    "tb_r1_dne_contrapositive",
    "tb_r1_unwrapped_nat_add_zero",
    "tb_r1_unwrapped_list_concat_nil",
    "tb_r1_reach_guarded_clamp",
)

TB_RUNG2_TEMPLATES: tuple[str, ...] = (
    "tb_r2_nat_refl_zero_left",
    "tb_r2_unwrapped_nat_mul_id",
    "tb_r2_prop_and_comm_padded",
    "tb_r2_prop_or_assoc_padded",
    "tb_r2_list_nil_left_refl",
    "tb_r2_list_cons_inj_padded",
)

TB_RUNG3_TEMPLATES: tuple[str, ...] = (
    "tb_r3_prop_or_assoc_rl",
    "tb_r3_prop_and_assoc",
    "tb_r3_ood_mix",
)


def _tb_wrap_pi_props(n: int, body: str) -> str:
    cur = body
    for _ in range(n):
        cur = f"(pi Prop {cur})"
    return cur


def _tb_wrap_arrows(prems: list[str], ret: str) -> str:
    cur = ret
    for p in reversed(prems):
        cur = f"(-> {p} {cur})"
    return cur


def sample_tb_rung1_problem(
    rng: random.Random,
    idx: int,
    template: str | None = None,
) -> dict[str, Any]:
    """Sample a Track-B Rung-1 problem (high-signal frontier + 1-edit unwrapped bridges)."""
    from tracett_lm.data.track_b import (
        fmt_int,
        fmt_nat as tb_fmt_nat,
        sample_track_b_problem,
    )

    kind = template or rng.choice(TB_RUNG1_TEMPLATES)

    if kind in ("tb_r1_imp_chain_and", "tb_r1_or_imp_map", "tb_r1_or_cases_elim", "tb_r1_dne_contrapositive"):
        target_tpl = kind.replace("tb_r1_", "")
        for _ in range(128):
            sp = sample_track_b_problem("prop_logic", rng)
            if sp.template == target_tpl:
                return {
                    "id": f"{kind}_{idx:05d}",
                    "family": kind,
                    "rung": 1,
                    "setup_cmds": list(sp.setup_cmds),
                }
        sp = sample_track_b_problem("prop_logic", rng)
        return {"id": f"{kind}_{idx:05d}", "family": kind, "rung": 1, "setup_cmds": list(sp.setup_cmds)}

    if kind == "tb_r1_unwrapped_nat_add_zero":
        # Direct unwrapped Nat `add x N0` (NO `LEARN L0` wrapper — bridges to `Init.Data.Nat.add_zero`!)
        k = rng.randint(0, 63)
        ks = tb_fmt_nat(k)
        if k == 0 or rng.random() < 0.35:
            goal = "GOAL ?0 : (pi Nat (Eq _ (add ^0 N0) ^0))"
        else:
            goal = f"GOAL ?0 : (pi Nat (Eq _ (add (add ^0 N0) {ks}) (add ^0 {ks})))"
        return {"id": f"{kind}_{idx:05d}", "family": kind, "rung": 1, "setup_cmds": [goal]}

    if kind == "tb_r1_unwrapped_list_concat_nil":
        # Direct unwrapped `concat xs (nil T)` (NO `LEARN L0` — bridges to `Init.Data.List.append_nil`!)
        elem_ty = rng.choice(["Nat", "Int", "Bool"])
        list_ty = f"(List {elem_ty})"
        nil_e = f"(nil {elem_ty})"
        if rng.random() < 0.5:
            goal = f"GOAL ?0 : (pi {list_ty} (Eq _ (concat ^0 {nil_e}) ^0))"
        else:
            c = tb_fmt_nat(rng.randint(0, 31)) if elem_ty == "Nat" else (
                fmt_int(rng.randint(-15, 15)) if elem_ty == "Int" else rng.choice(["true", "false"])
            )
            goal = f"GOAL ?0 : (pi {list_ty} (Eq _ (concat (concat ^0 {nil_e}) (cons {c} {nil_e})) (concat ^0 (cons {c} {nil_e}))))"
        return {"id": f"{kind}_{idx:05d}", "family": kind, "rung": 1, "setup_cmds": [goal]}

    # tb_r1_reach_guarded_clamp: guarded decrement-or-reset & 3-mode range invariants
    mode = rng.choice(["dec_clamp", "inc_reset", "three_mode_range"])
    if mode == "dec_clamp":
        lo = rng.randint(-10, 10)
        hi = lo + rng.randint(3, 18)
        d = rng.randint(1, 3)
        guard_lo = lo + d - 1
        l0 = (
            f"LEARN L0 : (StepRel Int) := "
            f"(lam Int (lam Int (Or (And (Lt {fmt_int(guard_lo)} ^1) (Eq _ ^0 (sub ^1 {fmt_int(d)}))) "
            f"(Eq _ ^0 {fmt_int(hi)}))))"
        )
        inv = f"(lam Int (And (Le {fmt_int(lo)} ^0) (Le ^0 {fmt_int(hi)})))"
        goal = f"GOAL ?0 : (Inv _ L0 {fmt_int(hi)} {inv})"
    elif mode == "inc_reset":
        lo = rng.randint(-15, 15)
        s0 = lo + rng.randint(0, 6)
        d = rng.randint(1, 8)
        l0 = (
            f"LEARN L0 : (StepRel Int) := "
            f"(lam Int (lam Int (Or (Eq _ ^0 (add ^1 {fmt_int(d)})) (Eq _ ^0 {fmt_int(s0)}))))"
        )
        inv = f"(lam Int (Le {fmt_int(lo)} ^0))"
        goal = f"GOAL ?0 : (Inv _ L0 {fmt_int(s0)} {inv})"
    else:
        lo = rng.randint(-12, 12)
        v1 = lo + rng.randint(0, 4)
        v2 = v1 + rng.randint(1, 6)
        v3 = v2 + rng.randint(1, 6)
        hi = v3 + rng.randint(0, 4)
        l0 = (
            f"LEARN L0 : (StepRel Int) := "
            f"(lam Int (lam Int (Or (Eq _ ^0 {fmt_int(v1)}) "
            f"(Or (Eq _ ^0 {fmt_int(v2)}) (Eq _ ^0 {fmt_int(v3)})))))"
        )
        inv = f"(lam Int (And (Le {fmt_int(lo)} ^0) (Le ^0 {fmt_int(hi)})))"
        goal = f"GOAL ?0 : (Inv _ L0 {fmt_int(v2)} {inv})"
    return {"id": f"{kind}_{idx:05d}", "family": kind, "rung": 1, "setup_cmds": [l0, goal]}


def sample_tb_rung2_problem(
    rng: random.Random,
    idx: int,
    template: str | None = None,
) -> dict[str, Any]:
    """Sample a Track-B Rung-2 problem (unwrapped Nat/List identities, direct refl, And/Or struct)."""
    from tracett_lm.data.track_b import fmt_int, fmt_nat as tb_fmt_nat

    kind = template or rng.choice(TB_RUNG2_TEMPLATES)

    if kind == "tb_r2_nat_refl_zero_left":
        k = rng.randint(0, 31)
        ks = tb_fmt_nat(k)
        expr = f"(add ^0 {ks})" if k > 0 else "^0"
        if rng.random() < 0.5:
            goal = f"GOAL ?0 : (pi Nat (Eq _ (add N0 {expr}) {expr}))"
        else:
            goal = f"GOAL ?0 : (pi Nat (Eq _ (mul N0 {expr}) N0))"
        return {"id": f"{kind}_{idx:05d}", "family": kind, "rung": 2, "setup_cmds": [goal]}

    if kind == "tb_r2_unwrapped_nat_mul_id":
        k = rng.randint(0, 31)
        ks = tb_fmt_nat(k)
        if rng.random() < 0.5:
            lhs = f"(add (mul ^0 N1) {ks})" if k > 0 else "(mul ^0 N1)"
            rhs = f"(add ^0 {ks})" if k > 0 else "^0"
            goal = f"GOAL ?0 : (pi Nat (Eq _ {lhs} {rhs}))"
        else:
            lhs = f"(add (mul ^0 N0) {ks})" if k > 0 else "(mul ^0 N0)"
            rhs = ks if k > 0 else "N0"
            goal = f"GOAL ?0 : (pi Nat (Eq _ {lhs} {rhs}))"
        return {"id": f"{kind}_{idx:05d}", "family": kind, "rung": 2, "setup_cmds": [goal]}

    if kind == "tb_r2_prop_and_comm_padded":
        n_vars = rng.randint(2, 5)
        a_i, b_i = rng.sample(range(n_vars), 2)
        a, b = f"^{n_vars - 1 - a_i}", f"^{n_vars - 1 - b_i}"
        prems = ([f"^{n_vars - 1 - rng.randrange(n_vars)}"] if rng.random() < 0.4 else []) + [f"(And {a} {b})"]
        goal = f"GOAL ?0 : {_tb_wrap_pi_props(n_vars, _tb_wrap_arrows(prems, f'(And {b} {a})'))}"
        return {"id": f"{kind}_{idx:05d}", "family": kind, "rung": 2, "setup_cmds": [goal]}

    if kind == "tb_r2_prop_or_assoc_padded":
        n_vars = rng.randint(3, 5)
        a_i, b_i, c_i = rng.sample(range(n_vars), 3)
        a, b, c = f"^{n_vars - 1 - a_i}", f"^{n_vars - 1 - b_i}", f"^{n_vars - 1 - c_i}"
        prems = ([f"^{n_vars - 1 - rng.randrange(n_vars)}"] if rng.random() < 0.35 else []) + [f"(Or (Or {a} {b}) {c})"]
        goal = f"GOAL ?0 : {_tb_wrap_pi_props(n_vars, _tb_wrap_arrows(prems, f'(Or {a} (Or {b} {c}))'))}"
        return {"id": f"{kind}_{idx:05d}", "family": kind, "rung": 2, "setup_cmds": [goal]}

    if kind == "tb_r2_list_nil_left_refl":
        elem_ty = rng.choice(["Nat", "Int", "Bool"])
        list_ty = f"(List {elem_ty})"
        nil_e = f"(nil {elem_ty})"
        if rng.random() < 0.5:
            goal = f"GOAL ?0 : (pi {list_ty} (Eq _ (concat {nil_e} ^0) ^0))"
        else:
            c = tb_fmt_nat(rng.randint(0, 31)) if elem_ty == "Nat" else (
                fmt_int(rng.randint(-15, 15)) if elem_ty == "Int" else rng.choice(["true", "false"])
            )
            goal = f"GOAL ?0 : (pi {list_ty} (Eq _ (concat {nil_e} (cons {c} ^0)) (cons {c} ^0)))"
        return {"id": f"{kind}_{idx:05d}", "family": kind, "rung": 2, "setup_cmds": [goal]}

    # tb_r2_list_cons_inj_padded
    elem_ty = rng.choice(["Nat", "Int", "Bool"])
    list_ty = f"(List {elem_ty})"
    if elem_ty == "Nat" and rng.random() < 0.5:
        k = rng.randint(1, 31)
        ks = tb_fmt_nat(k)
        goal = (
            f"GOAL ?0 : (pi Nat (pi Nat (pi {list_ty} (pi {list_ty} "
            f"(-> (Eq _ (cons ^3 ^1) (cons ^2 ^0)) (Eq _ (add ^3 {ks}) (add ^2 {ks})))))))"
        )
    else:
        goal = (
            f"GOAL ?0 : (pi {elem_ty} (pi {elem_ty} (pi {list_ty} (pi {list_ty} "
            f"(-> (Eq _ (cons ^3 ^1) (cons ^2 ^0)) (Eq _ ^3 ^2))))))"
        )
    return {"id": f"{kind}_{idx:05d}", "family": kind, "rung": 2, "setup_cmds": [goal]}


def sample_tb_rung3_problem(
    rng: random.Random,
    idx: int,
    template: str | None = None,
) -> dict[str, Any]:
    """Sample a Track-B Rung-3 deep compositional problem."""
    from tracett_lm.data.track_b import sample_track_b_ood_problem

    kind = template or rng.choice(TB_RUNG3_TEMPLATES)

    if kind == "tb_r3_prop_or_assoc_rl":
        n_vars = rng.randint(3, 5)
        a_i, b_i, c_i = rng.sample(range(n_vars), 3)
        a, b, c = f"^{n_vars - 1 - a_i}", f"^{n_vars - 1 - b_i}", f"^{n_vars - 1 - c_i}"
        prems = ([f"^{n_vars - 1 - rng.randrange(n_vars)}"] if rng.random() < 0.3 else []) + [f"(Or {a} (Or {b} {c}))"]
        goal = f"GOAL ?0 : {_tb_wrap_pi_props(n_vars, _tb_wrap_arrows(prems, f'(Or (Or {a} {b}) {c})'))}"
        return {"id": f"{kind}_{idx:05d}", "family": kind, "rung": 3, "setup_cmds": [goal]}

    if kind == "tb_r3_prop_and_assoc":
        n_vars = rng.randint(3, 5)
        a_i, b_i, c_i = rng.sample(range(n_vars), 3)
        a, b, c = f"^{n_vars - 1 - a_i}", f"^{n_vars - 1 - b_i}", f"^{n_vars - 1 - c_i}"
        prems = ([f"^{n_vars - 1 - rng.randrange(n_vars)}"] if rng.random() < 0.3 else []) + [f"(And (And {a} {b}) {c})"]
        goal = f"GOAL ?0 : {_tb_wrap_pi_props(n_vars, _tb_wrap_arrows(prems, f'(And {a} (And {b} {c}))'))}"
        return {"id": f"{kind}_{idx:05d}", "family": kind, "rung": 3, "setup_cmds": [goal]}

    # tb_r3_ood_mix
    sp = sample_track_b_ood_problem(rng)
    return {"id": f"tb_r3_{sp.family}_{idx:05d}", "family": sp.family, "rung": 3, "setup_cmds": list(sp.setup_cmds)}


class TrackBGradualOODCurriculum:
    """3-Rung Gradual Compositional OOD Curriculum for Track B (Lean 4) with AZR frontier replay.

    Strictly excludes held-out Track-B ID eval (`eval_problems.jsonl`), held-out Track-B OOD
    eval (`ood_eval_problems.jsonl`), the 5 Track-B Spec Worked Examples, and the 30 curated
    Lean 4 `Init.Core`/`Init.Data` transfer benchmark theorems.
    """

    def __init__(
        self,
        *,
        seed: int = 42,
        replay_prob: float = 0.25,
        max_buffer: int = 256,
        eval_exclude_keys: set[str] | None = None,
        ema_alpha: float = 0.25,
        r1_advance_thresh: float = 0.55,
        r2_advance_thresh: float = 0.45,
    ) -> None:
        self.rng = random.Random(seed)
        self.replay_prob = replay_prob
        self.max_buffer = max_buffer
        self.eval_exclude_keys = set(eval_exclude_keys or ())
        self.ema_alpha = ema_alpha
        self.r1_advance_thresh = r1_advance_thresh
        self.r2_advance_thresh = r2_advance_thresh
        self.frontier_buffer: list[dict[str, Any]] = []
        self.stage: int = 0
        self.rung_ema: dict[int, float] = {1: 0.0, 2: 0.0, 3: 0.0}
        self.rung_seen: dict[int, int] = {1: 0, 2: 0, 3: 0}
        self._counter = 0

        # Always exclude Spec Worked Examples, all 105 Lean extended theorems, & 52 Souper targets via canonical firewall
        self.eval_exclude_keys.update(load_all_eval_exclusion_keys(include_default_jsonls=False))

    def _stage_weights(self) -> tuple[float, float, float, float]:
        if self.stage == 0:
            return (0.60, 0.20, 0.00, 0.20)
        if self.stage == 1:
            return (0.30, 0.45, 0.10, 0.15)
        return (0.20, 0.35, 0.30, 0.15)

    def _sample_fresh(self) -> dict[str, Any]:
        from tracett_lm.data.track_b import TRACK_B_V3_FAMILIES, sample_track_b_problem

        w1, w2, w3, _ = self._stage_weights()
        for _ in range(64):
            self._counter += 1
            u = self.rng.random()
            if u < w1:
                prob = sample_tb_rung1_problem(self.rng, self._counter)
            elif u < w1 + w2:
                prob = sample_tb_rung2_problem(self.rng, self._counter)
            elif u < w1 + w2 + w3:
                prob = sample_tb_rung3_problem(self.rng, self._counter)
            else:
                fam = self.rng.choice(TRACK_B_V3_FAMILIES)
                sp = sample_track_b_problem(fam, self.rng)
                prob = {
                    "id": f"tb_id_{fam}_{self._counter:05d}",
                    "family": fam,
                    "rung": 0,
                    "setup_cmds": list(sp.setup_cmds),
                }
            key = "\n".join(prob["setup_cmds"])
            if key not in self.eval_exclude_keys:
                return prob
        raise RuntimeError("TrackBGradualOODCurriculum exhausted exclusion attempts")

    def sample_batch(self, batch_size: int) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for _ in range(batch_size):
            if self.frontier_buffer and self.rng.random() < self.replay_prob:
                out.append(self.rng.choice(self.frontier_buffer))
            else:
                out.append(self._sample_fresh())
        return out

    def update_frontier(self, problems: list[dict[str, Any]], groups: list[list[EpisodeRollout]]) -> None:
        for prob, group in zip(problems, groups):
            solved = sum(1 for ep in group if ep.succeeded)
            pass_rate = solved / float(max(1, len(group)))
            rung = int(prob.get("rung", 0))
            if rung in (1, 2, 3):
                if self.rung_seen[rung] == 0:
                    self.rung_ema[rung] = pass_rate
                else:
                    self.rung_ema[rung] = (
                        (1.0 - self.ema_alpha) * self.rung_ema[rung] + self.ema_alpha * pass_rate
                    )
                self.rung_seen[rung] += 1
            if 0 < solved < len(group):
                if all(p["setup_cmds"] != prob["setup_cmds"] for p in self.frontier_buffer):
                    self.frontier_buffer.append(prob)
                    if len(self.frontier_buffer) > self.max_buffer:
                        self.frontier_buffer.pop(0)

        if self.stage == 0 and self.rung_seen[1] >= 4 and self.rung_ema[1] >= self.r1_advance_thresh:
            self.stage = 1
        elif self.stage == 1 and self.rung_seen[2] >= 4 and self.rung_ema[2] >= self.r2_advance_thresh:
            self.stage = 2
        elif self.stage == 1 and self.rung_seen[1] >= 6 and self.rung_ema[1] < self.r1_advance_thresh - 0.20:
            self.stage = 0


# ============================================================================
# Milestone 6 Phase 6.1: Joint Track A + B Curriculum & Forced-Failure Injection
# ============================================================================

def _extract_track_a_code_type(setup_cmds: list[str]) -> str | None:
    """Extract the `(Code In Out)` type from a Track-A `GOAL ?0 : (sig (Code ...) ...)` command."""
    for cmd in setup_cmds:
        if cmd.startswith("GOAL ?0 : (sig (Code "):
            start = cmd.index("(Code ")
            depth = 0
            for idx in range(start, len(cmd)):
                if cmd[idx] == "(":
                    depth += 1
                elif cmd[idx] == ")":
                    depth -= 1
                    if depth == 0:
                        return cmd[start : idx + 1]
    return None


def _build_forced_failure_prefix(
    prob: dict[str, Any],
    *,
    backend: str,
    rng: random.Random,
    wit_policy: str = "latest_1",
    max_forced_bans: int = 4,
) -> list[str]:
    """Construct `1..max_forced_bans` kernel-verified forced-failure prefix turns (`FAIL E_TEST WIT` / `BAN`)
    for a Track-A or Track-B problem without modifying `prob` in-place.

    Returns `[]` cleanly if no quick verified failure prefix applies to `prob`.
    """
    max_bans = max(1, int(max_forced_bans))
    setup = list(prob["setup_cmds"])
    if backend == "track_a":
        code_ty = _extract_track_a_code_type(setup)
        if not code_ty:
            return []
        # Extract output type from `(Code <InTy> <OutTy>)` (handles both scalar and `(sig ...)` inputs)
        inner = code_ty[len("(Code ") : -1].strip()
        # Split into `<InTy>` and `<OutTy>` balancing parens
        if inner.startswith("("):
            depth = 0
            split_i = -1
            for idx, ch in enumerate(inner):
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0:
                        split_i = idx + 1
                        break
            if split_i < 0:
                return []
            in_ty = inner[:split_i].strip()
            out_ty = inner[split_i:].strip()
        else:
            parts = inner.split(None, 1)
            if len(parts) != 2:
                return []
            in_ty, out_ty = parts[0].strip(), parts[1].strip()

        # Phase 7.3 audit: never inject `(c_var N0)` or `(c_const (bv W N0))` as generic
        # negative rolled-back distractors — doing so suppressed `cost == 0` identities on Souper!
        wrong_exprs: list[str] = []
        if out_ty in ("BV8", "BV16", "BV32", "BV64"):
            if in_ty == out_ty:
                wrong_exprs.append("(c_op bnot (c_var N0))")
                wrong_exprs.append(f"(c_op add (c_var N0) (c_const (bv {out_ty} N1)))")
                wrong_exprs.append(f"(c_op sub (c_var N0) (c_const (bv {out_ty} N2)))")
                wrong_exprs.append(f"(c_op bxor (c_var N0) (c_const (bv {out_ty} N3)))")
                wrong_exprs.append(f"(c_op lshr (c_var N0) (c_const (bv {out_ty} N1)))")
                wrong_exprs.append(f"(c_op band (c_var N0) (c_const (bv {out_ty} N7)))")
            else:
                wrong_exprs.append(f"(c_const (bv {out_ty} N1))")
                wrong_exprs.append(f"(c_const (bv {out_ty} N2))")
                wrong_exprs.append(f"(c_const (bv {out_ty} N3))")
                wrong_exprs.append(f"(c_const (bv {out_ty} N7))")
                wrong_exprs.append(f"(c_const (bv {out_ty} N11))")
        if not wrong_exprs:
            return []
        rng.shuffle(wrong_exprs)
        target_k = rng.randint(1, min(max_bans, len(wrong_exprs)))
        prefix: list[str] = []
        seen_bans: set[str] = set()
        try:
            sess = make_session(setup, backend="track_a", wit_policy=wit_policy, max_turns=64)
        except ValueError:
            return []
        injected = 0
        for expr in wrong_exprs:
            if injected >= target_k:
                break
            step_cmd = f"STEP @0 : {code_ty} := {expr}"
            fuzz_cmd = "CALL _ := O_FUZZ ?1"
            back_cmd = "BACK @0"
            for try_cmd in (
                "TRY ?0 := (pair @0 (pair ?1 decide))",
                "TRY ?0 := (pair @0 (pair decide ?1))",
            ):
                sh = replay_session(
                    setup, prefix, backend="track_a", wit_policy=wit_policy, max_turns=64, check_setup=False
                )
                if sh.step_str(step_cmd).startswith("FAIL"):
                    break
                if sh.step_str(try_cmd).startswith("FAIL"):
                    continue
                frep = sh.step_str(fuzz_cmd)
                if not (frep.startswith("FAIL E_TEST") and "WIT [" in frep):
                    continue
                brep = sh.step_str(back_cmd)
                if brep.startswith("BAN") and brep not in seen_bans and not sh.terminated:
                    for rc in (step_cmd, try_cmd, fuzz_cmd, back_cmd):
                        sess.step_str(rc)
                    seen_bans.add(brep)
                    prefix.extend([step_cmd, try_cmd, fuzz_cmd, back_cmd])
                    injected += 1
                    break
        return prefix if injected >= 1 else []

    if backend == "lean":
        from tracett_lm.data.track_b import fmt_int

        fam_l = str(prob.get("family", "")).lower()
        try:
            sess = make_session(setup, backend="lean", wit_policy=wit_policy, max_turns=64)
        except ValueError:
            return []

        # 1. Reachability invariants: inject 1..4 buggy inductive-step `CALL _ := O_SMT` -> `FAIL E_TEST/E_CONF WIT`
        is_reach = (
            "reach" in fam_l
            or "statespace" in fam_l
            or "inv" in fam_l
            or any("(Inv " in c or "(StepRel " in c for c in setup)
        )
        if is_reach:
            prefix: list[str] = []
            for _ in range(2):
                if sess.step_str("INTRO").startswith("FAIL"):
                    return []
                prefix.append("INTRO")
            k_fail = rng.randint(1, max_bans)
            base_b = rng.randint(30, 80)
            injected = 0
            for i in range(k_fail):
                bad_b = base_b + i * 7
                cmd = (
                    f"CALL _ := O_SMT (pi Int (pi Int (-> (Eq _ ^1 {fmt_int(bad_b)}) "
                    f"(-> (L0 ^1 ^0) (Eq _ ^0 {fmt_int(bad_b)})))))"
                )
                rep = sess.step_str(cmd)
                if (rep.startswith("FAIL E_TEST") or rep.startswith("FAIL E_CONF")) and "WIT [" in rep:
                    prefix.append(cmd)
                    injected += 1
            return prefix if injected >= 1 and not sess.terminated else []

        # 2. Wrapped Nat/List induction with `L0`: premature `IND $0` -> `TRY refl` -> `RW $2` -> `BACK ?1`
        if any(c.startswith("LEARN L0") for c in setup):
            if sess.step_str("INTRO").startswith("FAIL") or sess.focus is None:
                return []
            h_dec = sess.focus
            cand = ["IND $0", f"TRY ?{h_dec + 1} := refl", "RW $2", f"BACK ?{h_dec}"]
            saw_fail = False
            saw_ban = False
            for rc in cand:
                rep = sess.step_str(rc)
                if rep.startswith("FAIL"):
                    saw_fail = True
                elif rep.startswith("BAN"):
                    saw_ban = True
                elif not rep.startswith("OK"):
                    return []
            if saw_fail and saw_ban and sess.focus == h_dec and not sess.terminated:
                return ["INTRO"] + cand
            # Fall through to generic unwrapped strategy if `L0` shape differs (e.g. multi-arg L0)
            try:
                sess = make_session(setup, backend="lean", wit_policy=wit_policy, max_turns=64)
            except ValueError:
                return []

        # 3. General unwrapped Track-B goals (Nat, List, Prop):
        #    Peel outer `INTRO` binders cleanly, then attempt a realistic tactic/term failure + `BACK`
        #    (producing a genuine `BAN ?h := ... FAIL E_UNIF/E_TYPE` or Zone-3 `FAIL E_UNIF`).
        intros: list[str] = []
        for _ in range(8):
            probe = replay_session(
                setup, intros, backend="lean", wit_policy=wit_policy, max_turns=64, check_setup=False
            )
            if probe.step_str("INTRO").startswith("OK"):
                sess.step_str("INTRO")
                intros.append("INTRO")
            else:
                break
        if not intros or sess.focus is None or sess.terminated:
            return []
        h_cur = sess.focus
        n_ctx = len(intros)

        # (3a) Try up to `target_k` distinct wrong `IND $k` -> FAIL -> `BACK ?h` tombstones
        target_k = rng.randint(1, max_bans)
        cand_vars = list(range(n_ctx - 1, -1, -1))
        rng.shuffle(cand_vars)
        tb_prefix: list[str] = list(intros)
        seen_tb_bans: set[str] = set()
        tb_injected = 0
        for k in cand_vars:
            if tb_injected >= target_k:
                break
            sh = replay_session(
                setup, tb_prefix, backend="lean", wit_policy=wit_policy, max_turns=64, check_setup=False
            )
            if sh.focus != h_cur or sh.terminated:
                break
            r_ind = sh.step_str(f"IND ${k}")
            if not r_ind.startswith("OK [") or sh.focus is None:
                continue
            h_child = sh.focus
            # Try a failing tactic on the spawned child (`TRY refl` or `RW $k`) so BACK records a real FAIL!
            fail_cmd = None
            for fc in (f"TRY ?{h_child} := refl", f"RW ${k}", f"TRY ?{h_child} := $0"):
                r_fc = sh.step_str(fc)
                if r_fc.startswith("FAIL "):
                    fail_cmd = fc
                    break
            if fail_cmd is None:
                continue
            r_bk = sh.step_str(f"BACK ?{h_cur}")
            if r_bk.startswith("BAN") and r_bk not in seen_tb_bans and sh.focus == h_cur and not sh.terminated:
                seen_tb_bans.add(r_bk)
                tb_prefix.extend([f"IND ${k}", fail_cmd, f"BACK ?{h_cur}"])
                tb_injected += 1
        if tb_injected >= 1:
            return tb_prefix

        # (3b) Fallback for direct `refl`-unsolvable or `prop_logic` goals:
        #      emit 1 failing `TRY ?h := refl` / `TRY ?h := $0` so Zone 3 has an active `FAIL` to recover from
        for fc in (f"TRY ?{h_cur} := refl", f"TRY ?{h_cur} := $0"):
            sh = replay_session(
                setup, intros, backend="lean", wit_policy=wit_policy, max_turns=64, check_setup=False
            )
            r_fc = sh.step_str(fc)
            if r_fc.startswith("FAIL ") and not sh.terminated:
                return intros + [fc]
        return []

    return []


class JointABGradualOODCurriculum:
    """Alternating 1:1 Joint Track-A + Track-B Gradual OOD Curriculum with optional forced-failure seeding.

    Odd steps sample Track-A (`backend="track_a"`, `GradualOODCurriculum`), even steps sample
    Track-B (`backend="lean"`, `TrackBGradualOODCurriculum`), maintaining independent AZR frontier
    buffers and 3-rung stage advancement for both domains while strictly excluding all frozen
    Track-A/B ID & OOD eval sets, all 9 Spec Worked Examples, and all 30 Lean Init transfer theorems.
    """

    def __init__(
        self,
        *,
        seed: int = 42,
        eval_exclude_keys: set[str] | None = None,
        forced_fail_prob: float = 0.0,
        max_forced_bans: int = 4,
        wit_policy: str = "latest_1",
    ) -> None:
        self.rng = random.Random(seed)
        self.forced_fail_prob = float(forced_fail_prob)
        self.max_forced_bans = max(1, int(max_forced_bans))
        self.wit_policy = str(wit_policy)
        excl = set(eval_exclude_keys or ())
        # Canonical zero-contamination firewall (Spec 9 + Lean 105 + Souper 52)
        excl.update(load_all_eval_exclusion_keys(include_default_jsonls=False))

        self.track_a = GradualOODCurriculum(seed=seed, eval_exclude_keys=excl)
        self.track_b = TrackBGradualOODCurriculum(seed=seed + 1000, eval_exclude_keys=excl)
        self._last_backend: str = "track_a"

    @property
    def frontier_buffer(self) -> list[dict[str, Any]]:
        return self.track_a.frontier_buffer + self.track_b.frontier_buffer

    def active_backend_for_step(self, step: int) -> str:
        return "track_a" if (step % 2 == 1) else "lean"

    def sample_batch_for_step(self, step: int, batch_size: int) -> tuple[str, list[dict[str, Any]]]:
        backend = self.active_backend_for_step(step)
        self._last_backend = backend
        sub = self.track_a if backend == "track_a" else self.track_b
        raw_batch = sub.sample_batch(batch_size)
        out: list[dict[str, Any]] = []
        for prob in raw_batch:
            p_copy = dict(prob)
            if self.forced_fail_prob > 0.0 and not p_copy.get("forced_prefix_cmds"):
                if self.rng.random() < self.forced_fail_prob:
                    fpref = _build_forced_failure_prefix(
                        p_copy,
                        backend=backend,
                        rng=self.rng,
                        wit_policy=self.wit_policy,
                        max_forced_bans=self.max_forced_bans,
                    )
                    if fpref:
                        p_copy["forced_prefix_cmds"] = fpref
                        p_copy["seeded_forced_fail"] = True
            out.append(p_copy)
        return backend, out

    def update_frontier(
        self,
        problems: list[dict[str, Any]],
        groups: list[list[EpisodeRollout]],
        *,
        backend: str | None = None,
    ) -> None:
        b = backend or self._last_backend
        # Strip temporary forced_prefix_cmds before storing clean problem in frontier replay buffer
        clean_probs = [
            {k: v for k, v in p.items() if k not in ("forced_prefix_cmds", "seeded_forced_fail")}
            for p in problems
        ]
        if b == "track_a":
            self.track_a.update_frontier(clean_probs, groups)
        else:
            self.track_b.update_frontier(clean_probs, groups)


class AZRCurriculum:
    """AZR-style Proposer-Solver curriculum with frontier replay buffer (0 < pass_rate < 1)."""

    def __init__(
        self,
        *,
        seed: int = 42,
        hard_prob: float = 0.65,
        ood_prob: float = 0.0,
        replay_prob: float = 0.25,
        max_buffer: int = 256,
        eval_exclude_keys: set[str] | None = None,
    ) -> None:
        self.rng = random.Random(seed)
        self.hard_prob = hard_prob
        self.ood_prob = ood_prob
        self.replay_prob = replay_prob
        self.max_buffer = max_buffer
        self.eval_exclude_keys = eval_exclude_keys or set()
        self.frontier_buffer: list[dict[str, Any]] = []
        self._counter = 0

    def sample_batch(self, batch_size: int) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for _ in range(batch_size):
            if self.frontier_buffer and self.rng.random() < self.replay_prob:
                out.append(self.rng.choice(self.frontier_buffer))
                continue
            for _attempt in range(32):
                self._counter += 1
                u = self.rng.random()
                if u < self.ood_prob:
                    spec = sample_ood_problem(self.rng)
                    prob = {
                        "id": f"cur_{spec.family}_{self._counter:05d}",
                        "family": spec.family,
                        "setup_cmds": list(spec.setup_cmds),
                    }
                elif u < self.ood_prob + self.hard_prob * 0.5:
                    prob = _propose_hard_hex_problem(self.rng, self._counter)
                elif u < self.ood_prob + self.hard_prob:
                    spec = sample_problem("unary_bithack", self.rng)
                    prob = {
                        "id": f"cur_unary_bithack_{self._counter:05d}",
                        "family": "unary_bithack",
                        "setup_cmds": list(spec.setup_cmds),
                    }
                else:
                    fam = self.rng.choice(["multi_arg_dag", "cross_width", "modular_cut"])
                    spec = sample_problem(fam, self.rng)
                    prob = {
                        "id": f"cur_{fam}_{self._counter:05d}",
                        "family": fam,
                        "setup_cmds": list(spec.setup_cmds),
                    }
                key = "\n".join(prob["setup_cmds"])
                if key not in self.eval_exclude_keys:
                    out.append(prob)
                    break
        return out

    def update_frontier(self, problems: list[dict[str, Any]], groups: list[list[EpisodeRollout]]) -> None:
        """Retain problems in the AZR learnability sweet spot (`0 < pass_rate < 1`)."""
        for prob, group in zip(problems, groups):
            solved = sum(1 for ep in group if ep.succeeded)
            if 0 < solved < len(group):
                if all(p["setup_cmds"] != prob["setup_cmds"] for p in self.frontier_buffer):
                    self.frontier_buffer.append(prob)
                    if len(self.frontier_buffer) > self.max_buffer:
                        self.frontier_buffer.pop(0)


