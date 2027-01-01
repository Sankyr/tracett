"""Track-B frozen OOD compositional problem templates and generator."""

from __future__ import annotations

import random

from tracett_lm.data.track_b.families import (
    TrackBProblemSpec,
    _fmt_elem_lit,
    _fmt_list_lit,
    _wrap_arrows,
    _wrap_pi_props,
    _wrap_succ,
    fmt_int,
    fmt_nat,
)

TRACK_B_OOD_TEMPLATES: tuple[str, ...] = (
    "ood_double_unfold_nat",
    "ood_nat_nested_add_zero",
    "ood_list_len_concat_assoc",
    "ood_list_triple_concat_nil",
    "ood_prop_four_var_cases",
    "ood_reach_three_branch_inv",
)



def sample_track_b_ood_problem(rng: random.Random, template: str | None = None) -> TrackBProblemSpec:
    kind = template or rng.choice(TRACK_B_OOD_TEMPLATES)

    if kind == "ood_double_unfold_nat":
        # Two chained LEARN lemmas L0 and L1: L0(x) = add x N0, L1(x) = add (L0 x) k
        k = rng.randint(1, 63)
        ks = fmt_nat(k)
        l0 = "LEARN L0 : (-> Nat Nat) := (lam Nat (add ^0 N0))"
        l1 = f"LEARN L1 : (-> Nat Nat) := (lam Nat (add (L0 ^0) {ks}))"
        goal = f"GOAL ?0 : (pi Nat (Eq _ (L1 ^0) (add ^0 {ks})))"
        gold = [
            "INTRO", "UNFOLD L1", "UNFOLD L0", "IND $0",
            "TRY ?4 := refl", "RW $2", "TRY ?6 := refl", "QED",
        ]
        return TrackBProblemSpec(kind, kind, [l0, l1, goal], gold, [])

    if kind == "ood_nat_nested_add_zero":
        # ∀ x y : Nat, Eq _ (add (add (add x N0) N0) (add y k)) (add x (add y k))
        # Note: add (succ x) 0 = succ (add x 0); add (succ (add x 0)) 0 = succ (add (add x 0) 0);
        #       add (succ (add (add x 0) 0)) (add y k) = succ (add (add (add x 0) 0) (add y k)) -> 1 RW $3!
        k = rng.randint(1, 63)
        ks = fmt_nat(k)
        goal = (
            f"GOAL ?0 : (pi Nat (pi Nat "
            f"(Eq _ (add (add (add ^1 N0) N0) (add ^0 {ks})) (add ^1 (add ^0 {ks})))))"
        )
        gold = ["INTRO", "INTRO", "IND $0", "TRY ?3 := refl", "RW $3", "TRY ?5 := refl", "QED"]
        return TrackBProblemSpec(kind, kind, [goal], gold, [])

    if kind == "ood_list_len_concat_assoc":
        # ∀ xs ys zs : List T, Eq _ (len (concat (concat xs ys) (cons c1 zs))) (add (len xs) (len (concat ys (cons c1 zs))))
        elem_ty = rng.choice(["Nat", "Int", "Bool"])
        list_ty = f"(List {elem_ty})"
        c1 = _fmt_elem_lit(elem_ty, rng)
        goal = (
            f"GOAL ?0 : (pi {list_ty} (pi {list_ty} (pi {list_ty} "
            f"(Eq _ (len (concat (concat ^2 ^1) (cons {c1} ^0))) "
            f"(add (len ^2) (len (concat ^1 (cons {c1} ^0))))))))"
        )
        gold = ["INTRO", "INTRO", "INTRO", "IND $0", "TRY ?4 := refl", "RW $5", "TRY ?6 := refl", "QED"]
        return TrackBProblemSpec(kind, kind, [goal], gold, [])

    if kind == "ood_list_triple_concat_nil":
        # ∀ xs ys zs : List T, Eq _ (concat (concat xs ys) (cons c1 zs)) nil -> Eq _ xs nil
        elem_ty = rng.choice(["Nat", "Int", "Bool"])
        list_ty = f"(List {elem_ty})"
        nil_e = f"(nil {elem_ty})"
        c1 = _fmt_elem_lit(elem_ty, rng)
        goal = (
            f"GOAL ?0 : (pi {list_ty} (pi {list_ty} (pi {list_ty} "
            f"(-> (Eq _ (concat (concat ^2 ^1) (cons {c1} ^0)) {nil_e}) (Eq _ ^2 {nil_e})))))"
        )
        # 4 INTROs -> ?4 [$0..$3]; IND $0 generalizes $3 -> ?5 (base: refl), ?6 (step: $4:T, $5:List T, $6:IH, $7:Eq)
        # IND $7 closes concat (concat (cons $4 $5) $1) ... = nil in 1 step!
        gold = ["INTRO", "INTRO", "INTRO", "INTRO", "IND $0", "TRY ?5 := refl", "IND $7", "QED"]
        return TrackBProblemSpec(kind, kind, [goal], gold, [])

    if kind == "ood_prop_four_var_cases":
        # ∀ P Q R S, [perm] (Or P (Or Q R)) -> (P -> S) -> (Q -> S) -> (R -> S) -> S
        n_vars = rng.randint(4, 5)
        p_i, q_i, r_i, s_i = rng.sample(range(n_vars), 4)
        p, q, r, s = (f"^{n_vars - 1 - i}" for i in (p_i, q_i, r_i, s_i))
        tagged = [
            ("or", f"(Or {p} (Or {q} {r}))"),
            ("fp", f"(-> {p} {s})"),
            ("fq", f"(-> {q} {s})"),
            ("fr", f"(-> {r} {s})"),
        ]
        rng.shuffle(tagged)
        pos = {tag: n_vars + i for i, (tag, _) in enumerate(tagged)}
        goal = f"GOAL ?0 : {_wrap_pi_props(n_vars, _wrap_arrows([x for _, x in tagged], s))}"
        n_intros = n_vars + 4
        h0 = n_intros
        # IND $or -> ?(h0+1) [$n: P], ?(h0+2) [$n: Or Q R]
        # TRY ?(h0+1) := ($fp $n) -> moves to ?(h0+2)
        # IND $n -> ?(h0+3) [$(n+1): Q], ?(h0+4) [$(n+1): R]
        gold = ["INTRO"] * n_intros + [
            f"IND ${pos['or']}",
            f"TRY ?{h0 + 1} := (${pos['fp']} ${n_intros})",
            f"IND ${n_intros}",
            f"TRY ?{h0 + 3} := (${pos['fq']} ${n_intros + 1})",
            f"TRY ?{h0 + 4} := (${pos['fr']} ${n_intros + 1})",
            "QED",
        ]
        return TrackBProblemSpec(kind, kind, [goal], gold, [])

    # ood_reach_three_branch_inv: 3-branch guarded Int machine
    d = rng.randint(1, 15)
    bound = rng.randint(-20, 20)
    r1 = bound + rng.randint(0, 8)
    r2 = r1 + rng.randint(1, 10)
    s0 = r2 + rng.randint(1, 12)
    l0 = (
        f"LEARN L0 : (StepRel Int) := "
        f"(lam Int (lam Int (Or (Eq _ ^0 (add ^1 {fmt_int(d)})) "
        f"(Or (Eq _ ^0 {fmt_int(r1)}) (Eq _ ^0 {fmt_int(r2)})))))"
    )
    inv_good = f"(lam Int (Le {fmt_int(bound)} ^0))"
    goal = f"GOAL ?0 : (Inv _ L0 {fmt_int(s0)} {inv_good})"
    gold = [
        "INTRO",
        "INTRO",
        f"TRY ?2 := ($1 {inv_good} ?3 ?4)",
        "TRY ?3 := decide",
        "CALL ?4 := O_SMT",
        "QED",
    ]
    return TrackBProblemSpec(kind, kind, [l0, goal], gold, [])


# ============================================================================
# Phase 6.3 v2 Families: `nat_comm_via_lemma` & `list_map_fold_rev`
# ============================================================================

