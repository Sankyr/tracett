//! `O_FUZZ` counterexample fuzzer with flattened-`sig` equality-premise elimination,
//! boundary-weighted sampling, and exhaustive small-domain enumeration (Spec Section 5.5).

use crate::ast::*;
use crate::core_term::*;
use crate::eval::*;
use num_bigint::{BigInt, BigUint};
use num_traits::{One, Zero};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::collections::{BTreeMap, BTreeSet};

pub const FUZZ_M_MAX: usize = 2_048;
pub const FUZZ_M_MIN: usize = 16;

#[derive(Debug, Clone)]
pub enum FuzzOutcome {
    Passed,
    Counterexample {
        wit: Vec<WitItem>,
        peeled_pi_types: Vec<FType>,
    },
}

/// Scalar leaf identifier (either from a context `$j` or a peeled outer `pi` binder `x_i`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum VarOrigin {
    Ctx(usize),
    Pi(usize), // 0 = outermost peeled pi, m-1 = innermost
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct LeafId {
    origin: VarOrigin,
    leaf_idx: usize,
}

#[derive(Debug, Clone)]
struct LeafMeta {
    id: LeafId,
    ty: FType, // scalar FType only
}

/// Run `O_FUZZ` on an elaborated target `Prop` in the active hole context.
pub fn run_fuzz(
    target_prop: &CoreTerm,
    lemmas: &BTreeMap<usize, Binding>,
    slots: &BTreeMap<usize, Binding>,
    ctx_types: &[CoreTerm],
    seed: u64,
) -> Result<FuzzOutcome, ErrCode> {
    let mut ev = EvalCtx::new(lemmas, slots, ctx_types, MAX_NBE_STEPS);

    // 1. Expand transparent @-slots, L*, Eqv, Not, Iff at top level & compute transitive closure (S_vars, S_hyps)
    let unfolded_target = unfold_transparent(&mut ev, target_prop)?;

    let mut s_vars: BTreeSet<usize> = BTreeSet::new();
    let mut s_hyps: BTreeSet<usize> = BTreeSet::new();
    {
        let (mut sl, mut h) = (BTreeSet::new(), BTreeSet::new());
        unfolded_target.collect_refs(&mut sl, &mut s_vars, &mut h);
    }

    // Pre-unfold context types to check Prop hypotheses
    let mut ctx_unfolded: Vec<CoreTerm> = Vec::with_capacity(ctx_types.len());
    for ty in ctx_types {
        ctx_unfolded.push(unfold_transparent(&mut ev, ty)?);
    }

    // Fixed-point closure over context hypotheses
    loop {
        let prev_v = s_vars.len();
        let prev_h = s_hyps.len();
        for (i, cty) in ctx_unfolded.iter().enumerate() {
            if s_hyps.contains(&i) {
                continue;
            }
            if is_prop_core(cty) {
                let (mut sl, mut cs, mut h) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
                cty.collect_refs(&mut sl, &mut cs, &mut h);
                if cs.iter().any(|v| s_vars.contains(v)) {
                    s_hyps.insert(i);
                    for v in cs {
                        s_vars.insert(v);
                    }
                }
            }
        }
        if s_vars.len() == prev_v && s_hyps.len() == prev_h {
            break;
        }
    }

    // Check every $j in S_vars is FType (arity <= 64)
    let mut ctx_ftypes: BTreeMap<usize, FType> = BTreeMap::new();
    for &j in &s_vars {
        let cty = ctx_unfolded.get(j).ok_or(ErrCode::Type)?;
        if is_prop_core(cty) {
            // A Prop hypothesis shouldn't be in S_vars as a data variable
            continue;
        }
        let ft = FType::from_core(&ev.whnf(cty)?).ok_or(ErrCode::Unsup)?;
        ft.check_arity()?;
        ctx_ftypes.insert(j, ft);
    }

    // 2. Peel alternating outer canonical `pi` (FType), `->` Prop premises, and unused `->` FType
    let mut peeled_pi_types: Vec<FType> = Vec::new();
    let mut peeled_premises: Vec<CoreTerm> = Vec::new();
    let mut body = unfolded_target;

    loop {
        let bw = ev.whnf(&body)?;
        match bw {
            CoreTerm::Pi(dom, cod) => {
                let dom_w = ev.whnf(&dom)?;
                if cod.has_free_loc(0) {
                    // Dependent pi: must be FType (arity <= 64)
                    let ft = FType::from_core(&dom_w).ok_or(ErrCode::Unsup)?;
                    ft.check_arity()?;
                    let pi_idx = peeled_pi_types.len();
                    peeled_pi_types.push(ft);
                    // Replace Loc(0) with a synthetic Ctx slot (offset past real ctx_types.len())
                    let synth_ctx = ctx_types.len() + pi_idx;
                    body = cod.subst_loc_and_pop(&CoreTerm::Ctx(synth_ctx));
                } else {
                    let cod_u = cod.unshift(1, 0);
                    if is_prop_core(&dom_w) {
                        peeled_premises.push(dom_w);
                        body = cod_u;
                    } else {
                        // Unused non-dependent FType domain
                        let ft = FType::from_core(&dom_w).ok_or(ErrCode::Unsup)?;
                        ft.check_arity()?;
                        body = cod_u;
                    }
                }
            }
            other => {
                body = other;
                break;
            }
        }
    }

    // Validate body and premises are quantifier-free decidable over FType/EqType
    let mut all_premises: Vec<CoreTerm> = Vec::new();
    for &hi in &s_hyps {
        flatten_and_tree(&mut ev, &ctx_unfolded[hi], &mut all_premises)?;
    }
    for p in &peeled_premises {
        flatten_and_tree(&mut ev, p, &mut all_premises)?;
    }
    for p in &all_premises {
        validate_qf_prop(&mut ev, p)?;
    }
    validate_qf_prop(&mut ev, &body)?;

    // 3. Build leaf layout for all variables (ctx_ftypes + peeled_pi_types)
    // Map synthetic ctx ID -> (VarOrigin, FType)
    let mut var_layout: BTreeMap<usize, (VarOrigin, FType, Vec<LeafId>)> = BTreeMap::new();
    let mut all_leaves: Vec<LeafMeta> = Vec::new();
    let mut leaf_to_synth_ctx: BTreeMap<LeafId, usize> = BTreeMap::new();
    let mut next_leaf_synth = ctx_types.len() + peeled_pi_types.len() + 1;

    for (&j, ft) in &ctx_ftypes {
        let flat = ft.flatten();
        let mut ids = Vec::with_capacity(flat.len());
        for (li, scalar_ty) in flat.into_iter().enumerate() {
            let id = LeafId { origin: VarOrigin::Ctx(j), leaf_idx: li };
            all_leaves.push(LeafMeta { id, ty: scalar_ty });
            ids.push(id);
            leaf_to_synth_ctx.insert(id, next_leaf_synth);
            next_leaf_synth += 1;
        }
        var_layout.insert(j, (VarOrigin::Ctx(j), ft.clone(), ids));
    }
    for (pi_idx, ft) in peeled_pi_types.iter().enumerate() {
        let synth_id = ctx_types.len() + pi_idx;
        let flat = ft.flatten();
        let mut ids = Vec::with_capacity(flat.len());
        for (li, scalar_ty) in flat.into_iter().enumerate() {
            let id = LeafId { origin: VarOrigin::Pi(pi_idx), leaf_idx: li };
            all_leaves.push(LeafMeta { id, ty: scalar_ty });
            ids.push(id);
            leaf_to_synth_ctx.insert(id, next_leaf_synth);
            next_leaf_synth += 1;
        }
        var_layout.insert(synth_id, (VarOrigin::Pi(pi_idx), ft.clone(), ids));
    }

    // Substitute each sig variable with nested Pair of leaf Ctx vars, then normalize projections and split sig Eq!
    let mut var_pair_terms: BTreeMap<usize, CoreTerm> = BTreeMap::new();
    for (&cid, (_, ft, ids)) in &var_layout {
        let mut pos = 0;
        let pair_term = build_pair_term(ft, ids, &leaf_to_synth_ctx, &mut pos);
        var_pair_terms.insert(cid, pair_term);
    }

    let mut flat_premises: Vec<CoreTerm> = Vec::new();
    for p in &all_premises {
        let ps = subst_ctx_map(p, &var_pair_terms);
        let pn = ev.normalize(&ps)?;
        split_sig_eq_and_and(&mut ev, &pn, &mut flat_premises)?;
    }
    let body_flat = ev.normalize(&subst_ctx_map(&body, &var_pair_terms))?;

    // 4. Iteratively eliminate defining equality premises `Eq _ leaf_var expr`
    let leaf_synth_set: BTreeSet<usize> = leaf_to_synth_ctx.values().copied().collect();
    let mut eliminated: Vec<(usize, CoreTerm)> = Vec::new(); // (synth_leaf_id, expr) in dependency order
    let mut active_premises = flat_premises;
    let mut active_body = body_flat;

    loop {
        let mut found: Option<(usize, usize, CoreTerm)> = None;
        for (idx, p) in active_premises.iter().enumerate() {
            if let CoreTerm::Eq(_, lhs, rhs) = p {
                if let CoreTerm::Ctx(v) = lhs.as_ref() {
                    if leaf_synth_set.contains(v) && !term_mentions_ctx(rhs, *v) {
                        found = Some((idx, *v, (**rhs).clone()));
                        break;
                    }
                }
                if let CoreTerm::Ctx(v) = rhs.as_ref() {
                    if leaf_synth_set.contains(v) && !term_mentions_ctx(lhs, *v) {
                        found = Some((idx, *v, (**lhs).clone()));
                        break;
                    }
                }
            }
        }
        if let Some((idx, v, expr)) = found {
            active_premises.remove(idx);
            let mut single = BTreeMap::new();
            single.insert(v, expr.clone());
            for p in &mut active_premises {
                *p = ev.normalize(&subst_ctx_map(p, &single))?;
            }
            active_body = ev.normalize(&subst_ctx_map(&active_body, &single))?;
            eliminated.push((v, expr));
        } else {
            break;
        }
    }

    let eliminated_set: BTreeSet<usize> = eliminated.iter().map(|(v, _)| *v).collect();
    let remaining_leaves: Vec<(usize, FType)> = all_leaves
        .iter()
        .filter_map(|m| {
            let sid = leaf_to_synth_ctx[&m.id];
            if eliminated_set.contains(&sid) {
                None
            } else {
                Some((sid, m.ty.clone()))
            }
        })
        .collect();

    // 5. Decide exhaustive vs boundary-weighted + random sampling
    let exhaustive_card = compute_finite_cardinality(&remaining_leaves, FUZZ_M_MAX);
    let mut valid_count = 0usize;

    if let Some(_card) = exhaustive_card {
        // Exhaustive enumeration over all remaining leaves
        let domains: Vec<Vec<FVal>> = remaining_leaves
            .iter()
            .map(|(_, ty)| exhaustive_domain(ty))
            .collect();
        let mut env = BTreeMap::new();
        let mut found_cex: Option<BTreeMap<usize, FVal>> = None;
        enumerate_cartesian(
            0,
            &remaining_leaves,
            &domains,
            &mut env,
            &mut ev,
            &mut valid_count,
            &mut found_cex,
            &|env, ev| eval_sample_status(env, ev, &eliminated, &active_premises, &active_body),
        )?;
        if let Some(cex_env) = found_cex_to_wit(
            found_cex,
            &ctx_ftypes,
            &peeled_pi_types,
            ctx_types.len(),
            &var_layout,
            &leaf_to_synth_ctx,
        ) {
            return Ok(FuzzOutcome::Counterexample {
                wit: cex_env,
                peeled_pi_types,
            });
        }
        if valid_count >= 1 {
            Ok(FuzzOutcome::Passed)
        } else {
            Err(ErrCode::Fuel)
        }
    } else {
        // Boundary-weighted + deterministic random sampling
        let mut rng = StdRng::seed_from_u64(seed);
        let boundary_pools: Vec<Vec<FVal>> = remaining_leaves
            .iter()
            .map(|(_, ty)| boundary_values(ty))
            .collect();

        let mut env = BTreeMap::new();
        // Phase A: diagonal & boundary sweep (guarantees single-var tests hit 0, 1, INT_MIN, -1, INT_MAX first!)
        let max_pool = boundary_pools.iter().map(|p| p.len()).max().unwrap_or(0);
        let mut attempts = 0usize;

        for b_idx in 0..max_pool {
            if attempts >= FUZZ_M_MAX {
                break;
            }
            attempts += 1;
            env.clear();
            for (li, (sid, _)) in remaining_leaves.iter().enumerate() {
                let pool = &boundary_pools[li];
                let val = pool[b_idx % pool.len()].clone();
                env.insert(*sid, val);
            }
            match eval_sample_status(&env, &mut ev, &eliminated, &active_premises, &active_body)? {
                SampleStatus::Skipped => {}
                SampleStatus::Passed => valid_count += 1,
                SampleStatus::Failed(full_env) => {
                    let wit = build_wit(
                        &ctx_ftypes,
                        &peeled_pi_types,
                        ctx_types.len(),
                        &var_layout,
                        &leaf_to_synth_ctx,
                        &full_env,
                    );
                    return Ok(FuzzOutcome::Counterexample { wit, peeled_pi_types });
                }
            }
        }

        // Phase B: mix of boundary combinations and random samples up to FUZZ_M_MAX
        while attempts < FUZZ_M_MAX {
            attempts += 1;
            env.clear();
            for (li, (sid, ty)) in remaining_leaves.iter().enumerate() {
                let val = if rng.gen_bool(0.35) {
                    let pool = &boundary_pools[li];
                    pool[rng.gen_range(0..pool.len())].clone()
                } else {
                    random_fval(ty, &mut rng)
                };
                env.insert(*sid, val);
            }
            match eval_sample_status(&env, &mut ev, &eliminated, &active_premises, &active_body)? {
                SampleStatus::Skipped => {}
                SampleStatus::Passed => valid_count += 1,
                SampleStatus::Failed(full_env) => {
                    let wit = build_wit(
                        &ctx_ftypes,
                        &peeled_pi_types,
                        ctx_types.len(),
                        &var_layout,
                        &leaf_to_synth_ctx,
                        &full_env,
                    );
                    return Ok(FuzzOutcome::Counterexample { wit, peeled_pi_types });
                }
            }
        }

        if valid_count >= FUZZ_M_MIN {
            Ok(FuzzOutcome::Passed)
        } else {
            Err(ErrCode::Fuel)
        }
    }
}

enum SampleStatus {
    Skipped,
    Passed,
    Failed(BTreeMap<usize, FVal>),
}

fn eval_sample_status(
    assignment: &BTreeMap<usize, FVal>,
    ev: &mut EvalCtx<'_>,
    eliminated: &[(usize, CoreTerm)],
    active_premises: &[CoreTerm],
    active_body: &CoreTerm,
) -> Result<SampleStatus, ErrCode> {
    let mut full_env = assignment.clone();
    for (v, expr) in eliminated.iter().rev() {
        let val = eval_term_with_env(ev, expr, &full_env)?;
        full_env.insert(*v, val);
    }
    for p in active_premises {
        if !eval_prop_with_env(ev, p, &full_env)? {
            return Ok(SampleStatus::Skipped);
        }
    }
    if eval_prop_with_env(ev, active_body, &full_env)? {
        Ok(SampleStatus::Passed)
    } else {
        Ok(SampleStatus::Failed(full_env))
    }
}

fn enumerate_cartesian<F>(
    idx: usize,
    leaves: &[(usize, FType)],
    domains: &[Vec<FVal>],
    env: &mut BTreeMap<usize, FVal>,
    ev: &mut EvalCtx<'_>,
    valid_count: &mut usize,
    found_cex: &mut Option<BTreeMap<usize, FVal>>,
    eval_fn: &F,
) -> Result<(), ErrCode>
where
    F: Fn(&BTreeMap<usize, FVal>, &mut EvalCtx<'_>) -> Result<SampleStatus, ErrCode>,
{
    if found_cex.is_some() {
        return Ok(());
    }
    if idx == leaves.len() {
        match eval_fn(env, ev)? {
            SampleStatus::Skipped => {}
            SampleStatus::Passed => *valid_count += 1,
            SampleStatus::Failed(full_env) => *found_cex = Some(full_env),
        }
        return Ok(());
    }
    let sid = leaves[idx].0;
    for v in &domains[idx] {
        env.insert(sid, v.clone());
        enumerate_cartesian(idx + 1, leaves, domains, env, ev, valid_count, found_cex, eval_fn)?;
        if found_cex.is_some() {
            return Ok(());
        }
    }
    Ok(())
}

fn found_cex_to_wit(
    found: Option<BTreeMap<usize, FVal>>,
    ctx_ftypes: &BTreeMap<usize, FType>,
    peeled_pi_types: &[FType],
    ctx_len: usize,
    var_layout: &BTreeMap<usize, (VarOrigin, FType, Vec<LeafId>)>,
    leaf_to_synth_ctx: &BTreeMap<LeafId, usize>,
) -> Option<Vec<WitItem>> {
    found.map(|full_env| {
        build_wit(ctx_ftypes, peeled_pi_types, ctx_len, var_layout, leaf_to_synth_ctx, &full_env)
    })
}

fn build_wit(
    ctx_ftypes: &BTreeMap<usize, FType>,
    peeled_pi_types: &[FType],
    ctx_len: usize,
    var_layout: &BTreeMap<usize, (VarOrigin, FType, Vec<LeafId>)>,
    leaf_to_synth_ctx: &BTreeMap<LeafId, usize>,
    full_env: &BTreeMap<usize, FVal>,
) -> Vec<WitItem> {
    let mut wit = Vec::new();
    for (&j, ft) in ctx_ftypes {
        let ids = &var_layout[&j].2;
        let mut pos = 0;
        let val = reconstruct_fval(ft, ids, leaf_to_synth_ctx, full_env, &mut pos);
        wit.push(WitItem {
            var: WitVar::Ctx(j),
            val: val.to_surface(),
        });
    }
    let m = peeled_pi_types.len();
    for (pi_idx, ft) in peeled_pi_types.iter().enumerate() {
        let synth_id = ctx_len + pi_idx;
        let ids = &var_layout[&synth_id].2;
        let mut pos = 0;
        let val = reconstruct_fval(ft, ids, leaf_to_synth_ctx, full_env, &mut pos);
        let loc_idx = m - 1 - pi_idx;
        wit.push(WitItem {
            var: WitVar::Loc(loc_idx),
            val: val.to_surface(),
        });
    }
    wit
}

fn build_pair_term(
    ft: &FType,
    ids: &[LeafId],
    leaf_to_synth: &BTreeMap<LeafId, usize>,
    pos: &mut usize,
) -> CoreTerm {
    match ft {
        FType::Sig(a, b) => {
            let ca = build_pair_term(a, ids, leaf_to_synth, pos);
            let cb = build_pair_term(b, ids, leaf_to_synth, pos);
            CoreTerm::Pair(Box::new(ca), Box::new(cb))
        }
        _ => {
            let id = ids[*pos];
            *pos += 1;
            CoreTerm::Ctx(leaf_to_synth[&id])
        }
    }
}

fn reconstruct_fval(
    ft: &FType,
    ids: &[LeafId],
    leaf_to_synth: &BTreeMap<LeafId, usize>,
    env: &BTreeMap<usize, FVal>,
    pos: &mut usize,
) -> FVal {
    match ft {
        FType::Sig(a, b) => {
            let va = reconstruct_fval(a, ids, leaf_to_synth, env, pos);
            let vb = reconstruct_fval(b, ids, leaf_to_synth, env, pos);
            FVal::Pair(Box::new(va), Box::new(vb))
        }
        _ => {
            let id = ids[*pos];
            *pos += 1;
            env[&leaf_to_synth[&id]].clone()
        }
    }
}

fn compute_finite_cardinality(leaves: &[(usize, FType)], cap: usize) -> Option<usize> {
    let mut total = 1usize;
    for (_, ty) in leaves {
        let c = match ty {
            FType::Bool => 2usize,
            FType::Bv(w) if *w <= 11 => 1usize << (*w as usize),
            _ => return None,
        };
        total = total.checked_mul(c)?;
        if total > cap {
            return None;
        }
    }
    Some(total)
}

fn exhaustive_domain(ty: &FType) -> Vec<FVal> {
    match ty {
        FType::Bool => vec![FVal::Bool(false), FVal::Bool(true)],
        FType::Bv(w) => {
            let n = 1usize << (*w as usize);
            (0..n).map(|i| FVal::Bv(*w, BigUint::from(i))).collect()
        }
        _ => unreachable!(),
    }
}

fn boundary_values(ty: &FType) -> Vec<FVal> {
    match ty {
        FType::Bool => vec![FVal::Bool(false), FVal::Bool(true)],
        FType::Nat => [0u64, 1, 2, 3, 4, 7, 8, 15, 16, 31, 32, 63, 64, 127, 128, 255]
            .into_iter()
            .map(|n| FVal::Nat(BigUint::from(n)))
            .collect(),
        FType::Int => [0i64, 1, -1, 2, -2, 3, -3, 7, -8, 15, -16, 127, -128, 255, -256]
            .into_iter()
            .map(|n| FVal::Int(BigInt::from(n)))
            .collect(),
        FType::Bv(w) => {
            let mask = bv_mask(*w);
            let msb = BigUint::one() << ((*w - 1) as usize);
            let mut vals = Vec::new();
            let candidates = [
                BigUint::zero(),
                BigUint::one() & &mask,
                msb.clone(),                             // INT_MIN (0x80000000 for BV32!)
                mask.clone(),                            // -1 (all 1s)
                (&msb - BigUint::one()) & &mask,         // INT_MAX (0x7FFFFFFF for BV32)
                BigUint::from(2u32) & &mask,
                (&mask - BigUint::one()) & &mask,        // -2
                BigUint::from(*w - 1) & &mask,
                BigUint::from(*w) & &mask,
                (&msb + BigUint::one()) & &mask,         // INT_MIN + 1
            ];
            for c in candidates {
                if !vals.contains(&c) {
                    vals.push(c);
                }
            }
            vals.into_iter().map(|v| FVal::Bv(*w, v)).collect()
        }
        FType::Sig(_, _) => unreachable!(),
    }
}

fn random_fval(ty: &FType, rng: &mut StdRng) -> FVal {
    match ty {
        FType::Bool => FVal::Bool(rng.gen_bool(0.5)),
        FType::Nat => FVal::Nat(BigUint::from(rng.gen_range(0u64..1024))),
        FType::Int => FVal::Int(BigInt::from(rng.gen_range(-512i64..512))),
        FType::Bv(w) => {
            let n_bytes = ((*w as usize) + 7) / 8;
            let mut bytes = vec![0u8; n_bytes];
            rng.fill(&mut bytes[..]);
            let v = BigUint::from_bytes_le(&bytes) & bv_mask(*w);
            FVal::Bv(*w, v)
        }
        FType::Sig(_, _) => unreachable!(),
    }
}

fn is_prop_core(t: &CoreTerm) -> bool {
    match t {
        CoreTerm::Bot
        | CoreTerm::Top
        | CoreTerm::And(_, _)
        | CoreTerm::Or(_, _)
        | CoreTerm::Not(_)
        | CoreTerm::Iff(_, _)
        | CoreTerm::Eq(_, _, _)
        | CoreTerm::Eqv(_, _, _, _)
        | CoreTerm::CmpProp(_, _, _, _)
        | CoreTerm::Ex(_, _) => true,
        CoreTerm::Pi(_, cod) | CoreTerm::Let(_, _, cod) => is_prop_core(cod),
        CoreTerm::Ite(_, th, _) => is_prop_core(th),
        _ => false,
    }
}

fn unfold_transparent(ev: &mut EvalCtx<'_>, t: &CoreTerm) -> Result<CoreTerm, ErrCode> {
    let w = ev.whnf(t)?;
    ev.tick()?;
    match w {
        CoreTerm::Pi(a, b) => Ok(CoreTerm::Pi(
            Box::new(unfold_transparent(ev, &a)?),
            Box::new(unfold_transparent(ev, &b)?),
        )),
        CoreTerm::And(a, b) => Ok(CoreTerm::And(
            Box::new(unfold_transparent(ev, &a)?),
            Box::new(unfold_transparent(ev, &b)?),
        )),
        CoreTerm::Or(a, b) => Ok(CoreTerm::Or(
            Box::new(unfold_transparent(ev, &a)?),
            Box::new(unfold_transparent(ev, &b)?),
        )),
        CoreTerm::Eq(ty, x, y) => Ok(CoreTerm::Eq(
            Box::new(unfold_transparent(ev, &ty)?),
            Box::new(unfold_transparent(ev, &x)?),
            Box::new(unfold_transparent(ev, &y)?),
        )),
        CoreTerm::CmpProp(op, c, x, y) => Ok(CoreTerm::CmpProp(
            op,
            c,
            Box::new(unfold_transparent(ev, &x)?),
            Box::new(unfold_transparent(ev, &y)?),
        )),
        CoreTerm::Pair(a, b) => Ok(CoreTerm::Pair(
            Box::new(unfold_transparent(ev, &a)?),
            Box::new(unfold_transparent(ev, &b)?),
        )),
        CoreTerm::Fst(a) => Ok(CoreTerm::Fst(Box::new(unfold_transparent(ev, &a)?))),
        CoreTerm::Snd(a) => Ok(CoreTerm::Snd(Box::new(unfold_transparent(ev, &a)?))),
        CoreTerm::Ite(c, th, el) => Ok(CoreTerm::Ite(
            Box::new(unfold_transparent(ev, &c)?),
            Box::new(unfold_transparent(ev, &th)?),
            Box::new(unfold_transparent(ev, &el)?),
        )),
        CoreTerm::BinOp(op, c, x, y) => Ok(CoreTerm::BinOp(
            op,
            c,
            Box::new(unfold_transparent(ev, &x)?),
            Box::new(unfold_transparent(ev, &y)?),
        )),
        CoreTerm::Eqb(ty, x, y) => Ok(CoreTerm::Eqb(
            Box::new(unfold_transparent(ev, &ty)?),
            Box::new(unfold_transparent(ev, &x)?),
            Box::new(unfold_transparent(ev, &y)?),
        )),
        CoreTerm::Bnot(c, x) => Ok(CoreTerm::Bnot(c, Box::new(unfold_transparent(ev, &x)?))),
        CoreTerm::Zext(wi, wo, x) => Ok(CoreTerm::Zext(wi, wo, Box::new(unfold_transparent(ev, &x)?))),
        CoreTerm::Sext(wi, wo, x) => Ok(CoreTerm::Sext(wi, wo, Box::new(unfold_transparent(ev, &x)?))),
        CoreTerm::Extract(wi, hi, lo, x) => {
            Ok(CoreTerm::Extract(wi, hi, lo, Box::new(unfold_transparent(ev, &x)?)))
        }
        CoreTerm::BvConcat(w1, w2, x, y) => Ok(CoreTerm::BvConcat(
            w1,
            w2,
            Box::new(unfold_transparent(ev, &x)?),
            Box::new(unfold_transparent(ev, &y)?),
        )),
        CoreTerm::Run(ta, tb, c, Some(x)) => {
            let cn = unfold_transparent(ev, &c)?;
            let xn = unfold_transparent(ev, &x)?;
            ev.whnf(&CoreTerm::Run(ta, tb, Box::new(cn), Some(Box::new(xn))))
        }
        CoreTerm::Cost(ta, tb, c) => {
            let cn = unfold_transparent(ev, &c)?;
            ev.whnf(&CoreTerm::Cost(ta, tb, Box::new(cn)))
        }
        CoreTerm::App(f, a) => {
            let fn_ = unfold_transparent(ev, &f)?;
            let an = unfold_transparent(ev, &a)?;
            ev.whnf(&CoreTerm::App(Box::new(fn_), Box::new(an)))
        }
        other => Ok(other),
    }
}

fn flatten_and_tree(ev: &mut EvalCtx<'_>, p: &CoreTerm, out: &mut Vec<CoreTerm>) -> Result<(), ErrCode> {
    let w = ev.whnf(p)?;
    match w {
        CoreTerm::And(a, b) => {
            flatten_and_tree(ev, &a, out)?;
            flatten_and_tree(ev, &b, out)?;
        }
        CoreTerm::Top => {}
        other => out.push(other),
    }
    Ok(())
}

fn split_sig_eq_and_and(ev: &mut EvalCtx<'_>, p: &CoreTerm, out: &mut Vec<CoreTerm>) -> Result<(), ErrCode> {
    match p {
        CoreTerm::And(a, b) => {
            split_sig_eq_and_and(ev, a, out)?;
            split_sig_eq_and_and(ev, b, out)?;
        }
        CoreTerm::Top => {}
        CoreTerm::Eq(ty, lhs, rhs) => {
            let tw = ev.whnf(ty)?;
            if let Some(FType::Sig(ta, tb)) = FType::from_core(&tw) {
                let l1 = ev.normalize(&CoreTerm::Fst(lhs.clone()))?;
                let r1 = ev.normalize(&CoreTerm::Fst(rhs.clone()))?;
                let l2 = ev.normalize(&CoreTerm::Snd(lhs.clone()))?;
                let r2 = ev.normalize(&CoreTerm::Snd(rhs.clone()))?;
                let e1 = CoreTerm::Eq(Box::new(ta.to_core()), Box::new(l1), Box::new(r1));
                let e2 = CoreTerm::Eq(Box::new(tb.to_core()), Box::new(l2), Box::new(r2));
                split_sig_eq_and_and(ev, &e1, out)?;
                split_sig_eq_and_and(ev, &e2, out)?;
            } else {
                out.push(p.clone());
            }
        }
        other => out.push(other.clone()),
    }
    Ok(())
}

fn validate_qf_prop(ev: &mut EvalCtx<'_>, p: &CoreTerm) -> Result<(), ErrCode> {
    let w = ev.whnf(p)?;
    match w {
        CoreTerm::Top | CoreTerm::Bot => Ok(()),
        CoreTerm::And(a, b) | CoreTerm::Or(a, b) | CoreTerm::Iff(a, b) => {
            validate_qf_prop(ev, &a)?;
            validate_qf_prop(ev, &b)
        }
        CoreTerm::Not(a) => validate_qf_prop(ev, &a),
        CoreTerm::Pi(a, b) => {
            if b.has_free_loc(0) {
                return Err(ErrCode::Unsup);
            }
            validate_qf_prop(ev, &a)?;
            validate_qf_prop(ev, &b.unshift(1, 0))
        }
        CoreTerm::Ite(c, a, b) => {
            validate_qf_val(ev, &c)?;
            validate_qf_prop(ev, &a)?;
            validate_qf_prop(ev, &b)
        }
        CoreTerm::Eq(ty, x, y) => {
            if FType::from_core(&ev.whnf(&ty)?).is_none() {
                return Err(ErrCode::Unsup);
            }
            validate_qf_val(ev, &x)?;
            validate_qf_val(ev, &y)
        }
        CoreTerm::CmpProp(_, _, x, y) => {
            validate_qf_val(ev, &x)?;
            validate_qf_val(ev, &y)
        }
        _ => Err(ErrCode::Unsup),
    }
}

fn validate_qf_val(ev: &mut EvalCtx<'_>, t: &CoreTerm) -> Result<(), ErrCode> {
    match t {
        CoreTerm::BoolLit(_)
        | CoreTerm::NatLit(_)
        | CoreTerm::IntLit(_)
        | CoreTerm::BvLit(_, _)
        | CoreTerm::Ctx(_) => Ok(()),
        CoreTerm::Succ(a)
        | CoreTerm::Ipos(a)
        | CoreTerm::Ineg(a)
        | CoreTerm::Fst(a)
        | CoreTerm::Snd(a)
        | CoreTerm::Bnot(_, a)
        | CoreTerm::Zext(_, _, a)
        | CoreTerm::Sext(_, _, a)
        | CoreTerm::Extract(_, _, _, a) => validate_qf_val(ev, a),
        CoreTerm::Pair(a, b)
        | CoreTerm::BinOp(_, _, a, b)
        | CoreTerm::Eqb(_, a, b)
        | CoreTerm::BvConcat(_, _, a, b) => {
            validate_qf_val(ev, a)?;
            validate_qf_val(ev, b)
        }
        CoreTerm::Ite(c, a, b) => {
            validate_qf_val(ev, c)?;
            validate_qf_val(ev, a)?;
            validate_qf_val(ev, b)
        }
        CoreTerm::Let(_, def, body) => {
            let unrolled = body.subst_loc_and_pop(def);
            validate_qf_val(ev, &unrolled)
        }
        _ => Err(ErrCode::Unsup),
    }
}

fn subst_ctx_map(t: &CoreTerm, map: &BTreeMap<usize, CoreTerm>) -> CoreTerm {
    match t {
        CoreTerm::Ctx(c) => map.get(c).cloned().unwrap_or(CoreTerm::Ctx(*c)),
        CoreTerm::Pi(a, b) => CoreTerm::Pi(
            Box::new(subst_ctx_map(a, map)),
            Box::new(subst_ctx_map(b, map)),
        ),
        CoreTerm::And(a, b) => CoreTerm::And(Box::new(subst_ctx_map(a, map)), Box::new(subst_ctx_map(b, map))),
        CoreTerm::Or(a, b) => CoreTerm::Or(Box::new(subst_ctx_map(a, map)), Box::new(subst_ctx_map(b, map))),
        CoreTerm::Not(a) => CoreTerm::Not(Box::new(subst_ctx_map(a, map))),
        CoreTerm::Iff(a, b) => CoreTerm::Iff(Box::new(subst_ctx_map(a, map)), Box::new(subst_ctx_map(b, map))),
        CoreTerm::Eq(ty, x, y) => CoreTerm::Eq(
            Box::new(subst_ctx_map(ty, map)),
            Box::new(subst_ctx_map(x, map)),
            Box::new(subst_ctx_map(y, map)),
        ),
        CoreTerm::CmpProp(op, c, x, y) => CoreTerm::CmpProp(
            *op,
            *c,
            Box::new(subst_ctx_map(x, map)),
            Box::new(subst_ctx_map(y, map)),
        ),
        CoreTerm::Succ(a) => CoreTerm::Succ(Box::new(subst_ctx_map(a, map))),
        CoreTerm::Ipos(a) => CoreTerm::Ipos(Box::new(subst_ctx_map(a, map))),
        CoreTerm::Ineg(a) => CoreTerm::Ineg(Box::new(subst_ctx_map(a, map))),
        CoreTerm::Pair(a, b) => CoreTerm::Pair(Box::new(subst_ctx_map(a, map)), Box::new(subst_ctx_map(b, map))),
        CoreTerm::Fst(a) => CoreTerm::Fst(Box::new(subst_ctx_map(a, map))),
        CoreTerm::Snd(a) => CoreTerm::Snd(Box::new(subst_ctx_map(a, map))),
        CoreTerm::Ite(c, th, el) => CoreTerm::Ite(
            Box::new(subst_ctx_map(c, map)),
            Box::new(subst_ctx_map(th, map)),
            Box::new(subst_ctx_map(el, map)),
        ),
        CoreTerm::Let(ty, d, b) => CoreTerm::Let(
            Box::new(subst_ctx_map(ty, map)),
            Box::new(subst_ctx_map(d, map)),
            Box::new(subst_ctx_map(b, map)),
        ),
        CoreTerm::BinOp(op, c, x, y) => CoreTerm::BinOp(
            *op,
            *c,
            Box::new(subst_ctx_map(x, map)),
            Box::new(subst_ctx_map(y, map)),
        ),
        CoreTerm::Eqb(ty, x, y) => CoreTerm::Eqb(
            Box::new(subst_ctx_map(ty, map)),
            Box::new(subst_ctx_map(x, map)),
            Box::new(subst_ctx_map(y, map)),
        ),
        CoreTerm::Bnot(c, x) => CoreTerm::Bnot(*c, Box::new(subst_ctx_map(x, map))),
        CoreTerm::Zext(wi, wo, x) => CoreTerm::Zext(*wi, *wo, Box::new(subst_ctx_map(x, map))),
        CoreTerm::Sext(wi, wo, x) => CoreTerm::Sext(*wi, *wo, Box::new(subst_ctx_map(x, map))),
        CoreTerm::Extract(wi, hi, lo, x) => CoreTerm::Extract(*wi, *hi, *lo, Box::new(subst_ctx_map(x, map))),
        CoreTerm::BvConcat(w1, w2, x, y) => CoreTerm::BvConcat(
            *w1,
            *w2,
            Box::new(subst_ctx_map(x, map)),
            Box::new(subst_ctx_map(y, map)),
        ),
        other => other.clone(),
    }
}

fn term_mentions_ctx(t: &CoreTerm, target: usize) -> bool {
    let (mut sl, mut cs, mut h) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
    t.collect_refs(&mut sl, &mut cs, &mut h);
    cs.contains(&target)
}

fn eval_prop_with_env(
    ev: &mut EvalCtx<'_>,
    p: &CoreTerm,
    env: &BTreeMap<usize, FVal>,
) -> Result<bool, ErrCode> {
    ev.tick()?;
    match p {
        CoreTerm::Top => Ok(true),
        CoreTerm::Bot => Ok(false),
        CoreTerm::And(a, b) => Ok(eval_prop_with_env(ev, a, env)? && eval_prop_with_env(ev, b, env)?),
        CoreTerm::Or(a, b) => Ok(eval_prop_with_env(ev, a, env)? || eval_prop_with_env(ev, b, env)?),
        CoreTerm::Not(a) => Ok(!eval_prop_with_env(ev, a, env)?),
        CoreTerm::Iff(a, b) => Ok(eval_prop_with_env(ev, a, env)? == eval_prop_with_env(ev, b, env)?),
        CoreTerm::Pi(a, b) if !b.has_free_loc(0) => {
            Ok(!eval_prop_with_env(ev, a, env)? || eval_prop_with_env(ev, &b.unshift(1, 0), env)?)
        }
        CoreTerm::Ite(c, a, b) => match eval_term_with_env(ev, c, env)? {
            FVal::Bool(true) => eval_prop_with_env(ev, a, env),
            FVal::Bool(false) => eval_prop_with_env(ev, b, env),
            _ => Err(ErrCode::Type),
        },
        CoreTerm::Eq(_, x, y) => {
            let vx = eval_term_with_env(ev, x, env)?;
            let vy = eval_term_with_env(ev, y, env)?;
            Ok(vx == vy)
        }
        CoreTerm::CmpProp(op, carrier, x, y) => {
            let vx = eval_term_with_env(ev, x, env)?;
            let vy = eval_term_with_env(ev, y, env)?;
            eval_cmp_prop_val(*op, *carrier, &vx, &vy)
        }
        _ => Err(ErrCode::Unsup),
    }
}

fn eval_term_with_env(
    ev: &mut EvalCtx<'_>,
    t: &CoreTerm,
    env: &BTreeMap<usize, FVal>,
) -> Result<FVal, ErrCode> {
    ev.tick()?;
    match t {
        CoreTerm::BoolLit(b) => Ok(FVal::Bool(*b)),
        CoreTerm::NatLit(n) => Ok(FVal::Nat(n.clone())),
        CoreTerm::IntLit(n) => Ok(FVal::Int(n.clone())),
        CoreTerm::BvLit(w, v) => Ok(FVal::Bv(*w, v.clone())),
        CoreTerm::Ctx(c) => env.get(c).cloned().ok_or(ErrCode::Unsup),
        CoreTerm::Succ(a) => match eval_term_with_env(ev, a, env)? {
            FVal::Nat(n) => {
                let r = n + BigUint::one();
                EvalCtx::check_nat_bits(&r)?;
                Ok(FVal::Nat(r))
            }
            _ => Err(ErrCode::Type),
        },
        CoreTerm::Ipos(a) => match eval_term_with_env(ev, a, env)? {
            FVal::Nat(n) => Ok(FVal::Int(BigInt::from(n))),
            _ => Err(ErrCode::Type),
        },
        CoreTerm::Ineg(a) => match eval_term_with_env(ev, a, env)? {
            FVal::Nat(n) => {
                let r = -(BigInt::from(n) + BigInt::one());
                EvalCtx::check_int_bits(&r)?;
                Ok(FVal::Int(r))
            }
            _ => Err(ErrCode::Type),
        },
        CoreTerm::Pair(a, b) => Ok(FVal::Pair(
            Box::new(eval_term_with_env(ev, a, env)?),
            Box::new(eval_term_with_env(ev, b, env)?),
        )),
        CoreTerm::Fst(a) => match eval_term_with_env(ev, a, env)? {
            FVal::Pair(x, _) => Ok(*x),
            _ => Err(ErrCode::Type),
        },
        CoreTerm::Snd(a) => match eval_term_with_env(ev, a, env)? {
            FVal::Pair(_, y) => Ok(*y),
            _ => Err(ErrCode::Type),
        },
        CoreTerm::Ite(c, a, b) => match eval_term_with_env(ev, c, env)? {
            FVal::Bool(true) => eval_term_with_env(ev, a, env),
            FVal::Bool(false) => eval_term_with_env(ev, b, env),
            _ => Err(ErrCode::Type),
        },
        CoreTerm::BinOp(op, carrier, a, b) => {
            let va = eval_term_with_env(ev, a, env)?;
            let vb = eval_term_with_env(ev, b, env)?;
            eval_binop_val(*op, *carrier, &va, &vb)
        }
        CoreTerm::Eqb(_, a, b) => {
            let va = eval_term_with_env(ev, a, env)?;
            let vb = eval_term_with_env(ev, b, env)?;
            Ok(FVal::Bool(va == vb))
        }
        CoreTerm::Bnot(c, a) => {
            let va = eval_term_with_env(ev, a, env)?;
            eval_bnot_val(*c, &va)
        }
        CoreTerm::Zext(wi, wo, a) => match eval_term_with_env(ev, a, env)? {
            FVal::Bv(_, v) => Ok(FVal::Bv(*wo, eval_zext_biguint(*wi, *wo, &v))),
            _ => Err(ErrCode::Type),
        },
        CoreTerm::Sext(wi, wo, a) => match eval_term_with_env(ev, a, env)? {
            FVal::Bv(_, v) => Ok(FVal::Bv(*wo, eval_sext_biguint(*wi, *wo, &v))),
            _ => Err(ErrCode::Type),
        },
        CoreTerm::Extract(_, hi, lo, a) => match eval_term_with_env(ev, a, env)? {
            FVal::Bv(_, v) => Ok(FVal::Bv(hi - lo + 1, eval_extract_biguint(*hi, *lo, &v))),
            _ => Err(ErrCode::Type),
        },
        CoreTerm::BvConcat(w1, w2, a, b) => {
            match (eval_term_with_env(ev, a, env)?, eval_term_with_env(ev, b, env)?) {
                (FVal::Bv(_, va), FVal::Bv(_, vb)) => {
                    Ok(FVal::Bv(w1 + w2, eval_concat_biguint(*w2, &va, &vb)))
                }
                _ => Err(ErrCode::Type),
            }
        }
        CoreTerm::Let(_, def, body) => {
            let unrolled = body.subst_loc_and_pop(def);
            eval_term_with_env(ev, &unrolled, env)
        }
        _ => Err(ErrCode::Unsup),
    }
}
