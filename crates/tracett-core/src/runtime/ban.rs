//! `BACK` compaction, `WIT` scoping/filtering, and `WitPolicy` recency pruning (Spec Section 4.4).

use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{CodeOpTail, ErrCode, SurfaceCode, SurfaceTerm, WitItem, WitVar, MAX_NBE_STEPS};
use crate::core_term::{CoreTerm, FType};
use crate::eval::{Binding, EvalCtx};
use crate::runtime::machine::{FailDiag, WitDiag, Z3Entry, ZoneEntry};
use crate::vocab::Token;

/// Policy controlling how `WIT [ ... ]` clauses are retained in `snapshot_tokens()`.
/// - `All` (default): preserve every `WIT` clause verbatim (v11 spec default).
/// - `Latest(k)`: keep `WIT` only on the latest `k` `WIT`-bearing entries across Zone 2 & Zone 3,
///   stripping stale `WIT`s from older entries (Experiment 07 / 09 recommendation).
/// - `None`: strip `WIT` from all `BAN` and `FAIL` turns in the snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WitPolicy {
    #[default]
    All,
    Latest(usize),
    None,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BackAction {
    Slot,
    TryHole,
    CutAbort,
}

pub(crate) fn entry_has_wit(e: &ZoneEntry) -> bool {
    match e {
        ZoneEntry::Ban { ban_tokens } => ban_tokens.contains(&Token::Wit),
        ZoneEntry::Turn { reply_tokens, .. } => reply_tokens.contains(&Token::Wit),
    }
}

pub(crate) fn should_strip_wit(
    policy: WitPolicy,
    has_wit: bool,
    wit_seen: &mut usize,
    total_wits: usize,
) -> bool {
    match policy {
        WitPolicy::All => false,
        WitPolicy::None => true,
        WitPolicy::Latest(k) => {
            if has_wit {
                let idx = *wit_seen;
                *wit_seen += 1;
                idx + k < total_wits
            } else {
                false
            }
        }
    }
}

pub(crate) fn append_zone_entry(e: &ZoneEntry, strip_wit: bool, out: &mut Vec<Token>) {
    match e {
        ZoneEntry::Turn { cmd_tokens, reply_tokens } => {
            out.extend_from_slice(cmd_tokens);
            out.push(Token::Newline);
            if strip_wit {
                extend_without_wit(reply_tokens, out);
            } else {
                out.extend_from_slice(reply_tokens);
            }
            out.push(Token::Newline);
        }
        ZoneEntry::Ban { ban_tokens } => {
            if strip_wit {
                extend_without_wit(ban_tokens, out);
            } else {
                out.extend_from_slice(ban_tokens);
            }
            out.push(Token::Newline);
        }
    }
}

pub(crate) fn extend_without_wit(tokens: &[Token], out: &mut Vec<Token>) {
    let mut i = 0;
    while i < tokens.len() {
        if tokens[i] == Token::Wit {
            i += 1;
            if i < tokens.len() && tokens[i] == Token::LBrack {
                let mut depth = 0usize;
                while i < tokens.len() {
                    if tokens[i] == Token::LBrack {
                        depth += 1;
                    } else if tokens[i] == Token::RBrack {
                        depth = depth.saturating_sub(1);
                        if depth == 0 {
                            i += 1;
                            break;
                        }
                    }
                    i += 1;
                }
            }
            continue;
        }
        out.push(tokens[i]);
        i += 1;
    }
}

pub(crate) fn select_winning_fail(suffix: &[Z3Entry]) -> Option<FailDiag> {
    let mut best_p1: Option<FailDiag> = None;
    let mut best_p2: Option<FailDiag> = None;
    let mut best_p3: Option<FailDiag> = None;
    for z in suffix {
        if let Some(ref f) = z.fail_diag {
            match f.err {
                ErrCode::Conf | ErrCode::Test => best_p1 = Some(f.clone()),
                ErrCode::Term => best_p3 = Some(f.clone()),
                _ => best_p2 = Some(f.clone()),
            }
        }
    }
    best_p1.or(best_p2).or(best_p3)
}

pub(crate) fn filter_wit(
    wd: &WitDiag,
    d_target: usize,
    target_hole: usize,
    action: BackAction,
    blame_slot: Option<&(usize, CoreTerm, Option<usize>)>,
    lemmas: &BTreeMap<usize, Binding>,
    slots: &BTreeMap<usize, Binding>,
    ctx: &[CoreTerm],
) -> Vec<WitItem> {
    // Check whether LocVar ^k items may be attached (Case (a) or Case (b), Spec Section 4.4)
    let allow_loc = match action {
        BackAction::TryHole => wd.src_hole == target_hole,
        BackAction::CutAbort => {
            if let Some((_, _, Some(ch))) = blame_slot {
                wd.src_hole == *ch
            } else {
                false
            }
        }
        BackAction::Slot => {
            if let Some((slot_id, slot_ty, cut_hole)) = blame_slot {
                if cut_hole.map_or(false, |ch| wd.src_hole == ch) {
                    true
                } else if wd.d_wit == d_target {
                    // Case (b): exact Code / curried function blame on @slot_id
                    let (mut goal_slots, mut goal_ctxs, mut goal_holes) =
                        (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
                    wd.src_goal.collect_refs(&mut goal_slots, &mut goal_ctxs, &mut goal_holes);
                    if !goal_slots.contains(slot_id) {
                        false
                    } else {
                        let mut ev = EvalCtx::new(lemmas, slots, ctx, MAX_NBE_STEPS);
                        if let Ok(ty_w) = ev.whnf(slot_ty) {
                            match ty_w {
                                CoreTerm::Code(a, _) => wd.peeled_pi_types == vec![a],
                                CoreTerm::Pi(_, _) => {
                                    // Uncurry non-dependent (-> A_1 ... (-> A_m B))
                                    let mut arg_tys = Vec::new();
                                    let mut cur = ty_w;
                                    while let CoreTerm::Pi(dom, cod) = cur {
                                        if cod.has_free_loc(0) {
                                            break;
                                        }
                                        if let Ok(dom_w) = ev.whnf(&dom) {
                                            if let Some(ft) = FType::from_core(&dom_w) {
                                                arg_tys.push(ft);
                                                cur = cod.unshift(1, 0);
                                                continue;
                                            }
                                        }
                                        break;
                                    }
                                    !arg_tys.is_empty() && wd.peeled_pi_types == arg_tys
                                }
                                _ => false,
                            }
                        } else {
                            false
                        }
                    }
                } else {
                    false
                }
            } else {
                false
            }
        }
    };

    let mut out = Vec::new();
    for item in &wd.wit {
        match item.var {
            WitVar::Ctx(j) if j < d_target => out.push(item.clone()),
            WitVar::Loc(_) if allow_loc => out.push(item.clone()),
            _ => {}
        }
    }
    out
}

/// Compact discarded scratch `@`-slots (inline if used once, wrap in core `let` if >= 2,
/// replace opaque slots/proofs with `_`) and convert to `SurfaceTerm` (Spec Section 4.4).
pub(crate) fn compact_to_surface(
    term: &CoreTerm,
    surviving_slots: &BTreeMap<usize, Binding>,
    discarded_slots: &[(usize, Binding)],
) -> SurfaceTerm {
    let mut cur = term.clone();
    let mut opaque_slots = BTreeSet::new();

    // Process discarded slots in reverse chronological order so topological dependencies resolve cleanly
    for (slot_id, binding) in discarded_slots.iter().rev() {
        if surviving_slots.contains_key(slot_id) {
            continue;
        }
        let uses = cur.count_slot_uses(*slot_id);
        if uses == 0 {
            continue;
        }
        match &binding.def {
            None => {
                opaque_slots.insert(*slot_id);
            }
            Some(def) => {
                if uses == 1 {
                    cur = cur.subst_slot(*slot_id, def);
                } else {
                    let body = cur.shift(1, 0).subst_slot(*slot_id, &CoreTerm::Loc(0));
                    cur = CoreTerm::Let(
                        Box::new(binding.ty.clone()),
                        Box::new(def.clone()),
                        Box::new(body),
                    );
                }
            }
        }
    }
    let mut surf = cur.to_surface();
    if !opaque_slots.is_empty() {
        replace_opaque_slots_surface(&mut surf, &opaque_slots);
    }
    surf
}

fn replace_opaque_slots_surface(t: &mut SurfaceTerm, opaque: &BTreeSet<usize>) {
    match t {
        SurfaceTerm::Slot(s) if opaque.contains(s) => *t = SurfaceTerm::Wildcard,
        SurfaceTerm::Zext(_, x)
        | SurfaceTerm::Sext(_, x)
        | SurfaceTerm::Extract(_, _, x)
        | SurfaceTerm::Nil(x)
        | SurfaceTerm::Fst(x)
        | SurfaceTerm::Snd(x)
        | SurfaceTerm::Inl(x)
        | SurfaceTerm::Inr(x)
        | SurfaceTerm::Dne(x) => replace_opaque_slots_surface(x, opaque),
        SurfaceTerm::Lam(a, b)
        | SurfaceTerm::Pi(a, b)
        | SurfaceTerm::Arrow(a, b)
        | SurfaceTerm::Sig(a, b)
        | SurfaceTerm::Ex(a, b)
        | SurfaceTerm::Pair(a, b)
        | SurfaceTerm::Absurd(a, b) => {
            replace_opaque_slots_surface(a, opaque);
            replace_opaque_slots_surface(b, opaque);
        }
        SurfaceTerm::Let(a, b, c)
        | SurfaceTerm::Ite(a, b, c)
        | SurfaceTerm::Eq(a, b, c)
        | SurfaceTerm::Subst(a, b, c) => {
            replace_opaque_slots_surface(a, opaque);
            replace_opaque_slots_surface(b, opaque);
            replace_opaque_slots_surface(c, opaque);
        }
        SurfaceTerm::Elim { motive, scrutinee, cases } => {
            replace_opaque_slots_surface(motive, opaque);
            replace_opaque_slots_surface(scrutinee, opaque);
            for c in cases {
                replace_opaque_slots_surface(c, opaque);
            }
        }
        SurfaceTerm::App(f, args) => {
            replace_opaque_slots_surface(f, opaque);
            for a in args {
                replace_opaque_slots_surface(a, opaque);
            }
        }
        SurfaceTerm::Code(c) => replace_opaque_slots_code(c, opaque),
        _ => {}
    }
}

fn replace_opaque_slots_code(c: &mut SurfaceCode, opaque: &BTreeSet<usize>) {
    match c {
        SurfaceCode::Let(a, b) => {
            replace_opaque_slots_code(a, opaque);
            replace_opaque_slots_code(b, opaque);
        }
        SurfaceCode::Op(tail) => match tail {
            CodeOpTail::Zext(_, e) | CodeOpTail::Sext(_, e) | CodeOpTail::Extract(_, _, e) => {
                replace_opaque_slots_code(e, opaque);
            }
            CodeOpTail::Op(_, args) => {
                for a in args {
                    replace_opaque_slots_code(a, opaque);
                }
            }
        },
        SurfaceCode::App(f, e) => {
            replace_opaque_slots_surface(f, opaque);
            replace_opaque_slots_code(e, opaque);
        }
        _ => {}
    }
}
