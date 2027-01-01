//! Track-B Lean 4 `MetaM` RPC command dispatch, hybrid `O_SMT`/`O_FUZZ` routing, and metadata sync.

use crate::ast::*;
use crate::backend::{BackendStepMeta, LeanGoalData};
use crate::check::*;
use crate::core_term::*;
use crate::eval::Binding;
use crate::fuzz::{run_fuzz, FuzzOutcome};
use crate::parser::Parser;
use crate::printer::{reply_tokens, term_tokens};
use crate::runtime::machine::{
    BanRhsCore, CommitInfo, CommitKind, HoleInfo, HoleStatus, SearchMachine, WitDiag, Z3Entry,
    ZoneEntry,
};
use crate::smt::{solve_smt, SmtOutcome};
use crate::vocab::{detokenize, tokenize, Token};
use std::collections::BTreeMap;

impl SearchMachine {
    /// Execute a command via the external Lean 4 `MetaM` backend while preserving
    /// TraceTT's unified 3-zone (`zone1`/`zone2`/`zone3`), `BACK`/`BAN`, and mask state.
    pub(super) fn step_cmd_lean(&mut self, cmd: Cmd, cmd_toks: Vec<Token>) -> Reply {
        if let Cmd::Call(tail) = cmd {
            return self.exec_lean_call(cmd_toks, tail);
        }

        let needs_commit_mark = matches!(
            &cmd,
            Cmd::Intro
                | Cmd::Ind { .. }
                | Cmd::Rw { .. }
                | Cmd::Unfold { .. }
                | Cmd::Try { .. }
                | Cmd::Step { .. }
        );

        let cur_focus = self.state.focus;
        if needs_commit_mark && cur_focus.is_none() {
            return self.push_fail(cmd_toks, ErrCode::Term, None);
        }

        let pre_state = self.state.clone();
        let mut saved_mark: Option<usize> = None;

        if needs_commit_mark {
            let mid = self.next_lean_mark;
            self.next_lean_mark += 1;
            let save_res = match self.lean_backend.as_mut() {
                Some(b) => b.save_mark(mid),
                None => Err("Lean backend not initialized".to_string()),
            };
            if save_res.is_err() {
                return self.push_fail(cmd_toks, ErrCode::Term, None);
            }
            saved_mark = Some(mid);
        }

        let cmd_str = detokenize(&cmd_toks);
        let step_res = match self.lean_backend.as_mut() {
            Some(b) => b.step_cmd_str(&cmd_str),
            None => Err("Lean backend not initialized".to_string()),
        };
        let step = match step_res {
            Ok(s) => s,
            Err(_) => return self.push_fail(cmd_toks, ErrCode::Term, None),
        };

        self.lean_tracked_axioms = step.meta.tracked_axioms;
        let reply = step.reply;

        match &reply {
            Reply::Fail { err, wit } => {
                let diag = if wit.is_empty() {
                    None
                } else {
                    Some(WitDiag {
                        wit: wit.clone(),
                        d_wit: self.active_ctx_len(),
                        src_hole: cur_focus.unwrap_or(usize::MAX),
                        src_goal: CoreTerm::Top,
                        peeled_pi_types: Vec::new(),
                    })
                };
                return self.push_fail(cmd_toks, *err, diag);
            }
            Reply::Res(_) => {
                let rep_toks = reply_tokens(&reply);
                self.history.push((cmd_toks.clone(), rep_toks.clone()));
                if self.state.goal_started {
                    self.zone3.push(Z3Entry {
                        entry: ZoneEntry::Turn { cmd_tokens: cmd_toks, reply_tokens: rep_toks },
                        commit: None,
                        fail_diag: None,
                    });
                }
                self.bump_non_mutating();
                return reply;
            }
            Reply::Ban { .. } => {
                // Lean server never emits BAN directly; BACK is handled locally.
                return self.push_fail(cmd_toks, ErrCode::Term, None);
            }
            Reply::Ok(_) => {}
        }

        let spawned_goals: Vec<GoalItem> = match &reply {
            Reply::Ok(gs) => gs.clone(),
            _ => Vec::new(),
        };
        let rep_toks = reply_tokens(&reply);
        self.history.push((cmd_toks.clone(), rep_toks.clone()));

        match cmd {
            Cmd::Learn { lemma, .. } => {
                self.lemmas.insert(
                    lemma,
                    Binding { ty: CoreTerm::Top, def: Some(CoreTerm::Top), locked: false },
                );
                let entry = ZoneEntry::Turn { cmd_tokens: cmd_toks, reply_tokens: rep_toks };
                if !self.state.goal_started {
                    self.zone1.push(entry);
                } else {
                    self.zone2.push(entry);
                    self.mid_branch_learn_epoch += 1;
                }
                self.bump_mutating();
            }
            Cmd::Goal { .. } => {
                self.state.goal_started = true;
                self.sync_lean_meta(&step.meta, cur_focus, &spawned_goals, false, None);
                self.zone1.push(ZoneEntry::Turn { cmd_tokens: cmd_toks, reply_tokens: rep_toks });
                self.bump_mutating();
            }
            Cmd::Qed => {
                self.state.focus = step.meta.focus;
                self.state.next_hole = step.meta.next_hole;
                self.state.qed_done = step.meta.succeeded;
                self.succeeded = step.meta.succeeded;
                self.terminated = step.meta.succeeded;
                self.zone3.push(Z3Entry {
                    entry: ZoneEntry::Turn { cmd_tokens: cmd_toks, reply_tokens: rep_toks },
                    commit: None,
                    fail_diag: None,
                });
                self.bump_mutating();
            }
            Cmd::Focus { .. } | Cmd::Eval { .. } => {
                self.sync_lean_meta(&step.meta, cur_focus, &spawned_goals, false, None);
                self.zone3.push(Z3Entry {
                    entry: ZoneEntry::Turn { cmd_tokens: cmd_toks, reply_tokens: rep_toks },
                    commit: None,
                    fail_diag: None,
                });
                self.bump_non_mutating();
            }
            other_mutating => {
                let cur_id = cur_focus.unwrap();
                let mut added_slot: Option<(usize, bool)> = None;
                let is_refinement = !matches!(other_mutating, Cmd::Step { .. });
                let kind = match other_mutating {
                    Cmd::Intro => CommitKind::TryRefinement {
                        hole: cur_id,
                        ban_rhs: BanRhsCore::Intro,
                    },
                    Cmd::Ind { ctx } => CommitKind::TryRefinement {
                        hole: cur_id,
                        ban_rhs: BanRhsCore::Ind(ctx),
                    },
                    Cmd::Rw { eq, occ } => CommitKind::TryRefinement {
                        hole: cur_id,
                        ban_rhs: BanRhsCore::Rw(eq, occ),
                    },
                    Cmd::Unfold { target, ctx } => CommitKind::TryRefinement {
                        hole: cur_id,
                        ban_rhs: BanRhsCore::Unfold(target, ctx),
                    },
                    Cmd::Try { hole, term } => CommitKind::TryRefinement {
                        hole,
                        ban_rhs: BanRhsCore::SurfaceTerm(term),
                    },
                    Cmd::Step { slot, ty, rhs } => {
                        let cut_hole = match rhs {
                            SurfaceTerm::Hole(h) => Some(h),
                            _ => None,
                        };
                        let is_cut = cut_hole.is_some();
                        added_slot = Some((slot, is_cut));
                        CommitKind::SlotStep {
                            owner_hole: cur_id,
                            slot,
                            ty: CoreTerm::Top,
                            rhs: None,
                            is_cut,
                            cut_hole,
                            is_opaque: false,
                            surface_ban: Some((ty, if is_cut { None } else { Some(rhs) })),
                        }
                    }
                    _ => unreachable!(),
                };
                self.sync_lean_meta(&step.meta, cur_focus, &spawned_goals, is_refinement, added_slot);
                self.zone3.push(Z3Entry {
                    entry: ZoneEntry::Turn { cmd_tokens: cmd_toks, reply_tokens: rep_toks },
                    commit: Some(CommitInfo {
                        pre_state,
                        lean_mark: saved_mark,
                        kind,
                    }),
                    fail_diag: None,
                });
                self.bump_mutating();
            }
        }

        reply
    }

    /// Hybrid Rust Z3 `O_SMT` / `O_FUZZ` bridge for `BackendKind::Lean`.
    /// Exports Lean's active hole context + lemmas + goal into Track-A `Checker`/`smt.rs`
    /// so Example 6.3 (`O_SMT`) and buggy-invariant counterexamples (`E_TEST WIT [...]`)
    /// share the exact 120K-fuzzed Z3 encoder and `E_CONF`/`E_TEST` guard.
    fn exec_lean_call(&mut self, cmd_toks: Vec<Token>, tail: CallTail) -> Reply {
        match tail {
            CallTail::SolveHole { hole, oracle } => {
                let Some(cur_id) = self.state.focus else {
                    return self.push_fail(cmd_toks, ErrCode::Term, None);
                };
                if hole != cur_id {
                    return self.push_fail(cmd_toks, ErrCode::Term, None);
                }
                if oracle != Oracle::Smt {
                    return self.push_fail(cmd_toks, ErrCode::Unsup, None);
                }
                let goal_data = match self.lean_backend.as_mut().map(|b| b.query_goal()) {
                    Some(Ok(d)) => d,
                    _ => return self.push_fail(cmd_toks, ErrCode::Term, None),
                };
                if !goal_data.is_prop {
                    return self.push_fail(cmd_toks, ErrCode::Type, None);
                }
                let (lemmas_map, ctx_core, goal_core) = match build_smt_env_from_lean(&goal_data) {
                    Ok(v) => v,
                    Err(e) => return self.push_fail(cmd_toks, e, None),
                };
                let empty_slots = BTreeMap::new();
                match solve_smt(&goal_core, &lemmas_map, &empty_slots, &ctx_core, self.config.smt_timeout_ms) {
                    Ok(SmtOutcome::Unsat) => {
                        let pre_state = self.state.clone();
                        let mid = self.next_lean_mark;
                        self.next_lean_mark += 1;
                        let save_ok = self.lean_backend.as_mut().map(|b| b.save_mark(mid));
                        if !matches!(save_ok, Some(Ok(()))) {
                            return self.push_fail(cmd_toks, ErrCode::Term, None);
                        }
                        let step = match self.lean_backend.as_mut().map(|b| b.accept_oracle(hole)) {
                            Some(Ok(s)) => s,
                            _ => return self.push_fail(cmd_toks, ErrCode::Term, None),
                        };
                        self.lean_tracked_axioms = step.meta.tracked_axioms;
                        let reply = step.reply;
                        let spawned_goals = match &reply {
                            Reply::Ok(gs) => gs.clone(),
                            _ => Vec::new(),
                        };
                        let rep_toks = reply_tokens(&reply);
                        self.history.push((cmd_toks.clone(), rep_toks.clone()));
                        self.sync_lean_meta(&step.meta, Some(cur_id), &spawned_goals, true, None);
                        self.zone3.push(Z3Entry {
                            entry: ZoneEntry::Turn { cmd_tokens: cmd_toks, reply_tokens: rep_toks },
                            commit: Some(CommitInfo {
                                pre_state,
                                lean_mark: Some(mid),
                                kind: CommitKind::TryRefinement {
                                    hole: cur_id,
                                    ban_rhs: BanRhsCore::OpaqueOracle,
                                },
                            }),
                            fail_diag: None,
                        });
                        self.bump_mutating();
                        reply
                    }
                    Ok(SmtOutcome::Refuted { wit, peeled_pi_types }) => {
                        let diag = if wit.is_empty() {
                            None
                        } else {
                            Some(WitDiag {
                                wit,
                                d_wit: ctx_core.len(),
                                src_hole: cur_id,
                                src_goal: goal_core,
                                peeled_pi_types,
                            })
                        };
                        self.push_fail(cmd_toks, ErrCode::Conf, diag)
                    }
                    Ok(SmtOutcome::Counterexample { wit, peeled_pi_types }) => {
                        let diag = Some(WitDiag {
                            wit,
                            d_wit: ctx_core.len(),
                            src_hole: cur_id,
                            src_goal: goal_core,
                            peeled_pi_types,
                        });
                        self.push_fail(cmd_toks, ErrCode::Test, diag)
                    }
                    Err(e) => self.push_fail(cmd_toks, e, None),
                }
            }
            CallTail::Bind { target: SlotOrLemma::Lemma(lem), oracle: Oracle::Smt, arg } => {
                if self.lemmas.contains_key(&lem) {
                    return self.push_fail(cmd_toks, ErrCode::Term, None);
                }
                let empty_slots = BTreeMap::new();
                let empty_lemmas = BTreeMap::new();
                let mut chk = Checker::new(&empty_lemmas, &empty_slots, Vec::new(), HolePolicy::Forbidden, true);
                let (cprop, sort) = match chk.check_is_type(&arg) {
                    Ok(v) => v,
                    Err(e) => return self.push_fail(cmd_toks, e, None),
                };
                if sort != Sort::Prop {
                    return self.push_fail(cmd_toks, ErrCode::Type, None);
                }
                match solve_smt(&cprop, &empty_lemmas, &empty_slots, &[], self.config.smt_timeout_ms) {
                    Ok(SmtOutcome::Unsat) => {
                        let prop_str = detokenize(&term_tokens(&arg));
                        let step = match self.lean_backend.as_mut().map(|b| b.accept_oracle_lemma(lem, &prop_str)) {
                            Some(Ok(s)) => s,
                            _ => return self.push_fail(cmd_toks, ErrCode::Term, None),
                        };
                        self.lean_tracked_axioms = step.meta.tracked_axioms;
                        if let Reply::Fail { err, .. } = step.reply {
                            return self.push_fail(cmd_toks, err, None);
                        }
                        self.lemmas.insert(lem, Binding { ty: cprop, def: None, locked: false });
                        let reply = Reply::Ok(Vec::new());
                        let rep_toks = reply_tokens(&reply);
                        self.history.push((cmd_toks.clone(), rep_toks.clone()));
                        let entry = ZoneEntry::Turn { cmd_tokens: cmd_toks, reply_tokens: rep_toks };
                        if !self.state.goal_started {
                            self.zone1.push(entry);
                        } else {
                            self.zone2.push(entry);
                            self.mid_branch_learn_epoch += 1;
                        }
                        self.bump_mutating();
                        reply
                    }
                    Ok(SmtOutcome::Refuted { wit, peeled_pi_types }) => {
                        let diag = if wit.is_empty() {
                            None
                        } else {
                            Some(WitDiag { wit, d_wit: 0, src_hole: usize::MAX, src_goal: cprop, peeled_pi_types })
                        };
                        self.push_fail(cmd_toks, ErrCode::Conf, diag)
                    }
                    Ok(SmtOutcome::Counterexample { wit, peeled_pi_types }) => {
                        let diag = Some(WitDiag { wit, d_wit: 0, src_hole: usize::MAX, src_goal: cprop, peeled_pi_types });
                        self.push_fail(cmd_toks, ErrCode::Test, diag)
                    }
                    Err(e) => self.push_fail(cmd_toks, e, None),
                }
            }
            CallTail::Discard { oracle: oracle @ (Oracle::Fuzz | Oracle::Smt), arg } => {
                let Some(cur_id) = self.state.focus else {
                    return self.push_fail(cmd_toks, ErrCode::Term, None);
                };
                let goal_data = match self.lean_backend.as_mut().map(|b| b.query_goal()) {
                    Some(Ok(d)) => d,
                    _ => return self.push_fail(cmd_toks, ErrCode::Term, None),
                };
                let (lemmas_map, ctx_core, goal_core) = match build_smt_env_from_lean(&goal_data) {
                    Ok(v) => v,
                    Err(e) => return self.push_fail(cmd_toks, e, None),
                };
                let empty_slots = BTreeMap::new();
                let target_prop = if let SurfaceTerm::Hole(h) = arg {
                    if h != cur_id {
                        return self.push_fail(cmd_toks, ErrCode::Term, None);
                    }
                    goal_core
                } else {
                    let mut chk = Checker::new(&lemmas_map, &empty_slots, ctx_core.clone(), HolePolicy::Forbidden, false);
                    match chk.check_is_type(&arg) {
                        Ok((cp, Sort::Prop)) => cp,
                        Ok(_) => return self.push_fail(cmd_toks, ErrCode::Type, None),
                        Err(e) => return self.push_fail(cmd_toks, e, None),
                    }
                };
                match oracle {
                    Oracle::Fuzz => match run_fuzz(&target_prop, &lemmas_map, &empty_slots, &ctx_core, self.config.fuzz_seed) {
                        Ok(FuzzOutcome::Passed) => {
                            let reply = Reply::Ok(Vec::new());
                            let rep_toks = reply_tokens(&reply);
                            self.history.push((cmd_toks.clone(), rep_toks.clone()));
                            self.zone3.push(Z3Entry {
                                entry: ZoneEntry::Turn { cmd_tokens: cmd_toks, reply_tokens: rep_toks },
                                commit: None,
                                fail_diag: None,
                            });
                            self.bump_non_mutating();
                            reply
                        }
                        Ok(FuzzOutcome::Counterexample { wit, peeled_pi_types }) => {
                            let diag = if wit.is_empty() {
                                None
                            } else {
                                Some(WitDiag { wit, d_wit: ctx_core.len(), src_hole: cur_id, src_goal: target_prop, peeled_pi_types })
                            };
                            self.push_fail(cmd_toks, ErrCode::Test, diag)
                        }
                        Err(e) => self.push_fail(cmd_toks, e, None),
                    },
                    Oracle::Smt => match solve_smt(&target_prop, &lemmas_map, &empty_slots, &ctx_core, self.config.smt_timeout_ms) {
                        Ok(SmtOutcome::Unsat) => {
                            let reply = Reply::Ok(Vec::new());
                            let rep_toks = reply_tokens(&reply);
                            self.history.push((cmd_toks.clone(), rep_toks.clone()));
                            self.zone3.push(Z3Entry {
                                entry: ZoneEntry::Turn { cmd_tokens: cmd_toks, reply_tokens: rep_toks },
                                commit: None,
                                fail_diag: None,
                            });
                            self.bump_non_mutating();
                            reply
                        }
                        Ok(SmtOutcome::Refuted { wit, peeled_pi_types }) => {
                            let diag = if wit.is_empty() {
                                None
                            } else {
                                Some(WitDiag { wit, d_wit: ctx_core.len(), src_hole: cur_id, src_goal: target_prop, peeled_pi_types })
                            };
                            self.push_fail(cmd_toks, ErrCode::Conf, diag)
                        }
                        Ok(SmtOutcome::Counterexample { wit, peeled_pi_types }) => {
                            let diag = Some(WitDiag { wit, d_wit: ctx_core.len(), src_hole: cur_id, src_goal: target_prop, peeled_pi_types });
                            self.push_fail(cmd_toks, ErrCode::Test, diag)
                        }
                        Err(e) => self.push_fail(cmd_toks, e, None),
                    },
                    _ => unreachable!(),
                }
            }
            _ => self.push_fail(cmd_toks, ErrCode::Unsup, None),
        }
    }

    fn sync_lean_meta(
        &mut self,
        meta: &BackendStepMeta,
        prev_focus: Option<usize>,
        spawned_goals: &[GoalItem],
        is_refinement: bool,
        added_slot: Option<(usize, bool)>,
    ) {
        let mut inherited_slots = prev_focus
            .and_then(|pf| self.state.holes.get(&pf).map(|h| h.slots.clone()))
            .unwrap_or_default();
        if let Some((slot, locked)) = added_slot {
            inherited_slots.insert(
                slot,
                Binding { ty: CoreTerm::Top, def: None, locked },
            );
            if let Some(pf) = prev_focus {
                if let Some(h) = self.state.holes.get_mut(&pf) {
                    h.slots.insert(
                        slot,
                        Binding { ty: CoreTerm::Top, def: None, locked },
                    );
                    h.touched = true;
                }
            }
        }
        if is_refinement {
            if let Some(pf) = prev_focus {
                let prev_ctx_len = self.state.holes.get(&pf).map_or(0, |h| h.ctx.len());
                let new_children: Vec<usize> = spawned_goals
                    .iter()
                    .map(|g| g.hole)
                    .filter(|&hid| !self.state.holes.contains_key(&hid))
                    .collect();
                if new_children.is_empty() {
                    if let Some(h) = self.state.holes.get_mut(&pf) {
                        h.status = HoleStatus::Solved { term: CoreTerm::Top };
                        h.touched = true;
                    }
                } else {
                    if let Some(h) = self.state.holes.get_mut(&pf) {
                        h.status = HoleStatus::Refined {
                            term: CoreTerm::Top,
                            children: new_children.clone(),
                        };
                        h.touched = true;
                    }
                    for g in spawned_goals {
                        if new_children.contains(&g.hole) {
                            self.state.holes.insert(
                                g.hole,
                                HoleInfo {
                                    id: g.hole,
                                    parent: Some(pf),
                                    parent_cut_slot: None,
                                    ctx: vec![CoreTerm::Top; prev_ctx_len + g.ctx_delta.len()],
                                    goal: CoreTerm::Top,
                                    status: HoleStatus::Open,
                                    slots: inherited_slots.clone(),
                                    touched: false,
                                },
                            );
                        }
                    }
                }
            }
        }
        self.state.focus = meta.focus;
        self.state.next_hole = meta.next_hole;
        if let Some(fid) = meta.focus {
            let entry = self.state.holes.entry(fid).or_insert_with(|| HoleInfo {
                id: fid,
                parent: prev_focus,
                parent_cut_slot: None,
                ctx: vec![CoreTerm::Top; meta.ctx_len],
                goal: CoreTerm::Top,
                status: HoleStatus::Open,
                slots: inherited_slots,
                touched: false,
            });
            entry.ctx = vec![CoreTerm::Top; meta.ctx_len];
            entry.status = HoleStatus::Open;
        }
    }

}

fn parse_surface_term_str(s: &str) -> Result<SurfaceTerm, ErrCode> {
    let toks = tokenize(s).map_err(|_| ErrCode::Unsup)?;
    let mut p = Parser::new(&toks);
    let t = p.parse_term().map_err(|e| e.err)?;
    p.expect_eof().map_err(|e| e.err)?;
    Ok(t)
}

fn build_smt_env_from_lean(
    data: &LeanGoalData,
) -> Result<(BTreeMap<usize, Binding>, Vec<CoreTerm>, CoreTerm), ErrCode> {
    let empty_slots = BTreeMap::new();
    let mut lemmas_map: BTreeMap<usize, Binding> = BTreeMap::new();
    for (lid, ty_s, val_opt) in &data.lemmas {
        if let Ok(ty_surf) = parse_surface_term_str(ty_s) {
            let mut chk = Checker::new(&lemmas_map, &empty_slots, Vec::new(), HolePolicy::Forbidden, true);
            if let Ok((cty, _)) = chk.check_is_type(&ty_surf) {
                let cdef = match val_opt {
                    Some(vs) => parse_surface_term_str(vs)
                        .ok()
                        .and_then(|ds| chk.check(&ds, &cty).ok()),
                    None => None,
                };
                lemmas_map.insert(*lid, Binding { ty: cty, def: cdef, locked: false });
            }
        }
    }
    let mut ctx_core: Vec<CoreTerm> = Vec::with_capacity(data.ctx_types.len());
    for cty_s in &data.ctx_types {
        let mut pushed = false;
        if let Ok(cty_surf) = parse_surface_term_str(cty_s) {
            let mut chk = Checker::new(&lemmas_map, &empty_slots, ctx_core.clone(), HolePolicy::Forbidden, false);
            if let Ok((cty, _)) = chk.check_is_type(&cty_surf) {
                ctx_core.push(cty);
                pushed = true;
            }
        }
        if !pushed {
            // Unencodable Track-B context hypothesis (e.g. `Reach ...`):
            // `CoreTerm::Type(0)` is non-FType, non-Prop, non-benign-inhabited,
            // so `smt.rs` cleanly sets `has_unencoded_ctx = true` (yielding `E_TEST WIT` on sat).
            ctx_core.push(CoreTerm::Type(0));
        }
    }
    let goal_surf = parse_surface_term_str(&data.goal)?;
    let mut chk_g = Checker::new(&lemmas_map, &empty_slots, ctx_core.clone(), HolePolicy::Forbidden, false);
    let (goal_core, sort) = chk_g.check_is_type(&goal_surf)?;
    if sort != Sort::Prop {
        return Err(ErrCode::Type);
    }
    Ok((lemmas_map, ctx_core, goal_core))
}
