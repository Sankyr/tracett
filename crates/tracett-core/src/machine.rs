//! 3-Zone Transactional Search Machine (`Zone 1`, `Zone 2`, `Zone 3`) with
//! granular `BACK`, compact tactic-aware `BAN`, coherent `(ErrCode, WIT)` attachment,
//! strict DFS `FOCUS`, tree-scoped `@`-slots, and local cuts (Spec Section 4.4).

use crate::ast::*;
use crate::backend::{BackendKind, BackendStepMeta, KernelBackend, LeanBackend, LeanGoalData};
use crate::check::*;
use crate::core_term::*;
use crate::eval::*;
use crate::fuzz::{run_fuzz, FuzzOutcome};
use crate::parser::{parse_cmd_tokens, Parser};
use crate::printer::{cap_term, cmd_tokens, reply_tokens, term_tokens};
use crate::smt::{solve_smt, SmtOutcome};
use crate::vocab::{detokenize, tokenize, Token};
use num_traits::ToPrimitive;
use std::collections::{BTreeMap, BTreeSet};

pub const DEFAULT_NON_MUTATING_CAP: usize = 8;
pub const DEFAULT_MAX_TURNS: usize = 128;
pub const DEFAULT_SMT_TIMEOUT_MS: u32 = 5_000;

#[derive(Debug, Clone)]
pub enum HoleStatus {
    Open,
    Refined {
        term: CoreTerm,
        children: Vec<usize>,
    },
    Solved {
        term: CoreTerm,
    },
}

#[derive(Debug, Clone)]
pub struct HoleInfo {
    pub id: usize,
    pub parent: Option<usize>,
    /// If this hole is the root of a local cut `STEP @k : T := ?h`, stores `Some(k)`.
    pub parent_cut_slot: Option<usize>,
    pub ctx: Vec<CoreTerm>,
    pub goal: CoreTerm,
    pub status: HoleStatus,
    pub slots: BTreeMap<usize, Binding>,
    pub touched: bool,
}

#[derive(Debug, Clone)]
pub struct KernelState {
    pub goal_started: bool,
    pub qed_done: bool,
    pub holes: BTreeMap<usize, HoleInfo>,
    pub focus: Option<usize>,
    pub next_hole: usize,
    pub tracked_axioms: Vec<CoreTerm>,
}

impl Default for KernelState {
    fn default() -> Self {
        Self {
            goal_started: false,
            qed_done: false,
            holes: BTreeMap::new(),
            focus: None,
            next_hole: 0,
            tracked_axioms: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct WitDiag {
    pub wit: Vec<WitItem>,
    pub d_wit: usize,
    pub src_hole: usize,
    pub src_goal: CoreTerm,
    pub peeled_pi_types: Vec<FType>,
}

#[derive(Debug, Clone)]
pub struct FailDiag {
    pub err: ErrCode,
    pub wit_diag: Option<WitDiag>,
}

#[derive(Debug, Clone)]
enum BanRhsCore {
    Term(CoreTerm),
    SurfaceTerm(SurfaceTerm),
    Intro,
    Ind(usize),
    Rw(SurfaceTerm, Option<num_bigint::BigUint>),
    Unfold(SlotOrLemma, Option<usize>),
    OpaqueOracle,
}

#[derive(Debug, Clone)]
enum CommitKind {
    SlotStep {
        owner_hole: usize,
        slot: usize,
        ty: CoreTerm,
        rhs: Option<CoreTerm>,
        is_cut: bool,
        cut_hole: Option<usize>,
        is_opaque: bool,
        surface_ban: Option<(SurfaceTerm, Option<SurfaceTerm>)>,
    },
    TryRefinement {
        hole: usize,
        ban_rhs: BanRhsCore,
    },
}

#[derive(Debug, Clone)]
struct CommitInfo {
    pre_state: KernelState,
    lean_mark: Option<usize>,
    kind: CommitKind,
}

#[derive(Debug, Clone)]
pub enum ZoneEntry {
    Turn {
        cmd_tokens: Vec<Token>,
        reply_tokens: Vec<Token>,
    },
    Ban {
        ban_tokens: Vec<Token>,
    },
}

#[derive(Debug, Clone)]
struct Z3Entry {
    entry: ZoneEntry,
    commit: Option<CommitInfo>,
    fail_diag: Option<FailDiag>,
}

/// Policy controlling how `WIT [ ... ]` clauses are retained in `snapshot_tokens()`.
/// - `All` (default): preserve every `WIT` clause verbatim (v11 spec default).
/// - `Latest(k)`: keep `WIT` only on the latest `k` Zone-2 `BAN` tombstones (plus active Zone-3 turns),
///   stripping stale `WIT`s from older Zone-2 `BAN`s (Experiment 07 recommendation).
/// - `None`: strip `WIT` from all `BAN` and `FAIL` turns in the snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WitPolicy {
    #[default]
    All,
    Latest(usize),
    None,
}

#[derive(Debug, Clone)]
pub struct MachineConfig {
    pub backend: BackendKind,
    pub wit_policy: WitPolicy,
    pub non_mutating_cap: usize,
    pub max_turns: usize,
    pub smt_timeout_ms: u32,
    pub fuzz_seed: u64,
}

impl Default for MachineConfig {
    fn default() -> Self {
        Self {
            backend: BackendKind::TrackA,
            wit_policy: WitPolicy::All,
            non_mutating_cap: DEFAULT_NON_MUTATING_CAP,
            max_turns: DEFAULT_MAX_TURNS,
            smt_timeout_ms: DEFAULT_SMT_TIMEOUT_MS,
            fuzz_seed: 0x5452_4143_4554_5431, // deterministic default seed
        }
    }
}

#[derive(Debug)]
pub struct SearchMachine {
    pub config: MachineConfig,
    pub backend_kind: BackendKind,
    lean_backend: Option<Box<dyn KernelBackend>>,
    next_lean_mark: usize,
    lean_tracked_axioms: usize,
    /// Permanent closed lemmas (Zone 1 before GOAL, Zone 2 after GOAL). Never rolled back.
    pub lemmas: BTreeMap<usize, Binding>,
    pub state: KernelState,
    pub zone1: Vec<ZoneEntry>,
    pub zone2: Vec<ZoneEntry>,
    zone3: Vec<Z3Entry>,
    /// Full chronological episode log `(cmd_tokens, reply_tokens)` for replay/SFT/GRPO.
    pub history: Vec<(Vec<Token>, Vec<Token>)>,
    pub consecutive_non_mutating: usize,
    pub total_turns: usize,
    pub terminated: bool,
    pub succeeded: bool,
}

impl Default for SearchMachine {
    fn default() -> Self {
        Self::new(MachineConfig::default())
    }
}

impl SearchMachine {
    pub fn new(config: MachineConfig) -> Self {
        Self::try_new(config).expect("failed to initialize TraceTT kernel backend")
    }

    pub fn try_new(config: MachineConfig) -> Result<Self, String> {
        let backend_kind = config.backend;
        let lean_backend: Option<Box<dyn KernelBackend>> = match backend_kind {
            BackendKind::TrackA => None,
            BackendKind::Lean => Some(Box::new(LeanBackend::new()?)),
        };
        Ok(Self {
            config,
            backend_kind,
            lean_backend,
            next_lean_mark: 1,
            lean_tracked_axioms: 0,
            lemmas: BTreeMap::new(),
            state: KernelState::default(),
            zone1: Vec::new(),
            zone2: Vec::new(),
            zone3: Vec::new(),
            history: Vec::new(),
            consecutive_non_mutating: 0,
            total_turns: 0,
            terminated: false,
            succeeded: false,
        })
    }

    pub fn new_with_backend(mut config: MachineConfig, backend: Box<dyn KernelBackend>) -> Self {
        let backend_kind = backend.kind();
        config.backend = backend_kind;
        Self {
            config,
            backend_kind,
            lean_backend: Some(backend),
            next_lean_mark: 1,
            lean_tracked_axioms: 0,
            lemmas: BTreeMap::new(),
            state: KernelState::default(),
            zone1: Vec::new(),
            zone2: Vec::new(),
            zone3: Vec::new(),
            history: Vec::new(),
            consecutive_non_mutating: 0,
            total_turns: 0,
            terminated: false,
            succeeded: false,
        }
    }

    pub fn tracked_axiom_count(&self) -> usize {
        match self.backend_kind {
            BackendKind::TrackA => self.state.tracked_axioms.len(),
            BackendKind::Lean => self.lean_tracked_axioms,
        }
    }

    pub fn step_str(&mut self, cmd_str: &str) -> Reply {
        let toks = match tokenize(cmd_str) {
            Ok(t) => t,
            Err(_) => return self.record_parse_fail(Vec::new(), ErrCode::Term),
        };
        self.step_tokens(&toks)
    }

    pub fn step_tokens(&mut self, raw_tokens: &[Token]) -> Reply {
        // Strip optional trailing newline
        let toks: Vec<Token> = match raw_tokens.last() {
            Some(Token::Newline) => raw_tokens[..raw_tokens.len() - 1].to_vec(),
            _ => raw_tokens.to_vec(),
        };
        if self.terminated {
            return Reply::Fail { err: ErrCode::Term, wit: Vec::new() };
        }
        let cmd = match parse_cmd_tokens(&toks) {
            Ok(c) => c,
            Err(pe) => return self.record_parse_fail(toks, pe.err),
        };
        self.step_cmd(cmd, toks)
    }

    fn record_parse_fail(&mut self, cmd_toks: Vec<Token>, err: ErrCode) -> Reply {
        let reply = Reply::Fail { err, wit: Vec::new() };
        let rep_toks = reply_tokens(&reply);
        self.history.push((cmd_toks.clone(), rep_toks.clone()));
        if self.state.goal_started {
            self.zone3.push(Z3Entry {
                entry: ZoneEntry::Turn { cmd_tokens: cmd_toks, reply_tokens: rep_toks },
                commit: None,
                fail_diag: Some(FailDiag { err, wit_diag: None }),
            });
        }
        self.bump_non_mutating();
        reply
    }

    fn bump_non_mutating(&mut self) {
        self.total_turns += 1;
        self.consecutive_non_mutating += 1;
        if self.consecutive_non_mutating >= self.config.non_mutating_cap
            || self.total_turns >= self.config.max_turns
        {
            self.terminated = true;
        }
    }

    fn bump_mutating(&mut self) {
        self.total_turns += 1;
        self.consecutive_non_mutating = 0;
        if self.total_turns >= self.config.max_turns && !self.succeeded {
            self.terminated = true;
        }
    }

    pub fn step_cmd(&mut self, cmd: Cmd, raw_cmd_toks: Vec<Token>) -> Reply {
        let cmd_toks = if raw_cmd_toks.is_empty() { cmd_tokens(&cmd) } else { raw_cmd_toks };

        // Pre-GOAL phase: only GOAL ?0, LEARN Lk, or CALL Lk allowed
        if !self.state.goal_started {
            match &cmd {
                Cmd::Learn { .. } | Cmd::Goal { .. } => {}
                Cmd::Call(CallTail::Bind { target: SlotOrLemma::Lemma(_), .. }) => {}
                _ => return self.push_fail(cmd_toks, ErrCode::Term, None),
            }
        }

        if self.backend_kind == BackendKind::Lean {
            return match cmd {
                Cmd::Back(target) => self.exec_back(cmd_toks, target),
                other => self.step_cmd_lean(other, cmd_toks),
            };
        }

        match cmd {
            Cmd::Learn { lemma, ty, def } => self.exec_learn(cmd_toks, lemma, ty, def),
            Cmd::Goal { hole, ty } => self.exec_goal(cmd_toks, hole, ty),
            Cmd::Focus { hole } => self.exec_focus(cmd_toks, hole),
            Cmd::Intro => self.exec_intro(cmd_toks),
            Cmd::Ind { .. } | Cmd::Rw { .. } | Cmd::Unfold { .. } => {
                // Track-B tactics deferred to Phase 2
                self.push_fail(cmd_toks, ErrCode::Unsup, None)
            }
            Cmd::Step { slot, ty, rhs } => self.exec_step(cmd_toks, slot, ty, rhs),
            Cmd::Try { hole, term } => self.exec_try(cmd_toks, hole, term),
            Cmd::Eval { term, fuel } => self.exec_eval(cmd_toks, term, fuel),
            Cmd::Call(tail) => self.exec_call(cmd_toks, tail),
            Cmd::Back(target) => self.exec_back(cmd_toks, target),
            Cmd::Qed => self.exec_qed(cmd_toks),
        }
    }

    fn push_fail(&mut self, cmd_toks: Vec<Token>, err: ErrCode, wit_diag: Option<WitDiag>) -> Reply {
        let wit = wit_diag.as_ref().map(|w| w.wit.clone()).unwrap_or_default();
        let reply = Reply::Fail { err, wit };
        let rep_toks = reply_tokens(&reply);
        self.history.push((cmd_toks.clone(), rep_toks.clone()));
        if self.state.goal_started {
            self.zone3.push(Z3Entry {
                entry: ZoneEntry::Turn { cmd_tokens: cmd_toks, reply_tokens: rep_toks },
                commit: None,
                fail_diag: Some(FailDiag { err, wit_diag }),
            });
        }
        self.bump_non_mutating();
        reply
    }

    fn exec_learn(&mut self, cmd_toks: Vec<Token>, lemma: usize, ty: SurfaceTerm, def: SurfaceTerm) -> Reply {
        if self.lemmas.contains_key(&lemma) {
            return self.push_fail(cmd_toks, ErrCode::Term, None);
        }
        let empty_slots = BTreeMap::new();
        let mut chk = Checker::new(&self.lemmas, &empty_slots, Vec::new(), HolePolicy::Forbidden, true);
        let (cty, _) = match chk.check_is_type(&ty) {
            Ok(v) => v,
            Err(e) => return self.push_fail(cmd_toks, e, None),
        };
        let cdef = match chk.check(&def, &cty) {
            Ok(v) => v,
            Err(e) => return self.push_fail(cmd_toks, e, None),
        };
        self.lemmas.insert(lemma, Binding { ty: cty, def: Some(cdef), locked: false });
        let reply = Reply::Ok(Vec::new());
        let rep_toks = reply_tokens(&reply);
        self.history.push((cmd_toks.clone(), rep_toks.clone()));
        let entry = ZoneEntry::Turn { cmd_tokens: cmd_toks, reply_tokens: rep_toks };
        if !self.state.goal_started {
            self.zone1.push(entry);
        } else {
            self.zone2.push(entry);
        }
        self.bump_mutating();
        reply
    }

    fn exec_goal(&mut self, cmd_toks: Vec<Token>, hole: usize, ty: SurfaceTerm) -> Reply {
        if self.state.goal_started || hole != 0 {
            return self.push_fail(cmd_toks, ErrCode::Term, None);
        }
        let empty_slots = BTreeMap::new();
        let mut chk = Checker::new(&self.lemmas, &empty_slots, Vec::new(), HolePolicy::Forbidden, true);
        let (cty, _) = match chk.check_is_type(&ty) {
            Ok(v) => v,
            Err(e) => return self.push_fail(cmd_toks, e, None),
        };
        self.state.goal_started = true;
        self.state.focus = Some(0);
        self.state.next_hole = 1;
        self.state.holes.insert(
            0,
            HoleInfo {
                id: 0,
                parent: None,
                parent_cut_slot: None,
                ctx: Vec::new(),
                goal: cty,
                status: HoleStatus::Open,
                slots: BTreeMap::new(),
                touched: false,
            },
        );
        let reply = Reply::Ok(Vec::new());
        let rep_toks = reply_tokens(&reply);
        self.history.push((cmd_toks.clone(), rep_toks.clone()));
        self.zone1.push(ZoneEntry::Turn { cmd_tokens: cmd_toks, reply_tokens: rep_toks });
        self.bump_mutating();
        reply
    }

    fn exec_focus(&mut self, cmd_toks: Vec<Token>, target_hole: usize) -> Reply {
        let Some(cur_id) = self.state.focus else {
            return self.push_fail(cmd_toks, ErrCode::Term, None);
        };
        if target_hole == cur_id {
            return self.push_fail(cmd_toks, ErrCode::Term, None);
        }
        let cur = &self.state.holes[&cur_id];
        // Guard (b): `?cur` must be untouched
        if cur.touched {
            return self.push_fail(cmd_toks, ErrCode::Term, None);
        }
        // Guard (c): `target_hole` must be an open sibling spawned by exact same immediate parent
        let Some(parent_id) = cur.parent else {
            return self.push_fail(cmd_toks, ErrCode::Term, None);
        };
        // Never jump out of a local cut
        if cur.parent_cut_slot.is_some() {
            return self.push_fail(cmd_toks, ErrCode::Term, None);
        }
        let Some(target) = self.state.holes.get(&target_hole) else {
            return self.push_fail(cmd_toks, ErrCode::Term, None);
        };
        if !matches!(target.status, HoleStatus::Open) || target.parent != Some(parent_id) || target.parent_cut_slot.is_some() {
            return self.push_fail(cmd_toks, ErrCode::Term, None);
        }
        // Check both are children of the parent's Refined node
        let is_sibling = match &self.state.holes[&parent_id].status {
            HoleStatus::Refined { children, .. } => {
                children.contains(&cur_id) && children.contains(&target_hole)
            }
            _ => false,
        };
        if !is_sibling {
            return self.push_fail(cmd_toks, ErrCode::Term, None);
        }
        self.state.focus = Some(target_hole);
        let reply = Reply::Ok(vec![self.full_goal_item(target_hole)]);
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

    fn exec_intro(&mut self, cmd_toks: Vec<Token>) -> Reply {
        let Some(cur_id) = self.state.focus else {
            return self.push_fail(cmd_toks, ErrCode::Term, None);
        };
        let cur = self.state.holes[&cur_id].clone();
        let mut ev = EvalCtx::new(&self.lemmas, &cur.slots, &cur.ctx, MAX_NBE_STEPS);
        let goal_w = match ev.whnf(&cur.goal) {
            Ok(g) => g,
            Err(e) => return self.push_fail(cmd_toks, e, None),
        };
        let CoreTerm::Pi(dom, cod) = goal_w else {
            return self.push_fail(cmd_toks, ErrCode::Unif, None);
        };
        let pre_state = self.state.clone();
        let new_ctx_idx = cur.ctx.len();
        let next_id = self.state.next_hole;
        self.state.next_hole += 1;

        let new_goal_raw = cod.subst_loc_and_pop(&CoreTerm::Ctx(new_ctx_idx));
        let new_goal = match ev.beta_normalize_goal(&new_goal_raw) {
            Ok(g) => g,
            Err(e) => {
                self.state = pre_state;
                return self.push_fail(cmd_toks, e, None);
            }
        };

        let mut new_ctx = cur.ctx.clone();
        new_ctx.push((*dom).clone());

        let refined_term = CoreTerm::Lam(dom.clone(), Box::new(CoreTerm::Hole(next_id)));
        if let Some(h) = self.state.holes.get_mut(&cur_id) {
            h.status = HoleStatus::Refined { term: refined_term, children: vec![next_id] };
            h.touched = true;
        }
        self.state.holes.insert(
            next_id,
            HoleInfo {
                id: next_id,
                parent: Some(cur_id),
                parent_cut_slot: None,
                ctx: new_ctx,
                goal: new_goal.clone(),
                status: HoleStatus::Open,
                slots: cur.slots.clone(),
                touched: false,
            },
        );
        self.state.focus = Some(next_id);

        let reply = Reply::Ok(vec![GoalItem {
            ctx_delta: vec![(new_ctx_idx, dom.to_surface())],
            hole: next_id,
            goal: new_goal.to_surface(),
        }]);
        let rep_toks = reply_tokens(&reply);
        self.history.push((cmd_toks.clone(), rep_toks.clone()));
        self.zone3.push(Z3Entry {
            entry: ZoneEntry::Turn { cmd_tokens: cmd_toks, reply_tokens: rep_toks },
            commit: Some(CommitInfo {
                pre_state,
                lean_mark: None,
                kind: CommitKind::TryRefinement {
                    hole: cur_id,
                    ban_rhs: BanRhsCore::Intro,
                },
            }),
            fail_diag: None,
        });
        self.bump_mutating();
        reply
    }

    fn exec_step(&mut self, cmd_toks: Vec<Token>, slot: usize, ty: SurfaceTerm, rhs: SurfaceTerm) -> Reply {
        let Some(cur_id) = self.state.focus else {
            return self.push_fail(cmd_toks, ErrCode::Term, None);
        };
        let cur = self.state.holes[&cur_id].clone();
        if cur.slots.contains_key(&slot) {
            return self.push_fail(cmd_toks, ErrCode::Term, None);
        }

        // Check T is a valid hole-free type in ?cur's scope
        let mut chk_ty = Checker::new(&self.lemmas, &cur.slots, cur.ctx.clone(), HolePolicy::Forbidden, false);
        let (cty, _) = match chk_ty.check_is_type(&ty) {
            Ok(v) => v,
            Err(e) => return self.push_fail(cmd_toks, e, None),
        };

        // Local cut `STEP @k : T := ?h`?
        if let SurfaceTerm::Hole(cut_hole) = rhs {
            if cut_hole != self.state.next_hole {
                return self.push_fail(cmd_toks, ErrCode::Term, None);
            }
            let pre_state = self.state.clone();
            self.state.next_hole += 1;

            // Lock @k in ?cur and in the cut hole so it cannot be used or rebound inside ?h's subtree
            let locked_binding = Binding { ty: cty.clone(), def: None, locked: true };
            if let Some(h) = self.state.holes.get_mut(&cur_id) {
                h.slots.insert(slot, locked_binding.clone());
                h.touched = true;
            }
            let mut cut_slots = cur.slots.clone();
            cut_slots.insert(slot, locked_binding);

            self.state.holes.insert(
                cut_hole,
                HoleInfo {
                    id: cut_hole,
                    parent: Some(cur_id),
                    parent_cut_slot: Some(slot),
                    ctx: cur.ctx.clone(),
                    goal: cty.clone(),
                    status: HoleStatus::Open,
                    slots: cut_slots,
                    touched: false,
                },
            );
            self.state.focus = Some(cut_hole);

            let reply = Reply::Ok(vec![GoalItem {
                ctx_delta: Vec::new(),
                hole: cut_hole,
                goal: cty.to_surface(),
            }]);
            let rep_toks = reply_tokens(&reply);
            self.history.push((cmd_toks.clone(), rep_toks.clone()));
            self.zone3.push(Z3Entry {
                entry: ZoneEntry::Turn { cmd_tokens: cmd_toks, reply_tokens: rep_toks },
                commit: Some(CommitInfo {
                    pre_state,
                    lean_mark: None,
                    kind: CommitKind::SlotStep {
                        owner_hole: cur_id,
                        slot,
                        ty: cty,
                        rhs: None,
                        is_cut: true,
                        cut_hole: Some(cut_hole),
                        is_opaque: false,
                        surface_ban: None,
                    },
                }),
                fail_diag: None,
            });
            self.bump_mutating();
            return reply;
        }

        // Direct transparent binding: RHS must be hole-free
        let mut chk_rhs = Checker::new(&self.lemmas, &cur.slots, cur.ctx.clone(), HolePolicy::Forbidden, false);
        let crhs = match chk_rhs.check(&rhs, &cty) {
            Ok(v) => v,
            Err(e) => return self.push_fail(cmd_toks, e, None),
        };
        let pre_state = self.state.clone();
        if let Some(h) = self.state.holes.get_mut(&cur_id) {
            h.slots.insert(slot, Binding { ty: cty.clone(), def: Some(crhs.clone()), locked: false });
            h.touched = true;
        }
        let reply = Reply::Ok(Vec::new());
        let rep_toks = reply_tokens(&reply);
        self.history.push((cmd_toks.clone(), rep_toks.clone()));
        self.zone3.push(Z3Entry {
            entry: ZoneEntry::Turn { cmd_tokens: cmd_toks, reply_tokens: rep_toks },
            commit: Some(CommitInfo {
                pre_state,
                lean_mark: None,
                kind: CommitKind::SlotStep {
                    owner_hole: cur_id,
                    slot,
                    ty: cty,
                    rhs: Some(crhs),
                    is_cut: false,
                    cut_hole: None,
                    is_opaque: false,
                    surface_ban: None,
                },
            }),
            fail_diag: None,
        });
        self.bump_mutating();
        reply
    }

    fn exec_try(&mut self, cmd_toks: Vec<Token>, hole: usize, term: SurfaceTerm) -> Reply {
        let Some(cur_id) = self.state.focus else {
            return self.push_fail(cmd_toks, ErrCode::Term, None);
        };
        // Active-focus enforcement
        if hole != cur_id {
            return self.push_fail(cmd_toks, ErrCode::Term, None);
        }
        // Forbid bare-hole identity `TRY ?h := ?k`
        if matches!(term, SurfaceTerm::Hole(_)) {
            return self.push_fail(cmd_toks, ErrCode::Term, None);
        }
        let cur = self.state.holes[&cur_id].clone();
        let policy = HolePolicy::TryMode {
            next_hole: self.state.next_hole,
            seen_holes: BTreeSet::new(),
            spawned: Vec::new(),
        };
        let mut chk = Checker::new(&self.lemmas, &cur.slots, cur.ctx.clone(), policy, false);
        let cterm = match chk.check(&term, &cur.goal) {
            Ok(v) => v,
            Err(e) => return self.push_fail(cmd_toks, e, None),
        };
        let HolePolicy::TryMode { next_hole, spawned, .. } = chk.hole_policy else {
            unreachable!();
        };

        let pre_state = self.state.clone();
        self.state.next_hole = next_hole;

        let reply = if spawned.is_empty() {
            // Hole closed immediately!
            self.close_hole(cur_id, cterm.clone())
        } else {
            let mut child_ids = Vec::with_capacity(spawned.len());
            let mut goal_items = Vec::with_capacity(spawned.len());
            for sh in spawned {
                let mut child_ctx = cur.ctx.clone();
                let mut delta_surf = Vec::with_capacity(sh.ctx_delta.len());
                for (ci, cty) in sh.ctx_delta {
                    child_ctx.push(cty.clone());
                    delta_surf.push((ci, cty.to_surface()));
                }
                child_ids.push(sh.id);
                goal_items.push(GoalItem {
                    ctx_delta: delta_surf,
                    hole: sh.id,
                    goal: sh.goal.to_surface(),
                });
                self.state.holes.insert(
                    sh.id,
                    HoleInfo {
                        id: sh.id,
                        parent: Some(cur_id),
                        parent_cut_slot: None,
                        ctx: child_ctx,
                        goal: sh.goal,
                        status: HoleStatus::Open,
                        slots: cur.slots.clone(),
                        touched: false,
                    },
                );
            }
            if let Some(h) = self.state.holes.get_mut(&cur_id) {
                h.status = HoleStatus::Refined { term: cterm.clone(), children: child_ids.clone() };
                h.touched = true;
            }
            self.state.focus = Some(child_ids[0]);
            Reply::Ok(goal_items)
        };

        let rep_toks = reply_tokens(&reply);
        self.history.push((cmd_toks.clone(), rep_toks.clone()));
        self.zone3.push(Z3Entry {
            entry: ZoneEntry::Turn { cmd_tokens: cmd_toks, reply_tokens: rep_toks },
            commit: Some(CommitInfo {
                pre_state,
                lean_mark: None,
                kind: CommitKind::TryRefinement {
                    hole: cur_id,
                    ban_rhs: BanRhsCore::Term(cterm),
                },
            }),
            fail_diag: None,
        });
        self.bump_mutating();
        reply
    }

    fn exec_eval(&mut self, cmd_toks: Vec<Token>, term: SurfaceTerm, fuel_opt: Option<num_bigint::BigUint>) -> Reply {
        let Some(cur_id) = self.state.focus else {
            return self.push_fail(cmd_toks, ErrCode::Term, None);
        };
        let cur = self.state.holes[&cur_id].clone();
        let fuel = match fuel_opt {
            Some(f) => f.to_usize().unwrap_or(MAX_NBE_STEPS).min(MAX_NBE_STEPS),
            None => DEFAULT_EVAL_FUEL,
        };
        let mut chk = Checker::new(&self.lemmas, &cur.slots, cur.ctx.clone(), HolePolicy::Forbidden, false);
        let (cterm, _) = match chk.synth(&term) {
            Ok(v) => v,
            Err(e) => return self.push_fail(cmd_toks, e, None),
        };
        let mut ev = EvalCtx::new(&self.lemmas, &cur.slots, &cur.ctx, fuel);
        let norm = match ev.normalize(&cterm) {
            Ok(n) => n,
            Err(e) => return self.push_fail(cmd_toks, e, None),
        };
        let surf = norm.to_surface();
        if term_tokens(&surf).len() > MAX_RES_TOKENS {
            return self.push_fail(cmd_toks, ErrCode::Fuel, None);
        }
        let reply = Reply::Res(surf);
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

    fn exec_call(&mut self, cmd_toks: Vec<Token>, tail: CallTail) -> Reply {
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
                let cur = self.state.holes[&cur_id].clone();
                // Target must be Prop
                let mut chk = Checker::new(&self.lemmas, &cur.slots, cur.ctx.clone(), HolePolicy::Forbidden, false);
                match chk.is_prop_type(&cur.goal) {
                    Ok(true) => {}
                    Ok(false) => return self.push_fail(cmd_toks, ErrCode::Type, None),
                    Err(e) => return self.push_fail(cmd_toks, e, None),
                }
                match solve_smt(&cur.goal, &self.lemmas, &cur.slots, &cur.ctx, self.config.smt_timeout_ms) {
                    Ok(SmtOutcome::Unsat) => {
                        let pre_state = self.state.clone();
                        self.state.tracked_axioms.push(cur.goal.clone());
                        let proof = CoreTerm::OracleProof(Oracle::Smt, Box::new(cur.goal.clone()));
                        let reply = self.close_hole(cur_id, proof);
                        let rep_toks = reply_tokens(&reply);
                        self.history.push((cmd_toks.clone(), rep_toks.clone()));
                        self.zone3.push(Z3Entry {
                            entry: ZoneEntry::Turn { cmd_tokens: cmd_toks, reply_tokens: rep_toks },
                            commit: Some(CommitInfo {
                                pre_state,
                                lean_mark: None,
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
                                d_wit: cur.ctx.len(),
                                src_hole: cur_id,
                                src_goal: cur.goal.clone(),
                                peeled_pi_types,
                            })
                        };
                        self.push_fail(cmd_toks, ErrCode::Conf, diag)
                    }
                    Ok(SmtOutcome::Counterexample { wit, peeled_pi_types }) => {
                        let diag = Some(WitDiag {
                            wit,
                            d_wit: cur.ctx.len(),
                            src_hole: cur_id,
                            src_goal: cur.goal.clone(),
                            peeled_pi_types,
                        });
                        self.push_fail(cmd_toks, ErrCode::Test, diag)
                    }
                    Err(e) => self.push_fail(cmd_toks, e, None),
                }
            }
            CallTail::Bind { target, oracle, arg } => {
                if oracle != Oracle::Smt {
                    return self.push_fail(cmd_toks, ErrCode::Unsup, None);
                }
                match target {
                    SlotOrLemma::Lemma(lem) => {
                        if self.lemmas.contains_key(&lem) {
                            return self.push_fail(cmd_toks, ErrCode::Term, None);
                        }
                        let empty_slots = BTreeMap::new();
                        let mut chk = Checker::new(&self.lemmas, &empty_slots, Vec::new(), HolePolicy::Forbidden, true);
                        let (cprop, sort) = match chk.check_is_type(&arg) {
                            Ok(v) => v,
                            Err(e) => return self.push_fail(cmd_toks, e, None),
                        };
                        if sort != Sort::Prop {
                            return self.push_fail(cmd_toks, ErrCode::Type, None);
                        }
                        match solve_smt(&cprop, &self.lemmas, &empty_slots, &[], self.config.smt_timeout_ms) {
                            Ok(SmtOutcome::Unsat) => {
                                self.state.tracked_axioms.push(cprop.clone());
                                self.lemmas.insert(lem, Binding { ty: cprop, def: None, locked: false });
                                let reply = Reply::Ok(Vec::new());
                                let rep_toks = reply_tokens(&reply);
                                self.history.push((cmd_toks.clone(), rep_toks.clone()));
                                let entry = ZoneEntry::Turn { cmd_tokens: cmd_toks, reply_tokens: rep_toks };
                                if !self.state.goal_started {
                                    self.zone1.push(entry);
                                } else {
                                    self.zone2.push(entry);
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
                    SlotOrLemma::Slot(slot) => {
                        let Some(cur_id) = self.state.focus else {
                            return self.push_fail(cmd_toks, ErrCode::Term, None);
                        };
                        let cur = self.state.holes[&cur_id].clone();
                        if cur.slots.contains_key(&slot) {
                            return self.push_fail(cmd_toks, ErrCode::Term, None);
                        }
                        let mut chk = Checker::new(&self.lemmas, &cur.slots, cur.ctx.clone(), HolePolicy::Forbidden, false);
                        let (cprop, sort) = match chk.check_is_type(&arg) {
                            Ok(v) => v,
                            Err(e) => return self.push_fail(cmd_toks, e, None),
                        };
                        if sort != Sort::Prop {
                            return self.push_fail(cmd_toks, ErrCode::Type, None);
                        }
                        match solve_smt(&cprop, &self.lemmas, &cur.slots, &cur.ctx, self.config.smt_timeout_ms) {
                            Ok(SmtOutcome::Unsat) => {
                                let pre_state = self.state.clone();
                                self.state.tracked_axioms.push(cprop.clone());
                                if let Some(h) = self.state.holes.get_mut(&cur_id) {
                                    h.slots.insert(slot, Binding { ty: cprop.clone(), def: None, locked: false });
                                    h.touched = true;
                                }
                                let reply = Reply::Ok(Vec::new());
                                let rep_toks = reply_tokens(&reply);
                                self.history.push((cmd_toks.clone(), rep_toks.clone()));
                                self.zone3.push(Z3Entry {
                                    entry: ZoneEntry::Turn { cmd_tokens: cmd_toks, reply_tokens: rep_toks },
                                    commit: Some(CommitInfo {
                                        pre_state,
                                        lean_mark: None,
                                        kind: CommitKind::SlotStep {
                                            owner_hole: cur_id,
                                            slot,
                                            ty: cprop,
                                            rhs: None,
                                            is_cut: false,
                                            cut_hole: None,
                                            is_opaque: true,
                                            surface_ban: None,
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
                                    Some(WitDiag { wit, d_wit: cur.ctx.len(), src_hole: cur_id, src_goal: cprop, peeled_pi_types })
                                };
                                self.push_fail(cmd_toks, ErrCode::Conf, diag)
                            }
                            Ok(SmtOutcome::Counterexample { wit, peeled_pi_types }) => {
                                let diag = Some(WitDiag { wit, d_wit: cur.ctx.len(), src_hole: cur_id, src_goal: cprop, peeled_pi_types });
                                self.push_fail(cmd_toks, ErrCode::Test, diag)
                            }
                            Err(e) => self.push_fail(cmd_toks, e, None),
                        }
                    }
                }
            }
            CallTail::Discard { oracle, arg } => {
                let Some(cur_id) = self.state.focus else {
                    return self.push_fail(cmd_toks, ErrCode::Term, None);
                };
                let cur = self.state.holes[&cur_id].clone();
                match oracle {
                    Oracle::Fuzz => {
                        let (target_prop, src_hole) = if let SurfaceTerm::Hole(h) = arg {
                            // Active-focus enforcement for `CALL _ := O_FUZZ ?h`
                            if h != cur_id {
                                return self.push_fail(cmd_toks, ErrCode::Term, None);
                            }
                            let mut chk = Checker::new(&self.lemmas, &cur.slots, cur.ctx.clone(), HolePolicy::Forbidden, false);
                            match chk.is_prop_type(&cur.goal) {
                                Ok(true) => (cur.goal.clone(), cur_id),
                                Ok(false) => return self.push_fail(cmd_toks, ErrCode::Type, None),
                                Err(e) => return self.push_fail(cmd_toks, e, None),
                            }
                        } else {
                            let mut chk = Checker::new(&self.lemmas, &cur.slots, cur.ctx.clone(), HolePolicy::Forbidden, false);
                            let (cp, sort) = match chk.check_is_type(&arg) {
                                Ok(v) => v,
                                Err(e) => return self.push_fail(cmd_toks, e, None),
                            };
                            if sort != Sort::Prop {
                                return self.push_fail(cmd_toks, ErrCode::Type, None);
                            }
                            (cp, cur_id)
                        };
                        match run_fuzz(&target_prop, &self.lemmas, &cur.slots, &cur.ctx, self.config.fuzz_seed) {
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
                                    Some(WitDiag {
                                        wit,
                                        d_wit: cur.ctx.len(),
                                        src_hole,
                                        src_goal: target_prop,
                                        peeled_pi_types,
                                    })
                                };
                                self.push_fail(cmd_toks, ErrCode::Test, diag)
                            }
                            Err(e) => self.push_fail(cmd_toks, e, None),
                        }
                    }
                    Oracle::Smt => {
                        let mut chk = Checker::new(&self.lemmas, &cur.slots, cur.ctx.clone(), HolePolicy::Forbidden, false);
                        let (cprop, sort) = match chk.check_is_type(&arg) {
                            Ok(v) => v,
                            Err(e) => return self.push_fail(cmd_toks, e, None),
                        };
                        if sort != Sort::Prop {
                            return self.push_fail(cmd_toks, ErrCode::Type, None);
                        }
                        match solve_smt(&cprop, &self.lemmas, &cur.slots, &cur.ctx, self.config.smt_timeout_ms) {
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
                                    Some(WitDiag { wit, d_wit: cur.ctx.len(), src_hole: cur_id, src_goal: cprop, peeled_pi_types })
                                };
                                self.push_fail(cmd_toks, ErrCode::Conf, diag)
                            }
                            Ok(SmtOutcome::Counterexample { wit, peeled_pi_types }) => {
                                let diag = Some(WitDiag { wit, d_wit: cur.ctx.len(), src_hole: cur_id, src_goal: cprop, peeled_pi_types });
                                self.push_fail(cmd_toks, ErrCode::Test, diag)
                            }
                            Err(e) => self.push_fail(cmd_toks, e, None),
                        }
                    }
                    _ => self.push_fail(cmd_toks, ErrCode::Unsup, None),
                }
            }
        }
    }

    fn exec_back(&mut self, cmd_toks: Vec<Token>, target: HoleOrSlot) -> Reply {
        // Locate rollback mark index in zone3
        let found: Option<(usize, BackAction)> = match target {
            HoleOrSlot::Slot(slot) => self.zone3.iter().enumerate().rev().find_map(|(idx, e)| {
                if let Some(CommitInfo {
                    kind: CommitKind::SlotStep { slot: s, .. },
                    ..
                }) = &e.commit
                {
                    if *s == slot {
                        return Some((idx, BackAction::Slot));
                    }
                }
                None
            }),
            HoleOrSlot::Hole(h) => {
                // Phase 1: mark_try(?h)
                let p1 = self.zone3.iter().enumerate().rev().find_map(|(idx, e)| {
                    if let Some(CommitInfo {
                        kind: CommitKind::TryRefinement { hole, .. },
                        ..
                    }) = &e.commit
                    {
                        if *hole == h {
                            return Some((idx, BackAction::TryHole));
                        }
                    }
                    None
                });
                if p1.is_some() {
                    p1
                } else {
                    // Phase 2: most recent mark_step(?h)
                    let p2 = self.zone3.iter().enumerate().rev().find_map(|(idx, e)| {
                        if let Some(CommitInfo {
                            kind: CommitKind::SlotStep { owner_hole, .. },
                            ..
                        }) = &e.commit
                        {
                            if *owner_hole == h {
                                return Some((idx, BackAction::Slot));
                            }
                        }
                        None
                    });
                    if p2.is_some() {
                        p2
                    } else {
                        // Phase 3: mark_cut(?h) (untouched local cut)
                        self.zone3.iter().enumerate().rev().find_map(|(idx, e)| {
                            if let Some(CommitInfo {
                                kind: CommitKind::SlotStep { is_cut: true, cut_hole: Some(ch), .. },
                                ..
                            }) = &e.commit
                            {
                                if *ch == h {
                                    return Some((idx, BackAction::CutAbort));
                                }
                            }
                            None
                        })
                    }
                }
            }
        };

        let Some((cut_idx, action)) = found else {
            return self.push_fail(cmd_toks, ErrCode::Term, None);
        };

        let commit = self.zone3[cut_idx].commit.clone().unwrap();
        let pre_state = commit.pre_state;
        let lean_mark = commit.lean_mark;
        let suffix = &self.zone3[cut_idx..];

        // 1. Select single winning FAIL turn in truncated suffix (priority: E_CONF/E_TEST > non-E_TERM > E_TERM)
        let winning_fail = select_winning_fail(suffix);
        let ban_err = winning_fail.as_ref().map(|f| f.err);

        // Collect all slots created in the truncated suffix (for `compact()`)
        let mut discarded_slots: Vec<(usize, Binding)> = Vec::new();
        for z in suffix {
            if let Some(CommitInfo {
                kind: CommitKind::SlotStep { slot, ty, rhs, is_cut, cut_hole, is_opaque, .. },
                ..
            }) = &z.commit
            {
                let def = if *is_opaque {
                    None
                } else if *is_cut {
                    // Check if cut hole was solved in current self.state before rollback!
                    cut_hole.and_then(|ch| match self.state.holes.get(&ch) {
                        Some(HoleInfo { status: HoleStatus::Solved { term }, .. }) => Some(term.clone()),
                        _ => None,
                    })
                } else {
                    rhs.clone()
                };
                discarded_slots.push((*slot, Binding { ty: ty.clone(), def, locked: false }));
            }
        }

        // 2. Build BanBody and filter WIT
        let (body, target_hole, blame_slot): (BanBody, usize, Option<(usize, CoreTerm, Option<usize>)>) =
            match &commit.kind {
                CommitKind::SlotStep { owner_hole, slot, ty, rhs, is_cut, cut_hole, is_opaque, surface_ban } => {
                    if let Some((ref s_ty, ref s_rhs)) = surface_ban {
                        let ty_surf = cap_term(s_ty, BAN_TOKEN_BUDGET);
                        let rhs_surf = if *is_opaque {
                            SurfaceTerm::Wildcard
                        } else if let Some(sr) = s_rhs {
                            cap_term(sr, BAN_TOKEN_BUDGET)
                        } else {
                            SurfaceTerm::Wildcard
                        };
                        (
                            BanBody::Slot { slot: *slot, ty: ty_surf, rhs: rhs_surf },
                            *owner_hole,
                            Some((*slot, ty.clone(), *cut_hole)),
                        )
                    } else {
                        let surviving_slots = &pre_state.holes[owner_hole].slots;
                        let ty_surf = cap_term(&compact_to_surface(ty, surviving_slots, &discarded_slots), BAN_TOKEN_BUDGET);
                        let rhs_surf = if *is_opaque {
                            SurfaceTerm::Wildcard
                        } else if *is_cut {
                            // Solved cut -> def, unsolved/pending cut -> `_`
                            if let Some(ch) = cut_hole {
                                if let Some(HoleInfo { status: HoleStatus::Solved { term }, .. }) = self.state.holes.get(ch) {
                                    cap_term(&compact_to_surface(term, surviving_slots, &discarded_slots), BAN_TOKEN_BUDGET)
                                } else {
                                    SurfaceTerm::Wildcard
                                }
                            } else {
                                SurfaceTerm::Wildcard
                            }
                        } else if let Some(def) = rhs {
                            cap_term(&compact_to_surface(def, surviving_slots, &discarded_slots), BAN_TOKEN_BUDGET)
                        } else {
                            SurfaceTerm::Wildcard
                        };
                        (
                            BanBody::Slot { slot: *slot, ty: ty_surf, rhs: rhs_surf },
                            *owner_hole,
                            Some((*slot, ty.clone(), *cut_hole)),
                        )
                    }
                }
                CommitKind::TryRefinement { hole, ban_rhs } => {
                    let surviving_slots = &pre_state.holes[hole].slots;
                    let rhs_surf = match ban_rhs {
                        BanRhsCore::Intro => BanRhs::Intro,
                        BanRhsCore::Ind(ctx) => BanRhs::Ind(*ctx),
                        BanRhsCore::Rw(eq, occ) => BanRhs::Rw(cap_term(eq, BAN_TOKEN_BUDGET), occ.clone()),
                        BanRhsCore::Unfold(target, ctx) => BanRhs::Unfold(*target, *ctx),
                        BanRhsCore::OpaqueOracle => BanRhs::Term(SurfaceTerm::Wildcard),
                        BanRhsCore::SurfaceTerm(s) => BanRhs::Term(cap_term(s, BAN_TOKEN_BUDGET)),
                        BanRhsCore::Term(t) => BanRhs::Term(cap_term(
                            &compact_to_surface(t, surviving_slots, &discarded_slots),
                            BAN_TOKEN_BUDGET,
                        )),
                    };
                    (BanBody::Hole { hole: *hole, rhs: rhs_surf }, *hole, None)
                }
            };

        let d_target = pre_state.holes[&target_hole].ctx.len();
        let ban_wit = if let Some(ref wf) = winning_fail {
            if let Some(ref wd) = wf.wit_diag {
                filter_wit(
                    wd,
                    d_target,
                    target_hole,
                    action,
                    blame_slot.as_ref(),
                    &self.lemmas,
                    &pre_state.holes[&target_hole].slots,
                    &pre_state.holes[&target_hole].ctx,
                )
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };

        // Restore external Lean backend mark atomically before mutating Rust state
        if let Some(mid) = lean_mark {
            if let Some(ref mut backend) = self.lean_backend {
                match backend.restore_mark(mid) {
                    Ok(meta) => {
                        self.lean_tracked_axioms = meta.tracked_axioms;
                    }
                    Err(_) => return self.push_fail(cmd_toks, ErrCode::Term, None),
                }
            }
        }

        let reply = Reply::Ban { body, err: ban_err, wit: ban_wit };
        let rep_toks = reply_tokens(&reply);
        self.history.push((cmd_toks, rep_toks.clone()));

        // 3. Truncate Zone 3 + root-emptying rule
        let has_prior_commit = self.zone3[..cut_idx].iter().any(|e| e.commit.is_some());
        if !has_prior_commit {
            // Root-emptying rule: clear all of Zone 3 and append BAN permanently to Zone 2
            self.zone3.clear();
            self.zone2.push(ZoneEntry::Ban { ban_tokens: rep_toks });
        } else {
            self.zone3.truncate(cut_idx);
            self.zone3.push(Z3Entry {
                entry: ZoneEntry::Ban { ban_tokens: rep_toks },
                commit: None,
                fail_diag: None,
            });
        }

        // 4. Restore kernel state and focus
        self.state = pre_state;
        self.state.focus = Some(target_hole);
        self.bump_mutating();
        reply
    }

    fn exec_qed(&mut self, cmd_toks: Vec<Token>) -> Reply {
        if self.state.focus.is_some() || self.find_next_open_hole().is_some() {
            return self.push_fail(cmd_toks, ErrCode::Term, None);
        }
        self.state.qed_done = true;
        self.succeeded = true;
        self.terminated = true;
        let reply = Reply::Ok(Vec::new());
        let rep_toks = reply_tokens(&reply);
        self.history.push((cmd_toks.clone(), rep_toks.clone()));
        self.zone3.push(Z3Entry {
            entry: ZoneEntry::Turn { cmd_tokens: cmd_toks, reply_tokens: rep_toks },
            commit: None,
            fail_diag: None,
        });
        self.bump_mutating();
        reply
    }

    /// Execute a command via the external Lean 4 `MetaM` backend while preserving
    /// TraceTT's unified 3-zone (`zone1`/`zone2`/`zone3`), `BACK`/`BAN`, and mask state.
    fn step_cmd_lean(&mut self, cmd: Cmd, cmd_toks: Vec<Token>) -> Reply {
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

    /// Close `hole_id` with `solved_term`, propagate up to ancestors/cuts, and advance DFS focus.
    fn close_hole(&mut self, hole_id: usize, solved_term: CoreTerm) -> Reply {
        if let Some(h) = self.state.holes.get_mut(&hole_id) {
            h.status = HoleStatus::Solved { term: solved_term.clone() };
            h.touched = true;
        }
        self.propagate_solved(hole_id, solved_term);

        if let Some(next_id) = self.find_next_open_hole() {
            self.state.focus = Some(next_id);
            // Non-silent branch-jump header (Spec Section 4.2)
            Reply::Ok(vec![self.full_goal_item(next_id)])
        } else {
            self.state.focus = None;
            Reply::Ok(Vec::new())
        }
    }

    fn propagate_solved(&mut self, child_id: usize, solved_term: CoreTerm) {
        let (parent_opt, cut_slot_opt) = {
            let h = &self.state.holes[&child_id];
            (h.parent, h.parent_cut_slot)
        };
        let Some(parent_id) = parent_opt else {
            return;
        };
        if let Some(slot) = cut_slot_opt {
            // Local cut finished! Unlock @slot and bind transparently in parent!
            if let Some(p) = self.state.holes.get_mut(&parent_id) {
                if let Some(b) = p.slots.get_mut(&slot) {
                    b.def = Some(solved_term);
                    b.locked = false;
                }
            }
            return;
        }
        // Normal child hole of parent's Refined term
        let all_done = if let Some(p) = self.state.holes.get_mut(&parent_id) {
            if let HoleStatus::Refined { term, children } = &mut p.status {
                *term = term.subst_hole(child_id, &solved_term);
                let children_clone = children.clone();
                let term_clone = term.clone();
                Some((children_clone, term_clone))
            } else {
                None
            }
        } else {
            None
        };
        if let Some((children, term_clone)) = all_done {
            let finished = children
                .iter()
                .all(|c| matches!(self.state.holes.get(c), Some(HoleInfo { status: HoleStatus::Solved { .. }, .. })));
            if finished {
                if let Some(p) = self.state.holes.get_mut(&parent_id) {
                    p.status = HoleStatus::Solved { term: term_clone.clone() };
                }
                self.propagate_solved(parent_id, term_clone);
            }
        }
    }

    /// DFS pre-order search for the next open hole (respecting active pending cut subtree first!).
    fn find_next_open_hole(&self) -> Option<usize> {
        // First check if there is any pending local cut hole that is open or has open descendants
        // Walk from root `?0` in DFS pre-order, checking any active cut on a node before its own open status.
        self.find_open_dfs(0)
    }

    fn find_open_dfs(&self, hole_id: usize) -> Option<usize> {
        let h = self.state.holes.get(&hole_id)?;
        // Check if any pending cut child of `hole_id` is still open
        for (&cid, ch) in &self.state.holes {
            if ch.parent == Some(hole_id) && ch.parent_cut_slot.is_some() {
                if let Some(open) = self.find_open_dfs(cid) {
                    return Some(open);
                }
            }
        }
        match &h.status {
            HoleStatus::Open => Some(hole_id),
            HoleStatus::Solved { .. } => None,
            HoleStatus::Refined { children, .. } => {
                for &c in children {
                    if let Some(open) = self.find_open_dfs(c) {
                        return Some(open);
                    }
                }
                None
            }
        }
    }

    fn full_goal_item(&self, hole_id: usize) -> GoalItem {
        let h = &self.state.holes[&hole_id];
        let ctx_delta = h.ctx.iter().enumerate().map(|(i, ty)| (i, ty.to_surface())).collect();
        GoalItem {
            ctx_delta,
            hole: hole_id,
            goal: h.goal.to_surface(),
        }
    }

    /// Build the live 3-zone token snapshot: `<BOS> Zone1 <Z2> Zone2 <Z3> Zone3 [<EOS>]`,
    /// honoring `self.config.wit_policy` (`All` | `Latest(k)` | `None`).
    ///
    /// Under `WitPolicy::Latest(k)`, the latest `k` `WIT`-bearing entries across Zone 2
    /// and Zone 3 (both `BAN` tombstones and diagnostic `FAIL ... WIT` turns) retain their
    /// `WIT [ ... ]` payload while older entries have their `WIT` stripped.
    pub fn snapshot_tokens(&self) -> Vec<Token> {
        let mut out = Vec::new();
        out.push(Token::Bos);
        for e in &self.zone1 {
            append_zone_entry(e, false, &mut out);
        }
        out.push(Token::Z2);
        let entry_has_wit = |e: &ZoneEntry| match e {
            ZoneEntry::Ban { ban_tokens } => ban_tokens.contains(&Token::Wit),
            ZoneEntry::Turn { reply_tokens, .. } => reply_tokens.contains(&Token::Wit),
        };
        let total_wits = self.zone2.iter().filter(|e| entry_has_wit(e)).count()
            + self.zone3.iter().filter(|z| entry_has_wit(&z.entry)).count();
        let mut wit_seen = 0usize;
        for e in &self.zone2 {
            let strip = match self.config.wit_policy {
                WitPolicy::All => false,
                WitPolicy::None => true,
                WitPolicy::Latest(k) => {
                    if entry_has_wit(e) {
                        let idx = wit_seen;
                        wit_seen += 1;
                        idx + k < total_wits
                    } else {
                        false
                    }
                }
            };
            append_zone_entry(e, strip, &mut out);
        }
        out.push(Token::Z3);
        for z in &self.zone3 {
            let strip = match self.config.wit_policy {
                WitPolicy::All => false,
                WitPolicy::None => true,
                WitPolicy::Latest(k) => {
                    if entry_has_wit(&z.entry) {
                        let idx = wit_seen;
                        wit_seen += 1;
                        idx + k < total_wits
                    } else {
                        false
                    }
                }
            };
            append_zone_entry(&z.entry, strip, &mut out);
        }
        if self.succeeded {
            out.push(Token::Eos);
        }
        out
    }

    pub fn snapshot_text(&self) -> String {
        detokenize(&self.snapshot_tokens())
    }

    pub fn active_ctx_len(&self) -> usize {
        self.state.focus.map_or(0, |id| self.state.holes[&id].ctx.len())
    }

    pub fn live_slots(&self) -> Vec<usize> {
        self.state.focus.map_or_else(Vec::new, |id| {
            self.state.holes[&id]
                .slots
                .iter()
                .filter(|(_, b)| !b.locked)
                .map(|(&k, _)| k)
                .collect()
        })
    }

    pub fn defined_lemmas(&self) -> Vec<usize> {
        self.lemmas.keys().copied().collect()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BackAction {
    Slot,
    TryHole,
    CutAbort,
}

fn append_zone_entry(e: &ZoneEntry, strip_wit: bool, out: &mut Vec<Token>) {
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

fn extend_without_wit(tokens: &[Token], out: &mut Vec<Token>) {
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

fn select_winning_fail(suffix: &[Z3Entry]) -> Option<FailDiag> {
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

fn filter_wit(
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
fn compact_to_surface(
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
