//! Bidirectional typechecker and elaborator for TraceTT v1.0-alpha (Track A + core forms).
//! Implements Spec Sections 4.1, 4.2, 4.3, 4.4 (hole rules), and 4.5 (Code typing).

use crate::ast::*;
use crate::core_term::*;
use crate::eval::*;
use num_traits::ToPrimitive;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone)]
pub struct SpawnedHole {
    pub id: usize,
    pub ctx_delta: Vec<(usize, CoreTerm)>,
    pub goal: CoreTerm,
}

#[derive(Debug, Clone)]
pub enum HolePolicy {
    /// No holes `?h` allowed anywhere in the term (e.g. `GOAL`, `LEARN`, `EVAL`, `STEP` non-cut, `CALL`).
    Forbidden,
    /// `TRY ?h := t`: holes must be fresh, linear, monotonically allocated starting at `next_hole`.
    TryMode {
        next_hole: usize,
        seen_holes: BTreeSet<usize>,
        spawned: Vec<SpawnedHole>,
    },
}

pub struct Checker<'a> {
    pub lemmas: &'a BTreeMap<usize, Binding>,
    pub slots: &'a BTreeMap<usize, Binding>,
    pub ctx: Vec<CoreTerm>,
    /// Local bound variables `^0` is `locals.last()`. Each entry is `(type, optional let-def)`.
    pub locals: Vec<(CoreTerm, Option<CoreTerm>)>,
    pub hole_policy: HolePolicy,
    pub fuel: usize,
    /// When true, `@k` and `$j` are rejected with `E_TERM` (used for closed `LEARN`/`CALL Lk`).
    pub closed_only: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sort {
    Prop,
    Type(u8),
}

impl Sort {
    pub fn to_core(self) -> CoreTerm {
        match self {
            Sort::Prop => CoreTerm::Prop,
            Sort::Type(u) => CoreTerm::Type(u),
        }
    }
}

impl<'a> Checker<'a> {
    pub fn new(
        lemmas: &'a BTreeMap<usize, Binding>,
        slots: &'a BTreeMap<usize, Binding>,
        ctx: Vec<CoreTerm>,
        hole_policy: HolePolicy,
        closed_only: bool,
    ) -> Self {
        Self {
            lemmas,
            slots,
            ctx,
            locals: Vec::new(),
            hole_policy,
            fuel: MAX_NBE_STEPS,
            closed_only,
        }
    }

    fn eval_ctx(&self) -> EvalCtx<'_> {
        EvalCtx::new(self.lemmas, self.slots, &self.ctx, self.fuel)
    }

    pub fn whnf(&mut self, t: &CoreTerm) -> Result<CoreTerm, ErrCode> {
        let mut ev = self.eval_ctx();
        let res = ev.whnf(t);
        self.fuel = ev.fuel;
        res
    }

    pub fn conv(&mut self, a: &CoreTerm, b: &CoreTerm) -> Result<bool, ErrCode> {
        let mut ev = self.eval_ctx();
        let res = ev.conv(a, b);
        self.fuel = ev.fuel;
        res
    }

    pub fn check_is_type(&mut self, t: &SurfaceTerm) -> Result<(CoreTerm, Sort), ErrCode> {
        let (ct, ty) = self.synth(t)?;
        let sort = self.as_sort(&ty)?;
        Ok((ct, sort))
    }

    pub fn as_sort(&mut self, ty: &CoreTerm) -> Result<Sort, ErrCode> {
        match self.whnf(ty)? {
            CoreTerm::Prop => Ok(Sort::Prop),
            CoreTerm::Type(u) => Ok(Sort::Type(u)),
            _ => Err(ErrCode::Type),
        }
    }

    pub fn is_prop_type(&mut self, ty: &CoreTerm) -> Result<bool, ErrCode> {
        let sort = self.synth_core_type(ty)?;
        Ok(matches!(self.whnf(&sort)?, CoreTerm::Prop))
    }

    /// Check `term ⇐ expected_ty` (bidirectional checking mode).
    pub fn check(&mut self, term: &SurfaceTerm, expected: &CoreTerm) -> Result<CoreTerm, ErrCode> {
        let exp_w = self.whnf(expected)?;
        match term {
            SurfaceTerm::Hole(h) => {
                // Capture current local binders into ctx_delta of the spawned hole?
                // Wait: in TraceTT, holes under local binders `lam` bind fresh `$d, ...`!
                // Replace any `Loc` in `expected` corresponding to `locals` with new `$` ctx vars!
                self.check_hole(*h, expected)
            }
            SurfaceTerm::Pair(a, b) => match exp_w {
                CoreTerm::Sig(ta, tb) => {
                    // Reject hole in `a` if `tb` depends on `^0` and `b` also introduces a hole!
                    let ca = self.check(a, &ta)?;
                    let tb_inst = tb.subst_loc_and_pop(&ca);
                    let cb = self.check(b, &tb_inst)?;
                    if tb.has_free_loc(0) {
                        let mut sa = BTreeSet::new();
                        let mut ca_ctx = BTreeSet::new();
                        let mut ha = BTreeSet::new();
                        ca.collect_refs(&mut sa, &mut ca_ctx, &mut ha);
                        let mut sb = BTreeSet::new();
                        let mut cb_ctx = BTreeSet::new();
                        let mut hb = BTreeSet::new();
                        cb.collect_refs(&mut sb, &mut cb_ctx, &mut hb);
                        if !ha.is_empty() && !hb.is_empty() {
                            return Err(ErrCode::Unif);
                        }
                    }
                    Ok(CoreTerm::Pair(Box::new(ca), Box::new(cb)))
                }
                CoreTerm::And(p, q) => {
                    let ca = self.check(a, &p)?;
                    let cb = self.check(b, &q)?;
                    Ok(CoreTerm::Pair(Box::new(ca), Box::new(cb)))
                }
                CoreTerm::Ex(ta, tp) => {
                    let ca = self.check(a, &ta)?;
                    let tp_inst = tp.subst_loc_and_pop(&ca);
                    let cb = self.check(b, &tp_inst)?;
                    if tp.has_free_loc(0) {
                        let (mut s1, mut c1, mut h1) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
                        let (mut s2, mut c2, mut h2) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
                        ca.collect_refs(&mut s1, &mut c1, &mut h1);
                        cb.collect_refs(&mut s2, &mut c2, &mut h2);
                        if !h1.is_empty() && !h2.is_empty() {
                            return Err(ErrCode::Unif);
                        }
                    }
                    Ok(CoreTerm::Pair(Box::new(ca), Box::new(cb)))
                }
                _ => Err(ErrCode::Type),
            },
            SurfaceTerm::Inl(a) => match exp_w {
                CoreTerm::Or(p, _) => Ok(CoreTerm::Inl(Box::new(self.check(a, &p)?))),
                _ => Err(ErrCode::Type),
            },
            SurfaceTerm::Inr(b) => match exp_w {
                CoreTerm::Or(_, q) => Ok(CoreTerm::Inr(Box::new(self.check(b, &q)?))),
                _ => Err(ErrCode::Type),
            },
            SurfaceTerm::Refl => match exp_w {
                CoreTerm::Eq(_ty, lhs, rhs) => {
                    if self.conv(&lhs, &rhs)? {
                        Ok(CoreTerm::Refl)
                    } else {
                        Err(ErrCode::Unif)
                    }
                }
                _ => Err(ErrCode::Type),
            },
            SurfaceTerm::Decide => {
                // Expected must be a Prop
                if !self.is_prop_type(&exp_w)? {
                    return Err(ErrCode::Type);
                }
                if !self.locals.is_empty() {
                    return Err(ErrCode::Unsup);
                }
                let mut ev = self.eval_ctx();
                let res = ev.eval_decide(&exp_w);
                self.fuel = ev.fuel;
                res?;
                Ok(CoreTerm::Decide)
            }
            SurfaceTerm::Dne(pf) => {
                if !self.is_prop_type(&exp_w)? {
                    return Err(ErrCode::Type);
                }
                let nn = CoreTerm::Not(Box::new(CoreTerm::Not(Box::new(expected.clone()))));
                let cpf = self.check(pf, &nn)?;
                Ok(CoreTerm::Dne(Box::new(cpf)))
            }
            SurfaceTerm::Absurd(ty_arg, pf) => {
                let target = if matches!(ty_arg.as_ref(), SurfaceTerm::Wildcard) {
                    expected.clone()
                } else {
                    let (ct, _) = self.check_is_type(ty_arg)?;
                    if !self.conv(&ct, expected)? {
                        return Err(ErrCode::Unif);
                    }
                    ct
                };
                let cpf = self.check(pf, &CoreTerm::Bot)?;
                Ok(CoreTerm::Absurd(Box::new(target), Box::new(cpf)))
            }
            SurfaceTerm::Lam(arg_ty, body) => match exp_w {
                CoreTerm::Pi(dom, cod) => {
                    let (carg_ty, _) = self.check_is_type(arg_ty)?;
                    if !self.conv(&carg_ty, &dom)? {
                        return Err(ErrCode::Unif);
                    }
                    self.locals.push((carg_ty.clone(), None));
                    let res = self.check(body, &cod);
                    self.locals.pop();
                    Ok(CoreTerm::Lam(Box::new(carg_ty), Box::new(res?)))
                }
                _ => Err(ErrCode::Type),
            },
            SurfaceTerm::Let(ty_s, def_s, body_s) => {
                let (cty, _) = self.check_is_type(ty_s)?;
                let cdef = self.check(def_s, &cty)?;
                self.locals.push((cty.clone(), Some(cdef.clone())));
                let shifted_exp = expected.shift(1, 0);
                let res = self.check(body_s, &shifted_exp);
                self.locals.pop();
                Ok(CoreTerm::Let(Box::new(cty), Box::new(cdef), Box::new(res?)))
            }
            SurfaceTerm::Ite(c, th, el) => {
                let cc = self.check(c, &CoreTerm::Bool)?;
                let cth = self.check(th, expected)?;
                let cel = self.check(el, expected)?;
                Ok(CoreTerm::Ite(Box::new(cc), Box::new(cth), Box::new(cel)))
            }
            SurfaceTerm::Code(code_expr) => match exp_w {
                CoreTerm::Code(ta, tb) => {
                    ta.check_arity()?;
                    tb.check_arity()?;
                    let delta = vec![ta];
                    let cc = self.check_code(code_expr, &delta, &tb)?;
                    Ok(CoreTerm::CodeExpr(cc))
                }
                _ => Err(ErrCode::Type),
            },
            // Bare overloaded StdSym in checking mode (Section 4.3)
            SurfaceTerm::Std(sym) => self.check_bare_std(*sym, &exp_w),
            _ => {
                let (ct, inferred) = self.synth(term)?;
                if self.conv(&inferred, expected)? {
                    Ok(ct)
                } else {
                    Err(ErrCode::Unif)
                }
            }
        }
    }

    fn check_hole(&mut self, hole_id: usize, expected: &CoreTerm) -> Result<CoreTerm, ErrCode> {
        let HolePolicy::TryMode { next_hole, seen_holes, spawned } = &mut self.hole_policy else {
            return Err(ErrCode::Term);
        };
        if seen_holes.contains(&hole_id) || hole_id != *next_hole {
            return Err(ErrCode::Term);
        }
        seen_holes.insert(hole_id);
        *next_hole += 1;

        // Convert any enclosing `locals` into fresh `$d..$(d+m-1)` context delta entries
        let base_d = self.ctx.len();
        let m = self.locals.len();
        let mut ctx_delta = Vec::with_capacity(m);
        for (i, (loc_ty, _)) in self.locals.iter().enumerate() {
            // loc_ty lives at local depth `i`; substitute its `Loc(k)` with `Ctx(base_d + i - 1 - k)`
            let mut ty_closed = loc_ty.clone();
            for j in 0..i {
                let loc_idx = i - 1 - j;
                ty_closed = ty_closed.subst_loc(loc_idx, &CoreTerm::Ctx(base_d + j));
            }
            ctx_delta.push((base_d + i, ty_closed));
        }
        // Substitute `Loc` 0..m in `expected` with `Ctx(base_d + m - 1)..Ctx(base_d)`
        let mut goal_closed = expected.clone();
        for j in 0..m {
            let loc_idx = m - 1 - j;
            goal_closed = goal_closed.subst_loc(loc_idx, &CoreTerm::Ctx(base_d + j));
        }
        // β-normalize goal while preserving `@k`, `Lk`, and macros
        let mut ev = EvalCtx::new(self.lemmas, self.slots, &self.ctx, self.fuel);
        let goal_norm = ev.beta_normalize_goal(&goal_closed)?;
        self.fuel = ev.fuel;

        spawned.push(SpawnedHole {
            id: hole_id,
            ctx_delta,
            goal: goal_norm,
        });
        Ok(CoreTerm::Hole(hole_id))
    }

    /// Synthesize `(core_term, type)` in inference mode.
    pub fn synth(&mut self, term: &SurfaceTerm) -> Result<(CoreTerm, CoreTerm), ErrCode> {
        match term {
            SurfaceTerm::Hole(_) => Err(ErrCode::Term),
            SurfaceTerm::Wildcard => Err(ErrCode::Type),
            SurfaceTerm::Prop => Ok((CoreTerm::Prop, CoreTerm::Type(0))),
            SurfaceTerm::Type(u) => {
                if *u >= 15 {
                    Err(ErrCode::Unsup)
                } else {
                    Ok((CoreTerm::Type(*u), CoreTerm::Type(*u + 1)))
                }
            }
            SurfaceTerm::Bot => Ok((CoreTerm::Bot, CoreTerm::Prop)),
            SurfaceTerm::Top => Ok((CoreTerm::Top, CoreTerm::Prop)),
            SurfaceTerm::Unit => Ok((CoreTerm::Unit, CoreTerm::Top)),
            SurfaceTerm::Bool => Ok((CoreTerm::Bool, CoreTerm::Type(0))),
            SurfaceTerm::True => Ok((CoreTerm::BoolLit(true), CoreTerm::Bool)),
            SurfaceTerm::False => Ok((CoreTerm::BoolLit(false), CoreTerm::Bool)),
            SurfaceTerm::NatLit(n) => {
                EvalCtx::check_nat_bits(n)?;
                Ok((CoreTerm::NatLit(n.clone()), CoreTerm::Nat))
            }
            SurfaceTerm::IntLit(n) => {
                EvalCtx::check_int_bits(n)?;
                Ok((CoreTerm::IntLit(n.clone()), CoreTerm::Int))
            }
            SurfaceTerm::BvType(w) => {
                if *w == 0 || *w > MAX_BV_WIDTH {
                    return Err(ErrCode::Unsup);
                }
                Ok((CoreTerm::Bv(*w), CoreTerm::Type(0)))
            }
            SurfaceTerm::BvLit(w, v) => {
                if *w == 0 || *w > MAX_BV_WIDTH {
                    return Err(ErrCode::Unsup);
                }
                if v >= &bv_modulus(*w) {
                    return Err(ErrCode::Type);
                }
                Ok((CoreTerm::BvLit(*w, v.clone()), CoreTerm::Bv(*w)))
            }
            SurfaceTerm::LocVar(k) => {
                if *k >= self.locals.len() {
                    return Err(ErrCode::Type);
                }
                let idx = self.locals.len() - 1 - *k;
                let ty = self.locals[idx].0.shift((*k + 1) as isize, 0);
                Ok((CoreTerm::Loc(*k), ty))
            }
            SurfaceTerm::CtxVar(j) => {
                if self.closed_only {
                    return Err(ErrCode::Term);
                }
                let ty = self.ctx.get(*j).ok_or(ErrCode::Type)?.clone();
                // Shift by current local depth (ctx types have no free Locs, so shifting is no-op, but safe)
                Ok((CoreTerm::Ctx(*j), ty))
            }
            SurfaceTerm::Slot(k) => {
                if self.closed_only {
                    return Err(ErrCode::Term);
                }
                let b = self.slots.get(k).ok_or(ErrCode::Type)?;
                if b.locked {
                    return Err(ErrCode::Term);
                }
                Ok((CoreTerm::Slot(*k), b.ty.clone()))
            }
            SurfaceTerm::Lemma(k) => {
                let b = self.lemmas.get(k).ok_or(ErrCode::Type)?;
                Ok((CoreTerm::Lemma(*k), b.ty.clone()))
            }
            SurfaceTerm::Zext(w_out, x) => {
                if *w_out == 0 || *w_out > MAX_BV_WIDTH {
                    return Err(ErrCode::Unsup);
                }
                let (cx, tx) = self.synth(x)?;
                match self.whnf(&tx)? {
                    CoreTerm::Bv(w_in) if *w_out >= w_in => {
                        Ok((CoreTerm::Zext(w_in, *w_out, Box::new(cx)), CoreTerm::Bv(*w_out)))
                    }
                    _ => Err(ErrCode::Type),
                }
            }
            SurfaceTerm::Sext(w_out, x) => {
                if *w_out == 0 || *w_out > MAX_BV_WIDTH {
                    return Err(ErrCode::Unsup);
                }
                let (cx, tx) = self.synth(x)?;
                match self.whnf(&tx)? {
                    CoreTerm::Bv(w_in) if *w_out >= w_in => {
                        Ok((CoreTerm::Sext(w_in, *w_out, Box::new(cx)), CoreTerm::Bv(*w_out)))
                    }
                    _ => Err(ErrCode::Type),
                }
            }
            SurfaceTerm::Extract(hi, lo, x) => {
                let (cx, tx) = self.synth(x)?;
                match self.whnf(&tx)? {
                    CoreTerm::Bv(w_in) => {
                        let hi_u = hi.to_u32().ok_or(ErrCode::Type)?;
                        let lo_u = lo.to_u32().ok_or(ErrCode::Type)?;
                        if lo_u <= hi_u && hi_u < w_in {
                            let w_out = hi_u - lo_u + 1;
                            Ok((CoreTerm::Extract(w_in, hi_u, lo_u, Box::new(cx)), CoreTerm::Bv(w_out)))
                        } else {
                            Err(ErrCode::Type)
                        }
                    }
                    _ => Err(ErrCode::Type),
                }
            }
            SurfaceTerm::Pi(a, b) => {
                let (ca, sa) = self.check_is_type(a)?;
                self.locals.push((ca.clone(), None));
                let res = self.check_is_type(b);
                self.locals.pop();
                let (cb, sb) = res?;
                let sort = pi_sort(sa, sb);
                Ok((CoreTerm::Pi(Box::new(ca), Box::new(cb)), sort.to_core()))
            }
            SurfaceTerm::Arrow(a, b) => {
                let (ca, sa) = self.check_is_type(a)?;
                let (cb, sb) = self.check_is_type(b)?;
                let sort = pi_sort(sa, sb);
                // Non-binding arrow: shift cb up by 1 so it does not capture ^0!
                Ok((CoreTerm::Pi(Box::new(ca), Box::new(cb.shift(1, 0))), sort.to_core()))
            }
            SurfaceTerm::Sig(a, b) => {
                let (ca, sa) = self.check_is_type(a)?;
                let Sort::Type(i) = sa else {
                    return Err(ErrCode::Type);
                };
                self.locals.push((ca.clone(), None));
                let res = self.check_is_type(b);
                self.locals.pop();
                let (cb, sb) = res?;
                let sort = match sb {
                    Sort::Prop => Sort::Type(i),
                    Sort::Type(j) => Sort::Type(i.max(j)),
                };
                Ok((CoreTerm::Sig(Box::new(ca), Box::new(cb)), sort.to_core()))
            }
            SurfaceTerm::Ex(a, p) => {
                let (ca, _sa) = self.check_is_type(a)?;
                self.locals.push((ca.clone(), None));
                let res = self.check_is_type(p);
                self.locals.pop();
                let (cp, sp) = res?;
                if sp != Sort::Prop {
                    return Err(ErrCode::Type);
                }
                Ok((CoreTerm::Ex(Box::new(ca), Box::new(cp)), CoreTerm::Prop))
            }
            SurfaceTerm::Lam(arg_ty, body) => {
                let (carg_ty, _) = self.check_is_type(arg_ty)?;
                self.locals.push((carg_ty.clone(), None));
                let res = self.synth(body);
                self.locals.pop();
                let (cbody, tbody) = res?;
                Ok((
                    CoreTerm::Lam(Box::new(carg_ty.clone()), Box::new(cbody)),
                    CoreTerm::Pi(Box::new(carg_ty), Box::new(tbody)),
                ))
            }
            SurfaceTerm::Let(ty_s, def_s, body_s) => {
                let (cty, _) = self.check_is_type(ty_s)?;
                let cdef = self.check(def_s, &cty)?;
                self.locals.push((cty.clone(), Some(cdef.clone())));
                let res = self.synth(body_s);
                self.locals.pop();
                let (cbody, tbody) = res?;
                let res_ty = tbody.subst_loc_and_pop(&cdef);
                Ok((CoreTerm::Let(Box::new(cty), Box::new(cdef), Box::new(cbody)), res_ty))
            }
            SurfaceTerm::Fst(p) => {
                let (cp, tp) = self.synth(p)?;
                match self.whnf(&tp)? {
                    CoreTerm::Sig(ta, _) => Ok((CoreTerm::Fst(Box::new(cp)), *ta)),
                    CoreTerm::And(p1, _) => Ok((CoreTerm::Fst(Box::new(cp)), *p1)),
                    _ => Err(ErrCode::Type),
                }
            }
            SurfaceTerm::Snd(p) => {
                let (cp, tp) = self.synth(p)?;
                match self.whnf(&tp)? {
                    CoreTerm::Sig(_, tb) => {
                        let res_ty = tb.subst_loc_and_pop(&CoreTerm::Fst(Box::new(cp.clone())));
                        Ok((CoreTerm::Snd(Box::new(cp)), res_ty))
                    }
                    CoreTerm::And(_, q) => Ok((CoreTerm::Snd(Box::new(cp)), *q)),
                    _ => Err(ErrCode::Type),
                }
            }
            SurfaceTerm::Ite(c, th, el) => {
                let cc = self.check(c, &CoreTerm::Bool)?;
                let (cth, tth) = self.synth(th)?;
                let cel = self.check(el, &tth)?;
                Ok((CoreTerm::Ite(Box::new(cc), Box::new(cth), Box::new(cel)), tth))
            }
            SurfaceTerm::Eq(ty_s, x_s, y_s) => {
                let (cty, cx, cy) = if matches!(ty_s.as_ref(), SurfaceTerm::Wildcard) {
                    if let Ok((cx, tx)) = self.synth(x_s) {
                        let cy = self.check(y_s, &tx)?;
                        (tx, cx, cy)
                    } else {
                        let (cy, ty) = self.synth(y_s)?;
                        let cx = self.check(x_s, &ty)?;
                        (ty, cx, cy)
                    }
                } else {
                    let (cty, _) = self.check_is_type(ty_s)?;
                    let cx = self.check(x_s, &cty)?;
                    let cy = self.check(y_s, &cty)?;
                    (cty, cx, cy)
                };
                Ok((CoreTerm::Eq(Box::new(cty), Box::new(cx), Box::new(cy)), CoreTerm::Prop))
            }
            SurfaceTerm::Subst(motive_s, eq_s, pf_s) => {
                let (ceq, teq) = self.synth(eq_s)?;
                let CoreTerm::Eq(ty_a, lhs, rhs) = self.whnf(&teq)? else {
                    return Err(ErrCode::Type);
                };
                let (cmot, tmot) = self.synth(motive_s)?;
                let CoreTerm::Pi(dom, cod) = self.whnf(&tmot)? else {
                    return Err(ErrCode::Type);
                };
                if !self.conv(&dom, &ty_a)? {
                    return Err(ErrCode::Unif);
                }
                let _ = self.as_sort(&cod)?;
                let px = CoreTerm::App(Box::new(cmot.clone()), lhs.clone());
                let py = CoreTerm::App(Box::new(cmot.clone()), rhs.clone());
                let cpf = self.check(pf_s, &px)?;
                Ok((
                    CoreTerm::Subst {
                        ty: ty_a,
                        lhs,
                        rhs,
                        motive: Box::new(cmot),
                        eq: Box::new(ceq),
                        pf: Box::new(cpf),
                    },
                    py,
                ))
            }
            SurfaceTerm::Absurd(ty_s, pf_s) => {
                let (cty, _) = self.check_is_type(ty_s)?;
                let cpf = self.check(pf_s, &CoreTerm::Bot)?;
                Ok((CoreTerm::Absurd(Box::new(cty.clone()), Box::new(cpf)), cty))
            }
            SurfaceTerm::Std(sym) => self.synth_bare_std(*sym),
            SurfaceTerm::App(head, args) => self.synth_app(head, args),
            // Checking-only forms cannot synthesize
            SurfaceTerm::Pair(_, _)
            | SurfaceTerm::Inl(_)
            | SurfaceTerm::Inr(_)
            | SurfaceTerm::Refl
            | SurfaceTerm::Decide
            | SurfaceTerm::Dne(_)
            | SurfaceTerm::Code(_) => Err(ErrCode::Type),
            // Track B forms (not in v1.0-alpha Track A)
            SurfaceTerm::Nil(_) | SurfaceTerm::Elim { .. } => Err(ErrCode::Unsup),
        }
    }

    fn synth_bare_std(&mut self, sym: StdSym) -> Result<(CoreTerm, CoreTerm), ErrCode> {
        match sym {
            StdSym::Nat => Ok((CoreTerm::Nat, CoreTerm::Type(0))),
            StdSym::Int => Ok((CoreTerm::Int, CoreTerm::Type(0))),
            StdSym::Succ => Ok((
                CoreTerm::Lam(Box::new(CoreTerm::Nat), Box::new(CoreTerm::Succ(Box::new(CoreTerm::Loc(0))))),
                CoreTerm::Pi(Box::new(CoreTerm::Nat), Box::new(CoreTerm::Nat)),
            )),
            StdSym::Ipos => Ok((
                CoreTerm::Lam(Box::new(CoreTerm::Nat), Box::new(CoreTerm::Ipos(Box::new(CoreTerm::Loc(0))))),
                CoreTerm::Pi(Box::new(CoreTerm::Nat), Box::new(CoreTerm::Int)),
            )),
            StdSym::Ineg => Ok((
                CoreTerm::Lam(Box::new(CoreTerm::Nat), Box::new(CoreTerm::Ineg(Box::new(CoreTerm::Loc(0))))),
                CoreTerm::Pi(Box::new(CoreTerm::Nat), Box::new(CoreTerm::Int)),
            )),
            StdSym::Not => Ok((
                CoreTerm::Lam(Box::new(CoreTerm::Prop), Box::new(CoreTerm::Not(Box::new(CoreTerm::Loc(0))))),
                CoreTerm::Pi(Box::new(CoreTerm::Prop), Box::new(CoreTerm::Prop)),
            )),
            StdSym::And => Ok((
                CoreTerm::Lam(
                    Box::new(CoreTerm::Prop),
                    Box::new(CoreTerm::Lam(
                        Box::new(CoreTerm::Prop),
                        Box::new(CoreTerm::And(Box::new(CoreTerm::Loc(1)), Box::new(CoreTerm::Loc(0)))),
                    )),
                ),
                CoreTerm::Pi(
                    Box::new(CoreTerm::Prop),
                    Box::new(CoreTerm::Pi(Box::new(CoreTerm::Prop), Box::new(CoreTerm::Prop))),
                ),
            )),
            StdSym::Or => Ok((
                CoreTerm::Lam(
                    Box::new(CoreTerm::Prop),
                    Box::new(CoreTerm::Lam(
                        Box::new(CoreTerm::Prop),
                        Box::new(CoreTerm::Or(Box::new(CoreTerm::Loc(1)), Box::new(CoreTerm::Loc(0)))),
                    )),
                ),
                CoreTerm::Pi(
                    Box::new(CoreTerm::Prop),
                    Box::new(CoreTerm::Pi(Box::new(CoreTerm::Prop), Box::new(CoreTerm::Prop))),
                ),
            )),
            StdSym::Iff => Ok((
                CoreTerm::Lam(
                    Box::new(CoreTerm::Prop),
                    Box::new(CoreTerm::Lam(
                        Box::new(CoreTerm::Prop),
                        Box::new(CoreTerm::Iff(Box::new(CoreTerm::Loc(1)), Box::new(CoreTerm::Loc(0)))),
                    )),
                ),
                CoreTerm::Pi(
                    Box::new(CoreTerm::Prop),
                    Box::new(CoreTerm::Pi(Box::new(CoreTerm::Prop), Box::new(CoreTerm::Prop))),
                ),
            )),
            // Bare overloaded or universe-polymorphic StdSym forbidden in synthesis mode (Section 4.3)
            _ => Err(ErrCode::Type),
        }
    }

    fn check_bare_std(&mut self, sym: StdSym, expected: &CoreTerm) -> Result<CoreTerm, ErrCode> {
        if let Some(op) = std_to_binop(sym) {
            if let CoreTerm::Pi(a, rest) = expected {
                if !rest.has_free_loc(0) {
                    if let CoreTerm::Pi(b, ret) = self.whnf(&rest.unshift(1, 0))? {
                        if !ret.has_free_loc(0) {
                            let aw = self.whnf(a)?;
                            let bw = self.whnf(&b)?;
                            let retw = self.whnf(&ret.unshift(1, 0))?;
                            if let Some(c) = Carrier::from_core(&aw) {
                                if valid_binop_carrier(op, c) && self.conv(&aw, &bw)? {
                                    let exp_ret = if op.is_bool_result() { CoreTerm::Bool } else { aw.clone() };
                                    if self.conv(&retw, &exp_ret)? {
                                        return Ok(CoreTerm::Lam(
                                            Box::new(aw.clone()),
                                            Box::new(CoreTerm::Lam(
                                                Box::new(aw),
                                                Box::new(CoreTerm::BinOp(
                                                    op,
                                                    c,
                                                    Box::new(CoreTerm::Loc(1)),
                                                    Box::new(CoreTerm::Loc(0)),
                                                )),
                                            )),
                                        ));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            return Err(ErrCode::Type);
        }
        let (ct, inf) = self.synth_bare_std(sym)?;
        if self.conv(&inf, expected)? {
            Ok(ct)
        } else {
            Err(ErrCode::Unif)
        }
    }

    fn synth_app(&mut self, head: &SurfaceTerm, args: &[SurfaceTerm]) -> Result<(CoreTerm, CoreTerm), ErrCode> {
        if let SurfaceTerm::Std(sym) = head {
            return self.synth_std_app(*sym, args);
        }
        let (mut cf, mut tf) = self.synth(head)?;
        for arg in args {
            let tw = self.whnf(&tf)?;
            let CoreTerm::Pi(dom, cod) = tw else {
                return Err(ErrCode::Type);
            };
            let ca = self.check(arg, &dom)?;
            tf = cod.subst_loc_and_pop(&ca);
            cf = CoreTerm::App(Box::new(cf), Box::new(ca));
        }
        Ok((cf, tf))
    }

    fn synth_std_app(&mut self, sym: StdSym, args: &[SurfaceTerm]) -> Result<(CoreTerm, CoreTerm), ErrCode> {
        match sym {
            StdSym::Code => {
                if args.len() != 2 {
                    return Err(ErrCode::Type);
                }
                let (ca, _) = self.check_is_type(&args[0])?;
                let (cb, _) = self.check_is_type(&args[1])?;
                let fa = FType::from_core(&self.whnf(&ca)?).ok_or(ErrCode::Type)?;
                let fb = FType::from_core(&self.whnf(&cb)?).ok_or(ErrCode::Type)?;
                fa.check_arity()?;
                fb.check_arity()?;
                Ok((CoreTerm::Code(fa, fb), CoreTerm::Type(0)))
            }
            StdSym::Run => {
                if args.is_empty() || args.len() > 2 {
                    return Err(ErrCode::Type);
                }
                if args.len() == 1 {
                    let (cc, tc) = self.synth(&args[0])?;
                    let CoreTerm::Code(ta, tb) = self.whnf(&tc)? else {
                        return Err(ErrCode::Type);
                    };
                    let fn_ty = CoreTerm::Pi(
                        Box::new(ta.to_core()),
                        Box::new(tb.to_core().shift(1, 0)),
                    );
                    Ok((CoreTerm::Run(ta, tb, Box::new(cc), None), fn_ty))
                } else {
                    // 2-arg (run c x): synthesize c if possible, else synthesize x then check/synth c as CodeExpr
                    if let SurfaceTerm::Code(code_expr) = &args[0] {
                        let (cx, tx) = self.synth(&args[1])?;
                        let ta = FType::from_core(&self.whnf(&tx)?).ok_or(ErrCode::Type)?;
                        ta.check_arity()?;
                        let (cc, tb) = self.synth_code(code_expr, &[ta.clone()])?;
                        Ok((
                            CoreTerm::Run(ta, tb.clone(), Box::new(CoreTerm::CodeExpr(cc)), Some(Box::new(cx))),
                            tb.to_core(),
                        ))
                    } else {
                        let (cc, tc) = self.synth(&args[0])?;
                        let CoreTerm::Code(ta, tb) = self.whnf(&tc)? else {
                            return Err(ErrCode::Type);
                        };
                        let cx = self.check(&args[1], &ta.to_core())?;
                        Ok((CoreTerm::Run(ta, tb.clone(), Box::new(cc), Some(Box::new(cx))), tb.to_core()))
                    }
                }
            }
            StdSym::Cost => {
                if args.len() != 1 {
                    return Err(ErrCode::Type);
                }
                let (cc, tc) = self.synth(&args[0])?;
                let CoreTerm::Code(ta, tb) = self.whnf(&tc)? else {
                    return Err(ErrCode::Type);
                };
                Ok((CoreTerm::Cost(ta, tb, Box::new(cc)), CoreTerm::Nat))
            }
            StdSym::And => {
                if args.len() != 2 { return Err(ErrCode::Type); }
                let (a, sa) = self.check_is_type(&args[0])?;
                let (b, sb) = self.check_is_type(&args[1])?;
                if sa != Sort::Prop || sb != Sort::Prop { return Err(ErrCode::Type); }
                Ok((CoreTerm::And(Box::new(a), Box::new(b)), CoreTerm::Prop))
            }
            StdSym::Or => {
                if args.len() != 2 { return Err(ErrCode::Type); }
                let (a, sa) = self.check_is_type(&args[0])?;
                let (b, sb) = self.check_is_type(&args[1])?;
                if sa != Sort::Prop || sb != Sort::Prop { return Err(ErrCode::Type); }
                Ok((CoreTerm::Or(Box::new(a), Box::new(b)), CoreTerm::Prop))
            }
            StdSym::Not => {
                if args.len() != 1 { return Err(ErrCode::Type); }
                let (a, sa) = self.check_is_type(&args[0])?;
                if sa != Sort::Prop { return Err(ErrCode::Type); }
                Ok((CoreTerm::Not(Box::new(a)), CoreTerm::Prop))
            }
            StdSym::Iff => {
                if args.len() != 2 { return Err(ErrCode::Type); }
                let (a, sa) = self.check_is_type(&args[0])?;
                let (b, sb) = self.check_is_type(&args[1])?;
                if sa != Sort::Prop || sb != Sort::Prop { return Err(ErrCode::Type); }
                Ok((CoreTerm::Iff(Box::new(a), Box::new(b)), CoreTerm::Prop))
            }
            StdSym::Eqv => {
                if args.len() != 4 { return Err(ErrCode::Type); }
                let a_opt = if matches!(args[0], SurfaceTerm::Wildcard) {
                    None
                } else {
                    Some(self.check_is_type(&args[0])?.0)
                };
                let b_opt = if matches!(args[1], SurfaceTerm::Wildcard) {
                    None
                } else {
                    Some(self.check_is_type(&args[1])?.0)
                };
                // Infer (A -> B) from f (fallback g)
                let (ta, tb, cf, cg) = if let Ok((cf, tf)) = self.synth(&args[2]) {
                    let CoreTerm::Pi(dom, cod) = self.whnf(&tf)? else {
                        return Err(ErrCode::Type);
                    };
                    if cod.has_free_loc(0) {
                        return Err(ErrCode::Type);
                    }
                    let cod_u = cod.unshift(1, 0);
                    if let Some(ref ea) = a_opt {
                        if !self.conv(ea, &dom)? { return Err(ErrCode::Unif); }
                    }
                    if let Some(ref eb) = b_opt {
                        if !self.conv(eb, &cod_u)? { return Err(ErrCode::Unif); }
                    }
                    let ta = a_opt.unwrap_or(*dom);
                    let tb = b_opt.unwrap_or(cod_u);
                    let fn_ty = CoreTerm::Pi(Box::new(ta.clone()), Box::new(tb.shift(1, 0)));
                    let cg = self.check(&args[3], &fn_ty)?;
                    (ta, tb, cf, cg)
                } else {
                    let (cg, tg) = self.synth(&args[3])?;
                    let CoreTerm::Pi(dom, cod) = self.whnf(&tg)? else {
                        return Err(ErrCode::Type);
                    };
                    if cod.has_free_loc(0) {
                        return Err(ErrCode::Type);
                    }
                    let cod_u = cod.unshift(1, 0);
                    if let Some(ref ea) = a_opt {
                        if !self.conv(ea, &dom)? { return Err(ErrCode::Unif); }
                    }
                    if let Some(ref eb) = b_opt {
                        if !self.conv(eb, &cod_u)? { return Err(ErrCode::Unif); }
                    }
                    let ta = a_opt.unwrap_or(*dom);
                    let tb = b_opt.unwrap_or(cod_u);
                    let fn_ty = CoreTerm::Pi(Box::new(ta.clone()), Box::new(tb.shift(1, 0)));
                    let cf = self.check(&args[2], &fn_ty)?;
                    (ta, tb, cf, cg)
                };
                Ok((CoreTerm::Eqv(Box::new(ta), Box::new(tb), Box::new(cf), Box::new(cg)), CoreTerm::Prop))
            }
            StdSym::Succ => {
                if args.len() != 1 { return Err(ErrCode::Type); }
                let cx = self.check(&args[0], &CoreTerm::Nat)?;
                Ok((CoreTerm::Succ(Box::new(cx)), CoreTerm::Nat))
            }
            StdSym::Ipos => {
                if args.len() != 1 { return Err(ErrCode::Type); }
                let cx = self.check(&args[0], &CoreTerm::Nat)?;
                Ok((CoreTerm::Ipos(Box::new(cx)), CoreTerm::Int))
            }
            StdSym::Ineg => {
                if args.len() != 1 { return Err(ErrCode::Type); }
                let cx = self.check(&args[0], &CoreTerm::Nat)?;
                Ok((CoreTerm::Ineg(Box::new(cx)), CoreTerm::Int))
            }
            StdSym::Bnot => {
                if args.len() != 1 { return Err(ErrCode::Type); }
                let (cx, tx) = self.synth(&args[0])?;
                let c = Carrier::from_core(&self.whnf(&tx)?).ok_or(ErrCode::Type)?;
                if !matches!(c, Carrier::Bool | Carrier::Bv(_)) {
                    return Err(ErrCode::Type);
                }
                Ok((CoreTerm::Bnot(c, Box::new(cx)), c.to_core()))
            }
            StdSym::Concat => {
                if args.len() != 2 { return Err(ErrCode::Type); }
                let (ca, ta) = self.synth(&args[0])?;
                let (cb, tb) = self.synth(&args[1])?;
                match (self.whnf(&ta)?, self.whnf(&tb)?) {
                    (CoreTerm::Bv(w1), CoreTerm::Bv(w2)) => {
                        let w = w1.checked_add(w2).ok_or(ErrCode::Unsup)?;
                        if w > MAX_BV_WIDTH {
                            return Err(ErrCode::Unsup);
                        }
                        Ok((CoreTerm::BvConcat(w1, w2, Box::new(ca), Box::new(cb)), CoreTerm::Bv(w)))
                    }
                    _ => Err(ErrCode::Type),
                }
            }
            StdSym::Eqb => {
                if args.len() != 2 { return Err(ErrCode::Type); }
                let (cty, ca, cb) = if let Ok((ca, ta)) = self.synth(&args[0]) {
                    let cb = self.check(&args[1], &ta)?;
                    (ta, ca, cb)
                } else {
                    let (cb, tb) = self.synth(&args[1])?;
                    let ca = self.check(&args[0], &tb)?;
                    (tb, ca, cb)
                };
                let tw = self.whnf(&cty)?;
                let ft = FType::from_core(&tw).ok_or(ErrCode::Type)?;
                ft.check_arity()?;
                Ok((CoreTerm::Eqb(Box::new(tw), Box::new(ca), Box::new(cb)), CoreTerm::Bool))
            }
            StdSym::Lt | StdSym::Le | StdSym::SLt | StdSym::SLe => {
                if args.len() != 2 { return Err(ErrCode::Type); }
                let op = match sym {
                    StdSym::Lt => CmpPropOp::Lt,
                    StdSym::Le => CmpPropOp::Le,
                    StdSym::SLt => CmpPropOp::SLt,
                    StdSym::SLe => CmpPropOp::SLe,
                    _ => unreachable!(),
                };
                let (ca, ta, cb) = if let Ok((ca, ta)) = self.synth(&args[0]) {
                    let cb = self.check(&args[1], &ta)?;
                    (ca, ta, cb)
                } else {
                    let (cb, tb) = self.synth(&args[1])?;
                    let ca = self.check(&args[0], &tb)?;
                    (ca, tb, cb)
                };
                let c = Carrier::from_core(&self.whnf(&ta)?).ok_or(ErrCode::Type)?;
                if !valid_cmp_prop_carrier(op, c) {
                    return Err(ErrCode::Type);
                }
                Ok((CoreTerm::CmpProp(op, c, Box::new(ca), Box::new(cb)), CoreTerm::Prop))
            }
            StdSym::Sym => {
                if args.len() != 1 { return Err(ErrCode::Type); }
                let (ce, te) = self.synth(&args[0])?;
                let CoreTerm::Eq(ty, x, y) = self.whnf(&te)? else {
                    return Err(ErrCode::Type);
                };
                Ok((CoreTerm::Sym(Box::new(ce)), CoreTerm::Eq(ty, y, x)))
            }
            StdSym::Trans => {
                if args.len() != 2 { return Err(ErrCode::Type); }
                let (ce1, te1) = self.synth(&args[0])?;
                let (ce2, te2) = self.synth(&args[1])?;
                let CoreTerm::Eq(ty1, x1, y1) = self.whnf(&te1)? else { return Err(ErrCode::Type); };
                let CoreTerm::Eq(ty2, x2, y2) = self.whnf(&te2)? else { return Err(ErrCode::Type); };
                if !self.conv(&ty1, &ty2)? || !self.conv(&y1, &x2)? {
                    return Err(ErrCode::Unif);
                }
                Ok((CoreTerm::Trans(Box::new(ce1), Box::new(ce2)), CoreTerm::Eq(ty1, x1, y2)))
            }
            StdSym::Cong => {
                if args.len() != 2 { return Err(ErrCode::Type); }
                let (cf, tf) = self.synth(&args[0])?;
                let (ce, te) = self.synth(&args[1])?;
                let CoreTerm::Eq(ty_a, x, y) = self.whnf(&te)? else { return Err(ErrCode::Type); };
                let CoreTerm::Pi(dom, cod) = self.whnf(&tf)? else { return Err(ErrCode::Type); };
                if cod.has_free_loc(0) { return Err(ErrCode::Type); }
                if !self.conv(&dom, &ty_a)? { return Err(ErrCode::Unif); }
                let ty_b = cod.unshift(1, 0);
                let fx = CoreTerm::App(Box::new(cf.clone()), x);
                let fy = CoreTerm::App(Box::new(cf.clone()), y);
                Ok((CoreTerm::Cong(Box::new(cf), Box::new(ce)), CoreTerm::Eq(Box::new(ty_b), Box::new(fx), Box::new(fy))))
            }
            _ => {
                if let Some(op) = std_to_binop(sym) {
                    if args.len() == 1 {
                        // Partial application `(add N1)` -> `(lam T (add a1 ^0))`
                        let (ca, ta) = self.synth(&args[0])?;
                        let c = Carrier::from_core(&self.whnf(&ta)?).ok_or(ErrCode::Type)?;
                        if !valid_binop_carrier(op, c) {
                            return Err(ErrCode::Type);
                        }
                        let ret_ty = if op.is_bool_result() { CoreTerm::Bool } else { c.to_core() };
                        let lam = CoreTerm::Lam(
                            Box::new(c.to_core()),
                            Box::new(CoreTerm::BinOp(op, c, Box::new(ca.shift(1, 0)), Box::new(CoreTerm::Loc(0)))),
                        );
                        let pi = CoreTerm::Pi(Box::new(c.to_core()), Box::new(ret_ty.shift(1, 0)));
                        return Ok((lam, pi));
                    }
                    if args.len() != 2 {
                        return Err(ErrCode::Type);
                    }
                    let (ca, ta, cb) = if let Ok((ca, ta)) = self.synth(&args[0]) {
                        let cb = self.check(&args[1], &ta)?;
                        (ca, ta, cb)
                    } else {
                        let (cb, tb) = self.synth(&args[1])?;
                        let ca = self.check(&args[0], &tb)?;
                        (ca, tb, cb)
                    };
                    let c = Carrier::from_core(&self.whnf(&ta)?).ok_or(ErrCode::Type)?;
                    if !valid_binop_carrier(op, c) {
                        return Err(ErrCode::Type);
                    }
                    let ret_ty = if op.is_bool_result() { CoreTerm::Bool } else { c.to_core() };
                    return Ok((CoreTerm::BinOp(op, c, Box::new(ca), Box::new(cb)), ret_ty));
                }
                // Track B StdSyms (`List`, `StepRel`, `Reach`, `Inv`, etc.)
                Err(ErrCode::Unsup)
            }
        }
    }

    // ========================================================================
    // CodeExpr Bidirectional Typing (`Γ; Δ ⊢ e ⇐/⇒ T`, Spec Section 4.5)
    // ========================================================================

    pub fn check_code(
        &mut self,
        code: &SurfaceCode,
        delta: &[FType],
        expected: &FType,
    ) -> Result<CoreCode, ErrCode> {
        expected.check_arity()?;
        match code {
            SurfaceCode::Wildcard => Err(ErrCode::Type),
            SurfaceCode::Let(e1, e2) => {
                let (c1, t1) = self.synth_code(e1, delta)?;
                t1.check_arity()?;
                let mut delta2 = delta.to_vec();
                delta2.push(t1);
                let c2 = self.check_code(e2, &delta2, expected)?;
                Ok(CoreCode::Let(Box::new(c1), Box::new(c2)))
            }
            SurfaceCode::Op(CodeOpTail::Op(CodeOp::Pair, args)) => {
                if args.len() != 2 {
                    return Err(ErrCode::Type);
                }
                let FType::Sig(ta, tb) = expected else {
                    return Err(ErrCode::Type);
                };
                let c1 = self.check_code(&args[0], delta, ta)?;
                let c2 = self.check_code(&args[1], delta, tb)?;
                Ok(CoreCode::Pair(Box::new(c1), Box::new(c2)))
            }
            SurfaceCode::Op(CodeOpTail::Op(CodeOp::Ite, args)) => {
                if args.len() != 3 {
                    return Err(ErrCode::Type);
                }
                let cc = self.check_code(&args[0], delta, &FType::Bool)?;
                let ct = self.check_code(&args[1], delta, expected)?;
                let ce = self.check_code(&args[2], delta, expected)?;
                Ok(CoreCode::Ite(expected.clone(), Box::new(cc), Box::new(ct), Box::new(ce)))
            }
            SurfaceCode::Op(CodeOpTail::Op(op, args)) if is_same_carrier_code_op(*op) => {
                if args.len() != op.arity() {
                    return Err(ErrCode::Type);
                }
                let carrier = ftype_to_carrier(expected).ok_or(ErrCode::Type)?;
                if *op == CodeOp::Bnot {
                    if !matches!(carrier, Carrier::Bool | Carrier::Bv(_)) {
                        return Err(ErrCode::Type);
                    }
                    let c0 = self.check_code(&args[0], delta, expected)?;
                    return Ok(CoreCode::Bnot(carrier, Box::new(c0)));
                }
                let bin = code_op_to_binop(*op).unwrap();
                if !valid_binop_carrier(bin, carrier) {
                    return Err(ErrCode::Type);
                }
                let c0 = self.check_code(&args[0], delta, expected)?;
                let c1 = self.check_code(&args[1], delta, expected)?;
                Ok(CoreCode::BinOp(bin, carrier, Box::new(c0), Box::new(c1)))
            }
            SurfaceCode::App(f, e) => {
                // Checking mode: if `f` is a hole or checking-only term, synthesize `e => T1` and check `f <= Code T1 expected`
                if matches!(f.as_ref(), SurfaceTerm::Hole(_)) {
                    let (ce, t1) = self.synth_code(e, delta)?;
                    let cf = self.check(f, &CoreTerm::Code(t1.clone(), expected.clone()))?;
                    return Ok(CoreCode::App(t1, expected.clone(), Box::new(cf), Box::new(ce)));
                }
                let (cc, inf) = self.synth_code(code, delta)?;
                if &inf == expected {
                    Ok(cc)
                } else {
                    Err(ErrCode::Unif)
                }
            }
            _ => {
                let (cc, inf) = self.synth_code(code, delta)?;
                if &inf == expected {
                    Ok(cc)
                } else {
                    Err(ErrCode::Unif)
                }
            }
        }
    }

    pub fn synth_code(&mut self, code: &SurfaceCode, delta: &[FType]) -> Result<(CoreCode, FType), ErrCode> {
        match code {
            SurfaceCode::Wildcard => Err(ErrCode::Type),
            SurfaceCode::Var(k) => {
                let idx = k.to_usize().ok_or(ErrCode::Type)?;
                let ty = delta.get(idx).ok_or(ErrCode::Type)?.clone();
                Ok((CoreCode::Var(idx), ty))
            }
            SurfaceCode::Const(lit) => match lit {
                ScalarLit::Bool(b) => Ok((CoreCode::Const(ScalarVal::Bool(*b)), FType::Bool)),
                ScalarLit::Nat(n) => {
                    EvalCtx::check_nat_bits(n)?;
                    Ok((CoreCode::Const(ScalarVal::Nat(n.clone())), FType::Nat))
                }
                ScalarLit::Int(n) => {
                    EvalCtx::check_int_bits(n)?;
                    Ok((CoreCode::Const(ScalarVal::Int(n.clone())), FType::Int))
                }
                ScalarLit::Bv(w, v) => {
                    if *w == 0 || *w > MAX_BV_WIDTH {
                        return Err(ErrCode::Unsup);
                    }
                    if v >= &bv_modulus(*w) {
                        return Err(ErrCode::Type);
                    }
                    Ok((CoreCode::Const(ScalarVal::Bv(*w, v.clone())), FType::Bv(*w)))
                }
            },
            SurfaceCode::Let(e1, e2) => {
                let (c1, t1) = self.synth_code(e1, delta)?;
                t1.check_arity()?;
                let mut delta2 = delta.to_vec();
                delta2.push(t1);
                let (c2, t2) = self.synth_code(e2, &delta2)?;
                Ok((CoreCode::Let(Box::new(c1), Box::new(c2)), t2))
            }
            SurfaceCode::App(f, e) => {
                if let SurfaceTerm::Code(inline_code) = f.as_ref() {
                    let (ce, t1) = self.synth_code(e, delta)?;
                    let (cf_code, t2) = self.synth_code(inline_code, &[t1.clone()])?;
                    Ok((CoreCode::App(t1, t2.clone(), Box::new(CoreTerm::CodeExpr(cf_code)), Box::new(ce)), t2))
                } else {
                    let (cf, tf) = self.synth(f)?;
                    let CoreTerm::Code(t1, t2) = self.whnf(&tf)? else {
                        return Err(ErrCode::Type);
                    };
                    let ce = self.check_code(e, delta, &t1)?;
                    Ok((CoreCode::App(t1, t2.clone(), Box::new(cf), Box::new(ce)), t2))
                }
            }
            SurfaceCode::Op(tail) => match tail {
                CodeOpTail::Zext(w_out, e) => {
                    if *w_out == 0 || *w_out > MAX_BV_WIDTH { return Err(ErrCode::Unsup); }
                    let (ce, te) = self.synth_code(e, delta)?;
                    match te {
                        FType::Bv(w_in) if *w_out >= w_in => {
                            Ok((CoreCode::Zext(w_in, *w_out, Box::new(ce)), FType::Bv(*w_out)))
                        }
                        _ => Err(ErrCode::Type),
                    }
                }
                CodeOpTail::Sext(w_out, e) => {
                    if *w_out == 0 || *w_out > MAX_BV_WIDTH { return Err(ErrCode::Unsup); }
                    let (ce, te) = self.synth_code(e, delta)?;
                    match te {
                        FType::Bv(w_in) if *w_out >= w_in => {
                            Ok((CoreCode::Sext(w_in, *w_out, Box::new(ce)), FType::Bv(*w_out)))
                        }
                        _ => Err(ErrCode::Type),
                    }
                }
                CodeOpTail::Extract(hi, lo, e) => {
                    let (ce, te) = self.synth_code(e, delta)?;
                    match te {
                        FType::Bv(w_in) => {
                            let hi_u = hi.to_u32().ok_or(ErrCode::Type)?;
                            let lo_u = lo.to_u32().ok_or(ErrCode::Type)?;
                            if lo_u <= hi_u && hi_u < w_in {
                                let w_out = hi_u - lo_u + 1;
                                Ok((CoreCode::Extract(w_in, hi_u, lo_u, Box::new(ce)), FType::Bv(w_out)))
                            } else {
                                Err(ErrCode::Type)
                            }
                        }
                        _ => Err(ErrCode::Type),
                    }
                }
                CodeOpTail::Op(op, args) => {
                    if args.len() != op.arity() {
                        return Err(ErrCode::Type);
                    }
                    match op {
                        CodeOp::Fst => {
                            let (ce, te) = self.synth_code(&args[0], delta)?;
                            let FType::Sig(ta, _) = te else { return Err(ErrCode::Type); };
                            Ok((CoreCode::Fst(Box::new(ce)), *ta))
                        }
                        CodeOp::Snd => {
                            let (ce, te) = self.synth_code(&args[0], delta)?;
                            let FType::Sig(_, tb) = te else { return Err(ErrCode::Type); };
                            Ok((CoreCode::Snd(Box::new(ce)), *tb))
                        }
                        CodeOp::Pair => {
                            let (c1, t1) = self.synth_code(&args[0], delta)?;
                            let (c2, t2) = self.synth_code(&args[1], delta)?;
                            let pair_ty = FType::Sig(Box::new(t1), Box::new(t2));
                            pair_ty.check_arity()?;
                            Ok((CoreCode::Pair(Box::new(c1), Box::new(c2)), pair_ty))
                        }
                        CodeOp::Concat => {
                            let (c1, t1) = self.synth_code(&args[0], delta)?;
                            let (c2, t2) = self.synth_code(&args[1], delta)?;
                            match (t1, t2) {
                                (FType::Bv(w1), FType::Bv(w2)) => {
                                    let w = w1.checked_add(w2).ok_or(ErrCode::Unsup)?;
                                    if w > MAX_BV_WIDTH { return Err(ErrCode::Unsup); }
                                    Ok((CoreCode::Concat(w1, w2, Box::new(c1), Box::new(c2)), FType::Bv(w)))
                                }
                                _ => Err(ErrCode::Type),
                            }
                        }
                        CodeOp::Bnot => {
                            let (c0, t0) = self.synth_code(&args[0], delta)?;
                            let carrier = ftype_to_carrier(&t0).ok_or(ErrCode::Type)?;
                            if !matches!(carrier, Carrier::Bool | Carrier::Bv(_)) {
                                return Err(ErrCode::Type);
                            }
                            Ok((CoreCode::Bnot(carrier, Box::new(c0)), t0))
                        }
                        CodeOp::Ite => {
                            let cc = self.check_code(&args[0], delta, &FType::Bool)?;
                            let (ct, tt) = self.synth_code(&args[1], delta)?;
                            let ce = self.check_code(&args[2], delta, &tt)?;
                            Ok((CoreCode::Ite(tt.clone(), Box::new(cc), Box::new(ct), Box::new(ce)), tt))
                        }
                        CodeOp::Eqb => {
                            let (ft, c1, c2) = if let Ok((c1, t1)) = self.synth_code(&args[0], delta) {
                                let c2 = self.check_code(&args[1], delta, &t1)?;
                                (t1, c1, c2)
                            } else {
                                let (c2, t2) = self.synth_code(&args[1], delta)?;
                                let c1 = self.check_code(&args[0], delta, &t2)?;
                                (t2, c1, c2)
                            };
                            ft.check_arity()?;
                            Ok((CoreCode::Eqb(ft, Box::new(c1), Box::new(c2)), FType::Bool))
                        }
                        other => {
                            let bin = code_op_to_binop(*other).ok_or(ErrCode::Type)?;
                            let (t_car, c1, c2) = if let Ok((c1, t1)) = self.synth_code(&args[0], delta) {
                                let c2 = self.check_code(&args[1], delta, &t1)?;
                                (t1, c1, c2)
                            } else {
                                let (c2, t2) = self.synth_code(&args[1], delta)?;
                                let c1 = self.check_code(&args[0], delta, &t2)?;
                                (t2, c1, c2)
                            };
                            let carrier = ftype_to_carrier(&t_car).ok_or(ErrCode::Type)?;
                            if !valid_binop_carrier(bin, carrier) {
                                return Err(ErrCode::Type);
                            }
                            let ret = if bin.is_bool_result() { FType::Bool } else { t_car };
                            Ok((CoreCode::BinOp(bin, carrier, Box::new(c1), Box::new(c2)), ret))
                        }
                    }
                }
            },
        }
    }

    /// Synthesize the sort/type of an already-elaborated `CoreTerm` (used for `Prop` checks).
    pub fn synth_core_type(&mut self, t: &CoreTerm) -> Result<CoreTerm, ErrCode> {
        match t {
            CoreTerm::Prop => Ok(CoreTerm::Type(0)),
            CoreTerm::Type(u) => if *u >= 15 { Err(ErrCode::Unsup) } else { Ok(CoreTerm::Type(*u + 1)) },
            CoreTerm::Bot
            | CoreTerm::Top
            | CoreTerm::And(_, _)
            | CoreTerm::Or(_, _)
            | CoreTerm::Not(_)
            | CoreTerm::Iff(_, _)
            | CoreTerm::Eq(_, _, _)
            | CoreTerm::Eqv(_, _, _, _)
            | CoreTerm::CmpProp(_, _, _, _)
            | CoreTerm::Ex(_, _) => Ok(CoreTerm::Prop),
            CoreTerm::Bool
            | CoreTerm::Nat
            | CoreTerm::Int
            | CoreTerm::Bv(_)
            | CoreTerm::Code(_, _) => Ok(CoreTerm::Type(0)),
            CoreTerm::Pi(a, b) => {
                let sa_t = self.synth_core_type(a)?;
                let sa = self.as_sort(&sa_t)?;
                self.locals.push(((**a).clone(), None));
                let sb_res = self.synth_core_type(b);
                self.locals.pop();
                let sb = self.as_sort(&sb_res?)?;
                Ok(pi_sort(sa, sb).to_core())
            }
            CoreTerm::Sig(a, b) => {
                let sa_t = self.synth_core_type(a)?;
                let Sort::Type(i) = self.as_sort(&sa_t)? else { return Err(ErrCode::Type); };
                self.locals.push(((**a).clone(), None));
                let sb_res = self.synth_core_type(b);
                self.locals.pop();
                let sb = self.as_sort(&sb_res?)?;
                let sort = match sb {
                    Sort::Prop => Sort::Type(i),
                    Sort::Type(j) => Sort::Type(i.max(j)),
                };
                Ok(sort.to_core())
            }
            CoreTerm::Ctx(j) => self.ctx.get(*j).cloned().ok_or(ErrCode::Type),
            CoreTerm::Slot(k) => self.slots.get(k).map(|b| b.ty.clone()).ok_or(ErrCode::Type),
            CoreTerm::Lemma(k) => self.lemmas.get(k).map(|b| b.ty.clone()).ok_or(ErrCode::Type),
            CoreTerm::Loc(k) => {
                if *k >= self.locals.len() { return Err(ErrCode::Type); }
                let idx = self.locals.len() - 1 - *k;
                Ok(self.locals[idx].0.shift((*k + 1) as isize, 0))
            }
            CoreTerm::App(f, a) => {
                let tf = self.synth_core_type(f)?;
                match self.whnf(&tf)? {
                    CoreTerm::Pi(_, cod) => Ok(cod.subst_loc_and_pop(a)),
                    _ => Err(ErrCode::Type),
                }
            }
            CoreTerm::Ite(_, th, _) => self.synth_core_type(th),
            CoreTerm::Let(ty, def, body) => {
                self.locals.push(((**ty).clone(), Some((**def).clone())));
                let res = self.synth_core_type(body);
                self.locals.pop();
                Ok(res?.subst_loc_and_pop(def))
            }
            _ => Err(ErrCode::Type),
        }
    }
}

fn pi_sort(sa: Sort, sb: Sort) -> Sort {
    match (sa, sb) {
        (_, Sort::Prop) => Sort::Prop,
        (Sort::Prop, Sort::Type(j)) => Sort::Type(j),
        (Sort::Type(i), Sort::Type(j)) => Sort::Type(i.max(j)),
    }
}

fn ftype_to_carrier(ft: &FType) -> Option<Carrier> {
    match ft {
        FType::Bool => Some(Carrier::Bool),
        FType::Nat => Some(Carrier::Nat),
        FType::Int => Some(Carrier::Int),
        FType::Bv(w) => Some(Carrier::Bv(*w)),
        FType::Sig(_, _) => None,
    }
}

fn is_same_carrier_code_op(op: CodeOp) -> bool {
    matches!(
        op,
        CodeOp::Add
            | CodeOp::Sub
            | CodeOp::Mul
            | CodeOp::Div
            | CodeOp::Mod
            | CodeOp::Band
            | CodeOp::Bor
            | CodeOp::Bxor
            | CodeOp::Bnot
            | CodeOp::Shl
            | CodeOp::Lshr
            | CodeOp::Ashr
    )
}

fn code_op_to_binop(op: CodeOp) -> Option<BinOpKind> {
    match op {
        CodeOp::Add => Some(BinOpKind::Add),
        CodeOp::Sub => Some(BinOpKind::Sub),
        CodeOp::Mul => Some(BinOpKind::Mul),
        CodeOp::Div => Some(BinOpKind::Div),
        CodeOp::Mod => Some(BinOpKind::Mod),
        CodeOp::Ltb => Some(BinOpKind::Ltb),
        CodeOp::Leb => Some(BinOpKind::Leb),
        CodeOp::SLtb => Some(BinOpKind::SLtb),
        CodeOp::SLeb => Some(BinOpKind::SLeb),
        CodeOp::Band => Some(BinOpKind::Band),
        CodeOp::Bor => Some(BinOpKind::Bor),
        CodeOp::Bxor => Some(BinOpKind::Bxor),
        CodeOp::Shl => Some(BinOpKind::Shl),
        CodeOp::Lshr => Some(BinOpKind::Lshr),
        CodeOp::Ashr => Some(BinOpKind::Ashr),
        _ => None,
    }
}

fn std_to_binop(sym: StdSym) -> Option<BinOpKind> {
    match sym {
        StdSym::Add => Some(BinOpKind::Add),
        StdSym::Sub => Some(BinOpKind::Sub),
        StdSym::Mul => Some(BinOpKind::Mul),
        StdSym::Div => Some(BinOpKind::Div),
        StdSym::Mod => Some(BinOpKind::Mod),
        StdSym::Ltb => Some(BinOpKind::Ltb),
        StdSym::Leb => Some(BinOpKind::Leb),
        StdSym::SLtb => Some(BinOpKind::SLtb),
        StdSym::SLeb => Some(BinOpKind::SLeb),
        StdSym::Band => Some(BinOpKind::Band),
        StdSym::Bor => Some(BinOpKind::Bor),
        StdSym::Bxor => Some(BinOpKind::Bxor),
        StdSym::Shl => Some(BinOpKind::Shl),
        StdSym::Lshr => Some(BinOpKind::Lshr),
        StdSym::Ashr => Some(BinOpKind::Ashr),
        _ => None,
    }
}
