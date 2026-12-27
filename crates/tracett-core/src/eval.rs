//! Fuel-bounded evaluator, exact arithmetic (matching SMT-LIB2), type-directed conversion,
//! Code `run`/`cost` evaluation, and `decide` reflection (Spec Sections 4.3, 4.5, 4.6, 4.7, 4.8).

use crate::ast::*;
use crate::core_term::*;
use num_bigint::{BigInt, BigUint};
use num_integer::Integer;
use num_traits::{One, Signed, ToPrimitive, Zero};
use std::collections::BTreeMap;

#[derive(Debug, Clone)]
pub struct Binding {
    pub ty: CoreTerm,
    /// `Some(def)` for transparent bindings (`LEARN`, direct `STEP`, solved cut);
    /// `None` for opaque proof-oracle bindings or pending cuts.
    pub def: Option<CoreTerm>,
    pub locked: bool,
}

pub struct EvalCtx<'a> {
    pub lemmas: &'a BTreeMap<usize, Binding>,
    pub slots: &'a BTreeMap<usize, Binding>,
    pub ctx_types: &'a [CoreTerm],
    pub fuel: usize,
}

impl<'a> EvalCtx<'a> {
    pub fn new(
        lemmas: &'a BTreeMap<usize, Binding>,
        slots: &'a BTreeMap<usize, Binding>,
        ctx_types: &'a [CoreTerm],
        fuel: usize,
    ) -> Self {
        Self { lemmas, slots, ctx_types, fuel }
    }

    #[inline]
    pub fn tick(&mut self) -> Result<(), ErrCode> {
        if self.fuel == 0 {
            Err(ErrCode::Fuel)
        } else {
            self.fuel -= 1;
            Ok(())
        }
    }

    #[inline]
    pub fn check_nat_bits(n: &BigUint) -> Result<(), ErrCode> {
        if n.bits() > MAX_BIGINT_BITS {
            Err(ErrCode::Fuel)
        } else {
            Ok(())
        }
    }

    #[inline]
    pub fn check_int_bits(n: &BigInt) -> Result<(), ErrCode> {
        if n.bits() > MAX_BIGINT_BITS {
            Err(ErrCode::Fuel)
        } else {
            Ok(())
        }
    }

    pub fn lookup_slot_def(&self, slot: usize) -> Option<&CoreTerm> {
        self.slots.get(&slot).and_then(|b| if b.locked { None } else { b.def.as_ref() })
    }

    pub fn lookup_lemma_def(&self, lemma: usize) -> Option<&CoreTerm> {
        self.lemmas.get(&lemma).and_then(|b| b.def.as_ref())
    }

    /// Weak head normal form (unfolds transparent `@k`/`Lk`, β, ζ, ι, and macros `Not`/`Iff`/`Eqv`).
    pub fn whnf(&mut self, t: &CoreTerm) -> Result<CoreTerm, ErrCode> {
        self.whnf_impl(t, true)
    }

    /// Weak head normal form keeping `Not`/`Iff`/`Eqv` macros unexpanded.
    pub fn whnf_keep_macros(&mut self, t: &CoreTerm) -> Result<CoreTerm, ErrCode> {
        self.whnf_impl(t, false)
    }

    fn whnf_impl(&mut self, t: &CoreTerm, expand_macros: bool) -> Result<CoreTerm, ErrCode> {
        let mut cur = t.clone();
        loop {
            match cur {
                CoreTerm::Slot(k) => {
                    if let Some(def) = self.lookup_slot_def(k).cloned() {
                        self.tick()?;
                        cur = def;
                    } else {
                        return Ok(CoreTerm::Slot(k));
                    }
                }
                CoreTerm::Lemma(k) => {
                    if let Some(def) = self.lookup_lemma_def(k).cloned() {
                        self.tick()?;
                        cur = def;
                    } else {
                        return Ok(CoreTerm::Lemma(k));
                    }
                }
                CoreTerm::Let(_, def, body) => {
                    self.tick()?;
                    cur = body.subst_loc_and_pop(&def);
                }
                CoreTerm::Not(p) if expand_macros => {
                    self.tick()?;
                    cur = CoreTerm::Pi(p, Box::new(CoreTerm::Bot));
                }
                CoreTerm::Iff(p, q) if expand_macros => {
                    self.tick()?;
                    let pq = CoreTerm::Pi(p.clone(), Box::new(q.shift(1, 0)));
                    let qp = CoreTerm::Pi(q, Box::new(p.shift(1, 0)));
                    cur = CoreTerm::And(Box::new(pq), Box::new(qp));
                }
                CoreTerm::Eqv(a, b, f, g) if expand_macros => {
                    self.tick()?;
                    // (pi A (Eq B (f ^0) (g ^0)))
                    let f_s = f.shift(1, 0);
                    let g_s = g.shift(1, 0);
                    let b_s = b.shift(1, 0);
                    let lhs = CoreTerm::App(Box::new(f_s), Box::new(CoreTerm::Loc(0)));
                    let rhs = CoreTerm::App(Box::new(g_s), Box::new(CoreTerm::Loc(0)));
                    cur = CoreTerm::Pi(a, Box::new(CoreTerm::Eq(Box::new(b_s), Box::new(lhs), Box::new(rhs))));
                }
                CoreTerm::App(f, a) => {
                    let fw = self.whnf_impl(&f, expand_macros)?;
                    match fw {
                        CoreTerm::Lam(_, body) => {
                            self.tick()?;
                            cur = body.subst_loc_and_pop(&a);
                        }
                        CoreTerm::Run(ta, tb, c, None) => {
                            self.tick()?;
                            cur = CoreTerm::Run(ta, tb, c, Some(a));
                        }
                        other => return Ok(CoreTerm::App(Box::new(other), a)),
                    }
                }
                CoreTerm::Fst(p) => {
                    let pw = self.whnf_impl(&p, expand_macros)?;
                    match pw {
                        CoreTerm::Pair(a, _) => {
                            self.tick()?;
                            cur = *a;
                        }
                        other => return Ok(CoreTerm::Fst(Box::new(other))),
                    }
                }
                CoreTerm::Snd(p) => {
                    let pw = self.whnf_impl(&p, expand_macros)?;
                    match pw {
                        CoreTerm::Pair(_, b) => {
                            self.tick()?;
                            cur = *b;
                        }
                        other => return Ok(CoreTerm::Snd(Box::new(other))),
                    }
                }
                CoreTerm::Ite(c, th, el) => {
                    let cw = self.whnf_impl(&c, expand_macros)?;
                    match cw {
                        CoreTerm::BoolLit(true) => {
                            self.tick()?;
                            cur = *th;
                        }
                        CoreTerm::BoolLit(false) => {
                            self.tick()?;
                            cur = *el;
                        }
                        other => return Ok(CoreTerm::Ite(Box::new(other), th, el)),
                    }
                }
                CoreTerm::Subst { ty, lhs, rhs, motive, eq, pf } => {
                    // K-reduction: if lhs ≡ rhs definitionally, reduce to pf!
                    if self.conv(&lhs, &rhs)? {
                        self.tick()?;
                        cur = *pf;
                    } else {
                        return Ok(CoreTerm::Subst { ty, lhs, rhs, motive, eq, pf });
                    }
                }
                CoreTerm::Succ(x) => {
                    let xw = self.whnf_impl(&x, expand_macros)?;
                    match xw {
                        CoreTerm::NatLit(n) => {
                            self.tick()?;
                            let r = n + BigUint::one();
                            Self::check_nat_bits(&r)?;
                            return Ok(CoreTerm::NatLit(r));
                        }
                        other => return Ok(CoreTerm::Succ(Box::new(other))),
                    }
                }
                CoreTerm::Ipos(x) => {
                    let xw = self.whnf_impl(&x, expand_macros)?;
                    match xw {
                        CoreTerm::NatLit(n) => {
                            self.tick()?;
                            return Ok(CoreTerm::IntLit(BigInt::from(n)));
                        }
                        other => return Ok(CoreTerm::Ipos(Box::new(other))),
                    }
                }
                CoreTerm::Ineg(x) => {
                    let xw = self.whnf_impl(&x, expand_macros)?;
                    match xw {
                        CoreTerm::NatLit(n) => {
                            self.tick()?;
                            let r = -(BigInt::from(n) + BigInt::one());
                            Self::check_int_bits(&r)?;
                            return Ok(CoreTerm::IntLit(r));
                        }
                        other => return Ok(CoreTerm::Ineg(Box::new(other))),
                    }
                }
                CoreTerm::Bnot(carrier, x) => {
                    let xw = self.whnf_impl(&x, expand_macros)?;
                    if let Some(v) = FVal::from_core(&xw) {
                        self.tick()?;
                        let r = eval_bnot_val(carrier, &v)?;
                        return Ok(r.to_core());
                    }
                    return Ok(CoreTerm::Bnot(carrier, Box::new(xw)));
                }
                CoreTerm::Zext(wi, wo, x) => {
                    let xw = self.whnf_impl(&x, expand_macros)?;
                    if let CoreTerm::BvLit(_, v) = xw {
                        self.tick()?;
                        return Ok(CoreTerm::BvLit(wo, eval_zext_biguint(wi, wo, &v)));
                    }
                    return Ok(CoreTerm::Zext(wi, wo, Box::new(xw)));
                }
                CoreTerm::Sext(wi, wo, x) => {
                    let xw = self.whnf_impl(&x, expand_macros)?;
                    if let CoreTerm::BvLit(_, v) = xw {
                        self.tick()?;
                        return Ok(CoreTerm::BvLit(wo, eval_sext_biguint(wi, wo, &v)));
                    }
                    return Ok(CoreTerm::Sext(wi, wo, Box::new(xw)));
                }
                CoreTerm::Extract(wi, hi, lo, x) => {
                    let xw = self.whnf_impl(&x, expand_macros)?;
                    if let CoreTerm::BvLit(_, v) = xw {
                        self.tick()?;
                        let w_out = hi - lo + 1;
                        return Ok(CoreTerm::BvLit(w_out, eval_extract_biguint(hi, lo, &v)));
                    }
                    return Ok(CoreTerm::Extract(wi, hi, lo, Box::new(xw)));
                }
                CoreTerm::BvConcat(w1, w2, a, b) => {
                    let aw = self.whnf_impl(&a, expand_macros)?;
                    let bw = self.whnf_impl(&b, expand_macros)?;
                    if let (CoreTerm::BvLit(_, va), CoreTerm::BvLit(_, vb)) = (&aw, &bw) {
                        self.tick()?;
                        return Ok(CoreTerm::BvLit(w1 + w2, eval_concat_biguint(w2, va, vb)));
                    }
                    return Ok(CoreTerm::BvConcat(w1, w2, Box::new(aw), Box::new(bw)));
                }
                CoreTerm::BinOp(op, carrier, a, b) => {
                    let aw = self.whnf_impl(&a, expand_macros)?;
                    // Bool & Nat symbolic ι-rules (Section 4.7)
                    if carrier == Carrier::Bool {
                        if let CoreTerm::BoolLit(va) = aw {
                            self.tick()?;
                            match op {
                                BinOpKind::Band => {
                                    if va { cur = *b; continue; } else { return Ok(CoreTerm::BoolLit(false)); }
                                }
                                BinOpKind::Bor => {
                                    if va { return Ok(CoreTerm::BoolLit(true)); } else { cur = *b; continue; }
                                }
                                BinOpKind::Bxor => {
                                    if va { cur = CoreTerm::Bnot(Carrier::Bool, b); continue; } else { cur = *b; continue; }
                                }
                                _ => {}
                            }
                        }
                    }
                    let bw = self.whnf_impl(&b, expand_macros)?;
                    if let (Some(va), Some(vb)) = (FVal::from_core(&aw), FVal::from_core(&bw)) {
                        self.tick()?;
                        let r = eval_binop_val(op, carrier, &va, &vb)?;
                        return Ok(r.to_core());
                    }
                    // Symbolic Nat ι-rules (Section 4.7)
                    if carrier == Carrier::Nat {
                        match op {
                            BinOpKind::Add => {
                                if matches!(&aw, CoreTerm::NatLit(n) if n.is_zero()) {
                                    self.tick()?;
                                    cur = bw;
                                    continue;
                                }
                                if let Some(px) = nat_pred_if_succ(&aw) {
                                    self.tick()?;
                                    cur = CoreTerm::Succ(Box::new(CoreTerm::BinOp(
                                        BinOpKind::Add,
                                        Carrier::Nat,
                                        Box::new(px),
                                        Box::new(bw),
                                    )));
                                    continue;
                                }
                            }
                            BinOpKind::Sub => {
                                if matches!(&aw, CoreTerm::NatLit(n) if n.is_zero()) {
                                    self.tick()?;
                                    return Ok(CoreTerm::NatLit(BigUint::zero()));
                                }
                                if matches!(&bw, CoreTerm::NatLit(n) if n.is_zero()) {
                                    self.tick()?;
                                    cur = aw;
                                    continue;
                                }
                                if let (Some(px), Some(py)) = (nat_pred_if_succ(&aw), nat_pred_if_succ(&bw)) {
                                    self.tick()?;
                                    cur = CoreTerm::BinOp(BinOpKind::Sub, Carrier::Nat, Box::new(px), Box::new(py));
                                    continue;
                                }
                            }
                            BinOpKind::Mul => {
                                if matches!(&aw, CoreTerm::NatLit(n) if n.is_zero()) {
                                    self.tick()?;
                                    return Ok(CoreTerm::NatLit(BigUint::zero()));
                                }
                                if let Some(px) = nat_pred_if_succ(&aw) {
                                    self.tick()?;
                                    let rest = CoreTerm::BinOp(
                                        BinOpKind::Mul,
                                        Carrier::Nat,
                                        Box::new(px),
                                        Box::new(bw.clone()),
                                    );
                                    cur = CoreTerm::BinOp(BinOpKind::Add, Carrier::Nat, Box::new(bw), Box::new(rest));
                                    continue;
                                }
                            }
                            BinOpKind::Div => {
                                if matches!(&bw, CoreTerm::NatLit(n) if n.is_zero()) {
                                    self.tick()?;
                                    return Ok(CoreTerm::NatLit(BigUint::zero()));
                                }
                            }
                            BinOpKind::Mod => {
                                if matches!(&bw, CoreTerm::NatLit(n) if n.is_zero()) {
                                    self.tick()?;
                                    cur = aw;
                                    continue;
                                }
                            }
                            BinOpKind::Ltb => {
                                if matches!(&bw, CoreTerm::NatLit(n) if n.is_zero()) {
                                    self.tick()?;
                                    return Ok(CoreTerm::BoolLit(false));
                                }
                                if matches!(&aw, CoreTerm::NatLit(n) if n.is_zero()) && nat_pred_if_succ(&bw).is_some() {
                                    self.tick()?;
                                    return Ok(CoreTerm::BoolLit(true));
                                }
                                if let (Some(px), Some(py)) = (nat_pred_if_succ(&aw), nat_pred_if_succ(&bw)) {
                                    self.tick()?;
                                    cur = CoreTerm::BinOp(BinOpKind::Ltb, Carrier::Nat, Box::new(px), Box::new(py));
                                    continue;
                                }
                            }
                            BinOpKind::Leb => {
                                if matches!(&aw, CoreTerm::NatLit(n) if n.is_zero()) {
                                    self.tick()?;
                                    return Ok(CoreTerm::BoolLit(true));
                                }
                                if nat_pred_if_succ(&aw).is_some() && matches!(&bw, CoreTerm::NatLit(n) if n.is_zero()) {
                                    self.tick()?;
                                    return Ok(CoreTerm::BoolLit(false));
                                }
                                if let (Some(px), Some(py)) = (nat_pred_if_succ(&aw), nat_pred_if_succ(&bw)) {
                                    self.tick()?;
                                    cur = CoreTerm::BinOp(BinOpKind::Leb, Carrier::Nat, Box::new(px), Box::new(py));
                                    continue;
                                }
                            }
                            _ => {}
                        }
                    }
                    return Ok(CoreTerm::BinOp(op, carrier, Box::new(aw), Box::new(bw)));
                }
                CoreTerm::Eqb(ty, a, b) => {
                    let aw = self.whnf_impl(&a, expand_macros)?;
                    let bw = self.whnf_impl(&b, expand_macros)?;
                    if let (Some(va), Some(vb)) = (FVal::from_core(&aw), FVal::from_core(&bw)) {
                        self.tick()?;
                        return Ok(CoreTerm::BoolLit(va == vb));
                    }
                    if let (CoreTerm::Pair(a1, b1), CoreTerm::Pair(a2, b2)) = (&aw, &bw) {
                        if let CoreTerm::Sig(ta, tb) = self.whnf(&ty)? {
                            self.tick()?;
                            let tb_u = tb.unshift(1, 0);
                            let e1 = CoreTerm::Eqb(ta, a1.clone(), a2.clone());
                            let e2 = CoreTerm::Eqb(Box::new(tb_u), b1.clone(), b2.clone());
                            cur = CoreTerm::BinOp(BinOpKind::Band, Carrier::Bool, Box::new(e1), Box::new(e2));
                            continue;
                        }
                    }
                    return Ok(CoreTerm::Eqb(ty, Box::new(aw), Box::new(bw)));
                }
                CoreTerm::Cost(ta, tb, c) => {
                    let cw = self.whnf_impl(&c, expand_macros)?;
                    match cw {
                        CoreTerm::CodeExpr(ref code) => {
                            if let Some(cost_term) = self.reduce_code_cost(code)? {
                                self.tick()?;
                                cur = cost_term;
                                continue;
                            }
                        }
                        CoreTerm::Ite(cond, t1, t2) => {
                            self.tick()?;
                            cur = CoreTerm::Ite(
                                cond,
                                Box::new(CoreTerm::Cost(ta.clone(), tb.clone(), t1)),
                                Box::new(CoreTerm::Cost(ta, tb, t2)),
                            );
                            continue;
                        }
                        _ => {}
                    }
                    return Ok(CoreTerm::Cost(ta, tb, Box::new(cw)));
                }
                CoreTerm::Run(ta, tb, c, Some(x)) => {
                    let cw = self.whnf_impl(&c, expand_macros)?;
                    match cw {
                        CoreTerm::CodeExpr(ref code) => {
                            self.tick()?;
                            cur = self.reduce_code_run(code, &[*x])?;
                            continue;
                        }
                        CoreTerm::Ite(cond, t1, t2) => {
                            self.tick()?;
                            cur = CoreTerm::Ite(
                                cond,
                                Box::new(CoreTerm::Run(ta.clone(), tb.clone(), t1, Some(x.clone()))),
                                Box::new(CoreTerm::Run(ta, tb, t2, Some(x))),
                            );
                            continue;
                        }
                        other => return Ok(CoreTerm::Run(ta, tb, Box::new(other), Some(x))),
                    }
                }
                other => return Ok(other),
            }
        }
    }

    /// Reduce `cost(code)` structurally into a `CoreTerm` (`NatLit` when concrete, or `add` of sub-costs).
    pub fn reduce_code_cost(&mut self, code: &CoreCode) -> Result<Option<CoreTerm>, ErrCode> {
        self.tick()?;
        match code {
            CoreCode::Var(_) | CoreCode::Const(_) => Ok(Some(CoreTerm::NatLit(BigUint::zero()))),
            CoreCode::Let(e1, e2) => {
                let c1 = self.reduce_code_cost(e1)?;
                let c2 = self.reduce_code_cost(e2)?;
                Ok(combine_cost_terms(c1, c2))
            }
            CoreCode::Pair(e1, e2) => {
                let c1 = self.reduce_code_cost(e1)?;
                let c2 = self.reduce_code_cost(e2)?;
                Ok(combine_cost_terms(c1, c2))
            }
            CoreCode::Fst(e) | CoreCode::Snd(e) => self.reduce_code_cost(e),
            CoreCode::Zext(_, _, e)
            | CoreCode::Sext(_, _, e)
            | CoreCode::Extract(_, _, _, e)
            | CoreCode::Bnot(_, e) => {
                let c = self.reduce_code_cost(e)?;
                Ok(combine_cost_terms(Some(CoreTerm::NatLit(BigUint::one())), c))
            }
            CoreCode::Concat(_, _, e1, e2)
            | CoreCode::BinOp(_, _, e1, e2)
            | CoreCode::Eqb(_, e1, e2) => {
                let c1 = self.reduce_code_cost(e1)?;
                let c2 = self.reduce_code_cost(e2)?;
                let sum = combine_cost_terms(c1, c2);
                Ok(combine_cost_terms(Some(CoreTerm::NatLit(BigUint::one())), sum))
            }
            CoreCode::Ite(_, cond, t, e) => {
                let cc = self.reduce_code_cost(cond)?;
                let ct = self.reduce_code_cost(t)?;
                let ce = self.reduce_code_cost(e)?;
                let s1 = combine_cost_terms(Some(CoreTerm::NatLit(BigUint::one())), cc);
                let s2 = combine_cost_terms(ct, ce);
                Ok(combine_cost_terms(s1, s2))
            }
            CoreCode::App(t1, t2, f, e) => {
                let ce = self.reduce_code_cost(e)?;
                let cf = Some(self.whnf(&CoreTerm::Cost(t1.clone(), t2.clone(), f.clone()))?);
                Ok(combine_cost_terms(cf, ce))
            }
        }
    }

    /// Structurally reduce `run(code, env)` into an object-layer `CoreTerm`.
    pub fn reduce_code_run(&mut self, code: &CoreCode, env: &[CoreTerm]) -> Result<CoreTerm, ErrCode> {
        self.tick()?;
        match code {
            CoreCode::Var(k) => env.get(*k).cloned().ok_or(ErrCode::Type),
            CoreCode::Const(v) => Ok(v.to_core()),
            CoreCode::Let(e1, e2) => {
                let v1 = self.reduce_code_run(e1, env)?;
                let mut env2 = env.to_vec();
                env2.push(v1);
                self.reduce_code_run(e2, &env2)
            }
            CoreCode::Zext(wi, wo, e) => {
                let v = self.reduce_code_run(e, env)?;
                self.whnf(&CoreTerm::Zext(*wi, *wo, Box::new(v)))
            }
            CoreCode::Sext(wi, wo, e) => {
                let v = self.reduce_code_run(e, env)?;
                self.whnf(&CoreTerm::Sext(*wi, *wo, Box::new(v)))
            }
            CoreCode::Extract(wi, hi, lo, e) => {
                let v = self.reduce_code_run(e, env)?;
                self.whnf(&CoreTerm::Extract(*wi, *hi, *lo, Box::new(v)))
            }
            CoreCode::Concat(w1, w2, a, b) => {
                let va = self.reduce_code_run(a, env)?;
                let vb = self.reduce_code_run(b, env)?;
                self.whnf(&CoreTerm::BvConcat(*w1, *w2, Box::new(va), Box::new(vb)))
            }
            CoreCode::Bnot(c, e) => {
                let v = self.reduce_code_run(e, env)?;
                self.whnf(&CoreTerm::Bnot(*c, Box::new(v)))
            }
            CoreCode::Fst(e) => {
                let v = self.reduce_code_run(e, env)?;
                self.whnf(&CoreTerm::Fst(Box::new(v)))
            }
            CoreCode::Snd(e) => {
                let v = self.reduce_code_run(e, env)?;
                self.whnf(&CoreTerm::Snd(Box::new(v)))
            }
            CoreCode::Pair(a, b) => {
                let va = self.reduce_code_run(a, env)?;
                let vb = self.reduce_code_run(b, env)?;
                Ok(CoreTerm::Pair(Box::new(va), Box::new(vb)))
            }
            CoreCode::BinOp(op, c, a, b) => {
                let va = self.reduce_code_run(a, env)?;
                let vb = self.reduce_code_run(b, env)?;
                self.whnf(&CoreTerm::BinOp(*op, *c, Box::new(va), Box::new(vb)))
            }
            CoreCode::Eqb(ft, a, b) => {
                let va = self.reduce_code_run(a, env)?;
                let vb = self.reduce_code_run(b, env)?;
                self.whnf(&CoreTerm::Eqb(Box::new(ft.to_core()), Box::new(va), Box::new(vb)))
            }
            CoreCode::Ite(_, cond, a, b) => {
                let vc = self.reduce_code_run(cond, env)?;
                match self.whnf(&vc)? {
                    CoreTerm::BoolLit(true) => self.reduce_code_run(a, env),
                    CoreTerm::BoolLit(false) => self.reduce_code_run(b, env),
                    other => {
                        let va = self.reduce_code_run(a, env)?;
                        let vb = self.reduce_code_run(b, env)?;
                        Ok(CoreTerm::Ite(Box::new(other), Box::new(va), Box::new(vb)))
                    }
                }
            }
            CoreCode::App(t1, t2, f, e) => {
                let ve = self.reduce_code_run(e, env)?;
                self.whnf(&CoreTerm::Run(t1.clone(), t2.clone(), f.clone(), Some(Box::new(ve))))
            }
        }
    }

    /// Full normalization for `EVAL` and `decide`.
    pub fn normalize(&mut self, t: &CoreTerm) -> Result<CoreTerm, ErrCode> {
        let w = self.whnf_keep_macros(t)?;
        self.tick()?;
        match w {
            CoreTerm::Pi(a, b) => Ok(CoreTerm::Pi(
                Box::new(self.normalize(&a)?),
                Box::new(self.normalize(&b)?),
            )),
            CoreTerm::Sig(a, b) => Ok(CoreTerm::Sig(
                Box::new(self.normalize(&a)?),
                Box::new(self.normalize(&b)?),
            )),
            CoreTerm::Ex(a, b) => Ok(CoreTerm::Ex(
                Box::new(self.normalize(&a)?),
                Box::new(self.normalize(&b)?),
            )),
            CoreTerm::Lam(a, b) => Ok(CoreTerm::Lam(
                Box::new(self.normalize(&a)?),
                Box::new(self.normalize(&b)?),
            )),
            CoreTerm::And(a, b) => Ok(CoreTerm::And(
                Box::new(self.normalize(&a)?),
                Box::new(self.normalize(&b)?),
            )),
            CoreTerm::Or(a, b) => Ok(CoreTerm::Or(
                Box::new(self.normalize(&a)?),
                Box::new(self.normalize(&b)?),
            )),
            CoreTerm::Not(a) => Ok(CoreTerm::Not(Box::new(self.normalize(&a)?))),
            CoreTerm::Iff(a, b) => Ok(CoreTerm::Iff(
                Box::new(self.normalize(&a)?),
                Box::new(self.normalize(&b)?),
            )),
            CoreTerm::Eq(a, x, y) => Ok(CoreTerm::Eq(
                Box::new(self.normalize(&a)?),
                Box::new(self.normalize(&x)?),
                Box::new(self.normalize(&y)?),
            )),
            CoreTerm::Eqv(a, b, f, g) => Ok(CoreTerm::Eqv(
                Box::new(self.normalize(&a)?),
                Box::new(self.normalize(&b)?),
                Box::new(self.normalize(&f)?),
                Box::new(self.normalize(&g)?),
            )),
            CoreTerm::CmpProp(op, c, a, b) => Ok(CoreTerm::CmpProp(
                op,
                c,
                Box::new(self.normalize(&a)?),
                Box::new(self.normalize(&b)?),
            )),
            CoreTerm::Pair(a, b) => Ok(CoreTerm::Pair(
                Box::new(self.normalize(&a)?),
                Box::new(self.normalize(&b)?),
            )),
            CoreTerm::Fst(a) => {
                let an = self.normalize(&a)?;
                if let CoreTerm::Pair(x, _) = an { Ok(*x) } else { Ok(CoreTerm::Fst(Box::new(an))) }
            }
            CoreTerm::Snd(a) => {
                let an = self.normalize(&a)?;
                if let CoreTerm::Pair(_, y) = an { Ok(*y) } else { Ok(CoreTerm::Snd(Box::new(an))) }
            }
            CoreTerm::Inl(a) => Ok(CoreTerm::Inl(Box::new(self.normalize(&a)?))),
            CoreTerm::Inr(a) => Ok(CoreTerm::Inr(Box::new(self.normalize(&a)?))),
            CoreTerm::Ite(c, th, el) => {
                let cn = self.normalize(&c)?;
                match cn {
                    CoreTerm::BoolLit(true) => self.normalize(&th),
                    CoreTerm::BoolLit(false) => self.normalize(&el),
                    other => Ok(CoreTerm::Ite(
                        Box::new(other),
                        Box::new(self.normalize(&th)?),
                        Box::new(self.normalize(&el)?),
                    )),
                }
            }
            CoreTerm::App(f, a) => {
                let fn_ = self.normalize(&f)?;
                let an = self.normalize(&a)?;
                if let CoreTerm::Lam(_, body) = fn_ {
                    self.normalize(&body.subst_loc_and_pop(&an))
                } else {
                    Ok(CoreTerm::App(Box::new(fn_), Box::new(an)))
                }
            }
            CoreTerm::Succ(a) => {
                let an = self.normalize(&a)?;
                if let CoreTerm::NatLit(n) = an {
                    let r = n + BigUint::one();
                    Self::check_nat_bits(&r)?;
                    Ok(CoreTerm::NatLit(r))
                } else {
                    Ok(CoreTerm::Succ(Box::new(an)))
                }
            }
            CoreTerm::Ipos(a) => {
                let an = self.normalize(&a)?;
                if let CoreTerm::NatLit(n) = an {
                    Ok(CoreTerm::IntLit(BigInt::from(n)))
                } else {
                    Ok(CoreTerm::Ipos(Box::new(an)))
                }
            }
            CoreTerm::Ineg(a) => {
                let an = self.normalize(&a)?;
                if let CoreTerm::NatLit(n) = an {
                    let r = -(BigInt::from(n) + BigInt::one());
                    Self::check_int_bits(&r)?;
                    Ok(CoreTerm::IntLit(r))
                } else {
                    Ok(CoreTerm::Ineg(Box::new(an)))
                }
            }
            CoreTerm::BinOp(op, c, a, b) => {
                let an = self.normalize(&a)?;
                let bn = self.normalize(&b)?;
                if let (Some(va), Some(vb)) = (FVal::from_core(&an), FVal::from_core(&bn)) {
                    Ok(eval_binop_val(op, c, &va, &vb)?.to_core())
                } else {
                    Ok(CoreTerm::BinOp(op, c, Box::new(an), Box::new(bn)))
                }
            }
            CoreTerm::Eqb(ty, a, b) => {
                let an = self.normalize(&a)?;
                let bn = self.normalize(&b)?;
                if let (Some(va), Some(vb)) = (FVal::from_core(&an), FVal::from_core(&bn)) {
                    Ok(CoreTerm::BoolLit(va == vb))
                } else {
                    Ok(CoreTerm::Eqb(ty, Box::new(an), Box::new(bn)))
                }
            }
            CoreTerm::Bnot(c, a) => {
                let an = self.normalize(&a)?;
                if let Some(va) = FVal::from_core(&an) {
                    Ok(eval_bnot_val(c, &va)?.to_core())
                } else {
                    Ok(CoreTerm::Bnot(c, Box::new(an)))
                }
            }
            CoreTerm::Zext(wi, wo, a) => {
                let an = self.normalize(&a)?;
                if let CoreTerm::BvLit(_, v) = an {
                    Ok(CoreTerm::BvLit(wo, eval_zext_biguint(wi, wo, &v)))
                } else {
                    Ok(CoreTerm::Zext(wi, wo, Box::new(an)))
                }
            }
            CoreTerm::Sext(wi, wo, a) => {
                let an = self.normalize(&a)?;
                if let CoreTerm::BvLit(_, v) = an {
                    Ok(CoreTerm::BvLit(wo, eval_sext_biguint(wi, wo, &v)))
                } else {
                    Ok(CoreTerm::Sext(wi, wo, Box::new(an)))
                }
            }
            CoreTerm::Extract(wi, hi, lo, a) => {
                let an = self.normalize(&a)?;
                if let CoreTerm::BvLit(_, v) = an {
                    Ok(CoreTerm::BvLit(hi - lo + 1, eval_extract_biguint(hi, lo, &v)))
                } else {
                    Ok(CoreTerm::Extract(wi, hi, lo, Box::new(an)))
                }
            }
            CoreTerm::BvConcat(w1, w2, a, b) => {
                let an = self.normalize(&a)?;
                let bn = self.normalize(&b)?;
                if let (CoreTerm::BvLit(_, va), CoreTerm::BvLit(_, vb)) = (&an, &bn) {
                    Ok(CoreTerm::BvLit(w1 + w2, eval_concat_biguint(w2, va, vb)))
                } else {
                    Ok(CoreTerm::BvConcat(w1, w2, Box::new(an), Box::new(bn)))
                }
            }
            CoreTerm::Run(ta, tb, c, x) => {
                let cn = self.normalize(&c)?;
                let xn = match x {
                    Some(v) => Some(Box::new(self.normalize(&v)?)),
                    None => None,
                };
                if let (CoreTerm::CodeExpr(ref code), Some(ref xv)) = (&cn, &xn) {
                    let res = self.reduce_code_run(code, &[xv.as_ref().clone()])?;
                    self.normalize(&res)
                } else {
                    Ok(CoreTerm::Run(ta, tb, Box::new(cn), xn))
                }
            }
            CoreTerm::Cost(ta, tb, c) => {
                let cn = self.normalize(&c)?;
                if let CoreTerm::CodeExpr(ref code) = cn {
                    if let Some(ct) = self.reduce_code_cost(code)? {
                        return self.normalize(&ct);
                    }
                }
                Ok(CoreTerm::Cost(ta, tb, Box::new(cn)))
            }
            other => Ok(other),
        }
    }

    /// β-normalize a goal type while preserving `@k`, `Lk`, and unexpanded macros (`Not`, `Iff`, `Eqv`).
    pub fn beta_normalize_goal(&mut self, t: &CoreTerm) -> Result<CoreTerm, ErrCode> {
        self.tick()?;
        match t {
            CoreTerm::App(f, a) => {
                let fn_ = self.beta_normalize_goal(f)?;
                let an = self.beta_normalize_goal(a)?;
                if let CoreTerm::Lam(_, body) = fn_ {
                    self.beta_normalize_goal(&body.subst_loc_and_pop(&an))
                } else {
                    Ok(CoreTerm::App(Box::new(fn_), Box::new(an)))
                }
            }
            CoreTerm::Pi(a, b) => Ok(CoreTerm::Pi(
                Box::new(self.beta_normalize_goal(a)?),
                Box::new(self.beta_normalize_goal(b)?),
            )),
            CoreTerm::Sig(a, b) => Ok(CoreTerm::Sig(
                Box::new(self.beta_normalize_goal(a)?),
                Box::new(self.beta_normalize_goal(b)?),
            )),
            CoreTerm::Ex(a, b) => Ok(CoreTerm::Ex(
                Box::new(self.beta_normalize_goal(a)?),
                Box::new(self.beta_normalize_goal(b)?),
            )),
            CoreTerm::Lam(a, b) => Ok(CoreTerm::Lam(
                Box::new(self.beta_normalize_goal(a)?),
                Box::new(self.beta_normalize_goal(b)?),
            )),
            CoreTerm::And(a, b) => Ok(CoreTerm::And(
                Box::new(self.beta_normalize_goal(a)?),
                Box::new(self.beta_normalize_goal(b)?),
            )),
            CoreTerm::Or(a, b) => Ok(CoreTerm::Or(
                Box::new(self.beta_normalize_goal(a)?),
                Box::new(self.beta_normalize_goal(b)?),
            )),
            CoreTerm::Not(a) => Ok(CoreTerm::Not(Box::new(self.beta_normalize_goal(a)?))),
            CoreTerm::Iff(a, b) => Ok(CoreTerm::Iff(
                Box::new(self.beta_normalize_goal(a)?),
                Box::new(self.beta_normalize_goal(b)?),
            )),
            CoreTerm::Eq(a, x, y) => Ok(CoreTerm::Eq(
                Box::new(self.beta_normalize_goal(a)?),
                Box::new(self.beta_normalize_goal(x)?),
                Box::new(self.beta_normalize_goal(y)?),
            )),
            CoreTerm::Eqv(a, b, f, g) => Ok(CoreTerm::Eqv(
                Box::new(self.beta_normalize_goal(a)?),
                Box::new(self.beta_normalize_goal(b)?),
                Box::new(self.beta_normalize_goal(f)?),
                Box::new(self.beta_normalize_goal(g)?),
            )),
            CoreTerm::CmpProp(op, c, a, b) => Ok(CoreTerm::CmpProp(
                *op,
                *c,
                Box::new(self.beta_normalize_goal(a)?),
                Box::new(self.beta_normalize_goal(b)?),
            )),
            _ => Ok(t.clone()),
        }
    }

    /// Definitional equality (`≡`) with β, δ, ζ, ι, η (`lam`/`sig`/`Top`), and K-reduction.
    pub fn conv(&mut self, a: &CoreTerm, b: &CoreTerm) -> Result<bool, ErrCode> {
        if a == b {
            return Ok(true);
        }
        self.tick()?;
        let aw = self.whnf(a)?;
        let bw = self.whnf(b)?;
        if aw == bw {
            return Ok(true);
        }
        match (&aw, &bw) {
            // Canonical Nat / Int literal equivalence
            (CoreTerm::Succ(x), CoreTerm::NatLit(n)) | (CoreTerm::NatLit(n), CoreTerm::Succ(x)) => {
                if n.is_zero() {
                    Ok(false)
                } else {
                    self.conv(x, &CoreTerm::NatLit(n - BigUint::one()))
                }
            }
            (CoreTerm::Ipos(x), CoreTerm::IntLit(n)) | (CoreTerm::IntLit(n), CoreTerm::Ipos(x)) => {
                if n.is_negative() {
                    Ok(false)
                } else {
                    self.conv(x, &CoreTerm::NatLit(n.magnitude().clone()))
                }
            }
            (CoreTerm::Ineg(x), CoreTerm::IntLit(n)) | (CoreTerm::IntLit(n), CoreTerm::Ineg(x)) => {
                if !n.is_negative() {
                    Ok(false)
                } else {
                    let pred = n.magnitude() - BigUint::one();
                    self.conv(x, &CoreTerm::NatLit(pred))
                }
            }
            // η for lambda
            (CoreTerm::Lam(t1, b1), CoreTerm::Lam(t2, b2)) => {
                Ok(self.conv(t1, t2)? && self.conv(b1, b2)?)
            }
            (CoreTerm::Lam(_, body), other) | (other, CoreTerm::Lam(_, body)) => {
                let app = CoreTerm::App(Box::new(other.shift(1, 0)), Box::new(CoreTerm::Loc(0)));
                self.conv(body, &app)
            }
            // η for sig / pairs
            (CoreTerm::Pair(a1, b1), CoreTerm::Pair(a2, b2)) => {
                Ok(self.conv(a1, a2)? && self.conv(b1, b2)?)
            }
            (CoreTerm::Pair(a1, b1), other) | (other, CoreTerm::Pair(a1, b1)) => {
                let ok1 = self.conv(a1, &CoreTerm::Fst(Box::new(other.clone())))?;
                if !ok1 {
                    return Ok(false);
                }
                self.conv(b1, &CoreTerm::Snd(Box::new(other.clone())))
            }
            (CoreTerm::Pi(a1, b1), CoreTerm::Pi(a2, b2))
            | (CoreTerm::Sig(a1, b1), CoreTerm::Sig(a2, b2))
            | (CoreTerm::Ex(a1, b1), CoreTerm::Ex(a2, b2))
            | (CoreTerm::And(a1, b1), CoreTerm::And(a2, b2))
            | (CoreTerm::Or(a1, b1), CoreTerm::Or(a2, b2)) => {
                Ok(self.conv(a1, a2)? && self.conv(b1, b2)?)
            }
            (CoreTerm::Eq(t1, x1, y1), CoreTerm::Eq(t2, x2, y2)) => {
                Ok(self.conv(t1, t2)? && self.conv(x1, x2)? && self.conv(y1, y2)?)
            }
            (CoreTerm::CmpProp(o1, c1, x1, y1), CoreTerm::CmpProp(o2, c2, x2, y2)) => {
                Ok(o1 == o2 && c1 == c2 && self.conv(x1, x2)? && self.conv(y1, y2)?)
            }
            (CoreTerm::App(f1, x1), CoreTerm::App(f2, x2)) => {
                Ok(self.conv(f1, f2)? && self.conv(x1, x2)?)
            }
            (CoreTerm::Fst(x1), CoreTerm::Fst(x2))
            | (CoreTerm::Snd(x1), CoreTerm::Snd(x2))
            | (CoreTerm::Inl(x1), CoreTerm::Inl(x2))
            | (CoreTerm::Inr(x1), CoreTerm::Inr(x2))
            | (CoreTerm::Succ(x1), CoreTerm::Succ(x2))
            | (CoreTerm::Ipos(x1), CoreTerm::Ipos(x2))
            | (CoreTerm::Ineg(x1), CoreTerm::Ineg(x2)) => self.conv(x1, x2),
            (CoreTerm::Ite(c1, t1, e1), CoreTerm::Ite(c2, t2, e2)) => {
                Ok(self.conv(c1, c2)? && self.conv(t1, t2)? && self.conv(e1, e2)?)
            }
            (CoreTerm::BinOp(o1, c1, x1, y1), CoreTerm::BinOp(o2, c2, x2, y2)) => {
                Ok(o1 == o2 && c1 == c2 && self.conv(x1, x2)? && self.conv(y1, y2)?)
            }
            (CoreTerm::Eqb(t1, x1, y1), CoreTerm::Eqb(t2, x2, y2)) => {
                Ok(self.conv(t1, t2)? && self.conv(x1, x2)? && self.conv(y1, y2)?)
            }
            (CoreTerm::Bnot(c1, x1), CoreTerm::Bnot(c2, x2)) => {
                Ok(c1 == c2 && self.conv(x1, x2)?)
            }
            (CoreTerm::Zext(wi1, wo1, x1), CoreTerm::Zext(wi2, wo2, x2))
            | (CoreTerm::Sext(wi1, wo1, x1), CoreTerm::Sext(wi2, wo2, x2)) => {
                Ok(wi1 == wi2 && wo1 == wo2 && self.conv(x1, x2)?)
            }
            (CoreTerm::Extract(wi1, hi1, lo1, x1), CoreTerm::Extract(wi2, hi2, lo2, x2)) => {
                Ok(wi1 == wi2 && hi1 == hi2 && lo1 == lo2 && self.conv(x1, x2)?)
            }
            (CoreTerm::BvConcat(w1a, w2a, x1, y1), CoreTerm::BvConcat(w1b, w2b, x2, y2)) => {
                Ok(w1a == w1b && w2a == w2b && self.conv(x1, x2)? && self.conv(y1, y2)?)
            }
            (CoreTerm::Code(a1, b1), CoreTerm::Code(a2, b2)) => Ok(a1 == a2 && b1 == b2),
            (CoreTerm::CodeExpr(c1), CoreTerm::CodeExpr(c2)) => self.conv_code(c1, c2),
            (CoreTerm::Run(a1, b1, c1, x1), CoreTerm::Run(a2, b2, c2, x2)) => {
                if a1 != a2 || b1 != b2 || !self.conv(c1, c2)? {
                    return Ok(false);
                }
                match (x1, x2) {
                    (None, None) => Ok(true),
                    (Some(v1), Some(v2)) => self.conv(v1, v2),
                    _ => Ok(false),
                }
            }
            (CoreTerm::Cost(a1, b1, c1), CoreTerm::Cost(a2, b2, c2)) => {
                Ok(a1 == a2 && b1 == b2 && self.conv(c1, c2)?)
            }
            _ => Ok(false),
        }
    }

    fn conv_code(&mut self, a: &CoreCode, b: &CoreCode) -> Result<bool, ErrCode> {
        if a == b {
            return Ok(true);
        }
        match (a, b) {
            (CoreCode::Let(a1, b1), CoreCode::Let(a2, b2))
            | (CoreCode::Pair(a1, b1), CoreCode::Pair(a2, b2)) => {
                Ok(self.conv_code(a1, a2)? && self.conv_code(b1, b2)?)
            }
            (CoreCode::Zext(wi1, wo1, e1), CoreCode::Zext(wi2, wo2, e2))
            | (CoreCode::Sext(wi1, wo1, e1), CoreCode::Sext(wi2, wo2, e2)) => {
                Ok(wi1 == wi2 && wo1 == wo2 && self.conv_code(e1, e2)?)
            }
            (CoreCode::Extract(wi1, hi1, lo1, e1), CoreCode::Extract(wi2, hi2, lo2, e2)) => {
                Ok(wi1 == wi2 && hi1 == hi2 && lo1 == lo2 && self.conv_code(e1, e2)?)
            }
            (CoreCode::Concat(w1a, w2a, a1, b1), CoreCode::Concat(w1b, w2b, a2, b2)) => {
                Ok(w1a == w1b && w2a == w2b && self.conv_code(a1, a2)? && self.conv_code(b1, b2)?)
            }
            (CoreCode::Bnot(c1, e1), CoreCode::Bnot(c2, e2)) => {
                Ok(c1 == c2 && self.conv_code(e1, e2)?)
            }
            (CoreCode::Fst(e1), CoreCode::Fst(e2)) | (CoreCode::Snd(e1), CoreCode::Snd(e2)) => {
                self.conv_code(e1, e2)
            }
            (CoreCode::BinOp(o1, c1, a1, b1), CoreCode::BinOp(o2, c2, a2, b2)) => {
                Ok(o1 == o2 && c1 == c2 && self.conv_code(a1, a2)? && self.conv_code(b1, b2)?)
            }
            (CoreCode::Eqb(t1, a1, b1), CoreCode::Eqb(t2, a2, b2)) => {
                Ok(t1 == t2 && self.conv_code(a1, a2)? && self.conv_code(b1, b2)?)
            }
            (CoreCode::Ite(t1, c1, a1, b1), CoreCode::Ite(t2, c2, a2, b2)) => {
                Ok(t1 == t2 && self.conv_code(c1, c2)? && self.conv_code(a1, a2)? && self.conv_code(b1, b2)?)
            }
            (CoreCode::App(t1a, t2a, f1, e1), CoreCode::App(t1b, t2b, f2, e2)) => {
                Ok(t1a == t1b && t2a == t2b && self.conv(f1, f2)? && self.conv_code(e1, e2)?)
            }
            _ => Ok(false),
        }
    }

    /// Type-directed conversion at type `ty` (adds `Prop` proof irrelevance & `Top` η).
    pub fn conv_at_type(&mut self, ty: &CoreTerm, a: &CoreTerm, b: &CoreTerm, ty_is_prop: bool) -> Result<bool, ErrCode> {
        if ty_is_prop {
            return Ok(true);
        }
        let tw = self.whnf(ty)?;
        if matches!(tw, CoreTerm::Top) {
            return Ok(true);
        }
        self.conv(a, b)
    }

    /// Kernel `decide` reflection (Section 4.3).
    /// Evaluates ground quantifier-free `Prop` over `EqType` comparisons.
    /// Returns `Ok(())` if true, `Err(ErrCode::Conf)` if false, `Err(ErrCode::Unsup)` if non-ground/unsupported.
    pub fn eval_decide(&mut self, prop: &CoreTerm) -> Result<(), ErrCode> {
        let b = self.eval_ground_prop(prop)?;
        if b {
            Ok(())
        } else {
            Err(ErrCode::Conf)
        }
    }

    pub fn eval_ground_prop(&mut self, prop: &CoreTerm) -> Result<bool, ErrCode> {
        let w = self.whnf(prop)?;
        self.tick()?;
        match w {
            CoreTerm::Top => Ok(true),
            CoreTerm::Bot => Ok(false),
            CoreTerm::And(p, q) => Ok(self.eval_ground_prop(&p)? && self.eval_ground_prop(&q)?),
            CoreTerm::Or(p, q) => Ok(self.eval_ground_prop(&p)? || self.eval_ground_prop(&q)?),
            CoreTerm::Not(p) => Ok(!self.eval_ground_prop(&p)?),
            CoreTerm::Iff(p, q) => Ok(self.eval_ground_prop(&p)? == self.eval_ground_prop(&q)?),
            CoreTerm::Pi(a, b) => {
                // Only non-dependent Prop -> Prop implication is quantifier-free decidable
                if b.has_free_loc(0) {
                    return Err(ErrCode::Unsup);
                }
                let lhs = self.eval_ground_prop(&a)?;
                let rhs = self.eval_ground_prop(&b.unshift(1, 0))?;
                Ok(!lhs || rhs)
            }
            CoreTerm::Ite(c, p, q) => {
                let cn = self.normalize(&c)?;
                match cn {
                    CoreTerm::BoolLit(true) => self.eval_ground_prop(&p),
                    CoreTerm::BoolLit(false) => self.eval_ground_prop(&q),
                    _ => Err(ErrCode::Unsup),
                }
            }
            CoreTerm::Eq(ty, x, y) => {
                let ty_w = self.whnf(&ty)?;
                // Must be EqType (in Track A: FType)
                if FType::from_core(&ty_w).is_none() {
                    return Err(ErrCode::Unsup);
                }
                let xn = self.normalize(&x)?;
                let yn = self.normalize(&y)?;
                let vx = FVal::from_core(&xn).ok_or(ErrCode::Unsup)?;
                let vy = FVal::from_core(&yn).ok_or(ErrCode::Unsup)?;
                Ok(vx == vy)
            }
            CoreTerm::CmpProp(op, carrier, x, y) => {
                let xn = self.normalize(&x)?;
                let yn = self.normalize(&y)?;
                let vx = FVal::from_core(&xn).ok_or(ErrCode::Unsup)?;
                let vy = FVal::from_core(&yn).ok_or(ErrCode::Unsup)?;
                eval_cmp_prop_val(op, carrier, &vx, &vy)
            }
            _ => Err(ErrCode::Unsup),
        }
    }

    /// Evaluate a `CoreCode` directly on a ground `FVal` input (fast path for `O_FUZZ`).
    pub fn eval_code_fval(&mut self, code: &CoreCode, env: &[FVal]) -> Result<FVal, ErrCode> {
        self.tick()?;
        match code {
            CoreCode::Var(k) => env.get(*k).cloned().ok_or(ErrCode::Type),
            CoreCode::Const(v) => Ok(match v {
                ScalarVal::Bool(b) => FVal::Bool(*b),
                ScalarVal::Nat(n) => FVal::Nat(n.clone()),
                ScalarVal::Int(n) => FVal::Int(n.clone()),
                ScalarVal::Bv(w, x) => FVal::Bv(*w, x.clone()),
            }),
            CoreCode::Let(e1, e2) => {
                let v1 = self.eval_code_fval(e1, env)?;
                let mut env2 = env.to_vec();
                env2.push(v1);
                self.eval_code_fval(e2, &env2)
            }
            CoreCode::Zext(wi, wo, e) => match self.eval_code_fval(e, env)? {
                FVal::Bv(_, v) => Ok(FVal::Bv(*wo, eval_zext_biguint(*wi, *wo, &v))),
                _ => Err(ErrCode::Type),
            },
            CoreCode::Sext(wi, wo, e) => match self.eval_code_fval(e, env)? {
                FVal::Bv(_, v) => Ok(FVal::Bv(*wo, eval_sext_biguint(*wi, *wo, &v))),
                _ => Err(ErrCode::Type),
            },
            CoreCode::Extract(_, hi, lo, e) => match self.eval_code_fval(e, env)? {
                FVal::Bv(_, v) => Ok(FVal::Bv(hi - lo + 1, eval_extract_biguint(*hi, *lo, &v))),
                _ => Err(ErrCode::Type),
            },
            CoreCode::Concat(w1, w2, a, b) => match (self.eval_code_fval(a, env)?, self.eval_code_fval(b, env)?) {
                (FVal::Bv(_, va), FVal::Bv(_, vb)) => Ok(FVal::Bv(w1 + w2, eval_concat_biguint(*w2, &va, &vb))),
                _ => Err(ErrCode::Type),
            },
            CoreCode::Bnot(c, e) => {
                let v = self.eval_code_fval(e, env)?;
                eval_bnot_val(*c, &v)
            }
            CoreCode::Fst(e) => match self.eval_code_fval(e, env)? {
                FVal::Pair(a, _) => Ok(*a),
                _ => Err(ErrCode::Type),
            },
            CoreCode::Snd(e) => match self.eval_code_fval(e, env)? {
                FVal::Pair(_, b) => Ok(*b),
                _ => Err(ErrCode::Type),
            },
            CoreCode::Pair(a, b) => Ok(FVal::Pair(
                Box::new(self.eval_code_fval(a, env)?),
                Box::new(self.eval_code_fval(b, env)?),
            )),
            CoreCode::BinOp(op, c, a, b) => {
                let va = self.eval_code_fval(a, env)?;
                let vb = self.eval_code_fval(b, env)?;
                eval_binop_val(*op, *c, &va, &vb)
            }
            CoreCode::Eqb(_, a, b) => {
                let va = self.eval_code_fval(a, env)?;
                let vb = self.eval_code_fval(b, env)?;
                Ok(FVal::Bool(va == vb))
            }
            CoreCode::Ite(_, cond, a, b) => match self.eval_code_fval(cond, env)? {
                FVal::Bool(true) => self.eval_code_fval(a, env),
                FVal::Bool(false) => self.eval_code_fval(b, env),
                _ => Err(ErrCode::Type),
            },
            CoreCode::App(_, _, f, e) => {
                let ve = self.eval_code_fval(e, env)?;
                let fw = self.whnf(f)?;
                match fw {
                    CoreTerm::CodeExpr(ref sub_code) => self.eval_code_fval(sub_code, &[ve]),
                    _ => Err(ErrCode::Unsup),
                }
            }
        }
    }
}

fn nat_pred_if_succ(t: &CoreTerm) -> Option<CoreTerm> {
    match t {
        CoreTerm::Succ(p) => Some((**p).clone()),
        CoreTerm::NatLit(n) if !n.is_zero() => Some(CoreTerm::NatLit(n - BigUint::one())),
        _ => None,
    }
}

fn combine_cost_terms(a: Option<CoreTerm>, b: Option<CoreTerm>) -> Option<CoreTerm> {
    match (a, b) {
        (Some(CoreTerm::NatLit(x)), Some(CoreTerm::NatLit(y))) => Some(CoreTerm::NatLit(x + y)),
        (Some(CoreTerm::NatLit(x)), Some(y)) if x.is_zero() => Some(y),
        (Some(x), Some(CoreTerm::NatLit(y))) if y.is_zero() => Some(x),
        (Some(x), Some(y)) => Some(CoreTerm::BinOp(BinOpKind::Add, Carrier::Nat, Box::new(x), Box::new(y))),
        _ => None,
    }
}

// ============================================================================
// Exact Arithmetic Helpers (Spec Section 4.8 — EVAL == Z3 Parity)
// ============================================================================

pub fn bv_mask(w: u32) -> BigUint {
    (BigUint::one() << (w as usize)) - BigUint::one()
}

pub fn bv_modulus(w: u32) -> BigUint {
    BigUint::one() << (w as usize)
}

pub fn bv_is_neg(w: u32, x: &BigUint) -> bool {
    x.bit((w - 1) as u64)
}

pub fn bv_to_signed(w: u32, x: &BigUint) -> BigInt {
    if bv_is_neg(w, x) {
        BigInt::from(x.clone()) - BigInt::from(bv_modulus(w))
    } else {
        BigInt::from(x.clone())
    }
}

pub fn eval_zext_biguint(_w_in: u32, _w_out: u32, x: &BigUint) -> BigUint {
    x.clone()
}

pub fn eval_sext_biguint(w_in: u32, w_out: u32, x: &BigUint) -> BigUint {
    if w_out > w_in && bv_is_neg(w_in, x) {
        let extra = ((BigUint::one() << ((w_out - w_in) as usize)) - BigUint::one()) << (w_in as usize);
        x | extra
    } else {
        x.clone()
    }
}

pub fn eval_extract_biguint(hi: u32, lo: u32, x: &BigUint) -> BigUint {
    let w_out = hi - lo + 1;
    (x >> (lo as usize)) & bv_mask(w_out)
}

pub fn eval_concat_biguint(w2: u32, hi: &BigUint, lo: &BigUint) -> BigUint {
    (hi << (w2 as usize)) | lo
}

/// Exact Euclidean division and remainder for `Int` (matching SMT-LIB2 `div`/`mod`).
/// For `y == 0`: `(0, x)`.
/// For `y != 0`: `x == q * y + r` and `0 <= r < |y|`.
pub fn int_euclid_div_mod(x: &BigInt, y: &BigInt) -> (BigInt, BigInt) {
    if y.is_zero() {
        return (BigInt::zero(), x.clone());
    }
    let (mut q, mut r) = x.div_rem(y);
    if r.is_negative() {
        if y.is_positive() {
            q -= BigInt::one();
            r += y;
        } else {
            q += BigInt::one();
            r -= y;
        }
    }
    (q, r)
}

pub fn eval_bnot_val(carrier: Carrier, v: &FVal) -> Result<FVal, ErrCode> {
    match (carrier, v) {
        (Carrier::Bool, FVal::Bool(b)) => Ok(FVal::Bool(!b)),
        (Carrier::Bv(w), FVal::Bv(vw, x)) if *vw == w => {
            Ok(FVal::Bv(w, x ^ bv_mask(w)))
        }
        _ => Err(ErrCode::Type),
    }
}

pub fn eval_binop_val(op: BinOpKind, carrier: Carrier, a: &FVal, b: &FVal) -> Result<FVal, ErrCode> {
    match (carrier, a, b) {
        (Carrier::Bool, FVal::Bool(x), FVal::Bool(y)) => match op {
            BinOpKind::Band => Ok(FVal::Bool(*x && *y)),
            BinOpKind::Bor => Ok(FVal::Bool(*x || *y)),
            BinOpKind::Bxor => Ok(FVal::Bool(*x ^ *y)),
            _ => Err(ErrCode::Type),
        },
        (Carrier::Nat, FVal::Nat(x), FVal::Nat(y)) => match op {
            BinOpKind::Add => {
                let r = x + y;
                EvalCtx::check_nat_bits(&r)?;
                Ok(FVal::Nat(r))
            }
            BinOpKind::Sub => {
                if x < y { Ok(FVal::Nat(BigUint::zero())) } else { Ok(FVal::Nat(x - y)) }
            }
            BinOpKind::Mul => {
                if x.bits() + y.bits() > MAX_BIGINT_BITS + 1 && !x.is_zero() && !y.is_zero() {
                    return Err(ErrCode::Fuel);
                }
                let r = x * y;
                EvalCtx::check_nat_bits(&r)?;
                Ok(FVal::Nat(r))
            }
            BinOpKind::Div => {
                if y.is_zero() { Ok(FVal::Nat(BigUint::zero())) } else { Ok(FVal::Nat(x / y)) }
            }
            BinOpKind::Mod => {
                if y.is_zero() { Ok(FVal::Nat(x.clone())) } else { Ok(FVal::Nat(x % y)) }
            }
            BinOpKind::Ltb => Ok(FVal::Bool(x < y)),
            BinOpKind::Leb => Ok(FVal::Bool(x <= y)),
            _ => Err(ErrCode::Type),
        },
        (Carrier::Int, FVal::Int(x), FVal::Int(y)) => match op {
            BinOpKind::Add => {
                let r = x + y;
                EvalCtx::check_int_bits(&r)?;
                Ok(FVal::Int(r))
            }
            BinOpKind::Sub => {
                let r = x - y;
                EvalCtx::check_int_bits(&r)?;
                Ok(FVal::Int(r))
            }
            BinOpKind::Mul => {
                if x.bits() + y.bits() > MAX_BIGINT_BITS + 1 && !x.is_zero() && !y.is_zero() {
                    return Err(ErrCode::Fuel);
                }
                let r = x * y;
                EvalCtx::check_int_bits(&r)?;
                Ok(FVal::Int(r))
            }
            BinOpKind::Div => {
                let (q, _) = int_euclid_div_mod(x, y);
                EvalCtx::check_int_bits(&q)?;
                Ok(FVal::Int(q))
            }
            BinOpKind::Mod => {
                let (_, r) = int_euclid_div_mod(x, y);
                EvalCtx::check_int_bits(&r)?;
                Ok(FVal::Int(r))
            }
            BinOpKind::Ltb => Ok(FVal::Bool(x < y)),
            BinOpKind::Leb => Ok(FVal::Bool(x <= y)),
            _ => Err(ErrCode::Type),
        },
        (Carrier::Bv(w), FVal::Bv(wa, x), FVal::Bv(wb, y)) if *wa == w && *wb == w => {
            let mask = bv_mask(w);
            match op {
                BinOpKind::Add => Ok(FVal::Bv(w, (x + y) & mask)),
                BinOpKind::Sub => Ok(FVal::Bv(w, (x + bv_modulus(w) - y) & mask)),
                BinOpKind::Mul => Ok(FVal::Bv(w, (x * y) & mask)),
                BinOpKind::Div => {
                    if y.is_zero() {
                        Ok(FVal::Bv(w, BigUint::zero()))
                    } else {
                        Ok(FVal::Bv(w, x / y))
                    }
                }
                BinOpKind::Mod => {
                    if y.is_zero() {
                        Ok(FVal::Bv(w, x.clone()))
                    } else {
                        Ok(FVal::Bv(w, x % y))
                    }
                }
                BinOpKind::Band => Ok(FVal::Bv(w, x & y)),
                BinOpKind::Bor => Ok(FVal::Bv(w, x | y)),
                BinOpKind::Bxor => Ok(FVal::Bv(w, x ^ y)),
                BinOpKind::Shl => match y.to_u32() {
                    Some(k) if k < w => Ok(FVal::Bv(w, (x << (k as usize)) & mask)),
                    _ => Ok(FVal::Bv(w, BigUint::zero())),
                },
                BinOpKind::Lshr => match y.to_u32() {
                    Some(k) if k < w => Ok(FVal::Bv(w, x >> (k as usize))),
                    _ => Ok(FVal::Bv(w, BigUint::zero())),
                },
                BinOpKind::Ashr => {
                    let neg = bv_is_neg(w, x);
                    match y.to_u32() {
                        Some(k) if k < w => {
                            let shifted = x >> (k as usize);
                            if neg && k > 0 {
                                let fill = &mask ^ (&mask >> (k as usize));
                                Ok(FVal::Bv(w, shifted | fill))
                            } else {
                                Ok(FVal::Bv(w, shifted))
                            }
                        }
                        _ => {
                            if neg {
                                Ok(FVal::Bv(w, mask))
                            } else {
                                Ok(FVal::Bv(w, BigUint::zero()))
                            }
                        }
                    }
                }
                BinOpKind::Ltb => Ok(FVal::Bool(x < y)),
                BinOpKind::Leb => Ok(FVal::Bool(x <= y)),
                BinOpKind::SLtb => Ok(FVal::Bool(bv_to_signed(w, x) < bv_to_signed(w, y))),
                BinOpKind::SLeb => Ok(FVal::Bool(bv_to_signed(w, x) <= bv_to_signed(w, y))),
            }
        }
        _ => Err(ErrCode::Type),
    }
}

pub fn eval_cmp_prop_val(op: CmpPropOp, carrier: Carrier, a: &FVal, b: &FVal) -> Result<bool, ErrCode> {
    let bin = match op {
        CmpPropOp::Lt => BinOpKind::Ltb,
        CmpPropOp::Le => BinOpKind::Leb,
        CmpPropOp::SLt => BinOpKind::SLtb,
        CmpPropOp::SLe => BinOpKind::SLeb,
    };
    match eval_binop_val(bin, carrier, a, b)? {
        FVal::Bool(v) => Ok(v),
        _ => Err(ErrCode::Type),
    }
}

/// Helper to check whether `a` is a valid carrier for `op`.
pub fn valid_binop_carrier(op: BinOpKind, c: Carrier) -> bool {
    match op {
        BinOpKind::Add | BinOpKind::Sub | BinOpKind::Mul | BinOpKind::Div | BinOpKind::Mod
        | BinOpKind::Ltb | BinOpKind::Leb => matches!(c, Carrier::Nat | Carrier::Int | Carrier::Bv(_)),
        BinOpKind::SLtb | BinOpKind::SLeb | BinOpKind::Shl | BinOpKind::Lshr | BinOpKind::Ashr => {
            matches!(c, Carrier::Bv(_))
        }
        BinOpKind::Band | BinOpKind::Bor | BinOpKind::Bxor => {
            matches!(c, Carrier::Bool | Carrier::Bv(_))
        }
    }
}

pub fn valid_cmp_prop_carrier(op: CmpPropOp, c: Carrier) -> bool {
    match op {
        CmpPropOp::Lt | CmpPropOp::Le => matches!(c, Carrier::Nat | Carrier::Int | Carrier::Bv(_)),
        CmpPropOp::SLt | CmpPropOp::SLe => matches!(c, Carrier::Bv(_)),
    }
}
