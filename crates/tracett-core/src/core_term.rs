//! Internal core term representation, FType/EqType utilities, De Bruijn operations,
//! and canonical CoreTerm -> SurfaceTerm printing.

use crate::ast::*;
use num_bigint::{BigInt, BigUint};
use std::collections::BTreeSet;

/// First-order scalar or non-dependent product value type (`FType`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum FType {
    Bool,
    Nat,
    Int,
    Bv(u32),
    Sig(Box<FType>, Box<FType>),
}

impl FType {
    pub fn arity(&self) -> usize {
        match self {
            FType::Bool | FType::Nat | FType::Int | FType::Bv(_) => 1,
            FType::Sig(a, b) => a.arity().saturating_add(b.arity()),
        }
    }

    pub fn check_arity(&self) -> Result<(), ErrCode> {
        if self.arity() > MAX_FTYPE_ARITY {
            Err(ErrCode::Unsup)
        } else {
            Ok(())
        }
    }

    pub fn flatten(&self) -> Vec<FType> {
        let mut out = Vec::new();
        self.flatten_into(&mut out);
        out
    }

    fn flatten_into(&self, out: &mut Vec<FType>) {
        match self {
            FType::Sig(a, b) => {
                a.flatten_into(out);
                b.flatten_into(out);
            }
            leaf => out.push(leaf.clone()),
        }
    }

    pub fn to_core(&self) -> CoreTerm {
        match self {
            FType::Bool => CoreTerm::Bool,
            FType::Nat => CoreTerm::Nat,
            FType::Int => CoreTerm::Int,
            FType::Bv(w) => CoreTerm::Bv(*w),
            FType::Sig(a, b) => {
                // Non-dependent sig: shift b up by 1 because sig binds ^0.
                CoreTerm::Sig(Box::new(a.to_core()), Box::new(b.to_core().shift(1, 0)))
            }
        }
    }

    pub fn from_core(t: &CoreTerm) -> Option<FType> {
        match t {
            CoreTerm::Bool => Some(FType::Bool),
            CoreTerm::Nat => Some(FType::Nat),
            CoreTerm::Int => Some(FType::Int),
            CoreTerm::Bv(w) => Some(FType::Bv(*w)),
            CoreTerm::Sig(a, b) => {
                if b.has_free_loc(0) {
                    return None;
                }
                let fa = FType::from_core(a)?;
                let fb = FType::from_core(&b.unshift(1, 0))?;
                Some(FType::Sig(Box::new(fa), Box::new(fb)))
            }
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Carrier {
    Bool,
    Nat,
    Int,
    Bv(u32),
}

impl Carrier {
    pub fn to_ftype(self) -> FType {
        match self {
            Carrier::Bool => FType::Bool,
            Carrier::Nat => FType::Nat,
            Carrier::Int => FType::Int,
            Carrier::Bv(w) => FType::Bv(w),
        }
    }

    pub fn to_core(self) -> CoreTerm {
        self.to_ftype().to_core()
    }

    pub fn from_core(t: &CoreTerm) -> Option<Self> {
        match t {
            CoreTerm::Bool => Some(Carrier::Bool),
            CoreTerm::Nat => Some(Carrier::Nat),
            CoreTerm::Int => Some(Carrier::Int),
            CoreTerm::Bv(w) => Some(Carrier::Bv(*w)),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BinOpKind {
    Add, Sub, Mul, Div, Mod,
    Band, Bor, Bxor, Shl, Lshr, Ashr,
    Ltb, Leb, SLtb, SLeb,
}

impl BinOpKind {
    pub fn to_std_sym(self) -> StdSym {
        match self {
            BinOpKind::Add => StdSym::Add,
            BinOpKind::Sub => StdSym::Sub,
            BinOpKind::Mul => StdSym::Mul,
            BinOpKind::Div => StdSym::Div,
            BinOpKind::Mod => StdSym::Mod,
            BinOpKind::Band => StdSym::Band,
            BinOpKind::Bor => StdSym::Bor,
            BinOpKind::Bxor => StdSym::Bxor,
            BinOpKind::Shl => StdSym::Shl,
            BinOpKind::Lshr => StdSym::Lshr,
            BinOpKind::Ashr => StdSym::Ashr,
            BinOpKind::Ltb => StdSym::Ltb,
            BinOpKind::Leb => StdSym::Leb,
            BinOpKind::SLtb => StdSym::SLtb,
            BinOpKind::SLeb => StdSym::SLeb,
        }
    }

    pub fn to_code_op(self) -> CodeOp {
        match self {
            BinOpKind::Add => CodeOp::Add,
            BinOpKind::Sub => CodeOp::Sub,
            BinOpKind::Mul => CodeOp::Mul,
            BinOpKind::Div => CodeOp::Div,
            BinOpKind::Mod => CodeOp::Mod,
            BinOpKind::Band => CodeOp::Band,
            BinOpKind::Bor => CodeOp::Bor,
            BinOpKind::Bxor => CodeOp::Bxor,
            BinOpKind::Shl => CodeOp::Shl,
            BinOpKind::Lshr => CodeOp::Lshr,
            BinOpKind::Ashr => CodeOp::Ashr,
            BinOpKind::Ltb => CodeOp::Ltb,
            BinOpKind::Leb => CodeOp::Leb,
            BinOpKind::SLtb => CodeOp::SLtb,
            BinOpKind::SLeb => CodeOp::SLeb,
        }
    }

    pub fn is_bool_result(self) -> bool {
        matches!(self, BinOpKind::Ltb | BinOpKind::Leb | BinOpKind::SLtb | BinOpKind::SLeb)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CmpPropOp {
    Lt,
    Le,
    SLt,
    SLe,
}

impl CmpPropOp {
    pub fn to_std_sym(self) -> StdSym {
        match self {
            CmpPropOp::Lt => StdSym::Lt,
            CmpPropOp::Le => StdSym::Le,
            CmpPropOp::SLt => StdSym::SLt,
            CmpPropOp::SLe => StdSym::SLe,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ScalarVal {
    Bool(bool),
    Nat(BigUint),
    Int(BigInt),
    Bv(u32, BigUint),
}

impl ScalarVal {
    pub fn ftype(&self) -> FType {
        match self {
            ScalarVal::Bool(_) => FType::Bool,
            ScalarVal::Nat(_) => FType::Nat,
            ScalarVal::Int(_) => FType::Int,
            ScalarVal::Bv(w, _) => FType::Bv(*w),
        }
    }

    pub fn to_core(&self) -> CoreTerm {
        match self {
            ScalarVal::Bool(b) => CoreTerm::BoolLit(*b),
            ScalarVal::Nat(n) => CoreTerm::NatLit(n.clone()),
            ScalarVal::Int(n) => CoreTerm::IntLit(n.clone()),
            ScalarVal::Bv(w, v) => CoreTerm::BvLit(*w, v.clone()),
        }
    }

    pub fn to_surface_lit(&self) -> ScalarLit {
        match self {
            ScalarVal::Bool(b) => ScalarLit::Bool(*b),
            ScalarVal::Nat(n) => ScalarLit::Nat(n.clone()),
            ScalarVal::Int(n) => ScalarLit::Int(n.clone()),
            ScalarVal::Bv(w, v) => ScalarLit::Bv(*w, v.clone()),
        }
    }
}

/// First-order runtime value (for `O_FUZZ`, `run`, and `WIT`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum FVal {
    Bool(bool),
    Nat(BigUint),
    Int(BigInt),
    Bv(u32, BigUint),
    Pair(Box<FVal>, Box<FVal>),
}

impl FVal {
    pub fn ftype(&self) -> FType {
        match self {
            FVal::Bool(_) => FType::Bool,
            FVal::Nat(_) => FType::Nat,
            FVal::Int(_) => FType::Int,
            FVal::Bv(w, _) => FType::Bv(*w),
            FVal::Pair(a, b) => FType::Sig(Box::new(a.ftype()), Box::new(b.ftype())),
        }
    }

    pub fn to_core(&self) -> CoreTerm {
        match self {
            FVal::Bool(b) => CoreTerm::BoolLit(*b),
            FVal::Nat(n) => CoreTerm::NatLit(n.clone()),
            FVal::Int(n) => CoreTerm::IntLit(n.clone()),
            FVal::Bv(w, v) => CoreTerm::BvLit(*w, v.clone()),
            FVal::Pair(a, b) => CoreTerm::Pair(Box::new(a.to_core()), Box::new(b.to_core())),
        }
    }

    pub fn to_surface(&self) -> SurfaceTerm {
        match self {
            FVal::Bool(true) => SurfaceTerm::True,
            FVal::Bool(false) => SurfaceTerm::False,
            FVal::Nat(n) => SurfaceTerm::NatLit(n.clone()),
            FVal::Int(n) => SurfaceTerm::IntLit(n.clone()),
            FVal::Bv(w, v) => SurfaceTerm::BvLit(*w, v.clone()),
            FVal::Pair(a, b) => SurfaceTerm::Pair(Box::new(a.to_surface()), Box::new(b.to_surface())),
        }
    }

    pub fn from_core(t: &CoreTerm) -> Option<Self> {
        match t {
            CoreTerm::BoolLit(b) => Some(FVal::Bool(*b)),
            CoreTerm::NatLit(n) => Some(FVal::Nat(n.clone())),
            CoreTerm::IntLit(n) => Some(FVal::Int(n.clone())),
            CoreTerm::BvLit(w, v) => Some(FVal::Bv(*w, v.clone())),
            CoreTerm::Pair(a, b) => Some(FVal::Pair(
                Box::new(FVal::from_core(a)?),
                Box::new(FVal::from_core(b)?),
            )),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum CoreCode {
    Var(usize),
    Const(ScalarVal),
    Let(Box<CoreCode>, Box<CoreCode>),
    Zext(u32, u32, Box<CoreCode>),
    Sext(u32, u32, Box<CoreCode>),
    Extract(u32, u32, u32, Box<CoreCode>),
    Concat(u32, u32, Box<CoreCode>, Box<CoreCode>),
    Bnot(Carrier, Box<CoreCode>),
    Fst(Box<CoreCode>),
    Snd(Box<CoreCode>),
    Pair(Box<CoreCode>, Box<CoreCode>),
    BinOp(BinOpKind, Carrier, Box<CoreCode>, Box<CoreCode>),
    Eqb(FType, Box<CoreCode>, Box<CoreCode>),
    Ite(FType, Box<CoreCode>, Box<CoreCode>, Box<CoreCode>),
    App(FType, FType, Box<CoreTerm>, Box<CoreCode>),
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum CoreTerm {
    // Sorts & Base Types
    Prop,
    Type(u8),
    Bot,
    Top,
    Bool,
    Nat,
    Int,
    Bv(u32),
    Code(FType, FType),

    // Variables & Refs
    Loc(usize),
    Ctx(usize),
    Slot(usize),
    Lemma(usize),
    Hole(usize),

    // Type/Prop Constructors
    Pi(Box<CoreTerm>, Box<CoreTerm>),
    Sig(Box<CoreTerm>, Box<CoreTerm>),
    Ex(Box<CoreTerm>, Box<CoreTerm>),
    And(Box<CoreTerm>, Box<CoreTerm>),
    Or(Box<CoreTerm>, Box<CoreTerm>),
    Not(Box<CoreTerm>),
    Iff(Box<CoreTerm>, Box<CoreTerm>),
    Eq(Box<CoreTerm>, Box<CoreTerm>, Box<CoreTerm>),
    Eqv(Box<CoreTerm>, Box<CoreTerm>, Box<CoreTerm>, Box<CoreTerm>),
    CmpProp(CmpPropOp, Carrier, Box<CoreTerm>, Box<CoreTerm>),

    // Values & Intro/Elim
    Unit,
    BoolLit(bool),
    NatLit(BigUint),
    IntLit(BigInt),
    BvLit(u32, BigUint),
    Succ(Box<CoreTerm>),
    Ipos(Box<CoreTerm>),
    Ineg(Box<CoreTerm>),
    Lam(Box<CoreTerm>, Box<CoreTerm>),
    Let(Box<CoreTerm>, Box<CoreTerm>, Box<CoreTerm>),
    Pair(Box<CoreTerm>, Box<CoreTerm>),
    Fst(Box<CoreTerm>),
    Snd(Box<CoreTerm>),
    Inl(Box<CoreTerm>),
    Inr(Box<CoreTerm>),
    Ite(Box<CoreTerm>, Box<CoreTerm>, Box<CoreTerm>),
    App(Box<CoreTerm>, Box<CoreTerm>),

    // Proof Primitives
    Refl,
    Decide,
    Subst {
        ty: Box<CoreTerm>,
        lhs: Box<CoreTerm>,
        rhs: Box<CoreTerm>,
        motive: Box<CoreTerm>,
        eq: Box<CoreTerm>,
        pf: Box<CoreTerm>,
    },
    Absurd(Box<CoreTerm>, Box<CoreTerm>),
    Dne(Box<CoreTerm>),
    Cong(Box<CoreTerm>, Box<CoreTerm>),
    Sym(Box<CoreTerm>),
    Trans(Box<CoreTerm>, Box<CoreTerm>),
    OracleProof(Oracle, Box<CoreTerm>),

    // Primitive Ops
    BinOp(BinOpKind, Carrier, Box<CoreTerm>, Box<CoreTerm>),
    Eqb(Box<CoreTerm>, Box<CoreTerm>, Box<CoreTerm>),
    Bnot(Carrier, Box<CoreTerm>),
    Zext(u32, u32, Box<CoreTerm>),
    Sext(u32, u32, Box<CoreTerm>),
    Extract(u32, u32, u32, Box<CoreTerm>),
    BvConcat(u32, u32, Box<CoreTerm>, Box<CoreTerm>),

    // Code
    CodeExpr(CoreCode),
    Run(FType, FType, Box<CoreTerm>, Option<Box<CoreTerm>>),
    Cost(FType, FType, Box<CoreTerm>),
}

impl CoreCode {
    pub fn shift(&self, delta: isize, cutoff: usize) -> Self {
        match self {
            CoreCode::Var(k) => CoreCode::Var(*k),
            CoreCode::Const(v) => CoreCode::Const(v.clone()),
            CoreCode::Let(a, b) => CoreCode::Let(Box::new(a.shift(delta, cutoff)), Box::new(b.shift(delta, cutoff))),
            CoreCode::Zext(wi, wo, e) => CoreCode::Zext(*wi, *wo, Box::new(e.shift(delta, cutoff))),
            CoreCode::Sext(wi, wo, e) => CoreCode::Sext(*wi, *wo, Box::new(e.shift(delta, cutoff))),
            CoreCode::Extract(wi, hi, lo, e) => CoreCode::Extract(*wi, *hi, *lo, Box::new(e.shift(delta, cutoff))),
            CoreCode::Concat(w1, w2, a, b) => {
                CoreCode::Concat(*w1, *w2, Box::new(a.shift(delta, cutoff)), Box::new(b.shift(delta, cutoff)))
            }
            CoreCode::Bnot(c, e) => CoreCode::Bnot(*c, Box::new(e.shift(delta, cutoff))),
            CoreCode::Fst(e) => CoreCode::Fst(Box::new(e.shift(delta, cutoff))),
            CoreCode::Snd(e) => CoreCode::Snd(Box::new(e.shift(delta, cutoff))),
            CoreCode::Pair(a, b) => CoreCode::Pair(Box::new(a.shift(delta, cutoff)), Box::new(b.shift(delta, cutoff))),
            CoreCode::BinOp(op, c, a, b) => {
                CoreCode::BinOp(*op, *c, Box::new(a.shift(delta, cutoff)), Box::new(b.shift(delta, cutoff)))
            }
            CoreCode::Eqb(t, a, b) => {
                CoreCode::Eqb(t.clone(), Box::new(a.shift(delta, cutoff)), Box::new(b.shift(delta, cutoff)))
            }
            CoreCode::Ite(t, c, a, b) => CoreCode::Ite(
                t.clone(),
                Box::new(c.shift(delta, cutoff)),
                Box::new(a.shift(delta, cutoff)),
                Box::new(b.shift(delta, cutoff)),
            ),
            CoreCode::App(t1, t2, f, e) => CoreCode::App(
                t1.clone(),
                t2.clone(),
                Box::new(f.shift(delta, cutoff)),
                Box::new(e.shift(delta, cutoff)),
            ),
        }
    }

    pub fn subst_loc(&self, idx: usize, val: &CoreTerm) -> Self {
        match self {
            CoreCode::Var(k) => CoreCode::Var(*k),
            CoreCode::Const(v) => CoreCode::Const(v.clone()),
            CoreCode::Let(a, b) => {
                CoreCode::Let(Box::new(a.subst_loc(idx, val)), Box::new(b.subst_loc(idx, val)))
            }
            CoreCode::Zext(wi, wo, e) => CoreCode::Zext(*wi, *wo, Box::new(e.subst_loc(idx, val))),
            CoreCode::Sext(wi, wo, e) => CoreCode::Sext(*wi, *wo, Box::new(e.subst_loc(idx, val))),
            CoreCode::Extract(wi, hi, lo, e) => {
                CoreCode::Extract(*wi, *hi, *lo, Box::new(e.subst_loc(idx, val)))
            }
            CoreCode::Concat(w1, w2, a, b) => CoreCode::Concat(
                *w1,
                *w2,
                Box::new(a.subst_loc(idx, val)),
                Box::new(b.subst_loc(idx, val)),
            ),
            CoreCode::Bnot(c, e) => CoreCode::Bnot(*c, Box::new(e.subst_loc(idx, val))),
            CoreCode::Fst(e) => CoreCode::Fst(Box::new(e.subst_loc(idx, val))),
            CoreCode::Snd(e) => CoreCode::Snd(Box::new(e.subst_loc(idx, val))),
            CoreCode::Pair(a, b) => {
                CoreCode::Pair(Box::new(a.subst_loc(idx, val)), Box::new(b.subst_loc(idx, val)))
            }
            CoreCode::BinOp(op, c, a, b) => CoreCode::BinOp(
                *op,
                *c,
                Box::new(a.subst_loc(idx, val)),
                Box::new(b.subst_loc(idx, val)),
            ),
            CoreCode::Eqb(t, a, b) => CoreCode::Eqb(
                t.clone(),
                Box::new(a.subst_loc(idx, val)),
                Box::new(b.subst_loc(idx, val)),
            ),
            CoreCode::Ite(t, c, a, b) => CoreCode::Ite(
                t.clone(),
                Box::new(c.subst_loc(idx, val)),
                Box::new(a.subst_loc(idx, val)),
                Box::new(b.subst_loc(idx, val)),
            ),
            CoreCode::App(t1, t2, f, e) => CoreCode::App(
                t1.clone(),
                t2.clone(),
                Box::new(f.subst_loc(idx, val)),
                Box::new(e.subst_loc(idx, val)),
            ),
        }
    }

    pub fn has_free_loc(&self, target: usize) -> bool {
        match self {
            CoreCode::Var(_) | CoreCode::Const(_) => false,
            CoreCode::Let(a, b)
            | CoreCode::Concat(_, _, a, b)
            | CoreCode::Pair(a, b)
            | CoreCode::BinOp(_, _, a, b)
            | CoreCode::Eqb(_, a, b) => a.has_free_loc(target) || b.has_free_loc(target),
            CoreCode::Zext(_, _, e)
            | CoreCode::Sext(_, _, e)
            | CoreCode::Extract(_, _, _, e)
            | CoreCode::Bnot(_, e)
            | CoreCode::Fst(e)
            | CoreCode::Snd(e) => e.has_free_loc(target),
            CoreCode::Ite(_, c, a, b) => {
                c.has_free_loc(target) || a.has_free_loc(target) || b.has_free_loc(target)
            }
            CoreCode::App(_, _, f, e) => f.has_free_loc(target) || e.has_free_loc(target),
        }
    }

    pub fn collect_refs(
        &self,
        slots: &mut BTreeSet<usize>,
        ctxs: &mut BTreeSet<usize>,
        holes: &mut BTreeSet<usize>,
    ) {
        match self {
            CoreCode::Var(_) | CoreCode::Const(_) => {}
            CoreCode::Let(a, b)
            | CoreCode::Concat(_, _, a, b)
            | CoreCode::Pair(a, b)
            | CoreCode::BinOp(_, _, a, b)
            | CoreCode::Eqb(_, a, b) => {
                a.collect_refs(slots, ctxs, holes);
                b.collect_refs(slots, ctxs, holes);
            }
            CoreCode::Zext(_, _, e)
            | CoreCode::Sext(_, _, e)
            | CoreCode::Extract(_, _, _, e)
            | CoreCode::Bnot(_, e)
            | CoreCode::Fst(e)
            | CoreCode::Snd(e) => e.collect_refs(slots, ctxs, holes),
            CoreCode::Ite(_, c, a, b) => {
                c.collect_refs(slots, ctxs, holes);
                a.collect_refs(slots, ctxs, holes);
                b.collect_refs(slots, ctxs, holes);
            }
            CoreCode::App(_, _, f, e) => {
                f.collect_refs(slots, ctxs, holes);
                e.collect_refs(slots, ctxs, holes);
            }
        }
    }

    pub fn subst_hole(&self, hole: usize, val: &CoreTerm) -> Self {
        match self {
            CoreCode::Var(k) => CoreCode::Var(*k),
            CoreCode::Const(v) => CoreCode::Const(v.clone()),
            CoreCode::Let(a, b) => {
                CoreCode::Let(Box::new(a.subst_hole(hole, val)), Box::new(b.subst_hole(hole, val)))
            }
            CoreCode::Zext(wi, wo, e) => CoreCode::Zext(*wi, *wo, Box::new(e.subst_hole(hole, val))),
            CoreCode::Sext(wi, wo, e) => CoreCode::Sext(*wi, *wo, Box::new(e.subst_hole(hole, val))),
            CoreCode::Extract(wi, hi, lo, e) => {
                CoreCode::Extract(*wi, *hi, *lo, Box::new(e.subst_hole(hole, val)))
            }
            CoreCode::Concat(w1, w2, a, b) => CoreCode::Concat(
                *w1,
                *w2,
                Box::new(a.subst_hole(hole, val)),
                Box::new(b.subst_hole(hole, val)),
            ),
            CoreCode::Bnot(c, e) => CoreCode::Bnot(*c, Box::new(e.subst_hole(hole, val))),
            CoreCode::Fst(e) => CoreCode::Fst(Box::new(e.subst_hole(hole, val))),
            CoreCode::Snd(e) => CoreCode::Snd(Box::new(e.subst_hole(hole, val))),
            CoreCode::Pair(a, b) => {
                CoreCode::Pair(Box::new(a.subst_hole(hole, val)), Box::new(b.subst_hole(hole, val)))
            }
            CoreCode::BinOp(op, c, a, b) => CoreCode::BinOp(
                *op,
                *c,
                Box::new(a.subst_hole(hole, val)),
                Box::new(b.subst_hole(hole, val)),
            ),
            CoreCode::Eqb(t, a, b) => CoreCode::Eqb(
                t.clone(),
                Box::new(a.subst_hole(hole, val)),
                Box::new(b.subst_hole(hole, val)),
            ),
            CoreCode::Ite(t, c, a, b) => CoreCode::Ite(
                t.clone(),
                Box::new(c.subst_hole(hole, val)),
                Box::new(a.subst_hole(hole, val)),
                Box::new(b.subst_hole(hole, val)),
            ),
            CoreCode::App(t1, t2, f, e) => CoreCode::App(
                t1.clone(),
                t2.clone(),
                Box::new(f.subst_hole(hole, val)),
                Box::new(e.subst_hole(hole, val)),
            ),
        }
    }

    pub fn subst_slot(&self, slot: usize, val: &CoreTerm) -> Self {
        match self {
            CoreCode::Var(k) => CoreCode::Var(*k),
            CoreCode::Const(v) => CoreCode::Const(v.clone()),
            CoreCode::Let(a, b) => {
                CoreCode::Let(Box::new(a.subst_slot(slot, val)), Box::new(b.subst_slot(slot, val)))
            }
            CoreCode::Zext(wi, wo, e) => CoreCode::Zext(*wi, *wo, Box::new(e.subst_slot(slot, val))),
            CoreCode::Sext(wi, wo, e) => CoreCode::Sext(*wi, *wo, Box::new(e.subst_slot(slot, val))),
            CoreCode::Extract(wi, hi, lo, e) => {
                CoreCode::Extract(*wi, *hi, *lo, Box::new(e.subst_slot(slot, val)))
            }
            CoreCode::Concat(w1, w2, a, b) => CoreCode::Concat(
                *w1,
                *w2,
                Box::new(a.subst_slot(slot, val)),
                Box::new(b.subst_slot(slot, val)),
            ),
            CoreCode::Bnot(c, e) => CoreCode::Bnot(*c, Box::new(e.subst_slot(slot, val))),
            CoreCode::Fst(e) => CoreCode::Fst(Box::new(e.subst_slot(slot, val))),
            CoreCode::Snd(e) => CoreCode::Snd(Box::new(e.subst_slot(slot, val))),
            CoreCode::Pair(a, b) => {
                CoreCode::Pair(Box::new(a.subst_slot(slot, val)), Box::new(b.subst_slot(slot, val)))
            }
            CoreCode::BinOp(op, c, a, b) => CoreCode::BinOp(
                *op,
                *c,
                Box::new(a.subst_slot(slot, val)),
                Box::new(b.subst_slot(slot, val)),
            ),
            CoreCode::Eqb(t, a, b) => CoreCode::Eqb(
                t.clone(),
                Box::new(a.subst_slot(slot, val)),
                Box::new(b.subst_slot(slot, val)),
            ),
            CoreCode::Ite(t, c, a, b) => CoreCode::Ite(
                t.clone(),
                Box::new(c.subst_slot(slot, val)),
                Box::new(a.subst_slot(slot, val)),
                Box::new(b.subst_slot(slot, val)),
            ),
            CoreCode::App(t1, t2, f, e) => CoreCode::App(
                t1.clone(),
                t2.clone(),
                Box::new(f.subst_slot(slot, val)),
                Box::new(e.subst_slot(slot, val)),
            ),
        }
    }

    pub fn to_surface(&self) -> SurfaceCode {
        match self {
            CoreCode::Var(k) => SurfaceCode::Var(BigUint::from(*k)),
            CoreCode::Const(v) => SurfaceCode::Const(v.to_surface_lit()),
            CoreCode::Let(a, b) => SurfaceCode::Let(Box::new(a.to_surface()), Box::new(b.to_surface())),
            CoreCode::Zext(_, wo, e) => SurfaceCode::Op(CodeOpTail::Zext(*wo, Box::new(e.to_surface()))),
            CoreCode::Sext(_, wo, e) => SurfaceCode::Op(CodeOpTail::Sext(*wo, Box::new(e.to_surface()))),
            CoreCode::Extract(_, hi, lo, e) => SurfaceCode::Op(CodeOpTail::Extract(
                BigUint::from(*hi),
                BigUint::from(*lo),
                Box::new(e.to_surface()),
            )),
            CoreCode::Concat(_, _, a, b) => SurfaceCode::Op(CodeOpTail::Op(
                CodeOp::Concat,
                vec![a.to_surface(), b.to_surface()],
            )),
            CoreCode::Bnot(_, e) => SurfaceCode::Op(CodeOpTail::Op(CodeOp::Bnot, vec![e.to_surface()])),
            CoreCode::Fst(e) => SurfaceCode::Op(CodeOpTail::Op(CodeOp::Fst, vec![e.to_surface()])),
            CoreCode::Snd(e) => SurfaceCode::Op(CodeOpTail::Op(CodeOp::Snd, vec![e.to_surface()])),
            CoreCode::Pair(a, b) => {
                SurfaceCode::Op(CodeOpTail::Op(CodeOp::Pair, vec![a.to_surface(), b.to_surface()]))
            }
            CoreCode::BinOp(op, _, a, b) => SurfaceCode::Op(CodeOpTail::Op(
                op.to_code_op(),
                vec![a.to_surface(), b.to_surface()],
            )),
            CoreCode::Eqb(_, a, b) => {
                SurfaceCode::Op(CodeOpTail::Op(CodeOp::Eqb, vec![a.to_surface(), b.to_surface()]))
            }
            CoreCode::Ite(_, c, a, b) => SurfaceCode::Op(CodeOpTail::Op(
                CodeOp::Ite,
                vec![c.to_surface(), a.to_surface(), b.to_surface()],
            )),
            CoreCode::App(_, _, f, e) => {
                SurfaceCode::App(Box::new(f.to_surface()), Box::new(e.to_surface()))
            }
        }
    }
}

impl CoreTerm {
    /// Shift De Bruijn `Loc` indices >= `cutoff` by `delta`.
    pub fn shift(&self, delta: isize, cutoff: usize) -> Self {
        if delta == 0 {
            return self.clone();
        }
        match self {
            CoreTerm::Loc(k) => {
                if *k >= cutoff {
                    CoreTerm::Loc((*k as isize + delta) as usize)
                } else {
                    CoreTerm::Loc(*k)
                }
            }
            CoreTerm::Prop
            | CoreTerm::Type(_)
            | CoreTerm::Bot
            | CoreTerm::Top
            | CoreTerm::Bool
            | CoreTerm::Nat
            | CoreTerm::Int
            | CoreTerm::Bv(_)
            | CoreTerm::Code(_, _)
            | CoreTerm::Ctx(_)
            | CoreTerm::Slot(_)
            | CoreTerm::Lemma(_)
            | CoreTerm::Hole(_)
            | CoreTerm::Unit
            | CoreTerm::BoolLit(_)
            | CoreTerm::NatLit(_)
            | CoreTerm::IntLit(_)
            | CoreTerm::BvLit(_, _)
            | CoreTerm::Refl
            | CoreTerm::Decide => self.clone(),

            CoreTerm::Pi(a, b) => {
                CoreTerm::Pi(Box::new(a.shift(delta, cutoff)), Box::new(b.shift(delta, cutoff + 1)))
            }
            CoreTerm::Sig(a, b) => {
                CoreTerm::Sig(Box::new(a.shift(delta, cutoff)), Box::new(b.shift(delta, cutoff + 1)))
            }
            CoreTerm::Ex(a, b) => {
                CoreTerm::Ex(Box::new(a.shift(delta, cutoff)), Box::new(b.shift(delta, cutoff + 1)))
            }
            CoreTerm::Lam(a, b) => {
                CoreTerm::Lam(Box::new(a.shift(delta, cutoff)), Box::new(b.shift(delta, cutoff + 1)))
            }
            CoreTerm::Let(t, d, b) => CoreTerm::Let(
                Box::new(t.shift(delta, cutoff)),
                Box::new(d.shift(delta, cutoff)),
                Box::new(b.shift(delta, cutoff + 1)),
            ),

            CoreTerm::And(a, b) => {
                CoreTerm::And(Box::new(a.shift(delta, cutoff)), Box::new(b.shift(delta, cutoff)))
            }
            CoreTerm::Or(a, b) => {
                CoreTerm::Or(Box::new(a.shift(delta, cutoff)), Box::new(b.shift(delta, cutoff)))
            }
            CoreTerm::Not(a) => CoreTerm::Not(Box::new(a.shift(delta, cutoff))),
            CoreTerm::Iff(a, b) => {
                CoreTerm::Iff(Box::new(a.shift(delta, cutoff)), Box::new(b.shift(delta, cutoff)))
            }
            CoreTerm::Eq(a, x, y) => CoreTerm::Eq(
                Box::new(a.shift(delta, cutoff)),
                Box::new(x.shift(delta, cutoff)),
                Box::new(y.shift(delta, cutoff)),
            ),
            CoreTerm::Eqv(a, b, f, g) => CoreTerm::Eqv(
                Box::new(a.shift(delta, cutoff)),
                Box::new(b.shift(delta, cutoff)),
                Box::new(f.shift(delta, cutoff)),
                Box::new(g.shift(delta, cutoff)),
            ),
            CoreTerm::CmpProp(op, c, a, b) => CoreTerm::CmpProp(
                *op,
                *c,
                Box::new(a.shift(delta, cutoff)),
                Box::new(b.shift(delta, cutoff)),
            ),
            CoreTerm::Succ(a) => CoreTerm::Succ(Box::new(a.shift(delta, cutoff))),
            CoreTerm::Ipos(a) => CoreTerm::Ipos(Box::new(a.shift(delta, cutoff))),
            CoreTerm::Ineg(a) => CoreTerm::Ineg(Box::new(a.shift(delta, cutoff))),
            CoreTerm::Pair(a, b) => {
                CoreTerm::Pair(Box::new(a.shift(delta, cutoff)), Box::new(b.shift(delta, cutoff)))
            }
            CoreTerm::Fst(a) => CoreTerm::Fst(Box::new(a.shift(delta, cutoff))),
            CoreTerm::Snd(a) => CoreTerm::Snd(Box::new(a.shift(delta, cutoff))),
            CoreTerm::Inl(a) => CoreTerm::Inl(Box::new(a.shift(delta, cutoff))),
            CoreTerm::Inr(a) => CoreTerm::Inr(Box::new(a.shift(delta, cutoff))),
            CoreTerm::Ite(c, t, e) => CoreTerm::Ite(
                Box::new(c.shift(delta, cutoff)),
                Box::new(t.shift(delta, cutoff)),
                Box::new(e.shift(delta, cutoff)),
            ),
            CoreTerm::App(f, a) => {
                CoreTerm::App(Box::new(f.shift(delta, cutoff)), Box::new(a.shift(delta, cutoff)))
            }
            CoreTerm::Subst { ty, lhs, rhs, motive, eq, pf } => CoreTerm::Subst {
                ty: Box::new(ty.shift(delta, cutoff)),
                lhs: Box::new(lhs.shift(delta, cutoff)),
                rhs: Box::new(rhs.shift(delta, cutoff)),
                motive: Box::new(motive.shift(delta, cutoff)),
                eq: Box::new(eq.shift(delta, cutoff)),
                pf: Box::new(pf.shift(delta, cutoff)),
            },
            CoreTerm::Absurd(t, p) => {
                CoreTerm::Absurd(Box::new(t.shift(delta, cutoff)), Box::new(p.shift(delta, cutoff)))
            }
            CoreTerm::Dne(p) => CoreTerm::Dne(Box::new(p.shift(delta, cutoff))),
            CoreTerm::Cong(f, e) => {
                CoreTerm::Cong(Box::new(f.shift(delta, cutoff)), Box::new(e.shift(delta, cutoff)))
            }
            CoreTerm::Sym(e) => CoreTerm::Sym(Box::new(e.shift(delta, cutoff))),
            CoreTerm::Trans(e1, e2) => {
                CoreTerm::Trans(Box::new(e1.shift(delta, cutoff)), Box::new(e2.shift(delta, cutoff)))
            }
            CoreTerm::OracleProof(o, p) => {
                CoreTerm::OracleProof(*o, Box::new(p.shift(delta, cutoff)))
            }
            CoreTerm::BinOp(op, c, a, b) => CoreTerm::BinOp(
                *op,
                *c,
                Box::new(a.shift(delta, cutoff)),
                Box::new(b.shift(delta, cutoff)),
            ),
            CoreTerm::Eqb(t, a, b) => CoreTerm::Eqb(
                Box::new(t.shift(delta, cutoff)),
                Box::new(a.shift(delta, cutoff)),
                Box::new(b.shift(delta, cutoff)),
            ),
            CoreTerm::Bnot(c, a) => CoreTerm::Bnot(*c, Box::new(a.shift(delta, cutoff))),
            CoreTerm::Zext(wi, wo, a) => CoreTerm::Zext(*wi, *wo, Box::new(a.shift(delta, cutoff))),
            CoreTerm::Sext(wi, wo, a) => CoreTerm::Sext(*wi, *wo, Box::new(a.shift(delta, cutoff))),
            CoreTerm::Extract(wi, hi, lo, a) => {
                CoreTerm::Extract(*wi, *hi, *lo, Box::new(a.shift(delta, cutoff)))
            }
            CoreTerm::BvConcat(w1, w2, a, b) => CoreTerm::BvConcat(
                *w1,
                *w2,
                Box::new(a.shift(delta, cutoff)),
                Box::new(b.shift(delta, cutoff)),
            ),
            CoreTerm::CodeExpr(c) => CoreTerm::CodeExpr(c.shift(delta, cutoff)),
            CoreTerm::Run(a, b, c, x) => CoreTerm::Run(
                a.clone(),
                b.clone(),
                Box::new(c.shift(delta, cutoff)),
                x.as_ref().map(|v| Box::new(v.shift(delta, cutoff))),
            ),
            CoreTerm::Cost(a, b, c) => {
                CoreTerm::Cost(a.clone(), b.clone(), Box::new(c.shift(delta, cutoff)))
            }
        }
    }

    pub fn unshift(&self, delta: usize, cutoff: usize) -> Self {
        self.shift(-(delta as isize), cutoff)
    }

    /// Substitute `Loc(idx)` with `val`, decrementing indices > `idx` by 1 (standard De Bruijn `subst_0`).
    pub fn subst_loc_and_pop(&self, val: &CoreTerm) -> Self {
        self.subst_loc(0, &val.shift(1, 0)).unshift(1, 0)
    }

    /// Replace `Loc(idx)` with `val` (without popping).
    pub fn subst_loc(&self, idx: usize, val: &CoreTerm) -> Self {
        match self {
            CoreTerm::Loc(k) => {
                if *k == idx {
                    val.clone()
                } else {
                    CoreTerm::Loc(*k)
                }
            }
            CoreTerm::Prop
            | CoreTerm::Type(_)
            | CoreTerm::Bot
            | CoreTerm::Top
            | CoreTerm::Bool
            | CoreTerm::Nat
            | CoreTerm::Int
            | CoreTerm::Bv(_)
            | CoreTerm::Code(_, _)
            | CoreTerm::Ctx(_)
            | CoreTerm::Slot(_)
            | CoreTerm::Lemma(_)
            | CoreTerm::Hole(_)
            | CoreTerm::Unit
            | CoreTerm::BoolLit(_)
            | CoreTerm::NatLit(_)
            | CoreTerm::IntLit(_)
            | CoreTerm::BvLit(_, _)
            | CoreTerm::Refl
            | CoreTerm::Decide => self.clone(),

            CoreTerm::Pi(a, b) => CoreTerm::Pi(
                Box::new(a.subst_loc(idx, val)),
                Box::new(b.subst_loc(idx + 1, &val.shift(1, 0))),
            ),
            CoreTerm::Sig(a, b) => CoreTerm::Sig(
                Box::new(a.subst_loc(idx, val)),
                Box::new(b.subst_loc(idx + 1, &val.shift(1, 0))),
            ),
            CoreTerm::Ex(a, b) => CoreTerm::Ex(
                Box::new(a.subst_loc(idx, val)),
                Box::new(b.subst_loc(idx + 1, &val.shift(1, 0))),
            ),
            CoreTerm::Lam(a, b) => CoreTerm::Lam(
                Box::new(a.subst_loc(idx, val)),
                Box::new(b.subst_loc(idx + 1, &val.shift(1, 0))),
            ),
            CoreTerm::Let(t, d, b) => CoreTerm::Let(
                Box::new(t.subst_loc(idx, val)),
                Box::new(d.subst_loc(idx, val)),
                Box::new(b.subst_loc(idx + 1, &val.shift(1, 0))),
            ),
            CoreTerm::And(a, b) => {
                CoreTerm::And(Box::new(a.subst_loc(idx, val)), Box::new(b.subst_loc(idx, val)))
            }
            CoreTerm::Or(a, b) => {
                CoreTerm::Or(Box::new(a.subst_loc(idx, val)), Box::new(b.subst_loc(idx, val)))
            }
            CoreTerm::Not(a) => CoreTerm::Not(Box::new(a.subst_loc(idx, val))),
            CoreTerm::Iff(a, b) => {
                CoreTerm::Iff(Box::new(a.subst_loc(idx, val)), Box::new(b.subst_loc(idx, val)))
            }
            CoreTerm::Eq(a, x, y) => CoreTerm::Eq(
                Box::new(a.subst_loc(idx, val)),
                Box::new(x.subst_loc(idx, val)),
                Box::new(y.subst_loc(idx, val)),
            ),
            CoreTerm::Eqv(a, b, f, g) => CoreTerm::Eqv(
                Box::new(a.subst_loc(idx, val)),
                Box::new(b.subst_loc(idx, val)),
                Box::new(f.subst_loc(idx, val)),
                Box::new(g.subst_loc(idx, val)),
            ),
            CoreTerm::CmpProp(op, c, a, b) => CoreTerm::CmpProp(
                *op,
                *c,
                Box::new(a.subst_loc(idx, val)),
                Box::new(b.subst_loc(idx, val)),
            ),
            CoreTerm::Succ(a) => CoreTerm::Succ(Box::new(a.subst_loc(idx, val))),
            CoreTerm::Ipos(a) => CoreTerm::Ipos(Box::new(a.subst_loc(idx, val))),
            CoreTerm::Ineg(a) => CoreTerm::Ineg(Box::new(a.subst_loc(idx, val))),
            CoreTerm::Pair(a, b) => {
                CoreTerm::Pair(Box::new(a.subst_loc(idx, val)), Box::new(b.subst_loc(idx, val)))
            }
            CoreTerm::Fst(a) => CoreTerm::Fst(Box::new(a.subst_loc(idx, val))),
            CoreTerm::Snd(a) => CoreTerm::Snd(Box::new(a.subst_loc(idx, val))),
            CoreTerm::Inl(a) => CoreTerm::Inl(Box::new(a.subst_loc(idx, val))),
            CoreTerm::Inr(a) => CoreTerm::Inr(Box::new(a.subst_loc(idx, val))),
            CoreTerm::Ite(c, t, e) => CoreTerm::Ite(
                Box::new(c.subst_loc(idx, val)),
                Box::new(t.subst_loc(idx, val)),
                Box::new(e.subst_loc(idx, val)),
            ),
            CoreTerm::App(f, a) => {
                CoreTerm::App(Box::new(f.subst_loc(idx, val)), Box::new(a.subst_loc(idx, val)))
            }
            CoreTerm::Subst { ty, lhs, rhs, motive, eq, pf } => CoreTerm::Subst {
                ty: Box::new(ty.subst_loc(idx, val)),
                lhs: Box::new(lhs.subst_loc(idx, val)),
                rhs: Box::new(rhs.subst_loc(idx, val)),
                motive: Box::new(motive.subst_loc(idx, val)),
                eq: Box::new(eq.subst_loc(idx, val)),
                pf: Box::new(pf.subst_loc(idx, val)),
            },
            CoreTerm::Absurd(t, p) => {
                CoreTerm::Absurd(Box::new(t.subst_loc(idx, val)), Box::new(p.subst_loc(idx, val)))
            }
            CoreTerm::Dne(p) => CoreTerm::Dne(Box::new(p.subst_loc(idx, val))),
            CoreTerm::Cong(f, e) => {
                CoreTerm::Cong(Box::new(f.subst_loc(idx, val)), Box::new(e.subst_loc(idx, val)))
            }
            CoreTerm::Sym(e) => CoreTerm::Sym(Box::new(e.subst_loc(idx, val))),
            CoreTerm::Trans(e1, e2) => {
                CoreTerm::Trans(Box::new(e1.subst_loc(idx, val)), Box::new(e2.subst_loc(idx, val)))
            }
            CoreTerm::OracleProof(o, p) => {
                CoreTerm::OracleProof(*o, Box::new(p.subst_loc(idx, val)))
            }
            CoreTerm::BinOp(op, c, a, b) => CoreTerm::BinOp(
                *op,
                *c,
                Box::new(a.subst_loc(idx, val)),
                Box::new(b.subst_loc(idx, val)),
            ),
            CoreTerm::Eqb(t, a, b) => CoreTerm::Eqb(
                Box::new(t.subst_loc(idx, val)),
                Box::new(a.subst_loc(idx, val)),
                Box::new(b.subst_loc(idx, val)),
            ),
            CoreTerm::Bnot(c, a) => CoreTerm::Bnot(*c, Box::new(a.subst_loc(idx, val))),
            CoreTerm::Zext(wi, wo, a) => CoreTerm::Zext(*wi, *wo, Box::new(a.subst_loc(idx, val))),
            CoreTerm::Sext(wi, wo, a) => CoreTerm::Sext(*wi, *wo, Box::new(a.subst_loc(idx, val))),
            CoreTerm::Extract(wi, hi, lo, a) => {
                CoreTerm::Extract(*wi, *hi, *lo, Box::new(a.subst_loc(idx, val)))
            }
            CoreTerm::BvConcat(w1, w2, a, b) => CoreTerm::BvConcat(
                *w1,
                *w2,
                Box::new(a.subst_loc(idx, val)),
                Box::new(b.subst_loc(idx, val)),
            ),
            CoreTerm::CodeExpr(c) => CoreTerm::CodeExpr(c.subst_loc(idx, val)),
            CoreTerm::Run(a, b, c, x) => CoreTerm::Run(
                a.clone(),
                b.clone(),
                Box::new(c.subst_loc(idx, val)),
                x.as_ref().map(|v| Box::new(v.subst_loc(idx, val))),
            ),
            CoreTerm::Cost(a, b, c) => {
                CoreTerm::Cost(a.clone(), b.clone(), Box::new(c.subst_loc(idx, val)))
            }
        }
    }

    pub fn has_free_loc(&self, target: usize) -> bool {
        match self {
            CoreTerm::Loc(k) => *k == target,
            CoreTerm::Prop
            | CoreTerm::Type(_)
            | CoreTerm::Bot
            | CoreTerm::Top
            | CoreTerm::Bool
            | CoreTerm::Nat
            | CoreTerm::Int
            | CoreTerm::Bv(_)
            | CoreTerm::Code(_, _)
            | CoreTerm::Ctx(_)
            | CoreTerm::Slot(_)
            | CoreTerm::Lemma(_)
            | CoreTerm::Hole(_)
            | CoreTerm::Unit
            | CoreTerm::BoolLit(_)
            | CoreTerm::NatLit(_)
            | CoreTerm::IntLit(_)
            | CoreTerm::BvLit(_, _)
            | CoreTerm::Refl
            | CoreTerm::Decide => false,

            CoreTerm::Pi(a, b)
            | CoreTerm::Sig(a, b)
            | CoreTerm::Ex(a, b)
            | CoreTerm::Lam(a, b) => a.has_free_loc(target) || b.has_free_loc(target + 1),
            CoreTerm::Let(t, d, b) => {
                t.has_free_loc(target) || d.has_free_loc(target) || b.has_free_loc(target + 1)
            }
            CoreTerm::And(a, b)
            | CoreTerm::Or(a, b)
            | CoreTerm::Iff(a, b)
            | CoreTerm::CmpProp(_, _, a, b)
            | CoreTerm::Pair(a, b)
            | CoreTerm::App(a, b)
            | CoreTerm::Absurd(a, b)
            | CoreTerm::Cong(a, b)
            | CoreTerm::Trans(a, b)
            | CoreTerm::BinOp(_, _, a, b)
            | CoreTerm::BvConcat(_, _, a, b) => a.has_free_loc(target) || b.has_free_loc(target),
            CoreTerm::Not(a)
            | CoreTerm::Succ(a)
            | CoreTerm::Ipos(a)
            | CoreTerm::Ineg(a)
            | CoreTerm::Fst(a)
            | CoreTerm::Snd(a)
            | CoreTerm::Inl(a)
            | CoreTerm::Inr(a)
            | CoreTerm::Dne(a)
            | CoreTerm::Sym(a)
            | CoreTerm::OracleProof(_, a)
            | CoreTerm::Bnot(_, a)
            | CoreTerm::Zext(_, _, a)
            | CoreTerm::Sext(_, _, a)
            | CoreTerm::Extract(_, _, _, a)
            | CoreTerm::Cost(_, _, a) => a.has_free_loc(target),
            CoreTerm::Eq(a, b, c)
            | CoreTerm::Ite(a, b, c)
            | CoreTerm::Eqb(a, b, c) => {
                a.has_free_loc(target) || b.has_free_loc(target) || c.has_free_loc(target)
            }
            CoreTerm::Eqv(a, b, c, d) => {
                a.has_free_loc(target)
                    || b.has_free_loc(target)
                    || c.has_free_loc(target)
                    || d.has_free_loc(target)
            }
            CoreTerm::Subst { ty, lhs, rhs, motive, eq, pf } => {
                ty.has_free_loc(target)
                    || lhs.has_free_loc(target)
                    || rhs.has_free_loc(target)
                    || motive.has_free_loc(target)
                    || eq.has_free_loc(target)
                    || pf.has_free_loc(target)
            }
            CoreTerm::CodeExpr(c) => c.has_free_loc(target),
            CoreTerm::Run(_, _, c, x) => {
                c.has_free_loc(target) || x.as_ref().map_or(false, |v| v.has_free_loc(target))
            }
        }
    }

    pub fn has_any_free_loc(&self, depth: usize) -> bool {
        match self {
            CoreTerm::Loc(k) => *k >= depth,
            CoreTerm::Pi(a, b)
            | CoreTerm::Sig(a, b)
            | CoreTerm::Ex(a, b)
            | CoreTerm::Lam(a, b) => a.has_any_free_loc(depth) || b.has_any_free_loc(depth + 1),
            CoreTerm::Let(t, d, b) => {
                t.has_any_free_loc(depth) || d.has_any_free_loc(depth) || b.has_any_free_loc(depth + 1)
            }
            CoreTerm::CodeExpr(c) => {
                // Only App inside CodeExpr can contain CoreTerm with Loc
                code_has_any_free_loc(c, depth)
            }
            CoreTerm::And(a, b)
            | CoreTerm::Or(a, b)
            | CoreTerm::Iff(a, b)
            | CoreTerm::CmpProp(_, _, a, b)
            | CoreTerm::Pair(a, b)
            | CoreTerm::App(a, b)
            | CoreTerm::Absurd(a, b)
            | CoreTerm::Cong(a, b)
            | CoreTerm::Trans(a, b)
            | CoreTerm::BinOp(_, _, a, b)
            | CoreTerm::BvConcat(_, _, a, b) => {
                a.has_any_free_loc(depth) || b.has_any_free_loc(depth)
            }
            CoreTerm::Not(a)
            | CoreTerm::Succ(a)
            | CoreTerm::Ipos(a)
            | CoreTerm::Ineg(a)
            | CoreTerm::Fst(a)
            | CoreTerm::Snd(a)
            | CoreTerm::Inl(a)
            | CoreTerm::Inr(a)
            | CoreTerm::Dne(a)
            | CoreTerm::Sym(a)
            | CoreTerm::OracleProof(_, a)
            | CoreTerm::Bnot(_, a)
            | CoreTerm::Zext(_, _, a)
            | CoreTerm::Sext(_, _, a)
            | CoreTerm::Extract(_, _, _, a)
            | CoreTerm::Cost(_, _, a) => a.has_any_free_loc(depth),
            CoreTerm::Eq(a, b, c)
            | CoreTerm::Ite(a, b, c)
            | CoreTerm::Eqb(a, b, c) => {
                a.has_any_free_loc(depth) || b.has_any_free_loc(depth) || c.has_any_free_loc(depth)
            }
            CoreTerm::Eqv(a, b, c, d) => {
                a.has_any_free_loc(depth)
                    || b.has_any_free_loc(depth)
                    || c.has_any_free_loc(depth)
                    || d.has_any_free_loc(depth)
            }
            CoreTerm::Subst { ty, lhs, rhs, motive, eq, pf } => {
                ty.has_any_free_loc(depth)
                    || lhs.has_any_free_loc(depth)
                    || rhs.has_any_free_loc(depth)
                    || motive.has_any_free_loc(depth)
                    || eq.has_any_free_loc(depth)
                    || pf.has_any_free_loc(depth)
            }
            CoreTerm::Run(_, _, c, x) => {
                c.has_any_free_loc(depth) || x.as_ref().map_or(false, |v| v.has_any_free_loc(depth))
            }
            _ => false,
        }
    }

    pub fn collect_refs(
        &self,
        slots: &mut BTreeSet<usize>,
        ctxs: &mut BTreeSet<usize>,
        holes: &mut BTreeSet<usize>,
    ) {
        match self {
            CoreTerm::Slot(s) => { slots.insert(*s); }
            CoreTerm::Ctx(c) => { ctxs.insert(*c); }
            CoreTerm::Hole(h) => { holes.insert(*h); }
            CoreTerm::Pi(a, b)
            | CoreTerm::Sig(a, b)
            | CoreTerm::Ex(a, b)
            | CoreTerm::Lam(a, b)
            | CoreTerm::And(a, b)
            | CoreTerm::Or(a, b)
            | CoreTerm::Iff(a, b)
            | CoreTerm::CmpProp(_, _, a, b)
            | CoreTerm::Pair(a, b)
            | CoreTerm::App(a, b)
            | CoreTerm::Absurd(a, b)
            | CoreTerm::Cong(a, b)
            | CoreTerm::Trans(a, b)
            | CoreTerm::BinOp(_, _, a, b)
            | CoreTerm::BvConcat(_, _, a, b) => {
                a.collect_refs(slots, ctxs, holes);
                b.collect_refs(slots, ctxs, holes);
            }
            CoreTerm::Let(a, b, c)
            | CoreTerm::Eq(a, b, c)
            | CoreTerm::Ite(a, b, c)
            | CoreTerm::Eqb(a, b, c) => {
                a.collect_refs(slots, ctxs, holes);
                b.collect_refs(slots, ctxs, holes);
                c.collect_refs(slots, ctxs, holes);
            }
            CoreTerm::Eqv(a, b, c, d) => {
                a.collect_refs(slots, ctxs, holes);
                b.collect_refs(slots, ctxs, holes);
                c.collect_refs(slots, ctxs, holes);
                d.collect_refs(slots, ctxs, holes);
            }
            CoreTerm::Subst { ty, lhs, rhs, motive, eq, pf } => {
                ty.collect_refs(slots, ctxs, holes);
                lhs.collect_refs(slots, ctxs, holes);
                rhs.collect_refs(slots, ctxs, holes);
                motive.collect_refs(slots, ctxs, holes);
                eq.collect_refs(slots, ctxs, holes);
                pf.collect_refs(slots, ctxs, holes);
            }
            CoreTerm::Not(a)
            | CoreTerm::Succ(a)
            | CoreTerm::Ipos(a)
            | CoreTerm::Ineg(a)
            | CoreTerm::Fst(a)
            | CoreTerm::Snd(a)
            | CoreTerm::Inl(a)
            | CoreTerm::Inr(a)
            | CoreTerm::Dne(a)
            | CoreTerm::Sym(a)
            | CoreTerm::OracleProof(_, a)
            | CoreTerm::Bnot(_, a)
            | CoreTerm::Zext(_, _, a)
            | CoreTerm::Sext(_, _, a)
            | CoreTerm::Extract(_, _, _, a)
            | CoreTerm::Cost(_, _, a) => a.collect_refs(slots, ctxs, holes),
            CoreTerm::CodeExpr(c) => c.collect_refs(slots, ctxs, holes),
            CoreTerm::Run(_, _, c, x) => {
                c.collect_refs(slots, ctxs, holes);
                if let Some(v) = x {
                    v.collect_refs(slots, ctxs, holes);
                }
            }
            _ => {}
        }
    }

    pub fn subst_hole(&self, hole: usize, val: &CoreTerm) -> Self {
        match self {
            CoreTerm::Hole(h) if *h == hole => val.clone(),
            CoreTerm::Pi(a, b) => CoreTerm::Pi(
                Box::new(a.subst_hole(hole, val)),
                Box::new(b.subst_hole(hole, &val.shift(1, 0))),
            ),
            CoreTerm::Sig(a, b) => CoreTerm::Sig(
                Box::new(a.subst_hole(hole, val)),
                Box::new(b.subst_hole(hole, &val.shift(1, 0))),
            ),
            CoreTerm::Ex(a, b) => CoreTerm::Ex(
                Box::new(a.subst_hole(hole, val)),
                Box::new(b.subst_hole(hole, &val.shift(1, 0))),
            ),
            CoreTerm::Lam(a, b) => CoreTerm::Lam(
                Box::new(a.subst_hole(hole, val)),
                Box::new(b.subst_hole(hole, &val.shift(1, 0))),
            ),
            CoreTerm::Let(t, d, b) => CoreTerm::Let(
                Box::new(t.subst_hole(hole, val)),
                Box::new(d.subst_hole(hole, val)),
                Box::new(b.subst_hole(hole, &val.shift(1, 0))),
            ),
            CoreTerm::And(a, b) => CoreTerm::And(Box::new(a.subst_hole(hole, val)), Box::new(b.subst_hole(hole, val))),
            CoreTerm::Or(a, b) => CoreTerm::Or(Box::new(a.subst_hole(hole, val)), Box::new(b.subst_hole(hole, val))),
            CoreTerm::Not(a) => CoreTerm::Not(Box::new(a.subst_hole(hole, val))),
            CoreTerm::Iff(a, b) => CoreTerm::Iff(Box::new(a.subst_hole(hole, val)), Box::new(b.subst_hole(hole, val))),
            CoreTerm::Eq(a, x, y) => CoreTerm::Eq(
                Box::new(a.subst_hole(hole, val)),
                Box::new(x.subst_hole(hole, val)),
                Box::new(y.subst_hole(hole, val)),
            ),
            CoreTerm::Eqv(a, b, f, g) => CoreTerm::Eqv(
                Box::new(a.subst_hole(hole, val)),
                Box::new(b.subst_hole(hole, val)),
                Box::new(f.subst_hole(hole, val)),
                Box::new(g.subst_hole(hole, val)),
            ),
            CoreTerm::CmpProp(op, c, a, b) => CoreTerm::CmpProp(
                *op,
                *c,
                Box::new(a.subst_hole(hole, val)),
                Box::new(b.subst_hole(hole, val)),
            ),
            CoreTerm::Succ(a) => CoreTerm::Succ(Box::new(a.subst_hole(hole, val))),
            CoreTerm::Ipos(a) => CoreTerm::Ipos(Box::new(a.subst_hole(hole, val))),
            CoreTerm::Ineg(a) => CoreTerm::Ineg(Box::new(a.subst_hole(hole, val))),
            CoreTerm::Pair(a, b) => CoreTerm::Pair(Box::new(a.subst_hole(hole, val)), Box::new(b.subst_hole(hole, val))),
            CoreTerm::Fst(a) => CoreTerm::Fst(Box::new(a.subst_hole(hole, val))),
            CoreTerm::Snd(a) => CoreTerm::Snd(Box::new(a.subst_hole(hole, val))),
            CoreTerm::Inl(a) => CoreTerm::Inl(Box::new(a.subst_hole(hole, val))),
            CoreTerm::Inr(a) => CoreTerm::Inr(Box::new(a.subst_hole(hole, val))),
            CoreTerm::Ite(c, t, e) => CoreTerm::Ite(
                Box::new(c.subst_hole(hole, val)),
                Box::new(t.subst_hole(hole, val)),
                Box::new(e.subst_hole(hole, val)),
            ),
            CoreTerm::App(f, a) => CoreTerm::App(Box::new(f.subst_hole(hole, val)), Box::new(a.subst_hole(hole, val))),
            CoreTerm::Subst { ty, lhs, rhs, motive, eq, pf } => CoreTerm::Subst {
                ty: Box::new(ty.subst_hole(hole, val)),
                lhs: Box::new(lhs.subst_hole(hole, val)),
                rhs: Box::new(rhs.subst_hole(hole, val)),
                motive: Box::new(motive.subst_hole(hole, val)),
                eq: Box::new(eq.subst_hole(hole, val)),
                pf: Box::new(pf.subst_hole(hole, val)),
            },
            CoreTerm::Absurd(t, p) => CoreTerm::Absurd(Box::new(t.subst_hole(hole, val)), Box::new(p.subst_hole(hole, val))),
            CoreTerm::Dne(p) => CoreTerm::Dne(Box::new(p.subst_hole(hole, val))),
            CoreTerm::Cong(f, e) => CoreTerm::Cong(Box::new(f.subst_hole(hole, val)), Box::new(e.subst_hole(hole, val))),
            CoreTerm::Sym(e) => CoreTerm::Sym(Box::new(e.subst_hole(hole, val))),
            CoreTerm::Trans(e1, e2) => CoreTerm::Trans(Box::new(e1.subst_hole(hole, val)), Box::new(e2.subst_hole(hole, val))),
            CoreTerm::OracleProof(o, p) => CoreTerm::OracleProof(*o, Box::new(p.subst_hole(hole, val))),
            CoreTerm::BinOp(op, c, a, b) => CoreTerm::BinOp(
                *op,
                *c,
                Box::new(a.subst_hole(hole, val)),
                Box::new(b.subst_hole(hole, val)),
            ),
            CoreTerm::Eqb(t, a, b) => CoreTerm::Eqb(
                Box::new(t.subst_hole(hole, val)),
                Box::new(a.subst_hole(hole, val)),
                Box::new(b.subst_hole(hole, val)),
            ),
            CoreTerm::Bnot(c, a) => CoreTerm::Bnot(*c, Box::new(a.subst_hole(hole, val))),
            CoreTerm::Zext(wi, wo, a) => CoreTerm::Zext(*wi, *wo, Box::new(a.subst_hole(hole, val))),
            CoreTerm::Sext(wi, wo, a) => CoreTerm::Sext(*wi, *wo, Box::new(a.subst_hole(hole, val))),
            CoreTerm::Extract(wi, hi, lo, a) => CoreTerm::Extract(*wi, *hi, *lo, Box::new(a.subst_hole(hole, val))),
            CoreTerm::BvConcat(w1, w2, a, b) => CoreTerm::BvConcat(
                *w1,
                *w2,
                Box::new(a.subst_hole(hole, val)),
                Box::new(b.subst_hole(hole, val)),
            ),
            CoreTerm::CodeExpr(c) => CoreTerm::CodeExpr(c.subst_hole(hole, val)),
            CoreTerm::Run(a, b, c, x) => CoreTerm::Run(
                a.clone(),
                b.clone(),
                Box::new(c.subst_hole(hole, val)),
                x.as_ref().map(|v| Box::new(v.subst_hole(hole, val))),
            ),
            CoreTerm::Cost(a, b, c) => CoreTerm::Cost(a.clone(), b.clone(), Box::new(c.subst_hole(hole, val))),
            _ => self.clone(),
        }
    }

    pub fn subst_slot(&self, slot: usize, val: &CoreTerm) -> Self {
        match self {
            CoreTerm::Slot(s) if *s == slot => val.clone(),
            CoreTerm::Pi(a, b) => CoreTerm::Pi(
                Box::new(a.subst_slot(slot, val)),
                Box::new(b.subst_slot(slot, &val.shift(1, 0))),
            ),
            CoreTerm::Sig(a, b) => CoreTerm::Sig(
                Box::new(a.subst_slot(slot, val)),
                Box::new(b.subst_slot(slot, &val.shift(1, 0))),
            ),
            CoreTerm::Ex(a, b) => CoreTerm::Ex(
                Box::new(a.subst_slot(slot, val)),
                Box::new(b.subst_slot(slot, &val.shift(1, 0))),
            ),
            CoreTerm::Lam(a, b) => CoreTerm::Lam(
                Box::new(a.subst_slot(slot, val)),
                Box::new(b.subst_slot(slot, &val.shift(1, 0))),
            ),
            CoreTerm::Let(t, d, b) => CoreTerm::Let(
                Box::new(t.subst_slot(slot, val)),
                Box::new(d.subst_slot(slot, val)),
                Box::new(b.subst_slot(slot, &val.shift(1, 0))),
            ),
            CoreTerm::And(a, b) => CoreTerm::And(Box::new(a.subst_slot(slot, val)), Box::new(b.subst_slot(slot, val))),
            CoreTerm::Or(a, b) => CoreTerm::Or(Box::new(a.subst_slot(slot, val)), Box::new(b.subst_slot(slot, val))),
            CoreTerm::Not(a) => CoreTerm::Not(Box::new(a.subst_slot(slot, val))),
            CoreTerm::Iff(a, b) => CoreTerm::Iff(Box::new(a.subst_slot(slot, val)), Box::new(b.subst_slot(slot, val))),
            CoreTerm::Eq(a, x, y) => CoreTerm::Eq(
                Box::new(a.subst_slot(slot, val)),
                Box::new(x.subst_slot(slot, val)),
                Box::new(y.subst_slot(slot, val)),
            ),
            CoreTerm::Eqv(a, b, f, g) => CoreTerm::Eqv(
                Box::new(a.subst_slot(slot, val)),
                Box::new(b.subst_slot(slot, val)),
                Box::new(f.subst_slot(slot, val)),
                Box::new(g.subst_slot(slot, val)),
            ),
            CoreTerm::CmpProp(op, c, a, b) => CoreTerm::CmpProp(
                *op,
                *c,
                Box::new(a.subst_slot(slot, val)),
                Box::new(b.subst_slot(slot, val)),
            ),
            CoreTerm::Succ(a) => CoreTerm::Succ(Box::new(a.subst_slot(slot, val))),
            CoreTerm::Ipos(a) => CoreTerm::Ipos(Box::new(a.subst_slot(slot, val))),
            CoreTerm::Ineg(a) => CoreTerm::Ineg(Box::new(a.subst_slot(slot, val))),
            CoreTerm::Pair(a, b) => CoreTerm::Pair(Box::new(a.subst_slot(slot, val)), Box::new(b.subst_slot(slot, val))),
            CoreTerm::Fst(a) => CoreTerm::Fst(Box::new(a.subst_slot(slot, val))),
            CoreTerm::Snd(a) => CoreTerm::Snd(Box::new(a.subst_slot(slot, val))),
            CoreTerm::Inl(a) => CoreTerm::Inl(Box::new(a.subst_slot(slot, val))),
            CoreTerm::Inr(a) => CoreTerm::Inr(Box::new(a.subst_slot(slot, val))),
            CoreTerm::Ite(c, t, e) => CoreTerm::Ite(
                Box::new(c.subst_slot(slot, val)),
                Box::new(t.subst_slot(slot, val)),
                Box::new(e.subst_slot(slot, val)),
            ),
            CoreTerm::App(f, a) => CoreTerm::App(Box::new(f.subst_slot(slot, val)), Box::new(a.subst_slot(slot, val))),
            CoreTerm::Subst { ty, lhs, rhs, motive, eq, pf } => CoreTerm::Subst {
                ty: Box::new(ty.subst_slot(slot, val)),
                lhs: Box::new(lhs.subst_slot(slot, val)),
                rhs: Box::new(rhs.subst_slot(slot, val)),
                motive: Box::new(motive.subst_slot(slot, val)),
                eq: Box::new(eq.subst_slot(slot, val)),
                pf: Box::new(pf.subst_slot(slot, val)),
            },
            CoreTerm::Absurd(t, p) => CoreTerm::Absurd(Box::new(t.subst_slot(slot, val)), Box::new(p.subst_slot(slot, val))),
            CoreTerm::Dne(p) => CoreTerm::Dne(Box::new(p.subst_slot(slot, val))),
            CoreTerm::Cong(f, e) => CoreTerm::Cong(Box::new(f.subst_slot(slot, val)), Box::new(e.subst_slot(slot, val))),
            CoreTerm::Sym(e) => CoreTerm::Sym(Box::new(e.subst_slot(slot, val))),
            CoreTerm::Trans(e1, e2) => CoreTerm::Trans(Box::new(e1.subst_slot(slot, val)), Box::new(e2.subst_slot(slot, val))),
            CoreTerm::OracleProof(o, p) => CoreTerm::OracleProof(*o, Box::new(p.subst_slot(slot, val))),
            CoreTerm::BinOp(op, c, a, b) => CoreTerm::BinOp(
                *op,
                *c,
                Box::new(a.subst_slot(slot, val)),
                Box::new(b.subst_slot(slot, val)),
            ),
            CoreTerm::Eqb(t, a, b) => CoreTerm::Eqb(
                Box::new(t.subst_slot(slot, val)),
                Box::new(a.subst_slot(slot, val)),
                Box::new(b.subst_slot(slot, val)),
            ),
            CoreTerm::Bnot(c, a) => CoreTerm::Bnot(*c, Box::new(a.subst_slot(slot, val))),
            CoreTerm::Zext(wi, wo, a) => CoreTerm::Zext(*wi, *wo, Box::new(a.subst_slot(slot, val))),
            CoreTerm::Sext(wi, wo, a) => CoreTerm::Sext(*wi, *wo, Box::new(a.subst_slot(slot, val))),
            CoreTerm::Extract(wi, hi, lo, a) => CoreTerm::Extract(*wi, *hi, *lo, Box::new(a.subst_slot(slot, val))),
            CoreTerm::BvConcat(w1, w2, a, b) => CoreTerm::BvConcat(
                *w1,
                *w2,
                Box::new(a.subst_slot(slot, val)),
                Box::new(b.subst_slot(slot, val)),
            ),
            CoreTerm::CodeExpr(c) => CoreTerm::CodeExpr(c.subst_slot(slot, val)),
            CoreTerm::Run(a, b, c, x) => CoreTerm::Run(
                a.clone(),
                b.clone(),
                Box::new(c.subst_slot(slot, val)),
                x.as_ref().map(|v| Box::new(v.subst_slot(slot, val))),
            ),
            CoreTerm::Cost(a, b, c) => CoreTerm::Cost(a.clone(), b.clone(), Box::new(c.subst_slot(slot, val))),
            _ => self.clone(),
        }
    }

    pub fn count_slot_uses(&self, slot: usize) -> usize {
        match self {
            CoreTerm::Slot(s) => usize::from(*s == slot),
            CoreTerm::Pi(a, b)
            | CoreTerm::Sig(a, b)
            | CoreTerm::Ex(a, b)
            | CoreTerm::Lam(a, b)
            | CoreTerm::And(a, b)
            | CoreTerm::Or(a, b)
            | CoreTerm::Iff(a, b)
            | CoreTerm::CmpProp(_, _, a, b)
            | CoreTerm::Pair(a, b)
            | CoreTerm::App(a, b)
            | CoreTerm::Absurd(a, b)
            | CoreTerm::Cong(a, b)
            | CoreTerm::Trans(a, b)
            | CoreTerm::BinOp(_, _, a, b)
            | CoreTerm::BvConcat(_, _, a, b) => a.count_slot_uses(slot) + b.count_slot_uses(slot),
            CoreTerm::Let(a, b, c)
            | CoreTerm::Eq(a, b, c)
            | CoreTerm::Ite(a, b, c)
            | CoreTerm::Eqb(a, b, c) => {
                a.count_slot_uses(slot) + b.count_slot_uses(slot) + c.count_slot_uses(slot)
            }
            CoreTerm::Eqv(a, b, c, d) => {
                a.count_slot_uses(slot)
                    + b.count_slot_uses(slot)
                    + c.count_slot_uses(slot)
                    + d.count_slot_uses(slot)
            }
            CoreTerm::Subst { ty, lhs, rhs, motive, eq, pf } => {
                ty.count_slot_uses(slot)
                    + lhs.count_slot_uses(slot)
                    + rhs.count_slot_uses(slot)
                    + motive.count_slot_uses(slot)
                    + eq.count_slot_uses(slot)
                    + pf.count_slot_uses(slot)
            }
            CoreTerm::Not(a)
            | CoreTerm::Succ(a)
            | CoreTerm::Ipos(a)
            | CoreTerm::Ineg(a)
            | CoreTerm::Fst(a)
            | CoreTerm::Snd(a)
            | CoreTerm::Inl(a)
            | CoreTerm::Inr(a)
            | CoreTerm::Dne(a)
            | CoreTerm::Sym(a)
            | CoreTerm::OracleProof(_, a)
            | CoreTerm::Bnot(_, a)
            | CoreTerm::Zext(_, _, a)
            | CoreTerm::Sext(_, _, a)
            | CoreTerm::Extract(_, _, _, a)
            | CoreTerm::Cost(_, _, a) => a.count_slot_uses(slot),
            CoreTerm::CodeExpr(c) => count_code_slot_uses(c, slot),
            CoreTerm::Run(_, _, c, x) => {
                c.count_slot_uses(slot) + x.as_ref().map_or(0, |v| v.count_slot_uses(slot))
            }
            _ => 0,
        }
    }

    pub fn is_simple_elidable_type(&self) -> bool {
        match self {
            CoreTerm::Bool
            | CoreTerm::Nat
            | CoreTerm::Int
            | CoreTerm::Bv(_)
            | CoreTerm::Prop
            | CoreTerm::Bot
            | CoreTerm::Top
            | CoreTerm::Ctx(_)
            | CoreTerm::Code(_, _) => true,
            CoreTerm::Sig(a, b) => !b.has_free_loc(0) && a.is_simple_elidable_type() && b.unshift(1, 0).is_simple_elidable_type(),
            _ => false,
        }
    }

    /// Canonical surface printing (Spec Sections 4.2, 4.3, 4.6).
    pub fn to_surface(&self) -> SurfaceTerm {
        match self {
            CoreTerm::Prop => SurfaceTerm::Prop,
            CoreTerm::Type(u) => SurfaceTerm::Type(*u),
            CoreTerm::Bot => SurfaceTerm::Bot,
            CoreTerm::Top => SurfaceTerm::Top,
            CoreTerm::Bool => SurfaceTerm::Bool,
            CoreTerm::Nat => SurfaceTerm::Std(StdSym::Nat),
            CoreTerm::Int => SurfaceTerm::Std(StdSym::Int),
            CoreTerm::Bv(w) => SurfaceTerm::BvType(*w),
            CoreTerm::Code(a, b) => SurfaceTerm::App(
                Box::new(SurfaceTerm::Std(StdSym::Code)),
                vec![a.to_core().to_surface(), b.to_core().to_surface()],
            ),
            CoreTerm::Loc(k) => SurfaceTerm::LocVar(*k),
            CoreTerm::Ctx(j) => SurfaceTerm::CtxVar(*j),
            CoreTerm::Slot(k) => SurfaceTerm::Slot(*k),
            CoreTerm::Lemma(k) => SurfaceTerm::Lemma(*k),
            CoreTerm::Hole(h) => SurfaceTerm::Hole(*h),
            CoreTerm::Pi(a, b) => {
                if !b.has_free_loc(0) {
                    SurfaceTerm::Arrow(Box::new(a.to_surface()), Box::new(b.unshift(1, 0).to_surface()))
                } else {
                    SurfaceTerm::Pi(Box::new(a.to_surface()), Box::new(b.to_surface()))
                }
            }
            CoreTerm::Sig(a, b) => {
                SurfaceTerm::Sig(Box::new(a.to_surface()), Box::new(b.to_surface()))
            }
            CoreTerm::Ex(a, b) => {
                SurfaceTerm::Ex(Box::new(a.to_surface()), Box::new(b.to_surface()))
            }
            CoreTerm::And(a, b) => SurfaceTerm::App(
                Box::new(SurfaceTerm::Std(StdSym::And)),
                vec![a.to_surface(), b.to_surface()],
            ),
            CoreTerm::Or(a, b) => SurfaceTerm::App(
                Box::new(SurfaceTerm::Std(StdSym::Or)),
                vec![a.to_surface(), b.to_surface()],
            ),
            CoreTerm::Not(a) => SurfaceTerm::App(
                Box::new(SurfaceTerm::Std(StdSym::Not)),
                vec![a.to_surface()],
            ),
            CoreTerm::Iff(a, b) => SurfaceTerm::App(
                Box::new(SurfaceTerm::Std(StdSym::Iff)),
                vec![a.to_surface(), b.to_surface()],
            ),
            CoreTerm::Eq(a, x, y) => {
                let ty_surf = if a.is_simple_elidable_type() && (x.is_synthesizing() || y.is_synthesizing()) {
                    SurfaceTerm::Wildcard
                } else {
                    a.to_surface()
                };
                SurfaceTerm::Eq(Box::new(ty_surf), Box::new(x.to_surface()), Box::new(y.to_surface()))
            }
            CoreTerm::Eqv(a, b, f, g) => {
                let elide = a.is_simple_elidable_type()
                    && b.is_simple_elidable_type()
                    && (f.is_synthesizing() || g.is_synthesizing());
                let a_surf = if elide { SurfaceTerm::Wildcard } else { a.to_surface() };
                let b_surf = if elide { SurfaceTerm::Wildcard } else { b.to_surface() };
                SurfaceTerm::App(
                    Box::new(SurfaceTerm::Std(StdSym::Eqv)),
                    vec![a_surf, b_surf, f.to_surface(), g.to_surface()],
                )
            }
            CoreTerm::CmpProp(op, _, a, b) => SurfaceTerm::App(
                Box::new(SurfaceTerm::Std(op.to_std_sym())),
                vec![a.to_surface(), b.to_surface()],
            ),
            CoreTerm::Unit => SurfaceTerm::Unit,
            CoreTerm::BoolLit(true) => SurfaceTerm::True,
            CoreTerm::BoolLit(false) => SurfaceTerm::False,
            CoreTerm::NatLit(n) => SurfaceTerm::NatLit(n.clone()),
            CoreTerm::IntLit(n) => SurfaceTerm::IntLit(n.clone()),
            CoreTerm::BvLit(w, v) => SurfaceTerm::BvLit(*w, v.clone()),
            CoreTerm::Succ(a) => {
                if let CoreTerm::NatLit(n) = a.as_ref() {
                    SurfaceTerm::NatLit(n + BigUint::from(1u32))
                } else {
                    SurfaceTerm::App(Box::new(SurfaceTerm::Std(StdSym::Succ)), vec![a.to_surface()])
                }
            }
            CoreTerm::Ipos(a) => {
                if let CoreTerm::NatLit(n) = a.as_ref() {
                    SurfaceTerm::IntLit(BigInt::from(n.clone()))
                } else {
                    SurfaceTerm::App(Box::new(SurfaceTerm::Std(StdSym::Ipos)), vec![a.to_surface()])
                }
            }
            CoreTerm::Ineg(a) => {
                if let CoreTerm::NatLit(n) = a.as_ref() {
                    let v = -(BigInt::from(n.clone()) + BigInt::from(1));
                    SurfaceTerm::IntLit(v)
                } else {
                    SurfaceTerm::App(Box::new(SurfaceTerm::Std(StdSym::Ineg)), vec![a.to_surface()])
                }
            }
            CoreTerm::Lam(a, b) => {
                SurfaceTerm::Lam(Box::new(a.to_surface()), Box::new(b.to_surface()))
            }
            CoreTerm::Let(t, d, b) => SurfaceTerm::Let(
                Box::new(t.to_surface()),
                Box::new(d.to_surface()),
                Box::new(b.to_surface()),
            ),
            CoreTerm::Pair(a, b) => {
                SurfaceTerm::Pair(Box::new(a.to_surface()), Box::new(b.to_surface()))
            }
            CoreTerm::Fst(a) => SurfaceTerm::Fst(Box::new(a.to_surface())),
            CoreTerm::Snd(a) => SurfaceTerm::Snd(Box::new(a.to_surface())),
            CoreTerm::Inl(a) => SurfaceTerm::Inl(Box::new(a.to_surface())),
            CoreTerm::Inr(a) => SurfaceTerm::Inr(Box::new(a.to_surface())),
            CoreTerm::Ite(c, t, e) => SurfaceTerm::Ite(
                Box::new(c.to_surface()),
                Box::new(t.to_surface()),
                Box::new(e.to_surface()),
            ),
            CoreTerm::App(_, _) => {
                // Flatten curried App chain into multi-arg surface App (f a1 a2 ...)
                let mut args = Vec::new();
                let mut cur = self;
                while let CoreTerm::App(f, a) = cur {
                    args.push(a.to_surface());
                    cur = f;
                }
                args.reverse();
                SurfaceTerm::App(Box::new(cur.to_surface()), args)
            }
            CoreTerm::Refl => SurfaceTerm::Refl,
            CoreTerm::Decide => SurfaceTerm::Decide,
            CoreTerm::Subst { motive, eq, pf, .. } => SurfaceTerm::Subst(
                Box::new(motive.to_surface()),
                Box::new(eq.to_surface()),
                Box::new(pf.to_surface()),
            ),
            CoreTerm::Absurd(t, p) => {
                SurfaceTerm::Absurd(Box::new(t.to_surface()), Box::new(p.to_surface()))
            }
            CoreTerm::Dne(p) => SurfaceTerm::Dne(Box::new(p.to_surface())),
            CoreTerm::Cong(f, e) => SurfaceTerm::App(
                Box::new(SurfaceTerm::Std(StdSym::Cong)),
                vec![f.to_surface(), e.to_surface()],
            ),
            CoreTerm::Sym(e) => SurfaceTerm::App(
                Box::new(SurfaceTerm::Std(StdSym::Sym)),
                vec![e.to_surface()],
            ),
            CoreTerm::Trans(e1, e2) => SurfaceTerm::App(
                Box::new(SurfaceTerm::Std(StdSym::Trans)),
                vec![e1.to_surface(), e2.to_surface()],
            ),
            CoreTerm::OracleProof(_, _) => SurfaceTerm::Wildcard,
            CoreTerm::BinOp(op, _, a, b) => SurfaceTerm::App(
                Box::new(SurfaceTerm::Std(op.to_std_sym())),
                vec![a.to_surface(), b.to_surface()],
            ),
            CoreTerm::Eqb(_, a, b) => SurfaceTerm::App(
                Box::new(SurfaceTerm::Std(StdSym::Eqb)),
                vec![a.to_surface(), b.to_surface()],
            ),
            CoreTerm::Bnot(_, a) => SurfaceTerm::App(
                Box::new(SurfaceTerm::Std(StdSym::Bnot)),
                vec![a.to_surface()],
            ),
            CoreTerm::Zext(_, wo, a) => SurfaceTerm::Zext(*wo, Box::new(a.to_surface())),
            CoreTerm::Sext(_, wo, a) => SurfaceTerm::Sext(*wo, Box::new(a.to_surface())),
            CoreTerm::Extract(_, hi, lo, a) => SurfaceTerm::Extract(
                BigUint::from(*hi),
                BigUint::from(*lo),
                Box::new(a.to_surface()),
            ),
            CoreTerm::BvConcat(_, _, a, b) => SurfaceTerm::App(
                Box::new(SurfaceTerm::Std(StdSym::Concat)),
                vec![a.to_surface(), b.to_surface()],
            ),
            CoreTerm::CodeExpr(c) => SurfaceTerm::Code(c.to_surface()),
            CoreTerm::Run(_, _, c, x) => {
                let mut args = vec![c.to_surface()];
                if let Some(arg) = x {
                    args.push(arg.to_surface());
                }
                SurfaceTerm::App(Box::new(SurfaceTerm::Std(StdSym::Run)), args)
            }
            CoreTerm::Cost(_, _, c) => SurfaceTerm::App(
                Box::new(SurfaceTerm::Std(StdSym::Cost)),
                vec![c.to_surface()],
            ),
        }
    }

    fn is_synthesizing(&self) -> bool {
        !matches!(
            self,
            CoreTerm::Pair(_, _)
                | CoreTerm::Inl(_)
                | CoreTerm::Inr(_)
                | CoreTerm::Refl
                | CoreTerm::Decide
                | CoreTerm::Dne(_)
                | CoreTerm::CodeExpr(_)
                | CoreTerm::Hole(_)
        )
    }
}

fn code_has_any_free_loc(c: &CoreCode, depth: usize) -> bool {
    match c {
        CoreCode::Var(_) | CoreCode::Const(_) => false,
        CoreCode::Let(a, b)
        | CoreCode::Concat(_, _, a, b)
        | CoreCode::Pair(a, b)
        | CoreCode::BinOp(_, _, a, b)
        | CoreCode::Eqb(_, a, b) => code_has_any_free_loc(a, depth) || code_has_any_free_loc(b, depth),
        CoreCode::Zext(_, _, e)
        | CoreCode::Sext(_, _, e)
        | CoreCode::Extract(_, _, _, e)
        | CoreCode::Bnot(_, e)
        | CoreCode::Fst(e)
        | CoreCode::Snd(e) => code_has_any_free_loc(e, depth),
        CoreCode::Ite(_, c, a, b) => {
            code_has_any_free_loc(c, depth)
                || code_has_any_free_loc(a, depth)
                || code_has_any_free_loc(b, depth)
        }
        CoreCode::App(_, _, f, e) => f.has_any_free_loc(depth) || code_has_any_free_loc(e, depth),
    }
}

fn count_code_slot_uses(c: &CoreCode, slot: usize) -> usize {
    match c {
        CoreCode::Var(_) | CoreCode::Const(_) => 0,
        CoreCode::Let(a, b)
        | CoreCode::Concat(_, _, a, b)
        | CoreCode::Pair(a, b)
        | CoreCode::BinOp(_, _, a, b)
        | CoreCode::Eqb(_, a, b) => count_code_slot_uses(a, slot) + count_code_slot_uses(b, slot),
        CoreCode::Zext(_, _, e)
        | CoreCode::Sext(_, _, e)
        | CoreCode::Extract(_, _, _, e)
        | CoreCode::Bnot(_, e)
        | CoreCode::Fst(e)
        | CoreCode::Snd(e) => count_code_slot_uses(e, slot),
        CoreCode::Ite(_, c, a, b) => {
            count_code_slot_uses(c, slot)
                + count_code_slot_uses(a, slot)
                + count_code_slot_uses(b, slot)
        }
        CoreCode::App(_, _, f, e) => f.count_slot_uses(slot) + count_code_slot_uses(e, slot),
    }
}
