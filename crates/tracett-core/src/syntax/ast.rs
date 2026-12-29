//! Surface AST for TraceTT v11 commands, replies, terms, and CodeExprs.

use num_bigint::{BigInt, BigUint};

pub const MAX_BV_WIDTH: u32 = 4096;
pub const MAX_HEX_DIGITS: usize = 1024;
pub const MAX_FTYPE_ARITY: usize = 64;
pub const MAX_NBE_STEPS: usize = 50_000;
pub const DEFAULT_EVAL_FUEL: usize = 10_000;
pub const MAX_BIGINT_BITS: u64 = 8_192;
pub const MAX_RES_TOKENS: usize = 2_048;
pub const MAX_SMT_NODES: usize = 50_000;
pub const BAN_TOKEN_BUDGET: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ErrCode {
    Type,
    Unif,
    Term,
    Test,
    Conf,
    Fuel,
    Unsup,
}

impl ErrCode {
    pub fn as_token(self) -> crate::vocab::Token {
        use crate::vocab::Token;
        match self {
            ErrCode::Type => Token::EType,
            ErrCode::Unif => Token::EUnif,
            ErrCode::Term => Token::ETerm,
            ErrCode::Test => Token::ETest,
            ErrCode::Conf => Token::EConf,
            ErrCode::Fuel => Token::EFuel,
            ErrCode::Unsup => Token::EUnsup,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Oracle {
    Ring,
    Lia,
    Sat,
    Smt,
    Auto,
    Simp,
    Synth,
    Fuzz,
}

impl Oracle {
    pub fn is_proof_oracle(self) -> bool {
        matches!(
            self,
            Oracle::Ring | Oracle::Lia | Oracle::Sat | Oracle::Smt | Oracle::Auto
        )
    }

    pub fn as_token(self) -> crate::vocab::Token {
        use crate::vocab::Token;
        match self {
            Oracle::Ring => Token::ORing,
            Oracle::Lia => Token::OLia,
            Oracle::Sat => Token::OSat,
            Oracle::Smt => Token::OSmt,
            Oracle::Auto => Token::OAuto,
            Oracle::Simp => Token::OSimp,
            Oracle::Synth => Token::OSynth,
            Oracle::Fuzz => Token::OFuzz,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SlotOrLemma {
    Slot(usize),
    Lemma(usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HoleOrSlot {
    Hole(usize),
    Slot(usize),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CallTail {
    SolveHole { hole: usize, oracle: Oracle },
    Bind { target: SlotOrLemma, oracle: Oracle, arg: SurfaceTerm },
    Discard { oracle: Oracle, arg: SurfaceTerm },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Cmd {
    Goal { hole: usize, ty: SurfaceTerm },
    Focus { hole: usize },
    Intro,
    Ind { ctx: usize },
    Rw { eq: SurfaceTerm, occ: Option<BigUint> },
    Unfold { target: SlotOrLemma, ctx: Option<usize> },
    Step { slot: usize, ty: SurfaceTerm, rhs: SurfaceTerm },
    Try { hole: usize, term: SurfaceTerm },
    Eval { term: SurfaceTerm, fuel: Option<BigUint> },
    Call(CallTail),
    Learn { lemma: usize, ty: SurfaceTerm, def: SurfaceTerm },
    Back(HoleOrSlot),
    Qed,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GoalItem {
    pub ctx_delta: Vec<(usize, SurfaceTerm)>,
    pub hole: usize,
    pub goal: SurfaceTerm,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WitVar {
    Ctx(usize),
    Loc(usize),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WitItem {
    pub var: WitVar,
    pub val: SurfaceTerm,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BanRhs {
    Term(SurfaceTerm),
    Intro,
    Ind(usize),
    Rw(SurfaceTerm, Option<BigUint>),
    Unfold(SlotOrLemma, Option<usize>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BanBody {
    Hole { hole: usize, rhs: BanRhs },
    Slot { slot: usize, ty: SurfaceTerm, rhs: SurfaceTerm },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Reply {
    Ok(Vec<GoalItem>),
    Res(SurfaceTerm),
    Fail { err: ErrCode, wit: Vec<WitItem> },
    Ban { body: BanBody, err: Option<ErrCode>, wit: Vec<WitItem> },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StdSym {
    // Ops
    Add, Sub, Mul, Div, Mod,
    Ltb, Leb, SLtb, SLeb, Eqb,
    Band, Bor, Bxor, Bnot, Shl, Lshr, Ashr, Concat,
    // Logic
    And, Or, Not, Iff, Cong, Sym, Trans,
    // Numbers & orders
    Nat, Succ, Int, Ipos, Ineg, Lt, Le, SLt, SLe,
    // Lists
    List, Cons, Len, Get, Set, Map, Fold, Zip, Slice,
    // Code & State-Space
    Code, Run, Cost, StepRel, Reach, Inv, Eqv,
}

impl StdSym {
    pub fn as_token(self) -> crate::vocab::Token {
        use crate::vocab::Token;
        match self {
            StdSym::Add => Token::Add,
            StdSym::Sub => Token::Sub,
            StdSym::Mul => Token::Mul,
            StdSym::Div => Token::Div,
            StdSym::Mod => Token::Mod,
            StdSym::Ltb => Token::Ltb,
            StdSym::Leb => Token::Leb,
            StdSym::SLtb => Token::SLtb,
            StdSym::SLeb => Token::SLeb,
            StdSym::Eqb => Token::Eqb,
            StdSym::Band => Token::Band,
            StdSym::Bor => Token::Bor,
            StdSym::Bxor => Token::Bxor,
            StdSym::Bnot => Token::Bnot,
            StdSym::Shl => Token::Shl,
            StdSym::Lshr => Token::Lshr,
            StdSym::Ashr => Token::Ashr,
            StdSym::Concat => Token::Concat,
            StdSym::And => Token::And,
            StdSym::Or => Token::Or,
            StdSym::Not => Token::Not,
            StdSym::Iff => Token::Iff,
            StdSym::Cong => Token::Cong,
            StdSym::Sym => Token::Sym,
            StdSym::Trans => Token::Trans,
            StdSym::Nat => Token::Nat,
            StdSym::Succ => Token::Succ,
            StdSym::Int => Token::Int,
            StdSym::Ipos => Token::Ipos,
            StdSym::Ineg => Token::Ineg,
            StdSym::Lt => Token::Lt,
            StdSym::Le => Token::Le,
            StdSym::SLt => Token::SLt,
            StdSym::SLe => Token::SLe,
            StdSym::List => Token::List,
            StdSym::Cons => Token::Cons,
            StdSym::Len => Token::Len,
            StdSym::Get => Token::Get,
            StdSym::Set => Token::Set,
            StdSym::Map => Token::Map,
            StdSym::Fold => Token::Fold,
            StdSym::Zip => Token::Zip,
            StdSym::Slice => Token::Slice,
            StdSym::Code => Token::Code,
            StdSym::Run => Token::Run,
            StdSym::Cost => Token::Cost,
            StdSym::StepRel => Token::StepRel,
            StdSym::Reach => Token::Reach,
            StdSym::Inv => Token::Inv,
            StdSym::Eqv => Token::Eqv,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CodeOp {
    Add, Sub, Mul, Div, Mod,
    Ltb, Leb, SLtb, SLeb, Eqb,
    Band, Bor, Bxor, Bnot, Shl, Lshr, Ashr,
    Concat, Ite, Pair, Fst, Snd,
}

impl CodeOp {
    pub fn arity(self) -> usize {
        match self {
            CodeOp::Bnot | CodeOp::Fst | CodeOp::Snd => 1,
            CodeOp::Ite => 3,
            _ => 2,
        }
    }

    pub fn as_token(self) -> crate::vocab::Token {
        use crate::vocab::Token;
        match self {
            CodeOp::Add => Token::Add,
            CodeOp::Sub => Token::Sub,
            CodeOp::Mul => Token::Mul,
            CodeOp::Div => Token::Div,
            CodeOp::Mod => Token::Mod,
            CodeOp::Ltb => Token::Ltb,
            CodeOp::Leb => Token::Leb,
            CodeOp::SLtb => Token::SLtb,
            CodeOp::SLeb => Token::SLeb,
            CodeOp::Eqb => Token::Eqb,
            CodeOp::Band => Token::Band,
            CodeOp::Bor => Token::Bor,
            CodeOp::Bxor => Token::Bxor,
            CodeOp::Bnot => Token::Bnot,
            CodeOp::Shl => Token::Shl,
            CodeOp::Lshr => Token::Lshr,
            CodeOp::Ashr => Token::Ashr,
            CodeOp::Concat => Token::Concat,
            CodeOp::Ite => Token::Ite,
            CodeOp::Pair => Token::Pair,
            CodeOp::Fst => Token::Fst,
            CodeOp::Snd => Token::Snd,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScalarLit {
    Bool(bool),
    Nat(BigUint),
    Int(BigInt),
    Bv(u32, BigUint),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CodeOpTail {
    Zext(u32, Box<SurfaceCode>),
    Sext(u32, Box<SurfaceCode>),
    Extract(BigUint, BigUint, Box<SurfaceCode>),
    Op(CodeOp, Vec<SurfaceCode>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SurfaceCode {
    Var(BigUint),
    Const(ScalarLit),
    Let(Box<SurfaceCode>, Box<SurfaceCode>),
    Op(CodeOpTail),
    App(Box<SurfaceTerm>, Box<SurfaceCode>),
    Wildcard, // valid strictly inside kernel-printed BAN
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SurfaceTerm {
    // Atoms
    Slot(usize),
    CtxVar(usize),
    LocVar(usize),
    Hole(usize),
    Lemma(usize),
    NatLit(BigUint),
    BvType(u32), // canonical: 8/16/32/64 print as BV8/16/32/64, others as (BV w)
    Std(StdSym),
    Prop,
    Bot,
    Top,
    Unit,
    Bool,
    True,
    False,
    Refl,
    Decide,
    Wildcard,

    // Parenthesized special forms
    Type(u8),
    BvLit(u32, BigUint),
    Zext(u32, Box<SurfaceTerm>),
    Sext(u32, Box<SurfaceTerm>),
    Extract(BigUint, BigUint, Box<SurfaceTerm>),
    IntLit(BigInt),
    Nil(Box<SurfaceTerm>),
    Lam(Box<SurfaceTerm>, Box<SurfaceTerm>),
    Pi(Box<SurfaceTerm>, Box<SurfaceTerm>),
    Arrow(Box<SurfaceTerm>, Box<SurfaceTerm>),
    Let(Box<SurfaceTerm>, Box<SurfaceTerm>, Box<SurfaceTerm>),
    Sig(Box<SurfaceTerm>, Box<SurfaceTerm>),
    Ex(Box<SurfaceTerm>, Box<SurfaceTerm>),
    Pair(Box<SurfaceTerm>, Box<SurfaceTerm>),
    Fst(Box<SurfaceTerm>),
    Snd(Box<SurfaceTerm>),
    Inl(Box<SurfaceTerm>),
    Inr(Box<SurfaceTerm>),
    Ite(Box<SurfaceTerm>, Box<SurfaceTerm>, Box<SurfaceTerm>),
    Eq(Box<SurfaceTerm>, Box<SurfaceTerm>, Box<SurfaceTerm>),
    Subst(Box<SurfaceTerm>, Box<SurfaceTerm>, Box<SurfaceTerm>),
    Absurd(Box<SurfaceTerm>, Box<SurfaceTerm>),
    Dne(Box<SurfaceTerm>),
    Elim {
        motive: Box<SurfaceTerm>,
        scrutinee: Box<SurfaceTerm>,
        cases: Vec<SurfaceTerm>,
    },
    Code(SurfaceCode),
    App(Box<SurfaceTerm>, Vec<SurfaceTerm>),
}
