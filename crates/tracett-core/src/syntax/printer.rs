//! Canonical token printer and grammar-valid `cap(expr, 64)` pruner for BAN.

use crate::ast::*;
use crate::vocab::{detokenize, Token};
use num_bigint::{BigInt, BigUint, Sign};
use num_traits::ToPrimitive;

pub fn emit_nat(n: &BigUint, out: &mut Vec<Token>) {
    if let Some(small) = n.to_u8() {
        if small <= 15 {
            out.push(Token::from_small_nat(small).unwrap());
            return;
        }
    }
    emit_angled_hex(n, out);
}

pub fn emit_angled_hex(n: &BigUint, out: &mut Vec<Token>) {
    out.push(Token::LAngle);
    let s = format!("{:X}", n);
    for b in s.bytes() {
        let d = if b.is_ascii_digit() { b - b'0' } else { b - b'A' + 10 };
        out.push(Token::from_hex_digit(d).unwrap());
    }
    out.push(Token::RAngle);
}

pub fn emit_signed(n: &BigInt, out: &mut Vec<Token>) {
    match n.sign() {
        Sign::Minus => {
            out.push(Token::LAngle);
            out.push(Token::Minus);
            let s = format!("{:X}", n.magnitude());
            for b in s.bytes() {
                let d = if b.is_ascii_digit() { b - b'0' } else { b - b'A' + 10 };
                out.push(Token::from_hex_digit(d).unwrap());
            }
            out.push(Token::RAngle);
        }
        _ => emit_nat(n.magnitude(), out),
    }
}

pub fn emit_bv_width(w: u32, out: &mut Vec<Token>) {
    match w {
        8 => out.push(Token::BV8),
        16 => out.push(Token::BV16),
        32 => out.push(Token::BV32),
        64 => out.push(Token::BV64),
        _ => emit_nat(&BigUint::from(w), out),
    }
}

pub fn emit_slot(idx: usize, out: &mut Vec<Token>) {
    if idx < 16 {
        out.push(Token::from_u8(Token::Slot0 as u8 + idx as u8).unwrap());
    } else {
        out.push(Token::SlotPlus);
        emit_angled_hex(&BigUint::from(idx), out);
    }
}

pub fn emit_ctx(idx: usize, out: &mut Vec<Token>) {
    if idx < 16 {
        out.push(Token::from_u8(Token::Ctx0 as u8 + idx as u8).unwrap());
    } else {
        out.push(Token::CtxPlus);
        emit_angled_hex(&BigUint::from(idx), out);
    }
}

pub fn emit_loc(idx: usize, out: &mut Vec<Token>) {
    if idx < 8 {
        out.push(Token::from_u8(Token::Loc0 as u8 + idx as u8).unwrap());
    } else {
        out.push(Token::LocPlus);
        emit_angled_hex(&BigUint::from(idx), out);
    }
}

pub fn emit_hole(idx: usize, out: &mut Vec<Token>) {
    if idx < 16 {
        out.push(Token::from_u8(Token::Hole0 as u8 + idx as u8).unwrap());
    } else {
        out.push(Token::HolePlus);
        emit_angled_hex(&BigUint::from(idx), out);
    }
}

pub fn emit_lemma(idx: usize, out: &mut Vec<Token>) {
    if idx < 16 {
        out.push(Token::from_u8(Token::Lem0 as u8 + idx as u8).unwrap());
    } else {
        out.push(Token::LemPlus);
        emit_angled_hex(&BigUint::from(idx), out);
    }
}

pub fn emit_slot_or_lemma(t: SlotOrLemma, out: &mut Vec<Token>) {
    match t {
        SlotOrLemma::Slot(i) => emit_slot(i, out),
        SlotOrLemma::Lemma(i) => emit_lemma(i, out),
    }
}

pub fn emit_scalar_lit(lit: &ScalarLit, out: &mut Vec<Token>) {
    match lit {
        ScalarLit::Bool(true) => out.push(Token::True),
        ScalarLit::Bool(false) => out.push(Token::False),
        ScalarLit::Nat(n) => emit_nat(n, out),
        ScalarLit::Int(n) => {
            out.push(Token::LParen);
            out.push(Token::IntLit);
            emit_signed(n, out);
            out.push(Token::RParen);
        }
        ScalarLit::Bv(w, v) => {
            out.push(Token::LParen);
            out.push(Token::Bv);
            emit_bv_width(*w, out);
            emit_nat(v, out);
            out.push(Token::RParen);
        }
    }
}

pub fn emit_code(c: &SurfaceCode, out: &mut Vec<Token>) {
    match c {
        SurfaceCode::Wildcard => out.push(Token::Underscore),
        SurfaceCode::Var(k) => {
            out.push(Token::LParen);
            out.push(Token::CVar);
            emit_nat(k, out);
            out.push(Token::RParen);
        }
        SurfaceCode::Const(lit) => {
            out.push(Token::LParen);
            out.push(Token::CConst);
            emit_scalar_lit(lit, out);
            out.push(Token::RParen);
        }
        SurfaceCode::Let(e1, e2) => {
            out.push(Token::LParen);
            out.push(Token::CLet);
            emit_code(e1, out);
            emit_code(e2, out);
            out.push(Token::RParen);
        }
        SurfaceCode::Op(tail) => {
            out.push(Token::LParen);
            out.push(Token::COp);
            match tail {
                CodeOpTail::Zext(w, e) => {
                    out.push(Token::Zext);
                    emit_bv_width(*w, out);
                    emit_code(e, out);
                }
                CodeOpTail::Sext(w, e) => {
                    out.push(Token::Sext);
                    emit_bv_width(*w, out);
                    emit_code(e, out);
                }
                CodeOpTail::Extract(hi, lo, e) => {
                    out.push(Token::Extract);
                    emit_nat(hi, out);
                    emit_nat(lo, out);
                    emit_code(e, out);
                }
                CodeOpTail::Op(op, args) => {
                    out.push(op.as_token());
                    for a in args {
                        emit_code(a, out);
                    }
                }
            }
            out.push(Token::RParen);
        }
        SurfaceCode::App(f, e) => {
            out.push(Token::LParen);
            out.push(Token::CApp);
            emit_term(f, out);
            emit_code(e, out);
            out.push(Token::RParen);
        }
    }
}

pub fn emit_term(t: &SurfaceTerm, out: &mut Vec<Token>) {
    match t {
        SurfaceTerm::Slot(i) => emit_slot(*i, out),
        SurfaceTerm::CtxVar(i) => emit_ctx(*i, out),
        SurfaceTerm::LocVar(i) => emit_loc(*i, out),
        SurfaceTerm::Hole(i) => emit_hole(*i, out),
        SurfaceTerm::Lemma(i) => emit_lemma(*i, out),
        SurfaceTerm::NatLit(n) => emit_nat(n, out),
        SurfaceTerm::BvType(8) => out.push(Token::BV8),
        SurfaceTerm::BvType(16) => out.push(Token::BV16),
        SurfaceTerm::BvType(32) => out.push(Token::BV32),
        SurfaceTerm::BvType(64) => out.push(Token::BV64),
        SurfaceTerm::BvType(w) => {
            out.push(Token::LParen);
            out.push(Token::BV);
            emit_nat(&BigUint::from(*w), out);
            out.push(Token::RParen);
        }
        SurfaceTerm::Std(s) => out.push(s.as_token()),
        SurfaceTerm::Prop => out.push(Token::Prop),
        SurfaceTerm::Bot => out.push(Token::Bot),
        SurfaceTerm::Top => out.push(Token::Top),
        SurfaceTerm::Unit => out.push(Token::Unit),
        SurfaceTerm::Bool => out.push(Token::Bool),
        SurfaceTerm::True => out.push(Token::True),
        SurfaceTerm::False => out.push(Token::False),
        SurfaceTerm::Refl => out.push(Token::Refl),
        SurfaceTerm::Decide => out.push(Token::Decide),
        SurfaceTerm::Wildcard => out.push(Token::Underscore),
        SurfaceTerm::Type(u) => {
            out.push(Token::LParen);
            out.push(Token::Type);
            out.push(Token::from_small_nat(*u).unwrap());
            out.push(Token::RParen);
        }
        SurfaceTerm::BvLit(w, v) => {
            out.push(Token::LParen);
            out.push(Token::Bv);
            emit_bv_width(*w, out);
            emit_nat(v, out);
            out.push(Token::RParen);
        }
        SurfaceTerm::Zext(w, x) => {
            out.push(Token::LParen);
            out.push(Token::Zext);
            emit_bv_width(*w, out);
            emit_term(x, out);
            out.push(Token::RParen);
        }
        SurfaceTerm::Sext(w, x) => {
            out.push(Token::LParen);
            out.push(Token::Sext);
            emit_bv_width(*w, out);
            emit_term(x, out);
            out.push(Token::RParen);
        }
        SurfaceTerm::Extract(hi, lo, x) => {
            out.push(Token::LParen);
            out.push(Token::Extract);
            emit_nat(hi, out);
            emit_nat(lo, out);
            emit_term(x, out);
            out.push(Token::RParen);
        }
        SurfaceTerm::IntLit(v) => {
            out.push(Token::LParen);
            out.push(Token::IntLit);
            emit_signed(v, out);
            out.push(Token::RParen);
        }
        SurfaceTerm::Nil(ty) => {
            out.push(Token::LParen);
            out.push(Token::Nil);
            emit_term(ty, out);
            out.push(Token::RParen);
        }
        SurfaceTerm::Lam(a, b) => {
            out.push(Token::LParen);
            out.push(Token::Lam);
            emit_term(a, out);
            emit_term(b, out);
            out.push(Token::RParen);
        }
        SurfaceTerm::Pi(a, b) => {
            out.push(Token::LParen);
            out.push(Token::Pi);
            emit_term(a, out);
            emit_term(b, out);
            out.push(Token::RParen);
        }
        SurfaceTerm::Arrow(a, b) => {
            out.push(Token::LParen);
            out.push(Token::Arrow);
            emit_term(a, out);
            emit_term(b, out);
            out.push(Token::RParen);
        }
        SurfaceTerm::Let(ty, def, body) => {
            out.push(Token::LParen);
            out.push(Token::Let);
            emit_term(ty, out);
            emit_term(def, out);
            emit_term(body, out);
            out.push(Token::RParen);
        }
        SurfaceTerm::Sig(a, b) => {
            out.push(Token::LParen);
            out.push(Token::Sig);
            emit_term(a, out);
            emit_term(b, out);
            out.push(Token::RParen);
        }
        SurfaceTerm::Ex(a, b) => {
            out.push(Token::LParen);
            out.push(Token::Ex);
            emit_term(a, out);
            emit_term(b, out);
            out.push(Token::RParen);
        }
        SurfaceTerm::Pair(a, b) => {
            out.push(Token::LParen);
            out.push(Token::Pair);
            emit_term(a, out);
            emit_term(b, out);
            out.push(Token::RParen);
        }
        SurfaceTerm::Fst(a) => {
            out.push(Token::LParen);
            out.push(Token::Fst);
            emit_term(a, out);
            out.push(Token::RParen);
        }
        SurfaceTerm::Snd(a) => {
            out.push(Token::LParen);
            out.push(Token::Snd);
            emit_term(a, out);
            out.push(Token::RParen);
        }
        SurfaceTerm::Inl(a) => {
            out.push(Token::LParen);
            out.push(Token::Inl);
            emit_term(a, out);
            out.push(Token::RParen);
        }
        SurfaceTerm::Inr(a) => {
            out.push(Token::LParen);
            out.push(Token::Inr);
            emit_term(a, out);
            out.push(Token::RParen);
        }
        SurfaceTerm::Ite(c, t, e) => {
            out.push(Token::LParen);
            out.push(Token::Ite);
            emit_term(c, out);
            emit_term(t, out);
            emit_term(e, out);
            out.push(Token::RParen);
        }
        SurfaceTerm::Eq(a, x, y) => {
            out.push(Token::LParen);
            out.push(Token::Eq);
            emit_term(a, out);
            emit_term(x, out);
            emit_term(y, out);
            out.push(Token::RParen);
        }
        SurfaceTerm::Subst(p, eq, pf) => {
            out.push(Token::LParen);
            out.push(Token::Subst);
            emit_term(p, out);
            emit_term(eq, out);
            emit_term(pf, out);
            out.push(Token::RParen);
        }
        SurfaceTerm::Absurd(ty, pf) => {
            out.push(Token::LParen);
            out.push(Token::Absurd);
            emit_term(ty, out);
            emit_term(pf, out);
            out.push(Token::RParen);
        }
        SurfaceTerm::Dne(pf) => {
            out.push(Token::LParen);
            out.push(Token::Dne);
            emit_term(pf, out);
            out.push(Token::RParen);
        }
        SurfaceTerm::Elim { motive, scrutinee, cases } => {
            out.push(Token::LParen);
            out.push(Token::Elim);
            emit_term(motive, out);
            emit_term(scrutinee, out);
            for c in cases {
                emit_term(c, out);
            }
            out.push(Token::RParen);
        }
        SurfaceTerm::Code(c) => emit_code(c, out),
        SurfaceTerm::App(f, args) => {
            out.push(Token::LParen);
            emit_term(f, out);
            for a in args {
                emit_term(a, out);
            }
            out.push(Token::RParen);
        }
    }
}

pub fn emit_cmd(cmd: &Cmd, out: &mut Vec<Token>) {
    match cmd {
        Cmd::Goal { hole, ty } => {
            out.push(Token::Goal);
            emit_hole(*hole, out);
            out.push(Token::Colon);
            emit_term(ty, out);
        }
        Cmd::Focus { hole } => {
            out.push(Token::Focus);
            emit_hole(*hole, out);
        }
        Cmd::Intro => out.push(Token::Intro),
        Cmd::Ind { ctx } => {
            out.push(Token::Ind);
            emit_ctx(*ctx, out);
        }
        Cmd::Rw { eq, occ } => {
            out.push(Token::Rw);
            emit_term(eq, out);
            if let Some(k) = occ {
                emit_nat(k, out);
            }
        }
        Cmd::Unfold { target, ctx } => {
            out.push(Token::Unfold);
            emit_slot_or_lemma(*target, out);
            if let Some(c) = ctx {
                emit_ctx(*c, out);
            }
        }
        Cmd::Step { slot, ty, rhs } => {
            out.push(Token::Step);
            emit_slot(*slot, out);
            out.push(Token::Colon);
            emit_term(ty, out);
            out.push(Token::Assign);
            emit_term(rhs, out);
        }
        Cmd::Try { hole, term } => {
            out.push(Token::Try);
            emit_hole(*hole, out);
            out.push(Token::Assign);
            emit_term(term, out);
        }
        Cmd::Eval { term, fuel } => {
            out.push(Token::Eval);
            emit_term(term, out);
            if let Some(f) = fuel {
                emit_nat(f, out);
            }
        }
        Cmd::Call(tail) => {
            out.push(Token::Call);
            match tail {
                CallTail::SolveHole { hole, oracle } => {
                    emit_hole(*hole, out);
                    out.push(Token::Assign);
                    out.push(oracle.as_token());
                }
                CallTail::Bind { target, oracle, arg } => {
                    emit_slot_or_lemma(*target, out);
                    out.push(Token::Assign);
                    out.push(oracle.as_token());
                    emit_term(arg, out);
                }
                CallTail::Discard { oracle, arg } => {
                    out.push(Token::Underscore);
                    out.push(Token::Assign);
                    out.push(oracle.as_token());
                    emit_term(arg, out);
                }
            }
        }
        Cmd::Learn { lemma, ty, def } => {
            out.push(Token::Learn);
            emit_lemma(*lemma, out);
            out.push(Token::Colon);
            emit_term(ty, out);
            out.push(Token::Assign);
            emit_term(def, out);
        }
        Cmd::Back(target) => {
            out.push(Token::Back);
            match target {
                HoleOrSlot::Hole(h) => emit_hole(*h, out),
                HoleOrSlot::Slot(s) => emit_slot(*s, out),
            }
        }
        Cmd::Qed => out.push(Token::Qed),
    }
}

pub fn emit_wit_list(wit: &[WitItem], out: &mut Vec<Token>) {
    if wit.is_empty() {
        return;
    }
    out.push(Token::Wit);
    out.push(Token::LBrack);
    for item in wit {
        match item.var {
            WitVar::Ctx(c) => emit_ctx(c, out),
            WitVar::Loc(l) => emit_loc(l, out),
        }
        out.push(Token::Assign);
        emit_term(&item.val, out);
        out.push(Token::Semi);
    }
    out.push(Token::RBrack);
}

pub fn emit_reply(reply: &Reply, out: &mut Vec<Token>) {
    match reply {
        Reply::Ok(goals) => {
            out.push(Token::Ok);
            if !goals.is_empty() {
                out.push(Token::LBrack);
                for g in goals {
                    out.push(Token::LBrack);
                    for (c, ty) in &g.ctx_delta {
                        emit_ctx(*c, out);
                        out.push(Token::Colon);
                        emit_term(ty, out);
                        out.push(Token::Semi);
                    }
                    out.push(Token::RBrack);
                    emit_hole(g.hole, out);
                    out.push(Token::Colon);
                    emit_term(&g.goal, out);
                    out.push(Token::Semi);
                }
                out.push(Token::RBrack);
            }
        }
        Reply::Res(t) => {
            out.push(Token::Res);
            emit_term(t, out);
        }
        Reply::Fail { err, wit } => {
            out.push(Token::Fail);
            out.push(err.as_token());
            emit_wit_list(wit, out);
        }
        Reply::Ban { body, err, wit } => {
            out.push(Token::Ban);
            match body {
                BanBody::Hole { hole, rhs } => {
                    emit_hole(*hole, out);
                    out.push(Token::Assign);
                    match rhs {
                        BanRhs::Term(t) => emit_term(t, out),
                        BanRhs::Intro => out.push(Token::Intro),
                        BanRhs::Ind(c) => {
                            out.push(Token::Ind);
                            emit_ctx(*c, out);
                        }
                        BanRhs::Rw(eq, occ) => {
                            out.push(Token::Rw);
                            emit_term(eq, out);
                            if let Some(k) = occ {
                                emit_nat(k, out);
                            }
                        }
                        BanRhs::Unfold(target, ctx) => {
                            out.push(Token::Unfold);
                            emit_slot_or_lemma(*target, out);
                            if let Some(c) = ctx {
                                emit_ctx(*c, out);
                            }
                        }
                    }
                }
                BanBody::Slot { slot, ty, rhs } => {
                    emit_slot(*slot, out);
                    out.push(Token::Colon);
                    emit_term(ty, out);
                    out.push(Token::Assign);
                    emit_term(rhs, out);
                }
            }
            if let Some(e) = err {
                out.push(Token::Fail);
                out.push(e.as_token());
            }
            emit_wit_list(wit, out);
        }
    }
}

pub fn term_tokens(t: &SurfaceTerm) -> Vec<Token> {
    let mut out = Vec::new();
    emit_term(t, &mut out);
    out
}

pub fn term_to_string(t: &SurfaceTerm) -> String {
    detokenize(&term_tokens(t))
}

pub fn reply_tokens(r: &Reply) -> Vec<Token> {
    let mut out = Vec::new();
    emit_reply(r, &mut out);
    out
}

pub fn reply_to_string(r: &Reply) -> String {
    detokenize(&reply_tokens(r))
}

pub fn cmd_tokens(c: &Cmd) -> Vec<Token> {
    let mut out = Vec::new();
    emit_cmd(c, &mut out);
    out
}

pub fn cmd_to_string(c: &Cmd) -> String {
    detokenize(&cmd_tokens(c))
}

/// Grammar-valid `cap(expr, budget)` pruner for `BAN` (Spec Section 4.4).
/// Replaces deepest compound subtrees and any oversized leaf Term/CodeArg with `_`
/// until printed token count <= `budget` (default 64), guaranteeing 100% LL(2) validity.
pub fn cap_term(term: &SurfaceTerm, budget: usize) -> SurfaceTerm {
    let mut cur = term.clone();
    if term_tokens(&cur).len() <= budget {
        return cur;
    }

    // First, replace any single oversized leaf (> budget) inside the tree
    prune_oversized_leaves_term(&mut cur, budget);
    if term_tokens(&cur).len() <= budget {
        return cur;
    }

    // Iteratively prune the deepest non-wildcard subtree that reduces token count (> 1 token)
    loop {
        if term_tokens(&cur).len() <= budget {
            return cur;
        }
        let mut best: Option<(usize, Vec<usize>)> = None;
        find_deepest_prunable_term(&cur, 0, &mut Vec::new(), &mut best);
        match best {
            Some((depth, path)) if depth > 0 => {
                apply_prune_term(&mut cur, &path);
            }
            _ => {
                // Even root with all children pruned exceeds budget -> prune root to `_`
                return SurfaceTerm::Wildcard;
            }
        }
    }
}

fn code_tokens_len(c: &SurfaceCode) -> usize {
    let mut out = Vec::new();
    emit_code(c, &mut out);
    out.len()
}

fn prune_oversized_leaves_term(t: &mut SurfaceTerm, budget: usize) {
    if term_tokens(t).len() <= budget {
        return;
    }
    let has_children = match t {
        SurfaceTerm::Zext(_, x)
        | SurfaceTerm::Sext(_, x)
        | SurfaceTerm::Extract(_, _, x)
        | SurfaceTerm::Nil(x)
        | SurfaceTerm::Fst(x)
        | SurfaceTerm::Snd(x)
        | SurfaceTerm::Inl(x)
        | SurfaceTerm::Inr(x)
        | SurfaceTerm::Dne(x) => {
            prune_oversized_leaves_term(x, budget);
            true
        }
        SurfaceTerm::Lam(a, b)
        | SurfaceTerm::Pi(a, b)
        | SurfaceTerm::Arrow(a, b)
        | SurfaceTerm::Sig(a, b)
        | SurfaceTerm::Ex(a, b)
        | SurfaceTerm::Pair(a, b)
        | SurfaceTerm::Absurd(a, b) => {
            prune_oversized_leaves_term(a, budget);
            prune_oversized_leaves_term(b, budget);
            true
        }
        SurfaceTerm::Let(a, b, c)
        | SurfaceTerm::Ite(a, b, c)
        | SurfaceTerm::Eq(a, b, c)
        | SurfaceTerm::Subst(a, b, c) => {
            prune_oversized_leaves_term(a, budget);
            prune_oversized_leaves_term(b, budget);
            prune_oversized_leaves_term(c, budget);
            true
        }
        SurfaceTerm::Elim { motive, scrutinee, cases } => {
            prune_oversized_leaves_term(motive, budget);
            prune_oversized_leaves_term(scrutinee, budget);
            for c in cases {
                prune_oversized_leaves_term(c, budget);
            }
            true
        }
        SurfaceTerm::App(f, args) => {
            prune_oversized_leaves_term(f, budget);
            for a in args {
                prune_oversized_leaves_term(a, budget);
            }
            true
        }
        SurfaceTerm::Code(c) => {
            prune_oversized_leaves_code(c, budget);
            true
        }
        _ => false,
    };
    if !has_children && term_tokens(t).len() > budget {
        *t = SurfaceTerm::Wildcard;
    }
}

fn prune_oversized_leaves_code(c: &mut SurfaceCode, budget: usize) {
    if code_tokens_len(c) <= budget {
        return;
    }
    let has_children = match c {
        SurfaceCode::Let(e1, e2) => {
            prune_oversized_leaves_code(e1, budget);
            prune_oversized_leaves_code(e2, budget);
            true
        }
        SurfaceCode::Op(tail) => {
            match tail {
                CodeOpTail::Zext(_, e)
                | CodeOpTail::Sext(_, e)
                | CodeOpTail::Extract(_, _, e) => prune_oversized_leaves_code(e, budget),
                CodeOpTail::Op(_, args) => {
                    for a in args {
                        prune_oversized_leaves_code(a, budget);
                    }
                }
            }
            true
        }
        SurfaceCode::App(f, e) => {
            prune_oversized_leaves_term(f, budget);
            prune_oversized_leaves_code(e, budget);
            true
        }
        _ => false,
    };
    if !has_children && code_tokens_len(c) > budget {
        *c = SurfaceCode::Wildcard;
    }
}

fn find_deepest_prunable_term(
    t: &SurfaceTerm,
    depth: usize,
    path: &mut Vec<usize>,
    best: &mut Option<(usize, Vec<usize>)>,
) {
    if matches!(t, SurfaceTerm::Wildcard) {
        return;
    }
    if term_tokens(t).len() > 1 {
        if best.as_ref().map_or(true, |(d, _)| depth >= *d) {
            *best = Some((depth, path.clone()));
        }
    }
    match t {
        SurfaceTerm::Zext(_, x)
        | SurfaceTerm::Sext(_, x)
        | SurfaceTerm::Extract(_, _, x)
        | SurfaceTerm::Nil(x)
        | SurfaceTerm::Fst(x)
        | SurfaceTerm::Snd(x)
        | SurfaceTerm::Inl(x)
        | SurfaceTerm::Inr(x)
        | SurfaceTerm::Dne(x) => {
            path.push(0);
            find_deepest_prunable_term(x, depth + 1, path, best);
            path.pop();
        }
        SurfaceTerm::Lam(a, b)
        | SurfaceTerm::Pi(a, b)
        | SurfaceTerm::Arrow(a, b)
        | SurfaceTerm::Sig(a, b)
        | SurfaceTerm::Ex(a, b)
        | SurfaceTerm::Pair(a, b)
        | SurfaceTerm::Absurd(a, b) => {
            path.push(0);
            find_deepest_prunable_term(a, depth + 1, path, best);
            path.pop();
            path.push(1);
            find_deepest_prunable_term(b, depth + 1, path, best);
            path.pop();
        }
        SurfaceTerm::Let(a, b, c)
        | SurfaceTerm::Ite(a, b, c)
        | SurfaceTerm::Eq(a, b, c)
        | SurfaceTerm::Subst(a, b, c) => {
            path.push(0);
            find_deepest_prunable_term(a, depth + 1, path, best);
            path.pop();
            path.push(1);
            find_deepest_prunable_term(b, depth + 1, path, best);
            path.pop();
            path.push(2);
            find_deepest_prunable_term(c, depth + 1, path, best);
            path.pop();
        }
        SurfaceTerm::Elim { motive, scrutinee, cases } => {
            path.push(0);
            find_deepest_prunable_term(motive, depth + 1, path, best);
            path.pop();
            path.push(1);
            find_deepest_prunable_term(scrutinee, depth + 1, path, best);
            path.pop();
            for (i, c) in cases.iter().enumerate() {
                path.push(2 + i);
                find_deepest_prunable_term(c, depth + 1, path, best);
                path.pop();
            }
        }
        SurfaceTerm::App(f, args) => {
            path.push(0);
            find_deepest_prunable_term(f, depth + 1, path, best);
            path.pop();
            for (i, a) in args.iter().enumerate() {
                path.push(1 + i);
                find_deepest_prunable_term(a, depth + 1, path, best);
                path.pop();
            }
        }
        SurfaceTerm::Code(c) => {
            find_deepest_prunable_code(c, depth, path, best);
        }
        _ => {}
    }
}

fn find_deepest_prunable_code(
    c: &SurfaceCode,
    depth: usize,
    path: &mut Vec<usize>,
    best: &mut Option<(usize, Vec<usize>)>,
) {
    if matches!(c, SurfaceCode::Wildcard) {
        return;
    }
    if code_tokens_len(c) > 1 {
        if best.as_ref().map_or(true, |(d, _)| depth >= *d) {
            *best = Some((depth, path.clone()));
        }
    }
    match c {
        SurfaceCode::Let(e1, e2) => {
            path.push(0);
            find_deepest_prunable_code(e1, depth + 1, path, best);
            path.pop();
            path.push(1);
            find_deepest_prunable_code(e2, depth + 1, path, best);
            path.pop();
        }
        SurfaceCode::Op(tail) => match tail {
            CodeOpTail::Zext(_, e) | CodeOpTail::Sext(_, e) | CodeOpTail::Extract(_, _, e) => {
                path.push(0);
                find_deepest_prunable_code(e, depth + 1, path, best);
                path.pop();
            }
            CodeOpTail::Op(_, args) => {
                for (i, a) in args.iter().enumerate() {
                    path.push(i);
                    find_deepest_prunable_code(a, depth + 1, path, best);
                    path.pop();
                }
            }
        },
        SurfaceCode::App(f, e) => {
            path.push(0);
            find_deepest_prunable_term(f, depth + 1, path, best);
            path.pop();
            path.push(1);
            find_deepest_prunable_code(e, depth + 1, path, best);
            path.pop();
        }
        _ => {}
    }
}

fn apply_prune_term(t: &mut SurfaceTerm, path: &[usize]) {
    if path.is_empty() {
        *t = SurfaceTerm::Wildcard;
        return;
    }
    let idx = path[0];
    let rest = &path[1..];
    match t {
        SurfaceTerm::Zext(_, x)
        | SurfaceTerm::Sext(_, x)
        | SurfaceTerm::Extract(_, _, x)
        | SurfaceTerm::Nil(x)
        | SurfaceTerm::Fst(x)
        | SurfaceTerm::Snd(x)
        | SurfaceTerm::Inl(x)
        | SurfaceTerm::Inr(x)
        | SurfaceTerm::Dne(x) => apply_prune_term(x, rest),
        SurfaceTerm::Lam(a, b)
        | SurfaceTerm::Pi(a, b)
        | SurfaceTerm::Arrow(a, b)
        | SurfaceTerm::Sig(a, b)
        | SurfaceTerm::Ex(a, b)
        | SurfaceTerm::Pair(a, b)
        | SurfaceTerm::Absurd(a, b) => {
            if idx == 0 { apply_prune_term(a, rest) } else { apply_prune_term(b, rest) }
        }
        SurfaceTerm::Let(a, b, c)
        | SurfaceTerm::Ite(a, b, c)
        | SurfaceTerm::Eq(a, b, c)
        | SurfaceTerm::Subst(a, b, c) => match idx {
            0 => apply_prune_term(a, rest),
            1 => apply_prune_term(b, rest),
            _ => apply_prune_term(c, rest),
        },
        SurfaceTerm::Elim { motive, scrutinee, cases } => match idx {
            0 => apply_prune_term(motive, rest),
            1 => apply_prune_term(scrutinee, rest),
            k => apply_prune_term(&mut cases[k - 2], rest),
        },
        SurfaceTerm::App(f, args) => {
            if idx == 0 {
                apply_prune_term(f, rest);
            } else {
                apply_prune_term(&mut args[idx - 1], rest);
            }
        }
        SurfaceTerm::Code(c) => apply_prune_code(c, path),
        _ => *t = SurfaceTerm::Wildcard,
    }
}

fn apply_prune_code(c: &mut SurfaceCode, path: &[usize]) {
    if path.is_empty() {
        *c = SurfaceCode::Wildcard;
        return;
    }
    let idx = path[0];
    let rest = &path[1..];
    match c {
        SurfaceCode::Let(e1, e2) => {
            if idx == 0 { apply_prune_code(e1, rest) } else { apply_prune_code(e2, rest) }
        }
        SurfaceCode::Op(tail) => match tail {
            CodeOpTail::Zext(_, e) | CodeOpTail::Sext(_, e) | CodeOpTail::Extract(_, _, e) => {
                apply_prune_code(e, rest);
            }
            CodeOpTail::Op(_, args) => apply_prune_code(&mut args[idx], rest),
        },
        SurfaceCode::App(f, e) => {
            if idx == 0 { apply_prune_term(f, rest) } else { apply_prune_code(e, rest) }
        }
        _ => *c = SurfaceCode::Wildcard,
    }
}
