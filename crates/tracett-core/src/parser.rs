//! Strictly LL(2) parser for TraceTT v11 commands, replies, and terms.
//! Enforces all canonical literal, width, escape, and anti-DoS cap rules.

use crate::ast::*;
use crate::vocab::Token;
use num_bigint::{BigInt, BigUint, Sign};
use num_traits::ToPrimitive;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseError {
    pub err: ErrCode,
    pub pos: usize,
    pub msg: String,
}

impl ParseError {
    fn term(pos: usize, msg: impl Into<String>) -> Self {
        Self { err: ErrCode::Term, pos, msg: msg.into() }
    }
    fn unsup(pos: usize, msg: impl Into<String>) -> Self {
        Self { err: ErrCode::Unsup, pos, msg: msg.into() }
    }
}

pub struct Parser<'a> {
    tokens: &'a [Token],
    pos: usize,
    allow_ban_code_wildcard: bool,
}

impl<'a> Parser<'a> {
    pub fn new(tokens: &'a [Token]) -> Self {
        Self { tokens, pos: 0, allow_ban_code_wildcard: false }
    }

    pub fn new_ban_mode(tokens: &'a [Token]) -> Self {
        Self { tokens, pos: 0, allow_ban_code_wildcard: true }
    }

    #[inline]
    pub fn pos(&self) -> usize {
        self.pos
    }

    #[inline]
    fn peek(&self) -> Option<Token> {
        self.tokens.get(self.pos).copied()
    }

    #[inline]
    fn peek2(&self) -> Option<Token> {
        self.tokens.get(self.pos + 1).copied()
    }

    #[inline]
    fn bump(&mut self) -> Option<Token> {
        let t = self.peek()?;
        self.pos += 1;
        Some(t)
    }

    fn expect(&mut self, expected: Token) -> Result<(), ParseError> {
        match self.peek() {
            Some(t) if t == expected => {
                self.pos += 1;
                Ok(())
            }
            other => Err(ParseError::term(
                self.pos,
                format!("expected {:?}, got {:?}", expected, other),
            )),
        }
    }

    pub fn expect_eof(&self) -> Result<(), ParseError> {
        if self.pos == self.tokens.len() {
            Ok(())
        } else {
            Err(ParseError::term(
                self.pos,
                format!("trailing token {:?}", self.tokens[self.pos]),
            ))
        }
    }

    /// Parse a single command (optional trailing newline consumed if `consume_nl`).
    pub fn parse_cmd(&mut self) -> Result<Cmd, ParseError> {
        let tok = self.bump().ok_or_else(|| ParseError::term(self.pos, "empty command"))?;
        match tok {
            Token::Goal => {
                let hole = self.parse_hole()?;
                self.expect(Token::Colon)?;
                let ty = self.parse_term()?;
                Ok(Cmd::Goal { hole, ty })
            }
            Token::Focus => {
                let hole = self.parse_hole()?;
                Ok(Cmd::Focus { hole })
            }
            Token::Intro => Ok(Cmd::Intro),
            Token::Ind => {
                let ctx = self.parse_ctx_var()?;
                Ok(Cmd::Ind { ctx })
            }
            Token::Rw => {
                let eq = self.parse_term()?;
                let occ = if self.starts_pos_lit() {
                    Some(self.parse_pos_lit()?)
                } else {
                    None
                };
                Ok(Cmd::Rw { eq, occ })
            }
            Token::Unfold => {
                let target = self.parse_slot_or_lemma()?;
                let ctx = if self.starts_ctx_var() {
                    Some(self.parse_ctx_var()?)
                } else {
                    None
                };
                Ok(Cmd::Unfold { target, ctx })
            }
            Token::Step => {
                let slot = self.parse_slot()?;
                self.expect(Token::Colon)?;
                let ty = self.parse_term()?;
                self.expect(Token::Assign)?;
                let rhs = self.parse_term()?;
                Ok(Cmd::Step { slot, ty, rhs })
            }
            Token::Try => {
                let hole = self.parse_hole()?;
                self.expect(Token::Assign)?;
                let term = self.parse_term()?;
                Ok(Cmd::Try { hole, term })
            }
            Token::Eval => {
                let term = self.parse_term()?;
                let fuel = if self.starts_pos_lit() {
                    Some(self.parse_pos_lit()?)
                } else {
                    None
                };
                Ok(Cmd::Eval { term, fuel })
            }
            Token::Call => {
                let tail = self.parse_call_tail()?;
                Ok(Cmd::Call(tail))
            }
            Token::Learn => {
                let lemma = self.parse_lemma()?;
                self.expect(Token::Colon)?;
                let ty = self.parse_term()?;
                self.expect(Token::Assign)?;
                let def = self.parse_term()?;
                Ok(Cmd::Learn { lemma, ty, def })
            }
            Token::Back => {
                let target = self.parse_hole_or_slot()?;
                Ok(Cmd::Back(target))
            }
            Token::Qed => Ok(Cmd::Qed),
            _ => Err(ParseError::term(
                self.pos - 1,
                format!("unexpected command opcode {:?}", tok),
            )),
        }
    }

    fn parse_call_tail(&mut self) -> Result<CallTail, ParseError> {
        let p = self.peek().ok_or_else(|| ParseError::term(self.pos, "expected CallTail"))?;
        if self.starts_hole() {
            let hole = self.parse_hole()?;
            self.expect(Token::Assign)?;
            let oracle = self.parse_oracle()?;
            if !oracle.is_proof_oracle() {
                return Err(ParseError::term(
                    self.pos - 1,
                    "CALL ?h := requires ProofOracle",
                ));
            }
            Ok(CallTail::SolveHole { hole, oracle })
        } else if self.starts_slot() || self.starts_lemma() {
            let target = self.parse_slot_or_lemma()?;
            self.expect(Token::Assign)?;
            let oracle = self.parse_oracle()?;
            if oracle == Oracle::Fuzz {
                return Err(ParseError::term(
                    self.pos - 1,
                    "O_FUZZ cannot bind @k or Lk; use CALL _ := O_FUZZ",
                ));
            }
            let arg = self.parse_term()?;
            Ok(CallTail::Bind { target, oracle, arg })
        } else if p == Token::Underscore {
            self.bump();
            self.expect(Token::Assign)?;
            let oracle = self.parse_oracle()?;
            let arg = self.parse_term()?;
            Ok(CallTail::Discard { oracle, arg })
        } else {
            Err(ParseError::term(
                self.pos,
                format!("unexpected token {:?} in CallTail", p),
            ))
        }
    }

    pub fn parse_reply(&mut self) -> Result<Reply, ParseError> {
        let tok = self.bump().ok_or_else(|| ParseError::term(self.pos, "empty reply"))?;
        match tok {
            Token::Ok => {
                let mut goals = Vec::new();
                if self.peek() == Some(Token::LBrack) {
                    self.bump();
                    while self.peek() != Some(Token::RBrack) {
                        goals.push(self.parse_goal_item()?);
                    }
                    self.expect(Token::RBrack)?;
                    if goals.is_empty() {
                        return Err(ParseError::term(self.pos, "OK [ ] cannot be empty"));
                    }
                }
                Ok(Reply::Ok(goals))
            }
            Token::Res => {
                let t = self.parse_term()?;
                Ok(Reply::Res(t))
            }
            Token::Fail => {
                let err = self.parse_err_code()?;
                let wit = if self.peek() == Some(Token::Wit) {
                    self.bump();
                    self.parse_wit_list()?
                } else {
                    Vec::new()
                };
                Ok(Reply::Fail { err, wit })
            }
            Token::Ban => {
                let old_ban = self.allow_ban_code_wildcard;
                self.allow_ban_code_wildcard = true;
                let res = self.parse_ban_rest();
                self.allow_ban_code_wildcard = old_ban;
                res
            }
            _ => Err(ParseError::term(
                self.pos - 1,
                format!("unexpected reply token {:?}", tok),
            )),
        }
    }

    fn parse_ban_rest(&mut self) -> Result<Reply, ParseError> {
        let body = if self.starts_hole() {
            let hole = self.parse_hole()?;
            self.expect(Token::Assign)?;
            let rhs = match self.peek() {
                Some(Token::Intro) => {
                    self.bump();
                    BanRhs::Intro
                }
                Some(Token::Ind) => {
                    self.bump();
                    BanRhs::Ind(self.parse_ctx_var()?)
                }
                Some(Token::Rw) => {
                    self.bump();
                    let eq = self.parse_term()?;
                    let occ = if self.starts_pos_lit() {
                        Some(self.parse_pos_lit()?)
                    } else {
                        None
                    };
                    BanRhs::Rw(eq, occ)
                }
                Some(Token::Unfold) => {
                    self.bump();
                    let target = self.parse_slot_or_lemma()?;
                    let ctx = if self.starts_ctx_var() {
                        Some(self.parse_ctx_var()?)
                    } else {
                        None
                    };
                    BanRhs::Unfold(target, ctx)
                }
                _ => BanRhs::Term(self.parse_term()?),
            };
            BanBody::Hole { hole, rhs }
        } else if self.starts_slot() {
            let slot = self.parse_slot()?;
            self.expect(Token::Colon)?;
            let ty = self.parse_term()?;
            self.expect(Token::Assign)?;
            let rhs = self.parse_term()?;
            BanBody::Slot { slot, ty, rhs }
        } else {
            return Err(ParseError::term(self.pos, "expected Hole or Slot in BAN"));
        };

        let err = if self.peek() == Some(Token::Fail) {
            self.bump();
            Some(self.parse_err_code()?)
        } else {
            None
        };
        let wit = if self.peek() == Some(Token::Wit) {
            self.bump();
            self.parse_wit_list()?
        } else {
            Vec::new()
        };
        Ok(Reply::Ban { body, err, wit })
    }

    fn parse_goal_item(&mut self) -> Result<GoalItem, ParseError> {
        self.expect(Token::LBrack)?;
        let mut ctx_delta = Vec::new();
        while self.peek() != Some(Token::RBrack) {
            let c = self.parse_ctx_var()?;
            self.expect(Token::Colon)?;
            let ty = self.parse_term()?;
            self.expect(Token::Semi)?;
            ctx_delta.push((c, ty));
        }
        self.expect(Token::RBrack)?;
        let hole = self.parse_hole()?;
        self.expect(Token::Colon)?;
        let goal = self.parse_term()?;
        self.expect(Token::Semi)?;
        Ok(GoalItem { ctx_delta, hole, goal })
    }

    fn parse_wit_list(&mut self) -> Result<Vec<WitItem>, ParseError> {
        self.expect(Token::LBrack)?;
        let mut items = Vec::new();
        while self.peek() != Some(Token::RBrack) {
            let var = if self.starts_ctx_var() {
                WitVar::Ctx(self.parse_ctx_var()?)
            } else if self.starts_loc_var() {
                WitVar::Loc(self.parse_loc_var()?)
            } else {
                return Err(ParseError::term(self.pos, "expected $j or ^k in WitItem"));
            };
            self.expect(Token::Assign)?;
            let val = self.parse_term()?;
            self.expect(Token::Semi)?;
            items.push(WitItem { var, val });
        }
        self.expect(Token::RBrack)?;
        if items.is_empty() {
            return Err(ParseError::term(self.pos, "WitList cannot be empty"));
        }
        Ok(items)
    }

    fn parse_err_code(&mut self) -> Result<ErrCode, ParseError> {
        let tok = self.bump().ok_or_else(|| ParseError::term(self.pos, "expected ErrCode"))?;
        match tok {
            Token::EType => Ok(ErrCode::Type),
            Token::EUnif => Ok(ErrCode::Unif),
            Token::ETerm => Ok(ErrCode::Term),
            Token::ETest => Ok(ErrCode::Test),
            Token::EConf => Ok(ErrCode::Conf),
            Token::EFuel => Ok(ErrCode::Fuel),
            Token::EUnsup => Ok(ErrCode::Unsup),
            _ => Err(ParseError::term(self.pos - 1, format!("expected ErrCode, got {:?}", tok))),
        }
    }

    fn parse_oracle(&mut self) -> Result<Oracle, ParseError> {
        let tok = self.bump().ok_or_else(|| ParseError::term(self.pos, "expected Oracle"))?;
        match tok {
            Token::ORing => Ok(Oracle::Ring),
            Token::OLia => Ok(Oracle::Lia),
            Token::OSat => Ok(Oracle::Sat),
            Token::OSmt => Ok(Oracle::Smt),
            Token::OAuto => Ok(Oracle::Auto),
            Token::OSimp => Ok(Oracle::Simp),
            Token::OSynth => Ok(Oracle::Synth),
            Token::OFuzz => Ok(Oracle::Fuzz),
            _ => Err(ParseError::term(self.pos - 1, format!("expected Oracle, got {:?}", tok))),
        }
    }

    // --- Terms (LL(2)) ---

    pub fn parse_term(&mut self) -> Result<SurfaceTerm, ParseError> {
        let tok = self.peek().ok_or_else(|| ParseError::term(self.pos, "expected Term"))?;
        if tok == Token::LParen {
            return self.parse_paren_term();
        }
        self.parse_atom()
    }

    fn parse_paren_term(&mut self) -> Result<SurfaceTerm, ParseError> {
        self.expect(Token::LParen)?;
        let head = self.peek().ok_or_else(|| ParseError::term(self.pos, "unexpected EOF after '('"))?;
        let term = match head {
            Token::Type => {
                self.bump();
                let u = self.parse_small_nat()?;
                SurfaceTerm::Type(u)
            }
            Token::BV => {
                self.bump();
                let w = self.parse_nonstd_bv_width()?;
                SurfaceTerm::BvType(w)
            }
            Token::Bv => {
                self.bump();
                let w = self.parse_bv_width()?;
                let v = self.parse_nat_lit()?;
                SurfaceTerm::BvLit(w, v)
            }
            Token::Zext => {
                self.bump();
                let w = self.parse_bv_width()?;
                let x = self.parse_term()?;
                SurfaceTerm::Zext(w, Box::new(x))
            }
            Token::Sext => {
                self.bump();
                let w = self.parse_bv_width()?;
                let x = self.parse_term()?;
                SurfaceTerm::Sext(w, Box::new(x))
            }
            Token::Extract => {
                self.bump();
                let hi = self.parse_nat_lit()?;
                let lo = self.parse_nat_lit()?;
                let x = self.parse_term()?;
                SurfaceTerm::Extract(hi, lo, Box::new(x))
            }
            Token::IntLit => {
                self.bump();
                let v = self.parse_signed_lit()?;
                SurfaceTerm::IntLit(v)
            }
            Token::Nil => {
                self.bump();
                let ty = self.parse_term()?;
                SurfaceTerm::Nil(Box::new(ty))
            }
            Token::Lam => {
                self.bump();
                let a = self.parse_term()?;
                let b = self.parse_term()?;
                SurfaceTerm::Lam(Box::new(a), Box::new(b))
            }
            Token::Pi => {
                self.bump();
                let a = self.parse_term()?;
                let b = self.parse_term()?;
                SurfaceTerm::Pi(Box::new(a), Box::new(b))
            }
            Token::Arrow => {
                self.bump();
                let a = self.parse_term()?;
                let b = self.parse_term()?;
                SurfaceTerm::Arrow(Box::new(a), Box::new(b))
            }
            Token::Let => {
                self.bump();
                let ty = self.parse_term()?;
                let def = self.parse_term()?;
                let body = self.parse_term()?;
                SurfaceTerm::Let(Box::new(ty), Box::new(def), Box::new(body))
            }
            Token::Sig => {
                self.bump();
                let a = self.parse_term()?;
                let b = self.parse_term()?;
                SurfaceTerm::Sig(Box::new(a), Box::new(b))
            }
            Token::Ex => {
                self.bump();
                let a = self.parse_term()?;
                let b = self.parse_term()?;
                SurfaceTerm::Ex(Box::new(a), Box::new(b))
            }
            Token::Pair => {
                self.bump();
                let a = self.parse_term()?;
                let b = self.parse_term()?;
                SurfaceTerm::Pair(Box::new(a), Box::new(b))
            }
            Token::Fst => {
                self.bump();
                let a = self.parse_term()?;
                SurfaceTerm::Fst(Box::new(a))
            }
            Token::Snd => {
                self.bump();
                let a = self.parse_term()?;
                SurfaceTerm::Snd(Box::new(a))
            }
            Token::Inl => {
                self.bump();
                let a = self.parse_term()?;
                SurfaceTerm::Inl(Box::new(a))
            }
            Token::Inr => {
                self.bump();
                let a = self.parse_term()?;
                SurfaceTerm::Inr(Box::new(a))
            }
            Token::Ite => {
                self.bump();
                let c = self.parse_term()?;
                let t = self.parse_term()?;
                let e = self.parse_term()?;
                SurfaceTerm::Ite(Box::new(c), Box::new(t), Box::new(e))
            }
            Token::Eq => {
                self.bump();
                let a = self.parse_term()?;
                let x = self.parse_term()?;
                let y = self.parse_term()?;
                SurfaceTerm::Eq(Box::new(a), Box::new(x), Box::new(y))
            }
            Token::Subst => {
                self.bump();
                let p = self.parse_term()?;
                let eq = self.parse_term()?;
                let pf = self.parse_term()?;
                SurfaceTerm::Subst(Box::new(p), Box::new(eq), Box::new(pf))
            }
            Token::Absurd => {
                self.bump();
                let ty = self.parse_term()?;
                let pf = self.parse_term()?;
                SurfaceTerm::Absurd(Box::new(ty), Box::new(pf))
            }
            Token::Dne => {
                self.bump();
                let pf = self.parse_term()?;
                SurfaceTerm::Dne(Box::new(pf))
            }
            Token::Elim => {
                self.bump();
                let motive = self.parse_term()?;
                let scrutinee = self.parse_term()?;
                let mut cases = Vec::new();
                while self.peek() != Some(Token::RParen) {
                    cases.push(self.parse_term()?);
                }
                if cases.is_empty() {
                    return Err(ParseError::term(self.pos, "elim requires at least 1 case"));
                }
                SurfaceTerm::Elim {
                    motive: Box::new(motive),
                    scrutinee: Box::new(scrutinee),
                    cases,
                }
            }
            Token::CVar | Token::CConst | Token::CLet | Token::COp | Token::CApp => {
                let code = self.parse_code_inner()?;
                SurfaceTerm::Code(code)
            }
            _ => {
                let func = self.parse_term()?;
                let mut args = Vec::new();
                while self.peek() != Some(Token::RParen) {
                    args.push(self.parse_term()?);
                }
                if args.is_empty() {
                    return Err(ParseError::term(self.pos, "application requires >= 1 argument"));
                }
                SurfaceTerm::App(Box::new(func), args)
            }
        };
        self.expect(Token::RParen)?;
        Ok(term)
    }

    fn parse_code_arg(&mut self) -> Result<SurfaceCode, ParseError> {
        if self.peek() == Some(Token::Underscore) {
            if self.allow_ban_code_wildcard {
                self.bump();
                return Ok(SurfaceCode::Wildcard);
            } else {
                return Err(ParseError::term(
                    self.pos,
                    "'_' as CodeArg is valid strictly inside BAN",
                ));
            }
        }
        self.expect(Token::LParen)?;
        let c = self.parse_code_inner()?;
        self.expect(Token::RParen)?;
        Ok(c)
    }

    fn parse_code_inner(&mut self) -> Result<SurfaceCode, ParseError> {
        let head = self.bump().ok_or_else(|| ParseError::term(self.pos, "expected CodeExpr head"))?;
        match head {
            Token::CVar => {
                let idx = self.parse_nat_lit()?;
                Ok(SurfaceCode::Var(idx))
            }
            Token::CConst => {
                let lit = self.parse_scalar_lit()?;
                Ok(SurfaceCode::Const(lit))
            }
            Token::CLet => {
                let e1 = self.parse_code_arg()?;
                let e2 = self.parse_code_arg()?;
                Ok(SurfaceCode::Let(Box::new(e1), Box::new(e2)))
            }
            Token::COp => {
                let op_tok = self.bump().ok_or_else(|| ParseError::term(self.pos, "expected CodeOp"))?;
                let tail = match op_tok {
                    Token::Zext => {
                        let w = self.parse_bv_width()?;
                        let e = self.parse_code_arg()?;
                        CodeOpTail::Zext(w, Box::new(e))
                    }
                    Token::Sext => {
                        let w = self.parse_bv_width()?;
                        let e = self.parse_code_arg()?;
                        CodeOpTail::Sext(w, Box::new(e))
                    }
                    Token::Extract => {
                        let hi = self.parse_nat_lit()?;
                        let lo = self.parse_nat_lit()?;
                        let e = self.parse_code_arg()?;
                        CodeOpTail::Extract(hi, lo, Box::new(e))
                    }
                    _ => {
                        let op = token_to_code_op(op_tok).ok_or_else(|| {
                            ParseError::term(self.pos - 1, format!("invalid CodeOp {:?}", op_tok))
                        })?;
                        let mut args = Vec::new();
                        while self.peek() != Some(Token::RParen) {
                            args.push(self.parse_code_arg()?);
                        }
                        if args.is_empty() {
                            return Err(ParseError::term(self.pos, "c_op requires >= 1 CodeArg"));
                        }
                        CodeOpTail::Op(op, args)
                    }
                };
                Ok(SurfaceCode::Op(tail))
            }
            Token::CApp => {
                let f = self.parse_term()?;
                let e = self.parse_code_arg()?;
                Ok(SurfaceCode::App(Box::new(f), Box::new(e)))
            }
            _ => Err(ParseError::term(
                self.pos - 1,
                format!("expected CodeExpr constructor, got {:?}", head),
            )),
        }
    }

    fn parse_scalar_lit(&mut self) -> Result<ScalarLit, ParseError> {
        match self.peek() {
            Some(Token::True) => {
                self.bump();
                Ok(ScalarLit::Bool(true))
            }
            Some(Token::False) => {
                self.bump();
                Ok(ScalarLit::Bool(false))
            }
            Some(Token::LParen) => {
                self.bump();
                let res = match self.bump() {
                    Some(Token::IntLit) => ScalarLit::Int(self.parse_signed_lit()?),
                    Some(Token::Bv) => {
                        let w = self.parse_bv_width()?;
                        let v = self.parse_nat_lit()?;
                        ScalarLit::Bv(w, v)
                    }
                    other => {
                        return Err(ParseError::term(
                            self.pos,
                            format!("expected int or bv in ScalarLit, got {:?}", other),
                        ));
                    }
                };
                self.expect(Token::RParen)?;
                Ok(res)
            }
            _ => Ok(ScalarLit::Nat(self.parse_nat_lit()?)),
        }
    }

    fn parse_atom(&mut self) -> Result<SurfaceTerm, ParseError> {
        let tok = self.peek().ok_or_else(|| ParseError::term(self.pos, "expected Atom"))?;
        if self.starts_slot() {
            return Ok(SurfaceTerm::Slot(self.parse_slot()?));
        }
        if self.starts_ctx_var() {
            return Ok(SurfaceTerm::CtxVar(self.parse_ctx_var()?));
        }
        if self.starts_loc_var() {
            return Ok(SurfaceTerm::LocVar(self.parse_loc_var()?));
        }
        if self.starts_hole() {
            return Ok(SurfaceTerm::Hole(self.parse_hole()?));
        }
        if self.starts_lemma() {
            return Ok(SurfaceTerm::Lemma(self.parse_lemma()?));
        }
        if tok.small_nat().is_some() || tok == Token::LAngle {
            return Ok(SurfaceTerm::NatLit(self.parse_nat_lit()?));
        }
        self.bump();
        match tok {
            Token::BV8 => Ok(SurfaceTerm::BvType(8)),
            Token::BV16 => Ok(SurfaceTerm::BvType(16)),
            Token::BV32 => Ok(SurfaceTerm::BvType(32)),
            Token::BV64 => Ok(SurfaceTerm::BvType(64)),
            Token::Prop => Ok(SurfaceTerm::Prop),
            Token::Bot => Ok(SurfaceTerm::Bot),
            Token::Top => Ok(SurfaceTerm::Top),
            Token::Unit => Ok(SurfaceTerm::Unit),
            Token::Bool => Ok(SurfaceTerm::Bool),
            Token::True => Ok(SurfaceTerm::True),
            Token::False => Ok(SurfaceTerm::False),
            Token::Refl => Ok(SurfaceTerm::Refl),
            Token::Decide => Ok(SurfaceTerm::Decide),
            Token::Underscore => Ok(SurfaceTerm::Wildcard),
            _ => {
                if let Some(sym) = token_to_std_sym(tok) {
                    Ok(SurfaceTerm::Std(sym))
                } else {
                    Err(ParseError::term(
                        self.pos - 1,
                        format!("unexpected atom token {:?}", tok),
                    ))
                }
            }
        }
    }

    // --- Canonical literals & addresses ---

    fn parse_small_nat(&mut self) -> Result<u8, ParseError> {
        let tok = self.bump().ok_or_else(|| ParseError::term(self.pos, "expected N0..N15"))?;
        tok.small_nat()
            .ok_or_else(|| ParseError::term(self.pos - 1, format!("expected N0..N15, got {:?}", tok)))
    }

    fn starts_pos_lit(&self) -> bool {
        match self.peek() {
            Some(t) if matches!(t.small_nat(), Some(1..=15)) => true,
            Some(Token::LAngle) => self.peek2() != Some(Token::Minus),
            _ => false,
        }
    }

    fn parse_nat_lit(&mut self) -> Result<BigUint, ParseError> {
        if self.peek() == Some(Token::N0) {
            self.bump();
            return Ok(BigUint::from(0u32));
        }
        self.parse_pos_lit()
    }

    fn parse_pos_lit(&mut self) -> Result<BigUint, ParseError> {
        match self.peek() {
            Some(t) if matches!(t.small_nat(), Some(1..=15)) => {
                self.bump();
                Ok(BigUint::from(t.small_nat().unwrap()))
            }
            Some(Token::LAngle) => self.parse_angled_hex_pos(),
            other => Err(ParseError::term(
                self.pos,
                format!("expected PosLit, got {:?}", other),
            )),
        }
    }

    fn parse_signed_lit(&mut self) -> Result<BigInt, ParseError> {
        if self.peek() == Some(Token::LAngle) && self.peek2() == Some(Token::Minus) {
            self.bump(); // <
            self.bump(); // -
            let mag = self.parse_hex_digits(1, false)?;
            self.expect(Token::RAngle)?;
            Ok(BigInt::from_biguint(Sign::Minus, mag))
        } else {
            let n = self.parse_nat_lit()?;
            Ok(BigInt::from_biguint(Sign::Plus, n))
        }
    }

    fn parse_angled_hex_pos(&mut self) -> Result<BigUint, ParseError> {
        self.expect(Token::LAngle)?;
        let val = self.parse_hex_digits(2, false)?;
        self.expect(Token::RAngle)?;
        Ok(val)
    }

    fn parse_angled_hex_ge8(&mut self) -> Result<BigUint, ParseError> {
        self.expect(Token::LAngle)?;
        let val = self.parse_hex_digits(1, true)?;
        self.expect(Token::RAngle)?;
        Ok(val)
    }

    /// Parses canonical uppercase hex digits (no leading zero).
    /// `min_digits`: 2 for HexPos (>= 0x10), 1 for HexAnyPos (>= 0x1) or HexGe8 (>= 0x8).
    fn parse_hex_digits(&mut self, min_digits: usize, require_ge8: bool) -> Result<BigUint, ParseError> {
        let start = self.pos;
        let mut digits = Vec::new();
        while let Some(t) = self.peek() {
            if let Some(d) = t.hex_digit() {
                self.bump();
                digits.push(d);
            } else {
                break;
            }
        }
        if digits.len() > MAX_HEX_DIGITS {
            return Err(ParseError::unsup(
                start,
                format!("hex literal exceeds {} hex digits", MAX_HEX_DIGITS),
            ));
        }
        if digits.len() < min_digits {
            return Err(ParseError::term(
                start,
                format!("non-canonical hex literal (too few digits: {})", digits.len()),
            ));
        }
        if digits[0] == 0 {
            return Err(ParseError::term(start, "leading zero in hex literal"));
        }
        if require_ge8 && digits.len() == 1 && digits[0] < 8 {
            return Err(ParseError::term(
                start,
                "non-canonical ^+ escape (< 8 must use ^0..^7)",
            ));
        }
        let mut acc = BigUint::from(0u32);
        for d in digits {
            acc <<= 4;
            acc += d as u32;
        }
        Ok(acc)
    }

    fn parse_bv_width(&mut self) -> Result<u32, ParseError> {
        match self.peek() {
            Some(Token::BV8) => { self.bump(); Ok(8) }
            Some(Token::BV16) => { self.bump(); Ok(16) }
            Some(Token::BV32) => { self.bump(); Ok(32) }
            Some(Token::BV64) => { self.bump(); Ok(64) }
            _ => self.parse_nonstd_bv_width(),
        }
    }

    fn parse_nonstd_bv_width(&mut self) -> Result<u32, ParseError> {
        let start = self.pos;
        let n = self.parse_pos_lit()?;
        let w = match n.to_u32() {
            Some(w) if w <= MAX_BV_WIDTH => w,
            _ => {
                return Err(ParseError::unsup(
                    start,
                    format!("BV width exceeds max {}", MAX_BV_WIDTH),
                ));
            }
        };
        if matches!(w, 8 | 16 | 32 | 64) {
            return Err(ParseError::term(
                start,
                format!("non-canonical BV width {} (must use BV{})", w, w),
            ));
        }
        Ok(w)
    }

    fn starts_slot(&self) -> bool {
        matches!(self.peek(), Some(t) if t.small_slot().is_some() || t == Token::SlotPlus)
    }
    fn starts_ctx_var(&self) -> bool {
        matches!(self.peek(), Some(t) if t.small_ctx().is_some() || t == Token::CtxPlus)
    }
    fn starts_loc_var(&self) -> bool {
        matches!(self.peek(), Some(t) if t.small_loc().is_some() || t == Token::LocPlus)
    }
    fn starts_hole(&self) -> bool {
        matches!(self.peek(), Some(t) if t.small_hole().is_some() || t == Token::HolePlus)
    }
    fn starts_lemma(&self) -> bool {
        matches!(self.peek(), Some(t) if t.small_lemma().is_some() || t == Token::LemPlus)
    }

    fn parse_slot(&mut self) -> Result<usize, ParseError> {
        let tok = self.bump().ok_or_else(|| ParseError::term(self.pos, "expected Slot"))?;
        if let Some(i) = tok.small_slot() {
            return Ok(i);
        }
        if tok == Token::SlotPlus {
            let n = self.parse_angled_hex_pos()?;
            return n.to_usize().ok_or_else(|| ParseError::unsup(self.pos, "slot index overflow"));
        }
        Err(ParseError::term(self.pos - 1, format!("expected Slot, got {:?}", tok)))
    }

    fn parse_ctx_var(&mut self) -> Result<usize, ParseError> {
        let tok = self.bump().ok_or_else(|| ParseError::term(self.pos, "expected CtxVar"))?;
        if let Some(i) = tok.small_ctx() {
            return Ok(i);
        }
        if tok == Token::CtxPlus {
            let n = self.parse_angled_hex_pos()?;
            return n.to_usize().ok_or_else(|| ParseError::unsup(self.pos, "ctx index overflow"));
        }
        Err(ParseError::term(self.pos - 1, format!("expected CtxVar, got {:?}", tok)))
    }

    fn parse_loc_var(&mut self) -> Result<usize, ParseError> {
        let tok = self.bump().ok_or_else(|| ParseError::term(self.pos, "expected LocVar"))?;
        if let Some(i) = tok.small_loc() {
            return Ok(i);
        }
        if tok == Token::LocPlus {
            let n = self.parse_angled_hex_ge8()?;
            return n.to_usize().ok_or_else(|| ParseError::unsup(self.pos, "loc index overflow"));
        }
        Err(ParseError::term(self.pos - 1, format!("expected LocVar, got {:?}", tok)))
    }

    fn parse_hole(&mut self) -> Result<usize, ParseError> {
        let tok = self.bump().ok_or_else(|| ParseError::term(self.pos, "expected Hole"))?;
        if let Some(i) = tok.small_hole() {
            return Ok(i);
        }
        if tok == Token::HolePlus {
            let n = self.parse_angled_hex_pos()?;
            return n.to_usize().ok_or_else(|| ParseError::unsup(self.pos, "hole index overflow"));
        }
        Err(ParseError::term(self.pos - 1, format!("expected Hole, got {:?}", tok)))
    }

    fn parse_lemma(&mut self) -> Result<usize, ParseError> {
        let tok = self.bump().ok_or_else(|| ParseError::term(self.pos, "expected Lemma"))?;
        if let Some(i) = tok.small_lemma() {
            return Ok(i);
        }
        if tok == Token::LemPlus {
            let n = self.parse_angled_hex_pos()?;
            return n.to_usize().ok_or_else(|| ParseError::unsup(self.pos, "lemma index overflow"));
        }
        Err(ParseError::term(self.pos - 1, format!("expected Lemma, got {:?}", tok)))
    }

    fn parse_slot_or_lemma(&mut self) -> Result<SlotOrLemma, ParseError> {
        if self.starts_slot() {
            Ok(SlotOrLemma::Slot(self.parse_slot()?))
        } else if self.starts_lemma() {
            Ok(SlotOrLemma::Lemma(self.parse_lemma()?))
        } else {
            Err(ParseError::term(self.pos, "expected Slot or Lemma"))
        }
    }

    fn parse_hole_or_slot(&mut self) -> Result<HoleOrSlot, ParseError> {
        if self.starts_hole() {
            Ok(HoleOrSlot::Hole(self.parse_hole()?))
        } else if self.starts_slot() {
            Ok(HoleOrSlot::Slot(self.parse_slot()?))
        } else {
            Err(ParseError::term(self.pos, "expected Hole or Slot"))
        }
    }
}

pub fn token_to_code_op(tok: Token) -> Option<CodeOp> {
    match tok {
        Token::Add => Some(CodeOp::Add),
        Token::Sub => Some(CodeOp::Sub),
        Token::Mul => Some(CodeOp::Mul),
        Token::Div => Some(CodeOp::Div),
        Token::Mod => Some(CodeOp::Mod),
        Token::Ltb => Some(CodeOp::Ltb),
        Token::Leb => Some(CodeOp::Leb),
        Token::SLtb => Some(CodeOp::SLtb),
        Token::SLeb => Some(CodeOp::SLeb),
        Token::Eqb => Some(CodeOp::Eqb),
        Token::Band => Some(CodeOp::Band),
        Token::Bor => Some(CodeOp::Bor),
        Token::Bxor => Some(CodeOp::Bxor),
        Token::Bnot => Some(CodeOp::Bnot),
        Token::Shl => Some(CodeOp::Shl),
        Token::Lshr => Some(CodeOp::Lshr),
        Token::Ashr => Some(CodeOp::Ashr),
        Token::Concat => Some(CodeOp::Concat),
        Token::Ite => Some(CodeOp::Ite),
        Token::Pair => Some(CodeOp::Pair),
        Token::Fst => Some(CodeOp::Fst),
        Token::Snd => Some(CodeOp::Snd),
        _ => None,
    }
}

pub fn token_to_std_sym(tok: Token) -> Option<StdSym> {
    match tok {
        Token::Add => Some(StdSym::Add),
        Token::Sub => Some(StdSym::Sub),
        Token::Mul => Some(StdSym::Mul),
        Token::Div => Some(StdSym::Div),
        Token::Mod => Some(StdSym::Mod),
        Token::Ltb => Some(StdSym::Ltb),
        Token::Leb => Some(StdSym::Leb),
        Token::SLtb => Some(StdSym::SLtb),
        Token::SLeb => Some(StdSym::SLeb),
        Token::Eqb => Some(StdSym::Eqb),
        Token::Band => Some(StdSym::Band),
        Token::Bor => Some(StdSym::Bor),
        Token::Bxor => Some(StdSym::Bxor),
        Token::Bnot => Some(StdSym::Bnot),
        Token::Shl => Some(StdSym::Shl),
        Token::Lshr => Some(StdSym::Lshr),
        Token::Ashr => Some(StdSym::Ashr),
        Token::Concat => Some(StdSym::Concat),
        Token::And => Some(StdSym::And),
        Token::Or => Some(StdSym::Or),
        Token::Not => Some(StdSym::Not),
        Token::Iff => Some(StdSym::Iff),
        Token::Cong => Some(StdSym::Cong),
        Token::Sym => Some(StdSym::Sym),
        Token::Trans => Some(StdSym::Trans),
        Token::Nat => Some(StdSym::Nat),
        Token::Succ => Some(StdSym::Succ),
        Token::Int => Some(StdSym::Int),
        Token::Ipos => Some(StdSym::Ipos),
        Token::Ineg => Some(StdSym::Ineg),
        Token::Lt => Some(StdSym::Lt),
        Token::Le => Some(StdSym::Le),
        Token::SLt => Some(StdSym::SLt),
        Token::SLe => Some(StdSym::SLe),
        Token::List => Some(StdSym::List),
        Token::Cons => Some(StdSym::Cons),
        Token::Len => Some(StdSym::Len),
        Token::Get => Some(StdSym::Get),
        Token::Set => Some(StdSym::Set),
        Token::Map => Some(StdSym::Map),
        Token::Fold => Some(StdSym::Fold),
        Token::Zip => Some(StdSym::Zip),
        Token::Slice => Some(StdSym::Slice),
        Token::Code => Some(StdSym::Code),
        Token::Run => Some(StdSym::Run),
        Token::Cost => Some(StdSym::Cost),
        Token::StepRel => Some(StdSym::StepRel),
        Token::Reach => Some(StdSym::Reach),
        Token::Inv => Some(StdSym::Inv),
        Token::Eqv => Some(StdSym::Eqv),
        _ => None,
    }
}

/// Convenience helper: parse a single command line (trailing newline optional).
pub fn parse_cmd_tokens(tokens: &[Token]) -> Result<Cmd, ParseError> {
    let slice = match tokens.last() {
        Some(Token::Newline) => &tokens[..tokens.len() - 1],
        _ => tokens,
    };
    let mut p = Parser::new(slice);
    let cmd = p.parse_cmd()?;
    p.expect_eof()?;
    Ok(cmd)
}

/// Convenience helper: parse a single command from text.
pub fn parse_cmd_str(s: &str) -> Result<Cmd, ParseError> {
    let toks = crate::vocab::tokenize(s)
        .map_err(|e| ParseError::term(e.pos, e.msg))?;
    parse_cmd_tokens(&toks)
}

/// Convenience helper: parse a single reply from tokens (trailing newline optional).
pub fn parse_reply_tokens(tokens: &[Token]) -> Result<Reply, ParseError> {
    let slice = match tokens.last() {
        Some(Token::Newline) => &tokens[..tokens.len() - 1],
        _ => tokens,
    };
    let mut p = Parser::new(slice);
    let r = p.parse_reply()?;
    p.expect_eof()?;
    Ok(r)
}
